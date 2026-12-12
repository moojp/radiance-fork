/* The Kandinsky 6 K-VAE (Kandinsky6SRVAE): a causal video VAE of 16x spatial and 4x temporal
 * compression, 64 latent channels. Activations are BF16 voxel rows in (frame, row, column) order,
 * channels innermost. A clip is encoded and decoded whole: the reference's 16-frame segments with
 * carried padding only bound its memory and give the same result.
 *
 * The checkpoint's filters map onto the standard ops (docs/OPS.md) at convert time:
 *   3 x 3 x 3 causal filters   conv3d_ndhwc, the first frame repeated in front (the stem's three
 *                              input channels zero-padded to eight)
 *   1 x 3 x 3 filters          conv2d_nhwc a frame at a time, on the filter's one temporal tap
 *   k x 1 x 1 causal filters   one GEMM a temporal tap over the frames that tap reads, the first
 *                              frame standing in for the frames before it
 *   1 x 1 x 1 filters          gemm_nt_bias
 * so a temporal filter's taps are summed in BF16, one rounding a tap where the reference rounds
 * once. Every other op rounds where the reference rounds.
 *
 * Every buffer is transient and declared for the largest clip; the planner shares storage between
 * those whose lives do not overlap. */
#pragma once
#include <arch/rad_arch.h>

#include <cstdio>
#include <vector>

namespace k6sr {

using namespace rad::arch;

struct Vol {
    int64_t t = 0, h = 0, w = 0;
    int64_t plane() const { return h * w; }
    int64_t rows() const { return t * h * w; }
};

/* The volumes a pass's ops read, staged to the device once a pass before any op runs. */
struct Grid {
    static constexpr int kMax = 16;
    rad_buf buf = 0;
    int32_t host[kMax][3] = {};
    int n = 0;
    int declare(RadBuilder* b, const char* name) {
        buf = decl_b(b, name, RAD_I32, {kMax, 3}, RAD_BUF_PERSIST);
        return buf ? RAD_OK : RAD_E_INVAL;
    }
    int add(Vol v) {
        if (n == kMax) return -1;
        host[n][0] = int32_t(v.t);
        host[n][1] = int32_t(v.h);
        host[n][2] = int32_t(v.w);
        return n++;
    }
    RadOperand at(int i) const { return RAD_B_N(buf, 3 * i, 1); }
    int upload(RadCtx* c) const { return rad_memcpy_async(rad_buf_ptr(c, buf), host, sizeof(host), rad_stream(c)); }
};

struct KvaeConfig {
    std::vector<int64_t> enc, dec;   /* block_out_channels per level */
    int64_t layers = 2, latent = 64;
    double  scaling = 1.0;
};

inline rad_weight kvae_weight(RadBuilder* b, const char* name, std::initializer_list<int64_t> shape, int group) {
    return decl_w(b, name, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(group));
}

inline rad_weight kvae_copy(RadBuilder* b, const char* name, std::initializer_list<int64_t> shape, int group) {
    if (map_copy(b, name, name) < 0) return 0;
    return kvae_weight(b, name, shape, group);
}

inline RadOperand frame_view(RadCtx* c, rad_buf buf, int64_t t, int64_t h, int64_t w, int64_t ch) {
    auto* p = static_cast<uint16_t*>(rad_buf_ptr(c, buf)) + t * h * w * ch;
    return RAD_P_T2(p, RAD_BF16, h, w * ch);
}

/* A causal 3 x 3 x 3 filter, the residual optional. */
struct Conv3 {
    rad_weight w = 0, b = 0;
    rad_op op = 0;
    rad_buf x = 0, y = 0;
    int declare(RadBuilder* bd, Names& nm, const char* src, int64_t cin, int64_t cout, int64_t rows,
                rad_buf in, rad_buf out, rad_buf grid, int group, bool residual, int64_t padded_cin = 0) {
        const char* wn = nm.ckpt("%s.weight", src);
        if (padded_cin ? map_pad(bd, wn, wn, 1, padded_cin) < 0 : map_copy(bd, wn, wn) < 0) return RAD_E_INVAL;
        w = kvae_weight(bd, wn, {cout, padded_cin ? padded_cin : cin, 3, 3, 3}, group);
        b = kvae_copy(bd, nm.ckpt("%s.bias", src), {cout}, group);
        x = in;
        y = out ? out : decl_b(bd, nm.f("%s.out", src), RAD_BF16, {rows, cout});
        if (!w || !b || !y) return RAD_E_INVAL;
        op = RAD_OP(bd, "conv3d_ndhwc",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("cin", padded_cin ? padded_cin : cin),
                               RAD_INT("cout", cout), RAD_INT("k", 3), RAD_INT("kt", 3),
                               RAD_STR("tpad", "causal"), RAD_STR("dtype", "bf16")),
                    RAD_WEIGHTS(w, b));
        if (residual) rw(bd, op, {x, grid, y}, {y});
        else rw(bd, op, {x, grid}, {y});
        return op ? RAD_OK : RAD_E_NOKERNEL;
    }
    /* `res`, when given, is read from `y`'s rows: the caller writes the skip there first. */
    int issue(RadCtx* c, int64_t rows, RadOperand geom, bool res) const {
        return RAD_ISSUE_N(c, op, rows, brows(x, rows), RAD_W(w), RAD_W(b), geom,
                           res ? brows(y, rows) : RAD_NONE, brows(y, rows));
    }
};

/* A 1 x 3 x 3 filter a frame at a time, `stride` 1 or 2, zero-padded by one. */
struct Conv2 {
    rad_weight w = 0, b = 0;
    rad_op op = 0;
    rad_buf x = 0, y = 0;
    int64_t cin = 0, cout = 0, stride = 1;
    int declare(RadBuilder* bd, Names& nm, const char* src, int64_t ci, int64_t co, int64_t rows_out,
                rad_buf in, int64_t st, int group) {
        cin = ci;
        cout = co;
        stride = st;
        const char* wn = nm.ckpt("%s.weight", src);
        const char* dn = nm.f("%s.weight2d", src);
        if (map_tap(bd, dn, wn, 2, 0) < 0) return RAD_E_INVAL;
        w = kvae_weight(bd, dn, {co, ci, 3, 3}, group);
        b = kvae_copy(bd, nm.ckpt("%s.bias", src), {co}, group);
        x = in;
        y = decl_b(bd, nm.f("%s.out", src), RAD_BF16, {rows_out, co});
        if (!w || !b || !y) return RAD_E_INVAL;
        op = rw(bd, RAD_OP(bd, "conv2d_nhwc",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows_out), RAD_INT("cin", ci), RAD_INT("cout", co),
                                      RAD_INT("k", 3), RAD_INT("stride", st), RAD_STR("pad", "same"),
                                      RAD_INT("up", 1), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(w, b)),
                {x}, {y});
        return op ? RAD_OK : RAD_E_NOKERNEL;
    }
    int issue(RadCtx* c, Vol in) const {
        const int64_t ho = in.h / stride, wo = in.w / stride;
        for (int64_t t = 0; t < in.t; ++t)
            RAD_ARCH_TRY(RAD_ISSUE_N(c, op, ho * wo, frame_view(c, x, t, in.h, in.w, cin), RAD_W(w), RAD_W(b),
                                     frame_view(c, y, t, ho, wo, cout)));
        return RAD_OK;
    }
};

/* A 1 x 1 x 1 filter: [cout, cin, 1, 1, 1] in the checkpoint. */
struct Pointwise {
    rad_weight w = 0, b = 0;
    rad_op op = 0;
    rad_buf x = 0, y = 0;
    int declare(RadBuilder* bd, Names& nm, const char* src, int64_t cin, int64_t cout, int64_t rows,
                rad_buf in, int group, rad_buf out = 0) {
        w = kvae_copy(bd, nm.ckpt("%s.weight", src), {cout, cin, 1, 1, 1}, group);
        b = kvae_copy(bd, nm.ckpt("%s.bias", src), {cout}, group);
        x = in;
        y = out ? out : decl_b(bd, nm.f("%s.out", src), RAD_BF16, {rows, cout});
        if (!w || !b || !y) return RAD_E_INVAL;
        op = gemm_bias_op(bd, rows, cout, cin, w, b, x, y);
        return op ? RAD_OK : RAD_E_NOKERNEL;
    }
    int issue(RadCtx* c, int64_t rows, RadOperand in, RadOperand out) const {
        return RAD_ISSUE_N(c, op, rows, in, RAD_W(w), RAD_W(b), RAD_NONE, out);
    }
    int issue(RadCtx* c, int64_t rows) const { return issue(c, rows, brows(x, rows), brows(y, rows)); }
};

/* A causal kt x 1 x 1 filter at stride 1: output frame t is sum_d W[kt - 1 - d] x[max(t - d, 0)]
 * plus the bias. One GEMM a tap over the frames it reads, added in. */
struct TimeConv {
    static constexpr int kMaxTaps = 3;
    int kt = 0;
    int64_t ch = 0;
    rad_weight w[kMaxTaps] = {}, b = 0;
    rad_op first = 0, tap[kMaxTaps] = {}, add = 0;
    rad_buf x = 0, y = 0, part = 0;
    int declare(RadBuilder* bd, Names& nm, const char* src, int taps, int64_t channels, int64_t rows,
                rad_buf in, int group) {
        kt = taps;
        ch = channels;
        const char* wn = nm.ckpt("%s.weight", src);
        for (int k = 0; k < kt; ++k) {
            const char* dn = nm.f("%s.tap%d", src, k);
            if (map_tap(bd, dn, wn, 2, k) < 0) return RAD_E_INVAL;
            w[k] = kvae_weight(bd, dn, {ch, ch, 1, 1}, group);
            if (!w[k]) return RAD_E_INVAL;
        }
        b = kvae_copy(bd, nm.ckpt("%s.bias", src), {ch}, group);
        x = in;
        y = decl_b(bd, nm.f("%s.out", src), RAD_BF16, {rows, ch});
        part = decl_b(bd, nm.f("%s.part", src), RAD_BF16, {rows, ch});
        if (!b || !y || !part) return RAD_E_INVAL;
        first = gemm_bias_op(bd, rows, ch, ch, w[kt - 1], b, x, y);
        add = rows_op(bd, "add", rows, ch, {y, part}, {y});
        if (!first || !add) return RAD_E_NOKERNEL;
        for (int k = 0; k + 1 < kt; ++k)
            if (!(tap[k] = gemm_op(bd, rows, ch, ch, w[k], x, part))) return RAD_E_NOKERNEL;
        return RAD_OK;
    }
    int issue(RadCtx* c, Vol v) const {
        const int64_t P = v.plane(), rows = v.rows();
        RAD_ARCH_TRY(RAD_ISSUE_N(c, first, rows, brows(x, rows), RAD_W(w[kt - 1]), RAD_W(b), RAD_NONE,
                                 brows(y, rows)));
        for (int d = 1; d < kt; ++d) {
            const int k = kt - 1 - d;
            const RadOperand wd = RAD_W(w[k]);
            const int64_t shifted = std::max<int64_t>(v.t - d, 0) * P;
            if (shifted) {
                RAD_ARCH_TRY(RAD_ISSUE_N(c, tap[k], shifted, brows(x, shifted), wd, brows(part, shifted)));
                const auto out = brow_slice(y, d * P, shifted, ch);
                RAD_ARCH_TRY(RAD_ISSUE_N(c, add, shifted, out, brows(part, shifted), out));
            }
            /* The frames before the first read the first. */
            RAD_ARCH_TRY(RAD_ISSUE_N(c, tap[k], P, brows(x, P), wd, brows(part, P)));
            for (int64_t t = 0; t < std::min<int64_t>(d, v.t); ++t) {
                const auto out = brow_slice(y, t * P, P, ch);
                RAD_ARCH_TRY(RAD_ISSUE_N(c, add, P, out, brows(part, P), out));
            }
        }
        return RAD_OK;
    }
};

/* ================================================================== the encoder */
struct KvaeEncoder {
    static constexpr int kRgbPadded = 8;

    struct Res {
        rad_weight g1 = 0, g2 = 0;
        rad_op n1 = 0, n2 = 0;
        rad_buf x = 0, a1 = 0, a2 = 0;
        Conv3 c1, c2;
        Pointwise skip;
        bool project = false;
        int64_t cin = 0, cout = 0;
    };
    struct Down {
        Conv2 spatial;
        rad_op average = 0, pool = 0, join = 0;
        rad_buf x = 0, pooled = 0, joined = 0;
        TimeConv t0, t1;
        Pointwise linear;
        bool time = false;
        int64_t cin = 0;
    };

    KvaeConfig cfg;
    Grid* grid = nullptr;
    int group = 0;
    int64_t cap = 0;                       /* voxels of the largest clip */
    rad_buf color = 0, rgb = 0, mean = 0, latent = 0;
    rad_op to_bf16 = 0, to_bf16_bytes = 0, shift = 0, squeeze = 0, copy = 0, zero = 0, take = 0, mode = 0;
    rad_weight factor = 0;
    Conv3 stem, moments;
    std::vector<Res> res;                  /* every level's blocks, then the two mid blocks */
    std::vector<Down> down;
    rad_weight out_gamma = 0;
    rad_op out_norm = 0;
    rad_buf out_act = 0;

    static bool compresses(int level) { return level == 1 || level == 2; }

    int norm(RadBuilder* b, Names& nm, const char* src, int64_t ch, int64_t rows, rad_buf x, rad_buf y,
             rad_weight* g, rad_op* op) {
        const char* gn = nm.ckpt("%s.gamma", src);
        *g = kvae_copy(b, gn, {ch, 1, 1, 1}, group);
        if (!*g) return RAD_E_INVAL;
        *op = rw(b, RAD_OP(b, "l2norm_chan", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", ch),
                                                       RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(*g)), {x}, {y});
        return *op ? RAD_OK : RAD_E_NOKERNEL;
    }

    int block(RadBuilder* b, Names& nm, Res& r, const char* src, int64_t cin, int64_t cout, int64_t rows,
              rad_buf& x) {
        r.cin = cin;
        r.cout = cout;
        r.x = x;
        r.project = cin != cout;
        r.a1 = decl_b(b, nm.f("%s.act1", src), RAD_BF16, {rows, cin});
        r.a2 = decl_b(b, nm.f("%s.act2", src), RAD_BF16, {rows, cout});
        const rad_buf y = decl_b(b, nm.f("%s.out", src), RAD_BF16, {rows, cout});
        if (!r.a1 || !r.a2 || !y) return RAD_E_INVAL;
        /* The skip goes to the block's output first; conv2 adds itself to it. */
        if (r.project) {
            RAD_ARCH_TRY(r.skip.declare(b, nm, nm.ckpt("%s.nin_shortcut", src), cin, cout, rows, x, group, y));
        } else {
            r.skip.op = cast_op(b, rows, cin, "bf16", "bf16", x, y);
            if (!r.skip.op) return RAD_E_NOKERNEL;
        }
        RAD_ARCH_TRY(norm(b, nm, nm.ckpt("%s.norm1", src), cin, rows, x, r.a1, &r.g1, &r.n1));
        RAD_ARCH_TRY(r.c1.declare(b, nm, nm.ckpt("%s.conv1.conv", src), cin, cout, rows, r.a1, 0, grid->buf, group,
                                  false));
        RAD_ARCH_TRY(norm(b, nm, nm.ckpt("%s.norm2", src), cout, rows, r.c1.y, r.a2, &r.g2, &r.n2));
        RAD_ARCH_TRY(r.c2.declare(b, nm, nm.ckpt("%s.conv2.conv", src), cout, cout, rows, r.a2, y, grid->buf, group,
                                  true));
        x = y;
        return RAD_OK;
    }

    int declare(RadBuilder* b, Names& nm, const KvaeConfig& c, int64_t max_rows, Grid* g, int grp) {
        cfg = c;
        grid = g;
        group = grp;
        cap = max_rows;
        const int levels = int(cfg.enc.size());
        color = decl_b(b, nm.f("kvae.enc.color"), RAD_BF16, {cap, 3});
        rgb = decl_b(b, nm.f("kvae.enc.rgb"), RAD_BF16, {cap, kRgbPadded});
        if (!color || !rgb) return RAD_E_INVAL;
        /* encode_video: (x + 1) * (127.5 / 128) - 1, each step rounded to BF16. */
        auto affine = [&](const char* mul, const char* add) {
            return rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", 3),
                                RAD_STR("mul", mul), RAD_STR("add", add), RAD_STR("mode", "fma"),
                                RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {color}, {color});
        };
        to_bf16 = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", 3), RAD_STR("from", "bf16"),
                               RAD_STR("to", "bf16")), RAD_NOWEIGHTS), {}, {color});
        /* The driver's bytes as the pipeline reads them: x / 255 * 2 - 1, in f32. */
        to_bf16_bytes = rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", 3),
                                     RAD_STR("mul", "0.00784313725 0.00784313725 0.00784313725"),
                                     RAD_STR("add", "-1 -1 -1"), RAD_STR("mode", "fma"), RAD_STR("dtype", "f32"),
                                     RAD_INT("round", 0)), RAD_NOWEIGHTS), {}, {color});
        shift = affine("1 1 1", "1 1 1");
        squeeze = affine("0.99609375 0.99609375 0.99609375", "-1 -1 -1");
        copy = cast_op(b, cap, 3, "bf16", "bf16", color, rgb);
        zero = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", kRgbPadded - 3),
                            RAD_STR("dtype", "bf16"), RAD_F64("value", 0)), RAD_NOWEIGHTS), {}, {rgb});
        if (!to_bf16 || !to_bf16_bytes || !shift || !squeeze || !copy || !zero) return RAD_E_NOKERNEL;

        RAD_ARCH_TRY(stem.declare(b, nm, "vae.encoder.conv_in.conv", 3, cfg.enc[0], cap, rgb, 0, grid->buf, group,
                                  false, kRgbPadded));
        rad_buf x = stem.y;
        int64_t ch = cfg.enc[0], rows = cap;
        res.resize(size_t(levels * cfg.layers + 2));
        down.resize(size_t(levels - 1));
        int r = 0;
        for (int l = 0; l < levels; ++l) {
            for (int j = 0; j < cfg.layers; ++j, ++r) {
                RAD_ARCH_TRY(block(b, nm, res[size_t(r)], nm.ckpt("vae.encoder.down.%d.block.%d", l, j), ch,
                                   cfg.enc[size_t(l)], rows, x));
                ch = cfg.enc[size_t(l)];
            }
            if (l + 1 == levels) break;
            Down& d = down[size_t(l)];
            const char* src = nm.ckpt("vae.encoder.down.%d.downsample", l);
            const int64_t out = 2 * ch, reduced = rows / 4;
            d.cin = ch;
            d.x = x;
            d.time = compresses(l);
            RAD_ARCH_TRY(d.spatial.declare(b, nm, nm.ckpt("%s.spatial_conv", src), ch, out, reduced, x, 2, group));
            d.average = rw(b, RAD_OP(b, "s2d_avg_add", RAD_PARAMS(RAD_RANGE("M", 1, reduced), RAD_INT("cin", ch),
                                     RAD_INT("cout", out), RAD_INT("ft", 1), RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS), {x, d.spatial.y}, {d.spatial.y});
            if (!d.average) return RAD_E_NOKERNEL;
            rad_buf mixed = d.spatial.y;
            if (d.time) {
                const int64_t pooled_rows = (reduced + 1) / 2 + reduced / 2;
                d.pooled = decl_b(b, nm.f("%s.pooled", src), RAD_BF16, {pooled_rows, out});
                d.joined = decl_b(b, nm.f("%s.joined", src), RAD_BF16, {pooled_rows, out});
                if (!d.pooled || !d.joined) return RAD_E_INVAL;
                d.pool = rw(b, RAD_OP(b, "add", RAD_PARAMS(RAD_RANGE("M", 1, reduced), RAD_INT("n", out),
                                      RAD_STR("dtype", "bf16"), RAD_F64("div", 2)), RAD_NOWEIGHTS),
                            {d.spatial.y}, {d.pooled});
                RAD_ARCH_TRY(d.t0.declare(b, nm, nm.ckpt("%s.temporal_conv.0.conv", src), 2, out, reduced,
                                          d.spatial.y, group));
                RAD_ARCH_TRY(d.t1.declare(b, nm, nm.ckpt("%s.temporal_conv.1.conv", src), 2, out, reduced, d.t0.y,
                                          group));
                d.join = rows_op(b, "add", reduced, out, {d.t1.y, d.pooled}, {d.joined});
                if (!d.pool || !d.join) return RAD_E_NOKERNEL;
                mixed = d.joined;
            }
            RAD_ARCH_TRY(d.linear.declare(b, nm, nm.ckpt("%s.linear", src), out, out, reduced, mixed, group));
            x = d.linear.y;
            ch = out;
            rows = reduced;
        }
        RAD_ARCH_TRY(block(b, nm, res[size_t(r++)], "vae.encoder.mid.block_1", ch, ch, rows, x));
        RAD_ARCH_TRY(block(b, nm, res[size_t(r++)], "vae.encoder.mid.block_2", ch, ch, rows, x));
        out_act = decl_b(b, nm.f("kvae.enc.norm_out"), RAD_BF16, {rows, ch});
        if (!out_act) return RAD_E_INVAL;
        RAD_ARCH_TRY(norm(b, nm, "vae.encoder.norm_out", ch, rows, x, out_act, &out_gamma, &out_norm));
        RAD_ARCH_TRY(moments.declare(b, nm, "vae.encoder.conv_out.conv", ch, 2 * cfg.latent, rows, out_act, 0,
                                     grid->buf, group, false));
        mean = decl_b(b, nm.f("kvae.enc.mean"), RAD_BF16, {rows, cfg.latent});
        take = mean ? cast_op(b, rows, cfg.latent, "bf16", "bf16", moments.y, mean) : 0;
        if (!take) return RAD_E_INVAL;
        /* The posterior mode, the mean half of [mean | log variance], times the scaling factor. */
        latent = decl_b(b, nm.f("kvae.latent"), RAD_BF16, {rows, cfg.latent}, RAD_BUF_PERSIST);
        if (!latent) return RAD_E_INVAL;
        const std::string mul = list(cfg.latent, cfg.scaling), add = list(cfg.latent, 0.0);
        mode = rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", cfg.latent),
                            RAD_STR("mul", mul.c_str()), RAD_STR("add", add.c_str()), RAD_STR("mode", "fma"),
                            RAD_STR("dtype", "bf16"), RAD_INT("round", 0)), RAD_NOWEIGHTS), {mean}, {latent});
        return mode ? RAD_OK : RAD_E_NOKERNEL;
    }

    static std::string list(int64_t n, double v) {
        char one[32];
        std::snprintf(one, sizeof one, "%.9g", v);
        std::string s;
        for (int64_t i = 0; i < n; ++i) s += (i ? " " : "") + std::string(one);
        return s;
    }

    /* The latent volume of a clip of `frames` (4n + 1) at h x w pixels. */
    static Vol latent_volume(int64_t frames, int64_t h, int64_t w) { return {(frames - 1) / 4 + 1, h / 16, w / 16}; }

    int issue_block(RadCtx* c, const Res& r, int64_t rows, RadOperand geom) const {
        if (r.project) RAD_ARCH_TRY(r.skip.issue(c, rows));
        else RAD_ARCH_TRY(RAD_ISSUE_N(c, r.skip.op, rows, brows(r.x, rows), brows(r.c2.y, rows)));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, r.n1, rows, brows(r.x, rows), RAD_W(r.g1), brows(r.a1, rows)));
        RAD_ARCH_TRY(r.c1.issue(c, rows, geom, false));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, r.n2, rows, brows(r.c1.y, rows), RAD_W(r.g2), brows(r.a2, rows)));
        return r.c2.issue(c, rows, geom, true);
    }

    /* `pixels` is the clip as interleaved RGB rows: F32 0..255 (`bytes`) or BF16 in [-1, 1], or
     * with `still` one BF16 frame that every frame of `clip` repeats. Writes the scaled latent to
     * `latent`. */
    int issue(RadCtx* c, RadOperand pixels, bool bytes, Vol clip, bool still) {
        const int64_t rows = clip.rows();
        if (clip.t < 1 || (clip.t - 1) % 4 || clip.h % 16 || clip.w % 16 || clip.h < 16 || clip.w < 16 || rows > cap)
            return rad_step_fail(c, "kandinsky6sr: the K-VAE encoder takes 4n + 1 frames of 16-aligned sides");
        grid->n = 0;
        std::vector<int> at;
        Vol v = clip;
        at.push_back(grid->add(v));
        for (size_t l = 0; l < down.size(); ++l) {
            v.h /= 2;
            v.w /= 2;
            at.push_back(grid->add(v));
            if (down[l].time) {
                v.t = (v.t + 1) / 2;
                at.push_back(grid->add(v));
            }
        }
        if (grid->upload(c) < 0) return rad_step_fail(c, "kandinsky6sr: K-VAE volume upload failed");
        const auto px = brows(color, rows);
        if (bytes) RAD_ARCH_TRY(RAD_ISSUE_N(c, to_bf16_bytes, rows, pixels, px));
        else if (still)
            for (int64_t t = 0; t < clip.t; ++t)
                RAD_ARCH_TRY(RAD_ISSUE_N(c, to_bf16, clip.plane(), pixels, bcol_at(color, t * clip.plane(), 3, 0, 3, clip.plane())));
        else RAD_ARCH_TRY(RAD_ISSUE_N(c, to_bf16, rows, pixels, px));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, shift, rows, px, px));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, squeeze, rows, px, px));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, copy, rows, px, bcol(rgb, 0, 3, rows)));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, zero, rows, bcol(rgb, 3, kRgbPadded - 3, rows)));
        int vi = 0;
        RAD_ARCH_TRY(stem.issue(c, rows, grid->at(at[0]), false));
        v = clip;
        size_t r = 0;
        for (size_t l = 0; l <= down.size(); ++l) {
            for (int j = 0; j < cfg.layers; ++j) RAD_ARCH_TRY(issue_block(c, res[r++], v.rows(), grid->at(at[size_t(vi)])));
            if (l == down.size()) break;
            const Down& d = down[l];
            const Vol in = v;
            RAD_ARCH_TRY(d.spatial.issue(c, in));
            v.h /= 2;
            v.w /= 2;
            ++vi;
            RAD_ARCH_TRY(RAD_ISSUE_N(c, d.average, v.rows(), RAD_P_T2(rad_buf_ptr(c, d.x), RAD_BF16, in.t * in.h, in.w * d.cin),
                                     RAD_P_T2(rad_buf_ptr(c, d.spatial.y), RAD_BF16, v.t * v.h, v.w * 2 * d.cin)));
            if (d.time) {
                const int64_t P = v.plane(), C = 2 * d.cin, out_t = (v.t + 1) / 2;
                for (int64_t o = 0; o < out_t; ++o) {
                    const int64_t a = o ? 2 * o - 1 : 0, b2 = 2 * o;
                    RAD_ARCH_TRY(RAD_ISSUE_N(c, d.pool, P, brow_slice(d.spatial.y, a * P, P, C),
                                             brow_slice(d.spatial.y, b2 * P, P, C), brow_slice(d.pooled, o * P, P, C)));
                }
                RAD_ARCH_TRY(d.t0.issue(c, v));
                RAD_ARCH_TRY(d.t1.issue(c, v));
                /* The stride-2 filter's outputs are the stride-1 filter's even frames. */
                for (int64_t o = 0; o < out_t; ++o)
                    RAD_ARCH_TRY(RAD_ISSUE_N(c, d.join, P, brow_slice(d.t1.y, 2 * o * P, P, C),
                                             brow_slice(d.pooled, o * P, P, C), brow_slice(d.joined, o * P, P, C)));
                v.t = out_t;
                ++vi;
            }
            RAD_ARCH_TRY(d.linear.issue(c, v.rows()));
        }
        for (int j = 0; j < 2; ++j) RAD_ARCH_TRY(issue_block(c, res[r++], v.rows(), grid->at(at[size_t(vi)])));
        const int64_t n = v.rows();
        RAD_ARCH_TRY(RAD_ISSUE_N(c, out_norm, n, brows(res.back().c2.y, n), RAD_W(out_gamma), brows(out_act, n)));
        RAD_ARCH_TRY(moments.issue(c, n, grid->at(at[size_t(vi)]), false));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, take, n, bcol(moments.y, 0, cfg.latent, n), brows(mean, n)));
        return RAD_ISSUE_N(c, mode, n, brows(mean, n), brows(latent, n));
    }
};

/* ================================================================== the decoder */
/* Row gathers whose index tables the host builds a pass and stages before any op runs: the
 * latent nearest-upsampled to a stage (its first frame on its own, as the spatial norm takes it),
 * a frame-repeating upsample's repeated frames, and the 2x nearest spatial upsample. */
struct Gather {
    rad_buf idx = 0;
    rad_op op = 0;
    rad_buf x = 0, y = 0;
    int64_t n = 0, cap = 0;
    std::vector<int32_t> host;
    int declare(RadBuilder* b, Names& nm, const char* name, int64_t width, int64_t rows, rad_buf in, rad_buf out) {
        n = width;
        cap = rows;
        x = in;
        y = out;
        idx = decl_b(b, nm.f("%s.idx", name), RAD_I32, {rows}, RAD_BUF_PERSIST);
        if (!idx) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                                     RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {x, idx}, {y});
        return op ? RAD_OK : RAD_E_NOKERNEL;
    }
    /* Output voxel (t, i, j) of `out` reads (tmap(t), i / s, j / s) of `in`. */
    template <class F>
    int stage(RadCtx* c, Vol in, Vol out, int64_t s, F tmap) {
        if (out.rows() > cap) return RAD_E_SHAPE;
        host.resize(size_t(out.rows()));
        size_t k = 0;
        for (int64_t t = 0; t < out.t; ++t)
            for (int64_t i = 0; i < out.h; ++i)
                for (int64_t j = 0; j < out.w; ++j)
                    host[k++] = int32_t((tmap(t) * in.h + i / s) * in.w + j / s);
        return rad_memcpy_async(rad_buf_ptr(c, idx), host.data(), int64_t(host.size() * 4), rad_stream(c));
    }
    int issue(RadCtx* c, int64_t rows) const {
        return RAD_ISSUE_N(c, op, rows, RAD_B(x), brows(idx, rows), brows(y, rows));
    }
};

struct KvaeDecoder {
    /* The latent-conditioned norm then SiLU: l2norm(x) gamma * conv_y(zq) + conv_b(zq). */
    struct SNorm {
        rad_weight g = 0;
        Pointwise cy, cb;
        rad_op norm = 0, mul = 0, add = 0, act = 0;
        rad_buf x = 0, y = 0;
    };
    struct Res {
        SNorm n1, n2;
        Conv3 c1, c2;
        Pointwise skip;
        rad_op copy = 0;
        rad_buf x = 0, y = 0;
        int64_t cin = 0, cout = 0;
    };
    struct Up {
        bool time = false;
        int64_t ch = 0;
        Gather repeat, widen;
        TimeConv tconv;
        rad_op join = 0, merge = 0;
        Conv2 spatial;
        Pointwise linear;
        rad_buf x = 0, rep = 0, wide = 0;
    };
    struct Stage {
        Vol cap;                           /* the stage's largest volume */
        Gather zq;                         /* the latent at this stage's grid; none at the latent's */
        rad_buf cond = 0;                  /* what the stage's norms read */
        std::vector<Res> blocks;
        Up up;
    };

    KvaeConfig cfg;
    Grid* grid = nullptr;
    int group = 0;
    rad_buf latent = 0, z = 0, rgb = 0;
    rad_op unscale = 0, to_pixels = 0;
    Conv3 conv_in, conv_out;
    Res mid[2];
    std::vector<Stage> stages;             /* the coarsest first */
    SNorm out_norm;

    static bool compresses(int level) { return level == 2 || level == 3; }

    int snorm(RadBuilder* b, Names& nm, SNorm& n, const char* src, int64_t ch, int64_t rows, rad_buf x, rad_buf cond,
              rad_buf y) {
        n.x = x;
        n.y = y;
        const rad_buf t = decl_b(b, nm.f("%s.mod", src), RAD_BF16, {rows, ch});
        n.g = kvae_copy(b, nm.ckpt("%s.norm_layer.gamma", src), {ch, 1, 1, 1}, group);
        if (!t || !n.g) return RAD_E_INVAL;
        n.norm = rw(b, RAD_OP(b, "l2norm_chan", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", ch),
                                                          RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(n.g)), {x}, {y});
        RAD_ARCH_TRY(n.cy.declare(b, nm, nm.ckpt("%s.conv_y", src), cfg.latent, ch, rows, cond, group, t));
        n.mul = rows_op(b, "mul", rows, ch, {y, t}, {y});
        RAD_ARCH_TRY(n.cb.declare(b, nm, nm.ckpt("%s.conv_b", src), cfg.latent, ch, rows, cond, group, t));
        n.add = rows_op(b, "add", rows, ch, {y, t}, {y});
        n.act = unary(b, "silu", rows, ch, y, y);
        return n.norm && n.mul && n.add && n.act ? RAD_OK : RAD_E_NOKERNEL;
    }

    int issue_snorm(RadCtx* c, const SNorm& n, int64_t rows) const {
        const auto y = brows(n.y, rows), t = brows(n.cy.y, rows);
        RAD_ARCH_TRY(RAD_ISSUE_N(c, n.norm, rows, brows(n.x, rows), RAD_W(n.g), y));
        RAD_ARCH_TRY(n.cy.issue(c, rows));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, n.mul, rows, y, t, y));
        RAD_ARCH_TRY(n.cb.issue(c, rows));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, n.add, rows, y, t, y));
        return RAD_ISSUE_N(c, n.act, rows, y, y);
    }

    int block(RadBuilder* b, Names& nm, Res& r, const char* src, int64_t cin, int64_t cout, int64_t rows, rad_buf cond,
              rad_buf& x) {
        r.cin = cin;
        r.cout = cout;
        r.x = x;
        r.y = decl_b(b, nm.f("%s.out", src), RAD_BF16, {rows, cout});
        const rad_buf a1 = decl_b(b, nm.f("%s.act1", src), RAD_BF16, {rows, cin});
        const rad_buf a2 = decl_b(b, nm.f("%s.act2", src), RAD_BF16, {rows, cout});
        if (!r.y || !a1 || !a2) return RAD_E_INVAL;
        if (cin != cout) {
            RAD_ARCH_TRY(r.skip.declare(b, nm, nm.ckpt("%s.nin_shortcut", src), cin, cout, rows, x, group, r.y));
        } else if (!(r.copy = cast_op(b, rows, cin, "bf16", "bf16", x, r.y))) {
            return RAD_E_NOKERNEL;
        }
        RAD_ARCH_TRY(snorm(b, nm, r.n1, nm.ckpt("%s.norm1", src), cin, rows, x, cond, a1));
        RAD_ARCH_TRY(r.c1.declare(b, nm, nm.ckpt("%s.conv1.conv", src), cin, cout, rows, a1, 0, grid->buf, group, false));
        RAD_ARCH_TRY(snorm(b, nm, r.n2, nm.ckpt("%s.norm2", src), cout, rows, r.c1.y, cond, a2));
        RAD_ARCH_TRY(r.c2.declare(b, nm, nm.ckpt("%s.conv2.conv", src), cout, cout, rows, a2, r.y, grid->buf, group, true));
        x = r.y;
        return RAD_OK;
    }

    int issue_block(RadCtx* c, const Res& r, int64_t rows, RadOperand geom) const {
        if (r.copy) RAD_ARCH_TRY(RAD_ISSUE_N(c, r.copy, rows, brows(r.x, rows), brows(r.y, rows)));
        else RAD_ARCH_TRY(r.skip.issue(c, rows));
        RAD_ARCH_TRY(issue_snorm(c, r.n1, rows));
        RAD_ARCH_TRY(r.c1.issue(c, rows, geom, false));
        RAD_ARCH_TRY(issue_snorm(c, r.n2, rows));
        return r.c2.issue(c, rows, geom, true);
    }

    /* Frames repeated and the first copy dropped (time), then 2x nearest, a 1 x 3 x 3 residual
     * filter and a pointwise one. */
    int upsample(RadBuilder* b, Names& nm, Up& u, int level, int64_t ch, Vol in, rad_buf& x) {
        const char* src = nm.ckpt("vae.decoder.up.%d.upsample", level);
        u.time = compresses(level);
        u.ch = ch;
        u.x = x;
        Vol v = in;
        if (u.time) {
            v.t = 2 * v.t - 1;
            u.rep = decl_b(b, nm.f("%s.repeated", src), RAD_BF16, {v.rows(), ch});
            if (!u.rep) return RAD_E_INVAL;
            RAD_ARCH_TRY(u.repeat.declare(b, nm, nm.f("%s.repeat", src), ch, v.rows(), x, u.rep));
            RAD_ARCH_TRY(u.tconv.declare(b, nm, nm.ckpt("%s.temporal_conv.conv", src), 3, ch, v.rows(), u.rep, group));
            u.join = rows_op(b, "add", v.rows(), ch, {u.tconv.y, u.rep}, {u.tconv.y});
            if (!u.join) return RAD_E_NOKERNEL;
            x = u.tconv.y;
        }
        v.h *= 2;
        v.w *= 2;
        u.wide = decl_b(b, nm.f("%s.wide", src), RAD_BF16, {v.rows(), ch});
        if (!u.wide) return RAD_E_INVAL;
        RAD_ARCH_TRY(u.widen.declare(b, nm, nm.f("%s.widen", src), ch, v.rows(), x, u.wide));
        RAD_ARCH_TRY(u.spatial.declare(b, nm, nm.ckpt("%s.spatial_conv", src), ch, ch, v.rows(), u.wide, 1, group));
        u.merge = rows_op(b, "add", v.rows(), ch, {u.wide, u.spatial.y}, {u.wide});
        if (!u.merge) return RAD_E_NOKERNEL;
        RAD_ARCH_TRY(u.linear.declare(b, nm, nm.ckpt("%s.linear", src), ch, ch, v.rows(), u.wide, group));
        x = u.linear.y;
        return RAD_OK;
    }

    /* Stages the gathers' tables, then issues; `in` is the volume before the upsample. */
    int issue_upsample(RadCtx* c, Up& u, Vol in) {
        Vol v = in;
        if (u.time) {
            v.t = 2 * v.t - 1;
            const int64_t rows = v.rows();
            RAD_ARCH_TRY(RAD_ISSUE_N(c, u.repeat.op, rows, brows(u.x, in.rows()), brows(u.repeat.idx, rows),
                                     brows(u.rep, rows)));
            RAD_ARCH_TRY(u.tconv.issue(c, v));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, u.join, rows, brows(u.tconv.y, rows), brows(u.rep, rows), brows(u.tconv.y, rows)));
        }
        const Vol w{v.t, 2 * v.h, 2 * v.w};
        const int64_t rows = w.rows();
        RAD_ARCH_TRY(RAD_ISSUE_N(c, u.widen.op, rows, brows(u.widen.x, v.rows()), brows(u.widen.idx, rows),
                                 brows(u.wide, rows)));
        RAD_ARCH_TRY(u.spatial.issue(c, w));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, u.merge, rows, brows(u.wide, rows), brows(u.spatial.y, rows), brows(u.wide, rows)));
        return u.linear.issue(c, rows);
    }

    int stage_tables(RadCtx* c, Up& u, Vol in) {
        Vol v = in;
        if (u.time) {
            const Vol r{2 * in.t - 1, in.h, in.w};
            RAD_ARCH_TRY(u.repeat.stage(c, in, r, 1, [](int64_t t) { return (t + 1) / 2; }));
            v = r;
        }
        return u.widen.stage(c, v, {v.t, 2 * v.h, 2 * v.w}, 2, [](int64_t t) { return t; });
    }

    /* `max_latent` bounds the latent volume a pass decodes. */
    int declare(RadBuilder* b, Names& nm, const KvaeConfig& c, Vol max_latent, rad_buf lat, Grid* g, int grp) {
        cfg = c;
        grid = g;
        group = grp;
        latent = lat;
        const int levels = int(cfg.dec.size());
        int64_t ch = cfg.dec.back();
        Vol v = max_latent;
        z = decl_b(b, nm.f("kvae.dec.z"), RAD_BF16, {v.rows(), cfg.latent});
        if (!z) return RAD_E_INVAL;
        const std::string mul = KvaeEncoder::list(cfg.latent, 1.0 / cfg.scaling), add = KvaeEncoder::list(cfg.latent, 0.0);
        unscale = rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, v.rows()), RAD_INT("n", cfg.latent),
                               RAD_STR("mul", mul.c_str()), RAD_STR("add", add.c_str()), RAD_STR("mode", "fma"),
                               RAD_STR("dtype", "bf16"), RAD_INT("round", 0)), RAD_NOWEIGHTS), {latent}, {z});
        if (!unscale) return RAD_E_NOKERNEL;
        rad_buf x = 0;
        RAD_ARCH_TRY(conv_in.declare(b, nm, "vae.decoder.conv_in.conv", cfg.latent, ch, v.rows(), z, 0, grid->buf, group,
                                     false));
        x = conv_in.y;
        RAD_ARCH_TRY(block(b, nm, mid[0], "vae.decoder.mid.block_1", ch, ch, v.rows(), z, x));
        RAD_ARCH_TRY(block(b, nm, mid[1], "vae.decoder.mid.block_2", ch, ch, v.rows(), z, x));
        stages.resize(size_t(levels));
        for (int level = levels - 1, s = 0; level >= 0; --level, ++s) {
            Stage& st = stages[size_t(s)];
            st.cap = v;
            st.cond = z;
            if (s) {
                st.cond = decl_b(b, nm.f("kvae.dec.cond%d", level), RAD_BF16, {v.rows(), cfg.latent});
                if (!st.cond) return RAD_E_INVAL;
                RAD_ARCH_TRY(st.zq.declare(b, nm, nm.f("kvae.dec.zq%d", level), cfg.latent, v.rows(), z, st.cond));
            }
            st.blocks.resize(size_t(cfg.layers + 1));
            for (int j = 0; j <= cfg.layers; ++j) {
                RAD_ARCH_TRY(block(b, nm, st.blocks[size_t(j)], nm.ckpt("vae.decoder.up.%d.block.%d", level, j), ch,
                                   cfg.dec[size_t(level)], v.rows(), st.cond, x));
                ch = cfg.dec[size_t(level)];
            }
            if (level == 0) break;
            RAD_ARCH_TRY(upsample(b, nm, st.up, level, ch, v, x));
            if (st.up.time) v.t = 2 * v.t - 1;
            v.h *= 2;
            v.w *= 2;
        }
        const Stage& last = stages.back();
        const rad_buf act = decl_b(b, nm.f("kvae.dec.norm_out"), RAD_BF16, {v.rows(), ch});
        rgb = decl_b(b, nm.f("kvae.dec.rgb"), RAD_BF16, {v.rows(), 3});
        if (!act || !rgb) return RAD_E_INVAL;
        RAD_ARCH_TRY(snorm(b, nm, out_norm, "vae.decoder.norm_out", ch, v.rows(), x, last.cond, act));
        RAD_ARCH_TRY(conv_out.declare(b, nm, "vae.decoder.conv_out.conv", ch, 3, v.rows(), act, 0, grid->buf, group,
                                      false));
        /* decode_latents' (v + 1) * 128 / 127.5 - 1, in f32, rounded once. */
        to_pixels = rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, v.rows()), RAD_INT("n", 3),
                                 RAD_STR("mul", "1.00392157 1.00392157 1.00392157"),
                                 RAD_STR("add", "0.00392157 0.00392157 0.00392157"), RAD_STR("mode", "fma"),
                                 RAD_STR("dtype", "bf16"), RAD_INT("round", 0)), RAD_NOWEIGHTS),
                       {conv_out.y}, {rgb});
        return to_pixels ? RAD_OK : RAD_E_NOKERNEL;
    }

    /* The pixel volume of a latent volume. */
    static Vol pixel_volume(Vol l) { return {4 * (l.t - 1) + 1, 16 * l.h, 16 * l.w}; }

    /* Decodes `latent`'s rows of volume `l` into `rgb`, BF16 [-1, 1]. */
    int issue(RadCtx* c, Vol l) {
        if (l.t < 1 || l.h < 1 || l.w < 1 || l.rows() > stages.front().cap.rows())
            return rad_step_fail(c, "kandinsky6sr: a latent volume past the K-VAE decoder's capacity");
        /* Each stage's volume, the tables that reach it, then one upload of the volumes. */
        grid->n = 0;
        std::vector<Vol> vol;
        std::vector<int> at;
        Vol v = l;
        for (size_t s = 0; s < stages.size(); ++s) {
            vol.push_back(v);
            at.push_back(grid->add(v));
            Stage& st = stages[s];
            if (s) {
                const int64_t r = l.t > 1 ? (v.t - 1) / (l.t - 1) : 1, sc = v.h / l.h;
                RAD_ARCH_TRY(st.zq.stage(c, l, v, sc, [r](int64_t t) { return t ? 1 + (t - 1) / r : 0; }));
            }
            if (s + 1 == stages.size()) break;
            RAD_ARCH_TRY(stage_tables(c, st.up, v));
            if (st.up.time) v.t = 2 * v.t - 1;
            v.h *= 2;
            v.w *= 2;
        }
        if (grid->upload(c) < 0) return rad_step_fail(c, "kandinsky6sr: K-VAE volume upload failed");
        const int64_t lr = l.rows();
        RAD_ARCH_TRY(RAD_ISSUE_N(c, unscale, lr, brows(latent, lr), brows(z, lr)));
        RAD_ARCH_TRY(conv_in.issue(c, lr, grid->at(at[0]), false));
        for (const Res& r : mid) RAD_ARCH_TRY(issue_block(c, r, lr, grid->at(at[0])));
        for (size_t s = 0; s < stages.size(); ++s) {
            Stage& st = stages[s];
            const int64_t rows = vol[s].rows();
            if (s) RAD_ARCH_TRY(st.zq.issue(c, rows));
            for (const Res& r : st.blocks) RAD_ARCH_TRY(issue_block(c, r, rows, grid->at(at[s])));
            if (s + 1 < stages.size()) RAD_ARCH_TRY(issue_upsample(c, st.up, vol[s]));
        }
        const int64_t rows = vol.back().rows();
        RAD_ARCH_TRY(issue_snorm(c, out_norm, rows));
        RAD_ARCH_TRY(conv_out.issue(c, rows, grid->at(at.back()), false));
        return RAD_ISSUE_N(c, to_pixels, rows, brows(conv_out.y, rows), brows(rgb, rows));
    }
};

}  // namespace k6sr
