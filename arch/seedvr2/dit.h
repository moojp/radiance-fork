// SPDX-License-Identifier: Apache-2.0
/* SeedVR2's NaDiT, one step at t = 1000 (the converter folds the timestep into the modulations).
 *
 * The visual rows (THW raster order) and the 58 text rows share one residual stream, text after
 * the visual rows. The first mm_layers blocks (0..9 in 3B) hold separate visual and text weights
 * and issue their per-stream ops over the two row ranges; the rest share one set and issue over
 * both at once. Every activation is a transient shared by all blocks. What persists is the
 * window layout the host uploads once a pass: positions, the joint gather and its inverse, for the
 * plain and the shifted grids. */
#pragma once

#include "windows.h"

#include <arch/rad_arch.h>
#include <arch/rad_dit_common.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace seedvr2 {
using namespace rad::arch;

constexpr int64_t kHeadDim = 128, kText = 58, kLatent = 16, kPatch = 4 * 2 * kLatent, kTableRows = 128;
constexpr int64_t kAxisRot = 42;

/* The NaDiT's widths as the converter reads them off the checkpoint (open_seedvr2). 3B is 32 blocks
 * of 2560, the first 10 with separate visual and text weights, a 6912-wide MLP and a 5120-wide
 * prompt. */
struct Dims {
    int64_t blocks = 0, mm_layers = 0, width = 0, ff = 0, text_width = 0;
    int64_t heads() const { return width / kHeadDim; }
};

inline int read_dims(const RadModelMeta* meta, Dims* d) {
    d->blocks = meta->n_layers;
    d->width = meta->n_embd;
    d->ff = meta->n_ff;
    d->mm_layers = rad_meta_geti(meta, "seedvr2.mm_layers", -1);
    d->text_width = rad_meta_geti(meta, "seedvr2.text_width", 0);
    if (d->blocks >= 1 && d->width >= kHeadDim && d->width % kHeadDim == 0 && d->ff >= 1 &&
        d->mm_layers >= 0 && d->mm_layers <= d->blocks && d->text_width >= 1)
        return RAD_OK;
    fprintf(stderr, "radiance: seedvr2: the model's widths are incomplete (blocks %lld, width %lld, "
                    "MLP %lld, seedvr2.mm_layers %lld, seedvr2.text_width %lld); convert it again\n",
            (long long)d->blocks, (long long)d->width, (long long)d->ff, (long long)d->mm_layers,
            (long long)d->text_width);
    return RAD_E_UNSUPPORTED;
}

struct Dit {
    // One stream's weights in one block: the visual or text stream of a split block, or both.
    struct Stream {
        rad_weight attn_shift = 0, attn_scale = 0, attn_gate = 0, mlp_shift = 0, mlp_scale = 0;
        rad_weight mlp_gate = 0, qk_gain = 0, out_bias = 0;
        LinearQ qkv, out, gate_up, down;
        rad_op attn_mul = 0, attn_add = 0, gain = 0, bias = 0, attn_gated = 0;
        rad_op mlp_mul = 0, mlp_add = 0, mlp_gated = 0;
    };
    struct Block {
        int mode = 0;   // the odd blocks shift their windows
        bool split = false, last = false;
        Stream vid, txt;
        rad_op norm = 0, quant_h = 0, extract = 0, qk_norm = 0, rope = 0, store = 0, gather = 0;
        rad_op attention = 0, scatter = 0, mean = 0, attn_add = 0, mlp_norm = 0, act = 0;
        rad_op mlp_add = 0;
        QuantAct q_h, q_o, q_f;
    };
    struct Layout {
        std::array<rad_buf, 3> pos{};
        rad_buf joint = 0, cu = 0, restore = 0, text_cu = 0, coef = 0;
        std::array<rad_op, 3> coef_op{};
        Windows host;
    };

    Dims dims;
    Geom g;
    int64_t cap = 0, stream = 0, joint = 0, max_seqlen = 0;
    rad_buf x = 0, qkv = 0, qk = 0, joint_qkv = 0, attended = 0, y = 0, gu = 0;
    ActQ a_h, a_o, a_f;
    std::array<Layout, 2> layouts;
    std::vector<Block> blocks;
    rad_weight vid_in_w = 0, vid_in_b = 0, txt_in_w = 0, txt_in_b = 0, positive = 0, rope = 0;
    rad_weight out_norm = 0, out_scale = 0, out_shift = 0, out_w = 0, out_b = 0;
    rad_buf latent = 0, patches = 0, packed = 0, velocity = 0, grid = 0, patch_grid = 0;
    rad_op copy_noise = 0, copy_lq = 0, pack = 0, vid_in = 0, txt_in = 0;
    rad_op head_norm = 0, head_gain = 0, head_mul = 0, head_add = 0, head = 0, unpack = 0;
    rad_op endpoint = 0;
    int32_t host_grid[3] = {}, host_patch_grid[3] = {};

    /* `cap` visual rows, at most `frames` latent frames of `side` patches square. `x_t` and `lq`
     * are the noise and the encoded tile ([4 cap, 16] each), `denoised` the clean latent. */
    int declare(RadBuilder* b, Names& nm, const Dims& d, int64_t max_rows, int64_t frames, int64_t side,
                rad_buf x_t, rad_buf lq, rad_buf denoised) {
        dims = d;
        blocks.assign(size_t(dims.blocks), Block{});
        cap = max_rows;
        stream = cap + kText;
        int32_t count = 0, longest = 0;
        window_bound({int32_t(frames), int32_t(side), int32_t(side)}, &count, &longest);
        joint = cap + int64_t(count) * kText;
        max_seqlen = longest + kText;
        g.max_tok = stream;
        g.n_embd = dims.width;
        g.n_head = g.n_head_kv = g.n_head_all = g.n_head_kv_all = dims.heads();
        g.head_dim = kHeadDim;
        g.n_ff = g.n_ff_all = dims.ff;
        g.n_layer = dims.blocks;
        RAD_ARCH_TRY(probe(b, nm));

        x = decl_b(b, "dit.x", RAD_BF16, {stream, dims.width});
        qkv = decl_b(b, "dit.qkv", RAD_BF16, {stream, 3 * dims.width});
        qk = decl_b(b, "dit.qk", RAD_BF16, {stream, 2 * dims.width});
        joint_qkv = decl_b(b, "dit.joint_qkv", RAD_BF16, {joint, 3 * dims.width});
        attended = decl_b(b, "dit.attended", RAD_BF16, {joint, dims.width});
        y = decl_b(b, "dit.update", RAD_BF16, {stream, dims.width});
        gu = decl_b(b, "dit.gate_up", RAD_BF16, {stream, 2 * dims.ff});
        // The attention output: visual rows, the text's mean, then each window's text copies.
        a_h.x = decl_b(b, "dit.h", RAD_BF16, {stream, dims.width});
        a_o.x = decl_b(b, "dit.restored", RAD_BF16, {joint + kText, dims.width});
        a_f.x = decl_b(b, "dit.ffn", RAD_BF16, {stream, dims.ff});
        if (!x || !qkv || !qk || !joint_qkv || !attended || !y || !gu || !a_h.x || !a_o.x || !a_f.x)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(a_h.declare_qs(b, nm, g, "dit.h", dims.width, stream));
        RAD_ARCH_TRY(a_o.declare_qs(b, nm, g, "dit.restored", dims.width, stream));
        RAD_ARCH_TRY(a_f.declare_qs(b, nm, g, "dit.ffn", dims.ff, stream));
        rope = weight(b, "dit.rope.table", "rope.table", RAD_F32, {kTableRows, kAxisRot + 2}, grp_model());
        if (!rope) return RAD_E_INVAL;
        for (int m = 0; m < 2; ++m) RAD_ARCH_TRY(declare_layout(b, nm, m));
        RAD_ARCH_TRY(declare_input(b, x_t, lq));
        for (int i = 0; i < dims.blocks; ++i) RAD_ARCH_TRY(declare_block(b, nm, i));
        return declare_head(b, x_t, denoised);
    }

    /* One pass over a (frames, height, width) patch grid; the noise and the encoded tile are in
     * place. */
    int step(RadCtx* c, const std::array<int32_t, 3>& grid_thw) {
        const int64_t rows = int64_t(grid_thw[0]) * grid_thw[1] * grid_thw[2];
        if (rows < 1 || rows > cap) return rad_step_fail(c, "SeedVR2: the patch grid exceeds the tile");
        for (int m = 0; m < 2; ++m) {
            Layout& l = layouts[m];
            l.host = windows(grid_thw, m == 1, kText, kTableRows);
            if (l.host.rows != rows || int64_t(l.host.joint.size()) > joint ||
                l.host.max_seqlen > max_seqlen)
                return rad_step_fail(c, "SeedVR2: the patch grid's windows exceed the declared layout");
        }
        // s2d3d reads the latent grid it splits, d2s3d the patch grid it expands.
        host_grid[0] = grid_thw[0];
        host_grid[1] = 2 * grid_thw[1];
        host_grid[2] = 2 * grid_thw[2];
        std::copy(grid_thw.begin(), grid_thw.end(), host_patch_grid);
        RAD_ARCH_TRY(upload(c, grid, host_grid, 3));
        RAD_ARCH_TRY(upload(c, patch_grid, host_patch_grid, 3));
        for (Layout& l : layouts) {
            for (int a = 0; a < 3; ++a)
                RAD_ARCH_TRY(upload(c, l.pos[a], l.host.pos[a].data(), l.host.pos[a].size()));
            RAD_ARCH_TRY(upload(c, l.joint, l.host.joint.data(), l.host.joint.size()));
            RAD_ARCH_TRY(upload(c, l.cu, l.host.cu.data(), l.host.cu.size()));
            RAD_ARCH_TRY(upload(c, l.restore, l.host.restore.data(), l.host.restore.size()));
            RAD_ARCH_TRY(upload(c, l.text_cu, l.host.text_cu.data(), l.host.text_cu.size()));
        }
        // The next pass rewrites the host layouts.
        if (rad_stream_sync(rad_stream(c)) < 0)
            return rad_step_fail(c, "SeedVR2: the layout upload failed");

        const int64_t S = rows + kText, voxels = 4 * rows;
        RAD_ISSUE_N(c, copy_noise, voxels, brows(input_x_t, voxels), bcol(latent, 0, kLatent, voxels));
        RAD_ISSUE_N(c, copy_lq, voxels, brows(input_lq, voxels), bcol(latent, kLatent, kLatent, voxels));
        RAD_ISSUE_N(c, pack, rows, brows(latent, voxels), RAD_B(grid), brows(patches, rows));
        RAD_ISSUE_N(c, vid_in, rows, brows(patches, rows), RAD_W(vid_in_w), RAD_W(vid_in_b), RAD_NONE,
                    brows(x, rows));
        RAD_ISSUE_N(c, txt_in, kText, RAD_W(positive), RAD_W(txt_in_w), RAD_W(txt_in_b), RAD_NONE,
                    brow_slice(x, rows, kText, dims.width));
        // Each row's rotary coefficients: one table row per axis, each copy's last pair (1, 0)
        // overwritten by the next axis, the last one's left as the unrotated tail.
        for (Layout& l : layouts)
            for (int a = 0; a < 3; ++a)
                RAD_ISSUE_N(c, l.coef_op[a], S, RAD_W(rope), brows(l.pos[a], S),
                            bcol_at(l.coef, 0, kHeadDim, a * kAxisRot, kAxisRot + 2, S));
        for (const Block& blk : blocks) step_block(c, blk, rows);
        return step_head(c, rows);
    }

private:
    rad_buf input_x_t = 0, input_lq = 0, output = 0;

    static int upload(RadCtx* c, rad_buf dst, const int32_t* v, size_t n) {
        if (rad_memcpy_async(rad_buf_ptr(c, dst), v, n * sizeof(int32_t), rad_stream(c)) < 0)
            return rad_step_fail(c, "SeedVR2: a layout upload failed");
        return RAD_OK;
    }

    /* bf16 linears, or the checkpoint's E4M3 values in 128 x 128 blocks of unit scale
     * (data/recipes/seedvr2-3b-*.recipe). */
    int probe(RadBuilder* b, Names& nm) {
        LinearQ& first = blocks[0].vid.qkv;
        bool plain = false;
        RAD_ARCH_TRY(dit_probe_quant(b, nm, g, first, "dit.blocks.0.vid.qkv",
                                     {"blocks.0.attn.proj_qkv.vid.weight"}, &plain));
        RadEncoding e{};
        const bool known = weight_enc(b, "dit.blocks.0.vid.qkv.weight", &e);
        const char* retired = known ? linear_retired(e) : nullptr;
        g.w_bf16 = plain;
        g.native_fp = retired && std::strcmp(retired, "block fp8") == 0;
        if (plain || g.native_fp) return RAD_OK;
        char en[256] = "";
        rad_enc_format(&e, en, sizeof en);
        fprintf(stderr, "radiance: seedvr2: the blocks' linears are stored as %s; this build serves "
                        "them bf16 (data/recipes/seedvr2-3b-bf16.recipe) or as block FP8 "
                        "(data/recipes/seedvr2-3b-fp8.recipe)\n", en);
        return RAD_E_UNSUPPORTED;
    }

    rad_weight weight(RadBuilder* b, const char* name, const char* src, uint32_t dtype,
                      std::initializer_list<int64_t> shape, RadWeightGroup group) {
        if (map_copy(b, name, src) < 0) return 0;
        return decl_w(b, name, dtype, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
    }

    rad_op norm_op(RadBuilder* b, int64_t rows, int64_t n, double eps, rad_buf in, rad_buf out) {
        // The pinned RMSNorm rounds its squares, mean, root and quotient in bf16.
        return rw(b, RAD_OP(b, "pixel_norm", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                  RAD_F64("eps", eps), RAD_STR("form", "div"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                  {in}, {out});
    }

    rad_op shift_op(RadBuilder* b, rad_weight w, rad_buf buf) {
        return rw(b, RAD_OP(b, "table_add", RAD_PARAMS(RAD_RANGE("M", 1, stream), RAD_INT("n", dims.width),
                  RAD_INT("L", 1), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w)), {buf}, {buf});
    }

    int declare_layout(RadBuilder* b, Names& nm, int m) {
        Layout& l = layouts[m];
        for (int a = 0; a < 3; ++a) {
            l.pos[a] = decl_b(b, nm.f("dit.windows%d.pos%d", m, a), RAD_I32, {stream}, RAD_BUF_PERSIST);
            if (!l.pos[a]) return RAD_E_INVAL;
        }
        l.joint = decl_b(b, nm.f("dit.windows%d.joint", m), RAD_I32, {joint}, RAD_BUF_PERSIST);
        l.cu = decl_b(b, nm.f("dit.windows%d.cu", m), RAD_I32, {joint - cap + 1}, RAD_BUF_PERSIST);
        l.restore = decl_b(b, nm.f("dit.windows%d.restore", m), RAD_I32, {joint}, RAD_BUF_PERSIST);
        l.text_cu = decl_b(b, nm.f("dit.windows%d.text_cu", m), RAD_I32, {kText + 1}, RAD_BUF_PERSIST);
        l.coef = decl_b(b, nm.f("dit.windows%d.rotary", m), RAD_F32, {stream, kHeadDim});
        if (!l.joint || !l.cu || !l.restore || !l.text_cu || !l.coef) return RAD_E_INVAL;
        for (int a = 0; a < 3; ++a) {
            l.coef_op[a] = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, stream),
                              RAD_INT("n", kAxisRot + 2), RAD_STR("dtype", "f32")), RAD_NOWEIGHTS),
                              {l.pos[a]}, {l.coef});
            if (!l.coef_op[a]) return RAD_E_NOKERNEL;
        }
        return RAD_OK;
    }

    int declare_input(RadBuilder* b, rad_buf x_t, rad_buf lq) {
        input_x_t = x_t;
        input_lq = lq;
        const auto group = grp_model();
        latent = decl_b(b, "dit.latent", RAD_BF16, {4 * cap, 2 * kLatent});
        patches = decl_b(b, "dit.patches", RAD_BF16, {cap, kPatch});
        grid = decl_b(b, "dit.latent_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
        patch_grid = decl_b(b, "dit.patch_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
        vid_in_w = weight(b, "dit.vid_in.weight", "vid_in.proj.weight", RAD_BF16, {dims.width, kPatch}, group);
        vid_in_b = weight(b, "dit.vid_in.bias", "vid_in.proj.bias", RAD_BF16, {dims.width}, group);
        txt_in_w = weight(b, "dit.txt_in.weight", "txt_in.weight", RAD_BF16, {dims.width, dims.text_width}, group);
        txt_in_b = weight(b, "dit.txt_in.bias", "txt_in.bias", RAD_BF16, {dims.width}, group);
        positive = weight(b, "dit.positive", "pos_emb", RAD_BF16, {kText, dims.text_width}, group);
        if (!latent || !patches || !grid || !patch_grid || !vid_in_w || !vid_in_b || !txt_in_w || !txt_in_b || !positive)
            return RAD_E_INVAL;
        copy_noise = cast_op(b, 4 * cap, kLatent, "bf16", "bf16", x_t, latent);
        copy_lq = cast_op(b, 4 * cap, kLatent, "bf16", "bf16", lq, latent);
        pack = rw(b, RAD_OP(b, "s2d3d", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("C", 2 * kLatent),
                  RAD_INT("st", 1), RAD_INT("sh", 2), RAD_INT("sw", 2), RAD_STR("mode", "copy"),
                  RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {latent, grid}, {patches});
        vid_in = gemm_bias_op(b, cap, dims.width, kPatch, vid_in_w, vid_in_b, patches, x);
        txt_in = rw(b, RAD_OP(b, "gemm_nt_bias", RAD_PARAMS(RAD_RANGE("M", 1, kText), RAD_INT("N", dims.width),
                    RAD_INT("K", dims.text_width), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(txt_in_w, txt_in_b)),
                    {}, {x});
        return copy_noise && copy_lq && pack && vid_in && txt_in ? RAD_OK : RAD_E_NOKERNEL;
    }

    int declare_stream(RadBuilder* b, Names& nm, int i, const char* s, Stream& st) {
        const auto group = grp_layer(i);
        auto src = [&](const char* fmt) { return nm.ckpt(fmt, i, s); };
        auto dst = [&](const char* leaf) { return nm.f("dit.blocks.%d.%s.%s", i, s, leaf); };
        // A shift is table_add's one-row table, a scale or gate mul_weight's vector.
        auto ada = [&](const char* leaf, bool shift) {
            const char* from = nm.ckpt("blocks.%d.ada.%s.%s", i, s, leaf);
            return shift ? weight(b, dst(leaf), from, RAD_BF16, {1, dims.width}, group)
                         : weight(b, dst(leaf), from, RAD_BF16, {dims.width}, group);
        };
        st.attn_shift = ada("attn_shift", true);
        st.attn_scale = ada("attn_scale", false);
        st.attn_gate = ada("attn_gate", false);
        st.mlp_shift = ada("mlp_shift", true);
        st.mlp_scale = ada("mlp_scale", false);
        st.mlp_gate = ada("mlp_gate", false);
        st.out_bias = weight(b, dst("attn_out.bias"), src("blocks.%d.attn.proj_out.%s.bias"), RAD_BF16,
                             {1, dims.width}, group);
        // The q and k norms' gains, one copy a head.
        const char* gain = dst("qk_gain");
        const char* norm_q = src("blocks.%d.attn.norm_q.%s.weight");
        const char* norm_k = src("blocks.%d.attn.norm_k.%s.weight");
        // A ROWS map holds up to eight pieces; further maps extend it.
        const int64_t heads = dims.heads();
        for (int64_t p = 0; p < 2 * heads; p += 8) {
            RadNameMap m = map_base(gain, RAD_MAP_ROWS);
            for (int64_t j = p; j < std::min(p + 8, 2 * heads); ++j, ++m.n_src) {
                m.src[m.n_src] = j < heads ? norm_q : norm_k;
                m.src_index[m.n_src] = 0;
                m.src_rows[m.n_src] = kHeadDim;
            }
            RAD_ARCH_TRY(rad_decl_name_map(b, &m));
        }
        st.qk_gain = decl_w(b, gain, RAD_BF16, {2 * dims.width}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        if (!st.attn_shift || !st.attn_scale || !st.attn_gate || !st.mlp_shift || !st.mlp_scale ||
            !st.mlp_gate || !st.out_bias || !st.qk_gain) return RAD_E_INVAL;

        RAD_ARCH_TRY(st.qkv.declare(b, nm, g, dst("qkv"), 3 * dims.width, dims.width, RAD_SHARD_NONE, group,
                                    {src("blocks.%d.attn.proj_qkv.%s.weight")}, a_h, qkv, stream));
        RAD_ARCH_TRY(st.out.declare(b, nm, g, dst("attn_out"), dims.width, dims.width, RAD_SHARD_NONE, group,
                                    {src("blocks.%d.attn.proj_out.%s.weight")}, a_o, y, stream));
        RAD_ARCH_TRY(st.gate_up.declare(b, nm, g, dst("gate_up"), 2 * dims.ff, dims.width, RAD_SHARD_NONE, group,
                                        {src("blocks.%d.mlp.%s.proj_in_gate.weight"),
                                         src("blocks.%d.mlp.%s.proj_in.weight")},
                                        a_h, gu, stream, {dims.ff, dims.ff}));
        RAD_ARCH_TRY(st.down.declare(b, nm, g, dst("down"), dims.width, dims.ff, RAD_SHARD_NONE, group,
                                     {src("blocks.%d.mlp.%s.proj_out.weight")}, a_f, y, stream));

        st.attn_mul = mulw_op(b, stream, dims.width, st.attn_scale, a_h.x, a_h.x);
        st.attn_add = shift_op(b, st.attn_shift, a_h.x);
        st.gain = mulw_op(b, stream, 2 * dims.width, st.qk_gain, qk, qk);
        st.bias = shift_op(b, st.out_bias, y);
        st.attn_gated = mulw_op(b, stream, dims.width, st.attn_gate, y, y);
        st.mlp_mul = mulw_op(b, stream, dims.width, st.mlp_scale, a_h.x, a_h.x);
        st.mlp_add = shift_op(b, st.mlp_shift, a_h.x);
        st.mlp_gated = mulw_op(b, stream, dims.width, st.mlp_gate, y, y);
        return st.attn_mul && st.attn_add && st.gain && st.bias && st.attn_gated && st.mlp_mul &&
               st.mlp_add && st.mlp_gated ? RAD_OK : RAD_E_NOKERNEL;
    }

    int declare_block(RadBuilder* b, Names& nm, int i) {
        Block& blk = blocks[i];
        const Layout& l = layouts[i % 2];
        blk.mode = i % 2;
        blk.split = i < dims.mm_layers;
        blk.last = i == dims.blocks - 1;
        if (blk.split) {
            RAD_ARCH_TRY(declare_stream(b, nm, i, "vid", blk.vid));
            RAD_ARCH_TRY(declare_stream(b, nm, i, "txt", blk.txt));
        } else {
            RAD_ARCH_TRY(declare_stream(b, nm, i, "all", blk.vid));
        }
        RAD_ARCH_TRY(blk.q_h.declare(b, g, a_h, dims.width));
        RAD_ARCH_TRY(blk.q_o.declare(b, g, a_o, dims.width));
        RAD_ARCH_TRY(blk.q_f.declare(b, g, a_f, dims.ff));
        blk.norm = norm_op(b, stream, dims.width, 1e-5, x, a_h.x);
        blk.extract = cast_op(b, stream, 2 * dims.width, "bf16", "bf16", qkv, qk);
        blk.qk_norm = norm_op(b, stream * 2 * dims.heads(), kHeadDim, 1e-5, qk, qk);
        blk.rope = rw(b, RAD_OP(b, "wan_rope", RAD_PARAMS(RAD_RANGE("M", 1, stream), RAD_INT("heads", dims.heads()),
                      RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {qk, l.coef}, {qk});
        blk.store = cast_op(b, stream, 2 * dims.width, "bf16", "bf16", qk, qkv);
        blk.gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, joint),
                        RAD_INT("n", 3 * dims.width), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                        {qkv, l.joint}, {joint_qkv});
        blk.attention = rw(b, RAD_OP(b, "attn_dense", RAD_PARAMS(RAD_RANGE("M", 1, joint),
                           RAD_INT("head_dim", kHeadDim), RAD_INT("gqa", 1), RAD_INT("causal", 0),
                           RAD_STR("dtype", "bf16"), RAD_F64("scale", 1.0 / std::sqrt(double(kHeadDim))),
                           RAD_INT("max_seqlen", max_seqlen)), RAD_NOWEIGHTS),
                           {joint_qkv, l.cu}, {attended});
        // Every row it leaves is the mean's, so the destination is written, not read.
        blk.scatter = rows_op(b, "scatter_rows", joint, dims.width, {attended, l.restore}, {a_o.x});
        blk.mean = rows_op(b, "seg_mean", joint, dims.width, {a_o.x, l.text_cu}, {a_o.x});
        blk.attn_add = add_op(b, stream, dims.width, x, y, x);
        blk.mlp_norm = norm_op(b, stream, dims.width, 1e-5, x, a_h.x);
        blk.act = rw(b, RAD_OP(b, "act_mul", RAD_PARAMS(RAD_RANGE("M", 1, stream), RAD_INT("n", dims.ff),
                     RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {gu}, {a_f.x});
        blk.mlp_add = add_op(b, stream, dims.width, x, y, x);
        return blk.norm && blk.extract && blk.qk_norm && blk.rope && blk.store && blk.gather &&
               blk.attention && blk.scatter && blk.mean && blk.attn_add && blk.mlp_norm && blk.act &&
               blk.mlp_add ? RAD_OK : RAD_E_NOKERNEL;
    }

    int declare_head(RadBuilder* b, rad_buf x_t, rad_buf denoised) {
        const auto group = grp_model();
        output = denoised;
        out_norm = weight(b, "dit.vid_out.norm", "vid_out_norm.weight", RAD_BF16, {dims.width}, group);
        out_scale = weight(b, "dit.vid_out.scale", "vid_out_ada.out_scale", RAD_BF16, {dims.width}, group);
        out_shift = weight(b, "dit.vid_out.shift", "vid_out_ada.out_shift", RAD_BF16, {1, dims.width}, group);
        out_w = weight(b, "dit.vid_out.weight", "vid_out.proj.weight", RAD_BF16, {4 * kLatent, dims.width}, group);
        out_b = weight(b, "dit.vid_out.bias", "vid_out.proj.bias", RAD_BF16, {4 * kLatent}, group);
        packed = decl_b(b, "dit.vid_out.packed", RAD_BF16, {cap, 4 * kLatent});
        velocity = decl_b(b, "dit.vid_out.velocity", RAD_BF16, {4 * cap, kLatent});
        if (!out_norm || !out_scale || !out_shift || !out_w || !out_b || !packed || !velocity)
            return RAD_E_INVAL;
        // PyTorch rounds the scalar eps to the bf16 mean's dtype before adding it.
        head_norm = norm_op(b, cap, dims.width, rad_bf16_to_f32(rad_f32_to_bf16(1e-5f)), x, a_h.x);
        head_gain = mulw_op(b, cap, dims.width, out_norm, a_h.x, a_h.x);
        head_mul = mulw_op(b, cap, dims.width, out_scale, a_h.x, a_h.x);
        head_add = shift_op(b, out_shift, a_h.x);
        head = gemm_bias_op(b, cap, 4 * kLatent, dims.width, out_w, out_b, a_h.x, packed);
        unpack = rw(b, RAD_OP(b, "d2s3d", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("C", kLatent),
                    RAD_INT("st", 1), RAD_INT("sh", 2), RAD_INT("sw", 2), RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS), {packed, patch_grid}, {velocity});
        // The converter negated the head, so Euler's clean endpoint x_t - v is a sum.
        endpoint = add_op(b, 4 * cap, kLatent, x_t, velocity, denoised);
        return head_norm && head_gain && head_mul && head_add && head && unpack && endpoint
                   ? RAD_OK : RAD_E_NOKERNEL;
    }

    /* The per-stream steps below run over the visual rows [0, rows) and the text rows
     * [rows, rows + 58): once over both in a shared block, else once a stream. */
    void modulate(RadCtx* c, const Block& blk, int64_t rows, bool attn, bool text) const {
        auto issue = [&](const Stream& st, int64_t r0, int64_t n) {
            const auto h = brow_slice(a_h.x, r0, n, dims.width);
            RAD_ISSUE_N(c, attn ? st.attn_mul : st.mlp_mul, n, h, RAD_W(attn ? st.attn_scale : st.mlp_scale), h);
            RAD_ISSUE_N(c, attn ? st.attn_add : st.mlp_add, n, h, RAD_W(attn ? st.attn_shift : st.mlp_shift), h);
        };
        if (!blk.split && text) {
            issue(blk.vid, 0, rows + kText);
            return;
        }
        issue(blk.vid, 0, rows);
        if (text) issue(blk.split ? blk.txt : blk.vid, rows, kText);
    }

    void linear(RadCtx* c, const Block& blk, int64_t rows, LinearQ Stream::*lin, const ActQ& a,
                rad_buf out, bool text) const {
        if (!blk.split && text) {
            (blk.vid.*lin).step(c, a, out, rows + kText, 0, rows + kText);
            return;
        }
        (blk.vid.*lin).step(c, a, out, rows, 0, rows);
        if (text) ((blk.split ? blk.txt : blk.vid).*lin).step(c, a, out, rows + kText, rows, kText);
    }

    void gated(RadCtx* c, const Block& blk, int64_t rows, bool attn, bool text) const {
        auto issue = [&](const Stream& st, int64_t r0, int64_t n) {
            const auto u = brow_slice(y, r0, n, dims.width);
            if (attn) RAD_ISSUE_N(c, st.bias, n, u, RAD_W(st.out_bias), u);
            RAD_ISSUE_N(c, attn ? st.attn_gated : st.mlp_gated, n, u,
                        RAD_W(attn ? st.attn_gate : st.mlp_gate), u);
        };
        if (!blk.split && text) {
            issue(blk.vid, 0, rows + kText);
            return;
        }
        issue(blk.vid, 0, rows);
        if (text) issue(blk.split ? blk.txt : blk.vid, rows, kText);
    }

    void step_block(RadCtx* c, const Block& blk, int64_t rows) const {
        const Layout& l = layouts[blk.mode];
        const int64_t S = rows + kText, J = int64_t(l.host.joint.size()), copies = J - rows;
        // The last block's text output is never read: its text skips the modulation, the
        // projection out and the MLP.
        const int64_t R = blk.last ? rows : S;
        RAD_ISSUE_N(c, blk.norm, S, brows(x, S), brows(a_h.x, S));
        modulate(c, blk, rows, true, !blk.last);
        blk.q_h.step_n(c, S, 0, S);
        linear(c, blk, rows, &Stream::qkv, a_h, qkv, true);
        const auto q = brows(qk, S);
        RAD_ISSUE_N(c, blk.extract, S, bcol(qkv, 0, 2 * dims.width, S), q);
        RAD_ISSUE_N(c, blk.qk_norm, S * 2 * dims.heads(), q, q);
        RAD_ISSUE_N(c, blk.vid.gain, rows, brows(qk, rows), RAD_W(blk.vid.qk_gain), brows(qk, rows));
        {
            const Stream& t = blk.split ? blk.txt : blk.vid;
            const auto tq = brow_slice(qk, rows, kText, 2 * dims.width);
            RAD_ISSUE_N(c, t.gain, kText, tq, RAD_W(t.qk_gain), tq);
        }
        RAD_ISSUE_N(c, blk.rope, S, bcol(qk, 0, dims.width, S), bcol(qk, dims.width, dims.width, S), brows(l.coef, S));
        RAD_ISSUE_N(c, blk.store, S, q, bcol(qkv, 0, 2 * dims.width, S));
        RAD_ISSUE_N(c, blk.gather, J, brows(qkv, S), brows(l.joint, J), brows(joint_qkv, J));
        RAD_ISSUE_N(c, blk.attention, J, bcol(joint_qkv, 0, dims.width, J), bcol(joint_qkv, dims.width, dims.width, J),
                    bcol(joint_qkv, 2 * dims.width, dims.width, J), brows(l.cu, l.host.cu.size()), brows(attended, J));
        RAD_ISSUE_N(c, blk.scatter, J, brows(attended, J), brows(l.restore, J), brows(a_o.x, J + kText));
        RAD_ISSUE_N(c, blk.mean, copies, brow_slice(a_o.x, S, copies, dims.width), brows(l.text_cu, kText + 1),
                    brow_slice(a_o.x, rows, kText, dims.width));
        blk.q_o.step_n(c, R, 0, R);
        linear(c, blk, rows, &Stream::out, a_o, y, !blk.last);
        gated(c, blk, rows, true, !blk.last);
        RAD_ISSUE_N(c, blk.attn_add, R, brows(x, R), brows(y, R), brows(x, R));

        RAD_ISSUE_N(c, blk.mlp_norm, R, brows(x, R), brows(a_h.x, R));
        modulate(c, blk, rows, false, !blk.last);
        blk.q_h.step_n(c, R, 0, R);
        linear(c, blk, rows, &Stream::gate_up, a_h, gu, !blk.last);
        RAD_ISSUE_N(c, blk.act, R, bcol(gu, 0, dims.ff, R), bcol(gu, dims.ff, dims.ff, R), brows(a_f.x, R));
        blk.q_f.step_n(c, R, 0, R);
        linear(c, blk, rows, &Stream::down, a_f, y, !blk.last);
        gated(c, blk, rows, false, !blk.last);
        RAD_ISSUE_N(c, blk.mlp_add, R, brows(x, R), brows(y, R), brows(x, R));
    }

    int step_head(RadCtx* c, int64_t rows) const {
        const auto h = brows(a_h.x, rows);
        RAD_ISSUE_N(c, head_norm, rows, brows(x, rows), h);
        RAD_ISSUE_N(c, head_gain, rows, h, RAD_W(out_norm), h);
        RAD_ISSUE_N(c, head_mul, rows, h, RAD_W(out_scale), h);
        RAD_ISSUE_N(c, head_add, rows, h, RAD_W(out_shift), h);
        RAD_ISSUE_N(c, head, rows, h, RAD_W(out_w), RAD_W(out_b), RAD_NONE, brows(packed, rows));
        RAD_ISSUE_N(c, unpack, rows, brows(packed, rows), RAD_B(patch_grid), brows(velocity, 4 * rows));
        RAD_ISSUE_N(c, endpoint, 4 * rows, brows(input_x_t, 4 * rows), brows(velocity, 4 * rows),
                    brows(output, 4 * rows));
        return RAD_OK;
    }
};

} // namespace seedvr2
