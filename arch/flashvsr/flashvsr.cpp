/* flashvsr -- FlashVSR+ (ruchangyao/FlashVSR_plus, its turbo variant): one-step streaming video
 * super-resolution. A restoration model (abi/rad_builder.h, RadRestorationDecl): a clip runs in
 * consecutive windows of 16 frames whose state carries from one window to the next, and a still
 * runs as a clip of one picture.
 *
 * ============================== THE MODEL ==============================
 *
 * A window stages 22 frames of the upscaled clip, the 5 before its 16 and the one after, a frame
 * outside the clip standing in for the nearest inside; its decoder writes 16 frames trailing those
 * by 3 (clip_history 5, clip_delay 3). Each frame is padded to whole 128s by repeating its edges,
 * and the output cropped back.
 *
 *   LQ projection  LQ_proj_in: the frames' 16 x 16 pixel cells (768 channels) through conv1, a
 *                  4 x 3 x 3 Conv3d of temporal stride 2 (2048), then conv2 alike (3072), each
 *                  over cells padded by repeating the edge and followed by norm1 / norm2 (the
 *                  row to unit L2, times sqrt(n) and the gain) and SiLU, then linear_layers.0 to
 *                  1536: one condition grid a latent frame, 4 a window. The 22 frames give 10
 *                  conv1 outputs, of which conv2's 4 read [2k, 2k + 4).
 *   transformer    Wan 2.1 1.3B: 30 blocks of 1536 (12 heads of 128, FFN 8960, q/k RMS-normed,
 *                  Wan's three-axis rotary), the noise latent [4, H/8, W/8, 16] in 1 x 2 x 2
 *                  patches plus the condition grids in, one step at timestep 1000 with the
 *                  release's fixed prompt (posi_prompt.pth through text_embedding). Self-
 *                  attention is block-sparse: the tokens in windows of 2 frames x 8 x 8 (128),
 *                  the window means of queries and keys scored against the key windows within
 *                  `radius` windows spatially, over this window's two halves and `keep` grids of
 *                  keys and values cached from the windows before (radius 5, keep 3 in every
 *                  sixth block; 1 and 1 otherwise), each head keeping the key windows above its
 *                  (2.5 G^2 - 1)-th best probability (G windows a half) and attending to their
 *                  tokens. The rotary time counts across windows (4 a window).
 *   step           latent = noise - v, one Euler step from sigma 1 to 0.
 *   decoder        TCDecoder (TAEHV's decoder): a latent frame's 16 channels beside the 8 x 8 x 4
 *                  cells of the 4 staged frames it covers, both through a 3-to-3 tanh clamp, then
 *                  two convolutions, three groups of three MemBlocks (each convolving its input
 *                  beside its previous frame's) at 1, 2 and 4 times the latent's side, TGrow
 *                  between them (a 1 x 1 convolution read 2x-upsampled, its channels split into
 *                  1, 2 and 2 frames), and the RGB head: 4 frames a latent frame, 2 x - 1.
 *
 * The residual stream runs in window order, token n at window n / 128 (temporal half, window row,
 * window column) and slot n % 128 (frame, row, column within the window), so attention reads
 * contiguous blocks. The patch embedding is gathered into that order and the velocity gathered
 * out of it; the rotary table is written in it.
 *
 * A pass is one window: VENCODE stages the padded frames and draws the noise, VSTEP runs the LQ
 * projection and the transformer, VDECODE the decoder. A still's COND, DENOISE and DECODE do the
 * same with all 22 frames the picture, its output the fourth decoded frame (clip frame 0).
 * rad-convert reads the release (core/format/checkpoint.cpp, open_flashvsr).
 *
 * The stream keeps per block the cached key and value grids, and per MemBlock its previous input
 * frame, in persistent buffers; everything else is transient and shared.
 */
#include <arch/rad_arch.h>
#include "rad_wan_dit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace fvsr {

using namespace rad::arch;

enum : int64_t {
    kD = 1536,
    kHeads = 12,
    kHd = 128,
    kFF = 8960,
    kLayers = 30,
    kC = 16,            /* latent channels */
    kText = 512,
    kTextDim = 4096,
    kWin = 128,         /* tokens a window: 2 frames of 8 x 8 */
    kFrames = 16,       /* output frames a window */
    kStaged = 22,
    kHistory = 5,
    kDelay = 3,
    kLatFrames = 4,
    kFeat = 10,         /* conv1 outputs a window */
    kCell = 768,        /* a 16 x 16 RGB cell */
    kC1 = 2048,
    kC2 = 3072,
    kStem = 784,        /* 4 frames' 8 x 8 RGB cells and the 16 latent channels */
    kLatScale = 8,
    kCtl = 32,          /* the control words leading the index table */
};

enum : int { kGrpLq = 900, kGrpTop = 950, kGrpDec = 1000 };

static int64_t up128(int64_t v) { return (v + 127) / 128 * 128; }

/* A pass's sizes: the picture's, padded to 128s, in latents (/8) and in tokens (/16). */
struct Size {
    int64_t H = 0, W = 0, Hp = 0, Wp = 0, hl = 0, wl = 0, h = 0, w = 0;
    int64_t P = 0;      /* LQ cells padded by one a side */
    int64_t G = 0;      /* windows a temporal half */
    int64_t N = 0;      /* tokens */
    int64_t GW = 0;     /* rows of a grid of windows */
    bool still = false;
};

static Size size_of(int64_t H, int64_t W, bool still) {
    Size s;
    s.H = H;
    s.W = W;
    s.Hp = up128(H);
    s.Wp = up128(W);
    s.hl = s.Hp / 8;
    s.wl = s.Wp / 8;
    s.h = s.Hp / 16;
    s.w = s.Wp / 16;
    s.P = (s.h + 2) * (s.w + 2);
    s.G = (s.h / 8) * (s.w / 8);
    s.N = kLatFrames * s.h * s.w;
    s.GW = s.G * kWin;
    s.still = still;
    return s;
}

/* Where each table sits in the index buffer, after the kCtl control words:
 *   [0, 2) {0, N}, the transformer's sequence    [2, 5) {22, Hp, Wp}, the staged frames
 *   [5, 8) {4, hl, wl}, the latent               [8, 11) {4, h + 2, w + 2}, the padded LQ cells
 *   [11, 14) {4, Hp, Wp}, a decoder frame's      [14] 1, [15] 0, [16, 18) {0, 4 hl wl}: the
 *   staged frames                                noise's flag, lane and rows; [18, 20) seed 0,
 *                                                a still's */
struct Tables {
    int64_t pix = 0, cell = 0, repad = 0, crop = 0, perm = 0, unpatch = 0, out = 0, total = 0;
};

static Tables tables_of(const Size& s) {
    Tables t;
    int64_t at = kCtl;
    auto put = [&](int64_t n) { const int64_t o = at; at += n; return o; };
    t.pix = put(s.Hp * s.Wp);
    t.cell = put(kStaged * s.P);
    t.repad = put(s.P);
    t.crop = put(s.h * s.w);
    t.perm = put(s.N);
    t.unpatch = put(kLatFrames * s.hl * s.wl);
    t.out = put(s.H * s.W);
    t.total = at;
    return t;
}

struct Layer {
    int        keep = 1, radius = 1;
    int64_t    topk_scale = 0;
    rad_weight mod = 0, q = 0, qb = 0, kv = 0, kvb = 0, o = 0, ob = 0, nq = 0, nk = 0;
    rad_weight n3w = 0, n3b = 0, cq = 0, cqb = 0, ck = 0, ckb = 0, cv = 0, cvb = 0, co = 0;
    rad_weight cob = 0, cnq = 0, cnk = 0, up = 0, upb = 0, down = 0, downb = 0;
    rad_buf    cache = 0;
    rad_op     op_mod = 0, op_ln1 = 0, op_sh1 = 0, op_q = 0, op_kv = 0, op_qn = 0, op_qg = 0;
    rad_op     op_kn = 0, op_kg = 0, op_rope = 0, op_hist = 0, op_pq = 0, op_pk = 0, op_sel = 0;
    rad_op     op_attn = 0, op_o = 0, op_g1 = 0, op_keep = 0, op_ln3 = 0, op_cq = 0, op_cqn = 0;
    rad_op     op_cqg = 0, op_ck = 0, op_ckn = 0, op_ckg = 0, op_cv = 0, op_xattn = 0, op_co = 0;
    rad_op     op_ln2 = 0, op_sh2 = 0, op_up = 0, op_down = 0, op_g2 = 0;
    int        hist = 0;    /* grids the cache holds, at its tail */
};

/* A MemBlock's three convolutions and its carry, the previous frame's input. */
struct Mem {
    rad_weight w[3] = {}, b[3] = {};
    rad_buf    carry = 0;
    rad_op     op_zero = 0;
};

struct MemOps { rad_op pair_x = 0, pair_c = 0, keep = 0, c0 = 0, r0 = 0, c2 = 0, r2 = 0, c4 = 0, add = 0, relu = 0; };

struct Final { rad_op relu = 0, c24 = 0, r24 = 0, c26 = 0, rgb = 0, crop = 0, bytes = 0, still = 0; };

/* One latent frame of the decoder; ops declared a frame, so the planner sees each one's buffers in
 * program order. */
struct DecFrame {
    rad_op s2d = 0, lat = 0, clamp = 0, c1 = 0, r1 = 0, c3 = 0, r3 = 0, grow1 = 0, proj1 = 0;
    MemOps g1[3], g2[3], g3[2][3];
    rad_op grow2[2] = {}, proj2[2] = {}, grow3[2][2] = {}, proj3[2][2] = {};
    Final  fin[2][2];
};

struct Model {
    Names   nm{""};
    int64_t side = 0;
    Size    max{};
    Tables  max_t{};

    rad_weight w_freq = 0, w_te0 = 0, w_te0b = 0, w_te2 = 0, w_te2b = 0, w_tp = 0, w_tpb = 0;
    rad_weight w_prompt = 0, w_tx0 = 0, w_tx0b = 0, w_tx2 = 0, w_tx2b = 0;
    rad_weight w_patch = 0, w_patchb = 0, w_hmod = 0, w_head = 0, w_headb = 0;
    rad_weight w_c1 = 0, w_c1b = 0, w_n1 = 0, w_c2 = 0, w_c2b = 0, w_n2 = 0, w_lin = 0, w_linb = 0;
    rad_weight w_d1 = 0, w_d1b = 0, w_d3 = 0, w_d3b = 0, w_g1 = 0, w_g1b = 0, w_p1 = 0, w_p1b = 0;
    rad_weight w_g2[2] = {}, w_g2b[2] = {}, w_p2 = 0, w_p2b = 0, w_g3[2] = {}, w_g3b[2] = {};
    rad_weight w_p3 = 0, w_p3b = 0, w_d24 = 0, w_d24b = 0, w_d26 = 0, w_d26b = 0;
    Mem        mem[3][3];

    rad_buf b_idx = 0, b_rope = 0, b_pix = 0, b_lat = 0, b_out = 0, b_clip = 0;
    rad_buf b_pixf = 0, b_u = 0, b_up = 0, b_x1 = 0, b_y1 = 0, b_y1n = 0, b_f = 0, b_x2 = 0;
    rad_buf b_y2 = 0, b_z2 = 0, b_z2n = 0, b_cond = 0;
    rad_buf b_t1 = 0, b_temb = 0, b_t2 = 0, b_tproj = 0, b_th = 0, b_text = 0;
    rad_buf b_pat = 0, b_xr = 0, b_x = 0, b_z = 0, b_q = 0, b_kvcat = 0, b_nrm = 0, b_pq = 0;
    rad_buf b_pk = 0, b_prob = 0, b_mask = 0, b_att = 0, b_ff = 0, b_ck = 0, b_cv = 0, b_mod = 0;
    rad_buf b_hmod = 0, b_vel = 0, b_vlat = 0;
    rad_buf b_s0 = 0, b_s1 = 0, b_a0 = 0, b_xd[3] = {}, b_pair[3] = {}, b_ma[3] = {}, b_mb[3] = {};
    rad_buf b_r1 = 0, b_r2 = 0, b_r3 = 0, b_x4 = 0, b_d24 = 0, b_rgb = 0, b_rgb2 = 0, b_rgb3 = 0;

    rad_op op_affine[kStaged] = {}, op_stage[kStaged] = {}, op_noise = 0;
    rad_op op_s2d_pix = 0, op_cellpad = 0, op_s2d1[kFeat] = {}, op_conv1[kFeat] = {};
    rad_op op_norm1[kFeat] = {}, op_repad[kFeat] = {};
    rad_op op_s2d2[kLatFrames] = {}, op_conv2[kLatFrames] = {}, op_crop2[kLatFrames] = {};
    rad_op op_norm2[kLatFrames] = {}, op_lin[kLatFrames] = {};
    rad_op op_t1 = 0, op_t1s = 0, op_temb = 0, op_t2 = 0, op_tproj = 0, op_th = 0, op_text = 0;
    rad_op op_patch_s2d = 0, op_patch = 0, op_order = 0;
    rad_op op_hmod = 0, op_hln = 0, op_hsh = 0, op_head = 0, op_unpatch = 0, op_step = 0;
    DecFrame dec[kLatFrames];
    Layer    layer[kLayers];

    /* Host tables, pinned so the copies to the card are asynchronous: the index table, then the
     * rotary table [N, 128] (cos, sin of each pair). */
    int32_t* host = nullptr;
    float*   host_rope = nullptr;
    Size     cur{};
    bool     have_cur = false;   /* the tables hold `cur`'s */
    int64_t  rope_offset = -1;
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== declare */
static rad_weight wt(RadBuilder* b, Model& m, const char* src, std::initializer_list<int64_t> shape,
                     int grp) {
    const char* dn = m.nm.f("fv.%s", src);
    if (map_copy(b, dn, src) < 0) return 0;
    return decl_w(b, dn, RAD_BF16, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
}

/* Rows [first, first + rows) of a checkpoint tensor as a weight of `shape`. */
static rad_weight wt_rows(RadBuilder* b, Model& m, const char* src, int first, int64_t rows,
                          std::initializer_list<int64_t> shape, int grp) {
    const char* dn = m.nm.f("fv.%s.rows%d", src, first);
    if (map_rows(b, dn, { { src, first, rows } }) < 0) return 0;
    return decl_w(b, dn, RAD_BF16, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
}

static rad_op gemm(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w, rad_weight bias,
                   std::initializer_list<rad_buf> reads, rad_buf y, const char* act = "none") {
    return rw(b, RAD_OP(b, "gemm_nt_bias",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                   RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                        RAD_WEIGHTS(w, bias)),
              reads, { y });
}

static rad_op conv(RadBuilder* b, int64_t px, int64_t cin, int64_t cout, int64_t k, int64_t up,
                   rad_weight w, rad_weight bias, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "conv2d_nhwc",
                        RAD_PARAMS(RAD_RANGE("M", 1, px), RAD_INT("cin", cin), RAD_INT("cout", cout),
                                   RAD_INT("k", k), RAD_INT("stride", 1), RAD_STR("pad", "same"),
                                   RAD_INT("up", up), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w, bias)),
              { x }, { y });
}

static rad_op gather(RadBuilder* b, int64_t rows, int64_t n, const char* dtype,
                     std::initializer_list<rad_buf> reads, rad_buf y) {
    return rw(b, RAD_OP(b, "gather_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", dtype)),
                        RAD_NOWEIGHTS),
              reads, { y });
}

static rad_op s2d(RadBuilder* b, int64_t rows, int64_t C, int64_t st, int64_t sp,
                  std::initializer_list<rad_buf> reads, rad_buf y) {
    return rw(b, RAD_OP(b, "s2d3d",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("C", C), RAD_INT("st", st),
                                   RAD_INT("sh", sp), RAD_INT("sw", sp), RAD_STR("mode", "copy"),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              reads, { y });
}

static rad_op l2norm(RadBuilder* b, int64_t rows, int64_t n, rad_weight gain, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "l2norm_chan",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("act", "silu"),
                                   RAD_STR("dtype", "bf16"), RAD_INT("round_length", 1)),
                        RAD_WEIGHTS(gain)),
              { x }, { y });
}

static rad_op norm_op(RadBuilder* b, const char* op, int64_t rows, std::initializer_list<rad_buf> reads,
                      rad_buf y) {
    return rw(b, RAD_OP(b, op,
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", kD), RAD_F64("eps", 1e-6),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              reads, { y });
}

static rad_op gate(RadBuilder* b, int64_t rows, rad_buf y, rad_buf g, rad_buf cu, rad_buf x) {
    return rw(b, RAD_OP(b, "gate_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", kD),
                                   RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                        RAD_NOWEIGHTS),
              { y, g, cu, x }, { x });
}

static rad_op table_add(RadBuilder* b, int64_t n, int64_t L, rad_weight t, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "table_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", n), RAD_INT("L", L),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(t)),
              { x }, { y });
}

static rad_op attn_sparse(RadBuilder* b, int64_t rows, std::initializer_list<rad_buf> reads, rad_buf y) {
    return rw(b, RAD_OP(b, "attn_block_sparse",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("heads", kHeads),
                                   RAD_INT("head_dim", kHd), RAD_INT("block", kWin),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              reads, { y });
}

static int declare_layer(RadBuilder* b, Model& m, int l) {
    Layer& L = m.layer[l];
    const Size& s = m.max;
    const int64_t N = s.N, D = kD;
    L.keep = l % 6 == 0 ? 3 : 1;
    L.radius = l % 6 == 0 ? 5 : 1;
    auto w = [&](const char* leaf, std::initializer_list<int64_t> shape) {
        return wt(b, m, m.nm.ckpt("blocks.%d.%s", l, leaf), shape, l);
    };
    L.mod = w("modulation", { 1, 6 * D });
    L.q = w("self_attn.q.weight", { D, D });
    L.qb = w("self_attn.q.bias", { D });
    {
        const char* kv = m.nm.f("fv.blocks.%d.self_attn.kv.weight", l);
        const char* kvb = m.nm.f("fv.blocks.%d.self_attn.kv.bias", l);
        RAD_ARCH_TRY(map_concat(b, kv, { m.nm.ckpt("blocks.%d.self_attn.k.weight", l),
                                         m.nm.ckpt("blocks.%d.self_attn.v.weight", l) }));
        RAD_ARCH_TRY(map_concat(b, kvb, { m.nm.ckpt("blocks.%d.self_attn.k.bias", l),
                                          m.nm.ckpt("blocks.%d.self_attn.v.bias", l) }));
        L.kv = decl_w(b, kv, RAD_BF16, { 2 * D, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        L.kvb = decl_w(b, kvb, RAD_BF16, { 2 * D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }
    L.o = w("self_attn.o.weight", { D, D });
    L.ob = w("self_attn.o.bias", { D });
    L.nq = w("self_attn.norm_q.weight", { D });
    L.nk = w("self_attn.norm_k.weight", { D });
    L.n3w = w("norm3.weight", { D });
    L.n3b = w("norm3.bias", { D });
    L.cq = w("cross_attn.q.weight", { D, D });
    L.cqb = w("cross_attn.q.bias", { D });
    L.ck = w("cross_attn.k.weight", { D, D });
    L.ckb = w("cross_attn.k.bias", { D });
    L.cv = w("cross_attn.v.weight", { D, D });
    L.cvb = w("cross_attn.v.bias", { D });
    L.co = w("cross_attn.o.weight", { D, D });
    L.cob = w("cross_attn.o.bias", { D });
    L.cnq = w("cross_attn.norm_q.weight", { D });
    L.cnk = w("cross_attn.norm_k.weight", { D });
    L.up = w("ffn.0.weight", { kFF, D });
    L.upb = w("ffn.0.bias", { kFF });
    L.down = w("ffn.2.weight", { D, kFF });
    L.downb = w("ffn.2.bias", { D });
    if (!L.mod || !L.q || !L.qb || !L.kv || !L.kvb || !L.o || !L.ob || !L.nq || !L.nk || !L.n3w ||
        !L.n3b || !L.cq || !L.cqb || !L.ck || !L.ckb || !L.cv || !L.cvb || !L.co || !L.cob ||
        !L.cnq || !L.cnk || !L.up || !L.upb || !L.down || !L.downb)
        return RAD_E_INVAL;
    L.cache = decl_b(b, m.nm.f("fv.blocks.%d.kv_cache", l), RAD_BF16, { L.keep * s.GW, 2 * D },
                     RAD_BUF_PERSIST);
    if (!L.cache) return RAD_E_INVAL;

    L.op_mod = table_add(b, 6 * D, 1, L.mod, m.b_tproj, m.b_mod);
    L.op_ln1 = rw(b, RAD_OP(b, "ln_mod", RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D),
                                                    RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { m.b_x, m.b_mod, m.b_idx }, { m.b_z });
    L.op_sh1 = add_op(b, N, D, m.b_z, m.b_mod, m.b_z);
    L.op_q = gemm(b, N, D, D, L.q, L.qb, { m.b_z }, m.b_q);
    L.op_kv = gemm(b, N, 2 * D, D, L.kv, L.kvb, { m.b_z }, m.b_kvcat);
    L.op_qn = norm_op(b, "rmsnorm_p", N, { m.b_q }, m.b_nrm);
    L.op_qg = mulw_op(b, N, D, L.nq, m.b_nrm, m.b_q);
    L.op_kn = norm_op(b, "rmsnorm_p", N, { m.b_kvcat }, m.b_nrm);
    L.op_kg = mulw_op(b, N, D, L.nk, m.b_nrm, m.b_kvcat);
    L.op_rope = rw(b, RAD_OP(b, "wan_rope", RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("heads", kHeads),
                                                       RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_q, m.b_kvcat, m.b_rope }, { m.b_q, m.b_kvcat });
    L.op_hist = cast_op(b, L.keep * s.GW, 2 * D, "bf16", "bf16", L.cache, m.b_kvcat);
    auto pool = [&](int64_t rows, rad_buf x, rad_buf y) {
        return rw(b, RAD_OP(b, "pool_rows", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", D),
                                                       RAD_INT("k", kWin), RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                  { x }, { y });
    };
    L.op_pq = pool(N, m.b_q, m.b_pq);
    L.op_pk = pool((L.keep + 2) * s.GW, m.b_kvcat, m.b_pk);
    L.op_sel = rw(b, RAD_OP(b, "attn_block_select",
                            RAD_PARAMS(RAD_RANGE("M", 1, 2 * s.G), RAD_INT("heads", kHeads),
                                       RAD_INT("head_dim", kHd), RAD_INT("grid_h", s.h / 8),
                                       RAD_INT("grid_w", s.w / 8), RAD_INT("radius", L.radius),
                                       RAD_INT("topk", (int64_t)std::floor(2.5 * s.G * s.G) - 1)),
                            RAD_NOWEIGHTS),
                  { m.b_pq, m.b_pk }, { m.b_prob, m.b_mask });
    L.op_attn = attn_sparse(b, N, { m.b_q, m.b_kvcat, m.b_mask }, m.b_att);
    L.op_o = gemm(b, N, D, D, L.o, L.ob, { m.b_att }, m.b_z);
    L.op_g1 = gate(b, N, m.b_z, m.b_mod, m.b_idx, m.b_x);
    L.op_keep = cast_op(b, L.keep * s.GW, 2 * D, "bf16", "bf16", m.b_kvcat, L.cache);
    L.op_ln3 = rw(b, RAD_OP(b, "layernorm", RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D),
                                                       RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(L.n3w, L.n3b)),
                  { m.b_x }, { m.b_z });
    L.op_cq = gemm(b, N, D, D, L.cq, L.cqb, { m.b_z }, m.b_q);
    L.op_cqn = norm_op(b, "rmsnorm_p", N, { m.b_q }, m.b_nrm);
    L.op_cqg = mulw_op(b, N, D, L.cnq, m.b_nrm, m.b_q);
    L.op_ck = gemm(b, kText, D, D, L.ck, L.ckb, { m.b_text }, m.b_ck);
    L.op_ckn = norm_op(b, "rmsnorm_p", kText, { m.b_ck }, m.b_nrm);
    L.op_ckg = mulw_op(b, kText, D, L.cnk, m.b_nrm, m.b_ck);
    L.op_cv = gemm(b, kText, D, D, L.cv, L.cvb, { m.b_text }, m.b_cv);
    L.op_xattn = attn_sparse(b, N, { m.b_q, m.b_ck, m.b_cv }, m.b_att);
    L.op_co = gemm(b, N, D, D, L.co, L.cob, { m.b_att, m.b_x }, m.b_x);
    L.op_ln2 = rw(b, RAD_OP(b, "ln_mod", RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D),
                                                    RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { m.b_x, m.b_mod, m.b_idx }, { m.b_z });
    L.op_sh2 = add_op(b, N, D, m.b_z, m.b_mod, m.b_z);
    L.op_up = gemm(b, N, kFF, D, L.up, L.upb, { m.b_z }, m.b_ff, "gelu_tanh");
    L.op_down = gemm(b, N, D, kFF, L.down, L.downb, { m.b_ff }, m.b_z);
    L.op_g2 = gate(b, N, m.b_z, m.b_mod, m.b_idx, m.b_x);
    for (rad_op o : { L.op_mod, L.op_ln1, L.op_sh1, L.op_q, L.op_kv, L.op_qn, L.op_qg, L.op_kn,
                      L.op_kg, L.op_rope, L.op_hist, L.op_pq, L.op_pk, L.op_sel, L.op_attn, L.op_o,
                      L.op_g1, L.op_keep, L.op_ln3, L.op_cq, L.op_cqn, L.op_cqg, L.op_ck, L.op_ckn,
                      L.op_ckg, L.op_cv, L.op_xattn, L.op_co, L.op_ln2, L.op_sh2, L.op_up,
                      L.op_down, L.op_g2 })
        if (!o) return RAD_E_INVAL;
    return RAD_OK;
}

/* A group's MemBlocks at `px` pixels of `ch` channels, over the group's input x. */
static int declare_mems(RadBuilder* b, Model& m, int g, int64_t px, int64_t ch, MemOps* ops) {
    for (int j = 0; j < 3; ++j) {
        const Mem& M = m.mem[g][j];
        MemOps& o = ops[j];
        o.pair_x = cast_op(b, px, ch, "bf16", "bf16", m.b_xd[g], m.b_pair[g]);
        o.pair_c = cast_op(b, px, ch, "bf16", "bf16", M.carry, m.b_pair[g]);
        o.keep = cast_op(b, px, ch, "bf16", "bf16", m.b_xd[g], M.carry);
        o.c0 = conv(b, px, 2 * ch, ch, 3, 1, M.w[0], M.b[0], m.b_pair[g], m.b_ma[g]);
        o.r0 = unary(b, "relu", px, ch, m.b_ma[g], m.b_ma[g]);
        o.c2 = conv(b, px, ch, ch, 3, 1, M.w[1], M.b[1], m.b_ma[g], m.b_mb[g]);
        o.r2 = unary(b, "relu", px, ch, m.b_mb[g], m.b_mb[g]);
        o.c4 = conv(b, px, ch, ch, 3, 1, M.w[2], M.b[2], m.b_mb[g], m.b_ma[g]);
        o.add = add_op(b, px, ch, m.b_xd[g], m.b_ma[g], m.b_xd[g]);
        o.relu = unary(b, "relu", px, ch, m.b_xd[g], m.b_xd[g]);
        for (rad_op h : { o.pair_x, o.pair_c, o.keep, o.c0, o.r0, o.c2, o.r2, o.c4, o.add, o.relu })
            if (!h) return RAD_E_INVAL;
    }
    return RAD_OK;
}

static int declare_final(RadBuilder* b, Model& m, Final& f, bool still) {
    const int64_t px = m.side * m.side;
    f.relu = unary(b, "relu", px, 128, m.b_x4, m.b_x4);
    f.c24 = conv(b, px, 128, 128, 3, 1, m.w_d24, m.w_d24b, m.b_x4, m.b_d24);
    f.r24 = unary(b, "relu", px, 128, m.b_d24, m.b_d24);
    f.c26 = conv(b, px, 128, 3, 3, 1, m.w_d26, m.w_d26b, m.b_d24, m.b_rgb);
    auto affine = [&](rad_buf y) {
        return rw(b, RAD_OP(b, "chan_affine",
                            RAD_PARAMS(RAD_RANGE("M", 1, px), RAD_INT("n", 3), RAD_STR("mul", "2 2 2"),
                                       RAD_STR("add", "-1 -1 -1"), RAD_STR("mode", "fma"),
                                       RAD_STR("dtype", "bf16"), RAD_INT("round", 0)),
                            RAD_NOWEIGHTS),
                  { m.b_rgb }, { y });
    };
    f.rgb = affine(m.b_rgb2);
    f.crop = gather(b, px, 3, "bf16", { m.b_rgb2, m.b_idx }, m.b_rgb3);
    f.bytes = unary(b, "to_rgba8", px, 3, m.b_rgb3, m.b_clip);
    if (still) f.still = affine(m.b_out);
    for (rad_op h : { f.relu, f.c24, f.r24, f.c26, f.rgb, f.crop, f.bytes })
        if (!h) return RAD_E_INVAL;
    return still && !f.still ? RAD_E_INVAL : RAD_OK;
}

static int declare_decoder(RadBuilder* b, Model& m) {
    const int64_t hl2 = m.max.hl * m.max.wl;
    const char* d = "TCDecoder.decoder";
    auto w = [&](const char* leaf, std::initializer_list<int64_t> shape) {
        return wt(b, m, m.nm.ckpt("%s.%s", d, leaf), shape, kGrpDec);
    };
    m.w_d1 = w("1.weight", { 512, kStem, 3, 3 });
    m.w_d1b = w("1.bias", { 512 });
    m.w_d3 = w("3.weight", { 512, 512, 3, 3 });
    m.w_d3b = w("3.bias", { 512 });
    m.w_g1 = w("9.conv.weight", { 512, 512, 1, 1 });
    m.w_g1b = w("9.conv.bias", { 512 });
    m.w_p1 = w("10.weight", { 256, 512, 3, 3 });
    m.w_p1b = w("10.bias", { 256 });
    for (int p = 0; p < 2; ++p) {
        m.w_g2[p] = wt_rows(b, m, m.nm.ckpt("%s.15.conv.weight", d), p * 256, 256, { 256, 256, 1, 1 }, kGrpDec);
        m.w_g2b[p] = wt_rows(b, m, m.nm.ckpt("%s.15.conv.bias", d), p * 256, 256, { 256 }, kGrpDec);
        m.w_g3[p] = wt_rows(b, m, m.nm.ckpt("%s.21.conv.weight", d), p * 128, 128, { 128, 128, 1, 1 }, kGrpDec);
        m.w_g3b[p] = wt_rows(b, m, m.nm.ckpt("%s.21.conv.bias", d), p * 128, 128, { 128 }, kGrpDec);
        if (!m.w_g2[p] || !m.w_g2b[p] || !m.w_g3[p] || !m.w_g3b[p]) return RAD_E_INVAL;
    }
    m.w_p2 = w("16.weight", { 128, 256, 3, 3 });
    m.w_p2b = w("16.bias", { 128 });
    m.w_p3 = w("22.weight", { 128, 128, 3, 3 });
    m.w_p3b = w("22.bias", { 128 });
    m.w_d24 = w("24.weight", { 128, 128, 3, 3 });
    m.w_d24b = w("24.bias", { 128 });
    m.w_d26 = w("26.weight", { 3, 128, 3, 3 });
    m.w_d26b = w("26.bias", { 3 });
    if (!m.w_d1 || !m.w_d1b || !m.w_d3 || !m.w_d3b || !m.w_g1 || !m.w_g1b || !m.w_p1 || !m.w_p1b ||
        !m.w_p2 || !m.w_p2b || !m.w_p3 || !m.w_p3b || !m.w_d24 || !m.w_d24b || !m.w_d26 || !m.w_d26b)
        return RAD_E_INVAL;
    static const int kFirst[3] = { 5, 11, 17 };
    static const int64_t kCh[3] = { 512, 256, 128 };
    for (int g = 0; g < 3; ++g) {
        const int64_t ch = kCh[g], px = hl2 << (2 * g);
        for (int j = 0; j < 3; ++j) {
            Mem& M = m.mem[g][j];
            for (int c = 0; c < 3; ++c) {
                M.w[c] = w(m.nm.ckpt("%d.conv.%d.weight", kFirst[g] + j, 2 * c), { ch, c ? ch : 2 * ch, 3, 3 });
                M.b[c] = w(m.nm.ckpt("%d.conv.%d.bias", kFirst[g] + j, 2 * c), { ch });
                if (!M.w[c] || !M.b[c]) return RAD_E_INVAL;
            }
            M.carry = decl_b(b, m.nm.f("fv.dec.carry.%d.%d", g, j), RAD_BF16, { px, ch }, RAD_BUF_PERSIST);
            if (!M.carry) return RAD_E_INVAL;
        }
        m.b_xd[g] = decl_b(b, m.nm.f("fv.dec.x%d", g), RAD_BF16, { px, ch });
        m.b_pair[g] = decl_b(b, m.nm.f("fv.dec.pair%d", g), RAD_BF16, { px, 2 * ch });
        m.b_ma[g] = decl_b(b, m.nm.f("fv.dec.a%d", g), RAD_BF16, { px, ch });
        m.b_mb[g] = decl_b(b, m.nm.f("fv.dec.b%d", g), RAD_BF16, { px, ch });
    }
    m.b_s0 = decl_b(b, m.nm.f("fv.dec.stem"), RAD_BF16, { hl2, kStem });
    m.b_s1 = decl_b(b, m.nm.f("fv.dec.stem_clamped"), RAD_BF16, { hl2, kStem });
    m.b_a0 = decl_b(b, m.nm.f("fv.dec.first"), RAD_BF16, { hl2, 512 });
    m.b_r1 = decl_b(b, m.nm.f("fv.dec.grow1"), RAD_BF16, { 4 * hl2, 512 });
    m.b_r2 = decl_b(b, m.nm.f("fv.dec.grow2"), RAD_BF16, { 16 * hl2, 256 });
    m.b_r3 = decl_b(b, m.nm.f("fv.dec.grow3"), RAD_BF16, { 64 * hl2, 128 });
    m.b_x4 = decl_b(b, m.nm.f("fv.dec.x3"), RAD_BF16, { 64 * hl2, 128 });
    m.b_d24 = decl_b(b, m.nm.f("fv.dec.deepen"), RAD_BF16, { 64 * hl2, 128 });
    m.b_rgb = decl_b(b, m.nm.f("fv.dec.rgb"), RAD_BF16, { 64 * hl2, 3 });
    m.b_rgb2 = decl_b(b, m.nm.f("fv.dec.rgb_signed"), RAD_BF16, { 64 * hl2, 3 });
    m.b_rgb3 = decl_b(b, m.nm.f("fv.dec.rgb_cropped"), RAD_BF16, { 64 * hl2, 3 });
    if (!m.b_s0 || !m.b_s1 || !m.b_a0 || !m.b_r1 || !m.b_r2 || !m.b_r3 || !m.b_x4 || !m.b_d24 ||
        !m.b_rgb || !m.b_rgb2 || !m.b_rgb3)
        return RAD_E_INVAL;
    for (int g = 0; g < 3; ++g)
        if (!m.b_xd[g] || !m.b_pair[g] || !m.b_ma[g] || !m.b_mb[g]) return RAD_E_INVAL;

    for (int g = 0; g < 3; ++g)
        for (int j = 0; j < 3; ++j) {
            Mem& M = m.mem[g][j];
            M.op_zero = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, hl2 << (2 * g)),
                                                          RAD_INT("n", kCh[g]), RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           {}, { M.carry });
            if (!M.op_zero) return RAD_E_INVAL;
        }
    for (int t = 0; t < kLatFrames; ++t) {
        DecFrame& F = m.dec[t];
        F.s2d = s2d(b, hl2, 3, 4, 8, { m.b_pix, m.b_idx }, m.b_s0);
        F.lat = cast_op(b, hl2, kC, "bf16", "bf16", m.b_lat, m.b_s0);
        F.clamp = rw(b, RAD_OP(b, "logit_softcap", RAD_PARAMS(RAD_RANGE("M", 1, hl2), RAD_INT("n", kStem),
                                                              RAD_F64("cap", 3.0), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_s0 }, { m.b_s1 });
        F.c1 = conv(b, hl2, kStem, 512, 3, 1, m.w_d1, m.w_d1b, m.b_s1, m.b_a0);
        F.r1 = unary(b, "relu", hl2, 512, m.b_a0, m.b_a0);
        F.c3 = conv(b, hl2, 512, 512, 3, 1, m.w_d3, m.w_d3b, m.b_a0, m.b_xd[0]);
        F.r3 = unary(b, "relu", hl2, 512, m.b_xd[0], m.b_xd[0]);
        if (!F.s2d || !F.lat || !F.clamp || !F.c1 || !F.r1 || !F.c3 || !F.r3) return RAD_E_INVAL;
        RAD_ARCH_TRY(declare_mems(b, m, 0, hl2, 512, F.g1));
        F.grow1 = conv(b, 4 * hl2, 512, 512, 1, 2, m.w_g1, m.w_g1b, m.b_xd[0], m.b_r1);
        F.proj1 = conv(b, 4 * hl2, 512, 256, 3, 1, m.w_p1, m.w_p1b, m.b_r1, m.b_xd[1]);
        if (!F.grow1 || !F.proj1) return RAD_E_INVAL;
        RAD_ARCH_TRY(declare_mems(b, m, 1, 4 * hl2, 256, F.g2));
        for (int p2 = 0; p2 < 2; ++p2) {
            F.grow2[p2] = conv(b, 16 * hl2, 256, 256, 1, 2, m.w_g2[p2], m.w_g2b[p2], m.b_xd[1], m.b_r2);
            F.proj2[p2] = conv(b, 16 * hl2, 256, 128, 3, 1, m.w_p2, m.w_p2b, m.b_r2, m.b_xd[2]);
            if (!F.grow2[p2] || !F.proj2[p2]) return RAD_E_INVAL;
            RAD_ARCH_TRY(declare_mems(b, m, 2, 16 * hl2, 128, F.g3[p2]));
            for (int p3 = 0; p3 < 2; ++p3) {
                F.grow3[p2][p3] = conv(b, 64 * hl2, 128, 128, 1, 2, m.w_g3[p3], m.w_g3b[p3], m.b_xd[2], m.b_r3);
                F.proj3[p2][p3] = conv(b, 64 * hl2, 128, 128, 3, 1, m.w_p3, m.w_p3b, m.b_r3, m.b_x4);
                if (!F.grow3[p2][p3] || !F.proj3[p2][p3]) return RAD_E_INVAL;
                RAD_ARCH_TRY(declare_final(b, m, F.fin[p2][p3], t == 0 && p2 == 1 && p3 == 1));
            }
        }
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    if (m.host) rad_dev_free(m.host, RAD_MEM_HOST_PINNED);
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: flashvsr runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    m.side = rad_meta_geti(meta, "flashvsr.tile_side", 0);
    if (m.side < 128 || m.side > 2048 || m.side % 128) {
        fprintf(stderr, "radiance: flashvsr: flashvsr.tile_side is not a multiple of 128 up to 2048; "
                        "convert the release with rad-convert\n");
        return RAD_E_UNSUPPORTED;
    }
    m.max = size_of(m.side, m.side, false);
    m.max_t = tables_of(m.max);
    const Size& s = m.max;
    Names& nm = m.nm;
    const int64_t S2 = m.side * m.side, D = kD, N = s.N, hl2 = s.hl * s.wl;

    /* ---- persistent: the tables, the staged frames, the latent and the outputs */
    m.b_idx = decl_b(b, nm.f("fv.index"), RAD_I32, { m.max_t.total }, RAD_BUF_PERSIST);
    m.b_rope = decl_b(b, nm.f("fv.rope"), RAD_F32, { N, kHd }, RAD_BUF_PERSIST);
    m.b_pix = decl_b(b, nm.f("fv.frames"), RAD_BF16, { kStaged * S2, 3 }, RAD_BUF_PERSIST);
    m.b_lat = decl_b(b, nm.f("fv.latent"), RAD_BF16, { kLatFrames * hl2, kC }, RAD_BUF_PERSIST);
    m.b_out = decl_b(b, nm.f("fv.still"), RAD_BF16, { S2, 3 }, RAD_BUF_PERSIST);
    m.b_clip = decl_b(b, nm.f("fv.clip"), RAD_U8, { kFrames * S2, 3 }, RAD_BUF_PERSIST);
    /* ---- transient */
    m.b_pixf = decl_b(b, nm.f("fv.frame"), RAD_BF16, { S2, 3 });
    m.b_u = decl_b(b, nm.f("fv.lq.cells"), RAD_BF16, { kStaged * s.h * s.w, kCell });
    m.b_up = decl_b(b, nm.f("fv.lq.cells_padded"), RAD_BF16, { kStaged * s.P, kCell });
    m.b_x1 = decl_b(b, nm.f("fv.lq.conv1_in"), RAD_BF16, { s.P, 4 * kCell });
    m.b_y1 = decl_b(b, nm.f("fv.lq.conv1_out"), RAD_BF16, { s.P, kC1 });
    m.b_y1n = decl_b(b, nm.f("fv.lq.conv1_norm"), RAD_BF16, { s.P, kC1 });
    m.b_f = decl_b(b, nm.f("fv.lq.features"), RAD_BF16, { kFeat * s.P, kC1 });
    m.b_x2 = decl_b(b, nm.f("fv.lq.conv2_in"), RAD_BF16, { s.P, 4 * kC1 });
    m.b_y2 = decl_b(b, nm.f("fv.lq.conv2_out"), RAD_BF16, { s.P, kC2 });
    m.b_z2 = decl_b(b, nm.f("fv.lq.conv2_crop"), RAD_BF16, { s.h * s.w, kC2 });
    m.b_z2n = decl_b(b, nm.f("fv.lq.conv2_norm"), RAD_BF16, { s.h * s.w, kC2 });
    m.b_cond = decl_b(b, nm.f("fv.lq.cond"), RAD_BF16, { N, D });
    m.b_t1 = decl_b(b, nm.f("fv.time.hidden"), RAD_BF16, { 1, D });
    m.b_temb = decl_b(b, nm.f("fv.time.embedding"), RAD_BF16, { 1, D });
    m.b_t2 = decl_b(b, nm.f("fv.time.act"), RAD_BF16, { 1, D });
    m.b_tproj = decl_b(b, nm.f("fv.time.projection"), RAD_BF16, { 1, 6 * D });
    m.b_th = decl_b(b, nm.f("fv.text.hidden"), RAD_BF16, { kText, D });
    m.b_text = decl_b(b, nm.f("fv.text"), RAD_BF16, { kText, D });
    m.b_pat = decl_b(b, nm.f("fv.patches"), RAD_BF16, { N, 4 * kC });
    m.b_xr = decl_b(b, nm.f("fv.x_raster"), RAD_BF16, { N, D });
    m.b_x = decl_b(b, nm.f("fv.x"), RAD_BF16, { N, D });
    m.b_z = decl_b(b, nm.f("fv.z"), RAD_BF16, { N, D });
    m.b_q = decl_b(b, nm.f("fv.q"), RAD_BF16, { N, D });
    m.b_kvcat = decl_b(b, nm.f("fv.kv"), RAD_BF16, { 5 * s.GW, 2 * D });
    /* Also the cross-attention keys' norm, so at least the prompt's rows. */
    m.b_nrm = decl_b(b, nm.f("fv.normed"), RAD_BF16, { std::max<int64_t>(N, kText), D });
    m.b_pq = decl_b(b, nm.f("fv.pooled_q"), RAD_F32, { 2 * s.G, D });
    m.b_pk = decl_b(b, nm.f("fv.pooled_k"), RAD_F32, { 5 * s.G, D });
    m.b_prob = decl_b(b, nm.f("fv.block_prob"), RAD_F32, { kHeads * 2 * s.G, 5 * s.G });
    m.b_mask = decl_b(b, nm.f("fv.block_mask"), RAD_U8, { kHeads * 2 * s.G, 5 * s.G });
    m.b_att = decl_b(b, nm.f("fv.attended"), RAD_BF16, { N, D });
    m.b_ff = decl_b(b, nm.f("fv.ffn"), RAD_BF16, { N, kFF });
    m.b_ck = decl_b(b, nm.f("fv.cross_k"), RAD_BF16, { kText, D });
    m.b_cv = decl_b(b, nm.f("fv.cross_v"), RAD_BF16, { kText, D });
    m.b_mod = decl_b(b, nm.f("fv.modulation"), RAD_BF16, { 1, 6 * D });
    m.b_hmod = decl_b(b, nm.f("fv.head.modulation"), RAD_BF16, { 1, 2 * D });
    m.b_vel = decl_b(b, nm.f("fv.velocity"), RAD_BF16, { N, 4 * kC });
    m.b_vlat = decl_b(b, nm.f("fv.velocity_latent"), RAD_BF16, { kLatFrames * hl2, kC });
    for (rad_buf h : { m.b_idx, m.b_rope, m.b_pix, m.b_lat, m.b_out, m.b_clip, m.b_pixf, m.b_u,
                       m.b_up, m.b_x1, m.b_y1, m.b_y1n, m.b_f, m.b_x2, m.b_y2, m.b_z2, m.b_z2n,
                       m.b_cond, m.b_t1, m.b_temb, m.b_t2, m.b_tproj, m.b_th, m.b_text, m.b_pat,
                       m.b_xr, m.b_x, m.b_z, m.b_q, m.b_kvcat, m.b_nrm, m.b_pq, m.b_pk, m.b_prob,
                       m.b_mask, m.b_att, m.b_ff, m.b_ck, m.b_cv, m.b_mod, m.b_hmod, m.b_vel,
                       m.b_vlat })
        if (!h) return RAD_E_INVAL;

    /* ---- weights outside the blocks */
    m.w_freq = wt(b, m, "time_freq", { 1, 256 }, kGrpTop);
    m.w_te0 = wt(b, m, "time_embedding.0.weight", { D, 256 }, kGrpTop);
    m.w_te0b = wt(b, m, "time_embedding.0.bias", { D }, kGrpTop);
    m.w_te2 = wt(b, m, "time_embedding.2.weight", { D, D }, kGrpTop);
    m.w_te2b = wt(b, m, "time_embedding.2.bias", { D }, kGrpTop);
    m.w_tp = wt(b, m, "time_projection.1.weight", { 6 * D, D }, kGrpTop);
    m.w_tpb = wt(b, m, "time_projection.1.bias", { 6 * D }, kGrpTop);
    m.w_prompt = wt(b, m, "posi_prompt", { kText, kTextDim }, kGrpTop);
    m.w_tx0 = wt(b, m, "text_embedding.0.weight", { D, kTextDim }, kGrpTop);
    m.w_tx0b = wt(b, m, "text_embedding.0.bias", { D }, kGrpTop);
    m.w_tx2 = wt(b, m, "text_embedding.2.weight", { D, D }, kGrpTop);
    m.w_tx2b = wt(b, m, "text_embedding.2.bias", { D }, kGrpTop);
    m.w_patch = wt(b, m, "patch_embedding.weight", { D, 4 * kC }, kGrpTop);
    m.w_patchb = wt(b, m, "patch_embedding.bias", { D }, kGrpTop);
    m.w_hmod = wt(b, m, "head.modulation", { 2, D }, kGrpTop);
    m.w_head = wt(b, m, "head.proj.weight", { 4 * kC, D }, kGrpTop);
    m.w_headb = wt(b, m, "head.proj.bias", { 4 * kC }, kGrpTop);
    m.w_c1 = wt(b, m, "LQ_proj_in.conv1.weight", { kC1, 4 * kCell, 3, 3 }, kGrpLq);
    m.w_c1b = wt(b, m, "LQ_proj_in.conv1.bias", { kC1 }, kGrpLq);
    m.w_n1 = wt(b, m, "LQ_proj_in.norm1.weight", { kC1 }, kGrpLq);
    m.w_c2 = wt(b, m, "LQ_proj_in.conv2.weight", { kC2, 4 * kC1, 3, 3 }, kGrpLq);
    m.w_c2b = wt(b, m, "LQ_proj_in.conv2.bias", { kC2 }, kGrpLq);
    m.w_n2 = wt(b, m, "LQ_proj_in.norm2.weight", { kC2 }, kGrpLq);
    m.w_lin = wt(b, m, "LQ_proj_in.linear_layers.0.weight", { D, kC2 }, kGrpLq);
    m.w_linb = wt(b, m, "LQ_proj_in.linear_layers.0.bias", { D }, kGrpLq);
    for (rad_weight h : { m.w_freq, m.w_te0, m.w_te0b, m.w_te2, m.w_te2b, m.w_tp, m.w_tpb,
                          m.w_prompt, m.w_tx0, m.w_tx0b, m.w_tx2, m.w_tx2b, m.w_patch, m.w_patchb,
                          m.w_hmod, m.w_head, m.w_headb, m.w_c1, m.w_c1b, m.w_n1, m.w_c2, m.w_c2b,
                          m.w_n2, m.w_lin, m.w_linb })
        if (!h) return RAD_E_INVAL;

    /* ---- staging and noise (VENCODE, COND) */
    for (int f = 0; f < kStaged; ++f) {
        m.op_affine[f] = rw(b, RAD_OP(b, "chan_affine",
                                      RAD_PARAMS(RAD_RANGE("M", 1, S2), RAD_INT("n", 3),
                                                 RAD_STR("mul", "127.5 127.5 127.5"),
                                                 RAD_STR("add", "127.5 127.5 127.5"),
                                                 RAD_STR("mode", "inv"), RAD_STR("dtype", "f32"),
                                                 RAD_INT("round", 0)),
                                      RAD_NOWEIGHTS),
                            {}, { m.b_pixf });
        m.op_stage[f] = gather(b, S2, 3, "bf16", { m.b_pixf, m.b_idx }, m.b_pix);
        if (!m.op_affine[f] || !m.op_stage[f]) return RAD_E_INVAL;
    }
    m.op_noise = rw(b, RAD_OP(b, "randn_lanes",
                              RAD_PARAMS(RAD_RANGE("M", 1, kLatFrames * hl2), RAD_INT("n", kC),
                                         RAD_INT("stride", kLatFrames * hl2), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_idx }, { m.b_lat });
    if (!m.op_noise) return RAD_E_INVAL;

    /* ---- the condition (VSTEP, DENOISE) */
    m.op_t1 = gemm(b, 1, D, 256, m.w_te0, m.w_te0b, {}, m.b_t1);
    m.op_t1s = unary(b, "silu", 1, D, m.b_t1, m.b_t1);
    m.op_temb = gemm(b, 1, D, D, m.w_te2, m.w_te2b, { m.b_t1 }, m.b_temb);
    m.op_t2 = unary(b, "silu", 1, D, m.b_temb, m.b_t2);
    m.op_tproj = gemm(b, 1, 6 * D, D, m.w_tp, m.w_tpb, { m.b_t2 }, m.b_tproj);
    m.op_th = gemm(b, kText, D, kTextDim, m.w_tx0, m.w_tx0b, {}, m.b_th, "gelu_tanh");
    m.op_text = gemm(b, kText, D, D, m.w_tx2, m.w_tx2b, { m.b_th }, m.b_text);
    for (rad_op h : { m.op_t1, m.op_t1s, m.op_temb, m.op_t2, m.op_tproj, m.op_th, m.op_text })
        if (!h) return RAD_E_INVAL;

    /* ---- the LQ projection */
    m.op_s2d_pix = s2d(b, kStaged * s.h * s.w, 3, 1, 16, { m.b_pix, m.b_idx }, m.b_u);
    m.op_cellpad = gather(b, kStaged * s.P, kCell, "bf16", { m.b_u, m.b_idx }, m.b_up);
    if (!m.op_s2d_pix || !m.op_cellpad) return RAD_E_INVAL;
    for (int t = 0; t < kFeat; ++t) {
        m.op_s2d1[t] = s2d(b, s.P, kCell, 4, 1, { m.b_up, m.b_idx }, m.b_x1);
        m.op_conv1[t] = conv(b, s.P, 4 * kCell, kC1, 3, 1, m.w_c1, m.w_c1b, m.b_x1, m.b_y1);
        m.op_norm1[t] = l2norm(b, s.P, kC1, m.w_n1, m.b_y1, m.b_y1n);
        m.op_repad[t] = gather(b, s.P, kC1, "bf16", { m.b_y1n, m.b_idx }, m.b_f);
        if (!m.op_s2d1[t] || !m.op_conv1[t] || !m.op_norm1[t] || !m.op_repad[t]) return RAD_E_INVAL;
    }
    for (int k = 0; k < kLatFrames; ++k) {
        m.op_s2d2[k] = s2d(b, s.P, kC1, 4, 1, { m.b_f, m.b_idx }, m.b_x2);
        m.op_conv2[k] = conv(b, s.P, 4 * kC1, kC2, 3, 1, m.w_c2, m.w_c2b, m.b_x2, m.b_y2);
        m.op_crop2[k] = gather(b, s.h * s.w, kC2, "bf16", { m.b_y2, m.b_idx }, m.b_z2);
        m.op_norm2[k] = l2norm(b, s.h * s.w, kC2, m.w_n2, m.b_z2, m.b_z2n);
        m.op_lin[k] = gemm(b, s.h * s.w, D, kC2, m.w_lin, m.w_linb, { m.b_z2n }, m.b_cond);
        if (!m.op_s2d2[k] || !m.op_conv2[k] || !m.op_crop2[k] || !m.op_norm2[k] || !m.op_lin[k])
            return RAD_E_INVAL;
    }

    /* ---- the transformer */
    m.op_patch_s2d = s2d(b, N, kC, 1, 2, { m.b_lat, m.b_idx }, m.b_pat);
    m.op_patch = gemm(b, N, D, 4 * kC, m.w_patch, m.w_patchb, { m.b_pat, m.b_cond }, m.b_xr);
    m.op_order = gather(b, N, D, "bf16", { m.b_xr, m.b_idx }, m.b_x);
    if (!m.op_patch_s2d || !m.op_patch || !m.op_order) return RAD_E_INVAL;
    for (int l = 0; l < kLayers; ++l) RAD_ARCH_TRY(declare_layer(b, m, l));
    m.op_hmod = table_add(b, D, 2, m.w_hmod, m.b_temb, m.b_hmod);
    m.op_hln = rw(b, RAD_OP(b, "ln_mod", RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D),
                                                   RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { m.b_x, m.b_hmod, m.b_idx }, { m.b_z });
    m.op_hsh = add_op(b, N, D, m.b_z, m.b_hmod, m.b_z);
    m.op_head = gemm(b, N, 4 * kC, D, m.w_head, m.w_headb, { m.b_z }, m.b_vel);
    m.op_unpatch = gather(b, kLatFrames * hl2, kC, "bf16", { m.b_vel, m.b_idx }, m.b_vlat);
    m.op_step = rw(b, RAD_OP(b, "add_scaled", RAD_PARAMS(RAD_RANGE("M", 1, kLatFrames * hl2),
                                                         RAD_INT("n", kC), RAD_F64("alpha", -1.0),
                                                         RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_lat, m.b_vlat }, { m.b_lat });
    for (rad_op h : { m.op_hmod, m.op_hln, m.op_hsh, m.op_head, m.op_unpatch, m.op_step })
        if (!h) return RAD_E_INVAL;

    /* ---- the decoder (VDECODE, DECODE) */
    RAD_ARCH_TRY(declare_decoder(b, m));

    RadRestorationDecl d{};
    d.tile_side = (int32_t)m.side;
    d.latent_scale = (int32_t)kLatScale;
    d.output = m.b_out;
    d.clip_frames = (int32_t)kFrames;
    d.clip_output = m.b_clip;
    d.clip_history = (int32_t)kHistory;
    d.clip_delay = (int32_t)kDelay;
    RAD_ARCH_TRY(rad_declare_restoration(b, &d));
    rad_note(b, "FlashVSR+ turbo: clips of up to %lld x %lld pixels in streamed windows of %lld "
                "frames, block-sparse attention over %lld x %lld-token windows",
             (long long)m.side, (long long)m.side, (long long)kFrames, (long long)(s.h / 8),
             (long long)(s.w / 8));
    return RAD_OK;
}

/* ================================================================== the host tables */
static bool host_tables(Model& m) {
    if (m.host) return true;
    const int64_t bytes = m.max_t.total * 4 + m.max.N * kHd * 4;
    m.host = static_cast<int32_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    if (!m.host) return false;
    m.host_rope = reinterpret_cast<float*>(m.host + m.max_t.total);
    return true;
}

/* The token at window-order index n: its (frame, row, column) on the token grid. */
static void token_at(const Size& s, int64_t n, int64_t* t, int64_t* y, int64_t* x) {
    const int64_t gw = s.w / 8, window = n / kWin, slot = n % kWin;
    const int64_t half = window / s.G, sp = window % s.G;
    *t = 2 * half + slot / 64;
    *y = sp / gw * 8 + slot / 8 % 8;
    *x = sp % gw * 8 + slot % 8;
}

static void fill_tables(Model& m, const Size& s) {
    const Tables T = tables_of(s);
    int32_t* h = m.host;
    std::fill_n(h, kCtl, 0);
    h[1] = (int32_t)s.N;
    h[2] = kStaged; h[3] = (int32_t)s.Hp; h[4] = (int32_t)s.Wp;
    h[5] = kLatFrames; h[6] = (int32_t)s.hl; h[7] = (int32_t)s.wl;
    h[8] = 4; h[9] = (int32_t)(s.h + 2); h[10] = (int32_t)(s.w + 2);
    h[11] = 4; h[12] = (int32_t)s.Hp; h[13] = (int32_t)s.Wp;
    h[14] = 1; h[15] = 0; h[16] = 0; h[17] = (int32_t)(kLatFrames * s.hl * s.wl);
    auto clampi = [](int64_t v, int64_t hi) { return std::min(std::max(v, (int64_t)0), hi); };
    for (int64_t y = 0; y < s.Hp; ++y)
        for (int64_t x = 0; x < s.Wp; ++x)
            h[T.pix + y * s.Wp + x] = (int32_t)(std::min(y, s.H - 1) * s.W + std::min(x, s.W - 1));
    const int64_t pw = s.w + 2;
    for (int64_t f = 0; f < kStaged; ++f)
        for (int64_t y = 0; y < s.h + 2; ++y)
            for (int64_t x = 0; x < pw; ++x)
                h[T.cell + f * s.P + y * pw + x] =
                    (int32_t)(f * s.h * s.w + clampi(y - 1, s.h - 1) * s.w + clampi(x - 1, s.w - 1));
    for (int64_t y = 0; y < s.h + 2; ++y)
        for (int64_t x = 0; x < pw; ++x)
            h[T.repad + y * pw + x] = (int32_t)((clampi(y - 1, s.h - 1) + 1) * pw + clampi(x - 1, s.w - 1) + 1);
    for (int64_t y = 0; y < s.h; ++y)
        for (int64_t x = 0; x < s.w; ++x) h[T.crop + y * s.w + x] = (int32_t)((y + 1) * pw + x + 1);
    for (int64_t n = 0; n < s.N; ++n) {
        int64_t t, y, x;
        token_at(s, n, &t, &y, &x);
        const int64_t raster = (t * s.h + y) * s.w + x;
        h[T.perm + n] = (int32_t)raster;
        /* The token's 2 x 2 latent pixels, in the head's (row, column, channel) order. */
        for (int64_t dy = 0; dy < 2; ++dy)
            for (int64_t dx = 0; dx < 2; ++dx)
                h[T.unpatch + (t * s.hl + 2 * y + dy) * s.wl + 2 * x + dx] = (int32_t)(4 * n + 2 * dy + dx);
    }
    for (int64_t y = 0; y < s.H; ++y)
        for (int64_t x = 0; x < s.W; ++x) h[T.out + y * s.W + x] = (int32_t)(y * s.Wp + x);
}

/* Wan's rotary angles as FlashVSR+ builds them: an f32 inverse frequency times an f32 position,
 * the cosine and sine in f64. */
static void fill_rope(Model& m, const Size& s, int64_t offset) {
    using namespace rad_wan_dit;
    float inv[pairs];
    for (int p = 0; p < pairs; ++p) {
        const int axis = pair_axis(p);
        inv[p] = std::pow(10000.f, -float(pair_in_axis(p, axis)) / (axis == 0 ? time_pairs : spatial_pairs));
    }
    for (int64_t n = 0; n < s.N; ++n) {
        int64_t t, y, x;
        token_at(s, n, &t, &y, &x);
        const int64_t pos[3] = { t + offset, y, x };
        float* row = m.host_rope + n * kHd;
        for (int p = 0; p < pairs; ++p) {
            const double angle = float(pos[pair_axis(p)]) * inv[p];
            row[2 * p] = (float)std::cos(angle);
            row[2 * p + 1] = (float)std::sin(angle);
        }
    }
}

/* ================================================================== the passes */
struct Pass {
    RadCtx*  c;
    Model&   m;
    Size     s;
    Tables   T;
    int32_t* idx;   /* the index buffer on the card */

    RadOperand table(int64_t at, int64_t n) const { return praw(idx + at, RAD_I32, n); }
    RadOperand dense(rad_buf h, int64_t offset, uint32_t dt, int64_t rows, int64_t cols) const {
        const size_t esz = dt == RAD_F32 || dt == RAD_I32 ? 4 : dt == RAD_U8 ? 1 : 2;
        return RAD_P_T2(static_cast<uint8_t*>(rad_buf_ptr(c, h)) + offset * esz, dt, rows, cols);
    }
    /* A picture [rows, cols * ch] for the convolutions. */
    RadOperand img(rad_buf h, int64_t offset, int64_t rows, int64_t cols, int64_t ch) const {
        return dense(h, offset, RAD_BF16, rows, cols * ch);
    }
};

static int begin(RadCtx* c, Model& m, const Size& s) {
    if (!host_tables(m)) return rad_step_fail(c, "flashvsr: no pinned host memory for the index tables");
    if (!m.have_cur || m.cur.H != s.H || m.cur.W != s.W) {
        fill_tables(m, s);
        m.cur = s;
        m.have_cur = true;
        m.rope_offset = -1;
    }
    const int rc = rad_memcpy_async(rad_buf_ptr(c, m.b_idx), m.host, tables_of(s).total * 4, rad_stream(c));
    return rc < 0 ? rad_step_fail(c, "flashvsr: the index tables could not be put on the card") : RAD_OK;
}

/* Stage the 22 frames: a clip's from the encode pass's pixels, a still's all its picture. */
static void stage(const Pass& p, const float* clip_px, const void* still_px) {
    const Model& m = p.m;
    const Size& s = p.s;
    const int64_t px = s.Hp * s.Wp, in = s.H * s.W;
    for (int f = 0; f < kStaged; ++f) {
        RadOperand src = RAD_P_T2(still_px, RAD_BF16, in, 3);
        if (!s.still) {
            RAD_ISSUE_N(p.c, m.op_affine[f], in, RAD_P_T2(clip_px + f * in * 3, RAD_F32, in, 3),
                        brows(m.b_pixf, in));
            src = brows(m.b_pixf, in);
        }
        RAD_ISSUE_N(p.c, m.op_stage[f], px, src, p.table(p.T.pix, px),
                    brow_slice(m.b_pix, f * px, px, 3));
    }
}

static void noise(const Pass& p, const uint32_t* seed) {
    const Model& m = p.m;
    /* The lane's rows from 0 of the whole buffer, whose rows the op's stride is. */
    const int64_t rows = kLatFrames * p.s.hl * p.s.wl;
    RAD_ISSUE_N(p.c, m.op_noise, rows, p.table(14, 1), seed ? praw(seed, RAD_U32, 2) : p.table(18, 2),
                p.table(15, 1), p.table(16, 2), brows(m.b_lat, kLatFrames * m.max.hl * m.max.wl));
}

static void condition(const Pass& p) {
    const Model& m = p.m;
    RadCtx* c = p.c;
    RAD_ISSUE_N(c, m.op_t1, 1, RAD_W(m.w_freq), RAD_W(m.w_te0), RAD_W(m.w_te0b), RAD_NONE, brows(m.b_t1, 1));
    RAD_ISSUE_N(c, m.op_t1s, 1, brows(m.b_t1, 1), brows(m.b_t1, 1));
    RAD_ISSUE_N(c, m.op_temb, 1, brows(m.b_t1, 1), RAD_W(m.w_te2), RAD_W(m.w_te2b), RAD_NONE, brows(m.b_temb, 1));
    RAD_ISSUE_N(c, m.op_t2, 1, brows(m.b_temb, 1), brows(m.b_t2, 1));
    RAD_ISSUE_N(c, m.op_tproj, 1, brows(m.b_t2, 1), RAD_W(m.w_tp), RAD_W(m.w_tpb), RAD_NONE, brows(m.b_tproj, 1));
    RAD_ISSUE_N(c, m.op_th, kText, RAD_W(m.w_prompt), RAD_W(m.w_tx0), RAD_W(m.w_tx0b), RAD_NONE, brows(m.b_th, kText));
    RAD_ISSUE_N(c, m.op_text, kText, brows(m.b_th, kText), RAD_W(m.w_tx2), RAD_W(m.w_tx2b), RAD_NONE,
                brows(m.b_text, kText));
}

static void lq(const Pass& p) {
    const Model& m = p.m;
    const Size& s = p.s;
    RadCtx* c = p.c;
    const int64_t hw = s.h * s.w, P = s.P, px = s.Hp * s.Wp;
    RAD_ISSUE_N(c, m.op_s2d_pix, kStaged * hw, brows(m.b_pix, kStaged * px), p.table(2, 3),
                brows(m.b_u, kStaged * hw));
    RAD_ISSUE_N(c, m.op_cellpad, kStaged * P, brows(m.b_u, kStaged * hw), p.table(p.T.cell, kStaged * P),
                brows(m.b_up, kStaged * P));
    for (int t = 0; t < kFeat; ++t) {
        RAD_ISSUE_N(c, m.op_s2d1[t], P, brow_slice(m.b_up, 2 * t * P, 4 * P, kCell), p.table(8, 3),
                    brows(m.b_x1, P));
        RAD_ISSUE_N(c, m.op_conv1[t], P, p.img(m.b_x1, 0, s.h + 2, s.w + 2, 4 * kCell), RAD_W(m.w_c1),
                    RAD_W(m.w_c1b), p.img(m.b_y1, 0, s.h + 2, s.w + 2, kC1));
        RAD_ISSUE_N(c, m.op_norm1[t], P, brows(m.b_y1, P), RAD_W(m.w_n1), brows(m.b_y1n, P));
        RAD_ISSUE_N(c, m.op_repad[t], P, brows(m.b_y1n, P), p.table(p.T.repad, P),
                    brow_slice(m.b_f, t * P, P, kC1));
    }
    for (int k = 0; k < kLatFrames; ++k) {
        RAD_ISSUE_N(c, m.op_s2d2[k], P, brow_slice(m.b_f, 2 * k * P, 4 * P, kC1), p.table(8, 3),
                    brows(m.b_x2, P));
        RAD_ISSUE_N(c, m.op_conv2[k], P, p.img(m.b_x2, 0, s.h + 2, s.w + 2, 4 * kC1), RAD_W(m.w_c2),
                    RAD_W(m.w_c2b), p.img(m.b_y2, 0, s.h + 2, s.w + 2, kC2));
        RAD_ISSUE_N(c, m.op_crop2[k], hw, brows(m.b_y2, P), p.table(p.T.crop, hw), brows(m.b_z2, hw));
        RAD_ISSUE_N(c, m.op_norm2[k], hw, brows(m.b_z2, hw), RAD_W(m.w_n2), brows(m.b_z2n, hw));
        RAD_ISSUE_N(c, m.op_lin[k], hw, brows(m.b_z2n, hw), RAD_W(m.w_lin), RAD_W(m.w_linb), RAD_NONE,
                    brow_slice(m.b_cond, k * hw, hw, kD));
    }
}

static void block(const Pass& p, Layer& L) {
    const Model& m = p.m;
    const Size& s = p.s;
    RadCtx* c = p.c;
    const int64_t N = s.N, D = kD, GW = s.GW, W2 = 2 * D;
    const int64_t first = (L.keep - L.hist) * GW, keys = (L.hist + 2) * GW, kb = (L.hist + 2) * s.G;
    const RadOperand cu = p.table(0, 2);
    auto mod = [&](int i) { return bcol(m.b_mod, i * D, D, 1); };
    const RadOperand x = brows(m.b_x, N), z = brows(m.b_z, N), q = brows(m.b_q, N);
    const RadOperand nrm = brows(m.b_nrm, N), att = brows(m.b_att, N);
    const RadOperand k_new = bcol_at(m.b_kvcat, L.keep * GW, W2, 0, D, N);
    const RadOperand k_all = bcol_at(m.b_kvcat, first, W2, 0, D, keys);
    const RadOperand v_all = bcol_at(m.b_kvcat, first, W2, D, D, keys);
    RAD_ISSUE_N(c, L.op_mod, 1, brows(m.b_tproj, 1), RAD_W(L.mod), brows(m.b_mod, 1));
    RAD_ISSUE_N(c, L.op_ln1, N, x, mod(1), cu, z);
    RAD_ISSUE_N(c, L.op_sh1, N, z, mod(0), z);
    RAD_ISSUE_N(c, L.op_q, N, z, RAD_W(L.q), RAD_W(L.qb), RAD_NONE, q);
    RAD_ISSUE_N(c, L.op_kv, N, z, RAD_W(L.kv), RAD_W(L.kvb), RAD_NONE, brow_slice(m.b_kvcat, L.keep * GW, N, W2));
    RAD_ISSUE_N(c, L.op_qn, N, q, nrm);
    RAD_ISSUE_N(c, L.op_qg, N, nrm, RAD_W(L.nq), q);
    RAD_ISSUE_N(c, L.op_kn, N, k_new, nrm);
    RAD_ISSUE_N(c, L.op_kg, N, nrm, RAD_W(L.nk), k_new);
    RAD_ISSUE_N(c, L.op_rope, N, q, k_new, brows(m.b_rope, N));
    if (L.hist)
        RAD_ISSUE_N(c, L.op_hist, L.hist * GW, brow_slice(L.cache, first, L.hist * GW, W2),
                    brow_slice(m.b_kvcat, first, L.hist * GW, W2));
    RAD_ISSUE_N(c, L.op_pq, N, q, brows(m.b_pq, 2 * s.G));
    RAD_ISSUE_N(c, L.op_pk, keys, k_all, brows(m.b_pk, kb));
    const RadOperand prob = p.dense(m.b_prob, 0, RAD_F32, kHeads * 2 * s.G, kb);
    const RadOperand mask = p.dense(m.b_mask, 0, RAD_U8, kHeads * 2 * s.G, kb);
    RAD_ISSUE_N(c, L.op_sel, 2 * s.G, brows(m.b_pq, 2 * s.G), brows(m.b_pk, kb), prob, mask);
    RAD_ISSUE_N(c, L.op_attn, N, q, k_all, v_all, mask, att);
    RAD_ISSUE_N(c, L.op_o, N, att, RAD_W(L.o), RAD_W(L.ob), RAD_NONE, z);
    RAD_ISSUE_N(c, L.op_g1, N, z, mod(2), cu, x);
    /* The cache keeps the last `keep` grids of [history, this window], at its tail. */
    const int kept = std::min(L.keep, L.hist + 2);
    RAD_ISSUE_N(c, L.op_keep, kept * GW, brow_slice(m.b_kvcat, (L.keep + 2 - kept) * GW, kept * GW, W2),
                brow_slice(L.cache, (L.keep - kept) * GW, kept * GW, W2));
    L.hist = kept;

    RAD_ISSUE_N(c, L.op_ln3, N, x, RAD_W(L.n3w), RAD_W(L.n3b), z);
    RAD_ISSUE_N(c, L.op_cq, N, z, RAD_W(L.cq), RAD_W(L.cqb), RAD_NONE, q);
    RAD_ISSUE_N(c, L.op_cqn, N, q, nrm);
    RAD_ISSUE_N(c, L.op_cqg, N, nrm, RAD_W(L.cnq), q);
    const RadOperand text = brows(m.b_text, kText), ck = brows(m.b_ck, kText);
    RAD_ISSUE_N(c, L.op_ck, kText, text, RAD_W(L.ck), RAD_W(L.ckb), RAD_NONE, ck);
    RAD_ISSUE_N(c, L.op_ckn, kText, ck, brows(m.b_nrm, kText));
    RAD_ISSUE_N(c, L.op_ckg, kText, brows(m.b_nrm, kText), RAD_W(L.cnk), ck);
    RAD_ISSUE_N(c, L.op_cv, kText, text, RAD_W(L.cv), RAD_W(L.cvb), RAD_NONE, brows(m.b_cv, kText));
    RAD_ISSUE_N(c, L.op_xattn, N, q, ck, brows(m.b_cv, kText), RAD_NONE, att);
    RAD_ISSUE_N(c, L.op_co, N, att, RAD_W(L.co), RAD_W(L.cob), x, x);
    RAD_ISSUE_N(c, L.op_ln2, N, x, mod(4), cu, z);
    RAD_ISSUE_N(c, L.op_sh2, N, z, mod(3), z);
    RAD_ISSUE_N(c, L.op_up, N, z, RAD_W(L.up), RAD_W(L.upb), RAD_NONE, brows(m.b_ff, N));
    RAD_ISSUE_N(c, L.op_down, N, brows(m.b_ff, N), RAD_W(L.down), RAD_W(L.downb), RAD_NONE, z);
    RAD_ISSUE_N(c, L.op_g2, N, z, mod(5), cu, x);
}

static void transformer(const Pass& p, int64_t window) {
    Model& m = p.m;
    const Size& s = p.s;
    RadCtx* c = p.c;
    const int64_t N = s.N, D = kD, lat = kLatFrames * s.hl * s.wl;
    if (window == 0)
        for (Layer& L : m.layer) L.hist = 0;
    if (m.rope_offset != kLatFrames * window) {
        fill_rope(m, s, kLatFrames * window);
        m.rope_offset = kLatFrames * window;
    }
    if (rad_memcpy_async(rad_buf_ptr(c, m.b_rope), m.host_rope, N * kHd * 4, rad_stream(c)) < 0) {
        rad_step_fail(c, "flashvsr: the rotary table could not be put on the card");
        return;
    }
    RAD_ISSUE_N(c, m.op_patch_s2d, N, brows(m.b_lat, lat), p.table(5, 3), brows(m.b_pat, N));
    RAD_ISSUE_N(c, m.op_patch, N, brows(m.b_pat, N), RAD_W(m.w_patch), RAD_W(m.w_patchb),
                brows(m.b_cond, N), brows(m.b_xr, N));
    RAD_ISSUE_N(c, m.op_order, N, brows(m.b_xr, N), p.table(p.T.perm, N), brows(m.b_x, N));
    for (Layer& L : m.layer) block(p, L);
    RAD_ISSUE_N(c, m.op_hmod, 1, brows(m.b_temb, 1), RAD_W(m.w_hmod), brows(m.b_hmod, 1));
    RAD_ISSUE_N(c, m.op_hln, N, brows(m.b_x, N), bcol(m.b_hmod, D, D, 1), p.table(0, 2), brows(m.b_z, N));
    RAD_ISSUE_N(c, m.op_hsh, N, brows(m.b_z, N), bcol(m.b_hmod, 0, D, 1), brows(m.b_z, N));
    RAD_ISSUE_N(c, m.op_head, N, brows(m.b_z, N), RAD_W(m.w_head), RAD_W(m.w_headb), RAD_NONE,
                brows(m.b_vel, N));
    RAD_ISSUE_N(c, m.op_unpatch, lat, p.dense(m.b_vel, 0, RAD_BF16, 4 * N, kC),
                p.table(p.T.unpatch, lat), brows(m.b_vlat, lat));
    RAD_ISSUE_N(c, m.op_step, lat, brows(m.b_lat, lat), brows(m.b_vlat, lat), brows(m.b_lat, lat));
}

static void mems(const Pass& p, int g, const MemOps* ops, int64_t rows, int64_t cols, int64_t ch) {
    const Model& m = p.m;
    RadCtx* c = p.c;
    const int64_t px = rows * cols;
    for (int j = 0; j < 3; ++j) {
        const MemOps& o = ops[j];
        const Mem& M = m.mem[g][j];
        const RadOperand x = brows(m.b_xd[g], px), a = brows(m.b_ma[g], px), b = brows(m.b_mb[g], px);
        RAD_ISSUE_N(c, o.pair_x, px, x, bcol(m.b_pair[g], 0, ch, px));
        RAD_ISSUE_N(c, o.pair_c, px, brows(M.carry, px), bcol(m.b_pair[g], ch, ch, px));
        RAD_ISSUE_N(c, o.keep, px, x, brows(M.carry, px));
        RAD_ISSUE_N(c, o.c0, px, p.img(m.b_pair[g], 0, rows, cols, 2 * ch), RAD_W(M.w[0]), RAD_W(M.b[0]),
                    p.img(m.b_ma[g], 0, rows, cols, ch));
        RAD_ISSUE_N(c, o.r0, px, a, a);
        RAD_ISSUE_N(c, o.c2, px, p.img(m.b_ma[g], 0, rows, cols, ch), RAD_W(M.w[1]), RAD_W(M.b[1]),
                    p.img(m.b_mb[g], 0, rows, cols, ch));
        RAD_ISSUE_N(c, o.r2, px, b, b);
        RAD_ISSUE_N(c, o.c4, px, p.img(m.b_mb[g], 0, rows, cols, ch), RAD_W(M.w[2]), RAD_W(M.b[2]),
                    p.img(m.b_ma[g], 0, rows, cols, ch));
        RAD_ISSUE_N(c, o.add, px, x, a, x);
        RAD_ISSUE_N(c, o.relu, px, x, x);
    }
}

/* Latent frames [0, frames) to RGB: a clip's 16 frames into the clip buffer, or a still's fourth
 * into its output. */
static void decode(const Pass& p, int64_t window, int frames) {
    const Model& m = p.m;
    const Size& s = p.s;
    RadCtx* c = p.c;
    const int64_t hl = s.hl, wl = s.wl, hl2 = hl * wl, px = s.Hp * s.Wp, out = s.H * s.W;
    if (window == 0)
        for (int g = 0; g < 3; ++g)
            for (int j = 0; j < 3; ++j)
                RAD_ISSUE_N(c, m.mem[g][j].op_zero, hl2 << (2 * g), brows(m.mem[g][j].carry, hl2 << (2 * g)));
    for (int t = 0; t < frames; ++t) {
        const DecFrame& F = m.dec[t];
        RAD_ISSUE_N(c, F.s2d, hl2, brow_slice(m.b_pix, (2 + 4 * t) * px, 4 * px, 3), p.table(11, 3),
                    bcol(m.b_s0, 0, 4 * 3 * 64, hl2));
        RAD_ISSUE_N(c, F.lat, hl2, brow_slice(m.b_lat, t * hl2, hl2, kC), bcol(m.b_s0, 4 * 3 * 64, kC, hl2));
        RAD_ISSUE_N(c, F.clamp, hl2, brows(m.b_s0, hl2), brows(m.b_s1, hl2));
        RAD_ISSUE_N(c, F.c1, hl2, p.img(m.b_s1, 0, hl, wl, kStem), RAD_W(m.w_d1), RAD_W(m.w_d1b),
                    p.img(m.b_a0, 0, hl, wl, 512));
        RAD_ISSUE_N(c, F.r1, hl2, brows(m.b_a0, hl2), brows(m.b_a0, hl2));
        RAD_ISSUE_N(c, F.c3, hl2, p.img(m.b_a0, 0, hl, wl, 512), RAD_W(m.w_d3), RAD_W(m.w_d3b),
                    p.img(m.b_xd[0], 0, hl, wl, 512));
        RAD_ISSUE_N(c, F.r3, hl2, brows(m.b_xd[0], hl2), brows(m.b_xd[0], hl2));
        mems(p, 0, F.g1, hl, wl, 512);
        RAD_ISSUE_N(c, F.grow1, 4 * hl2, p.img(m.b_xd[0], 0, hl, wl, 512), RAD_W(m.w_g1), RAD_W(m.w_g1b),
                    p.img(m.b_r1, 0, 2 * hl, 2 * wl, 512));
        RAD_ISSUE_N(c, F.proj1, 4 * hl2, p.img(m.b_r1, 0, 2 * hl, 2 * wl, 512), RAD_W(m.w_p1),
                    RAD_W(m.w_p1b), p.img(m.b_xd[1], 0, 2 * hl, 2 * wl, 256));
        mems(p, 1, F.g2, 2 * hl, 2 * wl, 256);
        for (int p2 = 0; p2 < 2; ++p2) {
            RAD_ISSUE_N(c, F.grow2[p2], 16 * hl2, p.img(m.b_xd[1], 0, 2 * hl, 2 * wl, 256),
                        RAD_W(m.w_g2[p2]), RAD_W(m.w_g2b[p2]), p.img(m.b_r2, 0, 4 * hl, 4 * wl, 256));
            RAD_ISSUE_N(c, F.proj2[p2], 16 * hl2, p.img(m.b_r2, 0, 4 * hl, 4 * wl, 256), RAD_W(m.w_p2),
                        RAD_W(m.w_p2b), p.img(m.b_xd[2], 0, 4 * hl, 4 * wl, 128));
            mems(p, 2, F.g3[p2], 4 * hl, 4 * wl, 128);
            for (int p3 = 0; p3 < 2; ++p3) {
                const int f = 4 * t + 2 * p2 + p3;
                if (s.still && f != kDelay) continue;
                const Final& o = F.fin[p2][p3];
                RAD_ISSUE_N(c, F.grow3[p2][p3], px, p.img(m.b_xd[2], 0, 4 * hl, 4 * wl, 128),
                            RAD_W(m.w_g3[p3]), RAD_W(m.w_g3b[p3]), p.img(m.b_r3, 0, s.Hp, s.Wp, 128));
                RAD_ISSUE_N(c, F.proj3[p2][p3], px, p.img(m.b_r3, 0, s.Hp, s.Wp, 128), RAD_W(m.w_p3),
                            RAD_W(m.w_p3b), p.img(m.b_x4, 0, s.Hp, s.Wp, 128));
                RAD_ISSUE_N(c, o.relu, px, brows(m.b_x4, px), brows(m.b_x4, px));
                RAD_ISSUE_N(c, o.c24, px, p.img(m.b_x4, 0, s.Hp, s.Wp, 128), RAD_W(m.w_d24),
                            RAD_W(m.w_d24b), p.img(m.b_d24, 0, s.Hp, s.Wp, 128));
                RAD_ISSUE_N(c, o.r24, px, brows(m.b_d24, px), brows(m.b_d24, px));
                RAD_ISSUE_N(c, o.c26, px, p.img(m.b_d24, 0, s.Hp, s.Wp, 128), RAD_W(m.w_d26),
                            RAD_W(m.w_d26b), p.img(m.b_rgb, 0, s.Hp, s.Wp, 3));
                if (s.still) {
                    RAD_ISSUE_N(c, o.still, px, brows(m.b_rgb, px), brows(m.b_out, px));
                    continue;
                }
                RAD_ISSUE_N(c, o.rgb, px, brows(m.b_rgb, px), brows(m.b_rgb2, px));
                RAD_ISSUE_N(c, o.crop, out, brows(m.b_rgb2, px), p.table(p.T.out, out), brows(m.b_rgb3, out));
                RAD_ISSUE_N(c, o.bytes, out, brows(m.b_rgb3, out), brow_slice(m.b_clip, f * out, out, 3));
            }
        }
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    const bool clip = batch->gen == RAD_GEN_PASS_VENCODE || batch->gen == RAD_GEN_PASS_VSTEP ||
                      batch->gen == RAD_GEN_PASS_VDECODE;
    const RadVideoGenBatch* V = batch->vgen_b;
    const RadGenBatch* G = batch->gen_b;
    if (clip ? !V : !G) {
        rad_step_fail(c, "flashvsr: a restoration pass without its batch");
        return;
    }
    const int64_t H = clip ? V->enc_height : G->dec_height, W = clip ? V->enc_width : G->dec_width;
    if (H < 8 || W < 8 || H > m.side || W > m.side || H % 8 || W % 8 || (!clip && (H != m.side || W != m.side))) {
        rad_step_fail(c, "flashvsr: a picture of another size than the declared tile allows");
        return;
    }
    const Size s = size_of(H, W, !clip);
    const uint32_t* seed = clip ? V->seed : G->seed;
    if (begin(c, m, s) < 0) return;
    const Pass p{ c, m, s, tables_of(s), static_cast<int32_t*>(rad_buf_ptr(c, m.b_idx)) };
    const int64_t window = clip ? V->chunk : 0;
    switch (batch->gen) {
    case RAD_GEN_PASS_VENCODE:
        stage(p, V->enc_pixels, nullptr);
        noise(p, seed);
        return;
    case RAD_GEN_PASS_COND:
        stage(p, nullptr, G->px);
        noise(p, seed);
        return;
    case RAD_GEN_PASS_VSTEP:
    case RAD_GEN_PASS_DENOISE:
        condition(p);
        lq(p);
        transformer(p, window);
        return;
    case RAD_GEN_PASS_VDECODE:
        decode(p, window, kLatFrames);
        return;
    case RAD_GEN_PASS_DECODE:
        decode(p, 0, 1);
        return;
    default:
        rad_step_fail(c, "flashvsr: not a restoration pass");
    }
}

/* ================================================================== the encode geometry */
/* A window's: its 16 frames, the padded latent's sides, no text rows, the 22 staged frames and the
 * 4 latent frames. */
static int64_t encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    const int64_t n = 25;
    if (kind != RAD_GEN_PASS_VENCODE || !in) return RAD_E_INVAL;
    if (in[0] != kFrames || in[1] < 8 || in[2] < 8 || in[1] % 8 || in[2] % 8 || in[1] > 2048 ||
        in[2] > 2048)
        return RAD_E_INVAL;
    if (!out) return n;
    if (cap < n) return RAD_E_INVAL;
    std::fill_n(out, n, 0);
    out[0] = (int32_t)kFrames;
    out[1] = (int32_t)(up128(in[1]) / 8);
    out[2] = (int32_t)(up128(in[2]) / 8);
    out[23] = (int32_t)kStaged;
    out[24] = (int32_t)kLatFrames;
    return n;
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t side = rad_meta_geti(meta, "flashvsr.tile_side", 0);
    if (side < 128 || side > 2048 || side % 128) return RAD_E_UNSUPPORTED;
    out->gen_rows = side * side;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace fvsr */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(fvsr)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(fvsr, "flashvsr", "", "0.1.0",
                "FlashVSR+ turbo: one-step streaming video super-resolution of clips and stills")

extern "C" int64_t rad_arch_encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    return fvsr::encode_geom(kind, in, out, cap);
}
#endif
