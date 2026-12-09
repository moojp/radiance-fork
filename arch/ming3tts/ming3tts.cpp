/* ming3tts -- Ming-3.0-tts-0.5B (inclusionAI): speech from text, a voice description or a reference
 * recording; 44.1 kHz mono.
 *
 * ============================== THE MODEL ==============================
 *
 * BailingMM's dense speech generator (modeling_bailingmm.py, `sample`), run as upstream runs it with
 * `.to(bfloat16)` -- every buffer, the rotary frequencies included, is bf16:
 *
 *   Talker: Qwen2.5-0.5B (24 layers of 896, 14 query heads over 2 KV heads of 64, q/k/v biases,
 *   theta 1e6, SwiGLU 4864) over the prompt, then one row a frame. Its last hidden state, normed, is
 *   the frame's condition z. The prompt is the chat template of prompt_contract.py: a voice
 *   description goes after the assistant turn, a speaker slot <|vision_pad|> holds a CAM++ speaker
 *   embedding through spk_head (or zeros), and a reference's latents follow `<audio>`.
 *
 *   Flow head (DiT): 8 blocks of 1024 (16 heads of 64, x_transformers' interleaved rotary over
 *   three rows, non-causal, RMS norms, gelu-tanh MLP 4096) over [t + c(z), x(history), x(latent)].
 *   Ten Euler steps of flow matching on the EPSS schedule with sway, from noise to a 64-channel
 *   latent, guided as upstream guides: pred + s (pred - null), the null branch's condition zeros.
 *   Radiance's guidance g is upstream's s + 1 (its default 2 is g = 3).
 *
 *   Stop head: Linear 896 -> 2 on z; the frame is the last when softmax(.)[1] > 0.5 from the fifth
 *   frame on, and that frame is still played. Upstream's static KV of 512 rows ends a piece at
 *   512 - prompt rows (MAX_CACHE_LEN); so does this.
 *
 *   Aggregator: 8 blocks of the same shape over [cls, x(latent)], row 0 projected 1024 -> 896: the
 *   talker's next input.
 *
 *   AudioVAE decoder: each latent is four frames of 882 samples (12.5 latents a second). Not yet
 *   here: the VOCODE pass writes silence of the right length.
 *
 * ============================== STATE ==============================
 *
 * One branch a request (both guidance halves run inside the frame pass, sharing the talker). A lane
 * holds its talker state z, the last latent (the flow head's history), its noise stream (philox,
 * element (f, c) the stream's f 64 + c, drawn at the prompt) and every latent made, which the
 * vocoder reads back. The flow head and aggregator run at a fixed max_lanes entries, an idle lane's
 * rows computed and never read: their buffers are small and persistent, so the ten-step loop can
 * reuse them freely, and every row-wise op keeps a stale row to itself.
 *
 * One card: 0.9B parameters, bound by the step's latency.
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ming3tts {

using namespace rad::arch;

/* ================================================================== the model's constants */
constexpr int64_t kMaxLanes = 4;
/* Upstream's static KV: a prompt and its frames hold at most 512 rows. */
constexpr int64_t kCap = 512, kMaxPrompt = 448;
constexpr int64_t kLat = 64, kSteps = 10, kMinStop = 4;
/* 4 frames of 882 samples a latent at 44.1 kHz. */
constexpr int64_t kSamplesPerLatent = 3528, kSampleRate = 44100;
constexpr int64_t kVocChunk = 4;
/* The talker. */
constexpr int64_t kD = 896, kHeads = 14, kKvHeads = 2, kHd = 64, kFf = 4864;
/* The flow head and the aggregator. */
constexpr int64_t kDd = 1024, kDHeads = 16, kDFf = 4096, kTFreq = 256;
static const double kEps = 1e-6;

/* {language}: upstream's "Target language: X." line, part of the prompt string it encodes. */
static const char* kHead =
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    "Please generate speech based on the following description.\n{language}";
/* {voice}: a built-in (IP) voice's caption and its <|im_end|>, or nothing (text_prepare). */
static const std::string kPlain = std::string(kHead) +
    " Text input:\n{input}<|im_end|>\n<|im_start|>assistant\n{voice}<audio>";
/* A voice description (upstream's FREEFORM, the speaker slot zero). */
static const std::string kDesign = std::string(kHead) +
    "  speaker_1:<|vision_start|><|vision_pad|><|vision_end|>\n Text input:\n{input}<|im_end|>\n"
    "<|im_start|>assistant\n{instructions}<|im_end|><audio>";

enum : int { kGrpLm = 0, kGrpDit = 100, kGrpAgg = 200, kGrpHead = 300 };

/* ================================================================== the networks */
struct LmLayer {
    rad_weight n1 = 0, n2 = 0, q = 0, qb = 0, k = 0, kb = 0, v = 0, vb = 0, o = 0, gu = 0, down = 0;
    rad_op op_n1 = 0, op_q = 0, op_k = 0, op_v = 0, op_rq = 0, op_rk = 0, op_kv = 0, op_attn = 0;
    rad_op op_o = 0, op_add1 = 0, op_n2 = 0, op_gu = 0, op_act = 0, op_down = 0, op_add2 = 0;
};

/* A DiT block (the flow head's and the aggregator's). */
struct Block {
    rad_weight n1 = 0, n2 = 0, q = 0, qb = 0, k = 0, kb = 0, v = 0, vb = 0, o = 0, ob = 0;
    rad_weight f0 = 0, f0b = 0, f2 = 0, f2b = 0;
    rad_op op_n1 = 0, op_q = 0, op_k = 0, op_v = 0, op_rq = 0, op_rk = 0, op_attn = 0, op_o = 0;
    rad_op op_n2 = 0, op_f0 = 0, op_f2 = 0;
};

/* A stack of blocks over `rows` rows of `seq` rows each, and its final norm and projection. */
struct Stack {
    std::vector<Block> blk;
    rad_weight nf = 0, lin = 0, linb = 0, xe = 0, xeb = 0;
    int64_t rows = 0, seq = 0;
    rad_buf cu = 0, pos = 0, last = 0, idx = 0;
    rad_op op_cu = 0, op_pos = 0, op_last = 0, op_idx = 0, op_gl = 0, op_nf = 0, op_lin = 0;
    rad_op op_xe = 0, op_asm = 0;
};

struct Model {
    Names nm{""};
    Geom g{};
    int64_t lanes = 0;
    rad_kvgroup kv = 0;

    /* ---- the talker */
    rad_weight w_tok = 0, w_tokmap = 0, w_rope = 0, w_norm = 0;
    rad_op op_map = 0, op_embed = 0;
    rad_buf b_ids = 0, b_x = 0, b_h = 0, b_q = 0, b_k = 0, b_v = 0, b_attn = 0, b_h2 = 0;
    rad_buf b_gu = 0, b_ff = 0;
    std::vector<LmLayer> lm;
    rad_op op_plast = 0, op_pnorm = 0, op_pstore = 0;
    rad_buf b_plane = 0, b_last = 0;

    /* ---- a lane's state (PERSIST) */
    rad_buf b_hid = 0;        /* [lanes, 896] z, normed */
    rad_buf b_hist = 0;       /* [lanes, 64] the last latent */
    rad_buf b_noise = 0;      /* [lanes kCap, 64] */
    rad_buf b_lat = 0;        /* [lanes kCap, 64] every latent made */
    rad_buf b_ended = 0, b_status = 0;
    /* The prompt's lane set-up: the noise stream's bounds, zeros for the history. */
    rad_buf b_ncu = 0, b_zero = 0;
    rad_op op_ncu = 0, op_randn = 0, op_zero = 0, op_hreset = 0;

    /* ---- the frame (PERSIST, max_lanes entries; guidance halves 2 lanes) */
    rad_buf b_c = 0;          /* [2 lanes, 896]: z then zeros */
    rad_buf b_slog = 0;       /* [lanes, 2] */
    rad_buf b_te0 = 0, b_te1 = 0, b_te = 0;   /* [10, 1024] */
    rad_buf b_cemb = 0, b_y = 0;              /* [2 lanes, 1024] */
    rad_buf b_xh = 0;         /* [2 lanes, 64]: the history, then the latent being integrated */
    rad_buf b_xe = 0;         /* [2 lanes, 1024]: their embeddings */
    rad_buf b_sx = 0, b_sh = 0, b_sq = 0, b_sk = 0, b_sv = 0, b_sa = 0, b_sff = 0;  /* blocks */
    rad_buf b_dl = 0, b_dn = 0, b_vel = 0;    /* last rows, normed, velocity [2 lanes, .] */
    rad_buf b_vd = 0, b_vg = 0, b_vdt = 0;    /* [lanes, 64] */
    rad_buf b_s = 0, b_m1 = 0;                /* [lanes, 1] f32: guidance - 1; -1 a lane */
    rad_buf b_sb = 0, b_m1b = 0;              /* the two in bf16, scale_rows' scalar */
    rad_buf b_nidx = 0;       /* [lanes] i32: lane kCap + frame */
    rad_weight w_stop = 0, w_stopb = 0, w_t0 = 0, w_t0b = 0, w_t2 = 0, w_t2b = 0, w_tfreq = 0;
    rad_weight w_cemb = 0, w_cembb = 0, w_drope = 0, w_dt = 0, w_cls = 0;
    rad_op op_czero = 0, op_xzero = 0, op_zgather = 0, op_stop = 0, op_status = 0;
    rad_op op_t0 = 0, op_tsilu = 0, op_t2 = 0, op_cemb = 0, op_m1 = 0, op_s = 0;
    rad_op op_sb = 0, op_m1b = 0;
    rad_op op_nl[kMaxLanes] = {}, op_nf = 0, op_noise = 0, op_hgather = 0, op_y = 0;
    rad_op op_vd = 0, op_vg = 0, op_vdt = 0, op_step = 0, op_lstore = 0, op_hstore = 0;
    Stack dit{}, agg{};

    /* ---- the vocoder (M5); silence until then */
    rad_buf b_audio = 0;
    rad_op op_silence = 0;
};

static Model g_model[MAX_SLOTS];

/* ================================================================== declare helpers */
static rad_op norm_op(RadBuilder* b, int64_t rows, int64_t n, rad_weight w, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", kEps),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w)),
              { x }, { y });
}

static rad_op bias_op(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                      rad_weight bias, rad_buf x, rad_buf y, const char* act = nullptr,
                      bool res = false) {
    rad_op h = act ? RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                            RAD_WEIGHTS(w, bias))
                   : RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w, bias));
    if (res) return rw(b, h, { x, y }, { y });
    return rw(b, h, { x }, { y });
}

static rad_op rope_op(RadBuilder* b, int64_t rows, int64_t heads, const char* mode, rad_buf x,
                      rad_buf pos) {
    return rw(b, RAD_OP(b, "ds41_rope_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_head", heads),
                                   RAD_INT("head_dim", kHd), RAD_INT("rot", kHd), RAD_INT("off", 0),
                                   RAD_STR("mode", mode), RAD_INT("inverse", 0),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              pos ? std::initializer_list<rad_buf>{ x, pos } : std::initializer_list<rad_buf>{ x },
              { x });
}

static rad_op fill_op(RadBuilder* b, int64_t rows, int64_t n, const char* dtype, double v,
                      rad_buf y) {
    return rw(b, RAD_OP(b, "fill",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", dtype), RAD_F64("value", v)),
                        RAD_NOWEIGHTS),
              {}, { y });
}

/* y[j] = list[j]: int_affine over constant lists. */
static rad_op const_op(RadBuilder* b, const std::vector<int64_t>& v, rad_buf x, rad_buf y) {
    std::string src, mul, add;
    for (size_t j = 0; j < v.size(); ++j) {
        if (j) { src += ' '; mul += ' '; add += ' '; }
        src += "-1";
        mul += "0";
        add += std::to_string(v[j]);
    }
    return rw(b, RAD_OP(b, "int_affine",
                        RAD_PARAMS(RAD_RANGE("M", 1, (int64_t)v.size()), RAD_STR("src", src.c_str()),
                                   RAD_STR("mul", mul.c_str()), RAD_STR("add", add.c_str())),
                        RAD_NOWEIGHTS),
              { x }, { y });
}

static rad_buf pb(RadBuilder* b, Names& nm, const char* name, uint32_t dt,
                  std::initializer_list<int64_t> shape) {
    return decl_b(b, nm.f("%s", name), dt, shape, RAD_BUF_PERSIST);
}

static rad_weight W(RadBuilder* b, Names& nm, const char* dn, const char* src, uint32_t dt,
                    std::initializer_list<int64_t> shape, int group) {
    return wcopy(b, nm.f("%s", dn), src, dt, shape, RAD_ACCESS_PER_TOKEN, group);
}

/* ================================================================== the talker */
static int declare_talker(RadBuilder* b, const RadBuildCtx* ctx, Model& m) {
    Geom& g = m.g;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, D = kD, qd = kHeads * kHd, kd = kKvHeads * kHd;
    {
        RadKVGroupDecl kdcl{};
        kdcl.kind = RAD_KV_FULL;
        kdcl.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        kdcl.n_head_kv = kKvHeads;
        kdcl.head_dim = kHd;
        m.kv = rad_decl_kv_group(b, nm.f("kv_lm"), &kdcl);
        if (!m.kv) return RAD_E_INVAL;
        for (int64_t l = 0; l < g.n_layer; ++l) RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv));
        g.kv_dtype = rad_dtype_name(kdcl.dtype);
    }
    const int64_t V = g.n_vocab_all;
    m.w_tok = W(b, nm, "lm.tok.weight", "model.model.embed_tokens.weight", RAD_BF16, { V, D },
                kGrpLm);
    m.w_tokmap = W(b, nm, "lm.tok_zero", "ming.tok_zero", RAD_I32, { V }, kGrpLm);
    m.w_rope = W(b, nm, "lm.rope", "ming.rope", RAD_F32, { 4096, kHd }, kGrpLm);
    m.w_norm = W(b, nm, "lm.norm.weight", "model.model.norm.weight", RAD_F32, { D }, kGrpLm);
    if (!m.w_tok || !m.w_tokmap || !m.w_rope || !m.w_norm) return RAD_E_INVAL;

    m.b_ids = decl_b(b, nm.f("lm.ids"), RAD_I32, { T });
    m.b_x = decl_b(b, nm.f("lm.x"), RAD_BF16, { T, D });
    m.b_h = decl_b(b, nm.f("lm.h"), RAD_BF16, { T, D });
    m.b_q = decl_b(b, nm.f("lm.q"), RAD_BF16, { T, qd });
    m.b_k = decl_b(b, nm.f("lm.k"), RAD_BF16, { T, kd });
    m.b_v = decl_b(b, nm.f("lm.v"), RAD_BF16, { T, kd });
    m.b_attn = decl_b(b, nm.f("lm.attn"), RAD_BF16, { T, qd });
    m.b_h2 = decl_b(b, nm.f("lm.h2"), RAD_BF16, { T, D });
    m.b_gu = decl_b(b, nm.f("lm.gu"), RAD_BF16, { T, 2 * kFf });
    m.b_ff = decl_b(b, nm.f("lm.ff"), RAD_BF16, { T, kFf });

    /* The speaker slot's <|vision_pad|> maps to -1, which embeds as zeros. */
    m.op_map = rw(b, RAD_OP(b, "token_map",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_vocab", V)),
                            RAD_WEIGHTS(m.w_tokmap)),
                  {}, { m.b_ids });
    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", D),
                                         RAD_INT("n_vocab", V), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(m.w_tok)),
                    { m.b_ids }, { m.b_x });

    m.lm.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        LmLayer& L = m.lm[(size_t)l];
        const int li = (int)l, grp = kGrpLm + 1 + li;
        auto src = [&](const char* s) { return nm.ckpt("model.model.layers.%d.%s", li, s); };
        auto dn = [&](const char* s) { return nm.f("lm.%d.%s", li, s); };
        L.n1 = wcopy(b, dn("attn_norm.weight"), src("input_layernorm.weight"), RAD_F32, { D },
                     RAD_ACCESS_PER_TOKEN, grp);
        L.n2 = wcopy(b, dn("ffn_norm.weight"), src("post_attention_layernorm.weight"), RAD_F32,
                     { D }, RAD_ACCESS_PER_TOKEN, grp);
        L.q = wcopy(b, dn("q.weight"), src("self_attn.q_proj.weight"), RAD_BF16, { qd, D },
                    RAD_ACCESS_PER_TOKEN, grp);
        L.qb = wcopy(b, dn("q.bias"), src("self_attn.q_proj.bias"), RAD_BF16, { qd },
                     RAD_ACCESS_PER_TOKEN, grp);
        L.k = wcopy(b, dn("k.weight"), src("self_attn.k_proj.weight"), RAD_BF16, { kd, D },
                    RAD_ACCESS_PER_TOKEN, grp);
        L.kb = wcopy(b, dn("k.bias"), src("self_attn.k_proj.bias"), RAD_BF16, { kd },
                     RAD_ACCESS_PER_TOKEN, grp);
        L.v = wcopy(b, dn("v.weight"), src("self_attn.v_proj.weight"), RAD_BF16, { kd, D },
                    RAD_ACCESS_PER_TOKEN, grp);
        L.vb = wcopy(b, dn("v.bias"), src("self_attn.v_proj.bias"), RAD_BF16, { kd },
                     RAD_ACCESS_PER_TOKEN, grp);
        L.o = wcopy(b, dn("o.weight"), src("self_attn.o_proj.weight"), RAD_BF16, { D, qd },
                    RAD_ACCESS_PER_TOKEN, grp);
        if (map_concat(b, dn("gate_up.weight"),
                       { src("mlp.gate_proj.weight"), src("mlp.up_proj.weight") }) < 0)
            return RAD_E_INVAL;
        L.gu = decl_w(b, dn("gate_up.weight"), RAD_BF16, { 2 * kFf, D }, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(grp));
        L.down = wcopy(b, dn("down.weight"), src("mlp.down_proj.weight"), RAD_BF16, { D, kFf },
                       RAD_ACCESS_PER_TOKEN, grp);
        if (!L.n1 || !L.n2 || !L.q || !L.qb || !L.k || !L.kb || !L.v || !L.vb || !L.o || !L.gu ||
            !L.down)
            return RAD_E_INVAL;
        L.op_n1 = norm_op(b, T, D, L.n1, m.b_x, m.b_h);
        L.op_q = bias_op(b, T, qd, D, L.q, L.qb, m.b_h, m.b_q);
        L.op_k = bias_op(b, T, kd, D, L.k, L.kb, m.b_h, m.b_k);
        L.op_v = bias_op(b, T, kd, D, L.v, L.vb, m.b_h, m.b_v);
        L.op_rq = rope_op(b, T, kHeads, "neox", m.b_q, 0);
        L.op_rk = rope_op(b, T, kKvHeads, "neox", m.b_k, 0);
        L.op_kv = rw(b, RAD_OP(b, "kv_store",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd),
                                          RAD_INT("n_head_kv", kKvHeads),
                                          RAD_INT("block_size", RAD_KV_BLOCK),
                                          RAD_STR("kv_dtype", g.kv_dtype)),
                               RAD_NOWEIGHTS),
                     { m.b_k, m.b_v }, {});
        /* Causal over the cache, a prompt's rows and a frame's one row alike. */
        L.op_attn = rw(b, RAD_OP(b, "attn_paged",
                                 RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", kHd),
                                            RAD_INT("gqa", kHeads / kKvHeads), RAD_INT("causal", 1),
                                            RAD_INT("window", 0), RAD_INT("n_head", kHeads),
                                            RAD_INT("block_size", RAD_KV_BLOCK),
                                            RAD_INT("max_seqs", g.max_seqs),
                                            RAD_INT("max_ctx", g.max_ctx),
                                            RAD_STR("q_dtype", "bf16"),
                                            RAD_STR("kv_dtype", g.kv_dtype)),
                                 RAD_NOWEIGHTS),
                       { m.b_q }, { m.b_attn });
        L.op_o = gemm_op(b, T, D, qd, L.o, m.b_attn, m.b_h2);
        L.op_add1 = add_op(b, T, D, m.b_x, m.b_h2, m.b_x);
        L.op_n2 = norm_op(b, T, D, L.n2, m.b_x, m.b_h);
        L.op_gu = gemm_op(b, T, 2 * kFf, D, L.gu, m.b_h, m.b_gu);
        L.op_act = rows_op(b, "silu_mul", T, kFf, { m.b_gu }, { m.b_ff });
        L.op_down = gemm_op(b, T, D, kFf, L.down, m.b_ff, m.b_h2);
        L.op_add2 = add_op(b, T, D, m.b_x, m.b_h2, m.b_x);
        if (!L.op_n1 || !L.op_q || !L.op_k || !L.op_v || !L.op_rq || !L.op_rk || !L.op_kv ||
            !L.op_attn || !L.op_o || !L.op_add1 || !L.op_n2 || !L.op_gu || !L.op_act ||
            !L.op_down || !L.op_add2)
            return RAD_E_INVAL;
    }
    /* The last row of each sequence, normed, into its lane. */
    const int64_t Lx = m.lanes;
    m.b_plane = pb(b, nm, "lm.plane", RAD_BF16, { Lx, D });
    m.b_last = pb(b, nm, "lm.last", RAD_BF16, { Lx, D });
    m.b_hid = pb(b, nm, "lane.hid", RAD_BF16, { Lx, D });
    m.op_plast = rows_op(b, "gather_rows", Lx, D, { m.b_x }, { m.b_plane });
    m.op_pnorm = norm_op(b, Lx, D, m.w_norm, m.b_plane, m.b_last);
    m.op_pstore = rows_op(b, "scatter_rows", Lx, D, { m.b_last }, { m.b_hid });
    return m.op_map && m.op_embed && m.op_plast && m.op_pnorm && m.op_pstore ? RAD_OK
                                                                            : RAD_E_INVAL;
}

/* ================================================================== the DiT stacks */
/* `rows` rows in sequences of `seq`, the stack's buffers the frame's shared ones. */
static int declare_stack(RadBuilder* b, Model& m, Stack& s, const char* dn, const char* pre,
                         int64_t rows, int64_t seq, int64_t out, int grp0) {
    Names& nm = m.nm;
    s.rows = rows;
    s.seq = seq;
    const int64_t D = kDd;
    s.blk.resize(8);
    for (int i = 0; i < 8; ++i) {
        Block& B = s.blk[(size_t)i];
        const int grp = grp0 + 1 + i;
        auto src = [&](const char* t) { return nm.ckpt("%s.blocks.%d.%s", pre, i, t); };
        auto d = [&](const char* t) { return nm.f("%s.%d.%s", dn, i, t); };
        auto w = [&](const char* dd, const char* ss, uint32_t dt, std::initializer_list<int64_t> sh) {
            return wcopy(b, d(dd), src(ss), dt, sh, RAD_ACCESS_PER_TOKEN, grp);
        };
        B.n1 = w("n1.weight", "norm1.weight", RAD_F32, { D });
        B.n2 = w("n2.weight", "norm2.weight", RAD_F32, { D });
        B.q = w("q.weight", "attn.to_q.weight", RAD_BF16, { D, D });
        B.qb = w("q.bias", "attn.to_q.bias", RAD_BF16, { D });
        B.k = w("k.weight", "attn.to_k.weight", RAD_BF16, { D, D });
        B.kb = w("k.bias", "attn.to_k.bias", RAD_BF16, { D });
        B.v = w("v.weight", "attn.to_v.weight", RAD_BF16, { D, D });
        B.vb = w("v.bias", "attn.to_v.bias", RAD_BF16, { D });
        B.o = w("o.weight", "attn.to_out.0.weight", RAD_BF16, { D, D });
        B.ob = w("o.bias", "attn.to_out.0.bias", RAD_BF16, { D });
        B.f0 = w("ff0.weight", "mlp.ff.0.0.weight", RAD_BF16, { kDFf, D });
        B.f0b = w("ff0.bias", "mlp.ff.0.0.bias", RAD_BF16, { kDFf });
        B.f2 = w("ff2.weight", "mlp.ff.2.weight", RAD_BF16, { D, kDFf });
        B.f2b = w("ff2.bias", "mlp.ff.2.bias", RAD_BF16, { D });
        if (!B.n1 || !B.n2 || !B.q || !B.qb || !B.k || !B.kb || !B.v || !B.vb || !B.o || !B.ob ||
            !B.f0 || !B.f0b || !B.f2 || !B.f2b)
            return RAD_E_INVAL;
        B.op_n1 = norm_op(b, rows, D, B.n1, m.b_sx, m.b_sh);
        B.op_q = bias_op(b, rows, D, D, B.q, B.qb, m.b_sh, m.b_sq);
        B.op_k = bias_op(b, rows, D, D, B.k, B.kb, m.b_sh, m.b_sk);
        B.op_v = bias_op(b, rows, D, D, B.v, B.vb, m.b_sh, m.b_sv);
        B.op_rq = rope_op(b, rows, kDHeads, "gptj", m.b_sq, 0);
        B.op_rk = rope_op(b, rows, kDHeads, "gptj", m.b_sk, 0);
        B.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", kHd),
                                            RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                            RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)kHd)),
                                            RAD_INT("max_seqlen", seq)),
                                 RAD_NOWEIGHTS),
                       { m.b_sq, m.b_sk, m.b_sv }, { m.b_sa });
        /* x + attn(...) and x + mlp(...): the residual in the projections' store, each sum
         * rounded once as the reference's bf16 adds are. */
        B.op_o = bias_op(b, rows, D, D, B.o, B.ob, m.b_sa, m.b_sx, nullptr, true);
        B.op_n2 = norm_op(b, rows, D, B.n2, m.b_sx, m.b_sh);
        B.op_f0 = bias_op(b, rows, kDFf, D, B.f0, B.f0b, m.b_sh, m.b_sff, "gelu_tanh");
        B.op_f2 = bias_op(b, rows, D, kDFf, B.f2, B.f2b, m.b_sff, m.b_sx, nullptr, true);
        if (!B.op_n1 || !B.op_q || !B.op_k || !B.op_v || !B.op_rq || !B.op_rk || !B.op_attn ||
            !B.op_o || !B.op_n2 || !B.op_f0 || !B.op_f2)
            return RAD_E_INVAL;
    }
    const int64_t E = rows / seq;   /* entries */
    s.nf = wcopy(b, nm.f("%s.final.norm.weight", dn), nm.ckpt("%s.final_layer.norm_final.weight", pre),
                 RAD_F32, { D }, RAD_ACCESS_PER_TOKEN, grp0);
    s.lin = wcopy(b, nm.f("%s.final.weight", dn), nm.ckpt("%s.final_layer.linear.weight", pre),
                  RAD_BF16, { out, D }, RAD_ACCESS_PER_TOKEN, grp0);
    s.linb = wcopy(b, nm.f("%s.final.bias", dn), nm.ckpt("%s.final_layer.linear.bias", pre),
                   RAD_BF16, { out }, RAD_ACCESS_PER_TOKEN, grp0);
    s.xe = wcopy(b, nm.f("%s.x_embed.weight", dn), nm.ckpt("%s.x_embedder.weight", pre), RAD_BF16,
                 { D, kLat }, RAD_ACCESS_PER_TOKEN, grp0);
    s.xeb = wcopy(b, nm.f("%s.x_embed.bias", dn), nm.ckpt("%s.x_embedder.bias", pre), RAD_BF16,
                  { D }, RAD_ACCESS_PER_TOKEN, grp0);
    if (!s.nf || !s.lin || !s.linb || !s.xe || !s.xeb) return RAD_E_INVAL;
    s.cu = pb(b, nm, nm.ckpt("%s.cu", dn), RAD_I32, { E + 1 });
    s.pos = pb(b, nm, nm.ckpt("%s.pos", dn), RAD_I32, { rows });
    s.last = pb(b, nm, nm.ckpt("%s.last", dn), RAD_I32, { E });
    s.idx = pb(b, nm, nm.ckpt("%s.idx", dn), RAD_I32, { rows });
    s.op_cu = iota_op(b, E + 1, 0, seq, s.cu);
    s.op_pos = rw(b, RAD_OP(b, "iota",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("start", 0),
                                       RAD_INT("step", 1), RAD_INT("period", seq)),
                            RAD_NOWEIGHTS),
                  {}, { s.pos });
    /* The row each entry's output is read from: the flow head's latent row (its last), the
     * aggregator's cls row (its first). */
    s.op_last = iota_op(b, E, seq == 3 ? 2 : 0, seq, s.last);
    s.op_gl = rows_op(b, "gather_rows", E, D, { m.b_sx, s.last }, { m.b_dl });
    s.op_nf = norm_op(b, E, D, s.nf, m.b_dl, m.b_dn);
    if (!s.cu || !s.pos || !s.last || !s.idx || !s.op_cu || !s.op_pos || !s.op_last || !s.op_gl ||
        !s.op_nf)
        return RAD_E_INVAL;
    for (const Block& B : s.blk) {
        const rad_buf rd[] = { s.cu, s.pos };
        RAD_ARCH_TRY(rad_op_reads(b, B.op_attn, rd, 1));
        RAD_ARCH_TRY(rad_op_reads(b, B.op_rq, rd + 1, 1));
        RAD_ARCH_TRY(rad_op_reads(b, B.op_rk, rd + 1, 1));
    }
    return RAD_OK;
}

static int declare_frame(RadBuilder* b, Model& m) {
    Names& nm = m.nm;
    const int64_t Lx = m.lanes, L2 = 2 * Lx, D = kDd;
    /* ---- lane state */
    m.b_hist = pb(b, nm, "lane.hist", RAD_BF16, { Lx, kLat });
    m.b_noise = pb(b, nm, "lane.noise", RAD_BF16, { Lx * kCap, kLat });
    m.b_lat = pb(b, nm, "lane.latents", RAD_BF16, { Lx * kCap, kLat });
    m.b_ended = pb(b, nm, "lane.ended", RAD_I32, { Lx });
    m.b_status = pb(b, nm, "lane.status", RAD_I32, { Lx });
    m.b_ncu = pb(b, nm, "lane.ncu", RAD_I32, { Lx + 1 });
    m.b_zero = pb(b, nm, "lane.zero", RAD_BF16, { Lx, kLat });
    m.op_ncu = iota_op(b, Lx + 1, 0, kCap, m.b_ncu);
    m.op_randn = rw(b, RAD_OP(b, "randn_lanes",
                              RAD_PARAMS(RAD_RANGE("M", 1, Lx * kCap), RAD_INT("n", kLat),
                                         RAD_INT("stride", kCap), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_ncu, m.b_noise }, { m.b_noise });
    m.op_zero = fill_op(b, Lx, kLat, "bf16", 0.0, m.b_zero);
    m.op_hreset = rows_op(b, "scatter_rows", Lx, kLat, { m.b_zero }, { m.b_hist });

    /* ---- the frame's buffers */
    m.b_c = pb(b, nm, "frame.c", RAD_BF16, { L2, kD });
    m.b_slog = pb(b, nm, "frame.stop", RAD_BF16, { Lx, 2 });
    m.b_te0 = pb(b, nm, "frame.te0", RAD_BF16, { kSteps, D });
    m.b_te1 = pb(b, nm, "frame.te1", RAD_BF16, { kSteps, D });
    m.b_te = pb(b, nm, "frame.te", RAD_BF16, { kSteps, D });
    m.b_cemb = pb(b, nm, "frame.cemb", RAD_BF16, { L2, D });
    m.b_y = pb(b, nm, "frame.y", RAD_BF16, { L2, D });
    m.b_xh = pb(b, nm, "frame.xh", RAD_BF16, { L2, kLat });
    m.b_xe = pb(b, nm, "frame.xe", RAD_BF16, { L2, D });
    const int64_t R = 3 * L2;
    m.b_sx = pb(b, nm, "frame.sx", RAD_BF16, { R, D });
    m.b_sh = pb(b, nm, "frame.sh", RAD_BF16, { R, D });
    m.b_sq = pb(b, nm, "frame.sq", RAD_BF16, { R, D });
    m.b_sk = pb(b, nm, "frame.sk", RAD_BF16, { R, D });
    m.b_sv = pb(b, nm, "frame.sv", RAD_BF16, { R, D });
    m.b_sa = pb(b, nm, "frame.sa", RAD_BF16, { R, D });
    m.b_sff = pb(b, nm, "frame.sff", RAD_BF16, { R, kDFf });
    m.b_dl = pb(b, nm, "frame.dl", RAD_BF16, { L2, D });
    m.b_dn = pb(b, nm, "frame.dn", RAD_BF16, { L2, D });
    m.b_vel = pb(b, nm, "frame.vel", RAD_BF16, { L2, kLat });
    m.b_vd = pb(b, nm, "frame.vd", RAD_BF16, { Lx, kLat });
    m.b_vg = pb(b, nm, "frame.vg", RAD_BF16, { Lx, kLat });
    m.b_vdt = pb(b, nm, "frame.vdt", RAD_BF16, { Lx, kLat });
    m.b_s = pb(b, nm, "frame.s", RAD_F32, { Lx, 1 });
    m.b_m1 = pb(b, nm, "frame.m1", RAD_F32, { Lx, 1 });
    m.b_sb = pb(b, nm, "frame.sb", RAD_BF16, { Lx, 1 });
    m.b_m1b = pb(b, nm, "frame.m1b", RAD_BF16, { Lx, 1 });
    m.b_nidx = pb(b, nm, "frame.nidx", RAD_I32, { Lx });
    m.b_audio = pb(b, nm, "voc.audio", RAD_F32, { kVocChunk * kSamplesPerLatent, 1 });
    if (!m.b_hist || !m.b_noise || !m.b_lat || !m.b_ended || !m.b_status || !m.b_ncu ||
        !m.b_zero || !m.b_c || !m.b_slog || !m.b_te0 || !m.b_te1 || !m.b_te || !m.b_cemb ||
        !m.b_y || !m.b_xh || !m.b_xe || !m.b_sx || !m.b_sh || !m.b_sq || !m.b_sk || !m.b_sv ||
        !m.b_sa || !m.b_sff || !m.b_dl || !m.b_dn || !m.b_vel || !m.b_vd || !m.b_vg ||
        !m.b_vdt || !m.b_s || !m.b_m1 || !m.b_sb || !m.b_m1b || !m.b_nidx || !m.b_audio)
        return RAD_E_INVAL;

    /* ---- weights outside the stacks */
    const char* fp = "flowloss.cfm.model";
    m.w_stop = W(b, nm, "head.stop.weight", "stop_head.weight", RAD_BF16, { 2, kD }, kGrpHead);
    m.w_stopb = W(b, nm, "head.stop.bias", "stop_head.bias", RAD_BF16, { 2 }, kGrpHead);
    m.w_tfreq = W(b, nm, "dit.tfreq", "ming.tfreq", RAD_BF16, { kSteps, kTFreq }, kGrpDit);
    m.w_t0 = W(b, nm, "dit.t0.weight", nm.ckpt("%s.t_embedder.time_mlp.0.weight", fp), RAD_BF16,
               { D, kTFreq }, kGrpDit);
    m.w_t0b = W(b, nm, "dit.t0.bias", nm.ckpt("%s.t_embedder.time_mlp.0.bias", fp), RAD_BF16, { D },
                kGrpDit);
    m.w_t2 = W(b, nm, "dit.t2.weight", nm.ckpt("%s.t_embedder.time_mlp.2.weight", fp), RAD_BF16,
               { D, D }, kGrpDit);
    m.w_t2b = W(b, nm, "dit.t2.bias", nm.ckpt("%s.t_embedder.time_mlp.2.bias", fp), RAD_BF16, { D },
                kGrpDit);
    m.w_cemb = W(b, nm, "dit.c.weight", nm.ckpt("%s.c_embedder.cond_embedder.weight", fp), RAD_BF16,
                 { D, kD }, kGrpDit);
    m.w_cembb = W(b, nm, "dit.c.bias", nm.ckpt("%s.c_embedder.cond_embedder.bias", fp), RAD_BF16,
                  { D }, kGrpDit);
    m.w_drope = W(b, nm, "dit.rope", "ming.dit_rope", RAD_F32, { 3, kHd }, kGrpDit);
    m.w_dt = W(b, nm, "dit.dt", "ming.dt", RAD_F32, { kSteps }, kGrpDit);
    m.w_cls = W(b, nm, "agg.cls.weight", "linear_proj_audio.word_embedder.weight", RAD_BF16,
                { 1, D }, kGrpAgg);
    if (!m.w_stop || !m.w_stopb || !m.w_tfreq || !m.w_t0 || !m.w_t0b || !m.w_t2 || !m.w_t2b ||
        !m.w_cemb || !m.w_cembb || !m.w_drope || !m.w_dt || !m.w_cls)
        return RAD_E_INVAL;

    /* ---- 1. the condition: z (by entry) then zeros, and the stop head */
    m.op_czero = fill_op(b, L2, kD, "bf16", 0.0, m.b_c);
    m.op_zgather = rows_op(b, "gather_rows", Lx, kD, { m.b_hid }, { m.b_c });
    m.op_stop = bias_op(b, Lx, 2, kD, m.w_stop, m.w_stopb, m.b_c, m.b_slog);
    m.op_status = rw(b, RAD_OP(b, "stop_status",
                               RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("min_frame", kMinStop),
                                          RAD_INT("cap", kCap)),
                               RAD_NOWEIGHTS),
                     { m.b_slog, m.b_ended, m.b_status }, { m.b_ended, m.b_status });
    /* ---- 2. the ten timesteps' embeddings, the conditions' */
    m.op_t0 = bias_op(b, kSteps, D, kTFreq, m.w_t0, m.w_t0b, 0, m.b_te0);
    m.op_tsilu = unary(b, "silu", kSteps, D, m.b_te0, m.b_te1);
    m.op_t2 = bias_op(b, kSteps, D, D, m.w_t2, m.w_t2b, m.b_te1, m.b_te);
    m.op_cemb = bias_op(b, L2, D, kD, m.w_cemb, m.w_cembb, m.b_c, m.b_cemb);
    /* Upstream's guidance s per entry, from the request's g = s + 1. */
    m.op_m1 = fill_op(b, Lx, 1, "f32", -1.0, m.b_m1);
    m.op_s = add_op(b, Lx, 1, "f32", 0, m.b_m1, m.b_s);
    /* scale_rows reads its scalar in bf16: s rounded there (exact for the default 2 and any
     * guidance of a few bits), -1 exact. */
    m.op_sb = rw(b, RAD_OP(b, "cast",
                           RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", 1), RAD_STR("from", "f32"),
                                      RAD_STR("to", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_s }, { m.b_sb });
    m.op_m1b = fill_op(b, Lx, 1, "bf16", -1.0, m.b_m1b);
    /* ---- 3. the starting noise and the history */
    m.op_xzero = fill_op(b, L2, kLat, "bf16", 0.0, m.b_xh);
    /* nidx = lane * kCap: one op a lane count, a device int_affine's lists being exactly its rows. */
    for (int64_t n = 1; n <= Lx; ++n) {
        std::string src, mul, add;
        for (int64_t j = 0; j < n; ++j) {
            if (j) { src += ' '; mul += ' '; add += ' '; }
            src += std::to_string(j);
            mul += std::to_string(kCap);
            add += "0";
        }
        m.op_nl[n - 1] = rw(b, RAD_OP(b, "int_affine",
                                      RAD_PARAMS(RAD_RANGE("M", n, n), RAD_STR("src", src.c_str()),
                                                 RAD_STR("mul", mul.c_str()),
                                                 RAD_STR("add", add.c_str())),
                                      RAD_NOWEIGHTS),
                            {}, { m.b_nidx });
        if (!m.op_nl[n - 1]) return RAD_E_INVAL;
    }
    m.op_nf = add_op(b, Lx, 1, "i32", m.b_nidx, 0, m.b_nidx);
    m.op_noise = rows_op(b, "gather_rows", Lx, kLat, { m.b_noise, m.b_nidx }, { m.b_xh });
    m.op_hgather = rows_op(b, "gather_rows", Lx, kLat, { m.b_hist }, { m.b_xh });

    /* ---- 4. the flow head: 2 lanes entries of [y, x(history), x(latent)] */
    RAD_ARCH_TRY(declare_stack(b, m, m.dit, "dit", fp, R, 3, kLat, kGrpDit));
    m.dit.op_xe = bias_op(b, L2, D, kLat, m.dit.xe, m.dit.xeb, m.b_xh, m.b_xe);
    {
        std::vector<int64_t> v;
        for (int64_t e = 0; e < L2; ++e) {
            v.push_back(e);                       /* y */
            v.push_back(-1 - (e % Lx));           /* the history */
            v.push_back(-1 - (Lx + e % Lx));      /* the latent */
        }
        m.dit.op_idx = const_op(b, v, m.dit.idx, m.dit.idx);
    }
    m.op_y = add_op(b, L2, D, m.b_cemb, m.b_te, m.b_y);
    m.dit.op_asm = rows_op(b, "gather_rows2", R, D, { m.b_y, m.b_xe, m.dit.idx }, { m.b_sx });
    m.dit.op_lin = bias_op(b, L2, kLat, D, m.dit.lin, m.dit.linb, m.b_dn, m.b_vel);
    /* ---- 5. guidance and the Euler step */
    /* d = rd(pred - null): the negation is exact, so bf16(bf16(-null) + pred) is that one rounding. */
    m.op_vd = rw(b, RAD_OP(b, "scale_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kLat),
                                      RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_vel, m.b_m1b }, { m.b_vd });
    m.op_vg = rw(b, RAD_OP(b, "scale_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kLat),
                                      RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_vd, m.b_sb, m.b_vel }, { m.b_vg });
    m.op_vdt = rw(b, RAD_OP(b, "scale",
                            RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kLat),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_dt)),
                  { m.b_vg }, { m.b_vdt });
    m.op_step = add_op(b, Lx, kLat, m.b_xh, m.b_vdt, m.b_xh);
    /* ---- 6. the latent into the lane */
    m.op_lstore = rows_op(b, "scatter_rows", Lx, kLat, { m.b_xh, m.b_nidx }, { m.b_lat });
    m.op_hstore = rows_op(b, "scatter_rows", Lx, kLat, { m.b_xh }, { m.b_hist });

    /* ---- 7. the aggregator: lanes entries of [cls, x(latent)], row 0 the talker's next input */
    RAD_ARCH_TRY(declare_stack(b, m, m.agg, "agg", "linear_proj_audio", 2 * Lx, 2, kD, kGrpAgg));
    m.agg.op_xe = bias_op(b, Lx, D, kLat, m.agg.xe, m.agg.xeb, m.b_xh, m.b_xe);
    {
        std::vector<int64_t> v;
        for (int64_t e = 0; e < Lx; ++e) {
            v.push_back(0);
            v.push_back(-1 - e);
        }
        m.agg.op_idx = const_op(b, v, m.agg.idx, m.agg.idx);
    }
    m.agg.op_asm = rows_op(b, "gather_rows2", 2 * Lx, D, { m.b_xe, m.agg.idx }, { m.b_sx });
    m.agg.op_lin = bias_op(b, Lx, kD, D, m.agg.lin, m.agg.linb, m.b_dn, m.b_x);

    /* ---- the vocoder: silence (M5) */
    m.op_silence = fill_op(b, kVocChunk * kSamplesPerLatent, 1, "f32", 0.0, m.b_audio);

    return m.op_czero && m.op_zgather && m.op_stop && m.op_status && m.op_t0 && m.op_tsilu &&
                   m.op_t2 && m.op_cemb && m.op_m1 && m.op_s && m.op_sb && m.op_m1b && m.op_xzero &&
                   m.op_nf && m.op_noise && m.op_hgather && m.dit.op_xe && m.dit.op_idx &&
                   m.op_y && m.dit.op_asm && m.dit.op_lin && m.op_vd && m.op_vg && m.op_vdt &&
                   m.op_step && m.op_lstore && m.op_hstore && m.agg.op_xe && m.agg.op_idx &&
                   m.agg.op_asm && m.agg.op_lin && m.op_silence && m.op_ncu && m.op_randn &&
                   m.op_zero && m.op_hreset
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ================================================================== check_format, declare */
static int check_format(const RadModelMeta* meta) {
    if (rad_meta_geti(meta, "llm_config.hidden_size", 0) != kD ||
        rad_meta_geti(meta, "llm_config.num_attention_heads", 0) != kHeads ||
        rad_meta_geti(meta, "llm_config.num_key_value_heads", 0) != kKvHeads ||
        rad_meta_geti(meta, "llm_config.intermediate_size", 0) != kFf ||
        rad_meta_geti(meta, "ditar_config.hidden_size", 0) != kDd ||
        rad_meta_geti(meta, "ditar_config.depth", 0) != 8 ||
        rad_meta_geti(meta, "aggregator_config.depth", 0) != 8 ||
        rad_meta_geti(meta, "audio_tokenizer_config.patch_size", 0) != 4 ||
        rad_meta_geti(meta, "audio_tokenizer_config.sample_rate", 0) != kSampleRate) {
        fprintf(stderr, "radiance: ming3tts: not the released Ming-3.0-tts-0.5B layout (a Qwen2.5 "
                        "0.5B talker, an 8-block flow head of 1024, a 44.1 kHz AudioVAE)\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: ming3tts: Ming-3.0-tts is served on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    Geom& g = m.g;
    g.n_layer = rad_meta_geti(meta, "llm_config.num_hidden_layers", 24);
    g.n_embd = kD;
    g.n_head = g.n_head_all = kHeads;
    g.n_head_kv = g.n_head_kv_all = kKvHeads;
    g.head_dim = kHd;
    g.n_ff = g.n_ff_all = kFf;
    g.n_vocab = g.n_vocab_all = rad_meta_geti(meta, "llm_config.vocab_size", 151936);
    g.max_tok = ctx->max_tok;
    g.max_seqs = ctx->max_seqs;
    g.max_ctx = ctx->max_ctx;
    m.lanes = std::min<int64_t>(kMaxLanes, std::max<int64_t>(1, ctx->max_seqs));
    if (g.max_tok < kMaxPrompt) {
        fprintf(stderr, "radiance: ming3tts: a pass carries %lld rows; a prompt needs %lld\n",
                (long long)g.max_tok, (long long)kMaxPrompt);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(declare_talker(b, ctx, m));
    RAD_ARCH_TRY(declare_frame(b, m));

    if (!ctx->shape_probe) {
        RadAudioGenDecl d{};
        d.name = "ming-3.0-tts";
        d.tmpl = kDesign.c_str();
        d.tmpl_plain = kPlain.c_str();
        d.branches = 1;
        d.prompt_whole = 1;
        d.first_frame = 0;
        d.max_prompt = kMaxPrompt;
        d.max_frames = kCap;
        d.frame_rate_num = 25;
        d.frame_rate_den = 2;
        d.lat_num = 1;
        d.lat_den = 1;
        d.samples_per_latent = kSamplesPerLatent;
        d.sample_rate = kSampleRate;
        d.channels = 1;
        d.default_cfg = 3.0;
        d.max_lanes = m.lanes;
        d.status = m.b_status;
        d.audio_out = m.b_audio;
        d.voc_chunk = kVocChunk;
        d.voc_context = 0;
        RAD_ARCH_TRY(rad_declare_audio_generator(b, &d));
    }
    rad_note(b, "Ming-3.0-tts -- talker %lld layers (%lld heads over %lld KV), flow head and "
                "aggregator 8 blocks of %lld, %lld lanes",
             (long long)g.n_layer, (long long)kHeads, (long long)kKvHeads, (long long)kDd,
             (long long)m.lanes);
    return RAD_OK;
}

/* ================================================================== step */
static void step_talker(RadCtx* c, const RadBatch* batch, const Model& m) {
    const int64_t T = batch->n_tok;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand rope = RAD_W(m.w_rope);
    const RadKVGroupBatch* kvb = kv_batch(batch, m.kv);
    const RadOperand bt = praw2(kvb->block_table, RAD_I32, batch->n_seq, kvb->block_table_pitch);
    const RadOperand bcu = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    int layer = 0;
    for (const LmLayer& L : m.lm) {
        RAD_ISSUE_N(c, L.op_n1, T, brows(m.b_x, T), RAD_W(L.n1), brows(m.b_h, T));
        RAD_ISSUE_N(c, L.op_q, T, brows(m.b_h, T), RAD_W(L.q), RAD_W(L.qb), RAD_NONE,
                    brows(m.b_q, T));
        RAD_ISSUE_N(c, L.op_k, T, brows(m.b_h, T), RAD_W(L.k), RAD_W(L.kb), RAD_NONE,
                    brows(m.b_k, T));
        RAD_ISSUE_N(c, L.op_v, T, brows(m.b_h, T), RAD_W(L.v), RAD_W(L.vb), RAD_NONE,
                    brows(m.b_v, T));
        RAD_ISSUE_N(c, L.op_rq, T, brows(m.b_q, T), rope, pos);
        RAD_ISSUE_N(c, L.op_rk, T, brows(m.b_k, T), rope, pos);
        RAD_ISSUE_N(c, L.op_kv, T, brows(m.b_k, T), brows(m.b_v, T),
                    praw(kvb->slot_mapping, RAD_I32, T), kv_cache(m.kv, layer));
        RAD_ISSUE_N(c, L.op_attn, batch->max_q_len, brows(m.b_q, T), kv_cache(m.kv, layer), bt,
                    praw(kvb->seqused, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE, bcu,
                    brows(m.b_attn, T));
        RAD_ISSUE_N(c, L.op_o, T, brows(m.b_attn, T), RAD_W(L.o), brows(m.b_h2, T));
        RAD_ISSUE_N(c, L.op_add1, T, brows(m.b_x, T), brows(m.b_h2, T), brows(m.b_x, T));
        RAD_ISSUE_N(c, L.op_n2, T, brows(m.b_x, T), RAD_W(L.n2), brows(m.b_h, T));
        RAD_ISSUE_N(c, L.op_gu, T, brows(m.b_h, T), RAD_W(L.gu), brows(m.b_gu, T));
        RAD_ISSUE_N(c, L.op_act, T, brows(m.b_gu, T), brows(m.b_ff, T));
        RAD_ISSUE_N(c, L.op_down, T, brows(m.b_ff, T), RAD_W(L.down), brows(m.b_h2, T));
        RAD_ISSUE_N(c, L.op_add2, T, brows(m.b_x, T), brows(m.b_h2, T), brows(m.b_x, T));
        ++layer;
    }
    /* Each sequence's last row, normed, into its lane (slot = lane: one branch). */
    const int64_t S = batch->n_seq;
    const RadAudioGenBatch* A = batch->agen_b;
    RAD_ISSUE_N(c, m.op_plast, S, brows(m.b_x, T), praw(A->last_row, RAD_I32, S),
                brows(m.b_plane, S));
    RAD_ISSUE_N(c, m.op_pnorm, S, brows(m.b_plane, S), RAD_W(m.w_norm), brows(m.b_last, S));
    RAD_ISSUE_N(c, m.op_pstore, S, brows(m.b_last, S), praw(A->slot, RAD_I32, S),
                brows(m.b_hid, m.lanes));
}

static void step_prompt(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t T = batch->n_tok, n = A->n_lane, Lx = m.lanes;
    if (batch->n_seq != n) {
        rad_step_fail(c, "ming3tts: a prompt pass needs one sequence a lane");
        return;
    }
    RAD_ISSUE_N(c, m.op_map, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tokmap),
                brows(m.b_ids, T));
    RAD_ISSUE_N(c, m.op_embed, T, brows(m.b_ids, T), RAD_W(m.w_tok), brows(m.b_x, T));
    step_talker(c, batch, m);
    /* The lanes' noise streams (a prompt's last pass: `last` is randn_lanes' first-step flag) and
     * an empty history. */
    const RadOperand lanes = praw(A->lane, RAD_I32, n);
    RAD_ISSUE_N(c, m.op_ncu, n + 1, brows(m.b_ncu, n + 1));
    RAD_ISSUE_N(c, m.op_randn, n * kCap, praw(A->last, RAD_I32, n), praw(A->seed, RAD_U32, 2 * n),
                lanes, brows(m.b_ncu, n + 1), brows(m.b_noise, Lx * kCap));
    RAD_ISSUE_N(c, m.op_zero, n, brows(m.b_zero, n));
    RAD_ISSUE_N(c, m.op_hreset, n, brows(m.b_zero, n), lanes, brows(m.b_hist, Lx));
}

/* A stack over its fixed rows: the sequence already assembled in b_sx. */
static void step_stack(RadCtx* c, const Model& m, const Stack& s) {
    const int64_t R = s.rows, E = R / s.seq;
    const RadOperand cu = brows(s.cu, E + 1), pos = brows(s.pos, R);
    const RadOperand rope = RAD_W(m.w_drope);
    for (const Block& B : s.blk) {
        RAD_ISSUE_N(c, B.op_n1, R, brows(m.b_sx, R), RAD_W(B.n1), brows(m.b_sh, R));
        RAD_ISSUE_N(c, B.op_q, R, brows(m.b_sh, R), RAD_W(B.q), RAD_W(B.qb), RAD_NONE,
                    brows(m.b_sq, R));
        RAD_ISSUE_N(c, B.op_k, R, brows(m.b_sh, R), RAD_W(B.k), RAD_W(B.kb), RAD_NONE,
                    brows(m.b_sk, R));
        RAD_ISSUE_N(c, B.op_v, R, brows(m.b_sh, R), RAD_W(B.v), RAD_W(B.vb), RAD_NONE,
                    brows(m.b_sv, R));
        RAD_ISSUE_N(c, B.op_rq, R, brows(m.b_sq, R), rope, pos);
        RAD_ISSUE_N(c, B.op_rk, R, brows(m.b_sk, R), rope, pos);
        RAD_ISSUE_N(c, B.op_attn, R, brows(m.b_sq, R), brows(m.b_sk, R), brows(m.b_sv, R), cu,
                    brows(m.b_sa, R));
        RAD_ISSUE_N(c, B.op_o, R, brows(m.b_sa, R), RAD_W(B.o), RAD_W(B.ob), brows(m.b_sx, R),
                    brows(m.b_sx, R));
        RAD_ISSUE_N(c, B.op_n2, R, brows(m.b_sx, R), RAD_W(B.n2), brows(m.b_sh, R));
        RAD_ISSUE_N(c, B.op_f0, R, brows(m.b_sh, R), RAD_W(B.f0), RAD_W(B.f0b), RAD_NONE,
                    brows(m.b_sff, R));
        RAD_ISSUE_N(c, B.op_f2, R, brows(m.b_sff, R), RAD_W(B.f2), RAD_W(B.f2b), brows(m.b_sx, R),
                    brows(m.b_sx, R));
    }
    RAD_ISSUE_N(c, s.op_last, E, brows(s.last, E));
    RAD_ISSUE_N(c, s.op_gl, E, brows(m.b_sx, R), brows(s.last, E), brows(m.b_dl, E));
    RAD_ISSUE_N(c, s.op_nf, E, brows(m.b_dl, E), RAD_W(s.nf), brows(m.b_dn, E));
}

static void stack_tables(RadCtx* c, const Stack& s) {
    const int64_t R = s.rows, E = R / s.seq;
    RAD_ISSUE_N(c, s.op_cu, E + 1, brows(s.cu, E + 1));
    RAD_ISSUE_N(c, s.op_pos, R, brows(s.pos, R));
    RAD_ISSUE_N(c, s.op_idx, R, brows(s.idx, R), brows(s.idx, R));
}

static void step_frame(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t n = A->n_lane, Lx = m.lanes, L2 = 2 * Lx, D = kDd;
    if (batch->n_seq != n || batch->n_tok != n) {
        rad_step_fail(c, "ming3tts: a frame pass needs one row a lane");
        return;
    }
    const RadOperand lanes = praw(A->lane, RAD_I32, n), frame = praw(A->frame, RAD_I32, n);
    const RadOperand slot = praw(A->slot, RAD_I32, n);
    /* Rows [Lx, Lx + n) of a [2 Lx, w] plane: the null half, or the latent being integrated. */
    auto hi = [&](rad_buf h, int64_t w) { return brow_slice(h, Lx, n, w); };

    /* 1. the condition and the stop */
    RAD_ISSUE_N(c, m.op_czero, L2, brows(m.b_c, L2));
    RAD_ISSUE_N(c, m.op_zgather, n, brows(m.b_hid, Lx), slot, brows(m.b_c, n));
    RAD_ISSUE_N(c, m.op_stop, n, brows(m.b_c, n), RAD_W(m.w_stop), RAD_W(m.w_stopb), RAD_NONE,
                brows(m.b_slog, n));
    RAD_ISSUE_N(c, m.op_status, n, brows(m.b_slog, n), lanes, frame,
                praw(batch->positions, RAD_I32, n), brows(m.b_ended, Lx), brows(m.b_status, Lx));
    /* 2. the timesteps' embeddings, the conditions', the guidance */
    RAD_ISSUE_N(c, m.op_t0, kSteps, RAD_W(m.w_tfreq), RAD_W(m.w_t0), RAD_W(m.w_t0b), RAD_NONE,
                brows(m.b_te0, kSteps));
    RAD_ISSUE_N(c, m.op_tsilu, kSteps, brows(m.b_te0, kSteps), brows(m.b_te1, kSteps));
    RAD_ISSUE_N(c, m.op_t2, kSteps, brows(m.b_te1, kSteps), RAD_W(m.w_t2), RAD_W(m.w_t2b),
                RAD_NONE, brows(m.b_te, kSteps));
    RAD_ISSUE_N(c, m.op_cemb, L2, brows(m.b_c, L2), RAD_W(m.w_cemb), RAD_W(m.w_cembb), RAD_NONE,
                brows(m.b_cemb, L2));
    RAD_ISSUE_N(c, m.op_m1, n, brows(m.b_m1, n));
    RAD_ISSUE_N(c, m.op_s, n, praw2(A->cfg, RAD_F32, n, 1), brows(m.b_m1, n), brows(m.b_s, n));
    RAD_ISSUE_N(c, m.op_sb, n, brows(m.b_s, n), brows(m.b_sb, n));
    RAD_ISSUE_N(c, m.op_m1b, n, brows(m.b_m1b, n));
    /* 3. noise and history */
    RAD_ISSUE_N(c, m.op_xzero, L2, brows(m.b_xh, L2));
    RAD_ISSUE_N(c, m.op_nl[n - 1], n, lanes, brows(m.b_nidx, n));
    RAD_ISSUE_N(c, m.op_nf, n, brows(m.b_nidx, n), praw2(A->frame, RAD_I32, n, 1),
                brows(m.b_nidx, n));
    RAD_ISSUE_N(c, m.op_noise, n, brows(m.b_noise, Lx * kCap), brows(m.b_nidx, n), hi(m.b_xh, kLat));
    RAD_ISSUE_N(c, m.op_hgather, n, brows(m.b_hist, Lx), lanes, brows(m.b_xh, n));
    /* 4. ten guided Euler steps */
    stack_tables(c, m.dit);
    RAD_ISSUE_N(c, m.dit.op_xe, Lx, brows(m.b_xh, Lx), RAD_W(m.dit.xe), RAD_W(m.dit.xeb), RAD_NONE,
                brows(m.b_xe, Lx));
    const int64_t R = m.dit.rows;
    for (int64_t k = 0; k < kSteps; ++k) {
        RAD_ISSUE_N(c, m.op_y, L2, brows(m.b_cemb, L2), brow_slice(m.b_te, k, 1, D),
                    brows(m.b_y, L2));
        RAD_ISSUE_N(c, m.dit.op_xe, Lx, brow_slice(m.b_xh, Lx, Lx, kLat), RAD_W(m.dit.xe),
                    RAD_W(m.dit.xeb), RAD_NONE, brow_slice(m.b_xe, Lx, Lx, D));
        RAD_ISSUE_N(c, m.dit.op_asm, R, brows(m.b_y, L2), brows(m.b_xe, L2), brows(m.dit.idx, R),
                    brows(m.b_sx, R));
        step_stack(c, m, m.dit);
        RAD_ISSUE_N(c, m.dit.op_lin, L2, brows(m.b_dn, L2), RAD_W(m.dit.lin), RAD_W(m.dit.linb),
                    RAD_NONE, brows(m.b_vel, L2));
        RAD_ISSUE_N(c, m.op_vd, n, hi(m.b_vel, kLat), brows(m.b_m1b, n), brows(m.b_vel, n),
                    brows(m.b_vd, n));
        RAD_ISSUE_N(c, m.op_vg, n, brows(m.b_vd, n), brows(m.b_sb, n), brows(m.b_vel, n),
                    brows(m.b_vg, n));
        RadOperand dt = RAD_W(m.w_dt);
        dt.offset = k;
        dt.rows = 1;
        RAD_ISSUE_N(c, m.op_vdt, n, brows(m.b_vg, n), dt, brows(m.b_vdt, n));
        RAD_ISSUE_N(c, m.op_step, n, hi(m.b_xh, kLat), brows(m.b_vdt, n), hi(m.b_xh, kLat));
    }
    /* 5. the latent into the lane: its history and the vocoder's record */
    RAD_ISSUE_N(c, m.op_lstore, n, hi(m.b_xh, kLat), brows(m.b_nidx, n),
                brows(m.b_lat, Lx * kCap));
    RAD_ISSUE_N(c, m.op_hstore, n, hi(m.b_xh, kLat), lanes, brows(m.b_hist, Lx));
    /* 6. the aggregator, its row 0 the talker's input */
    stack_tables(c, m.agg);
    RAD_ISSUE_N(c, m.agg.op_xe, Lx, brow_slice(m.b_xh, Lx, Lx, kLat), RAD_W(m.agg.xe),
                RAD_W(m.agg.xeb), RAD_NONE, brows(m.b_xe, Lx));
    RAD_ISSUE_N(c, m.agg.op_asm, 2 * Lx, RAD_W(m.w_cls), brows(m.b_xe, Lx),
                brows(m.agg.idx, 2 * Lx), brows(m.b_sx, 2 * Lx));
    step_stack(c, m, m.agg);
    RAD_ISSUE_N(c, m.agg.op_lin, n, brows(m.b_dn, n), RAD_W(m.agg.lin), RAD_W(m.agg.linb),
                RAD_NONE, brows(m.b_x, n));
    /* 7. the talker over the frame */
    step_talker(c, batch, m);
}

static void step_vocode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t n = A->voc_latents - A->voc_left - A->voc_right;
    RAD_ISSUE_N(c, m.op_silence, n * kSamplesPerLatent, brows(m.b_audio, n * kSamplesPerLatent));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    if (!batch->gen || !batch->agen_b) {
        rad_step_fail(c, "ming3tts is an audio generator and runs generator passes only");
        return;
    }
    switch (batch->gen) {
    case RAD_GEN_PASS_PROMPT: step_prompt(c, batch, m); return;
    case RAD_GEN_PASS_FRAME:  step_frame(c, batch, m); return;
    case RAD_GEN_PASS_VOCODE: step_vocode(c, batch, m); return;
    default:
        rad_step_fail(c, "ming3tts: a generator pass of a kind this plugin does not know");
    }
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = kMaxPrompt;
    out->gen_audio = 1;
    /* The cap's 512 rows, and the row the frame after a stop runs before the piece ends. */
    out->gen_ctx = kCap + 2;
    return RAD_OK;
}

/* ================================================================== the request's texts */
/* OpenAI's voices, which a stock client always sends: Ming's own default voice. */
static const char* const kOpenAiVoices[] = { "alloy", "ash",   "ballad", "cedar", "coral",
                                             "default", "echo", "fable", "marin", "nova",
                                             "onyx",  "sage",  "shimmer", "verse" };
/* tts_tasks.py's _TARGET_LANGUAGE_NAMES: the ids and names the "Target language:" line takes. */
static const char* const kLanguages[][2] = {
    { "zh", "Chinese" },  { "zh-cn", "Chinese" },  { "chinese", "Chinese" }, { "en", "English" },
    { "english", "English" }, { "ja", "Japanese" }, { "japanese", "Japanese" },
    { "ko", "Korean" },   { "korean", "Korean" },   { "de", "German" },     { "german", "German" },
    { "fr", "French" },   { "french", "French" },   { "es", "Spanish" },    { "spanish", "Spanish" },
    { "yue", "Chinese" }, { "zh-yue", "Chinese" },  { "cantonese", "Chinese" },
};

static std::string strip(const std::string& t) {
    const size_t a = t.find_first_not_of(" \t\r\n"), z = t.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : t.substr(a, z - a + 1);
}

static std::string lower(std::string t) {
    for (char& c : t)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return t;
}

/* A built-in voice as upstream's IP task asks for it: build_structured_instruction's caption in
 * its default (zh) schema, json.dumps' separators, the name as given, then the caption's EOS. */
static std::string ip_caption(const std::string& name) {
    return "{\"audio_sequence\": [{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, "
           "\"风格\": null, \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, "
           "\"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, "
           "\"ENV\": null, \"SNR\": null}, \"IP\": \"" + name + "\"}]}<|im_end|>";
}

/* Upstream strips the text and the instructions (tts_tasks.py). A voice is OpenAI's (the default
 * voice: nothing in the prompt) or one of Ming's built-in voices by its `ip` name
 * (cookbooks/instruction_en.md), passed on as upstream passes any name; it is tokenised with
 * special tokens, so it may hold none of the characters that spell one or break the caption. A
 * language is one of upstream's ids or names. */
static int64_t text_prepare(int field, const char* in, char* out, int64_t cap) {
    if (!in) return RAD_E_INVAL;
    auto refuse = [&](const char* why) -> int64_t {
        if (cap > 0) {
            std::snprintf(out, (size_t)cap, "%s", why);
        }
        return RAD_E_INVAL;
    };
    std::string r = in;
    if (field == RAD_TEXT_INPUT || field == RAD_TEXT_INSTRUCTIONS) r = strip(r);
    if (field == RAD_TEXT_VOICE) {
        r = strip(r);
        bool openai = r.empty();
        for (const char* v : kOpenAiVoices) openai = openai || lower(r) == v;
        if (openai) {
            r.clear();
        } else {
            if (r.size() > 128 || r.find_first_of("<>{}[]\"\\\n\r\t") != std::string::npos)
                return refuse("a voice is one of Ming's built-in voices by its name "
                              "(US_Emma, UK_George, 灵小柔, ...) or one of OpenAI's");
            r = ip_caption(r);
        }
    }
    if (field == RAD_TEXT_LANGUAGE) {
        const std::string k = lower(strip(r));
        r.clear();
        for (const auto& l : kLanguages)
            if (k == l[0]) r = std::string("Target language: ") + l[1] + ".\n";
        if (r.empty())
            return refuse("the language is one of zh, en, ja, ko, de, fr, es or yue (or its name: "
                          "chinese, english, japanese, korean, german, french, spanish, "
                          "cantonese)");
    }
    if ((int64_t)r.size() < cap) {
        std::memcpy(out, r.data(), r.size());
        out[r.size()] = 0;
    }
    return (int64_t)r.size();
}

}  /* namespace ming3tts */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(ming3tts)
extern "C" int64_t rad_arch_text_prepare(int field, const char* in, char* out, int64_t cap) {
    return ming3tts::text_prepare(field, in, out, cap);
}
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(ming3tts, "ming3tts", "", "0.1.0",
                "Ming-3.0-tts-0.5B: a Qwen2.5 talker, a flow-matching DiT head and an aggregator over "
                "AudioVAE latents; 44.1 kHz mono speech")
#endif
