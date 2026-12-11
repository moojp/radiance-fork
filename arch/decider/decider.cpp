/* decider.cpp -- roudone/Decider-4B (the JEV pointer-readout decision models) on /v1/systemone:
 * the Qwen3.5 trunk, bf16 or rotated int8 w8a8, with DeciderHead on the card.
 *
 * The model reads one causal sequence a question (abi/rad_decider.h, core/server/adapters/decider.cpp)
 * and its answer is a softmax over a pointer score an option: the dot product of the projected
 * final-norm row at each option's closing token with the projected row at the question's decide
 * token. Upstream runs the backbone in vLLM as a pooling model and the head on the CPU
 * (vllm-fast-text/server.py, jev_runtime/model.py PointerHead).
 *
 * DeciderHead
 *
 *   per token, every step   the final norm's row h (the trunk's `a_h.x`, the lm_head's input) is
 *                           stored in a paged KV group of its own, as clef's head does it
 *                           (rad_block_clef.h), so a chunked prefill and a prefix-cache hit keep
 *                           the rows the trunk did not recompute this step
 *   per request, once       the sequence's rows are gathered back out of the group's blocks, the
 *                           K + 1 rows the words name are picked, and Wq (decide row) and Wk
 *                           (option rows) are applied by logits_gemm in f32 into the request's
 *                           logits row; the trunk's lm_head is skipped for that row
 *                           (op_logits_fill). The server adds the biases and does the dot products
 *                           and the softmax in double.
 *
 * The head's weights are the release's pointer_head.safetensors (q/k Linear(2560 -> 256), f32),
 * renamed decider_head.{q,k}.weight and cast to bf16 at convert (--add); its biases travel in the
 * container header (decision.decider.q_bias / k_bias) because the server applies them.
 */
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen35_bf16/qwen35_bf16.cpp"
#undef QWEN35_MOE
#undef QWEN35_W8A8
#define QWEN35_W8A8    1
#define QWEN35_NS      qwen35_decider_w8a8
#define QWEN35_ARCH_ID "decider"
#include "../qwen35_fp8/qwen35_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include <rad_decider.h>

#include <cstdio>
#include <cstring>

namespace decider {

using namespace rad::arch;

struct DeciderHead {
    int64_t E = 0, D = RAD_DECIDER_DIM, KM = RAD_DECIDER_MAX_OPTIONS;
    int64_t bs = 0, nblk = 0, NM = 0, n_vocab = 0;
    int     layer = 0;
    rad_kvgroup kv = 0;
    rad_weight  wq = 0, wk = 0;
    rad_buf     b_all = 0, b_sel = 0, b_qk = 0;
    rad_op      op_store = 0, op_gather = 0, op_sel = 0, op_q = 0, op_k = 0, op_cast = 0;

    static bool present(const RadModelMeta* meta) {
        const char* t = rad_meta_gets(meta, "decision.type", "");
        return t && !std::strcmp(t, "decider");
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, rad_buf b_h, rad_buf b_logits,
                rad_kvgroup kv_trunk, int bind_layer) {
        E = g.n_embd;
        if (g.world != 1) {
            std::fprintf(stderr, "radiance: decider runs on one card (--tp 1): its head reads whole "
                                 "rows of the final norm\n");
            return RAD_E_UNSUPPORTED;
        }
        if (g.act_dtype != RAD_BF16 || E % 2) {
            std::fprintf(stderr, "radiance: decider's head caches the final norm's rows as bf16 "
                                 "pairs; this trunk's are not\n");
            return RAD_E_UNSUPPORTED;
        }
        n_vocab = g.n_vocab;
        if (n_vocab < (int64_t)RAD_DECIDER_MAX_COLS) {
            std::fprintf(stderr, "radiance: decider writes %d values into a logits row of %lld\n",
                         (int)RAD_DECIDER_MAX_COLS, (long long)n_vocab);
            return RAD_E_UNSUPPORTED;
        }
        bs = rad_kv_block_size(b, kv_trunk);
        if (bs <= 0) return RAD_E_STATE;
        const int64_t rows = g.max_ctx < (int64_t)RAD_DECIDER_MAX_PROMPT
                                 ? g.max_ctx : (int64_t)RAD_DECIDER_MAX_PROMPT;
        nblk  = (rows + bs - 1) / bs;
        NM    = nblk * bs;
        layer = bind_layer;

        /* The cache: one FULL group whose slot K and V are h's two halves, so a block holds bs
         * rows of E in position order (as clef's). Bound past the trunk's layers. */
        RadKVGroupDecl kd{};
        kd.kind      = RAD_KV_FULL;
        kd.dtype     = RAD_BF16;
        kd.n_head_kv = 1;
        kd.head_dim  = E / 2;
        kv = rad_decl_kv_group(b, nm.f("decider.kv"), &kd);
        if (!kv) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, layer, kv));
        RAD_ARCH_TRY(rad_declare_plugin_words(b, RAD_DECIDER_MAX_WORDS));

        if (map_copy(b, nm.f("decider.q.weight"), nm.ckpt("decider_head.q.weight")) < 0 ||
            map_copy(b, nm.f("decider.k.weight"), nm.ckpt("decider_head.k.weight")) < 0)
            return RAD_E_INVAL;
        wq = decl_w(b, nm.f("decider.q.weight"), RAD_BF16, { D, E }, RAD_ACCESS_PER_REQUEST,
                    RAD_SHARD_NONE, grp_model());
        wk = decl_w(b, nm.f("decider.k.weight"), RAD_BF16, { D, E }, RAD_ACCESS_PER_REQUEST,
                    RAD_SHARD_NONE, grp_model());
        if (!wq || !wk) return RAD_E_INVAL;

        b_all = decl_b(b, nm.f("decider.all"), RAD_BF16, { NM, E });
        b_sel = decl_b(b, nm.f("decider.sel"), RAD_BF16, { KM + 1, E });
        b_qk  = decl_b(b, nm.f("decider.qk"),  RAD_F32,  { KM + 1, D });
        if (!b_all || !b_sel || !b_qk) return RAD_E_INVAL;

        /* Every step: h's rows into the cache. kv_store carries the block size, so it is the
         * group's consumer (core/build/rad_builder.cpp, find_kv_consumer). */
        op_store = rw(b, RAD_OP(b, "kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", E / 2),
                                           RAD_INT("n_head_kv", 1), RAD_INT("block_size", bs),
                                           RAD_STR("kv_dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { b_h }, {});
        if (rad_kv_block_size(b, kv) != bs) {
            std::fprintf(stderr, "radiance: decider's cache took block size %lld, the trunk's is "
                                 "%lld\n", (long long)rad_kv_block_size(b, kv), (long long)bs);
            return RAD_E_STATE;
        }
        auto gather = [&](int64_t m, int64_t n) {
            return RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, m), RAD_INT("n", n), RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        };
        auto proj = [&](int64_t m, rad_weight w) {
            return RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, m), RAD_INT("n_vocab", D),
                                     RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w));
        };
        /* Per request. A sequence's blocks are rows of bs * E: the gather reads the pool as
         * [n_blocks, bs * E] and writes `all`, which the pick reads as rows of E. */
        op_gather = rw(b, gather(nblk, bs * E), {}, { b_all });
        op_sel    = rw(b, gather(KM + 1, E), { b_all }, { b_sel });
        op_q      = rw(b, proj(1, wq), { b_sel }, { b_qk });
        op_k      = rw(b, proj(KM, wk), { b_sel }, { b_qk });
        op_cast   = cast_op(b, 1, D * (KM + 1), "f32", "f32", b_qk, b_logits);
        if (!op_store || !op_gather || !op_sel || !op_q || !op_k || !op_cast) return RAD_E_INVAL;
        rad_note(b, "decider: pointer head (%lld wide) over the final norm's rows, up to %lld "
                    "options a question, f32 into the logits row", (long long)D, (long long)KM);
        return RAD_OK;
    }

    const RadKVGroupBatch* group_of(const RadBatch* batch) const {
        for (int i = 0; i < batch->n_kv_groups; ++i)
            if (batch->kv[i].group == kv) return &batch->kv[i];
        return nullptr;
    }

    void step_tokens(RadCtx* c, const RadBatch* batch, rad_buf b_h) const {
        if (batch->n_tok <= 0) return;
        const RadKVGroupBatch* kb = group_of(batch);
        if (!kb) { rad_step_fail(c, "decider: the head's cache group is not in the step batch"); return; }
        const int64_t T = batch->n_tok;
        RAD_ISSUE_N(c, op_store, T, bcol(b_h, 0, E / 2, T), bcol(b_h, E / 2, E / 2, T),
                    praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
    }

    void step_heads(RadCtx* c, const RadBatch* batch, rad_buf b_logits) const {
        if (!batch->plugin_cu_h || !batch->plugin_words_h) return;
        const RadKVGroupBatch* kb = group_of(batch);
        if (!kb) { rad_step_fail(c, "decider: the head's cache group is not in the step batch"); return; }
        for (int64_t s = 0; s < batch->n_seq; ++s) {
            const int32_t w0 = batch->plugin_cu_h[s], w1 = batch->plugin_cu_h[s + 1];
            if (w1 <= w0) continue;
            const int32_t* hw = batch->plugin_words_h + w0;
            const int32_t* dw = batch->plugin_words + w0;
            if (w1 - w0 < RAD_DECIDER_W_POS + 2) {
                rad_step_fail(c, "decider: a request's words have no header");
                return;
            }
            const int64_t N = hw[RAD_DECIDER_W_N], K = hw[RAD_DECIDER_W_K];
            const int32_t row = hw[RAD_DECIDER_W_ROW];
            const int64_t nb = (N + bs - 1) / bs;
            if (w1 - w0 < RAD_DECIDER_W_POS + 1 + K || N < 2 || N > NM || K < 1 || K > KM ||
                row < 0 || row >= batch->n_out || nb > kb->max_blocks) {
                rad_step_fail(c, "decider: a request's words are out of the head's bounds");
                return;
            }
            for (int64_t i = 0; i <= K; ++i) {
                const int32_t p = hw[RAD_DECIDER_W_POS + i];
                if (p < 0 || p >= N) {
                    rad_step_fail(c, "decider: a request's positions are outside its sequence");
                    return;
                }
            }
            const int32_t* bt = kb->block_table + s * kb->block_table_pitch;
            RAD_ISSUE_N(c, op_gather, nb, kv_cache(kv, layer), praw(bt, RAD_I32, nb),
                        brows(b_all, nb * bs));
            RAD_ISSUE_N(c, op_sel, K + 1, brows(b_all, N),
                        praw(dw + RAD_DECIDER_W_POS, RAD_I32, K + 1), brows(b_sel, K + 1));
            RAD_ISSUE_N(c, op_q, 1, brows(b_sel, 1), RAD_W(wq), brows(b_qk, 1));
            RAD_ISSUE_N(c, op_k, K, brow_slice(b_sel, 1, K, E), RAD_W(wk),
                        brow_slice(b_qk, 1, K, D));
            RAD_ISSUE_N(c, op_cast, 1, brows(b_qk, KM + 1),
                        bcol_at(b_logits, row, n_vocab, 0, D * (KM + 1), 1));
        }
    }
};

/* The zero logits rows the trunk leaves when it skips its lm_head for rows the head answers. */
static rad_op logits_fill(RadBuilder* b, const Geom& g, rad_buf b_logits) {
    return rw(b, RAD_OP(b, "fill",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_vocab),
                                   RAD_STR("dtype", "f32"), RAD_F64("value", 0.0)),
                        RAD_NOWEIGHTS),
              {}, { b_logits });
}

enum Variant { VAR_BF16 = 0, VAR_W8A8 = 1 };

static DeciderHead g_head[MAX_SLOTS];
static int         g_variant[MAX_SLOTS];

static int pick(const RadModelMeta* meta) {
    if (meta && meta->quant && std::strcmp(meta->quant, "w8a8_fwht128") == 0) return VAR_W8A8;
    return VAR_BF16;
}

template <class M>
static int declare_head(RadBuilder* b, M& m, DeciderHead& h) {
    m.op_logits_fill = logits_fill(b, m.g, m.b_logits);
    if (!m.op_logits_fill) return RAD_E_INVAL;
    return h.declare(b, m.nm, m.g, m.a_h.x, m.b_logits, m.kv_full, (int)m.g.n_layer + 256);
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (!DeciderHead::present(meta)) {
        std::fprintf(stderr, "radiance: decider serves a container converted with --arch decider "
                             "--set decision.type=decider and the head added (--add); this one "
                             "declares no decision model\n");
        return RAD_E_INVAL;
    }
    const int v = pick(meta);
    g_variant[slot] = v;
    DeciderHead& h = g_head[slot];
    h = DeciderHead{};
    if (v == VAR_W8A8) {
        RAD_ARCH_TRY(qwen35_decider_w8a8::declare(b, meta, ctx));
        return declare_head(b, qwen35_decider_w8a8::g_model[slot], h);
    }
    RAD_ARCH_TRY(qwen35_bf16::declare(b, meta, ctx));
    return declare_head(b, qwen35_bf16::g_model[slot], h);
}

template <class M>
static void step_head(RadCtx* c, const RadBatch* batch, M& m, const DeciderHead& h) {
    if (batch->enc || batch->draft_pass != 0) return;
    h.step_tokens(c, batch, m.a_h.x);
    if (batch->n_out > 0) h.step_heads(c, batch, m.b_logits);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    const DeciderHead& h = g_head[slot];
    if (g_variant[slot] == VAR_W8A8) {
        qwen35_decider_w8a8::step(c, batch);
        step_head(c, batch, qwen35_decider_w8a8::g_model[slot], h);
        return;
    }
    qwen35_bf16::step(c, batch);
    step_head(c, batch, qwen35_bf16::g_model[slot], h);
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (pick(meta) == VAR_W8A8) RAD_ARCH_TRY(qwen35_decider_w8a8::probe(meta, out));
    else if (!meta || !out) return RAD_E_INVAL;
    /* A decision is one step a question: no drafter, no control vectors. */
    out->draft_depth = 0;
    out->draft_depth_fixed = 0;
    out->tree_pays = 0;
    out->control_vector_ok = 0;
    return RAD_OK;
}

}  /* namespace decider */

RAD_ARCH_PROBE(decider)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(decider, "0.1.0",
                       "roudone Decider-4B (JEV pointer readout): Qwen3.5 trunk (bf16 or w8a8 "
                       "fwht128) with the pointer head on the card for /v1/systemone",
                       { "decider", "",             0,                         0 },
                       { "decider", "w8a8_fwht128", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
