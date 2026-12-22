/* qwen3_gen.h -- Qwen3 dense generative decoder (Qwen3ForCausalLM), served by the qwen3 plugin
 * when retrieval.type is absent (keeping retrieval/rerank in qwen3_embed.cpp intact). */
#ifndef RAD_QWEN3_GEN_H
#define RAD_QWEN3_GEN_H

#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>

#include <cstring>
#include <vector>

namespace qwen3_gen {

using namespace rad::arch;

struct Layer { AttnQ attn{}; MlpQ mlp{}; };
struct Model {
    Names nm{""}; Geom g{}; rad_kvgroup kv = 0;
    rad_buf x = 0, qkv = 0, k = 0, q = 0, gate_up = 0, hout = 0, logits = 0;
    ActQ h{}, attn{}, ffn{};
    rad_weight w_tok = 0, w_out = 0, w_lm = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_final = 0, op_gather = 0, op_logits = 0;
    SoloSpecCarry solospec_carry{};
    std::vector<Layer> layers;
};
static Model g_models[RAD_MAX_SLOTS];

inline int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= RAD_MAX_SLOTS || ctx->max_seqs <= 0 || ctx->max_ctx <= 0)
        return RAD_E_INVAL;
    if (ctx->is_draft) return RAD_E_UNSUPPORTED;
    const char* mt = rad_meta_gets(meta, "model_type", "qwen3");
    if ((mt && *mt && std::strcmp(mt, "qwen3") != 0) ||
        std::strcmp(rad_meta_gets(meta, "hidden_act", "silu"), "silu") != 0 ||
        rad_meta_geti(meta, "attention_bias", 0) != 0 || rad_meta_geti(meta, "use_sliding_window", 0) != 0)
        return RAD_E_UNSUPPORTED;

    Model& m = g_models[rad_build_slot(ctx)];
    m = Model{}; m.nm = Names(ctx->scope);
    Names& nm = m.nm; Geom& g = m.g;
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    RAD_ARCH_TRY(solospec_reject_skip_layers(ctx, "qwen3"));
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));
    g.wadd = g.wadd_qk = 0.0f;
    g.native_fp = meta->quant && (!std::strcmp(meta->quant, "fp8_e4m3") || !std::strcmp(meta->quant, "fp8"));
    if (g.n_head_kv <= 0 || g.n_head % g.n_head_kv || (g.head_dim & 1)) return RAD_E_INVAL;

    m.layers.resize((size_t)g.n_layer);
    bool trunk_i8 = false, trunk_i8h = false; int64_t trunk_g8 = RAD_SCALE_GROUP;
    if (!m.layers.empty()) {
        LinearQ& probe_o = m.layers[0].attn.o;
        RAD_ARCH_TRY(probe_o.probe(b, nm, g, nm.f("blk.0.attn_output"), { nm.ckpt("model.layers.0.self_attn.o_proj.weight") }));
        RadEncoding enc{};
        const bool known = weight_enc(b, nm.f("blk.0.attn_output.weight"), &enc);
        g.w_bf16 = (!known || (rad_enc_is(&enc, "plain") && enc.n_planes == 1 && enc.plane[0].dtype == RAD_BF16)) && !g.native_fp;
        if (!g.w_bf16) {
            trunk_i8 = probe_o.probed_i8;
            trunk_g8 = probe_o.probed_g8;
            trunk_i8h = trunk_i8 && known && (linear_is_w8h(enc) || linear_is_wnh(enc));
        }
    }

    const int64_t T = g.max_tok, E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), F = g.n_ff;
    RadKVGroupDecl kvd{}; kvd.kind = RAD_KV_FULL; kvd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kvd.n_head_kv = g.n_head_kv; kvd.head_dim = g.head_dim;
    if (!(m.kv = rad_decl_kv_group(b, nm.f("kv_full"), &kvd))) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(kvd.dtype);

    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, E}); m.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, E});
    m.qkv = decl_b(b, nm.f("attn_qkv"), RAD_BF16, {T, Q + 2 * K});
    m.k = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, K}); m.q = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, Q});
    m.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, Q});
    m.gate_up = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * F}); m.ffn.x = decl_b(b, nm.f("ffn"), RAD_BF16, {T, F});
    m.hout = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, E});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    if (!m.x || !m.h.x || !m.qkv || !m.k || !m.q || !m.attn.x || !m.gate_up || !m.ffn.x || !m.hout || !m.logits)
        return RAD_E_INVAL;
    if (trunk_i8 && !trunk_i8h) {
        m.attn.q8_fed = true;
        RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", E, T, true, true, trunk_g8));
        RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", Q, T, true, false, trunk_g8));
        RAD_ARCH_TRY(m.ffn.declare_qs(b, nm, g, "ffn", F, T, true, true, trunk_g8));
    } else {
        RAD_ARCH_TRY(m.h.declare_pair(b, nm, g, "h", E, T, trunk_i8h, trunk_g8, "rmsnorm_had_quant_i8g"));
        RAD_ARCH_TRY(m.attn.declare_pair(b, nm, g, "attn_out", Q, T, trunk_i8h, trunk_g8, "had_quant_act_i8g"));
        RAD_ARCH_TRY(m.ffn.declare_pair(b, nm, g, "ffn", F, T, trunk_i8h, trunk_g8, "gated_had_quant_i8g"));
    }
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    const bool tied = rad_meta_geti(meta, "tie_word_embeddings", 0) != 0;
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"), nm.ckpt("model.embed_tokens.weight")));
    RadEncoding te{};
    const bool tok_q = weight_enc(b, nm.f("token_embd.weight"), &te) && !rad_enc_is(&te, "plain");
    m.w_tok = tok_q ? decl_view(b, nm.f("token_embd.weight"), nullptr, nullptr, te.plane[0].dtype,
                                {g.n_vocab, E}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model())
                    : decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, E},
                             RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    RadEncoding lme{};
    const bool lm_known = weight_enc(b, nm.f("output.weight"), &lme);
    const char* lm_ggml = lm_known ? ggml_type_of(lme) : nullptr;
    const bool share_lm = tied && !tok_q && (!lm_known || (rad_enc_is(&lme, "plain") && lme.n_planes == 1 && lme.plane[0].dtype == RAD_BF16));
    m.w_lm = share_lm ? m.w_tok
                      : decl_w(b, nm.f("output.weight"),
                               lm_ggml ? ggml_codes_dtype(lme) : weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                               {g.n_vocab, E}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.w_tok || !m.w_out || !m.w_lm) return RAD_E_INVAL;
    if (g.world > 1) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_tok, g.vocab_off, g.vocab_off + g.n_vocab));
        if (m.w_lm != m.w_tok)
            RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_lm, g.vocab_off, g.vocab_off + g.n_vocab));
    }

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                              RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)), {}, {m.x});
    RAD_ARCH_TRY(m.solospec_carry.declare(b, g, m.op_embed, m.w_tok, m.h.x, m.x));
    if (g.world > 1) m.op_embed_ar = decl_all_reduce_exact(b, g, m.x);

    AttnQ::Wire aw{ m.x, m.h, m.qkv, m.k, 0, m.q, m.attn };
    MlpQ::Wire  mw{ m.x, m.h, m.gate_up, m.ffn };
    for (int l = 0; l < (int)g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv));
        AttnQ::Src as{};
        as.norm = nm.ckpt("model.layers.%d.input_layernorm.weight", l);
        as.q = nm.ckpt("model.layers.%d.self_attn.q_proj.weight", l); as.k = nm.ckpt("model.layers.%d.self_attn.k_proj.weight", l);
        as.v = nm.ckpt("model.layers.%d.self_attn.v_proj.weight", l); as.o = nm.ckpt("model.layers.%d.self_attn.o_proj.weight", l);
        as.q_norm = nm.ckpt("model.layers.%d.self_attn.q_norm.weight", l); as.k_norm = nm.ckpt("model.layers.%d.self_attn.k_norm.weight", l);
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, l, m.kv, g.head_dim, aw, as));
        MlpQ::Src ms{};
        ms.norm = nm.ckpt("model.layers.%d.post_attention_layernorm.weight", l);
        ms.gate = nm.ckpt("model.layers.%d.mlp.gate_proj.weight", l);
        ms.up = nm.ckpt("model.layers.%d.mlp.up_proj.weight", l); ms.down = nm.ckpt("model.layers.%d.mlp.down_proj.weight", l);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, l, mw, ms));
    }

    m.op_final  = rw(b, RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(m.w_out)), {m.x}, {m.h.x});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.h.x}, {m.hout});
    m.op_logits = lm_ggml
        ? rw(b, RAD_OP(b, "logits_gemm_ggml", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                                         RAD_INT("n_embd", E), RAD_STR("type", lm_ggml), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(m.w_lm)), {m.hout}, {m.logits})
        : rw(b, RAD_OP(b, "logits_gemm", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                                    RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(m.w_lm)), {m.hout}, {m.logits});
    if (!m.op_embed || !m.op_final || !m.op_gather || !m.op_logits) return RAD_E_INVAL;
    if (g.solospec_block > 0) RAD_ARCH_TRY(rad_declare_solospec(b, m.hout, m.w_tok));
    rad_note(b, "Qwen3 dense (qwen3): TP%d, %lld layers, %lld/%lld heads x %lld, ffn %lld, %s head",
             g.world, (long long)g.n_layer, (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim, (long long)g.n_ff, tied ? "tied" : "untied");
    return RAD_OK;
}

inline void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_models[rad_slot(c)];
    if (batch->draft_pass != 0 && batch->draft_pass != RAD_DRAFT_PASS_SOLOSPEC) { rad_step_fail(c, "qwen3: unsupported draft_pass"); return; }
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    if (!m.solospec_carry.step(c, batch, m.x, m.op_embed_ar)) {
        RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.x, T));
        if (m.op_embed_ar) RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.x, T), RAD_NONE);
    }
    for (const Layer& l : m.layers) { l.attn.step(c, batch); l.mlp.step(c, batch); }
    RAD_ISSUE_N(c, m.op_final, T, brows(m.x, T), RAD_W(m.w_out), brows(m.h.x, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.h.x, T), praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.hout, batch->n_out), RAD_W(m.w_lm), brows(m.logits, batch->n_out));
    }
}

}  /* namespace qwen3_gen */
#endif /* RAD_QWEN3_GEN_H */
