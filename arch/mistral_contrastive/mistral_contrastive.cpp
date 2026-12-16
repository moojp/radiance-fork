/* mistral_contrastive -- Mistral Multimodal Embed ("Clipstral"), a dual encoder at TP1.
 *
 * The reference is mistralai/Mistral-Multimodal-Embed-1B's self-contained modeling code
 * (model_type mistral_contrastive, Apache 2.0). Two served towers over one shared 1024-wide
 * space; the checkpoint's temporal (video) tower is not served yet and says so at load.
 *
 *   text:    14 causal Mistral-style layers, hidden 1792, ffn 4864, 14 heads x head_dim 128
 *            (multi-head, no GQA, no Q/K norms), interleaved-pair RoPE (mode "gptj") at theta
 *            1e6, SwiGLU FFN, RMSNorm normalised in f32. The tokenizer's TemplateProcessing
 *            appends the eos token and the engine pools over it, so EOS pooling is each
 *            cu_seqlens segment's LAST row (seg_tail), then a 1792 -> 1024 projection.
 *   vision:  a Pixtral-style ViT: a 14x14 stride-14 conv stem read as a gemm, RMSNorm, 24
 *            bidirectional layers, hidden 1024, 8 heads x head_dim 128, 2D RoPE at theta 1e4,
 *            then pre_mm_projector_norm, the 2x2 channel-major patch merger (pixtral_merge's
 *            column order matches the reference's F.unfold), contrastive_pre_norm, amax over
 *            each merged image's rows (seg_max at cu_div 4 over the patch-level cu), and a
 *            1024 -> 1024 projection.
 *
 * Both towers pool unnormalised rows; the server L2-normalises in f32 after any dimensional
 * truncation, exactly as the reference does. Everything the checkpoint carries is bf16 as it
 * ships.
 */
#include <arch/rad_arch.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace mistral_contrastive {
using namespace rad::arch;

/* ============================== the vision tower ============================== */
/* The shape follows the in-tree Pixtral tower (arch/nemotron35_embed/pixtral.h) with this
 * checkpoint's flat config keys and its own tail. */

struct Vision {
    struct Norm {
        rad_weight w = 0;
        rad_op rms = 0, gain = 0;
    };
    struct Layer {
        Norm n1, n2;
        rad_weight qkv = 0, out = 0, gu = 0, down = 0;
        rad_op project = 0, rope = 0, attn = 0, output = 0, add1 = 0;
        rad_op gate = 0, act = 0, gate_mul = 0, ffn = 0, add2 = 0;
    };
    bool on = false;
    int64_t P = 0, width = 0, heads = 0, hd = 0, ff = 0, depth = 0, patch_dim = 0;
    int64_t merge = 0, out_dim = 0, max_grid = 0, stream_width = 0;
    rad_buf x = 0, h = 0, qkv = 0, att = 0, o = 0, gu = 0, ffn = 0, packed = 0, merged = 0,
            out = 0;
    rad_weight patch = 0, merger = 0;
    rad_op stem = 0, pack = 0, merge_op = 0, norm2 = 0, norm2_gain = 0, fill = 0, pad = 0;
    rad_weight post2 = 0;
    Norm pre, post;
    std::vector<Layer> layers;

    int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, Names& nm,
                int64_t first_group, int64_t stream_width) {
        on = false;
        if (ctx->max_enc_patches <= 0) return RAD_OK;
        auto vi = [&](const char* k) {
            return rad_meta_geti(meta, (std::string("vision_") + k).c_str(), 0);
        };
        width = vi("dim");
        heads = vi("num_attention_heads");
        hd = vi("head_dim");
        ff = vi("intermediate_size");
        depth = vi("num_hidden_layers");
        const int64_t ps = rad_meta_geti(meta, "patch_size", 0),
                      channels = rad_meta_geti(meta, "num_channels", 0);
        merge = rad_meta_geti(meta, "spatial_merge_size", 0);
        out_dim = rad_meta_geti(meta, "projection_dim", 0);
        const double theta = rad_meta_getf(meta, "vision_rope_theta", 0);
        const double eps = rad_meta_getf(meta, "vision_norm_eps", 0);
        if (width <= 0 || heads <= 0 || width % heads || hd <= 0 || (width / heads) != hd ||
            ff <= 0 || depth <= 0 || ps <= 0 || channels != 3 || merge != 2 || out_dim <= 0 ||
            !(theta > 0) || !std::isfinite(theta) || !(eps > 0) || !std::isfinite(eps))
            return RAD_E_INVAL;
        patch_dim = channels * ps * ps;
        const int64_t mm = merge * merge, max_seg = ctx->max_enc_patches;
        P = max_seg;
        max_grid = max_seg;
        const int64_t R = max_seg / mm;

        x = decl_b(b, nm.f("v.x"), RAD_BF16, {P, width});
        h = decl_b(b, nm.f("v.h"), RAD_BF16, {P, width});
        qkv = decl_b(b, nm.f("v.qkv"), RAD_BF16, {P, 3 * width});
        att = decl_b(b, nm.f("v.att"), RAD_BF16, {P, width});
        o = decl_b(b, nm.f("v.o"), RAD_BF16, {P, width});
        gu = decl_b(b, nm.f("v.gu"), RAD_BF16, {P, 2 * ff});
        ffn = decl_b(b, nm.f("v.ff"), RAD_BF16, {P, ff});
        packed = decl_b(b, nm.f("v.packed"), RAD_BF16, {R, mm * width});
        merged = decl_b(b, nm.f("v.merged"), RAD_BF16, {R, width});
        /* The tower's rows land in the text stream, whose width the core's scatter assumes, so
         * the pass copies its rows into out (stream width), the first `width` columns and zeros
         * beyond (a per-pass fill). The rows leave post-norm and PRE-projection; the text graph
         * amaxes over each image's rows before its own projection, the reference's order (the
         * two do not commute). */
        out = decl_b(b, nm.f("v.out"), RAD_BF16, {R, stream_width}, RAD_BUF_PERSIST);

        auto weight = [&](const char* dest, const char* src, std::initializer_list<int64_t> shape,
                          RadWeightGroup group) {
            if (map_copy(b, dest, src) < 0) return rad_weight(0);
            return decl_w(b, dest, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
        };
        auto gemm = [&](int64_t rows, int64_t N, int64_t K, rad_weight w) {
            return RAD_OP(b, "gemm_nt",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w));
        };
        auto norm = [&](Norm& n, const char* dest, const char* src, RadWeightGroup group, double e,
                        rad_buf from, rad_buf to) {
            n.w = weight(dest, src, {width}, group);
            /* The reference narrows the weightless norm before multiplying by the BF16 gain. */
            n.rms = rw(b,
                       RAD_OP(b, "rmsnorm_p",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                         RAD_F64("eps", e), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       {from}, {to});
            n.gain = rw(b,
                        RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(n.w)),
                        {to}, {to});
        };
        auto add = [&] {
            return RAD_OP(
                b, "add",
                RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width), RAD_STR("dtype", "bf16")),
                RAD_NOWEIGHTS);
        };
        patch = weight(nm.f("v.patch.weight"), nm.ckpt("vision_model.patch_conv.weight"),
                       {width, patch_dim}, grp_model());
        if (!patch) return RAD_E_NOTFOUND;
        stem = rw(b, gemm(P, width, patch_dim, patch), {}, {x});
        norm(pre, nm.f("v.pre.weight"), nm.ckpt("vision_model.ln_pre.weight"), grp_model(), eps,
             x, x);
        layers.resize((size_t)depth);
        for (int64_t i = 0; i < depth; ++i) {
            auto& l = layers[(size_t)i];
            const long long li = i;
            const auto group = grp_layer(first_group + (int)i);
            norm(l.n1, nm.f("v.blk.%lld.n1.weight", li),
                 nm.ckpt("vision_model.layers.%lld.input_layernorm.weight", li), group, eps, x, h);
            RAD_ARCH_TRY(map_concat(
                b, nm.f("v.blk.%lld.qkv.weight", li),
                {nm.ckpt("vision_model.layers.%lld.self_attn.q_proj.weight", li),
                 nm.ckpt("vision_model.layers.%lld.self_attn.k_proj.weight", li),
                 nm.ckpt("vision_model.layers.%lld.self_attn.v_proj.weight", li)}));
            l.qkv = decl_w(b, nm.f("v.blk.%lld.qkv.weight", li), RAD_BF16, {3 * width, width},
                           RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
            l.out =
                weight(nm.f("v.blk.%lld.out.weight", li),
                       nm.ckpt("vision_model.layers.%lld.self_attn.o_proj.weight", li),
                       {width, width}, group);
            RAD_ARCH_TRY(map_concat(
                b, nm.f("v.blk.%lld.gate_up.weight", li),
                {nm.ckpt("vision_model.layers.%lld.mlp.gate_proj.weight", li),
                 nm.ckpt("vision_model.layers.%lld.mlp.up_proj.weight", li)}));
            l.gu = decl_w(b, nm.f("v.blk.%lld.gate_up.weight", li), RAD_BF16, {2 * ff, width},
                          RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
            l.down = weight(nm.f("v.blk.%lld.down.weight", li),
                            nm.ckpt("vision_model.layers.%lld.mlp.down_proj.weight", li),
                            {width, ff}, group);
            l.project = rw(b, gemm(P, 3 * width, width, l.qkv), {h}, {qkv});
            l.rope = rw(b,
                        RAD_OP(b, "clipstral_rope",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", hd),
                                          RAD_INT("n_head", heads), RAD_F64("theta", theta),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                        {qkv}, {qkv});
            l.attn = rw(b,
                        RAD_OP(b, "embed_attn",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", hd),
                                          RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                          RAD_INT("max_seqlen", max_seg), RAD_STR("dtype", "bf16"),
                                          RAD_F64("scale", 1 / std::sqrt((double)hd))),
                               RAD_NOWEIGHTS),
                        {qkv}, {att});
            l.output = rw(b, gemm(P, width, width, l.out), {att}, {o});
            l.add1 = rw(b, add(), {x, o}, {x});
            /* Declared in issue order: the op list is the liveness plan's timeline. */
            norm(l.n2, nm.f("v.blk.%lld.n2.weight", li),
                 nm.ckpt("vision_model.layers.%lld.post_attention_layernorm.weight", li), group,
                 eps, x, h);
            l.gate = rw(b, gemm(P, 2 * ff, width, l.gu), {h}, {gu});
            l.act = rw(b,
                       RAD_OP(b, "silu",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", ff),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       {gu}, {gu});
            l.gate_mul = rw(b,
                            RAD_OP(b, "mul",
                                   RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", ff),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                            {gu}, {ffn});
            l.ffn = rw(b, gemm(P, width, ff, l.down), {ffn}, {o});
            l.add2 = rw(b, add(), {x, o}, {x});
        }
        norm(post, nm.f("v.post.weight"), nm.ckpt("vision_model.pre_mm_projector_norm.weight"),
             grp_model(), eps, x, h);
        merger = weight(nm.f("v.merger.weight"),
                        nm.ckpt("vision_model.patch_merger.merging_layer.weight"),
                        {width, mm * width}, grp_model());
        pack = rw(b,
                  RAD_OP(b, "pixtral_merge",
                         RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                    RAD_INT("merge", merge), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  {h}, {packed});
        merge_op = rw(b, gemm(R, width, mm * width, merger), {packed}, {merged});
        norm2 = rw(b,
                   RAD_OP(b, "rmsnorm_p",
                          RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", width),
                                     RAD_F64("eps", eps), RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                   {merged}, {merged});
        post2 = weight(nm.f("v.post2.weight"), nm.ckpt("vision_model.contrastive_pre_norm.weight"),
                       {width}, grp_model());
        norm2_gain = rw(b,
                        RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", width),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(post2)),
                        {merged}, {merged});
        fill = rw(b,
                  RAD_OP(b, "fill",
                         RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", stream_width),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  {}, {out});
        /* bf16 to bf16: a copy into the stream-width row's first `width` columns. */
        pad = rw(b,
                 RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", width),
                                   RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                        RAD_NOWEIGHTS),
                 {merged}, {out});

        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        auto bf16_only = [&](const char* name) -> int {
            RadEncoding enc{};
            const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
            if (rc == RAD_E_NOTFOUND) return RAD_OK;
            if (rc < 0) return rc;
            return rad_enc_equal(&enc, &plain) ? RAD_OK : RAD_E_UNSUPPORTED;
        };
        for (const char* name : {"patch", "pre", "post", "post2", "merger"})
            RAD_ARCH_TRY(bf16_only(nm.f("v.%s.weight", name)));
        for (int64_t i = 0; i < depth; ++i)
            for (const char* name : {"n1", "n2", "qkv", "out", "gate_up", "down"})
                RAD_ARCH_TRY(bf16_only(nm.f("v.blk.%lld.%s.weight", (long long)i, name)));
        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name = "vision";
            e.modalities = RAD_MM_IMAGE;
            e.patch_dim = patch_dim;
            e.merge = mm;
            e.max_patches = P;
            e.n_embd = stream_width; /* the scatter width: the rows land in the text stream */
            e.out = out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        }
        on = true;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t n = batch->enc_n_patch, s = batch->enc_n_seg, mm = merge * merge;
        if (!on || batch->enc != RAD_MM_IMAGE || n <= 0 || n > P || n % mm || s <= 0 ||
            s > n / mm || batch->enc_max_seg <= 0 || batch->enc_max_seg > P || !batch->enc_pixels ||
            !batch->enc_coord || !batch->enc_cu || !batch->enc_seg_h || !batch->enc_seg_w) {
            rad_step_fail(c, "mistral_contrastive: invalid vision encoder pass");
            return;
        }
        int64_t total = 0;
        for (int64_t i = 0; i < s; ++i) {
            const int64_t hh = batch->enc_seg_h[i], ww = batch->enc_seg_w[i];
            if (hh <= 0 || ww <= 0 || hh % merge || ww % merge || hh > max_grid ||
                ww > max_grid || hh * ww > batch->enc_max_seg || hh * ww > n - total) {
                rad_step_fail(c, "mistral_contrastive: the vision tower expects complete even "
                                 "raster grids");
                return;
            }
            total += hh * ww;
        }
        if (total != n) {
            rad_step_fail(c, "mistral_contrastive: vision grid sizes disagree with patches");
            return;
        }
        const int64_t r = n / mm;
        const auto coord = praw2(batch->enc_coord, RAD_I32, 2, n),
                   cu = praw(batch->enc_cu, RAD_I32, s + 1);
        auto issue_norm = [&](const Norm& nrm, rad_buf from, rad_buf to, int64_t rows) {
            RAD_ISSUE_N(c, nrm.rms, rows, brows(from, rows), brows(to, rows));
            RAD_ISSUE_N(c, nrm.gain, rows, brows(to, rows), RAD_W(nrm.w), brows(to, rows));
        };
        RAD_ISSUE_N(c, stem, n, praw2(batch->enc_pixels, RAD_BF16, n, patch_dim), RAD_W(patch),
                    brows(x, n));
        issue_norm(pre, x, x, n);
        for (const auto& l : layers) {
            issue_norm(l.n1, x, h, n);
            RAD_ISSUE_N(c, l.project, n, brows(h, n), RAD_W(l.qkv), brows(qkv, n));
            RAD_ISSUE_N(c, l.rope, n, brows(qkv, n), coord);
            RAD_ISSUE_N(c, l.attn, n, bcol(qkv, 0, width, n), bcol(qkv, width, width, n),
                        bcol(qkv, 2 * width, width, n), cu, brows(att, n));
            RAD_ISSUE_N(c, l.output, n, brows(att, n), RAD_W(l.out), brows(o, n));
            RAD_ISSUE_N(c, l.add1, n, brows(x, n), brows(o, n), brows(x, n));
            issue_norm(l.n2, x, h, n);
            RAD_ISSUE_N(c, l.gate, n, brows(h, n), RAD_W(l.gu), brows(gu, n));
            RAD_ISSUE_N(c, l.act, n, bcol(gu, 0, ff, n), bcol(gu, 0, ff, n));
            RAD_ISSUE_N(c, l.gate_mul, n, bcol(gu, 0, ff, n), bcol(gu, ff, ff, n), brows(ffn, n));
            RAD_ISSUE_N(c, l.ffn, n, brows(ffn, n), RAD_W(l.down), brows(o, n));
            RAD_ISSUE_N(c, l.add2, n, brows(x, n), brows(o, n), brows(x, n));
        }
        issue_norm(post, x, h, n);
        RAD_ISSUE_N(c, pack, n, brows(h, n), praw2(batch->enc_coord, RAD_I32, 4, n),
                    brows(packed, r));
        RAD_ISSUE_N(c, merge_op, r, brows(packed, r), RAD_W(merger), brows(merged, r));
        RAD_ISSUE_N(c, norm2, r, brows(merged, r), brows(merged, r));
        RAD_ISSUE_N(c, norm2_gain, r, brows(merged, r), RAD_W(post2), brows(merged, r));
        RAD_ISSUE_N(c, fill, r, brows(out, r));
        RAD_ISSUE_N(c, pad, r, brows(merged, r), bcol(out, 0, width, r));
    }
};

/* ============================== the model ============================== */

struct Layer {
    rad_weight norm = 0, qkv = 0, out = 0, ff_norm = 0, gate_up = 0, down = 0;
    rad_op in_norm = 0, in_gain = 0, project = 0, rope = 0, attn = 0, output = 0, add_attn = 0;
    rad_op pre_ff = 0, ff_gain = 0, gate = 0, act = 0, gate_mul = 0, ffn = 0, add_ff = 0;
};
struct Model {
    Geom g{};
    Names nm{""};
    rad_buf x = 0, h = 0, qkv = 0, attn = 0, o = 0, gu = 0, ff = 0, tail = 0, proj = 0, pooled = 0;
    rad_buf side = 0, tproj = 0, tpt = 0, ip = 0, ipp = 0, sel = 0;
    rad_weight tok = 0, norm = 0, text_proj = 0, vis_proj = 0;
    rad_op embed = 0, final_norm = 0, final_gain = 0, pool = 0, head = 0, cast = 0;
    rad_op op_mm = 0, op_scatter_side = 0, op_tproj = 0, op_tpt = 0, op_ip = 0, op_ipp = 0,
           op_sel = 0, op_fill_side = 0;
    int64_t marker = 0;
    std::vector<Layer> layers;
    Vision vision;
    int64_t n_out = 0; /* projection_dim */
    int64_t eos = 0;
};
static Model g_model[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->max_seqs <= 0 || ctx->rank < 0 ||
        rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    if (ctx->rank != 0 || ctx->world_size > 1 || ctx->is_draft || ctx->max_spec > 0) {
        std::fprintf(stderr,
                     "radiance: mistral_contrastive serves BF16 at TP1, without drafting\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_audio_frames > 0) {
        std::fprintf(stderr, "radiance: mistral_contrastive does not serve audio\n");
        return RAD_E_UNSUPPORTED;
    }
    if (std::strcmp(rad_meta_gets(meta, "model_type", ""), "mistral_contrastive"))
        return RAD_E_UNSUPPORTED;
    if (meta->quant && *meta->quant) return RAD_E_UNSUPPORTED;
    if (rad_meta_geti(meta, "temporal_num_hidden_layers", 0) > 0)
        rad_note(b, "mistral_contrastive: the checkpoint's temporal (video) tower is not served "
                    "yet; text and image embeddings are");

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    auto ti = [&](const char* k, int64_t dflt) {
        return rad_meta_geti(meta, (std::string("text_") + k).c_str(), dflt);
    };
    const int64_t E = ti("dim", 0), F = ti("intermediate_size", 0),
                  heads = ti("num_attention_heads", 0), hd = ti("head_dim", 0),
                  L = ti("num_hidden_layers", 0), vocab = ti("vocab_size", 0),
                  out_dim = rad_meta_geti(meta, "projection_dim", 0);
    const double eps = rad_meta_getf(meta, "text_norm_eps", 0),
                 theta = rad_meta_getf(meta, "text_rope_theta", 0);
    const int64_t eos = rad_meta_geti(meta, "eos_token_id", 0);
    if (E <= 0 || F <= 0 || heads <= 0 || hd <= 0 || (E / heads) != hd || L <= 0 || vocab <= 0 ||
        out_dim <= 0 || !(eps > 0) || !std::isfinite(eps) || !(theta > 0) ||
        !std::isfinite(theta) || eos <= 0)
        return RAD_E_INVAL;
    /* The whole-input ceiling: the engine carries every embedding input whole in one step, and
     * the checkpoint trains far below 32k. */
    if (ctx->max_ctx <= 0 || ctx->max_ctx > 32768) {
        std::fprintf(stderr, "radiance: mistral_contrastive: the embedding limit is 32768 tokens; "
                             "set --max-model-len 32768 or lower\n");
        return RAD_E_INVAL;
    }

    Geom& g = m.g;
    g.n_layer = L;
    g.n_embd = E;
    g.n_head_all = heads;
    g.n_head = heads;
    g.n_head_kv_all = heads;
    g.n_head_kv = heads;
    g.head_dim = hd;
    g.n_ff_all = F;
    g.n_ff = F;
    g.n_vocab_all = vocab;
    g.n_vocab = vocab;
    g.eps = (float)eps;
    g.theta = (float)theta;
    g.max_tok = ctx->max_tok;
    g.max_seqs = ctx->max_seqs;
    g.max_ctx = ctx->max_ctx;
    g.rank = ctx->rank;
    g.world = 1;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    m.n_out = out_dim;
    m.eos = eos;
    m.marker = rad_meta_geti(meta, "image_token_id", -1);
    if (m.marker < 0)
        return RAD_E_INVAL;

    Names& nm = m.nm;
    const int64_t T = g.max_tok, Q = heads * hd, K = heads * hd;
    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, E});
    m.h = decl_b(b, nm.f("h"), RAD_BF16, {T, E});
    m.qkv = decl_b(b, nm.f("qkv"), RAD_BF16, {T, Q + 2 * K});
    m.attn = decl_b(b, nm.f("attn"), RAD_BF16, {T, Q});
    m.o = decl_b(b, nm.f("o"), RAD_BF16, {T, E});
    m.gu = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * F});
    m.ff = decl_b(b, nm.f("ff"), RAD_BF16, {T, F});
    /* The dual pooling. side holds the tower's rows at their stream positions (a second scatter
     * of the first out_dim columns); the text path projects every row and takes the eos row, the
     * media path amaxes its span and projects; seg_switch picks per segment by the last token. */
    m.side = decl_b(b, nm.f("side"), RAD_BF16, {T, E});
    m.tproj = decl_b(b, nm.f("tproj"), RAD_BF16, {T, out_dim});
    m.tpt = decl_b(b, nm.f("tpt"), RAD_BF16, {g.max_seqs, out_dim});
    m.ip = decl_b(b, nm.f("ip"), RAD_BF16, {g.max_seqs, out_dim});
    m.ipp = decl_b(b, nm.f("ipp"), RAD_BF16, {g.max_seqs, out_dim});
    m.sel = decl_b(b, nm.f("sel"), RAD_BF16, {g.max_seqs, out_dim});
    m.pooled = decl_b(b, nm.f("pooled"), RAD_F32, {g.max_seqs, out_dim}, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(rad_declare_pooled(b, m.pooled));

    auto weight = [&](const char* dest, const char* src, std::initializer_list<int64_t> shape,
                      RadWeightGroup group) {
        if (map_copy(b, dest, src) < 0) return rad_weight(0);
        return decl_w(b, dest, RAD_BF16, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
    };
    auto gemm = [&](int64_t N, int64_t kk, rad_weight w) {
        return RAD_OP(b, "gemm_nt",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", N), RAD_INT("K", kk),
                                 RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w));
    };
    auto rms = [&] {
        /* The reference's RMSNorm normalises in f32 and casts back before the gain. */
        return RAD_OP(b, "rmsnorm_p",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_F64("eps", g.eps),
                                 RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS);
    };
    auto gain = [&](rad_weight w) {
        return RAD_OP(b, "mul_weight",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w));
    };
    auto add = [&] {
        return RAD_OP(
            b, "add", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
            RAD_NOWEIGHTS);
    };

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("text_model.embed_tokens.weight")));
    m.tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {vocab, E}, RAD_ACCESS_VOCAB,
                   RAD_SHARD_NONE, grp_model());
    m.norm =
        weight(nm.f("output_norm.weight"), nm.ckpt("text_model.norm.weight"), {E}, grp_model());
    m.text_proj = weight(nm.f("text_proj.weight"), nm.ckpt("text_model.text_projection.weight"),
                         {out_dim, E}, grp_model());
    m.vis_proj = weight(nm.f("vis_proj.weight"), nm.ckpt("vision_model.visual_projection.weight"),
                        {out_dim, out_dim}, grp_model());
    if (!m.tok || !m.norm || !m.text_proj) return RAD_E_NOTFOUND;
    /* No embedding scale: the reference reads embed_tokens() as-is. */
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                   RAD_INT("n_vocab", vocab), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(m.tok)),
                 {}, {m.x});
    /* The media rows, declared in issue order (the op list is the liveness timeline): one scatter
     * replaces the placeholders in the stream (stream width, the core's assumption), a second
     * stages the same rows into `side` for the media pooling, and `side` fills to -inf first. */
    m.op_fill_side = rw(b,
                        RAD_OP(b, "fill",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_F64("value", -INFINITY), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                        {}, {m.side});
    m.op_mm = rw(b,
                 RAD_OP(b, "scatter_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
                 {m.x}, {m.x});
    m.op_scatter_side = rw(b,
                           RAD_OP(b, "scatter_rows",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           {m.side}, {m.side});
    m.layers.resize((size_t)L);
    for (int64_t i = 0; i < L; ++i) {
        Layer& l = m.layers[(size_t)i];
        const auto group = grp_layer((int)i);
        const auto n = (long long)i;
        l.norm = weight(nm.f("blk.%lld.attn_norm.weight", n),
                        nm.ckpt("text_model.layers.%lld.input_layernorm.weight", n), {E}, group);
        l.ff_norm = weight(nm.f("blk.%lld.ffn_norm.weight", n),
                           nm.ckpt("text_model.layers.%lld.post_attention_layernorm.weight", n),
                           {E}, group);
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%lld.qkv.weight", n),
                                {nm.ckpt("text_model.layers.%lld.self_attn.q_proj.weight", n),
                                 nm.ckpt("text_model.layers.%lld.self_attn.k_proj.weight", n),
                                 nm.ckpt("text_model.layers.%lld.self_attn.v_proj.weight", n)}));
        l.qkv = decl_w(b, nm.f("blk.%lld.qkv.weight", n), RAD_BF16, {Q + 2 * K, E},
                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        l.out = weight(nm.f("blk.%lld.attn_o.weight", n),
                       nm.ckpt("text_model.layers.%lld.self_attn.o_proj.weight", n), {E, Q},
                       group);
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%lld.gate_up.weight", n),
                                {nm.ckpt("text_model.layers.%lld.mlp.gate_proj.weight", n),
                                 nm.ckpt("text_model.layers.%lld.mlp.up_proj.weight", n)}));
        l.gate_up = decl_w(b, nm.f("blk.%lld.gate_up.weight", n), RAD_BF16, {2 * F, E},
                           RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        l.down = weight(nm.f("blk.%lld.ffn_down.weight", n),
                        nm.ckpt("text_model.layers.%lld.mlp.down_proj.weight", n), {E, F}, group);
        l.in_norm = rw(b, rms(), {m.x}, {m.h});
        l.in_gain = rw(b, gain(l.norm), {m.h}, {m.h});
        l.project = rw(b, gemm(Q + 2 * K, E, l.qkv), {m.h}, {m.qkv});
        /* Interleaved adjacent-pair RoPE (the reference's view_as_complex convention). */
        l.rope = rw(b,
                    RAD_OP(b, "rope",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                      RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                                      RAD_F64("theta", g.theta), RAD_F64("scale", 1.0),
                                      RAD_STR("mode", "gptj")),
                           RAD_NOWEIGHTS),
                    {m.qkv}, {m.qkv});
        l.attn = rw(b,
                    RAD_OP(b, "attn_dense",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                      RAD_INT("gqa", 1), RAD_INT("causal", 1),
                                      RAD_STR("dtype", "bf16"),
                                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)),
                                      RAD_INT("max_seqlen", std::min(T, g.max_ctx)),
                                      RAD_INT("window", 0)),
                           RAD_NOWEIGHTS),
                    {m.qkv}, {m.attn});
        l.output = rw(b, gemm(E, Q, l.out), {m.attn}, {m.o});
        l.add_attn = rw(b, add(), {m.x, m.o}, {m.x});
        l.pre_ff = rw(b, rms(), {m.x}, {m.h});
        l.ff_gain = rw(b, gain(l.ff_norm), {m.h}, {m.h});
        l.gate = rw(b, gemm(2 * F, E, l.gate_up), {m.h}, {m.gu});
        l.act = rw(b,
                   RAD_OP(b, "silu",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", F),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                   {m.gu}, {m.gu});
        l.gate_mul = rw(b,
                        RAD_OP(b, "mul",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", F),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                        {m.gu}, {m.ff});
        l.ffn = rw(b, gemm(E, F, l.down), {m.ff}, {m.o});
        l.add_ff = rw(b, add(), {m.x, m.o}, {m.x});
    }
    m.final_norm = rw(b, rms(), {m.x}, {m.h});
    m.final_gain = rw(b, gain(m.norm), {m.h}, {m.h});
    /* The dual pooling. The text path projects every final-norm row and takes the eos row; the
     * media path amaxes the tower rows the second scatter staged into `side` and projects; the
     * segment's own last token picks (a text input ends in eos, a media-only input does not). */
    m.op_tproj = rw(b, gemm(out_dim, E, m.text_proj), {m.h}, {m.tproj});
    m.op_tpt = rw(b,
                  RAD_OP(b, "seg_tail",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", out_dim),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  {m.tproj}, {m.tpt});
    m.op_ip = rw(b,
                 RAD_OP(b, "seg_max",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", out_dim),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
                 {m.side}, {m.ip});    m.op_ipp = rw(b,
                  RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("N", out_dim),
                                    RAD_INT("K", out_dim), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(m.vis_proj)),
                  {m.ip}, {m.ipp});
    m.op_sel = rw(b,
                  RAD_OP(b, "seg_switch",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", out_dim),
                                    RAD_INT("marker_id", m.marker), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  {m.tpt, m.ipp}, {m.sel});
    m.cast = cast_op(b, g.max_seqs, out_dim, "bf16", "f32", m.sel, m.pooled);

    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    auto bf16_only = [&](const char* name) -> int {
        RadEncoding enc{};
        const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
        if (rc == RAD_E_NOTFOUND) return RAD_OK;
        if (rc < 0) return rc;
        if (rad_enc_equal(&enc, &plain)) return RAD_OK;
        std::fprintf(stderr, "radiance: mistral_contrastive requires BF16 weight '%s'; quantised "
                             "linears are not implemented yet\n",
                     name);
        return RAD_E_UNSUPPORTED;
    };
    RAD_ARCH_TRY(bf16_only(nm.f("token_embd.weight")));
    RAD_ARCH_TRY(bf16_only(nm.f("output_norm.weight")));
    RAD_ARCH_TRY(bf16_only(nm.f("text_proj.weight")));
    RAD_ARCH_TRY(bf16_only(nm.f("vis_proj.weight")));
    for (int64_t i = 0; i < L; ++i)
        for (const char* suffix : {"attn_norm", "ffn_norm", "qkv", "attn_o", "gate_up", "ffn_down"})
            RAD_ARCH_TRY(bf16_only(nm.f("blk.%lld.%s.weight", (long long)i, suffix)));

    /* The vision tower's weight groups come after the text layers'. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, (int)L, E));
    rad_note(b, "Clipstral (Mistral Multimodal Embed): BF16 dual encoder, TP1; text EOS-pooled to "
                "%lld, vision amax-pooled; text %lldL theta %g, vision %lldL%s",
             (long long)out_dim, (long long)L, theta, (long long)m.vision.depth,
             m.vision.on ? "" : " (no image inputs configured)");
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    if (!std::strcmp(rad_meta_gets(meta, "model_type", ""), "mistral_contrastive") &&
        rad_meta_geti(meta, "spatial_merge_size", 0) == 2 &&
        rad_meta_geti(meta, "vision_num_hidden_layers", 0) > 0)
        out->enc_merge = 4;
    return 0;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const Geom& g = m.g;
    if (batch->enc) {
        m.vision.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok, S = batch->n_seq, Q = g.q_dim(), K = g.kv_dim();
    if (batch->phase != RAD_PHASE_PREFILL || T <= 0 || T > g.max_tok || S <= 0 || S > g.max_seqs ||
        batch->max_q_len > g.max_ctx || !batch->token_ids || !batch->positions ||
        !batch->cu_seqlens) {
        rad_step_fail(c, "mistral_contrastive: expected whole text inputs within the declared "
                         "token/context bounds");
        return;
    }
    if (batch->n_mm_rows < 0 || batch->n_mm_rows > T ||
        (batch->n_mm_rows && (!m.vision.on || !batch->mm_rows || !batch->mm_embd))) {
        rad_step_fail(c, "mistral_contrastive: media rows require a declared vision tower and "
                         "valid row data");
        return;
    }
    /* The reference never mixes text into an image input (one modality an input); a mixed input's
     * vector is undefined and the reference refuses it. Detecting one here would read device
     * memory host-side, so the refusal lives in the model card and the PR text, not the step. */
    const auto pos = praw(batch->positions, RAD_I32, T),
               cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE(c, m.embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    if (batch->n_mm_rows) {
        /* The tower's rows (stream width) replace their placeholders, and a second scatter
         * stages the same rows whole into `side`; the media pooling amaxes their first
         * out_dim columns. side fills to -inf first, so rows no tower row reached (the
         * server's bos/eos around the span) cannot enter the amax. */
        RAD_ISSUE_N(c, m.op_fill_side, T, brows(m.side, T));
        RAD_ISSUE_N(c, m.op_mm, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.x, T));
        RAD_ISSUE_N(c, m.op_scatter_side, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.side, T));
    }
    for (const Layer& l : m.layers) {
        RAD_ISSUE(c, l.in_norm, brows(m.x, T), brows(m.h, T));
        RAD_ISSUE(c, l.in_gain, brows(m.h, T), RAD_W(l.norm), brows(m.h, T));
        RAD_ISSUE(c, l.project, brows(m.h, T), RAD_W(l.qkv), brows(m.qkv, T));
        RAD_ISSUE(c, l.rope, brows(m.qkv, T), pos);
        RAD_ISSUE(c, l.attn, bcol(m.qkv, 0, Q, T), bcol(m.qkv, Q, K, T),
                  bcol(m.qkv, Q + K, K, T), cu, brows(m.attn, T));
        RAD_ISSUE(c, l.output, brows(m.attn, T), RAD_W(l.out), brows(m.o, T));
        RAD_ISSUE(c, l.add_attn, brows(m.x, T), brows(m.o, T), brows(m.x, T));
        RAD_ISSUE(c, l.pre_ff, brows(m.x, T), brows(m.h, T));
        RAD_ISSUE(c, l.ff_gain, brows(m.h, T), RAD_W(l.ff_norm), brows(m.h, T));
        RAD_ISSUE(c, l.gate, brows(m.h, T), RAD_W(l.gate_up), brows(m.gu, T));
        RAD_ISSUE(c, l.act, bcol(m.gu, 0, g.n_ff, T), bcol(m.gu, 0, g.n_ff, T));
        RAD_ISSUE(c, l.gate_mul, bcol(m.gu, 0, g.n_ff, T), bcol(m.gu, g.n_ff, g.n_ff, T),
                  brows(m.ff, T));
        RAD_ISSUE(c, l.ffn, brows(m.ff, T), RAD_W(l.down), brows(m.o, T));
        RAD_ISSUE(c, l.add_ff, brows(m.x, T), brows(m.o, T), brows(m.x, T));
    }
    RAD_ISSUE(c, m.final_norm, brows(m.x, T), brows(m.h, T));
    RAD_ISSUE(c, m.final_gain, brows(m.h, T), RAD_W(m.norm), brows(m.h, T));
    RAD_ISSUE(c, m.op_tproj, brows(m.h, T), RAD_W(m.text_proj), brows(m.tproj, T));
    RAD_ISSUE(c, m.op_tpt, brows(m.tproj, T), cu, brows(m.tpt, S));
    RAD_ISSUE(c, m.op_ip, bcol(m.side, 0, m.n_out, T), cu, brows(m.ip, S));
    RAD_ISSUE_N(c, m.op_ipp, S, brows(m.ip, S), RAD_W(m.vis_proj), brows(m.ipp, S));
    RAD_ISSUE(c, m.op_sel, brows(m.tpt, S), brows(m.ipp, S), praw(batch->token_ids, RAD_I32, T),
              cu, brows(m.sel, S));
    RAD_ISSUE_N(c, m.cast, S, brows(m.sel, S), brows(m.pooled, S));
}
}  // namespace mistral_contrastive

#ifndef RAD_ARCH_NO_EXPORTS
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(mistral_contrastive, "mistralcontrastive", "", "0.1.0",
                "Mistral Multimodal Embed (Clipstral): BF16 text/image dual encoder, TP1")
RAD_ARCH_PROBE(mistral_contrastive)
#endif
