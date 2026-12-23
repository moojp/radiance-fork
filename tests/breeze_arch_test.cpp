/* Recording tests of Breeze's reference encoder and prompt assembly; no weights or GPU. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "plugin_loader.h"
#include "../arch/breeze/breeze.cpp"

extern "C" int rad_declare_audio_generator(RadBuilder*, const RadAudioGenDecl*) { return RAD_OK; }
extern "C" int rad_audio_kind(RadBuilder*, int32_t) { return RAD_OK; }

namespace {
struct Fixture {
    RadBuilder b;
    breeze::Model m;
    Fixture() {
        m.gl.max_tok = 1024;
        m.gl.n_embd = 2048;
        m.ge = m.gl;
        m.b_x = rad::arch::decl_b(&b, "lm.x", RAD_BF16, {1024, 2048});
        m.w_cb = rad::arch::decl_w(&b, "frame.codebooks.weight", RAD_BF16, {16 * 2051, 2048},
                                   RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, rad::arch::grp_layer(0));
        const char* keys[] = {"text_encoder_config.layer_types", "text_encoder_config.num_hidden_layers",
            "audio_tokenizer.encoder_config.hidden_size", "audio_tokenizer.encoder_config.num_hidden_layers",
            "audio_tokenizer.encoder_config.num_filters"};
        const char* vals[] = {"full_attention", "1", "512", "8", "64"};
        RadModelMeta meta{};
        meta.n_kv = 5; meta.kv_key = keys; meta.kv_val = vals;
        CHECK_OK(breeze::declare_encoder(&b, &meta, m));
        CHECK_OK(breeze::declare_reference(&b, &meta, m));
    }
};
}

TEST(breeze_clone_encodes_text_segments_independently_and_audio_only_once) {
    Fixture f;
    /* Three text rows, two reference frames, one audio EOS, three new text rows, twice. */
    int32_t tokens[18]{}, positions[18]{}, cu[] = {0, 9, 18}, ref_cu[] = {0, 3840};
    int32_t map[] = {-1, -1, -1, 0, 1, -1, -1, -1, -1,
                     -1, -1, -1, 0, 1, -1, -1, -1, -1};
    int32_t last[] = {0};
    float audio = 0;
    RadAudioGenBatch A{};
    A.n_lane = 1; A.last_h = last; A.n_ref = 1; A.ref_samples = 3840;
    A.ref_cu = ref_cu; A.ref_cu_h = ref_cu; A.ref_audio = &audio; A.ref_frame_h = map;
    A.prompt_cu_h = cu;
    RadBatch batch{};
    batch.gen = RAD_GEN_PASS_PROMPT; batch.n_tok = 18; batch.n_seq = 2;
    batch.token_ids = tokens; batch.positions = positions; batch.cu_seqlens = cu; batch.agen_b = &A;
    RadCtx c; c.b = &f.b; c.batch = &batch;
    breeze::step_prompt(&c, &batch, f.m);
    int text_segments = 0, reference_encodes = 0, quantisers = 0, embeddings = 0;
    std::vector<int64_t> output_offsets;
    for (const auto& issue : c.issues) {
        if (issue.op == f.m.op_eembed) {
            ++text_segments;
            CHECK_EQ(issue.n, (int64_t)3);
        }
        if (issue.op == f.m.enc[0].op_qknr)
            CHECK_EQ(issue.opd[1].handle, f.m.ref.text_pos);
        if (issue.op == f.m.op_eproj) output_offsets.push_back(issue.opd.back().offset / 2048);
        if (issue.op == f.m.ref.first.op) ++reference_encodes;
        if (f.b.ops[issue.op - 1].op == "vq_euclidean") {
            ++quantisers; CHECK_EQ(issue.n, (int64_t)2);
        }
        if (issue.op == f.m.ref.embed) {
            ++embeddings;
            /* rvq_embed's second table starts at codebook 1, not at codebook 0.
             * The same slice is required for the reference frames and their audio EOS. */
            CHECK_EQ(issue.opd[1].handle, f.m.w_cb);
            CHECK_EQ(issue.opd[1].offset, (int64_t)0);
            CHECK_EQ(issue.opd[2].handle, f.m.w_cb);
            CHECK_EQ(issue.opd[2].offset, (int64_t)2051 * 2048);
            CHECK_EQ(issue.opd[2].rows, (int64_t)15 * 2051);
        }
    }
    CHECK_EQ(text_segments, 4);
    CHECK_EQ(reference_encodes, 1);
    CHECK_EQ(quantisers, 16);
    CHECK_EQ(embeddings, 4);  /* a clip and its EOS in each branch */
    CHECK(output_offsets == std::vector<int64_t>({0, 6, 9, 15}));
    CHECK_LINT(f.b, &c);
}

TEST(breeze_reference_transcripts_cannot_inject_audio_or_template_markers) {
    char out[128];
    CHECK_EQ(breeze::text_prepare(RAD_TEXT_REFERENCE, "the reference words", out, sizeof(out)), 19);
    for (const char* marker : {"<bos>", "<eos>", "<|AUDIO|>", "<|audio_eos|>", "<ins_bos>", "<ins_eos>"})
        CHECK_EQ(breeze::text_prepare(RAD_TEXT_REFERENCE, marker, out, sizeof(out)), (int64_t)RAD_E_INVAL);
}

TEST(breeze_reference_direction_uses_actual_unequal_branch_boundaries) {
    Fixture f;
    int32_t tokens[22]{}, positions[22]{}, cu[] = {0, 13, 22}, ref_cu[] = {0, 3840};
    int32_t map[] = {-1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1,
                     -1, -1, -1, 0, 1, -1, -1, -1, -1};
    int32_t last[] = {0}; float audio = 0;
    RadAudioGenBatch A{};
    A.n_lane = 1; A.last_h = last; A.n_ref = 1; A.ref_samples = 3840;
    A.ref_cu = ref_cu; A.ref_cu_h = ref_cu; A.ref_audio = &audio;
    A.ref_frame_h = map; A.prompt_cu_h = cu;
    RadBatch batch{};
    batch.gen = RAD_GEN_PASS_PROMPT; batch.n_tok = 22; batch.n_seq = 2;
    batch.token_ids = tokens; batch.positions = positions; batch.cu_seqlens = cu; batch.agen_b = &A;
    RadCtx c; c.b = &f.b; c.batch = &batch;
    breeze::step_prompt(&c, &batch, f.m);
    std::vector<int64_t> lengths, offsets;
    int encodes = 0;
    for (const auto& issue : c.issues) {
        if (issue.op == f.m.op_eembed) lengths.push_back(issue.n);
        if (issue.op == f.m.op_eproj) offsets.push_back(issue.opd.back().offset / 2048);
        if (issue.op == f.m.ref.first.op) ++encodes;
    }
    CHECK(lengths == std::vector<int64_t>({3, 7, 3, 3}));
    CHECK(offsets == std::vector<int64_t>({0, 6, 13, 19}));
    CHECK_EQ(encodes, 1);
    CHECK_LINT(f.b, &c);
}

TEST(breeze_reference_declarations_use_the_real_kernel_vocabulary) {
    const auto schemas = load_raw_schemas("libref.so");
    REQUIRE(!schemas.empty());
    Fixture f;
    for (const auto& op : f.b.ops) {
        REQUIRE(schemas.count(op.op) != 0);
        const auto* s = schemas.at(op.op);
        for (const auto& p : op.p) {
            bool known = false;
            for (int i = 0; i < s->n_params; ++i) known |= p.key == s->params[i].key;
            CHECK(known);
        }
        for (int i = 0; i < s->n_params; ++i) {
            if (!s->params[i].required) continue;
            CHECK(std::any_of(op.p.begin(), op.p.end(), [&](const auto& p) { return p.key == s->params[i].key; }));
        }
        size_t min_w = 0, max_w = 0;
        for (int i = 0; i < s->n_operands; ++i) if (s->operands[i].role == RAD_OPD_WEIGHT) {
            ++max_w; if (!s->operands[i].optional) ++min_w;
        }
        CHECK(op.w.size() >= min_w && op.w.size() <= max_w);
        for (auto w : op.w) CHECK(w != 0 && w <= f.b.weights.size());
    }
}

namespace {
struct FullMeta {
    char lm_l[16]{}, dep_l[16]{};
    std::vector<const char*> keys, vals;
    RadModelMeta meta{};
    FullMeta(int lm_layers = 2, int dep_layers = 2) {
        std::snprintf(lm_l, sizeof lm_l, "%d", lm_layers);
        std::snprintf(dep_l, sizeof dep_l, "%d", dep_layers);
        auto add = [&](const char* k, const char* v) { keys.push_back(k); vals.push_back(v); };
        add("backbone_model_type", "qwen3");
        add("num_codebooks", "16");
        add("vocab_size", "2051");
        add("audio_token_id", "262144");
        add("n_layers", lm_l);
        add("n_embd", "2048");
        add("n_head", "16");
        add("n_head_kv", "8");
        add("head_dim", "128");
        add("n_ff", "6144");
        add("n_vocab", "2051");
        add("n_ctx_train", "2048");
        add("text_encoder_config.layer_types", "full_attention");
        add("text_encoder_config.num_hidden_layers", "1");
        add("depth_decoder_config.num_hidden_layers", dep_l);
        add("audio_tokenizer.model_type", "qwen3_tts_tokenizer_12hz");
        add("audio_tokenizer.decoder_config.num_hidden_layers", "1");
        add("audio_tokenizer.encoder_config.hidden_size", "512");
        add("audio_tokenizer.encoder_config.num_hidden_layers", "8");
        add("audio_tokenizer.encoder_config.num_filters", "64");
        meta.n_layers = lm_layers;
        meta.n_embd = 2048;
        meta.n_head = 16;
        meta.n_head_kv = 8;
        meta.head_dim = 128;
        meta.n_ff = 6144;
        meta.n_vocab = 2051;
        meta.n_ctx_train = 2048;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 1000000.0f;
        meta.n_kv = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
    }
};

void set_breeze_iq8r_encs(RadBuilder& b) {
    for (const char* pre : { "lm.", "dep." })
        for (const char* leaf : { ".q.weight", ".k.weight", ".v.weight", ".o.weight",
                                  ".gate_up.weight", ".down.weight" })
            for (const char* li : { "0", "1" })
                b.encs.push_back({ std::string(pre) + li + leaf, rad_enc_iq8r() });
    b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });
}

RadBuildCtx make_breeze_ctx() {
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.rank = 0;
    ctx.max_seqs = 2;
    ctx.max_tok = 1024;
    ctx.max_ctx = 2048;
    return ctx;
}

void run_breeze_prompt_and_frame(RadBuilder& b, RadCtx& c_prompt, RadCtx& c_frame) {
    int32_t tokens[8]{}, positions[8]{}, cu[] = {0, 4, 8}, slots[] = {0, 1}, last_row[] = {3, 7};
    int32_t last_h[] = {1}, prefix[] = {0, 0}, bt[16]{}, slot_map[8]{}, seqused[] = {4, 4};
    RadKVGroupBatch kvb{};
    kvb.group = breeze::g_model[0].kv;
    kvb.block_table = bt;
    kvb.block_table_pitch = 8;
    kvb.slot_mapping = slot_map;
    kvb.seqused = seqused;

    RadAudioGenBatch ap{};
    ap.n_lane = 1;
    ap.last_h = last_h;
    ap.last_row = last_row;
    ap.slot = slots;
    ap.prefix = prefix;
    RadBatch bp{};
    bp.gen = RAD_GEN_PASS_PROMPT;
    bp.n_tok = 8;
    bp.n_seq = 2;
    bp.max_q_len = 4;
    bp.token_ids = tokens;
    bp.positions = positions;
    bp.cu_seqlens = cu;
    bp.kv = &kvb;
    bp.n_kv_groups = 1;
    bp.agen_b = &ap;
    c_prompt.b = &b;
    c_prompt.batch = &bp;
    breeze::step(&c_prompt, &bp);
    REQUIRE(c_prompt.step_fail.empty());
    CHECK_LINT(b, &c_prompt);

    uint32_t seed[2] = {1, 2};
    int32_t frame[1] = {0}, lane[1] = {0}, fcu[] = {0, 1, 2}, fpos[] = {4, 4}, flast[] = {0, 1};
    float cfg[1] = {1.0f};
    RadAudioGenBatch af{};
    af.n_lane = 1;
    af.seed = seed;
    af.frame = frame;
    af.lane = lane;
    af.slot = slots;
    af.cfg = cfg;
    af.last_row = flast;
    RadBatch bf{};
    bf.gen = RAD_GEN_PASS_FRAME;
    bf.n_tok = 2;
    bf.n_seq = 2;
    bf.max_q_len = 1;
    bf.positions = fpos;
    bf.cu_seqlens = fcu;
    bf.kv = &kvb;
    bf.n_kv_groups = 1;
    bf.agen_b = &af;
    c_frame.b = &b;
    c_frame.batch = &bf;
    breeze::step(&c_frame, &bf);
    REQUIRE(c_frame.step_fail.empty());
    CHECK_LINT(b, &c_frame);
}
}  // namespace

TEST(breeze_bf16_trunks_declare_plain_bf16_gemms) {
    RadBuilder b{};
    b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });
    FullMeta fm(2, 2);
    RadBuildCtx ctx = make_breeze_ctx();
    REQUIRE_OK(breeze::declare(&b, &fm.meta, &ctx));
    const breeze::Model& m = breeze::g_model[0];
    CHECK(!m.lm_i8);
    CHECK(!m.dep_i8);
    CHECK_EQ(m.a_h.q8, (rad_buf)0);
    CHECK_EQ(m.a_dh.q8, (rad_buf)0);
    for (const auto& op : b.ops) {
        CHECK(op.op != "gemm_nt_q");
        CHECK(op.op != "rmsnorm_had_quant_i8g");
        CHECK(op.op != "gated_had_quant_i8g");
        CHECK(op.op != "had_quant_act_i8g");
    }
    RadCtx cp, cf;
    run_breeze_prompt_and_frame(b, cp, cf);
}

TEST(breeze_iq8r_trunks_declare_fused_quantisers_and_step_cleanly) {
    RadBuilder b{};
    b.encs_after_map = true;
    /* Only lm.* and dep.* linears are IQ8R; enc.*, codec.*, heads stay BF16. */
    set_breeze_iq8r_encs(b);

    FullMeta fm(2, 2);
    RadBuildCtx ctx = make_breeze_ctx();
    REQUIRE_OK(breeze::declare(&b, &fm.meta, &ctx));
    const breeze::Model& m = breeze::g_model[0];
    CHECK(m.lm_i8);
    CHECK_EQ(m.lm_g8, (int64_t)256);
    CHECK(m.dep_i8);
    CHECK_EQ(m.dep_g8, (int64_t)256);
    CHECK(m.a_h.q8_fed && m.a_h.q8_rot);
    CHECK(m.a_ff.q8_fed && m.a_ff.q8_rot);
    CHECK(m.a_dh.q8_fed && m.a_dh.q8_rot);
    CHECK(m.a_dff.q8_fed && m.a_dff.q8_rot);
    CHECK(!m.a_attn.q8_fed && !m.a_dattn.q8_fed);

    /* Residual fold checks: lm folds add1 on all layers and add2 on layer 0;
     * dep folds add1 on layer 1 (not layer 0 where x_in != b_dx) and add2 on layer 0. */
    CHECK(m.lm[0].n1_hi8 && !m.lm[0].n1_fold && m.lm[0].n2_fold && m.lm[0].op_add1 == 0 &&
          m.lm[0].op_add2 == 0);
    CHECK(m.lm[1].n1_hi8 && m.lm[1].n1_fold && m.lm[1].n2_fold && m.lm[1].op_add1 == 0 &&
          m.lm[1].op_add2 != 0);
    CHECK(m.dep[0].n1_hi8 && !m.dep[0].n1_fold && !m.dep[0].n2_fold && m.dep[0].op_add1 != 0 &&
          m.dep[0].op_add2 == 0);
    CHECK(m.dep[1].n1_hi8 && m.dep[1].n1_fold && m.dep[1].n2_fold && m.dep[1].op_add1 == 0 &&
          m.dep[1].op_add2 != 0);

    /* Only `o` declares its own had_quant_act_i8g; q/k/v/gu/down are fed by fused producers. */
    for (const auto& L : m.lm) {
        CHECK(L.q.i8 && L.q.op_q == 0);
        CHECK(L.k.i8 && L.k.op_q == 0);
        CHECK(L.v.i8 && L.v.op_q == 0);
        CHECK(L.o.i8 && L.o.op_q != 0);
        CHECK(L.gu.i8 && L.gu.op_q == 0);
        CHECK(L.down.i8 && L.down.op_q == 0);
    }
    for (const auto& L : m.dep) {
        CHECK(L.q.i8 && L.q.op_q == 0);
        CHECK(L.k.i8 && L.k.op_q == 0);
        CHECK(L.v.i8 && L.v.op_q == 0);
        CHECK(L.o.i8 && L.o.op_q != 0);
        CHECK(L.gu.i8 && L.gu.op_q == 0);
        CHECK(L.down.i8 && L.down.op_q == 0);
    }

    int n_gemm_q = 0, n_norm_q = 0, n_gate_q = 0, n_had_q = 0;
    for (const auto& op : b.ops) {
        if (op.op == "gemm_nt_q") ++n_gemm_q;
        if (op.op == "rmsnorm_had_quant_i8g") ++n_norm_q;
        if (op.op == "gated_had_quant_i8g") ++n_gate_q;
        if (op.op == "had_quant_act_i8g") ++n_had_q;
    }
    CHECK_EQ(n_gemm_q, 24);  /* (2 lm + 2 dep) * 6 linears */
    CHECK_EQ(n_norm_q, 8);   /* (2 lm + 2 dep) * 2 norms */
    CHECK_EQ(n_gate_q, 4);   /* 2 lm + 2 dep */
    CHECK_EQ(n_had_q, 4);    /* (2 lm + 2 dep) * o_proj only */

    RadCtx cp, cf;
    run_breeze_prompt_and_frame(b, cp, cf);

    /* Confirm FRAME issues had_quant_act_i8g only for o_proj: 15 * 2 (dep) + 2 (lm) = 32. */
    int frame_had_q = 0, frame_gemm_q = 0;
    for (const auto& iss : cf.issues) {
        const auto& op = b.ops[iss.op - 1].op;
        if (op == "had_quant_act_i8g") ++frame_had_q;
        if (op == "gemm_nt_q") ++frame_gemm_q;
    }
    CHECK_EQ(frame_had_q, 32);
    CHECK_EQ(frame_gemm_q, 192);  /* (15 * 2 + 2) * 6 */
}

TEST(breeze_iq8r_falls_back_to_unfused_quantisers_without_fused_ops) {
    RadBuilder b{};
    b.undeclared = { "rmsnorm_had_quant_i8g", "gated_had_quant_i8g" };
    b.encs_after_map = true;
    set_breeze_iq8r_encs(b);

    FullMeta fm(2, 2);
    RadBuildCtx ctx = make_breeze_ctx();
    REQUIRE_OK(breeze::declare(&b, &fm.meta, &ctx));
    const breeze::Model& m = breeze::g_model[0];
    CHECK(m.lm_i8 && m.dep_i8);
    CHECK(!m.a_h.q8_fed && !m.a_ff.q8_fed);
    CHECK(!m.a_dh.q8_fed && !m.a_dff.q8_fed);
    for (const auto& op : b.ops) {
        CHECK(op.op != "rmsnorm_had_quant_i8g");
        CHECK(op.op != "gated_had_quant_i8g");
    }

    RadCtx cp, cf;
    run_breeze_prompt_and_frame(b, cp, cf);

    /* Even unfused, q/k/v share one had_quant_act_i8g (codes_ready=true on k and v):
     * 4 quantisers per layer (qkv, o, gu, down) * (15 * 2 + 2) = 128. */
    int frame_had_q = 0;
    for (const auto& iss : cf.issues)
        if (b.ops[iss.op - 1].op == "had_quant_act_i8g") ++frame_had_q;
    CHECK_EQ(frame_had_q, 128);
}

TEST(breeze_iq8r_rejects_mixed_non_int8_and_gates_unfused_qkv_sharing) {
    /* 1. Fused rotated-int8 stack rejects a non-int8 weight (e.g. w4 or bf16) reading a_h.x. */
    {
        RadEncoding w4{};
        rad_enc_copy_str(w4.scheme, "affine");
        w4.n_planes = 3;
        rad_enc_copy_str(w4.plane[0].role, "codes");
        w4.plane[0].kind = RAD_PLANE_TILED; w4.plane[0].dtype = RAD_U4;
        w4.plane[0].block[0] = 1; w4.plane[0].block[1] = 1;
        rad_enc_copy_str(w4.plane[1].role, "scale");
        w4.plane[1].kind = RAD_PLANE_TILED; w4.plane[1].dtype = RAD_F16;
        w4.plane[1].block[0] = 1; w4.plane[1].block[1] = 128;
        rad_enc_copy_str(w4.plane[2].role, "zero");
        w4.plane[2].kind = RAD_PLANE_TILED; w4.plane[2].dtype = RAD_U8;
        w4.plane[2].block[0] = 1; w4.plane[2].block[1] = 128;

        RadBuilder b{};
        b.encs_after_map = true;
        b.encs.push_back({ "lm.1.k.weight", w4 });
        set_breeze_iq8r_encs(b);
        FullMeta fm(2, 2);
        RadBuildCtx ctx = make_breeze_ctx();
        CHECK_EQ(breeze::declare(&b, &fm.meta, &ctx), RAD_E_DTYPE);
    }
    {
        RadBuilder b{};
        b.encs_after_map = true;
        b.encs.push_back({ "dep.1.down.weight", rad_enc_plain(RAD_BF16) });
        set_breeze_iq8r_encs(b);
        FullMeta fm(2, 2);
        RadBuildCtx ctx = make_breeze_ctx();
        CHECK_EQ(breeze::declare(&b, &fm.meta, &ctx), RAD_E_DTYPE);
    }

    /* 2. Unfused fallback: if layer 1 leaves `q` bf16 while `k`/`v` are IQ8R, `k` must still
     *    run its own had_quant_act_i8g and share those codes with `v`. */
    {
        RadBuilder b{};
        b.undeclared = { "rmsnorm_had_quant_i8g", "gated_had_quant_i8g" };
        b.encs_after_map = true;
        b.encs.push_back({ "lm.1.q.weight", rad_enc_plain(RAD_BF16) });
        set_breeze_iq8r_encs(b);
        FullMeta fm(2, 2);
        RadBuildCtx ctx = make_breeze_ctx();
        REQUIRE_OK(breeze::declare(&b, &fm.meta, &ctx));
        RadCtx cp, cf;
        run_breeze_prompt_and_frame(b, cp, cf);
        /* lm.1.q is bf16 (0 quant), lm.1.k quantises once (1 quant), lm.1.v reuses it (0 quant):
         * still 4 quantisers per layer -> 128 total in FRAME. */
        int frame_had_q = 0;
        for (const auto& iss : cf.issues)
            if (b.ops[iss.op - 1].op == "had_quant_act_i8g") ++frame_had_q;
        CHECK_EQ(frame_had_q, 128);
    }
}

RAD_TEST_MAIN()
