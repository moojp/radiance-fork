/* deepseek41_test.cpp -- DeepSeek-V4.1's declared caches under --kv-cache-dtype, asserted statically
 * against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <cstring>
#include <map>
#include <string>

/* ==================================================================== the plugin under test */

/* The step and the chat format are not exercised here. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/deepseek41/deepseek41.cpp"
#pragma GCC diagnostic pop

namespace {

/* A small DeepSeek-V4.1 in llama.cpp's GGUF keys: three layers at compress ratios 0, r, r (the kv
 * and index source at layer 1), the 512-wide latent and 128-wide index keys the kernels serve,
 * everything else narrow (an expert whole 128 x 128 scale blocks on each of three ranks). Two
 * output groups, so a third rank is attention-zero. One ratio a model: the recording builder has
 * one block size for every group, and a compressed group's must be its ratio. */
struct Ds41Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};
    /* `vision_cfg`: the config's vision_config stated, as in a container converted without the
     * tower's weights. `dspark`: one DSpark stage (blk.3) proposing blocks of 3, fed from layers
     * 1 and 2. `n_layer`: layers at ratios 0, r, r, ... (the decode-switch tests take 4).
     * `engram`: an Engram block at layer 1 (2-grams and 3-grams, two heads each, 32 wide). */
    explicit Ds41Meta(int r, bool vision_cfg = false, bool dspark = false, int n_layer = 3,
                      bool engram = false, int block = 3) {
        std::string ratios = "0";
        for (int l = 1; l < n_layer; ++l) ratios += "," + std::to_string(r);
        const std::string layers = std::to_string(n_layer);
        const std::pair<const char*, const char*> kv[] = {
            { "deepseek41.block_count", layers.c_str() },
            { "deepseek41.embedding_length", "256" },
            { "deepseek41.attention.head_count", "4" },
            { "deepseek41.attention.key_length", "512" },
            { "deepseek41.rope.dimension_count", "64" },
            { "deepseek41.attention.q_lora_rank", "64" },
            { "deepseek41.attention.output_group_count", "2" },
            { "deepseek41.attention.output_lora_rank", "64" },
            { "deepseek41.attention.sliding_window", "128" },
            { "deepseek41.expert_count", "12" },
            { "deepseek41.expert_used_count", "2" },
            { "deepseek41.expert_feed_forward_length", "384" },
            { "deepseek41.hyper_connection.count", "4" },
            { "deepseek41.hyper_connection.sinkhorn_iterations", "3" },
            { "deepseek41.hyper_connection.epsilon", "1e-6" },
            { "deepseek41.attention.indexer.head_count", "4" },
            { "deepseek41.attention.indexer.key_length", "128" },
            { "deepseek41.attention.indexer.top_k", "64" },
            { "deepseek41.attention.compress_rope_freq_base", "160000" },
            { "deepseek41.attention.compress_ratios", ratios.c_str() },
            { "deepseek41.attention.kv_source_layers", "1" },
            { "deepseek41.attention.indexer.source_layers", "1" },
        };
        for (const auto& e : kv) { k.push_back(e.first); v.push_back(e.second); }
        if (vision_cfg) { k.push_back("vision_config.hidden_size"); v.push_back("1152"); }
        if (dspark) {
            const std::string blk = std::to_string(block);
            const std::pair<const char*, const char*> dk[] = {
                { "deepseek41.nextn_predict_layers", "1" },
                { "deepseek41.dspark.block_size", blk.c_str() },
                { "deepseek41.dspark.noise_token_id", "5" },
                { "deepseek41.dspark.target_layers", "1,2" },
                { "deepseek41.dspark.markov_rank", "32" },
            };
            for (const auto& e : dk) { k.push_back(e.first); v.push_back(e.second); }
        }
        if (engram) {
            const std::pair<const char*, const char*> ek[] = {
                { "deepseek41.ple.layers", "1" },
                { "deepseek41.ple.ngram_size", "3" },
                { "deepseek41.ple.heads_per_ngram", "2" },
                { "deepseek41.embedding_length_per_layer_input", "32" },
                { "deepseek41.engram.pad_token_id", "0" },
                { "deepseek41.ple.head_vocab_sizes", "16,16,16,16" },
            };
            for (const auto& e : ek) { k.push_back(e.first); v.push_back(e.second); }
        }
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        meta.arch_id = "deepseek41";
        meta.n_layers = n_layer;
        meta.n_embd = 256;
        meta.n_head = 4;
        meta.n_head_kv = 1;
        meta.head_dim = 512;
        meta.n_vocab = 1200;
        meta.n_expert = 12;
        meta.n_expert_used = 2;
        meta.n_expert_shared = 1;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000.0f;
        meta.n_kv = (int)kp.size();
        meta.kv_key = kp.data();
        meta.kv_val = vp.data();
    }
};

/* The routed experts as plain bf16 planes: the bf16 grouped GEMMs on the bf16 activation. */
void ds41_encs(RadBuilder& b) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
}

RadBuildCtx ds41_ctx(int kv_dtype, int rank, int world) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = 64;
    c.max_seqs = 2;
    c.max_ctx = 4096;
    c.max_spec = 0;
    c.kv_dtype = kv_dtype;
    return c;
}

/* Ops of a sizing declare at `R` tokens that differ from the real declare's: another op at the same
 * index, or a fixed parameter that moved (a capacity -- qsa_work's work -- may only be no larger),
 * as the core checks them. Each is printed. */
int ops_differing(const RadBuilder& full, const RadBuilder& small, int64_t R) {
    if (small.ops.size() != full.ops.size()) {
        fprintf(stderr, "    R %lld: %zu ops, real %zu\n", (long long)R, small.ops.size(), full.ops.size());
        return 1;
    }
    int differ = 0;
    for (size_t i = 0; i < full.ops.size(); ++i) {
        if (small.ops[i].op != full.ops[i].op) {
            fprintf(stderr, "    R %lld: op %zu is '%s', real '%s'\n", (long long)R, i, small.ops[i].op.c_str(),
                    full.ops[i].op.c_str());
            ++differ;
            continue;
        }
        if (small.ops[i].p.size() != full.ops[i].p.size()) {
            ++differ;
            continue;
        }
        for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
            const RecParam& a = full.ops[i].p[k];
            const RecParam& b = small.ops[i].p[k];
            if (a.kind == RAD_P_RANGE) continue;
            if (full.ops[i].op == "qsa_work" && a.key == "work" && b.ival <= a.ival) continue;
            if (a.ival != b.ival || a.sval != b.sval || a.dval != b.dval) {
                fprintf(stderr, "    R %lld: op %zu '%s' param '%s': %lld real, %lld small\n", (long long)R, i,
                        full.ops[i].op.c_str(), a.key.c_str(), a.ival, b.ival);
                ++differ;
            }
        }
    }
    return differ;
}

}  // namespace

/* --kv-cache-dtype fp8 narrows the compressed latent and index-key groups alone to block-scaled
 * E4M3 entries: each group is E4M3 at the entry's bytes (544 latent, 144 index keys, over 2r halves
 * of the r slots of a block), every entry_store packs in its group's format and every reader
 * (attn_sparse_sink at ratio > 0, index_score) names it. The window and the compressor's tail keep
 * bf16 and f32, and bf16 (or no dtype) declares the bf16 groups with no format anywhere. The
 * attention-zero rank (rank 2 of 3: two output groups) declares the same groups and stores. */
TEST(ds41_fp8_kv_cache_narrows_the_latent_and_index_groups_only) {
    for (int r : { 1, 2 })
    for (int world : { 1, 3 })
        for (int kv_dtype : { (int)RAD_DT_INVALID, (int)RAD_BF16, (int)RAD_F8E4M3 }) {
            Ds41Meta dm(r);
            const bool narrow = kv_dtype == RAD_F8E4M3;
            const int rank = world - 1;
            RadBuilder b;
            b.kv_block = r;
            ds41_encs(b);
            const RadBuildCtx build = ds41_ctx(kv_dtype, rank, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            std::map<std::string, const RecKV*> groups;
            for (const auto& g : b.kv_groups) groups[g.name] = &g;
            {
                const std::string cn = "kv_compressed_r" + std::to_string(r);
                const std::string in = "kv_index_r" + std::to_string(r);
                REQUIRE(groups.count(cn) && groups.count(in));
                const RecKV* cg = groups[cn];
                const RecKV* ig = groups[in];
                CHECK_EQ(cg->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(cg->d.head_dim, (narrow ? 544 : 512) / r / 2);
                CHECK_EQ(ig->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(ig->d.head_dim, (narrow ? 144 : 128) / r / 2);
            }
            REQUIRE(groups.count("kv_window"));
            CHECK_EQ(groups["kv_window"]->d.dtype, (uint32_t)RAD_BF16);
            if (r > 1) {           /* the compressor's ring of a ratio above 1 */
                REQUIRE(groups.count("kv_comp_tail_r2"));
                CHECK_EQ(groups["kv_comp_tail_r2"]->d.dtype, (uint32_t)RAD_F32);
            }
            int lat_st = 0, idx_st = 0, attn_c = 0, attn_w = 0, scores = 0, bad = 0;
            for (const auto& o : b.ops) {
                if (o.op == "entry_store") {
                    const long long n = pint(&o, "n");
                    const std::string want = !narrow ? "<absent>" : (n == 512 ? "e4m3_e4m3_16" : "e4m3_ue8m0_32");
                    lat_st += n == 512;
                    idx_st += n == 128;
                    if (pstr(&o, "format") != want) ++bad;
                } else if (o.op == "attn_sparse_sink") {
                    const bool comp = pint(&o, "ratio") > 0;
                    (comp ? attn_c : attn_w) += 1;
                    if (pstr(&o, "latent_format") != (narrow && comp ? "e4m3_e4m3_16" : "<absent>")) ++bad;
                } else if (o.op == "index_score") {
                    ++scores;
                    if (pstr(&o, "key_format") != (narrow ? "e4m3_ue8m0_32" : "<absent>")) ++bad;
                }
            }
            CHECK_EQ(bad, 0);
            CHECK_EQ(lat_st, 1);   /* one store a kv source (layer 1) */
            CHECK_EQ(idx_st, 1);
            if (rank == 0) {       /* an attention rank reads them: 2 compressing layers, 1 window-only,
                                    * the index source's runs of rows scored */
                CHECK_EQ(attn_c, 2);
                CHECK_EQ(attn_w, 1);
                CHECK(scores >= 1);
            }
            bool noted = false;
            for (const auto& n : b.notes) noted |= n.find("KV cache fp8") != std::string::npos;
            CHECK_EQ(noted, narrow);
        }
}

/* Text-only serving (max_enc_patches 0, which the engine sets when the container has no tower's
 * weights) declares no image-span router correction, even when the metadata states a
 * vision_config: such a container carries no exp_probs_b_vl, and its routers read the text bias. */
TEST(ds41_text_only_serving_declares_no_image_span_router_bias) {
    for (bool vision_cfg : { false, true }) {
        Ds41Meta dm(2, vision_cfg);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int text = 0, image = 0;
        for (const auto& w : b.weights) {
            const std::string& n = w.name;
            const auto ends = [&](const char* t) {
                const size_t m = std::strlen(t);
                return n.size() >= m && n.compare(n.size() - m, m, t) == 0;
            };
            text += ends(".glm_router.correction");
            image += ends(".glm_router.correction_vl");
        }
        CHECK(text > 0);
        CHECK_EQ(image, 0);
    }
}

/* The file stager reads a routed layer's file-tier experts by the layer's routing counts, copied
 * back at its first expert op from the buffer the last route report named. It takes them only from
 * a RAD_BUF_PERSIST buffer, whose address is the same in every pass (Ctx::route_counts_device), and
 * reads every layer whole otherwise: all of a rank's on-disk experts, every decode step. The trunk's
 * counts are declared persistent, at one rank and at three. */
TEST(ds41_routing_counts_are_persistent_so_the_file_stager_reads_only_what_routes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, world - 1, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int n = 0;
        for (const auto& buf : b.bufs) {
            const std::string& s = buf.name;
            const std::string tail = "expert_counts";
            if (s.size() < tail.size() || s.compare(s.size() - tail.size(), tail.size(), tail) != 0)
                continue;
            CHECK_EQ(buf.d.kind, (int)RAD_BUF_PERSIST);
            ++n;
        }
        CHECK(n >= 1);
    }
}

/* Only bf16 and fp8 caches are served; the probe says fp8 is one. */
TEST(ds41_kv_cache_dtypes_other_than_bf16_and_fp8_are_refused) {
    Ds41Meta dm(2);
    for (int kv_dtype : { (int)RAD_I8, (int)RAD_F16 }) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(kv_dtype, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
        CHECK(err.find("--kv-cache-dtype") != std::string::npos);
    }
    RadArchProbe pb{};
    REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 1);
}

/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe): the
 * plugin offers it (probe), a sizing declare leaves the real declare's model in place (the step
 * reads it), names the same buffers with the same widths and no more rows, and keeps the
 * compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows the step issues
 * at the real m.work) at their full height. */
TEST(ds41_sizing_declares_keep_the_real_model_and_the_work_rows) {
    {
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.shape_probe_ok, 1);
    }
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        c.max_tok = 512;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        const int64_t work = real->work;
        CHECK_EQ(work, (int64_t)(512 + 2));
        for (int64_t R : { 64, 256 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            CHECK_EQ(real->work, work);
            CHECK_EQ(real->g.max_tok, (int64_t)512);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int smaller = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                CHECK_EQ(a.d.rank, b.d.rank);
                CHECK_EQ(a.d.kind, b.d.kind);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank > 0) {
                    CHECK(b.d.shape[0] <= a.d.shape[0]);
                    smaller += b.d.shape[0] < a.d.shape[0];
                }
                for (const char* w : { "comp_stage", "comp_page", "comp_bpos", "comp_pooled", "comp_latent",
                                       "comp_latent_normed", "index_k", "index_k_normed" })
                    if (a.name.find(w) != std::string::npos && a.name.size() - a.name.find(w) == std::strlen(w))
                        CHECK_EQ(b.d.shape[0], a.d.shape[0]);
            }
            CHECK(smaller > 0);
        }
        /* the step still runs on the real model after the sizing declares */
        auto k = kit(full, { 1, 1 }, { 30 });
        auto passes = run_passes(full, deepseek41::step, { k.get() }, rank, world);
        CHECK(steps_ok(passes));
    }
}

/* The core compares a sizing declare's ops with the real declare's: the same op at every index, and
 * the same fixed parameters (a capacity -- qsa_work's work -- may only be no larger). At a deep
 * context the indexer scores a step in several runs, one index_score op each; a smaller max_tok must
 * name the same runs. */
TEST(ds41_sizing_declares_name_the_real_graph_at_a_deep_context) {
    Ds41Meta dm(2);
    const int world = 1, rank = 0;
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_tok = 1024;
    c.max_ctx = 524288;   /* 262145 compressed rows: 256-row index runs, four a 1024-token step */
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    CHECK(deepseek41::models[rank]->iparts > 1);
    for (int64_t R : { 256, 512 }) {
        RadBuildCtx q = c;
        q.max_tok = R;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, R), 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) {
            for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
            if (full.bufs[i].d.rank > 0) CHECK(small.bufs[i].d.shape[0] <= full.bufs[i].d.shape[0]);
        }
    }
}

/* With the DSpark drafter on, sizing declares are taken too. The query pass's planes (block rows a
 * drafting sequence, Q of them) keep the real height at every level the core asks for (none is
 * below max_seqs * (1 + depth) rows, so none is below Q); the context pass's planes follow the
 * step's rows like the trunk's; and the graph is the real one. */
TEST(ds41_sizing_declares_with_the_drafter_keep_its_query_planes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2, false, true);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        /* Q = 32 x 3 = 96 query rows. The levels are the ones the core asks for here: from
         * max_seqs * (1 + depth) = 128 rows rounded up to a power of two, at least 256, then x4
         * below max_tok (Engine::probe_arena_levels); a level below Q never comes. */
        c.max_tok = 2048;
        c.max_seqs = 32;
        c.max_spec = 3;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        REQUIRE(real->dsp.on);
        CHECK_EQ(real->dsp.Q, (int64_t)96);
        for (int64_t R : { 256, 1024 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            REQUIRE(deepseek41::probe_model != nullptr);
            CHECK(deepseek41::probe_model->dsp.on);
            CHECK_EQ(deepseek41::probe_model->dsp.Q, real->dsp.Q);
            CHECK_EQ(ops_differing(full, small, R), 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int query = 0, context = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank == 0 || a.name.find("dspark_") == std::string::npos) continue;
                bool ctx_rows = false;
                for (const char* w : { "dspark_src", "dspark_main", "dspark_main_normed", "dspark_ctx_kv",
                                       "dspark_ctx_kv_normed" })
                    ctx_rows = ctx_rows || (a.name.size() >= std::strlen(w) &&
                                            a.name.compare(a.name.size() - std::strlen(w), std::strlen(w), w) == 0);
                if (ctx_rows) {
                    CHECK_EQ(b.d.shape[0], (int64_t)R);
                    ++context;
                } else {
                    CHECK_EQ(b.d.shape[0], a.d.shape[0]);
                    ++query;
                }
            }
            CHECK(query > 0);
            CHECK(context > 0);
        }
    }
}

RAD_TEST_MAIN()

/* ==================================================================== opt-in decode switches */
namespace {

/* A declare of the 4-layer model (kv and index source at layer 1) on `rank` of `world`, and a decode
 * and a prefill step over it. */
struct StepRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::unique_ptr<Kit> dec, pre;
    std::vector<std::unique_ptr<RadCtx>> steps;
    StepRun(int rank, int world, bool engram = false) {
        Ds41Meta dm(2, false, false, 4, engram);
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        dec = kit(b, { 1, 1 }, {});
        pre = kit(b, {}, { 8 }, 0);
        steps = run_passes(b, deepseek41::step, { dec.get(), pre.get() }, rank, world);
    }
    uint64_t hash() const { return graph_hash(b) ^ issue_hash(b, steps, { dec.get(), pre.get() }); }
    /* The step lint's findings with every number dropped: the stock step already has some under
     * the recording builder, so a switch is held to adding no new kind. */
    std::set<std::string> lint() const {
        std::set<std::string> out;
        for (std::string f : lint_step(b, view(steps))) {
            f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
            out.insert(f);
        }
        return out;
    }
};
/* Findings in `got` that `stock` does not have, printed; their count. */
size_t new_lint(const std::set<std::string>& got, const std::set<std::string>& stock) {
    size_t n = 0;
    for (const auto& f : got)
        if (!stock.count(f) && ++n <= 12) std::fprintf(stderr, "    new lint: %s\n", f.c_str());
    return n;
}

}  // namespace

/* The fused all-reduce + post + collapse at three ranks, against the separate all-reduce (ar_pcn3
 * cleared): every world but three declares and issues the same program either way, and four ranks
 * fuse either way. On three ranks the fused op is declared on the layers a four-rank declare has it on, on every
 * rank (a collective: the attention-zero rank launches it too); the layer before each hands it its
 * MoE all-reduce on every step inside the fused row cap, so such a step issues one launch a fused
 * layer fewer (two on the attention-zero rank, whose post and collapse it also is), and a wider
 * prefill issues the stock ops. Every layer's attention all-reduce goes the same way into the
 * ffn side's post + collapse + norm, on every rank: one more launch a layer fewer. */
TEST(ds41_ar_pcn3_fuses_at_three_ranks_where_tp4_does) {
    struct Pcn3 {
        explicit Pcn3(bool on) { deepseek41::ar_pcn3 = on; }
        ~Pcn3() { deepseek41::ar_pcn3 = true; }
    };
    const std::string fused = "ar_mhc_post_collapse_rmsnorm", plain = "mhc_post_collapse_rmsnorm";

    /* four ranks: where the fused op is declared, and that the three-rank choice changes nothing there */
    bool tp4[4] = {};
    uint64_t hash4[2] = {};
    for (int on = 0; on < 2; ++on) {
        Pcn3 p(on != 0);
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        mk.set("deepseek41.expert_count", "16");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        hash4[on] = graph_hash(b);
        const auto& m = *deepseek41::models[0];
        for (int l = 0; l < 4; ++l) {
            tp4[l] = m.layers[(size_t)l].ar_pcn_a != 0;
            const int64_t want_rows = (l + 1 < 4 && m.layers[(size_t)(l + 1)].ar_pcn_a) ? 32 : 0;
            CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows, want_rows);
        }
    }
    CHECK_EQ(hash4[0], hash4[1]);
    CHECK(!tp4[0] && tp4[1] && tp4[2] && tp4[3]);

    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            std::vector<std::string> stock_dec, stock_wide;
            int stock_ar = 0;
            {
                Pcn3 p(false);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_ar = count_issued(stock_dec, "all_reduce");
                CHECK_EQ(count_op(s.b, fused), 0);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            StepRun s(rank, world);   /* as declared outside tests: fused at three ranks */
            REQUIRE_EQ(s.rc, RAD_OK);
            CHECK(steps_ok(s.steps));
            if (world != 3) { CHECK_EQ(s.hash(), stock); continue; }
            CHECK(s.hash() != stock);
            const auto& m = *deepseek41::models[rank];
            int n_fused = 0, n_f = 0;
            for (int l = 0; l < 4; ++l) {
                const bool has = m.layers[(size_t)l].ar_pcn_a != 0;
                CHECK_EQ(has, tp4[l]);
                n_fused += has;
                CHECK(m.layers[(size_t)l].ar_pcn_f != 0);
                n_f += m.layers[(size_t)l].ar_pcn_f != 0;
                const bool hands = l + 1 < 4 && tp4[l + 1];
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out, hands);
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows,
                         (int64_t)(hands ? deepseek41::kArPcnMaxRows : 0));
            }
            /* the decode step and the 8-row prefill: inside the cap */
            for (const auto& c : s.steps) {
                const auto got = issued_ops(s.b, *c);
                CHECK_EQ(count_issued(got, fused), n_fused + n_f);
                if (c == s.steps[0]) {
                    CHECK_EQ(count_issued(got, "all_reduce"), stock_ar - n_fused - n_f);
                    /* pcn_a's plain form goes with ar_pcn_a (the attention-zero rank has none:
                     * its post and collapse go), pcn_f's with ar_pcn_f on every rank */
                    CHECK_EQ(count_issued(got, plain),
                             count_issued(stock_dec, plain) - (m.zero ? 0 : n_fused) - n_f);
                    for (const char* gone : { "mhc_post", "mhc_collapse" })
                        CHECK_EQ(count_issued(got, gone),
                                 count_issued(stock_dec, gone) - (m.zero ? n_fused : 0));
                    CHECK_EQ(got.size(),
                             stock_dec.size() - (size_t)(m.zero ? 2 : 1) * n_fused - (size_t)n_f);
                }
            }
            /* 40 rows: past the cap, so the MoE block reduces and the plain op runs, as stock */
            auto wide = kit(s.b, {}, { 40 }, 0);
            const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
            CHECK(steps_ok(ws));
            CHECK(issued_ops(s.b, *ws[0]) == stock_wide);
        }
    }
}

/* Over several ranks a one-token step row-shards each Engram projection (Model::e_cols): a rank
 * keeps the replicated weight and also declares its block of the (hc + 1) * D = 1280 output rows,
 * the blocks tile the width in rank order, and at one token the rank's GEMM writes its block before
 * one all_gather lays the blocks out as engram_kv's row: one op more than the replicated
 * projection (deepseek41::engram_split cleared). Wider steps, decode and prefill, issue the
 * replicated projection's ops, and no new kind of lint finding appears. Three ranks do not split
 * 1280 into whole 16-byte words: blocks of 432 (16s), the last rank's GEMM 416 columns of its
 * block, 16 columns nothing reads at the end of the row. One rank declares and issues the
 * replicated program. */
TEST(ds41_engram_projection_is_row_sharded_at_one_token_steps) {
    struct Split {
        explicit Split(bool on) { deepseek41::engram_split = on; }
        ~Split() { deepseek41::engram_split = true; }
    };
    /* StepRun's steps (two decode rows, an 8-row prefill), then a one-token step. */
    struct Run {
        StepRun s;
        std::unique_ptr<Kit> one;
        uint64_t hash = 0;
        Run(int rank, int world) : s(rank, world, true) {
            if (s.rc != RAD_OK) return;
            hash = s.hash();
            one = kit(s.b, { 1 }, {});
            for (auto& c : run_passes(s.b, deepseek41::step, { one.get() }, rank, world))
                s.steps.push_back(std::move(c));
        }
    };
    const int64_t E = 1280;
    for (int world : { 1, 2, 3 }) {
        int64_t next = 0;
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            int stock_gath = 0;
            std::set<std::string> stock_lint;
            std::vector<std::vector<std::string>> stock_ops;
            {
                Split off(false);
                Run r(rank, world);
                REQUIRE_EQ(r.s.rc, RAD_OK);
                CHECK(steps_ok(r.s.steps));
                CHECK_EQ(deepseek41::models[rank]->e_cols, (int64_t)0);
                stock = r.hash;
                stock_gath = count_op(r.s.b, "all_gather");
                stock_lint = r.s.lint();
                for (const auto& c : r.s.steps) stock_ops.push_back(issued_ops(r.s.b, *c));
            }
            Run r(rank, world);
            REQUIRE_EQ(r.s.rc, RAD_OK);
            CHECK(steps_ok(r.s.steps));
            const auto& m = *deepseek41::models[rank];
            const RecWeight* full = find_w(r.s.b, "blk.1.engram_kv.weight");
            REQUIRE(full != nullptr);
            CHECK_EQ(full->d.shape[0], E);
            CHECK_EQ(full->d.shard, (int)RAD_SHARD_NONE);
            const RecWeight* w = find_w(r.s.b, "blk.1.engram_kv_rows.weight");
            if (world == 1) {
                CHECK_EQ(m.e_cols, (int64_t)0);
                CHECK(w == nullptr);
                CHECK_EQ(r.hash, stock);
                continue;
            }
            const int64_t cols = world == 3 ? 432 : E / world;
            CHECK_EQ(m.e_cols, cols);
            CHECK_EQ(m.e_n, std::min(cols, E - rank * cols));
            REQUIRE(w != nullptr);
            CHECK(w->d.source && std::string(w->d.source) == "blk.1.engram_kv.weight");
            CHECK(find_map(r.s.b, "blk.1.engram_kv_rows.weight") == nullptr);
            CHECK_EQ(w->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(w->d.shape[0], m.e_n);
            if (w->span_set) {
                CHECK_EQ(w->span_lo, rank * cols);
                CHECK_EQ(w->span_hi, rank * cols + m.e_n);
            }
            CHECK_EQ(rank * cols, next);
            next += m.e_n;
            const RecBuf* kv = find_b(r.s.b, "engram_kv");
            REQUIRE(kv != nullptr);
            CHECK_EQ(kv->d.shape[1], world * cols);
            CHECK_EQ(count_op(r.s.b, "all_gather"), stock_gath + 1);
            REQUIRE_EQ(r.s.steps.size(), stock_ops.size());
            for (size_t i = 0; i < r.s.steps.size(); ++i) {
                const auto got = issued_ops(r.s.b, *r.s.steps[i]);
                const int more = i + 1 == r.s.steps.size() ? 1 : 0;
                CHECK_EQ(count_issued(got, "all_gather"), count_issued(stock_ops[i], "all_gather") + more);
                CHECK_EQ(got.size(), stock_ops[i].size() + (size_t)more);
            }
            CHECK_EQ(new_lint(r.s.lint(), stock_lint), (size_t)0);
        }
        if (world > 1) CHECK_EQ(next, E);
    }
}

/* The step's trims, both on: against the untrimmed program (step_trims 0), every rank of one and
 * of three declares and issues only each trim's own changes. kTrimOnes fills the shared arm's ones
 * plane once a step, so a step issues a fill a layer fewer and one more. kTrimRouteTable declares
 * the routing table, a persistent [layers, experts] i32 buffer the routers write by row, and issues
 * what the untrimmed program does. Neither adds a kind of lint finding, alone or together. */
TEST(ds41_step_trims_are_on_and_each_changes_only_its_own_ops) {
    struct Trims {
        explicit Trims(int t) { deepseek41::step_trims = t; }
        ~Trims() { deepseek41::step_trims = deepseek41::kTrimRouteTable | deepseek41::kTrimOnes; }
    };
    const auto no_fill = [](std::vector<std::string> v) {
        v.erase(std::remove(v.begin(), v.end(), std::string("fill")), v.end());
        return v;
    };
    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            size_t stock_routed = 0;
            std::vector<std::string> stock_dec, stock_wide;
            std::set<std::string> stock_lint;
            {
                Trims t(0);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_lint = s.lint();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_routed = s.steps[0]->routed_layers.size();
                CHECK_EQ(stock_routed, (size_t)4);
                CHECK_EQ(s.b.route_table, (rad_buf)0);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            {
                StepRun s(rank, world);   /* as declared outside tests: both trims */
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK_EQ(deepseek41::models[rank]->trim, deepseek41::kTrimRouteTable | deepseek41::kTrimOnes);
                CHECK(s.hash() != stock);
            }
            for (int bits : { 2, 4, 6 }) {
                Trims t(bits);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                CHECK(s.hash() != stock);
                CHECK_EQ(new_lint(s.lint(), stock_lint), (size_t)0);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.g.n_ff > 0);   /* every rank of this model holds shared width */
                const auto got = issued_ops(s.b, *s.steps[0]);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                const auto got_wide = issued_ops(s.b, *ws[0]);

                /* bit 4: four layers' fills become one */
                const int fewer = (bits & 4) ? 4 - 1 : 0;
                CHECK_EQ((m.shared_one != 0), (bits & 4) != 0);
                CHECK_EQ(count_issued(got, "fill"), count_issued(stock_dec, "fill") - fewer);
                CHECK_EQ(got.size(), stock_dec.size() - (size_t)fewer);
                CHECK_EQ(got_wide.size(), stock_wide.size() - (size_t)fewer);

                /* bit 2: the table, and every layer still reports */
                CHECK_EQ(s.b.route_table != 0, (bits & 2) != 0);
                CHECK_EQ(m.mw.ecnt_pitch, (int64_t)((bits & 2) ? 12 : 0));
                if (bits & 2) {
                    CHECK_EQ(s.b.route_table, m.mw.ecnt);
                    const RadBufDecl& d = s.b.bufs[s.b.route_table - 1].d;
                    CHECK_EQ((int)d.kind, (int)RAD_BUF_PERSIST);
                    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
                    CHECK_EQ(d.rank, (uint32_t)2);
                    CHECK_EQ(d.shape[0], (int64_t)4);
                    CHECK_EQ(d.shape[1], (int64_t)12);
                }
                CHECK_EQ(s.steps[0]->routed_layers.size(), stock_routed);

                /* the untrimmed program's other ops, in its order */
                CHECK(no_fill(got_wide) == no_fill(stock_wide));
                CHECK(no_fill(got) == no_fill(stock_dec));
            }
        }
    }
}

/* A decode step issues the fused window-key op (kv_f: the window key's norm, rope and round trip)
 * right behind the query's second projection (q_b) on every attention layer, so it runs under
 * that GEMV. Beside the query norm it was ordered ahead of q_b, which waits for every dispatch in
 * flight, and held it up. Checked on every rank of one and of three. */
TEST(ds41_fused_window_key_op_is_issued_right_behind_q_b_so_it_runs_under_that_gemv) {
    for (int world : { 1, 3 }) {
        int seen = 0;
        for (int rank = 0; rank < world; ++rank) {
            StepRun s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            const auto& is = s.steps[0]->issues;
            for (const auto& L : deepseek41::models[rank]->layers) {
                if (!L.kv_f) continue;
                for (size_t i = 0; i < is.size(); ++i) {
                    if (is[i].op != L.kv_f) continue;
                    REQUIRE(i > 0);
                    CHECK_EQ(is[i - 1].op, L.q_b);
                    ++seen;
                }
            }
        }
        CHECK(seen > 0);
    }
}

/* The HF vision checkpoint stores vision.patch_embed.proj.weight at 3*14*14 = 588 columns, while
 * gemm_nt_bias requires 8-aligned K = 592. v.patch.weight must declare a RAD_MAP_PAD name map along
 * dim 1 to patch_dim so rad-convert zero-pads the 4 tail columns automatically. */
TEST(ds41_vision_patch_weight_declares_column_pad_to_multiple_of_eight) {
    Ds41Meta dm(2);
    const std::pair<const char*, const char*> vkv[] = {
        { "vision_config.hidden_size", "1024" },
        { "vision_config.num_attention_heads", "16" },
        { "vision_config.intermediate_size", "2816" },
        { "vision_config.num_hidden_layers", "2" },
        { "vision_config.patch_size", "14" },
        { "vision_config.downsample_ratio", "3" },
        { "vision_config.rope_theta", "10000" },
    };
    for (const auto& e : vkv) { dm.k.push_back(e.first); dm.v.push_back(e.second); }
    dm.kp.clear();
    dm.vp.clear();
    for (size_t i = 0; i < dm.k.size(); ++i) {
        dm.kp.push_back(dm.k[i].c_str());
        dm.vp.push_back(dm.v[i].c_str());
    }
    dm.meta.n_kv = (int)dm.kp.size();
    dm.meta.kv_key = dm.kp.data();
    dm.meta.kv_val = dm.vp.data();

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_enc_patches = 81;
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);

    const RecMap* patch_map = nullptr;
    for (const auto& mp : b.maps) {
        if (mp.declared == "v.patch.weight") patch_map = &mp;
    }
    REQUIRE(patch_map != nullptr);
    CHECK_EQ(patch_map->mode, (int)RAD_MAP_PAD);
    REQUIRE_EQ(patch_map->src.size(), (size_t)1);
    CHECK_EQ(patch_map->src[0], std::string("vision.patch_embed.proj.weight"));
    CHECK_EQ(patch_map->concat_dim, 1);
    CHECK_EQ(patch_map->src_rows[0], (int64_t)592);

    const RecWeight* patch_w = nullptr;
    for (const auto& w : b.weights) {
        if (w.name == "v.patch.weight") patch_w = &w;
    }
    REQUIRE(patch_w != nullptr);
    CHECK_EQ(patch_w->d.rank, (uint32_t)2);
    CHECK_EQ(patch_w->d.shape[0], (int64_t)1024);
    CHECK_EQ(patch_w->d.shape[1], (int64_t)592);
}

/* ==================================================================== the head's stored encoding */
namespace {

RadEncoding ds41_head_iq8r() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* One launch of an IQ8R head's op as the step issued it: `n` rows, and the offset and row count of the
 * operands that carry the rows (the activation in, the bf16 out, or the f32 logits out). */
struct HeadLaunch {
    std::string op;
    int64_t n = 0;
    long long off_in = 0, off_out = 0;
    int64_t rows_in = 0, rows_out = 0;
};

struct HeadDecl {
    int rc = RAD_OK;
    RadBuilder b;
    uint64_t graph = 0;
    int logits_gemm = 0, head_q = 0, head_quant = 0, head_cast = 0, issued_head_q = 0;
    int issued_quant = 0, issued_cast = 0, issued_logits_gemm = 0;
    bool head_bufs = false;
    long long max_head_m = 0;               /* the widest M any IQ8R head op declares */
    int head_ops = 0, head_ops_over_cap = 0;   /* IQ8R head ops declared, and those declaring M past 64 */
    std::vector<HeadLaunch> trunk, drafter;   /* the head launches of the trunk step / the drafter's query pass */
};

long long pint(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return p.ival;
    return -1;
}
long long pmax(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return p.kind == RAD_P_RANGE ? p.ihi : p.ival;
    return -1;
}

bool is_head_op(const RecOp& o) {
    return (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) ||
           (o.op == "had_quant_act_i8g" && pint(o, "group") == 256) ||
           (o.op == "cast" && pint(o, "n") == 1200);
}

/* The head launches in a step's issue list: the in/out operands are the activation in and the output
 * written, by op (quantiser: opd 0 -> opd 1; gemm: opd 0 -> opd 4; cast: opd 0 -> opd 1). */
std::vector<HeadLaunch> head_launches(const RadBuilder& b, const RadCtx& step) {
    std::vector<HeadLaunch> out;
    for (const auto& is : step.issues) {
        const RecOp* ro = b.op_of(is.op);
        if (!ro || !is_head_op(*ro)) continue;
        HeadLaunch h;
        h.op = ro->op;
        h.n = is.n;
        const size_t o = ro->op == "gemm_nt_q" ? 4 : 1;
        if (is.opd.size() <= o) continue;
        h.off_in = is.opd[0].offset;
        h.rows_in = is.opd[0].rows;
        h.off_out = is.opd[o].offset;
        h.rows_out = is.opd[o].rows;
        out.push_back(h);
    }
    return out;
}

/* A declare with the drafter on (so the trunk's and the drafter's heads both declare) and `head`
 * as output.weight's stored encoding (none: the bf16 table), then one decode step of `seqs`
 * sequences each of one row (`dq_len` 1) or a verify of block + 1. `block` is the drafter's block and
 * max_spec (16-seq block-5: 5, 16 seqs, so 96 trunk and 80 drafter logit rows). `drafter_pass` also runs
 * the drafter's context and query passes (every sequence one block, all `block` rows sampled). */
std::unique_ptr<HeadDecl> declare_head(const RadEncoding* head, int seqs = 2, int block = 3,
                                       int max_tok = 64, int dq_len = 1, bool drafter_pass = false) {
    auto r = std::make_unique<HeadDecl>();
    Ds41Meta dm(2, false, true, 3, false, block);
    MetaKV mk(dm.meta);
    RadBuilder& b = r->b;
    b.kv_block = 2;
    ds41_encs(b);
    if (head) b.encs.push_back({ "output.weight", *head });
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = max_tok;
    c.max_seqs = seqs;
    c.max_spec = block;
    c.draft_coupling = 1;
    const std::string err = stderr_of([&] { r->rc = deepseek41::declare(&b, mk.meta(), &c); });
    if (r->rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return r; }
    r->graph = graph_hash(b);
    r->head_bufs = find_b(b, "head_q8") || find_b(b, "head_s8") || find_b(b, "head_bf16");
    for (const RecOp& o : b.ops) {
        if (o.op == "logits_gemm" || o.op == "logits_gemm_ggml") ++r->logits_gemm;
        if (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) ++r->head_q;
        if (o.op == "had_quant_act_i8g" && pint(o, "group") == 256) ++r->head_quant;
        if (o.op == "cast" && pint(o, "n") == 1200) ++r->head_cast;
        if (is_head_op(o)) {
            r->max_head_m = std::max(r->max_head_m, pmax(o, "M"));
            ++r->head_ops;
            if (pmax(o, "M") > 64) ++r->head_ops_over_cap;
        }
    }
    auto dec = kit(b, std::vector<int>((size_t)seqs, dq_len), {});
    std::vector<std::unique_ptr<Kit>> extra;
    std::vector<const Kit*> passes = { dec.get() };
    if (drafter_pass) {
        extra.push_back(context_pass(b, *dec));
        extra.push_back(query_pass(b, seqs, block, block));
        for (auto& k : extra) passes.push_back(k.get());
    }
    const auto steps = run_passes(b, deepseek41::step, passes, 0, 1);
    for (const auto& is : steps[0]->issues) {
        const RecOp* ro = b.op_of(is.op);
        if (!ro) continue;
        if (ro->op == "gemm_nt_q" && pint(*ro, "group") == 256 && pint(*ro, "N") == 1200)
            ++r->issued_head_q;
        if (ro->op == "had_quant_act_i8g" && pint(*ro, "group") == 256) ++r->issued_quant;
        if (ro->op == "cast" && pint(*ro, "n") == 1200) ++r->issued_cast;
        if (ro->op == "logits_gemm" || ro->op == "logits_gemm_ggml") ++r->issued_logits_gemm;
    }
    r->trunk = head_launches(b, *steps[0]);
    if (drafter_pass) r->drafter = head_launches(b, *steps.back());
    return r;
}

}  // namespace

/* A head stored any way but IQ8R declares the ops it always did (logits_gemm in the trunk and the
 * drafter, nothing of the IQ8R head's buffers); an IQ8R head replaces both with the wide int8 pair,
 * gemm_nt_q at i8a8h and a cast to the f32 logits, as ernie55's head is read. */
TEST(ds41_iq8r_head_declares_the_i8a8h_gemm_and_other_heads_declare_as_before) {
    const auto plain = declare_head(nullptr);
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const auto i8 = declare_head(&i8h);
    const RadEncoding iq8r = ds41_head_iq8r();
    const auto q = declare_head(&iq8r);
    REQUIRE_EQ(plain->rc, RAD_OK);
    REQUIRE_EQ(i8->rc, RAD_OK);
    REQUIRE_EQ(q->rc, RAD_OK);

    /* bf16 and plain-int8-rotated heads: the same op names in the same order, no iq8r buffer. */
    CHECK(op_names(plain->b) == op_names(i8->b));
    CHECK_EQ(plain->logits_gemm, 2);
    CHECK_EQ(i8->logits_gemm, 2);
    for (const HeadDecl* h : { plain.get(), i8.get() }) {
        CHECK(!h->head_bufs);
        CHECK_EQ(h->head_q, 0);
        CHECK_EQ(h->head_quant, 0);
        CHECK_EQ(h->head_cast, 0);
        CHECK_EQ(h->issued_head_q, 0);
        CHECK_EQ(h->issued_quant, 0);
        CHECK_EQ(h->issued_cast, 0);
        CHECK_EQ(h->issued_logits_gemm, 1);   /* a decode step issues the trunk's head */
    }
    CHECK(plain->graph != 0ULL);
    CHECK(i8->graph != 0ULL);
    CHECK(plain->graph != q->graph);
    CHECK(i8->graph != q->graph);
    std::fprintf(stderr, "ds41 head graph hash: bf16 %016llx i8 %016llx iq8r %016llx\n",
                 (unsigned long long)plain->graph, (unsigned long long)i8->graph,
                 (unsigned long long)q->graph);

    /* IQ8R: the trunk's and the drafter's heads are both the quantiser, i8a8h GEMM and cast. */
    CHECK(q->head_bufs);
    CHECK_EQ(q->logits_gemm, 0);
    CHECK_EQ(q->head_q, 2);
    CHECK_EQ(q->head_quant, 2);
    CHECK_EQ(q->head_cast, 2);
    /* a decode step issues the trunk's head whole: quantiser, i8a8h gemm, cast, and no logits_gemm */
    CHECK_EQ(q->issued_head_q, 1);
    CHECK_EQ(q->issued_quant, 1);
    CHECK_EQ(q->issued_cast, 1);
    CHECK_EQ(q->issued_logits_gemm, 0);
    for (const RecOp& o : q->b.ops)
        if (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) {
            CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
            CHECK_EQ(pint(o, "K"), 256);
            CHECK_EQ((int)o.w.size(), 2);
        }
}

/* An IQ8R head's rows past 64 have no device kernel (libr4d serves group 256 at M <= 64, or any M at
 * N % 128 only, and the shard's N is 32,320 at TP4), so the head's quantiser, GEMM and cast are
 * declared at M <= 64 and a step of more rows issues them in slices of at most 64. 16-seq block-5 (16 seqs,
 * block 5) is 96 trunk logit rows and 80 drafter rows; a step of 64 or fewer issues each op once, on
 * rows [0, n), as before. What this test shows is the declared M and the operands each launch was
 * issued with; that each slice's kernel writes the rows where these operands say is a device fact no
 * host test reaches (the card plan's u1-smoke checks coherent output at 16-seq block-5). */
TEST(ds41_iq8r_head_declares_and_issues_at_most_64_rows_a_launch) {
    const RadEncoding iq8r = ds41_head_iq8r();
    constexpr long long D = 256, V = 1200, S = D / 256;   /* n_embd, this rank's vocab, scale groups a row */

    /* 16-seq block-5: 16 seqs x (5 + 1) = 96 trunk rows, 16 x 5 = 80 drafter rows. */
    const auto big = declare_head(&iq8r, 16, 5, 256, 6, true);
    REQUIRE_EQ(big->rc, RAD_OK);
    CHECK_EQ(big->head_quant, 2);
    CHECK_EQ(big->head_q, 2);
    CHECK_EQ(big->head_cast, 2);
    /* unsliced, the trunk's three ops declare M 1..96 and the drafter's three M 1..80, a band libr4d
     * has no row for; sliced, all six declare M 1..64 */
    CHECK_EQ(big->head_ops, 6);
    CHECK_EQ(big->head_ops_over_cap, 0);
    CHECK_EQ(big->max_head_m, 64LL);
    /* a trunk step of 96 rows: two launches of each op, 64 rows then 32, at the matching offsets */
    REQUIRE_EQ((int)big->trunk.size(), 6);
    for (int slice = 0; slice < 2; ++slice) {
        const long long first = slice * 64, n = slice == 0 ? 64 : 32;
        const HeadLaunch& qa = big->trunk[(size_t)slice * 3];
        const HeadLaunch& gm = big->trunk[(size_t)slice * 3 + 1];
        const HeadLaunch& ct = big->trunk[(size_t)slice * 3 + 2];
        CHECK_EQ(qa.op, std::string("had_quant_act_i8g"));
        CHECK_EQ(gm.op, std::string("gemm_nt_q"));
        CHECK_EQ(ct.op, std::string("cast"));
        CHECK_EQ(qa.n, n);
        CHECK_EQ(gm.n, n);
        CHECK_EQ(ct.n, n);
        CHECK_EQ(qa.off_in, first * D);       /* logit_input rows [first, first + n) */
        CHECK_EQ(qa.rows_in, n);
        CHECK_EQ(qa.off_out, first * D);      /* head_q8 */
        CHECK_EQ(gm.off_in, first * D);       /* head_q8 */
        CHECK_EQ(gm.off_out, first * V);      /* head_bf16 */
        CHECK_EQ(gm.rows_out, n);
        CHECK_EQ(ct.off_in, first * V);       /* head_bf16 */
        CHECK_EQ(ct.off_out, first * V);      /* logits */
        CHECK_EQ(ct.rows_out, n);
    }
    /* the drafter's query pass: 80 rows, 64 then 16 */
    REQUIRE_EQ((int)big->drafter.size(), 6);
    for (int slice = 0; slice < 2; ++slice) {
        const long long first = slice * 64, n = slice == 0 ? 64 : 16;
        for (int k = 0; k < 3; ++k) CHECK_EQ(big->drafter[(size_t)slice * 3 + (size_t)k].n, n);
        CHECK_EQ(big->drafter[(size_t)slice * 3 + 1].off_out, first * V);
        CHECK_EQ(big->drafter[(size_t)slice * 3 + 2].off_out, first * V);
    }

    /* 48 rows (8 seqs x 6; drafter 8 x 5 = 40), and exactly 64 (16 seqs x 4; drafter 48): no extra
     * launch, one of each on the whole buffers (offset 0, the rows the step has) as before. */
    for (int seqs : { 8, 16 }) {
        const int block = seqs == 8 ? 5 : 3;
        const auto h = declare_head(&iq8r, seqs, block, 256, block + 1, true);
        REQUIRE_EQ(h->rc, RAD_OK);
        const long long rows = (long long)seqs * (block + 1), drows = (long long)seqs * block;
        CHECK_EQ(h->head_ops, 6);
        CHECK_EQ(h->head_ops_over_cap, 0);
        CHECK_EQ(h->max_head_m, (long long)std::min<long long>(rows, 64));
        CHECK_EQ(h->issued_quant, 1);
        CHECK_EQ(h->issued_head_q, 1);
        CHECK_EQ(h->issued_cast, 1);
        REQUIRE_EQ((int)h->trunk.size(), 3);
        REQUIRE_EQ((int)h->drafter.size(), 3);
        for (int k = 0; k < 3; ++k) {
            CHECK_EQ(h->trunk[(size_t)k].n, rows);
            CHECK_EQ(h->trunk[(size_t)k].off_in, 0LL);
            CHECK_EQ(h->trunk[(size_t)k].off_out, 0LL);
            CHECK_EQ(h->drafter[(size_t)k].n, drows);
            CHECK_EQ(h->drafter[(size_t)k].off_in, 0LL);
            CHECK_EQ(h->drafter[(size_t)k].off_out, 0LL);
        }
        CHECK_EQ(h->trunk[0].rows_in, rows);
        CHECK_EQ(h->trunk[2].rows_out, rows);
    }
    (void)S;
}

/* Under --draft-suffix on --draft-suffix-max 16, max_spec widens to 16 while DSpark's trained
 * block stays 5: declare() accepts max_spec >= block, declares RadDrafterDecl at depth=5/block=5,
 * sizes trunk verify/context rings for 1 + 16 = 17 rows per sequence, and refuses max_spec < 5. */
TEST(ds41_dspark_declares_and_steps_inside_a_16_token_suffix_verify_window) {
    Ds41Meta dm(2, false, true, 3, false, /*block=*/5);
    MetaKV mk(dm.meta);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    b.encs.push_back({ "output.weight", ds41_head_iq8r() });
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 256;
    c.max_seqs = 4;
    c.max_spec = 4;   /* below dspark.block_size=5: still refused */
    c.draft_coupling = 1;
    {
        RadBuilder bad;
        bad.kv_block = 2;
        ds41_encs(bad);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = deepseek41::declare(&bad, mk.meta(), &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }

    c.max_spec = 16;   /* --draft-suffix-max 16 verify window */
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &c); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);
    CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, (int64_t)5);
    const auto& m = *deepseek41::models[0];
    CHECK_EQ(m.g.max_spec, (int64_t)16);
    CHECK_EQ(m.g.max_logit_rows, (int64_t)68);   /* 4 seqs * (16 + 1) */
    CHECK_EQ(m.dsp.Q, (int64_t)20);              /* 4 seqs * 5 query block */

    /* A 17-row suffix verify step followed by its 17-row context pass and 5-row query pass. */
    auto ver = kit(b, { 17 }, {}, 17);
    auto dctx = context_pass(b, *ver);
    auto dqry = query_pass(b, 1, 5, 5);
    const auto steps = run_passes(b, deepseek41::step, { ver.get(), dctx.get(), dqry.get() }, 0, 1);
    CHECK(steps_ok(steps));
}

