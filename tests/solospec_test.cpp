/* solospec_test.cpp -- Unit and host-kernel tests for NVIDIA SoloSpec (ABI 53):
 * config/discovery (6 families), LoRA prefix/slice/fwht128, all 11 libref ops, LiteTree A/B/Stock. */
#include "rad_test.h"
#include "lora_fixture.h"
#include "plugin_loader.h"
#include "solospec_fixture.h"

#include "build/rad_build.h"
#include "lora/lora.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "solospec/config.h"
#include "solospec/litetree.h"

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

using namespace rad;
namespace AR = rad::arch;
using namespace ss_test;

namespace {

KernelPlugin& ref_plug() {
    static KernelPlugin kp;
    static bool done = false;
    if (!done) { done = kp.open_named("libref", false); }
    return kp;
}

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> dims) {
    RadTensor t{}; t.data = data; t.dtype = dt; t.rank = (uint32_t)dims.size();
    int i = 0; for (int64_t d : dims) t.shape[i++] = d;
    rad_tensor_pack(&t);
    return t;
}
RadTensor T(std::vector<float>& v, std::initializer_list<int64_t> d)   { return mk_t(v.data(), RAD_F32, d); }
RadTensor T(std::vector<int32_t>& v, std::initializer_list<int64_t> d) { return mk_t(v.data(), RAD_I32, d); }
RadTensor T(std::vector<int64_t>& v, std::initializer_list<int64_t> d) { return mk_t(v.data(), RAD_I64, d); }

int run_ref(const char* op, std::vector<RadTensor> ts, std::vector<RadParam> ps) {
    const RadKernelInfo* k = ref_plug().find_if([op](const RadKernelInfo* r) {
        return r->op && std::strcmp(r->op, op) == 0 && r->launch;
    });
    if (!k) return RAD_E_NOKERNEL;
    RadArgs a{ ts.data(), (int)ts.size(), ps.data(), (int)ps.size() };
    return k->launch(&a, nullptr);
}

void fill_u(std::vector<float>& v, tiny::Rng& rng, float amp = 1.0f, float c = 0.0f) {
    for (float& x : v) x = c + rng.uniform() * amp;
}
void check_close(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-6f) {
    REQUIRE_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) CHECK(std::fabs(a[i] - b[i]) < tol);
}
RadModelMeta mk_meta(int64_t nl, int64_t ne, int64_t nv, int64_t nexp = 0, int64_t tk = 0) {
    RadModelMeta m{}; m.n_layers = nl; m.n_embd = ne; m.n_vocab = nv; m.n_expert = nexp; m.n_expert_used = tk; return m;
}

}  /* namespace */

/* ================================================================== 1. Config & discovery */
TEST(solospec_config_covers_all_six_families_regex_targets_and_litetree_discovery) {
    tiny::TempDir td("solospec-cfg"); REQUIRE(td.ok());
    std::string err;

    /* (a) Qwen3.8 dense + litetree/head.safetensors */
    {
        const std::string dir = mk_dir(td.path, "q38"), lt = mk_dir(dir, "litetree");
        REQUIRE(write_adapter(dir, lora_cfg({"o_proj","out_proj"}, 128, 256), {
            {"base_model.model.model.language_model.layers.0.linear_attn.out_proj",{16,16}},
            {"base_model.model.model.language_model.layers.1.self_attn.o_proj",{16,16}} }, 128));
        REQUIRE(write_lt_a(lt + "/head.safetensors", 16, 16, 8, 4, 16, 7, 4));
        solospec::UserOpts u; u.adapter_dir = dir; solospec::Config out;
        REQUIRE_EQ(solospec::load_config(u, mk_meta(64, 16, 248320), "qwen35", nullptr, true, &out, &err), RAD_OK);
        CHECK(out.enabled && out.use_tree && out.tree_head_path.find("litetree/head.safetensors") != std::string::npos);
        CHECK_EQ(out.mask_token_id, 248063); CHECK_EQ(out.block_size, 8); CHECK_EQ(out.tree_k, 4);
        CHECK_EQ(out.lora_rank, 128); CHECK_EQ(out.moe_mode, (int)RAD_SOLOSPEC_MOE_NORMAL);
        CHECK(out.lora_targets.count("o_proj") && out.lora_targets.count("out_proj"));
    }
    /* (b) Qwen4-35B-A3B: regex target_modules + solospec_config.json + Schema B */
    {
        const std::string dir = mk_dir(td.path, "q4"), lt = mk_dir(dir, "litetree");
        Json ss = { {"block_size",16}, {"mask_token_id",248063}, {"moe_routing","shared"}, {"moe_top_k",8}, {"litetree_nodes",12} };
        REQUIRE(write_adapter(dir, lora_cfg(".*layers\\.[0-9]+\\.(self_attn\\.(q|k|v|o)_proj|linear_attn\\.(in_proj_qkv|out_proj))$", 128, 256), {
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv",{32,16}},
            {"base_model.model.model.layers.0.linear_attn.out_proj",{16,16}},
            {"base_model.model.model.layers.1.self_attn.q_proj",{16,16}},
            {"base_model.model.model.layers.1.self_attn.o_proj",{16,16}} }, 128, 0.25f, 19, &ss));
        REQUIRE(write_lt_b(lt + "/head.safetensors", 16, 16, 8, 4, 16, 15));
        solospec::UserOpts u; u.adapter_dir = dir; solospec::Config out;
        REQUIRE_EQ(solospec::load_config(u, mk_meta(40, 16, 248320, 128, 8), "qwen4exp", nullptr, true, &out, &err), RAD_OK);
        CHECK_EQ(out.block_size, 16); CHECK_EQ(out.mask_token_id, 248063);
        CHECK_EQ(out.moe_mode, (int)RAD_SOLOSPEC_MOE_SHARED); CHECK_EQ(out.moe_topk, 8); CHECK_EQ(out.tree_nodes, 12);
        CHECK(out.moe_row_weights.size() == 16 && out.moe_row_weights[0] == 0.0f && out.moe_row_weights[1] > out.moe_row_weights[15]);
        for (const char* k : { "in_proj_qkv", "out_proj", "q_proj", "o_proj" }) CHECK(out.lora_targets.count(k));
    }
    /* (c) Nemotron-3.5-Lightning: skip_layers, shared MoE, reserved, weight_power, tree_head/ */
    {
        const std::string dir = mk_dir(td.path, "nemo"), th = mk_dir(dir, "tree_head");
        Json ss = { {"block_size",8}, {"mask_token_id",18}, {"skip_layers",{11,2,11,5}}, {"moe_routing","shared"},
                    {"moe_top_k",6}, {"moe_shared_row_weights",{1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3}},
                    {"moe_shared_reserved",{{0,2},{1,1}}}, {"moe_shared_weight_power",0.8} };
        REQUIRE(write_adapter(dir, lora_cfg(".*mixer\\.(q|k|v|o|in|out)_proj$", 512, 1024), {
            {"base_model.model.backbone.layers.0.mixer.in_proj",{32,16}},
            {"base_model.model.backbone.layers.0.mixer.out_proj",{16,16}},
            {"base_model.model.backbone.layers.5.mixer.q_proj",{16,16}} }, 16, 0.25f, 23, &ss));
        REQUIRE(write_lt_a(th + "/model.safetensors", 16, 16, 8, 4, 16, 7, 4));
        solospec::UserOpts u; u.adapter_dir = dir; solospec::Config out;
        REQUIRE_EQ(solospec::load_config(u, mk_meta(52, 16, 131072, 128, 6), "nemotronh", nullptr, true, &out, &err), RAD_OK);
        CHECK_EQ(out.block_size, 8); CHECK_EQ(out.mask_token_id, 18); CHECK_EQ(out.moe_mode, (int)RAD_SOLOSPEC_MOE_SHARED);
        CHECK(std::fabs(out.moe_power - 0.8f) < 1e-6f && out.skip_layers == std::vector<int>({2, 5, 11}));
        CHECK_EQ(out.skip_layers_str, std::string("2 5 11"));
        CHECK(out.moe_reserved.size() == 2 && out.moe_reserved[0] == std::make_pair(0, 2) && out.moe_reserved[1] == std::make_pair(1, 1));
        CHECK(out.use_tree && out.tree_head_path.find("tree_head/model.safetensors") != std::string::npos);
    }
    /* (d) DiffusionGemma / Gemma-4-26B-A4B */
    {
        const std::string dir = mk_dir(td.path, "g4");
        Json ss = { {"block_size",16}, {"draft_moe_topk",4} };
        REQUIRE(write_adapter(dir, lora_cfg(".*self_attn\\.(q|k|v|o)_proj$", 512, 512), {
            {"base_model.model.model.decoder.layers.0.self_attn.q_proj",{16,16}},
            {"base_model.model.model.decoder.layers.0.self_attn.o_proj",{16,16}} }, 16, 0.25f, 29, &ss));
        solospec::UserOpts u; u.adapter_dir = dir; u.tree_mode = "off"; solospec::Config out;
        REQUIRE_EQ(solospec::load_config(u, mk_meta(30, 16, 262144, 128, 8), "gemma4", nullptr, true, &out, &err), RAD_OK);
        CHECK_EQ(out.mask_token_id, 4); CHECK_EQ(out.block_size, 16);
        CHECK_EQ(out.moe_mode, (int)RAD_SOLOSPEC_MOE_TOPK); CHECK_EQ(out.moe_topk, 4);
        CHECK(out.moe_row_weights == std::vector<float>({1.0f}) && !out.use_tree);
    }
    /* (e) Refusals + Qwen3 stock tree */
    {
        const RadModelMeta fm = mk_meta(4, 16, 320);
        solospec::Config out; solospec::UserOpts u; u.adapter_dir = td.path + "/nope";
        CHECK(solospec::load_config(u, fm, "qwen3", nullptr, true, &out, &err) < 0);
        for (auto [tag, ek, ev] : std::vector<std::tuple<const char*, const char*, Json>>{
                {"bad_dora","use_dora",true}, {"bad_bias","bias","all"} }) {
            const std::string bd = mk_dir(td.path, tag);
            Json cfg = lora_cfg({"q_proj"}, 8, 16); cfg[ek] = ev;
            REQUIRE(write_adapter(bd, cfg, { {"base_model.model.model.layers.0.self_attn.q_proj",{16,16}} }, 8));
            u.adapter_dir = bd; u.mask_token = 10;
            CHECK(solospec::load_config(u, fm, "qwen3", nullptr, true, &out, &err) < 0);
        }
        const std::string okd = mk_dir(td.path, "q3_ok");
        REQUIRE(write_adapter(okd, lora_cfg({"q_proj"}, 8, 16), { {"base_model.model.model.layers.0.self_attn.q_proj",{16,16}} }, 8));
        u.adapter_dir = okd; u.mask_token = 10; u.tree_mode = "on";
        CHECK(solospec::load_config(u, fm, "qwen3", nullptr, false, &out, &err) < 0);
        REQUIRE_EQ(solospec::load_config(u, fm, "qwen3", nullptr, true, &out, &err), RAD_OK);
        CHECK(out.use_tree && out.tree_head_path.empty());
        /* Regressions: carry_k override (8 vs JSON 4), skip_layers on non-nemotronh, moe_topk > 64, K > 20 discovery */
        const std::string regd = mk_dir(td.path, "reg_cfg"), reglt = mk_dir(regd, "litetree");
        Json rss = { {"carry_topk",4}, {"block_size",8}, {"mask_token_id",10} };
        REQUIRE(write_adapter(regd, lora_cfg({"q_proj"}, 8, 16), { {"base_model.model.model.layers.0.self_attn.q_proj",{16,16}} }, 8, 0.25f, 37, &rss));
        REQUIRE(write_lt_a(reglt + "/head.safetensors", 16, 16, 8, 4, 16, 7, 24));
        solospec::UserOpts ur; ur.adapter_dir = regd;
        REQUIRE_EQ(solospec::load_config(ur, fm, "qwen3", nullptr, true, &out, &err), RAD_OK);
        CHECK_EQ(out.carry_k, 4); CHECK_EQ(out.tree_k, 24);
        ur.carry_k = 8;
        REQUIRE_EQ(solospec::load_config(ur, fm, "qwen3", nullptr, true, &out, &err), RAD_OK);
        CHECK_EQ(out.carry_k, 8);
        Json bad_skip = rss; bad_skip["skip_layers"] = {0};
        REQUIRE(tiny::write_text(regd + "/solospec_config.json", bad_skip.dump(2)));
        CHECK_EQ(solospec::load_config(ur, fm, "qwen35", nullptr, true, &out, &err), RAD_E_UNSUPPORTED);
        Json bad_mk = rss; bad_mk["moe_routing"] = "shared"; bad_mk["moe_top_k"] = 70;
        REQUIRE(tiny::write_text(regd + "/solospec_config.json", bad_mk.dump(2)));
        CHECK_EQ(solospec::load_config(ur, mk_meta(4, 16, 320, 128, 8), "qwen4exp", nullptr, true, &out, &err), RAD_E_INVAL);
        /* Regressions: r > 4096, empty/trailing-dot skip_layers, unknown moe_routing, float overflow/underflow */
        for (const char* bad_sl : { "", "layers." }) {
            Json bsl = rss; bsl["skip_layers"] = { bad_sl };
            REQUIRE(tiny::write_text(regd + "/solospec_config.json", bsl.dump(2)));
            CHECK_EQ(solospec::load_config(ur, mk_meta(4, 16, 320, 128, 8), "nemotronh", nullptr, true, &out, &err), RAD_E_INVAL);
        }
        Json bmr = rss; bmr["moe_routing"] = "bogus";
        REQUIRE(tiny::write_text(regd + "/solospec_config.json", bmr.dump(2)));
        CHECK_EQ(solospec::load_config(ur, mk_meta(4, 16, 320, 128, 8), "qwen4exp", nullptr, true, &out, &err), RAD_E_INVAL);
        for (double bp : { 1e300, 1e-300 }) {
            Json bpw = rss; bpw["moe_routing"] = "shared"; bpw["moe_shared_weight_power"] = bp;
            REQUIRE(tiny::write_text(regd + "/solospec_config.json", bpw.dump(2)));
            CHECK_EQ(solospec::load_config(ur, mk_meta(4, 16, 320, 128, 8), "qwen4exp", nullptr, true, &out, &err), RAD_E_INVAL);
        }
        Json brw = rss; brw["moe_routing"] = "shared"; brw["moe_shared_row_weights"] = { 1e300, 1.0 };
        REQUIRE(tiny::write_text(regd + "/solospec_config.json", brw.dump(2)));
        CHECK_EQ(solospec::load_config(ur, mk_meta(4, 16, 320, 128, 8), "qwen4exp", nullptr, true, &out, &err), RAD_E_INVAL);
        const std::string badr = mk_dir(td.path, "bad_r");
        REQUIRE(write_adapter(badr, lora_cfg({"q_proj"}, 8192, 16), { {"base_model.model.model.layers.0.self_attn.q_proj",{16,16}} }, 8));
        solospec::UserOpts ubr; ubr.adapter_dir = badr; ubr.mask_token = 10;
        CHECK_EQ(solospec::load_config(ubr, fm, "qwen3", nullptr, true, &out, &err), RAD_E_INVAL);
        /* MistralLarge5 (NemoChonk): default block_size=8, KV-fallback shared MoE, tree refusal */
        const std::string mld = mk_dir(td.path, "ml5");
        REQUIRE(write_adapter(mld, lora_cfg({"wo","w1"}, 16, 32), {
            {"base_model.model.language_model.layers.0.attention.wo",{16,16}},
            {"base_model.model.language_model.layers.1.ffn.ffn.w1",{16,16}} }, 16));
        RadModelMeta mlm = mk_meta(4, 16, 262144);
        const char* ks[2] = { "moe.num_experts", "moe.num_experts_per_tok" };
        const char* vs[2] = { "512", "10" };
        mlm.kv_key = ks; mlm.kv_val = vs; mlm.n_kv = 2;
        solospec::UserOpts uml; uml.adapter_dir = mld;
        REQUIRE_EQ(solospec::load_config(uml, mlm, "mistrallarge5", nullptr, false, &out, &err), RAD_OK);
        CHECK_EQ(out.block_size, 8); CHECK_EQ(out.mask_token_id, 262143);
        CHECK_EQ(out.moe_mode, (int)RAD_SOLOSPEC_MOE_SHARED); CHECK_EQ(out.moe_topk, 10); CHECK(!out.use_tree);
        uml.tree_mode = "on";
        CHECK_EQ(solospec::load_config(uml, mlm, "mistrallarge5", nullptr, false, &out, &err), RAD_E_UNSUPPORTED);
    }
}

/* ================================================================== 2. LoRA upgrades */
TEST(solospec_lora_prefix_normalization_row_slice_and_fwht128_parity) {
    tiny::TempDir td("solospec-lora"); REQUIRE(td.ok());
    auto push_gemm = [](Builder& b, const char* op, int64_t N, int64_t K, const char* dt, rad_weight w, int64_t grp = 0) {
        OpInfo o; o.op = op; o.base.set_i("N", N); o.base.set_i("K", K);
        if (grp > 0) o.base.set_i("group", grp);
        o.base.set_s("dtype", dt); o.ranged_key = "M"; o.range_lo = 1; o.range_hi = 16;
        o.weights = { w }; o.weight_opd = { std::strcmp(op, "gemm_nt_q") == 0 ? 2 : 1 };
        o.index = (int32_t)b.program().ops.size(); b.program().ops.push_back(std::move(o));
    };

    /* (a) Nemotron-H RAD_MAP_ROWS @first+rows slicing at TP=1 & TP=2 */
    const int64_t H = 32, z_d = 16, x_d = 16, b_d = 8, c_d = 8, dt_d = 4, in_r = 52, rank = 4;
    const std::string adir = mk_dir(td.path, "nemo_ad");
    REQUIRE(write_adapter(adir, lora_cfg({"in_proj"}, rank, 8),
                          { {"base_model.model.language_model.backbone.layers.0.mixer.in_proj", {in_r, H}} }, rank, 0.25f, 41));
    const auto ts = tiny::read_safetensors(adir + "/adapter_model.safetensors");
    auto load_mat = [](const tiny::Tensor& t) {
        std::vector<float> o((size_t)(t.shape[0] * t.shape[1]));
        for (size_t i = 0; i < o.size(); ++i) o[i] = rad_load_f32(t.bytes.data(), RAD_BF16, (int64_t)i);
        return o;
    };
    const std::vector<float> refA = load_mat(ts[0]), refB = load_mat(ts[1]);
    auto ref_delta = [&](int64_t r, int64_t c) {
        double acc = 0.0;
        for (int64_t k = 0; k < rank; ++k) acc += (double)refB[r * rank + k] * (double)refA[k * H + c];
        return (float)(acc * (8.0 / (double)rank));
    };
    for (int world : { 1, 2 })
        for (int rk = 0; rk < world; ++rk) {
            RadModelMeta meta = mk_meta(1, H, 64); meta.arch_id = "nemotronh"; meta.name = "ss-nemo";
            RadBuildCtx ctx{}; ctx.rank = rk; ctx.world_size = world; ctx.max_tok = 16; ctx.max_seqs = 2; ctx.max_ctx = 64; ctx.scope = ""; ctx.solospec_block = 4;
            Builder b(rad_loratest::empty_registry(), meta, ctx);
            const char* src = "backbone.layers.0.mixer.in_proj.weight";
            auto decl_sl = [&](const char* nm, int off, int64_t rows, std::initializer_list<int64_t> parts = {}) {
                REQUIRE_EQ(AR::map_rows(&b, nm, { { src, off, rows } }), RAD_OK);
                rad_weight w = AR::decl_w(&b, nm, RAD_BF16, { rows / world, H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, AR::grp_layer(0), 0, parts);
                REQUIRE(w != 0); push_gemm(b, "gemm_nt", rows / world, H, "bf16", w);
            };
            decl_sl("blk.0.ssm_in_z.weight", 0, z_d);
            decl_sl("blk.0.ssm_in_xbc.weight", (int)z_d, x_d + b_d + c_d, { x_d / world, b_d / world, c_d / world });
            decl_sl("blk.0.ssm_dt.weight", (int)(z_d + x_d + b_d + c_d), dt_d);
            std::vector<lora::Site> sites; std::vector<lora::PackedSite> packed; lora::AdapterInfo info; std::string why;
            REQUIRE_EQ(lora::build_sites(b.program(), { "in_proj" }, (int)rank, &sites, &why), RAD_OK);
            REQUIRE_EQ(lora::load_adapter(adir, sites, (int)rank, &info, &packed, &why), RAD_OK);
            REQUIRE(sites.size() == 3 && packed.size() == 3 && info.absent.empty());
            auto seq_r = [&](int64_t base, int64_t part) {
                std::vector<int64_t> o; for (int64_t i = 0; i < part; ++i) o.push_back(base + rk * part + i); return o;
            };
            auto chk = [&](size_t si, const std::vector<int64_t>& gr) {
                const auto &s = sites[si]; const auto &p = packed[si];
                REQUIRE_EQ(s.N_r, (int64_t)gr.size());
                for (int64_t r = 0; r < s.N_r; ++r)
                    for (int64_t c = 0; c < H; ++c) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < s.R; ++k) acc += (double)rad_bf16_to_f32(p.b[r * s.R + k]) * (double)rad_bf16_to_f32(p.a[k * H + c]);
                        CHECK(std::fabs((float)(acc * p.scale[r]) - ref_delta(gr[r], c)) < 1e-2f);
                    }
            };
            chk(0, seq_r(0, z_d / world));
            auto xbc = seq_r(16, x_d / world), br = seq_r(32, b_d / world), cr = seq_r(40, c_d / world);
            xbc.insert(xbc.end(), br.begin(), br.end()); xbc.insert(xbc.end(), cr.begin(), cr.end());
            chk(1, xbc); chk(2, seq_r(48, dt_d / world));
        }
    /* Regression: mismatched RAD_MAP_ROWS piece_rows vs declared rows must fail RAD_E_SHAPE */
    {
        RadModelMeta meta = mk_meta(1, H, 64); meta.arch_id = "nemotronh"; meta.name = "ss-nemo-bad";
        RadBuildCtx ctx{}; ctx.rank = 0; ctx.world_size = 1; ctx.max_tok = 16; ctx.max_seqs = 2; ctx.max_ctx = 64; ctx.scope = "";
        Builder b(rad_loratest::empty_registry(), meta, ctx);
        REQUIRE_EQ(AR::map_rows(&b, "blk.0.ssm_in_z.weight", { { "backbone.layers.0.mixer.in_proj.weight", 0, z_d + 4 } }), RAD_OK);
        rad_weight w = AR::decl_w(&b, "blk.0.ssm_in_z.weight", RAD_BF16, { z_d, H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, AR::grp_layer(0));
        REQUIRE(w != 0); push_gemm(b, "gemm_nt", z_d, H, "bf16", w);
        std::vector<lora::Site> sites; std::vector<lora::PackedSite> packed; lora::AdapterInfo info; std::string why;
        REQUIRE_EQ(lora::build_sites(b.program(), { "in_proj" }, (int)rank, &sites, &why), RAD_OK);
        CHECK_EQ(lora::load_adapter(adir, sites, (int)rank, &info, &packed, &why), RAD_E_SHAPE);
    }

    /* (b) Native fwht128 LoRA parity vs plain BF16 + model.decoder. prefix */
    {
        const int64_t K = 128, N = 64, r = 4;
        const std::string fwd = mk_dir(td.path, "fwht_ad");
        REQUIRE(write_adapter(fwd, lora_cfg({"q_proj"}, r, 8),
                              { {"base_model.model.model.decoder.layers.0.self_attn.q_proj", {N, K}} }, r, 0.25f, 53));
        auto build_p = [&](bool fwht, Program& out) {
            RadModelMeta meta = mk_meta(1, K, 64); meta.arch_id = "gemma4"; meta.name = "ss-fwht";
            RadBuildCtx ctx{}; ctx.world_size = 1; ctx.max_tok = 16; ctx.max_seqs = 2; ctx.max_ctx = 64; ctx.scope = ""; ctx.solospec_block = 4;
            Builder b(rad_loratest::empty_registry(), meta, ctx);
            REQUIRE_EQ(AR::map_copy(&b, "blk.0.attn_q.weight", "model.decoder.layers.0.self_attn.q_proj.weight"), RAD_OK);
            rad_weight w = AR::decl_w(&b, "blk.0.attn_q.weight", fwht ? RAD_I8 : RAD_BF16, { N, K }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, AR::grp_layer(0));
            if (fwht) {
                auto& wi = b.program().weights[w]; wi.enc_known = true; wi.enc = RadEncoding{}; wi.enc.n_planes = 2;
                std::strcpy(wi.enc.scheme, "affine"); std::strcpy(wi.enc.transform, "fwht128");
                std::strcpy(wi.enc.plane[0].role, "codes"); wi.enc.plane[0].dtype = RAD_I8; wi.enc.plane[0].block[0] = wi.enc.plane[0].block[1] = 1;
                std::strcpy(wi.enc.plane[1].role, "scale"); wi.enc.plane[1].dtype = RAD_BF16; wi.enc.plane[1].block[0] = 1; wi.enc.plane[1].block[1] = 128;
            }
            push_gemm(b, fwht ? "gemm_nt_q" : "gemm_nt", N, K, fwht ? "i8a8h" : "bf16", w, fwht ? 128 : 0);
            out = std::move(b.program());
        };
        Program pp, pf; build_p(false, pp); build_p(true, pf);
        std::vector<lora::Site> sp, sf; std::vector<lora::PackedSite> pkp, pkf; lora::AdapterInfo ip, ifw; std::string why;
        REQUIRE_EQ(lora::build_sites(pp, { "q_proj" }, (int)r, &sp, &why), RAD_OK);
        REQUIRE_EQ(lora::build_sites(pf, { "q_proj" }, (int)r, &sf, &why), RAD_OK);
        CHECK(sf[0].fwht128_input && !sp[0].fwht128_input);
        REQUIRE_EQ(lora::load_adapter(fwd, sp, (int)r, &ip, &pkp, &why), RAD_OK);
        REQUIRE_EQ(lora::load_adapter(fwd, sf, (int)r, &ifw, &pkf, &why), RAD_OK);
        /* Prefixless adapter module name ('layers.0...') must match prefixed base ('model.decoder.layers.0...'). */
        const std::string pfx0 = mk_dir(td.path, "pfx0_ad");
        REQUIRE(write_adapter(pfx0, lora_cfg({"q_proj"}, r, 8),
                              { {"base_model.model.layers.0.self_attn.q_proj", {N, K}} }, r, 0.25f, 54));
        std::vector<lora::PackedSite> pk0; lora::AdapterInfo i0;
        REQUIRE_EQ(lora::load_adapter(pfx0, sp, (int)r, &i0, &pk0, &why), RAD_OK);
        CHECK(i0.absent.empty() && pk0.size() == 1);
        tiny::Rng rng(99); std::vector<float> x(K); fill_u(x, rng); std::vector<float> xh = x;
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += 2 * len)
                for (int j = 0; j < len; ++j) { const float u = xh[i+j], v = xh[i+j+len]; xh[i+j] = u+v; xh[i+j+len] = u-v; }
        for (int64_t k = 0; k < r; ++k) {
            double dp = 0, df = 0;
            for (int64_t j = 0; j < K; ++j) {
                dp += (double)x[j] * rad_bf16_to_f32(pkp[0].a[k*K+j]);
                df += (double)xh[j] * rad_bf16_to_f32(pkf[0].a[k*K+j]);
            }
            CHECK(std::fabs(dp - df) < 2e-2);
        }
    }
    /* (c) language_model. prefix normalization (MistralLarge5 bare layers.*) */
    {
        const std::string mld = mk_dir(td.path, "ml5_pref");
        REQUIRE(write_adapter(mld, lora_cfg({"wo"}, 4, 8),
                              { {"base_model.model.language_model.layers.0.attention.wo", {32, 32}} }, 4, 0.25f, 59));
        RadModelMeta meta = mk_meta(1, 32, 64); meta.arch_id = "mistrallarge5"; meta.name = "ss-ml5-pref";
        RadBuildCtx ctx{}; ctx.world_size = 1; ctx.max_tok = 16; ctx.max_seqs = 2; ctx.max_ctx = 64; ctx.scope = ""; ctx.solospec_block = 4;
        Builder b(rad_loratest::empty_registry(), meta, ctx);
        REQUIRE_EQ(AR::map_copy(&b, "blk.0.gdp_out.weight", "layers.0.attention.wo.weight"), RAD_OK);
        rad_weight w = AR::decl_w(&b, "blk.0.gdp_out.weight", RAD_BF16, { 32, 32 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_COL, AR::grp_layer(0));
        REQUIRE(w != 0); push_gemm(b, "gemm_nt", 32, 32, "bf16", w);
        std::vector<lora::Site> sites; std::vector<lora::PackedSite> packed; lora::AdapterInfo info; std::string why;
        REQUIRE_EQ(lora::build_sites(b.program(), { "wo" }, 4, &sites, &why), RAD_OK);
        REQUIRE_EQ(lora::load_adapter(mld, sites, 4, &info, &packed, &why), RAD_OK);
        CHECK(sites.size() == 1 && packed.size() == 1 && info.absent.empty());
    }
}

/* ================================================================== 3. All 11 libref ops */
TEST(solospec_ref_carry_reduce_topk_and_moe_shared_route) {
    REQUIRE(ref_plug().handle != nullptr);
    /* (a) solospec_carry_reduce */
    {
        const int64_t M = 3, K = 4, E = 8; tiny::Rng rng(11);
        std::vector<float> emb(M*K*E), w(M*K), out(M*E, -99.0f); fill_u(emb, rng);
        for (int64_t m = 0; m < M; ++m) {
            float sum = 0; for (int64_t k = 0; k < K; ++k) sum += (w[m*K+k] = 0.1f + 0.25f*(k+1) + 0.05f*m);
            for (int64_t k = 0; k < K; ++k) w[m*K+k] /= sum;
        }
        REQUIRE_EQ(run_ref("solospec_carry_reduce", { T(emb,{M*K,E}), T(w,{M,K}), T(out,{M,E}) },
                           { RAD_INT("M",M), RAD_INT("n_embd",E), RAD_INT("carry_k",K), RAD_STR("dtype","f32") }), RAD_OK);
        for (int64_t m = 0; m < M; ++m) for (int64_t e = 0; e < E; ++e) {
            double ref = 0; for (int64_t k = 0; k < K; ++k) ref += (double)w[m*K+k] * emb[(m*K+k)*E+e];
            CHECK(std::fabs((double)out[m*E+e] - ref) < 1e-5);
        }
    }
    /* (b) solospec_topk: mask + f64 LSE + 2-shard merge parity */
    {
        const int64_t M = 3, V = 64, K = 6, mid = 17; tiny::Rng rng(31);
        std::vector<float> lg(M*V); fill_u(lg, rng, 4.0f); lg[V + mid] = 50.0f;
        std::vector<int32_t> ids(M*K); std::vector<float> vals(M*K), lse(M);
        REQUIRE_EQ(run_ref("solospec_topk", { T(lg,{M,V}), T(ids,{M,K}), T(vals,{M,K}), T(lse,{M}) },
                           { RAD_INT("M",M), RAD_INT("n_vocab",V), RAD_INT("k",K), RAD_INT("mask_id",mid), RAD_INT("vocab_off",0) }), RAD_OK);
        std::vector<float> sh[2] = { std::vector<float>(M*32), std::vector<float>(M*32) }, sv[2] = { std::vector<float>(M*K), std::vector<float>(M*K) }, sl[2] = { std::vector<float>(M), std::vector<float>(M) };
        std::vector<int32_t> sid[2] = { std::vector<int32_t>(M*K), std::vector<int32_t>(M*K) };
        for (int64_t m = 0; m < M; ++m) for (int s = 0; s < 2; ++s) std::memcpy(&sh[s][m*32], &lg[m*V+s*32], 32*sizeof(float));
        for (int s = 0; s < 2; ++s)
            REQUIRE_EQ(run_ref("solospec_topk", { T(sh[s],{M,32}), T(sid[s],{M,K}), T(sv[s],{M,K}), T(sl[s],{M}) },
                               { RAD_INT("M",M), RAD_INT("n_vocab",32), RAD_INT("k",K), RAD_INT("mask_id",mid), RAD_INT("vocab_off",s*32) }), RAD_OK);
        for (int64_t m = 0; m < M; ++m) {
            double mx = -INFINITY, sum = 0;
            for (int64_t v = 0; v < V; ++v) if (v != mid) mx = std::max(mx, (double)lg[m*V+v]);
            for (int64_t v = 0; v < V; ++v) if (v != mid) sum += std::exp((double)lg[m*V+v] - mx);
            CHECK(std::fabs((double)lse[m] - (mx + std::log(sum))) < 1e-5);
            const double hi = std::max((double)sl[0][m], (double)sl[1][m]);
            CHECK(std::fabs(hi + std::log(std::exp(sl[0][m]-hi) + std::exp(sl[1][m]-hi)) - lse[m]) < 1e-5);
            std::vector<std::pair<float, int32_t>> mg;
            for (int64_t k = 0; k < K; ++k) { CHECK(ids[m*K+k] != mid); for (int s = 0; s < 2; ++s) mg.push_back({ sv[s][m*K+k], sid[s][m*K+k] }); }
            std::sort(mg.begin(), mg.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            for (int64_t k = 0; k < K; ++k) { CHECK_EQ(mg[k].second, ids[m*K+k]); CHECK(std::fabs(mg[k].first - vals[m*K+k]) < 1e-6f); }
        }
    }
    /* (c) moe_shared_route: Qwen softmax, Nemotron sigmoid+reserved, Gemma reduced top-k */
    {
        auto call_moe = [&](std::vector<float>& lg, std::vector<float>* bias, std::vector<float>& rw, std::vector<int32_t>* res,
                            std::vector<int32_t>& ids, std::vector<float>& wts, int64_t M, int64_t E, int64_t K, int64_t Ko,
                            int64_t B, const char* mode, double rsc, double wp) {
            return run_ref("moe_shared_route",
                { T(lg,{M,E}), bias ? T(*bias,{E}) : RadTensor{}, T(rw,{B}), res ? T(*res,{(int64_t)res->size()}) : RadTensor{}, T(ids,{M,Ko}), T(wts,{M,Ko}) },
                { RAD_INT("M",M), RAD_INT("n_expert",E), RAD_INT("top_k",K), RAD_INT("draft_block",B), RAD_INT("renorm",1),
                  RAD_STR("mode",mode), RAD_F64("routed_scale",rsc), RAD_F64("weight_power",wp),
                  RAD_INT("n_reserved",res ? (int64_t)res->size()/2 : 0), RAD_STR("dtype","f32") });
        };
        tiny::Rng rng(43);
        std::vector<float> lg1(8*12), rw1 = {0,1,0.7f,0.5f}, w1(8*4); std::vector<int32_t> id1(8*4); fill_u(lg1, rng, 2.0f);
        REQUIRE_EQ(call_moe(lg1, nullptr, rw1, nullptr, id1, w1, 8, 12, 4, 4, 4, "softmax", 1.0, 1.0), RAD_OK);
        for (int64_t b = 0; b < 2; ++b) for (int64_t r = 0; r < 4; ++r) {
            float s = 0; for (int64_t k = 0; k < 4; ++k) { CHECK_EQ(id1[(b*4+r)*4+k], id1[b*16+k]); s += w1[(b*4+r)*4+k]; }
            CHECK(std::fabs(s - 1.0f) < 1e-5f);
        }
        std::vector<float> lg2(4*16), bi2(16), rw2 = {1,0.8f,0.6f,0.4f}, w2(4*6); std::vector<int32_t> res2 = {0,2}, id2(4*6);
        fill_u(lg2, rng, 2.0f); fill_u(bi2, rng, 0.2f);
        lg2[14] = 10.0f; lg2[15] = 9.0f; bi2[14] = bi2[15] = 0.3f;
        for (int r = 1; r < 4; ++r) { lg2[r*16 + 14] = -5.0f; lg2[r*16 + 15] = -5.0f; }
        REQUIRE_EQ(call_moe(lg2, &bi2, rw2, &res2, id2, w2, 4, 16, 6, 6, 4, "sigmoid", 2.5, 0.8), RAD_OK);
        CHECK(std::find(id2.begin(), id2.begin()+6, 14) != id2.begin()+6 && std::find(id2.begin(), id2.begin()+6, 15) != id2.begin()+6);
        for (int64_t r = 0; r < 4; ++r) {
            float s = 0; for (int64_t k = 0; k < 6; ++k) { CHECK_EQ(id2[r*6+k], id2[k]); s += w2[r*6+k]; }
            CHECK(std::fabs(s - 2.5f) < 1e-4f);
        }
        /* sigmoid_logit (NemoChonk-Flash): bias applied before sigmoid, weights remain unbiased */
        std::vector<float> lg_sl(4*8, 0.0f), bi_sl(8, 0.0f), rw_sl = {1,1,1,1}, w_sl(4*2); std::vector<int32_t> id_sl(4*2);
        bi_sl[5] = 8.0f; bi_sl[6] = 6.0f;
        REQUIRE_EQ(call_moe(lg_sl, &bi_sl, rw_sl, nullptr, id_sl, w_sl, 4, 8, 2, 2, 4, "sigmoid_logit", 2.0, 1.0), RAD_OK);
        CHECK(id_sl[0] == 5 && id_sl[1] == 6);
        CHECK(std::fabs(w_sl[0] - 1.0f) < 1e-5f && std::fabs(w_sl[1] - 1.0f) < 1e-5f);
        std::vector<float> lg3(3*16), rw3 = {1.0f}, w3(3*8, 77.0f); std::vector<int32_t> id3(3*8, 77); fill_u(lg3, rng, 3.0f);
        REQUIRE_EQ(call_moe(lg3, nullptr, rw3, nullptr, id3, w3, 3, 16, 4, 8, 1, "softmax", 1.0, 1.0), RAD_OK);
        for (int64_t m = 0; m < 3; ++m) {
            float s = 0; for (int64_t k = 0; k < 4; ++k) { CHECK(id3[m*8+k] >= 0 && id3[m*8+k] < 16); s += w3[m*8+k]; }
            CHECK(std::fabs(s - 1.0f) < 1e-5f);
            for (int64_t k = 4; k < 8; ++k) { CHECK_EQ(id3[m*8+k], -1); CHECK_EQ(w3[m*8+k], 0.0f); }
        }
        /* Negative shape checks: vocab_off overflow & mismatched ow last dim */
        std::vector<float> lgb(16), vb(4), lb(1), ow_bad(3*4); std::vector<int32_t> idb(4);
        CHECK_EQ(run_ref("solospec_topk", { T(lgb,{1,16}), T(idb,{1,4}), T(vb,{1,4}), T(lb,{1}) },
                         { RAD_INT("M",1), RAD_INT("n_vocab",16), RAD_INT("k",4), RAD_INT("vocab_off",(int64_t)INT32_MAX) }), RAD_E_SHAPE);
        CHECK_EQ(run_ref("moe_shared_route", { T(lg3,{3,16}), RadTensor{}, T(rw3,{1}), RadTensor{}, T(id3,{3,8}), T(ow_bad,{3,4}) },
                         { RAD_INT("M",3), RAD_INT("n_expert",16), RAD_INT("top_k",4), RAD_INT("draft_block",1), RAD_STR("mode","softmax") }), RAD_E_SHAPE);
    }
}

TEST(solospec_ref_gdn_ssd_ple_and_ngram_draft_and_tree_parity) {
    REQUIRE(ref_plug().handle != nullptr);
    auto slice02 = [](const std::vector<float>& src, int64_t st) {
        std::vector<float> dst(2 * st);
        std::memcpy(&dst[0], &src[0], st * sizeof(float)); std::memcpy(&dst[st], &src[2*st], st * sizeof(float));
        return dst;
    };

    /* (a) gdn_conv_draft + gdn_recurrent_draft (per_candidate parity & anchor Q=20) */
    {
        const int64_t Hk = 2, Hv = 4, hk = 8, hv = 8, cw = 4, kdim = Hk*hk, vdim = Hv*hv, cdim = 2*kdim+vdim, Q = 5, sl = cw-2+Q;
        tiny::Rng rng(61);
        std::vector<float> qkv(Q*cdim), w(cdim*cw), st0(cdim*sl); fill_u(qkv, rng); fill_u(w, rng, 0.5f); fill_u(st0, rng, 0.5f);
        std::vector<float> st_d = st0, st_u = st0, q1(Q*kdim), k1(Q*kdim), v1(Q*vdim), q2(Q*kdim), k2(Q*kdim), v2(Q*vdim);
        std::vector<int32_t> si = {0}, na = {2}, cu = {0, (int32_t)Q};
        auto c_conv = [&](const char* op, auto& st, auto& q, auto& k, auto& v) {
            return run_ref(op, { T(qkv,{Q,cdim}), T(w,{cdim,cw}), RadTensor{}, T(st,{1,cdim,sl}), T(si,{1,1}), T(na,{1}), T(cu,{2}),
                                 T(q,{Q,Hk,hk}), T(k,{Q,Hk,hk}), T(v,{Q,Hv,hv}) },
                           { RAD_INT("q_len",Q), RAD_INT("head_k",hk), RAD_INT("head_v",hv), RAD_INT("conv_width",cw),
                             RAD_INT("n_head_k",Hk), RAD_INT("n_head_v",Hv), RAD_STR("dtype","f32") });
        };
        REQUIRE_EQ(c_conv("gdn_conv_draft", st_d, q1, k1, v1), RAD_OK);
        REQUIRE_EQ(c_conv("gdn_conv_update", st_u, q2, k2, v2), RAD_OK);
        CHECK(st_d == st0 && q1 == q2 && k1 == k2 && v1 == v2);

        std::vector<float> alog(Hv), dtb(Hv); fill_u(alog, rng, 0.3f, -0.5f); fill_u(dtb, rng, 0.3f, 0.5f);
        auto c_rec = [&](const char* op, const char* form, int64_t ql, int64_t kh, int64_t vh,
                         auto& q, auto& k, auto& v, auto& a, auto& b, auto& st, auto& sidx, auto& nacc, auto& out) {
            std::vector<int32_t> c = {0, (int32_t)ql};
            return run_ref(op, { T(q,{ql,Hk,kh}), T(k,{ql,Hk,kh}), T(v,{ql,Hv,vh}), T(a,{ql,Hv}), T(b,{ql,Hv}),
                                 T(alog,{Hv}), T(dtb,{Hv}), T(st,{(int64_t)sidx.size(),Hv,vh,kh}),
                                 T(sidx,{1,(int64_t)sidx.size()}), T(nacc,{1}), T(c,{2}), RadTensor{}, RadTensor{}, T(out,{ql,Hv,vh}) },
                           { RAD_INT("q_len",ql), RAD_INT("head_k",kh), RAD_INT("head_v",vh), RAD_INT("n_head_k",Hk),
                             RAD_INT("n_head_v",Hv), RAD_STR("dtype","f32"), RAD_STR("state_form",form) });
        };
        const int64_t Qr = 4;
        std::vector<float> q(Qr*kdim), k(Qr*kdim), v(Qr*vdim), a(Qr*Hv), b(Qr*Hv), rs0(5*Hv*hv*hk), o1(Qr*vdim), o2(Qr*vdim);
        fill_u(q, rng, 0.5f); fill_u(k, rng, 0.5f); fill_u(v, rng, 0.5f); fill_u(a, rng); fill_u(b, rng); fill_u(rs0, rng, 0.25f);
        auto rsd = rs0, rsu = rs0; std::vector<int32_t> rsi = {0,1,2,3,4}, rna = {2};
        REQUIRE_EQ(c_rec("gdn_recurrent_draft",  "per_candidate", Qr, hk, hv, q, k, v, a, b, rsd, rsi, rna, o1), RAD_OK);
        REQUIRE_EQ(c_rec("gdn_recurrent_update", "per_candidate", Qr, hk, hv, q, k, v, a, b, rsu, rsi, rna, o2), RAD_OK);
        CHECK(rsd == rs0); check_close(o1, o2);

        std::vector<float> q2a(20*Hk*16,0.1f), k2a(20*Hk*16,0.1f), v2a(20*Hv*16,0.2f), a2a(20*Hv,0.1f), b2a(20*Hv,0.1f), sa(6*Hv*256,0.0f), oa(20*Hv*16,0.0f);
        auto sa0 = sa; std::vector<int32_t> si2 = {0,1,2,3,4,5}, na2 = {0};
        REQUIRE_EQ(c_rec("gdn_recurrent_draft", "anchor", 20, 16, 16, q2a, k2a, v2a, a2a, b2a, sa, si2, na2, oa), RAD_OK);
        CHECK(sa == sa0 && std::isfinite(oa.back()));
    }

    /* (b) ssd_draft + ssd_update_tree */
    {
        const int64_t H = 4, P = 4, Nst = 8, Gr = 2, M = 4, slots = 5; tiny::Rng rng(71);
        std::vector<float> x(M*H*P), B(M*Gr*Nst), C(M*Gr*Nst), dt(M*H), A(H), D(H), dtb(H), st0(slots*H*P*Nst);
        fill_u(x,rng,0.5f); fill_u(B,rng,0.5f); fill_u(C,rng,0.5f); fill_u(dt,rng,0.5f);
        for (float& v : A) v = -0.3f - std::fabs(rng.uniform())*0.5f;
        fill_u(D,rng,0.2f,0.5f); fill_u(dtb,rng,0.2f,0.2f); fill_u(st0,rng,0.2f);
        std::vector<int32_t> sidx={0,1,2,3,4}, nacc={1}, pq={1}, par={-1,0,0,1};
        auto c_ssd = [&](const char* op, int64_t m, auto& xv, auto& Bv, auto& Cv, auto& dtv, auto& st, auto& out, std::vector<int32_t>* pv) {
            std::vector<int32_t> cu = {0, (int32_t)m};
            std::vector<RadTensor> ts = { T(xv,{m,H,P}), T(Bv,{m,Gr,Nst}), T(Cv,{m,Gr,Nst}), T(dtv,{m,H}), T(A,{H}), T(dtb,{H}), T(D,{H}),
                                          T(st,{slots,H,P,Nst}), T(sidx,{1,slots}), T(cu,{2}), T(nacc,{1}), T(pq,{1}) };
            if (pv) ts.push_back(T(*pv, {m}));
            ts.push_back(T(out, {m,H,P}));
            return run_ref(op, ts, { RAD_INT("M",m), RAD_INT("heads",H), RAD_INT("head_dim",P), RAD_INT("d_state",Nst), RAD_INT("groups",Gr),
                                     RAD_STR("dtype","f32"), RAD_STR("state_form","per_candidate"), RAD_STR("mode","verify") });
        };
        auto std_ = st0, stu = st0, stt = st0, st02 = st0; std::vector<float> od(M*H*P), ou(M*H*P), ot(M*H*P), o02(2*H*P);
        REQUIRE_EQ(c_ssd("ssd_draft", M, x, B, C, dt, std_, od, nullptr), RAD_OK);
        REQUIRE_EQ(c_ssd("ssd_update", M, x, B, C, dt, stu, ou, nullptr), RAD_OK);
        CHECK(std_ == st0); check_close(od, ou);
        REQUIRE_EQ(c_ssd("ssd_update_tree", M, x, B, C, dt, stt, ot, &par), RAD_OK);
        auto x02 = slice02(x, H*P), B02 = slice02(B, Gr*Nst), C02 = slice02(C, Gr*Nst), dt02 = slice02(dt, H);
        REQUIRE_EQ(c_ssd("ssd_update", 2, x02, B02, C02, dt02, st02, o02, nullptr), RAD_OK);
        for (int64_t j = 0; j < H*P; ++j) CHECK(std::fabs(ot[2*H*P+j] - o02[H*P+j]) < 1e-6f);
    }

    /* (c) ple_conv_bias_draft/tree + ngram_ids_draft/tree */
    {
        const int64_t M = 4, n = 8, wid = 4, dil = 1, depth = (wid-1)*dil-1+M; tiny::Rng rng(73);
        std::vector<float> x(M*n), w(n*wid), b(n), st0(n*depth); fill_u(x,rng); fill_u(w,rng,0.5f); fill_u(b,rng,0.2f); fill_u(st0,rng,0.5f);
        std::vector<int32_t> sidx={0}, nacc={1}, pq={1}, par={-1,0,0,2};
        auto c_ple = [&](const char* op, int64_t m, auto& xv, auto& st, auto& y, std::vector<int32_t>* pv) {
            std::vector<int32_t> cu = {0, (int32_t)m};
            std::vector<RadTensor> ts = { T(xv,{m,n}), T(w,{n,wid}), T(st,{1,n,depth}), T(cu,{2}), RadTensor{}, T(sidx,{1}), T(pq,{1}), T(nacc,{1}), T(b,{n}) };
            if (pv) ts.push_back(T(*pv, {m}));
            ts.push_back(T(y, {m,n}));
            return run_ref(op, ts, { RAD_INT("M",m), RAD_INT("n",n), RAD_INT("width",wid), RAD_INT("dilation",dil), RAD_STR("dtype","f32") });
        };
        auto std_ = st0, stu = st0, stt = st0, st02 = st0; std::vector<float> yd(M*n), yu(M*n), yt(M*n), y02(2*n);
        REQUIRE_EQ(c_ple("ple_conv_bias_draft", M, x, std_, yd, nullptr), RAD_OK);
        REQUIRE_EQ(c_ple("ple_conv_bias",       M, x, stu,  yu, nullptr), RAD_OK);
        CHECK(std_ == st0); check_close(yd, yu);
        REQUIRE_EQ(c_ple("ple_conv_bias_tree",  M, x, stt,  yt, &par), RAD_OK);
        auto x02 = slice02(x, n);
        REQUIRE_EQ(c_ple("ple_conv_bias", 2, x02, st02, y02, nullptr), RAD_OK);
        for (int64_t c = 0; c < n; ++c) CHECK(std::fabs(yt[2*n+c] - y02[n+c]) < 1e-6f);

        const int64_t nh = 2, ng = 3, eos = 256, nd = ng - 1 + M;
        std::vector<int32_t> toks = {10,20,30,40}, t02 = {10,30}, nst0(nd, 5), ng_na = {2};
        nst0[0] = 7; nst0[1] = 8; nst0[2] = 9;
        std::vector<int64_t> mult = {1315423911ll, 2654435761ll, 2246822519ll}, mod = {997, 991}, off = {0, 997};
        auto c_ng = [&](const char* op, int64_t m, auto& tk, auto& st, auto& out, std::vector<int32_t>* pv, bool tr) {
            std::vector<int32_t> cu = {0, (int32_t)m};
            std::vector<RadTensor> ts = { T(tk,{m}), T(st,{1,nd}), T(cu,{2}), T(mult,{ng}), T(mod,{nh}), T(off,{nh}), T(sidx,{1}), T(pq,{1}), T(ng_na,{1}) };
            if (pv) ts.push_back(T(*pv, {m}));
            ts.push_back(T(out, {m,nh})); if (tr) ts.push_back(RadTensor{});
            return run_ref(op, ts, { RAD_INT("M",m), RAD_INT("heads",nh), RAD_INT("ngram",ng), RAD_INT("eos",eos) });
        };
        auto nsd = nst0, nsu = nst0, nst = nst0, ns02 = nst0; std::vector<int32_t> od(M*nh), ou(M*nh), ot(M*nh), o02(2*nh);
        REQUIRE_EQ(c_ng("ngram_ids_draft", M, toks, nsd, od, nullptr, false), RAD_OK);
        REQUIRE_EQ(c_ng("ngram_ids",       M, toks, nsu, ou, nullptr, true),  RAD_OK);
        CHECK(nsd == nst0 && od == ou);
        REQUIRE_EQ(c_ng("ngram_ids_tree",  M, toks, nst, ot, &par,    false), RAD_OK);
        REQUIRE_EQ(c_ng("ngram_ids",       2, t02, ns02, o02, nullptr, true), RAD_OK);
        for (int64_t h = 0; h < nh; ++h) CHECK_EQ(ot[2*nh+h], o02[nh+h]);
    }

    /* (d) gdp_update_draft: per_candidate parity & anchor (na > 1, lower_bound, M > rec_tmax) + read-only */
    {
        const int64_t H = 2, K = 32, V = 32, n = 2, M = 4; tiny::Rng rng(73);
        std::vector<float> q(M*H*K), k(M*H*n*K), v(M*H*n*V), a(M*H), b(M*H*n), al(H), dtb(H);
        fill_u(q, rng); fill_u(k, rng); fill_u(v, rng); fill_u(a, rng); fill_u(b, rng);
        fill_u(al, rng, 0.5f, -0.5f); fill_u(dtb, rng, 0.5f);
        std::vector<float> st0(4*H*V*K); fill_u(st0, rng, 0.3f);
        std::vector<int32_t> sidx = {0,1,2,3}, na = {2}, hi = {1};
        auto c_gdp = [&](const char* op, const char* sf, int64_t m, auto& qv, auto& kv, auto& vv, auto& av, auto& bv,
                         auto& st, auto& si, int64_t sw, auto& acc, auto& out, double lb) {
            std::vector<int32_t> cv = {0, (int32_t)m};
            std::vector<RadParam> ps = { RAD_INT("M",m), RAD_INT("heads",H), RAD_INT("head_k",K), RAD_INT("head_v",V),
                                         RAD_INT("householder",n), RAD_F64("scale",1.0/std::sqrt((double)K)),
                                         RAD_F64("l2_eps",1e-6), RAD_STR("mode","verify"), RAD_STR("dtype","f32"),
                                         RAD_STR("state_form",sf) };
            if (lb < 0.0) ps.push_back(RAD_F64("lower_bound", lb));
            return run_ref(op, { T(qv,{m,H,K}), T(kv,{m,H,n,K}), T(vv,{m,H,n,V}), T(av,{m,H}), T(bv,{m,H,n}),
                                 T(al,{H}), T(dtb,{H}), T(st,{(int64_t)(st.size()/(H*V*K)),H,V,K}),
                                 T(si,{1,sw}), T(cv,{2}), T(acc,{1}), T(hi,{1}), T(out,{m,H,V}) }, ps);
        };
        auto std_ = st0, stu = st0; std::vector<float> od(M*H*V), ou(M*H*V);
        REQUIRE_EQ(c_gdp("gdp_update_draft", "per_candidate", M, q, k, v, a, b, std_, sidx, 4, na, od, -20.0), RAD_OK);
        REQUIRE_EQ(c_gdp("gdp_update",       "per_candidate", M, q, k, v, a, b, stu,  sidx, 4, na, ou, -20.0), RAD_OK);
        CHECK(std_ == st0); check_close(od, ou, 1e-5f);
        /* Anchor: run 3-token verify to populate factor slot 1, then draft 10 tokens (> rec_tmax=7) with na=2 */
        std::vector<float> ast(2*H*V*K, 0.0f); fill_u(ast, rng, 0.2f);
        std::fill(ast.begin() + H*V*K, ast.end(), 0.0f);
        std::vector<int32_t> asi = {0,0,0,1,1,1}, na1 = {1}, na2 = {2};
        std::vector<float> o0(3*H*V);
        REQUIRE_EQ(c_gdp("gdp_update", "anchor", 3, q, k, v, a, b, ast, asi, 6, na1, o0, -20.0), RAD_OK);
        const int64_t MD = 10;
        std::vector<float> qd(MD*H*K), kd(MD*H*n*K), vd(MD*H*n*V), ad(MD*H), bd(MD*H*n), oad(MD*H*V), oau(2*H*V);
        fill_u(qd, rng); fill_u(kd, rng); fill_u(vd, rng); fill_u(ad, rng); fill_u(bd, rng);
        auto ast_d = ast, ast_u = ast;
        REQUIRE_EQ(c_gdp("gdp_update_draft", "anchor", MD, qd, kd, vd, ad, bd, ast_d, asi, 6, na2, oad, -20.0), RAD_OK);
        CHECK(ast_d == ast);
        REQUIRE_EQ(c_gdp("gdp_update", "anchor", 2, qd, kd, vd, ad, bd, ast_u, asi, 6, na2, oau, -20.0), RAD_OK);
        for (int64_t i = 0; i < 2 * H * V; ++i) CHECK(std::fabs(oad[(size_t)i] - oau[(size_t)i]) < 1e-5f);
    }
}

/* ================================================================== 4. LiteTree A, B & Stock */
TEST(solospec_litetree_schema_a_schema_b_and_stock_tree_invariants) {
    tiny::TempDir td("solospec-lt"); REQUIRE(td.ok());
    const int64_t d_emb = 16, d_h = 16, vocab = 64; const int D = 4, K = 4; tiny::Rng rng(83);
    std::vector<float> emb_t(vocab*d_emb), hidden(D*d_h), cand_lp(D*K); fill_u(emb_t, rng); fill_u(hidden, rng);
    int fetch_calls = 0;
    solospec::EmbedFetcher fetcher = [&](int32_t tid, float* dst, int64_t d) {
        if (tid < 0 || tid >= vocab || d != d_emb) return false;
        ++fetch_calls; std::memcpy(dst, &emb_t[tid*d_emb], (size_t)d*sizeof(float)); return true;
    };
    std::vector<int32_t> cand_ids = { 3,4,5,6, 7,8,9,10, 11,12,13,14, 15,16,17,18 };
    for (int d = 0; d < D; ++d) {
        double z = 0; for (int k = 0; k < K; ++k) z += std::exp(-0.4*(k+1) - 0.1*d);
        for (int k = 0; k < K; ++k) cand_lp[d*K+k] = (float)(-0.4*(k+1) - 0.1*d - std::log(z));
    }
    auto check_tree = [](const solospec::TreeProposal& p, int32_t root, size_t n) {
        REQUIRE(p.tokens.size() == n && p.parents.size() == n && p.tokens[0] == root && p.parents[0] == -1);
        for (size_t i = 1; i < n; ++i) CHECK(p.parents[i] >= 0 && p.parents[i] < (int32_t)i);
    };
    std::string err;

    /* (a) Schema A + Markov refusal + LRU cache + -inf/NaN hardening */
    REQUIRE(write_lt_a(td.path + "/bad_a.safetensors", d_emb, d_h, 8, 4, 16, D, K, 101, 0.5f));
    solospec::LiteTree bad_lt, lt_a, nan_lt, lt_b;
    CHECK_EQ(bad_lt.load(td.path + "/bad_a.safetensors", d_emb, d_h, &err), RAD_E_UNSUPPORTED);
    REQUIRE(write_lt_a(td.path + "/head_a.safetensors", d_emb, d_h, 8, 4, 16, D, K, 101, 0.0f));
    REQUIRE_EQ(lt_a.load(td.path + "/head_a.safetensors", d_emb, d_h, &err), RAD_OK);
    CHECK(lt_a.schema() == solospec::LiteTree::Schema::Canonical && lt_a.depth() == D && lt_a.num_candidates() == K);
    std::vector<float> s1, s2, s_inf, sb;
    REQUIRE_EQ(lt_a.score(D, K, cand_ids.data(), cand_lp.data(), 1, hidden.data(), fetcher, &s1, &err), RAD_OK);
    const int f1 = fetch_calls; CHECK(f1 > 0 && s1.size() == (size_t)(D*(K+1)*K));
    for (float s : s1) CHECK(std::isfinite(s) && s <= 1e-4f);
    REQUIRE_EQ(lt_a.score(D, K, cand_ids.data(), cand_lp.data(), 1, hidden.data(), fetcher, &s2, &err), RAD_OK);
    CHECK(fetch_calls == f1 && s1 == s2);
    check_tree(solospec::LiteTree::build_tree(D, K, cand_ids.data(), cand_lp.data(), 1, 8, s1.data()), 1, 8);
    std::vector<float> inf_lp(D*K, -std::numeric_limits<float>::infinity());
    REQUIRE_EQ(lt_a.score(D, K, cand_ids.data(), inf_lp.data(), 1, hidden.data(), fetcher, &s_inf, &err), RAD_OK);
    for (float s : s_inf) CHECK(!std::isnan(s) && s <= 0.0f);
    CHECK_EQ(solospec::LiteTree::build_tree(D, K, cand_ids.data(), inf_lp.data(), 1, 8, s_inf.data()).tokens.size(), (size_t)1);
    /* Negative candidate IDs (-1) must be skipped cleanly by score() and build_tree() */
    {
        auto neg_ids = cand_ids; auto neg_lp = cand_lp;
        neg_ids[2] = -1; neg_lp[2] = -std::numeric_limits<float>::infinity();
        neg_ids[K + 1] = -1; neg_lp[K + 1] = -std::numeric_limits<float>::infinity();
        std::vector<float> sn;
        REQUIRE_EQ(lt_a.score(D, K, neg_ids.data(), neg_lp.data(), 1, hidden.data(), fetcher, &sn, &err), RAD_OK);
        const auto tp_neg = solospec::LiteTree::build_tree(D, K, neg_ids.data(), neg_lp.data(), 1, 8, sn.data());
        for (int32_t tok : tp_neg.tokens) CHECK(tok >= 0);
    }
    auto bad_ts = tiny::read_safetensors(td.path + "/head_a.safetensors");
    float nan_v = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bad_ts[0].bytes.data(), &nan_v, sizeof(float));
    REQUIRE(tiny::write_safetensors(td.path + "/nan_a.safetensors", bad_ts));
    CHECK_EQ(nan_lt.load(td.path + "/nan_a.safetensors", d_emb, d_h, &err), RAD_E_FORMAT);

    /* (b) Schema B */
    REQUIRE(write_lt_b(td.path + "/head_b.safetensors", d_emb, d_h, 8, 4, 16, D, 202));
    REQUIRE_EQ(lt_b.load(td.path + "/head_b.safetensors", d_emb, d_h, &err), RAD_OK);
    CHECK(lt_b.schema() == solospec::LiteTree::Schema::SharkQuant && lt_b.depth() == D);
    REQUIRE_EQ(lt_b.score(D, K, cand_ids.data(), cand_lp.data(), 2, hidden.data(), fetcher, &sb, &err), RAD_OK);
    for (int d = 0; d < D; ++d) for (int p = 0; p < K+1; ++p) {
        double sum = 0; for (int c = 0; c < K; ++c) { CHECK(std::isfinite(sb[(d*(K+1)+p)*K+c])); sum += std::exp((double)sb[(d*(K+1)+p)*K+c]); }
        CHECK(std::fabs(sum - 1.0) < 1e-4);
    }
    check_tree(solospec::LiteTree::build_tree(D, K, cand_ids.data(), cand_lp.data(), 2, 10, sb.data()), 2, 10);

    /* (c) Stock tree deterministic FIFO tie-breaking */
    std::vector<float> flat_lp(D*K, std::log(0.25f));
    const auto prop = solospec::LiteTree::build_tree(D, K, cand_ids.data(), flat_lp.data(), 99, 7, nullptr, 4);
    check_tree(prop, 99, 7);
    for (int i = 0; i < 4; ++i) CHECK(prop.parents[1+i] == 0 && prop.tokens[1+i] == 3+i);
    CHECK(prop.parents[5] == 1 && prop.tokens[5] == 7 && prop.parents[6] == 1 && prop.tokens[6] == 8);

    /* (d) Regressions: Canonical D_head == R 1D [D_head] g/gh depth indexing + a_scale exp clamp (no +inf*0 NaN) */
    {
        REQUIRE(write_lt_a(td.path + "/dr_eq.safetensors", d_emb, d_h, D, 4, 16, D, K, 303, 0.0f));
        auto ts_eq = tiny::read_safetensors(td.path + "/dr_eq.safetensors");
        for (auto& t : ts_eq) {
            if (t.name == "g" || t.name == "gh") {
                t.shape = { D };
                t.bytes.resize((size_t)D * sizeof(float));
                for (int i = 0; i < D; ++i) {
                    const float v = (t.name == "g" ? 0.5f : 0.25f) * (float)(i + 1);
                    std::memcpy(t.bytes.data() + (size_t)i * sizeof(float), &v, sizeof(float));
                }
            } else if (t.name == "log_a") {
                for (size_t i = 0; i < t.bytes.size(); i += sizeof(float)) {
                    const float v = 120.0f;
                    std::memcpy(t.bytes.data() + i, &v, sizeof(float));
                }
            }
        }
        REQUIRE(tiny::write_safetensors(td.path + "/dr_eq_1d.safetensors", ts_eq));
        solospec::LiteTree lt_eq;
        REQUIRE_EQ(lt_eq.load(td.path + "/dr_eq_1d.safetensors", d_emb, d_h, &err), RAD_OK);
        /* Set cand_lp[0] = 0.0f (100% probability): unclamped exp(120) * 0.0f would produce NaN -> -inf. */
        std::vector<float> zero_lp = cand_lp;
        zero_lp[0] = 0.0f;
        std::vector<float> seq;
        REQUIRE_EQ(lt_eq.score(D, K, cand_ids.data(), zero_lp.data(), 1, hidden.data(), fetcher, &seq, &err), RAD_OK);
        for (float v : seq) CHECK(std::isfinite(v) && v <= 1e-4f);
        /* Top candidate (k=0, lp=0.0f) must stay the highest-scored child at d=0, slot=K. */
        const float* row0 = seq.data() + (size_t)K * (size_t)K;
        for (int k = 1; k < K; ++k) CHECK(row0[0] > row0[k]);
    }
}
