/* solospec_e2e_test.cpp -- End-to-end SoloSpec tests across all 6 model families from #1315
 * running the real `radiance` server on libref against synthetic checkpoints + LoRAs. */
#include "decision_e2e.h"
#include "solospec_fixture.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using json = Json;
using namespace ss_test;

namespace {

using decision_e2e::Server;
using decision_e2e::tail;

json mk_req(const std::vector<int32_t>& prompt, int n_predict, double temp = 0.0, int seed = 42, bool ignore_eos = true) {
    return { {"prompt",prompt}, {"n_predict",n_predict}, {"temperature",temp}, {"seed",seed},
             {"return_tokens",true}, {"ignore_eos",ignore_eos} };
}
std::vector<int32_t> toks_of(const json& r) {
    std::vector<int32_t> o;
    if (r.is_object() && r.contains("tokens") && r["tokens"].is_array())
        for (const auto& v : r["tokens"]) o.push_back(v.get<int32_t>());
    return o;
}
int64_t draft_n_of(const json& r) {
    return r.is_object() && r.contains("timings") && r["timings"].is_object() && r["timings"].contains("draft_n")
        ? r["timings"]["draft_n"].get<int64_t>() : -1;
}
tiny::Tensor i64_t(const std::string& name, const std::vector<int64_t>& v) {
    tiny::Tensor t{ name, "I64", {(int64_t)v.size()}, {} };
    t.bytes.resize(v.size() * sizeof(int64_t)); std::memcpy(t.bytes.data(), v.data(), t.bytes.size()); return t;
}

json qwen_moe_tc(const char* mt, int64_t H, int64_t heads, int64_t kvh, int64_t hd,
                 int64_t lkh, int64_t lvh, int64_t lkd, int64_t lvd, int64_t ne, int64_t ffe) {
    return {
        {"model_type",mt}, {"vocab_size",320}, {"hidden_size",H}, {"num_hidden_layers",2},
        {"num_attention_heads",heads}, {"num_key_value_heads",kvh}, {"head_dim",hd},
        {"max_position_embeddings",2048}, {"rms_norm_eps",1e-6}, {"full_attention_interval",2},
        {"rope_parameters",{{"rope_type","default"},{"rope_theta",10000.0},{"partial_rotary_factor",0.5}}},
        {"layer_types",{"linear_attention","full_attention"}},
        {"linear_num_key_heads",lkh}, {"linear_num_value_heads",lvh},
        {"linear_key_head_dim",lkd}, {"linear_value_head_dim",lvd}, {"linear_conv_kernel_dim",4},
        {"num_experts",ne}, {"num_experts_per_tok",2}, {"moe_intermediate_size",ffe},
        {"shared_expert_intermediate_size",ffe}, {"tie_word_embeddings",false},
    };
}

void push_qwen_block(std::vector<tiny::Tensor>& ts, const std::string& p, bool full,
                     int64_t H, int64_t heads, int64_t kvh, int64_t hd,
                     int64_t lkh, int64_t lvh, int64_t lkd, int64_t lvd, int64_t ne, int64_t ffe, tiny::Rng& r) {
    if (full) {
        const int64_t q = heads * hd, kv = kvh * hd;
        ts.push_back(tiny::linear(p + "self_attn.q_proj.weight", 2*q, H, r));
        ts.push_back(tiny::linear(p + "self_attn.k_proj.weight", kv, H, r));
        ts.push_back(tiny::linear(p + "self_attn.v_proj.weight", kv, H, r));
        ts.push_back(tiny::linear(p + "self_attn.o_proj.weight", H, q, r, 0.5f));
        ts.push_back(tiny::noise(p + "self_attn.q_norm.weight", {hd}, r, 0.1f));
        ts.push_back(tiny::noise(p + "self_attn.k_norm.weight", {hd}, r, 0.1f));
    } else {
        const int64_t vd = lvh * lvd, cd = 2 * lkh * lkd + vd;
        ts.push_back(tiny::linear(p + "linear_attn.in_proj_qkv.weight", cd, H, r));
        ts.push_back(tiny::linear(p + "linear_attn.in_proj_z.weight", vd, H, r));
        ts.push_back(tiny::linear(p + "linear_attn.in_proj_a.weight", lvh, H, r));
        ts.push_back(tiny::linear(p + "linear_attn.in_proj_b.weight", lvh, H, r));
        ts.push_back(tiny::noise(p + "linear_attn.conv1d.weight", {cd,1,4}, r, 0.5f));
        ts.push_back(tiny::noise(p + "linear_attn.A_log", {lvh}, r, 0.5f, 1.0f, "F32"));
        ts.push_back(tiny::noise(p + "linear_attn.dt_bias", {lvh}, r, 0.3f, 1.0f, "F32"));
        ts.push_back(tiny::noise(p + "linear_attn.norm.weight", {lvd}, r, 0.1f, 1.0f));
        ts.push_back(tiny::linear(p + "linear_attn.out_proj.weight", H, vd, r, 0.5f));
    }
    ts.push_back(tiny::linear(p + "mlp.gate.weight", ne, H, r));
    ts.push_back(tiny::noise(p + "mlp.experts.gate_up_proj", {ne,2*ffe,H}, r, std::sqrt(3.0f/H)));
    ts.push_back(tiny::noise(p + "mlp.experts.down_proj", {ne,H,ffe}, r, 0.5f*std::sqrt(3.0f/ffe)));
    ts.push_back(tiny::linear(p + "mlp.shared_expert.gate_proj.weight", ffe, H, r));
    ts.push_back(tiny::linear(p + "mlp.shared_expert.up_proj.weight", ffe, H, r));
    ts.push_back(tiny::linear(p + "mlp.shared_expert.down_proj.weight", H, ffe, r, 0.5f));
    ts.push_back(tiny::linear(p + "mlp.shared_expert_gate.weight", 1, H, r));
}

bool write_qwen35_moe(const std::string& dir) {
    tiny::Rng r(102); const int64_t H = 128, ne = 4, ffe = 128;
    json c = { {"architectures",{"Qwen3_5MoeForConditionalGeneration"}}, {"model_type","qwen3_5_moe"},
               {"text_config", qwen_moe_tc("qwen3_5_moe_text", H, 2, 1, 128, 2, 4, 32, 32, ne, ffe)}, {"eos_token_id",(int)tiny::kEndOfText} };
    const std::string m = "model.language_model.";
    std::vector<tiny::Tensor> ts = { tiny::noise(m + "embed_tokens.weight", {320,H}, r, 1.0f) };
    for (int l = 0; l < 2; ++l) {
        const std::string p = m + "layers." + std::to_string(l) + ".";
        ts.push_back(tiny::noise(p + "input_layernorm.weight", {H}, r, 0.1f));
        ts.push_back(tiny::noise(p + "post_attention_layernorm.weight", {H}, r, 0.1f));
        push_qwen_block(ts, p, l == 1, H, 2, 1, 128, 2, 4, 32, 32, ne, ffe, r);
    }
    ts.push_back(tiny::noise(m + "norm.weight", {H}, r, 0.1f));
    ts.push_back(tiny::linear("lm_head.weight", 320, H, r, 2.0f));
    return tiny::write_checkpoint(dir, c, ts);
}

bool write_qwen4_moe(const std::string& dir, bool with_qsa = true) {
    tiny::Rng r(103); const int64_t H = 64, hc = 4, HN = 256, lr = 16, ne = 4, ffe = 64, pd = 16, ih = 2, ihd = 32;
    json tc = qwen_moe_tc("qwen4_moe_text", H, 4, 2, 32, 2, 4, 16, 16, ne, ffe);
    tc.update({ {"hc_count",hc}, {"hc_lowrank",lr}, {"ple_layer_ids",{2}}, {"ple_embed_dim",4*pd},
                {"ngram_size",3}, {"heads_per_ngram",2}, {"split_ngram_parts",1}, {"ngram_vocab_size_base",32},
                {"make_ngram_vocab_size_divisible_by",1}, {"ple_conv_kernel_size",3} });
    if (with_qsa)
        tc.update({ {"indexer_n_heads",ih}, {"indexer_head_dim",ihd}, {"indexer_compress_ratio",4}, {"indexer_budget",64} });
    const std::string m = "model.language_model.";
    std::vector<tiny::Tensor> ts = { tiny::noise(m + "embed_tokens.weight", {320,H}, r, 1.0f) };
    auto push_hc = [&](const std::string& p, bool inj) {
        ts.push_back(tiny::noise(p + "hc_norm.weight", {HN}, r, 0.1f));
        ts.push_back(tiny::linear(p + "input_mix_weight_down.weight", lr, HN, r, 0.3f));
        ts.push_back(tiny::linear(p + "input_mix_weight_up.weight", HN, lr, r, 0.3f));
        if (inj) ts.push_back(tiny::linear(p + "block_inject_weight.weight", hc, HN, r, 0.3f));
    };
    for (int l = 0; l < 2; ++l) {
        const std::string p = m + "layers." + std::to_string(l) + ".";
        if (l == 1) {
            ts.push_back(tiny::noise(p + "ple.ple_embedding.ngram_embedding.shard_0.weight", {168,pd}, r, 0.3f));
            ts.push_back(i64_t(p + "ple.ple_embedding.layer_multipliers", {1315423911ll, 2654435761ll, 2246822519ll}));
            ts.push_back(i64_t(p + "ple.ple_embedding.ngram_heads_vocab_sizes", {37, 41, 43, 47}));
            ts.push_back(i64_t(p + "ple.ple_embedding.ngram_heads_offsets", {0, 37, 78, 121}));
            ts.push_back(tiny::linear(p + "ple.key_proj.weight", HN, 4*pd, r, 0.3f));
            ts.push_back(tiny::linear(p + "ple.value_proj.weight", H, 4*pd, r, 0.3f));
            for (const char* nm : { "norm_key", "norm_query", "norm_conv" })
                ts.push_back(tiny::noise(p + "ple." + nm + ".weight", {HN}, r, 0.1f, 0.0f, "F32"));
            ts.push_back(tiny::noise(p + "ple.conv1d.weight", {HN,1,3}, r, 0.3f));
            if (with_qsa) {
                ts.push_back(tiny::linear(p + "self_attn.indexer.index_qk_proj.weight", (ih+1)*ihd, H, r, 0.3f));
                ts.push_back(tiny::noise(p + "self_attn.indexer.q_layernorm.weight", {ihd}, r, 0.1f));
                ts.push_back(tiny::noise(p + "self_attn.indexer.k_layernorm.weight", {ihd}, r, 0.1f));
            }
        }
        push_hc(p + "attn_hyper_connection.", true); push_hc(p + "mlp_hyper_connection.", true);
        push_qwen_block(ts, p, l == 1, H, 4, 2, 32, 2, 4, 16, 16, ne, ffe, r);
    }
    push_hc(m + "hyper_connection_mixer.", false);
    ts.push_back(tiny::linear("lm_head.weight", 320, H, r, 2.0f));
    return tiny::write_checkpoint(dir, { {"architectures",{"Qwen4MoeForConditionalGeneration"}}, {"model_type","qwen4_moe"},
                                         {"text_config",tc}, {"eos_token_id",(int)tiny::kEndOfText} }, ts);
}

bool write_diffusion_gemma(const std::string& dir) {
    tiny::Rng r(104); const int64_t H = 64, heads = 4, kvh = 2, hd = 32, ghd = 64, gkv = 1, ff = 128, ne = 4, ffe = 64;
    json c = {
        {"architectures",{"DiffusionGemmaForBlockDiffusion"}}, {"model_type","diffusion_gemma"}, {"vocab_size",320},
        {"hidden_size",H}, {"intermediate_size",ff}, {"num_hidden_layers",2}, {"num_attention_heads",heads},
        {"num_key_value_heads",kvh}, {"head_dim",hd}, {"global_head_dim",ghd}, {"num_global_key_value_heads",gkv},
        {"sliding_window",16}, {"layer_types",{"sliding_attention","full_attention"}}, {"max_position_embeddings",2048},
        {"rms_norm_eps",1e-6}, {"final_logit_softcapping",30.0}, {"num_experts",ne}, {"top_k_experts",4},
        {"moe_intermediate_size",ffe}, {"hidden_activation","gelu_pytorch_tanh"}, {"tie_word_embeddings",true},
        {"eos_token_id",(int)tiny::kEndOfText},
        {"rope_parameters",{ {"sliding_attention",{{"rope_type","default"},{"rope_theta",10000.0}}},
                             {"full_attention",{{"rope_type","proportional"},{"rope_theta",1000000.0},{"partial_rotary_factor",0.25}}} }},
    };
    const std::string m = "model.decoder.";
    std::vector<tiny::Tensor> ts = { tiny::noise(m + "embed_tokens.weight", {320,H}, r, 0.35f) };
    for (int l = 0; l < 2; ++l) {
        const std::string p = m + "layers." + std::to_string(l) + ".";
        const int64_t lhd = l ? ghd : hd, lkv = (l ? gkv : kvh) * lhd;
        for (const char* nm : { "input_layernorm", "pre_feedforward_layernorm", "pre_feedforward_layernorm_2" })
            ts.push_back(tiny::noise(p + nm + ".weight", {H}, r, 0.1f, 1.0f));
        for (const char* nm : { "post_attention_layernorm", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "post_feedforward_layernorm" })
            ts.push_back(tiny::noise(p + nm + ".weight", {H}, r, 0.05f, 0.4f));
        ts.push_back(tiny::linear(p + "self_attn.q_proj.weight", heads*lhd, H, r));
        ts.push_back(tiny::linear(p + "self_attn.k_proj.weight", lkv, H, r));
        if (!l) ts.push_back(tiny::linear(p + "self_attn.v_proj.weight", lkv, H, r));
        ts.push_back(tiny::linear(p + "self_attn.o_proj.weight", H, heads*lhd, r));
        ts.push_back(tiny::noise(p + "self_attn.q_norm.weight", {lhd}, r, 0.1f, 1.0f));
        ts.push_back(tiny::noise(p + "self_attn.k_norm.weight", {lhd}, r, 0.1f, 1.0f));
        ts.push_back(tiny::linear(p + "mlp.gate_proj.weight", ff, H, r));
        ts.push_back(tiny::linear(p + "mlp.up_proj.weight", ff, H, r));
        ts.push_back(tiny::linear(p + "mlp.down_proj.weight", H, ff, r));
        ts.push_back(tiny::linear(p + "router.proj.weight", ne, H, r));
        ts.push_back(tiny::noise(p + "router.scale", {H}, r, 0.1f, 1.0f));
        ts.push_back(tiny::noise(p + "router.per_expert_scale", {ne}, r, 0.1f, 1.0f));
        for (int64_t e = 0; e < ne; ++e) {
            const std::string ep = p + "experts." + std::to_string(e) + ".";
            ts.push_back(tiny::linear(ep + "gate_proj.weight", ffe, H, r));
            ts.push_back(tiny::linear(ep + "up_proj.weight", ffe, H, r));
            ts.push_back(tiny::linear(ep + "down_proj.weight", H, ffe, r));
        }
        ts.push_back(tiny::noise(p + "layer_scalar", {1}, r, 0.1f, 1.0f));
    }
    ts.push_back(tiny::noise(m + "norm.weight", {H}, r, 1.0f));
    return tiny::write_checkpoint(dir, c, ts);
}

bool write_nemotron_lightning(const std::string& dir) {
    tiny::Rng r(105); const int64_t H = 64, heads = 4, kvh = 2, hd = 32, mh = 8, mhd = 16, mg = 2, st = 16, W = 128, GN = 32, ne = 4, ffe = 64;
    const std::vector<std::string> kinds = { "mamba", "moe", "mamba", "moe", "attention", "moe" };
    json c = {
        {"architectures",{"NemotronHForCausalLM"}}, {"model_type","nemotron_h"}, {"vocab_size",320}, {"hidden_size",H},
        {"num_hidden_layers",6}, {"num_attention_heads",heads}, {"num_key_value_heads",kvh}, {"head_dim",hd},
        {"max_position_embeddings",2048}, {"layer_norm_epsilon",1e-5}, {"layers_block_type",kinds},
        {"mamba_num_heads",mh}, {"mamba_head_dim",mhd}, {"n_groups",mg}, {"ssm_state_size",st}, {"conv_kernel",4},
        {"use_conv_bias",true}, {"mamba_proj_bias",false}, {"use_bias",false}, {"mamba_hidden_act","silu"},
        {"mlp_hidden_act","relu2"}, {"mlp_bias",false}, {"attention_bias",false}, {"n_routed_experts",ne},
        {"num_experts_per_tok",2}, {"moe_intermediate_size",ffe}, {"moe_latent_size",nullptr}, {"n_shared_experts",1},
        {"moe_shared_expert_intermediate_size",ffe}, {"n_group",1}, {"topk_group",1}, {"norm_topk_prob",true},
        {"routed_scaling_factor",2.5}, {"residual_in_fp32",false}, {"tie_word_embeddings",false}, {"eos_token_id",(int)tiny::kEndOfText},
    };
    const std::string bb = "backbone.";
    std::vector<tiny::Tensor> ts = { tiny::noise(bb + "embeddings.weight", {320,H}, r, 1.0f) };
    for (size_t l = 0; l < kinds.size(); ++l) {
        const std::string p = bb + "layers." + std::to_string(l) + ".", mx = p + "mixer.";
        ts.push_back(tiny::noise(p + "norm.weight", {H}, r, 0.1f, 1.0f));
        if (kinds[l] == "mamba") {
            ts.push_back(tiny::linear(mx + "in_proj.weight", 2*W+2*GN+mh, H, r));
            ts.push_back(tiny::noise(mx + "conv1d.weight", {W+2*GN,1,4}, r, 0.3f));
            ts.push_back(tiny::noise(mx + "conv1d.bias", {W+2*GN}, r, 0.1f));
            ts.push_back(tiny::noise(mx + "A_log", {mh}, r, 0.3f, 0.5f, "F32"));
            ts.push_back(tiny::noise(mx + "dt_bias", {mh}, r, 0.3f, 0.5f, "F32"));
            ts.push_back(tiny::noise(mx + "D", {mh}, r, 0.1f, 1.0f, "F32"));
            ts.push_back(tiny::noise(mx + "norm.weight", {W}, r, 0.1f, 1.0f, "F32"));
            ts.push_back(tiny::linear(mx + "out_proj.weight", H, W, r, 0.5f));
        } else if (kinds[l] == "attention") {
            ts.push_back(tiny::linear(mx + "q_proj.weight", heads*hd, H, r));
            ts.push_back(tiny::linear(mx + "k_proj.weight", kvh*hd, H, r));
            ts.push_back(tiny::linear(mx + "v_proj.weight", kvh*hd, H, r));
            ts.push_back(tiny::linear(mx + "o_proj.weight", H, heads*hd, r, 0.5f));
        } else {
            ts.push_back(tiny::linear(mx + "gate.weight", ne, H, r));
            ts.push_back(tiny::noise(mx + "gate.e_score_correction_bias", {ne}, r, 0.1f, 0.0f, "F32"));
            for (int64_t e = 0; e < ne; ++e) {
                const std::string ep = mx + "experts." + std::to_string(e) + ".";
                ts.push_back(tiny::linear(ep + "up_proj.weight", ffe, H, r));
                ts.push_back(tiny::linear(ep + "down_proj.weight", H, ffe, r, 0.4f));
            }
            ts.push_back(tiny::linear(mx + "shared_experts.up_proj.weight", ffe, H, r));
            ts.push_back(tiny::linear(mx + "shared_experts.down_proj.weight", H, ffe, r, 0.4f));
        }
    }
    ts.push_back(tiny::noise(bb + "norm_f.weight", {H}, r, 0.1f, 1.0f));
    ts.push_back(tiny::linear("lm_head.weight", 320, H, r, 2.0f));
    return tiny::write_checkpoint(dir, c, ts);
}

bool write_qwen3(const std::string& dir, uint64_t seed = 106, bool bias_eos = false, int64_t H = 64) {
    tiny::Rng r(seed); const int64_t q = 128, kv = 64, hd = 32, ff = H * 2;
    json c = {
        {"architectures",{"Qwen3ForCausalLM"}}, {"model_type","qwen3"}, {"vocab_size",320}, {"hidden_size",H},
        {"intermediate_size",ff}, {"num_hidden_layers",2}, {"num_attention_heads",4}, {"num_key_value_heads",2},
        {"head_dim",hd}, {"max_position_embeddings",2048}, {"rms_norm_eps",1e-6}, {"hidden_act","silu"},
        {"rope_parameters",{{"rope_type","default"},{"rope_theta",10000.0}}}, {"attention_bias",false},
        {"use_sliding_window",false}, {"tie_word_embeddings",false}, {"eos_token_id",(int)tiny::kEndOfText},
    };
    std::vector<tiny::Tensor> ts = { tiny::noise("model.embed_tokens.weight", {320,H}, r, 1.0f) };
    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back(tiny::noise(p + "input_layernorm.weight", {H}, r, 0.1f, 1.0f));
        ts.push_back(tiny::linear(p + "self_attn.q_proj.weight", q, H, r));
        ts.push_back(tiny::linear(p + "self_attn.k_proj.weight", kv, H, r));
        ts.push_back(tiny::linear(p + "self_attn.v_proj.weight", kv, H, r));
        ts.push_back(tiny::linear(p + "self_attn.o_proj.weight", H, q, r, 0.5f));
        ts.push_back(tiny::noise(p + "self_attn.q_norm.weight", {hd}, r, 0.1f, 1.0f));
        ts.push_back(tiny::noise(p + "self_attn.k_norm.weight", {hd}, r, 0.1f, 1.0f));
        ts.push_back(tiny::noise(p + "post_attention_layernorm.weight", {H}, r, 0.1f, 1.0f));
        ts.push_back(tiny::linear(p + "mlp.gate_proj.weight", ff, H, r));
        ts.push_back(tiny::linear(p + "mlp.up_proj.weight", ff, H, r));
        ts.push_back(tiny::linear(p + "mlp.down_proj.weight", H, ff, r, 0.5f));
    }
    ts.push_back(tiny::noise("model.norm.weight", {H}, r, 0.1f, 1.0f));
    tiny::Tensor head = tiny::linear("lm_head.weight", 320, H, r, 2.0f);
    if (bias_eos) for (int64_t j = 0; j < H; ++j) rad_store_f32(head.bytes.data(), RAD_BF16, (int64_t)tiny::kEndOfText * H + j, 0.35f);
    ts.push_back(std::move(head));
    return tiny::write_checkpoint(dir, c, ts);
}

bool write_mistrallarge5(const std::string& dir, bool flash = false, uint64_t seed = 107) {
    tiny::Rng r(seed);
    const int64_t E = 128, n_head = 2, hd = 256, idx_h = 2, idx_d = 128, dense_ff = 128;
    const int64_t gh = 4, gk = 32, gv = 32, gn = 2, gcw = 4, ne = 4, topk = 2, lat = 128, eff = 128, shff = 128, S = 3;
    json gdp_j = { {"n_qk_heads",gh}, {"n_v_heads",gh}, {"qk_head_dim",gk}, {"v_head_dim",gv},
                   {"conv_kernel_size",gcw}, {"output_gate","mamba2"}, {"num_householder",gn},
                   {"decay",{{"activation","softplus"}}} };
    if (flash) gdp_j["decay"]["lower_bound"] = -20.0;
    json c = {
        {"architectures",{"MistralLarge5ForCausalLM"}}, {"model_type","mistral"}, {"vocab_size",320},
        {"hidden_size",E}, {"intermediate_size",dense_ff}, {"num_hidden_layers",4},
        {"num_attention_heads",n_head}, {"num_key_value_heads",1}, {"head_dim",hd},
        {"max_position_embeddings",4096}, {"rms_norm_eps",1e-5}, {"rope_theta",10000.0},
        {"hybrid_layer_pattern","M-*E"}, {"layer_naming_convention","megatron"},
        {"tied_embeddings",false}, {"tie_word_embeddings",false}, {"nope","nope"},
        {"ffn_type","squared_relu"}, {"squared_relu_tanh_clamp_scale",16.0}, {"unemb_logits_in_fp32",true},
        {"dsa",{{"topk",2048},{"n_heads",idx_h},{"head_dim",idx_d},{"rope_head_dim",0},
                {"norm_eps",1e-6},{"sharing",{"off","off","full","off"}},{"fp8_kv_cache",false}}},
        {"gdp",gdp_j},
        {"moe",{{"num_experts",ne},{"num_experts_per_tok",topk},{"num_expert_groups",1},
                {"num_expert_groups_per_tok",1},{"route_every_n",1},{"routed_scale",2.0},
                {"expert_hidden_dim",eff},{"num_shared_experts",1},{"expert_latent_dim",lat},
                {"expert_latent_rms_norm",true},{"shortcut_moe_pos1",true},
                {"renorm_strategy","NORMALIZED_SIGMOID"},{"use_load_balancing_bias",true},
                {"router_bias_space",flash ? "logit" : "score"}}},
        {"residual",{{"wide_residual",{{"num_residuals",S},{"wide_embedding",false},
                     {"retention",{{"max_forget",0.1}}}}}}},
        {"eos_token_id",(int)tiny::kEndOfText},
    };
    auto add_wr = [&](std::vector<tiny::Tensor>& ts, const std::string& p, const char* conn, const char* norm) {
        ts.push_back(tiny::noise(p + conn + ".reader.read_logit", {S}, r, 0.2f, 0.0f, "F32"));
        ts.push_back(tiny::noise(p + norm + ".weight", {E}, r, 0.1f, 1.0f, "F32"));
        ts.push_back(tiny::noise(p + conn + ".writer.write_logit", {S}, r, 0.2f, 0.0f, "F32"));
        ts.push_back(tiny::noise(p + conn + ".writer.discount.retention_logit", {S}, r, 0.2f, 1.0f, "F32"));
    };
    std::vector<tiny::Tensor> ts = { tiny::noise("tok_embeddings.weight", {320,E}, r, 0.8f) };
    /* Block 0: M- (layer 0 = GDP, layer 1 = dense clamped-ReLU^2 FFN) */
    add_wr(ts, "layers.0.", "attention_connection", "attention_norm");
    ts.push_back(tiny::linear("layers.0.attention.wq.weight", gh*gk, E, r));
    ts.push_back(tiny::linear("layers.0.attention.wk.weight", gh*gn*gk, E, r));
    ts.push_back(tiny::linear("layers.0.attention.wv.weight", gh*gn*gv, E, r));
    ts.push_back(tiny::linear("layers.0.attention.wo_gate.weight", gh*gv, E, r));
    ts.push_back(tiny::linear("layers.0.attention.w_decay.weight", gh, E, r));
    ts.push_back(tiny::linear("layers.0.attention.w_beta.weight", gh*gn, E, r));
    ts.push_back(tiny::noise("layers.0.attention.q_conv1d.weight", {gh*gk, gcw}, r, 0.3f));
    ts.push_back(tiny::noise("layers.0.attention.k_conv1d.weight", {gh*gn*gk, gcw}, r, 0.3f));
    ts.push_back(tiny::noise("layers.0.attention.v_conv1d.weight", {gh*gn*gv, gcw}, r, 0.3f));
    ts.push_back(tiny::noise("layers.0.attention.decay.A_log", {gh}, r, 0.3f, 0.2f, "F32"));
    ts.push_back(tiny::noise("layers.0.attention.decay.dt_bias", {gh}, r, 0.3f, 0.2f, "F32"));
    ts.push_back(tiny::noise("layers.0.attention.o_norm.weight", {gh*gv}, r, 0.1f, 1.0f, "F32"));
    ts.push_back(tiny::linear("layers.0.attention.wo.weight", E, gh*gv, r, 0.5f));
    add_wr(ts, "layers.1.", "ffn_connection", "ffn_norm");
    ts.push_back(tiny::linear("layers.1.ffn.ffn.w1.weight", dense_ff, E, r));
    ts.push_back(tiny::linear("layers.1.ffn.ffn.w2.weight", E, dense_ff, r, 0.5f));
    /* Block 1: *E (layer 2 = SDSA + shortcut latent MoE) */
    add_wr(ts, "layers.2.", "attention_connection", "attention_norm");
    ts.push_back(tiny::noise("layers.2.shortcut_moe_reader.read_logit", {S}, r, 0.2f, 0.0f, "F32"));
    ts.push_back(tiny::noise("layers.2.shortcut_moe_pre_norm.weight", {E}, r, 0.1f, 1.0f, "F32"));
    ts.push_back(tiny::linear("layers.2.attention.wq.weight", n_head*hd, E, r));
    ts.push_back(tiny::linear("layers.2.attention.wk.weight", hd, E, r));
    ts.push_back(tiny::linear("layers.2.attention.wv.weight", hd, E, r));
    ts.push_back(tiny::linear("layers.2.attention.wo.weight", E, n_head*hd, r, 0.5f));
    ts.push_back(tiny::noise("layers.2.attention.indexer.q_input_norm.weight", {E}, r, 0.1f, 1.0f, "F32"));
    ts.push_back(tiny::noise("layers.2.attention.indexer.q_input_norm.bias", {E}, r, 0.05f, 0.0f, "F32"));
    ts.push_back(tiny::linear("layers.2.attention.indexer.wq_b.weight", idx_h*idx_d, E, r));
    ts.push_back(tiny::linear("layers.2.attention.indexer.wk.weight", idx_d, E, r));
    ts.push_back(tiny::linear("layers.2.attention.indexer.weights_proj.weight", idx_h, E, r));
    ts.push_back(tiny::noise("layers.2.attention.indexer.k_norm.weight", {idx_d}, r, 0.1f, 1.0f, "F32"));
    ts.push_back(tiny::noise("layers.2.attention.indexer.k_norm.bias", {idx_d}, r, 0.05f, 0.0f, "F32"));
    add_wr(ts, "layers.2.", "ffn_connection", "ffn_norm");
    ts.push_back(tiny::linear("layers.2.routed_expert_down_proj.weight", lat, E, r));
    ts.push_back(tiny::linear("layers.2.gate.weight", ne, E, r));
    ts.push_back(tiny::noise("layers.2.router_biases", {ne}, r, 0.1f, 0.0f, "F32"));
    for (int64_t e = 0; e < ne; ++e) {
        const std::string ep = "layers.2.experts." + std::to_string(e) + ".";
        ts.push_back(tiny::linear(ep + "w1.weight", eff, lat, r));
        ts.push_back(tiny::linear(ep + "w2.weight", lat, eff, r, 0.4f));
    }
    ts.push_back(tiny::noise("layers.2.routed_expert_norm.weight", {lat}, r, 0.1f, 1.0f, "F32"));
    ts.push_back(tiny::linear("layers.2.routed_expert_up_proj.weight", E, lat, r, 0.4f));
    ts.push_back(tiny::linear("layers.2.shared_experts.w1.weight", shff, E, r));
    ts.push_back(tiny::linear("layers.2.shared_experts.w2.weight", E, shff, r, 0.4f));
    ts.push_back(tiny::noise("wide_residual_readout.read_logit", {S}, r, 0.2f, 0.0f, "F32"));
    ts.push_back(tiny::noise("norm.weight", {E}, r, 0.1f, 1.0f, "F32"));
    ts.push_back(tiny::linear("output.weight", 320, E, r, 2.0f));
    return tiny::write_checkpoint(dir, c, ts);
}

void check_parity(const char* label, const std::string& model, const std::vector<std::string>& ss_args,
                  const std::vector<int32_t>& prompt, int n_predict, bool sample = false, bool check_eos = false) {
    std::vector<std::string> base = { "--num-speculative-tokens", "0", "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512", "--max-num-batched-tokens", "256" };
    std::vector<std::string> spec(base.begin() + 2, base.end());
    spec.insert(spec.end(), ss_args.begin(), ss_args.end());
    Server plain, sp; REQUIRE(plain.start(model, base)); REQUIRE(sp.start(model, spec));
    int sa = 0, sb = 0; const json req = mk_req(prompt, n_predict, 0.0, 42, !check_eos);
    const json a = decision_e2e::call(plain.port, "POST", "/completion", req, &sa);
    const json b = decision_e2e::call(sp.port,    "POST", "/completion", req, &sb);
    CHECK(sa == 200 && sb == 200);
    const auto ta = toks_of(a), tb = toks_of(b);
    if (ta != tb) std::fprintf(stderr, "    %s mismatch: plain(%zu) vs spec(%zu)\n", label, ta.size(), tb.size());
    CHECK(ta == tb);
    if (!check_eos) CHECK_EQ((int)ta.size(), n_predict); else CHECK(!ta.empty());
    CHECK(draft_n_of(b) > 0);
    if (sample) {
        int ss = 0;
        const json rs = decision_e2e::call(sp.port, "POST", "/completion", mk_req(prompt, 12, 0.8, 123, true), &ss);
        CHECK(ss == 200 && toks_of(rs).size() == 12 && draft_n_of(rs) > 0);
    }
    CHECK(plain.stop() == 0 && sp.stop() == 0);
}

void check_both(const char* tag, const std::string& model, const std::string& adir,
                const std::vector<int32_t>& prompt, int n_predict, bool sc = false, bool st = false) {
    check_parity((std::string(tag) + "_chain").c_str(), model, { "--solospec-adapter", adir, "--solospec-tree", "off" }, prompt, n_predict, sc);
    check_parity((std::string(tag) + "_tree").c_str(),  model, { "--solospec-adapter", adir, "--solospec-tree", "on", "--solospec-tree-nodes", "6" }, prompt, n_predict, st);
}

}  /* namespace */

TEST(solospec_e2e_qwen35_dense_chain_litetree_a_and_sampling) {
    tiny::TempDir d("ss_e2e_q35"); REQUIRE(d.ok());
    const std::string model = mk_dir(d.path, "m"), adir = mk_dir(d.path, "a"), lt = mk_dir(adir, "litetree");
    tiny::Qwen35 s; s.layers = 2; s.hidden = 64; s.heads = 4; s.kv_heads = 2; s.head_dim = 32; s.ffn = 128; s.vocab = 320; s.interval = 2;
    REQUIRE(tiny::write_qwen35(model, s));
    const json ss = { {"block_size",6}, {"mask_token_id",258} };
    REQUIRE(write_adapter(adir, lora_cfg({"o_proj","out_proj"}), {
        {"base_model.model.model.language_model.layers.0.linear_attn.out_proj",{64,64}},
        {"base_model.model.model.language_model.layers.1.self_attn.o_proj",{64,128}} }, 4, 0.05f, 11, &ss));
    REQUIRE(write_lt_a(lt + "/head.safetensors", 64, 64, 8, 4, 16, 5, 4));
    check_both("qwen35", model, adir, tiny::byte_ids("SoloSpec Qwen3.8 dense parity check:"), 20, true, true);
}

TEST(solospec_e2e_qwen35_moe_fp8_chain_and_stock_tree) {
    tiny::TempDir d("ss_e2e_q35moe"); REQUIRE(d.ok());
    const std::string ckpt = mk_dir(d.path, "c"), adir = mk_dir(d.path, "a"), rcp = d.path + "/r.recipe", rad = d.path + "/m.rad";
    REQUIRE(write_qwen35_moe(ckpt));
    std::string rtxt;
    for (const char* w : { "blk.*.attn_qg.weight","blk.*.attn_k.weight","blk.*.attn_v.weight","blk.*.attn_output.weight",
                           "blk.*.ssm_inz.weight","blk.*.ssm_out.weight","blk.*.ffn_gate_up_exps.*.weight",
                           "blk.*.ffn_down_exps.*.weight","blk.*.ffn_gate_up_shexp.weight","blk.*.ffn_down_shexp.weight" })
        rtxt += std::string(w) + " rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n";
    rtxt += "output.weight rtn codes=i8 group=128 scale=bf16 clamp=sym rule=search\n";
    rtxt += "token_embd.weight rtn codes=i8 group=128 scale=bf16 clamp=sym rule=search\n";
    REQUIRE(tiny::write_text(rcp, rtxt));
    std::string clog;
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt, "-o", rad, "--kernels", "libref", "--recipe", rcp,
                           "--set", "quantization_config.quant_method=w8a8", "--set", "quantization_config.fmt=fwht128" },
                         decision_e2e::engine_env(), &clog, 120), 0);
    const json ss = { {"block_size",6}, {"mask_token_id",258}, {"moe_routing","shared"}, {"moe_top_k",2} };
    REQUIRE(write_adapter(adir, lora_cfg(".*(self_attn\\.o_proj|linear_attn\\.out_proj)$"), {
        {"base_model.model.model.language_model.layers.0.linear_attn.out_proj",{128,128}},
        {"base_model.model.model.language_model.layers.1.self_attn.o_proj",{128,256}} }, 4, 0.05f, 12, &ss));
    const auto prompt = tiny::byte_ids("SoloSpec Qwen3.5-MoE IQ8R fwht128:");
    check_both("qwen35moe", rad, adir, prompt, 18);
    /* Quantized token_embd.weight must also decode cleanly for learned LiteTree heads. */
    const std::string lt_head = d.path + "/lt_head.safetensors";
    REQUIRE(write_lt_a(lt_head, 128, 128, 8, 4, 16, 5, 4));
    check_parity("qwen35moe_qemb_litetree", rad,
                 { "--solospec-adapter", adir, "--solospec-tree", "on", "--solospec-tree-head", lt_head, "--solospec-tree-nodes", "6" },
                 prompt, 18);
}

TEST(solospec_e2e_qwen4_moe_chain_and_litetree_b) {
    tiny::TempDir d("ss_e2e_q4"); REQUIRE(d.ok());
    const std::string ckpt_qsa = mk_dir(d.path, "c_qsa"), rad_qsa = d.path + "/m_qsa.rad",
                      ckpt_noq = mk_dir(d.path, "c_noq"), rad_noq = d.path + "/m_noq.rad",
                      adir = mk_dir(d.path, "a"), lt = mk_dir(adir, "litetree");
    REQUIRE(write_qwen4_moe(ckpt_qsa, true));
    REQUIRE(write_qwen4_moe(ckpt_noq, false));
    std::string clog;
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt_qsa, "-o", rad_qsa, "--kernels", "libref" }, decision_e2e::engine_env(), &clog, 120), 0);
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt_noq, "-o", rad_noq, "--kernels", "libref" }, decision_e2e::engine_env(), &clog, 120), 0);
    const json ss = { {"block_size",6}, {"mask_token_id",258}, {"moe_routing","shared"}, {"moe_top_k",2}, {"litetree_nodes",6} };
    REQUIRE(write_adapter(adir, lora_cfg(".*(self_attn\\.(q|k|v|o)_proj|linear_attn\\.(in_proj_qkv|out_proj))$"), {
        {"base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv",{128,64}},
        {"base_model.model.model.language_model.layers.0.linear_attn.out_proj",{64,64}},
        {"base_model.model.model.language_model.layers.1.self_attn.q_proj",{256,64}},
        {"base_model.model.model.language_model.layers.1.self_attn.o_proj",{64,128}} }, 4, 0.05f, 13, &ss));
    REQUIRE(write_lt_b(lt + "/head.safetensors", 64, 64, 8, 4, 16, 5));
    const auto prompt = tiny::byte_ids("SoloSpec Qwen4 HyperConn PLE QSA test:");
    /* QSA model: SoloSpec chain works bit-identically; --solospec-tree on is refused cleanly. */
    check_parity("qwen4_qsa_chain", rad_qsa, { "--solospec-adapter", adir, "--solospec-tree", "off" }, prompt, 18);
    {
        std::string rlog;
        const int rc = tiny::run(decision_e2e::engine_argv(rad_qsa, {
            "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512", "--max-num-batched-tokens", "256",
            "--solospec-adapter", adir, "--solospec-tree", "on" }), decision_e2e::engine_env(), &rlog, 30);
        CHECK(rc != 0);
    }
    /* Non-QSA Qwen4: both chain and LiteTree B tree mode pass bit-identically. */
    check_both("qwen4_noqsa", rad_noq, adir, prompt, 18);
}

TEST(solospec_e2e_diffusion_gemma_moe_and_gemma4_dense) {
    tiny::TempDir d("ss_e2e_gemma"); REQUIRE(d.ok());
    const std::string dm = mk_dir(d.path, "dm"), da = mk_dir(d.path, "da"), gm = mk_dir(d.path, "gm"), ga = mk_dir(d.path, "ga");
    const auto prompt = tiny::byte_ids("SoloSpec DiffusionGemma SWA + MoE check:");
    const json acfg = lora_cfg(".*self_attn\\.(q|k|v|o)_proj$");
    REQUIRE(write_diffusion_gemma(dm));
    const json dss = { {"block_size",6}, {"draft_moe_topk",2} };
    REQUIRE(write_adapter(da, acfg, {
        {"base_model.model.model.decoder.layers.0.self_attn.q_proj",{128,64}}, {"base_model.model.model.decoder.layers.0.self_attn.o_proj",{64,128}},
        {"base_model.model.model.decoder.layers.1.self_attn.q_proj",{256,64}}, {"base_model.model.model.decoder.layers.1.self_attn.o_proj",{64,256}} }, 4, 0.05f, 14, &dss));
    check_both("diffgemma", dm, da, prompt, 18);

    tiny::Gemma4 gs; gs.layers = 2; gs.hidden = 64; gs.heads = 4; gs.kv_heads = 2; gs.head_dim = 32;
    gs.global_head_dim = 64; gs.global_kv_heads = 1; gs.ffn = 128; gs.window = 16; gs.interval = 2;
    REQUIRE(tiny::write_gemma4(gm, gs));
    const json gss = { {"block_size",6} };
    REQUIRE(write_adapter(ga, acfg, {
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj",{128,64}},
        {"base_model.model.model.language_model.layers.1.self_attn.o_proj",{64,256}} }, 4, 0.05f, 15, &gss));
    check_parity("gemma4_dense_tree", gm, { "--solospec-adapter", ga, "--solospec-tree", "on", "--solospec-tree-nodes", "6" }, prompt, 16);

    /* gemma4_bf16 plugin (quant_method=compressed-tensors without pack-quantized format) must
     * support SoloSpec; pack-quantized (CT-INT4) must be refused cleanly by probe(). */
    const std::string gbf_rad = d.path + "/gbf.rad", gct_rad = d.path + "/gct.rad";
    std::string glog;
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, gm, "-o", gbf_rad, "--kernels", "libref",
                           "--set", "quantization_config.quant_method=compressed-tensors" },
                         decision_e2e::engine_env(), &glog, 120), 0);
    check_parity("gemma4_bf16_tree", gbf_rad, { "--solospec-adapter", ga, "--solospec-tree", "on", "--solospec-tree-nodes", "6" }, prompt, 16);
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, gm, "-o", gct_rad, "--kernels", "libref",
                           "--set", "quantization_config.quant_method=compressed-tensors",
                           "--set", "quantization_config.format=pack-quantized" },
                         decision_e2e::engine_env(), &glog, 120), 0);
    {
        std::string rlog;
        const int rc = tiny::run(decision_e2e::engine_argv(gct_rad, {
            "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512", "--max-num-batched-tokens", "256",
            "--solospec-adapter", ga, "--solospec-tree", "off" }), decision_e2e::engine_env(), &rlog, 30);
        CHECK(rc != 0);
    }
}

TEST(solospec_e2e_nemotron_lightning_skip_layers_shared_moe_and_litetree_a) {
    tiny::TempDir d("ss_e2e_nemo"); REQUIRE(d.ok());
    const std::string model = mk_dir(d.path, "m"), adir = mk_dir(d.path, "a"), th = mk_dir(adir, "tree_head");
    REQUIRE(write_nemotron_lightning(model));
    const json ss = { {"block_size",6}, {"mask_token_id",18}, {"skip_layers",{3}}, {"moe_routing","shared"},
                      {"moe_top_k",2}, {"moe_shared_row_weights",{1.0,0.9,0.8,0.7,0.6,0.5}},
                      {"moe_shared_reserved",{{0,1}}}, {"moe_shared_weight_power",0.8} };
    REQUIRE(write_adapter(adir, lora_cfg(".*mixer\\.(q|k|v|o|in|out)_proj$"), {
        {"base_model.model.backbone.layers.0.mixer.in_proj",{328,64}}, {"base_model.model.backbone.layers.0.mixer.out_proj",{64,128}},
        {"base_model.model.backbone.layers.4.mixer.q_proj",{128,64}},  {"base_model.model.backbone.layers.4.mixer.o_proj",{64,128}} }, 4, 0.05f, 16, &ss));
    REQUIRE(write_lt_a(th + "/model.safetensors", 64, 64, 8, 4, 16, 5, 4));
    check_both("nemotron", model, adir, tiny::byte_ids("SoloSpec Nemotron-3.5-Lightning Mamba2:"), 18);
}

TEST(solospec_e2e_qwen3_dense_chain_tree_rejections_and_eos) {
    tiny::TempDir d("ss_e2e_q3"); REQUIRE(d.ok());
    const std::string model = mk_dir(d.path, "m"), adir = mk_dir(d.path, "a"), bdir = mk_dir(d.path, "b"), em = mk_dir(d.path, "e");
    REQUIRE(write_qwen3(model, 106, false));
    const json acfg = lora_cfg({"q_proj","v_proj","o_proj"}), ss = { {"block_size",6}, {"mask_token_id",258} };
    const ModList mods = { {"base_model.model.model.layers.0.self_attn.q_proj",{128,64}},
                           {"base_model.model.model.layers.0.self_attn.o_proj",{64,128}},
                           {"base_model.model.model.layers.1.self_attn.v_proj",{64,64}} };
    REQUIRE(write_adapter(adir, acfg, mods, 4, 0.05f, 17, &ss));
    REQUIRE(write_adapter(bdir, acfg, mods, 4, 1.5f,  99, &ss));
    const auto prompt = tiny::byte_ids("SoloSpec Qwen3 dense + rejections test:");
    check_both("qwen3", model, adir, prompt, 20, true, false);
    check_parity("qwen3_forced_rejections_tree", model, { "--solospec-adapter", bdir, "--solospec-tree", "on", "--solospec-tree-nodes", "6" }, prompt, 20);
    REQUIRE(write_qwen3(em, 206, true));
    check_parity("qwen3_eos_in_block", em, { "--solospec-adapter", adir, "--solospec-tree", "on", "--solospec-tree-nodes", "6" }, prompt, 24, false, true);
    /* Internal __solospec__ LoRA must be hidden from /v1/models and refused by lora_acquire(). */
    {
        Server sp;
        REQUIRE(sp.start(model, { "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512",
                                  "--max-num-batched-tokens", "256", "--solospec-adapter", adir, "--solospec-tree", "off" }));
        int sm = 0, sc = 0;
        const json mods_r = decision_e2e::call(sp.port, "GET", "/v1/models", json::object(), &sm);
        CHECK_EQ(sm, 200);
        if (mods_r.contains("data") && mods_r["data"].is_array())
            for (const auto& item : mods_r["data"])
                CHECK(!item.contains("id") || item["id"] != "__solospec__");
        (void)decision_e2e::call(sp.port, "POST", "/v1/completions",
                                 { {"model","__solospec__"}, {"prompt","hello"}, {"max_tokens",4} }, &sc);
        CHECK_EQ(sc, 404);
        CHECK_EQ(sp.stop(), 0);
    }
    /* Non-SoloSpec server must refuse external load_lora_adapter("__solospec__") so slots cannot leak. */
    {
        Server plain_l;
        REQUIRE(plain_l.start(model, { "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512",
                                       "--max-num-batched-tokens", "256", "--max-loras", "1",
                                       "--lora-target-modules", "q_proj,v_proj,o_proj" }));
        int sl = 0;
        (void)decision_e2e::call(plain_l.port, "POST", "/v1/load_lora_adapter",
                                 { {"lora_name","__solospec__"}, {"lora_path", adir} }, &sl);
        CHECK_EQ(sl, 400);
        CHECK_EQ(plain_l.stop(), 0);
    }
    /* Qwen3 dense IQ8R (w8a8_fwht128) plugin claim + qwen3_gen trunk_i8h + SoloSpec chain parity. */
    {
        const std::string qm = mk_dir(d.path, "q3_iq8r"), qa = mk_dir(d.path, "q3_iq8r_a"),
                          rcp = d.path + "/q3.recipe", qrad = d.path + "/q3_iq8r.rad";
        REQUIRE(write_qwen3(qm, 306, false, 128));
        std::string rtxt;
        for (const char* w : { "blk.*.attn_qkv.weight", "blk.*.attn_output.weight",
                               "blk.*.ffn_gate_up.weight", "blk.*.ffn_down.weight" })
            rtxt += std::string(w) + " rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n";
        rtxt += "output.weight rtn codes=i8 group=128 scale=bf16 clamp=sym rule=search\n";
        REQUIRE(tiny::write_text(rcp, rtxt));
        std::string clog;
        REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, qm, "-o", qrad, "--kernels", "libref", "--recipe", rcp,
                               "--set", "quantization_config.quant_method=w8a8", "--set", "quantization_config.fmt=fwht128" },
                             decision_e2e::engine_env(), &clog, 120), 0);
        const ModList qmods = { {"base_model.model.model.layers.0.self_attn.o_proj",{128,128}},
                                {"base_model.model.model.layers.1.self_attn.o_proj",{128,128}} };
        REQUIRE(write_adapter(qa, lora_cfg({"o_proj"}), qmods, 4, 0.05f, 18, &ss));
        check_parity("qwen3_iq8r_chain", qrad, { "--solospec-adapter", qa, "--solospec-tree", "off" }, prompt, 16);
    }
    /* Startup refusals: --spec-ngram conflict & --max-num-batched-tokens < block_size */
    for (const std::vector<std::string>& bad : {
            std::vector<std::string>{ "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512",
                                      "--max-num-batched-tokens", "256", "--solospec-adapter", adir,
                                      "--spec-ngram", "4" },
            std::vector<std::string>{ "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512",
                                      "--max-num-batched-tokens", "4", "--solospec-adapter", adir,
                                      "--solospec-block-size", "6", "--solospec-carry-k", "2" } }) {
        std::string rlog;
        CHECK(tiny::run(decision_e2e::engine_argv(model, bad), decision_e2e::engine_env(), &rlog, 30) != 0);
    }
}

TEST(solospec_e2e_mistrallarge5_chain_parity_and_tree_refusal) {
    tiny::TempDir d("ss_e2e_ml5"); REQUIRE(d.ok());
    const auto prompt = tiny::byte_ids("SoloSpec MistralLarge5 NemoChonk parity:");
    /* (a) Nano-style BF16 trunk + rotated int8 routed experts, LoRA with language_model. prefix */
    {
        const std::string ckpt = mk_dir(d.path, "c_nano"), adir = mk_dir(d.path, "a_nano"),
                          rcp = d.path + "/nano.recipe", rad = d.path + "/nano.rad";
        REQUIRE(write_mistrallarge5(ckpt, false, 107));
        std::string rtxt;
        for (const char* w : { "blk.*.ffn_gate_up_exps.*.weight", "blk.*.ffn_down_exps.*.weight" })
            rtxt += std::string(w) + " rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n";
        REQUIRE(tiny::write_text(rcp, rtxt));
        std::string clog;
        REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt, "-o", rad, "--kernels", "libref", "--max-spec", "0", "--recipe", rcp },
                             decision_e2e::engine_env(), &clog, 120), 0);
        const json ss = { {"block_size",6}, {"mask_token_id",258}, {"moe_routing","shared"}, {"moe_top_k",2} };
        REQUIRE(write_adapter(adir, lora_cfg({"wo","w_decay","w_beta","routed_expert_down_proj","routed_expert_up_proj"}), {
            {"base_model.model.language_model.layers.0.attention.wo",{128,128}},
            {"base_model.model.language_model.layers.0.attention.w_decay",{4,128}},
            {"base_model.model.language_model.layers.0.attention.w_beta",{8,128}},
            {"base_model.model.language_model.layers.2.attention.wo",{128,512}},
            {"base_model.model.language_model.layers.2.routed_expert_down_proj",{128,128}},
            {"base_model.model.language_model.layers.2.routed_expert_up_proj",{128,128}} }, 4, 0.05f, 21, &ss));
        check_parity("ml5_nano_bf16_chain", rad, { "--solospec-adapter", adir, "--solospec-tree", "off" }, prompt, 18, true);
        /* --solospec-tree on must be refused cleanly (solospec_tree_ok == 0). */
        std::string rlog;
        const int rc = tiny::run(decision_e2e::engine_argv(rad, {
            "--no-prefix-cache", "--max-num-seqs", "2", "--max-model-len", "512", "--max-num-batched-tokens", "256",
            "--solospec-adapter", adir, "--solospec-tree", "on" }), decision_e2e::engine_env(), &rlog, 30);
        CHECK(rc != 0);
    }
    /* (b) Flash-style IQ8R fwht128 trunk + lower_bound=-20.0 + logit-space router bias */
    {
        const std::string ckpt = mk_dir(d.path, "c_flash"), adir = mk_dir(d.path, "a_flash"),
                          rcp = d.path + "/flash.recipe", rad = d.path + "/flash.rad";
        REQUIRE(write_mistrallarge5(ckpt, true, 108));
        std::string rtxt;
        for (const char* w : { "blk.*.gdp_in.weight", "blk.*.gdp_out.weight",
                               "blk.*.attn_qkv.weight", "blk.*.attn_output.weight", "blk.*.attn_idx_wq_b.weight",
                               "blk.*.ffn_up.weight", "blk.*.ffn_down.weight",
                               "blk.*.ffn_latent_in.weight", "blk.*.ffn_latent_out.weight",
                               "blk.*.ffn_up_shexp.weight", "blk.*.ffn_down_shexp.weight",
                               "blk.*.ffn_gate_up_exps.*.weight", "blk.*.ffn_down_exps.*.weight" })
            rtxt += std::string(w) + " rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search\n";
        REQUIRE(tiny::write_text(rcp, rtxt));
        std::string clog;
        REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt, "-o", rad, "--kernels", "libref", "--max-spec", "0", "--recipe", rcp,
                               "--set", "quantization_config.quant_method=w8a8", "--set", "quantization_config.fmt=fwht128" },
                             decision_e2e::engine_env(), &clog, 120), 0);
        const json ss = { {"block_size",6}, {"mask_token_id",258}, {"moe_routing","shared"}, {"moe_top_k",2} };
        REQUIRE(write_adapter(adir, lora_cfg({"wo","w_decay","w_beta","routed_expert_down_proj","routed_expert_up_proj"}), {
            {"base_model.model.layers.0.attention.wo",{128,128}},
            {"base_model.model.layers.0.attention.w_decay",{4,128}},
            {"base_model.model.layers.0.attention.w_beta",{8,128}},
            {"base_model.model.layers.2.attention.wo",{128,512}},
            {"base_model.model.layers.2.routed_expert_down_proj",{128,128}},
            {"base_model.model.layers.2.routed_expert_up_proj",{128,128}} }, 4, 0.05f, 22, &ss));
        check_parity("ml5_flash_iq8r_chain", rad, { "--solospec-adapter", adir, "--solospec-tree", "off" }, prompt, 18);
    }
}
