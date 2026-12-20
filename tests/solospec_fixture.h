/* solospec_fixture.h -- Shared synthetic PEFT adapter & LiteTree writers for SoloSpec tests. */
#pragma once
#include "tiny_model.h"

#include <sys/stat.h>
#include <string>
#include <utility>
#include <vector>

namespace ss_test {

inline std::string mk_dir(const std::string& base, const std::string& sub) {
    const std::string p = base + "/" + sub;
    ::mkdir(p.c_str(), 0755);
    return p;
}

inline Json lora_cfg(const Json& targets, int64_t r = 4, int64_t alpha = 8) {
    return { {"peft_type","LORA"}, {"r",r}, {"lora_alpha",alpha}, {"target_modules",targets}, {"bias","none"} };
}

using ModList = std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>>;

inline bool write_adapter(const std::string& dir, const Json& cfg, const ModList& mods,
                          int64_t rank, float amp = 0.25f, uint64_t seed = 17, const Json* ss = nullptr) {
    if (!tiny::write_text(dir + "/adapter_config.json", cfg.dump(2))) return false;
    if (ss && !tiny::write_text(dir + "/solospec_config.json", ss->dump(2))) return false;
    tiny::Rng rng(seed);
    std::vector<tiny::Tensor> ts;
    for (const auto& [name, dims] : mods) {
        ts.push_back(tiny::noise(name + ".lora_A.weight", { rank, dims.second }, rng, amp, 0.0f, "BF16"));
        ts.push_back(tiny::noise(name + ".lora_B.weight", { dims.first, rank }, rng, amp, 0.0f, "BF16"));
    }
    return tiny::write_safetensors(dir + "/adapter_model.safetensors", ts);
}

inline bool write_lt_a(const std::string& path, int64_t de, int64_t dh, int R, int mh, int hid,
                       int D, int K, uint64_t seed = 101, float alpha = 0.0f) {
    tiny::Rng rng(seed);
    const int sl = K + 1, in0 = 2 * K + 1 + D + 2 * sl + 1 + mh;
    auto f = [&](const char* n, std::vector<int64_t> sh, float a = 0.3f, float c = 0.0f) {
        return tiny::noise(n, sh, rng, a, c, "F32");
    };
    return tiny::write_safetensors(path, {
        f("Wu.weight",{R,de},0.4f), f("Wv.weight",{R,de},0.4f), f("Wh.weight",{R,dh},0.4f),
        f("w.weight",{de},0.4f), f("M.weight",{R,R}), f("Wm.weight",{mh,R}), f("q.weight",{2,sl}),
        f("g",{D},0.2f,0.5f), f("gh",{D},0.2f,0.5f), f("log_a",{D},0.2f), f("T",{D,K},0.2f,1.0f),
        f("eq",{D},0.2f), f("bn",{D},0.2f), f("mlp.0.weight",{hid,in0}), f("mlp.0.bias",{hid},0.1f),
        f("mlp.2.weight",{K+2,hid}), f("mlp.2.bias",{K+2},0.1f), f("alpha",{1},0.0f,alpha),
    });
}

inline bool write_lt_b(const std::string& path, int64_t de, int64_t dh, int R, int mh, int hid,
                       int D, uint64_t seed = 202) {
    tiny::Rng rng(seed);
    auto f = [&](const char* n, std::vector<int64_t> sh, float a = 0.3f, float c = 0.0f) {
        return tiny::noise(n, sh, rng, a, c, "F32");
    };
    return tiny::write_safetensors(path, {
        f("Wu.weight",{R,de},0.4f), f("Wv.weight",{R,de},0.4f), f("Wh.weight",{mh,dh},0.4f),
        f("w_unary.weight",{de},0.4f), f("pos_emb.weight",{D,mh}),
        f("scale_lp",{1},0.0f,0.85f), f("scale_bi",{1},0.0f,0.35f),
        f("mlp.0.weight",{hid,2+2*mh}), f("mlp.0.bias",{hid},0.1f),
        f("mlp.2.weight",{1,hid}), f("mlp.2.bias",{1},0.1f),
    });
}

}  /* namespace ss_test */
