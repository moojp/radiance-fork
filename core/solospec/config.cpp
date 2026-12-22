/* core/solospec/config.cpp -- SoloSpec configuration, artifact discovery, and safetensors target scan. */
#include "config.h"

#include "../format/safetensors.h"
#include "../text/tokenizer.h"
#include "rad_internal.h"
#include "util/json.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <sys/stat.h>

namespace rad {
namespace solospec {

namespace {

bool file_exists(const std::string& p) { struct stat sb{}; return !p.empty() && stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode); }
int fail(std::string* err, int rc, std::string msg) { if (err) *err = std::move(msg); return rc; }

int read_json(const std::string& path, Json* out, std::string* err) {
    std::string text;
    const int rst = read_text_file(path, text, kMaxContainerFile);
    if (rst == RAD_E_FORMAT) return fail(err, RAD_E_FORMAT, path + ": exceeds container JSON size limit");
    if (rst != RAD_OK) return fail(err, RAD_E_NOTFOUND, "cannot open " + path);
    bool over = false, deep = false;
    *out = Json::parse_container(text, &over, &deep);
    if (over || deep) return fail(err, RAD_E_FORMAT, path + ": " + Json::bound_why(over, deep));
    return (!out->is_discarded() && out->is_object())
        ? RAD_OK : fail(err, RAD_E_FORMAT, path + ": top-level value is not a JSON object");
}

bool j_int(const Json& j, const char* k, int* o) {
    auto it = j.find(k);
    if (it == j.end() || !it->is_number_integer()) return false;
    const int64_t v = it->get<int64_t>();
    if (v < INT_MIN || v > INT_MAX) return false;
    *o = (int)v;
    return true;
}
bool j_dbl(const Json& j, const char* k, double* o)     { auto it = j.find(k); if (it == j.end() || !it->is_number()) return false; *o = it->get<double>(); return true; }
bool j_str(const Json& j, const char* k, std::string* o){ auto it = j.find(k); if (it == j.end() || !it->is_string()) return false; *o = it->get<std::string>(); return true; }
bool j_bool(const Json& j, const char* k)               { auto it = j.find(k); return it != j.end() && it->is_boolean() && it->get<bool>(); }

bool parse_lora_leaf(std::string_view k, std::string* leaf_out) {
    if (k.ends_with(".default.weight")) k.remove_suffix(15);
    else if (k.ends_with(".weight"))    k.remove_suffix(7);
    else return false;
    if (k.ends_with(".lora_A") || k.ends_with(".lora_B")) k.remove_suffix(7);
    else return false;
    const size_t dot = k.rfind('.');
    const std::string_view leaf = dot == std::string_view::npos ? k : k.substr(dot + 1);
    if (leaf.empty()) return false;
    *leaf_out = std::string(leaf);
    return true;
}

int parse_layer_index(const Json& item, int64_t n_layers, int32_t* out) {
    int64_t v = -1;
    if (item.is_number_integer()) v = item.get<int64_t>();
    else if (item.is_string()) {
        const std::string s = item.get<std::string>();
        const size_t dot = s.rfind('.');
        const std::string tail = dot == std::string::npos ? s : s.substr(dot + 1);
        if (tail.empty()) return RAD_E_FORMAT;
        char* end = nullptr;
        v = std::strtoll(tail.c_str(), &end, 10);
        if (!end || end == tail.c_str() || *end != '\0') return RAD_E_FORMAT;
    } else return RAD_E_FORMAT;
    if (v < 0 || v > INT32_MAX || (n_layers > 0 && v >= n_layers)) return RAD_E_INVAL;
    *out = (int32_t)v;
    return RAD_OK;
}

int vocab_id(const Vocab* vocab, const char* text) { return vocab && text && *text ? (int)vocab->find(text) : -1; }

}  /* namespace */

std::vector<float> default_qwen_row_votes(int block_size) {
    static const float kVotes[32] = {
        10, 8, 7, 6, 5, 4, 3, 2.5f, 2, 1.5f, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f
    };
    std::vector<float> w((size_t)std::max(block_size, 1), 0.0f);
    for (int r = 1; r < block_size; ++r) w[(size_t)r] = kVotes[std::min(r - 1, 31)];
    return w;
}

int scan_adapter_leaves(const std::string& dir, std::set<std::string>* out, int* max_rank_out, std::string* err) {
    const std::string st_path = dir + "/adapter_model.safetensors";
    SafeTensorsFile st;
    if (st.open(st_path) != RAD_OK) return fail(err, RAD_E_NOTFOUND, "cannot open " + st_path + " to resolve target_modules");
    int max_r = 0; size_t found = 0;
    for (const StTensor& t : st.tensors()) {
        std::string leaf;
        if (!parse_lora_leaf(t.name, &leaf)) continue;
        if (out) out->insert(leaf);
        ++found;
        if (t.shape.size() == 2) {
            int64_t r64 = 0;
            if (t.name.find(".lora_A.") != std::string::npos) r64 = t.shape[0];
            else if (t.name.find(".lora_B.") != std::string::npos) r64 = t.shape[1];
            if (r64 < 1 || r64 > 4096) return fail(err, RAD_E_SHAPE, st_path + ": LoRA tensor '" + t.name + "' has invalid rank");
            max_r = std::max(max_r, (int)r64);
        }
    }
    if (!found) return fail(err, RAD_E_FORMAT, st_path + ": contains no linear lora_A/lora_B tensors");
    if (max_rank_out && max_r > 0) *max_rank_out = std::max(*max_rank_out, max_r);
    return RAD_OK;
}

int load_config(const UserOpts& user, const RadModelMeta& meta, const std::string& arch_id,
                const Vocab* vocab, bool arch_tree_ok, Config* out, std::string* err) {
    if (!out) return RAD_E_INVAL;
    *out = Config{};
    if (user.adapter_dir.empty()) return RAD_OK;

    Config c; c.enabled = true; c.adapter_dir = user.adapter_dir;
    const std::string acfg_path = c.adapter_dir + "/adapter_config.json";
    Json acfg;
    RAD_TRY(read_json(acfg_path, &acfg, err));
    std::string s_tmp;
    if (j_str(acfg, "peft_type", &s_tmp) && s_tmp != "LORA")
        return fail(err, RAD_E_UNSUPPORTED, acfg_path + ": unsupported peft_type '" + s_tmp + "'");
    if (j_bool(acfg, "use_dora") || j_bool(acfg, "fan_in_fan_out"))
        return fail(err, RAD_E_UNSUPPORTED, acfg_path + ": use_dora / fan_in_fan_out is not supported");
    if (j_str(acfg, "bias", &s_tmp) && !s_tmp.empty() && s_tmp != "none")
        return fail(err, RAD_E_UNSUPPORTED, acfg_path + ": LoRA bias='" + s_tmp + "' is not supported");

    int r_val = 0;
    if (acfg.contains("r")) {
        if (!j_int(acfg, "r", &r_val) || r_val < 1 || r_val > 4096)
            return fail(err, RAD_E_INVAL, acfg_path + ": invalid LoRA rank 'r'");
        c.lora_rank = std::max(c.lora_rank, r_val);
    }
    if (auto it = acfg.find("rank_pattern"); it != acfg.end() && it->is_object())
        for (auto kv = it->begin(); kv != it->end(); ++kv)
            if (kv.value().is_number_integer()) {
                const int64_t v = kv.value().get<int64_t>();
                if (v < 1 || v > 4096) return fail(err, RAD_E_INVAL, acfg_path + ": invalid rank_pattern entry");
                c.lora_rank = std::max(c.lora_rank, (int)v);
            }
    if (auto it = acfg.find("target_modules"); it != acfg.end() && it->is_array())
        for (const auto& m : *it)
            if (m.is_string()) {
                std::string s = m.get<std::string>();
                if (size_t dot = s.rfind('.'); dot != std::string::npos) s = s.substr(dot + 1);
                if (!s.empty()) c.lora_targets.insert(s);
            }
    if (c.lora_targets.empty()) RAD_TRY(scan_adapter_leaves(c.adapter_dir, &c.lora_targets, &c.lora_rank, err));
    else { int st_r = 0; std::string ign; if (scan_adapter_leaves(c.adapter_dir, nullptr, &st_r, &ign) == RAD_OK) c.lora_rank = std::max(c.lora_rank, st_r); }
    if (c.lora_rank <= 0) return fail(err, RAD_E_INVAL, acfg_path + ": missing positive LoRA rank 'r'");

    /* LiteTree discovery */
    auto set_sib = [&](const std::string& h) {
        if (size_t sl = h.find_last_of("/\\"); sl != std::string::npos)
            if (const std::string s = h.substr(0, sl) + "/config.json"; file_exists(s)) c.tree_config_path = s;
    };
    if (!user.tree_head.empty()) {
        if (!file_exists(user.tree_head)) return fail(err, RAD_E_NOTFOUND, "--solospec-tree-head not found: " + user.tree_head);
        set_sib(c.tree_head_path = user.tree_head);
    } else {
        for (const char* rel : { "/litetree/head.safetensors", "/tree_head/model.safetensors" })
            if (const std::string p = c.adapter_dir + rel; file_exists(p)) { set_sib(c.tree_head_path = p); break; }
    }
    int lt_depth = 0, k_tmp = 0;
    if (!c.tree_config_path.empty()) {
        Json lcfg;
        if (read_json(c.tree_config_path, &lcfg, err) != RAD_OK) return RAD_E_FORMAT;
        j_int(lcfg, "depth", &lt_depth);
        if (j_int(lcfg, "K", &k_tmp)) c.tree_k = k_tmp;
    }
    if (!c.tree_head_path.empty()) {
        SafeTensorsFile hst;
        if (hst.open(c.tree_head_path) != RAD_OK)
            return fail(err, RAD_E_IO, "solospec: cannot open LiteTree head " + c.tree_head_path);
        if (const StTensor* qt = hst.find("q.weight")) {
            int64_t qn = 1;
            for (int64_t d : qt->shape) { if (d <= 0 || qn > 1024 / d) { qn = 0; break; } qn *= d; }
            if (qn < 4 || (qn & 1) != 0)
                return fail(err, RAD_E_SHAPE, "solospec: LiteTree head q.weight has invalid shape");
            c.tree_k = (int)(qn / 2 - 1);
            if (lt_depth <= 0) {
                if (const StTensor *m0 = hst.find("mlp.0.weight"), *wm = hst.find("Wm.weight");
                    m0 && wm && m0->shape.size() == 2 && wm->shape.size() == 2) {
                    const int64_t slots = (int64_t)c.tree_k + 1;
                    const int64_t dh = m0->shape[1] - (2 * (int64_t)c.tree_k + 1 + 2 * slots + 1 + wm->shape[0]);
                    if (dh >= 1 && dh <= 63) lt_depth = (int)dh;
                }
            }
        } else if (lt_depth <= 0) {
            if (const StTensor* pe = hst.find("pos_emb.weight"); pe && pe->shape.size() == 2 &&
                pe->shape[0] >= 1 && pe->shape[0] <= 63)
                lt_depth = (int)pe->shape[0];
        }
    }
    if (c.tree_k < 1 || c.tree_k > 64)
        return fail(err, RAD_E_INVAL, fmt("solospec: tree_k %d outside [1, 64]", c.tree_k));

    /* Optional solospec_config.json + family defaults */
    const std::string ss_path = c.adapter_dir + "/solospec_config.json";
    Json scfg = Json::object();
    if (file_exists(ss_path)) RAD_TRY(read_json(ss_path, &scfg, err));
    const bool is_qwen35 = arch_id == "qwen35" || arch_id == "qwen35moe",
               is_qwen4  = arch_id == "qwen4exp" || arch_id == "qwen4moe",
               is_qwen3  = arch_id == "qwen3",
               is_gemma4 = arch_id == "gemma4" || arch_id == "diffusiongemma",
               is_nemo   = arch_id == "nemotronh",
               is_ml5    = arch_id == "mistrallarge5";

    if (user.block_size > 0) c.block_size = user.block_size;
    else if (!j_int(scfg, "block_size", &c.block_size) && !j_int(scfg, "block_len", &c.block_size))
        c.block_size = lt_depth > 0 ? lt_depth + 1 : ((is_nemo || is_ml5) ? 8 : (is_gemma4 ? 16 : 32));
    if (c.block_size < 2 || c.block_size > 64)
        return fail(err, RAD_E_INVAL, fmt("solospec: block_size %d outside [2, 64]", c.block_size));

    if (user.mask_token >= 0) c.mask_token_id = user.mask_token;
    else if (!j_int(scfg, "mask_token_id", &c.mask_token_id)) {
        if (is_gemma4) { const int v = vocab_id(vocab, "<mask>"); c.mask_token_id = v >= 0 ? v : 4; }
        else if (is_nemo) c.mask_token_id = 18;
        else if (is_ml5) {
            int v = vocab_id(vocab, "<mask>");
            if (v < 0) v = vocab_id(vocab, "[MASK]");
            if (v < 0) v = vocab_id(vocab, "<|fim_pad|>");
            if (v < 0) v = vocab_id(vocab, "<pad>");
            c.mask_token_id = v >= 0 ? v : (int)std::max<int64_t>(0, meta.n_vocab - 1);
        } else if (is_qwen35 || is_qwen4 || is_qwen3) {
            const int v = vocab_id(vocab, "<|fim_pad|>");
            c.mask_token_id = v >= 0 ? v : (meta.n_vocab > 248063 ? 248063 : (meta.n_vocab > 151661 ? 151661 : (int)std::max<int64_t>(0, meta.n_vocab - 1)));
        } else { const int v = vocab_id(vocab, "<|fim_pad|>"); c.mask_token_id = v >= 0 ? v : vocab_id(vocab, "<mask>"); }
    }
    if (c.mask_token_id < 0 || (meta.n_vocab > 0 && c.mask_token_id >= meta.n_vocab))
        return fail(err, RAD_E_INVAL, fmt("solospec: mask_token_id %d outside vocab [0, %lld)", c.mask_token_id, (long long)meta.n_vocab));

    if (user.carry_k > 0) c.carry_k = user.carry_k;
    else if (!j_int(scfg, "carry_topk", &c.carry_k)) c.carry_k = 8;
    if (c.carry_k < 1 || c.carry_k > 64) return fail(err, RAD_E_INVAL, fmt("solospec: carry_k %d outside [1, 64]", c.carry_k));

    /* Draft-pass MoE routing */
    const int64_t n_exp = meta.n_expert > 1 ? meta.n_expert : rad_meta_geti(&meta, "moe.num_experts", 0);
    const int64_t n_exp_used = meta.n_expert_used > 0 ? meta.n_expert_used : rad_meta_geti(&meta, "moe.num_experts_per_tok", 0);
    if (n_exp > 1) {
        std::string mr; j_str(scfg, "moe_routing", &mr);
        if (!mr.empty() && mr != "shared" && mr != "topk" && mr != "normal")
            return fail(err, RAD_E_INVAL, "solospec: unknown moe_routing '" + mr + "'");
        int ss_topk = 0; j_int(scfg, "moe_top_k", &ss_topk); j_int(scfg, "draft_moe_topk", &ss_topk);
        if (j_int(scfg, "shared_moe_topk", &ss_topk) && mr.empty()) mr = "shared";
        if (mr == "shared" || ((is_qwen35 || is_qwen4 || is_nemo || is_ml5) && mr.empty())) {
            c.moe_mode = RAD_SOLOSPEC_MOE_SHARED; c.moe_topk = ss_topk > 0 ? ss_topk : (int)n_exp_used;
        } else if (mr == "topk" || (is_gemma4 && mr.empty())) {
            c.moe_mode = RAD_SOLOSPEC_MOE_TOPK; c.moe_topk = ss_topk > 0 ? ss_topk : (n_exp_used >= 8 ? 4 : (int)n_exp_used);
        } else { c.moe_mode = RAD_SOLOSPEC_MOE_NORMAL; c.moe_topk = (int)n_exp_used; }
        const int64_t max_mk = std::min<int64_t>(n_exp, 64);
        if (c.moe_topk < 1 || c.moe_topk > (int)max_mk)
            return fail(err, RAD_E_INVAL, fmt("solospec: moe_topk %d outside [1, %lld]", c.moe_topk, (long long)max_mk));
        double pw = 1.0;
        if (j_dbl(scfg, "moe_shared_weight_power", &pw)) {
            const float fpw = (float)pw;
            if (!std::isfinite(fpw) || fpw <= 0.0f) return fail(err, RAD_E_INVAL, "solospec: moe_shared_weight_power must be finite > 0");
            c.moe_power = fpw;
        }
        if (c.moe_mode == RAD_SOLOSPEC_MOE_SHARED) {
            if (auto it = scfg.find("moe_shared_row_weights"); it != scfg.end() && it->is_array()) {
                double sum = 0.0;
                for (const auto& v : *it) {
                    if (!v.is_number()) continue;
                    const float fw = (float)v.get<double>();
                    if (!std::isfinite(fw) || fw < 0.0f) return fail(err, RAD_E_INVAL, "solospec: moe_shared_row_weights must be finite >= 0");
                    c.moe_row_weights.push_back(fw);
                }
                c.moe_row_weights.resize((size_t)c.block_size, c.moe_row_weights.empty() ? 1.0f : c.moe_row_weights.back());
                for (float v : c.moe_row_weights) sum += (double)v;
                if (!std::isfinite(sum)) return fail(err, RAD_E_INVAL, "solospec: moe_shared_row_weights sum overflow");
                if (sum > 0.0) for (float& v : c.moe_row_weights) v = (float)((double)v / sum);
            } else c.moe_row_weights = default_qwen_row_votes(c.block_size);
            if (auto it = scfg.find("moe_shared_reserved"); it != scfg.end() && it->is_array())
                for (const auto& pair : *it)
                    if (pair.is_array() && pair.size() == 2 && pair[0].is_number_integer() && pair[1].is_number_integer()) {
                        const int64_t row = pair[0].get<int64_t>(), cnt = pair[1].get<int64_t>();
                        if (row >= 0 && row < c.block_size && cnt > 0 && cnt <= n_exp)
                            c.moe_reserved.push_back({ (int32_t)row, (int32_t)cnt });
                    }
        } else if (c.moe_mode == RAD_SOLOSPEC_MOE_TOPK) c.moe_row_weights.assign(1, 1.0f);
    }

    if (auto it = scfg.find("skip_layers"); it != scfg.end() && it->is_array()) {
        for (const auto& item : *it) {
            int32_t li = -1;
            if (parse_layer_index(item, meta.n_layers, &li) != RAD_OK) return fail(err, RAD_E_INVAL, ss_path + ": invalid skip_layers entry");
            c.skip_layers.push_back(li);
        }
        std::sort(c.skip_layers.begin(), c.skip_layers.end());
        c.skip_layers.erase(std::unique(c.skip_layers.begin(), c.skip_layers.end()), c.skip_layers.end());
        for (int32_t li : c.skip_layers) { if (!c.skip_layers_str.empty()) c.skip_layers_str += ' '; c.skip_layers_str += std::to_string(li); }
        if (!c.skip_layers.empty() && !is_nemo)
            return fail(err, RAD_E_UNSUPPORTED,
                        "solospec: skip_layers is only supported on nemotronh, not '" + arch_id + "'");
    }

    const std::string tm = user.tree_mode.empty() ? std::string("auto") : user.tree_mode;
    if (tm != "auto" && tm != "on" && tm != "off") return fail(err, RAD_E_INVAL, "--solospec-tree must be auto, on, or off");
    if (tm == "on" && !arch_tree_ok) return fail(err, RAD_E_UNSUPPORTED, "solospec: architecture '" + arch_id + "' does not declare solospec_tree_ok");
    if ((c.use_tree = (tm == "on") || (tm == "auto" && !c.tree_head_path.empty() && arch_tree_ok))) {
        if (user.tree_nodes > 0) c.tree_nodes = user.tree_nodes;
        else if (!j_int(scfg, "tree_nodes", &c.tree_nodes) && !j_int(scfg, "litetree_nodes", &c.tree_nodes))
            c.tree_nodes = c.block_size <= 8 ? c.block_size : std::min(c.block_size, 16);
        if (c.tree_nodes < 2 || c.tree_nodes > c.block_size)
            return fail(err, RAD_E_INVAL, fmt("solospec: tree_nodes %d outside [2, %d]", c.tree_nodes, c.block_size));
    }
    *out = std::move(c);
    return RAD_OK;
}

}  /* namespace solospec */
}  /* namespace rad */
