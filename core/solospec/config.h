/* core/solospec/config.h -- SoloSpec self-speculative execution configuration and artifact loader. */
#pragma once

#include "rad_builder.h"

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace rad {

class Vocab;

namespace solospec {

struct UserOpts {
    std::string adapter_dir;
    int         block_size = 0, mask_token = -1, carry_k = 0;
    std::string tree_mode = "auto", tree_head;
    int         tree_nodes = 0;
};

struct Config {
    bool        enabled = false;
    std::string adapter_dir, tree_head_path, tree_config_path;
    int         block_size = 0, mask_token_id = -1, carry_k = 8;
    bool        use_tree = false;
    int         tree_nodes = 0, tree_k = 20, stock_candidates = 4;
    int         moe_mode = RAD_SOLOSPEC_MOE_NORMAL, moe_topk = 0;
    float       moe_power = 1.0f;
    std::vector<float> moe_row_weights;
    std::vector<std::pair<int32_t, int32_t>> moe_reserved;
    std::vector<int32_t> skip_layers;
    std::string          skip_layers_str;
    int                   lora_rank = 0;
    std::set<std::string> lora_targets;

    int max_drafts() const {
        const int n = use_tree && tree_nodes > 1 ? tree_nodes : block_size;
        return n > 1 ? n - 1 : 0;
    }
};

int scan_adapter_leaves(const std::string& dir, std::set<std::string>* out,
                        int* max_rank_out, std::string* err);
int load_config(const UserOpts& user, const RadModelMeta& meta, const std::string& arch_id,
                const Vocab* vocab, bool arch_tree_ok, Config* out, std::string* err);
std::vector<float> default_qwen_row_votes(int block_size);

}  /* namespace solospec */
}  /* namespace rad */
