/* core/solospec/litetree.h -- LiteTree conditional candidate scorer and greedy tree builder
 * (Schema A NVIDIA Canonical, Schema B SharkQuant, and Stock probability-tree fallback). */
#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {
namespace solospec {

using EmbedFetcher = std::function<bool(int32_t token_id, float* dst, int64_t d_embed)>;

struct TreeProposal {
    std::vector<int32_t> tokens;   /* [n_nodes]: tokens[0] = pending root, 1..n-1 = draft nodes */
    std::vector<int32_t> parents;  /* [n_nodes]: parents[0] = -1, parents[i] in [0, i) */
};

class LiteTree {
public:
    enum class Schema { None, Canonical, SharkQuant };

    int load(const std::string& safetensors_path, int64_t expected_d_embed,
             int64_t expected_d_h, std::string* err);
    bool    loaded() const { return schema_ != Schema::None; }
    Schema  schema() const { return schema_; }
    int     depth() const { return D_head_; }
    int     num_candidates() const { return K_; }
    int64_t d_embed() const { return d_embed_; }
    int64_t d_h() const { return d_h_; }

    /* Not thread-safe: mutates the LRU projection cache (`lru_`, `cache_`); called exclusively
     * from Engine's single scheduler/step thread (`run_solospec_draft`). */
    int score(int D, int K, const int32_t* cand_ids, const float* cand_lp, int32_t root_id,
              const float* hidden, const EmbedFetcher& fetch, std::vector<float>* out, std::string* err);

    static TreeProposal build_tree(int D, int K, const int32_t* cand_ids, const float* cand_lp,
                                   int32_t root_id, int n_nodes, const float* scores, int stock_cands = 4);
    void clear_cache();

private:
    struct ProjEntry { float unary = 0.0f; std::vector<float> child, parent; };

    int fetch_projs(int D, int K, int32_t root_id, const int32_t* cand_ids, const EmbedFetcher& fetch,
                    const ProjEntry** root_out, std::vector<const ProjEntry*>* cproj_out, std::string* err);
    int score_canonical(int D, int K, const int32_t* cand_ids, const float* cand_lp, int32_t root_id,
                        const float* hidden, const ProjEntry* root_proj,
                        const std::vector<const ProjEntry*>& cproj, std::vector<float>* out, std::string* err);
    int score_sharkquant(int D, int K, const float* cand_lp, const float* hidden, const ProjEntry* root_proj,
                         const std::vector<const ProjEntry*>& cproj, std::vector<float>* out);

    Schema  schema_ = Schema::None;
    int64_t d_embed_ = 0, d_h_ = 0, g_dim0_ = 0, g_dim1_ = 0, gh_dim0_ = 0, gh_dim1_ = 0, T_dim0_ = 0, T_dim1_ = 0;
    bool    g_2d_ = false, g_1d_rank_ = false, gh_2d_ = false, gh_1d_rank_ = false, T_2d_ = false;
    int     D_head_ = 0, K_ = 0, R_ = 0, hid_ = 0, m_h_ = 0, mlp0_in_ = 0;
    float   scale_lp_ = 1.0f, scale_bi_ = 1.0f;

    std::vector<float> Wu_, Wv_, w_unary_, Wh_, mlp0_w_, mlp0_b_, mlp2_w_, mlp2_b_;
    std::vector<float> M_, Wm_, q_, g_, gh_, log_a_, T_, eq_, bn_, pos_emb_;

    static constexpr size_t kMaxCacheEntries = 16384;
    using LruList = std::list<std::pair<int32_t, ProjEntry>>;
    LruList lru_;
    std::unordered_map<int32_t, LruList::iterator> cache_;
};

}  /* namespace solospec */
}  /* namespace rad */
