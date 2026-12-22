/* core/engine_solospec.cpp -- SoloSpec self-speculative execution driver (ABI 53). */
#include "engine_priv.h"

#include "device/device.h"
#include "format/checkpoint.h"
#include "format/encoding.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "rad_types.h"
#include "sched/scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rad {
namespace {

constexpr const char* kSoloSpecLoraName = "__solospec__";

int32_t first_verified_child(int32_t cur, int32_t n_spec, const int32_t* par) {
    if (cur < 0 || cur >= n_spec) return -1;
    if (!par) return cur + 1;
    for (int32_t c = cur + 1; c <= n_spec; ++c) if (par[c - 1] == cur) return c;
    return -1;
}

bool decode_plain_row(uint32_t dt, const uint8_t* src, float* dst, int64_t n) {
    if (!src || !dst || n <= 0 || (dt != RAD_BF16 && dt != RAD_F16 && dt != RAD_F32)) return false;
    if (dt == RAD_F32) { std::memcpy(dst, src, (size_t)n * sizeof(float)); return true; }
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_load_f32(src, dt, i);
    return true;
}

template <typename T>
int dev_alloc_copy(T*& dst, const T* src, int64_t count, int mem, RadStream st) {
    if (!(dst = static_cast<T*>(rad_dev_alloc(count * (int64_t)sizeof(T), mem)))) return RAD_E_NOMEM;
    return src ? rad_memcpy_async(dst, src, count * (int64_t)sizeof(T), st) : RAD_OK;
}

int64_t hid_elem_bytes(const Program& p) {
    return std::max<int64_t>(1, rad_dtype_bits(p.buffers[p.solospec_hidden].decl.dtype) / 8);
}

template <typename Ranks, typename Fn>
int for_ranks(Ranks& ranks, Fn&& fn) {
    int rc = RAD_OK;
    for (size_t i = 0; i < ranks.size(); ++i) {
        if (ranks.size() > 1) { const int s = rad_dev_set(ranks[i]->device); if (s < 0) { rc = s; break; } }
        if (const int s = fn(i, *ranks[i]); s < 0) { rc = s; break; }
    }
    if (ranks.size() > 1) (void)rad_dev_set(ranks[0]->device);
    return rc;
}

}  /* namespace */

struct Engine::SoloSpecEmbed {
    bool           has_rad = false;
    EncodedView    ev{};
    const uint8_t* plain_base = nullptr;
    uint32_t       plain_dt = 0;
    int64_t        plain_eb = 0;
    bool           has_ckpt = false;
    CkptWeight     cw;
    std::string    desc = "plain";
};

void Engine::SoloSpecEmbedDeleter::operator()(SoloSpecEmbed* p) const { delete p; }

int Engine::solospec_prepare() {
    solospec_cfg_ = solospec::Config{};
    if (cfg_.solospec_adapter.empty()) return RAD_OK;
    if (cfg_.kld() || cfg_.calib()) { RAD_ERR("--solospec-adapter cannot be combined with --kld-record/--kld-ref/--calib-corpus"); return RAD_E_INVAL; }
    if (cfg_.kv_resident > 0) { RAD_ERR("--solospec-adapter cannot be combined with --kv-resident (KV streaming)"); return RAD_E_INVAL; }
    if (cfg_.spec_ngram > 0) { RAD_ERR("--solospec-adapter cannot be combined with --spec-ngram"); return RAD_E_INVAL; }
    if (!arch_probe_.solospec_ok) {
        RAD_ERR("--solospec-adapter: architecture '%s' does not declare SoloSpec support", meta_.arch_id ? meta_.arch_id : "?");
        return RAD_E_UNSUPPORTED;
    }
    const solospec::UserOpts u{ cfg_.solospec_adapter, cfg_.solospec_block_size, cfg_.solospec_mask_token,
                                cfg_.solospec_carry_k, cfg_.solospec_tree, cfg_.solospec_tree_head, cfg_.solospec_tree_nodes };
    std::string err;
    const std::string arch = meta_.arch_id ? meta_.arch_id : "";
    if (const int rc = solospec::load_config(u, meta_, arch, vocab_.get(), arch_probe_.solospec_tree_ok != 0, &solospec_cfg_, &err); rc < 0) {
        RAD_ERR("%s", err.c_str()); return rc;
    }
    const bool is_gdn = arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" || arch == "qwen4moe";
    int arch_max_d = is_gdn ? 15 : (arch == "nemotronh" ? 31 : (int)RAD_SCHED_MAX_SPEC);
    if (arch == "mistrallarge5") {
        const char* pat = rad_meta_gets(&meta_, "hybrid_layer_pattern", "");
        if (pat && std::strchr(pat, 'M')) {
            const int64_t hk = rad_meta_geti(&meta_, "gdp.qk_head_dim", 128),
                          hv = rad_meta_geti(&meta_, "gdp.v_head_dim", 64),
                          hh = rad_meta_geti(&meta_, "gdp.num_householder", 3);
            if (hk < 1 || hk > 128 || hv < 1 || hv > 128 || hh < 1 || hh > 4) {
                RAD_ERR("solospec: unsupported mistrallarge5 GDP geometry (head_k=%lld, head_v=%lld, householder=%lld)",
                        (long long)hk, (long long)hv, (long long)hh);
                return RAD_E_UNSUPPORTED;
            }
            const int64_t rec = 1 + hh * (hk + hv + 1), cap = (hv * hk) / rec;
            if (cap < 2) {
                RAD_ERR("solospec: mistrallarge5 GDP anchor capacity (%lld) is too small for speculative verify",
                        (long long)cap);
                return RAD_E_UNSUPPORTED;
            }
            arch_max_d = (int)std::min<int64_t>(cap - 1, (int64_t)RAD_SCHED_MAX_SPEC);
        }
    }
    const int max_d = std::min(solospec_cfg_.max_drafts(), arch_max_d);
    if (cfg_.n_spec == 0) { RAD_ERR("--solospec-adapter conflicts with --num-speculative-tokens 0"); return RAD_E_INVAL; }
    if (cfg_.n_spec < 0) {
        cfg_.n_spec = max_d;
    } else if (cfg_.n_spec > max_d) {
        RAD_WARN("solospec: clamping --num-speculative-tokens %d to %d", cfg_.n_spec, max_d);
        cfg_.n_spec = max_d;
    }
    if (solospec_cfg_.use_tree && cfg_.n_spec + 1 < solospec_cfg_.tree_nodes)
        solospec_cfg_.tree_nodes = cfg_.n_spec + 1;
    if (cfg_.n_spec > (int)RAD_SCHED_MAX_SPEC) {
        RAD_ERR("solospec: verify draft count %d exceeds RAD_SCHED_MAX_SPEC (%d)", cfg_.n_spec, (int)RAD_SCHED_MAX_SPEC);
        return RAD_E_INVAL;
    }
    const int64_t draft_tok_cap = cfg_.max_tok > 0
        ? (cfg_.prefill_span > 1 ? std::min<int64_t>(cfg_.max_tok, prefill_shared_tok(cfg_)) : cfg_.max_tok)
        : (cfg_.prefill_span > 1 ? prefill_shared_tok(cfg_) : 0);
    if (draft_tok_cap > 0 && draft_tok_cap < solospec_cfg_.block_size) {
        RAD_ERR("solospec: effective draft token budget (%lld) is smaller than block_size (%d)",
                (long long)draft_tok_cap, solospec_cfg_.block_size);
        return RAD_E_INVAL;
    }
    if (cfg_.max_tok > 0 && cfg_.max_tok < solospec_cfg_.carry_k) {
        RAD_ERR("solospec: --max-num-batched-tokens (%lld) is smaller than carry_k (%d)",
                (long long)cfg_.max_tok, solospec_cfg_.carry_k);
        return RAD_E_INVAL;
    }
    if (std::any_of(cfg_.lora.adapters.begin(), cfg_.lora.adapters.end(),
                    [](const auto& kv) { return kv.first == kSoloSpecLoraName; })) {
        RAD_ERR("--solospec-adapter: LoRA adapter name '%s' is reserved for SoloSpec", kSoloSpecLoraName);
        return RAD_E_INVAL;
    }
    const bool had_user_lora = cfg_.lora.enabled();
    const int user_slots = had_user_lora ? cfg_.lora.slots() : 0;
    if (had_user_lora && cfg_.lora.max_rank == 0)
        cfg_.lora.max_rank = std::max(LoraConfig::kDefaultRank, solospec_cfg_.lora_rank);
    else
        cfg_.lora.max_rank = std::max(cfg_.lora.max_rank, solospec_cfg_.lora_rank);
    cfg_.lora.adapters.emplace_back(kSoloSpecLoraName, solospec_cfg_.adapter_dir);
    cfg_.lora.max_loras = std::max({ cfg_.lora.max_loras, user_slots + 1, (int)cfg_.lora.adapters.size() });
    if (!cfg_.lora.targets.empty())
        for (const std::string& t : solospec_cfg_.lora_targets)
            if (std::find(cfg_.lora.targets.begin(), cfg_.lora.targets.end(), t) == cfg_.lora.targets.end())
                cfg_.lora.targets.push_back(t);

    const char* ms = solospec_cfg_.moe_mode == RAD_SOLOSPEC_MOE_SHARED ? "shared"
                   : solospec_cfg_.moe_mode == RAD_SOLOSPEC_MOE_TOPK   ? "topk" : "normal";
    RAD_INFO("solospec: adapter=%s block=%d mask=%d carry_k=%d lora_r=%d moe=%s(k=%d) skip_layers=%zu tree=%s%s",
             solospec_cfg_.adapter_dir.c_str(), solospec_cfg_.block_size, solospec_cfg_.mask_token_id,
             solospec_cfg_.carry_k, solospec_cfg_.lora_rank, ms, solospec_cfg_.moe_topk,
             solospec_cfg_.skip_layers.size(), solospec_cfg_.use_tree ? "on" : "off",
             solospec_cfg_.use_tree ? fmt(" (nodes=%d, head=%s)", solospec_cfg_.tree_nodes,
                                          solospec_cfg_.tree_head_path.empty() ? "stock" : solospec_cfg_.tree_head_path.c_str()).c_str() : "");
    decide("--solospec-adapter", solospec_cfg_.adapter_dir, "SoloSpec two-pass self-speculation active");
    return RAD_OK;
}

int Engine::solospec_init() {
    if (!solospec_cfg_.enabled) return RAD_OK;
    uint64_t uid = 0;
    if (const int acq = lora_table_.acquire(kSoloSpecLoraName, &solospec_lora_slot_, &uid, &solospec_lora_hold_); acq < 0 || solospec_lora_slot_ < 0) {
        RAD_ERR("solospec: failed to acquire pinned LoRA slot '%s': %s", kSoloSpecLoraName, rad_strerror(acq));
        return acq < 0 ? acq : RAD_E_STATE;
    }
    solospec_topk_k_ = std::max(solospec_cfg_.carry_k, solospec_cfg_.use_tree ? solospec_cfg_.tree_k : 1);
    const int64_t per_seq = std::max<int64_t>(solospec_cfg_.block_size, cfg_.n_spec > 0 ? cfg_.n_spec + 1 : 1);
    solospec_max_rows_ = !ranks_.empty() && ranks_[0]->solospec_rows_cap > 0
        ? ranks_[0]->solospec_rows_cap
        : (cfg_.max_tok > 0 ? std::min<int64_t>(cfg_.max_seqs * per_seq, std::max<int64_t>(cfg_.max_tok, cfg_.max_seqs))
                            : cfg_.max_seqs * per_seq);

    if (solospec_cfg_.use_tree && !ranks_.empty()) {
        for (const KVGroupInfo& g : ranks_[0]->program.kv_groups) {
            if (g.name == "kv_qsa_bkey" || g.name == "kv_qsa_tail") {
                RAD_ERR("solospec: branched tree verification is not supported with QSA indexer group '%s'; "
                        "use --solospec-tree off", g.name.c_str());
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    if (solospec_cfg_.use_tree && !solospec_cfg_.tree_head_path.empty()) {
        std::string err;
        if (const int lr = solospec_litetree_.load(solospec_cfg_.tree_head_path, meta_.n_embd, meta_.n_embd, &err); lr < 0) {
            RAD_ERR("%s", err.c_str()); return lr;
        }
        if (ranks_[0]->program.solospec_hidden == RAD_NULL_HANDLE) {
            RAD_ERR("solospec: LiteTree head requires rad_declare_solospec(hidden, tok_embd)"); return RAD_E_UNSUPPORTED;
        }
        if (solospec_litetree_.num_candidates() > solospec_topk_k_) {
            RAD_ERR("solospec: LiteTree K=%d exceeds topk_k=%d", solospec_litetree_.num_candidates(), solospec_topk_k_); return RAD_E_SHAPE;
        }
        const Program& p0 = ranks_[0]->program;
        if (p0.solospec_embed == RAD_NULL_HANDLE || p0.solospec_embed >= p0.weights.size()) {
            RAD_ERR("solospec: LiteTree head requires a declared token embedding weight"); return RAD_E_UNSUPPORTED;
        }
        solospec_embed_.reset(new SoloSpecEmbed());
        const std::string& emb_src = p0.weights[p0.solospec_embed].source;
        auto bind_rad = [&](const RadFile* f) -> bool {
            if (!f) return false;
            const RadFileEntry* e = f->find(emb_src);
            if (!e) return false;
            const RadEncoding& enc = f->encoding(*e);
            if (e->rank != 2 || e->shape[0] <= 0 || e->shape[1] != meta_.n_embd ||
                e->n_planes < 1 || e->n_planes > (uint32_t)RAD_ENC_MAX_PLANES ||
                enc.n_planes < 1 || e->n_planes != (uint32_t)enc.n_planes) return false;
            const void* pdata[RAD_ENC_MAX_PLANES] = {};
            for (int k = 0; k < enc.n_planes; ++k) {
                pdata[k] = f->data(f->plane(*e, k));
                if (!pdata[k]) return false;
            }
            enc_view(enc, e->shape[0], e->shape[1], pdata, &solospec_embed_->ev);
            solospec_embed_->has_rad = true;
            solospec_embed_->desc = enc_name(enc);
            const uint32_t dt = enc.plane[0].dtype;
            if (e->n_planes == 1 && rad_enc_is(&enc, "plain") && (dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32)) {
                solospec_embed_->plain_base = static_cast<const uint8_t*>(pdata[0]);
                solospec_embed_->plain_dt = dt;
                solospec_embed_->plain_eb = rad_dtype_bits(dt) / 8;
            }
            return true;
        };
        if (!bind_rad(side_.get()) && !bind_rad(file_.get()) && ckpt_) {
            std::string cw_why;
            if (ckpt_resolve(*ckpt_, p0, emb_src, false, &solospec_embed_->cw, &cw_why) == RAD_OK &&
                solospec_embed_->cw.rows > 0 && solospec_embed_->cw.cols == meta_.n_embd) {
                solospec_embed_->has_ckpt = true;
                solospec_embed_->desc = solospec_embed_->cw.trivial ? enc_name(solospec_embed_->cw.enc) : "checkpoint";
            }
        }
        std::vector<float> emb_probe((size_t)meta_.n_embd);
        std::string emb_err;
        bool emb_ok = false;
        {
            TpCardPause pause(rank_devices());
            emb_ok = solospec_fetch_embed(0, emb_probe.data(), meta_.n_embd, &emb_err);
        }
        if (!emb_ok) {
            solospec_embed_.reset();
            RAD_ERR("solospec: LiteTree head cannot decode token embedding '%s'%s (use --solospec-tree off)",
                    emb_src.c_str(), emb_err.empty() ? "" : (": " + emb_err).c_str());
            return RAD_E_UNSUPPORTED;
        }
        RAD_INFO("solospec: loaded LiteTree head (%s, depth=%d, K=%d, embed=%s) from %s",
                 solospec_litetree_.schema() == solospec::LiteTree::Schema::Canonical ? "NVIDIA canonical" : "SharkQuant",
                 solospec_litetree_.depth(),
                 solospec_litetree_.num_candidates() > 0 ? solospec_litetree_.num_candidates() : solospec_cfg_.tree_k,
                 solospec_embed_->desc.c_str(), solospec_cfg_.tree_head_path.c_str());
    }

    const int64_t max_tok = cfg_.max_tok > 0 ? cfg_.max_tok : solospec_max_rows_, carry_k = solospec_cfg_.carry_k;
    std::vector<int32_t> slot_fill((size_t)max_tok, solospec_lora_slot_), res_flat;
    for (const auto& [r, c] : solospec_cfg_.moe_reserved) { res_flat.push_back(r); res_flat.push_back(c); }
    {
        TpCardPause pause(rank_devices());
        RAD_TRY(for_ranks(ranks_, [&](size_t, Rank& rk) -> int {
            const RadStream st = rk.ctx.stream();
            RAD_TRY(dev_alloc_copy(rk.d_solospec_lora_slot, slot_fill.data(), max_tok, RAD_MEM_DEVICE, st));
            RAD_TRY(dev_alloc_copy(rk.d_solospec_carry_ids, (const int32_t*)nullptr, max_tok * carry_k, RAD_MEM_DEVICE, st));
            RAD_TRY(dev_alloc_copy(rk.d_solospec_carry_w,   (const float*)nullptr,   max_tok * carry_k, RAD_MEM_DEVICE, st));
            if (!solospec_cfg_.moe_row_weights.empty())
                RAD_TRY(dev_alloc_copy(rk.d_solospec_row_weights, solospec_cfg_.moe_row_weights.data(), (int64_t)solospec_cfg_.moe_row_weights.size(), RAD_MEM_DEVICE, st));
            if (!res_flat.empty())
                RAD_TRY(dev_alloc_copy(rk.d_solospec_reserved, res_flat.data(), (int64_t)res_flat.size(), RAD_MEM_DEVICE, st));
            const int64_t tk_n = solospec_max_rows_ * solospec_topk_k_;
            RAD_TRY(dev_alloc_copy(rk.h_solospec_ids,  (const int32_t*)nullptr, tk_n, RAD_MEM_HOST_PINNED, st));
            RAD_TRY(dev_alloc_copy(rk.h_solospec_vals, (const float*)nullptr,   tk_n, RAD_MEM_HOST_PINNED, st));
            RAD_TRY(dev_alloc_copy(rk.h_solospec_lse,  (const float*)nullptr,   solospec_max_rows_, RAD_MEM_HOST_PINNED, st));
            if (rk.index == 0 && solospec_litetree_.loaded())
                RAD_TRY(dev_alloc_copy(rk.h_solospec_hidden, (const uint8_t*)nullptr, solospec_max_rows_ * meta_.n_embd * hid_elem_bytes(rk.program), RAD_MEM_HOST_PINNED, st));
            return rad_stream_sync(st);
        }));
    }
    solospec_h_carry_ids_.resize((size_t)(max_tok * carry_k));
    solospec_h_carry_w_.resize((size_t)(max_tok * carry_k));
    return RAD_OK;
}

void Engine::solospec_fini() {
    solospec_lora_hold_.reset(); solospec_lora_slot_ = -1; solospec_litetree_.clear_cache(); solospec_embed_.reset();
    auto df = [](auto*& p, int mem) { if (p) { rad_dev_free(p, mem); p = nullptr; } };
    for (auto& rk : ranks_) {
        if (!rk) continue;
        (void)rad_dev_set(rk->device);
        df(rk->d_solospec_lora_slot, RAD_MEM_DEVICE); df(rk->d_solospec_carry_ids, RAD_MEM_DEVICE);
        df(rk->d_solospec_carry_w, RAD_MEM_DEVICE);   df(rk->d_solospec_row_weights, RAD_MEM_DEVICE);
        df(rk->d_solospec_reserved, RAD_MEM_DEVICE);  df(rk->h_solospec_ids, RAD_MEM_HOST_PINNED);
        df(rk->h_solospec_vals, RAD_MEM_HOST_PINNED); df(rk->h_solospec_lse, RAD_MEM_HOST_PINNED);
        df(rk->h_solospec_hidden, RAD_MEM_HOST_PINNED);
    }
    if (!ranks_.empty()) (void)rad_dev_set(ranks_[0]->device);
}

int Engine::issue_solospec_topk(Rank& r, int64_t n_out, bool copy_hidden) {
    if (!solospec_cfg_.enabled || n_out <= 0 || !r.op_solospec_topk) return RAD_OK;
    if (n_out > r.solospec_rows_cap) {
        RAD_ERR("solospec: n_out %lld exceeds capacity %lld", (long long)n_out, (long long)r.solospec_rows_cap);
        return RAD_E_SHAPE;
    }
    RadOperand opds[4] = {};
    const rad_buf hs[4] = { r.program.logits_buf, r.buf_solospec_ids, r.buf_solospec_vals, r.buf_solospec_lse };
    for (int i = 0; i < 4; ++i) { opds[i].kind = RAD_OPK_BUF; opds[i].handle = hs[i]; opds[i].rows = n_out; }
    RAD_TRY(r.ctx.issue(r.op_solospec_topk, opds, 4, n_out));
    const RadStream st = r.ctx.stream();
    void *d_ids = r.ctx.buf_ptr(r.buf_solospec_ids), *d_vals = r.ctx.buf_ptr(r.buf_solospec_vals), *d_lse = r.ctx.buf_ptr(r.buf_solospec_lse);
    if (!d_ids || !d_vals || !d_lse) return RAD_E_STATE;
    RAD_TRY(rad_memcpy_async(r.h_solospec_ids,  d_ids,  n_out * solospec_topk_k_ * (int64_t)sizeof(int32_t), st));
    RAD_TRY(rad_memcpy_async(r.h_solospec_vals, d_vals, n_out * solospec_topk_k_ * (int64_t)sizeof(float), st));
    RAD_TRY(rad_memcpy_async(r.h_solospec_lse,  d_lse,  n_out * (int64_t)sizeof(float), st));
    if (copy_hidden && r.h_solospec_hidden && r.program.solospec_hidden != RAD_NULL_HANDLE) {
        const int64_t hcap = r.program.buffers[r.program.solospec_hidden].decl.shape[0];
        if (n_out > hcap) {
            RAD_ERR("solospec: n_out %lld exceeds solospec_hidden rows %lld", (long long)n_out, (long long)hcap);
            return RAD_E_SHAPE;
        }
        void* d_hid = r.ctx.buf_ptr(r.program.solospec_hidden);
        if (!d_hid) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(r.h_solospec_hidden, d_hid, n_out * meta_.n_embd * hid_elem_bytes(r.program), st));
    }
    return RAD_OK;
}

void Engine::solospec_merge_topk(int64_t row, int k_want, int32_t* out_ids, float* out_lp, float* out_vals) const {
    const int world = (int)ranks_.size(), tk = solospec_topk_k_, mask = solospec_cfg_.mask_token_id;
    const int n_src = (world > 1 && ranks_[0]->sampler.config().n_vocab_local < meta_.n_vocab) ? world : 1;
    double max_lse = -std::numeric_limits<double>::infinity(), sum_exp = 0.0;
    for (int r = 0; r < n_src; ++r) max_lse = std::max(max_lse, (double)ranks_[(size_t)r]->h_solospec_lse[row]);
    for (int r = 0; r < n_src; ++r)
        if (const double v = ranks_[(size_t)r]->h_solospec_lse[row]; std::isfinite(v)) sum_exp += std::exp(v - max_lse);
    const double global_lse = sum_exp > 0.0 ? max_lse + std::log(sum_exp) : max_lse;

    struct Cand { int32_t id; float val; };
    std::vector<Cand> merged; merged.reserve((size_t)(n_src * tk));
    for (int r = 0; r < n_src; ++r) {
        const int32_t* ids = ranks_[(size_t)r]->h_solospec_ids + row * tk;
        const float* vals  = ranks_[(size_t)r]->h_solospec_vals + row * tk;
        for (int j = 0; j < tk; ++j)
            if (ids[j] >= 0 && ids[j] != mask && std::isfinite(vals[j])) merged.push_back({ ids[j], vals[j] });
    }
    const int keep = std::min<int>(k_want, (int)merged.size());
    if (keep > 0) std::partial_sort(merged.begin(), merged.begin() + keep, merged.end(),
                                    [](const Cand& a, const Cand& b) { return a.val != b.val ? a.val > b.val : a.id < b.id; });
    for (int j = 0; j < k_want; ++j) {
        if (out_ids)  out_ids[j]  = j < keep ? merged[(size_t)j].id : -1;
        if (out_vals) out_vals[j] = j < keep ? merged[(size_t)j].val : -std::numeric_limits<float>::infinity();
        if (out_lp)   out_lp[j]   = j < keep ? (float)((double)merged[(size_t)j].val - global_lse)
                                             : -std::numeric_limits<float>::infinity();
    }
}

bool Engine::solospec_fetch_embed(int32_t tid, float* dst, int64_t d_embed, std::string* why) {
    if (tid < 0 || tid >= meta_.n_vocab || !dst || d_embed <= 0) return false;
    if (solospec_embed_ && solospec_embed_->has_rad) {
        const SoloSpecEmbed& se = *solospec_embed_;
        if (tid >= se.ev.rows || d_embed != se.ev.cols) return false;
        if (se.plain_base)
            return decode_plain_row(se.plain_dt, se.plain_base + (int64_t)tid * d_embed * se.plain_eb, dst, d_embed);
        return enc_decode_rows(se.ev, tid, 1, dst, why) == RAD_OK;
    }
    if (solospec_embed_ && solospec_embed_->has_ckpt) {
        const SoloSpecEmbed& se = *solospec_embed_;
        if (tid >= se.cw.rows || d_embed != se.cw.cols) return false;
        return ckpt_rows_f32(se.cw, tid, 1, dst, why) == RAD_OK;
    }
    int64_t row_off = 0;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& rk = *ranks_[ri];
        const rad_weight wh = rk.program.solospec_embed;
        if (wh == RAD_NULL_HANDLE || wh >= rk.program.weights.size()) continue;
        const WeightInfo& wi = rk.program.weights[wh];
        const int64_t rows = wi.decl.shape[0]; const uint32_t dt = wi.decl.dtype;
        const int64_t lo = (wi.decl.shard == RAD_SHARD_ROW && ranks_.size() > 1)
            ? (wi.shard_hi > wi.shard_lo ? wi.shard_lo : row_off) : 0;
        if (wi.decl.shard == RAD_SHARD_ROW) row_off += rows;
        if (wi.decl.shape[1] != d_embed || !rad_enc_is(&wi.enc, "plain") || wi.enc.n_planes != 1 ||
            wi.enc.plane[0].dtype != dt || (dt != RAD_BF16 && dt != RAD_F16 && dt != RAD_F32)) continue;
        if (tid < lo || tid >= lo + rows) continue;
        const auto* ptr = static_cast<const uint8_t*>(rk.ctx.weight_ptr(wh));
        if (!ptr) continue;
        const int64_t eb = rad_dtype_bits(dt) / 8, off = (int64_t)(tid - lo) * d_embed * eb;
        if (device_is_host()) return decode_plain_row(dt, ptr + off, dst, d_embed);
        std::vector<uint8_t> buf((size_t)(d_embed * eb));
        if (rad_dev_set(rk.device) < 0) return false;
        const int cp = rad_memcpy_async(buf.data(), ptr + off, d_embed * eb, rk.ctx.stream());
        const int sy = cp >= 0 ? rad_stream_sync(rk.ctx.stream()) : cp;
        (void)rad_dev_set(ranks_[0]->device);
        return sy >= 0 && decode_plain_row(dt, buf.data(), dst, d_embed);
    }
    if (why && why->empty()) *why = "embedding is not readable from container, checkpoint, or plain rank buffer";
    return false;
}

int Engine::solospec_compact_tree(const StepPlan& plan, const StepOut& so) {
    if (!solospec_cfg_.enabled || !plan.spec_is_tree) return RAD_OK;
    if (!slots_host_) {
        RAD_ERR("solospec: tree compaction requested without allocated step slots");
        return RAD_E_STATE;
    }
    const int64_t n_slot = std::max<int64_t>(cfg_.max_seqs, 1);
    std::memset(slots_host_, 0, (size_t)n_slot * sizeof(StepSlot));
    bool any = false;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        const int32_t acc = i < so.accepted.size() ? so.accepted[i] : 0;
        if (!e.produces_token || e.n_spec <= 0 || e.card < 0 || e.card >= n_slot || acc <= 0 || so.path.empty()) continue;
        StepSlot& S = slots_host_[e.card];
        S.acc = acc; S.head = e.ctx_len + acc; S.ctx = e.ctx_len + acc + 1; S.n_acc = acc + 1; S.npath = acc;
        std::memcpy(S.path, so.path.data() + i * RAD_SCHED_MAX_SPEC, (size_t)std::min<int32_t>(acc, RAD_SCHED_MAX_SPEC) * sizeof(int32_t));
        any = true;
    }
    if (!any) return RAD_OK;
    RAD_TRY(for_ranks(ranks_, [&](size_t, Rank& rk) -> int {
        if (!rk.step_slots) return RAD_E_STATE;
        return rad_memcpy_async(rk.step_slots, slots_host_, n_slot * (int64_t)sizeof(StepSlot), rk.ctx.stream());
    }));
    return tree_compact(-1);
}

int Engine::run_solospec_draft(const RadBatch* verify_b,
                               const std::vector<SoloSpecVerifySnap>& verify_snaps,
                               bool verify_is_tree, const StepOut& so) {
    if (!solospec_cfg_.enabled || !verify_b || verify_b->n_out <= 0) return RAD_OK;
    /* Ensure every rank's verify-step async D2H of h_solospec_{ids,vals,lse} has landed before host merge. */
    RAD_TRY(for_ranks(ranks_, [](size_t, Rank& rk) { return rad_stream_sync(rk.ctx.stream()); }));

    const int W = solospec_cfg_.block_size, D = W - 1, carry_k = solospec_cfg_.carry_k, mask_id = solospec_cfg_.mask_token_id;
    struct DraftCand { uint64_t seq; int32_t pending; std::vector<int32_t> carry_ids, top1; std::vector<float> carry_w; };
    std::vector<DraftCand> cands;
    std::vector<int32_t> tmp_ids((size_t)carry_k); std::vector<float> tmp_vals((size_t)carry_k);

    for (size_t i = 0; i < verify_snaps.size(); ++i) {
        const SoloSpecVerifySnap& e = verify_snaps[i];
        if (!e.produces_token || !e.may_spec ||
            i >= so.token.size() || so.token[i] < 0 || (i < so.eos.size() && so.eos[i])) continue;
        DraftCand dc{ e.seq, so.token[i], std::vector<int32_t>((size_t)(W * carry_k), mask_id),
                      std::vector<int32_t>((size_t)W, mask_id), std::vector<float>((size_t)(W * carry_k), 0.0f) };
        dc.carry_ids[0] = dc.top1[0] = dc.pending; dc.carry_w[0] = 1.0f;
        const int32_t acc = i < so.accepted.size() ? so.accepted[i] : 0,
                      first_row = i < so.first_row.size() ? so.first_row[i] : -1;
        int32_t cur = acc <= 0 ? 0 : (verify_is_tree && !so.path.empty() ? so.path[i * RAD_SCHED_MAX_SPEC + (acc - 1)] : acc);
        for (int r = 1; r < W; ++r) {
            const int32_t child = (first_row >= 0 && e.n_spec > 0)
                ? first_verified_child(cur, e.n_spec, (verify_is_tree && e.has_par) ? e.par : nullptr) : -1;
            int32_t* dst_id = dc.carry_ids.data() + (size_t)(r * carry_k);
            float*   dst_w  = dc.carry_w.data()   + (size_t)(r * carry_k);
            if (child > 0 && (int64_t)(first_row + child) < verify_b->n_out) {
                solospec_merge_topk((int64_t)(first_row + child), carry_k, tmp_ids.data(), nullptr, tmp_vals.data());
                if (tmp_ids[0] >= 0 && std::isfinite(tmp_vals[0])) {
                    double sum = 0.0;
                    for (int k = 0; k < carry_k; ++k)
                        if (tmp_ids[(size_t)k] >= 0 && std::isfinite(tmp_vals[(size_t)k])) {
                            dst_id[k] = tmp_ids[(size_t)k];
                            sum += (dst_w[k] = std::exp(tmp_vals[(size_t)k] - tmp_vals[0]));
                        }
                    if (sum > 0.0) {
                        const float inv = (float)(1.0 / sum);
                        for (int k = 0; k < carry_k; ++k) dst_w[k] *= inv;
                        dc.top1[(size_t)r] = dst_id[0]; cur = child; continue;
                    }
                }
            }
            dst_id[0] = dc.top1[(size_t)r] = mask_id; dst_w[0] = 1.0f; cur = -1;
        }
        cands.push_back(std::move(dc));
    }
    if (cands.empty()) return RAD_OK;

    std::vector<Scheduler::SoloSpecSeqInput> seq_in(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) seq_in[i] = { cands[i].seq, cands[i].top1.data() };
    std::vector<int> included;
    const RadBatch* db = sched_.solospec_draft_batch(verify_b->step, W, seq_in, &included);
    if (!db || included.empty()) return RAD_OK;

    const int64_t n_inc = (int64_t)included.size(), n_tok = n_inc * W;
    for (int64_t s = 0; s < n_inc; ++s) {
        const DraftCand& dc = cands[(size_t)included[(size_t)s]];
        std::memcpy(solospec_h_carry_ids_.data() + s * W * carry_k, dc.carry_ids.data(), (size_t)(W * carry_k) * sizeof(int32_t));
        std::memcpy(solospec_h_carry_w_.data()   + s * W * carry_k, dc.carry_w.data(),   (size_t)(W * carry_k) * sizeof(float));
    }
    int rc = for_ranks(ranks_, [&](size_t ri, Rank& rk) -> int {
        const RadStream st = rk.ctx.stream();
        RAD_TRY(rad_memcpy_async(rk.d_solospec_carry_ids, solospec_h_carry_ids_.data(), n_tok * carry_k * (int64_t)sizeof(int32_t), st));
        RAD_TRY(rad_memcpy_async(rk.d_solospec_carry_w,   solospec_h_carry_w_.data(),   n_tok * carry_k * (int64_t)sizeof(float), st));
        RadBatch* rb = sched_.batch_for_mut((int)ri);
        if (!rb) return RAD_E_STATE;
        rb->lora_slot = rk.d_solospec_lora_slot;
        rb->solospec_block = W; rb->solospec_carry_k = carry_k;
        rb->solospec_n_reserved = (int32_t)solospec_cfg_.moe_reserved.size(); rb->solospec_mask_id = mask_id;
        rb->solospec_carry_ids = rk.d_solospec_carry_ids; rb->solospec_carry_w = rk.d_solospec_carry_w;
        rb->solospec_row_weights = rk.d_solospec_row_weights; rb->solospec_reserved = rk.d_solospec_reserved;
        return RAD_OK;
    });
    if (rc < 0 || (rc = prepare_release(db)) < 0) { sched_.solospec_draft_end(); return rc; }

    issue_what_.store(kIssueSoloSpecDraft, std::memory_order_release);
    step_batch_.store(db, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();

    rc = step_status_.load(std::memory_order_acquire);
    const int sy = for_ranks(ranks_, [](size_t, Rank& rk) { return rad_stream_sync(rk.ctx.stream()); });
    if (rc >= 0 && sy < 0) rc = sy;
    sched_.solospec_draft_end();
    if (rc < 0) { RAD_ERR("solospec: draft pass at step %d failed: %s", verify_b->step, rad_strerror(rc)); return rc; }

    const bool use_lt = solospec_cfg_.use_tree && solospec_litetree_.loaded();
    const int k_tree = solospec_cfg_.use_tree ? (use_lt && solospec_litetree_.num_candidates() > 0 ? solospec_litetree_.num_candidates() : solospec_cfg_.tree_k) : 1;
    std::vector<int32_t> cand_ids((size_t)(D * k_tree));
    std::vector<float> cand_lp((size_t)(D * k_tree)), hid_f32(use_lt ? (size_t)(D * meta_.n_embd) : 0), lt_scores;
    const uint32_t hid_dt = use_lt ? ranks_[0]->program.buffers[ranks_[0]->program.solospec_hidden].decl.dtype : (uint32_t)RAD_BF16;
    const int64_t  hid_eb = use_lt ? hid_elem_bytes(ranks_[0]->program) : 2;
    auto fetcher = [this](int32_t tid, float* dst, int64_t dim) { return solospec_fetch_embed(tid, dst, dim); };

    for (int64_t s = 0; s < n_inc; ++s) {
        const DraftCand& dc = cands[(size_t)included[(size_t)s]];
        for (int d = 0; d < D; ++d)
            solospec_merge_topk(s * D + d, k_tree, cand_ids.data() + d * k_tree, cand_lp.data() + d * k_tree, nullptr);
        if (!solospec_cfg_.use_tree) {
            int n_valid = 0;
            const int lim = std::min(D, cfg_.n_spec);
            while (n_valid < lim && cand_ids[(size_t)n_valid] >= 0) ++n_valid;
            if (n_valid > 0) (void)sched_.set_draft(dc.seq, cand_ids.data(), n_valid, nullptr);
        } else {
            const int n_nodes = std::min(solospec_cfg_.tree_nodes, cfg_.n_spec + 1);
            const int D_tree = std::min({ D, std::max(1, n_nodes - 1), use_lt ? solospec_litetree_.depth() : D });
            const float* scores_ptr = nullptr;
            if (use_lt && decode_plain_row(hid_dt, ranks_[0]->h_solospec_hidden + s * D * meta_.n_embd * hid_eb,
                                           hid_f32.data(), (int64_t)D_tree * meta_.n_embd)) {
                std::string lterr;
                if (solospec_litetree_.score(D_tree, k_tree, cand_ids.data(), cand_lp.data(), dc.pending,
                                             hid_f32.data(), fetcher, &lt_scores, &lterr) == RAD_OK)
                    scores_ptr = lt_scores.data();
                else RAD_WARN("solospec: LiteTree score fallback to stock tree: %s", lterr.c_str());
            }
            const solospec::TreeProposal tp = solospec::LiteTree::build_tree(
                D_tree, k_tree, cand_ids.data(), cand_lp.data(), dc.pending,
                n_nodes, scores_ptr, solospec_cfg_.stock_candidates);
            if (tp.tokens.size() > 1)
                (void)sched_.set_draft(dc.seq, tp.tokens.data() + 1, (int)tp.tokens.size() - 1, tp.parents.data() + 1);
        }
    }
    return RAD_OK;
}

}  /* namespace rad */
