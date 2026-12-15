/* ttc.h -- Native C++ KV-shared parallel Test-Time Compute (TTC) helpers.
 *
 * Strictly opt-in (Off / N=1 by default). Zero external proxy, zero exec(), 100% pure inference:
 *   - Per-request JSON body `"ttc": {...}` + HTTP headers `X-TTC-*` (JSON > headers > server defaults)
 *   - Supports tool-equipped requests natively (falls back to General judge under Refine/Patch to
 *     preserve tool-call syntax), bypassing only on non-chat, multi-n, or internal recursion
 *   - Live scheduler-aware Elastic N admission respecting `max-ttc-seqs` & KV free-page safety floor
 *   - Nested-brace-safe `\boxed{...}` extraction, strict majority consensus (`>= N/2 + 1`) with
 *     immediate early cancellation of running sibling branches, exact-tie +1 tie-breaker branch
 *     from shared prompt KV, and GBNF-constrained Critic / Verification Judge fallback
 *   - Per-route `Auto` dispatch over latched CAST route (`Math`, `Patch`, `Refine`, `General`),
 *     disagreement-gated Pick + Bounded Search/Replace Patch (`Patch`), and context-aware 1-shot
 *     union synthesizer (`Refine`) with fail-safe unpatched-winner fallback.
 */
#pragma once
#include "../rad_core.h"
#include "http.h"
#include "oai.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rad::server {

/* Live scheduler & KV snapshot fed into Elastic N admission. */
struct TtcElasticInput {
    int     requested_n      = 1;
    bool    elastic          = true;
    int64_t max_ttc_seqs     = 0;     /* slot ceiling for TTC (0 = no slot cap) */
    int64_t active_seqs      = 0;     /* running + queued sequences BEFORE admitting this request */
    int64_t kv_tokens_used   = 0;
    int64_t kv_tokens_cached = 0;     /* evictable idle prefix-cache tokens */
    int64_t kv_tokens_total  = 0;     /* 0 = unknown/unlimited */
    double  kv_safety_floor  = 0.15;  /* drop to N=1 below 15% free KV */
    double  kv_caution_floor = 0.30;  /* cap at N<=2 below 30% free KV */
};

/* Resolved execution plan for a single request. */
struct TtcResolved {
    int         effective_n     = 1;
    TtcMode     mode            = TtcMode::Off; /* resolved execution mode when effective_n > 1 */
    bool        auto_requested  = false;        /* true when Auto was requested (enables CAST per-route dispatch) */
    bool        elastic         = true;
    bool        early_cancel    = true;
    int         patch_max_hunks = 5;
    float       patch_max_delta = 0.15f;
    int32_t     route_id        = -2;           /* -2=none, -1=abstain/OOD, >=0=primary CAST route index */
    std::string route_name;
    bool        active() const { return effective_n > 1 && mode != TtcMode::Off; }
    std::string bypass_reason;
};

struct TtcBranchSnapshot {
    int         index         = 0;
    bool        closed        = false;
    bool        finished_stop = false; /* Finish::Stop or Finish::StopString (preferred over Length) */
    std::string content;               /* final assistant content (reasoning already split or stripped) */
    std::string extracted;             /* cached normalized math answer */
    bool        think_closed  = true;  /* false if raw output contains an unclosed `<think>` block */
};

struct TtcConsensusResult {
    bool        has_majority   = false;
    int         winner_index   = -1;
    std::string winning_answer;
    int         majority_count = 0;
    int         distinct_count = 0;
};

struct TtcAgreementResult {
    bool             all_agree    = false;
    int              winner_index = -1;
    int              valid_count  = 0;
    std::vector<int> valid_indices;
};

struct TtcJudgeCandidate {
    int         branch_index = 0;
    std::string answer_label; /* short normalized answer for math, empty for non-math */
    std::string text;         /* candidate response text */
};

struct TtcPatchOptions {
    int    max_hunks          = 5;
    double max_delta_ratio    = 0.15;
    bool   check_code_balance = false;
};

struct TtcPatchResult {
    bool        ok            = false;
    bool        no_change     = false;
    std::string patched_text;
    int         hunks_applied = 0;
    std::string reject_reason;
};

const char* ttc_mode_name(TtcMode m);
bool        ttc_parse_mode(std::string_view s, TtcMode* out);
bool        ttc_parse_bool(std::string_view s, bool* out);

/* Parse optional `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic`, `X-TTC-Early-Cancel` headers into
 * fields of `*out` that were NOT already populated by the JSON body (JSON always wins). */
int ttc_apply_headers(const HttpRequest& req, TtcRequestOptions* out, ApiError* err);

/* Parse optional JSON `"ttc"` object from a chat request body into `*out`. */
int ttc_parse_json(const json& body, TtcRequestOptions* out, ApiError* err);

/* Compute live elastic N in [1, clamp(requested_n, 1, 16)]. */
int ttc_compute_elastic_n(const TtcElasticInput& in);

/* Deterministic prompt classifier for `mode == Auto` (returns true for math/proof/calculation). */
bool ttc_classify_prompt_is_math(std::string_view user_prompt);

/* Per-route Auto dispatch over latched CAST route & optional `cast.ttc_route_mode` override. */
TtcMode ttc_resolve_route_mode(TtcMode requested_mode,
                               const std::vector<TtcMode>& route_mode_overrides,
                               int32_t route_id,
                               std::string_view route_name,
                               std::string_view user_prompt);

/* Resolve full TTC execution plan for a chat request. */
TtcResolved ttc_resolve(const TtcConfig& server_cfg, int64_t max_ttc_seqs,
                        const TtcRequestOptions& req_opt, const std::string& reasoning_effort,
                        bool tools_present, bool multi_prompt_or_n, bool is_chat_oai,
                        std::string_view user_prompt, const SchedMetrics& sm,
                        int64_t server_in_flight);

/* Strip `<think>...</think>` reasoning blocks before extracting answers or aggregating. */
std::string ttc_strip_think(std::string_view text);

/* Returns false if raw text opens `<think>` without a closing `</think>`. */
bool ttc_has_closed_think(std::string_view raw_text);

/* Deterministic completeness checks for code_tech (balanced fences/brackets) & structured JSON. */
bool ttc_check_code_structure(std::string_view content);
bool ttc_check_json_complete(std::string_view content);

/* Normalize draft text for fast agreement gating (strip think, normalize newlines & whitespace). */
std::string ttc_normalize_for_agreement(std::string_view content);

/* Agreement gate + completeness filter across closed branches (0 extra calls when drafts agree). */
TtcAgreementResult ttc_check_draft_agreement(const std::vector<TtcBranchSnapshot>& snaps,
                                             std::string_view route_name);

/* Reject outputs leaking internal multi-draft meta-references (`draft 1`, `candidate 2`, etc.). */
bool ttc_has_meta_leak(std::string_view text);

/* Nested-brace-safe last `\boxed{...}` / `\fbox{...}` / `FINAL ANSWER:` extractor. */
std::string ttc_extract_math_answer(std::string_view text);

/* Normalize an extracted math answer for consensus voting. */
std::string ttc_normalize_math_answer(std::string_view raw);

/* Evaluate strict majority (`>= total_n / 2 + 1`) across completed branches. */
TtcConsensusResult ttc_check_math_majority(const std::vector<TtcBranchSnapshot>& branches,
                                           int total_n);

/* Returns true iff there is an exact top-count math tie that +1 shared-KV branch can resolve
 * into a strict majority (`top_count + 1 >= ((current_n + 1) / 2) + 1`). */
bool ttc_should_spawn_math_tiebreak(const std::vector<TtcBranchSnapshot>& branches,
                                    int current_n);

/* Build tight GBNF grammar constraining Critic output strictly to `WINNER: 1` .. `WINNER: N`. */
std::string ttc_build_critic_grammar(int n_candidates);

/* Build concise internal judge prompt (Math Verification Judge or General/Patch Critic). */
std::string ttc_build_judge_prompt(TtcMode mode, std::string_view user_prompt,
                                   const std::vector<TtcJudgeCandidate>& candidates,
                                   std::string_view route_name = {});

/* Parse 0-based winner index `[0, n_candidates)` from judge output, or -1 if malformed. */
int ttc_parse_judge_winner(std::string_view judge_text, int n_candidates);

/* Build context-aware targeted Search/Replace patch prompt for `Patch` mode.
 * Returns empty string if context window cannot safely fit prompt + winner + 1.25x decode headroom. */
std::string ttc_build_patch_prompt(std::string_view user_prompt,
                                   std::string_view route_name,
                                   std::string_view winner_text,
                                   const std::vector<TtcJudgeCandidate>& competing_drafts,
                                   int64_t max_ctx_tokens,
                                   int max_hunks = 5,
                                   double max_delta_ratio = 0.15);

/* Validate and apply `NO_CHANGE` or strict `<<<SEARCH ... === ... >>>REPLACE` hunks with hard
 * C++ safety bounds (max hunks, max mutated char delta, unique anchors, no meta-leaks, optional
 * code balance check). */
TtcPatchResult ttc_apply_patch_hunks(std::string_view winner_text,
                                     std::string_view patch_output,
                                     const TtcPatchOptions& opt = TtcPatchOptions{});

/* Build dynamic context-aware 1-shot union synthesis prompt for `Refine` mode.
 * Never mid-truncates a draft: keeps all N drafts whole if they fit; falls back to top-2 whole;
 * returns empty string if even top-2 cannot fit with output headroom. */
std::string ttc_build_refine_prompt(std::string_view user_prompt,
                                    std::string_view route_name,
                                    const std::vector<TtcJudgeCandidate>& drafts,
                                    int64_t max_ctx_tokens);

}  /* namespace rad::server */
