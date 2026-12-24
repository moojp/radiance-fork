/* ja_guard.h -- context-aware Japanese script guard using 3-tier soft logit bias.
 *
 * Opt-in via environment variables (default OFF):
 *   RADIANCE_JA_GUARD_FILE     path to ja_bias_tiers.json (tier1_hangul_ids, tier2_nonjis_cjk_ids,
 *                              tier3_cn_curated_ids)
 *   RADIANCE_JA_GUARD_WEIGHTS  optional "w_hangul,w_nonjis_cn,w_cn_curated"
 *                              (default "-5.0,-12.0,-3.0"; finite, in [-100, 100])
 *   RADIANCE_JA_GUARD_MODELS   optional comma-separated model names ("*" or unset = all models)
 *   RADIANCE_JA_GUARD_LOG      optional "0" or "1" (default "1")
 */
#pragma once

#include <cstdint>
#include <string>

#include "util/json.h"

namespace rad {

enum : uint8_t {
    kJaGuardOff    = 0,
    kJaGuardBoth   = 1,
    kJaGuardCnOnly = 2,
    kJaGuardKrOnly = 3,
};

/* True when RADIANCE_JA_GUARD_FILE is configured and successfully loaded. */
bool ja_guard_enabled();

/* Human-readable summary of the loaded guard configuration. */
const std::string& ja_guard_summary();

/* Select the per-request 2-bit guard mode from normalized OpenAI chat `messages`. */
uint8_t ja_guard_select_mode(const std::string& model, const Json& messages,
                             bool has_client_bias, std::string* mode_name_out = nullptr,
                             std::string* reason_out = nullptr);

/* Whether per-request guard decisions should be logged. */
bool ja_guard_log_enabled();

/* Fill a [3, n_vocab_local] float table for this rank's vocabulary shard:
 *   row 0 (mode 1): both (hangul + cn)
 *   row 1 (mode 2): cn_only
 *   row 2 (mode 3): kr_only
 * Priority order matches Python JaScriptGuard: tier3 -> tier2 -> tier1 (highest wins on overlap).
 */
void ja_guard_fill_table(float* dst_3_by_nv, int64_t vocab_off, int64_t n_vocab_local);

}  /* namespace rad */
