/* scaling.cpp -- the scale rules of a PEFT adapter_config.json (scaling.h). */
#include "scaling.h"
#include "lora_internal.h"

#include "util/json.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace rad {
namespace lora {

int read_adapter_scaling(const Json& cfg, const std::string& where, AdapterScaling* out,
                         std::string* err) {
    *out = AdapterScaling{};
    if (!cfg.contains("r") || !cfg["r"].is_number_integer() || cfg["r"].get<int64_t>() <= 0)
        return fail(err, RAD_E_FORMAT, where + ": no positive integer `r`");
    if (!cfg.contains("lora_alpha") || !cfg["lora_alpha"].is_number())
        return fail(err, RAD_E_FORMAT, where + ": no numeric `lora_alpha`");
    out->r = cfg["r"].get<int64_t>();
    out->alpha = cfg["lora_alpha"].get<double>();
    out->rslora = cfg.contains("use_rslora") && cfg["use_rslora"].is_boolean() &&
                  cfg["use_rslora"].get<bool>();
    /* PEFT's get_pattern_key: a key matches a module whose name ends in it on a dot boundary,
     * `(.*\.)?(key)$` from the start of the name, and the first matching key in the file's order
     * wins. */
    for (const char* which : { "rank_pattern", "alpha_pattern" }) {
        if (!cfg.contains(which) || cfg[which].is_null()) continue;
        if (!cfg[which].is_object())
            return fail(err, RAD_E_FORMAT, where + ": " + which + " is not an object");
        if (cfg[which].size() > 1024)
            return fail(err, RAD_E_FORMAT, where + ": " + which + " has more than 1024 entries");
        for (auto it = cfg[which].begin(); it != cfg[which].end(); ++it) {
            if (!it.value().is_number())
                return fail(err, RAD_E_FORMAT, where + ": " + which + "[" + it.key() +
                                                   "] is not a number");
            AdapterScaling::Pattern p;
            p.key = it.key();
            if (p.key.size() > 256)
                return fail(err, RAD_E_FORMAT, where + ": " + which + " key exceeds 256 bytes");
            /* Reject catastrophic backtracking constructs (backreferences or nested quantifiers)
             * before handing untrusted adapter_config.json patterns to std::regex. */
            bool unsafe_re = false;
            int paren_quant = 0;
            std::vector<bool> grp_has_quant;
            for (size_t k = 0; k < p.key.size() && !unsafe_re; ++k) {
                const char ch = p.key[k];
                if (ch == '\\') {
                    if (k + 1 < p.key.size() && p.key[k + 1] >= '1' && p.key[k + 1] <= '9')
                        unsafe_re = true;
                    ++k;
                    continue;
                }
                if (ch == '(') {
                    grp_has_quant.push_back(false);
                    if (grp_has_quant.size() > 16) unsafe_re = true;
                } else if (ch == ')') {
                    const bool had = !grp_has_quant.empty() && grp_has_quant.back();
                    if (!grp_has_quant.empty()) grp_has_quant.pop_back();
                    if (had && k + 1 < p.key.size() &&
                        (p.key[k + 1] == '*' || p.key[k + 1] == '+' || p.key[k + 1] == '{'))
                        unsafe_re = true;
                    if (had && !grp_has_quant.empty()) grp_has_quant.back() = true;
                } else if (ch == '*' || ch == '+' || ch == '{') {
                    ++paren_quant;
                    if (paren_quant > 16) unsafe_re = true;
                    if (!grp_has_quant.empty()) grp_has_quant.back() = true;
                }
            }
            if (unsafe_re)
                return fail(err, RAD_E_FORMAT, where + ": " + which + " key '" + p.key +
                                                   "' contains nested quantifiers or backreferences");
            try {
                p.re = std::regex("(.*\\.)?(" + p.key + ")$", std::regex::ECMAScript);
            } catch (const std::regex_error& e) {
                return fail(err, RAD_E_FORMAT, where + ": " + which + " key '" + p.key +
                                                   "' is not a regex this engine reads (" + e.what() + ")");
            }
            p.v = it.value().get<double>();
            if (!std::isfinite(p.v))
                return fail(err, RAD_E_FORMAT, where + ": " + which + "[" + p.key +
                                                   "] is not a finite number");
            if (!std::strcmp(which, "rank_pattern")) {
                if (!it.value().is_number_integer() || p.v <= 0 || p.v > (double)INT32_MAX)
                    return fail(err, RAD_E_FORMAT, where + ": rank_pattern[" + p.key +
                                                       "] is not a positive integer");
                out->rank_pattern.push_back(std::move(p));
            } else {
                out->alpha_pattern.push_back(std::move(p));
            }
        }
    }
    return RAD_OK;
}

int64_t AdapterScaling::rank_of(const std::string& name) const {
    for (const Pattern& p : rank_pattern)
        if (std::regex_match(name, p.re)) return (int64_t)p.v;
    return r;
}

double AdapterScaling::alpha_of(const std::string& name) const {
    for (const Pattern& p : alpha_pattern)
        if (std::regex_match(name, p.re)) return p.v;
    return alpha;
}

double AdapterScaling::scale(double a, int64_t rank) const {
    return rslora ? a / std::sqrt((double)rank) : a / (double)rank;
}

}  /* namespace lora */
}  /* namespace rad */
