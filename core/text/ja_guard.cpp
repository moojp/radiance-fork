/* ja_guard.cpp -- context-aware Japanese script guard using 3-tier soft logit bias.
 *
 * Parity port of Strata's serve/ja_script_guard.py.
 */
#include "text/ja_guard.h"

#include "rad_internal.h"

#include <iconv.h>

#include <bitset>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace rad {
namespace {

constexpr int kUserLookback    = 2;
constexpr int kToolCnThreshold = 8;
constexpr int kToolKrThreshold = 5;

struct JaGuardConfig {
    bool enabled      = false;
    bool log_enabled  = true;
    bool all_models   = true;
    std::set<std::string> models;
    std::vector<int32_t> tier1_hangul_ids;
    std::vector<int32_t> tier2_nonjis_cjk_ids;
    std::vector<int32_t> tier3_cn_curated_ids;
    float w_hangul     = -5.0f;
    float w_nonjis_cn  = -12.0f;
    float w_cn_curated = -3.0f;
    std::string summary;
};

static bool is_valid_weight(double v) {
    return std::isfinite(v) && v >= -100.0 && v <= 100.0;
}

static bool parse_weights(const char* raw, float* w1, float* w2, float* w3) {
    if (!raw || !*raw) return true;
    double vals[3] = { *w1, *w2, *w3 };
    const char* p = raw;
    for (int i = 0; i < 3; ++i) {
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        double v = std::strtod(p, &end);
        if (end == p || !is_valid_weight(v)) return false;
        vals[i] = v;
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (i < 2) {
            if (*p != ',') return false;
            ++p;
        }
    }
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != '\0') return false;
    *w1 = static_cast<float>(vals[0]);
    *w2 = static_cast<float>(vals[1]);
    *w3 = static_cast<float>(vals[2]);
    return true;
}

static void parse_models(const char* raw, JaGuardConfig* cfg) {
    if (!raw || !*raw) {
        cfg->all_models = true;
        return;
    }
    cfg->all_models = false;
    std::string_view sv(raw);
    size_t pos = 0;
    while (pos <= sv.size()) {
        size_t comma = sv.find(',', pos);
        std::string_view tok = (comma == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok == "*") {
            cfg->all_models = true;
            cfg->models.clear();
            return;
        }
        if (!tok.empty()) cfg->models.emplace(tok);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (cfg->models.empty()) cfg->all_models = true;
}

static bool load_ids(const Json& obj, const char* key, std::vector<int32_t>* out) {
    auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->is_array()) return false;
    out->reserve(it->size());
    for (const auto& el : *it) {
        if (el.is_boolean() || !el.is_number_integer()) return false;
        const int64_t tid = el.get<int64_t>();
        if (tid < 0 || tid > INT32_MAX) return false;
        out->push_back(static_cast<int32_t>(tid));
    }
    return true;
}

static JaGuardConfig load_config() {
    JaGuardConfig cfg;
    const char* file = std::getenv("RADIANCE_JA_GUARD_FILE");
    if (!file || !*file) return cfg;

    if (const char* log_env = std::getenv("RADIANCE_JA_GUARD_LOG")) {
        if (std::strcmp(log_env, "0") == 0 || std::strcmp(log_env, "false") == 0 ||
            std::strcmp(log_env, "off") == 0)
            cfg.log_enabled = false;
    }

    if (!parse_weights(std::getenv("RADIANCE_JA_GUARD_WEIGHTS"),
                       &cfg.w_hangul, &cfg.w_nonjis_cn, &cfg.w_cn_curated)) {
        RAD_ERR("ja_guard: invalid RADIANCE_JA_GUARD_WEIGHTS (expected 3 finite numbers in [-100,100])");
        return cfg;
    }
    parse_models(std::getenv("RADIANCE_JA_GUARD_MODELS"), &cfg);

    std::ifstream ifs(file);
    if (!ifs) {
        RAD_ERR("ja_guard: cannot open RADIANCE_JA_GUARD_FILE='%s'", file);
        return cfg;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    Json data;
    try {
        data = Json::parse(oss.str());
    } catch (const std::exception& e) {
        RAD_ERR("ja_guard: failed to parse '%s': %s", file, e.what());
        return cfg;
    }
    if (!data.is_object()) {
        RAD_ERR("ja_guard: '%s' must contain a JSON object", file);
        return cfg;
    }
    if (!load_ids(data, "tier1_hangul_ids", &cfg.tier1_hangul_ids) ||
        !load_ids(data, "tier2_nonjis_cjk_ids", &cfg.tier2_nonjis_cjk_ids) ||
        !load_ids(data, "tier3_cn_curated_ids", &cfg.tier3_cn_curated_ids)) {
        RAD_ERR("ja_guard: invalid token ID list in '%s'", file);
        return cfg;
    }

    cfg.enabled = !cfg.tier1_hangul_ids.empty() || !cfg.tier2_nonjis_cjk_ids.empty() ||
                  !cfg.tier3_cn_curated_ids.empty();
    if (!cfg.enabled) {
        RAD_WARN("ja_guard: '%s' has no token IDs; guard disabled", file);
        return cfg;
    }

    std::string models_s = cfg.all_models ? "*" : "";
    if (!cfg.all_models) {
        for (const auto& m : cfg.models) {
            if (!models_s.empty()) models_s += ", ";
            models_s += m;
        }
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "models=[%s] (hangul=%zu@%.3g, nonjis_cn=%zu@%.3g, cn_curated=%zu@%.3g)",
                  models_s.c_str(),
                  cfg.tier1_hangul_ids.size(), (double)cfg.w_hangul,
                  cfg.tier2_nonjis_cjk_ids.size(), (double)cfg.w_nonjis_cn,
                  cfg.tier3_cn_curated_ids.size(), (double)cfg.w_cn_curated);
    cfg.summary = buf;
    RAD_INFO("ja_guard: loaded %s from %s", cfg.summary.c_str(), file);
    return cfg;
}

static const JaGuardConfig& get_cfg() {
    static const JaGuardConfig cfg = load_config();
    return cfg;
}

/* Decode next UTF-8 codepoint from s[pos..end). Advances pos; returns 0xFFFD on malformed byte. */
static uint32_t next_utf8(const std::string& s, size_t* pos) {
    const size_t n = s.size();
    const unsigned char c0 = static_cast<unsigned char>(s[*pos]);
    if (c0 < 0x80u) {
        ++(*pos);
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && *pos + 1 < n) {
        const unsigned char c1 = static_cast<unsigned char>(s[*pos + 1]);
        if ((c1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
            *pos += 2;
            return cp >= 0x80u ? cp : 0xFFFDu;
        }
    } else if ((c0 & 0xF0u) == 0xE0u && *pos + 2 < n) {
        const unsigned char c1 = static_cast<unsigned char>(s[*pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[*pos + 2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                                ((uint32_t)(c1 & 0x3Fu) << 6) |
                                (uint32_t)(c2 & 0x3Fu);
            *pos += 3;
            return cp >= 0x800u ? cp : 0xFFFDu;
        }
    } else if ((c0 & 0xF8u) == 0xF0u && *pos + 3 < n) {
        const unsigned char c1 = static_cast<unsigned char>(s[*pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[*pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[*pos + 3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                                ((uint32_t)(c1 & 0x3Fu) << 12) |
                                ((uint32_t)(c2 & 0x3Fu) << 6) |
                                (uint32_t)(c3 & 0x3Fu);
            *pos += 4;
            return (cp >= 0x10000u && cp <= 0x10FFFFu) ? cp : 0xFFFDu;
        }
    }
    ++(*pos);
    return 0xFFFDu;
}

static std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

static bool is_hangul(uint32_t o) {
    return (0xAC00u <= o && o <= 0xD7AFu) ||
           (0x1100u <= o && o <= 0x11FFu) ||
           (0x3130u <= o && o <= 0x318Fu) ||
           (0xA960u <= o && o <= 0xA97Fu) ||
           (0xD7B0u <= o && o <= 0xD7FFu);
}

static bool is_cjk(uint32_t o) {
    return (0x4E00u <= o && o <= 0x9FFFu) ||
           (0x3400u <= o && o <= 0x4DBFu) ||
           (0xF900u <= o && o <= 0xFAFFu) ||
           (0x20000u <= o && o <= 0x2FA1Fu);
}

static bool is_jp_compat_ideograph(uint32_t o) {
    return 0xFA0Eu <= o && o <= 0xFA2Du;
}

/* EXTRA_CN_SIMP = "个决况凉冲哦并从" */
static bool is_extra_cn_simp(uint32_t o) {
    switch (o) {
        case 0x4E2Au: case 0x51B3u: case 0x51B5u: case 0x51C9u:
        case 0x51B2u: case 0x54E6u: case 0x5E76u: case 0x4ECEu:
            return true;
        default:
            return false;
    }
}

/* JP_WHITELIST = "剝頰塡𠮟髙﨑𠮷噓嚙醬繫鷗麵俱吞啞蠟瘦彅" */
static bool is_jp_whitelist(uint32_t o) {
    switch (o) {
        case 0x525Du: case 0x9830u: case 0x5861u: case 0x20B9Fu:
        case 0x9AD9u: case 0xFA11u: case 0x20BB7u: case 0x5653u:
        case 0x5699u: case 0x91ACu: case 0x7E6Bu: case 0x9DD7u:
        case 0x9EB5u: case 0x4FF1u: case 0x541Eu: case 0x555Eu:
        case 0x881Fu: case 0x7626u: case 0x5F45u:
            return true;
        default:
            return false;
    }
}

static bool is_cp932(uint32_t cp) {
    if (cp >= 0x10000u) return false;
    static std::once_flag once;
    static std::bitset<65536> table;
    static bool iconv_ok = false;
    std::call_once(once, [] {
        iconv_t cd = iconv_open("CP932", "UTF-32LE");
        if (cd == (iconv_t)-1) cd = iconv_open("WINDOWS-31J", "UTF-32LE");
        if (cd == (iconv_t)-1) {
            RAD_WARN("ja_guard: iconv_open(CP932) failed; non-JIS CJK detection may over-trigger");
            return;
        }
        iconv_ok = true;
        auto fill_range = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t c = lo; c <= hi; ++c) {
                uint32_t in_val = c;
                char* inbuf = reinterpret_cast<char*>(&in_val);
                size_t inleft = sizeof(in_val);
                char outbuf[8];
                char* outp = outbuf;
                size_t outleft = sizeof(outbuf);
                iconv(cd, nullptr, nullptr, nullptr, nullptr);
                const size_t rc = iconv(cd, &inbuf, &inleft, &outp, &outleft);
                if (rc != (size_t)-1 && inleft == 0) table.set(c);
            }
        };
        fill_range(0x3400u, 0x4DBFu);
        fill_range(0x4E00u, 0x9FFFu);
        fill_range(0xF900u, 0xFAFFu);
        iconv_close(cd);
    });
    if (!iconv_ok) return true;
    return table.test(cp);
}

static int find_hangul(const std::string& text, int limit, uint32_t* first_cp) {
    int count = 0;
    *first_cp = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const uint32_t cp = next_utf8(text, &pos);
        if (cp >= 0x1100u && is_hangul(cp)) {
            if (*first_cp == 0) *first_cp = cp;
            ++count;
            if (count >= limit) return count;
        }
    }
    return count;
}

static int find_non_jp_cjk(const std::string& text, int limit, uint32_t* first_cp) {
    int count = 0;
    *first_cp = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const uint32_t cp = next_utf8(text, &pos);
        if (is_extra_cn_simp(cp) ||
            (cp >= 0x3400u && is_cjk(cp) && !is_jp_whitelist(cp) &&
             !is_jp_compat_ideograph(cp) && !is_cp932(cp))) {
            if (*first_cp == 0) *first_cp = cp;
            ++count;
            if (count >= limit) return count;
        }
    }
    return count;
}

static std::string ascii_lower(std::string_view s) {
    std::string out;
    out.resize(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        out[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
    }
    return out;
}

static bool match_kr_keyword(const std::string& lower, std::string* matched) {
    static constexpr const char* kKw[] = {
        "韓国語", "ハングル", "朝鮮語", "한국", "korean", "hangul"
    };
    for (const char* kw : kKw) {
        if (lower.find(kw) != std::string::npos) {
            if (matched) *matched = kw;
            return true;
        }
    }
    return false;
}

static bool match_cn_keyword(const std::string& lower, std::string* matched) {
    static constexpr const char* kKw[] = {
        "中国語", "簡体字", "繁体字", "中文", "北京語", "普通話",
        "ピンイン", "拼音", "chinese", "mandarin"
    };
    for (const char* kw : kKw) {
        if (lower.find(kw) != std::string::npos) {
            if (matched) *matched = kw;
            return true;
        }
    }
    /* simplified\s+chinese */
    size_t pos = 0;
    const std::string_view a = "simplified";
    const std::string_view b = "chinese";
    while ((pos = lower.find(a, pos)) != std::string::npos) {
        size_t p = pos + a.size();
        size_t ws_start = p;
        while (p < lower.size() &&
               (lower[p] == ' ' || lower[p] == '\t' || lower[p] == '\n' ||
                lower[p] == '\r' || lower[p] == '\f' || lower[p] == '\v'))
            ++p;
        if (p > ws_start && lower.compare(p, b.size(), b) == 0) {
            if (matched) *matched = lower.substr(pos, p + b.size() - pos);
            return true;
        }
        pos += a.size();
    }
    return false;
}

static std::string content_text(const Json& content, bool include_tool_results) {
    if (content.is_string()) return content.get_ref<const std::string&>();
    if (!content.is_array()) return {};
    std::string out;
    auto append_line = [&](const std::string& s) {
        if (!out.empty()) out.push_back('\n');
        out += s;
    };
    for (const auto& item : content) {
        if (item.is_string()) {
            append_line(item.get_ref<const std::string&>());
        } else if (item.is_object()) {
            if (!include_tool_results) {
                auto tit = item.find("type");
                if (tit != item.end() && tit->is_string() &&
                    tit->get_ref<const std::string&>() == "tool_result")
                    continue;
            }
            auto tx = item.find("text");
            if (tx != item.end() && tx->is_string()) {
                append_line(tx->get_ref<const std::string&>());
            } else {
                auto sub = item.find("content");
                if (sub != item.end() && sub->is_string())
                    append_line(sub->get_ref<const std::string&>());
            }
        }
    }
    return out;
}

static std::string tool_result_text(const Json& content) {
    if (!content.is_array()) return {};
    std::string out;
    for (const auto& item : content) {
        if (!item.is_object()) continue;
        auto tit = item.find("type");
        if (tit == item.end() || !tit->is_string() ||
            tit->get_ref<const std::string&>() != "tool_result")
            continue;
        auto cit = item.find("content");
        if (cit == item.end()) continue;
        std::string sub = content_text(*cit, true);
        if (!sub.empty()) {
            if (!out.empty()) out.push_back('\n');
            out += sub;
        }
    }
    return out;
}

static void extract_recent_texts(const Json& messages, std::string* recent_user_out,
                                 std::string* fresh_tool_out) {
    recent_user_out->clear();
    fresh_tool_out->clear();
    if (!messages.is_array()) return;

    std::vector<std::string> user_msgs;
    int64_t last_assistant_idx = -1;
    const int64_t n = static_cast<int64_t>(messages.size());
    for (int64_t i = 0; i < n; ++i) {
        const Json& msg = messages[static_cast<size_t>(i)];
        if (!msg.is_object()) continue;
        auto rit = msg.find("role");
        if (rit == msg.end() || !rit->is_string()) continue;
        const std::string& role = rit->get_ref<const std::string&>();
        if (role == "assistant") {
            last_assistant_idx = i;
        } else if (role == "user") {
            auto cit = msg.find("content");
            if (cit != msg.end()) {
                std::string txt = content_text(*cit, false);
                if (!txt.empty()) user_msgs.push_back(std::move(txt));
            }
        }
    }

    const size_t start_u = user_msgs.size() > static_cast<size_t>(kUserLookback)
                               ? user_msgs.size() - static_cast<size_t>(kUserLookback)
                               : 0;
    for (size_t i = start_u; i < user_msgs.size(); ++i) {
        if (!recent_user_out->empty()) recent_user_out->push_back('\n');
        *recent_user_out += user_msgs[i];
    }

    for (int64_t i = last_assistant_idx + 1; i < n; ++i) {
        const Json& msg = messages[static_cast<size_t>(i)];
        if (!msg.is_object()) continue;
        auto rit = msg.find("role");
        if (rit == msg.end() || !rit->is_string()) continue;
        const std::string& role = rit->get_ref<const std::string&>();
        auto cit = msg.find("content");
        if (cit == msg.end()) continue;
        if (role == "tool") {
            std::string txt = content_text(*cit, true);
            if (!txt.empty()) {
                if (!fresh_tool_out->empty()) fresh_tool_out->push_back('\n');
                *fresh_tool_out += txt;
            }
        } else if (role == "user") {
            std::string txt = tool_result_text(*cit);
            if (!txt.empty()) {
                if (!fresh_tool_out->empty()) fresh_tool_out->push_back('\n');
                *fresh_tool_out += txt;
            }
        }
    }
}

}  /* namespace */

bool ja_guard_enabled() {
    return get_cfg().enabled;
}

bool ja_guard_log_enabled() {
    return get_cfg().log_enabled;
}

const std::string& ja_guard_summary() {
    return get_cfg().summary;
}

uint8_t ja_guard_select_mode(const std::string& model, const Json& messages,
                             bool has_client_bias, std::string* mode_name_out,
                             std::string* reason_out) {
    const JaGuardConfig& cfg = get_cfg();
    if (!cfg.enabled) {
        if (mode_name_out) *mode_name_out = "disabled";
        return kJaGuardOff;
    }
    if (!cfg.all_models) {
        std::string_view m(model);
        while (!m.empty() && (m.front() == ' ' || m.front() == '\t')) m.remove_prefix(1);
        while (!m.empty() && (m.back() == ' ' || m.back() == '\t')) m.remove_suffix(1);
        if (cfg.models.find(std::string(m)) == cfg.models.end()) {
            if (mode_name_out) *mode_name_out = "model_unmatched";
            return kJaGuardOff;
        }
    }
    if (has_client_bias) {
        if (mode_name_out) *mode_name_out = "client_bias";
        return kJaGuardOff;
    }

    std::string recent_user_text, fresh_tool_text;
    extract_recent_texts(messages, &recent_user_text, &fresh_tool_text);
    const std::string user_lower = ascii_lower(recent_user_text);

    std::string kr_reason;
    std::string matched;
    if (match_kr_keyword(user_lower, &matched)) {
        kr_reason = "user_kw('" + matched + "')";
    } else {
        uint32_t first_cp = 0;
        if (find_hangul(recent_user_text, 1, &first_cp) >= 1) {
            kr_reason = "user_script('" + cp_to_utf8(first_cp) + "')";
        } else {
            const int cnt = find_hangul(fresh_tool_text, kToolKrThreshold, &first_cp);
            if (cnt >= kToolKrThreshold) {
                kr_reason = "tool_script(>=" + std::to_string(cnt) + ",'" + cp_to_utf8(first_cp) + "')";
            }
        }
    }

    std::string cn_reason;
    matched.clear();
    if (match_cn_keyword(user_lower, &matched)) {
        cn_reason = "user_kw('" + matched + "')";
    } else {
        uint32_t first_cp = 0;
        if (find_non_jp_cjk(recent_user_text, 1, &first_cp) >= 1) {
            cn_reason = "user_script('" + cp_to_utf8(first_cp) + "')";
        } else {
            const int cnt = find_non_jp_cjk(fresh_tool_text, kToolCnThreshold, &first_cp);
            if (cnt >= kToolCnThreshold) {
                cn_reason = "tool_script(>=" + std::to_string(cnt) + ",'" + cp_to_utf8(first_cp) + "')";
            }
        }
    }

    if (!kr_reason.empty() && !cn_reason.empty()) {
        if (mode_name_out) *mode_name_out = "bypass_both";
        if (reason_out) *reason_out = "kr=" + kr_reason + ",cn=" + cn_reason;
        return kJaGuardOff;
    }
    if (!kr_reason.empty()) {
        if (mode_name_out) *mode_name_out = "bypass_kr";
        if (reason_out) *reason_out = kr_reason;
        return kJaGuardCnOnly;
    }
    if (!cn_reason.empty()) {
        if (mode_name_out) *mode_name_out = "bypass_cn";
        if (reason_out) *reason_out = cn_reason;
        return kJaGuardKrOnly;
    }
    if (mode_name_out) *mode_name_out = "guard_both";
    if (reason_out) reason_out->clear();
    return kJaGuardBoth;
}

void ja_guard_fill_table(float* dst_3_by_nv, int64_t vocab_off, int64_t n_vocab_local) {
    if (!dst_3_by_nv || n_vocab_local <= 0) return;
    std::memset(dst_3_by_nv, 0, sizeof(float) * static_cast<size_t>(3) * static_cast<size_t>(n_vocab_local));
    const JaGuardConfig& cfg = get_cfg();
    if (!cfg.enabled) return;

    auto write_tier = [&](float* row, const std::vector<int32_t>& ids, float w) {
        if (w == 0.0f) return;
        for (int32_t tid : ids) {
            const int64_t col = static_cast<int64_t>(tid) - vocab_off;
            if (col >= 0 && col < n_vocab_local) row[col] = w;
        }
    };

    float* row_both = dst_3_by_nv;
    float* row_cn   = dst_3_by_nv + n_vocab_local;
    float* row_kr   = dst_3_by_nv + 2 * n_vocab_local;

    /* Lower priority first so higher-priority tiers win on overlap. */
    write_tier(row_both, cfg.tier3_cn_curated_ids, cfg.w_cn_curated);
    write_tier(row_both, cfg.tier2_nonjis_cjk_ids, cfg.w_nonjis_cn);
    write_tier(row_both, cfg.tier1_hangul_ids,     cfg.w_hangul);

    write_tier(row_cn, cfg.tier3_cn_curated_ids, cfg.w_cn_curated);
    write_tier(row_cn, cfg.tier2_nonjis_cjk_ids, cfg.w_nonjis_cn);

    write_tier(row_kr, cfg.tier1_hangul_ids, cfg.w_hangul);
}

}  /* namespace rad */
