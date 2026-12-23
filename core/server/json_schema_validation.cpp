#include "json_schema_validation.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

namespace rad {
namespace server {
namespace {

using Json = rad::Json;

bool contains_unique_items(const Json& s) {
    if (s.is_object()) {
        for (auto it = s.begin(); it != s.end(); ++it) {
            if (it.key() == "uniqueItems" || contains_unique_items(it.value())) return true;
        }
    } else if (s.is_array()) {
        for (const Json& v : s)
            if (contains_unique_items(v)) return true;
    }
    return false;
}

bool contains_enabled_unique_items(const Json& s) {
    if (s.is_object()) {
        for (auto it = s.begin(); it != s.end(); ++it) {
            if (it.key() == "uniqueItems" && it.value().is_boolean() && it.value().get<bool>())
                return true;
            if (it.key() != "enum" && it.key() != "const" && it.key() != "default" &&
                it.key() != "examples" && contains_enabled_unique_items(it.value())) return true;
        }
    } else if (s.is_array()) {
        for (const Json& v : s)
            if (contains_enabled_unique_items(v)) return true;
    }
    return false;
}

bool has_non_local_ref(const Json& s) {
    if (s.is_object()) {
        for (auto it = s.begin(); it != s.end(); ++it) {
            if (it.key() == "$ref") {
                if (!it.value().is_string()) return true;
                const std::string ref = it.value().get_ref<std::string>();
                if (ref.empty() || ref[0] != '#') return true;
            }
            if (it.key() != "enum" && it.key() != "const" && it.key() != "default" &&
                it.key() != "examples" && has_non_local_ref(it.value()))
                return true;
        }
    } else if (s.is_array()) {
        for (const Json& v : s)
            if (has_non_local_ref(v)) return true;
    }
    return false;
}

bool check_schema(const Json& s, std::string* why) {
    if (!s.is_object()) return true;
    for (auto it = s.begin(); it != s.end(); ++it) {
        const std::string& k = it.key();
        const Json& v = it.value();
        if (k == "uniqueItems") {
            if (!v.is_boolean()) {
                if (why) *why = "uniqueItems must be a boolean";
                return false;
            }
            continue;
        }
        if (k == "$ref") {
            if (!v.is_string() || v.get_ref<std::string>().empty() ||
                v.get_ref<std::string>()[0] != '#') {
                if (why) *why = "uniqueItems below a non-local $ref cannot be resolved";
                return false;
            }
            continue;
        }
        if (k == "properties" || k == "$defs" || k == "definitions") {
            if (!v.is_object()) {
                if (why) *why = k + " is not a schema map";
                return false;
            }
            for (auto child = v.begin(); child != v.end(); ++child)
                if (!check_schema(child.value(), why)) return false;
            continue;
        }
        if (k == "allOf" || k == "anyOf" || k == "oneOf" || k == "prefixItems") {
            if (!v.is_array()) {
                if (why) *why = k + " is not an array of schemas";
                return false;
            }
            for (const Json& child : v)
                if (!check_schema(child, why)) return false;
            continue;
        }
        if (k == "items") {
            if (v.is_array()) {
                for (const Json& child : v)
                    if (!check_schema(child, why)) return false;
            } else if (!check_schema(v, why)) return false;
            continue;
        }
        if (k == "additionalProperties" || k == "additionalItems") {
            if (!check_schema(v, why)) return false;
            continue;
        }
        if (k == "type" || k == "required" || k == "enum" || k == "const" ||
            k == "minItems" || k == "maxItems" || k == "description" || k == "title" ||
            k == "default" || k == "examples" || k == "deprecated" || k == "readOnly" ||
            k == "writeOnly" || k == "$schema" || k == "$id" || k == "$anchor" ||
            k == "$comment")
            continue;
        /* Once any enabled uniqueItems constraint is present, every other validation keyword
         * must be understood by the final validator. This prevents an ignored constraint from
         * changing anyOf/oneOf branch selection or dropping a nested check. */
        if (why) *why = "uniqueItems schema uses unsupported keyword " + k;
        return false;
    }
    return true;
}

bool json_equal(const Json& a, const Json& b) {
    if (a.is_number() && b.is_number()) return a == b;
    if (a.type() != b.type()) return false;
    if (a.is_object()) {
        if (a.size() != b.size()) return false;
        for (auto it = a.begin(); it != a.end(); ++it) {
            auto other = b.find(it.key());
            if (other == b.end() || !json_equal(it.value(), other.value())) return false;
        }
        return true;
    }
    if (a.is_array()) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (!json_equal(a.at(i), b.at(i))) return false;
        return true;
    }
    return a == b;
}

bool integer_value(const Json& v) {
    if (v.is_number_integer()) return true;
    if (!v.is_number_float()) return false;
    const double d = v.get<double>();
    return std::isfinite(d) && std::trunc(d) == d;
}

bool one_type(const std::string& t, const Json& v) {
    if (t == "null") return v.is_null();
    if (t == "boolean") return v.is_boolean();
    if (t == "object") return v.is_object();
    if (t == "array") return v.is_array();
    if (t == "string") return v.is_string();
    if (t == "number") return v.is_number();
    if (t == "integer") return integer_value(v);
    return false;
}

bool type_matches(const Json& s, const Json& v) {
    auto it = s.find("type");
    if (it == s.end()) return true;
    if (it->is_string()) return one_type(it->get_ref<std::string>(), v);
    if (!it->is_array()) return false;
    for (const Json& t : *it)
        if (t.is_string() && one_type(t.get_ref<std::string>(), v)) return true;
    return false;
}

struct Outcome {
    enum class Kind { Valid, NoMatch, Violation, Unsupported } kind = Kind::Valid;
    std::string message;
};

Outcome valid() { return {}; }
Outcome no_match() { return {Outcome::Kind::NoMatch, {}}; }
Outcome unsupported(const std::string& why) {
    return {Outcome::Kind::Unsupported, why};
}
Outcome violation(const std::string& why) {
    return {Outcome::Kind::Violation, why};
}

class UniqueValidator {
public:
    explicit UniqueValidator(const Json& root) : root_(&root) {}

    Outcome eval(const Json* schema, const Json& value, const std::string& path,
                 bool match_only, int depth = 0) {
        if (!schema) return unsupported("missing schema");
        if (schema->is_boolean()) return schema->get<bool>() ? valid() : no_match();
        if (!schema->is_object()) return unsupported("schema is not an object or boolean");
        if (depth > 256) return unsupported("schema reference nesting exceeds 256");

        auto ref = schema->find("$ref");
        if (ref != schema->end()) {
            if (!ref->is_string() || ref->get_ref<std::string>().empty() ||
                ref->get_ref<std::string>()[0] != '#')
                return unsupported("non-local or invalid $ref");
            const Json* resolved = nullptr;
            try {
                resolved = &root_->at(Json::json_pointer(ref->get_ref<std::string>().substr(1)));
            } catch (...) {
                return unsupported("unresolved local $ref");
            }
            Outcome r = eval(resolved, value, path, match_only, depth + 1);
            if (r.kind != Outcome::Kind::Valid) return r;
        }

        if (!type_matches(*schema, value)) return no_match();
        auto constant = schema->find("const");
        if (constant != schema->end() && !json_equal(*constant, value)) return no_match();
        auto enumeration = schema->find("enum");
        if (enumeration != schema->end()) {
            if (!enumeration->is_array()) return unsupported("enum is not an array");
            bool found = false;
            for (const Json& candidate : *enumeration)
                if (json_equal(candidate, value)) { found = true; break; }
            if (!found) return no_match();
        }
        auto required = schema->find("required");
        if (required != schema->end() && value.is_object()) {
            if (!required->is_array()) return unsupported("required is not an array");
            for (const Json& key : *required) {
                if (!key.is_string()) return unsupported("required key is not a string");
                if (!value.contains(key.get_ref<std::string>())) return no_match();
            }
        }
        auto min_items = schema->find("minItems");
        if (min_items != schema->end() && value.is_array()) {
            if (!min_items->is_number_integer()) return unsupported("minItems is not an integer");
            if (value.size() < (size_t)min_items->get<int64_t>()) return no_match();
        }
        auto max_items = schema->find("maxItems");
        if (max_items != schema->end() && value.is_array()) {
            if (!max_items->is_number_integer()) return unsupported("maxItems is not an integer");
            if (value.size() > (size_t)max_items->get<int64_t>()) return no_match();
        }

        if (!match_only) {
            auto unique = schema->find("uniqueItems");
            if (unique != schema->end() && unique->is_boolean() && unique->get<bool>() &&
                value.is_array()) {
                for (size_t i = 0; i < value.size(); ++i)
                    for (size_t j = i + 1; j < value.size(); ++j)
                        if (json_equal(value.at(i), value.at(j)))
                            return violation("uniqueItems violation at " + path + ": elements " +
                                             std::to_string(i) + " and " + std::to_string(j) +
                                             " are equal");
            }
        }

        auto properties = schema->find("properties");
        if (properties != schema->end() && value.is_object()) {
            if (!properties->is_object()) return unsupported("properties is not an object");
            for (auto pit = properties->begin(); pit != properties->end(); ++pit) {
                auto actual = value.find(pit.key());
                if (actual == value.end()) continue;
                Outcome r = eval(&pit.value(), actual.value(), path + "." + pit.key(), match_only,
                                 depth + 1);
                if (r.kind != Outcome::Kind::Valid) return r;
            }
        }
        auto additional = schema->find("additionalProperties");
        if (additional != schema->end() && value.is_object()) {
            if (additional->is_boolean() && !additional->get<bool>()) {
                for (auto vit = value.begin(); vit != value.end(); ++vit) {
                    const bool named = properties != schema->end() && properties->is_object() &&
                                       properties->contains(vit.key());
                    if (!named) return no_match();
                }
            } else if (additional->is_object()) {
                for (auto vit = value.begin(); vit != value.end(); ++vit) {
                    const bool named = properties != schema->end() && properties->is_object() &&
                                       properties->contains(vit.key());
                    if (named) continue;
                    Outcome r = eval(&additional.value(), vit.value(),
                                     path + "." + vit.key(), match_only, depth + 1);
                    if (r.kind != Outcome::Kind::Valid) return r;
                }
            }
        }

        auto prefix = schema->find("prefixItems");
        if (prefix != schema->end() && value.is_array()) {
            if (!prefix->is_array()) return unsupported("prefixItems is not an array");
            const size_t n = std::min(prefix->size(), value.size());
            for (size_t i = 0; i < n; ++i) {
                Outcome r = eval(&prefix->at(i), value.at(i), path + "[" + std::to_string(i) + "]",
                                 match_only, depth + 1);
                if (r.kind != Outcome::Kind::Valid) return r;
            }
        }
        auto items = schema->find("items");
        if (items != schema->end() && value.is_array()) {
            if (items->is_object() || items->is_boolean()) {
                const size_t start = prefix != schema->end() && prefix->is_array()
                                         ? std::min(prefix->size(), value.size()) : 0;
                for (size_t i = start; i < value.size(); ++i) {
                    Outcome r = eval(&items.value(), value.at(i),
                                     path + "[" + std::to_string(i) + "]", match_only, depth + 1);
                    if (r.kind != Outcome::Kind::Valid) return r;
                }
            } else if (items->is_array()) {
                const size_t n = std::min(items->size(), value.size());
                for (size_t i = 0; i < n; ++i) {
                    Outcome r = eval(&items->at(i), value.at(i),
                                     path + "[" + std::to_string(i) + "]", match_only, depth + 1);
                    if (r.kind != Outcome::Kind::Valid) return r;
                }
                auto extra = schema->find("additionalItems");
                if (extra != schema->end() && (extra->is_object() || extra->is_boolean()) &&
                    value.size() > items->size()) {
                    for (size_t i = items->size(); i < value.size(); ++i) {
                        Outcome r = eval(&extra.value(), value.at(i),
                                         path + "[" + std::to_string(i) + "]", match_only,
                                         depth + 1);
                        if (r.kind != Outcome::Kind::Valid) return r;
                    }
                }
            } else return unsupported("items has an invalid shape");
        }

        auto all = schema->find("allOf");
        if (all != schema->end()) {
            if (!all->is_array()) return unsupported("allOf is not an array");
            for (const Json& branch : *all) {
                Outcome r = eval(&branch, value, path, match_only, depth + 1);
                if (r.kind != Outcome::Kind::Valid) return r;
            }
        }

        for (const char* keyword : {"anyOf", "oneOf"}) {
            auto alternatives = schema->find(keyword);
            if (alternatives == schema->end()) continue;
            if (!alternatives->is_array()) return unsupported(std::string(keyword) + " is not an array");
            int structural = 0, accepted = 0;
            bool saw_violation = false, saw_unsupported = false;
            std::string violation_message, unsupported_message;
            for (const Json& branch : *alternatives) {
                Outcome m = eval(&branch, value, path, true, depth + 1);
                if (m.kind == Outcome::Kind::Unsupported) {
                    saw_unsupported = true;
                    unsupported_message = m.message;
                    continue;
                }
                if (m.kind != Outcome::Kind::Valid) continue;
                ++structural;
                Outcome r = eval(&branch, value, path, false, depth + 1);
                if (r.kind == Outcome::Kind::Valid) ++accepted;
                else if (r.kind == Outcome::Kind::Violation) {
                    saw_violation = true;
                    violation_message = r.message;
                } else if (r.kind == Outcome::Kind::Unsupported) {
                    saw_unsupported = true;
                    unsupported_message = r.message;
                }
            }
            if (std::string(keyword) == "anyOf") {
                if (accepted > 0) return valid();
                if (saw_violation) return violation(violation_message);
                if (saw_unsupported) return unsupported(unsupported_message);
                return no_match();
            }
            if (accepted == 1 && saw_unsupported)
                return unsupported(unsupported_message);
            if (accepted == 1) return valid();
            if (accepted > 1) return no_match();
            if (saw_violation) return violation(violation_message);
            if (saw_unsupported) return unsupported(unsupported_message);
            if (structural == 0) return no_match();
            return no_match();
        }
        return valid();
    }

private:
    const Json* root_;
};

}  /* namespace */

Json schema_for_grammar(const Json& schema) {
    if (!schema.is_object()) return schema;
    Json out = schema;
    out.erase("uniqueItems");
    for (auto it = out.begin(); it != out.end(); ++it) {
        const std::string& k = it.key();
        Json& v = it.value();
        if (k == "properties" || k == "$defs" || k == "definitions" ||
            k == "patternProperties" || k == "dependentSchemas") {
            if (v.is_object())
                for (auto child = v.begin(); child != v.end(); ++child)
                    child.value() = schema_for_grammar(child.value());
        } else if (k == "allOf" || k == "anyOf" || k == "oneOf" || k == "prefixItems") {
            if (v.is_array())
                for (Json& child : v) child = schema_for_grammar(child);
        } else if (k == "items") {
            if (v.is_array()) {
                for (Json& child : v) child = schema_for_grammar(child);
            } else {
                v = schema_for_grammar(v);
            }
        } else if (k == "additionalProperties" || k == "additionalItems" || k == "contains" ||
                   k == "not" || k == "if" || k == "then" || k == "else" ||
                   k == "unevaluatedProperties" || k == "unevaluatedItems") {
            v = schema_for_grammar(v);
        }
    }
    return out;
}

bool schema_supports_unique_items(const Json& schema, std::string* why) {
    if (!contains_enabled_unique_items(schema)) return true;
    if (has_non_local_ref(schema)) {
        if (why) *why = "a non-local $ref cannot be checked for uniqueItems";
        return false;
    }
    return check_schema(schema, why);
}

std::string unique_items_violation(const Json& schema, const Json& value) {
    UniqueValidator validator(schema);
    Outcome result = validator.eval(&schema, value, "$", false);
    if (result.kind == Outcome::Kind::Violation) return result.message;
    if (result.kind == Outcome::Kind::Unsupported)
        return "uniqueItems could not be checked safely: " + result.message;
    if (result.kind == Outcome::Kind::NoMatch && contains_enabled_unique_items(schema))
        return "uniqueItems could not be checked safely: generated value does not match the schema";
    return {};
}

UniqueItemsError validate_unique_items_reply(
    const Json& response_schema, const std::map<std::string, Json>& tool_schemas,
    const ParsedMessage& msg, std::string_view raw_text) {
    const bool has_call = msg.open_call || !msg.tool_calls.empty();
    const bool has_content = !msg.content.empty();
    if (!response_schema.is_null() && contains_enabled_unique_items(response_schema) &&
        (has_content || !has_call)) {
        std::string candidate = has_content ? msg.content : std::string(raw_text);
        if (!candidate.empty()) {
            Json value;
            try {
                value = Json::parse(candidate);
            } catch (...) {
                return { "response_format", "generated content is not valid JSON" };
            }
            const std::string why = unique_items_violation(response_schema, value);
            if (!why.empty()) return { "response_format", why };
        }
    }
    const size_t completed_calls = msg.tool_calls.size() -
        (msg.open_call && !msg.tool_calls.empty() ? 1 : 0);
    for (size_t i = 0; i < completed_calls; ++i) {
        const ToolCall& call = msg.tool_calls[i];
        auto schema = tool_schemas.find(call.name);
        if (schema == tool_schemas.end() || !contains_enabled_unique_items(schema->second)) continue;
        Json arguments;
        try {
            arguments = Json::parse(call.arguments);
        } catch (...) {
            continue;  /* The existing incomplete-call check owns this case. */
        }
        const std::string why = unique_items_violation(schema->second, arguments);
        if (!why.empty())
            return { "tool_calls", "function '" + call.name + "' arguments: " + why };
    }
    return {};
}

}  /* namespace server */
}  /* namespace rad */
