/* Final-output JSON Schema checks for constraints the grammar compiler cannot express. */
#pragma once

#include "iface.h"

#include <map>
#include <string>
#include <string_view>

namespace rad {
namespace server {

struct UniqueItemsError {
    std::string param;
    std::string message;
};

/* A grammar-only copy: uniqueItems is enforced by the final-output validator, not by GBNF. */
Json schema_for_grammar(const Json& schema);

/* Refuse a schema at admission when a uniqueItems constraint cannot be checked safely. */
bool schema_supports_unique_items(const Json& schema, std::string* why = nullptr);

/* Empty means no violation; otherwise names the first duplicate or unsupported construct. */
std::string unique_items_violation(const Json& schema, const Json& value);

/* Validate a completed reply. Tool arguments that are still incomplete are left to the existing
 * calls_complete check; a complete call with an unknown tool schema is not silently validated. */
UniqueItemsError validate_unique_items_reply(
    const Json& response_schema, const std::map<std::string, Json>& tool_schemas,
    const ParsedMessage& msg, std::string_view raw_text);

}  /* namespace server */
}  /* namespace rad */
