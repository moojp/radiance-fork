#include "rad_test.h"

#include "server/json_schema_validation.h"

using rad::Json;
using rad::server::ParsedMessage;
using rad::server::ToolCall;
using rad::server::UniqueItemsError;
using rad::server::unique_items_violation;

TEST(unique_items_deep_equality_and_numeric_equality) {
    const Json schema = Json::parse(R"({"type":"array","uniqueItems":true})");
    CHECK(unique_items_violation(schema, Json::parse(R"([1,2,3])")).empty());
    CHECK(!unique_items_violation(schema, Json::parse(R"([1,1])")).empty());
    CHECK(!unique_items_violation(schema, Json::parse(R"([1,1.0])")).empty());
    CHECK(unique_items_violation(schema, Json::parse(R"([1,2.0])")).empty());
    CHECK(!unique_items_violation(schema,
        Json::parse(R"([{"a":1,"b":2},{"b":2,"a":1}])")).empty());
    CHECK(unique_items_violation(schema,
        Json::parse(R"([{"a":1,"b":2},{"a":1,"b":3}])")).empty());
    CHECK(!unique_items_violation(schema, Json::parse(R"([[1,2],[1,2]])")).empty());
    CHECK(!unique_items_violation(Json::parse(R"({"type":"object","uniqueItems":true})"),
        Json::parse(R"([1,1])")).empty());
    CHECK(unique_items_violation(schema, Json::parse(R"([[1,2],[2,1]])")).empty());
    const Json not_unique = Json::parse(R"({"type":"array","uniqueItems":false})");
    CHECK(unique_items_violation(not_unique, Json::parse(R"([1,1])")).empty());
}

TEST(unique_items_recurses_through_properties_items_and_refs) {
    const Json schema = Json::parse(R"({
        "type":"object",
        "properties":{"items":{"type":"array","uniqueItems":true}},
        "$defs":{"tag_array":{"type":"array","uniqueItems":true}},
        "additionalProperties":{"$ref":"#/$defs/tag_array"}
    })");
    CHECK(unique_items_violation(schema,
        Json::parse(R"({"items":[1,2],"other":[3,4]})")).empty());
    CHECK(!unique_items_violation(schema,
        Json::parse(R"({"items":[1,1],"other":[3,4]})")).empty());
    CHECK(!unique_items_violation(schema,
        Json::parse(R"({"items":[1,2],"other":[3,3]})")).empty());
    const Json nested = Json::parse(R"({
        "type":"array",
        "items":{"type":"array","uniqueItems":true}
    })");
    CHECK(unique_items_violation(nested, Json::parse(R"([[1,2],[3,4]])")).empty());
    CHECK(!unique_items_violation(nested, Json::parse(R"([[1,2],[3,3]])")).empty());
}

TEST(unique_items_any_of_only_checks_matching_branches) {
    const Json schema = Json::parse(R"({
        "anyOf":[
            {"type":"array","uniqueItems":true},
            {"type":"array","minItems":3}
        ]
    })");
    CHECK(!unique_items_violation(schema, Json::parse(R"([1,1])")).empty());
    CHECK(unique_items_violation(schema, Json::parse(R"([1,2,3])")).empty());
    CHECK(unique_items_violation(schema, Json::parse(R"([1,1,2])")).empty());
    const Json all = Json::parse(R"({
        "allOf":[{"type":"array"},{"type":"array","uniqueItems":true}]
    })");
    CHECK(!unique_items_violation(all, Json::parse(R"([1,1])")).empty());
    CHECK(unique_items_violation(all, Json::parse(R"([1,2])")).empty());
    const Json ambiguous = Json::parse(R"({
        "oneOf":[
            {"type":"array","uniqueItems":true},
            {"$ref":"#/$defs/missing"}
        ],
        "$defs":{}
    })");
    CHECK(!unique_items_violation(ambiguous, Json::parse(R"([1,2])")).empty());
}

TEST(unique_items_reply_validates_response_and_complete_tool_calls) {
    const Json response = Json::parse(R"({"type":"array","uniqueItems":true})");
    ParsedMessage msg;
    msg.content = R"([1,1])";
    UniqueItemsError error = rad::server::validate_unique_items_reply(response, {}, msg, msg.content);
    CHECK_EQ(error.param, std::string("response_format"));
    CHECK(!error.message.empty());
    msg.content = R"([1,2])";
    error = rad::server::validate_unique_items_reply(response, {}, msg, msg.content);
    CHECK(error.message.empty());

    const Json tool = Json::parse(R"({
        "type":"object","properties":{"tags":{"type":"array","uniqueItems":true}}
    })");
    std::map<std::string, Json> tools{{"lookup", tool}};
    msg = ParsedMessage{};
    msg.tool_calls.push_back(ToolCall{"id", "lookup", R"({"tags":[1,1]})"});
    error = rad::server::validate_unique_items_reply(Json(), tools, msg, "raw");
    CHECK_EQ(error.param, std::string("tool_calls"));
    CHECK(!error.message.empty());
    msg.tool_calls[0].arguments = R"({"tags":[1,2]})";
    error = rad::server::validate_unique_items_reply(Json(), tools, msg, "raw");
    CHECK(error.message.empty());
    msg.open_call = true;
    msg.tool_calls[0].arguments = R"({"tags":[1,1]})";
    error = rad::server::validate_unique_items_reply(Json(), tools, msg, "raw");
    CHECK(error.message.empty());
    msg.tool_calls.push_back(ToolCall{"id2", "lookup", R"({"tags":[1,1]})"});
    error = rad::server::validate_unique_items_reply(Json(), tools, msg, "raw");
    CHECK_EQ(error.param, std::string("tool_calls"));
}

TEST(unique_items_grammar_copy_and_admission_preflight) {
    const Json schema = Json::parse(R"({
        "type":"object","properties":{"x":{"type":"array","uniqueItems":true}},
        "uniqueItems":false
    })");
    const Json copy = rad::server::schema_for_grammar(schema);
    CHECK(!copy.contains("uniqueItems"));
    CHECK(!copy.at("properties").at("x").contains("uniqueItems"));
    CHECK(schema.contains("uniqueItems"));
    std::string why;
    CHECK(rad::server::schema_supports_unique_items(schema, &why));
    const Json unsupported = Json::parse(R"({
        "anyOf":[{"type":"array","uniqueItems":true}],"not":{"type":"array","uniqueItems":true}
    })");
    CHECK(!rad::server::schema_supports_unique_items(unsupported, &why));
    CHECK(!why.empty());
    const Json ignored_constraint = Json::parse(R"({
        "anyOf":[
            {"type":"object","minProperties":2},
            {"type":"object","properties":{"x":{"type":"array","uniqueItems":true}}}
        ]
    })");
    CHECK(!rad::server::schema_supports_unique_items(ignored_constraint, &why));
    CHECK(why.find("minProperties") != std::string::npos);
    const Json external_ref = Json::parse(R"({"$ref":"https://example.com/schema.json"})");
    CHECK(rad::server::schema_supports_unique_items(external_ref, &why));
    const Json external_ref_with_unique = Json::parse(R"({
        "anyOf":[{"$ref":"https://example.com/schema.json"},{"type":"array","uniqueItems":true}]
    })");
    CHECK(!rad::server::schema_supports_unique_items(external_ref_with_unique, &why));
    CHECK(why.find("non-local") != std::string::npos);
    const Json instance_data = Json::parse(R"({"enum":[{"uniqueItems":true,"x":1}]})");
    CHECK(rad::server::schema_supports_unique_items(instance_data, &why));
    const Json data_copy = rad::server::schema_for_grammar(instance_data);
    CHECK(data_copy.at("enum").at(0).contains("uniqueItems"));
}

TEST(unique_items_typebox_literal_union_schema) {
    const Json schema = Json::parse(R"({
        "type":"object",
        "properties":{
            "components":{
                "type":"array",
                "items":{"anyOf":[{"const":"lexical"},{"const":"vectors"}]},
                "minItems":1,
                "uniqueItems":true
            }
        },
        "additionalProperties":false
    })");
    std::string why;
    CHECK(rad::server::schema_supports_unique_items(schema, &why));
    const Json grammar_schema = rad::server::schema_for_grammar(schema);
    CHECK(!grammar_schema.at("properties").at("components").contains("uniqueItems"));
    CHECK(unique_items_violation(schema,
        Json::parse(R"({"components":["lexical","vectors"]})")).empty());
    CHECK(unique_items_violation(schema,
        Json::parse(R"({"components":["vectors","lexical"]})")).empty());
    CHECK(unique_items_violation(schema,
        Json::parse(R"({"components":["lexical"]})")).empty());
    CHECK(!unique_items_violation(schema,
        Json::parse(R"({"components":["lexical","vectors","lexical"]})")).empty());
}

RAD_TEST_MAIN()
