/* trace_context_test.cpp -- W3C Trace Context `traceparent` parsing for request log lines. */
#include "rad_test.h"

#include "server/trace_context.h"

using namespace rad::server;

TEST(traceparent_accepts_the_w3c_example) {
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
             std::string("4bf92f3577b34da6a3ce929d0e0e4736"));
}

TEST(traceparent_trims_surrounding_whitespace) {
    CHECK_EQ(parse_traceparent(" \t00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01 \r\n"),
             std::string("4bf92f3577b34da6a3ce929d0e0e4736"));
}

TEST(traceparent_rejects_uppercase_hex) {
    CHECK_EQ(parse_traceparent("00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01"),
             std::string());
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00F067AA0BA902B7-01"),
             std::string());
    CHECK_EQ(parse_traceparent("0A-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
             std::string());
}

TEST(traceparent_rejects_zero_ids_and_ff_version) {
    CHECK_EQ(parse_traceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-01"),
             std::string());
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01"),
             std::string());
    CHECK_EQ(parse_traceparent("ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
             std::string());
}

TEST(traceparent_rejects_wrong_lengths_and_formats) {
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-1"),
             std::string());
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e473-00f067aa0ba902b7-01"),
             std::string());
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra"),
             std::string());
    CHECK_EQ(parse_traceparent("00_4bf92f3577b34da6a3ce929d0e0e4736_00f067aa0ba902b7_01"),
             std::string());
    CHECK_EQ(parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-0g"),
             std::string());
}

TEST(traceparent_accepts_a_future_version_with_an_extra_field) {
    CHECK_EQ(parse_traceparent("01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra"),
             std::string("4bf92f3577b34da6a3ce929d0e0e4736"));
    CHECK_EQ(parse_traceparent("01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
             std::string("4bf92f3577b34da6a3ce929d0e0e4736"));
}

RAD_TEST_MAIN()
