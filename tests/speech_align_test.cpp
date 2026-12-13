/* tests/speech_align_test.cpp -- forced alignment's text side (core/server/speech_align.h): the
 * words a transcript is split into and the times a marker's classes become. Every expected value
 * is the reference's own output (transformers' processing_qwen3_asr: split_words_for_alignment
 * with no language, _fix_timestamps), so a word list or a time here is the reference's.
 */
#include "rad_test.h"

#include "server/speech_align.h"

#include <string>
#include <vector>

using namespace rad::server;

namespace {
using Words = std::vector<std::string>;
using Times = std::vector<int64_t>;
}  /* namespace */

/* Punctuation is dropped without breaking a word; the apostrophe stays. */
TEST(a_word_keeps_letters_numbers_and_the_apostrophe) {
    CHECK(align_words("Hello, world! It's U.S.-made.") ==
          Words({ "Hello", "world", "It's", "USmade" }));
    CHECK(align_words("—…").empty());
}

/* A CJK ideograph is a word of its own; whitespace is Python's, ideographic space and the
 * information separators included. */
TEST(ideographs_are_words_and_any_unicode_space_breaks) {
    CHECK(align_words("我爱你 hello") == Words({ "我", "爱", "你", "hello" }));
    CHECK(align_words("  tab\tsep　ideo 42nd café ") ==
          Words({ "tab", "sep", "ideo", "42nd", "café" }));
    CHECK(align_words("x\x1fy") == Words({ "x", "y" }));
}

/* Times already in order stand. */
TEST(ordered_times_are_kept) {
    CHECK(align_fix_times({ 0, 80, 160, 240 }) == Times({ 0, 80, 160, 240 }));
    CHECK(align_fix_times({ 0, 0, 0 }) == Times({ 0, 0, 0 }));
    CHECK(align_fix_times({}).empty());
}

/* Two or fewer out of order are snapped to the nearer standing neighbour (the left on a tie),
 * or to the only one there is. */
TEST(a_short_outlier_block_snaps_to_a_neighbour) {
    CHECK(align_fix_times({ 0, 80, 800, 160, 240 }) == Times({ 0, 80, 80, 160, 240 }));
    CHECK(align_fix_times({ 0, 400, 80, 160, 240, 320 }) == Times({ 0, 0, 80, 160, 240, 320 }));
    CHECK(align_fix_times({ 800, 80, 160, 240, 880 }) == Times({ 80, 80, 160, 240, 880 }));
    CHECK(align_fix_times({ 0, 80, 1600, 1680, 1760, 240, 320 }) ==
          Times({ 0, 80, 1600, 1680, 1760, 1760, 1760 }));
}

/* More than two are interpolated between their neighbours, or flattened to the one there is. */
TEST(a_long_outlier_block_is_interpolated) {
    CHECK(align_fix_times({ 0, 1000, 1100, 1200, 160, 240, 320, 400 }) ==
          Times({ 0, 40, 80, 120, 160, 240, 320, 400 }));
    CHECK(align_fix_times({ 0, 1000, 1100, 1200, 1300, 100, 240, 320, 400, 480, 560 }) ==
          Times({ 0, 20, 40, 60, 80, 100, 240, 320, 400, 480, 560 }));
    CHECK(align_fix_times({ 400, 480, 0, 0, 0, 0, 560 }) == Times({ 0, 0, 0, 0, 0, 0, 560 }));
    CHECK(align_fix_times({ 240, 160, 80, 0 }) == Times({ 240, 240, 240, 240 }));
}
