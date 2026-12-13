/* tests/speech_align_test.cpp -- forced alignment (core/server/speech_align.h).
 *
 *   Text     the words a transcript is split into and the times a marker's classes become. Every
 *            expected value is the reference's own output (transformers' processing_qwen3_asr:
 *            split_words_for_alignment with no language, _fix_timestamps).
 *   Route    POST /v1/audio/align over a faked engine: the plugin's words and its classes read
 *            back as times.
 *   Speech   timestamp_granularities on /v1/audio/speech: each piece aligned by the fleet's
 *            aligner through a Front, its times placed after the pieces before it, in the JSON
 *            response or as one event a piece; refused where it cannot be served.
 */
#include "server_fakes.h"

#include "rad_align.h"
#include "server/front.h"
#include "server/speech_align.h"

#include <cstring>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {
using Words = std::vector<std::string>;
using Times = std::vector<int64_t>;

/* An aligner over fakes: every clip heard, marker i answered with class i + 1, so word w starts
 * at (2w + 1) units and ends at (2w + 2), 80 ms a unit. */
struct Aligner {
    FakeAudio    audio;
    FakeEmbedder embed;
    SpeechFormat fmt;
    std::unique_ptr<Fixture> f;
    Aligner() {
        audio.max_clip = 160000;
        embed.width = RAD_ALIGN_POOLED;
        fmt.align_prompt = "{audio}{words}";
        fmt.align_marker = 300;
        fmt.align_unit_ms = 80;
        fmt.languages = { { "en", "English" } };
        f.reset(new Fixture(Fixture::Tweak{ [this](ServerOptions& o, Deps& d) {
            d.mm = &audio;
            d.embed = &embed;
            d.speech = &fmt;
            o.plugin_words = RAD_ALIGN_MAX_WORDS;
        } }));
        f->sched.embedding.assign(RAD_ALIGN_POOLED, 0.0f);
        for (int32_t i = 0; i < RAD_ALIGN_MAX_MARKERS; ++i) {
            const int32_t cls = i + 1;
            std::memcpy(&f->sched.embedding[2 * (size_t)i], &cls, sizeof cls);
        }
    }
};

HttpResponse align_form(Server& s, const std::string& text, const std::string& file) {
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/audio/align";
    q.form.push_back(FormPart{ "file", "a.wav", "audio/wav", file });
    q.form.push_back(FormPart{ "text", "", "", text });
    return s.router().dispatch(std::move(q));
}

/* A speech model whose fleet entry names `aligner` (empty: none), and the Front both sit behind. */
struct Pair {
    Aligner al;
    FakeAudioGen gen;
    Front front{ TransportOptions{}, 0 };
    std::unique_ptr<Fixture> tts;
    explicit Pair(const std::string& aligner = "aligner") {
        gen.per_window = 800;   /* a piece: 3 windows of 800 stereo samples, 0.15 s at 8 kHz */
        gen.inf.split_words = 3;
        front.add("aligner", {}, 1000, false);
        front.attach("aligner", {}, al.f->srv.get());
        tts.reset(new Fixture(Fixture::Tweak{ [this, aligner](ServerOptions& o, Deps& d) {
            d.audio = &gen;
            d.front = &front;
            o.audio_model = true;
            o.aligner = aligner;
        } }));
    }
    HttpResponse post(json extra) {
        json b = { { "input", "one two three, four five six, seven." }, { "instructions", "pop" },
                   { "timestamp_granularities", { "word" } } };
        for (auto it = extra.begin(); it != extra.end(); ++it) b[it.key()] = it.value();
        return tts->post("/v1/audio/speech", b.dump());
    }
};

/* The words of "one two three, four five six, seven." in three pieces of 0.15 s each. */
json expected_words() {
    json w = json::array();
    const char* const said[] = { "one", "two", "three", "four", "five", "six", "seven" };
    for (int i = 0; i < 7; ++i) {
        const double at = 0.15 * (i / 3), k = i % 3;
        w.push_back(json{ { "word", said[i] },
                          { "start", std::round((at + 0.08 * (2 * k + 1)) * 1000) / 1000 },
                          { "end", std::round((at + 0.08 * (2 * k + 2)) * 1000) / 1000 } });
    }
    return w;
}

bool same_words(const json& a, const json& b) {
    if (!a.is_array() || a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].value("word", "") != b[i].value("word", "") ||
            std::abs(a[i].value("start", -1.0) - b[i].value("start", -2.0)) > 1e-9 ||
            std::abs(a[i].value("end", -1.0) - b[i].value("end", -2.0)) > 1e-9)
            return false;
    return true;
}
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

/* ================================================================== the route */

/* The plugin is handed the prompt's length and each marker's position, and its classes come back
 * as each word's start and end; an unknown language and a transcript of no words are refused. */
TEST(the_align_route_times_each_word_from_its_markers_classes) {
    Aligner a;
    HttpResponse r = align_form(*a.f->srv, "Hello, world!", tone(1600));
    REQUIRE_EQ(r.status, 200);
    const json j = json::parse(r.body);
    CHECK_EQ(j.value("task", ""), std::string("align"));
    CHECK(same_words(j["words"], json::parse(R"([{"word":"Hello","start":0.08,"end":0.16},
                                                  {"word":"world","start":0.24,"end":0.32}])")));
    CHECK_EQ(align_form(*a.f->srv, "?!", tone(1600)).status, 400);
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/audio/align";
    q.form.push_back(FormPart{ "file", "a.wav", "audio/wav", tone(1600) });
    q.form.push_back(FormPart{ "text", "", "", "hi" });
    q.form.push_back(FormPart{ "language", "", "", "xx" });
    const HttpResponse bad = a.f->srv->router().dispatch(std::move(q));
    CHECK_EQ(bad.status, 400);
    CHECK_EQ(str_at(json::parse(bad.body)["error"], "param"), std::string("language"));
}

/* ================================================================== speech */

/* The whole response is one JSON object: the audio as it would have come, base64, and every
 * piece's words, each piece's times after the audio of the pieces before it. */
TEST(speech_with_word_times_is_the_audio_and_its_words_in_one_object) {
    Pair p;
    HttpResponse plain = p.tts->post("/v1/audio/speech",
                                     json{ { "input", "one two three, four five six, seven." },
                                           { "instructions", "pop" } }.dump());
    REQUIRE_EQ(plain.status, 200);
    HttpResponse r = p.post(json::object());
    REQUIRE_EQ(r.status, 200);
    CHECK_EQ(r.content_type, std::string("application/json"));
    const json j = json::parse(r.body);
    CHECK_EQ(j.value("response_format", ""), std::string("wav"));
    CHECK_EQ(j.value("sample_rate", 0), 8000);
    std::vector<uint8_t> audio;
    CHECK(base64_decode(j.value("audio", ""), &audio));
    CHECK(std::string(audio.begin(), audio.end()) == plain.body);
    CHECK(same_words(j["words"], expected_words()));
    CHECK_EQ(p.tts->srv->in_flight(), (int64_t)0);
}

/* Streamed as events, each piece's words follow its audio as speech.audio.words, then the usage. */
TEST(streamed_speech_sends_each_pieces_words_as_it_ends) {
    Pair p;
    HttpResponse r = p.post(json{ { "stream", true } });
    REQUIRE_EQ(r.status, 200);
    const std::vector<json> es = sse_events(drain(r));
    json words = json::array();
    int events = 0;
    for (const json& e : es)
        if (e.value("type", "") == "speech.audio.words") {
            CHECK_EQ(e.value("piece", -1), events);
            ++events;
            for (const json& w : e["words"]) words.push_back(w);
        }
    CHECK_EQ(events, 3);
    CHECK(same_words(words, expected_words()));
    REQUIRE(!es.empty());
    CHECK_EQ(es.back().value("type", ""), std::string("speech.audio.done"));
}

/* Without an aligner, as raw bytes, or for anything but words, the request is refused before any
 * audio is made; the aligner's own refusal of a piece is the request's 400. */
TEST(speech_word_times_are_refused_where_they_cannot_be_served) {
    {
        Pair p("");
        const HttpResponse r = p.post(json::object());
        CHECK_EQ(r.status, 400);
        CHECK_EQ(str_at(json::parse(r.body)["error"], "param"),
                 std::string("timestamp_granularities"));
        CHECK_EQ(p.gen.n_got(), (size_t)0);
    }
    Pair p;
    CHECK_EQ(p.post(json{ { "stream_format", "audio" }, { "response_format", "pcm" } }).status, 400);
    CHECK_EQ(p.post(json{ { "timestamp_granularities", { "segment" } } }).status, 400);
    CHECK_EQ(p.post(json{ { "timestamp_granularities", "word" } }).status, 400);
    CHECK_EQ(p.gen.n_got(), (size_t)0);
    /* An empty list asks for nothing: the audio as ever. */
    const HttpResponse none = p.post(json{ { "timestamp_granularities", json::array() } });
    CHECK_EQ(none.status, 200);
    CHECK_EQ(none.content_type, std::string("audio/wav"));
    p.al.audio.max_clip = 100;
    const HttpResponse r = p.post(json::object());
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("aligner 'aligner'") != std::string::npos);
    CHECK_EQ(p.tts->srv->in_flight(), (int64_t)0);
}
