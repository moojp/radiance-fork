/* plugin_api_test.cpp -- plugin-owned HTTP routes (rad_api.h), in process.
 *
 * The mounts and routes are static tables, as an architecture plugin's rad_arch_api returns them.
 * The server copies them at construction and mounts each route under its namespace and model; the
 * handlers write their own JSON through the response writer and call the host's tokenize/score
 * services. The front case checks that the model path segment selects and reaches a model's own
 * router.
 */
#include "server_fakes.h"

#include "server/front.h"

#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {

int write_json(const Json& j, RadApiResponse* res) {
    const std::string body = j.dump();
    return res->write(res->writer, body.data(), (int64_t)body.size()) < 0 ? RAD_E_STATE : RAD_OK;
}

int echo(const RadApiHost* host, const RadApiRequest* req, RadApiResponse* res) {
    Json j = Json::object();
    j["model"] = host->model_id ? host->model_id : "";
    j["method"] = req->method ? req->method : "";
    j["path"] = req->path ? req->path : "";
    Json query = Json::object();
    for (int64_t i = 0; req->query && i < req->n_query; ++i)
        query[req->query[i].name] = req->query[i].value ? req->query[i].value : "";
    Json params = Json::object();
    for (int64_t i = 0; req->params && i < req->n_params; ++i)
        params[req->params[i].name] = req->params[i].value ? req->params[i].value : "";
    Json headers = Json::object();
    for (int64_t i = 0; req->headers && i < req->n_headers; ++i)
        headers[req->headers[i].name] = req->headers[i].value ? req->headers[i].value : "";
    j["query"] = std::move(query);
    j["params"] = std::move(params);
    j["headers"] = std::move(headers);
    j["authenticated"] = req->authenticated != 0;
    j["raw_peer"] = req->raw_peer ? req->raw_peer : "";
    res->status = 201;
    res->set_content_type(res->meta_writer, "application/x-test");
    return write_json(j, res);
}

int tokenize_route(const RadApiHost* host, const RadApiRequest* req, RadApiResponse* res) {
    const int64_t n = host->tokenize(host->ctx, req->body, 0, 1, nullptr, 0);
    if (n < 0) return (int)n;
    std::vector<int32_t> ids((size_t)n);
    if (n && host->tokenize(host->ctx, req->body, 0, 1, ids.data(), n) < 0) return RAD_E_STATE;
    const int64_t len = host->detokenize(host->ctx, ids.data(), n, nullptr, 0);
    if (len < 0) return (int)len;
    std::string text((size_t)len, '\0');
    if (len && host->detokenize(host->ctx, ids.data(), n, text.data(), len) < 0)
        return RAD_E_STATE;
    Json j = Json::object();
    j["ids"] = ids;
    j["text"] = text;
    return write_json(j, res);
}

struct ScoreOut {
    std::vector<std::vector<float>> rows;
};

int on_score(void* user, int64_t index, const float* logits, int64_t n) {
    auto* out = static_cast<ScoreOut*>(user);
    if (index < 0 || index >= (int64_t)out->rows.size()) return RAD_E_STATE;
    out->rows[(size_t)index].assign(logits, logits + n);
    return RAD_OK;
}

int score_route(const RadApiHost* host, const RadApiRequest* req, RadApiResponse* res) {
    int32_t candidates[] = { 65, 66 };
    int32_t words[] = { 1, 2, 3 };
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = req->body;
    p.candidates = candidates;
    p.n_candidates = 2;
    p.words = words;
    p.n_words = 3;
    RadApiScore run{};
    run.struct_size = sizeof run;
    run.prompts = &p;
    run.n_prompts = 1;
    ScoreOut out;
    out.rows.resize(1);
    const int rc = host->score(host->ctx, &run, on_score, &out);
    if (rc < 0) return rc;
    Json j = Json::object();
    j["logits"] = out.rows[0];
    return write_json(j, res);
}

struct GenOut {
    std::vector<int32_t> tokens;
};

int on_token(void* user, int32_t token) {
    static_cast<GenOut*>(user)->tokens.push_back(token);
    return RAD_OK;
}

int generate_route(const RadApiHost* host, const RadApiRequest* req, RadApiResponse* res) {
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = req->body;
    RadApiGenerate g{};
    g.struct_size = sizeof g;
    g.prompt = &p;
    g.max_tokens = 8;
    g.temperature = 0.0f;
    GenOut out;
    const int rc = host->generate(host->ctx, &g, on_token, &out);
    if (rc < 0) return rc;
    Json j = Json::object();
    j["tokens"] = out.tokens;
    return write_json(j, res);
}

const RadApiRoute kEcho = {
    sizeof(RadApiRoute), "GET", "/echo/:name", 0, 0, echo,
};
const RadApiRoute kTokenize = {
    sizeof(RadApiRoute), "POST", "/tokenize", 0, 0, tokenize_route,
};
const RadApiRoute kScore = {
    sizeof(RadApiRoute), "POST", "/score", 0, 0, score_route,
};
const RadApiRoute kGenerate = {
    sizeof(RadApiRoute), "POST", "/generate", 0, 0, generate_route,
};

struct GenScoredOut {
    std::vector<int32_t> tokens;
    std::vector<float>   logprobs;
    std::vector<float>   candidates;
    int64_t              candidate_n = -1;
    bool                 got_first = false;
};

int on_token_score(void* user, int32_t token, float logprob, const float* candidates,
                   int64_t n_candidates) {
    auto* out = static_cast<GenScoredOut*>(user);
    out->tokens.push_back(token);
    out->logprobs.push_back(logprob);
    if (!out->got_first) {
        out->got_first = true;
        out->candidate_n = n_candidates;
        if (candidates && n_candidates > 0)
            out->candidates.assign(candidates, candidates + n_candidates);
    }
    return RAD_OK;
}

int generate_scored_route(const RadApiHost* host, const RadApiRequest* req, RadApiResponse* res) {
    int32_t candidates[] = { 65, 66 };
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = req->body;
    RadApiGenerateScored g{};
    g.struct_size = sizeof g;
    g.prompt = &p;
    g.max_tokens = 8;
    g.grammar = "root ::= [a-z]+";
    g.candidates = candidates;
    g.n_candidates = 2;
    RadApiGenerateScoredResult result{};
    result.struct_size = sizeof result;
    g.result = &result;
    GenScoredOut out;
    const int rc = host->generate_scored(host->ctx, &g, on_token_score, &out);
    if (rc < 0) return rc;
    Json j = Json::object();
    j["tokens"] = out.tokens;
    j["logprobs"] = out.logprobs;
    j["candidates"] = out.candidates;
    j["candidate_n"] = out.candidate_n;
    j["finish_reason"] = result.finish_reason;
    j["completion_tokens"] = result.completion_tokens;
    return write_json(j, res);
}

const RadApiRoute kGenerateScored = {
    sizeof(RadApiRoute), "POST", "/generate_scored", 0, 0,
    generate_scored_route,
};

int media_route(const RadApiHost* host, const RadApiRequest*, RadApiResponse* res) {
    int32_t candidates[] = { 65 };
    RadApiMedia media{};
    media.struct_size = sizeof media;
    media.kind = RAD_API_MEDIA_IMAGE;
    media.data = "data:image/png;base64,AAAA";
    media.max_pixels = 123;
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = "<__media__>hello";
    p.media = &media;
    p.n_media = 1;
    p.candidates = candidates;
    p.n_candidates = 1;
    RadApiScore run{};
    run.struct_size = sizeof run;
    run.prompts = &p;
    run.n_prompts = 1;
    ScoreOut out;
    out.rows.resize(1);
    const int rc = host->score(host->ctx, &run, on_score, &out);
    if (rc < 0) return rc;
    Json j = Json::object();
    j["logits"] = out.rows[0];
    return write_json(j, res);
}

const RadApiRoute kMedia = {
    sizeof(RadApiRoute), "POST", "/media", 0, 0, media_route,
};

/* A pre-tokenized prompt with a media item. The score path must build PromptMedia::rope for it,
 * or the scheduler stages no media rows and the prompt keeps its placeholder embeddings. */
struct GridMultimodal : FakeMultimodal {
    int prepare(MediaKind kind, const std::vector<uint8_t>& bytes, const MediaOpts& opts,
                std::shared_ptr<mm::Item>* out, std::string* why) override {
        const int rc = FakeMultimodal::prepare(kind, bytes, opts, out, why);
        if (rc == RAD_OK && out && *out) {
            (*out)->grid_t = 1;
            (*out)->grid_h = 2;
            (*out)->grid_w = 2;
            (*out)->n_seg = 1;
            (*out)->seg_at = { 0 };
            (*out)->seg_rows = 1;
            (*out)->rows_h = 1;
            (*out)->rows_w = 1;
        }
        return rc;
    }
};

int pretoken_media_route(const RadApiHost* host, const RadApiRequest*, RadApiResponse* res) {
    int32_t token = 0, candidates[] = { 65 };
    int64_t offset = 0;
    RadApiMedia media{};
    media.struct_size = sizeof media;
    media.kind = RAD_API_MEDIA_IMAGE;
    media.data = "data:image/png;base64,AAAA";
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.tokens = &token;
    p.n_tokens = 1;
    p.media = &media;
    p.n_media = 1;
    p.media_offsets = &offset;
    p.n_media_offsets = 1;
    p.candidates = candidates;
    p.n_candidates = 1;
    RadApiScore run{};
    run.struct_size = sizeof run;
    run.prompts = &p;
    run.n_prompts = 1;
    ScoreOut out;
    out.rows.resize(1);
    const int rc = host->score(host->ctx, &run, on_score, &out);
    if (rc < 0) return rc;
    Json j = Json::object();
    j["logits"] = out.rows[0];
    return write_json(j, res);
}

const RadApiRoute kPreTokenMedia = {
    sizeof(RadApiRoute), "POST", "/pretoken_media", 0, 0,
    pretoken_media_route,
};
struct EmbedOut {
    std::vector<std::vector<float>> rows;
};

int on_embed(void* user, int64_t index, const float* vector, int64_t n) {
    auto* out = static_cast<EmbedOut*>(user);
    if (index < 0 || index >= (int64_t)out->rows.size()) return RAD_E_STATE;
    out->rows[(size_t)index].assign(vector, vector + n);
    return RAD_OK;
}

int embed_route(const RadApiHost* host, const RadApiRequest* req, RadApiResponse* res) {
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = req->body;
    RadApiEmbed run{};
    run.struct_size = sizeof run;
    run.prompts = &p;
    run.n_prompts = 1;
    EmbedOut out;
    out.rows.resize(1);
    const int rc = host->embed(host->ctx, &run, on_embed, &out);
    if (rc < 0) return rc;
    Json j = Json::object();
    j["vector"] = out.rows[0];
    return write_json(j, res);
}

const RadApiRoute kEmbed = {
    sizeof(RadApiRoute), "POST", "/embed", 0, 0, embed_route,
};

int bad_grammar(const RadApiHost* host, const RadApiRequest* req, RadApiResponse*) {
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = req->body;
    RadApiGenerate g{};
    g.struct_size = sizeof g;
    g.prompt = &p;
    g.max_tokens = 4;
    g.grammar = "bad";
    GenOut out;
    return host->generate(host->ctx, &g, on_token, &out);
}

const RadApiRoute kBadGrammar = {
    sizeof(RadApiRoute), "POST", "/bad_grammar", 0, 0, bad_grammar,
};

const RadApiRoute kBad = {
    sizeof(RadApiRoute), "GET", "/bad", 0, 0,
    [](const RadApiHost*, const RadApiRequest*, RadApiResponse*) -> int { return RAD_E_INVAL; },
};

int bad_score(const RadApiHost* host, const RadApiRequest* req, RadApiResponse*) {
    RadApiPrompt p{};
    p.struct_size = sizeof p;
    p.text = req->body;
    RadApiScore run{};
    run.struct_size = sizeof run;
    run.prompts = &p;
    run.n_prompts = 1;
    return host->score(host->ctx, &run, on_score, nullptr);
}

const RadApiRoute kBadScore = {
    sizeof(RadApiRoute), "POST", "/bad_score", 0, 0, bad_score,
};

int short_score(const RadApiHost* host, const RadApiRequest*, RadApiResponse*) {
    RadApiScore run{};
    run.struct_size = sizeof(uint32_t);   /* shorter than the fields the host reads */
    return host->score(host->ctx, &run, on_score, nullptr);
}

const RadApiRoute kShortScore = {
    sizeof(RadApiRoute), "POST", "/short_score", 0, 0, short_score,
};
const RadApiRoute kGuard = {
    sizeof(RadApiRoute), "GET", "/guard", RAD_API_ROUTE_GUARDED, 0, echo,
};

const RadApiRoute kAllRoutes[] = {
    kEcho, kTokenize, kScore, kGenerate, kGenerateScored, kEmbed, kMedia, kBad,
    kBadScore, kShortScore, kBadGrammar, kGuard,
};

RadApiMount test_mount(const RadApiRoute* routes, int64_t n) {
    return RadApiMount{ sizeof(RadApiMount), "test", routes, n };
}

Fixture::Tweak all_routes() {
    return Fixture::Tweak{ [](ServerOptions& o, Deps&) {
        o.plugin_words = 8;
        o.api_mounts = { test_mount(kAllRoutes, (int64_t)(sizeof(kAllRoutes) /
                                                           sizeof(kAllRoutes[0]))) };
    } };
}

}  /* namespace */

TEST(a_plugin_route_gets_the_request_and_writes_its_own_response) {
    Fixture f(all_routes());
    HttpRequest q;
    q.method = "GET";
    q.path = "/v1/plugins/test/test-model/echo/bob";
    q.query["x"] = "1";
    q.headers["X-Test"] = "yes";
    q.authenticated = true;
    q.raw_peer = "127.0.0.1:1234";
    const HttpResponse r = f.srv->router().dispatch(q);
    CHECK_EQ(r.status, 201);
    CHECK_EQ(r.content_type, std::string("application/x-test"));
    const Json j = Json::parse(r.body);
    CHECK_EQ(j["model"].get<std::string>(), std::string("test-model"));
    CHECK_EQ(j["method"].get<std::string>(), std::string("GET"));
    CHECK_EQ(j["path"].get<std::string>(), std::string("/v1/plugins/test/test-model/echo/bob"));
    CHECK_EQ(j["params"]["name"].get<std::string>(), std::string("bob"));
    CHECK_EQ(j["query"]["x"].get<std::string>(), std::string("1"));
    CHECK_EQ(j["headers"]["X-Test"].get<std::string>(), std::string("yes"));
    CHECK(j["authenticated"].get<bool>());
    CHECK_EQ(j["raw_peer"].get<std::string>(), std::string("127.0.0.1:1234"));

    /* The guarded mark travels with the route, and a built-in path is not duplicated. */
    CHECK(f.srv->router().guarded("GET", "/v1/plugins/test/test-model/guard"));
    CHECK(!f.srv->router().guarded("GET", "/v1/plugins/test/test-model/echo/bob"));
    int models = 0;
    for (const std::string& r : f.srv->router().routes())
        if (r == "GET /v1/models") ++models;
    CHECK_EQ(models, 1);

    /* Keyless, a guarded route refuses a caller that is not the local operator. */
    HttpRequest remote;
    remote.method = "GET";
    remote.path = "/v1/plugins/test/test-model/guard";
    remote.raw_peer = "203.0.113.5:4242";
    remote.headers["Host"] = "example.com";
    const HttpResponse denied = f.srv->router().dispatch(remote);
    CHECK_EQ(denied.status, 403);
}

TEST(a_plugin_route_can_use_the_host_tokenizer) {
    Fixture f(all_routes());
    const HttpResponse r = f.post("/v1/plugins/test/test-model/tokenize", "abc");
    CHECK_EQ(r.status, 200);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j["ids"].size(), (size_t)3);
    CHECK_EQ(j["ids"][0].get<int>(), 97);
    CHECK_EQ(j["ids"][2].get<int>(), 99);
    CHECK_EQ(j["text"].get<std::string>(), std::string("abc"));
}

TEST(a_plugin_route_can_score_prompts) {
    Fixture f(all_routes());
    const HttpResponse r = f.post("/v1/plugins/test/test-model/score", "hello");
    CHECK_EQ(r.status, 200);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j["logits"].size(), (size_t)2);
    CHECK_NEAR(j["logits"][0].get<double>(), 14.5, 1e-6);
    CHECK_NEAR(j["logits"][1].get<double>(), 15.5, 1e-6);
    REQUIRE(!f.sched.seen.empty());
    CHECK(f.sched.seen.back().plugin_words == std::vector<int32_t>({ 1, 2, 3 }));
}

TEST(a_plugin_route_error_keeps_its_status) {
    Fixture f(all_routes());
    const HttpResponse r = f.get("/v1/plugins/test/test-model/bad");
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("invalid argument") != std::string::npos);

    const HttpResponse s = f.post("/v1/plugins/test/test-model/bad_score", "hello");
    CHECK_EQ(s.status, 400);
    CHECK(s.body.find("no candidate ids") != std::string::npos);

    const HttpResponse g = f.post("/v1/plugins/test/test-model/bad_grammar", "hello");
    CHECK_EQ(g.status, 400);
    CHECK(g.body.find("left recursion") != std::string::npos);

    const HttpResponse sh = f.post("/v1/plugins/test/test-model/short_score", "hello");
    CHECK_EQ(sh.status, 400);
    CHECK(sh.body.find("shorter than this ABI reads") != std::string::npos);
}

TEST(a_plugin_route_can_embed_a_prompt) {
    FakeEmbedder emb;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        d.embed = &emb;
        o.api_mounts = { test_mount(&kEmbed, 1) };
    } });
    f.sched.embedding = { 0.5f, 1.5f, -0.5f };
    const HttpResponse r = f.post("/v1/plugins/test/test-model/embed", "hello");
    CHECK_EQ(r.status, 200);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j["vector"].size(), (size_t)3);
    CHECK_NEAR(j["vector"][0].get<double>(), 0.5, 1e-6);
    CHECK_NEAR(j["vector"][2].get<double>(), -0.5, 1e-6);
}

TEST(a_plugin_score_prompt_carries_media) {
    FakeMultimodal mm;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        d.mm = &mm;
        o.api_mounts = { test_mount(&kMedia, 1) };
    } });
    const HttpResponse r = f.post("/v1/plugins/test/test-model/media", "");
    CHECK_EQ(r.status, 200);
    REQUIRE_EQ(mm.got.size(), (size_t)1);
    CHECK(mm.got[0].first == MediaKind::Image);
    CHECK_EQ(mm.got[0].second.size(), (size_t)3);   /* base64 AAAA */
    REQUIRE_EQ(mm.got_opts.size(), (size_t)1);
    CHECK_EQ(mm.got_opts[0].max_pixels, (int64_t)123);
}

TEST(a_plugin_pretokenized_prompt_builds_media_runs) {
    GridMultimodal mm;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        d.mm = &mm;
        o.api_mounts = { test_mount(&kPreTokenMedia, 1) };
    } });
    const HttpResponse r = f.post("/v1/plugins/test/test-model/pretoken_media", "");
    CHECK_EQ(r.status, 200);
    REQUIRE_EQ(f.sched.seen.size(), (size_t)1);
    REQUIRE(f.sched.seen[0].media);
    REQUIRE_EQ(f.sched.seen[0].media->rope.runs.size(), (size_t)1);
    CHECK_EQ(f.sched.seen[0].media->rope.runs[0].tok, 0);
    CHECK_EQ(f.sched.seen[0].media->rope.runs[0].n, 1);
}

TEST(a_plugin_route_can_generate_tokens) {
    Fixture f(all_routes());
    const HttpResponse r = f.post("/v1/plugins/test/test-model/generate", "hello");
    CHECK_EQ(r.status, 200);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j["tokens"].size(), (size_t)5);
    CHECK_EQ(j["tokens"][0].get<int>(), 'h');
    CHECK_EQ(j["tokens"][4].get<int>(), 'o');
}

TEST(a_plugin_route_can_generate_with_masked_logprobs) {
    Fixture f(all_routes());
    const HttpResponse r = f.post("/v1/plugins/test/test-model/generate_scored", "hello");
    CHECK_EQ(r.status, 200);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j["tokens"].size(), (size_t)5);
    REQUIRE_EQ(j["logprobs"].size(), (size_t)5);
    /* The fake scores the n-th token at -(n+1)/2 and the first token's two candidates at
     * -1/8 and -1/4; the service must pass both streams through unchanged. */
    for (int n = 0; n < 5; ++n)
        CHECK_NEAR(j["logprobs"][n].get<double>(), -0.5 * (n + 1), 1e-6);
    REQUIRE_EQ(j["candidates"].size(), (size_t)2);
    CHECK_NEAR(j["candidates"][0].get<double>(), -0.125, 1e-6);
    CHECK_NEAR(j["candidates"][1].get<double>(), -0.25, 1e-6);
    CHECK_EQ(j["candidate_n"].get<int>(), 2);
    CHECK_EQ(j["finish_reason"].get<int>(), RAD_API_FINISH_STOP);
    CHECK_EQ(j["completion_tokens"].get<int>(), 5);
    CHECK(f.sched.last_sp.masked_logprobs);
    CHECK(f.sched.last_sp.greedy());
    CHECK(f.sched.last_sp.masked_candidates == std::vector<int32_t>({ 65, 66 }));
    CHECK_EQ(f.sched.last_sp.grammar, std::string("root ::= [a-z]+"));
}

TEST(the_front_routes_a_plugin_path_by_its_model_segment) {
    Fixture f(all_routes());
    Front front(TransportOptions{}, 0);
    HttpRequest guarded;
    guarded.method = "GET";
    guarded.path = "/v1/plugins/guarded/test/test-model/score";
    CHECK(front.guarded_route(guarded));
    guarded.path = "/v1/plugins/test/test-model/score";
    CHECK(!front.guarded_route(guarded));
    front.add("test-model", {"alias"}, 0, false);
    front.attach("test-model", {"alias"}, f.srv.get());

    /* An alias in the path is rewritten to the model's canonical segment. */
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/plugins/test/alias/score";
    q.body = "hello";
    const HttpResponse r = front.forward(q);
    CHECK_EQ(r.status, 200);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j["logits"].size(), (size_t)2);

    /* A guarded route reaches the backend through the front's /guarded/ wake-guard prefix. */
    HttpRequest fg;
    fg.method = "GET";
    fg.path = "/v1/plugins/guarded/test/alias/guard";
    fg.raw_peer = "127.0.0.1:4242";
    fg.headers["Host"] = "127.0.0.1";
    const HttpResponse fgr = front.forward(fg);
    CHECK_EQ(fgr.status, 201);

    /* A plugin path with no segment after the namespace is refused before a wake. */
    HttpRequest missing;
    missing.method = "POST";
    missing.path = "/v1/plugins/test";
    missing.body = "hello";
    const HttpResponse refused = front.forward(missing);
    CHECK_EQ(refused.status, 400);
    CHECK(refused.body.find("name their model in the path") != std::string::npos);
}

TEST(score_rejects_null_tokens_with_positive_count_without_crashing) {
    static const auto bad_tokens = [](const RadApiHost* host, const RadApiRequest*,
                                      RadApiResponse*) -> int {
        const int32_t cands[] = { 65 };
        RadApiPrompt p{};
        p.struct_size = sizeof p;
        p.tokens = nullptr;
        p.n_tokens = 3;
        p.candidates = cands;
        p.n_candidates = 1;
        RadApiScore run{};
        run.struct_size = sizeof run;
        run.prompts = &p;
        run.n_prompts = 1;
        return host->score(
            host->ctx, &run,
            [](void*, int64_t, const float*, int64_t) -> int { return RAD_OK; }, nullptr);
    };
    static const RadApiRoute route = {
        sizeof(RadApiRoute), "POST", "/nulltok", 0, 0, bad_tokens,
    };
    Fixture f(Fixture::Tweak{ [](ServerOptions& o, Deps&) {
        o.api_mounts = { test_mount(&route, 1) };
    } });
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/plugins/test/test-model/nulltok";
    const HttpResponse r = f.srv->router().dispatch(q);
    CHECK_EQ(r.status, 400);
}

TEST(a_plugin_route_can_read_pdf_pages_through_doc_reader) {
    struct FakeDocReader : DocReader {
        int fake_pages = 2;
        int64_t last_pixels = -1;
        int64_t last_max_pages = -1;
        FakeDocReader() : DocReader([] { DocOptions o; o.enabled = true; o.max_pages = 10; return o; }()) {}
        int run(const std::vector<uint8_t>&, int64_t page_pixels, int64_t max_pages,
                DocPages* out, DocError* e, int64_t* n_pages, std::string* why) override {
            last_pixels = page_pixels;
            last_max_pages = max_pages;
            if (fake_pages > max_pages) {
                if (e) *e = DocError::TooManyPages;
                if (n_pages) *n_pages = fake_pages;
                if (why) *why = "too many pages";
                return RAD_E_INVAL;
            }
            out->clear();
            for (int i = 0; i < fake_pages; ++i) {
                DocPage pg;
                pg.w = 100 + i;
                pg.h = 200;
                pg.png = { 0x89, 'P', 'N', 'G', (uint8_t)i };
                pg.text = "page " + std::to_string(i + 1);
                out->push_back(std::move(pg));
            }
            return RAD_OK;
        }
    };
    static const auto pdf_route = [](const RadApiHost* host, const RadApiRequest* req,
                                     RadApiResponse* res) -> int {
        Json pages = Json::array();
        const int rc = host->read_pdf(
            host->ctx, reinterpret_cast<const uint8_t*>(req->body), req->body_len, 1600000, 4,
            [](void* u, int64_t idx, const uint8_t* png, int64_t len, int32_t w, int32_t h,
               const char* text) -> int {
                Json p = Json::object();
                p["index"] = idx;
                p["len"] = len;
                p["w"] = w;
                p["h"] = h;
                p["text"] = text ? text : "";
                p["ok"] = (png && len >= 4 && png[0] == 0x89);
                static_cast<Json*>(u)->push_back(std::move(p));
                return RAD_OK;
            },
            &pages);
        if (rc < 0) return rc;
        const std::string body = pages.dump();
        return res->write(res->writer, body.data(), (int64_t)body.size()) < 0 ? RAD_E_STATE : RAD_OK;
    };
    static const RadApiRoute route = {
        sizeof(RadApiRoute), "POST", "/pdf", 0, 0, pdf_route,
    };

    /* Disabled when no DocReader is attached -> 501. */
    {
        Fixture f(Fixture::Tweak{ [](ServerOptions& o, Deps&) {
            o.api_mounts = { test_mount(&route, 1) };
        } });
        HttpRequest q;
        q.method = "POST";
        q.path = "/v1/plugins/test/test-model/pdf";
        q.body = "%PDF-1.4\n";
        const HttpResponse r = f.srv->router().dispatch(q);
        CHECK_EQ(r.status, 501);
    }

    /* Enabled -> delivers PNG bytes, dimensions, and text per page. */
    FakeDocReader reader;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.api_mounts = { test_mount(&route, 1) };
        d.docs = &reader;
    } });
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/plugins/test/test-model/pdf";
    q.body = "%PDF-1.4\npage-data";
    const HttpResponse r = f.srv->router().dispatch(q);
    REQUIRE_EQ(r.status, 200);
    CHECK_EQ(reader.last_pixels, (int64_t)1600000);
    CHECK_EQ(reader.last_max_pages, (int64_t)4);
    const Json j = Json::parse(r.body);
    REQUIRE_EQ(j.size(), (size_t)2);
    CHECK_EQ(j[0]["w"].get<int>(), 100);
    CHECK_EQ(j[1]["w"].get<int>(), 101);
    CHECK_EQ(j[0]["text"].get<std::string>(), std::string("page 1"));
    CHECK(j[0]["ok"].get<bool>());

    /* TooManyPages -> 400. */
    reader.fake_pages = 5;
    q.body = "%PDF-1.4\nfive-pages";
    const HttpResponse too_many = f.srv->router().dispatch(q);
    CHECK_EQ(too_many.status, 400);
}

RAD_TEST_MAIN()
