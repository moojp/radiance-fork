#include "server.h"
#include "loras.h"
#include "server_priv.h"

#include <cstdio>
#include "adapters/clef.h"
#include "front.h"
#include "adapters/hsdecide.h"
#include "adapters/laya.h"
#include "lora/library.h"
#include "adapters/mica.h"
#include "rad_laya.h"
#include "json_partial.h"
#include "adapters/systemone.h"
#include "rad_internal.h"
#include "text/tokenizer.h"

#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <thread>

namespace rad {
namespace server {

/* ------------------------------------------------------------------ construction */

Server::Server(const Deps& d, const ServerOptions& o)
    : deps_(d), opt_(o),
      metrics_(o.model_id, o.max_ctx > 0 ? o.max_ctx : 32768) {
    if (!opt_.kv_cache_dtype.empty())
        metrics_.set_cache_config(opt_.kv_cache_dtype, opt_.kv_block_size, opt_.prefix_cache,
                                  opt_.prefix_cache_mib);
    lim_.model_id = opt_.model_id;
    lim_.version = opt_.version;
    lim_.max_ctx = opt_.max_ctx;
    lim_.default_max_tokens = opt_.default_max_tokens;
    lim_.max_tokens_cap = opt_.max_tokens_cap;
    lim_.max_n = opt_.max_n;
    lim_.max_stops = opt_.max_stops;
    lim_.max_stop_bytes = opt_.max_stop_bytes;
    lim_.control_vector_names = (bool)deps_.control_vector.acquire;
    lim_.allow_image = opt_.allow_image;
    lim_.allow_video = opt_.allow_video;
    lim_.allow_audio = opt_.allow_audio;
    lim_.supports_logprobs = opt_.supports_logprobs;
    lim_.default_reasoning_effort = opt_.default_reasoning_effort;
    lim_.default_thinking_budget = opt_.default_thinking_budget;
    lim_.reasoning_effort_budgets = opt_.reasoning_effort_budgets;
    lim_.default_sampling = opt_.default_sampling;
    lim_.default_dry_breakers_set = opt_.default_dry_breakers_set;
    lim_.default_template_kwargs = opt_.default_template_kwargs;
    lim_.reasoning_effort_map = opt_.reasoning_effort_map;
    lim_.reasoning_format = opt_.reasoning_format;

    odeps_.tok = deps_.tok;
    odeps_.chat = deps_.chat;
    odeps_.grammar = deps_.grammar;
    odeps_.mm = deps_.mm;
    odeps_.embed = deps_.embed;
    if (opt_.docs.enabled) {
        docs_ = std::make_unique<DocReader>(opt_.docs);
        odeps_.docs = docs_.get();
        if (docs_->available())
            RAD_INFO("documents: PDF and text files read through %s, %s, at most %lld pages a "
                     "request", docs_->reader_path().c_str(),
                     opt_.docs.layers == DocOptions::Layers::Text ? "as text"
                     : lim_.allow_image ? (opt_.docs.layers == DocOptions::Layers::Image
                                               ? "each page as a picture"
                                               : "each page as a picture and its text")
                                        : "as text (this model takes no images)",
                     (long long)opt_.docs.max_pages);
        else
            RAD_WARN("documents: no rad-pdf beside this executable, so text files are read and "
                     "every PDF is refused; build with RAD_PDFIUM_DIR");
    }

    queue_depth_ = opt_.queue_depth > 0 ? opt_.queue_depth : opt_.max_seqs * 8;
    lim_.max_batch = queue_depth_;
    started_at_ = unix_now();
    register_routes();
}

bool Server::local_operator(const HttpRequest& req) const {
    /* The three-leg rule itself lives beside the request it reads (server::local_operator,
     * http.cpp) so the fleet's front applies the very same one. */
    return server::local_operator(req, opt_.host, opt_.local_hosts, opt_.keyless_remote_access);
}

Server::~Server() { stop(); }

/* A sink may be freed only after the scheduler reports its request terminal, since
 * `Request::sink` is a raw pointer the scheduler holds for the request's life. At shutdown this
 * waits a bounded time, then deliberately leaks the remainder (a few KiB at exit) rather than
 * free memory a running step may write into, which would corrupt an unrelated allocation
 * (spec §17). */
void Server::drain_graveyard(int timeout_ms) {
    const int slice = 5;
    for (int waited = 0; waited <= timeout_ms; waited += slice) {
        sweep_abandoned();
        {
            std::lock_guard<std::mutex> lk(grave_m_);
            if (grave_.empty()) return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(slice));
    }
    std::lock_guard<std::mutex> lk(grave_m_);
    if (grave_.empty()) return;
    RAD_ERR("server: %zu cancelled requests are still held by the scheduler after %d ms. "
            "Stop the scheduler before destroying the server. Leaking their sinks rather than "
            "freeing memory a running step may still write to.",
            grave_.size(), timeout_ms);
    /* Hand the remainder to storage that outlives the process's teardown of this object. */
    static std::vector<std::vector<std::shared_ptr<Sink>>>* leaked =
        new std::vector<std::vector<std::shared_ptr<Sink>>>();
    leaked->push_back(std::move(grave_));
    grave_.clear();
}

/* Every route, in one table that /server_info also reports.
 *
 * Methods follow vLLM's: /tokenize and /detokenize are POST (their input is a body),
 * /reset_prefix_cache is POST (it changes state), and /ping takes GET and POST because load
 * balancers differ. */
void Server::register_routes() {
    router_.post("/v1/chat/completions", [this](const HttpRequest& q) { return handle_chat(q); });
    router_.post("/v1/completions",      [this](const HttpRequest& q) { return handle_completion(q); });
    router_.post("/v1/embeddings",       [this](const HttpRequest& q) { return handle_embeddings(q); });
    router_.post("/rerank", [this](const HttpRequest& q) { return handle_rerank(q); });
    router_.post("/v1/rerank", [this](const HttpRequest& q) { return handle_rerank(q); });
    router_.post("/classify",    [this](const HttpRequest& q) { return handle_classify(q); });
    router_.post("/v1/classify", [this](const HttpRequest& q) { return handle_classify(q); });
    router_.post("/v1/images/generations", [this](const HttpRequest& q) { return run_job(q, &Server::handle_image_generate); });
    router_.post("/v1/images/edits",     [this](const HttpRequest& q) { return run_job(q, &Server::handle_image_edit); });
    router_.post("/v1/systemone",        [this](const HttpRequest& q) { return handle_systemone(q); });
    /* LiteLLM's name for the same endpoint. */
    router_.post("/v1/decisions",        [this](const HttpRequest& q) { return handle_systemone(q); });
    /* Speech to text, for a model whose plugin says how it transcribes (RadAudioFormat). */
    router_.post("/v1/audio/speech", [this](const HttpRequest& q) { return run_job(q, &Server::handle_speech); });
    router_.get ("/v1/audio/voices", [this](const HttpRequest& q) { return handle_voices(q); });
    router_.post("/v1/videos",       [this](const HttpRequest& q) { return handle_video_create(q); });
    router_.get ("/v1/videos",       [this](const HttpRequest& q) { return handle_video_list(q); });
    router_.get ("/v1/videos/:id",   [this](const HttpRequest& q) { return handle_video_get(q); });
    router_.add ("DELETE", "/v1/videos/:id",
                 [this](const HttpRequest& q) { return handle_video_delete(q); });
    router_.get ("/v1/videos/:id/content",
                 [this](const HttpRequest& q) { return handle_video_content(q); });
    /* Hunyuan3D-2's API server: a shape from a picture. */
    router_.post("/generate",        [this](const HttpRequest& q) { return run_job(q, &Server::handle_shape_generate); });
    router_.post("/send",            [this](const HttpRequest& q) { return handle_shape_send(q); });
    router_.get ("/status/:uid",     [this](const HttpRequest& q) { return handle_shape_status(q); });
    router_.post("/v1/audio/transcriptions",
                 [this](const HttpRequest& q) { return handle_transcription(q); });
    /* The same, live over a WebSocket (OpenAI's realtime transcription session). A plain GET
     * there is told what the path wants. */
    router_.socket("/v1/realtime", [this](const HttpRequest& q, WsConn& c) { handle_realtime(q, c); });
    router_.get ("/v1/realtime", [this](const HttpRequest& q) {
        ApiError e;
        e.status = 426;
        e.type = "invalid_request_error";
        e.message = "/v1/realtime is a WebSocket: connect with an Upgrade: websocket request";
        HttpResponse r = error_response(e, q.peer);
        r.set_header("Upgrade", "websocket");
        return r;
    });
    /* Speech made while its text is still being written (vLLM-Omni's realtime speech session). */
    router_.socket("/v1/audio/speech/stream",
                   [this](const HttpRequest& q, WsConn& c) { handle_speech_stream(q, c); });
    router_.get ("/v1/audio/speech/stream", [this](const HttpRequest& q) {
        ApiError e;
        e.status = 426;
        e.type = "invalid_request_error";
        e.message = "/v1/audio/speech/stream is a WebSocket: connect with an Upgrade: websocket "
                    "request";
        HttpResponse r = error_response(e, q.peer);
        r.set_header("Upgrade", "websocket");
        return r;
    });
    router_.get ("/v1/models",           [this](const HttpRequest& q) { return handle_models(q); });
    router_.post_guarded("/v1/loras/validate", [this](const HttpRequest& q) { return handle_validate_loras(q); });
    router_.get ("/v1/loras",            [this](const HttpRequest& q) { return handle_loras(q); });
    router_.get ("/v1/models/*id",       [this](const HttpRequest& q) { return handle_models(q); });
    router_.post_guarded("/v1/load_lora_adapter",   [this](const HttpRequest& q) { return handle_lora_admin(q, true); });
    router_.post_guarded("/v1/unload_lora_adapter", [this](const HttpRequest& q) { return handle_lora_admin(q, false); });
    /* The same routes without /v1, as llama-server answers them, for clients whose base URL is
     * the bare host. */
    router_.post("/chat/completions",    [this](const HttpRequest& q) { return handle_chat(q); });
    /* llama-server's native completion under both its names; /completions without /v1 is the
     * native endpoint there, not OpenAI's. */
    router_.post("/completion",          [this](const HttpRequest& q) { return handle_native_completion(q); });
    router_.post("/completions",         [this](const HttpRequest& q) { return handle_native_completion(q); });
    router_.post("/infill",              [this](const HttpRequest& q) { return handle_infill(q); });
    router_.post("/embeddings",          [this](const HttpRequest& q) { return handle_embeddings(q); });
    router_.post("/images/generations",  [this](const HttpRequest& q) { return run_job(q, &Server::handle_image_generate); });
    router_.post("/images/edits",        [this](const HttpRequest& q) { return run_job(q, &Server::handle_image_edit); });
    router_.post("/audio/transcriptions", [this](const HttpRequest& q) { return handle_transcription(q); });
    router_.post("/audio/speech",        [this](const HttpRequest& q) { return run_job(q, &Server::handle_speech); });
    router_.get ("/audio/voices",        [this](const HttpRequest& q) { return handle_voices(q); });
    router_.get ("/models",              [this](const HttpRequest& q) { return handle_models(q); });
    /* llama-server's: the prompt a chat request renders to, and how many tokens it is. */
    router_.post("/apply-template",      [this](const HttpRequest& q) { return handle_apply_template(q); });
    auto chat_tokens = [this](const HttpRequest& q) {
        return count_tokens(q, nullptr, ApiShape::OpenAI, "response.input_tokens");
    };
    router_.post("/v1/chat/completions/input_tokens", chat_tokens);
    router_.post("/chat/completions/input_tokens", chat_tokens);
    /* Anthropic's Messages API, translated onto the chat path (anthropic_to_chat). */
    router_.post("/v1/messages",         [this](const HttpRequest& q) { return handle_messages(q); });
    router_.post("/v1/messages/count_tokens", [this](const HttpRequest& q) {
        return count_tokens(q,
                            [](const std::string& b, const OaiLimits& l, std::string* c,
                               std::string* lb, ApiError* e) {
                                return anthropic_to_chat(b, l, c, lb, e);
                            },
                            ApiShape::Anthropic, nullptr);
    });
    /* OpenAI's Responses API, translated the same way (responses_to_chat). */
    router_.post("/v1/responses",        [this](const HttpRequest& q) { return handle_responses(q); });
    router_.post("/responses",           [this](const HttpRequest& q) { return handle_responses(q); });
    auto responses_tokens = [this](const HttpRequest& q) {
        return count_tokens(q,
                            [](const std::string& b, const OaiLimits& l, std::string* c,
                               std::string* ec, ApiError* e) {
                                return responses_to_chat(b, l, c, ec, e);
                            },
                            ApiShape::OpenAI, "response.input_tokens");
    };
    router_.post("/v1/responses/input_tokens", responses_tokens);
    router_.post("/responses/input_tokens", responses_tokens);

    router_.get ("/metrics",             [this](const HttpRequest& q) { return handle_metrics(q); });
    router_.get ("/health",              [this](const HttpRequest& q) { return handle_health(q); });
    router_.get ("/v1/health",           [this](const HttpRequest& q) { return handle_health(q); });
    router_.get ("/ping",                [this](const HttpRequest& q) { return handle_ping(q); });
    router_.post("/ping",                [this](const HttpRequest& q) { return handle_ping(q); });
    router_.get ("/load",                [this](const HttpRequest& q) { return handle_load(q); });
    router_.get ("/version",             [this](const HttpRequest& q) { return handle_version(q); });
    router_.get ("/server_info",         [this](const HttpRequest& q) { return handle_server_info(q); });
    router_.get ("/props",               [this](const HttpRequest& q) { return handle_props(q); });
    router_.get_guarded ("/diagnostics",         [this](const HttpRequest& q) { return handle_diagnostics(q); });

    router_.post("/tokenize",            [this](const HttpRequest& q) { return handle_tokenize(q); });
    router_.post("/detokenize",          [this](const HttpRequest& q) { return handle_detokenize(q); });
    router_.get ("/get_tokenizer_info",  [this](const HttpRequest& q) { return handle_tokenizer_info(q); });

    router_.post_guarded("/reset_prefix_cache",      [this](const HttpRequest& q) { return handle_reset_prefix_cache(q); });
    router_.post_guarded("/admin/max-in-flight",     [this](const HttpRequest& q) { return handle_max_in_flight(q); });
    router_.post_guarded("/admin/prefix-cache/save", [this](const HttpRequest& q) { return handle_prefix_cache_save(q); });

    /* The dashboard, also at `/`, since that is what a person with the host and port types. */
    router_.get ("/",                    [this](const HttpRequest& q) { return handle_dashboard(q); });
    router_.get ("/dashboard",           [this](const HttpRequest& q) { return handle_dashboard(q); });
    router_.get ("/stats",               [this](const HttpRequest& q) { return handle_stats(q); });
    router_.get ("/graph",               [this](const HttpRequest& q) { return handle_graph(q); });
    router_.get ("/sessions",            [this](const HttpRequest& q) { return handle_sessions(q); });
    /* The control vector's switch, for the dashboard's Model view and for automation: a
     * deployment with no vector found answers 404 here. Both verbs answer the local operator
     * only keyless (handle_control_vector enforces it); registered guarded so the front reads
     * that fact here too and will not wake a parked model for a stranger's GET. */
    router_.get_guarded ("/admin/control-vector",
                 [this](const HttpRequest& q) { return handle_control_vector(q); });
    router_.post_guarded("/admin/control-vector",
                 [this](const HttpRequest& q) { return handle_control_vector(q); });
    /* The slots of --control-vector-slots; 404 without them. */
    router_.get_guarded ("/admin/control-vectors",
                 [this](const HttpRequest& q) { return handle_control_vectors(q); });
    router_.post_guarded("/admin/control-vectors",
                 [this](const HttpRequest& q) { return handle_control_vectors(q); });
    router_.post_guarded("/admin/control-vectors/:name",
                 [this](const HttpRequest& q) { return handle_control_vectors(q); });
    router_.add ("DELETE", "/admin/control-vectors/:name",
                 [this](const HttpRequest& q) { return handle_control_vectors(q); }, true);
    /* Forget one stored conversation: by its client label in the path (or `?label=`, for a
     * label the path cannot carry), or by engine id with `?id=`. Guarded like the other admin
     * writes -- and both shapes, so the front does not wake a model to be refused. */
    router_.add ("DELETE", "/sessions/:label",
                 [this](const HttpRequest& q) { return handle_session_release(q); }, true);
    router_.add ("DELETE", "/sessions",
                 [this](const HttpRequest& q) { return handle_session_release(q); }, true);
}

/* Workers beyond the admission ceiling. A generation holds its connection's worker for its whole
 * run, so a pool capped at the ceiling would run out before admission refuses anyone: no 429, and
 * every later connection (/health included) queued behind minutes-long generations. The reserve
 * keeps probes, the dashboard, 429 answers and idle keep-alive connections serviceable. The same
 * number bounds the connections that may wait once the reserve is busy too. */
static const int64_t kSpareWorkers = 64;
/* What a request hears when its model stops or goes off its cards while it runs. The rest of the
 * process serves on, and the model comes back for the next request. */
static const char* const kLeaving = "this model is stopping or leaving its cards; send the request again";

void Server::note_ready(uint64_t begin_ns) {
    if (begin_ns == 0) return;
    const uint64_t now = rad_mono_ns();
    /* A stamp that is not in the past leaves the figure unset rather than writing a zero. */
    if (now <= begin_ns) return;
    startup_s_ = (int64_t)((now - begin_ns) / 1000000000ull);
}

int Server::run() {
    TransportOptions t;
    t.host = opt_.host;
    t.port = opt_.port;
    t.n_threads = opt_.n_threads;
    t.max_threads = queue_depth_ + kSpareWorkers;
    t.max_queued = kSpareWorkers;
    t.api_key = opt_.api_key;
    t.cors = opt_.cors;
    t.keyless_remote_access = opt_.keyless_remote_access;
    t.read_timeout_s = opt_.read_timeout_s;
    t.write_timeout_s = opt_.write_timeout_s;
    t.keep_alive_timeout_s = opt_.keep_alive_timeout_s;
    t.max_body_bytes = opt_.max_body_bytes;
    t.max_inflight_body_bytes = opt_.max_inflight_body_bytes;
    t.trusted_proxies = opt_.trusted_proxies;
    return transport_.serve(router_, t);
}

void Server::check_template_defaults(std::string* kwargs_why, std::string* effort_why) const {
    kwargs_why->clear();
    effort_why->clear();
    if (!deps_.chat) return;
    const std::string body = R"({"messages":[{"role":"user","content":"Hello"}],"max_tokens":1})";
    auto render = [&](const OaiLimits& l, std::string* why) {
        OaiRequest r;
        ApiError e;
        if (parse_chat_request(body, odeps_, l, &r, &e) >= 0) return true;
        if (why) *why = e.message;
        return false;
    };
    OaiLimits l = lim_;
    l.default_template_kwargs.clear();
    l.default_reasoning_effort.clear();
    l.probe = true;
    if (!render(l, nullptr)) return;
    l.default_template_kwargs = lim_.default_template_kwargs;
    if (!l.default_template_kwargs.empty() && !render(l, kwargs_why)) return;
    l.default_reasoning_effort = lim_.default_reasoning_effort;
    if (!l.default_reasoning_effort.empty()) render(l, effort_why);
}

std::vector<std::string> Server::probe_reasoning_efforts() {
    lim_.reasoning_efforts.clear();
    lim_.template_off_efforts.clear();
    if (!deps_.chat) return {};
    /* Before the levels, and whatever they turn out to be: a template that takes any word can
     * still be one that reads "none" as a level and never reads enable_thinking. The renders
     * below send neither word, so they do not depend on this. */
    lim_.template_off_efforts = probe_off_efforts(*deps_.chat);
    OaiLimits l = lim_;
    l.default_template_kwargs.clear();
    l.default_reasoning_effort.clear();
    l.reasoning_effort_map.clear();
    l.probe = true;
    template_default_effort_.clear();
    auto render = [&](const std::string& effort, std::string* text) {
        std::string body = R"({"messages":[{"role":"user","content":"Hello"}],"max_tokens":1)";
        if (!effort.empty()) body += R"(,"reasoning_effort":)" + json(effort).dump();
        body += "}";
        OaiRequest r;
        ApiError e;
        if (parse_chat_request(body, odeps_, l, &r, &e) < 0) return false;
        if (text) *text = r.prompts.empty() ? std::string() : r.prompts[0].text;
        return true;
    };
    /* A render that fails without an effort says nothing about efforts; one that takes a
     * nonsense word takes every word. */
    std::string plain;
    if (!render("", &plain) || render("radiance-probe-not-a-level", nullptr)) return {};
    std::vector<std::string> set, same;
    for (const char* w : { "low", "medium", "high", "xhigh", "max" }) {
        std::string text;
        if (!render(w, &text)) continue;
        set.push_back(w);
        if (text == plain) same.push_back(w);
    }
    /* The level a request naming none gets: the one level whose render is the same. A template may
     * spend it in a system prompt the client never sees (Qwen3.8's is xhigh). Several, or none,
     * say nothing. */
    if (same.size() == 1) template_default_effort_ = same[0];
    lim_.reasoning_efforts = set;
    return set;
}

std::string Server::check_reasoning_effort_map() const {
    if (!deps_.chat) return std::string();
    OaiLimits l = lim_;
    l.default_template_kwargs.clear();
    l.default_reasoning_effort.clear();
    l.reasoning_effort_map.clear();
    l.reasoning_effort_budgets.clear();
    l.probe = true;
    for (const auto& [from, to] : lim_.reasoning_effort_map) {
        const std::string body = R"({"messages":[{"role":"user","content":"Hello"}],"max_tokens":1,)"
                                 R"("reasoning_effort":)" + json(to).dump() + "}";
        OaiRequest r;
        ApiError e;
        if (parse_chat_request(body, odeps_, l, &r, &e) < 0)
            return from + "=" + to + ": the chat template refuses '" + to + "': " + e.message;
    }
    return std::string();
}

std::string Server::check_thinking_budget() const {
    if (!deps_.chat) return std::string();
    auto check = [&](const std::string& body, const OaiLimits& l) {
        OaiRequest r;
        ApiError e;
        return parse_chat_request(body, odeps_, l, &r, &e) < 0 ? e.message : std::string();
    };
    if (lim_.default_thinking_budget >= 0) {
        const std::string body =
            R"({"messages":[{"role":"user","content":"Hello"}],"max_tokens":1,)"
            R"("thinking_token_budget":)" + std::to_string(lim_.default_thinking_budget) + "}";
        if (std::string why = check(body, lim_); !why.empty()) return why;
    }
    OaiLimits l = lim_;
    l.default_reasoning_effort.clear();
    l.reasoning_effort_map.clear();
    l.reasoning_effort_budgets.clear();
    for (const auto& [effort, range] : lim_.reasoning_effort_budgets) {
        /* Enough for a possible frame, opener, closer and answer around the body. */
        const int64_t output = (int64_t)range.min_tokens + 4;
        const std::string body =
            R"({"messages":[{"role":"user","content":"Hello"}],"max_tokens":)" +
            std::to_string(output) + R"(,"reasoning_effort":)" + json(effort).dump() +
            R"(,"reasoning":{"min_tokens":)" + std::to_string(range.min_tokens) +
            R"(,"max_tokens":)" + std::to_string(range.max_tokens) + "}}";
        if (std::string why = check(body, l); !why.empty())
            return "effort '" + effort + "': " + why;
    }
    return std::string();
}

void Server::stop() {
    transport_.stop();
    retire();
}

void Server::retire() {
    stopping_.store(true);
    stop_videos();
    stop_shapes();
    drain_graveyard(2000);
}

/* ------------------------------------------------------------------ admission */

std::optional<HttpResponse> Server::admit(int64_t n, const std::string& peer, ApiShape shape,
                                          const char* field) {
    sweep_abandoned();
    if (n <= 0)
        return error_response(err_bad(field, "request must ask for at least one generation"),
                              peer, shape);
    if (n > queue_depth_)
        return error_response(err_bad(field, "this request needs " + std::to_string(n) +
                                                 " admission places, and this server admits at "
                                                 "most " + std::to_string(queue_depth_) +
                                                 " requests at once (--max-queued-requests); "
                                                 "split it"),
                              peer, shape);
    int64_t cur = in_flight_.fetch_add(n, std::memory_order_acq_rel) + n;
    if (cur > queue_depth_) {
        in_flight_.fetch_sub(n, std::memory_order_acq_rel);
        metrics_.observe_rejected();
        return error_response(err_overloaded("the admission queue is full; retry after " +
                                             std::to_string(opt_.retry_after_s) + "s"),
                              peer, shape);
    }
    metrics_.set_queue_depth(cur);
    return std::nullopt;
}

void Server::release(int64_t n) {
    int64_t cur = in_flight_.fetch_sub(n, std::memory_order_acq_rel) - n;
    metrics_.set_queue_depth(cur);
}

void Server::sweep_abandoned() {
    std::lock_guard<std::mutex> lk(grave_m_);
    size_t before = grave_.size();
    grave_.erase(std::remove_if(grave_.begin(), grave_.end(),
                                [this](const std::shared_ptr<Sink>& s) {
                                    if (!s->done()) return false;
                                    deps_.sched->reap(s->id);
                                    return true;
                                }),
                 grave_.end());
    if (grave_.size() > 256 && grave_.size() >= before)
        RAD_WARN("server: %zu cancelled requests the scheduler has not reported terminal; "
                 "IScheduler::cancel must finish them, not just unschedule them",
                 grave_.size());
}

/* ------------------------------------------------------------------ errors */

/* " from <addr:port>" for the request log, or "" in-process. */
static std::string from_peer(const std::string& peer) {
    return peer.empty() ? std::string() : " from " + peer;
}

HttpResponse Server::error_response(const ApiError& e, const std::string& peer, ApiShape shape) {
    metrics_.observe_http(e.status);
    /* Log every refusal with status, type, message and peer: 4xx at info (the client's doing),
     * 5xx as a warning (ours). The message can echo request text (a URL-decoded label, a field
     * name), so the log copy is control-byte-clean; the wire copy keeps the bytes. */
    const std::string msg = log_sanitize(e.message), typ = log_sanitize(e.type);
    if (e.status >= 500)
        RAD_WARN("req refused%s -> %d %s: %s", from_peer(peer).c_str(), e.status, typ.c_str(),
                 msg.c_str());
    else
        RAD_INFO("req refused%s -> %d %s: %s", from_peer(peer).c_str(), e.status, typ.c_str(),
                 msg.c_str());
    HttpResponse r = HttpResponse::json_body(
        e.status, shape == ApiShape::Anthropic ? anthropic_error_body(e) : e.dump());
    if (e.status == 429) r.set_header("Retry-After", std::to_string(opt_.retry_after_s));
    return r;
}

/* ------------------------------------------------------------------ the request log */

void Server::log_admitted(const OaiRequest& r) const {
    int64_t n_prompt = 0;
    for (const auto& p : r.prompts) n_prompt += (int64_t)p.tokens.size();
    const char* kind = r.endpoint == Endpoint::Chat       ? "chat"
                       : r.endpoint == Endpoint::Rerank   ? "rerank"
                       : r.endpoint == Endpoint::Classify ? "classify"
                                                          : "completion";
    if (r.endpoint == Endpoint::Chat)
        RAD_INFO("req %s %s%s%s model=%s msgs=%d tools=%d prompt=%lld tok n=%d max_tokens=%lld",
                 r.id.c_str(), kind, r.stream ? " stream" : "", from_peer(r.peer).c_str(),
                 log_sanitize(r.model).c_str(), r.n_messages, r.n_tools, (long long)n_prompt, r.n,
                 (long long)r.max_tokens);
    else
        RAD_INFO("req %s %s%s%s model=%s prompts=%zu prompt=%lld tok n=%d max_tokens=%lld",
                 r.id.c_str(), kind, r.stream ? " stream" : "", from_peer(r.peer).c_str(),
                 log_sanitize(r.model).c_str(), r.prompts.size(), (long long)n_prompt, r.n,
                 (long long)r.max_tokens);
    if (!r.last_user.empty())
        RAD_DEBUG("req %s last user: %s", r.id.c_str(), log_sanitize(r.last_user).c_str());
}

/* ------------------------------------------------------------------ submission */

int Server::submit_all(const OaiRequest& r, std::vector<Generation>* gens, ApiError* err,
                       const std::function<bool()>* gone) {
    const int64_t n_choices = r.n_choices();
    if (n_choices <= 0 || n_choices > queue_depth_) {
        *err = err_bad("prompt", "invalid choice count");
        return RAD_E_INVAL;
    }
    gens->reserve((size_t)n_choices);

    /* The sampler vets the parameters before anything is queued (IScheduler::admit), so an
     * unresolved stage is a 400 naming the parameter rather than a mid-stream cancellation.
     * Once, not per choice: `n` varies only the seed, which no check reads. */
    {
        std::string why;
        if (deps_.sched->admit(r.sp, &why) < 0) {
            *err = err_unsupported("sampling", why.empty()
                                       ? "these sampling parameters cannot be served" : why);
            return RAD_E_INVAL;
        }
    }

    /* The control-vector variant is a name of the served model, not an adapter: it takes no
     * slot. */
    const bool variant =
        !opt_.control_vector_variant.empty() && r.model == opt_.control_vector_variant;

    /* Runtime LoRA: `model` picks the adapter. The served model's own name, or no name, is the
     * base; with adapters enabled anything else must be a loaded adapter, since a typo served by
     * the base would answer as the wrong model without a word. */
    int32_t  lora_slot = -1;
    uint64_t lora_uid = 0;
    std::shared_ptr<void> lora_hold;
    if (opt_.lora_acquire && !r.model.empty() && r.model != opt_.model_id && !variant) {
        if (opt_.lora_acquire(r.model, &lora_slot, &lora_uid, &lora_hold) != RAD_OK) {
            std::string names = opt_.model_id;
            if (opt_.lora_names)
                for (const std::string& n : opt_.lora_names()) names += ", " + n;
            *err = err_not_found("model",
                                 "no such model or adapter: " + r.model + " (served: " + names + ")");
            return RAD_E_NOTFOUND;
        }
    }

    /* The control vector: the variant's name turns it on, else the request's own choice, else the
     * deployment's runtime default. The variant's name with an explicit `false` is refused rather
     * than served either way, since the request asks for both. A deployment with no vector refuses
     * the on state by name rather than serve the stock model. */
    bool projection_on = false;
    {
        const bool named = r.control_vector >= 0;
        if (variant && named && r.control_vector == 0) {
            *err = err_bad("control_vector",
                           "is false, but model '" + r.model + "' is the control-vector variant, "
                           "which runs with the vector on; send one or the other");
            return RAD_E_INVAL;
        }
        const bool by_default =
            deps_.control_vector.get_default && deps_.control_vector.get_default();
        projection_on = variant || (named ? r.control_vector == 1 : by_default);
        if (projection_on &&
            !(deps_.control_vector.available && deps_.control_vector.available())) {
            *err = err_bad("control_vector",
                           "this deployment found no control vector for its model; the stock model "
                           "is what it serves");
            return RAD_E_INVAL;
        }
    }

    /* With slots a projected request claims the slot(s) it names, `default` for true, the runtime
     * default and the variant's name. One claim per slot for the HTTP request, shared by its
     * choices; dropped here if nothing is submitted, else by the scheduler as it closes them. */
    CvecSlots::Lease cvec, cvec2;
    if (projection_on && deps_.control_vector.acquire) {
        auto acquire_slot = [&](const std::string& name, CvecSlots::Lease* out) -> int {
            std::string why;
            const int rc = deps_.control_vector.acquire(name, out, &why);
            if (rc == RAD_OK) return RAD_OK;
            if (rc == RAD_E_NOTFOUND) {
                *err = err_bad("control_vector", why + "; GET /admin/control-vectors lists the "
                                                       "loaded ones");
                return RAD_E_INVAL;
            }
            ApiError e;
            e.status = rc == RAD_E_STATE ? 409 : 500;
            e.type = rc == RAD_E_STATE ? "conflict_error" : "internal_server_error";
            e.param = "control_vector";
            e.message = why;
            *err = e;
            return rc;
        };
        const std::string name =
            r.control_vector_name.empty() ? std::string(kCvecDefaultSlot) : r.control_vector_name;
        RAD_TRY(acquire_slot(name, &cvec));
        if (!r.control_vector_name2.empty())
            RAD_TRY(acquire_slot(r.control_vector_name2, &cvec2));
    }

    int idx = 0;
    std::vector<Request> rqs;
    rqs.reserve(r.prompts.size() * (size_t)r.n);
    const size_t first = gens->size();
    for (size_t p = 0; p < r.prompts.size(); ++p) {
        /* Disaggregated prefill: the prompt's head is computed on the prefill model first, and
         * every choice of it starts from the same parcel. Plain text only: an adapter or a
         * control vector changes what a block holds, and the prefill end ran neither. */
        std::shared_ptr<KVParcel> parcel;
        if (lora_slot < 0 && !projection_on) parcel = handoff_prefill(r, p, gone);
        if (stopping_.load() || (gone && *gone && (*gone)())) {
            gens->resize(first);
            *err = err_overloaded(kLeaving);
            return RAD_E_CANCELLED;
        }
        for (int k = 0; k < r.n; ++k, ++idx) {
            Generation g;
            g.index = idx;
            g.prompt_index = (int)p;
            g.sink = std::make_shared<Sink>();
            if (r.want_logprobs) g.sink->enable_logprobs(r.n_logprobs);
            g.think.start(r.sp.reasoning);
            g.detok = deps_.tok->detokenizer(r.stop, r.preserved_tokens);
            if (!g.detok) {
                *err = err_not_implemented("the tokenizer did not supply an incremental decoder");
                return RAD_E_UNSUPPORTED;
            }
            if (!r.stops_after.empty()) g.detok->defer_stops_until(r.stops_after);

            Request rq;
            rq.prompt = r.prompts[p].tokens;
            rq.sp = r.sp;
            rq.sp.use_control_vector = projection_on;
            rq.cvec_offset = cvec.offset;
            rq.cvec_salt = cvec2.hold ? control_vector_combine_salt(cvec.salt, cvec2.salt)
                                      : cvec.salt;
            rq.cvec_add = projection_on &&
                          (deps_.control_vector.acquire
                               ? cvec.mode == CvecMode::Add
                               : (deps_.control_vector.is_add && deps_.control_vector.is_add()));
            rq.cvec_hold = cvec.hold;
            rq.cvec_on2 = (bool)cvec2.hold;
            rq.cvec_offset2 = cvec2.offset;
            rq.cvec_add2 = cvec2.hold && cvec2.mode == CvecMode::Add;
            rq.cvec_hold2 = cvec2.hold;
            rq.reasoning_effort = r.reasoning_effort;
            rq.has_tools = r.tools_present;
            /* Distinct seeds per choice, or `n` identical completions. An offset suffices: the
             * sampler's stream is seeded, not chained. */
            rq.sp.seed = r.sp.seed + (uint64_t)k;
            rq.max_tokens = r.max_tokens;
            /* With stop strings deferred past the reasoning block, the scheduler (which cannot
             * tell reasoning from answer) gets none; the decoder and pump() cut instead. */
            rq.stop = r.stops_after.empty() ? r.stop : std::vector<std::string>{};
            rq.ignore_eos = r.ignore_eos;
            rq.priority = r.priority;
            rq.stream = r.stream;
            rq.media = r.prompts[p].media;
            rq.history_end = r.prompts[p].history_end;
            rq.session_label = r.session_label;
            rq.lora_slot = lora_slot;
            rq.lora_uid = lora_uid;
            rq.parcel_in = parcel;
            g.lora_hold = lora_hold;
            rq.sink = g.sink.get();
            rqs.push_back(std::move(rq));
            gens->push_back(std::move(g));
        }
    }
    std::vector<uint64_t> ids;
    deps_.sched->submit_all(rqs, &ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        Generation& g = (*gens)[first + i];
        g.id = ids[i];
        g.sink->id = g.id;
    }
    /* Refused because the prompt is longer than the KV cache can ever hold (RAD_E_FULL at
     * submission): the client's error, answered now as a context overflow, with the choices
     * the scheduler did take cancelled. */
    for (size_t i = 0; i < ids.size(); ++i) {
        const Generation& g = (*gens)[first + i];
        if (ids[i] != 0 || g.sink->status() != RAD_E_FULL) continue;
        const std::string why = g.sink->why() ? g.sink->why() : "the prompt is too long";
        cancel_all(*gens, false);
        *err = err_bad("prompt", why);
        err->message = why;
        err->code = "context_length_exceeded";
        err->n_prompt_tokens = (int64_t)r.prompts[(size_t)g.prompt_index].tokens.size();
        return RAD_E_FULL;
    }
    return RAD_OK;
}

/* The prefill end runs the prompt's head as a request of its own: admitted, chunked and counted
 * there as any prompt is, ending with reason "handoff" once its KV is in the parcel
 * (Request::parcel_out). This thread waits for that as it would wait for its own first token. A
 * server stopping cancels it, and so does a client that left (`gone`): the prefill end gets its
 * cards back at the next step, and the caller finds the client gone once this returns. */
std::shared_ptr<KVParcel> Server::handoff_prefill(const OaiRequest& r, size_t p,
                                                  const std::function<bool()>* gone) {
    const Deps::Handoff& h = deps_.handoff;
    if (h.prefill_model.empty() || !h.range || !h.layout || !deps_.front) return nullptr;
    const PromptInput& in = r.prompts[p];
    if (in.media) return nullptr;
    int64_t from = 0, at = 0;
    if (!h.range(in.tokens, &from, &at) || at <= 0 || at >= (int64_t)in.tokens.size() || from > at)
        return nullptr;

    std::vector<Front::PartnerCandidate> cands;
    auto cancel_wait = [this, gone]() -> bool {
        return stopping_.load(std::memory_order_acquire) || (gone && *gone && (*gone)());
    };
    deps_.front->partner_candidates(h.prefill_model, &cands, cancel_wait);
    cands.erase(std::remove_if(cands.begin(), cands.end(), [&](const Front::PartnerCandidate& c) {
        return !c.server || c.server == this || !c.server->deps_.handoff.take ||
               !c.server->deps_.sched;
    }), cands.end());
    if (cands.empty()) return nullptr;

    struct InflightGuard {
        Server* s = nullptr;
        std::shared_ptr<void> lease; /* keeps `s` alive until AFTER handoff_inflight_ decrements */
        ~InflightGuard() { reset(); }
        void assign(Server* p, std::shared_ptr<void> hold) {
            reset();
            s = p;
            lease = std::move(hold);
            if (s) s->handoff_inflight_.fetch_add(1, std::memory_order_acq_rel);
        }
        void reset() {
            if (s) {
                s->handoff_inflight_.fetch_sub(1, std::memory_order_acq_rel);
                s = nullptr;
            }
            lease.reset();
        }
    } inflight;

    std::vector<int32_t> prefix(in.tokens.begin(), in.tokens.begin() + at);
    {
        /* Serialize candidate ranking + inflight reservation so simultaneous requests arriving on
         * different HTTP threads see each other's chosen replica immediately (no thundering herd). */
        std::lock_guard<std::mutex> pick_lk(handoff_pick_mu_);
        if (cands.size() > 1) {
            const size_t n = cands.size();
            const uint64_t rr = handoff_rr_.fetch_add(1, std::memory_order_relaxed);
            struct Ranked {
                size_t  idx;
                int64_t hit;
                int64_t busy;
                size_t  tie;
            };
            std::vector<Ranked> order;
            order.reserve(n);
            int64_t min_busy = INT64_MAX;
            for (size_t i = 0; i < n; ++i) {
                const int64_t b = cands[i].busy + cands[i].server->handoff_inflight();
                if (b < min_busy) min_busy = b;
                int64_t hit = 0;
                if (cands[i].server->deps_.handoff.probe_prefix)
                    hit = cands[i].server->deps_.handoff.probe_prefix(prefix);
                order.push_back({ i, hit, b, (i + n - (size_t)(rr % n)) % n });
            }
            std::sort(order.begin(), order.end(), [min_busy](const Ranked& a, const Ranked& b) {
                /* Prefer a replica with a cached prefix hit unless it is more than 1 request busier
                 * than the least-loaded peer; otherwise pick least-busy with round-robin tie-break. */
                const int64_t ah = (a.hit > 0 && a.busy <= min_busy + 1) ? a.hit : 0;
                const int64_t bh = (b.hit > 0 && b.busy <= min_busy + 1) ? b.hit : 0;
                if (ah != bh) return ah > bh;
                if (a.busy != b.busy) return a.busy < b.busy;
                return a.tie < b.tie;
            });
            std::vector<Front::PartnerCandidate> sorted;
            sorted.reserve(n);
            for (const Ranked& rk : order) sorted.push_back(std::move(cands[rk.idx]));
            cands.swap(sorted);
        }
        inflight.assign(cands[0].server, cands[0].held);
    }

    Server* pre = nullptr;
    std::string chosen_name;
    std::shared_ptr<KVParcel> parcel;
    const ParcelLayout want = h.layout();
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        Front::PartnerCandidate& c = cands[ci];
        if (ci > 0) inflight.assign(c.server, c.held);
        parcel = c.server->deps_.handoff.take(from, at, want);
        if (parcel) {
            pre = c.server;
            chosen_name = c.name.empty() ? h.prefill_model : c.name;
            break;
        }
    }
    if (!parcel || !pre) {
        /* Release inflight counter BEFORE dropping candidate leases in cands.clear(). */
        inflight.reset();
        cands.clear();
        RAD_DEBUG("req %s: no parcel for a %lld-token prefix from '%s' (its pool is full, or its "
                  "layout is not this model's); the prompt is computed here", r.id.c_str(),
                  (long long)at, h.prefill_model.c_str());
        return nullptr;
    }
    /* Release unused candidate leases immediately before submitting/waiting on `pre` (`inflight`
     * retains the chosen replica's lease past `handoff_inflight_` decrement on exit). */
    cands.clear();
    deps_.front->note_partner_use(chosen_name);

    Sink sink(16);
    Request rq;
    rq.prompt = std::move(prefix);
    if (parcel->p2p_streaming)
        parcel->stream_prompt = std::make_shared<const std::vector<int32_t>>(rq.prompt);
    rq.max_tokens = 1;
    rq.sp.temp = 0.0f;
    /* The prefill end keeps a snapshot where it stopped, so the conversation's next turn resumes
     * there on that engine too instead of an interval back. */
    rq.checkpoint_at = at;
    rq.priority = r.priority;
    rq.session_label = r.session_label;
    rq.parcel_out = parcel;
    rq.sink = &sink;
    const int64_t t0 = sink.t_start_ns();
    const uint64_t id = pre->deps_.sched->submit(std::move(rq));
    if (!id) return nullptr;
    sink.id = id;
    bool cancelled = false;
    while (!sink.done()) {
        if (!cancelled && (stopping_.load() || pre->stopping_.load() ||
                           (gone && *gone && (*gone)()))) {
            cancelled = true;
            sink.request_cancel();
            pre->deps_.sched->cancel(id);
        }
        if (cancelled) (void)sink.wait_done();
        else           (void)sink.wait();
    }
    pre->deps_.sched->reap(id);
    if (parcel->state.load(std::memory_order_acquire) != KVParcel::Ready) {
        RAD_DEBUG("req %s: the prefill of its %lld-token prefix on '%s' did not finish (%s); the "
                  "prompt is computed here", r.id.c_str(), (long long)at,
                  chosen_name.c_str(), sink.why() ? sink.why() : "cancelled");
        return nullptr;
    }
    RAD_DEBUG("req %s: %lld of %zu prompt tokens computed on '%s' in %.1f ms (%.1f ms of it the "
              "copy out: tokens %lld on, %s)", r.id.c_str(), (long long)at, in.tokens.size(),
              chosen_name.c_str(), (double)sink.age_ns() * 1e-6,
              (double)parcel->export_ns * 1e-6, (long long)from, humanb(parcel->bytes()).c_str());
    (void)t0;
    return parcel;
}

std::optional<HttpResponse> Server::abandoned(const HttpRequest& req,
                                              std::vector<Generation>& gens, int64_t n,
                                              ApiShape shape, const OaiRequest* r) {
    const bool gone = req.peer_gone();
    if (!gone && !stopping_.load()) return std::nullopt;
    cancel_all(gens, gone);
    if (r) record(*r, gens, Finish::Cancelled);
    retire(gens);
    release(n);
    if (!gone) return error_response(err_overloaded(kLeaving), req.peer, shape);
    return client_closed();
}

HttpResponse Server::client_closed() {
    metrics_.observe_http(499);
    return HttpResponse::text(499, "client closed request\n");
}

void Server::cancel_all(std::vector<Generation>& gens, bool count_disconnect) {
    for (auto& g : gens) {
        if (g.sink->done()) continue;
        g.sink->request_cancel();
        deps_.sched->cancel(g.id);
    }
    if (count_disconnect) metrics_.observe_disconnect();
}

/* Every exit from a request goes through here exactly once. A finished generation is reaped
 * (the scheduler may drop the Request; only the server knows the sink is released). An
 * unfinished one moves to the graveyard and is reaped by the sweep once it finishes. Id 0 is a
 * request the scheduler refused or never received: it holds nothing, so there is nothing to
 * reap and nothing to wait for. */
void Server::retire(std::vector<Generation>& gens) {
    std::vector<std::shared_ptr<Sink>> pending;
    for (auto& g : gens) {
        if (g.retired) continue;
        g.retired = true;
        if (!g.id) continue;
        if (g.sink->done()) deps_.sched->reap(g.id);
        else pending.push_back(g.sink);
    }
    if (pending.empty()) return;
    std::lock_guard<std::mutex> lk(grave_m_);
    for (auto& s : pending) grave_.push_back(std::move(s));
}

/* ------------------------------------------------------------------ draining */

bool Server::all_done(const std::vector<Generation>& gens) const {
    for (const auto& g : gens) if (!g.closed) return false;
    return true;
}

/* A token's logprobs entry text: the bytes it adds to the reply, and the readable prefix of them. */
static void lp_text(const ITokenizer& tok, int32_t id, std::string* text, std::string* bytes) {
    *bytes = tok.reply_bytes(id);
    *text = bytes->substr(0, utf8_valid_prefix(*bytes));
}

/* How many entries from `from` went out with the reply: with a stop cut, every entry whose text
 * began before the cut (a straddling token contributed text the client got); otherwise all. */
static size_t lp_before_cut(const std::vector<LogprobEntry>& lp, size_t from, size_t cut) {
    if (cut == std::string::npos) return lp.size() - from;
    size_t start = from ? lp[from - 1].end : 0, n = 0;
    for (size_t k = from; k < lp.size() && start < cut; ++k, ++n) start = lp[k].end;
    return n;
}

static std::vector<LogprobEntry> kept_logprobs(const std::vector<LogprobEntry>& lp, size_t cut) {
    return std::vector<LogprobEntry>(lp.begin(), lp.begin() + (long)lp_before_cut(lp, 0, cut));
}

/* How many trailing bytes of a running choice's text are held back for its stop strings: the
 * longest tail that is a proper prefix of one of them (core/text's Detokenizer holds back the
 * same in what it has not returned). Every byte before that tail is final. A stop string that
 * began there would already be complete in `text`, and pump() would have cut it, or it can no
 * longer be completed, since the text only grows at its end. So this holds back exactly what
 * pump() may yet cut, for any decoder: one that leaves stop strings to the server (iface.h), and
 * core/text's, which cannot see a stop the server's scan can find in the U+FFFD it returned for
 * a byte that was not UTF-8. A blanket hold-back of (longest stop - 1) bytes would delay every
 * delta, the first one included, by up to a 4 KiB stop's worth of text.
 *
 * Run on every drain of every running choice, so its cost is bounded three ways:
 *
 *   - Only the bytes not yet on the wire (`emitted` on) can be held back, and the tail never
 *     starts before them: a tail that began earlier would have been a longer one at the drain
 *     that sent those bytes. So the tails looked at are the ones in what the drain adds to what
 *     it held back, however long the stop strings are.
 *   - A tail is compared only where it starts with a byte some stop string starts with.
 *   - The comparisons share a budget (kStopTailBudget: a stop string looked at costs one, and
 *     each byte compared one more). A client sets its stop strings (64 of up to 4 KiB) and
 *     steers the text, and text that keeps almost matching long stop strings would cost a drain
 *     up to 4095 tails times 64 strings times their length. Past the budget the whole unsent
 *     window, up to the longest stop less a byte, is held back: more than the tail, never less,
 *     so nothing of a stop string is sent. The next drain tries again. */
constexpr size_t kStopTailBudget = size_t(1) << 14;

static size_t stop_prefix_tail(std::string_view text, size_t emitted,
                               const std::vector<std::string>& stops, size_t maxstop) {
    const size_t unsent = text.size() > emitted ? text.size() - emitted : 0;
    const size_t limit = std::min(unsent, maxstop > 0 ? maxstop - 1 : 0);
    bool starts[256] = {};
    for (const std::string& s : stops)
        if (s.size() > 1) starts[(unsigned char)s[0]] = true;
    size_t budget = kStopTailBudget;
    for (size_t n = limit; n > 0; --n) {
        const char* tail = text.data() + text.size() - n;
        if (!starts[(unsigned char)*tail]) continue;
        for (const std::string& s : stops) {
            if (budget == 0) return limit;
            --budget;
            if (s.size() <= n || s[0] != *tail) continue;
            size_t i = 1;   /* s[0] is known to match */
            while (i < n && s[i] == tail[i]) ++i;
            if (i == n) return n;
            if (budget < i) return limit;
            budget -= i;
        }
    }
    return 0;
}

bool Server::pump(std::vector<Generation>& gens, const OaiRequest& r) {
    bool progress = false;
    SinkToken buf[128];
    /* Each read's alternatives; only a request that asked for them sizes this. */
    thread_local std::vector<SinkAlt> alts;
    if (r.want_logprobs) alts.resize(128 * (size_t)std::max(1, r.n_logprobs));

    size_t maxstop = 0;
    for (const auto& s : r.stop) maxstop = std::max(maxstop, s.size());

    for (auto& g : gens) {
        if (g.closed) continue;

        /* Read before the drain: the producer pushes its last tokens and then finishes, so once
         * the finish is seen every token is in the sink and the drain below takes them all. Read
         * after it, a finish landing between the last read and the check would close the choice
         * with those tokens unread, and the reply would lose its end. */
        const bool finished = g.sink->done();

        size_t n;
        while ((n = g.sink->read(buf, 128, r.want_logprobs ? alts.data() : nullptr)) > 0) {
            progress = true;
            for (size_t i = 0; i < n; ++i) {
                g.think.push(r.sp.reasoning, buf[i].token);
                if (r.shape == ApiShape::LlamaNative || r.return_tokens)
                    g.tokens.push_back(buf[i].token);
                std::string piece = g.detok->push(buf[i].token);
                if (!piece.empty()) g.text += piece;
                if (!r.want_logprobs) continue;
                LogprobEntry e;
                e.token = buf[i].token;
                e.logprob = buf[i].logprob;
                e.end = g.text.size();
                lp_text(*deps_.tok, e.token, &e.text, &e.bytes);
                const SinkAlt* a = alts.data() + i * (size_t)g.sink->alt_width();
                for (int32_t j = 0; j < buf[i].n_alt; ++j) {
                    LogprobAlt t;
                    t.token = a[j].id;
                    t.logprob = a[j].logprob;
                    lp_text(*deps_.tok, t.token, &t.text, &t.bytes);
                    e.top.push_back(std::move(t));
                }
                g.logprobs.push_back(std::move(e));
            }
        }

        /* The decoder may have swallowed the stop string itself; the scan below cannot find it
         * in text it was already removed from. */
        if (maxstop && !g.closed && g.stop_cut == std::string::npos && g.detok->stopped()) {
            g.stop_cut = g.text.size();
            g.stop_word = g.detok->stop_hit();
            g.finish = Finish::StopString;
            g.closed = true;
            progress = true;
            g.sink->request_cancel();
            deps_.sched->cancel(g.id);
            continue;
        }

        /* Stop strings. The scheduler gets Request::stop and may stop first, but a stop string
         * can straddle tokens, so the authoritative cut is made here on the detokenised text.
         * Scanning restarts (maxstop - 1) bytes behind the previous end so a match spanning two
         * drains is found.
         *
         * Stop strings deferred past the reasoning block match only after its closer, which is
         * searched incrementally from (closer length - 1) bytes behind the previous end. */
        size_t floor = 0;
        if (!r.stops_after.empty()) {
            if (g.stops_floor == std::string::npos) {
                const size_t n = r.stops_after.size();
                const size_t from = g.closer_scanned >= n ? g.closer_scanned - n + 1 : 0;
                const size_t m = g.text.find(r.stops_after, from);
                g.closer_scanned = g.text.size();
                if (m != std::string::npos) g.stops_floor = m + n;
            }
            floor = g.stops_floor;
        }
        if (maxstop && floor != std::string::npos && g.stop_cut == std::string::npos &&
            !g.text.empty()) {
            size_t start = g.scanned >= maxstop ? g.scanned - maxstop + 1 : 0;
            if (start < floor) start = floor;
            for (const auto& s : r.stop) {
                if (s.empty()) continue;
                size_t at = g.text.find(s, start);
                if (at != std::string::npos && (g.stop_cut == std::string::npos || at < g.stop_cut)) {
                    g.stop_cut = at;
                    g.stop_word = s;
                }
            }
            g.scanned = g.text.size();
            if (g.stop_cut != std::string::npos) {
                g.text.resize(g.stop_cut);
                g.finish = Finish::StopString;
                g.closed = true;
                progress = true;
                /* No further token reaches the client, so free its blocks now (spec §14). */
                g.sink->request_cancel();
                deps_.sched->cancel(g.id);
                continue;
            }
        }

        if (finished) {
            std::string tail = g.detok->flush();
            if (!tail.empty()) { g.text += tail; progress = true; }
            g.finish = g.sink->finish_reason();
            if (g.sink->overflowed()) metrics_.observe_overflow();
            g.closed = true;
            progress = true;
        }
    }
    return progress;
}

/* ------------------------------------------------------------------ usage */

/* The request's token usage, shared by both paths. `n` choices share a prompt, so prompt and
 * cached tokens count once per prompt. Reasoning is reported only when the block can be counted
 * by token (ReasoningSpan); otherwise no breakdown rather than a misleading zero. */
UsageOut Server::usage_of(const OaiRequest& r, const std::vector<Generation>& gens) {
    UsageOut u;
    for (const auto& p : r.prompts) u.prompt += (int64_t)p.tokens.size();
    if (r.sp.reasoning.known()) u.reasoning = 0;
    for (const auto& g : gens) {
        u.completion += g.sink->n_produced();
        if (g.prompt_index * r.n == g.index) u.cached += g.sink->n_cached();
        if (u.reasoning >= 0) u.reasoning += g.think.tokens;
    }
    return u;
}

/* Where the request's time went, from its sinks (one for a choice's final chunk, all for the
 * request). Each sink counts from its own construction, so times are moved onto the steady clock
 * first; `received_ns` (body arrival, -1 when unknown) is already on it. Fields: TimingsOut.
 *
 * preempted_ms is the most any one sink spent preempted, not the sum: choices of one request are
 * preempted together or overlap, and a sum could exceed the window predicted_ms spans. */
TimingsOut Server::timings_of(const Sink* const* sinks, size_t n, int64_t received_ns) {
    TimingsOut t;
    int64_t admit = INT64_MAX, first_lo = INT64_MAX, first_hi = INT64_MIN, last = INT64_MIN;
    int64_t preempted = 0;
    bool admitted = true;
    for (size_t i = 0; i < n; ++i) {
        const Sink& s = *sinks[i];
        const int64_t produced = s.n_produced();
        t.predicted_n      += produced;
        t.draft_n          += s.n_drafted();
        t.draft_n_accepted += s.n_draft_accepted();
        const int64_t tf = s.t_first_token_ns();
        if (tf < 0) continue;
        preempted = std::max(preempted, s.preempted_ns());   /* first: it orders t_last below */
        t.valid = true;
        t.cache_n  += s.n_cached();
        t.prompt_n += s.n_prompt() - s.n_cached();
        if (produced > 1) t.decode_n += produced - 1;
        const int64_t t0 = s.t_start_ns(), ta = s.t_admitted_ns();
        if (ta < 0) admitted = false;
        else admit = std::min(admit, t0 + ta);
        first_lo = std::min(first_lo, t0 + tf);
        first_hi = std::max(first_hi, t0 + tf);
        last     = std::max(last, t0 + s.t_last_token_ns());
    }
    if (!t.valid) return t;
    if (admitted) t.prompt_ms = (double)(first_hi - admit) * 1e-6;
    t.predicted_ms = (double)(last - first_lo) * 1e-6;
    t.preempted_ms = std::min((double)preempted * 1e-6, t.predicted_ms);
    if (received_ns >= 0) {
        t.ttft_ms  = (double)(first_lo - received_ns) * 1e-6;
        t.total_ms = (double)(last - received_ns) * 1e-6;
    }
    return t;
}

TimingsOut Server::timings_of(const std::vector<Generation>& gens, int64_t received_ns) {
    std::vector<const Sink*> v;
    v.reserve(gens.size());
    for (const auto& g : gens) v.push_back(g.sink.get());
    return timings_of(v.data(), v.size(), received_ns);
}

/* ------------------------------------------------------------------ metrics bookkeeping */

/* A request's outcome over its choices, for record() and /metrics: an error over a cancellation
 * over a cut at max_tokens over a tool call over a plain stop. */
static Finish outcome(Finish overall, Finish f) {
    auto rank = [](Finish x) {
        switch (x) {
            case Finish::Error:     return 4;
            case Finish::Cancelled: return 3;
            case Finish::Length:    return 2;
            case Finish::ToolCalls: return 1;
            default:                return 0;
        }
    };
    return rank(f) > rank(overall) ? f : overall;
}

static SuccessReason to_reason(Finish f) {
    switch (f) {
        case Finish::Length:    return SuccessReason::Length;
        case Finish::ToolCalls: return SuccessReason::ToolCalls;
        case Finish::Cancelled: return SuccessReason::Abort;
        case Finish::Error:     return SuccessReason::Error;
        default:                return SuccessReason::Stop;
    }
}

void Server::record(const OaiRequest& r, const std::vector<Generation>& gens, Finish overall,
                    bool quiet) {
    int64_t n_prompt = 0;
    for (const auto& p : r.prompts) n_prompt += (int64_t)p.tokens.size();

    int64_t n_gen = 0;
    double ttft = -1.0, tpot = -1.0, decode = -1.0, e2e = 0.0, queue = -1.0;
    for (const auto& g : gens) {
        int64_t produced = g.sink->n_produced();
        /* Arrival to the first admission among the request's choices. */
        if (const int64_t ta = g.sink->t_admitted_ns(); ta >= 0) {
            const double t = (double)ta * 1e-9;
            queue = queue < 0 ? t : std::min(queue, t);
        }
        n_gen += produced;
        e2e = std::max(e2e, (double)g.sink->age_ns() * 1e-9);
        int64_t tf = g.sink->t_first_token_ns(), tl = g.sink->t_last_token_ns();
        if (tf >= 0) {
            double t = (double)tf * 1e-9;
            ttft = ttft < 0 ? t : std::min(ttft, t);
            if (produced > 1 && tl > tf) {
                double d = (double)(tl - tf) * 1e-9;
                decode = decode < 0 ? d : std::max(decode, d);
                double per = d / (double)(produced - 1);
                tpot = tpot < 0 ? per : std::max(tpot, per);
            }
        }
    }
    metrics_.observe_request(n_prompt, n_gen, ttft, tpot, e2e, decode, queue,
                             r.n, r.max_tokens, to_reason(overall));

    /* The request log's closing line: this request's share of what /metrics aggregates (finish,
     * cached prompt, reasoning tokens when known, TTFT, decode rate, total time). */
    const TimingsOut t = timings_of(gens, r.t_received_ns);
    const UsageOut u = usage_of(r, gens);
    const double rate = (decode > 0.0 && n_gen > 1) ? (double)(n_gen - 1) / decode : -1.0;
    char reason[32] = "";
    if (u.reasoning >= 0) std::snprintf(reason, sizeof reason, " reason=%lld", (long long)u.reasoning);
    char ttft_s[32] = "ttft=-";
    if (ttft >= 0) std::snprintf(ttft_s, sizeof ttft_s, "ttft=%.2fs", ttft);
    char rate_s[32] = "";
    if (rate > 0) std::snprintf(rate_s, sizeof rate_s, " %.1f tok/s", rate);
    RAD_LOG_AT(quiet ? Log::Debug : Log::Info,
               "req %s done%s finish=%s prompt=%lld (cache %lld) gen=%lld%s %s%s %.2fs",
               r.id.c_str(), from_peer(r.peer).c_str(), finish_reason_oai(overall),
               (long long)n_prompt, (long long)(t.valid ? t.cache_n : 0), (long long)n_gen,
               reason, ttft_s, rate_s, e2e);
}

/* ------------------------------------------------------------------ non-streaming */

HttpResponse Server::blocking_completion(const HttpRequest& req, OaiRequest& r) {
    r.t_received_ns = req.t_received_ns;
    std::vector<Generation> gens;
    ApiError err;
    const int sub = submit_all(r, &gens, &err, &req.closed);
    if (sub < 0) {
        if (sub == RAD_E_CANCELLED)
            if (auto no = abandoned(req, gens, r.n_choices(), r.shape, &r)) return *no;
        retire(gens);
        release(r.n_choices());
        return error_response(err, req.peer, r.shape);
    }

    for (;;) {
        pump(gens, r);
        if (all_done(gens)) break;

        /* A client that hangs up before the answer is ready cancels the request. */
        if (auto no = abandoned(req, gens, r.n_choices(), r.shape, &r)) return *no;
        /* Wait on whichever choice is still running. Bounded, so the peer check above runs. */
        for (auto& g : gens) if (!g.closed) { g.sink->wait(); break; }
    }

    Finish overall = Finish::Stop;
    const UsageOut usage = usage_of(r, gens);
    std::vector<ChoiceOut> choices;
    choices.reserve(gens.size());

    for (auto& g : gens) {

        ChoiceOut c;
        c.index = g.index;
        c.finish = g.finish;
        c.stop_word = g.stop_word;
        if (r.want_logprobs) c.logprobs = kept_logprobs(g.logprobs, g.stop_cut);
        if (r.return_tokens) c.tokens = g.tokens;

        if (r.endpoint == Endpoint::Chat) {
            /* Parse whenever there is a parser, not only with tools: it also splits
             * `reasoning_content` from the answer. It is the reader the streaming path feeds
             * piecewise, fed the whole reply, so both paths agree. Without tools it reads no
             * calls. */
            if (r.reply_parser) {
                std::unique_ptr<IReplyReader> rd = r.reply_parser->open();
                rd->feed(g.text, nullptr);
                rd->finish(nullptr);
                c.msg = rd->message();
                /* Claim a tool call only when every call closed and its arguments parse
                 * (json_partial.h), the streaming path's rule (calls_complete). */
                const bool complete = r.parse_tools && calls_complete(c.msg);
                if (complete && (c.finish == Finish::Stop || c.finish == Finish::StopString))
                    c.finish = Finish::ToolCalls;
                if (c.msg.open_call) {
                    /* A half-finished call (necessarily the last) becomes content, so no tool is
                     * invoked with truncated arguments. Reasoning and earlier closed calls are
                     * kept, as the stream announced them; the finish reason is the stream's. */
                    c.msg.content = rd->content_with_open_call(g.text);
                    c.msg.tool_calls.pop_back();
                    c.msg.open_call = false;
                }
            } else {
                c.msg.content = g.text;
            }
            for (auto& tc : c.msg.tool_calls) if (tc.id.empty()) tc.id = random_id("call_");
        } else {
            c.text = r.echo ? r.prompts[g.prompt_index].text + g.text : g.text;
        }
        overall = outcome(overall, c.finish);
        choices.push_back(std::move(c));
    }

    /* An engine-side failure is not a 200 with an empty answer. */
    for (auto& g : gens) {
        if (g.finish == Finish::Error) {
            const std::string why = engine_failure(*g.sink);
            retire(gens);
            release(r.n_choices());
            record(r, gens, Finish::Error);
            return error_response(err_internal(why), req.peer, r.shape);
        }
    }

    record(r, gens, overall);
    retire(gens);
    release(r.n_choices());

    const TimingsOut timings = timings_of(gens, r.t_received_ns);
    if (r.shape == ApiShape::LlamaNative) {
        /* llama-server answers one result, and an array of them for several prompts. */
        json res = json::array();
        for (const auto& g : gens) res.push_back(native_result(r, g, g.text));
        metrics_.observe_http(200);
        return HttpResponse::json_body(200, json_dump(res.size() == 1 ? res[0] : res));
    }
    std::string body = r.shape == ApiShape::Anthropic
                           ? anthropic_message_body(r, choices.front(), usage)
                       : r.shape == ApiShape::Responses
                           ? responses_body(r, choices.front(), usage)
                       : r.endpoint == Endpoint::Chat
                           ? chat_completion_body(r, choices, usage, timings)
                           : text_completion_body(r, choices, usage, timings);
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, std::move(body));
}

/* ------------------------------------------------------------------ llama-server's native shape */

/* What a request was served with, under llama-server's names: its `generation_settings`. */
static json native_settings(const OaiRequest& r) {
    const SamplingParams& sp = r.sp;
    json p;
    p["seed"]               = sp.seed;
    p["temperature"]        = sp.temp;
    p["top_k"]              = sp.top_k;
    p["top_p"]              = sp.top_p;
    p["min_p"]              = sp.min_p;
    p["typical_p"]          = sp.typical_p;
    p["xtc_probability"]    = sp.xtc_probability;
    p["xtc_threshold"]      = sp.xtc_threshold;
    p["repeat_last_n"]      = sp.penalty_last_n;
    p["repeat_penalty"]     = sp.rep_penalty;
    p["presence_penalty"]   = sp.pres_penalty;
    p["frequency_penalty"]  = sp.freq_penalty;
    p["dry_multiplier"]     = sp.dry_multiplier;
    p["dry_base"]           = sp.dry_base;
    p["dry_allowed_length"] = sp.dry_allowed_length;
    p["dry_penalty_last_n"] = sp.dry_penalty_last_n;
    p["dry_sequence_breakers"] = sp.dry_seq_breakers;
    p["mirostat"]           = 0;
    p["stop"]               = std::vector<std::string>(r.stop.begin(),
                                                       r.stop.begin() + (long)std::min(r.n_client_stops, r.stop.size()));
    p["max_tokens"]         = r.max_tokens;
    p["n_predict"]          = r.max_tokens;
    p["ignore_eos"]         = r.ignore_eos;
    p["stream"]             = r.stream;
    p["grammar"]            = sp.grammar;
    p["n_probs"]            = r.want_logprobs ? r.n_logprobs : 0;
    p["post_sampling_probs"] = false;
    p["samplers"]           = sp.temp_last
        ? std::vector<std::string>{ "penalties", "dry", "top_k", "top_p", "min_p", "typ_p", "xtc", "temperature" }
        : std::vector<std::string>{ "penalties", "dry", "temperature", "top_k", "top_p", "min_p", "typ_p", "xtc" };
    return p;
}

static const char* native_stop_type(Finish f) {
    switch (f) {
        case Finish::Stop:       return "eos";
        case Finish::Length:     return "limit";
        case Finish::StopString: return "word";
        default:                 return "none";
    }
}

/* llama-server's final result for one choice: text, finish, prompt and timings. A stream's last
 * chunk is this with `content` empty, the text having gone out in earlier chunks. */
json Server::native_result(const OaiRequest& r, const Generation& g, const std::string& content) {
    const Sink* one = g.sink.get();
    const TimingsOut t = timings_of(&one, 1, r.t_received_ns);
    const int64_t n_prompt = (int64_t)r.prompts[(size_t)g.prompt_index].tokens.size();
    json o;
    o["index"]   = g.index;
    o["content"] = content;
    o["tokens"]  = r.return_tokens ? g.tokens : std::vector<int32_t>{};
    o["id_slot"] = 0;
    o["stop"]    = true;
    o["model"]   = r.model;
    o["tokens_predicted"] = g.sink->n_produced();
    o["tokens_evaluated"] = n_prompt;
    o["generation_settings"] = native_settings(r);
    o["prompt"]  = r.prompts[(size_t)g.prompt_index].text;
    o["has_new_line"] = g.text.find('\n') != std::string::npos;
    o["truncated"] = false;
    o["stop_type"] = native_stop_type(g.finish);
    o["stopping_word"] = g.stop_word;
    o["tokens_cached"] = n_prompt + g.sink->n_produced();
    if (t.valid) o["timings"] = timings_json(t);
    /* The whole reply's probabilities, as llama-server sends them; a stream sent them per
     * chunk instead. */
    if (r.want_logprobs && !r.stream) {
        const std::vector<LogprobEntry> kept = kept_logprobs(g.logprobs, g.stop_cut);
        o["completion_probabilities"] =
            json::parse("[" + logprobs_content(kept.data(), kept.size()) + "]");
    }
    return o;
}

/* ------------------------------------------------------------------ streaming */

static std::string text_chunk(const OaiRequest& r, int index, const std::string& delta,
                              const char* finish_reason, const TimingsOut* t = nullptr,
                              const std::string& logprobs = std::string(),
                              const std::vector<int32_t>* token_ids = nullptr) {
    json ch;
    ch["text"] = delta;
    ch["index"] = index;
    if (!logprobs.empty()) ch["logprobs"] = json::parse(logprobs);
    else ch["logprobs"] = nullptr;
    if (token_ids) ch["token_ids"] = *token_ids;
    if (finish_reason) ch["finish_reason"] = finish_reason; else ch["finish_reason"] = nullptr;
    json o;
    o["id"] = r.id;
    o["object"] = "text_completion";
    o["created"] = r.created;
    o["model"] = r.model;
    if (!r.system_fingerprint.empty()) o["system_fingerprint"] = r.system_fingerprint;
    o["choices"] = json::array({ch});
    if (t && t->valid) o["timings"] = timings_json(*t);
    return sse_event(o.dump());
}

/* llama-server's `prompt_progress` chunk: the endpoint's opening chunk (an assistant role with no
 * content, or empty text) carrying prompt tokens processed, the total, how many the prefix cache
 * supplied, and the time since the prompt phase began. */
static std::string progress_chunk(const OaiRequest& r, int index, const Sink& s) {
    const int64_t ta = s.t_admitted_ns();
    json pp;
    pp["total"]     = s.progress_total();
    pp["cache"]     = s.progress_cached();
    pp["processed"] = s.progress_processed();
    pp["time_ms"]   = ta >= 0 ? (s.age_ns() - ta) / 1000000 : 0;
    if (r.shape == ApiShape::LlamaNative) {
        /* llama-server's native chunk carries the progress at its top level. */
        json o;
        o["index"] = index;
        o["content"] = "";
        o["tokens"] = json::array();
        o["stop"] = false;
        o["prompt_progress"] = std::move(pp);
        return sse_event(o.dump());
    }
    json ch;
    if (r.endpoint == Endpoint::Chat) {
        ch["index"] = index;
        ch["delta"] = { { "role", "assistant" }, { "content", nullptr } };
    } else {
        ch["text"] = "";
        ch["index"] = index;
        ch["logprobs"] = nullptr;
    }
    ch["finish_reason"] = nullptr;
    json o;
    o["id"] = r.id;
    o["object"] = r.endpoint == Endpoint::Chat ? "chat.completion.chunk" : "text_completion";
    o["created"] = r.created;
    o["model"] = r.model;
    if (!r.system_fingerprint.empty()) o["system_fingerprint"] = r.system_fingerprint;
    o["choices"] = json::array({ch});
    o["prompt_progress"] = std::move(pp);
    return sse_event(o.dump());
}

HttpResponse Server::streaming_completion(const HttpRequest& req, OaiRequest& r) {
    r.t_received_ns = req.t_received_ns;
    auto st = std::make_shared<StreamState>();
    st->r = r;
    st->peer_closed = req.closed;

    ApiError err;
    const int sub = submit_all(st->r, &st->gens, &err, &req.closed);
    if (sub < 0) {
        if (sub == RAD_E_CANCELLED)
            if (auto no = abandoned(req, st->gens, r.n_choices(), r.shape, &st->r)) return *no;
        retire(st->gens);
        release(r.n_choices());
        return error_response(err, req.peer, r.shape);
    }
    if (st->r.endpoint == Endpoint::Chat)
        for (auto& g : st->gens)
            g.delta.reset(
                st->r.shape == ApiShape::Anthropic
                    ? (ReplyStream*)new AnthropicStream(st->r, g.index, st->r.reply_parser.get())
                : st->r.shape == ApiShape::Responses
                    ? (ReplyStream*)new ResponsesStream(st->r, g.index, st->r.reply_parser.get())
                    : (ReplyStream*)new ChatDeltaStream(st->r, g.index, st->r.reply_parser.get()));

    HttpResponse res;
    res.status = 200;
    res.content_type = "text/event-stream; charset=utf-8";
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    /* nginx buffers proxied responses by default; this header is its documented opt-out. */
    res.set_header("X-Accel-Buffering", "no");

    Server* self = this;

    res.next = [self, st](std::string& out) -> bool {
        out.clear();
        if (st->done_sent) return false;

        if (!st->opened) {
            st->opened = true;
            if (st->r.endpoint == Endpoint::Chat) {
                for (auto& g : st->gens) out += g.delta->first_chunk();
            } else if (st->r.echo) {
                /* `echo` on the streaming path: the prompt goes out as the first content chunk,
                 * so the concatenated stream equals the buffered response. Empty prompts emit
                 * nothing. */
                for (auto& g : st->gens) {
                    const std::string& p = st->r.prompts[(size_t)g.prompt_index].text;
                    if (!p.empty()) out += text_chunk(st->r, g.index, p, nullptr);
                }
            }
            return true;
        }

        if (st->peer_closed && st->peer_closed()) {
            return false;
        }

        /* The model is leaving (end_streams, retire). The stream ends here whether or not the
         * step loop still answers, since the response's lease is what keeps this server alive, and
         * with an error event: a silent end would pass a truncated answer as complete. */
        if (self->stopping_.load()) {
            self->cancel_all(st->gens, false);
            const UsageOut u = usage_of(st->r, st->gens);
            const ApiError e = err_overloaded(kLeaving);
            for (auto& g : st->gens) {
                const Sink* one = g.sink.get();
                const TimingsOut gt = timings_of(&one, 1, st->r.t_received_ns);
                if (st->r.endpoint == Endpoint::Chat) out += g.delta->error_chunk(e, gt, u);
                else out += sse_error(e);
            }
            if (st->r.shape == ApiShape::OpenAI) out += SSE_DONE;
            st->done_sent = true;
            self->record(st->r, st->gens, Finish::Cancelled);
            self->retire(st->gens);
            if (!st->released) { st->released = true; self->release(st->r.n_choices()); }
            return false;
        }

        const bool progress = self->pump(st->gens, st->r);
        size_t maxstop = 0;
        for (const auto& s : st->r.stop) maxstop = std::max(maxstop, s.size());

        for (auto& g : st->gens) {
            /* Prompt progress first, before the first token: one chunk per reported advance, as
             * llama-server sends one per prefill batch. */
            if (st->r.return_progress) {
                const int32_t done = g.sink->progress_processed();
                if (done > g.progress_sent) {
                    out += progress_chunk(st->r, g.index, *g.sink);
                    g.progress_sent = done;
                }
            }
            if (g.delta && g.sink->n_produced() > 0) out += g.delta->started();
            /* While the choice runs, hold back a tail that may still become a stop string
             * (stop_prefix_tail), or its start would already be on the wire when it is
             * recognised.
             *
             * Only while running: a closed choice has no more bytes coming, so its whole text is
             * the answer, including a trailing `\` or partial `\uXXXX` the escape rule would
             * otherwise hold back. */
            size_t safe = g.text.size();
            if (!g.closed) {
                if (maxstop > 1) safe -= stop_prefix_tail(g.text, g.emitted, st->r.stop, maxstop);
                safe = json_stable_prefix(std::string_view(g.text.data(), safe));
                if (safe <= g.emitted) continue;
            }

            /* Logprobs for the tokens whose text this chunk carries: entries ending inside it
             * while the choice runs; once closed, the rest that went out with the reply
             * (lp_before_cut). */
            size_t lp_n = 0, lp_off = 0;
            if (st->r.want_logprobs) {
                lp_off = g.lp_sent ? g.logprobs[g.lp_sent - 1].end : 0;
                if (g.closed)
                    lp_n = lp_before_cut(g.logprobs, g.lp_sent, g.stop_cut);
                else
                    while (g.lp_sent + lp_n < g.logprobs.size() &&
                           g.logprobs[g.lp_sent + lp_n].end <= safe) ++lp_n;
            }
            const LogprobEntry* lp_at = lp_n ? &g.logprobs[g.lp_sent] : nullptr;
            g.lp_sent += lp_n;

            /* llama.cpp's `timings_per_token`: this choice's timings so far on every chunk. */
            TimingsOut now;
            if (st->r.timings_per_token) {
                const Sink* one = g.sink.get();
                now = timings_of(&one, 1, st->r.t_received_ns);
                if (g.delta) g.delta->set_timings(now);
            }
            /* The ids since the last chunk (return_tokens), for the OpenAI shapes. The native
             * chunk below writes its own. */
            std::vector<int32_t> ids;
            if (st->r.return_tokens && st->r.shape != ApiShape::LlamaNative &&
                g.tokens.size() > g.tokens_sent) {
                ids.assign(g.tokens.begin() + (long)g.tokens_sent, g.tokens.end());
            }
            if (st->r.endpoint == Endpoint::Chat) {
                /* Only the new text: the reader keeps its place, so a reply costs linear time. */
                if (lp_n) g.delta->add_logprobs(logprobs_content(lp_at, lp_n));
                if (!ids.empty()) {
                    g.delta->add_token_ids(ids.data(), ids.size());
                    g.tokens_sent = g.tokens.size();
                }
                out += g.delta->push(std::string_view(g.text).substr(g.emitted, safe - g.emitted),
                                     g.closed);
            } else if (st->r.shape == ApiShape::LlamaNative) {
                /* llama-server's native chunk: the new text, the ids that made it, the counts. */
                if (safe > g.emitted || g.tokens.size() > g.tokens_sent || lp_n) {
                    json o;
                    o["index"] = g.index;
                    o["content"] = g.text.substr(g.emitted, safe - g.emitted);
                    o["tokens"] = std::vector<int32_t>(g.tokens.begin() + (long)g.tokens_sent,
                                                       g.tokens.end());
                    o["stop"] = false;
                    o["id_slot"] = -1;
                    o["tokens_predicted"] = g.sink->n_produced();
                    o["tokens_evaluated"] =
                        (int64_t)st->r.prompts[(size_t)g.prompt_index].tokens.size();
                    if (st->r.timings_per_token && now.valid) o["timings"] = timings_json(now);
                    if (lp_n)
                        o["completion_probabilities"] = json::parse(
                            "[" + logprobs_content(lp_at, lp_n) + "]");
                    out += sse_event(o.dump());
                    g.tokens_sent = g.tokens.size();
                }
            } else if (safe > g.emitted || lp_n) {
                /* Ids whose text is still held back (a possible stop string) wait for the chunk
                 * that carries it, or the final one. */
                out += text_chunk(st->r, g.index, g.text.substr(g.emitted, safe - g.emitted),
                                  nullptr, st->r.timings_per_token ? &now : nullptr,
                                  lp_n ? logprobs_legacy(lp_at, lp_n, lp_off) : std::string(),
                                  st->r.return_tokens ? &ids : nullptr);
                if (!ids.empty()) g.tokens_sent = g.tokens.size();
            }
            g.emitted = safe;
            /* Of the sent entries only the last is read again (for where the next one starts);
             * keeping all would hold ~1.7 KB per token at 20 alternatives for a long stream. */
            if (g.lp_sent > 1) {
                g.logprobs.erase(g.logprobs.begin(), g.logprobs.begin() + (long)(g.lp_sent - 1));
                g.lp_sent = 1;
            }
        }

        if (self->all_done(st->gens)) {
            const UsageOut u = usage_of(st->r, st->gens);
            Finish overall = Finish::Stop;
            bool any_failed = false;
            bool any_sent = false;
            for (auto& g : st->gens) {
                any_sent |= g.tokens_sent > 0;
                /* Each choice's own timings on its final chunk, as llama.cpp sends them, so they
                 * arrive even without a usage chunk. */
                const Sink* one = g.sink.get();
                const TimingsOut gt = timings_of(&one, 1, st->r.t_received_ns);
                /* The 200 headers are already sent, so a failed generation becomes an error event
                 * in the stream; a silent end would pass a truncated answer as complete. */
                ApiError e;
                const bool leaving_cancel = g.finish == Finish::Cancelled && self->stopping_.load();
                const bool failed = g.finish == Finish::Error || leaving_cancel;
                if (failed) {
                    any_failed = true;
                    e = g.finish == Finish::Error ? err_internal(engine_failure(*g.sink))
                                                  : err_overloaded(kLeaving);
                    overall = Finish::Error;
                }
                if (st->r.endpoint == Endpoint::Chat) {
                    if (auto* a = dynamic_cast<AnthropicStream*>(g.delta.get()))
                        a->set_stop_word(g.stop_word);
                    if (failed) {
                        out += g.delta->error_chunk(e, gt, u);
                    } else {
                        out += g.delta->final_chunk(g.finish, gt, u);
                        overall = outcome(overall, g.delta->adjusted_finish(g.finish));
                    }
                } else if (st->r.shape == ApiShape::LlamaNative) {
                    out += sse_event(json_dump(self->native_result(st->r, g, "")));
                    if (failed) out += sse_error(e);
                    overall = outcome(overall, failed ? Finish::Error : g.finish);
                } else {
                    /* The ids no earlier chunk carried (return_tokens). */
                    std::vector<int32_t> rest;
                    if (st->r.return_tokens && g.tokens.size() > g.tokens_sent)
                        rest.assign(g.tokens.begin() + (long)g.tokens_sent, g.tokens.end());
                    out += text_chunk(st->r, g.index, "",
                                      failed ? "error" : finish_reason_oai(g.finish), &gt,
                                      std::string(), st->r.return_tokens ? &rest : nullptr);
                    if (failed) out += sse_error(e);
                    overall = outcome(overall, failed ? Finish::Error : g.finish);
                }
            }
            /* The usage chunk (`stream_options.include_usage`, honoured on both endpoints).
             * After the final chunks and before [DONE], where OpenAI puts it, and once per
             * request: the `n` choices share one prompt and one total. Omit on zero-token chat
             * errors so no synthetic chat.completion.chunk trails the error event. */
            if (st->r.include_usage && st->r.shape == ApiShape::OpenAI &&
                !(st->r.endpoint == Endpoint::Chat && any_failed && !any_sent)) {
                const TimingsOut t = timings_of(st->gens, st->r.t_received_ns);
                out += st->r.endpoint == Endpoint::Chat ? chat_usage_chunk(st->r, u, t)
                                                        : text_usage_chunk(st->r, u, t);
            }

            /* Anthropic's stream ends with message_stop and the Responses API's with
             * response.completed, which final_chunk wrote; chat completions' with [DONE]. */
            if (st->r.shape == ApiShape::OpenAI) out += SSE_DONE;
            st->done_sent = true;
            self->record(st->r, st->gens, overall);
            self->retire(st->gens);
            self->metrics_.observe_http(200);
            if (!st->released) { st->released = true; self->release(st->r.n_choices()); }
            return false;
        }

        if (!progress && out.empty()) {
            /* Nothing to send: sleep on the first live sink. The wait is bounded so the
             * peer-closed check above runs a few times a second. */
            for (auto& g : st->gens) if (!g.closed) { g.sink->wait(); break; }
        }
        return true;
    };

    res.on_close = [self, st](bool ok) {
        if (!st->done_sent) {
            /* The peer went away or the write failed: cancel now so the blocks are freed. */
            self->cancel_all(st->gens, true);
            self->record(st->r, st->gens, Finish::Cancelled);
            self->retire(st->gens);
            RAD_DEBUG("server: stream %s abandoned by the client (write %s)",
                      st->r.id.c_str(), ok ? "ok" : "failed");
        }
        if (!st->released) { st->released = true; self->release(st->r.n_choices()); }
    };

    return res;
}

/* ------------------------------------------------------------------ native C++ TTC */

struct Server::TtcRunState {
    enum class Phase { Branches, TieBreak, Judge, Patch, Refine, Done };

    OaiRequest                       r;
    OaiRequest                       br;
    OaiRequest                       tbr;
    OaiRequest                       jr;
    OaiRequest                       pr;
    OaiRequest                       rr;
    TtcResolved                      tr;
    std::function<bool()>            peer_closed;
    Phase                            phase = Phase::Branches;
    bool                             opened = false;
    bool                             done_sent = false;
    bool                             released = false;
    int                              admitted_slots = 1;

    std::vector<Generation>          gens;
    std::vector<Generation>          tbgens;
    std::vector<Generation>          jgens;
    std::vector<Generation>          pgens;
    std::vector<Generation>          rgens;
    std::vector<TtcBranchSnapshot>   snaps;
    std::vector<bool>                snap_built;
    std::vector<TtcJudgeCandidate>   candidates;

    bool                             early_stopped = false;
    bool                             tiebreak_tried = false;
    TtcConsensusResult               early_cons;
    int                              cancelled_branches = 0;
    int                              winner_idx = 0;
    int                              judge_calls = 0;
    std::string                      strategy;
    std::string                      override_content; /* non-empty when Patch or Refine produced final text */
    UsageOut                         usage;
};

static std::string ttc_extract_branch_content(const OaiRequest& r, const std::string& raw_text) {
    if (!r.reply_parser) return raw_text;
    std::unique_ptr<IReplyReader> rd = r.reply_parser->open();
    rd->feed(raw_text, nullptr);
    rd->finish(nullptr);
    ParsedMessage pm = rd->message();
    return !pm.content.empty() ? std::move(pm.content) : raw_text;
}

template <class Gens>
static bool ttc_any_branch_has_tool_calls(const OaiRequest& r, const Gens& gens) {
    if (!r.parse_tools || !r.reply_parser) return false;
    for (const auto& g : gens) {
        if (g.finish == Finish::Error || g.finish == Finish::Cancelled || g.text.empty()) continue;
        std::unique_ptr<IReplyReader> rd = r.reply_parser->open();
        rd->feed(g.text, nullptr);
        rd->finish(nullptr);
        if (!rd->message().tool_calls.empty()) return true;
    }
    return false;
}

static std::string ttc_trim_str(std::string_view sv) {
    const size_t a = sv.find_first_not_of(" \t\r\n");
    if (a == std::string_view::npos) return {};
    const size_t b = sv.find_last_not_of(" \t\r\n");
    return std::string(sv.substr(a, b - a + 1));
}

static void ttc_accumulate_usage(UsageOut* dst, const UsageOut& src) {
    dst->prompt += src.prompt;
    dst->completion += src.completion;
    dst->cached += src.cached;
    if (dst->reasoning >= 0 && src.reasoning >= 0) dst->reasoning += src.reasoning;
}

static const char* ttc_mode_prefix(TtcMode m) {
    switch (m) {
        case TtcMode::Math:    return "math";
        case TtcMode::Patch:   return "patch";
        case TtcMode::Refine:  return "refine";
        default:               return "general";
    }
}

ChoiceOut Server::ttc_build_choice(const OaiRequest& r, const Generation& g) {
    ChoiceOut c;
    c.index = 0;
    c.finish = g.finish;
    c.stop_word = g.stop_word;
    if (r.want_logprobs) c.logprobs = kept_logprobs(g.logprobs, g.stop_cut);

    if (r.reply_parser) {
        std::unique_ptr<IReplyReader> rd = r.reply_parser->open();
        rd->feed(g.text, nullptr);
        rd->finish(nullptr);
        c.msg = rd->message();
        const bool complete = r.parse_tools && calls_complete(c.msg);
        if (complete && (c.finish == Finish::Stop || c.finish == Finish::StopString))
            c.finish = Finish::ToolCalls;
        if (c.msg.open_call) {
            c.msg.content = rd->content_with_open_call(g.text);
            c.msg.tool_calls.pop_back();
            c.msg.open_call = false;
        }
    } else {
        c.msg.content = g.text;
    }
    for (auto& tc : c.msg.tool_calls) if (tc.id.empty()) tc.id = random_id("call_");
    return c;
}

ChoiceOut Server::ttc_build_text_choice(const OaiRequest&, std::string text, Finish finish) {
    ChoiceOut c;
    c.index = 0;
    c.finish = finish;
    c.msg.content = std::move(text);
    return c;
}

int Server::ttc_pick_fallback_branch(const std::vector<TtcBranchSnapshot>& snaps,
                                     const std::vector<Generation>& gens) {
    for (size_t i = 0; i < gens.size(); ++i) {
        if (gens[i].finish != Finish::Error && gens[i].finish != Finish::Cancelled &&
            snaps[i].finished_stop && snaps[i].think_closed && !snaps[i].content.empty())
            return (int) i;
    }
    for (size_t i = 0; i < gens.size(); ++i) {
        if (gens[i].finish != Finish::Error && gens[i].finish != Finish::Cancelled &&
            snaps[i].finished_stop && !snaps[i].content.empty())
            return (int) i;
    }
    for (size_t i = 0; i < gens.size(); ++i) {
        if (gens[i].finish != Finish::Error && gens[i].finish != Finish::Cancelled &&
            !snaps[i].content.empty())
            return (int) i;
    }
    for (size_t i = 0; i < gens.size(); ++i) {
        if (gens[i].finish != Finish::Error && gens[i].finish != Finish::Cancelled)
            return (int) i;
    }
    for (size_t i = 0; i < gens.size(); ++i) {
        if (gens[i].finish != Finish::Error) return (int) i;
    }
    return 0;
}

std::vector<TtcJudgeCandidate> Server::ttc_collect_candidates(
    TtcMode mode, const std::vector<TtcBranchSnapshot>& snaps,
    const std::vector<Generation>& gens,
    const std::vector<int>* admitted_indices) {
    std::vector<TtcJudgeCandidate> out;
    if (mode == TtcMode::Math) {
        /* Deduplicate by normalized extracted answer, preferring finished_stop representatives. */
        std::map<std::string, size_t> seen;
        for (size_t i = 0; i < gens.size(); ++i) {
            if (gens[i].finish == Finish::Error || gens[i].finish == Finish::Cancelled) continue;
            if (snaps[i].extracted.empty()) continue;
            auto it = seen.find(snaps[i].extracted);
            if (it == seen.end()) {
                seen[snaps[i].extracted] = out.size();
                TtcJudgeCandidate c;
                c.branch_index = (int) i;
                c.answer_label = snaps[i].extracted;
                c.text = snaps[i].content;
                out.push_back(std::move(c));
            } else {
                const int prev = out[it->second].branch_index;
                if (!snaps[(size_t) prev].finished_stop && snaps[i].finished_stop) {
                    out[it->second].branch_index = (int) i;
                    out[it->second].text = snaps[i].content;
                }
            }
        }
        if (out.size() >= 2) return out;
        out.clear();
    }
    if (admitted_indices && !admitted_indices->empty()) {
        for (int idx : *admitted_indices) {
            if (idx < 0 || (size_t) idx >= gens.size()) continue;
            if (gens[(size_t) idx].finish == Finish::Error ||
                gens[(size_t) idx].finish == Finish::Cancelled) continue;
            if (snaps[(size_t) idx].content.empty()) continue;
            TtcJudgeCandidate c;
            c.branch_index = idx;
            c.answer_label = snaps[(size_t) idx].extracted;
            c.text = snaps[(size_t) idx].content;
            out.push_back(std::move(c));
        }
        if (!out.empty()) return out;
    }
    for (size_t i = 0; i < gens.size(); ++i) {
        if (gens[i].finish == Finish::Error || gens[i].finish == Finish::Cancelled) continue;
        if (snaps[i].content.empty()) continue;
        TtcJudgeCandidate c;
        c.branch_index = (int) i;
        c.answer_label = snaps[i].extracted;
        c.text = snaps[i].content;
        out.push_back(std::move(c));
    }
    return out;
}

bool Server::ttc_can_admit_tiebreak(const TtcResolved& tr, int current_n) const {
    if (current_n >= 16) return false;
    const int64_t eff_max = opt_.max_ttc_seqs > 0 ? opt_.max_ttc_seqs : opt_.max_seqs;
    const SchedMetrics sm = deps_.sched ? deps_.sched->metrics() : SchedMetrics{};
    TtcElasticInput ein;
    ein.requested_n      = current_n + 1;
    ein.elastic          = tr.elastic;
    ein.max_ttc_seqs     = eff_max;
    ein.active_seqs      = std::max<int64_t>(
        sm.running + sm.waiting,
        std::max<int64_t>(0, in_flight_.load(std::memory_order_relaxed) - current_n));
    ein.kv_tokens_used   = sm.kv_tokens_used;
    ein.kv_tokens_cached = sm.kv_tokens_cached;
    ein.kv_tokens_total  = sm.kv_tokens_total;
    return ttc_compute_elastic_n(ein) >= current_n + 1;
}

int Server::ttc_start_math_tiebreak(const OaiRequest& r, int seed_offset,
                                    OaiRequest* tb_req, std::vector<Generation>* tb_gens,
                                    ApiError* err) {
    *tb_req = r;
    tb_req->id = r.id + "-tiebreak";
    tb_req->n = 1;
    tb_req->stream = false;
    tb_req->ttc.internal = true;
    if (tb_req->sp.seed != 0)
        tb_req->sp.seed = tb_req->sp.seed + (uint64_t) seed_offset + 97ULL;
    return submit_all(*tb_req, tb_gens, err);
}

int Server::ttc_start_judge(const OaiRequest& r, TtcMode mode,
                            const std::vector<TtcJudgeCandidate>& candidates,
                            std::string_view route_name,
                            OaiRequest* judge_req, std::vector<Generation>* judge_gens,
                            ApiError* err) {
    const std::string prompt_text =
        ttc_build_judge_prompt(mode, r.ttc_user_prompt, candidates, route_name);
    const std::string critic_gbnf = ttc_build_critic_grammar((int) candidates.size());

    *judge_req = OaiRequest{};
    judge_req->endpoint = Endpoint::Chat;
    judge_req->model = opt_.model_id;
    judge_req->id = r.id + "-judge";
    judge_req->created = r.created;
    judge_req->shape = ApiShape::OpenAI;
    judge_req->n = 1;
    judge_req->stream = false;
    judge_req->ttc.internal = true;
    judge_req->peer = r.peer;
    judge_req->t_received_ns = r.t_received_ns;
    /* Stock base model for neutral judging (never collide with control_vector_variant). */
    const bool is_variant =
        !opt_.control_vector_variant.empty() && judge_req->model == opt_.control_vector_variant;
    judge_req->control_vector = is_variant ? -1 : 0;

    judge_req->sp = r.sp;
    judge_req->sp.temp = 0.0f;
    judge_req->sp.top_k = 1;
    judge_req->sp.top_p = 1.0f;
    judge_req->sp.min_p = 0.0f;
    judge_req->sp.grammar = critic_gbnf;
    judge_req->sp.grammar_program.reset();
    judge_req->sp.grammar_lazy = false;
    judge_req->sp.grammar_triggers.clear();
    judge_req->sp.grammar_prefix.clear();

    std::string rendered;
    std::vector<std::pair<size_t, size_t>> input_spans;
    if (deps_.chat) {
        json msgs = json::array({ json{ { "role", "user" }, { "content", prompt_text } } });
        ChatRenderOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = false;
        opt.grammar = critic_gbnf;
        opt.quiet = true;
        ChatRender render;
        std::string why;
        if (deps_.chat->apply(msgs, json::array(), opt, &render, &why) == RAD_OK &&
            !render.prompt.empty()) {
            rendered = std::move(render.prompt);
            input_spans = std::move(render.input_spans);
            judge_req->reply_parser = render.parser;
            judge_req->preserved_tokens = render.preserved_tokens;
            for (const auto& s : render.additional_stops) {
                if (std::find(judge_req->stop.begin(), judge_req->stop.end(), s) ==
                    judge_req->stop.end())
                    judge_req->stop.push_back(s);
            }
            if (!render.grammar.empty()) {
                judge_req->sp.grammar = render.grammar;
                judge_req->sp.grammar_lazy = render.grammar_lazy;
                judge_req->sp.grammar_triggers = render.grammar_triggers;
                judge_req->sp.grammar_prefix = render.generation_prompt;
            }
        }
    }
    if (rendered.empty()) rendered = prompt_text;

    if (deps_.grammar && !judge_req->sp.grammar.empty()) {
        std::string why;
        if (deps_.grammar->compile(judge_req->sp.grammar, &judge_req->sp.grammar_program, why) < 0) {
            /* Fall back to raw critic_gbnf if template-merged grammar failed to compile. */
            judge_req->sp.grammar = critic_gbnf;
            judge_req->sp.grammar_lazy = false;
            judge_req->sp.grammar_triggers.clear();
            judge_req->sp.grammar_prefix.clear();
            if (deps_.grammar->compile(critic_gbnf, &judge_req->sp.grammar_program, why) < 0) {
                judge_req->sp.grammar.clear();
                judge_req->sp.grammar_program.reset();
            }
        }
    }

    PromptInput pi;
    pi.text = rendered;
    pi.tokens = deps_.tok->encode_no_special_spans(rendered, false, input_spans);
    const ITokenizer::VocabInfo vi = deps_.tok->vocab_info();
    if (vi.add_bos && vi.bos >= 0 && (pi.tokens.empty() || pi.tokens.front() != vi.bos))
        pi.tokens.insert(pi.tokens.begin(), vi.bos);
    if (pi.tokens.empty()) {
        *err = err_internal("TTC judge prompt tokenised to nothing");
        return RAD_E_INVAL;
    }

    int64_t budget = judge_req->sp.grammar_program ? 32 : 1024;
    if (r.max_tokens > 0) budget = std::min<int64_t>(budget, std::max<int64_t>(32, r.max_tokens));
    if (opt_.max_ctx > 0) {
        const int64_t room = opt_.max_ctx - (int64_t) pi.tokens.size();
        if (room <= 0) {
            *err = err_bad("prompt", "TTC judge prompt exceeded context window");
            return RAD_E_FULL;
        }
        budget = std::min<int64_t>(budget, room);
    }
    judge_req->max_tokens = (int32_t) budget;
    judge_req->prompts.push_back(std::move(pi));

    return submit_all(*judge_req, judge_gens, err);
}

int Server::ttc_start_patch(const OaiRequest& r, std::string_view route_name,
                            std::string_view winner_text,
                            const std::vector<TtcJudgeCandidate>& competing,
                            int max_hunks, float max_delta,
                            OaiRequest* patch_req, std::vector<Generation>* patch_gens,
                            ApiError* err) {
    const std::string prompt_text = ttc_build_patch_prompt(
        r.ttc_user_prompt, route_name, winner_text, competing, opt_.max_ctx, max_hunks, max_delta);
    if (prompt_text.empty()) {
        *err = err_bad("prompt", "TTC patch prompt did not fit context window");
        return RAD_E_FULL;
    }

    *patch_req = OaiRequest{};
    patch_req->endpoint = Endpoint::Chat;
    patch_req->model = opt_.model_id;
    patch_req->id = r.id + "-patch";
    patch_req->created = r.created;
    patch_req->shape = ApiShape::OpenAI;
    patch_req->n = 1;
    patch_req->stream = false;
    patch_req->ttc.internal = true;
    patch_req->peer = r.peer;
    patch_req->t_received_ns = r.t_received_ns;
    const bool is_variant =
        !opt_.control_vector_variant.empty() && patch_req->model == opt_.control_vector_variant;
    patch_req->control_vector = is_variant ? -1 : 0;

    patch_req->sp = r.sp;
    patch_req->sp.temp = std::min(r.sp.temp, 0.2f);
    patch_req->sp.grammar.clear();
    patch_req->sp.grammar_program.reset();
    patch_req->sp.grammar_lazy = false;
    patch_req->sp.grammar_triggers.clear();
    patch_req->sp.grammar_prefix.clear();

    std::string rendered;
    std::vector<std::pair<size_t, size_t>> input_spans;
    if (deps_.chat) {
        json msgs = json::array({ json{ { "role", "user" }, { "content", prompt_text } } });
        ChatRenderOptions opt;
        opt.add_generation_prompt = true;
        opt.quiet = true;
        ChatRender render;
        std::string why;
        if (deps_.chat->apply(msgs, json::array(), opt, &render, &why) == RAD_OK &&
            !render.prompt.empty()) {
            rendered = std::move(render.prompt);
            input_spans = std::move(render.input_spans);
            patch_req->reply_parser = render.parser;
            patch_req->preserved_tokens = render.preserved_tokens;
            for (const auto& s : render.additional_stops) {
                if (std::find(patch_req->stop.begin(), patch_req->stop.end(), s) ==
                    patch_req->stop.end())
                    patch_req->stop.push_back(s);
            }
            if (render.think_starts_open && !render.think_close.empty())
                patch_req->stops_after = render.think_close;
        }
    }
    if (rendered.empty()) rendered = prompt_text;

    PromptInput pi;
    pi.text = rendered;
    pi.tokens = deps_.tok->encode_no_special_spans(rendered, false, input_spans);
    const ITokenizer::VocabInfo vi = deps_.tok->vocab_info();
    if (vi.add_bos && vi.bos >= 0 && (pi.tokens.empty() || pi.tokens.front() != vi.bos))
        pi.tokens.insert(pi.tokens.begin(), vi.bos);
    if (pi.tokens.empty()) {
        *err = err_internal("TTC patch prompt tokenised to nothing");
        return RAD_E_INVAL;
    }

    const int64_t est_win_tok = std::max<int64_t>(256, ((int64_t) winner_text.size() / 3) * 5 / 4);
    int64_t budget = est_win_tok;
    if (r.max_tokens > 0) budget = std::min<int64_t>(std::max<int64_t>(256, r.max_tokens), budget);
    if (opt_.max_ctx > 0) {
        const int64_t room = opt_.max_ctx - (int64_t) pi.tokens.size();
        if (room < 64) {
            *err = err_bad("prompt", "TTC patch prompt exceeded context window");
            return RAD_E_FULL;
        }
        budget = std::min<int64_t>(budget, room);
    }
    patch_req->max_tokens = (int32_t) budget;
    patch_req->prompts.push_back(std::move(pi));

    return submit_all(*patch_req, patch_gens, err);
}

int Server::ttc_start_refine(const OaiRequest& r, std::string_view route_name,
                             const std::vector<TtcJudgeCandidate>& drafts,
                             OaiRequest* refine_req, std::vector<Generation>* refine_gens,
                             ApiError* err) {
    const std::string prompt_text =
        ttc_build_refine_prompt(r.ttc_user_prompt, route_name, drafts, opt_.max_ctx);
    if (prompt_text.empty()) {
        *err = err_bad("prompt", "TTC refine prompt did not fit context window");
        return RAD_E_FULL;
    }

    *refine_req = OaiRequest{};
    refine_req->endpoint = Endpoint::Chat;
    refine_req->model = opt_.model_id;
    refine_req->id = r.id + "-refine";
    refine_req->created = r.created;
    refine_req->shape = ApiShape::OpenAI;
    refine_req->n = 1;
    refine_req->stream = false;
    refine_req->ttc.internal = true;
    refine_req->peer = r.peer;
    refine_req->t_received_ns = r.t_received_ns;
    const bool is_variant =
        !opt_.control_vector_variant.empty() && refine_req->model == opt_.control_vector_variant;
    refine_req->control_vector = is_variant ? -1 : 0;

    /* Preserve user's structured-output grammar and use low temperature for crisp synthesis. */
    refine_req->sp = r.sp;
    refine_req->sp.temp = std::min(r.sp.temp, 0.3f);

    std::string rendered;
    std::vector<std::pair<size_t, size_t>> input_spans;
    if (deps_.chat) {
        json msgs = json::array({ json{ { "role", "user" }, { "content", prompt_text } } });
        ChatRenderOptions opt;
        opt.add_generation_prompt = true;
        opt.grammar = r.sp.grammar;
        opt.quiet = true;
        ChatRender render;
        std::string why;
        if (deps_.chat->apply(msgs, json::array(), opt, &render, &why) == RAD_OK &&
            !render.prompt.empty()) {
            rendered = std::move(render.prompt);
            input_spans = std::move(render.input_spans);
            refine_req->reply_parser = render.parser;
            refine_req->preserved_tokens = render.preserved_tokens;
            for (const auto& s : render.additional_stops) {
                if (std::find(refine_req->stop.begin(), refine_req->stop.end(), s) ==
                    refine_req->stop.end())
                    refine_req->stop.push_back(s);
            }
            if (render.think_starts_open && !render.think_close.empty())
                refine_req->stops_after = render.think_close;
            if (!render.grammar.empty()) {
                refine_req->sp.grammar = render.grammar;
                refine_req->sp.grammar_lazy = render.grammar_lazy;
                refine_req->sp.grammar_triggers = render.grammar_triggers;
                refine_req->sp.grammar_prefix = render.generation_prompt;
                if (deps_.grammar) {
                    std::string gwhy;
                    if (deps_.grammar->compile(refine_req->sp.grammar,
                                               &refine_req->sp.grammar_program, gwhy) < 0) {
                        refine_req->sp.grammar_program = r.sp.grammar_program;
                    }
                }
            }
        }
    }
    if (rendered.empty()) rendered = prompt_text;

    PromptInput pi;
    pi.text = rendered;
    pi.tokens = deps_.tok->encode_no_special_spans(rendered, false, input_spans);
    const ITokenizer::VocabInfo vi = deps_.tok->vocab_info();
    if (vi.add_bos && vi.bos >= 0 && (pi.tokens.empty() || pi.tokens.front() != vi.bos))
        pi.tokens.insert(pi.tokens.begin(), vi.bos);
    if (pi.tokens.empty()) {
        *err = err_internal("TTC refine prompt tokenised to nothing");
        return RAD_E_INVAL;
    }

    int64_t budget = r.max_tokens > 0 ? r.max_tokens : opt_.default_max_tokens;
    if (budget <= 0) budget = 2048;
    if (opt_.max_ctx > 0) {
        const int64_t room = opt_.max_ctx - (int64_t) pi.tokens.size();
        if (room < 64) {
            *err = err_bad("prompt", "TTC refine prompt exceeded context window");
            return RAD_E_FULL;
        }
        budget = std::min<int64_t>(budget, room);
    }
    refine_req->max_tokens = (int32_t) budget;
    refine_req->prompts.push_back(std::move(pi));

    return submit_all(*refine_req, refine_gens, err);
}

static bool ttc_cast_route_matches(const std::vector<std::string>& allow, const char* route_name) {
    if (!route_name || !*route_name) return false;
    const std::string_view rn(route_name);
    for (const std::string& a : allow) {
        if (a.size() != rn.size()) continue;
        bool eq = true;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::tolower((unsigned char)a[i]) != std::tolower((unsigned char)rn[i])) {
                eq = false;
                break;
            }
        }
        if (eq) return true;
    }
    return false;
}

HttpResponse Server::ttc_blocking_completion(const HttpRequest& req, OaiRequest& r,
                                             TtcResolved tr) {
    r.t_received_ns = req.t_received_ns;

    OaiRequest br = r;
    br.n = tr.effective_n;
    br.stream = false;
    br.ttc.internal = true;

    int admitted_slots = tr.effective_n;
    bool bypassed_by_cast = false;
    std::string bypass_strategy;

    std::vector<Generation> gens;
    ApiError err;
    const bool gate_by_cast = !opt_.ttc.cast_routes.empty() && !r.ttc.n.has_value();
    if (gate_by_cast) {
        OaiRequest br0 = br;
        br0.n = 1;
        if (submit_all(br0, &gens, &err) < 0) {
            retire(gens);
            release(admitted_slots);
            return error_response(err, req.peer, r.shape);
        }
        while (gens[0].sink->cast_route() == -2 &&
               gens[0].sink->n_produced() == 0 &&
               !gens[0].sink->done()) {
            pump(gens, br0);
            if (auto no = abandoned(req, gens, admitted_slots, r.shape, &br0)) return *no;
            if (gens[0].sink->cast_route() == -2 &&
                gens[0].sink->n_produced() == 0 &&
                !gens[0].sink->done()) {
                gens[0].sink->wait();
            }
        }
        const int32_t rid = gens[0].sink->cast_route();
        const char* rname = gens[0].sink->cast_route_name();
        if (rid >= -1) tr.route_id = rid;
        if (rname && *rname) tr.route_name = rname;
        const TtcMode rm = ttc_resolve_route_mode(
            tr.auto_requested ? TtcMode::Auto : tr.mode,
            opt_.ttc.route_mode, tr.route_id, tr.route_name, r.ttc_user_prompt);
        if (rm == TtcMode::Off) {
            bypassed_by_cast = true;
            bypass_strategy = "route_mode_off";
            tr.effective_n = 1;
            br.n = 1;
            if (admitted_slots > 1) {
                release(admitted_slots - 1);
                admitted_slots = 1;
            }
        } else if (ttc_cast_route_matches(opt_.ttc.cast_routes, rname)) {
            tr.mode = rm;
            if (tr.effective_n > 1) {
                OaiRequest br_sib = br;
                br_sib.n = tr.effective_n - 1;
                br_sib.sp.seed = br.sp.seed + 1;
                if (submit_all(br_sib, &gens, &err) < 0) {
                    cancel_all(gens, false);
                    retire(gens);
                    release(admitted_slots);
                    return error_response(err, req.peer, r.shape);
                }
            }
        } else {
            bypassed_by_cast = true;
            bypass_strategy = "bypass:cast_route";
            tr.effective_n = 1;
            br.n = 1;
            if (admitted_slots > 1) {
                release(admitted_slots - 1);
                admitted_slots = 1;
            }
        }
    } else {
        if (submit_all(br, &gens, &err) < 0) {
            retire(gens);
            release(admitted_slots);
            return error_response(err, req.peer, r.shape);
        }
    }

    std::vector<TtcBranchSnapshot> snaps((size_t) tr.effective_n);
    for (int i = 0; i < tr.effective_n; ++i) snaps[(size_t) i].index = i;
    std::vector<bool> snap_built((size_t) tr.effective_n, false);
    bool early_stopped = false;
    TtcConsensusResult early_cons;
    int cancelled_branches = 0;

    auto maybe_upgrade_route = [&]() {
        if (bypassed_by_cast || tr.route_id >= 0 || gens.empty() || !gens[0].sink) return;
        const int32_t rid = gens[0].sink->cast_route();
        if (rid < 0) return;
        tr.route_id = rid;
        const char* rname = gens[0].sink->cast_route_name();
        if (rname && *rname) tr.route_name = rname;
        if (!tr.auto_requested) return;
        const TtcMode rm = ttc_resolve_route_mode(
            TtcMode::Auto, opt_.ttc.route_mode, rid, tr.route_name, r.ttc_user_prompt);
        if (rm != TtcMode::Off) tr.mode = rm;
        if (tr.mode == TtcMode::Math) {
            for (auto& s : snaps) {
                if (s.closed && !s.content.empty() && s.extracted.empty())
                    s.extracted = ttc_normalize_math_answer(ttc_extract_math_answer(s.content));
            }
        }
    };

    for (;;) {
        pump(gens, br);
        maybe_upgrade_route();

        bool newly_closed = false;
        for (int i = 0; i < (int) gens.size(); ++i) {
            if (!gens[(size_t) i].closed || snap_built[(size_t) i]) continue;
            snap_built[(size_t) i] = true;
            newly_closed = true;
            auto& s = snaps[(size_t) i];
            s.closed = true;
            s.finished_stop = (gens[(size_t) i].finish == Finish::Stop ||
                               gens[(size_t) i].finish == Finish::StopString);
            if (gens[(size_t) i].finish != Finish::Error &&
                gens[(size_t) i].finish != Finish::Cancelled) {
                s.think_closed = ttc_has_closed_think(gens[(size_t) i].text);
                s.content = ttc_extract_branch_content(r, gens[(size_t) i].text);
                if (tr.mode == TtcMode::Math)
                    s.extracted = ttc_normalize_math_answer(ttc_extract_math_answer(s.content));
            }
        }

        if (!bypassed_by_cast && newly_closed && tr.mode == TtcMode::Math && tr.early_cancel && !early_stopped) {
            const TtcConsensusResult cons = ttc_check_math_majority(snaps, tr.effective_n);
            if (cons.has_majority) {
                early_stopped = true;
                early_cons = cons;
                for (auto& g : gens) {
                    if (g.closed) continue;
                    g.sink->request_cancel();
                    deps_.sched->cancel(g.id);
                    g.closed = true;
                    g.finish = Finish::Cancelled;
                    ++cancelled_branches;
                }
                break;
            }
        }

        if (all_done(gens)) break;
        if (auto no = abandoned(req, gens, admitted_slots, r.shape, &br)) return *no;
        for (auto& g : gens) if (!g.closed) { g.sink->wait(); break; }
    }

    maybe_upgrade_route();
    if (tr.route_name.empty() && !gens.empty() && gens[0].sink) {
        const char* rname = gens[0].sink->cast_route_name();
        if (rname && *rname) tr.route_name = rname;
    }

    /* Fail cleanly only if every branch suffered an engine error. */
    bool any_ok = false;
    std::string first_err;
    for (const auto& g : gens) {
        if (g.finish == Finish::Error) {
            if (first_err.empty()) first_err = engine_failure(*g.sink);
        } else if (g.finish != Finish::Cancelled) {
            any_ok = true;
        }
    }
    if (!any_ok) {
        retire(gens);
        release(admitted_slots);
        record(br, gens, Finish::Error);
        return error_response(
            err_internal(first_err.empty() ? "all TTC branches failed" : first_err),
            req.peer, r.shape);
    }

    UsageOut usage = usage_of(br, gens);
    int winner_idx = 0;
    int judge_calls = 0;
    std::string strategy;
    std::string override_content;

    /* Helper: pump a single auxiliary internal stage (tiebreak / judge / patch / refine). */
    auto run_aux = [&](const OaiRequest& aux_req, std::vector<Generation>& aux_gens,
                       HttpResponse* abort_out) -> bool {
        for (;;) {
            pump(aux_gens, aux_req);
            if (all_done(aux_gens)) return true;
            if (req.peer_gone() || stopping_.load()) {
                const bool gone = req.peer_gone();
                cancel_all(aux_gens, gone);
                retire(aux_gens);
                retire(gens);
                release(admitted_slots);
                record(br, gens, Finish::Cancelled);
                *abort_out = gone ? HttpResponse::text(499, "client closed request\n")
                                  : error_response(err_overloaded(kLeaving), req.peer, r.shape);
                return false;
            }
            for (auto& g : aux_gens) if (!g.closed) { g.sink->wait(); break; }
        }
    };

    if (bypassed_by_cast) {
        winner_idx = 0;
        strategy = bypass_strategy.empty() ? "bypass:cast_route" : bypass_strategy;
    } else if (tr.mode == TtcMode::Math) {
        /* ---- Mode 1: Math (Majority + Exact-Tie Shared-KV Tie-Breaker + Verification Judge) ---- */
        if (early_stopped) {
            winner_idx = early_cons.winner_index;
            strategy = "math_majority";
        } else {
            const TtcConsensusResult cons = ttc_check_math_majority(snaps, tr.effective_n);
            if (cons.has_majority) {
                winner_idx = cons.winner_index;
                strategy = "math_majority";
            }
        }

        /* Exact tie -> spawn +1 branch from the shared prompt KV before invoking the judge. */
        if (strategy.empty() &&
            ttc_should_spawn_math_tiebreak(snaps, tr.effective_n) &&
            ttc_can_admit_tiebreak(tr, tr.effective_n)) {
            if (auto no = admit(1, req.peer, r.shape, "ttc.tiebreak")) {
                (void) no;
            } else {
                ++admitted_slots;
                OaiRequest tbr;
                std::vector<Generation> tbgens;
                ApiError tberr;
                if (ttc_start_math_tiebreak(r, tr.effective_n, &tbr, &tbgens, &tberr) == RAD_OK &&
                    !tbgens.empty()) {
                    HttpResponse abort_res;
                    if (!run_aux(tbr, tbgens, &abort_res)) return abort_res;

                    ttc_accumulate_usage(&usage, usage_of(tbr, tbgens));
                    TtcBranchSnapshot tbs;
                    tbs.index = (int) gens.size();
                    tbs.closed = true;
                    tbs.finished_stop = (tbgens[0].finish == Finish::Stop ||
                                         tbgens[0].finish == Finish::StopString);
                    if (tbgens[0].finish != Finish::Error &&
                        tbgens[0].finish != Finish::Cancelled) {
                        tbs.think_closed = ttc_has_closed_think(tbgens[0].text);
                        tbs.content = ttc_extract_branch_content(r, tbgens[0].text);
                        tbs.extracted = ttc_normalize_math_answer(ttc_extract_math_answer(tbs.content));
                    }
                    tbgens[0].index = (int) gens.size();
                    gens.push_back(std::move(tbgens[0]));
                    snaps.push_back(std::move(tbs));
                    ++tr.effective_n;

                    const TtcConsensusResult tb_cons = ttc_check_math_majority(snaps, tr.effective_n);
                    if (tb_cons.has_majority) {
                        winner_idx = tb_cons.winner_index;
                        strategy = "math_tiebreak_branch";
                    }
                } else {
                    retire(tbgens);
                    release(1);
                    --admitted_slots;
                }
            }
        }

        if (strategy.empty()) {
            const std::vector<TtcJudgeCandidate> candidates =
                ttc_collect_candidates(TtcMode::Math, snaps, gens);
            if (candidates.size() <= 1) {
                winner_idx = candidates.empty() ? ttc_pick_fallback_branch(snaps, gens)
                                                : candidates[0].branch_index;
                strategy = "math_single";
            } else {
                OaiRequest jr;
                std::vector<Generation> jgens;
                ApiError jerr;
                if (ttc_start_judge(r, TtcMode::Math, candidates, tr.route_name, &jr, &jgens, &jerr) == RAD_OK) {
                    ++judge_calls;
                    HttpResponse abort_res;
                    if (!run_aux(jr, jgens, &abort_res)) return abort_res;
                    ttc_accumulate_usage(&usage, usage_of(jr, jgens));

                    int picked = -1;
                    if (!jgens.empty() && jgens[0].finish != Finish::Error &&
                        jgens[0].finish != Finish::Cancelled) {
                        const std::string jcontent = ttc_extract_branch_content(jr, jgens[0].text);
                        picked = ttc_parse_judge_winner(jcontent, (int) candidates.size());
                    }
                    retire(jgens);

                    if (picked >= 0 && picked < (int) candidates.size()) {
                        winner_idx = candidates[(size_t) picked].branch_index;
                        strategy = "math_judge";
                    } else {
                        winner_idx = candidates[0].branch_index;
                        strategy = "math_judge_fallback";
                    }
                } else {
                    retire(jgens);
                    winner_idx = candidates[0].branch_index;
                    strategy = "math_fallback";
                }
            }
        }
    } else {
        /* ---- Non-Math Modes (General / Patch / Refine): Agreement Gate FIRST ---- */
        /* Preserve exact tool-call syntax: if any branch emitted tool calls under Refine
         * or Patch, fall back to General judge (pick best branch verbatim) instead of
         * prose synthesis or Search/Replace patching. */
        if ((tr.mode == TtcMode::Refine || tr.mode == TtcMode::Patch) &&
            ttc_any_branch_has_tool_calls(r, gens)) {
            tr.mode = TtcMode::General;
        }
        const TtcAgreementResult ag = ttc_check_draft_agreement(snaps, tr.route_name);
        if (ag.all_agree && ag.winner_index >= 0) {
            winner_idx = ag.winner_index;
            strategy = std::string(ttc_mode_prefix(tr.mode)) +
                       (ag.valid_count <= 1 ? "_single" : "_agree_fast");
        } else {
            const std::vector<TtcJudgeCandidate> candidates =
                ttc_collect_candidates(tr.mode, snaps, gens, &ag.valid_indices);
            if (candidates.size() <= 1) {
                winner_idx = candidates.empty() ? ttc_pick_fallback_branch(snaps, gens)
                                                : candidates[0].branch_index;
                strategy = std::string(ttc_mode_prefix(tr.mode)) + "_single";
            } else if (tr.mode == TtcMode::Refine) {
                /* 1-shot context-aware union synthesizer with fail-safe fallback to best draft. */
                winner_idx = candidates[0].branch_index;
                OaiRequest rr;
                std::vector<Generation> rgens;
                ApiError rerr;
                if (ttc_start_refine(r, tr.route_name, candidates, &rr, &rgens, &rerr) == RAD_OK) {
                    ++judge_calls;
                    HttpResponse abort_res;
                    if (!run_aux(rr, rgens, &abort_res)) return abort_res;
                    ttc_accumulate_usage(&usage, usage_of(rr, rgens));

                    bool accepted = false;
                    if (!rgens.empty() &&
                        (rgens[0].finish == Finish::Stop || rgens[0].finish == Finish::StopString)) {
                        const std::string rraw = ttc_extract_branch_content(rr, rgens[0].text);
                        const std::string rclean = ttc_trim_str(ttc_strip_think(rraw));
                        if (!rclean.empty() && !ttc_has_meta_leak(rclean)) {
                            override_content = rclean;
                            accepted = true;
                        }
                    }
                    retire(rgens);
                    strategy = accepted ? "refine_union" : "refine_fallback_winner";
                } else {
                    retire(rgens);
                    strategy = "refine_fallback_winner";
                }
            } else {
                /* General (Pick-only) OR Patch (Pick + Bounded Targeted Search/Replace Patch). */
                OaiRequest jr;
                std::vector<Generation> jgens;
                ApiError jerr;
                int picked = -1;
                if (ttc_start_judge(r, tr.mode, candidates, tr.route_name, &jr, &jgens, &jerr) == RAD_OK) {
                    ++judge_calls;
                    HttpResponse abort_res;
                    if (!run_aux(jr, jgens, &abort_res)) return abort_res;
                    ttc_accumulate_usage(&usage, usage_of(jr, jgens));

                    if (!jgens.empty() && jgens[0].finish != Finish::Error &&
                        jgens[0].finish != Finish::Cancelled) {
                        const std::string jcontent = ttc_extract_branch_content(jr, jgens[0].text);
                        picked = ttc_parse_judge_winner(jcontent, (int) candidates.size());
                    }
                    retire(jgens);
                } else {
                    retire(jgens);
                }

                const int win_pos = (picked >= 0 && picked < (int) candidates.size()) ? picked : 0;
                winner_idx = candidates[(size_t) win_pos].branch_index;

                if (tr.mode == TtcMode::General) {
                    if (picked >= 0 && picked < (int) candidates.size())
                        strategy = "general_judge";
                    else if (judge_calls > 0)
                        strategy = "general_judge_fallback";
                    else
                        strategy = "general_fallback";
                } else {
                    /* Patch Stage: run bounded Search/Replace patcher over selected winner. */
                    std::vector<TtcJudgeCandidate> competing;
                    for (size_t i = 0; i < candidates.size(); ++i) {
                        if ((int) i != win_pos) competing.push_back(candidates[i]);
                    }
                    OaiRequest pr;
                    std::vector<Generation> pgens;
                    ApiError perr;
                    if (ttc_start_patch(r, tr.route_name, candidates[(size_t) win_pos].text,
                                        competing, tr.patch_max_hunks, tr.patch_max_delta,
                                        &pr, &pgens, &perr) == RAD_OK) {
                        ++judge_calls;
                        HttpResponse abort_res;
                        if (!run_aux(pr, pgens, &abort_res)) return abort_res;
                        ttc_accumulate_usage(&usage, usage_of(pr, pgens));

                        if (!pgens.empty() &&
                            (pgens[0].finish == Finish::Stop || pgens[0].finish == Finish::StopString)) {
                            const std::string praw = ttc_extract_branch_content(pr, pgens[0].text);
                            TtcPatchOptions popt;
                            popt.max_hunks = tr.patch_max_hunks;
                            popt.max_delta_ratio = tr.patch_max_delta;
                            popt.check_code_balance = (tr.route_name == "code_tech");
                            const TtcPatchResult pres = ttc_apply_patch_hunks(
                                candidates[(size_t) win_pos].text, praw, popt);
                            if (pres.ok && pres.no_change) {
                                strategy = "patch_no_change";
                            } else if (pres.ok && pres.hunks_applied > 0) {
                                override_content = pres.patched_text;
                                strategy = "patch_applied";
                            } else {
                                strategy = "patch_fallback_winner";
                            }
                        } else {
                            strategy = "patch_fallback_winner";
                        }
                        retire(pgens);
                    } else {
                        retire(pgens);
                        strategy = "patch_fallback_winner";
                    }
                }
            }
        }
    }

    if (winner_idx < 0 || winner_idx >= (int) gens.size()) winner_idx = 0;
    ChoiceOut winner = !override_content.empty()
                           ? ttc_build_text_choice(r, std::move(override_content), Finish::Stop)
                           : ttc_build_choice(r, gens[(size_t) winner_idx]);
    const TimingsOut timings = timings_of(gens, r.t_received_ns);
    record(br, gens, winner.finish);
    retire(gens);
    release(admitted_slots);

    std::vector<ChoiceOut> choices;
    choices.push_back(std::move(winner));
    std::string body = r.shape == ApiShape::Anthropic
                           ? anthropic_message_body(r, choices.front(), usage)
                       : r.shape == ApiShape::Responses
                           ? responses_body(r, choices.front(), usage)
                           : chat_completion_body(r, choices, usage, timings);
    metrics_.observe_http(200);
    HttpResponse res = HttpResponse::json_body(200, std::move(body));
    res.set_header("X-TTC-Effective-N", std::to_string(tr.effective_n));
    res.set_header("X-TTC-Strategy", strategy);
    if (!tr.route_name.empty()) res.set_header("X-TTC-Cast-Route", tr.route_name);
    res.set_header("X-TTC-Cancelled", std::to_string(cancelled_branches));
    res.set_header("X-TTC-Winner", std::to_string(winner_idx));
    res.set_header("X-TTC-Judge-Calls", std::to_string(judge_calls));
    return res;
}

HttpResponse Server::ttc_streaming_completion(const HttpRequest& req, OaiRequest& r,
                                              TtcResolved tr) {
    r.t_received_ns = req.t_received_ns;

    auto st = std::make_shared<TtcRunState>();
    st->r = r;
    st->br = r;
    st->br.n = tr.effective_n;
    st->br.stream = false;
    st->br.ttc.internal = true;
    st->tr = tr;
    st->admitted_slots = tr.effective_n;
    st->peer_closed = req.closed;
    st->snaps.resize((size_t) tr.effective_n);
    for (int i = 0; i < tr.effective_n; ++i) st->snaps[(size_t) i].index = i;
    st->snap_built.assign((size_t) tr.effective_n, false);

    ApiError err;
    const bool gate_by_cast = !opt_.ttc.cast_routes.empty() && !r.ttc.n.has_value();
    if (gate_by_cast) {
        OaiRequest br0 = st->br;
        br0.n = 1;
        if (submit_all(br0, &st->gens, &err) < 0) {
            retire(st->gens);
            release(st->admitted_slots);
            return error_response(err, req.peer, r.shape);
        }
        while (st->gens[0].sink->cast_route() == -2 &&
               st->gens[0].sink->n_produced() == 0 &&
               !st->gens[0].sink->done()) {
            pump(st->gens, br0);
            if (auto no = abandoned(req, st->gens, st->admitted_slots, r.shape, &br0)) return *no;
            if (st->gens[0].sink->cast_route() == -2 &&
                st->gens[0].sink->n_produced() == 0 &&
                !st->gens[0].sink->done()) {
                st->gens[0].sink->wait();
            }
        }
        const int32_t rid = st->gens[0].sink->cast_route();
        const char* rname = st->gens[0].sink->cast_route_name();
        if (rid >= -1) st->tr.route_id = rid;
        if (rname && *rname) st->tr.route_name = rname;
        const TtcMode rm = ttc_resolve_route_mode(
            st->tr.auto_requested ? TtcMode::Auto : st->tr.mode,
            opt_.ttc.route_mode, st->tr.route_id, st->tr.route_name, r.ttc_user_prompt);
        if (rm == TtcMode::Off) {
            if (st->admitted_slots > 1) {
                release(st->admitted_slots - 1);
                st->admitted_slots = 1;
            }
            st->tr.effective_n = 1;
            st->br.n = 1;
            st->snaps.resize(1);
            st->snap_built.assign(1, false);
            st->strategy = "route_mode_off";
        } else if (ttc_cast_route_matches(opt_.ttc.cast_routes, rname)) {
            st->tr.mode = rm;
            if (st->tr.effective_n > 1) {
                OaiRequest br_sib = st->br;
                br_sib.n = st->tr.effective_n - 1;
                br_sib.sp.seed = st->br.sp.seed + 1;
                if (submit_all(br_sib, &st->gens, &err) < 0) {
                    cancel_all(st->gens, false);
                    retire(st->gens);
                    release(st->admitted_slots);
                    return error_response(err, req.peer, r.shape);
                }
            }
        } else {
            if (st->admitted_slots > 1) {
                release(st->admitted_slots - 1);
                st->admitted_slots = 1;
            }
            st->tr.effective_n = 1;
            st->br.n = 1;
            st->snaps.resize(1);
            st->snap_built.assign(1, false);
            st->strategy = "bypass:cast_route";
        }
    } else {
        if (submit_all(st->br, &st->gens, &err) < 0) {
            retire(st->gens);
            release(st->admitted_slots);
            return error_response(err, req.peer, r.shape);
        }
    }

    HttpResponse res;
    res.status = 200;
    res.content_type = "text/event-stream; charset=utf-8";
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("X-TTC-Effective-N", std::to_string(st->tr.effective_n));
    res.set_header("X-TTC-Strategy",
                   !st->strategy.empty()
                       ? st->strategy
                       : (std::string(ttc_mode_prefix(st->tr.mode)) + "_streaming"));
    if (!st->tr.route_name.empty()) res.set_header("X-TTC-Cast-Route", st->tr.route_name);

    Server* self = this;

    auto emit_winner_stream = [self, st](std::string& out) {
        if (st->winner_idx < 0 || st->winner_idx >= (int) st->gens.size()) st->winner_idx = 0;
        const Generation& wg = st->gens[(size_t) st->winner_idx];
        const Sink* one = wg.sink.get();
        const TimingsOut gt = timings_of(&one, 1, st->r.t_received_ns);
        const TimingsOut all_t = timings_of(st->gens, st->r.t_received_ns);

        out += ": ttc-meta effective_n=" + std::to_string(st->tr.effective_n) +
               " strategy=" + st->strategy +
               (st->tr.route_name.empty() ? std::string() : (" route=" + st->tr.route_name)) +
               " winner=" + std::to_string(st->winner_idx) +
               " cancelled=" + std::to_string(st->cancelled_branches) +
               " judge_calls=" + std::to_string(st->judge_calls) + "\n\n";

        const bool use_override = !st->override_content.empty();
        std::unique_ptr<ReplyStream> rs(
            st->r.shape == ApiShape::Anthropic
                ? (ReplyStream*) new AnthropicStream(st->r, 0, use_override ? nullptr : st->r.reply_parser.get())
            : st->r.shape == ApiShape::Responses
                ? (ReplyStream*) new ResponsesStream(st->r, 0, use_override ? nullptr : st->r.reply_parser.get())
                : (ReplyStream*) new ChatDeltaStream(st->r, 0, use_override ? nullptr : st->r.reply_parser.get()));

        out += rs->first_chunk();
        out += rs->started();
        if (!use_override && st->r.want_logprobs && !wg.logprobs.empty()) {
            const std::vector<LogprobEntry> kept = kept_logprobs(wg.logprobs, wg.stop_cut);
            if (!kept.empty()) rs->add_logprobs(logprobs_content(kept.data(), kept.size()));
        }
        out += rs->push(use_override ? st->override_content : wg.text, /*is_final=*/true);

        Finish overall = use_override ? Finish::Stop : wg.finish;
        if (!use_override) {
            if (auto* a = dynamic_cast<AnthropicStream*>(rs.get())) a->set_stop_word(wg.stop_word);
        }
        if (!use_override && wg.finish == Finish::Error) {
            const ApiError e = err_internal(engine_failure(*wg.sink));
            out += rs->error_chunk(e, gt, st->usage);
            overall = Finish::Error;
        } else {
            out += rs->final_chunk(overall, gt, st->usage);
            overall = rs->adjusted_finish(overall);
        }
        if (st->r.include_usage) out += chat_usage_chunk(st->r, st->usage, all_t);
        if (st->r.shape == ApiShape::OpenAI) out += SSE_DONE;

        st->done_sent = true;
        st->phase = TtcRunState::Phase::Done;
        self->record(st->br, st->gens, overall);
        self->retire(st->rgens);
        self->retire(st->pgens);
        self->retire(st->jgens);
        self->retire(st->tbgens);
        self->retire(st->gens);
        self->metrics_.observe_http(200);
        if (!st->released) { st->released = true; self->release(st->admitted_slots); }
    };

    auto start_judge_or_finish = [self, st, emit_winner_stream](std::string& out) -> bool {
        if (st->candidates.size() <= 1) {
            st->winner_idx = st->candidates.empty()
                                 ? ttc_pick_fallback_branch(st->snaps, st->gens)
                                 : st->candidates[0].branch_index;
            st->strategy = std::string(ttc_mode_prefix(st->tr.mode)) + "_single";
            emit_winner_stream(out);
            return false;
        }
        ApiError jerr;
        if (self->ttc_start_judge(st->r, st->tr.mode, st->candidates, st->tr.route_name,
                                  &st->jr, &st->jgens, &jerr) == RAD_OK) {
            ++st->judge_calls;
            st->phase = TtcRunState::Phase::Judge;
            out = ": ttc-judge\n\n";
            return true;
        }
        self->retire(st->jgens);
        st->winner_idx = st->candidates[0].branch_index;
        st->strategy = (st->tr.mode == TtcMode::Patch)
                           ? "patch_fallback_winner"
                           : (std::string(ttc_mode_prefix(st->tr.mode)) + "_fallback");
        emit_winner_stream(out);
        return false;
    };

    res.next = [self, st, emit_winner_stream, start_judge_or_finish](std::string& out) -> bool {
        out.clear();
        if (st->done_sent) return false;
        if (st->peer_closed && st->peer_closed()) return false;

        if (self->stopping_.load()) {
            self->cancel_all(st->rgens, false);
            self->cancel_all(st->pgens, false);
            self->cancel_all(st->jgens, false);
            self->cancel_all(st->tbgens, false);
            self->cancel_all(st->gens, false);
            const ApiError e = err_overloaded(kLeaving);
            out += sse_error(e);
            if (st->r.shape == ApiShape::OpenAI) out += SSE_DONE;
            st->done_sent = true;
            self->record(st->br, st->gens, Finish::Cancelled);
            self->retire(st->rgens);
            self->retire(st->pgens);
            self->retire(st->jgens);
            self->retire(st->tbgens);
            self->retire(st->gens);
            if (!st->released) { st->released = true; self->release(st->admitted_slots); }
            return false;
        }

        if (st->phase == TtcRunState::Phase::Branches) {
            const bool progress = self->pump(st->gens, st->br);
            const bool bypassed = (st->strategy == "bypass:cast_route" || st->strategy == "route_mode_off");
            if (!bypassed && st->tr.route_id < 0 && !st->gens.empty() && st->gens[0].sink) {
                const int32_t rid = st->gens[0].sink->cast_route();
                if (rid >= 0) {
                    st->tr.route_id = rid;
                    const char* rname = st->gens[0].sink->cast_route_name();
                    if (rname && *rname) st->tr.route_name = rname;
                    if (st->tr.auto_requested) {
                        const TtcMode rm = ttc_resolve_route_mode(
                            TtcMode::Auto, self->opt_.ttc.route_mode, rid,
                            st->tr.route_name, st->r.ttc_user_prompt);
                        if (rm != TtcMode::Off) st->tr.mode = rm;
                        if (st->tr.mode == TtcMode::Math) {
                            for (auto& s : st->snaps) {
                                if (s.closed && !s.content.empty() && s.extracted.empty())
                                    s.extracted = ttc_normalize_math_answer(ttc_extract_math_answer(s.content));
                            }
                        }
                    }
                }
            }

            bool newly_closed = false;
            for (int i = 0; i < (int) st->gens.size(); ++i) {
                if (!st->gens[(size_t) i].closed || st->snap_built[(size_t) i]) continue;
                st->snap_built[(size_t) i] = true;
                newly_closed = true;
                auto& s = st->snaps[(size_t) i];
                s.closed = true;
                s.finished_stop = (st->gens[(size_t) i].finish == Finish::Stop ||
                                   st->gens[(size_t) i].finish == Finish::StopString);
                if (st->gens[(size_t) i].finish != Finish::Error &&
                    st->gens[(size_t) i].finish != Finish::Cancelled) {
                    s.think_closed = ttc_has_closed_think(st->gens[(size_t) i].text);
                    s.content = ttc_extract_branch_content(st->r, st->gens[(size_t) i].text);
                    if (st->tr.mode == TtcMode::Math)
                        s.extracted =
                            ttc_normalize_math_answer(ttc_extract_math_answer(s.content));
                }
            }

            if (!bypassed && newly_closed && st->tr.mode == TtcMode::Math && st->tr.early_cancel &&
                !st->early_stopped) {
                const TtcConsensusResult cons =
                    ttc_check_math_majority(st->snaps, st->tr.effective_n);
                if (cons.has_majority) {
                    st->early_stopped = true;
                    st->early_cons = cons;
                    for (auto& g : st->gens) {
                        if (g.closed) continue;
                        g.sink->request_cancel();
                        self->deps_.sched->cancel(g.id);
                        g.closed = true;
                        g.finish = Finish::Cancelled;
                        ++st->cancelled_branches;
                    }
                }
            }

            if (!self->all_done(st->gens)) {
                if (!progress) {
                    for (auto& g : st->gens) if (!g.closed) { g.sink->wait(); break; }
                }
                out = ": ttc\n\n";
                return true;
            }

            st->usage = usage_of(st->br, st->gens);
            if (bypassed) {
                st->winner_idx = 0;
                emit_winner_stream(out);
                return false;
            }
            if (st->tr.mode == TtcMode::Math) {
                if (st->early_stopped) {
                    st->winner_idx = st->early_cons.winner_index;
                    st->strategy = "math_majority";
                    emit_winner_stream(out);
                    return false;
                }
                const TtcConsensusResult cons =
                    ttc_check_math_majority(st->snaps, st->tr.effective_n);
                if (cons.has_majority) {
                    st->winner_idx = cons.winner_index;
                    st->strategy = "math_majority";
                    emit_winner_stream(out);
                    return false;
                }
                if (!st->tiebreak_tried &&
                    ttc_should_spawn_math_tiebreak(st->snaps, st->tr.effective_n) &&
                    self->ttc_can_admit_tiebreak(st->tr, st->tr.effective_n)) {
                    st->tiebreak_tried = true;
                    if (!self->admit(1, st->r.peer, st->r.shape, "ttc.tiebreak")) {
                        ++st->admitted_slots;
                        ApiError tberr;
                        if (self->ttc_start_math_tiebreak(st->r, st->tr.effective_n,
                                                          &st->tbr, &st->tbgens, &tberr) == RAD_OK &&
                            !st->tbgens.empty()) {
                            st->phase = TtcRunState::Phase::TieBreak;
                            out = ": ttc-tiebreak\n\n";
                            return true;
                        }
                        self->retire(st->tbgens);
                        self->release(1);
                        --st->admitted_slots;
                    }
                }
                st->candidates = ttc_collect_candidates(TtcMode::Math, st->snaps, st->gens);
                return start_judge_or_finish(out);
            }

            /* Non-math modes: preserve tool calls before Agreement Gate / Refine / Patch. */
            if ((st->tr.mode == TtcMode::Refine || st->tr.mode == TtcMode::Patch) &&
                ttc_any_branch_has_tool_calls(st->r, st->gens)) {
                st->tr.mode = TtcMode::General;
            }
            const TtcAgreementResult ag = ttc_check_draft_agreement(st->snaps, st->tr.route_name);
            if (ag.all_agree && ag.winner_index >= 0) {
                st->winner_idx = ag.winner_index;
                st->strategy = std::string(ttc_mode_prefix(st->tr.mode)) +
                               (ag.valid_count <= 1 ? "_single" : "_agree_fast");
                emit_winner_stream(out);
                return false;
            }
            st->candidates = ttc_collect_candidates(st->tr.mode, st->snaps, st->gens, &ag.valid_indices);
            if (st->candidates.size() <= 1) {
                st->winner_idx = st->candidates.empty()
                                     ? ttc_pick_fallback_branch(st->snaps, st->gens)
                                     : st->candidates[0].branch_index;
                st->strategy = std::string(ttc_mode_prefix(st->tr.mode)) + "_single";
                emit_winner_stream(out);
                return false;
            }
            if (st->tr.mode == TtcMode::Refine) {
                st->winner_idx = st->candidates[0].branch_index;
                ApiError rerr;
                if (self->ttc_start_refine(st->r, st->tr.route_name, st->candidates,
                                           &st->rr, &st->rgens, &rerr) == RAD_OK) {
                    ++st->judge_calls;
                    st->phase = TtcRunState::Phase::Refine;
                    out = ": ttc-refine\n\n";
                    return true;
                }
                self->retire(st->rgens);
                st->strategy = "refine_fallback_winner";
                emit_winner_stream(out);
                return false;
            }
            return start_judge_or_finish(out);
        }

        if (st->phase == TtcRunState::Phase::TieBreak) {
            const bool progress = self->pump(st->tbgens, st->tbr);
            if (!self->all_done(st->tbgens)) {
                if (!progress) {
                    for (auto& g : st->tbgens) if (!g.closed) { g.sink->wait(); break; }
                }
                out = ": ttc-tiebreak\n\n";
                return true;
            }
            ttc_accumulate_usage(&st->usage, usage_of(st->tbr, st->tbgens));
            if (!st->tbgens.empty()) {
                TtcBranchSnapshot tbs;
                tbs.index = (int) st->gens.size();
                tbs.closed = true;
                tbs.finished_stop = (st->tbgens[0].finish == Finish::Stop ||
                                     st->tbgens[0].finish == Finish::StopString);
                if (st->tbgens[0].finish != Finish::Error &&
                    st->tbgens[0].finish != Finish::Cancelled) {
                    tbs.think_closed = ttc_has_closed_think(st->tbgens[0].text);
                    tbs.content = ttc_extract_branch_content(st->r, st->tbgens[0].text);
                    tbs.extracted = ttc_normalize_math_answer(ttc_extract_math_answer(tbs.content));
                }
                st->tbgens[0].index = (int) st->gens.size();
                st->gens.push_back(std::move(st->tbgens[0]));
                st->tbgens.clear();
                st->snaps.push_back(std::move(tbs));
                ++st->tr.effective_n;
            }
            const TtcConsensusResult cons = ttc_check_math_majority(st->snaps, st->tr.effective_n);
            if (cons.has_majority) {
                st->winner_idx = cons.winner_index;
                st->strategy = "math_tiebreak_branch";
                emit_winner_stream(out);
                return false;
            }
            st->candidates = ttc_collect_candidates(TtcMode::Math, st->snaps, st->gens);
            return start_judge_or_finish(out);
        }

        if (st->phase == TtcRunState::Phase::Judge) {
            const bool progress = self->pump(st->jgens, st->jr);
            if (!self->all_done(st->jgens)) {
                if (!progress) {
                    for (auto& g : st->jgens) if (!g.closed) { g.sink->wait(); break; }
                }
                out = ": ttc-judge\n\n";
                return true;
            }
            ttc_accumulate_usage(&st->usage, usage_of(st->jr, st->jgens));

            int picked = -1;
            if (!st->jgens.empty() && st->jgens[0].finish != Finish::Error &&
                st->jgens[0].finish != Finish::Cancelled) {
                const std::string jcontent = ttc_extract_branch_content(st->jr, st->jgens[0].text);
                picked = ttc_parse_judge_winner(jcontent, (int) st->candidates.size());
            }
            const int win_pos = (picked >= 0 && picked < (int) st->candidates.size()) ? picked : 0;
            st->winner_idx = st->candidates[(size_t) win_pos].branch_index;

            if (st->tr.mode == TtcMode::Patch) {
                std::vector<TtcJudgeCandidate> competing;
                for (size_t i = 0; i < st->candidates.size(); ++i) {
                    if ((int) i != win_pos) competing.push_back(st->candidates[i]);
                }
                ApiError perr;
                if (self->ttc_start_patch(st->r, st->tr.route_name,
                                          st->candidates[(size_t) win_pos].text, competing,
                                          st->tr.patch_max_hunks, st->tr.patch_max_delta,
                                          &st->pr, &st->pgens, &perr) == RAD_OK) {
                    ++st->judge_calls;
                    st->phase = TtcRunState::Phase::Patch;
                    out = ": ttc-patch\n\n";
                    return true;
                }
                self->retire(st->pgens);
                st->strategy = "patch_fallback_winner";
                emit_winner_stream(out);
                return false;
            }

            if (picked >= 0 && picked < (int) st->candidates.size()) {
                st->strategy = st->tr.mode == TtcMode::Math ? "math_judge" : "general_judge";
            } else {
                st->strategy = st->tr.mode == TtcMode::Math ? "math_judge_fallback"
                                                            : "general_judge_fallback";
            }
            emit_winner_stream(out);
            return false;
        }

        if (st->phase == TtcRunState::Phase::Patch) {
            const bool progress = self->pump(st->pgens, st->pr);
            if (!self->all_done(st->pgens)) {
                if (!progress) {
                    for (auto& g : st->pgens) if (!g.closed) { g.sink->wait(); break; }
                }
                out = ": ttc-patch\n\n";
                return true;
            }
            ttc_accumulate_usage(&st->usage, usage_of(st->pr, st->pgens));
            if (!st->pgens.empty() &&
                (st->pgens[0].finish == Finish::Stop || st->pgens[0].finish == Finish::StopString)) {
                const std::string praw = ttc_extract_branch_content(st->pr, st->pgens[0].text);
                const std::string& wtext = st->snaps[(size_t) st->winner_idx].content;
                TtcPatchOptions popt;
                popt.max_hunks = st->tr.patch_max_hunks;
                popt.max_delta_ratio = st->tr.patch_max_delta;
                popt.check_code_balance = (st->tr.route_name == "code_tech");
                const TtcPatchResult pres = ttc_apply_patch_hunks(wtext, praw, popt);
                if (pres.ok && pres.no_change) {
                    st->strategy = "patch_no_change";
                } else if (pres.ok && pres.hunks_applied > 0) {
                    st->override_content = pres.patched_text;
                    st->strategy = "patch_applied";
                } else {
                    st->strategy = "patch_fallback_winner";
                }
            } else {
                st->strategy = "patch_fallback_winner";
            }
            emit_winner_stream(out);
            return false;
        }

        if (st->phase == TtcRunState::Phase::Refine) {
            const bool progress = self->pump(st->rgens, st->rr);
            if (!self->all_done(st->rgens)) {
                if (!progress) {
                    for (auto& g : st->rgens) if (!g.closed) { g.sink->wait(); break; }
                }
                out = ": ttc-refine\n\n";
                return true;
            }
            ttc_accumulate_usage(&st->usage, usage_of(st->rr, st->rgens));
            bool accepted = false;
            if (!st->rgens.empty() &&
                (st->rgens[0].finish == Finish::Stop || st->rgens[0].finish == Finish::StopString)) {
                const std::string rraw = ttc_extract_branch_content(st->rr, st->rgens[0].text);
                const std::string rclean = ttc_trim_str(ttc_strip_think(rraw));
                if (!rclean.empty() && !ttc_has_meta_leak(rclean)) {
                    st->override_content = rclean;
                    accepted = true;
                }
            }
            st->strategy = accepted ? "refine_union" : "refine_fallback_winner";
            emit_winner_stream(out);
            return false;
        }

        return false;
    };

    res.on_close = [self, st](bool ok) {
        if (!st->done_sent) {
            self->cancel_all(st->rgens, false);
            self->cancel_all(st->pgens, false);
            self->cancel_all(st->jgens, false);
            self->cancel_all(st->tbgens, false);
            self->cancel_all(st->gens, true);
            self->record(st->br, st->gens, Finish::Cancelled);
            self->retire(st->rgens);
            self->retire(st->pgens);
            self->retire(st->jgens);
            self->retire(st->tbgens);
            self->retire(st->gens);
            RAD_DEBUG("server: ttc stream %s abandoned by the client (write %s)",
                      st->r.id.c_str(), ok ? "ok" : "failed");
        }
        if (!st->released) { st->released = true; self->release(st->admitted_slots); }
    };

    return res;
}

/* ------------------------------------------------------------------ endpoints */

/* The 501 for a text-generation endpoint this deployment cannot serve, or nothing. */
std::optional<HttpResponse> Server::refuse_text(const std::string& peer, ApiShape shape) {
    const char* why =
        !deps_.sched || !deps_.tok ? "the server has no engine attached"
        : is_reranker(deps_.embed) ? "this is a reranker: it serves /rerank and generates no text"
        : opt_.embedding_model     ? "this is an embedding model: it serves /v1/embeddings and "
                                     "generates no text"
        : opt_.image_model         ? "this is an image model: it serves /v1/images/generations "
                                     "and /v1/images/edits and generates no text"
        : opt_.audio_model         ? "this is an audio model: it serves /v1/audio/speech and "
                                     "generates no text"
        : opt_.video_model         ? "this is a video model: it serves /v1/videos and generates "
                                     "no text"
        : opt_.shape_model         ? "this is a 3-D shape model: it serves /generate and generates "
                                     "no text"
        : opt_.filter_model        ? "this is an image upscaler: it serves /v1/images/edits and "
                                     "generates no text"
                                   : nullptr;
    if (!why) return std::nullopt;
    return error_response(err_not_implemented(why), peer, shape);
}

HttpResponse Server::handle_chat(const HttpRequest& req) {
    if (auto no = refuse_text(req.peer)) return *no;
    OaiRequest r;
    ApiError err;
    if (parse_chat_request(req.body, odeps_, lim_, &r, &err) < 0)
        return error_response(err, req.peer);
    return serve(req, r);
}

/* llama-server's /apply-template and its token count. Both parse exactly as /v1/chat/completions
 * does (same defaults, same refusals) and stop before queueing, so they report the prompt a chat
 * request would run. */
HttpResponse Server::handle_apply_template(const HttpRequest& req) {
    if (!deps_.tok || !deps_.chat)
        return error_response(err_not_implemented("rendering a chat requires a chat template; "
                                                  "this model was loaded without one"), req.peer);
    OaiRequest r;
    ApiError err;
    if (parse_chat_request(req.body, odeps_, lim_, &r, &err) < 0)
        return error_response(err, req.peer);
    json o;
    o["prompt"] = r.prompts.empty() ? std::string() : r.prompts[0].text;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* The token count of the prompt a request would run, parsed as a chat request and not queued.
 * `to_chat` translates another API's body first (null for a chat body); `object` is the
 * response's `object` field, or null for none. */
HttpResponse Server::count_tokens(const HttpRequest& req, ToChat to_chat, ApiShape shape,
                                  const char* object) {
    if (!deps_.tok || !deps_.chat)
        return error_response(err_not_implemented("rendering a chat requires a chat template; "
                                                  "this model was loaded without one"),
                              req.peer, shape);
    std::string chat;
    ApiError err;
    OaiRequest r;
    if ((to_chat && to_chat(req.body, lim_, &chat, nullptr, &err) < 0) ||
        parse_chat_request(to_chat ? chat : req.body, odeps_, lim_, &r, &err) < 0)
        return error_response(err, req.peer, shape);
    json o;
    if (object) o["object"] = object;
    o["input_tokens"] = r.prompts.empty() ? 0 : (int64_t)r.prompts[0].tokens.size();
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* Anthropic's Messages API: translated into the equivalent chat request and parsed by the chat
 * parser, so every default, refusal and template rule is the chat endpoint's; answers and errors
 * go out in Anthropic's shapes. */
HttpResponse Server::handle_messages(const HttpRequest& req) {
    if (auto no = refuse_text(req.peer, ApiShape::Anthropic)) return *no;
    std::string chat, label;
    bool cm = false;
    ApiError err;
    OaiRequest r;
    if (anthropic_to_chat(req.body, lim_, &chat, &label, &err, &cm) < 0 ||
        parse_chat_request(chat, odeps_, lim_, &r, &err) < 0)
        return error_response(err, req.peer, ApiShape::Anthropic);
    r.shape = ApiShape::Anthropic;
    r.context_management = cm;
    r.id = random_id("msg_");
    if (r.session_label.empty()) r.session_label = label;
    return serve(req, r);
}

static int apply_control_vector_header(const HttpRequest& req, OaiRequest* r, ApiError* err) {
    if (r->control_vector >= 0) return RAD_OK;
    const auto it = req.headers.find("X-Control-Vector");
    if (it == req.headers.end()) return RAD_OK;
    std::string lo = it->second;
    while (!lo.empty() && std::isspace((unsigned char)lo.front())) lo.erase(lo.begin());
    while (!lo.empty() && std::isspace((unsigned char)lo.back())) lo.pop_back();
    for (char& c : lo) c = (char)std::tolower((unsigned char)c);
    if (lo == "true" || lo == "1" || lo == "on" || lo == "auto") { r->control_vector = 1; return RAD_OK; }
    if (lo == "false" || lo == "0" || lo == "off") { r->control_vector = 0; return RAD_OK; }
    *err = err_bad("control_vector", "X-Control-Vector expected true, false, or auto");
    return RAD_E_INVAL;
}

HttpResponse Server::serve(const HttpRequest& req, OaiRequest& r) {
    if (r.control_vector < 0) {
        ApiError err;
        if (apply_control_vector_header(req, &r, &err) < 0)
            return error_response(err, req.peer, r.shape);
    }
    if (!r.ttc.internal && r.endpoint == Endpoint::Chat) {
        ApiError err;
        if (ttc_apply_headers(req, &r.ttc, &err) < 0)
            return error_response(err, req.peer, r.shape);
    }
    r.peer = req.peer;

    const bool ttc_mentioned =
        r.ttc.n.has_value() || r.ttc.mode.has_value() ||
        r.ttc.elastic.has_value() || r.ttc.early_cancel.has_value() ||
        opt_.ttc.mode != TtcMode::Off || opt_.ttc.max_n > 1 ||
        !opt_.ttc.effort_n.empty();

    TtcResolved tr;
    if (!r.ttc.internal && ttc_mentioned) {
        const int64_t eff_max_ttc_seqs =
            opt_.max_ttc_seqs > 0 ? opt_.max_ttc_seqs : opt_.max_seqs;
        const SchedMetrics sm = deps_.sched ? deps_.sched->metrics() : SchedMetrics{};
        tr = ttc_resolve(opt_.ttc, eff_max_ttc_seqs, r.ttc, r.reasoning_effort,
                         r.tools_present, r.prompts.size() > 1 || r.n > 1,
                         r.endpoint == Endpoint::Chat && r.shape != ApiShape::LlamaNative,
                         r.ttc_user_prompt, sm, in_flight_.load(std::memory_order_relaxed));
    }

    if (tr.active()) {
        if (auto no = admit(tr.effective_n, req.peer, r.shape, "ttc.n")) return *no;
        log_admitted(r);
        return r.stream ? ttc_streaming_completion(req, r, tr)
                        : ttc_blocking_completion(req, r, tr);
    }

    if (auto no = admit(r.n_choices(), req.peer, r.shape, r.prompts.size() > 1 ? "prompt" : "n"))
        return *no;
    log_admitted(r);
    HttpResponse res = r.stream ? streaming_completion(req, r) : blocking_completion(req, r);
    if (ttc_mentioned && !r.ttc.internal && res.status == 200) {
        res.set_header("X-TTC-Effective-N", "1");
        res.set_header("X-TTC-Strategy",
                       tr.bypass_reason.empty() ? "bypass" : ("bypass:" + tr.bypass_reason));
        res.set_header("X-TTC-Cancelled", "0");
        res.set_header("X-TTC-Winner", "0");
        res.set_header("X-TTC-Judge-Calls", "0");
    }
    return res;
}

/* llama-server's native /completion: the completions parser with llama-server's prompt forms,
 * answered in its shape (native_result). */
HttpResponse Server::handle_native_completion(const HttpRequest& req) {
    if (auto no = refuse_text(req.peer)) return *no;
    OaiRequest r;
    ApiError err;
    if (parse_completion_request(req.body, odeps_, lim_, &r, &err, /*native=*/true) < 0)
        return error_response(err, req.peer);
    r.shape = ApiShape::LlamaNative;
    return serve(req, r);
}

/* The first of `names` (the spellings llama.cpp's vocabulary loader recognises for a FIM token)
 * that is one token rendering as itself, or -1. */
static int32_t special_token(const ITokenizer& tok, std::initializer_list<const char*> names) {
    for (const char* n : names) {
        const std::vector<int32_t> t = tok.encode(n, false, /*parse_special=*/true);
        if (t.size() == 1 && tok.token_bytes(t[0]) == n) return t[0];
    }
    return -1;
}

/* llama-server's /infill: code completion between a prefix and a suffix (llama.vim,
 * llama.vscode), in llama-server's repository-level FIM layout (arXiv 2409.12186), each extra file
 * under its name, then prefix, suffix and middle:
 *
 *   [REPO]myproject\n [SEP]name\n text ... [SEP]filename\n [PRE]prefix+prompt [SUF]suffix [MID]
 *
 * A model without FIM tokens is refused. The completion is a native one, with every native
 * field. */
HttpResponse Server::handle_infill(const HttpRequest& req) {
    if (auto no = refuse_text(req.peer)) return *no;
    const ITokenizer& tok = *deps_.tok;
    const int32_t pre = special_token(tok, { "<|fim_prefix|>", "<fim_prefix>", "<fim-prefix>",
                                             "<｜fim▁begin｜>", "<PRE>", "▁<PRE>", "<|code_prefix|>" });
    const int32_t suf = special_token(tok, { "<|fim_suffix|>", "<fim_suffix>", "<fim-suffix>",
                                             "<｜fim▁hole｜>", "<SUF>", "▁<SUF>", "<|code_suffix|>" });
    const int32_t mid = special_token(tok, { "<|fim_middle|>", "<fim_middle>", "<fim-middle>",
                                             "<｜fim▁end｜>", "<MID>", "▁<MID>", "<|code_middle|>" });
    if (pre < 0 || suf < 0 || mid < 0)
        return error_response(err_not_implemented("this model has no fill-in-the-middle tokens, "
                                                  "so /infill cannot be served"), req.peer);
    const int32_t rep = special_token(tok, { "<|repo_name|>", "<|fim_repo|>", "<fim-repo>",
                                             "<reponame>", "<REPO>" });
    const int32_t sep = special_token(tok, { "<|file_sep|>", "<|fim_sep|>", "<fim-sep>",
                                             "<file_sep>", "<filename>" });

    json b;
    {
        ApiError e;
        if (parse_request_object(req.body, lim_, &b, &e) < 0) return error_response(e, req.peer);
    }
    auto text_of = [&](const char* k, std::vector<int32_t>* out, ApiError* e) {
        auto it = b.find(k);
        if (it == b.end() || it->is_null()) return true;
        if (it->is_string()) {
            *out = tok.encode(it->get<std::string>(), false, false);
            return true;
        }
        if (it->is_array()) {
            for (const json& v : *it) {
                int32_t id = 0;
                if (v.is_string()) {
                    const std::vector<int32_t> t = tok.encode(v.get<std::string>(), false, false);
                    out->insert(out->end(), t.begin(), t.end());
                } else if (v.is_number_integer() && token_id(v, &id)) {
                    out->push_back(id);
                } else {
                    *e = err_bad(k, "expected a string, or strings and token ids");
                    return false;
                }
            }
            return true;
        }
        *e = err_bad(k, "expected a string");
        return false;
    };
    ApiError err;
    std::vector<int32_t> prefix, suffix, prompt;
    if (!text_of("input_prefix", &prefix, &err) || !text_of("input_suffix", &suffix, &err) ||
        !text_of("prompt", &prompt, &err))
        return error_response(err, req.peer);

    std::vector<int32_t> extra;
    if (rep >= 0) {
        extra.push_back(rep);
        const std::vector<int32_t> t = tok.encode("myproject\n", false, false);
        extra.insert(extra.end(), t.begin(), t.end());
    }
    auto ex = b.find("input_extra");
    if (ex != b.end() && ex->is_array()) {
        for (const json& c : *ex) {
            if (!c.is_object()) continue;
            auto fn = c.find("filename"), tx = c.find("text");
            if ((fn != c.end() && !fn->is_null() && !fn->is_string()) ||
                (tx != c.end() && !tx->is_null() && !tx->is_string()))
                return error_response(err_bad("input_extra[]", "filename and text must be strings"),
                                      req.peer);
            const std::string name = fn != c.end() && fn->is_string() ? fn->get<std::string>() : "tmp";
            std::vector<int32_t> t;
            if (sep >= 0) {
                extra.push_back(sep);
                t = tok.encode(name + "\n", false, false);
            } else {
                t = tok.encode("\n\n--- snippet ---\n\n", false, false);
            }
            extra.insert(extra.end(), t.begin(), t.end());
            t = tok.encode(tx != c.end() && tx->is_string() ? tx->get<std::string>() : std::string(),
                           false, false);
            extra.insert(extra.end(), t.begin(), t.end());
        }
    }
    if (sep >= 0) {
        extra.push_back(sep);
        const std::vector<int32_t> t = tok.encode("filename\n", false, false);
        extra.insert(extra.end(), t.begin(), t.end());
    }

    /* When everything does not fit beside the reply's budget, the extra files are trimmed first
     * (newest kept): they are context, while prefix and suffix are the edit. */
    int64_t reserve = 256;
    for (const char* k : { "max_tokens", "n_predict" }) {
        auto it = b.find(k);
        if (it == b.end() || it->is_null()) continue;
        if (!it->is_number_integer())
            return error_response(err_bad(k, "expected an integer"), req.peer);
        reserve = it->get<int64_t>();
    }
    if (reserve <= 0) reserve = 256;
    const ITokenizer::VocabInfo vi = tok.vocab_info();
    const int64_t fixed = (int64_t)(prefix.size() + prompt.size() + suffix.size()) + 3 +
                          (vi.add_bos && vi.bos >= 0 ? 1 : 0);
    if (opt_.max_ctx > 0 && fixed >= opt_.max_ctx) {
        ApiError e = err_bad("input_prefix", "This model's maximum context length is " +
                                                 std::to_string(opt_.max_ctx) +
                                                 " tokens. However, the infill prompt contains " +
                                                 std::to_string(fixed) + " tokens.");
        e.code = "context_length_exceeded";
        e.n_prompt_tokens = fixed;
        e.n_ctx = opt_.max_ctx;
        return error_response(e, req.peer);
    }
    if (opt_.max_ctx > 0) {
        const int64_t room = (fixed >= opt_.max_ctx || reserve >= opt_.max_ctx - fixed)
                                 ? 0
                                 : opt_.max_ctx - fixed - reserve;
        if ((int64_t)extra.size() > room) extra.erase(extra.begin(), extra.end() - room);
    }
    std::vector<int32_t> ids;
    if (vi.add_bos && vi.bos >= 0) ids.push_back(vi.bos);
    ids.insert(ids.end(), extra.begin(), extra.end());
    ids.push_back(pre);
    ids.insert(ids.end(), prefix.begin(), prefix.end());
    ids.insert(ids.end(), prompt.begin(), prompt.end());
    ids.push_back(suf);
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    ids.push_back(mid);

    for (const char* k : { "input_prefix", "input_suffix", "input_extra", "prompt" }) b.erase(k);
    b["prompt"] = ids;
    OaiRequest r;
    if (parse_completion_request(b.dump(), odeps_, lim_, &r, &err, /*native=*/true) < 0)
        return error_response(err, req.peer);
    r.shape = ApiShape::LlamaNative;
    return serve(req, r);
}

/* OpenAI's Responses API, like the Messages API: translated into the equivalent chat request,
 * served by the chat path, answered as a response object or its event stream. */
HttpResponse Server::handle_responses(const HttpRequest& req) {
    if (auto no = refuse_text(req.peer)) return *no;
    std::string chat, echo;
    ApiError err;
    OaiRequest r;
    std::map<std::string, std::pair<std::string, std::string>> ns;
    if (responses_to_chat(req.body, lim_, &chat, &echo, &err, &ns) < 0 ||
        parse_chat_request(chat, odeps_, lim_, &r, &err) < 0)
        return error_response(err, req.peer);
    r.shape = ApiShape::Responses;
    r.tool_namespace = std::move(ns);
    r.id = random_id("resp_");
    r.echo_json = std::move(echo);
    return serve(req, r);
}

HttpResponse Server::handle_completion(const HttpRequest& req) {
    if (auto no = refuse_text(req.peer)) return *no;
    OaiRequest r;
    ApiError err;
    if (parse_completion_request(req.body, odeps_, lim_, &r, &err) < 0)
        return error_response(err, req.peer);
    return serve(req, r);
}

HttpResponse Server::handle_embeddings(const HttpRequest& req) {
    return serve_pooled(req, Pooled::Embed);
}

HttpResponse Server::handle_rerank(const HttpRequest& req) {
    return serve_pooled(req, Pooled::Rerank);
}

HttpResponse Server::handle_classify(const HttpRequest& req) {
    return serve_pooled(req, Pooled::Classify);
}

/* Embedding, reranking and classification programs all return one pooled row per whole input.
 * Share their admission, batching and cancellation; only embeddings truncate and normalize that
 * row, and only classification turns it into probabilities. */
HttpResponse Server::serve_pooled(const HttpRequest& req, Pooled kind) {
    const bool rerank = kind == Pooled::Rerank, classify = kind == Pooled::Classify;
    if (!deps_.sched || !deps_.tok)
        return error_response(err_not_implemented("the server has no engine attached"),
                              req.peer);
    if (classify && !is_classifier(deps_.embed))
        return error_response(err_not_implemented(
            "/classify requires a sequence classification model"), req.peer);
    /* Laya and the readout models run on the embedding path, but their pooled rows are option
     * logits, not vectors. */
    if (opt_.decision_type == "laya" || opt_.decision_type == "readout")
        return error_response(err_not_implemented("/v1/embeddings requires an embedding model; "
                                                  "this one is a decision model, which answers "
                                                  "/v1/systemone"),
                              req.peer);
    if (rerank && (!is_reranker(deps_.embed) || deps_.embed->dim() != 1))
        return error_response(err_not_implemented("/rerank requires a reranking model"), req.peer);
    if (!rerank && is_reranker(deps_.embed))
        return error_response(err_not_implemented("this is a reranker; use /rerank"), req.peer);
    if (!deps_.embed)
        return error_response(err_not_implemented(
            opt_.image_model ? "/v1/embeddings requires an embedding model; this one makes images"
            : opt_.audio_model ? "/v1/embeddings requires an embedding model; this one makes audio"
            : opt_.video_model ? "/v1/embeddings requires an embedding model; this one makes video"
            : opt_.shape_model ? "/v1/embeddings requires an embedding model; this one makes shapes"
            : opt_.filter_model ? "/v1/embeddings requires an embedding model; this one upscales "
                                  "pictures"
                               : "/v1/embeddings requires an embedding model; this one generates "
                                 "text"), req.peer);

    OaiRequest r;
    ApiError err;
    const int parsed = rerank     ? parse_rerank_request(req.body, odeps_, lim_, &r, &err)
                       : classify ? parse_classify_request(req.body, odeps_, lim_, &r, &err)
                                  : parse_embeddings_request(req.body, odeps_, lim_, &r, &err);
    if (parsed < 0)
        return error_response(err, req.peer);
    r.peer = req.peer;

    const int64_t dim = deps_.embed->dim();
    if (r.dimensions > dim)
        return error_response(err_bad("dimensions", "this model's vectors are " +
                                                        std::to_string(dim) + " wide"), req.peer);
    /* An input is never split (Request::embed), so one longer than a step is refused here, with
     * the limit in the message. */
    for (size_t i = 0; i < r.prompts.size(); ++i) {
        const int64_t n = (int64_t)r.prompts[i].tokens.size();
        if (n > deps_.embed->max_input()) {
            ApiError e = err_bad("input", "input " + std::to_string(i) + " is " +
                                              std::to_string(n) + " tokens; this deployment "
                                              "embeds at most " +
                                              std::to_string(deps_.embed->max_input()) +
                                              " (--max-num-batched-tokens)");
            e.code = "context_length_exceeded";
            return error_response(e, req.peer);
        }
    }

    const int n_in = (int)r.prompts.size();
    if (auto no = admit(n_in, req.peer, ApiShape::OpenAI, "input")) return *no;
    log_admitted(r);

    /* Submit every input at once so the scheduler can batch them in one step. */
    std::vector<Generation> gens;
    std::vector<Request> rqs;
    gens.reserve((size_t)n_in);
    rqs.reserve((size_t)n_in);
    for (int i = 0; i < n_in; ++i) {
        Generation g;
        g.index = i;
        g.prompt_index = i;
        g.sink = std::make_shared<Sink>(16);
        Request rq;
        rq.prompt = r.prompts[(size_t)i].tokens;
        rq.media = r.prompts[(size_t)i].media;
        rq.embed = true;
        rq.max_tokens = 1;
        rq.sp.temp = 0.0f;
        rq.sink = g.sink.get();
        rqs.push_back(std::move(rq));
        gens.push_back(std::move(g));
    }
    std::vector<uint64_t> ids;
    deps_.sched->submit_all(rqs, &ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        gens[i].id = ids[i];
        gens[i].sink->id = ids[i];
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!ids[i]) {
            cancel_all(gens, false);
            retire(gens);
            release(n_in);
            return error_response(err_internal("the scheduler refused input " + std::to_string(i)),
                                  req.peer);
        }
    }

    for (;;) {
        bool all = true;
        for (auto& g : gens) {
            if (!g.closed && g.sink->done()) { g.closed = true; g.finish = g.sink->finish_reason(); }
            all = all && g.closed;
        }
        if (all) break;
        if (auto no = abandoned(req, gens, n_in)) return *no;
        for (auto& g : gens) if (!g.closed) { g.sink->wait(); break; }
    }

    /* Vectors truncated to `dimensions`, then L2-normalised (as OpenAI's endpoint and
     * sentence-transformers' Normalize module return them); truncation breaks unit length, so
     * normalisation comes after. */
    std::vector<std::vector<float>> vecs;
    vecs.reserve((size_t)n_in);
    UsageOut u;
    const int64_t keep = r.dimensions > 0 ? r.dimensions : dim;
    for (auto& g : gens) {
        const std::vector<float>& v = g.sink->embedding();
        if (g.finish == Finish::Error || g.finish == Finish::Cancelled || (int64_t)v.size() != dim) {
            const std::string why = g.finish == Finish::Error ? engine_failure(*g.sink)
                                    : std::string("the engine returned no vector for input ") +
                                          std::to_string(g.index);
            retire(gens);
            release(n_in);
            return error_response(err_internal(why), req.peer);
        }
        std::vector<float> out(v.begin(), v.begin() + keep);
        if (rerank) {
            if (out.size() != 1 || !std::isfinite(out[0])) {
                retire(gens);
                release(n_in);
                return error_response(err_internal("the reranker returned a non-finite score"),
                                      req.peer);
            }
        } else if (classify) {
            if (!std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); })) {
                retire(gens);
                release(n_in);
                return error_response(err_internal("the classifier returned a non-finite logit"),
                                      req.peer);
            }
            classify_probs(deps_.embed, r.use_activation, &out);
        } else {
            double ss = 0.0;
            for (float x : out)
                ss += (double)x * x;
            const float inv = ss > 0.0 ? (float)(1.0 / std::sqrt(ss)) : 0.0f;
            for (float& x : out)
                x *= inv;
        }
        u.prompt += (int64_t)r.prompts[(size_t)g.prompt_index].tokens.size();
        vecs.push_back(std::move(out));
    }
    retire(gens);
    release(n_in);
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, rerank     ? rerank_body(r, vecs, u)
                                        : classify ? classify_body(r, deps_.embed, vecs, u)
                                                   : embeddings_body(r, vecs, u));
}

/* /v1/systemone (systemone.h): one engine request per question, each reading its answer
 * candidates at the prompt's last position (Request::token_scores) and sampling one discarded
 * token.
 *
 * Questions share the state they are asked over, and it is read once: the first question runs
 * alone and leaves the shared head in the prefix cache (attention blocks plus a convolution
 * checkpoint, Request::checkpoint_at); the rest are then submitted together and compute only their
 * own tails. d1's runner shares the head the same way, as one batched tree. */
HttpResponse Server::handle_systemone(const HttpRequest& req) {
    if (!deps_.sched || !deps_.tok)
        return error_response(err_not_implemented("the server has no engine attached"), req.peer);
    if (opt_.decision_type == "clef") return handle_clef(req);
    if (opt_.decision_type == "laya") return handle_laya(req);
    if (opt_.decision_type == "readout") return handle_readout(req);
    if (opt_.decision_type == "mica") return handle_mica(req);
    if (opt_.decision_type == "hsdecide") return handle_hsdecide(req);
    if (opt_.decision_type != "d1")
        return error_response(err_not_implemented(
            "/v1/systemone serves a decision model; this container does not declare one "
            "(convert d1 with --set decision.type=d1, clef with --set decision.type=clef; "
            "rad-convert sets laya for a Laya checkpoint directory, mica with --set "
            "decision.type=mica, the readout models with --arch readout --set "
            "decision.type=readout, hs-decide-1-flash with --set decision.type=hsdecide)"),
            req.peer);

    DecisionRequest r;
    ApiError err;
    if (parse_decision_request(req.body, odeps_, lim_, opt_.model_id, &r, &err) < 0)
        return error_response(err, req.peer);

    const int n = (int)r.questions.size();
    std::vector<std::vector<int32_t>> prompts, candidates;
    std::vector<std::string> names;
    for (const DecisionQuestion& q : r.questions) {
        prompts.push_back(q.tokens);
        candidates.push_back(q.candidates);
        names.push_back(q.name);
    }
    std::vector<std::vector<float>> logits;
    if (auto no = score_prompts(req, "", prompts, candidates, names, r.trunk, r.media, r.input_tokens,
                                &logits))
        return std::move(*no);

    json answers = json::object();
    for (int i = 0; i < n; ++i) {
        json a;
        if (decision_answer(r.questions[(size_t)i], logits[(size_t)i], &a, &err) < 0)
            return error_response(err, req.peer);
        answers[r.questions[(size_t)i].name] = std::move(a);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{
        { "model", opt_.model_id },
        { "answers", std::move(answers) },
        { "usage", { { "input_tokens", r.input_tokens }, { "output_tokens", 0 } } } }));
}

/* Shared submit/wait/cancel/retire/release lifecycle for the decision/scoring handlers
 * (handle_systemone/score_prompts, handle_clef, handle_laya). Caller admits `rqs.size()` slots
 * before calling; this helper always retires and releases those slots on every exit path.
 * When `two_stage` is true and `rqs.size() > 1`, request 0 runs alone first to populate the
 * prefix cache before [1..n) are submitted together. */
std::optional<HttpResponse> Server::run_scoring_requests(
    const HttpRequest& req, std::vector<Request>& rqs, const std::vector<std::string>& names,
    bool two_stage, const std::function<void(const std::vector<Generation>&)>& extract) {
    const int n = (int)rqs.size();
    std::vector<Generation> gens((size_t)n);
    for (int i = 0; i < n; ++i) {
        gens[(size_t)i].index = i;
        gens[(size_t)i].prompt_index = i;
        gens[(size_t)i].sink = std::make_shared<Sink>(16);
        rqs[(size_t)i].max_tokens = 1;
        rqs[(size_t)i].sp.temp = 0.0f;
        rqs[(size_t)i].sink = gens[(size_t)i].sink.get();
    }
    auto label_of = [&](size_t i) -> std::string {
        return i < names.size() && !names[i].empty() ? "question " + names[i] : "the request";
    };
    size_t submitted = 0;
    auto fail = [&](const std::string& why) {
        gens.resize(submitted);
        cancel_all(gens, false);
        retire(gens);
        release(n);
        return error_response(err_internal(why), req.peer);
    };
    auto run_range = [&](int first, int last) -> std::optional<HttpResponse> {
        std::vector<Request> part(std::make_move_iterator(rqs.begin() + first),
                                  std::make_move_iterator(rqs.begin() + last));
        std::vector<uint64_t> ids;
        deps_.sched->submit_all(part, &ids);
        submitted = (size_t)last;
        for (size_t k = 0; k < ids.size(); ++k) {
            Generation& g = gens[(size_t)first + k];
            g.id = ids[k];
            g.sink->id = ids[k];
        }
        for (size_t k = 0; k < ids.size(); ++k)
            if (!ids[k]) return fail("the scheduler refused " + label_of((size_t)first + k));
        for (;;) {
            bool all = true;
            for (int i = first; i < last; ++i) {
                Generation& g = gens[(size_t)i];
                if (!g.closed && g.sink->done()) {
                    g.closed = true;
                    g.finish = g.sink->finish_reason();
                }
                all = all && g.closed;
            }
            if (all) break;
            const bool gone = req.peer_gone();
            const bool stop = stopping_.load();
            if (gone || stop) {
                gens.resize(submitted);
                cancel_all(gens, gone);
                retire(gens);
                release(n);
                if (!gone) return error_response(err_overloaded(kLeaving), req.peer);
                return client_closed();
            }
            for (int i = first; i < last; ++i)
                if (!gens[(size_t)i].closed) { gens[(size_t)i].sink->wait(); break; }
        }
        for (int i = first; i < last; ++i) {
            const Generation& g = gens[(size_t)i];
            if (g.finish == Finish::Error || g.finish == Finish::Cancelled)
                return fail(g.finish == Finish::Error ? engine_failure(*g.sink)
                                                      : "the engine cancelled " + label_of((size_t)i));
        }
        return std::nullopt;
    };

    if (two_stage && n > 1) {
        if (auto no = run_range(0, 1)) return no;
        if (auto no = run_range(1, n)) return no;
    } else {
        if (auto no = run_range(0, n)) return no;
    }
    if (extract) extract(gens);
    retire(gens);
    release(n);
    return std::nullopt;
}

/* One engine request a prompt, each reading its candidates' logits at the prompt's last position
 * (Request::token_scores) and sampling one discarded token: d1's and Mica's readout.
 *
 * Prompts share their state, and it is read once: the first prompt runs alone and leaves the shared
 * head of `trunk` tokens in the prefix cache (attention blocks plus a convolution or delta-net
 * checkpoint, Request::checkpoint_at); the rest are then submitted together and compute only their
 * own tails. Admits and releases the requests itself. On success `logits` holds each prompt's
 * candidate logits and nothing is returned; otherwise the response to send. */
std::optional<HttpResponse> Server::score_prompts(
    const HttpRequest& req, const char* label, const std::vector<std::vector<int32_t>>& prompts,
    const std::vector<std::vector<int32_t>>& candidates, const std::vector<std::string>& names,
    int32_t trunk, const std::shared_ptr<mm::PromptMedia>& media, int64_t input_tokens,
    std::vector<std::vector<float>>* logits) {
    const int n = (int)prompts.size();
    if (auto no = admit(n, req.peer, ApiShape::OpenAI, "questions")) return *no;
    RAD_INFO("systemone%s admitted%s questions=%d prompt=%lld tok", label, from_peer(req.peer).c_str(),
             n, (long long)input_tokens);

    std::vector<Request> rqs;
    std::vector<std::shared_ptr<TokenScores>> scores;
    rqs.reserve((size_t)n);
    scores.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        auto ts = std::make_shared<TokenScores>();
        ts->tokens = candidates[(size_t)i];
        Request rq;
        rq.prompt = prompts[(size_t)i];
        rq.media = media;
        rq.token_scores = ts;
        if (i == 0 && n > 1) rq.checkpoint_at = trunk;
        rqs.push_back(std::move(rq));
        scores.push_back(std::move(ts));
    }
    if (auto no = run_scoring_requests(req, rqs, names, /*two_stage=*/true)) return no;
    logits->clear();
    for (const auto& ts : scores) logits->push_back(ts->logits);
    return std::nullopt;
}

/* Mica (mica.h): d1's readout over Mica's own prompts, one a question, served by the qwen35
 * plugins as they are. Each prompt is tokenised whole, as Mica's runtime tokenises it, and the
 * longest head every prompt shares is the trunk the prefix cache carries. */
HttpResponse Server::handle_mica(const HttpRequest& req) {
    MicaRequest r;
    ApiError err;
    if (parse_mica_request(req.body, lim_, opt_.model_id, &r, &err) < 0)
        return error_response(err, req.peer);
    const ITokenizer& tok = *deps_.tok;
    /* Inputs longer than this are refused, never cut (Mica's README); the deployment's context
     * keeps one position for the token a request samples and discards. */
    const int64_t cap = std::min<int64_t>(32768, lim_.max_ctx > 0 ? lim_.max_ctx - 1 : 32768);
    std::vector<std::vector<int32_t>> prompts, candidates;
    std::vector<std::string> names;
    for (const MicaRow& row : r.rows) {
        std::vector<int32_t> t = tok.encode(mica_prompt(row, r.state), false, true);
        if (t.empty())
            return error_response(err_bad("state", "question " + row.id + "'s prompt could not be tokenised"),
                                  req.peer);
        if ((int64_t)t.size() > cap) {
            ApiError e = err_bad("state", "question " + row.id + "'s prompt is " + std::to_string(t.size()) +
                                 " tokens; at most " + std::to_string(cap) + " are read, and nothing is cut");
            e.code = "context_length_exceeded";
            e.n_prompt_tokens = (int64_t)t.size();
            e.n_ctx = cap;
            return error_response(e, req.peer);
        }
        std::vector<int32_t> ids;
        for (const std::string& label : mica_labels(row)) {
            const std::vector<int32_t> one = tok.encode(label, false, false);
            if (one.size() != 1)
                return error_response(err_internal("Mica's label '" + label + "' is not one token in this "
                                                   "container's tokenizer"), req.peer);
            ids.push_back(one[0]);
        }
        prompts.push_back(std::move(t));
        candidates.push_back(std::move(ids));
        names.push_back(row.id);
    }
    int32_t trunk = 0;
    int64_t input_tokens = 0;
    if (prompts.size() > 1 && !prompts[0].empty()) {
        size_t common = prompts[0].size() - 1;
        for (const auto& p : prompts) {
            size_t k = 0;
            while (k < common && p.size() > 1 && k < p.size() - 1 && p[k] == prompts[0][k]) ++k;
            common = k;
        }
        trunk = (int32_t)common;
    }
    input_tokens = trunk;
    for (const auto& p : prompts) input_tokens += (int64_t)p.size() - trunk;
    std::vector<std::vector<float>> logits;
    if (auto no = score_prompts(req, " (mica)", prompts, candidates, names, trunk, nullptr, input_tokens,
                                &logits))
        return std::move(*no);
    if (logits.size() != r.rows.size())
        return error_response(err_internal("scorer returned a mismatched number of question rows"),
                              req.peer);
    std::vector<std::vector<double>> dist;
    for (size_t i = 0; i < r.rows.size(); ++i) {
        if (logits[i].size() != candidates[i].size() || logits[i].size() < 2)
            return error_response(err_internal("question " + r.rows[i].id + " returned a malformed logit count"),
                                  req.peer);
        for (float l : logits[i])
            if (!std::isfinite(l))
                return error_response(err_internal("question " + r.rows[i].id + " scored a non-finite logit"),
                                      req.peer);
        dist.push_back(mica_distribution(r.rows[i], logits[i], opt_.mica));
    }
    json answers;
    if (mica_answers(r, dist, &answers, &err) < 0) return error_response(err, req.peer);
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{
        { "model", opt_.model_id },
        { "answers", std::move(answers) },
        { "usage", { { "input_tokens", input_tokens }, { "output_tokens", 0 } } } }));
}

/* hs-decide-1-flash (adapters/hsdecide.h): d1's readout over the release's one prompt, each
 * question read at its colon. Question i's prompt is the request's ids up to its colon;
 * everything before the answer lines is the trunk the prefix cache carries. */
HttpResponse Server::handle_hsdecide(const HttpRequest& req) {
    if (!deps_.tok)
        return error_response(err_not_implemented("hs-decide-1-flash requires a tokenizer"),
                              req.peer);
    std::call_once(hsdecide_once_, [this] {
        hsdecide_codes_rc_ = hsdecide_codes(*deps_.tok, &hsdecide_codes_);
    });
    if (hsdecide_codes_rc_ != RAD_OK)
        return error_response(err_not_implemented("this container's tokenizer has fewer than 255 "
                                                  "single-token answer codes; hs-decide-1-flash "
                                                  "needs its own tokenizer"),
                              req.peer);
    /* One position stays free for the token a request samples and discards. */
    const int64_t cap = lim_.max_ctx > 0 ? std::min<int64_t>(opt_.hsdecide_max_request_tokens,
                                                             lim_.max_ctx - 1)
                                         : opt_.hsdecide_max_request_tokens;
    HsDecideRequest r;
    ApiError err;
    if (parse_hsdecide_request(req.body, *deps_.tok, lim_, opt_.model_id, hsdecide_codes_, cap,
                               &r, &err) < 0)
        return error_response(err, req.peer);
    const size_t n = r.questions.size();
    /* More questions than admission places would be a plain 400, which a System One client does
     * not answer by sending less; this one it does. */
    if ((int64_t)n > queue_depth_)
        return error_response(hsdecide_overflow(std::to_string(n) + " questions; this server admits " +
                                                std::to_string(queue_depth_) + " at once"),
                              req.peer);
    std::vector<std::vector<int32_t>> prompts, candidates;
    std::vector<std::string> names;
    for (const HsDecideQuestion& q : r.questions) {
        prompts.emplace_back(r.ids.begin(), r.ids.begin() + q.slot + 1);
        candidates.push_back(q.candidates);
        names.push_back(q.name);
    }
    const int64_t input_tokens = (int64_t)r.ids.size();
    std::vector<std::vector<float>> logits;
    if (auto no = score_prompts(req, " (hsdecide)", prompts, candidates, names,
                                n > 1 ? r.trunk : 0, nullptr, input_tokens, &logits))
        return std::move(*no);
    if (logits.size() != n)
        return error_response(err_internal("scorer returned a mismatched number of question rows"),
                              req.peer);
    json answers = json::object();
    for (size_t i = 0; i < n; ++i) {
        const std::vector<double> row(logits[i].begin(), logits[i].end());
        json a;
        if (hsdecide_answer(r.questions[i], row, &a, &err) < 0) return error_response(err, req.peer);
        answers[r.questions[i].name] = std::move(a);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{
        { "model", opt_.model_id },
        { "answers", std::move(answers) },
        { "usage", { { "input_tokens", input_tokens }, { "output_tokens", 0 } } } }));
}

/* clef (clef.h): one request is the whole prompt, every question decided jointly by the head on
 * the card (arch/common/rad_block_clef.h). The request's spans and option tokens go down as its
 * words, and the head's three values an option come back through Request::token_scores, off the
 * logits row; the learned scalars combine them here and each question's softmax is its answer. */
HttpResponse Server::handle_clef(const HttpRequest& req) {
    if (!opt_.clef_scalars)
        return error_response(err_internal("this container declares clef but carries no "
                                           "decision.clef.* scalars; convert it again with "
                                           "rad-convert --set decision.type=clef"), req.peer);
    ClefRequest r;
    ApiError err;
    if (parse_clef_request(req.body, odeps_, lim_, opt_.model_id, &r, &err) < 0)
        return error_response(err, req.peer);
    std::vector<int32_t> words;
    if (clef_words(r, &words, &err) < 0) return error_response(err, req.peer);
    if ((int64_t)words.size() > opt_.plugin_words)
        return error_response(err_internal("the loaded plugin takes fewer words a request than "
                                           "this one needs"), req.peer);
    const int64_t n_opt = clef_option_count(r);
    if (auto no = admit(1, req.peer, ApiShape::OpenAI, "questions")) return *no;
    RAD_INFO("systemone (clef) admitted%s questions=%zu options=%lld prompt=%zu tok",
             from_peer(req.peer).c_str(), r.questions.size(), (long long)n_opt, r.tokens.size());

    auto ts = std::make_shared<TokenScores>();
    ts->tokens = clef_score_ids(n_opt);
    std::vector<Request> rqs(1);
    rqs[0].prompt = r.tokens;
    rqs[0].token_scores = ts;
    rqs[0].plugin_words = std::move(words);
    if (auto no = run_scoring_requests(req, rqs, {}, /*two_stage=*/false)) return std::move(*no);

    ClefScalars sc;
    sc.prior_logit_scale = opt_.clef_prior_logit_scale;
    sc.joint_logit_scale = opt_.clef_joint_logit_scale;
    sc.residual_gate     = opt_.clef_residual_gate;
    const std::vector<float> logits = clef_logits(ts->logits, n_opt, sc);
    json answers = json::object();
    size_t at = 0;
    for (const ClefQuestion& q : r.questions) {
        std::vector<float> ql(logits.begin() + (std::ptrdiff_t)at,
                              logits.begin() + (std::ptrdiff_t)(at + q.options.size()));
        at += q.options.size();
        json a;
        if (clef_answer(q, ql, &a, &err) < 0) return error_response(err, req.peer);
        answers[q.name] = std::move(a);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{
        { "model", opt_.model_id },
        { "answers", std::move(answers) },
        { "usage", { { "input_tokens", (int64_t)r.tokens.size() }, { "output_tokens", 0 } } } }));
}

/* Laya (laya.h): one engine request a question, each its own sequence with the state in it, as
 * Laya reads them, submitted together so the scheduler runs them in one step. Laya's plugin
 * (arch/laya) declares a pooled output, so each request runs on the embedding path and comes back
 * as its pooled row, whose first k values are the question's option logits. */
HttpResponse Server::handle_laya(const HttpRequest& req) {
    if (!opt_.laya.ok() || !deps_.embed || deps_.embed->dim() < RAD_LAYA_POOLED)
        return error_response(err_internal("this container declares laya but carries no complete "
                                           "decision.laya.* settings or no Laya plugin; convert the "
                                           "checkpoint directory again with rad-convert"), req.peer);
    LayaRequest r;
    ApiError err;
    if (parse_laya_request(req.body, odeps_, lim_, opt_.model_id, opt_.laya, &r, &err) < 0)
        return error_response(err, req.peer);
    const int n = (int)r.questions.size();
    for (const LayaQuestion& q : r.questions)
        if ((int64_t)q.tokens.size() > deps_.embed->max_input())
            return error_response(err_bad("questions", "question " + q.name + " is " +
                                          std::to_string(q.tokens.size()) + " tokens; this "
                                          "deployment runs at most " +
                                          std::to_string(deps_.embed->max_input()) +
                                          " a step (--max-num-batched-tokens)"), req.peer);
    if (auto no = admit(n, req.peer, ApiShape::OpenAI, "questions")) return *no;
    RAD_INFO("systemone (laya) admitted%s questions=%d state=%lld tok",
             from_peer(req.peer).c_str(), n, (long long)r.state_tokens);

    std::vector<Request> rqs((size_t)n);
    std::vector<std::string> names((size_t)n);
    for (int i = 0; i < n; ++i) {
        rqs[(size_t)i].prompt = r.questions[(size_t)i].tokens;
        rqs[(size_t)i].plugin_words = laya_words(r.questions[(size_t)i]);
        rqs[(size_t)i].embed = true;
        names[(size_t)i] = r.questions[(size_t)i].name;
    }
    std::vector<std::vector<float>> embs((size_t)n);
    if (auto no = run_scoring_requests(req, rqs, names, /*two_stage=*/false,
                                       [&](const std::vector<Generation>& gens) {
                                           for (int i = 0; i < n; ++i)
                                               embs[(size_t)i] = gens[(size_t)i].sink->embedding();
                                       }))
        return std::move(*no);

    json answers = json::object();
    for (int i = 0; i < n; ++i) {
        const LayaQuestion& q = r.questions[(size_t)i];
        json a;
        if (laya_answer(q, embs[(size_t)i], opt_.laya, &a, &err) < 0)
            return error_response(err, req.peer);
        answers[q.name] = std::move(a);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{ { "model", opt_.model_id },
                                                        { "answers", std::move(answers) },
                                                        { "usage", laya_usage(r) } }));
}

/* The readout models (readout.h): one engine request a question, each its own prompt with the
 * state in it, submitted together. The readout plugins (arch/readout_bf16, readout_w8a8) declare a
 * pooled output, so each request runs whole on the embedding path and comes back as its pooled
 * row, the 255 readout values of its last token. */
HttpResponse Server::handle_readout(const HttpRequest& req) {
    if (!opt_.readout.ok() || !deps_.embed || deps_.embed->dim() < 255)
        return error_response(err_internal("this container declares the readout but carries no "
                                           "complete decision.readout.* settings or no readout "
                                           "plugin; convert it again with rad-convert --arch "
                                           "readout --set decision.type=readout"), req.peer);
    ReadoutRequest r;
    ApiError err;
    if (parse_readout_request(req.body, odeps_, lim_, opt_.model_id, opt_.readout,
                              deps_.embed->max_input(), &r, &err) < 0)
        return error_response(err, req.peer);
    const int n = (int)r.questions.size();
    if (auto no = admit(n, req.peer, ApiShape::OpenAI, "questions")) return *no;
    RAD_INFO("systemone (readout) admitted%s questions=%d prompt=%lld tok",
             from_peer(req.peer).c_str(), n, (long long)r.input_tokens);
    /* Which prompt each question read, comparable with the release's own tokenisation: FNV-1a
     * over the ids' little-endian int32 bytes. */
    if (log_level() >= Log::Debug)
        for (const ReadoutQuestion& q : r.questions) {
            const uint64_t h = fnv1a64(q.tokens.data(), q.tokens.size() * sizeof(int32_t));
            RAD_DEBUG("systemone (readout) question %s: %zu prompt tokens, ids fnv1a %016llx",
                      q.name.c_str(), q.tokens.size(), (unsigned long long)h);
        }

    std::vector<Request> rqs((size_t)n);
    std::vector<std::string> names((size_t)n);
    for (int i = 0; i < n; ++i) {
        rqs[(size_t)i].prompt = r.questions[(size_t)i].tokens;
        rqs[(size_t)i].media = r.questions[(size_t)i].media;
        rqs[(size_t)i].embed = true;
        names[(size_t)i] = r.questions[(size_t)i].name;
    }
    std::vector<std::vector<float>> embs((size_t)n);
    if (auto no = run_scoring_requests(req, rqs, names, /*two_stage=*/false,
                                       [&](const std::vector<Generation>& gens) {
                                           for (int i = 0; i < n; ++i)
                                               embs[(size_t)i] = gens[(size_t)i].sink->embedding();
                                       }))
        return std::move(*no);

    json answers = json::object();
    for (int i = 0; i < n; ++i) {
        const ReadoutQuestion& q = r.questions[(size_t)i];
        json a;
        if (readout_answer(q, embs[(size_t)i], opt_.readout, &a, &err) < 0)
            return error_response(err, req.peer);
        answers[q.name] = std::move(a);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{
        { "model", opt_.model_id },
        { "answers", std::move(answers) },
        { "usage", { { "input_tokens", r.input_tokens }, { "output_tokens", 0 } } } }));
}

HttpResponse Server::handle_models(const HttpRequest& req) {
    const std::string id = req.param("id");
    /* Runtime LoRA: each loaded adapter is a model of its own, whose parent is the served one. */
    std::vector<std::string> adapters;
    if (opt_.lora_names) adapters = opt_.lora_names();
    const bool is_adapter = !id.empty() && std::find(adapters.begin(), adapters.end(), id) != adapters.end();
    const bool is_variant = !id.empty() && id == opt_.control_vector_variant;
    if (!id.empty() && id != opt_.model_id && !is_adapter && !is_variant) {
        return error_response(err_not_found("model", "no such model: " + id), req.peer);
    }
    ModelCard c;
    c.id = opt_.model_id;
    c.created = started_at_;
    c.max_model_len = opt_.max_ctx;
    /* `root` is a path on this machine -- the one field of the card that describes the server's
     * filesystem, and /v1/models is the first route a keyless scanner reaches. Keyless, it
     * belongs to the operator alone, the rule /diagnostics and the LoRA admin follow; with a
     * key, everyone who can pay the key already owns this model's card. */
    if (!opt_.api_key.empty() || local_operator(req)) c.root = opt_.model_path;
    /* No capabilities member to strip here: capabilities() carries no expert_stats. The engine
     * reports that path in its own info blob, and the splice at /server_info screens it for
     * keyless strangers (admin.cpp, handle_server_info) -- the live guard, this is the map. */
    c.capabilities = capabilities().dump();
    metrics_.observe_http(200);
    std::vector<ModelCard> cards{ c };
    /* The control-vector variant is listed as a child of the model, as an adapter is, so the front
     * names it `base:name` and a client that only picks a model can find it. */
    if (!opt_.control_vector_variant.empty()) {
        ModelCard vc = c;
        vc.id = opt_.control_vector_variant;
        vc.parent = opt_.model_id;
        cards.push_back(vc);
        if (is_variant) return HttpResponse::json_body(200, model_body(vc));
    }
    for (const std::string& a : adapters) {
        ModelCard ac = c;
        ac.id = a;
        ac.parent = opt_.model_id;
        cards.push_back(ac);
        if (is_adapter && a == id) return HttpResponse::json_body(200, model_body(ac));
    }
    return HttpResponse::json_body(200, id.empty() ? models_body(cards) : model_body(c));
}

HttpResponse Server::handle_validate_loras(const HttpRequest& req) {
    auto fail = [&](const char* field, const std::string& why, int status, const char* type) {
        ApiError error = err_bad(field, why);
        error.status = status;
        error.type = type;
        return error_response(error, req.peer);
    };
    if (opt_.api_key.empty() && !local_operator(req))
        return fail("loras", "adapter validation requires operator access", 403, "permission_error");

    bool over = false, deep = false;
    const json body = parse_json_bounded(req.body, 0, &over, &deep);
    if (body.is_discarded() || over || deep || !body.is_object() ||
        !body.contains("model") || !body["model"].is_string() || body["model"] == "")
        return error_response(err_bad("model", "expected a nonempty image model ID"), req.peer);
    const std::string model = body["model"].get<std::string>();
    if (auto it = req.query.find("model"); it != req.query.end() && it->second != model)
        return error_response(err_bad("model", "query and body name different models"), req.peer);
    if (!deps_.front && model != opt_.model_id)
        return fail("model", "unknown model", 404, "not_found_error");
    std::vector<std::pair<std::string, double>> choices;
    std::string field, why;
    if (parse_loras(body, nullptr, &choices, &field, &why) < 0)
        return error_response(err_bad(field.c_str(), why), req.peer);
    if (choices.empty())
        return error_response(err_bad("loras", "expected at least one adapter"), req.peer);

    if (!opt_.gen_lora_validate)
        return error_response(err_not_implemented("this model has no generator adapter slots"), req.peer);
    if (auto no = admit(1, req.peer)) return *no;
    AdmissionGuard admission(this);
    const int status = opt_.gen_lora_validate(choices, &why);
    if (status == RAD_E_FULL) return error_response(err_overloaded(why), req.peer);
    if (status == RAD_E_NOTFOUND) return fail("loras", why, 404, "not_found_error");
    if (status == RAD_E_STATE) return fail("loras", why, 409, "conflict_error");
    if (status == RAD_E_IO || status == RAD_E_NOMEM)
        return fail("loras", why, 503, "service_unavailable");
    if (status < 0) return error_response(err_bad("loras", why), req.peer);
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(json{{"model", model},
                                                       {"compatibility", "compatible"}}));
}

/* A generator's adapter files: what `loras` and <lora:...> tags may name. */
HttpResponse Server::handle_loras(const HttpRequest& req) {
    if (!opt_.gen_loras) {
        return error_response(
            err_not_found("", "this server takes no adapters in image or video requests (--lora, "
                              "--lora-dir)"),
            req.peer);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(
        200, json_dump(json{ { "object", "list" }, { "data", lora::listing(opt_.gen_loras()) } }));
}

/* Runtime LoRA admin, vLLM's routes and bodies: {"lora_name", "lora_path"} to load, {"lora_name"}
 * to unload. The path is read on this machine, so without --api-key only a loopback client may
 * ask, the rule /diagnostics follows. */
HttpResponse Server::handle_lora_admin(const HttpRequest& req, bool load) {
    auto fail = [&](int status, const char* type, const std::string& msg) {
        ApiError e;
        e.status = status;
        e.type = type;
        e.message = msg;
        return error_response(e, req.peer);
    };
    if (!opt_.lora_load || !opt_.lora_unload)
        return fail(404, "not_found_error", "this server was started without runtime LoRA (--lora or "
                                            "--max-loras)");
    if (opt_.api_key.empty() && !local_operator(req))
        /* A cross-origin browser counts as neither loopback nor local: the victim's own browser
         * is loopback to this port, and that is exactly how a hostile page would reach here —
         * under DNS rebinding it even arrives with a matching Host unless the Host names the
         * loopback, and through a localhost proxy every remote client does. Reading a path on
         * this machine is a local operator's act. */
        return fail(403, "permission_error", "loading an adapter reads a path on this machine, and a "
                                             "server started without --api-key takes it only from a "
                                             "loopback client naming this machine");
    /* Bounded like a generation body: this parses client text the same way, and a deep bracket
     * nest would overflow this worker's stack when the tree is torn down. */
    bool over = false, deep = false;
    const json j = parse_json_bounded(req.body, 0, &over, &deep);
    if (j.is_discarded() || over || deep || !j.is_object() || !j.contains("lora_name") ||
        !j["lora_name"].is_string())
        return fail(400, "invalid_request_error", "the body must be a JSON object with lora_name");
    const std::string name = j["lora_name"].get<std::string>();
    if (name.empty() || name == opt_.model_id)
        return fail(400, "invalid_request_error", "lora_name must be non-empty and not the served model's name");
    if (load && !opt_.control_vector_variant.empty() && name == opt_.control_vector_variant)
        return fail(400, "invalid_request_error",
                    "lora_name '" + name + "' is this model's control-vector variant "
                    "(--control-vector-variant), so a request naming it could mean either");
    std::string err;
    int s;
    int in_flight = 0;
    if (load) {
        if (!j.contains("lora_path") || !j["lora_path"].is_string())
            return fail(400, "invalid_request_error", "load_lora_adapter needs lora_path");
        s = opt_.lora_load(name, j["lora_path"].get<std::string>(), &err);
    } else {
        s = opt_.lora_unload(name, &err, &in_flight);
    }
    /* 409 for a load of a name that is still draining: the old adapter's requests are running. */
    if (s == RAD_E_NOTFOUND) return fail(404, "not_found_error", err);
    if (s == RAD_E_STATE) return fail(409, "conflict_error", err);
    if (s == RAD_E_FULL) return fail(503, "service_unavailable", err);
    if (s < 0) return fail(400, "invalid_request_error", err.empty() ? std::string(rad_strerror(s)) : err);
    /* An unload of an adapter in use drains it (lora/slots.h): accepted, not done. New requests
     * naming it are refused as an unknown model and it is off /v1/models; the requests counted
     * here finish, and the last of them frees the slot. Asking again answers with the count as it
     * is then, and 404 once it is gone. */
    if (!load && in_flight > 0) {
        metrics_.observe_http(202);
        return HttpResponse::json_body(202, json{ { "action", "draining" }, { "lora_name", name },
                                                  { "in_flight", in_flight } }.dump());
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json{ { "status", "ok" }, { "lora_name", name },
                                              { "action", load ? "loaded" : "unloaded" } }.dump());
}

HttpResponse Server::handle_metrics(const HttpRequest&) {
    if (deps_.sched) metrics_.sample(deps_.sched->metrics());
    if (deps_.handoff.stats) metrics_.sample_handoff(deps_.handoff.stats());
    metrics_.set_queue_depth(in_flight_.load(std::memory_order_relaxed));
    HttpResponse r;
    r.status = 200;
    /* The exposition format version belongs in the content type: Prometheus parses by it, and
     * without it some scrapers fall back to OpenMetrics and fail. */
    r.content_type = "text/plain; version=0.0.4; charset=utf-8";
    r.body = metrics_.render();
    return r;
}

}  /* namespace server */
}  /* namespace rad */
