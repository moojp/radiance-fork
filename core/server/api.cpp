/* api.cpp -- the server side of rad_api.h: plugin-owned routes and their host services.
 *
 * A route handler runs on the HTTP worker thread, exactly where the built-in handlers run, so it
 * may block on score()/embed()/generate() the way /v1/systemone blocks on its engine requests. The host
 * context lives for that one call; nothing here is retained by the plugin.
 */
#include "server_priv.h"

#include "mm/processor.h"
#include "oai.h"
#include "text/tokenizer.h"
#include "util/json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace rad {
namespace server {

namespace {

constexpr int64_t kMaxPluginPrompts = 1024;
constexpr int64_t kMaxPluginTokens = 1 << 20;
constexpr int64_t kMaxPluginCandidates = 4096;
constexpr int64_t kMaxPluginMedia = 64;
constexpr int64_t kMaxPluginWords = 1 << 16;

/* Copy a plugin struct up to the size it states, and no further than ours. The copy is zeroed so a
 * field the plugin predates reads as its zero default, and the required prefix is checked before
 * any field the service uses. */
template <class T>
bool copy_bounded(const T* src, T* out, size_t min_bytes) {
    if (!src) return false;
    const size_t n = src->struct_size;
    if (n < min_bytes || n < sizeof(src->struct_size)) return false;
    const size_t take = std::min(n, sizeof(T));
    std::memset(out, 0, sizeof(T));
    std::memcpy(out, src, take);
    out->struct_size = (uint32_t)sizeof(T);
    return true;
}

constexpr size_t kPromptMin         = sizeof(RadApiPrompt);
constexpr size_t kMediaMin          = sizeof(RadApiMedia);
constexpr size_t kScoreMin          = sizeof(RadApiScore);
constexpr size_t kEmbedMin          = sizeof(RadApiEmbed);
constexpr size_t kGenerateMin       = sizeof(RadApiGenerate);
constexpr size_t kGenerateScoredMin = sizeof(RadApiGenerateScored);

bool copy_media_array(const RadApiMedia* src, int64_t n_media,
                      std::vector<RadApiMedia>* media_out) {
    if (n_media < 0 || n_media > kMaxPluginMedia) return false;
    if (n_media > 0 && !src) return false;
    media_out->assign((size_t)n_media, RadApiMedia{});
    for (int64_t i = 0; i < n_media; ++i) {
        if (!copy_bounded(&src[i], &(*media_out)[(size_t)i], kMediaMin)) return false;
        if ((*media_out)[(size_t)i].kind < RAD_API_MEDIA_IMAGE ||
            (*media_out)[(size_t)i].kind > RAD_API_MEDIA_AUDIO)
            return false;
    }
    return true;
}

/* One prompt and its media array, copied into caller-owned storage. The text/tokens/candidates/
 * words pointers still point into the plugin's request; their counts are checked separately. */
bool copy_prompt(const RadApiPrompt* src, RadApiPrompt* out,
                 std::vector<RadApiMedia>* media_out) {
    if (!copy_bounded(src, out, kPromptMin)) return false;
    if (!copy_media_array(out->media, out->n_media, media_out)) return false;
    out->media = media_out->empty() ? nullptr : media_out->data();
    return true;
}

template <class Less>
std::vector<RadApiPair> pairs_of(const std::map<std::string, std::string, Less>& in) {
    std::vector<RadApiPair> out;
    out.reserve(in.size());
    for (const auto& kv : in) out.push_back(RadApiPair{ kv.first.c_str(), kv.second.c_str() });
    return out;
}

int append_body(void* writer, const char* data, int64_t len) {
    if (!writer || len < 0 || (!data && len)) return RAD_E_INVAL;
    auto* out = static_cast<std::string*>(writer);
    if (len) out->append(data, (size_t)len);
    return RAD_OK;
}

struct ResponseMeta {
    std::string content_type;
    std::vector<std::pair<std::string, std::string>> headers;
};

int set_content_type(void* writer, const char* type) {
    if (!writer) return RAD_E_INVAL;
    static_cast<ResponseMeta*>(writer)->content_type = type ? type : "";
    return RAD_OK;
}

int add_header(void* writer, const char* name, const char* value) {
    if (!writer || !name || !name[0]) return RAD_E_INVAL;
    static_cast<ResponseMeta*>(writer)->headers.emplace_back(name, value ? value : "");
    return RAD_OK;
}

/* The HTTP status for a service return when the service did not name one. */
int status_for(int rc) {
    switch (rc) {
        case RAD_E_INVAL:       return 400;
        case RAD_E_NOTFOUND:    return 404;
        case RAD_E_FULL:        return 429;
        case RAD_E_UNSUPPORTED: return 501;
        case RAD_E_CANCELLED:   return 499;
        default:                return 500;
    }
}

/* The engine's refusal, as the plugin service reports it: the HTTP response was already built by
 * the scoring path, so take its status and message rather than inventing another. */
void take_response_error(const HttpResponse& r, std::string* err, int* status) {
    if (status) *status = r.status;
    if (!err) return;
    try {
        const json j = json::parse(r.body);
        if (j.contains("error") && j["error"].contains("message"))
            *err = j["error"]["message"].get<std::string>();
        else
            *err = r.body;
    } catch (...) {
        *err = r.body;
    }
}

}  /* namespace */

/* One route handler's host state. The route lambda creates it on the stack and passes it to the
 * plugin through RadApiHost::ctx; every service below casts it back. */
struct PluginApiCtx {
    Server*           srv = nullptr;
    const HttpRequest* req = nullptr;
    std::string       error;
    int               http_status = 0;

    PluginApiCtx(Server* s, const HttpRequest* r) : srv(s), req(r) {}

    static PluginApiCtx* of(void* ctx) { return static_cast<PluginApiCtx*>(ctx); }

    void fail(int status, std::string why) {
        error = std::move(why);
        http_status = status;
    }
    static int64_t tokenize(void* ctx, const char* text, int add_special, int parse_special,
                            int32_t* out, int64_t cap) {
        auto* a = of(ctx);
        if (!a || !a->srv || !a->srv->deps_.tok) {
            if (a) a->fail(500, "this server has no tokenizer");
            return RAD_E_STATE;
        }
        if (!text) {
            a->fail(400, "text is null");
            return RAD_E_INVAL;
        }
        if (cap < 0) {
            a->fail(400, "cap is negative");
            return RAD_E_INVAL;
        }
        a->error.clear();
        a->http_status = 0;
        const std::vector<int32_t> ids =
            a->srv->deps_.tok->encode(text, add_special != 0, parse_special != 0);
        if (out && (int64_t)ids.size() <= cap)
            std::copy(ids.begin(), ids.end(), out);
        return (int64_t)ids.size();
    }

    static int64_t tokenize_media(void* ctx, const char* text, const RadApiMedia* media,
                                  int64_t n_media, int32_t* out, int64_t cap) {
        auto* a = of(ctx);
        if (!a || !a->srv || !a->srv->deps_.tok) {
            if (a) a->fail(500, "this server has no tokenizer");
            return RAD_E_STATE;
        }
        if (!text) {
            a->fail(400, "text is null");
            return RAD_E_INVAL;
        }
        if (cap < 0) {
            a->fail(400, "cap is negative");
            return RAD_E_INVAL;
        }
        a->error.clear();
        a->http_status = 0;
        std::vector<RadApiMedia> media_copy;
        if (!copy_media_array(media, n_media, &media_copy)) {
            a->fail(400, "media is negative, too many, short, or invalid");
            return RAD_E_INVAL;
        }
        RadApiPrompt p{};
        p.struct_size = sizeof p;
        p.text = text;
        p.media = media_copy.empty() ? nullptr : media_copy.data();
        p.n_media = n_media;
        std::vector<int32_t> tokens;
        std::shared_ptr<mm::PromptMedia> prompt_media;
        std::string err;
        int status = 0;
        const int rc = prepare_prompt(a->srv, p, &tokens, &prompt_media, &err, &status);
        if (rc < 0) {
            a->fail(status > 0 ? status : 500, err);
            return rc;
        }
        if (out && (int64_t)tokens.size() <= cap)
            std::copy(tokens.begin(), tokens.end(), out);
        return (int64_t)tokens.size();
    }

    static int32_t token_id(void* ctx, const char* text) {
        auto* a = of(ctx);
        if (!a || !a->srv || !a->srv->deps_.tok) {
            if (a) a->fail(500, "this server has no tokenizer");
            return -1;
        }
        if (!text) {
            a->fail(400, "text is null");
            return -1;
        }
        a->error.clear();
        a->http_status = 0;
        return a->srv->deps_.tok->token_id(text);
    }

    static int64_t detokenize(void* ctx, const int32_t* ids, int64_t n, char* out, int64_t cap) {
        auto* a = of(ctx);
        if (!a || !a->srv || !a->srv->deps_.tok) {
            if (a) a->fail(500, "this server has no tokenizer");
            return RAD_E_STATE;
        }
        if (n < 0 || n > kMaxPluginTokens || (n > 0 && !ids) || cap < 0) {
            a->fail(400, "invalid token span or buffer size");
            return RAD_E_INVAL;
        }
        a->error.clear();
        a->http_status = 0;
        std::vector<int32_t> tokens;
        if (n > 0) tokens.assign(ids, ids + n);
        const std::string text = a->srv->deps_.tok->decode(tokens);
        if (out && (int64_t)text.size() <= cap)
            std::memcpy(out, text.data(), text.size());
        return (int64_t)text.size();
    }

    template <class Run, class Fn, class Method>
    static int dispatch(void* ctx, const char* what, const Run* run, Fn on, void* user,
                        Method method) {
        auto* a = of(ctx);
        if (!a || !a->srv || !a->req) {
            if (a) a->fail(500, "no server for this route");
            return RAD_E_STATE;
        }
        if (!run) {
            a->fail(400, std::string(what) + " run is null");
            return RAD_E_INVAL;
        }
        a->error.clear();
        a->http_status = 0;
        return (a->srv->*method)(*a->req, *run, on, user, &a->error, &a->http_status);
    }

    static int score(void* ctx, const RadApiScore* run, RadApiScoreFn on, void* user) {
        return dispatch(ctx, "score", run, on, user, &Server::plugin_score);
    }

    static int embed(void* ctx, const RadApiEmbed* run, RadApiEmbedFn on, void* user) {
        return dispatch(ctx, "embed", run, on, user, &Server::plugin_embed);
    }

    static int generate(void* ctx, const RadApiGenerate* run, RadApiTokenFn on, void* user) {
        return dispatch(ctx, "generate", run, on, user, &Server::plugin_generate);
    }

    static int generate_scored(void* ctx, const RadApiGenerateScored* run, RadApiTokenScoreFn on,
                               void* user) {
        return dispatch(ctx, "generate_scored", run, on, user, &Server::plugin_generate_scored);
    }

    static int64_t grammar_from_schema(void* ctx, const char* schema_json, char* out,
                                       int64_t cap) {
        auto* a = of(ctx);
        if (!a || !a->srv) {
            if (a) a->fail(500, "no server for this route");
            return RAD_E_STATE;
        }
        if (!schema_json || !a->srv->deps_.grammar) {
            a->fail(501, "this server has no JSON-schema grammar compiler");
            return RAD_E_UNSUPPORTED;
        }
        if (cap < 0) {
            a->fail(400, "cap is negative");
            return RAD_E_INVAL;
        }
        a->error.clear();
        a->http_status = 0;
        try {
            const json schema = json::parse(schema_json);
            std::string gbnf, why;
            if (a->srv->deps_.grammar->from_json_schema(schema, gbnf, why) < 0) {
                a->fail(400, "the JSON schema cannot be compiled: " + why);
                return RAD_E_INVAL;
            }
            if (out && (int64_t)gbnf.size() <= cap)
                std::memcpy(out, gbnf.data(), gbnf.size());
            return (int64_t)gbnf.size();
        } catch (const std::exception& e) {
            a->fail(400, std::string("the JSON schema is invalid: ") + e.what());
            return RAD_E_INVAL;
        }
    }

    static int read_pdf(void* ctx, const uint8_t* pdf, int64_t pdf_len, int64_t page_pixels,
                        int64_t max_pages, RadApiPdfPageFn on, void* user) {
        auto* a = of(ctx);
        if (!a || !a->srv) {
            if (a) a->fail(500, "no server for this route");
            return RAD_E_STATE;
        }
        if (!pdf || pdf_len <= 0 || page_pixels < 0 || max_pages <= 0 || !on) {
            a->fail(400, "invalid PDF input, pixel budget, page limit, or callback");
            return RAD_E_INVAL;
        }
        a->error.clear();
        a->http_status = 0;
        DocReader* reader = a->srv->odeps_.docs;
        if (!reader) {
            a->fail(501, "PDF reading is not enabled on this server (enable documents)");
            return RAD_E_UNSUPPORTED;
        }
        const DocOptions& o = reader->options();
        if (o.max_bytes > 0 && pdf_len > o.max_bytes) {
            a->fail(400, "the PDF is over " + std::to_string(o.max_bytes >> 20) +
                             " MiB, the most this server reads (--document-max-mib)");
            return RAD_E_INVAL;
        }
        const int64_t limit = o.max_pages > 0 ? std::min(max_pages, o.max_pages) : max_pages;
        std::vector<uint8_t> bytes(pdf, pdf + pdf_len);
        std::shared_ptr<const DocPages> pages;
        DocError de = DocError::None;
        int64_t n_in_doc = 0;
        std::string why;
        const int rc = reader->read(bytes, page_pixels, limit, &pages, &de, &n_in_doc, &why);
        if (rc != RAD_OK) {
            switch (de) {
            case DocError::NoReader:
                a->fail(501, why.empty() ? "no rad-pdf reader available" : why);
                return RAD_E_UNSUPPORTED;
            case DocError::TooManyPages:
                a->fail(400, "the PDF has " + std::to_string(n_in_doc) + " pages; at most " +
                                 std::to_string(limit) + " allowed");
                return RAD_E_INVAL;
            case DocError::Internal:
                a->fail(500, why.empty() ? "internal PDF reader error" : why);
                return RAD_E_STATE;
            default:
                a->fail(400, why.empty() ? "the PDF could not be read" : why);
                return RAD_E_INVAL;
            }
        }
        for (size_t i = 0; i < pages->size(); ++i) {
            const DocPage& pg = (*pages)[i];
            const int cb = on(user, (int64_t)i, pg.png.empty() ? nullptr : pg.png.data(),
                              (int64_t)pg.png.size(), pg.w, pg.h, pg.text.c_str());
            if (cb < 0) {
                a->fail(500, std::string("the PDF page callback stopped delivery: ") +
                                 rad_strerror(cb));
                return cb;
            }
        }
        return RAD_OK;
    }

    static int peer_gone(void* ctx) {
        auto* a = of(ctx);
        return a && a->req ? (a->req->peer_gone() ? 1 : 0) : 0;
    }

    static const char* last_error(void* ctx) {
        auto* a = of(ctx);
        return a ? a->error.c_str() : "";
    }

    static int decode_media_part(const Server* srv, const RadApiMedia& m, int64_t i,
                                 MediaKind* kind_out, std::vector<uint8_t>* bytes_out,
                                 std::string* err, int* http_status) {
        const std::string field = "media[" + std::to_string(i) + "]";
        if (!m.data) {
            *err = field + ": data is null";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        ApiError e;
        if (decode_media_url(m.data, field, bytes_out, &e) < 0) {
            *err = e.message;
            *http_status = e.status;
            return RAD_E_INVAL;
        }
        MediaKind kind;
        if (m.kind == RAD_API_MEDIA_IMAGE) kind = MediaKind::Image;
        else if (m.kind == RAD_API_MEDIA_VIDEO) kind = MediaKind::Video;
        else if (m.kind == RAD_API_MEDIA_AUDIO) kind = MediaKind::Audio;
        else {
            *err = field + ": unknown media kind " + std::to_string(m.kind);
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (!srv->odeps_.mm || !srv->odeps_.mm->accepts(kind)) {
            *err = field + ": this deployment has no encoder for that media kind";
            *http_status = 501;
            return RAD_E_UNSUPPORTED;
        }
        *kind_out = kind;
        return RAD_OK;
    }

    /* One prompt's tokens, with its media parts processed and placed. `media` is the request's
     * shared PromptMedia, which the engine hands to every prompt in the scoring batch. */
    static int prepare_prompt(Server* srv, const RadApiPrompt& p, std::vector<int32_t>* tokens,
                              std::shared_ptr<mm::PromptMedia>* media, std::string* err,
                              int* http_status) {
        *tokens = {};
        if (p.n_media < 0 || p.n_media > kMaxPluginMedia ||
            (p.n_media > 0 && !p.media)) {
            *err = "media is negative, too many, or missing";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_tokens < 0 || p.n_tokens > kMaxPluginTokens ||
            (p.n_tokens > 0 && !p.tokens)) {
            *err = "the token span is negative, too long, or missing";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.text) {
            if (p.n_media > 0) {
                std::vector<std::pair<MediaKind, std::vector<uint8_t>>> parts;
                MediaOpts opts;
                parts.reserve((size_t)p.n_media);
                for (int64_t i = 0; i < p.n_media; ++i) {
                    MediaKind kind;
                    std::vector<uint8_t> bytes;
                    const int rc = decode_media_part(srv, p.media[i], i, &kind, &bytes, err,
                                                     http_status);
                    if (rc < 0) return rc;
                    if (p.media[i].max_pixels > opts.max_pixels) opts.max_pixels = p.media[i].max_pixels;
                    parts.push_back({ kind, std::move(bytes) });
                }
                PromptInput in;
                ApiError e;
                if (tokenize_with_media(p.text, srv->odeps_, parts, opts, &in, &e) < 0) {
                    *err = e.message;
                    *http_status = e.status;
                    return RAD_E_INVAL;
                }
                *tokens = std::move(in.tokens);
                *media = std::move(in.media);
                return RAD_OK;
            }
            *tokens = srv->deps_.tok->encode(p.text, false, true);
            return RAD_OK;
        }
        if (!p.tokens || p.n_tokens <= 0) {
            *err = p.n_media > 0 ? "media needs a text prompt or pre-tokenized tokens"
                                 : "a prompt must carry text or tokens";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        const int64_t n_vocab = srv->opt_.meta && srv->opt_.meta->n_vocab > 0
                                  ? srv->opt_.meta->n_vocab
                                  : srv->deps_.tok->vocab_info().n_tokens;
        if (n_vocab > 0)
            for (int64_t i = 0; i < p.n_tokens; ++i)
                if (p.tokens[i] < 0 || p.tokens[i] >= n_vocab) {
                    *err = "a prompt token is outside the vocabulary";
                    *http_status = 400;
                    return RAD_E_INVAL;
                }
        if (p.n_media > 0) {
            if (p.n_media_offsets != p.n_media || !p.media_offsets) {
                *err = "media needs one token offset a part";
                *http_status = 400;
                return RAD_E_INVAL;
            }
            size_t n_images = 0;
            for (int64_t i = 0; i < p.n_media; ++i)
                n_images += p.media[i].kind == RAD_API_MEDIA_IMAGE ? 1 : 0;
            auto pm = std::make_shared<mm::PromptMedia>();
            for (int64_t i = 0; i < p.n_media; ++i) {
                const RadApiMedia& m = p.media[i];
                const std::string field = "media[" + std::to_string(i) + "]";
                MediaKind kind;
                std::vector<uint8_t> bytes;
                const int rc = decode_media_part(srv, m, i, &kind, &bytes, err, http_status);
                if (rc < 0) return rc;
                MediaOpts opts;
                if (m.max_pixels > opts.max_pixels) opts.max_pixels = m.max_pixels;
                if (kind == MediaKind::Image) opts.several_pictures = n_images > 1;
                std::shared_ptr<mm::Item> item;
                std::string why;
                const int s = srv->odeps_.mm->prepare(kind, bytes, opts, &item, &why);
                if (s < 0 || !item) {
                    *err = field + ": the media could not be used: " +
                           (why.empty() ? std::string(rad_strerror(s)) : why);
                    *http_status = 400;
                    return s < 0 ? s : RAD_E_INVAL;
                }
                const int64_t at = p.media_offsets[i];
                if (at < 0 || at + (int64_t)item->expand.size() > p.n_tokens) {
                    *err = field + ": media token offset is outside the prompt";
                    *http_status = 400;
                    return RAD_E_INVAL;
                }
                for (size_t j = 0; j < item->expand.size(); ++j)
                    if (p.tokens[at + (int64_t)j] != item->expand[j]) {
                        *err = field + ": media token run does not match the prompt";
                        *http_status = 400;
                        return RAD_E_INVAL;
                    }
                mm::Placed placed;
                placed.item = item;
                placed.tok = (int32_t)at;
                pm->items.push_back(std::move(placed));
            }
            /* A text prompt gets this from tokenize_with_media; a pre-tokenized prompt (the
             * plugin score/generate path) must build the same runs, or the scheduler's media
             * staging finds no run and the prompt keeps its placeholder embeddings. */
            pm->layout();
            *media = std::move(pm);
        }
        *tokens = std::vector<int32_t>(p.tokens, p.tokens + p.n_tokens);
        return RAD_OK;
    }

    template <class OnToken>
    static int run_generate(Server* srv, const HttpRequest& req, const RadApiPrompt& prompt,
                            int64_t max_tokens_in, const char* grammar, Request rq,
                            RadApiGenerateScoredResult* result, OnToken&& on_token,
                            std::string* err, int* http_status) {
        if (prompt.n_words < 0 || prompt.n_words > kMaxPluginWords ||
            (prompt.n_words > 0 && !prompt.words) ||
            (prompt.n_words > 0 &&
             (srv->opt_.plugin_words <= 0 || prompt.n_words > srv->opt_.plugin_words))) {
            *err = "the prompt's plugin words do not fit this model";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        std::vector<int32_t> tokens;
        std::shared_ptr<mm::PromptMedia> media;
        const int rc = prepare_prompt(srv, prompt, &tokens, &media, err, http_status);
        if (rc < 0) return rc;
        if (tokens.empty()) {
            *err = "the prompt tokenized to nothing";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        int64_t max_tokens = max_tokens_in;
        if (max_tokens == 0) {
            max_tokens = srv->opt_.default_max_tokens > 0
                           ? srv->opt_.default_max_tokens
                           : srv->opt_.max_ctx > (int64_t)tokens.size()
                               ? srv->opt_.max_ctx - (int64_t)tokens.size()
                               : 64;
        }
        if (max_tokens > 0x7fffffffLL) max_tokens = 0x7fffffffLL;
        if (srv->opt_.max_tokens_cap > 0 && max_tokens > srv->opt_.max_tokens_cap)
            max_tokens = srv->opt_.max_tokens_cap;

        if (grammar && grammar[0]) {
            if (!srv->deps_.grammar) {
                *err = "this server has no grammar compiler";
                *http_status = 501;
                return RAD_E_UNSUPPORTED;
            }
            std::string why;
            rq.sp.grammar = grammar;
            if (srv->deps_.grammar->compile(rq.sp.grammar, &rq.sp.grammar_program, why) < 0) {
                *err = "the grammar cannot be run: " + why;
                *http_status = 400;
                return RAD_E_INVAL;
            }
        }

        if (auto no = srv->admit(1, req.peer, ApiShape::OpenAI, "prompt")) {
            take_response_error(*no, err, http_status);
            return RAD_E_STATE;
        }
        Server::AdmissionGuard guard(srv, 1);

        /* Allocate before submission: once the scheduler holds the sink, an exception must not
         * unwind past it without cancelling and reaping. */
        std::vector<SinkToken> out(64);
        auto sink = std::make_shared<Sink>(8192);
        rq.prompt = std::move(tokens);
        rq.media = media;
        rq.max_tokens = (int32_t)max_tokens;
        if (prompt.words && prompt.n_words > 0)
            rq.plugin_words.assign(prompt.words, prompt.words + prompt.n_words);
        rq.sink = sink.get();
        const uint64_t id = srv->deps_.sched->submit(std::move(rq));
        if (!id) {
            *err = "the scheduler refused the prompt";
            *http_status = 500;
            return RAD_E_STATE;
        }
        sink->id = id;

        int callback_status = RAD_OK;
        bool cancelled = false;
        int64_t emitted = 0;
        auto consume = [&](size_t n) {
            for (size_t i = 0; i < n && callback_status == RAD_OK && !cancelled; ++i) {
                int cb;
                try {
                    cb = on_token(*sink, out[i], emitted == 0);
                } catch (...) {
                    cb = RAD_E_STATE;
                }
                ++emitted;
                if (cb < 0) {
                    callback_status = cb;
                    cancelled = true;
                    sink->request_cancel();
                    srv->deps_.sched->cancel(id);
                }
            }
        };
        for (;;) {
            const size_t n = sink->read(out.data(), out.size());
            consume(n);
            if (sink->done()) break;
            if (!cancelled && (req.peer_gone() || srv->stopping_.load())) {
                cancelled = true;
                sink->request_cancel();
                srv->deps_.sched->cancel(id);
            }
            sink->wait();
        }
        /* A producer publishes its last tokens and then the terminal state; drain what remains
         * after done() so a token written in that window is not lost. */
        for (;;) {
            const size_t n = sink->read(out.data(), out.size());
            if (!n) break;
            consume(n);
        }
        const Finish finish = sink->finish_reason();
        const int engine_status = sink->status();
        const char* why = sink->why();
        srv->deps_.sched->reap(id);

        if (result) {
            const int32_t reason =
                callback_status < 0 || cancelled ? RAD_API_FINISH_CANCELLED
                : finish == Finish::Error         ? RAD_API_FINISH_ERROR
                : finish == Finish::Length        ? RAD_API_FINISH_LENGTH
                : finish == Finish::Cancelled     ? RAD_API_FINISH_CANCELLED
                                                  : RAD_API_FINISH_STOP;
            result->finish_reason = reason;
            result->completion_tokens = emitted;
        }

        if (callback_status < 0) {
            *err = std::string("the token callback stopped the generation: ") +
                   rad_strerror(callback_status);
            *http_status = 500;
            return callback_status;
        }
        if (cancelled) {
            *err = "the generation was cancelled";
            *http_status = 499;
            return RAD_E_CANCELLED;
        }
        if (finish == Finish::Error) {
            *err = engine_status < 0 ? engine_failure(*sink)
                   : why && *why     ? why
                                     : "the engine failed the generation";
            *http_status = 500;
            return engine_status < 0 ? engine_status : RAD_E_STATE;
        }
        if (finish == Finish::Cancelled) {
            *err = "the engine cancelled the generation";
            *http_status = 499;
            return RAD_E_CANCELLED;
        }
        return RAD_OK;
    }

    RadApiHost host() {
        RadApiHost h{};
        h.struct_size = sizeof h;
        h.ctx = this;
        h.meta = srv ? srv->opt_.meta : nullptr;
        h.model_id = srv ? srv->opt_.model_id.c_str() : "";
        h.max_ctx = srv ? srv->opt_.max_ctx : 0;
        h.max_seqs = srv ? srv->opt_.max_seqs : 0;
        h.n_vocab = h.meta && h.meta->n_vocab > 0 ? h.meta->n_vocab
                  : srv && srv->deps_.tok ? srv->deps_.tok->vocab_info().n_tokens
                  : -1;
        h.slot = srv ? srv->opt_.plugin_slot : -1;
        h.tokenize = &PluginApiCtx::tokenize;
        h.detokenize = &PluginApiCtx::detokenize;
        h.token_id = &PluginApiCtx::token_id;
        h.score = &PluginApiCtx::score;
        h.embed = &PluginApiCtx::embed;
        h.generate = &PluginApiCtx::generate;
        h.generate_scored = &PluginApiCtx::generate_scored;
        h.tokenize_media = &PluginApiCtx::tokenize_media;
        h.grammar_from_schema = &PluginApiCtx::grammar_from_schema;
        h.read_pdf = &PluginApiCtx::read_pdf;
        h.peer_gone = &PluginApiCtx::peer_gone;
        h.last_error = &PluginApiCtx::last_error;
        h.eos = srv && srv->deps_.tok ? srv->deps_.tok->eos() : -1;
        h.bos = srv && srv->deps_.tok ? srv->deps_.tok->bos() : -1;
        return h;
    }
};

HttpResponse Server::handle_plugin_api(const HttpRequest& req, const RadApiRoute& route) {
    if ((route.flags & RAD_API_ROUTE_GUARDED) && opt_.api_key.empty() && !local_operator(req))
        return error_response(
            err_forbidden("without --api-key, this plugin route runs only from a loopback client "
                          "naming this machine; start the server with --api-key to reach it from "
                          "elsewhere"),
            req.peer);

    PluginApiCtx ctx(this, &req);
    const std::vector<RadApiPair> headers = pairs_of(req.headers);
    const std::vector<RadApiPair> query = pairs_of(req.query);
    const std::vector<RadApiPair> params = pairs_of(req.params);

    RadApiRequest r{};
    r.struct_size = sizeof r;
    r.method = req.method.c_str();
    r.path = req.path.c_str();
    r.body = req.body.c_str();
    r.body_len = (int64_t)req.body.size();
    r.headers = headers.empty() ? nullptr : headers.data();
    r.n_headers = (int64_t)headers.size();
    r.query = query.empty() ? nullptr : query.data();
    r.n_query = (int64_t)query.size();
    r.params = params.empty() ? nullptr : params.data();
    r.n_params = (int64_t)params.size();
    r.peer = req.peer.c_str();
    r.authenticated = req.authenticated ? 1 : 0;
    r.raw_peer = req.raw_peer.c_str();

    std::string body;
    ResponseMeta meta;
    RadApiResponse res{};
    res.struct_size = sizeof res;
    res.meta_writer = &meta;
    res.set_content_type = &set_content_type;
    res.add_header = &add_header;
    res.writer = &body;
    res.write = &append_body;

    const RadApiHost host = ctx.host();
    int rc = RAD_E_STATE;
    try {
        rc = route.handle(&host, &r, &res);
    } catch (const std::exception& e) {
        ctx.fail(500, std::string("the route threw: ") + e.what());
    } catch (...) {
        ctx.fail(500, "the route threw");
    }
    if (rc < 0) {
        ApiError e = ctx.error.empty() ? err_internal(rad_strerror(rc)) : err_internal(ctx.error);
        e.status = ctx.http_status > 0 ? ctx.http_status : status_for(rc);
        e.type = e.status == 400 ? "invalid_request_error"
               : e.status == 404 ? "not_found_error"
               : e.status == 429 ? "rate_limit_error"
               : e.status == 501 ? "not_implemented_error"
               : "internal_server_error";
        return error_response(e, req.peer);
    }

    HttpResponse out;
    out.status = res.status > 0 ? res.status : 200;
    out.content_type = !meta.content_type.empty() ? meta.content_type
                                                  : "application/json; charset=utf-8";
    out.body = std::move(body);
    out.headers = std::move(meta.headers);
    metrics_.observe_http(out.status);
    return out;
}

int Server::plugin_score(const HttpRequest& req, const RadApiScore& run_in, RadApiScoreFn on,
                         void* user, std::string* err, int* http_status) {
    if (!deps_.sched || !deps_.tok) {
        *err = "this server has no engine attached";
        *http_status = 501;
        return RAD_E_UNSUPPORTED;
    }
    RadApiScore run{};
    if (!copy_bounded(&run_in, &run, kScoreMin)) {
        *err = "the score struct is shorter than this ABI reads";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (!run.prompts || run.n_prompts <= 0 || run.n_prompts > kMaxPluginPrompts) {
        *err = "score needs between 1 and " + std::to_string(kMaxPluginPrompts) + " prompts";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (!on) {
        *err = "score needs a result callback";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (run.trunk < 0) {
        *err = "trunk is negative";
        *http_status = 400;
        return RAD_E_INVAL;
    }

    std::vector<std::vector<int32_t>> prompts, candidates, words;
    std::vector<std::string> names;
    std::shared_ptr<mm::PromptMedia> media;
    int64_t input_tokens = 0;
    prompts.reserve((size_t)run.n_prompts);
    candidates.reserve((size_t)run.n_prompts);
    words.reserve((size_t)run.n_prompts);
    names.reserve((size_t)run.n_prompts);

    for (int64_t i = 0; i < run.n_prompts; ++i) {
        RadApiPrompt p{};
        std::vector<RadApiMedia> prompt_media_copy;
        if (!copy_prompt(&run.prompts[i], &p, &prompt_media_copy)) {
            *err = "prompt " + std::to_string(i) + " has a short struct or invalid media";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_candidates <= 0 || p.n_candidates > kMaxPluginCandidates || !p.candidates) {
            *err = "prompt " + std::to_string(i) + " has no candidate ids or too many";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_words < 0 || p.n_words > kMaxPluginWords || (p.n_words > 0 && !p.words)) {
            *err = "prompt " + std::to_string(i) + " has an invalid words span";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_words > 0 && (opt_.plugin_words <= 0 || p.n_words > opt_.plugin_words)) {
            *err = "prompt " + std::to_string(i) + " carries " + std::to_string(p.n_words) +
                   " plugin words; this model takes " + std::to_string(opt_.plugin_words);
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_media > 0 && run.n_prompts != 1) {
            *err = "media is supported on one prompt a score call";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        const int64_t n_vocab = opt_.meta && opt_.meta->n_vocab > 0
                                  ? opt_.meta->n_vocab
                                  : deps_.tok->vocab_info().n_tokens;
        if (n_vocab > 0) {
            for (int64_t k = 0; k < p.n_candidates; ++k)
                if (p.candidates[k] < 0 || p.candidates[k] >= n_vocab) {
                    *err = "prompt " + std::to_string(i) + " has a candidate outside the vocabulary";
                    *http_status = 400;
                    return RAD_E_INVAL;
                }
        }
        std::vector<int32_t> tokens;
        std::shared_ptr<mm::PromptMedia> prompt_media;
        int rc = PluginApiCtx::prepare_prompt(this, p, &tokens, &prompt_media, err, http_status);
        if (rc < 0) return rc;
        if (opt_.max_ctx > 0 && (int64_t)tokens.size() > opt_.max_ctx) {
            *err = "prompt " + std::to_string(i) + " is " + std::to_string(tokens.size()) +
                   " tokens; this deployment holds " + std::to_string(opt_.max_ctx);
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (prompt_media) media = std::move(prompt_media);
        candidates.emplace_back(p.candidates, p.candidates + p.n_candidates);
        if (p.words && p.n_words > 0) words.emplace_back(p.words, p.words + p.n_words);
        else words.emplace_back();
        names.push_back("prompt." + std::to_string(i));
        prompts.push_back(std::move(tokens));
    }
    if (run.trunk > 0) {
        if ((int64_t)prompts[0].size() <= run.trunk) {
            *err = "trunk does not leave a tail in the first prompt";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        for (int64_t i = 1; i < run.n_prompts; ++i) {
            const std::vector<int32_t>& p0 = prompts[0];
            const std::vector<int32_t>& pi = prompts[(size_t)i];
            if ((int64_t)pi.size() <= run.trunk ||
                !std::equal(p0.begin(), p0.begin() + run.trunk, pi.begin())) {
                *err = "trunk is not the shared prefix of every prompt";
                *http_status = 400;
                return RAD_E_INVAL;
            }
        }
    }
    for (int64_t i = 0; i < run.n_prompts; ++i) {
        const int64_t n = (int64_t)prompts[(size_t)i].size();
        input_tokens += i == 0 ? n : n - run.trunk;
    }
    std::vector<std::vector<float>> logits;
    if (auto no = score_prompts(req, " (plugin)", prompts, candidates, names, run.trunk, media,
                                input_tokens, &logits, &words)) {
        take_response_error(*no, err, http_status);
        return RAD_E_STATE;
    }
    for (int64_t i = 0; i < run.n_prompts; ++i) {
        const std::vector<float>& row = logits[(size_t)i];
        const int cb = on(user, i, row.data(), (int64_t)row.size());
        if (cb < 0) {
            *err = "the score callback refused prompt " + std::to_string(i) + ": " + rad_strerror(cb);
            *http_status = 500;
            return cb;
        }
    }
    return RAD_OK;
}

int Server::plugin_embed(const HttpRequest& req, const RadApiEmbed& run_in, RadApiEmbedFn on,
                         void* user, std::string* err, int* http_status) {
    if (!deps_.sched || !deps_.tok || !deps_.embed) {
        *err = "this model does not serve embeddings";
        *http_status = 501;
        return RAD_E_UNSUPPORTED;
    }
    RadApiEmbed run{};
    if (!copy_bounded(&run_in, &run, kEmbedMin)) {
        *err = "the embed struct is shorter than this ABI reads";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (!run.prompts || run.n_prompts <= 0 || run.n_prompts > kMaxPluginPrompts) {
        *err = "embed needs between 1 and " + std::to_string(kMaxPluginPrompts) + " prompts";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (!on) {
        *err = "embed needs a result callback";
        *http_status = 400;
        return RAD_E_INVAL;
    }

    const int n = (int)run.n_prompts;
    std::vector<Request> rqs((size_t)n);
    std::vector<std::string> names((size_t)n);
    std::shared_ptr<mm::PromptMedia> media;
    for (int i = 0; i < n; ++i) {
        RadApiPrompt p{};
        std::vector<RadApiMedia> prompt_media_copy;
        if (!copy_prompt(&run.prompts[i], &p, &prompt_media_copy)) {
            *err = "prompt " + std::to_string(i) + " has a short struct or invalid media";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_words < 0 || p.n_words > kMaxPluginWords || (p.n_words > 0 && !p.words) ||
            (p.n_words > 0 && (opt_.plugin_words <= 0 || p.n_words > opt_.plugin_words))) {
            *err = "prompt " + std::to_string(i) + " has plugin words this model does not take";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if (p.n_media > 0 && n != 1) {
            *err = "media is supported on one prompt an embed call";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        std::vector<int32_t> tokens;
        std::shared_ptr<mm::PromptMedia> prompt_media;
        int rc = PluginApiCtx::prepare_prompt(this, p, &tokens, &prompt_media, err, http_status);
        if (rc < 0) return rc;
        if (prompt_media) media = std::move(prompt_media);
        if ((int64_t)tokens.size() > deps_.embed->max_input()) {
            *err = "prompt " + std::to_string(i) + " is " + std::to_string(tokens.size()) +
                   " tokens; this deployment embeds at most " +
                   std::to_string(deps_.embed->max_input()) + " a step";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        rqs[(size_t)i].prompt = std::move(tokens);
        rqs[(size_t)i].media = media;
        rqs[(size_t)i].embed = true;
        if (p.words && p.n_words > 0)
            rqs[(size_t)i].plugin_words.assign(p.words, p.words + p.n_words);
        names[(size_t)i] = "prompt." + std::to_string(i);
    }
    std::vector<std::vector<float>> vectors((size_t)n);
    if (auto no = admit(n, req.peer, ApiShape::OpenAI, "prompt")) {
        take_response_error(*no, err, http_status);
        return RAD_E_STATE;
    }
    if (auto no = run_scoring_requests(req, rqs, names, /*two_stage=*/false,
                                       [&](const std::vector<Generation>& gens) {
                                           for (int i = 0; i < n; ++i)
                                               vectors[(size_t)i] = gens[(size_t)i].sink->embedding();
                                       })) {
        take_response_error(*no, err, http_status);
        return RAD_E_STATE;
    }
    for (int i = 0; i < n; ++i) {
        const std::vector<float>& v = vectors[(size_t)i];
        const int cb = on(user, i, v.data(), (int64_t)v.size());
        if (cb < 0) {
            *err = "the embed callback refused prompt " + std::to_string(i) + ": " + rad_strerror(cb);
            *http_status = 500;
            return cb;
        }
    }
    return RAD_OK;
}

int Server::plugin_generate(const HttpRequest& req, const RadApiGenerate& run_in,
                            RadApiTokenFn on, void* user, std::string* err, int* http_status) {
    if (!deps_.sched || !deps_.tok) {
        *err = "this server has no engine attached";
        *http_status = 501;
        return RAD_E_UNSUPPORTED;
    }
    RadApiGenerate run{};
    if (!copy_bounded(&run_in, &run, kGenerateMin)) {
        *err = "the generate struct is shorter than this ABI reads";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (!run.prompt || !on) {
        *err = "generate needs a prompt and a token callback";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    RadApiPrompt prompt{};
    std::vector<RadApiMedia> prompt_media_copy;
    if (!copy_prompt(run.prompt, &prompt, &prompt_media_copy)) {
        *err = "the generate prompt has a short struct or invalid media";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (run.n_stop < 0 || (run.n_stop > 0 && !run.stop)) {
        *err = "the stop list is invalid";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (run.n_stop > opt_.max_stops) {
        *err = "at most " + std::to_string(opt_.max_stops) + " stop strings are read";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    for (int64_t i = 0; i < run.n_stop; ++i) {
        const char* s = run.stop[i];
        if (!s) {
            *err = "a stop string is null";
            *http_status = 400;
            return RAD_E_INVAL;
        }
        if ((int64_t)std::strlen(s) > opt_.max_stop_bytes) {
            *err = "a stop string is longer than this deployment reads";
            *http_status = 400;
            return RAD_E_INVAL;
        }
    }
    if (run.max_tokens < 0 || !std::isfinite(run.temperature) || run.temperature < 0.0f ||
        !std::isfinite(run.top_p) || run.top_p < 0.0f || run.top_p > 1.0f || run.top_k < 0) {
        *err = "the sampling parameters are out of range";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    Request rq;
    rq.sp.temp = run.temperature;
    rq.sp.top_p = run.top_p > 0.0f ? run.top_p : 1.0f;
    rq.sp.top_k = run.top_k;
    rq.sp.seed = run.seed;
    for (int64_t i = 0; run.stop && i < run.n_stop; ++i)
        if (run.stop[i]) rq.stop.emplace_back(run.stop[i]);
    return PluginApiCtx::run_generate(
        this, req, prompt, run.max_tokens, run.grammar, std::move(rq), nullptr,
        [&](const Sink&, const SinkToken& tok, bool) { return on(user, tok.token); }, err,
        http_status);
}

int Server::plugin_generate_scored(const HttpRequest& req, const RadApiGenerateScored& run_in,
                                   RadApiTokenScoreFn on, void* user, std::string* err,
                                   int* http_status) {
    if (!deps_.sched || !deps_.tok) {
        *err = "this server has no engine attached";
        *http_status = 501;
        return RAD_E_UNSUPPORTED;
    }
    RadApiGenerateScored run{};
    if (!copy_bounded(&run_in, &run, kGenerateScoredMin)) {
        *err = "the generate_scored struct is shorter than this ABI reads";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (!run.prompt || !on) {
        *err = "generate_scored needs a prompt and a token callback";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    RadApiPrompt prompt{};
    std::vector<RadApiMedia> prompt_media_copy;
    if (!copy_prompt(run.prompt, &prompt, &prompt_media_copy)) {
        *err = "the generate_scored prompt has a short struct or invalid media";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (run.n_candidates < 0 || run.n_candidates > RAD_MAX_SCORED_CANDIDATES ||
        (run.n_candidates > 0 && !run.candidates)) {
        *err = "generate_scored needs between 0 and " +
               std::to_string(RAD_MAX_SCORED_CANDIDATES) + " candidate ids";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (run.max_tokens < 0) {
        *err = "max_tokens is negative";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    if (run.result && run.result->struct_size < sizeof(RadApiGenerateScoredResult)) {
        *err = "the generate_scored result struct is shorter than this ABI writes";
        *http_status = 400;
        return RAD_E_INVAL;
    }
    const int64_t n_vocab = opt_.meta && opt_.meta->n_vocab > 0
                              ? opt_.meta->n_vocab
                              : deps_.tok->vocab_info().n_tokens;
    for (int64_t i = 0; i < run.n_candidates; ++i) {
        if (run.candidates[i] < 0 || (n_vocab > 0 && run.candidates[i] >= n_vocab)) {
            *err = "a candidate id is outside the vocabulary";
            *http_status = 400;
            return RAD_E_INVAL;
        }
    }
    Request rq;
    /* Greedy: the emitted token is the masked row's argmax, which is the token the reported
     * distribution is evaluated at. */
    rq.sp.temp = 0.0f;
    rq.sp.top_p = 1.0f;
    rq.sp.top_k = 0;
    rq.sp.seed = run.seed;
    rq.sp.masked_logprobs = true;
    if (run.n_candidates > 0)
        rq.sp.masked_candidates.assign(run.candidates, run.candidates + run.n_candidates);
    return PluginApiCtx::run_generate(
        this, req, prompt, run.max_tokens, run.grammar, std::move(rq), run.result,
        [&](const Sink& sink, const SinkToken& tok, bool first) {
            const float* cand = nullptr;
            int64_t nc = 0;
            if (first) {
                nc = sink.masked_candidates_n();
                if (nc > 0) cand = sink.masked_candidates();
            }
            return on(user, tok.token, tok.masked_logprob, cand, nc);
        },
        err, http_status);
}

}  /* namespace server */
}  /* namespace rad */
