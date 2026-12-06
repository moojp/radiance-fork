/* rad_api.h -- plugin-owned HTTP routes: the request, the response and the host services.
 *
 * An architecture plugin may export rad_arch_api() to add routes to the server. The server owns
 * the transport, admission and the engine; the plugin owns the request's fields and the response's
 * bytes. A handler runs on the HTTP thread and may call the host services synchronously to
 * tokenize text, run a scored prompt (candidate logits), embed a prompt, or generate tokens.
 *
 * The contract is plain C like the rest of abi/. A handler's body is written through the response
 * writer, so the server copies it and the plugin owns nothing after the call returns. `struct_size`
 * is the size of the struct as the plugin compiled it; the server reads only the fields that size
 * covers and treats the rest as zero (the same rule as RadChatFormat and RadAudioFormat).
 *
 * The routes are namespaced. A plugin declares a public namespace and paths relative to it; the
 * server mounts each route at /v1/plugins/<namespace>/<model>/<path> (and the /plugins alias). The
 * model segment is the server's served model name, so a request selects its engine in the URL and
 * does not name it in the body. Route paths use the router's :capture and *rest syntax.
 */
#ifndef RAD_API_H
#define RAD_API_H

#include "rad_types.h"

#ifdef __cplusplus
extern "C" {
#endif

struct RadModelMeta;

/* One name/value pair. Arrays of these are built by the server; the pointers live for the call. */
typedef struct RadApiPair {
    const char* name;
    const char* value;
} RadApiPair;

/* A media part a prompt carries: an embedded data: URL, never a remote URL. `max_pixels` is the
 * resize target before the model's own processor, 0 for the model's default. */
enum {
    RAD_API_MEDIA_IMAGE = 1,
    RAD_API_MEDIA_VIDEO = 2,
    RAD_API_MEDIA_AUDIO = 3
};

typedef struct RadApiMedia {
    uint32_t    struct_size;
    uint32_t    kind;          /* RAD_API_MEDIA_* */
    const char* data;          /* data: URL */
    int64_t     max_pixels;
} RadApiMedia;

/* One prompt of a score or embed call. Either `text` (with one RAD_MEDIA_MARKER per media part) or
 * `tokens` is used; `text` wins when both are set. `candidates` is the ids whose raw logits the
 * score callback receives, in the same order. `words` is the request's plugin_words vocabulary
 * (RadBatch::plugin_words), laid out by the plugin. */
typedef struct RadApiPrompt {
    uint32_t           struct_size;
    const char*        text;
    const int32_t*     tokens;
    int64_t            n_tokens;
    const RadApiMedia* media;
    int64_t            n_media;
    const int32_t*     candidates;
    int64_t            n_candidates;
    const int32_t*     words;
    int64_t            n_words;
    /* A pre-tokenized prompt's media runs: n_media_offsets == n_media, each the token position
     * where that media part's expansion starts in `tokens`. */
    const int64_t*     media_offsets;
    int64_t            n_media_offsets;
} RadApiPrompt;

/* One score result a prompt: the raw logits at its candidate ids, in candidate order. Valid only
 * for the call. */
typedef int (*RadApiScoreFn)(void* user, int64_t index, const float* logits, int64_t n);
/* One embedding result a prompt: the pooled vector. Valid only for the call. */
typedef int (*RadApiEmbedFn)(void* user, int64_t index, const float* vector, int64_t n);

typedef struct RadApiScore {
    uint32_t          struct_size;
    const RadApiPrompt* prompts;
    int64_t           n_prompts;
    /* Leading tokens every prompt shares, as /v1/systemone uses them: the state is read once and
     * the later prompts compute only their tails. 0 for none. */
    int32_t           trunk;
    int32_t           reserved;
} RadApiScore;

typedef struct RadApiEmbed {
    uint32_t          struct_size;
    const RadApiPrompt* prompts;
    int64_t           n_prompts;
} RadApiEmbed;

/* One token a generate call produced. The callback may return a negative status to stop the
 * generation; the host cancels the request and returns that status. */
typedef int (*RadApiTokenFn)(void* user, int32_t token);

typedef struct RadApiGenerate {
    uint32_t          struct_size;
    const RadApiPrompt* prompt;
    int64_t           max_tokens;      /* 0: the host's default */
    float             temperature;     /* 0: greedy */
    float             top_p;
    int32_t           top_k;
    int32_t           reserved;
    uint64_t          seed;
    const char* const* stop;
    int64_t           n_stop;
    const char*       grammar;        /* GBNF, or NULL */
} RadApiGenerate;

/* How a scored generation ended. RAD_API_FINISH_STOP covers EOS and a model stop. */
enum {
    RAD_API_FINISH_NONE      = 0,
    RAD_API_FINISH_STOP      = 1,
    RAD_API_FINISH_LENGTH    = 2,
    RAD_API_FINISH_CANCELLED = 3,
    RAD_API_FINISH_ERROR     = 4
};

/* The optional result a scored generate fills: the terminal reason and how many tokens it
 * emitted. `struct_size` is the caller's; the service writes only a struct it can cover. */
typedef struct RadApiGenerateScoredResult {
    uint32_t          struct_size;
    int32_t           finish_reason;   /* RAD_API_FINISH_* */
    int32_t           reserved;
    int64_t           completion_tokens;
} RadApiGenerateScoredResult;

/* One prompt, greedy, under an optional GBNF grammar, reporting the grammar-masked distribution
 * after the sampler's penalties and mask, before top-k or temperature. `candidates` are the ids
 * whose masked logprobs the first token's callback receives, in this order. */
typedef struct RadApiGenerateScored {
    uint32_t          struct_size;
    const RadApiPrompt* prompt;
    int64_t           max_tokens;      /* 0: the host's default */
    const char*       grammar;        /* GBNF, or NULL */
    const int32_t*    candidates;     /* first-token ids, at most RAD_MAX_SCORED_CANDIDATES */
    int64_t           n_candidates;
    uint64_t          seed;
    RadApiGenerateScoredResult* result;   /* optional; filled on return */
} RadApiGenerateScored;

/* One emitted token under the masked distribution. `candidates` is the array of masked logprobs
 * at the first emitted token only, in the order RadApiGenerateScored::candidates named them; it
 * is NULL (and `n_candidates` 0) for every later token. A return below zero stops the generation
 * and the host returns that status. */
typedef int (*RadApiTokenScoreFn)(void* user, int32_t token, float logprob,
                                  const float* candidates, int64_t n_candidates);

/* One page of a PDF document: PNG bytes (null/0 when page_pixels was 0), dimensions, and
 * extracted UTF-8 text. Valid only for the call. A negative return stops delivery and read_pdf
 * returns that status. */
typedef int (*RadApiPdfPageFn)(void* user, int64_t index, const uint8_t* png, int64_t png_len,
                               int32_t width, int32_t height, const char* text);

/* The request as the transport delivered it. Body bytes are NUL-terminated for convenience but
 * `body_len` is the length; a body may contain NUL. The arrays live only for the call. */
typedef struct RadApiRequest {
    uint32_t          struct_size;
    const char*       method;
    const char*       path;
    const char*       body;
    int64_t           body_len;
    const RadApiPair* headers;
    int64_t           n_headers;
    const RadApiPair* query;
    int64_t           n_query;
    const RadApiPair* params;
    int64_t           n_params;
    /* `peer` is the attributed caller (X-Forwarded-For when a trusted proxy vouched for it);
     * `raw_peer` is the socket peer. Authority checks use raw_peer, never peer. */
    const char*       peer;
    int               authenticated;
    const char*       raw_peer;
} RadApiRequest;

/* The response a handler fills. `status` 0 means 200. The body is appended through `write`; the
 * server copies it after the handler returns. Content type and headers are set through the
 * server-owned callbacks, which copy immediately, so a handler may pass pointers to its own
 * locals. */
typedef struct RadApiResponse {
    uint32_t          struct_size;
    int               status;
    void*             meta_writer;
    int             (*set_content_type)(void* meta_writer, const char* content_type);
    int             (*add_header)(void* meta_writer, const char* name, const char* value);
    void*             writer;
    int             (*write)(void* writer, const char* data, int64_t len);
} RadApiResponse;

/* What a handler may call while it runs. `ctx` is host-owned and opaque; pass it back to every
 * service. A service returns a negative RAD_E_* status; `last_error` then names the reason (and is
 * reset by the next service call). `tokenize`/`detokenize` return the needed length: when `out` is
 * null or `cap` is too small, nothing is written and the caller may retry with the answer. */
typedef struct RadApiHost {
    uint32_t    struct_size;
    void*       ctx;
    const struct RadModelMeta* meta;   /* null for a server built without a model */
    const char* model_id;
    int64_t     max_ctx;
    int64_t     max_seqs;
    int64_t     n_vocab;
    /* The architecture instance slot (rad_build_slot), or -1 when there is none: a plugin that
     * keeps per-instance state by slot uses it to find this server's state. */
    int32_t     slot;
    /* The vocabulary's end/begin markers, -1 when unknown. */
    int32_t     eos;
    int32_t     bos;
    int32_t     reserved;

    int64_t   (*tokenize)(void* ctx, const char* text, int add_special, int parse_special,
                          int32_t* out, int64_t cap);
    /* Tokenize text with its RAD_MEDIA_MARKER runs expanded through the media parts, using the
     * two-call length convention. */
    int64_t   (*tokenize_media)(void* ctx, const char* text, const RadApiMedia* media,
                                int64_t n_media, int32_t* out, int64_t cap);
    int64_t   (*detokenize)(void* ctx, const int32_t* ids, int64_t n, char* out, int64_t cap);
    /* The id whose spelling is exactly `text`, including an added token the ordinary encoder may
     * split; -1 when there is none. */
    int32_t   (*token_id)(void* ctx, const char* text);
    int       (*score)(void* ctx, const RadApiScore* run, RadApiScoreFn on, void* user);
    int       (*embed)(void* ctx, const RadApiEmbed* run, RadApiEmbedFn on, void* user);
    int       (*generate)(void* ctx, const RadApiGenerate* run, RadApiTokenFn on, void* user);
    /* Greedy, grammar-masked generation with per-token logprobs and first-token candidate values. */
    int       (*generate_scored)(void* ctx, const RadApiGenerateScored* run,
                                 RadApiTokenScoreFn on, void* user);
    /* Compile a JSON schema to the engine's grammar language, with the two-call length convention:
     * a negative status and `last_error` when the schema cannot be compiled. */
    int64_t   (*grammar_from_schema)(void* ctx, const char* schema_json, char* out, int64_t cap);
    /* Read a PDF through the server's sandboxed document reader (rad-pdf): up to `max_pages`
     * pages, each rasterized to at most `page_pixels` pixels (0 for text only). */
    int       (*read_pdf)(void* ctx, const uint8_t* pdf, int64_t pdf_len, int64_t page_pixels,
                          int64_t max_pages, RadApiPdfPageFn on, void* user);
    /* Nonzero once the client is gone, so a long handler may stop. */
    int       (*peer_gone)(void* ctx);
    /* The last service call's reason, or "". */
    const char* (*last_error)(void* ctx);
} RadApiHost;

typedef int (*RadApiHandler)(const RadApiHost* host, const RadApiRequest* req,
                             RadApiResponse* res);

/* The route is answered by the local operator only while no API key is configured, as the
 * server's own guarded routes are. */
enum { RAD_API_ROUTE_GUARDED = 1u << 0 };

typedef struct RadApiRoute {
    uint32_t      struct_size;
    const char*   method;      /* "GET", "POST", ... */
    const char*   path;        /* relative to the mount: "/extract", with :name and *rest */
    uint32_t      flags;       /* RAD_API_ROUTE_* */
    uint32_t      reserved;
    RadApiHandler handle;
} RadApiRoute;

/* One public namespace and the routes under it. The server mounts every route at
 * /v1/plugins/<ns>/<model>/<path> and /plugins/<ns>/<model>/<path>, where <model> is the served
 * model name. `ns` is one path segment: no slash, and not the reserved "guarded" segment. A route
 * path starts with '/' and must not contain a ".." segment. */
typedef struct RadApiMount {
    uint32_t           struct_size;
    const char*        ns;
    const RadApiRoute* routes;
    int64_t            n_routes;
} RadApiMount;

/* Optional architecture plugin export: the mounts this model adds, or null and n_mounts 0 for a
 * model that adds none. The tables must be static; the server copies what it needs while starting.
 * A mount or route with an invalid namespace/path or a null handler is refused by name. */
const RadApiMount* rad_arch_api(const struct RadModelMeta* meta, int* n_mounts);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* RAD_API_H */
