/* engine_stage.cpp -- pipeline stages (--pp): which layers each stage holds, and the hand-off of
 * a step's rows from one stage's card to the next.
 *
 * A step runs through the stages in turn. Each rank thread issues its own pass as it always does;
 * a stage that does not embed first takes the rows the stage before it left in its carry (the
 * buffer the plugin names with rad_declare_stage_carry), copied across behind that stage's pass,
 * and a stage that is not the last hands its own on. Nothing waits on the host but the order of
 * the records: a stream can only wait for an event that has been recorded, so the consumer's
 * thread waits for the producer's thread to have issued its pass, never for the card.
 *
 * Micro-batches (--pp-microbatch N). A prefill step of one sequence wider than N runs through
 * each stage as consecutive passes of N rows, each the pass the scheduler would have issued for a
 * chunk of those rows: its tokens, positions and slots from the step's at an offset, its context
 * the step's plus the rows before it, logits only from the last. The delta net's state and the
 * caches carry from one micro-batch to the next as from one chunk to the next. Every stage issues
 * all its micro-batches at once, so stage s works on micro-batch m while stage s + 1 works on
 * m - 1. Between two stages, two carry buffers on the consumer's card take micro-batches in turn,
 * so the producer runs at most two ahead.
 *
 * Without --pp there is one stage and none of this runs.
 */
#include "engine_priv.h"
#include "device/device.h"

#include <cstdlib>

namespace rad {

namespace {

/* Each micro-batch's arrays: cu_seqlens [0, 1], q_lens [2], ctx_lens [3], out_ids [4], and the KV
 * groups' seqused from [8]. */
constexpr int64_t kMbSlot = 64;
constexpr int64_t kMbMax  = 128;
constexpr int     kMbGroupOff = 8;

/* core/sched/batch.cpp's bound_bucket at its 1024-token floor, restated: a micro-batch's context
 * bound is rounded as a chunk's is, since a block may pick its path by it. */
int64_t ctx_bound_bucket(int64_t v) {
    if (v <= 0) return v;
    int64_t q = 1024;
    if (v > 64) {
        const int lg = 63 - __builtin_clzll((unsigned long long)v);
        if (((int64_t)1 << (lg - 5)) > q) q = (int64_t)1 << (lg - 5);
    }
    return (v + q - 1) / q * q;
}

/* RADIANCE_PP_TIMING: 1 logs each stage's step, 2 also each micro-batch's issue. */
int pp_timing() {
    static const int lv = [] {
        const char* e = std::getenv("RADIANCE_PP_TIMING");
        return e && e[0] ? std::atoi(e) : 0;
    }();
    return lv;
}

}  /* namespace */

void Engine::stages_plan() {
    stages_.clear();
    const int pp = cfg_.pp > 1 ? cfg_.pp : 1;
    const int64_t n = meta_.n_layers;
    stages_.resize((size_t)pp);
    /* --pp-layers names the cuts; else an even split by layer count, the first n % pp stages one
     * layer longer. A layer count is a poor cost measure where layers differ (Qwen4's full-
     * attention layers every fourth layer land 2/3/2/3 over four even stages). */
    const std::vector<int64_t>& cut = cfg_.pp_layers;
    const bool named = pp > 1 && (int)cut.size() == pp - 1 && cut.back() < n;
    if (pp > 1 && !cut.empty() && !named)
        RAD_WARN("--pp-layers: %d cut(s) for %d stages of %lld layers (want %d, each below %lld); "
                 "splitting evenly", (int)cut.size(), pp, (long long)n, pp - 1, (long long)n);
    const int64_t base = n / pp, extra = n % pp;
    for (int s = 0; s < pp; ++s) {
        Stage& st = stages_[(size_t)s];
        if (named) {
            st.lo = s == 0 ? 0 : cut[(size_t)s - 1];
            st.hi = s == pp - 1 ? n : cut[(size_t)s];
        } else {
            st.lo = (int64_t)s * base + std::min<int64_t>(s, extra);
            st.hi = st.lo + base + (s < extra ? 1 : 0);
        }
    }
    for (const auto& r : ranks_) stages_[(size_t)r->stage].ranks.push_back(r->index);
    if (pp <= 1) return;
    for (int s = 0; s < pp; ++s) {
        const Stage& st = stages_[(size_t)s];
        std::string rk;
        for (int i : st.ranks)
            rk += fmt("%s%d (card %d)", rk.empty() ? "" : ", ", i, ranks_[(size_t)i]->device);
        RAD_INFO("pipeline: stage %d of %d holds layers [%lld, %lld) of %lld on rank %s%s%s", s, pp,
                 (long long)st.lo, (long long)st.hi, (long long)n, rk.c_str(),
                 s == 0 ? ", with the embedding" : "", s == pp - 1 ? ", with the logits" : "");
    }
}

int Engine::stage_links_open() {
    stage_links_close();
    if (cfg_.pp <= 1) return RAD_OK;
    int64_t max_rows = 0;
    for (auto& rp : ranks_) {
        Rank& r = *rp;
        const rad_buf cb = r.program.stage_carry_buf;
        if (cb == RAD_NULL_HANDLE || (size_t)cb >= r.program.buffers.size()) {
            RAD_ERR("--pp: rank %d's program names no stage carry (rad_declare_stage_carry): the "
                    "'%s' plugin does not serve a pipeline", r.index, plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const RadBufDecl& d = r.program.buffers[cb].decl;
        int64_t row = 1;
        for (uint32_t k = 1; k < d.rank; ++k) row *= d.shape[k];
        r.carry_row_bytes = row * rad_dtype_bits(d.dtype) / 8;
        max_rows = std::max<int64_t>(max_rows, d.shape[0]);
        RAD_TRY(rad_dev_set(r.device));
        r.carry = r.ctx.buf_ptr(cb);
        if (!r.carry || r.carry_row_bytes <= 0) {
            RAD_ERR("--pp: rank %d's stage carry '%s' has no address", r.index,
                    r.program.buffers[cb].name.c_str());
            return RAD_E_STATE;
        }
    }
    /* A micro-batch is a legal chunk: a whole number of the step quantum (the attention block and
     * the delta net's chunk), so it computes what the scheduler's chunk of those rows would. */
    int64_t mb = cfg_.pp_microbatch;
    if (mb > 0) {
        const int64_t q = geo_.quantum > 0 ? geo_.quantum : 1;
        if (mb % q != 0) {
            RAD_ERR("--pp-microbatch %lld is not a multiple of the model's step quantum, %lld "
                    "tokens", (long long)mb, (long long)q);
            return RAD_E_INVAL;
        }
        if (mb >= cfg_.max_tok) mb = 0;
        if (mb > 0 && (cfg_.max_tok + mb - 1) / mb > kMbMax) {
            RAD_ERR("--pp-microbatch %lld cuts a %lld-token step into more than %lld micro-batches",
                    (long long)mb, (long long)cfg_.max_tok, (long long)kMbMax);
            return RAD_E_INVAL;
        }
        if (mb > 0)
            RAD_INFO("pipeline: a one-sequence prefill step wider than %lld tokens runs through the "
                     "stages %lld rows at a time (--pp-microbatch)", (long long)mb, (long long)mb);
        else
            RAD_INFO("pipeline: --pp-microbatch %lld is not below the step's %lld tokens, so every "
                     "step runs whole through each stage", (long long)cfg_.pp_microbatch,
                     (long long)cfg_.max_tok);
    }
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        /* One rank a stage today (--pp refuses --tp > 1): its first rank to the next's. */
        Rank& src = *ranks_[(size_t)stages_[s].ranks[0]];
        Rank& dst = *ranks_[(size_t)stages_[s + 1].ranks[0]];
        if (src.carry_row_bytes != dst.carry_row_bytes) {
            RAD_ERR("--pp: stage %zu's carry rows are %lld bytes and stage %zu's %lld", s,
                    (long long)src.carry_row_bytes, s + 1, (long long)dst.carry_row_bytes);
            return RAD_E_STATE;
        }
        auto L = std::make_unique<StageLink>();
        /* The consumer's stream copies, so its card reads the producer's memory. */
        L->peer = cfg_.p2p != RAD_P2P_OFF && dev_peer_access(dst.device, src.device) == 1 &&
                  rad_dev_enable_peer(dst.device, src.device) == RAD_OK;
        if (!L->peer) {
            L->bounce = rad_dev_alloc(max_rows * src.carry_row_bytes, RAD_MEM_HOST_PINNED);
            if (!L->bounce) {
                RAD_ERR("--pp: no pinned host memory for the hand-off from stage %zu to %zu: %s",
                        s, s + 1, rad_dev_last_error());
                return RAD_E_NOMEM;
            }
        }
        RAD_TRY(rad_dev_set(src.device));
        RAD_TRY(rad_event_create_as(&L->out, 0));
        if (mb > 0)
            for (int k = 0; k < 2; ++k) RAD_TRY(rad_event_create_as(&L->xout[k], 0));
        RAD_TRY(rad_dev_set(dst.device));
        RAD_TRY(rad_event_create_as(&L->in, 0));
        if (mb > 0) {
            /* The producer's stream writes these, so on the consumer's card it needs its own
             * peer access; without it they are pinned host memory both cards reach. */
            const int64_t xb = mb * src.carry_row_bytes;
            L->xhost = !(L->peer && dev_peer_access(src.device, dst.device) == 1 &&
                         rad_dev_enable_peer(src.device, dst.device) == RAD_OK);
            for (int k = 0; k < 2; ++k) {
                RAD_TRY(rad_event_create_as(&L->xin[k], 0));
                L->xbuf[k] = rad_dev_alloc(xb, L->xhost ? RAD_MEM_HOST_PINNED : RAD_MEM_DEVICE);
                if (!L->xbuf[k]) {
                    RAD_ERR("--pp: no %s for the micro-batch carries from stage %zu to %zu (2 x "
                            "%s): %s", L->xhost ? "pinned host memory" : "card memory", s, s + 1,
                            humanb(xb).c_str(), rad_dev_last_error());
                    return RAD_E_NOMEM;
                }
            }
        }
        RAD_INFO("pipeline: stage %zu (card %d) hands stage %zu (card %d) %lld bytes a token, %s%s",
                 s, src.device, s + 1, dst.device, (long long)src.carry_row_bytes,
                 L->peer ? "peer to peer" : "through pinned host memory",
                 mb <= 0 ? "" : L->xhost ? "; micro-batches through pinned host memory"
                                         : "; micro-batches into two carries on the second card");
        links_.push_back(std::move(L));
    }
    return rad_dev_set(ranks_[0]->device);
}

void Engine::stage_links_close() {
    for (size_t s = 0; s < links_.size(); ++s) {
        auto& L = links_[s];
        if (!L) continue;
        if (L->out) rad_event_destroy(L->out);
        if (L->in) rad_event_destroy(L->in);
        if (L->bounce) rad_dev_free(L->bounce, RAD_MEM_HOST_PINNED);
        for (int k = 0; k < 2; ++k) {
            if (L->xout[k]) rad_event_destroy(L->xout[k]);
            if (L->xin[k]) rad_event_destroy(L->xin[k]);
            if (!L->xbuf[k]) continue;
            if (!L->xhost && s + 1 < stages_.size())
                (void)rad_dev_set(ranks_[(size_t)stages_[s + 1].ranks[0]]->device);
            rad_dev_free(L->xbuf[k], L->xhost ? RAD_MEM_HOST_PINNED : RAD_MEM_DEVICE);
        }
    }
    links_.clear();
    for (auto& rp : ranks_) {
        if (!rp) continue;
        Rank& r = *rp;
        if (!r.mb_dev && !r.mb_host && !r.mb_ev) continue;
        (void)rad_dev_set(r.device);
        if (r.mb_ev) rad_event_destroy(r.mb_ev);
        if (r.mb_dev) rad_dev_free(r.mb_dev, RAD_MEM_DEVICE);
        if (r.mb_host) rad_dev_free(r.mb_host, RAD_MEM_HOST_PINNED);
        r.mb_ev = nullptr;
        r.mb_dev = r.mb_host = nullptr;
    }
}

int Engine::stage_enter(Rank& r, const RadBatch* b) {
    const int st = r.stage;
    ++r.passes;
    const RadStream s = r.ctx.stream();
    /* The next stage's copy of the carry this stage left last pass, before this pass rewrites it. */
    if (st + 1 < (int)stages_.size()) RAD_TRY(rad_event_wait(s, links_[(size_t)st]->in));
    if (st == 0) return RAD_OK;
    StageLink& L = *links_[(size_t)st - 1];
    {
        std::unique_lock<std::mutex> lk(L.mu);
        L.cv.wait(lk, [&] { return L.posted >= r.passes; });
    }
    const Rank& src = *ranks_[(size_t)stages_[(size_t)st - 1].ranks[(size_t)r.stage_rank]];
    const int64_t bytes = (int64_t)b->n_tok * r.carry_row_bytes;
    int rc = rad_event_wait(s, L.out);
    if (rc >= 0) rc = rad_memcpy_async(r.carry, L.peer ? src.carry : L.bounce, bytes, s);
    if (rc >= 0) rc = rad_event_record(L.in, s);
    /* Counted whatever happened: a producer's micro-batches wait for it. */
    {
        std::lock_guard<std::mutex> lk(L.mu);
        L.consumed = r.passes;
    }
    L.cv.notify_all();
    return rc;
}

int Engine::stage_leave(Rank& r, const RadBatch* b) {
    const int st = r.stage;
    if (st + 1 >= (int)stages_.size()) return RAD_OK;
    StageLink& L = *links_[(size_t)st];
    int rc = RAD_OK;
    if (!L.peer)
        rc = rad_memcpy_async(L.bounce, r.carry, (int64_t)b->n_tok * r.carry_row_bytes,
                              r.ctx.stream());
    if (rc >= 0) rc = rad_event_record(L.out, r.ctx.stream());
    /* Posted whatever happened, so the next stage never waits for a pass that will not come. */
    {
        std::lock_guard<std::mutex> lk(L.mu);
        L.posted = r.passes;
    }
    L.cv.notify_all();
    return rc;
}

int Engine::stage_split(const RadBatch* b) const {
    const int64_t mb = cfg_.pp_microbatch;
    if (mb <= 0 || links_.empty() || !b || b->n_tok <= mb) return 1;
    if (b->phase != RAD_PHASE_PREFILL || b->n_seq != 1 || b->n_spec != 0 || b->draft_pass != 0 ||
        b->ckpt_cut > 0 || b->n_mm_rows > 0 || b->n_bidi > 0 || b->enc || b->gen ||
        b->control_vector != 0 || b->n_out > 1 || b->score_only || b->n_plugin_words > 0 ||
        b->rope_pos || b->lora_slot || b->n_draft_out > 0 || b->vl_mask || !b->positions_h ||
        !score_rows_.empty() || b->n_kv_groups > (int)(kMbSlot - kMbGroupOff))
        return 1;
    /* Text positions only: a micro-batch's context is the step's first position plus its offset. */
    if (b->positions_h[b->n_tok - 1] != b->positions_h[0] + b->n_tok - 1) return 1;
    for (int g = 0; g < b->n_kv_groups; ++g)
        if (!b->kv[g].seqused_h || b->kv[g].stream) return 1;
    const int64_t n = (b->n_tok + mb - 1) / mb;
    return n > kMbMax ? 1 : (int)n;
}

int Engine::stage_micro(Rank& r, const RadBatch* b, int n_mb) {
    const RadStream s = r.ctx.stream();
    const int64_t mb = cfg_.pp_microbatch, T = b->n_tok;
    const int G = b->n_kv_groups;
    const int64_t bytes = (int64_t)n_mb * kMbSlot * (int64_t)sizeof(int32_t);
    if (!r.mb_dev) {
        r.mb_dev  = static_cast<int32_t*>(rad_dev_alloc(kMbMax * kMbSlot * 4, RAD_MEM_DEVICE));
        r.mb_host = static_cast<int32_t*>(rad_dev_alloc(kMbMax * kMbSlot * 4, RAD_MEM_HOST_PINNED));
        if (!r.mb_dev || !r.mb_host) return RAD_E_NOMEM;
        RAD_TRY(rad_event_create(&r.mb_ev));
    }
    /* The previous step's upload has been read before its staging is rewritten. */
    if (r.mb_ev_armed) RAD_TRY(rad_event_sync(r.mb_ev));
    const int64_t c0 = b->positions_h[0];
    const int64_t cap = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    r.mb_batch.assign((size_t)n_mb, *b);
    r.mb_kv.resize((size_t)n_mb);
    r.mb_used_h.resize((size_t)n_mb);
    for (int m = 0; m < n_mb; ++m) {
        const int64_t a = (int64_t)m * mb, n = std::min<int64_t>(mb, T - a), end = a + n;
        const bool last = m + 1 == n_mb;
        int32_t* h = r.mb_host + (int64_t)m * kMbSlot;
        int32_t* d = r.mb_dev + (int64_t)m * kMbSlot;
        h[0] = 0; h[1] = (int32_t)n; h[2] = (int32_t)n; h[3] = (int32_t)(c0 + a);
        h[4] = (int32_t)(n - 1);
        std::vector<RadKVGroupBatch>& kv = r.mb_kv[(size_t)m];
        std::vector<int32_t>& used = r.mb_used_h[(size_t)m];
        kv.assign(b->kv, b->kv + G);
        used.assign((size_t)G, 0);
        for (int g = 0; g < G; ++g) {
            /* What the group holds once these rows are written: the step's, less the rows after. */
            used[(size_t)g] = std::max<int32_t>(0, b->kv[g].seqused_h[0] - (int32_t)(T - end));
            h[kMbGroupOff + g] = used[(size_t)g];
            if (kv[(size_t)g].slot_mapping) kv[(size_t)g].slot_mapping += a;
            kv[(size_t)g].seqused   = d + kMbGroupOff + g;
            kv[(size_t)g].seqused_h = &used[(size_t)g];
        }
        RadBatch& x = r.mb_batch[(size_t)m];
        x.n_tok       = n;
        x.token_ids   = b->token_ids + a;
        x.positions   = b->positions + a;
        x.positions_h = b->positions_h + a;
        x.cu_seqlens  = d + 0;
        x.q_lens      = d + 2;
        x.ctx_lens    = d + 3;
        x.max_q_len   = (int32_t)n;
        x.max_q_len_prefill = (int32_t)n;
        x.max_ctx_len = (int32_t)std::min<int64_t>(ctx_bound_bucket(c0 + a), cap);
        x.kv          = kv.data();
        x.kv_used_max_h = used.data();
        x.n_out       = last ? b->n_out : 0;
        x.out_ids     = last && b->n_out > 0 ? d + 4 : nullptr;
        x.n_checkpoints   = last ? b->n_checkpoints : 0;
        x.checkpoint_tok  = last ? b->checkpoint_tok : nullptr;
        x.checkpoint_slot = last ? b->checkpoint_slot : nullptr;
        /* The PLE's look-ahead rows follow the step's last token. */
        x.n_ahead     = last ? b->n_ahead : 0;
    }
    RAD_TRY(rad_memcpy_async(r.mb_dev, r.mb_host, bytes, s));
    RAD_TRY(rad_event_record(r.mb_ev, s));
    r.mb_ev_armed = true;

    const int st = r.stage;
    StageLink* in  = st > 0 ? links_[(size_t)st - 1].get() : nullptr;
    StageLink* out = st + 1 < (int)stages_.size() ? links_[(size_t)st].get() : nullptr;
    int status = RAD_OK;
    r.ctx.set_live(true);
    for (int m = 0; m < n_mb; ++m) {
        const RadBatch& x = r.mb_batch[(size_t)m];
        const uint64_t k = ++r.passes;
        const int p = (int)(k & 1);
        const int64_t rb = x.n_tok * r.carry_row_bytes;
        int rc = status;
        const bool tm = pp_timing() >= 2;
        uint64_t ta = tm ? rad_mono_ns() : 0, tb = ta, tc = ta, td = ta;
        if (in) {
            {
                std::unique_lock<std::mutex> lk(in->mu);
                in->cv.wait(lk, [&] { return in->posted >= k; });
            }
            if (tm) tb = rad_mono_ns();
            if (rc >= 0) rc = rad_event_wait(s, in->xout[p]);
            if (rc >= 0) rc = rad_memcpy_async(r.carry, in->xbuf[p], rb, s);
            if (rc >= 0) rc = rad_event_record(in->xin[p], s);
            {
                std::lock_guard<std::mutex> lk(in->mu);
                in->consumed = k;
            }
            in->cv.notify_all();
        }
        if (out) {
            /* The carry this micro-batch writes was taken in by the consumer two micro-batches
             * ago: wait for that copy's record to exist, then for the copy. */
            if (k > 2) {
                std::unique_lock<std::mutex> lk(out->mu);
                out->cv.wait(lk, [&] { return out->consumed >= k - 2; });
            }
            if (rc >= 0) rc = rad_event_wait(s, out->xin[p]);
        }
        if (tm) tc = rad_mono_ns();
        if (rc >= 0) {
            rc = r.ctx.run_step(&x);
            if (rc < 0) RAD_ERR("rank %d step %d micro-batch %d: %s", r.index, b->step, m,
                                r.ctx.step_error());
        }
        if (tm) td = rad_mono_ns();
        if (out) {
            if (rc >= 0) rc = rad_memcpy_async(out->xbuf[p], r.carry, rb, s);
            if (rc >= 0) rc = rad_event_record(out->xout[p], s);
            /* Posted whatever happened, so the next stage never waits forever. */
            {
                std::lock_guard<std::mutex> lk(out->mu);
                out->posted = k;
            }
            out->cv.notify_all();
        }
        if (tm)
            RAD_INFO("pp timing: step %d stage %d micro-batch %d: wait for the producer %.2f ms, "
                     "rest of the hand-in and the consumer %.2f ms, pass %.2f ms, hand-off %.2f ms",
                     b->step, st, m, (tb - ta) / 1e6, (tc - tb) / 1e6, (td - tc) / 1e6,
                     (rad_mono_ns() - td) / 1e6);
        if (rc < 0 && status >= 0) status = rc;
    }
    r.ctx.set_live(false);
    return status;
}

int Engine::stage_run(Rank& r, const RadBatch* b) {
    const bool timed = pp_timing() && b->phase == RAD_PHASE_PREFILL && b->n_tok > 64;
    const uint64_t t0 = timed ? rad_mono_ns() : 0;
    const int n_mb = stage_split(b);
    int s;
    if (n_mb > 1) {
        s = stage_micro(r, b, n_mb);
    } else {
        int hs = stage_enter(r, b);
        s = hs >= 0 ? r.ctx.run_step(b) : hs;
        hs = stage_leave(r, b);
        if (s >= 0 && hs < 0) s = hs;
    }
    if (timed) {
        /* RADIANCE_PP_TIMING: when this stage's card finished the step, from when its thread began
         * issuing it. The wait holds only this rank's thread, behind work already issued. */
        const uint64_t t1 = rad_mono_ns();
        (void)rad_stream_sync(r.ctx.stream());
        const uint64_t t2 = rad_mono_ns();
        RAD_INFO("pp timing: step %d stage %d: %lld tokens in %d pass%s, issued in %.2f ms, "
                 "done at %.2f ms", b->step, r.stage, (long long)b->n_tok, n_mb,
                 n_mb == 1 ? "" : "es", (t1 - t0) / 1e6, (t2 - t0) / 1e6);
    }
    return s;
}

}  /* namespace rad */
