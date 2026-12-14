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
 * Without --pp there is one stage and none of this runs.
 */
#include "engine_priv.h"
#include "device/device.h"

namespace rad {

void Engine::stages_plan() {
    stages_.clear();
    const int pp = cfg_.pp > 1 ? cfg_.pp : 1;
    const int64_t n = meta_.n_layers;
    stages_.resize((size_t)pp);
    /* An even split by layer count, the first n % pp stages one layer longer. */
    const int64_t base = n / pp, extra = n % pp;
    for (int s = 0; s < pp; ++s) {
        Stage& st = stages_[(size_t)s];
        st.lo = (int64_t)s * base + std::min<int64_t>(s, extra);
        st.hi = st.lo + base + (s < extra ? 1 : 0);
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
        RAD_TRY(rad_dev_set(dst.device));
        RAD_TRY(rad_event_create_as(&L->in, 0));
        RAD_INFO("pipeline: stage %zu (card %d) hands stage %zu (card %d) %lld bytes a token, %s",
                 s, src.device, s + 1, dst.device, (long long)src.carry_row_bytes,
                 L->peer ? "peer to peer" : "through pinned host memory");
        links_.push_back(std::move(L));
    }
    return rad_dev_set(ranks_[0]->device);
}

void Engine::stage_links_close() {
    for (auto& L : links_) {
        if (!L) continue;
        if (L->out) rad_event_destroy(L->out);
        if (L->in) rad_event_destroy(L->in);
        if (L->bounce) rad_dev_free(L->bounce, RAD_MEM_HOST_PINNED);
    }
    links_.clear();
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
    RAD_TRY(rad_event_wait(s, L.out));
    RAD_TRY(rad_memcpy_async(r.carry, L.peer ? src.carry : L.bounce, bytes, s));
    return rad_event_record(L.in, s);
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

}  /* namespace rad */
