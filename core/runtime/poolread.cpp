/* poolread.cpp -- the pooled reads' host half: Ctx::po_*. See poolread.h for what it does. */
#include "ctx.h"
#include "po_state.h"
#include "rad_internal.h"
#include "wtab.h"

#include <cstring>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_po_plan_launch(const int32_t*, const int32_t*, void* const*, rad::PoBases, int, int,
                                  int, int, int, rad::PoPart*, rad::PoCtl*, void*) {
    return -1;
}
extern "C" int rad_po_exchange_launch(rad::PoCtl*, uint16_t*, int, rad::PoArea, void*) { return -1; }
#endif

namespace rad {

namespace {
constexpr int64_t kPoScratchBytes = (int64_t)2 * kPoMaxSlots * 2 * kPoMaxFf * 2;
constexpr int64_t kPoFlagBytes = 4096;
static_assert((int64_t)kPoMaxSlots * 2 * 4 <= kPoFlagBytes, "one flag word a (pick, half)");
constexpr size_t kPoTable = (size_t)kPoMaxLayers * kPoMaxNe;

void po_free(PoState& x) {
    if (x.ft) rad_dev_free(x.ft, RAD_MEM_DEVICE);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.own) {
        if (x.own->area.scratch) rad_dev_free(x.own->area.scratch, RAD_MEM_HOST_PINNED);
        if (x.own->area.flags) rad_dev_free(x.own->area.flags, RAD_MEM_HOST_PINNED);
    }
    x.ft = nullptr;
    x.ctl = nullptr;
    x.own.reset();
}
}  // namespace

bool Ctx::po_open(PoShared* sh, int world, const int32_t* rd, const uint64_t* lo,
                  const uint64_t* hi, int n) {
    if (po_) return true;
    if (device_is_host() || world < 2 || world > kPoMaxRanks || rank_ < 0 || rank_ >= world ||
        !rd || rd[0] < 0 || rd[0] >= rd[1] || rd[1] >= world)
        return false;
#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
    (void)sh; (void)lo; (void)hi; (void)n;
    return false;
#else
    auto x = std::make_unique<PoState>();
    x->world = world;
    x->rd[0] = rd[0];
    x->rd[1] = rd[1];
    for (int i = 0; i < n && x->n_pools < kPoMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        x->lo[x->n_pools] = lo[i];
        x->hi[x->n_pools] = hi[i];
        ++x->n_pools;
    }
    if (rad_dev_set(device_) < 0) return false;
    if (!sh) {
        x->own = std::make_unique<PoShared>();
        x->own->snap[0].assign(kPoTable, nullptr);
        x->own->snap[1].assign(kPoTable, nullptr);
        x->own->area.scratch = (uint16_t*)rad_dev_alloc(kPoScratchBytes, RAD_MEM_HOST_PINNED);
        x->own->area.flags = (uint32_t*)rad_dev_alloc(kPoFlagBytes, RAD_MEM_HOST_PINNED);
        if (x->own->area.scratch) std::memset(x->own->area.scratch, 0, (size_t)kPoScratchBytes);
        if (x->own->area.flags) std::memset(x->own->area.flags, 0, (size_t)kPoFlagBytes);
        sh = x->own.get();
    }
    x->sh = sh;
    x->ft = (void**)rad_dev_alloc((int64_t)(kPoTable * sizeof(void*)), RAD_MEM_DEVICE);
    x->ctl = (PoCtl*)rad_dev_alloc((int64_t)sizeof(PoCtl), RAD_MEM_DEVICE);
    const bool ok = sh->area.scratch && sh->area.flags && x->ft && x->ctl &&
                    rad_dev_device_ptr(sh->area.scratch) == (void*)sh->area.scratch &&
                    rad_dev_device_ptr(sh->area.flags) == (void*)sh->area.flags &&
                    rad_memset_async(x->ft, 0, (int64_t)(kPoTable * sizeof(void*)), stream_) >= 0 &&
                    rad_memset_async(x->ctl, 0, (int64_t)sizeof(PoCtl), stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: pooled reads off: no memory for them, or the card does not address "
                 "pinned memory at its host address", rank_);
        po_free(*x);
        return false;
    }
    x->shadow.assign(kPoTable, nullptr);
    x->layers.resize((size_t)kPoMaxLayers);
    RAD_INFO("rank %d: pooled reads on over %d ranks (%d pool ranges), ranks %d and %d read", rank_,
             world, x->n_pools, x->rd[0], x->rd[1]);
    po_ = std::move(x);
    return true;
#endif
}

PoShared* Ctx::po_shared() const { return po_ ? po_->sh : nullptr; }

void Ctx::po_close() {
    if (!po_) return;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    RAD_INFO("rank %d: pooled reads: %llu plans", rank_, (unsigned long long)po_->n_plans);
    po_free(*po_);
    po_.reset();
}

/* After the step's mover work, before the step's last barrier: this rank's pooled experts for the
 * next step. An address counts only inside this rank's pool and with no copy into it pending, so a
 * helper never reads a slot that is being filled; a slot freed by a promotion is not named here
 * again, and the owner's quarantine of it waits behind the layers that read it this step (the
 * owner waits there for the helpers' halves). */
void Ctx::po_capture() {
    if (!po_) return;
    PoState& x = *po_;
    std::vector<void*>& snap = x.sh->snap[x.n_cap & 1];
    for (size_t l = 0; l < x.layers.size(); ++l) {
        const PoLayer& L = x.layers[l];
        if (!L.seen) continue;
        void** row = snap.data() + l * kPoMaxNe + (size_t)L.base;
        for (int32_t i = 0; i < L.ne; ++i) {
            void* v = nullptr;
            const WeightSlot* s = residency_ ? residency_->lookup(L.gu[(size_t)i]) : nullptr;
            if (s && s->ptr && (!s->ready || rad_event_query(s->ready) == 1)) {
                const uint64_t p = (uint64_t)(uintptr_t)s->ptr;
                for (int k = 0; k < x.n_pools; ++k)
                    if (p >= x.lo[k] && p < x.hi[k]) { v = s->ptr; break; }
            }
            row[i] = v;
        }
    }
    ++x.n_cap;
}

/* At the step's start, before the pass: the miss table from every rank's snapshot of the last
 * step, the same on every card. Values travel in the patch kernels' arguments (wtab.h). */
int Ctx::po_apply() {
    if (!po_) return RAD_OK;
    PoState& x = *po_;
    if (x.n_cap == 0 || x.n_app == x.n_cap) return RAD_OK;
    x.n_app = x.n_cap;
    const std::vector<void*>& snap = x.sh->snap[(x.n_cap - 1) & 1];
    WtabPatch p;
    for (size_t l = 0; l < x.layers.size(); ++l) {
        const PoLayer& L = x.layers[l];
        if (!L.seen) continue;
        for (int32_t e = 0; e < L.ne_all; ++e) {
            const size_t i = l * kPoMaxNe + (size_t)e;
            if (snap[i] == x.shadow[i]) continue;
            x.shadow[i] = snap[i];
            p.dst[p.n] = x.ft + i;
            p.val[p.n] = snap[i];
            if (++p.n == (uint32_t)kWtabPatch) {
                if (wtab_patch(p, stream_) < 0) return RAD_E_DEVICE;
                p.n = 0;
            }
        }
    }
    if (p.n && wtab_patch(p, stream_) < 0) return RAD_E_DEVICE;
    return RAD_OK;
}

int Ctx::po_plan(const RadPoolPlan* d) {
    if (!po_ || !d) return 0;
    PoState& x = *po_;
    const int64_t slots = d->rows * d->top_k;
    if (d->world != x.world || d->layer < 0 || d->layer >= kPoMaxLayers || d->rows <= 0 ||
        d->rows > kPoMaxRows || slots > kPoMaxSlots || d->top_k <= 0 || d->n_expert <= 0 ||
        d->n_expert_all > kPoMaxNe || d->n_ff <= 0 || d->n_ff > kPoMaxFf || d->n_ff % 8 ||
        !d->bases || !d->gu)
        return 0;
    PoBases bs{};
    for (int r = 0; r <= x.world; ++r) bs.b[r] = (int32_t)d->bases[r];
    bs.rd[0] = x.rd[0];
    bs.rd[1] = x.rd[1];
    if (bs.b[0] != 0 || bs.b[x.world] != d->n_expert_all ||
        bs.b[rank_] + d->n_expert != bs.b[rank_ + 1])
        return 0;
    if (!x.bases_set) {
        x.bases = bs;
        x.bases_set = true;
    } else if (std::memcmp(&bs, &x.bases, sizeof bs) != 0) {
        return 0;   /* one split for every layer */
    }
    PoLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.ne = (int32_t)d->n_expert;
        L.base = bs.b[rank_];
        L.ne_all = (int32_t)d->n_expert_all;
        L.gu.assign(d->gu, d->gu + d->n_expert);
        L.seen = true;
    }
    const int32_t* ids = (const int32_t*)buf_ptr(d->ids);
    const int32_t* sorted = (const int32_t*)buf_ptr(d->sorted);
    PoPart* part = (PoPart*)buf_ptr(d->part);
    if (!ids || !sorted || !part) return 0;
    if (rad_po_plan_launch(ids + d->r0 * d->top_k, sorted, x.ft + (size_t)d->layer * kPoMaxNe, bs,
                           x.world, rank_, (int)slots, (int)d->top_k, (int)d->n_ff, part, x.ctl,
                           (void*)cur_stream()))
        return RAD_E_DEVICE;
    ++x.n_plans;
    return 1;
}

int Ctx::po_exchange(rad_buf egu, int64_t n_ff) {
    if (!po_) return RAD_OK;
    uint16_t* y = (uint16_t*)buf_ptr(egu);
    if (!y) return RAD_E_INVAL;
    if (rad_po_exchange_launch(po_->ctl, y, (int)n_ff, po_->sh->area, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

}  /* namespace rad */
