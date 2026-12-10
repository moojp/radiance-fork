/* pool.h -- a byte pool for conditional weights: the other arm of the placement A/B.
 *
 * The engine's placement is one slab per class (planner.h, "the slab class"): a class is keyed on
 * the unit kind and its size, every slot has the class's stride, and a heat-engine swap is one
 * promotion against one demotion *in the same class* (heat.cpp). That is exact and
 * fragmentation-proof, and it partitions VRAM by width: with four expert rates a layer has up to
 * eight classes, and a u6 expert can never take a slot freed by a u2 one.
 *
 * This header is the alternative's two host-side halves:
 *   - BytePool: one arena per projection, variable-size blocks with best-fit placement, a free
 *     list kept coalesced, and the fragmentation number the policy needs;
 *   - pick_swap(): the multi-victim policy -- promote the hottest non-resident unit and evict the
 *     coldest residents (one, two or three, any rate) until its stride fits, with the same
 *     hysteresis/min_gain guard the per-class engine uses.
 *
 * COMPILED AND TESTED (2026-12-10, pool_test green — its first-ever run also caught a
 * use-after-invalidate in allocate(), fixed). NOT WIRED into Plan/Mover yet. Next:
 *   2. give Plan a pool arm (SlabClass -> one arena per unit kind, plan.expert_pooled), have Mover
 *      allocate/free through BytePool instead of integer slots, and let a Swap carry victims;
 *   3. a knob (`placement: expert_tiered` vs `expert_pooled`) so both arms run the same .rad.
 * It buys hit rate only where a class is starved; it costs the mover's integer bookkeeping.
 * PRIORITY (operator 2026-12-10): size-aware eviction, no partition — but a uniform (one-class)
 * model must NOT change behaviour; the slab engine stays its default and the pool arm engages
 * only where classes actually partition the pool.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace rad {

/* One byte arena, blocks kept sorted by offset and coalesced on release. Best fit, because the
 * units of a projection have a handful of distinct sizes (one per rate) and best fit keeps the
 * few large runs the biggest one needs; first fit would strand the u6-sized holes on u2 units. */
class BytePool {
public:
    struct Block {
        int64_t off = 0, len = 0;
        bool    used = false;
    };

    void reset(int64_t bytes, int64_t align = 256) {
        align_ = align > 0 ? align : 1;
        cap_ = round_up(bytes, align_);
        used_ = 0;
        b_.clear();
        if (cap_ > 0) b_.push_back(Block{ 0, cap_, false });
    }

    int64_t capacity() const { return cap_; }
    int64_t used() const { return used_; }
    int64_t free_bytes() const { return cap_ - used_; }
    int64_t align() const { return align_; }

    /* The largest free run: a promotion needs a run of its own stride, and fragmentation is what
     * a pool can do that a slab cannot (strand the big holes). */
    int64_t largest_free() const {
        int64_t best = 0;
        for (const Block& b : b_)
            if (!b.used) best = std::max(best, b.len);
        return best;
    }
    /* Free bytes that are not in the largest run: what an allocation cannot use. */
    int64_t fragmented() const { return free_bytes() - largest_free(); }

    /* Best-fit allocation. False when no run is large enough; `off` unset then. */
    bool allocate(int64_t bytes, int64_t* off) {
        const int64_t need = round_up(bytes, align_);
        if (need <= 0 || need > free_bytes()) return false;
        size_t best = b_.size();
        for (size_t i = 0; i < b_.size(); ++i)
            if (!b_[i].used && b_[i].len >= need &&
                (best == b_.size() || b_[i].len < b_[best].len))
                best = i;
        if (best == b_.size()) return false;
        /* Index access only: the insert below can reallocate b_, so no Block& may be held
         * across it -- the reference would write `used` into freed memory (caught by the
         * first-ever run of pool_test, 2026-12-10). */
        if (b_[best].len > need) {
            const Block rest{ b_[best].off + need, b_[best].len - need, false };
            b_[best].len = need;
            b_.insert(b_.begin() + (long)best + 1, rest);
        }
        b_[best].used = true;
        used_ += need;
        if (off) *off = b_[best].off;
        return true;
    }

    /* Release the block at `off` (the start of an allocation) and coalesce with free neighbours. */
    bool release(int64_t off) {
        for (size_t i = 0; i < b_.size(); ++i) {
            if (b_[i].off != off) continue;
            if (!b_[i].used) return false;   /* double free */
            b_[i].used = false;
            used_ -= b_[i].len;
            /* Coalesce backwards, then forwards (blocks stay sorted by offset). */
            if (i > 0 && !b_[i - 1].used) {
                b_[i - 1].len += b_[i].len;
                b_.erase(b_.begin() + (long)i);
                --i;
            }
            if (i + 1 < b_.size() && !b_[i + 1].used) {
                b_[i].len += b_[i + 1].len;
                b_.erase(b_.begin() + (long)i + 1);
            }
            return true;
        }
        return false;
    }

    /* Blocks, for tests and the startup report. */
    const std::vector<Block>& blocks() const { return b_; }

private:
    static int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

    std::vector<Block> b_;
    int64_t cap_ = 0, used_ = 0, align_ = 256;
};

/* One movable unit as the pool policy sees it. `resident` is VRAM, `pinned` never leaves the card
 * (the units a slab keeps for the slow paths), `bytes` the unit's own stride. */
struct PoolUnit {
    int32_t id = -1;
    int64_t bytes = 0;
    float   heat = 0.0f;
    bool    resident = false;
    bool    pinned = false;
};

struct PoolParams {
    float hysteresis = 1.25f;   /* a victim must be this much colder than the candidate */
    float min_gain = 1.5f;      /* plus this much heat, so a zero-heat victim is not free */
};

/* A promotion and the residents it evicts: one, two or three, any size. Empty `victims` means the
 * free bytes already hold it. */
struct PoolSwap {
    int32_t              promote = -1;
    std::vector<int32_t> victims;
    int64_t              freed_bytes = 0;
};

/* The multi-victim policy, the direct counterpart of the per-class pick(): the hottest
 * non-resident movable unit, its victims the coldest residents that are not pinned, until
 * `free_bytes + freed` holds its stride. Every victim must pass the same guard (candidate at
 * least victim*hysteresis + min_gain), so a pool cannot trade a hot unit for a nearly-as-hot one.
 * Returns false when the pool cannot host the candidate, or nothing passes the guard. */
inline bool pick_pool_swap(const std::vector<PoolUnit>& units, int64_t free_bytes,
                           const PoolParams& p, PoolSwap* out) {
    if (!out) return false;
    out->victims.clear();
    out->freed_bytes = 0;

    const PoolUnit* hot = nullptr;
    for (const PoolUnit& u : units)
        if (!u.resident && !u.pinned && u.heat > 0.0f && (!hot || u.heat > hot->heat))
            hot = &u;
    if (!hot) return false;
    out->promote = hot->id;
    if (free_bytes >= hot->bytes) return true;   /* a shadow slot holds it */

    std::vector<const PoolUnit*> cold;
    for (const PoolUnit& u : units)
        if (u.resident && !u.pinned && u.id != hot->id) cold.push_back(&u);
    std::sort(cold.begin(), cold.end(), [](const PoolUnit* a, const PoolUnit* b) {
        return a->heat != b->heat ? a->heat < b->heat : a->id < b->id;
    });

    int64_t freed = 0;
    for (const PoolUnit* v : cold) {
        if (free_bytes + freed >= hot->bytes) break;
        /* The guard against thrash: every victim must be far enough below the candidate. */
        if (hot->heat < v->heat * p.hysteresis + p.min_gain) return false;
        out->victims.push_back(v->id);
        freed += v->bytes;
    }
    if (free_bytes + freed < hot->bytes) {
        out->victims.clear();
        return false;
    }
    out->freed_bytes = freed;
    return true;
}

}  // namespace rad
