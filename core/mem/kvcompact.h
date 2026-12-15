/* kvcompact.h -- when the KV loan's compaction runs, and the life of one pass (M-15b).
 *
 * The loan reaches down only to the highest held block, so under eviction pressure the pool keeps
 * free holes under entries left high that nothing can lend (KVManager::SpareSplit, `held_top -
 * held`). PrefixCache::plan_compaction moves the highest cache-only blocks down into them; this
 * decides when a pass runs and carries it until its sources can be given back.
 *
 * core/mem has no stream (spec §5.4), so the device work is the caller's, through Hooks: the engine
 * copies on every rank's compute stream (runtime/kvmove.h) and records an event per rank. A test
 * drives every branch with hooks of its own.
 *
 * Where it acts: only with the prefix cache's host tier off (`prefix-cache-mib: 0`), where finished
 * conversations stay in VRAM and the pool evicts. With the tier on (the served configs' 16384 MiB)
 * an entry above the holes is written back and dropped for the loan instead (drop_clean), and
 * PrefixCache::plan_compaction moves nothing, by design.
 *
 * One tick, under the scheduler's lock, once per loan tick:
 *   1. a pass in flight: while any rank's copy is pending, nothing else happens; once all have
 *      landed, the sources go back to the free list (KVManager::release_block); on a device fault,
 *      or on a pass that could not be issued, everything issued is drained, the moved entries are
 *      forgotten (their new blocks may hold nothing), the sources released and compaction stops.
 *      A sequence that adopted a moved block from a lookup during the pass keeps it: a fault the
 *      event reports is a device fault, which the engine does not survive (spec §17, rad_device.h)
 *      -- the copies ran on the compute stream, so the step that would read that block fails on
 *      the same wedged queue and the engine exits before any output is served from it. A pass that
 *      could not be issued has had no step behind it read the destinations: the drain completes
 *      before anything else is enqueued, and only entries the cache holds alone moved;
 *   2. otherwise a new pass is planned when all of these hold:
 *      - pressure: the prefix cache has evicted since the pool was last compact (a pool that
 *        backs its worst case packs from the bottom and is never walked);
 *      - the holes under the binding group's held top are at least `min_bytes`; under it the
 *        pressure is cleared until the next eviction;
 *      - the expert slab wants more than the loan reaches now: `slab_ceiling()` is above the
 *        spare, both in the KV lender's measure, tokens (Mover::set_loan(kLendKV, ...) takes the
 *        offer KVManager::spare_tokens() gave);
 *      - no request is waiting for admission or still placing its prompt (`busy()`): a pass takes
 *        free blocks and lends what it frees at the moment admission wants them, which measured
 *        as fewer resume hits and a higher resume TTFT when passes ran through a burst of
 *        returning conversations (measurements/M-15b.md). The pressure is kept for after it;
 *      - the pass finds something to move; one that finds nothing also clears the pressure. */
#pragma once
#include "mem/kv.h"
#include "mem/prefix.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace rad {

struct KvCompactConfig {
    int64_t min_bytes  = int64_t(256) << 20;   /* RADIANCE_KV_COMPACT_MIB; 0 is off */
    int64_t max_blocks = 1024;                 /* RADIANCE_KV_COMPACT_BLOCKS; 0 is off */
    bool on() const { return min_bytes > 0 && max_blocks > 0; }
};

/* The two variables as the engine reads them: unset or empty keeps the default; a value that is
 * not a whole number, or is negative, is 0 (off), so a typo never compacts at a threshold nobody
 * asked for. */
KvCompactConfig kv_compact_config(const char* mib, const char* blocks);

class KvCompactor {
public:
    struct Hooks {
        /* Enqueue every copy on every rank, then the marks landed() reads. False when any rank
         * could not; the compactor then drains and undoes the pass. */
        std::function<bool(const std::vector<BlockCopy>&)> issue;
        /* 1 when every rank's copies have landed, 0 while one is pending, negative on a fault. */
        std::function<int()> landed;
        /* Wait for everything issued on every rank, whatever its state. */
        std::function<void()> drain;
        /* The loan, in KV tokens, that would cover every slot the expert slabs carved from the
         * KV lender: the most over the ranks (Mover::loan_ceiling(kLendKV)). */
        std::function<int64_t()> slab_ceiling;
        /* True while the pool is about to be asked for blocks: a request waiting for admission
         * or one still placing its prompt (Scheduler::admitting_locked). No pass is planned
         * then; a pass already in flight still lands. */
        std::function<bool()> busy;
    };
    enum class Tick {
        Off,        /* compaction is off (config, no cache, or stopped by a failure) */
        Idle,       /* nothing to do this tick */
        Deferred,   /* a pass is due but admission is busy; it waits for a quiet tick */
        Waiting,    /* a pass is in flight */
        Landed,     /* the pass in flight landed; its sources went back this tick */
        Issued,     /* a new pass was issued */
        Failed,     /* a pass failed; compaction is now off */
    };
    struct Stats {
        int64_t passes = 0;      /* passes that landed */
        int64_t moved = 0;       /* blocks those passes moved */
        int64_t failures = 0;
    };

    /* `kv` and `pc` are rank 0's. Off when the cache is not enabled. */
    void configure(const KvCompactConfig& cfg, KVManager* kv, PrefixCache* pc, Hooks hooks);
    bool on() const { return on_; }
    bool in_flight() const { return !moving_.empty(); }
    bool pressure() const { return pressure_; }
    const Stats& stats() const { return st_; }
    const KvCompactConfig& config() const { return cfg_; }

    /* Steps 1 and 2 above. A pass that lands is followed by a new plan in the same tick, so a
     * pool far over the bar compacts a pass a tick. */
    Tick tick();

private:
    /* Drain, forget the moved entries, release the sources, stop. */
    void fail(const char* why);

    KvCompactConfig cfg_;
    KVManager*   kv_ = nullptr;
    PrefixCache* pc_ = nullptr;
    Hooks        hooks_;
    bool         on_ = false;
    bool         pressure_ = false;
    int64_t      evictions_seen_ = 0;
    std::vector<PrefixCache::Move> moving_;
    Stats        st_;
};

}  /* namespace rad */
