/* hostarena.h -- fixed-size slots of host memory (pinned RAM or sparse MAP_SHARED mmap).
 *
 * Backs two stores: the KV tiers' block arena (core/mem/kvtier.h, one slot per cache entry) and
 * the linear-state snapshot store (KVManager::set_checkpoint_store, one slot per snapshot). Under
 * tensor parallelism a slot holds every rank's shard of its object, each at its own offset, so
 * one slot id (handed out by rank 0) names the object on every rank.
 *
 * Two backing modes:
 *   - Pinned mode (`open`): every slot lives in pinned host RAM (RAD_MEM_HOST_PINNED), because
 *     every byte is a PCIe transfer endpoint. Every object in a store has the same size for a
 *     given model, so a bitmap is the whole allocator.
 *   - Sparse mmap mode (`open_mmap`): slots live in a sparse MAP_SHARED file
 *     (`radiance-kv-<PID>-<N>.bin`, unlinked on close) behind a bounded pinned DMA bounce ring
 *     with a background copy thread. Hot KV stays in the Linux page cache at DDR5 speed and cold
 *     KV spills cleanly to NVMe without locking large KFD pinned RAM.
 *
 * Transfers are per run: with 4-token blocks a 200K-token conversation is 50K entries, and one
 * copy per entry makes the driver call rate the cost of a restore. Slots allocated together get
 * consecutive ids where possible, so a batch crosses the link as one strided copy per run. */
#pragma once
#include "rad_core.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rad {

class HostArena {
public:
    /* Bounded defaults for the pinned DMA bounce ring in mmap mode so pinned host RAM stays
     * modest (~256 MiB total) even for tens of GiB of sparse mmap KV cache. */
    static constexpr int64_t kDefaultMaxWbBounceBytes      = 192ll << 20;
    static constexpr int64_t kDefaultMaxRestoreBounceBytes =  64ll << 20;

    struct WbBatch {
        int32_t start = -1;
        int32_t count = 0;
        int32_t cap   = 0;
        bool valid() const { return start >= 0 && count > 0 && cap > 0; }
        int32_t slot_at(int32_t i) const { return (start + i) % cap; }
    };

    HostArena() = default;
    ~HostArena();
    HostArena(const HostArena&) = delete;
    HostArena& operator=(const HostArena&) = delete;

    /* Pinned mode: allocates cap_slots * slot_bytes of RAD_MEM_HOST_PINNED. */
    int  open(int64_t slot_bytes, int64_t cap_bytes);

    /* Sparse MAP_SHARED mmap mode: creates `radiance-kv-<PID>-<N>.bin` in `dir` (unlinked on
     * close) behind a pinned DMA bounce ring. `wb_bounce_slots` and `restore_bounce_slots` default
     * to bounded sizes when <= 0. */
    int  open_mmap(const char* dir, int64_t slot_bytes, int64_t cap_bytes,
                   int64_t wb_bounce_slots = 0, int64_t restore_bounce_slots = 0);
    /* Persistent sparse MAP_SHARED mmap mode at an exact `path` (NOT unlinked on close). When
     * `preserve_existing` is true, validates existing file size == n * slot_bytes and keeps its
     * contents intact for zero-copy in-place restart reload; otherwise truncates and recreates. */
    int  open_mmap_persistent(const char* path, bool preserve_existing, int64_t slot_bytes,
                              int64_t cap_bytes, int64_t wb_bounce_slots = 0,
                              int64_t restore_bounce_slots = 0);
    void close();

    bool enabled() const     { return base_ != nullptr; }
    bool mmap_backed() const { return mmap_mode_; }
    bool persistent() const  { return persistent_; }
    const std::string& disk_path() const { return disk_path_; }
    /* Drain background writer, msync(MS_SYNC), and fdatasync the mmap backing file. */
    int  sync_mmap();
    /* Stat the open mmap backing file (st_ino and st_size). */
    bool stat_backing(uint64_t* ino, int64_t* size) const;
    /* Mark a specific slot used during in-place restart reload. False if invalid or already used. */
    bool mark_slot_used(int32_t slot);

    /* In pinned mode, the owner serialises every call (IdleTiers under its mutex, the snapshot
     * store on the engine thread). In mmap mode, bitmap and bounce-ring state are guarded by an
     * internal mutex because the background writer reaps doomed slots asynchronously. */
    int64_t slot_bytes() const   { return slot_bytes_; }
    int64_t capacity()   const   { return cap_slots_; }   /* fixed at open */
    int64_t used_slots() const;
    int64_t cap_bytes()  const   { return slot_bytes_ * cap_slots_; }
    int64_t free_slots() const   { return cap_slots_ - used_slots(); }
    int64_t pinned_bytes() const {
        if (!base_) return 0;
        if (!mmap_mode_) return slot_bytes_ * cap_slots_;
        return (wb_cap_ + restore_cap_) * slot_bytes_;
    }

    /* alloc: -1 when full. The caller evicts and retries; victim policy belongs to the store's
     * owner, not the allocator. */
    bool    full() const { return used_slots() >= cap_slots_; }
    int32_t alloc() { int32_t got = 0; return alloc_run(1, &got); }
    /* Up to `want` consecutive slots: the first free run at or after the cursor. `*got` is the
     * count; the caller asks again for the rest. -1 when full. */
    int32_t alloc_run(int32_t want, int32_t* got);
    void    free(int32_t slot);
    /* Pin a live slot so free() defers recycling until unpin(). Used by off-lock persistence so
     * multi-GB disk writes can read immutable host/checkpoint slots without holding scheduler locks.
     * unpin() returns true if a deferred free completed and the slot returned to the free bitmap. */
    bool    pin(int32_t slot);
    bool    unpin(int32_t slot);
    bool    is_pinned(int32_t slot) const;
    /* Flush any coalesced pending hole-punch range in mmap mode (no-op in pinned mode). */
    void    flush_freed();
    bool    in_use(int32_t slot) const;
    void*   at(int32_t slot) const;

    /* ---------------- mmap write-back bounce ring ---------------- */
    int64_t wb_bounce_capacity() const { return wb_cap_; }
    int64_t wb_free_slots() const;
    /* Non-blocking acquire of `count` slots in the circular pinned write-back ring. */
    bool    wb_try_acquire(int32_t count, WbBatch* out);
    /* Wait until at least `want` write-back bounce slots are free (or close() begins). */
    bool    wb_wait_free(int32_t want);
    void*   wb_bounce_at(int32_t bounce_slot) const;
    /* Hand off a completed GPU D2H batch to the background mmap writer thread. */
    void    wb_commit(const WbBatch& b, const int32_t* host_slots, int32_t count);
    /* Release an uncommitted batch (e.g. GPU D2H failed). */
    void    wb_abort(const WbBatch& b);
    /* Wait until every committed write-back batch has been copied into the mmap file. */
    void    drain_wb();

    /* ---------------- mmap restore helpers ---------------- */
    int64_t restore_bounce_capacity() const { return restore_cap_; }
    void*   restore_bounce_at(int32_t bounce_slot) const;
    /* Coalesce contiguous slot runs and issue madvise(MADV_WILLNEED) for parallel NVMe readahead. */
    void    advise_willneed(const int32_t* slots, size_t n) const;
    /* Prefault all pages of `slot` into the Linux page cache (call outside locks). */
    void    prefault_slot(int32_t slot) const;
    /* Pin/unpin slots while an unlocked pre-stage restore reads from mmap so concurrent free()
     * defers bitmap recycling and hole-punching until unpin_restore_slots(). */
    void    pin_restore_slots(const int32_t* slots, size_t n);
    void    unpin_restore_slots(const int32_t* slots, size_t n);
    /* Read a slot's bytes transparently from the in-flight write-back bounce buffer if still
     * queued/copying, otherwise from the mmap mapping. */
    bool    read_slot_full(int32_t slot, void* dst) const;
    bool    read_slot_windows(int32_t slot, void* dst_rep, int64_t rep_bytes,
                              void* dst_own, int64_t own_off, int64_t own_bytes) const;

    /* Diagnostics and test hooks (mmap mode). */
    uint64_t wb_writes() const       { return wb_writes_.load(std::memory_order_relaxed); }
    uint64_t wb_overlay_hits() const { return wb_overlay_hits_.load(std::memory_order_relaxed); }
    uint64_t doomed_frees() const    { return doomed_frees_.load(std::memory_order_relaxed); }
    uint64_t holes_punched() const   { return holes_punched_.load(std::memory_order_relaxed); }
    void     set_wb_delay_hook(std::function<void(int32_t host_slot)> hook);

private:
    struct WbRingEntry {
        uint64_t batch_id = 0;
        int32_t  start = -1;
        int32_t  count = 0;
        bool     building = true;
        bool     done = false;
        int      active_reads = 0;
        std::vector<int32_t> host_slots;
    };
    struct InFlightLoc {
        uint64_t batch_id = 0;
        int32_t  bounce_slot = -1;
    };
    struct PunchRange {
        int32_t lo = -1;
        int32_t hi = -1;
    };

    bool    is_used_locked(int64_t s) const { return (bits_[(size_t)(s >> 6)] >> (s & 63)) & 1ull; }
    bool    is_deferred_locked(int64_t s) const {
        return !deferred_free_.empty() && ((deferred_free_[(size_t)(s >> 6)] >> (s & 63)) & 1ull);
    }
    bool    is_punching_locked(int64_t s) const {
        return punching_lo_ >= 0 && s >= punching_lo_ && s < punching_hi_;
    }
    void    release_slot_bitmap_locked(int32_t slot);
    void    maybe_reap_doomed_locked(int32_t slot);
    void    queue_punch_locked(int32_t slot);
    void    enqueue_punch_range_locked(int64_t min_bytes);
    void    reclaim_wb_front_locked();
    int     init_mmap_from_fd(int fd, std::string path, bool persistent, int64_t slot_bytes,
                              int64_t n, int64_t wb_bounce_slots, int64_t restore_bounce_slots);
    void    wb_writer_loop();
    void*   base_ = nullptr;
    int64_t slot_bytes_ = 0;
    int64_t used_ = 0;
    int64_t cap_slots_ = 0;
    int64_t cursor_ = 0;
    std::vector<uint64_t> bits_;
    std::vector<uint32_t> pin_cnt_;
    std::vector<uint64_t> deferred_free_;

    /* ---- mmap mode state ---- */
    bool        mmap_mode_ = false;
    bool        persistent_ = false;
    int         fd_ = -1;
    int64_t     mapped_bytes_ = 0;
    int64_t     page_size_ = 4096;
    bool        punch_supported_ = true;
    int32_t     punch_lo_ = -1;
    int32_t     punch_hi_ = -1;
    int32_t     punching_lo_ = -1;   /* slots currently being hole-punched by wb_thread_ */
    int32_t     punching_hi_ = -1;
    std::deque<PunchRange> punch_queue_;
    std::string disk_path_;
    std::string open_path_key_;

    void*   wb_base_ = nullptr;
    int64_t wb_cap_ = 0;
    int32_t wb_head_ = 0;
    int32_t wb_tail_ = 0;
    int64_t wb_used_ = 0;
    uint64_t wb_next_batch_id_ = 1;

    void*   restore_base_ = nullptr;
    int64_t restore_cap_ = 0;

    mutable std::mutex      mu_;
    std::condition_variable wb_cv_;
    std::condition_variable wb_free_cv_;
    bool                    wb_stop_ = false;
    std::deque<WbRingEntry> wb_ring_;
    std::unordered_map<int32_t, InFlightLoc> in_flight_wb_;
    std::unordered_map<int32_t, int>         restore_pins_;
    std::unordered_set<int32_t>              doomed_slots_;
    std::thread                              wb_thread_;
    std::function<void(int32_t)>             wb_delay_hook_;

    mutable std::atomic<uint64_t> wb_writes_{0};
    mutable std::atomic<uint64_t> wb_overlay_hits_{0};
    mutable std::atomic<uint64_t> doomed_frees_{0};
    mutable std::atomic<uint64_t> holes_punched_{0};
};

}  /* namespace rad */
