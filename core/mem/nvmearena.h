/* nvmearena.h -- fixed-size slot allocator over a raw NVMe namespace (MFlashKV).
 *
 * Mirrors HostArena (core/mem/hostarena.h) for the cold NVMe KV tier: every cache entry occupies
 * one fixed-size slot of 4 KiB-aligned NVMe blocks. No host RAM is allocated or pinned; slots
 * index contiguous LBA windows on the MFlashKV local NVMe target (per-rank regions under tensor
 * parallelism, so a contiguous run of slot ids transfers in one SlabRequest on every rank). */
#pragma once
#include "rad_core.h"

#include <cstdint>
#include <vector>

namespace rad {

class NvmeArena {
public:
    static constexpr int64_t kBlockBytes = 4096;

    int  open(int64_t slot_bytes, int64_t cap_bytes);
    void close();
    bool enabled() const { return cap_slots_ > 0 && slot_bytes_ > 0; }

    /* Not thread-safe: IdleTiers serialises every call under its mutex. */
    int64_t slot_bytes()  const { return slot_bytes_; }
    int64_t slot_blocks() const { return slot_bytes_ / kBlockBytes; }
    int64_t capacity()    const { return cap_slots_; }
    int64_t used_slots()  const { return used_; }
    int64_t free_slots()  const { return cap_slots_ - used_; }
    int64_t cap_bytes()   const { return slot_bytes_ * cap_slots_; }
    int64_t used_bytes()  const { return slot_bytes_ * used_; }

    bool    full() const { return used_ >= cap_slots_; }
    int32_t alloc() { int32_t got = 0; return alloc_run(1, &got); }
    /* Up to `want` consecutive slots starting at or after the cursor. `*got` is the count;
     * -1 when full. Consecutive slot ids coalesce into a single MFlashKV SlabRequest. */
    int32_t alloc_run(int32_t want, int32_t* got);
    void    free(int32_t slot);
    bool    in_use(int32_t slot) const {
        return slot >= 0 && slot < cap_slots_ && is_used(slot);
    }

private:
    bool is_used(int64_t s) const { return (bits_[(size_t)(s >> 6)] >> (s & 63)) & 1ull; }

    int64_t slot_bytes_ = 0;
    int64_t cap_slots_ = 0;
    int64_t used_ = 0;
    int64_t cursor_ = 0;
    std::vector<uint64_t> bits_;
};

}  /* namespace rad */
