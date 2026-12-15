/* nvmearena.cpp -- bitmap slot allocator for the raw NVMe KV tier. */
#include "mem/nvmearena.h"

#include <algorithm>
#include <limits>

namespace rad {

int NvmeArena::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    if (slot_bytes <= 0 || cap_bytes <= 0) return RAD_E_INVAL;
    if ((slot_bytes % kBlockBytes) != 0) return RAD_E_INVAL;
    const int64_t cap = cap_bytes / slot_bytes;
    if (cap <= 0 || cap > std::numeric_limits<int32_t>::max()) return RAD_E_INVAL;
    slot_bytes_ = slot_bytes;
    cap_slots_ = cap;
    used_ = 0;
    cursor_ = 0;
    bits_.assign((size_t)((cap + 63) / 64), 0ull);
    return RAD_OK;
}

void NvmeArena::close() {
    slot_bytes_ = 0;
    cap_slots_ = 0;
    used_ = 0;
    cursor_ = 0;
    bits_.clear();
}

int32_t NvmeArena::alloc_run(int32_t want, int32_t* got) {
    if (got) *got = 0;
    if (!enabled() || want <= 0 || used_ >= cap_slots_) return -1;
    const int64_t n = cap_slots_;
    const size_t nw = bits_.size();
    /* Scan by 64-bit words from cursor_, wrapping once, exactly like HostArena. */
    int64_t start = -1;
    for (int pass = 0; pass < 2 && start < 0; ++pass) {
        int64_t pos = (pass == 0) ? cursor_ : 0;
        const int64_t end = (pass == 0) ? n : cursor_;
        while (pos < end) {
            const size_t wi = (size_t)(pos >> 6);
            if (wi >= nw) break;
            const int bit = (int)(pos & 63);
            uint64_t w = bits_[wi] | ((1ull << bit) - 1ull);
            if (w == ~0ull) {
                pos = (int64_t)(wi + 1) << 6;
                continue;
            }
            const int free_bit = __builtin_ctzll(~w);
            const int64_t cand = ((int64_t)wi << 6) + free_bit;
            if (cand >= end) break;
            start = cand;
            break;
        }
    }
    if (start < 0) return -1;

    int32_t run = 0;
    while (run < want && start + run < n && !is_used(start + run)) {
        const int64_t s = start + run;
        bits_[(size_t)(s >> 6)] |= (1ull << (s & 63));
        ++run;
    }
    used_ += run;
    cursor_ = (start + run) % n;
    if (got) *got = run;
    return (int32_t)start;
}

void NvmeArena::free(int32_t slot) {
    if (!enabled() || slot < 0 || slot >= cap_slots_) return;
    const uint64_t mask = 1ull << (slot & 63);
    uint64_t& word = bits_[(size_t)(slot >> 6)];
    if (!(word & mask)) return;
    word &= ~mask;
    --used_;
}

}  /* namespace rad */
