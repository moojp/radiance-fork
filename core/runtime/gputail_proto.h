/* gputail_proto.h -- host/device POD protocol shared by gputail.cpp and gputail.hip.
 *
 * Synchronization contract:
 *   - Bounded 2-slot ping-pong ring (kRingSlots = 2), selected by `slot = seq & 1`. Because
 *     rank_stream places BARRIER_AND(ev_L) + merge(L) strictly before post(L+1), at most one
 *     layer executes on rank_stream between post and merge at any time, and consecutive non-empty
 *     posts strictly alternate slots so rank GPU, host worker, and tail GPU never share a slot.
 *   - Each post() allocates a fresh GPU-only HSA completion signal via rad_event_dma() (initial
 *     value 1) and passes its system-visible 64-bit value address (`sig_word`) to gt_post_k.
 *   - Single-writer ownership of `sig_word` with ZERO PCIe AtomicOp RMWs to host RAM:
 *       * On empty (`n_jobs == 0`) or dead passes, gt_post_k writes `*sig_word = 0` directly on
 *         the rank GPU without waking the worker.
 *       * On non-empty live passes, gt_post_k hands `sig_word` to the host worker via Mailbox.
 *         The tail GPU runs pure compute + plane write (no GPU-side writes to `sig_word`) and
 *         records a non-local system-scope event (`tail_done_ev_`). The host worker waits up to
 *         `timeout_ms_` on `tail_done_ev_`, sets `meta->ok` (1 on success, 0 on timeout/error),
 *         and is the SOLE writer storing `*sig_word = 0` to release rank_stream's BARRIER_AND.
 *   - Rank-side merge / merge_add run strictly behind hardware `rad_event_wait(rank_stream, ev)`
 *     (HSA_PACKET_TYPE_BARRIER_AND with system-scope acquire): zero GPU spin-wait kernels.
 */
#pragma once
#include "runtime/gputail.h"

#include <cstdint>

namespace rad {
namespace gt {

constexpr int kRingSlots   = 2;
constexpr int kMaskWords   = (kGpuTailMaxNe + 63) / 64;   /* 8 x uint64_t = 512 experts */
constexpr int kMergeBlocks = 32;

/* Static bitmask of Tier::PeerVRAM experts for one routed layer (64 bytes, passed by value). */
struct PeerMask {
    uint64_t bits[kMaskWords];
};

/* One routed peer expert active in the current pass. Weight pointers live statically on the host
 * (from PeerSlab) and are not transmitted over PCIe in the mailbox. */
struct Job {
    int32_t expert;
    int32_t row0;     /* destination start row in rank edn (merge mode) or packed tail order */
    int32_t n;        /* routed slot count for this expert */
    int32_t cls;      /* parity class (expert & 1) */
};

/* Pinned host-mapped mailbox (one per ring slot), written by gt_post_k and read by tail worker. */
struct alignas(64) Mailbox {
    volatile uint32_t seq;
    int32_t           layer;
    int32_t           rows;
    int32_t           n_embd;
    int32_t           n_as;
    int32_t           top_k;
    int32_t           n_jobs;
    int32_t           n_rows;
    int32_t           gather_mode;
    int32_t           ew_f32;
    uint64_t          sig_word;   /* system-visible address of amd_signal_t::value */
    uint64_t          aq_dev;     /* pinned host-mapped activation codes buffer for this slot */
    uint64_t          as_dev;     /* pinned host-mapped activation scales buffer for this slot */
    Job               jobs[kGpuTailMaxNe];
    int32_t           slot[kGpuTailTileSlots];
    float             ew[kGpuTailTileSlots];
};

/* Per-slot output metadata (pinned host-mapped), written by tail worker before releasing sig_word
 * and read by rank-side merge / merge_add behind hardware BARRIER_AND. */
struct alignas(64) OutMeta {
    volatile uint32_t ok;          /* 1 = valid output in plane[slot], 0 = aborted / skip merge */
    volatile uint32_t n_tok;       /* unique tokens in partial-gather plane */
    int32_t           tok[kGpuTailTileRows];
};

/* Rank-GPU VRAM control state (one per GpuTail instance). */
struct alignas(64) Ctl {
    uint32_t post_seq;      /* monotonic non-empty post sequence (1, 2, ... skipping 0) */
    uint32_t active_ok;     /* 1 when current layer posted to tail, 0 when empty or dead */
    uint32_t active_slot;   /* post_seq & (kRingSlots - 1) */
    int32_t  active_rows;   /* routed peer rows for raw merge */
    int32_t  active_gather;
    int32_t  pad;
    int32_t  list[kGpuTailTileSlots];
    int32_t  sorted_tmp[kGpuTailTileSlots];
};

/* Host-polled error & watchdog diagnostics (pinned host-mapped). */
struct alignas(64) HostStats {
    volatile uint32_t dead;
    volatile uint32_t err_layer;
    volatile uint64_t timeouts;
    volatile uint64_t failures;
};

#if defined(__HIPCC__)
#define RAD_GT_HD __host__ __device__
#else
#define RAD_GT_HD
#endif

RAD_GT_HD inline uint32_t next_seq(uint32_t s) {
    const uint32_t n = s + 1u;
    return n == 0u ? 1u : n;
}

RAD_GT_HD inline bool mask_has(const PeerMask& m, int e) {
    if (e < 0 || e >= kGpuTailMaxNe) return false;
    return ((m.bits[e >> 6] >> (e & 63)) & 1ull) != 0ull;
}

inline void mask_set(PeerMask& m, int e) {
    if (e >= 0 && e < kGpuTailMaxNe) m.bits[e >> 6] |= (1ull << (e & 63));
}

#undef RAD_GT_HD

}  /* namespace gt */
}  /* namespace rad */

extern "C" {

int rad_gt_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T, int ne,
                       rad::gt::PeerMask mask, const int8_t* aq, const float* as, const void* ew,
                       int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer,
                       int gather_mode, rad::gt::Mailbox* box0, rad::gt::Mailbox* box1,
                       rad::gt::Ctl* ctl, rad::gt::HostStats* host_st, uint64_t* sig_word,
                       void* stream);

int rad_gt_copy_plane(void* dst, const void* src, uint64_t bytes, void* stream);

int rad_gt_gather_plane(uint16_t* plane, const uint16_t* y_out, const int32_t* tok_off,
                        const uint16_t* tok_ridx, const float* tok_w, int n_tok, int n_embd,
                        void* stream);

int rad_gt_merge_launch(const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0,
                        const rad::gt::OutMeta* meta1, const uint16_t* plane0,
                        const uint16_t* plane1, uint16_t* edn, int n_embd, void* stream);

int rad_gt_merge_add_launch(const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0,
                            const rad::gt::OutMeta* meta1, const uint16_t* plane0,
                            const uint16_t* plane1, uint16_t* dst, int n_embd, void* stream);

}  /* extern "C" */
