/* cputail.h -- the CPU tail: routed experts that sit in the pinned host pool computed on the CPU at
 * decode, beside the card computing the VRAM-resident ones. Off unless RADIANCE_CPU_TAIL=1. It
 * serves MoeQ's int8 rotated experts (i8a8h for both projections, two parity classes), e.g. an
 * all-int8 Qwen3.8-Flash-Next or Qwen3.6-35B-A3B under expert_tiered; every other layer form stays on
 * the card. The workers start when the first layer of that form binds, so a process serving another
 * form never runs them. docs/CPU-TAIL.md has the measurements.
 *
 * Per routed layer and rank, for a pass of at most kCtMaxRows tokens (int8 rotated experts, i8a8h,
 * two parity classes, no protected experts):
 *
 *   Ctx::ct_post first brings the layer's weight tables up to the mover's residency (a host step
 *     of a recorded pass, kTapeCtTable), since a table is otherwise refreshed only at its GEMM's
 *     issue, after the post;
 *   ct_post (one block, after the scatter): finds every routed expert whose four table entries all
 *     point into the host pool, rewrites `sorted` and `eoff` in place so those experts' runs are
 *     empty and their rows sit past the live count (eoff[n]), and writes a mailbox in pinned host
 *     memory: the experts' weight pointers, their rows' slots, and the pass's activation rows. The
 *     mailbox number comes from a device counter, so the dispatch's arguments are the same at every
 *     play and the kernel is recorded into the pass's tape like any other.
 *   the card runs the grouped GEMMs over the VRAM experts only (their runs are what is left);
 *   a worker pool per rank (cputail.cpp) sees the number, computes gate_up -> silu*up -> FWHT128 ->
 *     int8 -> down for the tail rows with AVX-512 VNNI, writes bf16 rows to a pinned plane and the
 *     number to the done word;
 *   ct_merge (after the down GEMM): waits for the done word, copies the plane's rows into `edn`.
 * The gather that follows reads `sorted` and `edn`, both permuted consistently.
 *
 * RADIANCE_CPU_TAIL_CHECK=1: the card also computes the tail experts (nothing is permuted) and
 * ct_merge compares the CPU rows with the card's instead of copying them (by-value check).
 *
 * A late CPU never yields wrong rows, never corrupts a subsequent layer's mailbox, and never fails
 * a request: the merge waits for the CPU up to a watchdog (RADIANCE_CPU_TAIL_WATCHDOG_MS, default
 * 2000; the CPU normally needs ~0.35 ms), and past it the card recomputes the layer's CPU jobs itself
 * from the mailbox (one block a job, the same arithmetic as the CPU), so the step's output is
 * correct; the late CPU rows are never read. While that timed-out mailbox is still in flight on the
 * CPU workers (`ctl->in_flight == 1`), subsequent `ct_post` launches leave all experts on the card
 * without touching `CtBox` until `*done == ctl->ctr` is observed with acquire ordering. The wait is
 * bounded so a stuck worker cannot hold a kernel past the driver's lockup timeout. After
 * RADIANCE_CPU_TAIL_MAX_TIMEOUTS events (default 3) the merge sets the sticky `dead` word and
 * ct_post hands nothing more to the CPU for this engine (pure GPU path, in stream order, recorded
 * passes included; sibling TP ranks of the same engine follow via `ct_poll`, without poisoning
 * unrelated engines in the same process). The host logs a WARN per event and an ERR at the
 * switch-off (Ctx::ct_poll, from the step loop). RADIANCE_CPU_TAIL_TEST_STALL=<layer> makes rank 0's
 * workers sleep 2.5 s once on that layer (after RADIANCE_CPU_TAIL_TEST_STALL_AFTER layers, default
 * 20000) to prove the path.
 */
#pragma once
#include <cstdint>

/* The protocol's bounds (kCtMax*, kCtFb*): one home, shared with the GPU arm's header
 * (core/runtime/tail_limits.h). They used to be duplicated here, which is how the two arms came to
 * disagree about the tile the post accepts. */
#include "tail_limits.h"

namespace rad {

/* The GPU arm's mailbox and its check accumulator (gputail.h): the CPU tail owns the mailbox and the
 * second card is a second producer on it. Declared, not included: gputail.h includes THIS file for
 * the kCtMax* bounds below, so including it back would leave these two names undeclared at the
 * point the launchers below need them. The .hip unit, which dereferences them, includes gputail.h
 * after this one. */

struct GtBox;
struct GtCheck;
struct GtOutMeta;

/* What ct_open takes from the engine, beyond the pools. The mailbox, the pinned plane and the merge
 * are opened for the GPU tail too, so "the mailbox exists" is not the same decision as "the CPU arm
 * computes": `cpu_arm` false opens the machinery and claims no expert (cap 0), which is what a model
 * with `gpu-tail:` set asks for. The two arms are EXCLUSIVE there because they share one per-layer
 * mailbox cost; paying it twice measured worse than either arm alone (docs/GPU-TAIL.md, "the memory trade").
 * `check` is the mailbox's CHECK mode (either tail's option): nothing is permuted, and whichever arm
 * serves a row is compared against the card's. */
struct CtOpen {
    bool cpu_arm = true;
    bool check   = false;
    /* Whether a tail card is armed on this rank (`gpu-tail:`'s entry for it, resolved by bringup).
     * It decides the TILE the mailbox's pinned plane, its fallback buffer and its host scratch are
     * opened for, and nothing else: a rank that serves the CPU arm alone is never handed a pass
     * wider than the arm's 16 rows (abi/rad_tail_tile.h), so opening the tail's 256-row buffers
     * there would be ten times the memory for a pass the arm refuses. */
    bool gpu_arm = false;
};

/* `kind`'s values. 0 is the CPU arm's job (the field's initialiser, ct_post_k); 2 is a tail expert
 * whose bytes the pool no longer holds: the tail is the only copy, so nothing but the tail can
 * serve it, and a late one cannot be recomputed (ct_merge_k). */
constexpr int32_t kCtJobTail = 1;
constexpr int32_t kCtJobTailOnly = 2;

struct CtJob {
    uint64_t gu, gus, dn, dns;      /* host addresses: codes [N, K] int8, scales [N, K/128] bf16 */
    int32_t  cls, row0, n, pad;     /* parity class; first `edn` row; rows */
    int32_t  kind;                  /* 0 = the CPU arm computes it, 1 = the tail card does and its
                                     * four host addresses are live (the merge's on-card fallback
                                     * recomputes it from them, so a late arm still yields the right
                                     * rows), 2 = the tail card does and there are NO host addresses
                                     * (kCtJobTailOnly): the pool was netted away for this expert, so
                                     * a late tail has nothing to recompute from -- see ct_merge_k. */
    int32_t  pad2[1];
};
/* The mailbox, pinned host memory; ct_post writes everything, then `seq`. */
struct CtBox {
    CtJob    jobs[kCtMaxJobs];
    int32_t  slot[kCtMaxSlots];     /* by edn row: the flat (token * top_k + j) slot */
    int32_t  n_jobs, rows, top_k, layer;
    int32_t  n_embd, a_group, check, pad;
    int32_t  wq0, wq1, wmax, pad3;
    alignas(64) int8_t aq[kCtMaxRows * kCtMaxEmbd];
    alignas(64) float  as[kCtMaxRows * kCtMaxEmbd / 128];
    alignas(64) uint32_t seq;
    uint32_t pad2[15];
};
/* The merge's counts (check mode compares instead of copying). */
struct CtStats {
    unsigned long long timeouts;
    unsigned long long checked_rows;
    double   sum_d2, sum_r2, max_abs;
    uint32_t dead;                  /* sticky: too many timeouts, the tail is off */
    int32_t  err_layer;             /* the layer the last timeout was at */
    uint32_t fallback_jobs;         /* the jobs the card recomputed at the last timeout */
    uint32_t unbacked;              /* sticky: a timed-out tail job that had no host copy, so the
                                     * rows could not be recomputed. The step is unrecoverable and
                                     * the engine stops (Ctx::ct_poll). */
    uint32_t declined;              /* sticky: a post was refused while the tail held the layer's
                                     * experts, so the card's pass had no address for them either.
                                     * Unrecoverable for the same reason, and counted apart because
                                     * the cause is different: not a late tail, a mailbox that could
                                     * not be claimed. */
    unsigned long long wait_ticks;  /* how long the last timed-out merge waited (wall clock) */
    /* HOW LONG THE MERGE WAITED ON THE CPU ARM, summed over every mailbox (wall clock ticks): the
     * time by which the arm extended a layer. Without it a slow layer cannot be attributed: the
     * arm's own pass time says nothing about how much of it the rank card was blocked for. The
     * GPU tail's wait is not here -- it is counted in CtCtl (see the note there on why a wait
     * measured inside the merge kernel is not a measurement). */
    unsigned long long cwait_ticks;
};
/* Device control words: the mailbox counter, the rows the merge copies, and the merge's counts. */
struct CtCtl {
    uint32_t ctr;
    int32_t  n_list;
    int32_t  list[kCtMaxSlots];
    int32_t  n_glist;                       /* the GPU arm's rows in `edn`, as `n_list` is the CPU's */
    int32_t  glist[kCtMaxSlots];
    int32_t  sorted_tmp[kCtMaxSlots];       /* ct_post_k spill buffer when T exceeds LDS tile */
    CtStats  st;
    uint32_t dead;                  /* sticky, read by ct_post */
    int32_t  layer;                 /* the layer ct_post last ran for */
    uint32_t verdict_seq, verdict_ok;   /* the merge's block 0 tells the others */
    uint32_t in_flight;             /* 1 while mailbox `ctr` may still be in use by EITHER arm's
                                     * producer (the CPU workers or the tail card's worker) */
    uint32_t pad_ctl;
    /* THE TAIL'S TWO STAMPS, TAKEN IN DIFFERENT KERNELS. The compiler treats the card's clock read
     * as a pure value, so two reads inside one kernel fold into one and their difference is zero:
     * that is how the merge's wait on the tail card came to be reported as 0.0-1.2 us for a wait of
     * ~210 us, 5,744 layer-passes running, and why the tail read as free. So every figure here is a
     * difference ACROSS kernels, and the poll is counted rather than clocked:
     *
     *   gpub / gpass_ticks / gpass_last / gpass_n   the post kernel's publish, the gap from the
     *       pass before it (the LAYER-PASS, i.e. the window a mailbox has to fit inside), and how
     *       many passes it was measured over;
     *   gwindow_ticks                               the publish-to-merge gap, summed: how much of
     *       that window had gone by when the rank card came to collect;
     *   gmerge_spins / gmerge_n                     the merge's polls of the tail's done word,
     *       summed and over how many tailed mailboxes -- one is ~0.17 us (5,000 extra polls cost
     *       33.6 ms a step, measured), so a wait is read as iterations, not as a clock.
     *
     * They live in device memory and are read back ONCE at close: the counters they replace were
     * system-scope atomics into pinned host memory, a coherent round trip a pass for numbers only the
     * close reads. */
    unsigned long long gpub, gpass_ticks, gpass_last, gwindow_ticks, gmerge_spins;
    unsigned int gpass_n, gmerge_n;
};
struct CtPools {
    uint64_t lo[kCtMaxPools], hi[kCtMaxPools];
    int32_t  n;
};

#if defined(__HIPCC__)
#define RAD_CT_HD __host__ __device__
#else
#define RAD_CT_HD
#endif

RAD_CT_HD inline uint32_t ct_ctl_next_seq(uint32_t ctr) {
    const uint32_t s = ctr + 1u;
    return s == 0u ? 1u : s;
}

/* Returns true if `ct_post` may claim `CtBox` for the next layer. Fast path (`in_flight == 0`)
 * touches only `ctl` with zero host-memory reads. `in_flight` is a producer bitmask set at publish
 * (bit 0 = CPU arm, bit 1 = GPU arm), independent of `n_list`/`n_glist` (which a skipped pass
 * zeroes so ct_merge_k is a no-op). After a merge timeout, it waits for every in-flight producer
 * to publish `ctr` with acquire ordering before allowing the box to be overwritten. */
RAD_CT_HD inline bool ct_ctl_try_claim_box(CtCtl* ctl, const uint32_t* done,
                                          const uint32_t* gdone = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__hip_atomic_load(&ctl->dead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0)
        return false;
    const uint32_t fl = __hip_atomic_load(&ctl->in_flight, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (fl != 0u) {
        const uint32_t cur = ctl->ctr;
        if ((fl & 1u) &&
            __hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != cur)
            return false;
        if ((fl & 2u) && gdone &&
            __hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != cur)
            return false;
        __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    return true;
#else
    if (__atomic_load_n(&ctl->dead, __ATOMIC_RELAXED) != 0)
        return false;
    const uint32_t fl = __atomic_load_n(&ctl->in_flight, __ATOMIC_RELAXED);
    if (fl != 0u) {
        const uint32_t cur = ctl->ctr;
        if ((fl & 1u) && __atomic_load_n(done, __ATOMIC_ACQUIRE) != cur)
            return false;
        if ((fl & 2u) && gdone && __atomic_load_n(gdone, __ATOMIC_ACQUIRE) != cur)
            return false;
        __atomic_store_n(&ctl->in_flight, 0u, __ATOMIC_RELAXED);
    }
    return true;
#endif
}

#undef RAD_CT_HD

}  /* namespace rad */

extern "C" int rad_ct_wall_clock_khz(int device);
extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int T,
                                  int ne, void* const* map, rad::CtPools pools, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int check, rad::CtBox* box, const uint32_t* done,
                                  rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax,
                                  rad::GtBox* gbox, const uint32_t* gdone,
                                  rad::CtStats* host_st, const void* ew, int ew_f32,
                                  int gather_mode, void* stream);
/* The tail card's own publish of a pass's done word (cputail.hip, ct_tail_pub_k): the last packet
 * of the pass's stream, so the merge on the rank card sees it when the card finishes and not when
 * the host's stream sync returns -- see the kernel's note for the measurement. */
extern "C" int rad_ct_tail_pub(uint32_t* done, uint32_t seq, void* stream);
extern "C" int rad_gt_copy_pub(void* dst, const void* src, uint64_t bytes, uint32_t* done,
                               uint32_t seq, void* stream);
extern "C" int rad_gt_gather_pub(uint16_t* plane, const uint16_t* y_out, const int32_t* tok_off,
                                 const uint16_t* tok_ridx, const float* tok_w, int n_tok,
                                 int n_embd, uint32_t* done_cnt, uint32_t* gdone,
                                 uint32_t* gdone_peer, uint32_t seq, void* stream);
extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint32_t* gdone,
                                   const uint16_t* plane, uint16_t* edn, int n_embd, int check,
                                   rad::CtStats* host_st, const rad::CtBox* box, float* fb,
                                   rad::GtCheck* gchk, unsigned long long limit, int max_timeouts,
                                   void* stream);
extern "C" int rad_ct_merge_add_launch(rad::CtCtl* ctl, const uint32_t* gdone,
                                       const rad::GtOutMeta* gmeta, const void* plane,
                                       uint16_t* dst, int n_embd, rad::CtStats* host_st,
                                       unsigned long long limit, int max_timeouts, void* stream);
