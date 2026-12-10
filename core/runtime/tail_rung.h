/* tail_rung.h -- one rung of the expert ladder: the interface, and nothing that runs.
 *
 * ---- THE LADDER -----------------------------------------------------------------------------
 *
 * An expert has a home. The homes are ordered by the rate each one reads its own bytes at, and
 * every one of them but the reservoir computes the experts it holds:
 *
 *   rung 0     the rank card        the VRAM the engine already owns      ~1 TB/s   10.7 us/expert
 *   rung 1..   a tail card          another card's VRAM, mirrored          ~330 GB/s 25.5 us/expert
 *   rung ..    the host pool        pinned DRAM: the reservoir             ~25 GB/s  ~126 us/expert
 *   rung N-1   the CPU              host threads over that same pool       ~59 GB/s  135-167 us
 *
 * (docs/GPU-TAIL.md's measurement table; docs/CPU-TAIL.md for the last row. The CPU rung's number
 * is for a Zen 3 with no AVX-512, which is why it loses to the link on this host.)
 *
 * Today the tree has two special cases of this shape -- core/runtime/cputail.{h,hip,cpp} is rungs
 * 0/2/3 fused into one mailbox, and core/runtime/gputail.{h,cpp} is rung 1 bolted onto it -- and
 * docs/TAIL-ENGINE.md is the design for making it one engine. This header is the shape that
 * engine is generic over. It declares; it implements nothing; it is includable from a .hip unit.
 *
 * ---- THE SPLIT: A RUNG IS DATA ON THE DEVICE AND CODE ON THE HOST ----------------------------
 *
 * A kernel cannot call a hook. So everything a rung needs *during a pass* is a field of the
 * mailbox (`TailRungBox`), a done word (`TailDoneWord`) and a rule the kernel evaluates from those
 * two -- which is why `TailRungBox` has no function pointers, no `std::` type, no constructor that
 * runs and no allocation. Everything a rung needs *between* passes -- may I be handed rows, what
 * happens after the merge retires my word, copy a unit in, give a slot back -- is `TailRungOps`,
 * host function pointers with a `void* self`, called only from the step loop's own thread.
 *
 * This is not a style choice. It is the same division cputail.h already makes between
 * ct_ctl_try_claim_box (device, a rule over two words) and Ctx::ct_post (host, policy), and it is
 * what lets ONE kernel serve N rungs: the loop over rungs is data-driven, and no rung can smuggle
 * host code onto the card.
 *
 * Note what including this header does NOT do: it does not drag gputail.h into cputail.hip. The
 * .hip unit needs `TailRungBox`, `TailCheck` and the map encoding -- all here -- and GtBox/GtCheck
 * become special cases of them. gputail.h is already included by a HIP unit today (it carries a
 * std::thread, which hipcc parses for the host side and never for the device), so the issue was
 * never "host types in a header": it was that the two arms' mailboxes were two types, and the
 * post had to know about the second one by name.
 *
 * ---- WHAT DOES NOT MOVE ---------------------------------------------------------------------
 *
 * The three-state claim; release/acquire publishing; "never publish on error"; the compact expert
 * table; the one pinned plane; the fallback contract; the watchdog. docs/TAIL-ENGINE.md §(a) states
 * them as invariants. This header assumes them and does not restate them as mechanisms.
 */
#pragma once
#include "tail_limits.h"

#include <stdint.h>
#if defined(__HIPCC__)
/* The device arm below calls __threadfence_system and __hip_atomic_*, which are HIP *header*
 * declarations, not builtins. hipcc compiles this file for the device even when it declares no
 * kernel at all -- that pass is the one that failed to find the fence in the first version of this
 * header, and it is why this include is not optional. It must not become "the includer does it
 * already": a host-only TU is a legal includer, and cputail.hip's own include order is not a fact
 * about this header. */
#include <hip/hip_runtime.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
/* The host arm's StoreStore fence. Included independently of the branch above, because the host
 * pass of a .hip unit (and every plain-C++ unit) needs it and must not depend on what a HIP header
 * happened to pull in. Parsed in the device pass too, which is harmless: nothing in a kernel
 * references it. */
#include <immintrin.h>
#endif

namespace rad {

struct CtJob;   /* cputail.h: the host addresses of one expert's four parts, and its kind */

/* ============================================================================================
 * 1. THE KINDS
 * ============================================================================ */

/* What a rung is, which decides its economics (below) and nothing else. `kTailRungCpu` is a rung
 * with no slots and no bytes of its own; `kTailRungHost` is the reservoir, which computes nothing
 * and is read by the rung above it. */
enum TailRungKind : int32_t {
    kTailRungRankCard = 0,   /* the rank's own card; the base case, and the fallback's home */
    kTailRungGpu      = 1,   /* another card's VRAM, mirrored from the pool, computed there */
    kTailRungHost     = 2,   /* the pinned host pool: ground truth for every mirrored copy */
    kTailRungCpu      = 3    /* host threads reading the pool in place */
};

/* WHAT A DEMOTION COSTS, which is the one economic fact that differs between the kinds and the one
 * a move policy must not get wrong. The rank card's promotion paid the link once to fill VRAM and
 * pays it again to give the bytes back; a tail card's promotion paid it once and nothing since (the
 * pool still holds the authoritative copy, so giving the slot back is bookkeeping); the CPU never
 * had a copy to give back (it reads the pool where the pool already is).
 *
 * The tail GPU's row is the same economy planner.h already names for the mover's copyless
 * residents (`MoveUnit::copy`: "the pinned pool funded this unit's host copy, so its demotion is a
 * drop"): one pool that funds N residents, each of which is free to drop. */
enum TailRungDemote : int32_t {
    kTailDemoteCopies = 0,   /* the bytes leave with the unit (the rank card: VRAM -> pool, D2H) */
    kTailDemoteDrop   = 1,   /* the bytes stay where the next rung reads them (a tail card's slot) */
    kTailDemoteNone   = 2    /* the unit never had a copy of its own (the CPU rung) */
};

/* What a rung cannot answer with. `kTailFallbackCardRecompute` is the only one implemented: the
 * mailbox carries the expert's HOST addresses, so the rank card can recompute any job with the
 * CPU arm's own arithmetic (cputail.hip's ct_fallback_job). A rung that cannot declare a fallback
 * may not be armed at all -- that is the rule that makes a late rung a slow layer rather than a
 * wrong one, and it is why the merge's LDS tile bounds every rung (tail_limits.h). */
enum TailRungFallback : int32_t {
    kTailFallbackCardRecompute = 0,   /* the only implemented contract */
    kTailFallbackPeer          = 1,   /* declared for a future rung with a peer: not implemented */
    kTailFallbackNone          = 2    /* do not arm this rung */
};

/* A rung's economics, in one place, so the policy, the log and the tests read the same table
 * instead of four `if (kind == ...)`. Every field is a statement about the KIND, not about this
 * instance: a TailRung carries its own capacity and budgets beside this. */
struct TailRungTraits {
    bool            computes;        /* runs the expert's arithmetic (the pool does not) */
    /* Owns bytes in a slot of its own, so a move has something to fill and a demotion something to
     * give back. The one kind that does not is the CPU, which reads the pool where the pool already
     * is -- and that is why its budget is a CLAIM budget, not a move budget (§b.2 of the design). */
    bool            owns_bytes;
    bool            pool_backed;     /* another rung keeps the authoritative copy meanwhile */
    TailRungDemote  demote;          /* what giving a slot back costs */
    bool            publishes_done;  /* has a producer and a done word the merge fans in */
    bool            needs_gather;    /* its producer must gather the activation rows itself */
    bool            is_fallback_home;/* the rank card: where a late rung's rows are recomputed */
};

constexpr TailRungTraits tail_rung_traits(TailRungKind k) {
    switch (k) {
    case kTailRungRankCard:
        /* The engine's own GEMMs. It is not a producer: no mailbox, no done word, no gather. A
         * demotion copies, because its VRAM is the only copy of those bytes the ladder has
         * (unless a copyless pool slot already backs it -- then the mover drops it, and that is
         * the mover's decision, not the rung's). */
        return TailRungTraits{/*computes*/ true, /*owns_bytes*/ true, /*pool_backed*/ false,
                              kTailDemoteCopies, /*publishes_done*/ false, /*needs_gather*/ false,
                              /*is_fallback_home*/ true};
    case kTailRungGpu:
        /* A mirrored card: slots of its own, the pool still authoritative, a worker that gathers
         * its own activation rows (the GPU arm's GEMM has no activation gather: gputail.cpp's
         * decision 2) and publishes one word a mailbox. */
        return TailRungTraits{/*computes*/ true, /*owns_bytes*/ true, /*pool_backed*/ true,
                              kTailDemoteDrop, /*publishes_done*/ true, /*needs_gather*/ true,
                              /*is_fallback_home*/ false};
    case kTailRungHost:
        /* The reservoir: it stores, it never computes for itself, and the rung above it reads it
         * (the rank card's zero-copy GEMMs, a tail card's mirror source, the CPU's VNNI worker). It
         * owns bytes -- the mover's pool slots, which promotions fill -- and giving one back is a
         * drop, because the container holds the same bytes. No map of its own: "is it here" is the
         * pool test ct_post_k already makes. */
        return TailRungTraits{/*computes*/ false, /*owns_bytes*/ true, /*pool_backed*/ true,
                              kTailDemoteDrop, /*publishes_done*/ false, /*needs_gather*/ false,
                              /*is_fallback_home*/ false};
    case kTailRungCpu:
        /* Host threads over the pool: no slots, no bytes, no demotion, its own done word. */
        return TailRungTraits{/*computes*/ true, /*owns_bytes*/ false, /*pool_backed*/ true,
                              kTailDemoteNone, /*publishes_done*/ true, /*needs_gather*/ false,
                              /*is_fallback_home*/ false};
    }
    return TailRungTraits{false, false, false, kTailDemoteNone, false, false, false};
}

/* ============================================================================================
 * 2. THE DONE WORD -- one per producer, one 64-byte line each
 * ============================================================================ */

/* A rung with a producer publishes exactly one word a mailbox: the sequence number it served. It
 * is written on exactly two outcomes -- the pass completed, or the mailbox carried no rows -- and
 * never on an error (gputail.h, "what a failure does"), so a failure looks to the merge like a
 * producer that stopped answering and the watchdog does the rest.
 *
 * One line a rung, so two producers' publishes never share a line and the acquire in the merge's
 * block 0 is a single line read. The shipped code allocates `done` and `gdone` this way by hand
 * (cputail_state.h, GtState::gdone); the struct makes the requirement explicit rather than a
 * comment on an allocator call. */
struct TailDoneWord {
    alignas(64) uint32_t seq;
    uint32_t pad[15];
};

#if defined(__HIPCC__)
#define RAD_TAIL_HD __host__ __device__
#else
#define RAD_TAIL_HD
#endif

/* THE PUBLISH AND THE ACQUIRE. Two bodies, one pair of names, and each side is the primitive the
 * shipped code already uses for that side -- neither is a placeholder:
 *
 *   DEVICE (ct_post_k, ct_merge_k, and any rung's kernel): `__threadfence_system()` then
 *     `__hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)`; the acquire is
 *     `__hip_atomic_load(..., __ATOMIC_ACQUIRE, SYSTEM)`. System scope because the word is read by
 *     a block on the rank card while the producer is a host thread or another card's stream.
 *
 *   HOST (a rung's worker, today `gt_worker`'s `_mm_sfence()` + release store): a StoreStore fence
 *     then `__atomic_store_n(..., __ATOMIC_RELEASE)`, and `__atomic_load_n(..., __ATOMIC_ACQUIRE)`.
 *     These are real acquire/release operations on a pinned-memory word: a compiler may not move
 *     the plane's stores past the release, nor the plane's loads before the acquire. Do NOT
 *     "simplify" this to a bare assignment or to nothing -- an unlocked read of a word another
 *     agent writes is exactly the bug this pair exists to keep out of the tree.
 *
 * The split is `defined(__HIP_DEVICE_COMPILE__)`, as in cputail.h. hipcc compiles the file twice
 * and the macro is defined only in the device pass: a host function in a hipcc TU measures arm 0
 * while the kernel measures arm 1 (checked, not assumed -- a `#if defined(__HIP_DEVICE_COMPILE__)`
 * probe compiled by hipcc and run prints 0). Both arms therefore have to be self-sufficient in a
 * .hip unit and in a host-only one, which is what the two includes above are for.
 *
 * The pair exists so the release is spelled ONCE -- today it is written three times (ct_post_k,
 * ct_merge_k, gt_worker) and a fourth would be a fourth chance to publish on an error. */
RAD_TAIL_HD inline uint32_t tail_done_load(const TailDoneWord* w) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(&w->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return __atomic_load_n(&w->seq, __ATOMIC_ACQUIRE);
#endif
}
RAD_TAIL_HD inline void tail_done_store(TailDoneWord* w, uint32_t seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    /* System scope, because the word is read by a block on the rank card while the producer is a
     * host thread or another card's stream: the same release gt_worker makes. */
    __threadfence_system();
    __hip_atomic_store(&w->seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
#if defined(__x86_64__) || defined(__i386__)
    _mm_sfence();   /* the plane's rows are visible before the word is (gt_worker's detach) */
#endif
    __atomic_store_n(&w->seq, seq, __ATOMIC_RELEASE);
#endif
}

#undef RAD_TAIL_HD

/* ============================================================================================
 * 3. THE MAILBOX SECTION A RUNG CONSUMES
 * ============================================================================ */

/* What a producer reads. Pinned host memory, written by ct_post_k on the rank card and read by the
 * rung's worker without a synchronisation: `seq` released last, acquired first, exactly as CtBox
 * and GtBox are used today.
 *
 * Everything here that is *not* per-rung stays in the mailbox's head (CtBox: layer, rows, top_k,
 * n_embd, a_group, wq0, wq1, wmax, check, the activation rows). A section carries only what is
 * the rung's own: its packed row count, its three maps and its diagnosis.
 *
 *   off[n_reg + 1]   the expert offsets of THIS rung's packed rows. An expert it was not given
 *                    gets a zero-length run, so `off[e]` counts the rows of the experts below `e`
 *                    that this rung holds and `off[n_reg]` is its row count. That is the form
 *                    moe_gemm_q reads (a partition of [0, T), r2d_moe.h's moe_tile_of), and a
 *                    zero-length run costs no tiles at all.
 *   slot[i]          packed row i's (token * top_k + j) slot: which activation row it reads.
 *   row[i]           packed row i's row in the merge's plane: where its result belongs.
 *   n_rows           off[n_reg], stated. A rung whose worker finds the two disagree fails the
 *                    pass instead of guessing.
 *   armed            the HOST's statement of policy for this model (0 = do not hand it rows).
 *                    Distinct from the runtime's sticky refusal, which is CtCtl's: armed is
 *                    "should this rung serve", dead is "it stopped answering".
 *   slot_dev         the rank card's copy of this rung's expert -> slot map, int32 an
 *                    (layer, expert), kTailMapCard for "not here" (tail_limits.h). Zero for a
 *                    rung that holds no slots.
 *   check            this rung's own by-value accumulator (TailCheck), written by the merge and
 *                    read by the rung's close. Zero when the rung does not participate.
 *   seen_*           the diagnosis ct_post_k accumulates from inside the pass that decides: how
 *                    many layer-passes it looked at, how many host-tier experts resolved, how many
 *                    of those this rung holds, how many rows it got, and how often it got none (a
 *                    quiet pass publishes nothing, so `seen_quiet` is the number that says how
 *                    dense a mailbox is).
 *
 * ~4.2 KiB a section at today's bounds (off 513*4, slot 256*4, row 256*4). A pass writes only the
 * sections of the rungs it hands rows to, plus the head; that is the cost kTailMaxRungs is sized
 * against. */
struct TailRungBox {
    int32_t  n_rows;                  /* this rung's row count: off[n_reg], stated */
    int32_t  armed;                   /* the host's policy for this model */
    int32_t  off[kCtMaxNe + 1];
    int32_t  slot[kCtMaxSlots];
    int32_t  row[kCtMaxSlots];
    uint64_t slot_dev;                /* the rank card's copy of the map, or 0 */
    uint64_t check;                   /* TailCheck in pinned host memory, or 0 */
    uint32_t seen_pass, seen_host, seen_tail, seen_rows, seen_quiet;
    uint32_t pad0[3];
    alignas(64) uint32_t seq;          /* the producer's publish; the worker's acquire */
    uint32_t pad1[15];
};

/* The merge's by-value check, one a producer: `gpu-tail-check` (and the CPU arm's own) compare the
 * rows a rung served against the rank card's own result for the same rows. One accumulator a rung,
 * never two producers in one denominator: a rung that is wrong in every row must move ITS number.
 * Pinned host memory; the merge's single check block writes it with system-scope stores and the
 * rung's close judges it, the same division the CPU arm makes between the kernel that measures and
 * the host that applies the threshold. */
struct TailCheck {
    unsigned long long rows;         /* this rung's rows compared */
    double   sum_d2, sum_r2;         /* against the rank card's own result for the same rows */
    float    max_abs;
    uint32_t seq;                    /* the mailbox the merge last accumulated for */
    uint32_t pad;
};

/* ============================================================================================
 * 4. THE LIMITS, THE BUDGET, THE CONTRIBUTION -- a rung's own numbers
 * ============================================================================ */

/* What a rung can be handed. The first three are the protocol's (tail_limits.h); the rest are the
 * rung's, and a layer outside them is a layer this rung refuses BY NAME rather than a pass that
 * fails at its first launch. */
struct TailRungLimits {
    int32_t max_rows;         /* tokens a mailbox may carry: kCtMaxRows */
    int32_t max_units;        /* experts a layer may hand it: kCtMaxNe */
    int32_t max_jobs;         /* its share of the mailbox's jobs (kCtMaxJobs across all rungs) */
    /* The row rule its kernel needs. 1 for a host- or CPU-side rung; `top_k` for a rung that
     * presents its rows to moe_gemm_q, whose moe_tile_of forces the LAST expert's run to end at T,
     * so the padded row count must be a multiple of the router's fan-out (gputail.h's
     * gt_pad_rows). A runtime value, not a constant: it is the model's top_k. */
    int32_t rows_multiple;
    /* The merge's fallback tile (tail_limits.h): a rung may only be handed a layer whose geometry
     * the rank card can recompute, since that is the fallback's own arithmetic. */
    int32_t max_embd;         /* kCtFbEmbd */
    int32_t max_ff;           /* kCtFbFf */
};

/* How fast a rung may be filled. `units_step` is the heat engine's move budget applied to this
 * rung (HeatParams::moves_per_step, per class, is the one-destination form of it); `units_mailbox`
 * is the most a single pass may hand it (the CPU arm's `cap`, RADIANCE_CPU_TAIL_MAX); `bytes_step`
 * bounds the link traffic a fill may spend, which is the number a tail card's promotion has to
 * respect when the same link is streaming misses. */
struct TailRungBudget {
    int32_t units_step;
    int32_t units_mailbox;
    int64_t bytes_step;
};

/* WHICH PINNED-PLANE ROWS A RUNG PRODUCES, and in what shape. The plane's layout is the post's
 * own prefix scan in ladder order, so a rung's first row is the sum of the rows of every rung
 * above it -- not a fact about the rung. What IS a fact about the rung:
 *
 *   contiguous   its rows are one block, which is what lets a GPU rung's down GEMM store straight
 *                into the plane (gputail.cpp checks exactly this at every mailbox: the block must
 *                be `row_off + i` with no hole) and the merge memcpy by row id.
 *   needs_block  it requires that block to exist at all (a rung that can only scatter would need
 *                the merge's per-row path and is not implemented).
 *
 * Every rung writes bf16 rows at the plane's one pitch; there is one plane and one merge, and a
 * rung that wanted a second one would be a different engine. */
struct TailRungContribution {
    bool contiguous;
    bool needs_block;
};

/* A move between two rungs: the heat engine's `Swap` with the destination named.
 *
 * `Swap` is the one-destination form -- promote out of the pool into VRAM, demote the victim back
 * into the slot -- and it is what the mover has always executed. On a ladder the same decision has
 * to say WHICH home the unit goes to, and a victim is displaced along the same axis:
 *
 *     from == to                nothing to do (refused, not executed)
 *     to   <  from              a promotion, `to` being the hottest rung with a free slot
 *     to   >  from              a demotion, `to` being the coldest rung that will take it
 *     victim >= 0               `to`'s slot was taken: `victim` leaves it for `victim_to`
 *
 * A cascade (three full rungs) is a SEQUENCE of these, issued coldest first, so no two of them
 * ever hold the same slot. The budget is spent by the sequence, not by each link of it, or a
 * three-rung shuffle costs three times what the same decision costs today. */
struct TailShift {
    int32_t unit;        /* the unit going up (a plan MoveUnit index) */
    int32_t slot;        /* the slot it takes in `to`'s numbering, -1 = the rung chooses */
    int32_t from;        /* rung ids; index into the engine's rung array */
    int32_t to;
    int32_t victim;      /* the unit displaced out of `slot`, -1 when the slot was free */
    int32_t victim_to;   /* where the victim lands: `from`, or whatever its own ranking picks */
};

/* ============================================================================================
 * 5. THE HOST HALF -- the hooks a policy calls, and the descriptor that carries them
 * ============================================================================ */

/* Called only from the step loop's thread (or from the rung's own worker, never from a kernel).
 * `stream` is a RadStream as a void*: this header stays <stdint.h> only, and a stream is a
 * pointer anyway. Every `int` hook returns RAD_OK or the reason it could not -- logged once, then
 * treated as "this rung declines", never as a failed layer -- and a null hook is a rung that cannot
 * be asked, which is how a kind's absence is spelled (`stage_in`/`stage_out` for a rung with no
 * bytes, `may_claim`/`released` for a rung with no producer). */
struct TailRungOps {
    void* self;

    /* CLAIM, host side, before the post's kernel. The device's half of the claim is the rule in
     * ct_ctl_try_claim_box (every armed producer's word has caught up with ctl->ctr); this is the
     * policy half -- "is this rung worth waking for this layer at all". The shipped code makes
     * exactly this decision inline: gt_open's pre-flight, and gputail.cpp's `host_skip` (a pass
     * neither arm can serve must not launch the kernels). 0 = decline. */
    int (*may_claim)(void* self, int32_t layer, uint32_t seq);

    /* RELEASE, after the merge retired this rung's word for `seq`. `late` is 1 when the watchdog
     * fired instead of the word arriving: the rung's bookkeeping differs (a late producer is what
     * eventually switches the rung off), and the heat engine's `set_busy(unit, false)` for the
     * units this rung was given is what a released() normally does. */
    void (*released)(void* self, uint32_t seq, int late);

    /* MOVE IN: copy `unit`'s bytes from the host pool into `slot`. One call a promotion, on the
     * rung's own stream. A rung with no slots leaves this null. */
    int (*stage_in)(void* self, int32_t layer, int32_t expert, int32_t slot, void* stream);

    /* MOVE OUT: give `slot` back. Null for every rung whose demotion is a drop or nothing
     * (TailRungTraits::demote) -- which is the point of the field: the tail card's slot is given
     * back by forgetting it. */
    int (*stage_out)(void* self, int32_t layer, int32_t expert, int32_t slot, void* stream);
};

/* One rung, as the engine holds it. Host-only (it carries function pointers and a std::-free but
 * host-shaped set of numbers); a .hip unit includes this header for the kinds and the mailbox
 * section and never touches a TailRung.
 *
 * The ladder's order IS the array's order, and `id` is its index: 0 is the rank card, then each
 * tail card, then the host pool, then the CPU. Every loop that has to choose a home walks this
 * array upwards, so "hottest rung with room" is a scan and not a sort. Rung 0 has no producer and
 * no section of the mailbox -- it is in the array so that the ladder has one spelling, and so that
 * a `TailShift` whose destination is the card needs no special case. */
struct TailRung {
    /* ---- identity ---------------------------------------------------------------------- */
    int32_t         id;            /* ladder index; array order; 0 = the rank card */
    TailRungKind    kind;
    int32_t         rank;          /* the rank this rung belongs to */
    int32_t         device;        /* HIP index; -1 for the CPU and the host rung */
    char            arch[24];      /* "gfx1031", "host", "cpu": the kernel filter and the log */
    char            name[32];      /* the card's own name, or the kind's */

    /* ---- capacity, in bytes and in the units it holds ---------------------------------- */
    int64_t         bytes;         /* expert residency it owns, bytes (a slab's ceiling) */
    int64_t         slots;         /* units it can hold: bytes / stride, capped by the model */
    int64_t         stride;        /* bytes one unit takes here (>= the widest class's slice) */
    int64_t         bytes_in;      /* bytes a promotion copies (0 for a rung with no slots) */

    /* ---- the mailbox: the section it consumes and the word it publishes ----------------- */
    TailRungBox*    box;           /* pinned host memory, its own section of the mailbox */
    TailDoneWord*   done;          /* its own 64-byte line; null if it has no producer */
    TailCheck*      check;         /* its own accumulator, or null */

    /* ---- the merge contribution -------------------------------------------------------- */
    TailRungContribution contribution;

    /* ---- the fallback it declares ------------------------------------------------------ */
    TailRungFallback fallback;     /* kTailFallbackNone: do not arm this rung */

    /* ---- its own numbers --------------------------------------------------------------- */
    TailRungLimits  limits;
    TailRungBudget  budget;

    /* ---- its own ledger, as the engine keeps it ---------------------------------------- */
    int64_t         used = 0;      /* slots it currently holds (the slab's allocator's count) */

    /* ---- the host hooks ---------------------------------------------------------------- */
    TailRungOps     ops;

    /* Armed: the host's policy says this rung serves this model, and it declared a fallback it
     * can honour. The one predicate a move policy must check before it picks this rung. */
    bool armed() const { return box && box->armed != 0 && fallback != kTailFallbackNone; }
    /* Has a producer whose word the merge must fan in. */
    bool produces() const { return done != nullptr; }
    /* Slots left, by the engine's own ledger (not the card's): what a destination choice asks. */
    int64_t free_slots() const { return slots - used; }
};

/* ============================================================================================
 * 6. THE SHARED RULES, as `constexpr` so both sides agree
 * ============================================================================ */

/* Rows the one pinned plane holds at a width. `kCtMaxSlots * kCtMaxEmbd / n_embd`: the plane is a
 * fixed allocation of slots x the widest hidden, and a model whose hidden is narrower gets more
 * rows out of the same bytes. gt_dispatch computes exactly this today to bound the rows a tail
 * block may store into; with N rungs every rung's worker needs it, and a disagreement between
 * them would be a silent overrun. */
constexpr int64_t tail_plane_rows(int64_t n_embd) {
    return n_embd > 0 ? (int64_t)kCtMaxSlots * (int64_t)kCtMaxEmbd / n_embd : 0;
}

/* Rows a rung's own row count must be padded up to: `rows_multiple` (top_k for a moe_gemm_q rung,
 * 1 otherwise). The rule lives in the rung's limits, not in a global, because it is the kernel's
 * and only one kind of rung has that kernel. */
constexpr int32_t tail_pad_rows(int32_t n, int32_t rows_multiple) {
    if (n <= 0) return 0;
    if (rows_multiple <= 1) return n;
    const int32_t r = n % rows_multiple;
    return r ? n + (rows_multiple - r) : n;
}

/* Can this rung be handed this layer at all? The fallback tile's geometry, the pass's shape and the
 * expert width -- answered before anything is allocated, which is the rule the tree already
 * follows ("a model the card cannot serve is refused before any allocation, by name"). */
constexpr bool tail_rung_serves(const TailRungLimits& L, int32_t rows, int32_t n_reg,
                                int32_t n_embd, int32_t wmax) {
    return rows > 0 && rows <= L.max_rows && n_reg > 0 && n_reg <= L.max_units &&
           n_embd > 0 && n_embd <= L.max_embd && wmax > 0 && wmax <= L.max_ff;
}

/* Which slot a rung's map value names, or -1. One helper for the post's policy half and for the
 * engine's own bookkeeping, so the encoding in tail_limits.h is decoded in one place. */
constexpr int32_t tail_rung_of_map(int32_t v, int rung) {
    return tail_map_holds(v) && tail_map_rung(v) == rung ? tail_map_slot(v) : -1;
}

}  /* namespace rad */
