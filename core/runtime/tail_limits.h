/* tail_limits.h -- the expert tail's protocol bounds. One header, no code, includable from a HIP
 * unit and from a host unit alike: it is <stdint.h> and `constexpr` integers, and nothing else.
 *
 * ---- why this is its own header ---------------------------------------------------------------
 *
 * Until now these constants lived at the top of cputail.h, and gputail.h included cputail.h "for
 * the kCtMax* bounds" (gputail.h). That is the whole of the coupling between the CPU arm and the
 * GPU tail's headers: one file needed ten integers, and got the mailbox's types and a struct
 * GtBox's forward declaration with them. They are not the CPU arm's bounds -- they are the
 * PROTOCOL's: the largest layer a mailbox can describe, the widest pass, the pools a mailbox can
 * name, and the tile the merge's on-card fallback can hold. Every rung of the ladder is bounded by
 * them, so they belong to nobody in particular.
 *
 * After the split the include graph reads:
 *
 *     cputail.h    -> tail_limits.h        (and forward-declares GtBox/GtCheck, as today)
 *     gputail.h    -> tail_limits.h        (the bounds)
 *                  -> cputail.h           (CtBox/CtJob/CtCtl: the mailbox it writes into)
 *     cputail.hip  -> cputail.h, gputail.h (unchanged: it dereferences GtBox, so definitions follow)
 *
 * gputail.h keeps its cputail.h include because it reads the mailbox's types, which is a real
 * dependency; it stops being a dependency *for numbers*, which is what made the two arms look
 * welded together. The .hip unit's own include order does not change, so the one place where a
 * device unit sees both halves keeps its stated reasoning.
 *
 * ---- what may NOT move here -------------------------------------------------------------------
 *
 * kTailLdsBudget and the tile's two bounds are the merge's, not a rung's (a rung that cannot be
 * recomputed on the rank card may not be armed, so the tile bounds every rung). kCtFb* are
 * ceilings, not model shapes: a layer inside them is served whatever the model, and a wider one
 * stays on the card and says so. The asserts themselves stay in cputail.hip, where the tile's
 * other two terms live (the merge's thread count and its own shared scalars); this header carries
 * the formulas so that a host unit can price a candidate layer without including a .hip file.
 */
#pragma once
#include <stdint.h>
#include "rad_tail_tile.h"

namespace rad {

/* ---- the pass and the layer ------------------------------------------------------------------
 *
 * kCtMaxRows is 256, and it is a TILE, not a limit on what a model may ask for: a routed layer's
 * pass is handed to the tail only when it fits this many rows, and a wider one is computed on the
 * rank card with its experts read from wherever they live -- which for a netted expert is the
 * tail's slab, at the drive's speed. So the tile is the prefill's throughput knob: a 64-row pass
 * re-reads each layer's experts 4x more often per row than a 256-row one (docs/GPU-TAIL.md, "what
 * a layer costs"). Decode is 1..16 rows and does not care. The kernel's own M stays kCtMaxKernM:
 * M selects the row, the tensor's own count is what the kernel tiles. kCtMaxSlots is rows * top_k.
 * kCtMaxNe is the experts a rank's layer may present -- a row's launcher sizes its grid as one
 * block an expert of the table, so this is a launch-shape bound, not a memory one. */
constexpr int kCtMaxRows  = 256;     /* tokens a mailbox tile (a prefill tile) */
constexpr int kCtMaxSlots = 2560;    /* rows * top_k */
constexpr int kCtCpuRows  = 16;      /* the CPU ARM's own tile: its kernels hold the whole
                                      * activation tile in LDS, kCtCpuRows * kCtFbEmbd bytes, so
                                      * 16 is a shared-memory bound and 64 would not fit (160 KiB) */
constexpr int kCtCpuSlots = 256;     /* the CPU arm's rows * top_k: its job list is the same slot
                                      * space, and a wider pass is not its to serve */
constexpr int kCtMaxKernM = 16;      /* the row tile the tail card's routed kernels are selected
                                      * at: M <= 16 is where their stripe arm wins (at M=18 the
                                      * 6700 XT's gate_up goes 24.5 us -> 65.9 us) */
constexpr int kCtMaxNe    = 512;     /* experts a rank's layer */
/* Jobs = slots, and that is a correctness bound, not slack. A job carries one expert's four host
 * addresses for the merge's on-card fallback, so an expert can be off the card only if it got a job.
 * A pass claims at most `rows * top_k` experts (kCtMaxSlots), and since the host pool can be netted
 * away for the tail's experts (docs/GPU-TAIL.md, "the memory trade") an expert the post cannot claim
 * has no fallback address at all -- so a pass that routes more experts than there are jobs could
 * no longer be declined safely. Flash-Next at 16 rows routes 160. */
constexpr int kCtMaxJobs  = 2560;    /* jobs a mailbox may carry, summed over every rung */
constexpr int kCtMaxEmbd  = 4096;    /* the widest hidden a mailbox may describe */
constexpr int kCtMaxFf    = 1024;    /* widest class slice of an expert on a rank */
constexpr int kCtMaxPools = 4;       /* host-pool ranges a mailbox may name */
constexpr int kCtMaxLayers = 128;    /* routed layers a mailbox may describe */

/* The largest layer the merge's on-card fallback serves (its LDS tile); ct_post engages only
 * layers within it, so a timeout always has the fallback. Both are ceilings, not model shapes: a
 * layer inside them is served whatever the model, a wider one stays on the card (and says so).
 *
 * `kCtFbFf` is not a free parameter -- it is what one fallback block can hold, and cputail.hip
 * lays the block out as four regions
 *
 *   s_a [16][kCtFbEmbd] i8 | s_q [16][kCtFbFf] i8 | s_as [16][E/128] f32 | s_qs [16][F/128] f32
 *
 * with `s_v` ([16][kCtFbFf] f32, the silu(gate)*up row) aliased over `s_a`. Two independent
 * bounds follow, and cputail.hip's static_asserts hold both:
 *
 *   the alias:      4 * 16 * kCtFbFf <= 16 * kCtFbEmbd   ->  kCtFbFf <= kCtFbEmbd / 4 = 640
 *   the LDS budget: 64 KiB a block on every RDNA CU      ->  kCtFbFf <= 1408 (at kCtFbEmbd 2560)
 *
 * so 640 is what this layout reaches: a routed expert of up to 640 columns (Qwen4-35B-A3B's 512,
 * Qwen3.8-Flash-Next's 640 at one rank) is served, and a wider one is not -- two sub-tiles, or a
 * narrower `kCtFbEmbd`, would be the way to go wider. Before 2.8.1 this read 384, which refused
 * every layer of both models:
 *
 *   Qwen4-35B-A3B    n_ff_exp 512  (40L x 256E, top 8,  hidden 2048)
 *   Qwen3.8-Flash-N. n_ff_exp 640  (48L x 512E, top 10, hidden 2560) at --tp 1; at --tp 2 it is
 *                                  320 and the old tile served it, which is why it measured. */
constexpr int kCtFbEmbd = 2560;
constexpr int kCtFbFf   = 640;

/* ---- the fallback tile, priced ------------------------------------------------------------------
 *
 * The two bounds above, as `constexpr` predicates. The .hip unit asserts them (it is the unit that
 * allocates the LDS); a host unit can ask them of a candidate layer before it ever reaches a
 * device, which is what a rung needs to decide "is this layer mine at all".
 *
 * `merge_threads` is ct_merge_k's block size (256 today, cputail.hip): the tile's last term is the
 * merge's own shared scalars, `4 + 3 * (threads / 32) * 8` bytes, so the tile's budget is not
 * independent of it. */
constexpr int kTailLdsBudget = 64 * 1024;   /* a block's LDS on every RDNA CU (gfx10xx-12xx) */

constexpr int tail_fb_tile_lds(int merge_threads) {
    return kCtCpuRows * kCtFbEmbd                                   /* s_a, aliased by s_v */
         + kCtCpuRows * kCtFbFf                                     /* s_q */
         + 4 * kCtCpuRows * (kCtFbEmbd / 128 + kCtFbFf / 128)       /* s_as + s_qs, f32 */
         + (4 + 3 * (merge_threads / 32) * 8);                      /* the merge's s_ok/s_d2/.. */
}
constexpr bool tail_fb_tile_fits(int merge_threads) {
    return tail_fb_tile_lds(merge_threads) <= kTailLdsBudget;
}
/* `s_v` ([16][kCtFbFf] f32) aliases `s_a` ([16][kCtFbEmbd] i8), so the tile cannot be wider than a
 * quarter of the hidden it is stored beside. */
constexpr bool tail_fb_tile_alias_ok() { return 4 * kCtFbFf <= kCtFbEmbd; }

static_assert(tail_fb_tile_alias_ok(),
              "s_v would overrun the s_a region it is aliased over: kCtFbFf > kCtFbEmbd / 4");
static_assert(kCtFbFf % 128 == 0 && kCtFbEmbd % 128 == 0,
              "the tile's scale blocks are whole 128-wide blocks by construction");
static_assert(kCtMaxRows == RAD_CPU_TAIL_MAX_ROWS && kCtMaxSlots == RAD_CPU_TAIL_MAX_SLOTS,
              "the arch posts against abi/rad_runtime.h's RAD_CPU_TAIL_MAX_*: they are the mailbox's "
              "own tile, and a narrower arch test stages the pass instead of computing it");
static_assert(kCtMaxSlots <= kCtMaxRows * kCtMaxNe, "a pass cannot present more slots than rows "
                                                    "x experts");
static_assert(kCtFbEmbd <= kCtMaxEmbd && kCtFbFf <= kCtMaxFf,
              "the fallback tile cannot be wider than the mailbox it serves");

/* ---- the ladder's own bounds -------------------------------------------------------------------
 *
 * kTailMaxRungs bounds the rung array: the mailbox's per-rung sections, the done words the merge
 * fans in, and the loop the post walks to place an expert. Eight is not a hardware limit -- this
 * rig has two cards -- it is the point past which the mailbox's per-rung cost stops being a
 * rounding error (one section is ~4.2 KiB) and the ladder has
 * stopped being a ladder and become a cluster.
 *
 * The expert -> home map is one int32 an (layer, expert), read by ct_post_k in the rank card's own
 * VRAM (GtBox::slot_dev). It carries a rung and a slot, and its encoding is chosen so that ONE
 * rung -- today's shape -- writes exactly the values the shipped code writes, because the shipped
 * code reads only the sign (cputail.hip: `gts = gmap[...] >= 0`). The slot's value is the rung's
 * own slot index, 0-based, as gputail.cpp already publishes it:
 *
 *     v <  0                                   no rung of the tail holds it: the rank card does
 *     v >= 0   rung = (v - 1) / kTailSlotsPerRung, slot = (v - 1) % kTailSlotsPerRung
 *
 * and the CPU rung is deliberately NOT in this map: it holds no bytes of its own, so "the CPU can
 * read it here" is the pool test ct_post_k already makes against CtPools, not a slot. A map that
 * could say "the CPU" would need a sentinel, and the only sentinel available collides with slot 0
 * -- which is what docs/GPU-TAIL.md's `0` reads as, and which the code does not implement.
 *
 * `rung` is the ladder's own id (0 the rank card, then each tail card, then the pool,
 * then the CPU). Rung 0 never needs an entry -- `kTailMapCard` already says "stays on the card", and
 * the card's own residency is the mover's slab slot, not this map -- so a map that is written at
 * all names a rung the post may hand the expert to, and `tail_map_rung` asks for it by id. */
/* One routed expert a tail card holds: the pair the container and the plan key an expert by, and the
 * unit of every claim between the tail and the engine. Lives here, with the protocol's other bounds,
 * because the planner (core/place/planner.h) and the tail's own header must agree on it and neither
 * may include the other. */
struct TailClaim {
    int32_t layer = -1, expert = -1;
    /* WHICH COMPUTE DEVICE holds it: a rung of the ladder (tail_limits.h, kTailMapBase), 0 for the
     * rank card -- which never claims -- so a real claim is >= 1. A model may arm more than one tail
     * card; the claim, the plan's counters, the weight tables' permission and the mailbox's sections
     * are all keyed by this one number, so a second card is a second rung rather than a second
     * special case. */
    int8_t rung = -1;
};

constexpr int     kTailMaxRungs     = 8;
constexpr int32_t kTailMapCard      = -1;            /* the rank card keeps the expert */
constexpr int32_t kTailMapBase      = 1;             /* the first rung-tagged value */
constexpr int32_t kTailSlotsPerRung = 1 << 22;       /* 4 M slots a rung; 8 rungs < 2^31 */

constexpr int32_t tail_map_encode(int rung, int32_t slot) {
    return kTailMapBase + rung * kTailSlotsPerRung + slot;
}
constexpr bool tail_map_holds(int32_t v) { return v >= 0; }
constexpr int32_t tail_map_rung(int32_t v) {
    return v < 0 ? -1 : (v - kTailMapBase) / kTailSlotsPerRung;
}
constexpr int32_t tail_map_slot(int32_t v) {
    return v < 0 ? -1 : (v - kTailMapBase) % kTailSlotsPerRung;
}
static_assert((int64_t)kTailMaxRungs * kTailSlotsPerRung + kTailMapBase < 0x7fffffff,
              "the rung-tagged map must stay inside a positive int32");

}  /* namespace rad */
