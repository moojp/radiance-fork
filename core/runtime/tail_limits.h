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
 * name, and the tile the merge's on-card fallback can hold. Every producer of a mailbox is bounded
 * by them, so they belong to nobody in particular.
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
 * kTailLdsBudget and the tile's two bounds are the merge's, not an arm's (an arm that cannot be
 * recomputed on the rank card may not be armed, so the tile bounds every arm). kCtFb* are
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
constexpr int kCtMaxRows  = RAD_TAIL_TILE_ROWS;    /* tokens a mailbox tile (a prefill tile) */
constexpr int kCtMaxSlots = RAD_TAIL_TILE_SLOTS;   /* rows * top_k */
constexpr int kCtCpuRows  = RAD_CPU_TAIL_MAX_ROWS; /* the CPU ARM's own tile: its kernels hold the
                                      * whole activation tile in LDS, kCtCpuRows * kCtFbEmbd bytes,
                                      * so 16 is a shared-memory bound and 64 would not fit (160 KiB) */
constexpr int kCtCpuSlots = RAD_CPU_TAIL_MAX_SLOTS; /* the CPU arm's rows * top_k: its job list is
                                      * the same slot space, and a wider pass is not its to serve */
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
constexpr int kCtMaxJobs  = 2560;    /* jobs a mailbox may carry: one an expert a pass, over
                                      * kCtMaxSlots slots. Grew with the tile (it was 128), because
                                      * a tail expert's job is the merge's only fallback address */
/* The CPU ARM's own admission default (RADIANCE_CPU_TAIL_MAX unset): 128, the number it had before
 * the mailbox's job list widened for the tail. The arm is not asked to take more than it did -- its
 * tile is still 16 rows, so a pass offers it at most 16 * top_k candidates -- and a default that
 * grew with the mailbox's bound would change a CPU-tail run this PR is not about. The variable
 * still overrides up to kCtMaxJobs. */
constexpr int kCtCpuMaxJobs = 128;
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
static_assert(kCtMaxRows == RAD_TAIL_TILE_ROWS && kCtMaxSlots == RAD_TAIL_TILE_SLOTS,
              "the arch posts a tail-served pass against abi/rad_tail_tile.h's RAD_TAIL_TILE_*: they "
              "are this mailbox's own tile, and a narrower arch test stages the pass instead");
static_assert(kCtCpuRows == RAD_CPU_TAIL_MAX_ROWS && kCtCpuSlots == RAD_CPU_TAIL_MAX_SLOTS,
              "the arch posts a CPU-served pass against abi/rad_tail_tile.h's RAD_CPU_TAIL_MAX_*: a "
              "wider CPU tile would hand the arm a pass its kernels cannot hold");
static_assert(kCtMaxSlots <= kCtMaxRows * kCtMaxNe, "a pass cannot present more slots than rows "
                                                    "x experts");
static_assert(kCtFbEmbd <= kCtMaxEmbd && kCtFbFf <= kCtMaxFf,
              "the fallback tile cannot be wider than the mailbox it serves");

/* One routed expert a tail card holds: the pair the container and the plan key an expert by, and the
 * unit of every claim between the tail and the engine. Lives here, with the protocol's other bounds,
 * because the planner (core/place/planner.h) and the tail's own header must agree on it and neither
 * may include the other.
 *
 * ONE TAIL CARD A RANK. That is the whole of this PR's shape: `gpu-tail:`'s entry for a rank names
 * one device, the plan puts the band its own card cannot hold on that device, and nothing orders
 * several of them. A claim therefore carries no rank of its own -- "the tail holds it" is the fact,
 * and every consumer reads it as one (MoveUnit::tail marks the unit, WeightInfo::tail lets a table
 * entry be null, and the map below is what the card reads).
 *
 * The expert -> home map, as the rank card reads it: one int32 an (layer, expert), published into
 * the rank card's VRAM (GtBox::slot_dev). Its whole content is a sign and a slot:
 *
 *     v <  0    this rank's card keeps the expert: no tail holds it
 *     v >= 0    the tail holds it, in slab slot v (0-based, as gputail.cpp numbers it)
 *
 * ct_post_k reads only the sign (cputail.hip), so with one card there is nothing further to encode --
 * a tag would have nothing to distinguish, and the slot is there for the readers that need the bytes
 * (the ladder check at open, gt_ladder_addr). The CPU arm is deliberately NOT in this map: it holds
 * no bytes of its own, so "the CPU can read it here" is the pool test ct_post_k already makes
 * against CtPools, not a slot -- and a sentinel for it would collide with slot 0. */
struct TailClaim {
    int32_t layer = -1, expert = -1;
};

}  /* namespace rad */
