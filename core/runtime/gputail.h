/* gputail.h -- the GPU tail: a second card computing routed experts that do not fit on the rank's
 * own card, beside (or instead of) the CPU tail. Off unless RADIANCE_GPU_TAIL names a device.
 *
 * ---- why a second card is a resident tier and not a copy engine -------------------------------
 *
 * The CPU tail wins because the CPU reads the same bytes from its own DRAM while the card's
 * zero-copy reads of scattered expert slices run below what the CPU gets (docs/CPU-TAIL.md). A
 * second GPU reading the same host pool over PCIe would gain nothing: its link is the same PCIe
 * the rank's card already reads through. What a second card has that the link does not is its own
 * VRAM -- 12 GB at ~380 GB/s on gfx1031 against ~25 GB/s over a PCIe 4.0 x16 link.
 *
 * So the tail card holds a *copy* of the hottest experts that the rank's card could not keep, and
 * computes them there. Nothing is copied at decode: the expert's bytes stay in the tail card's
 * slab for as long as it owns that expert.
 *
 * ---- what it serves ---------------------------------------------------------------------------
 *
 * A host-pool-resident routed expert unit whose four parts are plain row-major int8 codes with
 * bf16 1x128 scales -- exactly the form ct_bind accepts for the CPU tail (arch/common/
 * rad_block_moe_q.h: `ncls == 2`, no relayout, no trellis). Those bytes are copied into the slab
 * at the layer's first bind, straight from the host pool, so no container parsing and no relayout
 * happens here: the slab is the host pool's image on the tail card.
 *
 * At decode, ct_post decides per expert whether it is a tail job (the tail card owns it), a CPU
 * job, or stays on the rank's card. The tail's worker thread sees the mailbox in pinned memory,
 * maps each job's host address to its slab slot, dispatches the expert on the tail card's own
 * stream, and publishes the done word the merge waits for.
 *
 * ---- the arithmetic --------------------------------------------------------------------------
 *
 * Two launches an expert, the same two the rank's card runs for the experts it keeps:
 *   gemm_nt_q       a[rows, n_embd] x gu[2*fc, n_embd]^T -> [rows, 2*fc] bf16   (i8a8h, g128)
 *   gated_had_quant_i8g  silu(gate)*up, FWHT128, int8 per 128 -> q[rows, fc], scale[rows, fc/128]
 *   gemm_nt_q       q[rows, fc] x dn[n_embd, fc]^T -> [rows, n_embd] bf16, into the merge's plane
 * The fallback on a timeout is the rank's card recomputing from the mailbox (ct_fallback_job),
 * which is why the tail is only offered layers within that fallback's tile.
 */
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class Registry;

/* One mirrored expert, by the four parts the CPU tail names in CtJob: device addresses in the
 * tail card's slab. */
struct GtSlot {
    uint64_t gu = 0, gus = 0, dn = 0, dns = 0;
};

/* What the tail is and what it has done, for the startup line and the close line. */
struct GtStats {
    int      slots = 0;            /* experts mirrored */
    int      layers = 0;           /* layers that mirrored at least one expert */
    uint64_t jobs = 0;             /* expert jobs computed */
    uint64_t rows = 0;
    uint64_t skipped = 0;          /* jobs offered that the slab does not hold */
    double   busy_us = 0;          /* worker time spent inside a mailbox */
};

/* A layer as the tail knows it: the slab slots it owns, by the rank's own expert index. */
struct GtLayer {
    std::vector<int32_t> slot;      /* [n_reg], -1 for an expert the rank's card keeps */
    bool    mirrored = false;
    bool    seen = false;
};

struct GtState {
    bool     on = false;
    int      rank = 0;
    int      dev = -1;              /* the tail card's device index */
    std::string arch;               /* its arch, for the log */
    int64_t  slab_bytes = 0;        /* VRAM taken on the tail card */
    int      slots = 0;             /* how many experts it can hold */
    int      stride = 0;            /* bytes an expert takes in the slab */
    uint64_t slab = 0;              /* its base, as the tail card addresses it */
    int      n_embd = 0, wmax = 0, a_group = 128;

    /* The map from a job's host address (its gate_up codes) to its slot. */
    std::vector<GtSlot>  parts;     /* [slots] */
    std::vector<GtLayer> layers;    /* [kCtMaxLayers] */

    Registry* reg = nullptr;        /* kernel registry bound to the tail card */
    void*     stream = nullptr;     /* its own stream */
    GtStats   st;
};

}  /* namespace rad */
