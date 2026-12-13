/* poolread.h -- pooled reads at decode: what the host half (poolread.cpp) and the kernels
 * (poolread.hip) share.
 *
 * Under expert-tiered placement at several ranks, a routed expert that sits in its owner's pinned
 * host pool is read across the owner's link by the owner alone, while the other cards' links idle.
 * The pool is locked for every card at its host address, so any card can read it. Pooled reads
 * split such an expert's gate_up rows: two ranks each compute half the columns over their own
 * links, and the helper's half crosses to the owner before the SwiGLU. Down stays on the owner.
 *
 * Results never change: a helper computes whole output columns with the same kernel code, and the
 * owner's row of the gate_up plane ends up holding the same bytes it would have computed itself.
 *
 * Per step:
 *   - after each step's mover work (Ctx::po_capture, rank thread, before the step's last
 *     barrier) every rank writes, for each of its own experts, the gate_up address if it lies in
 *     the rank's pool and no copy into it is pending, else null, into the engine's snapshot for
 *     the next step (double-buffered by the step count, which the ranks share);
 *   - at the next step's start (Ctx::po_apply, before the pass) every rank patches its miss table
 *     from all ranks' snapshots, so the table is the same on every card.
 * Per routed layer at decode (rows * top_k <= kPoMaxSlots):
 *   - po_plan (after the scatter): from the replicated picks and the miss table, every rank sees
 *     the same pooled picks and writes its gate_up part table (one entry per sorted row: own rows
 *     whole, or its half of a pooled pick; a guest half of another rank's pick in a free row past
 *     its live count) and its send and receive lists;
 *   - the gate_up GEMM reads the part table;
 *   - po_exchange (after gate_up, before the SwiGLU): when the layer has a pooled pick (the same
 *     answer on every rank), helpers copy their guest columns to pinned host scratch and raise a
 *     flag; owners wait for the flags and copy the columns into their own rows. A layer without
 *     one returns at once on every rank.
 * Which ranks read: the two with the widest links (po_pick_readers, at bringup; at two ranks, both).
 * A pick owned by one of them is split between it (gate) and the other (up); a pick owned by the
 * third rank between the lower reader (gate) and the higher (up), and the third computes none.
 * Measured on three R9700s (two x8, one x4): any two links read at their full rate together, all
 * three cap at 57 GB/s where the two x8 alone give 55.5, so a third reader would add nothing. */
#pragma once
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define PO_HD __host__ __device__
#else
#define PO_HD
#endif

namespace rad {

constexpr int kPoMaxRanks  = 3;     /* world 2 or 3 */
constexpr int kPoMaxRows   = 16;    /* decode and small verify passes */
constexpr int kPoMaxSlots  = 256;   /* rows * top_k */
constexpr int kPoMaxNe     = 512;   /* experts in a layer, all ranks */
constexpr int kPoMaxLayers = 128;   /* routed layers, the drafter's included */
constexpr int kPoMaxFf     = 4096;  /* one expert's n_ff */

/* One gate_up part-table entry, one per sorted row (the routed decode kernel's layout). w null:
 * the rank's own table entry; w set: the expert there, for a row past the live count, reading
 * activation row `tok`. Columns [r0, r1) are computed; r0 >= r1 computes none. A live row's other
 * columns are left as they are; a dead row with w null is zero-filled. */
struct PoPart {
    const uint8_t* w;
    int32_t r0, r1, tok, pad;
};
static_assert(sizeof(PoPart) == 24, "the part entry is the kernel's 24-byte layout");

/* One half of a pooled pick crossing between ranks: pick j = token * top_k + slot, half 0 = gate
 * columns [0, n_ff), 1 = up columns [n_ff, 2 n_ff), and the sender's or receiver's row. */
struct PoXfer {
    int32_t row, j, half, pad;
};

/* Device-side state of one rank: the plan's answer for the layer in flight and the exchange
 * sequence (advanced only by exchanges that run, so the same on every rank). */
struct PoCtl {
    int32_t  active, n_send, n_recv, pad;
    uint32_t seq, pad2[3];
    PoXfer   send[kPoMaxSlots];
    PoXfer   recv[2 * kPoMaxSlots];
};

/* The pinned exchange area every card addresses: [2 parity][kPoMaxSlots picks][2 halves][n_ff]
 * bf16, and one flag word per (pick, half) holding the sequence of its last send. */
struct PoArea {
    uint16_t* scratch;
    uint32_t* flags;
};

struct PoBases {
    int32_t b[kPoMaxRanks + 1];   /* each rank's first expert, then the layer's expert count */
    int32_t rd[2];                /* the reading ranks, lower first */
};

/* Columns [*lo, *hi) of a pooled pick's gate_up (2 n_ff wide) that rank `r` computes when rank
 * `o` owns it. */
PO_HD inline void po_cols(const PoBases& bs, int o, int r, int n_ff, int* lo, int* hi) {
    *lo = *hi = 0;
    const int g = o == bs.rd[1] ? bs.rd[1] : bs.rd[0];   /* the gate half's rank */
    const int u = o == bs.rd[1] ? bs.rd[0] : bs.rd[1];   /* the up half's rank */
    if (r == g) { *lo = 0; *hi = n_ff; }
    else if (r == u) { *lo = n_ff; *hi = 2 * n_ff; }
}

PO_HD inline int po_owner(const PoBases& bs, int world, int e) {
    for (int r = world - 1; r >= 0; --r)
        if (e >= bs.b[r]) return e < bs.b[world] ? r : -1;
    return -1;
}

}  /* namespace rad */

extern "C" int rad_po_plan_launch(const int32_t* ids, const int32_t* sorted, void* const* ft,
                                  rad::PoBases bases, int world, int rank, int slots, int top_k,
                                  int n_ff, rad::PoPart* part, rad::PoCtl* ctl, void* stream);
extern "C" int rad_po_exchange_launch(rad::PoCtl* ctl, uint16_t* egu, int n_ff, rad::PoArea area,
                                      void* stream);
