/* gputail.h -- the GPU tail: a second card computing routed experts that do not fit on the rank's
 * own card, in place of the CPU tail. Off unless the model's `gpu-tail:` key names a device
 * (core/config.cpp; the fleet file carries it like every other option).
 *
 * ---- why a second card is a resident tier and not a copy engine -------------------------------
 *
 * The CPU tail wins or loses on whether the CPU reads an expert faster than the rank's card can
 * stream it over the link. A second GPU reading that same host pool over PCIe would gain nothing:
 * it would use the same kind of link the rank's card already reads through. What a second card has
 * is its own VRAM.
 *
 * So the tail card holds a *copy* of the hottest experts the rank's card could not keep, and
 * computes them there. Nothing is copied at decode: an expert's bytes stay in the tail card's slab
 * for as long as it owns that expert. docs/GPU-TAIL.md has the measurements and the design.
 *
 * ---- what it serves ---------------------------------------------------------------------------
 *
 * A routed MoE layer of MoeQ's form (arch/common/rad_block_moe_q.h): int8 rotated experts read at
 * `i8a8h` for both projections, two parity classes by expert number, no relayout, no trellis
 * gate_up. The four parts of an expert are plain row-major int8 codes with bf16 1x128 scales --
 * the same form ct_bind accepts -- so the slab is filled by copying the host pool's own bytes, with
 * no container parsing and no relayout. Every other layer form is untouched.
 *
 * ---- ONE LAUNCH A PROJECTION A LAYER, NOT ONE AN EXPERT --------------------------------------
 *
 * The routed GEMM is `moe_gemm_q` (libr2d's r2d_moe_gemm_q_i8), not `gemm_nt_q`: it takes the
 * expert weight tables, the expert-sorted row order and the runs' offsets and computes every expert
 * of the layer's set in one launch. A per-expert chain would be three launches an expert, and on
 * this rig a launch costs ~3.25 us back to back. The tail therefore runs the layer's *whole* expert
 * set at once, three launches a layer:
 *
 *     moe_gemm_q             gate_up over every expert the tail holds  -> [T, 2 * ff] bf16
 *     gated_had_quant_i8g    silu(gate) * up, FWHT128, int8 per 128    -> [T, ff] i8 + scales
 *     moe_gemm_q             down over the same set                    -> the merge's plane
 *
 * T is the tail's own row count: the (token, slot) rows whose expert it holds, packed from zero by
 * expert. `moe_gemm_q` reads `expert_offset` as a partition of [0, T) and gives an expert with an
 * empty range no tiles at all (libr2d/r2d_moe.h: moe_tile_of), so the tail's subset is expressed by
 * zero counts for the experts it does not hold, and the kernel computes only its own rows. The one
 * wrinkle is that moe_tile_of forces the LAST expert's run to end at T, so T must be a multiple of
 * `top_k` (the row must round up, see gt_pad_rows) -- the pad rows are dead (a -1 in `sorted`), cost
 * one padded row of work each and write zeros we never read.
 *
 * ---- the mailbox ------------------------------------------------------------------------------
 *
 * ct_post (card 0, cputail.hip) decides per expert: the rank's card keeps it, the CPU arm computes
 * it, or the tail card does. A tail expert's run is emptied out of the card's GEMMs exactly as a
 * CPU expert's is, and its rows are packed after the CPU arm's. GtBox is that decision's mailbox:
 * pinned host memory written by ct_post and read by the tail's worker thread, the same discipline
 * as CtBox (`seq` released last, acquired first). The worker maps the mailbox onto the slab's
 * tables, runs the three launches on the tail card's own stream, and publishes `gdone`; ct_merge
 * waits for both done words and copies both arms' rows out of the one pinned plane.
 *
 * Because a tail expert's mailbox entry also carries the expert's *host* addresses (not the slab's),
 * the merge's on-card fallback recomputes a late tail expert with exactly the arithmetic the CPU arm
 * would have used. A late tail never yields wrong rows.
 *
 * ---- what a failure does ----------------------------------------------------------------------
 *
 * NOTHING is published. `gdone` is written on exactly two outcomes -- the pass completed, or the
 * mailbox carried no rows -- and never on an error (gputail.cpp, gt_dispatch's GtRc). A failed pass
 * therefore looks to ct_merge exactly like a tail card that stopped answering: the watchdog fires,
 * the card recomputes that layer's tail jobs itself from `box->jobs` (which carry the host
 * addresses), the layer is correct and slow, `ctl->in_flight` stays 1 and the next ct_post declines
 * to claim the mailbox, so no further layer is handed to a broken tail. That is the CPU arm's own
 * stall contract (cputail.h:144-160), reused rather than invented.
 */
#pragma once
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "cputail.h"    /* kCtMaxRows .. kCtMaxLayers: the mailbox's bounds, shared with the CPU arm */
#include "rad_abi.h"    /* RadStream, RadTensor: the tail builds RadArgs by hand (see gputail.cpp) */

namespace rad {

class Plan;
class Program;
class RadFile;
class Registry;
struct GtKern;
struct OpInfo;
struct MoveUnit;   /* core/place/planner.h */

/* ---- which source a routed expert's projections come from ------------------------------------
 * ONE predicate and two readers: the load path's ranking (whose "by form" line the design record
 * cites) and gt_layer_source (which picks the mirror's source per layer), so the log and the
 * dispatch cannot disagree. The preference order is docs/GPU-TAIL.md's:
 *
 *   NATIVE   a row reads the container's own planes for BOTH projections. Preferred: the slab's
 *            copy is a byte copy of the pool's slot, at most 1.95x smaller than a decoded one, and
 *            exact where a codebook's decode is not;
 *   CONVERT  a projection no row reads, that a codec decodes into the destination form at mirror
 *            time, with the error its form table states;
 *   REFUSE   neither. `why` carries the sentence to log.
 *
 * `native_*` asks THE ROW THE LAUNCH WOULD USE -- the tail's own admission test, weight_refusal
 * over the op's candidate rows at the geometry the dispatch will freeze -- and not gt_convert_can's
 * opinion of the same encoding, which its own comment calls advisory for exactly this reason. A
 * projection needs a decode only when no row reads it. A mixed expert (one native, one decoded) is
 * CONVERT: GtLayer::decoded is one flag for the layer today, so the mirror decodes both. */
enum GtSrc { GT_SRC_NATIVE = 0, GT_SRC_CONVERT = 1, GT_SRC_REFUSE = 2, GT_SRC_RELAY = 3 };

/* The layer's declared numbers, as GtGeom carries them (gputail.cpp), spelled out so the predicate
 * has no input that is not a number and has none that is optional. */
struct GtExpertGeom {
    int64_t     n_embd = 0, fc = 0, parts = 1;
    int64_t     n_reg = 0, top_k = 1;
    int64_t     a_group = 128, qgroup = 128;
    const char* dtype_gu = "";
    const char* dtype_dn = "";
};

struct GtExpertSrc {
    GtSrc       src = GT_SRC_REFUSE;
    bool        native_gu = false, native_dn = false;
    /* A projection the row LAYS OUT at mirror time (GT_SRC_RELAY): the hook's form is what the card
     * holds, so the slot is the hook's bytes and the launch's table carries the hook's dtype. */
    bool        laid_gu = false, laid_dn = false;
    /* The four parts' table dtypes and one entry's [rows, cols], as the row's hook described them:
     * gu codes, gu scales, down codes, down scales. Zero where the part is the container's own. */
    uint32_t    pdt[4] = { 0, 0, 0, 0 };
    int64_t     psh[4][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
    int64_t     pby[4] = { 0, 0, 0, 0 };   /* the hook's byte count for the part */
    /* The four DECLARED WEIGHTS this expert's parts are (gu codes, gu scales, dn codes, dn scales).
     * A reader holding only a `rad_weight` -- the mover, staging a unit -- resolves that part's
     * address in the slab through this list and nothing else. */
    uint64_t    pw[4] = { 0, 0, 0, 0 };
    const char* form_gu = nullptr;   /* the codec's form name, when the gate_up needs a decode */
    const char* form_dn = nullptr;   /* and the down's */
    std::string why;                 /* the refusal's sentence, or the decode's stated error */
};

void gt_expert_source(const Program& P, Registry* reg, const MoveUnit& u, const GtExpertGeom& g,
                      GtExpertSrc* out);

/* `gpu-tail:`'s entry for `rank`: a comma list is indexed by rank, and a single index applies to
 * every rank (a two-rank fleet with one tail card must say which rank owns it). -1 means this rank
 * has no entry, which is "this rank does not arm a tail", not "device -1". The text was validated
 * by --gpu-tail's parser (core/config.cpp), so a malformed list never reaches here. */
inline int gt_device_of(const std::string& spec, int rank) {
    int idx[16], n = 0;
    const char* p = spec.c_str();
    while (*p && n < 16) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        idx[n++] = (int)v;
        p = end;
        if (*p == ',') ++p;
        else break;
    }
    if (n == 0) return -1;
    if (n == 1) return idx[0];
    return rank < n ? idx[rank] : -1;
}

/* ---- the mailbox the GPU arm is handed -------------------------------------------------------
 *
 * Pinned host memory, so the rank's card writes it and the host reads it without a synchronisation,
 * exactly as CtBox is used. ct_post writes every field below and then `seq` with a release store;
 * the tail's worker reads `seq` with an acquire load. Nothing here is bigger than a few kilobytes,
 * because the mailbox carries *decisions*, never expert bytes (those are resident in the slab).
 *
 * off/slot/row are the tail's own sub-problem, expressed in the terms moe_gemm_q reads:
 *
 *   off[n_reg + 1]   the expert offsets of the tail's packed rows: off[e] counts the rows of the
 *                    experts below e that the tail holds, so an expert it does not hold gets a
 *                    zero-length run and off[n_reg] is the tail's row count.
 *   n_rows           that same count, stated rather than derived. The worker cross-checks it
 *                    against off[n_reg]; a disagreement fails the pass instead of guessing.
 *   slot[i]          packed row i's (token * top_k + j) slot, i.e. which activation row it reads.
 *   row[i]           packed row i's row in the merge's plane, i.e. where its result belongs.
 *
 * Every geometry field is written by ct_post for EVERY mailbox that publishes a sequence, whether or
 * not the tail has a row in it: a pass with no tail rows must still be readable (it is compared
 * against `n_reg`/`layer` to decide "nothing to do"), and a stale `n_reg` from an older mailbox
 * would otherwise make the worker recompute an arbitrary layer.
 */
struct GtBox {
    int32_t  layer;                  /* the routed layer this mailbox is for */
    int32_t  n_reg;                  /* the layer's experts on this rank */
    int32_t  top_k;                  /* the router's fan-out (the pad rule reads it) */
    int32_t  rows;                   /* the pass's tokens */
    int32_t  n_embd;                 /* the activation's width */
    int32_t  a_group;                /* the gate_up activation's scale group (128 or 256) */
    int32_t  wq0, wq1;               /* the two parity classes' expert widths */
    int32_t  wmax;                   /* the wider class: the quantiser's and the down GEMM's K */
    int32_t  n_rows;                 /* the tail's row count: off[n_reg], stated */
    int32_t  pad0;
    int32_t  off[kCtMaxNe + 1];
    int32_t  slot[kCtMaxSlots];
    int32_t  row[kCtMaxSlots];

    /* Set once by gt_open, before any pass: the rank's card's own copy of the tail's slot map --
     * an int32 per (layer, expert), -1 for an expert the tail does not hold. ct_post reads it as
     * ((const int32_t*)(uintptr_t)slot_dev)[layer * kCtMaxNe + e]. Zero with the tail off. */
    uint64_t slot_dev;

    /* GtCheck, pinned host memory, written by the merge (one block, check mode) and read by the
     * host: the tail arm's own residual against the rank card's rows. Zero with the tail off. */
    uint64_t check;

    /* ct_post's own view of what it had to hand out, accumulated on the card (ct_post_k is launched
     * for every routed layer, whether or not the tail gets a row): how many layer-passes it looked
     * at, how many of their host-tier experts resolved inside the pool, and how many of those the
     * tail holds. These three answer "the tail armed and then stopped being asked" without another
     * run: a pool that drains to zero is the mover promoting the experts the tail mirrors, and a
     * pool that stays full with `tail_rows` zero is this tail's own gate. */
    uint32_t seen_pass, seen_host, seen_tail, seen_rows;
    /* Layer-passes ct_post looked at and found NO tail expert for: a quiet pass publishes nothing
     * (no wake, no mailbox), so this is the number that says how dense a mailbox is. */
    uint32_t seen_quiet;

    /* ct_post's release store; the worker's acquire load. Same counter as CtBox::seq (CtCtl::ctr),
     * so the two arms of one layer look at one number. */
    alignas(64) uint32_t seq;
    uint32_t pad[15];
};

/* The tail arm's half of the by-value check (`gpu-tail-check`, core/config.cpp).
 *
 * Its own struct, not two more fields in CtStats, because the two arms must not share a
 * denominator: a tail that is wrong in every row must move ITS number, not be averaged into the CPU
 * arm's. The merge accumulates here for the rows of `ctl->glist` only; CtStats keeps the CPU arm's.
 * Pinned host memory, written with system-scope stores by the merge's single check block and read
 * by gt_close, which is where the threshold is applied (gputail.cpp, gt_check_report) -- the same
 * division the CPU arm makes between the kernel that measures and the host that judges. */
struct GtCheck {
    unsigned long long rows;         /* tail rows compared */
    double   sum_d2, sum_r2;         /* against the rank card's own result for the same rows */
    float    max_abs;
    uint32_t seq;                    /* the mailbox the merge last accumulated for */
    uint32_t pad;
};

/* Rows the tail's y plane must hold for `n` live rows. moe_gemm_q refuses a row count that is not a
 * multiple of `top_k`, and the tail's rows are a compacted set (their count is a sum of expert runs,
 * which no routing makes divisible), so the tail pads. The pad rows are dead rows: ct_post leaves
 * `sorted` at -1 past the live count, which moe_i8_seg_kernel stages as zeros and stores as +0, and
 * the last expert's run is forced to end at T by moe_tile_of, so the pad lands on it rather than on
 * a block of its own. Each pad row does cost one row of work: see docs/GPU-TAIL.md. */
inline int gt_pad_rows(int n, int top_k) {
    if (n <= 0) return 0;
    if (top_k <= 1) return n;
    const int r = n % top_k;
    return r ? n + (top_k - r) : n;
}

/* One pass's staged prefix, laid out identically in the pinned staging and on the tail card: the
 * gathered codes, their scales, the compact expert offsets and the sorted rows, back to back. The
 * bases move with the pass's own counts -- they are what THIS pass needs, not what the buffers could
 * hold -- and every region starts on a sixteen-byte boundary because both ends of the one copy this
 * exists for want it: aql_blit_copy takes its vector path only when both addresses and the byte
 * count are multiples of 16 (core/device/aql_blit.hip, `aligned16`), and moe_gemm_q takes its own
 * only when the activation's base is (libr2d/r2d_moe_i8.hip, `aligned16`).
 *
 * FOUR COPIES BECAME ONE. A rad_memcpy_async on this card is a launch on the stream and a round trip
 * over the link: one more copy of these sizes measured ~6-9 us in isolation (12 a copy on HIP's blit
 * path), and the tail's four came to 47 us of a mailbox's attach -- more than the three launches of
 * the pass. One copy of the packed prefix has one round trip. `total` is what the dispatch enqueues:
 * it ends at the sorted rows and its tail is padded to sixteen so the copy stays on the vector
 * path. */
struct GtPack {
    int64_t codes = 0, scales = 0, offs = 0, sorted = 0, total = 0;
};

inline int64_t gt_pack16(int64_t at) { return (at + 15) & ~(int64_t)15; }

inline GtPack gt_pack(int64_t rows, int64_t T, int64_t n_embd, int64_t nas, int64_t ne) {
    GtPack p;
    p.codes  = 0;
    p.scales = gt_pack16(p.codes + rows * n_embd);
    p.offs   = gt_pack16(p.scales + rows * nas * 4);
    p.sorted = gt_pack16(p.offs + (ne + 1) * 4);
    p.total  = gt_pack16(p.sorted + T * 4);
    return p;
}

/* One mirrored expert, by the four parts' addresses in the tail card's slab. */
struct GtSlot {
    uint64_t gu = 0, gus = 0, dn = 0, dns = 0;
};

/* The four byte sizes of one expert's parts. Read from the declarations where they can be
 * (gputail.cpp's gt_parts_decl), from the 128-group formula where they cannot, and counted either
 * way, so "the mirror took nothing" always has a reason in the log. */
/* ONE EXPERT'S FOUR PARTS, in the two sizes that matter. `gu/gus/dn/dns` are the DECODED form --
 * what a converted projection lands in and what the row reads. `gu_st/gus_st/dn_st/dns_st` are the
 * bytes the CONTAINER stores for the same parts, which is what a native mirror copies (gputail.h,
 * GtSrc: the slab's copy is a byte copy of the stored slot, at most 1.95x smaller than a decoded
 * one). A 4-bit row is 2:1 on this, and pricing a slot in the wrong one refuses the slab or wastes
 * half the card. */
struct GtParts {
    int64_t gu = 0, gus = 0, dn = 0, dns = 0;
    int64_t gu_st = 0, gus_st = 0, dn_st = 0, dns_st = 0;
};

/* ONE SLOT OF THE SLAB, in the bytes the card will charge for it: the four regions of an expert's
 * encoding (gate_up codes, their scales, down codes, its scales) laid out at the layer's geometry,
 * each 256-byte aligned, at the WIDER of its two parity classes. `st` and `dec` are the same expert
 * in the two size families (GtParts): `st` what the container stores, `dec` what a decode lands in.
 * The SOURCE picks which is charged -- a native mirror copies the stored planes, so charging the
 * decoded form prices it twice the bytes it writes, which is how this slab refused a 4-bit model at
 * every budget. gt_reserve prices a claim with this and gt_open allocates with it.
 *
 * `region[4]`/`off4[4]` may be null. Returns the slot's total. */
inline int64_t gt_slot_of(const GtParts& st_a, const GtParts& st_b, const GtParts& dec_a,
                          const GtParts& dec_b, GtSrc src, int64_t region[4], int64_t off4[4]) {
    /* A decoded slot is the only one in the logical int8 form; a native copy and a relay both hold
     * the form the declarations state, which is what `*_st` counts. */
    const bool nat = src != GtSrc::GT_SRC_CONVERT;
    auto part = [&](int k, const GtParts& st, const GtParts& dec) -> int64_t {
        if (!nat) { if (k == 0) return dec.gu; if (k == 1) return dec.gus; if (k == 2) return dec.dn; return dec.dns; }
        if (k == 0) return st.gu_st; if (k == 1) return st.gus_st; if (k == 2) return st.dn_st; return st.dns_st;
    };
    const int64_t align = 256;
    int64_t at = 0, r[4];
    for (int k = 0; k < 4; ++k) {
        const int64_t v = std::max(part(k, st_a, dec_a), part(k, st_b, dec_b));
        r[k] = (v + align - 1) / align * align;
        if (off4) off4[k] = at;
        at += r[k];
    }
    if (region) for (int k = 0; k < 4; ++k) region[k] = r[k];
    return at;
}

/* A routed layer as the tail knows it: the geometry it dispatches at, the slab slots it owns by the
 * rank's own expert index, and the four weight tables (RAD_WTAB: device arrays of pointers in the
 * tail card's VRAM, one entry a class, stride 0 -- the marker that the axis is indexed through the
 * table). */
struct GtLayer {
    bool    bound  = false;
    int64_t n_reg  = 0;
    int64_t n_embd = 0, wq0 = 0, wq1 = 0, wmax = 0;
    int64_t tab_n0 = 0, tab_n1 = 0; /* entries a class's tables hold: ceil/floor(n_reg / 2) */
    int64_t top_k  = 0;
    int64_t qgroup = 128;           /* the down input's scale group: the quantiser's own */
    /* The gate_up's input scale group, as the OP DECLARES it (GtGeom::a_group, read from the
     * registry row's base geometry). It is not the mailbox's `a_group`, which is a per-pass value
     * taken from the block, and it is not `qgroup`: the two are independent declarations. The
     * compact-expert geometry is CACHED by count, so a kernel resolved from a per-pass value would
     * keep the first pass's group for the rest of the run -- measured as a group of 1, which made
     * the kernel read 2048 scales a row out of a 16-float row and dequantise to inf. */
    int64_t a_group = 128;
    int64_t base   = 0;             /* this layer's first slot, as the tail card addresses it */
    int64_t stride = 0;             /* bytes a slot takes here (>= both classes' footprint) */
    /* The two projections' declared geometry, kept so each launch's operands are built from the
     * numbers the engine's own ops were declared with. */
    int64_t gu_N0 = 0, gu_N1 = 0;   /* gate_up's two classes' output widths (parts * fc) */
    int64_t DK0 = 0, DK1 = 0;       /* down's two classes' K (the expert widths) */
    std::vector<int32_t> slot;      /* [n_reg], the slot index inside the layer, -1 if not mirrored */
    int     n_slots = 0;
    uint64_t gu_tab = 0, gus_tab = 0, dn_tab = 0, dns_tab = 0;   /* card 1 */
    int32_t k_gu = -1, k_gq = -1, k_dn = -1;   /* kernel cache indices, at the FULL expert count */
    /* The slab holds a DECODED copy of this layer's experts (gtconvert), not the container's form,
     * so the rows are admitted against the destination encoding instead of the container's. */
    bool    decoded = false;
    /* The compact expert space's own rows: the launcher reads `n_expert` from the frozen geometry, so
     * a compact launch needs a row resolved AT THAT COUNT, and a selection inside the pass would be
     * host work on the critical path. A layer's live count alternates between a handful of values
     * (one and two, mostly), so every count it has ever used keeps its own entry. */
    struct Ck { int32_t ne = -1, kgu = -1, kdn = -1; };
    std::vector<Ck> ck;
    /* The four parts' byte offsets inside one slot, and the two ops the kernels are resolved with
     * (their declared weights are what the weight-refusal filter reads when a compact geometry needs
     * a row of its own). */
    int64_t poff[4] = { 0, 0, 0, 0 };
    /* THE LADDER'S MAP (GtGeom::pw4e): the four declared weights of EVERY expert of this layer, four
     * a expert, in the slot's part order -- a `rad_weight` is per expert, not per class, so a map
     * filled once a class answers for exactly one expert. `pby4` stays per parity class: the four
     * parts' byte counts are the class's, not the expert's. */
    std::vector<uint64_t> pw4e;
    int64_t  pby4[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
    const OpInfo* gu_op = nullptr;
    const OpInfo* dn_op = nullptr;
    /* What a compact geometry has to restate: the gate_up's stacked parts and the two declared
     * dtype strings. */
    int64_t     parts = 2;
    std::string dtype_gu, dtype_dn;
    /* A RELAY layer's four part forms (GtExpertSrc::pdt/psh): the dtype and one entry's
     * [rows, cols] that the launch's weight-table tensors carry, because this layer's slab is the
     * row's own arrangement of the bytes and not the container's (`dt4[k] == 0` means the part is
     * the container's, and the launch states its dtype from the projection's geometry). */
    uint32_t    dt4[4] = { 0, 0, 0, 0 };
    int64_t     sh4[4][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
    int64_t     pb4[4] = { 0, 0, 0, 0 };
    bool        laid4[4] = { false, false, false, false };
};

/* What the tail is and what it has done. Every number here exists to answer one question the first
 * run has to settle, and the load/periodic/close lines print them (docs/GPU-TAIL.md, "What the
 * counters mean"):
 *
 *   jobs / rows / pads / layers   the tail's per-pass shape, against the plan's expert count
 *   bytes                         expert bytes the three launches READ (live experts' planes
 *                                 only, each its own class's width), never the tables' size
 *   act_bytes                     the link side: the gathered activation rows, reported apart
 *   busy_us / wait_us             the mailbox's wall time, and the time the next mailbox kept it
 *                                 waiting. wait_us small means the tail is the critical path
 *   failed                        mailboxes that published nothing (the watchdog took them)
 *   empty                         mailboxes with no tail row (n_rows == 0)
 *   verify_bad                    VERIFY-mode readbacks that did not match the kernel's own result
 */
struct GtStats {
    /* The ladder's address map, checked against the mirror as it was written: (layer, part) pairs
     * whose (layer, expert, weight) resolution came back at the address this fill used. A mismatch
     * is a mapping bug, said at open, not a wrong token later. */
    uint64_t ladder_ok = 0, ladder_bad = 0;
    /* The wide pass's read: parts copied out of the slab instead of read from the container. */
    uint64_t ladder_reads = 0, ladder_bytes_read = 0;
    uint64_t jobs = 0;
    uint64_t rows = 0;
    uint64_t pads = 0;
    uint64_t layers = 0;
    uint64_t skipped = 0;           /* experts offered that the slab does not hold */
    uint64_t bytes = 0;
    uint64_t act_bytes = 0;
    double   busy_us = 0;
    double   wait_us = 0;
    uint64_t failed = 0;
    uint64_t empty = 0;
    uint64_t host_skip = 0;     /* passes the HOST refused to post (no expert of that layer is in
                                 * the tail and the CPU arm claims nothing): the two kernel
                                 * boundaries of the mailbox pair are the whole armed-arm cost, so
                                 * a pass neither arm can serve must not launch them */
    uint64_t verify_bad = 0;
    double   max_pass_us = 0;       /* the slowest single mailbox (a first pass pays the module
                                     * load; if the max is also the mean, every pass is slow) */
    uint64_t slow_passes = 0;       /* mailboxes that took more than 1 ms */
    uint64_t tab_rebuilds = 0;      /* passes whose compact table had to be rewritten */
    /* Where a pass's time goes, with a sync after each stage (RADIANCE_GPU_TAIL_SPLIT=1): the
     * microbenchmark on this card measured a 3.25 us launch floor, so a pass that costs
     * milliseconds is one stage paying something the launches do not. Index: 0 ATTACH (the mailbox
     * read, the row map's checks and the staging pointers -- the protocol's own cost), 1 the host
     * gather, 2 the copies and their sync, 3 gate_up, 4 the quantiser, 5 down and its sync, 6
     * DETACH (the publish, measured in the worker). 0 and 6 are the fixed part the ladder is
     * priced on: a mailbox must fit inside one layer (~150 us here) to be free, so every
     * microsecond of attach/detach is a microsecond the rung loses. */
    double   split_us[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    /* THE WORKER'S HOST HALF, a pass (RADIANCE_GPU_TAIL_SPLIT=2, no extra syncs): 0 the mailbox
     * read and the row map's checks, 1 the compact expert space's resolution, 2 the host gather,
     * 3 the three launches and the bulk copy, 4 the one sync that waits for the tail card. The stage
     * table above measures the same pass with a sync after every stage and so pays the launch floor
     * (3.25 us) at each mark; this one pays nothing, and its five figures add up to the pass the
     * token feels -- `busy_us / layers`. They say which side a pass is spent on: the host enqueuing,
     * or the card computing what the host then waits for. */
    double   host_us[5] = { 0, 0, 0, 0, 0 };
    uint64_t max_T = 0;             /* the widest padded row count seen */
    uint64_t max_plane_row = 0;     /* the highest plane row the down GEMM stored into */
    uint64_t check_rows = 0;        /* rows the tail served while CHECK mode was on */
    /* The mirror's two sources (docs/GPU-TAIL.md, "the load line says which"): experts copied as
     * they are, and experts decoded into the row's form from the container. */
    uint64_t native_experts = 0;
    uint64_t relay_experts = 0;     /* laid out by the row's own hook into its kernel's form */
    uint64_t conv_experts = 0;
    uint64_t conv_refused = 0;      /* candidates a form refused, by name, at load */
};

struct GtState {
    /* The card. `dev` is the tail's device index, as --device numbers them; `home` is the rank's
     * own card, which the teardown rebinds the calling thread to. */
    int      rank = 0, dev = -1, home = -1;
    int      world = 1, wgp = 0;
    std::string name, arch;
    RadStream stream = nullptr;
    std::unique_ptr<Registry> reg;   /* share()d from the engine's, bound to `dev` */
    bool     check = false;
    bool     split = false;          /* RADIANCE_GPU_TAIL_SPLIT=1: sync and time every stage */
    bool     hostm = false;          /* RADIANCE_GPU_TAIL_SPLIT>=1: time the host half too. 1 pays a
                                      * sync at every stage mark, so its host figures are read for
                                      * SHAPE; 2 keeps the host marks and drops the stage table,
                                      * and its figures are the pass as the token pays it */
    int      ne_test = 0;            /* RADIANCE_GPU_TAIL_TEST_NE: pad the compact expert space to
                                      * this many entries (diagnostics: the row's launcher sizes its
                                      * grid as ceil(T/mt) + n_expert, so this measures that term) */
    /* The compact expert space, per layer, cached: the live experts in packed order and the padded
     * count the resident kernel was resolved at. The tables are rewritten only when it changes. */
    std::vector<std::vector<int32_t>> live_of;      /* [kCtMaxLayers] */
    std::vector<int32_t>              live_ne;      /* [kCtMaxLayers] */
    std::vector<int32_t>              live_geom;    /* [kCtMaxLayers] the padded expert count the
                                                    * resident compact row was resolved at, or -1 */
    int      verify = 0;             /* mailboxes left to read back (RADIANCE_GPU_TAIL_VERIFY) */

    /* The slab: one allocation, a uniform stride a slot (the wider class's footprint), one guard
     * slot after the last expert so a table entry that points at slot 0 can never read past the
     * allocation however the class shapes differ. */
    uint64_t slab = 0;
    int64_t  slab_bytes = 0;
    int      slots = 0;              /* experts mirrored */
    int64_t  stride = 0;             /* the widest layer's stride */
    std::vector<GtLayer> layers;     /* [kCtMaxLayers] */

    /* The rank's card's copy of the slot map (int32 per (layer, expert)), and the pinned mailbox. */
    uint64_t  slot_map = 0;
    GtBox*    box = nullptr;
    uint32_t* gdone = nullptr;       /* its own 64-byte line: the card publishes it at the end of
                                      * a pass (ct_tail_pub_k), the host only for the passes
                                      * that never reach the card (Nop) */
    bool      published = false;     /* this pass's done word was written by the card */
    GtCheck*  gchk = nullptr;        /* the merge's tail-arm check, read by gt_close */

    /* The tail card's per-pass buffers. One set, because the worker serves one mailbox at a time;
     * each is sized at open from the widest geometry the model declared. */
    int64_t  tmax = 0;               /* rows the buffers hold: kCtMaxSlots + top_k */
    int64_t  plane_rows = 0;         /* rows the merge's pinned plane holds at the widest pitch */
    /* The pass's staged prefix (GtPack, above): the codes, their scales, the compact offsets and
     * the sorted rows, packed back to back on the card exactly as they are in the pinned staging, so
     * a pass moves the whole thing in ONE copy. The bases inside it move with the pass's counts, so
     * they are recomputed per pass and never held here. Its capacity is the staging's `tab_off`. */
    uint64_t act   = 0;
    uint64_t egu   = 0;              /* [tmax][2*wmax] bf16  gate_up's output */
    uint64_t q_q   = 0;              /* [tmax][wmax]   i8    the gated quantiser's codes */
    uint64_t q_s   = 0;              /* [tmax][wmax/128] f32 */
    uint64_t y_out = 0;              /* [tmax][n_embd] bf16  down's output (CHECK / VERIFY mode) */

    /* Pinned host staging: the same packed prefix, then the pointer tables (verify's room after). */
    void*    stage = nullptr;
    int64_t  stage_bytes = 0;
    uint16_t* plane = nullptr;       /* the CPU arm's plane, shared: the merge copies one buffer */
    const CtBox* ctbox = nullptr;    /* the CPU arm's mailbox: the pass's activation rows live there */

    /* The kernel cache: one resolved row a distinct geometry (gate_up and down, and any layer whose
     * widths differ), so a model pays two selections rather than two a layer. GtKern is defined in
     * gputail.cpp because it holds a rad::Resolved, which this header does not drag in (cputail.hip
     * includes this header). */
    std::vector<std::unique_ptr<GtKern>> kerns;

    /* Where the tail's time went, by layer, and which experts were worth holding. `layer_pass` and
     * `layer_us` answer "which layers was the tail worth it for"; `expert_hits[layer * kCtMaxNe +
     * e]` counts the rows an expert ever had, which is the ranking the mirror would use next time
     * (0 for a mirrored expert the post never sent a row: a demoted one, or a wrong pick). */
    std::vector<uint32_t> layer_pass, expert_hits;
    std::vector<double>   layer_us;

    /* The declared program (the weight forms the refusal filter reads) and where the per-pass
     * pointer tables live inside the pinned staging. */
    const Program* prog = nullptr;
    /* The container, for the ONE reader that cannot use the pool's copy: a form the tail's row
     * cannot read is decoded from the container's own planes at load (core/runtime/gtconvert.h),
     * because the pool holds the rank card's kernel's relaid image of it, not the encoding's. */
    const RadFile* file = nullptr;
    int64_t        tab_off = 0;

    /* The worker. */
    std::thread thr;
    bool        started = false;
    bool        stop = false;
    bool        warned_ag = false;   /* the mailbox's scale group disagreed with the op's, once */
    uint32_t    last_seq = 0;
    uint64_t    last_log_ns = 0;
    uint32_t    fails_in_row = 0;    /* consecutive mailboxes that published nothing */
    GtStats     st;

    /* Out of line (gputail.cpp): it destroys the unique_ptrs above, whose types this header does not
     * complete. */
    /* The ladder read's own stream and pinned bounce, grown on demand and kept: one allocation a
     * model, not one a part (`gt_ladder_copy`). The stream is the read's OWN, because the worker
     * thread submits and syncs ITS stream for every mailbox pass -- syncing that one from the
     * staging thread is a race, and measured: it stalls a prefill instead of serving it. */
    RadStream lad_stream = nullptr;
    void*   lad_bounce = nullptr;
    int64_t lad_cap = 0;
    ~GtState();
};

/* ---- the reserve: what the tail takes, decided before the host pool is allocated ---------------
 *
 * THE WHOLE MEMORY TRADE IS THIS ONE DECISION. A tail that mirrors experts OUT of the pinned host
 * pool frees no RAM: the pool holds those bytes for the process's life. So the tail's set is
 * resolved BEFORE `--host-pool-mib` becomes an allocation (Engine::plan, core/engine_bringup.cpp),
 * the units it takes are marked `MoveUnit::tail`, the planner keeps them off this rank's card and
 * out of its pool (place/planner.cpp), and the pool is asked for exactly the bytes it will not
 * hold. gt_open then mirrors THAT set -- never a set of its own -- so the plan's promise and the
 * slab's contents cannot drift.
 *
 * Nothing here is measured at run time and nothing is adaptive: the capacity is the user's
 * `gpu-tail-budget-mib` (minus `gpu-tail-reserve-mib`, which is what stays with Xorg on a card that
 * also drives a desktop), and the ranking is the plan's own expert profile. The engine follows what
 * the user decided. */
struct GtReserveCfg {
    int     dev = -1;               /* the tail's HIP index for this rank, or -1 */
    /* The ladder rung this card is (gputail.h, "the reserve"): 1 for the first tail of the rank, 2
     * for the second. The claims it hands back carry it, so the plan and the mailbox agree about
     * which device holds what -- and the device map the post reads is written with it. */
    int     rung = 1;
    int64_t budget_mib = 0;         /* gpu-tail-budget-mib: the slab's ceiling; 0 = what fits */
    int64_t reserve_mib = 1024;     /* gpu-tail-reserve-mib: left on the card for everything else */
    int64_t max_experts = 0;        /* gpu-tail-max-experts: 0 = as many as fit */
    /* The rank's program, so a claim can be priced in the bytes the slab will charge for it. The
     * plan charges a tier the container's STORED footprint of a unit; the slab charges its own
     * stride for the expert (int8 codes and bf16 scales at the layer's geometry), and on a 4-bit row
     * the two differ by 2:1. Without this the reserve prices claims with the plan's number and
     * gt_open refuses the slab at every budget (GPU-TAIL-REPORT.md 5.9.6). Null keeps the plan's
     * number, which is what a caller that has no program (a unit test's synthetic plan) wants. */
    const Program* program = nullptr;
    /* ...and the kernel registry, because the slot's size is a function of the SOURCE a layer
     * resolves (gt_layer_geom -> gt_layer_source): a native mirror copies the stored planes, a
     * decoded one lands in the logical int8 form. Null prices the claims by the plan's own number. */
    class Registry* reg = nullptr;
};

/* WHAT THE TAIL CARD CAN HOLD, and the only place that arithmetic lives. Allocation-free: the
 * card's free VRAM, less what this process already committed to another tail of the same card,
 * less `gpu-tail-reserve-mib` (the desktop), less the mailbox's fixed buffers, capped by
 * `gpu-tail-budget-mib`. `bytes` is 0 with a `why` when the card gives nothing.
 *
 * THE PLAN ASKS THIS BEFORE IT PLACES A UNIT, so the expert plane's ceiling on the rank card is
 * net of what the tail holds (VramFacts::expert_tail, core/mem/vram_budget.cpp) -- the card's own
 * number, not a share of a pool. gt_reserve claims inside it and gt_open reads it again and
 * refuses a slab the plan made but the card no longer backs. */
struct GtCapacity {
    int     dev = -1;
    int64_t free = 0;        /* the card's free VRAM when it was read */
    int64_t committed = 0;   /* another tail's slab on this card */
    int64_t kept = 0;        /* gpu-tail-reserve-mib + the mailbox's fixed buffers */
    int64_t bytes = 0;       /* what is left for the slab; 0 = nothing */
    std::string why;         /* why `bytes` is 0; empty when it is not */
};
GtCapacity gt_capacity(const GtReserveCfg& cfg);

/* Which experts the tail takes, from the plan's units and the card's free VRAM (gt_capacity).
 * Allocation-free and free of any device state but that one reading; `claims` comes back ranked
 * (hottest first) and `slab_bytes` is the VRAM they will cost, guard slot included. An empty
 * `claims` with a `why` is the tail having nothing to take on this rank -- not an error. */
int gt_reserve(const Plan& plan, const GtReserveCfg& cfg,
               std::vector<TailClaim>* claims, int64_t* slab_bytes, std::string* why);

/* What gt_open needs from the engine. The plan carries the host-tier expert units (with the
 * container's popularity profile, which ranks the mirror) and the program carries the declared
 * geometry of every routed op; the pools are the mover's host pool ranges, exactly as ct_open
 * takes them, and `radiance_home` is where the tail card's tuning cache lives.
 *
 * Every field below `device` is one of the model's `gpu-tail*` keys (core/rad_core.h,
 * core/config.cpp): the tail is configured like the rest of the engine, in the fleet file, not by
 * the environment. The environment is left to the instruments — the split marks, the verify
 * read-back, the pad test, the idle poll and the forced-failure switches — which are diagnostics,
 * not deployment settings. */
struct GtOpen {
    const Plan*     plan = nullptr;
    /* The container, so a form the tail's row cannot read can be DECODED at mirror time (the
     * preference order is: a native row, then a decode with a stated error, then a named refusal).
     * The pool's copy of such a weight is the rank card's kernel's relaid image, which is nobody
     * else's form to decode, so this is the only correct source. */
    const RadFile*  file = nullptr;
    const char*     radiance_home = nullptr;
    /* The tail's HIP index for THIS rank, already resolved from `gpu-tail:`'s comma list by the
     * engine (gt_device_of, engine_bringup.cpp). -1: this rank does not arm a tail. */
    int             device = -1;
    /* This card's rung of the ladder, from the reserve that sized the pool net of it. It is what the
     * slot map published to the rank card is tagged with (tail_limits.h, tail_map_encode), so the
     * post can say which device holds an expert, not merely that some device does. */
    int             rung = 1;
    int64_t         budget_mib = 0;     /* gpu-tail-budget-mib: the slab's ceiling; 0 = what fits */
    int64_t         reserve_mib = 1024; /* gpu-tail-reserve-mib: left on the card for everything else */
    int64_t         max_experts = 0;    /* gpu-tail-max-experts: 0 fills the slab */
    bool            check = false;      /* gpu-tail-check: the mailbox's CHECK mode */
    /* THE SET TO MIRROR, from gt_reserve: the experts this rank's host pool no longer holds. Empty
     * means the plan reserved nothing for the tail, and the tail mirrors nothing. */
    const std::vector<TailClaim>* claim = nullptr;
    /* WHAT THE RESERVE SET ASIDE (gt_reserve's `slab_bytes`, kept by the engine): the bytes the
     * plan took out of the host pool for the claimed slots. Read again here as a ceiling the card
     * must still give (gt_capacity). A card that no longer backs it leaves every claimed expert
     * with no home at all, so the tail refuses to open rather than opening smaller than the plan
     * promised. 0 skips the check (a caller that only mirrors). */
    int64_t         slab_bytes = 0;
    const uint64_t* pool_lo = nullptr;
    const uint64_t* pool_hi = nullptr;
    int             n_pools = 0;
};

/* The state's destructor is out of line (gputail.cpp): it owns unique_ptrs whose types the header
 * does not complete, so every user of GtState must not need them. */

}  /* namespace rad */
