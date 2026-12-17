/* gputail.cpp -- the GPU tail's host half: Ctx::gt_open/gt_close and the worker that turns a mailbox
 * into three launches on the tail card. See gputail.h for what the tail is and docs/GPU-TAIL.md for
 * the design, the measurements and the counters.
 *
 * ---- the decisions this file is built on, and why ---------------------------------------------
 *
 * 1. The grouped GEMM is `moe_gemm_q`, and the tail presents its expert subset as a *partition*.
 *    The engine's routed GEMM takes `sorted_tok` and `expert_offset` over every expert of the rank
 *    and a weight table per class; libr2d maps a block of its upper-bound grid back to (expert, rows)
 *    by walking those offsets (r2d_moe.h, moe_tile_of) and gives an expert whose range is empty no
 *    tiles at all. So the tail hands it its own offsets -- a zero-length run for every expert it
 *    does not hold, the run's length for every expert it does -- and the kernel computes exactly the
 *    rows the tail owns. moe_tile_of reads the offsets as a monotone partition of [0, T) and forces
 *    the LAST expert's run to end at T, which is why the tail's row count has to be padded up to a
 *    multiple of top_k (gt_pad_rows) and why a non-held expert's entry can never be a hole in the
 *    middle.
 *
 * 2. `a_order` is "sorted" for BOTH projections. libr2d's row refuses "token" outright
 *    (libr2d/r2d_moe_gemm.hip: `else if (!strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED)`) -- it has
 *    no activation gather -- while the engine declares gate_up as "token", so libr2d never serves
 *    the rank's own gate_up. The tail therefore gathers its activation rows into (token, slot) order
 *    itself, on the host, into card-1 VRAM (one copy of n_rows rows rather than 32 blocks' worth of
 *    PCIe reads inside the GEMM), and both projections read a_order="sorted" with one row per tail
 *    row. It does NOT pass top_k=1 to dodge the divisibility rule: that value has no meaning here,
 *    and a parameter that means nothing is a footgun for the next person to touch the kernel.
 *
 * 3. The weight tables are the tail's own `void*[]` in card-1 VRAM. RAD_WTAB hands a kernel a device
 *    array of n pointers with stride[0] == 0 (abi/rad_runtime.h), and the entries are card-1 VAs,
 *    so card 0's tables cannot be reused: gt_open allocates one array per (layer, part) holding both
 *    parity classes, fills it once, and never touches it again. Entries for experts the tail does not
 *    hold point at slot 0's plane: moe_i8_seg_kernel computes the weight pointer unconditionally and
 *    reads it whenever the block's columns are live, so a null entry would fault. Every part's
 *    region inside a slot is sized by the WIDER parity class, so a class-1 read of a class-0 slot
 *    stays inside that slot, and the slab carries one guard slot after the last expert.
 *
 * 4. The Registry is `share()`d, never loaded twice. dlopen refcounts by path and a second load runs
 *    no initialisers, so `code_from == code_to` and the per-device filter silently stops filtering
 *    (core/plugin/loader.cpp). share() gives a new object over the same Set with its own
 *    code_device_ and its own selection table; set_code_device(tail) then filters the rows to the
 *    tail's architecture and load_tune() brings that card's own cache. What share() does NOT copy is
 *    the engine's device facts (loader.cpp:786-795), and a row constrained on a missing fact is
 *    never selected (registry.h:249-252) -- so the tail sets the facts it knows about its own card
 *    below, from that card's own properties.
 *
 * 5. The slab is allocated with the engine's owner CLEARED, so it is an ordinary allocation rather
 *    than a pageable one. `rad_dev_alloc` sends every device allocation of 2 MiB or more made on a
 *    thread working for an engine through the pager (core/device/dispatch.cpp), and a page-out of
 *    the tail's residents would copy gigabytes to host memory or discard them on a fleet transition
 *    -- the tail's whole point is that its bytes do not move. The cost is that the slab is not in the
 *    fleet's per-owner device bytes: with several models in one process, nothing else counts the
 *    tail's VRAM. That is why this file keeps its own process-wide ledger of what it has committed
 *    to which card (gt_claims below) and subtracts it from the next tail's budget.
 *
 * 6. The fixed buffers and the mailbox are allocated BEFORE the slab, and the slab's budget is what
 *    is left. They used to be outside the budget, which quietly overspent the reserve that keeps
 *    this box's desktop alive on the tail card.
 *
 * 7. The worker publishes `gdone` after the stream synchronises, and ONLY for a pass that either
 *    completed or had nothing to do. An error publishes nothing: ct_merge's watchdog then fires and
 *    the rank's card recomputes that layer's tail jobs itself, which is correct and slow -- see
 *    gputail.h's "what a failure does". gt_dispatch returns GtRc::Fail unless every step succeeded,
 *    so publishing on a failure is not a mistake a later edit can make by omission.
 *
 * ---- what it costs a layer ----------------------------------------------------------------
 *
 * Three launches and two small copies, whatever the number of experts (docs/GPU-TAIL.md):
 *   gate_up moe_gemm_q, gated_had_quant_i8g, down moe_gemm_q, plus the gathered activation
 *   (n_rows * n_embd bytes + scales) and the offsets/sorted pair (a few KiB).
 */
#include "ctx.h"
#include "cputail_state.h"
#include "gtconvert.h"
#include "gputail.h"
#include "rad_internal.h"

#include "device/device.h"
#include "format/encoding.h"   /* enc_name: the form an admission test was asked about */
#include "format/radfile.h"
#include "format/tunecache.h"
#include "place/planner.h"
#include "place/xstats.h"
#include "plugin/registry.h"
#include "wtab.h"

#if defined(__x86_64__)
#include <immintrin.h>   /* _mm_sfence, _mm_pause: x86 worker publish / spin */
#endif
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rad {

/* A resolved row plus the geometry it was resolved at and the scratch it asked for. Defined here
 * because it holds a rad::Resolved and gputail.h must stay includable from a HIP unit. */
struct GtKern {
    std::string key;                 /* the geometry as Geometry::str(), the cache key */
    Resolved    r;
    int64_t     scratch_bytes = 0;
    uint64_t    scratch = 0;         /* the tail card's */
};

namespace {

/* The host pool's ranges: more than the CPU arm's four would only matter to a model with more
 * pools than the mover hands out (Mover::pool_ranges is asked for at most kXpMaxPools). */
/* The host-pool ranges this tail accepts: the mailbox's own bound (tail_limits.h), not a second
 * larger number that the caller can never fill. */
constexpr int kGtMaxPools = kCtMaxPools;

/* ---- the process's claims on cards ------------------------------------------------------------
 *
 * Two independent things need one place. A tail index must not be any rank's HOME card (the review's
 * finding: `--tp 2` used to arm both ranks' tails on one card, and one rank's tail on its sibling's
 * home), and a card's free VRAM must be read net of what an earlier tail in this process already
 * committed to it. Neither is visible to a single Ctx, and both are process-wide by nature (the
 * ranks are separate Ctx objects in one process, opened in rank order by the bringup).
 *
 * Deliberately leaked: a worker thread may still be inside gt_close when static destructors run. */
struct GtClaims {
    std::mutex mu;
    std::map<int, int>     home;        /* card -> active compute-rank refcount */
    std::map<int, int>     tail;        /* card -> rank whose tail holds it */
    std::map<int, int64_t> committed;   /* card -> bytes this process's tails have taken */
};
GtClaims& gt_claims() {
    static GtClaims* c = new GtClaims();
    return *c;
}

static inline void gt_pause() {
#if defined(__x86_64__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

static inline void gt_sfence() {
#if defined(__x86_64__)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

/* The four parts of one expert of width `fc` in a model of width `n_embd`: codes and bf16 1x128
 * scales for each projection, as the container stores them and as ct_bind accepts them. This is the
 * FALLBACK: the declaration is authoritative where it can be read (gt_parts_decl), and every use of
 * this one is counted, because a container whose scale plane is not [rows][K/128] would otherwise
 * mirror nothing and say nothing. */
GtParts gt_parts(int64_t n_embd, int64_t fc) {
    GtParts p;
    p.gu  = p.gu_st  = 2 * fc * n_embd;
    p.gus = p.gus_st = 2 * fc * (n_embd / 128) * 2;
    p.dn  = p.dn_st  = n_embd * fc;
    p.dns = p.dns_st = n_embd * (fc / 128) * 2;
    return p;
}

/* THE FOUR PARTS OF ONE EXPERT, AS THE CONTAINER STORES THEM -- identified by POSITION, never by
 * dtype or shape. A unit's planes arrive in the op schema's order (codes, scales, codes, scales:
 * gputail.h's mirror operand), and a 4-bit container declares its scale plane at the CODES' own
 * shape -- blk.N.ffn_gate_up_exps.<e>.scale is [rows, n_embd] with 5,376 bytes stored, against the
 * codes' 1,638,912 -- so every dtype-or-shape test either finds the scales where it wants the codes
 * or finds nothing. Finding nothing is how this model was priced: the fallback formula filled in the
 * pure int8 form and charged a 4-bit expert twice its bytes (docs/GPU-TAIL.md, "the slab's slot").
 *
 * Only the STORED sizes are reported here; a mirror that copies them verbatim is what a native
 * source does. The decoded destination's sizes are the formula's (gt_parts), which is what the
 * CONVERT path lays its slot out with, because a codec's destination is not derivable from these
 * declarations. */
bool gt_part_weights(const Program& P, const MoveUnit& u, rad_weight out[4]) {
    int n = 0;
    for (rad_weight h : u.weights) {
        if (!h || (size_t)h >= P.weights.size()) continue;
        const WeightInfo& wi = P.weights[(size_t)h];
        /* A layout_tag is not a reason to skip: the 4-bit planes carry one BECAUSE the container's
         * stored form is not the row's operand layout, and their stored bytes are exactly what a
         * native mirror copies. Skipping them skipped every plane of a 4-bit model. */
        if (wi.decl.rank != 2) continue;
        if (n == 4) return false;                 /* a fifth plane is not the shape this reads */
        out[n++] = h;
    }
    return n == 4;
}

int64_t gt_part_bytes(const WeightInfo& wi) {
    return wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
}

bool gt_parts_decl(const Program& P, const MoveUnit& u, GtParts* out, int64_t* fc_out) {
    rad_weight h[4] = { 0, 0, 0, 0 };
    if (!gt_part_weights(P, u, h)) return false;
    const WeightInfo* w[4] = { &P.weights[(size_t)h[0]], &P.weights[(size_t)h[1]],
                               &P.weights[(size_t)h[2]], &P.weights[(size_t)h[3]] };
    GtParts p;
    p.gu_st  = gt_part_bytes(*w[0]);
    p.gus_st = gt_part_bytes(*w[1]);
    p.dn_st  = gt_part_bytes(*w[2]);
    p.dns_st = gt_part_bytes(*w[3]);
    if (p.gu_st <= 0 || p.gus_st <= 0 || p.dn_st <= 0 || p.dns_st <= 0) return false;
    *out = p;
    if (fc_out) *fc_out = w[2]->decl.shape[1];    /* down is [n_embd, fc] */
    return true;
}

bool gt_in_pool(uint64_t p, const uint64_t* lo, const uint64_t* hi, int n) {
    for (int i = 0; i < n; ++i)
        if (p >= lo[i] && p < hi[i]) return true;
    return false;
}

/* One candidate for the mirror: a routed expert of a host-pool unit, with the container's profile as
 * its rank. */
struct GtCand {
    int32_t layer = -1, expert = -1;
    float   share = 0.0f;
    int64_t bytes = 0;
};

/* One routed layer's declared geometry, as the program states it. Read from the two `moe_gemm_q` ops
 * the architecture declared rather than re-derived from the container: the tail must dispatch at
 * exactly the geometry the engine dispatches at, or its rows would be somebody else's arithmetic. */
struct GtGeom {
    bool    ok = false;
    int32_t layer = -1;
    int64_t n_reg = 0, top_k = 0, n_embd = 0;
    int64_t parts = 0;              /* gate_up's stacked parts (2 for a silu gate) */
    int64_t wq0 = 0, wq1 = 0;       /* the parity classes' expert widths */
    int64_t wmax = 0;               /* the wider class: the quantiser's n and the down's K */
    int64_t a_group = 128;
    int64_t qgroup = 128;           /* the down input's scale group */
    std::string dtype;              /* gate_up's */
    std::string dtype_dn;           /* the down projection's (the same form, declared apart) */
    int64_t N0 = 0, N1 = 0, K0 = 0, K1 = 0;                 /* gate_up's */
    int64_t DN0 = 0, DN1 = 0, DK0 = 0, DK1 = 0;             /* down's */
    /* The four part sizes by parity class, from the declarations where they can be read. */
    GtParts cls[2];
    bool    cls_decl[2] = { false, false };
    /* HOW THIS LAYER'S EXPERTS MIRROR (gt_layer_source). The slot's size is a function of it: a
     * native mirror copies the container's planes, a relay lays them into the row's own form at
     * mirror time, and both charge what the declarations state; a decoded one lands in the logical
     * int8 form and charges that. Unresolved (REFUSE) has no slot at all. */
    GtSrc   src = GT_SRC_REFUSE;
    /* A RELAY layer's four part forms, as the rows' hooks describe them (GtExpertSrc::pdt/psh):
     * the dtype and one entry's [rows, cols] the launch's table tensors carry. */
    uint32_t dt4[4] = { 0, 0, 0, 0 };
    int64_t  sh4[4][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
    int64_t  pb4[4] = { 0, 0, 0, 0 };
    bool     laid4[4] = { false, false, false, false };
};

/* The op whose declared weights are a run of expert planes: the first declared weight's rank-2
 * shape is one entry's [rows, cols]. */
bool gt_op_shape(const Program& P, const OpInfo& op, int64_t* rows, int64_t* cols,
                 std::string* dtype) {
    if (op.weights.empty()) return false;
    const rad_weight w = op.weights[0];
    if (!w || (size_t)w >= P.weights.size()) return false;
    const WeightInfo& wi = P.weights[(size_t)w];
    if (wi.decl.rank != 2) return false;
    *rows = wi.decl.shape[0];
    *cols = wi.decl.shape[1];
    if (dtype) {
        const char* dt = op.base.get_s("dtype");
        *dtype = dt ? dt : "";
    }
    return *rows > 0 && *cols > 0;
}

/* Reads one layer's geometry out of the two routed ops it declared. `gu` is the op with stacked
 * parts (the gated projection) and `dn` the other; the shape cross-check is what makes that
 * identification safe rather than a guess from a parameter's name. */
GtGeom gt_geom_of(const Program& P, const OpInfo& a, const OpInfo& b, int32_t layer) {
    GtGeom g;
    int64_t ra = 0, ca = 0, rb = 0, cb = 0;
    std::string da, db;
    if (!gt_op_shape(P, a, &ra, &ca, &da) || !gt_op_shape(P, b, &rb, &cb, &db)) return g;
    long long pa = 1, pb = 1;
    a.base.get_i("parts", &pa);
    b.base.get_i("parts", &pb);
    const OpInfo* gu = nullptr;
    const OpInfo* dn = nullptr;
    if (pa > pb) { gu = &a; dn = &b; } else if (pb > pa) { gu = &b; dn = &a; } else return g;
    const int64_t gr = (gu == &a) ? ra : rb, gc = (gu == &a) ? ca : cb;
    const int64_t dc = (dn == &a) ? ca : cb;
    /* gate_up is [parts * fc, n_embd], down is [n_embd, fc]: the hidden width is both the gate_up's
     * column count and the down's row count, and the expert width fc crosses the other way. */
    const int64_t dr = (dn == &a) ? ra : rb;
    if (gc <= 0 || dc <= 0 || gc != dr || gr != 2 * dc) return g;
    g.parts  = (gu == &a) ? pa : pb;
    g.n_embd = gc;
    long long N0 = 0, K0 = 0, N1 = 0, K1 = 0, DN1 = 0, DK1 = 0;
    if (!gu->base.get_i("N", &N0) || !gu->base.get_i("K", &K0)) return g;
    N1 = N0; K1 = K0;
    gu->base.get_i("N_odd", &N1);
    gu->base.get_i("K_odd", &K1);
    long long DN0 = 0, DK0 = 0;
    if (!dn->base.get_i("N", &DN0) || !dn->base.get_i("K", &DK0)) return g;
    DN1 = DN0;
    DK1 = DK0;
    dn->base.get_i("N_odd", &DN1);
    dn->base.get_i("K_odd", &DK1);
    long long n_reg = 0, top_k = 0;
    if (!gu->base.get_i("n_expert", &n_reg) || !gu->base.get_i("top_k", &top_k)) return g;
    long long ag = 128, qg = 128;
    gu->base.get_i("a_group", &ag);
    dn->base.get_i("a_group", &qg);
    if (g.parts <= 0 || N0 % g.parts || N1 % g.parts) return g;
    g.n_reg = n_reg;
    g.top_k = top_k;
    g.a_group = ag;
    g.qgroup  = qg;
    g.N0 = N0; g.N1 = N1; g.K0 = K0; g.K1 = K1;
    g.DN0 = DN0; g.DN1 = DN1; g.DK0 = DK0; g.DK1 = DK1;
    g.wq0 = g.N0 / g.parts;
    g.wq1 = g.N1 / g.parts;
    g.wmax = std::max(g.wq0, g.wq1);
    if (g.wq0 <= 0 || g.wq1 <= 0 || g.n_reg <= 0 || g.top_k <= 0) return g;
    /* THE TWO PARITY CLASSES MUST BE THE SAME WIDTH, and it is the compact space that requires it:
     * a pass renumbers its live experts as compact expert k served at class (k & 1), and the launch
     * reads N/N_odd from the FROZEN GEOMETRY, so an expert of the wider class placed at the
     * narrower one would compute the wrong columns -- silently, since both are valid integers. Equal
     * classes are the case in every model this tail serves (fc 512/512, 640/640, and 320/320 at
     * --tp 2); one that splits unevenly across the rank is not this tail's form and is refused here,
     * before anything is claimed for it. */
    if (g.wq0 != g.wq1) return g;
    /* The down projection's K is the expert width and its N the hidden width; the engine declares
     * them that way, and a declaration that says otherwise is not this tail's form. */
    if (DK0 != g.wq0 || DK1 != g.wq1 || DN0 != g.n_embd || DN1 != g.n_embd) return g;
    g.dtype = da;
    g.dtype_dn = (dn == &a) ? da : db;
    g.layer = layer;
    g.ok = true;
    return g;
}

/* gt_layer_geom resolves a layer's source through this, defined with the rest of the source
 * resolution below (it is the same call gt_open makes, which is the point). */
int gt_layer_source(const Program& P, Registry* reg, const Plan& plan,
                    const std::map<int32_t, int32_t>& unit_of, GtGeom* g);

/* ------------------------------------------------------------------ the slab's slot */
/* THE FOUR REGIONS OF ONE SLAB SLOT, and the only place that arithmetic lives: gate_up codes, their
 * scales, down codes, its scales, each 256-byte aligned, at the WIDER of the layer's two parity
 * classes so a table entry pointing at slot 0 can never read past its slot whatever the class.
 *
 * The size of each region is a function of the layer's SOURCE, not of its geometry: a native mirror
 * copies the container's own planes (`GtParts::*_st`), a decoded one lands in the logical int8 form
 * (`GtParts::gu/dn/...`). It used to be the logical form always, which on a 4-bit row allocated
 * twice the bytes the mirror writes -- half a 24 GiB slab empty, and the plan's 10,326 claims
 * refused because 5,161 slots fit (docs/GPU-TAIL.md, "the slab's slot"). */
void gt_slot_regions(const GtGeom& g, int64_t region[4], int64_t off4[4]) {
    gt_slot_of(g.cls[0], g.cls[1], g.cls[0], g.cls[1], g.src, region, off4);
}

/* One slot: the four regions laid out, plus the caller's guard. gt_open allocates by this and the
 * reserve (gt_reserve) prices a claim by it, so the bytes the plan takes out of the pool are the
 * bytes the card charges. */
int64_t gt_slot_bytes(const GtGeom& g, int64_t* off4) {
    int64_t region[4], off[4];
    gt_slot_regions(g, region, off);
    if (off4) std::memcpy(off4, off, sizeof off);
    return off[3] + region[3];
}

/* ONE LAYER, AS BOTH CALLERS MUST SEE IT.
 *
 * The reserve (gt_reserve) prices a claim from this and gt_open lays the slab out from it, and they
 * must agree exactly: the reserve takes a claimed expert's bytes OUT of the host pool before that
 * pool is allocated, so a layer the reserve accepts and the open then refuses leaves its experts
 * with no address anywhere -- which gt_open can only answer by refusing to arm, and bringup by
 * refusing to start. They did not agree: the reserve looked for ANY preceding gated quantiser at
 * the layer's wider class while the open took the NEAREST one, and the open also applied the
 * mailbox's width bounds and the four-class refusal, which the reserve did not. This is the one
 * scan now, and both read it.
 *
 * Everything here is a statement about the DECLARATIONS (ops, weights, the plan's units) and the
 * row the launch would use; nothing is allocated. `why` carries the sentence a refusal logs. */
struct GtQuantDecl {
    int32_t     index = -1;
    long long   n = 0, group = 0;
    std::string act, dtype;
};

struct GtLayerDecl {
    GtGeom        g;
    const OpInfo* gu = nullptr;                 /* the gate_up (parts > 1) */
    const OpInfo* dn = nullptr;                 /* the down (parts == 1) */
    GtQuantDecl   q;                            /* the gated quantiser the tail runs for it */
    /* Every plan unit of this layer's experts: what gt_open looks a claimed expert up in. */
    std::map<int32_t, int32_t> unit_of;
};

bool gt_layer_decl(const Program& P, Registry* reg, const Plan& plan, int32_t layer, GtLayerDecl* out,
                   std::string* why) {
    auto refuse = [&](const char* fmt_s, auto... args) {
        if (why) *why = fmt(fmt_s, args...);
        return false;
    };
    if (layer < 0 || layer >= kCtMaxLayers) return refuse("layer %d is past kCtMaxLayers", layer);
    /* The layer's routed ops, by the layer their first weight declares, and whether any of them is
     * the four-class form (which is a different launch, not a variant this tail can serve). */
    const OpInfo* pair[2] = { nullptr, nullptr };
    int n = 0;
    bool four = false;
    for (const OpInfo& op : P.ops) {
        if (op.weights.empty()) continue;
        const size_t w = (size_t)op.weights[0];
        if (w >= P.weights.size() || P.weights[w].decl.group.layer != layer) continue;
        if (op.op == "moe_gemm_q_mod4") four = true;
        if (op.op != "moe_gemm_q") continue;
        if (n == 2) return refuse("layer %d declares a third moe_gemm_q, not the pair", layer);
        pair[n++] = &op;
    }
    if (four)
        return refuse("layer %d's routed GEMM is declared over four classes (moe_gemm_q_mod4) and "
                      "the tail serves the two-class form", layer);
    if (n != 2) return refuse("layer %d declares %d two-class moe_gemm_q op(s), not the pair", layer, n);
    GtGeom g = gt_geom_of(P, *pair[0], *pair[1], layer);
    if (!g.ok)
        return refuse("layer %d's routed pair is not a gated expert projection this tail can read "
                      "(gate_up [parts * ff, n_embd] against down [n_embd, ff], with both parity "
                      "classes the same width)", layer);
    const OpInfo* gu = nullptr;
    const OpInfo* dn = nullptr;
    for (const OpInfo* o : pair) {
        long long parts = 1;
        o->base.get_i("parts", &parts);
        if (parts > 1) gu = o;
        else dn = o;
    }
    if (!gu || !dn) return refuse("layer %d's pair does not declare one gated and one plain part", layer);
    /* The quantiser it runs: the NEAREST preceding gated_had_quant_i8g whose n is the layer's wider
     * class. A real model declares this op for its attention gates, its shared expert and its routed
     * experts (81 times in qwen4), and they differ in `n` by construction; the routed layer's own is
     * declared inside the routed block immediately before the down op. */
    GtQuantDecl q;
    for (const OpInfo& op : P.ops) {
        if (op.index >= dn->index) break;
        /* NOT A BREAK on anything else: the registry interleaves other ops between the routed
         * block's quantiser and its down op, so scanning must skip them and keep going. (Breaking
         * on the first non-quantiser refused all 40 layers of qwen4 -- caught by the live CHECK row,
         * not by the suite.) */
        if (op.op != "gated_had_quant_i8g") continue;
        long long qn = 0;
        if (!op.base.get_i("n", &qn) || qn <= 0) continue;
        if (qn != g.wmax) continue;
        long long grp = 0;
        op.base.get_i("group", &grp);
        if (grp <= 0) continue;
        const char* a = op.base.get_s("act");
        const char* d = op.base.get_s("dtype");
        q.index = op.index;
        q.n = qn;
        q.group = grp;
        q.act = a ? a : "";
        q.dtype = d ? d : "";
    }
    if (q.index < 0)
        return refuse("layer %d declares no gated_had_quant_i8g at its wider class's width (%lld, "
                      "its classes being %lld/%lld) before its down op", layer, (long long)g.wmax,
                      (long long)g.wq0, (long long)g.wq1);
    /* Refuse layers whose gather reads the inverse scatter map (`moe_gather_inv`): ct_post
     * permutes `sorted` without updating `inv`, matching ct_ok's `!gather_inv` guard. */
    for (size_t oi = (size_t)dn->index + 1; oi < P.ops.size(); ++oi) {
        const std::string& nm = P.ops[oi].op;
        if (nm == "moe_gather_inv")
            return refuse("layer %d uses moe_gather_inv, which is incompatible with ct_post", layer);
        if (nm == "moe_gather" || nm == "moe_gemm_q" || nm == "moe_gemm_q_gated") break;
    }
    /* THE MAILBOX'S AND QUANTISER'S BOUNDS (tail_limits.h): ct_post refuses a layer outside them,
     * and gt_open requires silu/sigmoid over bf16 with group 128 or 256. Checked here so gt_reserve
     * and gt_open agree on every layer. */
    if (g.n_reg > kCtMaxNe || g.n_embd > kCtMaxEmbd || g.n_embd % 128 ||
        g.wq0 % 128 || g.wq1 % 128 || g.wq0 > kCtMaxFf || g.wq1 > kCtMaxFf ||
        g.n_embd > kCtFbEmbd || g.wmax > kCtFbFf ||
        (g.a_group != 128 && g.a_group != 256) || g.n_embd % g.a_group ||
        (q.group != 128 && q.group != 256) || g.wmax % q.group ||
        !(q.act == "silu" || q.act == "sigmoid") || q.dtype != "bf16")
        return refuse("layer %d is outside the mailbox the tail posts on (n_reg %lld, n_embd %lld, "
                      "ff %lld/%lld, a_group %lld, quantiser '%s' %s group %lld)",
                      layer, (long long)g.n_reg, (long long)g.n_embd, (long long)g.wq0,
                      (long long)g.wq1, (long long)g.a_group, q.act.c_str(), q.dtype.c_str(),
                      (long long)q.group);
    /* The plan's units: every expert of the layer is looked up by gt_open, while the per-class part
     * sizes come from the units a strategy may move (a preplaced or per-token one is not a mirror
     * candidate whatever the tail does). */
    std::map<int32_t, int32_t> unit_of;
    for (size_t ui = 0; ui < plan.units.size(); ++ui) {
        const MoveUnit& mu = plan.units[ui];
        if (mu.layer != layer || mu.expert < 0) continue;
        unit_of.emplace(mu.expert, (int32_t)ui);
        if (mu.access != RAD_ACCESS_CONDITIONAL || mu.preplaced()) continue;
        const int cls = (int)(mu.expert & 1);
        GtParts p;
        int64_t fc = 0;
        if (!gt_parts_decl(P, mu, &p, &fc)) continue;
        /* Stored: what a native mirror copies. Decoded: the formula at this unit's own fc, which is
         * the form a codec's destination takes for the encodings this engine ships. */
        const GtParts dec = gt_parts(g.n_embd, fc);
        g.cls[cls].gu_st  = std::max(g.cls[cls].gu_st,  p.gu_st);
        g.cls[cls].gus_st = std::max(g.cls[cls].gus_st, p.gus_st);
        g.cls[cls].dn_st  = std::max(g.cls[cls].dn_st,  p.dn_st);
        g.cls[cls].dns_st = std::max(g.cls[cls].dns_st, p.dns_st);
        g.cls[cls].gu  = std::max(g.cls[cls].gu,  dec.gu);
        g.cls[cls].gus = std::max(g.cls[cls].gus, dec.gus);
        g.cls[cls].dn  = std::max(g.cls[cls].dn,  dec.dn);
        g.cls[cls].dns = std::max(g.cls[cls].dns, dec.dns);
        g.cls_decl[cls] = true;
    }
    for (int cls = 0; cls < 2; ++cls)
        if (!g.cls_decl[cls]) g.cls[cls] = gt_parts(g.n_embd, cls ? g.wq1 : g.wq0);
    /* The source decides what a slot costs, and it is resolved through the row the launch would use
     * (gt_layer_source -> gt_expert_source). A layer no row reads is not a candidate at all. */
    g.src = (GtSrc)gt_layer_source(P, reg, plan, unit_of, &g);
    if (g.src == GT_SRC_REFUSE)
        return refuse("layer %d's experts are not a form any moe_gemm_q row reads", layer);
    if (gt_slot_bytes(g, nullptr) <= 0)
        return refuse("layer %d's expert has no slot at its geometry", layer);
    if (out) {
        out->g = g;
        out->gu = gu;
        out->dn = dn;
        out->q = q;
        out->unit_of = std::move(unit_of);
    }
    return true;
}

/* ------------------------------------------------------------------ operands */

RadTensor gt_t1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}

RadTensor gt_t2(void* p, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1;
    return t;
}

/* A RAD_WTAB operand: `n` entries, `data` a device array of `void*`, the expert axis at stride 0
 * (abi/rad_runtime.h -- the zero leading stride is the marker that the axis is indexed through the
 * table), and one entry's own [rows, cols] with a packed row pitch. */
RadTensor gt_wtab(void* p, uint32_t dt, int64_t n, int64_t rows, int64_t cols) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 3;
    t.shape[0] = n; t.shape[1] = rows; t.shape[2] = cols;
    t.stride[0] = 0; t.stride[1] = cols; t.stride[2] = 1;
    return t;
}

/* A weight table's dtype and one entry's [rows, cols]: the row's own when the layer is a relay (the
 * hook's word, which is what the kernel's launcher checks against), the projection's declared
 * geometry otherwise. `k` is the part's index in (gu codes, gu scales, dn codes, dn scales). */
uint32_t gt_tab_dt(const GtLayer& L, int k, uint32_t dflt) {
    return L.laid4[k] && L.dt4[k] ? L.dt4[k] : dflt;
}

void gt_tab_shape(const GtLayer& L, int k, int64_t rows, int64_t cols, int64_t* out_rows,
                  int64_t* out_cols) {
    if (L.laid4[k] && L.sh4[k][0] > 0) {
        *out_rows = L.sh4[k][0];
        *out_cols = L.sh4[k][1] > 0 ? L.sh4[k][1] : 1;
        return;
    }
    *out_rows = rows;
    *out_cols = cols;
}

int gt_launch(const GtKern& k, RadTensor* t, int n_t, RadStream s, int rank, int world, int wgp) {
    if (!k.r.row || !k.r.row->info || !k.r.row->info->launch) return RAD_E_STATE;
    RadArgs a{};
    a.t = t;
    a.n_t = n_t;
    a.p = k.r.geom.params();
    a.n_p = k.r.geom.n_params();
    a.scratch = (void*)(uintptr_t)k.scratch;
    a.scratch_bytes = k.scratch_bytes;
    a.instance = k.r.instance;
    a.rank = rank;
    a.world_size = world;
    a.kv_used_max_h = -1;
    a.wgp_count = wgp;
    return k.r.row->info->launch(&a, s);
}

/* ------------------------------------------------------------------ selecting a row

 * The engine's admission test for a weight, as a selection filter. A device row with NO layout hook
 * reads the weight's selected plane(s) as stored, and a weight whose selection is more than one plane
 * (a trellis form, a grouped codebook) is then MISREAD, silently, at full speed: the decoded codes
 * are somebody else's bytes. `r2d_moe_gemm_q_i8` has no layout hook and constrains
 * `dtype: i8a8h i8a8`, which is exactly the string an IQR trellis expert declares
 * (arch/common/rad_block_moe_q.h:1322-1324 warns about this), so the constraint alone does not keep a
 * trellis expert out.
 *
 * So every resolve the tail performs passes this filter, exactly as the engine's own band resolution
 * does (core/build/rad_builder.cpp:608-621), and the refusal that comes back is what the tail logs:
 * a named reason instead of a launch that computes garbage. Costs one pass over the op's declared
 * weights per candidate row, at load, and nothing at decode. */
Registry::RowFilter gt_weight_filter(const Program& P, const OpInfo& oi) {
    return [&P, &oi](const KernelRow& r, const Geometry& g) -> std::string {
        const RadKernelInfo* ki = r.info;
        if (!ki) return std::string();
        for (size_t wi = 0; wi < oi.weights.size(); ++wi) {
            const rad_weight h = oi.weights[wi];
            if (!h || (size_t)h >= P.weights.size()) continue;
            const WeightInfo& w = P.weights[(size_t)h];
            const int operand = (wi < oi.weight_opd.size() && oi.weight_opd[wi] >= 0)
                                    ? (int)oi.weight_opd[wi]
                                    : (int)wi;
            RadTensor t[RAD_ENC_MAX_PLANES];
            weight_planes(w, t);
            std::string why = weight_refusal(ki, g, operand, w.enc, w.sel, t, w.n_sel, w.name);
            if (!why.empty()) return why;
        }
        return std::string();
    };
}

/* WHAT AN ADMISSION TEST WAS ASKED ABOUT, as a string: the encoding of every weight a row filter
 * judges, in the op's own order.
 *
 * The kernel cache below is keyed by the question a row answered, and the geometry is only half of
 * it. Two routed layers can share a geometry to the byte and store their experts differently -- a
 * trellis and a codebook both DECLARE `i8a8h`, because the declaration says what the layer computes
 * in, not how the bytes are stored (gtconvert.h, property 4) -- and a cache keyed on the geometry
 * alone then hands the second layer the row selected for the first, whose filter is never asked.
 * That row may refuse the second layer's planes, and the launch would read them anyway. */
std::string gt_form_key(const Program& P, const OpInfo& oi) {
    std::string s;
    for (rad_weight h : oi.weights) {
        if (!h || (size_t)h >= P.weights.size()) continue;
        const WeightInfo& w = P.weights[(size_t)h];
        s += enc_name(w.enc);
        s += '|';
    }
    return s;
}

/* One row's hook, one weight's plane: defined with the form question below (gt_proj_form), declared
 * here because the mirror's per-expert check asks the same question. */
static int gt_plane_layout(const RadKernelInfo* ki, const Geometry& g, int operand,
                           const WeightInfo& w, RadLayout* L);

/* What the row that WILL run says about one particular expert plane, asked per mirrored expert (a
 * layer's experts can in principle differ in form). The answer the mirror needs is not "can it read
 * it" but WHICH way: `RAD_OK` means the row lays the plane out into its own form and the mirror has
 * to run that hook itself; `RAD_E_UNSUPPORTED` (or no hook) means it reads the plane where it lies,
 * so the mirror is a copy. Anything else is a refusal. */
int gt_row_form(const GtKern& k, const WeightInfo& w, int operand, RadLayout* L) {
    if (!k.r.row || !k.r.row->info) return RAD_E_STATE;
    return gt_plane_layout(k.r.row->info, k.r.geom, operand, w, L);
}

/* Defined below gt_dispatch (it holds the registry's selection path), declared here because the
 * compact expert space resolves a row of its own mid-pass, from the cached kernel set. */
int gt_kern(GtState& x, std::string_view op, const Geometry& g, std::string_view form,
            const Registry::RowFilter* accept, int32_t* out, bool quiet = false);

/* ------------------------------------------------------------------ the mirror's source

 * An expert is mirrored from one of two places, and which one is not a preference:
 *
 *   the POOL   the weight is stored as the container has it (its row reads it unaltered) AND the
 *              plan left it in the host pool, so the slab's copy is a byte copy of the pool's slot;
 *   the CONTAINER  the weight's row RELAID it at load into a private form (a trellis's states, a
 *              codebook's codes), and that image is nobody else's form to read. Such an expert is
 *              decoded from the encoding's own planes -- once, at load, host-side -- into the int8
 *              form the tail's row computes (core/runtime/gtconvert.h).
 *
 * There is a THIRD case, and it is the container again: an expert the plan took OUT OF THE POOL for
 * this tail (MoveUnit::tail, Tier::SSD, whose file_direct says the container holds it exactly as
 * its kernel reads it) has no pool copy at all, so its native form comes from the container's
 * planes too. The pool is therefore no longer where a tail candidate comes from -- the candidates
 * are the plan's claims (GtOpen::claim) -- and a part with no pool address is a source to be looked
 * up, not a refusal.
 *
 * The order is the one docs/GPU-TAIL.md states: a native row, then a decode with a stated error,
 * then a named refusal. Never a guess. */

/* Which of a unit's declared weights is which projection, by the layer's own geometry: gate_up is
 * [parts * fc, n_embd], down is [n_embd, fc]. Shape, not name and not dtype, because a form's
 * dtype is exactly what the tail cannot trust (an IQR trellis declares the same `i8a8h` string an
 * int8 expert does). */
struct GtProj {
    rad_weight   w = 0;
    int64_t      rows = 0, cols = 0;
};

bool gt_proj_of(const Program& P, const MoveUnit& u, int64_t n_embd, int64_t fc, int64_t parts,
                GtProj* gu, GtProj* dn) {
    *gu = GtProj{};
    *dn = GtProj{};
    for (rad_weight w : u.weights) {
        if (!w || (size_t)w >= P.weights.size()) continue;
        const WeightInfo& wi = P.weights[(size_t)w];
        if (wi.decl.rank != 2) continue;
        const int64_t r = wi.decl.shape[0], c = wi.decl.shape[1];
        if (r == parts * fc && c == n_embd && !gu->w) { gu->w = w; gu->rows = r; gu->cols = c; }
        else if (r == n_embd && c == fc && !dn->w)    { dn->w = w; dn->rows = r; dn->cols = c; }
    }
    return gu->w && dn->w;
}

/* The encoding's planes, as the container holds them: the decode's only correct source for a
 * weight whose pool image is a relaid form. Null planes are legal here -- `gt_convert_can` already
 * proved which planes the row reads -- but a plane the decode does read and this cannot find is a
 * refusal, not a null dereference. */
bool gt_conv_planes(const RadFile* file, const WeightInfo& wi, const void** plane, int n,
                    std::string* why) {
    const RadFileEntry* fe = file ? file->find(wi.source) : nullptr;
    if (!fe) { *why = "the weight is not in the container any more"; return false; }
    const RadEncoding& enc = file->encoding(*fe);
    if (enc.n_planes != n || n > RAD_ENC_MAX_PLANES) {
        *why = "the container's entry declares " + std::to_string(enc.n_planes) +
               " planes and the declaration carries " + std::to_string(n);
        return false;
    }
    for (int i = 0; i < n; ++i) plane[i] = file->data(file->plane(*fe, i));
    return true;
}

/* One projection's verdict, with the row when it decodes. A weight whose pool image is the
 * container's bytes AND already the row's form is GT_CONV_NATIVE; everything else is asked. */
GtConvVerdict gt_verdict(const Program& P, const MoveUnit& u, const GtProj& p, const GtCodec** row,
                         std::string* why) {
    if (!p.w || (size_t)p.w >= P.weights.size()) { *why = "no projection of that shape"; return GT_CONV_NONE; }
    const WeightInfo& wi = P.weights[(size_t)p.w];
    return gt_convert_can(&wi.enc, p.rows, p.cols, row, why);
}

/* The destination form's dtype word: int8 codes, an `a8` activation with one f32 scale a `a_group`,
 * and the 128-wide rotation (`h`) the tail's own gated quantiser applies. A layer whose slab is a
 * DECODED copy is asked for a row at THIS string, not at the container's ('w4nl64a8i8h' is a
 * codebook's, and no int8 row answers it). */
constexpr const char* kGtDestDtype = "i8a8h";

/* The DESTINATION's admission test: a row that will read the slab's DECODED bytes is asked about
 * the destination encoding (int8 codes, bf16 scales one a 128 columns), NOT about the container's
 * form. The distinction is the whole point: `weight_refusal` judges the planes a weight SELECTS,
 * and after a decode the card reads plain int8 and bf16 -- asking about the container's trellis
 * refuses the only row that can compute the slab (measured: "no moe_gemm_q row that can read this
 * model's routed gate_up experts", on a model whose every expert was decodable).
 *
 * FOUR admissions, not two, because the slab is four WEIGHTS, not two (the tail copies the codes
 * and the scales of each projection apart, exactly as the declaration has them): each is a
 * single-plane selection, which is what a row with no layout hook may read. `rows`/`cols` are the
 * projection's own geometry, and the scale plane is rows x cols/128 -- one bf16 a 128 columns of K,
 * r2d_moe_gemm_q_i8's `group`. */
Registry::RowFilter gt_dest_filter(int64_t rows, int64_t cols) {
    return [rows, cols](const KernelRow& r, const Geometry& g) -> std::string {
        const RadKernelInfo* ki = r.info;
        if (!ki) return std::string();
        const int64_t nsc = cols / 128;
        struct One { uint32_t dt; int64_t r, c; const char* what; };
        const One parts[2] = { { (uint32_t)RAD_I8, rows, cols, "the decoded codes" },
                               { (uint32_t)RAD_BF16, rows, nsc, "the decoded scales" } };
        for (int k = 0; k < 2; ++k) {
            RadEncoding enc = rad_enc_plain(parts[k].dt);
            RadTensor t[1];
            t[0] = RadTensor{};
            t[0].dtype = parts[k].dt;
            t[0].rank = 2;
            t[0].shape[0] = parts[k].r;
            t[0].shape[1] = parts[k].c;
            t[0].stride[0] = parts[k].c;
            t[0].stride[1] = 1;
            const int32_t sel[1] = { 0 };
            std::string why = weight_refusal(ki, g, k, enc, sel, t, 1, parts[k].what);
            if (!why.empty()) return why;
        }
        return std::string();
    };
}

/* Which of the two sources a layer's experts come from -- see gputail.h's GtSrc for the order. */

/* The layer's declared numbers in the predicate's own shape. One adapter, so the two callers
 * cannot hand it different fields of the same geometry. */
GtExpertGeom gt_expert_geom(const GtGeom& g, int64_t fc) {
    GtExpertGeom e;
    e.n_embd = g.n_embd;
    e.fc = fc;
    e.parts = g.parts;
    e.n_reg = g.n_reg;
    e.top_k = g.top_k;
    e.a_group = g.a_group;
    e.qgroup = g.qgroup;
    e.dtype_gu = g.dtype.c_str();
    e.dtype_dn = g.dtype_dn.c_str();
    return e;
}

/* Does a row of `moe_gemm_q` read THIS weight's own planes at THIS geometry? The question
 * gt_weight_filter asks for an op's whole weight list, asked for one weight: every candidate row
 * the geometry admits is put through its layout hook, and the weight is native to the tail if any
 * of them accepts it. That is the tail's own admission test -- the one the launch will run -- so a
 * form is called readable only when a row that would actually be selected says so. */
/* THE OPERAND A moe_gemm_q SCHEMA GIVES A WEIGHT: the even class's table at 2 and its scales at 3,
 * the odd class's at 6 and 7 (abi/rad_op_schemas.h, kRadSo_167). A row's layout hook indexes its
 * geometry by those numbers -- r4d's IQR and w4 MoE hooks take 2/3 as a class's weight and answer
 * 6/7 with N_odd/K_odd substituted (kernelcommon/rad_iqr_layout.h, moe_params) -- so a question
 * asked at any other operand is a question about an operand the row does not own, and the only row
 * that answers it is one with no hook at all.
 *
 * That was the tail's admission test until 5.9.7: it asked operand 0, which no moe_gemm_q row
 * declares for a weight, so every row that walks a weight's planes refused -- and the slab was
 * priced in the decoded int8 form even for a container the second card can read as it lies. */
static int gt_moe_operand(int cls, int part) { return (cls ? 6 : 2) + (part & 1); }

/* What ONE projection's planes become on the tail card, as the row that will read them states it:
 *
 *   NATIVE  the row reads the planes where they lie (`RAD_E_UNSUPPORTED` from its hook, or no hook
 *           at all): the mirror is a byte copy, and the slot costs the plane's own bytes.
 *   RELAY   the row wants the kernel's own arrangement (`RAD_OK`): the hook's `relayout` produces it
 *           at mirror time, into the slot, and the slot costs the hook's `bytes`.
 *   REFUSE  no row of moe_gemm_q reads the encoding at this geometry: the caller decodes instead.
 *
 * `Lc`/`Ls` are the codes' and the scales' described forms -- the launch's table tensors carry their
 * dtype and shape, which for a relay are the kernel's own words and not the container's. */
struct GtProjForm {
    GtSrc       src = GT_SRC_REFUSE;
    Resolved    row{};              /* the row that will read these planes */
    int         operand = 2;        /* the schema operand the class's codes are declared at */
    bool        laid = false;
    RadLayout   Lc{}, Ls{};
    int64_t     bytes_c = 0, bytes_s = 0;
    std::string why;
};

/* One hook's answer for one plane of one weight: `weight_refusal` folds "reads it as stored" and
 * "lays it out" into the same empty string, and the mirror has to know which. */
static int gt_plane_layout(const RadKernelInfo* ki, const Geometry& g, int operand,
                           const WeightInfo& w, RadLayout* L) {
    if (!ki || !ki->layout) return RAD_E_UNSUPPORTED;
    RadTensor planes[RAD_ENC_MAX_PLANES];
    weight_planes(w, planes);
    RadLayout out{};
    const int st = ki->layout(g.params(), g.n_params(), operand, &w.enc, w.sel, planes, w.n_sel, &out);
    if (st == RAD_OK && L) *L = out;
    return st;
}

static GtProjForm gt_proj_form(const Program& P, Registry* reg, rad_weight hw, rad_weight hs,
                               const Geometry& geom, int cls) {
    GtProjForm f;
    if (!reg || !hw || (size_t)hw >= P.weights.size()) { f.why = "the projection is not declared"; return f; }
    const WeightInfo& w = P.weights[(size_t)hw];
    if (!w.enc_known) { f.why = "the projection's encoding was not declared"; return f; }
    /* A CLASS IS TWO OPERANDS: its codes at 2 and its scales at 3, and they are two declared
     * weights (a trellis's scale operand is `scale,scale.col`, not one plane). The hook is asked
     * about the weight that operand will actually carry. */
    const WeightInfo& ws = (hs && (size_t)hs < P.weights.size()) ? P.weights[(size_t)hs] : w;
    f.operand = gt_moe_operand(cls, 0);
    RadTensor planes[RAD_ENC_MAX_PLANES], splanes[RAD_ENC_MAX_PLANES];
    weight_planes(w, planes);
    weight_planes(ws, splanes);
    /* Both of a projection's planes, then: a row that can join the codes and not the scales cannot
     * serve the launch, whatever it says about the codes. */
    const Registry::RowFilter accept = [&](const KernelRow& r, const Geometry& gg) {
        std::string why = weight_refusal(r.info, gg, f.operand, w.enc, w.sel, planes, w.n_sel, w.name);
        if (!why.empty()) return why;
        why = weight_refusal(r.info, gg, f.operand + 1, ws.enc, ws.sel, splanes, ws.n_sel, ws.name);
        return why;
    };
    SelectionTrace tr;
    f.row = reg->resolve("moe_gemm_q", geom, RAD_DOMAIN_DEVICE, &tr, &accept);
    if (!f.row.row) {
        f.why = tr.reason.empty() ? "no moe_gemm_q row answers" : tr.reason;
        return f;
    }
    const int stc = gt_plane_layout(f.row.row->info, geom, f.operand, w, &f.Lc);
    const int sts = gt_plane_layout(f.row.row->info, geom, f.operand + 1, ws, &f.Ls);
    if (stc == RAD_OK && sts == RAD_OK) {
        f.src = GT_SRC_RELAY;
        f.laid = true;
        f.bytes_c = f.Lc.bytes;
        f.bytes_s = f.Ls.bytes;
        return f;
    }
    if (stc == RAD_E_UNSUPPORTED && sts == RAD_E_UNSUPPORTED) {
        f.src = GT_SRC_NATIVE;
        return f;
    }
    f.why = "the row reads one of its planes and lays out the other";
    return f;
}


/* The two geometries the dispatch will freeze, built here so the question is asked at the numbers
 * the launch reads: `M` is the tail's own upper bound (kCtMaxKernM, where the routed rows' stripe
 * arm wins), `a_order` is the order the tail gathers in -- `sorted`, because the mailbox hands the
 * kernel a run list, not the architecture's `token` -- and the classes are the layer's declared
 * widths. */
static Geometry gt_make_gu_geom(int64_t N0, int64_t N1, int64_t n_embd, int64_t n_expert,
                                int64_t top_k, int64_t parts, int64_t a_group,
                                std::string_view dtype, std::string_view a_order = "sorted") {
    Geometry gg;
    gg.set_i("M", kCtMaxKernM);
    gg.set_i("N", N0);
    gg.set_i("K", n_embd);
    gg.set_i("n_expert", n_expert);
    gg.set_i("top_k", top_k);
    gg.set_i("group", 128);
    gg.set_s("a_order", a_order);
    gg.set_s("dtype", dtype);
    gg.set_i("N_odd", N1);
    gg.set_i("K_odd", n_embd);
    gg.set_i("parts", parts);
    gg.set_i("a_group", a_group);
    return gg;
}

static Geometry gt_make_dn_geom(int64_t n_embd, int64_t K0, int64_t K1, int64_t n_expert,
                                int64_t top_k, int64_t qgroup, std::string_view dtype) {
    Geometry gd;
    gd.set_i("M", kCtMaxKernM);
    gd.set_i("N", n_embd);
    gd.set_i("K", K0);
    gd.set_i("n_expert", n_expert);
    gd.set_i("top_k", top_k);
    gd.set_i("group", 128);
    gd.set_s("a_order", "sorted");
    gd.set_s("dtype", dtype);
    gd.set_i("N_odd", n_embd);
    gd.set_i("K_odd", K1);
    gd.set_i("parts", 1);
    gd.set_i("a_group", qgroup);
    return gd;
}

static Geometry gt_gu_geometry(const GtExpertGeom& g) {
    return gt_make_gu_geom(g.parts * g.fc, g.parts * g.fc, g.n_embd, g.n_reg, g.top_k, g.parts,
                           g.a_group, g.dtype_gu);
}

static Geometry gt_dn_geometry(const GtExpertGeom& g) {
    return gt_make_dn_geom(g.n_embd, g.fc, g.fc, g.n_reg, g.top_k, g.qgroup, g.dtype_dn);
}

int gt_layer_source(const Program& P, Registry* reg, const Plan& plan,
                    const std::map<int32_t, int32_t>& unit_of, GtGeom* gp) {
    const GtGeom& g = *gp;
    /* ANY tier, not only the pool. What decides whether this card can serve a layer is the form the
     * expert is STORED in -- the container's encoding and the rows' plane selection -- and not where
     * the plan put a copy: the experts this tail holds were taken out of the pool on purpose
     * (MoveUnit::tail) and their stored form is exactly what the mirror reads. */
    for (auto& [e, ui] : unit_of) {
        const MoveUnit& u = plan.units[(size_t)ui];
        if (u.expert < 0) continue;
        const int64_t fc = (e & 1) ? g.wq1 : g.wq0;
        GtExpertSrc s;
        gt_expert_source(P, reg, u, gt_expert_geom(g, fc), &s);
        for (int k = 0; k < 4; ++k) {
            gp->dt4[k] = s.pdt[k];
            gp->sh4[k][0] = s.psh[k][0];
            gp->sh4[k][1] = s.psh[k][1];
            gp->pb4[k] = s.pby[k];
            gp->laid4[k] = k < 2 ? s.laid_gu : s.laid_dn;
        }
        return (int)s.src;
    }
    return 2;
}

/* Compact expert count for `nl` live experts: exact for 1..32 (keeps small decode grids tight),
 * rounded up to a multiple of 32 above 32 (capped at n_reg) so wide prefill passes share a small
 * set of pre-warmed kernel rows instead of resolving ~200 distinct counts mid-run. */
static int64_t gt_compact_ne(int64_t nl, int64_t n_reg) {
    int64_t ne = nl > 0 ? nl : 1;
    if (ne > 32) ne = std::min(n_reg, ((ne + 31) / 32) * 32);
    return ne;
}

/* Resolve (or fetch from L.ck) the compact moe_gemm_q pair for `ne_eff` live experts. Pre-warmed
 * at gt_open for every count gt_compact_ne() can return so dispatch never triggers Registry::resolve
 * or rad_dev_alloc(scratch) on the hot path. */
static int32_t gt_compact_kern(GtState& x, GtLayer& L, int layer, int64_t ne_eff, bool quiet) {
    for (size_t i = 0; i < L.ck.size(); ++i)
        if (L.ck[i].ne == (int32_t)ne_eff) return (int32_t)i;
    const Registry::RowFilter fgu = L.decoded ? gt_dest_filter(L.parts * L.wmax, L.n_embd)
                                              : gt_weight_filter(*x.prog, *L.gu_op);
    const Registry::RowFilter fdn = L.decoded ? gt_dest_filter(L.n_embd, L.wmax)
                                              : gt_weight_filter(*x.prog, *L.dn_op);
    const Geometry gg = gt_make_gu_geom(L.gu_N0, L.gu_N1, L.n_embd, ne_eff, L.top_k, L.parts,
                                        L.a_group, L.dtype_gu, L.gu_token ? "token" : "sorted");
    int32_t rgu = -1, rdn = -1;
    const bool ok =
        gt_kern(x, L.gu_gated ? "moe_gemm_q_gated" : "moe_gemm_q", gg,
                L.decoded ? kGtDestDtype : gt_form_key(*x.prog, *L.gu_op),
                &fgu, &rgu, /*quiet=*/true) >= 0;
    const Geometry gd = gt_make_dn_geom(L.n_embd, L.DK0, L.DK1, ne_eff, L.top_k, L.qgroup,
                                        L.dtype_dn);
    const bool ok2 = ok &&
        gt_kern(x, "moe_gemm_q", gd, L.decoded ? kGtDestDtype : gt_form_key(*x.prog, *L.dn_op),
                &fdn, &rdn, /*quiet=*/true) >= 0;
    GtLayer::Ck c;
    c.ne = (int32_t)ne_eff;
    c.kgu = ok2 ? rgu : -1;
    c.kdn = ok2 ? rdn : -1;
    L.ck.push_back(c);
    const int32_t hit = (int32_t)L.ck.size() - 1;
    if (!quiet && !ok2) {
        RAD_WARN("rank %d: gpu tail: layer %d has no row at a compact expert count of %lld, "
                 "so this layer serves the FULL %lld-expert space from here on (correct, and "
                 "the slower launch); the miss is remembered and not retried",
                 x.rank, layer, (long long)ne_eff, (long long)L.n_reg);
    }
    return hit;
}

/* ------------------------------------------------------------------ the dispatch */

/* What one mailbox came to. Three outcomes, and the worker publishes the done word for two of them:
 *
 *   Done  the three launches ran and the merge's rows are in the pinned plane: publish.
 *   Nop   nothing to compute and nothing to copy (no tail row, or no expert of this layer resident):
 *         publish, because the merge's own list is empty and the mailbox must be releasable.
 *   Fail  anything else: publish NOTHING, so ct_merge's watchdog fires and the rank's card
 *         recomputes this layer's tail jobs itself (gputail.h, "what a failure does").
 *
 * `Fail` is the DEFAULT value of GtOut, so a path that forgets to say otherwise fails loudly rather
 * than publishing rows nobody wrote. */
enum class GtRc { Done, Nop, Fail };

struct GtOut {
    GtRc        rc   = GtRc::Fail;
    int         code = RAD_E_STATE;
    const char* why  = "no path said otherwise";
};

GtOut gt_ok(GtRc rc) { return GtOut{ rc, RAD_OK, "" }; }
GtOut gt_fail(int code, const char* why) { return GtOut{ GtRc::Fail, code, why }; }

/* One layer-pass on the tail card: gate_up, the gated quantiser, down. Everything it reads is
 * resident in the tail card's VRAM except the rank's activation rows, which the host gathers into
 * the pinned staging and copies once. */
GtOut gt_dispatch(GtState& x) {
    /* The stage clock, started before the mailbox is even read: ATTACH is part of what a mailbox
     * costs, and it is the part that has to shrink for the rung to win (GtStats::split_us). */
    uint64_t split_t = x.split ? rad_mono_ns() : 0;
    auto mark = [&](int stage) {
        if (!x.split) return;
        rad_stream_sync(x.stream);
        const uint64_t now = rad_mono_ns();
        x.st.split_us[stage] += (double)(now - split_t) * 1e-3;
        split_t = now;
    };
    /* The host half, on the same clock and with no sync of its own (GtStats::host_us). A span may
     * still contain one of the stage marks above -- their syncs are inside it -- which is why the
     * five figures are read as "where the host's own time went", and why the last one, the sync that
     * actually waits for the card, is the one with no stage mark in it. */
    uint64_t host_t = x.hostm ? rad_mono_ns() : 0;
    auto hmark = [&](int stage) {
        if (!x.hostm) return;
        const uint64_t now = rad_mono_ns();
        x.st.host_us[stage] += (double)(now - host_t) * 1e-3;
        host_t = now;
    };
    GtBox& b = *x.box;
    const uint32_t seq = b.seq;      /* the word this pass publishes when the card is done */
    x.published = false;
    const int layer = b.layer;
    if (layer < 0 || layer >= kCtMaxLayers)
        return gt_fail(RAD_E_STATE, "the mailbox's layer is out of range");
    const int64_t n_reg = b.n_reg;
    /* No experts at all is a mailbox for a layer the engine has not bound yet, or one of another
     * form: nothing to do, and it is not an error (review finding 4 -- this used to be RAD_E_STATE
     * and logged a line a layer for a whole run). Past kCtMaxNe it is a broken mailbox. */
    if (n_reg <= 0) { ++x.st.empty; return gt_ok(GtRc::Nop); }
    if (n_reg > kCtMaxNe)
        return gt_fail(RAD_E_STATE, "the mailbox's expert count exceeds kCtMaxNe");
    const int64_t ng = b.n_rows;
    /* ONE READ OF THE BOX, THEN WALK OUR OWN COPY. `GtBox` lives in pinned host memory that card 0
     * writes, and every field read is a cold line over the PCIe-visible mapping: the row map alone
     * (one offset an expert of the layer, one row an entry) is ~500 scalar reads and measured 344 us
     * of a 616 us mailbox -- 9x the three kernels it guards. A bulk copy is
     * one streaming pass over those lines; the validation below then runs out of L1. The bounds are
     * checked from the mailbox's own counts BEFORE the copy, so a broken count cannot overrun the
     * locals. */
    /* BOTH ENDS: the box is device-authored (cputail.hip writes it), so `ng` is a value this host
     * did not compute, and the copies below size their destination from it. A negative count passes
     * `ng > kCtMaxSlots` and reaches memcpy as ~2^64 entries. */
    if (ng < 0 || ng > (int64_t)kCtMaxSlots)
        return gt_fail(RAD_E_SHAPE, "the mailbox's row count is outside [0, kCtMaxSlots]");
    const int gmode = b.gather_mode;
    int32_t off_l[kCtMaxNe + 1];
    int32_t* const row_l = x.row_l.data();
    int32_t* const slot_l = x.slot_l.data();
    float* const ew_l = x.ew_l.data();
    std::memcpy(off_l, b.off, sizeof(int32_t) * (size_t)(n_reg + 1));
    std::memcpy(row_l, b.row, sizeof(int32_t) * (size_t)ng);
    std::memcpy(slot_l, b.slot, sizeof(int32_t) * (size_t)ng);
    if (gmode > 0 && ng > 0) std::memcpy(ew_l, b.ew, sizeof(float) * (size_t)ng);
    const int32_t* const boff = off_l;
    const int32_t* const brow = row_l;
    const int32_t* const bslot = slot_l;
    const float* const bew = ew_l;
    if (ng != (int64_t)boff[(size_t)n_reg])
        return gt_fail(RAD_E_STATE, "the mailbox's row count and its offset table disagree");
    GtLayer& L = x.layers[(size_t)layer];
    if (ng <= 0) { ++x.st.empty; return gt_ok(GtRc::Nop); }
    /* Rows for a layer this tail does not serve. The mailbox and the tail's own binding are two
     * independent statements of "is this layer the tail's form", so a disagreement is a bug: it
     * must never be reported as success (review finding 1, the second door). */
    if (!L.bound)
        return gt_fail(RAD_E_STATE, "the post handed the tail rows of a layer it never bound");
    const int64_t top_k = b.top_k, n_embd = b.n_embd, wmax = b.wmax;
    if (top_k <= 0 || n_embd <= 0)
        return gt_fail(RAD_E_SHAPE, "the mailbox's geometry is incomplete");
    if (n_embd != L.n_embd || wmax != L.wmax || n_reg != L.n_reg || top_k != L.top_k)
        return gt_fail(RAD_E_SHAPE,
                       "the mailbox's geometry is not the geometry the kernels were resolved at");
    const int64_t T = gt_pad_rows((int)ng, (int)top_k);
    if (T <= 0) return gt_fail(RAD_E_SHAPE, "the padded row count is empty");
    if (T > x.tmax) return gt_fail(RAD_E_SHAPE, "the padded row count exceeds the buffers' rows");
    /* The activation scale groups: the gate_up reads one a `a_group` of K, the gated quantiser
     * writes one a `qgroup` of the expert width. They are two independent declarations (review
     * finding 11: conjoining them refused a form the engine serves), so each launch checks its own. */
    const int64_t ag = L.a_group;   /* the OP's declared group, never the per-pass mailbox value */
    /* THE MAILBOX'S GROUP AND THE OP'S MUST BE THE SAME NUMBER. The post lays the activation scales
     * out with the mailbox's (`ct_post`: box->a_group = n_embd / n_as, from RadCpuTail::a_group),
     * and this card gathers and reads them with the op's. If they differ, every row but the first
     * reads another row's scales -- which dequantise finite but wrong, or to inf if the stride
     * reaches past what the post copied. One line a run, because it is a contract between two
     * halves that never meet: the block fills RadCpuTail, the kernel reads this. */
    if (b.a_group != ag && !x.warned_ag) {
        x.warned_ag = true;
        RAD_WARN("rank %d: gpu tail: the mailbox's activation group is %lld and this layer's op "
                 "declares %lld, so the scale copy and the kernel disagree about the layout; the "
                 "tail's rows past the first read the wrong scales", x.rank, (long long)b.a_group,
                 (long long)ag);
    }
    if (ag <= 0 || L.qgroup <= 0 || n_embd % ag || wmax % L.qgroup)
        return gt_fail(RAD_E_SHAPE, "a scale group does not divide its axis");
    const int64_t nas = n_embd / ag, nqs = wmax / L.qgroup;
    if (nas <= 0 || nqs <= 0) return gt_fail(RAD_E_SHAPE, "a scale plane has no columns");
    if (L.k_gu < 0 || L.k_dn < 0 || L.k_gq < 0)
        return gt_fail(RAD_E_STATE, "a kernel is unresolved");
    GtKern& kgq = *x.kerns[(size_t)L.k_gq];

    /* ---- the row map, checked before anything is launched --------------------------------------
     *
     * The whole design rests on two properties of the mailbox, and neither is visible in the code
     * that writes it, so both are checked here (review finding 3 / section B item 3). In steady
     * state the tail's rows are one contiguous block starting at row[0] -- that is what lets the
     * down GEMM store straight into the merge's plane -- and no row, pad rows included, may leave
     * the plane. In CHECK mode nothing was moved, so the rows sit at their own positions and are
     * only contiguous inside a run. */
    const int64_t plane_rows = (int64_t)kCtMaxSlots * (int64_t)kCtMaxEmbd / n_embd;
    if (plane_rows <= 0)
        return gt_fail(RAD_E_SHAPE, "the merge's plane holds no row at this width");
    const int64_t row_off = x.check ? 0 : (int64_t)brow[0];
    if (!x.check && gmode == 0) {
        if (row_off < 0 || row_off + ng > plane_rows)
            return gt_fail(RAD_E_SHAPE,
                           "the live block would be stored past the merge's plane");
        for (int64_t i = 0; i < ng; ++i)
            if (brow[i] != row_off + i)
                return gt_fail(RAD_E_STATE, "the tail's plane rows are not one contiguous block");
    }
    if (gmode == 0) {
        for (int64_t e = 0; e < n_reg; ++e) {
            const int64_t lo = boff[e], hi = boff[e + 1];
            if (hi <= lo) continue;
            if (brow[lo] < 0 || brow[hi - 1] >= plane_rows)
                return gt_fail(RAD_E_SHAPE, "a run's rows leave the merge's plane");
            for (int64_t i = lo; i < hi; ++i)
                if (brow[i] != brow[lo] + (i - lo))
                    return gt_fail(RAD_E_STATE, "a run's plane rows are not contiguous");
        }
    }

    /* ATTACH is over: the mailbox is read, its row map validated, the plane bounds checked. What
     * follows is the gather and then the copies -- the three costs a 616 us mailbox has to be split
     * between, since its kernels are ~37 us. */
    hmark(0);   /* the mailbox read and the row map's checks: host work alone */
    mark(0);
    /* ---- the activation rows, gathered in packed order into the pinned staging -------------- */
    const CtBox* cb = x.ctbox;
    if (!cb) return gt_fail(RAD_E_STATE, "the CPU arm's mailbox vanished under the tail");
    if (cb->rows <= 0 || cb->rows > (int32_t)kCtMaxRows)
        return gt_fail(RAD_E_SHAPE, "the mailbox's row count is outside [1, kCtMaxRows]");
    static_assert(kCtMaxSlots <= 65536, "tok_ridx stores packed row indices in uint16_t");
    RadStream s = x.stream;
    /* ---- the compact expert space -----------------------------------------------------------
     *
     * The row's launcher sizes its grid as (N / kSlots) x (ceil(T/mt) + n_expert)
     * (libr2d/r2d_moe_gemm.hip, `const dim3 grid`), so a layer's launch
     * carries ONE BLOCK PER EXPERT of the table whatever the runs hold, and every block scans that
     * whole table (moe_tile_of: "every block pays the scan over the experts"). A 256-expert table
     * with three live runs therefore launches 264 x 16 blocks to do three rows of work: measured at
     * 2915 us for the gate_up and 5734 us for the down, a ratio of exactly the two projections'
     * N (1024:2048), which is what a per-column-block, per-expert cost looks like.
     *
     * The tail owns a subset, so it renumbers it: compact expert k is the k-th expert WITH A
     * NON-EMPTY RUN, n_expert = n_live, and the offsets are the same values with the empty runs
     * removed. Nothing else changes -- `sorted`, T, the packed row order, the plane rows and the
     * merge's list are all untouched, because the runs are already consecutive in the packed order,
     * so compacting only drops the zero-length ones. The three-expert mailbox becomes a
     * 3-expert-table launch.
     *
     * The tables are per-pass: compact expert k must be reachable as class (k & 1), entry (k / 2),
     * so each live expert's pointer goes there and the holes point at slot 0. They are rewritten
     * only when the live set changes (it usually does not). */
    int32_t live[kCtMaxNe];
    int32_t coff[kCtMaxNe + 1];
    int64_t nl = 0;
    for (int64_t e = 0; e < n_reg; ++e) {
        const int64_t lo = boff[e], hi = boff[e + 1];
        if (hi <= lo) continue;
        live[nl] = (int32_t)e;
        coff[nl] = (int32_t)lo;
        ++nl;
    }
    coff[nl] = (int32_t)ng;
    /* The compact count is the LIVE count, exactly. It used to be rounded up to a power of two, to
     * bound the number of kernel selections a layer shape costs (one per distinct count, host work
     * under the registry's mutex) -- and the rounding was cheap when only the tables scaled with it.
     * They do not: the grouped GEMM's segment height is `ceil(T / n_expert)` rounded to a power of
     * two (at most 16), so an inflated count HALVES the rows a block
     * serves and the same expert's plane is read once per segment. Measured on this rig at six live
     * experts and sixteen padded rows: a compact space of six takes 73 us a chain, the same six
     * experts in a table of thirty-two take 219. The selections the rounding saved are host
     * microseconds on a cache miss (L.ck below remembers every count it has resolved); the reads it
     * costs are the pass. */
    int64_t ne_eff = gt_compact_ne(nl, L.n_reg);
    if (ne_eff <= 0 || ne_eff > (int64_t)kCtMaxNe)
        return gt_fail(RAD_E_SHAPE, "the compact expert space is too wide");
    /* ---- the compact row set for this count, or the FULL SPACE when it cannot be had -----------
     *
     * A compact space needs its own row, because the launcher reads `n_expert` from the FROZEN
     * GEOMETRY and not from the operands' shapes. That row is resolved once per distinct count and
     * cached, which is host work on a miss and nothing afterwards -- but a MISS THAT CANNOT BE
     * RESOLVED must not stop the engine: this pass was already handed over by the card, so
     * publishing nothing would time the merge out and leave the tail's rows (whose bytes are in this
     * slab and nowhere else) unrecomputable. The full space is always resolved -- it is the one the
     * layer opened with -- so the fallback is the identity compaction: every expert keeps its own
     * index, the empty runs stay empty, and the tables become the layer's full ones. Correct, and
     * the pre-compaction cost. The refusal is remembered in `L.ck` (a negative row), so a layer that
     * cannot take a count pays one resolve and one line, not one a pass. */
    int32_t k_gu = L.k_gu, k_dn = L.k_dn;
    if (ne_eff != L.n_reg) {
        const int32_t ck_hit = gt_compact_kern(x, L, layer, ne_eff, /*quiet=*/false);
        if (L.ck[(size_t)ck_hit].kgu < 0 || L.ck[(size_t)ck_hit].kdn < 0) {
            /* THE FULL SPACE: the identity compaction. Every expert keeps its own index and its own
             * run, holes stay holes, and the tables become the layer's full ones -- which the layer
             * opened with, so it cannot fail. */
            ne_eff = L.n_reg;
            nl = L.n_reg;
            for (int64_t e = 0; e < nl; ++e) live[e] = (int32_t)e;
            for (int64_t e = 0; e <= nl; ++e) coff[e] = (int32_t)boff[e];
        } else {
            k_gu = L.ck[(size_t)ck_hit].kgu;
            k_dn = L.ck[(size_t)ck_hit].kdn;
        }
    }
    for (int64_t k = nl; k < ne_eff; ++k) coff[k] = (int32_t)ng;
    coff[ne_eff] = (int32_t)ng;
    const int64_t ccnt0 = (ne_eff + 1) / 2, ccnt1 = ne_eff / 2;
    /* Fast division/modulo when top_k is a power of two (8 for Qwen4) to avoid 64-bit idiv
     * across 16k prefill rows. */
    const bool tk_pow2 = top_k > 0 && (top_k & (top_k - 1)) == 0;
    const int tk_shift = tk_pow2 ? __builtin_ctzll((unsigned long long)top_k) : 0;
    const int32_t tk_mask = tk_pow2 ? (int32_t)(top_k - 1) : 0;
    auto slot_tok = [&](int32_t sl) -> int64_t {
        return tk_pow2 ? (int64_t)(sl >> tk_shift) : (int64_t)(sl / top_k);
    };
    auto slot_rem = [&](int32_t sl) -> int32_t {
        return tk_pow2 ? (sl & tk_mask) : (int32_t)(sl % top_k);
    };

    /* Decide how many activation rows to stage and send H2D, and (when gmode > 0) identify the
     * unique active tokens in ascending order for both H2D compaction and on-tail-GPU partial
     * weighted gather. */
    int64_t n_act_rows = ng;
    int64_t n_tok_g = 0;
    bool compact_tok = false;
    if (gmode > 0) {
        if (!x.gmeta) return gt_fail(RAD_E_STATE, "partial gather requested without gmeta buffer");
        if (++x.tok_gen == 0u) {
            std::fill(x.tok_seen.begin(), x.tok_seen.end(), 0u);
            x.tok_gen = 1u;
        }
        const uint32_t gen = x.tok_gen;
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t slot = bslot[i];
            const int64_t tok = slot_tok(slot);
            if (slot < 0 || tok < 0 || tok >= cb->rows)
                return gt_fail(RAD_E_STATE,
                               "a packed row names an activation row the mailbox does not hold");
            if (x.tok_seen[(size_t)tok] != gen) {
                x.tok_seen[(size_t)tok] = gen;
                x.tok_cnt[(size_t)tok] = 1;
            } else {
                ++x.tok_cnt[(size_t)tok];
            }
        }
        int64_t nt = 0;
        for (int64_t t = 0; t < cb->rows; ++t) {
            if (x.tok_seen[(size_t)t] != gen) continue;
            x.tok_map[(size_t)t] = (int32_t)nt;
            x.gmeta->tok[nt] = (int32_t)t;
            ++nt;
        }
        x.gmeta->n_tok = (int32_t)nt;
        x.gmeta->mode = 1;
        n_tok_g = nt;
        if (L.gu_token) {
            n_act_rows = nt;
            compact_tok = (nt < cb->rows);
        }
    } else if (L.gu_token) {
        if (cb->rows <= 16 || ng >= (int64_t)cb->rows * 2) {
            n_act_rows = cb->rows;
        } else {
            compact_tok = true;
            if (++x.tok_gen == 0u) {
                std::fill(x.tok_seen.begin(), x.tok_seen.end(), 0u);
                x.tok_gen = 1u;
            }
            const uint32_t gen = x.tok_gen;
            int64_t nt = 0;
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t slot = bslot[i];
                const int64_t tok = slot_tok(slot);
                if (slot < 0 || tok < 0 || tok >= cb->rows)
                    return gt_fail(RAD_E_STATE,
                                   "a packed row names an activation row the mailbox does not hold");
                if (x.tok_seen[(size_t)tok] != gen) {
                    x.tok_seen[(size_t)tok] = gen;
                    x.tok_map[(size_t)tok] = (int32_t)nt++;
                }
            }
            n_act_rows = nt;
        }
    }
    /* The pass's staged prefix (GtPack, gputail.h): the regions packed back to back, at the same
     * bases in the pinned staging and on the tail card, so ONE copy moves them. */
    const GtPack pk = gt_pack(n_act_rows, T, n_embd, nas, ne_eff, gmode > 0 ? n_tok_g : 0,
                              gmode > 0 ? ng : 0);
    /* `tab_off` is the prefix's ceiling on both sides of the link (gt_open's pack_cap); the guard is
     * what makes that a checked property rather than an arithmetic one. */
    if (pk.total > x.tab_off)
        return gt_fail(RAD_E_SHAPE, "the pass's packed prefix does not fit the staging");
    int8_t* const sq = (int8_t*)x.stage + pk.codes;
    float* const ss = (float*)((int8_t*)x.stage + pk.scales);
    int32_t* const soff = (int32_t*)((int8_t*)x.stage + pk.offs);
    int32_t* const sst = (int32_t*)((int8_t*)x.stage + pk.sorted);
    std::memcpy(soff, coff, sizeof(int32_t) * ((size_t)ne_eff + 1));

    /* The compact pointer tables, packed directly into GtPack so all four ride the single H2D
     * prefix copy below instead of issuing four separate rad_memcpy_async round trips per pass. */
    {
        void** tp[4];
        for (int p = 0; p < 4; ++p)
            tp[p] = (void**)((int8_t*)x.stage + pk.tab[p]);
        for (int64_t k = 0; k < ne_eff; ++k) {
            uint64_t base = L.base;                 /* a hole reads slot 0's plane */
            if (k < nl && live[k] >= 0 && live[k] < (int32_t)L.n_reg) {
                const int32_t sl = L.slot[(size_t)live[k]];
                if (sl >= 0) base = L.base + (uint64_t)((int64_t)sl * L.stride);
            }
            const int64_t idx = (k & 1) ? (ccnt0 + k / 2) : (k / 2);
            for (int p = 0; p < 4; ++p)
                tp[p][idx] = (void*)(uintptr_t)(base + (uint64_t)L.poff[p]);
        }
    }
    /* At heavy decode (many experts sharing a few contiguous activation rows), reading tiny
     * pinned x.stage directly saves the H2D copy launch (L2 serves the reuse). Elsewhere we gather
     * activations on the host and move the packed prefix with one rad_memcpy_async: a GPU-side
     * chained staging kernel (gt_stage_k pulling aq/as directly from pinned CtBox) was prototyped
     * and measured at +2.5% prefill (13.4% offload) / +3.0% (82% offload) for ~215 lines of HIP
     * and host plumbing, so host staging + rad_memcpy_async is kept for simplicity. */
    const bool use_direct_dec = cb->rows <= 16 && ne_eff >= 10 && !compact_tok && gmode > 0 &&
                                L.gu_token && !x.check && !x.split && x.verify == 0;
    if (gmode > 0) {
        int32_t* const toff = (int32_t*)((int8_t*)x.stage + pk.tok_off);
        uint16_t* const tridx = (uint16_t*)((int8_t*)x.stage + pk.tok_ridx);
        float* const tw = (float*)((int8_t*)x.stage + pk.tok_w);
        int32_t acc = 0;
        for (int64_t u = 0; u < n_tok_g; ++u) {
            const int32_t t = x.gmeta->tok[u];
            toff[u] = acc;
            x.tok_cur[(size_t)u] = acc;
            acc += x.tok_cnt[(size_t)t];
        }
        toff[n_tok_g] = acc;
        if (L.gu_token && compact_tok) {
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t slot = bslot[i];
                const int32_t u = x.tok_map[(size_t)slot_tok(slot)];
                const int32_t pos = x.tok_cur[(size_t)u]++;
                tridx[pos] = (uint16_t)i;
                tw[pos] = bew[i];
                sst[i] = u * (int32_t)top_k + slot_rem(slot);
            }
        } else {
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t slot = bslot[i];
                const int32_t u = x.tok_map[(size_t)slot_tok(slot)];
                const int32_t pos = x.tok_cur[(size_t)u]++;
                tridx[pos] = (uint16_t)i;
                tw[pos] = bew[i];
            }
            if (L.gu_token) std::memcpy(sst, bslot, (size_t)ng * sizeof(int32_t));
        }
    }
    hmark(1);   /* the compact expert space: its count, the kernel resolution it needs, and the
                 * four pointer tables packed into the staged prefix */
    if (L.gu_token && !compact_tok) {
        if (gmode == 0) {
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t slot = bslot[i];
                const int64_t tok = slot_tok(slot);
                if (slot < 0 || tok < 0 || tok >= cb->rows)
                    return gt_fail(RAD_E_STATE,
                                   "a packed row names an activation row the mailbox does not hold");
            }
            std::memcpy(sst, bslot, (size_t)ng * sizeof(int32_t));
        }
        std::memcpy(sq, cb->aq, (size_t)n_act_rows * (size_t)n_embd);
        std::memcpy(ss, cb->as, (size_t)n_act_rows * (size_t)nas * sizeof(float));
    } else if (L.gu_token && compact_tok) {
        const uint32_t gen = x.tok_gen;
        for (int64_t t = 0; t < cb->rows; ++t) {
            if (x.tok_seen[(size_t)t] != gen) continue;
            const int64_t cid = x.tok_map[(size_t)t];
            std::memcpy(sq + (size_t)cid * (size_t)n_embd, cb->aq + (size_t)t * (size_t)n_embd,
                        (size_t)n_embd);
            std::memcpy(ss + (size_t)cid * (size_t)nas, cb->as + (size_t)t * (size_t)nas,
                        (size_t)nas * sizeof(float));
        }
        if (gmode == 0) {
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t slot = bslot[i];
                const int32_t cid = x.tok_map[(size_t)slot_tok(slot)];
                sst[i] = cid * (int32_t)top_k + slot_rem(slot);
            }
        }
    } else {
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t slot = bslot[i];
            const int64_t tok = slot_tok(slot);
            if (slot < 0 || tok < 0 || tok >= cb->rows)
                return gt_fail(RAD_E_STATE,
                               "a packed row names an activation row the mailbox does not hold");
            std::memcpy(sq + (size_t)i * n_embd, cb->aq + (size_t)tok * n_embd, (size_t)n_embd);
            std::memcpy(ss + (size_t)i * nas, cb->as + (size_t)tok * nas, (size_t)nas * sizeof(float));
            sst[i] = slot;
        }
    }
    /* The pad rows are dead: moe_i8_seg_kernel stages a row whose sorted entry is -1 as zeros and
     * never reads its activation (libr2d/r2d_moe_gemm.hip, `s_tok` and the group loop's `t >= 0`), so they are
     * written here as -1 and no activation is written for them at all -- the codes region of the
     * pack ends at `n_act_rows` rows and what follows it is the scales' own first row. */
    for (int64_t i = ng; i < T; ++i) sst[i] = -1;

    const int64_t cnt0 = ccnt0, cnt1 = ccnt1;
    const uint64_t dev_base = use_direct_dec ? (uint64_t)(uintptr_t)x.stage : x.act;
    void* const actq = (void*)((int8_t*)(uintptr_t)dev_base + pk.codes);
    void* const acts = (void*)((int8_t*)(uintptr_t)dev_base + pk.scales);
    void* const egu = (void*)(uintptr_t)x.egu;
    void* const qq = (void*)(uintptr_t)x.q_q;
    void* const qs = (void*)(uintptr_t)x.q_s;
    void* const off_dev = (void*)((int8_t*)(uintptr_t)dev_base + pk.offs);
    void* const st_dev = (void*)((int8_t*)(uintptr_t)dev_base + pk.sorted);
    const uint64_t gu_tab  = dev_base + (uint64_t)pk.tab[0];
    const uint64_t gus_tab = dev_base + (uint64_t)pk.tab[1];
    const uint64_t dn_tab  = dev_base + (uint64_t)pk.tab[2];
    const uint64_t dns_tab = dev_base + (uint64_t)pk.tab[3];
    const int64_t act_bytes = (int64_t)n_act_rows * n_embd + (int64_t)n_act_rows * nas * 4;

    hmark(2);  /* the host gather: ng rows of codes and scales into the pinned staging */
    mark(1);   /* the host gather is over: the rows are in the pinned staging */

    /* Enqueue the H2D prefix copy before corking compute kernels so DMA starts immediately, then
     * batch gate_up + down + gather_pub under a single HDP flush + doorbell ring. */
    if (use_direct_dec) {
        gt_sfence();
        rad_dev_host_wrote();
    } else {
        if (gmode > 0) gt_sfence();
        if (rad_memcpy_async((void*)(uintptr_t)x.act, x.stage, pk.total, s) < 0)
            return gt_fail(RAD_E_DEVICE, "the pass's packed prefix did not reach the tail card");
    }
    mark(2);   /* the copy is enqueued; the mark's sync is its */

    struct BatchGuard {
        RadStream s;
        bool active;
        BatchGuard(RadStream st, bool on) : s(st), active(on) {
            if (active) rad_dev_stream_batch(s, 1);
        }
        void flush() {
            if (active) { rad_dev_stream_batch(s, 0); active = false; }
        }
        ~BatchGuard() { flush(); }
    } batch(s, !x.split && x.verify == 0);

    /* ---- gate_up (fused moe_gemm_q_gated when available, else gate_up + quantiser) -------- */
    {
        const int64_t N = L.gu_N0 > L.gu_N1 ? L.gu_N0 : L.gu_N1;
        const int64_t a_rows = L.gu_token ? n_act_rows : T;
        RadTensor t[10];
        t[0] = gt_t2(actq, RAD_I8, a_rows, n_embd);
        t[1] = gt_t2(acts, RAD_F32, a_rows, nas);
        int64_t wrows[4], wcols[4];
        gt_tab_shape(L, 0, L.gu_N0, n_embd, &wrows[0], &wcols[0]);
        gt_tab_shape(L, 1, L.gu_N0, n_embd / 128, &wrows[1], &wcols[1]);
        t[2] = gt_wtab((void*)(uintptr_t)gu_tab, gt_tab_dt(L, 0, RAD_I8), cnt0, wrows[0], wcols[0]);
        t[3] = gt_wtab((void*)(uintptr_t)gus_tab, gt_tab_dt(L, 1, RAD_BF16), cnt0, wrows[1],
                       wcols[1]);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, ne_eff + 1);
        gt_tab_shape(L, 0, L.gu_N1, n_embd, &wrows[2], &wcols[2]);
        gt_tab_shape(L, 1, L.gu_N1, n_embd / 128, &wrows[3], &wcols[3]);
        t[6] = gt_wtab((void*)(uintptr_t)(gu_tab + (uint64_t)cnt0 * 8),
                       gt_tab_dt(L, 0, RAD_I8), cnt1, wrows[2], wcols[2]);
        t[7] = gt_wtab((void*)(uintptr_t)(gus_tab + (uint64_t)cnt0 * 8),
                       gt_tab_dt(L, 1, RAD_BF16), cnt1, wrows[3], wcols[3]);
        if (L.gu_gated) {
            t[8] = gt_t2(qq, RAD_I8, T, wmax);
            t[9] = gt_t2(qs, RAD_F32, T, nqs);
            const int rc = gt_launch(*x.kerns[(size_t)k_gu], t, 10, s, x.rank, x.world, x.wgp);
            if (rc < 0) return gt_fail(rc, "the fused gate_up moe_gemm_q_gated refused to launch");
            mark(3);
            mark(4);
        } else {
            t[8] = gt_t2(egu, RAD_BF16, T, N);
            const int rc = gt_launch(*x.kerns[(size_t)k_gu], t, 9, s, x.rank, x.world, x.wgp);
            if (rc < 0) return gt_fail(rc, "the gate_up moe_gemm_q refused to launch");
            mark(3);
            RadTensor qt[4];
            qt[0] = gt_t2(egu, RAD_BF16, T, 2 * wmax);
            qt[1] = gt_t2(qq, RAD_I8, T, wmax);
            qt[2] = gt_t2(qs, RAD_F32, T, nqs);
            qt[3] = RadTensor{};   /* out_bf16: absent, the tail reads the codes alone */
            const int qrc = gt_launch(kgq, qt, 4, s, x.rank, x.world, x.wgp);
            if (qrc < 0) return gt_fail(qrc, "the gated quantiser refused to launch");
            mark(4);
        }
    }
    /* ---- down ---------------------------------------------------------------------------- */
    /* THE DOWN GEMM NEVER WRITES TO THE MERGE'S PLANE ANY MORE. `y` is the tail card's own VRAM in
     * every mode, and the live rows are copied into the pinned plane by ONE bulk move below. The
     * reason is measured, not stylistic: the kernel's stores into pinned host memory are 8-byte,
     * system-scope transactions over PCIe, and they cost 129.0 us of a 138.2 us launch
     * -- the same kernel into VRAM is 9.15 us. The bulk copy of the two
     * live rows is 3.70 us. Nothing about the merge changes: it reads the same rows of the same
     * plane, after the same publish, which still follows a stream sync. */
    void* const ydst = (void*)(uintptr_t)x.y_out;
    {
        /* Both modes write the tail card's own buffer (`y_out`): the paragraph above is why the
         * merge's plane is no longer a destination. The bulk copy below then moves the live rows
         * into the plane -- in CHECK mode nothing is moved and the plane is not written at all,
         * because there the card computed every row itself and the merge compares its own. */
        RadTensor t[10];
        t[0] = gt_t2(qq, RAD_I8, T, wmax);
        t[1] = gt_t2(qs, RAD_F32, T, nqs);
        int64_t wrows[4], wcols[4];
        /* The down projection's own record, 2/3 -- every one of its four tables. See the gate_up's
         * block: the two projections are two records, and a table reads the one it came from. */
        gt_tab_shape(L, 2, n_embd, L.DK0, &wrows[0], &wcols[0]);
        gt_tab_shape(L, 3, n_embd, L.DK0 / 128, &wrows[1], &wcols[1]);
        t[2] = gt_wtab((void*)(uintptr_t)dn_tab, gt_tab_dt(L, 2, RAD_I8), cnt0, wrows[0], wcols[0]);
        t[3] = gt_wtab((void*)(uintptr_t)dns_tab, gt_tab_dt(L, 3, RAD_BF16), cnt0, wrows[1],
                       wcols[1]);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, ne_eff + 1);
        gt_tab_shape(L, 2, n_embd, L.DK1, &wrows[2], &wcols[2]);
        gt_tab_shape(L, 3, n_embd, L.DK1 / 128, &wrows[3], &wcols[3]);
        t[6] = gt_wtab((void*)(uintptr_t)(dn_tab + (uint64_t)cnt0 * 8),
                       gt_tab_dt(L, 2, RAD_I8), cnt1, wrows[2], wcols[2]);
        t[7] = gt_wtab((void*)(uintptr_t)(dns_tab + (uint64_t)cnt0 * 8),
                       gt_tab_dt(L, 3, RAD_BF16), cnt1, wrows[3], wcols[3]);
        t[8] = gt_t2(ydst, RAD_BF16, T, n_embd);
        const int rc = gt_launch(*x.kerns[(size_t)k_dn], t, 9, s, x.rank, x.world, x.wgp);
        if (rc < 0) return gt_fail(rc, "the down moe_gemm_q refused to launch");
        /* ONE bulk move of exactly the rows the merge will read: in steady state the tail's rows
         * are one contiguous block at `row_off` and the packed order is the plane's order, so the
         * copy is `ng` rows with no per-run bookkeeping. Ordered by the stream (the launch above is
         * enqueued first) and covered by the sync that precedes the publish, so the merge can never
         * see a half-copied block. CHECK mode scatters per run below instead -- nothing was moved
         * there, so the rows are at their own positions. */
        const bool fused_pub = !x.check && x.verify == 0 && !x.split && x.gdone != nullptr;
        if (gmode > 0 && !x.check && x.verify == 0 && x.gdone && x.done_cnt) {
            const int32_t* tok_off_dev = (const int32_t*)((const int8_t*)(uintptr_t)dev_base + pk.tok_off);
            const uint16_t* tok_ridx_dev = (const uint16_t*)((const int8_t*)(uintptr_t)dev_base + pk.tok_ridx);
            const float* tok_w_dev = (const float*)((const int8_t*)(uintptr_t)dev_base + pk.tok_w);
            uint16_t* const dst_plane = x.p2p_plane ? x.p2p_plane : x.plane;
            if (rad_gt_gather_pub(dst_plane, (const uint16_t*)(uintptr_t)x.y_out, tok_off_dev,
                                  tok_ridx_dev, tok_w_dev, (int)n_tok_g, (int)n_embd,
                                  (uint32_t*)(uintptr_t)x.done_cnt, x.gdone, x.p2p_gdone, seq,
                                  s) < 0)
                return gt_fail(RAD_E_DEVICE, "the partial gather + publish failed to launch");
            x.published = true;
        } else if (fused_pub) {
            if (rad_gt_copy_pub(x.plane + (size_t)row_off * (size_t)n_embd,
                                (void*)(uintptr_t)x.y_out, (uint64_t)ng * (uint64_t)n_embd * 2ull,
                                x.gdone, seq, s) == 0) {
                x.published = true;
            } else {
                if (rad_memcpy_async(x.plane + (size_t)row_off * (size_t)n_embd,
                                     (void*)(uintptr_t)x.y_out, (int64_t)ng * n_embd * 2, s) < 0)
                    return gt_fail(RAD_E_DEVICE, "the live rows did not reach the merge's plane");
                if (rad_ct_tail_pub(x.gdone, seq, s) == 0) x.published = true;
            }
        } else if (!x.check) {
            if (rad_memcpy_async(x.plane + (size_t)row_off * (size_t)n_embd,
                                 (void*)(uintptr_t)x.y_out, (int64_t)ng * n_embd * 2, s) < 0)
                return gt_fail(RAD_E_DEVICE, "the live rows did not reach the merge's plane");
        }

        /* VERIFY (RADIANCE_GPU_TAIL_VERIFY=n, steady state only): the rows the merge will read are
         * read back from the pinned plane and compared, byte for byte, against the device buffer the
         * kernel wrote. That is now the only place a row can go missing -- one bulk copy instead of
         * the kernel's own stores -- and it costs two readbacks on the first n mailboxes of a run,
         * nothing after. Only the LIVE rows: the pad rows past `ng` are never copied and never read.
         */
        if (x.verify > 0 && !x.check) {
            if (rad_stream_sync(s) < 0)
                return gt_fail(RAD_E_DEVICE, "the verifying pass did not complete on the tail card");
            const int64_t bytes = (int64_t)ng * n_embd * 2;
            uint16_t* ra = (uint16_t*)((int8_t*)x.stage + x.tab_off);
            uint16_t* rb = ra + (size_t)x.tmax * n_embd;
            if (rad_memcpy_async(ra, (void*)(x.plane + (size_t)row_off * (size_t)n_embd), bytes, s) < 0 ||
                rad_memcpy_async(rb, (void*)(uintptr_t)x.y_out, bytes, s) < 0)
                return gt_fail(RAD_E_DEVICE, "the verifying readback failed");
            if (rad_stream_sync(s) < 0)
                return gt_fail(RAD_E_DEVICE, "the verifying readback did not complete");
            int64_t bad = 0;
            for (int64_t i = 0; i < bytes / 2; ++i)
                if (ra[i] != rb[i]) ++bad;
            if (bad) {
                ++x.st.verify_bad;
                return gt_fail(RAD_E_DEVICE,
                               "the live rows in the merge's plane do not match the device buffer "
                               "they were copied from");
            }
            --x.verify;
        }
    }
    if (x.check) {
        /* One copy a run: an expert's packed rows are contiguous and so are their plane rows. */
        for (int64_t e = 0; e < n_reg; ++e) {
            const int64_t lo = boff[e], hi = boff[e + 1];
            if (hi <= lo) continue;
            const uint16_t* src = (const uint16_t*)(uintptr_t)x.y_out + (size_t)lo * (size_t)n_embd;
            uint16_t* dst = x.plane + (size_t)brow[lo] * (size_t)n_embd;
            if (rad_memcpy_async(dst, src, (int64_t)(hi - lo) * n_embd * 2, s) < 0)
                return gt_fail(RAD_E_DEVICE, "a checked run did not reach the pinned plane");
        }
    }
    /* THE PUBLISH IS THE CARD'S. See ct_tail_pub_k (cputail.hip): the worker used to store the done
     * word after its stream sync, and the sync's wake put the host in the merge's path for ~90 us a
     * pass. Enqueued last, so a failed enqueue above leaves it out and the merge's watchdog takes the
     * mailbox, which is the contract that was already here. */
    if (!x.published && x.gdone && rad_ct_tail_pub(x.gdone, seq, s) == 0) x.published = true;
    batch.flush();
    hmark(3);  /* the enqueuing: the one bulk copy of the rows and the launches, all queued */
    if (x.published && !x.split && x.verify == 0) {
        /* Spin on the coherent pinned gdone word instead of calling rad_stream_sync(s), which
         * submits an extra HSA barrier + interrupt signal (~90 us OS wakeup latency). Fall back
         * to rad_stream_sync only on a long stall (> 1.5 s) so a GPU fault is still detected. */
        const uint64_t w0 = rad_mono_ns();
        while (__atomic_load_n(x.gdone, __ATOMIC_ACQUIRE) != seq) {
            for (int sp = 0; sp < 4000; ++sp) {
                if (__atomic_load_n(x.gdone, __ATOMIC_ACQUIRE) == seq) break;
                gt_pause();
            }
            if (__atomic_load_n(x.gdone, __ATOMIC_ACQUIRE) == seq) break;
            if (rad_mono_ns() - w0 > 1500000000ull) {
                if (rad_stream_sync(s) < 0 || __atomic_load_n(x.gdone, __ATOMIC_ACQUIRE) != seq)
                    return gt_fail(RAD_E_DEVICE, "the tail card's pass did not complete");
                break;
            }
#if defined(__x86_64__)
            if (ct_have_mwaitx()) {
                ct_arm(x.gdone);
                if (__atomic_load_n(x.gdone, __ATOMIC_ACQUIRE) != seq) ct_nap();
            } else if (ct_have_waitpkg()) {
                ct_arm_u(x.gdone);
                if (__atomic_load_n(x.gdone, __ATOMIC_ACQUIRE) != seq) ct_nap_u();
            } else {
                gt_pause();
            }
#else
            gt_pause();
#endif
        }
    } else {
        if (rad_stream_sync(s) < 0)
            return gt_fail(RAD_E_DEVICE, "the tail card's pass did not complete");
    }
    hmark(4);  /* THE WAIT: how long the card took to finish the pass */
    if (x.split) {
        const uint64_t now = rad_mono_ns();
        x.st.split_us[5] += (double)(now - split_t) * 1e-3;
        split_t = now;
    }

    /* ---- the counters ---------------------------------------------------------------------
     *
     * `bytes` is what the launches READ: one plane per expert with a non-empty run, each at its own
     * parity class's width. An expert with an empty run gets no tiles at all (moe_tile_of), so the
     * tables' entry count is the wrong number by n_reg / n_live -- exactly the mistake the review
     * found, and this figure is the one the "is the grouped form worth it" argument is judged on
     * (review finding 2). The link side is reported apart, because the decision boundary is about
     * the card's bytes. */
    uint64_t read_bytes = 0;
    for (int64_t e = 0; e < n_reg; ++e) {
        const int64_t lo = boff[e], hi = boff[e + 1];
        if (hi <= lo) continue;
        if (L.slot_read_bytes > 0) {
            read_bytes += (uint64_t)L.slot_read_bytes;
        } else {
            const int64_t fc = (e & 1) ? L.wq1 : L.wq0;
            const GtParts p = gt_parts(n_embd, fc);
            read_bytes += (uint64_t)(p.gu + p.gus + p.dn + p.dns);
        }
        if (x.expert_hits.size())
            x.expert_hits[(size_t)layer * kCtMaxNe + (size_t)e] += (uint32_t)(hi - lo);
        ++x.st.jobs;
    }
    ++x.st.layers;
    x.st.rows += (uint64_t)ng;
    x.st.pads += (uint64_t)(T - ng);
    x.st.bytes += read_bytes;
    x.st.act_bytes += (uint64_t)act_bytes;
    x.st.max_T = std::max<uint64_t>(x.st.max_T, (uint64_t)T);
    x.st.max_plane_row = std::max<uint64_t>(
        x.st.max_plane_row,
        (uint64_t)(gmode > 0 ? (n_tok_g - 1) : (x.check ? brow[ng - 1] : row_off + ng - 1)));
    if (x.check) x.st.check_rows += (uint64_t)ng;
    if (x.layer_pass.size()) ++x.layer_pass[(size_t)layer];
    return gt_ok(GtRc::Done);
}

/* The worker: one per rank, its own stream on the tail card. It waits on the mailbox's sequence
 * word, serves one mailbox at a time, and the card publishes the done word once it has finished the
 * layer -- because the merge reads what the down GEMM wrote, and it reads it on this worker's card's
 * behalf, not on this thread's. */
void gt_worker(GtState& x) {
    /* The thread's own device, first statement: rad_dev_alloc/rad_dev_props key off the CURRENT
     * device while a launch keys off the stream, so a thread that inherits "card 0" and one day
     * allocates would size and charge that allocation to the wrong card (review finding 9). */
    rad_dev_set(x.dev);
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-gt%d", x.rank);
    pthread_setname_np(pthread_self(), nm);
    uint32_t last = 0;
    uint64_t pub_ns = 0;
    while (!__atomic_load_n(&x.stop, __ATOMIC_ACQUIRE)) {
        const uint32_t seq = __atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE);
        if (seq == last) {
            /* THE WAIT BETWEEN MAILBOXES IS TAIL LATENCY, and it used to be a sleep's granularity:
             * a mailbox arrives on the very layer-pass whose merge waits for it, so the delay from
             * card 0's post to this thread noticing lands in the merge's poll loop -- measured as
             * 148 polls at ~0.9 us, i.e. ~130 us of wait a pass, against a card window of ~155 us.
             * A 200 us sleep is uniform over that window, which is half of it. So the thread spins
             * for one pass's worth and then naps on the mailbox's own line (ct_nap, cputail_state.h,
             * shared with the CPU arm's worker): card 0's store to `seq` ends the nap, and the
             * timer bounds a miss at a few microseconds. */
            for (int i = 0; i < 4000; ++i) {
                if (__atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE) != last) break;
                gt_pause();
            }
            if (__atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE) == last) {
                if (x.ct && x.ct->eng_idle.load(std::memory_order_acquire)) {
                    const uint64_t since = x.ct->idle_since_ns.load(std::memory_order_acquire);
                    const uint64_t now = rad_mono_ns();
                    if (now >= since && now - since >= x.ct->idle_ns) {
                        pub_ns = 0;
                        const uint32_t k = x.ct->kick.load(std::memory_order_acquire);
                        if (x.ct->eng_idle.load(std::memory_order_acquire) &&
                            __atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE) == last &&
                            !__atomic_load_n(&x.stop, __ATOMIC_ACQUIRE))
                            ct_futex_wait(&x.ct->kick, k, 200);
                        continue;
                    }
                }
#if defined(__x86_64__)
                if (ct_have_mwaitx()) {
                    ct_arm(&x.box->seq);
                    if (__atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE) == last) ct_nap();
                } else if (ct_have_waitpkg()) {
                    ct_arm_u(&x.box->seq);
                    if (__atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE) == last) ct_nap_u();
                } else {
                    gt_pause();
                }
#else
                gt_pause();
#endif
            }
            continue;
        }
        last = seq;
        const uint64_t t0 = rad_mono_ns();
        uint64_t wait_delta_ns = 0;
        /* Ignore inter-request idle pauses (> 100 ms) so idle gaps do not skew per-pass wait
         * metrics or flatten the dashboard pass-time chart. */
        if (pub_ns && t0 > pub_ns && (t0 - pub_ns) < 100000000ull) {
            wait_delta_ns = t0 - pub_ns;
            x.st.wait_us += (double)wait_delta_ns * 1e-3;
        }
        pub_ns = 0;
        const GtOut o = gt_dispatch(x);
        const uint64_t t1 = rad_mono_ns();
        const uint64_t busy_delta_ns = t1 > t0 ? (t1 - t0) : 0;
        x.st.busy_us += (double)busy_delta_ns * 1e-3;
        x.st.max_pass_us = std::max(x.st.max_pass_us, (double)busy_delta_ns * 1e-3);
        if (busy_delta_ns > 1000000ull) ++x.st.slow_passes;
        auto publish_live = [&](bool done_pass) {
            x.live.passes.store(x.st.layers, std::memory_order_relaxed);
            x.live.expert_runs.store(x.st.jobs, std::memory_order_relaxed);
            x.live.rows.store(x.st.rows, std::memory_order_relaxed);
            x.live.pads.store(x.st.pads, std::memory_order_relaxed);
            x.live.empty.store(x.st.empty, std::memory_order_relaxed);
            x.live.failed.store(x.st.failed, std::memory_order_relaxed);
            x.live.bytes_read.store(x.st.bytes, std::memory_order_relaxed);
            x.live.act_bytes.store(x.st.act_bytes, std::memory_order_relaxed);
            if (done_pass) {
                if (busy_delta_ns) x.live.busy_ns.fetch_add(busy_delta_ns, std::memory_order_relaxed);
                if (wait_delta_ns) x.live.wait_ns.fetch_add(wait_delta_ns, std::memory_order_relaxed);
            }
        };
        if (o.rc == GtRc::Fail) {
            /* Drain any partially enqueued work on the tail stream before the next mailbox can
             * overwrite x.stage / x.gmeta. */
            if (x.stream) (void)rad_stream_sync(x.stream);
            /* NOTHING is published: ct_merge's watchdog fires, the rank's card recomputes this
             * layer's tail jobs itself, and the next ct_post declines to claim the mailbox. */
            ++x.st.failed;
            publish_live(false);
            if (++x.fails_in_row <= 4)
                RAD_WARN("rank %d: gpu tail: mailbox %u (layer %d, %d rows) failed: %s (%d); "
                         "nothing published, so the card's own fallback serves the layer",
                         x.rank, seq, x.box->layer, (int)x.box->n_rows, o.why, o.code);
            continue;
        }
        x.fails_in_row = 0;
        /* The worker has consumed the mailbox and the card has finished with it: publish, so the
         * merge may copy the rows and ct_post may claim the box again. A pass the card published
         * for itself (GtState::published) is already visible to the merge; only the outcomes that
         * never reached the card -- Nop, which returns before the enqueuing -- are the host's. */
        const bool already = x.published;
        x.published = false;
        const uint64_t p0 = rad_mono_ns();
        if (!already) {
            gt_sfence();
            __atomic_store_n(x.gdone, seq, __ATOMIC_RELEASE);
        }
        if (x.split) x.st.split_us[6] += (double)(rad_mono_ns() - p0) * 1e-3;
        pub_ns = t1;
        publish_live(o.rc == GtRc::Done);
    }
    rad_dev_set(x.home);
}

/* One resolved row for `op` at `g`, cached by the geometry's own spelling. Selections are host work
 * with a mutex in the registry: they happen here, at load, never at decode. */
int gt_kern(GtState& x, std::string_view op, const Geometry& g, std::string_view form,
            const Registry::RowFilter* accept, int32_t* out, bool quiet) {
    const std::string key = std::string(op) + " " + g.str() + " " + std::string(form);
    for (size_t i = 0; i < x.kerns.size(); ++i)
        if (x.kerns[i]->key == key) { *out = (int32_t)i; return RAD_OK; }
    SelectionTrace why;
    Resolved r = x.reg->resolve(op, g, RAD_DOMAIN_DEVICE, &why, accept);
    if (!r.row) {
        if (!quiet)
            RAD_WARN("rank %d: gpu tail: no kernel for %s at %s on card %d: %s", x.rank,
                     std::string(op).c_str(), g.str().c_str(), x.dev,
                     why.reason.empty() ? "no row accepted the geometry" : why.reason.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (x.reg->init_instance(r, x.rank, x.world) < 0) return RAD_E_DEVICE;
    auto k = std::make_unique<GtKern>();
    k->key = key;
    k->r = std::move(r);
    k->scratch_bytes = k->r.scratch_bytes;
    /* SIZE THE SCRATCH HERE, because nobody else will. `Registry::resolve` leaves the field at 0
     * by design -- inside the builder the arena is sized at declare, from this same hook, and the
     * selection path has no operands to pass (`core/plugin/select.cpp`). A row selected at runtime,
     * which is every row this tail selects, therefore arrived with no scratch at all and the launch
     * refused with RAD_E_SCRATCH over the run map's 28 bytes (measured, layer 0). The hook takes
     * geometry alone, so it can be asked here exactly as rad_builder asks it at declare; and the
     * geometry's M is the segment cap, so the size it gives is an upper bound on any pass's. */
    if (k->r.row && k->r.row->info && k->r.row->info->scratch) {
        /* Size scratch for the full mailbox tile (kCtMaxRows), not kCtMaxKernM (16): at M=16
         * libr4d's moe_gemm_q stays in the decode band and reports 0 scratch, which would later
         * starve the prefill blockmap on wide passes. */
        Geometry sg = k->r.geom;
        long long m = 0;
        if (!sg.get_i("M", &m) || m < kCtMaxRows) sg.set_i("M", kCtMaxRows);
        RadArgs a{};
        a.p = sg.params();
        a.n_p = sg.n_params();
        a.rank = x.rank;
        a.world_size = x.world;
        const int64_t s = k->r.row->info->scratch(&a);
        if (s > k->scratch_bytes) k->scratch_bytes = s;
    }
    if (k->scratch_bytes > 0) {
        k->scratch = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(k->scratch_bytes, 256),
                                                       RAD_MEM_DEVICE);
        if (!k->scratch) return RAD_E_NOMEM;
    }
    *out = (int32_t)x.kerns.size();
    if (!quiet)
        RAD_INFO("rank %d: gpu tail: %s resolves to '%s' on card %d (%s) at %s", x.rank,
                 std::string(op).c_str(), r.row->info->name, x.dev, x.arch.c_str(), g.str().c_str());
    x.kerns.push_back(std::move(k));
    return RAD_OK;
}

}  /* namespace */

void gt_expert_source(const Program& P, Registry* reg, const MoveUnit& u, const GtExpertGeom& g,
                      GtExpertSrc* out) {
    *out = GtExpertSrc{};
    GtProj pgu, pdn;
    if (!gt_proj_of(P, u, g.n_embd, g.fc, g.parts, &pgu, &pdn)) {
        out->why = "a routed expert does not declare the two projections";
        return;
    }
    /* 1. the container's own planes, by the row the launch would use -- asked at the schema operand
     * each part is declared at, which is what a row with a layout hook reads. The four declared
     * weights are the pair's two classes: (codes, scales) of the gate_up, then of the down. */
    const int cls = (int)(u.expert & 1);
    rad_weight h4[4] = { 0, 0, 0, 0 };
    GtProjForm fgu, fdn;
    if (!gt_part_weights(P, u, h4)) {
        fgu.why = fdn.why = "a routed expert does not declare its four parts";
    } else {
        fgu = gt_proj_form(P, reg, h4[0], h4[1], gt_gu_geometry(g), cls);
        fdn = gt_proj_form(P, reg, h4[2], h4[3], gt_dn_geometry(g), cls);
    }
    out->native_gu = fgu.src == GT_SRC_NATIVE;
    out->native_dn = fdn.src == GT_SRC_NATIVE;
    out->laid_gu = fgu.laid;
    out->laid_dn = fdn.laid;
    if (fgu.src != GT_SRC_REFUSE && fdn.src != GT_SRC_REFUSE) {
        /* Both projections have a row. A layer whose rows read the planes where they lie is a byte
         * copy; one whose rows want their own arrangement is a relay, and its slot and its tables
         * are the hook's, not the container's. */
        if (fgu.laid || fdn.laid) {
            const RadLayout* pL[4] = { &fgu.Lc, &fgu.Ls, &fdn.Lc, &fdn.Ls };
            const bool laid4[4] = { fgu.laid, fgu.laid, fdn.laid, fdn.laid };
            for (int k = 0; k < 4; ++k) {
                if (!laid4[k]) continue;
                out->pdt[k] = pL[k]->dtype;
                out->psh[k][0] = pL[k]->rank > 0 ? pL[k]->shape[0] : 0;
                out->psh[k][1] = pL[k]->rank > 1 ? pL[k]->shape[1] : 0;
                out->pby[k] = pL[k]->bytes;
            }
            out->src = GT_SRC_RELAY;
            return;
        }
        out->src = GT_SRC_NATIVE;
        return;
    }
    /* 2. a decode, with the error the form table states. A projection that IS native or relayable
     * needs no codec, and asking one for it would report a decode that will not happen. */
    const GtCodec* rgu = nullptr;
    const GtCodec* rdn = nullptr;
    std::string wgu = fgu.why, wdn = fdn.why;
    const GtConvVerdict vgu = gt_verdict(P, u, pgu, &rgu, &wgu);
    const GtConvVerdict vdn = gt_verdict(P, u, pdn, &rdn, &wdn);
    const bool ok_gu = fgu.src != GT_SRC_REFUSE || vgu == GT_CONV_FORM || vgu == GT_CONV_NATIVE;
    const bool ok_dn = fdn.src != GT_SRC_REFUSE || vdn == GT_CONV_FORM || vdn == GT_CONV_NATIVE;
    if (!ok_gu || !ok_dn) {
        /* 3. a named refusal, naming the projection that cannot be served. */
        out->why = (!ok_gu ? wgu : wdn);
        if (out->why.empty()) out->why = "no moe_gemm_q row reads this expert's own planes";
        return;
    }
    if (fgu.src == GT_SRC_REFUSE && vgu == GT_CONV_FORM) out->form_gu = rgu ? rgu->form : "?";
    if (fdn.src == GT_SRC_REFUSE && vdn == GT_CONV_FORM) out->form_dn = rdn ? rdn->form : "?";
    /* ONE decode a layer: GtLayer::decoded is a single flag, so a projection no row can read puts
     * both of them through the decode (gtconvert.h); the sentence says which one asked for it. */
    out->src = GT_SRC_CONVERT;
    out->why = wgu.empty() ? wdn : wgu;
}

/* The whole teardown lives here rather than in a Ctx method, so a tail that failed half way through
 * gt_open frees exactly what it took. The worker is stopped and joined first: nothing may still be
 * using the stream when it is destroyed, and nothing may still be inside a kernel when the registry
 * finis its instances (Ctx::gt_close closes the registry after this). */
GtState::~GtState() {
    __atomic_store_n(&stop, true, __ATOMIC_RELEASE);
    if (ct) {
        ct->kick.fetch_add(1, std::memory_order_release);
        ct_futex_wake_all(&ct->kick);
    }
    if (thr.joinable()) thr.join();
    if (dev >= 0) rad_dev_set(dev);
    if (stream) {
        rad_stream_sync(stream);
        rad_stream_destroy(stream);
        stream = nullptr;
    }
    if (home >= 0 && (p2p_plane || p2p_gdone)) {
        rad_dev_set(home);
        if (p2p_plane) { rad_dev_free(p2p_plane, RAD_MEM_DEVICE); p2p_plane = nullptr; }
        if (p2p_gdone) { rad_dev_free_uncached(p2p_gdone); p2p_gdone = nullptr; }
        if (dev >= 0) rad_dev_set(dev);
    }
    auto dfree = [](uint64_t& p, int kind) {
        if (p) { rad_dev_free((void*)(uintptr_t)p, kind); p = 0; }
    };
    for (auto& k : kerns) dfree(k->scratch, RAD_MEM_DEVICE);
    dfree(act, RAD_MEM_DEVICE);
    dfree(egu, RAD_MEM_DEVICE);
    dfree(q_q, RAD_MEM_DEVICE);
    dfree(q_s, RAD_MEM_DEVICE);
    dfree(y_out, RAD_MEM_DEVICE);
    dfree(done_cnt, RAD_MEM_DEVICE);
    dfree(slab, RAD_MEM_DEVICE);
    if (home >= 0) rad_dev_set(home);
    dfree(slot_map, RAD_MEM_DEVICE);
    if (stage) { rad_dev_free(stage, RAD_MEM_HOST_PINNED); stage = nullptr; }
    if (box) { rad_dev_free(box, RAD_MEM_HOST_PINNED); box = nullptr; }
    if (gmeta) { rad_dev_free(gmeta, RAD_MEM_HOST_PINNED); gmeta = nullptr; }
    if (gdone) { rad_dev_free(gdone, RAD_MEM_HOST_PINNED); gdone = nullptr; }
    if (gchk) { rad_dev_free(gchk, RAD_MEM_HOST_PINNED); gchk = nullptr; }
    /* Give the tail card, its bytes, and this rank's home claim back to the process's ledger,
     * guarded by `ledger_added` so an open that failed half-way never modifies entries it did not
     * insert. `c.home` is keyed by `home` (the rank's compute card), not `dev` (the tail card). */
    if (ledger_added) {
        GtClaims& c = gt_claims();
        std::lock_guard<std::mutex> lk(c.mu);
        if (dev >= 0) {
            auto it = c.tail.find(dev);
            if (it != c.tail.end() && it->second == rank) c.tail.erase(it);
            auto ct = c.committed.find(dev);
            if (ct != c.committed.end()) {
                ct->second -= slab_bytes;
                if (ct->second <= 0) c.committed.erase(ct);
            }
        }
        if (home >= 0) {
            auto hm = c.home.find(home);
            if (hm != c.home.end()) {
                if (--hm->second <= 0) c.home.erase(hm);
            }
        }
        ledger_added = false;
    }
}

/* ------------------------------------------------------------------ open */

/* ---- the reserve (gputail.h): what the tail takes, before the pool is an allocation -----------
 *
 * The capacity is `gt_capacity`'s: the card's own free VRAM, less the desktop's reserve and the
 * mailbox's fixed buffers, capped by `gpu-tail-memory-mib`. Nothing here is a share of the host
 * pool, which is why the slab is no longer bounded by `--host-pool-mib`.
 *
 * The unit's `slot_bytes` is what the pool charges it; the tail's own slot is the same expert cut
 * into four 256-byte-aligned parts, so it is that number plus at most three alignments. The estimate
 * below pads it generously and the exact sum is charged in gt_open, which refuses to open (and says
 * which claim and why) if the card cannot back a claim the plan already took the RAM for: the plan's
 * promise and the slab cannot drift. */
/* The tail card's fixed VRAM overhead, reserved before the first claim: pass buffers at the
 * 2048-row tile (~137 MiB on Qwen4, ~215 MiB at kCtFbEmbd=2560/kCtFbFf=640/top_k=10) plus the
 * tail stream's hardware queue (~41 MiB) and kernel scratch. */
constexpr int64_t kGtFixedBytes = 320 * kMiB;

GtCapacity gt_capacity(const GtReserveCfg& cfg) {
    GtCapacity c;
    c.dev = cfg.dev;
    if (cfg.dev < 0) {
        c.why = "gpu-tail names no device for this rank";
        return c;
    }
    RadDeviceProps props{};
    if (rad_dev_props(cfg.dev, &props) < 0 || props.is_host_backend) {
        c.why = fmt("device %d has no accelerator behind it", cfg.dev);
        return c;
    }
    c.free = props.vram_free;
    {
        GtClaims& k = gt_claims();
        std::lock_guard<std::mutex> lk(k.mu);
        auto it = k.committed.find(cfg.dev);
        if (it != k.committed.end()) c.committed = it->second;
    }
    /* What the tail card has for a slab: its live free VRAM (which already excludes live ROCm
     * allocations from any earlier tail on this card), less the desktop's reserve and fixed pass
     * buffers. `c.committed` is kept for diagnostics rather than subtracted a second time. */
    c.kept = std::max<int64_t>(0, cfg.reserve_mib) * kMiB + kGtFixedBytes;
    c.bytes = c.free - c.kept;
    if (cfg.budget_mib > 0) c.bytes = std::min(c.bytes, cfg.budget_mib * kMiB);
    if (c.bytes <= 0) {
        c.bytes = 0;
        c.why = fmt("card %d (%s) has %s free, %s committed by another tail and %s reserved for "
                    "the desktop", cfg.dev, props.arch, humanb(props.vram_free).c_str(),
                    humanb(c.committed).c_str(), humanb(std::max<int64_t>(0, cfg.reserve_mib) * kMiB)
                                                     .c_str());
    }
    return c;
}

int gt_reserve(const Plan& plan, const GtReserveCfg& cfg,
               std::vector<TailClaim>* claims, int64_t* slab_bytes, std::string* why) {
    if (claims) claims->clear();
    if (slab_bytes) *slab_bytes = 0;
    if (why) why->clear();
    if (!claims || !slab_bytes) return RAD_E_INVAL;
    /* THE ONE NUMBER: the card's capacity, from the one function that computes it. The plan asks
     * the same function before it places a unit (Engine::plan), so the expert ceiling it planned
     * against and the slab claimed here are the same reading of the same card. */
    const GtCapacity avail = gt_capacity(cfg);
    if (avail.bytes <= 0) {
        if (why) *why = avail.why;
        return RAD_OK;
    }
    const int64_t budget = avail.bytes;
    /* The candidates, hottest first: the routed experts of this plan that a strategy could move.
     * The ranking is the plan's own profile -- the same one that decided which experts the card
     * keeps -- so the tail takes the experts the pool would have held, in the order the pool would
     * have ranked them. Ties break on (layer, expert) so the set is a function of the input. */
    struct Cand { int32_t layer, expert, rank; float share; int64_t slot; };
    std::vector<Cand> cands;
    {
        /* ONE CANDIDATE AN EXPERT, priced in the bytes the slab will charge for it.
         *
         * Two things the plan's own number cannot say. First, a model whose expert is several planes
         * (qwen3.8's are two) has one MoveUnit a plane while a slot holds the whole expert, so the
         * candidates are keyed by (layer, expert) and their planes summed. Second, the plan charges a
         * tier the container's STORED footprint, and the slab holds what the layer's SOURCE resolves
         * to -- the stored planes for a native mirror, the logical int8 form for a decoded one. The
         * two were separate arithmetics until a 4-bit row read 2:1 and the slab refused the plan's
         * own claims (docs/GPU-TAIL.md, "the slab's slot"). gt_layer_decl + gt_slot_bytes are the slab's, and
         * gt_open allocates by the same pair. */
        std::map<int32_t, int64_t> layer_slot;   /* layer -> the slab's stride there; 0 = not the form */
        std::map<std::pair<int32_t, int32_t>, size_t> at;
        for (const MoveUnit& mu : plan.units) {
            if (mu.expert < 0 || mu.layer < 0) continue;
            if (mu.access != RAD_ACCESS_CONDITIONAL || mu.preplaced()) continue;
            /* THE CARD'S SET IS NOT A CANDIDATE. The rungs are a stack (docs/GPU-TAIL.md): the rank card
             * fills first, from the head of the plan's own ranking, and a tail takes the band the
             * card cannot hold. A unit the plan already put in VRAM is resident on the fastest rung;
             * claiming it here is the trade that made a bigger slab slower instead of additive. */
            if (mu.tier == Tier::VRAM) continue;
            auto ls = layer_slot.find(mu.layer);
            if (ls == layer_slot.end()) {
                GtLayerDecl decl;
                const int64_t slot = cfg.program && gt_layer_decl(*cfg.program, cfg.reg, plan, mu.layer,
                                                                  &decl, nullptr)
                                         ? gt_slot_bytes(decl.g, nullptr) : 0;
                ls = layer_slot.emplace(mu.layer, slot).first;
            }
            /* Not the tail's form (no row reads it, or no declaration says how it is laid out): the
             * layer stays where the plan put it. A claim here would take bytes out of the host pool
             * that the slab could not hold. */
            if (ls->second <= 0) continue;
            /* One entry an expert: the planes of a multi-plane unit charge one slot between them, so
             * a repeat only refines the rank/share the sort reads. */
            const auto key = std::make_pair(mu.layer, mu.expert);
            const auto it = at.find(key);
            if (it == at.end()) {
                at.emplace(key, cands.size());
                cands.push_back(Cand{ mu.layer, mu.expert, mu.rank, mu.profile_share, ls->second });
            } else {
                Cand& c = cands[it->second];
                if (mu.rank >= 0 && (c.rank < 0 || mu.rank < c.rank)) c.rank = mu.rank;
                c.share = std::max(c.share, mu.profile_share);
            }
        }
    }
    /* THE PLAN'S ORDER, not a ranking of this function's: `rank` is the position the planner's own
     * expert ranking gave the unit, which is the order the host pool was filled in. Taking the tail's
     * set in that order is what makes it the pool's set -- spread over the layers as the pool spread
     * them. Ranked by popularity instead, a skewed profile puts a whole slab's worth into a handful
     * of layers and leaves the rest with nothing on the card and everything on the drive, which is
     * the one arrangement this tier cannot run at (docs/GPU-TAIL.md, "the memory trade"). */
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.rank >= 0 && b.rank >= 0 && a.rank != b.rank) return a.rank < b.rank;
        if (a.rank < 0 && b.rank >= 0) return false;
        if (a.rank >= 0 && b.rank < 0) return true;
        if (a.share != b.share) return a.share > b.share;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    const int64_t cap = std::max<int64_t>(0, cfg.max_experts);
    int64_t max_slot = 0;
    for (const Cand& c : cands) max_slot = std::max(max_slot, c.slot);
    /* Reserve the trailing guard slot upfront so gt_reserve matches gt_open's slab arithmetic. */
    int64_t spend = align_up(max_slot, (int64_t)256);
    for (const Cand& c : cands) {
        if (cap > 0 && (int64_t)claims->size() >= cap) break;
        const int64_t slot = c.slot + 4096;      /* the tail's own layout, padded */
        if (spend + slot > budget) continue;
        spend += slot;
        claims->push_back(TailClaim{ c.layer, c.expert });
    }
    if (claims->empty()) {
        if (why) *why = fmt("%s of free VRAM holds no expert of %s", humanb(budget).c_str(),
                            humanb(cands.empty() ? 0 : cands.front().slot).c_str());
        return RAD_OK;
    }
    *slab_bytes = spend;
    return RAD_OK;
}

bool Ctx::gt_serves(int32_t layer) const {
    if (!gt_ || layer < 0 || layer >= kCtMaxLayers) return false;
    return gt_->layers[(size_t)layer].bound;
}

void Ctx::gt_open(const GtOpen& o) {
    if (gt_ || device_is_host()) return;
    /* One index a rank, and never a card another rank of this process computes on (review finding
     * 7): the model's `gpu-tail:` is a comma list indexed by rank, a single value applies to all of
     * them, engine_bringup resolved this rank's entry (gt_device_of), and every claim below is
     * checked against every other claim in the process. */
    const int dev = o.device;
    if (dev < 0) {
        RAD_WARN("rank %d: gpu tail off: gpu-tail names no device for this rank", rank_);
        return;
    }
    if (dev == device_) {
        RAD_WARN("rank %d: gpu tail off: gpu-tail names device %d, and a tail is a card of its own "
                 "(this rank computes on %d)", rank_, dev, device_);
        return;
    }
    if (dev >= rad_dev_count()) {
        RAD_WARN("rank %d: gpu tail off: gpu-tail names device %d of %d", rank_, dev,
                 rad_dev_count());
        return;
    }
    {
        GtClaims& c = gt_claims();
        std::lock_guard<std::mutex> lk(c.mu);
        auto h = c.home.find(dev);
        if (h != c.home.end()) {
            RAD_WARN("rank %d: gpu tail off: device %d is rank %d's compute card in this process, "
                     "and a tail would take its VRAM", rank_, dev, h->second);
            return;
        }
        auto t = c.tail.find(dev);
        if (t != c.tail.end()) {
            RAD_WARN("rank %d: gpu tail off: device %d already holds rank %d's tail in this process",
                     rank_, dev, t->second);
            return;
        }
    }
    RadDeviceProps props{};
    if (rad_dev_props(dev, &props) < 0 || props.is_host_backend) {
        RAD_WARN("rank %d: gpu tail off: device %d has no accelerator behind it", rank_, dev);
        return;
    }
    /* The tail lives inside the CPU arm's mailbox: ct_post decides between the two, and ct_merge
     * copies both arms' rows out of one pinned plane. Without that machinery there is nothing to
     * hand the tail's rows to, so a tail without it is off rather than half-wired. */
    if (!ct_) {
        RAD_WARN("rank %d: gpu tail off: the tail's mailbox (RADIANCE_CPU_TAIL's, core/runtime/"
                 "cputail.h) did not open on this rank", rank_);
        return;
    }
    /* What this process has already committed to that card by an earlier tail, so a second engine
     * cannot size against the same free bytes. */
    int64_t committed = 0;
    {
        GtClaims& c = gt_claims();
        std::lock_guard<std::mutex> lk(c.mu);
        auto it = c.committed.find(dev);
        if (it != c.committed.end()) committed = it->second;
    }
    const int64_t reserve_mib = std::max<int64_t>(0, o.reserve_mib);
    const int64_t reserve = (int64_t)reserve_mib * kMiB;
    if (props.vram_free <= reserve) {
        RAD_WARN("rank %d: gpu tail off: card %d (%s) has %s free (%s already committed by another "
                 "tail in this process), and the reserve is %lld MiB", rank_, dev, props.arch,
                 humanb(props.vram_free).c_str(), humanb(committed).c_str(),
                 (long long)reserve_mib);
        return;
    }
    /* THE PLAN'S RESERVE, READ AGAIN (docs/GPU-TAIL.md, "the memory trade"). The plan took these bytes out of the
     * host pool and marked those experts `rung > 0`: they have no pool slot, so the slab is their
     * only address. A card that no longer gives them -- a tuning cache written against another
     * card, another process taking VRAM between the plan and here -- would leave every one of them
     * unserved, so the tail names the disagreement and does not open rather than opening smaller
     * than the plan promised. One function owns the arithmetic (gt_capacity); this is it, twice. */
    if (o.slab_bytes > 0) {
        GtReserveCfg cc;
        cc.dev          = dev;
        cc.budget_mib   = o.budget_mib;
        cc.reserve_mib  = o.reserve_mib;
        cc.max_experts  = o.max_experts;
        const GtCapacity now = gt_capacity(cc);
        if (now.bytes < o.slab_bytes) {
            RAD_ERR("rank %d: gpu tail: the plan reserved %s of slab on card %d and the card gives "
                    "%s now (%s free, %s committed by another tail, %s kept for the desktop); the "
                    "plan already took those experts out of the host pool and they have no other "
                    "address, so this run cannot serve them",
                    rank_, humanb(o.slab_bytes).c_str(), dev, humanb(now.bytes).c_str(),
                    humanb(now.free).c_str(), humanb(now.committed).c_str(),
                    humanb(now.kept).c_str());
            return;
        }
    }

    auto x = std::make_unique<GtState>();
    x->rank = rank_;
    x->dev = dev;
    x->home = device_;
    x->world = world_size_;
    x->name = props.name;
    x->arch = props.arch;
    x->wgp = props.n_cu;
    /* One source of truth for the mode: the mailbox's `check`, which ct_post acts on. Bringup
     * passes RADIANCE_GPU_TAIL_CHECK to ct_open as well (CtOpen::check); a disagreement would make
     * the worker map rows the post never moved, so the mailbox wins and the disagreement is said
     * out loud. */
    x->check = ct_->check != 0;
    if (x->check != o.check)
        RAD_WARN("rank %d: gpu tail: RADIANCE_GPU_TAIL_CHECK is %s but the mailbox opened %s; the "
                 "mailbox's mode wins and the tail runs %s", rank_, o.check ? "on" : "off",
                 x->check ? "in CHECK mode" : "without it", x->check ? "checked" : "unchecked");
    x->verify = std::max(0, env_int("RADIANCE_GPU_TAIL_VERIFY", 0));
    {
        const char* d2h = std::getenv("RADIANCE_GPU_TAIL_D2H");
        if (x->check || x->verify > 0) {
            x->d2h_mode = 0;
        } else if (d2h && *d2h) {
            if (!std::strcmp(d2h, "0") || !std::strcmp(d2h, "legacy")) x->d2h_mode = 0;
            else x->d2h_mode = 1;
        } else {
            x->d2h_mode = 1;
        }
    }
    x->p2p_enable = env_int("RADIANCE_GPU_TAIL_P2P", 1) != 0;
    {
        const int splitv = env_int("RADIANCE_GPU_TAIL_SPLIT", 0);
        x->split = splitv == 1;      /* the stage table: one rad_stream_sync a stage */
        x->hostm = splitv >= 1;      /* the host half: no syncs of its own, so 2 is the honest run */
    }
    x->layers.resize(kCtMaxLayers);
    x->layer_pass.assign(kCtMaxLayers, 0);
    x->expert_hits.assign((size_t)kCtMaxLayers * kCtMaxNe, 0);
    x->plane = ct_->plane;
    x->ctbox = ct_->box;
    x->ct = ct_.get();
    x->prog = program_;

    /* The tail card's own registry: a new object over the same loaded set, filtered to that card's
     * architecture, with that card's tuning cache. Never a second load (see the header comment). */
    x->reg = registry_ ? registry_->share() : nullptr;
    if (!x->reg) {
        RAD_WARN("rank %d: gpu tail off: this engine has no kernel registry to share", rank_);
        return;
    }
    x->reg->set_code_device(dev);
    /* share() does not carry the engine's device facts (loader.cpp:786-795), and a row constrained
     * on a missing fact is never selected. Set the one fact that matters for this card, from this
     * card: nothing the tail runs crosses to another card's memory -- it reads pinned HOST memory,
     * which needs no peer access -- so `device.p2p` is 0 here, which is also what keeps a row that
     * really does need peer access off this card. */
    x->reg->set_device_fact(RAD_FACT_P2P, 0);
    if (o.radiance_home && *o.radiance_home) {
        const std::string key = rad_machine_key_for(dev);
        const std::string rel = TuneCache::rel_path(key);
        const int n = x->reg->load_tune(o.radiance_home, key);
        if (n > 0)
            RAD_INFO("rank %d: gpu tail: %d tune row(s) for card %d (%s) from %s", rank_, n, dev,
                     props.arch, rel.c_str());
    }

    /* ---- the mirror: the PLAN's set, prepared and priced -------------------------------------
     *
     * Nothing here ranks. The set was decided by `gt_reserve` from the plan's own expert order
     * before the host pool was allocated, and it is handed in as `o.claim`; the only thing this
     * function does with it is look up, per layer, the geometry and the unit a claimed expert lives
     * in (so the fill below can reach its source and its slot). A tail that picked its own experts
     * would leave the claimed ones with no pool slot -- the pool was sized net of them -- and keep
     * a pool copy of the ones it chose, which is the duplication the reserve exists to end.
     *
     * The rest of this block is preparation that must be done before anything is allocated: the
     * layer geometries, the two projections' rows, the gated quantiser the tail runs, and where each
     * claimed expert's bytes will come from (the container's own planes, the row's relay of them, or
     * a decode). An expert is a candidate only if all four of its parts resolve to one of those
     * sources, which is also why a claim the mirror cannot source is a hard error rather than a drop.
     */
    uint64_t lo[kGtMaxPools], hi[kGtMaxPools];
    int n_pool = 0;
    for (int i = 0; i < o.n_pools && n_pool < kGtMaxPools; ++i) {
        if (o.pool_hi[i] <= o.pool_lo[i]) continue;
        lo[n_pool] = o.pool_lo[i];
        hi[n_pool] = o.pool_hi[i];
        ++n_pool;
    }
    if (n_pool == 0 && !o.file) {
        RAD_WARN("rank %d: gpu tail off: neither a host pool nor a container file to mirror from",
                 rank_);
        return;
    }
    if (!program_) {
        RAD_WARN("rank %d: gpu tail off: no declared program", rank_);
        return;
    }
    if (!o.plan) {
        RAD_WARN("rank %d: gpu tail off: the placement plan is not in reach, so the tail cannot tell "
                 "which experts are in the host pool", rank_);
        return;
    }

    /* THE CARD THIS ALL BELONGS TO, bound before the first allocation and not after it. The scan
     * below resolves a row a layer, and a resolution allocates the row's scratch and runs its
     * `init_instance`, both of which land on whatever device the calling thread has current -- which
     * is the RANK's card until this line runs. */
    rad_dev_set(dev);
    struct DevRestore {
        int home;
        ~DevRestore() { if (home >= 0) rad_dev_set(home); }
    } restore{ device_ };

    /* THE LAYERS, by the one predicate the reserve also reads (gt_layer_decl). There is no second
     * scan here: a layer this refuses is a layer gt_reserve never claimed, so the two cannot
     * disagree about what the slab is for. */
    std::map<int32_t, GtLayerDecl> layers;
    {
        std::set<int32_t> candidates;
        for (const OpInfo& op : program_->ops) {
            if (op.weights.empty()) continue;
            const size_t w = (size_t)op.weights[0];
            if (w >= program_->weights.size()) continue;
            const int32_t layer = program_->weights[w].decl.group.layer;
            if (layer < 0 || layer >= kCtMaxLayers) continue;
            if (op.op == "moe_gemm_q" || op.op == "moe_gemm_q_mod4") candidates.insert(layer);
        }
        for (int32_t l : candidates) {
            GtLayerDecl lp;
            std::string why;
            if (!gt_layer_decl(*program_, x->reg.get(), *o.plan, l, &lp, &why)) {
                RAD_INFO("rank %d: gpu tail: %s, so the layer stays on the card", rank_, why.c_str());
                continue;
            }
            layers[l] = std::move(lp);
        }
    }
    if (layers.empty()) {
        RAD_WARN("rank %d: gpu tail off: no routed layer of this model is the tail's form", rank_);
        return;
    }
    /* First layer's quantiser summary for the armed log line; each layer's own quantiser was
     * already validated by gt_layer_decl and is resolved per layer below. */
    const GtQuantDecl& q_summary = layers.begin()->second.q;

    /* ---- the claims: the plan's set, not a ranking of this file's ----------------------------
     *
     * `o.claim` is what the engine took OUT of the host pool for this tail (gt_reserve, called
     * before the pool was an allocation). The tail mirrors exactly that list, in that order: the
     * plan's promise is the bytes it freed, so a tail that picked its own experts would leave the
     * claimed ones with no home and keep a pool copy of the ones it chose -- the duplication the
     * reserve exists to end. The list is already ranked (hottest first, ties by layer and expert),
     * so nothing here sorts. */
    if (!o.claim || o.claim->empty()) {
        RAD_WARN("rank %d: gpu tail off: the plan reserved no expert for it (gpu-tail is set but no "
                 "expert of this rank was taken out of the host pool)", rank_);
        return;
    }
    std::vector<GtCand> cands;
    cands.reserve(o.claim->size());
    for (const TailClaim& cl : *o.claim) {
        auto it = layers.find(cl.layer);
        if (it == layers.end() || !it->second.g.ok) continue;
        const GtGeom& g = it->second.g;
        if (cl.expert < 0 || cl.expert >= g.n_reg) continue;
        GtLayer& L = x->layers[(size_t)cl.layer];
        if (L.slot.empty()) L.slot.assign((size_t)g.n_reg, -1);
        auto ui = it->second.unit_of.find(cl.expert);
        if (ui == it->second.unit_of.end()) continue;
        const MoveUnit& u = o.plan->units[(size_t)ui->second];
        L.slot[(size_t)cl.expert] = -2;                 /* "claimed"; numbered below */
        cands.push_back(GtCand{ cl.layer, cl.expert, u.profile_share, u.bytes });
    }
    if (cands.empty()) {
        RAD_ERR("rank %d: gpu tail: the plan claimed %zu experts for this tail and not one is a "
                "routed expert of this rank's plan; the host pool was sized net of them, so this "
                "run cannot hold them", rank_, o.claim->size());
        return;
    }

    /* ---- the forms: the row's own bytes, a decode, or a named refusal -------------------------
     *
     * Decided BEFORE any allocation, from the encodings and the shapes alone, so a model whose
     * routed experts the tail cannot read is refused with one sentence rather than after a 9 GiB
     * allocation and a half-filled slab. The preference order is the design's: the row's own form
     * first -- the planes where they lie, or the same planes laid out by the row's hook, both of
     * which cost the declared `stored_bytes` and compute the RANK's arithmetic -- then a decode into
     * int8 with a stated error, which costs twice the bytes and is a different kernel's rounding. */
    std::vector<uint8_t> kind(cands.size(), 0);        /* 0 copy, 1 relay, 2 decode, 3 refuse */
    int64_t n_kind[4] = { 0, 0, 0, 0 };
    std::map<std::string, int64_t> by_form;
    std::string refusal;                               /* the first, verbatim */
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const GtCand& c = cands[ci];
        const GtGeom& g = layers[c.layer].g;
        auto it = layers[c.layer].unit_of.find((int32_t)c.expert);
        if (it == layers[c.layer].unit_of.end()) { kind[ci] = 3; ++n_kind[3]; continue; }
        const MoveUnit& u = o.plan->units[(size_t)it->second];
        const int64_t fc = (c.expert & 1) ? g.wq1 : g.wq0;
        /* The SAME predicate gt_layer_source consults below, at the same geometry, so this line
         * and the dispatch cannot disagree: an expert is counted as decodable only when a decode is
         * what will happen to it. */
        GtExpertSrc s;
        gt_expert_source(*program_, x->reg.get(), u, gt_expert_geom(g, fc), &s);
        if (s.src == GT_SRC_REFUSE) {
            kind[ci] = 3; ++n_kind[3];
            if (refusal.empty()) refusal = "layer " + std::to_string(c.layer) + " expert " +
                                           std::to_string(c.expert) + ": " +
                                           (s.why.empty() ? "no form resolved" : s.why);
            continue;
        }
        if (s.form_gu) ++by_form[s.form_gu];
        if (s.form_dn) ++by_form[s.form_dn];
        /* 0 copied as they lie, 1 laid out by the row's hook, 2 decoded, 3 refused. */
        kind[ci] = (s.src == GT_SRC_CONVERT) ? 2 : (s.src == GT_SRC_RELAY ? 1 : 0);
        ++n_kind[kind[ci]];
    }
    std::string forms_line;
    for (auto& [f, n] : by_form) {
        if (!forms_line.empty()) forms_line += ", ";
        forms_line += f + " " + std::to_string(n) + " proj";
    }
    RAD_INFO("rank %d: gpu tail: the claimed experts by form: %lld already the row's, %lld laid out "
             "by the row's own hook, %lld decodable into int8 at mirror time%s%s, %lld refused", rank_,
             (long long)n_kind[0], (long long)n_kind[1], (long long)n_kind[2],
             forms_line.empty() ? "" : " (",
             forms_line.empty() ? "" : (forms_line + ")").c_str(), (long long)n_kind[3]);
    if (n_kind[0] + n_kind[1] + n_kind[2] == 0) {
        RAD_WARN("rank %d: gpu tail off: not one routed expert of this model can be served -- %s. "
                 "No VRAM is taken and nothing is launched", rank_,
                 refusal.empty() ? "no form resolved" : refusal.c_str());
        return;
    }
    if (n_kind[3] > 0 && !refusal.empty())
        RAD_INFO("rank %d: gpu tail: %lld of %lld candidates are refused (first: %s); the slab will "
                 "hold only the ones a row or a decode can read", rank_, (long long)n_kind[3],
                 (long long)cands.size(), refusal.c_str());
    /* A slot's stride is the wider parity class's footprint, aligned; every layer's slots are that
     * layer's stride, so a table entry that points at slot 0 can never read past its slot whatever
     * the classes' shapes are. One guard slot after the last expert covers the last one. */
    const int64_t align = 256;      /* the slab's part alignment (gt_slot_bytes) */
    auto slot_of = [&](const GtGeom& g, int64_t* off4) -> int64_t {
        return gt_slot_bytes(g, off4);
    };
    int64_t stride_max = 0;
    int n_layers_ok = 0;
    for (auto& [l, lp] : layers) {
        if (!lp.g.ok) continue;
        stride_max = std::max(stride_max, slot_of(lp.g, nullptr));
        ++n_layers_ok;
    }
    if (stride_max <= 0 || n_layers_ok == 0) {
        RAD_WARN("rank %d: gpu tail off: no layer's expert fits a slot", rank_);
        return;
    }

    /* ---- pre-flight: every layer's geometry, and the three kernels, BEFORE any allocation ------
     *
     * A model whose routed experts this card has no row for must cost nothing: no slab, no mirror,
     * no half-served layers, and one line that names the form and the reason. That is the whole
     * reason this runs first -- and the reason every resolve carries the weight filter
     * (gt_weight_filter): a row that would read a multi-plane encoding as plain int8 is refused here,
     * by name, instead of launching and computing somebody else's bytes at full speed.
     *
     * Resolutions are cached by geometry, so a model of 40 identical layers pays three selections,
     * and the per-layer block below finds them already made. */
    {
        for (auto& [l, lp] : layers) {
            GtLayer& L = x->layers[(size_t)l];
            const GtGeom& g = lp.g;
            if (!g.ok || !lp.gu || !lp.dn) continue;
            L.n_reg = g.n_reg;
            L.n_embd = g.n_embd;
            L.wq0 = g.wq0;
            L.wq1 = g.wq1;
            L.wmax = std::max(g.wq0, g.wq1);
            L.top_k = g.top_k;
            L.qgroup = lp.q.group;           /* the down input's group: the quantiser's own */
            L.a_group = g.a_group;           /* the gate_up's, as the row declares it */
            L.gu_N0 = g.N0; L.gu_N1 = g.N1;
            L.DK0 = g.DK0; L.DK1 = g.DK1;
            /* WHICH SOURCE this layer's experts come from, already resolved by gt_layer_decl. */
            if (g.src == GT_SRC_REFUSE) continue;
            L.decoded = (g.src == GT_SRC_CONVERT);
            L.gu_op = lp.gu;
            L.dn_op = lp.dn;
            L.parts = g.parts;
            L.dtype_gu = L.decoded ? kGtDestDtype : g.dtype;
            L.dtype_dn = L.decoded ? kGtDestDtype : g.dtype_dn;
            for (int k = 0; k < 4; ++k) {
                L.laid4[k] = g.laid4[k];
                L.dt4[k] = g.dt4[k];
                L.sh4[k][0] = g.sh4[k][0];
                L.sh4[k][1] = g.sh4[k][1];
                L.pb4[k] = g.pb4[k];
            }
            const Registry::RowFilter fgu_l = L.decoded
                ? gt_dest_filter(g.parts * L.wmax, g.n_embd)
                : gt_weight_filter(*program_, *lp.gu);
            const Registry::RowFilter fdn_l = L.decoded
                ? gt_dest_filter(g.n_embd, L.wmax)
                : gt_weight_filter(*program_, *lp.dn);
            const std::string gu_form = L.decoded ? std::string(kGtDestDtype)
                                                  : gt_form_key(*program_, *lp.gu);
            const std::string_view gu_dt = L.decoded ? std::string_view(kGtDestDtype)
                                                     : std::string_view(g.dtype);
            L.gu_gated = false;
            L.gu_token = false;
            bool gu_ok = false;
            /* Prefer fused moe_gemm_q_gated (a_order="token") on cards whose plugin supports it
             * (e.g. libr4d): eliminates intermediate egu bf16 buffer + gated_had_quant_i8g launch,
             * activates sdot4 paired decode & 64x256 WMMA prefill, and cuts H2D to unique tokens. */
            if (g.parts == 2 && gu_dt == "i8a8h" && L.qgroup == 128 && lp.q.act == "silu" &&
                lp.q.dtype == "bf16" && (L.gu_N0 % 256) == 0 && (L.gu_N1 % 256) == 0) {
                const Geometry ggg = gt_make_gu_geom(L.gu_N0, L.gu_N1, L.n_embd, L.n_reg, L.top_k,
                                                     g.parts, g.a_group, gu_dt, "token");
                if (gt_kern(*x, "moe_gemm_q_gated", ggg, gu_form, &fgu_l, &L.k_gu,
                            /*quiet=*/true) >= 0) {
                    L.gu_gated = true;
                    L.gu_token = true;
                    gu_ok = true;
                }
            }
            if (!gu_ok) {
                const Geometry ggt = gt_make_gu_geom(L.gu_N0, L.gu_N1, L.n_embd, L.n_reg, L.top_k,
                                                     g.parts, g.a_group, gu_dt, "token");
                if (gt_kern(*x, "moe_gemm_q", ggt, gu_form, &fgu_l, &L.k_gu, /*quiet=*/true) >= 0) {
                    L.gu_token = true;
                    gu_ok = true;
                }
            }
            if (!gu_ok) {
                const Geometry gg = gt_make_gu_geom(L.gu_N0, L.gu_N1, L.n_embd, L.n_reg, L.top_k,
                                                    g.parts, g.a_group, gu_dt, "sorted");
                if (gt_kern(*x, "moe_gemm_q", gg, gu_form, &fgu_l, &L.k_gu) < 0) {
                    RAD_WARN("rank %d: gpu tail off: card %d (%s) has no moe_gemm_q row that can "
                             "read this model's routed gate_up experts (layer %d, dtype '%s', ff "
                             "%lld/%lld); the tail takes no VRAM and serves nothing", rank_, dev,
                             props.arch, l, g.dtype.c_str(), (long long)g.wq0, (long long)g.wq1);
                    return;
                }
            }
            const Geometry gd = gt_make_dn_geom(L.n_embd, L.DK0, L.DK1, L.n_reg, L.top_k, L.qgroup,
                                                L.decoded ? kGtDestDtype : g.dtype_dn);
            if (gt_kern(*x, "moe_gemm_q", gd, L.decoded ? kGtDestDtype : gt_form_key(*program_, *lp.dn),
                        &fdn_l, &L.k_dn) < 0) {
                RAD_WARN("rank %d: gpu tail off: card %d (%s) has no moe_gemm_q row that can read this "
                         "model's routed down experts (layer %d, dtype '%s', K %lld/%lld); the tail "
                         "takes no VRAM and serves nothing", rank_, dev, props.arch, l,
                         g.dtype_dn.c_str(), (long long)g.DK0, (long long)g.DK1);
                return;
            }
            Geometry gq;
            gq.set_i("M", kCtMaxKernM);
            gq.set_i("n", L.wmax);
            gq.set_i("group", L.qgroup);
            gq.set_s("dtype", lp.q.dtype);
            gq.set_s("act", lp.q.act);
            if (gt_kern(*x, "gated_had_quant_i8g", gq, lp.q.dtype, nullptr, &L.k_gq) < 0) {
                RAD_WARN("rank %d: gpu tail off: card %d (%s) has no gated_had_quant_i8g row for n %lld "
                         "group %lld act '%s'; the tail takes no VRAM and serves nothing", rank_, dev,
                         props.arch, (long long)L.wmax, (long long)L.qgroup, lp.q.act.c_str());
                return;
            }
            /* Pre-warm every compact expert count gt_compact_ne() can return (1..32 exact for
             * decode, then multiples of 32 up to L.n_reg for wide prefill) so dispatch never
             * triggers Registry::resolve or rad_dev_alloc(scratch) on the hot path. */
            const int64_t prewarm_exact = std::min<int64_t>(L.n_reg - 1, 32);
            for (int64_t ne = 1; ne <= prewarm_exact; ++ne)
                gt_compact_kern(*x, L, l, ne, /*quiet=*/true);
            for (int64_t ne = 64; ne < L.n_reg; ne += 32)
                gt_compact_kern(*x, L, l, ne, /*quiet=*/true);
        }
    }

    /* ---- the fixed buffers FIRST, then the slab from what is left -----------------------------
     *
     * (review finding 13: the pass buffers, the tables and the pinned staging used to be allocated
     * outside the budget the reserve is supposed to honour, on a card that also drives a desktop.) */
    int64_t nmax = 0, wmax_all = 0, topk_max = 1;
    for (auto& [l, lp] : layers) {
        if (!lp.g.ok) continue;
        nmax = std::max(nmax, lp.g.n_embd);
        wmax_all = std::max(wmax_all, lp.g.wmax);
        topk_max = std::max(topk_max, lp.g.top_k);
    }
    x->row_l.resize(kCtMaxSlots);
    x->slot_l.resize(kCtMaxSlots);
    x->ew_l.resize(kCtMaxSlots);
    x->tok_map.assign(kCtMaxRows, 0);
    x->tok_cnt.assign(kCtMaxRows, 0);
    x->tok_cur.assign(kCtMaxRows, 0);
    x->tok_seen.assign(kCtMaxRows, 0);
    x->tmax = std::min<int64_t>(kCtMaxSlots, (int64_t)kCtMaxRows * topk_max) + topk_max;
    const int64_t nas_all = nmax / 128;
    const int64_t nqs_all = wmax_all / 128;
    const bool verify_room = x->verify > 0 && !x->check;
    /* The staged prefix's ceiling (GtPack): codes, scales, offsets, sorted rows, four compact
     * pointer tables, plus optional partial-gather CSR (tok_off, tok_ridx, tok_w). */
    const int64_t tab_pack = 4 * gt_pack16((int64_t)kCtMaxNe * 8);
    const int64_t gather_pack = gt_pack16(((int64_t)kCtMaxRows + 1) * 4) +
                                gt_pack16((int64_t)kCtMaxSlots * 2) +
                                gt_pack16((int64_t)kCtMaxSlots * 4);
    const int64_t pack_cap = x->tmax * nmax + x->tmax * nas_all * 4 +
                             ((int64_t)kCtMaxNe + 1) * 4 + x->tmax * 4 + tab_pack +
                             gather_pack + 128;
    const int64_t fixed_stage = pack_cap + (verify_room ? 2 * x->tmax * nmax * 2 : 0);
    {
        EngineScope plain(0, nullptr);
        x->act   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(pack_cap, align), RAD_MEM_DEVICE);
        x->egu   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(x->tmax * 2 * wmax_all * 2, align), RAD_MEM_DEVICE);
        x->q_q   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(x->tmax * wmax_all, align), RAD_MEM_DEVICE);
        x->q_s   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(x->tmax * nqs_all * 4, align), RAD_MEM_DEVICE);
        x->y_out = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(x->tmax * nmax * 2, align), RAD_MEM_DEVICE);
        x->done_cnt = (uint64_t)(uintptr_t)rad_dev_alloc(256, RAD_MEM_DEVICE);
        x->stage_bytes = align_up(fixed_stage, (int64_t)RAD_ALIGN_UNIT);
        x->stage = rad_dev_alloc(x->stage_bytes, RAD_MEM_HOST_PINNED);
        x->tab_off = pack_cap;
    }
    x->box = (GtBox*)rad_dev_alloc((int64_t)sizeof(GtBox), RAD_MEM_HOST_PINNED);
    x->gmeta = (GtOutMeta*)rad_dev_alloc((int64_t)sizeof(GtOutMeta), RAD_MEM_HOST_PINNED);
    x->gdone = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->gchk = (GtCheck*)rad_dev_alloc(sizeof(GtCheck), RAD_MEM_HOST_PINNED);
    if (!x->act || !x->egu || !x->q_q || !x->q_s || !x->y_out || !x->done_cnt ||
        !x->stage || !x->box || !x->gmeta || !x->gdone || !x->gchk) {
        RAD_WARN("rank %d: gpu tail off: card %d or the host refused the tail's buffers", rank_, dev);
        return;
    }
    std::memset(x->stage, 0, (size_t)x->stage_bytes);
    std::memset(x->box, 0, sizeof(GtBox));
    std::memset(x->gmeta, 0, sizeof(GtOutMeta));
    std::memset(x->gdone, 0, 64);
    std::memset(x->gchk, 0, sizeof(GtCheck));
    if (rad_stream_create(&x->stream, 0) < 0 || !x->stream) {
        RAD_WARN("rank %d: gpu tail off: no stream on card %d", rank_, dev);
        return;
    }
    /* Optional PCIe P2P direct D2H: let the tail card write reduced bf16 rows and publish gdone
     * directly into the rank card's VRAM (8 MiB for n_embd=2048), eliminating the rank card's
     * PCIe readback at merge (~400 us/layer on prefill). Cleanly falls back to pinned host plane
     * when peer access is unavailable or VRAM is tight. */
    if (x->p2p_enable && x->d2h_mode > 0 && dev != device_ && dev_peer_access(dev, device_) == 1 &&
        rad_dev_enable_peer(dev, device_) == 0) {
        rad_dev_set(device_);
        const int64_t p2p_bytes = align_up((int64_t)kCtMaxRows * nmax * 2, (int64_t)RAD_ALIGN_UNIT);
        auto* pp = (uint16_t*)rad_dev_alloc_peer(p2p_bytes);
        auto* pg = (uint32_t*)rad_dev_alloc_uncached(64);
        if (pp && pg && rad_memset_async(pg, 0, 64, stream_) == 0 && rad_stream_sync(stream_) == 0) {
            x->p2p_plane = pp;
            x->p2p_gdone = pg;
            RAD_INFO("rank %d: gpu tail: P2P direct D2H armed (card %d -> card %d VRAM, %s)",
                     rank_, dev, device_, humanb(p2p_bytes).c_str());
        } else {
            if (pp) rad_dev_free(pp, RAD_MEM_DEVICE);
            if (pg) rad_dev_free_uncached(pg);
        }
        rad_dev_set(dev);
    }
    if (rad_memset_async((void*)(uintptr_t)x->done_cnt, 0, 256, x->stream) < 0 ||
        rad_stream_sync(x->stream) < 0) {
        RAD_WARN("rank %d: gpu tail off: failed to clear completion counter on card %d", rank_, dev);
        return;
    }

    /* What is left after the fixed buffers for the slab. */
    RadDeviceProps after{};
    rad_dev_props(dev, &after);
    const int64_t fixed_used = (props.vram_free > after.vram_free) ? props.vram_free - after.vram_free : 0;
    int64_t budget = after.vram_free - reserve;
    const int64_t want_mib = std::max<int64_t>(0, o.budget_mib);
    if (want_mib > 0 && want_mib * kMiB < budget) budget = want_mib * kMiB;
    if (budget <= 0) {
        RAD_WARN("rank %d: gpu tail off: card %d (%s) has %s free after the tail's own buffers "
                 "(%s) and the %lld MiB reserve", rank_, dev, props.arch, humanb(after.vram_free).c_str(),
                 humanb(fixed_used).c_str(), (long long)reserve_mib);
        return;
    }

    /* The pick: hottest first, and an expert that does not fit does not end the list -- per-layer
     * widths are legal, so a wide expert early in the ranking must not starve the narrow ones behind
     * it (review finding 14). One guard slot is reserved before the first pick. */
    int64_t spend = align_up(stride_max, align);
    const int64_t cap = std::max<int64_t>(0, o.max_experts);
    int64_t taken = 0, too_big = 0;
    for (const GtCand& c : cands) {
        if (cap > 0 && taken >= cap) break;
        const GtGeom& g = layers[c.layer].g;
        const int64_t s = slot_of(g, nullptr);
        if (spend + s > budget) { ++too_big; continue; }
        spend += s;
        ++taken;
        x->layers[(size_t)c.layer].slot.resize((size_t)g.n_reg, -1);
        x->layers[(size_t)c.layer].slot[(size_t)c.expert] = -2;   /* "picked"; numbered below */
    }
    if (taken == 0) {
        RAD_WARN("rank %d: gpu tail off: the %s budget does not hold one expert of %s", rank_,
                 humanb(budget).c_str(), humanb(stride_max).c_str());
        return;
    }
    /* THE PLAN DOES NOT LIE: every claimed expert mirrors, or the tail does not open. A claim the
     * slab cannot back is an expert the plan took out of the host pool (`rung > 0`, no pool slot,
     * no slab slot either): nothing holds it, so it would be read from the container for the life
     * of the process while the plan says it is on this card. The reserve pads its estimate by
     * 4 KiB a slot, so a claim that does not fit here is a disagreement between the plan's card
     * and this one, not a rounding. */
    if (too_big > 0) {
        RAD_ERR("rank %d: gpu tail: %lld of the plan's %zu claimed experts do not fit card %d's %s "
                "(%s was reserved for the slab), so the plan and the card disagree; lower "
                "gpu-tail-memory-mib or gpu-tail-headroom-mib", rank_, (long long)too_big,
                o.claim->size(), dev, humanb(budget).c_str(),
                humanb(o.slab_bytes > 0 ? o.slab_bytes : budget).c_str());
        return;
    }
    /* NO CLAIM MAY BE LEFT UNPICKED, and the pick can stop early: every claim was marked `-2`
     * above, and the fill mirrors whatever still carries that mark -- at `L.base + slot * stride`
     * for a slot the pick never numbered, i.e. PAST THE SLAB'S END, through a device-side copy no
     * bounds check sees. The one thing that stops the pick early is RADIANCE_GPU_TAIL_MAX_EXPERTS,
     * and the plan already took every claimed expert out of the host pool, so the two disagree and
     * this run cannot hold them either. */
    if ((int64_t)cands.size() != taken) {
        RAD_ERR("rank %d: gpu tail: the plan claimed %zu experts and the pick took %lld "
                "(RADIANCE_GPU_TAIL_MAX_EXPERTS %lld); the ones it did not take have no host-pool copy "
                "either, so raise RADIANCE_GPU_TAIL_MAX_EXPERTS to at least %zu or unset it", rank_,
                cands.size(), (long long)taken, (long long)cap, cands.size());
        return;
    }
    {
        EngineScope plain(0, nullptr);
        const int64_t slab_bytes = align_up(spend, (int64_t)RAD_ALIGN_UNIT);
        x->slab = (uint64_t)(uintptr_t)rad_dev_alloc(slab_bytes, RAD_MEM_DEVICE);
        if (!x->slab) {
            RAD_WARN("rank %d: gpu tail off: card %d could not hold %s for the slab", rank_, dev,
                     humanb(slab_bytes).c_str());
            return;
        }
        x->slab_bytes = slab_bytes;
    }
    x->stride = stride_max;

    /* ---- the decode's workspace: one staging buffer and one scratch, allocated ONCE -----------
     *
     * gt_convert_run allocates nothing (property 3), so the tail converts 1935 experts with one
     * allocation: `conv_stage` is the expert's four parts as the decode writes them (packed, the
     * slot's 256-byte alignment is the CALLER's business, so the four parts are copied separately),
     * `conv_scratch` is the worst working set over the table's rows. The buffer is reusable only
     * because every expert that decodes is followed by a stream sync before the next decode writes
     * a byte of it: the four copies that read it are ASYNC, and a decode that reused it under them
     * would put a later layer's expert into an earlier slot, silently, at a rate set by PCIe. */
    void* conv_stage = nullptr;
    void* conv_scratch = nullptr;
    int64_t conv_stage_bytes = 0, conv_scratch_bytes = 0;
    /* The decode's working set is host memory allocated below and needed only while the mirror
     * fills: 13 error paths leave this function between here and the fill's end, and each used to
     * leak it. One guard, freed on every exit. */
    struct FreeConv {
        void* a = nullptr;
        void* b = nullptr;
        ~FreeConv() { std::free(a); std::free(b); }
    } conv_free;
    int64_t at = 0, mirrored = 0, dropped = 0;
    const char* drop_why = "";
    if (n_kind[1] + n_kind[2] > 0) {
        for (auto& [l, lp] : layers) {
            if (!lp.g.ok) continue;
            for (int cls = 0; cls < 2; ++cls) {
                const int64_t fc = cls ? lp.g.wq1 : lp.g.wq0;
                const GtConvExpertLayout lay =
                    gt_convert_expert_layout(lp.g.n_embd, fc, lp.g.parts);
                conv_stage_bytes = std::max(conv_stage_bytes, lay.total);
                /* A relayed slot is staged the same way: its parts are the declared stored bytes,
                 * which is the slot's own footprint. */
                if (lp.g.src == GT_SRC_RELAY)
                    conv_stage_bytes = std::max(conv_stage_bytes, slot_of(lp.g, nullptr));
                conv_scratch_bytes = std::max(conv_scratch_bytes, lay.scratch);
                for (int p = 0; p < 2; ++p) {
                    const int64_t rows = p ? lp.g.n_embd : lp.g.parts * fc;
                    const int64_t cols = p ? fc : lp.g.n_embd;
                    int n_live = 0;
                    const GtCodec* const* tab = gt_convert_codecs(&n_live);
                    for (int i = 0; i < n_live; ++i)
                        conv_scratch_bytes =
                            std::max(conv_scratch_bytes, gt_convert_scratch(tab[i], rows, cols));
                }
            }
        }
        if (conv_stage_bytes <= 0) {
            RAD_WARN("rank %d: gpu tail off: a decodable expert has no layout at this geometry",
                     rank_);
            return;
        }
        conv_stage = conv_free.a = std::malloc((size_t)align_up(conv_stage_bytes, 4096));
        if (conv_scratch_bytes > 0)
            conv_scratch = conv_free.b = std::malloc((size_t)align_up(conv_scratch_bytes, 4096));
        if (!conv_stage || (conv_scratch_bytes > 0 && !conv_scratch)) {
            RAD_WARN("rank %d: gpu tail off: no host memory for the decode's staging (%s + %s)",
                     rank_, humanb(conv_stage_bytes).c_str(),
                     humanb(conv_scratch_bytes).c_str());
            return;
        }
        RAD_INFO("rank %d: gpu tail: %s of staging and %s of scratch for the decode, allocated once",
                 rank_, humanb(conv_stage_bytes).c_str(), humanb(conv_scratch_bytes).c_str());
    }
    GtConvertTally tally;
    for (auto& [l, lp] : layers) {
        GtLayer& L = x->layers[(size_t)l];
        if (!lp.g.ok) continue;
        /* The pre-flight resolves this layer's three rows or refuses the tail; a layer it skipped
         * has no row to mirror, whatever its claim says. */
        if (L.k_gu < 0 || L.k_dn < 0 || L.k_gq < 0) {
            /* NOT A WARNING. A claimed expert's bytes are not in the host pool any more (the plan
             * netted them), so one the slab does not hold has no address at all -- and a pass that
             * routes it would read the mover's zero region. It counts as dropped, and the check
             * below refuses to arm on any dropped claim: better a refused start than a plausible
             * zero. */
            for (int32_t& sl : L.slot) if (sl != -1) { sl = -1; ++dropped; }
            if (!drop_why || !*drop_why) drop_why = "the layer has no resolved row";
            continue;
        }
        bool any = false;
        for (int32_t sl : L.slot)
            if (sl != -1) { any = true; break; }
        if (!any) continue;
        const GtGeom& g = lp.g;      /* the geometry L already carries (pre-flight) */
        int64_t off4[4] = { 0, 0, 0, 0 };
        const int64_t s = slot_of(g, off4);
        L.stride = s;
        L.base = x->slab + (uint64_t)at;
        for (int k = 0; k < 4; ++k) L.poff[k] = off4[k];

        /* The slot's four regions, as gt_slot_regions laid them out for THIS layer's source: the
         * stored planes for a native mirror, the logical form for a decoded one. Every expert of
         * the layer shares the layout, so it is computed once here. */
        int64_t region_sz[4];
        gt_slot_regions(g, region_sz, nullptr);
        L.slot_read_bytes = region_sz[0] + region_sz[1] + region_sz[2] + region_sz[3];

        /* Assign this layer's slots in expert order and copy the four parts of each. */
        int32_t next = 0;
        for (int64_t e = 0; e < g.n_reg; ++e) {
            if (L.slot[(size_t)e] != -2) continue;
            const int64_t fc = (e & 1) ? g.wq1 : g.wq0;
            auto ui = lp.unit_of.find((int32_t)e);
            if (ui == lp.unit_of.end()) {
                L.slot[(size_t)e] = -1; ++dropped; drop_why = "no unit in the plan"; continue;
            }
            const MoveUnit& u = o.plan->units[(size_t)ui->second];
            /* The expert's four declared weights, in (gate_up codes, scales, down codes, scales)
             * order, identified by dtype and stored size as ct_bind does -- the declaration's slot
             * numbering is the architecture's business, not the tail's. Two independent statements
             * of the sizes: the layer's per-class regions (which the slot was laid out with) and the
             * unit's own declared bytes (which is exactly what the copy moves). A part whose
             * declared bytes do not fit its region refuses that expert, with a reason and a count,
             * instead of a silent drop (review finding 12). */
            GtParts own;
            int64_t own_fc = 0;
            const bool own_ok = gt_parts_decl(*program_, u, &own, &own_fc);
            if (own_ok && own_fc != fc) {
                L.slot[(size_t)e] = -1; ++dropped;
                drop_why = "the unit's declared width is not its class's"; continue;
            }
            /* The part's stored bytes are the region it was matched to (a part is identified by
             * exactly that size above), so the fit is already stated by the match; only a broken
             * declaration -- a weight that states no bytes at all -- is refused here. */
            rad_weight parts[4] = { 0, 0, 0, 0 };
            bool usable = gt_part_weights(*program_, u, parts);
            void* src[4] = { nullptr, nullptr, nullptr, nullptr };
            int64_t want[4] = { 0, 0, 0, 0 };
            bool in_pool[4] = { false, false, false, false };
            /* The sentence of whichever resolution below refuses this expert; it is read by the
             * drop report at the bottom of the expert loop, so it must outlive both. */
            std::string cwy;
            /* The row that will run must be able to READ these planes (gt_row_reads: the engine's own
             * admission test, per expert). The op's schema takes the codes then the scales, which is
             * the order `parts` is in; the operand only matters to a row that has a layout hook, and
             * a hook-bearing form is refused below anyway. Whether the part's address lies in the
             * host pool is RECORDED rather than required: an expert the plan took out of the pool
             * for this tail has no pool address at all, and refusing it here would refuse the very
             * experts the tail was reserved for. */
            const GtKern& kgu_r = *x->kerns[(size_t)L.k_gu];
            const GtKern& kdn_r = *x->kerns[(size_t)L.k_dn];
            std::string rw;
            /* The four parts' declared bytes FIRST, for every part: the admission loop below stops
             * at the first part that is not a byte copy, and the relay that follows it needs all
             * four sizes, not the ones the loop happened to reach. */
            for (int k = 0; k < 4 && usable; ++k) {
                const WeightInfo& wi = program_->weights[(size_t)parts[(size_t)k]];
                want[k] = gt_part_bytes(wi);
                if (want[k] <= 0 || (!L.laid4[k] && !L.decoded && want[k] > region_sz[k]))
                    usable = false;
            }
            for (int k = 0; k < 4 && usable; ++k) {
                const WeightInfo& wi = program_->weights[(size_t)parts[(size_t)k]];
                src[k] = resolve_weight(parts[(size_t)k]);
                in_pool[k] = src[k] != nullptr &&
                             gt_in_pool((uint64_t)(uintptr_t)src[k], lo, hi, n_pool);
                RadLayout lf{};
                const int form = gt_row_form(k < 2 ? kgu_r : kdn_r, wi,
                                             gt_moe_operand((int)(e & 1), k & 1), &lf);
                if (form != RAD_E_UNSUPPORTED) {
                    /* Laid out, refused, or an error: either way this part is not a byte copy. The
                     * relay below is where a laid part belongs. */
                    usable = false;
                    rw = form == RAD_OK ? "the row lays this part out" : "the row cannot read its stored form";
                    break;
                }
            }
            /* ---- a part with no pool copy comes from the CONTAINER -----------------------------
             *
             * A NETTED expert has no pool copy at all: the plan took its unit out of the host pool
             * for this tail (MoveUnit::tail, on the file tier), and the container's plane IS its
             * stored form -- that is what MoveUnit::file_direct means -- so there is no host
             * address to insist on. So every part is resolved from the container here, by the same
             * gt_conv_planes call the decode below uses: the native path and the decode then cannot
             * disagree about WHERE an expert's bytes are, which is the only reason one function
             * serves both. */
            auto from_container = [&](int k) -> bool {
                if (!parts[(size_t)k]) {
                    /* Handle 0 means "no weight", and weights[0] is a real but DIFFERENT weight: a
                     * part the unit does not declare cannot be resolved from anywhere. */
                    cwy = "the unit declares no weight for this part";
                    return false;
                }
                const WeightInfo& wi = program_->weights[(size_t)parts[(size_t)k]];
                if (!o.file) {
                    cwy = "the container is not open, so this part has no source";
                    return false;
                }
                if (wi.n_sel != 1) {
                    cwy = "the part selects " + std::to_string(wi.n_sel) +
                          " planes, and only a single-plane selection is an expert's stored form";
                    return false;
                }
                /* THE PLANE IS THE WEIGHT'S SELECTION, NOT THE ENCODING'S ORDER. A routed expert's
                 * entry carries one plane a projection part -- the int8 codes and the bf16 scales
                 * -- and each declared weight takes the one it wants with `sel`, which for a scale
                 * part is plane 1. `gt_conv_planes` cannot answer this question and must not be
                 * asked to: its contract is the ENCODING's planes in encoding order, because that
                 * is what a decode reads (gtconvert.h, GtConvIn::plane). A copy addressed like a
                 * decode reads the codes as scales -- measured, and the whole of the wrong tokens:
                 * 32 KiB of int8 codes in a 32 KiB scale region dequantises the gate_up to inf.
                 * The engine's own loader addresses a Mapped/SSD weight the same way this does
                 * (core/engine_load.cpp, `w.ptr = file_->data(file_->plane(*e, w.sel[0]))`). */
                const RadFileEntry* fe = o.file->find(wi.source);
                if (!fe) {
                    cwy = "the container's entry for this part is not in the directory";
                    return false;
                }
                if (wi.sel[0] < 0 || (uint32_t)wi.sel[0] >= fe->n_planes) {
                    cwy = "the part selects a plane its container entry does not carry";
                    return false;
                }
                const RadFilePlane& pp = o.file->plane(*fe, wi.sel[0]);
                /* The invariant engine_load.cpp makes for a Mapped weight, and the one whose
                 * absence let 32 KiB of codes land in a 32 KiB scale region without a word: the
                 * plane a weight selects IS its stored form, so its length is the length the slot
                 * reserved. */
                if ((int64_t)pp.bytes != want[k]) {
                    cwy = "the part's selected plane is " + std::to_string(pp.bytes) +
                          " bytes and the slot reserved " + std::to_string(want[k]);
                    return false;
                }
                src[k] = (void*)(uintptr_t)o.file->data(pp);
                return true;
            };
            if (usable && !(in_pool[0] && in_pool[1] && in_pool[2] && in_pool[3])) {
                for (int k = 0; k < 4 && usable; ++k) usable = from_container(k);
            }
            /* ---- or DECODE it, when the pool's image is a form the tail's row cannot read -----
             *
             * The slab is a cache of a form the card can compute, not a copy of the container's
             * bytes: an expert whose two projections are a decodable form is read from the
             * CONTAINER's planes (the pool holds the rank card's kernel's relaid image of it,
             * which is nobody else's form), decoded into the int8 shape the tail's row reads, and
             * copied into the slot part by part. A projection that is already the row's form is
             * still copied from where it lies -- the pool's slot, or the container's plane when the
             * plan took the expert out of the pool for this tail -- because the two projections are
             * decided apart and a layer may take one of each. */
            /* ---- or RELAY it: the row wants its own arrangement and the hook makes it ----------
             *
             * A trellis-coded projection is not the kernel's bytes, but it is the kernel's FORM: the
             * row's `relayout` reads the encoding's planes and writes the units the kernel decodes,
             * once, here, into the slot -- which is exactly what the rank card's loader does for the
             * same expert before that card can read it. So the slab holds the row's own image at the
             * declared `stored_bytes` (2.4 MiB an expert on qwen3.8, against 4.8 for the int8 decode),
             * the launch's tables carry the hook's dtype, and the arithmetic is the RANK's row, not a
             * re-quantisation of it.
             *
             * The hook takes a projection's planes JOINED -- a trellis is `codes,trellis,trellis.mad`
             * as one weight -- so the source is every plane the weight selects, addressed by `sel`,
             * and `from_container`'s single-plane rule is not the question here. */
            void* csrc[4] = { nullptr, nullptr, nullptr, nullptr };
            int64_t clen[4] = { 0, 0, 0, 0 };
            bool relayed = false;
            if (!usable && lp.g.src == GT_SRC_RELAY) {
                void* rsrc[4] = { nullptr, nullptr, nullptr, nullptr };
                int64_t rlen[4] = { 0, 0, 0, 0 };
                bool ok = true;
                for (int k = 0; k < 4 && ok; ++k) {
                    if (!L.laid4[k]) continue;          /* the other projection is a plain copy */
                    if (!parts[(size_t)k]) { cwy = "the unit declares no weight for this part"; ok = false; break; }
                    const WeightInfo& wi = program_->weights[(size_t)parts[(size_t)k]];
                    const RadFileEntry* fe = o.file ? o.file->find(wi.source) : nullptr;
                    if (!fe) { cwy = "the container's entry for a laid-out part is not open"; ok = false; break; }
                    /* The parts a projection is split into: a trellis's codes are three planes of
                     * its encoding as ONE weight, its scales two more as another, so the source is
                     * every plane the weight SELECTS (sel), not every plane the encoding has. */
                    const int npl = wi.n_sel;
                    if (npl <= 0 || npl > RAD_ENC_MAX_PLANES) {
                        cwy = "a laid-out part selects no plane";
                        ok = false; break;
                    }
                    RadTensor pt[RAD_ENC_MAX_PLANES];
                    weight_planes(wi, pt);
                    for (int j = 0; j < npl; ++j) {
                        if (wi.sel[j] < 0 || (uint32_t)wi.sel[j] >= fe->n_planes) {
                            cwy = "a laid-out part selects a plane its entry does not carry";
                            ok = false; break;
                        }
                        pt[j].data = (void*)(uintptr_t)o.file->data(o.file->plane(*fe, wi.sel[j]));
                    }
                    if (!ok) break;
                    if (want[k] != L.pb4[k]) {
                        cwy = "the row lays this part out in " + std::to_string(L.pb4[k]) +
                              " bytes and the slot declares " + std::to_string(want[k]);
                        ok = false; break;
                    }
                    const GtExpertGeom eg = gt_expert_geom(g, fc);
                    const Geometry gg = (k < 2) ? gt_gu_geometry(eg) : gt_dn_geometry(eg);
                    const GtKern& kr = (k < 2) ? kgu_r : kdn_r;
                    const RadKernelInfo* ki = kr.r.row ? kr.r.row->info : nullptr;
                    if (!ki || !ki->relayout) { cwy = "the row that will read this part lays nothing out"; ok = false; break; }
                    void* const dst = (int8_t*)conv_stage + off4[k];
                    const int rc = ki->relayout(gg.params(), gg.n_params(),
                                                gt_moe_operand((int)(e & 1), k & 1), &wi.enc, wi.sel,
                                                pt, wi.n_sel, dst, want[k]);
                    if (rc != RAD_OK) {
                        cwy = std::string("the row could not lay out a part: ") + rad_strerror(rc);
                        ok = false; break;
                    }
                    rsrc[k] = dst;
                    rlen[k] = want[k];
                }
                /* The parts the row reads where they lie are still copies, and a netted expert has
                 * no pool address for them: the container's plane is the source, as in `usable`. */
                for (int k = 0; k < 4 && ok; ++k)
                    if (!L.laid4[k] && !src[k]) ok = from_container(k);
                if (!ok && !cwy.empty()) cwy = "relay: " + cwy;
                if (ok) {
                    relayed = true;
                    for (int k = 0; k < 4; ++k) {
                        if (L.laid4[k]) { csrc[k] = rsrc[k]; clen[k] = rlen[k]; }
                        else { csrc[k] = src[k]; clen[k] = want[k]; }
                    }
                }
            }
            const GtConvExpertLayout lay = gt_convert_expert_layout(g.n_embd, fc, g.parts);
            bool converted = false;
            const GtCodec* crow[2] = { nullptr, nullptr };
            if (!usable && !relayed && conv_stage) {
                GtProj pgu, pdn;
                if (gt_proj_of(*program_, u, g.n_embd, fc, g.parts, &pgu, &pdn)) {
                    const GtProj proj[2] = { pgu, pdn };
                    GtConvVerdict pv[2] = { GT_CONV_NONE, GT_CONV_NONE };
                    bool ok = lay.total > 0;
                    for (int p = 0; p < 2 && ok; ++p) {
                        const WeightInfo& wi = program_->weights[(size_t)proj[p].w];
                        pv[p] = gt_convert_can(&wi.enc, proj[p].rows, proj[p].cols, &crow[p], &cwy);
                        if (pv[p] == GT_CONV_NONE) { ok = false; break; }
                        if (lay.bytes[2 * p] != region_sz[2 * p] ||
                            lay.bytes[2 * p + 1] != region_sz[2 * p + 1]) {
                            cwy = "the decoded parts are not the slot's regions";
                            ok = false;
                            break;
                        }
                        if (pv[p] == GT_CONV_NATIVE) {
                            /* Its own two parts are already the row's form, but the plan may have
                             * taken this expert out of the pool for the tail: such a projection
                             * can now live ONLY in the container, so it is resolved there -- by
                             * the same call the decode's own source uses -- instead of being
                             * refused. A part that still has its pool address stays where it is. */
                            if (want[2 * p] != lay.bytes[2 * p] ||
                                want[2 * p + 1] != lay.bytes[2 * p + 1]) {
                                cwy = "a native projection of a mixed expert is not the slot's "
                                      "regions";
                                ok = false;
                                break;
                            }
                            for (int k = 2 * p; k < 2 * p + 2 && ok; ++k)
                                if (!in_pool[k]) ok = from_container(k);
                        }
                    }
                    if (ok) {
                        for (int p = 0; p < 2 && ok; ++p) {
                            const WeightInfo& wi = program_->weights[(size_t)proj[p].w];
                            if (pv[p] == GT_CONV_NATIVE) {
                                csrc[2 * p]     = src[2 * p];
                                csrc[2 * p + 1] = src[2 * p + 1];
                                clen[2 * p]     = want[2 * p];
                                clen[2 * p + 1] = want[2 * p + 1];
                                continue;
                            }
                            const void* plane[RAD_ENC_MAX_PLANES] = { nullptr };
                            if (!gt_conv_planes(o.file, wi, plane, wi.enc.n_planes, &cwy)) {
                                ok = false;
                                break;
                            }
                            GtConvIn in;
                            in.enc = &wi.enc;
                            in.rows = proj[p].rows;
                            in.cols = proj[p].cols;
                            in.plane = plane;
                            GtConvOut out;
                            out.codes = (int8_t*)conv_stage + lay.off[2 * p];
                            out.scales = (uint16_t*)((int8_t*)conv_stage + lay.off[2 * p + 1]);
                            out.scratch = conv_scratch;
                            GtConvStat st;
                            if (gt_convert_run(crow[p], &in, &out, false, &st, &cwy) != RAD_OK) {
                                ok = false;
                                break;
                            }
                            gt_convert_tally_add(&tally, crow[p], st);
                            csrc[2 * p]     = out.codes;
                            csrc[2 * p + 1] = out.scales;
                            clen[2 * p]     = lay.bytes[2 * p];
                            clen[2 * p + 1] = lay.bytes[2 * p + 1];
                        }
                        converted = ok;
                    }
                }
                if (converted) gt_convert_tally_expert(&tally);
            }
            if (!usable && !converted && !relayed) {
                L.slot[(size_t)e] = -1; ++dropped;
                drop_why = !cwy.empty()
                               ? "the decode refused it"
                               : rw.empty() ? "its four parts do not resolve in the pool at their declared sizes"
                                            : "the row cannot read its stored form";
                if (dropped == 1)
                    RAD_WARN("rank %d: gpu tail: layer %d expert %lld is refused, not mirrored: %s",
                             rank_, l, (long long)e,
                             !cwy.empty() ? cwy.c_str() : (rw.empty() ? drop_why : rw.c_str()));
                continue;
            }
            const int64_t slot = next++;
            L.slot[(size_t)e] = (int32_t)slot;
            const uint64_t slot_base = L.base + (uint64_t)(slot * s);
            /* FOUR copies, never one flat blob: the slot's parts are 256-byte aligned and the
             * decode's output is packed, so a single copy of `lay.total` would put every part after
             * the first at the wrong offset (and the scale plane is bf16 BIT PATTERNS, which must
             * travel as it was written). */
            const bool staged = converted || relayed;
            for (int k = 0; k < 4; ++k) {
                void* const s_k = staged ? csrc[k] : src[k];
                const int64_t n_k = staged ? clen[k] : want[k];
                if (rad_memcpy_async((void*)(uintptr_t)(slot_base + (uint64_t)off4[k]), s_k, n_k,
                                     x->stream) < 0) {
                    RAD_WARN("rank %d: gpu tail off: copying expert %lld of layer %d failed", rank_,
                             (long long)e, l);
                    return;
                }
            }
            if (staged) {
                /* THE hazard gtconvert.h's contract names: the four copies above are ASYNC and
                 * read the staging buffer, which the next expert's decode or relay writes. 0.19 ms
                 * once an expert is the price; without it a later layer's expert lands in an
                 * earlier slot at a rate set by PCIe timing, with no error anywhere. */
                if (rad_stream_sync(x->stream) < 0) {
                    RAD_WARN("rank %d: gpu tail off: the staging's copies did not complete", rank_);
                    return;
                }
                if (converted) ++x->st.conv_experts;
                else ++x->st.relay_experts;
            } else {
                ++x->st.native_experts;
            }
            ++mirrored;
        }
        if (next == 0) { L.bound = false; continue; }
        /* At least one expert of this layer is resident: this layer is the tail's, and ct_post may
         * hand it rows (it reads the same fact out of the published slot map). Without this the tail
         * arms, is never asked, and the run looks like a working tail that computes nothing. */
        L.bound = true;
        at += s * next;
        /* The three kernels are already resolved (the pre-flight above): resolution has no
         * per-layer state, only the geometry, and the cache is keyed on it. */
        if (L.k_gu < 0 || L.k_dn < 0 || L.k_gq < 0) {
            RAD_WARN("rank %d: gpu tail off: layer %d has no resolved kernel by the time its slab is "
                     "laid out", rank_, l);
            return;
        }
    }
    /* A CLAIMED EXPERT THE SLAB CANNOT HOLD HAS NO HOME AT ALL. The plan took its bytes out of the
     * host pool before that pool was allocated (gt_reserve, engine_bringup.cpp), so there is no
     * copy to fall back on: an expert dropped here would be read from the container on every pass
     * that routes it, at drive speed, for the life of the process. That is not a degradation to
     * absorb quietly -- it is the plan's promise broken -- so the tail refuses to arm and the
     * bring-up stops with the reason (engine_bringup.cpp turns this into an error). */
    if (dropped > 0 || too_big > 0) {
        RAD_ERR("rank %d: gpu tail: the plan reserved %lld experts for card %d, and %lld of them "
                "cannot be mirrored (last reason: %s; %lld more did not fit the slab). Their bytes "
                "are not in the host pool any more, so leaving them unmirrored would read them from "
                "the container on every pass. Raise gpu-tail-memory-mib, "
                "or clear gpu-tail to run without the tail",
                rank_, (long long)o.claim->size(), dev, (long long)dropped, drop_why,
                (long long)too_big);
        return;
    }
    if (mirrored == 0) {
        RAD_WARN("rank %d: gpu tail off: none of the plan's claimed experts could be mirrored",
                 rank_);
        return;
    }
    if (rad_stream_sync(x->stream) < 0) {
        RAD_WARN("rank %d: gpu tail off: the mirror did not complete on card %d", rank_, dev);
        return;
    }

    /* ---- prove the copy, before any expert is computed -------------------------------------
     *
     * Everything the tail does rests on card 1 reading the host pool at a host address and on the
     * bytes it copied being the bytes it reads (review section B item 1). The first mirrored expert's
     * gate_up codes are read back from the slab and compared with the pool, at load, where a failure
     * is a line instead of a wrong number. */
    {
        int v_layer = -1;
        int64_t v_expert = -1;
        for (int l = 0; l < kCtMaxLayers && v_layer < 0; ++l) {
            const GtLayer& L = x->layers[(size_t)l];
            if (!L.bound) continue;
            for (int64_t e = 0; e < L.n_reg; ++e)
                if (L.slot[(size_t)e] >= 0) { v_layer = l; v_expert = e; break; }
        }
        if (v_layer >= 0) {
            GtLayer& L = x->layers[(size_t)v_layer];
            GtGeom& g = layers[v_layer].g;
            const MoveUnit& u = o.plan->units[(size_t)layers[v_layer].unit_of[v_expert]];
            /* A DECODED or RELAID slot is not its source: the bytes in it are the codec's output or
             * the row's own arrangement, so a byte-for-byte comparison with the container's planes
             * would refuse a correct mirror. Both have their own proof -- the decode's tally, and
             * the row's hook having produced the layout the launch's tensors declare -- and the
             * CHECK pass compares the slot's arithmetic against the rank card's, which is the
             * assertion that matters. This check covers the copy that is a copy. */
            const bool laid = L.laid4[0] || L.laid4[1] || L.laid4[2] || L.laid4[3];
            if (L.decoded || laid) {
                RAD_INFO("rank %d: gpu tail: layer %d's slab holds %s of its sources, so the "
                         "byte-for-byte check does not apply%s", rank_, v_layer,
                         L.decoded ? "a decode" : "the row's own layout of the bytes",
                         o.check ? " (the CHECK pass owns it)" : "");
            } else {
            int64_t off4[4] = { 0, 0, 0, 0 };
            slot_of(g, off4);
            /* EVERY PART, not just the codes. A slot holds four regions an expert (gate_up codes,
             * gate_up scales, down codes, down scales) and a wrong SCALE region is the silent kind
             * of wrong: int8 codes read back as bf16 scales dequantise to inf, which reaches the
             * plane as NaN and turns every later token into 0. So each part is identified the way
             * the fill identifies it -- dtype and declared shape against the region -- read back
             * through the card and compared with the same source the fill copied from. */
            /* THE SAME FOUR PARTS THE FILL COPIED (gt_part_weights), never a dtype-and-shape
             * search: a 4-bit container's parts are not I8/BF16 and every plane carries a
             * layout_tag, so the search found nothing and this check refused a correct mirror. */
            const char* part_name[4] = { "gate_up codes", "gate_up scales", "down codes",
                                         "down scales" };
            rad_weight pwt[4] = { 0, 0, 0, 0 };
            if (!gt_part_weights(*program_, u, pwt)) {
                RAD_WARN("rank %d: gpu tail: the slab's slot of layer %d expert %lld has no four "
                         "parts to check", rank_, v_layer, (long long)v_expert);
                return;
            }
            int n_parts_ok = 0;
            for (int k = 0; k < 4; ++k) {
                const rad_weight pw_w = pwt[k];
                const char* vsrc = nullptr;
                const void* srch = nullptr;
                int64_t srcl = 0;
                if (pw_w) {
                    const WeightInfo& wi = program_->weights[(size_t)pw_w];
                    srcl = gt_part_bytes(wi);
                    const void* pw = resolve_weight(pw_w);
                    if (pw && gt_in_pool((uint64_t)(uintptr_t)pw, lo, hi, n_pool)) {
                        srch = pw;
                        vsrc = "the host pool";
                    } else {
                        /* THE SAME SELECTION THE FILL USED, and that is the point of this branch:
                         * a comparator that resolves its reference the way the writer resolved its
                         * source compares nothing -- it certifies whatever the writer wrote. This
                         * check read the encoding's plane 0 while the fill copied plane 0 too, so
                         * it passed while 32 KiB of codes sat in the scale region; the two must
                         * agree on `sel`, and on nothing less than it. */
                        const RadFileEntry* vfe = o.file ? o.file->find(wi.source) : nullptr;
                        if (vfe && wi.n_sel == 1 && wi.sel[0] >= 0 &&
                            (uint32_t)wi.sel[0] < vfe->n_planes) {
                            const RadFilePlane& vp = o.file->plane(*vfe, wi.sel[0]);
                            srch = o.file->data(vp);
                            vsrc = "the container";
                        }
                    }
                }
                if (!srch || srcl <= 0) {
                    RAD_WARN("rank %d: gpu tail: the slab's %s of layer %d expert %lld has no "
                             "source to verify against", rank_, part_name[k], v_layer,
                             (long long)v_expert);
                    return;
                }
                const int64_t n = std::min<int64_t>(srcl, 4096);
                const uint64_t dst = L.base +
                                     (uint64_t)((int64_t)L.slot[(size_t)v_expert] * L.stride) +
                                     (uint64_t)off4[k];
                int8_t* back = (int8_t*)x->stage;
                if (rad_memcpy_async(back, (void*)(uintptr_t)dst, n, x->stream) != 0 ||
                    rad_stream_sync(x->stream) != 0) {
                    RAD_WARN("rank %d: gpu tail: could not read the slab's %s back", rank_,
                             part_name[k]);
                    return;
                }
                if (std::memcmp(back, srch, (size_t)n) != 0) {
                    RAD_WARN("rank %d: gpu tail off: the slab's %s of expert %lld of layer %d does "
                             "not match %s's own bytes (slot %lld, %s); a scale region read from "
                             "the wrong source dequantises to inf", rank_, part_name[k],
                             (long long)v_expert, v_layer, vsrc,
                             (long long)L.slot[(size_t)v_expert], humanb(n).c_str());
                    return;
                }
                ++n_parts_ok;
            }
            RAD_INFO("rank %d: gpu tail: slab verified against its sources (layer %d expert %lld, "
                     "%d of 4 parts, %s a part, read back through card %d)", rank_, v_layer,
                     (long long)v_expert, n_parts_ok, humanb(4096).c_str(), dev);
            }
        }
    }

    /* ---- the rank's copy of the slot map, the mailbox's geometry, then the worker ------------- */
    {
        const int save = device_;
        rad_dev_set(save);
        const size_t n = (size_t)kCtMaxLayers * kCtMaxNe;
        std::vector<int32_t> m(n, -1);
        for (int l = 0; l < kCtMaxLayers; ++l) {
            const GtLayer& L = x->layers[(size_t)l];
            if (!L.bound) continue;
            /* THE SLOT, AS IT IS (tail_limits.h's map note): `>= 0` is the whole test the post
             * reads, and the value is the slab slot so the readers that need the bytes can find
             * them. One tail card a rank, so there is nothing to tag. */
            for (size_t e = 0; e < L.slot.size(); ++e)
                if (L.slot[e] >= 0) m[(size_t)l * kCtMaxNe + e] = L.slot[e];
        }
        const uint64_t mp = (uint64_t)(uintptr_t)rad_dev_alloc((int64_t)n * 4, RAD_MEM_DEVICE);
        if (mp && rad_memcpy_async((void*)(uintptr_t)mp, m.data(), (int64_t)n * 4, stream_) >= 0 &&
            rad_stream_sync(stream_) >= 0) {
            x->slot_map = mp;
        } else {
            if (mp) rad_dev_free((void*)(uintptr_t)mp, RAD_MEM_DEVICE);
            RAD_WARN("rank %d: gpu tail off: could not publish the slot map to card %d", rank_,
                     (int)save);
            return;
        }
        rad_dev_set(dev);
    }
    x->box->slot_dev = x->slot_map;
    x->box->check = (uint64_t)(uintptr_t)x->gchk;
    x->plane_rows = (int64_t)kCtMaxSlots * (int64_t)kCtMaxEmbd / (nmax > 0 ? nmax : 1);

    /* ---- start the worker ------------------------------------------------------------------ */
    int n_layers_bound = 0;
    for (const GtLayer& L : x->layers)
        if (L.bound) ++n_layers_bound;
    x->slots = (int)mirrored;
    GtState* xs = x.get();
    gt_ = std::move(x);
    try {
        xs->thr = std::thread([xs] { gt_worker(*xs); });
        xs->started = true;
    } catch (...) {
        RAD_WARN("rank %d: gpu tail off: no thread for its worker", rank_);
        gt_close();
        return;
    }
    {
        bool conflict = false;
        {
            GtClaims& c = gt_claims();
            std::lock_guard<std::mutex> lk(c.mu);
            if (c.home.count(dev) || c.tail.count(dev) || c.tail.count(device_)) {
                conflict = true;
            } else {
                ++c.home[device_];
                c.tail[dev] = rank_;
                c.committed[dev] += xs->slab_bytes;
                xs->ledger_added = true;   /* and only now may the teardown give it back */
            }
        }
        if (conflict) {
            RAD_WARN("rank %d: gpu tail off: device %d was claimed concurrently in this process",
                     rank_, dev);
            gt_close();
            return;
        }
    }
    RadDeviceProps post{};
    rad_dev_props(dev, &post);
    RAD_INFO("rank %d: gpu tail armed on card %d (%s): %d experts in %d of %d routed layers, slab %s "
             "in slots of %s, budget %s, %s free after the tail (%lld MiB kept for the desktop), "
             "quantiser %s over %s, three launches a layer%s%s",
             rank_, dev, props.arch, (int)mirrored, n_layers_bound, (int)layers.size(),
             humanb(xs->slab_bytes).c_str(), humanb(xs->stride).c_str(), humanb(budget).c_str(),
             humanb(post.vram_free).c_str(), (long long)reserve_mib, q_summary.act.c_str(),
             q_summary.dtype.c_str(),
             xs->check ? "; CHECK mode (the rank card also computes the tail's rows, by value)" : "",
             xs->verify > 0 ? "; VERIFY mode (the first passes read the plane back)" : "");
    /* WHICH SOURCE EACH EXPERT CAME FROM, and what the decode cost. A mirror that says only
     * "1935 experts" hides the price of the conversion: 1.95x the bytes an expert, and the decode's
     * own wall time. Both are reported, because both are the reason to prefer a native row. */
    if (xs->st.conv_experts)
        RAD_INFO("rank %d: gpu tail: %llu expert(s) copied as the pool holds them, %llu laid out by "
                 "the row's own hook, %llu decoded into the row's int8 form at mirror time -- %s",
                 rank_, (unsigned long long)xs->st.native_experts,
                 (unsigned long long)xs->st.relay_experts,
                 (unsigned long long)xs->st.conv_experts, gt_convert_tally_line(&tally).c_str());
    else
        RAD_INFO("rank %d: gpu tail: %llu mirrored expert(s) copied as the pool holds them, %llu laid "
                 "out by the row's own hook; no decode was needed", rank_,
                 (unsigned long long)xs->st.native_experts,
                 (unsigned long long)xs->st.relay_experts);
    rad_dev_set(device_);
}

/* ------------------------------------------------------------------ close */

namespace {

/* The tail arm's residual, against the threshold that makes a wrong tail an error instead of an
 * Info line. The CPU arm's own measured residual is 2.4e-4; one decade above it is a detection, not
 * a tuning decision. */
void gt_check_report(int rank, GtState& x) {
    if (!x.check || !x.gchk) return;
    const GtCheck c = *x.gchk;   /* pinned host memory: the merge wrote it with system stores */
    if (c.rows == 0) {
        RAD_ERR("rank %d: gpu tail: CHECK mode was on and the merge compared NO row of the tail's "
                "(%llu served by the tail) -- the check never covered this arm, so it proves nothing "
                "about it", rank, (unsigned long long)x.st.check_rows);
        return;
    }
    const double rel = c.sum_r2 > 0 ? std::sqrt(c.sum_d2 / c.sum_r2) : (c.sum_d2 > 0 ? 1.0 : 0.0);
    /* THE DEFAULT LIMIT IS TWO bf16 ULPS, because that is the finest two paths can agree in this
     * dtype and no finer. A bf16 has 8 significand bits: eps is 7.81e-3 and one ulp is 3.91e-3
     * relative, so a row whose last bit is rounded the other way already reads ~3.9e-3, and a set
     * of such rows reads sqrt(mean) of that -- the 3.120e-03 this arm measures over 21,031 rows.
     * The old 1e-3 was below the representation and could only ever fire. It also measured what it
     * could not claim to measure: with no tail at all, the same model at a 64-row and a 2048-row
     * prefill tile generates the same reasoning text for 339 characters and then diverges -- so
     * text identity is not a property two bf16 kernel tilings have, let alone two cards'. A wrong
     * layout, a dropped row or a bad scale still reads 0.1-1.0 and is caught as before. */
    constexpr double lim = 7.8e-3;   /* two bf16 ulps: see above, and no environment moves it */
    if (rel > lim || !(rel == rel)) {
        RAD_ERR("rank %d: gpu tail: the tail's rows do not match the rank card's: rel L2 %.3e, max "
                "abs %.3e over %llu rows, and the limit is %.3e", rank, rel, (double)c.max_abs,
                (unsigned long long)c.rows, lim);
    } else {
        RAD_INFO("rank %d: gpu tail: CHECK passed: rel L2 %.3e, max abs %.3e over %llu tail rows "
                 "(limit %.3e)", rank, rel, (double)c.max_abs, (unsigned long long)c.rows, lim);
    }
}

}  /* namespace */

GtSnapshot Ctx::gt_snapshot() const {
    GtSnapshot s;
    if (!gt_) return s;
    const GtState& x = *gt_;
    s.on = true;
    s.dev = x.dev;
    s.arch = x.arch;
    s.experts = x.slots;
    s.slab_bytes = x.slab_bytes;
    s.passes = (int64_t)x.live.passes.load(std::memory_order_relaxed);
    s.expert_runs = (int64_t)x.live.expert_runs.load(std::memory_order_relaxed);
    s.rows = (int64_t)x.live.rows.load(std::memory_order_relaxed);
    s.pads = (int64_t)x.live.pads.load(std::memory_order_relaxed);
    s.empty = (int64_t)x.live.empty.load(std::memory_order_relaxed);
    s.failed = (int64_t)x.live.failed.load(std::memory_order_relaxed);
    s.bytes_read = (int64_t)x.live.bytes_read.load(std::memory_order_relaxed);
    s.act_bytes = (int64_t)x.live.act_bytes.load(std::memory_order_relaxed);
    s.busy_ns = (int64_t)x.live.busy_ns.load(std::memory_order_relaxed);
    s.wait_ns = (int64_t)x.live.wait_ns.load(std::memory_order_relaxed);
    return s;
}

void Ctx::gt_close() {
    if (!gt_) return;
    /* Stop, join and drain the worker FIRST before moving gt_->reg or reading non-atomic worker
     * counters/stats: nothing may still be inside gt_dispatch or using gt_->reg when we log or
     * tear down. */
    __atomic_store_n(&gt_->stop, true, __ATOMIC_RELEASE);
    if (gt_->ct) {
        gt_->ct->kick.fetch_add(1, std::memory_order_release);
        ct_futex_wake_all(&gt_->ct->kick);
    }
    if (gt_->thr.joinable()) gt_->thr.join();
    if (gt_->stream) {
        if (gt_->dev >= 0) rad_dev_set(gt_->dev);
        rad_stream_sync(gt_->stream);
        if (gt_->home >= 0) rad_dev_set(gt_->home);
    }
    std::unique_ptr<Registry> reg = std::move(gt_->reg);
    {
        GtState& x = *gt_;
        if (x.st.layers || x.st.failed || x.st.empty) {
            RAD_INFO("rank %d: gpu tail: %llu layer-passes, %.2f experts and %.2f rows a pass, %.1f us "
                     "a pass, %.1f us waiting for the next mailbox, %.1f GB/s of expert bytes read "
                     "(%.1f MiB a pass, %.1f MiB of activation over the link), %llu pad rows, %llu "
                     "empty, %llu failed, slowest pass %.1f us (%llu over 1 ms), max padded rows "
                     "%llu of %lld, highest plane row %llu of %lld",
                     rank_, (unsigned long long)x.st.layers,
                     x.st.layers ? (double)x.st.jobs / (double)x.st.layers : 0.0,
                     x.st.layers ? (double)x.st.rows / (double)x.st.layers : 0.0,
                     x.st.layers ? x.st.busy_us / (double)x.st.layers : 0.0,
                     x.st.layers ? x.st.wait_us / (double)x.st.layers : 0.0,
                     x.st.busy_us > 0 ? (double)x.st.bytes / (x.st.busy_us * 1e3) : 0.0,
                     x.st.layers ? (double)x.st.bytes / (double)x.st.layers / kMiB : 0.0,
                     x.st.layers ? (double)x.st.act_bytes / (double)x.st.layers / kMiB : 0.0,
                     (unsigned long long)x.st.pads, (unsigned long long)x.st.empty,
                     (unsigned long long)x.st.failed, x.st.max_pass_us,
                     (unsigned long long)x.st.slow_passes,
                     (unsigned long long)x.st.max_T, (long long)x.tmax,
                     (unsigned long long)x.st.max_plane_row, (long long)x.plane_rows);
            if (x.split && x.st.layers)
                RAD_INFO("rank %d: gpu tail: a pass, stage by stage (each mark pays one "
                         "rad_stream_sync: 35.7 us on this card): attach+rowmap %.1f us, host "
                         "gather %.1f us, copies+sync %.1f us, gate_up %.1f us, quantiser %.1f us, "
                         "down+copy+sync %.1f us, detach %.1f us",
                         rank_, x.st.split_us[0] / (double)x.st.layers,
                         x.st.split_us[1] / (double)x.st.layers,
                         x.st.split_us[2] / (double)x.st.layers,
                         x.st.split_us[3] / (double)x.st.layers,
                         x.st.split_us[4] / (double)x.st.layers,
                         x.st.split_us[5] / (double)x.st.layers,
                         x.st.split_us[6] / (double)x.st.layers);
            if (x.hostm && x.st.layers)
                RAD_INFO("rank %d: gpu tail: the worker's host half, a pass: mailbox+rowmap %.1f us, "
                         "compact expert space %.1f us, gather %.1f us, enqueue (one copy and three "
                         "launches) %.1f us, and the one sync that waits for the card %.1f us -- "
                         "against %.1f us a pass, so the card is what a pass is spent on%s",
                         rank_, x.st.host_us[0] / (double)x.st.layers,
                         x.st.host_us[1] / (double)x.st.layers,
                         x.st.host_us[2] / (double)x.st.layers,
                         x.st.host_us[3] / (double)x.st.layers,
                         x.st.host_us[4] / (double)x.st.layers,
                         x.st.busy_us / (double)x.st.layers,
                         x.split ? " (with the stage table's syncs inside the enqueue span: read "
                                   "this at RADIANCE_GPU_TAIL_SPLIT=2)" : "");
            /* What the post saw: a tail that armed and was never asked is either a pool that
             * drained (the mover promoted the mirrored experts into VRAM) or this tail's gate. */
            if (x.box) {
                RAD_INFO("rank %d: gpu tail: the post looked at %u layer-passes; the tail held %u "
                         "experts of those and they carried %u rows (%u host-tier experts resolved "
                         "in the pool, so those stayed on the card)",
                         rank_, x.box->seen_pass, x.box->seen_tail, x.box->seen_rows,
                         x.box->seen_host);
                RAD_INFO("rank %d: gpu tail: %u of those layer-passes were QUIET (no tail expert: nothing "
                         "was published and the worker was not woken), so %u mailboxes were served",
                         rank_, x.box->seen_quiet, x.box->seen_pass - x.box->seen_quiet);
                RAD_INFO("rank %d: gpu tail: %llu layer-passes were never posted at all (no expert of the "
                         "layer is in the tail and no CPU arm claims one), so the mailbox pair cost this "
                         "run %llu passes of two kernel boundaries",
                         rank_, (unsigned long long)x.st.host_skip,
                         (unsigned long long)x.box->seen_pass);
            }
            /* Which layers and which experts earned their VRAM: the mirror's ranking is the
             * container's static profile, and this is the measured answer to compare it against. */
            if (x.layer_pass.size()) {
                std::vector<std::pair<uint32_t, int>> by_layer;
                for (int l = 0; l < kCtMaxLayers; ++l)
                    if (x.layer_pass[(size_t)l]) by_layer.push_back({ x.layer_pass[(size_t)l], l });
                std::sort(by_layer.begin(), by_layer.end(),
                          [](const std::pair<uint32_t, int>& a, const std::pair<uint32_t, int>& b) {
                              return a.first > b.first;
                          });
                std::string s;
                for (size_t i = 0; i < by_layer.size() && i < 8; ++i) {
                    char buf[32];
                    std::snprintf(buf, sizeof buf, "%s%d:%u", i ? " " : "", by_layer[i].second,
                                  by_layer[i].first);
                    s += buf;
                }
                RAD_INFO("rank %d: gpu tail: busiest layers (layer:passes) %s", rank_, s.c_str());
            }
            if (x.expert_hits.size()) {
                std::vector<std::pair<uint32_t, int64_t>> hits;
                for (size_t i = 0; i < x.expert_hits.size(); ++i)
                    if (x.expert_hits[i]) hits.push_back({ x.expert_hits[i], (int64_t)i });
                std::sort(hits.begin(), hits.end(),
                          [](const std::pair<uint32_t, int64_t>& a,
                             const std::pair<uint32_t, int64_t>& b) { return a.first > b.first; });
                std::string s;
                for (size_t i = 0; i < hits.size() && i < 8; ++i) {
                    char buf[48];
                    std::snprintf(buf, sizeof buf, "%s%d/%lld:%u", i ? " " : "",
                                  (int)(hits[i].second / kCtMaxNe),
                                  (long long)(hits[i].second % kCtMaxNe), hits[i].first);
                    s += buf;
                }
                RAD_INFO("rank %d: gpu tail: %d of %d mirrored experts were used, %d never got a row; "
                         "busiest (layer/expert:rows) %s", rank_, (int)hits.size(), x.slots,
                         x.slots - (int)hits.size(), s.c_str());
            }
        }
        gt_check_report(rank_, x);
    }
    gt_.reset();   /* joins the worker, syncs, frees everything (GtState::~GtState) */
    if (reg) reg->close();
}

}  /* namespace rad */
