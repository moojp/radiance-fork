/* gputail.cpp -- the GPU tail's host half: Ctx::gt_open/gt_close and the worker that turns a mailbox
 * into three launches on the tail card. See gputail.h for what the tail is and docs/GPU-TAIL.md for
 * the design and the measurements.
 *
 * ---- the decisions this file is built on, and why ---------------------------------------------
 *
 * 1. The grouped GEMM is `moe_gemm_q`, and the tail presents its expert subset as a *partition*.
 *    The engine's routed GEMM takes `sorted_tok` and `expert_offset` over every expert of the rank
 *    and a weight table per class; libr2d maps a block of its upper-bound grid back to (expert, rows)
 *    by walking those offsets (r2d_moe.h, moe_tile_of) and gives an expert whose range is empty no
 *    tiles at all. So the tail hands it its own offsets -- 0 for every expert it does not hold, the
 *    run's length for every expert it does -- and the kernel computes exactly the rows the tail
 *    owns. moe_tile_of reads the offsets as a monotone partition of [0, T) and forces the LAST
 *    expert's run to end at T, which is why the tail's row count has to be padded up to a multiple
 *    of top_k (gt_pad_rows) and why a non-held expert's entry can never be a hole in the middle.
 *
 * 2. `a_order` is "sorted" for BOTH projections. libr2d's row refuses "token" outright
 *    (r2d_moe_i8.hip: `else if (!strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED)`) -- it has
 *    no activation gather -- while the engine declares gate_up as "token", so libr2d never serves
 *    the rank's own gate_up. The tail therefore gathers its activation rows into (token, slot) order
 *    itself, on the host, into card-1 VRAM (one copy of n_gpu rows rather than 32 blocks' worth of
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
 *    code_device_, device facts, selection table and instances; set_code_device(tail) then filters
 *    the rows to the tail's architecture and load_tune() brings that card's own cache.
 *
 * 5. The slab is allocated with the engine's owner CLEARED, so it is an ordinary allocation rather
 *    than a pageable one. `rad_dev_alloc` sends every device allocation of 2 MiB or more made on a
 *    thread working for an engine through the pager (core/device/dispatch.cpp), and a page-out of
 *    the tail's residents would copy gigabytes to host memory or discard them on a fleet transition
 *    -- the tail's whole point is that its bytes do not move. The cost is that the slab is not in the
 *    fleet's per-owner device bytes: with several models in one process, nothing else counts the
 *    tail's VRAM. Documented in docs/GPU-TAIL.md; RADIANCE_GPU_TAIL and a shared tail card do not
 *    mix yet.
 *
 * 6. The worker publishes `gdone` after the stream synchronises, not after the launches are
 *    enqueued: the merge reads the pinned plane the down GEMM wrote, so "submitted" is not enough.
 *    That makes the worker one mailbox deep, exactly as the CPU arm's is.
 *
 * ---- what it costs a layer ----------------------------------------------------------------
 *
 * Three launches and two small copies, whatever the number of experts (docs/GPU-TAIL.md):
 *   gate_up moe_gemm_q, gated_had_quant_i8g, down moe_gemm_q, plus the gathered activation
 *   (n_gpu * n_embd bytes + scales) and the offsets/sorted pair (a few KiB).
 */
#include "ctx.h"
#include "cputail_state.h"
#include "gputail.h"
#include "rad_internal.h"

#include "device/device.h"
#include "format/tunecache.h"
#include "place/planner.h"
#include "plugin/registry.h"
#include "wtab.h"

#include <immintrin.h>   /* _mm_sfence: the release the worker publishes its done word with */
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace rad {

/* A resolved row plus the geometry it was resolved at and the scratch it asked for. Defined here
 * because it holds a rad::Resolved and gputail.h must stay includable from a HIP unit. */
struct GtKern {
    std::string key;                 /* the geometry as Geometry::str(), the cache key */
    Resolved    r;
    int64_t     scratch_bytes = 0;
    uint64_t    scratch = 0;         /* the tail card's */
};

/* The whole teardown lives here rather than in a Ctx method, so a tail that failed half way through
 * gt_open frees exactly what it took. The worker is stopped and joined first: nothing may still be
 * using the stream when it is destroyed. */
GtState::~GtState() {
    __atomic_store_n(&stop, true, __ATOMIC_RELEASE);
    if (thr.joinable()) thr.join();
    if (dev >= 0) rad_dev_set(dev);
    if (stream) {
        rad_stream_sync(stream);
        rad_stream_destroy(stream);
        stream = nullptr;
    }
    auto dfree = [](uint64_t& p, int kind) {
        if (p) { rad_dev_free((void*)(uintptr_t)p, kind); p = 0; }
    };
    for (auto& k : kerns) dfree(k->scratch, RAD_MEM_DEVICE);
    dfree(act_q, RAD_MEM_DEVICE);
    dfree(act_s, RAD_MEM_DEVICE);
    dfree(egu, RAD_MEM_DEVICE);
    dfree(q_q, RAD_MEM_DEVICE);
    dfree(q_s, RAD_MEM_DEVICE);
    dfree(y_out, RAD_MEM_DEVICE);
    dfree(aux, RAD_MEM_DEVICE);
    dfree(slab, RAD_MEM_DEVICE);
    for (GtLayer& L : layers) {
        dfree(L.gu_tab, RAD_MEM_DEVICE);
        dfree(L.gus_tab, RAD_MEM_DEVICE);
        dfree(L.dn_tab, RAD_MEM_DEVICE);
        dfree(L.dns_tab, RAD_MEM_DEVICE);
    }
    if (home >= 0) rad_dev_set(home);
    dfree(slot_map, RAD_MEM_DEVICE);
    if (stage) { rad_dev_free(stage, RAD_MEM_HOST_PINNED); stage = nullptr; }
    if (box) { rad_dev_free(box, RAD_MEM_HOST_PINNED); box = nullptr; }
    if (gdone) { rad_dev_free(gdone, RAD_MEM_HOST_PINNED); gdone = nullptr; }
}

namespace {

/* The host pool's ranges: more than the CPU arm's four would only matter to a model with more
 * pools than the mover hands out (Mover::pool_ranges is asked for at most kXpMaxPools). */
constexpr int kGtMaxPools = 8;

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

/* The four parts of one expert of width `fc` in a model of width `n_embd`: codes and bf16 1x128
 * scales for each projection, as the container stores them and as ct_bind accepts them. */
struct GtParts { int64_t gu, gus, dn, dns; };
GtParts gt_parts(int64_t n_embd, int64_t fc) {
    GtParts p;
    p.gu  = 2 * fc * n_embd;
    p.gus = 2 * fc * (n_embd / 128) * 2;
    p.dn  = n_embd * fc;
    p.dns = n_embd * (fc / 128) * 2;
    return p;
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
    /* The down projection's K is the expert width and its N the hidden width; the engine declares
     * them that way, and a declaration that says otherwise is not this tail's form. */
    if (DK0 != g.wq0 || DK1 != g.wq1 || DN0 != g.n_embd || DN1 != g.n_embd) return g;
    g.dtype = da;
    g.dtype_dn = (dn == &a) ? da : db;
    g.layer = layer;
    g.ok = true;
    return g;
}

/* The activation scale group a projection reads: the gate_up's is the op's own `a_group`, the down's
 * is its own. RadArgs carries one per launch. */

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

/* ------------------------------------------------------------------ the dispatch */

/* One layer-pass on the tail card: gate_up, the gated quantiser, down. Everything it reads is
 * resident in the tail card's VRAM except the rank's activation rows, which the host gathers into
 * the pinned staging and copies once. */
int gt_dispatch(GtState& x) {
    GtBox& b = *x.box;
    const int layer = b.layer;
    if (layer < 0 || layer >= kCtMaxLayers) return RAD_E_STATE;
    GtLayer& L = x.layers[(size_t)layer];
    const int64_t n_reg = b.n_reg;
    if (n_reg <= 0 || n_reg > kCtMaxNe) return RAD_E_STATE;
    const int64_t ng = b.off[(size_t)n_reg];
    if (!L.bound || ng <= 0) {
        ++x.st.skipped;
        return RAD_OK;
    }
    const int64_t top_k = b.top_k, n_embd = b.n_embd, wmax = b.wmax;
    if (n_embd != L.n_embd || wmax != L.wmax || n_reg != L.n_reg) return RAD_E_STATE;
    const int64_t T = gt_pad_rows((int)ng, (int)top_k);
    if (T > x.tmax || T <= 0) return RAD_E_SHAPE;
    /* The activation scale groups: the gate_up reads one a `a_group` of K, the gated quantiser
     * writes one a `qgroup` of the expert width. Both are the group the engine declared. */
    const int64_t ag = b.a_group;
    if (ag <= 0 || L.qgroup <= 0 || n_embd % ag || wmax % L.qgroup) return RAD_E_SHAPE;
    const int64_t nas = n_embd / ag, nqs = wmax / L.qgroup;
    if (nas <= 0 || nqs <= 0) return RAD_E_SHAPE;
    if (L.k_gu < 0 || L.k_dn < 0 || L.k_gq < 0) return RAD_E_STATE;
    GtKern& kgu = *x.kerns[(size_t)L.k_gu];
    GtKern& kgq = *x.kerns[(size_t)L.k_gq];
    GtKern& kdn = *x.kerns[(size_t)L.k_dn];

    /* ---- the activation rows, gathered in packed order into the pinned staging -------------- */
    int8_t* const sq = (int8_t*)x.stage;
    float* const ss = (float*)(sq + (size_t)x.tmax * n_embd);
    int32_t* const soff = (int32_t*)(ss + (size_t)x.tmax * nas);
    int32_t* const sst = soff + (size_t)n_reg + 1;
    const CtBox* cb = x.ctbox;
    if (!cb) return RAD_E_STATE;
    std::memcpy(soff, b.off, sizeof(int32_t) * ((size_t)n_reg + 1));
    for (int64_t i = 0; i < ng; ++i) {
        const int32_t slot = b.slot[i];
        const int64_t tok = (int64_t)(slot / (top_k > 0 ? top_k : 1));
        if (slot < 0 || tok < 0 || tok >= cb->rows) return RAD_E_STATE;
        std::memcpy(sq + (size_t)i * n_embd, cb->aq + (size_t)tok * n_embd, (size_t)n_embd);
        std::memcpy(ss + (size_t)i * nas, cb->as + (size_t)tok * nas, (size_t)nas * sizeof(float));
        sst[i] = slot;
    }
    /* The pad rows are dead: moe_i8_seg_kernel stages a row whose sorted entry is -1 as zeros and
     * never reads its activation, so this only keeps the buffer deterministic. */
    for (int64_t i = ng; i < T; ++i) sst[i] = -1;
    std::memset(sq + (size_t)ng * n_embd, 0, (size_t)(T - ng) * n_embd);

    RadStream s = x.stream;
    uint64_t sum_bytes = 0;
    const int64_t cnt0 = L.tab_n0, cnt1 = L.tab_n1;
    void* const actq = (void*)(uintptr_t)x.act_q;
    void* const acts = (void*)(uintptr_t)x.act_s;
    void* const egu = (void*)(uintptr_t)x.egu;
    void* const qq = (void*)(uintptr_t)x.q_q;
    void* const qs = (void*)(uintptr_t)x.q_s;
    void* const aux = (void*)(uintptr_t)x.aux;
    void* const off_dev = aux;
    void* const st_dev = (void*)((int32_t*)(uintptr_t)x.aux + n_reg + 1);

    if (rad_memcpy_async(actq, sq, (int64_t)ng * n_embd, s) < 0) return RAD_E_DEVICE;
    if (rad_memcpy_async(acts, ss, (int64_t)ng * nas * 4, s) < 0) return RAD_E_DEVICE;
    if (rad_memcpy_async(aux, soff, (int64_t)((size_t)n_reg + 1 + (size_t)x.tmax) * 4, s) < 0)
        return RAD_E_DEVICE;
    sum_bytes += (uint64_t)ng * (uint64_t)n_embd + (uint64_t)ng * (uint64_t)nas * 4;

    /* ---- gate_up ------------------------------------------------------------------------- */
    {
        const int64_t N = L.gu_N0 > L.gu_N1 ? L.gu_N0 : L.gu_N1;
        RadTensor t[10];
        t[0] = gt_t2(actq, RAD_I8, T, n_embd);
        t[1] = gt_t2(acts, RAD_F32, T, nas);
        t[2] = gt_wtab((void*)(uintptr_t)L.gu_tab, RAD_I8, cnt0, L.gu_N0, n_embd);
        t[3] = gt_wtab((void*)(uintptr_t)L.gus_tab, RAD_BF16, cnt0, L.gu_N0, n_embd / 128);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, n_reg + 1);
        t[6] = gt_wtab((void*)(uintptr_t)(L.gu_tab + (uint64_t)cnt0 * 8), RAD_I8, cnt1, L.gu_N1,
                       n_embd);
        t[7] = gt_wtab((void*)(uintptr_t)(L.gus_tab + (uint64_t)cnt0 * 8), RAD_BF16, cnt1, L.gu_N1,
                       n_embd / 128);
        t[8] = gt_t2(egu, RAD_BF16, T, N);
        const int rc = gt_launch(kgu, t, 9, s, x.rank, x.world, x.wgp);
        if (rc < 0) return rc;
        sum_bytes += (uint64_t)cnt0 * (uint64_t)L.gu_N0 * (uint64_t)n_embd;
        sum_bytes += (uint64_t)cnt1 * (uint64_t)L.gu_N1 * (uint64_t)n_embd;
    }
    /* ---- the gated quantiser ------------------------------------------------------------- */
    {
        RadTensor t[4];
        t[0] = gt_t2(egu, RAD_BF16, T, 2 * wmax);
        t[1] = gt_t2(qq, RAD_I8, T, wmax);
        t[2] = gt_t2(qs, RAD_F32, T, nqs);
        t[3] = RadTensor{};   /* out_bf16: absent, the tail reads the codes alone */
        const int rc = gt_launch(kgq, t, 4, s, x.rank, x.world, x.wgp);
        if (rc < 0) return rc;
    }
    /* ---- down ---------------------------------------------------------------------------- */
    {
        /* Where the result goes. Steady state the down GEMM writes straight into the merge's pinned
         * plane at the tail's block of rows, so there is no copy between the two cards at all; in
         * CHECK mode nothing was moved, so the tail's rows sit at their original (non-contiguous)
         * positions and the worker copies each run into the plane instead. */
        const int64_t row_off = x.check ? 0 : (int64_t)b.row[0];
        void* ydst = x.check ? (void*)(uintptr_t)x.y_out
                             : (void*)(x.plane + (size_t)row_off * (size_t)n_embd);
        RadTensor t[10];
        t[0] = gt_t2(qq, RAD_I8, T, wmax);
        t[1] = gt_t2(qs, RAD_F32, T, nqs);
        t[2] = gt_wtab((void*)(uintptr_t)L.dn_tab, RAD_I8, cnt0, n_embd, L.DK0);
        t[3] = gt_wtab((void*)(uintptr_t)L.dns_tab, RAD_BF16, cnt0, n_embd, L.DK0 / 128);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, n_reg + 1);
        t[6] = gt_wtab((void*)(uintptr_t)(L.dn_tab + (uint64_t)cnt0 * 8), RAD_I8, cnt1, n_embd,
                       L.DK1);
        t[7] = gt_wtab((void*)(uintptr_t)(L.dns_tab + (uint64_t)cnt0 * 8), RAD_BF16, cnt1, n_embd,
                       L.DK1 / 128);
        t[8] = gt_t2(ydst, RAD_BF16, T, n_embd);
        const int rc = gt_launch(kdn, t, 9, s, x.rank, x.world, x.wgp);
        if (rc < 0) return rc;
        sum_bytes += (uint64_t)cnt0 * (uint64_t)n_embd * (uint64_t)L.DK0;
        sum_bytes += (uint64_t)cnt1 * (uint64_t)n_embd * (uint64_t)L.DK1;
    }
    if (x.check) {
        /* One copy a run: an expert's packed rows are contiguous and so are their plane rows. */
        for (int64_t e = 0; e < n_reg; ++e) {
            const int64_t lo = b.off[e], hi = b.off[e + 1];
            if (hi <= lo) continue;
            const uint16_t* src = (const uint16_t*)(uintptr_t)x.y_out + (size_t)lo * (size_t)n_embd;
            uint16_t* dst = x.plane + (size_t)b.row[lo] * (size_t)n_embd;
            if (rad_memcpy_async(dst, src, (int64_t)(hi - lo) * n_embd * 2, s) < 0)
                return RAD_E_DEVICE;
        }
    }
    if (rad_stream_sync(s) < 0) return RAD_E_DEVICE;

    /* Experts the launches actually walked: an expert with an empty run gets no tiles, so this is
     * the tail's own count and not the tables' length. */
    int64_t n_live = 0;
    for (int64_t e = 0; e < n_reg; ++e)
        if (b.off[e + 1] > b.off[e]) ++n_live;
    ++x.st.layers;
    x.st.jobs += (uint64_t)n_live;
    x.st.rows += (uint64_t)ng;
    x.st.pads += (uint64_t)(T - ng);
    x.st.bytes += sum_bytes;
    return RAD_OK;
}

/* The worker: one per rank, its own stream on the tail card. It waits on the mailbox's sequence
 * word, serves one mailbox at a time, and publishes its done word only once the card has finished
 * the layer, because the merge reads what the down GEMM wrote. */
void gt_worker(GtState& x) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-gt%d", x.rank);
    pthread_setname_np(pthread_self(), nm);
    uint32_t last = 0;
    int idle = 0;
    while (!__atomic_load_n(&x.stop, __ATOMIC_ACQUIRE)) {
        const uint32_t seq = __atomic_load_n(&x.box->seq, __ATOMIC_ACQUIRE);
        if (seq == last) {
            /* Spin for a decode step's inter-layer gap, then back off to short sleeps. A mailbox
             * arrives every layer, ~350 us apart, so the spin almost always wins. */
            if (++idle < 4096) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(
                    idle < 20000 ? 50 : 1000));
            }
            continue;
        }
        idle = 0;
        last = seq;
        const uint64_t t0 = rad_mono_ns();
        const int rc = gt_dispatch(x);
        if (rc < 0) {
            RAD_WARN("rank %d: gpu tail: mailbox %u could not be computed (%d); the card's fallback "
                     "serves the layer", x.rank, seq, rc);
        }
        /* The worker has consumed the mailbox and the card has finished with it: publish, so the
         * merge may copy the rows and ct_post may claim the box again. */
        _mm_sfence();
        __atomic_store_n(x.gdone, seq, __ATOMIC_RELEASE);
        const uint64_t t1 = rad_mono_ns();
        if (t1 > t0) x.st.busy_us += (double)(t1 - t0) * 1e-3;
        if (t1 - x.last_log_ns > 20000000000ull) {
            x.last_log_ns = t1;
            RAD_INFO("rank %d: gpu tail (card %d, %s): %llu layer-passes, %.2f rows and %.2f experts "
                     "a pass, %.1f us a pass, %.1f GB/s, %llu pad rows, %llu skipped",
                     x.rank, x.dev, x.arch.c_str(), (unsigned long long)x.st.layers,
                     x.st.layers ? (double)x.st.rows / (double)x.st.layers : 0.0,
                     x.st.layers ? (double)x.st.jobs / (double)x.st.layers : 0.0,
                     x.st.layers ? x.st.busy_us / (double)x.st.layers : 0.0,
                     x.st.busy_us > 0 ? (double)x.st.bytes / (x.st.busy_us * 1e3) : 0.0,
                     (unsigned long long)x.st.pads, (unsigned long long)x.st.skipped);
        }
    }
}

/* One resolved row for `op` at `g`, cached by the geometry's own spelling. Selections are host work
 * with a mutex in the registry: they happen here, at load, never at decode. */
int gt_kern(GtState& x, std::string_view op, const Geometry& g, int32_t* out) {
    const std::string key = std::string(op) + " " + g.str();
    for (size_t i = 0; i < x.kerns.size(); ++i)
        if (x.kerns[i]->key == key) { *out = (int32_t)i; return RAD_OK; }
    SelectionTrace why;
    Resolved r = x.reg->resolve(op, g, RAD_DOMAIN_DEVICE, &why);
    if (!r.row) {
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
    if (k->scratch_bytes > 0) {
        k->scratch = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(k->scratch_bytes, 256),
                                                       RAD_MEM_DEVICE);
        if (!k->scratch) return RAD_E_NOMEM;
    }
    *out = (int32_t)x.kerns.size();
    x.kerns.push_back(std::move(k));
    return RAD_OK;
}

}  /* namespace */

/* ------------------------------------------------------------------ open */

void Ctx::gt_open(const GtOpen& o) {
    if (gt_ || device_is_host()) return;
    const int dev = o.device;
    if (dev < 0 || dev == device_) {
        RAD_WARN("rank %d: gpu tail off: RADIANCE_GPU_TAIL names device %d, and a tail is a card of "
                 "its own (this rank computes on %d)", rank_, dev, device_);
        return;
    }
    if (dev >= rad_dev_count()) {
        RAD_WARN("rank %d: gpu tail off: RADIANCE_GPU_TAIL names device %d of %d", rank_, dev,
                 rad_dev_count());
        return;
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
    const int64_t budget = [&]() -> int64_t {
        const int64_t reserve = (int64_t)std::max(0, env_int("RADIANCE_GPU_TAIL_RESERVE_MIB", 1024)) * kMiB;
        int64_t cap = props.vram_free > reserve ? props.vram_free - reserve : 0;
        const int64_t want = (int64_t)std::max(0, env_int("RADIANCE_GPU_TAIL_BUDGET_MIB", 0)) * kMiB;
        if (want > 0 && want < cap) cap = want;
        return cap;
    }();
    if (budget <= 0) {
        RAD_WARN("rank %d: gpu tail off: card %d (%s) has %s free and the reserve is %d MiB",
                 rank_, dev, props.arch, humanb(props.vram_free).c_str(),
                 std::max(0, env_int("RADIANCE_GPU_TAIL_RESERVE_MIB", 1024)));
        return;
    }

    auto x = std::make_unique<GtState>();
    x->rank = rank_;
    x->dev = dev;
    x->home = device_;
    x->world = world_size_;
    x->name = props.name;
    x->arch = props.arch;
    x->wgp = props.n_cu;
    /* One source of truth for the mode: the mailbox's `check`, which ct_post acts on. cputail's
     * ct_open ORs RADIANCE_GPU_TAIL_CHECK into it (docs/GPU-TAIL.md, "Pending: cputail
     * integration"); if it has not, following the env here would make the worker map rows the post
     * never moved, so the mailbox wins and the disagreement is said out loud. */
    x->check = ct_->check != 0;
    if (!x->check && env_int("RADIANCE_GPU_TAIL_CHECK", 0) != 0)
        RAD_WARN("rank %d: gpu tail: RADIANCE_GPU_TAIL_CHECK is set, but the CPU arm's mailbox is not "
                 "in CHECK mode (core/runtime/cputail.cpp's ct_open must read it too); the tail runs "
                 "unchecked", rank_);
    x->layers.resize(kCtMaxLayers);
    x->plane = ct_->plane;
    x->ctbox = ct_->box;

    /* The tail card's own registry: a new object over the same loaded set, filtered to that card's
     * architecture, with that card's tuning cache. Never a second load (see the header comment). */
    x->reg = registry_ ? registry_->share() : nullptr;
    if (!x->reg) {
        RAD_WARN("rank %d: gpu tail off: this engine has no kernel registry to share", rank_);
        return;
    }
    x->reg->set_code_device(dev);
    if (o.radiance_home && *o.radiance_home) {
        const std::string key = rad_machine_key_for(dev);
        const std::string rel = TuneCache::rel_path(key);
        const int n = x->reg->load_tune(o.radiance_home, key);
        if (n > 0)
            RAD_INFO("rank %d: gpu tail: %d tune row(s) for card %d (%s) from %s", rank_, n, dev,
                     props.arch, rel.c_str());
    }

    /* ---- the mirror: rank the host pool's routed experts, take the hottest that fit ----------
     *
     * The ranking is the container's own popularity profile (MoveUnit::profile_share), which is the
     * static evidence the planner already carries; ties break on (layer, expert) so the resident set
     * is a function of the plan alone, never of timing. An expert is a candidate only if all four of
     * its parts currently resolve inside the mover's host pool -- the same test ct_post applies a
     * pass -- because that is the only copy source the tail card can read at its host address.
     */
    uint64_t lo[kGtMaxPools], hi[kGtMaxPools];
    int n_pool = 0;
    for (int i = 0; i < o.n_pools && n_pool < kGtMaxPools; ++i) {
        if (o.pool_hi[i] <= o.pool_lo[i]) continue;
        lo[n_pool] = o.pool_lo[i];
        hi[n_pool] = o.pool_hi[i];
        ++n_pool;
    }
    if (n_pool == 0) {
        RAD_WARN("rank %d: gpu tail off: no host pool to mirror from", rank_);
        return;
    }
    if (!program_) {
        RAD_WARN("rank %d: gpu tail off: no declared program", rank_);
        return;
    }

    /* One pass over the declared ops: per layer, the routed geometry, and the handles of its two
     * parity classes' gate_up and down parts. */
    struct LayerPlan {
        GtGeom g;
        std::map<int32_t, int32_t> unit_of;      /* expert -> Plan unit index */
    };
    std::map<int32_t, LayerPlan> layers;
    std::string q_act, q_dtype;
    long long q_n = 0, q_group = 0;
    bool q_found = false;
    /* The routed ops by layer, then each layer once: an op's layer comes from its first declared
     * weight's group, which is the only place a declaration states it. */
    std::map<int32_t, std::vector<const OpInfo*>> routed;
    for (const OpInfo& op : program_->ops) {
        if (op.op == "gated_had_quant_i8g" && !q_found) {
            long long n = 0;
            if (op.base.get_i("n", &n) && n > 0) {
                q_n = n;
                q_found = true;
                op.base.get_i("group", &q_group);
                const char* a = op.base.get_s("act");
                const char* d = op.base.get_s("dtype");
                q_act = a ? a : "";
                q_dtype = d ? d : "";
            }
            continue;
        }
        if (op.weights.empty()) continue;
        const int32_t layer = program_->weights[(size_t)op.weights[0]].decl.group.layer;
        if (layer < 0 || layer >= kCtMaxLayers) continue;
        if (op.op == "moe_gemm_q") {
            routed[layer].push_back(&op);
        } else if (op.op == "moe_gemm_q_mod4") {
            RAD_INFO("rank %d: gpu tail: layer %d's routed GEMM is declared over four classes "
                     "(moe_gemm_q_mod4) and the tail serves the two-class form; the layer stays on "
                     "the card", rank_, layer);
            layers[layer].g.ok = false;
        }
    }
    for (auto& [layer, ops] : routed) {
        if (ops.size() != 2) {
            RAD_INFO("rank %d: gpu tail: layer %d declares %d two-class moe_gemm_q op(s), and the "
                     "tail needs exactly the pair (gate_up and down); the layer stays on the card",
                     rank_, layer, (int)ops.size());
            layers[layer].g.ok = false;
            continue;
        }
        if (!layers[layer].g.ok && layers.count(layer) && layers[layer].g.layer >= 0) continue;
        GtGeom g = gt_geom_of(*program_, *ops[0], *ops[1], layer);
        if (!g.ok) {
            RAD_INFO("rank %d: gpu tail: layer %d's routed pair is not a gated expert projection "
                     "this tail can read (gate_up [parts * ff, n_embd] against down [n_embd, ff])",
                     rank_, layer);
            layers[layer].g = GtGeom{};
            layers[layer].g.layer = layer;
            continue;
        }
        layers[layer].g = g;
    }
    if (layers.empty()) {
        RAD_WARN("rank %d: gpu tail off: this model declares no two-class moe_gemm_q layer", rank_);
        return;
    }
    /* The quantiser the tail runs must be the one the engine declared, or its rows would be a
     * different arithmetic than the card's. */
    if (!q_found || !(q_act == "silu" || q_act == "sigmoid") || q_dtype != "bf16" ||
        (q_group != 128 && q_group != 256)) {
        RAD_WARN("rank %d: gpu tail off: the layer's gated quantiser is %s (act '%s', group %lld, "
                 "dtype '%s'), and the tail serves gated_had_quant_i8g at silu or sigmoid, group "
                 "128 or 256, bf16", rank_, q_found ? "declared" : "absent", q_act.c_str(),
                 (long long)q_group, q_dtype.c_str());
        return;
    }
    for (auto& [l, lp] : layers) {
        const GtGeom& g = lp.g;
        if (!g.ok) continue;
        /* The mailbox's own gate, as ct_post applies it: a layer wider than the merge's on-card
         * fallback is never handed to either arm (a timeout has to have a fallback), so mirroring
         * its experts would only take VRAM the tail could spend on a layer it can serve. */
        if (g.n_embd > kCtMaxEmbd || g.n_embd % 128 || g.wq0 % 128 || g.wq1 % 128 ||
            g.wq0 > kCtMaxFf || g.wq1 > kCtMaxFf || g.a_group != q_group ||
            (q_n != g.wq0 && q_n != g.wq1) || g.n_embd > kCtFbEmbd || g.wmax > kCtFbFf ||
            g.n_embd % g.a_group || g.wmax % q_group) {
            RAD_INFO("rank %d: gpu tail: layer %d is not the tail's form (n_embd %lld, ff %lld/%lld, "
                     "a_group %lld against the quantiser's %lld), so it stays on the card", rank_, l,
                     (long long)g.n_embd, (long long)g.wq0, (long long)g.wq1,
                     (long long)g.a_group, (long long)q_group);
            lp.g.ok = false;
        }
    }

    /* The plan's units: which expert of which layer is in the host pool, and how popular the
     * container says it is. */
    if (o.plan) {
        for (size_t i = 0; i < o.plan->units.size(); ++i) {
            const MoveUnit& u = o.plan->units[i];
            if (u.layer < 0 || u.expert < 0) continue;
            auto it = layers.find(u.layer);
            if (it == layers.end() || !it->second.g.ok) continue;
            it->second.unit_of[u.expert] = (int32_t)i;
        }
    }
    std::vector<GtCand> cands;
    if (!o.plan) {
        RAD_WARN("rank %d: gpu tail off: the placement plan is not in reach, so the tail cannot tell "
                 "which experts are in the host pool", rank_);
        return;
    }
    for (auto& [l, lp] : layers) {
        if (!lp.g.ok) continue;
        for (auto& [e, ui] : lp.unit_of) {
            const MoveUnit& u = o.plan->units[(size_t)ui];
            if (u.tier != Tier::HostPinned) continue;
            GtCand c;
            c.layer = l;
            c.expert = e;
            c.share = u.profile_share;
            c.bytes = u.bytes;
            cands.push_back(c);
        }
    }
    if (cands.empty()) {
        RAD_WARN("rank %d: gpu tail off: no routed expert of this model sits in the pinned host "
                 "pool, so there is nothing the tail card could take", rank_);
        return;
    }
    std::sort(cands.begin(), cands.end(), [](const GtCand& a, const GtCand& b) {
        if (a.share != b.share) return a.share > b.share;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    /* A slot's stride is the wider parity class's footprint, aligned; every layer's slots are that
     * layer's stride, so a table entry that points at slot 0 can never read past its slot whatever
     * the classes' shapes are. One guard slot after the last expert covers the last one. */
    const int64_t align = 256;
    int64_t stride_max = 0;
    for (auto& [l, lp] : layers) {
        if (!lp.g.ok) continue;
        const GtParts p0 = gt_parts(lp.g.n_embd, lp.g.wq0), p1 = gt_parts(lp.g.n_embd, lp.g.wq1);
        int64_t s = 0;
        s += align_up(std::max(p0.gu, p1.gu), align);
        s += align_up(std::max(p0.gus, p1.gus), align);
        s += align_up(std::max(p0.dn, p1.dn), align);
        s += align_up(std::max(p0.dns, p1.dns), align);
        stride_max = std::max(stride_max, s);
    }
    if (stride_max <= 0) {
        RAD_WARN("rank %d: gpu tail off: no layer's expert fits a slot", rank_);
        return;
    }
    /* Reserve the guard slot up front, so a slab that fits one expert of the widest layer still has
     * the pad after it. */
    int64_t spend = align_up(stride_max, align);
    const int64_t cap = (int64_t)std::max(0, env_int("RADIANCE_GPU_TAIL_MAX", 0));
    int64_t taken = 0;
    for (const GtCand& c : cands) {
        const GtGeom& g = layers[c.layer].g;
        const GtParts p0 = gt_parts(g.n_embd, g.wq0), p1 = gt_parts(g.n_embd, g.wq1);
        int64_t s = 0;
        s += align_up(std::max(p0.gu, p1.gu), align);
        s += align_up(std::max(p0.gus, p1.gus), align);
        s += align_up(std::max(p0.dn, p1.dn), align);
        s += align_up(std::max(p0.dns, p1.dns), align);
        if (spend + s > budget) break;        /* the ranking is global, so this is the hot set */
        if (cap > 0 && taken >= cap) break;
        spend += s;
        ++taken;
        x->layers[(size_t)c.layer].slot.resize((size_t)g.n_reg, -1);
        x->layers[(size_t)c.layer].slot[(size_t)c.expert] = 0;   /* renumbered below */
        x->layers[(size_t)c.layer].n_slots += 1;
        /* Remember the pick by clearing the flag the guard set: the layout pass assigns the real
         * slot index in (layer, expert) order. */
        x->layers[(size_t)c.layer].slot[(size_t)c.expert] = -2;
    }
    if (taken == 0) {
        RAD_WARN("rank %d: gpu tail off: the %s budget does not hold one expert of %s", rank_,
                 humanb(budget).c_str(), humanb(stride_max).c_str());
        return;
    }

    /* ---- lay the slab out and copy ------------------------------------------------------- */
    rad_dev_set(dev);
    /* Every early return below rebinds the calling thread to the rank's own card: the bringup keeps
     * allocating for the next rank on this thread, and `rad_dev_alloc` keys off the current device
     * (the ledger and the pager both do). */
    struct DevRestore {
        int home;
        ~DevRestore() { if (home >= 0) rad_dev_set(home); }
    } restore{ device_ };
    {
        /* Owner cleared: an ordinary allocation, not one the fleet's pager can take off the card.
         * See the header comment, decision 5. */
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
    if (rad_stream_create(&x->stream, 0) < 0 || !x->stream) {
        RAD_WARN("rank %d: gpu tail off: no stream on card %d", rank_, dev);
        return;
    }

    int64_t at = 0;
    int64_t mirrored = 0;
    for (auto& [l, lp] : layers) {
        GtLayer& L = x->layers[(size_t)l];
        if (!lp.g.ok) continue;
        /* Does this layer hold anything? */
        bool any = false;
        for (int32_t sl : L.slot)
            if (sl != -1) { any = true; break; }
        if (!any) continue;
        const GtGeom& g = lp.g;
        L.n_reg = g.n_reg;
        L.n_embd = g.n_embd;
        L.wq0 = g.wq0;
        L.wq1 = g.wq1;
        L.wmax = std::max(g.wq0, g.wq1);
        L.top_k = g.top_k;
        L.qgroup = q_group;              /* the down input's group: the quantiser's own */
        L.tab_n0 = (g.n_reg + 1) / 2;
        L.tab_n1 = g.n_reg / 2;
        L.gu_N0 = g.N0; L.gu_N1 = g.N1;
        L.DK0 = g.DK0; L.DK1 = g.DK1;
        int64_t s = 0;
        const GtParts p0 = gt_parts(g.n_embd, g.wq0), p1 = gt_parts(g.n_embd, g.wq1);
        const int64_t off_gu = 0;
        const int64_t off_gus = off_gu + align_up(std::max(p0.gu, p1.gu), align);
        const int64_t off_dn = off_gus + align_up(std::max(p0.gus, p1.gus), align);
        const int64_t off_dns = off_dn + align_up(std::max(p0.dn, p1.dn), align);
        s = off_dns + align_up(std::max(p0.dns, p1.dns), align);
        L.stride = s;
        L.base = x->slab + (uint64_t)at;
        L.bound = true;

        /* The two classes' pointer arrays: one allocation a part, class 0's entries then class 1's.
         * Entries of experts the tail does not hold point at slot 0 (see decision 3). */
        const int64_t nent = L.tab_n0 + L.tab_n1;
        struct TabReq { uint64_t* at; int64_t n; };
        const TabReq req[4] = { { &L.gu_tab, nent }, { &L.gus_tab, nent },
                                { &L.dn_tab, nent }, { &L.dns_tab, nent } };
        std::vector<void*> host_tab[4];
        for (int k = 0; k < 4; ++k) {
            *req[k].at = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(req[k].n * 8, align),
                                                            RAD_MEM_DEVICE);
            if (!*req[k].at) {
                RAD_WARN("rank %d: gpu tail off: no VRAM for layer %d's weight tables", rank_, l);
                return;
            }
            host_tab[k].assign((size_t)req[k].n, nullptr);
        }

        /* Assign this layer's slots in expert order and copy the four parts of each. */
        int32_t next = 0;
        for (int64_t e = 0; e < g.n_reg; ++e) {
            if (L.slot[(size_t)e] != -2) continue;
            const int64_t slot = next++;
            L.slot[(size_t)e] = (int32_t)slot;
            const int64_t fc = (e & 1) ? g.wq1 : g.wq0;
            const GtParts bp = gt_parts(g.n_embd, fc);
            const uint64_t slot_base = L.base + (uint64_t)(slot * s);
            const uint64_t dst[4] = { slot_base + (uint64_t)off_gu, slot_base + (uint64_t)off_gus,
                                      slot_base + (uint64_t)off_dn, slot_base + (uint64_t)off_dns };
            const int64_t want[4] = { bp.gu, bp.gus, bp.dn, bp.dns };
            /* The expert's unit, and its four declared weights in (gate_up codes, scales, down
             * codes, scales) order, identified by dtype and stored size as ct_bind does -- the
             * declaration's slot numbering is the architecture's business, not the tail's. */
            auto ui = lp.unit_of.find((int32_t)e);
            if (ui == lp.unit_of.end()) { L.slot[(size_t)e] = -1; --next; continue; }
            std::vector<rad_weight> parts(4, 0);
            for (rad_weight w : o.plan->units[(size_t)ui->second].weights) {
                if (!w || (size_t)w >= program_->weights.size()) continue;
                const WeightInfo& wi = program_->weights[(size_t)w];
                if (!wi.layout_tag.empty()) continue;
                const int64_t nb = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
                const uint32_t dt = wi.decl.dtype;
                int which = -1;
                for (int k = 0; k < 4; ++k) {
                    const uint32_t want_dt = (k == 0 || k == 2) ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
                    if (dt == want_dt && nb == want[k]) { which = k; break; }
                }
                if (which >= 0 && parts[(size_t)which] == 0) parts[(size_t)which] = w;
            }
            bool usable = parts[0] && parts[1] && parts[2] && parts[3];
            void* src[4] = { nullptr, nullptr, nullptr, nullptr };
            for (int k = 0; k < 4 && usable; ++k) {
                src[k] = resolve_weight(parts[(size_t)k]);
                if (!src[k] || !gt_in_pool((uint64_t)(uintptr_t)src[k], lo, hi, n_pool)) usable = false;
            }
            if (!usable) { L.slot[(size_t)e] = -1; --next; continue; }
            for (int k = 0; k < 4; ++k)
                if (rad_memcpy_async((void*)(uintptr_t)dst[k], src[k], want[k], x->stream) < 0) {
                    RAD_WARN("rank %d: gpu tail off: copying expert %lld of layer %d failed", rank_,
                             (long long)e, l);
                    return;
                }
            ++mirrored;
        }
        L.n_slots = next;
        if (next == 0) { L.bound = false; continue; }
        at += s * next;

        /* Fill the tables: class c, entry i is expert c + 2 * i, so an entry is the expert's own part
         * or slot 0's (a plane of the right shape that reads nothing the block stores). */
        const uint64_t slot0 = L.base;   /* an expert the tail does not hold reads slot 0's plane */
        for (int64_t i = 0; i < L.tab_n0; ++i) {
            const int64_t e = 2 * i;
            const int32_t sl = (e < g.n_reg) ? L.slot[(size_t)e] : -1;
            const uint64_t base = sl >= 0 ? L.base + (uint64_t)((int64_t)sl * s) : slot0;
            host_tab[0][(size_t)i] = (void*)(uintptr_t)(base + (uint64_t)off_gu);
            host_tab[1][(size_t)i] = (void*)(uintptr_t)(base + (uint64_t)off_gus);
            host_tab[2][(size_t)i] = (void*)(uintptr_t)(base + (uint64_t)off_dn);
            host_tab[3][(size_t)i] = (void*)(uintptr_t)(base + (uint64_t)off_dns);
        }
        for (int64_t i = 0; i < L.tab_n1; ++i) {
            const int64_t e = 2 * i + 1;
            const int32_t sl = (e < g.n_reg) ? L.slot[(size_t)e] : -1;
            const uint64_t base = sl >= 0 ? L.base + (uint64_t)((int64_t)sl * s) : slot0;
            host_tab[0][(size_t)(L.tab_n0 + i)] = (void*)(uintptr_t)(base + (uint64_t)off_gu);
            host_tab[1][(size_t)(L.tab_n0 + i)] = (void*)(uintptr_t)(base + (uint64_t)off_gus);
            host_tab[2][(size_t)(L.tab_n0 + i)] = (void*)(uintptr_t)(base + (uint64_t)off_dn);
            host_tab[3][(size_t)(L.tab_n0 + i)] = (void*)(uintptr_t)(base + (uint64_t)off_dns);
        }
        const uint64_t tab_dev[4] = { L.gu_tab, L.gus_tab, L.dn_tab, L.dns_tab };
        for (int k = 0; k < 4; ++k) {
            if (rad_memcpy_async((void*)(uintptr_t)tab_dev[k], host_tab[k].data(),
                                 req[k].n * 8, x->stream) < 0) {
                RAD_WARN("rank %d: gpu tail off: publishing layer %d's weight table failed", rank_, l);
                return;
            }
        }
        /* This layer's own geometry, resolved once. */
        Geometry gg;
        gg.set_i("M", kCtMaxRows);
        gg.set_i("N", L.gu_N0);
        gg.set_i("K", L.n_embd);
        gg.set_i("n_expert", L.n_reg);
        gg.set_i("top_k", L.top_k);
        gg.set_i("group", 128);
        gg.set_s("a_order", "sorted");
        gg.set_s("dtype", g.dtype);
        gg.set_i("N_odd", L.gu_N1);
        gg.set_i("K_odd", L.n_embd);
        gg.set_i("parts", g.parts);
        gg.set_i("a_group", g.a_group);
        if (gt_kern(*x, "moe_gemm_q", gg, &L.k_gu) < 0) return;
        Geometry gd;
        gd.set_i("M", kCtMaxRows);
        gd.set_i("N", L.n_embd);
        gd.set_i("K", L.DK0);
        gd.set_i("n_expert", L.n_reg);
        gd.set_i("top_k", L.top_k);
        gd.set_i("group", 128);
        gd.set_s("a_order", "sorted");
        gd.set_s("dtype", g.dtype_dn);
        gd.set_i("N_odd", L.n_embd);
        gd.set_i("K_odd", L.DK1);
        gd.set_i("parts", 1);
        gd.set_i("a_group", q_group);
        if (gt_kern(*x, "moe_gemm_q", gd, &L.k_dn) < 0) return;
        Geometry gq;
        gq.set_i("M", kCtMaxRows);
        gq.set_i("n", L.wmax);
        gq.set_i("group", q_group);
        gq.set_s("dtype", "bf16");
        gq.set_s("act", q_act);
        if (gt_kern(*x, "gated_had_quant_i8g", gq, &L.k_gq) < 0) return;
    }
    if (mirrored == 0) {
        RAD_WARN("rank %d: gpu tail off: none of the host pool's routed experts could be mirrored",
                 rank_);
        return;
    }
    rad_stream_sync(x->stream);

    /* ---- the tail's buffers, the mailbox and the rank's copy of the slot map --------------- */
    {
        int64_t tmax = kCtMaxSlots, nmax = 0, wmax_all = 0, nreg_max = 0;
        for (const GtLayer& L : x->layers) {
            if (!L.bound) continue;
            tmax = std::max(tmax, (int64_t)kCtMaxSlots + L.top_k);
            nmax = std::max(nmax, L.n_embd);
            wmax_all = std::max(wmax_all, L.wmax);
            nreg_max = std::max(nreg_max, L.n_reg);
        }
        x->tmax = tmax;
        const int64_t nas = nmax / 128;
        const int64_t nqs = wmax_all / 128;
        x->act_q = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(tmax * nmax, align), RAD_MEM_DEVICE);
        x->act_s = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(tmax * nas * 4, align), RAD_MEM_DEVICE);
        x->egu   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(tmax * 2 * wmax_all * 2, align), RAD_MEM_DEVICE);
        x->q_q   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(tmax * wmax_all, align), RAD_MEM_DEVICE);
        x->q_s   = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(tmax * nqs * 4, align), RAD_MEM_DEVICE);
        x->y_out = (uint64_t)(uintptr_t)rad_dev_alloc(align_up(tmax * nmax * 2, align), RAD_MEM_DEVICE);
        x->aux   = (uint64_t)(uintptr_t)rad_dev_alloc(
            align_up((nreg_max + 1 + tmax) * 4, align), RAD_MEM_DEVICE);
        /* Pinned staging. Its size follows the widest activation the model can present. */
        x->stage_bytes = align_up(tmax * nmax + tmax * nas * 4 + (nreg_max + 1) * 4 + tmax * 4,
                                  (int64_t)RAD_ALIGN_UNIT);
        x->stage = rad_dev_alloc(x->stage_bytes, RAD_MEM_HOST_PINNED);
        x->box = (GtBox*)rad_dev_alloc((int64_t)sizeof(GtBox), RAD_MEM_HOST_PINNED);
        x->gdone = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
        if (!x->act_q || !x->act_s || !x->egu || !x->q_q || !x->q_s || !x->y_out || !x->aux ||
            !x->stage || !x->box || !x->gdone) {
            RAD_WARN("rank %d: gpu tail off: card %d or the host refused the tail's buffers", rank_,
                     dev);
            return;
        }
        std::memset(x->stage, 0, (size_t)x->stage_bytes);
        std::memset(x->box, 0, sizeof(GtBox));
        std::memset(x->gdone, 0, 64);

        /* The rank's card's copy of the slot map. card 0 reads it in ct_post, one int32 an expert,
         * so the tail's designation costs the post a coalesced load and the tables no second table. */
        {
            const int64_t save = device_;
            rad_dev_set(save);
            const size_t n = (size_t)kCtMaxLayers * kCtMaxNe;
            std::vector<int32_t> m(n, -1);
            for (int l = 0; l < kCtMaxLayers; ++l) {
                const GtLayer& L = x->layers[(size_t)l];
                if (!L.bound) continue;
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
    }

    /* ---- start the worker ------------------------------------------------------------------ */
    int n_layers = 0;
    for (const GtLayer& L : x->layers)
        if (L.bound) ++n_layers;
    x->slots = (int)mirrored;
    x->last_log_ns = rad_mono_ns();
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
    RAD_INFO("rank %d: gpu tail armed on card %d (%s, %s free): %d experts in %d of %d routed layers, "
             "%s of slab in slots of %s, %s budget, %s over bf16 %s, three launches a layer; "
             "only the activation rows cross the link, and the experts do not%s",
             rank_, dev, props.arch, humanb(props.vram_free).c_str(), (int)mirrored, n_layers,
             (int)layers.size(), humanb(xs->slab_bytes).c_str(), humanb(xs->stride).c_str(),
             humanb(budget).c_str(), q_act.c_str(), q_dtype.c_str(),
             xs->check ? "; CHECK mode (the card computes the tail's rows too, by value)" : "");
    rad_dev_set(device_);
}

/* ------------------------------------------------------------------ close */

void Ctx::gt_close() {
    if (!gt_) return;
    GtState& x = *gt_;
    if (x.st.layers) {
        RAD_INFO("rank %d: gpu tail: %llu layer-passes, %.2f experts and %.2f rows a pass, %.1f us a "
                 "pass, %llu pad rows, %.1f GB/s of expert bytes",
                 rank_, (unsigned long long)x.st.layers,
                 x.st.layers ? (double)x.st.jobs / (double)x.st.layers : 0.0,
                 x.st.layers ? (double)x.st.rows / (double)x.st.layers : 0.0,
                 x.st.layers ? x.st.busy_us / (double)x.st.layers : 0.0,
                 (unsigned long long)x.st.pads,
                 x.st.busy_us > 0 ? (double)x.st.bytes / (x.st.busy_us * 1e3) : 0.0);
    }
    if (x.reg) x.reg->close();
    gt_.reset();   /* the destructor stops the worker and frees everything (see GtState::~GtState) */
}

}  /* namespace rad */
