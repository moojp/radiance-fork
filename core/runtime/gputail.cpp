/* gputail.cpp -- bounded, AQL-synchronized off-rank GPU expert tail backend + PeerSlab.
 *
 * Key invariants:
 *   1. Modular static storage: PeerSlab owns one contiguous VRAM buffer on `tail_device` for all
 *      Tier::PeerVRAM units (mu.movable == false) and publishes their addresses via
 *      Mover::publish_mapped. Core Mover and HeatEngine paging have zero PeerVRAM special cases.
 *   2. Hardware signal synchronization with zero PCIe AtomicOp RMWs to host RAM:
 *        - post() acquires a fresh GPU-only HSA signal via rad_event_dma() and merge()/merge_add()
 *          wait on it via hardware BARRIER_AND (rad_event_wait).
 *        - Empty or halted passes complete `*sig_word = 0` directly in gt_post_k without waking
 *          the worker.
 *        - Non-empty live passes are completed solely by the host worker after tail_done_ev_
 *          (non-local, system-scope release) completes or times out — single-writer ownership of
 *          `sig_word` eliminates both PCIe AtomicOps and any GPU/host completion race.
 *   3. Bounded hot path: every ne_eff kernel bucket, quantizer band, max scratch buffer, static
 *      PeerMask, and peer pointer table is pre-built in open(). post(), merge(), and run_pass()
 *      perform zero heap allocations, zero mutex acquisitions, and zero lazy kernel init.
 *   4. TP-safe halt & bounded teardown: any timeout/failure latches an engine-wide `group_dead`
 *      flag; already-queued passes finish in stripped-noop mode so TP collectives never deadlock,
 *      while Engine::step_loop() rejects the step before commit. quiesce()/close() never call
 *      unbounded rad_stream_sync(tail_stream_) once halted.
 */
#include "runtime/gputail.h"
#include "runtime/gputail_proto.h"

#include "device/device.h"
#include "place/mover.h"
#include "place/planner.h"
#include "plugin/registry.h"
#include "rad_internal.h"
#include "runtime/ctx.h"

#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !RAD_HAVE_HIP
extern "C" {
int rad_gt_post_launch(int32_t*, int32_t*, int32_t*, int, int, rad::gt::PeerMask, const int8_t*,
                       const float*, const void*, int, int, int, int, int, int, int,
                       rad::gt::Mailbox*, rad::gt::Mailbox*, rad::gt::Ctl*, rad::gt::HostStats*,
                       uint64_t*, void*) { return -1; }
int rad_gt_copy_plane(void*, const void*, uint64_t, void*) { return -1; }
int rad_gt_gather_plane(uint16_t*, const uint16_t*, const int32_t*, const uint16_t*, const float*,
                        int, int, void*) { return -1; }
int rad_gt_merge_launch(const rad::gt::Ctl*, const rad::gt::OutMeta*, const rad::gt::OutMeta*,
                        const uint16_t*, const uint16_t*, uint16_t*, int, void*) { return -1; }
int rad_gt_merge_add_launch(const rad::gt::Ctl*, const rad::gt::OutMeta*, const rad::gt::OutMeta*,
                            const uint16_t*, const uint16_t*, uint16_t*, int, void*) { return -1; }
}
#endif

namespace rad {

/* ==================================================================== PeerSlab */

int PeerSlab::open(int tail_device, const Program& prog, const Plan& plan) {
    close();
    if (tail_device < 0) return RAD_OK;

    struct UnitOff {
        size_t  unit_idx = 0;
        int64_t off = 0;
    };
    std::vector<UnitOff> placed;
    int64_t total = 0;
    for (size_t u = 0; u < plan.units.size(); ++u) {
        const MoveUnit& mu = plan.units[u];
        if (mu.tier != Tier::PeerVRAM) continue;
        const int64_t off = align_up(total, RAD_ALIGN_UNIT);
        const int64_t span = mu.slot_bytes > 0 ? mu.slot_bytes : align_up(mu.bytes, RAD_ALIGN_UNIT);
        placed.push_back(UnitOff{ u, off });
        total = off + span;
    }
    if (placed.empty()) return RAD_OK;

    const int64_t alloc_bytes = total + RAD_ALIGN_UNIT;
    const int saved = dev_current();
    if (rad_dev_set(tail_device) < 0) {
        if (saved >= 0) (void)rad_dev_set(saved);
        return RAD_E_DEVICE;
    }
    void* mem = rad_dev_alloc(alloc_bytes, RAD_MEM_DEVICE);
    if (saved >= 0) (void)rad_dev_set(saved);
    if (!mem) {
        RAD_ERR("peer slab: cannot allocate %s on tail card %d: %s", humanb(alloc_bytes).c_str(),
                tail_device, rad_dev_last_error());
        return RAD_E_NOMEM;
    }

    device_ = tail_device;
    base_ = mem;
    total_bytes_ = alloc_bytes;
    expert_count_ = (int64_t)placed.size();
    ptrs_.assign(prog.weights.size(), nullptr);
    for (const UnitOff& uo : placed) {
        const MoveUnit& mu = plan.units[uo.unit_idx];
        char* ubase = static_cast<char*>(base_) + uo.off;
        for (size_t k = 0; k < mu.weights.size() && k < mu.offset.size(); ++k) {
            const rad_weight wid = mu.weights[k];
            if (wid > 0 && (size_t)wid < ptrs_.size()) ptrs_[(size_t)wid] = ubase + mu.offset[k];
        }
    }
    return RAD_OK;
}

void PeerSlab::close() {
    if (base_ && device_ >= 0) {
        const int saved = dev_current();
        if (rad_dev_set(device_) >= 0) rad_dev_free(base_, RAD_MEM_DEVICE);
        if (saved >= 0) (void)rad_dev_set(saved);
    }
    base_ = nullptr;
    device_ = -1;
    total_bytes_ = 0;
    expert_count_ = 0;
    ptrs_.clear();
}

void PeerSlab::publish_to(Mover& mover) const {
    for (size_t wid = 1; wid < ptrs_.size(); ++wid)
        if (ptrs_[wid]) mover.publish_mapped((rad_weight)wid, ptrs_[wid]);
}

void* PeerSlab::weight_ptr(rad_weight w) const {
    return (w > 0 && (size_t)w < ptrs_.size()) ? ptrs_[(size_t)w] : nullptr;
}

bool PeerSlab::contains(const void* p, int64_t bytes) const {
    if (!base_ || !p || bytes < 0 || total_bytes_ <= 0) return false;
    const uintptr_t b = (uintptr_t)base_;
    const uintptr_t e = b + (uintptr_t)total_bytes_;
    const uintptr_t a = (uintptr_t)p;
    return a >= b && a <= e && (uintptr_t)bytes <= (e - a);
}

/* ==================================================================== Shared Helpers */

namespace {

constexpr int64_t kPackAlign = 256;
constexpr int     kNumNeBuckets = 16;
constexpr int64_t kNeBuckets[kNumNeBuckets] = {
    1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512
};

static inline int64_t gt_align(int64_t n, int64_t a = kPackAlign) {
    return (n + a - 1) & ~(a - 1);
}

struct GtPack {
    int64_t codes = 0, scales = 0, offs = 0, sorted = 0;
    int64_t tab[4] = {};
    int64_t tok_off = 0, tok_ridx = 0, tok_w = 0;
    int64_t total = 0;
};

static GtPack gt_pack_layout(int64_t n_act_rows, int64_t n_embd, int64_t nas, int64_t ne_eff,
                             int64_t T, int64_t n_tok_g, int64_t ng, bool gather_mode) {
    GtPack p{};
    int64_t o = 0;
    p.codes  = o; o = gt_align(o + n_act_rows * n_embd);
    p.scales = o; o = gt_align(o + n_act_rows * nas * 4);
    p.offs   = o; o = gt_align(o + (ne_eff + 1) * 4);
    p.sorted = o; o = gt_align(o + T * 4);
    for (int k = 0; k < 4; ++k) {
        p.tab[k] = o;
        o = gt_align(o + ne_eff * 8);
    }
    if (gather_mode) {
        p.tok_off  = o; o = gt_align(o + (n_tok_g + 1) * 4);
        p.tok_ridx = o; o = gt_align(o + ng * 2);
        p.tok_w    = o; o = gt_align(o + ng * 4);
    }
    p.total = o;
    return p;
}

static Registry::RowFilter gt_layout_filter(const Program& prog, const OpInfo& op) {
    return [&prog, &op](const KernelRow& row, const Geometry& g) -> std::string {
        const RadKernelInfo* ki = row.info;
        if (!ki) return "null kernel info";
        for (size_t k = 0; k < op.weights.size() && k < op.weight_opd.size(); ++k) {
            const rad_weight wid = op.weights[k];
            if (!wid || (size_t)wid >= prog.weights.size()) continue;
            const WeightInfo& w = prog.weights[(size_t)wid];
            const int opd = op.weight_opd[k];
            RadLayout L{};
            RadTensor t[RAD_ENC_MAX_PLANES];
            weight_planes(w, t);
            const int st = ki->layout ? ki->layout(g.params(), g.n_params(), opd, &w.enc, w.sel, t,
                                                   w.n_sel, &L)
                                      : RAD_E_UNSUPPORTED;
            if (st != RAD_LAYOUT_ANY) {
                const std::string tag = st == RAD_OK ? (L.tag && *L.tag ? L.tag : ki->name)
                                                     : std::string();
                if ((st < 0 && st != RAD_E_UNSUPPORTED) || tag != w.layout_tag)
                    return "layout mismatch on " + w.name;
            }
            while (k + 1 < op.weight_opd.size() && op.weight_opd[k + 1] == opd) ++k;
        }
        return std::string();
    };
}

static bool gt_dtype_matches_act(const char* dt, bool fp8_act) {
    if (!dt) return false;
    if (!fp8_act) {
        return std::strcmp(dt, "i8a8") == 0 || std::strcmp(dt, "i8a8h") == 0 ||
               std::strcmp(dt, "w4a8i8") == 0 || std::strcmp(dt, "w4a8i8h") == 0 ||
               std::strcmp(dt, "w4nl64a8i8h") == 0 || std::strcmp(dt, "w4nl32a8i8h") == 0;
    }
    return std::strcmp(dt, "mxfp4a8") == 0 || std::strcmp(dt, "fp8a8") == 0 ||
           std::strcmp(dt, "fp8a8f32") == 0 || std::strcmp(dt, "w4nl64a8h") == 0 ||
           std::strcmp(dt, "w4nl32a8h") == 0;
}

/* Parsed static specification for one routed trunk layer, shared between gpu_tail_probe_layers()
 * and GpuTail::open() so eligibility and execution can never drift apart. */
struct GtParsedLayer {
    int32_t       layer = -1;
    const OpInfo* gu_op = nullptr;
    const OpInfo* dn_op = nullptr;
    const OpInfo* q_op  = nullptr;
    int64_t       parts_cnt = 2;
    int64_t       n_reg = 0, top_k = 0, n_embd = 0;
    int64_t       wq0 = 0, wq1 = 0, wmax = 0;
    int64_t       a_group = 128, q_group = 128;
    int64_t       gu_N0 = 0, gu_N1 = 0, dn_K0 = 0, dn_K1 = 0;
    uint32_t      act_dtype = RAD_I8, q_dtype = RAD_I8;
    std::string   gu_dtype, dn_dtype, q_op_name, q_act;
    bool          gu_gated = false;
    bool          gu_relu2_fp8 = false;
    bool          gu_token = false;
    int64_t       min_ne = 1;
};

static bool gt_parse_layer(const Program& prog, Registry& tail_reg, int32_t layer,
                           const OpInfo* gu, const OpInfo* dn, GtParsedLayer* out) {
    if (!gu || !dn || !out) return false;
    GtParsedLayer L{};
    L.layer = layer;
    L.gu_op = gu;
    L.dn_op = dn;

    long long parts = 1, dn_parts = 1;
    long long N0 = 0, K0 = 0, N1 = 0, K1 = 0, DN0 = 0, DN1 = 0, DK0 = 0, DK1 = 0;
    long long n_reg = 0, top_k = 0, ag = 128, qg = 128;
    gu->base.get_i("parts", &parts);
    dn->base.get_i("parts", &dn_parts);
    if ((parts != 1 && parts != 2) || dn_parts != 1) return false;
    if (!gu->base.get_i("N", &N0) || !gu->base.get_i("K", &K0)) return false;
    N1 = N0; gu->base.get_i("N_odd", &N1);
    K1 = K0; gu->base.get_i("K_odd", &K1);
    if (!dn->base.get_i("N", &DN0) || !dn->base.get_i("K", &DK0)) return false;
    DN1 = DN0; dn->base.get_i("N_odd", &DN1);
    DK1 = DK0; dn->base.get_i("K_odd", &DK1);
    if (!gu->base.get_i("n_expert", &n_reg) || !gu->base.get_i("top_k", &top_k)) return false;
    gu->base.get_i("a_group", &ag);
    dn->base.get_i("a_group", &qg);
    const int64_t wq0 = N0 / parts, wq1 = N1 / parts;
    const int64_t wmax = std::max(wq0, wq1);
    if (wq0 <= 0 || wq1 <= 0 || K0 <= 0 || K0 != K1 || K0 != DN0 || DN0 != DN1 ||
        DK0 != wq0 || DK1 != wq1)
        return false;
    if (ag <= 0 || (K0 % ag) != 0 || qg <= 0 || (wq0 % qg) != 0 || (wq1 % qg) != 0) return false;
    if (n_reg <= 0 || n_reg > kGpuTailMaxNe || top_k <= 0 || top_k > kGpuTailTileSlots) return false;
    if (K0 > kGpuTailMaxEmbd || (K0 % 128) != 0) return false;
    if (wmax > kGpuTailMaxFf || (wq0 % 128) != 0 || (wq1 % 128) != 0) return false;

    auto op_2parity_ok = [&](const OpInfo& op) -> bool {
        int64_t c0 = 0, s0 = 0, c1 = 0, s1 = 0;
        for (size_t k = 0; k < op.weights.size() && k < op.weight_opd.size(); ++k) {
            const int32_t opd = op.weight_opd[k];
            if (opd == 2) ++c0;
            else if (opd == 3) ++s0;
            else if (opd == 6) ++c1;
            else if (opd == 7) ++s1;
            else return false;
        }
        return c0 == (n_reg + 1) / 2 && c1 == n_reg / 2 && s0 == c0 && s1 == c1;
    };
    if (!op_2parity_ok(*gu) || !op_2parity_ok(*dn)) return false;

    for (size_t oi = (size_t)gu->index + 1; oi < (size_t)dn->index && oi < prog.ops.size(); ++oi) {
        const OpInfo& cand = prog.ops[oi];
        if (parts == 2 && cand.op == "gated_had_quant_i8g") {
            long long qn = 0, grp = 0;
            if (!cand.base.get_i("n", &qn) || qn != wmax) continue;
            if (!cand.base.get_i("group", &grp) || (grp != 128 && grp != 256) || grp != qg) continue;
            const char* act = cand.base.get_s("act");
            const char* dt = cand.base.get_s("dtype");
            if (!act || (std::strcmp(act, "silu") != 0 && std::strcmp(act, "sigmoid") != 0)) continue;
            if (!dt || std::strcmp(dt, "bf16") != 0) continue;
            L.q_op = &cand;
            L.q_op_name = cand.op;
            L.q_act = act;
            L.q_group = grp;
            L.act_dtype = RAD_I8;
            L.q_dtype = RAD_I8;
            break;
        }
        if (parts == 1 && cand.op == "relu2_clamped_quant_fp8") {
            long long qn = 0, grp = 0;
            double lim = 0.0;
            if (!cand.base.get_i("n", &qn) || qn != wmax) continue;
            if (!cand.base.get_i("group", &grp) || grp != 32 || grp != qg) continue;
            if (!cand.base.get_f("limit", &lim) || !(lim > 0.0)) continue;
            const char* dt = cand.base.get_s("dtype");
            if (!dt || std::strcmp(dt, "bf16") != 0) continue;
            L.q_op = &cand;
            L.q_op_name = cand.op;
            L.q_act = "relu2";
            L.q_group = grp;
            L.act_dtype = RAD_F8E4M3;
            L.q_dtype = RAD_F8E4M3;
            break;
        }
    }
    if (!L.q_op) return false;

    const char* gdt = gu->base.get_s("dtype");
    const char* ddt = dn->base.get_s("dtype");
    const bool fp8_act = (L.act_dtype == RAD_F8E4M3);
    if (!gt_dtype_matches_act(gdt, fp8_act) || !gt_dtype_matches_act(ddt, fp8_act)) return false;

    L.parts_cnt = parts;
    L.n_reg = n_reg; L.top_k = top_k; L.n_embd = K0;
    L.wq0 = wq0; L.wq1 = wq1; L.wmax = wmax;
    L.a_group = ag;
    L.gu_N0 = N0; L.gu_N1 = N1; L.dn_K0 = DK0; L.dn_K1 = DK1;
    L.gu_dtype = gdt; L.dn_dtype = ddt;

    const bool is_mxfp4 = L.gu_dtype == "mxfp4a8" || L.dn_dtype == "mxfp4a8";
    L.min_ne = is_mxfp4 ? 2 : 1;

    const Registry::RowFilter gu_filt = gt_layout_filter(prog, *gu);
    const Registry::RowFilter dn_filt = gt_layout_filter(prog, *dn);

    auto bands_ok = [&](const char* op_name, int64_t hi, const Geometry& g,
                        const Registry::RowFilter* filt) -> bool {
        const std::vector<Band> bs = tail_reg.build_bands(op_name, "M", 1, hi, g, filt);
        if (bs.empty()) return false;
        for (const Band& b : bs)
            if (!b.dom[RAD_DOMAIN_DEVICE].row) return false;
        return true;
    };

    /* Match MoeQ::declare()'s exact SwiGLU fusion constraints (no gate_cap, up_cap, limit, alpha,
     * or step) so fused moe_gemm_q_gated never alters activation semantics on clamped/alpha models. */
    double f_dummy = 0.0;
    long long i_dummy = 0;
    const bool plain_silu =
        L.q_act == "silu" &&
        (!L.q_op->base.get_f("gate_cap", &f_dummy) || f_dummy == 0.0) &&
        (!L.q_op->base.get_f("up_cap", &f_dummy) || f_dummy == 0.0) &&
        (!L.q_op->base.get_f("limit", &f_dummy) || f_dummy == 0.0) &&
        (!L.q_op->base.get_f("alpha", &f_dummy) || f_dummy == 0.0) &&
        (!L.q_op->base.get_i("step", &i_dummy) || i_dummy == 0);
    const bool can_fuse_gated =
        L.parts_cnt == 2 && L.wq0 == L.wq1 && L.gu_dtype == "i8a8h" && plain_silu &&
        L.q_group == 128 && L.n_reg >= 2;
    if (can_fuse_gated) {
        Geometry g = gu->base;
        g.set_i("n_expert", L.n_reg);
        g.set_s("a_order", "token");
        if (bands_ok("moe_gemm_q_gated", kGpuTailTileRows, g, &gu_filt)) {
            L.gu_gated = true;
            L.gu_token = true;
            L.min_ne = std::max<int64_t>(L.min_ne, 2);
        }
    }
    const bool can_fuse_relu2 =
        !L.gu_gated && L.parts_cnt == 1 && L.gu_dtype == "mxfp4a8" &&
        L.q_op_name == "relu2_clamped_quant_fp8" &&
        (L.wq0 % 32) == 0 && (L.wq1 % 32) == 0 && L.n_reg >= 2;
    if (can_fuse_relu2) {
        Geometry g = gu->base;
        double lim = 0.0;
        long long rnd = 0, ue8 = 0;
        L.q_op->base.get_f("limit", &lim);
        L.q_op->base.get_i("round", &rnd);
        L.q_op->base.get_i("ue8m0", &ue8);
        g.set_i("n_expert", L.n_reg);
        g.set_s("a_order", "token");
        g.set_f("limit", lim);
        g.set_i("round", rnd);
        g.set_i("out_group", L.q_group);
        g.set_i("ue8m0", ue8);
        if (bands_ok("moe_gemm_q_relu2_fp8", kGpuTailTileRows, g, &gu_filt)) {
            L.gu_relu2_fp8 = true;
            L.gu_token = true;
            L.min_ne = std::max<int64_t>(L.min_ne, 2);
        }
    }
    if (!L.gu_gated && !L.gu_relu2_fp8) {
        Geometry g_tok = gu->base;
        g_tok.set_i("n_expert", L.n_reg);
        g_tok.set_s("a_order", "token");
        if (bands_ok("moe_gemm_q", kGpuTailTileRows, g_tok, &gu_filt)) {
            L.gu_token = true;
        } else {
            Geometry g_srt = gu->base;
            g_srt.set_i("n_expert", L.n_reg);
            g_srt.set_s("a_order", "sorted");
            if (!bands_ok("moe_gemm_q", kGpuTailTileRows, g_srt, &gu_filt)) return false;
        }
        if (!bands_ok(L.q_op_name.c_str(), kGpuTailTileSlots, L.q_op->base, nullptr)) return false;
    }

    Geometry dn_g = dn->base;
    dn_g.set_i("n_expert", L.n_reg);
    if (!bands_ok("moe_gemm_q", kGpuTailTileRows, dn_g, &dn_filt)) return false;

    *out = std::move(L);
    return true;
}

static void gt_collect_layer_ops(const Program& prog, int32_t n_layers,
                                 std::vector<const OpInfo*>* gu_op,
                                 std::vector<const OpInfo*>* dn_op,
                                 std::vector<uint8_t>* disqualified) {
    gu_op->assign((size_t)n_layers, nullptr);
    dn_op->assign((size_t)n_layers, nullptr);
    disqualified->assign((size_t)n_layers, 0);
    std::vector<int> q_cnt((size_t)n_layers, 0);

    for (const OpInfo& op : prog.ops) {
        if (op.lora_declined || op.optional_declined || op.weights.empty()) continue;
        const rad_weight w0 = op.weights[0];
        if (!w0 || (size_t)w0 >= prog.weights.size()) continue;
        const WeightInfo& wi = prog.weights[(size_t)w0];
        const int32_t l = wi.decl.group.layer;
        if (l < 0 || l >= n_layers) continue;
        if (op.op == "moe_bias_add" || op.op == "moe_gemm" || op.op == "moe_gemm_ggml" ||
            op.op == "moe_gemm_q_mod4" || op.op == "moe_gemm_q_sparse6") {
            (*disqualified)[(size_t)l] = 1;
            continue;
        }
        if (op.op != "moe_gemm_q" || wi.decl.access != RAD_ACCESS_CONDITIONAL) continue;
        const int idx = q_cnt[(size_t)l]++;
        if (idx == 0) (*gu_op)[(size_t)l] = &op;
        else if (idx == 1) (*dn_op)[(size_t)l] = &op;
        else (*disqualified)[(size_t)l] = 1;
    }
}

}  /* namespace */

int gpu_tail_probe_layers(const Program& prog, Registry& base_reg,
                          const std::shared_ptr<const ResolvedPluginOptions>& opts,
                          int tail_device, GpuTailProbe* out) {
    if (!out) return 0;
    *out = GpuTailProbe{};
    if (tail_device < 0) return 0;

    const int32_t n_trunk = (prog.drafter.kind != RAD_DRAFT_NONE && prog.meta.n_layers > 0)
                                ? (int32_t)prog.meta.n_layers
                                : -1;
    int32_t max_layer = -1;
    for (size_t i = 1; i < prog.weights.size(); ++i) {
        const WeightInfo& wi = prog.weights[i];
        if (wi.decl.access == RAD_ACCESS_CONDITIONAL && wi.decl.group.layer >= 0 &&
            (n_trunk < 0 || wi.decl.group.layer < n_trunk))
            max_layer = std::max(max_layer, wi.decl.group.layer);
    }
    if (max_layer < 0) return 0;

    const int32_t n_layers = max_layer + 1;
    out->layers.assign((size_t)n_layers, 0);
    std::vector<const OpInfo*> gu_op, dn_op;
    std::vector<uint8_t> disqualified;
    gt_collect_layer_ops(prog, n_layers, &gu_op, &dn_op, &disqualified);

    std::unique_ptr<Registry> tail_reg = base_reg.share();
    if (opts) tail_reg->set_plugin_options(opts);
    tail_reg->set_code_device(tail_device);

    for (int32_t l = 0; l < n_layers; ++l) {
        if (disqualified[(size_t)l] || !gu_op[(size_t)l] || !dn_op[(size_t)l]) continue;
        GtParsedLayer parsed{};
        if (!gt_parse_layer(prog, *tail_reg, l, gu_op[(size_t)l], dn_op[(size_t)l], &parsed))
            continue;
        out->layers[(size_t)l] = 1;
        out->max_embd = std::max(out->max_embd, parsed.n_embd);
        out->max_ff   = std::max(out->max_ff, parsed.wmax);
        out->max_nas  = std::max(out->max_nas, parsed.n_embd / parsed.a_group);
        ++out->n_eligible;
    }

    if (out->n_eligible > 0) {
        for (size_t i = 1; i < prog.weights.size(); ++i) {
            const WeightInfo& wi = prog.weights[i];
            if (wi.decl.access != RAD_ACCESS_CONDITIONAL || wi.alias_of > 0) continue;
            const int32_t l = wi.decl.group.layer;
            if (l >= 0 && (size_t)l < out->layers.size() && out->layers[(size_t)l]) {
                out->eligible_bytes += wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
            }
        }
    }
    return out->n_eligible;
}

int64_t gpu_tail_host_ring_bytes(int64_t max_embd, int64_t max_nas) {
    if (max_embd <= 0 || max_nas <= 0) return 0;
    const int64_t aq_bytes = (int64_t)kGpuTailTileRows * max_embd;
    const int64_t as_bytes = (int64_t)kGpuTailTileRows * max_nas * 4;
    const int64_t plane_bytes = (int64_t)kGpuTailTileSlots * max_embd * 2;
    const GtPack worst = gt_pack_layout(kGpuTailTileSlots, max_embd, max_nas, kGpuTailMaxNe,
                                        kGpuTailTileSlots, kGpuTailTileRows, kGpuTailTileSlots,
                                        true);
    const int64_t per_slot = (int64_t)sizeof(gt::Mailbox) + aq_bytes + as_bytes +
                             (int64_t)sizeof(gt::OutMeta) + plane_bytes + worst.total;
    return (int64_t)sizeof(gt::HostStats) + (int64_t)gt::kRingSlots * per_slot;
}

/* ==================================================================== GpuTail */

namespace {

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

static inline void gt_sleep_us(int64_t us) {
    struct timespec ts{};
    ts.tv_sec = us / 1000000LL;
    ts.tv_nsec = (us % 1000000LL) * 1000LL;
    nanosleep(&ts, nullptr);
}

static inline void gt_futex_wait(std::atomic<uint32_t>* addr, uint32_t val, int64_t timeout_ms) {
    struct timespec ts{};
    ts.tv_sec = timeout_ms / 1000;
    ts.tv_nsec = (timeout_ms % 1000) * 1000000LL;
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, val, &ts, nullptr, 0);
}

static inline void gt_futex_wake(std::atomic<uint32_t>* addr) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr,
            nullptr, 0);
}

#if defined(__x86_64__)
static bool gt_have_mwaitx() {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (__get_cpuid_max(0x80000000u, nullptr) < 0x80000001u) return false;
        __cpuid(0x80000001u, a, b, c, d);
        return (c & (1u << 29)) != 0;
    }();
    return ok;
}

static bool gt_have_waitpkg() {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (__get_cpuid_max(0, nullptr) < 7u) return false;
        __cpuid_count(7u, 0u, a, b, c, d);
        return (c & (1u << 5)) != 0;
    }();
    return ok;
}

static inline void gt_mwaitx_nap(const volatile uint32_t* line, uint32_t expected) {
    asm volatile("monitorx" :: "a"(line), "c"(0u), "d"(0u) : "memory");
    if (__atomic_load_n(line, __ATOMIC_ACQUIRE) != expected) {
        const uint32_t ticks = 150000u; /* ~40 us on ~3.5 GHz TSC */
        asm volatile("mwaitx" :: "a"(0u), "b"(ticks), "c"(2u) : "memory");
    }
}

static inline void gt_umwait_nap(const volatile uint32_t* line, uint32_t expected) {
    asm volatile(".byte 0xf3, 0x0f, 0xae, 0xf0" :: "a"(line) : "memory");
    if (__atomic_load_n(line, __ATOMIC_ACQUIRE) != expected) {
        const uint64_t deadline = __rdtsc() + 150000ull;
        const uint32_t lo = (uint32_t)deadline, hi = (uint32_t)(deadline >> 32);
        asm volatile(".byte 0xf2, 0x0f, 0xae, 0xf1" :: "a"(lo), "d"(hi), "c"(1u)
                     : "cc", "memory");
    }
}
#endif

static inline float gt_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t gt_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline int gt_ne_bucket_idx(int64_t nl, int64_t n_reg, int64_t* ne_eff_out) {
    for (int i = 0; i < kNumNeBuckets; ++i) {
        if (kNeBuckets[i] >= nl || kNeBuckets[i] >= n_reg) {
            if (ne_eff_out) *ne_eff_out = std::min(kNeBuckets[i], n_reg);
            return i;
        }
    }
    if (ne_eff_out) *ne_eff_out = n_reg;
    return kNumNeBuckets - 1;
}

static inline RadTensor gt_t1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}

static inline RadTensor gt_t2(void* p, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1;
    return t;
}

static inline RadTensor gt_wtab(void* p, uint32_t dt, int64_t ne, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 3;
    t.shape[0] = ne; t.shape[1] = r; t.shape[2] = c;
    t.stride[0] = 0; t.stride[1] = c; t.stride[2] = 1;
    return t;
}

static bool gt_extract_op_weights(const Program& prog, const OpInfo& op, int64_t n_reg,
                                  std::vector<rad_weight>* codes,
                                  std::vector<rad_weight>* scales) {
    codes->assign((size_t)n_reg, 0);
    scales->assign((size_t)n_reg, 0);
    int64_t c0 = 0, s0 = 0, c1 = 0, s1 = 0;
    for (size_t k = 0; k < op.weights.size() && k < op.weight_opd.size(); ++k) {
        const rad_weight wid = op.weights[k];
        if (!wid || (size_t)wid >= prog.weights.size()) return false;
        const int32_t opd = op.weight_opd[k];
        int64_t e = -1;
        if (opd == 2)      { e = 2 * c0++; if (e < n_reg) (*codes)[(size_t)e] = wid; }
        else if (opd == 3) { e = 2 * s0++; if (e < n_reg) (*scales)[(size_t)e] = wid; }
        else if (opd == 6) { e = 2 * c1++ + 1; if (e < n_reg) (*codes)[(size_t)e] = wid; }
        else if (opd == 7) { e = 2 * s1++ + 1; if (e < n_reg) (*scales)[(size_t)e] = wid; }
        else return false;
        if (e < 0 || e >= n_reg) return false;
    }
    for (int64_t e = 0; e < n_reg; ++e)
        if (!(*codes)[(size_t)e] || !(*scales)[(size_t)e]) return false;
    return true;
}

struct GtKernelInst {
    Resolved r;
    int64_t  scratch_bytes = 0;
};

struct GtBucketKernels {
    int64_t                   ne_eff = 0;
    std::vector<Band>         gu_bands;
    std::vector<Band>         dn_bands;
    std::vector<GtKernelInst> gu_inst;
    std::vector<GtKernelInst> dn_inst;
    bool                      ready = false;

    const GtKernelInst* pick_gu(int64_t m) const {
        for (size_t i = 0; i < gu_bands.size(); ++i)
            if (m <= gu_bands[i].hi) return &gu_inst[i];
        return gu_inst.empty() ? nullptr : &gu_inst.back();
    }
    const GtKernelInst* pick_dn(int64_t m) const {
        for (size_t i = 0; i < dn_bands.size(); ++i)
            if (m <= dn_bands[i].hi) return &dn_inst[i];
        return dn_inst.empty() ? nullptr : &dn_inst.back();
    }
};

struct GtGeomTable {
    std::array<GtBucketKernels, kNumNeBuckets> buckets{};
    std::vector<Band>         q_bands;
    std::vector<GtKernelInst> q_inst;

    const GtKernelInst* pick_q(int64_t T) const {
        for (size_t i = 0; i < q_bands.size(); ++i)
            if (T <= q_bands[i].hi) return &q_inst[i];
        return q_inst.empty() ? nullptr : &q_inst.back();
    }
};

struct GtLayer : GtParsedLayer {
    bool        eligible = false;
    bool        has_peer = false;
    int32_t     geom_id = -1;
    bool        pad_topk = true;
    uint32_t    dt4[4] = {};
    int64_t     sh4[2][4][2] = {};
    int64_t     bytes_per_expert = 0;
    gt::PeerMask peer_mask{};
    std::vector<std::array<void*, 4>> peer_ptrs;
    std::string geom_key;
};

struct RingSlot {
    gt::Mailbox* box_host = nullptr;
    gt::Mailbox* box_dev  = nullptr;
    int8_t*      aq_host  = nullptr;
    float*       as_host  = nullptr;
    gt::OutMeta* meta_host = nullptr;
    gt::OutMeta* meta_dev  = nullptr;
    uint16_t*    plane_host = nullptr;
    uint16_t*    plane_dev  = nullptr;
    uint8_t*     stage_host = nullptr;
    uint8_t*     stage_dev  = nullptr;
};

class GpuTail final : public ExpertTail {
public:
    explicit GpuTail(const GpuTailConfig& cfg) : cfg_(cfg) {}
    ~GpuTail() override { close(); }

    bool open();

    const char* name() const override { return "gpu_tail"; }
    int  device() const override { return tail_dev_; }
    bool serves(int32_t layer) const override {
        return !closed_ && layer >= 0 && (size_t)layer < layers_.size() &&
               layers_[(size_t)layer].has_peer;
    }
    TailTile tile() const override {
        return TailTile{ kGpuTailTileRows, kGpuTailTileSlots, /*gather_merge=*/true };
    }

    int  post(Ctx& ctx, const RadTailPost& d) override;
    int  merge(Ctx& ctx, rad_buf edn, int64_t n_embd) override;
    int  merge_add(Ctx& ctx, rad_buf y, int64_t n_embd, int64_t r0, int64_t rows) override;
    bool failed() const override { return is_halted(); }
    bool wedged() const override { return wedged_.load(std::memory_order_acquire) != 0; }
    void collect_discardable(std::vector<std::pair<const void*, int64_t>>* out) const override;
    void kick() override;
    void idle() override;
    int  quiesce() override;
    void poll(Ctx& ctx) override;
    TailMetrics snapshot() const override;
    void close() override;

private:
    bool is_halted() const {
        return dead_.load(std::memory_order_acquire) != 0 ||
               (group_dead_ && group_dead_->load(std::memory_order_acquire) != 0) ||
               (hst_host_ && __atomic_load_n(&hst_host_->dead, __ATOMIC_ACQUIRE) != 0u);
    }
    void latch_dead(int32_t layer, bool is_timeout);
    bool prebuild_geom(const GtLayer& sample, GtGeomTable& gt_tbl, int64_t* max_scratch);
    int  launch_inst(const GtKernelInst& k, RadTensor* t, int n_t);
    int  complete_slot_fail(int slot, uint64_t* sig_word, int32_t layer, bool is_timeout, int rc);
    int  wait_tail_done(int slot, uint64_t* sig_word, int32_t layer);
    int  run_pass(int slot, uint32_t seq);
    void worker_loop();

    GpuTailConfig cfg_;
    int rank_ = 0, world_ = 1, rank_dev_ = -1, tail_dev_ = -1, tail_wgp_ = 0;
    std::string tail_arch_;
    bool check_ = false;
    bool closed_ = true;
    int64_t peer_experts_ = 0;
    int64_t peer_slab_bytes_ = 0;
    int64_t max_embd_ = 0, max_wmax_ = 0, max_nas_ = 0, max_nqs_ = 0;
    int64_t stage_cap_ = 0;
    bool any_ungated_ = false;

    std::unique_ptr<Registry> tail_reg_;
    std::vector<GtLayer>      layers_;
    std::vector<GtGeomTable>  geoms_;

    /* Rank-GPU state & hardware completion signal event. */
    gt::Ctl*       ctl_ = nullptr;
    RadEvent       rank_ev_ = nullptr;   /* rad_event_dma + rad_event_wait BARRIER_AND */
    gt::HostStats* hst_host_ = nullptr;
    gt::HostStats* hst_dev_  = nullptr;

    /* Bounded 2-slot ping-pong ring (pinned host-mapped). */
    RingSlot ring_[gt::kRingSlots]{};

    /* Tail-GPU stream, non-local system-scope completion event, and pre-allocated working buffers. */
    RadStream tail_stream_ = nullptr;
    RadEvent  tail_done_ev_ = nullptr;
    uint64_t  d_act_ = 0, d_egu_ = 0, d_qq_ = 0, d_qs_ = 0, d_yout_ = 0, d_scratch_ = 0;
    int64_t   d_egu_bytes_ = 0, d_qq_bytes_ = 0, d_qs_bytes_ = 0, d_yout_bytes_ = 0;
    int64_t   d_scratch_cap_ = 0;

    /* Bounded watchdog & test stall hook. */
    int64_t  timeout_ms_ = 5000;
    int      stall_layer_ = -1;
    uint64_t stall_after_ = 0;
    int      stall_ms_ = 0;
    bool     stalled_once_ = false;

    /* Worker thread & host-side L1 scratch (zero allocations on hot path). */
    std::thread           worker_;
    std::mutex            quiesce_mu_;
    std::atomic<int>      stop_{ 0 };
    std::atomic<int>      dead_{ 0 };
    std::atomic<int>      tail_inflight_{ 0 };
    std::atomic<int>      wedged_{ 0 };
    bool                  tail_ev_recorded_ = false;
    std::shared_ptr<std::atomic<int>> group_dead_;
    std::atomic<int>      eng_idle_{ 0 };
    std::atomic<uint64_t> idle_since_ns_{ 0 };
    std::atomic<uint32_t> kick_{ 0 };
    std::atomic<int>      sleeping_{ 0 };
    bool                  dead_reported_ = false;
    uint64_t              check_passes_ = 0;
    double                check_max_abs_ = 0.0;

    std::vector<gt::Job>  jobs_l_;
    std::vector<int32_t>  slot_l_;
    std::vector<float>    ew_l_;
    std::vector<uint32_t> tok_seen_;
    std::vector<int32_t>  tok_map_;
    std::vector<int32_t>  tok_cnt_;
    std::vector<int32_t>  tok_cur_;
    uint32_t              tok_gen_ = 0;

    struct LiveCounters {
        std::atomic<uint64_t> passes{ 0 };
        std::atomic<uint64_t> expert_runs{ 0 };
        std::atomic<uint64_t> rows{ 0 };
        std::atomic<uint64_t> pads{ 0 };
        std::atomic<uint64_t> empty{ 0 };
        std::atomic<uint64_t> failed{ 0 };
        std::atomic<uint64_t> bytes_read{ 0 };
        std::atomic<uint64_t> act_bytes{ 0 };
        std::atomic<uint64_t> busy_ns{ 0 };
        std::atomic<uint64_t> wait_ns{ 0 };
    } live_;
};

void GpuTail::latch_dead(int32_t layer, bool is_timeout) {
    if (hst_host_) {
        __atomic_store_n(&hst_host_->err_layer, (uint32_t)std::max(0, layer), __ATOMIC_RELAXED);
        if (is_timeout)
            __atomic_fetch_add(&hst_host_->timeouts, 1ull, __ATOMIC_RELAXED);
        else
            __atomic_fetch_add(&hst_host_->failures, 1ull, __ATOMIC_RELAXED);
        __atomic_store_n(&hst_host_->dead, 1u, __ATOMIC_RELEASE);
    }
    dead_.store(1, std::memory_order_release);
    if (group_dead_) group_dead_->store(1, std::memory_order_release);
    live_.failed.fetch_add(1, std::memory_order_relaxed);
}

bool GpuTail::prebuild_geom(const GtLayer& L, GtGeomTable& tbl, int64_t* max_scratch) {
    const Program& P = *cfg_.program;
    const Registry::RowFilter gu_filt = gt_layout_filter(P, *L.gu_op);
    const Registry::RowFilter dn_filt = gt_layout_filter(P, *L.dn_op);

    auto init_bands = [&](std::vector<Band>& bands, std::vector<GtKernelInst>& insts) -> bool {
        if (bands.empty()) return false;
        insts.resize(bands.size());
        for (size_t i = 0; i < bands.size(); ++i) {
            Resolved& res = bands[i].dom[RAD_DOMAIN_DEVICE];
            if (!res.row) return false;
            if (tail_reg_->init_instance(res, rank_, world_) < 0) return false;
            const int64_t sb = tail_reg_->scratch_size(res, rank_, world_);
            if (sb < 0) return false;
            if (sb > *max_scratch) *max_scratch = sb;
            insts[i].r = res;
            insts[i].scratch_bytes = sb;
        }
        return true;
    };

    /* Pre-build all reachable ne_eff buckets upfront. Tolerate sparse smaller buckets (< L.n_reg)
     * failing selection/init since run_pass() promotes to the next ready bucket; only require the
     * full-n_reg bucket to succeed so startup never aborts on an unnecessary small bucket. */
    int64_t prev_ne = -1;
    bool full_ready = false;
    for (int bi = 0; bi < kNumNeBuckets; ++bi) {
        const int64_t ne_eff = std::min(kNeBuckets[bi], L.n_reg);
        if (ne_eff < L.min_ne || ne_eff == prev_ne) continue;
        prev_ne = ne_eff;

        GtBucketKernels& bk = tbl.buckets[(size_t)bi];
        bk.ne_eff = ne_eff;

        Geometry gu_g = L.gu_op->base;
        gu_g.set_i("n_expert", ne_eff);
        gu_g.set_s("a_order", L.gu_token ? "token" : "sorted");
        const char* gu_op_name = "moe_gemm_q";
        if (L.gu_gated) {
            gu_op_name = "moe_gemm_q_gated";
        } else if (L.gu_relu2_fp8) {
            gu_op_name = "moe_gemm_q_relu2_fp8";
            double lim = 0.0;
            long long rnd = 0, ue8 = 0;
            L.q_op->base.get_f("limit", &lim);
            L.q_op->base.get_i("round", &rnd);
            L.q_op->base.get_i("ue8m0", &ue8);
            gu_g.set_f("limit", lim);
            gu_g.set_i("round", rnd);
            gu_g.set_i("out_group", L.q_group);
            gu_g.set_i("ue8m0", ue8);
        }
        bk.gu_bands = tail_reg_->build_bands(gu_op_name, "M", 1, kGpuTailTileRows, gu_g, &gu_filt);

        Geometry dn_g = L.dn_op->base;
        dn_g.set_i("n_expert", ne_eff);
        bk.dn_bands = tail_reg_->build_bands("moe_gemm_q", "M", 1, kGpuTailTileRows, dn_g, &dn_filt);

        if (init_bands(bk.gu_bands, bk.gu_inst) && init_bands(bk.dn_bands, bk.dn_inst)) {
            bk.ready = true;
            if (ne_eff == L.n_reg) full_ready = true;
        } else {
            bk.gu_bands.clear(); bk.gu_inst.clear();
            bk.dn_bands.clear(); bk.dn_inst.clear();
        }
    }
    if (!full_ready) return false;

    if (!L.gu_gated && !L.gu_relu2_fp8) {
        Geometry qg = L.q_op->base;
        tbl.q_bands = tail_reg_->build_bands(L.q_op_name, "M", 1, kGpuTailTileSlots, qg);
        if (!init_bands(tbl.q_bands, tbl.q_inst)) return false;
    }
    return true;
}

bool GpuTail::open() {
    if (!cfg_.program || !cfg_.plan || !cfg_.peer_slab || !cfg_.base_registry ||
        cfg_.rank_device < 0 || cfg_.tail_device < 0 || !cfg_.rank_stream)
        return false;

    rank_ = cfg_.rank;
    world_ = cfg_.world_size;
    rank_dev_ = cfg_.rank_device;
    tail_dev_ = cfg_.tail_device;
    check_ = cfg_.check;
    group_dead_ = cfg_.group_dead ? cfg_.group_dead : std::make_shared<std::atomic<int>>(0);
    peer_slab_bytes_ = cfg_.peer_slab->total_bytes();
    if (peer_slab_bytes_ <= 0) return false;

    if (const char* env_to = std::getenv("RADIANCE_GPU_TAIL_TIMEOUT_MS")) {
        const long v = std::strtol(env_to, nullptr, 10);
        if (v > 0) timeout_ms_ = std::clamp<int64_t>(v, 50, 60000);
    }
    if (const char* env_st = std::getenv("RADIANCE_GPU_TAIL_TEST_STALL")) {
        stall_layer_ = std::atoi(env_st);
        stall_ms_ = (int)timeout_ms_ + 250;
        if (const char* ea = std::getenv("RADIANCE_GPU_TAIL_TEST_STALL_AFTER"))
            stall_after_ = (uint64_t)std::max(0LL, std::atoll(ea));
        if (const char* em = std::getenv("RADIANCE_GPU_TAIL_TEST_STALL_MS"))
            stall_ms_ = std::clamp(std::atoi(em), 10, 60000);
    }

    RadDeviceProps tp{};
    if (rad_dev_props(tail_dev_, &tp) < 0 || tp.is_host_backend || tp.vram_bytes <= 0) {
        RAD_WARN("rank %d: gpu tail: card %d is unusable: %s", rank_, tail_dev_,
                 rad_dev_last_error());
        return false;
    }
    tail_arch_ = tp.arch;
    tail_wgp_ = tp.n_cu;

    tail_reg_ = cfg_.base_registry->share();
    if (cfg_.plugin_options) tail_reg_->set_plugin_options(cfg_.plugin_options);
    tail_reg_->set_code_device(tail_dev_);

    const Program& P = *cfg_.program;
    const Plan& plan = *cfg_.plan;
    int32_t max_layer = -1;
    for (const MoveUnit& mu : plan.units)
        if (mu.tier == Tier::PeerVRAM && mu.layer >= 0)
            max_layer = std::max(max_layer, mu.layer);
    if (max_layer < 0) return false;

    const int32_t n_layers = max_layer + 1;
    layers_.assign((size_t)n_layers, GtLayer{});
    for (const MoveUnit& mu : plan.units) {
        if (mu.tier == Tier::PeerVRAM && mu.layer >= 0 && mu.layer < n_layers &&
            mu.expert >= 0 && mu.expert < kGpuTailMaxNe) {
            layers_[(size_t)mu.layer].has_peer = true;
            gt::mask_set(layers_[(size_t)mu.layer].peer_mask, mu.expert);
            ++peer_experts_;
        }
    }

    std::vector<const OpInfo*> gu_ops, dn_ops;
    std::vector<uint8_t> disqualified;
    gt_collect_layer_ops(P, n_layers, &gu_ops, &dn_ops, &disqualified);

    std::unordered_map<std::string, int32_t> geom_ids;
    std::vector<size_t> geom_samples;
    int n_bound_layers = 0;

    for (int32_t l = 0; l < n_layers; ++l) {
        GtLayer& L = layers_[(size_t)l];
        if (!L.has_peer) continue;
        if (disqualified[(size_t)l] ||
            !gt_parse_layer(P, *tail_reg_, l, gu_ops[(size_t)l], dn_ops[(size_t)l], &L)) {
            RAD_WARN("rank %d: gpu tail cannot bind peer layer %d", rank_, l);
            return false;
        }
        if (!L.gu_gated && !L.gu_relu2_fp8) any_ungated_ = true;

        std::vector<rad_weight> wgu, wgus, wdn, wdns;
        if (!gt_extract_op_weights(P, *L.gu_op, L.n_reg, &wgu, &wgus) ||
            !gt_extract_op_weights(P, *L.dn_op, L.n_reg, &wdn, &wdns)) {
            RAD_WARN("rank %d: gpu tail weight extraction failed at layer %d", rank_, l);
            return false;
        }

        L.peer_ptrs.assign((size_t)L.n_reg, std::array<void*, 4>{ nullptr, nullptr, nullptr, nullptr });
        for (int64_t e = 0; e < L.n_reg; ++e) {
            if (!gt::mask_has(L.peer_mask, (int)e)) continue;
            void* p0 = cfg_.peer_slab->weight_ptr(wgu[(size_t)e]);
            void* p1 = cfg_.peer_slab->weight_ptr(wgus[(size_t)e]);
            void* p2 = cfg_.peer_slab->weight_ptr(wdn[(size_t)e]);
            void* p3 = cfg_.peer_slab->weight_ptr(wdns[(size_t)e]);
            if (!p0 || !p1 || !p2 || !p3) {
                RAD_WARN("rank %d: gpu tail peer expert %lld missing PeerSlab pointer at layer %d",
                         rank_, (long long)e, l);
                return false;
            }
            L.peer_ptrs[(size_t)e] = { p0, p1, p2, p3 };
        }

        const int64_t odd_e = L.n_reg > 1 ? 1 : 0;
        const rad_weight sample[2][4] = {
            { wgu[0], wgus[0], wdn[0], wdns[0] },
            { wgu[(size_t)odd_e], wgus[(size_t)odd_e], wdn[(size_t)odd_e], wdns[(size_t)odd_e] },
        };
        L.bytes_per_expert = 0;
        for (int k = 0; k < 4; ++k) {
            const WeightInfo& wi0 = P.weights[(size_t)sample[0][k]];
            L.dt4[k] = wi0.stored_dtype != RAD_DT_INVALID ? wi0.stored_dtype : wi0.decl.dtype;
            L.bytes_per_expert += wi0.stored_bytes > 0 ? wi0.stored_bytes : wi0.logical_bytes;
            for (int p = 0; p < 2; ++p) {
                const WeightInfo& wip = P.weights[(size_t)sample[p][k]];
                L.sh4[p][k][0] = wip.decl.rank >= 1 ? wip.decl.shape[0] : 1;
                L.sh4[p][k][1] = wip.decl.rank >= 2 ? wip.decl.shape[1] : 1;
            }
        }

        double qlim = 0.0, qgc = 0.0, quc = 0.0, qalpha = 0.0;
        long long qrnd = 0, que8 = 0, qstep = 0;
        const bool has_gc = L.q_op->base.get_f("gate_cap", &qgc);
        const bool has_uc = L.q_op->base.get_f("up_cap", &quc);
        const bool has_al = L.q_op->base.get_f("alpha", &qalpha);
        const bool has_st = L.q_op->base.get_i("step", &qstep);
        L.q_op->base.get_f("limit", &qlim);
        L.q_op->base.get_i("round", &qrnd);
        L.q_op->base.get_i("ue8m0", &que8);
        L.geom_key = fmt("%s|%s|%s|%s|%lld|%lld|%lld|%lld|%lld|%lld|%lld|%d|%d|%d|%.6g|%lld|%lld|"
                         "%d:%.6g|%d:%.6g|%d:%.6g|%d:%lld",
                         L.gu_dtype.c_str(), L.dn_dtype.c_str(), L.q_op_name.c_str(),
                         L.q_act.c_str(), (long long)L.parts_cnt, (long long)L.n_reg,
                         (long long)L.n_embd, (long long)L.wq0, (long long)L.wq1,
                         (long long)L.a_group, (long long)L.q_group, L.gu_gated ? 1 : 0,
                         L.gu_relu2_fp8 ? 1 : 0, L.gu_token ? 1 : 0, qlim, qrnd, que8,
                         has_gc ? 1 : 0, qgc, has_uc ? 1 : 0, quc, has_al ? 1 : 0, qalpha,
                         has_st ? 1 : 0, qstep);

        auto it = geom_ids.find(L.geom_key);
        if (it == geom_ids.end()) {
            const int32_t gid = (int32_t)geom_samples.size();
            geom_ids[L.geom_key] = gid;
            geom_samples.push_back((size_t)l);
            L.geom_id = gid;
        } else {
            L.geom_id = it->second;
        }

        L.eligible = true;
        max_embd_ = std::max(max_embd_, L.n_embd);
        max_wmax_ = std::max(max_wmax_, L.wmax);
        max_nas_  = std::max(max_nas_, L.n_embd / L.a_group);
        max_nqs_  = std::max(max_nqs_, L.wmax / L.q_group);
        ++n_bound_layers;
    }

    if (n_bound_layers == 0 || max_embd_ <= 0 || max_wmax_ <= 0) return false;

    const int saved_dev = dev_current();
    auto fail_open = [&](const char* why) -> bool {
        RAD_WARN("rank %d: gpu tail open failed on card %d (%s): %s", rank_, tail_dev_, why,
                 rad_dev_last_error());
        if (saved_dev >= 0) (void)rad_dev_set(saved_dev);
        close();
        return false;
    };

    /* 1. Probe hardware AQL completion signal support (rad_event_dma) and allocate rank ctl. */
    if (rad_dev_set(rank_dev_) < 0) return fail_open("rad_dev_set(rank_dev)");
    if (rad_event_create_as(&rank_ev_, RAD_EVENT_ACQUIRE_SYSTEM) < 0 || !rank_ev_)
        return fail_open("rad_event_create_as(rank_ev)");
    {
        uint32_t* probe_word = nullptr;
        if (rad_event_dma(rank_ev_, cfg_.rank_stream, &probe_word) < 0 || !probe_word)
            return fail_open("backend does not support rad_event_dma hardware signals");
        if (rad_event_dma_complete(rank_ev_, cfg_.rank_stream) < 0)
            return fail_open("rad_event_dma_complete probe failed");
    }

    ctl_ = static_cast<gt::Ctl*>(rad_dev_alloc(sizeof(gt::Ctl), RAD_MEM_DEVICE));
    if (!ctl_) return fail_open("alloc ctl");
    if (rad_memset_async(ctl_, 0, sizeof(gt::Ctl), cfg_.rank_stream) < 0)
        return fail_open("memset ctl");
    if (rad_stream_sync(cfg_.rank_stream) < 0) return fail_open("sync rank_stream");

    /* 2. Allocate pinned host-mapped bounded 2-slot ping-pong ring and HostStats. */
    auto alloc_mapped = [](int64_t bytes, void** host_out, void** dev_out) -> bool {
        void* h = rad_dev_alloc(bytes, RAD_MEM_HOST_MAPPED);
        if (!h) return false;
        std::memset(h, 0, (size_t)bytes);
        void* d = rad_dev_device_ptr(h);
        if (!d) { rad_dev_free(h, RAD_MEM_HOST_MAPPED); return false; }
        *host_out = h;
        *dev_out = d;
        return true;
    };

    void *h = nullptr, *d = nullptr;
    if (!alloc_mapped((int64_t)sizeof(gt::HostStats), &h, &d)) return fail_open("alloc HostStats");
    hst_host_ = static_cast<gt::HostStats*>(h);
    hst_dev_  = static_cast<gt::HostStats*>(d);

    const int64_t aq_bytes = (int64_t)kGpuTailTileRows * max_embd_;
    const int64_t as_bytes = (int64_t)kGpuTailTileRows * max_nas_ * 4;
    const int64_t plane_bytes = (int64_t)kGpuTailTileSlots * max_embd_ * 2;
    const GtPack worst = gt_pack_layout(kGpuTailTileSlots, max_embd_, max_nas_, kGpuTailMaxNe,
                                        kGpuTailTileSlots, kGpuTailTileRows, kGpuTailTileSlots,
                                        true);
    stage_cap_ = worst.total;

    for (int s = 0; s < gt::kRingSlots; ++s) {
        RingSlot& rs = ring_[s];
        if (!alloc_mapped((int64_t)sizeof(gt::Mailbox), &h, &d)) return fail_open("alloc Mailbox");
        rs.box_host = static_cast<gt::Mailbox*>(h);
        rs.box_dev  = static_cast<gt::Mailbox*>(d);

        void *aq_dev = nullptr, *as_dev = nullptr;
        if (!alloc_mapped(aq_bytes, &h, &aq_dev)) return fail_open("alloc aq");
        rs.aq_host = static_cast<int8_t*>(h);
        rs.box_host->aq_dev = (uint64_t)(uintptr_t)aq_dev;

        if (!alloc_mapped(as_bytes, &h, &as_dev)) return fail_open("alloc as");
        rs.as_host = static_cast<float*>(h);
        rs.box_host->as_dev = (uint64_t)(uintptr_t)as_dev;

        if (!alloc_mapped((int64_t)sizeof(gt::OutMeta), &h, &d)) return fail_open("alloc OutMeta");
        rs.meta_host = static_cast<gt::OutMeta*>(h);
        rs.meta_dev  = static_cast<gt::OutMeta*>(d);

        if (!alloc_mapped(plane_bytes, &h, &d)) return fail_open("alloc plane");
        rs.plane_host = static_cast<uint16_t*>(h);
        rs.plane_dev  = static_cast<uint16_t*>(d);

        if (!alloc_mapped(stage_cap_, &h, &d)) return fail_open("alloc stage");
        rs.stage_host = static_cast<uint8_t*>(h);
        rs.stage_dev  = static_cast<uint8_t*>(d);
    }
    gt_sfence();
    rad_dev_host_wrote();

    /* 3. Pre-build ALL kernel buckets and quantizer instances on tail_device upfront. */
    if (rad_dev_set(tail_dev_) < 0) return fail_open("rad_dev_set(tail_dev)");
    if (rad_stream_create(&tail_stream_, 1) < 0 || !tail_stream_)
        return fail_open("rad_stream_create(tail_stream)");
    /* Non-local (flags = 0): record releases at HSA_FENCE_SCOPE_SYSTEM so plane writes to pinned
     * host memory are globally visible to host and rank GPU once rad_event_query() reports 1. */
    if (rad_event_create_as(&tail_done_ev_, 0) < 0 || !tail_done_ev_)
        return fail_open("rad_event_create_as(tail_done_ev)");

    int64_t max_scratch = 0;
    geoms_.resize(geom_samples.size());
    for (size_t g = 0; g < geom_samples.size(); ++g) {
        if (!prebuild_geom(layers_[geom_samples[g]], geoms_[g], &max_scratch))
            return fail_open("prebuild tail kernel buckets");
    }

    auto alloc_tail = [](int64_t bytes, uint64_t* out) -> bool {
        void* p = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        if (!p) return false;
        *out = (uint64_t)(uintptr_t)p;
        return true;
    };
    if (!alloc_tail(stage_cap_, &d_act_)) return fail_open("alloc d_act");
    if (any_ungated_) {
        d_egu_bytes_ = (int64_t)kGpuTailTileSlots * 2 * max_wmax_ * 2;
        if (!alloc_tail(d_egu_bytes_, &d_egu_)) return fail_open("alloc d_egu");
    }
    d_qq_bytes_ = (int64_t)kGpuTailTileSlots * max_wmax_;
    d_qs_bytes_ = (int64_t)kGpuTailTileSlots * max_nqs_ * 4;
    d_yout_bytes_ = (int64_t)kGpuTailTileSlots * max_embd_ * 2;
    if (!alloc_tail(d_qq_bytes_, &d_qq_)) return fail_open("alloc d_qq");
    if (!alloc_tail(d_qs_bytes_, &d_qs_)) return fail_open("alloc d_qs");
    if (!alloc_tail(d_yout_bytes_, &d_yout_)) return fail_open("alloc d_yout");
    if (max_scratch > 0) {
        if (!alloc_tail(max_scratch, &d_scratch_)) return fail_open("alloc d_scratch");
        d_scratch_cap_ = max_scratch;
    }
    if (rad_stream_sync(tail_stream_) < 0) return fail_open("sync tail_stream");

    /* Pre-allocate host-side L1 scratch vectors for zero-allocation hot-path packing. */
    jobs_l_.resize(kGpuTailMaxNe);
    slot_l_.resize(kGpuTailTileSlots);
    ew_l_.resize(kGpuTailTileSlots);
    tok_seen_.assign(kGpuTailTileRows, 0);
    tok_map_.assign(kGpuTailTileRows, 0);
    tok_cnt_.assign(kGpuTailTileRows, 0);
    tok_cur_.assign(kGpuTailTileRows, 0);

    if (saved_dev >= 0) (void)rad_dev_set(saved_dev);

    closed_ = false;
    stop_.store(0, std::memory_order_release);
    dead_.store(0, std::memory_order_release);
    worker_ = std::thread([this] { worker_loop(); });

    RAD_INFO("rank %d: gpu tail armed on card %d (%s): %d layer(s), %zu geom(s) prebuilt, "
             "%lld peer experts (%s), AQL signal ring (%d slots, timeout %lld ms)%s",
             rank_, tail_dev_, tail_arch_.c_str(), n_bound_layers, geoms_.size(),
             (long long)peer_experts_, humanb(peer_slab_bytes_).c_str(), gt::kRingSlots,
             (long long)timeout_ms_, check_ ? " [RADIANCE_GPU_TAIL_CHECK=1]" : "");
    return true;
}

void GpuTail::collect_discardable(std::vector<std::pair<const void*, int64_t>>* out) const {
    if (!out || closed_) return;
    auto add = [&](uint64_t p, int64_t n) {
        if (p && n > 0) out->emplace_back((const void*)(uintptr_t)p, n);
    };
    add(d_act_, stage_cap_);
    add(d_egu_, d_egu_bytes_);
    add(d_qq_, d_qq_bytes_);
    add(d_qs_, d_qs_bytes_);
    add(d_yout_, d_yout_bytes_);
    add(d_scratch_, d_scratch_cap_);
}

int GpuTail::launch_inst(const GtKernelInst& k, RadTensor* t, int n_t) {
    if (!k.r.row || !k.r.row->info || !k.r.row->info->launch) return RAD_E_STATE;
    RadArgs a{};
    a.t = t;
    a.n_t = n_t;
    a.p = k.r.geom.params();
    a.n_p = k.r.geom.n_params();
    a.scratch = k.scratch_bytes > 0 ? (void*)(uintptr_t)d_scratch_ : nullptr;
    a.scratch_bytes = k.scratch_bytes;
    a.instance = k.r.instance;
    a.rank = rank_;
    a.world_size = world_;
    a.kv_used_max_h = -1;
    a.wgp_count = tail_wgp_;
    return k.r.row->info->launch(&a, tail_stream_);
}

int GpuTail::post(Ctx& ctx, const RadTailPost& d) {
    if (closed_ || d.layer < 0 || (size_t)d.layer >= layers_.size()) return 0;
    const GtLayer& L = layers_[(size_t)d.layer];
    if (!L.eligible || !L.has_peer) return 0;
    auto fail_post = [&](int rc, const char* why) -> int {
        std::string msg = fmt("rank %d: gpu tail post failed at layer %d (%s)", rank_, d.layer, why);
        RAD_ERR("%s", msg.c_str());
        ctx.tail_fail_step(rc, std::move(msg));
        return rc;
    };
    if (d.rows <= 0 || d.rows > kGpuTailTileRows || d.rows * d.top_k > kGpuTailTileSlots ||
        d.n_reg != L.n_reg || d.n_embd != L.n_embd || d.a_group != L.a_group)
        return fail_post(RAD_E_SHAPE, "tile/geometry mismatch on PeerVRAM layer");

    /* If any rank's tail halted mid-step (e.g. during pipelined issue_ahead), mirror dead into
     * hst_host_->dead so gt_post_k runs in stripped-noop mode (completing sig_word = 0 immediately)
     * and returns gmode ? 2 : 1: all TP ranks still execute their collectives symmetrically with
     * zero GPU deadlock, while Engine::step_loop() detects tail_failed() and discards the step
     * before commit. */
    if (is_halted() && hst_host_ &&
        __atomic_load_n(&hst_host_->dead, __ATOMIC_ACQUIRE) == 0u) {
        __atomic_store_n(&hst_host_->dead, 1u, __ATOMIC_RELEASE);
        gt_sfence();
        rad_dev_host_wrote();
    }

    RadStream s = ctx.tail_cur_stream();
    int32_t* eoff   = static_cast<int32_t*>(ctx.tail_buf_ptr(d.eoff));
    int32_t* sorted = static_cast<int32_t*>(ctx.tail_buf_ptr(d.sorted));
    int32_t* inv    = d.inv ? static_cast<int32_t*>(ctx.tail_buf_ptr(d.inv)) : nullptr;
    const char* aq  = static_cast<const char*>(ctx.tail_buf_ptr(d.aq));
    const char* as  = static_cast<const char*>(ctx.tail_buf_ptr(d.as));
    if (!eoff || !sorted || !aq || !as)
        return fail_post(RAD_E_INVAL, "missing activation or routing buffer");

    const void* ew_ptr = nullptr;
    if (d.gather_tail && d.ew) {
        const char* ew_base = static_cast<const char*>(ctx.tail_buf_ptr(d.ew));
        if (ew_base) ew_ptr = ew_base + d.r0 * d.top_k * (d.ew_f32 ? 4 : 2);
    }
    const int gmode = ew_ptr ? 1 : 0;
    const int64_t n_as = d.n_embd / d.a_group;

    uint32_t* sig_u32 = nullptr;
    if (rad_event_dma(rank_ev_, s, &sig_u32) < 0 || !sig_u32)
        return fail_post(RAD_E_DEVICE, "rad_event_dma failed");
    uint64_t* const sig_word = reinterpret_cast<uint64_t*>(sig_u32);

    if (rad_gt_post_launch(eoff, sorted, inv, (int)(d.rows * d.top_k), (int)d.n_reg, L.peer_mask,
                           (const int8_t*)(aq + d.r0 * d.n_embd),
                           (const float*)(as + d.r0 * n_as * 4), ew_ptr, d.ew_f32, (int)d.rows,
                           (int)d.n_embd, (int)n_as, (int)d.top_k, d.layer, gmode,
                           ring_[0].box_dev, ring_[1].box_dev, ctl_, hst_dev_, sig_word,
                           (void*)s) < 0) {
        __atomic_store_n(sig_word, 0ull, __ATOMIC_RELEASE);
        return fail_post(RAD_E_DEVICE, "rad_gt_post_launch failed");
    }
    return gmode ? 2 : 1;
}

int GpuTail::merge(Ctx& ctx, rad_buf edn, int64_t n_embd) {
    if (closed_) return RAD_OK;
    uint16_t* dst = static_cast<uint16_t*>(ctx.tail_buf_ptr(edn));
    if (!dst) return RAD_E_INVAL;
    RadStream s = ctx.tail_cur_stream();
    RAD_TRY(rad_event_wait(s, rank_ev_));
    if (rad_gt_merge_launch(ctl_, ring_[0].meta_dev, ring_[1].meta_dev, ring_[0].plane_dev,
                            ring_[1].plane_dev, dst, (int)n_embd, (void*)s) < 0)
        return RAD_E_DEVICE;
    return RAD_OK;
}

int GpuTail::merge_add(Ctx& ctx, rad_buf y, int64_t n_embd, int64_t r0, int64_t rows) {
    (void)rows;
    if (closed_) return RAD_OK;
    uint16_t* base = static_cast<uint16_t*>(ctx.tail_buf_ptr(y));
    if (!base) return RAD_E_INVAL;
    uint16_t* dst = base + r0 * n_embd;
    RadStream s = ctx.tail_cur_stream();
    RAD_TRY(rad_event_wait(s, rank_ev_));
    if (rad_gt_merge_add_launch(ctl_, ring_[0].meta_dev, ring_[1].meta_dev, ring_[0].plane_dev,
                                ring_[1].plane_dev, dst, (int)n_embd, (void*)s) < 0)
        return RAD_E_DEVICE;
    return RAD_OK;
}

void GpuTail::kick() {
    eng_idle_.store(0, std::memory_order_release);
    kick_.fetch_add(1, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire)) gt_futex_wake(&kick_);
}

void GpuTail::idle() {
    if (!eng_idle_.load(std::memory_order_acquire)) {
        idle_since_ns_.store(rad_mono_ns(), std::memory_order_release);
        eng_idle_.store(1, std::memory_order_release);
    }
}

int GpuTail::quiesce() {
    if (closed_ || !tail_stream_) return RAD_OK;
    /* Never block forever in rad_stream_sync() on a wedged tail GPU once halted. Return RAD_OK
     * here so Engine::drain_streams() does not trigger fatal() process aborts on rank-stream
     * drain; tail_poll()/tail_failed() reports the fault cleanly to step_loop() and park(). */
    if (is_halted()) return RAD_OK;
    std::lock_guard<std::mutex> lk(quiesce_mu_);
    if (is_halted()) return RAD_OK;
    const int saved = dev_current();
    int rc = RAD_OK;
    if (tail_dev_ >= 0 && (rc = rad_dev_set(tail_dev_)) >= 0)
        rc = rad_stream_sync(tail_stream_);
    if (saved >= 0) (void)rad_dev_set(saved);
    return rc;
}

void GpuTail::poll(Ctx& ctx) {
    if (closed_ || !hst_host_) return;
    if (is_halted()) {
        if (!dead_reported_) {
            dead_reported_ = true;
            const uint32_t layer = __atomic_load_n(&hst_host_->err_layer, __ATOMIC_RELAXED);
            const uint64_t to = __atomic_load_n(&hst_host_->timeouts, __ATOMIC_RELAXED);
            const uint64_t fl = __atomic_load_n(&hst_host_->failures, __ATOMIC_RELAXED);
            std::string msg = fmt("rank %d: gpu tail on card %d halted at layer %u "
                                  "(%llu timeouts, %llu failures)", rank_, tail_dev_, layer,
                                  (unsigned long long)to, (unsigned long long)fl);
            RAD_ERR("%s", msg.c_str());
            ctx.tail_fail_step(RAD_E_DEVICE, std::move(msg));
        } else {
            ctx.tail_fail_step(RAD_E_DEVICE,
                               fmt("rank %d: gpu tail on card %d is halted", rank_, tail_dev_));
        }
    }
}

TailMetrics GpuTail::snapshot() const {
    TailMetrics m;
    if (closed_) return m;
    m.on          = true;
    m.dev         = tail_dev_;
    m.arch        = tail_arch_;
    m.experts     = peer_experts_;
    m.slab_bytes  = peer_slab_bytes_;
    m.passes      = live_.passes.load(std::memory_order_relaxed);
    m.expert_runs = live_.expert_runs.load(std::memory_order_relaxed);
    m.rows        = live_.rows.load(std::memory_order_relaxed);
    m.pads        = live_.pads.load(std::memory_order_relaxed);
    m.empty       = live_.empty.load(std::memory_order_relaxed);
    m.failed      = live_.failed.load(std::memory_order_relaxed);
    m.bytes_read  = live_.bytes_read.load(std::memory_order_relaxed);
    m.act_bytes   = live_.act_bytes.load(std::memory_order_relaxed);
    m.busy_ns     = live_.busy_ns.load(std::memory_order_relaxed);
    m.wait_ns     = live_.wait_ns.load(std::memory_order_relaxed);
    return m;
}

/* Single-writer host failure completion: marks meta->ok = 0, latches engine-wide dead state, and
 * releases rank_stream's BARRIER_AND by storing 0ull to sig_word. */
int GpuTail::complete_slot_fail(int slot, uint64_t* sig_word, int32_t layer, bool is_timeout,
                                int rc) {
    __atomic_store_n(&ring_[slot].meta_host->ok, 0u, __ATOMIC_RELEASE);
    latch_dead(layer, is_timeout);
    gt_sfence();
    if (sig_word) __atomic_store_n(sig_word, 0ull, __ATOMIC_RELEASE);
    return rc;
}

int GpuTail::wait_tail_done(int slot, uint64_t* sig_word, int32_t layer) {
    const uint64_t t0 = rad_mono_ns();
    const uint64_t deadline = t0 + (uint64_t)timeout_ms_ * 1000000ull;

    for (int i = 0; i < 4000; ++i) {
        const int q = rad_event_query(tail_done_ev_);
        if (q > 0) {
            tail_inflight_.store(0, std::memory_order_release);
            return RAD_OK;
        }
        if (q < 0) return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
        gt_pause();
    }

    for (;;) {
        const int q = rad_event_query(tail_done_ev_);
        if (q > 0) {
            tail_inflight_.store(0, std::memory_order_release);
            return RAD_OK;
        }
        if (q < 0) return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
        if (rad_mono_ns() >= deadline) {
            RAD_ERR("rank %d: gpu tail on card %d timed out after %lld ms at layer %d; "
                    "unblocked rank stream and halted tail", rank_, tail_dev_,
                    (long long)timeout_ms_, layer);
            return complete_slot_fail(slot, sig_word, layer, true, RAD_E_DEVICE);
        }
        gt_sleep_us(50);
    }
}

int GpuTail::run_pass(int slot, uint32_t seq) {
    RingSlot& rs = ring_[slot];
    const gt::Mailbox& b = *rs.box_host;
    const int32_t layer  = b.layer;
    const int32_t nl     = b.n_jobs;
    const int32_t ng     = b.n_rows;
    const int32_t rows   = b.rows;
    const int32_t n_embd = b.n_embd;
    const int32_t nas    = b.n_as;
    const int32_t top_k  = b.top_k;
    const int32_t gmode  = b.gather_mode;
    uint64_t* const sig_word = (uint64_t*)(uintptr_t)b.sig_word;

    if (is_halted())
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);

    /* Deterministic test stall hook (RADIANCE_GPU_TAIL_TEST_STALL=<layer>). */
    if (stall_layer_ >= 0 && !stalled_once_ && rank_ == 0 && layer == stall_layer_ &&
        live_.passes.load(std::memory_order_relaxed) >= stall_after_) {
        stalled_once_ = true;
        RAD_WARN("rank %d: gpu tail TEST STALL at layer %d (%d ms > %lld ms timeout)", rank_,
                 layer, stall_ms_, (long long)timeout_ms_);
        gt_sleep_us((int64_t)stall_ms_ * 1000LL);
        return complete_slot_fail(slot, sig_word, layer, true, RAD_E_DEVICE);
    }

    if (layer < 0 || (size_t)layer >= layers_.size() || !layers_[(size_t)layer].eligible ||
        nl <= 0 || nl > kGpuTailMaxNe || ng <= 0 || ng > kGpuTailTileSlots ||
        rows <= 0 || rows > kGpuTailTileRows) {
        live_.empty.fetch_add(1, std::memory_order_relaxed);
        __atomic_store_n(&rs.meta_host->ok, 0u, __ATOMIC_RELEASE);
        gt_sfence();
        if (sig_word) __atomic_store_n(sig_word, 0ull, __ATOMIC_RELEASE);
        return RAD_OK;
    }

    const GtLayer& L = layers_[(size_t)layer];
    const GtGeomTable& G = geoms_[(size_t)L.geom_id];

    std::memcpy(jobs_l_.data(), b.jobs, (size_t)nl * sizeof(gt::Job));
    std::memcpy(slot_l_.data(), b.slot, (size_t)ng * sizeof(int32_t));
    if (gmode > 0) std::memcpy(ew_l_.data(), b.ew, (size_t)ng * sizeof(float));

    const bool keep_parity = L.wq0 != L.wq1;
    int64_t nl_slots = nl;
    if (keep_parity) {
        nl_slots = 0;
        for (int64_t k = 0; k < nl; ++k) {
            if ((nl_slots & 1) != jobs_l_[(size_t)k].cls) ++nl_slots;
            ++nl_slots;
        }
    }
    const int64_t ne_needed = std::max<int64_t>(L.min_ne, nl_slots);
    int64_t ne_eff = 0;
    int bi = gt_ne_bucket_idx(ne_needed, L.n_reg, &ne_eff);
    while (bi < kNumNeBuckets && !G.buckets[(size_t)bi].ready) ++bi;
    if (bi >= kNumNeBuckets)
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_UNSUPPORTED);
    const GtBucketKernels& bk = G.buckets[(size_t)bi];
    ne_eff = bk.ne_eff;

    const int64_t ccnt0 = (ne_eff + 1) / 2;
    const int64_t ccnt1 = ne_eff / 2;
    const int64_t T = L.pad_topk ? (((int64_t)ng + top_k - 1) / top_k) * top_k : (int64_t)ng;
    if (T > kGpuTailTileSlots)
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_SHAPE);
    const int64_t nqs = L.wmax / L.q_group;

    uint32_t gen = ++tok_gen_;
    if (gen == 0) {
        std::fill(tok_seen_.begin(), tok_seen_.end(), 0u);
        gen = ++tok_gen_;
    }
    int64_t n_tok_g = 0;
    const bool need_tok_scan = gmode > 0 || (L.gu_token && rows > 16);
    if (need_tok_scan) {
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t t = slot_l_[(size_t)i] / top_k;
            if (t < 0 || t >= rows)
                return complete_slot_fail(slot, sig_word, layer, false, RAD_E_STATE);
            if (tok_seen_[(size_t)t] != gen) {
                tok_seen_[(size_t)t] = gen;
                tok_map_[(size_t)t] = (int32_t)n_tok_g;
                tok_cnt_[(size_t)t] = 1;
                if (gmode > 0) rs.meta_host->tok[n_tok_g] = t;
                ++n_tok_g;
            } else {
                ++tok_cnt_[(size_t)t];
            }
        }
        if (gmode > 0) rs.meta_host->n_tok = (uint32_t)n_tok_g;
    }

    const bool compact_tok = L.gu_token && need_tok_scan && n_tok_g < rows;
    int64_t n_act_rows = L.gu_token ? (compact_tok ? n_tok_g : (int64_t)rows) : T;
    if (L.gu_token && L.pad_topk && n_act_rows < T / top_k) n_act_rows = T / top_k;
    const GtPack pk = gt_pack_layout(n_act_rows, n_embd, nas, ne_eff, T, n_tok_g, ng, gmode > 0);
    if (pk.total > stage_cap_)
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_SHAPE);

    int8_t*  const sq  = (int8_t*)(rs.stage_host + pk.codes);
    float*   const ss  = (float*)(rs.stage_host + pk.scales);
    int32_t* const sof = (int32_t*)(rs.stage_host + pk.offs);
    int32_t* const sst = (int32_t*)(rs.stage_host + pk.sorted);

    void** tp[4];
    for (int p = 0; p < 4; ++p) tp[p] = (void**)(rs.stage_host + pk.tab[p]);
    const int32_t hole_e = jobs_l_[0].expert;
    if (hole_e < 0 || hole_e >= L.n_reg)
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_STATE);
    const auto& hole_p = L.peer_ptrs[(size_t)hole_e];
    int32_t off_acc = 0;
    if (keep_parity) {
        int64_t s = 0;
        for (int64_t k = 0; k < nl; ++k) {
            const gt::Job& jb = jobs_l_[(size_t)k];
            if (jb.expert < 0 || jb.expert >= L.n_reg)
                return complete_slot_fail(slot, sig_word, layer, false, RAD_E_STATE);
            if ((s & 1) != jb.cls) {
                sof[s] = off_acc;
                const int64_t idx = (s & 1) ? (ccnt0 + s / 2) : (s / 2);
                for (int p = 0; p < 4; ++p) tp[p][idx] = hole_p[(size_t)p];
                ++s;
            }
            sof[s] = off_acc;
            off_acc += jb.n;
            const int64_t idx = (s & 1) ? (ccnt0 + s / 2) : (s / 2);
            const auto& jp = L.peer_ptrs[(size_t)jb.expert];
            for (int p = 0; p < 4; ++p) tp[p][idx] = jp[(size_t)p];
            ++s;
        }
        for (; s < ne_eff; ++s) {
            sof[s] = off_acc;
            const int64_t idx = (s & 1) ? (ccnt0 + s / 2) : (s / 2);
            for (int p = 0; p < 4; ++p) tp[p][idx] = hole_p[(size_t)p];
        }
        sof[ne_eff] = off_acc;
    } else {
        for (int64_t k = 0; k < nl; ++k) {
            sof[k] = off_acc;
            off_acc += jobs_l_[(size_t)k].n;
        }
        for (int64_t k = nl; k <= ne_eff; ++k) sof[k] = off_acc;
        for (int64_t k = 0; k < ne_eff; ++k) {
            const int32_t ex = k < nl ? jobs_l_[(size_t)k].expert : hole_e;
            if (ex < 0 || ex >= L.n_reg)
                return complete_slot_fail(slot, sig_word, layer, false, RAD_E_STATE);
            const int64_t idx = (k & 1) ? (ccnt0 + k / 2) : (k / 2);
            const auto& jp = L.peer_ptrs[(size_t)ex];
            for (int p = 0; p < 4; ++p) tp[p][idx] = jp[(size_t)p];
        }
    }

    if (gmode > 0) {
        int32_t*  const toff  = (int32_t*)(rs.stage_host + pk.tok_off);
        uint16_t* const tridx = (uint16_t*)(rs.stage_host + pk.tok_ridx);
        float*    const tw    = (float*)(rs.stage_host + pk.tok_w);
        int32_t acc = 0;
        for (int64_t u = 0; u < n_tok_g; ++u) {
            const int32_t t = rs.meta_host->tok[u];
            toff[u] = acc;
            tok_cur_[(size_t)u] = acc;
            acc += tok_cnt_[(size_t)t];
        }
        toff[n_tok_g] = acc;
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t sl = slot_l_[(size_t)i];
            const int32_t u = tok_map_[(size_t)(sl / top_k)];
            const int32_t pos = tok_cur_[(size_t)u]++;
            tridx[pos] = (uint16_t)i;
            tw[pos] = ew_l_[(size_t)i];
            if (L.gu_token)
                sst[i] = compact_tok ? (u * top_k + (sl % top_k)) : sl;
        }
    }

    if (L.gu_token && !compact_tok) {
        if (gmode == 0) std::memcpy(sst, slot_l_.data(), (size_t)ng * sizeof(int32_t));
        std::memcpy(sq, rs.aq_host, (size_t)rows * (size_t)n_embd);
        std::memcpy(ss, rs.as_host, (size_t)rows * (size_t)nas * sizeof(float));
    } else if (L.gu_token && compact_tok) {
        for (int32_t t = 0; t < rows; ++t) {
            if (tok_seen_[(size_t)t] != gen) continue;
            const int32_t u = tok_map_[(size_t)t];
            std::memcpy(sq + (size_t)u * (size_t)n_embd, rs.aq_host + (size_t)t * (size_t)n_embd,
                        (size_t)n_embd);
            std::memcpy(ss + (size_t)u * (size_t)nas, rs.as_host + (size_t)t * (size_t)nas,
                        (size_t)nas * sizeof(float));
        }
        if (gmode == 0) {
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t sl = slot_l_[(size_t)i];
                sst[i] = tok_map_[(size_t)(sl / top_k)] * top_k + (sl % top_k);
            }
        }
    } else {
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t sl = slot_l_[(size_t)i];
            const int32_t t = sl / top_k;
            if (sl < 0 || t < 0 || t >= rows)
                return complete_slot_fail(slot, sig_word, layer, false, RAD_E_SHAPE);
            std::memcpy(sq + (size_t)i * (size_t)n_embd, rs.aq_host + (size_t)t * (size_t)n_embd,
                        (size_t)n_embd);
            std::memcpy(ss + (size_t)i * (size_t)nas, rs.as_host + (size_t)t * (size_t)nas,
                        (size_t)nas * sizeof(float));
            sst[i] = sl;
        }
    }
    for (int64_t i = ng; i < T; ++i) sst[i] = -1;

    const bool use_direct_dec = rows <= 16 && ne_eff >= 10 && !compact_tok && gmode > 0 &&
                                L.gu_token && !check_;
    const uint64_t dev_base = use_direct_dec ? (uint64_t)(uintptr_t)rs.stage_dev : d_act_;
    tail_ev_recorded_ = false;
    tail_inflight_.store(1, std::memory_order_release);
    if (use_direct_dec) {
        gt_sfence();
        rad_dev_host_wrote();
    } else {
        gt_sfence();
        if (rad_memcpy_async((void*)(uintptr_t)d_act_, rs.stage_host, pk.total, tail_stream_) < 0)
            return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
    }

    const int64_t m_eff = std::max<int64_t>(1, T / top_k);
    const GtKernelInst* gu_k = bk.pick_gu(m_eff);
    const GtKernelInst* dn_k = bk.pick_dn(m_eff);
    if (!gu_k || !dn_k)
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_STATE);

    void* const actq    = (void*)(uintptr_t)(dev_base + (uint64_t)pk.codes);
    void* const acts    = (void*)(uintptr_t)(dev_base + (uint64_t)pk.scales);
    void* const off_dev = (void*)(uintptr_t)(dev_base + (uint64_t)pk.offs);
    void* const st_dev  = (void*)(uintptr_t)(dev_base + (uint64_t)pk.sorted);
    const uint64_t gu_tab  = dev_base + (uint64_t)pk.tab[0];
    const uint64_t gus_tab = dev_base + (uint64_t)pk.tab[1];
    const uint64_t dn_tab  = dev_base + (uint64_t)pk.tab[2];
    const uint64_t dns_tab = dev_base + (uint64_t)pk.tab[3];

    /* 1. Gate-up / w1 projection. */
    {
        const int64_t a_rows = L.gu_token ? n_act_rows : T;
        RadTensor t[10];
        t[0] = gt_t2(actq, L.act_dtype, a_rows, n_embd);
        t[1] = gt_t2(acts, RAD_F32, a_rows, nas);
        t[2] = gt_wtab((void*)(uintptr_t)gu_tab,  L.dt4[0], ccnt0, L.sh4[0][0][0], L.sh4[0][0][1]);
        t[3] = gt_wtab((void*)(uintptr_t)gus_tab, L.dt4[1], ccnt0, L.sh4[0][1][0], L.sh4[0][1][1]);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, ne_eff + 1);
        t[6] = gt_wtab((void*)(uintptr_t)(gu_tab  + (uint64_t)ccnt0 * 8), L.dt4[0], ccnt1,
                       L.sh4[1][0][0], L.sh4[1][0][1]);
        t[7] = gt_wtab((void*)(uintptr_t)(gus_tab + (uint64_t)ccnt0 * 8), L.dt4[1], ccnt1,
                       L.sh4[1][1][0], L.sh4[1][1][1]);
        if (L.gu_gated || L.gu_relu2_fp8) {
            t[8] = gt_t2((void*)(uintptr_t)d_qq_, L.q_dtype, T, L.wmax);
            t[9] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
            if (const int rc = launch_inst(*gu_k, t, 10); rc < 0)
                return complete_slot_fail(slot, sig_word, layer, false, rc);
        } else {
            const int64_t egu_cols = std::max(L.gu_N0, L.gu_N1);
            t[8] = gt_t2((void*)(uintptr_t)d_egu_, RAD_BF16, T, egu_cols);
            if (const int rc = launch_inst(*gu_k, t, 9); rc < 0)
                return complete_slot_fail(slot, sig_word, layer, false, rc);
            const GtKernelInst* qk = G.pick_q(T);
            if (!qk) return complete_slot_fail(slot, sig_word, layer, false, RAD_E_UNSUPPORTED);
            if (L.q_op_name == "relu2_clamped_quant_fp8") {
                RadTensor qt[5];
                qt[0] = gt_t2((void*)(uintptr_t)d_egu_, RAD_BF16, T, L.wmax);
                qt[1] = gt_t2((void*)(uintptr_t)d_qq_, L.q_dtype, T, L.wmax);
                qt[2] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
                qt[3] = RadTensor{};
                qt[4] = RadTensor{};
                if (const int rc = launch_inst(*qk, qt, 5); rc < 0)
                    return complete_slot_fail(slot, sig_word, layer, false, rc);
            } else {
                RadTensor qt[4];
                qt[0] = gt_t2((void*)(uintptr_t)d_egu_, RAD_BF16, T, 2 * L.wmax);
                qt[1] = gt_t2((void*)(uintptr_t)d_qq_, L.q_dtype, T, L.wmax);
                qt[2] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
                qt[3] = RadTensor{};
                if (const int rc = launch_inst(*qk, qt, 4); rc < 0)
                    return complete_slot_fail(slot, sig_word, layer, false, rc);
            }
        }
    }

    /* 2. Down projection into tail VRAM `d_yout_`. */
    {
        RadTensor t[9];
        t[0] = gt_t2((void*)(uintptr_t)d_qq_, L.q_dtype, T, L.wmax);
        t[1] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
        t[2] = gt_wtab((void*)(uintptr_t)dn_tab,  L.dt4[2], ccnt0, L.sh4[0][2][0], L.sh4[0][2][1]);
        t[3] = gt_wtab((void*)(uintptr_t)dns_tab, L.dt4[3], ccnt0, L.sh4[0][3][0], L.sh4[0][3][1]);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, ne_eff + 1);
        t[6] = gt_wtab((void*)(uintptr_t)(dn_tab  + (uint64_t)ccnt0 * 8), L.dt4[2], ccnt1,
                       L.sh4[1][2][0], L.sh4[1][2][1]);
        t[7] = gt_wtab((void*)(uintptr_t)(dns_tab + (uint64_t)ccnt0 * 8), L.dt4[3], ccnt1,
                       L.sh4[1][3][0], L.sh4[1][3][1]);
        t[8] = gt_t2((void*)(uintptr_t)d_yout_, RAD_BF16, T, n_embd);
        if (const int rc = launch_inst(*dn_k, t, 9); rc < 0)
            return complete_slot_fail(slot, sig_word, layer, false, rc);
    }

    /* 3. Write outputs to pinned host plane (plain non-chained tail launch, zero PCIe Atomics). */
    if (gmode > 0) {
        const int32_t*  tok_off_dev  = (const int32_t*)(uintptr_t)(dev_base + (uint64_t)pk.tok_off);
        const uint16_t* tok_ridx_dev = (const uint16_t*)(uintptr_t)(dev_base + (uint64_t)pk.tok_ridx);
        const float*    tok_w_dev    = (const float*)(uintptr_t)(dev_base + (uint64_t)pk.tok_w);
        if (rad_gt_gather_plane(rs.plane_dev, (const uint16_t*)(uintptr_t)d_yout_, tok_off_dev,
                                tok_ridx_dev, tok_w_dev, (int)n_tok_g, n_embd,
                                (void*)tail_stream_) < 0)
            return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
    } else {
        const uint64_t bytes = (uint64_t)ng * (uint64_t)n_embd * 2ull;
        if (rad_gt_copy_plane(rs.plane_dev, (const void*)(uintptr_t)d_yout_, bytes,
                              (void*)tail_stream_) < 0)
            return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
    }

    /* Non-local system-scope event: ensures plane writes are globally visible before host signals
     * rank_stream's BARRIER_AND. Bounded watchdog guarantees tail hangs never wedge rank_stream. */
    if (rad_event_record(tail_done_ev_, tail_stream_) < 0)
        return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
    tail_ev_recorded_ = true;
    RAD_TRY(wait_tail_done(slot, sig_word, layer));

    /* Optional self-check (RADIANCE_GPU_TAIL_CHECK=1): verify finite outputs and compare on-tail
     * gather against host fp32 reference before releasing sig_word. */
    if (check_) {
        const int64_t out_rows = gmode > 0 ? n_tok_g : ng;
        bool bad = false;
        for (int64_t i = 0; i < out_rows * n_embd; ++i) {
            const float v = gt_bf16_to_f32(rs.plane_host[i]);
            if (!std::isfinite(v)) { bad = true; break; }
        }
        if (gmode > 0 && !bad) {
            std::vector<uint16_t> y_h((size_t)ng * (size_t)n_embd);
            if (rad_memcpy_async(y_h.data(), (const void*)(uintptr_t)d_yout_,
                                 (int64_t)(y_h.size() * 2), tail_stream_) < 0 ||
                rad_stream_sync(tail_stream_) < 0) {
                return complete_slot_fail(slot, sig_word, layer, false, RAD_E_DEVICE);
            }
            const int32_t*  toff  = (const int32_t*)(rs.stage_host + pk.tok_off);
            const uint16_t* tridx = (const uint16_t*)(rs.stage_host + pk.tok_ridx);
            const float*    tw    = (const float*)(rs.stage_host + pk.tok_w);
            double mx = 0.0;
            for (int64_t u = 0; u < n_tok_g; ++u) {
                for (int64_t c = 0; c < n_embd; ++c) {
                    float acc = 0.0f;
                    for (int32_t p = toff[u]; p < toff[u + 1]; ++p)
                        acc += tw[p] * gt_bf16_to_f32(y_h[(size_t)tridx[p] * (size_t)n_embd + (size_t)c]);
                    const float ref = gt_bf16_to_f32(gt_f32_to_bf16(acc));
                    const float got = gt_bf16_to_f32(rs.plane_host[(size_t)u * (size_t)n_embd + (size_t)c]);
                    mx = std::max(mx, (double)std::fabs(got - ref));
                }
            }
            check_max_abs_ = std::max(check_max_abs_, mx);
        }
        ++check_passes_;
        if (bad)
            RAD_WARN("rank %d: gpu tail CHECK: non-finite value at layer %d (pass %llu)", rank_,
                     layer, (unsigned long long)check_passes_);
    }

    /* Sole writer of sig_word for non-empty passes: publish meta->ok = 1, fence, release signal. */
    __atomic_store_n(&rs.meta_host->ok, 1u, __ATOMIC_RELEASE);
    gt_sfence();
    if (sig_word) __atomic_store_n(sig_word, 0ull, __ATOMIC_RELEASE);

    (void)seq;
    const uint64_t out_bytes = (uint64_t)(gmode > 0 ? n_tok_g : ng) * (uint64_t)n_embd * 2ull;
    const uint64_t in_bytes  = (uint64_t)n_act_rows * ((uint64_t)n_embd + (uint64_t)nas * 4ull);
    live_.passes.fetch_add(1, std::memory_order_relaxed);
    live_.expert_runs.fetch_add((uint64_t)nl, std::memory_order_relaxed);
    live_.rows.fetch_add((uint64_t)ng, std::memory_order_relaxed);
    if (T > ng) live_.pads.fetch_add((uint64_t)(T - ng), std::memory_order_relaxed);
    live_.bytes_read.fetch_add((uint64_t)nl * (uint64_t)L.bytes_per_expert,
                               std::memory_order_relaxed);
    live_.act_bytes.fetch_add(in_bytes + out_bytes, std::memory_order_relaxed);
    return RAD_OK;
}

void GpuTail::worker_loop() {
    EngineScope es(cfg_.owner, cfg_.model_name.c_str());
    (void)rad_dev_set(tail_dev_);
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-gt%d", rank_);
    pthread_setname_np(pthread_self(), nm);

    uint32_t expected_seq = 1u;
    uint64_t done_ns = 0;
    uint64_t spin_start_ns = 0;
    constexpr uint64_t kIdleSleepNs = 2000000ull; /* 2 ms idle -> futex sleep */
    constexpr uint64_t kActiveNapNs = 1000000ull; /* 1 ms active wait -> 50 us backoff */

    while (!stop_.load(std::memory_order_acquire)) {
        const int slot = (int)(expected_seq & (gt::kRingSlots - 1u));
        volatile uint32_t* const seq_ptr = &ring_[slot].box_host->seq;
        if (__atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) != expected_seq) {
            for (int i = 0; i < 2000; ++i) {
                if (__atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) == expected_seq) break;
                gt_pause();
            }
            if (__atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) != expected_seq) {
                const uint64_t now = rad_mono_ns();
                if (spin_start_ns == 0) spin_start_ns = now;
                if (eng_idle_.load(std::memory_order_acquire)) {
                    const uint64_t since = idle_since_ns_.load(std::memory_order_acquire);
                    if (now >= since && now - since >= kIdleSleepNs) {
                        done_ns = 0;
                        spin_start_ns = 0;
                        sleeping_.store(1, std::memory_order_release);
                        const uint32_t k = kick_.load(std::memory_order_acquire);
                        if (eng_idle_.load(std::memory_order_acquire) &&
                            __atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) != expected_seq &&
                            !stop_.load(std::memory_order_acquire))
                            gt_futex_wait(&kick_, k, 200);
                        sleeping_.store(0, std::memory_order_release);
                        continue;
                    }
                }
                if (now >= spin_start_ns && now - spin_start_ns >= kActiveNapNs) {
                    gt_sleep_us(50);
                } else {
#if defined(__x86_64__)
                    if (gt_have_mwaitx()) gt_mwaitx_nap(seq_ptr, expected_seq);
                    else if (gt_have_waitpkg()) gt_umwait_nap(seq_ptr, expected_seq);
                    else gt_pause();
#else
                    gt_pause();
#endif
                }
                continue;
            }
        }

        spin_start_ns = 0;
        const uint32_t seq = expected_seq;
        expected_seq = gt::next_seq(expected_seq);

        const uint64_t t0 = rad_mono_ns();
        if (done_ns && t0 > done_ns && (t0 - done_ns) < 100000000ull)
            live_.wait_ns.fetch_add(t0 - done_ns, std::memory_order_relaxed);
        done_ns = 0;

        {
            std::lock_guard<std::mutex> lk(quiesce_mu_);
            const int rc = run_pass(slot, seq);
            if (rc < 0 && !is_halted()) {
                RAD_ERR("rank %d: gpu tail pass failed at layer %d: %s", rank_,
                        ring_[slot].box_host->layer, rad_strerror(rc));
            }
        }
        const uint64_t t1 = rad_mono_ns();
        if (t1 > t0) live_.busy_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
        done_ns = t1;
    }
}

void GpuTail::close() {
    if (closed_ && !worker_.joinable() && !tail_stream_ && !ctl_ && !hst_host_) return;
    const bool halted = is_halted();
    closed_ = true;
    stop_.store(1, std::memory_order_release);
    kick_.fetch_add(1, std::memory_order_release);
    gt_futex_wake(&kick_);
    if (worker_.joinable()) worker_.join();

    if (check_ && check_passes_ > 0)
        RAD_INFO("rank %d: gpu tail CHECK summary: %llu passes, max_abs %.3e", rank_,
                 (unsigned long long)check_passes_, check_max_abs_);

    const int saved_dev = dev_current();
    bool tail_wedged = false;
    if (tail_dev_ >= 0 && rad_dev_set(tail_dev_) >= 0) {
        if (halted && tail_stream_ && tail_inflight_.load(std::memory_order_acquire) != 0) {
            if (tail_done_ev_) {
                if (!tail_ev_recorded_) (void)rad_event_record(tail_done_ev_, tail_stream_);
                const uint64_t grace_end = rad_mono_ns() + 250ull * 1000000ull;
                while (rad_event_query(tail_done_ev_) == 0 && rad_mono_ns() < grace_end)
                    gt_sleep_us(200);
                if (rad_event_query(tail_done_ev_) <= 0) tail_wedged = true;
            } else {
                tail_wedged = true;
            }
        }
        if (tail_wedged) {
            wedged_.store(1, std::memory_order_release);
            RAD_WARN("rank %d: gpu tail on card %d did not drain after halt; leaving tail stream "
                     "and peer buffers intact to avoid teardown hang or GPU UAF",
                     rank_, tail_dev_);
            /* Intentionally leave tail_stream_, tail_done_ev_, tail_reg_, and device scratch
             * alive (matching aql.cpp's undrained-queue leak policy). */
            tail_stream_ = nullptr;
            tail_done_ev_ = nullptr;
            geoms_.clear();
            tail_reg_.release();
            d_act_ = d_egu_ = d_qq_ = d_qs_ = d_yout_ = d_scratch_ = 0;
            d_scratch_cap_ = 0;
        } else {
            if (tail_stream_) {
                (void)rad_stream_sync(tail_stream_);
                (void)rad_stream_destroy(tail_stream_);
                tail_stream_ = nullptr;
            }
            if (tail_done_ev_) {
                rad_event_destroy(tail_done_ev_);
                tail_done_ev_ = nullptr;
            }
            geoms_.clear();
            if (tail_reg_) { tail_reg_->close(); tail_reg_.reset(); }
            auto free_dev = [](uint64_t& p) {
                if (p) { rad_dev_free((void*)(uintptr_t)p, RAD_MEM_DEVICE); p = 0; }
            };
            free_dev(d_act_);
            free_dev(d_egu_);
            free_dev(d_qq_);
            free_dev(d_qs_);
            free_dev(d_yout_);
            free_dev(d_scratch_);
            d_scratch_cap_ = 0;
        }
    }
    if (rank_dev_ >= 0 && rad_dev_set(rank_dev_) >= 0) {
        if (rank_ev_) { rad_event_destroy(rank_ev_); rank_ev_ = nullptr; }
        if (ctl_) { rad_dev_free(ctl_, RAD_MEM_DEVICE); ctl_ = nullptr; }
    }
    auto free_mapped = [](auto*& p) {
        if (p) { rad_dev_free((void*)p, RAD_MEM_HOST_MAPPED); p = nullptr; }
    };
    free_mapped(hst_host_); hst_dev_ = nullptr;
    for (int s = 0; s < gt::kRingSlots; ++s) {
        free_mapped(ring_[s].box_host);   ring_[s].box_dev = nullptr;
        free_mapped(ring_[s].aq_host);
        free_mapped(ring_[s].as_host);
        free_mapped(ring_[s].meta_host);  ring_[s].meta_dev = nullptr;
        if (!tail_wedged) {
            free_mapped(ring_[s].plane_host); ring_[s].plane_dev = nullptr;
            free_mapped(ring_[s].stage_host); ring_[s].stage_dev = nullptr;
        } else {
            ring_[s].plane_host = nullptr; ring_[s].plane_dev = nullptr;
            ring_[s].stage_host = nullptr; ring_[s].stage_dev = nullptr;
        }
    }

    if (saved_dev >= 0) (void)rad_dev_set(saved_dev);
}

}  /* namespace */

std::unique_ptr<ExpertTail> make_gpu_tail(const GpuTailConfig& cfg) {
    auto t = std::make_unique<GpuTail>(cfg);
    if (!t->open()) return nullptr;
    return t;
}

}  /* namespace rad */
