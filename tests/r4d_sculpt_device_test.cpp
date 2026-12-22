/* r4d_sculpt_device_test.cpp -- the Sculpt-E HIP rows (sculpt_select and
 * sculpt_attn_sel, libr4d/r4d_sculpt.hip) against libref's split oracles
 * (libref/ref_sculpt_split.cpp) on the card, at the production geometry
 * head_dim 128 / gqa 16 / block 16, bf16 and i8 KV caches.
 *
 * Selection tables must match exactly (they are int32 indices); the
 * attention output is compared at bf16 rounding tolerance. Both a
 * sparse case (ctx 20000 > dense_kv_threshold 16384, so hot keys and
 * expansion pages are exercised) and a dense case (ctx 4096) are run.
 * Build with hipcc, pass libr4d.so and libref.so; exits 77 when no
 * card is visible. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using rad_devtest::hipcheck;
using rad_devtest::open_r4d_and_ref;
using rad_devtest::pint;
using rad_devtest::pf64;
using rad_devtest::require_hip_device;
using rad_devtest::tens;
using Device = rad_devtest::Device<uint8_t>;

constexpr int64_t kHd = 128, kGqa = 16, kKvHeads = 2, kQHeads = kGqa * kKvHeads;
constexpr int64_t kBs = 16, kPage = 128, kSegPages = 32, kHotPages = 1, kLocal = 8;
constexpr int64_t kN = kPage * kSegPages;  /* 4096 */

std::vector<uint16_t> bf16_of(std::mt19937& g, size_t n, float sd = 1.0f) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = rad_f32_to_bf16(d(g));
    return v;
}

std::vector<uint8_t> bytes_of(const void* p, size_t n) {
    return std::vector<uint8_t>((const uint8_t*)p, (const uint8_t*)p + n);
}

template <class T>
void* mp(const std::vector<T>& v) {
    return const_cast<void*>(reinterpret_cast<const void*>(v.data()));
}

template <class T>
std::vector<T> as_vec(const std::vector<uint8_t>& b) {
    std::vector<T> v(b.size() / sizeof(T));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
    return v;
}

struct Case {
    int64_t ctx, qlen;
    bool i8;
};

int run_select(const RadKernelInfo* k, const Case& c, const std::vector<uint8_t>& q,
               const std::vector<uint8_t>& kv, const std::vector<int32_t>& bt,
               const std::vector<int32_t>& su, const std::vector<int32_t>& cu,
               const std::vector<float>* kdes, void* hot, void* sp, void* sc,
               RadStream s, int64_t seed = 2, int64_t max_seg_override = -1,
               int64_t max_page_override = -1, int64_t x_permille = 60) {
    const int64_t n_blocks = (c.ctx + kBs - 1) / kBs;
    const int64_t max_seg = max_seg_override >= 0 ? max_seg_override
                                                  : std::max<int64_t>(c.ctx / kN, 1);
    const int64_t max_page = max_page_override >= 0 ? max_page_override
                                                    : (c.ctx - 1) / kPage + 1;
    std::vector<RadTensor> ts = {
        tens(mp(q), RAD_BF16, { c.qlen, kQHeads, kHd }),
        tens(mp(kv), c.i8 ? RAD_I8 : RAD_BF16, { n_blocks, kKvHeads, kBs, c.i8 ? 2 * kHd + 4 : 2 * kHd }),
        tens(mp(bt), RAD_I32, { 1, n_blocks }),
        tens(mp(su), RAD_I32, { 1 }),
        kdes ? tens(mp(*kdes), RAD_F32, { 1, kKvHeads }) : RadTensor{},
        tens(mp(cu), RAD_I32, { 2 }),
        tens(const_cast<void*>(hot), RAD_I32, { 1, kKvHeads, max_seg, kPage * kHotPages }),
        tens(const_cast<void*>(sp), RAD_I32, { 1, kKvHeads, max_page, 256 }),
        tens(const_cast<void*>(sc), RAD_I32, { 1, kKvHeads, max_page }),
    };
    if (!kdes) std::memset(&ts[4], 0, sizeof(RadTensor));
    std::vector<RadParam> ps = {
        pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
        pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
        pint("local_pages", kLocal), pint("x_permille", x_permille), pint("f_per1024", 512),
        pint("seed", seed), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
    };
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    return k->launch(&a, s);
}

/* Phase C cached sculpt_select launch (14 operands): per-layer cache
 * buffers sized to the serve-shaped transient tables (max_seg 64,
 * max_page 2048), shared transient hot/sp/sc. */
int run_select_cached(const RadKernelInfo* k, int64_t ctx, int64_t qlen, int64_t q_start,
                      void* dq, void* dkv, void* dbt, void* dsu, void* dcu,
                      void* hot, void* sp, void* sc,
                      void* hc, void* hd, void* rc, void* rd, void* pc,
                      int64_t seed, RadStream s) {
    const int64_t n_blocks = (ctx + kBs - 1) / kBs;
    std::vector<RadTensor> ts = {
        tens(dq, RAD_BF16, { qlen, kQHeads, kHd }),
        tens(dkv, RAD_I8, { n_blocks, kKvHeads, kBs, 2 * kHd + 4 }),
        tens(dbt, RAD_I32, { 1, n_blocks }),
        tens(dsu, RAD_I32, { 1 }),
        RadTensor{},
        tens(dcu, RAD_I32, { 2 }),
        tens(hot, RAD_I32, { 1, kKvHeads, 64, kPage * kHotPages }),
        tens(sp, RAD_I32, { 1, kKvHeads, 2048, 256 }),
        tens(sc, RAD_I32, { 1, kKvHeads, 2048 }),
        tens(hc, RAD_I32, { 1, kKvHeads, 64, kPage * kHotPages }),
        tens(hd, RAD_I32, { 1, kKvHeads, 64 }),
        tens(rc, RAD_F32, { 1, kKvHeads, 2048, 3 * kHd }),
        tens(rd, RAD_I32, { 1, kKvHeads, 2048 }),
        tens(pc, RAD_I32, { 1 }),
    };
    std::vector<RadParam> ps = {
        pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
        pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
        pint("local_pages", kLocal), pint("x_permille", 60), pint("f_per1024", 512),
        pint("seed", seed), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
    };
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    return k->launch(&a, s);
}

int run_attn_sel(const RadKernelInfo* k, const Case& c, const std::vector<uint8_t>& q,
                 const std::vector<uint8_t>& kv, const std::vector<int32_t>& bt,
                 const std::vector<int32_t>& su, const std::vector<int32_t>& cu,
                 const std::vector<float>* kdes, const std::vector<float>* vdes,
                 const void* hot, const void* sp, const void* sc, void* out, RadStream s) {
    const int64_t n_blocks = (c.ctx + kBs - 1) / kBs;
    const int64_t max_seg = std::max<int64_t>(c.ctx / kN, 1);
    const int64_t max_page = (c.ctx - 1) / kPage + 1;
    std::vector<RadTensor> ts = {
        tens(mp(q), RAD_BF16, { c.qlen, kQHeads, kHd }),
        tens(mp(kv), c.i8 ? RAD_I8 : RAD_BF16, { n_blocks, kKvHeads, kBs, c.i8 ? 2 * kHd + 4 : 2 * kHd }),
        tens(mp(bt), RAD_I32, { 1, n_blocks }),
        tens(mp(su), RAD_I32, { 1 }),
        kdes ? tens(mp(*kdes), RAD_F32, { 1, kKvHeads }) : RadTensor{},
        vdes ? tens(mp(*vdes), RAD_F32, { 1, kKvHeads }) : RadTensor{},
        tens(mp(cu), RAD_I32, { 2 }),
        tens((void*)hot, RAD_I32, { 1, kKvHeads, max_seg, kPage * kHotPages }),
        tens((void*)sp, RAD_I32, { 1, kKvHeads, max_page, 256 }),
        tens((void*)sc, RAD_I32, { 1, kKvHeads, max_page }),
        tens(out, RAD_BF16, { c.qlen, kQHeads, kHd }),
    };
    if (!kdes) std::memset(&ts[4], 0, sizeof(RadTensor));
    if (!vdes) std::memset(&ts[5], 0, sizeof(RadTensor));
    std::vector<RadParam> ps = {
        pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
        pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
        pint("local_pages", kLocal), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
        pf64("scale", 1.0 / std::sqrt((double)kHd)),
    };
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    return k->launch(&a, s);
}

void check_case(KernelPlugin& r4d, KernelPlugin& ref, const Case& c, int64_t x_permille = 60) {
    const int64_t n_blocks = (c.ctx + kBs - 1) / kBs;
    const int64_t max_seg = std::max<int64_t>(c.ctx / kN, 1);
    const int64_t max_page = (c.ctx - 1) / kPage + 1;
    std::mt19937 g(7);
    const std::vector<uint16_t> qh = bf16_of(g, (size_t)(c.qlen * kQHeads * kHd), 0.5f);
    std::vector<uint8_t> q = bytes_of(qh.data(), qh.size() * 2);
    std::vector<uint8_t> kv;
    if (c.i8) {
        kv.assign((size_t)(n_blocks * kKvHeads * kBs * (2 * kHd + 4)), 0);
        std::uniform_int_distribution<int> code(-8, 8);
        for (int64_t i = 0; i < n_blocks * kKvHeads * kBs; ++i) {
            for (int64_t d = 0; d < 2 * kHd; ++d) kv[(size_t)(i * (2 * kHd + 4) + d)] = (uint8_t)(int8_t)code(g);
            const uint16_t ks = rad_f32_to_f16(0.05f), vs = rad_f32_to_f16(0.04f);
            std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd)], &ks, 2);
            std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd + 2)], &vs, 2);
        }
    } else {
        const std::vector<uint16_t> kh = bf16_of(g, (size_t)(n_blocks * kKvHeads * kBs * 2 * kHd), 0.5f);
        kv = bytes_of(kh.data(), kh.size() * 2);
    }
    std::vector<int32_t> bt((size_t)n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) bt[(size_t)b] = (int32_t)((b * 5 + 3) % n_blocks);
    const std::vector<int32_t> su = { (int32_t)c.ctx };
    const std::vector<int32_t> cu = { 0, (int32_t)c.qlen };
    const std::vector<float> des = { 1.0f, 1.0f };
    const std::vector<float>* kdes = c.i8 ? nullptr : &des;
    const std::vector<float>* vdes = c.i8 ? nullptr : &des;

    const char* sel_row = c.i8 ? "sculpt_select_h128_gqa16_i8" : "sculpt_select_h128_gqa16_bf16kv";
    const char* attn_row = c.i8 ? "sculpt_attn_sel_h128_gqa16_i8" : "sculpt_attn_sel_h128_gqa16_bf16kv";
    const RadKernelInfo* hip_sel = r4d.row_or_throw(sel_row, "sculpt_select");
    const RadKernelInfo* hip_attn = r4d.row_or_throw(attn_row, "sculpt_attn_sel");
    const RadKernelInfo* ref_sel = ref.row_or_throw("ref_sculpt_select", "sculpt_select");
    const RadKernelInfo* ref_attn = ref.row_or_throw("ref_sculpt_attn_sel", "sculpt_attn_sel");

    const size_t hot_n = (size_t)(kKvHeads * max_seg * kPage * kHotPages);
    const size_t sp_n = (size_t)(kKvHeads * max_page * 256);
    const size_t sc_n = (size_t)(kKvHeads * max_page);
    /* Host (libref) selection. */
    std::vector<int32_t> h_hot(hot_n, -1), h_sp(sp_n, -1), h_sc(sc_n, 0);
    if (int rc = run_select(ref_sel, c, q, kv, bt, su, cu, kdes, h_hot.data(), h_sp.data(),
                            h_sc.data(), nullptr, 2, -1, -1, x_permille); rc != RAD_OK) {
        std::fprintf(stderr, "libref sculpt_select rc=%d\n", rc);
        std::exit(1);
    }
    /* Device (HIP) selection. */
    Device dq(q), dkv(kv);
    Device dbt(bytes_of(bt.data(), bt.size() * 4)), dsu(bytes_of(su.data(), su.size() * 4)),
           dcu(bytes_of(cu.data(), cu.size() * 4));
    Device dhot(std::vector<uint8_t>(hot_n * 4, 0)), dsp(std::vector<uint8_t>(sp_n * 4, 0)),
           dsc(std::vector<uint8_t>(sc_n * 4, 0));
    Device dkdes(kdes ? bytes_of(kdes->data(), kdes->size() * 4) : std::vector<uint8_t>{});
    /* Launch the HIP row directly with device pointers. */
    {
        std::vector<RadTensor> ts = {
            tens(dq.p, RAD_BF16, { c.qlen, kQHeads, kHd }),
            tens(dkv.p, c.i8 ? RAD_I8 : RAD_BF16, { n_blocks, kKvHeads, kBs, c.i8 ? 2 * kHd + 4 : 2 * kHd }),
            tens(dbt.p, RAD_I32, { 1, n_blocks }),
            tens(dsu.p, RAD_I32, { 1 }),
            kdes ? tens(dkdes.p, RAD_F32, { 1, kKvHeads }) : RadTensor{},
            tens(dcu.p, RAD_I32, { 2 }),
            tens(dhot.p, RAD_I32, { 1, kKvHeads, max_seg, kPage * kHotPages }),
            tens(dsp.p, RAD_I32, { 1, kKvHeads, max_page, 256 }),
            tens(dsc.p, RAD_I32, { 1, kKvHeads, max_page }),
        };
        if (!kdes) std::memset(&ts[4], 0, sizeof(RadTensor));
        std::vector<RadParam> ps = {
            pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
            pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
            pint("local_pages", kLocal), pint("x_permille", x_permille), pint("f_per1024", 512),
            pint("seed", 2), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ps.data(); a.n_p = (int)ps.size();
        if (int rc = hip_sel->launch(&a, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "HIP sculpt_select rc=%d\n", rc);
            std::exit(1);
        }
        hipcheck(hipDeviceSynchronize(), "sync after sculpt_select");
    }
    const std::vector<int32_t> g_hot = as_vec<int32_t>(dhot.get());
    const std::vector<int32_t> g_sp = as_vec<int32_t>(dsp.get());
    const std::vector<int32_t> g_sc = as_vec<int32_t>(dsc.get());
    if (g_hot != h_hot || g_sp != h_sp || g_sc != h_sc) {
        size_t bad = 0, shown = 0;
        for (size_t i = 0; i < hot_n; ++i)
            if (g_hot[i] != h_hot[i]) {
                ++bad;
                if (shown < 10)
                    std::fprintf(stderr, "  hot[%zu] (kh=%zu seg=%zu slot=%zu): hip=%d ref=%d\n", i,
                                 i / (max_seg * kPage * kHotPages),
                                 (i / (kPage * kHotPages)) % max_seg, i % (kPage * kHotPages),
                                 g_hot[i], h_hot[i]);
                ++shown;
            }
        for (size_t i = 0; i < sp_n; ++i)
            if (g_sp[i] != h_sp[i]) {
                ++bad;
                if (shown < 20)
                    std::fprintf(stderr, "  sel_pages[%zu] (kh=%zu page=%zu slot=%zu): hip=%d ref=%d\n",
                                 i, i / (max_page * 256), (i / 256) % max_page, i % 256,
                                 g_sp[i], h_sp[i]);
                ++shown;
            }
        for (size_t i = 0; i < sc_n; ++i)
            if (g_sc[i] != h_sc[i]) {
                ++bad;
                if (shown < 20)
                    std::fprintf(stderr, "  sel_count[%zu] (kh=%zu page=%zu): hip=%d ref=%d\n",
                                 i, i / max_page, i % max_page, g_sc[i], h_sc[i]);
                ++shown;
            }
        std::fprintf(stderr, "sculpt_select mismatch ctx=%lld i8=%d: %zu differing entries\n",
                     (long long)c.ctx, (int)c.i8, bad);
        std::exit(1);
    }
    std::printf("sculpt_select ctx=%lld i8=%d: tables identical (%zu hot, %zu pages)\n",
                (long long)c.ctx, (int)c.i8, hot_n, sp_n);

    /* Attention: both from the libref tables (isolates the kernel). */
    std::vector<uint16_t> h_out((size_t)(c.qlen * kQHeads * kHd), 0);
    if (int rc = run_attn_sel(ref_attn, c, q, kv, bt, su, cu, kdes, vdes, h_hot.data(), h_sp.data(),
                              h_sc.data(), h_out.data(), nullptr); rc != RAD_OK) {
        std::fprintf(stderr, "libref sculpt_attn_sel rc=%d\n", rc);
        std::exit(1);
    }
    Device dout(std::vector<uint8_t>((size_t)(c.qlen * kQHeads * kHd) * 2, 0));
    {
        std::vector<RadTensor> ts = {
            tens(dq.p, RAD_BF16, { c.qlen, kQHeads, kHd }),
            tens(dkv.p, c.i8 ? RAD_I8 : RAD_BF16, { n_blocks, kKvHeads, kBs, c.i8 ? 2 * kHd + 4 : 2 * kHd }),
            tens(dbt.p, RAD_I32, { 1, n_blocks }),
            tens(dsu.p, RAD_I32, { 1 }),
            kdes ? tens(dkdes.p, RAD_F32, { 1, kKvHeads }) : RadTensor{},
            kdes ? tens(dkdes.p, RAD_F32, { 1, kKvHeads }) : RadTensor{},
            tens(dcu.p, RAD_I32, { 2 }),
            tens(dhot.p, RAD_I32, { 1, kKvHeads, max_seg, kPage * kHotPages }),
            tens(dsp.p, RAD_I32, { 1, kKvHeads, max_page, 256 }),
            tens(dsc.p, RAD_I32, { 1, kKvHeads, max_page }),
            tens(dout.p, RAD_BF16, { c.qlen, kQHeads, kHd }),
        };
        if (!kdes) { std::memset(&ts[4], 0, sizeof(RadTensor)); std::memset(&ts[5], 0, sizeof(RadTensor)); }
        std::vector<RadParam> ps = {
            pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
            pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
            pint("local_pages", kLocal), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
            pf64("scale", 1.0 / std::sqrt((double)kHd)),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ps.data(); a.n_p = (int)ps.size();
        if (int rc = hip_attn->launch(&a, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "HIP sculpt_attn_sel rc=%d\n", rc);
            std::exit(1);
        }
        hipcheck(hipDeviceSynchronize(), "sync after sculpt_attn_sel");
        if (std::getenv("R4D_ATTN_TIMING")) {
            std::vector<float> times;
            for (int rep = 0; rep < 5; ++rep) {
                hipEvent_t e0, e1;
                hipcheck(hipEventCreate(&e0), "event create");
                hipcheck(hipEventCreate(&e1), "event create");
                hipcheck(hipEventRecord(e0, 0), "event record");
                if (int rc = hip_attn->launch(&a, nullptr); rc != RAD_OK) {
                    std::fprintf(stderr, "timing sculpt_attn_sel rc=%d\n", rc);
                    std::exit(1);
                }
                hipcheck(hipEventRecord(e1, 0), "event record");
                hipcheck(hipEventSynchronize(e1), "event sync");
                float ms = 0.0f;
                hipcheck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
                times.push_back(ms);
                hipEventDestroy(e0); hipEventDestroy(e1);
            }
            std::sort(times.begin(), times.end());
            std::printf("attn_timing ctx=%lld qlen=%lld i8=%d: median %.3f ms/call\n",
                        (long long)c.ctx, (long long)c.qlen, (int)c.i8, times[times.size() / 2]);
        }
    }
    if (std::getenv("R4D_SKIP_CHECK")) return;  /* diag stubs: timing only */
    const std::vector<uint16_t> g_out = as_vec<uint16_t>(dout.get());
    double worst = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        const double want = rad_bf16_to_f32(h_out[i]), got = rad_bf16_to_f32(g_out[i]);
        const double err = std::fabs(got - want) / (std::fabs(want) + 1e-3);
        worst = std::max(worst, err);
        if (!(err <= 0.01)) ++bad;
    }
    if (bad) {
        std::fprintf(stderr, "sculpt_attn_sel mismatch ctx=%lld i8=%d: %zu bad, worst rel %.3g\n",
                     (long long)c.ctx, (int)c.i8, bad, worst);
        size_t shown = 0;
        for (size_t i = 0; i < h_out.size() && shown < 20; ++i) {
            const double want = rad_bf16_to_f32(h_out[i]), got = rad_bf16_to_f32(g_out[i]);
            if (std::fabs(got - want) / (std::fabs(want) + 1e-3) > 0.01) {
                std::fprintf(stderr, "  bad[%zu] row=%zu head=%zu dim=%zu want=%.4g got=%.4g\n", i,
                             i / ((size_t)kQHeads * kHd), (i / kHd) % kQHeads, i % kHd, want, got);
                ++shown;
            }
        }
        {
            std::vector<size_t> per_row(c.qlen, 0), per_head(kQHeads, 0);
            for (size_t i = 0; i < h_out.size(); ++i) {
                const double want = rad_bf16_to_f32(h_out[i]), got = rad_bf16_to_f32(g_out[i]);
                if (std::fabs(got - want) / (std::fabs(want) + 1e-3) > 0.01) {
                    ++per_row[i / ((size_t)kQHeads * kHd)];
                    ++per_head[(i / kHd) % kQHeads];
                }
            }
            std::fprintf(stderr, "  rows with 0 bad:");
            for (size_t r = 0; r < per_row.size(); ++r) if (per_row[r] == 0) std::fprintf(stderr, " %zu", r);
            std::fprintf(stderr, "\n  bad per row (first 32):");
            for (int r = 0; r < 32 && r < (int)per_row.size(); ++r) std::fprintf(stderr, " %zu", per_row[r]);
            std::fprintf(stderr, "\n  bad per head (first 16):");
            for (int hh = 0; hh < 16 && hh < (int)per_head.size(); ++hh) std::fprintf(stderr, " %zu", per_head[hh]);
            std::fprintf(stderr, "\n  bad per head (rest):");
            for (int hh = 16; hh < (int)per_head.size(); ++hh) std::fprintf(stderr, " %zu", per_head[hh]);
            std::fprintf(stderr, "\n");
        }
        std::exit(1);
    }
    std::printf("sculpt_attn_sel ctx=%lld i8=%d: worst rel %.3g over %zu outputs\n",
                (long long)c.ctx, (int)c.i8, worst, h_out.size());

    /* Rank-2 q/out (the shape the arch issues: [rows, heads*dim]).
     * Same tables, fresh output buffer; must match the rank-3 result. */
    {
        Device dout2(std::vector<uint8_t>((size_t)(c.qlen * kQHeads * kHd) * 2, 0));
        std::vector<RadTensor> ts = {
            tens(dq.p, RAD_BF16, { c.qlen, kQHeads * kHd }),
            tens(dkv.p, c.i8 ? RAD_I8 : RAD_BF16, { n_blocks, kKvHeads, kBs, c.i8 ? 2 * kHd + 4 : 2 * kHd }),
            tens(dbt.p, RAD_I32, { 1, n_blocks }),
            tens(dsu.p, RAD_I32, { 1 }),
            kdes ? tens(dkdes.p, RAD_F32, { 1, kKvHeads }) : RadTensor{},
            kdes ? tens(dkdes.p, RAD_F32, { 1, kKvHeads }) : RadTensor{},
            tens(dcu.p, RAD_I32, { 2 }),
            tens(dhot.p, RAD_I32, { 1, kKvHeads, max_seg, kPage * kHotPages }),
            tens(dsp.p, RAD_I32, { 1, kKvHeads, max_page, 256 }),
            tens(dsc.p, RAD_I32, { 1, kKvHeads, max_page }),
            tens(dout2.p, RAD_BF16, { c.qlen, kQHeads * kHd }),
        };
        if (!kdes) { std::memset(&ts[4], 0, sizeof(RadTensor)); std::memset(&ts[5], 0, sizeof(RadTensor)); }
        std::vector<RadParam> ps = {
            pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
            pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
            pint("local_pages", kLocal), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
            pf64("scale", 1.0 / std::sqrt((double)kHd)),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ps.data(); a.n_p = (int)ps.size();
        if (int rc = hip_attn->launch(&a, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "HIP sculpt_attn_sel rank-2 rc=%d\n", rc);
            std::exit(1);
        }
        hipcheck(hipDeviceSynchronize(), "sync after rank-2 sculpt_attn_sel");
        const std::vector<uint16_t> g2 = as_vec<uint16_t>(dout2.get());
        double worst2 = 0.0;
        size_t bad2 = 0;
        for (size_t i = 0; i < h_out.size(); ++i) {
            const double want = rad_bf16_to_f32(h_out[i]), got = rad_bf16_to_f32(g2[i]);
            const double err = std::fabs(got - want) / (std::fabs(want) + 1e-3);
            worst2 = std::max(worst2, err);
            if (!(err <= 0.01)) ++bad2;
        }
        if (bad2) {
            std::fprintf(stderr, "sculpt_attn_sel rank-2 mismatch ctx=%lld i8=%d: %zu bad, worst rel %.3g\n",
                         (long long)c.ctx, (int)c.i8, bad2, worst2);
            std::exit(1);
        }
        std::printf("sculpt_attn_sel rank-2 ctx=%lld i8=%d: worst rel %.3g over %zu outputs\n",
                    (long long)c.ctx, (int)c.i8, worst2, h_out.size());
    }
}

/* Phase C: two distinct layers (separate cache sets, distinct seeds)
 * sharing one transient hot/sp/sc scratch, interleaved over a
 * multi-chunk sequence. Each chunk's HIP tables must match libref
 * index-for-index, so cross-layer overwrite and stale-cache bugs
 * cannot slip past single-layer tests. Then two reset cases on layer
 * A: ctx shrink (q_start != 0) and a new request at chunk 0. */
void check_cached_interleaved(KernelPlugin& r4d, KernelPlugin& ref) {
    const RadKernelInfo* hip_sel = r4d.row_or_throw("sculpt_select_h128_gqa16_i8", "sculpt_select");
    const RadKernelInfo* ref_sel = ref.row_or_throw("ref_sculpt_select", "sculpt_select");
    const int64_t ctx_max = 65016, qlen = 2048;
    const int64_t n_blocks = (ctx_max + kBs - 1) / kBs;
    std::mt19937 g(7);
    const std::vector<uint16_t> qh = bf16_of(g, (size_t)(qlen * kQHeads * kHd), 0.5f);
    const std::vector<uint8_t> q = bytes_of(qh.data(), qh.size() * 2);
    std::vector<uint8_t> kv((size_t)(n_blocks * kKvHeads * kBs * (2 * kHd + 4)), 0);
    std::uniform_int_distribution<int> code(-8, 8);
    for (int64_t i = 0; i < n_blocks * kKvHeads * kBs; ++i) {
        for (int64_t d = 0; d < 2 * kHd; ++d) kv[(size_t)(i * (2 * kHd + 4) + d)] = (uint8_t)(int8_t)code(g);
        const uint16_t ks = rad_f32_to_f16(0.05f), vs = rad_f32_to_f16(0.04f);
        std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd)], &ks, 2);
        std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd + 2)], &vs, 2);
    }
    std::vector<int32_t> bt((size_t)n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) bt[(size_t)b] = (int32_t)((b * 5 + 3) % n_blocks);

    Device dq(q), dkv(kv), dbt(bytes_of(bt.data(), bt.size() * 4));
    /* Shared transient tables (serve-shaped, as split_timing). */
    Device dhot(std::vector<uint8_t>((size_t)(kKvHeads * 64 * kPage * kHotPages) * 4, 0)),
           dsp(std::vector<uint8_t>((size_t)(kKvHeads * 2048 * 256) * 4, 0)),
           dsc(std::vector<uint8_t>((size_t)(kKvHeads * 2048) * 4, 0));
    struct CacheSet {
        Device hc, hd, rc, rd, pc;
        CacheSet() : hc(std::vector<uint8_t>((size_t)(kKvHeads * 64 * kPage * kHotPages) * 4, 0)),
                     hd(std::vector<uint8_t>((size_t)(kKvHeads * 64) * 4, 0)),
                     rc(std::vector<uint8_t>((size_t)(kKvHeads * 2048 * 3 * kHd) * 4, 0)),
                     rd(std::vector<uint8_t>((size_t)(kKvHeads * 2048) * 4, 0)),
                     pc(std::vector<uint8_t>(4, 0)) {}
    };
    CacheSet A, B;

    auto one_chunk = [&](CacheSet& cs, int64_t seed, int64_t ctx, int64_t q_start, const char* tag) {
        std::fprintf(stderr, "[cached] launching %s ctx=%lld q_start=%lld seed=%lld\n",
                     tag, (long long)ctx, (long long)q_start, (long long)seed);
        const std::vector<int32_t> su = { (int32_t)ctx };
        /* cu_seqlens holds row offsets into the q buffer, not token
         * positions: this chunk's rows start at row 0. */
        const std::vector<int32_t> cu = { 0, (int32_t)qlen };
        Device dsu(bytes_of(su.data(), su.size() * 4)), dcu(bytes_of(cu.data(), cu.size() * 4));
        if (int rc = run_select_cached(hip_sel, ctx, qlen, q_start, dq.p, dkv.p, dbt.p,
                                       dsu.p, dcu.p, dhot.p, dsp.p, dsc.p,
                                       cs.hc.p, cs.hd.p, cs.rc.p, cs.rd.p, cs.pc.p,
                                       seed, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "cached sculpt_select rc=%d (%s ctx=%lld)\n", rc, tag, (long long)ctx);
            std::exit(1);
        }
        hipcheck(hipDeviceSynchronize(), "sync after cached sculpt_select");
        const std::vector<int32_t> g_hot = as_vec<int32_t>(dhot.get());
        const std::vector<int32_t> g_sp = as_vec<int32_t>(dsp.get());
        const std::vector<int32_t> g_sc = as_vec<int32_t>(dsc.get());
        /* libref oracle on the same chunk (uncached, same seed). */
        const Case c{ ctx, qlen, true };
        std::vector<int32_t> h_hot(g_hot.size(), -1), h_sp(g_sp.size(), -1), h_sc(g_sc.size(), 0);
        if (int rc = run_select(ref_sel, c, q, kv, bt, su, cu, nullptr,
                                h_hot.data(), h_sp.data(), h_sc.data(), nullptr, seed, 64, 2048);
            rc != RAD_OK) {
            std::fprintf(stderr, "libref sculpt_select rc=%d (%s ctx=%lld)\n", rc, tag, (long long)ctx);
            std::exit(1);
        }
        if (g_hot != h_hot || g_sp != h_sp || g_sc != h_sc) {
            size_t bad = 0;
            for (size_t i = 0; i < g_hot.size(); ++i) if (g_hot[i] != h_hot[i]) ++bad;
            for (size_t i = 0; i < g_sp.size(); ++i) if (g_sp[i] != h_sp[i]) ++bad;
            for (size_t i = 0; i < g_sc.size(); ++i) if (g_sc[i] != h_sc[i]) ++bad;
            std::fprintf(stderr, "cached sculpt_select mismatch (%s ctx=%lld seed=%lld): %zu differing entries\n",
                         tag, (long long)ctx, (long long)seed, bad);
            std::exit(1);
        }
        std::printf("cached sculpt_select %s ctx=%lld seed=%lld: tables identical\n",
                    tag, (long long)ctx, (long long)seed);
    };

    /* Probe: reset+hot only, then expand only, on layer A chunk 1, to
     * isolate a fault between the two kernels before the full runs. */
    {
        const std::vector<int32_t> su = { 20000 };
        const std::vector<int32_t> cu = { 0, (int32_t)qlen };  /* row offsets, not token positions */
        Device dsu(bytes_of(su.data(), su.size() * 4)), dcu(bytes_of(cu.data(), cu.size() * 4));
        setenv("R4D_SKIP_EXPAND", "1", 1);
        if (int rc = run_select_cached(hip_sel, 20000, qlen, 17952, dq.p, dkv.p, dbt.p,
                                       dsu.p, dcu.p, dhot.p, dsp.p, dsc.p,
                                       A.hc.p, A.hd.p, A.rc.p, A.rd.p, A.pc.p, 2, nullptr);
            rc != RAD_OK) { std::fprintf(stderr, "probe hot-only rc=%d\n", rc); std::exit(1); }
        hipcheck(hipDeviceSynchronize(), "sync after probe hot-only");
        std::fprintf(stderr, "[cached] probe hot-only OK\n");
        unsetenv("R4D_SKIP_EXPAND");
        setenv("R4D_SKIP_HOT", "1", 1);
        if (int rc = run_select_cached(hip_sel, 20000, qlen, 17952, dq.p, dkv.p, dbt.p,
                                       dsu.p, dcu.p, dhot.p, dsp.p, dsc.p,
                                       A.hc.p, A.hd.p, A.rc.p, A.rd.p, A.pc.p, 2, nullptr);
            rc != RAD_OK) { std::fprintf(stderr, "probe expand-only rc=%d\n", rc); std::exit(1); }
        hipcheck(hipDeviceSynchronize(), "sync after probe expand-only");
        std::fprintf(stderr, "[cached] probe expand-only OK\n");
        unsetenv("R4D_SKIP_HOT");
    }

    /* Interleaved multi-chunk sequence: A and B alternate, sharing the
     * transient tables but never the caches. */
    for (const auto& chunk : { std::pair<int64_t, int64_t>{ 20000, 17952 },
                               std::pair<int64_t, int64_t>{ 32516, 30468 },
                               std::pair<int64_t, int64_t>{ 65016, 62968 } }) {
        one_chunk(A, 2, chunk.first, chunk.second, "layerA");
        one_chunk(B, 3, chunk.first, chunk.second, "layerB");
    }
    /* Reset via ctx shrink (q_start != 0) on layer A. */
    one_chunk(A, 2, 32516, 30468, "layerA-reset-shrink");
    /* Reset via new request at chunk 0 on layer A. */
    one_chunk(A, 2, 20000, 0, "layerA-reset-chunk0");
}

/* Step 1 dense->sparse transition parity (T1): the host gate now
 * keeps chunks with post-step ctx <= 32768 on dense attention, so
 * sculpt_select's first call for a long prompt arrives at
 * ctx = 34,816 / q_start = 32,768 with prev_ctx untouched. And a
 * short 33,000-token request leaves prev_ctx = 33,000, so the next
 * request's first sparse chunk (ctx = 34,816 > prev, q_start != 0)
 * must still reset stale done flags. Both must match the uncached
 * libref oracle index-for-index. */
void check_cached_transition(KernelPlugin& r4d, KernelPlugin& ref) {
    const RadKernelInfo* hip_sel = r4d.row_or_throw("sculpt_select_h128_gqa16_i8", "sculpt_select");
    const RadKernelInfo* ref_sel = ref.row_or_throw("ref_sculpt_select", "sculpt_select");
    const int64_t ctx_max = 40000, qlen = 2048;
    const int64_t n_blocks = (ctx_max + kBs - 1) / kBs;
    std::mt19937 g(11);
    const std::vector<uint16_t> qh = bf16_of(g, (size_t)(qlen * kQHeads * kHd), 0.5f);
    const std::vector<uint8_t> q = bytes_of(qh.data(), qh.size() * 2);
    std::vector<uint8_t> kv((size_t)(n_blocks * kKvHeads * kBs * (2 * kHd + 4)), 0);
    std::uniform_int_distribution<int> code(-8, 8);
    for (int64_t i = 0; i < n_blocks * kKvHeads * kBs; ++i) {
        for (int64_t d = 0; d < 2 * kHd; ++d) kv[(size_t)(i * (2 * kHd + 4) + d)] = (uint8_t)(int8_t)code(g);
        const uint16_t ks = rad_f32_to_f16(0.05f), vs = rad_f32_to_f16(0.04f);
        std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd)], &ks, 2);
        std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd + 2)], &vs, 2);
    }
    std::vector<int32_t> bt((size_t)n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) bt[(size_t)b] = (int32_t)((b * 5 + 3) % n_blocks);

    Device dq(q), dkv(kv), dbt(bytes_of(bt.data(), bt.size() * 4));
    Device dhot(std::vector<uint8_t>((size_t)(kKvHeads * 64 * kPage * kHotPages) * 4, 0)),
           dsp(std::vector<uint8_t>((size_t)(kKvHeads * 2048 * 256) * 4, 0)),
           dsc(std::vector<uint8_t>((size_t)(kKvHeads * 2048) * 4, 0));
    struct CacheSet {
        Device hc, hd, rc, rd, pc;
        CacheSet() : hc(std::vector<uint8_t>((size_t)(kKvHeads * 64 * kPage * kHotPages) * 4, 0)),
                     hd(std::vector<uint8_t>((size_t)(kKvHeads * 64) * 4, 0)),
                     rc(std::vector<uint8_t>((size_t)(kKvHeads * 2048 * 3 * kHd) * 4, 0)),
                     rd(std::vector<uint8_t>((size_t)(kKvHeads * 2048) * 4, 0)),
                     pc(std::vector<uint8_t>(4, 0)) {}
    };

    auto one_chunk = [&](CacheSet& cs, int64_t ctx, int64_t q_start, const char* tag) {
        const std::vector<int32_t> su = { (int32_t)ctx };
        const std::vector<int32_t> cu = { 0, (int32_t)qlen };
        Device dsu(bytes_of(su.data(), su.size() * 4)), dcu(bytes_of(cu.data(), cu.size() * 4));
        if (int rc = run_select_cached(hip_sel, ctx, qlen, q_start, dq.p, dkv.p, dbt.p,
                                       dsu.p, dcu.p, dhot.p, dsp.p, dsc.p,
                                       cs.hc.p, cs.hd.p, cs.rc.p, cs.rd.p, cs.pc.p,
                                       2, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "transition sculpt_select rc=%d (%s ctx=%lld)\n", rc, tag, (long long)ctx);
            std::exit(1);
        }
        hipcheck(hipDeviceSynchronize(), "sync after transition sculpt_select");
        const std::vector<int32_t> g_hot = as_vec<int32_t>(dhot.get());
        const std::vector<int32_t> g_sp = as_vec<int32_t>(dsp.get());
        const std::vector<int32_t> g_sc = as_vec<int32_t>(dsc.get());
        const Case c{ ctx, qlen, true };
        std::vector<int32_t> h_hot(g_hot.size(), -1), h_sp(g_sp.size(), -1), h_sc(g_sc.size(), 0);
        if (int rc = run_select(ref_sel, c, q, kv, bt, su, cu, nullptr,
                                h_hot.data(), h_sp.data(), h_sc.data(), nullptr, 2, 64, 2048);
            rc != RAD_OK) {
            std::fprintf(stderr, "libref sculpt_select rc=%d (%s ctx=%lld)\n", rc, tag, (long long)ctx);
            std::exit(1);
        }
        if (g_hot != h_hot || g_sp != h_sp || g_sc != h_sc) {
            size_t bad = 0;
            for (size_t i = 0; i < g_hot.size(); ++i) if (g_hot[i] != h_hot[i]) ++bad;
            for (size_t i = 0; i < g_sp.size(); ++i) if (g_sp[i] != h_sp[i]) ++bad;
            for (size_t i = 0; i < g_sc.size(); ++i) if (g_sc[i] != h_sc[i]) ++bad;
            std::fprintf(stderr, "transition sculpt_select mismatch (%s ctx=%lld): %zu differing entries\n",
                         tag, (long long)ctx, bad);
            std::exit(1);
        }
        std::printf("transition sculpt_select %s ctx=%lld: tables identical\n", tag, (long long)ctx);
    };

    /* (1) Fresh cache, first sparse chunk at ctx = 34,816: chunks
     * 0..15 ran dense and never touched prev_ctx / done flags. */
    {
        CacheSet fresh;
        one_chunk(fresh, 34816, 32768, "dense-to-sparse");
    }
    /* (2) Cross-request stale prev: request A ends at ctx = 33,000
     * (prev_ctx = 33,000); request B's first sparse chunk at
     * ctx = 34,816 > prev with q_start = 32,768 != 0 must reset. */
    {
        CacheSet shared;
        one_chunk(shared, 33000, 30952, "reqA-last");
        one_chunk(shared, 34816, 32768, "reqB-first-sparse");
    }
}

/* Phase A split timing (R4D_SPLIT_TIMING=1): hot vs. expand cost at
 * serve grid sizes (max_seg=64, max_page=2048, qlen=2048, i8), timed
 * with plain hipEvents on the default stream -- no engine events, no
 * tape capture. R4D_SKIP_HOT / R4D_SKIP_EXPAND in the entry launch
 * only one kernel; medians over 5 reps. */
double time_select(const RadKernelInfo* k, const Case& c, void* dq, void* dkv, void* dbt,
                   void* dsu, void* dcu, void* hot, void* sp, void* sc, int reps) {
    const int64_t n_blocks = (c.ctx + kBs - 1) / kBs;
    std::vector<RadTensor> ts = {
        tens(dq, RAD_BF16, { c.qlen, kQHeads, kHd }),
        tens(dkv, RAD_I8, { n_blocks, kKvHeads, kBs, 2 * kHd + 4 }),
        tens(dbt, RAD_I32, { 1, n_blocks }),
        tens(dsu, RAD_I32, { 1 }),
        RadTensor{},
        tens(dcu, RAD_I32, { 2 }),
        tens(const_cast<void*>(hot), RAD_I32, { 1, kKvHeads, 64, kPage * kHotPages }),
        tens(const_cast<void*>(sp), RAD_I32, { 1, kKvHeads, 2048, 256 }),
        tens(const_cast<void*>(sc), RAD_I32, { 1, kKvHeads, 2048 }),
    };
    std::vector<RadParam> ps = {
        pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
        pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
        pint("local_pages", kLocal), pint("x_permille", 60), pint("f_per1024", 512),
        pint("seed", 2), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
    };
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    std::vector<float> times;
    for (int r = 0; r < reps; ++r) {
        hipEvent_t e0, e1;
        hipcheck(hipEventCreate(&e0), "event create");
        hipcheck(hipEventCreate(&e1), "event create");
        hipcheck(hipEventRecord(e0, 0), "event record");
        if (int rc = k->launch(&a, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "timing sculpt_select rc=%d\n", rc);
            std::exit(1);
        }
        hipcheck(hipEventRecord(e1, 0), "event record");
        hipcheck(hipEventSynchronize(e1), "event sync");
        float ms = 0.0f;
        hipcheck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        times.push_back(ms);
        hipEventDestroy(e0); hipEventDestroy(e1);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

/* Phase C cached split timing: same as time_select but with the
 * 14-operand cache form. Warm calls hit hot_done/rep_done. */
double time_select_cached(const RadKernelInfo* k, int64_t ctx, int64_t qlen,
                          void* dq, void* dkv, void* dbt, void* dsu, void* dcu,
                          void* hot, void* sp, void* sc,
                          void* hc, void* hd, void* rc, void* rd, void* pc, int reps) {
    const int64_t n_blocks = (ctx + kBs - 1) / kBs;
    std::vector<RadTensor> ts = {
        tens(dq, RAD_BF16, { qlen, kQHeads, kHd }),
        tens(dkv, RAD_I8, { n_blocks, kKvHeads, kBs, 2 * kHd + 4 }),
        tens(dbt, RAD_I32, { 1, n_blocks }),
        tens(dsu, RAD_I32, { 1 }),
        RadTensor{},
        tens(dcu, RAD_I32, { 2 }),
        tens(hot, RAD_I32, { 1, kKvHeads, 64, kPage * kHotPages }),
        tens(sp, RAD_I32, { 1, kKvHeads, 2048, 256 }),
        tens(sc, RAD_I32, { 1, kKvHeads, 2048 }),
        tens(hc, RAD_I32, { 1, kKvHeads, 64, kPage * kHotPages }),
        tens(hd, RAD_I32, { 1, kKvHeads, 64 }),
        tens(rc, RAD_F32, { 1, kKvHeads, 2048, 3 * kHd }),
        tens(rd, RAD_I32, { 1, kKvHeads, 2048 }),
        tens(pc, RAD_I32, { 1 }),
    };
    std::vector<RadParam> ps = {
        pint("head_dim", kHd), pint("gqa", kGqa), pint("block_size", kBs),
        pint("page_size", kPage), pint("seg_pages", kSegPages), pint("hot_pages", kHotPages),
        pint("local_pages", kLocal), pint("x_permille", 60), pint("f_per1024", 512),
        pint("seed", 2), pint("dense_kv_threshold", 16384), pint("dense_from", -1),
    };
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    std::vector<float> times;
    for (int r = 0; r < reps; ++r) {
        hipEvent_t e0, e1;
        hipcheck(hipEventCreate(&e0), "event create");
        hipcheck(hipEventCreate(&e1), "event create");
        hipcheck(hipEventRecord(e0, 0), "event record");
        if (int rc = k->launch(&a, nullptr); rc != RAD_OK) {
            std::fprintf(stderr, "timing cached sculpt_select rc=%d\n", rc);
            std::exit(1);
        }
        hipcheck(hipEventRecord(e1, 0), "event record");
        hipcheck(hipEventSynchronize(e1), "event sync");
        float ms = 0.0f;
        hipcheck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        times.push_back(ms);
        hipEventDestroy(e0); hipEventDestroy(e1);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void split_timing(KernelPlugin& r4d) {
    const RadKernelInfo* k = r4d.row_or_throw("sculpt_select_h128_gqa16_i8", "sculpt_select");
    for (const Case c : { Case{32516, 2048, true}, Case{65016, 2048, true},
                          Case{260000, 2048, true} }) {
        const int64_t n_blocks = (c.ctx + kBs - 1) / kBs;
        std::mt19937 g(7);
        const std::vector<uint16_t> qh = bf16_of(g, (size_t)(c.qlen * kQHeads * kHd), 0.5f);
        std::vector<uint8_t> q = bytes_of(qh.data(), qh.size() * 2);
        std::vector<uint8_t> kv((size_t)(n_blocks * kKvHeads * kBs * (2 * kHd + 4)), 0);
        std::uniform_int_distribution<int> code(-8, 8);
        for (int64_t i = 0; i < n_blocks * kKvHeads * kBs; ++i) {
            for (int64_t d = 0; d < 2 * kHd; ++d) kv[(size_t)(i * (2 * kHd + 4) + d)] = (uint8_t)(int8_t)code(g);
            const uint16_t ks = rad_f32_to_f16(0.05f), vs = rad_f32_to_f16(0.04f);
            std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd)], &ks, 2);
            std::memcpy(&kv[(size_t)(i * (2 * kHd + 4) + 2 * kHd + 2)], &vs, 2);
        }
        std::vector<int32_t> bt((size_t)n_blocks);
        for (int64_t b = 0; b < n_blocks; ++b) bt[(size_t)b] = (int32_t)((b * 5 + 3) % n_blocks);
        const std::vector<int32_t> su = { (int32_t)c.ctx };
        const std::vector<int32_t> cu = { 0, (int32_t)c.qlen };
        Device dq(q), dkv(kv);
        Device dbt(bytes_of(bt.data(), bt.size() * 4)), dsu(bytes_of(su.data(), su.size() * 4)),
               dcu(bytes_of(cu.data(), cu.size() * 4));
        Device dhot(std::vector<uint8_t>((size_t)(kKvHeads * 64 * kPage * kHotPages) * 4, 0)),
               dsp(std::vector<uint8_t>((size_t)(kKvHeads * 2048 * 256) * 4, 0)),
               dsc(std::vector<uint8_t>((size_t)(kKvHeads * 2048) * 4, 0));
        unsetenv("R4D_SKIP_HOT"); unsetenv("R4D_SKIP_EXPAND");
        const double full = time_select(k, c, dq.p, dkv.p, dbt.p, dsu.p, dcu.p, dhot.p, dsp.p, dsc.p, 5);
        setenv("R4D_SKIP_EXPAND", "1", 1);
        const double hot_only = time_select(k, c, dq.p, dkv.p, dbt.p, dsu.p, dcu.p, dhot.p, dsp.p, dsc.p, 5);
        unsetenv("R4D_SKIP_EXPAND"); setenv("R4D_SKIP_HOT", "1", 1);
        const double exp_only = time_select(k, c, dq.p, dkv.p, dbt.p, dsu.p, dcu.p, dhot.p, dsp.p, dsc.p, 5);
        unsetenv("R4D_SKIP_HOT");
        std::printf("split_timing ctx=%lld qlen=%lld i8: full=%.3f ms  hot_only=%.3f ms  "
                    "expand_only=%.3f ms  (hot+expand=%.3f)\n",
                    (long long)c.ctx, (long long)c.qlen, full, hot_only, exp_only, hot_only + exp_only);
        /* Phase C cached variant: chunk at q_start = ctx - qlen (not 0),
         * so the first call populates the caches and later reps hit. */
        const std::vector<int32_t> su2 = { (int32_t)c.ctx };
        const std::vector<int32_t> cu2 = { 0, (int32_t)c.qlen };  /* row offsets, not token positions */
        Device dsu2(bytes_of(su2.data(), su2.size() * 4)), dcu2(bytes_of(cu2.data(), cu2.size() * 4));
        Device dhc(std::vector<uint8_t>((size_t)(kKvHeads * 64 * kPage * kHotPages) * 4, 0)),
               dhd(std::vector<uint8_t>((size_t)(kKvHeads * 64) * 4, 0)),
               drc(std::vector<uint8_t>((size_t)(kKvHeads * 2048 * 3 * kHd) * 4, 0)),
               drd(std::vector<uint8_t>((size_t)(kKvHeads * 2048) * 4, 0)),
               dpc(std::vector<uint8_t>(4, 0));
        unsetenv("R4D_SKIP_HOT"); unsetenv("R4D_SKIP_EXPAND");
        (void)time_select_cached(k, c.ctx, c.qlen, dq.p, dkv.p, dbt.p, dsu2.p, dcu2.p,
                                 dhot.p, dsp.p, dsc.p, dhc.p, dhd.p, drc.p, drd.p, dpc.p, 1);
        const double cfull = time_select_cached(k, c.ctx, c.qlen, dq.p, dkv.p, dbt.p, dsu2.p, dcu2.p,
                                                dhot.p, dsp.p, dsc.p, dhc.p, dhd.p, drc.p, drd.p, dpc.p, 5);
        setenv("R4D_SKIP_EXPAND", "1", 1);
        const double chot = time_select_cached(k, c.ctx, c.qlen, dq.p, dkv.p, dbt.p, dsu2.p, dcu2.p,
                                               dhot.p, dsp.p, dsc.p, dhc.p, dhd.p, drc.p, drd.p, dpc.p, 5);
        unsetenv("R4D_SKIP_EXPAND"); setenv("R4D_SKIP_HOT", "1", 1);
        const double cexp = time_select_cached(k, c.ctx, c.qlen, dq.p, dkv.p, dbt.p, dsu2.p, dcu2.p,
                                               dhot.p, dsp.p, dsc.p, dhc.p, dhd.p, drc.p, drd.p, dpc.p, 5);
        unsetenv("R4D_SKIP_HOT");
        std::printf("split_timing_cached ctx=%lld qlen=%lld i8 (warm): full=%.3f ms  "
                    "hot_only=%.3f ms  expand_only=%.3f ms  (hot+expand=%.3f)\n",
                    (long long)c.ctx, (long long)c.qlen, cfull, chot, cexp, chot + cexp);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libr4d.so libref.so\n", argv[0]);
        return 2;
    }
    if (require_hip_device(argv[1]) != 0) return 77;
    KernelPlugin r4d, ref;
    if (!open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;
    /* SC-023 banding: every Sculpt row must require q_len >= 9, so the
     * decode band (q_len <= 8, incl. DFlash verify) never resolves to
     * a Sculpt row and stays on dense kernels. */
    for (const char* name : { "sculpt_select_h128_gqa16_i8", "sculpt_select_h128_gqa16_bf16kv",
                              "sculpt_attn_sel_h128_gqa16_i8", "sculpt_attn_sel_h128_gqa16_bf16kv" }) {
        const RadKernelInfo* k = r4d.row_or_throw(name);
        bool banded = false;
        for (int i = 0; i < k->n_constraints; ++i) {
            const RadConstraint& c = k->constraints[i];
            if (c.key && std::strcmp(c.key, "q_len") == 0 && c.op == RAD_C_GE && c.ival == 9)
                banded = true;
        }
        if (!banded) {
            std::fprintf(stderr, "row %s lacks C_GE(q_len, 9) banding\n", name);
            return 1;
        }
        std::printf("row %s: q_len >= 9 banding present (decode band excluded)\n", name);
    }
    if (std::getenv("R4D_ONLY_DENSE")) {
        check_case(r4d, ref, { 4096, 256, false });
        check_case(r4d, ref, { 4096, 256, true });
        std::printf("r4d_sculpt_device_test: PASS (dense only)\n");
        return 0;
    }
    check_case(r4d, ref, { 20000, 256, false });
    check_case(r4d, ref, { 20000, 256, true });
    check_case(r4d, ref, { 4096, 256, false });
    check_case(r4d, ref, { 4096, 256, true });
    /* Rows straddle pos=16384, where `used` flips 2 -> 3 (ctx >
     * dense_thr, so sparse): exercises per-warp dense/sparse mixing
     * inside one 4-row tile. */
    check_case(r4d, ref, { 16512, 256, false });
    check_case(r4d, ref, { 16512, 256, true });
    /* Intermediate large-ctx stepping stone (ncand 320, xt 23 at x=60):
     * validates the enlarged shared-memory budget launches and matches
     * libref well below the old 2048 candidate guard. */
    check_case(r4d, ref, { 50000, 256, true });
    /* Guard-crossing case: qlen 256 -> query pages t=2123-2124, with
     * ncand = 2080 > the old 2048 shared-memory guard and
     * xt_raw = 425 > max_sel 256 (exercises the new xt cap). i8 only:
     * guard/cap are dtype-independent. (ctx 270000 would give
     * ncand = 2048 exactly, so the old `> 2048` guard would not trip.) */
    check_case(r4d, ref, { 272000, 256, true }, 200);
    if (std::getenv("R4D_ATTN_TIMING")) {
        /* Serve-shaped timing cases (qlen 2048): dense and sparse. */
        check_case(r4d, ref, { 4096, 2048, true });
        check_case(r4d, ref, { 20000, 2048, true });
        check_case(r4d, ref, { 65016, 2048, true });
        check_case(r4d, ref, { 260000, 2048, true });
    }
    check_cached_interleaved(r4d, ref);
    check_cached_transition(r4d, ref);
    if (std::getenv("R4D_SPLIT_TIMING")) split_timing(r4d);
    std::printf("r4d_sculpt_device_test: PASS\n");
    return 0;
}