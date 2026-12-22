/* solospec_device_test.cpp -- Live GPU parity & OOB-guard test for all 13 SoloSpec/attention
 * device rows in libgeneric.so against libref.so (wave32 gfx1201 + wave64 gfx906). */
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include "rad_plugin.h"
#include "rad_gdn_anchor.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t kGuard = 64;
constexpr uint8_t kMagic = 0xA5;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545f4914f6cdd1dull; }
    float f(float lo = -1.0f, float hi = 1.0f) { return lo + (hi - lo) * ((next() >> 40) * (1.0f / 16777216.0f)); }
    int32_t i(int32_t lo, int32_t hi) { return lo + (int32_t)(next() % (uint64_t)(hi - lo + 1)); }
};

std::vector<uint8_t> mk_vals(uint32_t dt, size_t n, Rng& r, float lo = -1.0f, float hi = 1.0f) {
    std::vector<uint8_t> out((size_t)rad_dtype_bytes(dt, (int64_t)n));
    for (size_t i = 0; i < n; ++i) rad_store_f32(out.data(), dt, (int64_t)i, r.f(lo, hi));
    return out;
}

struct GuardBuf {
    std::vector<uint8_t> host;
    void* dev_raw = nullptr;
    size_t payload = 0;
    uint32_t dtype;
    std::vector<int64_t> shape;
    bool uninit = false;

    GuardBuf(uint32_t dt, std::initializer_list<int64_t> sh, RadStream s, const void* init = nullptr)
        : dtype(dt), shape(sh), uninit(init == nullptr) {
        int64_t n = 1; for (int64_t d : sh) n *= d;
        payload = (size_t)rad_dtype_bytes(dt, n);
        host.assign(payload + 2 * kGuard, kMagic);
        if (payload) {
            if (init) std::memcpy(host.data() + kGuard, init, payload);
            else std::memset(host.data() + kGuard, 0x55, payload);
        }
        if (!(dev_raw = rad_dev_alloc((int64_t)host.size(), RAD_MEM_DEVICE))) throw std::bad_alloc();
        if (rad_memcpy_async(dev_raw, host.data(), (int64_t)host.size(), s) != RAD_OK) throw std::runtime_error("H2D failed");
    }
    static GuardBuf rand(uint32_t dt, std::initializer_list<int64_t> sh, RadStream s, Rng& r, float lo = -1.0f, float hi = 1.0f) {
        size_t n = 1; for (int64_t d : sh) n *= (size_t)d;
        auto v = mk_vals(dt, n, r, lo, hi);
        return GuardBuf(dt, sh, s, v.data());
    }
    ~GuardBuf() { if (dev_raw) rad_dev_free(dev_raw, RAD_MEM_DEVICE); }
    GuardBuf(GuardBuf&& o) noexcept : host(std::move(o.host)), dev_raw(o.dev_raw), payload(o.payload), dtype(o.dtype), shape(std::move(o.shape)), uninit(o.uninit) { o.dev_raw = nullptr; }
    GuardBuf(const GuardBuf&) = delete;

    void* dev() const { return (uint8_t*)dev_raw + kGuard; }
    void* hptr() { return host.data() + kGuard; }
    RadTensor tensor(bool on_dev) {
        RadTensor t{}; t.data = on_dev ? dev() : hptr(); t.dtype = dtype; t.rank = (uint32_t)shape.size();
        int64_t acc = 1; for (int i = (int)t.rank - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = acc; acc *= shape[i]; }
        return t;
    }
    bool dl_check(RadStream s, const char* tag) {
        std::vector<uint8_t> tmp(host.size());
        if (rad_memcpy_async(tmp.data(), dev_raw, (int64_t)tmp.size(), s) != RAD_OK || rad_stream_sync(s) != RAD_OK) {
            std::fprintf(stderr, "FAIL %s: D2H/sync failed\n", tag); return false;
        }
        for (size_t i = 0; i < kGuard; ++i)
            if (tmp[i] != kMagic || tmp[kGuard + payload + i] != kMagic) {
                std::fprintf(stderr, "FAIL %s: OOB guard corrupted at %zu\n", tag, i); return false;
            }
        host.swap(tmp); return true;
    }
};

struct Arg {
    GuardBuf *d = nullptr, *h = nullptr;
    bool check = false;
    Arg() = default;
    Arg(GuardBuf& ro, bool ck = false) : d(&ro), h(&ro), check(ck) {}
    Arg(GuardBuf& dev, GuardBuf& ref)  : d(&dev), h(&ref), check(true) {}
};

int g_fail = 0, g_pass = 0;
void pass(const char* tag, const char* fmt_s, double v) { std::printf("  PASS %-36s (%s=%.3e)\n", tag, fmt_s, v); std::fflush(stdout); ++g_pass; }

void cmp_f(const char* tag, uint32_t dt, const void* a, const void* b, size_t n, float tol) {
    float mx = 0.0f; size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = rad_load_f32(a, dt, (int64_t)i), fb = rad_load_f32(b, dt, (int64_t)i);
        const float d = (std::isinf(fa) && std::isinf(fb) && std::signbit(fa) == std::signbit(fb)) ? 0.0f : std::fabs(fa - fb);
        if (std::isnan(fa) != std::isnan(fb) || !(d <= tol)) {
            if (!bad++) std::fprintf(stderr, "FAIL %s: idx=%zu gpu=%.6g ref=%.6g diff=%.6g (tol=%.6g)\n", tag, i, fa, fb, d, tol);
        }
        if (d > mx) mx = d;
    }
    if (bad) ++g_fail; else pass(tag, "max_err", mx);
}
void cmp_i32(const char* tag, const void* a, const void* b, size_t n) {
    const auto *pa = (const int32_t*)a, *pb = (const int32_t*)b;
    for (size_t i = 0; i < n; ++i)
        if (pa[i] != pb[i]) { std::fprintf(stderr, "FAIL %s: idx=%zu gpu=%d ref=%d\n", tag, i, pa[i], pb[i]); ++g_fail; return; }
    pass(tag, "exact_i32_n", (double)n);
}
void cmp_ro(const char* tag, const void* a, const void* b, size_t n) {
    if (std::memcmp(a, b, n) != 0) { std::fprintf(stderr, "FAIL %s: mutated read-only buffer!\n", tag); ++g_fail; return; }
    pass(tag, "ro_bytes", (double)n);
}

void run_pair(const KernelPlugin& gen, const KernelPlugin& ref, const char* gname, const char* op,
              std::vector<Arg> args, const std::vector<RadParam>& params, RadStream s, const char* tag) {
    const RadKernelInfo* gk = gen.row(gname);
    const RadKernelInfo* rk = ref.find_if([op](const RadKernelInfo* r) { return r->op && !std::strcmp(r->op, op) && r->launch; });
    if (!gk || !gk->launch || !rk) { std::fprintf(stderr, "FAIL %s: missing %s/%s\n", tag, gname, op); ++g_fail; return; }
    std::vector<RadTensor> td, th;
    for (const Arg& a : args) {
        if (a.d && a.h && a.d != a.h && a.h->uninit && a.h->payload)
            std::memset(a.h->hptr(), 0xAA, a.h->payload);
        td.push_back(a.d ? a.d->tensor(true) : RadTensor{});
        th.push_back(a.h ? a.h->tensor(false) : RadTensor{});
    }
    const int rg = rad_launch(gk->launch, td, params, s), rs = rad_stream_sync(s), rr = rad_launch(rk->launch, th, params, nullptr);
    if (rg != RAD_OK || rs != RAD_OK || rr != RAD_OK) { std::fprintf(stderr, "FAIL %s: rc gpu=%d sync=%d ref=%d\n", tag, rg, rs, rr); ++g_fail; return; }
    for (const Arg& a : args) if (a.check && a.d && !a.d->dl_check(s, tag)) { ++g_fail; return; }
}

void test_carry_topk_moe(const KernelPlugin& gen, const KernelPlugin& ref, RadStream s) {
    Rng rng(101);
    for (uint32_t dt : { RAD_BF16, RAD_F32 }) {
        const char* tag = dt == RAD_BF16 ? "carry_reduce_bf16" : "carry_reduce_f32";
        auto emb = GuardBuf::rand(dt, {12, 300}, s, rng), wts = GuardBuf::rand(RAD_F32, {4, 3}, s, rng, 0.0f, 1.0f);
        GuardBuf od(dt, {4, 300}, s), oh(dt, {4, 300}, s);
        run_pair(gen, ref, "solospec_carry_reduce_gen", "solospec_carry_reduce", { emb, wts, {od, oh} },
                 { rad_pint("n_embd", 300), rad_pint("carry_k", 3), rad_pint("M", 4) }, s, tag);
        cmp_f(tag, dt, od.hptr(), oh.hptr(), 1200, dt == RAD_BF16 ? 2e-2f : 1e-5f);
    }
    for (uint32_t dt : { RAD_BF16, RAD_F32 }) {
        const char* tag = dt == RAD_BF16 ? "solospec_topk_bf16" : "solospec_topk_f32";
        auto lv = mk_vals(dt, 5 * 513, rng, -8.0f, 8.0f); rad_store_f32(lv.data(), dt, 5, 99.0f);
        GuardBuf lg(dt, {5, 513}, s, lv.data()), idd(RAD_I32, {5, 16}, s), idh(RAD_I32, {5, 16}, s),
                 vld(RAD_F32, {5, 16}, s), vlh(RAD_F32, {5, 16}, s), lsd(RAD_F32, {5}, s), lsh(RAD_F32, {5}, s);
        run_pair(gen, ref, "solospec_topk_gen", "solospec_topk", { lg, {idd, idh}, {vld, vlh}, {lsd, lsh} },
                 { rad_pint("n_vocab", 513), rad_pint("k", 16), rad_pint("vocab_off", 1000), rad_pint("mask_id", 1005), rad_pint("M", 5) }, s, tag);
        cmp_i32(tag, idd.hptr(), idh.hptr(), 80); cmp_f(tag, RAD_F32, vld.hptr(), vlh.hptr(), 80, 1e-5f); cmp_f(tag, RAD_F32, lsd.hptr(), lsh.hptr(), 5, 1e-4f);
    }
    for (int mode_i = 0; mode_i < 3; ++mode_i) {
        const char* mode_s = mode_i == 0 ? "softmax" : (mode_i == 1 ? "sigmoid" : "sigmoid_logit");
        const char* tag    = mode_i == 0 ? "moe_shared_route_softmax"
                           : (mode_i == 1 ? "moe_shared_route_sigmoid" : "moe_shared_route_sigmoid_logit");
        float rw[6] = {1, 0.8f, 0.6f, 0.4f, 0.2f, 0.1f}; int32_t res[4] = {0, 2, 1, 1};
        auto lg = GuardBuf::rand(RAD_BF16, {10, 64}, s, rng, -3, 3), bi = GuardBuf::rand(RAD_F32, {64}, s, rng, -0.5f, 0.5f);
        GuardBuf rwb(RAD_F32, {6}, s, rw), resb(RAD_I32, {2, 2}, s, res), idd(RAD_I32, {10, 8}, s), idh(RAD_I32, {10, 8}, s),
                 owd(RAD_BF16, {10, 8}, s), owh(RAD_BF16, {10, 8}, s);
        run_pair(gen, ref, "moe_shared_route_gen", "moe_shared_route", { lg, bi, rwb, resb, {idd, idh}, {owd, owh} },
                 { rad_pint("n_expert", 64), rad_pint("top_k", 6), rad_pint("draft_block", 6), rad_pint("renorm", 1),
                   rad_pf64("weight_power", 0.8), rad_pf64("routed_scale", 2.5), rad_pint("n_reserved", 2),
                   rad_pstr("mode", mode_s), rad_pint("M", 10) }, s, tag);
        cmp_i32(tag, idd.hptr(), idh.hptr(), 80); cmp_f(tag, RAD_BF16, owd.hptr(), owh.hptr(), 80, 2e-2f);
    }
    /* Exhausted candidates with -INFINITY + NaN + masked column must pad with -1 (no duplicate IDs). */
    {
        float lv[5] = { 0.0f, 2.0f, 1.0f, -INFINITY, NAN };
        GuardBuf lg(RAD_F32, {1, 5}, s, lv), idd(RAD_I32, {1, 5}, s), idh(RAD_I32, {1, 5}, s),
                 vld(RAD_F32, {1, 5}, s), vlh(RAD_F32, {1, 5}, s), lsd(RAD_F32, {1}, s), lsh(RAD_F32, {1}, s);
        run_pair(gen, ref, "solospec_topk_gen", "solospec_topk", { lg, {idd, idh}, {vld, vlh}, {lsd, lsh} },
                 { rad_pint("n_vocab", 5), rad_pint("k", 5), rad_pint("vocab_off", 0), rad_pint("mask_id", 0), rad_pint("M", 1) },
                 s, "solospec_topk_neg_inf");
        cmp_i32("solospec_topk_neg_inf_ids", idd.hptr(), idh.hptr(), 5);
        cmp_f("solospec_topk_neg_inf_vals", RAD_F32, vld.hptr(), vlh.hptr(), 5, 1e-5f);
    }
    /* Negative bounds rejections: vocab_off overflow & same-numel mismatched ow / oids trailing dims */
    {
        const RadKernelInfo* tk = gen.row("solospec_topk_gen");
        const RadKernelInfo* mk = gen.row("moe_shared_route_gen");
        auto lg = GuardBuf::rand(RAD_BF16, {3, 16}, s, rng);
        GuardBuf ids(RAD_I32, {3, 4}, s), vals(RAD_F32, {3, 4}, s), lse(RAD_F32, {3}, s);
        std::vector<RadTensor> td = { lg.tensor(true), ids.tensor(true), vals.tensor(true), lse.tensor(true) };
        const int rc_tk = rad_launch(tk->launch, td, { rad_pint("n_vocab", 16), rad_pint("k", 4),
                                                       rad_pint("vocab_off", (int64_t)INT32_MAX), rad_pint("M", 3) }, s);
        if (rc_tk == RAD_OK) { std::fprintf(stderr, "FAIL solospec_topk_voff_overflow: expected error\n"); ++g_fail; }
        else pass("solospec_topk_voff_overflow", "rc", (double)rc_tk);

        auto rwb = GuardBuf::rand(RAD_F32, {3}, s, rng, 0.1f, 1.0f);
        GuardBuf mids(RAD_I32, {3, 6}, s), mow_bad(RAD_BF16, {6, 3}, s);
        std::vector<RadTensor> tm = { lg.tensor(true), RadTensor{}, rwb.tensor(true), RadTensor{},
                                      mids.tensor(true), mow_bad.tensor(true) };
        const int rc_moe = rad_launch(mk->launch, tm, { rad_pint("n_expert", 16), rad_pint("top_k", 4),
                                                        rad_pint("draft_block", 3), rad_pstr("mode", "softmax"),
                                                        rad_pint("M", 3) }, s);
        if (rc_moe == RAD_OK) { std::fprintf(stderr, "FAIL moe_shared_route_ow_mismatch: expected error\n"); ++g_fail; }
        else pass("moe_shared_route_ow_mismatch", "rc", (double)rc_moe);

        GuardBuf mids_bad(RAD_I32, {6, 3}, s), mow_ok(RAD_BF16, {3, 6}, s);
        std::vector<RadTensor> tm2 = { lg.tensor(true), RadTensor{}, rwb.tensor(true), RadTensor{},
                                       mids_bad.tensor(true), mow_ok.tensor(true) };
        const int rc_moe2 = rad_launch(mk->launch, tm2, { rad_pint("n_expert", 16), rad_pint("top_k", 6),
                                                          rad_pint("draft_block", 3), rad_pstr("mode", "softmax"),
                                                          rad_pint("M", 3) }, s);
        if (rc_moe2 == RAD_OK) { std::fprintf(stderr, "FAIL moe_shared_route_oids_lt_k: expected error\n"); ++g_fail; }
        else pass("moe_shared_route_oids_lt_k", "rc", (double)rc_moe2);
        /* Omitted mode must default to softmax (matching libref & libavx). */
        GuardBuf mids_ok(RAD_I32, {3, 4}, s), mow_def(RAD_BF16, {3, 4}, s);
        std::vector<RadTensor> tm_def = { lg.tensor(true), RadTensor{}, rwb.tensor(true), RadTensor{},
                                          mids_ok.tensor(true), mow_def.tensor(true) };
        const int rc_def = rad_launch(mk->launch, tm_def, { rad_pint("n_expert", 16), rad_pint("top_k", 4),
                                                            rad_pint("draft_block", 3), rad_pint("M", 3) }, s);
        if (rc_def != RAD_OK) { std::fprintf(stderr, "FAIL moe_shared_route_default_mode: rc=%d\n", rc_def); ++g_fail; }
        else pass("moe_shared_route_default_mode", "rc", 0.0);
    }
}

void test_gdn_and_ssd(const KernelPlugin& gen, const KernelPlugin& ref, RadStream s) {
    Rng rng(303);
    /* gdn_conv_draft */
    {
        const int64_t Hg = 2, H = 4, K = 32, V = 32, cd = 2 * Hg * K + H * V, W = 4, SL = 6, T = 7;
        int32_t cu[3] = {0, 3, 7}, sidx[2] = {1, 0}, nacc[2] = {2, 1};
        auto csv = mk_vals(RAD_BF16, (size_t)(2 * cd * SL), rng);
        auto x = GuardBuf::rand(RAD_BF16, {T, cd}, s, rng), w = GuardBuf::rand(RAD_BF16, {cd, W}, s, rng), b = GuardBuf::rand(RAD_BF16, {cd}, s, rng);
        GuardBuf cs(RAD_BF16, {2, cd, SL}, s, csv.data()), si(RAD_I32, {2}, s, sidx), na(RAD_I32, {2}, s, nacc), cub(RAD_I32, {3}, s, cu),
                 qd(RAD_BF16, {T, Hg, K}, s), qh(RAD_BF16, {T, Hg, K}, s), kd(RAD_BF16, {T, Hg, K}, s), kh(RAD_BF16, {T, Hg, K}, s),
                 vd(RAD_BF16, {T, H, V}, s), vh(RAD_BF16, {T, H, V}, s);
        run_pair(gen, ref, "gdn_conv_draft_gen", "gdn_conv_draft", { x, w, b, {cs, true}, si, na, cub, {qd, qh}, {kd, kh}, {vd, vh} },
                 { rad_pint("head_k", K), rad_pint("head_v", V), rad_pint("conv_width", W) }, s, "gdn_conv_draft");
        cmp_f("gdn_conv_draft_q", RAD_BF16, qd.hptr(), qh.hptr(), (size_t)(T * Hg * K), 2e-2f);
        cmp_f("gdn_conv_draft_k", RAD_BF16, kd.hptr(), kh.hptr(), (size_t)(T * Hg * K), 2e-2f);
        cmp_f("gdn_conv_draft_v", RAD_BF16, vd.hptr(), vh.hptr(), (size_t)(T * H * V), 2e-2f);
        cmp_ro("gdn_conv_draft_cs_ro", cs.hptr(), csv.data(), csv.size());

        /* bf16_pack wide x [T, cd + 2*H] + rank-4 [1, T, H, D] outputs */
        auto xw = GuardBuf::rand(RAD_BF16, {T, cd + 2 * H}, s, rng);
        GuardBuf q4d(RAD_BF16, {1, T, Hg, K}, s), q4h(RAD_BF16, {1, T, Hg, K}, s),
                 k4d(RAD_BF16, {1, T, Hg, K}, s), k4h(RAD_BF16, {1, T, Hg, K}, s),
                 v4d(RAD_BF16, {1, T, H, V}, s),  v4h(RAD_BF16, {1, T, H, V}, s);
        run_pair(gen, ref, "gdn_conv_draft_gen", "gdn_conv_draft",
                 { xw, w, b, {cs, true}, si, na, cub, {q4d, q4h}, {k4d, k4h}, {v4d, v4h} },
                 { rad_pint("head_k", K), rad_pint("head_v", V), rad_pint("conv_width", W) }, s, "gdn_conv_draft_wide_r4");
        cmp_f("gdn_conv_draft_wide_r4_q", RAD_BF16, q4d.hptr(), q4h.hptr(), (size_t)(T * Hg * K), 2e-2f);
        cmp_f("gdn_conv_draft_wide_r4_k", RAD_BF16, k4d.hptr(), k4h.hptr(), (size_t)(T * Hg * K), 2e-2f);
        cmp_f("gdn_conv_draft_wide_r4_v", RAD_BF16, v4d.hptr(), v4h.hptr(), (size_t)(T * H * V), 2e-2f);
    }
    /* gdn_recurrent_draft: non-anchor & anchor */
    for (int anc = 0; anc <= 1; ++anc) {
        const char* tag = anc ? "gdn_rec_draft_anchor" : "gdn_rec_draft_slots";
        const int64_t Hg = 2, Hv = 4, K = 128, V = 128, T = 5, slots = 8;
        int32_t cu[3] = {0, 2, 5}, nacc[2] = {2, 1}, sidx[12] = {0,1,2,3,4,5, 1,2,3,0,6,7};
        std::vector<float> stv((size_t)(slots * Hv * V * K)); for (float& v : stv) v = rng.f(-0.2f, 0.2f);
        if (anc) {
            const int64_t fstr = rad_gdn_anchor_fstr(K, V), mk = rad_gdn_anchor_mark(K, V), gr = rad_gdn_anchor_groups(V), gb = gr * K + V;
            for (int n = 0; n < 2; ++n) for (int64_t h = 0; h < Hv; ++h) {
                float* f0 = stv.data() + (sidx[n * 6 + 4] * Hv + h) * (V * K); f0[mk] = (float)(n + 1);
                for (int t = 0; t < nacc[n]; ++t) for (int64_t g = 0; g < gr; ++g) { f0[t*fstr+gb+2*g] = rng.f(-1,-0.05f); f0[t*fstr+gb+2*g+1] = rng.f(0.1f,0.9f); }
            }
        }
        auto q = GuardBuf::rand(RAD_BF16, {T,Hg,K}, s, rng), k = GuardBuf::rand(RAD_BF16, {T,Hg,K}, s, rng), v = GuardBuf::rand(RAD_BF16, {T,Hv,V}, s, rng),
             a = GuardBuf::rand(RAD_BF16, {T,Hv}, s, rng), b = GuardBuf::rand(RAD_BF16, {T,Hv}, s, rng), al = GuardBuf::rand(RAD_F32, {Hv}, s, rng, -2, 0),
             dt = GuardBuf::rand(RAD_F32, {Hv}, s, rng, -0.5f, 0.5f), z = GuardBuf::rand(RAD_BF16, {T,Hv,V}, s, rng), nw = GuardBuf::rand(RAD_F32, {V}, s, rng, 0.5f, 1.5f);
        GuardBuf st(RAD_F32, {slots,Hv,V,K}, s, stv.data()), si(RAD_I32, {2,6}, s, sidx), na(RAD_I32, {2}, s, nacc), cub(RAD_I32, {3}, s, cu),
                 od(RAD_BF16, {T,Hv,V}, s), oh(RAD_BF16, {T,Hv,V}, s), oqd(RAD_F8E4M3, {T,Hv*V}, s), oqh(RAD_F8E4M3, {T,Hv*V}, s),
                 oscd(RAD_F32, {T,Hv}, s), osch(RAD_F32, {T,Hv}, s);
        run_pair(gen, ref, "gdn_recurrent_draft_gen", "gdn_recurrent_draft",
                 { q, k, v, a, b, al, dt, {st, true}, si, na, cub, z, nw, {od, oh}, {oqd, oqh}, {oscd, osch} },
                 { rad_pint("head_k", K), rad_pint("head_v", V), rad_pint("n_head_v", Hv), rad_pf64("scale", 1.0/std::sqrt((double)K)),
                   rad_pf64("l2_eps", 1e-6), rad_pf64("eps", 1e-6), rad_pf64("softplus_thr", 20.0),
                   rad_pstr("act", anc ? "silu" : "sigmoid"), rad_pstr("state_form", anc ? "anchor" : "per_candidate") }, s, tag);
        cmp_f(tag, RAD_BF16, od.hptr(), oh.hptr(), (size_t)(T*Hv*V), 3e-2f);
        cmp_f(tag, RAD_F32, oscd.hptr(), osch.hptr(), (size_t)(T*Hv), 1e-2f);
        /* Verify FP8 epilogue codes (dequantized o_q * o_scale) match libref */
        {
            std::vector<float> dq_d((size_t)(T*Hv*V)), dq_h((size_t)(T*Hv*V));
            const auto *sd = (const float*)oscd.hptr(), *sh = (const float*)osch.hptr();
            for (int64_t t = 0; t < T; ++t) for (int64_t h = 0; h < Hv; ++h)
                for (int64_t v = 0; v < V; ++v) {
                    const int64_t idx = (t * Hv + h) * V + v;
                    dq_d[(size_t)idx] = rad_load_f32(oqd.hptr(), RAD_F8E4M3, idx) * sd[t * Hv + h];
                    dq_h[(size_t)idx] = rad_load_f32(oqh.hptr(), RAD_F8E4M3, idx) * sh[t * Hv + h];
                }
            cmp_f(anc ? "gdn_rec_draft_anchor_fp8" : "gdn_rec_draft_slots_fp8",
                  RAD_F32, dq_d.data(), dq_h.data(), dq_d.size(), 8e-2f);
        }
        cmp_ro(tag, st.hptr(), stv.data(), stv.size() * sizeof(float));
        if (anc == 0) {
            const RadKernelInfo* rk = gen.row("gdn_recurrent_draft_gen");
            GuardBuf obad(RAD_BF16, {1, 1, 1}, s);
            const std::vector<RadParam> bp = { rad_pint("head_k", K), rad_pint("head_v", V), rad_pint("n_head_v", Hv) };
            std::vector<RadTensor> t_o = { q.tensor(true), k.tensor(true), v.tensor(true), a.tensor(true), b.tensor(true),
                                           al.tensor(true), dt.tensor(true), st.tensor(true), si.tensor(true), na.tensor(true),
                                           cub.tensor(true), z.tensor(true), nw.tensor(true), obad.tensor(true) };
            if (rad_launch(rk->launch, t_o, bp, s) == RAD_OK) { std::fprintf(stderr, "FAIL gdn_rec_undersized_o\n"); ++g_fail; }
            else pass("gdn_rec_undersized_o", "rc", 1.0);
            t_o[13] = od.tensor(true);
            const std::vector<RadParam> bad_act = { rad_pint("head_k", K), rad_pint("head_v", V),
                                                    rad_pint("n_head_v", Hv), rad_pstr("act", "relu") };
            if (rad_launch(rk->launch, t_o, bad_act, s) == RAD_OK) { std::fprintf(stderr, "FAIL gdn_rec_bad_act\n"); ++g_fail; }
            else pass("gdn_rec_bad_act", "rc", 1.0);
            t_o[13] = od.tensor(true);
            auto bp_sf = bp; bp_sf.push_back(rad_pstr("state_form", "bogus"));
            if (rad_launch(rk->launch, t_o, bp_sf, s) == RAD_OK) { std::fprintf(stderr, "FAIL gdn_rec_bad_sf\n"); ++g_fail; }
            else pass("gdn_rec_bad_sf", "rc", 1.0);
            t_o.push_back(oqd.tensor(true)); t_o.push_back(RadTensor{});
            if (rad_launch(rk->launch, t_o, bp, s) == RAD_OK) { std::fprintf(stderr, "FAIL gdn_rec_asym_oq\n"); ++g_fail; }
            else pass("gdn_rec_asym_oq", "rc", 1.0);
        }
    }
    /* ssd_draft + ssd_update_tree: non-anchor & anchor */
    for (int anc = 0; anc <= 1; ++anc) {
        const int64_t H = 4, G = 2, P = 16, Nst = 32, T = 7, slots = 10, sw = 4;
        int32_t cu[3] = {0, 3, 7}, nacc[2] = {2, 1}, init[2] = {1, 0}, idx[8] = {0,1,2,3,4,5,6,7}, par[7] = {-1,0,0,-1,0,1,0};
        std::vector<float> stv((size_t)(slots * H * P * Nst)); for (float& v : stv) v = rng.f(-0.2f, 0.2f);
        if (anc) for (int sq = 0; sq < 2; ++sq) for (int h = 0; h < H; ++h) {
            float* fb = stv.data() + (idx[sq * sw + sw / 2] * H + h) * (P * Nst); fb[0] = 2.0f;
            for (int t = 0; t < 2; ++t) fb[1 + t * (1 + P + Nst)] = 0.8f;
        }
        auto x = GuardBuf::rand(RAD_BF16, {T,H,P}, s, rng), B = GuardBuf::rand(RAD_BF16, {T,G,Nst}, s, rng),
             C = GuardBuf::rand(RAD_BF16, {T,G,Nst}, s, rng), dt = GuardBuf::rand(RAD_BF16, {T,H}, s, rng),
             al = GuardBuf::rand(RAD_F32, {H}, s, rng, -2, -0.2f), dtb = GuardBuf::rand(RAD_F32, {H}, s, rng, -0.5f, 0.5f),
             ds = GuardBuf::rand(RAD_F32, {H}, s, rng, 0.1f, 1.0f);
        GuardBuf idxb(RAD_I32, {2,sw}, s, idx), cub(RAD_I32, {3}, s, cu), nab(RAD_I32, {2}, s, nacc), inb(RAD_I32, {2}, s, init), parb(RAD_I32, {T}, s, par);
        const std::vector<RadParam> prm = { rad_pint("heads", H), rad_pint("head_dim", P), rad_pint("d_state", Nst),
                                            rad_pint("groups", G), rad_pstr("state_form", anc ? "anchor" : "per_candidate") };
        {
            const char* tag = anc ? "ssd_draft_anchor" : "ssd_draft_slots";
            GuardBuf st(RAD_F32, {slots,H,P,Nst}, s, stv.data()), od(RAD_BF16, {T,H,P}, s), oh(RAD_BF16, {T,H,P}, s);
            run_pair(gen, ref, "ssd_draft_gen", "ssd_draft", { x, B, C, dt, al, dtb, ds, {st, true}, idxb, cub, nab, inb, {od, oh} }, prm, s, tag);
            cmp_f(tag, RAD_BF16, od.hptr(), oh.hptr(), (size_t)(T*H*P), 3e-2f);
            cmp_ro(tag, st.hptr(), stv.data(), stv.size() * sizeof(float));
        }
        {
            const char* tag = anc ? "ssd_update_tree_anchor" : "ssd_update_tree_slots";
            GuardBuf std_(RAD_F32, {slots,H,P,Nst}, s, stv.data()), sth(RAD_F32, {slots,H,P,Nst}, s, stv.data()), od(RAD_BF16, {T,H,P}, s), oh(RAD_BF16, {T,H,P}, s);
            run_pair(gen, ref, "ssd_update_tree_gen", "ssd_update_tree", { x, B, C, dt, al, dtb, ds, {std_, sth}, idxb, cub, nab, inb, parb, {od, oh} }, prm, s, tag);
            cmp_f(tag, RAD_BF16, od.hptr(), oh.hptr(), (size_t)(T*H*P), 3e-2f);
            cmp_f(tag, RAD_F32, std_.hptr(), sth.hptr(), stv.size(), 1e-4f);
        }
    }
    /* ssd_update_tree q_len > 32 (40 nodes in single-wave 64-slot LDS) + mode="prefill" */
    {
        const int64_t H = 2, G = 1, P = 8, Nst = 16, T = 40, slots = 42, sw = 42;
        int32_t cu[2] = {0, (int32_t)T}, nacc[1] = {1}, init[1] = {1};
        std::vector<int32_t> idx((size_t)sw), par((size_t)T, -1);
        for (int64_t i = 0; i < sw; ++i) idx[(size_t)i] = (int32_t)i;
        for (int64_t t = 1; t < T; ++t) par[(size_t)t] = (int32_t)(t > 1 ? (t - 1) / 2 : 0);
        std::vector<float> stv((size_t)(slots * H * P * Nst)); for (float& v : stv) v = rng.f(-0.2f, 0.2f);
        auto x = GuardBuf::rand(RAD_BF16, {T,H,P}, s, rng), B = GuardBuf::rand(RAD_BF16, {T,G,Nst}, s, rng),
             C = GuardBuf::rand(RAD_BF16, {T,G,Nst}, s, rng), dt = GuardBuf::rand(RAD_BF16, {T,H}, s, rng),
             al = GuardBuf::rand(RAD_F32, {H}, s, rng, -2, -0.2f), dtb = GuardBuf::rand(RAD_F32, {H}, s, rng, -0.5f, 0.5f),
             ds = GuardBuf::rand(RAD_F32, {H}, s, rng, 0.1f, 1.0f);
        GuardBuf idxb(RAD_I32, {1,sw}, s, idx.data()), cub(RAD_I32, {2}, s, cu), nab(RAD_I32, {1}, s, nacc),
                 inb(RAD_I32, {1}, s, init), parb(RAD_I32, {T}, s, par.data());
        for (const char* mode : { "verify", "prefill" }) {
            const char* tag = !std::strcmp(mode, "prefill") ? "ssd_tree_q40_prefill" : "ssd_tree_q40_verify";
            GuardBuf std_(RAD_F32, {slots,H,P,Nst}, s, stv.data()), sth(RAD_F32, {slots,H,P,Nst}, s, stv.data()),
                     od(RAD_BF16, {T,H,P}, s), oh(RAD_BF16, {T,H,P}, s);
            const std::vector<RadParam> prm = { rad_pint("heads", H), rad_pint("head_dim", P), rad_pint("d_state", Nst),
                                                rad_pint("groups", G), rad_pstr("mode", mode), rad_pstr("state_form", "per_candidate") };
            run_pair(gen, ref, "ssd_update_tree_gen", "ssd_update_tree",
                     { x, B, C, dt, al, dtb, ds, {std_, sth}, idxb, cub, nab, inb, parb, {od, oh} }, prm, s, tag);
            cmp_f(tag, RAD_BF16, od.hptr(), oh.hptr(), (size_t)(T*H*P), 3e-2f);
            cmp_f(tag, RAD_F32, std_.hptr(), sth.hptr(), stv.size(), 1e-4f);
        }
        /* ssd_update_tree must reject single-sequence T > 64 instead of silently returning RAD_OK. */
        {
            const int64_t T65 = 65;
            const RadKernelInfo* sk = gen.row("ssd_update_tree_gen");
            int32_t cu65[2] = {0, (int32_t)T65};
            std::vector<int32_t> par65((size_t)T65, -2);
            auto x65 = GuardBuf::rand(RAD_BF16, {T65,H,P}, s, rng), B65 = GuardBuf::rand(RAD_BF16, {T65,G,Nst}, s, rng),
                 C65 = GuardBuf::rand(RAD_BF16, {T65,G,Nst}, s, rng), dt65 = GuardBuf::rand(RAD_BF16, {T65,H}, s, rng);
            GuardBuf st65(RAD_F32, {slots,H,P,Nst}, s, stv.data()), cu65b(RAD_I32, {2}, s, cu65),
                     par65b(RAD_I32, {T65}, s, par65.data()), o65(RAD_BF16, {T65,H,P}, s);
            std::vector<RadTensor> ts65 = { x65.tensor(true), B65.tensor(true), C65.tensor(true), dt65.tensor(true),
                                            al.tensor(true), dtb.tensor(true), ds.tensor(true), st65.tensor(true),
                                            idxb.tensor(true), cu65b.tensor(true), nab.tensor(true), inb.tensor(true),
                                            par65b.tensor(true), o65.tensor(true) };
            const int rc65 = rad_launch(sk->launch, ts65, { rad_pint("heads", H), rad_pint("head_dim", P),
                                                            rad_pint("d_state", Nst), rad_pint("groups", G),
                                                            rad_pstr("mode", "prefill"), rad_pstr("state_form", "per_candidate") }, s);
            if (rc65 == RAD_OK) { std::fprintf(stderr, "FAIL ssd_tree_over_64: expected error\n"); ++g_fail; }
            else pass("ssd_tree_over_64", "rc", (double)rc65);
        }
    }
    /* gdp_update_draft: per_candidate (f32) and anchor (Nano/Flash 128x64 n=3, lower_bound=-20,
     * M > rec_tmax=14, warm/cold/dead sequences, read-only state invariance, bad-shape refusal). */
    for (int anc = 0; anc <= 1; ++anc) {
        const int64_t H = 4, K = anc ? 128 : 64, V = anc ? 64 : 32, n = 3, N = 3;
        const int64_t T = anc ? 24 : 9, slots = anc ? 8 : 14, sw = anc ? 6 : 4;
        int32_t cu[4] = { 0, anc ? 16 : 3, anc ? 21 : 6, (int32_t)T };
        int32_t nacc[3] = { anc ? 3 : 2, 1, 2 }, init[3] = { 1, 0, 1 };
        std::vector<int32_t> idx((size_t)(N * sw), -1);
        if (anc) {
            for (int j = 0; j < sw; ++j) { idx[0 * sw + j] = j < 3 ? 0 : 1; idx[1 * sw + j] = j < 3 ? 2 : 3; }
        } else {
            for (int j = 0; j < sw; ++j) { idx[0 * sw + j] = j; idx[1 * sw + j] = 4 + j; }
        }
        std::vector<float> stv((size_t)(slots * H * V * K), 0.0f);
        for (float& x : stv) x = rng.f(-0.25f, 0.25f);
        if (anc) {
            const int64_t R = 1 + n * (K + V + 1);
            for (int fslot : { 1, 3 }) {
                float* base = stv.data() + (size_t)fslot * H * V * K;
                std::fill(base, base + (size_t)(H * V * K), 0.0f);
                for (int64_t h = 0; h < H; ++h) {
                    float* hb = base + (size_t)h * V * K;
                    for (int64_t rec = 0; rec < 4; ++rec) {
                        float* rb = hb + (size_t)rec * R;
                        rb[0] = rng.f(-1.5f, -0.05f);
                        for (int64_t j = 0; j < n; ++j) {
                            float* kb = rb + 1 + j * (K + V + 1);
                            double ss = 1e-6;
                            for (int64_t d = 0; d < K; ++d) { kb[d] = rng.f(-0.5f, 0.5f); ss += (double)kb[d] * kb[d]; }
                            const float inv = 1.0f / (float)std::sqrt(ss);
                            for (int64_t d = 0; d < K; ++d) kb[d] *= inv;
                            for (int64_t e = 0; e < V; ++e) kb[K + e] = rng.f(-0.4f, 0.4f);
                            kb[K + V] = rng.f(0.05f, 0.95f);
                        }
                    }
                }
            }
        }
        const uint32_t dt = anc ? RAD_BF16 : RAD_F32;
        const char* dts = anc ? "bf16" : "f32";
        const char* tag = anc ? "gdp_update_draft_anchor_lb" : "gdp_update_draft_slots_f32";
        auto q = GuardBuf::rand(dt, {T, H, K}, s, rng), k = GuardBuf::rand(dt, {T, H, n, K}, s, rng),
             v = GuardBuf::rand(dt, {T, H, n, V}, s, rng), a = GuardBuf::rand(dt, {T, H}, s, rng),
             b = GuardBuf::rand(dt, {T, H, n}, s, rng),
             al = GuardBuf::rand(RAD_F32, {H}, s, rng, -2.0f, 1.5f),
             dtb = GuardBuf::rand(RAD_F32, {H}, s, rng, -1.0f, 1.0f);
        GuardBuf st(RAD_F32, {slots, H, V, K}, s, stv.data()), idxb(RAD_I32, {N, sw}, s, idx.data()),
                 cub(RAD_I32, {N + 1}, s, cu), nab(RAD_I32, {N}, s, nacc), inb(RAD_I32, {N}, s, init),
                 od(dt, {T, H, V}, s), oh(dt, {T, H, V}, s);
        std::vector<RadParam> prm = {
            rad_pint("M", T), rad_pint("heads", H), rad_pint("head_k", K), rad_pint("head_v", V),
            rad_pint("householder", n), rad_pf64("scale", 1.0 / std::sqrt((double)K)), rad_pf64("l2_eps", 1e-6),
            rad_pstr("mode", "verify"), rad_pstr("dtype", dts),
            rad_pstr("state_form", anc ? "anchor" : "per_candidate"),
        };
        if (anc) prm.push_back(rad_pf64("lower_bound", -20.0));
        run_pair(gen, ref, "gdp_update_draft_gen", "gdp_update_draft",
                 { q, k, v, a, b, al, dtb, {st, true}, idxb, cub, nab, inb, {od, oh} }, prm, s, tag);
        cmp_f(tag, dt, od.hptr(), oh.hptr(), (size_t)(T * H * V), anc ? 3e-2f : 1e-4f);
        cmp_ro(tag, st.hptr(), stv.data(), stv.size() * sizeof(float));
        if (anc) {
            const RadKernelInfo* gk = gen.row("gdp_update_draft_gen");
            std::vector<RadTensor> bad_t = { q.tensor(true), k.tensor(true), v.tensor(true), a.tensor(true),
                                             b.tensor(true), al.tensor(true), dtb.tensor(true), st.tensor(true),
                                             idxb.tensor(true), cub.tensor(true), nab.tensor(true), inb.tensor(true),
                                             od.tensor(true) };
            auto bad_p = prm; bad_p[4] = rad_pint("householder", 5);
            const int rc = rad_launch(gk->launch, bad_t, bad_p, s);
            if (rc == RAD_OK) { std::fprintf(stderr, "FAIL gdp_draft_bad_householder\n"); ++g_fail; }
            else pass("gdp_draft_bad_householder", "rc", (double)rc);
        }
    }
}

void test_ple_ngram_and_attn(const KernelPlugin& gen, const KernelPlugin& ref, RadStream s) {
    Rng rng(505);
    /* ple_conv_bias_draft & tree */
    {
        const int64_t N = 64, W = 4, D = 2, SL = 10, T = 7;
        int32_t cu[3] = {0, 3, 7}, sidx[2] = {1, 0}, hini[2] = {1, 0}, nacc[2] = {2, 1}, par[7] = {-1,0,0,-1,0,1,0};
        auto csv = mk_vals(RAD_BF16, (size_t)(2*N*SL), rng);
        auto x = GuardBuf::rand(RAD_BF16, {T,N}, s, rng), w = GuardBuf::rand(RAD_BF16, {N,W}, s, rng),
             res = GuardBuf::rand(RAD_BF16, {T,N}, s, rng), b = GuardBuf::rand(RAD_BF16, {N}, s, rng);
        GuardBuf cub(RAD_I32,{3},s,cu), si(RAD_I32,{2},s,sidx), hi(RAD_I32,{2},s,hini), na(RAD_I32,{2},s,nacc), pb(RAD_I32,{T},s,par);
        const std::vector<RadParam> prm = { rad_pint("n", N), rad_pint("width", W), rad_pint("dilation", D) };
        {
            GuardBuf cs(RAD_BF16,{2,N,SL},s,csv.data()), yd(RAD_BF16,{T,N},s), yh(RAD_BF16,{T,N},s);
            run_pair(gen, ref, "ple_conv_bias_draft_gen", "ple_conv_bias_draft", { x, w, {cs, true}, cub, res, si, hi, na, b, {yd, yh} }, prm, s, "ple_conv_bias_draft");
            cmp_f("ple_conv_bias_draft", RAD_BF16, yd.hptr(), yh.hptr(), (size_t)(T*N), 3e-2f);
            cmp_ro("ple_conv_bias_draft_cs_ro", cs.hptr(), csv.data(), csv.size());
        }
        {
            GuardBuf csd(RAD_BF16,{2,N,SL},s,csv.data()), csh(RAD_BF16,{2,N,SL},s,csv.data()), yd(RAD_BF16,{T,N},s), yh(RAD_BF16,{T,N},s);
            run_pair(gen, ref, "ple_conv_bias_tree_gen", "ple_conv_bias_tree", { x, w, {csd, csh}, cub, res, si, hi, na, b, pb, {yd, yh} }, prm, s, "ple_conv_bias_tree");
            cmp_f("ple_conv_bias_tree_y", RAD_BF16, yd.hptr(), yh.hptr(), (size_t)(T*N), 3e-2f);
            cmp_f("ple_conv_bias_tree_cs", RAD_BF16, csd.hptr(), csh.hptr(), (size_t)(2*N*SL), 1e-3f);
        }
    }
    /* ngram_ids_draft & tree */
    {
        const int64_t H = 6, NG = 4, W = 6, T = 7, EOS = 2;
        int32_t tok[7] = {10,2,15,20,21,22,2}, stv[12] = {1,3,4,5,6,7,8,9,10,11,12,13},
                cu[3] = {0,3,7}, sidx[2] = {1,0}, hini[2] = {1,0}, nacc[2] = {2,1}, par[7] = {-1,0,0,-1,0,1,0};
        int64_t mult[4] = {1315423911ll, 2654435761ll, 97531ll, 40503ll},
                vsz[6] = {101,103,107,109,113,127}, off[6] = {0,101,204,311,420,533};
        GuardBuf tb(RAD_I32,{T},s,tok), cub(RAD_I32,{3},s,cu), mb(RAD_I64,{NG},s,mult), vb(RAD_I64,{H},s,vsz),
                 ob(RAD_I64,{H},s,off), si(RAD_I32,{2},s,sidx), hi(RAD_I32,{2},s,hini), na(RAD_I32,{2},s,nacc), pb(RAD_I32,{T},s,par);
        const std::vector<RadParam> prm = { rad_pint("heads", H), rad_pint("ngram", NG), rad_pint("eos", EOS) };
        {
            GuardBuf st(RAD_I32,{2,W},s,stv), idd(RAD_I32,{T,H},s), idh(RAD_I32,{T,H},s);
            run_pair(gen, ref, "ngram_ids_draft_gen", "ngram_ids_draft", { tb, {st, true}, cub, mb, vb, ob, si, hi, na, {idd, idh} }, prm, s, "ngram_ids_draft");
            cmp_i32("ngram_ids_draft", idd.hptr(), idh.hptr(), (size_t)(T*H));
            cmp_ro("ngram_ids_draft_st_ro", st.hptr(), stv, sizeof stv);
        }
        {
            GuardBuf std_(RAD_I32,{2,W},s,stv), sth(RAD_I32,{2,W},s,stv), idd(RAD_I32,{T,H},s), idh(RAD_I32,{T,H},s);
            run_pair(gen, ref, "ngram_ids_tree_gen", "ngram_ids_tree", { tb, {std_, sth}, cub, mb, vb, ob, si, hi, na, pb, {idd, idh} }, prm, s, "ngram_ids_tree");
            cmp_i32("ngram_ids_tree_ids", idd.hptr(), idh.hptr(), (size_t)(T*H));
            cmp_i32("ngram_ids_tree_st", std_.hptr(), sth.hptr(), 12);
        }
        /* ngram_ids_tree with T > 256 (300 tokens, late nodes pointing to root 0 -> single-block barrier) */
        {
            const int64_t T2 = 300, W2 = 306;
            std::vector<int32_t> tok2((size_t)T2), par2((size_t)T2, 0), stv2((size_t)W2, 9), cu2 = {0, (int32_t)T2};
            par2[0] = -1;
            for (int64_t i = 0; i < T2; ++i) tok2[(size_t)i] = 10 + (int32_t)(i % 50);
            int32_t si2[1] = {0}, hi2[1] = {1}, na2[1] = {2};
            GuardBuf tb2(RAD_I32,{T2},s,tok2.data()), cub2(RAD_I32,{2},s,cu2.data()), pb2(RAD_I32,{T2},s,par2.data()),
                     s2(RAD_I32,{1},s,si2), h2(RAD_I32,{1},s,hi2), n2(RAD_I32,{1},s,na2),
                     std2(RAD_I32,{1,W2},s,stv2.data()), sth2(RAD_I32,{1,W2},s,stv2.data()),
                     idd2(RAD_I32,{T2,H},s), idh2(RAD_I32,{T2,H},s);
            run_pair(gen, ref, "ngram_ids_tree_gen", "ngram_ids_tree",
                     { tb2, {std2, sth2}, cub2, mb, vb, ob, s2, h2, n2, pb2, {idd2, idh2} }, prm, s, "ngram_ids_tree_T300");
            cmp_i32("ngram_ids_tree_T300_ids", idd2.hptr(), idh2.hptr(), (size_t)(T2*H));
            cmp_i32("ngram_ids_tree_T300_st", std2.hptr(), sth2.hptr(), (size_t)W2);
        }
    }
    /* attn_paged nocausal & tree fallbacks (including rank-4 [1, T, qh, hd] view) */
    struct Case { const char* tag; int tree; uint32_t dt; int64_t hd, win; bool rank4; };
    for (const Case& c : { Case{"attn_nocausal_bf16_hd128_w0",0,RAD_BF16,128,0,false}, Case{"attn_nocausal_fp8_hd256_w5",0,RAD_F8E4M3,256,5,false},
                           Case{"attn_nocausal_i8_hd512_w0",0,RAD_I8,512,0,false}, Case{"attn_tree_bf16_hd128_w0",1,RAD_BF16,128,0,false},
                           Case{"attn_tree_i8_hd512_w6",1,RAD_I8,512,6,false}, Case{"attn_tree_bf16_rank4",1,RAD_BF16,128,0,true} }) {
        const int64_t kvh = 2, gqa = 2, qh = 4, bs = 4, nblk = 8, T = 7, kvr = c.dt == RAD_I8 ? 2*c.hd+4 : 2*c.hd;
        int32_t bt[8] = {0,2,4,-1,1,3,5,6}, su[2] = {9,12}, cu[3] = {0,3,7}, tpar[7] = {-1,0,0,-2,-2,-2,-2};
        std::vector<uint8_t> kvv((size_t)rad_dtype_bytes(c.dt, nblk * kvh * bs * kvr));
        if (c.dt == RAD_I8) {
            const uint16_t sc = 0x2c00u;
            for (int64_t r = 0; r < nblk * kvh * bs; ++r) {
                uint8_t* p = kvv.data() + (size_t)(r * kvr);
                for (int64_t d = 0; d < 2 * c.hd; ++d) ((int8_t*)p)[d] = (int8_t)rng.i(-100, 100);
                std::memcpy(p + 2*c.hd, &sc, 2); std::memcpy(p + 2*c.hd + 2, &sc, 2);
            }
        } else kvv = mk_vals(c.dt, (size_t)(nblk * kvh * bs * kvr), rng);
        auto q = c.rank4 ? GuardBuf::rand(RAD_BF16, {1, T, qh, c.hd}, s, rng)
                         : GuardBuf::rand(RAD_BF16, {T, qh, c.hd}, s, rng);
        GuardBuf kv(c.dt, {nblk,kvh,bs,kvr}, s, kvv.data()), btb(RAD_I32,{2,4},s,bt), sub(RAD_I32,{2},s,su),
                 cub(RAD_I32,{3},s,cu), tpb(RAD_I32,{T},s,tpar),
                 od = c.rank4 ? GuardBuf(RAD_BF16,{1,T,qh,c.hd},s) : GuardBuf(RAD_BF16,{T,qh,c.hd},s),
                 oh = c.rank4 ? GuardBuf(RAD_BF16,{1,T,qh,c.hd},s) : GuardBuf(RAD_BF16,{T,qh,c.hd},s);
        std::vector<Arg> args = { q, kv, btb, sub, Arg{}, Arg{}, cub, {od, oh} };
        if (c.tree) args.push_back(tpb);
        run_pair(gen, ref, c.tree ? "attn_paged_tree_gen" : "attn_paged_nocausal_gen", c.tree ? "attn_paged_tree" : "attn_paged",
                 args, { rad_pint("head_dim", c.hd), rad_pint("gqa", gqa), rad_pint("block_size", bs),
                         rad_pint("causal", c.tree), rad_pint("window", c.win), rad_pf64("scale", 1.0/std::sqrt((double)c.hd)) }, s, c.tag);
        cmp_f(c.tag, RAD_BF16, od.hptr(), oh.hptr(), (size_t)(T*qh*c.hd), 3e-2f);
        if (c.tree && c.hd == 128 && !c.rank4) {
            const RadKernelInfo* ak = gen.row("attn_paged_tree_gen");
            GuardBuf obad(RAD_BF16, {T, 2, 256}, s);
            std::vector<RadTensor> ta = { q.tensor(true), kv.tensor(true), btb.tensor(true), sub.tensor(true),
                                          RadTensor{}, RadTensor{}, cub.tensor(true), obad.tensor(true), tpb.tensor(true) };
            const int rc_a = rad_launch(ak->launch, ta, { rad_pint("head_dim", 128), rad_pint("gqa", 2),
                                                          rad_pint("block_size", 4), rad_pint("causal", 1) }, s);
            if (rc_a == RAD_OK) { std::fprintf(stderr, "FAIL attn_tree_bad_head_shape\n"); ++g_fail; }
            else pass("attn_tree_bad_head_shape", "rc", (double)rc_a);
            ta[7] = od.tensor(true);
            const int rc_q65 = rad_launch(ak->launch, ta, { rad_pint("head_dim", 128), rad_pint("gqa", 2),
                                                            rad_pint("block_size", 4), rad_pint("causal", 1),
                                                            rad_pint("q_len", 65) }, s);
            if (rc_q65 == RAD_OK) { std::fprintf(stderr, "FAIL attn_tree_qlen_over_64\n"); ++g_fail; }
            else pass("attn_tree_qlen_over_64", "rc", (double)rc_q65);
        }
    }
}

}  /* namespace */

int main(int argc, char** argv) {
    if (!rad_has_device()) { std::printf("solospec_device_test: no GPU device visible, skipping\n"); return 77; }
    KernelPlugin gen, ref;
    if (argc > 1) gen.open_or_throw(argv[1], false); else gen.open_named_or_throw("libgeneric", false);
    if (argc > 2) ref.open_or_throw(argv[2], false); else ref.open_named_or_throw("libref", false);
    RadDeviceProps dp{}; rad_dev_props(0, &dp);
    std::printf("solospec_device_test on %s (%s)\n", dp.name, dp.arch);
    RadStreamGuard s;
    test_carry_topk_moe(gen, ref, s);
    test_gdn_and_ssd(gen, ref, s);
    test_ple_ngram_and_attn(gen, ref, s);
    std::printf("solospec_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
