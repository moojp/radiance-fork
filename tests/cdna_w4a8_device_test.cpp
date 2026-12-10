/* cdna_w4a8_device_test.cpp -- libcdna's `w4a8` gemm_nt_q row on a gfx908 card.
 *
 *   cdna_w4a8_device_test libcdna.so libref.so
 *
 * `w4a8` is the RDNA int4 trunk's GEMM (Gemma 4 31B w4a8 containers): signed i4 weights [N, K]
 * with an f16 scale per (row, 128 of K), against quant_act_i8's int8 codes, stored in the step
 * order (i8_step_pos), with one f32 scale a row. libcdna lays the scale out as the szj form with
 * zero 8 (cdna_layout_gemm_nt_q_w4s): the w4a8i8 GEMV at M = 1, the 16-row MFMA stream to M 64
 * (in 64-row slices to M 256 at narrow N), the 128x128 tile past it, the 64x64 tile when rows are
 * not 16-byte aligned. The laid-out scale is passed under the plane's logical shape, as the
 * engine passes it. W4A8_BENCH=1 times Gemma 4 31B's shapes instead (no reference).
 *
 * Each case is held to the double-precision sum within the f32 accumulation and bf16 output
 * rounding, and libref (the format's oracle) to the same sum on the plain form, so a misread of
 * the step order or the nibble order fails both. Seeded, no data files. Exit 77 (skipped) without
 * a gfx908 card; with other cards visible, re-runs itself pinned to the gfx908 one.
 */
#include "rad_abi.h"
#include "rad_encoding.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct Row {
    RadLaunchFn launch = nullptr;
    RadLayoutFn layout = nullptr;
    RadRelayoutFn relayout = nullptr;
};

Row find_row(const char* path, const char* name, const char* op) {
    Row r;
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return r; }
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) { std::fprintf(stderr, "%s: rad_plugin_open refused\n", path); return r; }
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return r;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op || std::strcmp(k->op, op)) continue;
        if (name && (!k->name || std::strcmp(k->name, name))) continue;
        if (k->domain != RAD_DOMAIN_HOST && !name) continue;   /* libref: its host row */
        r.launch = k->launch; r.layout = k->layout; r.relayout = k->relayout;
        return r;
    }
    return r;
}

int64_t step_pos(int64_t c) { return (c & ~(int64_t)12) | ((c & 4) << 1) | ((c & 8) >> 1); }

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t b;
    if (e == 0) {
        if (!m) b = s;
        else { int ee = -1; uint32_t mm = m; do { ++ee; mm <<= 1; } while (!(mm & 1024u));
               b = s | ((uint32_t)(112 - ee) << 23) | ((mm & 1023u) << 13); }
    } else if (e == 31) b = s | 0x7f800000u | (m << 13);
    else b = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}
uint16_t f32_to_f16(float f) { _Float16 h = (_Float16)f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Params {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    void i(const char* k, int64_t v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void s(const char* k, const char* v) {
        keep.emplace_back(v);
        RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = nullptr; p.push_back(x);
    }
    void fix() {
        size_t j = 0;
        for (auto& x : p) if (x.kind == RAD_P_STR) x.sval = keep[j++].c_str();
    }
};

RadTensor mk(void* d, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    int64_t st = 1;
    for (int d2 = (int)t.rank - 1; d2 >= 0; --d2) { t.stride[d2] = st; st *= t.shape[d2]; }
    return t;
}

int g_dev_err = 0;

/* Operands (host bytes and sizes) to the card, the launch, y back. */
int on_device(RadLaunchFn fn, RadArgs a, const std::vector<size_t>& bytes, int out) {
    std::vector<RadTensor> t(a.t, a.t + a.n_t);
    std::vector<void*> dev((size_t)a.n_t, nullptr);
    int rc = RAD_OK;
    for (int i = 0; i < a.n_t && rc == RAD_OK; ++i) {
        if (!t[(size_t)i].data) continue;
        if (hipMalloc(&dev[(size_t)i], bytes[(size_t)i]) != hipSuccess ||
            hipMemcpy(dev[(size_t)i], t[(size_t)i].data, bytes[(size_t)i], hipMemcpyHostToDevice) != hipSuccess)
            rc = RAD_E_DEVICE;
        t[(size_t)i].data = dev[(size_t)i];
    }
    if (rc == RAD_OK) {
        RadArgs d = a;
        d.t = t.data();
        rc = fn(&d, nullptr);
        if (hipDeviceSynchronize() != hipSuccess) rc = RAD_E_DEVICE;
        if (rc == RAD_OK && hipMemcpy(a.t[out].data, dev[(size_t)out], bytes[(size_t)out],
                                      hipMemcpyDeviceToHost) != hipSuccess)
            rc = RAD_E_DEVICE;
    }
    for (void* p : dev) if (p) (void)hipFree(p);
    if (rc == RAD_E_DEVICE) ++g_dev_err;
    return rc;
}

struct Tally { int cases = 0, fails = 0; double worst = 0; };

/* One (M, N, K, lda) case: libref on the plain f16 scale, libcdna on its szj form. */
void run_case(Tally& T, const Row& cd, const Row& ref, std::mt19937& rng, int M, int N, int K, int pad) {
    std::uniform_int_distribution<int> code(-127, 127), nib(0, 15);
    std::uniform_real_distribution<float> us(0.002f, 0.02f), ua(0.01f, 0.05f);
    const int64_t lda = K + pad, ng = K / 128;
    std::vector<int8_t> A((size_t)M * lda, 0);
    std::vector<float> as((size_t)M);
    std::vector<uint8_t> B((size_t)N * K / 2);
    std::vector<uint16_t> bs16((size_t)N * ng);
    for (int m = 0; m < M; ++m) {
        as[(size_t)m] = ua(rng);
        for (int k = 0; k < K; ++k) A[(size_t)m * lda + k] = (int8_t)code(rng);
    }
    for (auto& b : B) b = (uint8_t)(nib(rng) | (nib(rng) << 4));
    for (size_t i = 0; i < bs16.size(); ++i) {
        bs16[i] = f32_to_f16(us(rng));
    }
    /* The double sum and the bound: |terms| summed, for the f32 accumulation. */
    std::vector<double> want((size_t)M * N), mag((size_t)M * N);
    const bool bench = std::getenv("W4A8_BENCH") != nullptr;   /* timing only: no reference */
    for (int m = 0; m < (bench ? 0 : M); ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0, a2 = 0;
            for (int64_t g = 0; g < ng; ++g) {
                long long isum = 0, iabs = 0;
                for (int64_t k = g * 128; k < g * 128 + 128; ++k) {
                    const int u = (B[(size_t)n * K / 2 + k / 2] >> ((k & 1) * 4)) & 15;
                    const int w = (u ^ 8) - 8;
                    const int a = A[(size_t)m * lda + step_pos(k)];   /* column k sits at step_pos(k) */
                    isum += (long long)a * w;
                    iabs += std::llabs((long long)a * w);
                }
                const double sc = f16_to_f32(bs16[(size_t)n * ng + g]);
                s += sc * (double)isum;
                a2 += sc * (double)iabs;
            }
            want[(size_t)m * N + n] = s * as[(size_t)m];
            mag[(size_t)m * N + n] = a2 * as[(size_t)m];
        }

    auto check = [&](const char* who, const std::vector<uint16_t>& y) {
        ++T.cases;
        double worst = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            const double tol = std::fabs(want[i]) / 128.0 + mag[i] * 1e-5 + 1e-6;
            const double e = std::fabs((double)bf16_to_f32(y[i]) - want[i]) / tol;
            worst = std::max(worst, e);
        }
        T.worst = std::max(T.worst, worst);
        if (!(worst <= 1.0)) {
            ++T.fails;
            std::printf("  FAIL %s M=%d N=%d K=%d pad=%d: worst |err|/tol %.3f\n", who, M, N, K, pad, worst);
        }
    };

    Params P;
    P.i("M", M); P.i("N", N); P.i("K", K); P.i("group", 128); P.s("dtype", "w4a8");
    P.fix();
    std::vector<uint16_t> y((size_t)M * N);
    RadTensor t[5];
    auto args = [&](RadTensor* bscale) {
        t[0] = mk(A.data(), RAD_I8, { M, K });
        t[0].stride[0] = lda;
        t[1] = mk(as.data(), RAD_F32, { M, 1 });
        t[2] = mk(B.data(), RAD_I4, { N, K });
        t[3] = *bscale;
        t[4] = mk(y.data(), RAD_BF16, { M, N });
        RadArgs a{};
        a.t = t; a.n_t = 5; a.p = P.p.data(); a.n_p = (int)P.p.size(); a.world_size = 1;
        return a;
    };
    const std::vector<size_t> base = { (size_t)M * lda, (size_t)M * 4, (size_t)N * K / 2, 0, (size_t)M * N * 2 };

    /* libref, plain f16 scale. */
    RadTensor plain16 = mk(bs16.data(), RAD_F16, { N, ng });
    if (ref.launch && !bench) {
        std::fill(y.begin(), y.end(), 0);
        RadArgs ra = args(&plain16);
        const int rc = ref.launch(&ra, nullptr);
        if (rc != RAD_OK) { ++T.cases; ++T.fails; std::printf("  libref rc %d\n", rc); }
        else check("libref", y);
    }

    /* libcdna, the szj form its layout hook makes of the f16 scale. */
    {
        RadEncoding enc{};
        std::strncpy(enc.scheme, "affine", RAD_ENC_STR);
        enc.n_planes = 2;
        std::strncpy(enc.plane[0].role, "codes", RAD_ENC_STR);
        enc.plane[0].dtype = RAD_I4; enc.plane[0].kind = RAD_PLANE_TILED;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        std::strncpy(enc.plane[1].role, "scale", RAD_ENC_STR);
        enc.plane[1].dtype = RAD_F16; enc.plane[1].kind = RAD_PLANE_TILED;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;
        const int sel = 1;
        RadLayout lay{};
        int rc = cd.layout(P.p.data(), (int)P.p.size(), 3, &enc, &sel, &plain16, 1, &lay);
        if (rc != RAD_OK) { ++T.cases; ++T.fails; std::printf("  layout rc %d\n", rc); return; }
        std::vector<uint8_t> blob((size_t)lay.bytes);
        rc = cd.relayout(P.p.data(), (int)P.p.size(), 3, &enc, &sel, &plain16, 1, blob.data(), lay.bytes);
        if (rc != RAD_OK) { ++T.cases; ++T.fails; std::printf("  relayout rc %d\n", rc); return; }
        /* As the engine hands it over: the laid-out bytes under the plane's logical shape. */
        RadTensor szj = mk(blob.data(), RAD_F16, { N, ng });
        std::vector<size_t> by = base; by[3] = blob.size();
        std::fill(y.begin(), y.end(), 0);
        rc = on_device(cd.launch, args(&szj), by, 4);
        if (std::getenv("W4A8_BENCH")) {   /* time the launch on resident operands */
            RadArgs ra = args(&szj);
            std::vector<RadTensor> tt(ra.t, ra.t + 5);
            std::vector<void*> dv(5);
            for (int i = 0; i < 5; ++i) { (void)hipMalloc(&dv[i], by[i]); (void)hipMemcpy(dv[i], tt[i].data, by[i], hipMemcpyHostToDevice); tt[i].data = dv[i]; }
            ra.t = tt.data();
            for (int w = 0; w < 3; ++w) cd.launch(&ra, nullptr);
            hipEvent_t e0, e1; (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0, nullptr);
            for (int it = 0; it < 20; ++it) cd.launch(&ra, nullptr);
            (void)hipEventRecord(e1, nullptr); (void)hipEventSynchronize(e1);
            float ms = 0; (void)hipEventElapsedTime(&ms, e0, e1);
            const double us = ms * 1000.0 / 20;
            std::printf("  bench M=%d N=%d K=%d: %.1f us, %.0f GB/s of weight\n", M, N, K, us,
                        (double)N * K / 2 / (us * 1e3));
            for (void* d : dv) (void)hipFree(d);
        }
        if (rc != RAD_OK) { ++T.cases; ++T.fails; std::printf("  libcdna szj rc %d M=%d N=%d K=%d\n", rc, M, N, K); }
        else if (!bench) check("libcdna szj", y);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s libcdna.so libref.so\n", argv[0]); return 2; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) { std::printf("no card: skipped\n"); return 77; }
    int dev = -1;
    for (int i = 0; i < ndev && dev < 0; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess && !std::strncmp(prop.gcnArchName, "gfx908", 6))
            dev = i;
    }
    if (dev < 0) { std::printf("no gfx908 card among the %d visible: skipped\n", ndev); return 77; }
    if (ndev > 1 && !std::getenv("RAD_CDNA_TEST_PINNED")) {
        const std::string vis = std::to_string(dev);
        setenv("ROCR_VISIBLE_DEVICES", vis.c_str(), 1);
        setenv("RAD_CDNA_TEST_PINNED", "1", 1);
        std::fflush(stdout);
        execv("/proc/self/exe", argv);
        return 1;
    }
    if (hipSetDevice(dev) != hipSuccess) return 1;

    const Row cd = find_row(argv[1], "gemm_nt_q_w4a8_tiled", "gemm_nt_q");
    const Row ref = find_row(argv[2], nullptr, "gemm_nt_q");
    if (!cd.launch || !cd.layout || !cd.relayout) { std::fprintf(stderr, "libcdna: no w4a8 row\n"); return 1; }
    if (!ref.launch) std::printf("  (libref's gemm_nt_q not found: libcdna only)\n");

    Tally T;
    std::mt19937 rng(17);
    if (std::getenv("W4A8_BENCH")) {
        for (int M : {1, 2, 3, 4, 8, 16, 32, 48, 64, 65, 96, 128, 192, 256, 384, 512})
            for (int NK : {0, 1, 2, 3}) {
                static const int NN[4] = {5376, 43008, 8192, 4096}, KK[4] = {21504, 5376, 5376, 8192};
                const int N = NN[NK], K = KK[NK];
                run_case(T, cd, Row{}, rng, M, N, K, 0);
            }
        std::printf("  %d failure(s)\n", T.fails);
        return 0;
    }
    for (int M : {1, 2, 3, 17, 40, 64, 65, 130, 300})
        for (int N : {64, 200, 4096})
            for (int K : {128, 640, 5376})
                for (int pad : {0, 32, 8})   /* 8: rows off 16 bytes, the 64x64 tile */
                    run_case(T, cd, ref, rng, M, N, K, pad);
    std::printf("  gemm_nt_q w4a8: %d cases, %d failure(s); worst |err|/tol %.3f\n", T.cases, T.fails, T.worst);
    if (g_dev_err) std::printf("  %d device call(s) failed\n", g_dev_err);
    const bool bad = T.fails || g_dev_err || T.cases == 0;
    std::printf(bad ? "FAIL\n" : "ok\n");
    return bad ? 1 : 0;
}
