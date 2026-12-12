/* libr2d's bf16 tile on the card: gemm_nt (r2d_rad_gemm_bf16) and gemm_nt_bias
 * (r2d_rad_gemm_nt_bias) at both points of the tile's `impl` axis, against libref's arithmetic
 * computed here (an f32 product rounded, then added, k ascending; this file is built
 * -ffp-contract=off). Pass the path of libr2d.so.
 *
 *   impl 1 (the f32 chain) must be libref's bytes, at every M, on both tile heights and on the
 *     unaligned path.
 *   impl 0 (v_dot2_f32_f16) may move an output by one bf16 step, on no more than 0.5% of them, and
 *     must give the same bytes on a second run.
 *   impl 0 on operands f16 cannot hold (a magnitude above 65280, an Inf, a NaN) must rerun the
 *     tiles they fall in on the f32 chain: those tiles' rows are impl 1's bytes, and every Inf and
 *     NaN lands where libref puts it. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using Fn = int (*)(const RadArgs*, RadStream);

namespace {

int failures = 0;

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::launch;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::require_hip_device;
using rad_devtest::tens;

uint16_t bf16(float f) { return rad_f32_to_bf16(f); }
float fbf16(uint16_t b) { return rad_bf16_to_f32(b); }

struct Gemm {
    int M, N, K;
    std::vector<uint16_t> a, b, bias, res;
};

Gemm make(int M, int N, int K, unsigned seed) {
    Gemm g{M, N, K, {}, {}, {}, {}};
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    g.a.resize((size_t)M * K);
    g.b.resize((size_t)N * K);
    g.bias.resize((size_t)N);
    g.res.resize((size_t)M * N);
    for (auto& x : g.a) x = bf16(nd(rng));
    for (auto& x : g.b) x = bf16(nd(rng) / std::sqrt((float)K));
    for (auto& x : g.bias) x = bf16(0.1f * nd(rng));
    for (auto& x : g.res) x = bf16(nd(rng));
    return g;
}

/* libref's gemm_nt over the bf16 operands: f32 product, f32 add, k ascending, one narrowing. */
std::vector<float> ref_acc(const Gemm& g) {
    std::vector<float> y((size_t)g.M * g.N);
    for (int m = 0; m < g.M; ++m)
        for (int n = 0; n < g.N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < g.K; ++k) {
                const float p = fbf16(g.a[(size_t)m * g.K + k]) * fbf16(g.b[(size_t)n * g.K + k]);
                acc = acc + p;
            }
            y[(size_t)m * g.N + n] = acc;
        }
    return y;
}

/* One bf16 step apart, or equal. Near zero a step is finer than the products' own rounding, so
 * two values within 2^-14 of each other also pass: the outputs here are of order one, and the
 * dot2 fold moves an f32 accumulator by about 1e-6 of that. */
bool within_step(uint16_t x, uint16_t y) {
    if (x == y) return true;
    const float fx = fbf16(x), fy = fbf16(y);
    if (!std::isfinite(fx) || !std::isfinite(fy)) return false;
    if (std::fabs(fx - fy) <= 0x1p-14f) return true;
    return !((x ^ y) & 0x8000u) && std::abs((int)(x & 0x7fffu) - (int)(y & 0x7fffu)) <= 1;
}

/* The spacing of the bf16 grid at x (seven stored mantissa bits). */
float bf16_step(float x) {
    int e = 0;
    (void)std::frexp(x == 0.0f ? 0x1p-126f : x, &e);
    return std::ldexp(1.0f, e - 8);
}

std::vector<uint16_t> run_nt(Fn fn, const Gemm& g, int impl) {
    Device<uint16_t> da(g.a), db(g.b), dy(std::vector<uint16_t>((size_t)g.M * g.N, 0xffffu));
    const int rc = launch(fn, { tens(da.p, RAD_BF16, { g.M, g.K }), tens(db.p, RAD_BF16, { g.N, g.K }),
                                tens(dy.p, RAD_BF16, { g.M, g.N }) },
                          { pstr("dtype", "bf16"), pint("impl", impl) });
    hipcheck(hipDeviceSynchronize());
    if (rc != RAD_OK) {
        std::printf("  launch at impl %d returned %d\n", impl, rc);
        ++failures;
    }
    return dy.get();
}

/* gemm_nt at both arms against libref's bytes. */
void case_nt(Fn fn, int M, int N, int K, unsigned seed) {
    const Gemm g = make(M, N, K, seed);
    const std::vector<float> acc = ref_acc(g);
    const std::vector<uint16_t> y1 = run_nt(fn, g, 1), y0 = run_nt(fn, g, 0), y0b = run_nt(fn, g, 0);
    size_t ne1 = 0, ne0 = 0, far0 = 0;
    for (size_t i = 0; i < acc.size(); ++i) {
        const uint16_t want = bf16(acc[i]);
        ne1 += y1[i] != want;
        ne0 += y0[i] != want;
        far0 += !within_step(y0[i], want);
    }
    const bool same = y0 == y0b;
    const bool ok = ne1 == 0 && far0 == 0 && ne0 * 200 <= acc.size() && same;
    std::printf("  gemm_nt M=%-4d N=%-4d K=%-5d impl1 %zu differ, impl0 %zu differ (%zu past a step)%s  %s\n",
                M, N, K, ne1, ne0, far0, same ? "" : ", NOT REPEATABLE", ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

/* impl 0 over operands f16 cannot hold: the tiles holding them are impl 1's bytes. */
void case_guard(Fn fn) {
    const int M = 200, N = 320, K = 1024;
    Gemm g = make(M, N, K, 11);
    g.a[(size_t)5 * K + 7]    = bf16(1.0e5f);     /* above 65504: v_cvt_pkrtz would saturate */
    g.a[(size_t)40 * K + 300] = 0x7f80u;           /* +Inf */
    g.a[(size_t)90 * K + 900] = 0x7fc0u;           /* NaN */
    g.b[(size_t)300 * K + 11] = bf16(-7.0e4f);     /* a weight row past the range: column tile 4 */
    const std::vector<float> acc = ref_acc(g);
    const std::vector<uint16_t> y1 = run_nt(fn, g, 1), y0 = run_nt(fn, g, 0);
    size_t ne1 = 0, tile_rows_ne = 0, nonfinite_mis = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t)m * N + n;
            const uint16_t want = bf16(acc[i]);
            ne1 += y1[i] != want && !(std::isnan(acc[i]) && std::isnan(fbf16(y1[i])));
            /* M = 200 runs 64-row tiles: rows 0..127 hold the three bad activations, and every
             * tile of column tile 4 (n 256..319) holds the bad weight row. */
            if ((m < 128 || n >= 256) && y0[i] != y1[i]) ++tile_rows_ne;
            if (std::isnan(fbf16(y0[i])) != std::isnan(acc[i]) ||
                std::isinf(fbf16(y0[i])) != std::isinf(acc[i]))
                ++nonfinite_mis;
        }
    const bool ok = ne1 == 0 && tile_rows_ne == 0 && nonfinite_mis == 0;
    std::printf("  guard: impl1 %zu differ; impl0 tiles past f16 differ from impl1 at %zu; "
                "Inf/NaN placement mismatches %zu  %s\n", ne1, tile_rows_ne, nonfinite_mis, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

/* gemm_nt_bias with a bf16 bias and the residual as the output itself, act none: impl 1 is
 * libref's chain of roundings; impl 0 differs on no more than 0.5%, each within a step of the biased
 * value plus a step of the sum. */
void case_bias(Fn fn, int M, int N, int K) {
    const Gemm g = make(M, N, K, 5);
    const std::vector<float> acc = ref_acc(g);
    std::vector<uint16_t> out[2];
    for (int impl = 0; impl < 2; ++impl) {
        Device<uint16_t> da(g.a), db(g.b), dbias(g.bias), dy(g.res);
        const RadTensor yt = tens(dy.p, RAD_BF16, { M, N });
        const int rc = launch(fn, { tens(da.p, RAD_BF16, { M, K }), tens(db.p, RAD_BF16, { N, K }),
                                    tens(dbias.p, RAD_BF16, { N }), yt, yt },
                              { pstr("dtype", "bf16"), pstr("act", "none"), pint("impl", impl) });
        hipcheck(hipDeviceSynchronize());
        if (rc != RAD_OK) { std::printf("  gemm_nt_bias launch at impl %d returned %d\n", impl, rc); ++failures; return; }
        out[impl] = dy.get();
    }
    size_t ne1 = 0, ne0 = 0, far0 = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t)m * N + n;
            const uint16_t t = bf16(acc[i] + fbf16(g.bias[(size_t)n]));
            const uint16_t want = bf16(fbf16(g.res[i]) + fbf16(t));
            ne1 += out[1][i] != want;
            ne0 += out[0][i] != want;
            /* Two roundings follow the product: a step in the biased value t can carry into the
             * residual sum as a step of t's size, which exceeds a step of the sum when the two
             * cancel. So the bound is one step of each. */
            far0 += !within_step(out[0][i], want) &&
                    std::fabs(fbf16(out[0][i]) - fbf16(want)) > bf16_step(fbf16(t)) + bf16_step(fbf16(want));
        }
    const bool ok = ne1 == 0 && far0 == 0 && ne0 * 200 <= acc.size();
    std::printf("  gemm_nt_bias M=%-4d N=%-4d K=%-5d residual in place: impl1 %zu differ, impl0 %zu "
                "differ (%zu past a step)  %s\n", M, N, K, ne1, ne0, far0, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s libr2d.so\n", argv[0]); return 77; }
    if (int skip = require_hip_device(argv[1])) return skip;
    KernelPlugin plug;
    if (!plug.open_raw(argv[1])) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    if (plug.sym<int (*)(void)>("rad_plugin_open")() != RAD_OK) {
        std::printf("libr2d declines this card: skipped\n");
        return 77;
    }
    auto nt   = plug.sym<Fn>("r2d_rad_gemm_bf16");
    auto bias = plug.sym<Fn>("r2d_rad_gemm_nt_bias");
    if (!nt || !bias) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    std::printf("libr2d bf16 tile on the card:\n");
    /* The 32-row tile (M = 20, 32, 96), the 64-row tile (64, 200), a column tail (N = 320 is five
     * 64-wide tiles, N = 200 ends mid-tile) and the unaligned path (K = 1027). */
    case_nt(nt, 20, 320, 1024, 1);
    case_nt(nt, 32, 200, 1024, 2);
    case_nt(nt, 64, 320, 3072, 3);
    case_nt(nt, 96, 320, 1024, 4);
    case_nt(nt, 200, 320, 1024, 5);
    case_nt(nt, 40, 200, 1027, 6);
    case_guard(nt);
    case_bias(bias, 96, 320, 1024);
    case_bias(bias, 200, 200, 1027);

    std::printf("libr2d bf16 tile on the card: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
