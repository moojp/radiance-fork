/* kv_qad32_i8r_test.cpp -- the Muse Glimmer Gap-2 KV codecs on the host: the rotated int8 cache's
 * width-8 form (abi/rad_kv_i4r.h, rad_kvr at bits 8) and the QAD group-32 cache
 * (abi/rad_kv_qad32.h). The i8r cases hold the width-8 form to the rad_kvr family's own invariants
 * (row bytes, code range, the candidate law, a round trip no worse than the plain int8 cache's);
 * the QAD32 cases hold the store to the QAT recipe's law byte for byte (span / scale / fractional
 * offset / rtne code), the row layout to 160 bytes at head_dim 128, and the fractional-offset
 * decomposition dot(a, (q + z) s) = s dot(a, q) + s z sum(a) the readers use in their epilogues. */
#include "rad_test.h"
#include "rad_builder.h"
#include "rad_kv_i4r.h"
#include "rad_kv_qad32.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

std::vector<float> head(std::mt19937& g, int n) {
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::vector<float> x((size_t)n);
    for (int i = 0; i < n; ++i) x[(size_t)i] = N(g);
    return x;
}

double sqerr(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    return s;
}

/* ---- i8r: the rad_kvr family at width 8 ------------------------------------------------------- */

TEST(i8r_law) {
    CHECK_EQ(rad_kvr_bits(RAD_I8R), 8);
    CHECK_EQ(rad_kvr_bits(RAD_I4R), 4);
    CHECK_EQ(rad_kvr_bits(RAD_I6R), 6);
    CHECK_EQ(rad_kvr_cmin(8), -128);
    CHECK_EQ(rad_kvr_cmax(8), 127);
    CHECK(rad_kvr_smax(8) <= 512.0f);
    /* The top level (2^7 - 0.5) * 512 = 65280 stays an f16. */
    CHECK_EQ(rad_f16_to_f32(rad_f32_to_f16(127.5f * rad_kvr_smax(8))), 65280.0f);
    for (int j = 0; j < 16; ++j) {
        const float want = (float)(512 - j) / 65280.0f;
        CHECK(std::fabs(rad_kvr_cand(8, j) - want) < 1e-9f);
    }
    CHECK_EQ(rad_kv_i4r_row_bytes(128), 132);
    CHECK_EQ(rad_kvr_row_bytes(128, 8), 260);
    CHECK_EQ(rad_kv_row_elems(RAD_I8R, 128), 260);
    CHECK_EQ(rad_kv_row_elems(RAD_QAD32, 128), 160);
}

TEST(i8r_roundtrip) {
    std::mt19937 g(20261219);
    for (int n : { 128, 256 }) {
        double e8r = 0, en = 0, eplain = 0;
        for (int t = 0; t < 200; ++t) {
            const std::vector<float> x = head(g, n);
            const std::vector<float> xv = head(g, n);
            std::vector<uint8_t> row((size_t)rad_kvr_row_bytes(n, 8), 0xAB);
            rad_kvr_put(row.data(), n, 8, 0, x.data());
            rad_kvr_put(row.data(), n, 8, 1, xv.data());
            std::vector<float> y((size_t)n), yv((size_t)n);
            rad_kvr_get(row.data(), n, 8, 0, y.data());
            rad_kvr_get(row.data(), n, 8, 1, yv.data());
            CHECK(sqerr(xv, yv) < 0.05 * sqerr(xv, std::vector<float>((size_t)n, 0.0f)));
            /* The codes are two's complement bytes in [-128, 127]. */
            for (int d = 0; d < n; ++d) {
                const int c = rad_kv_i8r_code(row.data(), d);
                CHECK(c >= -128 && c <= 127);
            }
            double nx = 0;
            for (float v : x) nx += (double)v * v;
            e8r += sqerr(x, y);
            en += nx;
            /* The plain int8 cache's round trip (kv_store_i8's rule), for comparison. */
            float am = 0;
            for (float v : x) am = std::fmax(am, std::fabs(v));
            const float sc = rad_f16_to_f32(rad_f32_to_f16(std::fmin(am / 127.0f, 515.0f)));
            for (size_t i = 0; i < x.size(); ++i) {
                const float r = sc > 0 ? std::nearbyint(x[i] / sc) : 0.0f;
                eplain += (double)(x[i] - std::fmin(std::fmax(r, -127.0f), 127.0f) * sc)
                        * (double)(x[i] - std::fmin(std::fmax(r, -127.0f), 127.0f) * sc);
            }
        }
        /* Rotation at 8 bits is neutral, not a win (measured 0.97-0.99x of the plain int8 cache's
         * error on Gaussian heads; the rotated-vs-plain A/B is a GPU-window item, design F.3).
         * The bound here is the no-regression one: the width-8 form must not be catastrophically
         * worse than the plain int8 cache it sits beside. */
        CHECK(e8r / en < 1.5 * eplain / en);
    }
}

/* ---- QAD32: the recipe's law, byte for byte ---------------------------------------------------- */

/* An independent statement of the recipe (qat_quantization_spec.json kv_cache), for comparison. */
void recipe_group(const float* g, int n, uint8_t* codes, uint16_t* sh, uint16_t* zh) {
    float hi = g[0], lo = g[0];
    for (int i = 1; i < n; ++i) { hi = std::fmax(hi, g[i]); lo = std::fmin(lo, g[i]); }
    const float span = (hi - lo > 0.0f) ? hi - lo : std::fabs(hi);
    const float sc = rad_f16_to_f32(rad_f32_to_f16(std::fmax(span / 15.0f, 5.9604644775390625e-8f)));
    const float z = rad_f16_to_f32(rad_f32_to_f16(lo / sc));
    *sh = rad_f32_to_f16(sc);
    *zh = rad_f32_to_f16(z);
    for (int i = 0; i + 1 < n; i += 2) {
        auto rtne = [](float v) {
            const double d = (double)v, t = std::trunc(d);
            double r = t;
            const double f = d - t;
            if (f > 0.5 || (f == 0.5 && ((long long)t & 1))) r = t + 1;
            else if (f < -0.5 || (f == -0.5 && ((long long)t & 1))) r = t - 1;
            return std::fmin(std::fmax((float)r, 0.0f), 15.0f);
        };
        const int c0 = (int)rtne(g[i] / sc - z), c1 = (int)rtne(g[i + 1] / sc - z);
        codes[i >> 1] = (uint8_t)(c0 | (c1 << 4));
    }
}

TEST(qad32_law_bytes) {
    std::mt19937 g(7);
    const int n = 128, groups = n / 32;
    for (int t = 0; t < 200; ++t) {
        const std::vector<float> x = head(g, n);
        std::vector<uint8_t> row((size_t)rad_kv_qad32_row_bytes(n), 0xAB);
        rad_kv_qad32_put(row.data(), n, 0, x.data());
        /* The codes and the metadata, against the recipe stated independently. */
        std::vector<uint8_t> codes((size_t)n / 2);
        std::vector<uint16_t> sh((size_t)groups), zh((size_t)groups);
        for (int gi = 0; gi < groups; ++gi)
            recipe_group(x.data() + gi * 32, 32, codes.data() + gi * 16, &sh[gi], &zh[gi]);
        CHECK(memcmp(row.data(), codes.data(), (size_t)n / 2) == 0);
        CHECK(memcmp(row.data() + n, sh.data(), 2 * (size_t)groups) == 0);
        CHECK(memcmp(row.data() + n + 2 * groups, zh.data(), 2 * (size_t)groups) == 0);
        /* The V half's bytes are untouched by a K store. */
        std::vector<uint8_t> row2((size_t)rad_kv_qad32_row_bytes(n), 0xCD);
        rad_kv_qad32_put(row2.data(), n, 1, x.data());
        for (int i = 0; i < n / 2; ++i) CHECK_EQ((int)row2[i], 0xCD);
    }
}

TEST(qad32_fractional_offset) {
    /* A group whose low / scale is not an integer: the stored offset must stay fractional. */
    std::vector<float> g(32, 0.0f);
    for (int i = 0; i < 32; ++i) g[i] = 0.1f * (float)i - 1.55f;   /* low = -1.55 */
    float s, z;
    rad_kv_qad32_meta(g.data(), 32, &s, &z);
    CHECK(s > 0.0f);
    const float zf = rad_f16_to_f32(rad_f32_to_f16(-1.55f / s));
    CHECK(std::fabs(z - zf) < 1e-12f);
    CHECK(std::fabs(z - std::nearbyint(z)) > 1e-6f);   /* not an integer zero-point */
    /* The dequant grid: every value within half a step of the recipe's law. */
    std::vector<uint8_t> codes(16);
    uint16_t sh, zh;
    recipe_group(g.data(), 32, codes.data(), &sh, &zh);
    const float sc = rad_f16_to_f32(sh), zo = rad_f16_to_f32(zh);
    for (int i = 0; i < 32; ++i) {
        const int c = (codes[i >> 1] >> ((i & 1) * 4)) & 15;
        CHECK(std::fabs(g[i] - ((float)c + zo) * sc) <= 0.5f * sc + 1e-6f);
    }
}

TEST(qad32_roundtrip_and_decomposition) {
    std::mt19937 g(99);
    const int n = 128;
    for (int t = 0; t < 200; ++t) {
        const std::vector<float> x = head(g, n);
        std::vector<uint8_t> row((size_t)rad_kv_qad32_row_bytes(n), 0xAB);
        rad_kv_qad32_put(row.data(), n, 0, x.data());
        std::vector<float> y((size_t)n);
        rad_kv_qad32_get(row.data(), n, 0, y.data());
        double nx = 0, e = 0;
        for (int i = 0; i < n; ++i) { nx += (double)x[i] * x[i]; e += sqerr(std::vector<float>{x[i]}, std::vector<float>{y[i]}); }
        CHECK(e / nx < 1.0e-2);   /* group-32 asym int4: a few percent of the energy */
        /* The decomposition the epilogue uses, per group: dot(a, (q + z) s) = s dot(a, q) + s z sum(a). */
        for (int gi = 0; gi < n / 32; ++gi) {
            float s, z;
            rad_kv_qad32_meta(x.data() + gi * 32, 32, &s, &z);
            double d0 = 0, d1 = 0, asum = 0;
            for (int i = 0; i < 32; ++i) {
                const int c = rad_kv_qad32_code(row.data(), n, 0, gi * 32 + i);
                const float a = (float)((i * 37 + gi * 11) % 13) - 6.0f;
                d0 += (double)a * c;
                d1 += (double)a * ((float)c + z);
                asum += a;
            }
            const double lhs = (double)s * d1, rhs = (double)s * d0 + (double)s * (double)z * asum;
            CHECK(std::fabs(lhs - rhs) < 1e-6 * (std::fabs(lhs) + 1.0));
        }
    }
}

}  // namespace

RAD_TEST_MAIN()
