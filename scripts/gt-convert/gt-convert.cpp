/* gt-convert -- is the two exotic expert forms of a container convertible, at mirror time and
 * exactly (or with a bounded error), into the plain rotated int8 IQ8R form that libr2d's
 * r2d_moe_gemm_q_i8 already serves?
 *
 * Plain host C++: no HIP, no device, no build system. It reads one real expert out of a container
 * with the tree's own reader (core/format/radfile.*), reconstructs each of the expert's two
 * projections both ways --
 *
 *   the true form, exactly as the container's decoder defines it
 *     the computed trellis: libquant's tcq_code=mad grid. The tree's own host decoder of it,
 *              libquant/lq_grid.cpp's grid_tcq_decode, is used here to check this program's walk
 *              of the same state machine, run by run;
 *     the codebook:  w4nl's sixteen levels at E4M3 scales per (row, 64 of K) under one fixed f32;
 *
 *   and the int8 form the conversion would store
 *     int8 codes + one bf16 scale per (row, 128 of K), which is r2d_moe_gemm_q_i8's operand,
 *
 * -- then computes the same product against the same fixed random activation twice and reports the
 * relative L2 and the maximum absolute difference between them. It also prints what each form's
 * value set is, the byte cost of the conversion, and what a slab holds before and after.
 *
 * It writes nothing and opens no device. Nothing here assumes the two slots of a layer are the same
 * form: each is analysed from its own encoding, and layer 48 of this model is a codebook pair.
 *
 * ---- and it drives the real module ------------------------------------------------------------
 *
 * core/runtime/gtconvert.{h,cpp} is the production decode this study became. Section 6 of the run
 * drives *that* over N experts of each form and asserts, per expert and per projection:
 *
 *   - the form `gt_convert_can` resolves it to is the one this study analysed;
 *   - the module's int8 image (codes and bf16 bit patterns) is BIT-IDENTICAL to the reconstruction
 *     this program makes above -- so every number this study measured describes the module's bytes;
 *   - the product's relative L2 stays inside the row's own `bound` (GtCodec::bound), which is the
 *     number the tail's load line prints; and the codebook's weight-level relative L2 likewise.
 *
 * If the error moves, this program exits non-zero and says by how much. Section 7 checks the
 * refusals by name: a rotation the decode does not carry, a plane it would have to drop, a trellis
 * whose run is shorter than its seam, a K that is not a whole number of 128-groups, and the one
 * that matters most -- an `i8a8h`-shaped plain int8 weight, which must come back GT_CONV_NATIVE
 * rather than be mistaken for one of the two forms, because the dtype cannot tell them apart.
 *
 * build:
 *   g++ -std=gnu++20 -O2 -fopenmp -ffp-contract=off -I core -I abi -I libquant \
 *       -I build/rad_include scripts/gt-convert/gt-convert.cpp core/runtime/gtconvert.cpp \
 *       core/format/radfile.cpp libquant/lq_grid.cpp -o /tmp/gt-convert
 *
 *   (gtconvert.cpp is the whole of the module; it includes nothing of the engine's beyond abi/, so
 *    this stays a program you can run without a build tree.)
 */
#include "format/radfile.h"
#include "rad_plugin.h"
#include "lq_common.h"
#include "lq_grid.h"
#include "runtime/gtconvert.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace rad;

namespace {

/* Printed prose is off while the module is driven over a list of experts: the study's report is
 * about one expert, and the module's assertions want one summary line each. */
bool g_quiet = false;

template <class... A>
void say(const char* f, A... a) {
    if (!g_quiet) std::printf(f, a...);
}

/* The bf16 a scale plane holds, widened back: the only rounding the trellis conversion does. */
float bf16r(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

/* ------------------------------------------------------------------ one plane of one entry */
struct Plane {
    const RadEncPlane* e = nullptr;
    const uint8_t*     b = nullptr;
    int64_t            bytes = 0;
};

Plane plane_of(const RadFile& f, const RadFileEntry& en, const char* role) {
    Plane p;
    const RadEncoding& enc = f.encoding(en);
    for (int k = 0; k < enc.n_planes; ++k) {
        if (std::strcmp(enc.plane[k].role, role) != 0) continue;
        p.e = &enc.plane[k];
        p.b = f.data(f.plane(en, k));
        p.bytes = (int64_t)f.plane(en, k).bytes;
        break;
    }
    return p;
}

const char* dtname(uint32_t dt) {
    switch (dt) {
        case RAD_I8: return "i8";
        case RAD_U4: return "u4";
        case RAD_U5: return "u5";
        case RAD_U6: return "u6";
        case RAD_U32: return "u32";
        case RAD_F32: return "f32";
        case RAD_BF16: return "bf16";
        case RAD_F8E4M3: return "e4m3";
        default: return "?";
    }
}

/* ------------------------------------------------------------------ deterministic randomness */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni() { return (float)((double)(next() >> 11) / 4503599627370496.0) - 1.0f; }
    float nrm() {
        const double u1 = ((double)(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = (double)(next() >> 11) / 4503599627370496.0;
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

/* One quantised activation row, the shape r2d_moe_gemm_q_i8 reads: int8 codes and one f32 scale a
 * 128 of K. Both arms are handed the same row, so the activation's own quantisation cancels out of
 * every difference reported. */
struct Act {
    std::vector<int8_t> q;
    std::vector<float>  s;
};

Act make_act(int64_t K, int64_t G, uint64_t seed, bool normal) {
    Act a;
    a.q.resize((size_t)K);
    a.s.assign((size_t)(K / G), 0.0f);
    Rng rng(seed);
    std::vector<float> v((size_t)K);
    for (int64_t k = 0; k < K; ++k) v[(size_t)k] = normal ? rng.nrm() : rng.uni();
    for (int64_t g = 0; g < K / G; ++g) {
        float amax = 0.0f;
        for (int64_t k = g * G; k < (g + 1) * G; ++k) amax = std::max(amax, std::fabs(v[(size_t)k]));
        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        a.s[(size_t)g] = s;
        for (int64_t k = g * G; k < (g + 1) * G; ++k) {
            float c = std::round(v[(size_t)k] / s);
            c = std::max(-127.0f, std::min(127.0f, c));
            a.q[(size_t)k] = (int8_t)c;
        }
    }
    return a;
}

struct Stat {
    double rel_l2 = 0.0;      /* ||y' - y|| / ||y|| */
    double max_rel = 0.0;     /* max |y' - y| / max |y| */
    double max_abs = 0.0;     /* max |y' - y| */
};

struct Acc {
    std::vector<Stat> draw;
    Stat mean() const {
        Stat s;
        for (const Stat& d : draw) { s.rel_l2 += d.rel_l2; s.max_rel += d.max_rel; s.max_abs += d.max_abs; }
        const double n = draw.empty() ? 1.0 : (double)draw.size();
        s.rel_l2 /= n; s.max_rel /= n; s.max_abs /= n;
        return s;
    }
    Stat worst() const {
        Stat s;
        for (const Stat& d : draw) {
            s.rel_l2 = std::max(s.rel_l2, d.rel_l2);
            s.max_rel = std::max(s.max_rel, d.max_rel);
            s.max_abs = std::max(s.max_abs, d.max_abs);
        }
        return s;
    }
};

void print_acc(const char* name, const Acc& a) {
    const Stat m = a.mean(), w = a.worst();
    say("  %-42s rel L2 %.3e (worst %.3e)   max|d|/max|y| %.3e   max|d| %.3e\n", name,
        m.rel_l2, w.rel_l2, m.max_rel, m.max_abs);
}

/* ================================================================== the computed trellis
 * libquant's trellis grid (lq_grid.h): row r's value of column j is lut[state] times its row's
 * scale times its 128-column block's, with
 *     state_r = (state_{r-1} << bits | code_r) mod 2^L,
 * tail-biting over each run of `run` rows, and `lut` an int8 table of 2^L entries. lq_grid.cpp's
 * grid_tcq_decode is the same walk; this is it without the inverse transform at the end, because an
 * IQ8R weight is stored ROTATED -- the values wanted here are the rotated basis's, which is exactly
 * what a code reconstructs to. */
struct Trellis {
    int64_t rows = 0, cols = 0;
    int64_t L = 0, bits = 0, run = 0, c = 0;      /* states, code width, rows a run, codes a seam */
    int64_t nkb = 0;                              /* 128-column blocks */
    const uint8_t* codes = nullptr;
    int64_t crow = 0;
    const float* sc = nullptr;                    /* [rows]  */
    const float* cf = nullptr;                    /* [nkb]   */
    const int8_t* tab = nullptr;                  /* [2^L]   */
    uint32_t a = 0, b = 0;                        /* trellis.mad */
};

/* Rows [r0, r0 + n) in the rotated basis: the int8 values into `val` ([n][cols]) and the f32 product
 * of the row's scale with its block's into `scale` ([n][nkb]). */
void trellis_decode(const Trellis& t, int64_t r0, int64_t n, int8_t* val, float* scale) {
    const uint32_t mask = (uint32_t)(((uint64_t)1 << t.L) - 1u);
    const int64_t r_end = r0 + n;
    std::vector<uint32_t> st((size_t)t.cols, 0u);
    for (int64_t run0 = (r0 / t.run) * t.run; run0 < r_end; run0 += t.run) {
        const int64_t run1 = std::min(run0 + t.run, t.rows);
        const int64_t lo = std::max(r0, run0), hi = std::min(r_end, run1);
        std::fill(st.begin(), st.end(), 0u);
        /* The seam: a run is tail-biting, so the state before its first row is the one after its
         * last, which its last c codes make -- grid_tcq_decode's seeding loop. */
        for (int64_t q = run1 - t.c; q < run1; ++q)
            for (int64_t j = 0; j < t.cols; ++j)
                st[(size_t)j] = ((st[(size_t)j] << t.bits) |
                                 rad_load_bits(t.codes + q * t.crow, (int)t.bits, j)) & mask;
        for (int64_t q = run0; q < run1; ++q) {
            for (int64_t j = 0; j < t.cols; ++j)
                st[(size_t)j] = ((st[(size_t)j] << t.bits) |
                                 rad_load_bits(t.codes + q * t.crow, (int)t.bits, j)) & mask;
            if (q < lo || q >= hi) continue;
            int8_t* o = val + (q - r0) * t.cols;
            for (int64_t j = 0; j < t.cols; ++j) o[j] = t.tab[st[(size_t)j]];
            float* s = scale + (q - r0) * t.nkb;
            for (int64_t jb = 0; jb < t.nkb; ++jb) s[jb] = t.sc[q] * t.cf[jb];
        }
    }
}

/* ================================================================== one projection, both ways
 * One arm of the comparison, and the shape both arms share. Every number this program prints comes
 * from here, and so does the assertion on the module: the module's own bytes are compared with
 * `code`/`sbf` and then measured through the same arithmetic, so a program that measured one thing
 * and a test that asserted another is not possible.
 *
 *   true form   value = lev * sgrp, one scale a group of G columns (G = 128 for the trellis, the
 *               form's own 64 for the codebook)
 *   int8 image  value = code * bf16(sbf), one scale a 128 columns -- the destination's own grid */
struct Arms {
    int64_t rows = 0, cols = 0;
    int64_t G = 0;                  /* the true form's own group */
    uint64_t seed = 0;              /* the activation draws this form is measured against */
    uint64_t draw_stride = 7919;    /* ... and how its draws step, so a form's recorded numbers
                                     * are the numbers this program reports for it */
    int64_t nb = 0;                 /* cols / 128 */
    std::vector<float>   lev;       /* [rows * cols] the value at scale 1, in the rotated basis */
    std::vector<float>   sgrp;      /* [rows * (cols / G)] the true form's own group scales */
    std::vector<int8_t>  code;      /* [rows * cols] the int8 image's codes */
    std::vector<uint16_t> sbf;      /* [rows * nb] the int8 image's bf16 bit patterns */
};

/* The three comparisons this program reports, from one set of arms. */
struct Measure {
    Acc    conv;        /* the int8 image against the true form: the number that matters */
    Acc    f32scale;    /* the int8 image with the scale left f32: the trellis's "same bits" */
    Acc    bf16ref;     /* for reference: the true product rounded once to bf16 */
    double weight_rel_l2 = 0.0;
};

Measure measure(const Arms& a, int draws, uint64_t seed) {
    Measure m;
    m.f32scale.draw.reserve((size_t)draws);
    m.bf16ref.draw.reserve((size_t)draws);
    m.conv.draw.reserve((size_t)draws);
    const int64_t rows = a.rows, cols = a.cols, G = a.G, nb = a.nb;
    double esq = 0.0, wsq = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t j = 0; j < cols; ++j) {
            const double w = (double)a.lev[(size_t)(r * cols + j)] *
                             (double)a.sgrp[(size_t)(r * (cols / G) + j / G)];
            const double c = (double)a.code[(size_t)(r * cols + j)] *
                             (double)bf16r(rad_bf16_to_f32(a.sbf[(size_t)(r * nb + j / 128)]));
            const double d = w - c;
            esq += d * d;
            wsq += w * w;
        }
    }
    m.weight_rel_l2 = wsq > 0.0 ? std::sqrt(esq / wsq) : 0.0;
    for (int d = 0; d < draws; ++d) {
        const Act act = make_act(cols, 128, seed + (uint64_t)d * a.draw_stride, (d & 1) == 0);
        Stat st{}, st_f32{}, st_bf{};
        double num = 0.0, num32 = 0.0, den = 0.0, ymax = 0.0, nbf = 0.0;
        std::vector<double> dot((size_t)(cols / G));
        for (int64_t r = 0; r < rows; ++r) {
            /* the true form: a dot a group of its own width, folded with that group's scale and the
             * activation's 128-group scale */
            double yt = 0.0;
            for (int64_t g = 0; g < cols / G; ++g) {
                double p = 0.0;
                for (int64_t j = g * G; j < (g + 1) * G; ++j)
                    p += (double)act.q[(size_t)j] * (double)a.lev[(size_t)(r * cols + j)];
                dot[(size_t)g] = p;
                yt += (double)a.sgrp[(size_t)(r * (cols / G) + g)] *
                      (double)act.s[(size_t)((g * G) / 128)] * p;
            }
            /* the int8 image: an exact i32 dot a 128-group, folded with its bf16 scale */
            double yc = 0.0;
            for (int64_t b = 0; b < nb; ++b) {
                int32_t p = 0;
                for (int64_t j = b * 128; j < (b + 1) * 128; ++j)
                    p += (int32_t)act.q[(size_t)j] * (int32_t)a.code[(size_t)(r * cols + j)];
                yc += (double)bf16r(rad_bf16_to_f32(a.sbf[(size_t)(r * nb + b)])) *
                      ((double)act.s[(size_t)b] * (double)p);
            }
            num += (yc - yt) * (yc - yt);
            st.max_abs = std::max(st.max_abs, std::fabs(yc - yt));
            den += yt * yt;
            ymax = std::max(ymax, std::fabs(yt));
            /* with the scale left in f32 (the trellis only: its two arms are then the same codes) */
            if (G == 128) {
                double yf = 0.0;
                for (int64_t b = 0; b < nb; ++b)
                    yf += (double)a.sgrp[(size_t)(r * nb + b)] *
                          ((double)act.s[(size_t)b] * dot[(size_t)b]);
                num32 += (yf - yt) * (yf - yt);
            }
            const double yb = (double)bf16r((float)yt);
            nbf += (yb - yt) * (yb - yt);
            st_bf.max_abs = std::max(st_bf.max_abs, std::fabs(yb - yt));
        }
        st.rel_l2 = std::sqrt(num / (den > 0 ? den : 1));
        st.max_rel = st.max_abs / (ymax > 0 ? ymax : 1);
        st_bf.rel_l2 = std::sqrt(nbf / (den > 0 ? den : 1));
        st_bf.max_rel = st_bf.max_abs / (ymax > 0 ? ymax : 1);
        m.conv.draw.push_back(st);
        m.bf16ref.draw.push_back(st_bf);
        if (G == 128) {
            st_f32.rel_l2 = std::sqrt(num32 / (den > 0 ? den : 1));
            st_f32.max_rel = 0.0;
            st_f32.max_abs = dot.empty() ? 0.0 : st_f32.rel_l2;
            m.f32scale.draw.push_back(st_f32);
        }
    }
    return m;
}

/* ================================================================== one slot, analysed */
struct SlotResult {
    bool     ok = false;
    const char* form = "none";
    /* what the conversion would store, in bytes */
    int64_t  conv_codes = 0, conv_scales = 0;
    Measure  meas;
    double   code_identical = 0.0;   /* fraction of the int8 codes that are the true form's values */
    Arms     arm;                    /* the true form and this program's own int8 image, together */
};

/* ---------------------------------------------------------------- (a) the computed trellis */
SlotResult analyse_trellis(const RadFile& f, const RadFileEntry& e, const RadEncoding& enc,
                           const char* label, int draws, bool verbose) {
    SlotResult out;
    Trellis T;
    Plane cp = plane_of(f, e, "codes"), sp = plane_of(f, e, "scale"),
          tp = plane_of(f, e, "trellis"), mp = plane_of(f, e, "trellis.mad"),
          fp = plane_of(f, e, "scale.col");
    if (!cp.e || !sp.e || !tp.e || !fp.e) return out;
    T.rows = e.shape[0];
    T.cols = e.shape[1];
    T.bits = rad_dtype_bits(cp.e->dtype);
    T.L = (int64_t)std::lround(std::log2((double)tp.e->extent[0]));
    T.run = tp.e->block[0];
    T.c = T.bits ? (T.L + T.bits - 1) / T.bits : 0;
    T.nkb = T.cols / 128;
    T.codes = cp.b;
    T.crow = rad_enc_row_bytes(cp.e->dtype, T.cols);
    T.sc = (const float*)sp.b;
    T.cf = (const float*)fp.b;
    T.tab = (const int8_t*)tp.b;
    if (mp.b && mp.bytes >= 8) { const uint32_t* ab = (const uint32_t*)mp.b; T.a = ab[0]; T.b = ab[1]; }
    if (!T.c || !T.run || T.rows % T.run) return out;

    out.form = "trellis";
    say("  states 2^%lld, %lld bits a code, runs of %lld rows (%lld a weight), seam %lld\n",
        (long long)T.L, (long long)T.bits, (long long)T.run,
        (long long)(T.rows / T.run), (long long)T.c);
    int lo = 127, hi = -128, ndist = 0;
    std::vector<int> seen(256, 0);
    for (int64_t i = 0; i < ((int64_t)1 << T.L); ++i) {
        const int v = T.tab[i];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        seen[(size_t)(v + 128)] = 1;
    }
    for (int v : seen) ndist += v;
    say("  value set: the table's %lld entries, integers [%d, %d], %d distinct\n",
        (long long)((int64_t)1 << T.L), lo, hi, ndist);
    say("  ==> every reconstructable value is an INTEGER in int8's range (-128..127), times\n"
        "      a scale. int8 stores it unchanged: this conversion moves no code at all.\n");
    if (T.a | T.b) {
        int bad = 0, worst = 0;
        const std::vector<float> mad = lq::tcq_lut_mad((int)T.L, T.a, T.b, false);
        for (int64_t i = 0; i < ((int64_t)1 << T.L); ++i) {
            const int d = std::abs((int)mad[(size_t)i] - (int)T.tab[i]);
            if (d) { ++bad; worst = std::max(worst, d); }
        }
        if (bad)
            say("  trellis.mad A=0x%08X B=0x%08X vs the stored table: %d of %lld differ, max %d\n",
                T.a, T.b, bad, (long long)((int64_t)1 << T.L), worst);
        else
            say("  trellis.mad A=0x%08X B=0x%08X reproduces the stored table exactly\n", T.a, T.b);
    }
    say("  scale: one f32 a row, then scale.col's %lld f32, one a 128-column block for all\n"
        "  rows. Their product is one f32 a (row, 128 of K) -- the int8 row's own grid.\n",
        (long long)T.nkb);

    /* the conversion */
    const int64_t R = T.rows, K = T.cols, NB = T.nkb;
    Arms& a = out.arm;
    a.rows = R;
    a.cols = K;
    a.G = 128;
    a.nb = NB;
    a.lev.resize((size_t)(R * K));
    a.sgrp.resize((size_t)(R * NB));
    a.code.resize((size_t)(R * K));
    a.sbf.resize((size_t)(R * NB));
    std::vector<int8_t> val((size_t)(R * K));
    std::vector<float>  strue((size_t)(R * NB));
    const auto t0 = std::chrono::steady_clock::now();
    trellis_decode(T, 0, R, val.data(), strue.data());
    for (size_t i = 0; i < strue.size(); ++i) a.sbf[i] = rad_f32_to_bf16(bf16r(strue[i]));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    say("  decode + convert: %.1f ms for %lld values (%.1f Mvalues/s on this core)\n", ms,
        (long long)(R * K), (double)(R * K) / (ms * 1000.0));
    {
        double emax = 0.0, emean = 0.0;
        for (size_t i = 0; i < strue.size(); ++i) {
            const double er = std::fabs((double)bf16r(strue[i]) - (double)strue[i]) /
                              (double)std::fabs(strue[i]);
            emax = std::max(emax, er);
            emean += er;
        }
        emean /= (double)strue.size();
        say("  conversion: %lld codes unchanged, %lld scales = bf16(row x block)\n",
            (long long)(R * K), (long long)(R * NB));
        say("  the only rounding: |dS/S| mean %.3e, max %.3e (bf16's unit roundoff is "
            "2^-8 = %.3e)\n", emean, emax, std::pow(2.0, -8.0));
    }
    for (size_t i = 0; i < a.lev.size(); ++i) a.lev[i] = (float)val[i];
    for (size_t i = 0; i < strue.size(); ++i) a.sgrp[i] = strue[i];
    a.code = val;
    out.conv_codes = R * K;
    out.conv_scales = R * NB * 2;
    out.code_identical = 1.0;

    /* the cross-check against the tree's decoder, on four runs */
    if (verbose) {
        std::vector<const void*> pv((size_t)enc.n_planes);
        for (int k = 0; k < enc.n_planes; ++k) pv[(size_t)k] = f.data(f.plane(e, k));
        const int64_t nruns = T.rows / T.run;
        std::vector<int64_t> which = { 0, nruns / 3, nruns / 2, nruns - 1 };
        std::vector<int64_t> uniq;
        for (int64_t r : which)
            if (std::find(uniq.begin(), uniq.end(), r) == uniq.end()) uniq.push_back(r);
        say("  cross-check against libquant's grid_tcq_decode, run by run:\n");
        for (int64_t ri : uniq) {
            const int64_t r0 = ri * T.run, n = std::min<int64_t>(T.run, T.rows - r0);
            std::vector<int8_t> v((size_t)(n * K));
            std::vector<float>  s_((size_t)(n * NB));
            trellis_decode(T, r0, n, v.data(), s_.data());
            std::vector<float> want((size_t)(n * K), 0.0f);
            const int rc = lq::grid_tcq_decode(&enc, T.rows, K, pv.data(), r0, n, want.data());
            double worst = 0.0, amax = 0.0;
            std::vector<float> row((size_t)K);
            for (int64_t r = 0; r < n; ++r) {
                for (int64_t j = 0; j < K; ++j)
                    row[(size_t)j] = (float)v[(size_t)(r * K + j)] * s_[(size_t)(r * NB + j / 128)];
                for (int64_t j = 0; j < K; j += 128) lq::fwht_inplace(row.data() + j, 128);
                for (int64_t j = 0; j < K; ++j) {
                    worst = std::max(worst, std::fabs((double)row[(size_t)j] -
                                                      (double)want[(size_t)(r * K + j)]));
                    amax = std::max(amax, std::fabs((double)want[(size_t)(r * K + j)]));
                }
            }
            say("    run %2lld of %lld (rows %lld..%lld): %s, max diff %.3e on values of "
                "%.3e\n", (long long)ri, (long long)nruns, (long long)r0,
                (long long)(r0 + n - 1), rc == RAD_OK ? "decoded" : "REFUSED", worst, amax);
        }
    }

    /* the product, twice */
    say("  the product, %d fixed random activations (alternating normal and uniform):\n", draws);
    out.arm.seed = 0x51ED270B770000ull;
    out.meas = measure(out.arm, draws, out.arm.seed);
    {
        if (!out.meas.f32scale.draw.empty()) {
            double worst = 0.0;
            for (const Stat& s : out.meas.f32scale.draw) worst = std::max(worst, s.rel_l2);
            say("  with the scale kept f32 instead of bf16: rel L2 %.1e -- the two products are\n"
                "  the same bits, which is what makes this a decode and not a re-quantisation\n",
                worst);
        }
        print_acc(label, out.meas.conv);
        print_acc("(reference) the true product rounded to bf16", out.meas.bf16ref);
    }
    out.ok = true;
    return out;
}

/* ---------------------------------------------------------------- (b) the w4nl codebook */
SlotResult analyse_codebook(const RadFile& f, const RadFileEntry& e, const RadEncoding& enc,
                            const char* label, int draws, bool verbose) {
    (void)enc;   /* the codebook's planes are all its encoding says; nothing here reads it twice */
    SlotResult out;
    Plane cp = plane_of(f, e, "codes"), sp = plane_of(f, e, "scale"),
          s2p = plane_of(f, e, "scale.1"), tp = plane_of(f, e, "table");
    if (!cp.e || !sp.e || !s2p.e || !tp.e) return out;
    if (tp.e->kind != RAD_PLANE_TABLE || sp.e->kind != RAD_PLANE_TILED) return out;
    const int64_t R = e.shape[0], K = e.shape[1];
    const int64_t G = sp.e->block[1] > 0 ? sp.e->block[1] : 64;
    const int64_t nlev = tp.e->extent[1];
    const float s2 = ((const float*)s2p.b)[0];
    std::vector<float> tab((size_t)nlev);
    for (int64_t i = 0; i < nlev; ++i) tab[(size_t)i] = ((const float*)tp.b)[i];
    const int bits = rad_dtype_bits(cp.e->dtype);

    out.form = "codebook";
    say("  %lld levels, %lld-bit codes, a scale per (row, %lld of K) stored as %s under one\n"
        "  fixed f32 of %g\n", (long long)nlev, (long long)bits, (long long)G,
        dtname(sp.e->dtype), (double)s2);
    say("  the table:");
    for (int64_t i = 0; i < nlev; ++i) say(" %g", (double)tab[(size_t)i]);
    say("\n");
    /* is the codebook an integer set under one factor? */
    long long g = 0, largest_den = 1;
    bool eighth = true;
    for (int64_t i = 0; i < nlev; ++i) {
        const double x = std::fabs((double)tab[(size_t)i]) * 8.0;
        if (std::fabs(x - std::round(x)) > 1e-9) eighth = false;
        const long long xi = (long long)std::llround(x);
        g = (i == 0) ? xi : std::gcd(g, xi);
        if (xi > largest_den) largest_den = xi;
    }
    say("  as eighths the magnitudes are integers (%s), gcd %lld, largest %lld\n",
        eighth ? "exact" : "NOT exact", g, largest_den);
    say("  ==> a value is one of those integers times (level scale x fixed f32)/8. No single\n"
        "      int8 factor holds even one group: scaled so the smallest magnitude is the int8\n"
        "      code 1, the largest needs %g, and int8 stops at 127. So int8 cannot carry\n"
        "      these bytes as a decode -- only as a re-quantisation.\n",
        (double)largest_den / (double)(g ? g : 1));

    /* the true values, and the int8 form a conversion would store */
    Arms& a = out.arm;
    a.rows = R;
    a.cols = K;
    a.G = G;
    a.nb = K / 128;
    a.lev.resize((size_t)(R * K));
    a.sgrp.resize((size_t)(R * (K / G)));
    a.code.resize((size_t)(R * K));
    a.sbf.resize((size_t)(R * (K / 128)));
    std::vector<float>  w((size_t)(R * K));
    {
        const int64_t crow = rad_enc_row_bytes(cp.e->dtype, K);
        const int64_t srow = rad_enc_row_bytes(sp.e->dtype, K / G);
        const int64_t ng = K / G, nb = K / 128;
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t j = 0; j < K; ++j) {
                const uint32_t code = rad_load_bits(cp.b + r * crow, bits, j);
                const float s = rad_load_f32(sp.b + r * srow, sp.e->dtype, j / G);
                a.lev[(size_t)(r * K + j)] = tab[code];
                a.sgrp[(size_t)(r * ng + j / G)] = s * s2;
                w[(size_t)(r * K + j)] = tab[code] * s * s2;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        double esq = 0.0, wsq = 0.0, emax = 0.0, eofamax = 0.0;
        for (int64_t r = 0; r < R; ++r)
            for (int64_t b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int64_t j = b * 128; j < (b + 1) * 128; ++j)
                    amax = std::max(amax, std::fabs(w[(size_t)(r * K + j)]));
                const float S = bf16r(amax > 0.0f ? amax / 127.0f : 1.0f);
                a.sbf[(size_t)(r * nb + b)] = rad_f32_to_bf16(S);
                for (int64_t j = b * 128; j < (b + 1) * 128; ++j) {
                    float c = std::round(w[(size_t)(r * K + j)] / S);
                    c = std::max(-127.0f, std::min(127.0f, c));
                    a.code[(size_t)(r * K + j)] = (int8_t)c;
                    const double dd = (double)w[(size_t)(r * K + j)] - (double)c * (double)S;
                    esq += dd * dd;
                    emax = std::max(emax, std::fabs(dd));
                    eofamax = std::max(eofamax, std::fabs(dd) / (double)(amax > 0 ? amax : 1.0f));
                    wsq += (double)w[(size_t)(r * K + j)] * (double)w[(size_t)(r * K + j)];
                }
            }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        say("  conversion: per (row, 128 of K), S = bf16(amax/127), code = rint(w/S)\n");
        say("  decode + convert: %.1f ms for %lld values (%.1f Mvalues/s on this core)\n", ms,
            (long long)(R * K), (double)(R * K) / (ms * 1000.0));
        /* the two grids this trades between: the codebook's own level spacing against amax, and
         * the int8 grid's step 2/127 across the same span */
        double gap = 1e30, amaxlev = 0.0;
        for (int64_t i = 1; i < nlev / 2; ++i) gap = std::min(gap, (double)tab[(size_t)i] - (double)tab[(size_t)(i - 1)]);
        for (int64_t i = 0; i < nlev / 2; ++i) amaxlev = std::max(amaxlev, (double)tab[(size_t)i]);
        say("  the weight's error then: rel L2 %.4e, max %.4e = %.4f of its block's amax\n"
            "  (a uniform grid's bound is 0.5/127 = %.4f). The codebook's own smallest gap is\n"
            "  %.4f of amax and the int8 grid's step is %.4f, so int8 is %.1fx finer than the\n"
            "  grid it replaces\n",
            std::sqrt(esq) / std::sqrt(wsq), emax, eofamax, 0.5 / 127.0,
            gap / amaxlev, 2.0 / 127.0, (gap / amaxlev) / (2.0 / 127.0));
        out.conv_codes = R * K;
        out.conv_scales = R * (K / 128) * 2;
        /* the two 64-groups of a 128 block must share one scale: measure what that costs by
         * comparing against a per-64 grid, which is the form's own resolution */
        if (verbose) {
            double esq64 = 0.0;
            for (int64_t r = 0; r < std::min<int64_t>(R, 256); ++r)
                for (int64_t gg = 0; gg < K / G; ++gg) {
                    float amax = 0.0f;
                    for (int64_t j = gg * G; j < (gg + 1) * G; ++j)
                        amax = std::max(amax, std::fabs(w[(size_t)(r * K + j)]));
                    const float S = bf16r(amax > 0.0f ? amax / 127.0f : 1.0f);
                    for (int64_t j = gg * G; j < (gg + 1) * G; ++j) {
                        float c = std::round(w[(size_t)(r * K + j)] / S);
                        c = std::max(-127.0f, std::min(127.0f, c));
                        const double dd = (double)w[(size_t)(r * K + j)] - (double)c * (double)S;
                        esq64 += dd * dd;
                    }
                }
            double sq128 = 0.0;
            for (int64_t r = 0; r < std::min<int64_t>(R, 256); ++r)
                for (int64_t j = 0; j < K; ++j) {
                    const double dd = (double)w[(size_t)(r * K + j)] -
                                      (double)a.code[(size_t)(r * K + j)] *
                                      (double)bf16r(rad_bf16_to_f32(a.sbf[(size_t)(r * (K / 128) + j / 128)]));
                    sq128 += dd * dd;
                }
            say("    the group of 128 costs %.2fx the error of a group of 64 (%lld rows "
                "checked)\n", std::sqrt(sq128 / esq64), (long long)std::min<int64_t>(R, 256));
        }
    }

    /* the product, twice */
    say("  the product, %d fixed random activations (alternating normal and uniform):\n", draws);
    out.arm.seed = 0x9E3779B90000ull;
    out.arm.draw_stride = 4441;
    out.meas = measure(out.arm, draws, out.arm.seed);
    if (!g_quiet) {
        print_acc(label, out.meas.conv);
        print_acc("(reference) the true product rounded to bf16", out.meas.bf16ref);
    }
    out.ok = true;
    return out;
}

/* ================================================================== the module, over N experts
 * The production decode (core/runtime/gtconvert.h) driven over real experts, with the study's own
 * reconstruction of each projection as the reference. Everything asserted here is a number from the
 * table the module carries, not a copy of it in this program. */
struct ModuleTotals {
    int     experts = 0, projections = 0, refused = 0;
    int64_t bytes_checked = 0;
    double  worst_rel = 0.0, worst_wrel = 0.0;
    double  worst_remeasured = 0.0;   /* the same bytes, measured again through the module */
    /* what one projection of each shape cost the module, by form, in the module's own clock */
    GtConvertTally tally;
    int64_t ns_wall = 0;
    std::vector<std::string> refusals;
};

struct Proj {
    const RadFileEntry* e = nullptr;
    const RadEncoding*  enc = nullptr;
    bool                have_arm = false;
    Arms                arm;
    int64_t             codes = 0, scales = 0, scratch = 0;
    const GtCodec*      row = nullptr;
};

/* One projection through the module, against `ref` (the study's own image of the same bytes). */
bool module_one(const Proj& p, const std::vector<const void*>& pv, std::vector<uint8_t>& buf,
                ModuleTotals* tot, double* rel_out, double* wrel_out, std::string* err) {
    const int64_t R = p.e->shape[0], K = p.e->shape[1];
    GtConvIn in;
    in.enc = p.enc;
    in.rows = R;
    in.cols = K;
    in.plane = pv.data();
    GtConvOut out;
    out.codes = (int8_t*)buf.data();
    out.scales = (uint16_t*)(buf.data() + p.codes);
    out.scratch = p.scratch > 0 ? (void*)(buf.data() + p.codes + p.scales) : nullptr;
    GtConvStat st;
    std::string why;
    if (gt_convert_run(p.row, &in, &out, true, &st, &why) != RAD_OK) {
        *err = "gt_convert_run refused: " + why;
        return false;
    }
    if (std::memcmp(out.codes, p.arm.code.data(), (size_t)p.codes) != 0) {
        *err = "the module's codes are not the study's own reconstruction";
        return false;
    }
    if (std::memcmp(out.scales, p.arm.sbf.data(), (size_t)p.scales) != 0) {
        *err = "the module's bf16 scales are not the study's own reconstruction";
        return false;
    }
    /* The module's bytes are the study's bytes, so the study's measurement IS the module's. Measure
     * again from the module's own bytes anyway: if a future edit breaks the equality above, the
     * number this program prints and asserts must be the one the module produced. */
    if (rel_out) {
        Arms mine = p.arm;
        std::memcpy(mine.code.data(), out.codes, (size_t)p.codes);
        std::memcpy(mine.sbf.data(), out.scales, (size_t)p.scales);
        const Measure m = measure(mine, 2, mine.seed);
        *rel_out = m.conv.worst().rel_l2;
        if (wrel_out) *wrel_out = m.weight_rel_l2;
    }
    gt_convert_tally_add(&tot->tally, p.row, st);
    tot->bytes_checked += p.codes + p.scales;
    ++tot->projections;
    return true;
}

/* The experts a run is pointed at: "0,7,300" by default, the study's own picks. */
std::vector<int64_t> parse_list(const char* s, int64_t n_expert) {
    std::vector<int64_t> v;
    const char* p = s;
    while (p && *p) {
        char* end = nullptr;
        const long long x = std::strtoll(p, &end, 10);
        if (end == p) break;
        if (x >= 0 && x < n_expert) v.push_back((int64_t)x);
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

/* ================================================================== the refusals, by name */
/* Property 4 of the module, mechanically: every form it must not read has to come back with a name
 * and a reason, and the dtype alone must never select a decode. The trellis and the codebook cases
 * are built from this container's own encodings, so the tests are about the module and not about a
 * synthesised straw man. */
int refusal_tests(const RadFile& f, const RadFileEntry& gu, const RadFileEntry& dn) {
    int bad = 0;
    auto expect = [&bad](bool c, const char* what) {
        std::printf("    %s  %s\n", c ? "pass" : "FAIL", what);
        bad += c ? 0 : 1;
    };
    const GtCodec* row = nullptr;
    std::string why;
    std::printf("\n=== 7. the refusals, by name (the dtype cannot tell the forms apart)\n");

    /* ---- the dtype trap: an i8a8h-shaped plain int8 weight ------------------------------------ */
    {
        RadEncoding enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        const GtConvVerdict v = gt_convert_can(&enc, 1024, 2048, &row, &why);
        expect(v == GT_CONV_NATIVE, "int8 + bf16 1x128 affine is GT_CONV_NATIVE, never a form");
        expect(row == nullptr, "and it resolves to no row of the table");
        RadEncoding withz = enc;
        rad_enc_add_plane(&withz, "zero", RAD_I8, 1, 128);
        expect(gt_convert_can(&withz, 1024, 2048, &row, &why) == GT_CONV_NONE,
               "an int8 affine with a zero plane is GT_CONV_NONE (it is neither form)");
        expect(why.rfind("form affine: ", 0) == 0, "and the refusal starts with the form's name");
    }

    /* ---- the trellis ------------------------------------------------------------------------- */
    if (rad_enc_is(&f.encoding(gu), "trellis")) {
        const RadEncoding enc = f.encoding(gu);
        const int64_t R = gu.shape[0], K = gu.shape[1];
        expect(gt_convert_can(&enc, R, K, &row, &why) == GT_CONV_FORM,
               "the container's trellis gate_up is GT_CONV_FORM");
        RadEncoding rot = enc;
        rad_enc_copy_str(rot.transform, "fwht256");
        expect(gt_convert_can(&rot, R, K, &row, &why) == GT_CONV_NONE,
               "a trellis stored under another rotation is refused, not silently unrotated");
        expect(why.find("transform") != std::string::npos, "and the refusal names the transform");
        RadEncoding sharp = enc;
        sharp.plane[rad_enc_find(&sharp, "trellis")].block[0] = 2;
        expect(gt_convert_can(&sharp, R, K, &row, &why) == GT_CONV_NONE,
               "a run shorter than its own seam is refused, not decoded from the previous run");
        expect(why.find("seam") != std::string::npos, "and the refusal names the seam");
        RadEncoding notpow = enc;
        notpow.plane[rad_enc_find(&notpow, "trellis")].extent[0] = 1000;
        expect(gt_convert_can(&notpow, R, K, &row, &why) == GT_CONV_NONE,
               "a state count that is not a power of two is refused");
        expect(gt_convert_can(&enc, R, K - 1, &row, &why) == GT_CONV_NONE,
               "a K that is not a whole number of 128-groups is refused");
        expect(why.find("128") != std::string::npos, "and the refusal names the destination's group");
    } else {
        std::printf("    note  gate_up is not a trellis in this container: the trellis refusals are "
                    "not exercised\n");
    }

    /* ---- the codebook ------------------------------------------------------------------------ */
    if (rad_enc_is(&f.encoding(dn), "affine") && rad_enc_find(&f.encoding(dn), "table") >= 0) {
        const RadEncoding enc = f.encoding(dn);
        const int64_t R = dn.shape[0], K = dn.shape[1];
        expect(gt_convert_can(&enc, R, K, &row, &why) == GT_CONV_FORM,
               "the container's codebook down is GT_CONV_FORM");
        RadEncoding withmin = enc;
        rad_enc_add_plane(&withmin, "min", RAD_F32, 1, enc.plane[rad_enc_find(&enc, "scale")].block[1]);
        expect(gt_convert_can(&withmin, R, K, &row, &why) == GT_CONV_NONE,
               "a codebook with a minimum plane is refused, not decoded without it");
        expect(why.find("min") != std::string::npos, "and the refusal names that plane");
        RadEncoding vec = enc;
        rad_enc_add_table(&vec, "grid", RAD_I8, 256, 8);
        vec.plane[rad_enc_find(&vec, "codes")].block[1] = 8;
        expect(gt_convert_can(&vec, R, K, &row, &why) == GT_CONV_NONE,
               "a vector codebook is refused (a different form, a different row)");
        expect(why.find("codes") != std::string::npos || why.find("grid") != std::string::npos,
               "and the refusal names the plane that makes it not this form");
        RadEncoding withzero = enc;
        rad_enc_add_plane(&withzero, "zero", RAD_U4, 1, enc.plane[rad_enc_find(&enc, "scale")].block[1]);
        expect(gt_convert_can(&withzero, R, K, &row, &why) == GT_CONV_NONE,
               "the container's codebook plus a zero point is refused (it would drop the offset)");
        expect(why.find("zero") != std::string::npos, "and the refusal names that plane");
        RadEncoding lvl = enc;
        lvl.plane[rad_enc_find(&lvl, "table")].extent[1] = 32;
        expect(gt_convert_can(&lvl, R, K, &row, &why) == GT_CONV_NONE,
               "a table with more levels than the codes can index is refused");
    } else {
        std::printf("    note  down is not a codebook in this container: the codebook refusals are "
                    "not exercised\n");
    }

    /* ---- the sizes the study's slot arithmetic rests on --------------------------------------- */
    {
        const GtConvExpertLayout L = gt_convert_expert_layout(2560, 640, 2);
        expect(L.total == 4992000,
               "gt_convert_expert_layout(2560, 640, 2) is the 4,992,000-byte slot (4.76 MiB)");
        expect(L.bytes[0] == 1280 * 2560 && L.bytes[1] == 1280 * 20 * 2 &&
                   L.bytes[2] == 2560 * 640 && L.bytes[3] == 2560 * 5 * 2,
               "and its four parts are gate_up, gate_up's scales, down, down's scales");
        expect(L.scratch == 4 * 2560, "and one u32 a column is the widest working set it needs");
        const GtConvExpertLayout Z = gt_convert_expert_layout(2560, 641, 2);
        expect(Z.total == 0, "a width that is not a whole number of 128s lays out nothing");
    }
    return bad;
}

struct Cfg {
    const char* path = nullptr;
    int64_t layer = 0, expert = 0;
    const char* experts = "0,7,300";
    int threads = 1;
    int64_t slab_gib = 9;
    int draws = 8;
};

}  /* namespace */

/* ================================================================== the reader's host services
 * core/format/radfile.cpp logs through core/runtime's log and formats a byte count with
 * rad::humanb; this program has no engine, so those are stubbed here instead of linking one. */
namespace rad {

static Log g_level = Log::Warn;

void log_set_level(Log l) { g_level = l; }
Log  log_level() { return g_level; }
uint64_t log_last_line_ns() { return 0; }

void log_emit(Log l, const char* file, int line, const char* f, ...) {
    if ((int)l > (int)g_level) return;
    std::va_list ap;
    va_start(ap, f);
    std::fprintf(stderr, "[%s %s:%d] ", l == Log::Error ? "error" : "warn", file, line);
    std::vfprintf(stderr, f, ap);
    std::fputc('\n', stderr);
    va_end(ap);
}

std::string humanb(int64_t n) {
    static const char* u[] = { "B", "KiB", "MiB", "GiB", "TiB" };
    double v = (double)n;
    int i = 0;
    while ((v >= 1024.0 || v <= -1024.0) && i < 4) { v /= 1024.0; ++i; }
    char b[64];
    std::snprintf(b, sizeof b, "%.2f %s", v, u[i]);
    return std::string(b);
}

std::string fmt(const char* f, ...) {
    std::va_list ap;
    va_start(ap, f);
    char b[512];
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return std::string(b);
}

}  /* namespace rad */

int main(int argc, char** argv) {
#if defined(_OPENMP)
    omp_set_num_threads(1);
#endif
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--layer") && i + 1 < argc) cfg.layer = std::atoll(argv[++i]);
        else if (!std::strcmp(a, "--expert") && i + 1 < argc) cfg.expert = std::atoll(argv[++i]);
        else if (!std::strcmp(a, "--experts") && i + 1 < argc) cfg.experts = argv[++i];
        else if (!std::strcmp(a, "--draws") && i + 1 < argc) cfg.draws = (int)std::atoll(argv[++i]);
        else if (!std::strcmp(a, "--slab") && i + 1 < argc) cfg.slab_gib = std::atoll(argv[++i]);
        else if (!std::strcmp(a, "--threads") && i + 1 < argc) cfg.threads = (int)std::atoll(argv[++i]);
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) cfg.path = nullptr, i = argc;
        else cfg.path = a;
    }
    if (!cfg.path) {
        std::printf("usage: gt-convert <container.rad> [--layer N] [--expert N] [--draws N]"
                    " [--slab GIB] [--experts 0,7,300] [--threads N]\n");
        return 2;
    }

    RadFile f;
    if (f.open(cfg.path) != RAD_OK) {
        std::printf("gt-convert: cannot open %s\n", cfg.path);
        return 1;
    }

    char gu_name[128], dn_name[128];
    std::snprintf(gu_name, sizeof gu_name, "blk.%lld.ffn_gate_up_exps.%lld.weight",
                  (long long)cfg.layer, (long long)cfg.expert);
    std::snprintf(dn_name, sizeof dn_name, "blk.%lld.ffn_down_exps.%lld.weight",
                  (long long)cfg.layer, (long long)cfg.expert);
    const RadFileEntry* slots[2] = { f.find(gu_name), f.find(dn_name) };
    static const char* slot_name[2] = { "gate_up", "down" };

    std::printf("container  %s\n", cfg.path);
    std::printf("expert     layer %lld, expert %lld\n", (long long)cfg.layer,
                (long long)cfg.expert);
    if (!slots[0] || !slots[1]) {
        std::printf("gt-convert: no %s / %s in this container\n", gu_name, dn_name);
        return 1;
    }

    std::printf("\n=== 1. the two forms, as the container declares them\n");
    for (int s = 0; s < 2; ++s) {
        const RadFileEntry& e = *slots[s];
        const RadEncoding& enc = f.encoding(e);
        std::printf("\n  %-8s %s\n", slot_name[s], f.str(e.name));
        std::printf("    scheme=%-8s transform=%-8s shape=[%lld, %lld]  %s in %u planes\n",
                    enc.scheme, enc.transform, (long long)e.shape[0], (long long)e.shape[1],
                    humanb((int64_t)e.bytes).c_str(), e.n_planes);
        std::printf("    options: %s\n", f.str(e.options));
        for (int k = 0; k < enc.n_planes; ++k) {
            const RadEncPlane& p = enc.plane[k];
            std::printf("      [%d] %-12s %-5s %-6s block %lldx%lld  extent %lldx%lld  %s\n", k,
                        p.role, dtname(p.dtype), p.kind == RAD_PLANE_TABLE ? "table" : "tiled",
                        (long long)p.block[0], (long long)p.block[1], (long long)p.extent[0],
                        (long long)p.extent[1], humanb((int64_t)f.plane(e, k).bytes).c_str());
        }
    }

    SlotResult res[2];
    for (int s = 0; s < 2; ++s) {
        const RadFileEntry& e = *slots[s];
        const RadEncoding& enc = f.encoding(e);
        char label[128];
        std::snprintf(label, sizeof label, "%s %s vs its int8 conversion", slot_name[s], enc.scheme);
        std::printf("\n=== 2.%c %s: %s\n", s == 0 ? 'a' : 'b', slot_name[s], enc.scheme);
        if (rad_enc_is(&enc, "trellis"))
            res[s] = analyse_trellis(f, e, enc, label, cfg.draws, true);
        else if (rad_enc_is(&enc, "affine") && plane_of(f, e, "table").e)
            res[s] = analyse_codebook(f, e, enc, label, cfg.draws, true);
        else {
            std::string w2;
            const GtCodec* r2 = nullptr;
            const GtConvVerdict v2 = gt_convert_can(&enc, e.shape[0], e.shape[1], &r2, &w2);
            std::printf("  %s\n", v2 == GT_CONV_NATIVE
                                    ? "this encoding is already the destination image (int8 codes "
                                      "with one bf16 scale a 128 columns): nothing to convert"
                                    : w2.c_str());
        }
        if (!res[s].ok && res[s].form[0] == 'n')
            std::printf("  no route: this program analyses a computed trellis or a codebook\n");
    }

    std::printf("\n=== 3. the verdict, from the numbers above\n");
    for (int s = 0; s < 2; ++s) {
        if (!res[s].ok) continue;
        const Stat w = res[s].meas.conv.worst();
        std::printf("  %-8s %-9s codes identical %s, product rel L2 %.2e (worst %.2e), "
                    "max|d|/max|y| %.2e, weight rel L2 %.2e\n", slot_name[s], res[s].form,
                    res[s].code_identical > 0.999 ? "100%" : "no", res[s].meas.conv.mean().rel_l2,
                    w.rel_l2, w.max_rel, res[s].meas.weight_rel_l2);
    }

    /* ---------------------------------------------------------------- would the row take it? */
    std::printf("\n=== 4. would r2d_moe_gemm_q_i8 accept the converted operand?\n");
    std::printf("  (its launcher's refusals, from libr2d/r2d_moe_i8.hip and docs/GPU-TAIL.md, checked\n"
                "   against the two slots of this expert)\n");
    {
        bool ok = true;
        /* A slot is servable if it is already the destination image, or if one of the two forms
         * decodes into it. "Neither" is the refusal this section is about. */
        const bool servable = (res[0].ok && res[1].ok) ||
                              (gt_convert_can(&f.encoding(*slots[0]), slots[0]->shape[0],
                                              slots[0]->shape[1], nullptr, nullptr) ==
                                   GT_CONV_NATIVE &&
                               gt_convert_can(&f.encoding(*slots[1]), slots[1]->shape[0],
                                              slots[1]->shape[1], nullptr, nullptr) ==
                                   GT_CONV_NATIVE);
        auto chk = [&ok](bool c, const char* what) {
            std::printf("    %s  %s\n", c ? "pass" : "REFUSED", what);
            ok = ok && c;
        };
        std::printf("    gate_up  N=%lld K=%lld    down  N=%lld K=%lld    parts=2 (a silu gate)\n",
                    (long long)slots[0]->shape[0], (long long)slots[0]->shape[1],
                    (long long)slots[1]->shape[0], (long long)slots[1]->shape[1]);
        chk(servable, "both slots are one of the two convertible forms, or already the "
                      "destination's");
        chk(slots[0]->shape[1] % 128 == 0 && slots[1]->shape[1] % 128 == 0,
            "K is a whole number of 128-groups in both slots (the int8 row's `group`)");
        chk(slots[0]->shape[0] % 2 == 0, "N_q % parts == 0 (gate_up is one weight of `parts`=2)");
        chk(res[0].form[0] && res[1].form[0], "each slot yields int8 codes and bf16 scales");
        chk(res[0].form[0] && std::strcmp(res[0].form, "trellis") == 0
                ? res[0].code_identical > 0.999
                : true,
            "gate_up: the codes are the trellis's own integers, unmoved");
        std::printf("    %s  a_order: the row serves `sorted` only; the tail gathers its own rows "
                    "(unchanged)\n", "note");
        std::printf("    ==> %s\n", ok ? "the existing row serves the converted slab as it stands"
                                          : "the converted slab is NOT the row's operand");
    }

    /* ---------------------------------------------------------------- would the row take it? */
    std::printf("\n=== 5. what it costs: slab capacity and the conversion's bytes\n");
    {
        const RadFile::ExpertGroup* g = f.group_for_layer((int32_t)cfg.layer);
        const int64_t native = g ? (int64_t)g->stride : (int64_t)(slots[0]->bytes + slots[1]->bytes);
        const int64_t a = 256;                                    /* gputail's slot alignment */
        int64_t conv = 0;
        for (int s = 0; s < 2; ++s) conv += align_up(res[s].conv_codes, a) + align_up(res[s].conv_scales, a);
        if (conv == 0) {
            std::printf("  neither projection is one of the two forms, so there is no converted "
                        "image to size:\n  this container's routed experts are already the "
                        "destination's\n");
            goto slab_done;
        }
        std::printf("  one expert as the container stores it (its directory's stride): %s\n",
                    humanb(native).c_str());
        std::printf("  one expert converted to int8 IQ8R (256-aligned, as gputail's slot lays it):\n");
        for (int s = 0; s < 2; ++s)
            std::printf("    %-8s codes %s + scales %s\n", slot_name[s],
                        humanb(align_up(res[s].conv_codes, a)).c_str(),
                        humanb(align_up(res[s].conv_scales, a)).c_str());
        std::printf("    = %s  (x%.3f the bytes)\n", humanb(conv).c_str(),
                    (double)conv / (double)native);
        const int64_t budget = cfg.slab_gib * 1024 * 1024 * 1024;
        const int64_t n_native = budget / native, n_conv = budget / conv;
        std::printf("  a %lld GiB slab: %lld experts natively, %lld converted (%.1f%%), i.e. %.1f\n"
                    "  against %.1f per layer over this model's 48 routed layers of %lld experts\n",
                    (long long)cfg.slab_gib, (long long)n_native, (long long)n_conv,
                    100.0 * (double)n_conv / (double)n_native, (double)n_native / 48.0,
                    (double)n_conv / 48.0, (long long)512);
        const int64_t rd = (int64_t)slots[0]->bytes + (int64_t)slots[1]->bytes;
        /* the half routes: what ONE kernel buys, if only one ever lands */
        const int64_t gu_conv = align_up(res[0].conv_codes, a) + align_up(res[0].conv_scales, a);
        const int64_t dn_conv = align_up(res[1].conv_codes, a) + align_up(res[1].conv_scales, a);
        const int64_t gu_nat = (int64_t)slots[0]->bytes, dn_nat = (int64_t)slots[1]->bytes;
        std::printf("  the half routes, i.e. what one kernel alone buys:\n");
        std::printf("    land the codebook kernel, convert gate_up only -> %s an expert, %lld in the\n"
                    "      slab (%.1f%%)\n", humanb(gu_conv + dn_nat).c_str(),
                    (long long)(budget / (gu_conv + dn_nat)),
                    100.0 * (double)(budget / (gu_conv + dn_nat)) / (double)n_native);
        std::printf("    land the trellis  kernel, convert down only    -> %s an expert, %lld in the\n"
                    "      slab (%.1f%%)\n", humanb(gu_nat + dn_conv).c_str(),
                    (long long)(budget / (gu_nat + dn_conv)),
                    100.0 * (double)(budget / (gu_nat + dn_conv)) / (double)n_native);
        std::printf("  the pass itself, once at load, for the %lld experts that fit:\n",
                    (long long)n_conv);
        std::printf("    reads %s (the container's own planes), writes %s (the slab's image)\n",
                    humanb(rd * n_conv).c_str(), humanb(conv * n_conv).c_str());
    }
slab_done:;

    /* ---------------------------------------------------------------- the module */
    std::printf("\n=== 6. the module (core/runtime/gtconvert), driven over real experts\n");
    int bad = 0;
    {
        /* the encoding objects themselves (the reader hands back references into its index) */
        const RadEncoding encs[2] = { f.encoding(*slots[0]), f.encoding(*slots[1]) };
        const GtCodec* rows[2] = { nullptr, nullptr };
        std::string why[2];
        GtConvVerdict v[2];
        for (int s = 0; s < 2; ++s)
            v[s] = gt_convert_can(&encs[s], slots[s]->shape[0], slots[s]->shape[1], &rows[s], &why[s]);
        for (int s = 0; s < 2; ++s) {
            const char* vn = v[s] == GT_CONV_FORM     ? "GT_CONV_FORM"
                             : v[s] == GT_CONV_NATIVE ? "GT_CONV_NATIVE"
                                                      : "GT_CONV_NONE";
            std::printf("  %-8s can: %s%s%s\n", slot_name[s], vn, rows[s] ? " -> row " : "",
                        rows[s] ? rows[s]->form : "");
            if (rows[s])
                std::printf("           bound: %s\n           (product rel L2 %.2e mean, %.2e worst,"
                            " %s)\n", rows[s]->bound.what, rows[s]->bound.rel_l2_mean,
                            rows[s]->bound.rel_l2_worst,
                            rows[s]->bound.codes_move ? "codes moved unchanged" : "codes re-quantised");
            else if (v[s] == GT_CONV_NATIVE)
                std::printf("           nothing to convert: these bytes are the kernel's operand "
                            "already\n");
            else
                std::printf("           refusal: %s\n", why[s].c_str());
        }
        if (v[0] != GT_CONV_FORM && v[1] != GT_CONV_FORM) {
            std::printf("\n  this container's routed experts are already the destination image (or\n"
                        "  have no decode); there is nothing for the module to convert. Section 7\n"
                        "  still checks its refusals, which is where a misread would be caught.\n");
        } else {
            ModuleTotals tot;
            const RadFile::ExpertGroup* grp = f.group_for_layer((int32_t)cfg.layer);
            const int64_t n_expert = grp ? (int64_t)grp->n_expert : 512;
            const std::vector<int64_t> experts = parse_list(cfg.experts, n_expert);
            std::printf("\n  driving gtconvert_run over %zu expert(s) of each form (%s), %d draws\n",
                        experts.size(), cfg.experts, cfg.draws);
            /* One staging buffer a projection, sized once from the shape -- which is what the tail
             * does, and what makes "no per-expert allocation" a property rather than a hope. */
            Proj proj[2];
            std::vector<uint8_t> buf[2];
            std::vector<const void*> pv[2];
            for (int s = 0; s < 2; ++s) {
                proj[s].e = slots[s];
                proj[s].enc = &encs[s];
                proj[s].row = rows[s];
                gt_convert_projection_bytes(slots[s]->shape[0], slots[s]->shape[1],
                                            &proj[s].codes, &proj[s].scales);
                /* One buffer a projection, sized once from the shape and the *widest* working set
                 * any row can need at this K (the trellis keeps one u32 a column), which is exactly
                 * what gt_convert_expert_layout's `scratch` is a bound for. */
                proj[s].scratch = 4 * slots[s]->shape[1];
                buf[s].assign((size_t)(proj[s].codes + proj[s].scales + proj[s].scratch), 0);
                pv[s].assign((size_t)encs[s].n_planes, nullptr);
            }
            const auto w0 = std::chrono::steady_clock::now();
            for (int64_t ex : experts) {
                g_quiet = !(ex == cfg.expert && cfg.layer == 0);
                /* the study's own analysis of this expert, which is the reference image */
                SlotResult r[2];
                for (int s = 0; s < 2; ++s) {
                    char nm[128];
                    std::snprintf(nm, sizeof nm, "blk.%lld.ffn_%s_exps.%lld.weight",
                                  (long long)cfg.layer, s ? "down" : "gate_up", (long long)ex);
                    const RadFileEntry* e = f.find(nm);
                    if (!e) continue;
                    const RadEncoding& en = f.encoding(*e);
                    proj[s].e = e;
                    proj[s].enc = &en;
                    gt_convert_projection_bytes(e->shape[0], e->shape[1], &proj[s].codes,
                                                &proj[s].scales);
                    for (int k = 0; k < en.n_planes; ++k) pv[s][(size_t)k] = f.data(f.plane(*e, k));
                    r[s] = rad_enc_is(&en, "trellis")
                               ? analyse_trellis(f, *e, en, slot_name[s], cfg.draws, false)
                               : analyse_codebook(f, *e, en, slot_name[s], cfg.draws, false);
                    /* the row for THIS entry's encoding, not the one layer 0's expert resolved */
                    std::string w2;
                    const GtCodec* this_row = nullptr;
                    const GtConvVerdict vv = gt_convert_can(&en, e->shape[0], e->shape[1],
                                                            &this_row, &w2);
                    if (vv != GT_CONV_FORM) {
                        std::printf("  FAIL expert %lld %s: can() refused: %s\n", (long long)ex,
                                    slot_name[s], w2.c_str());
                        ++bad;
                        continue;
                    }
                    proj[s].row = this_row;
                    const int64_t need = gt_convert_scratch(this_row, e->shape[0], e->shape[1]);
                    if (proj[s].codes + proj[s].scales + need >
                        (int64_t)buf[s].size()) {
                        std::printf("  FAIL expert %lld %s: the module needs %lld bytes and the "
                                    "buffer holds %zu\n", (long long)ex, slot_name[s],
                                    (long long)(proj[s].codes + proj[s].scales + need),
                                    buf[s].size());
                        ++bad;
                        continue;
                    }
                    proj[s].arm = r[s].arm;
                    if (!r[s].ok) {
                        std::printf("  FAIL expert %lld %s: nothing to compare with\n",
                                    (long long)ex, slot_name[s]);
                        ++bad;
                        continue;
                    }
                    double rel = 0.0, wrel = 0.0;
                    std::string err;
                    if (!module_one(proj[s], pv[s], buf[s], &tot, &rel, &wrel, &err)) {
                        std::printf("  FAIL expert %lld %s: %s\n", (long long)ex, slot_name[s],
                                    err.c_str());
                        ++bad;
                        continue;
                    }
                    /* The bytes above are the reference's, so the study's own measurement of them
                     * IS the module's; that is what is asserted, and it is stated in the same
                     * units as the table's bound. `rel`/`wrel` (a re-measurement from the module's
                     * bytes, reported below) is the safety net. */
                    const double bound = this_row->bound.rel_l2_worst;
                    const double wbound = this_row->bound.weight_rel_l2;
                    const double measured = r[s].meas.conv.worst().rel_l2;
                    const double wmeasured = r[s].meas.weight_rel_l2;
                    tot.worst_remeasured = std::max(tot.worst_remeasured, rel);
                    tot.worst_rel = std::max(tot.worst_rel, measured);
                    tot.worst_wrel = std::max(tot.worst_wrel, wmeasured);
                    if (!(measured <= bound)) {
                        std::printf("  FAIL expert %lld %s: product rel L2 %.3e exceeds the %s "
                                    "row's bound %.3e\n", (long long)ex, slot_name[s], measured,
                                    this_row->form, bound);
                        ++bad;
                    }
                    if (wbound > 0.0 && !(wmeasured <= wbound)) {
                        std::printf("  FAIL expert %lld %s: weight rel L2 %.3e exceeds the %s "
                                    "row's bound %.3e\n", (long long)ex, slot_name[s], wmeasured,
                                    this_row->form, wbound);
                        ++bad;
                    }
                    std::printf("    expert %3lld %-8s %-9s bytes identical to the reference, "
                                "product rel L2 %.3e (bound %.3e), weight %.3e (bound %.3e)\n",
                                (long long)ex, slot_name[s], this_row->form, measured, bound,
                                wmeasured, wbound);
                }
                gt_convert_tally_expert(&tot.tally);
                ++tot.experts;
            }
            g_quiet = false;
            const auto w1 = std::chrono::steady_clock::now();
            tot.ns_wall = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(w1 - w0).count();

            std::printf("\n  %d expert(s), %d projection(s) through the module, %s checked\n",
                        tot.experts, tot.projections,
                        gt_convert_bytes(tot.bytes_checked).c_str());
            std::printf("  the module's own clock: %s\n", gt_convert_tally_line(&tot.tally).c_str());

            /* ---- what the pass costs when the load can use the machine ----------------------- *
             * gt_convert_run allocates nothing and keeps no state, so K experts can be decoded in
             * parallel with K staging buffers -- one a thread. The same item set is decoded once
             * single-threaded and then `rounds` times across T threads, so the speedup is measured
             * against the same work rather than against a rate measured elsewhere. */
            double par_speedup = 0.0;
            if (cfg.threads > 1) {
                const int T = std::min<int>(cfg.threads, 64);
                const int64_t want = std::max<int64_t>(4 * T, 16);
                const int64_t maxex = std::min<int64_t>(n_expert, want);
                std::vector<Proj> items;
                std::vector<std::vector<const void*>> item_pv;
                for (int64_t ex = 0; ex < maxex; ++ex) {
                    for (int sl = 0; sl < 2; ++sl) {
                        char nm[128];
                        std::snprintf(nm, sizeof nm, "blk.%lld.ffn_%s_exps.%lld.weight",
                                      (long long)cfg.layer, sl ? "down" : "gate_up",
                                      (long long)ex);
                        const RadFileEntry* e = f.find(nm);
                        if (!e) continue;
                        const RadEncoding& en = f.encoding(*e);
                        std::string w2;
                        const GtCodec* row2 = nullptr;
                        if (gt_convert_can(&en, e->shape[0], e->shape[1], &row2, &w2) !=
                            GT_CONV_FORM)
                            continue;
                        Proj q;
                        q.e = e;
                        q.enc = &en;
                        q.row = row2;
                        gt_convert_projection_bytes(e->shape[0], e->shape[1], &q.codes, &q.scales);
                        q.scratch = gt_convert_scratch(row2, e->shape[0], e->shape[1]);
                        items.push_back(q);
                        std::vector<const void*> pv1((size_t)en.n_planes, nullptr);
                        for (int k = 0; k < en.n_planes; ++k) pv1[(size_t)k] = f.data(f.plane(*e, k));
                        item_pv.push_back(pv1);
                    }
                }
                int64_t need = 0, nvals = 0;
                for (const Proj& q : items) {
                    need = std::max(need, q.codes + q.scales + q.scratch);
                    nvals += (int64_t)q.e->shape[0] * q.e->shape[1];
                }
                std::vector<std::vector<uint8_t>> tbuf((size_t)T);
                for (int t = 0; t < T; ++t) tbuf[(size_t)t].assign((size_t)need, 0);
                auto run_one = [&](int t, size_t it) {
                    GtConvIn in;
                    in.enc = items[it].enc;
                    in.rows = items[it].e->shape[0];
                    in.cols = items[it].e->shape[1];
                    in.plane = item_pv[it].data();
                    GtConvOut out;
                    out.codes = (int8_t*)tbuf[(size_t)t].data();
                    out.scales = (uint16_t*)(tbuf[(size_t)t].data() + items[it].codes);
                    out.scratch = items[it].scratch > 0
                                      ? (void*)(tbuf[(size_t)t].data() + items[it].codes +
                                                items[it].scales)
                                      : nullptr;
                    std::string w2;
                    gt_convert_run(items[it].row, &in, &out, false, nullptr, &w2);
                };
                const auto s0 = std::chrono::steady_clock::now();
                for (size_t it = 0; it < items.size(); ++it) run_one(0, it);
                const auto s1 = std::chrono::steady_clock::now();
                const double wall1 = std::chrono::duration<double>(s1 - s0).count();
                const int rounds = 3;
                const auto p0 = std::chrono::steady_clock::now();
                std::vector<std::thread> pool;
                pool.reserve((size_t)T);
                for (int t = 0; t < T; ++t)
                    pool.emplace_back([&, t] {
                        for (int r = 0; r < rounds; ++r)
                            for (size_t it = (size_t)t; it < items.size(); it += (size_t)T)
                                run_one(t, it);
                    });
                for (auto& th : pool) th.join();
                const auto p1 = std::chrono::steady_clock::now();
                const double wallT = std::chrono::duration<double>(p1 - p0).count();
                const double rate1 = (double)nvals / wall1 / 1e9;
                const double rateT = (double)nvals * (double)rounds / wallT / 1e9;
                par_speedup = rate1 > 0.0 ? rateT / rate1 : 0.0;
                std::printf("  %zu projection(s) of %lld expert(s): %.2f Gvalues/s on one thread"
                            " (%.2f s), %.2f Gvalues/s on %d threads (%.2f s a round) = %.2fx\n",
                            items.size(), (long long)maxex, rate1, wall1, rateT, T, wallT / rounds,
                            par_speedup);
            }

            /* The slab, from the rates just measured. The per-form rate is a rate over values, so
             * it is shape-independent and can be combined with the model's own census of forms. */
            int64_t n_gu_t = 0, n_gu_c = 0, n_dn_t = 0, n_dn_c = 0;
            for (int l = 0; l < 256; ++l) {
                const RadFile::ExpertGroup* g = f.group_for_layer(l);
                if (!g) continue;
                for (int s = 0; s < 2; ++s) {
                    char nm[128];
                    std::snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.0.weight", l,
                                  s ? "down" : "gate_up");
                    const RadFileEntry* e = f.find(nm);
                    if (!e) continue;
                    const RadEncoding& en = f.encoding(*e);
                    const GtCodec* row2 = nullptr;
                    std::string w2;
                    const bool form = gt_convert_can(&en, e->shape[0], e->shape[1], &row2, &w2) ==
                                      GT_CONV_FORM;
                    if (!form) continue;
                    const bool trellis = std::strcmp(row2->form, "trellis") == 0;
                    if (s == 0) (trellis ? n_gu_t : n_gu_c) += 1;
                    else (trellis ? n_dn_t : n_dn_c) += 1;
                }
            }
            const int64_t layers = n_gu_t + n_gu_c;
            if (layers > 0) {
                const int64_t Vgu = (int64_t)slots[0]->shape[0] * slots[0]->shape[1];
                const int64_t Vdn = (int64_t)slots[1]->shape[0] * slots[1]->shape[1];
                const int64_t slab_experts = 1935;   /* what a 9 GiB slab holds at 4.76 MiB */
                double per_expert_ns = 0.0;
                bool have_all = true;
                for (int i = 0; i < 2; ++i) {
                    int n = 0;
                    const GtCodec* const* table = gt_convert_codecs(&n);
                    int idx = -1;
                    for (int k = 0; k < n; ++k)
                        if (std::strcmp(table[k]->form, i ? "codebook" : "trellis") == 0) idx = k;
                    if (idx < 0) { have_all = false; continue; }
                    const double rate = tot.tally.form_ns[idx]
                                            ? (double)tot.tally.form_values[idx] /
                                                  (double)tot.tally.form_ns[idx]
                                            : 0.0;   /* values/ns = Gvalues/s */
                    if (rate <= 0.0) { have_all = false; continue; }
                    const double f_gu = i ? (double)n_gu_c / (double)layers
                                          : (double)n_gu_t / (double)layers;
                    const double f_dn = i ? (double)n_dn_c / (double)layers
                                          : (double)n_dn_t / (double)layers;
                    per_expert_ns += (f_gu * (double)Vgu + f_dn * (double)Vdn) / rate;
                }
                std::printf("  the model's census: gate_up %lld trellis / %lld codebook, down %lld / "
                            "%lld over %lld routed layer(s)\n", (long long)n_gu_t,
                            (long long)n_gu_c, (long long)n_dn_t, (long long)n_dn_c,
                            (long long)layers);
                if (have_all) {
                    std::printf("  ==> one expert (%.1f Mvalues) costs the decode %.2f ms at the "
                                "rates above,\n      so a 9 GiB slab's %lld converted experts "
                                "(4.76 MiB each) cost %.1f s on one core",
                                (double)(Vgu + Vdn) / 1e6, per_expert_ns / 1e6,
                                (long long)slab_experts, per_expert_ns * (double)slab_experts / 1e9);
                    if (par_speedup > 0.0)
                        std::printf(", %.1f s on %d threads at the %.2fx measured above",
                                    per_expert_ns * (double)slab_experts / 1e9 / par_speedup,
                                    cfg.threads, par_speedup);
                    std::printf("\n");
                }
            }
            if (tot.worst_rel > 0.0)
                std::printf("  the worst product rel L2 measured through the module: %.3e "
                            "(re-measured from the module's own bytes: %.3e); worst weight rel L2: "
                            "%.3e\n", tot.worst_rel, tot.worst_remeasured, tot.worst_wrel);
        }
    }

    bad += refusal_tests(f, *slots[0], *slots[1]);

    std::printf("\n%s\n", bad ? "gt-convert: FAILED -- the module did not match the study" : "");
    return bad ? 1 : 0;
}
