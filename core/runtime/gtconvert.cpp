/* gtconvert.cpp -- the two decodes and the table that names them. gtconvert.h is the argument;
 * this file is the arithmetic.
 *
 * ---- what a decode is, in one paragraph ---------------------------------------------------------
 *
 * The destination is int8 codes with one bf16 scale a 128 columns of K. A form whose values are
 * already integers times a per-(row, 128) scale is a *decode*: walk the form's state machine (or
 * index its codebook), write the values as int8, write bf16(row scale x block scale). A form whose
 * values lie on a grid that cannot be put on int8's by any single factor is a *re-quantisation*:
 * compute the value, take the block's amax, write bf16(amax/127), write rint(value / that). Both
 * are one pass, host-side, into the caller's bytes. Neither allocates, neither logs, neither
 * touches a device -- and neither undoes the form's rotation (gtconvert.h, A2).
 *
 * ---- what this file must never grow ------------------------------------------------------------
 *
 * A branch on the container. The two rows below are the two forms this tree has measured; a third
 * form is a third row with its own check/scratch/decode, and the *only* thing that may be shared is
 * the code in `can`/`run`/`tally`, which knows nothing about either row. If a decode ever needs to
 * ask "am I the trellis?" the row is wrong.
 */
#include "gtconvert.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "rad_plugin.h"   /* the dtype-generic reads and the bf16 rounding, as the ABI defines them */

namespace rad {
namespace {

/* The bits of a bf16 scale, and the f32 value back: the one rounding both rows do. */
inline float bf16_round(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

bool role_in(const char* const* list, int n, const char* v) {
    for (int i = 0; i < n && list[i]; ++i)
        if (std::strcmp(list[i], v) == 0) return true;
    return false;
}

bool dtype_ok(const GtPlaneReq& q, uint32_t dt) {
    switch (q.cls) {
        case GT_DT_EXACT:
            return (q.dtypes[0] && q.dtypes[0] == dt) || (q.dtypes[1] && q.dtypes[1] == dt);
        case GT_DT_PACKED_UINT: {
            int sgn = 0;
            return rad_dtype_packed_int(dt, &sgn) > 0 && sgn == 0;
        }
        case GT_DT_FLOAT:
            return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16 || dt == RAD_F8E4M3 ||
                   dt == RAD_F8E5M2 || dt == RAD_E8M0;
    }
    return false;
}

const char* dt_or_unknown(uint32_t dt) {
    const char* n = rad_dtype_name(dt);
    return n && n[0] ? n : "?";
}

/* A refusal's first line: every message this unit produces starts with the form, because the caller
 * logs it verbatim and a reader must be able to grep the form's name. */
std::string form_msg(const char* scheme, const char* fmt, ...) {
    char b[512];
    std::snprintf(b, sizeof b, "form %s: ", scheme && scheme[0] ? scheme : "(none)");
    const size_t at = std::strlen(b);
    std::va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(b + at, sizeof b - at, fmt, ap);
    va_end(ap);
    return std::string(b);
}

/* ================================================================== the trellis */
/* (abi/rad_quant.h's "trellis" scheme; lq_grid.h's state machine.) A row's value at column j is
 * trellis[state] times its row's scale times its 128-column block's, with the state shifted down the
 * rows of a column. `trellis` is an i8 plane, so the value at scale 1 IS the int8 code: this decode
 * moves no code at all and rounds exactly one number per (row, 128) to bf16 (A5, A2). */
struct Trellis {
    int64_t rows = 0, cols = 0;
    int64_t L = 0, bits = 0, run = 0, seam = 0, nb = 0;
    int     ic = -1, isc = -1, icf = -1, it = -1;
    int64_t crow = 0;
};

bool trellis_of(const RadEncoding* enc, int64_t rows, int64_t cols, Trellis* t) {
    Trellis x;
    x.rows = rows;
    x.cols = cols;
    x.ic  = rad_enc_find(enc, "codes");
    x.isc = rad_enc_find(enc, "scale");
    x.icf = rad_enc_find(enc, "scale.col");
    x.it  = rad_enc_find(enc, "trellis");
    if (x.ic < 0 || x.isc < 0 || x.icf < 0 || x.it < 0) return false;
    x.bits = rad_dtype_bits(enc->plane[x.ic].dtype);
    x.nb = cols / kGtGroup;
    x.crow = rad_enc_row_bytes(enc->plane[x.ic].dtype, cols);
    /* the table's own extent is the state count: 2^L, and L is what the seam is counted in (A4) */
    const int64_t nstates = enc->plane[x.it].extent[0];
    x.L = 0;
    while (x.L < 31 && ((int64_t)1 << x.L) < nstates) ++x.L;
    if (x.L >= 31 || ((int64_t)1 << x.L) != nstates || x.bits <= 0) return false;
    x.run = enc->plane[x.it].block[0];
    x.seam = (x.L + x.bits - 1) / x.bits;
    *t = x;
    return true;
}

/* The form's own geometry: a run must hold its own seam, or the tail-biting seed would read codes
 * from the previous run and the decode would be garbage that looks like a decode. */
bool check_trellis(const GtCodec* row, const RadEncoding* enc, int64_t rows, int64_t cols,
                   std::string* why) {
    (void)row;
    Trellis t;
    if (!trellis_of(enc, rows, cols, &t)) {
        if (why) *why = form_msg(enc->scheme, "its state count is not a power of two, so there is no "
                                              "L to count a seam in");
        return false;
    }
    /* A REFINED TRELLIS IS NOT THIS ROW'S FORM. libquant stores `tcq_rb` -- the refinement ratio --
     * in this plane's block[1] (libquant/lq_grid.cpp), and its own decode applies it as
     * `B * rint(lut * ratio)`. A decode that read block[0] and ignored block[1] would write
     * plausible codes that are not the weight's: exactly the failure property 4 exists to prevent.
     * Every container in service has it at 0, so this names a form rather than refusing a model. */
    const int64_t rb = enc->plane[t.it].block[1];
    if (rb != 0) {
        if (why)
            *why = form_msg(enc->scheme, "its trellis carries a refinement ratio of %lld (block[1] "
                                         "of the table plane) that this decode does not apply",
                            (long long)rb);
        return false;
    }
    if (t.run <= 0 || t.run < t.seam) {
        if (why)
            *why = form_msg(enc->scheme, "a run of %lld rows cannot hold its own seam of %lld codes",
                            (long long)t.run, (long long)t.seam);
        return false;
    }
    const int64_t last = rows % t.run;
    if (last > 0 && last < t.seam) {
        if (why)
            *why = form_msg(enc->scheme, "the last run is %lld rows, shorter than the seam of %lld",
                            (long long)last, (long long)t.seam);
        return false;
    }
    return true;
}

int64_t scratch_trellis(int64_t rows, int64_t cols) {
    (void)rows;
    return cols * (int64_t)sizeof(uint32_t);   /* one state a column, A4 */
}

int decode_trellis(const GtCodec* row, const GtConvIn* in, const GtConvOut* out, bool audit,
                   GtConvStat* st) {
    (void)row;
    Trellis t;
    if (!trellis_of(in->enc, in->rows, in->cols, &t)) return RAD_E_INVAL;
    if (!out->scratch) return RAD_E_SCRATCH;

    const uint8_t* codes = (const uint8_t*)in->plane[t.ic];
    const float*   sc    = (const float*)in->plane[t.isc];   /* A f32 a row: GT_DT_EXACT */
    const float*   cf    = (const float*)in->plane[t.icf];   /* A f32 a 128-column block */
    const int8_t*  tab   = (const int8_t*)in->plane[t.it];
    uint32_t*      state = (uint32_t*)out->scratch;

    const int      bits = (int)t.bits;
    const uint32_t mask = (uint32_t)(((uint64_t)1 << t.L) - 1u);
    const int64_t  nstates = (int64_t)1 << t.L;
    const int64_t  cols = t.cols, run = t.run, seam = t.seam, nb = t.nb;
    double maxrel = 0.0;

    const int64_t nruns = (t.rows + run - 1) / run;
    for (int64_t ri = 0; ri < nruns; ++ri) {
        const int64_t r0 = ri * run, r1 = std::min(r0 + run, t.rows);
        std::memset(state, 0, (size_t)cols * sizeof(uint32_t));
        /* tail-biting: the state before a run's first row is the one its last `seam` codes make */
        for (int64_t q = r1 - seam; q < r1; ++q) {
            const uint8_t* cr = codes + q * t.crow;
            for (int64_t j = 0; j < cols; ++j)
                state[j] = ((state[j] << bits) | rad_load_bits(cr, bits, j)) & mask;
        }
        for (int64_t q = r0; q < r1; ++q) {
            const uint8_t* cr = codes + q * t.crow;
            int8_t* o = out->codes + q * cols;
            if (bits == 4) {
                /* The width every trellis in service is packed at: two codes a byte, one load for
                 * both. The generic path below is the same walk a code at a time. */
                for (int64_t j = 0; j < cols; j += 2) {
                    const uint8_t b = cr[j >> 1];
                    const uint32_t s0 = ((state[j] << 4) | (uint32_t)(b & 15u)) & mask;
                    state[j] = s0;
                    o[j] = tab[s0];
                    const uint32_t s1 = ((state[j + 1] << 4) | (uint32_t)(b >> 4)) & mask;
                    state[j + 1] = s1;
                    o[j + 1] = tab[s1];
                }
            } else {
                for (int64_t j = 0; j < cols; ++j) {
                    const uint32_t s = ((state[j] << bits) | rad_load_bits(cr, bits, j)) & mask;
                    state[j] = s;
                    o[j] = tab[s];
                }
            }
            uint16_t* so = out->scales + q * nb;
            const float sr = sc[q];
            for (int64_t jb = 0; jb < nb; ++jb) {
                const float v = sr * cf[jb];
                const uint16_t h = rad_f32_to_bf16(v);
                so[jb] = h;
                if (audit) {
                    const double d = std::fabs((double)rad_bf16_to_f32(h) - (double)v);
                    const double r = std::fabs((double)v);
                    const double e = r > 0.0 ? d / r : 0.0;
                    if (e > maxrel) maxrel = e;
                }
            }
        }
    }
    /* A decode writes table values and nothing else, so it cannot saturate (A5); the largest
     * magnitude it can write is the table's own, which is cheaper to take once than to track a value
     * at a time. */
    int tmax = 0;
    for (int64_t i = 0; i < nstates; ++i) {
        const int v = tab[i] < 0 ? -(int)tab[i] : (int)tab[i];
        if (v > tmax) tmax = v;
    }
    if (tmax > st->max_abs_code) st->max_abs_code = tmax;
    if (audit && maxrel > st->max_rel_err) st->max_rel_err = maxrel;
    return RAD_OK;
}

/* ================================================================== the codebook */
/* (the "affine" scheme with a scalar `table`: u4 codes through a codebook, a scale a (row, group),
 * one fixed f32 for the tensor.) The levels are not on any int8 grid (their gcd is 1), so this is a
 * re-quantisation: S = bf16(amax / 127) a (row, 128 of K), code = round-half-away(value / S), and
 * the +-127 clamp (A8). The 128-block is the destination's group and holds `per` of the form's own
 * groups, whose scales are folded into the value before the block's amax is taken (A1). */
struct Codebook {
    int64_t rows = 0, cols = 0;
    int64_t G = 0, per = 0, nb = 0, nlev = 0, bits = 0;
    int     ic = -1, isc = -1, is2 = -1, it = -1;
    int64_t crow = 0, srow = 0;
};

bool codebook_of(const RadEncoding* enc, int64_t rows, int64_t cols, Codebook* c) {
    Codebook x;
    x.rows = rows;
    x.cols = cols;
    x.ic  = rad_enc_find(enc, "codes");
    x.isc = rad_enc_find(enc, "scale");
    x.is2 = rad_enc_find(enc, "scale.1");
    x.it  = rad_enc_find(enc, "table");
    if (x.ic < 0 || x.isc < 0 || x.is2 < 0 || x.it < 0) return false;
    x.G = enc->plane[x.isc].block[1];
    if (x.G <= 0 || kGtGroup % x.G || cols % x.G) return false;
    x.per = kGtGroup / x.G;
    x.nb = cols / kGtGroup;
    x.bits = rad_dtype_bits(enc->plane[x.ic].dtype);
    x.nlev = enc->plane[x.it].extent[1];
    x.crow = rad_enc_row_bytes(enc->plane[x.ic].dtype, cols);
    x.srow = rad_enc_row_bytes(enc->plane[x.isc].dtype, cols / x.G);
    *c = x;
    return true;
}

bool check_codebook(const GtCodec* row, const RadEncoding* enc, int64_t rows, int64_t cols,
                    std::string* why) {
    (void)row;
    Codebook c;
    if (!codebook_of(enc, rows, cols, &c)) {
        if (why)
            *why = form_msg(enc->scheme,
                            "its scale is not one a (row, group) of a width that divides the "
                            "destination's %d-column group", (int)kGtGroup);
        return false;
    }
    if (c.nlev < 2 || c.nlev > ((int64_t)1 << c.bits)) {
        if (why)
            *why = form_msg(enc->scheme, "%lld levels do not fit %lld-bit codes",
                            (long long)c.nlev, (long long)c.bits);
        return false;
    }
    return true;
}

int decode_codebook(const GtCodec* row, const GtConvIn* in, const GtConvOut* out, bool audit,
                    GtConvStat* st) {
    (void)row;
    Codebook c;
    if (!codebook_of(in->enc, in->rows, in->cols, &c)) return RAD_E_INVAL;

    const uint8_t* codes = (const uint8_t*)in->plane[c.ic];
    const uint8_t* scl   = (const uint8_t*)in->plane[c.isc];
    const float    s2    = ((const float*)in->plane[c.is2])[0];   /* one value for the tensor (A7) */
    const float*   tab   = (const float*)in->plane[c.it];

    const uint32_t sdt = in->enc->plane[c.isc].dtype;
    const int      bits = (int)c.bits;
    const int64_t  cols = c.cols, nb = c.nb, G = c.G, per = c.per;
    int64_t sat = 0, maxcode = 0;
    double maxrel = 0.0;
    float  buf[kGtGroup];   /* one destination block, 512 bytes: the only working set this needs */

    for (int64_t r = 0; r < c.rows; ++r) {
        const uint8_t* cr = codes + r * c.crow;
        const uint8_t* sr = scl + r * c.srow;
        int8_t*   orow = out->codes + r * cols;
        uint16_t* srow = out->scales + r * nb;
        for (int64_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int64_t g = 0; g < per; ++g) {
                const float gs = rad_load_f32(sr, sdt, b * per + g) * s2;
                const int64_t j0 = b * kGtGroup + g * G;
                float* o = buf + g * G;
                if (bits == 4 && (G & 1) == 0 && c.nlev == 16) {
                    /* The width every codebook in service is packed at: two codes a byte, one load
                     * for both. Same codes, same arithmetic, one load instead of two. `nlev` must be
                     * the full nibble for this: a 12-level table indexed by a nibble reads four
                     * entries past its plane, so a smaller one takes the checked path below. */
                    for (int64_t jj = 0; jj < G; jj += 2) {
                        const uint8_t byte = cr[(j0 + jj) >> 1];
                        const float w0 = tab[byte & 15u] * gs;
                        const float w1 = tab[byte >> 4] * gs;
                        o[jj] = w0;
                        o[jj + 1] = w1;
                        const float a0 = std::fabs(w0), a1 = std::fabs(w1);
                        if (a0 > amax) amax = a0;
                        if (a1 > amax) amax = a1;
                    }
                } else {
                    for (int64_t jj = 0; jj < G; ++jj) {
                        /* THE CODE IS A CONTAINER'S, not this decode's: `check_codebook` bounds the
                         * table by the code width, but nothing bounds a code by the table. A code
                         * past `nlev` reads past the plane -- the refusal core/format/encoding.cpp
                         * makes for the same read in its own decoder. */
                        const uint32_t code = rad_load_bits(cr, bits, j0 + jj);
                        if ((int64_t)code >= c.nlev) return RAD_E_FORMAT;
                        const float w = tab[code] * gs;
                        o[jj] = w;
                        const float aw = std::fabs(w);
                        if (aw > amax) amax = aw;
                    }
                }
            }
            float S = bf16_round(amax > 0.0f ? amax / 127.0f : 1.0f);   /* A8, A9 */
            const bool zero_blk = !(S > 0.0f);
            if (zero_blk) S = 1.0f;
            srow[b] = rad_f32_to_bf16(S);
            int8_t* oc = orow + b * kGtGroup;
            for (int64_t jj = 0; jj < kGtGroup; ++jj) {
                const float q = zero_blk ? 0.0f : std::round(buf[jj] / S);
                const float cl = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
                if (cl != q) ++sat;
                const int8_t code = (int8_t)cl;
                oc[jj] = code;
                const int a = code < 0 ? -(int)code : (int)code;
                if ((int64_t)a > maxcode) maxcode = a;
                if (audit) {
                    const double d = std::fabs((double)buf[jj] - (double)code * (double)S);
                    const double e = amax > 0.0f ? d / (double)amax : 0.0;
                    if (e > maxrel) maxrel = e;
                }
            }
        }
    }
    st->saturations += sat;
    if ((int)maxcode > st->max_abs_code) st->max_abs_code = (int)maxcode;
    if (audit && maxrel > st->max_rel_err) st->max_rel_err = maxrel;
    return RAD_OK;
}

}  /* namespace */

/* ================================================================== the table */
/* Two rows today. Each is one form: what it reads, how its scales are shaped, what it costs, and
 * the two functions that decide and do. `bound` carries measured numbers and the sentence the load
 * line prints; a container whose measurement moves them is a re-measurement, not an edit.
 *
 * The measurement, stated so the numbers can be checked rather than believed: nine layers x three
 * experts of models/qwen3.8-next-flash-iqr-v4.rad (0, 7, 300 of layers 0, 1, 7, 17, 24, 33, 40, 47,
 * 48), eight activation draws each, alternating normal and uniform. `rel_l2_mean` is the sweep's mean
 * of the per-expert means. `rel_l2_worst` and `weight_rel_l2` are THE WIDEST MEASUREMENT'S VALUE PLUS
 * 5%, rounded up to two significant figures -- a stated rule, not a fitted number: the check these
 * bounds serve is about the module (does its arithmetic still produce the study's numbers?), and the
 * bit-identical assertion beside it is what catches a change of any size. Five per cent of headroom
 * keeps that check from turning into a check on which expert of the container was picked: the widest
 * values measured were 2.143e-3 and 2.075e-3 (trellis), 7.179e-3 and 6.748e-3 (codebook).
 * At the study's four draws the same measurement's worsts (2.13e-3, 7.16e-3) sit a hair under the
 * eight-draw ones. */
static const GtCodec kGtCodecs[] = {
    {
        /* the computed trellis: tcq_code=mad, 2^L states, a run of `run` rows, one f32 a row times
         * one f32 a 128-column block. In this container L=16, u4 codes, runs of 128 rows, and the
         * table is 238 distinct integers in -117..120 -- but nothing here reads those numbers, they
         * are what the decode produces (A3, A4, A5). */
        "trellis", "trellis",
        { "fwht128", "", nullptr },
        { "trellis.mad", nullptr, nullptr },
        4,
        {
            { "codes", RAD_PLANE_TILED, GT_DT_PACKED_UINT, { 0, 0 }, GT_BLK_EXACT, { 1, 1 },
              "one code a value, packed along the row" },
            { "scale", RAD_PLANE_TILED, GT_DT_EXACT, { RAD_F32, 0 }, GT_BLK_EXACT, { 1, 0 },
              "one f32 a row" },
            { "scale.col", RAD_PLANE_TILED, GT_DT_EXACT, { RAD_F32, 0 }, GT_BLK_EXACT,
              { 0, kGtGroup }, "one f32 a 128-column block, the same for every row" },
            { "trellis", RAD_PLANE_TABLE, GT_DT_EXACT, { RAD_I8, 0 }, GT_BLK_ANY, { 0, 0 },
              "2^L int8 values, one a state" },
        },
        GT_SS_ROW_X_BLOCK,
        { true, 1.97e-3, 2.30e-3, 2.20e-3,
          "one bf16 rounding of the (row, 128-of-K) scale product: the output format's own "
          "resolution" },
        &check_trellis, &scratch_trellis, &decode_trellis
    },
    {
        /* the codebook: u4 codes into a scalar f32 table, a scale a (row, group) under one fixed f32
         * for the tensor. Layer 48 of this container has it in both slots, which is why nothing
         * anywhere assumes the two slots of a layer are different forms. */
        "codebook", "affine",
        { "fwht128", "", nullptr },
        { nullptr, nullptr, nullptr },
        4,
        {
            { "codes", RAD_PLANE_TILED, GT_DT_PACKED_UINT, { 0, 0 }, GT_BLK_EXACT, { 1, 1 },
              "one code a value, packed along the row" },
            { "scale", RAD_PLANE_TILED, GT_DT_FLOAT, { 0, 0 }, GT_BLK_GROUP, { 1, 0 },
              "one scale a (row, group) of the form's own width, which must divide 128" },
            { "scale.1", RAD_PLANE_TILED, GT_DT_EXACT, { RAD_F32, 0 }, GT_BLK_EXACT, { 0, 0 },
              "one value for the whole tensor" },
            { "table", RAD_PLANE_TABLE, GT_DT_EXACT, { RAD_F32, 0 }, GT_BLK_ANY, { 0, 0 },
              "the scalar codebook: one f32 a code" },
        },
        GT_SS_GROUP_X_FIXED,
        { false, 6.72e-3, 7.60e-3, 7.10e-3,
          "the int8 grid's own step (0.5/127 of a 128-block's amax) on two of the form's groups "
          "sharing one scale" },
        &check_codebook, nullptr, &decode_codebook
    },
};
static const int kGtCodecLive = (int)(sizeof kGtCodecs / sizeof kGtCodecs[0]);

const GtCodec* const* gt_convert_codecs(int* n) {
    static const GtCodec* rows[kGtCodecMax] = { &kGtCodecs[0], &kGtCodecs[1], nullptr, nullptr,
                                                nullptr, nullptr, nullptr, nullptr };
    if (n) *n = kGtCodecLive;
    return rows;
}

namespace {

/* Is this encoding already the destination image? int8 codes one a value and one bf16 scale a 128
 * columns, nothing else. Advisory (gtconvert.h): the tail's own admission test stays authoritative
 * for its native path, and the transform is the declaration's, so it is not looked at. */
bool is_native(const RadEncoding* e) {
    if (!rad_enc_is(e, "affine")) return false;
    if (e->n_planes != 2) return false;
    const int ic = rad_enc_find(e, "codes"), is = rad_enc_find(e, "scale");
    if (ic < 0 || is < 0) return false;
    const RadEncPlane& c = e->plane[ic];
    const RadEncPlane& s = e->plane[is];
    return c.kind == RAD_PLANE_TILED && c.dtype == RAD_I8 && c.block[0] == 1 && c.block[1] == 1 &&
           s.kind == RAD_PLANE_TILED && s.dtype == RAD_BF16 && s.block[0] == 1 &&
           s.block[1] == kGtGroup;
}

bool row_matches(const GtCodec* row, const RadEncoding* enc, int64_t rows, int64_t cols,
                 std::string* why) {
    const char* scheme = enc->scheme;
    if (std::strncmp(scheme, row->scheme, RAD_ENC_STR) != 0) return false;
    std::string local;
    std::string* w = why ? why : &local;

    if (rows <= 0 || cols <= 0) {
        *w = form_msg(scheme, "a weight of %lld x %lld has no values to convert",
                      (long long)rows, (long long)cols);
        return false;
    }
    if (cols % kGtGroup) {
        *w = form_msg(scheme, "K is %lld columns, not a whole number of the destination's %d-column "
                              "groups (the int8 tail group)", (long long)cols, (int)kGtGroup);
        return false;
    }
    /* A2: the decode writes the stored basis unchanged, so the row carries the basis spellings it
     * was written for. Anything else is a rotation this decode would silently drop. */
    if (!role_in(row->transforms, 3, enc->transform)) {
        *w = form_msg(scheme, "its transform is \"%s\" and this decode carries only %s%s%s",
                      enc->transform, row->transforms[0] ? row->transforms[0] : "(none)",
                      row->transforms[1] ? " / " : "", row->transforms[1] ? row->transforms[1] : "");
        return false;
    }
    /* every plane the row reads, present and of the shape it reads it as */
    for (int k = 0; k < row->n_planes; ++k) {
        const GtPlaneReq& q = row->plane[k];
        const int i = rad_enc_find(enc, q.role);
        if (i < 0) {
            *w = form_msg(scheme, "it has no \"%s\" plane, and this decode reads one (%s)", q.role,
                          q.reads);
            return false;
        }
        const RadEncPlane& p = enc->plane[i];
        if (p.kind != q.kind) {
            *w = form_msg(scheme, "plane \"%s\" is %s and this decode reads it as %s", q.role,
                          p.kind == RAD_PLANE_TABLE ? "a table" : "tiled",
                          q.kind == RAD_PLANE_TABLE ? "a table" : "tiled");
            return false;
        }
        if (!dtype_ok(q, p.dtype)) {
            *w = form_msg(scheme, "plane \"%s\" is %s and this decode reads it as %s", q.role,
                          dt_or_unknown(p.dtype), q.cls == GT_DT_PACKED_UINT ? "a packed unsigned code"
                                        : q.cls == GT_DT_FLOAT      ? "a float scale"
                                                                    : "one of the dtypes it names");
            return false;
        }
        if (q.rule == GT_BLK_EXACT && (p.block[0] != q.block[0] || p.block[1] != q.block[1])) {
            *w = form_msg(scheme, "plane \"%s\" has block %lldx%lld and this decode reads %lldx%lld "
                                  "(%s)", q.role, (long long)p.block[0], (long long)p.block[1],
                          (long long)q.block[0], (long long)q.block[1], q.reads);
            return false;
        }
        if (q.rule == GT_BLK_GROUP) {
            if (p.block[0] != 1 || p.block[1] <= 0 || kGtGroup % p.block[1] || cols % p.block[1]) {
                *w = form_msg(scheme, "plane \"%s\" has block %lldx%lld, which is not one scale a "
                                      "(row, group) with the group dividing %d", q.role,
                              (long long)p.block[0], (long long)p.block[1], (int)kGtGroup);
                return false;
            }
        }
    }
    /* every plane the encoding carries, read or provably not needed (A5). A plane nobody names is
     * how a decode silently drops a zero point, a sign bit or a second scale level -- so it is a
     * refusal, not a shrug. */
    for (int k = 0; k < enc->n_planes; ++k) {
        const char* role = enc->plane[k].role;
        bool known = role_in(row->ignores, 3, role);
        for (int q = 0; q < row->n_planes && !known; ++q)
            known = std::strcmp(row->plane[q].role, role) == 0;
        if (!known) {
            *w = form_msg(scheme, "plane \"%s\" is not one this decode reads or can prove it does "
                                  "not need", role);
            return false;
        }
    }
    return row->check(row, enc, rows, cols, w);
}

}  /* namespace */

GtConvVerdict gt_convert_can(const RadEncoding* enc, int64_t rows, int64_t cols,
                             const GtCodec** row, std::string* why) {
    if (row) *row = nullptr;
    if (!enc) {
        if (why) *why = "form (none): a weight with no encoding has no decode into int8";
        return GT_CONV_NONE;
    }
    if (is_native(enc)) return GT_CONV_NATIVE;
    std::string first;
    for (int i = 0; i < kGtCodecLive; ++i) {
        const GtCodec* r = &kGtCodecs[i];
        if (std::strncmp(enc->scheme, r->scheme, RAD_ENC_STR) != 0) continue;
        std::string w;
        if (row_matches(r, enc, rows, cols, &w)) {
            if (row) *row = r;
            return GT_CONV_FORM;
        }
        if (first.empty()) first.swap(w);
    }
    if (why) {
        if (first.empty()) *why = form_msg(enc->scheme, "no decode into int8");
        else *why = first;
    }
    return GT_CONV_NONE;
}

/* ================================================================== sizes */
void gt_convert_projection_bytes(int64_t rows, int64_t cols, int64_t* codes, int64_t* scales) {
    const int64_t c = rows > 0 && cols > 0 ? rows * cols : 0;
    const int64_t s = rows > 0 && cols > 0 && cols % kGtGroup == 0
                          ? rows * (cols / kGtGroup) * 2
                          : 0;
    if (codes) *codes = c;
    if (scales) *scales = s;
}

GtConvExpertLayout gt_convert_expert_layout(int64_t n_embd, int64_t fc, int64_t parts) {
    GtConvExpertLayout L{};
    if (n_embd <= 0 || fc <= 0 || parts <= 0) return L;
    if (n_embd % kGtGroup || fc % kGtGroup) return L;
    /* gate_up is the `parts` projections stacked ([parts * fc, n_embd]); down is [n_embd, fc]. */
    gt_convert_projection_bytes(parts * fc, n_embd, &L.bytes[0], &L.bytes[1]);
    gt_convert_projection_bytes(n_embd, fc, &L.bytes[2], &L.bytes[3]);
    int64_t at = 0;
    for (int k = 0; k < 4; ++k) {
        L.off[k] = at;
        at += L.bytes[k];
    }
    L.total = at;
    /* The worst working set any row of the table needs for this geometry: the trellis keeps one u32
     * a column, and a projection's columns are n_embd (gate_up) or fc (down). A bound, so the
     * caller's one buffer serves whichever form arrives. */
    L.scratch = (int64_t)sizeof(uint32_t) * std::max(n_embd, fc);
    return L;
}

int64_t gt_convert_scratch(const GtCodec* row, int64_t rows, int64_t cols) {
    if (!row || !row->scratch) return 0;
    return row->scratch(rows, cols);
}

/* ================================================================== the decode */
int gt_convert_run(const GtCodec* row, const GtConvIn* in, const GtConvOut* out, bool audit,
                   GtConvStat* st, std::string* why) {
    if (st) *st = GtConvStat{};
    if (!row || !in || !out || !in->enc) {
        if (why) *why = "gtconvert: a null operand";
        return RAD_E_INVAL;
    }
    /* The row must be the one this encoding resolves to: a caller that kept a row from an older
     * container, or paired a shape with the wrong row, is caught here rather than in the numbers. */
    const GtCodec* own = nullptr;
    std::string w;
    if (gt_convert_can(in->enc, in->rows, in->cols, &own, &w) != GT_CONV_FORM || own != row) {
        if (why)
            *why = w.empty() ? std::string("gtconvert: this encoding does not resolve to the row "
                                           "the decode was called with")
                             : w;
        return RAD_E_INVAL;
    }
    const int64_t scratch = gt_convert_scratch(row, in->rows, in->cols);
    if (scratch > 0 && !out->scratch) {
        if (why) *why = "gtconvert: the decode needs a working set and out->scratch is null";
        return RAD_E_SCRATCH;
    }
    if (!out->codes || !out->scales) {
        if (why) *why = "gtconvert: out->codes or out->scales is null";
        return RAD_E_INVAL;
    }
    if (!in->plane) {
        if (why) *why = "gtconvert: in->plane is null";
        return RAD_E_INVAL;
    }

    GtConvStat s;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = row->decode(row, in, out, audit, &s);
    const auto t1 = std::chrono::steady_clock::now();
    s.ns = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    if (rc != RAD_OK) {
        if (why) *why = "gtconvert: the decode failed on its own preconditions";
        if (st) *st = s;
        return rc;
    }
    /* What the pass read and wrote, from the shapes: the container's plane bytes and the image's. */
    int64_t read = 0;
    for (int k = 0; k < row->n_planes; ++k) {
        const int i = rad_enc_find(in->enc, row->plane[k].role);
        if (i >= 0) read += rad_enc_plane_bytes(&in->enc->plane[i], in->rows, in->cols);
    }
    s.read_bytes = read;
    s.values = in->rows * in->cols;
    s.scales = in->rows * (in->cols / kGtGroup);
    s.out_bytes = s.values + s.scales * 2;
    if (st) *st = s;
    return RAD_OK;
}

/* ================================================================== the tally */
void gt_convert_tally_add(GtConvertTally* t, const GtCodec* row, const GtConvStat& st) {
    if (!t) return;
    t->projections += 1;
    t->values += (uint64_t)st.values;
    t->scales += (uint64_t)st.scales;
    t->read_bytes += (uint64_t)st.read_bytes;
    t->out_bytes += (uint64_t)st.out_bytes;
    t->ns += (uint64_t)st.ns;
    t->saturations += (uint64_t)st.saturations;
    if (st.max_abs_code > t->max_abs_code) t->max_abs_code = st.max_abs_code;
    if (st.max_rel_err > t->max_rel_err) t->max_rel_err = st.max_rel_err;
    const int i = row ? (int)(row - kGtCodecs) : -1;
    if (i >= 0 && i < kGtCodecLive) {
        t->form_projections[i] += 1;
        t->form_values[i] += (uint64_t)st.values;
        t->form_ns[i] += (uint64_t)st.ns;
    }
}

void gt_convert_tally_expert(GtConvertTally* t) {
    if (t) t->experts += 1;
}

/* One expert: its two projections have been added already, so this only counts the expert and the
 * rows it went into, which is what makes the line's per-form figure an expert rate rather than a
 * projection rate. */
namespace {
std::string per_form(const char* form, uint64_t n, uint64_t vals, uint64_t ns) {
    if (!n || !ns) return std::string();
    const double ms = (double)ns / 1e6 / (double)n;
    const double mv = (double)vals / (double)ns;   /* values / ns = Gvalues/s */
    char b[160];
    std::snprintf(b, sizeof b, ", %s %llu proj at %.1f ms (%.2f Gvalues/s)", form,
                  (unsigned long long)n, ms, mv);
    return std::string(b);
}
}  /* namespace */

std::string gt_convert_tally_line(const GtConvertTally* t) {
    if (!t || t->projections == 0) return std::string("no expert was converted");
    char b[512];
    const double secs = (double)t->ns / 1e9;
    std::snprintf(b, sizeof b,
                  "%llu experts (%llu projections) in %.2f s: %.2f Gvalues/s, %s written from %s "
                  "read",
                  (unsigned long long)t->experts, (unsigned long long)t->projections, secs,
                  t->ns ? (double)t->values / (double)t->ns : 0.0,   /* values/ns = Gvalues/s */
                  gt_convert_bytes((int64_t)t->out_bytes).c_str(),
                  gt_convert_bytes((int64_t)t->read_bytes).c_str());
    std::string s(b);
    for (int i = 0; i < kGtCodecLive; ++i)
        s += per_form(kGtCodecs[i].form, t->form_projections[i], t->form_values[i], t->form_ns[i]);
    if (t->saturations) {
        std::snprintf(b, sizeof b, "; %llu codes clamped at +-127, max |code| %d",
                      (unsigned long long)t->saturations, t->max_abs_code);
        s += b;
    }
    return s;
}

std::string gt_convert_bytes(int64_t n) {
    static const char* u[] = { "B", "KiB", "MiB", "GiB", "TiB" };
    double v = (double)n;
    int i = 0;
    while ((v >= 1024.0 || v <= -1024.0) && i < 4) {
        v /= 1024.0;
        ++i;
    }
    char b[64];
    std::snprintf(b, sizeof b, "%.2f %s", v, u[i]);
    return std::string(b);
}

}  /* namespace rad */
