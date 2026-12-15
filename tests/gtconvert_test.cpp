/* gtconvert_test -- the GPU tail's decode into the slab's operand form, without a container, a card
 * or a model (core/runtime/gtconvert.h).
 *
 * WHY THIS EXISTS. gtconvert turns an expert form the tail card has no row for -- a computed
 * trellis, a codebook -- into the one it does: int8 codes with one bf16 scale a 128 columns. Every
 * branch of it is a refusal or an arithmetic, and both are decidable from an encoding and a shape
 * alone, so both are testable here:
 *
 *   - the four-part layout is pure arithmetic over (n_embd, fc, parts), and the tail copies into it
 *     believing it;
 *   - `gt_convert_can` is the admission test the mirror runs before it allocates anything, so a
 *     verdict it gets wrong is a slab that cannot be filled;
 *   - the two decodes are checked against a SECOND implementation of each form, written here from
 *     the format's own description rather than from the module's code: the trellis's state machine
 *     (abi/rad_encoding.h A4 and gtconvert.h "the assumptions") and the codebook's re-quantisation
 *     (S = bf16(amax / 127) a (row, 128), code = round-half-away, +-127 clamp).
 *
 * The two refusals the module gained last: a trellis carrying a refinement ratio (libquant's
 * `tcq_rb`, stored in the table plane's block[1]) is refused rather than decoded as if it were
 * plain, and a code past the codebook table's end is a format error rather than a read past the
 * plane. Both are asserted here; neither can be reached from a well-formed container, which is
 * exactly why they need a test that can build one that is not.
 *
 * Everything runs on the host, on stack buffers, with no device: `gtconvert.cpp` is a plain .cpp in
 * the core and is compiled with no ROCm at all.
 */
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "rad_test.h"
#include "runtime/gtconvert.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kRows = 8;
constexpr int64_t kCols = 256;          /* two 128-column groups */
constexpr int64_t kBits = 4;

/* ---- the encodings, built the way a container declares them -------------------------------- */

/* A computed trellis: u4 codes, one f32 a row times one f32 a 128-column block, a table of
 * 2^L int8 states, and a run of `run` rows the state machine bites its own tail over. `rb` is
 * libquant's refinement ratio, which rides in the table plane's block[1]. */
RadEncoding trellis_enc(int64_t nstates, int64_t run, int64_t rb) {
    RadEncoding e;
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, kGtGroup);
    const int it = rad_enc_add_table(&e, "trellis", RAD_I8, nstates, 1);
    e.plane[it].block[0] = run;   /* the run length, this form's own convention */
    e.plane[it].block[1] = rb;
    return e;
}

/* The codebook: u4 codes into a scalar f32 table, one f32 a (row, G of K) under one f32 for the
 * whole tensor. */
RadEncoding codebook_enc(int64_t nlev, int64_t G) {
    RadEncoding e;
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, G);
    rad_enc_add_plane(&e, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&e, "table", RAD_F32, 1, nlev);
    return e;
}

/* One 4-bit code of a packed row, lowest bits first (abi/rad_encoding.h: "element 0 in bits 0-3"). */
uint32_t code_at(const uint8_t* row, int64_t j) {
    const uint8_t byte = row[j >> 1];
    return (j & 1) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 15u);
}

void put_code(uint8_t* row, int64_t j, uint32_t v) {
    uint8_t& byte = row[j >> 1];
    if (j & 1) byte = (uint8_t)((byte & 0x0fu) | (uint8_t)((v & 15u) << 4));
    else       byte = (uint8_t)((byte & 0xf0u) | (uint8_t)(v & 15u));
}

/* ---- the second implementation of each form ------------------------------------------------ */

/* The trellis, written from A4: state_r = (state_{r-1} << bits | code_r) mod 2^L, one state a
 * column, the state before a run's first row seeded by its own last `seam` codes. */
void ref_trellis(const std::vector<uint8_t>& codes, const std::vector<int8_t>& tab,
                 const std::vector<float>& sc, const std::vector<float>& cf,
                 int64_t rows, int64_t cols, int64_t L, int64_t run, std::vector<int8_t>* out,
                 std::vector<uint16_t>* scales) {
    const uint32_t mask = (uint32_t)(((uint64_t)1 << L) - 1u);
    const int64_t seam = (L + kBits - 1) / kBits;
    const int64_t nb = cols / kGtGroup;
    out->assign((size_t)(rows * cols), 0);
    scales->assign((size_t)(rows * nb), 0);
    std::vector<uint32_t> st((size_t)cols, 0);
    for (int64_t ri = 0; ri * run < rows; ++ri) {
        const int64_t r0 = ri * run, r1 = std::min(r0 + run, rows);
        std::fill(st.begin(), st.end(), 0u);
        for (int64_t q = r1 - seam; q < r1; ++q) {
            const uint8_t* cr = codes.data() + q * (cols / 2);
            for (int64_t j = 0; j < cols; ++j)
                st[(size_t)j] = ((st[(size_t)j] << kBits) | code_at(cr, j)) & mask;
        }
        for (int64_t q = r0; q < r1; ++q) {
            const uint8_t* cr = codes.data() + q * (cols / 2);
            for (int64_t j = 0; j < cols; ++j) {
                st[(size_t)j] = ((st[(size_t)j] << kBits) | code_at(cr, j)) & mask;
                (*out)[(size_t)(q * cols + j)] = tab[st[(size_t)j]];
            }
            for (int64_t b = 0; b < nb; ++b) {
                const float v = sc[(size_t)q] * cf[(size_t)b];
                (*scales)[(size_t)(q * nb + b)] = rad_f32_to_bf16(v);
            }
        }
    }
}

/* The codebook, written from A8/A9: fold the form's own group scales into the value, take the
 * 128-column block's amax, S = bf16(amax / 127), code = round-half-away(v / S), clamp to +-127. */
void ref_codebook(const std::vector<uint8_t>& codes, const std::vector<float>& tab,
                  const std::vector<float>& scl, float s2, int64_t rows, int64_t cols,
                  int64_t G, std::vector<int8_t>* out, std::vector<uint16_t>* scales) {
    const int64_t per = kGtGroup / G, nb = cols / kGtGroup;
    out->assign((size_t)(rows * cols), 0);
    scales->assign((size_t)(rows * nb), 0);
    std::vector<float> v((size_t)cols);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* cr = codes.data() + r * (cols / 2);
        const float* sr = scl.data() + r * (cols / G);
        for (int64_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int64_t g = 0; g < per; ++g) {
                const float gs = sr[b * per + g] * s2;
                for (int64_t jj = 0; jj < G; ++jj) {
                    const int64_t j = b * kGtGroup + g * G + jj;
                    const float w = tab[code_at(cr, j)] * gs;
                    v[(size_t)j] = w;
                    amax = std::max(amax, std::fabs(w));
                }
            }
            const float S = rad_bf16_to_f32(rad_f32_to_bf16(amax > 0.0f ? amax / 127.0f : 1.0f));
            (*scales)[(size_t)(r * nb + b)] = rad_f32_to_bf16(S);
            for (int64_t jj = 0; jj < kGtGroup; ++jj) {
                const int64_t j = b * kGtGroup + jj;
                float q = std::round(v[(size_t)j] / S);
                q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
                (*out)[(size_t)(r * cols + j)] = (int8_t)q;
            }
        }
    }
}

/* A deterministic container: the same bytes on every run, so a failure reproduces. */
std::vector<uint8_t> packed_codes(int64_t rows, int64_t cols, uint32_t nlev) {
    std::vector<uint8_t> v((size_t)(rows * cols / 2), 0);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t j = 0; j < cols; ++j)
            put_code(v.data() + r * (cols / 2), j, (uint32_t)((j * 7 + r * 3) % nlev));
    return v;
}

}  /* namespace */

/* The four parts are packed back to back, gate_up (codes, scales) then down, and the total is their
 * sum. The tail copies into these offsets believing them, so an off-by-128 here is a slab whose
 * scale planes sit in the middle of a code plane. */
TEST(expert_layout_is_four_packed_parts) {
    const GtConvExpertLayout L = gt_convert_expert_layout(2560, 640, 2);
    /* gate_up is [parts * fc, n_embd]; down is [n_embd, fc]. */
    CHECK_EQ(L.bytes[0], 2 * 640 * 2560);          /* codes, one byte a value */
    CHECK_EQ(L.bytes[1], 2 * 640 * (2560 / 128) * 2);   /* bf16 scales, one a 128 columns */
    CHECK_EQ(L.bytes[2], 2560 * 640);
    CHECK_EQ(L.bytes[3], 2560 * (640 / 128) * 2);
    CHECK_EQ(L.off[0], 0);
    CHECK_EQ(L.off[1], L.bytes[0]);
    CHECK_EQ(L.off[2], L.bytes[0] + L.bytes[1]);
    CHECK_EQ(L.off[3], L.bytes[0] + L.bytes[1] + L.bytes[2]);
    CHECK_EQ(L.total, L.bytes[0] + L.bytes[1] + L.bytes[2] + L.bytes[3]);
    CHECK_EQ(L.scratch, 4 * 2560);                 /* the widest row a decode keeps a u32 a column */
    /* A geometry that cannot be laid out is all-zero, not wrong. */
    const GtConvExpertLayout bad = gt_convert_expert_layout(2500, 640, 2);
    CHECK_EQ(bad.total, 0);
    CHECK_EQ(bad.bytes[0], 0);
    CHECK_EQ(gt_convert_expert_layout(0, 640, 2).total, 0);
    CHECK_EQ(gt_convert_expert_layout(2560, 640, 0).total, 0);
}

/* The admission test: the destination image is NATIVE (nothing to do), a form the table carries is
 * FORM, and anything else is refused with a sentence rather than read as int8 on the dtype's word. */
TEST(can_says_native_form_or_refused) {
    /* Already the destination: int8 codes one a value, one bf16 scale a 128 columns. */
    RadEncoding native;
    rad_enc_clear(&native);
    rad_enc_copy_str(native.scheme, "affine");
    rad_enc_add_plane(&native, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&native, "scale", RAD_BF16, 1, kGtGroup);
    const GtCodec* row = nullptr;
    std::string why;
    CHECK_EQ((int)gt_convert_can(&native, kRows, kCols, &row, &why), (int)GT_CONV_NATIVE);
    CHECK(row == nullptr);

    /* One of the table's two forms. */
    const RadEncoding t = trellis_enc(16, 8, 0);
    CHECK_EQ((int)gt_convert_can(&t, kRows, kCols, &row, &why), (int)GT_CONV_FORM);
    REQUIRE(row != nullptr);
    CHECK(std::string(row->form) == "trellis");

    /* THE REFINED TRELLIS: libquant's tcq_rb rides in the table plane's block[1] and the decode does
     * not apply it, so decoding would write plausible codes that are not the weight's. Refused. */
    const RadEncoding refined = trellis_enc(16, 8, 4);
    why.clear();
    CHECK_EQ((int)gt_convert_can(&refined, kRows, kCols, nullptr, &why), (int)GT_CONV_NONE);
    CHECK(why.find("refinement ratio") != std::string::npos);

    /* A plane the decode does not read and cannot prove it does not need -- a zero point on a form
     * whose value is `table[state]` -- is a refusal, not a shrug: reading it as if it were absent is
     * how a shifted weight looks plausible. */
    RadEncoding extra = trellis_enc(16, 8, 0);
    rad_enc_add_plane(&extra, "zero", RAD_U8, 1, kGtGroup);
    why.clear();
    CHECK_EQ((int)gt_convert_can(&extra, kRows, kCols, nullptr, &why), (int)GT_CONV_NONE);
    CHECK(why.find("not one this decode reads") != std::string::npos);

    /* An unknown scheme has no decode at all. */
    RadEncoding alien = native;
    rad_enc_copy_str(alien.scheme, "mxfp9");
    CHECK_EQ((int)gt_convert_can(&alien, kRows, kCols, nullptr, &why), (int)GT_CONV_NONE);
    CHECK(why.find("no decode into int8") != std::string::npos);
}

/* The trellis decode, against the state machine written from the format's description. */
TEST(trellis_decode_matches_the_state_machine) {
    const int64_t L = 4, nstates = 16, run = 8, nb = kCols / kGtGroup;
    const RadEncoding enc = trellis_enc(nstates, run, 0);
    const GtCodec* row = nullptr;
    std::string why;
    REQUIRE(gt_convert_can(&enc, kRows, kCols, &row, &why) == GT_CONV_FORM);

    std::vector<uint8_t> codes = packed_codes(kRows, kCols, (uint32_t)nstates);
    std::vector<int8_t> tab((size_t)nstates);
    for (int64_t i = 0; i < nstates; ++i) tab[(size_t)i] = (int8_t)(i * 3 - 20);
    std::vector<float> sc((size_t)kRows), cf((size_t)nb);
    for (int64_t r = 0; r < kRows; ++r) sc[(size_t)r] = 1.0f + 0.25f * (float)r;
    for (int64_t b = 0; b < nb; ++b) cf[(size_t)b] = 0.5f + 0.125f * (float)b;

    const void* planes[RAD_ENC_MAX_PLANES] = { codes.data(), sc.data(), cf.data(), tab.data() };
    GtConvIn in;
    in.enc = &enc;
    in.rows = kRows;
    in.cols = kCols;
    in.plane = planes;

    std::vector<int8_t> got_codes((size_t)(kRows * kCols));
    std::vector<uint16_t> got_scales((size_t)(kRows * nb));
    std::vector<uint32_t> scratch((size_t)gt_convert_scratch(row, kRows, kCols) / 4);
    REQUIRE(!scratch.empty());
    GtConvOut out;
    out.codes = got_codes.data();
    out.scales = got_scales.data();
    out.scratch = scratch.data();
    GtConvStat st;
    REQUIRE_EQ(gt_convert_run(row, &in, &out, false, &st, &why), RAD_OK);

    std::vector<int8_t> want_codes;
    std::vector<uint16_t> want_scales;
    ref_trellis(codes, tab, sc, cf, kRows, kCols, L, run, &want_codes, &want_scales);
    for (int64_t r = 0; r < kRows; ++r) {
        for (int64_t j = 0; j < kCols; ++j)
            CHECK_EQ((int)got_codes[(size_t)(r * kCols + j)], (int)want_codes[(size_t)(r * kCols + j)]);
        for (int64_t b = 0; b < nb; ++b)
            CHECK_EQ(got_scales[(size_t)(r * nb + b)], want_scales[(size_t)(r * nb + b)]);
    }
    CHECK_EQ(st.values, kRows * kCols);
    CHECK_EQ(st.scales, kRows * nb);
    CHECK_EQ(st.saturations, 0);
}

/* The codebook decode, against the re-quantisation written from A8/A9 -- and the two level counts
 * that take the two different paths through it: 16 levels is the full nibble (the two-codes-a-byte
 * fast path), 12 is not, and a 12-level table must still decode the codes it has. */
TEST(codebook_decode_matches_the_requantisation) {
    const int64_t G = 32, nb = kCols / kGtGroup;
    for (int64_t nlev : { (int64_t)16, (int64_t)12 }) {
        const RadEncoding enc = codebook_enc(nlev, G);
        const GtCodec* row = nullptr;
        std::string why;
        REQUIRE(gt_convert_can(&enc, kRows, kCols, &row, &why) == GT_CONV_FORM);

        std::vector<uint8_t> codes = packed_codes(kRows, kCols, (uint32_t)nlev);
        std::vector<float> tab((size_t)nlev);
        for (int64_t i = 0; i < nlev; ++i) tab[(size_t)i] = (float)(i * i) * 0.031f - 1.5f;
        const int64_t ng = kCols / G;
        std::vector<float> scl((size_t)(kRows * ng), 0.f);
        for (int64_t r = 0; r < kRows; ++r)
            for (int64_t g = 0; g < ng; ++g) scl[(size_t)(r * ng + g)] = 0.75f + 0.01f * (float)(r * ng + g);
        const float s2 = 1.0625f;

        const void* planes[RAD_ENC_MAX_PLANES] = { codes.data(), scl.data(), &s2, tab.data() };
        GtConvIn in;
        in.enc = &enc;
        in.rows = kRows;
        in.cols = kCols;
        in.plane = planes;

        std::vector<int8_t> got_codes((size_t)(kRows * kCols));
        std::vector<uint16_t> got_scales((size_t)(kRows * nb));
        GtConvOut out;
        out.codes = got_codes.data();
        out.scales = got_scales.data();
        out.scratch = nullptr;   /* the codebook needs none */
        GtConvStat st;
        REQUIRE_EQ(gt_convert_run(row, &in, &out, false, &st, &why), RAD_OK);

        std::vector<int8_t> want_codes;
        std::vector<uint16_t> want_scales;
        ref_codebook(codes, tab, scl, s2, kRows, kCols, G, &want_codes, &want_scales);
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t j = 0; j < kCols; ++j)
                CHECK_EQ((int)got_codes[(size_t)(r * kCols + j)],
                         (int)want_codes[(size_t)(r * kCols + j)]);
            for (int64_t b = 0; b < nb; ++b)
                CHECK_EQ(got_scales[(size_t)(r * nb + b)], want_scales[(size_t)(r * nb + b)]);
        }
    }
}

/* A code past the table's end is a FORMAT ERROR, not a read past the plane. No well-formed container
 * has one -- `check_codebook` bounds the table by the code width -- which is why this test has to
 * build a container that is not: 12 levels addressed by a nibble. */
TEST(codebook_refuses_a_code_past_its_table) {
    const int64_t G = 32, nlev = 12;
    const RadEncoding enc = codebook_enc(nlev, G);
    const GtCodec* row = nullptr;
    std::string why;
    REQUIRE(gt_convert_can(&enc, kRows, kCols, &row, &why) == GT_CONV_FORM);

    std::vector<uint8_t> codes = packed_codes(kRows, kCols, (uint32_t)nlev);
    put_code(codes.data(), 5, 13);            /* one code the table does not have */
    std::vector<float> tab((size_t)nlev, 1.0f);
    const int64_t ng = kCols / G;
    std::vector<float> scl((size_t)(kRows * ng), 1.0f);
    const float s2 = 1.0f;

    const void* planes[RAD_ENC_MAX_PLANES] = { codes.data(), scl.data(), &s2, tab.data() };
    GtConvIn in;
    in.enc = &enc;
    in.rows = kRows;
    in.cols = kCols;
    in.plane = planes;
    std::vector<int8_t> out_codes((size_t)(kRows * kCols));
    std::vector<uint16_t> out_scales((size_t)(kRows * (kCols / kGtGroup)));
    GtConvOut out;
    out.codes = out_codes.data();
    out.scales = out_scales.data();
    GtConvStat st;
    CHECK_EQ(gt_convert_run(row, &in, &out, false, &st, &why), RAD_E_FORMAT);
}

RAD_TEST_MAIN()
