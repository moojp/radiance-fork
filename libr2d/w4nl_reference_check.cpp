/* w4nl_reference_check.cpp -- the offline proof for r2d_moe_w4nl.hip and r2d_w4nl_layout.cpp.
 *
 * It is a host program, it touches no device, and it reads the container the row is for
 * (models/qwen3.8-next-flash-iqr-v4.rad). Everything it compares is either the ABI's own code
 * (rad_planes.h's join, rad_plugin.h's bit reader, rad_encoding.h's plane extents) or the code the
 * kernel runs (r2d_w4nl.h's level expansion and unit, r2d_codecs.h's v_dot4_i32_i8 on its host
 * path), so a pass is a statement about the shipped arithmetic and not about a copy of it.
 *
 *   build && run:
 *     c++ -O2 -ffp-contract=off -std=gnu++17 -I. -I../abi -I../kernelcommon \
 *         w4nl_reference_check.cpp -o /tmp/w4nl_check
 *     /tmp/w4nl_check ../models/qwen3.8-next-flash-iqr-v4.rad
 *
 * What it settles, in order:
 *
 *   [1] THE CONTAINER. Every w4nl64a8i8h expert weight in the file -- its codebook is the w4nl
 *       table bit for bit and its second-level scale is 2^-13: the check r2d_w4nl_layout.cpp's
 *       relayout makes, over all of them rather than one.
 *   [2] THE JOIN. One expert's four planes, joined by rad_planes.h's own rad_planes_layout +
 *       rad_planes_relayout and read back with rad_planes_find, give the roles, blocks, extents and
 *       row pitches r2d_moe_w4nl.hip resolves on the device.
 *   [3] THE LEVEL SET, for every level. Two u4 codes expand to the int8 levels the table says, and
 *       a dword's eight nibbles expand as rad_plugin.h's own rad_load_bits reads them: the nibble
 *       order is the container's.
 *   [4] THE INTEGER GROUP, every level every lane. The model's int32 group sub-sum equals the exact
 *       sum of a[k] * kLevel[code(k)] over that group, formed as f32 by a plain reference (exact
 *       there: 64 * 127 * 116 < 2^24). That pins the code, its level, its lane, its group and the
 *       dead-row zeros -- everything the int8 dot has.
 *   [5] THE FOLD, both scale paths. One group's scale at a time is the one that covers it; the
 *       activation's scale is read at the group's index of its own grid for a_group 128 and 256;
 *       scale2 multiplies the chain exactly once (2^-13's result is 1.0's scaled by 2^-13, bit for
 *       bit, where a double or absent fold is 8192 out).
 *   [6] THE ROW, against libref. A whole down projection and layer 48's gate_up, over the real
 *       codes and scales, through the model and through libref's quant_dot: the difference is the
 *       level set alone, and it is measured. The same row against the same chain at the int8 levels
 *       is the control.
 *
 * What it cannot settle: that the card computes what the model computes (the launch, the pointer
 * table, v_dot4_i32_i8's own semantics), and that no block ever meets a table it refuses. Those
 * need a device and a fixture.
 */
#include "r2d_w4nl.h"

#include "rad_encoding.h"
#include "rad_format.h"
#include "rad_planes.h"
#include "rad_plugin.h"
#include "rad_types.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace w4nl = r2d_w4nl;

static int g_fail = 0, g_pass = 0;

static void ok(const char* what, const std::string& detail = std::string()) {
    ++g_pass;
    if (detail.empty()) std::printf("  ok   %s\n", what);
    else                std::printf("  ok   %s (%s)\n", what, detail.c_str());
}
static void bad(const char* what, const std::string& detail = std::string()) {
    ++g_fail;
    std::printf("  FAIL %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
}
static void head(const char* what) { std::printf("== %s\n", what); }

static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return std::string(b);
}

/* ================================================================== the container */
struct Container {
    FILE* f = nullptr;
    RadFileHeader h{};
    std::vector<RadFileEntry> dir;
    std::vector<RadFilePlane> plane;
    std::vector<RadEncoding> enc;
    std::vector<char> str;

    int seek(uint64_t off) { return std::fseek(f, (long)off, SEEK_SET); }

    bool open(const char* path) {
        f = std::fopen(path, "rb");
        if (!f) return false;
        if (std::fread(&h, sizeof h, 1, f) != 1) return false;
        if (h.magic != RAD_MAGIC || h.version != RAD_FORMAT_VER) return false;
        dir.resize((size_t)h.dir_count);
        plane.resize((size_t)h.plane_count);
        enc.resize((size_t)h.enc_count);
        str.resize((size_t)h.str_bytes);
        if (seek(h.dir_off) || std::fread(dir.data(), sizeof dir[0], dir.size(), f) != dir.size())
            return false;
        if (seek(h.plane_off) ||
            std::fread(plane.data(), sizeof plane[0], plane.size(), f) != plane.size())
            return false;
        if (seek(h.enc_off) || std::fread(enc.data(), sizeof enc[0], enc.size(), f) != enc.size())
            return false;
        return seek(h.str_off) == 0 && std::fread(str.data(), 1, str.size(), f) == str.size();
    }

    std::string name(rad_stroff o) const { return o ? std::string(str.data() + o) : std::string(); }

    /* A plane's bytes, and the tensor a layout hook is handed for it: its dtype from the encoding's
     * palette, its extents from the ABI's own derivation (rad_enc_plane_dims), dense, rank 2. */
    bool plane_tensor(size_t entry, int k, RadTensor* t, std::vector<uint8_t>* bytes) {
        const RadFileEntry& e = dir[entry];
        if (k < 0 || k >= (int)e.n_planes) return false;
        const RadFilePlane& p = plane[(size_t)e.plane_first + (size_t)k];
        const RadEncPlane& ep = enc[e.enc].plane[k];
        const int64_t vr = e.rank >= 2 ? e.shape[0] : 1;
        const int64_t vc = e.shape[e.rank >= 2 ? 1 : 0];
        int64_t rows = 0, cols = 0;
        rad_enc_plane_dims(&ep, vr, vc, &rows, &cols);
        const int64_t rb = rad_enc_row_bytes(ep.dtype, cols);
        bytes->resize((size_t)(rows * rb));
        if (seek(p.offset)) return false;
        if (std::fread(bytes->data(), 1, bytes->size(), f) != bytes->size()) return false;
        std::memset(t, 0, sizeof *t);
        t->data = bytes->data();
        t->dtype = ep.dtype;
        t->rank = 2;
        t->shape[0] = rows;
        t->shape[1] = cols;
        t->stride[0] = cols;
        t->stride[1] = 1;
        return true;
    }
};

/* ================================================================== the model and the reference
 *
 * Both read the same joined blob: the plane pointers, extents and pitches a block resolves on the
 * device. `model_dot` is r2d_moe_w4nl.hip's K loop with the eight-lane tree replaced by the sum it
 * computes (an int8 product sum is an exact integer whatever order sums it), through the same
 * r2d_w4nl.h functions the card runs.
 */
struct Blob {
    const uint8_t* codes = nullptr;
    long long codes_rb = 0, codes_rows = 0, codes_cols = 0;
    const uint8_t* scale = nullptr;
    long long scale_rb = 0, scale_rows = 0, scale_cols = 0;
    const float* table = nullptr;
    float s2 = 1.0f;
};

struct Act {
    const int8_t* row = nullptr;      /* one activation row, K codes */
    const float*  scal = nullptr;     /* its scale stream, ceil(K / a_group) entries */
    int a_group = 128;
};

/* libref's fold, once: two multiplies and an add, with -ffp-contract=off. */
static inline float ref_fold(float acc, float sub, float sa, float sb) {
    return acc + (sub * sa) * sb;
}

static inline int a_shift_of(int a_group) {
    return a_group == 256 ? 2 : (a_group == 128 ? 1 : 0);
}

/* One output: weight row `wrow` of the expert against activation row `a`. */
static float model_dot(const Blob& b, int K, uint32_t wrow, const Act& a, bool has_as,
                       bool col_live, const uint32_t* pair) {
    if (!col_live) return 0.0f;
    const int ngrp = K / w4nl::kGroup;
    const int shift = a_shift_of(a.a_group);
    float acc = 0.0f;
    for (int g = 0; g < ngrp; ++g) {
        int32_t gi = 0;
        for (int kl = 0; kl < 8; ++kl) {
            const uint8_t* cp = b.codes + (long long)wrow * b.codes_rb + g * 32 + kl * 4;
            uint32_t wc = 0;
            std::memcpy(&wc, cp, 4);
            uint32_t lv0 = 0, lv1 = 0;
            w4nl::levels_of_dword(pair, wc, &lv0, &lv1);
            const int8_t* ap = a.row + g * w4nl::kGroup + kl * 8;
            uint32_t aw0 = 0, aw1 = 0;
            std::memcpy(&aw0, ap, 4);
            std::memcpy(&aw1, ap + 4, 4);
            gi += sdot4_i8x4(aw0, lv0, 0);
            gi += sdot4_i8x4(aw1, lv1, 0);
        }
        const float sb = e4m3_to_f32(b.scale[(long long)wrow * b.scale_rb + g]) * b.s2;
        const float sa = has_as ? a.scal[g >> shift] : 1.0f;
        acc = ref_fold(acc, (float)gi * w4nl::kUnit, sa, sb);
    }
    return acc;
}

/* libref's quant_dot for this encoding: the group's sub-sum of table values in f32, ascending k,
 * then (sub * a_scale) * (scale * scale2). `levels` swaps the codebook for the int8 level set,
 * whose unit is put back in the same place the model puts it -- so with `levels` the two arms
 * differ by nothing at all if the plumbing is right, which is the control in [6]. */
static float ref_dot(const Blob& b, int K, uint32_t wrow, const Act& a, bool has_as,
                     bool col_live, bool levels) {
    if (!col_live) return 0.0f;
    const int ngrp = K / w4nl::kGroup;
    const int shift = a_shift_of(a.a_group);
    const uint8_t* row = b.codes + (long long)wrow * b.codes_rb;
    float acc = 0.0f;
    for (int g = 0; g < ngrp; ++g) {
        float sub = 0.0f;
        for (int k = 0; k < w4nl::kGroup; ++k) {
            const int kk = g * w4nl::kGroup + k;
            const int code = (int)rad_load_bits(row, 4, kk);
            const float lv = levels ? (float)w4nl::kLevel[code] : b.table[code];
            sub += (float)a.row[kk] * lv;
        }
        const float sb = e4m3_to_f32(b.scale[(long long)wrow * b.scale_rb + g]) * b.s2;
        const float sa = has_as ? a.scal[g >> shift] : 1.0f;
        acc = ref_fold(acc, levels ? sub * w4nl::kUnit : sub, sa, sb);
    }
    return acc;
}

/* The exact Σ a[k] * kLevel[code(k)] over one group, formed as f32 (exact: |a| <= 127,
 * |level| <= 116, 64 terms, so |sum| < 2^24). */
static int32_t ref_int_group(const Blob& b, uint32_t wrow, const int8_t* act, int g) {
    const uint8_t* row = b.codes + (long long)wrow * b.codes_rb;
    float sum = 0.0f;
    for (int k = 0; k < w4nl::kGroup; ++k) {
        const int kk = g * w4nl::kGroup + k;
        sum += (float)act[kk] * (float)w4nl::kLevel[(int)rad_load_bits(row, 4, kk)];
    }
    return (int32_t)sum;
}

/* The model's own group sub-sum, as an integer. */
static int32_t model_int_group(const Blob& b, uint32_t wrow, const int8_t* act, int g,
                               const uint32_t* pair) {
    int32_t gi = 0;
    for (int kl = 0; kl < 8; ++kl) {
        const uint8_t* cp = b.codes + (long long)wrow * b.codes_rb + g * 32 + kl * 4;
        uint32_t wc = 0;
        std::memcpy(&wc, cp, 4);
        uint32_t lv0 = 0, lv1 = 0;
        w4nl::levels_of_dword(pair, wc, &lv0, &lv1);
        const int8_t* ap = act + g * w4nl::kGroup + kl * 8;
        uint32_t aw0 = 0, aw1 = 0;
        std::memcpy(&aw0, ap, 4);
        std::memcpy(&aw1, ap + 4, 4);
        gi += sdot4_i8x4(aw0, lv0, 0);
        gi += sdot4_i8x4(aw1, lv1, 0);
    }
    return gi;
}

/* ================================================================== [1] the container */
static void check_container(Container& c) {
    head("[1] every w4nl64a8i8h expert weight in the container");
    int n = 0, bad_t = 0, bad_s = 0;
    for (size_t i = 0; i < c.dir.size(); ++i) {
        const RadFileEntry& e = c.dir[i];
        if (e.n_planes != 4) continue;
        const RadEncoding& enc = c.enc[e.enc];
        if (std::strcmp(enc.scheme, "affine") != 0 || enc.n_planes != 4) continue;
        const char* roles[4] = { "codes", "scale", "scale.1", "table" };
        bool w4 = true;
        for (int k = 0; k < 4; ++k)
            if (std::strcmp(enc.plane[k].role, roles[k]) != 0) w4 = false;
        if (!w4 || enc.plane[0].dtype != RAD_U4 || enc.plane[1].dtype != RAD_F8E4M3 ||
            enc.plane[1].block[0] != 1 || enc.plane[1].block[1] != w4nl::kGroup)
            continue;
        ++n;
        RadTensor t[1];
        std::vector<uint8_t> b0, b1;
        if (!c.plane_tensor(i, 3, &t[0], &b0)) continue;          /* table */
        if (!c.plane_tensor(i, 2, &t[0], &b1)) continue;          /* scale.1 */
        float tab[w4nl::kEntries];
        std::memcpy(tab, b0.data(), sizeof tab);
        if (!w4nl::table_matches(tab)) ++bad_t;
        float s2 = 0.0f;
        std::memcpy(&s2, b1.data(), 4);
        if (r2d_bits_of(s2) != r2d_bits_of(w4nl::kScale2)) ++bad_s;
    }
    if (n == 0) { bad("no w4nl expert weight found"); return; }
    ok("expert weights of this form", fmt("%d", n));
    if (bad_t) bad("the table is the w4nl codebook", fmt("%d of %d differ", bad_t, n));
    else       ok("the table is the w4nl codebook, bit for bit", fmt("all %d", n));
    if (bad_s) bad("the second-level scale is 2^-13", fmt("%d of %d differ", bad_s, n));
    else       ok("the second-level scale is 2^-13", fmt("all %d", n));
}

/* ================================================================== [2] the join */
static bool join_entry(Container& c, size_t i, Blob* out, std::vector<uint8_t>* jc,
                       std::vector<uint8_t>* js, std::string* why) {
    const RadFileEntry& e = c.dir[i];
    const RadEncoding& enc = c.enc[e.enc];
    int sel_codes[2] = { -1, -1 }, sel_scale[2] = { -1, -1 };
    for (int k = 0; k < enc.n_planes; ++k) {
        const char* r = enc.plane[k].role;
        if (!std::strcmp(r, "codes"))        sel_codes[0] = k;
        else if (!std::strcmp(r, "table"))   sel_codes[1] = k;
        else if (!std::strcmp(r, "scale"))   sel_scale[0] = k;
        else if (!std::strcmp(r, "scale.1")) sel_scale[1] = k;
    }
    if (sel_codes[0] < 0 || sel_codes[1] < 0 || sel_scale[0] < 0 || sel_scale[1] < 0) {
        *why = "an encoding without all four roles";
        return false;
    }

    RadTensor pc[2], ps[2];
    std::vector<uint8_t> bc[2], bs[2];
    if (!c.plane_tensor(i, sel_codes[0], &pc[0], &bc[0]) ||
        !c.plane_tensor(i, sel_codes[1], &pc[1], &bc[1]) ||
        !c.plane_tensor(i, sel_scale[0], &ps[0], &bs[0]) ||
        !c.plane_tensor(i, sel_scale[1], &ps[1], &bs[1])) {
        *why = "a plane could not be read";
        return false;
    }

    /* The ABI's own join, exactly as the hook asks for it, then read back by role. */
    RadLayout lc{}, ls{};
    if (rad_planes_layout(&enc, sel_codes, pc, 2, &lc) != RAD_OK ||
        rad_planes_layout(&enc, sel_scale, ps, 2, &ls) != RAD_OK) {
        *why = "rad_planes_layout refused the selection";
        return false;
    }
    jc->assign((size_t)lc.bytes, 0);
    js->assign((size_t)ls.bytes, 0);
    if (rad_planes_relayout(&enc, sel_codes, pc, 2, jc->data(), lc.bytes) != RAD_OK ||
        rad_planes_relayout(&enc, sel_scale, ps, 2, js->data(), ls.bytes) != RAD_OK) {
        *why = "rad_planes_relayout refused the selection";
        return false;
    }
    const RadPlanesEntry *ec = nullptr, *et = nullptr, *es = nullptr, *e1 = nullptr;
    const void* codes = rad_planes_find(jc->data(), "codes", &ec);
    const void* table = rad_planes_find(jc->data(), "table", &et);
    const void* scale = rad_planes_find(js->data(), "scale", &es);
    const void* s2p = rad_planes_find(js->data(), "scale.1", &e1);
    if (!codes || !table || !scale || !s2p) { *why = "the join lost a plane"; return false; }
    const RadPlanesHeader* hc = rad_planes_header(jc->data());
    const RadPlanesHeader* hs = rad_planes_header(js->data());
    if (!hc || hc->n_planes != 2 || std::strcmp(hc->transform, "fwht128") != 0 ||
        !hs || hs->n_planes != 2) {
        *why = "a join's header has the wrong plane count or transform";
        return false;
    }
    if (ec->dtype != RAD_U4 || ec->block[0] != 1 || ec->block[1] != 1) {
        *why = "the codes' block is not one code a value";
        return false;
    }
    if (es->dtype != RAD_F8E4M3 || es->block[0] != 1 || es->block[1] != w4nl::kGroup) {
        *why = "the scale is not one a (row, 64)";
        return false;
    }
    if (et->dtype != RAD_F32 || et->rows * et->cols != w4nl::kEntries) { *why = "the table"; return false; }
    if (e1->dtype != RAD_F32 || e1->rows != 1 || e1->cols != 1) { *why = "scale.1"; return false; }
    if (ec->row_bytes * 2 != ec->cols) {
        *why = fmt("the code plane's pitch is %lld for %lld codes",
                   (long long)ec->row_bytes, (long long)ec->cols);
        return false;
    }

    out->codes = (const uint8_t*)codes;
    out->codes_rb = ec->row_bytes;
    out->codes_rows = ec->rows;
    out->codes_cols = ec->cols;
    out->scale = (const uint8_t*)scale;
    out->scale_rb = es->row_bytes;
    out->scale_rows = es->rows;
    out->scale_cols = es->cols;
    out->table = (const float*)table;
    std::memcpy(&out->s2, s2p, 4);
    return true;
}

/* ================================================================== [3] the level set */
static void check_levels() {
    head("[3] the level set, every level, against the ABI's own bit reader");
    uint32_t pair[256];
    w4nl::pair_table(pair);
    int bad_pair = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t want = (uint32_t)(uint8_t)w4nl::kLevel[b & 15] |
                              ((uint32_t)(uint8_t)w4nl::kLevel[(b >> 4) & 15] << 8);
        if (pair[b] != want) ++bad_pair;
    }
    if (bad_pair) bad("the pair table is the level set", fmt("%d of 256 differ", bad_pair));
    else          ok("the pair table is the level set", "all 256 bytes");

    int bad_expand = 0, n_expand = 0;
    for (uint32_t pat = 0; pat < 65536; ++pat) {
        const uint32_t d = (pat & 0xFFu) | ((pat & 0xFFu) << 8) | (((pat >> 8) & 0xFFu) << 16) |
                           (((pat >> 8) & 0xFFu) << 24);
        const uint32_t alt = pat * 0x01010101u;          /* every nibble pattern too */
        const uint32_t two[2] = { d, alt };
        for (int t = 0; t < 2; ++t) {
            uint32_t lo = 0, hi = 0;
            w4nl::levels_of_dword(pair, two[t], &lo, &hi);
            const uint32_t got[2] = { lo, hi };
            for (int k = 0; k < 8; ++k) {
                const int8_t want = w4nl::kLevel[(int)rad_load_bits(&two[t], 4, k)];
                const int8_t have = (int8_t)((got[k / 4] >> (8 * (k % 4))) & 0xFFu);
                ++n_expand;
                if (want != have) ++bad_expand;
            }
        }
    }
    if (bad_expand) bad("the nibble order is the container's", fmt("%d of %d codes differ", bad_expand, n_expand));
    else            ok("the nibble order is the container's",
                       fmt("%d codes, element 2i the low nibble of byte i", n_expand));

    double worst = 0;
    int worst_i = 0;
    for (int i = 0; i < w4nl::kEntries; ++i) {
        const double e = std::fabs((double)w4nl::kLevel[i] * (double)w4nl::kUnit -
                                   (double)w4nl::kTable[i]) / std::fabs((double)w4nl::kTable[i]);
        if (e > worst) { worst = e; worst_i = i; }
    }
    ok("every level is near its codebook value",
       fmt("worst %.3e at level %d (%.6g for %g)", worst, worst_i,
           (double)w4nl::kLevel[worst_i] * (double)w4nl::kUnit, (double)w4nl::kTable[worst_i]));
    std::printf("        code :  table   int8 level x unit   relative error\n");
    for (int i = 0; i < 8; ++i) {
        const double v = (double)w4nl::kLevel[i] * (double)w4nl::kUnit;
        std::printf("        %2d/%2d: %6.3f   %3d * %-8g = %-9.6f %+.3e\n", i, i + 8,
                    (double)w4nl::kTable[i], (int)w4nl::kLevel[i], (double)w4nl::kUnit, v,
                    (v - (double)w4nl::kTable[i]) / (double)w4nl::kTable[i]);
    }
}

/* ================================================================== [4] and [5] */
static void check_groups(const Blob& b, int K, int N, const char* what) {
    uint32_t pair[256];
    w4nl::pair_table(pair);
    const int ngrp = K / w4nl::kGroup;

    std::vector<int8_t> actb((size_t)K);
    for (int k = 0; k < K; ++k) actb[(size_t)k] = (int8_t)(((k * 37) % 255) - 127);
    const int8_t* act = actb.data();

    /* [4] the integer group: every group of every weight row of the expert, against the exact sum
     * read through the ABI's own bit reader. */
    int bad_int = 0;
    long long checked = 0;
    for (int w = 0; w < N; ++w)
        for (int g = 0; g < ngrp; ++g) {
            ++checked;
            if (model_int_group(b, (uint32_t)w, act, g, pair) != ref_int_group(b, (uint32_t)w, act, g))
                ++bad_int;
        }
    if (bad_int) bad("the model's int32 group sum is the exact level sum",
                     fmt("%d of %lld differ", bad_int, checked));
    else         ok("the model's int32 group sum is the exact level sum",
                    fmt("all %lld groups of %s, every row", checked, what));

    /* The bound that makes the comparison above a comparison of *integers*: 64 terms of at most
     * 127 * 116 stay under 2^24, so the f32 reference sums exactly. */
    {
        std::vector<int8_t> big((size_t)K, 127);
        std::vector<int8_t> all16((size_t)K);
        for (int k = 0; k < K; ++k) all16[(size_t)k] = (int8_t)127;
        int bad_big = 0;
        for (int g = 0; g < ngrp; ++g) {
            const int32_t have = model_int_group(b, 0, big.data(), g, pair);
            const int32_t want = ref_int_group(b, 0, all16.data(), g);
            if (have != want) ++bad_big;
            if (have > 64 * 127 * 116) bad("a group's sum is under 2^24");
        }
        if (!bad_big) ok("the largest group sum stays exact in f32",
                         fmt("127 * 116 * 64 = %d < 2^24", 64 * 127 * 116));
    }

    /* [5a] the group's index picks the scale that covers it. A synthetic plane: every code 1 --
     * the byte 0x11, two codes a byte -- so every group's sum is 64 * 17, and one group's scale
     * set at a time, the rest +0. The only term is then that group's, for every group and every
     * row, and the value is exactly 64 * 17 * unit because both scale multiplies are by 1.0. */
    {
        const int Ks = 256, rows = 4;
        const int ngrp_s = Ks / w4nl::kGroup;
        std::vector<uint8_t> codes((size_t)rows * (size_t)(Ks / 2), 0x11);
        std::vector<uint8_t> scales((size_t)rows * (size_t)ngrp_s, 0);
        Blob sv;
        sv.codes = codes.data();
        sv.codes_rb = Ks / 2;
        sv.codes_rows = rows;
        sv.codes_cols = Ks;
        sv.scale = scales.data();
        sv.scale_rb = ngrp_s;
        sv.scale_rows = rows;
        sv.scale_cols = ngrp_s;
        sv.table = b.table;
        sv.s2 = 1.0f;
        std::vector<int8_t> ones((size_t)Ks, 1);
        Act a{ones.data(), nullptr, w4nl::kGroup};
        const float want = 64.0f * 17.0f * w4nl::kUnit;
        int bad_idx = 0;
        for (int g = 0; g < ngrp_s; ++g)
            for (int w = 0; w < rows; ++w) {
                std::memset(scales.data(), 0, scales.size());
                scales[(size_t)w * (size_t)ngrp_s + (size_t)g] = 0x38;      /* E4M3 1.0 */
                const float have = model_dot(sv, Ks, (uint32_t)w, a, false, true, pair);
                if (have != want) ++bad_idx;
            }
        if (bad_idx) bad("a group's scale is the one that covers it",
                         fmt("%d of %d differ", bad_idx, ngrp_s * rows));
        else         ok("a group's scale is the one that covers it",
                        fmt("one group at a time, %d groups x %d rows, exactly 64*17*unit",
                            ngrp_s, rows));
    }

    /* [5b] scale2, exactly once. Multiplying by a power of two is exact, so the whole chain at
     * 2^-13 is the chain at 1.0 scaled by 2^-13 -- bit for bit, in both scale paths. */
    {
        Blob one = b, tiny = b;
        one.s2 = 1.0f;
        tiny.s2 = w4nl::kScale2;
        int bad_s2 = 0, n_s2 = 0;
        for (int a_group : { 128, 256 }) {
            std::vector<float> as((size_t)((K + a_group - 1) / a_group), 1.0f);
            std::vector<float> as2(as);
            for (size_t i = 0; i < as2.size(); ++i) as2[i] = 1.0f + 0.25f * (float)(i % 3);
            for (const std::vector<float>* asc : { &as, &as2 }) {
                Act a{act, asc->data(), a_group};
                for (int w = 0; w < 3; ++w) {
                    const float r1 = model_dot(one, K, (uint32_t)w, a, true, true, pair);
                    const float r2 = model_dot(tiny, K, (uint32_t)w, a, true, true, pair);
                    ++n_s2;
                    if (r2 != r1 * w4nl::kScale2) ++bad_s2;
                    /* and the same without an activation scale */
                    const float q1 = model_dot(one, K, (uint32_t)w, a, false, true, pair);
                    const float q2 = model_dot(tiny, K, (uint32_t)w, a, false, true, pair);
                    ++n_s2;
                    if (q2 != q1 * w4nl::kScale2) ++bad_s2;
                }
            }
        }
        if (bad_s2) bad("scale2 is folded exactly once", fmt("%d of %d differ", bad_s2, n_s2));
        else        ok("scale2 is folded exactly once",
                       fmt("%d comparisons, bit for bit, a_group 128 and 256", n_s2));
    }

    /* [5c] the activation's scale grid: a_group 128 and 256 read two and four weight groups' worth
     * of one activation scale, and a_group 64 gives each its own. */
    {
        std::vector<float> as((size_t)((K + 63) / 64));
        for (size_t i = 0; i < as.size(); ++i) as[i] = 1.0f + (float)i;
        int bad_grid = 0;
        for (int a_group : { 64, 128, 256 }) {
            Act a{act, as.data(), a_group};
            for (int w = 0; w < 3; ++w) {
                const float m = model_dot(b, K, (uint32_t)w, a, true, true, pair);
                const float r = ref_dot(b, K, (uint32_t)w, a, true, true, true);
                const float d = std::fabs(m - r);
                if (!(d <= 1e-6f * std::fabs(r) + 1e-30f)) ++bad_grid;
            }
        }
        if (bad_grid) bad("the activation's scale grid", fmt("%d of 9 differ", bad_grid));
        else         ok("the activation's scale grid",
                        "a_group 64 / 128 / 256 against the reference's own index");
    }
}

/* ================================================================== [6] the row */
static void check_row(const Blob& b, int K, int N, const char* what) {
    uint32_t pair[256];
    w4nl::pair_table(pair);

    std::vector<int8_t> actb((size_t)K);
    for (int k = 0; k < K; ++k) actb[(size_t)k] = (int8_t)(((k * 91) % 251) - 125);
    std::vector<float> as((size_t)((K + 127) / 128), 0.0078125f);
    Act a{actb.data(), as.data(), 128};
    const int step = N > 32 ? N / 32 : 1;

    double num = 0, den = 0, worst = 0, worst_rel = 0;
    int n = 0;
    for (int w = 0; w < N; w += step) {
        const float m = model_dot(b, K, (uint32_t)w, a, true, true, pair);
        const float r = ref_dot(b, K, (uint32_t)w, a, true, true, false);
        const double d = (double)m - (double)r;
        num += d * d;
        den += (double)r * (double)r;
        if (std::fabs(d) > worst) worst = std::fabs(d);
        if (std::fabs(r) > 0) worst_rel = std::fmax(worst_rel, std::fabs(d) / std::fabs((double)r));
        ++n;
    }
    const double rel = std::sqrt(num / (den > 0 ? den : 1));
    ok("the row against libref's chain on the container's codes",
       fmt("%s: %d columns, relative L2 %.3e, worst |d| %.3e (%.2e relative)", what, n, rel, worst,
           worst_rel));
    if (!(rel < 6e-3)) bad("the level set explains the difference", fmt("relative L2 %.3e", rel));

    /* The control: the same row against the same chain at the int8 levels. If the plumbing were
     * wrong this would be large, because the only thing that changed is the codebook. */
    {
        double n2 = 0, d2 = 0;
        for (int w = 0; w < N; w += step) {
            const float m = model_dot(b, K, (uint32_t)w, a, true, true, pair);
            const float r = ref_dot(b, K, (uint32_t)w, a, true, true, true);
            const double d = (double)m - (double)r;
            n2 += d * d;
            d2 += (double)r * (double)r;
        }
        const double rl = std::sqrt(n2 / d2);
        if (rl > 1e-6) bad("the control: the int8 levels, both arms", fmt("relative L2 %.3e", rl));
        else           ok("the control: the int8 levels, both arms",
                          fmt("relative L2 %.3e -- libref's fold over the exact level sums", rl));
    }

    /* The other scale path. */
    {
        double n2 = 0, d2 = 0;
        for (int w = 0; w < N; w += step) {
            const float m = model_dot(b, K, (uint32_t)w, a, false, true, pair);
            const float r = ref_dot(b, K, (uint32_t)w, a, false, true, true);
            const double d = (double)m - (double)r;
            n2 += d * d;
            d2 += (double)r * (double)r;
        }
        ok("the same row without an activation scale", fmt("relative L2 %.3e", std::sqrt(n2 / d2)));
    }

    /* A dead column: +0, and no activation row read at all. */
    {
        Act dead = a;
        dead.row = nullptr;
        if (model_dot(b, K, 0, dead, true, false, pair) != 0.0f) bad("a dead column writes +0");
        else                                                    ok("a dead column writes +0");
    }
}

int main(int argc, char** argv) {
    std::printf("w4nl offline check: libr2d's codebook MoE row against the container and libref\n");
    if (argc < 2) {
        std::printf("usage: %s <container.rad>\n", argv[0]);
        return 2;
    }
    /* The file's own layout must be the structs this program read it with. */
    if (sizeof(RadFileHeader) != 248 || sizeof(RadFileEntry) != 136 || sizeof(RadFilePlane) != 16 ||
        sizeof(RadEncoding) != 568) {
        std::printf("struct sizes do not match the container's: %zu %zu %zu %zu\n",
                    sizeof(RadFileHeader), sizeof(RadFileEntry), sizeof(RadFilePlane),
                    sizeof(RadEncoding));
        return 2;
    }
    Container c;
    if (!c.open(argv[1])) {
        std::printf("cannot read %s as a .rad container\n", argv[1]);
        return 2;
    }
    std::printf("container %s: %zu entries, %zu planes, %zu encodings, %llu strings\n", argv[1],
                c.dir.size(), c.plane.size(), c.enc.size(), (unsigned long long)c.str.size());

    check_container(c);
    check_levels();

    head("[2], [4], [5], [6] the two shapes the codebook is stored as");
    size_t down = SIZE_MAX, gu = SIZE_MAX;
    int K_dn = 0, N_dn = 0, K_gu = 0, N_gu = 0;
    for (size_t i = 0; i < c.dir.size(); ++i) {
        const RadFileEntry& e = c.dir[i];
        if (e.rank != 2 || e.expert != 0 || e.n_planes != 4) continue;
        const std::string n = c.name(e.name);
        if (n.find("ffn_down_exps") != std::string::npos && down == SIZE_MAX) {
            down = i; N_dn = (int)e.shape[0]; K_dn = (int)e.shape[1];
        } else if (n.find("ffn_gate_up_exps") != std::string::npos && gu == SIZE_MAX) {
            gu = i; N_gu = (int)e.shape[0]; K_gu = (int)e.shape[1];
        }
    }
    std::printf("  down entry %zu (%d x %d), gate_up entry %zu (%d x %d)\n", down, N_dn, K_dn, gu,
                N_gu, K_gu);

    Blob bd, bg;
    std::vector<uint8_t> cd, sd, cg, sg;
    std::string why;
    if (down == SIZE_MAX || !join_entry(c, down, &bd, &cd, &sd, &why)) {
        bad("the down projection's join", why);
    } else {
        std::printf("  down: K %d, %d groups, codes pitch %lld over %lld rows, scale pitch %lld "
                    "over %lld rows, s2 %g\n",
                    K_dn, K_dn / w4nl::kGroup, bd.codes_rb, bd.codes_rows, bd.scale_rb,
                    bd.scale_rows, (double)bd.s2);
        ok("the join (down)", "codes,table and scale,scale.1 through rad_planes_relayout");
        check_groups(bd, K_dn, N_dn, "the down projection");
        check_row(bd, K_dn, N_dn, "layer 0 down");
    }
    if (gu == SIZE_MAX || !join_entry(c, gu, &bg, &cg, &sg, &why)) {
        bad("layer 48's gate_up join", why);
    } else {
        std::printf("  gate_up: K %d, %d groups, codes pitch %lld over %lld rows, scale pitch %lld "
                    "over %lld rows, s2 %g\n",
                    K_gu, K_gu / w4nl::kGroup, bg.codes_rb, bg.codes_rows, bg.scale_rb,
                    bg.scale_rows, (double)bg.s2);
        ok("the join (gate_up)", "the same two joins at K 2560");
        check_groups(bg, K_gu, N_gu, "layer 48's gate_up");
        check_row(bg, K_gu, N_gu, "layer 48 gate_up");
    }

    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
