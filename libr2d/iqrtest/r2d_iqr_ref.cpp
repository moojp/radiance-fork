/* r2d_iqr_ref.cpp -- the scalar reference libr2d's IQR expert GEMM is checked against, before any
 * card runs it. Host C++ only: no HIP, no device, no model.
 *
 *     c++ -std=gnu++20 -O2 -I libr2d -I kernelcommon -I abi -I <radiance include> \
 *         libr2d/iqrtest/r2d_iqr_ref.cpp -o /tmp/r2d_iqr_ref && /tmp/r2d_iqr_ref
 *
 * It is not a second implementation of the kernel: it includes the kernel's own decode
 * (../r2d_iqr_dec.h, whose device branch is the only difference) and the library's own layout hooks
 * (../r2d_iqr_layout.cpp), so what it proves about the bytes is what will run. The *definition* it
 * compares against is written here from libquant's, which is where this form comes from:
 *
 *   - libquant/lq_grid.h, Grid::tcq_*: a trellis (tcq=L) is the codes of a column, one a row, and
 *     row r's value is lut[state_r] with state_r = (state_{r-1} << k | code_r) mod 2^L; each run of
 *     tcq_rows rows is tail-biting, its seam the last ceil(L/k) codes of the run;
 *   - libquant/lq_grid.cpp, grid_tcq_decode: the two loops below are its loops (seed, then walk),
 *     and the value is `(float)code * (row scale * factor)` -- for a computed code, tcq_lut_mad;
 *   - libquant/lq_grid.h, Grid::tcq_mad / rad_iqr_layout.h's mad_value: tcq_code=mad's value of a
 *     state is bytesum((st * A + B) & 0x3F3F3F3F) - 126, the product of the factors' low 24 bits.
 *
 * What it checks, and what it therefore proves:
 *
 *   A  mad_value's byte sum (one v_dot4_i32_i8 on the card) equals the definition's four-term sum,
 *      over every one of the 2^16 states, for several (A, B).
 *   B  the layout hook accepts this form and produces the buffer the kernel's decoder reads: the
 *      declared bytes and dtype word, the aux plane's A and B, and -- element for element, for
 *      every (row, column) and every 16-row tile of the matrix -- the same int8 value the
 *      definition gives, through r2d_iqr_dec.h's row_dwords at every lane group of the block.
 *      This is the check the whole file exists for: the unit's lane segments, the bottom-up code
 *      stream, the per-row bit offset and the continuation into the next unit (including the
 *      run's tail-biting seam) are all wrong until this passes.
 *   C  the scale planes land where the kernel reads them (the row's f32 at 4 * row, the block's at
 *      cf_off + 4 * block) and carry the container's values.
 *   D  one block's arithmetic: the eight lanes' exact sub-sums of one 128-K block, summed, equal
 *      the definition's 128-term integer sum for every output column of a block -- so the split of
 *      a group over the lane group, the dword packing order and the activation's row slice are the
 *      ones the fold assumes.
 *   E  the hook refuses what the kernel would refuse, and the decode is not asked for it.
 *
 * What it does not prove, stated so nobody reads more into it:
 *   - the f32 chain. `fmaf((float)sub, cf * sa, acc)` then `* row_scale` is libr4d's and libr3d's
 *     chain for this form, which no host code here can confirm bit for bit; the reference can only
 *     say the integer it folds is exact (D) and that the scales it folds are the container's (C).
 *     libref cannot settle it either: ref_moe_gemm_q refuses this weight.
 *   - anything about the card: the device branch of r2d_iqr_dec.h (address-space loads), the launch
 *     geometry, occupancy, or the 16-row tiling's L1 cost. See r2d_moe_iqr.hip's header.
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../r2d_iqr_dec.h"        /* the kernel's decode, host branch */
#include "../r2d_iqr_layout.cpp"   /* the library's layout hooks, the real ones */

namespace {

/* ================================================================== a deterministic dice */
uint32_t g_seed = 12345u;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
int rnd8() { return (int)(rnd() % 255u) - 127; }

int g_fail = 0;
void check(bool ok, const char* what, const char* label) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL %-28s %s\n", label, what);
    }
}

/* ================================================================== the definition */
int ref_value(uint32_t st, uint32_t a, uint32_t b) {
    const uint32_t h = (((st & 0xFFFFFFu) * (a & 0xFFFFFFu)) + b) & 0x3F3F3F3Fu;
    return (int)(h & 0xFFu) + (int)((h >> 8) & 0xFFu) + (int)((h >> 16) & 0xFFu) +
           (int)(h >> 24) - 126;
}

/* `B` bits of one row of codes from bit `col * B` (little-endian along the row). */
uint32_t code_at(const uint8_t* row, long long col, int B) {
    const uint64_t o = (uint64_t)col * (uint64_t)B;
    const uint8_t* p = row + (o >> 3);
    const uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (w >> (o & 7u)) & ((1u << B) - 1u);
}

/* libquant's grid_tcq_decode: a run of `run` rows of one column is a tail-biting state chain, and
 * row r's value is its state's. */
void ref_matrix(long long N, long long K, int B, int L, long long run, const uint8_t* codes,
                uint32_t a, uint32_t b, std::vector<int>* out) {
    const uint32_t mask = (1u << L) - 1u;
    const int c0 = (L + B - 1) / B;               /* codes a state spans */
    const long long crow = (K * B + 7) / 8;
    out->assign((size_t)(N * K), 0);
    std::vector<uint32_t> st((size_t)K, 0u);
    for (long long r0 = 0; r0 < N; r0 += run) {
        const long long r1 = (r0 + run < N) ? r0 + run : N;
        for (long long t = r1 - c0; t < r1; ++t)    /* the seam: the run's last codes */
            for (long long c = 0; c < K; ++c)
                st[(size_t)c] = ((st[(size_t)c] << B) | code_at(codes + t * crow, c, B)) & mask;
        for (long long r = r0; r < r1; ++r) {
            for (long long c = 0; c < K; ++c) {
                st[(size_t)c] = ((st[(size_t)c] << B) | code_at(codes + r * crow, c, B)) & mask;
                (*out)[(size_t)(r * K + c)] = ref_value(st[(size_t)c], a, b);
            }
        }
    }
}

uint32_t codes_dtype(int B) {
    static const uint32_t t[] = { 0, 0, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7 };
    return t[B];
}

/* ================================================================== one case */
template <uint32_t B, uint32_t L>
int run_case(long long run, long long N, long long K) {
    char name[64];
    std::snprintf(name, sizeof name, "B%u L%u run%lld N%lld K%lld", (unsigned)B, (unsigned)L, run,
                  N, K);

    const long long nkb = K / 128;
    const int64_t crow = (K * (long long)B + 7) / 8;

    /* ---- the container's planes ------------------------------------------------------------ */
    std::vector<uint8_t> codes((size_t)(N * crow));
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t)rnd();
    std::vector<uint32_t> ab(2);
    ab[0] = 0x00A1B2C3u ^ (uint32_t)(B * 7919u);          /* A: below 2^24 */
    ab[0] &= 0xFFFFFFu;
    ab[1] = (uint32_t)(L * 0x9E3779B9u);
    std::vector<int8_t> table((size_t)1 << L);
    for (long long i = 0; i < (1 << L); ++i) table[(size_t)i] = (int8_t)ref_value((uint32_t)i, ab[0], ab[1]);
    std::vector<float> row_scale((size_t)N), colf((size_t)nkb);
    for (long long r = 0; r < N; ++r) row_scale[(size_t)r] = 0.0005f + (float)(rnd() % 1000u) * 0.00001f;
    for (long long g = 0; g < nkb; ++g) colf[(size_t)g] = 0.5f + (float)(rnd() % 100u) * 0.01f;

    /* The encoding exactly as libquant's grid_encoding builds one for a row-scaled computed
     * trellis: codes, scale, trellis, trellis.mad, scale.col; scheme "trellis", the rotation the
     * dtype string implies. */
    RadEncoding enc;
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "trellis");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", codes_dtype((int)B), 1, 1);
    rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
    const int it = rad_enc_add_table(&enc, "trellis", RAD_I8, (int64_t)1 << L, 1);
    enc.plane[it].block[0] = run;                        /* tcq_rows */
    enc.plane[it].block[1] = 1;                          /* tcq_rb off */
    rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);

    RadTensor pl[5];
    std::memset(pl, 0, sizeof pl);
    auto two = [](RadTensor* t, void* p, uint32_t dt, long long r, long long c) {
        t->data = p;
        t->dtype = dt;
        t->rank = 2;
        t->shape[0] = r; t->shape[1] = c;
        t->stride[0] = c; t->stride[1] = 1;
    };
    two(&pl[0], codes.data(), codes_dtype((int)B), N, K);
    two(&pl[1], row_scale.data(), RAD_F32, N, 1);
    two(&pl[2], table.data(), RAD_I8, (int64_t)1 << L, 1);
    two(&pl[3], ab.data(), RAD_U32, 2, 1);
    two(&pl[4], colf.data(), RAD_F32, 1, nkb);
    const int sel[5] = { 0, 1, 2, 3, 4 };

    RadParam ps[4] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                       RAD_STR("dtype", "i8a8h") };

    /* ---- the weight ---------------------------------------------------------------------- */
    RadLayout lay;
    std::memset(&lay, 0, sizeof lay);
    const int rc = r2d_rad_layout_moe_iqr(ps, 4, 2, &enc, sel, pl, 5, &lay);
    check(rc == RAD_OK, "layout accepted", name);
    if (rc != RAD_OK) return 1;
    uint32_t lrun = 0;
    while ((1ll << lrun) < run) ++lrun;
    const rad_gpu_iqr::Form f{ rad_gpu_iqr::kTrellisMad, B, 0, L, 0, rad_gpu_iqr::kRowF32,
                               lrun, 0 };
    check(lay.dtype == (r2d_iqr::R2D_DT_IQR_W | rad_gpu_iqr::word(f)), "weight dtype is the word", name);
    check(lay.bytes == rad_gpu_iqr::weight_bytes(f, N, K), "weight bytes", name);
    check(lay.shape[0] == N && lay.shape[1] == K, "weight shape", name);

    std::vector<uint8_t> w((size_t)lay.bytes, 0);
    check(r2d_rad_relayout_moe_iqr(ps, 4, 2, &enc, sel, pl, 5, w.data(), lay.bytes) == RAD_OK,
          "relayout", name);
    const uint32_t* wab = (const uint32_t*)(w.data() + rad_gpu_iqr::aux_off(f, N, K));
    check(wab[0] == ab[0] && wab[1] == ab[1], "aux plane is A, B", name);

    /* ---- B: every value, through the kernel's own decode --------------------------------- */
    std::vector<int> ref;
    ref_matrix(N, K, (int)B, (int)L, run, codes.data(), ab[0], ab[1], &ref);
    const uint32_t ub = (uint32_t)rad_gpu_iqr::unit_bytes(f);
    const uint32_t run_tiles = (uint32_t)(run / 16);
    long long bad = 0, total = 0;
    for (long long rt = 0; rt < N / 16; ++rt) {
        const uint32_t rp = (uint32_t)((rt % run_tiles == 0) ? rt + run_tiles - 1 : rt - 1);
        for (long long kb = 0; kb < nkb; ++kb) {
            const uint8_t* unit = w.data() + (size_t)(rt * nkb + kb) * ub;
            const uint8_t* up   = w.data() + (size_t)(rp * nkb + kb) * ub;
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t kl = 0; kl < 8; ++kl) {
                    uint32_t bw[4];
                    r2d_iqr_dev::row_dwords<B, L>(unit, up, 4u * kl, r, ab[0], ab[1], bw);
                    for (uint32_t j = 0; j < 4; ++j)
                        for (uint32_t i = 0; i < 4; ++i) {
                            const int got = (int8_t)((bw[j] >> (8u * i)) & 0xFFu);
                            const long long rr = rt * 16 + r;
                            const long long cc = kb * 128 + kl * 16 + j * 4 + i;
                            ++total;
                            if (got != ref[(size_t)(rr * K + cc)]) {
                                if (bad < 4)
                                    std::printf("  value r%lld c%lld: %d != %d\n", rr, cc, got,
                                                ref[(size_t)(rr * K + cc)]);
                                ++bad;
                            }
                        }
                }
            }
        }
    }
    check(bad == 0, "decode == definition", name);
    std::printf("  %-28s %6lld values\n", name, total);

    /* ---- C: the scales the kernel reads -------------------------------------------------- */
    /* The scale operand takes the scale planes alone (RadWeightDecl::planes' scale view), the
     * weight operand the code ones: two selections of one encoding. */
    RadTensor spl[2] = { pl[1], pl[4] };
    const int ssel[2] = { 1, 4 };
    RadLayout slay;
    std::memset(&slay, 0, sizeof slay);
    check(r2d_rad_layout_moe_iqr(ps, 4, 3, &enc, ssel, spl, 2, &slay) == RAD_OK, "scale layout", name);
    check(slay.bytes == rad_gpu_iqr::scale_bytes(f, N, K), "scale bytes", name);
    std::vector<uint8_t> s((size_t)slay.bytes, 0);
    check(r2d_rad_relayout_moe_iqr(ps, 4, 3, &enc, ssel, spl, 2, s.data(), slay.bytes) == RAD_OK,
          "scale relayout", name);
    {
        const float* rs = (const float*)s.data();
        const float* cf = (const float*)(s.data() + rad_gpu_iqr::cf_off(f, N, K));
        long long sbad = 0;
        for (long long r = 0; r < N; ++r) sbad += rs[r] != row_scale[(size_t)r];
        for (long long g = 0; g < nkb; ++g) sbad += cf[g] != colf[(size_t)g];
        check(sbad == 0, "row and block scales", name);
    }

    /* ---- D: one block's exact sub-sums --------------------------------------------------- */
    {
        std::vector<int8_t> act((size_t)K);
        for (long long k = 0; k < K; ++k) act[(size_t)k] = (int8_t)rnd8();
        long long dbad = 0;
        for (long long g = 0; g < nkb; g += nkb - 1) {
            for (uint32_t col = 0; col + 16 <= 32; ++col) {   /* one block of 32 columns a tile pair */
                const uint32_t rt = col / 16, r = col % 16;
                const uint32_t rp = (rt % run_tiles == 0) ? rt + run_tiles - 1 : rt - 1;
                const uint8_t* unit = w.data() + (size_t)(rt * nkb + g) * ub;
                const uint8_t* up   = w.data() + (size_t)(rp * nkb + g) * ub;
                int64_t sub = 0;
                for (uint32_t kl = 0; kl < 8; ++kl) {
                    uint32_t bw[4];
                    r2d_iqr_dev::row_dwords<B, L>(unit, up, 4u * kl, r, ab[0], ab[1], bw);
                    int32_t gi = 0;
                    for (uint32_t j = 0; j < 4; ++j) {
                        const int8_t* ap = act.data() + g * 128 + kl * 16 + j * 4;
                        uint32_t aw = 0;
                        for (uint32_t i = 0; i < 4; ++i)
                            aw |= (uint32_t)(uint8_t)ap[i] << (8u * i);
                        gi = sdot4_i8x4(aw, bw[j], gi);
                    }
                    sub += gi;
                }
                int64_t want = 0;
                for (long long k = 0; k < 128; ++k)
                    want += (long long)act[(size_t)(g * 128 + k)] *
                            (long long)ref[(size_t)(col * K + g * 128 + k)];
                if (sub != want) {
                    if (dbad < 2)
                        std::printf("  sub block %lld col %u: %lld != %lld\n", (long long)g, col,
                                    (long long)sub, (long long)want);
                    ++dbad;
                }
                check(want > -(1ll << 23) && want < (1ll << 23), "sub fits f32's exact range", name);
            }
        }
        check(dbad == 0, "8-lane sub-sums", name);
    }
    return 0;
}

/* ================================================================== the refusals */
void refusals() {
    const char* label = "refusal";
    long long N = 256, K = 256;
    const long long nkb = K / 128;
    std::vector<uint8_t> codes(256 * 256 / 2, 0);
    std::vector<int8_t> table(1 << 16, 0);
    std::vector<uint32_t> ab(2);
    ab[0] = 0x12345u; ab[1] = 7u;
    std::vector<float> rs(256, 1.0f), cf((size_t)nkb, 1.0f);
    RadTensor pl[5];
    std::memset(pl, 0, sizeof pl);
    auto two = [](RadTensor* t, void* p, uint32_t dt, long long r, long long c) {
        t->data = p; t->dtype = dt; t->rank = 2;
        t->shape[0] = r; t->shape[1] = c; t->stride[0] = c; t->stride[1] = 1;
    };
    two(&pl[0], codes.data(), RAD_U4, N, K);
    two(&pl[1], rs.data(), RAD_F32, N, 1);
    two(&pl[2], table.data(), RAD_I8, 1 << 16, 1);
    two(&pl[3], ab.data(), RAD_U32, 2, 1);
    two(&pl[4], cf.data(), RAD_F32, 1, nkb);
    const int sel[5] = { 0, 1, 2, 3, 4 };
    RadParam ps[4] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                       RAD_STR("dtype", "i8a8h") };
    auto refuses = [&](const char* what, const RadEncoding* e, int nsel, const RadParam* p, int np,
                       const RadTensor* planes, int npl, const int* s) {
        RadLayout out;
        std::memset(&out, 0, sizeof out);
        const int rc = r2d_rad_layout_moe_iqr(p, np, 2, e, s, planes, npl, &out);
        check(rc == RAD_E_DTYPE, what, label);
    };

    RadEncoding ok;
    rad_enc_clear(&ok);
    rad_enc_copy_str(ok.scheme, "trellis");
    rad_enc_copy_str(ok.transform, "fwht128");
    rad_enc_add_plane(&ok, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&ok, "scale", RAD_F32, 1, 0);
    const int it = rad_enc_add_table(&ok, "trellis", RAD_I8, 1 << 16, 1);
    ok.plane[it].block[0] = 128; ok.plane[it].block[1] = 1;
    rad_enc_add_table(&ok, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&ok, "scale.col", RAD_F32, 0, 128);
    {   /* the positive control: this one is accepted */
        RadLayout out;
        std::memset(&out, 0, sizeof out);
        check(r2d_rad_layout_moe_iqr(ps, 4, 2, &ok, sel, pl, 5, &out) == RAD_OK, "accepted", label);
    }
    {   /* a plain int8 expert: two planes, bf16 scale, no trellis -- the row that reads it has no
         * layout hook, and this one must not claim it */
        RadEncoding e;
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "affine");
        rad_enc_copy_str(e.transform, "fwht128");
        rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
        RadTensor p2[2] = { pl[0], pl[1] };
        p2[0].dtype = RAD_I8;
        p2[1].dtype = RAD_BF16;
        const int s2[2] = { 0, 1 };
        refuses("plain int8 is not this row", &e, 2, ps, 4, p2, 2, s2);
    }
    {   /* seven-bit codes: the layout would accept the shape, no libr2d kernel decodes it */
        RadEncoding e = ok;
        e.plane[0].dtype = RAD_U7;
        refuses("B=7 not built", &e, 5, ps, 4, pl, 5, sel);
    }
    {   /* L = 12: a table trellis, not a computed one */
        std::vector<int8_t> small(1 << 12, 0);
        RadEncoding e = ok;
        e.plane[2].extent[0] = 1 << 12;
        RadTensor p5[5];
        std::memcpy(p5, pl, sizeof p5);
        two(&p5[2], small.data(), RAD_I8, 1 << 12, 1);
        RadLayout out;
        std::memset(&out, 0, sizeof out);
        check(r2d_rad_layout_moe_iqr(ps, 4, 2, &e, sel, p5, 5, &out) == RAD_E_DTYPE,
              "L=12 (table trellis) not built", label);
    }
    {   /* the unrotated spelling of the same bytes: dtype says no rotation, transform says fwht128 */
        RadParam p2[4] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                           RAD_STR("dtype", "i8a8") };
        refuses("dtype/transform disagree", &ok, 5, p2, 4, pl, 5, sel);
    }
    {   /* N not a whole number of runs */
        RadParam p2[4] = { RAD_INT("N", 192), RAD_INT("K", K), RAD_INT("group", 128),
                           RAD_STR("dtype", "i8a8h") };
        RadLayout out;
        std::memset(&out, 0, sizeof out);
        check(r2d_rad_layout_moe_iqr(p2, 4, 2, &ok, sel, pl, 5, &out) == RAD_E_SHAPE,
              "N not whole runs", label);
    }
    {   /* group 64: this form's block is 128 of K */
        RadParam p2[4] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 64),
                           RAD_STR("dtype", "i8a8h") };
        RadLayout out;
        std::memset(&out, 0, sizeof out);
        check(r2d_rad_layout_moe_iqr(p2, 4, 2, &ok, sel, pl, 5, &out) != RAD_OK,
              "group 64 refused", label);
    }
}

/* ================================================================== the value, exhaustively */
void value_enumeration() {
    const uint32_t ab[3][2] = { { 0x00A1B2C3u, 0xDEADBEEFu }, { 0x00FFFFFFu, 1u }, { 1u, 0u } };
    long long bad = 0;
    for (int c = 0; c < 3; ++c)
        for (uint32_t st = 0; st < (1u << 16); ++st)
            bad += r2d_iqr_dev::mad_value(st, ab[c][0], ab[c][1]) != ref_value(st, ab[c][0], ab[c][1]);
    check(bad == 0, "byte-sum dot == four-term sum", "values x 196608");
    std::printf("  values      %6d states x 3 (A, B)\n", 1 << 16);
}

template <uint32_t B, uint32_t L>
void every_run() {
    const long long runs[] = { 128, 256, 512, 1024 };
    for (long long run : runs) {
        run_case<B, L>(run, run, 256);
        if (B == 4 && L == 16 && run == 128) run_case<B, L>(run, 2 * run, 256);   /* two runs */
    }
}

}  /* namespace */

int main() {
    std::printf("r2d_iqr_ref: the IQR trellis decode against its own definition\n");
    value_enumeration();
#define R2D_IQR_REF_CASE(b, l) every_run<b, l>();
    R2D_IQR_MOE_FORMS(R2D_IQR_REF_CASE)
#undef R2D_IQR_REF_CASE
    refusals();
    if (g_fail) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("ok: every check passed\n");
    return 0;
}
