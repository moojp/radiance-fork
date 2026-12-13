/* gen_moe_iqr.hip -- moe_gemm_q over experts stored as IQR-V4 weights, on any AMD GPU.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T          (libref/ref_moe.cpp's moe_gemm_impl)
 *
 * with e(i) the expert whose offset range holds sorted row i, row(i) = sorted_tok[i] / top_k
 * (a_order token) or i (sorted), rows below off[0] untouched, a dropped slot or a row past
 * off[n_expert] zero, and output column pp * (N / parts) + j taken from weight row pp * fc + j of
 * the expert (fc = its rows / parts; a part's columns past a narrower class's fc are zero).
 *
 * The weights are the computed trellis (libquant's tcq_code=mad) under one f32 scale a row and an
 * f32 factor a 128-K block, as libr4d / libhalo / libr3d store them (kernelcommon/rad_gpu_iqr.h,
 * laid out by gen_iqr_layout.cpp through the shared kernelcommon/rad_iqr_layout.h): 16-row x
 * 128-K units of 32 lane segments, lane l holding columns 4l .. 4l + 3 for the tile's 16 rows,
 * each column's codes bottom-up and continued by the first codes of the same column in the tile
 * above (tail-biting over a run). Row r's state is L bits of that stream from its own code; its
 * int8 value is bytesum((state * A + B) mod 2^32 & 0x3F3F3F3F) - 126.
 *
 * Those libraries decode with WMMA and DPP row reductions. This one uses one integer dot4 a
 * (weight, row): the masked hash bytes against the activation byte replicated, which is
 * (w + 126) * x, with -126 * x folded in once a row and 128-K block for all sixteen weight rows
 * (v_dot4_i32_i8 on gfx906, v_dot4c on gfx908/gfx103x, v_dot4_i32_iu8 on gfx11/gfx12), plus
 * plain loads and 32-lane xor shuffles. A 32-lane group decodes a unit where it reads it, for each of up
 * to four sorted rows of one expert that share it, and the eight groups of a workgroup take eight
 * 16-row weight tiles. The kernel is instantiated per (code bits, state bits), so every bit
 * position of the decode is a constant and the code words stay in registers. Each (row, 128-K block)
 * sum is exact in int32 and folded under the
 * activation's scale times the block's factor in f32; the row's own scale meets the sum at the
 * store. The product agrees with libref to f32 rounding (summation order), not bit for bit.
 */
#include "gen_plugin.h"
#include "gen_common.h"
#include "rad_gpu_iqr.h"

#include <cstdint>
#include <cstring>
#include <utility>

namespace {

using namespace rad_gpu_iqr;

constexpr int kGroups = 8;            /* weight tiles a workgroup */
constexpr int kRows = 4;              /* sorted rows a workgroup, when runs can share a tile */

struct Cls {
    /* Entry j = expert (j << cshift | q): through a device table of pointers when the operand is
     * one (RAD_WTAB, stride[0] == 0, the engine's form), else at base + j * the byte stride (a
     * stacked [experts, ...] tensor, the form rad-kbench hands over). */
    const void* const* w;             /* codes */
    const void* const* s;             /* scales */
    long long wstr, sstr;             /* bytes between entries; 0 = w / s are tables */
    int n, k, fc;
};

struct MoeP {
    /* The classes as scalars, not an array: a kernel argument indexed at run time is copied to
     * scratch. Class q's entry j is expert (j << cshift | q). */
    const void* const* w0; const void* const* w1; const void* const* w2; const void* const* w3;
    const void* const* s0; const void* const* s1; const void* const* s2; const void* const* s3;
    long long ws0, ws1, ws2, ws3, ss0, ss1, ss2, ss3;
    int n0, n1, n2, n3, k0, k1, k2, k3, fc0, fc1, fc2, fc3;
    const int8_t* a; long a_ld;       /* [AR, K] int8 */
    const float* as; long as_ld;      /* [AR, K / a_group] */
    const int32_t* sorted;
    const int32_t* off;
    uint16_t* y; long y_ld;           /* [T, N] bf16 */
    long T, AR;
    int N, fy, n_expert, top_k, cshift, a_sorted, a_shift, run_tiles, parts;
};

/* n bits (n <= 25) of a dword array from bit `pos`; every argument a compile-time constant once
 * the decode loops unroll, so the arrays stay in registers. */
template <uint32_t POS, uint32_t N, uint32_t ND>
__device__ __forceinline__ uint32_t bits_at(const uint32_t (&d)[ND]) {
    constexpr uint32_t i = POS >> 5, s = POS & 31u;
    const uint64_t w = (uint64_t)d[i] | (uint64_t)(i + 1 < ND ? d[i + 1 < ND ? i + 1 : i] : 0u) << 32;
    return (uint32_t)(w >> s) & ((1u << N) - 1u);
}

/* A state's four masked hash bytes: the weight is their sum less 126. */
__device__ __forceinline__ uint32_t mad_hash(uint32_t st, uint32_t A, uint32_t Bc) {
    return (st * A + Bc) & 0x3F3F3F3Fu;
}

/* c + the four hash bytes (0..63) . the four signed bytes of xr. With xr an activation byte
 * replicated, that is c + (w + 126) * x exactly, so w * x is one dot4 and a correction of
 * -126 * x shared by every weight row (Vega 20 has v_dot4_i32_i8, RDNA2 its v_dot4c form, gfx11
 * and gfx12 the mixed-sign v_dot4_i32_iu8). */
__device__ __forceinline__ int dot4_acc(uint32_t h, uint32_t xr, int c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(false, (int)h, true, (int)xr, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4((int)h, (int)xr, c, false);
#else
    return c + (int)(h & 0xFFu) * (int8_t)xr + (int)((h >> 8) & 0xFFu) * (int8_t)(xr >> 8) +
           (int)((h >> 16) & 0xFFu) * (int8_t)(xr >> 16) + (int)(h >> 24) * (int8_t)(xr >> 24);
#endif
}

/* Tile row q's state of the lane's column C: L bits of the column's stream from its code
 * 15 - q (the codes run bottom-up), the stream being the column's own 16 B bits and then the
 * first bits of the same column in the tile above. */
template <uint32_t B, uint32_t L, uint32_t C, uint32_t Q>
__device__ __forceinline__ uint32_t trellis_state(const uint32_t (&own)[2 * B],
                                                  const uint32_t (&up)[2 * B]) {
    constexpr uint32_t CB = 16u * B, base = C * CB, o = (15u - Q) * B;
    if constexpr (o + L <= CB) {
        return bits_at<base + o, L>(own);
    } else {
        constexpr uint32_t n0 = CB - o;
        return bits_at<base + o, n0>(own) | bits_at<base, L - n0>(up) << n0;
    }
}

/* Class q of the launch's experts, picked by select. */
template <typename T>
__device__ __forceinline__ T pick4(int q, T a, T b, T c, T d) {
    return q == 0 ? a : q == 1 ? b : q == 2 ? c : d;
}
__device__ __forceinline__ Cls cls_at(const MoeP& P, int q) {
    Cls c;
    c.w = pick4(q, P.w0, P.w1, P.w2, P.w3);
    c.s = pick4(q, P.s0, P.s1, P.s2, P.s3);
    c.wstr = pick4(q, P.ws0, P.ws1, P.ws2, P.ws3);
    c.sstr = pick4(q, P.ss0, P.ss1, P.ss2, P.ss3);
    c.n = pick4(q, P.n0, P.n1, P.n2, P.n3);
    c.k = pick4(q, P.k0, P.k1, P.k2, P.k3);
    c.fc = pick4(q, P.fc0, P.fc1, P.fc2, P.fc3);
    return c;
}

/* Row i's expert (or -1 for a zero row, -2 for a row this call leaves alone) and its activation
 * row, as libref's moe_gemm_impl decides them. */
struct RowEx { int e; long tok; };
__device__ __forceinline__ RowEx row_expert(const MoeP& P, long i) {
    if (i >= P.T) return { -2, 0 };
    const int32_t row_lo = P.off[0], row_hi = P.off[P.n_expert];
    if (i < row_lo) return { -2, 0 };
    const int32_t flat = P.sorted[i];
    if (flat < 0 || i >= row_hi) return { -1, 0 };
    int lo = 0, hi = P.n_expert;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (P.off[mid] <= i) lo = mid; else hi = mid;
    }
    const long t = P.a_sorted ? i : (long)flat / P.top_k;
    if (t >= P.AR) return { -1, 0 };
    return { lo, t };
}

/* acc[r][Q] += the lane's four columns of tile row Q against row r's four activation bytes:
 * four dot4s from the row's -126 * (x0 + x1 + x2 + x3), exact in int32. */
template <uint32_t B, uint32_t L, int R, uint32_t Q>
__device__ __forceinline__ void row_dot(const uint32_t (&own)[2 * B], const uint32_t (&up)[2 * B],
                                        uint32_t A, uint32_t Bc, const uint32_t (&xr)[R][4],
                                        const int (&corr)[R], const float (&sa)[R],
                                        int r0, int r1, float (&acc)[R][16]) {
    const uint32_t h0 = mad_hash(trellis_state<B, L, 0, Q>(own, up), A, Bc);
    const uint32_t h1 = mad_hash(trellis_state<B, L, 1, Q>(own, up), A, Bc);
    const uint32_t h2 = mad_hash(trellis_state<B, L, 2, Q>(own, up), A, Bc);
    const uint32_t h3 = mad_hash(trellis_state<B, L, 3, Q>(own, up), A, Bc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < r0 || r >= r1) continue;
        const int d = dot4_acc(h3, xr[r][3],
                      dot4_acc(h2, xr[r][2], dot4_acc(h1, xr[r][1], dot4_acc(h0, xr[r][0], corr[r]))));
        acc[r][Q] = __fadd_rn(acc[r][Q], __fmul_rn((float)d, sa[r]));
    }
}

template <uint32_t B, uint32_t L, int R, uint32_t... Q>
__device__ __forceinline__ void tile_dot(const uint32_t (&own)[2 * B], const uint32_t (&up)[2 * B],
                                         uint32_t A, uint32_t Bc, const uint32_t (&xr)[R][4],
                                         const int (&corr)[R], const float (&sa)[R],
                                         int r0, int r1, float (&acc)[R][16],
                                         std::integer_sequence<uint32_t, Q...>) {
    (row_dot<B, L, R, Q>(own, up, A, Bc, xr, corr, sa, r0, r1, acc), ...);
}

/* R sorted rows a workgroup. kRows lets a run of rows with one expert share each decoded unit;
 * 1 is for calls whose rows are mostly one an expert (a decode step: top_k rows a token, each
 * its own expert), where a four-row workgroup would walk four experts one after another and the
 * grid would hold a quarter of the workgroups. Each row's sums are the same either way. */
template <uint32_t B, uint32_t L, int R>
__global__ __launch_bounds__(kGroups * 32) void moe_iqr_kernel(MoeP P) {
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long i0 = (long)blockIdx.x * R;
    /* The output tile this group writes: tile ot of the widest class's N columns. */
    const int ot = (int)blockIdx.y * kGroups + grp;
    const int ncol = ot * 16;

    int ex[R];
    long tk[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const RowEx x = row_expert(P, i0 + r);
        ex[r] = x.e;
        tk[r] = x.tok;
    }

    /* Zero rows, and each part's columns past a narrower expert's rows. */
    if (ncol < P.N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (ex[r] == -2) continue;
            uint16_t* yr = P.y + (i0 + r) * P.y_ld + ncol;
            if (ex[r] == -1) {
                if (lane < 16) yr[lane] = 0;
                continue;
            }
            const int fc = cls_at(P, ex[r] & ((1 << P.cshift) - 1)).fc;
            const int j = (ncol + lane) % P.fy;
            if (lane < 16 && j >= fc) yr[lane] = 0;
        }
    }
    if (ncol >= P.N) return;

    constexpr uint32_t seg = 8u * B;             /* a lane segment's bytes */
    constexpr uint32_t ub = 256u * B;            /* a unit's bytes */

    /* Each run of rows sharing an expert, in order. ex[] is read through a select so it stays
     * in registers (a runtime index would put it in scratch). */
    for (int r0 = 0; r0 < R;) {
        int e = ex[0];
#pragma unroll
        for (int j = 1; j < R; ++j) e = r0 == j ? ex[j] : e;
        /* r1: the first row past r0 whose expert differs */
        int r1 = R;
#pragma unroll
        for (int j = R - 1; j > 0; --j)
            if (j > r0 && ex[j] != e) r1 = j;
        if (e < 0) { r0 = r1; continue; }

        const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
        const int idx = e >> P.cshift;
        const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                                  : (const uint8_t*)C.w[idx];
        const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                                  : (const uint8_t*)C.s[idx];
        const int nkb = C.k / 128;
        /* Output column ncol + q of a part is weight row pp * fc + j. */
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        if (j0 >= C.fc) { r0 = r1; continue; }   /* zeroed above */
        const int wr0 = pp * C.fc + j0;          /* a multiple of 16: fc and fy are */
        const int rt = wr0 / 16;
        const int rp = rt % P.run_tiles == 0 ? rt + P.run_tiles - 1 : rt - 1;

        const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
        const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
        const uint32_t A = ab[0], Bc = ab[1];
        const float* rs = (const float*)S;
        const float* cf = (const float*)(S + cf_off(f, C.n, C.k));

        float acc[R][16];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 16; ++q) acc[r][q] = 0.0f;

        for (int kb = 0; kb < nkb; ++kb) {
            uint32_t own[2 * B], up[2 * B];
            const uint32_t* po = (const uint32_t*)(W + ((size_t)rt * nkb + kb) * ub + lane * seg);
            const uint32_t* pu = (const uint32_t*)(W + ((size_t)rp * nkb + kb) * ub + lane * seg);
#pragma unroll
            for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }

            /* Each row's four activation bytes of this block and its scale times the block's
             * factor. */
            uint32_t xr[R][4];   /* each activation byte replicated into a word */
            int corr[R];         /* -126 * the four bytes' sum */
            float sa[R];
            const float f_kb = cf[kb];
            const int kk = kb * 128 + lane * 4;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                xr[r][0] = xr[r][1] = xr[r][2] = xr[r][3] = 0u;
                corr[r] = 0;
                sa[r] = 0.0f;
                if (r < r0 || r >= r1) continue;
                const long t = tk[r];
                const uint32_t aw = *(const uint32_t*)(P.a + t * P.a_ld + kk);
                xr[r][0] = (aw & 0xFFu) * 0x01010101u;
                xr[r][1] = ((aw >> 8) & 0xFFu) * 0x01010101u;
                xr[r][2] = ((aw >> 16) & 0xFFu) * 0x01010101u;
                xr[r][3] = (aw >> 24) * 0x01010101u;
                corr[r] = -126 * ((int)(int8_t)(aw & 0xFFu) + (int)(int8_t)((aw >> 8) & 0xFFu) +
                                  (int)(int8_t)((aw >> 16) & 0xFFu) + (int)(int8_t)(aw >> 24));
                sa[r] = __fmul_rn(P.as[t * P.as_ld + (kk >> P.a_shift)], f_kb);
            }
            tile_dot<B, L, R>(own, up, A, Bc, xr, corr, sa, r0, r1, acc,
                           std::make_integer_sequence<uint32_t, 16>{});
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < r0 || r >= r1) continue;
            uint16_t* yr = P.y + (i0 + r) * P.y_ld + ncol;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const float sum = gen_wave_sum32(acc[r][q]);
                if (lane == q) yr[q] = gen_f2bf(__fmul_rn(sum, rs[wr0 + q]));
            }
        }
        r0 = r1;
    }
}

int launch(const RadArgs* a, RadStream stream, int ncls) {
    const RadTensor* Aq = gen_opt(a, 0);
    const RadTensor* As = gen_opt(a, 1);
    const RadTensor* sorted = gen_opt(a, 4);
    const RadTensor* off = gen_opt(a, 5);
    const RadTensor* Wc[4] = { gen_opt(a, 2), gen_opt(a, 6), ncls == 4 ? gen_opt(a, 8) : nullptr,
                               ncls == 4 ? gen_opt(a, 10) : nullptr };
    const RadTensor* Wsc[4] = { gen_opt(a, 3), gen_opt(a, 7), ncls == 4 ? gen_opt(a, 9) : nullptr,
                                ncls == 4 ? gen_opt(a, 11) : nullptr };
    const RadTensor* Y = gen_opt(a, ncls == 4 ? 12 : 8);
    if (!Aq || !As || !sorted || !off || !Y || !Aq->data || !As->data || !sorted->data ||
        !off->data || !Y->data)
        return GEN_NO(RAD_E_INVAL);
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(sorted) || !gen_contig(off)) return GEN_NO(RAD_E_STRIDE);

    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" },
                                           { "N_3", "K_3" } };
    long long Nc[4], Kc[4];
    Nc[0] = gen_geti_or(a, "N", 0);
    Kc[0] = gen_geti_or(a, "K", 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = gen_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", Nc[0]);
        Kc[q] = gen_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", Kc[0]);
    }
    const long long parts = gen_geti_or(a, "parts", 1);
    const long long n_expert = gen_geti_or(a, "n_expert", 0);
    const long long top_k = gen_geti_or(a, "top_k", 0);
    if (parts <= 0 || parts > 255 || n_expert <= 0 || n_expert > 4096 || top_k <= 0)
        return GEN_NO(RAD_E_SHAPE);
    if (gen_geti_or(a, "group", 128) != 128) return GEN_NO(RAD_E_SHAPE);
    const long long a_group = gen_geti_or(a, "a_group", 128);
    if (a_group != 128 && a_group != 256) return GEN_NO(RAD_E_UNSUPPORTED);

    const uint32_t wdt = Wc[0] ? Wc[0]->dtype : 0u;
    if (!is_weight_dtype(wdt)) return GEN_NO(RAD_E_DTYPE);
    const uint32_t wd = wdt & kWordMask;
    const Form fm = form(wd);
    if (fm.kind != kTrellisMad || fm.scale != kRowF32 || fm.lrb != 0 || fm.lrun < 4 ||
        fm.bits < 2 || fm.bits > 7 || fm.L < fm.bits || fm.L > 16)
        return GEN_NO(RAD_E_DTYPE);
    const long long run = 1LL << fm.lrun;

    MoeP P{};
    Cls cl[4]{};
    long long N = 0, K = 0;
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = (n_expert + ncls - 1 - q) / ncls;
        if (!Wc[q] || !Wsc[q] || Nc[q] <= 0 || Kc[q] <= 0) return GEN_NO(RAD_E_INVAL);
        if (Wc[q]->dtype != wdt || Wsc[q]->dtype != (RAD_GPU_DT_IQR_S | wd))
            return GEN_NO(RAD_E_DTYPE);
        /* One entry an expert: a pointer table or a stacked tensor (see Cls). */
        if (Wc[q]->rank != 3 || Wsc[q]->rank != 3 || Wc[q]->shape[0] < cnt ||
            Wsc[q]->shape[0] < cnt || (cnt > 0 && (!Wc[q]->data || !Wsc[q]->data)))
            return GEN_NO(RAD_E_SHAPE);
        long long str[2] = { 0, 0 };
        const RadTensor* ws[2] = { Wc[q], Wsc[q] };
        /* The IQR dtypes are plugin-private (rad_dtype_bits answers 0), so a stacked entry is
         * one expert's stored bytes, as the layout hook sized it. */
        const long long ent[2] = { weight_bytes(fm, Nc[q], Kc[q]), scale_bytes(fm, Nc[q], Kc[q]) };
        for (int i = 0; i < 2; ++i) {
            if (ws[i]->stride[0] == 0) continue;
            if (ws[i]->stride[0] < 0) return GEN_NO(RAD_E_STRIDE);
            const long long bits = rad_dtype_bits(ws[i]->dtype);
            if (bits > 0 && (bits * ws[i]->stride[0]) % 8) return GEN_NO(RAD_E_STRIDE);
            str[i] = bits > 0 ? bits * ws[i]->stride[0] / 8 : ent[i];
        }
        cl[q].wstr = str[0];
        cl[q].sstr = str[1];
        /* A part is whole 16-row tiles and whole trellis runs; K whole 128s and scale groups. */
        if (Kc[q] % a_group || Kc[q] % 128 || Nc[q] % (16 * parts) || (Nc[q] / parts) % run)
            return GEN_NO(RAD_E_SHAPE);
        cl[q].w = (const void* const*)Wc[q]->data;
        cl[q].s = (const void* const*)Wsc[q]->data;
        cl[q].n = (int)Nc[q];
        cl[q].k = (int)Kc[q];
        cl[q].fc = (int)(Nc[q] / parts);
        if (Nc[q] > N) N = Nc[q];
        if (Kc[q] > K) K = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) cl[q] = cl[0];
    P.w0 = cl[0].w; P.w1 = cl[1].w; P.w2 = cl[2].w; P.w3 = cl[3].w;
    P.s0 = cl[0].s; P.s1 = cl[1].s; P.s2 = cl[2].s; P.s3 = cl[3].s;
    P.ws0 = cl[0].wstr; P.ws1 = cl[1].wstr; P.ws2 = cl[2].wstr; P.ws3 = cl[3].wstr;
    P.ss0 = cl[0].sstr; P.ss1 = cl[1].sstr; P.ss2 = cl[2].sstr; P.ss3 = cl[3].sstr;
    P.n0 = cl[0].n; P.n1 = cl[1].n; P.n2 = cl[2].n; P.n3 = cl[3].n;
    P.k0 = cl[0].k; P.k1 = cl[1].k; P.k2 = cl[2].k; P.k3 = cl[3].k;
    P.fc0 = cl[0].fc; P.fc1 = cl[1].fc; P.fc2 = cl[2].fc; P.fc3 = cl[3].fc;
    if (N % (16 * parts)) return GEN_NO(RAD_E_SHAPE);

    long long T = 0, AR = 0, Ms = 0;
    const long long y_ld = gen_rows_pitch(Y, N, &T);
    const long long a_ld = gen_rows_pitch(Aq, K, &AR);
    const long long as_ld = gen_rows_pitch(As, K / a_group, &Ms);
    if (y_ld < 0 || a_ld < 0 || as_ld < 0 || T <= 0 || AR <= 0 || Ms < AR)
        return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(sorted) < T || gen_numel(off) < n_expert + 1) return GEN_NO(RAD_E_SHAPE);
    const char* ord = gen_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return GEN_NO(RAD_E_UNSUPPORTED);
    /* The activation holds every row the output's rows read (libr4d's rule). */
    if (AR < (a_sorted ? T : (T + top_k - 1) / top_k)) return GEN_NO(RAD_E_SHAPE);
    if (T > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    P.a = (const int8_t*)Aq->data; P.a_ld = (long)a_ld;
    P.as = (const float*)As->data; P.as_ld = (long)as_ld;
    P.sorted = (const int32_t*)sorted->data;
    P.off = (const int32_t*)off->data;
    P.y = (uint16_t*)Y->data; P.y_ld = (long)y_ld;
    P.T = (long)T; P.AR = (long)AR;
    P.N = (int)N; P.fy = (int)(N / parts); P.parts = (int)parts;
    P.n_expert = (int)n_expert; P.top_k = (int)top_k;
    P.cshift = ncls == 4 ? 2 : 1;
    P.a_sorted = a_sorted ? 1 : 0;
    P.a_shift = a_group == 256 ? 8 : 7;
    P.run_tiles = (int)(run / 16);

    /* Fewer sorted rows than experts: most rows are the only one of their expert, so a row a
     * workgroup (four times the workgroups, no expert walked serially). */
    const int rows = T < n_expert ? 1 : kRows;
    const long long tiles = N / 16;
    const dim3 grid((unsigned)((T + rows - 1) / rows), (unsigned)((tiles + kGroups - 1) / kGroups));
    if (grid.y > 65535) return GEN_NO(RAD_E_SHAPE);
    const dim3 block(kGroups * 32);
    hipStream_t st = (hipStream_t)stream;
#define GEN_MOEIQR_CASE(b_, l_)                                                                    \
    else if (fm.bits == b_ && fm.L == l_) {                                                       \
        if (rows == 1) GEN_KLAUNCH(GEN_KNAME(moe_iqr_kernel<b_, l_, 1>), grid, block, st, P);     \
        else GEN_KLAUNCH(GEN_KNAME(moe_iqr_kernel<b_, l_, kRows>), grid, block, st, P);           \
    }
    if (false) {}
    GEN_MOEIQR_CASE(2, 16) GEN_MOEIQR_CASE(3, 16) GEN_MOEIQR_CASE(4, 16)
    GEN_MOEIQR_CASE(5, 16) GEN_MOEIQR_CASE(6, 16) GEN_MOEIQR_CASE(7, 16)
    GEN_MOEIQR_CASE(2, 15)
    else return GEN_NO(RAD_E_DTYPE);
#undef GEN_MOEIQR_CASE
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int gen_rad_moe_gemm_iqr(const RadArgs* a, RadStream s) { return launch(a, s, 2); }
/* Four classes by expert number mod 4 (moe_gemm_q_mod4, a four-rank split): the same kernel. */
extern "C" int gen_rad_moe_gemm_iqr_mod4(const RadArgs* a, RadStream s) { return launch(a, s, 4); }
