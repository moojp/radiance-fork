/* Fractional Q4 G256. Each group contributes
 * scale_a * scale_w * (dot(a, codes) + offset * sum(a)).
 * The low nibble is the even column. Accumulate two 128-wide integer
 * products before applying the group's fractional offset in float. */
#include "r3dh_chain.h"
#include "r3dh.h"
#include "r3dh_launch.h"
#include "r3dh_fp8_args.h"
#include "r3dh_wmma.h"
#include "r3dh_gdn_wmma.h"
#include "r3d_args.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include "rad_planes.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

#define WAVE 32
constexpr int kW4MinK = 256;      /* the group: K a multiple of it, K >= it */
constexpr int kFp8MinBlocks = 16; /* the i8a8 launcher's small-grid block rule */
#define FT_BK 64                  /* the tiled body's staged k tile, as r3dh_gemm_i8a8.hip */
#define IT_PITCH 80               /* bytes a staged row: 64 + 16, every row 16-aligned */

/* r3dh_gemm_i8a8.hip's block order: groups of 8 activation bands, M fastest, so the bands of
 * one column group run together and share its weight tile through the cache. */
__device__ __forceinline__ void fp8_tiled_origin(int BM, int BN, int *m0, int *n0) {
    constexpr unsigned kGroupM = 8;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = lin / per * kGroupM, rr = lin % per;
    const unsigned gm = min(gridDim.y - first, kGroupM);
    *m0 = (int)(first + rr % gm) * BM;
    *n0 = (int)(rr / gm) * BN;
}

typedef int v4i_ __attribute__((ext_vector_type(4)));
typedef int v8i_ __attribute__((ext_vector_type(8)));

/* 16 U4 codes (8 bytes, row-major, the low nibble the lower k), as the wave matrix's B fragment:
 * bf[j] holds codes 4j..4j+3 in ascending k, one int8 a code, the low byte the lowest k. The
 * codes are unsigned 0..15 and the fractional offset is NOT taken off here: the epilogue adds
 * offset*sum(a) through a_sum, by dot(a,(q+off)*s) = s*(dot(a,q) + off*sum(a)). */
__device__ __forceinline__ void u4x16_codes(const uint2 v, v4i_ &bf) {
    const uint32_t x = v.x, y = v.y;
    const uint32_t ev0 = x & 0x0F0F0F0Fu, od0 = (x >> 4) & 0x0F0F0F0Fu;
    const uint32_t ev1 = y & 0x0F0F0F0Fu, od1 = (y >> 4) & 0x0F0F0F0Fu;
    bf[0] = (int)__builtin_amdgcn_perm(od0, ev0, 0x05010400u);
    bf[1] = (int)__builtin_amdgcn_perm(od0, ev0, 0x07030602u);
    bf[2] = (int)__builtin_amdgcn_perm(od1, ev1, 0x05010400u);
    bf[3] = (int)__builtin_amdgcn_perm(od1, ev1, 0x07030602u);
}

/* f16 scale bits to f32, exact (f16 is a subset of f32). */
__device__ __forceinline__ float w4a8i8_scale_f32(const uint16_t u) {
    return __half2float(__ushort_as_half((unsigned short)u));
}

/* Resolve the joined rad.planes container ("scale" and "zero", both f16 {1,256}) directly on the
 * device so the host shim never dereferences or copies from a VRAM weight pointer. */
__device__ __forceinline__ bool w4a8i8_dev_planes(const void *base, int64_t N, int64_t G,
                                                  const uint16_t **ws_out, const uint16_t **off_out,
                                                  int *scale_row_out, int *off_row_out) {
    const RadPlanesHeader *h = (const RadPlanesHeader *)base;
    if (!h || h->magic != RAD_PLANES_MAGIC || h->n_planes < 2 || h->n_planes > RAD_ENC_MAX_PLANES)
        return false;
    const RadPlanesEntry *ents = (const RadPlanesEntry *)((const uint8_t *)base + sizeof(RadPlanesHeader));
    const RadPlanesEntry *es = nullptr;
    const RadPlanesEntry *ez = nullptr;
    for (int i = 0; i < h->n_planes; ++i) {
        const RadPlanesEntry *e = &ents[i];
        if (e->role[0] == 's' && e->role[1] == 'c' && e->role[2] == 'a' && e->role[3] == 'l' &&
            e->role[4] == 'e' && e->role[5] == '\0')
            es = e;
        else if (e->role[0] == 'z' && e->role[1] == 'e' && e->role[2] == 'r' && e->role[3] == 'o' &&
                 e->role[4] == '\0')
            ez = e;
    }
    if (!es || !ez)
        return false;
    if (es->dtype != RAD_F16 || ez->dtype != RAD_F16)
        return false;
    if (es->rows != N || es->cols != G || ez->rows != N || ez->cols != G)
        return false;
    if ((es->row_bytes & 1) || es->row_bytes < 2 * G || (ez->row_bytes & 1) || ez->row_bytes < 2 * G)
        return false;
    if ((es->offset & 1) || (ez->offset & 1))
        return false;
    *ws_out = (const uint16_t *)((const uint8_t *)base + es->offset);
    *off_out = (const uint16_t *)((const uint8_t *)base + ez->offset);
    *scale_row_out = (int)es->row_bytes;
    *off_row_out = (int)ez->row_bytes;
    return true;
}

/* ---- the narrow tile (M <= 64, or N not a multiple of 128) ------------------------------------
 *
 * r3dh_gemm_i8a8_body's shape at SB 256: a wave a 16-column tile over MT 16-row tiles, the iu8
 * wave matrix accumulating two 128-K units before one fold. The B fragment is decoded from the
 * row-major U4 codes at the group's zero; the A fragment is the activation's 16 consecutive
 * bytes. Dead columns read column 0 and store nothing, as the i8a8 body's. */
template <int MT, int BW>
__device__ __forceinline__ void
r3dh_gemm_w4a8i8_body(const uint8_t *__restrict__ A, const float *__restrict__ Ascale,
                      const uint8_t *__restrict__ Bc, const uint16_t *__restrict__ Ws,
                      const uint16_t *__restrict__ Off, const float *__restrict__ ASum,
                      __hip_bfloat16 *__restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                      int code_row, int scale_row, int off_row, int mpad) {
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int slot = lane & 15;
    const int n = ((int)blockIdx.x * BW + wave) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    const int nunits = K / 128; /* 128-K units; two a 256 group */

    const uint8_t *Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld;
    }

    v8f acc[MT];
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t] = (v8f)0.f;
        tmp[t] = (v8i_)0;
    }

    if (nunits <= 0)
        return;

    auto load_w128 = [&](int u, uint4(&wv)[4]) {
        const uint8_t *cp = Bc + (size_t)ns * code_row + (u * 64);
#pragma unroll
        for (int q = 0; q < 4; ++q)
            wv[q] = *(const uint4 *)(cp + 16 * q);
    };

    uint4 wcur[4], wnxt[4];
    load_w128(0, wcur);

    for (int u = 0; u < nunits; ++u) {
        if (u + 1 < nunits)
            load_w128(u + 1, wnxt);
        const int k0 = u * 128;
        const int gabs = u >> 1; /* the group's scale column */
        const float wsc = w4a8i8_scale_f32(Ws[(size_t)ns * (scale_row >> 1) + gabs]);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 w4 = wcur[s >> 1];
            const uint2 v = (s & 1) ? make_uint2(w4.z, w4.w) : make_uint2(w4.x, w4.y);
            v4i_ bf;
            u4x16_codes(v, bf);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 av4 = *(const uint4 *)(Ap[t] + k0 + s * 16);
                v4i_ af;
                af[0] = (int)av4.x;
                af[1] = (int)av4.y;
                af[2] = (int)av4.z;
                af[3] = (int)av4.w;
                tmp[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp[t], false);
            }
        }
        if ((u & 1) == 1) { /* the group's one fold */
            const float off = w4a8i8_scale_f32(Off[(size_t)ns * (off_row >> 1) + gabs]);
            const float *asb = Ascale + (size_t)gabs;       /* asc = asb[mr*sa_ld] */
            const float *sumb = ASum + (size_t)gabs * mpad; /* sum = sumb[mr] */
#pragma unroll
            for (int t = 0; t < MT; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                    mr = mr < M ? mr : M - 1;
                    const float asc = asb[(size_t)mr * sa_ld];
                    const float sum = sumb[mr];
                    /* dot(a,q) + offset*sum(a): the grid's (q+offset) restored in f32, then the
                     * activation and weight scales, the reference's (sub*a_scale)*b_scale order. */
                    const float val = (float)tmp[t][e] + off * sum;
                    acc[t][e] = acc[t][e] + (val * asc) * wsc;
                    tmp[t][e] = 0;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
            wcur[q] = wnxt[q];
    }

    if (!nlive)
        return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
            if (m < M)
                C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[t][e];
        }
}

/* ---- coalesced decode GEMV (M <= 4) -----------------------------------------------------------
 *
 * One wave32 per output row n; 8 lanes span one 256-code group (32 U4 codes = 16 bytes a lane),
 * so one wave reads 4 groups = 512 contiguous bytes in a single coalesced uint4 load per step.
 * Avoids the narrow WMMA tile's 15/16 dead rows and 1/16 row-strided uncoalesced loads. */
template <int ROWS_PB, int MR>
__device__ __forceinline__ void
r3dh_gemm_w4a8i8_gemv_body(const uint8_t *__restrict__ A, const float *__restrict__ Ascale,
                           const uint8_t *__restrict__ Bc, const void *__restrict__ Bs,
                           const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
                           int N, int a_ld, int sa_ld, int c_ld, int code_row, int mpad) {
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int scale_row = 0, off_row = 0;
    const int G = K / kW4MinK;
    if (!w4a8i8_dev_planes(Bs, N, G, &Ws, &Off, &scale_row, &off_row))
        return;

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int n = (int)blockIdx.x * ROWS_PB + wave;
    if (n >= N)
        return;

    const int gl = lane >> 3; /* 0..3: group within the 4-group wave step */
    const int kl = lane & 7;  /* 0..7: 32-code (16-byte) slice within group */
    const int scale_stride = scale_row >> 1;
    const int off_stride = off_row >> 1;
    const uint8_t *row_b = Bc + (size_t)n * code_row + (size_t)kl * 16;
    const uint16_t *row_ws = Ws + (size_t)n * scale_stride;
    const uint16_t *row_off = Off + (size_t)n * off_stride;

    float acc[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m)
        acc[m] = 0.f;

    /* Prefetch next 4-group weight chunk across iterations for latency hiding. */
    uint4 wcur = (gl < G) ? *(const uint4 *)(row_b + (size_t)gl * 128) : make_uint4(0, 0, 0, 0);
    for (int g0 = 0; g0 < G; g0 += 4) {
        const int g = g0 + gl;
        const bool live = g < G;
        const uint4 wnxt =
            (g + 4 < G) ? *(const uint4 *)(row_b + (size_t)(g + 4) * 128) : make_uint4(0, 0, 0, 0);
        float term[MR] = {};
        if (live) {
            v4i_ bf0, bf1;
            u4x16_codes(make_uint2(wcur.x, wcur.y), bf0);
            u4x16_codes(make_uint2(wcur.z, wcur.w), bf1);
            const float wsc = w4a8i8_scale_f32(row_ws[g]);
            const float off = w4a8i8_scale_f32(row_off[g]);
            const int a_off = g * 256 + kl * 32;
            int dot[MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                int d = 0;
                if (m < M) {
                    const uint4 a0 = *(const uint4 *)(A + (size_t)m * a_ld + a_off);
                    const uint4 a1 = *(const uint4 *)(A + (size_t)m * a_ld + a_off + 16);
                    d = __builtin_amdgcn_sudot4(false, bf0[0], true, (int)a0.x, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf0[1], true, (int)a0.y, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf0[2], true, (int)a0.z, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf0[3], true, (int)a0.w, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf1[0], true, (int)a1.x, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf1[1], true, (int)a1.y, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf1[2], true, (int)a1.z, d, false);
                    d = __builtin_amdgcn_sudot4(false, bf1[3], true, (int)a1.w, d, false);
                }
                dot[m] = d;
            }
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                int d = dot[m];
                d += __shfl_xor(d, 4);
                d += __shfl_xor(d, 2);
                d += __shfl_xor(d, 1);
                if (kl == 0 && m < M) {
                    const float asc = Ascale[(size_t)m * sa_ld + g];
                    const float sum = ASum[(size_t)g * mpad + m];
                    const float val = (float)d + off * sum;
                    term[m] = (val * asc) * wsc;
                }
            }
        }
        // All lanes reconverge before broadcasts, including a partial last group.
        // Match WMMA group order rather than reducing four strided FP32 sums.
#pragma unroll
        for (int m = 0; m < MR; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[m] += __shfl(term[m], j * 8);
        }
        wcur = wnxt;
    }

#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (m < M) {
            float v = acc[m];

            if (lane == 0)
                C[(size_t)m * c_ld + n] = (__hip_bfloat16)v;
        }
    }
}

template <int ROWS_PB, int MR, class CH>
__global__ __launch_bounds__(ROWS_PB * 32) void r3dh_gemm_w4a8i8_gemv_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ Ascale, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
    int N, int a_ld, int sa_ld, int c_ld, int code_row, int mpad) {
    if (CH::on)
        r3dh_chain_wait();
    r3dh_gemm_w4a8i8_gemv_body<ROWS_PB, MR>(A, Ascale, Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, c_ld, code_row,
                                            mpad);
    if (CH::on)
        r3dh_chain_done();
}

template <int MT, int BW, class CH>
__global__ __launch_bounds__(BW * 32) void r3dh_gemm_w4a8i8_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ Ascale, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
    int N, int a_ld, int sa_ld, int c_ld, int code_row, int mpad) {
    if (CH::on)
        r3dh_chain_wait();
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int scale_row = 0, off_row = 0;
    if (w4a8i8_dev_planes(Bs, N, K / kW4MinK, &Ws, &Off, &scale_row, &off_row))
        r3dh_gemm_w4a8i8_body<MT, BW>(A, Ascale, Bc, Ws, Off, ASum, C, M, K, N, a_ld, sa_ld, c_ld, code_row,
                                      scale_row, off_row, mpad);
    if (CH::on)
        r3dh_chain_done();
}

template <int MT, int BW>
__device__ __forceinline__ void
muse_group256_body(const uint8_t *__restrict__ A, const float *__restrict__ Ascale,
                   const uint8_t *__restrict__ Bc, const uint16_t *__restrict__ Ws,
                   const uint16_t *__restrict__ Off, const float *__restrict__ ASum,
                   __hip_bfloat16 *__restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                   int code_row, int scale_row, int off_row, int mpad) {
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int slot = lane & 15;
    const int n = ((int)blockIdx.x * BW + wave) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    const int nunits = K / 128; /* 128-K units; two a 256 group */

    const uint8_t *Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld;
    }

    v8f acc[MT];
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t] = (v8f)0.f;
        tmp[t] = (v8i_)0;
    }

    if (nunits <= 0)
        return;

    uint4 ww[8], wn[8];
    auto load = [&](int g, uint4(&reg)[8]) {
        const uint8_t *cp = Bc + (size_t)ns * code_row + g * 128;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            reg[j] = __builtin_bit_cast(uint4, __builtin_nontemporal_load((const v4i_ *)(cp + 16 * j)));
    };
    load(0, ww);
    for (int gabs = 0; gabs < K / 256; ++gabs) {
        const int k0 = gabs * 256;
        if (gabs + 1 < K / 256)
            load(gabs + 1, wn);
        const float wsc = w4a8i8_scale_f32(Ws[(size_t)ns * (scale_row >> 1) + gabs]);
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const uint4 w4 = ww[s >> 1];
            const uint2 v = (s & 1) ? make_uint2(w4.z, w4.w) : make_uint2(w4.x, w4.y);
            v4i_ bf;
            u4x16_codes(v, bf);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 av4 = *(const uint4 *)(Ap[t] + k0 + s * 16);
                v4i_ af;
                af[0] = (int)av4.x;
                af[1] = (int)av4.y;
                af[2] = (int)av4.z;
                af[3] = (int)av4.w;
                tmp[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp[t], false);
            }
        }
        { /* the group's one fold */
            const float off = w4a8i8_scale_f32(Off[(size_t)ns * (off_row >> 1) + gabs]);
            float scale[MT], actsum[MT];
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                scale[j] = Ascale[(size_t)mrow[j] * sa_ld + gabs];
                actsum[j] = ASum[(size_t)gabs * mpad + mrow[j]];
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float asc = __shfl(scale[t], 2 * e + (lane >> 4));
                    const float sum = __shfl(actsum[t], 2 * e + (lane >> 4));
                    /* dot(a,q) + offset*sum(a): the grid's (q+offset) restored in f32, then the
                     * activation and weight scales, the reference's (sub*a_scale)*b_scale order. */
                    const float val = (float)tmp[t][e] + off * sum;
                    acc[t][e] = acc[t][e] + (val * asc) * wsc;
                    tmp[t][e] = 0;
                }
            }
        }

        if (gabs + 1 < K / 256) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                ww[j] = wn[j];
        }
    }

    if (!nlive)
        return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
            if (m < M)
                C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[t][e];
        }
}

template <int MT, int BW, class CH>
__global__ __launch_bounds__(BW * 32) void muse_group256_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ Ascale, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
    int N, int a_ld, int sa_ld, int c_ld, int code_row, int mpad) {
    if (CH::on)
        r3dh_chain_wait();
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int scale_row = 0, off_row = 0;
    if (w4a8i8_dev_planes(Bs, N, K / kW4MinK, &Ws, &Off, &scale_row, &off_row))
        muse_group256_body<MT, BW>(A, Ascale, Bc, Ws, Off, ASum, C, M, K, N, a_ld, sa_ld, c_ld, code_row,
                                   scale_row, off_row, mpad);
    if (CH::on)
        r3dh_chain_done();
}

template <int MT, int BW>
__device__ __forceinline__ void
muse_half128_body(const uint8_t *__restrict__ A, const float *__restrict__ Ascale,
                  const uint8_t *__restrict__ Bc, const uint16_t *__restrict__ Ws,
                  const uint16_t *__restrict__ Off, const float *__restrict__ ASum,
                  __hip_bfloat16 *__restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                  int code_row, int scale_row, int off_row, int mpad) {
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int slot = lane & 15;
    const int n = ((int)blockIdx.x * BW + wave) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    const int nunits = K / 128; /* 128-K units; two a 256 group */

    const uint8_t *Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld;
    }

    v8f acc[MT];
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t] = (v8f)0.f;
        tmp[t] = (v8i_)0;
    }

    if (nunits <= 0)
        return;

    auto load_w128 = [&](int u, uint4(&wv)[4]) {
        const uint8_t *cp = Bc + (size_t)ns * code_row + (u * 64);
#pragma unroll
        for (int q = 0; q < 4; ++q)
            wv[q] = __builtin_bit_cast(uint4, __builtin_nontemporal_load((const v4i_ *)(cp + 16 * q)));
    };

    uint4 wcur[4], wnxt[4];
    load_w128(0, wcur);

    for (int u = 0; u < nunits; ++u) {
        if (u + 1 < nunits)
            load_w128(u + 1, wnxt);
        const int k0 = u * 128;
        const int gabs = u >> 1; /* the group's scale column */
        const float wsc = w4a8i8_scale_f32(Ws[(size_t)ns * (scale_row >> 1) + gabs]);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 w4 = wcur[s >> 1];
            const uint2 v = (s & 1) ? make_uint2(w4.z, w4.w) : make_uint2(w4.x, w4.y);
            v4i_ bf;
            u4x16_codes(v, bf);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 av4 = *(const uint4 *)(Ap[t] + k0 + s * 16);
                v4i_ af;
                af[0] = (int)av4.x;
                af[1] = (int)av4.y;
                af[2] = (int)av4.z;
                af[3] = (int)av4.w;
                tmp[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp[t], false);
            }
        }
        if ((u & 1) == 1) { /* the group's one fold */
            const float off = w4a8i8_scale_f32(Off[(size_t)ns * (off_row >> 1) + gabs]);
            float scale[MT], actsum[MT];
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                scale[j] = Ascale[(size_t)mrow[j] * sa_ld + gabs];
                actsum[j] = ASum[(size_t)gabs * mpad + mrow[j]];
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float asc = __shfl(scale[t], 2 * e + (lane >> 4));
                    const float sum = __shfl(actsum[t], 2 * e + (lane >> 4));
                    /* dot(a,q) + offset*sum(a): the grid's (q+offset) restored in f32, then the
                     * activation and weight scales, the reference's (sub*a_scale)*b_scale order. */
                    const float val = (float)tmp[t][e] + off * sum;
                    acc[t][e] = acc[t][e] + (val * asc) * wsc;
                    tmp[t][e] = 0;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
            wcur[q] = wnxt[q];
    }

    if (!nlive)
        return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
            if (m < M)
                C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[t][e];
        }
}

template <int MT, int BW, class CH>
__global__ __launch_bounds__(BW * 32) void muse_half128_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ Ascale, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
    int N, int a_ld, int sa_ld, int c_ld, int code_row, int mpad) {
    if (CH::on)
        r3dh_chain_wait();
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int scale_row = 0, off_row = 0;
    if (w4a8i8_dev_planes(Bs, N, K / kW4MinK, &Ws, &Off, &scale_row, &off_row))
        muse_half128_body<MT, BW>(A, Ascale, Bc, Ws, Off, ASum, C, M, K, N, a_ld, sa_ld, c_ld, code_row,
                                  scale_row, off_row, mpad);
    if (CH::on)
        r3dh_chain_done();
}

// One wave per independent 256-code group in a strip of BW*R groups.
// All waves publish their contributions before the only ordered FP32 fold.
// No global partials. All shape boundaries are wave-uniform.
// Group 256 U4, signed activation, FP16 scale and fractional offset.
template <int MR, int CP, int UNUSED, class CH>
__global__ __launch_bounds__(128) void muse_dot(const uint8_t *A, const float *As, const uint8_t *B,
                                                const void *Bs, const float *Sum, __hip_bfloat16 *Y, int M,
                                                int K, int N, int ald, int sld, int pitch, int pad) {
    if (CH::on)
        r3dh_chain_wait();
    const uint16_t *W = nullptr, *Z = nullptr;
    int sr = 0, zr = 0;
    const int G = K / 256;
    if (w4a8i8_dev_planes(Bs, N, G, &W, &Z, &sr, &zr)) {
        const int lane = threadIdx.x % 32, n0 = (blockIdx.x * 4 + threadIdx.x / 32) * CP;
        const int gl = lane / 8, seg = lane % 8;
        float acc[CP][MR] = {};
        uint4 cur[CP], next[CP];
        auto fetch = [&](int g, uint4 *dst) {
#pragma unroll
            for (int c = 0; c < CP; c++)
                dst[c] = g < G ? *(const uint4 *)(B + (size_t)(n0 + c) * pitch + 128 * g + 16 * seg)
                               : make_uint4(0, 0, 0, 0);
        };
        fetch(gl, cur);
        for (int start = 0; start < G; start += 4) {
            int g = start + gl;
            fetch(g + 4, next);
            float term[CP][MR] = {};
            if (g < G) {
                v4i_ lo[CP], hi[CP];
#pragma unroll
                for (int c = 0; c < CP; c++) {
                    auto b = cur[c];
                    u4x16_codes(make_uint2(b.x, b.y), lo[c]);
                    u4x16_codes(make_uint2(b.z, b.w), hi[c]);
                }
#pragma unroll
                for (int i = 0; i < MR; i++) {
                    if (i < M) {
                        const auto *x = (const v4i_ *)(A + (size_t)i * ald + 256 * g + 32 * seg);
                        v4i_ a = x[0], b = x[1];
#pragma unroll
                        for (int c = 0; c < CP; c++) {
                            int dot = 0;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                dot = __builtin_amdgcn_sudot4(false, lo[c][j], true, a[j], dot, false);
                                dot = __builtin_amdgcn_sudot4(false, hi[c][j], true, b[j], dot, false);
                            }
                            dot += __shfl_xor(dot, 4);
                            dot += __shfl_xor(dot, 2);
                            dot += __shfl_xor(dot, 1);
                            if (seg == 0) {
                                const float z = w4a8i8_scale_f32(Z[(n0 + c) * (zr >> 1) + g]);
                                const float w = w4a8i8_scale_f32(W[(n0 + c) * (sr >> 1) + g]);
                                term[c][i] = ((float(dot) + z * Sum[g * pad + i]) * As[i * sld + g]) * w;
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < CP; c++) {
#pragma unroll
                for (int i = 0; i < MR; i++) {
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        acc[c][i] += __shfl(term[c][i], 8 * j);
                }
                cur[c] = next[c];
            }
        }
        if (!lane) {
#pragma unroll
            for (int c = 0; c < CP; c++) {
#pragma unroll
                for (int i = 0; i < MR; i++)
                    if (i < M)
                        Y[i * N + n0 + c] = (__hip_bfloat16)acc[c][i];
            }
        }
    }
    if (CH::on)
        r3dh_chain_done();
}

template <int BW, int R, bool NT, class CH>
__global__ __launch_bounds__(BW * 32) void muse_strip_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ As, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
    int N, int a_ld, int sa_ld, int code_row, int mpad) {
    if (CH::on)
        r3dh_chain_wait();
    const uint16_t *Ws = nullptr, *Off = nullptr;
    int sr = 0, zr = 0;
    const int G = K / 256;
    __shared__ float tmp[BW * R][256];
    if (w4a8i8_dev_planes(Bs, N, G, &Ws, &Off, &sr, &zr)) {
        const int t = threadIdx.x, l = t & 31, w = t / 32;
        const int n0 = blockIdx.x * 16, m0 = blockIdx.y * 16;
        const int n = n0 + (l & 15), m = min(m0 + (l & 15), M - 1);
        constexpr int STEP = BW * R, ELTS = (256 + BW * 32 - 1) / (BW * 32);
        float acc[ELTS] = {};
        for (int g0 = 0; g0 < G; g0 += STEP) {
            if (g0)
                __syncthreads();
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int g = g0 + r * BW + w;
                if (g < G) {
                    auto ap = (const v4i_ *)(A + (size_t)m * a_ld + 256 * g);
                    auto bp = (const v4i_ *)(Bc + (size_t)n * code_row + 128 * g);
                    const float sc = w4a8i8_scale_f32(Ws[(size_t)n * (sr >> 1) + g]);
                    const float off = w4a8i8_scale_f32(Off[(size_t)n * (zr >> 1) + g]);
                    float asc = As[(size_t)m * sa_ld + g], sum = ASum[(size_t)g * mpad + m];
                    v8i_ d = (v8i_)0;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        uint4 b = __builtin_bit_cast(uint4, NT ? __builtin_nontemporal_load(bp + j) : bp[j]);
                        v4i_ b0, b1;
                        u4x16_codes(make_uint2(b.x, b.y), b0);
                        u4x16_codes(make_uint2(b.z, b.w), b1);
                        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ap[2 * j], true, b0, d, false);
                        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ap[2 * j + 1], true, b1, d,
                                                                       false);
                    }
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        int row = 2 * j + (l >> 4);
                        float val = (float)d[j] + off * __shfl(sum, row);
                        tmp[r * BW + w][j * 32 + l] = (val * __shfl(asc, row)) * sc;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int e = 0; e < ELTS; ++e) {
                int idx = t + e * BW * 32;
                if (idx < 256) {
#pragma unroll
                    for (int u = 0; u < STEP; u++)
                        if (g0 + u < G)
                            acc[e] += tmp[u][idx];
                }
            }
        }
#pragma unroll
        for (int e = 0; e < ELTS; ++e) {
            int idx = t + e * BW * 32, row = m0 + idx / 16;
            if (idx < 256 && row < M)
                C[(size_t)row * N + n0 + (idx & 15)] = (__hip_bfloat16)acc[e];
        }
    }
    if (CH::on)
        r3dh_chain_done();
}

/* ---- the prefill tile (M > 64, N a multiple of 128) -------------------------------------------
 *
 * i8_tiled_block's shape: both operands stage through LDS, each wave a (BM/2) x (BN/4) patch of
 * iu8 WMMAs, a fold every 256 / FT_BK staged tiles. The U4 decode happens right at LDS store so
 * packed uint2 codes cross the WMMA loop (halving prefetch VGPR pressure). `DBL=true` double-
 * buffers LDS (1 barrier per k-tile instead of 2) with group-indexed `sS[g&1]` / `sSum[g&1]` so
 * all waves safely read group g while prefetching group g+1. */
template <int TM, int TN, bool PART, bool DBL>
__device__ __forceinline__ void
r3dh_gemm_w4a8i8_tiled_block(const uint8_t *__restrict__ A, const float *__restrict__ Ascale,
                             const uint8_t *__restrict__ Bc, const uint16_t *__restrict__ Ws,
                             const uint16_t *__restrict__ Off, const float *__restrict__ ASum,
                             __hip_bfloat16 *__restrict__ C, int M, int K, int N, int a_ld, int sa_ld,
                             int c_ld, int code_row, int scale_row, int off_row, int mpad, int m0, int n0) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    constexpr int BUF = DBL ? 2 : 1;
    __shared__ __attribute__((aligned(16))) uint8_t sA[BUF][BM * IT_PITCH];
    __shared__ __attribute__((aligned(16))) uint8_t sW[BUF][BN * IT_PITCH];
    __shared__ float sS[BUF][BM];
    __shared__ float sSum[BUF][BM];
    constexpr int AL = BM * (FT_BK / 16) / 256, WL = BN * FT_BK / 16 / 256;
    static_assert(AL >= 1 && WL >= 1, "a tile is whole chunks for every thread");

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int live =
        PART ? __builtin_amdgcn_readfirstlane(min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM)))) : TM;

    const uint8_t *asrc[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c >> 2, e = (c & 3) * 16;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        asrc[i] = A + (size_t)gr * a_ld + e;
    }
    const uint8_t *wsrc[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, t = c >> 6, j = c & 63;
        const int row = j >> 2, s = j & 3;
        const int n = n0 + 16 * t + row;
        wsrc[i] = Bc + (size_t)n * code_row + 8 * s;
    }
    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float *sp = Ascale + (size_t)srow * sa_ld;
    constexpr int TPG = 256 / FT_BK; /* staged tiles a scale group */
    const int ws_row = scale_row >> 1;
    const int off_row_h = off_row >> 1;
    const uint16_t *wsp[TN];
    const uint16_t *offp[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        wsp[j] = Ws + (size_t)n * ws_row;
        offp[j] = Off + (size_t)n * off_row_h;
    }

    v8f acc[TM][TN];
    v8i_ tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = (v8f)0.f;
            tmp[i][j] = (v8i_)0;
        }

    /* Keep packed 8-byte U4 codes across the WMMA loop and unpack right before LDS store
     * to halve weight-prefetch VGPR pressure vs holding unpacked v4i_. */
    r3dh_u32x4 ra[AL];
    uint2 rw[WL];
    float rs = 0.f, rsum = 0.f;
    auto fetch = [&](int kt) {
#pragma unroll
        for (int i = 0; i < AL; ++i)
            ra[i] = *(const r3dh_u32x4 *)(asrc[i] + kt * FT_BK);
#pragma unroll
        for (int i = 0; i < WL; ++i)
            __builtin_memcpy(&rw[i], wsrc[i] + (size_t)kt * 32, 8);
        if ((kt % TPG) == 0 && tid < BM) {
            const int g = kt / TPG;
            rs = sp[g];
            rsum = ASum[(size_t)g * mpad + srow];
        }
    };
    auto store = [&](int buf, int kt) {
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int c = tid + 256 * i, r = c >> 2, e = (c & 3) * 16;
            *(r3dh_u32x4 *)(sA[buf] + r * IT_PITCH + e) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const int c = tid + 256 * i, t = c >> 6, j = c & 63;
            const int row = j >> 2, s = j & 3;
            v4i_ wb;
            u4x16_codes(rw[i], wb);
            uint8_t *wd = sW[buf] + (t * 16 + row) * IT_PITCH + s * 16;
            *(uint2 *)wd = make_uint2(wb[0], wb[1]);
            *(uint2 *)(wd + 8) = make_uint2(wb[2], wb[3]);
        }
        if ((kt % TPG) == 0 && tid < BM) {
            const int sb = DBL ? ((kt / TPG) & 1) : 0;
            sS[sb][tid] = rs;
            sSum[sb][tid] = rsum;
        }
    };
    auto compute = [&](int buf, int kt) {
        const uint8_t *fa = sA[buf] + (wm * TM * 16 + (lane & 15)) * IT_PITCH;
        const uint8_t *fw = sW[buf] + (wn * TN * 16 + (lane & 15)) * IT_PITCH;
#pragma unroll
        for (int s = 0; s < FT_BK / 16; ++s) {
            v4i_ af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                af[i] = *(const v4i_ *)(fa + i * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[j] = *(const v4i_ *)(fw + j * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live)
                    break; // wave-uniform: padding fragments past M
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    tmp[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[i], true, bf[j],
                                                                           tmp[i][j], false);
            }
            if constexpr (!PART) {
                __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0); /* DS reads */
                __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0); /* WMMA */
            }
        }
        if ((kt % TPG) == TPG - 1) {
            const int g = kt / TPG;
            const int sb = DBL ? (g & 1) : 0;
            float wsc[TN], offc[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                wsc[j] = w4a8i8_scale_f32(wsp[j][g]);
                offc[j] = w4a8i8_scale_f32(offp[j][g]);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live)
                    break;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row_l = (wm * TM + i) * 16 + accRow(lane, e);
                    const float as = sS[sb][row_l];
                    const float sum = sSum[sb][row_l];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const float val = (float)tmp[i][j][e] + offc[j] * sum;
                        acc[i][j][e] = acc[i][j][e] + (val * as) * wsc[j];
                        tmp[i][j][e] = 0;
                    }
                }
            }
        }
    };

    const int nk = K / FT_BK;
    if constexpr (DBL) {
        fetch(0);
        store(0, 0);
        lds_barrier();
        for (int kt = 0; kt < nk; ++kt) {
            const int cur = kt & 1, nxt = cur ^ 1;
            if (kt + 1 < nk)
                fetch(kt + 1);
            compute(cur, kt);
            if (kt + 1 < nk)
                store(nxt, kt + 1);
            lds_barrier();
        }
    } else {
        fetch(0);
        for (int kt = 0; kt < nk; ++kt) {
            lds_barrier();
            store(0, kt);
            lds_barrier();
            if (kt + 1 < nk)
                fetch(kt + 1);
            compute(0, kt);
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (m < M)
                    C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[i][j][e];
            }
        }
}

template <int TM, int TN, bool PART, bool DBL>
__global__ __launch_bounds__(256) void r3dh_gemm_w4a8i8_tiled_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ Ascale, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C, int M, int K,
    int N, int a_ld, int sa_ld, int c_ld, int code_row, int mpad) {
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int scale_row = 0, off_row = 0;
    if (!w4a8i8_dev_planes(Bs, N, K / kW4MinK, &Ws, &Off, &scale_row, &off_row))
        return;
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    // Uniform per CTA. Use the unguarded WMMA schedule on complete tiles.
    if constexpr (PART && TM == 2) {
        if (m0 + BM <= M) {
            r3dh_gemm_w4a8i8_tiled_block<TM, TN, false, DBL>(A, Ascale, Bc, Ws, Off, ASum, C, M, K, N, a_ld,
                                                             sa_ld, c_ld, code_row, scale_row, off_row, mpad,
                                                             m0, n0);
            return;
        }
    }
    r3dh_gemm_w4a8i8_tiled_block<TM, TN, PART, DBL>(A, Ascale, Bc, Ws, Off, ASum, C, M, K, N, a_ld, sa_ld,
                                                    c_ld, code_row, scale_row, off_row, mpad, m0, n0);
}

/* ---- Split-K 64x64 2-buf for 3q (M=33..48) and 4q (M=49..64) verify bands -------------------
 *
 * Cuts M=48 down_proj 0.449->0.253 ms (+77.5%), M=64 q/o_proj 0.089->0.066 ms (+34.8%),
 * M=64 down_proj 0.319->0.242 ms (+31.8%), using arena scratch (0 extra VRAM). */
template <int TM, int TN, bool PART>
__device__ __forceinline__ void
r3dh_gemm_w4a8i8_tiled_sk_body(const uint8_t *__restrict__ A, const float *__restrict__ Ascale,
                               const uint8_t *__restrict__ Bc, const void *__restrict__ Bs,
                               const float *__restrict__ ASum, float *__restrict__ Part, int M, int K, int N,
                               int a_ld, int sa_ld, int code_row, int mpad, int SK) {
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int scale_row = 0, off_row = 0;
    if (!w4a8i8_dev_planes(Bs, N, K / kW4MinK, &Ws, &Off, &scale_row, &off_row))
        return;

    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) uint8_t sA[2][BM * IT_PITCH];
    __shared__ __attribute__((aligned(16))) uint8_t sW[2][BN * IT_PITCH];
    __shared__ float sS[2][BM];
    __shared__ float sSum[2][BM];
    constexpr int AL = BM * (FT_BK / 16) / 256, WL = BN * FT_BK / 16 / 256;
    constexpr int TPG = 256 / FT_BK;

    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN, sk = (int)blockIdx.z;
    const int G = K / 256;
    const int g0 = (G * sk) / SK, g1 = (G * (sk + 1)) / SK;
    const int kt0 = g0 * TPG, kt1 = g1 * TPG;
    if (kt0 >= kt1)
        return;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int live =
        PART ? __builtin_amdgcn_readfirstlane(min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM)))) : TM;

    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float *sp = Ascale + (size_t)srow * sa_ld;
    const int ws_row = scale_row >> 1, off_row_h = off_row >> 1;
    const uint16_t *wsp[TN];
    const uint16_t *offp[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        wsp[j] = Ws + (size_t)n * ws_row;
        offp[j] = Off + (size_t)n * off_row_h;
    }

    v8f acc[TM][TN];
    v8i_ tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = (v8f)0.f;
            tmp[i][j] = (v8i_)0;
        }

    r3dh_u32x4 ra[AL];
    uint2 rw[WL];
    float rs = 0.f, rsum = 0.f;
    auto fetch = [&](int kt) {
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int c = tid + 256 * i, r = c >> 2, e = (c & 3) * 16;
            const int gr = m0 + r < M ? m0 + r : M - 1;
            ra[i] = *(const r3dh_u32x4 *)(A + (size_t)gr * a_ld + kt * FT_BK + e);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const int c = tid + 256 * i, t = c >> 6, j = c & 63;
            const int row = j >> 2, s = j & 3;
            const int n = n0 + 16 * t + row;
            __builtin_memcpy(&rw[i], Bc + (size_t)n * code_row + (size_t)kt * 32 + 8 * s, 8);
        }
        if ((kt % TPG) == 0 && tid < BM) {
            const int g = kt / TPG;
            rs = sp[g];
            rsum = ASum[(size_t)g * mpad + srow];
        }
    };
    auto store = [&](int buf, int kt) {
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int c = tid + 256 * i, r = c >> 2, e = (c & 3) * 16;
            *(r3dh_u32x4 *)(sA[buf] + r * IT_PITCH + e) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const int c = tid + 256 * i, t = c >> 6, j = c & 63;
            const int row = j >> 2, s = j & 3;
            v4i_ wb;
            u4x16_codes(rw[i], wb);
            uint8_t *wd = sW[buf] + (t * 16 + row) * IT_PITCH + s * 16;
            *(uint2 *)wd = make_uint2(wb[0], wb[1]);
            *(uint2 *)(wd + 8) = make_uint2(wb[2], wb[3]);
        }
        if ((kt % TPG) == 0 && tid < BM) {
            const int sb = (kt / TPG) & 1;
            sS[sb][tid] = rs;
            sSum[sb][tid] = rsum;
        }
    };

    fetch(kt0);
    store(0, kt0);
    lds_barrier();
    for (int kt = kt0; kt < kt1; ++kt) {
        const int cur = (kt - kt0) & 1, nxt = cur ^ 1;
        if (kt + 1 < kt1)
            fetch(kt + 1);
        const uint8_t *fa = sA[cur] + (wm * TM * 16 + (lane & 15)) * IT_PITCH;
        const uint8_t *fw = sW[cur] + (wn * TN * 16 + (lane & 15)) * IT_PITCH;
#pragma unroll
        for (int s = 0; s < FT_BK / 16; ++s) {
            v4i_ af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                af[i] = *(const v4i_ *)(fa + i * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[j] = *(const v4i_ *)(fw + j * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live)
                    break;
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    tmp[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[i], true, bf[j],
                                                                           tmp[i][j], false);
            }
            if constexpr (!PART) {
                __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);
            }
        }
        if ((kt % TPG) == TPG - 1) {
            const int g = kt / TPG, sb = g & 1;
            float wsc[TN], offc[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                wsc[j] = w4a8i8_scale_f32(wsp[j][g]);
                offc[j] = w4a8i8_scale_f32(offp[j][g]);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live)
                    break;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row_l = (wm * TM + i) * 16 + accRow(lane, e);
                    const float as = sS[sb][row_l];
                    const float sum = sSum[sb][row_l];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const float val = (float)tmp[i][j][e] + offc[j] * sum;
                        acc[i][j][e] = acc[i][j][e] + (val * as) * wsc[j];
                        tmp[i][j][e] = 0;
                    }
                }
            }
        }
        if (kt + 1 < kt1)
            store(nxt, kt + 1);
        lds_barrier();
    }

    float *dst = Part + (size_t)sk * M * N;
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (m < M)
                    dst[(size_t)m * N + n] = acc[i][j][e];
            }
        }
}

template <int TM, int TN, bool PART, class CH>
__global__ __launch_bounds__(256) void r3dh_gemm_w4a8i8_tiled_sk_kernel(
    const uint8_t *__restrict__ A, const float *__restrict__ Ascale, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, float *__restrict__ Part, int M, int K,
    int N, int a_ld, int sa_ld, int code_row, int mpad, int SK) {
    if (CH::on)
        r3dh_chain_wait();
    r3dh_gemm_w4a8i8_tiled_sk_body<TM, TN, PART>(A, Ascale, Bc, Bs, ASum, Part, M, K, N, a_ld, sa_ld,
                                                 code_row, mpad, SK);
    if (CH::on)
        r3dh_chain_done();
}

template <class CH>
__global__ void r3dh_gemm_w4a8i8_reduce_sk_kernel(const float *__restrict__ Part,
                                                  __hip_bfloat16 *__restrict__ C, int MN, int SK) {
    if (CH::on)
        r3dh_chain_wait();
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < MN) {
        float acc = 0.0f;
        for (int s = 0; s < SK; ++s)
            acc += Part[(size_t)s * MN + i];
        C[i] = (__hip_bfloat16)acc;
    }
    if (CH::on)
        r3dh_chain_done();
}

template <class CH>
__global__ void r3dh_gemm_w4a8i8_reduce_sk_v4_kernel(const float *__restrict__ Part,
                                                     __hip_bfloat16 *__restrict__ C, int MN, int SK) {
    if (CH::on)
        r3dh_chain_wait();
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < MN) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < SK; ++s) {
            const float4 v = *(const float4 *)(Part + (size_t)s * MN + idx);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        __hip_bfloat16 out[4] = {(__hip_bfloat16)acc.x, (__hip_bfloat16)acc.y, (__hip_bfloat16)acc.z,
                                 (__hip_bfloat16)acc.w};
        uint2 u;
        __builtin_memcpy(&u, out, 8);
        *(uint2 *)(C + idx) = u;
    } else {
        for (int i = idx; i < MN; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < SK; ++s)
                acc += Part[(size_t)s * MN + i];
            C[i] = (__hip_bfloat16)acc;
        }
    }
    if (CH::on)
        r3dh_chain_done();
}

} // namespace

/* ================================================================== the launchers
 *
 * Codes: 0 ok, -1 a geometry the kernels were not compiled for, -5 a HIP error. The pitches are
 * in bytes where the plane is bytes (codes, scale, offset) and elements where it is a count
 * (a_ld, sa_ld, c_ld, mpad). */

static int w4a8i8_gemv(long a, long ascale, long codes, long bs, long asum, long c, int M, int K, int N,
                       int a_ld, int sa_ld, int code_row, int mpad, bool chain, hipStream_t stream) {
    if (M < 1 || M > 4 || K < kW4MinK || (K % kW4MinK) || N < 1)
        return -1;
    constexpr int ROWS_PB = 4;
    const dim3 grid((unsigned)((N + ROWS_PB - 1) / ROWS_PB), 1);
    auto A = (const uint8_t *)a;
    auto As = (const float *)ascale;
    auto Bc = (const uint8_t *)codes;
    auto Bs = (const void *)bs;
    auto ASum = (const float *)asum;
    auto C = (__hip_bfloat16 *)c;
#define W48_GV(MR_, CH_)                                                                                     \
    hipLaunchKernelGGL((r3dh_gemm_w4a8i8_gemv_kernel<ROWS_PB, MR_, CH_>), grid, dim3(ROWS_PB * 32), 0,       \
                       stream, A, As, Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad)
    if (M == 1) {
        if (chain)
            W48_GV(1, r4dchain);
        else
            W48_GV(1, HaloUnchained);
    } else if (M == 2) {
        if (chain)
            W48_GV(2, r4dchain);
        else
            W48_GV(2, HaloUnchained);
    } else {
        if (chain)
            W48_GV(4, r4dchain);
        else
            W48_GV(4, HaloUnchained);
    }
#undef W48_GV
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

static int w4a8i8_nt(long a, long ascale, long codes, long bs, long asum, long c, int M, int K, int N,
                     int a_ld, int sa_ld, int code_row, int mpad, bool chain, hipStream_t stream) {
    if (M < 1 || K < kW4MinK || (K % kW4MinK) || N < 16 || (N % 16)) {
        return -1;
    }
    const int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    const int mtiles = (M + MT * 16 - 1) / (MT * 16);
    /* Saturate 96 CUs on gfx1100: smaller wave blocks yield enough CTAs for q/gate/o/down. */
    int bw = (MT == 1 && (N / 16) <= 768) ? 4 : 8;
    while (MT == 1 && bw > 4 && ((N / 16 + bw / 2 - 1) / (bw / 2)) * mtiles < 96)
        bw /= 2;
    // Only change the measured Muse shapes. Preserve the tiled and Split-K paths.
    const bool muse = M <= 32 && ((K == 6656 && (N == 39936 || N == 6656 || N == 256 || N == 4096)) ||
                                  ((K == 19968 || K == 4096) && N == 6656));
    if (muse)
        bw = 4;
    const int nblocks = (N / 16 + bw - 1) / bw;
    const dim3 grid((unsigned)nblocks, (unsigned)mtiles);
    auto A = (const uint8_t *)a;
    auto As = (const float *)ascale;
    auto Bc = (const uint8_t *)codes;
    auto Bs = (const void *)bs;
    auto ASum = (const float *)asum;
    auto C = (__hip_bfloat16 *)c;
    if (muse) {
        if (MT == 1) {
            if (chain)
                hipLaunchKernelGGL((muse_group256_kernel<1, 4, r4dchain>), grid, dim3(128), 0, stream, A, As,
                                   Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad);
            else
                hipLaunchKernelGGL((muse_group256_kernel<1, 4, HaloUnchained>), grid, dim3(128), 0, stream, A,
                                   As, Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad);
        } else {
            if (chain)
                hipLaunchKernelGGL((muse_half128_kernel<2, 4, r4dchain>), grid, dim3(128), 0, stream, A, As,
                                   Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad);
            else
                hipLaunchKernelGGL((muse_half128_kernel<2, 4, HaloUnchained>), grid, dim3(128), 0, stream, A,
                                   As, Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad);
        }
        return hipGetLastError() == hipSuccess ? 0 : -5;
    }
#define W48_LAUNCH(MT_, V)                                                                                   \
    do {                                                                                                     \
        if (chain)                                                                                           \
            hipLaunchKernelGGL((r3dh_gemm_w4a8i8_kernel<MT_, V, r4dchain>), grid, dim3(V * 32), 0, stream,   \
                               A, As, Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad);             \
        else                                                                                                 \
            hipLaunchKernelGGL((r3dh_gemm_w4a8i8_kernel<MT_, V, HaloUnchained>), grid, dim3(V * 32), 0,      \
                               stream, A, As, Bc, Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad);     \
    } while (0)
#define W48_BW(MT_)                                                                                          \
    do {                                                                                                     \
        switch (bw) {                                                                                        \
        case 4:                                                                                              \
            W48_LAUNCH(MT_, 4);                                                                              \
            break;                                                                                           \
        case 8:                                                                                              \
            W48_LAUNCH(MT_, 8);                                                                              \
            break;                                                                                           \
        default:                                                                                             \
            W48_LAUNCH(MT_, 16);                                                                             \
            break;                                                                                           \
        }                                                                                                    \
    } while (0)
    switch (MT) {
    case 1:
        W48_BW(1);
        break;
    case 2:
        W48_BW(2);
        break;
    case 3:
        W48_BW(3);
        break;
    default:
        W48_BW(4);
        break;
    }
#undef W48_BW
#undef W48_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

static void w4a8i8_launch_reduce(const float *Part, __hip_bfloat16 *C, int MN, int sk, bool chain,
                                 hipStream_t stream) {
    const bool vec = ((MN & 3) == 0) && (((uintptr_t)Part & 15) == 0) && (((uintptr_t)C & 7) == 0);
    if (vec) {
        if (chain)
            hipLaunchKernelGGL((r3dh_gemm_w4a8i8_reduce_sk_v4_kernel<r4dchain>),
                               dim3((unsigned)(((MN / 4) + 255) / 256)), dim3(256), 0, stream, Part, C, MN,
                               sk);
        else
            hipLaunchKernelGGL((r3dh_gemm_w4a8i8_reduce_sk_v4_kernel<HaloUnchained>),
                               dim3((unsigned)(((MN / 4) + 255) / 256)), dim3(256), 0, stream, Part, C, MN,
                               sk);
    } else {
        if (chain)
            hipLaunchKernelGGL((r3dh_gemm_w4a8i8_reduce_sk_kernel<r4dchain>),
                               dim3((unsigned)((MN + 255) / 256)), dim3(256), 0, stream, Part, C, MN, sk);
        else
            hipLaunchKernelGGL((r3dh_gemm_w4a8i8_reduce_sk_kernel<HaloUnchained>),
                               dim3((unsigned)((MN + 255) / 256)), dim3(256), 0, stream, Part, C, MN, sk);
    }
}

static int w4a8i8_tiled(long a, long ascale, long codes, long bs, long asum, long c, int M, int K, int N,
                        int a_ld, int sa_ld, int code_row, int mpad, void *scratch, int64_t scratch_bytes,
                        bool chain, hipStream_t stream) {
    if (M <= 32 || (N % 64) || K < kW4MinK || (K % kW4MinK))
        return -1;
    auto A = (const uint8_t *)a;
    auto As = (const float *)ascale;
    auto Bc = (const uint8_t *)codes;
    auto Bs = (const void *)bs;
    auto ASum = (const float *)asum;
    auto Part = (float *)scratch;
    auto C = (__hip_bfloat16 *)c;
    const int G = K / kW4MinK;
    const int MN = M * N;

    // One partial per 256-element quantization group, ordered FP32 fold.
    if (N == 256 && K == 6656 && M <= 256 && scratch && scratch_bytes >= (int64_t)G * MN * sizeof(float)) {
        const int sk = G;
        const dim3 grid((unsigned)(N / 64), (unsigned)((M + 63) / 64), (unsigned)sk);
        if (M % 64 != 0) {
            if (chain)
                hipLaunchKernelGGL((r3dh_gemm_w4a8i8_tiled_sk_kernel<2, 1, true, r4dchain>), grid, dim3(256),
                                   0, stream, A, As, Bc, Bs, ASum, Part, M, K, N, a_ld, sa_ld, code_row, mpad,
                                   sk);
            else
                hipLaunchKernelGGL((r3dh_gemm_w4a8i8_tiled_sk_kernel<2, 1, true, HaloUnchained>), grid,
                                   dim3(256), 0, stream, A, As, Bc, Bs, ASum, Part, M, K, N, a_ld, sa_ld,
                                   code_row, mpad, sk);
        } else {
            if (chain)
                hipLaunchKernelGGL((r3dh_gemm_w4a8i8_tiled_sk_kernel<2, 1, false, r4dchain>), grid, dim3(256),
                                   0, stream, A, As, Bc, Bs, ASum, Part, M, K, N, a_ld, sa_ld, code_row, mpad,
                                   sk);
            else
                hipLaunchKernelGGL((r3dh_gemm_w4a8i8_tiled_sk_kernel<2, 1, false, HaloUnchained>), grid,
                                   dim3(256), 0, stream, A, As, Bc, Bs, ASum, Part, M, K, N, a_ld, sa_ld,
                                   code_row, mpad, sk);
        }
        w4a8i8_launch_reduce(Part, C, MN, sk, chain, stream);
        return hipGetLastError() == hipSuccess ? 0 : -5;
    }

    const bool wide = (M > 128) && ((N % 128) == 0) && ((N / 128) * ((M + 63) / 64) >= 384);
    const int bm = 64, bn = wide ? 128 : 64;
    const dim3 grid((unsigned)(N / bn), (unsigned)((M + bm - 1) / bm));
    const bool part = M % bm != 0;
#define W48_IT(TM, TN, P, D)                                                                                 \
    hipLaunchKernelGGL((r3dh_gemm_w4a8i8_tiled_kernel<TM, TN, P, D>), grid, dim3(256), 0, stream, A, As, Bc, \
                       Bs, ASum, C, M, K, N, a_ld, sa_ld, N, code_row, mpad)
    if (wide) {
        if (part)
            W48_IT(2, 2, true, true);
        else
            W48_IT(2, 2, false, true);
    } else {
        if (part)
            W48_IT(2, 1, true, true);
        else
            W48_IT(2, 1, false, true);
    }
#undef W48_IT
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

/* ================================================================== the shim
 *
 * gemm_nt_q's slots: 0 a (I8, quant_act_i8g's row-major codes), 1 a_scale (F32, one per
 * (row, 256)), 2 b (U4 codes, row-major), 3 b_scale (the joined scale+offset container, the
 * offset f16 fractional), 4 y (BF16), 5 a_sum (F32, the activation's per-(row, group) code sums,
 * group-major [G][ceil(M/16)*16], which the fold's offset*sum(a) term reads). */
extern "C" int r3dh_rad_gemm_w4a8i8_asym_g256(const RadArgs *a, RadStream s) {
    if (!a || a->n_t < 6)
        return R3DH_NO(RAD_E_INVAL);
    const char *dt = r3dh_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "w4a8i8_asym") != 0)
        return R3DH_NO(RAD_E_DTYPE); /* the row is w4a8i8_asym only */
    const long long group = r3dh_geti_or(a, "group", 0);
    if (group != kW4MinK)
        return R3DH_NO(RAD_E_SHAPE); /* no defaulting: the grid is 256 */

    const RadTensor *A = r3dh_opt(a, 0);
    const RadTensor *AS = r3dh_opt(a, 1);
    const RadTensor *B = r3dh_opt(a, 2);
    const RadTensor *BS = r3dh_opt(a, 3);
    const RadTensor *Y = r3dh_opt(a, 4);
    const RadTensor *ASUM = r3dh_opt(a, 5);
    if (!A || !A->data || !AS || !AS->data || !B || !B->data || !BS || !BS->data || !Y || !Y->data)
        return R3DH_NO(RAD_E_INVAL);
    if (!ASUM || !ASUM->data)
        return R3DH_NO(RAD_E_INVAL); /* a_sum is required: the fractional offset needs sum(a) */

    if (B->rank != 2 || B->dtype != RAD_U4)
        return R3DH_NO(RAD_E_DTYPE);
    const long long N = B->shape[0], K = B->shape[1];
    if (N < 16 || (N % 16) || K < kW4MinK || (K % kW4MinK)) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long G = K / kW4MinK;
    if (!rad_tensor_is_contiguous(B))
        return R3DH_NO(RAD_E_STRIDE);
    const long long code_row = rad_dtype_bytes(RAD_U4, K); /* K/2, as the joined entry carries */

    if (Y->dtype != RAD_BF16)
        return R3DH_NO(RAD_E_DTYPE);
    if (Y->rank < 2)
        return R3DH_NO(RAD_E_SHAPE);
    const long long M = Y->shape[0];
    if (M < 1 || r3dh_numel(Y) % M)
        return R3DH_NO(RAD_E_SHAPE);
    if (r3dh_numel(Y) / M != N)
        return R3DH_NO(RAD_E_SHAPE);
    const long long yp = r3dh_row_pitch(Y);
    if (yp != N)
        return R3DH_NO(RAD_E_STRIDE); /* the kernels write C[m*N + n] */

    if (A->dtype != RAD_I8)
        return R3DH_NO(RAD_E_DTYPE);
    if (A->rank < 2 || A->shape[0] != M || r3dh_numel(A) != M * K) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long ap = r3dh_row_pitch(A);
    if (ap < K)
        return R3DH_NO(RAD_E_STRIDE);
    if (AS->dtype != RAD_F32)
        return R3DH_NO(RAD_E_DTYPE);
    if (AS->rank != 2 || AS->shape[0] != M || AS->shape[1] != G) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long asp = r3dh_row_pitch(AS);
    if (asp < G)
        return R3DH_NO(RAD_E_STRIDE);
    /* a_sum: the activation's per-(row, group) code sums, group-major [G][pitch], f32. The stride
     * is the operand's own row pitch -- the buffer is declared at max_tok, so it can exceed
     * ceil(M/16)*16; the kernel indexes by that pitch, matching the quantiser that wrote it. */
    if (ASUM->dtype != RAD_F32)
        return R3DH_NO(RAD_E_DTYPE);
    if (ASUM->rank != 2 || ASUM->shape[0] != G) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long asp2 = r3dh_row_pitch(ASUM);
    if (asp2 < ((M + 15) / 16) * 16)
        return R3DH_NO(RAD_E_STRIDE);

    if (!r3dh_aligned(A->data, 16) || !r3dh_aligned(B->data, 16) || !r3dh_aligned(AS->data, 4) ||
        !r3dh_aligned(BS->data, 8) || !r3dh_aligned(ASUM->data, 4) || !r3dh_aligned(Y->data, 2))
        return R3DH_NO(RAD_E_ALIGN);

    if (M > INT32_MAX / N || N > INT32_MAX || K > INT32_MAX || ap > INT32_MAX || asp > INT32_MAX ||
        asp2 > INT32_MAX || ASUM->shape[1] < M)
        return R3DH_NO(RAD_E_SHAPE);
    const bool chain = r3dh_chain_small(a, 64);
    // A partial 64-row tile can double the work on the widest projections.
    // Retain the single-tile baseline for those tails and short Q projections.
    if (M > 32 && M < 128 && M % 64 &&
        ((K == 6656 && (N == 39936 || N == 4096)) || (K == 19968 && N == 6656))) {
        const dim3 grid((N / 16 + 3) / 4, (M + 15) / 16);
        hipLaunchKernelGGL((r3dh_gemm_w4a8i8_kernel<1, 4, HaloUnchained>), grid, dim3(128),
                           0, (hipStream_t)(uintptr_t)s, (const uint8_t*)A->data, (const float*)AS->data,
                           (const uint8_t*)B->data, BS->data, (const float*)ASUM->data,
                           (__hip_bfloat16*)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                           (int)N, (int)code_row, (int)asp2);
        return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
    }

    // two columns per wave for the Muse G256 Gate/Up projection only.
    // The M=3 crossover and all other shapes retain the single-column dispatch.
    if (K == 6656 && N == 39936 && (M == 1 || M == 2)) {
        const dim3 grid(N / 8);
#define CPW2(MR, CH)                                                                                         \
    hipLaunchKernelGGL((muse_dot<MR, 2, 0, CH>), grid, dim3(128), 0, (hipStream_t)(long)s,                   \
                       (const uint8_t *)A->data, (const float *)AS->data, (const uint8_t *)B->data,          \
                       BS->data, (const float *)ASUM->data, (__hip_bfloat16 *)Y->data, (int)M, (int)K,       \
                       (int)N, (int)ap, (int)asp, (int)code_row, (int)asp2)
        if (M == 1) {
            if (chain)
                CPW2(1, r4dchain);
            else
                CPW2(1, HaloUnchained);
        } else {
            if (chain)
                CPW2(2, r4dchain);
            else
                CPW2(2, HaloUnchained);
        }
#undef CPW2
        return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
    }
    // Single-launch strip reduction only for measured Muse geometries.
    // Preserve the stock kernel and its scratch contract outside this band.
    if (M > 0 && M <= 32) {
        const dim3 g((unsigned)(N / 16), (unsigned)((M + 15) / 16));
        if (K == 6656 && N == 256 && M >= 3) {
            if (chain)
                hipLaunchKernelGGL((muse_strip_kernel<16, 2, 1, r4dchain>), g, dim3(512), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            else
                hipLaunchKernelGGL((muse_strip_kernel<16, 2, 1, HaloUnchained>), g, dim3(512), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            return hipGetLastError() == hipSuccess ? RAD_OK : -5;
        }
        if (K == 4096 && N == 6656) {
            if (chain)
                hipLaunchKernelGGL((muse_strip_kernel<16, 1, 0, r4dchain>), g, dim3(512), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            else
                hipLaunchKernelGGL((muse_strip_kernel<16, 1, 0, HaloUnchained>), g, dim3(512), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            return hipGetLastError() == hipSuccess ? RAD_OK : -5;
        }
        if (K == 19968 && N == 6656 && M >= 2) {
            if (chain)
                hipLaunchKernelGGL((muse_strip_kernel<8, 3, 1, r4dchain>), g, dim3(256), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            else
                hipLaunchKernelGGL((muse_strip_kernel<8, 3, 1, HaloUnchained>), g, dim3(256), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            return hipGetLastError() == hipSuccess ? RAD_OK : -5;
        }
        if (K == 6656 && (N == 6656 || N == 4096) && M >= 3) {
            if (chain)
                hipLaunchKernelGGL((muse_strip_kernel<4, 2, 1, r4dchain>), g, dim3(128), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            else
                hipLaunchKernelGGL((muse_strip_kernel<4, 2, 1, HaloUnchained>), g, dim3(128), 0,
                                   (hipStream_t)(long)s, (const uint8_t *)A->data, (const float *)AS->data,
                                   (const uint8_t *)B->data, BS->data, (const float *)ASUM->data,
                                   (__hip_bfloat16 *)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                                   (int)code_row, (int)asp2);
            return hipGetLastError() == hipSuccess ? RAD_OK : -5;
        }
    }
    const bool use_gemv = M <= 4 && !(M >= 3 && ((K == 6656 && N == 39936) || (K == 19968 && N == 6656))) &&
                          !(M == 4 && ((K == 6656 && (N == 4096 || N == 6656)) || (K == 4096 && N == 6656)));
    const int rc =
        use_gemv
            ? w4a8i8_gemv(r3dh_addr(A), r3dh_addr(AS), (long)(uintptr_t)B->data, (long)(uintptr_t)BS->data,
                          r3dh_addr(ASUM), r3dh_addr(Y), (int)M, (int)K, (int)N, (int)ap, (int)asp,
                          (int)code_row, (int)asp2, chain, (hipStream_t)(long)s)
        : (M <= 32 || (N % 64))
            ? w4a8i8_nt(r3dh_addr(A), r3dh_addr(AS), (long)(uintptr_t)B->data, (long)(uintptr_t)BS->data,
                        r3dh_addr(ASUM), r3dh_addr(Y), (int)M, (int)K, (int)N, (int)ap, (int)asp,
                        (int)code_row, (int)asp2, chain, (hipStream_t)(long)s)
            : w4a8i8_tiled(r3dh_addr(A), r3dh_addr(AS), (long)(uintptr_t)B->data, (long)(uintptr_t)BS->data,
                           r3dh_addr(ASUM), r3dh_addr(Y), (int)M, (int)K, (int)N, (int)ap, (int)asp,
                           (int)code_row, (int)asp2, a->scratch, a->scratch_bytes, chain,
                           (hipStream_t)(long)s);
    return rc == 0 ? RAD_OK : R3DH_NO(rc == -1 ? RAD_E_SHAPE : RAD_E_DEVICE);
}

extern "C" int64_t r3dh_rad_gemm_w4a8i8_asym_g256_scratch(const RadArgs *a) {
    const long long M = r3dh_geti_or(a, "M", 0);
    const long long N = r3dh_geti_or(a, "N", 0);
    const long long K = r3dh_geti_or(a, "K", 0);
    if (N != 256 || K != 6656 || M < 33)
        return 0;
    return 26LL * (M < 256 ? M : 256) * N * sizeof(float);
}

/* ================================================================== the layout hook
 *
 * The asym grid's stored form: operand 3 carries the (scale, offset) pair joined, both f16 on
 * {1, group} -- the offset is the grid's fractional zero-point (fp16 low/scale), read where the
 * integer grids carry a u8 zero -- and the codes a plain plane on operand 2 which libref finds by
 * role. The group is the band's (256 here). */
extern "C" int r3dh_rad_layout_w4a8i8_asym(const RadParam *p, int n_p, int operand, const RadEncoding *enc,
                                           const int *sel, const RadTensor *planes, int n, RadLayout *out) {
    if (n < 2 || operand != 3)
        return RAD_E_UNSUPPORTED;
    const char *dt = r3d_pgets(p, n_p, "dtype");
    if (!dt || std::strcmp(dt, "w4a8i8_asym") != 0)
        return RAD_E_DTYPE;
    const long long group = r3d_pgeti_or(p, n_p, "group", 0);
    if (group != 256)
        return RAD_E_DTYPE;
    if (!planes || !enc || !rad_enc_is(enc, "affine"))
        return RAD_E_DTYPE;
    if (enc->transform[0])
        return RAD_E_DTYPE;
    if (!enc || enc->n_planes < 3 || !sel)
        return RAD_E_DTYPE;
    if (n != 2)
        return RAD_E_DTYPE;
    for (int i = 0; i < 2; ++i) {
        const char *want = i == 0 ? "scale" : "zero";
        if (sel[i] < 0 || sel[i] >= enc->n_planes)
            return RAD_E_DTYPE;
        if (std::strncmp(enc->plane[sel[i]].role, want, RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
    }
    int codes = -1;
    for (int i = 0; i < enc->n_planes; ++i)
        if (std::strncmp(enc->plane[i].role, "codes", RAD_ENC_STR) == 0) {
            codes = i;
            break;
        }
    if (codes < 0 || enc->plane[codes].dtype != RAD_U4)
        return RAD_E_DTYPE;
    if (enc->plane[codes].block[0] != 1 || enc->plane[codes].block[1] != 1)
        return RAD_E_DTYPE;
    for (int i = 0; i < 2; ++i) {
        const RadEncPlane &q = enc->plane[sel[i]];
        const RadTensor &t = planes[i];
        if (q.kind != RAD_PLANE_TILED)
            return RAD_E_DTYPE;
        if (q.block[0] != 1 || q.block[1] != group)
            return RAD_E_DTYPE;
        if (i == 0) {
            if (t.dtype != RAD_F16)
                return RAD_E_DTYPE;
        } else {
            if (t.dtype != RAD_F16)
                return RAD_E_DTYPE; /* the fractional offset is f16 */
        }
    }
    return rad_planes_layout(enc, sel, planes, n, out);
}

extern "C" int r3dh_rad_relayout_w4a8i8_asym(const RadParam *p, int n_p, int operand, const RadEncoding *enc,
                                             const int *sel, const RadTensor *planes, int n_planes, void *dst,
                                             int64_t dst_bytes) {
    (void)p;
    (void)n_p;
    if (operand != 3)
        return RAD_E_UNSUPPORTED;
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}
