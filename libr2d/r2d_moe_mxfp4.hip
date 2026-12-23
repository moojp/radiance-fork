/* r2d_moe_mxfp4.hip -- OCP-MXFP4 grouped MoE GEMM (moe_gemm_q, dtype=mxfp4a8) and clamped
 * relu^2 + per-32 FP8 E4M3 activation quantiser (relu2_clamped_quant_fp8, group=32) on RDNA2.
 *
 * RDNA2 (gfx103x) has no native FP8 or matrix instructions, so both finite E4M3 activations and
 * E2M1 weight codes are widened exactly to IEEE FP16 and contracted via VOP3P v_dot2_f32_f16
 * (two f16 MACs per lane per cycle into f32) over each 32-element OCP MX block before folding
 * the activation f32 scale and weight E8M0 scale in f32.
 */
#include "r2d_args.h"
#include "r2d_codecs.h"
#include "r2d_common.h"
#include "r2d_moe.h"
#include "r2d_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using namespace r2d_moe;

constexpr int kWave       = 32;
constexpr int kSegThreads = 256;
constexpr int kKL         = 4;
constexpr int kSlots      = kSegThreads / kKL;  /* 64 output columns per block */
constexpr int kMxBlk      = 32;                 /* OCP MXFP4 scale block width */

/* Exact IEEE FP16 bit patterns for the 16 OCP E2M1 codes:
 *   0..7:  +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0
 *   8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 */
__device__ __constant__ uint16_t kE2m1F16[16] = {
    0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
    0x8000u, 0xb800u, 0xbc00u, 0xbe00u, 0xc000u, 0xc200u, 0xc400u, 0xc600u,
};

/* Every finite FP8 E4M3FN byte maps exactly to an IEEE FP16 value (even the smallest E4M3
 * subnormal 2^-9 is a normal FP16 with exponent 6). Only 0x7f / 0xff are NaN. */
__device__ __forceinline__ uint16_t fp8e4m3_to_f16(uint8_t b) {
    const uint32_t s = ((uint32_t)(b & 0x80u)) << 8;
    const uint32_t e = (b >> 3) & 0x0fu;
    const uint32_t m = b & 0x07u;
    if (e == 0u) {
        if (m == 0u) return (uint16_t)s;
        /* Subnormal m * 2^-9: normalize by leading bit of 3-bit mantissa m in 1..7. */
        if (m >= 4u) return (uint16_t)(s | (8u << 10) | ((m & 3u) << 8));
        if (m >= 2u) return (uint16_t)(s | (7u << 10) | ((m & 1u) << 9));
        return (uint16_t)(s | (6u << 10));
    }
    if (e == 15u && m == 7u) return (uint16_t)(s | 0x7e00u);
    return (uint16_t)(s | ((e + 8u) << 10) | (m << 7));
}

/* OCP E8M0 block scale: 2^(e - 127), 0 -> 2^-127 (f32 subnormal 0x00400000), 255 -> NaN. */
__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0xffu) return __uint_as_float(0x7fc00000u);
    if (e == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = r2d_bits_of(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    return r2d_float_of(e);
}

struct MoeMxCls {
    const void*    w;
    const uint8_t* s;
    size_t         w_s0;        /* byte stride between experts (0 = pointer array) */
    size_t         s_s0;        /* byte stride between experts (0 = pointer array) */
    uint32_t       n, k;
    uint32_t       w_row_bytes; /* bytes per weight row (k / 2 or padded) */
    uint32_t       s_ld;        /* bytes per scale row (>= k / 32) */
};

template <int MT>
__global__ __launch_bounds__(kSegThreads) void moe_mxfp4_seg_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS, int32_t has_as,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, int32_t T, int32_t N, int32_t n_expert, int32_t top_k,
    int32_t a_sorted, int32_t a_lim, int32_t a_ld, int32_t as_ld, int32_t y_ld, uint32_t parts,
    uint32_t fy, int32_t a_shift, MoeMxCls c0, MoeMxCls c1) {
    constexpr int kRowWave = kWave / kKL;  /* 8 columns per wave */

    uint32_t e = 0, r0 = 0, re = 0;
    if (!moe_tile_of((uint32_t)blockIdx.x, off, (uint32_t)n_expert, (uint32_t)T, (uint32_t)MT,
                     &e, &r0, &re))
        return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int kl   = lane & (kKL - 1);
    const int slot = wave * kRowWave + lane / kKL;
    const int n    = (int)blockIdx.y * kSlots + slot;

    if (e == UINT32_MAX) {
        if (kl == 0 && n < N) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int i = (int)r0 + m;
                if (i < (int)re) Y[(size_t)i * y_ld + n] = 0u;
            }
        }
        return;
    }

    const MoeMxCls c = (e & 1u) ? c1 : c0;
    const uint32_t ix = e >> 1;
    const uint8_t* __restrict__ Wp = (const uint8_t*)moe_wtab_at((const void* const*)c.w, c.w_s0, ix);
    const uint8_t* __restrict__ Sp = (const uint8_t*)moe_wtab_at((const void* const*)c.s, c.s_s0, ix);

    __shared__ __align__(16) uint32_t sA[MT][16];

    int32_t s_tok[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        int32_t t = -1;
        const int i = (int)r0 + r;
        if (i < (int)re) {
            const int32_t f = sorted[i];
            if (f >= 0) {
                const int tok = a_sorted ? i : (int)(f / top_k);
                if (tok < a_lim) t = tok;
            }
        }
        s_tok[r] = t;
    }

    const uint32_t nn  = (uint32_t)(n < N ? n : 0);
    const uint32_t pp  = fy ? nn / fy : 0u;
    const uint32_t jj  = nn - pp * fy;
    const uint32_t fc  = c.n / parts;
    const bool col_live = (n < N) && (pp < parts) && (jj < fc);
    const uint32_t wrow = col_live ? pp * fc + jj : 0u;
    const uint8_t* __restrict__ b_row = Wp + (size_t)wrow * c.w_row_bytes;
    const uint8_t* __restrict__ s_row = Sp + (size_t)wrow * c.s_ld;
    const bool w_aligned4 = (((uintptr_t)Wp | (uintptr_t)c.w_row_bytes) & 3u) == 0;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ngrp = (int)(c.k / (uint32_t)kMxBlk);

    for (int g = 0; g < ngrp; ++g) {
        const int k0 = g * kMxBlk;

        if constexpr (MT > 1) {
            for (int idx = tid; idx < MT * 16; idx += kSegThreads) {
                const int r = idx >> 4;
                const int p = idx & 15;
                const int32_t t = s_tok[r];
                uint32_t dw = 0u;
                if (t >= 0) {
                    const uint8_t* __restrict__ ap = A + (size_t)t * a_ld + k0 + p * 2;
                    dw = (uint32_t)fp8e4m3_to_f16(ap[0]) | ((uint32_t)fp8e4m3_to_f16(ap[1]) << 16);
                }
                sA[r][p] = dw;
            }
            __syncthreads();
        }

        float sub[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) sub[m] = 0.0f;

        if (col_live) {
            const uint8_t* __restrict__ bp = b_row + (size_t)g * 16 + kl * 4;
            const uint32_t wv = w_aligned4
                ? *(const uint32_t*)bp
                : ((uint32_t)bp[0] | ((uint32_t)bp[1] << 8) |
                   ((uint32_t)bp[2] << 16) | ((uint32_t)bp[3] << 24));
            uint32_t bw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (wv >> (j * 8)) & 0xffu;
                bw[j] = (uint32_t)kE2m1F16[byte & 0x0fu] |
                        ((uint32_t)kE2m1F16[byte >> 4] << 16);
            }
            if constexpr (MT == 1) {
                const int32_t t = s_tok[0];
                if (t >= 0) {
                    const uint8_t* __restrict__ ap = A + (size_t)t * a_ld + k0 + kl * 8;
                    uint32_t aw[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        aw[j] = (uint32_t)fp8e4m3_to_f16(ap[j * 2]) |
                                ((uint32_t)fp8e4m3_to_f16(ap[j * 2 + 1]) << 16);
                    sub[0] = dot2_f16x2(aw[0], bw[0], sub[0]);
                    sub[0] = dot2_f16x2(aw[1], bw[1], sub[0]);
                    sub[0] = dot2_f16x2(aw[2], bw[2], sub[0]);
                    sub[0] = dot2_f16x2(aw[3], bw[3], sub[0]);
                }
            } else {
                const int base = kl * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint32_t a0 = sA[m][base + 0];
                    const uint32_t a1 = sA[m][base + 1];
                    const uint32_t a2 = sA[m][base + 2];
                    const uint32_t a3 = sA[m][base + 3];
                    sub[m] = dot2_f16x2(a0, bw[0], sub[m]);
                    sub[m] = dot2_f16x2(a1, bw[1], sub[m]);
                    sub[m] = dot2_f16x2(a2, bw[2], sub[m]);
                    sub[m] = dot2_f16x2(a3, bw[3], sub[m]);
                }
            }
        }

        const float sb = col_live ? e8m0_to_f32(s_row[g]) : 0.0f;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float s = sub[m];
            s = s + r2d_xor_lane_f<1>(s);
            s = s + r2d_xor_lane_f<2>(s);
            const int32_t t = s_tok[m];
            const float sa = (has_as && t >= 0) ? AS[(size_t)t * as_ld + (g >> a_shift)] : 1.0f;
            acc[m] = acc[m] + (s * sa) * sb;
        }
        if constexpr (MT > 1) __syncthreads();
    }

    if (kl == 0 && n < N) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i = (int)r0 + m;
            if (i >= (int)re) continue;
            Y[(size_t)i * y_ld + n] = f32_to_bf16(col_live && s_tok[m] >= 0 ? acc[m] : 0.0f);
        }
    }
}

static int moe_mx_cls_of(const RadTensor* w, const RadTensor* s, long long cnt, long long n,
                         long long k, MoeMxCls* c) {
    if (!w || !s || w->rank != 3 || s->rank != 3) return R2D_NO(RAD_E_SHAPE);
    const long long ng = k / kMxBlk;
    if (w->shape[0] < cnt || w->shape[1] < n || w->shape[2] < k) return R2D_NO(RAD_E_SHAPE);
    if (s->shape[0] < cnt || s->shape[1] < n || s->shape[2] < ng) return R2D_NO(RAD_E_SHAPE);
    if (w->stride[2] != 1 || s->stride[2] != 1) return R2D_NO(RAD_E_STRIDE);
    if (w->stride[1] < k || (w->stride[1] & 7) != 0 || s->stride[1] < ng)
        return R2D_NO(RAD_E_STRIDE);
    if (w->stride[0] < 0 || (w->stride[0] & 7) != 0 || s->stride[0] < 0)
        return R2D_NO(RAD_E_STRIDE);
    if (!r2d_p(w) || !r2d_p(s)) return R2D_NO(RAD_E_INVAL);
    c->w           = r2d_p(w);
    c->s           = (const uint8_t*)r2d_p(s);
    c->w_s0        = (size_t)(w->stride[0] / 2);  /* 4-bit codes -> byte stride */
    c->s_s0        = (size_t)s->stride[0];        /* 8-bit E8M0 scales */
    c->n           = (uint32_t)n;
    c->k           = (uint32_t)k;
    c->w_row_bytes = (uint32_t)(w->stride[1] / 2);
    c->s_ld        = (uint32_t)s->stride[1];
    return RAD_OK;
}

/* One wave32 per 32-element group of relu2_clamped_quant_fp8 (group=32). */
template <bool UE8M0>
__global__ __launch_bounds__(256) void relu2_clamped_quant_fp8_g32_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, const int32_t* __restrict__ active_rows, int64_t rows, int64_t ng,
    int64_t xld, int64_t qld, int64_t sld, int64_t yld, float limit, int round) {
    int64_t lim = rows;
    if (active_rows) {
        const int64_t ar = (int64_t)(*active_rows);
        lim = ar <= 0 ? 0 : (ar < rows ? ar : rows);
    }
    const int64_t total_groups = lim * ng;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const int64_t g0 = (int64_t)blockIdx.x * 8 + (int64_t)wave;
    const int64_t step = (int64_t)gridDim.x * 8;

    for (int64_t gi = g0; gi < total_groups; gi += step) {
        const int64_t r  = gi / ng;
        const int64_t kb = gi - r * ng;
        const int64_t c  = kb * 32 + (int64_t)lane;

        const float xv = bf16_to_f32(x[r * xld + c]);
        float fv = 0.0f;
        if (xv > 0.0f) {
            float t = limit * tanhf(xv / limit);
            if (round) t = bf16_to_f32(f32_to_bf16(t));
            fv = bf16_to_f32(f32_to_bf16(t * t));
        } else if (xv != xv) {
            fv = xv;
        }
        if (y) y[r * yld + c] = f32_to_bf16(fv);

        float amax = fabsf(fv);
        amax = fmaxf(amax, r2d_xor_lane_f<16>(amax));
        amax = fmaxf(amax, r2d_xor_lane_f<8>(amax));
        amax = fmaxf(amax, r2d_xor_lane_f<4>(amax));
        amax = fmaxf(amax, r2d_xor_lane_f<2>(amax));
        amax = fmaxf(amax, r2d_xor_lane_f<1>(amax));

        float sc = 1.0f;
        if (amax > 0.0f) {
            const float raw = amax * (1.0f / 448.0f);
            sc = UE8M0 ? ue8m0_ceil(raw) : raw;
        }
        /* Guard against subnormal sc where 1/sc overflows to +Inf and 0 * +Inf yields NaN. */
        const float inv = (sc >= 1.17549435e-38f) ? (1.0f / sc) : 0.0f;
        float cv = (fv == 0.0f) ? 0.0f : (inv > 0.0f ? fv * inv : fv / sc);
        if (cv >  448.0f) cv =  448.0f;
        if (cv < -448.0f) cv = -448.0f;
        q[r * qld + c] = f32_to_e4m3(cv);
        if (lane == 0) s[r * sld + kb] = sc;
    }
}

}  /* namespace */

extern "C" int r2d_rad_moe_gemm_q_mxfp4(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "mxfp4a8") != 0) return R2D_NO(RAD_E_DTYPE);
    if (r2d_geti_or(a, "group", 0) != 128) return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = r2d_opt(a, 0);
    const RadTensor* As = r2d_opt(a, 1);
    const RadTensor* W0 = r2d_opt(a, 2);
    const RadTensor* S0 = r2d_opt(a, 3);
    const RadTensor* ST = r2d_opt(a, 4);
    const RadTensor* OF = r2d_opt(a, 5);
    const RadTensor* W1 = r2d_opt(a, 6);
    const RadTensor* S1 = r2d_opt(a, 7);
    const RadTensor* Y  = r2d_opt(a, 8);
    if (!A || !W0 || !S0 || !ST || !OF || !W1 || !S1 || !Y) return R2D_NO(RAD_E_INVAL);
    if (r2d_opt(a, 9)) return R2D_NO(RAD_E_UNSUPPORTED);

    if (A->dtype != RAD_F8E4M3 || W0->dtype != RAD_FP4E2M1 || W1->dtype != RAD_FP4E2M1 ||
        !r2d_is_bf16(Y) ||
        (S0->dtype != RAD_E8M0 && S0->dtype != RAD_U8) ||
        (S1->dtype != RAD_E8M0 && S1->dtype != RAD_U8))
        return R2D_NO(RAD_E_DTYPE);
    if (ST->dtype != RAD_I32 || OF->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (As && As->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    const long long N0 = r2d_geti_or(a, "N", 0);
    const long long K0 = r2d_geti_or(a, "K", 0);
    const long long N1 = r2d_geti_or(a, "N_odd", N0);
    const long long K1 = r2d_geti_or(a, "K_odd", K0);
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    const long long ag = r2d_geti_or(a, "a_group", 128);
    if (N0 < 1 || K0 < 128 || N1 < 1 || K1 < 128 || (K0 % 128) != 0 || (K1 % 128) != 0 ||
        parts < 1 || n_expert < 1 || top_k < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (ag != 32 && ag != 128) return R2D_NO(RAD_E_UNSUPPORTED);
    if (N0 % parts || N1 % parts) return R2D_NO(RAD_E_SHAPE);

    const long long N = N0 > N1 ? N0 : N1;
    const long long K = K0 > K1 ? K0 : K1;
    if (N > 0x7fffffffLL || K > 0x7fffffffLL || n_expert > 65536LL) return R2D_NO(RAD_E_SHAPE);

    long long yrows = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (y_ld < N || yrows < 1) return R2D_NO(RAD_E_STRIDE);
    const long long T = yrows;
    if (T > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ST) < T || r2d_numel(OF) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

    int a_sorted = 0;
    const char* ord = r2d_gets(a, "a_order");
    if (ord && *ord) {
        if (!std::strcmp(ord, "sorted"))    a_sorted = 1;
        else if (std::strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    if (T % top_k) return R2D_NO(RAD_E_SHAPE);
    const long long AR = a_sorted ? T : T / top_k;
    long long arows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    if (a_ld < K || arows < AR) return R2D_NO(RAD_E_STRIDE);

    const long long nga = K / ag;
    long long as_ld = 0;
    if (As) {
        long long srows = 0;
        as_ld = r2d_rows_pitch(As, nga, &srows);
        if (as_ld < nga || srows < AR) return R2D_NO(RAD_E_STRIDE);
    }

    MoeMxCls cls[2] = { MoeMxCls{}, MoeMxCls{} };
    const long long cnt[2] = { (n_expert + 1) / 2, n_expert / 2 };
    const long long Nq[2] = { N0, N1 }, Kq[2] = { K0, K1 };
    const RadTensor* Wt[2] = { W0, W1 };
    const RadTensor* St[2] = { S0, S1 };
    for (int q = 0; q < 2; ++q) {
        if (cnt[q] <= 0) continue;
        const int rc = moe_mx_cls_of(Wt[q], St[q], cnt[q], Nq[q], Kq[q], &cls[q]);
        if (rc < 0) return rc;
    }

    long long avg = (T + n_expert - 1) / n_expert;
    if (avg < 1) avg = 1;
    int mt = 1;
    while (mt < avg && mt < 16) mt <<= 1;

    const uint32_t fy      = (uint32_t)(N / parts);
    const int32_t  a_shift = (ag == 128) ? 2 : 0;
    const uint32_t parts_u = (uint32_t)parts;
    const long long ny     = (N + kSlots - 1) / kSlots;
    const long long nx     = (T + (long long)mt - 1) / mt + n_expert + 1;
    if (ny > 65535LL || nx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)nx, (unsigned)ny);
    const dim3 block((unsigned)kSegThreads);
    const hipStream_t st = (hipStream_t)stream;

#define R2D_MX_LAUNCH(MTV)                                                                      \
    moe_mxfp4_seg_kernel<MTV><<<grid, block, 0, st>>>(                                          \
        (const uint8_t*)r2d_p(A), (const float*)(As ? r2d_p(As) : nullptr),                     \
        (int32_t)(As != nullptr), (const int32_t*)r2d_p(ST), (const int32_t*)r2d_p(OF),         \
        (uint16_t*)r2d_wp(Y), (int32_t)T, (int32_t)N, (int32_t)n_expert, (int32_t)top_k,        \
        a_sorted, (int32_t)AR, (int32_t)a_ld, (int32_t)as_ld, (int32_t)y_ld, parts_u, fy,       \
        a_shift, cls[0], cls[1])

    if (mt <= 1)       R2D_MX_LAUNCH(1);
    else if (mt == 2)  R2D_MX_LAUNCH(2);
    else if (mt <= 4)  R2D_MX_LAUNCH(4);
    else if (mt <= 8)  R2D_MX_LAUNCH(8);
    else               R2D_MX_LAUNCH(16);

#undef R2D_MX_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

extern "C" int r2d_rad_relu2_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R2D_NO(RAD_E_INVAL);
    const RadTensor* x  = r2d_opt(a, 0);
    const RadTensor* q  = r2d_opt(a, 1);
    const RadTensor* s  = r2d_opt(a, 2);
    const RadTensor* y  = r2d_opt(a, 3);
    const RadTensor* ar = r2d_opt(a, 4);
    if (!x || !q || !s || !r2d_p(x) || !r2d_wp(q) || !r2d_wp(s)) return R2D_NO(RAD_E_INVAL);
    if (y && !r2d_wp(y)) y = nullptr;
    if (ar && !r2d_p(ar)) ar = nullptr;
    if (!r2d_is_bf16(x) || q->dtype != RAD_F8E4M3 || s->dtype != RAD_F32 ||
        (y && !r2d_is_bf16(y)) || (ar && ar->dtype != RAD_I32))
        return R2D_NO(RAD_E_DTYPE);
    if (ar && r2d_numel(ar) < 1) return R2D_NO(RAD_E_SHAPE);
    const double limit = rad_args_getf_or(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R2D_NO(RAD_E_SHAPE);
    const int round = r2d_geti_or(a, "round", 0) != 0 ? 1 : 0;
    const long long group = r2d_geti_or(a, "group", 32);
    const int ue8m0 = r2d_geti_or(a, "ue8m0", 0) != 0 ? 1 : 0;
    const long long n = r2d_geti_or(a, "n", q->rank ? q->shape[q->rank - 1] : 0);
    if (group != 32 || n <= 0 || (n & 31)) return R2D_NO(RAD_E_SHAPE);
    const long long ng = n / 32;
    long long rows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long xld = r2d_rows_pitch(x, n, &rows);
    const long long qld = r2d_rows_pitch(q, n, &qrows);
    const long long sld = r2d_rows_pitch(s, ng, &srows);
    const long long yld = y ? r2d_rows_pitch(y, n, &yrows) : 0;
    if (xld < 0 || qld < 0 || sld < 0 || yld < 0) return R2D_NO(RAD_E_STRIDE);
    if (rows <= 0 || qrows < rows || srows < rows || (y && yrows < rows))
        return R2D_NO(RAD_E_SHAPE);

    const long long total_groups = rows * ng;
    long long blks = (total_groups + 7) / 8;
    if (blks < 1) blks = 1;
    if (blks > 65535) blks = 65535;
    const hipStream_t st = (hipStream_t)stream;
    if (ue8m0) {
        relu2_clamped_quant_fp8_g32_kernel<true><<<(unsigned)blks, 256, 0, st>>>(
            (const uint16_t*)r2d_p(x), (uint8_t*)r2d_wp(q), (float*)r2d_wp(s),
            (uint16_t*)(y ? r2d_wp(y) : nullptr),
            (const int32_t*)(ar ? r2d_p(ar) : nullptr), (int64_t)rows, (int64_t)ng,
            (int64_t)xld, (int64_t)qld, (int64_t)sld, (int64_t)yld, (float)limit, round);
    } else {
        relu2_clamped_quant_fp8_g32_kernel<false><<<(unsigned)blks, 256, 0, st>>>(
            (const uint16_t*)r2d_p(x), (uint8_t*)r2d_wp(q), (float*)r2d_wp(s),
            (uint16_t*)(y ? r2d_wp(y) : nullptr),
            (const int32_t*)(ar ? r2d_p(ar) : nullptr), (int64_t)rows, (int64_t)ng,
            (int64_t)xld, (int64_t)qld, (int64_t)sld, (int64_t)yld, (float)limit, round);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
