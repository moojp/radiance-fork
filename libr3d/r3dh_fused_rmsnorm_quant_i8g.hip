/* r3dh_fused_rmsnorm_quant_i8g.hip -- rmsnorm then quant_act_i8g (group 256, asum), one pass.
 *
 * The unfused chain is rmsnorm_kernel (libgeneric/gen_model_bf16.hip:236) writing a bf16 row,
 * then quant_act_i8g_kernel (libr3d/r3d_quant_fp8.hip:163) reading that bf16 row. This kernel
 * keeps both rounding points, so it is bit-exact with the chain:
 *
 *   * the sumsq is gen_lanes_sumsq's: the first 256 threads, stride 256, eight strided loads
 *     accumulated in load order, then the tail; the block sum is the warp butterfly 16, 8, 4, 2, 1
 *     (wave_sum) then the wave partials added in wave order. s = rsqrtf(ss / n + eps).
 *   * each normed value is narrowed to bf16 before the quantiser reads it, exactly as the chain
 *     stores it: f32_to_bf16(bf16_to_f32(x) * s * (g + wadd) * mult), with g = 1.0f when w is
 *     absent. The bf16 row is staged in LDS (n * 2 bytes, 13.3 KB at n = 6656).
 *   * the quantiser is quant_act_i8g_kernel at GROUP = 256: kSub = 2, kPer = 1, kLanes = 32,
 *     amax via r3d_xor_max<32>, scale = amax * (1.0f / 127.0f) or 1.0f for an all-zero group,
 *     codes f32_to_i8_rtne(clamp_top(v * (1.0f / sc), 127.0f)) packed in column order, and
 *     asum = r3d_xor_sum<32> of the lane code sums at asum[gi * mpad + row].
 *
 * Vectorised loads: the norm pass reads x and a bf16 gain as uint32 words (four elements) and an
 * f32 gain as a uint4, packing the four bf16 results into one LDS word. The sumsq pass keeps
 * gen_lanes_sumsq's scalar strided loads: its per-thread accumulation order is the partition, and
 * a vector load of consecutive columns would change which thread accumulates which square and in
 * which order, so vectorising it would not be bit-exact. Unaligned rows fall back to scalar loads
 * in both passes; the shim aligns the gain, so the vector path is the one taken.
 *
 * Chain: group == 256 and r3dh_chain_small(a, 64) selects the r4dchain form, as
 * r3d_rad_quant_act_i8g does.
 */

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3dh_chain.h"

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

enum : uint32_t {
    kColsPerLane = 4,                          /* one dword of codes a lane */
    kWaveCols    = kWave * kColsPerLane        /* 128: the columns a wave covers */
};

constexpr int kGroup   = 256;
constexpr int kSub     = kGroup / (int)kWaveCols;   /* 2: 128-column sub-blocks a wave */
constexpr int kPer     = 1;
constexpr int kLanes   = (int)kWave;                /* 32: the whole wave covers a group */
constexpr float kTopI8 = 127.0f;

/* The quantiser's clamp, in quant_act_i8g_kernel's order and with its comparisons. */
__device__ __forceinline__ float clamp_top(float c, float top) {
    if (c > top) c = top;
    if (c < -top) c = -top;
    return c;
}

/* The four codes a lane's four columns produce, in column order: byte 0 is column c0. */
__device__ __forceinline__ uint32_t i8_codes4(const float* v, float inv) {
    const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[0] * inv, kTopI8));
    const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[1] * inv, kTopI8));
    const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[2] * inv, kTopI8));
    const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[3] * inv, kTopI8));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/* group_scale at top 127: multiplied by the reciprocal, not divided. */
__device__ __forceinline__ float group_scale(float am, float top) {
    return am > 0.0f ? am * (1.0f / top) : 1.0f;
}

/* gen_model_bf16.hip's block_sum (lines 22-31): wave_sum's butterfly is the warp reduction
 * 16, 8, 4, 2, 1, then every thread adds the wave partials in wave order, starting from 0.0f. */
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* gen_lanes_sumsq (libgeneric/gen_common.h:155) over the bf16 row: first 256 threads, stride
 * 256, unrolled by eight. Scalar loads, in the reference's order. */
__device__ __forceinline__ float lanes_sumsq(const uint16_t* __restrict__ row, uint32_t n) {
    float ss = 0.0f;
    uint32_t i = threadIdx.x;
    for (; i + 7 * kThreads < n; i += 8 * kThreads) {
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = bf16_to_f32((uint16_t)ldg_u16(row + i + (uint32_t)k * kThreads));
        #pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    for (; i < n; i += kThreads) {
        const float v = bf16_to_f32((uint16_t)ldg_u16(row + i));
        ss += v * v;
    }
    return ss;
}

/* The four gains at base, in column order: 1.0f when w is absent. Vector loads where the
 * alignment allows them (the shim aligns w; a misaligned gain falls back to scalar loads). */
template <bool WF32>
__device__ __forceinline__ void load_gains(const void* __restrict__ w, uint32_t base, float g[4]) {
    if (!w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) g[j] = 1.0f;
        return;
    }
    if constexpr (WF32) {
        if (((uintptr_t)((const float*)w + base) & 15u) == 0) {
            const r3d_u32x4 v = *(const r3d_u32x4*)((const float*)w + base);
            #pragma unroll
            for (int j = 0; j < 4; ++j) g[j] = __uint_as_float(v[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) g[j] = ldg_f32((const float*)w + base + (uint32_t)j);
        }
    } else {
        if (((uintptr_t)((const uint16_t*)w + base) & 3u) == 0) {
            const uint32_t word = ldg_u32((const uint32_t*)((const uint16_t*)w + base));
            g[0] = bf16_to_f32((uint16_t)(word & 0xffffu));
            g[1] = bf16_to_f32((uint16_t)(word >> 16));
            g[2] = bf16_to_f32((uint16_t)(ldg_u32((const uint32_t*)((const uint16_t*)w + base + 2)) & 0xffffu));
            g[3] = bf16_to_f32((uint16_t)(ldg_u32((const uint32_t*)((const uint16_t*)w + base + 2)) >> 16));
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                g[j] = bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + base + (uint32_t)j));
        }
    }
}

template <bool WF32, class CH>
__global__ __launch_bounds__(kThreads) R3D_WAVES(8) void rmsnorm_quant_i8g_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w, uint8_t* __restrict__ q,
    float* __restrict__ s, float* __restrict__ asum, uint32_t n, float eps, float wadd, float mult,
    uint32_t x_ld, uint32_t s_ld, uint32_t mpad) {
    if (CH::on) r3dh_chain_wait();
    extern __shared__ uint16_t ybuf[];
    __shared__ float red[kWaves];

    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint8_t* __restrict__ qr = q + (size_t)row * n;

    /* Pass 1: the norm factor, gen_lanes_sumsq + block_sum over the bf16 input. */
    float ss = lanes_sumsq(xr, n);
    ss = block_sum<kWaves>(ss, red);
    const float rs = rsqrtf(ss / (float)n + eps);

    /* Pass 2: the normed row, bf16-rounded, staged in LDS. Four consecutive columns a thread,
     * one uint32 word a thread. The expression keeps rmsnorm_kernel's order:
     * ((v * s) * (g + wadd)) * mult. */
    for (uint32_t base = threadIdx.x * kColsPerLane; base < n; base += kThreads * kColsPerLane) {
        float g[4];
        load_gains<WF32>(w, base, g);
        if (((uintptr_t)(xr + base) & 3u) == 0 && base + 3 < n &&
            ((uintptr_t)(ybuf + base) & 3u) == 0) {
            const uint32_t word = ldg_u32((const uint32_t*)(xr + base));
            const float v[4] = { bf16_to_f32((uint16_t)(word & 0xffffu)),
                                 bf16_to_f32((uint16_t)(word >> 16)),
                                 bf16_to_f32((uint16_t)(ldg_u32((const uint32_t*)(xr + base + 2)) & 0xffffu)),
                                 bf16_to_f32((uint16_t)(ldg_u32((const uint32_t*)(xr + base + 2)) >> 16)) };
            const float f[4] = { v[0] * rs * (g[0] + wadd) * mult, v[1] * rs * (g[1] + wadd) * mult,
                                 v[2] * rs * (g[2] + wadd) * mult, v[3] * rs * (g[3] + wadd) * mult };
            *(uint32_t*)(ybuf + base)     = bf16x2_rne(f[0], f[1]);
            *(uint32_t*)(ybuf + base + 2) = bf16x2_rne(f[2], f[3]);
        } else {
            #pragma unroll
            for (int j = 0; j < (int)kColsPerLane; ++j) {
                const uint32_t c = base + (uint32_t)j;
                if (c < n)
                    ybuf[c] = f32_to_bf16(bf16_to_f32((uint16_t)ldg_u16(xr + c)) * rs *
                                          (g[j] + wadd) * mult);
            }
        }
    }
    __syncthreads();

    /* Pass 3: quant_act_i8g_kernel's body at GROUP = 256, reading the staged bf16 row. */
    const uint32_t ngrp = (n + kGroup - 1) / kGroup;
    const uint32_t nunit = (ngrp + kPer - 1) / kPer;
    for (uint32_t u = wave; u < nunit; u += kWaves) {
        const uint32_t g0 = u * kPer, cbase = g0 * kGroup;
        float v[kSub][kColsPerLane];
        float am = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < kSub; ++sb) {
            const uint32_t c0 = cbase + (uint32_t)sb * kWaveCols + lane * kColsPerLane;
            if (c0 + 3 < n && ((uintptr_t)(ybuf + c0) & 3u) == 0) {
                const uint32_t word = *(const uint32_t*)(ybuf + c0);
                v[sb][0] = bf16_to_f32((uint16_t)(word & 0xffffu));
                v[sb][1] = bf16_to_f32((uint16_t)(word >> 16));
                const uint32_t word2 = *(const uint32_t*)(ybuf + c0 + 2);
                v[sb][2] = bf16_to_f32((uint16_t)(word2 & 0xffffu));
                v[sb][3] = bf16_to_f32((uint16_t)(word2 >> 16));
            } else {
                #pragma unroll
                for (int j = 0; j < (int)kColsPerLane; ++j) {
                    const uint32_t c = c0 + (uint32_t)j;
                    v[sb][j] = c < n ? bf16_to_f32(ybuf[c]) : 0.0f;   /* padding is a zero code */
                }
            }
            float m = 0.0f;
            #pragma unroll
            for (int j = 0; j < (int)kColsPerLane; ++j) m = fmaxf(m, fabsf(v[sb][j]));
            am = fmaxf(am, r3d_xor_max<kLanes>(m));
        }
        const float sc = group_scale(am, kTopI8);
        if ((lane & (kLanes - 1)) == 0) {
            const uint32_t gi = (kSub > 1) ? g0 : g0 + lane / kLanes;
            if (gi < ngrp) s[(size_t)row * s_ld + gi] = sc;
        }
        const float inv = 1.0f / sc;
        uint32_t codes[kSub];
        #pragma unroll
        for (int sb = 0; sb < kSub; ++sb) {
            const uint32_t c0 = cbase + (uint32_t)sb * kWaveCols + lane * kColsPerLane;
            if (asum) {
                codes[sb] = i8_codes4(v[sb], inv);
                if (c0 < n) *(uint32_t*)(qr + c0) = codes[sb];   /* row-major */
            } else if (c0 < n) {
                *(uint32_t*)(qr + c0) = i8_codes4(v[sb], inv);   /* row-major */
            }
        }
        if (asum) {
            int lsum = 0;
            #pragma unroll
            for (int sb = 0; sb < kSub; ++sb)
                #pragma unroll
                for (int j = 0; j < (int)kColsPerLane; ++j)
                    lsum += (int)(int8_t)((codes[sb] >> (8 * j)) & 0xFFu);
            const float gsum = r3d_xor_sum<kLanes>((float)lsum);
            if ((lane & (kLanes - 1)) == 0) {
                const uint32_t gi = (kSub > 1) ? g0 : g0 + lane / kLanes;
                if (gi < ngrp) asum[(size_t)gi * mpad + row] = gsum;
            }
        }
    }
    if (CH::on) r3dh_chain_done();
}

/* Launcher: 0, -1 a null pointer, -2 a bad extent, -3 a pitch that does not describe the
 * operand, -4 the HIP launch failed. GROUP is fixed at 256; `wdt` is R3D_DT_F32 or
 * R3D_DT_BF16 for a gain, R3D_DT_N for none (gain 1). */
static int r3d_rmsnorm_quant_i8g_impl(const void* x, const void* w, void* q, void* s,
                                      const void* asum, int M, int n, float eps, float wadd,
                                      float mult, long long x_ld, long long s_ld, int mpad, int wdt,
                                      long stream, bool chain) {
    if (!x || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % kColsPerLane) return -3;
    if (wdt != R3D_DT_F32 && wdt != R3D_DT_BF16 && wdt != R3D_DT_N) return -2;
    if (!x_ld) x_ld = n;
    if (!s_ld) s_ld = (n + kGroup - 1) / kGroup;
    if (x_ld < n || s_ld < (n + kGroup - 1) / kGroup) return -3;
    if (asum && mpad <= 0) return -3;

    const hipStream_t st = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kThreads);
    const size_t smem = (size_t)n * sizeof(uint16_t);
    #define R3D_RNQ(WF, CH)                                                                            \
        R3D_KLAUNCH_S((rmsnorm_quant_i8g_kernel<WF, CH>), grid, block, smem, st, (const uint16_t*)x,   \
                      w, (uint8_t*)q, (float*)s, (float*)asum, (uint32_t)n, eps, wadd, mult,          \
                      (uint32_t)x_ld, (uint32_t)s_ld, (uint32_t)mpad)
    if (wdt == R3D_DT_F32) { if (chain) R3D_RNQ(true, r4dchain); else R3D_RNQ(true, HaloUnchained); }
    else                   { if (chain) R3D_RNQ(false, r4dchain); else R3D_RNQ(false, HaloUnchained); }
    #undef R3D_RNQ
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

}  /* namespace */

/* ------------------------------------------------------------------ rmsnorm_quant_i8g
 *
 *   x     [M][n]                 bf16, `x_ld` elements a row (0 = n)
 *   w     [n]                   gain, f32 or bf16, optional (gain 1 when absent)
 *   q     [M][n]                 i8, dense and row-major
 *   s     [M][ceil(n/256)]       f32, `s_ld` elements a row (0 = ceil(n/256))
 *   asum  [G][mpad] (optional)   f32, the per-(group, row) code sum, group-major,
 *                                mpad = ceil(M/16)*16; null leaves it unbound.
 *
 * Params: `n` (default the last axis of x), `eps` (default 1e-6), `wadd` (default 0),
 * `mult` (default 1), `group` (default 256; only 256 is instantiated), `dtype` (a constraint
 * on the tensors, checked here, not a promise). `M` is the band's upper bound; the operand
 * carries the call's rows. Return codes as r3d_quant_act_i8g. */
enum { RNQ_X = 0, RNQ_W, RNQ_Q, RNQ_S, RNQ_ASUM };

static inline int dt_bf16(const RadTensor* t) { return r3d_is_bf16(t) ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_f32(const RadTensor* t)  { return r3d_is_f32(t)  ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_i8(const RadTensor* t)   { return r3d_is_i8(t)   ? RAD_OK : RAD_E_DTYPE; }

#define R3D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R3D_NO(_s); } while (0)

/* A launcher checked the geometry and answered with a code; translate it to a RAD status. */
static inline int r3d_launch_status(int e) {
    switch (e) {
        case  0: return RAD_OK;
        case -1: return RAD_E_INVAL;
        case -2: return RAD_E_SHAPE;
        case -3: return RAD_E_STRIDE;
        default: return RAD_E_DEVICE;
    }
}

extern "C" int r3d_rad_rmsnorm_quant_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* x    = r3d_opt(a, RNQ_X);
    const RadTensor* w    = r3d_opt(a, RNQ_W);   /* optional: the gain */
    const RadTensor* q    = r3d_opt(a, RNQ_Q);
    const RadTensor* sc   = r3d_opt(a, RNQ_S);
    const RadTensor* asum = r3d_opt(a, RNQ_ASUM);   /* optional: the group code sums */
    if (!x || !q || !sc) return R3D_NO(RAD_E_INVAL);
    R3D_NEED(dt_bf16(x));
    R3D_NEED(dt_i8(q));
    R3D_NEED(dt_f32(sc));

    int wdt = R3D_DT_N;
    if (r3d_has(w)) {
        if (r3d_is_f32(w)) wdt = R3D_DT_F32;
        else if (r3d_is_bf16(w)) wdt = R3D_DT_BF16;
        else return R3D_NO(RAD_E_DTYPE);
    }

    const long long n = r3d_geti_or(a, "n", r3d_dim(x, (int)x->rank - 1));
    if (n <= 0 || n % kColsPerLane) return R3D_NO(RAD_E_SHAPE);
    const long long group = r3d_geti_or(a, "group", kGroup);
    if (group != kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    const long long ngrp = (n + group - 1) / group;
    const float eps  = (float)r3d_getf(a, "eps", 1e-6);
    const float wadd = (float)r3d_getf(a, "wadd", 0.0);
    const float mult = (float)r3d_getf(a, "mult", 1.0);

    long long rows = 0, qrows = 0, srows = 0;
    const long long x_ld = r3d_rows_pitch(x, n, &rows);
    const long long q_ld = r3d_rows_pitch(q, n, &qrows);
    const long long s_ld = r3d_rows_pitch(sc, ngrp, &srows);
    if (x_ld < 0 || s_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || rows > 0x7fffffffLL || n > 0x7fffffffLL) return R3D_NO(RAD_E_SHAPE);
    if (q_ld != n || qrows < rows || r3d_numel(q) < rows * n) return R3D_NO(RAD_E_SHAPE);
    if (srows < rows || r3d_numel(sc) < rows * ngrp) return R3D_NO(RAD_E_SHAPE);
    if (r3d_has(w)) {
        if (!r3d_contig(w) || r3d_numel(w) < n) return R3D_NO(RAD_E_STRIDE);
        if (wdt == R3D_DT_F32 && !r3d_aligned(r3d_p(w), 16)) return R3D_NO(RAD_E_ALIGN);
        if (wdt == R3D_DT_BF16 && !r3d_aligned(r3d_p(w), 4)) return R3D_NO(RAD_E_ALIGN);
    }
    long long mpad = 0;
    if (asum && asum->data) {
        R3D_NEED(dt_f32(asum));
        if (asum->rank != 2 || asum->shape[0] != ngrp) return R3D_NO(RAD_E_SHAPE);
        long long arows = 0;
        const long long a_ld = r3d_rows_pitch(asum, asum->shape[1], &arows);
        if (a_ld < 0 || arows != ngrp) return R3D_NO(RAD_E_STRIDE);
        mpad = a_ld;
        if (mpad < ((rows + 15) / 16) * 16) return R3D_NO(RAD_E_STRIDE);
        if (!r3d_aligned(r3d_p(asum), 4)) return R3D_NO(RAD_E_ALIGN);
    } else {
        asum = nullptr;
    }
    if (!r3d_aligned(r3d_p(q), 4) || !r3d_aligned(r3d_p(sc), 4)) return R3D_NO(RAD_E_ALIGN);

    const bool chain = group == 256 && r3dh_chain_small(a, 64);
    return r3d_launch_status(r3d_rmsnorm_quant_i8g_impl(x->data, r3d_has(w) ? w->data : nullptr,
                                                        q->data, sc->data,
                                                        asum ? asum->data : nullptr, (int)rows, (int)n,
                                                        eps, wadd, mult, x_ld, s_ld, (int)mpad, wdt,
                                                        (long)(uintptr_t)stream, chain));
}
