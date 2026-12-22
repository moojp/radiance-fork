/* r3dh_fused_silu_mul_quant_i8g.hip -- silu_mul + quant_act_i8g in one kernel.
 *
 * The unfused chain writes the gated product as a bf16 plane and quant_act_i8g reads it back.
 * This kernel keeps the product in registers, but rounds it to bf16 first, exactly as
 * silu_mul_kernel stores it, and hands the bf16-rounded value to quant_act_i8g's quantiser.
 * The codes, scales and asum therefore match the chain bit for bit: the product formula is
 * silu_mul_kernel's (libgeneric/gen_model_bf16.hip:581), the rounding is f32_to_bf16, and
 * the quantiser is quant_act_i8g_kernel's (libr3d/r3d_quant_fp8.hip:163-225) -- one block
 * per row, 256 threads, a lane four columns, the amax a r3d_xor_max<32> butterfly, the scale
 * amax * (1.0f / 127.0f) (1.0f for an all-zero group), codes clamp_top(v * (1/sc), 127)
 * rounded by f32_to_i8_rtne, and asum the r3d_xor_sum<32> of the lane code sums at
 * asum[gi * mpad + row].
 *
 * The gate and up halves are read as uint2 (four bf16 each) per lane sub-block. A lane's
 * four columns are contiguous, so the two uint2 loads cover the sub-block; the shim
 * requires the gu base 8-aligned and the row pitch a multiple of 4, which keeps every
 * uint2 load aligned. Padding columns c >= n contribute v = 0.0f, as in quant_act_i8g.
 *
 * Chain: group == 256 and r3dh_chain_small(a, 64) selects the r4dchain form, as
 * r3d_rad_quant_act_i8g does. */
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

constexpr float kTopI8 = 127.0f;

/* q8_group's clamp, in its order and with its comparisons, at the codec's top. Not
 * fminf/fmaxf: they replace a NaN with the bound, and the reference encodes a NaN
 * activation as the format's NaN. As in r3d_quant_fp8.hip. */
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

/* q8_group's scale from the group's amax: multiplied by the reciprocal of `top`, not divided. */
__device__ __forceinline__ float group_scale(float am, float top) {
    return am > 0.0f ? am * (1.0f / top) : 1.0f;
}

/* The j-th bf16 of a uint2 holding four: x holds columns 0 and 1, y columns 2 and 3. */
__device__ __forceinline__ uint16_t u2_bf16(const uint2 w, uint32_t j) {
    const uint32_t word = (j < 2) ? w.x : w.y;
    return (uint16_t)(word >> (16 * (j & 1)));
}

/* ================================================================== silu_mul_quant_i8g
 *
 * gu [M][2n] bf16, gate first then up; q [M][n] i8 row-major; s [M][ceil(n/group)] f32;
 * asum [ngrp][mpad] f32, optional. One block a row, as quant_act_i8g_kernel. */
template <int GROUP, class CH>
__global__ __launch_bounds__(kThreads) R3D_WAVES(8) void silu_mul_quant_i8g_kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ q, float* __restrict__ s,
    float* __restrict__ asum, uint32_t n, uint32_t ngrp, uint32_t gu_ld, uint32_t s_ld,
    uint32_t mpad) {
    if (CH::on) r3dh_chain_wait();
    constexpr int kSub   = GROUP >= (int)kWaveCols ? GROUP / (int)kWaveCols : 1;
    constexpr int kPer   = GROUP < (int)kWaveCols ? (int)kWaveCols / GROUP : 1;
    constexpr int kLanes = GROUP < (int)kWaveCols ? (int)(GROUP / kColsPerLane) : (int)kWave;
    static_assert(kLanes >= 1 && kLanes <= (int)kWave, "a group spans at most one wave");

    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint8_t* __restrict__ qr = q + (size_t)row * n;

    const uint32_t nunit = (ngrp + kPer - 1) / kPer;
    for (uint32_t u = wave; u < nunit; u += kWaves) {
        const uint32_t g0 = u * kPer, cbase = g0 * GROUP;
        float v[kSub][kColsPerLane];
        float am = 0.0f;
#pragma unroll
        for (int sb = 0; sb < kSub; ++sb) {
            const uint32_t c0 = cbase + (uint32_t)sb * kWaveCols + lane * kColsPerLane;
            if (c0 < n) {
                /* One uint2 for the gate half and one for the up half. n and c0 are
                 * multiples of 4, so the sub-block is whole: either all four columns
                 * are in the row or none are. */
                const uint2 gw = *(const uint2*)(gr + c0);
                const uint2 uw = *(const uint2*)(gr + n + c0);
#pragma unroll
                for (uint32_t j = 0; j < kColsPerLane; ++j) {
                    /* silu_mul_kernel verbatim, then the bf16 rounding it stores:
                     * the quantiser reads the bf16 value, not the f32 product. */
                    const float g = bf16_to_f32(u2_bf16(gw, j));
                    const uint16_t h = f32_to_bf16((g / (1.0f + expf(-g))) *
                                                   bf16_to_f32(u2_bf16(uw, j)));
                    v[sb][j] = bf16_to_f32(h);
                }
            } else {
#pragma unroll
                for (uint32_t j = 0; j < kColsPerLane; ++j) v[sb][j] = 0.0f;  /* padding */
            }
            float m = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < kColsPerLane; ++j) m = fmaxf(m, fabsf(v[sb][j]));
            am = fmaxf(am, r3d_xor_max<kLanes>(m));
        }
        const float sc = group_scale(am, kTopI8);
        if ((lane & (kLanes - 1)) == 0) {
            const uint32_t gi = (kSub > 1) ? g0 : g0 + lane / kLanes;
            if (gi < ngrp) s[(size_t)row * s_ld + gi] = sc;
        }
        const float inv = 1.0f / sc;
        /* Codes computed once per sub-group: when asum is active the same four codes
         * feed both the store and the code sum below (no second f32_to_i8_rtne pass). */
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
        /* The group's activation-code sum, for the asym GEMM's offset*sum(a) term. Padding is a
         * zero code so it drops out; the reduce matches the scale's lane group (kLanes). */
        if (asum) {
            int lsum = 0;
#pragma unroll
            for (int sb = 0; sb < kSub; ++sb)
#pragma unroll
                for (uint32_t j = 0; j < kColsPerLane; ++j)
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

}  /* namespace */

/*   gu  [M][2n]               bf16, gate first then up, `gu_ld` elements a row (0 = 2n)
 *   q   [M][n]                i8, dense and row-major
 *   s   [M][ceil(n/group)]    f32, `s_ld` elements a row (0 = ceil(n/group))
 *   asum [G][mpad] (optional) f32, the per-(group, row) code sum, group-major
 *
 * Return codes as r3d_quant_act_i8g_impl's: 0, -1 a null pointer, -2 a bad extent,
 * -3 a pitch that does not describe the operand, -4 the HIP launch failed. */
static int silu_mul_quant_i8g_impl(const void* gu, void* q, void* s, const void* asum, int M,
                                   int n, int group, long long gu_ld, long long s_ld, int mpad,
                                   long stream, bool chain) {
    if (!gu || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % (int)kColsPerLane) return -3;          /* a lane owns four columns; see the kernel */
    if (group < 4 || group > 512 || (group & (group - 1))) return -2;
    const int ngrp = (n + group - 1) / group;
    if (!gu_ld) gu_ld = 2LL * n;
    if (!s_ld) s_ld = ngrp;
    if (gu_ld < 2LL * n || s_ld < ngrp) return -3;
    if (gu_ld % (int)kColsPerLane) return -3;      /* a uint2 load needs a 4-aligned row */
    if (asum && mpad <= 0) return -3;

    const hipStream_t st = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kThreads);
#define R3D_SMQ(G)                                                                                  \
    do {                                                                                            \
        if (chain && (G) == 256)                                                                    \
            R3D_KLAUNCH((silu_mul_quant_i8g_kernel<G, r4dchain>), grid, block, st,                  \
                        (const uint16_t*)gu, (uint8_t*)q, (float*)s, (float*)asum, (uint32_t)n,   \
                        (uint32_t)ngrp, (uint32_t)gu_ld, (uint32_t)s_ld, (uint32_t)mpad);          \
        else                                                                                        \
            R3D_KLAUNCH((silu_mul_quant_i8g_kernel<G, HaloUnchained>), grid, block, st,             \
                        (const uint16_t*)gu, (uint8_t*)q, (float*)s, (float*)asum, (uint32_t)n,   \
                        (uint32_t)ngrp, (uint32_t)gu_ld, (uint32_t)s_ld, (uint32_t)mpad);          \
    } while (0)
    switch (group) {
        case 4:   R3D_SMQ(4);   break;
        case 8:   R3D_SMQ(8);   break;
        case 16:  R3D_SMQ(16);  break;
        case 32:  R3D_SMQ(32);  break;
        case 64:  R3D_SMQ(64);  break;
        case 128: R3D_SMQ(128); break;
        case 256: R3D_SMQ(256); break;
        case 512: R3D_SMQ(512); break;
        default:  return -2;
    }
#undef R3D_SMQ
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
/* Shim helpers, copied from r3d_quant_fp8.hip (they are file-local there, not in a
 * header): the dtype checks, the refusal macro, the launch-status translation and
 * the group-width rule. */
static inline int dt_bf16(const RadTensor* t) { return r3d_is_bf16(t) ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_f32(const RadTensor* t)  { return r3d_is_f32(t)  ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_i8(const RadTensor* t)   { return r3d_is_i8(t)   ? RAD_OK : RAD_E_DTYPE; }

#define R3D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R3D_NO(_s); } while (0)

static inline int r3d_launch_status(int e) {
    switch (e) {
        case  0: return RAD_OK;
        case -1: return RAD_E_INVAL;
        case -2: return RAD_E_SHAPE;
        case -3: return RAD_E_STRIDE;
        default: return RAD_E_DEVICE;
    }
}

/* The group must be a power of two from 4 to 512, the instantiated widths. As in libref,
 * `group <= 0 || group > n` means one scale a row (n). Returns 0 on refusal. */
static inline int r3d_group_of(long long g, long long n) {
    if (g <= 0 || g > n) g = n;
    return (g >= 4 && g <= 512 && (g & (g - 1)) == 0) ? (int)g : 0;
}

/* ------------------------------------------------------------------ silu_mul_quant_i8g */

enum { SMQ_GU = 0, SMQ_Q, SMQ_S, SMQ_ASUM };

/* gu [M][2n] bf16, gate first then up; codes [M][n] i8 row-major; scale
 * [M][ceil(n/group)] f32; asum [ngrp][mpad] f32, optional. Params: M (range), n,
 * group (default 256), dtype. The product is rounded to bf16 before quantisation,
 * as silu_mul + quant_act_i8g store and read it. */
extern "C" int r3d_rad_silu_mul_quant_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* gu  = r3d_opt(a, SMQ_GU);
    const RadTensor* q   = r3d_opt(a, SMQ_Q);
    const RadTensor* sc  = r3d_opt(a, SMQ_S);
    const RadTensor* asum = r3d_opt(a, SMQ_ASUM);   /* optional: the group code sums */
    if (!gu || !q || !sc) return R3D_NO(RAD_E_INVAL);
    if (gu->rank < 1) return R3D_NO(RAD_E_SHAPE);
    R3D_NEED(dt_bf16(gu));
    R3D_NEED(dt_i8(q));
    R3D_NEED(dt_f32(sc));

    const long long last = r3d_dim(gu, (int)gu->rank - 1);
    const long long n = r3d_geti_or(a, "n", last / 2);
    if (n <= 0 || n % kColsPerLane || last != 2 * n) return R3D_NO(RAD_E_SHAPE);
    const int group = r3d_group_of(r3d_geti_or(a, "group", 256), n);
    if (!group) return R3D_NO(RAD_E_SHAPE);
    const long long ngrp = (n + group - 1) / group;

    long long rows = 0, qrows = 0, srows = 0;
    const long long gu_ld = r3d_rows_pitch(gu, 2 * n, &rows);
    const long long q_ld  = r3d_rows_pitch(q, n, &qrows);
    const long long s_ld  = r3d_rows_pitch(sc, ngrp, &srows);
    if (gu_ld < 0 || s_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || rows > 0x7fffffffLL || n > 0x7fffffffLL) return R3D_NO(RAD_E_SHAPE);
    if (gu_ld % kColsPerLane) return R3D_NO(RAD_E_STRIDE);   /* uint2 loads need 8-byte rows */
    if (q_ld != n || qrows < rows || r3d_numel(q) < rows * n) return R3D_NO(RAD_E_SHAPE);
    if (srows < rows || r3d_numel(sc) < rows * ngrp) return R3D_NO(RAD_E_SHAPE);
    long long mpad = 0;
    if (asum && asum->data) {
        R3D_NEED(dt_f32(asum));
        if (asum->rank != 2 || asum->shape[0] != ngrp) return R3D_NO(RAD_E_SHAPE);
        /* The stride is the buffer's own row pitch (declared at max_tok, so it can exceed
         * ceil(rows/16)*16); the kernel writes asum[gi*pitch + row] and the GEMM reads it back
         * with the same pitch. */
        long long arows = 0;
        const long long a_ld = r3d_rows_pitch(asum, asum->shape[1], &arows);
        if (a_ld < 0 || arows != ngrp) return R3D_NO(RAD_E_STRIDE);
        mpad = a_ld;
        if (mpad < ((rows + 15) / 16) * 16) return R3D_NO(RAD_E_STRIDE);
        if (!r3d_aligned(r3d_p(asum), 4)) return R3D_NO(RAD_E_ALIGN);
    } else {
        asum = nullptr;
    }
    if (!r3d_aligned(r3d_p(gu), 8) || !r3d_aligned(r3d_p(q), 4) || !r3d_aligned(r3d_p(sc), 4))
        return R3D_NO(RAD_E_ALIGN);

    const bool chain = group == 256 && r3dh_chain_small(a, 64);
    return r3d_launch_status(silu_mul_quant_i8g_impl(gu->data, q->data, sc->data,
                                                     asum ? asum->data : nullptr, (int)rows,
                                                     (int)n, group, gu_ld, s_ld, (int)mpad,
                                                     (long)(uintptr_t)stream, chain));
}
