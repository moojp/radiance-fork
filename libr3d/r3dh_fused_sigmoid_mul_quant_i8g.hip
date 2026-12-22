/* r3dh_fused_sigmoid_mul_quant_i8g.hip -- sigmoid(gate) * attn, then quant_act_i8g, in one pass.
 *
 * The unfused chain is sigmoid_kernel (libgeneric/gen_model_bf16.hip:472), then binary_kernel
 * mul (gen_model_bf16.hip:336-338), then quant_act_i8g_kernel (r3d_quant_fp8.hip:163-233).
 * The rounding points are kept, in order: the sigmoid is computed in f32 and narrowed to bf16,
 * widened again, multiplied by bf16_to_f32(attn) in f32, and narrowed to bf16 once more. The
 * quantiser then reads bf16_to_f32 of that narrowed product. No f32 value crosses a rounding
 * point that the unfused chain does not cross, and none is skipped.
 *
 * The quantiser is quant_act_i8g's: one workgroup a row, 256 threads, a lane four consecutive
 * columns, kWaveCols = 128. The amax is r3d_xor_max over the lanes covering a group, the scale
 * is amax * (1.0f / 127.0f) or 1.0f for an all-zero group, codes are
 * f32_to_i8_rtne(clamp_top(v * (1.0f / sc), 127.0f)) packed in column order, and asum is
 * r3d_xor_sum of the lane code sums at asum[gi * mpad + row]. Padding columns c >= n give
 * v = 0.0f, as quant_act_i8g does.
 *
 * Loads are vectorised: one uint2 (four bf16) per lane per 128-column sub-block, for attn and
 * gate alike. n is a multiple of 4, so a lane's four columns are either all inside the row or
 * all padding; the shim requires even row pitches and 8-byte-aligned input bases so every
 * uint2 load is aligned.
 *
 * The chained form is taken only for group 256 with r3dh_chain_small(a, 64), as
 * quant_act_i8g does: r4dchain brackets the body with r3dh_chain_wait / r3dh_chain_done.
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

constexpr float kTopI8 = 127.0f;

/* q8_group's clamp, in its order and with its comparisons, at the int8 top. Not fminf/fmaxf:
 * they replace a NaN with the bound, and the reference encodes a NaN activation as the
 * format's NaN. */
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

/* One uint2 (four bf16) at element offset i: low half is column i, high half column i + 2. */
__device__ __forceinline__ uint2 ld_bf4(const uint16_t* p, uint32_t i) {
    return *(const uint2*)(p + i);
}

template <int GROUP, class CH>
__global__ __launch_bounds__(kThreads) R3D_WAVES(8) void sigmoid_mul_quant_i8g_kernel(
    const uint16_t* __restrict__ attn, const uint16_t* __restrict__ gate,
    uint8_t* __restrict__ q, float* __restrict__ s, float* __restrict__ asum,
    uint32_t n, uint32_t ngrp, uint32_t attn_ld, uint32_t gate_ld, uint32_t s_ld,
    uint32_t mpad) {
    if (CH::on) r3dh_chain_wait();
    constexpr int kSub   = GROUP >= (int)kWaveCols ? GROUP / (int)kWaveCols : 1;
    constexpr int kPer   = GROUP < (int)kWaveCols ? (int)kWaveCols / GROUP : 1;
    constexpr int kLanes = GROUP < (int)kWaveCols ? (int)(GROUP / kColsPerLane) : (int)kWave;
    static_assert(kLanes >= 1 && kLanes <= (int)kWave, "a group spans at most one wave");

    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ ar = attn + (size_t)row * attn_ld;
    const uint16_t* __restrict__ gr = gate + (size_t)row * gate_ld;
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
                const uint2 av = ld_bf4(ar, c0);
                const uint2 gv = ld_bf4(gr, c0);
                const uint16_t abits[kColsPerLane] = {
                    (uint16_t)(av.x & 0xffffu), (uint16_t)(av.x >> 16),
                    (uint16_t)(av.y & 0xffffu), (uint16_t)(av.y >> 16) };
                const uint16_t gbits[kColsPerLane] = {
                    (uint16_t)(gv.x & 0xffffu), (uint16_t)(gv.x >> 16),
                    (uint16_t)(gv.y & 0xffffu), (uint16_t)(gv.y >> 16) };
#pragma unroll
                for (uint32_t j = 0; j < kColsPerLane; ++j) {
                    /* sigmoid_kernel: f32, then one bf16 narrowing. */
                    const uint16_t sig =
                        f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(gbits[j]))));
                    /* binary_kernel mul: bf16 inputs widened to f32, one f32 product,
                     * one bf16 narrowing. */
                    const uint16_t prod =
                        f32_to_bf16(bf16_to_f32(abits[j]) * bf16_to_f32(sig));
                    v[sb][j] = bf16_to_f32(prod);
                }
            } else {
#pragma unroll
                for (uint32_t j = 0; j < kColsPerLane; ++j) v[sb][j] = 0.0f;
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

static int sigmoid_mul_quant_i8g_impl(const void* attn, const void* gate, void* q, void* s,
                                      const void* asum, int M, int n, int group,
                                      long long attn_ld, long long gate_ld, long long s_ld,
                                      int mpad, long stream, bool chain) {
    if (!attn || !gate || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % (int)kColsPerLane) return -3;          /* a lane owns four columns; see the kernel */
    if (group < 4 || group > 512 || (group & (group - 1))) return -2;
    const int ngrp = (n + group - 1) / group;
    if (!attn_ld) attn_ld = n;
    if (!gate_ld) gate_ld = n;
    if (!s_ld) s_ld = ngrp;
    if (attn_ld < n || gate_ld < n || s_ld < ngrp) return -3;
    if ((attn_ld & 1) || (gate_ld & 1)) return -3;  /* a uint2 load needs an even pitch */
    if (asum && mpad <= 0) return -3;

    const hipStream_t st = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kThreads);
#define R3D_SMQ(G)                                                                                 \
    do {                                                                                           \
        if (chain && (G) == 256)                                                                   \
            R3D_KLAUNCH((sigmoid_mul_quant_i8g_kernel<G, r4dchain>), grid, block, st,              \
                        (const uint16_t*)attn, (const uint16_t*)gate, (uint8_t*)q, (float*)s,     \
                        (float*)asum, (uint32_t)n, (uint32_t)ngrp, (uint32_t)attn_ld,             \
                        (uint32_t)gate_ld, (uint32_t)s_ld, (uint32_t)mpad);                       \
        else                                                                                       \
            R3D_KLAUNCH((sigmoid_mul_quant_i8g_kernel<G, HaloUnchained>), grid, block, st,         \
                        (const uint16_t*)attn, (const uint16_t*)gate, (uint8_t*)q, (float*)s,     \
                        (float*)asum, (uint32_t)n, (uint32_t)ngrp, (uint32_t)attn_ld,             \
                        (uint32_t)gate_ld, (uint32_t)s_ld, (uint32_t)mpad);                       \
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

/* ------------------------------------------------------------------ sigmoid_mul_quant_i8g */
/*   attn [M][n]                bf16, `attn_ld` elements a row
 *   gate [M][n]                bf16, `gate_ld` elements a row
 *   codes [M][n]               i8, dense and row-major
 *   scale [M][ceil(n/group)]   f32, `s_ld` elements a row
 *   asum [G][mpad] (optional)  f32, the per-(group, row) code sum, group-major
 *
 * Operands: 0 attn, 1 gate, 2 codes, 3 scale, 4 asum. Params: M, n, group (default 256),
 * dtype. The product is sigmoid(gate) * attn with a bf16 rounding after the sigmoid and
 * after the product, then quant_act_i8g's quantiser over the bf16-rounded product. */
enum { SMQ_ATTn = 0, SMQ_GATE, SMQ_Q, SMQ_SCALE, SMQ_ASUM };

static inline int dt_bf16(const RadTensor* t) { return r3d_is_bf16(t) ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_i8(const RadTensor* t)   { return r3d_is_i8(t)   ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_f32(const RadTensor* t)  { return r3d_is_f32(t)  ? RAD_OK : RAD_E_DTYPE; }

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

static inline int r3d_group_of(long long g, long long n) {
    if (g <= 0 || g > n) g = n;
    return (g >= 4 && g <= 512 && (g & (g - 1)) == 0) ? (int)g : 0;
}

extern "C" int r3d_rad_sigmoid_mul_quant_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* attn = r3d_opt(a, SMQ_ATTn);
    const RadTensor* gate = r3d_opt(a, SMQ_GATE);
    const RadTensor* q    = r3d_opt(a, SMQ_Q);
    const RadTensor* sc   = r3d_opt(a, SMQ_SCALE);
    const RadTensor* asum = r3d_opt(a, SMQ_ASUM);   /* optional: the group code sums */
    if (!attn || !gate || !q || !sc) return R3D_NO(RAD_E_INVAL);
    R3D_NEED(dt_bf16(attn));
    R3D_NEED(dt_bf16(gate));
    R3D_NEED(dt_i8(q));
    R3D_NEED(dt_f32(sc));

    const long long n = r3d_geti_or(a, "n", r3d_dim(attn, (int)attn->rank - 1));
    if (n <= 0 || n % kColsPerLane) return R3D_NO(RAD_E_SHAPE);
    const int group = r3d_group_of(r3d_geti_or(a, "group", 256), n);
    if (!group) return R3D_NO(RAD_E_SHAPE);
    const long long ngrp = (n + group - 1) / group;

    long long rows = 0, grows = 0, qrows = 0, srows = 0;
    const long long attn_ld = r3d_rows_pitch(attn, n, &rows);
    const long long gate_ld = r3d_rows_pitch(gate, n, &grows);
    const long long q_ld    = r3d_rows_pitch(q, n, &qrows);
    const long long s_ld    = r3d_rows_pitch(sc, ngrp, &srows);
    if (attn_ld < 0 || gate_ld < 0 || s_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || rows > 0x7fffffffLL || n > 0x7fffffffLL) return R3D_NO(RAD_E_SHAPE);
    if ((attn_ld & 1) || (gate_ld & 1)) return R3D_NO(RAD_E_STRIDE);  /* uint2 loads */
    if (gate_ld < n || grows < rows || r3d_numel(gate) < rows * n) return R3D_NO(RAD_E_SHAPE);
    if (q_ld != n || qrows < rows || r3d_numel(q) < rows * n) return R3D_NO(RAD_E_SHAPE);
    if (srows < rows || r3d_numel(sc) < rows * ngrp) return R3D_NO(RAD_E_SHAPE);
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
    if (!r3d_aligned(r3d_p(attn), 8) || !r3d_aligned(r3d_p(gate), 8) ||
        !r3d_aligned(r3d_p(q), 4) || !r3d_aligned(r3d_p(sc), 4))
        return R3D_NO(RAD_E_ALIGN);

    const bool chain = group == 256 && r3dh_chain_small(a, 64);
    return r3d_launch_status(sigmoid_mul_quant_i8g_impl(
        attn->data, gate->data, q->data, sc->data, asum ? asum->data : nullptr,
        (int)rows, (int)n, group, attn_ld, gate_ld, s_ld, (int)mpad,
        (long)(uintptr_t)stream, chain));
}
