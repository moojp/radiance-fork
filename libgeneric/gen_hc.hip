/* gen_hc.hip -- Qwen4-Exp's gated residual on any AMD GPU: hc_enter, hc_write, hc_read and
 * hc_write_read, for a card with no library of its own that serves them (Vega 20, RDNA2).
 *
 *   hc_enter       h[s]   = x                                  hc copies of the embedding
 *   hc_write       h[s]  += inj[s] * y
 *   hc_read        N      = grouped_rmsnorm(h)                 bf16(h * rsqrt(ss/n + eps) * (w + wadd))
 *                  d      = bf16(silu(W_down @ N / hc))        [lowrank]
 *                  x      = mean_s( bf16(sigmoid(W_up @ d))[s] * N[s] )
 *                  inj[s] = 2 * sigmoid(W_inj[s] . N / hc)
 *                  plus, optionally, x's block-scaled 8-bit codes (int8 or E4M3, one scale a
 *                  128-group) and the same codes of x's 128-wide unnormalised Hadamard rotation.
 *   hc_write_read  hc_write with the previous block's gains, then hc_read of the updated stream.
 *
 * The oracle is libref/ref_hc.cpp. None of the launches needs a wave width. Past kSmallM rows
 * (prefill), three a read:
 *
 *   norm  one workgroup a row. The previous write (hc_write_read) is applied in place, then each
 *         stream's sum of squares is accumulated in double (as the reference does), N goes to
 *         scratch rounded to bf16, and the inject gates are reduced from N in the same block.
 *   down  d = N . W_down^T: a 32-lane group two lowrank outputs, lanes along K four values at a
 *         time (one E4M3 scale group a 128-wide step), sixteen rows a workgroup sharing each
 *         weight load and each load of N serving both outputs (each sum in the same order as
 *         with one output and four rows).
 *   mix   one thread a channel, a workgroup a 128-channel group of up to sixteen rows: the up
 *         product, the gated mean, and both twins, which close inside the block because a group
 *         is the block's own 128 channels. Each W_up value a thread decodes serves sixteen rows;
 *         d sits in LDS as the bf16 it already is (8 KiB at lowrank <= 256).
 *
 * Those shapes are a decode step's worst case: at M = 1 the norm is one workgroup, the down
 * product lowrank / 8 and the mix n / 128 (1, 32 and 16 at Qwen4-Exp's n = 2048, lowrank 256),
 * and the mix's threads each walk their own mixing-matrix row four bytes at a time, 272 bytes
 * apart from their neighbours'. On a 60-CU Vega 20 that read was half of a decode step's device
 * time. Up to kSmallM rows a read is four launches shaped for the matrices instead of the rows:
 *
 *   norm   one workgroup a (stream, row): the same loops and reduction tree, so h and N are the
 *          bytes the one-a-row kernel writes.
 *   down   the lowrank outputs and the hc inject gates as one product over N: four 32-lane
 *          groups an output, each a quarter of K sixteen values a lane (one 16-byte load of
 *          E4M3 codes, two of bf16), the quarters summed in a fixed order in LDS.
 *   gate   sigmoid(W_up @ d) for every (stream, channel), a 32-lane group a mixing-matrix row
 *          read along the row, stored as the bf16 the mean rounds it to.
 *   mix    the large-M mix with the gates read instead of computed: the mean and both twins.
 *
 * The mixing matrices are bf16 [rows, K] or, at `mix` e4m3, the stored rows libr4d and libhalo
 * read (kernelcommon/rad_gpu_hc_fp8.h: K E4M3 codes, K/G f32 scales, padded to 16 bytes), laid
 * out by gen_hc_layout.cpp from the container's codes and scale planes.
 *
 * Every product is an f32 accumulation in a different order from the reference's, so results
 * agree to rounding, not bit for bit; the norm, rounding points and twin quantisers are the
 * reference's own. Compiled with fp contraction off.
 *
 * RADIANCE_HC_FP16_TILED=1 (off by default) gives a prefill read at E4M3 mixing a different down
 * and mix: 32-row tiled products over fp16 pairs (v_dot2_f32_f16 on gfx906), one f32 scale
 * multiply per scale group, N and d flushed below 2^-14 and saturated above 65504. A numeric
 * change; see hc_down_h16_kernel.
 */
#include "gen_plugin.h"
#include "gen_common.h"
#include "rad_gpu_hc_fp8.h"
#include "rad_host_common.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

namespace {

constexpr int kNormThr = 256;
constexpr int kDownThr = 256;     /* eight 32-lane groups: eight lowrank outputs a block */
constexpr int kDownRows = 4;      /* rows a block shares each weight load across */
constexpr int kMixThr = 128;      /* one channel a thread: one 128-group a block */
constexpr int kMixRows = 4;
/* Past kSmallM: rows down and mix share each weight load across, and lowrank outputs a down group
 * shares each load of N across. */
constexpr int kPrefillRows = 16;
constexpr int kDownOuts = 2;
constexpr int kMaxLowrank = 512;
constexpr long kSmallM = 32;      /* rows up to which a read takes the decode-shaped launches */
constexpr int kSplitThr = 256;    /* down and gate: eight 32-lane groups */
constexpr int kSplitK = 4;        /* down: groups an output, each a quarter of K */
constexpr int kGateRows = 4;      /* gate: mixing-matrix rows a group */

__device__ __forceinline__ float hc_sigmoid(float v) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
}
__device__ __forceinline__ float hc_bfr(float v) { return gen_bf2f(gen_f2bf(v)); }

/* ------------------------------------------------------------------ hc_enter / hc_write */
__global__ void hc_enter_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                long n, int hc, long total) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long r = t / n, i = t - r * n;
    const uint16_t v = x[t];
    for (int c = 0; c < hc; ++c) h[(r * hc + c) * n + i] = v;
}

__global__ void hc_write_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
                                uint16_t* __restrict__ h, long n, int hc, long total) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long r = t / n, i = t - r * n;
    const float yv = gen_bf2f(y[t]);
    for (int c = 0; c < hc; ++c) {
        const long j = (r * hc + c) * n + i;
        const float g = gen_bf2f(inj[r * hc + c]);
        h[j] = gen_f2bf(__fadd_rn(gen_bf2f(h[j]), __fmul_rn(g, yv)));
    }
}

/* ------------------------------------------------------------------ hc_read */
struct ReadP {
    uint16_t* h;                 /* [M, hc*n], written only by the fused write */
    const float* w;              /* [hc*n] gain */
    const void* down;            /* [lr, hc*n] bf16, or stored E4M3 rows */
    const void* up;              /* [hc*n, lr] */
    const uint16_t* injw;        /* [hc, hc*n] or null */
    uint16_t* x;                 /* [M, n]: the previous block's output on entry to a fused read */
    uint16_t* inj;               /* [M, hc] or null */
    const uint16_t* inj_prev;    /* [M, hc] or null: hc_write_read's previous gains */
    void* q;  float* s;          /* plain twin, or null */
    void* rq; float* rs;         /* rotated twin, or null */
    uint16_t* N;                 /* scratch [M, hc*n] */
    float* d;                    /* scratch [M, lr] */
    uint16_t* G;                 /* scratch [M, hc*n]: the gates, up to kSmallM rows */
    long M, n, hn;
    int hc, lr;
    float eps, wadd;
    long down_rb, up_rb;         /* stored E4M3 row bytes */
    int up_g;                    /* mix_up's scale group (lr / 4) */
    int q_i8, rq_i8;
};

__global__ __launch_bounds__(kNormThr) void hc_norm_kernel(ReadP P) {
    __shared__ double red_d[kNormThr];
    __shared__ float red_f[kNormThr];
    __shared__ float scl;
    const long m = blockIdx.x;
    const int tid = threadIdx.x;
    uint16_t* hr = P.h + m * P.hn;
    uint16_t* Nr = P.N + m * P.hn;

    if (P.inj_prev) {
        const uint16_t* yr = P.x + m * P.n;
        for (long j = tid; j < P.hn; j += kNormThr) {
            const long c = j / P.n, i = j - c * P.n;
            const float g = gen_bf2f(P.inj_prev[m * P.hc + c]);
            hr[j] = gen_f2bf(__fadd_rn(gen_bf2f(hr[j]), __fmul_rn(g, gen_bf2f(yr[i]))));
        }
        __syncthreads();
    }

    for (int c = 0; c < P.hc; ++c) {
        const uint16_t* hs = hr + (long)c * P.n;
        double ss = 0.0;
        for (long i = tid; i < P.n; i += kNormThr) {
            const double v = (double)gen_bf2f(hs[i]);
            ss += v * v;
        }
        red_d[tid] = ss;
        __syncthreads();
        for (int o = kNormThr / 2; o > 0; o >>= 1) {
            if (tid < o) red_d[tid] += red_d[tid + o];
            __syncthreads();
        }
        if (tid == 0) {
            const float ms = (float)(red_d[0] / (double)P.n);
            scl = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ms, P.eps)));
        }
        __syncthreads();
        const float sc = scl;
        for (long i = tid; i < P.n; i += kNormThr) {
            const long j = (long)c * P.n + i;
            const float v = __fmul_rn(__fmul_rn(gen_bf2f(hs[i]), sc), __fadd_rn(P.w[j], P.wadd));
            Nr[j] = gen_f2bf(v);
        }
        __syncthreads();
    }

    if (!P.injw) return;
    for (int c = 0; c < P.hc; ++c) {
        const uint16_t* wr = P.injw + (long)c * P.hn;
        float acc = 0.0f;
        for (long i = tid; i < P.hn; i += kNormThr)
            acc = __fadd_rn(acc, __fmul_rn(gen_bf2f(Nr[i]), gen_bf2f(wr[i])));
        red_f[tid] = acc;
        __syncthreads();
        for (int o = kNormThr / 2; o > 0; o >>= 1) {
            if (tid < o) red_f[tid] = __fadd_rn(red_f[tid], red_f[tid + o]);
            __syncthreads();
        }
        if (tid == 0)
            P.inj[m * P.hc + c] =
                gen_f2bf(__fmul_rn(2.0f, hc_sigmoid(__fdiv_rn(red_f[0], (float)P.hc))));
        __syncthreads();
    }
}

/* Four consecutive mixing-matrix values of row `r` from column `k` (k a multiple of 4). */
template <bool E4M3>
__device__ __forceinline__ void mix4(const void* base, long rb, long r, long K, long k, int G,
                                     float o[4]) {
    if constexpr (E4M3) {
        const uint8_t* row = (const uint8_t*)base + r * rb;
        const uint32_t c = *(const uint32_t*)(row + k);
        const float sc = ((const float*)(row + K))[k / G];
#pragma unroll
        for (int t = 0; t < 4; ++t) o[t] = __fmul_rn(gen_e4m3_to_f32((c >> (8 * t)) & 0xffu), sc);
    } else {
        const uint16_t* row = (const uint16_t*)base + r * K;
        const uint2 c = *(const uint2*)(row + k);
        o[0] = bf16w_lo(c.x); o[1] = bf16w_hi(c.x); o[2] = bf16w_lo(c.y); o[3] = bf16w_hi(c.y);
    }
}

/* J lowrank outputs a 32-lane group, R rows a workgroup: each step loads the rows' N values once
 * for J outputs. With one output a group that was R 8-byte loads of N for every four weights
 * a lane, which at R = 16 is more vector-memory traffic than arithmetic. Each (output, row) sum
 * is the same sequence of operations for any J. */
template <bool E4M3, int R, int J>
__global__ __launch_bounds__(kDownThr) void hc_down_kernel(ReadP P) {
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long j0 = ((long)blockIdx.x * (kDownThr / 32) + grp) * J;
    const long m0 = (long)blockIdx.y * R;
    float acc[J][R];
#pragma unroll
    for (int o = 0; o < J; ++o)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[o][r] = 0.0f;
    if (j0 < P.lr) {
        for (long k = lane * 4; k < P.hn; k += 128) {
            float w[J][4];
#pragma unroll
            for (int o = 0; o < J; ++o) {
                if (j0 + o < P.lr)
                    mix4<E4M3>(P.down, P.down_rb, j0 + o, P.hn, k, (int)rad_gpu_hc8::kDownGroup,
                               w[o]);
                else
                    w[o][0] = w[o][1] = w[o][2] = w[o][3] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (m0 + r < P.M) {
                    const uint2 nv = *(const uint2*)(P.N + (m0 + r) * P.hn + k);
                    const float nn[4] = { bf16w_lo(nv.x), bf16w_hi(nv.x), bf16w_lo(nv.y),
                                          bf16w_hi(nv.y) };
#pragma unroll
                    for (int o = 0; o < J; ++o)
#pragma unroll
                        for (int t = 0; t < 4; ++t)
                            acc[o][r] = __fadd_rn(acc[o][r], __fmul_rn(nn[t], w[o][t]));
                }
            }
        }
    }
    /* Every group reaches the shuffles (none returns early), so a wave never diverges round one. */
#pragma unroll
    for (int o = 0; o < J; ++o)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = gen_wave_sum32(acc[o][r]);
            if (lane == 0 && m0 + r < P.M && j0 + o < P.lr) {
                const float a = __fdiv_rn(v, (float)P.hc);
                P.d[(m0 + r) * P.lr + j0 + o] = hc_bfr(__fmul_rn(a, hc_sigmoid(a)));
            }
        }
}

/* One 128-group's 8-bit codes from the block's LDS values: scale amax/top, codes v/scale
 * clamped, int8 rounded to nearest even, E4M3 by RTNE. */
__device__ __forceinline__ void hc_q8_group(const float* v, int t, float* red, void* q, float* s,
                                            long qoff, long soff, bool i8) {
    red[t] = fabsf(v[t]);
    __syncthreads();
    for (int o = kMixThr / 2; o > 0; o >>= 1) {
        if (t < o) red[t] = fmaxf(red[t], red[t + o]);
        __syncthreads();
    }
    const float amax = red[0];
    __syncthreads();
    const float top = i8 ? 127.0f : 448.0f;
    const float sc = amax > 0.0f ? __fmul_rn(amax, __fdiv_rn(1.0f, top)) : 1.0f;
    const float inv = __fdiv_rn(1.0f, sc);
    float c = __fmul_rn(v[t], inv);
    c = fminf(fmaxf(c, -top), top);
    if (i8) ((int8_t*)q)[qoff + t] = (int8_t)rintf(c);
    else ((uint8_t*)q)[qoff + t] = (uint8_t)gen_f32_to_e4m3(c);
    if (t == 0) s[soff] = sc;
}

/* PRE: the gates were computed by hc_gate_kernel (up to kSmallM rows); the mean reads them. */
/* R rows a workgroup, lowrank up to LRM. d is held in LDS as bf16: down stores it already
 * rounded to bf16 (hc_bfr), so the halfword is exact, and R = 16 rows at LRM = 256 take 8 KiB. */
template <bool E4M3, bool PRE, int R, int LRM>
__global__ __launch_bounds__(kMixThr) void hc_mix_kernel(ReadP P) {
    __shared__ uint16_t dl[PRE ? 1 : R][PRE ? 1 : LRM];
    __shared__ float xv[kMixThr];
    __shared__ float red[kMixThr];
    const int t = threadIdx.x;
    const long g = blockIdx.x, i = g * kMixThr + t;
    const long m0 = (long)blockIdx.y * R;
    const int rows = (int)((P.M - m0) < R ? (P.M - m0) : R);
    if constexpr (!PRE) {
        for (int r = 0; r < rows; ++r)
            for (int j = t; j < P.lr; j += kMixThr) dl[r][j] = gen_f2bf(P.d[(m0 + r) * P.lr + j]);
        __syncthreads();
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = 0; c < P.hc; ++c) {
        const long row = (long)c * P.n + i;
        if constexpr (PRE) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= rows) break;
                const float nv = gen_bf2f(P.N[(m0 + r) * P.hn + row]);
                acc[r] = __fadd_rn(acc[r], __fmul_rn(gen_bf2f(P.G[(m0 + r) * P.hn + row]), nv));
            }
            continue;
        }
        float gv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) gv[r] = 0.0f;
        for (int j = 0; j < P.lr; j += 4) {
            float w[4];
            mix4<E4M3>(P.up, P.up_rb, row, P.lr, j, P.up_g, w);
            /* A guard, not a break: an early exit stops the sixteen-row loop unrolling. */
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const uint2 dv = *(const uint2*)&dl[r][j];
                    const float dd[4] = { bf16w_lo(dv.x), bf16w_hi(dv.x), bf16w_lo(dv.y),
                                          bf16w_hi(dv.y) };
#pragma unroll
                    for (int u = 0; u < 4; ++u) gv[r] = __fadd_rn(gv[r], __fmul_rn(dd[u], w[u]));
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float nv = gen_bf2f(P.N[(m0 + r) * P.hn + row]);
                acc[r] = __fadd_rn(acc[r], __fmul_rn(hc_bfr(hc_sigmoid(gv[r])), nv));
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        const long m = m0 + r;
        const uint16_t xb = gen_f2bf(__fdiv_rn(acc[r], (float)P.hc));
        P.x[m * P.n + i] = xb;
        if (!P.q && !P.rq) continue;
        xv[t] = gen_bf2f(xb);
        __syncthreads();
        const long ngrp = P.n / kMixThr;
        if (P.q) hc_q8_group(xv, t, red, P.q, P.s, m * P.n + g * kMixThr, m * ngrp + g, P.q_i8);
        if (P.rq) {
            /* The reference's in-place butterfly, stage by stage, so each output is the same
             * sequence of f32 adds. */
            for (int hh = 1; hh < kMixThr; hh <<= 1) {
                const bool lo = (t & hh) == 0;
                const float a = xv[lo ? t : t - hh], b = xv[lo ? t + hh : t];
                __syncthreads();
                xv[t] = lo ? __fadd_rn(a, b) : __fsub_rn(a, b);
                __syncthreads();
            }
            hc_q8_group(xv, t, red, P.rq, P.rs, m * P.n + g * kMixThr, m * ngrp + g, P.rq_i8);
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ hc_read past kSmallM, fp16 */

/* RADIANCE_HC_FP16_TILED=1 (off by default; see hc_h16_on): down and mix at E4M3 as tiled
 * products in fp16 pairs. Both operands are exact in fp16 over the range that matters: an E4M3
 * code's value (|w| <= 448, at least 2^-9 when not zero, four significant bits), and N and d,
 * which are bf16 values (eight significant bits) wherever 2^-14 <= |x| <= 65504. Below 2^-14 the
 * conversion flushes to a signed zero, so the dot never sees an fp16 subnormal whatever a card's
 * denormal mode; above 65504 it saturates to +-65504, so no finite value becomes inf. Inf and NaN
 * stay what they are. So the only new rounding is in the sums: a pair's two products are exact
 * in f32 (at most 15 significant bits each, and never below 2^-33, so never an f32 subnormal),
 * the pair's sum is rounded once, added to the scale group's partial sum, and the partial
 * multiplied by the group's f32 scale and added to the output's sum once per group. */
constexpr int kHtThr = 256;
constexpr int kHtRows = 32;       /* rows a tile: thread rows tr and tr + 16 */
constexpr int kHtDownCols = 64;   /* lowrank outputs a down tile: thread columns tc + 16 j */
constexpr int kHtMixCols = 128;   /* channels a mix tile: one twin group */
constexpr int kHtDownK = 64;      /* K values a down step, two steps a 128-value scale group */
constexpr int kHtMixK = 32;       /* K values a mix step; mix_up's group is a whole number of them */

/* f32 holding a bf16 value -> fp16 bits: exact for 2^-14 <= |x| <= 65504 (the low 13 mantissa
 * bits are zero), a signed zero below, +-65504 above, inf and NaN kept. */
__device__ __forceinline__ uint32_t hc_h16(float x) {
    const uint32_t u = __float_as_uint(x), s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7e00u;
    if (a == 0x7f800000u) return s | 0x7c00u;
    if (a > 0x477fe000u) return s | 0x7bffu;
    if (a < 0x38800000u) return s;
    return s | (((a >> 23) - 112u) << 10) | ((a >> 13) & 0x3ffu);
}
__device__ __forceinline__ uint32_t hc_h16x2(float lo, float hi) {
    return hc_h16(lo) | (hc_h16(hi) << 16);
}
/* Four E4M3 codes -> two fp16 pairs, exactly (through the exact f32 decode). */
__device__ __forceinline__ void hc_e4m3_h16x4(uint32_t c, uint32_t& w0, uint32_t& w1) {
    w0 = hc_h16x2(gen_e4m3_to_f32(c & 0xffu), gen_e4m3_to_f32((c >> 8) & 0xffu));
    w1 = hc_h16x2(gen_e4m3_to_f32((c >> 16) & 0xffu), gen_e4m3_to_f32(c >> 24));
}
#if !defined(__gfx906__)
/* fp16 bits -> f32, exact (normal, zero, inf, NaN; hc_h16 forms no subnormal). */
__device__ __forceinline__ float hc_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) return __uint_as_float(s | __float_as_uint((float)m * 0x1p-24f));
    if (e == 31) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
#endif
/* a.lo * b.lo + a.hi * b.hi, rounded once: on gfx906 v_dot2_f32_f16 with a zero addend, so the
 * result does not depend on how the instruction rounds a three-term sum; elsewhere the same value
 * from two exact f32 products and one rounded add. */
__device__ __forceinline__ float hc_dot2h(uint32_t a, uint32_t b) {
#if defined(__gfx906__)
    typedef __fp16 h2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), 0.0f,
                                  false);
#else
    return __fadd_rn(__fmul_rn(hc_h2f(a & 0xffffu), hc_h2f(b & 0xffffu)),
                     __fmul_rn(hc_h2f(a >> 16), hc_h2f(b >> 16)));
#endif
}

/* d = bf16(silu(N . W_down^T / hc)) for a 32-row x 64-output tile. Each step stages 64 K values
 * of the tile's rows (fp16 pairs from N) and of its outputs' W_down rows (from the E4M3 codes) in
 * LDS; thread (tr, tc) sums rows tr, tr + 16 against outputs tc + 16 j in K order, one pair at a
 * time, and folds each 128-value scale group's partial into the output sum. */
__global__ __launch_bounds__(kHtThr) void hc_down_h16_kernel(ReadP P) {
    __shared__ uint32_t sA[kHtRows][kHtDownK / 2 + 1];
    __shared__ uint32_t sB[kHtDownCols][kHtDownK / 2 + 1];
    const int t = threadIdx.x, tr = t >> 4, tc = t & 15;
    const long m0 = (long)blockIdx.y * kHtRows, j0 = (long)blockIdx.x * kHtDownCols;
    const long G = rad_gpu_hc8::kDownGroup;
    const uint8_t* down = (const uint8_t*)P.down;
    float acc[2][4], part[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = part[r][j] = 0.0f;
    for (long k0 = 0; k0 < P.hn; k0 += kHtDownK) {
        {   /* N: a row's 64 values are eight threads' eight. */
            const int r = t >> 3, c8 = (t & 7) * 8;
            const long m = m0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m < P.M) v = *(const uint4*)(P.N + m * P.hn + k0 + c8);
            sA[r][c8 / 2 + 0] = hc_h16x2(bf16w_lo(v.x), bf16w_hi(v.x));
            sA[r][c8 / 2 + 1] = hc_h16x2(bf16w_lo(v.y), bf16w_hi(v.y));
            sA[r][c8 / 2 + 2] = hc_h16x2(bf16w_lo(v.z), bf16w_hi(v.z));
            sA[r][c8 / 2 + 3] = hc_h16x2(bf16w_lo(v.w), bf16w_hi(v.w));
        }
        {   /* W_down: an output's 64 codes are four threads' sixteen. */
            const int r = t >> 2, c16 = (t & 3) * 16;
            const long j = j0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j < P.lr) v = *(const uint4*)(down + j * P.down_rb + k0 + c16);
            const uint32_t c[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int q = 0; q < 4; ++q)
                hc_e4m3_h16x4(c[q], sB[r][c16 / 2 + 2 * q], sB[r][c16 / 2 + 2 * q + 1]);
        }
        __syncthreads();
#pragma unroll 4
        for (int kp = 0; kp < kHtDownK / 2; ++kp) {
            const uint32_t a0 = sA[tr][kp], a1 = sA[tr + 16][kp];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b = sB[tc + 16 * j][kp];
                part[0][j] = __fadd_rn(part[0][j], hc_dot2h(a0, b));
                part[1][j] = __fadd_rn(part[1][j], hc_dot2h(a1, b));
            }
        }
        __syncthreads();
        if ((k0 + kHtDownK) % G == 0) {
            const long q = k0 / G;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long jj = j0 + tc + 16 * j;
                const float sc =
                    jj < P.lr ? ((const float*)(down + jj * P.down_rb + P.hn))[q] : 0.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    acc[r][j] = __fadd_rn(acc[r][j], __fmul_rn(part[r][j], sc));
                    part[r][j] = 0.0f;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long m = m0 + tr + 16 * r, jj = j0 + tc + 16 * j;
            if (m < P.M && jj < P.lr) {
                const float a = __fdiv_rn(acc[r][j], (float)P.hc);
                P.d[m * P.lr + jj] = hc_bfr(__fmul_rn(a, hc_sigmoid(a)));
            }
        }
}

/* hc_q8_group for half a 256-thread block: t is the thread's index in its half, red its half's
 * 128 floats. Both halves run it together (the barriers are the block's); a half with no row
 * computes on a spare LDS row and writes nothing. The same tree and roundings, so the same codes
 * as hc_q8_group for the same x. */
__device__ __forceinline__ void hc_q8_half(const float* v, int t, float* red, void* q, float* s,
                                           long qoff, long soff, bool i8, bool live) {
    red[t] = fabsf(v[t]);
    __syncthreads();
    for (int o = kHtMixCols / 2; o > 0; o >>= 1) {
        if (t < o) red[t] = fmaxf(red[t], red[t + o]);
        __syncthreads();
    }
    const float amax = red[0];
    __syncthreads();
    if (!live) return;
    const float top = i8 ? 127.0f : 448.0f;
    const float sc = amax > 0.0f ? __fmul_rn(amax, __fdiv_rn(1.0f, top)) : 1.0f;
    const float inv = __fdiv_rn(1.0f, sc);
    float c = __fmul_rn(v[t], inv);
    c = fminf(fmaxf(c, -top), top);
    if (i8) ((int8_t*)q)[qoff + t] = (int8_t)rintf(c);
    else ((uint8_t*)q)[qoff + t] = (uint8_t)gen_f32_to_e4m3(c);
    if (t == 0) s[soff] = sc;
}

/* The mix for a 32-row x 128-channel tile (one twin group). For each stream c the gate
 * pre-activations W_up[c n + i] . d are a tiled product like down's: 32 K values a step, each
 * mix_up scale group's partial folded once. Then the gated mean and both twins exactly as
 * hc_mix_kernel forms them (same order over streams, same roundings), the twins two rows at a
 * time, a 128-thread half a row. LDS: the product's tiles, then x's tile, in one buffer. */
constexpr int kHtMixLds = kHtRows * kHtMixCols + 2 * kHtMixCols;
static_assert((kHtRows + kHtMixCols) * (kHtMixK / 2 + 1) <= kHtMixLds, "mix tiles fit");
__global__ __launch_bounds__(kHtThr) void hc_mix_h16_kernel(ReadP P) {
    __shared__ float smem[kHtMixLds];
    uint32_t (*sA)[kHtMixK / 2 + 1] = reinterpret_cast<uint32_t (*)[kHtMixK / 2 + 1]>(smem);
    uint32_t (*sB)[kHtMixK / 2 + 1] = sA + kHtRows;
    const int t = threadIdx.x, tr = t >> 4, tc = t & 15;
    const long g = blockIdx.x, i0 = g * kHtMixCols;
    const long m0 = (long)blockIdx.y * kHtRows;
    const int rows = (int)((P.M - m0) < kHtRows ? (P.M - m0) : kHtRows);
    const uint8_t* up = (const uint8_t*)P.up;
    float acc[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][j] = 0.0f;
    for (int c = 0; c < P.hc; ++c) {
        const long rb = (long)c * P.n + i0;   /* the tile's first W_up row and N column */
        float gv[2][8], part[2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) gv[r][j] = part[r][j] = 0.0f;
        for (int k0 = 0; k0 < P.lr; k0 += kHtMixK) {
            {   /* d: a row's 32 values are eight threads' four (f32 holding bf16). */
                const int r = t >> 3, c4 = (t & 7) * 4;
                const long m = m0 + r;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (m < P.M) v = *(const float4*)(P.d + m * P.lr + k0 + c4);
                sA[r][c4 / 2] = hc_h16x2(v.x, v.y);
                sA[r][c4 / 2 + 1] = hc_h16x2(v.z, v.w);
            }
            {   /* W_up: a row's 32 codes are two threads' sixteen. */
                const int r = t >> 1, c16 = (t & 1) * 16;
                const uint4 v = *(const uint4*)(up + (rb + r) * P.up_rb + k0 + c16);
                const uint32_t cc[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    hc_e4m3_h16x4(cc[q], sB[r][c16 / 2 + 2 * q], sB[r][c16 / 2 + 2 * q + 1]);
            }
            __syncthreads();
#pragma unroll 4
            for (int kp = 0; kp < kHtMixK / 2; ++kp) {
                const uint32_t a0 = sA[tr][kp], a1 = sA[tr + 16][kp];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t b = sB[tc + 16 * j][kp];
                    part[0][j] = __fadd_rn(part[0][j], hc_dot2h(a0, b));
                    part[1][j] = __fadd_rn(part[1][j], hc_dot2h(a1, b));
                }
            }
            __syncthreads();
            if ((k0 + kHtMixK) % P.up_g == 0) {
                const int q = k0 / P.up_g;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float sc =
                        ((const float*)(up + (rb + tc + 16 * j) * P.up_rb + P.lr))[q];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        gv[r][j] = __fadd_rn(gv[r][j], __fmul_rn(part[r][j], sc));
                        part[r][j] = 0.0f;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const long m = m0 + tr + 16 * r;
            if (m >= P.M) continue;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float nv = gen_bf2f(P.N[m * P.hn + rb + tc + 16 * j]);
                acc[r][j] = __fadd_rn(acc[r][j], __fmul_rn(hc_bfr(hc_sigmoid(gv[r][j])), nv));
            }
        }
    }

    float* xs = smem;                       /* [kHtRows][kHtMixCols], after the product */
    float* red = smem + kHtRows * kHtMixCols;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const long m = m0 + tr + 16 * r;
        if (m >= P.M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t xb = gen_f2bf(__fdiv_rn(acc[r][j], (float)P.hc));
            P.x[m * P.n + i0 + tc + 16 * j] = xb;
            xs[(tr + 16 * r) * kHtMixCols + tc + 16 * j] = gen_bf2f(xb);
        }
    }
    if (!P.q && !P.rq) return;
    __syncthreads();
    const int h = t >> 7, ht = t & (kHtMixCols - 1);
    const long ngrp = P.n / kHtMixCols;
    for (int p = 0; p < rows; p += 2) {
        const int rr = p + h;               /* < kHtRows: rows is even when it is kHtRows */
        const bool live = rr < rows;
        const long m = m0 + rr;
        float* xv = xs + rr * kHtMixCols;
        float* rh = red + h * kHtMixCols;
        if (P.q) hc_q8_half(xv, ht, rh, P.q, P.s, m * P.n + i0, m * ngrp + g, P.q_i8, live);
        if (P.rq) {
            for (int hh = 1; hh < kHtMixCols; hh <<= 1) {
                const bool lo = (ht & hh) == 0;
                const float a = xv[lo ? ht : ht - hh], b = xv[lo ? ht + hh : ht];
                __syncthreads();
                xv[ht] = lo ? __fadd_rn(a, b) : __fsub_rn(a, b);
                __syncthreads();
            }
            hc_q8_half(xv, ht, rh, P.rq, P.rs, m * P.n + i0, m * ngrp + g, P.rq_i8, live);
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ hc_read up to kSmallM rows */

/* hc_norm_kernel's work for one stream of one row: grid (hc, M). Each stream's write, sum of
 * squares and N touch only that stream's n values, so the streams are independent; the loops
 * and the reduction tree are the one-a-row kernel's, so the bytes are too. */
__global__ __launch_bounds__(kNormThr) void hc_norm_stream_kernel(ReadP P) {
    __shared__ double red_d[kNormThr];
    __shared__ float scl;
    const int c = (int)blockIdx.x;
    const long m = blockIdx.y;
    const int tid = threadIdx.x;
    uint16_t* hs = P.h + m * P.hn + (long)c * P.n;
    uint16_t* Ns = P.N + m * P.hn + (long)c * P.n;

    if (P.inj_prev) {
        const uint16_t* yr = P.x + m * P.n;
        const float g = gen_bf2f(P.inj_prev[m * P.hc + c]);
        for (long i = tid; i < P.n; i += kNormThr)
            hs[i] = gen_f2bf(__fadd_rn(gen_bf2f(hs[i]), __fmul_rn(g, gen_bf2f(yr[i]))));
        __syncthreads();
    }

    double ss = 0.0;
    for (long i = tid; i < P.n; i += kNormThr) {
        const double v = (double)gen_bf2f(hs[i]);
        ss += v * v;
    }
    red_d[tid] = ss;
    __syncthreads();
    for (int o = kNormThr / 2; o > 0; o >>= 1) {
        if (tid < o) red_d[tid] += red_d[tid + o];
        __syncthreads();
    }
    if (tid == 0) {
        const float ms = (float)(red_d[0] / (double)P.n);
        scl = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ms, P.eps)));
    }
    __syncthreads();
    const float sc = scl;
    const float* wc = P.w + (long)c * P.n;
    for (long i = tid; i < P.n; i += kNormThr)
        Ns[i] = gen_f2bf(__fmul_rn(__fmul_rn(gen_bf2f(hs[i]), sc), __fadd_rn(wc[i], P.wadd)));
}

/* Sixteen bf16 values from a 32-byte-aligned address. */
__device__ __forceinline__ void bf16x16(const uint16_t* p, float o[16]) {
    const uint4 a = *(const uint4*)p, b = *(const uint4*)(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
    for (int t = 0; t < 8; ++t) { o[2 * t] = bf16w_lo(w[t]); o[2 * t + 1] = bf16w_hi(w[t]); }
}

/* Outputs j < lr are d (W_down's row j), j >= lr the inject gate of stream j - lr (W_inj's row,
 * always bf16). Grid ((outputs + 1) / 2, row blocks of kDownRows): a workgroup's eight groups are
 * two outputs x kSplitK quarters, and a 64-lane wave holds two groups of one output, so the
 * output kind never diverges inside a wave (lr is a multiple of 4). Quarter s of a group reads
 * the 512-value steps s, s + 4, ... of the row, lane l sixteen values at 16 l of the step; a
 * step's sixteen E4M3 codes share one scale (G = 128). */
template <bool E4M3>
__global__ __launch_bounds__(kSplitThr) void hc_down_split_kernel(ReadP P) {
    __shared__ float part[kSplitThr / 32][kDownRows];
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const int s = grp % kSplitK;
    const long j = (long)blockIdx.x * (kSplitThr / 32 / kSplitK) + grp / kSplitK;
    const long m0 = (long)blockIdx.y * kDownRows;
    const long nout = P.lr + (P.injw ? P.hc : 0);
    const bool live = j < nout;
    const bool is_inj = j >= P.lr;
    float acc[kDownRows];
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) acc[r] = 0.0f;
    if (live) {
        for (long k = ((long)s * 32 + lane) * 16; k < P.hn; k += (long)kSplitK * 512) {
            float w[16];
            if (is_inj) {
                bf16x16(P.injw + (j - P.lr) * P.hn + k, w);
            } else if constexpr (E4M3) {
                const uint8_t* row = (const uint8_t*)P.down + j * P.down_rb;
                const uint4 c = *(const uint4*)(row + k);
                const float sc = ((const float*)(row + P.hn))[k / rad_gpu_hc8::kDownGroup];
                const uint32_t cw[4] = { c.x, c.y, c.z, c.w };
#pragma unroll
                for (int t = 0; t < 16; ++t)
                    w[t] = __fmul_rn(gen_e4m3_to_f32((cw[t >> 2] >> (8 * (t & 3))) & 0xffu), sc);
            } else {
                bf16x16((const uint16_t*)P.down + j * P.hn + k, w);
            }
#pragma unroll
            for (int r = 0; r < kDownRows; ++r) {
                if (m0 + r >= P.M) break;
                float nn[16];
                bf16x16(P.N + (m0 + r) * P.hn + k, nn);
#pragma unroll
                for (int t = 0; t < 16; ++t) acc[r] = __fadd_rn(acc[r], __fmul_rn(nn[t], w[t]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) {
        const float v = gen_wave_sum32(acc[r]);
        if (lane == 0) part[grp][r] = v;
    }
    __syncthreads();
    if (!live || s != 0 || lane >= kDownRows) return;
    const int r = lane;
    const long m = m0 + r;
    if (m >= P.M) return;
    float v = part[grp][r];
#pragma unroll
    for (int q = 1; q < kSplitK; ++q) v = __fadd_rn(v, part[grp + q][r]);
    const float a = __fdiv_rn(v, (float)P.hc);
    if (is_inj)
        P.inj[m * P.hc + (j - P.lr)] = gen_f2bf(__fmul_rn(2.0f, hc_sigmoid(a)));
    else
        P.d[m * P.lr + j] = hc_bfr(__fmul_rn(a, hc_sigmoid(a)));
}

/* G[m, row] = bf16(sigmoid(W_up[row] . d[m])) for every row (stream c, channel i) = c * n + i.
 * Grid (hn / (8 * kGateRows), row blocks of kMixRows): a group takes kGateRows consecutive rows,
 * lanes along the row four values at a time, so a group reads 128 contiguous bytes of E4M3 codes
 * a step (one scale each: the up group is a multiple of 16). */
template <bool E4M3>
__global__ __launch_bounds__(kSplitThr) void hc_gate_kernel(ReadP P) {
    __shared__ float dl[kMixRows][kMaxLowrank];
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long m0 = (long)blockIdx.y * kMixRows;
    const int rows = (int)((P.M - m0) < kMixRows ? (P.M - m0) : kMixRows);
    for (int r = 0; r < rows; ++r)
        for (int jj = threadIdx.x; jj < P.lr; jj += kSplitThr) dl[r][jj] = P.d[(m0 + r) * P.lr + jj];
    __syncthreads();

    const long row0 = ((long)blockIdx.x * (kSplitThr / 32) + grp) * kGateRows;
    float gv[kGateRows][kMixRows];
#pragma unroll
    for (int u = 0; u < kGateRows; ++u)
#pragma unroll
        for (int r = 0; r < kMixRows; ++r) gv[u][r] = 0.0f;
    for (int jj = lane * 4; jj < P.lr; jj += 128) {
#pragma unroll
        for (int u = 0; u < kGateRows; ++u) {
            float w[4];
            mix4<E4M3>(P.up, P.up_rb, row0 + u, P.lr, jj, P.up_g, w);
#pragma unroll
            for (int r = 0; r < kMixRows; ++r) {
                if (r >= rows) break;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    gv[u][r] = __fadd_rn(gv[u][r], __fmul_rn(dl[r][jj + t], w[t]));
            }
        }
    }
#pragma unroll
    for (int u = 0; u < kGateRows; ++u)
#pragma unroll
        for (int r = 0; r < kMixRows; ++r) {
            if (r >= rows) break;
            const float v = gen_wave_sum32(gv[u][r]);
            if (lane == u * kMixRows + r)
                P.G[(m0 + r) * P.hn + row0 + u] = gen_f2bf(hc_sigmoid(v));
        }
}

int64_t align256(int64_t v) { return (v + 255) & ~(int64_t)255; }

/* Scratch at M rows: N, then d, then (up to kSmallM rows) the gates. */
int64_t read_scratch(long long M, long long hn, long long lr) {
    const long long Ms = M < kSmallM ? M : kSmallM;
    return align256(M * hn * 2) + align256(M * lr * 4) + Ms * hn * 2;
}

bool contig_rows(const RadTensor* t) { return t && t->data && gen_contig(t); }

/* RADIANCE_HC_SPLIT_TIMING=1: a diagnostic, off by default. --profile-ops times hc_read as one op;
 * this times a prefill read's three launches (norm, down, mix) apart. The stream is synchronised
 * before the norm launch and after each launch, and the host clock read at each point; a
 * cumulative line goes to stderr every kSplitEvery reads per device and once at exit. Syncs, not
 * HIP events: the AQL backend owns the engine's streams and refuses hipEventRecord on them
 * (core/device/aql.cpp), while it serves hipStreamSynchronize; a plugin has no handle on the
 * engine's own rad_event_* calls. Each interval therefore includes one launch's host cost and one
 * sync's return, microseconds against launches of milliseconds at prefill. Decode-shaped reads
 * (M <= kSmallM) are not timed. The syncs serialise host and device, so run it with --profile-ops
 * (which already turns recorded passes off and synchronises) and read only the split, never the
 * step time. A read whose sync fails is counted as untimed, with the error, rather than dropped
 * silently. Unset, or any other value, the launches are exactly those below and nothing else is
 * touched.
 * shortcut: an environment gate, a measurement aid; remove it once the split is known. */
constexpr int kSplitDevices = 16;
constexpr long long kSplitEvery = 80;

bool split_timing_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_HC_SPLIT_TIMING");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

/* RADIANCE_HC_FP16_TILED=1: off by default. A prefill read (M > kSmallM) at E4M3 mixing takes
 * hc_down_h16_kernel and hc_mix_h16_kernel for its down and mix products: fp16 pairs (v_dot2 on
 * gfx906), 32-row tiles, each scale group's partial folded once. A numeric change, not a
 * reordering: see the kernels. bf16 mixing, decode-shaped reads and shapes the tiles do not
 * cover (lowrank not a multiple of 128) take the kernels above exactly as before.
 * shortcut: an environment gate until the fp16 path is measured on Vega 20 and kept or removed. */
bool hc_h16_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_HC_FP16_TILED");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

struct SplitAcc {
    std::mutex mu;
    long long reads = 0;
    long long rows = 0;
    long long untimed = 0;
    int first_err = 0;
    double ms[3] = {0.0, 0.0, 0.0};
};
SplitAcc g_split[kSplitDevices];

void split_report(int dev, const SplitAcc& a, const char* when) {
    if (a.reads > 0) {
        const double r = (double)a.reads;
        std::fprintf(stderr,
                     "[hc_read split] device %d %s: %lld prefill reads, %.1f rows/read; "
                     "norm %.3f ms (%.1f us/read), down %.3f ms (%.1f us/read), "
                     "mix %.3f ms (%.1f us/read)\n",
                     dev, when, a.reads, (double)a.rows / r, a.ms[0], a.ms[0] * 1000.0 / r,
                     a.ms[1], a.ms[1] * 1000.0 / r, a.ms[2], a.ms[2] * 1000.0 / r);
    }
    if (a.untimed > 0)
        std::fprintf(stderr,
                     "[hc_read split] device %d %s: %lld prefill reads NOT timed "
                     "(hipStreamSynchronize returned %d)\n",
                     dev, when, a.untimed, a.first_err);
}

struct SplitAtExit {
    ~SplitAtExit() {
        for (int d = 0; d < kSplitDevices; ++d) split_report(d, g_split[d], "total");
    }
};
SplitAtExit g_split_at_exit;

/* One timed read: holds its device's accumulator from the first sync to the last. */
struct SplitScope {
    using Clock = std::chrono::steady_clock;
    SplitAcc* acc = nullptr;
    int dev = 0;
    hipStream_t st = nullptr;
    hipError_t err = hipSuccess;
    Clock::time_point t[4];
    std::unique_lock<std::mutex> lock;

    explicit SplitScope(hipStream_t s) : st(s) {
        if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kSplitDevices) return;
        acc = &g_split[dev];
        lock = std::unique_lock<std::mutex>(acc->mu);
        mark(0);
    }
    void mark(int i) {
        if (!acc || err != hipSuccess) return;
        err = hipStreamSynchronize(st);
        t[i] = Clock::now();
    }
    void finish(long long M) {
        if (!acc) return;
        if (err != hipSuccess) {
            if (acc->untimed++ == 0) {
                acc->first_err = (int)err;
                split_report(dev, *acc, "first failure");
            }
            return;
        }
        for (int i = 0; i < 3; ++i)
            acc->ms[i] += std::chrono::duration<double, std::milli>(t[i + 1] - t[i]).count();
        acc->reads += 1;
        acc->rows += M;
        if (acc->reads % kSplitEvery == 0) split_report(dev, *acc, "so far");
    }
};

int read_launch(const RadArgs* a, RadStream stream, bool fused) {
    if (a->n_t < (fused ? 12 : 6)) return GEN_NO(RAD_E_INVAL);
    const RadTensor* h = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* down = &a->t[2];
    const RadTensor* up = &a->t[3];
    const RadTensor* injw = gen_opt(a, 4);
    const RadTensor* x = &a->t[5];
    const RadTensor* inj = gen_opt(a, 6);
    const RadTensor* q = gen_opt(a, 7);
    const RadTensor* s = gen_opt(a, 8);
    const RadTensor* rq = gen_opt(a, 9);
    const RadTensor* rs = gen_opt(a, 10);
    const RadTensor* injp = fused ? gen_opt(a, 11) : nullptr;
    if (fused && !injp) return GEN_NO(RAD_E_INVAL);

    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    const long long lr = gen_geti_or(a, "lowrank", 0);
    const char* mix = gen_gets(a, "mix");
    const bool e4m3 = mix && !std::strcmp(mix, "e4m3");
    if (n <= 0 || n % kMixThr || hc < 2 || hc > 8 || lr <= 0 || lr % 4 || lr > kMaxLowrank)
        return GEN_NO(RAD_E_SHAPE);
    const long long hn = hc * n;
    if (!contig_rows(h) || !contig_rows(x) || h->dtype != RAD_BF16 || x->dtype != RAD_BF16 ||
        !w->data || w->dtype != RAD_F32 || gen_numel(w) < hn)
        return GEN_NO(RAD_E_DTYPE);
    const long long M = rad_host::band_rows(gen_numel(h) / hn, gen_geti_or(a, "M", 0));
    if (M <= 0 || gen_numel(x) < M * n) return GEN_NO(RAD_E_SHAPE);

    ReadP P{};
    P.h = (uint16_t*)h->data; P.w = (const float*)w->data;
    P.down = down->data; P.up = up->data;
    P.x = (uint16_t*)x->data;
    P.M = M; P.n = n; P.hn = hn; P.hc = (int)hc; P.lr = (int)lr;
    P.eps = (float)gen_getf(a, "eps", 1e-6);
    P.wadd = (float)gen_getf(a, "wadd", 0.0);
    if (e4m3) {
        const int64_t gd = rad_gpu_hc8::down_group(hn), gu = rad_gpu_hc8::up_group(lr);
        if (!rad_gpu_hc8::group_ok(hn, gd) || !rad_gpu_hc8::group_ok(lr, gu))
            return GEN_NO(RAD_E_SHAPE);
        P.down_rb = rad_gpu_hc8::row_bytes(hn, gd);
        P.up_rb = rad_gpu_hc8::row_bytes(lr, gu);
        P.up_g = (int)gu;
        if (!down->data || !up->data || down->dtype != RAD_F8E4M3 || up->dtype != RAD_F8E4M3)
            return GEN_NO(RAD_E_DTYPE);
    } else {
        if (!contig_rows(down) || !contig_rows(up) || down->dtype != RAD_BF16 ||
            up->dtype != RAD_BF16 || gen_numel(down) < lr * hn || gen_numel(up) < lr * hn)
            return GEN_NO(RAD_E_DTYPE);
        P.up_g = (int)lr;
    }
    if (injw) {
        if (!contig_rows(injw) || injw->dtype != RAD_BF16 || gen_numel(injw) < hc * hn ||
            !contig_rows(inj) || inj->dtype != RAD_BF16 || gen_numel(inj) < M * hc)
            return GEN_NO(RAD_E_SHAPE);
        P.injw = (const uint16_t*)injw->data;
        P.inj = (uint16_t*)inj->data;
    }
    if (injp) {
        if (!contig_rows(injp) || injp->dtype != RAD_BF16 || gen_numel(injp) < M * hc ||
            (inj && inj->data == injp->data))
            return GEN_NO(RAD_E_INVAL);
        P.inj_prev = (const uint16_t*)injp->data;
    }
    const long long grp = gen_geti_or(a, "group", 0);
    if (q || rq) {
        /* A twin's scale group is this block's 128 channels. */
        if (grp != kMixThr) return GEN_NO(RAD_E_SHAPE);
    }
    if (q) {
        if (!s || !contig_rows(q) || !contig_rows(s) || s->dtype != RAD_F32 ||
            (q->dtype != RAD_I8 && q->dtype != RAD_F8E4M3) || gen_numel(q) < M * n ||
            gen_numel(s) < M * (n / kMixThr))
            return GEN_NO(RAD_E_SHAPE);
        P.q = q->data; P.s = (float*)s->data; P.q_i8 = q->dtype == RAD_I8;
    }
    if (rq) {
        if (!rs || !contig_rows(rq) || !contig_rows(rs) || rs->dtype != RAD_F32 ||
            (rq->dtype != RAD_I8 && rq->dtype != RAD_F8E4M3) || gen_numel(rq) < M * n ||
            gen_numel(rs) < M * (n / kMixThr))
            return GEN_NO(RAD_E_SHAPE);
        P.rq = rq->data; P.rs = (float*)rs->data; P.rq_i8 = rq->dtype == RAD_I8;
    }

    const int64_t needN = align256(M * hn * 2), needD = align256(M * lr * 4);
    if (!a->scratch || a->scratch_bytes < read_scratch(M, hn, lr)) return GEN_NO(RAD_E_INVAL);
    P.N = (uint16_t*)a->scratch;
    P.d = (float*)((char*)a->scratch + needN);
    P.G = (uint16_t*)((char*)a->scratch + needN + needD);
    if (M > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    hipStream_t st = (hipStream_t)stream;
    const unsigned rb_down = (unsigned)((M + kDownRows - 1) / kDownRows);
    const unsigned rb_mix = (unsigned)((M + kMixRows - 1) / kMixRows);
    const dim3 gm((unsigned)(n / kMixThr), rb_mix);
    if (M <= kSmallM) {
        /* hn is a multiple of 8 * kGateRows and of 16 (n is of 128). */
        const long long nout = lr + (injw ? hc : 0);
        const int per = kSplitThr / 32 / kSplitK;
        const dim3 gn((unsigned)hc, (unsigned)M);
        const dim3 gd((unsigned)((nout + per - 1) / per), rb_down);
        const dim3 gg((unsigned)(hn / ((kSplitThr / 32) * kGateRows)), rb_mix);
        GEN_KLAUNCH(GEN_KNAME(hc_norm_stream_kernel), gn, dim3(kNormThr), st, P);
        if (e4m3) {
            GEN_KLAUNCH(GEN_KNAME(hc_down_split_kernel<true>), gd, dim3(kSplitThr), st, P);
            GEN_KLAUNCH(GEN_KNAME(hc_gate_kernel<true>), gg, dim3(kSplitThr), st, P);
        } else {
            GEN_KLAUNCH(GEN_KNAME(hc_down_split_kernel<false>), gd, dim3(kSplitThr), st, P);
            GEN_KLAUNCH(GEN_KNAME(hc_gate_kernel<false>), gg, dim3(kSplitThr), st, P);
        }
        GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<false, true, kMixRows, kMaxLowrank>), gm, dim3(kMixThr),
                    st, P);
        return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }
    /* Past kSmallM rows: kPrefillRows rows share each mixing-matrix load in down and mix. */
    const unsigned rb_pf = (unsigned)((M + kPrefillRows - 1) / kPrefillRows);
    std::optional<SplitScope> tm;
    if (split_timing_on()) tm.emplace(st);
    GEN_KLAUNCH(GEN_KNAME(hc_norm_kernel), dim3((unsigned)M), dim3(kNormThr), st, P);
    if (tm) tm->mark(1);
    const dim3 gd((unsigned)((lr + 8 * kDownOuts - 1) / (8 * kDownOuts)), rb_pf);
    const dim3 gp((unsigned)(n / kMixThr), rb_pf);
    const bool narrow = lr <= kMaxLowrank / 2;
    if (e4m3 && hc_h16_on() && lr % (4 * kHtMixK) == 0) {
        /* lr a multiple of 128: down's tiles are whole 64-output tiles' worth of rows to stage
         * (the last guarded), mix_up's group (lr / 4) a whole number of 32-value steps. */
        const unsigned rb_ht = (unsigned)((M + kHtRows - 1) / kHtRows);
        GEN_KLAUNCH(GEN_KNAME(hc_down_h16_kernel),
                    dim3((unsigned)((lr + kHtDownCols - 1) / kHtDownCols), rb_ht), dim3(kHtThr),
                    st, P);
        if (tm) tm->mark(2);
        GEN_KLAUNCH(GEN_KNAME(hc_mix_h16_kernel), dim3((unsigned)(n / kHtMixCols), rb_ht),
                    dim3(kHtThr), st, P);
    } else if (e4m3) {
        GEN_KLAUNCH(GEN_KNAME(hc_down_kernel<true, kPrefillRows, kDownOuts>), gd, dim3(kDownThr),
                    st, P);
        if (tm) tm->mark(2);
        if (narrow)
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<true, false, kPrefillRows, kMaxLowrank / 2>), gp,
                        dim3(kMixThr), st, P);
        else
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<true, false, kPrefillRows, kMaxLowrank>), gp,
                        dim3(kMixThr), st, P);
    } else {
        GEN_KLAUNCH(GEN_KNAME(hc_down_kernel<false, kPrefillRows, kDownOuts>), gd, dim3(kDownThr),
                    st, P);
        if (tm) tm->mark(2);
        if (narrow)
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<false, false, kPrefillRows, kMaxLowrank / 2>), gp,
                        dim3(kMixThr), st, P);
        else
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<false, false, kPrefillRows, kMaxLowrank>), gp,
                        dim3(kMixThr), st, P);
    }
    const int rc = hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    if (tm) {
        /* The read's own status is taken first; a timing failure only drops this sample. */
        tm->mark(3);
        tm->finish(M);
        (void)hipGetLastError();
    }
    return rc;
}

}  // namespace

extern "C" int gen_rad_hc_enter(const RadArgs* a, RadStream stream) {
    if (a->n_t < 2) return GEN_NO(RAD_E_INVAL);
    const RadTensor* x = &a->t[0];
    const RadTensor* h = &a->t[1];
    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return GEN_NO(RAD_E_SHAPE);
    if (!contig_rows(x) || !contig_rows(h) || x->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    const long long M = rad_host::band_rows(gen_numel(x) / n, gen_geti_or(a, "M", 0));
    if (M <= 0 || gen_numel(h) < M * hc * n) return GEN_NO(RAD_E_SHAPE);
    const long total = (long)(M * n);
    GEN_KLAUNCH(GEN_KNAME(hc_enter_kernel), dim3((unsigned)((total + 255) / 256)), dim3(256),
                (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)h->data, (long)n,
                (int)hc, total);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

extern "C" int gen_rad_hc_write(const RadArgs* a, RadStream stream) {
    if (a->n_t < 3) return GEN_NO(RAD_E_INVAL);
    const RadTensor* y = &a->t[0];
    const RadTensor* inj = &a->t[1];
    const RadTensor* h = &a->t[2];
    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return GEN_NO(RAD_E_SHAPE);
    if (!contig_rows(y) || !contig_rows(inj) || !contig_rows(h) || y->dtype != RAD_BF16 ||
        inj->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    const long long M = rad_host::band_rows(gen_numel(y) / n, gen_geti_or(a, "M", 0));
    if (M <= 0 || gen_numel(h) < M * hc * n || gen_numel(inj) < M * hc)
        return GEN_NO(RAD_E_SHAPE);
    const long total = (long)(M * n);
    GEN_KLAUNCH(GEN_KNAME(hc_write_kernel), dim3((unsigned)((total + 255) / 256)), dim3(256),
                (hipStream_t)stream, (const uint16_t*)y->data, (const uint16_t*)inj->data,
                (uint16_t*)h->data, (long)n, (int)hc, total);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

extern "C" int gen_rad_hc_read(const RadArgs* a, RadStream stream) {
    return read_launch(a, stream, false);
}

extern "C" int gen_rad_hc_write_read(const RadArgs* a, RadStream stream) {
    return read_launch(a, stream, true);
}

extern "C" int64_t gen_rad_hc_read_scratch(const RadArgs* a) {
    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    const long long lr = gen_geti_or(a, "lowrank", 0);
    long long M = gen_geti_or(a, "M", 0);
    if (M <= 0 && a->n_t > 0 && n > 0 && hc > 0) M = gen_numel(&a->t[0]) / (hc * n);
    if (n <= 0 || hc <= 0 || lr <= 0 || M <= 0) return 0;
    return read_scratch(M, hc * n, lr);
}
