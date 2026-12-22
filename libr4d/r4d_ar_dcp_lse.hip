/* r4d_ar_dcp_lse.hip -- online-softmax / LSE combine across TP ranks for Decode Context
 * Parallelism (DCP) over mqa_attn_sparse_h256's `(O[256], m, l)` partials.
 *
 * Two entry points:
 *   1. `r4d_dcp_lse_combine_bf16`: standalone combine over 1..8 direct peer pointers (used by
 *      unit tests / single-node verification).
 *   2. `r4d_dcp_lse_combine_p2p_8rank`: full 8-rank P2P push + `r4d_ar_handshake<8>` + local
 *      HBM LSE combine using Radiance's existing `ArInst` double-buffered IPC scratch/flags.
 *      Optionally fuses FWHT-128 + group-128/256 int8 quantization (`emit_had_i8g_head`) to
 *      match `had_quant_act_i8g` bit-for-bit and eliminate the separate `attn_quant` launch.
 */
#include "r4d_ar_wide.h"
#include "r4d_common.h"
#include "r4d_q8.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace {

constexpr int kDcpDim   = 256;
constexpr int kDcpPart       = kDcpDim + 4;       /* local_in: O[256] fp32 + (m,l) + pad = 1040 B */
constexpr int kDcpWireO      = kDcpDim / 2;       /* wire: O[256] bf16 packed in 128 floats = 512 B */
constexpr int kDcpWireFloats = kDcpWireO + 4;     /* wire: 512 B O + 8 B fp32 (m,l) + 8 B pad = 528 B */
constexpr int kMaxWorld = 8;

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t x) {
    return __uint_as_float((uint32_t)x << 16);
}

__device__ __forceinline__ void dcp_emit_had_i8g_head(float v0[4], float v1[4], int lane, int head,
                                                      int8_t* q_row, float* s_row, int oq_g) {
    r4d_fwht_wave<128>(v0, lane);
    r4d_fwht_wave<128>(v1, lane);
    int8_t* qp = q_row + (long)head * kDcpDim;
    const float m0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    const float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
    if (oq_g == 256) {
        const float m  = r4d_wave_max(fmaxf(m0, m1));
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) s_row[head] = sc;
        const float inv = 1.0f / sc;
        *(uint32_t*)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv);
        *(uint32_t*)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv);
    } else {
        const float wm0 = r4d_wave_max(m0);
        const float wm1 = r4d_wave_max(m1);
        const float sc0 = wm0 > 0.0f ? wm0 * (1.0f / q8_top<true>()) : 1.0f;
        const float sc1 = wm1 > 0.0f ? wm1 * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) {
            s_row[head * 2 + 0] = sc0;
            s_row[head * 2 + 1] = sc1;
        }
        *(uint32_t*)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], 1.0f / sc0);
        *(uint32_t*)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], 1.0f / sc1);
    }
}

struct DcpLseArgs {
    const float* peer[kMaxWorld];
    uint16_t*    out;
    long         o_r;
    long         o_h;
    int          rows;
    int          heads;
    int          world;
};

__global__ __launch_bounds__(32) void dcp_lse_combine_kernel(DcpLseArgs A) {
    const int r    = (int)blockIdx.x;
    const int head = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (r >= A.rows || head >= A.heads) return;

    const long off = ((long)r * A.heads + head) * kDcpPart;

    float ms = -__builtin_inff();
    if (lane < A.world && A.peer[lane]) {
        ms = A.peer[lane][off + kDcpDim];
    }
    float mx = ms;
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, sh, 32));
    }

    const bool live_p = (lane < A.world) && isfinite(ms) && (A.peer[lane] != nullptr);
    const float w_p   = live_p ? exp2f(ms - mx) : 0.0f;
    const float l_p   = live_p ? A.peer[lane][off + kDcpDim + 1] : 0.0f;

    float den = l_p * w_p;
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        den += __shfl_xor(den, sh, 32);
    }

    float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int p = 0; p < A.world; ++p) {
        const float wp = __shfl(w_p, p, 32);
        if (wp == 0.0f || !A.peer[p]) continue;
        const float* src = A.peer[p] + off;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] += src[lane * 4 + e] * wp;
            acc1[e] += src[128 + lane * 4 + e] * wp;
        }
    }

    const float inv = (den > 0.0f && isfinite(den)) ? (1.0f / den) : 0.0f;
    uint16_t* dst = A.out + (long)r * A.o_r + (long)head * A.o_h;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        dst[lane * 4 + e]       = f32_to_bf16_rne(acc0[e] * inv);
        dst[128 + lane * 4 + e] = f32_to_bf16_rne(acc1[e] * inv);
    }
}

__global__ __launch_bounds__(32) void dcp_lse_combine_p2p_8rank_kernel(
    R4DArWidePeers<float, 7> peers, float* my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const float* __restrict__ local_in,
    uint16_t* __restrict__ out, long o_r, long o_h,
    int8_t* __restrict__ oq, float* __restrict__ os, long oq_r, long os_r, int oq_g,
    int rows, int heads, long slot_floats, int rank, int drain, int acq, int pub) {
    const int b    = (int)blockIdx.x;
    const int nb   = (int)gridDim.x;
    const int lane = (int)threadIdx.x;
    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_slot;
    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int seq    = s_seq;
    const unsigned int parity = s_slot;
    const long pairs = (long)rows * heads;

    /* 1. Push owned `(row, head)` partials to all 7 peers.
     * Matches `r4d_ar_oneshot_Nrank_exact.hip`'s exact slot layout:
     *   `slot = (parity * 8 + rank) * slot_floats`.
     * Skip pushing O[256] when `m` is non-finite (empty rank owns zero selected slots),
     * writing only `float2{-inf, 0.0f}` so stale bytes never travel across PCIe. */
    const long my_peer_base = ((long)parity * 8L + (long)rank) * slot_floats;
    /* Reduce-scatter: `local_in` is [rows, 8 * heads, 260] (all TP query heads evaluated against
     * this rank's 1/8 KV shard). Send each peer ONLY its own `heads` slice `[pr * heads .. +heads)`
     * so P2P wire volume stays identical to 4 heads per peer. */
    const long tot_heads = (long)heads * 8L;
    for (long idx = b; idx < pairs; idx += nb) {
        const int r    = (int)(idx / heads);
        const int head = (int)(idx % heads);
        const long w_off = idx * kDcpWireFloats;
#pragma unroll
        for (int p = 0; p < 7; ++p) {
            const int pr = peers.rank[p];
            const float* src = local_in + ((long)r * tot_heads + (long)pr * heads + head) * kDcpPart;
            const float2 ml_raw = *(const float2*)(src + kDcpDim);
            const bool src_live = isfinite(ml_raw.x) && isfinite(ml_raw.y) && (ml_raw.y > 0.0f);
            const float2 ml_out = src_live ? ml_raw : make_float2(-__builtin_inff(), 0.0f);
            float* dst = peers.scratch[p] + my_peer_base + w_off;
            uint16_t* dst_o = (uint16_t*)dst;
            if (src_live) {
                const float4 v0 = *(const float4*)(src + lane * 4);
                const float4 v1 = *(const float4*)(src + 128 + lane * 4);
                const uint2 p0 = make_uint2(
                    (uint32_t)f32_to_bf16_rne(v0.x) | ((uint32_t)f32_to_bf16_rne(v0.y) << 16),
                    (uint32_t)f32_to_bf16_rne(v0.z) | ((uint32_t)f32_to_bf16_rne(v0.w) << 16));
                const uint2 p1 = make_uint2(
                    (uint32_t)f32_to_bf16_rne(v1.x) | ((uint32_t)f32_to_bf16_rne(v1.y) << 16),
                    (uint32_t)f32_to_bf16_rne(v1.z) | ((uint32_t)f32_to_bf16_rne(v1.w) << 16));
                *(uint2*)(dst_o + lane * 4)       = p0;
                *(uint2*)(dst_o + 128 + lane * 4) = p1;
            }
            if (lane == 0) {
                *(float2*)(dst + kDcpWireO) = ml_out;
            }
        }
    }

    /* 2. Per-block lockstep P2P handshake (identical semantics to r4d_ar_oneshot_8rank_exact). */
    __threadfence_system();
    r4d_ar_handshake<8>(peers, my_flags, b, rank, 2u * seq, drain, acq, pub);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#if defined(__GFX12__)
    asm volatile("global_inv scope:SCOPE_SYS\n\ts_wait_loadcnt 0" ::: "memory");
#endif

    /* 3. Reduce over all 8 ranks (peers from local HBM `my_scratch`, self from `local_in`). */
    for (long idx = b; idx < pairs; idx += nb) {
        const int r    = (int)(idx / heads);
        const int head = (int)(idx % heads);
        const long w_off = idx * kDcpWireFloats;
        const long my_off = ((long)r * tot_heads + (long)rank * heads + head) * kDcpPart;
        const float* src_lane = nullptr;
        if (lane < 8) {
            src_lane = (lane == rank)
                ? (local_in + my_off)
                : (my_scratch + ((long)parity * 8L + (long)lane) * slot_floats + w_off);
        }
        float ms = -__builtin_inff();
        float ls = 0.0f;
        if (lane < 8) {
            if (lane == rank) {
                ms = src_lane[kDcpDim];
                ls = src_lane[kDcpDim + 1];
            } else {
                ms = src_lane[kDcpWireO];
                ls = src_lane[kDcpWireO + 1];
            }
        }
        float mx = ms;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            mx = fmaxf(mx, __shfl_xor(mx, sh, 32));
        }

        const bool live_p = (lane < 8) && isfinite(ms) && isfinite(ls) && (ls > 0.0f);
        const float w_p   = live_p ? exp2f(ms - mx) : 0.0f;
        const float l_p   = live_p ? ls : 0.0f;

        float den = l_p * w_p;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            den += __shfl_xor(den, sh, 32);
        }

        float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float wp = __shfl(w_p, p, 32);
            if (wp == 0.0f) continue;
            float4 a0, a1;
            if (p == rank) {
                const float* src = local_in + my_off;
                a0 = *(const float4*)(src + lane * 4);
                a1 = *(const float4*)(src + 128 + lane * 4);
            } else {
                const uint16_t* src_o = (const uint16_t*)(my_scratch + ((long)parity * 8L + (long)p) * slot_floats + w_off);
                const uint2 p0 = *(const uint2*)(src_o + lane * 4);
                const uint2 p1 = *(const uint2*)(src_o + 128 + lane * 4);
                a0 = make_float4(bf16_bits_to_f32((uint16_t)(p0.x & 0xFFFFu)),
                                 bf16_bits_to_f32((uint16_t)(p0.x >> 16)),
                                 bf16_bits_to_f32((uint16_t)(p0.y & 0xFFFFu)),
                                 bf16_bits_to_f32((uint16_t)(p0.y >> 16)));
                a1 = make_float4(bf16_bits_to_f32((uint16_t)(p1.x & 0xFFFFu)),
                                 bf16_bits_to_f32((uint16_t)(p1.x >> 16)),
                                 bf16_bits_to_f32((uint16_t)(p1.y & 0xFFFFu)),
                                 bf16_bits_to_f32((uint16_t)(p1.y >> 16)));
            }
            acc0[0] += a0.x * wp; acc0[1] += a0.y * wp; acc0[2] += a0.z * wp; acc0[3] += a0.w * wp;
            acc1[0] += a1.x * wp; acc1[1] += a1.y * wp; acc1[2] += a1.z * wp; acc1[3] += a1.w * wp;
        }

        const float inv = (den > 0.0f && isfinite(den)) ? (1.0f / den) : 0.0f;
        uint16_t* dst = out + (long)r * o_r + (long)head * o_h;
        uint16_t b0[4], b1[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            b0[e] = f32_to_bf16_rne(acc0[e] * inv);
            b1[e] = f32_to_bf16_rne(acc1[e] * inv);
        }
        *(uint2*)(dst + lane * 4) = make_uint2(
            (uint32_t)b0[0] | ((uint32_t)b0[1] << 16),
            (uint32_t)b0[2] | ((uint32_t)b0[3] << 16));
        *(uint2*)(dst + 128 + lane * 4) = make_uint2(
            (uint32_t)b1[0] | ((uint32_t)b1[1] << 16),
            (uint32_t)b1[2] | ((uint32_t)b1[3] << 16));
        if (oq) {
            float v0[4] = { bf16_bits_to_f32(b0[0]), bf16_bits_to_f32(b0[1]),
                            bf16_bits_to_f32(b0[2]), bf16_bits_to_f32(b0[3]) };
            float v1[4] = { bf16_bits_to_f32(b1[0]), bf16_bits_to_f32(b1[1]),
                            bf16_bits_to_f32(b1[2]), bf16_bits_to_f32(b1[3]) };
            dcp_emit_had_i8g_head(v0, v1, lane, head,
                                  oq + (long)r * oq_r, os + (long)r * os_r, oq_g);
        }
    }
}


/* ============================================================================
 * DCP-2 (pair-sharded inside an 8-rank world: {0,1}, {2,3}, {4,5}, {6,7})
 *   - 1 partner GPU per rank (rank ^ 1) -> 7x less P2P traffic than DCP-8
 *   - 2-rank ONLY handshake using existing ArInst flags[b*8 + peer] slot
 *   - 8 Q heads total per pair (4 own + 4 partner) -> 4x less attention compute
 * ============================================================================ */

__device__ __forceinline__ void dcp_handshake_pair(
    unsigned int* __restrict__ partner_flags,
    unsigned int* __restrict__ my_flags,
    int b, int rank, int pr, unsigned int val) {
    __threadfence_system();
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        __hip_atomic_store(partner_flags + b * 8 + rank, val,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        unsigned long long spins = 0;
        while (true) {
            const unsigned int seen = __hip_atomic_load(
                my_flags + b * 8 + pr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int)(seen - val) >= 0) break;
            if (++spins >= R4D_AR_SPIN_MAX) __builtin_trap();
#if defined(__GFX12__)
            asm volatile("s_sleep 1");
#endif
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#if defined(__GFX12__)
    asm volatile("global_inv scope:SCOPE_SYS\n\ts_wait_loadcnt 0" ::: "memory");
#endif
}

__global__ __launch_bounds__(32) void dcp_q_gather2_p2p_kernel(
    float* __restrict__ partner_scratch,
    unsigned int* __restrict__ partner_flags,
    float* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ my_seq,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    long x_r, long y_r, long row, int rows,
    long slot_floats, int rank, int pr) {
    const int b    = (int)blockIdx.x;
    const int nb   = (int)gridDim.x;
    const int lane = (int)threadIdx.x;
    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_slot;
    r4d_ar_seq_take(my_seq, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int seq    = s_seq;
    const unsigned int parity = s_slot;
    const int dcp_r  = rank & 1;
    const int peer_r = dcp_r ^ 1;
    const long peer_base = ((long)parity * 8L + (long)rank) * slot_floats;
    const long my_base   = ((long)parity * 8L + (long)pr)   * slot_floats;

    const long row_u4 = row / 8;  /* row is bf16 elems; 1 uint4 = 8 bf16 */
    const long total  = (long)rows * row_u4;
    uint4* p_dst = (uint4*)(partner_scratch + peer_base);
    const uint4* m_src = (const uint4*)(my_scratch + my_base);

    /* 1. Copy own slice to y[r, dcp_r, :] AND push to partner scratch. */
    for (long idx = (long)b * 32 + lane; idx < total; idx += (long)nb * 32) {
        const int r = (int)(idx / row_u4);
        const long c = idx - (long)r * row_u4;
        const uint4 v = ((const uint4*)(x + (long)r * x_r))[c];
        ((uint4*)(y + (long)r * y_r + (long)dcp_r * row))[c] = v;
        p_dst[idx] = v;
    }

    /* 2. Pair-only handshake. */
    dcp_handshake_pair(partner_flags, my_flags, b, rank, pr, 2u * seq);

    /* 3. Pull partner slice from local HBM scratch into y[r, peer_r, :]. */
    for (long idx = (long)b * 32 + lane; idx < total; idx += (long)nb * 32) {
        const int r = (int)(idx / row_u4);
        const long c = idx - (long)r * row_u4;
        ((uint4*)(y + (long)r * y_r + (long)peer_r * row))[c] = m_src[idx];
    }
}

__global__ __launch_bounds__(32) void dcp_lse_combine_p2p_2in8_kernel(
    float* __restrict__ partner_scratch,
    unsigned int* __restrict__ partner_flags,
    float* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ my_seq,
    const float* __restrict__ local_in,
    uint16_t* __restrict__ out,
    long o_r, long o_h,
    int8_t* __restrict__ oq,
    float* __restrict__ os,
    long oq_r, long os_r, int oq_g,
    int rows, int heads, long slot_floats, int rank, int pr) {
    const int b    = (int)blockIdx.x;
    const int nb   = (int)gridDim.x;
    const int lane = (int)threadIdx.x;
    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_slot;
    r4d_ar_seq_take(my_seq, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int seq    = s_seq;
    const unsigned int parity = s_slot;
    const int dcp_r  = rank & 1;
    const int peer_r = dcp_r ^ 1;
    const long peer_base = ((long)parity * 8L + (long)rank) * slot_floats;
    const long my_base   = ((long)parity * 8L + (long)pr)   * slot_floats;

    const long pairs = (long)rows * heads;
    const long tot_heads = (long)heads * 2L;

    /* 1. Push ONLY partner's `heads` slice in BF16-O wire format (528 B/pair). */
    for (long idx = b; idx < pairs; idx += nb) {
        const int r    = (int)(idx / heads);
        const int head = (int)(idx % heads);
        const long w_off = idx * kDcpWireFloats;
        const float* src = local_in + ((long)r * tot_heads + (long)peer_r * heads + head) * kDcpPart;
        const float2 ml_raw = *(const float2*)(src + kDcpDim);
        const bool src_live = isfinite(ml_raw.x) && isfinite(ml_raw.y) && (ml_raw.y > 0.0f);
        const float2 ml_out = src_live ? ml_raw : make_float2(-__builtin_inff(), 0.0f);
        float* dst = partner_scratch + peer_base + w_off;
        uint16_t* dst_o = (uint16_t*)dst;
        if (src_live) {
            const float4 v0 = *(const float4*)(src + lane * 4);
            const float4 v1 = *(const float4*)(src + 128 + lane * 4);
            const uint2 p0 = make_uint2(
                (uint32_t)f32_to_bf16_rne(v0.x) | ((uint32_t)f32_to_bf16_rne(v0.y) << 16),
                (uint32_t)f32_to_bf16_rne(v0.z) | ((uint32_t)f32_to_bf16_rne(v0.w) << 16));
            const uint2 p1 = make_uint2(
                (uint32_t)f32_to_bf16_rne(v1.x) | ((uint32_t)f32_to_bf16_rne(v1.y) << 16),
                (uint32_t)f32_to_bf16_rne(v1.z) | ((uint32_t)f32_to_bf16_rne(v1.w) << 16));
            *(uint2*)(dst_o + lane * 4)       = p0;
            *(uint2*)(dst_o + 128 + lane * 4) = p1;
        }
        if (lane == 0) {
            *(float2*)(dst + kDcpWireO) = ml_out;
        }
    }

    /* 2. Pair-only handshake. */
    dcp_handshake_pair(partner_flags, my_flags, b, rank, pr, 2u * seq);

    /* 3. Online-softmax combine over self (FP32 local_in) + partner (BF16 my_scratch). */
    for (long idx = b; idx < pairs; idx += nb) {
        const int r    = (int)(idx / heads);
        const int head = (int)(idx % heads);
        const long w_off = idx * kDcpWireFloats;
        const long my_off = ((long)r * tot_heads + (long)dcp_r * heads + head) * kDcpPart;
        const float* self_ptr = local_in + my_off;
        const float* peer_ptr = my_scratch + my_base + w_off;

        const float ms0 = self_ptr[kDcpDim];
        const float ls0 = self_ptr[kDcpDim + 1];
        const float ms1 = peer_ptr[kDcpWireO];
        const float ls1 = peer_ptr[kDcpWireO + 1];

        const bool live0 = isfinite(ms0) && isfinite(ls0) && (ls0 > 0.0f);
        const bool live1 = isfinite(ms1) && isfinite(ls1) && (ls1 > 0.0f);
        const float mx = fmaxf(live0 ? ms0 : -__builtin_inff(),
                               live1 ? ms1 : -__builtin_inff());
        const float w0 = live0 ? exp2f(ms0 - mx) : 0.0f;
        const float w1 = live1 ? exp2f(ms1 - mx) : 0.0f;
        const float den = (live0 ? ls0 * w0 : 0.0f) + (live1 ? ls1 * w1 : 0.0f);
        const float inv = (den > 0.0f && isfinite(den)) ? (1.0f / den) : 0.0f;

        float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (w0 != 0.0f) {
            const float4 a0 = *(const float4*)(self_ptr + lane * 4);
            const float4 a1 = *(const float4*)(self_ptr + 128 + lane * 4);
            acc0[0] += a0.x * w0; acc0[1] += a0.y * w0; acc0[2] += a0.z * w0; acc0[3] += a0.w * w0;
            acc1[0] += a1.x * w0; acc1[1] += a1.y * w0; acc1[2] += a1.z * w0; acc1[3] += a1.w * w0;
        }
        if (w1 != 0.0f) {
            const uint16_t* src_o = (const uint16_t*)peer_ptr;
            const uint2 p0 = *(const uint2*)(src_o + lane * 4);
            const uint2 p1 = *(const uint2*)(src_o + 128 + lane * 4);
            acc0[0] += bf16_bits_to_f32((uint16_t)(p0.x & 0xFFFFu)) * w1;
            acc0[1] += bf16_bits_to_f32((uint16_t)(p0.x >> 16))     * w1;
            acc0[2] += bf16_bits_to_f32((uint16_t)(p0.y & 0xFFFFu)) * w1;
            acc0[3] += bf16_bits_to_f32((uint16_t)(p0.y >> 16))     * w1;
            acc1[0] += bf16_bits_to_f32((uint16_t)(p1.x & 0xFFFFu)) * w1;
            acc1[1] += bf16_bits_to_f32((uint16_t)(p1.x >> 16))     * w1;
            acc1[2] += bf16_bits_to_f32((uint16_t)(p1.y & 0xFFFFu)) * w1;
            acc1[3] += bf16_bits_to_f32((uint16_t)(p1.y >> 16))     * w1;
        }

        uint16_t* dst = out + (long)r * o_r + (long)head * o_h;
        uint16_t b0[4], b1[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            b0[e] = f32_to_bf16_rne(acc0[e] * inv);
            b1[e] = f32_to_bf16_rne(acc1[e] * inv);
        }
        *(uint2*)(dst + lane * 4) = make_uint2(
            (uint32_t)b0[0] | ((uint32_t)b0[1] << 16),
            (uint32_t)b0[2] | ((uint32_t)b0[3] << 16));
        *(uint2*)(dst + 128 + lane * 4) = make_uint2(
            (uint32_t)b1[0] | ((uint32_t)b1[1] << 16),
            (uint32_t)b1[2] | ((uint32_t)b1[3] << 16));
        if (oq) {
            float v0[4] = { bf16_bits_to_f32(b0[0]), bf16_bits_to_f32(b0[1]),
                            bf16_bits_to_f32(b0[2]), bf16_bits_to_f32(b0[3]) };
            float v1[4] = { bf16_bits_to_f32(b1[0]), bf16_bits_to_f32(b1[1]),
                            bf16_bits_to_f32(b1[2]), bf16_bits_to_f32(b1[3]) };
            dcp_emit_had_i8g_head(v0, v1, lane, head,
                                  oq + (long)r * oq_r, os + (long)r * os_r, oq_g);
        }
    }
}

} /* namespace */

extern "C" int r4d_dcp_lse_combine_bf16(const float* const* peers, int world,
                                        uint16_t* out, long o_r, long o_h,
                                        int rows, int heads, hipStream_t stream) {
    if (!peers || !out || world < 1 || world > kMaxWorld || rows < 1 || heads < 1) {
        return -1;
    }
    DcpLseArgs args{};
    for (int p = 0; p < world; ++p) args.peer[p] = peers[p];
    args.out   = out;
    args.o_r   = o_r;
    args.o_h   = o_h;
    args.rows  = rows;
    args.heads = heads;
    args.world = world;
    dim3 grid((unsigned)rows, (unsigned)heads);
    hipLaunchKernelGGL(dcp_lse_combine_kernel, grid, dim3(32), 0, stream, args);
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -1;
}

extern "C" int r4d_dcp_lse_combine_p2p_8rank(
    const long* peer_scratch, const long* peer_flags,
    long my_scratch, long my_flags, long my_seq, long slot16,
    const float* local_in, uint16_t* out, long o_r, long o_h,
    int8_t* oq, float* os, long oq_r, long os_r, int oq_g,
    int rows, int heads, int rank, int nblocks,
    int drain, int acq, int pub, hipStream_t stream) {
    if (!peer_scratch || !peer_flags || !local_in || !out || rows < 1 || heads < 1 ||
        rank < 0 || rank >= 8) {
        return -1;
    }
    if ((oq != nullptr) != (os != nullptr)) return -1;
    if (oq && oq_g != 128 && oq_g != 256) return -1;
    const long pairs = (long)rows * heads;
    const long slot_floats = slot16 * 4;
    if (pairs * kDcpWireFloats > slot_floats) return -2;

    int nb = (pairs < (long)R4D_AR_WIDE_MAX_BLOCKS) ? (int)pairs : R4D_AR_WIDE_MAX_BLOCKS;
    if (nblocks > 0 && nblocks < nb) nb = nblocks;
    if (nb < 1) nb = 1;

    R4DArWidePeers<float, 7> peers{};
    int k = 0;
    for (int r = 0; r < 8; ++r) {
        if (r == rank) continue;
        peers.scratch[k] = (float*)(uintptr_t)peer_scratch[k];
        peers.flags[k]   = (unsigned int*)(uintptr_t)peer_flags[k];
        peers.rank[k]    = r;
        ++k;
    }

    hipLaunchKernelGGL(dcp_lse_combine_p2p_8rank_kernel, dim3((unsigned)nb), dim3(32), 0, stream,
                       peers, (float*)(uintptr_t)my_scratch, (unsigned int*)(uintptr_t)my_flags,
                       (unsigned int*)(uintptr_t)my_seq,
                       local_in, out, o_r, o_h,
                       oq, os, oq_r, os_r, oq_g,
                       rows, heads, slot_floats, rank, drain, acq, pub);
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -1;
}

extern "C" int r4d_dcp_q_gather2_p2p_8rank(
    const long* peer_scratch, const long* peer_flags,
    long my_scratch, long my_flags, long my_seq, long slot16,
    const uint16_t* x, uint16_t* y, long x_r, long y_r, long row,
    int rows, int rank, hipStream_t stream) {
    if (!peer_scratch || !peer_flags || !x || !y || rows < 1 || row < 8 || (row & 7) != 0 ||
        rank < 0 || rank >= 8) return -1;
    const int pr = rank ^ 1;
    int p_idx = -1, k = 0;
    for (int r = 0; r < 8; ++r) {
        if (r == rank) continue;
        if (r == pr) { p_idx = k; break; }
        ++k;
    }
    if (p_idx < 0) return -1;
    const long slot_floats = slot16 * 4;
    if ((long)rows * row > slot_floats * 2L) return -2;
    const long total_u4 = (long)rows * (row / 8);
    int nb = (int)((total_u4 + 31) / 32);
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    if (nb < 1) nb = 1;
    hipLaunchKernelGGL(dcp_q_gather2_p2p_kernel, dim3((unsigned)nb), dim3(32), 0, stream,
                       (float*)(uintptr_t)peer_scratch[p_idx],
                       (unsigned int*)(uintptr_t)peer_flags[p_idx],
                       (float*)(uintptr_t)my_scratch,
                       (unsigned int*)(uintptr_t)my_flags,
                       (unsigned int*)(uintptr_t)my_seq,
                       x, y, x_r, y_r, row, rows, slot_floats, rank, pr);
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -1;
}

extern "C" int r4d_dcp_lse_combine_p2p_2in8(
    const long* peer_scratch, const long* peer_flags,
    long my_scratch, long my_flags, long my_seq, long slot16,
    const float* local_in, uint16_t* out, long o_r, long o_h,
    int8_t* oq, float* os, long oq_r, long os_r, int oq_g,
    int rows, int heads, int rank, hipStream_t stream) {
    if (!peer_scratch || !peer_flags || !local_in || !out || rows < 1 || heads < 1 ||
        rank < 0 || rank >= 8) return -1;
    if ((oq != nullptr) != (os != nullptr)) return -1;
    if (oq && oq_g != 128 && oq_g != 256) return -1;
    const int pr = rank ^ 1;
    int p_idx = -1, k = 0;
    for (int r = 0; r < 8; ++r) {
        if (r == rank) continue;
        if (r == pr) { p_idx = k; break; }
        ++k;
    }
    if (p_idx < 0) return -1;
    const long pairs = (long)rows * heads;
    const long slot_floats = slot16 * 4;
    if (pairs * kDcpWireFloats > slot_floats) return -2;
    int nb = (pairs < (long)R4D_AR_WIDE_MAX_BLOCKS) ? (int)pairs : R4D_AR_WIDE_MAX_BLOCKS;
    if (nb < 1) nb = 1;
    hipLaunchKernelGGL(dcp_lse_combine_p2p_2in8_kernel, dim3((unsigned)nb), dim3(32), 0, stream,
                       (float*)(uintptr_t)peer_scratch[p_idx],
                       (unsigned int*)(uintptr_t)peer_flags[p_idx],
                       (float*)(uintptr_t)my_scratch,
                       (unsigned int*)(uintptr_t)my_flags,
                       (unsigned int*)(uintptr_t)my_seq,
                       local_in, out, o_r, o_h,
                       oq, os, oq_r, os_r, oq_g,
                       rows, heads, slot_floats, rank, pr);
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -1;
}
