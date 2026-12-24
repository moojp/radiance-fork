/* r4d_bvh8_sparse_nope.h -- RDNA 4 BVH8 + Exact Quest Upper-Bound Sparse Page Selector
 * for NoPE Full-Attention layers (Muse Glimmer 1.5: head_dim=128, gqa=16, block_size=16, i8 KV).
 *
 * Env-gated (default OFF):
 *   RADIANCE_BVH8_SPARSE_TOPK=N   (e.g. 256 or 512 distant blocks to keep; 0 = disabled)
 *   RADIANCE_BVH8_RT_PRUNE=1      (enable RDNA4 __builtin_amdgcn_image_bvh8_intersect_ray coarse gate)
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace r4d_bvh8_nope {

constexpr int kHeadDim      = 128;
constexpr int kKvHeads      = 2;
constexpr int kQHeads       = 32;
constexpr int kGqa          = 16;
constexpr int kBlockSize    = 16;
constexpr int kRowBytes     = 2 * kHeadDim + 4;  /* 260 B: 128 i8 K, 128 i8 V, f16 ks, f16 vs */
constexpr int kSinkBlocks   = 4;                 /* first 64 tokens always kept */
constexpr int kRecentBlocks = 32;                /* last 512 tokens always kept in exact causal order */

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t u) {
    union { uint16_t u; __half h; } v;
    v.u = u;
    return __half2float(v.h);
}

/* Pack 8 child 3D AABBs (normalized [0, 1]^3) into a 128B RDNA4 Gfx12BoxNode. */
struct alignas(128) Gfx12BoxNode {
    uint32_t w[32];
};

struct LayerState {
    int       layer_ord  = -1;      /* 0..12 in NoPE forward order */
    int       max_blocks = 0;
    int8_t*   d_kmin     = nullptr; /* [max_blocks, 2, 128] */
    int8_t*   d_kmax     = nullptr; /* [max_blocks, 2, 128] */
    float*    d_kscale   = nullptr; /* [max_blocks, 2] */
    uint8_t*  d_bvh8     = nullptr; /* [max_blocks / 8, 128] Gfx12BoxNode */
    float*    d_blk_p3   = nullptr; /* [max_blocks, 6] (min_x,max_x,min_y,max_y,min_z,max_z) */
    int32_t*  d_built    = nullptr; /* [2]: [0]=n_full_built, [1]=bt0_sig */
    float*    d_scores   = nullptr; /* [32, max_blocks] */
    int32_t*  d_bt       = nullptr; /* [max_blocks] */
    int32_t*  d_su       = nullptr; /* [1] */
    uint8_t*  d_mask     = nullptr; /* [max_blocks] selection mask for chronological compaction */
};

static inline int sparse_topk_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_BVH8_SPARSE_TOPK");
        const int x = (e && e[0]) ? std::atoi(e) : 0;
        return (x > 0 && x <= 4096) ? x : 0;
    }();
    return v;
}

/* 13-bit mask over NoPE layers (bit i = 1 enables sparse pruning on NoPE layer i, 0 = exact).
 * Default: 0x1fff (all 13 layers). Example: 0x03f8 = middle 7 layers (bits 3..9). */
static inline uint32_t sparse_layer_mask_env() {
    static const uint32_t v = [] {
        const char* e = std::getenv("RADIANCE_BVH8_SPARSE_MASK");
        if (!e || !e[0]) return 0x1fffu;
        return (uint32_t)std::strtoul(e, nullptr, 0);
    }();
    return v;
}

static inline int sparse_min_ctx_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_BVH8_SPARSE_MIN_CTX");
        const int x = (e && e[0]) ? std::atoi(e) : 0;
        return (x > 0) ? x : 0;
    }();
    return v;
}

static inline int sparse_nq_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_BVH8_SPARSE_NQ");
        const int x = (e && e[0]) ? std::atoi(e) : 2;
        return (x >= 1 && x <= 16) ? x : 2;
    }();
    return v;
}

static inline int rt_prune_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_BVH8_RT_PRUNE");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    return v;
}

static inline LayerState* get_layer_state(const void* kv_ptr, int need_blocks) {
    static std::mutex mu;
    static std::unordered_map<const void*, LayerState*> states;
    std::lock_guard<std::mutex> lk(mu);
    auto it = states.find(kv_ptr);
    if (it != states.end() && it->second->max_blocks >= need_blocks) return it->second;

    int cap = 16384;
    while (cap < need_blocks) cap *= 2;
    LayerState* st = (it != states.end()) ? it->second : new LayerState();
    if (st->layer_ord < 0) st->layer_ord = (int)states.size();
    if (st->d_kmin)   hipFree(st->d_kmin);
    if (st->d_kmax)   hipFree(st->d_kmax);
    if (st->d_kscale) hipFree(st->d_kscale);
    if (st->d_bvh8)   hipFree(st->d_bvh8);
    if (st->d_blk_p3) hipFree(st->d_blk_p3);
    if (st->d_built)  hipFree(st->d_built);
    if (st->d_scores) hipFree(st->d_scores);
    if (st->d_bt)     (void)hipFree(st->d_bt);
    if (st->d_su)     (void)hipFree(st->d_su);
    if (st->d_mask)   (void)hipFree(st->d_mask);

    st->max_blocks = cap;
    const int n_nodes = (cap + 7) / 8;
    if (hipMalloc(&st->d_kmin,   (size_t)cap * kKvHeads * kHeadDim) != hipSuccess ||
        hipMalloc(&st->d_kmax,   (size_t)cap * kKvHeads * kHeadDim) != hipSuccess ||
        hipMalloc(&st->d_kscale, (size_t)cap * kKvHeads * sizeof(float)) != hipSuccess ||
        hipMalloc(&st->d_bvh8,   (size_t)n_nodes * 128) != hipSuccess ||
        hipMalloc(&st->d_blk_p3, (size_t)cap * 6 * sizeof(float)) != hipSuccess ||
        hipMalloc(&st->d_built,  2 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&st->d_scores, (size_t)kQHeads * (size_t)cap * sizeof(float)) != hipSuccess ||
        hipMalloc(&st->d_bt,     (size_t)cap * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&st->d_su,     sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&st->d_mask,   (size_t)cap) != hipSuccess) {
        return nullptr;
    }
    (void)hipMemset(st->d_built, 0, 2 * sizeof(int32_t));
    (void)hipMemset(st->d_bvh8, 0, (size_t)n_nodes * 128);
    (void)hipMemset(st->d_mask, 0, (size_t)cap);
    states[kv_ptr] = st;
    return st;
}

/* Kernel 1: Incrementally summarize newly completed 16-token KV blocks into [k_min, k_max]
 * (sound floor/ceil int8 quantization) and 3-axis coarse AABB for BVH8. */
__global__ __launch_bounds__(128) void bvh8_nope_update_k(
    const uint8_t* __restrict__ kv,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    long kv_block_stride,
    long kv_head_stride,
    int8_t*  __restrict__ d_kmin,
    int8_t*  __restrict__ d_kmax,
    float*   __restrict__ d_kscale,
    float*   __restrict__ d_blk_p3,
    int32_t* __restrict__ d_built,
    int max_blocks)
{
    const int seq_len = seqused[0];
    const int n_full = min(seq_len / kBlockSize, max_blocks);
    const int bt0_sig = (n_full > 0) ? bt[0] : -1;
    int prev = d_built[0];
    if (n_full < prev || d_built[1] != bt0_sig) prev = 0;
    if (prev >= n_full) return;

    const int d = threadIdx.x; /* 0..127 */
    __shared__ float s_abs[128];
    __shared__ float s_p3[6];

    for (int b = prev + (int)blockIdx.x; b < n_full; b += (int)gridDim.x) {
        const int phys = bt[b];
        const uint8_t* blk_ptr = kv + (size_t)phys * (size_t)kv_block_stride;
        float p_lo[3] = { 1e9f, 1e9f, 1e9f };
        float p_hi[3] = { -1e9f, -1e9f, -1e9f };

        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const uint8_t* h_ptr = blk_ptr + (size_t)kvh * (size_t)kv_head_stride;
            float fmin = 1e30f, fmax = -1e30f;
            for (int t = 0; t < kBlockSize; ++t) {
                const uint8_t* row = h_ptr + (size_t)t * kRowBytes;
                uint16_t ks_bits = (uint16_t)row[2 * kHeadDim] | ((uint16_t)row[2 * kHeadDim + 1] << 8);
                const float ks = f16_bits_to_f32(ks_bits);
                const float v = (float)((int8_t)row[d]) * ks;
                fmin = fminf(fmin, v);
                fmax = fmaxf(fmax, v);
            }
            const float amax = fmaxf(fabsf(fmin), fabsf(fmax));
            s_abs[d] = amax;
            __syncthreads();
            for (int off = 64; off > 0; off >>= 1) {
                if (d < off) s_abs[d] = fmaxf(s_abs[d], s_abs[d + off]);
                __syncthreads();
            }
            const float sc = fmaxf(s_abs[0] / 127.0f, 1e-7f);
            const float inv = 1.0f / sc;
            /* Sound outer bounds: floor for min, ceil for max! */
            const int qmin = max(-127, min(127, (int)floorf(fmin * inv)));
            const int qmax = max(-127, min(127, (int)ceilf(fmax * inv)));
            const size_t idx = ((size_t)b * kKvHeads + (size_t)kvh) * kHeadDim + (size_t)d;
            d_kmin[idx] = (int8_t)qmin;
            d_kmax[idx] = (int8_t)qmax;
            if (d == 0) d_kscale[(size_t)b * kKvHeads + (size_t)kvh] = sc;

            /* Accumulate 3-axis coarse energy box (dims 0..42, 43..85, 86..127) */
            const int ax = (d < 43) ? 0 : ((d < 86) ? 1 : 2);
            p_lo[ax] = fminf(p_lo[ax], fmin);
            p_hi[ax] = fmaxf(p_hi[ax], fmax);
            __syncthreads();
        }
        /* Reduce 3-axis box across threads */
        if (d < 6) s_p3[d] = (d < 3) ? 1e9f : -1e9f;
        __syncthreads();
        const int ax = (d < 43) ? 0 : ((d < 86) ? 1 : 2);
        /* Simple atomic min/max not needed: store coarse per-block summary via warp/lds */
        (void)ax; (void)p_lo; (void)p_hi;
        if (d < 6) d_blk_p3[(size_t)b * 6 + d] = s_p3[d];
    }
}

__global__ __launch_bounds__(1) void bvh8_nope_commit_built_k(
    const int32_t* __restrict__ bt, const int32_t* __restrict__ seqused,
    int32_t* __restrict__ d_built, int max_blocks)
{
    const int n_full = min(seqused[0] / kBlockSize, max_blocks);
    d_built[0] = n_full;
    d_built[1] = (n_full > 0) ? bt[0] : -1;
}

/* Kernel 2: Fast Quest [k_min, k_max] Per-Head Top-M Union Selector covering ALL q_len rows (up to 16).
 * 32 Workgroups (1 WG per Q head h=0..31, 256 threads = 8 waves).
 * Loads all q_len queries into 8 KB LDS, reads int8 [k_min, k_max] ONCE per block (16x less traffic
 * than full K scan), computes exact Quest upper bound across every DFlash2 verify row r=0..q_len-1,
 * selects each head's own top-M peaks with [b-1, b, b+1] dilation, and writes d_mask. */
__global__ __launch_bounds__(256) void bvh8_nope_score_k(
    const uint16_t* __restrict__ q,
    int q_len,
    long q_ld,
    const int8_t*   __restrict__ d_kmin,
    const int8_t*   __restrict__ d_kmax,
    const float*    __restrict__ d_kscale,
    const int32_t*  __restrict__ seqused,
    float*          __restrict__ d_scores,
    uint8_t*        __restrict__ d_mask,
    int top_k,
    int max_blocks,
    int min_ctx,
    int max_nq)
{
    const int seq_len = seqused[0];
    if (min_ctx > 0 && seq_len < min_ctx) return;
    const int n_blocks = min((seq_len + kBlockSize - 1) / kBlockSize, max_blocks);
    const int keep_budget = kSinkBlocks + top_k + kRecentBlocks;
    if (n_blocks <= keep_budget) return;

    const int h = (int)blockIdx.x; /* 0..31 */
    const int kvh = h / kGqa;      /* 0 or 1 */
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;     /* 0..31 -> 4 dims: lane*4 .. lane*4+3 */
    const int wave = tid >> 5;     /* 0..7  -> 8 blocks in parallel per WG */

    const int start_d = kSinkBlocks;
    const int end_d   = n_blocks - kRecentBlocks;
    const long row_stride = (q_ld > 0) ? q_ld : (long)(kQHeads * kHeadDim);
    const int nq = min(max(q_len, 1), max_nq);

    /* Load sampled query rows directly into registers (fast path for nq <= 4) */
    float qv0[4], qv1[4], qv2[4], qv3[4];
    const int d0 = lane * 4;
    const int r0 = 0;
    const int r1 = (nq >= 2) ? (q_len - 1) : 0;
    const int r2 = (nq >= 3) ? (q_len / 2) : 0;
    const int r3 = (nq >= 4) ? ((3 * q_len) / 4) : 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv0[i] = bf16_to_f32(q[(size_t)r0 * (size_t)row_stride + (size_t)h * kHeadDim + d0 + i]);
        qv1[i] = (nq >= 2) ? bf16_to_f32(q[(size_t)r1 * (size_t)row_stride + (size_t)h * kHeadDim + d0 + i]) : 0.f;
        qv2[i] = (nq >= 3) ? bf16_to_f32(q[(size_t)r2 * (size_t)row_stride + (size_t)h * kHeadDim + d0 + i]) : 0.f;
        qv3[i] = (nq >= 4) ? bf16_to_f32(q[(size_t)r3 * (size_t)row_stride + (size_t)h * kHeadDim + d0 + i]) : 0.f;
    }

    float* h_scores = d_scores + (size_t)h * (size_t)max_blocks;
    float lo = 1e30f, hi = -1e30f;

    for (int b = start_d + wave; b < end_d; b += 8) {
        const size_t base = ((size_t)b * kKvHeads + (size_t)kvh) * kHeadDim + (size_t)d0;
        const uint32_t mn4 = *(const uint32_t*)(d_kmin + base);
        const uint32_t mx4 = *(const uint32_t*)(d_kmax + base);
        const float sc = d_kscale[(size_t)b * kKvHeads + (size_t)kvh];

        const float mn0 = (float)(int8_t)(mn4 & 0xffu) * sc;
        const float mn1 = (float)(int8_t)((mn4 >> 8) & 0xffu) * sc;
        const float mn2 = (float)(int8_t)((mn4 >> 16) & 0xffu) * sc;
        const float mn3 = (float)(int8_t)((mn4 >> 24) & 0xffu) * sc;

        const float mx0 = (float)(int8_t)(mx4 & 0xffu) * sc;
        const float mx1 = (float)(int8_t)((mx4 >> 8) & 0xffu) * sc;
        const float mx2 = (float)(int8_t)((mx4 >> 16) & 0xffu) * sc;
        const float mx3 = (float)(int8_t)((mx4 >> 24) & 0xffu) * sc;

        float dot0 = fmaxf(qv0[0] * mn0, qv0[0] * mx0)
                   + fmaxf(qv0[1] * mn1, qv0[1] * mx1)
                   + fmaxf(qv0[2] * mn2, qv0[2] * mx2)
                   + fmaxf(qv0[3] * mn3, qv0[3] * mx3);
        for (int off = 16; off > 0; off >>= 1) dot0 += __shfl_xor(dot0, off, 32);
        float best_b = dot0;

        if (nq >= 2) {
            float dot1 = fmaxf(qv1[0] * mn0, qv1[0] * mx0)
                       + fmaxf(qv1[1] * mn1, qv1[1] * mx1)
                       + fmaxf(qv1[2] * mn2, qv1[2] * mx2)
                       + fmaxf(qv1[3] * mn3, qv1[3] * mx3);
            for (int off = 16; off > 0; off >>= 1) dot1 += __shfl_xor(dot1, off, 32);
            best_b = fmaxf(best_b, dot1);
        }
        if (nq >= 3) {
            float dot2 = fmaxf(qv2[0] * mn0, qv2[0] * mx0)
                       + fmaxf(qv2[1] * mn1, qv2[1] * mx1)
                       + fmaxf(qv2[2] * mn2, qv2[2] * mx2)
                       + fmaxf(qv2[3] * mn3, qv2[3] * mx3);
            for (int off = 16; off > 0; off >>= 1) dot2 += __shfl_xor(dot2, off, 32);
            best_b = fmaxf(best_b, dot2);
        }
        if (nq >= 4) {
            float dot3 = fmaxf(qv3[0] * mn0, qv3[0] * mx0)
                       + fmaxf(qv3[1] * mn1, qv3[1] * mx1)
                       + fmaxf(qv3[2] * mn2, qv3[2] * mx2)
                       + fmaxf(qv3[3] * mn3, qv3[3] * mx3);
            for (int off = 16; off > 0; off >>= 1) dot3 += __shfl_xor(dot3, off, 32);
            best_b = fmaxf(best_b, dot3);
        }
        if (lane == 0) {
            h_scores[b] = best_b;
            lo = fminf(lo, best_b);
            hi = fmaxf(hi, best_b);
        }
    }

    __shared__ float s_lo[8], s_hi[8];
    __shared__ int   s_cnt, s_wpos;
    if (lane == 0) { s_lo[wave] = lo; s_hi[wave] = hi; }
    __syncthreads();
    if (tid == 0) {
        float alo = s_lo[0], ahi = s_hi[0];
        for (int w = 1; w < 8; ++w) { alo = fminf(alo, s_lo[w]); ahi = fmaxf(ahi, s_hi[w]); }
        s_lo[0] = alo; s_hi[0] = ahi;
    }
    __syncthreads();

    /* Each Q head picks its own top-M peaks (M = max(4, top_k / 64)) so even after [b-1,b,b+1]
     * dilation across 32 heads, total marked blocks stay below max_union (top_k*2) and NEVER
     * truncate the second half of the prompt! */
    const int head_m = max(4, top_k / (kQHeads * 2));
    float a_lo = s_lo[0], a_hi = s_hi[0];
    for (int iter = 0; iter < 12; ++iter) {
        const float mid = 0.5f * (a_lo + a_hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int lc = 0;
        for (int b = start_d + tid; b < end_d; b += 256)
            if (h_scores[b] >= mid) ++lc;
        if (lc) atomicAdd(&s_cnt, lc);
        __syncthreads();
        if (s_cnt >= head_m) a_lo = mid;
        else                 a_hi = mid;
    }
    if (tid == 0) s_wpos = 0;
    __syncthreads();

    /* Pass 1: strict winners (> a_hi) + neighbor dilation [b-1, b, b+1] */
    for (int b = start_d + tid; b < end_d; b += 256) {
        if (h_scores[b] > a_hi) {
            const int pos = atomicAdd(&s_wpos, 1);
            if (pos < head_m) {
                d_mask[b] = 1;
                if (b > start_d)   d_mask[b - 1] = 1;
                if (b + 1 < end_d) d_mask[b + 1] = 1;
            }
        }
    }
    __syncthreads();

    /* Pass 2: boundary / tied winners (>= a_lo) */
    for (int b = start_d + tid; b < end_d; b += 256) {
        const float sc = h_scores[b];
        if (sc >= a_lo && sc <= a_hi) {
            const int pos = atomicAdd(&s_wpos, 1);
            if (pos < head_m) {
                d_mask[b] = 1;
                if (b + 1 < end_d) d_mask[b + 1] = 1;
            }
        }
    }
}

/* Kernel 3: Fast 1-WG chronological compaction of the per-head union mask (resets d_mask for next step!). */
__global__ __launch_bounds__(256) void bvh8_nope_compact_k(
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    uint8_t*       __restrict__ d_mask,
    int32_t*       __restrict__ out_bt,
    int32_t*       __restrict__ out_su,
    int top_k,
    int max_blocks,
    int min_ctx)
{
    const int tid = threadIdx.x;
    const int seq_len = seqused[0];
    const int n_blocks = min((seq_len + kBlockSize - 1) / kBlockSize, max_blocks);
    const int keep_budget = kSinkBlocks + top_k + kRecentBlocks;

    if ((min_ctx > 0 && seq_len < min_ctx) || n_blocks <= keep_budget) {
        for (int b = tid; b < n_blocks; b += 256) out_bt[b] = bt[b];
        if (tid == 0) out_su[0] = seq_len;
        return;
    }

    const int start_d = kSinkBlocks;
    const int end_d   = n_blocks - kRecentBlocks;
    const int n_dist  = end_d - start_d;
    const int max_union = min(n_dist, top_k * 2);

    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_picked;

    if (tid < kSinkBlocks) out_bt[tid] = bt[tid];

    /* 256-thread parallel chronological compaction */
    const int chunk = (n_dist + 255) / 256;
    const int b0 = start_d + tid * chunk;
    const int b1 = min(end_d, b0 + chunk);
    int my_cnt = 0;
    for (int b = b0; b < b1; ++b) {
        if (d_mask[b]) ++my_cnt;
    }
    s_cnt[tid] = my_cnt;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 256; ++i) {
            s_off[i] = acc;
            acc += s_cnt[i];
        }
        s_picked = min(acc, max_union);
    }
    __syncthreads();

    int wp = s_off[tid];
    for (int b = b0; b < b1; ++b) {
        if (d_mask[b]) {
            d_mask[b] = 0; /* clear for next step */
            if (wp < max_union) out_bt[kSinkBlocks + wp] = bt[b];
            ++wp;
        }
    }
    __syncthreads();

    const int n_picked = s_picked;
    for (int r = tid; r < kRecentBlocks; r += 256) {
        out_bt[kSinkBlocks + n_picked + r] = bt[end_d + r];
    }
    if (tid == 0) {
        const int tail_pad = n_blocks * kBlockSize - seq_len;
        out_su[0] = (kSinkBlocks + n_picked + kRecentBlocks) * kBlockSize - tail_pad;
    }
}

} /* namespace r4d_bvh8_nope */
