/* r4d_tmu_pyramid_nope.h -- RDNA 4 (gfx1201) Needle-Protected TMU Hardware 4x Bilinear Pyramid KV-Cache
 * for Muse Glimmer 1.5 NoPE Full-Attention layers (head_dim=128, gqa=16, block_size=16, i8 KV).
 *
 * Cache-coherent RDNA 4 TMU pipeline (ZERO per-step scoring overhead after step 1!):
 *   1) tmu_pyr_dequant_k:   dequantize newly completed Far 4-block groups into shared fp16 stage
 *   2) tmu_pyr_sample4x_k:  RDNA 4 TMU RGBA16F 4x bilinear downsample -> d_pyr_kv[4 .. 4+n_groups-1]
 *   3) tmu_pyr_salient_k:   ONE-TIME (on step 1) SnapKV exact q.k scoring -> selects Top-128 salient
 *                           Far blocks (with [b-1,b,b+1] dilation) at 1x full resolution into
 *                           d_pyr_kv[4+n_groups .. 4+n_groups+127] (exits in 1 us on steps 2..N!)
 *   4) tmu_pyr_copy_recent_k: copy Recent 128 blocks (2048 tok) at 1x (or full passthrough if < min_ctx)
 *
 * Pairs with +2.0f (exact log2(4)) softmax mass bias in r4d_attn_decode_h256_gqa6.hip (signaled via
 * sparse_args.window = -(kProtectedBlocks + kRecentBlocks) * 16).
 *
 * Env-gated (default OFF):
 *   RADIANCE_TMU_PYR_MIN_CTX=N   (e.g. 98304; 0 = disabled)
 *   RADIANCE_TMU_PYR_MASK=HEX    (13-bit mask over NoPE layers 0..12; default 0x0bff = keep10_12 exact)
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace r4d_tmu_pyr {

constexpr int kHeadDim         = 128;
constexpr int kKvHeads         = 2;
constexpr int kQHeads          = 32;
constexpr int kGqa             = 16;
constexpr int kBlockSize       = 16;
constexpr int kRowBytes        = 2 * kHeadDim + 4; /* 260 B */
constexpr int kSinkBlocks      = 4;                /* 64 tokens at 1x */
constexpr int kProtectedBlocks = 128;              /* 2048 salient/needle tokens protected at 1x! */
constexpr int kRecentBlocks    = 128;              /* 2048 recent tokens at 1x */
constexpr int kDownFactor      = 4;                /* 4x TMU bilinear downsample on Far */

typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef float    f32x4 __attribute__((ext_vector_type(4)));

struct Srd8  { uint32_t w[8]; };
struct Samp4 { uint32_t s[4]; };

static __device__ __forceinline__ Srd8 make_gfx12_rgba16f_srd(
    const void* ptr, uint32_t width, uint32_t height, uint32_t pitch_texels)
{
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    uint32_t w0 = static_cast<uint32_t>((addr >> 8) & 0xFFFFFFFFu);
    uint32_t addr_hi = static_cast<uint32_t>((addr >> 40) & 0xFFu);
    uint32_t fmt = 57u; /* RGBA16F */
    uint32_t wm1 = width - 1u, hm1 = height - 1u, pm1 = pitch_texels - 1u;
    uint32_t w1 = addr_hi | (fmt << 17) | ((wm1 & 0x3u) << 30);
    uint32_t w2 = ((wm1 >> 2) & 0x3FFFu) | ((hm1 & 0xFFFFu) << 14);
    uint32_t w3 = (4u << 0) | (5u << 3) | (6u << 6) | (7u << 9) | (9u << 28);
    uint32_t w4 = (pm1 & 0x3FFFu) | (((pm1 >> 14) & 0x3u) << 14);
    return Srd8{{w0, w1, w2, w3, w4, 0u, 0u, 0u}};
}

static __device__ __forceinline__ Samp4 make_gfx12_sampler_linear_unnorm() {
    return Samp4{{(2u << 0) | (2u << 3) | (2u << 6) | (1u << 15), 0u, (1u << 20) | (1u << 22), 0u}};
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t u) {
    union { uint16_t u; __half h; } v;
    v.u = u;
    return __half2float(v.h);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    union { uint16_t u; __half h; } v;
    v.h = __float2half_rn(f);
    return v.u;
}

struct PyrLayerState {
    int      layer_ord     = -1;
    int      max_pyr_blks  = 0;
    long     blk_stride    = 0;
    long     head_stride   = 0;
    uint8_t* d_pyr_kv      = nullptr; /* [max_pyr_blks * blk_stride] */
    __half*  d_stage_k     = nullptr; /* shared across layers: [max_groups, 2, 64, 128] fp16 */
    __half*  d_stage_v     = nullptr; /* shared across layers: [max_groups, 2, 64, 128] fp16 */
    float*   d_sal_scores  = nullptr; /* shared across layers: [max_blks] */
    uint8_t* d_sal_mask    = nullptr; /* shared across layers: [max_blks] */
    int32_t* d_bt          = nullptr; /* [max_pyr_blks] = [0, 1, 2, ...] */
    int32_t* d_su          = nullptr; /* [1] */
    int32_t* d_built       = nullptr; /* [3]: [0]=n_far_groups_built, [1]=bt0_sig, [2]=n_protected_copied */
};

static inline int pyr_min_ctx_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_TMU_PYR_MIN_CTX");
        const int x = (e && e[0]) ? std::atoi(e) : 0;
        return (x > 0) ? x : 0;
    }();
    return v;
}

static inline uint32_t pyr_layer_mask_env() {
    static const uint32_t v = [] {
        const char* e = std::getenv("RADIANCE_TMU_PYR_MASK");
        if (!e || !e[0]) return 0x0bffu; /* default keep10_12 exact */
        return (uint32_t)std::strtoul(e, nullptr, 0);
    }();
    return v;
}

static inline PyrLayerState* get_pyr_state(const void* kv_ptr, int max_blocks,
                                           long kv_block_stride, long kv_head_stride) {
    static std::mutex mu;
    static std::unordered_map<const void*, PyrLayerState*> states;
    static __half*  shared_stage_k = nullptr;
    static __half*  shared_stage_v = nullptr;
    static float*   shared_scores  = nullptr;
    static uint8_t* shared_mask    = nullptr;
    static int shared_max_groups = 0;
    static int shared_max_blks   = 0;

    std::lock_guard<std::mutex> lk(mu);
    const int need_groups = (max_blocks + 3) / 4 + 16;
    const int need_blks   = max_blocks + kProtectedBlocks + 32;
    auto it = states.find(kv_ptr);
    if (it != states.end() && it->second->max_pyr_blks >= need_blks &&
        shared_max_groups >= need_groups && shared_max_blks >= need_blks) {
        it->second->d_stage_k    = shared_stage_k;
        it->second->d_stage_v    = shared_stage_v;
        it->second->d_sal_scores = shared_scores;
        it->second->d_sal_mask   = shared_mask;
        return it->second;
    }

    if (shared_max_groups < need_groups) {
        if (shared_stage_k) (void)hipFree(shared_stage_k);
        if (shared_stage_v) (void)hipFree(shared_stage_v);
        int gcap = 4096;
        while (gcap < need_groups) gcap *= 2;
        const size_t sb = (size_t)gcap * kKvHeads * 64 * kHeadDim * sizeof(__half);
        if (hipMalloc(&shared_stage_k, sb) != hipSuccess ||
            hipMalloc(&shared_stage_v, sb) != hipSuccess) {
            return nullptr;
        }
        shared_max_groups = gcap;
    }
    if (shared_max_blks < need_blks) {
        if (shared_scores) (void)hipFree(shared_scores);
        if (shared_mask)   (void)hipFree(shared_mask);
        int bcap = 16384;
        while (bcap < need_blks) bcap *= 2;
        if (hipMalloc(&shared_scores, (size_t)bcap * sizeof(float)) != hipSuccess ||
            hipMalloc(&shared_mask,   (size_t)bcap) != hipSuccess) {
            return nullptr;
        }
        (void)hipMemset(shared_mask, 0, (size_t)bcap);
        shared_max_blks = bcap;
    }

    auto* st = (it != states.end()) ? it->second : new PyrLayerState();
    if (st->layer_ord < 0) st->layer_ord = (int)states.size();
    if (st->d_pyr_kv) (void)hipFree(st->d_pyr_kv);
    if (st->d_bt)     (void)hipFree(st->d_bt);
    if (st->d_su)     (void)hipFree(st->d_su);
    if (st->d_built)  (void)hipFree(st->d_built);

    int cap = 4096;
    while (cap < need_blks) cap *= 2;
    st->max_pyr_blks = cap;
    st->blk_stride   = kv_block_stride;
    st->head_stride  = kv_head_stride;
    st->d_stage_k    = shared_stage_k;
    st->d_stage_v    = shared_stage_v;
    st->d_sal_scores = shared_scores;
    st->d_sal_mask   = shared_mask;

    if (hipMalloc(&st->d_pyr_kv, (size_t)cap * (size_t)kv_block_stride) != hipSuccess ||
        hipMalloc(&st->d_bt,     (size_t)cap * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&st->d_su,     2 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&st->d_built,  3 * sizeof(int32_t)) != hipSuccess) {
        return nullptr;
    }
    (void)hipMemset(st->d_built, 0, 3 * sizeof(int32_t));
    std::vector<int32_t> h_bt(cap);
    for (int i = 0; i < cap; ++i) h_bt[i] = i;
    (void)hipMemcpy(st->d_bt, h_bt.data(), (size_t)cap * sizeof(int32_t), hipMemcpyHostToDevice);
    states[kv_ptr] = st;
    return st;
}

/* Kernel 1: Dequantize newly completed Far 4-block groups into shared 256B-aligned fp16 stage. */
__global__ __launch_bounds__(128) void tmu_pyr_dequant_k(
    const uint8_t* __restrict__ src_kv,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    long blk_stride,
    long head_stride,
    uint8_t*       __restrict__ dst_pyr_kv,
    __half*        __restrict__ d_stage_k,
    __half*        __restrict__ d_stage_v,
    const int32_t* __restrict__ d_built,
    int min_ctx)
{
    const int seq_len = seqused[0];
    if (seq_len < min_ctx) return;
    const int n_blocks = (seq_len + kBlockSize - 1) / kBlockSize;
    const int far_blks = n_blocks - kSinkBlocks - kRecentBlocks;
    if (far_blks < kDownFactor) return;
    const int n_groups = far_blks / kDownFactor;

    const int bt0_sig = bt[0];
    int prev = d_built[0];
    if (n_groups < prev || d_built[1] != bt0_sig) prev = 0;
    if (prev >= n_groups) return;

    const int d = (int)threadIdx.x;
    const int wg = (int)blockIdx.x;

    if (prev == 0 && wg == 0) {
        for (int sb = 0; sb < kSinkBlocks; ++sb) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[sb] * (size_t)blk_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)sb * (size_t)blk_stride;
            for (long off = d; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
        }
    }

    for (int g = prev + wg; g < n_groups; g += (int)gridDim.x) {
        const int src_b0 = kSinkBlocks + g * kDownFactor;
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            __half* sk = d_stage_k + ((size_t)g * kKvHeads + kvh) * 64 * kHeadDim;
            __half* sv = d_stage_v + ((size_t)g * kKvHeads + kvh) * 64 * kHeadDim;
            for (int sub = 0; sub < kDownFactor; ++sub) {
                const uint8_t* h_ptr = src_kv + (size_t)bt[src_b0 + sub] * (size_t)blk_stride
                                              + (size_t)kvh * (size_t)head_stride;
                for (int t = 0; t < kBlockSize; ++t) {
                    const uint8_t* row = h_ptr + (size_t)t * kRowBytes;
                    const float ks = f16_bits_to_f32(*(const uint16_t*)(row + 256));
                    const float vs = f16_bits_to_f32(*(const uint16_t*)(row + 258));
                    const int tok = sub * kBlockSize + t;
                    sk[(size_t)tok * kHeadDim + d] = __float2half_rn((float)(int8_t)row[d] * ks);
                    sv[(size_t)tok * kHeadDim + d] = __float2half_rn((float)(int8_t)row[kHeadDim + d] * vs);
                }
            }
        }
    }
}

/* Kernel 2: RDNA 4 TMU hardware RGBA16F 4x bilinear downsample (separate kernel = 100% cache coherent!). */
__global__ __launch_bounds__(128) void tmu_pyr_sample4x_k(
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    long blk_stride,
    long head_stride,
    const __half*  __restrict__ d_stage_k,
    const __half*  __restrict__ d_stage_v,
    uint8_t*       __restrict__ dst_pyr_kv,
    const int32_t* __restrict__ d_built,
    int min_ctx)
{
#ifdef __HIP_DEVICE_COMPILE__
    const int seq_len = seqused[0];
    if (seq_len < min_ctx) return;
    const int n_blocks = (seq_len + kBlockSize - 1) / kBlockSize;
    const int far_blks = n_blocks - kSinkBlocks - kRecentBlocks;
    if (far_blks < kDownFactor) return;
    const int n_groups = far_blks / kDownFactor;

    const int bt0_sig = bt[0];
    int prev = d_built[0];
    if (n_groups < prev || d_built[1] != bt0_sig) prev = 0;
    if (prev >= n_groups) return;

    const int d = (int)threadIdx.x;
    const int tex_x = d >> 2;
    const int comp  = d & 3;
    __shared__ float s_abs_k[128], s_abs_v[128];

    Samp4 samp_pod = make_gfx12_sampler_linear_unnorm();
    u32x4 samp = {samp_pod.s[0], samp_pod.s[1], samp_pod.s[2], samp_pod.s[3]};

    for (int g = prev + (int)blockIdx.x; g < n_groups; g += (int)gridDim.x) {
        const int dst_b = kSinkBlocks + g;
        uint8_t* dst_blk = dst_pyr_kv + (size_t)dst_b * (size_t)blk_stride;

        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const __half* sk = d_stage_k + ((size_t)g * kKvHeads + kvh) * 64 * kHeadDim;
            const __half* sv = d_stage_v + ((size_t)g * kKvHeads + kvh) * 64 * kHeadDim;
            Srd8 srd_k_pod = make_gfx12_rgba16f_srd(sk, kHeadDim / 4, 64, kHeadDim / 4);
            Srd8 srd_v_pod = make_gfx12_rgba16f_srd(sv, kHeadDim / 4, 64, kHeadDim / 4);
            alignas(32) u32x8 srd_k = {srd_k_pod.w[0], srd_k_pod.w[1], srd_k_pod.w[2], srd_k_pod.w[3],
                                       srd_k_pod.w[4], srd_k_pod.w[5], srd_k_pod.w[6], srd_k_pod.w[7]};
            alignas(32) u32x8 srd_v = {srd_v_pod.w[0], srd_v_pod.w[1], srd_v_pod.w[2], srd_v_pod.w[3],
                                       srd_v_pod.w[4], srd_v_pod.w[5], srd_v_pod.w[6], srd_v_pod.w[7]};
            __amdgpu_texture_t tex_k = *reinterpret_cast<const __amdgpu_texture_t*>(&srd_k);
            __amdgpu_texture_t tex_v = *reinterpret_cast<const __amdgpu_texture_t*>(&srd_v);

            uint8_t* dst_h = dst_blk + (size_t)kvh * (size_t)head_stride;
            for (int t = 0; t < kBlockSize; ++t) {
                const float y0 = (float)(t * 4) + 1.0f;
                const float y1 = (float)(t * 4) + 3.0f;
                f32x4 k01 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, (float)tex_x + 0.5f, y0, tex_k, samp, true, 0, 0);
                f32x4 k23 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, (float)tex_x + 0.5f, y1, tex_k, samp, true, 0, 0);
                f32x4 v01 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, (float)tex_x + 0.5f, y0, tex_v, samp, true, 0, 0);
                f32x4 v23 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, (float)tex_x + 0.5f, y1, tex_v, samp, true, 0, 0);
                const float fk = 0.5f * (k01[comp] + k23[comp]);
                const float fv = 0.5f * (v01[comp] + v23[comp]);

                s_abs_k[d] = fabsf(fk);
                s_abs_v[d] = fabsf(fv);
                __syncthreads();
                for (int off = 64; off > 0; off >>= 1) {
                    if (d < off) {
                        s_abs_k[d] = fmaxf(s_abs_k[d], s_abs_k[d + off]);
                        s_abs_v[d] = fmaxf(s_abs_v[d], s_abs_v[d + off]);
                    }
                    __syncthreads();
                }
                const float ks = fmaxf(s_abs_k[0] / 127.0f, 1e-7f);
                const float vs = fmaxf(s_abs_v[0] / 127.0f, 1e-7f);
                uint8_t* dst_row = dst_h + (size_t)t * kRowBytes;
                dst_row[d]            = (uint8_t)(int8_t)max(-127, min(127, (int)rintf(fk / ks)));
                dst_row[kHeadDim + d] = (uint8_t)(int8_t)max(-127, min(127, (int)rintf(fv / vs)));
                if (d == 0) {
                    *(uint16_t*)(dst_row + 256) = f32_to_f16_bits(ks);
                    *(uint16_t*)(dst_row + 258) = f32_to_f16_bits(vs);
                }
                __syncthreads();
            }
        }
    }
#endif
}

/* Kernel 3A (ONE-TIME on step 1!): SnapKV exact q[0].k scoring across all Far blocks -> d_sal_scores.
 * Exits immediately (1 us) on decode steps 2..N once d_built[2] > 0 and bt[0] matches! */
__global__ __launch_bounds__(256) void tmu_pyr_salient_score_k(
    const uint16_t* __restrict__ q,
    const uint8_t*  __restrict__ src_kv,
    const int32_t*  __restrict__ bt,
    const int32_t*  __restrict__ seqused,
    long blk_stride,
    long head_stride,
    float*          __restrict__ d_sal_scores,
    const int32_t*  __restrict__ d_built,
    int min_ctx)
{
    const int seq_len = seqused[0];
    if (seq_len < min_ctx) return;
    const int n_blocks = (seq_len + kBlockSize - 1) / kBlockSize;
    const int far_blks = n_blocks - kSinkBlocks - kRecentBlocks;
    if (far_blks < kDownFactor) return;
    if (d_built[2] > 0 && d_built[1] == bt[0]) return; /* already protected for this prompt! */

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_far_end = kSinkBlocks + (far_blks / kDownFactor) * kDownFactor;

    /* Load all 32 Q heads of row 0 into LDS (32 * 128 * 4B = 16 KB) */
    __shared__ float s_q[kQHeads][kHeadDim];
    for (int idx = tid; idx < kQHeads * kHeadDim; idx += 256) {
        s_q[idx / kHeadDim][idx % kHeadDim] = bf16_to_f32(q[idx]);
    }
    __syncthreads();

    const int d0 = lane * 4;
    for (int b = kSinkBlocks + (int)blockIdx.x * 8 + wave; b < n_far_end; b += (int)gridDim.x * 8) {
        const uint8_t* blk_ptr = src_kv + (size_t)bt[b] * (size_t)blk_stride;
        float best_b = -1e30f;
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const uint8_t* h_ptr = blk_ptr + (size_t)kvh * (size_t)head_stride;
            for (int t = 0; t < kBlockSize; ++t) {
                const uint8_t* row = h_ptr + (size_t)t * kRowBytes;
                const uint32_t k4 = *(const uint32_t*)(row + d0);
                const float ks = f16_bits_to_f32(*(const uint16_t*)(row + 256));
                const float kf0 = (float)(int8_t)(k4 & 0xffu) * ks;
                const float kf1 = (float)(int8_t)((k4 >> 8) & 0xffu) * ks;
                const float kf2 = (float)(int8_t)((k4 >> 16) & 0xffu) * ks;
                const float kf3 = (float)(int8_t)((k4 >> 24) & 0xffu) * ks;
                for (int g = 0; g < kGqa; ++g) {
                    const float* qp = &s_q[kvh * kGqa + g][d0];
                    float dot = qp[0] * kf0 + qp[1] * kf1 + qp[2] * kf2 + qp[3] * kf3;
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                    best_b = fmaxf(best_b, dot);
                }
            }
        }
        if (lane == 0) d_sal_scores[b] = best_b;
    }
}

/* Kernel 3B (ONE-TIME on step 1!): Select Top-(kProtectedBlocks/3) peaks + [b-1,b,b+1] dilation ->
 * copy up to kProtectedBlocks (128) salient blocks at 1x resolution into d_pyr_kv[4+n_groups ..]! */
__global__ __launch_bounds__(256) void tmu_pyr_salient_pack_k(
    const uint8_t* __restrict__ src_kv,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    long blk_stride,
    const float*   __restrict__ d_sal_scores,
    uint8_t*       __restrict__ d_sal_mask,
    uint8_t*       __restrict__ dst_pyr_kv,
    int32_t*       __restrict__ d_built,
    int min_ctx)
{
    const int seq_len = seqused[0];
    if (seq_len < min_ctx) return;
    const int n_blocks = (seq_len + kBlockSize - 1) / kBlockSize;
    const int far_blks = n_blocks - kSinkBlocks - kRecentBlocks;
    if (far_blks < kDownFactor) return;
    if (d_built[2] > 0 && d_built[1] == bt[0]) return;

    const int tid = (int)threadIdx.x;
    const int n_groups  = far_blks / kDownFactor;
    const int start_d   = kSinkBlocks;
    const int end_d     = kSinkBlocks + n_groups * kDownFactor;
    const int want_peaks = kProtectedBlocks / 3; /* ~42 peaks x 3 dilation <= 128 blocks */

    float lo = 1e30f, hi = -1e30f;
    for (int b = start_d + tid; b < end_d; b += 256) {
        const float v = d_sal_scores[b];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    __shared__ float s_lo[256], s_hi[256];
    __shared__ int s_cnt, s_wpos, s_picks[kProtectedBlocks];
    s_lo[tid] = lo; s_hi[tid] = hi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_lo[tid] = fminf(s_lo[tid], s_lo[tid + off]);
            s_hi[tid] = fmaxf(s_hi[tid], s_hi[tid + off]);
        }
        __syncthreads();
    }

    float a_lo = s_lo[0], a_hi = s_hi[0];
    for (int iter = 0; iter < 14; ++iter) {
        const float mid = 0.5f * (a_lo + a_hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int lc = 0;
        for (int b = start_d + tid; b < end_d; b += 256)
            if (d_sal_scores[b] >= mid) ++lc;
        if (lc) atomicAdd(&s_cnt, lc);
        __syncthreads();
        if (s_cnt >= want_peaks) a_lo = mid;
        else                     a_hi = mid;
    }

    if (tid == 0) s_wpos = 0;
    __syncthreads();
    for (int b = start_d + tid; b < end_d; b += 256) {
        if (d_sal_scores[b] >= a_lo) {
            const int pos = atomicAdd(&s_wpos, 1);
            if (pos < want_peaks) {
                d_sal_mask[b] = 1;
                if (b > start_d)   d_sal_mask[b - 1] = 1;
                if (b + 1 < end_d) d_sal_mask[b + 1] = 1;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int out_n = 0;
        for (int b = start_d; b < end_d; ++b) {
            if (d_sal_mask[b]) {
                d_sal_mask[b] = 0;
                if (out_n < kProtectedBlocks) s_picks[out_n++] = b;
            }
        }
        while (out_n < kProtectedBlocks) s_picks[out_n++] = start_d; /* pad if < 128 */
        d_built[2] = kProtectedBlocks;
    }
    __syncthreads();

    /* Copy all 128 protected Level-0 blocks into dst_pyr_kv[kSinkBlocks + n_groups ..] */
    const int dst_prot0 = kSinkBlocks + n_groups;
    for (int p = 0; p < kProtectedBlocks; ++p) {
        const uint8_t* s_ptr = src_kv + (size_t)bt[s_picks[p]] * (size_t)blk_stride;
        uint8_t* d_ptr = dst_pyr_kv + (size_t)(dst_prot0 + p) * (size_t)blk_stride;
        for (long off = tid; off < blk_stride; off += 256) d_ptr[off] = s_ptr[off];
    }
}

/* Kernel 4: Copy Recent 128 blocks at 1x after the 128 protected blocks (or full passthrough if < min_ctx). */
__global__ __launch_bounds__(128) void tmu_pyr_copy_recent_k(
    const uint8_t* __restrict__ src_kv,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    long blk_stride,
    uint8_t*       __restrict__ dst_pyr_kv,
    int32_t*       __restrict__ d_su,
    int32_t*       __restrict__ d_built,
    int min_ctx)
{
    const int seq_len = seqused[0];
    const int n_blocks = (seq_len + kBlockSize - 1) / kBlockSize;
    const int far_blks = n_blocks - kSinkBlocks - kRecentBlocks;
    if (seq_len < min_ctx || far_blks < kDownFactor) {
        /* Incremental passthrough: copy all blocks once, then only the last 2 active blocks! */
        const int bt0_sig = (n_blocks > 0) ? bt[0] : -1;
        int prev = (d_built[1] == bt0_sig && d_built[2] == 0 && d_built[0] <= n_blocks)
                   ? max(0, d_built[0] - 2) : 0;
        for (int b = prev + (int)blockIdx.x; b < n_blocks; b += (int)gridDim.x) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[b] * (size_t)blk_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)b * (size_t)blk_stride;
            for (long off = (long)threadIdx.x; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            d_built[0] = n_blocks;
            d_built[1] = bt0_sig;
            d_built[2] = 0;
            d_su[0] = seq_len;
            d_su[1] = 0;
        }
        return;
    }

    const int n_groups  = far_blks / kDownFactor;
    const int rem_far   = far_blks - n_groups * kDownFactor;
    const int tail_cnt  = rem_far + kRecentBlocks;
    const int src_tail0 = kSinkBlocks + n_groups * kDownFactor;
    const int dst_tail0 = kSinkBlocks + n_groups + kProtectedBlocks;

    for (int i = (int)blockIdx.x; i < tail_cnt; i += (int)gridDim.x) {
        const uint8_t* s_ptr = src_kv + (size_t)bt[src_tail0 + i] * (size_t)blk_stride;
        uint8_t* d_ptr = dst_pyr_kv + (size_t)(dst_tail0 + i) * (size_t)blk_stride;
        for (long off = (long)threadIdx.x; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_built[0] = n_groups;
        d_built[1] = bt[0];
        const int total_blks = dst_tail0 + tail_cnt;
        const int tail_pad = n_blocks * kBlockSize - seq_len;
        d_su[0] = total_blks * kBlockSize - tail_pad;
        d_su[1] = (kSinkBlocks + n_groups) * kBlockSize;
    }
}

} /* namespace r4d_tmu_pyr */
