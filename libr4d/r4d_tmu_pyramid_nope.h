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
constexpr int kDownFactor      = 4;                /* default single-level 4x downsample (mip=0) */
constexpr int kNear2xSrcBlks   = 1024;             /* 16,384 tokens at 2x (+1.0f) */
constexpr int kMid4xSrcBlks    = 3072;             /* 49,152 tokens at 4x (+2.0f); >64K at 8x (+3.0f) */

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
    int      score_stride  = 0;
    long     blk_stride    = 0;
    long     head_stride   = 0;
    uint8_t* d_pyr_kv      = nullptr; /* [max_pyr_blks * blk_stride] */
    __half*  d_stage_k     = nullptr; /* shared across layers: [max_groups, 2, 64, 128] fp16 */
    __half*  d_stage_v     = nullptr; /* shared across layers: [max_groups, 2, 64, 128] fp16 */
    float*   d_sal_scores  = nullptr; /* shared across layers: [kQHeads * score_stride] */
    uint8_t* d_sal_mask    = nullptr; /* shared across layers: [max_blks] */
    int32_t* d_bt          = nullptr; /* [max_pyr_blks] = [0, 1, 2, ...] */
    int32_t* d_su          = nullptr; /* [4]: [0]=total_tokens, [1]=end_8x, [2]=end_4x, [3]=end_2x */
    int32_t* d_built       = nullptr; /* [10]: [0]=n_g8/n_blocks, [1]=bt0_sig, [2]=n_protected, [3]=last_seq_len, [4]=mode(0=pass,1=pyr), [5]=stage_blks(=score_stride), [6]=head_stride, [7]=n_g4, [8]=n_g2, [9]=mip_en */
};

static inline int pyr_mip_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_TMU_PYR_MIP");
        if (!e || !e[0]) return 1; /* default ON: 3-level 8x/4x/2x mipmap */
        return (std::atoi(e) != 0) ? 1 : 0;
    }();
    return v;
}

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
                                           long kv_block_stride, long kv_head_stride,
                                           int min_ctx) {
    static std::mutex mu;
    static std::unordered_map<const void*, PyrLayerState*> states;
    static std::vector<void*> retired_ptrs; /* keep superseded allocations alive for recorded passes */
    static __half*  shared_stage_k = nullptr;
    static __half*  shared_stage_v = nullptr;
    static float*   shared_scores  = nullptr;
    static uint8_t* shared_mask    = nullptr;
    static int shared_max_blks   = 0;

    std::lock_guard<std::mutex> lk(mu);
    constexpr int kInitSrcBlks = 16384; /* 262,144 tokens: allocate once so recorded passes never see realloc */
    const int eff_src_blks     = (max_blocks > kInitSrcBlks) ? max_blocks : kInitSrcBlks;
    const int need_groups      = (eff_src_blks + kDownFactor - 1) / kDownFactor + 16;
    const int need_src_blks    = eff_src_blks + 32;
    const int passthrough_blks = (min_ctx > 0) ? ((min_ctx + kBlockSize - 1) / kBlockSize + 32) : 0;
    const int compressed_blks  = need_groups + kSinkBlocks + kProtectedBlocks + kRecentBlocks + 32;
    const int need_blks        = (passthrough_blks > compressed_blks) ? passthrough_blks : compressed_blks;

    auto it = states.find(kv_ptr);
    if (it != states.end() && it->second->max_pyr_blks >= need_blks &&
        shared_max_blks >= need_src_blks) {
        it->second->d_stage_k    = shared_stage_k;
        it->second->d_stage_v    = shared_stage_v;
        it->second->d_sal_scores = shared_scores;
        it->second->d_sal_mask   = shared_mask;
        if (it->second->score_stride != shared_max_blks) {
            (void)hipMemcpy(it->second->d_built + 5, &shared_max_blks, sizeof(int32_t), hipMemcpyHostToDevice);
            it->second->score_stride = shared_max_blks;
        }
        return it->second;
    }

    if (shared_max_blks < need_src_blks) {
        __half*  new_sk = nullptr;
        __half*  new_sv = nullptr;
        float*   new_sc = nullptr;
        uint8_t* new_mk = nullptr;
        const size_t sb = (size_t)need_src_blks * kKvHeads * kBlockSize * kHeadDim * sizeof(__half);
        if (hipMalloc(&new_sk, sb) != hipSuccess ||
            hipMalloc(&new_sv, sb) != hipSuccess ||
            hipMalloc(&new_sc, (size_t)kQHeads * (size_t)need_src_blks * sizeof(float)) != hipSuccess ||
            hipMalloc(&new_mk, (size_t)need_src_blks) != hipSuccess) {
            if (new_sk) (void)hipFree(new_sk);
            if (new_sv) (void)hipFree(new_sv);
            if (new_sc) (void)hipFree(new_sc);
            if (new_mk) (void)hipFree(new_mk);
            return nullptr;
        }
        (void)hipMemset(new_mk, 0, (size_t)need_src_blks);
        if (shared_stage_k) retired_ptrs.push_back(shared_stage_k);
        if (shared_stage_v) retired_ptrs.push_back(shared_stage_v);
        if (shared_scores)  retired_ptrs.push_back(shared_scores);
        if (shared_mask)    retired_ptrs.push_back(shared_mask);
        shared_stage_k  = new_sk;
        shared_stage_v  = new_sv;
        shared_scores   = new_sc;
        shared_mask     = new_mk;
        shared_max_blks = need_src_blks;
    }

    auto* st = (it != states.end()) ? it->second : new PyrLayerState();
    if (st->layer_ord < 0) st->layer_ord = (int)states.size();

    const int cap = need_blks;
    uint8_t* new_pyr_kv = nullptr;
    int32_t* new_bt     = nullptr;
    int32_t* new_su     = nullptr;
    int32_t* new_built  = nullptr;

    if (hipMalloc(&new_pyr_kv, (size_t)cap * (size_t)kv_block_stride) != hipSuccess ||
        hipMalloc(&new_bt,     (size_t)cap * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&new_su,     4 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&new_built,  10 * sizeof(int32_t)) != hipSuccess) {
        if (new_pyr_kv) (void)hipFree(new_pyr_kv);
        if (new_bt)     (void)hipFree(new_bt);
        if (new_su)     (void)hipFree(new_su);
        if (new_built)  (void)hipFree(new_built);
        return nullptr;
    }
    if (st->d_pyr_kv) retired_ptrs.push_back(st->d_pyr_kv);
    if (st->d_bt)     retired_ptrs.push_back(st->d_bt);
    if (st->d_su)     retired_ptrs.push_back(st->d_su);
    if (st->d_built)  retired_ptrs.push_back(st->d_built);

    st->max_pyr_blks = cap;
    st->blk_stride   = kv_block_stride;
    st->head_stride  = kv_head_stride;
    st->d_pyr_kv     = new_pyr_kv;
    st->d_bt         = new_bt;
    st->d_su         = new_su;
    st->d_built      = new_built;
    st->d_stage_k    = shared_stage_k;
    st->d_stage_v    = shared_stage_v;
    st->d_sal_scores = shared_scores;
    st->d_sal_mask   = shared_mask;

    int32_t h_built[10] = {0, 0, 0, 0, 0, shared_max_blks, (int32_t)kv_head_stride, 0, 0, pyr_mip_env()};
    (void)hipMemcpy(st->d_built, h_built, sizeof(h_built), hipMemcpyHostToDevice);
    st->score_stride = shared_max_blks;
    std::vector<int32_t> h_bt(cap);
    for (int i = 0; i < cap; ++i) h_bt[i] = i;
    (void)hipMemcpy(st->d_bt, h_bt.data(), (size_t)cap * sizeof(int32_t), hipMemcpyHostToDevice);
    states[kv_ptr] = st;
    return st;
}

__device__ __forceinline__ void compute_mip_counts(
    int far_blks, const int32_t* d_built, bool was_pyr, int mip_en,
    int& n_g8, int& n_g4, int& n_g2,
    int& prev_g8, int& prev_g4, int& prev_g2)
{
    if (!mip_en) {
        n_g8 = 0; n_g4 = far_blks / 4; n_g2 = 0;
        const bool reuse = was_pyr && d_built[0] == 0 && d_built[8] == 0 && d_built[7] <= n_g4;
        prev_g8 = 0; prev_g4 = reuse ? d_built[7] : 0; prev_g2 = 0;
        return;
    }
    if (was_pyr) {
        const int pg8 = d_built[0], pg4 = d_built[7], pg2 = d_built[8];
        const int used_84 = pg8 * 8 + pg4 * 4;
        if (pg8 >= 0 && pg4 >= 0 && pg2 >= 0 && used_84 <= far_blks) {
            const int cur_g2 = (far_blks - used_84) / 2;
            if (cur_g2 >= pg2) {
                n_g8 = pg8; n_g4 = pg4; n_g2 = cur_g2;
                prev_g8 = pg8; prev_g4 = pg4; prev_g2 = pg2;
                return;
            }
        }
    }
    const int src_8x = max(0, far_blks - kMid4xSrcBlks - kNear2xSrcBlks);
    n_g8 = src_8x / 8;
    const int rem8 = far_blks - n_g8 * 8;
    const int src_4x = max(0, rem8 - kNear2xSrcBlks);
    n_g4 = src_4x / 4;
    n_g2 = (rem8 - n_g4 * 4) / 2;
    prev_g8 = 0; prev_g4 = 0; prev_g2 = 0;
}

/* Kernel 1: Dequantize newly completed Far source blocks into shared fp16 stage. */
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
    if (far_blks < 2) return;

    const int bt0_sig = bt[0];
    const bool was_pyr = (d_built[4] == 1 && d_built[1] == bt0_sig);
    int n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2;
    compute_mip_counts(far_blks, d_built, was_pyr, d_built[9], n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2);
    const int stage_blks = d_built[5];
    if (stage_blks <= 0) return;

    const int src_start = prev_g8 * 8 + prev_g4 * 4 + prev_g2 * 2;
    const int src_end   = n_g8 * 8 + n_g4 * 4 + n_g2 * 2;
    if (src_start >= src_end) return;

    const int d = (int)threadIdx.x;
    const int wg = (int)blockIdx.x;

    if (src_start == 0 && wg == 0) {
        for (int sb = 0; sb < kSinkBlocks; ++sb) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[sb] * (size_t)blk_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)sb * (size_t)blk_stride;
            for (long off = d; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
        }
    }

    for (int off_blk = src_start + wg; off_blk < src_end; off_blk += (int)gridDim.x) {
        const uint8_t* blk_ptr = src_kv + (size_t)bt[kSinkBlocks + off_blk] * (size_t)blk_stride;
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            __half* sk = d_stage_k + ((size_t)kvh * (size_t)stage_blks + (size_t)off_blk) * kBlockSize * kHeadDim;
            __half* sv = d_stage_v + ((size_t)kvh * (size_t)stage_blks + (size_t)off_blk) * kBlockSize * kHeadDim;
            const uint8_t* h_ptr = blk_ptr + (size_t)kvh * (size_t)head_stride;
            for (int t = 0; t < kBlockSize; ++t) {
                const uint8_t* row = h_ptr + (size_t)t * kRowBytes;
                const float ks = f16_bits_to_f32(*(const uint16_t*)(row + 256));
                const float vs = f16_bits_to_f32(*(const uint16_t*)(row + 258));
                sk[(size_t)t * kHeadDim + d] = __float2half_rn((float)(int8_t)row[d] * ks);
                sv[(size_t)t * kHeadDim + d] = __float2half_rn((float)(int8_t)row[kHeadDim + d] * vs);
            }
        }
    }
}

/* Kernel 2: RDNA 4 TMU hardware RGBA16F 8x/4x/2x bilinear downsample (1 wave32, zero LDS/barriers!). */
__global__ __launch_bounds__(32) void tmu_pyr_sample4x_k(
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
    if (far_blks < 2) return;

    const int bt0_sig = bt[0];
    const bool was_pyr = (d_built[4] == 1 && d_built[1] == bt0_sig);
    int n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2;
    compute_mip_counts(far_blks, d_built, was_pyr, d_built[9], n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2);
    const int stage_blks = d_built[5];
    if (stage_blks <= 0) return;

    const int todo_8 = n_g8 - prev_g8;
    const int todo_4 = n_g4 - prev_g4;
    const int todo_2 = n_g2 - prev_g2;
    const int total_todo = todo_8 + todo_4 + todo_2;
    if (total_todo <= 0) return;

    const int tx = (int)threadIdx.x; /* 0..31: each lane owns one RGBA16F texel (4 dims) */
    Samp4 samp_pod = make_gfx12_sampler_linear_unnorm();
    u32x4 samp = {samp_pod.s[0], samp_pod.s[1], samp_pod.s[2], samp_pod.s[3]};

    for (int idx = (int)blockIdx.x; idx < total_todo; idx += (int)gridDim.x) {
        int factor, dst_b, off_blk;
        if (idx < todo_8) {
            const int g = prev_g8 + idx;
            factor  = 8;
            dst_b   = kSinkBlocks + g;
            off_blk = g * 8;
        } else if (idx < todo_8 + todo_4) {
            const int g = prev_g4 + (idx - todo_8);
            factor  = 4;
            dst_b   = kSinkBlocks + n_g8 + g;
            off_blk = n_g8 * 8 + g * 4;
        } else {
            const int g = prev_g2 + (idx - todo_8 - todo_4);
            factor  = 2;
            dst_b   = kSinkBlocks + n_g8 + n_g4 + g;
            off_blk = n_g8 * 8 + n_g4 * 4 + g * 2;
        }
        uint8_t* dst_blk = dst_pyr_kv + (size_t)dst_b * (size_t)blk_stride;
        const uint32_t tex_h = (uint32_t)(factor * kBlockSize);

        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const __half* sk = d_stage_k + ((size_t)kvh * (size_t)stage_blks + (size_t)off_blk) * kBlockSize * kHeadDim;
            const __half* sv = d_stage_v + ((size_t)kvh * (size_t)stage_blks + (size_t)off_blk) * kBlockSize * kHeadDim;
            Srd8 srd_k_pod = make_gfx12_rgba16f_srd(sk, kHeadDim / 4, tex_h, kHeadDim / 4);
            Srd8 srd_v_pod = make_gfx12_rgba16f_srd(sv, kHeadDim / 4, tex_h, kHeadDim / 4);
            alignas(32) u32x8 srd_k = {srd_k_pod.w[0], srd_k_pod.w[1], srd_k_pod.w[2], srd_k_pod.w[3],
                                       srd_k_pod.w[4], srd_k_pod.w[5], srd_k_pod.w[6], srd_k_pod.w[7]};
            alignas(32) u32x8 srd_v = {srd_v_pod.w[0], srd_v_pod.w[1], srd_v_pod.w[2], srd_v_pod.w[3],
                                       srd_v_pod.w[4], srd_v_pod.w[5], srd_v_pod.w[6], srd_v_pod.w[7]};
            __amdgpu_texture_t tex_k = *reinterpret_cast<const __amdgpu_texture_t*>(&srd_k);
            __amdgpu_texture_t tex_v = *reinterpret_cast<const __amdgpu_texture_t*>(&srd_v);

            uint8_t* dst_h = dst_blk + (size_t)kvh * (size_t)head_stride;
            for (int t = 0; t < kBlockSize; ++t) {
                f32x4 ksum, vsum;
                const float fx = (float)tx + 0.5f;
                if (factor == 2) {
                    const float y0 = (float)(t * 2) + 1.0f;
                    ksum = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, y0, tex_k, samp, true, 0, 0);
                    vsum = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, y0, tex_v, samp, true, 0, 0);
                } else if (factor == 4) {
                    const float y0 = (float)(t * 4) + 1.0f;
                    const float y1 = (float)(t * 4) + 3.0f;
                    f32x4 k01 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, y0, tex_k, samp, true, 0, 0);
                    f32x4 k23 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, y1, tex_k, samp, true, 0, 0);
                    f32x4 v01 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, y0, tex_v, samp, true, 0, 0);
                    f32x4 v23 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, y1, tex_v, samp, true, 0, 0);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ksum[c] = 0.5f * (k01[c] + k23[c]);
                        vsum[c] = 0.5f * (v01[c] + v23[c]);
                    }
                } else {
                    const float yb = (float)(t * 8);
                    f32x4 k01 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 1.0f, tex_k, samp, true, 0, 0);
                    f32x4 k23 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 3.0f, tex_k, samp, true, 0, 0);
                    f32x4 k45 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 5.0f, tex_k, samp, true, 0, 0);
                    f32x4 k67 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 7.0f, tex_k, samp, true, 0, 0);
                    f32x4 v01 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 1.0f, tex_v, samp, true, 0, 0);
                    f32x4 v23 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 3.0f, tex_v, samp, true, 0, 0);
                    f32x4 v45 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 5.0f, tex_v, samp, true, 0, 0);
                    f32x4 v67 = __builtin_amdgcn_image_sample_lz_2d_v4f32_f32(0xF, fx, yb + 7.0f, tex_v, samp, true, 0, 0);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ksum[c] = 0.25f * ((k01[c] + k23[c]) + (k45[c] + k67[c]));
                        vsum[c] = 0.25f * ((v01[c] + v23[c]) + (v45[c] + v67[c]));
                    }
                }

                float max_k = 0.0f, max_v = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    max_k = fmaxf(max_k, fabsf(ksum[c]));
                    max_v = fmaxf(max_v, fabsf(vsum[c]));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    max_k = fmaxf(max_k, __shfl_xor(max_k, off, 32));
                    max_v = fmaxf(max_v, __shfl_xor(max_v, off, 32));
                }
                const float ks = fmaxf(max_k / 127.0f, 1e-7f);
                const float vs = fmaxf(max_v / 127.0f, 1e-7f);
                const float inv_ks = 1.0f / ks;
                const float inv_vs = 1.0f / vs;

                uint32_t pk = 0u, pv = 0u;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t qk = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(ksum[c] * inv_ks)));
                    const uint32_t qv = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(vsum[c] * inv_vs)));
                    pk |= (qk << (c * 8));
                    pv |= (qv << (c * 8));
                }
                uint8_t* dst_row = dst_h + (size_t)t * kRowBytes;
                *(uint32_t*)(dst_row + tx * 4)            = pk;
                *(uint32_t*)(dst_row + kHeadDim + tx * 4) = pv;
                if (tx == 0) {
                    *(uint16_t*)(dst_row + 256) = f32_to_f16_bits(ks);
                    *(uint16_t*)(dst_row + 258) = f32_to_f16_bits(vs);
                }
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
    if (far_blks < 2) return;
    const bool was_pyr = (d_built[4] == 1 && d_built[1] == bt[0]);
    int n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2;
    compute_mip_counts(far_blks, d_built, was_pyr, d_built[9], n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2);
    const int n_far_src = n_g8 * 8 + n_g4 * 4 + n_g2 * 2;
    const bool need_salient = (!was_pyr || d_built[2] <= 0 ||
                               n_g8 != prev_g8 || n_g4 != prev_g4 || n_g2 != prev_g2 ||
                               seq_len < d_built[3] || (seq_len - d_built[3]) > 16);
    if (!need_salient) return;
    const int score_stride = d_built[5];
    if (score_stride <= 0) return;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_far_end = kSinkBlocks + n_far_src;

    /* Load all 32 Q heads of row 0 into LDS (32 * 128 * 4B = 16 KB) */
    __shared__ float s_q[kQHeads][kHeadDim];
    for (int idx = tid; idx < kQHeads * kHeadDim; idx += 256) {
        s_q[idx / kHeadDim][idx % kHeadDim] = bf16_to_f32(q[idx]);
    }
    __syncthreads();

    const int d0 = lane * 4;
    for (int b = kSinkBlocks + (int)blockIdx.x * 8 + wave; b < n_far_end; b += (int)gridDim.x * 8) {
        const uint8_t* blk_ptr = src_kv + (size_t)bt[b] * (size_t)blk_stride;
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            float best_g[kGqa];
            #pragma unroll
            for (int g = 0; g < kGqa; ++g) best_g[g] = -1e30f;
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
                    best_g[g] = fmaxf(best_g[g], dot);
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int g = 0; g < kGqa; ++g) {
                    d_sal_scores[(size_t)(kvh * kGqa + g) * (size_t)score_stride + (size_t)b] = best_g[g];
                }
            }
        }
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
    if (far_blks < 2) return;
    const int tid = (int)threadIdx.x;
    const bool was_pyr = (d_built[4] == 1 && d_built[1] == bt[0]);
    int n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2;
    compute_mip_counts(far_blks, d_built, was_pyr, d_built[9], n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2);
    const int n_far_src = n_g8 * 8 + n_g4 * 4 + n_g2 * 2;
    const int n_far_dst = n_g8 + n_g4 + n_g2;
    const bool need_salient = (!was_pyr || d_built[2] <= 0 ||
                               n_g8 != prev_g8 || n_g4 != prev_g4 || n_g2 != prev_g2 ||
                               seq_len < d_built[3] || (seq_len - d_built[3]) > 16);
    if (!need_salient) return;
    const int score_stride = d_built[5];
    const long head_stride = (long)d_built[6];
    if (score_stride <= 0 || head_stride <= 0 || head_stride * kKvHeads > blk_stride) return;

    const int start_d = kSinkBlocks;
    const int end_d   = kSinkBlocks + n_far_src;
    const int h       = tid >> 3; /* 0..31: Q head */
    const int sub     = tid & 7;  /* 0..7: 8 threads per head */
    const float* h_scores = d_sal_scores + (size_t)h * (size_t)score_stride;

    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    __shared__ int   s_top1[kQHeads];
    __shared__ int   s_top2[kQHeads];
    __shared__ int   s_top3[kQHeads];
    __shared__ int   s_out_n, s_picks[kKvHeads][kProtectedBlocks];

    /* Pass 1: exact Top-1 block per Q head */
    float v1 = -1e30f;
    int   i1 = start_d;
    for (int b = start_d + sub; b < end_d; b += 8) {
        const float sc = h_scores[b];
        if (sc > v1) { v1 = sc; i1 = b; }
    }
    s_v[tid] = v1; s_i[tid] = i1;
    __syncthreads();
    for (int off = 4; off > 0; off >>= 1) {
        if (sub < off) {
            const float ov = s_v[tid + off];
            const int   oi = s_i[tid + off];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (sub == 0) s_top1[h] = s_i[tid];
    __syncthreads();

    /* Pass 2: exact Top-2 block per Q head, excluding Top-1's dilation window [b1-1, b1+1] */
    const int b1 = s_top1[h];
    float v2 = -1e30f;
    int   i2 = -1;
    for (int b = start_d + sub; b < end_d; b += 8) {
        if (b >= b1 - 1 && b <= b1 + 1) continue;
        const float sc = h_scores[b];
        if (sc > v2) { v2 = sc; i2 = b; }
    }
    s_v[tid] = v2; s_i[tid] = i2;
    __syncthreads();
    for (int off = 4; off > 0; off >>= 1) {
        if (sub < off) {
            const float ov = s_v[tid + off];
            const int   oi = s_i[tid + off];
            if (oi >= 0 && (s_i[tid] < 0 || ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid]))) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (sub == 0) s_top2[h] = s_i[tid];
    __syncthreads();

    /* Pass 3: exact Top-3 block per Q head, excluding Top-1 and Top-2 dilation windows */
    const int b2 = s_top2[h];
    float v3 = -1e30f;
    int   i3 = -1;
    for (int b = start_d + sub; b < end_d; b += 8) {
        if (b >= b1 - 1 && b <= b1 + 1) continue;
        if (b2 >= 0 && b >= b2 - 1 && b <= b2 + 1) continue;
        const float sc = h_scores[b];
        if (sc > v3) { v3 = sc; i3 = b; }
    }
    s_v[tid] = v3; s_i[tid] = i3;
    __syncthreads();
    for (int off = 4; off > 0; off >>= 1) {
        if (sub < off) {
            const float ov = s_v[tid + off];
            const int   oi = s_i[tid + off];
            if (oi >= 0 && (s_i[tid] < 0 || ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid]))) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (sub == 0) s_top3[h] = s_i[tid];
    __syncthreads();

    if (tid == 0) {
        int cnt_kvh[kKvHeads] = {0, 0};
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const int qh_base = kvh * kGqa;
            for (int g = 0; g < kGqa; ++g) {
                const int qh = qh_base + g;
                const int p1 = s_top1[qh];
                if (p1 >= start_d && p1 < end_d) {
                    d_sal_mask[p1] |= 1u;
                    if (p1 > start_d)   d_sal_mask[p1 - 1] |= 1u;
                    if (p1 + 1 < end_d) d_sal_mask[p1 + 1] |= 1u;
                }
                const int p2 = s_top2[qh];
                if (p2 >= start_d && p2 < end_d) {
                    d_sal_mask[p2] |= 2u;
                    if (p2 > start_d)   d_sal_mask[p2 - 1] |= 2u;
                    if (p2 + 1 < end_d) d_sal_mask[p2 + 1] |= 2u;
                }
                const int p3 = s_top3[qh];
                if (p3 >= start_d && p3 < end_d) {
                    d_sal_mask[p3] |= 4u;
                    if (p3 > start_d)   d_sal_mask[p3 - 1] |= 4u;
                    if (p3 + 1 < end_d) d_sal_mask[p3 + 1] |= 4u;
                }
            }
            int out_n = 0;
            /* Tier 1: Top-1 + dilation */
            for (int b = start_d; b < end_d; ++b) {
                if ((d_sal_mask[b] & 1u) != 0u && out_n < kProtectedBlocks) {
                    s_picks[kvh][out_n++] = b;
                }
            }
            /* Tier 2: Top-2 + dilation */
            for (int b = start_d; b < end_d; ++b) {
                const uint8_t m = d_sal_mask[b];
                if ((m & 1u) == 0u && (m & 2u) != 0u && out_n < kProtectedBlocks) {
                    s_picks[kvh][out_n++] = b;
                }
            }
            /* Tier 3: Top-3 + dilation, and clear d_sal_mask */
            for (int b = start_d; b < end_d; ++b) {
                const uint8_t m = d_sal_mask[b];
                if (m) {
                    d_sal_mask[b] = 0;
                    if ((m & 3u) == 0u && (m & 4u) != 0u && out_n < kProtectedBlocks) {
                        s_picks[kvh][out_n++] = b;
                    }
                }
            }
            cnt_kvh[kvh] = out_n;
        }

        int n_prot = cnt_kvh[0];
        for (int kvh = 1; kvh < kKvHeads; ++kvh) {
            if (cnt_kvh[kvh] > n_prot) n_prot = cnt_kvh[kvh];
        }
        /* Equalize per-KV-head block counts without duplicates */
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            int out_n = cnt_kvh[kvh];
            if (out_n >= n_prot) continue;
            for (int p = 0; p < out_n; ++p) d_sal_mask[s_picks[kvh][p]] = 1u;
            const int qh_base = kvh * kGqa;
            for (int g = 0; g < kGqa && out_n < n_prot; ++g) {
                const int qh = qh_base + g;
                const int anchors[2] = {s_top1[qh], s_top2[qh]};
                for (int a = 0; a < 2 && out_n < n_prot; ++a) {
                    const int p = anchors[a];
                    if (p < start_d || p >= end_d) continue;
                    const int nb[2] = {p - 2, p + 2};
                    for (int k = 0; k < 2 && out_n < n_prot; ++k) {
                        const int bn = nb[k];
                        if (bn >= start_d && bn < end_d && d_sal_mask[bn] == 0u) {
                            d_sal_mask[bn] = 1u;
                            s_picks[kvh][out_n++] = bn;
                        }
                    }
                }
            }
            for (int b = start_d; b < end_d && out_n < n_prot; ++b) {
                if (d_sal_mask[b] == 0u) {
                    d_sal_mask[b] = 1u;
                    s_picks[kvh][out_n++] = b;
                }
            }
            for (int p = 0; p < out_n; ++p) d_sal_mask[s_picks[kvh][p]] = 0u;
            cnt_kvh[kvh] = out_n;
        }
        s_out_n = n_prot;
        d_built[2] = n_prot;
    }
    __syncthreads();

    /* Copy each KV head independently from its own salient block list */
    const int dst_prot0 = kSinkBlocks + n_far_dst;
    for (int p = 0; p < s_out_n; ++p) {
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[s_picks[kvh][p]] * (size_t)blk_stride
                                          + (size_t)kvh * (size_t)head_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)(dst_prot0 + p) * (size_t)blk_stride
                                        + (size_t)kvh * (size_t)head_stride;
            for (long off = tid; off < head_stride; off += 256) d_ptr[off] = s_ptr[off];
        }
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
    if (seq_len < min_ctx || far_blks < 2) {
        /* Incremental passthrough: copy all blocks once, then only the last 3 active blocks! */
        const int bt0_sig = (n_blocks > 0) ? bt[0] : -1;
        const bool was_pass = (d_built[4] == 0 && d_built[1] == bt0_sig &&
                               d_built[0] <= n_blocks &&
                               seq_len >= d_built[3] && (seq_len - d_built[3]) <= 16);
        const int prev = was_pass ? max(0, d_built[0] - 3) : 0;
        for (int b = prev + (int)blockIdx.x; b < n_blocks; b += (int)gridDim.x) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[b] * (size_t)blk_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)b * (size_t)blk_stride;
            for (long off = (long)threadIdx.x; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            d_built[0] = n_blocks;
            d_built[1] = bt0_sig;
            d_built[2] = 0;
            d_built[3] = seq_len;
            d_built[4] = 0;
            d_built[7] = 0;
            d_built[8] = 0;
            d_su[0] = seq_len;
            d_su[1] = 0;
            d_su[2] = 0;
            d_su[3] = 0;
        }
        return;
    }

    const bool was_pyr = (d_built[4] == 1 && d_built[1] == bt[0]);
    int n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2;
    compute_mip_counts(far_blks, d_built, was_pyr, d_built[9], n_g8, n_g4, n_g2, prev_g8, prev_g4, prev_g2);
    const int n_far_src = n_g8 * 8 + n_g4 * 4 + n_g2 * 2;
    const int n_far_dst = n_g8 + n_g4 + n_g2;
    const int rem_far   = far_blks - n_far_src;
    const int tail_cnt  = rem_far + kRecentBlocks;
    const int n_prot    = d_built[2];
    const int src_tail0 = kSinkBlocks + n_far_src;
    const int dst_tail0 = kSinkBlocks + n_far_dst + n_prot;
    const bool full_tail = (!was_pyr || n_g8 != prev_g8 || n_g4 != prev_g4 || n_g2 != prev_g2 ||
                            seq_len < d_built[3] || (seq_len - d_built[3]) > 16);
    const int start_i   = full_tail ? 0 : max(0, tail_cnt - 3);

    for (int i = start_i + (int)blockIdx.x; i < tail_cnt; i += (int)gridDim.x) {
        const uint8_t* s_ptr = src_kv + (size_t)bt[src_tail0 + i] * (size_t)blk_stride;
        uint8_t* d_ptr = dst_pyr_kv + (size_t)(dst_tail0 + i) * (size_t)blk_stride;
        for (long off = (long)threadIdx.x; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_built[0] = n_g8;
        d_built[1] = bt[0];
        d_built[3] = seq_len;
        d_built[4] = 1;
        d_built[7] = n_g4;
        d_built[8] = n_g2;
        const int total_blks = dst_tail0 + tail_cnt;
        const int tail_pad = n_blocks * kBlockSize - seq_len;
        d_su[0] = total_blks * kBlockSize - tail_pad;
        d_su[1] = (kSinkBlocks + n_g8) * kBlockSize;
        d_su[2] = (kSinkBlocks + n_g8 + n_g4) * kBlockSize;
        d_su[3] = (kSinkBlocks + n_g8 + n_g4 + n_g2) * kBlockSize;
    }
}

} /* namespace r4d_tmu_pyr */
