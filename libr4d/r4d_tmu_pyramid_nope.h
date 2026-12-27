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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <chrono>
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
    float*   d_sal_scores  = nullptr; /* shared across layers: [kQHeads * score_stride] */
    uint8_t* d_sal_mask    = nullptr; /* shared across layers: [max_blks] */
    int32_t* d_bt          = nullptr; /* [max_pyr_blks] = [0, 1, 2, ...] */
    int32_t* d_su          = nullptr; /* [8 + (2*max_pyr_blks+3)/4]: [0]=total, [1]=end_8x, [2]=end_4x, [3]=end_2x, [4]=rem_stride, [8..]=uint8_t rem_tbl */
    int32_t* d_built       = nullptr; /* [16]: [0]=n_g8/n_blocks, [1]=bt0_sig, [2]=n_protected, [3]=last_seq_len, [4]=mode(0=pass,1=pyr), [5]=score_stride, [6]=head_stride, [7]=n_g4, [8]=n_g2, [9]=mip_en, [10]=exact_mass_en, [11]=cnt_calls, [12]=cnt_mip_work, [13]=cnt_sal_work, [14]=cnt_tail_full, [15]=cnt_rebuild */
};

static inline int pyr_stats_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_TMU_PYR_STATS");
        return (e && e[0] && std::atoi(e) != 0) ? 1 : 0;
    }();
    return v;
}

static inline int pyr_host_l4_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_TMU_PYR_HOST_L4");
        return (e && e[0] && std::atoi(e) != 0) ? 1 : 0;
    }();
    return v;
}

static inline int pyr_exact_mass_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_TMU_PYR_EXACT_MASS");
        if (!e || !e[0]) return 1; /* default ON: exact log2(m) remaining mass */
        return (std::atoi(e) != 0) ? 1 : 0;
    }();
    return v;
}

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

static inline int get_pyr_layer_meta(const void* kv_ptr) {
    static std::mutex mu;
    static std::unordered_map<const void*, int> meta;
    std::lock_guard<std::mutex> lk(mu);
    auto it = meta.find(kv_ptr);
    if (it != meta.end()) return it->second;
    const int ord = (int)meta.size();
    meta.emplace(kv_ptr, ord);
    return ord;
}

static inline PyrLayerState* get_pyr_state(const void* kv_ptr, int max_blocks,
                                           long kv_block_stride, long kv_head_stride,
                                           int min_ctx, int layer_ord = -1, int max_ctx = 0) {
    static std::mutex mu;
    static std::unordered_map<const void*, PyrLayerState*> states;
    static std::vector<void*> retired_ptrs; /* keep superseded allocations alive for recorded passes */
    static float*   shared_scores  = nullptr;
    static uint8_t* shared_mask    = nullptr;
    static int shared_max_blks   = 0;
    static bool stats_thread_started = false;

    std::lock_guard<std::mutex> lk(mu);
    if (!stats_thread_started && pyr_stats_env()) {
        stats_thread_started = true;
        std::thread([] {
            std::unordered_map<int, int32_t> last_calls;
            while (true) {
                std::this_thread::sleep_for(std::chrono::seconds(5));
                std::lock_guard<std::mutex> lk2(mu);
                bool any = false;
                for (const auto& kv : states) {
                    const PyrLayerState* s = kv.second;
                    if (!s || !s->d_built) continue;
                    int32_t hb[16] = {0};
                    if (hipMemcpy(hb, s->d_built, sizeof(hb), hipMemcpyDeviceToHost) != hipSuccess) {
                        (void)hipGetLastError();
                        continue;
                    }
                    auto it = last_calls.find(s->layer_ord);
                    if (it == last_calls.end() || it->second != hb[11]) {
                        if (!any) {
                            std::fprintf(stderr, "TMU_PYR_STATS_SNAPSHOT layers=%zu\n", states.size());
                            any = true;
                        }
                        last_calls[s->layer_ord] = hb[11];
                        std::fprintf(stderr,
                            "TMU_PYR_STATS layer_ord=%d calls=%d mip_work=%d sal_work=%d tail_full=%d rebuild=%d "
                            "n_g8=%d n_g4=%d n_g2=%d n_prot=%d last_seq=%d mode=%d cap=%d\n",
                            s->layer_ord, hb[11], hb[12], hb[13], hb[14], hb[15],
                            hb[0], hb[7], hb[8], hb[2], hb[3], hb[4], s->max_pyr_blks);
                    }
                }
                if (any) std::fflush(stderr);
            }
        }).detach();
    }
    constexpr int kInitSrcBlks = 16384; /* 262,144 tokens: allocate once so recorded passes never see realloc */
    const int ctx_blks         = (max_ctx > 0) ? ((max_ctx + kBlockSize - 1) / kBlockSize) : 0;
    int eff_src_blks           = (max_blocks > kInitSrcBlks) ? max_blocks : kInitSrcBlks;
    if (ctx_blks > eff_src_blks) eff_src_blks = ctx_blks;
    int need_groups            = (eff_src_blks + kDownFactor - 1) / kDownFactor + 16;
    if (pyr_mip_env() != 0) {
        const int max_g8 = (eff_src_blks > kMid4xSrcBlks + kNear2xSrcBlks)
                         ? (eff_src_blks - kMid4xSrcBlks - kNear2xSrcBlks) / 8 : 0;
        const int rem8   = eff_src_blks - max_g8 * 8;
        const int max_g4 = (rem8 > kNear2xSrcBlks) ? (rem8 - kNear2xSrcBlks) / 4 : 0;
        const int max_g2 = (rem8 - max_g4 * 4 + 1) / 2;
        const int tight  = max_g8 + max_g4 + max_g2 + 512; /* +512 = 16K decode headroom */
        if (tight < need_groups) need_groups = tight;
    }
    const int need_src_blks    = eff_src_blks + 32;
    const int passthrough_blks = (min_ctx > 0) ? ((min_ctx + kBlockSize - 1) / kBlockSize + 32) : 0;
    const int compressed_blks  = need_groups + kSinkBlocks + kProtectedBlocks + kRecentBlocks + 32;
    const int need_blks        = (passthrough_blks > compressed_blks) ? passthrough_blks : compressed_blks;

    auto it = states.find(kv_ptr);
    if (it != states.end() && it->second->max_pyr_blks >= need_blks &&
        shared_max_blks >= need_src_blks) {
        it->second->d_sal_scores = shared_scores;
        it->second->d_sal_mask   = shared_mask;
        if (it->second->score_stride != shared_max_blks) {
            (void)hipMemcpy(it->second->d_built + 5, &shared_max_blks, sizeof(int32_t), hipMemcpyHostToDevice);
            it->second->score_stride = shared_max_blks;
        }
        return it->second;
    }

    if (shared_max_blks < need_src_blks) {
        float*   new_sc = nullptr;
        uint8_t* new_mk = nullptr;
        if (hipMalloc(&new_sc, (size_t)kQHeads * (size_t)need_src_blks * sizeof(float)) != hipSuccess ||
            hipMalloc(&new_mk, (size_t)need_src_blks) != hipSuccess) {
            if (new_sc) (void)hipFree(new_sc);
            if (new_mk) (void)hipFree(new_mk);
            return nullptr;
        }
        (void)hipMemset(new_mk, 0, (size_t)need_src_blks);
        if (shared_scores) retired_ptrs.push_back(shared_scores);
        if (shared_mask)   retired_ptrs.push_back(shared_mask);
        shared_scores   = new_sc;
        shared_mask     = new_mk;
        shared_max_blks = need_src_blks;
    }

    auto* st = (it != states.end()) ? it->second : new PyrLayerState();
    if (st->layer_ord < 0) st->layer_ord = (layer_ord >= 0) ? layer_ord : (int)states.size();

    const int cap = need_blks;
    const size_t su_ints = 8u + ((size_t)kKvHeads * (size_t)cap + 3u) / 4u;
    uint8_t* new_pyr_kv = nullptr;
    int32_t* new_bt     = nullptr;
    int32_t* new_su     = nullptr;
    int32_t* new_built  = nullptr;

    if (hipMalloc(&new_pyr_kv, (size_t)cap * (size_t)kv_block_stride) != hipSuccess ||
        hipMalloc(&new_bt,     (size_t)cap * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&new_su,     su_ints * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&new_built,  16 * sizeof(int32_t)) != hipSuccess) {
        if (new_pyr_kv) (void)hipFree(new_pyr_kv);
        if (new_bt)     (void)hipFree(new_bt);
        if (new_su)     (void)hipFree(new_su);
        if (new_built)  (void)hipFree(new_built);
        return nullptr;
    }
    (void)hipMemset(new_su, 0, su_ints * sizeof(int32_t));
    int32_t h_stride = cap;
    (void)hipMemcpy(new_su + 4, &h_stride, sizeof(int32_t), hipMemcpyHostToDevice);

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
    st->d_sal_scores = shared_scores;
    st->d_sal_mask   = shared_mask;

    int32_t h_built[16] = {0, 0, 0, 0, 0, shared_max_blks, (int32_t)kv_head_stride, 0, 0, pyr_mip_env(), pyr_exact_mass_env(), 0, 0, 0, 0, 0};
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
        if (was_pyr) {
            const int pg4 = d_built[7];
            const int used = pg4 * 4;
            if (d_built[0] == 0 && d_built[8] == 0 && pg4 >= 0 && used <= far_blks) {
                const int extra = far_blks - used;
                n_g8 = 0; n_g2 = 0;
                n_g4 = (extra < 256) ? pg4 : (pg4 + extra / 4);
                prev_g8 = 0; prev_g4 = pg4; prev_g2 = 0;
                return;
            }
        }
        n_g8 = 0; n_g4 = far_blks / 4; n_g2 = 0;
        prev_g8 = 0; prev_g4 = 0; prev_g2 = 0;
        return;
    }
    if (was_pyr) {
        const int pg8 = d_built[0], pg4 = d_built[7], pg2 = d_built[8];
        const int used_all = pg8 * 8 + pg4 * 4 + pg2 * 2;
        if (pg8 >= 0 && pg4 >= 0 && pg2 >= 0 && used_all <= far_blks) {
            const int extra_far = far_blks - used_all;
            n_g8 = pg8; n_g4 = pg4;
            n_g2 = (extra_far < 256) ? pg2 : (pg2 + extra_far / 2);
            prev_g8 = pg8; prev_g4 = pg4; prev_g2 = pg2;
            return;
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

/* Kernel 1 (zero-stage fused 1-wave32): copy Sink (once) + exact f32 8x/4x/2x average directly from src_kv -> dst_pyr_kv. */
__global__ __launch_bounds__(32) void tmu_pyr_build_mip_k(
    const uint8_t* __restrict__ src_kv,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seqused,
    long blk_stride,
    long head_stride,
    uint8_t*       __restrict__ dst_pyr_kv,
    int32_t*       __restrict__ d_built,
    const int32_t* __restrict__ d_su,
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

    const int todo_8 = n_g8 - prev_g8;
    const int todo_4 = n_g4 - prev_g4;
    const int todo_2 = n_g2 - prev_g2;
    const int total_todo = todo_8 + todo_4 + todo_2;
    if (total_todo <= 0) return;

    const int tx = (int)threadIdx.x; /* 0..31: each lane owns 4 dims */
    const int src_start = prev_g8 * 8 + prev_g4 * 4 + prev_g2 * 2;
    if (blockIdx.x == 0 && tx == 0) {
        ++d_built[12];
        if (src_start == 0) ++d_built[15];
    }
    if (src_start == 0 && blockIdx.x == 0) {
        const long n_u32 = blk_stride / 4;
        for (int sb = 0; sb < kSinkBlocks; ++sb) {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(src_kv + (size_t)bt[sb] * (size_t)blk_stride);
            uint32_t*       dp = reinterpret_cast<uint32_t*>(dst_pyr_kv + (size_t)sb * (size_t)blk_stride);
            for (long off = tx; off < n_u32; off += 32) dp[off] = sp[off];
        }
    }

    const int d0 = tx * 4;
    const int b4 = n_g8 * 8;
    const int b2 = b4 + n_g4 * 4;
    const int max_pyr = d_su[4];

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
            off_blk = b4 + g * 4;
        } else {
            const int g = prev_g2 + (idx - todo_8 - todo_4);
            factor  = 2;
            dst_b   = kSinkBlocks + n_g8 + n_g4 + g;
            off_blk = b2 + g * 2;
        }
        if (dst_b >= max_pyr) continue;
        const float inv_f = 1.0f / (float)factor;
        uint8_t* dst_blk = dst_pyr_kv + (size_t)dst_b * (size_t)blk_stride;

        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            uint8_t* dst_h = dst_blk + (size_t)kvh * (size_t)head_stride;
            for (int t = 0; t < kBlockSize; ++t) {
                float fk0 = 0.0f, fk1 = 0.0f, fk2 = 0.0f, fk3 = 0.0f;
                float fv0 = 0.0f, fv1 = 0.0f, fv2 = 0.0f, fv3 = 0.0f;
                for (int u = 0; u < factor; ++u) {
                    const int tok   = t * factor + u;
                    const int src_b = kSinkBlocks + off_blk + (tok >> 4);
                    const int src_t = tok & 15;
                    const uint8_t* row = src_kv + (size_t)bt[src_b] * (size_t)blk_stride
                                                + (size_t)kvh * (size_t)head_stride
                                                + (size_t)src_t * kRowBytes;
                    const float ks_in = f16_bits_to_f32(*(const uint16_t*)(row + 256));
                    const float vs_in = f16_bits_to_f32(*(const uint16_t*)(row + 258));
                    const uint32_t k4 = *(const uint32_t*)(row + d0);
                    const uint32_t v4 = *(const uint32_t*)(row + kHeadDim + d0);
                    fk0 += (float)(int8_t)(k4 & 0xffu)         * ks_in;
                    fk1 += (float)(int8_t)((k4 >> 8) & 0xffu)  * ks_in;
                    fk2 += (float)(int8_t)((k4 >> 16) & 0xffu) * ks_in;
                    fk3 += (float)(int8_t)((k4 >> 24) & 0xffu) * ks_in;
                    fv0 += (float)(int8_t)(v4 & 0xffu)         * vs_in;
                    fv1 += (float)(int8_t)((v4 >> 8) & 0xffu)  * vs_in;
                    fv2 += (float)(int8_t)((v4 >> 16) & 0xffu) * vs_in;
                    fv3 += (float)(int8_t)((v4 >> 24) & 0xffu) * vs_in;
                }
                fk0 *= inv_f; fk1 *= inv_f; fk2 *= inv_f; fk3 *= inv_f;
                fv0 *= inv_f; fv1 *= inv_f; fv2 *= inv_f; fv3 *= inv_f;

                float max_k = fmaxf(fmaxf(fabsf(fk0), fabsf(fk1)), fmaxf(fabsf(fk2), fabsf(fk3)));
                float max_v = fmaxf(fmaxf(fabsf(fv0), fabsf(fv1)), fmaxf(fabsf(fv2), fabsf(fv3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    max_k = fmaxf(max_k, __shfl_xor(max_k, off, 32));
                    max_v = fmaxf(max_v, __shfl_xor(max_v, off, 32));
                }
                const float ks = fmaxf(max_k / 127.0f, 1e-7f);
                const float vs = fmaxf(max_v / 127.0f, 1e-7f);
                const float inv_ks = 1.0f / ks;
                const float inv_vs = 1.0f / vs;

                const uint32_t pk = ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fk0 * inv_ks))))
                                  | ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fk1 * inv_ks))) << 8)
                                  | ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fk2 * inv_ks))) << 16)
                                  | ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fk3 * inv_ks))) << 24);
                const uint32_t pv = ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fv0 * inv_vs))))
                                  | ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fv1 * inv_vs))) << 8)
                                  | ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fv2 * inv_vs))) << 16)
                                  | ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(fv3 * inv_vs))) << 24);

                uint8_t* dst_row = dst_h + (size_t)t * kRowBytes;
                *(uint32_t*)(dst_row + d0)            = pk;
                *(uint32_t*)(dst_row + kHeadDim + d0) = pv;
                if (tx == 0) {
                    *(uint16_t*)(dst_row + 256) = f32_to_f16_bits(ks);
                    *(uint16_t*)(dst_row + 258) = f32_to_f16_bits(vs);
                }
            }
        }
    }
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
    const bool turn_jump = (seq_len > d_built[3] + 16) || (seq_len + 16 < d_built[3]);
    const bool need_salient = (!was_pyr || d_built[2] <= 0 ||
                               n_g8 != prev_g8 || n_g4 != prev_g4 || n_g2 != prev_g2 ||
                               turn_jump);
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
    int32_t*       __restrict__ d_su,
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
    const bool turn_jump = (seq_len > d_built[3] + 16) || (seq_len + 16 < d_built[3]);
    const bool need_salient = (!was_pyr || d_built[2] <= 0 ||
                               n_g8 != prev_g8 || n_g4 != prev_g4 || n_g2 != prev_g2 ||
                               turn_jump);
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
        ++d_built[13];
    }
    __syncthreads();

    /* Populate per-(kvh, dst_b) exact remaining block counts m for non-double-count log2(m) bias */
    const int rem_stride = d_su[4];
    if (rem_stride >= kSinkBlocks + n_far_dst) {
        uint8_t* rem_tbl = reinterpret_cast<uint8_t*>(d_su + 8);
        for (int dst_b = kSinkBlocks + tid; dst_b < kSinkBlocks + n_far_dst; dst_b += 256) {
            const uint8_t f = (dst_b < kSinkBlocks + n_g8) ? 8u
                            : (dst_b < kSinkBlocks + n_g8 + n_g4) ? 4u : 2u;
            rem_tbl[(size_t)0 * (size_t)rem_stride + (size_t)dst_b] = f;
            rem_tbl[(size_t)1 * (size_t)rem_stride + (size_t)dst_b] = f;
        }
        __syncthreads();
        if (tid == 0 && d_built[10] != 0) {
            const int b4 = n_g8 * 8;
            const int b2 = b4 + n_g4 * 4;
            for (int kvh = 0; kvh < kKvHeads; ++kvh) {
                uint8_t* rk = rem_tbl + (size_t)kvh * (size_t)rem_stride;
                for (int p = 0; p < s_out_n; ++p) {
                    const int off = s_picks[kvh][p] - kSinkBlocks;
                    int dst_b;
                    if (off < b4)      dst_b = kSinkBlocks + (off >> 3);
                    else if (off < b2) dst_b = kSinkBlocks + n_g8 + ((off - b4) >> 2);
                    else               dst_b = kSinkBlocks + n_g8 + n_g4 + ((off - b2) >> 1);
                    if (rk[dst_b] > 0u) --rk[dst_b];
                }
            }
        }
        __syncthreads();
    }

    /* Copy each KV head independently from its own salient block list */
    const int dst_prot0 = kSinkBlocks + n_far_dst;
    for (int p = 0; p < s_out_n; ++p) {
        if (dst_prot0 + p >= rem_stride) break;
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[s_picks[kvh][p]] * (size_t)blk_stride
                                          + (size_t)kvh * (size_t)head_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)(dst_prot0 + p) * (size_t)blk_stride
                                        + (size_t)kvh * (size_t)head_stride;
            if ((head_stride & 3L) == 0L) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_ptr);
                uint32_t*       dp = reinterpret_cast<uint32_t*>(d_ptr);
                const long n_u32 = head_stride >> 2;
                for (long off = tid; off < n_u32; off += 256) dp[off] = sp[off];
            } else {
                for (long off = tid; off < head_stride; off += 256) d_ptr[off] = s_ptr[off];
            }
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
                               seq_len + 16 >= d_built[3] && seq_len <= d_built[3] + 16);
        const int prev = was_pass ? max(0, min(d_built[0], n_blocks) - 4) : 0;
        for (int b = prev + (int)blockIdx.x; b < n_blocks; b += (int)gridDim.x) {
            const uint8_t* s_ptr = src_kv + (size_t)bt[b] * (size_t)blk_stride;
            uint8_t* d_ptr = dst_pyr_kv + (size_t)b * (size_t)blk_stride;
            if ((blk_stride & 3L) == 0L) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_ptr);
                uint32_t*       dp = reinterpret_cast<uint32_t*>(d_ptr);
                const long n_u32 = blk_stride >> 2;
                for (long off = (long)threadIdx.x; off < n_u32; off += 128) dp[off] = sp[off];
            } else {
                for (long off = (long)threadIdx.x; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
            }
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
    const bool turn_jump = (seq_len > d_built[3] + 16) || (seq_len + 16 < d_built[3]);
    const bool full_tail = (!was_pyr || n_g8 != prev_g8 || n_g4 != prev_g4 || n_g2 != prev_g2 ||
                            turn_jump);
    const int start_i   = full_tail ? 0 : max(0, tail_cnt - 4);

    const int max_pyr = d_su[4];
    for (int i = start_i + (int)blockIdx.x; i < tail_cnt; i += (int)gridDim.x) {
        if (dst_tail0 + i >= max_pyr) continue;
        const uint8_t* s_ptr = src_kv + (size_t)bt[src_tail0 + i] * (size_t)blk_stride;
        uint8_t* d_ptr = dst_pyr_kv + (size_t)(dst_tail0 + i) * (size_t)blk_stride;
        if ((blk_stride & 3L) == 0L) {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_ptr);
            uint32_t*       dp = reinterpret_cast<uint32_t*>(d_ptr);
            const long n_u32 = blk_stride >> 2;
            for (long off = (long)threadIdx.x; off < n_u32; off += 128) dp[off] = sp[off];
        } else {
            for (long off = (long)threadIdx.x; off < blk_stride; off += 128) d_ptr[off] = s_ptr[off];
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ++d_built[11];
        if (full_tail) ++d_built[14];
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
