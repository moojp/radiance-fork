/* r4d_ernie_dsa.hip -- ERNIE-5.5 D-layer token-level Lightning Indexer & sparse Absorbed MLA:
 *   - r4d_rad_dsa_index_store: scatter token-level FP8 keys + F32 scales into paged U8 KV cache
 *   - r4d_rad_dsa_token_score: 16/32/48/64-head FP8 WMMA scoring over causal remote tokens
 *   - r4d_rad_dsa_token_select: deterministic 4-pass radix top-k union local window -> slots
 *   - r4d_rad_mla_attn_sparse (+ scratch): sparse latent MQA over physical slots + optional rope/sink
 *     (a prefill chunk at 64 heads: the WMMA form of r4d_latent_mqa_wmma.h)
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_plugin.h"
#include "r4d_emit.h"
#include "r4d_chain.h"
#include "r4d_fp8_wmma.h"
#include "r4d_latent_mqa_wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

static inline bool is_bf16(const RadTensor* t)   { return t && t->dtype == (uint32_t)RAD_BF16; }
static inline bool is_f32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_I32; }
static inline bool is_u8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_U8; }
static inline bool is_f8e4m3(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_F8E4M3; }
static inline bool is_i8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_I8; }

static bool parse_head_mat_bf16(const RadTensor* t, long rows, long heads, long dim,
                                long* rs, long* hs) {
    if (!is_bf16(t) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* ====================================================================== dsa_index_store */

__device__ __forceinline__ void dsa_index_store_body(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst    = cache + page * cp + off * ct;
    const uint32_t w = bytes4(k + (long)m * kp + lane * 4);
    *(uint32_t*)(dst + lane * 4) = w;
    if (lane == 0) *(float*)(dst + 128) = ks[(long)m * ksp];
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    if (CH::on) r4d_chain_wait();
    dsa_index_store_body(k, ks, sm, cache, M, bs, pages, kp, ksp, smp, cp, ct);
    if (CH::on) r4d_chain_done();
}

/* ====================================================================== dsa_token_score */

struct TokenScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, bs_shift, bs_mask, window, row0;
    float norm;
    int  kiter;   /* key tiles a block */
    int  _pad;    /* explicit zeroed tail pad for AQL PassTape kernarg memcmp */
};

template <class CH = R4dUnchained>
__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(const int32_t* __restrict__ cu,
                                                            int32_t* __restrict__ out,
                                                            long cs, long os, int n, int row0) {
    if (CH::on) r4d_chain_wait();
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
    if (CH::on) r4d_chain_done();
}

/* A block takes `kiter` consecutive tiles of 16 * TILES keys of one row (1 at decode, so a short
 * row still spreads over the device); the row's queries are staged once. Each key's score is
 * computed exactly as with one tile a block. */
template <int HEADS, int TILES>
__device__ __forceinline__ void dsa_token_score_body(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    constexpr int kWaves     = HEADS / 16;
    constexpr int kThreads   = kWaves * 32;
    constexpr int kScoreKeys = 16 * TILES;

    __shared__ __align__(16) uint8_t qa[HEADS * 136];
    __shared__ __align__(16) uint8_t kb[kScoreKeys * 136];
    __shared__ int   sh_seq, sh_rem, pages[kScoreKeys];
    __shared__ float scales[kScoreKeys], coeffs[HEADS], partial[kWaves][kScoreKeys];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int r    = (int)blockIdx.y;
    const int tb   = (int)blockIdx.x * m.kiter * kScoreKeys;

    if (tid == 0) {
        int s = -1;
        const int sr = m.row0 + r;
        for (int i = 0; i < m.seqs; ++i) {
            if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    const int tend = min(m.cols, tb + m.kiter * kScoreKeys);
    if (tb >= rem) {
        for (int i = tb + tid; i < tend; i += kThreads) out[(long)r * m.op + i] = -INFINITY;
        return;
    }

    if (tid < HEADS)
        coeffs[tid] = qs[(long)r * m.qsr + (long)tid * m.qsc] *
                      gate[(long)r * m.gr + (long)tid * m.gc];

    for (int j = tid; j < HEADS * 32; j += kThreads) {
        const int h = j >> 5;
        const int d = (j & 31) * 4;
        *(uint32_t*)(qa + h * 136 + d) = bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
    }

    for (int t0 = tb; t0 < tend; t0 += kScoreKeys) {
        if (t0 >= rem) {
            for (int i = t0 + tid; i < tend; i += kThreads) out[(long)r * m.op + i] = -INFINITY;
            break;
        }
        if (t0 != tb) __syncthreads();               /* the previous tile is consumed */
        for (int i = tid; i < kScoreKeys; i += kThreads) {
            const int tok = t0 + i;
            int p = (seq >= 0 && tok < rem && tok < m.cols)
                ? bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc]
                : -1;
            if (p < 0 || p >= m.pages) p = -1;
            pages[i]  = p;
            scales[i] = (p >= 0)
                ? *(const float*)(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + 128)
                : 0.0f;
        }
        __syncthreads();

        for (int j = tid; j < kScoreKeys * 32; j += kThreads) {
            const int b = j >> 5;
            const int d = (j & 31) * 4;
            const int p = pages[b];
            const int tok = t0 + b;
            *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                ? bytes4(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + d)
                : 0u;
        }
        __syncthreads();

        r4d_fp8::f8v acc[TILES];
#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) acc[tile] = r4d_fp8::acc_zero();

#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const auto a = r4d_fp8::frag<128>(qa, wave * 16, d, lane);
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile)
                acc[tile] = r4d_fp8::mma(a, r4d_fp8::frag<128>(kb, tile * 16, d, lane), acc[tile]);
        }

#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) {
            float val = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                val += fmaxf(acc[tile][j], 0.0f) * coeffs[wave * 16 + (lane >> 4) * 8 + j];
            val += __shfl_xor(val, 16, 32);
            if (lane < 16) partial[wave][tile * 16 + lane] = val;
        }
        __syncthreads();

        for (int i = tid; i < kScoreKeys; i += kThreads) {
            if (t0 + i < m.cols) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kWaves; ++w) total += partial[w][i];
                out[(long)r * m.op + t0 + i] =
                    (pages[i] >= 0) ? total * scales[i] * m.norm : -INFINITY;
            }
        }
    }
}

template <int HEADS, int TILES, class CH = R4dUnchained>
__global__ __launch_bounds__(HEADS * 2) void dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    if (CH::on) r4d_chain_wait();
    dsa_token_score_body<HEADS, TILES>(q, qs, gate, cache, bt, pos, cu, out, m);
    if (CH::on) r4d_chain_done();
}

/* 4-query-row, 64-key-tile FP8 WMMA scorer for 64-head DSA prefill chunks.
 * Each of the 4 waves owns one query row (all 64 heads in 4x16 groups), while all 128 threads
 * cooperatively load 64 paged FP8 keys into 8.7 KiB LDS once for all 4 rows. Eliminates qa LDS
 * staging, cross-wave partial reduction, 4x key traffic, and 4x barriers while remaining
 * bit-identical to dsa_token_score_body<64, 2> (exact same head-group sum order). */
__global__ __launch_bounds__(128) void dsa_token_score_q4_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    constexpr int kT       = 4;
    constexpr int kKeys    = 16 * kT;   /* 64 keys/tile */
    constexpr int kThreads = 128;

    __shared__ __align__(16) uint8_t kb[kKeys * 136];
    __shared__ int   sh_seq[4], sh_rem[4], pages[kKeys];
    __shared__ float scales[kKeys];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int r0   = (int)blockIdx.y * 4;
    const int my_r = r0 + wave;
    const int tb   = (int)blockIdx.x * m.kiter * kKeys;
    const int tend = min(m.cols, tb + m.kiter * kKeys);

    if (lane == 0) {
        int s = -1, rem = 0;
        if (my_r < m.rows) {
            const int sr = m.row0 + my_r;
            for (int i = 0; i < m.seqs; ++i) {
                if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[wave] = s;
        sh_rem[wave] = rem;
    }
    __syncthreads();

    const int my_seq = sh_seq[wave];
    const int my_rem = sh_rem[wave];

    /* Fast path: if every valid row in this 4-row group is causally before tb, fill -inf and exit. */
    int max_rem_all = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w)
        if (sh_rem[w] > max_rem_all) max_rem_all = sh_rem[w];
    if (tb >= max_rem_all) {
        if (my_r < m.rows) {
            float* op = out + (long)my_r * m.op;
            for (int i = tb + lane; i < tend; i += 32) op[i] = -INFINITY;
        }
        return;
    }

    /* Preload this wave's 32 per-head coeffs once for all key tiles in this block. */
    float coeff[4][8];
    if (my_r < m.rows && tb < my_rem) {
        const int h_half = (lane >> 4) * 8;
        const float* qsp = qs + (long)my_r * m.qsr;
        const float* gp  = gate + (long)my_r * m.gr;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = hg * 16 + h_half + j;
                coeff[hg][j] = qsp[(long)h * m.qsc] * gp[(long)h * m.gc];
            }
        }
    }

    /* Rows with my_rem <= tb (or invalid seq) can write -inf once up front. */
    if (my_r < m.rows && (my_seq < 0 || tb >= my_rem)) {
        float* op = out + (long)my_r * m.op;
        for (int i = tb + lane; i < tend; i += 32) op[i] = -INFINITY;
    }

    /* Iterate over distinct active sequences among the 4 rows (1 iteration for 99.9% of blocks). */
    unsigned done_mask = 0u;
    for (;;) {
        int cur_seq = -1, cur_max_rem = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (!(done_mask & (1u << w)) && sh_seq[w] >= 0 && tb < sh_rem[w]) {
                if (cur_seq < 0) cur_seq = sh_seq[w];
                if (sh_seq[w] == cur_seq) {
                    done_mask |= (1u << w);
                    if (sh_rem[w] > cur_max_rem) cur_max_rem = sh_rem[w];
                }
            }
        }
        if (cur_seq < 0) break;

        const bool my_on = (my_r < m.rows && my_seq == cur_seq && tb < my_rem);
        const uint8_t* const q_row = my_on ? (q + (long)my_r * m.qr) : nullptr;
        const int col_n = lane & 15;
        const int col_k = (lane >> 4) * 8;

        for (int t0 = tb; t0 < tend; t0 += kKeys) {
            if (t0 >= cur_max_rem) {
                if (my_on) {
                    float* op = out + (long)my_r * m.op;
                    for (int i = t0 + lane; i < tend; i += 32) op[i] = -INFINITY;
                }
                break;
            }
            if (t0 != tb) lds_barrier();
            if (tid < kKeys) {
                const int tok = t0 + tid;
                const int blk = (m.bs_shift >= 0) ? (tok >> m.bs_shift) : (tok / m.bs);
                const int off = (m.bs_shift >= 0) ? (tok & m.bs_mask)  : (tok % m.bs);
                int p = (tok < cur_max_rem && tok < m.cols)
                    ? bt[(long)cur_seq * m.btr + (long)blk * m.btc]
                    : -1;
                if (p < 0 || p >= m.pages) p = -1;
                pages[tid]  = p;
                scales[tid] = (p >= 0)
                    ? *(const float*)(cache + (long)p * m.kp + (long)off * m.kt + 128)
                    : 0.0f;
            }
            lds_barrier();

            for (int j = tid; j < kKeys * 32; j += kThreads) {
                const int b   = j >> 5;
                const int d   = (j & 31) * 4;
                const int p   = pages[b];
                const int tok = t0 + b;
                const int off = (m.bs_shift >= 0) ? (tok & m.bs_mask) : (tok % m.bs);
                *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                    ? *(const uint32_t*)(cache + (long)p * m.kp + (long)off * m.kt + d)
                    : 0u;
            }
            lds_barrier();

            if (my_on) {
                if (t0 >= my_rem) {
                    float* op = out + (long)my_r * m.op;
                    const int lim = min(tend, t0 + kKeys);
                    for (int i = t0 + lane; i < lim; i += 32) op[i] = -INFINITY;
                } else {
                    float total[kT] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                    for (int hg = 0; hg < 4; ++hg) {
                        r4d_fp8::f8v acc[kT];
#pragma unroll
                        for (int tile = 0; tile < kT; ++tile) acc[tile] = r4d_fp8::acc_zero();
                        const uint8_t* const qh_ptr =
                            q_row + (long)(hg * 16 + col_n) * m.qh + col_k;
#pragma unroll
                        for (int d = 0; d < 128; d += 16) {
                            const uint2 qv = *(const uint2*)(qh_ptr + d);
                            r4d_fp8::i2v a;
                            a[0] = (int)qv.x;
                            a[1] = (int)qv.y;
#pragma unroll
                            for (int tile = 0; tile < kT; ++tile)
                                acc[tile] = r4d_fp8::mma(
                                    a, r4d_fp8::frag<128>(kb, tile * 16, d, lane), acc[tile]);
                        }
#pragma unroll
                        for (int tile = 0; tile < kT; ++tile) {
                            float val = 0.0f;
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                val += fmaxf(acc[tile][j], 0.0f) * coeff[hg][j];
                            val += __shfl_xor(val, 16, 32);
                            total[tile] += val;
                        }
                    }
                    if (lane < 16) {
                        float* const op = out + (long)my_r * m.op;
#pragma unroll
                        for (int tile = 0; tile < kT; ++tile) {
                            const int kidx = tile * 16 + lane;
                            const int tok  = t0 + kidx;
                            if (tok < m.cols) {
                                op[tok] = (tok < my_rem && pages[kidx] >= 0)
                                    ? total[tile] * scales[kidx] * m.norm
                                    : -INFINITY;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ====================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;
constexpr int kSelMaxM    = 64;

static inline int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = r4d_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = r4d_wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

__device__ __forceinline__ void dsa_token_select_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out, sh_inbin, sh_tot;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        if (!cached && cap >= 4096) {
            /* 12-bit top histogram (4096 bins in 16 KiB dynamic LDS) followed by LDS-only
             * refinement of the threshold bin (cuts 5 VRAM passes down to 3, bit-identical). */
            for (int i = t; i < 4096; i += kSelThreads) sh_key[i] = 0u;
            __syncthreads();
            for (int b = t; b < rem_end; b += kSelThreads) {
                const uint32_t k = key_at(b);
                if (k != 0u) atomicAdd(&sh_key[k >> 20], 1u);
            }
            __syncthreads();
            uint32_t lc[16];
            uint32_t lsum = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                lc[i] = sh_key[t * 16 + i];
                lsum += lc[i];
            }
            const uint32_t x = r4d_wave_suffix_u32(lsum, lane);
            if (lane == 0) wsum[wave] = x;
            __syncthreads();
            uint32_t above_w = 0u;
            for (int w = wave + 1; w < kSelWaves; ++w) above_w += wsum[w];
            const uint32_t suf_hi = (x - lsum) + above_w;
            if (t == 0) {
                sh_tot   = suf_hi + lsum;
                sh_T     = 0u;
                sh_need  = 0u;
                sh_inbin = 0u;
            }
            __syncthreads();
            {
                uint32_t after = suf_hi;
#pragma unroll
                for (int i = 15; i >= 0; --i) {
                    const uint32_t cur = after + lc[i];
                    if (cur >= (uint32_t)topk && after < (uint32_t)topk) {
                        sh_T     = (uint32_t)(t * 16 + i) << 20;
                        sh_need  = (uint32_t)topk - after;
                        sh_inbin = lc[i];
                    }
                    after = cur;
                }
            }
            __syncthreads();
            if (sh_tot > (uint32_t)topk) {
                uint32_t fixed = sh_T, want = sh_need;
                const uint32_t b12 = fixed >> 20;
                const bool lds_cand = (sh_inbin <= 4096u);
                uint32_t n_cand = 0u;
                if (lds_cand) {
                    if (t == 0) sh_out = 0u;
                    __syncthreads();
                    for (int b = t; b < rem_end; b += kSelThreads) {
                        const uint32_t k = key_at(b);
                        if (k != 0u && (k >> 20) == b12) {
                            const uint32_t idx = atomicAdd(&sh_out, 1u);
                            if (idx < 4096u) sh_key[idx] = k;
                        }
                    }
                    __syncthreads();
                    n_cand = min(sh_out, 4096u);
                }
                const int shifts[3]     = { 12, 4, 0 };
                const uint32_t masks[3] = { 0xFFF00000u, 0xFFFFF000u, 0xFFFFFFF0u };
                const uint32_t bmask[3] = { 255u, 255u, 15u };
                for (int pi = 0; pi < 3; ++pi) {
                    const int sh = shifts[pi];
                    const uint32_t mk = masks[pi], bm = bmask[pi];
                    for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
                    __syncthreads();
                    if (lds_cand) {
                        for (uint32_t c = (uint32_t)t; c < n_cand; c += (uint32_t)kSelThreads) {
                            const uint32_t k = sh_key[c];
                            if ((k & mk) == fixed) atomicAdd(&hist[(k >> sh) & bm], 1u);
                        }
                    } else {
                        for (int b = t; b < rem_end; b += kSelThreads) {
                            const uint32_t k = key_at(b);
                            if (k != 0u && (k & mk) == fixed) atomicAdd(&hist[(k >> sh) & bm], 1u);
                        }
                    }
                    __syncthreads();
                    sel_bin_suffix(hist, suf, wsum);
                    if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
                    __syncthreads();
                    {
                        const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                        if (suf[t] >= want && after < want) {
                            sh_T    = fixed | ((uint32_t)t << sh);
                            sh_need = want - after;
                        }
                    }
                    __syncthreads();
                    fixed = sh_T;
                    want  = sh_need;
                }
                T    = fixed;
                need = want;
            }
        } else {
            uint32_t fixed = 0, want = (uint32_t)topk;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
                __syncthreads();
                const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                for (int b = t; b < rem_end; b += kSelThreads) {
                    const uint32_t k = cached ? sh_key[b] : key_at(b);
                    if (k != 0u && (k & mask) == (fixed & mask))
                        atomicAdd(&hist[(k >> shift) & 255u], 1u);
                }
                __syncthreads();
                sel_bin_suffix(hist, suf, wsum);
                if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
                __syncthreads();
                {
                    const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                    if (suf[t] >= want && after < want) {
                        sh_T    = fixed | ((uint32_t)t << shift);
                        sh_need = want - after;
                    }
                }
                __syncthreads();
                const bool every = (shift == 24) && (suf[0] <= want);
                fixed = every ? 0u : sh_T;
                want  = sh_need;
                if (every) break;
            }
            T    = fixed;
            need = want;
        }
    }

    __syncthreads();
    if (t == 0) sh_out = 0;
    __syncthreads();

    uint32_t taken_eq = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
        const int b = b0 + t;
        uint32_t k = 0;
        if (b < rem_end) k = cached ? sh_key[b] : key_at(b);
        const bool hi = (k != 0u) && (rem_end <= topk || k > T);
        const bool eq = (k != 0u) && (rem_end > topk) && (k == T);

        const unsigned long long mh = __ballot(hi), me = __ballot(eq);
        const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t before_h = 0, tot_h = 0;
        sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
        const uint32_t base_h = sh_out + before_h;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t before_e = 0, tot_e = 0;
        sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
        const uint32_t base_e = taken_eq + before_e;

        if (hi) {
            const uint32_t sl_idx = base_h + rh;
            if (sl_idx < (uint32_t)topk) ou[sl_idx] = slot_at(b);
        }
        if (eq) {
            const uint32_t rnk = base_e + re;
            if (rnk < need) {
                const uint32_t sl_idx = (uint32_t)topk - need + rnk;
                ou[sl_idx] = slot_at(b);
            }
        }
        __syncthreads();
        if (t == 0) sh_out += tot_h;
        taken_eq += tot_e;
        __syncthreads();
    }

    if (t == 0) {
        if (rem_end > topk && T != 0u) sh_out = (uint32_t)topk;
    }
    __syncthreads();

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    if (CH::on) r4d_chain_wait();
    dsa_token_select_body(scores, bt, pos, cu, slots, length, nb, bs, topk, win, nseq, s_cols,
                          s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s, cap);
    if (CH::on) r4d_chain_done();
}

/* ====================================================================== mla_attn_sparse */

constexpr int kMlaD            = 512;
constexpr int kMlaRD           = 64;
constexpr int kMlaPart         = kMlaD + 2;
constexpr int kMlaSplitMaxRows = 32;

static inline int mla_sparse_splits(long heads) {
    return (int)std::min(16l, (512 + heads - 1) / heads);
}

struct MlaSparseMeta {
    const uint16_t* q;
    const uint16_t* q_rope;
    const void*     kv;
    const int32_t*  slots;
    const int32_t*  len;
    const void*     sinks;
    void*           scratch;
    uint16_t*       out;
    int  rows, heads, bs, max_sel, splits, _pad0;
    long max_slots;
    long q_r, q_h, qr_r, qr_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s, sk_s;
    float scale;
    int  _pad1;
};

__device__ __forceinline__ void mla_load16(const uint16_t* p, float out[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        const uint4* v = (const uint4*)p;
        const uint4 v0 = v[0], v1 = v[1];
        const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
        for (int j = 0; j < 8; ++j) {
            out[2 * j]     = bf16_to_f32((uint16_t)(w[j] & 0xffffu));
            out[2 * j + 1] = bf16_to_f32((uint16_t)(w[j] >> 16));
        }
    } else {
        for (int j = 0; j < 16; ++j) out[j] = bf16_to_f32(p[j]);
    }
}

__device__ __forceinline__ void mla_load16_i8(const int8_t* p, float scale, float out[16]) {
    if (((uintptr_t)p & 3u) == 0u) {
        const uint32_t* w = (const uint32_t*)p;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = w[k];
#pragma unroll
            for (int b = 0; b < 4; ++b) out[4 * k + b] = (float)(int8_t)(x >> (8 * b)) * scale;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = (float)p[j] * scale;
    }
}

template <typename K, bool HAS_ROPE, bool HAS_SINK, bool SINK_BF16>
__device__ __forceinline__ void attend_mla_sparse_body(MlaSparseMeta m) {
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int r     = (int)blockIdx.x;
    const int h     = (int)blockIdx.y * 4 + wid;
    const int split = (int)blockIdx.z;
    if (r >= m.rows || h >= m.heads) return;

    const int raw_live = m.len[(long)r * m.ln_s];
    const int live     = min(max(raw_live, 0), m.max_sel);
    const int begin    = (int)((long)live * split / m.splits);
    const int end      = (int)((long)live * (split + 1) / m.splits);

    float qv[16];
    mla_load16(m.q + (long)r * m.q_r + (long)h * m.q_h + lane * 16, qv);
    float rq0 = 0.0f, rq1 = 0.0f;
    if (HAS_ROPE) {
        const uint16_t* qp = m.q_rope + (long)r * m.qr_r + (long)h * m.qr_h + lane * 2;
        rq0 = bf16_to_f32(qp[0]);
        rq1 = bf16_to_f32(qp[1]);
    }

    float max_score = -INFINITY;
    float den       = 0.0f;
    float val[16]   = {};

    const K* const kv_base = (const K*)m.kv;
    for (int k = begin; k < end; ++k) {
        const long sl = (long)m.slots[(long)r * m.sl_r + (long)k * m.sl_c];
        if (sl < 0 || sl >= m.max_slots) continue;
        const K* row = kv_base + (sl / m.bs) * m.kv_p + (sl % m.bs) * m.kv_t;
        float kv[16];
        float dot = 0.0f;
        if constexpr (std::is_same_v<K, int8_t>) {
            constexpr int kRopeCols = HAS_ROPE ? 64 : 0;
            constexpr int kHalf     = (kMlaD + kRopeCols) / 2;
            const uint8_t* sp = (const uint8_t*)(row + kMlaD + kRopeCols);
            const uint16_t b0 = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
            const uint16_t b1 = (uint16_t)sp[2] | ((uint16_t)sp[3] << 8);
            const float ks = (float)__builtin_bit_cast(_Float16, b0);
            const float vs = (float)__builtin_bit_cast(_Float16, b1);
            mla_load16_i8(row + lane * 16, lane * 16 < kHalf ? ks : vs, kv);
            if (HAS_ROPE)
                dot = (rq0 * (float)row[kMlaD + lane * 2] +
                       rq1 * (float)row[kMlaD + lane * 2 + 1]) * vs;
        } else {
            mla_load16(row + lane * 16, kv);
            if (HAS_ROPE)
                dot = rq0 * bf16_to_f32(row[kMlaD + lane * 2]) +
                      rq1 * bf16_to_f32(row[kMlaD + lane * 2 + 1]);
        }
        for (int j = 0; j < 16; ++j) dot += qv[j] * kv[j];
        const float sc = r4d_wave_sum(dot) * m.scale;
        if (den == 0.0f) {
            max_score = sc;
            den       = 1.0f;
            for (int j = 0; j < 16; ++j) val[j] = kv[j];
        } else {
            const float nm    = fmaxf(max_score, sc);
            const float alpha = expf(max_score - nm);
            const float beta  = expf(sc - nm);
            den = den * alpha + beta;
            for (int j = 0; j < 16; ++j) val[j] = val[j] * alpha + kv[j] * beta;
            max_score = nm;
        }
    }

    if (m.splits == 1) {
        uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
        if (den > 0.0f) {
            if (HAS_SINK) {
                const float sk = SINK_BF16
                    ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sk_s])
                    : ((const float*)m.sinks)[(long)h * m.sk_s];
                const float mx  = fmaxf(max_score, sk);
                const float wk  = expf(max_score - mx);
                const float ws  = expf(sk - mx);
                const float inv = 1.0f / (den * wk + ws);
                for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16((val[j] * wk) * inv);
            } else {
                const float inv = 1.0f / den;
                for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(val[j] * inv);
            }
        } else {
            for (int j = 0; j < 16; ++j) op[j] = 0;
        }
        return;
    }

    float* sp = (float*)m.scratch + ((long)(r * m.heads + h) * m.splits + split) * kMlaPart;
    for (int j = 0; j < 16; ++j) sp[lane * 16 + j] = val[j];
    if (lane == 0) {
        sp[kMlaD]     = max_score;
        sp[kMlaD + 1] = den;
    }
}

template <typename K, bool HAS_ROPE, bool HAS_SINK, bool SINK_BF16, class CH = R4dUnchained>
__global__ __launch_bounds__(128) void attend_mla_sparse(MlaSparseMeta m) {
    if (CH::on) r4d_chain_wait();
    attend_mla_sparse_body<K, HAS_ROPE, HAS_SINK, SINK_BF16>(m);
    if (CH::on) r4d_chain_done();
}

template <bool HAS_SINK, bool SINK_BF16>
__device__ __forceinline__ void merge_mla_sparse_body(MlaSparseMeta m) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x;
    const int h    = (int)blockIdx.y * 4 + wid;
    if (r >= m.rows || h >= m.heads) return;

    const float* base = (const float*)m.scratch + (long)(r * m.heads + h) * m.splits * kMlaPart;
    bool any = false;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kMlaPart;
        const float pd  = sp[kMlaD + 1];
        if (pd > 0.0f) {
            const float pm = sp[kMlaD];
            max_score = any ? fmaxf(max_score, pm) : pm;
            any = true;
        }
    }

    uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
    if (!any) {
        for (int j = 0; j < 16; ++j) op[j] = 0;
        return;
    }

    float den = 0.0f;
    if (HAS_SINK) {
        const float sk = SINK_BF16
            ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sk_s])
            : ((const float*)m.sinks)[(long)h * m.sk_s];
        max_score = fmaxf(max_score, sk);
        den = expf(sk - max_score);
    }

    float acc[16] = {};
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kMlaPart;
        const float pd  = sp[kMlaD + 1];
        if (pd > 0.0f) {
            const float w = expf(sp[kMlaD] - max_score);
            den += pd * w;
            for (int j = 0; j < 16; ++j) acc[j] += sp[lane * 16 + j] * w;
        }
    }

    const float inv = 1.0f / den;
    for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(acc[j] * inv);
}

template <bool HAS_SINK, bool SINK_BF16, class CH = R4dUnchained>
__global__ __launch_bounds__(128) void merge_mla_sparse(MlaSparseMeta m) {
    if (CH::on) r4d_chain_wait();
    merge_mla_sparse_body<HAS_SINK, SINK_BF16>(m);
    if (CH::on) r4d_chain_done();
}

/* The prefill form's key list (r4d_latent_mqa_wmma.h): the row's first `length` slots. */
template <typename K>
struct MlaSparseSrc {
    struct Meta {
        r4d_lmqa::Common c;
        const K*         kv;
        const int32_t*   slots;
        const int32_t*   len;
        int  rows, bs, bs_shift, bs_mask, max_sel, max_slots;
        long kv_p, kv_t, sl_r, sl_c, ln_s;
    };
    const int32_t* row = nullptr;
    __device__ int init(const Meta& M, int r) {
        row = M.slots + (long)r * M.sl_r;
        return min(max(M.len[(long)r * M.ln_s], 0), M.max_sel);
    }
    __device__ const void* key(const Meta& M, int k) const {
        const int sl = row[(long)k * M.sl_c];
        if (sl < 0 || sl >= M.max_slots) return nullptr;
        const long pg = (M.bs_shift >= 0) ? (long)(sl >> M.bs_shift) : (long)(sl / M.bs);
        const long of = (M.bs_shift >= 0) ? (long)(sl & M.bs_mask)  : (long)(sl % M.bs);
        return M.kv + pg * M.kv_p + of * M.kv_t;
    }
};

/* High-occupancy 8-wave/head-group WMMA prefill kernel for head-sharded sparse MLA:
 *   - HEADS == 16 (TP4): 8 waves (256 threads), 25.3 KiB LDS (i8) -> 4 WGs = 32 waves/WGP
 *   - HEADS == 32 (TP2): 16 waves (512 threads), 32.8 KiB LDS (i8) -> 1 item/thread fetch
 * Splits the 512 latent dims across 8 slices of 64 dims (halving Q/O VGPRs), keeps i8 KV keys
 * compact in LDS (584 B/key, zero ds_read_b64 bank conflicts) with s_x aliased over s_k,
 * XOR-swizzles s_vt for zero-conflict ds_read_b128 V reads, prefetches raw uint2 i8 chunks,
 * and packs i8 V values directly to f16 with v_cvt_pkrtz_f16_f32. */
template <typename K, int HEADS, int ROPE, int SINK, bool I8_KV>
__global__ __launch_bounds__((HEADS / 16) * 256) R4D_WAVES(8) void mla_attn_sparse_wmma_w8(
    typename MlaSparseSrc<K>::Meta M) {
    static_assert(HEADS == 16 || HEADS == 32, "HEADS 16 (TP4) or 32 (TP2)");
    static_assert(ROPE == 0 || ROPE == 64, "rope 0 or 64");
    constexpr int kHG   = HEADS / 16;            /* 1 (TP4) or 2 (TP2) */
    constexpr int kWaves = kHG * 8;              /* 8 or 16 */
    constexpr int kD    = r4d_lmqa::kD;          /* 512 */
    constexpr int kDQ   = 64;                    /* 8 slices x 64 dims */
    constexpr int kVS   = 32;                    /* bytes per dim row of bf16 V^T: 16 f16, XOR-swizzled */
    constexpr int kGrpB8 = 8 * 16 + 8;           /* 136 B per 8-dim group of i8 V^T (0-conflict ds_load_b64) */
    constexpr int DK    = kD + ROPE;             /* 512 or 576 */
    constexpr int kKS8  = DK + 8;                /* 520 or 584 B/key (odd*8 -> 0-conflict ds_read_b64) */
    constexpr int kKS16 = DK * 2 + 16;           /* 1040 or 1168 B/key (bf16 KV) */
    /* For i8 KV at H=16 (TP4), i8 V^T (8.5 KiB) + s_k8 (9.1 KiB) + unaliased s_x (8 KiB) = 25.8 KiB
     * (< 32 KiB -> 4 WGs/WGP), eliminating the pre-s_x barrier. At H=32 (TP2), aliasing s_x over
     * s_k8 drops LDS to 24.7 KiB (< 32 KiB -> 2x TP2 occupancy). */
    constexpr bool kAliasKX = !(I8_KV && kHG == 1);

    __shared__ struct {
        uint4  s_vt[I8_KV ? ((kD / 8) * kGrpB8 / 16) : (kD * kVS / 16)]; /* 8,704 B (i8) or 16,384 B */
        union {
            uint2  s_k8[I8_KV ? (16 * kKS8 / 8) : 1];       /*  9,344 B (i8, rope=64) */
            uint4  s_k16[I8_KV ? 1 : (16 * kKS16 / 16)];    /* 18,688 B (bf16, rope=64) */
            float4 s_x[kAliasKX ? (kWaves * 32 * 2) : 1];   /* aliased when bf16 or H=32 */
        } u_kx;
        float4 s_x_sep[kAliasKX ? 1 : (kWaves * 32 * 2)];   /* 8,192 B unaliased for H=16 i8 */
        int    s_ok[16];
        int32_t s_slots[128];                               /* 512 B batched slot-index prefetch */
        float  s_ks[I8_KV ? 16 : 1];
        float  s_vs[I8_KV ? 16 : 1];
    } lds;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int hg   = __builtin_amdgcn_readfirstlane(wave >> 3); /* 0 (H=16) or 0..1 (H=32) */
    const int sl   = __builtin_amdgcn_readfirstlane(wave & 7);  /* 0..7 (scalar wave id) */
    const int n    = lane & 15;                 /* head-in-group 0..15 / dim 0..15 */
    const int hh   = lane >> 4;                 /* 0..1 */
    const int head = hg * 16 + n;
    const int r    = (int)blockIdx.x;
    const r4d_lmqa::Common& C = M.c;

    const int32_t* srow = M.slots + (long)r * M.sl_r;
    const int total = min(max(M.len[(long)r * M.ln_s], 0), M.max_sel);
    const int nkt   = total > 0 ? (total + 15) / 16 : 0;

    typedef _Float16 r4d_f16x2_t __attribute__((ext_vector_type(2)));
    auto bf16_v8_to_f16 = [](const uint4& q) __attribute__((always_inline)) -> r4d_lmqa::v8h_t {
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
        uint32_t out[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f0 = __uint_as_float(w[i] << 16);
            float f1 = __uint_as_float(w[i] & 0xffff0000u);
            f0 = __builtin_fminf(__builtin_fmaxf(f0, -65504.0f), 65504.0f);
            f1 = __builtin_fminf(__builtin_fmaxf(f1, -65504.0f), 65504.0f);
            out[i] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(f0, f1));
        }
        return __builtin_bit_cast(r4d_lmqa::v8h_t, make_uint4(out[0], out[1], out[2], out[3]));
    };

    r4d_lmqa::v8s_t qf[I8_KV ? 1 : (kDQ / 16)];
    r4d_lmqa::v8s_t qr_f;
    r4d_lmqa::v8h_t qf_h[I8_KV ? (kDQ / 16) : 1];
    r4d_lmqa::v8h_t qr_h;
    {
        const uint16_t* qp = C.q + (long)r * C.q_r + (long)head * C.q_h + sl * kDQ + 8 * hh;
#pragma unroll
        for (int c = 0; c < kDQ / 16; ++c) {
            const uint4 qv = *(const uint4*)(qp + c * 16);
            if constexpr (I8_KV) qf_h[c] = bf16_v8_to_f16(qv);
            else                 qf[c]   = __builtin_bit_cast(r4d_lmqa::v8s_t, qv);
        }
        if constexpr (ROPE != 0) {
            if (sl < 4) {
                const uint16_t* rp = C.q_rope + (long)r * C.qr_r + (long)head * C.qr_h + sl * 16 + 8 * hh;
                const uint4 rv = *(const uint4*)rp;
                if constexpr (I8_KV) qr_h = bf16_v8_to_f16(rv);
                else                 qr_f = __builtin_bit_cast(r4d_lmqa::v8s_t, rv);
            }
        }
    }

    r4d_lmqa::v8f_t o[kDQ / 16];
#pragma unroll
    for (int c = 0; c < kDQ / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;

    const float sscale = C.scale * 1.4426950408889634f;
    float m = -__builtin_inff(), l = 0.0f;

    unsigned char* kb = (unsigned char*)&lds.u_kx;
    unsigned char* vb = (unsigned char*)lds.s_vt;
    float4* const sx_ptr = kAliasKX ? lds.u_kx.s_x : lds.s_x_sep;
    const int kp  = sl;                         /* scalar wave id: 256B coalesced + scalar slot lookup */
    const int ch0 = (kHG == 1) ? lane : (hg * 32 + lane);  /* H=16: 0..31; H=32: 0..63 across 2 groups */
    const int ch1 = lane + 32;                  /* used only when kHG == 1 */
    const int rot = lane & 3;                   /* used only for bf16 KV */
    const int rhi = (lane >> 2) & 1;            /* used only for bf16 KV */
    const int v_phys_hh = hh ^ ((n >> 2) & 1);  /* used only for bf16 KV */
    const unsigned char* va = I8_KV
        ? (vb + (sl * 8 + (n >> 3)) * kGrpB8 + (n & 7) * 16 + hh * 8)
        : (vb + (sl * kDQ + n) * kVS + v_phys_hh * 16);
    constexpr int kVaStep = I8_KV ? (2 * kGrpB8) : (16 * kVS);
    unsigned* vt_base0 = (unsigned*)(vb + (I8_KV ? (ch0 * kGrpB8) : ((ch0 * 8) * kVS)));
    unsigned* vt_base1 = (unsigned*)(vb + (I8_KV ? (ch1 * kGrpB8) : ((ch1 * 8) * kVS)));

    using PrefT = std::conditional_t<I8_KV, uint2, r4d_u32x4>;
    PrefT pa0, pb0, pa1, pb1, pa2, pb2;
    bool oka = false, okb = false;
    uint32_t sca = 0u, scb = 0u;

    auto slot_ptr = [&](int32_t sl_v) __attribute__((always_inline)) -> const K* {
        if (sl_v < 0 || sl_v >= M.max_slots) return nullptr;
        const long pg = (M.bs_shift >= 0) ? (long)(sl_v >> M.bs_shift) : (long)(sl_v / M.bs);
        const long of = (M.bs_shift >= 0) ? (long)(sl_v & M.bs_mask)  : (long)(sl_v % M.bs);
        return M.kv + pg * M.kv_p + of * M.kv_t;
    };

    auto load_i8_u2 = [](const int8_t* p) __attribute__((always_inline)) -> uint2 {
        const uint32_t* up = (const uint32_t*)p;
        return make_uint2(up[0], up[1]);
    };

    /* Exact int8x8 -> f16x8 via IEEE-754 magic bias 1024.0h (0x6400 | (x ^ 0x80)) + (-1152.0h):
     * 10 single-cycle VALU instructions instead of 24 (zero v_bfe_i32 / v_cvt_f32_i32). */
    auto unpack_u2_f16 = [](uint2 u) __attribute__((always_inline)) -> r4d_lmqa::v8h_t {
        const uint32_t w0 = u.x ^ 0x80808080u;
        const uint32_t w1 = u.y ^ 0x80808080u;
        const r4d_f16x2_t bias = { (_Float16)-1152.0f, (_Float16)-1152.0f };
        const r4d_f16x2_t h0 = __builtin_bit_cast(r4d_f16x2_t, __builtin_amdgcn_perm(0x00006464u, w0, 0x05010400u)) + bias;
        const r4d_f16x2_t h1 = __builtin_bit_cast(r4d_f16x2_t, __builtin_amdgcn_perm(0x00006464u, w0, 0x05030402u)) + bias;
        const r4d_f16x2_t h2 = __builtin_bit_cast(r4d_f16x2_t, __builtin_amdgcn_perm(0x00006464u, w1, 0x05010400u)) + bias;
        const r4d_f16x2_t h3 = __builtin_bit_cast(r4d_f16x2_t, __builtin_amdgcn_perm(0x00006464u, w1, 0x05030402u)) + bias;
        const r4d_u32x4 pack = {
            __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
            __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3)
        };
        return __builtin_bit_cast(r4d_lmqa::v8h_t, pack);
    };

    /* Read pre-staged slot indices from lds.s_slots (zero dependent global-load stall) and
     * issue all KV payload + raw uint32 scale loads back-to-back so they overlap QK^T + PV. */
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int sb = (kt & 7) * 16 + 2 * kp;
        const int32_t sla = __builtin_amdgcn_readfirstlane(lds.s_slots[sb]);
        const int32_t slb = __builtin_amdgcn_readfirstlane(lds.s_slots[sb + 1]);
        const K* ra = slot_ptr(sla);
        const K* rb = slot_ptr(slb);
        oka = ra != nullptr;
        okb = rb != nullptr;
        if constexpr (I8_KV) {
            const uint2 z = make_uint2(0u, 0u);
            pa0 = ra ? load_i8_u2(ra + ch0 * 8) : z;
            pb0 = rb ? load_i8_u2(rb + ch0 * 8) : z;
            if constexpr (kHG == 1) {
                pa1 = ra ? load_i8_u2(ra + ch1 * 8) : z;
                pb1 = rb ? load_i8_u2(rb + ch1 * 8) : z;
            }
            if constexpr (ROPE != 0) {
                if (hg == 0 && lane < 8) {
                    const int ch2 = 64 + lane;
                    pa2 = ra ? load_i8_u2(ra + ch2 * 8) : z;
                    pb2 = rb ? load_i8_u2(rb + ch2 * 8) : z;
                }
            }
            if (ch0 == 0) {
                sca = ra ? *(const uint32_t*)(ra + kD + ROPE) : 0u;
                scb = rb ? *(const uint32_t*)(rb + kD + ROPE) : 0u;
            }
        } else {
            const r4d_u32x4 z = {0u, 0u, 0u, 0u};
            pa0 = ra ? *(const r4d_u32x4*)(ra + ch0 * 8) : z;
            pb0 = rb ? *(const r4d_u32x4*)(rb + ch0 * 8) : z;
            if constexpr (kHG == 1) {
                pa1 = ra ? *(const r4d_u32x4*)(ra + ch1 * 8) : z;
                pb1 = rb ? *(const r4d_u32x4*)(rb + ch1 * 8) : z;
            }
            if constexpr (ROPE != 0) {
                if (hg == 0 && lane < 8) {
                    const int ch2 = 64 + lane;
                    pa2 = ra ? *(const r4d_u32x4*)(ra + ch2 * 8) : z;
                    pb2 = rb ? *(const r4d_u32x4*)(rb + ch2 * 8) : z;
                }
            }
        }
    };

    auto store_vt = [&](const PrefT& a, const PrefT& b, unsigned* base)
        __attribute__((always_inline)) {
        if constexpr (I8_KV) {
            /* Transpose 2 keys x 8 dims of raw int8 into s_vt_i8 (4 v_perm_b32, 8 uint16 stores):
             * halves V^T LDS footprint and defers int8->f16 unpack to PV where it overlaps WMMA. */
            const uint32_t ab01 = __builtin_amdgcn_perm(b.x, a.x, 0x05010400u);
            const uint32_t ab23 = __builtin_amdgcn_perm(b.x, a.x, 0x07030602u);
            const uint32_t ab45 = __builtin_amdgcn_perm(b.y, a.y, 0x05010400u);
            const uint32_t ab67 = __builtin_amdgcn_perm(b.y, a.y, 0x07030602u);
            uint16_t* b16 = reinterpret_cast<uint16_t*>(base);
            b16[0 * 8 + kp] = (uint16_t)(ab01 & 0xffffu);
            b16[1 * 8 + kp] = (uint16_t)(ab01 >> 16);
            b16[2 * 8 + kp] = (uint16_t)(ab23 & 0xffffu);
            b16[3 * 8 + kp] = (uint16_t)(ab23 >> 16);
            b16[4 * 8 + kp] = (uint16_t)(ab45 & 0xffffu);
            b16[5 * 8 + kp] = (uint16_t)(ab45 >> 16);
            b16[6 * 8 + kp] = (uint16_t)(ab67 & 0xffffu);
            b16[7 * 8 + kp] = (uint16_t)(ab67 >> 16);
        } else {
            unsigned d[8];
            const unsigned ia[4] = {a[0], a[1], a[2], a[3]};
            const unsigned ib[4] = {b[0], b[1], b[2], b[3]};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                d[2 * q]     = r4d_lmqa::lmqa_f16_bits(__uint_as_float(ia[q] << 16)) |
                               r4d_lmqa::lmqa_f16_bits(__uint_as_float(ib[q] << 16)) << 16;
                d[2 * q + 1] = r4d_lmqa::lmqa_f16_bits(__uint_as_float(ia[q] & 0xffff0000u)) |
                               r4d_lmqa::lmqa_f16_bits(__uint_as_float(ib[q] & 0xffff0000u)) << 16;
            }
            const int col0 = kp;
            const int col1 = kp ^ 4;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int idx0 = (t + rot) & 3;
                const unsigned lo = (rot == 0) ? d[t]
                                  : (rot == 1) ? d[(t + 1) & 3]
                                  : (rot == 2) ? d[(t + 2) & 3]
                                               : d[(t + 3) & 3];
                const unsigned hi = (rot == 0) ? d[4 + t]
                                  : (rot == 1) ? d[4 + ((t + 1) & 3)]
                                  : (rot == 2) ? d[4 + ((t + 2) & 3)]
                                               : d[4 + ((t + 3) & 3)];
                const int dst_a = (rhi ? (4 + idx0) : idx0) * (kVS / 4) + (rhi ? col1 : col0);
                const int dst_b = (rhi ? idx0 : (4 + idx0)) * (kVS / 4) + (rhi ? col0 : col1);
                base[dst_a] = rhi ? hi : lo;
                base[dst_b] = rhi ? lo : hi;
            }
        }
    };

    const float* const sc0 = (sl < (ROPE ? 5 : 4)) ? lds.s_ks : lds.s_vs;
    const float* const sc1 = (sl < 4)              ? lds.s_ks : lds.s_vs;

    int32_t sl_pref = -1;
    if (nkt > 0) {
        if (tid < 128)
            lds.s_slots[tid] = (tid < total) ? srow[(long)tid * M.sl_c] : -1;
        lds_barrier();
        fetch(0);
    }
    for (int kt = 0; kt < nkt; ++kt) {
        if ((kt & 7) == 0 && kt + 8 < nkt && tid < 128) {
            const int kn = (kt + 8) * 16 + tid;
            sl_pref = (kn < total) ? srow[(long)kn * M.sl_c] : -1;
        }
        lds_barrier();
        if ((kt & 7) == 7 && kt + 1 < nkt && tid < 128)
            lds.s_slots[tid] = sl_pref;
        if constexpr (I8_KV) {
            *(uint2*)(kb + (2 * kp) * kKS8 + ch0 * 8)     = pa0;
            *(uint2*)(kb + (2 * kp + 1) * kKS8 + ch0 * 8) = pb0;
            if constexpr (kHG == 1) {
                *(uint2*)(kb + (2 * kp) * kKS8 + ch1 * 8)     = pa1;
                *(uint2*)(kb + (2 * kp + 1) * kKS8 + ch1 * 8) = pb1;
            }
            if constexpr (ROPE != 0) {
                if (hg == 0 && lane < 8) {
                    const int ch2 = 64 + lane;
                    *(uint2*)(kb + (2 * kp) * kKS8 + ch2 * 8)     = pa2;
                    *(uint2*)(kb + (2 * kp + 1) * kKS8 + ch2 * 8) = pb2;
                }
            }
        } else {
            *(r4d_u32x4*)(kb + (2 * kp) * kKS16 + ch0 * 16)     = pa0;
            *(r4d_u32x4*)(kb + (2 * kp + 1) * kKS16 + ch0 * 16) = pb0;
            if constexpr (kHG == 1) {
                *(r4d_u32x4*)(kb + (2 * kp) * kKS16 + ch1 * 16)     = pa1;
                *(r4d_u32x4*)(kb + (2 * kp + 1) * kKS16 + ch1 * 16) = pb1;
            }
            if constexpr (ROPE != 0) {
                if (hg == 0 && lane < 8) {
                    const int ch2 = 64 + lane;
                    *(r4d_u32x4*)(kb + (2 * kp) * kKS16 + ch2 * 16)     = pa2;
                    *(r4d_u32x4*)(kb + (2 * kp + 1) * kKS16 + ch2 * 16) = pb2;
                }
            }
        }
        if (ch0 == 0) {
            lds.s_ok[2 * kp]     = oka;
            lds.s_ok[2 * kp + 1] = okb;
            if constexpr (I8_KV) {
                lds.s_ks[2 * kp]     = r4d_lmqa::lmqa_f16_f32((uint16_t)(sca & 0xffffu));
                lds.s_vs[2 * kp]     = r4d_lmqa::lmqa_f16_f32((uint16_t)(sca >> 16));
                lds.s_ks[2 * kp + 1] = r4d_lmqa::lmqa_f16_f32((uint16_t)(scb & 0xffffu));
                lds.s_vs[2 * kp + 1] = r4d_lmqa::lmqa_f16_f32((uint16_t)(scb >> 16));
            }
        }
        store_vt(pa0, pb0, vt_base0);
        if constexpr (kHG == 1) store_vt(pa1, pb1, vt_base1);
        lds_barrier();
        if (kt + 1 < nkt) fetch(kt + 1);

        /* Hoist scale vector loads once per tile and reuse across both QK^T and PV. */
        float sc0v[8], sc1v[8];
        if constexpr (I8_KV) {
            const float4 a0 = *(const float4*)(sc0 + 8 * hh);
            const float4 a1 = *(const float4*)(sc0 + 8 * hh + 4);
            sc0v[0] = a0.x; sc0v[1] = a0.y; sc0v[2] = a0.z; sc0v[3] = a0.w;
            sc0v[4] = a1.x; sc0v[5] = a1.y; sc0v[6] = a1.z; sc0v[7] = a1.w;
            if (ROPE != 0 && sl == 4) {
                const float4 b0 = *(const float4*)(sc1 + 8 * hh);
                const float4 b1 = *(const float4*)(sc1 + 8 * hh + 4);
                sc1v[0] = b0.x; sc1v[1] = b0.y; sc1v[2] = b0.z; sc1v[3] = b0.w;
                sc1v[4] = b1.x; sc1v[5] = b1.y; sc1v[6] = b1.z; sc1v[7] = b1.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) sc1v[e] = sc0v[e];
            }
        }

        /* ---- S^T partial over this wave's 64-dim slice (+ 16 RoPE dims on waves 0..3) */
        r4d_lmqa::v8f_t sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        if constexpr (I8_KV) {
            const unsigned char* ka = kb + n * kKS8 + (sl * kDQ + 8 * hh);
            r4d_lmqa::v8f_t s1;
#pragma unroll
            for (int e = 0; e < 8; ++e) s1[e] = 0.0f;
#pragma unroll
            for (int c = 0; c < 2; ++c)
                sacc = r4d_lmqa::lmqa_wmma_f16(
                    unpack_u2_f16(*(const uint2*)(ka + c * 16)), qf_h[c], sacc);
#pragma unroll
            for (int c = 2; c < kDQ / 16; ++c)
                s1 = r4d_lmqa::lmqa_wmma_f16(
                    unpack_u2_f16(*(const uint2*)(ka + c * 16)), qf_h[c], s1);
#pragma unroll
            for (int e = 0; e < 8; ++e)
                sacc[e] = sacc[e] * sc0v[e] + s1[e] * sc1v[e];
            if constexpr (ROPE != 0) {
                if (sl < 4) {
                    r4d_lmqa::v8f_t sr;
#pragma unroll
                    for (int e = 0; e < 8; ++e) sr[e] = 0.0f;
                    const unsigned char* kr = kb + n * kKS8 + (kD + sl * 16 + 8 * hh);
                    sr = r4d_lmqa::lmqa_wmma_f16(unpack_u2_f16(*(const uint2*)kr), qr_h, sr);
                    const float4 v0 = *(const float4*)(lds.s_vs + 8 * hh);
                    const float4 v1 = *(const float4*)(lds.s_vs + 8 * hh + 4);
                    sacc[0] += sr[0] * v0.x; sacc[1] += sr[1] * v0.y;
                    sacc[2] += sr[2] * v0.z; sacc[3] += sr[3] * v0.w;
                    sacc[4] += sr[4] * v1.x; sacc[5] += sr[5] * v1.y;
                    sacc[6] += sr[6] * v1.z; sacc[7] += sr[7] * v1.w;
                }
            }
        } else {
            const unsigned char* ka = kb + n * kKS16 + (sl * kDQ + 8 * hh) * 2;
#pragma unroll
            for (int c = 0; c < kDQ / 16; ++c)
                sacc = r4d_lmqa::lmqa_wmma_bf16(
                    __builtin_bit_cast(r4d_lmqa::v8s_t, *(const uint4*)(ka + c * 32)), qf[c], sacc);
            if constexpr (ROPE != 0) {
                if (sl < 4) {
                    const unsigned char* kr = kb + n * kKS16 + (kD + sl * 16 + 8 * hh) * 2;
                    sacc = r4d_lmqa::lmqa_wmma_bf16(
                        __builtin_bit_cast(r4d_lmqa::v8s_t, *(const uint4*)kr), qr_f, sacc);
                }
            }
        }
        /* Wait for all waves to finish reading s_k only when s_x aliases s_k. */
        if constexpr (kAliasKX) lds_barrier();
        sx_ptr[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
        sx_ptr[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        lds_barrier();

        float tot[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) tot[e] = sacc[e];
#pragma unroll
        for (int step = 1; step < 8; ++step) {
            const int j = (sl + step) & 7;
            const float4 a = sx_ptr[((hg * 8 + j) * 2 + 0) * 32 + lane];
            const float4 b = sx_ptr[((hg * 8 + j) * 2 + 1) * 32 + lane];
            tot[0] += a.x; tot[1] += a.y; tot[2] += a.z; tot[3] += a.w;
            tot[4] += b.x; tot[5] += b.y; tot[6] += b.z; tot[7] += b.w;
        }

        /* ---- online softmax (log2 domain) */
        float mx = -__builtin_inff();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            tot[e] = lds.s_ok[8 * hh + e] ? tot[e] * sscale : -__builtin_inff();
            mx = __builtin_fmaxf(mx, tot[e]);
        }
        mx = __builtin_fmaxf(mx, r4d_lmqa::lmqa_xor16(mx));
        const float mn = __builtin_fmaxf(m, mx);
        const float corr = mn == -__builtin_inff() ? 1.0f : ex2(m - mn);
        float ps = 0.0f;
        if constexpr (I8_KV) {
            r4d_lmqa::v8h_t pf0, pf1;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = tot[e] == -__builtin_inff() ? 0.0f : ex2(tot[e] - mn);
                ps += pe;
                pf0[e] = (_Float16)(pe * sc0v[e]);
                pf1[e] = (_Float16)(pe * sc1v[e]);
            }
            l = l * corr + ps;
            m = mn;
            if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c) o[c] *= corr;
            }
#pragma unroll
            for (int c = 0; c < 2; ++c)
                o[c] = r4d_lmqa::lmqa_wmma_f16(
                    unpack_u2_f16(*(const uint2*)(va + c * kVaStep)), pf0, o[c]);
#pragma unroll
            for (int c = 2; c < kDQ / 16; ++c)
                o[c] = r4d_lmqa::lmqa_wmma_f16(
                    unpack_u2_f16(*(const uint2*)(va + c * kVaStep)), pf1, o[c]);
        } else {
            r4d_lmqa::v8h_t pf;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = tot[e] == -__builtin_inff() ? 0.0f : ex2(tot[e] - mn);
                pf[e] = (_Float16)pe;
                ps += (float)pf[e];
            }
            l = l * corr + ps;
            m = mn;
            if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c) o[c] *= corr;
            }
#pragma unroll
            for (int c = 0; c < kDQ / 16; ++c)
                o[c] = r4d_lmqa::lmqa_wmma_f16(
                    __builtin_bit_cast(r4d_lmqa::v8h_t, *(const uint4*)(va + c * kVaStep)), pf, o[c]);
        }
    }

    const float lt = l + r4d_lmqa::lmqa_xor16(l);
    float w_out = 1.0f, den = lt;
    if constexpr (SINK != 0) {
        const float sk = SINK == 2
            ? bf16_to_f32(((const uint16_t*)C.sinks)[(long)head * C.sk_s])
            : ((const float*)C.sinks)[(long)head * C.sk_s];
        const float s2 = sk * 1.4426950408889634f;
        const float mf = __builtin_fmaxf(m, s2);
        w_out = ex2(m - mf);
        den = lt * w_out + ex2(s2 - mf);
    }
    const float inv = lt > 0.0f ? w_out / den : 0.0f;
    uint16_t* op = C.out + (long)r * C.o_r + (long)head * C.o_h + sl * kDQ + 8 * hh;
#pragma unroll
    for (int c = 0; c < kDQ / 16; ++c)
        *(uint4*)(op + c * 16) = make_uint4(
            r4d_lmqa::lmqa_pack_bf16(o[c][0] * inv, o[c][1] * inv),
            r4d_lmqa::lmqa_pack_bf16(o[c][2] * inv, o[c][3] * inv),
            r4d_lmqa::lmqa_pack_bf16(o[c][4] * inv, o[c][5] * inv),
            r4d_lmqa::lmqa_pack_bf16(o[c][6] * inv, o[c][7] * inv));
}

} /* namespace */

extern "C" int r4d_rad_dsa_index_store(const RadArgs* a, RadStream s) {
    const RadTensor* k     = r4d_opt(a, 0);
    const RadTensor* ks    = r4d_opt(a, 1);
    const RadTensor* sm    = r4d_opt(a, 2);
    const RadTensor* cache = r4d_opt(a, 3);
    if (!k || !ks || !sm || !cache) return R4D_NO(RAD_E_INVAL);
    if (!is_f8e4m3(k) || !is_f32(ks) || !is_i32(sm) || !is_u8(cache))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t = sm->rank >= 1 ? (long)sm->shape[0] : 0;
    const long M_p = (long)r4d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_p);
    const long n   = (long)r4d_geti_or(a, "n", 0);
    const long bs  = (long)r4d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > INT_MAX - 3 || n != 128 || bs < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (k->rank != 2 || k->shape[0] < M || k->shape[1] != n || k->stride[1] != 1 ||
        k->stride[0] < n)
        return R4D_NO(RAD_E_SHAPE);
    if (ks->rank == 1) {
        if (ks->shape[0] < M || ks->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    } else if (ks->rank == 2) {
        if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1)
            return R4D_NO(RAD_E_SHAPE);
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);

    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 ||
        cache->shape[2] != bs || cache->shape[3] < 132 || (cache->shape[3] % 4) != 0 ||
        cache->stride[3] != 1 || cache->stride[2] < cache->shape[3] ||
        (cache->stride[2] % 4) != 0 || cache->stride[0] < bs * cache->stride[2] ||
        (cache->stride[0] % 4) != 0 || ((uintptr_t)cache->data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    return chain
        ? R4D_EMIT(s, dsa_index_store_kernel<r4dchain>, dim3((unsigned)((M + 3) / 4)), dim3(128), 0,
                   (const uint8_t*)k->data, (const float*)ks->data, (const int32_t*)sm->data,
                   (uint8_t*)cache->data, (int)M, (int)bs, (long)cache->shape[0],
                   (long)k->stride[0], (long)ks->stride[0], (long)sm->stride[0],
                   (long)cache->stride[0], (long)cache->stride[2])
        : R4D_EMIT(s, dsa_index_store_kernel<R4dUnchained>, dim3((unsigned)((M + 3) / 4)), dim3(128), 0,
                   (const uint8_t*)k->data, (const float*)ks->data, (const int32_t*)sm->data,
                   (uint8_t*)cache->data, (int)M, (int)bs, (long)cache->shape[0],
                   (long)k->stride[0], (long)ks->stride[0], (long)sm->stride[0],
                   (long)cache->stride[0], (long)cache->stride[2]);
}

extern "C" int r4d_rad_dsa_token_score(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = r4d_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);

    const long n      = (long)r4d_geti_or(a, "n", 0);
    const long h      = (long)r4d_geti_or(a, "heads", 0);
    const long win    = (long)r4d_geti_or(a, "window", -1);
    const long bs     = (long)r4d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r4d_geti_or(a, "seqs", 0);
    const long part   = (long)r4d_geti_or(a, "row_part", -1);
    const long M_t    = out.rank >= 2 ? (long)out.shape[0] : 0;
    const long M_b    = (long)r4d_geti_or(a, "M", M_t);
    const long M_p    = std::min(M_t, M_b);

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 ||
        (h != 16 && h != 32 && h != 48 && h != 64) || win < 0 || bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return R4D_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R4D_NO(RAD_E_INVAL);
    if (cu_part && !is_i32(cu_part)) return R4D_NO(RAD_E_DTYPE);

    const long rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return R4D_NO(RAD_E_SHAPE);
    const long row0 = part > 0 ? part * rows : 0;

    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 ||
        out.shape[1] > INT_MAX - 31 || out.stride[1] != 1 || out.stride[0] < out.shape[1])
        return R4D_NO(RAD_E_SHAPE);
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX ||
        cache.shape[1] != 1 || cache.shape[2] != bs || cache.shape[3] < 132 ||
        (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] ||
        (cache.stride[2] % 4) != 0 || cache.stride[0] < bs * cache.stride[2] ||
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (out.shape[1] > bt.shape[1] * bs) return R4D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + row0 * q.stride[0];
        qs.data   = (float*)qs.data + row0 * qs.stride[0];
        gate.data = (float*)gate.data + row0 * gate.stride[0];
    }

    const float norm = 1.0f / std::sqrt((float)(h * n));
    const int bs_shift = (bs > 0 && (bs & (bs - 1)) == 0) ? __builtin_ctz((unsigned)bs) : -1;
    TokenScoreMeta m{
        (long)q.stride[0], (long)q.stride[1], (long)qs.stride[0], (long)qs.stride[1],
        (long)gate.stride[0], (long)gate.stride[1], (long)cache.stride[0], (long)cache.stride[2],
        (long)bt.stride[0], (long)bt.stride[1], (long)cu.stride[0], (long)pos.stride[0],
        (long)out.stride[0], (int)rows, (int)out.shape[1], (int)bt.shape[0], (int)cache.shape[0],
        (int)bs, bs_shift, (int)bs - 1, (int)win, (int)row0, norm, 1, 0
    };
    /* A prefill chunk: 16 tiles a block, so the row's queries are staged once a 512 keys. */
    if (rows >= 64) m.kiter = 16;

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(rows);
    if (cu_part) {
        const int rc = chain
            ? R4D_EMIT(s, dsa_rebase_cu_kernel<r4dchain>, dim3(1), dim3(64), 0,
                       (const int32_t*)cu.data, (int32_t*)cu_part->data,
                       (long)cu.stride[0], (long)cu_part->stride[0],
                       (int)cu.shape[0], (int)row0)
            : R4D_EMIT(s, dsa_rebase_cu_kernel<R4dUnchained>, dim3(1), dim3(64), 0,
                       (const int32_t*)cu.data, (int32_t*)cu_part->data,
                       (long)cu.stride[0], (long)cu_part->stride[0],
                       (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

#define TOKEN_SCORE_LAUNCH(HH, TT)                                                               \
    (chain                                                                                       \
        ? R4D_EMIT(s, (dsa_token_score_kernel<HH, TT, r4dchain>),                                \
                   dim3((unsigned)((m.cols + 16 * TT * m.kiter - 1) / (16 * TT * m.kiter)),       \
                        (unsigned)m.rows),                                                       \
                   dim3((unsigned)(HH * 2)), 0, (const uint8_t*)q.data, (const float*)qs.data,   \
                   (const float*)gate.data, (const uint8_t*)cache.data, (const int32_t*)bt.data, \
                   (const int32_t*)pos.data, (const int32_t*)cu.data, (float*)out.data, m)       \
        : R4D_EMIT(s, (dsa_token_score_kernel<HH, TT, R4dUnchained>),                            \
                   dim3((unsigned)((m.cols + 16 * TT * m.kiter - 1) / (16 * TT * m.kiter)),       \
                        (unsigned)m.rows),                                                       \
                   dim3((unsigned)(HH * 2)), 0, (const uint8_t*)q.data, (const float*)qs.data,   \
                   (const float*)gate.data, (const uint8_t*)cache.data, (const int32_t*)bt.data, \
                   (const int32_t*)pos.data, (const int32_t*)cu.data, (float*)out.data, m))
#define TOKEN_SCORE_TILES(HH)                                                                    \
    do {                                                                                         \
        if (m.cols <= 32) return TOKEN_SCORE_LAUNCH(HH, 1);                                      \
        return TOKEN_SCORE_LAUNCH(HH, 2);                                                        \
    } while (0)

    if (h == 64 && !chain && m.rows >= 64 && m.cols > 64 &&
        (((uintptr_t)q.data & 7u) == 0u) && ((m.qr & 7l) == 0l) && ((m.qh & 7l) == 0l)) {
        TokenScoreMeta mq = m;
        mq.kiter = 8; /* 8 tiles x 64 keys = 512 keys/block */
        return R4D_EMIT(s, dsa_token_score_q4_kernel,
                        dim3((unsigned)((mq.cols + 64 * mq.kiter - 1) / (64 * mq.kiter)),
                             (unsigned)((mq.rows + 3) / 4)),
                        dim3(128u), 0, (const uint8_t*)q.data, (const float*)qs.data,
                        (const float*)gate.data, (const uint8_t*)cache.data,
                        (const int32_t*)bt.data, (const int32_t*)pos.data,
                        (const int32_t*)cu.data, (float*)out.data, mq);
    }

    if (h == 16) TOKEN_SCORE_TILES(16);
    if (h == 32) TOKEN_SCORE_TILES(32);
    if (h == 48) TOKEN_SCORE_TILES(48);
    TOKEN_SCORE_TILES(64);
#undef TOKEN_SCORE_TILES
#undef TOKEN_SCORE_LAUNCH
}

extern "C" int r4d_rad_dsa_token_select(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* scores = r4d_opt(a, 0);
    const RadTensor* bt     = r4d_opt(a, 1);
    const RadTensor* pos    = r4d_opt(a, 2);
    const RadTensor* cu     = r4d_opt(a, 3);
    const RadTensor* slots  = r4d_opt(a, 4);
    const RadTensor* length = r4d_opt(a, 5);
    if (!bt || !pos || !cu || !slots || !length) return R4D_NO(RAD_E_INVAL);

    if ((scores && !is_f32(scores)) || !is_i32(bt) || !is_i32(pos) || !is_i32(cu) ||
        !is_i32(slots) || !is_i32(length))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t    = pos->rank >= 1 ? (long)pos->shape[0] : 0;
    const long M_p    = (long)r4d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_p);
    const long topk   = (long)r4d_geti_or(a, "topk", 0);
    const long win    = (long)r4d_geti_or(a, "window", -1);
    const long bs     = (long)r4d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r4d_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > INT_MAX || bt->shape[1] < 1 ||
        bt->stride[1] < 1 || bt->stride[0] < bt->shape[1] * bt->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return R4D_NO(RAD_E_SHAPE);
    if (length->rank != 1 || length->shape[0] < M || length->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (scores && (scores->rank != 2 || scores->shape[0] < M || scores->shape[1] < 1 ||
                   scores->stride[1] != 1 || scores->stride[0] < scores->shape[1]))
        return R4D_NO(RAD_E_SHAPE);

    const long max_tok = bt->shape[1] * bs;
    const long sc_lim  = scores ? std::min<long>(scores->shape[1], max_tok) : max_tok;
    int cap = (M <= kSelMaxM) ? select_lds_cap() : std::min(select_lds_cap(), 4096);
    if ((long)cap > sc_lim) cap = (int)sc_lim;

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    return chain
        ? R4D_EMIT(s, dsa_token_select_kernel<r4dchain>, dim3((unsigned)M), dim3(kSelThreads),
                   (size_t)cap * sizeof(uint32_t),
                   scores ? (const float*)scores->data : nullptr,
                   (const int32_t*)bt->data, (const int32_t*)pos->data,
                   (const int32_t*)cu->data, (int32_t*)slots->data, (int32_t*)length->data,
                   (int)bt->shape[1], (int)bs, (int)topk, (int)win, (int)bt->shape[0],
                   scores ? (int)scores->shape[1] : 0,
                   scores ? (long)scores->stride[0] : 0l,
                   (long)bt->stride[0], (long)bt->stride[1], (long)slots->stride[0],
                   (long)pos->stride[0], (long)cu->stride[0], (long)length->stride[0], cap)
        : R4D_EMIT(s, dsa_token_select_kernel<R4dUnchained>, dim3((unsigned)M), dim3(kSelThreads),
                   (size_t)cap * sizeof(uint32_t),
                   scores ? (const float*)scores->data : nullptr,
                   (const int32_t*)bt->data, (const int32_t*)pos->data,
                   (const int32_t*)cu->data, (int32_t*)slots->data, (int32_t*)length->data,
                   (int)bt->shape[1], (int)bs, (int)topk, (int)win, (int)bt->shape[0],
                   scores ? (int)scores->shape[1] : 0,
                   scores ? (long)scores->stride[0] : 0l,
                   (long)bt->stride[0], (long)bt->stride[1], (long)slots->stride[0],
                   (long)pos->stride[0], (long)cu->stride[0], (long)length->stride[0], cap);
}

extern "C" int64_t r4d_rad_mla_attn_sparse_scratch(const RadArgs* a) {
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    long rows        = (long)r4d_geti_or(a, "M", 0);
    if (rows <= 0 && r4d_opt(a, 0)) rows = (long)r4d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long cap = std::min(rows, (long)kMlaSplitMaxRows);
    return (int64_t)cap * heads * mla_sparse_splits(heads) * kMlaPart * 4;
}

extern "C" int r4d_rad_mla_attn_sparse(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r4d_opt(a, 0);
    const RadTensor* qr    = r4d_opt(a, 1);
    const RadTensor* kv    = r4d_opt(a, 2);
    const RadTensor* slots = r4d_opt(a, 3);
    const RadTensor* len   = r4d_opt(a, 4);
    const RadTensor* sinks = r4d_opt(a, 5);
    const RadTensor* out   = r4d_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return R4D_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M_p   = (long)r4d_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long L     = (long)r4d_geti_or(a, "latent_dim", 0);
    const long R     = (long)r4d_geti_or(a, "rope_dim", 0);
    const long bs    = (long)r4d_geti_or(a, "block_size", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const char* kvd   = r4d_gets(a, "kv_dtype");

    const bool i8_kv = kvd && !std::strcmp(kvd, "i8");
    if (kvd && *kvd && !i8_kv && std::strcmp(kvd, "bf16"))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (R > 0 && !qr) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !(i8_kv ? is_i8(kv) : is_bf16(kv)) ||
        !is_bf16(out) || (R > 0 && !is_bf16(qr)) || !is_i32(slots) || !is_i32(len) ||
        (sinks && !is_f32(sinks) && !is_bf16(sinks)))
        return R4D_NO(RAD_E_DTYPE);

    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || L != kMlaD ||
        (R != 0 && R != kMlaRD) || bs < 1 || bs > 256)
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, qr_r = 0, qr_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat_bf16(q, M, heads, L, &q_r, &q_h)) return R4D_NO(RAD_E_SHAPE);
    if (R > 0 && !parse_head_mat_bf16(qr, M, heads, R, &qr_r, &qr_h)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, L, &o_r, &o_h)) return R4D_NO(RAD_E_SHAPE);

    const long row_elems = L + R + (i8_kv ? 4 : 0);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row_elems || kv->stride[3] != 1 || kv->stride[2] < row_elems ||
        kv->stride[0] < bs * kv->stride[2])
        return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->stride[1] < 1 || slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (sinks && (sinks->rank != 1 || sinks->shape[0] < heads || sinks->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    const long sc_slots = (a && a->scratch) ? (long)(a->scratch_bytes / (kMlaPart * 4)) : 0;
    int splits = mla_sparse_splits(heads);
    if (M * heads * splits > sc_slots) splits = (int)std::max(1l, sc_slots / (M * heads));

    MlaSparseMeta m{};
    m.q         = (const uint16_t*)q->data;
    m.q_rope    = (R > 0) ? (const uint16_t*)qr->data : nullptr;
    m.kv        = kv->data;
    m.slots     = (const int32_t*)slots->data;
    m.len       = (const int32_t*)len->data;
    m.sinks     = sinks ? sinks->data : nullptr;
    m.scratch   = splits > 1 ? a->scratch : nullptr;
    m.out       = (uint16_t*)out->data;
    m.rows      = (int)M;
    m.heads     = (int)heads;
    m.bs        = (int)bs;
    m.max_sel   = (int)slots->shape[1];
    m.splits    = splits;
    m.max_slots = (long)kv->shape[0] * bs;
    m.q_r       = q_r;
    m.q_h       = q_h;
    m.qr_r      = qr_r;
    m.qr_h      = qr_h;
    m.o_r       = o_r;
    m.o_h       = o_h;
    m.kv_p      = (long)kv->stride[0];
    m.kv_t      = (long)kv->stride[2];
    m.sl_r      = (long)slots->stride[0];
    m.sl_c      = (long)slots->stride[1];
    m.ln_s      = (long)len->stride[0];
    m.sk_s      = sinks ? (long)sinks->stride[0] : 0l;
    m.scale     = scale;

    const bool has_rope  = R > 0;
    const bool has_sink  = sinks != nullptr;
    const bool sink_bf16 = sinks && is_bf16(sinks);
    const bool chain     = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);

    /* A prefill chunk: one 16/32/48/64-head WMMA workgroup a row (r4d_latent_mqa_wmma.h). */
    const bool kv_ok = i8_kv
        ? r4d_lmqa::aligned4_b(kv->data, (long)kv->stride[0], (long)kv->stride[2])
        : r4d_lmqa::aligned16(kv->data, (long)kv->stride[0], (long)kv->stride[2]);
    if (!chain && M >= 32 && r4d_lmqa::heads_ok(heads) &&
        (long)kv->shape[0] * bs <= INT_MAX &&
        r4d_lmqa::aligned16(q->data, q_r, q_h) && r4d_lmqa::aligned16(out->data, o_r, o_h) &&
        kv_ok && (!has_rope || r4d_lmqa::aligned16(qr->data, qr_r, qr_h))) {
        auto launch_wmma = [&](auto kv_t) -> int {
            using K = decltype(kv_t);
            constexpr bool kI8 = std::is_same_v<K, int8_t>;
            typename MlaSparseSrc<K>::Meta w{};
            w.c.q      = m.q;
            w.c.q_rope = m.q_rope;
            w.c.out    = m.out;
            w.c.sinks  = m.sinks;
            w.c.q_r    = q_r;  w.c.q_h  = q_h;
            w.c.qr_r   = qr_r; w.c.qr_h = qr_h;
            w.c.o_r    = o_r;  w.c.o_h  = o_h;
            w.c.sk_s   = m.sk_s;
            w.c.scale  = scale;
            w.kv        = (const K*)m.kv;
            w.slots     = m.slots;
            w.len       = m.len;
            w.rows      = (int)M;
            w.bs        = (int)bs;
            w.bs_shift  = (bs > 0 && (bs & (bs - 1)) == 0) ? __builtin_ctz((unsigned)bs) : -1;
            w.bs_mask   = (int)bs - 1;
            w.max_sel   = m.max_sel;
            w.max_slots = (int)m.max_slots;
            w.kv_p = m.kv_p; w.kv_t = m.kv_t; w.sl_r = m.sl_r; w.sl_c = m.sl_c; w.ln_s = m.ln_s;
            auto wl = [&](auto hh, auto rp, auto sk) -> int {
                constexpr int HH = decltype(hh)::value, RP = decltype(rp)::value, SK = decltype(sk)::value;
                return R4D_EMIT(s, (r4d_lmqa::latent_mqa_wmma<MlaSparseSrc<K>, HH, RP, SK, kI8>),
                                dim3((unsigned)M), dim3(r4d_lmqa::wmma_threads(HH)), 0, w);
            };
            auto ww8 = [&](auto hh, auto rp, auto sk) -> int {
                constexpr int HH = decltype(hh)::value, RP = decltype(rp)::value, SK = decltype(sk)::value;
                return R4D_EMIT(s, (mla_attn_sparse_wmma_w8<K, HH, RP, SK, kI8>),
                                dim3((unsigned)M), dim3((HH / 16) * 256), 0, w);
            };
            auto wh = [&](auto rp, auto sk) -> int {
                if (heads == 16) return ww8(std::integral_constant<int, 16>{}, rp, sk);
                if (heads == 32) return ww8(std::integral_constant<int, 32>{}, rp, sk);
                if (heads == 48) return wl(std::integral_constant<int, 48>{}, rp, sk);
                return wl(std::integral_constant<int, 64>{}, rp, sk);
            };
            using R0 = std::integral_constant<int, 0>;
            using R64 = std::integral_constant<int, 64>;
            using S0 = std::integral_constant<int, 0>;
            using S1 = std::integral_constant<int, 1>;
            using S2 = std::integral_constant<int, 2>;
            if (has_rope) return !has_sink ? wh(R64{}, S0{}) : sink_bf16 ? wh(R64{}, S2{}) : wh(R64{}, S1{});
            return !has_sink ? wh(R0{}, S0{}) : sink_bf16 ? wh(R0{}, S2{}) : wh(R0{}, S1{});
        };
        if (i8_kv) return launch_wmma(int8_t{});
        return launch_wmma(uint16_t{});
    }

    const dim3 agrid((unsigned)M, (unsigned)((heads + 3) / 4), (unsigned)splits);
    const dim3 mgrid((unsigned)M, (unsigned)((heads + 3) / 4));

    auto launch = [&](auto kv_t, auto rp, auto hs, auto sb) -> int {
        using K = decltype(kv_t);
        constexpr bool HR = decltype(rp)::value;
        constexpr bool HS = decltype(hs)::value;
        constexpr bool SB = decltype(sb)::value;
        if (chain) {
            const int rc = R4D_EMIT(s, (attend_mla_sparse<K, HR, HS, SB, r4dchain>), agrid, dim3(128), 0, m);
            if (rc != RAD_OK || splits <= 1) return rc;
            return R4D_EMIT(s, (merge_mla_sparse<HS, SB, r4dchain>), mgrid, dim3(128), 0, m);
        }
        const int rc = R4D_EMIT(s, (attend_mla_sparse<K, HR, HS, SB, R4dUnchained>), agrid, dim3(128), 0, m);
        if (rc != RAD_OK || splits <= 1) return rc;
        return R4D_EMIT(s, (merge_mla_sparse<HS, SB, R4dUnchained>), mgrid, dim3(128), 0, m);
    };

    auto dispatch = [&](auto kv_t) -> int {
        if (has_rope) {
            if (!has_sink) return launch(kv_t, std::true_type{}, std::false_type{}, std::false_type{});
            if (sink_bf16) return launch(kv_t, std::true_type{}, std::true_type{}, std::true_type{});
            return launch(kv_t, std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (!has_sink) return launch(kv_t, std::false_type{}, std::false_type{}, std::false_type{});
            if (sink_bf16) return launch(kv_t, std::false_type{}, std::true_type{}, std::true_type{});
            return launch(kv_t, std::false_type{}, std::true_type{}, std::false_type{});
        }
    };
    if (i8_kv) return dispatch(int8_t{});
    return dispatch(uint16_t{});
}
