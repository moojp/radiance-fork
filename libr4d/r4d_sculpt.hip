// R4D Sculpt-E sparse prefill selection (sculpt_select): the selection half
// of sculpt_attn, split out so selection and attention are timed and
// verified independently (sculpt-radiance DECISIONS.md D-004).
//
// Two kernels, both correctness-first (scalar loads, shared-memory
// reductions, exact tie-breaking to match libref/ref_sculpt_split.cpp):
//
//   sculpt_hot_kernel     one block per (segment, kv head, sequence):
//                         the page_size*hot_pages keys farthest from the
//                         segment mean, written ascending by position.
//   sculpt_expand_kernel  one block per (query page, kv head, sequence):
//                         the top-x_t far pages by query/key page
//                         representative score, written ascending.
//
// Geometry served: head_dim 128, gqa 16, paged block 16, bf16 queries,
// bf16 or int8 KV cache (the two production configs). The row's
// constraints gate on exactly this; other geometries fall back to libref
// / libavx. Segment = seg_pages pages of page_size tokens (4096 at the
// defaults), selection dense below dense_kv_threshold.
//
// The expansion hash draw uses the GLOBAL kv-head index
// (a->rank * kv_heads + kh): under TP sharding this rank sees only its
// own heads, and a rank-local index would draw differently per rank
// (the bug SC-012 caught in the spec reference).

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kHd = 128;        /* head_dim this unit serves */
constexpr int kThreads = 128;   /* one thread per head dim */
/* Expansion candidate budget: shared scores/valid/taken_bits cover
 * 8192 candidate pages = the full 1M-token context (8192 pages of
 * 128, minus the 32 header pages). Query pages whose candidate set
 * exceeds this still return with sel_count=0 (see ncand guard). */
constexpr int kMaxCand = 8192;

/* Bit-exact with upstream kernel/sculpt_ref.py::hash32. */
__device__ __forceinline__ uint32_t sculpt_hash32(int64_t seed, int64_t g, int64_t t) {
    uint32_t h = (uint32_t)((seed * 0x1E3779B1LL + g * 0x05EBCA77LL +
                             t * 0x42B2AE3DLL + 0x27D4EB2FL) & 0xFFFFFFFFLL);
    h ^= h >> 15;
    h = h * 0x2C1B3C6Du;
    h ^= h >> 12;
    h = h * 0x297A2D39u;
    h ^= h >> 15;
    return h;
}

/* (query rep, key rep): 0 mean, 1 peak, 2 outlier. */
constexpr int kPairs[8][2] = {{0, 1}, {1, 0}, {1, 1}, {1, 2},
                              {2, 1}, {0, 2}, {2, 0}, {2, 2}};

/* Half-precision to float, device-side (rad_f16_to_f32 is host-only). */
__device__ __forceinline__ float sculpt_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            uint32_t m = mant;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            bits = sign | ((uint32_t)(e + 127) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

/* One dequantized K element (half 0) at absolute position `pos` of
 * sequence `s`, KV head `kh`. Unmapped blocks read as zero. `kv` is the
 * raw cache pointer; for the int8 cache it is the byte pointer and
 * `sd` is 1, for bf16 it is the uint16 pointer. */
__device__ __forceinline__ float sculpt_k_elem(const void* kv, bool i8,
                                               int64_t sb, int64_t sh, int64_t so, int64_t sd,
                                               const int32_t* bt, int64_t bt_rs, int64_t bt_cs,
                                               int64_t s, int64_t kh, int64_t pos, int64_t d,
                                               float kds) {
    const int64_t blk = bt[s * bt_rs + (pos / 16) * bt_cs];
    if (blk < 0) return 0.0f;
    const int64_t row = blk * sb + kh * sh + (pos % 16) * so;
    if (i8) {
        const int8_t code = ((const int8_t*)kv)[row + d];
        const uint16_t h = ((const uint16_t*)((const uint8_t*)kv + row + 2 * kHd))[0];
        return (float)code * sculpt_f16_to_f32(h);
    }
    return bf16_to_f32(((const uint16_t*)kv)[row + d * sd]) * kds;
}

/* Block-reduce (value, index) picking the larger value, ties to the
 * smaller index. All kThreads threads participate; the winner is left
 * in shared `win_val`/`win_idx` after __syncthreads. */
__device__ __forceinline__ void sculpt_block_argmax(float val, int idx, float* win_val,
                                                    int* win_idx, float* warp_val, int* warp_idx) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffull, val, o);
        const int oi = __shfl_xor_sync(0xffffffffull, idx, o);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    if (lane == 0) { warp_val[warp] = val; warp_idx[warp] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = warp_val[0];
        int bi = warp_idx[0];
        for (int w = 1; w < 4; ++w)
            if (warp_val[w] > bv || (warp_val[w] == bv && warp_idx[w] < bi)) {
                bv = warp_val[w]; bi = warp_idx[w];
            }
        *win_val = bv;
        *win_idx = bi;
    }
    __syncthreads();
}

/* Phase C reset: one block per sequence. When a new request starts at
 * chunk 0 (q_start == 0) or ctx shrinks below the previous chunk's ctx,
 * clear this layer's hot/rep done flags for the sequence so stale
 * cached reps from a previous request in the same slot are never
 * reused. Stream-ordered before hot/expand in the same launch. */
__global__ void sculpt_reset_kernel(const int32_t* __restrict__ su,
                                    const int32_t* __restrict__ cu,
                                    int32_t* __restrict__ prev_ctx,
                                    int32_t* __restrict__ hot_done,
                                    int32_t* __restrict__ rep_done,
                                    int64_t layer_ord, int64_t n_seq_dim,
                                    int64_t kv_heads_dim, int64_t max_seg,
                                    int64_t max_page) {
    const int64_t s = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t ctx = su[s];
    const int64_t qlen = cu[s + 1] - cu[s];
    const int64_t q_start = ctx - qlen;
    const int64_t prev = prev_ctx[layer_ord * n_seq_dim + s];
    /* Contiguous chunks set prev == q_start on the previous Sculpt
     * chunk, so prev != q_start means this is a new request (or a
     * non-contiguous jump) whose stale done flags must not be reused --
     * even when ctx > prev, which the ctx < prev test alone misses. */
    if (q_start == 0 || ctx < prev || prev != q_start) {
        for (int64_t idx = tid; idx < kv_heads_dim * max_seg; idx += blockDim.x)
            hot_done[((layer_ord * n_seq_dim + s) * kv_heads_dim) * max_seg + idx] = 0;
        for (int64_t idx = tid; idx < kv_heads_dim * max_page; idx += blockDim.x)
            rep_done[((layer_ord * n_seq_dim + s) * kv_heads_dim) * max_page + idx] = 0;
    }
    if (tid == 0) prev_ctx[layer_ord * n_seq_dim + s] = (int32_t)ctx;
}

__global__ void sculpt_hot_kernel(const void* __restrict__ kv, bool i8,
                                  int64_t sb, int64_t sh, int64_t so, int64_t sd,
                                  const int32_t* __restrict__ bt, int64_t bt_rs, int64_t bt_cs,
                                  const int32_t* __restrict__ su,
                                  const float* __restrict__ kdes, int64_t kdes_rs, int64_t kdes_cs,
                                  int32_t* __restrict__ hot_out, int64_t ho_rs, int64_t ho_cs,
                                  int64_t page_size, int64_t seg_pages, int64_t hot_pages,
                                  int64_t dense_thr, int64_t max_seg,
                                  int32_t* __restrict__ hot_cache, int64_t hc_rs, int64_t hc_cs,
                                  int32_t* __restrict__ hot_done, int64_t layer_ord,
                                  int64_t n_seq_dim, int64_t kv_heads_dim, bool cache_on) {
    const int64_t seg = blockIdx.x, kh = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x;
    const int64_t N = page_size * seg_pages;
    const int64_t nh = page_size * hot_pages;
    const int64_t base = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
    auto write_hot = [&](int64_t i, int32_t v) {
        hot_out[base + i * ho_cs] = v;
    };
    const int64_t ctx = su[s];
    const int64_t hd_idx = ((layer_ord * n_seq_dim + s) * kv_heads_dim + kh) * max_seg + seg;
    if (cache_on && hot_done[hd_idx] != 0) {
        /* Finalised segment already computed for this layer: materialise
         * hot_out from the per-layer cache, skipping the argmax. */
        const int64_t hc_base = ((layer_ord * n_seq_dim + s) * kv_heads_dim + kh) * max_seg * hc_rs;
        if (tid < nh) hot_out[base + tid * ho_cs] = hot_cache[hc_base + seg * hc_rs + tid * hc_cs];
        return;
    }
    if (seg == 0 || seg >= max_seg || (seg + 1) * N > ctx || ctx <= dense_thr) {
        if (tid == 0)
            for (int64_t i = 0; i < nh; ++i) write_hot(i, -1);
        return;
    }
    const float kds = kdes ? kdes[s * kdes_rs + kh * kdes_cs] : 1.0f;
    __shared__ float mean[kHd];
    __shared__ float dist[4096];
    __shared__ char taken[4096];
    __shared__ float win_val;
    __shared__ int win_idx;
    __shared__ float arg_warp_val[4];
    __shared__ int arg_warp_idx[4];
    /* Segment mean, one dim per thread. */
    float acc = 0.0f;
    for (int64_t i = 0; i < N; ++i)
        acc += sculpt_k_elem(kv, i8, sb, sh, so, sd, bt, bt_rs, bt_cs, s, kh, seg * N + i, tid, kds);
    mean[tid] = acc / (float)N;
    __syncthreads();
    /* Squared distance of every key to the mean. */
    for (int64_t i = tid; i < N; i += kThreads) {
        float d2 = 0.0f;
        for (int64_t d = 0; d < kHd; ++d) {
            const float diff = sculpt_k_elem(kv, i8, sb, sh, so, sd, bt, bt_rs, bt_cs, s, kh,
                                             seg * N + i, d, kds) - mean[d];
            d2 += diff * diff;
        }
        dist[i] = d2;
    }
    for (int64_t i = tid; i < 4096; i += kThreads) taken[i] = 0;
    __syncthreads();
    /* Top-nh by (distance desc, position asc), one block reduction per rank. */
    for (int64_t r = 0; r < nh; ++r) {
        float bv = -INFINITY;
        int bi = INT32_MAX;
        for (int64_t i = tid; i < N; i += kThreads)
            if (!taken[i] && (dist[i] > bv || (dist[i] == bv && (int64_t)i < bi))) {
                bv = dist[i]; bi = (int)i;
            }
        sculpt_block_argmax(bv, bi, &win_val, &win_idx, arg_warp_val, arg_warp_idx);
        if (tid == 0) taken[win_idx] = 1;
        __syncthreads();
    }
    /* Write ascending by position, as the oracle does. */
    if (tid == 0) {
        int64_t w = 0;
        for (int64_t i = 0; i < N && w < nh; ++i)
            if (taken[i]) write_hot(w++, (int32_t)i);
        for (; w < nh; ++w) write_hot(w, -1);
        if (cache_on) {
            const int64_t hc_base = ((layer_ord * n_seq_dim + s) * kv_heads_dim + kh) * max_seg * hc_rs;
            for (int64_t i = 0; i < nh; ++i)
                hot_cache[hc_base + seg * hc_rs + i * hc_cs] = hot_out[base + i * ho_cs];
            hot_done[hd_idx] = 1;
        }
    }
}

__global__ void sculpt_expand_kernel(const __hip_bfloat16* __restrict__ q,
                                     int64_t q_rs, int64_t q_hs, int64_t q_ds,
                                     const void* __restrict__ kv, bool i8,
                                     int64_t sb, int64_t sh, int64_t so, int64_t sd,
                                     const int32_t* __restrict__ bt, int64_t bt_rs, int64_t bt_cs,
                                     const int32_t* __restrict__ su,
                                     const int32_t* __restrict__ cu,
                                     const float* __restrict__ kdes, int64_t kdes_rs, int64_t kdes_cs,
                                     const int32_t* __restrict__ hot_in, int64_t ho_rs, int64_t ho_cs,
                                     int32_t* __restrict__ sel_pages, int64_t sp_rs, int64_t sp_cs,
                                     int32_t* __restrict__ sel_count, int64_t sc_rs,
                                     int64_t page_size, int64_t seg_pages, int64_t hot_pages,
                                     int64_t local_pages, int64_t x_permille, int64_t f_per1024,
                                     int64_t seed, int64_t dense_thr, int64_t gqa, int64_t rank,
                                     int64_t max_page, int64_t max_sel, int64_t max_seg,
                                     float* __restrict__ rep_cache, int64_t rc_rs, int64_t rc_cs,
                                     int32_t* __restrict__ rep_done, int64_t layer_ord,
                                     int64_t n_seq_dim, int64_t kv_heads_dim, bool cache_on) {
    const int64_t t = blockIdx.x, kh = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x;
    const int64_t BN = page_size, G = seg_pages, N = BN * G;
    const int64_t pbase = ((s * gridDim.y + kh) * max_page + t) * sp_rs;
    const int64_t cbase = ((s * gridDim.y + kh) * max_page + t) * sc_rs;
    auto write_page = [&](int64_t i, int32_t v) { sel_pages[pbase + i * sp_cs] = v; };
    const int64_t ctx = su[s];
    int64_t qlen, qbase;
    if (cu) {
        qbase = cu[s];
        qlen = cu[s + 1] - qbase;
    } else {
        qlen = 0;  /* filled by the caller through cu only for this kernel */
        qbase = 0;
    }
    const int64_t q_start = ctx - qlen;
    const bool sparse_call = ctx > dense_thr;
    if (tid == 0) {
        for (int64_t i = 0; i < max_sel; ++i) write_page(i, -1);
        sel_count[cbase] = 0;
    }
    if (!sparse_call || t < q_start / BN || t > (ctx - 1) / BN) return;
    const int64_t Lp = (max(t - local_pages, (int64_t)0) / G) * G;
    const int64_t used = max(Lp / G - 1, (int64_t)0);
    if (used <= 0) return;
    if ((sculpt_hash32(seed, rank * gridDim.y + kh, t) % 1024) >= (uint32_t)f_per1024) return;

    const float kds = kdes ? kdes[s * kdes_rs + kh * kdes_cs] : 1.0f;
    const int64_t r_lo = max(t * BN, q_start), r_hi = min((t + 1) * BN, ctx);
    __shared__ float qr[3 * kHd];
    __shared__ float kr[3 * kHd];
    __shared__ float win_val;
    __shared__ int win_idx;
    __shared__ float arg_warp_val[4];
    __shared__ int arg_warp_idx[4];
    __shared__ float scores[kMaxCand];
    __shared__ char valid[kMaxCand];
    __shared__ char hot_page[128];
    __shared__ int64_t n_nonhot;
    __shared__ int64_t nvalid_sh;  /* nvalid is tid-0-local; publish for xt */
    __shared__ uint64_t taken_bits[kMaxCand / 64];  /* top-xt mask: kMaxCand candidates */
    __shared__ float top_bv[128];
    __shared__ int top_bi[128];

    /* Query-page representatives over (r_lo..r_hi) x gqa heads. */
    {
        float acc = 0.0f;
        for (int64_t pos = r_lo; pos < r_hi; ++pos)
            for (int64_t h = 0; h < gqa; ++h)
                acc += __bfloat162float(q[(qbase + pos - q_start) * q_rs + (kh * gqa + h) * q_hs + tid * q_ds]);
        qr[tid] = acc / (float)((r_hi - r_lo) * gqa);
        __syncthreads();
        float best_pk = -INFINITY, best_ot = -INFINITY;
        int bi_pk = INT32_MAX, bi_ot = INT32_MAX;
        /* Stride over (pos, h) pairs: each pair's dot/sq still sums
         * d = 0..127 ascending, and the block argmax keeps the
         * smallest-li tie-break, so the result is bit-identical. */
        for (int64_t li = tid; li < (r_hi - r_lo) * gqa; li += kThreads) {
            const int64_t pos = r_lo + li / gqa, h = li % gqa;
            float dot = 0.0f, sq = 0.0f;
            for (int64_t d = 0; d < kHd; ++d) {
                const float x = __bfloat162float(q[(qbase + pos - q_start) * q_rs + (kh * gqa + h) * q_hs + d * q_ds]);
                dot += x * qr[d];
                const float diff = x - qr[d];
                sq += diff * diff;
            }
            if (dot > best_pk || (dot == best_pk && li < bi_pk)) { best_pk = dot; bi_pk = (int)li; }
            if (sq > best_ot || (sq == best_ot && li < bi_ot)) { best_ot = sq; bi_ot = (int)li; }
        }
        sculpt_block_argmax(best_pk, bi_pk, &win_val, &win_idx, arg_warp_val, arg_warp_idx);
        const int pk = win_idx;
        sculpt_block_argmax(best_ot, bi_ot, &win_val, &win_idx, arg_warp_val, arg_warp_idx);
        const int ot = win_idx;
        if (tid < kHd) {
            const int64_t ppk = r_lo + pk / gqa, hpk = pk % gqa;
            const int64_t pot = r_lo + ot / gqa, hot_ = ot % gqa;
            qr[kHd + tid] = __bfloat162float(q[(qbase + ppk - q_start) * q_rs + (kh * gqa + hpk) * q_hs + tid * q_ds]);
            qr[2 * kHd + tid] = __bfloat162float(q[(qbase + pot - q_start) * q_rs + (kh * gqa + hot_) * q_hs + tid * q_ds]);
        }
        __syncthreads();
    }

    /* Candidate pages G..Lp-1: key reps over non-hot rows, then score. */
    const int64_t ncand = Lp - G;
    if (ncand > kMaxCand) return;  /* row gates ctx; shared budget is kMaxCand pages */
    int64_t nvalid = 0;
    for (int64_t ci = 0; ci < ncand; ++ci) {
        const int64_t p = G + ci;
        const int64_t seg = p / G, poff = (p % G) * BN;
        const int64_t rd_idx = ((layer_ord * n_seq_dim + s) * kv_heads_dim + kh) * max_page + p;
        const bool cached = cache_on && rep_done[rd_idx] != 0;
        if (cached) {
            /* Page rep cached for this layer: parent segment was finalised
             * before caching (candidate pages are < Lp, segment-aligned),
             * so the hot mask cannot change. The parallel scoring phase
             * streams the reps from rep_cache directly, so no shared
             * staging is needed here; the loop tail only records
             * validity. */
        } else {
            if (tid < BN) hot_page[tid] = 0;
            __syncthreads();
            if (tid == 0) {
                const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
                for (int64_t i = 0; i < BN * hot_pages; ++i) {
                    const int32_t li = hot_in[hbase + i * ho_cs];
                    if (li >= 0 && li < N && (li >= poff && li < poff + BN))
                        hot_page[li - poff] = 1;
                }
            }
            __syncthreads();
            float acc = 0.0f;
            /* Mean for dim `tid`: sum over ALL non-hot rows, not a stride. */
            for (int64_t i = 0; i < BN; ++i)
                if (!hot_page[i])
                    acc += sculpt_k_elem(kv, i8, sb, sh, so, sd, bt, bt_rs, bt_cs, s, kh, p * BN + i, tid, kds);
            /* cnt is per-thread; the mean needs the global count. */
            if (tid == 0) {
                int64_t c = 0;
                for (int64_t i = 0; i < BN; ++i) if (!hot_page[i]) ++c;
                n_nonhot = c;
            }
            __syncthreads();
            if (n_nonhot == 0) { valid[ci] = 0; scores[ci] = -INFINITY; __syncthreads(); continue; }
            /* Mean needs a sum over threads: each thread summed only its own
             * rows for dim `tid`, so acc is already the per-dim sum. */
            kr[tid] = acc / (float)n_nonhot;
            __syncthreads();
            float best_pk = -INFINITY, best_ot = -INFINITY;
            int bi_pk = INT32_MAX, bi_ot = INT32_MAX;
            for (int64_t i = tid; i < BN; i += kThreads)
                if (!hot_page[i]) {
                    float dot = 0.0f, sq = 0.0f;
                    for (int64_t d = 0; d < kHd; ++d) {
                        const float x = sculpt_k_elem(kv, i8, sb, sh, so, sd, bt, bt_rs, bt_cs, s, kh,
                                                      p * BN + i, d, kds);
                        dot += x * kr[d];
                        const float diff = x - kr[d];
                        sq += diff * diff;
                    }
                    if (dot > best_pk || (dot == best_pk && i < bi_pk)) { best_pk = dot; bi_pk = (int)i; }
                    if (sq > best_ot || (sq == best_ot && i < bi_ot)) { best_ot = sq; bi_ot = (int)i; }
                }
            sculpt_block_argmax(best_pk, bi_pk, &win_val, &win_idx, arg_warp_val, arg_warp_idx);
            const int pk = win_idx;
            sculpt_block_argmax(best_ot, bi_ot, &win_val, &win_idx, arg_warp_val, arg_warp_idx);
            const int ot = win_idx;
            if (tid < kHd) {
                kr[kHd + tid] = sculpt_k_elem(kv, i8, sb, sh, so, sd, bt, bt_rs, bt_cs, s, kh,
                                              p * BN + pk, tid, kds);
                kr[2 * kHd + tid] = sculpt_k_elem(kv, i8, sb, sh, so, sd, bt, bt_rs, bt_cs, s, kh,
                                                  p * BN + ot, tid, kds);
                /* Stage every freshly built rep into rep_cache so the
                 * parallel scoring phase can read all candidates from
                 * one place. Reuse across chunks is still gated by
                 * rep_done, which is set only for finalised parent
                 * segments ((seg+1)*N <= ctx); an open-segment rep
                 * staged here is never reused. */
                if (cache_on) {
                    const int64_t rc_base = ((layer_ord * n_seq_dim + s) * kv_heads_dim + kh) * max_page * rc_rs;
                    rep_cache[rc_base + p * rc_rs + tid * rc_cs] = kr[tid];
                    rep_cache[rc_base + p * rc_rs + (kHd + tid) * rc_cs] = kr[kHd + tid];
                    rep_cache[rc_base + p * rc_rs + (2 * kHd + tid) * rc_cs] = kr[2 * kHd + tid];
                }
            }
        }
        __syncthreads();
        if (cache_on) {
            /* Scoring is deferred to the parallel phase below, which
             * streams every candidate's reps from rep_cache. Here only
             * record validity and (for freshly built reps of finalised
             * parent segments) mark the page reusable. */
            if (tid == 0) {
                valid[ci] = 1;
                ++nvalid;
                if (!cached && sparse_call && (seg + 1) * N <= ctx) rep_done[rd_idx] = 1;
            }
        } else if (tid == 0) {
            float best = -INFINITY;
            for (const auto& pr : kPairs) {
                float dot = 0.0f;
                for (int64_t d = 0; d < kHd; ++d)
                    dot += qr[pr[0] * kHd + d] * kr[pr[1] * kHd + d];
                if (dot > best) best = dot;
            }
            scores[ci] = best;
            valid[ci] = 1;
            ++nvalid;
        }
        /* Fence global rep_cache writes before the barrier that
         * releases the parallel scoring phase below. */
        if (cache_on) __threadfence_block();
        __syncthreads();
    }
    if (tid == 0) nvalid_sh = nvalid;
    __syncthreads();
    if (cache_on) {
        /* Parallel scoring: one candidate per thread, each thread
         * summing d = 0..127 ascending in f32 and taking the strict->
         * max over kPairs in order -- bit-identical scores[ci] to the
         * serial tid-0 loop, with 128-way parallelism. */
        for (int64_t ci = tid; ci < ncand; ci += kThreads) {
            if (!valid[ci]) continue;
            const int64_t p = G + ci;
            const int64_t rc_base = ((layer_ord * n_seq_dim + s) * kv_heads_dim + kh) * max_page * rc_rs;
            float best = -INFINITY;
            for (const auto& pr : kPairs) {
                float dot = 0.0f;
                for (int64_t d = 0; d < kHd; ++d)
                    dot += qr[pr[0] * kHd + d] *
                           rep_cache[rc_base + p * rc_rs + (pr[1] * kHd + d) * rc_cs];
                if (dot > best) best = dot;
            }
            scores[ci] = best;
        }
        __syncthreads();
    }
    /* Cap at max_sel too: the oracle stops at max_sel entries, and
     * writing past it would spill into the next query page's row. */
    const int64_t xt = min(min((x_permille * (t + 1) + 500) / 1000, nvalid_sh), max_sel);
    if (xt <= 0) return;
    /* Parallel top-xt: each round every thread scans its strided
     * candidates (the parallel part), publishes its local best to
     * shared, and thread 0 reduces the 128 entries in ascending
     * thread order with strict > and tie-to-smaller-ci -- the same
     * order as the serial loop. The taken mask lives in LDS as
     * kMaxCand/64 uint64_t words instead of thread-0 private memory. */
    if (tid < kMaxCand / 64) taken_bits[tid] = 0;
    __syncthreads();
    for (int64_t r = 0; r < xt; ++r) {
        float bv = -INFINITY;
        int bi = INT32_MAX;
        for (int64_t ci = tid; ci < ncand; ci += kThreads)
            if (valid[ci] && !((taken_bits[ci >> 6] >> (ci & 63)) & 1ull) &&
                (bi == INT32_MAX || scores[ci] > bv ||
                 (scores[ci] == bv && ci < bi))) {
                bv = scores[ci]; bi = (int)ci;
            }
        top_bv[tid] = bv;
        top_bi[tid] = bi;
        __syncthreads();
        if (tid == 0) {
            float bv2 = -INFINITY;
            int bi2 = INT32_MAX;
            for (int j = 0; j < kThreads; ++j)
                if (top_bi[j] != INT32_MAX &&
                    (bi2 == INT32_MAX || top_bv[j] > bv2 ||
                     (top_bv[j] == bv2 && top_bi[j] < bi2))) {
                    bv2 = top_bv[j]; bi2 = top_bi[j];
                }
            taken_bits[bi2 >> 6] |= (1ull << (bi2 & 63));
        }
        __syncthreads();
    }
    if (tid == 0) {
        int64_t w = 0;
        for (int64_t ci = 0; ci < ncand && w < xt; ++ci)
            if ((taken_bits[ci >> 6] >> (ci & 63)) & 1ull) write_page(w++, (int32_t)(G + ci));
        const int64_t nsel = w;
        for (; w < max_sel; ++w) write_page(w, -1);
        sel_count[cbase] = (int32_t)nsel;
    }
}

}  // namespace

extern "C" int r4d_rad_sculpt_select(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q = r4d_opt(a, 0);
    const RadTensor* kv = r4d_opt(a, 1);
    const RadTensor* bt = r4d_opt(a, 2);
    const RadTensor* su = r4d_opt(a, 3);
    const RadTensor* kdes = r4d_opt(a, 4);
    const RadTensor* cus = r4d_opt(a, 5);
    const RadTensor* hot_out = r4d_opt(a, 6);
    const RadTensor* sel_pages = r4d_opt(a, 7);
    const RadTensor* sel_count = r4d_opt(a, 8);
    /* Phase C per-layer caches (optional, all-or-none): 9 hot_cache,
     * 10 hot_done, 11 rep_cache, 12 rep_done, 13 prev_ctx. The arch
     * declares one set per full layer, so layer_ord is always 0 and the
     * buffers are sliced to this step's n_seq by brows(). */
    const RadTensor* hot_cache = a->n_t > 9 ? r4d_opt(a, 9) : nullptr;
    const RadTensor* hot_done  = a->n_t > 10 ? r4d_opt(a, 10) : nullptr;
    const RadTensor* rep_cache = a->n_t > 11 ? r4d_opt(a, 11) : nullptr;
    const RadTensor* rep_done  = a->n_t > 12 ? r4d_opt(a, 12) : nullptr;
    const RadTensor* prev_ctx  = a->n_t > 13 ? r4d_opt(a, 13) : nullptr;
    const bool cache_on = hot_cache && hot_done && rep_cache && rep_done && prev_ctx;
    if (!q || !kv || !bt || !su || !hot_out || !sel_pages || !sel_count) return R4D_NO(RAD_E_INVAL);
    if ((hot_cache || hot_done || rep_cache || rep_done || prev_ctx) && !cache_on)
        return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || kv->rank != 4 || bt->dtype != RAD_I32 ||
        su->dtype != RAD_I32 || hot_out->dtype != RAD_I32 || sel_pages->dtype != RAD_I32 ||
        sel_count->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const bool i8 = kv->dtype == RAD_I8;
    if (!i8 && kv->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long long head_dim = r4d_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const long long gqa = r4d_geti_or(a, "gqa", 1);
    const long long block_size = r4d_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const long long page_size = r4d_geti_or(a, "page_size", 128);
    const long long seg_pages = r4d_geti_or(a, "seg_pages", 32);
    const long long hot_pages = r4d_geti_or(a, "hot_pages", 1);
    const long long local_pages = r4d_geti_or(a, "local_pages", 8);
    const long long x_permille = r4d_geti_or(a, "x_permille", 60);
    const long long f_per1024 = r4d_geti_or(a, "f_per1024", 512);
    const long long seed = r4d_geti_or(a, "seed", 0);
    const long long dense_thr = r4d_geti_or(a, "dense_kv_threshold", 16384);
    if (head_dim != kHd || gqa != 16 || block_size != 16 || page_size <= 0 || seg_pages <= 0 ||
        hot_pages < 0 || local_pages < 0 || x_permille < 0 || x_permille > 1000 ||
        f_per1024 < 0 || f_per1024 > 1024 || dense_thr < 0) return R4D_NO(RAD_E_SHAPE);
    if (page_size * seg_pages > 4096 || page_size * hot_pages > 4096) return R4D_NO(RAD_E_SHAPE);
    const long long kv_heads = kv->shape[1];
    /* q is rank 3 [rows, heads, dim] from the device test, or rank 2
     * [rows, heads*dim] as the arch issues it (brows over a flat buffer). */
    const long long q_ds = q->rank >= 2 ? q->stride[q->rank - 1] : 1;
    const long long q_rs = q->rank >= 3 ? q->stride[q->rank - 3]
                                        : (q->rank == 2 ? q->shape[1] * q_ds : 0);
    const long long q_hs = q->rank >= 3 ? q->stride[q->rank - 2] : kHd * q_ds;
    if (kv_heads <= 0 || q->rank < 2 || q->rank > 3 ||
        (q->rank == 3 && q->shape[q->rank - 2] != gqa * kv_heads) ||
        (q->rank == 2 && q->shape[1] != gqa * kv_heads * kHd))
        return R4D_NO(RAD_E_SHAPE);
    if (i8) {
        if (kv->shape[3] != 2 * kHd + 4 || kv->stride[3] != 1) return R4D_NO(RAD_E_SHAPE);
    } else if (kv->shape[3] < 2 * kHd) return R4D_NO(RAD_E_SHAPE);
    const long long n_seq = r4d_numel(su);
    if (n_seq <= 0 || hot_out->rank != 4 || sel_pages->rank != 4 || sel_count->rank != 3)
        return R4D_NO(RAD_E_SHAPE);
    if (hot_out->shape[0] < n_seq || hot_out->shape[1] < kv_heads ||
        sel_pages->shape[0] < n_seq || sel_pages->shape[1] < kv_heads ||
        sel_count->shape[0] < n_seq || sel_count->shape[1] < kv_heads)
        return R4D_NO(RAD_E_SHAPE);
    if (hot_out->shape[3] != page_size * hot_pages) return R4D_NO(RAD_E_SHAPE);
    if (cus && (cus->dtype != RAD_I32 || r4d_numel(cus) != n_seq + 1)) return R4D_NO(RAD_E_SHAPE);
    if (kdes && kdes->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    const long long max_seg = hot_out->shape[2], max_page = sel_pages->shape[2],
                    max_sel = sel_pages->shape[3];
    if (max_sel > 2048 || max_seg < 1 || max_page < 1) return R4D_NO(RAD_E_SHAPE);
    if (cache_on) {
        if (hot_cache->dtype != RAD_I32 || hot_cache->rank != 4 ||
            hot_cache->shape[2] != max_seg || hot_cache->shape[3] != page_size * hot_pages ||
            hot_done->dtype != RAD_I32 || hot_done->rank != 3 || hot_done->shape[2] != max_seg ||
            rep_cache->dtype != RAD_F32 || rep_cache->rank != 4 ||
            rep_cache->shape[2] != max_page || rep_cache->shape[3] != 3 * kHd ||
            rep_done->dtype != RAD_I32 || rep_done->rank != 3 || rep_done->shape[2] != max_page ||
            prev_ctx->dtype != RAD_I32 || prev_ctx->rank != 1)
            return R4D_NO(RAD_E_SHAPE);
        if (hot_cache->shape[0] < n_seq || hot_cache->shape[1] < kv_heads ||
            hot_done->shape[0] < n_seq || hot_done->shape[1] < kv_heads ||
            rep_cache->shape[0] < n_seq || rep_cache->shape[1] < kv_heads ||
            rep_done->shape[0] < n_seq || rep_done->shape[1] < kv_heads ||
            prev_ctx->shape[0] < n_seq)
            return R4D_NO(RAD_E_SHAPE);
    }

    const long long sb = kv->stride[0], sh = kv->stride[1], so = kv->stride[2], sd = kv->stride[3];
    const long long bt_rs = bt->rank >= 2 ? bt->stride[bt->rank - 2] : 0;
    const long long bt_cs = bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1;
    const long long kdes_rs = kdes && kdes->rank >= 2 ? kdes->stride[0] : 1;
    const long long kdes_cs = kdes && kdes->rank >= 2 ? kdes->stride[1] : 1;
    const long long ho_rs = hot_out->stride[2], ho_cs = hot_out->stride[3];
    const long long sp_rs = sel_pages->stride[2], sp_cs = sel_pages->stride[3];
    const long long sc_rs = sel_count->stride[2];

    /* Diagnostic only (Phase A split timing): R4D_SKIP_HOT / R4D_SKIP_EXPAND
     * launch only one of the two kernels, so a plain-stream timing harness
     * (r4d_sculpt_device_test) can attribute sculpt_select's cost without
     * engine events. Unset in every production path. */
    const bool skip_hot = std::getenv("R4D_SKIP_HOT") != nullptr;
    const bool skip_exp = std::getenv("R4D_SKIP_EXPAND") != nullptr;
    /* Phase C reset first (stream-ordered): clears this layer's done
     * flags when a new request starts at chunk 0 or ctx shrinks. */
    if (cache_on && cus && !skip_hot) {
        hipLaunchKernelGGL(sculpt_reset_kernel, dim3((unsigned)n_seq), dim3(kThreads), 0,
                           (hipStream_t)stream,
                           (const int32_t*)r4d_addr(su), (const int32_t*)r4d_addr(cus),
                           (int32_t*)r4d_addr(prev_ctx),
                           (int32_t*)r4d_addr(hot_done), (int32_t*)r4d_addr(rep_done),
                           (int64_t)0, (int64_t)prev_ctx->shape[0], (int64_t)hot_done->shape[1],
                           max_seg, max_page);
        { const hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; }
    }
    if (!skip_hot) {
        dim3 hot_grid((unsigned)max_seg, (unsigned)kv_heads, (unsigned)n_seq);
        hipLaunchKernelGGL(sculpt_hot_kernel, hot_grid, dim3(kThreads), 0, (hipStream_t)stream,
                           (const void*)r4d_addr(kv), i8, sb, sh, so, sd,
                           (const int32_t*)r4d_addr(bt), bt_rs, bt_cs,
                           (const int32_t*)r4d_addr(su),
                           kdes ? (const float*)r4d_addr(kdes) : nullptr, kdes_rs, kdes_cs,
                           (int32_t*)r4d_addr(hot_out), ho_rs, ho_cs,
                           page_size, seg_pages, hot_pages, dense_thr, max_seg,
                           cache_on ? (int32_t*)r4d_addr(hot_cache) : nullptr,
                           cache_on ? hot_cache->stride[2] : 0,
                           cache_on ? hot_cache->stride[3] : 0,
                           cache_on ? (int32_t*)r4d_addr(hot_done) : nullptr,
                           (int64_t)0, (int64_t)(hot_done ? hot_done->shape[0] : n_seq),
                           (int64_t)(hot_done ? hot_done->shape[1] : kv_heads), cache_on);
        { const hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; }
    }

    /* The expansion kernel needs per-sequence query bounds; without
     * cu_seqlens it cannot know q_start, so require it here. */
    if (!cus) return R4D_NO(RAD_E_SHAPE);
    if (skip_exp) return RAD_OK;
    dim3 exp_grid((unsigned)max_page, (unsigned)kv_heads, (unsigned)n_seq);
    hipLaunchKernelGGL(sculpt_expand_kernel, exp_grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)r4d_addr(q),
                       q_rs, q_hs, q_ds,
                       (const void*)r4d_addr(kv), i8, sb, sh, so, sd,
                       (const int32_t*)r4d_addr(bt), bt_rs, bt_cs,
                       (const int32_t*)r4d_addr(su), (const int32_t*)r4d_addr(cus),
                       kdes ? (const float*)r4d_addr(kdes) : nullptr, kdes_rs, kdes_cs,
                       (const int32_t*)r4d_addr(hot_out), ho_rs, ho_cs,
                       (int32_t*)r4d_addr(sel_pages), sp_rs, sp_cs,
                       (int32_t*)r4d_addr(sel_count), sc_rs,
                       page_size, seg_pages, hot_pages, local_pages, x_permille, f_per1024,
                       seed, dense_thr, gqa, (long long)a->rank,
                       max_page, max_sel, max_seg,
                       cache_on ? (float*)r4d_addr(rep_cache) : nullptr,
                       cache_on ? rep_cache->stride[2] : 0,
                       cache_on ? rep_cache->stride[3] : 0,
                       cache_on ? (int32_t*)r4d_addr(rep_done) : nullptr,
                       (int64_t)0, (int64_t)(rep_done ? rep_done->shape[0] : n_seq),
                       (int64_t)(rep_done ? rep_done->shape[1] : kv_heads), cache_on);
    { const hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; }
    return RAD_OK;
}

/* ================================================================== sculpt_attn_sel
 *
 * Attention over a sculpt_select key set. One block per (query row,
 * query head); the block walks the key set in the oracle's order
 * (header, hot keys, expansion pages with hot excluded, local window)
 * with an online softmax, one thread per head dim. Dense rows
 * (ctx <= dense_kv_threshold, used == 0, or pos >= dense_from) walk
 * 0..pos directly. */

/* Batched warp reduction for all 4 rows at each XOR level, via
 * static ds_swizzle patterns (no per-step permute-vector setup).
 * Diag-only (R4D_ATTN_DIAG_DSSWIZZLE): the production path keeps
 * __shfl_xor_sync until this is proven faster. */
__device__ __forceinline__ void warp_sum4_xor32(float& r0, float& r1,
                                                float& r2, float& r3) {
    /* __builtin_amdgcn_ds_swizzle requires a literal pattern at the
     * builtin call site (QDMode = 0x001F | (xor << 10)), so the 5
     * XOR levels are written out explicitly. */
    r0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r0), 0x401F));
    r1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r1), 0x401F));
    r2 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r2), 0x401F));
    r3 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r3), 0x401F));
    r0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r0), 0x201F));
    r1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r1), 0x201F));
    r2 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r2), 0x201F));
    r3 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r3), 0x201F));
    r0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r0), 0x101F));
    r1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r1), 0x101F));
    r2 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r2), 0x101F));
    r3 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r3), 0x101F));
    r0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r0), 0x081F));
    r1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r1), 0x081F));
    r2 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r2), 0x081F));
    r3 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r3), 0x081F));
    r0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r0), 0x041F));
    r1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r1), 0x041F));
    r2 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r2), 0x041F));
    r3 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r3), 0x041F));
}

/* Tiled sculpt_attn_sel (Phase B, kv_head grouping): one block per
 * (q_tile, kv_head), 512 threads = 16 warps, one warp per q_head in
 * the GQA group. A tile of 32 keys is gathered into LDS once and
 * scored for all 16 heads x 4 rows; the online softmax is per
 * (head, row), warp-reduced with __shfl_xor_sync (no block barriers
 * in the score loop). Selection is per kv_head, so all 16 heads in
 * a group share one key set exactly -- the LDS tile is the only KV
 * load. The grid is per sequence (blockIdx.z = s, blockIdx.x = tile
 * within the sequence), so a tile never straddles a sequence
 * boundary. t / Lp / used / dense are computed per row, because a
 * 4-row tile can straddle a 4096-token segment boundary where
 * `used` flips; the score loop applies per-row phase predicates and
 * a per-row causal mask (key_pos > row_pos is skipped before exp).
 * Dense rows use the same tiled loop over contiguous 0..pos. */
template<bool I8>
__global__ void sculpt_attn_sel_kernel(const __hip_bfloat16* __restrict__ q,
                                       const void* __restrict__ kv,
                                       int64_t sb, int64_t sh, int64_t so, int64_t sd,
                                       const int32_t* __restrict__ bt, int64_t bt_rs, int64_t bt_cs,
                                       const int32_t* __restrict__ su,
                                       const int32_t* __restrict__ cu,
                                       const float* __restrict__ kdes, int64_t kdes_rs, int64_t kdes_cs,
                                       const float* __restrict__ vdes, int64_t vdes_rs, int64_t vdes_cs,
                                       const int32_t* __restrict__ hot_in, int64_t ho_rs, int64_t ho_cs,
                                       const int32_t* __restrict__ sel_pages, int64_t sp_rs, int64_t sp_cs,
                                       const int32_t* __restrict__ sel_count, int64_t sc_rs,
                                       __hip_bfloat16* __restrict__ out,
                                       int64_t q_rs, int64_t q_hs, int64_t q_ds,
                                       int64_t o_rs, int64_t o_hs, int64_t o_ds,
                                       float scale, int64_t page_size, int64_t seg_pages,
                                       int64_t hot_pages, int64_t local_pages,
                                       int64_t dense_thr, int64_t dense_from, int64_t gqa,
                                       int64_t max_seg, int64_t max_page, int64_t rows, bool has_cu) {
    constexpr int kTileRows = 4, kTileKeys = 32;
    const int64_t tile = blockIdx.x, kh = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t BN = page_size, G = seg_pages, N = BN * G;
    int64_t qbase, qlen;
    if (has_cu) {
        qbase = cu[s];
        qlen = cu[s + 1] - qbase;
    } else {
        qlen = rows / gridDim.z;
        qbase = s * qlen;
    }
    const int64_t gh = kh * gqa + warp;
    const int64_t ctx = su[s];
    const float kds = kdes ? kdes[s * kdes_rs + kh * kdes_cs] : 1.0f;
    const float vds = vdes ? vdes[s * vdes_rs + kh * vdes_cs] : 1.0f;
    /* Per-row geometry (head-independent). */
    int64_t rrow[4], pos[4], tt[4], Lp[4], used[4];
    bool valid[4], dense_row[4];
    for (int i = 0; i < 4; ++i) {
        const int64_t local = tile * kTileRows + i;
        valid[i] = local < qlen;
        rrow[i] = qbase + local;
        pos[i] = valid[i] ? (su[s] - qlen + local) : 0;
        tt[i] = valid[i] ? pos[i] / BN : 0;
        Lp[i] = valid[i] ? (max(tt[i] - local_pages, (int64_t)0) / G) * G : 0;
        used[i] = valid[i] ? max(Lp[i] / G - 1, (int64_t)0) : 0;
        dense_row[i] = valid[i] && (!(ctx > dense_thr && used[i] > 0) ||
                                    (dense_from >= 0 && pos[i] >= dense_from));
    }
    float m[4], l[4], acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { m[i] = -INFINITY; l[i] = 0.0f; acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f; }

    __shared__ int32_t key_pos[kTileKeys];
    __shared__ int tile_n;
    __shared__ char hot_page[128];
    __shared__ int64_t dense_hi, sparse_lo, sparse_hi, max_used;
    __shared__ int tvals[4];
    __shared__ int any_dense, any_sparse;
    if (tid == 0) {
        dense_hi = -1; sparse_lo = INT64_MAX; sparse_hi = -1; max_used = 0;
        any_dense = 0; any_sparse = 0;
        for (int i = 0; i < 4; ++i) {
            tvals[i] = (valid[i] && !dense_row[i]) ? (int)tt[i] : -1;
            if (valid[i] && dense_row[i]) { any_dense = 1; dense_hi = max(dense_hi, pos[i]); }
            if (valid[i] && !dense_row[i]) {
                any_sparse = 1;
                sparse_lo = min(sparse_lo, Lp[i] * BN);
                sparse_hi = max(sparse_hi, pos[i]);
                max_used = max(max_used, used[i]);
            }
        }
    }
    __syncthreads();
    /* Query vectors per row, loaded once (not per tile), pre-scaled
     * into base-2 logits: score = dot * scale_k (i8) or dot (bf16),
     * so the softmax uses exp2f only. */
    float qv[4][4];
    const float qscale = kds * scale * 1.4426950408889634f;  /* log2(e) */
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (valid[i])
            #pragma unroll
            for (int d = 0; d < 4; ++d)
                qv[i][d] = __bfloat162float(q[rrow[i] * q_rs + gh * q_hs + (lane * 4 + d) * q_ds]) * qscale;

    if (I8) {
        /* Transposed layout [key][dim_group][lane]: conflict-free
         * scalar LDS reads in score_tile. */
        __shared__ int8_t Ktile[kTileKeys * kHd];
        __shared__ int8_t Vtile[kTileKeys * kHd];
        __shared__ float scale_k[kTileKeys], scale_v[kTileKeys];
        auto load_tile = [&](int n) {
#ifdef R4D_ATTN_DIAG_NOGATHER
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 512 + tid;
                const int key = idx >> 5, dc = idx & 31;
                if (key >= n) continue;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    Ktile[key * kHd + d * 32 + dc] = 1;
                    Vtile[key * kHd + d * 32 + dc] = 1;
                }
                if (key < n) { scale_k[key] = 0.05f; scale_v[key] = 0.04f; }
            }
            __syncthreads();
            return;
#endif
            int64_t prev_blk_idx = -1;
            int32_t prev_blk = -1;
            if (tid < n) {
                const int64_t p = key_pos[tid];
                const int64_t bi = p >> 4;
                const int32_t blk = bt[s * bt_rs + bi * bt_cs];
                if (blk < 0) { scale_k[tid] = 0.0f; scale_v[tid] = 0.0f; }
                else {
                    const int64_t row = (int64_t)blk * sb + kh * sh + (p & 15) * so;
                    const uint16_t* sc = (const uint16_t*)((const uint8_t*)kv + row + 2 * kHd);
                    scale_k[tid] = sculpt_f16_to_f32(sc[0]);
                    scale_v[tid] = sculpt_f16_to_f32(sc[1]);
                }
                prev_blk_idx = bi; prev_blk = blk;
            }
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 512 + tid;
                const int key = idx >> 5, dc = idx & 31;
                if (key >= n) continue;
                const int64_t p = key_pos[key];
                const int64_t bi = p >> 4;
                if (bi != prev_blk_idx) {
                    prev_blk = bt[s * bt_rs + bi * bt_cs];
                    prev_blk_idx = bi;
                }
                if (prev_blk < 0) {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        Ktile[key * kHd + d * 32 + dc] = 0;
                        Vtile[key * kHd + d * 32 + dc] = 0;
                    }
                } else {
                    const int64_t row = (int64_t)prev_blk * sb + kh * sh + (p & 15) * so;
                    const uint32_t* src = (const uint32_t*)((const int8_t*)kv + row + dc * 4);
                    const uint32_t ku = src[0], vu = src[kHd / 4];
                    Ktile[key * kHd + dc] = (int8_t)(ku & 0xff);
                    Ktile[key * kHd + 32 + dc] = (int8_t)((ku >> 8) & 0xff);
                    Ktile[key * kHd + 64 + dc] = (int8_t)((ku >> 16) & 0xff);
                    Ktile[key * kHd + 96 + dc] = (int8_t)(ku >> 24);
                    Vtile[key * kHd + dc] = (int8_t)(vu & 0xff);
                    Vtile[key * kHd + 32 + dc] = (int8_t)((vu >> 8) & 0xff);
                    Vtile[key * kHd + 64 + dc] = (int8_t)((vu >> 16) & 0xff);
                    Vtile[key * kHd + 96 + dc] = (int8_t)(vu >> 24);
                }
            }
            __syncthreads();
        };
        auto score_tile = [&](int n, int mode, int64_t aux) {
            bool active[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bool a = false;
                if (valid[i]) {
                    switch (mode) {
                        case 0: a = dense_row[i]; break;
                        case 1: a = !dense_row[i]; break;
                        case 2: a = !dense_row[i] && aux <= used[i]; break;
                        case 3: a = !dense_row[i] && aux == tt[i]; break;
                        case 4: a = !dense_row[i]; break;
                    }
                }
                active[i] = a;
            }
            if (!(active[0] || active[1] || active[2] || active[3])) return;
            /* Key-outer loop: K/V LDS values are loaded once per key
             * and shared across all 4 rows. Sub-blocks of 8 keys get
             * one online-softmax rescale each. Scores are base-2
             * logits (qv pre-scaled by kds*scale*log2(e)). */
#ifdef R4D_ATTN_DIAG_BSUB4
            constexpr int B_SUB = 4;
#else
            constexpr int B_SUB = 8;
#endif
            for (int j0 = 0; j0 < n; j0 += B_SUB) {
                const int cnt = (j0 + B_SUB <= n) ? B_SUB : (n - j0);
                float s[4][B_SUB];
                float sv[B_SUB];
                uint8_t ok_mask[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int jj = 0; jj < B_SUB; ++jj) {
                    const int j = j0 + jj;
                    if (jj >= cnt) {
                        sv[jj] = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) s[i][jj] = -INFINITY;
                        continue;
                    }
                    const int base = j * kHd + lane;
                    const float k0 = (float)Ktile[base];
                    const float k1 = (float)Ktile[base + 32];
                    const float k2 = (float)Ktile[base + 64];
                    const float k3 = (float)Ktile[base + 96];
                    const float sk = scale_k[j];
                    sv[jj] = scale_v[j];
                    const int64_t kp = key_pos[j];
                    float dots[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const bool valid_key = active[i] && (kp <= pos[i]) &&
                                               (mode != 4 || kp >= Lp[i] * BN);
                        if (valid_key) ok_mask[i] |= (uint8_t)(1u << jj);
                        dots[i] = fmaf(qv[i][0], k0,
                                       fmaf(qv[i][1], k1,
                                            fmaf(qv[i][2], k2, qv[i][3] * k3)));
                    }
#ifndef R4D_ATTN_DIAG_NOSHFL
#ifdef R4D_ATTN_DIAG_DSSWIZZLE
                    warp_sum4_xor32(dots[0], dots[1], dots[2], dots[3]);
#else
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        for (int o = 16; o > 0; o >>= 1)
                            dots[i] += __shfl_xor_sync(0xffffffffull, dots[i], o);
#endif
#endif
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        s[i][jj] = (ok_mask[i] & (1u << jj)) ? (dots[i] * sk) : -INFINITY;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (!active[i]) continue;
                    float m_new = m[i];
                    #pragma unroll
                    for (int jj = 0; jj < B_SUB; ++jj) m_new = fmaxf(m_new, s[i][jj]);
                    if (m_new > m[i]) {
                        const float f = exp2f(m[i] - m_new);
                        acc[i][0] *= f; acc[i][1] *= f;
                        acc[i][2] *= f; acc[i][3] *= f;
                        l[i] *= f;
                        m[i] = m_new;
                    }
                }
                #pragma unroll
                for (int jj = 0; jj < B_SUB; ++jj) {
                    if (jj >= cnt) continue;
                    const int base = (j0 + jj) * kHd + lane;
                    const float v0 = (float)Vtile[base];
                    const float v1 = (float)Vtile[base + 32];
                    const float v2 = (float)Vtile[base + 64];
                    const float v3 = (float)Vtile[base + 96];
                    const float svj = sv[jj];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (!(ok_mask[i] & (1u << jj))) continue;
                        const float w = exp2f(s[i][jj] - m[i]);
                        l[i] += w;
                        const float vf = w * svj;
                        acc[i][0] = fmaf(vf, v0, acc[i][0]);
                        acc[i][1] = fmaf(vf, v1, acc[i][1]);
                        acc[i][2] = fmaf(vf, v2, acc[i][2]);
                        acc[i][3] = fmaf(vf, v3, acc[i][3]);
                    }
                }
            }
        };
        auto run_contiguous = [&](int64_t lo, int64_t hi, int mode, int64_t aux) {
            for (int64_t start = lo; start <= hi; start += kTileKeys) {
                const int n = (int)min<int64_t>(kTileKeys, hi - start + 1);
                if (tid < n) key_pos[tid] = (int32_t)(start + tid);
                __syncthreads();
                load_tile(n);
                score_tile(n, mode, aux);
                __syncthreads();
            }
        };
        if (any_dense) run_contiguous(0, dense_hi, 0, 0);
        if (any_sparse) {
            run_contiguous(0, N - 1, 1, 0);
            for (int64_t seg = 1; seg <= max_used && seg < max_seg; ++seg) {
                const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
                for (int64_t base = 0; base < BN * hot_pages; base += kTileKeys) {
                    int n = 0;
                    if (tid == 0) {
                        for (int64_t e = base; e < min(base + kTileKeys, BN * hot_pages); ++e) {
                            const int32_t li = hot_in[hbase + e * ho_cs];
                            if (li >= 0 && li < N) key_pos[n++] = (int32_t)(seg * N + li);
                        }
                        tile_n = n;
                    }
                    __syncthreads();
                    if (tile_n > 0) { load_tile(tile_n); score_tile(tile_n, 2, seg); }
                    __syncthreads();
                }
            }
            for (int w = 0; w < 4; ++w) {
                const int t_val = tvals[w];
                if (t_val < 0 || t_val >= max_page) continue;
                bool dup = false;
                for (int u = 0; u < w; ++u) if (tvals[u] == t_val) dup = true;
                if (dup) continue;
                const int64_t cnt = sel_count[((s * gridDim.y + kh) * max_page + t_val) * sc_rs];
                const int64_t pbase = ((s * gridDim.y + kh) * max_page + t_val) * sp_rs;
                for (int64_t i = 0; i < cnt; ++i) {
                    const int32_t p = sel_pages[pbase + i * sp_cs];
                    if (p < 0) continue;
                    if (tid < BN) hot_page[tid] = 0;
                    __syncthreads();
                    if (tid == 0) {
                        const int64_t seg = p / G, poff = (p % G) * BN;
                        const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
                        for (int64_t j = 0; j < BN * hot_pages; ++j) {
                            const int32_t li = hot_in[hbase + j * ho_cs];
                            if (li >= 0 && li < N && li >= poff && li < poff + BN)
                                hot_page[li - poff] = 1;
                        }
                    }
                    __syncthreads();
                    for (int64_t base = 0; base < BN; base += kTileKeys) {
                        int n = 0;
                        if (tid == 0) {
                            for (int64_t j = base; j < min(base + kTileKeys, BN); ++j)
                                if (!hot_page[j]) key_pos[n++] = (int32_t)(p * BN + j);
                            tile_n = n;
                        }
                        __syncthreads();
                        if (tile_n > 0) { load_tile(tile_n); score_tile(tile_n, 3, t_val); }
                        __syncthreads();
                    }
                }
            }
            run_contiguous(sparse_lo, sparse_hi, 4, 0);
        }
    } else {
        __shared__ __hip_bfloat16 Ktile[kTileKeys * kHd];
        __shared__ __hip_bfloat16 Vtile[kTileKeys * kHd];
        auto load_tile = [&](int n) {
            int64_t prev_blk_idx = -1;
            int32_t prev_blk = -1;
            for (int iter = 0; iter < 8; ++iter) {
                const int idx = iter * 512 + tid;
                const int key = idx >> 7, d = idx & 127;
                if (key >= n) continue;
                const int64_t p = key_pos[key];
                const int64_t bi = p >> 4;
                if (bi != prev_blk_idx) {
                    prev_blk = bt[s * bt_rs + bi * bt_cs];
                    prev_blk_idx = bi;
                }
                const int t_idx = key * kHd + (d & 3) * 32 + (d >> 2);
                if (prev_blk < 0) {
                    Ktile[t_idx] = __float2bfloat16(0.0f);
                    Vtile[t_idx] = __float2bfloat16(0.0f);
                } else {
                    const int64_t row = (int64_t)prev_blk * sb + kh * sh + (p & 15) * so;
                    const __hip_bfloat16* base = (const __hip_bfloat16*)((const uint16_t*)kv + row);
                    Ktile[t_idx] = base[d * sd];
                    Vtile[t_idx] = base[(kHd + d) * sd];
                }
            }
            __syncthreads();
        };
        auto score_tile = [&](int n, int mode, int64_t aux) {
            bool active[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bool a = false;
                if (valid[i]) {
                    switch (mode) {
                        case 0: a = dense_row[i]; break;
                        case 1: a = !dense_row[i]; break;
                        case 2: a = !dense_row[i] && aux <= used[i]; break;
                        case 3: a = !dense_row[i] && aux == tt[i]; break;
                        case 4: a = !dense_row[i]; break;
                    }
                }
                active[i] = a;
            }
            if (!(active[0] || active[1] || active[2] || active[3])) return;
#ifdef R4D_ATTN_DIAG_BSUB4
            constexpr int B_SUB = 4;
#else
            constexpr int B_SUB = 8;
#endif
            for (int j0 = 0; j0 < n; j0 += B_SUB) {
                const int cnt = (j0 + B_SUB <= n) ? B_SUB : (n - j0);
                float s[4][B_SUB];
                uint8_t ok_mask[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int jj = 0; jj < B_SUB; ++jj) {
                    const int j = j0 + jj;
                    if (jj >= cnt) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) s[i][jj] = -INFINITY;
                        continue;
                    }
                    const int base = j * kHd + lane;
                    const float k0 = __bfloat162float(Ktile[base]);
                    const float k1 = __bfloat162float(Ktile[base + 32]);
                    const float k2 = __bfloat162float(Ktile[base + 64]);
                    const float k3 = __bfloat162float(Ktile[base + 96]);
                    const int64_t kp = key_pos[j];
                    float dots[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const bool valid_key = active[i] && (kp <= pos[i]) &&
                                               (mode != 4 || kp >= Lp[i] * BN);
                        if (valid_key) ok_mask[i] |= (uint8_t)(1u << jj);
                        dots[i] = fmaf(qv[i][0], k0,
                                       fmaf(qv[i][1], k1,
                                            fmaf(qv[i][2], k2, qv[i][3] * k3)));
                    }
#ifndef R4D_ATTN_DIAG_NOSHFL
#ifdef R4D_ATTN_DIAG_DSSWIZZLE
                    warp_sum4_xor32(dots[0], dots[1], dots[2], dots[3]);
#else
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        for (int o = 16; o > 0; o >>= 1)
                            dots[i] += __shfl_xor_sync(0xffffffffull, dots[i], o);
#endif
#endif
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        s[i][jj] = (ok_mask[i] & (1u << jj)) ? dots[i] : -INFINITY;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (!active[i]) continue;
                    float m_new = m[i];
                    #pragma unroll
                    for (int jj = 0; jj < B_SUB; ++jj) m_new = fmaxf(m_new, s[i][jj]);
                    if (m_new > m[i]) {
                        const float f = exp2f(m[i] - m_new);
                        acc[i][0] *= f; acc[i][1] *= f;
                        acc[i][2] *= f; acc[i][3] *= f;
                        l[i] *= f;
                        m[i] = m_new;
                    }
                }
                #pragma unroll
                for (int jj = 0; jj < B_SUB; ++jj) {
                    if (jj >= cnt) continue;
                    const int base = (j0 + jj) * kHd + lane;
                    const float v0 = __bfloat162float(Vtile[base]);
                    const float v1 = __bfloat162float(Vtile[base + 32]);
                    const float v2 = __bfloat162float(Vtile[base + 64]);
                    const float v3 = __bfloat162float(Vtile[base + 96]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (!(ok_mask[i] & (1u << jj))) continue;
                        const float w = exp2f(s[i][jj] - m[i]);
                        l[i] += w;
                        acc[i][0] = fmaf(w, v0, acc[i][0]);
                        acc[i][1] = fmaf(w, v1, acc[i][1]);
                        acc[i][2] = fmaf(w, v2, acc[i][2]);
                        acc[i][3] = fmaf(w, v3, acc[i][3]);
                    }
                }
            }
        };
        auto run_contiguous = [&](int64_t lo, int64_t hi, int mode, int64_t aux) {
            for (int64_t start = lo; start <= hi; start += kTileKeys) {
                const int n = (int)min<int64_t>(kTileKeys, hi - start + 1);
                if (tid < n) key_pos[tid] = (int32_t)(start + tid);
                __syncthreads();
                load_tile(n);
                score_tile(n, mode, aux);
                __syncthreads();
            }
        };
        if (any_dense) run_contiguous(0, dense_hi, 0, 0);
        if (any_sparse) {
            run_contiguous(0, N - 1, 1, 0);
            for (int64_t seg = 1; seg <= max_used && seg < max_seg; ++seg) {
                const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
                for (int64_t base = 0; base < BN * hot_pages; base += kTileKeys) {
                    int n = 0;
                    if (tid == 0) {
                        for (int64_t e = base; e < min(base + kTileKeys, BN * hot_pages); ++e) {
                            const int32_t li = hot_in[hbase + e * ho_cs];
                            if (li >= 0 && li < N) key_pos[n++] = (int32_t)(seg * N + li);
                        }
                        tile_n = n;
                    }
                    __syncthreads();
                    if (tile_n > 0) { load_tile(tile_n); score_tile(tile_n, 2, seg); }
                    __syncthreads();
                }
            }
            for (int w = 0; w < 4; ++w) {
                const int t_val = tvals[w];
                if (t_val < 0 || t_val >= max_page) continue;
                bool dup = false;
                for (int u = 0; u < w; ++u) if (tvals[u] == t_val) dup = true;
                if (dup) continue;
                const int64_t cnt = sel_count[((s * gridDim.y + kh) * max_page + t_val) * sc_rs];
                const int64_t pbase = ((s * gridDim.y + kh) * max_page + t_val) * sp_rs;
                for (int64_t i = 0; i < cnt; ++i) {
                    const int32_t p = sel_pages[pbase + i * sp_cs];
                    if (p < 0) continue;
                    if (tid < BN) hot_page[tid] = 0;
                    __syncthreads();
                    if (tid == 0) {
                        const int64_t seg = p / G, poff = (p % G) * BN;
                        const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
                        for (int64_t j = 0; j < BN * hot_pages; ++j) {
                            const int32_t li = hot_in[hbase + j * ho_cs];
                            if (li >= 0 && li < N && li >= poff && li < poff + BN)
                                hot_page[li - poff] = 1;
                        }
                    }
                    __syncthreads();
                    for (int64_t base = 0; base < BN; base += kTileKeys) {
                        int n = 0;
                        if (tid == 0) {
                            for (int64_t j = base; j < min(base + kTileKeys, BN); ++j)
                                if (!hot_page[j]) key_pos[n++] = (int32_t)(p * BN + j);
                            tile_n = n;
                        }
                        __syncthreads();
                        if (tile_n > 0) { load_tile(tile_n); score_tile(tile_n, 3, t_val); }
                        __syncthreads();
                    }
                }
            }
            run_contiguous(sparse_lo, sparse_hi, 4, 0);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (!valid[i]) continue;
        const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            ((__hip_bfloat16*)out)[rrow[i] * o_rs + gh * o_hs + (lane * 4 + d) * o_ds] =
                __float2bfloat16(acc[i][d] * vds * inv);
    }
}
/* WMMA variant (Phase B, production since 2026-12-20): one warp
 * per query position, all 16 GQA heads of the kv_head group as the
 * WMMA M=16 axis. Mirrors r4d_attn_prefill_h256_gqa6.hip's CONTIG
 * fragment staging (DT16<1>, f16 operands, f32 accumulators, LAZY
 * reference-max softmax with GROW=14). The 5-phase key walk and
 * per-row geometry are the scalar kernel's, but warp-uniform: a
 * warp's lanes share one query position, so t/Lp/used/dense are
 * uniform inside every warp. LDS is restaged WMMA-shaped:
 * sK[key][dim] (stride 136) and sV[dim][key] (stride 40), so
 * fragment loads are single uint4 loads. i8 codes widen losslessly
 * to f16 via i8x8_to_f16x4w (scale folded in f16, as in prefill);
 * bf16 widens via DT16::from_bf16w. */
template<bool I8>
__global__ void sculpt_attn_sel_wmma_kernel(const __hip_bfloat16* __restrict__ q,
                                        const void* __restrict__ kv,
                                        int64_t sb, int64_t sh, int64_t so, int64_t sd,
                                        const int32_t* __restrict__ bt, int64_t bt_rs, int64_t bt_cs,
                                        const int32_t* __restrict__ su,
                                        const int32_t* __restrict__ cu,
                                        const float* __restrict__ kdes, int64_t kdes_rs, int64_t kdes_cs,
                                        const float* __restrict__ vdes, int64_t vdes_rs, int64_t vdes_cs,
                                        const int32_t* __restrict__ hot_in, int64_t ho_rs, int64_t ho_cs,
                                        const int32_t* __restrict__ sel_pages, int64_t sp_rs, int64_t sp_cs,
                                        const int32_t* __restrict__ sel_count, int64_t sc_rs,
                                        __hip_bfloat16* __restrict__ out,
                                        int64_t q_rs, int64_t q_hs, int64_t q_ds,
                                        int64_t o_rs, int64_t o_hs, int64_t o_ds,
                                        float scale, int64_t page_size, int64_t seg_pages,
                                        int64_t hot_pages, int64_t local_pages,
                                        int64_t dense_thr, int64_t dense_from, int64_t gqa,
                                        int64_t max_seg, int64_t max_page, int64_t rows, bool has_cu) {
    /* DT16<1> (f16) for both paths, as dense prefill: bf16 K/V/Q are
     * exact in f16 at these magnitudes, and f16 P (10-bit) keeps the
     * 0.01 tolerance that bf16 WMMA (7-bit) misses on tiny outputs. */
    typedef DT16<1> D;
    typedef typename D::frag frag16;
    constexpr int kTileKeys = 32, kKSTR = 136, kVSTR = 40;
    const int64_t tile = blockIdx.x, kh = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = lane & 15, h = lane >> 4;
    const int64_t BN = page_size, G = seg_pages, N = BN * G;
    int64_t qbase, qlen;
    if (has_cu) {
        qbase = cu[s];
        qlen = cu[s + 1] - qbase;
    } else {
        qlen = rows / gridDim.z;
        qbase = s * qlen;
    }
    const int64_t local = tile * 16 + warp;
    const bool valid = local < qlen;
    const int64_t rrow = qbase + local;
    const int64_t pos = valid ? (su[s] - qlen + local) : 0;
    const int64_t tt = valid ? pos / BN : 0;
    const int64_t Lp = valid ? (max(tt - local_pages, (int64_t)0) / G) * G : 0;
    const int64_t used = valid ? max(Lp / G - 1, (int64_t)0) : 0;
    const int64_t ctx = su[s];
    const bool dense_row = valid && (!(ctx > dense_thr && used > 0) ||
                                     (dense_from >= 0 && pos >= dense_from));
    const float kds = kdes ? kdes[s * kdes_rs + kh * kdes_cs] : 1.0f;
    const float vds = vdes ? vdes[s * vdes_rs + kh * vdes_cs] : 1.0f;
    const float mul = kds * scale * 1.4426950408889634f;  /* log2(e) */

    /* Q fragments for this warp's 16 heads: lane (c,h) holds head
     * kh*gqa+c's dims 16t+8h and 16t+8h+4, pre-scaled into base-2. */
    frag16 qf[8];
    if (valid) {
        const uint16_t* qp = (const uint16_t*)q
                           + (size_t)rrow * q_rs + (kh * gqa + c) * q_hs;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint2 l0 = *(const uint2*)(qp + 16 * t + 8 * h);
            const uint2 h0 = *(const uint2*)(qp + 16 * t + 8 * h + 4);
            auto qcvt = [&](uint32_t w) {
                return D::pk(__builtin_bit_cast(float, w << 16) * mul,
                             __builtin_bit_cast(float, w & 0xffff0000u) * mul);
            };
            qf[t] = D::mk(make_uint2(qcvt(l0.x), qcvt(l0.y)),
                          make_uint2(qcvt(h0.x), qcvt(h0.y)));
        }
    }

    __shared__ uint16_t sK[kTileKeys * kKSTR];
    __shared__ uint16_t sV[kHd * kVSTR];
    __shared__ int32_t key_pos[kTileKeys];
    __shared__ int tile_n;
    __shared__ char hot_page[128];
    __shared__ float scale_k[kTileKeys];

    float m_ref = -3.0e38f;
    float off = D::SHIFT + 3.0e38f;
    float l_i = 0.0f;
    v8f acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = (v8f){0,0,0,0,0,0,0,0};

    /* Stage one 32-key tile into WMMA-shaped LDS. 512 threads cover
     * 32 keys x 16 dim-chunks of 8. */
    auto load_tile = [&](int n) {
        if (tid < n) {
            const int64_t p = key_pos[tid];
            const int32_t blk = bt[s * bt_rs + (p >> 4) * bt_cs];
            if (I8 && blk >= 0) {
                const int64_t row = (int64_t)blk * sb + kh * sh + (p & 15) * so;
                const uint16_t* sc = (const uint16_t*)((const uint8_t*)kv + row + 2 * kHd);
                scale_k[tid] = sculpt_f16_to_f32(sc[0]);
            } else {
                scale_k[tid] = 0.0f;
            }
        }
        const int key = tid >> 4, dim = (tid & 15) * 8;
        if (key < n) {
            const int64_t p = key_pos[key];
            const int32_t blk = bt[s * bt_rs + (p >> 4) * bt_cs];
            const int64_t row = (int64_t)(blk < 0 ? 0 : blk) * sb + kh * sh + (p & 15) * so;
            if constexpr (I8) {
                const uint16_t* sc = (const uint16_t*)((const uint8_t*)kv + row + 2 * kHd);
                const uint32_t s2 = ((uint32_t)sc[0] | ((uint32_t)sc[0] << 16));
                const uint32_t s2v = ((uint32_t)sc[1] | ((uint32_t)sc[1] << 16));
                uint32_t w4[4], w4v[4];
                if (blk < 0) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) { w4[e] = 0; w4v[e] = 0; }
                } else {
                    const uint2 raw = *(const uint2*)((const int8_t*)kv + row + dim);
                    const uint2 rawv = *(const uint2*)((const int8_t*)kv + row + kHd + dim);
                    i8x8_to_f16x4w(raw, s2, w4);
                    i8x8_to_f16x4w(rawv, s2v, w4v);
                }
                *(uint4*)(&sK[key * kKSTR + dim]) =
                    make_uint4(w4[0], w4[1], w4[2], w4[3]);
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    sV[(dim + e) * kVSTR + key] = (uint16_t)(w4v[e >> 1] >> (16 * (e & 1)));
            } else {
                uint32_t w4[4], w4v[4];
                if (blk < 0) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) { w4[e] = 0; w4v[e] = 0; }
                } else {
                    const uint4 r = *(const uint4*)((const uint16_t*)kv + row + dim * sd);
                    const uint4 rv = *(const uint4*)((const uint16_t*)kv + row + (kHd + dim) * sd);
                    w4[0] = D::from_bf16w(r.x); w4[1] = D::from_bf16w(r.y);
                    w4[2] = D::from_bf16w(r.z); w4[3] = D::from_bf16w(r.w);
                    w4v[0] = D::from_bf16w(rv.x); w4v[1] = D::from_bf16w(rv.y);
                    w4v[2] = D::from_bf16w(rv.z); w4v[3] = D::from_bf16w(rv.w);
                }
                *(uint4*)(&sK[key * kKSTR + dim]) =
                    make_uint4(w4[0], w4[1], w4[2], w4[3]);
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    sV[(dim + e) * kVSTR + key] = (uint16_t)(w4v[e >> 1] >> (16 * (e & 1)));
            }
        }
        __syncthreads();
    };

    /* Score one staged tile: two 16-key WMMA slices. mode/aux as in
     * the scalar kernel (0 dense, 1 header, 2 hot seg, 3 expansion
     * page, 4 local window); predicates are warp-uniform. */
    auto score_tile = [&](int n, int mode, int64_t aux) {
        if (!valid) return;
        if (mode == 0 && !dense_row) return;
        if (mode != 0 && dense_row) return;
        if (mode == 2 && aux > used) return;
        if (mode == 3 && aux != tt) return;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (mt * 16 >= n) break;
            v8f s = (v8f){0,0,0,0,0,0,0,0};
            const uint16_t* krow = &sK[(mt * 16 + c) * kKSTR] + 8 * h;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint4 u = *(const uint4*)(krow + 16 * g);
                const frag16 kb = D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                s = D::wmma(kb, qf[g], s);
            }
            float sc[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = mt * 16 + 8 * h + e;
                const int64_t kp = key_pos[idx];
                bool ok = idx < n && kp <= pos;
                if (mode == 4) ok = ok && kp >= Lp * BN;
                /* i8 per-key scales are already folded into the f16
                 * fragments by i8x8_to_f16x4w; no post-WMMA multiply. */
                sc[e] = ok ? s[e] : -INFINITY;
            }
            float smax = sc[0];
            #pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
            const float rmax = fmaxf(smax, swap16(smax));
            if (wave_any(rmax > m_ref + D::GROW)) {
                const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = ex2(m_ref - mnew);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off = D::SHIFT - mnew;
            }
            float pf[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                pf[e] = ex2(sc[e] + off);
                l_i += pf[e];
            }
            uint32_t pw[4];
            #pragma unroll
            for (int e = 0; e < 8; e += 2) pw[e >> 1] = D::pk(pf[e], pf[e + 1]);
            const frag16 p16 = D::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));
            const uint16_t* vbase = &sV[c * kVSTR + mt * 16] + 8 * h;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint4 u = *(const uint4*)(vbase + g * 16 * kVSTR);
                const frag16 vb = D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                acc[g] = D::wmma(vb, p16, acc[g]);
            }
        }
    };

    auto run_contiguous = [&](int64_t lo, int64_t hi, int mode, int64_t aux) {
        for (int64_t start = lo; start <= hi; start += kTileKeys) {
            const int n = (int)min<int64_t>(kTileKeys, hi - start + 1);
            if (tid < n) key_pos[tid] = (int32_t)(start + tid);
            __syncthreads();
            load_tile(n);
            score_tile(n, mode, aux);
            __syncthreads();
        }
    };

    /* Block-uniform phase walk: pos/Lp/used/tt differ by warp (16
     * consecutive rows), so tile ranges and loop counts must be
     * block-uniform (max pos, min Lp*BN, max used, tt range) with
     * per-warp predicates in score_tile (kp<=pos, kp>=Lp*BN,
     * seg<=used, aux==tt, dense_row). key_pos is written by warp 0
     * only (tid < n_block); other warps read it after __syncthreads.
     * Divergent per-warp loops over shared key_pos/hot_page were the
     * bug: warps with a larger n never wrote their extra key_pos
     * entries, so they re-scored stale keys from the previous tile. */
    __shared__ int64_t w_pos[16], w_Lp[16], w_used[16], w_tt[16];
    __shared__ int w_valid[16], w_dense[16];
    if (lane == 0) {
        w_pos[warp] = pos; w_Lp[warp] = Lp; w_used[warp] = used; w_tt[warp] = tt;
        w_valid[warp] = valid ? 1 : 0; w_dense[warp] = dense_row ? 1 : 0;
    }
    __syncthreads();
    __shared__ int64_t blk_hi_d, blk_hi_s, blk_lo, blk_max_used;
    __shared__ int64_t blk_tt_lo, blk_tt_hi;
    __shared__ int blk_any_d, blk_any_s;
    if (tid == 0) {
        blk_hi_d = -1; blk_hi_s = -1; blk_lo = INT64_MAX; blk_max_used = 0;
        blk_tt_lo = INT64_MAX; blk_tt_hi = -1; blk_any_d = 0; blk_any_s = 0;
        for (int w = 0; w < 16; ++w) {
            if (!w_valid[w]) continue;
            if (w_dense[w]) {
                blk_any_d = 1; blk_hi_d = max(blk_hi_d, w_pos[w]);
            } else {
                blk_any_s = 1; blk_hi_s = max(blk_hi_s, w_pos[w]);
                blk_lo = min(blk_lo, w_Lp[w] * BN);
                blk_max_used = max(blk_max_used, w_used[w]);
                blk_tt_lo = min(blk_tt_lo, w_tt[w]);
                blk_tt_hi = max(blk_tt_hi, w_tt[w]);
            }
        }
        if (blk_tt_hi < 0) blk_tt_lo = 0;
    }
    __syncthreads();
    if (blk_any_d) run_contiguous(0, blk_hi_d, 0, 0);
    if (blk_any_s) {
        run_contiguous(0, N - 1, 1, 0);
        for (int64_t seg = 1; seg <= blk_max_used && seg < max_seg; ++seg) {
            const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
            for (int64_t base = 0; base < BN * hot_pages; base += kTileKeys) {
                int n = 0;
                if (tid == 0) {
                    for (int64_t e = base; e < min(base + kTileKeys, BN * hot_pages); ++e) {
                        const int32_t li = hot_in[hbase + e * ho_cs];
                        if (li >= 0 && li < N) key_pos[n++] = (int32_t)(seg * N + li);
                    }
                    tile_n = n;
                }
                __syncthreads();
                if (tile_n > 0) { load_tile(tile_n); score_tile(tile_n, 2, seg); }
                __syncthreads();
            }
        }
        for (int64_t tt_val = blk_tt_lo; tt_val <= blk_tt_hi && tt_val < max_page; ++tt_val) {
            const int64_t cnt = sel_count[((s * gridDim.y + kh) * max_page + tt_val) * sc_rs];
            const int64_t pbase = ((s * gridDim.y + kh) * max_page + tt_val) * sp_rs;
            for (int64_t i = 0; i < cnt; ++i) {
                const int32_t p = sel_pages[pbase + i * sp_cs];
                if (p < 0) continue;
                if (tid < BN) hot_page[tid] = 0;
                __syncthreads();
                if (tid == 0) {
                    const int64_t seg = p / G, poff = (p % G) * BN;
                    const int64_t hbase = ((s * gridDim.y + kh) * max_seg + seg) * ho_rs;
                    for (int64_t j = 0; j < BN * hot_pages; ++j) {
                        const int32_t li = hot_in[hbase + j * ho_cs];
                        if (li >= 0 && li < N && li >= poff && li < poff + BN)
                            hot_page[li - poff] = 1;
                    }
                }
                __syncthreads();
                for (int64_t base = 0; base < BN; base += kTileKeys) {
                    int n = 0;
                    if (tid == 0) {
                        for (int64_t j = base; j < min(base + kTileKeys, BN); ++j)
                            if (!hot_page[j]) key_pos[n++] = (int32_t)(p * BN + j);
                        tile_n = n;
                    }
                    __syncthreads();
                    if (tile_n > 0) { load_tile(tile_n); score_tile(tile_n, 3, tt_val); }
                    __syncthreads();
                }
            }
        }
        if (blk_lo <= blk_hi_s) run_contiguous(blk_lo, blk_hi_s, 4, 0);
    }

    if (!valid) return;
    l_i += swap16_fi(l_i);
    const float inv = (l_i > 0.0f) ? (vds / l_i) : 0.0f;
    const int64_t gh = kh * gqa + c;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t tw[4];
        #pragma unroll
        for (int e = 0; e < 8; e += 2)
            tw[e >> 1] = (uint32_t)f32_to_bf16(acc[dt][e] * inv) |
                         ((uint32_t)f32_to_bf16(acc[dt][e + 1] * inv) << 16);
        *(uint4*)((uint16_t*)out + (size_t)rrow * o_rs + gh * o_hs + dt * 16 + 8 * h) =
            make_uint4(tw[0], tw[1], tw[2], tw[3]);
    }
}
extern "C" int r4d_rad_sculpt_attn_sel(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 11) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q = r4d_opt(a, 0);
    const RadTensor* kv = r4d_opt(a, 1);
    const RadTensor* bt = r4d_opt(a, 2);
    const RadTensor* su = r4d_opt(a, 3);
    const RadTensor* kdes = r4d_opt(a, 4);
    const RadTensor* vdes = r4d_opt(a, 5);
    const RadTensor* cus = r4d_opt(a, 6);
    const RadTensor* hot = r4d_opt(a, 7);
    const RadTensor* sel_pages = r4d_opt(a, 8);
    const RadTensor* sel_count = r4d_opt(a, 9);
    const RadTensor* out = r4d_opt(a, 10);
    if (!q || !kv || !bt || !su || !hot || !sel_pages || !sel_count || !out)
        return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->rank != 4 || bt->dtype != RAD_I32 ||
        su->dtype != RAD_I32 || hot->dtype != RAD_I32 || sel_pages->dtype != RAD_I32 ||
        sel_count->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const bool i8 = kv->dtype == RAD_I8;
    if (!i8 && kv->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long long head_dim = r4d_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const long long gqa = r4d_geti_or(a, "gqa", 1);
    const long long block_size = r4d_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const long long page_size = r4d_geti_or(a, "page_size", 128);
    const long long seg_pages = r4d_geti_or(a, "seg_pages", 32);
    const long long hot_pages = r4d_geti_or(a, "hot_pages", 1);
    const long long local_pages = r4d_geti_or(a, "local_pages", 8);
    const long long dense_thr = r4d_geti_or(a, "dense_kv_threshold", 16384);
    const long long dense_from = r4d_geti_or(a, "dense_from", -1);
    if (head_dim != kHd || gqa != 16 || block_size != 16 || page_size <= 0 || seg_pages <= 0 ||
        hot_pages < 0 || local_pages < 0 || dense_thr < 0) return R4D_NO(RAD_E_SHAPE);
    if (page_size * seg_pages > 4096 || page_size * hot_pages > 4096) return R4D_NO(RAD_E_SHAPE);
    const long long kv_heads = kv->shape[1];
    /* q and out are rank 3 [rows, heads, dim] from the device test, or
     * rank 2 [rows, heads*dim] as the arch issues them. */
    const long long q_ds = q->rank >= 2 ? q->stride[q->rank - 1] : 1;
    const long long q_rs = q->rank >= 3 ? q->stride[q->rank - 3]
                                        : (q->rank == 2 ? q->shape[1] * q_ds : 0);
    const long long q_hs = q->rank >= 3 ? q->stride[q->rank - 2] : kHd * q_ds;
    const long long o_ds = out->rank >= 2 ? out->stride[out->rank - 1] : 1;
    const long long o_rs = out->rank >= 3 ? out->stride[out->rank - 3]
                                          : (out->rank == 2 ? out->shape[1] * o_ds : 0);
    const long long o_hs = out->rank >= 3 ? out->stride[out->rank - 2] : kHd * o_ds;
    if (kv_heads <= 0 || q->rank < 2 || q->rank > 3 || out->rank < 2 || out->rank > 3 ||
        (q->rank == 3 && q->shape[q->rank - 2] != gqa * kv_heads) ||
        (q->rank == 2 && q->shape[1] != gqa * kv_heads * kHd) ||
        (out->rank == 3 && out->shape[out->rank - 2] != gqa * kv_heads) ||
        (out->rank == 2 && out->shape[1] != gqa * kv_heads * kHd))
        return R4D_NO(RAD_E_SHAPE);
    if (i8) {
        if (kv->shape[3] != 2 * kHd + 4 || kv->stride[3] != 1) return R4D_NO(RAD_E_SHAPE);
    } else if (kv->shape[3] < 2 * kHd) return R4D_NO(RAD_E_SHAPE);
    const long long n_seq = r4d_numel(su);
    if (n_seq <= 0 || hot->rank != 4 || sel_pages->rank != 4 || sel_count->rank != 3 ||
        hot->shape[0] < n_seq || hot->shape[1] < kv_heads ||
        sel_pages->shape[0] < n_seq || sel_pages->shape[1] < kv_heads ||
        sel_count->shape[0] < n_seq || sel_count->shape[1] < kv_heads)
        return R4D_NO(RAD_E_SHAPE);
    if (hot->shape[3] != page_size * hot_pages) return R4D_NO(RAD_E_SHAPE);
    if (cus && (cus->dtype != RAD_I32 || r4d_numel(cus) != n_seq + 1)) return R4D_NO(RAD_E_SHAPE);
    if (kdes && kdes->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (vdes && vdes->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    const long long rows = r4d_numel(q) / (gqa * kv_heads * kHd);
    if (rows <= 0 || !cus && rows % n_seq != 0) return R4D_NO(RAD_E_SHAPE);
    const long long max_seg = hot->shape[2], max_page = sel_pages->shape[2];
    if (max_seg < 1 || max_page < 1) return R4D_NO(RAD_E_SHAPE);

    const long long sb = kv->stride[0], sh = kv->stride[1], so = kv->stride[2], sd = kv->stride[3];
    const long long bt_rs = bt->rank >= 2 ? bt->stride[bt->rank - 2] : 0;
    const long long bt_cs = bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1;
    const long long kdes_rs = kdes && kdes->rank >= 2 ? kdes->stride[0] : 1;
    const long long kdes_cs = kdes && kdes->rank >= 2 ? kdes->stride[1] : 1;
    const long long vdes_rs = vdes && vdes->rank >= 2 ? vdes->stride[0] : 1;
    const long long vdes_cs = vdes && vdes->rank >= 2 ? vdes->stride[1] : 1;
    const long long ho_rs = hot->stride[2], ho_cs = hot->stride[3];
    const long long sp_rs = sel_pages->stride[2], sp_cs = sel_pages->stride[3];
    const long long sc_rs = sel_count->stride[2];
    const float scale = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHd));

    /* Tiles are per sequence: grid.x = tiles of 4 rows within one
     * sequence, grid.z = sequence. Over-launching grid.x to
     * ceil(rows/4) is safe -- blocks past a sequence's qlen exit
     * via row_valid. */
    dim3 grid((unsigned)((rows + 3) / 4), (unsigned)kv_heads, (unsigned)n_seq);
    /* WMMA variant (production since 2026-12-20, SC-042): one warp per query position (16 rows per block),
     * all 16 GQA heads as the WMMA M axis. Fragment staging assumes
     * contiguous innermost strides (q_ds == o_ds == 1), as issued by
     * the arch and the device test; otherwise fall through to the
     * scalar kernel below. */
    if (q_ds == 1 && o_ds == 1) {
    dim3 wgrid((unsigned)((rows + 15) / 16), (unsigned)kv_heads, (unsigned)n_seq);
    if (i8) {
        hipLaunchKernelGGL(sculpt_attn_sel_wmma_kernel<true>, wgrid, dim3(512), 0,
                           (hipStream_t)stream,
                           (const __hip_bfloat16*)r4d_addr(q),
                           (const void*)r4d_addr(kv), sb, sh, so, sd,
                           (const int32_t*)r4d_addr(bt), bt_rs, bt_cs,
                           (const int32_t*)r4d_addr(su),
                           cus ? (const int32_t*)r4d_addr(cus) : nullptr,
                           kdes ? (const float*)r4d_addr(kdes) : nullptr, kdes_rs, kdes_cs,
                           vdes ? (const float*)r4d_addr(vdes) : nullptr, vdes_rs, vdes_cs,
                           (const int32_t*)r4d_addr(hot), ho_rs, ho_cs,
                           (const int32_t*)r4d_addr(sel_pages), sp_rs, sp_cs,
                           (const int32_t*)r4d_addr(sel_count), sc_rs,
                           (__hip_bfloat16*)r4d_addr(out),
                           q_rs, q_hs, q_ds, o_rs, o_hs, o_ds,
                           scale, page_size, seg_pages, hot_pages, local_pages, dense_thr,
                           dense_from, gqa, max_seg, max_page, rows, cus != nullptr);
    } else {
        hipLaunchKernelGGL(sculpt_attn_sel_wmma_kernel<false>, wgrid, dim3(512), 0,
                           (hipStream_t)stream,
                           (const __hip_bfloat16*)r4d_addr(q),
                           (const void*)r4d_addr(kv), sb, sh, so, sd,
                           (const int32_t*)r4d_addr(bt), bt_rs, bt_cs,
                           (const int32_t*)r4d_addr(su),
                           cus ? (const int32_t*)r4d_addr(cus) : nullptr,
                           kdes ? (const float*)r4d_addr(kdes) : nullptr, kdes_rs, kdes_cs,
                           vdes ? (const float*)r4d_addr(vdes) : nullptr, vdes_rs, vdes_cs,
                           (const int32_t*)r4d_addr(hot), ho_rs, ho_cs,
                           (const int32_t*)r4d_addr(sel_pages), sp_rs, sp_cs,
                           (const int32_t*)r4d_addr(sel_count), sc_rs,
                           (__hip_bfloat16*)r4d_addr(out),
                           q_rs, q_hs, q_ds, o_rs, o_hs, o_ds,
                           scale, page_size, seg_pages, hot_pages, local_pages, dense_thr,
                           dense_from, gqa, max_seg, max_page, rows, cus != nullptr);
    }
    { const hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; }
    return RAD_OK;
    }
    auto launch_attn = [&](bool i8_) {
        if (i8_) {
            hipLaunchKernelGGL(sculpt_attn_sel_kernel<true>, grid, dim3(512), 0,
                               (hipStream_t)stream,
                               (const __hip_bfloat16*)r4d_addr(q),
                               (const void*)r4d_addr(kv), sb, sh, so, sd,
                               (const int32_t*)r4d_addr(bt), bt_rs, bt_cs,
                               (const int32_t*)r4d_addr(su),
                               cus ? (const int32_t*)r4d_addr(cus) : nullptr,
                               kdes ? (const float*)r4d_addr(kdes) : nullptr, kdes_rs, kdes_cs,
                               vdes ? (const float*)r4d_addr(vdes) : nullptr, vdes_rs, vdes_cs,
                               (const int32_t*)r4d_addr(hot), ho_rs, ho_cs,
                               (const int32_t*)r4d_addr(sel_pages), sp_rs, sp_cs,
                               (const int32_t*)r4d_addr(sel_count), sc_rs,
                               (__hip_bfloat16*)r4d_addr(out),
                               q_rs, q_hs, q_ds,
                               o_rs, o_hs, o_ds,
                               scale, page_size, seg_pages, hot_pages, local_pages, dense_thr,
                               dense_from, gqa, max_seg, max_page, rows, cus != nullptr);
        } else {
            hipLaunchKernelGGL(sculpt_attn_sel_kernel<false>, grid, dim3(512), 0,
                               (hipStream_t)stream,
                               (const __hip_bfloat16*)r4d_addr(q),
                               (const void*)r4d_addr(kv), sb, sh, so, sd,
                               (const int32_t*)r4d_addr(bt), bt_rs, bt_cs,
                               (const int32_t*)r4d_addr(su),
                               cus ? (const int32_t*)r4d_addr(cus) : nullptr,
                               kdes ? (const float*)r4d_addr(kdes) : nullptr, kdes_rs, kdes_cs,
                               vdes ? (const float*)r4d_addr(vdes) : nullptr, vdes_rs, vdes_cs,
                               (const int32_t*)r4d_addr(hot), ho_rs, ho_cs,
                               (const int32_t*)r4d_addr(sel_pages), sp_rs, sp_cs,
                               (const int32_t*)r4d_addr(sel_count), sc_rs,
                               (__hip_bfloat16*)r4d_addr(out),
                               q_rs, q_hs, q_ds,
                               o_rs, o_hs, o_ds,
                               scale, page_size, seg_pages, hot_pages, local_pages, dense_thr,
                               dense_from, gqa, max_seg, max_page, rows, cus != nullptr);
        }
    };
    launch_attn(i8);
    { const hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; }
    return RAD_OK;
}