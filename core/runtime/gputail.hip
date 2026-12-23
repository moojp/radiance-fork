/* gputail.hip -- rank-side and tail-side HIP kernels for the bounded AQL-synced GpuTail backend.
 *
 * Rank GPU:
 *   - gt_post_k / r4dchain_gt_post_k: partitions routed experts against the static PeerMask
 *     (zero pointer chasing), strips Tier::PeerVRAM experts from rank eoff/sorted/inv
 *     unconditionally, and either completes `sig_word = 0` directly (when empty or dead) or
 *     publishes the active ring slot's Mailbox for the tail worker.
 *   - gt_merge_k / r4dchain_gt_merge_k: runs strictly behind hardware BARRIER_AND (zero spin-wait,
 *     zero cross-block sync, zero watchdog); copies reduced rows into edn if meta->ok == 1.
 *   - gt_merge_add_k / r4dchain_gt_merge_add_k: runs strictly behind hardware BARRIER_AND; adds
 *     on-tail bf16 partial sums into post-gather y if meta->ok == 1.
 * Tail GPU (plain non-chained launches — safe across heterogeneous rank/tail architectures, zero
 * PCIe AtomicOp RMWs to host RAM):
 *   - gt_copy_plane_k: fused link copy into pinned plane.
 *   - gt_gather_plane_k: on-tail weighted bf16 partial gather into pinned plane.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "gputail_proto.h"
#include "../device/chain_kernel.h"
#include "../device/device.h"

namespace {

constexpr int kPostThreads  = 512;
constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks  = rad::gt::kMergeBlocks;

__device__ __forceinline__ float gt_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t gt_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Exclusive prefix sum of `v` over the block; `*tot` receives the total sum. */
__device__ int gt_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void gt_post_body(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T,
    int ne, rad::gt::PeerMask mask, const int8_t* __restrict__ aq, const float* __restrict__ as,
    const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer,
    int gather_mode, rad::gt::Mailbox* box0, rad::gt::Mailbox* box1, rad::gt::Ctl* ctl,
    rad::gt::HostStats* host_st, uint64_t* sig_word) {
    constexpr int kPostLdsSlots = 2560;
    __shared__ int s_sorted[kPostLdsSlots];
    const bool use_global_tmp = T > kPostLdsSlots;
    int32_t* const s_tmp = use_global_tmp ? ctl->sorted_tmp : s_sorted;
    __shared__ int s_w[33];
    __shared__ int s_dead;
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;

    if (tid == 0) {
        s_dead = (host_st && __hip_atomic_load(&host_st->dead, __ATOMIC_ACQUIRE,
                                               __HIP_MEMORY_SCOPE_SYSTEM) != 0u)
                     ? 1
                     : 0;
    }
    __syncthreads();

    int c0 = 0, cnt = 0, peer = 0;
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && rad::gt::mask_has(mask, tid)) peer = 1;
    }

    int n_jobs = 0;
    const int jg = gt_scan(peer, s_w, &n_jobs);

    /* Empty pass: zero peer experts routed -> complete hardware signal directly on rank GPU. */
    if (n_jobs == 0) {
        if (tid == 0) {
            ctl->active_ok = 0u;
            ctl->active_rows = 0;
            if (sig_word)
                __hip_atomic_store(sig_word, 0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }

    for (int i = tid; i < T; i += blockDim.x) s_tmp[i] = sorted[i];
    /* On RDNA3/RDNA4 WGP execution, 512 threads span two CUs with separate L0 vector caches.
     * When s_tmp falls back to global VRAM (prefill T > 2560), flush and invalidate L0 across
     * the agent around the barrier so every wave observes coherent writes to ctl->sorted_tmp. */
    if (use_global_tmp) __threadfence();
    __syncthreads();
    if (use_global_tmp) __threadfence();

    int vt = 0, gt_tot = 0;
    const int vpre = gt_scan(peer ? 0 : cnt, s_w, &vt);
    const int gpre = gt_scan(peer ? cnt : 0, s_w, &gt_tot);

    /* Unconditionally strip all Tier::PeerVRAM experts from rank eoff/sorted/inv so rank GEMMs
     * never dereference peer pointers even after a tail failure. */
    if (tid < ne) eoff[tid] = vpre;
    if (tid == 0) eoff[ne] = vt;
    if (cnt > 0 && !peer) {
        for (int i = 0; i < cnt; ++i) {
            const int f = s_tmp[c0 + i];
            sorted[vpre + i] = f;
            if (inv && f >= 0) inv[f] = vpre + i;
        }
    }

    const int grow0 = vt + gpre;
    const bool valid_bounds = !s_dead && gt_tot > 0 && gt_tot <= rad::kGpuTailTileSlots &&
                              n_jobs <= rad::kGpuTailMaxNe && (vt + gt_tot) <= T;

    if (!valid_bounds) {
        if (peer) {
            for (int i = 0; i < cnt; ++i) {
                const int f = s_tmp[c0 + i];
                sorted[grow0 + i] = -1;
                if (inv && f >= 0) inv[f] = -1;
            }
        }
        if (tid == 0) {
            ctl->active_ok = 0u;
            ctl->active_rows = 0;
            if (!s_dead && host_st) {
                __hip_atomic_store(&host_st->err_layer, (uint32_t)layer, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            if (sig_word)
                __hip_atomic_store(sig_word, 0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }

    if (tid == 0) {
        const uint32_t s = rad::gt::next_seq(ctl->post_seq);
        ctl->post_seq      = s;
        ctl->active_ok     = 1u;
        ctl->active_slot   = s & (rad::gt::kRingSlots - 1u);
        ctl->active_rows   = gt_tot;
        ctl->active_gather = gather_mode;
        s_seq = s;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    rad::gt::Mailbox* const box = (seq & 1u) ? box1 : box0;

    if (peer) {
        box->jobs[jg] = { tid, grow0, cnt, tid & 1 };
        for (int i = 0; i < cnt; ++i) {
            const int f = s_tmp[c0 + i];
            sorted[grow0 + i] = gather_mode ? -1 : f;
            if (inv && f >= 0) inv[f] = gather_mode ? -1 : (grow0 + i);
            ctl->list[gpre + i] = grow0 + i;
            box->slot[gpre + i] = f;
            if (gather_mode && ew && f >= 0)
                box->ew[gpre + i] = ew_f32 ? ((const float*)ew)[f]
                                           : gt_bf(((const uint16_t*)ew)[f]);
        }
    }

    int8_t* const box_aq = (int8_t*)(uintptr_t)box->aq_dev;
    float* const  box_as = (float*)(uintptr_t)box->as_dev;
    const int nq = (rows * n_embd) / 16;
    for (int i = tid; i < nq; i += blockDim.x)
        ((uint4*)box_aq)[i] = ((const uint4*)aq)[i];
    for (int i = tid; i < rows * n_as; i += blockDim.x)
        box_as[i] = as[i];

    if (tid == 0) {
        box->layer       = layer;
        box->rows        = rows;
        box->n_embd      = n_embd;
        box->n_as        = n_as;
        box->top_k       = top_k;
        box->n_jobs      = n_jobs;
        box->n_rows      = gt_tot;
        box->gather_mode = gather_mode;
        box->ew_f32      = ew_f32;
        box->sig_word    = (uint64_t)(uintptr_t)sig_word;
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0)
        __hip_atomic_store(&box->seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(kPostThreads) void gt_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T,
    int ne, rad::gt::PeerMask mask, const int8_t* __restrict__ aq, const float* __restrict__ as,
    const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer,
    int gather_mode, rad::gt::Mailbox* box0, rad::gt::Mailbox* box1, rad::gt::Ctl* ctl,
    rad::gt::HostStats* host_st, uint64_t* sig_word) {
    gt_post_body(eoff, sorted, inv, T, ne, mask, aq, as, ew, ew_f32, rows, n_embd, n_as, top_k,
                 layer, gather_mode, box0, box1, ctl, host_st, sig_word);
}

__global__ __launch_bounds__(kPostThreads) void r4dchain_gt_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T,
    int ne, rad::gt::PeerMask mask, const int8_t* __restrict__ aq, const float* __restrict__ as,
    const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer,
    int gather_mode, rad::gt::Mailbox* box0, rad::gt::Mailbox* box1, rad::gt::Ctl* ctl,
    rad::gt::HostStats* host_st, uint64_t* sig_word) {
    rad_chain_wait();
    gt_post_body(eoff, sorted, inv, T, ne, mask, aq, as, ew, ew_f32, rows, n_embd, n_as, top_k,
                 layer, gather_mode, box0, box1, ctl, host_st, sig_word);
    rad_chain_done();
}

/* Rank-side merge: runs strictly after hardware BARRIER_AND(rank_ev_). Zero spin-wait. */
__device__ __forceinline__ void gt_merge_body(const rad::gt::Ctl* ctl,
                                              const rad::gt::OutMeta* meta0,
                                              const rad::gt::OutMeta* meta1,
                                              const uint16_t* plane0, const uint16_t* plane1,
                                              uint16_t* edn, int n_embd) {
    if (!ctl->active_ok) return;
    const int n_g = ctl->active_rows;
    if (n_g <= 0) return;
    const uint32_t slot = ctl->active_slot & 1u;
    const rad::gt::OutMeta* const meta = slot ? meta1 : meta0;
    if (!meta || __hip_atomic_load(&meta->ok, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0u)
        return;
    const uint16_t* const plane = slot ? plane1 : plane0;
    const int w64 = n_embd / 4;
    for (int r = blockIdx.x; r < n_g; r += gridDim.x) {
        const int row = ctl->list[r];
        const uint64_t* src = (const uint64_t*)(plane + (size_t)r * n_embd);
        uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
        for (int w = threadIdx.x; w < w64; w += blockDim.x)
            dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(kMergeThreads) void gt_merge_k(
    const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0, const rad::gt::OutMeta* meta1,
    const uint16_t* plane0, const uint16_t* plane1, uint16_t* edn, int n_embd) {
    gt_merge_body(ctl, meta0, meta1, plane0, plane1, edn, n_embd);
}

__global__ __launch_bounds__(kMergeThreads) void r4dchain_gt_merge_k(
    const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0, const rad::gt::OutMeta* meta1,
    const uint16_t* plane0, const uint16_t* plane1, uint16_t* edn, int n_embd) {
    rad_chain_wait();
    gt_merge_body(ctl, meta0, meta1, plane0, plane1, edn, n_embd);
    rad_chain_done();
}

/* Rank-side partial-gather merge_add: runs strictly after hardware BARRIER_AND(rank_ev_). */
__device__ __forceinline__ void gt_merge_add_body(const rad::gt::Ctl* ctl,
                                                  const rad::gt::OutMeta* meta0,
                                                  const rad::gt::OutMeta* meta1,
                                                  const uint16_t* plane0, const uint16_t* plane1,
                                                  uint16_t* dst, int n_embd) {
    if (!ctl->active_ok || ctl->active_rows <= 0) return;
    const uint32_t slot = ctl->active_slot & 1u;
    const rad::gt::OutMeta* const meta = slot ? meta1 : meta0;
    if (!meta || __hip_atomic_load(&meta->ok, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0u)
        return;
    const uint16_t* const plane = slot ? plane1 : plane0;

    __shared__ int s_ntok, s_tok;
    if (threadIdx.x == 0)
        s_ntok = (int)__hip_atomic_load(&meta->n_tok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    const int n_tok = s_ntok;
    const int w4 = n_embd / 4;

    for (int u = blockIdx.x; u < n_tok; u += gridDim.x) {
        if (threadIdx.x == 0)
            s_tok = (int)__hip_atomic_load(&meta->tok[u], __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        const int t = s_tok;
        uint64_t* dst64 = (uint64_t*)(dst + (size_t)t * n_embd);
        const uint64_t* src64 = (const uint64_t*)(plane + (size_t)u * n_embd);
        for (int w = threadIdx.x; w < w4; w += blockDim.x) {
            const uint64_t sv =
                __hip_atomic_load(src64 + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t dv = dst64[w];
            uint64_t out = 0ull;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t sb = (uint16_t)((sv >> (16 * k)) & 0xFFFFu);
                const uint16_t db = (uint16_t)((dv >> (16 * k)) & 0xFFFFu);
                const uint16_t rb = gt_f2bf(gt_bf(db) + gt_bf(sb));
                out |= (uint64_t)rb << (16 * k);
            }
            dst64[w] = out;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kMergeThreads) void gt_merge_add_k(
    const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0, const rad::gt::OutMeta* meta1,
    const uint16_t* plane0, const uint16_t* plane1, uint16_t* dst, int n_embd) {
    gt_merge_add_body(ctl, meta0, meta1, plane0, plane1, dst, n_embd);
}

__global__ __launch_bounds__(kMergeThreads) void r4dchain_gt_merge_add_k(
    const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0, const rad::gt::OutMeta* meta1,
    const uint16_t* plane0, const uint16_t* plane1, uint16_t* dst, int n_embd) {
    rad_chain_wait();
    gt_merge_add_body(ctl, meta0, meta1, plane0, plane1, dst, n_embd);
    rad_chain_done();
}

/* Tail GPU: narrow link copy (128 threads, 16 uint4 loads in flight). Plain non-chained launch
 * so heterogeneous rank/tail architectures never inherit rank's chaining probe. */
__global__ __launch_bounds__(128) void gt_copy_plane_k(uint4* __restrict__ dst,
                                                       const uint4* __restrict__ src,
                                                       uint64_t n16) {
    constexpr int kDepth = 16;
    uint64_t i = threadIdx.x;
    for (; i + (uint64_t)(kDepth - 1) * 128 < n16; i += (uint64_t)kDepth * 128) {
        uint4 v[kDepth];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) v[k] = src[i + (uint64_t)k * 128];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) dst[i + (uint64_t)k * 128] = v[k];
    }
    if (i < n16) {
        uint4 v[kDepth];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const uint64_t j = i + (uint64_t)k * 128;
            v[k] = src[j < n16 ? j : n16 - 1];
        }
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const uint64_t j = i + (uint64_t)k * 128;
            if (j < n16) dst[j] = v[k];
        }
    }
}

/* Tail GPU: on-tail weighted top-k partial gather in native bf16. Plain non-chained launch. */
__global__ __launch_bounds__(128) void gt_gather_plane_k(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd) {
    constexpr int kMaxSlots = 32;
    __shared__ uint16_t s_ridx[kMaxSlots];
    __shared__ float    s_w[kMaxSlots];
    const int tid = threadIdx.x;

    for (int u = blockIdx.x; u < n_tok; u += gridDim.x) {
        const int p0 = tok_off[u];
        const int p1 = tok_off[u + 1];
        const int cnt = p1 - p0;
        const int cached = cnt <= kMaxSlots ? cnt : 0;
        if (tid < cached) {
            s_ridx[tid] = tok_ridx[p0 + tid];
            s_w[tid] = tok_w[p0 + tid];
        }
        __syncthreads();

        uint16_t* dst = plane + (size_t)u * n_embd;
        for (int c = tid * 8; c < n_embd; c += 128 * 8) {
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (int k = 0; k < cnt; ++k) {
                const int r = cached ? (int)s_ridx[k] : (int)tok_ridx[p0 + k];
                const float w = cached ? s_w[k] : tok_w[p0 + k];
                const uint4 v = *(const uint4*)(y_out + (size_t)r * n_embd + c);
                const uint32_t d[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a[2 * q]     += w * gt_bf((uint16_t)(d[q] & 0xFFFFu));
                    a[2 * q + 1] += w * gt_bf((uint16_t)(d[q] >> 16));
                }
            }
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint16_t lo = gt_f2bf(a[2 * q]);
                const uint16_t hi = gt_f2bf(a[2 * q + 1]);
                o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *(uint4*)(dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    }
}

}  /* namespace */

extern "C" int rad_gt_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T, int ne,
                                  rad::gt::PeerMask mask, const int8_t* aq, const float* as,
                                  const void* ew, int ew_f32, int rows, int n_embd, int n_as,
                                  int top_k, int layer, int gather_mode, rad::gt::Mailbox* box0,
                                  rad::gt::Mailbox* box1, rad::gt::Ctl* ctl,
                                  rad::gt::HostStats* host_st, uint64_t* sig_word, void* stream) {
    if (T <= 0 || T > rad::kGpuTailTileSlots || ne <= 0 || ne > rad::kGpuTailMaxNe ||
        rows <= 0 || rows > rad::kGpuTailTileRows || n_embd <= 0 || (n_embd % 16) != 0 ||
        n_embd > rad::kGpuTailMaxEmbd)
        return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream,
                           eoff, sorted, inv, T, ne, mask, aq, as, ew, ew_f32, rows, n_embd, n_as,
                           top_k, layer, gather_mode, box0, box1, ctl, host_st, sig_word);
    else
        hipLaunchKernelGGL(gt_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream, eoff,
                           sorted, inv, T, ne, mask, aq, as, ew, ew_f32, rows, n_embd, n_as, top_k,
                           layer, gather_mode, box0, box1, ctl, host_st, sig_word);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_copy_plane(void* dst, const void* src, uint64_t bytes, void* stream) {
    if (bytes == 0 || (((uintptr_t)dst | (uintptr_t)src | (uintptr_t)bytes) & 15u)) return -1;
    hipLaunchKernelGGL(gt_copy_plane_k, dim3(1), dim3(128), 0, (hipStream_t)stream, (uint4*)dst,
                       (const uint4*)src, bytes / 16);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_gather_plane(uint16_t* plane, const uint16_t* y_out, const int32_t* tok_off,
                                   const uint16_t* tok_ridx, const float* tok_w, int n_tok,
                                   int n_embd, void* stream) {
    if (n_tok <= 0 || n_embd <= 0 || (n_embd % 8) != 0 || n_embd > rad::kGpuTailMaxEmbd) return -1;
    const int cap = n_tok <= 16 ? n_tok : 32;
    const unsigned blocks = (unsigned)(n_tok < cap ? n_tok : cap);
    hipLaunchKernelGGL(gt_gather_plane_k, dim3(blocks), dim3(128), 0, (hipStream_t)stream, plane,
                       y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_merge_launch(const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0,
                                   const rad::gt::OutMeta* meta1, const uint16_t* plane0,
                                   const uint16_t* plane1, uint16_t* edn, int n_embd,
                                   void* stream) {
    if (n_embd <= 0 || (n_embd % 4) != 0 || n_embd > rad::kGpuTailMaxEmbd) return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_merge_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, meta0, meta1, plane0, plane1, edn, n_embd);
    else
        hipLaunchKernelGGL(gt_merge_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, meta0, meta1, plane0, plane1, edn, n_embd);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_merge_add_launch(const rad::gt::Ctl* ctl, const rad::gt::OutMeta* meta0,
                                       const rad::gt::OutMeta* meta1, const uint16_t* plane0,
                                       const uint16_t* plane1, uint16_t* dst, int n_embd,
                                       void* stream) {
    if (n_embd <= 0 || (n_embd % 4) != 0 || n_embd > rad::kGpuTailMaxEmbd) return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_merge_add_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, meta0, meta1, plane0, plane1, dst, n_embd);
    else
        hipLaunchKernelGGL(gt_merge_add_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, meta0, meta1, plane0, plane1, dst, n_embd);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
