/* poolread.hip -- the pooled reads' plan and exchange kernels. See poolread.h. */
#include <hip/hip_runtime.h>

#include "poolread.h"

namespace {

using rad::kPoMaxSlots;

/* A lockstep violation (a rank waiting for a half no rank sends) traps rather than hanging the
 * card: about seven seconds of 2-tick sleeps. */
constexpr unsigned long long kPoSpinMax = 1ull << 26;

/* One block. Every rank runs the same plan on the same picks and miss table; each keeps its own
 * part of it. `slots` = rows * top_k <= kPoMaxSlots <= blockDim.x. */
__global__ __launch_bounds__(256) void rad_po_plan(const int32_t* __restrict__ ids,
                                                   const int32_t* __restrict__ sorted,
                                                   void* const* __restrict__ ft, rad::PoBases bs,
                                                   int world, int rank, int slots, int top_k,
                                                   int n_ff, rad::PoPart* __restrict__ part,
                                                   rad::PoCtl* __restrict__ ctl) {
    __shared__ const uint8_t* s_w[kPoMaxSlots];   /* pick j's pool address when pooled */
    __shared__ int s_own[kPoMaxSlots];            /* pick j's owner */
    __shared__ int s_guest[kPoMaxSlots];          /* this rank computes a guest half of pick j */
    __shared__ int s_live, s_send, s_recv, s_any;
    const int t = threadIdx.x;
    if (t == 0) s_live = s_send = s_recv = s_any = 0;
    __syncthreads();
    int lo = 0, hi = 0;
    if (t < slots) {
        const int e = ids[t];
        const int o = e >= 0 ? rad::po_owner(bs, world, e) : -1;
        s_own[t] = o;
        s_w[t] = o >= 0 ? (const uint8_t*)ft[e] : nullptr;
        if (s_w[t]) atomicOr(&s_any, 1);
        if (sorted[t] >= 0) atomicAdd(&s_live, 1);
    }
    __syncthreads();
    /* Own rows: whole, or this rank's half of a pooled pick (none at a rank that does not read). */
    if (t < slots) {
        rad::PoPart p{nullptr, 0, 0, 0, 0};
        const int j = sorted[t];
        if (j >= 0) {
            p.r1 = 2 * n_ff;
            if (s_w[j]) {
                rad::po_cols(bs, rank, rank, n_ff, &lo, &hi);
                p.r0 = lo;
                p.r1 = hi;
                for (int h = 0; h < 2; ++h)
                    if (!(lo == h * n_ff && hi == (h + 1) * n_ff)) {
                        const int i = atomicAdd(&s_recv, 1);
                        ctl->recv[i] = rad::PoXfer{t, j, h, 0};
                    }
            }
        }
        part[t] = p;
        s_guest[t] = 0;
        if (s_w[t] && s_own[t] != rank) {
            rad::po_cols(bs, s_own[t], rank, n_ff, &lo, &hi);
            s_guest[t] = lo < hi;
        }
    }
    __syncthreads();
    /* Guests: pick j's half in the free row past the live count at this rank's guest index. The
     * picks this rank computes as guest are not its own, so they fit in the rows it left dead. */
    if (t < slots && s_guest[t]) {
        int g = 0;
        for (int i = 0; i < t; ++i) g += s_guest[i];
        const int row = s_live + g;
        if (row < slots) {
            rad::po_cols(bs, s_own[t], rank, n_ff, &lo, &hi);
            part[row] = rad::PoPart{s_w[t], lo, hi, t / top_k, 0};
            const int i = atomicAdd(&s_send, 1);
            ctl->send[i] = rad::PoXfer{row, t, lo == 0 ? 0 : 1, 0};
        }
    }
    __syncthreads();
    if (t == 0) {
        /* Pooled anywhere, not only here: a rank with nothing to send or receive still advances
         * its sequence, so every rank keeps the same count. */
        ctl->active = s_any;
        ctl->n_send = s_send;
        ctl->n_recv = s_recv;
    }
}

__device__ __forceinline__ unsigned int po_load_sys(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* One block. Sends first, then waits, so no rank waits on one that is itself waiting. */
__global__ __launch_bounds__(256) void rad_po_exchange(rad::PoCtl* __restrict__ ctl,
                                                       uint16_t* __restrict__ egu, int n_ff,
                                                       rad::PoArea a) {
    __shared__ int s_act, s_ns, s_nr;
    __shared__ unsigned int s_seq;
    const int t = threadIdx.x;
    if (t == 0) {
        s_act = ctl->active;
        s_seq = ctl->seq + 1;
        s_ns = ctl->n_send;
        s_nr = ctl->n_recv;
    }
    __syncthreads();
    if (!s_act) return;
    const unsigned int seq = s_seq;
    const int par = (int)(seq & 1u);
    const int nv = n_ff / 8;   /* 16-byte words in a half */
    const size_t ld = 2 * (size_t)n_ff;
    auto slot = [&](int j, int h) {
        return (uint4*)(a.scratch + (((size_t)par * kPoMaxSlots + (size_t)j) * 2 + (size_t)h) * n_ff);
    };
    for (int s = 0; s < s_ns; ++s) {
        const rad::PoXfer x = ctl->send[s];
        const uint4* src = (const uint4*)(egu + (size_t)x.row * ld + (size_t)x.half * n_ff);
        uint4* dst = slot(x.j, x.half);
        for (int i = t; i < nv; i += blockDim.x) dst[i] = src[i];
    }
    if (s_ns) {
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
            for (int s = 0; s < s_ns; ++s) {
                const rad::PoXfer x = ctl->send[s];
                __hip_atomic_store(&a.flags[x.j * 2 + x.half], seq, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
    for (int r = t; r < s_nr; r += blockDim.x) {
        const rad::PoXfer x = ctl->recv[r];
        const unsigned int* f = &a.flags[x.j * 2 + x.half];
        unsigned long long z = 0;
        while ((int)(po_load_sys(f) - seq) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > kPoSpinMax) __builtin_trap();
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    for (int r = 0; r < s_nr; ++r) {
        const rad::PoXfer x = ctl->recv[r];
        const uint4* src = slot(x.j, x.half);
        uint4* dst = (uint4*)(egu + (size_t)x.row * ld + (size_t)x.half * n_ff);
        for (int i = t; i < nv; i += blockDim.x) dst[i] = src[i];
    }
    if (t == 0) ctl->seq = seq;
}

}  // namespace

extern "C" int rad_po_plan_launch(const int32_t* ids, const int32_t* sorted, void* const* ft,
                                  rad::PoBases bases, int world, int rank, int slots, int top_k,
                                  int n_ff, rad::PoPart* part, rad::PoCtl* ctl, void* stream) {
    if (slots <= 0 || slots > kPoMaxSlots) return -1;
    hipLaunchKernelGGL(rad_po_plan, dim3(1), dim3(256), 0, (hipStream_t)stream, ids, sorted, ft,
                       bases, world, rank, slots, top_k, n_ff, part, ctl);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_po_exchange_launch(rad::PoCtl* ctl, uint16_t* egu, int n_ff, rad::PoArea area,
                                      void* stream) {
    hipLaunchKernelGGL(rad_po_exchange, dim3(1), dim3(256), 0, (hipStream_t)stream, ctl, egu, n_ff,
                       area);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
