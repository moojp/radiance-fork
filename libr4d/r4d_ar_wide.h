#pragma once
#include "r4d_ar_seq.h"
#include "r4d_ar_shards.h"
#define R4D_AR_SPIN_MAX 4000000000ULL
#define R4D_AR_WIDE_MAX_BLOCKS 64
#define R4D_AR_NB_DESIGN 16
#define R4D_AR_WIDE_MAX_PEERS 7
#define RAD_ARW_PFX     r4d
#define RAD_ARW_UPFX    R4D
#define RAD_ARW_PEERS_T R4DArWidePeers
#include "../kernelcommon/rad_gpu_ar_wide.h"
#undef RAD_ARW_PFX
#undef RAD_ARW_UPFX
#undef RAD_ARW_PEERS_T

// The wake word of a wide instance: the first word of the line behind the flags and the check
// words (kernelcommon/rad_ar_entry.h allocates kWakeBytes past (WS + 2) * max_blocks words).
// Nothing reads it; the store only puts traffic on the path to each peer ahead of the push.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_wide_link_wake(const R4DArWidePeers<S, NPEERS>& peers) {
  if (threadIdx.x != 0) return;
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    __hip_atomic_store(&peers.flags[p][(size_t)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS], blockIdx.x,
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// r4d_ar_handshake with LDS-only barriers. Each wave waits for its own stores (s_wait_storecnt 0,
// or the full system fence at drain 1) and the barrier orders LDS only, so it does not wait on the
// counters' atomics or drop the vector caches.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_handshake_lds(const R4DArWidePeers<S, NPEERS>& peers,
                                                     unsigned int* __restrict__ my_flags, int b,
                                                     int rank, unsigned int val, int drain,
                                                     int acq, int pub) {
#if defined(__GFX12__)
  if (drain == 1) __threadfence_system();
  else asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  if (drain == 1) __threadfence_system();
  else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
  r4d_lds_barrier();
  const int tid = threadIdx.x;
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (pub) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r4d_ar_load_sys_rlx(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  r4d_lds_barrier();
  r4d_ar_acquire(acq);
}
