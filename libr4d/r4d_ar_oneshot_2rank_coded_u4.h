#pragma once
// r4d_ar_oneshot_2rank_coded_u4.h: zero-spill, zero-LDS-barrier 2-rank one-shot P2P / host-mailbox
// all-reduce using the 100% bit-exact lossless 12.125-bit BF16 exponent-delta codec (r4d_ar_arc.h
// format) with zero-LDS GFX12 DPP16 shuffles and 3 x uint4 coalesced bursts.
//
// Preserves exact BF16 bits (-0.0f, subnormals, +-Inf, NaN via 0xFF raw spill fallback) and sums
// rank 0 + rank 1 in ascending rank FP32 order (-ffp-contract=off) so GPU 0 and GPU 1 produce
// identical bits (0 ULP drift), cutting PCIe Gen4 traffic by ~24.2%.
//
// Compatible with both P2P VRAM (stage == 0) and pinned host-memory mailbox (stage != 0, via
// r4d_archk_keep / r4d_archk_moved), as well as r4dchain (chained decode launches).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_chain.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_arc.h"

#ifndef R4D_AR_SPIN_MAX
#define R4D_AR_SPIN_MAX 4000000000ULL
#endif
#ifndef R4D_AR_MAX_BLOCKS
#define R4D_AR_MAX_BLOCKS 512
#endif

namespace r4d_coded2 {

static constexpr int kGroup      = 64;
static constexpr int kEpl        = 8;
static constexpr int kLpg        = 8;
static constexpr int kWave       = 32;
static constexpr int kGpw        = 4;
static constexpr int kCg         = 16;   // 16 groups = 1024 BF16 elems = 128 int4 / wave-chunk
static constexpr int kNu4        = 3;    // 3 x uint4 payload per lane
static constexpr int kPayBytes   = kNu4 * kWave * 16;   // 1536 B
static constexpr int kBaseBytes  = kCg;                 // 16 B (1 x uint4 per wave-chunk)
static constexpr int kSpillBytes = 4 * kWave * 4;       // 512 B (128 u32 v.w, touched only on base==0xFF)
static constexpr int kChunkBytes = kPayBytes + kBaseBytes + kSpillBytes; // 2064 B (16.125 B/int4)

static constexpr unsigned int kBaseSalt  = 0x40000000u;
static constexpr unsigned int kSpillSalt = 0x80000000u;

__host__ __device__ constexpr long coded_u4_slot_bytes(long n_elem) {
  const long n_groups = (n_elem + kGroup - 1) / kGroup;
  const long n_chunks = (n_groups + kCg - 1) / kCg;
  return n_chunks * (long)kChunkBytes;
}

__host__ inline int coded_u4_ok(long n_elem, long dtype, long slot_stride_bytes) {
  if (dtype != 0 || n_elem <= 0 || (n_elem % kGroup) != 0) return 0;
  return coded_u4_slot_bytes(n_elem) <= slot_stride_bytes ? 1 : 0;
}

// Exact ascending-rank (rank 0 + rank 1) FP32 sum rounded back to BF16 (RTNE, NaN preserved),
// guaranteeing 0 ULP drift and bit-identical output on GPU 0 and GPU 1 even for distinct NaNs.
__device__ __forceinline__ int4 bf16_add_ordered(int4 my_raw, int4 peer_raw, int rank) {
  const int4 r0 = (rank == 0) ? my_raw : peer_raw;
  const int4 r1 = (rank == 0) ? peer_raw : my_raw;
  const unsigned a[4] = {(unsigned)r0.x, (unsigned)r0.y, (unsigned)r0.z, (unsigned)r0.w};
  const unsigned b[4] = {(unsigned)r1.x, (unsigned)r1.y, (unsigned)r1.z, (unsigned)r1.w};
  unsigned res[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a0 = __uint_as_float((a[j] & 0xFFFFu) << 16);
    const float b0 = __uint_as_float((b[j] & 0xFFFFu) << 16);
    const float a1 = __uint_as_float(a[j] & 0xFFFF0000u);
    const float b1 = __uint_as_float(b[j] & 0xFFFF0000u);
    res[j] = bf16_pack_hi(bf16_hi_rne_nan(a0 + b0), bf16_hi_rne_nan(a1 + b1));
  }
  return make_int4((int)res[0], (int)res[1], (int)res[2], (int)res[3]);
}

__device__ __forceinline__ unsigned pack_wave_bases(unsigned base) {
  // Zero-LDS DPP16 + permlanex16 gather: lane 0 receives b0 | (b1<<8) | (b2<<16) | (b3<<24).
  const unsigned b01 = base | (r4d_xor_lane_u32<8>(base) << 8);
  return b01 | (r4d_xor_lane_u32<16>(b01) << 16);
}

// Zero-LDS DPP16 lossless 12-bit BF16 ARC encoder (bit-identical to r4d_arc_enc in r4d_ar_arc.h,
// replacing LDS ds_bpermute round-trips with single-cycle packed DPP16 ROW_XMASK ops).
__device__ __forceinline__ R4dArcEnc r4d_arc_enc_dpp(int4 v, bool valid) {
  const unsigned d[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  unsigned u8[8], e8[8];
  unsigned emin = 255u, emax = 0u, bad = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    u8[2 * j]     = d[j] & 0xffffu;
    u8[2 * j + 1] = d[j] >> 16;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = u8[i];
    const unsigned e = (u >> 7) & 0xffu, m = u & 0x7fu;
    e8[i] = e;
    const unsigned e_lo = e ? e : 255u;
    emin = e_lo < emin ? e_lo : emin;
    emax = e > emax ? e : emax;
    bad |= (unsigned)(e == 0u && m != 0u) | (unsigned)(e == 255u);
  }
  if (!valid) { emin = 255u; emax = 0u; bad = 0u; }
  unsigned pk = (emin << 16) | (emax << 8) | bad;
  auto fold = [&](unsigned o) {
    const unsigned oe = o >> 16, ox = (o >> 8) & 0xffu, ob = o & 1u;
    emin = oe < emin ? oe : emin;
    emax = ox > emax ? ox : emax;
    bad |= ob;
    pk = (emin << 16) | (emax << 8) | bad;
  };
  fold(r4d_xor_lane_u32<1>(pk));
  fold(r4d_xor_lane_u32<2>(pk));
  fold(r4d_xor_lane_u32<4>(pk));
  R4dArcEnc r;
  const unsigned base = emin == 255u ? 1u : emin;
  r.base = (bad || emax > base + 14u) ? 0xFFu : base;
  const unsigned one_m_base = 1u - base;
  unsigned c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = u8[i], e = e8[i];
    c[i] = ((u & 0x8000u) >> 4) | ((u & 0x7fu) << 4) | (e ? (e + one_m_base) & 15u : 0u);
  }
  r.w[0] = c[0] | (c[1] << 12) | (c[2] << 24);
  r.w[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
  r.w[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
  return r;
}

__device__ __forceinline__ int4 r4d_arc_dec_fast(unsigned w0, unsigned w1, unsigned w2,
                                                 unsigned base) {
  unsigned c[8];
  c[0] = w0 & 0xfffu; c[1] = (w0 >> 12) & 0xfffu; c[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
  c[3] = (w1 >> 4) & 0xfffu; c[4] = (w1 >> 16) & 0xfffu; c[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
  c[6] = (w2 >> 8) & 0xfffu; c[7] = w2 >> 20;
  const unsigned bm1 = base - 1u;
  unsigned u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned ci = c[i], off = ci & 15u;
    u[i] = ((ci & 0x800u) << 4) | ((off ? bm1 + off : 0u) << 7) | ((ci >> 4) & 0x7fu);
  }
  int4 v;
  v.x = (int)(u[0] | (u[1] << 16)); v.y = (int)(u[2] | (u[3] << 16));
  v.z = (int)(u[4] | (u[5] << 16)); v.w = (int)(u[6] | (u[7] << 16));
  return v;
}

template <class CH>
__global__ void r4d_ar_oneshot_2rank_coded_u4_kernel(
    const int4* __restrict__ in4, char* peer_base, const char* my_base,
    int4* __restrict__ out4, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int n_groups, int n_chunks, long slot_stride_bytes,
    long base_off_bytes, long spill_off_bytes, int rank, int drain, int acq,
    unsigned int nbw, long stage) {
  if (CH::on) r4d_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  __shared__ unsigned int s_seq, s_slot;
  r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;

  char* pslot = peer_base + (size_t)slot * (size_t)slot_stride_bytes;
  const char* mslot = my_base + (size_t)slot * (size_t)slot_stride_bytes;
  uint4* p_pay        = (uint4*)pslot;
  uint4* p_base       = (uint4*)(pslot + base_off_bytes);
  unsigned int* p_sp  = (unsigned int*)(pslot + spill_off_bytes);
  const uint4* m_pay        = (const uint4*)mslot;
  const uint4* m_base       = (const uint4*)(mslot + base_off_bytes);
  const unsigned int* m_sp  = (const unsigned int*)(mslot + spill_off_bytes);
  const long md = r4d_archk_md(stage, my_base);

  const int cpb = (n_chunks + nb - 1) / nb;
  const int c0 = b * cpb;
  int c1 = c0 + cpb; if (c1 > n_chunks) c1 = n_chunks;

  if (drain == 4) {
    if (tid == 0)
      __hip_atomic_store(&peer_flags[b], s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
  }

  unsigned int hck = 0u;
  for (int c = c0 + wid; c < c1; c += nwarp) {
    const long cbase = (long)c * (kNu4 * kWave) + lane;
    auto enc_t = [&](int t, unsigned& b32) -> R4dArcEnc {
      const int g = c * kCg + t * kGpw + gw;
      const bool live = (g < n_groups);
      const int4 v = live ? in4[(size_t)g * kLpg + lig] : make_int4(0, 0, 0, 0);
      R4dArcEnc e = r4d_arc_enc_dpp(v, live);
      b32 = pack_wave_bases(e.base);
      if (live && e.base == 0xFFu) {
        e.w[0] = (unsigned)v.x; e.w[1] = (unsigned)v.y; e.w[2] = (unsigned)v.z;
        const size_t sp_idx = ((size_t)c * 4 + t) * kWave + lane;
        p_sp[sp_idx] = (unsigned)v.w;
        hck += r4d_archk_mix((unsigned)v.w, kSpillSalt + (unsigned)sp_idx);
      }
      return e;
    };
    unsigned b0, b1, b2, b3;
    const R4dArcEnc e0 = enc_t(0, b0);
    const R4dArcEnc e1 = enc_t(1, b1);
    const uint4 q0 = make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]);
    p_pay[cbase + 0 * kWave] = q0;
    hck += r4d_archk_u4(q0, 4u * (unsigned)(cbase + 0 * kWave));
    const R4dArcEnc e2 = enc_t(2, b2);
    const uint4 q1 = make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]);
    p_pay[cbase + 1 * kWave] = q1;
    hck += r4d_archk_u4(q1, 4u * (unsigned)(cbase + 1 * kWave));
    const R4dArcEnc e3 = enc_t(3, b3);
    const uint4 q2 = make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]);
    p_pay[cbase + 2 * kWave] = q2;
    hck += r4d_archk_u4(q2, 4u * (unsigned)(cbase + 2 * kWave));
    // Materialize b0..b3 while all 32 lanes are active so DPP16/permlanex16 cannot sink into lane 0.
    asm volatile("" : "+v"(b0), "+v"(b1), "+v"(b2), "+v"(b3));
    if (lane == 0) {
      const uint4 bu = make_uint4(b0, b1, b2, b3);
      p_base[c] = bu;
      hck += r4d_archk_u4(bu, kBaseSalt + 4u * (unsigned)c);
    }
  }

  r4d_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s, drain == 4);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (drain != 4)
      __hip_atomic_store(&peer_flags[b], s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    unsigned long long z = 0;
    while (r4d_ar_seq_behind(
        __hip_atomic_load(&my_flags[b], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM), s)) {
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();

  r4d_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
    for (int c = c0 + wid; c < c1; c += nwarp) {
      const long cbase = (long)c * (kNu4 * kWave) + lane;
      const uint4 bu = m_base[c];
      if (lane == 0) {
        if (md)
          *reinterpret_cast<uint4*>(reinterpret_cast<uintptr_t>(&m_base[c]) + md) = bu;
        h += r4d_archk_u4(bu, kBaseSalt + 4u * (unsigned)c);
      }
      const uint4 q0 = r4d_archk_keep(&m_pay[cbase + 0 * kWave], md);
      const uint4 q1 = r4d_archk_keep(&m_pay[cbase + 1 * kWave], md);
      const uint4 q2 = r4d_archk_keep(&m_pay[cbase + 2 * kWave], md);
      h += r4d_archk_u4(q0, 4u * (unsigned)(cbase + 0 * kWave)) +
           r4d_archk_u4(q1, 4u * (unsigned)(cbase + 1 * kWave)) +
           r4d_archk_u4(q2, 4u * (unsigned)(cbase + 2 * kWave));
      auto chk_spill = [&](int t, unsigned bw) {
        const int g = c * kCg + t * kGpw + gw;
        const unsigned base = (bw >> (gw * 8)) & 0xFFu;
        if (g < n_groups && base == 0xFFu) {
          const size_t sp_idx = ((size_t)c * 4 + t) * kWave + lane;
          const unsigned sp = r4d_archk_keep(&m_sp[sp_idx], md);
          h += r4d_archk_mix(sp, kSpillSalt + (unsigned)sp_idx);
        }
      };
      chk_spill(0, bu.x);
      chk_spill(1, bu.y);
      chk_spill(2, bu.z);
      chk_spill(3, bu.w);
    }
  });
  m_pay  = r4d_archk_moved(m_pay, md);
  m_base = r4d_archk_moved(m_base, md);
  m_sp   = r4d_archk_moved(m_sp, md);

  for (int c = c0 + wid; c < c1; c += nwarp) {
    const long cbase = (long)c * (kNu4 * kWave) + lane;
    const uint4 bu = m_base[c];
    const uint4 q0 = m_pay[cbase + 0 * kWave];
    const uint4 q1 = m_pay[cbase + 1 * kWave];
    const uint4 q2 = m_pay[cbase + 2 * kWave];
    auto dec_sum = [&](int t, unsigned bw, unsigned int w0, unsigned int w1, unsigned int w2) {
      const int g = c * kCg + t * kGpw + gw;
      if (g < n_groups) {
        const unsigned base = (bw >> (gw * 8)) & 0xFFu;
        int4 peer_v;
        if (base == 0xFFu) {
          const size_t sp_idx = ((size_t)c * 4 + t) * kWave + lane;
          peer_v = make_int4((int)w0, (int)w1, (int)w2, (int)m_sp[sp_idx]);
        } else {
          peer_v = r4d_arc_dec_fast(w0, w1, w2, base);
        }
        const size_t idx = (size_t)g * kLpg + lig;
        out4[idx] = bf16_add_ordered(in4[idx], peer_v, rank);
      }
    };
    dec_sum(0, bu.x, q0.x, q0.y, q0.z);
    dec_sum(1, bu.y, q0.w, q1.x, q1.y);
    dec_sum(2, bu.z, q1.z, q1.w, q2.x);
    dec_sum(3, bu.w, q2.y, q2.z, q2.w);
  }
  if (CH::on) r4d_chain_done();
}

static void launch_2rank_coded_u4(
    long peer_scratch, long my_scratch, long peer_flags, long my_flags, long seq_ctrs,
    long slot_stride_bytes, long inp, long out, long n_elem, long dtype, long rank,
    long stream_i, long nblocks, long nthreads, long drain, long acq, long stage,
    long chain, unsigned int nbw, bool late_push = false) {
  if (dtype != 0) throw std::runtime_error("coded_u4 2rank ar: only bf16 payloads");
  if (n_elem <= 0 || n_elem % kGroup != 0)
    throw std::runtime_error("coded_u4 2rank ar: n_elem must be positive multiple of 64");
  if (rank != 0 && rank != 1)
    throw std::runtime_error("coded_u4 2rank ar: rank must be 0 or 1");

  const long n_groups = n_elem / kGroup;
  const long n_chunks = (n_groups + kCg - 1) / kCg;
  const long pay_bytes  = n_chunks * (long)kPayBytes;
  const long base_off   = pay_bytes;
  const long base_bytes = n_chunks * (long)kBaseBytes;
  const long spill_off  = base_off + base_bytes;
  const long need_bytes = spill_off + n_chunks * (long)kSpillBytes;
  if (need_bytes > slot_stride_bytes)
    throw std::runtime_error("coded_u4 2rank ar: slot stride " + std::to_string(slot_stride_bytes) +
                             " too small (needs " + std::to_string(need_bytes) + ")");

  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if ((long)nb > n_chunks) nb = (int)n_chunks;
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  if (late_push) drain = 4;

  hipStream_t st = (hipStream_t)stream_i;
  const int rc = chain
      ? R4D_EMIT((RadStream)st, r4d_ar_oneshot_2rank_coded_u4_kernel<r4dchain>,
                 dim3((unsigned)nb), dim3((unsigned)nt), 0, (const int4*)inp,
                 (char*)peer_scratch, (const char*)my_scratch, (int4*)out,
                 (unsigned int*)peer_flags, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,
                 (int)n_groups, (int)n_chunks, slot_stride_bytes, base_off, spill_off, (int)rank,
                 (int)drain, (int)acq, nbw, stage)
      : R4D_EMIT((RadStream)st, r4d_ar_oneshot_2rank_coded_u4_kernel<R4dUnchained>,
                 dim3((unsigned)nb), dim3((unsigned)nt), 0, (const int4*)inp,
                 (char*)peer_scratch, (const char*)my_scratch, (int4*)out,
                 (unsigned int*)peer_flags, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,
                 (int)n_groups, (int)n_chunks, slot_stride_bytes, base_off, spill_off, (int)rank,
                 (int)drain, (int)acq, nbw, stage);
  if (rc != RAD_OK) throw std::runtime_error("coded_u4 2rank ar: hipLaunchKernel failed");
}

} // namespace r4d_coded2
