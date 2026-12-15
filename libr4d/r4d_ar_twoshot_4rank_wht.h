#pragma once
// r4d_ar_twoshot_4rank_wht.h: zero-spill streaming 4-rank two-shot P2P all-reduce with
// orthonormal WHT-64 rotation and BITS-bit uniform quantization
// (BITS=6: 6.25 b/elem, 50B/64; BITS=8: 8.25 b/elem, 66B/64).
//
// Streaming uint4 design eliminates pac[3][12] and out_acc[12] register arrays (0 bytes/lane
// scratch spill, high occupancy) and pipelines P2P Region B stores per uint4 word as soon as
// ready. Cross-rank bit-identical via exact-wire local reconstruction in Phase 2.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_shards.h"

namespace r4d_wht4 {

static constexpr int kGroup = 64;
static constexpr int kEpl   = 8;
static constexpr int kLpg   = 8;
static constexpr int kWave  = 32;
static constexpr int kGpw   = 4;

template <int BITS>
struct ChunkCfg;

template <>
struct ChunkCfg<4> {
  static constexpr int kCg         = 16;   // 1024 elems/wave-chunk
  static constexpr int kIters      = 4;
  static constexpr int kNu4        = 1;
  static constexpr int kPayBytes   = kNu4 * kWave * 16;    // 512
  static constexpr int kScBytes    = kCg * 2;              // 32
  static constexpr int kChunkBytes = kPayBytes + kScBytes; // 544 (4.25 b/elem)
  static constexpr int kQMin       = 0;
  static constexpr int kQMax       = 15;
};

template <>
struct ChunkCfg<5> {
  static constexpr int kCg         = 64;   // 4096 elems/wave-chunk
  static constexpr int kIters      = 16;
  static constexpr int kNu4        = 5;
  static constexpr int kPayBytes   = kNu4 * kWave * 16;    // 2560
  static constexpr int kScBytes    = kCg * 2;              // 128
  static constexpr int kChunkBytes = kPayBytes + kScBytes; // 2688 (5.25 b/elem)
  static constexpr int kQMin       = -16;
  static constexpr int kQMax       = 15;
};

template <>
struct ChunkCfg<6> {
  static constexpr int kCg         = 32;   // 2048 elems/wave-chunk
  static constexpr int kIters      = 8;
  static constexpr int kNu4        = 3;
  static constexpr int kPayBytes   = kNu4 * kWave * 16;    // 1536
  static constexpr int kScBytes    = kCg * 2;              // 64
  static constexpr int kChunkBytes = kPayBytes + kScBytes; // 1600
  static constexpr int kQMin       = -32;
  static constexpr int kQMax       = 31;
};

template <>
struct ChunkCfg<8> {
  static constexpr int kCg         = 16;   // 1024 elems/wave-chunk
  static constexpr int kIters      = 4;
  static constexpr int kNu4        = 2;
  static constexpr int kPayBytes   = kNu4 * kWave * 16;    // 1024
  static constexpr int kScBytes    = kCg * 2;              // 32
  static constexpr int kChunkBytes = kPayBytes + kScBytes; // 1056
  static constexpr int kQMin       = -127;
  static constexpr int kQMax       = 127;
};

template <>
struct ChunkCfg<12> {
  static constexpr int kCg         = 16;   // 1024 elems/wave-chunk
  static constexpr int kIters      = 4;
  static constexpr int kNu4        = 3;
  static constexpr int kPayBytes   = kNu4 * kWave * 16;    // 1536
  static constexpr int kScBytes    = kCg * 2;              // 32
  static constexpr int kChunkBytes = kPayBytes + kScBytes; // 1568 (12.25 b/elem)
  static constexpr int kQMin       = -2047;
  static constexpr int kQMax       = 2047;
};

struct ShardOff {
  int off[5];
  int sh_max;
  int sc_max;
};

__device__ __forceinline__ float bf16_round_f32(float v) {
  unsigned u = __float_as_uint(v);
  const unsigned lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return __uint_as_float(u & 0xffff0000u);
}

// Round a positive finite float UP to the next representable BF16 so |v|/sc never clips.
__device__ __forceinline__ float bf16_ceil_f32(float v) {
  unsigned u = __float_as_uint(v);
  if (u & 0xffffu) u = (u & 0xffff0000u) + 0x00010000u;
  return __uint_as_float(u);
}

__device__ __forceinline__ void load8(const __hip_bfloat16* p, float* out) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[2 * j]     = __uint_as_float((w[j] & 0xFFFFu) << 16);
    out[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ void load8(const __half* p, float* out) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(h[j]);
    out[2 * j]     = f.x;
    out[2 * j + 1] = f.y;
  }
}

__device__ __forceinline__ void store8(__hip_bfloat16* p, const float* v) {
  uint4 o;
  o.x = bf16_pack_hi(bf16_hi_rne_nan(v[0]), bf16_hi_rne_nan(v[1]));
  o.y = bf16_pack_hi(bf16_hi_rne_nan(v[2]), bf16_hi_rne_nan(v[3]));
  o.z = bf16_pack_hi(bf16_hi_rne_nan(v[4]), bf16_hi_rne_nan(v[5]));
  o.w = bf16_pack_hi(bf16_hi_rne_nan(v[6]), bf16_hi_rne_nan(v[7]));
  *reinterpret_cast<uint4*>(p) = o;
}

__device__ __forceinline__ void store8(__half* p, const float* v) {
  union { uint4 u; __half t[8]; } o;
#pragma unroll
  for (int i = 0; i < 8; ++i) o.t[i] = __float2half(v[i]);
  *reinterpret_cast<uint4*>(p) = o.u;
}

template <int M>
__device__ __forceinline__ void xstage(float* v, int lig) {
  const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    const float o = r4d_xor_lane<M>(v[i]);
    v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
  }
}

__device__ __forceinline__ void wht64(float* v, int lig) {
#pragma unroll
  for (int h = 1; h < kEpl; h <<= 1)
#pragma unroll
    for (int i = 0; i < kEpl; ++i)
      if ((i & h) == 0) {
        const float x = v[i], y = v[i ^ h];
        v[i]     = x + y;
        v[i ^ h] = x - y;
      }
  xstage<1>(v, lig);
  xstage<2>(v, lig);
  xstage<4>(v, lig);
  constexpr float kNrm = 0.125f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) v[i] *= kNrm;
}

// Mid-riser clipped 4-bit quantization (16 symmetric levels [-7.5..+7.5], clip=0.92).
template <bool WRITE_DEQ>
__device__ __forceinline__ unsigned int quant4_u32(float* v, unsigned short* sc16_out) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) a = fmaxf(a, fabsf(v[i]));
  a = fmaxf(a, r4d_xor_lane<1>(a));
  a = fmaxf(a, r4d_xor_lane<2>(a));
  a = fmaxf(a, r4d_xor_lane<4>(a));
  float sc = (a > 0.f && isfinite(a)) ? bf16_round_f32(a * (0.92f / 7.5f)) : 1.0f;
  if (!(sc > 0.f) || !isfinite(sc)) sc = 1.0f;
  *sc16_out = (unsigned short)(__float_as_uint(sc) >> 16);
  const float inv = 1.0f / sc;
  unsigned int w = 0u;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    const float sv = isfinite(v[i]) ? (v[i] * inv + 8.0f)
                                    : (v[i] > 0.f ? 15.f : (v[i] < 0.f ? 0.f : 8.f));
    int qi = (int)floorf(sv);
    qi = qi < 0 ? 0 : (qi > 15 ? 15 : qi);
    if constexpr (WRITE_DEQ) v[i] = ((float)qi - 7.5f) * sc;
    w |= ((unsigned int)qi) << (i * 4);
  }
  return w;
}

__device__ __forceinline__ void dequant4_u32(unsigned int w, float sc, float* v) {
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    const int q = (int)((w >> (i * 4)) & 15u);
    v[i] = ((float)q - 7.5f) * sc;
  }
}

template <bool WRITE_DEQ>
__device__ __forceinline__ uint2 quant5_u32(float* v, unsigned short* sc16_out) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) a = fmaxf(a, fabsf(v[i]));
  a = fmaxf(a, r4d_xor_lane<1>(a));
  a = fmaxf(a, r4d_xor_lane<2>(a));
  a = fmaxf(a, r4d_xor_lane<4>(a));
  float sc = (a > 0.f && isfinite(a)) ? bf16_round_f32(a * (1.0f / 15.0f)) : 1.0f;
  if (!(sc > 0.f) || !isfinite(sc)) sc = 1.0f;
  *sc16_out = (unsigned short)(__float_as_uint(sc) >> 16);
  const float inv = 1.0f / sc;
  const bool a_fin = isfinite(a);
  unsigned int lo = 0u, hi = 0u;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    int qi;
    if (__builtin_expect(a_fin, 1)) {
      const float sv = (v[i] == v[i]) ? (v[i] * inv) : 0.f;
      qi = (int)fminf(fmaxf(rintf(sv), -16.f), 15.f);
    } else {
      const float sv = isfinite(v[i]) ? (v[i] * inv)
                                      : (v[i] > 0.f ? 15.f : (v[i] < 0.f ? -16.f : 0.f));
      qi = (int)rintf(sv);
      qi = qi < -16 ? -16 : (qi > 15 ? 15 : qi);
    }
    if constexpr (WRITE_DEQ) v[i] = (float)qi * sc;
    const unsigned int u = (unsigned int)(qi + 16);
    if (i < 6) {
      lo |= u << (i * 5);
    } else if (i == 6) {
      lo |= u << 30;
      hi = u >> 2;
    } else {
      hi |= u << 3;
    }
  }
  return make_uint2(lo, hi);
}

__device__ __forceinline__ void dequant5_u32(unsigned int lo, unsigned int hi, float sc, float* v) {
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int q = (int)((lo >> (i * 5)) & 31u) - 16;
    v[i] = (float)q * sc;
  }
  v[6] = (float)((int)(((lo >> 30) | ((hi & 7u) << 2)) & 31u) - 16) * sc;
  v[7] = (float)((int)((hi >> 3) & 31u) - 16) * sc;
}

__device__ __forceinline__ void dequant5_u32_add(unsigned int lo, unsigned int hi, float sc, float* sum) {
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int q = (int)((lo >> (i * 5)) & 31u) - 16;
    sum[i] += (float)q * sc;
  }
  sum[6] += (float)((int)(((lo >> 30) | ((hi & 7u) << 2)) & 31u) - 16) * sc;
  sum[7] += (float)((int)((hi >> 3) & 31u) - 16) * sc;
}

// Quantize 8 already-rotated floats into a 48-bit (BITS=6) or 64-bit (BITS=8) packed integer.
template <bool WRITE_DEQ>
__device__ __forceinline__ uint64_t quant6_p48(float* v, unsigned short* sc16_out) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) a = fmaxf(a, fabsf(v[i]));
  a = fmaxf(a, r4d_xor_lane<1>(a));
  a = fmaxf(a, r4d_xor_lane<2>(a));
  a = fmaxf(a, r4d_xor_lane<4>(a));
  float sc = (a > 0.f && isfinite(a)) ? bf16_round_f32(a * (1.0f / 31.0f)) : 1.0f;
  if (!(sc > 0.f) || !isfinite(sc)) sc = 1.0f;
  *sc16_out = (unsigned short)(__float_as_uint(sc) >> 16);
  const float inv = 1.0f / sc;
  uint64_t p48 = 0ull;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    const float sv = isfinite(v[i]) ? (v[i] * inv)
                                    : (v[i] > 0.f ? 31.f : (v[i] < 0.f ? -32.f : 0.f));
    int qi = (int)rintf(sv);
    qi = qi < -32 ? -32 : (qi > 31 ? 31 : qi);
    if constexpr (WRITE_DEQ) v[i] = (float)qi * sc;
    p48 |= ((uint64_t)(unsigned int)(qi + 32)) << (i * 6);
  }
  return p48;
}

__device__ __forceinline__ void dequant6_p48(uint64_t p48, float sc, float* v) {
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    const int q = (int)((p48 >> (i * 6)) & 63ull) - 32;
    v[i] = (float)q * sc;
  }
}

template <bool WRITE_DEQ>
__device__ __forceinline__ uint2 quant8_u2(float* v, unsigned short* sc16_out) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) a = fmaxf(a, fabsf(v[i]));
  a = fmaxf(a, r4d_xor_lane<1>(a));
  a = fmaxf(a, r4d_xor_lane<2>(a));
  a = fmaxf(a, r4d_xor_lane<4>(a));
  float sc = (a > 0.f && isfinite(a)) ? bf16_round_f32(a * (1.0f / 127.0f)) : 1.0f;
  if (!(sc > 0.f) || !isfinite(sc)) sc = 1.0f;
  *sc16_out = (unsigned short)(__float_as_uint(sc) >> 16);
  const float inv = 1.0f / sc;
  unsigned int w0 = 0u, w1 = 0u;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    const float sv = isfinite(v[i]) ? (v[i] * inv)
                                    : (v[i] > 0.f ? 127.f : (v[i] < 0.f ? -127.f : 0.f));
    int qi = (int)rintf(sv);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    if constexpr (WRITE_DEQ) v[i] = (float)qi * sc;
    const unsigned int b = (unsigned int)(unsigned char)(signed char)qi;
    if (i < 4) w0 |= b << (i * 8);
    else       w1 |= b << ((i - 4) * 8);
  }
  return make_uint2(w0, w1);
}

__device__ __forceinline__ void dequant8_u2(unsigned int w0, unsigned int w1, float sc, float* v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i]     = (float)(signed char)((w0 >> (i * 8)) & 0xFFu) * sc;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[4 + i] = (float)(signed char)((w1 >> (i * 8)) & 0xFFu) * sc;
}

// Near-lossless 12-bit uniform quantization ([-2047..+2047], 4095 symmetric levels).
// Ceil-rounded BF16 scale guarantees zero clipping; 8 x 12b packs cleanly into uint3 (96 bits).
template <bool WRITE_DEQ>
__device__ __forceinline__ uint3 quant12_u3(float* v, unsigned short* sc16_out) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) a = fmaxf(a, fabsf(v[i]));
  a = fmaxf(a, r4d_xor_lane<1>(a));
  a = fmaxf(a, r4d_xor_lane<2>(a));
  a = fmaxf(a, r4d_xor_lane<4>(a));
  float sc = (a > 0.f && isfinite(a)) ? bf16_ceil_f32(a * (1.0f / 2047.0f)) : 1.0f;
  if (!(sc > 0.f) || !isfinite(sc)) sc = 1.0f;
  *sc16_out = (unsigned short)(__float_as_uint(sc) >> 16);
  const float inv = 1.0f / sc;
  const bool a_fin = isfinite(a);
  unsigned int u[kEpl];
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    int qi;
    if (__builtin_expect(a_fin, 1)) {
      const float sv = (v[i] == v[i]) ? (v[i] * inv) : 0.f;
      qi = (int)fminf(fmaxf(rintf(sv), -2047.f), 2047.f);
    } else {
      const float sv = isfinite(v[i]) ? (v[i] * inv)
                                      : (v[i] > 0.f ? 2047.f : (v[i] < 0.f ? -2047.f : 0.f));
      qi = (int)rintf(sv);
      qi = qi < -2047 ? -2047 : (qi > 2047 ? 2047 : qi);
    }
    if constexpr (WRITE_DEQ) v[i] = (float)qi * sc;
    u[i] = (unsigned int)(qi + 2048);
  }
  const unsigned int w0 = u[0] | (u[1] << 12) | ((u[2] & 0xFFu) << 24);
  const unsigned int w1 = (u[2] >> 8) | (u[3] << 4) | (u[4] << 16) | ((u[5] & 0xFu) << 28);
  const unsigned int w2 = (u[5] >> 4) | (u[6] << 8) | (u[7] << 20);
  return make_uint3(w0, w1, w2);
}

__device__ __forceinline__ void dequant12_u3(unsigned int w0, unsigned int w1, unsigned int w2,
                                             float sc, float* v) {
  v[0] = (float)((int)(w0 & 0xFFFu) - 2048) * sc;
  v[1] = (float)((int)((w0 >> 12) & 0xFFFu) - 2048) * sc;
  v[2] = (float)((int)((w0 >> 24) | ((w1 & 0xFu) << 8)) - 2048) * sc;
  v[3] = (float)((int)((w1 >> 4) & 0xFFFu) - 2048) * sc;
  v[4] = (float)((int)((w1 >> 16) & 0xFFFu) - 2048) * sc;
  v[5] = (float)((int)((w1 >> 28) | ((w2 & 0xFFu) << 4)) - 2048) * sc;
  v[6] = (float)((int)((w2 >> 8) & 0xFFFu) - 2048) * sc;
  v[7] = (float)((int)(w2 >> 20) - 2048) * sc;
}

__device__ __forceinline__ void dequant12_u3_add(unsigned int w0, unsigned int w1, unsigned int w2,
                                                 float sc, float* sum) {
  sum[0] += (float)((int)(w0 & 0xFFFu) - 2048) * sc;
  sum[1] += (float)((int)((w0 >> 12) & 0xFFFu) - 2048) * sc;
  sum[2] += (float)((int)((w0 >> 24) | ((w1 & 0xFu) << 8)) - 2048) * sc;
  sum[3] += (float)((int)((w1 >> 4) & 0xFFFu) - 2048) * sc;
  sum[4] += (float)((int)((w1 >> 16) & 0xFFFu) - 2048) * sc;
  sum[5] += (float)((int)((w1 >> 28) | ((w2 & 0xFFu) << 4)) - 2048) * sc;
  sum[6] += (float)((int)((w2 >> 8) & 0xFFFu) - 2048) * sc;
  sum[7] += (float)((int)(w2 >> 20) - 2048) * sc;
}

template <typename T, int BITS, bool PIECED>
__global__ __launch_bounds__((BITS == 5 && PIECED) ? 896 : 1024)
R4D_WAVES((BITS == 5 && PIECED) ? 7 : 8) void twoshot_4rank_wht_kernel(
    const T* __restrict__ in, R4DArWidePeers<char, 3> peers, const char* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, T* __restrict__ out,
    unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long sc_off_bytes, long b_off_bytes, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr, int pieces_arg) {
  using Cfg = ChunkCfg<BITS>;
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  __shared__ unsigned int s_seq, s_slot;
  __shared__ unsigned short s_sc[32][Cfg::kCg];
  __shared__ unsigned int s_psc32[(BITS == 5 || BITS == 12) ? 32 : 1]
                                 [(BITS == 5 || BITS == 12) ? NPEERS : 1]
                                 [(BITS == 5) ? 32 : ((BITS == 12) ? 8 : 1)];

  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;
  const int pc = PIECED ? ((cpb + pieces - 1) / pieces) : cpb;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + Cfg::kCg - 1) / Cfg::kCg;
  const T* my_in  = in  + (size_t)sh.off[rank] * kGroup;
  T*       my_out = out + (size_t)sh.off[rank] * kGroup;

  // ---- Phase 1: streaming WHT64 + quant + coalesced uint4/u32 push into peers' Region A
  auto push1 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + Cfg::kCg - 1) / Cfg::kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const T* src = in + (size_t)sh.off[owner] * kGroup;
      uint4* dst_pay = (uint4*)pslot[p];
      unsigned int* dst_sc32 = (unsigned int*)(pslot[p] + sc_off_bytes);
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (Cfg::kNu4 * kWave) + lane;
        auto load_wht = [&](int t, float* v) {
          const int g = c * Cfg::kCg + t * kGpw + gw;
          if (g < g_len) load8(src + (size_t)g * kGroup + lig * kEpl, v);
          else {
#pragma unroll
            for (int e = 0; e < kEpl; ++e) v[e] = 0.f;
          }
          wht64(v, lig);
        };
        if constexpr (BITS == 4) {
          float v[kEpl];
          unsigned short sc16;
          unsigned int d[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            load_wht(t, v);
            d[t] = quant4_u32<false>(v, &sc16);
            if (lig == 0) s_sc[wid][t * kGpw + gw] = sc16;
          }
          dst_pay[cbase] = make_uint4(d[0], d[1], d[2], d[3]);
        } else if constexpr (BITS == 5) {
          float v[kEpl];
          unsigned short sc16;
          unsigned int carry[3] = {0u, 0u, 0u};
          int u_out = 0;
#pragma unroll
          for (int grp = 0; grp < 4; ++grp) {
            uint2 p40[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int t = grp * 4 + k;
              load_wht(t, v);
              p40[k] = quant5_u32<false>(v, &sc16);
              if (lig == 0) s_sc[wid][t * kGpw + gw] = sc16;
            }
            const unsigned int w0 = p40[0].x;
            const unsigned int w1 = p40[0].y | (p40[1].x << 8);
            const unsigned int w2 = (p40[1].x >> 24) | (p40[1].y << 8) | (p40[2].x << 16);
            const unsigned int w3 = (p40[2].x >> 16) | (p40[2].y << 16) | (p40[3].x << 24);
            const unsigned int w4 = (p40[3].x >> 8) | (p40[3].y << 24);
            if (grp == 0) {
              dst_pay[cbase + (u_out++) * kWave] = make_uint4(w0, w1, w2, w3);
              carry[0] = w4;
            } else if (grp == 1) {
              dst_pay[cbase + (u_out++) * kWave] = make_uint4(carry[0], w0, w1, w2);
              carry[0] = w3; carry[1] = w4;
            } else if (grp == 2) {
              dst_pay[cbase + (u_out++) * kWave] = make_uint4(carry[0], carry[1], w0, w1);
              carry[0] = w2; carry[1] = w3; carry[2] = w4;
            } else {
              dst_pay[cbase + (u_out++) * kWave] = make_uint4(carry[0], carry[1], carry[2], w0);
              dst_pay[cbase + (u_out++) * kWave] = make_uint4(w1, w2, w3, w4);
            }
          }
        } else if constexpr (BITS == 6) {
          float v[kEpl];
          unsigned short sc16;
          unsigned int d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
          uint64_t p48;
          // t=0
          load_wht(0, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][0 * kGpw + gw] = sc16;
          d0 = (unsigned int)p48; d1 = (unsigned int)(p48 >> 32);
          // t=1
          load_wht(1, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][1 * kGpw + gw] = sc16;
          d1 |= ((unsigned int)p48) << 16; d2 = (unsigned int)(p48 >> 16);
          // t=2
          load_wht(2, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][2 * kGpw + gw] = sc16;
          d3 = (unsigned int)p48; d4 = (unsigned int)(p48 >> 32);
          dst_pay[cbase + 0 * kWave] = make_uint4(d0, d1, d2, d3);
          // t=3
          load_wht(3, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][3 * kGpw + gw] = sc16;
          d4 |= ((unsigned int)p48) << 16; d5 = (unsigned int)(p48 >> 16);
          // t=4
          load_wht(4, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][4 * kGpw + gw] = sc16;
          d6 = (unsigned int)p48; d7 = (unsigned int)(p48 >> 32);
          // t=5
          load_wht(5, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][5 * kGpw + gw] = sc16;
          d7 |= ((unsigned int)p48) << 16; d8 = (unsigned int)(p48 >> 16);
          dst_pay[cbase + 1 * kWave] = make_uint4(d4, d5, d6, d7);
          // t=6
          load_wht(6, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][6 * kGpw + gw] = sc16;
          d9 = (unsigned int)p48; d10 = (unsigned int)(p48 >> 32);
          // t=7
          load_wht(7, v); p48 = quant6_p48<false>(v, &sc16);
          if (lig == 0) s_sc[wid][7 * kGpw + gw] = sc16;
          d10 |= ((unsigned int)p48) << 16; d11 = (unsigned int)(p48 >> 16);
          dst_pay[cbase + 2 * kWave] = make_uint4(d8, d9, d10, d11);
        } else if constexpr (BITS == 8) {
          float v[kEpl];
          unsigned short sc16;
          for (int u = 0; u < 2; ++u) {
            load_wht(2 * u, v);
            const uint2 a = quant8_u2<false>(v, &sc16);
            if (lig == 0) s_sc[wid][(2 * u) * kGpw + gw] = sc16;
            load_wht(2 * u + 1, v);
            const uint2 b2 = quant8_u2<false>(v, &sc16);
            if (lig == 0) s_sc[wid][(2 * u + 1) * kGpw + gw] = sc16;
            dst_pay[cbase + u * kWave] = make_uint4(a.x, a.y, b2.x, b2.y);
          }
        } else {
          float v[kEpl];
          unsigned short sc16;
          load_wht(0, v);
          const uint3 p0 = quant12_u3<false>(v, &sc16);
          if (lig == 0) s_sc[wid][0 * kGpw + gw] = sc16;
          load_wht(1, v);
          const uint3 p1 = quant12_u3<false>(v, &sc16);
          if (lig == 0) s_sc[wid][1 * kGpw + gw] = sc16;
          dst_pay[cbase + 0 * kWave] = make_uint4(p0.x, p0.y, p0.z, p1.x);
          load_wht(2, v);
          const uint3 p2 = quant12_u3<false>(v, &sc16);
          if (lig == 0) s_sc[wid][2 * kGpw + gw] = sc16;
          dst_pay[cbase + 1 * kWave] = make_uint4(p1.y, p1.z, p2.x, p2.y);
          load_wht(3, v);
          const uint3 p3 = quant12_u3<false>(v, &sc16);
          if (lig == 0) s_sc[wid][3 * kGpw + gw] = sc16;
          dst_pay[cbase + 2 * kWave] = make_uint4(p2.z, p3.x, p3.y, p3.z);
        }
        __builtin_amdgcn_wave_barrier();
        asm volatile("s_wait_dscnt 0" ::: "memory");
        if (lane < Cfg::kCg / 2) {
          const unsigned int s2 =
              (unsigned int)s_sc[wid][2 * lane] | ((unsigned int)s_sc[wid][2 * lane + 1] << 16);
          dst_sc32[(long)c * (Cfg::kCg / 2) + lane] = s2;
        }
        __builtin_amdgcn_wave_barrier();
        asm volatile("s_wait_dscnt 0" ::: "memory");
      }
    }
  };

  // ---- Phase 2: zero-spill streaming WHT-domain sum + direct re-quant + pipelined uint4 push
  auto reduce2 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    const int cE = pB < my_c_len ? pB : my_c_len;
    if (pA >= cE) return;

    const uint4*          peer_pay[WS];
    const unsigned short* peer_sc[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
      const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
      peer_pay[r] = (const uint4*)base;
      peer_sc[r]  = (const unsigned short*)(base + sc_off_bytes);
    }

    for (int c = pA + wid; c < cE; c += nwarp) {
      const long cbase = (long)c * (Cfg::kNu4 * kWave) + lane;
      auto push_u4 = [&](int u, uint4 q) {
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int p = (i + rank) % NPEERS;
          ((uint4*)(pslot[p] + b_off_bytes))[cbase + u * kWave] = q;
        }
      };

      if constexpr (BITS == 4) {
        auto do_t4 = [&](int t, const unsigned int wp[NPEERS],
                         unsigned short* sc16_out) -> unsigned int {
          const int g = c * Cfg::kCg + t * kGpw + gw;
          const bool live = (g < my_g_len);
          float sum[kEpl];
#pragma unroll
          for (int e = 0; e < kEpl; ++e) sum[e] = 0.f;
          if (live) {
#pragma unroll
            for (int r = 0; r < WS; ++r) {
              float v[kEpl];
              if (r == rank) {
                load8(my_in + (size_t)g * kGroup + lig * kEpl, v);
                wht64(v, lig);
              } else {
                const int pi = (r < rank) ? r : (r - 1);
                const float psc = __uint_as_float((unsigned int)peer_sc[r][g] << 16);
                dequant4_u32(wp[pi], psc, v);
              }
#pragma unroll
              for (int e = 0; e < kEpl; ++e) sum[e] += v[e];
            }
          }
          const unsigned int out32 = quant4_u32<true>(sum, sc16_out);
          if (live) {
            wht64(sum, lig);
            store8(my_out + (size_t)g * kGroup + lig * kEpl, sum);
          }
          return out32;
        };
        uint4 q[NPEERS];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) q[p] = peer_pay[peers.rank[p]][cbase];
        unsigned int wp[NPEERS], o[4];
        unsigned short sc16;
        for (int p = 0; p < NPEERS; ++p) wp[p] = q[p].x;
        o[0] = do_t4(0, wp, &sc16); if (lig == 0) s_sc[wid][0 * kGpw + gw] = sc16;
        for (int p = 0; p < NPEERS; ++p) wp[p] = q[p].y;
        o[1] = do_t4(1, wp, &sc16); if (lig == 0) s_sc[wid][1 * kGpw + gw] = sc16;
        for (int p = 0; p < NPEERS; ++p) wp[p] = q[p].z;
        o[2] = do_t4(2, wp, &sc16); if (lig == 0) s_sc[wid][2 * kGpw + gw] = sc16;
        for (int p = 0; p < NPEERS; ++p) wp[p] = q[p].w;
        o[3] = do_t4(3, wp, &sc16); if (lig == 0) s_sc[wid][3 * kGpw + gw] = sc16;
        push_u4(0, make_uint4(o[0], o[1], o[2], o[3]));
      } else if constexpr (BITS == 5) {
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
          s_psc32[wid][p][lane] = ((const unsigned int*)peer_sc[peers.rank[p]])[(long)c * 32 + lane];
        __builtin_amdgcn_wave_barrier();
        asm volatile("s_wait_dscnt 0" ::: "memory");
        auto do_t5 = [&](int t, const unsigned int plo[NPEERS], const unsigned int phi[NPEERS],
                         unsigned short* sc16_out) -> uint2 {
          const int g = c * Cfg::kCg + t * kGpw + gw;
          const bool live = (g < my_g_len);
          float sum[kEpl];
#pragma unroll
          for (int e = 0; e < kEpl; ++e) sum[e] = 0.f;
          if (live) {
            const int g_in = t * kGpw + gw;
#pragma unroll
            for (int r = 0; r < WS; ++r) {
              if (r == rank) {
                float v[kEpl];
                load8(my_in + (size_t)g * kGroup + lig * kEpl, v);
                wht64(v, lig);
#pragma unroll
                for (int e = 0; e < kEpl; ++e) sum[e] += v[e];
              } else {
                const int pi = (r < rank) ? r : (r - 1);
                const unsigned short* psc_w =
                    reinterpret_cast<const unsigned short*>(s_psc32[wid][pi]);
                const float psc = __uint_as_float((unsigned int)psc_w[g_in] << 16);
                dequant5_u32_add(plo[pi], phi[pi], psc, sum);
              }
            }
          }
          const uint2 out40 = quant5_u32<true>(sum, sc16_out);
          if (live) {
            wht64(sum, lig);
            store8(my_out + (size_t)g * kGroup + lig * kEpl, sum);
          }
          return out40;
        };
        auto run_grp5 = [&](int grp, const unsigned int iw0[NPEERS], const unsigned int iw1[NPEERS],
                            const unsigned int iw2[NPEERS], const unsigned int iw3[NPEERS],
                            const unsigned int iw4[NPEERS], unsigned int ow[5]) {
          unsigned int plo[NPEERS], phi[NPEERS];
          uint2 pout[4];
          unsigned short sc16;
          for (int p = 0; p < NPEERS; ++p) { plo[p] = iw0[p]; phi[p] = iw1[p] & 0xFFu; }
          pout[0] = do_t5(grp * 4 + 0, plo, phi, &sc16);
          if (lig == 0) s_sc[wid][(grp * 4 + 0) * kGpw + gw] = sc16;
          for (int p = 0; p < NPEERS; ++p) {
            plo[p] = (iw1[p] >> 8) | (iw2[p] << 24);
            phi[p] = (iw2[p] >> 8) & 0xFFu;
          }
          pout[1] = do_t5(grp * 4 + 1, plo, phi, &sc16);
          if (lig == 0) s_sc[wid][(grp * 4 + 1) * kGpw + gw] = sc16;
          for (int p = 0; p < NPEERS; ++p) {
            plo[p] = (iw2[p] >> 16) | (iw3[p] << 16);
            phi[p] = (iw3[p] >> 16) & 0xFFu;
          }
          pout[2] = do_t5(grp * 4 + 2, plo, phi, &sc16);
          if (lig == 0) s_sc[wid][(grp * 4 + 2) * kGpw + gw] = sc16;
          for (int p = 0; p < NPEERS; ++p) {
            plo[p] = (iw3[p] >> 24) | (iw4[p] << 8);
            phi[p] = iw4[p] >> 24;
          }
          pout[3] = do_t5(grp * 4 + 3, plo, phi, &sc16);
          if (lig == 0) s_sc[wid][(grp * 4 + 3) * kGpw + gw] = sc16;
          ow[0] = pout[0].x;
          ow[1] = pout[0].y | (pout[1].x << 8);
          ow[2] = (pout[1].x >> 24) | (pout[1].y << 8) | (pout[2].x << 16);
          ow[3] = (pout[2].x >> 16) | (pout[2].y << 16) | (pout[3].x << 24);
          ow[4] = (pout[3].x >> 8) | (pout[3].y << 24);
        };
        uint4 qA[NPEERS], qB[NPEERS];
        unsigned int ow[5], oc[3];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
          qA[p] = peer_pay[peers.rank[p]][cbase + 0 * kWave];
          qB[p] = peer_pay[peers.rank[p]][cbase + 1 * kWave];
        }
        {
          unsigned int w0[NPEERS] = { qA[0].x, qA[1].x, qA[2].x };
          unsigned int w1[NPEERS] = { qA[0].y, qA[1].y, qA[2].y };
          unsigned int w2[NPEERS] = { qA[0].z, qA[1].z, qA[2].z };
          unsigned int w3[NPEERS] = { qA[0].w, qA[1].w, qA[2].w };
          unsigned int w4[NPEERS] = { qB[0].x, qB[1].x, qB[2].x };
          run_grp5(0, w0, w1, w2, w3, w4, ow);
        }
        push_u4(0, make_uint4(ow[0], ow[1], ow[2], ow[3]));
        oc[0] = ow[4];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) qA[p] = peer_pay[peers.rank[p]][cbase + 2 * kWave];
        {
          unsigned int w0[NPEERS] = { qB[0].y, qB[1].y, qB[2].y };
          unsigned int w1[NPEERS] = { qB[0].z, qB[1].z, qB[2].z };
          unsigned int w2[NPEERS] = { qB[0].w, qB[1].w, qB[2].w };
          unsigned int w3[NPEERS] = { qA[0].x, qA[1].x, qA[2].x };
          unsigned int w4[NPEERS] = { qA[0].y, qA[1].y, qA[2].y };
          run_grp5(1, w0, w1, w2, w3, w4, ow);
        }
        push_u4(1, make_uint4(oc[0], ow[0], ow[1], ow[2]));
        oc[0] = ow[3]; oc[1] = ow[4];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) qB[p] = peer_pay[peers.rank[p]][cbase + 3 * kWave];
        {
          unsigned int w0[NPEERS] = { qA[0].z, qA[1].z, qA[2].z };
          unsigned int w1[NPEERS] = { qA[0].w, qA[1].w, qA[2].w };
          unsigned int w2[NPEERS] = { qB[0].x, qB[1].x, qB[2].x };
          unsigned int w3[NPEERS] = { qB[0].y, qB[1].y, qB[2].y };
          unsigned int w4[NPEERS] = { qB[0].z, qB[1].z, qB[2].z };
          run_grp5(2, w0, w1, w2, w3, w4, ow);
        }
        push_u4(2, make_uint4(oc[0], oc[1], ow[0], ow[1]));
        oc[0] = ow[2]; oc[1] = ow[3]; oc[2] = ow[4];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) qA[p] = peer_pay[peers.rank[p]][cbase + 4 * kWave];
        {
          unsigned int w0[NPEERS] = { qB[0].w, qB[1].w, qB[2].w };
          unsigned int w1[NPEERS] = { qA[0].x, qA[1].x, qA[2].x };
          unsigned int w2[NPEERS] = { qA[0].y, qA[1].y, qA[2].y };
          unsigned int w3[NPEERS] = { qA[0].z, qA[1].z, qA[2].z };
          unsigned int w4[NPEERS] = { qA[0].w, qA[1].w, qA[2].w };
          run_grp5(3, w0, w1, w2, w3, w4, ow);
        }
        push_u4(3, make_uint4(oc[0], oc[1], oc[2], ow[0]));
        push_u4(4, make_uint4(ow[1], ow[2], ow[3], ow[4]));
      } else if constexpr (BITS == 6) {
        auto do_t6 = [&](int t, const unsigned int wa[NPEERS], const unsigned int wb[NPEERS],
                         bool odd, unsigned short* sc16_out) -> uint64_t {
          const int g = c * Cfg::kCg + t * kGpw + gw;
          const bool live = (g < my_g_len);
          float sum[kEpl];
#pragma unroll
          for (int e = 0; e < kEpl; ++e) sum[e] = 0.f;
          if (live) {
#pragma unroll
            for (int r = 0; r < WS; ++r) {
              float v[kEpl];
              if (r == rank) {
                load8(my_in + (size_t)g * kGroup + lig * kEpl, v);
                wht64(v, lig);
              } else {
                const int pi = (r < rank) ? r : (r - 1);
                const float psc = __uint_as_float((unsigned int)peer_sc[r][g] << 16);
                const uint64_t p48 = odd
                    ? ((uint64_t)(wa[pi] >> 16) | ((uint64_t)wb[pi] << 16))
                    : ((uint64_t)wa[pi] | ((uint64_t)(wb[pi] & 0xFFFFu) << 32));
                dequant6_p48(p48, psc, v);
              }
#pragma unroll
              for (int e = 0; e < kEpl; ++e) sum[e] += v[e];
            }
          }
          const uint64_t out48 = quant6_p48<true>(sum, sc16_out);
          if (live) {
            wht64(sum, lig);
            store8(my_out + (size_t)g * kGroup + lig * kEpl, sum);
          }
          return out48;
        };

        uint4 q[NPEERS];
        unsigned int wa[NPEERS], wb[NPEERS], carry[NPEERS];
        unsigned short sc16;
        unsigned int o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11;
        uint64_t p48;

        // Stream u=0
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) q[p] = peer_pay[peers.rank[p]][cbase + 0 * kWave];
        // t=0: (q.x, q.y)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].x; wb[p] = q[p].y; }
        p48 = do_t6(0, wa, wb, false, &sc16);
        if (lig == 0) s_sc[wid][0 * kGpw + gw] = sc16;
        o0 = (unsigned int)p48; o1 = (unsigned int)(p48 >> 32);
        // t=1: (q.y, q.z)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].y; wb[p] = q[p].z; carry[p] = q[p].w; }
        p48 = do_t6(1, wa, wb, true, &sc16);
        if (lig == 0) s_sc[wid][1 * kGpw + gw] = sc16;
        o1 |= ((unsigned int)p48) << 16; o2 = (unsigned int)(p48 >> 16);

        // Stream u=1
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) q[p] = peer_pay[peers.rank[p]][cbase + 1 * kWave];
        // t=2: (carry=u0.w, q.x=u1.x)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = carry[p]; wb[p] = q[p].x; }
        p48 = do_t6(2, wa, wb, false, &sc16);
        if (lig == 0) s_sc[wid][2 * kGpw + gw] = sc16;
        o3 = (unsigned int)p48; o4 = (unsigned int)(p48 >> 32);
        push_u4(0, make_uint4(o0, o1, o2, o3));
        // t=3: (q.x, q.y)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].x; wb[p] = q[p].y; }
        p48 = do_t6(3, wa, wb, true, &sc16);
        if (lig == 0) s_sc[wid][3 * kGpw + gw] = sc16;
        o4 |= ((unsigned int)p48) << 16; o5 = (unsigned int)(p48 >> 16);
        // t=4: (q.z, q.w)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].z; wb[p] = q[p].w; carry[p] = q[p].w; }
        p48 = do_t6(4, wa, wb, false, &sc16);
        if (lig == 0) s_sc[wid][4 * kGpw + gw] = sc16;
        o6 = (unsigned int)p48; o7 = (unsigned int)(p48 >> 32);

        // Stream u=2
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) q[p] = peer_pay[peers.rank[p]][cbase + 2 * kWave];
        // t=5: (carry=u1.w, q.x=u2.x)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = carry[p]; wb[p] = q[p].x; }
        p48 = do_t6(5, wa, wb, true, &sc16);
        if (lig == 0) s_sc[wid][5 * kGpw + gw] = sc16;
        o7 |= ((unsigned int)p48) << 16; o8 = (unsigned int)(p48 >> 16);
        push_u4(1, make_uint4(o4, o5, o6, o7));
        // t=6: (q.y, q.z)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].y; wb[p] = q[p].z; }
        p48 = do_t6(6, wa, wb, false, &sc16);
        if (lig == 0) s_sc[wid][6 * kGpw + gw] = sc16;
        o9 = (unsigned int)p48; o10 = (unsigned int)(p48 >> 32);
        // t=7: (q.z, q.w)
        for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].z; wb[p] = q[p].w; }
        p48 = do_t6(7, wa, wb, true, &sc16);
        if (lig == 0) s_sc[wid][7 * kGpw + gw] = sc16;
        o10 |= ((unsigned int)p48) << 16; o11 = (unsigned int)(p48 >> 16);
        push_u4(2, make_uint4(o8, o9, o10, o11));
      } else if constexpr (BITS == 8) {
        auto do_t8 = [&](int t, const unsigned int wa[NPEERS], const unsigned int wb[NPEERS],
                         unsigned short* sc16_out) -> uint2 {
          const int g = c * Cfg::kCg + t * kGpw + gw;
          const bool live = (g < my_g_len);
          float sum[kEpl];
#pragma unroll
          for (int e = 0; e < kEpl; ++e) sum[e] = 0.f;
          if (live) {
#pragma unroll
            for (int r = 0; r < WS; ++r) {
              float v[kEpl];
              if (r == rank) {
                load8(my_in + (size_t)g * kGroup + lig * kEpl, v);
                wht64(v, lig);
              } else {
                const int pi = (r < rank) ? r : (r - 1);
                const float psc = __uint_as_float((unsigned int)peer_sc[r][g] << 16);
                dequant8_u2(wa[pi], wb[pi], psc, v);
              }
#pragma unroll
              for (int e = 0; e < kEpl; ++e) sum[e] += v[e];
            }
          }
          const uint2 out2 = quant8_u2<true>(sum, sc16_out);
          if (live) {
            wht64(sum, lig);
            store8(my_out + (size_t)g * kGroup + lig * kEpl, sum);
          }
          return out2;
        };

        for (int u = 0; u < 2; ++u) {
          uint4 q[NPEERS];
#pragma unroll
          for (int p = 0; p < NPEERS; ++p) q[p] = peer_pay[peers.rank[p]][cbase + u * kWave];
          unsigned int wa[NPEERS], wb[NPEERS];
          unsigned short sc16;
          for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].x; wb[p] = q[p].y; }
          const uint2 a = do_t8(2 * u, wa, wb, &sc16);
          if (lig == 0) s_sc[wid][(2 * u) * kGpw + gw] = sc16;
          for (int p = 0; p < NPEERS; ++p) { wa[p] = q[p].z; wb[p] = q[p].w; }
          const uint2 b2 = do_t8(2 * u + 1, wa, wb, &sc16);
          if (lig == 0) s_sc[wid][(2 * u + 1) * kGpw + gw] = sc16;
          push_u4(u, make_uint4(a.x, a.y, b2.x, b2.y));
        }
      } else {
        if (lane < 8) {
#pragma unroll
          for (int p = 0; p < NPEERS; ++p)
            s_psc32[wid][p][lane] = ((const unsigned int*)peer_sc[peers.rank[p]])[(long)c * 8 + lane];
        }
        __builtin_amdgcn_wave_barrier();
        asm volatile("s_wait_dscnt 0" ::: "memory");
        auto do_t12 = [&](int t, const unsigned int w0[NPEERS], const unsigned int w1[NPEERS],
                          const unsigned int w2[NPEERS], unsigned short* sc16_out) -> uint3 {
          const int g = c * Cfg::kCg + t * kGpw + gw;
          const bool live = (g < my_g_len);
          float sum[kEpl];
#pragma unroll
          for (int e = 0; e < kEpl; ++e) sum[e] = 0.f;
          if (live) {
            const int g_in = t * kGpw + gw;
#pragma unroll
            for (int r = 0; r < WS; ++r) {
              if (r == rank) {
                float v[kEpl];
                load8(my_in + (size_t)g * kGroup + lig * kEpl, v);
                wht64(v, lig);
#pragma unroll
                for (int e = 0; e < kEpl; ++e) sum[e] += v[e];
              } else {
                const int pi = (r < rank) ? r : (r - 1);
                const unsigned short* psc_w =
                    reinterpret_cast<const unsigned short*>(s_psc32[wid][pi]);
                const float psc = __uint_as_float((unsigned int)psc_w[g_in] << 16);
                dequant12_u3_add(w0[pi], w1[pi], w2[pi], psc, sum);
              }
            }
          }
          const uint3 out3 = quant12_u3<true>(sum, sc16_out);
          if (live) {
            wht64(sum, lig);
            store8(my_out + (size_t)g * kGroup + lig * kEpl, sum);
          }
          return out3;
        };
        uint4 qA[NPEERS], qB[NPEERS];
        unsigned int w0[NPEERS], w1[NPEERS], w2[NPEERS];
        unsigned short sc16;
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
          qA[p] = peer_pay[peers.rank[p]][cbase + 0 * kWave];
          qB[p] = peer_pay[peers.rank[p]][cbase + 1 * kWave];
        }
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].x; w1[p] = qA[p].y; w2[p] = qA[p].z; }
        const uint3 o0 = do_t12(0, w0, w1, w2, &sc16);
        if (lig == 0) s_sc[wid][0 * kGpw + gw] = sc16;
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].w; w1[p] = qB[p].x; w2[p] = qB[p].y; }
        const uint3 o1 = do_t12(1, w0, w1, w2, &sc16);
        if (lig == 0) s_sc[wid][1 * kGpw + gw] = sc16;
        push_u4(0, make_uint4(o0.x, o0.y, o0.z, o1.x));
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) qA[p] = peer_pay[peers.rank[p]][cbase + 2 * kWave];
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qB[p].z; w1[p] = qB[p].w; w2[p] = qA[p].x; }
        const uint3 o2 = do_t12(2, w0, w1, w2, &sc16);
        if (lig == 0) s_sc[wid][2 * kGpw + gw] = sc16;
        push_u4(1, make_uint4(o1.y, o1.z, o2.x, o2.y));
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].y; w1[p] = qA[p].z; w2[p] = qA[p].w; }
        const uint3 o3 = do_t12(3, w0, w1, w2, &sc16);
        if (lig == 0) s_sc[wid][3 * kGpw + gw] = sc16;
        push_u4(2, make_uint4(o2.z, o3.x, o3.y, o3.z));
      }

      __builtin_amdgcn_wave_barrier();
      asm volatile("s_wait_dscnt 0" ::: "memory");
      if (lane < Cfg::kCg / 2) {
        const unsigned int s2 =
            (unsigned int)s_sc[wid][2 * lane] | ((unsigned int)s_sc[wid][2 * lane + 1] << 16);
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int p = (i + rank) % NPEERS;
          ((unsigned int*)(pslot[p] + b_off_bytes + sc_off_bytes))[(long)c * (Cfg::kCg / 2) + lane] = s2;
        }
      }
      __builtin_amdgcn_wave_barrier();
      asm volatile("s_wait_dscnt 0" ::: "memory");
    }
  };

  // ---- Phase 3: streaming local decode + inverse WHT64 -> out
  auto assemble_range = [&](int pA, int pB) {
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + Cfg::kCg - 1) / Cfg::kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const char* baseB = my_base +
          ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
      const uint4* src_pay = (const uint4*)baseB;
      const unsigned short* src_sc = (const unsigned short*)(baseB + sc_off_bytes);
      T* dst = out + (size_t)sh.off[owner] * kGroup;
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (Cfg::kNu4 * kWave) + lane;
        if constexpr (BITS == 4) {
          auto dec4 = [&](int t, unsigned int w32) {
            const int g = c * Cfg::kCg + t * kGpw + gw;
            if (g >= g_len) return;
            const float sc = __uint_as_float((unsigned int)src_sc[g] << 16);
            float v[kEpl];
            dequant4_u32(w32, sc, v);
            wht64(v, lig);
            store8(dst + (size_t)g * kGroup + lig * kEpl, v);
          };
          const uint4 q = src_pay[cbase];
          dec4(0, q.x); dec4(1, q.y); dec4(2, q.z); dec4(3, q.w);
        } else if constexpr (BITS == 5) {
          reinterpret_cast<unsigned int*>(s_sc[wid])[lane] =
              ((const unsigned int*)src_sc)[(long)c * 32 + lane];
          __builtin_amdgcn_wave_barrier();
          asm volatile("s_wait_dscnt 0" ::: "memory");
          auto dec5 = [&](int t, unsigned int plo, unsigned int phi) {
            const int g = c * Cfg::kCg + t * kGpw + gw;
            if (g >= g_len) return;
            const float sc = __uint_as_float((unsigned int)s_sc[wid][t * kGpw + gw] << 16);
            float v[kEpl];
            dequant5_u32(plo, phi, sc, v);
            wht64(v, lig);
            store8(dst + (size_t)g * kGroup + lig * kEpl, v);
          };
          auto dec_grp5 = [&](int grp, unsigned int w0, unsigned int w1, unsigned int w2,
                              unsigned int w3, unsigned int w4) {
            dec5(grp * 4 + 0, w0, w1 & 0xFFu);
            dec5(grp * 4 + 1, (w1 >> 8) | (w2 << 24), (w2 >> 8) & 0xFFu);
            dec5(grp * 4 + 2, (w2 >> 16) | (w3 << 16), (w3 >> 16) & 0xFFu);
            dec5(grp * 4 + 3, (w3 >> 24) | (w4 << 8), w4 >> 24);
          };
          const uint4 q0 = src_pay[cbase + 0 * kWave];
          const uint4 q1 = src_pay[cbase + 1 * kWave];
          dec_grp5(0, q0.x, q0.y, q0.z, q0.w, q1.x);
          const uint4 q2 = src_pay[cbase + 2 * kWave];
          dec_grp5(1, q1.y, q1.z, q1.w, q2.x, q2.y);
          const uint4 q3 = src_pay[cbase + 3 * kWave];
          dec_grp5(2, q2.z, q2.w, q3.x, q3.y, q3.z);
          const uint4 q4 = src_pay[cbase + 4 * kWave];
          dec_grp5(3, q3.w, q4.x, q4.y, q4.z, q4.w);
        } else if constexpr (BITS == 6) {
          auto dec_store = [&](int t, uint64_t p48) {
            const int g = c * Cfg::kCg + t * kGpw + gw;
            if (g >= g_len) return;
            const float sc = __uint_as_float((unsigned int)src_sc[g] << 16);
            float v[kEpl];
            dequant6_p48(p48, sc, v);
            wht64(v, lig);
            store8(dst + (size_t)g * kGroup + lig * kEpl, v);
          };
          const uint4 q0 = src_pay[cbase + 0 * kWave];
          dec_store(0, (uint64_t)q0.x | ((uint64_t)(q0.y & 0xFFFFu) << 32));
          dec_store(1, (uint64_t)(q0.y >> 16) | ((uint64_t)q0.z << 16));
          const uint4 q1 = src_pay[cbase + 1 * kWave];
          dec_store(2, (uint64_t)q0.w | ((uint64_t)(q1.x & 0xFFFFu) << 32));
          dec_store(3, (uint64_t)(q1.x >> 16) | ((uint64_t)q1.y << 16));
          dec_store(4, (uint64_t)q1.z | ((uint64_t)(q1.w & 0xFFFFu) << 32));
          const uint4 q2 = src_pay[cbase + 2 * kWave];
          dec_store(5, (uint64_t)(q1.w >> 16) | ((uint64_t)q2.x << 16));
          dec_store(6, (uint64_t)q2.y | ((uint64_t)(q2.z & 0xFFFFu) << 32));
          dec_store(7, (uint64_t)(q2.z >> 16) | ((uint64_t)q2.w << 16));
        } else if constexpr (BITS == 8) {
          for (int u = 0; u < 2; ++u) {
            const uint4 q = src_pay[cbase + u * kWave];
            const int g0 = c * Cfg::kCg + (2 * u) * kGpw + gw;
            if (g0 < g_len) {
              const float sc = __uint_as_float((unsigned int)src_sc[g0] << 16);
              float v[kEpl];
              dequant8_u2(q.x, q.y, sc, v);
              wht64(v, lig);
              store8(dst + (size_t)g0 * kGroup + lig * kEpl, v);
            }
            const int g1 = c * Cfg::kCg + (2 * u + 1) * kGpw + gw;
            if (g1 < g_len) {
              const float sc = __uint_as_float((unsigned int)src_sc[g1] << 16);
              float v[kEpl];
              dequant8_u2(q.z, q.w, sc, v);
              wht64(v, lig);
              store8(dst + (size_t)g1 * kGroup + lig * kEpl, v);
            }
          }
        } else {
          if (lane < 8)
            reinterpret_cast<unsigned int*>(s_sc[wid])[lane] =
                ((const unsigned int*)src_sc)[(long)c * 8 + lane];
          __builtin_amdgcn_wave_barrier();
          asm volatile("s_wait_dscnt 0" ::: "memory");
          auto dec12 = [&](int t, unsigned int w0, unsigned int w1, unsigned int w2) {
            const int g = c * Cfg::kCg + t * kGpw + gw;
            if (g >= g_len) return;
            const float sc = __uint_as_float((unsigned int)s_sc[wid][t * kGpw + gw] << 16);
            float v[kEpl];
            dequant12_u3(w0, w1, w2, sc, v);
            wht64(v, lig);
            store8(dst + (size_t)g * kGroup + lig * kEpl, v);
          };
          const uint4 q0 = src_pay[cbase + 0 * kWave];
          const uint4 q1 = src_pay[cbase + 1 * kWave];
          dec12(0, q0.x, q0.y, q0.z);
          dec12(1, q0.w, q1.x, q1.y);
          const uint4 q2 = src_pay[cbase + 2 * kWave];
          dec12(2, q1.z, q1.w, q2.x);
          dec12(3, q2.y, q2.z, q2.w);
        }
        if constexpr (BITS == 5 || BITS == 12) {
          __builtin_amdgcn_wave_barrier();
          asm volatile("s_wait_dscnt 0" ::: "memory");
        }
      }
    }
  };

  push1(0);
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    if constexpr (PIECED) {
      if (j > 0) {
        r4d_ar_publish<WS>(peers, b, rank, v0 + 1u + (unsigned int)j, drain, pub);
        const int aA = cA + (j - 1) * pc;
        const int aB = aA + pc < cB ? aA + pc : cB;
        assemble_range(aA, aB);
        r4d_ar_await<WS>(peers, my_flags, b, v0 + 1u + (unsigned int)j, acq);
      } else {
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
      }
    } else {
      r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
  }
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  if constexpr (PIECED) {
    const int aA = cA + (pieces - 1) * pc;
    const int aB = aA + pc < cB ? aA + pc : cB;
    assemble_range(aA, aB);
  } else {
    assemble_range(cA, cB);
  }
}

template <int BITS>
static void launch_4rank_wht(const long* peer_scratch, const long* peer_flags,
                             long my_scratch, long my_flags, long seq_ctrs,
                             long slot_stride_bytes, long inp, long out, long n_elem,
                             long dtype, long rank, long stream_i, long nblocks,
                             long nthreads, long drain, long acq, long pub, long gate,
                             long gate_ctr, const int* shard_weights, long pieces) {
  using Cfg = ChunkCfg<BITS>;
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("wht4 ar: rank out of range");
  if (dtype != 0 && dtype != 1)
    throw std::runtime_error("wht4 ar: only bf16/fp16 payloads");
  if (n_elem % kGroup != 0)
    throw std::runtime_error("wht4 ar: n_elem must be a multiple of 64");
  const long n_groups = n_elem / kGroup;
  if (n_groups < 1) throw std::runtime_error("wht4 ar: empty message");

  long off[WS + 1];
  const long sg_l = r4d_ar_shard_table(n_groups, WS, shard_weights, off);
  ShardOff sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sg_l;
  sh.sc_max = (int)((sg_l + Cfg::kCg - 1) / Cfg::kCg);

  const long pay_bytes = (long)sh.sc_max * Cfg::kPayBytes;
  const long sc_bytes  = (long)sh.sc_max * Cfg::kScBytes;
  const long b_off     = ((pay_bytes + sc_bytes) + 255L) & ~255L;
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("wht4 ar: slot stride " + std::to_string(slot_stride_bytes) +
                             " too small (needs " + std::to_string(2 * b_off) + ")");

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sh.sc_max) nb = sh.sc_max;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  if (pieces < 1 || pieces > R4D_AR_TS_MAX_PIECES)
    throw std::runtime_error("wht4 ar: pieces out of range");
  const long chunks_a_block = (sh.sc_max + nb - 1) / nb;
  const int np = (int)(pieces < chunks_a_block ? pieces : chunks_a_block);
  const int max_nt = (BITS == 5 && np > 1) ? 896 : 1024;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > max_nt) nt = max_nt;
  nt = (nt / 32) * 32;

  R4DArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("wht4 ar: null peer scratch/flag pointer");
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i]   = (unsigned int*)peer_flags[i];
    peers.rank[i]    = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "wht4 ar", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "wht4 ar", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "wht4 ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "wht4 ar", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "wht4 ar", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
#define WHT4_LAUNCH(T, P)                                                                 \
  do {                                                                                    \
    const int rc = R4D_EMIT((RadStream)st, (twoshot_4rank_wht_kernel<T, BITS, P>),        \
        dim3((unsigned)nb), dim3((unsigned)nt), 0,                                        \
        (const T*)inp, peers, (const char*)my_scratch, (unsigned int*)my_flags, (T*)out,  \
        (unsigned int*)seq_ctrs, sh, slot_stride_bytes, pay_bytes, b_off, (int)rank,      \
        (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr, np);   \
    if (rc != RAD_OK) throw std::runtime_error("wht4 ar: hipLaunchKernel failed");        \
  } while (0)
  if (dtype == 0) {
    if (np > 1) WHT4_LAUNCH(__hip_bfloat16, true);
    else        WHT4_LAUNCH(__hip_bfloat16, false);
  } else {
    if (np > 1) WHT4_LAUNCH(__half, true);
    else        WHT4_LAUNCH(__half, false);
  }
#undef WHT4_LAUNCH
}

} // namespace r4d_wht4
