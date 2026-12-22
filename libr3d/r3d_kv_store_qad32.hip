/* r3d_kv_store_qad32.hip -- kv_store for the QAD group-32 INT4 cache (global Muse Glimmer KV;
 * abi/rad_kv_qad32.h) on gfx11: a (token, head)'s K and V quantised per the QAT recipe's law --
 * asymmetric, one f16 scale AND one f16 FRACTIONAL offset per 32 elements along head_dim, no
 * rotation -- and written to the paged cache. Head_dim 128 only (the port's geometry; the store
 * head static_asserts it).
 *
 * r3d_kv_store_i4r.hip's shape minus the rotation and the width template: two waves a (token,
 * head), wave 0 K, wave 1 V, each lane holding head_dim / 32 contiguous elements; the quantisation
 * is r3d_qad32::store_head (r3d_kv_i4r.h), whose bytes are abi/rad_kv_qad32.h's rad_kv_qad32_quant
 * (the host test kv_qad32_i8r_test holds them to that). The row is head_dim + head_dim / 4 bytes
 * (160 at 128): the codes of K then V, then each half's scales and fractional offsets. The chained
 * form (r4dchain) at decode heights, as the i4r store's; the streamed form (the host KV tier) is a
 * follow-up -- the first port serves the resident cache. */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "r3dh_launch.h"
#include "r3dh_args.h"
#include "r3dh_common.h"
#include "r3dh_chain.h"
#include "rad_kv_qad32.h"
#include "r3d_kv_i4r.h"

namespace {

template <int HD, class CH>
__device__ __forceinline__ void kv_store_qad32_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks,
    uint32_t k_ld, uint32_t v_ld) {
    constexpr int VPL = HD / 32;
    const uint32_t t = blockIdx.x, h = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u), half = (int)(threadIdx.x >> 5);
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const uint16_t* src = half ? v + (size_t)t * v_ld : k + (size_t)t * k_ld;
    src += (size_t)h * HD + (size_t)lane * VPL;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = bf16_to_f32(src[j]);
    constexpr size_t row = (size_t)HD + HD / 4;
    r3d_qad32::store_head<HD>(x, lane, half,
                              kv + (((size_t)blk * kv_heads + h) * block_size + off) * row,
                              nullptr);
}

template <int HD, class CH>
__global__ __launch_bounds__(64) void r3d_kv_store_qad32_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks,
    uint32_t k_ld, uint32_t v_ld) {
    if (CH::on) r3dh_chain_wait();
    kv_store_qad32_body<HD, CH>(k, v, slot, kv, kv_heads, block_size, blocks, k_ld, v_ld);
    if (CH::on) r3dh_chain_done();
}

enum { KQ_K = 0, KQ_V, KQ_SLOT, KQ_CACHE };

}  // namespace

/* kv_store over a QAD group-32 cache: k, v (bf16, [T, kv_heads * head_dim] or pitched), slot
 * mapping (i32, one a token, negative = skip), the cache [n_blocks, kv_heads, block_size, row
 * bytes]. Head_dim 128 only. */
static int kv_store_qad32_launch(const RadArgs* a, RadStream stream) {
    const RadTensor* k  = r3dh_opt(a, KQ_K);
    const RadTensor* v  = r3dh_opt(a, KQ_V);
    const RadTensor* sm = r3dh_opt(a, KQ_SLOT);
    const RadTensor* kv = r3dh_opt(a, KQ_CACHE);
    if (!k || !v || !sm || !kv) return R3DH_NO(RAD_E_INVAL);
    if (kv->dtype != RAD_QAD32) return R3DH_NO(RAD_E_DTYPE);
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    if (sm->dtype != RAD_I32) return R3DH_NO(RAD_E_DTYPE);
    if (!r3dh_contig(sm) || !r3dh_contig(kv)) return R3DH_NO(RAD_E_STRIDE);
    const long long head_dim   = r3dh_geti_or(a, "head_dim", r3dh_dim(k, (int)k->rank - 1));
    const long long block_size = r3dh_geti_or(a, "block_size", 0);
    const long long kv_heads   = r3dh_geti_or(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    if (head_dim != 128 || block_size <= 0 || kv_heads <= 0) return R3DH_NO(RAD_E_SHAPE);
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
        kv->shape[3] != rad_kv_qad32_row_bytes(head_dim)) return R3DH_NO(RAD_E_SHAPE);
    const long long n_blocks = kv->shape[0];
    const long long lane = kv_heads * head_dim;
    long long M = 0, Mv = 0;
    long long k_ld = r3dh_rows_pitch(k, lane, &M);
    long long v_ld = r3dh_rows_pitch(v, lane, &Mv);
    if (k_ld < 0 || v_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    const long long T = r3dh_numel(sm);
    if (T <= 0 || M < T || Mv < T) return R3DH_NO(RAD_E_SHAPE);
    if (!k_ld) k_ld = lane;
    if (!v_ld) v_ld = lane;
    hipStream_t st = (hipStream_t)stream;
    /* the chained form at decode heights only (r3dh_chain_small's rule) */
    const bool chain = r3dh_geti_or(a, "chain", 0) != 0 && T <= 64;
#define R3D_KQ32_E(HD, CH)                                                                        \
    hipLaunchKernelGGL((r3d_kv_store_qad32_kernel<HD, CH>), dim3((uint32_t)T, (uint32_t)kv_heads), \
                       dim3(64), 0, st,                                                          \
                       (const uint16_t*)r3dh_p(k), (const uint16_t*)r3dh_p(v),                    \
                       (const int32_t*)r3dh_p(sm), (uint8_t*)r3dh_wp(kv),                         \
                       (uint32_t)kv_heads, (uint32_t)block_size, (uint32_t)n_blocks,              \
                       (uint32_t)k_ld, (uint32_t)v_ld)
    if (chain) R3D_KQ32_E(128, r4dchain); else R3D_KQ32_E(128, HaloUnchained);
#undef R3D_KQ32_E
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r3d_rad_kv_store_qad32(const RadArgs* a, RadStream stream) {
    return kv_store_qad32_launch(a, stream);
}