// r3d_ds41_ggml.hip -- the Q8_0 members of the GGML vocabulary ops on RDNA3:
// embed_lookup_ggml and logits_gemm_ggml. DeepSeek-V4.1's token embedding and lm_head are stored
// as GGUF q8_0 blocks; the container holds their codes and scales as two affine planes and the
// row's shared lq_ggml layout hook packs them into llama.cpp's 34-byte blocks at load.
//
// The arithmetic follows libref/ref_ggml.cpp: each q8_0 value is d * q in f32 (d widened exactly
// from f16 and q promoted exactly from int8), multiplied by the bf16 activation widened to f32,
// accumulated in f32 and rounded once at the store. No weight is converted and no approximation
// is introduced.
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_codecs.h"
#include "r3d_common.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kRowsPerBlock = kThreads / kWarp;
constexpr int kQ8Block = 32;
constexpr int kQ8Bytes = 34;

__device__ __forceinline__ uint16_t gg_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

__device__ __forceinline__ float gg_q8_value(const uint8_t* row, int k, float* scale) {
    const int b = k >> 5, j = k & 31;
    const uint8_t* p = row + (long long)b * kQ8Bytes;
    *scale = f16_to_f32(gg_u16(p));
    return (float)(int8_t)p[2 + j];
}

template <bool F32Weight>
__global__ __launch_bounds__(kThreads) void gg_embed_kernel(
    const int32_t* __restrict__ tokens, long token_stride,
    const void* __restrict__ weight, long w_ld,
    uint16_t* __restrict__ out, long out_ld,
    int m, int E, int V, int vocab_offset, float mult) {
    const int row = (int)blockIdx.x;
    if (row >= m) return;
    const long id = (long)tokens[(long)row * token_stride] - vocab_offset;
    const bool valid = id >= 0 && id < V;
    const uint8_t* wq = valid ? (const uint8_t*)weight + id * w_ld : nullptr;
    const float* wf = valid ? (const float*)weight + id * w_ld : nullptr;
    uint16_t* y = out + (long)row * out_ld;
    for (int k = (int)threadIdx.x; k < E; k += kThreads) {
        float v = 0.0f;
        if (valid) {
            if constexpr (F32Weight) {
                v = wf[k];
            } else {
                float d = 0.0f;
                const float q = gg_q8_value(wq, k, &d);
                v = d * q;
            }
            v *= mult;
        }
        y[k] = f32_to_bf16(v);
    }
}

template <bool F32Weight, int MT>
__global__ __launch_bounds__(kThreads) void gg_logits_kernel(
    const uint16_t* __restrict__ x, long x_ld,
    const void* __restrict__ weight, long w_ld,
    float* __restrict__ y, long y_ld,
    int M, int N, int K) {
    /* One warp owns one vocabulary row and computes MT activation rows together. The weight is
     * therefore read once per MT tokens instead of once per token. Lanes walk one 32-value block
     * at a time: their q8 bytes and activation values are contiguous, and the block scale is
     * broadcast by the cache. */
    const int lane = (int)(threadIdx.x & (kWarp - 1));
    const int n = (int)blockIdx.x * kRowsPerBlock + (int)(threadIdx.x / kWarp);
    if (n >= N) return;
    const int m0 = (int)blockIdx.y * MT;
    const int valid = min(MT, M - m0);
    if (valid <= 0) return;
    const uint16_t* xr[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
        xr[m] = x + (long)(m0 + (m < valid ? m : valid - 1)) * x_ld;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    const int nb = K / kQ8Block;
    if constexpr (F32Weight) {
        const float* wf = (const float*)weight + (long)n * w_ld;
#pragma unroll 4
        for (int b = 0; b < nb; ++b) {
            const int k = b * kQ8Block + lane;
            const float wv = wf[k];
#pragma unroll
            for (int m = 0; m < MT; ++m)
                acc[m] += bf16_to_f32(xr[m][k]) * wv;
        }
    } else {
        const uint8_t* wq = (const uint8_t*)weight + (long)n * w_ld;
#pragma unroll 4
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = wq + (long)b * kQ8Bytes;
            const float d = f16_to_f32(gg_u16(p));
            const float wv = d * (float)(int8_t)p[2 + lane];
            const int k = b * kQ8Block + lane;
#pragma unroll
            for (int m = 0; m < MT; ++m)
                acc[m] += bf16_to_f32(xr[m][k]) * wv;
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = wave_sum(acc[m]);
        if (lane == 0 && m < valid)
            y[(long)(m0 + m) * y_ld + n] = v;
    }
}

template <bool F32Weight, int MT>
static void gg_logits_launch(
    dim3 grid, hipStream_t stream,
    const uint16_t* x, long x_ld,
    const void* weight, long w_ld,
    float* y, long y_ld, int M, int N, int K) {
    gg_logits_kernel<F32Weight, MT><<<grid, kThreads, 0, stream>>>(
        x, x_ld, weight, w_ld, y, y_ld, M, N, K);
}

/*
 * MT=1 is the plain decode row. For small verify batches MT=4 or 8 amortises the weight read;
 * invalid rows in the last group reuse the last valid activation row and are not stored.
 */
template <bool F32Weight>
static void gg_logits_dispatch(
    hipStream_t stream,
    const uint16_t* x, long x_ld,
    const void* weight, long w_ld,
    float* y, long y_ld, int M, int N, int K) {
    const unsigned gx = (unsigned)((N + kRowsPerBlock - 1) / kRowsPerBlock);
    if (M == 1) {
        gg_logits_launch<F32Weight, 1>(dim3(gx, 1), stream, x, x_ld, weight, w_ld, y, y_ld, M, N, K);
    } else if (M <= 4) {
        gg_logits_launch<F32Weight, 4>(dim3(gx, 1), stream, x, x_ld, weight, w_ld, y, y_ld, M, N, K);
    } else {
        const unsigned gy = (unsigned)((M + 7) / 8);
        gg_logits_launch<F32Weight, 8>(dim3(gx, gy), stream, x, x_ld, weight, w_ld, y, y_ld, M, N, K);
    }
}

struct WeightView {
    const void* ptr;
    long ld;
    bool f32;
};

int gg_weight(const RadTensor* w, int N, int K, WeightView* out) {
    if (!w || !w->data || w->rank != 2 || w->shape[0] < N) return R3D_NO(RAD_E_SHAPE);
    if (w->dtype == RAD_U8) {
        const long rb = (long)(K / kQ8Block) * kQ8Bytes;
        if (w->shape[1] != rb && w->shape[1] != K) return R3D_NO(RAD_E_SHAPE);
        out->ptr = w->data;
        out->ld = rb;
        out->f32 = false;
        return RAD_OK;
    }
    if (w->dtype == RAD_F32 && w->shape[1] == K) {
        if (!r3d_contig(w)) return R3D_NO(RAD_E_STRIDE);
        out->ptr = w->data;
        out->ld = w->stride[0];
        out->f32 = true;
        return RAD_OK;
    }
    return R3D_NO(RAD_E_DTYPE);
}

}  // namespace

extern "C" int r3d_rad_embed_lookup_ggml_q8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor *tok = r3d_opt(a, 0), *w = r3d_opt(a, 1), *x = r3d_opt(a, 2);
    if (!tok || !w || !x) return R3D_NO(RAD_E_INVAL);
    const char* type = r3d_gets(a, "type");
    if (!type || std::strcmp(type, "q8_0")) return R3D_NO(RAD_E_UNSUPPORTED);
    const long long E = r3d_geti_or(a, "n_embd", 0), V = r3d_geti_or(a, "n_vocab", 0);
    const long long voff = r3d_geti_or(a, "vocab_offset", 0);
    if (E <= 0 || E > INT_MAX || V <= 0 || V > INT_MAX || voff < 0 || E % kQ8Block)
        return R3D_NO(RAD_E_SHAPE);
    if (tok->dtype != RAD_I32 || x->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    long long M = 0;
    const long long xld = r3d_rows_pitch(x, E, &M);
    if (xld < 0 || M <= 0 || M > INT_MAX || r3d_numel(tok) < M) return R3D_NO(RAD_E_SHAPE);
    long token_stride = 1;
    if (!r3d_contig(tok)) {
        if (tok->rank == 2 && tok->shape[0] == 1 && tok->stride[1] == 1) token_stride = tok->stride[0];
        else return R3D_NO(RAD_E_STRIDE);
    }
    WeightView wv{};
    const int rc = gg_weight(w, (int)V, (int)E, &wv);
    if (rc != RAD_OK) return rc;
    const float mult = (float)r3d_getf(a, "mult", 1.0);
    const dim3 grid((unsigned)M);
    if (wv.f32)
        gg_embed_kernel<true><<<grid, kThreads, 0, (hipStream_t)stream>>>(
            (const int32_t*)tok->data, token_stride, wv.ptr, wv.ld, (uint16_t*)x->data, xld,
            (int)M, (int)E, (int)V, (int)voff, mult);
    else
        gg_embed_kernel<false><<<grid, kThreads, 0, (hipStream_t)stream>>>(
            (const int32_t*)tok->data, token_stride, wv.ptr, wv.ld, (uint16_t*)x->data, xld,
            (int)M, (int)E, (int)V, (int)voff, mult);
    if (hipGetLastError() != hipSuccess) return R3D_NO(RAD_E_DEVICE);
    return RAD_OK;
}

extern "C" int r3d_rad_logits_gemm_ggml_q8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor *x = r3d_opt(a, 0), *w = r3d_opt(a, 1), *y = r3d_opt(a, 2);
    if (!x || !w || !y) return R3D_NO(RAD_E_INVAL);
    const char* type = r3d_gets(a, "type");
    if (!type || std::strcmp(type, "q8_0")) return R3D_NO(RAD_E_UNSUPPORTED);
    const long long N = r3d_geti_or(a, "n_vocab", 0), K = r3d_geti_or(a, "n_embd", 0);
    if (N <= 0 || K <= 0 || N > INT_MAX || K > INT_MAX || K % kQ8Block)
        return R3D_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F32) return R3D_NO(RAD_E_DTYPE);
    long long M = 0;
    const long long xld = r3d_rows_pitch(x, K, &M);
    if (xld < 0 || M <= 0 || M > INT_MAX || y->rank != 2 || y->shape[0] < M ||
        y->shape[1] != N || y->stride[1] != 1)
        return R3D_NO(RAD_E_SHAPE);
    long long yld = y->stride[0];
    WeightView wv{};
    const int rc = gg_weight(w, (int)N, (int)K, &wv);
    if (rc != RAD_OK) return rc;
    if (wv.f32)
        gg_logits_dispatch<true>((hipStream_t)stream, (const uint16_t*)x->data, xld, wv.ptr,
                                 wv.ld, (float*)y->data, yld, (int)M, (int)N, (int)K);
    else
        gg_logits_dispatch<false>((hipStream_t)stream, (const uint16_t*)x->data, xld, wv.ptr,
                                  wv.ld, (float*)y->data, yld, (int)M, (int)N, (int)K);
    if (hipGetLastError() != hipSuccess) return R3D_NO(RAD_E_DEVICE);
    return RAD_OK;
}
