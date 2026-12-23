/* Fractional Q4 G256. Each group contributes
 * scale_a * scale_w * (dot(a, codes) + offset * sum(a)).
 * The low nibble is the even column. Accumulate two 128-wide integer
 * products before applying the group's fractional offset in float. */
#include "r3dh_chain.h"
#include "r3dh.h"
#include "r3dh_launch.h"
#include "r3dh_fp8_args.h"
#include "r3dh_wmma.h"
#include "r3dh_gdn_wmma.h"
#include "r3d_args.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
 #include <hip/hip_fp16.h>
#include "rad_planes.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

#define WAVE 32
constexpr int kW4MinK = 256;          /* the group: K a multiple of it, K >= it */

typedef int v4i_ __attribute__((ext_vector_type(4)));
typedef int v8i_ __attribute__((ext_vector_type(8)));

/* 16 U4 codes (8 bytes, row-major, the low nibble the lower k), as the wave matrix's B fragment:
 * bf[j] holds codes 4j..4j+3 in ascending k, one int8 a code, the low byte the lowest k. The
 * codes are unsigned 0..15 and the fractional offset is NOT taken off here: the epilogue adds
 * offset*sum(a) through a_sum, by dot(a,(q+off)*s) = s*(dot(a,q) + off*sum(a)). */
__device__ __forceinline__ void u4x16_codes(const uint2 v, v4i_& bf)
{
    const uint32_t x = v.x, y = v.y;
    const uint32_t ev0 = x & 0x0F0F0F0Fu, od0 = (x >> 4) & 0x0F0F0F0Fu;
    const uint32_t ev1 = y & 0x0F0F0F0Fu, od1 = (y >> 4) & 0x0F0F0F0Fu;
    bf[0] = (int)__builtin_amdgcn_perm(od0, ev0, 0x05010400u);
    bf[1] = (int)__builtin_amdgcn_perm(od0, ev0, 0x07030602u);
    bf[2] = (int)__builtin_amdgcn_perm(od1, ev1, 0x05010400u);
    bf[3] = (int)__builtin_amdgcn_perm(od1, ev1, 0x07030602u);
}

/* f16 scale bits to f32, exact (f16 is a subset of f32). */
__device__ __forceinline__ float w4a8i8_scale_f32(const uint16_t u)
{
    return __half2float(__ushort_as_half((unsigned short)u));
}

/* Resolve the joined rad.planes container ("scale" and "zero", both f16 {1,256}) directly on the
 * device so the host shim never dereferences or copies from a VRAM weight pointer. */
__device__ __forceinline__ bool w4a8i8_dev_planes(
        const void* base, int64_t N, int64_t G,
        const uint16_t** ws_out, const uint16_t** off_out,
        int* scale_row_out, int* off_row_out)
{
    const RadPlanesHeader* h = (const RadPlanesHeader*)base;
    if (!h || h->magic != RAD_PLANES_MAGIC || h->n_planes < 2 ||
        h->n_planes > RAD_ENC_MAX_PLANES)
        return false;
    const RadPlanesEntry* ents =
        (const RadPlanesEntry*)((const uint8_t*)base + sizeof(RadPlanesHeader));
    const RadPlanesEntry* es = nullptr;
    const RadPlanesEntry* ez = nullptr;
    for (int i = 0; i < h->n_planes; ++i) {
        const RadPlanesEntry* e = &ents[i];
        if (e->role[0] == 's' && e->role[1] == 'c' && e->role[2] == 'a' &&
            e->role[3] == 'l' && e->role[4] == 'e' && e->role[5] == '\0')
            es = e;
        else if (e->role[0] == 'z' && e->role[1] == 'e' && e->role[2] == 'r' &&
                 e->role[3] == 'o' && e->role[4] == '\0')
            ez = e;
    }
    if (!es || !ez) return false;
    if (es->dtype != RAD_F16 || ez->dtype != RAD_F16) return false;
    if (es->rows != N || es->cols != G || ez->rows != N || ez->cols != G) return false;
    if ((es->row_bytes & 1) || es->row_bytes < 2 * G ||
        (ez->row_bytes & 1) || ez->row_bytes < 2 * G) return false;
    if ((es->offset & 1) || (ez->offset & 1)) return false;
    *ws_out = (const uint16_t*)((const uint8_t*)base + es->offset);
    *off_out = (const uint16_t*)((const uint8_t*)base + ez->offset);
    *scale_row_out = (int)es->row_bytes;
    *off_row_out = (int)ez->row_bytes;
    return true;
}

/* ---- the narrow tile (M <= 64, or N not a multiple of 128) ------------------------------------
 *
 * r3dh_gemm_i8a8_body's shape at SB 256: a wave a 16-column tile over MT 16-row tiles, the iu8
 * wave matrix accumulating two 128-K units before one fold. The B fragment is decoded from the
 * row-major U4 codes at the group's zero; the A fragment is the activation's 16 consecutive
 * bytes. Dead columns read column 0 and store nothing, as the i8a8 body's. */
template <int MT, int BW>
__device__ __forceinline__ void r3dh_gemm_w4a8i8_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ Bc, const uint16_t* __restrict__ Ws,
        const uint16_t* __restrict__ Off, const float* __restrict__ ASum,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld,
        int code_row, int scale_row, int off_row, int mpad)
{
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int slot = lane & 15;
    const int n = ((int)blockIdx.x * BW + wave) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    const int nunits = K / 128;                       /* 128-K units; two a 256 group */

    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld;
    }

    v8f acc[MT];
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) { acc[t] = (v8f)0.f; tmp[t] = (v8i_)0; }

    if (nunits <= 0) return;

    auto load_w128 = [&](int u, uint4 (&wv)[4]) {
        const uint8_t* cp = Bc + (size_t)ns * code_row + (u * 64);
#pragma unroll
        for (int q = 0; q < 4; ++q)
            wv[q] = *(const uint4*)(cp + 16 * q);
    };

    /* Double-buffer weights (wnxt) for MT <= 3 so global loads overlap 8 s-steps of WMMA
     * work (decode/verify M=5..32); keep single buffer only for MT == 4 to limit spilling. */
    constexpr bool DBL_W = (MT <= 3);
    uint4 wcur[4], wnxt[DBL_W ? 4 : 1];
    if constexpr (DBL_W) load_w128(0, wcur);
    for (int u = 0; u < nunits; ++u) {
        if constexpr (DBL_W) {
            if (u + 1 < nunits) load_w128(u + 1, wnxt);
        } else {
            load_w128(u, wcur);
        }
        const int k0 = u * 128;
        const int gabs = u >> 1;                      /* the group's scale column */
        const float wsc = w4a8i8_scale_f32(Ws[(size_t)ns * (scale_row >> 1) + gabs]);
        const float off = ((u & 1) == 1)
            ? w4a8i8_scale_f32(Off[(size_t)ns * (off_row >> 1) + gabs])
            : 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 w4 = wcur[s >> 1];
            const uint2 v = (s & 1) ? make_uint2(w4.z, w4.w) : make_uint2(w4.x, w4.y);
            v4i_ bf;
            u4x16_codes(v, bf);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 av4 = *(const uint4*)(Ap[t] + k0 + s * 16);
                v4i_ af;
                af[0] = (int)av4.x; af[1] = (int)av4.y;
                af[2] = (int)av4.z; af[3] = (int)av4.w;
                tmp[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp[t], false);
            }
        }
        if ((u & 1) == 1) {                           /* the group's one fold */
            const float* asb = Ascale + (size_t)gabs;          /* asc = asb[mr*sa_ld] */
            const float* sumb = ASum + (size_t)gabs * mpad;    /* sum = sumb[mr] */
#pragma unroll
            for (int t = 0; t < MT; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                    mr = mr < M ? mr : M - 1;
                    const float asc = asb[(size_t)mr * sa_ld];
                    const float sum = sumb[mr];
                    /* dot(a,q) + offset*sum(a): the grid's (q+offset) restored in f32, then the
                     * activation and weight scales, the reference's (sub*a_scale)*b_scale order. */
                    const float val = (float)tmp[t][e] + off * sum;
                    acc[t][e] = acc[t][e] + (val * asc) * wsc;
                    tmp[t][e] = 0;
                }
            }
        }
        if constexpr (DBL_W) {
#pragma unroll
            for (int q = 0; q < 4; ++q) wcur[q] = wnxt[q];
        }
    }

    if (!nlive) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
            if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[t][e];
        }
}
template <int MT, int BW, class CH>
__global__ __launch_bounds__(BW * 32) void r3dh_gemm_w4a8i8_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ Bc, const void* __restrict__ Bs,
        const float* __restrict__ ASum, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld,
        int code_row, int mpad)
{
    if (CH::on) r3dh_chain_wait();
    const uint16_t* Ws = nullptr;
    const uint16_t* Off = nullptr;
    int scale_row = 0, off_row = 0;
    if (w4a8i8_dev_planes(Bs, N, K / kW4MinK, &Ws, &Off, &scale_row, &off_row))
        r3dh_gemm_w4a8i8_body<MT, BW>(A, Ascale, Bc, Ws, Off, ASum, C, M, K, N, a_ld, sa_ld, c_ld,
                                      code_row, scale_row, off_row, mpad);
    if (CH::on) r3dh_chain_done();
}

}  /* namespace */

/* gemm_nt_q's slots: 0 a (I8, quant_act_i8g's row-major codes), 1 a_scale (F32, one per
 * (row, 256)), 2 b (U4 codes, row-major), 3 b_scale (the joined scale+offset container, the
 * offset f16 fractional), 4 y (BF16), 5 a_sum (F32, the activation's per-(row, group) code sums,
 * group-major [G][ceil(M/16)*16], which the fold's offset*sum(a) term reads). */
extern "C" int r3dh_rad_gemm_w4a8i8_asym_g256(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 6) return R3DH_NO(RAD_E_INVAL);
    const char* dt = r3dh_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "w4a8i8_asym") != 0)
        return R3DH_NO(RAD_E_DTYPE);   /* the row is w4a8i8_asym only */
    const long long group = r3dh_geti_or(a, "group", 0);
    if (group != kW4MinK) return R3DH_NO(RAD_E_SHAPE);   /* no defaulting: the grid is 256 */

    const RadTensor* A = r3dh_opt(a, 0);
    const RadTensor* AS = r3dh_opt(a, 1);
    const RadTensor* B = r3dh_opt(a, 2);
    const RadTensor* BS = r3dh_opt(a, 3);
    const RadTensor* Y = r3dh_opt(a, 4);
    const RadTensor* ASUM = r3dh_opt(a, 5);
    if (!A || !A->data || !AS || !AS->data || !B || !B->data || !BS || !BS->data ||
        !Y || !Y->data)
        return R3DH_NO(RAD_E_INVAL);
    if (!ASUM || !ASUM->data)
        return R3DH_NO(RAD_E_INVAL);   /* a_sum is required: the fractional offset needs sum(a) */

    if (B->rank != 2 || B->dtype != RAD_U4) return R3DH_NO(RAD_E_DTYPE);
    const long long N = B->shape[0], K = B->shape[1];
    if (N < 16 || (N % 16) || K < kW4MinK || (K % kW4MinK)) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long G = K / kW4MinK;
    if (!rad_tensor_is_contiguous(B)) return R3DH_NO(RAD_E_STRIDE);
    const long long code_row = rad_dtype_bytes(RAD_U4, K);   /* K/2, as the joined entry carries */

    if (Y->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    if (Y->rank < 2) return R3DH_NO(RAD_E_SHAPE);
    const long long M = Y->shape[0];
    if (M < 1 || r3dh_numel(Y) % M) return R3DH_NO(RAD_E_SHAPE);
    if (r3dh_numel(Y) / M != N) return R3DH_NO(RAD_E_SHAPE);
    const long long yp = r3dh_row_pitch(Y);
    if (yp != N) return R3DH_NO(RAD_E_STRIDE);   /* the kernels write C[m*N + n] */

    if (A->dtype != RAD_I8) return R3DH_NO(RAD_E_DTYPE);
    if (A->rank < 2 || A->shape[0] != M || r3dh_numel(A) != M * K) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long ap = r3dh_row_pitch(A);
    if (ap < K) return R3DH_NO(RAD_E_STRIDE);
    if (AS->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
    if (AS->rank != 2 || AS->shape[0] != M || AS->shape[1] != G) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long asp = r3dh_row_pitch(AS);
    if (asp < G) return R3DH_NO(RAD_E_STRIDE);
    /* a_sum: the activation's per-(row, group) code sums, group-major [G][pitch], f32. The stride
     * is the operand's own row pitch -- the buffer is declared at max_tok, so it can exceed
     * ceil(M/16)*16; the kernel indexes by that pitch, matching the quantiser that wrote it. */
    if (ASUM->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
    if (ASUM->rank != 2 || ASUM->shape[0] != G) {
        return R3DH_NO(RAD_E_SHAPE);
    }
    const long long asp2 = r3dh_row_pitch(ASUM);
    if (asp2 < ((M + 15) / 16) * 16) return R3DH_NO(RAD_E_STRIDE);

    if (!r3dh_aligned(A->data, 16) || !r3dh_aligned(B->data, 16) || !r3dh_aligned(AS->data, 4) ||
        !r3dh_aligned(BS->data, 8) || !r3dh_aligned(ASUM->data, 4) ||
        !r3dh_aligned(Y->data, 2))
        return R3DH_NO(RAD_E_ALIGN);

    if (M > INT32_MAX || N > INT32_MAX || K > INT32_MAX || ap > INT32_MAX ||
        asp > INT32_MAX || asp2 > INT32_MAX || ASUM->shape[1] < M)
        return R3DH_NO(RAD_E_SHAPE);
    constexpr int BW = 4;
    const dim3 grid((N / 16 + BW - 1) / BW, (M + 15) / 16);
    hipLaunchKernelGGL((r3dh_gemm_w4a8i8_kernel<1, BW, HaloUnchained>), grid, dim3(BW * 32),
                       0, (hipStream_t)(uintptr_t)s, (const uint8_t*)A->data, (const float*)AS->data,
                       (const uint8_t*)B->data, BS->data, (const float*)ASUM->data,
                       (__hip_bfloat16*)Y->data, (int)M, (int)K, (int)N, (int)ap, (int)asp,
                       (int)N, (int)code_row, (int)asp2);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

extern "C" int r3dh_rad_layout_w4a8i8_asym(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n, RadLayout* out)
{
    if (n < 2 || operand != 3) return RAD_E_UNSUPPORTED;
    const char* dt = r3d_pgets(p, n_p, "dtype");
    if (!dt || (std::strcmp(dt, "w4a8i8_asym") && std::strcmp(dt, "mg_gu_first") &&
                std::strcmp(dt, "mg_gu_silu_async") && std::strcmp(dt, "mg_down_async")))
        return RAD_E_DTYPE;
    const long long group = r3d_pgeti_or(p, n_p, "group", 0);
    if (group != 256) return RAD_E_DTYPE;
    if (!planes || !enc || !rad_enc_is(enc, "affine")) return RAD_E_DTYPE;
    if (enc->transform[0])
        return RAD_E_DTYPE;
    if (!enc || enc->n_planes < 3 || !sel) return RAD_E_DTYPE;
    if (n != 2) return RAD_E_DTYPE;
    for (int i = 0; i < 2; ++i) {
        const char* want = i == 0 ? "scale" : "zero";
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return RAD_E_DTYPE;
        if (std::strncmp(enc->plane[sel[i]].role, want, RAD_ENC_STR) != 0) return RAD_E_DTYPE;
    }
    int codes = -1;
    for (int i = 0; i < enc->n_planes; ++i)
        if (std::strncmp(enc->plane[i].role, "codes", RAD_ENC_STR) == 0) { codes = i; break; }
    if (codes < 0 || enc->plane[codes].dtype != RAD_U4) return RAD_E_DTYPE;
    if (enc->plane[codes].block[0] != 1 || enc->plane[codes].block[1] != 1) return RAD_E_DTYPE;
    for (int i = 0; i < 2; ++i) {
        const RadEncPlane& q = enc->plane[sel[i]];
        const RadTensor& t = planes[i];
        if (q.kind != RAD_PLANE_TILED) return RAD_E_DTYPE;
        if (q.block[0] != 1 || q.block[1] != group) return RAD_E_DTYPE;
        if (i == 0) {
            if (t.dtype != RAD_F16) return RAD_E_DTYPE;
        } else {
            if (t.dtype != RAD_F16) return RAD_E_DTYPE;   /* the fractional offset is f16 */
        }
    }
    return rad_planes_layout(enc, sel, planes, n, out);
}

extern "C" int r3dh_rad_relayout_w4a8i8_asym(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* planes, int n_planes, void* dst,
                                             int64_t dst_bytes)
{
    if (operand != 3) return RAD_E_UNSUPPORTED;
    const char* dt = r3d_pgets(p, n_p, "dtype");
    if (dt && !std::strncmp(dt, "mg_", 3)) {
        // Reject the wrong plane geometry before uploading any weights.
        const bool down = !std::strcmp(dt, "mg_down_async");
        if (!planes || n_planes != 2) return RAD_E_SHAPE;
        for (int i = 0; i < n_planes; ++i) {
            const auto& t = planes[i];
            if (t.rank != 2 || t.shape[0] != (down ? 6656 : 39936) ||
                t.shape[1] != (down ? 78 : 26)) return RAD_E_SHAPE;
        }
    }
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

#include "r3dh_muse_ffn_tile.h"
