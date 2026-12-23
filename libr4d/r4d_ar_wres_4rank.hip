/* r4d_ar_wres_4rank.hip -- four-rank exact P2P all-reduce fused with:
 *   1. NemoChonk's wide-residual write + 1- or 2-port read + RMSNorm + FWHT128 + group-128 or
 *      group-256 (IQ8R) int8 quantisation (`ar_wres_write_read_had_quant_i8g_4rank`),
 *   2. Single-pass local wide-residual write + 1- or 2-port read + RMSNorm + FWHT128 + group-128
 *      or group-256 int8 quantisation (`wres_write_read_had_quant_i8g_local_4rank`), used behind
 *      four-rank exact two-shot AR during prefill with zero HBM re-read of S,
 *   3. RMSNorm + FWHT128 + group-128 int8 quantisation (`ar_rmsnorm_had_quant_i8g_4rank_g128`),
 *      for the latent MoE's `routed_expert_norm` (e.g. n = 1536, group = 128).
 *
 * Uses the wide transport's exact sequence counter, `(parity, source)` scratch slots, `2*s`
 * flag space, and early link-gate release (r4d_ar_wide.h), so it interleaves safely with
 * `ar_oneshot_4rank_exact`, `ar_twoshot_4rank_exact`, and `ar_wres_write_4rank` on one ArInst. */
#include <hip/hip_runtime.h>

#include "r4d.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_wres.h"
#include "r4d_ar_wres_i8g.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"

#include <cstdint>

namespace {

__device__ __forceinline__ float arw4_wave_max(float v) {
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<16>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<8>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<4>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<2>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<1>(__float_as_uint(v))));
    return v;
}

__device__ __forceinline__ void arw4_unpack_u2(uint2 v, uint16_t h[4]) {
    h[0] = (uint16_t)(v.x & 0xFFFFu);
    h[1] = (uint16_t)(v.x >> 16);
    h[2] = (uint16_t)(v.y & 0xFFFFu);
    h[3] = (uint16_t)(v.y >> 16);
}

__device__ __forceinline__ uint2 arw4_pack_u2(const uint16_t h[4]) {
    return uint2{
        (uint32_t)h[0] | ((uint32_t)h[1] << 16),
        (uint32_t)h[2] | ((uint32_t)h[3] << 16),
    };
}

__device__ __forceinline__ void arw4_load_local_u4(const uint16_t* __restrict__ u,
                                                   const uint16_t* __restrict__ u2, long off,
                                                   uint16_t out[4]) {
    arw4_unpack_u2(*reinterpret_cast<const uint2*>(u + off), out);
    if (u2) {
        uint16_t b[4];
        arw4_unpack_u2(*reinterpret_cast<const uint2*>(u2 + off), b);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = arw_rne(arw_bf(out[j]) + arw_bf(b[j]));
    }
}

__global__ __launch_bounds__(256) void arw4_bf16_add_inplace_kernel(int4* __restrict__ u4,
                                                                    const int4* __restrict__ u2_4,
                                                                    long n16) {
    const long k = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n16) u4[k] = r4d_ar_wres_u_word(u4, u2_4, (int)k);
}

template <bool WF32>
__device__ __forceinline__ void arw4_emit_g128(
    int row, int kb, const uint16_t xh[4], const void* __restrict__ wp, float rs,
    float wadd, uint32_t lane, uint8_t* __restrict__ qp, float* __restrict__ sp,
    uint16_t* __restrict__ yp, long qld, long scld, long yld, int yvec) {
    const long c0 = (long)kb * 128 + (long)lane * 4;
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
    float gw[4];
    if constexpr (WF32) {
        const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)wp + c0);
        gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
    } else {
        const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)wp + c0);
        gw[0] = arw_bf(gv[0]); gw[1] = arw_bf(gv[1]);
        gw[2] = arw_bf(gv[2]); gw[3] = arw_bf(gv[3]);
    }
    uint16_t ho[4];
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint16_t h = arw_rne(arw_bf(xh[j]) * rs * (gw[j] + wadd));
        ho[j] = h;
        v[j] = arw_bf(h);
    }
    if (yp) {
        uint16_t* yr = yp + (long)row * yld + c0;
        if (yvec) *reinterpret_cast<uint2*>(yr) = arw4_pack_u2(ho);
        else {
#pragma unroll
            for (int j = 0; j < 4; ++j) yr[j] = ho[j];
        }
    }
    r4d_fwht_wave<128>(v, (int)lane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = arw4_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    if (lane == 0u) sp[(long)row * scld + kb] = sc;
    const float isc = 1.0f / sc;
    *reinterpret_cast<uint32_t*>(qp + (long)row * qld + c0) =
        q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
}

template <bool WF32>
__device__ __forceinline__ void arw4_emit_g256(
    int row, int kb, const uint16_t xh[2][4], const void* __restrict__ wp, float rs,
    float wadd, uint32_t lane, uint8_t* __restrict__ qp, float* __restrict__ sp,
    uint16_t* __restrict__ yp, long qld, long scld, long yld, int yvec) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
    float v[2][4];
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const long c0 = (long)(kb * 2 + h) * 128 + (long)lane * 4;
        float gw[4];
        if constexpr (WF32) {
            const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)wp + c0);
            gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
        } else {
            const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)wp + c0);
            gw[0] = arw_bf(gv[0]); gw[1] = arw_bf(gv[1]);
            gw[2] = arw_bf(gv[2]); gw[3] = arw_bf(gv[3]);
        }
        uint16_t ho[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t hv = arw_rne(arw_bf(xh[h][j]) * rs * (gw[j] + wadd));
            ho[j] = hv;
            v[h][j] = arw_bf(hv);
        }
        if (yp) {
            uint16_t* yr = yp + (long)row * yld + c0;
            if (yvec) *reinterpret_cast<uint2*>(yr) = arw4_pack_u2(ho);
            else {
#pragma unroll
                for (int j = 0; j < 4; ++j) yr[j] = ho[j];
            }
        }
        r4d_fwht_wave<128>(v[h], (int)lane);
        const float mh = fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3])));
        m = fmaxf(m, mh);
    }
    m = arw4_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    if (lane == 0u) sp[(long)row * scld + kb] = sc;
    const float isc = 1.0f / sc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const long c0 = (long)(kb * 2 + h) * 128 + (long)lane * 4;
        *reinterpret_cast<uint32_t*>(qp + (long)row * qld + c0) =
            q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], isc);
    }
}

/* Single-pass local wide-residual write + 1- or 2-port read + RMSNorm + FWHT128 + G128/G256 int8
 * quantisation (zero re-read of S from HBM, 1 block of 512 threads per row for n <= 6144). */
template <int PORTS, bool WF32, bool G256, class CH>
__global__ __launch_bounds__(512) void wres_write_read_i8g_local_4r_kernel(R4dArWresI8gArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    constexpr int kNW = 16;
    __shared__ float s_lds[PORTS][kNW];
    __shared__ float s_gamma[R4D_ARWRES_MAX], s_beta[R4D_ARWRES_MAX];
    __shared__ float s_f[PORTS][R4D_ARWRES_MAX];
    const int row = (int)blockIdx.x;
    if (row < A.M) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t wave = threadIdx.x >> 5;
        const int n = A.n, ns = A.ns, ng = A.nkb;
        if (threadIdx.x < R4D_ARWRES_MAX) {
            const int k = (int)threadIdx.x;
            if (k < ns) {
                s_beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(A.wl, A.wbf16, A.wst, k)));
                const float fg = A.mf * arw_sigm(-arw_coef_at(A.rl, A.rbf16, A.rst, k));
                s_gamma[k] = arw_rnd(1.0f - fg);
                s_f[0][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[0], A.pbf16[0], A.rst_p[0], k)));
                if constexpr (PORTS == 2)
                    s_f[1][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[1], A.pbf16[1], A.rst_p[1], k)));
            } else {
                s_beta[k] = 0.0f;
                s_gamma[k] = 0.0f;
                s_f[0][k] = 0.0f;
                if constexpr (PORTS == 2) s_f[1][k] = 0.0f;
            }
        }
        lds_barrier();

        const uint16_t* u_h = reinterpret_cast<const uint16_t*>(A.u);
        uint16_t* srow = A.s_buf + (long)row * A.sld;
        float ss0 = 0.0f, ss1 = 0.0f;

        auto update_half = [&](long c0, uint16_t out0[4], uint16_t out1[4]) {
            uint16_t uh[4];
            arw4_unpack_u2(*reinterpret_cast<const uint2*>(u_h + (long)row * n + c0), uh);
            float uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) uv[j] = arw_bf(uh[j]);
            float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int k = 0; k < ns; ++k) {
                uint16_t* sk_ptr = srow + (long)k * n + c0;
                uint16_t sb[4], sn[4];
                arw4_unpack_u2(*reinterpret_cast<const uint2*>(sk_ptr), sb);
                const float gk = s_gamma[k], bk = s_beta[k];
                const float rk0 = s_f[0][k];
                const float rk1 = (PORTS == 2) ? s_f[1][k] : 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float k0 = arw_rnd(arw_bf(sb[j]) * gk);
                    sn[j] = arw_rne(k0 + uv[j] * bk);
                    const float sv = arw_bf(sn[j]);
                    a0[j] += rk0 * sv;
                    if constexpr (PORTS == 2) a1[j] += rk1 * sv;
                }
                *reinterpret_cast<uint2*>(sk_ptr) = arw4_pack_u2(sn);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out0[j] = arw_rne(a0[j]);
                const float x0 = arw_bf(out0[j]);
                ss0 += x0 * x0;
                if constexpr (PORTS == 2) {
                    out1[j] = arw_rne(a1[j]);
                    const float x1 = arw_bf(out1[j]);
                    ss1 += x1 * x1;
                }
            }
        };

        if constexpr (!G256) {
            uint16_t hx0[3][4], hx1[3][4];
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) update_half((long)kb * 128 + (long)lane * 4, hx0[t], hx1[t]);
            }
            ss0 = r4d_wave_sum(ss0);
            if constexpr (PORTS == 2) ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) {
                s_lds[0][wave] = ss0;
                if constexpr (PORTS == 2) s_lds[1][wave] = ss1;
            }
            lds_barrier();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (int ww = 0; ww < kNW; ++ww) {
                b0 += s_lds[0][ww];
                if constexpr (PORTS == 2) b1 += s_lds[1][ww];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = (PORTS == 2) ? rsqrtf(b1 / (float)n + A.eps) : 0.0f;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) {
                    arw4_emit_g128<WF32>(row, kb, hx0[t], A.w[0], rs0, A.wadd, lane,
                                         A.q[0], A.sc[0], A.y[0], A.qld[0], A.scld[0],
                                         A.yld[0], A.yvec[0]);
                    if constexpr (PORTS == 2)
                        arw4_emit_g128<WF32>(row, kb, hx1[t], A.w[1], rs1, A.wadd, lane,
                                             A.q[1], A.sc[1], A.y[1], A.qld[1], A.scld[1],
                                             A.yld[1], A.yvec[1]);
                }
            }
        } else {
            uint16_t hx0[2][2][4], hx1[2][2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) {
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        update_half((long)(kb * 2 + h) * 128 + (long)lane * 4,
                                    hx0[t][h], hx1[t][h]);
                }
            }
            ss0 = r4d_wave_sum(ss0);
            if constexpr (PORTS == 2) ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) {
                s_lds[0][wave] = ss0;
                if constexpr (PORTS == 2) s_lds[1][wave] = ss1;
            }
            lds_barrier();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (int ww = 0; ww < kNW; ++ww) {
                b0 += s_lds[0][ww];
                if constexpr (PORTS == 2) b1 += s_lds[1][ww];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = (PORTS == 2) ? rsqrtf(b1 / (float)n + A.eps) : 0.0f;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) {
                    arw4_emit_g256<WF32>(row, kb, hx0[t], A.w[0], rs0, A.wadd, lane,
                                         A.q[0], A.sc[0], A.y[0], A.qld[0], A.scld[0],
                                         A.yld[0], A.yvec[0]);
                    if constexpr (PORTS == 2)
                        arw4_emit_g256<WF32>(row, kb, hx1[t], A.w[1], rs1, A.wadd, lane,
                                             A.q[1], A.sc[1], A.y[1], A.qld[1], A.scld[1],
                                             A.yld[1], A.yvec[1]);
                }
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <int PORTS, bool WF32, bool G256, class CH>
__global__ __launch_bounds__(512) void ar_wres_write_read_i8g_4rank_kernel(
    R4dArWresI8gArgs A, R4DArWidePeers<int4, 3> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int slot_stride16,
    int rank, int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
    r4d_ar_wide_link_wake<4>(peers);
    if constexpr (CH::on) r4d_chain_wait();

    constexpr int kNW = 16;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_lds[PORTS][kNW];
    __shared__ float s_gamma[R4D_ARWRES_MAX], s_beta[R4D_ARWRES_MAX];
    __shared__ float s_f[PORTS][R4D_ARWRES_MAX];

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const uint32_t lane = (uint32_t)(tid & 31);
    const uint32_t wave = (uint32_t)(tid >> 5);

    const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const int M = A.M, n = A.n, ns = A.ns, ng = A.nkb;
    const int wpr = n >> 3;

    int4* ps[3];
#pragma unroll
    for (int p = 0; p < 3; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * 4 + (size_t)rank) * (size_t)slot_stride16;

    const int4* u4 = reinterpret_cast<const int4*>(A.u);
    const int4* u2_4 = reinterpret_cast<const int4*>(A.u2);
    for (int row = b; row < M; row += nb) {
        const int base_w = row * wpr;
        for (int w = tid; w < wpr; w += nt) {
            const int k = base_w + w;
            const int4 v = r4d_ar_wres_u_word(u4, u2_4, k);
#pragma unroll
            for (int p = 0; p < 3; ++p) ps[p][k] = v;
        }
    }

    if (tid < R4D_ARWRES_MAX) {
        const int k = tid;
        if (k < ns) {
            s_beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(A.wl, A.wbf16, A.wst, k)));
            const float fg = A.mf * arw_sigm(-arw_coef_at(A.rl, A.rbf16, A.rst, k));
            s_gamma[k] = arw_rnd(1.0f - fg);
            s_f[0][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[0], A.pbf16[0], A.rst_p[0], k)));
            if constexpr (PORTS == 2)
                s_f[1][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[1], A.pbf16[1], A.rst_p[1], k)));
        } else {
            s_beta[k] = 0.0f;
            s_gamma[k] = 0.0f;
            s_f[0][k] = 0.0f;
            if constexpr (PORTS == 2) s_f[1][k] = 0.0f;
        }
    }

    r4d_ar_handshake_lds<4>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

    const uint16_t* src_h[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        src_h[r] = (r == rank)
                       ? nullptr
                       : reinterpret_cast<const uint16_t*>(
                             my_base + ((size_t)parity * 4 + (size_t)r) * (size_t)slot_stride16);
    }
    const uint16_t* u_h = reinterpret_cast<const uint16_t*>(A.u);
    const uint16_t* u2_h = reinterpret_cast<const uint16_t*>(A.u2);

    for (int row = b; row < M; row += nb) {
        float ss0 = 0.0f, ss1 = 0.0f;
        uint16_t* srow = A.s_buf + (long)row * A.sld;

        auto fold_update_half = [&](long c0, uint16_t out0[4], uint16_t out1[4]) {
            const long uoff = (long)row * n + c0;
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint16_t rh[4];
                if (r == rank) arw4_load_local_u4(u_h, u2_h, uoff, rh);
                else           arw4_unpack_u2(*reinterpret_cast<const uint2*>(src_h[r] + uoff), rh);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] += arw_bf(rh[j]);
            }
            float uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) uv[j] = arw_bf(arw_rne(acc[j]));

            float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int k = 0; k < ns; ++k) {
                uint16_t* sk_ptr = srow + (long)k * n + c0;
                uint16_t sb[4], sn[4];
                arw4_unpack_u2(*reinterpret_cast<const uint2*>(sk_ptr), sb);
                const float gk = s_gamma[k], bk = s_beta[k];
                const float rk0 = s_f[0][k];
                const float rk1 = (PORTS == 2) ? s_f[1][k] : 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float k0 = arw_rnd(arw_bf(sb[j]) * gk);
                    sn[j] = arw_rne(k0 + uv[j] * bk);
                    const float sv = arw_bf(sn[j]);
                    a0[j] += rk0 * sv;
                    if constexpr (PORTS == 2) a1[j] += rk1 * sv;
                }
                *reinterpret_cast<uint2*>(sk_ptr) = arw4_pack_u2(sn);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out0[j] = arw_rne(a0[j]);
                const float x0 = arw_bf(out0[j]);
                ss0 += x0 * x0;
                if constexpr (PORTS == 2) {
                    out1[j] = arw_rne(a1[j]);
                    const float x1 = arw_bf(out1[j]);
                    ss1 += x1 * x1;
                }
            }
        };

        if constexpr (!G256) {
            uint16_t hx0[3][4], hx1[3][4];
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) fold_update_half((long)kb * 128 + (long)lane * 4, hx0[t], hx1[t]);
            }
            ss0 = r4d_wave_sum(ss0);
            if constexpr (PORTS == 2) ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) {
                s_lds[0][wave] = ss0;
                if constexpr (PORTS == 2) s_lds[1][wave] = ss1;
            }
            lds_barrier();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (int ww = 0; ww < kNW; ++ww) {
                b0 += s_lds[0][ww];
                if constexpr (PORTS == 2) b1 += s_lds[1][ww];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = (PORTS == 2) ? rsqrtf(b1 / (float)n + A.eps) : 0.0f;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) {
                    arw4_emit_g128<WF32>(row, kb, hx0[t], A.w[0], rs0, A.wadd, lane,
                                         A.q[0], A.sc[0], A.y[0], A.qld[0], A.scld[0],
                                         A.yld[0], A.yvec[0]);
                    if constexpr (PORTS == 2)
                        arw4_emit_g128<WF32>(row, kb, hx1[t], A.w[1], rs1, A.wadd, lane,
                                             A.q[1], A.sc[1], A.y[1], A.qld[1], A.scld[1],
                                             A.yld[1], A.yvec[1]);
                }
            }
        } else {
            uint16_t hx0[2][2][4], hx1[2][2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) {
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        fold_update_half((long)(kb * 2 + h) * 128 + (long)lane * 4,
                                         hx0[t][h], hx1[t][h]);
                }
            }
            ss0 = r4d_wave_sum(ss0);
            if constexpr (PORTS == 2) ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) {
                s_lds[0][wave] = ss0;
                if constexpr (PORTS == 2) s_lds[1][wave] = ss1;
            }
            lds_barrier();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (int ww = 0; ww < kNW; ++ww) {
                b0 += s_lds[0][ww];
                if constexpr (PORTS == 2) b1 += s_lds[1][ww];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = (PORTS == 2) ? rsqrtf(b1 / (float)n + A.eps) : 0.0f;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int kb = (int)wave + t * kNW;
                if (kb < ng) {
                    arw4_emit_g256<WF32>(row, kb, hx0[t], A.w[0], rs0, A.wadd, lane,
                                         A.q[0], A.sc[0], A.y[0], A.qld[0], A.scld[0],
                                         A.yld[0], A.yvec[0]);
                    if constexpr (PORTS == 2)
                        arw4_emit_g256<WF32>(row, kb, hx1[t], A.w[1], rs1, A.wadd, lane,
                                             A.q[1], A.sc[1], A.y[1], A.qld[1], A.scld[1],
                                             A.yld[1], A.yvec[1]);
                }
            }
        }
        if (row + nb < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

static bool fill_peers4(const long* peer_scratch, const long* peer_flags, int rank,
                        R4DArWidePeers<int4, 3>& peers) {
    for (int i = 0; i < 3; ++i) {
        if (!peer_scratch[i] || !peer_flags[i]) return false;
        peers.scratch[i] = reinterpret_cast<int4*>(peer_scratch[i]);
        peers.flags[i] = reinterpret_cast<unsigned int*>(peer_flags[i]);
        peers.rank[i] = (i < rank) ? i : i + 1;
    }
    return true;
}

}  // namespace

extern "C" int r4d_ar_wres_4rank_bf16_add_inplace(void* u, const void* u2, long n_elem,
                                                  long stream) {
    if (!u || !u2 || n_elem <= 0 || (n_elem & 7)) return -1;
    const long n16 = n_elem / 8;
    const unsigned grid = (unsigned)((n16 + 255) / 256);
    RadStream st = (RadStream)(uintptr_t)stream;
    const int rc = R4D_EMIT(st, arw4_bf16_add_inplace_kernel, dim3(grid), dim3(256), 0,
                            reinterpret_cast<int4*>(u), reinterpret_cast<const int4*>(u2), n16);
    return rc == RAD_OK ? 0 : -3;
}

extern "C" int r4d_wres_write_read_had_quant_i8g_local_4rank(const R4dArWresI8gArgs* args,
                                                             int ports, int group, int chain,
                                                             long stream) {
    if (!args || (ports != 1 && ports != 2) || (group != 128 && group != 256)) return -1;
    if (args->n <= 0 || args->n > 6144 || (args->n % group) != 0 || args->M <= 0) return -2;
    const bool use_ch = chain != 0 && args->M <= 16;
    const bool g256 = group == 256;
    RadStream st = (RadStream)(uintptr_t)stream;
    int rc = RAD_E_INVAL;
#define R4D_WWRL4_EMIT(P_, WF_, G2_, CH_)                                                          \
    R4D_EMIT(st, (wres_write_read_i8g_local_4r_kernel<P_, WF_, G2_, CH_>),                         \
             dim3((unsigned)args->M), dim3(512), 0, *args)
#define R4D_WWRL4_DISPATCH(P_, G2_)                                                                \
    do {                                                                                           \
        if (args->wf32) rc = use_ch ? R4D_WWRL4_EMIT(P_, true, G2_, r4dchain)                      \
                                    : R4D_WWRL4_EMIT(P_, true, G2_, R4dUnchained);                 \
        else            rc = use_ch ? R4D_WWRL4_EMIT(P_, false, G2_, r4dchain)                     \
                                    : R4D_WWRL4_EMIT(P_, false, G2_, R4dUnchained);                \
    } while (0)
    if (ports == 1) { if (g256) R4D_WWRL4_DISPATCH(1, true); else R4D_WWRL4_DISPATCH(1, false); }
    else            { if (g256) R4D_WWRL4_DISPATCH(2, true); else R4D_WWRL4_DISPATCH(2, false); }
#undef R4D_WWRL4_DISPATCH
#undef R4D_WWRL4_EMIT
    return rc == RAD_OK ? 0 : -3;
}

extern "C" int r4d_ar_wres_write_read_had_quant_i8g_4rank(
    const R4dArWresI8gArgs* args, const long* peer_scratch, const long* peer_flags,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16, int rank, int nblocks,
    int drain, int acq, int pub, int ports, int group, int chain,
    long gate, long gate_ctr, long stream) {
    if (!args || !peer_scratch || !peer_flags || rank < 0 || rank >= 4) return -1;
    if ((ports != 1 && ports != 2) || (group != 128 && group != 256)) return -2;
    if (args->n <= 0 || args->n > 6144 || (args->n % group) != 0 || args->M <= 0 || args->M > 32)
        return -2;
    R4DArWidePeers<int4, 3> peers{};
    if (!fill_peers4(peer_scratch, peer_flags, rank, peers)) return -1;

    int nb = nblocks > 0 ? nblocks : (args->M < 16 ? args->M : 16);
    if (nb > args->M) nb = args->M;
    if (nb > 16) nb = 16;
    if (nb < 1) nb = 1;

    const bool g256 = group == 256;
    RadStream st = (RadStream)(uintptr_t)stream;
    int rc = RAD_E_INVAL;
#define R4D_AW4_EMIT(P_, WF_, G2_, CH_)                                                            \
    R4D_EMIT(st, (ar_wres_write_read_i8g_4rank_kernel<P_, WF_, G2_, CH_>), dim3((unsigned)nb),     \
             dim3(512), 0, *args, peers, reinterpret_cast<const int4*>(my_scratch),                \
             reinterpret_cast<unsigned int*>(my_flags), reinterpret_cast<unsigned int*>(seq_ctrs), \
             (int)slot_stride16, rank, drain, acq, pub,                                            \
             reinterpret_cast<long long*>(gate), reinterpret_cast<unsigned int*>(gate_ctr))
#define R4D_AW4_DISPATCH(P_, G2_)                                                                  \
    do {                                                                                           \
        if (args->wf32) rc = chain ? R4D_AW4_EMIT(P_, true, G2_, r4dchain)                         \
                                   : R4D_AW4_EMIT(P_, true, G2_, R4dUnchained);                    \
        else            rc = chain ? R4D_AW4_EMIT(P_, false, G2_, r4dchain)                        \
                                   : R4D_AW4_EMIT(P_, false, G2_, R4dUnchained);                   \
    } while (0)
    if (ports == 1) { if (g256) R4D_AW4_DISPATCH(1, true); else R4D_AW4_DISPATCH(1, false); }
    else            { if (g256) R4D_AW4_DISPATCH(2, true); else R4D_AW4_DISPATCH(2, false); }
#undef R4D_AW4_DISPATCH
#undef R4D_AW4_EMIT
    return rc == RAD_OK ? 0 : -3;
}

