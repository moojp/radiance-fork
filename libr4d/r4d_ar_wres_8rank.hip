/* r4d_ar_wres_8rank.hip -- eight-rank exact P2P all-reduce fused with:
 *   1. NemoChonk's wide-residual write + 1- or 2-port read + RMSNorm + FWHT128 + group-128 int8
 *      quantisation (`ar_wres_write_read_had_quant_i8g_8rank`),
 *   2. NemoChonk's wide-residual write alone (`ar_wres_write_8rank`),
 *   3. RMSNorm + FWHT128 + group-128 int8 quantisation (`ar_rmsnorm_had_quant_i8g_8rank`), for
 *      the latent MoE's `routed_expert_norm` (n = 1024) on lane 1 beside the shared expert.
 *
 * Uses the wide transport's exact sequence counter, `(parity, source)` scratch slots, and `2*s`
 * flag space (r4d_ar_wide.h), so it interleaves safely with `ar_oneshot_8rank_exact` and
 * `ar_twoshot_8rank_exact` on one shared ArInst.
 *
 * Decode / verify fast path (`M <= 32`, `n % 128 == 0`, `n <= 6144`):
 *   Single chained kernel, `nb = min(M, 16)` blocks of 512 threads (16 waves/block, <= 256 waves
 *   total). Every wave holds up to 3 128-column groups in registers (n <= 6144), so `S` is read
 *   and written once with zero re-read and zero dynamic LDS.
 *
 * Prefill path (`M > 32` or `n > 6144`):
 *   Handled in `r4d_ar_entry.hip` by optional BF16 `u += u2` combine, 8-rank lossless coded
 *   two-shot AR (with overlap block cap when `overlap=1`), and the single-pass REG_CACHE
 *   `wres_write` + `wres_read_had_quant_i8g[_dual]` / `rmsnorm_had_quant_i8g` kernels.
 */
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

__device__ __forceinline__ float arw8_wave_max(float v) {
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<16>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<8>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<4>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<2>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(r4d_xor_lane_u32<1>(__float_as_uint(v))));
    return v;
}

__device__ __forceinline__ void arw8_unpack_u2(uint2 v, uint16_t h[4]) {
    h[0] = (uint16_t)(v.x & 0xFFFFu);
    h[1] = (uint16_t)(v.x >> 16);
    h[2] = (uint16_t)(v.y & 0xFFFFu);
    h[3] = (uint16_t)(v.y >> 16);
}

__device__ __forceinline__ uint2 arw8_pack_u2(const uint16_t h[4]) {
    return uint2{
        (uint32_t)h[0] | ((uint32_t)h[1] << 16),
        (uint32_t)h[2] | ((uint32_t)h[3] << 16),
    };
}

__device__ __forceinline__ void arw8_load_local_u4(const uint16_t* __restrict__ u,
                                                   const uint16_t* __restrict__ u2, long off,
                                                   uint16_t out[4]) {
    arw8_unpack_u2(*reinterpret_cast<const uint2*>(u + off), out);
    if (u2) {
        uint16_t b[4];
        arw8_unpack_u2(*reinterpret_cast<const uint2*>(u2 + off), b);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = arw_rne(arw_bf(out[j]) + arw_bf(b[j]));
    }
}

__global__ __launch_bounds__(256) void arw8_bf16_add_inplace_kernel(int4* __restrict__ u4,
                                                                    const int4* __restrict__ u2_4,
                                                                    long n16) {
    const long k = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n16) u4[k] = r4d_ar_wres_u_word(u4, u2_4, (int)k);
}

/* Single-pass local wide-residual write + 1- or 2-port read + RMSNorm + FWHT128 + group-128 int8
 * quantisation (zero re-read of S from HBM, 1 block of 512 threads per row for n <= 6144). Used
 * behind 8-rank two-shot AR for M * n > 24576 (c=2..c=8 verify and all prefill chunks). */
template <int PORTS, bool WF32, class CH>
__global__ __launch_bounds__(512) void wres_write_read_i8g_local_kernel(R4dArWresI8gArgs A) {
    if (CH::on) r4d_chain_wait_vec();
    constexpr int kNW = 16;
    __shared__ float s_lds[PORTS][kNW];
    const int row = (int)blockIdx.x;
    if (row < A.M) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t wave = threadIdx.x >> 5;
        const int n = A.n, ns = A.ns, ng = A.nkb;

        R4dArWresCoeff wc;
        r4d_ar_wres_load_coeffs(A.wl, A.rl, ns, A.wbf16, A.wst, A.rbf16, A.rst, A.mf, wc);
        float f0[R4D_ARWRES_MAX], f1[R4D_ARWRES_MAX];
#pragma unroll
        for (int k = 0; k < R4D_ARWRES_MAX; ++k) {
            f0[k] = k < ns ? arw_rnd(arw_sigm(arw_coef_at(A.r[0], A.pbf16[0], A.rst_p[0], k))) : 0.0f;
            if constexpr (PORTS == 2)
                f1[k] = k < ns ? arw_rnd(arw_sigm(arw_coef_at(A.r[1], A.pbf16[1], A.rst_p[1], k))) : 0.0f;
            else
                f1[k] = 0.0f;
        }

        const uint16_t* u_h = reinterpret_cast<const uint16_t*>(A.u);
        uint16_t* srow = A.s_buf + (long)row * A.sld;
        uint16_t hx0[3][4];
        uint16_t hx1[3][4];
        float ss0 = 0.0f, ss1 = 0.0f;

#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int kb = (int)wave + t * kNW;
            if (kb < ng) {
                const long c0 = (long)kb * 128 + (long)lane * 4;
                uint16_t uh[4];
                arw8_unpack_u2(*reinterpret_cast<const uint2*>(u_h + (long)row * n + c0), uh);
                float uv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) uv[j] = arw_bf(uh[j]);

                float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < ns; ++k) {
                    uint16_t* sk_ptr = srow + (long)k * n + c0;
                    uint16_t sb[4], sn[4];
                    arw8_unpack_u2(*reinterpret_cast<const uint2*>(sk_ptr), sb);
                    const float gk = wc.gamma[k], bk = wc.beta[k];
                    const float rk0 = f0[k], rk1 = f1[k];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float k0 = arw_rnd(arw_bf(sb[j]) * gk);
                        sn[j] = arw_rne(k0 + uv[j] * bk);
                        const float sv = arw_bf(sn[j]);
                        a0[j] += rk0 * sv;
                        if constexpr (PORTS == 2) a1[j] += rk1 * sv;
                    }
                    *reinterpret_cast<uint2*>(sk_ptr) = arw8_pack_u2(sn);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hx0[t][j] = arw_rne(a0[j]);
                    const float x0 = arw_bf(hx0[t][j]);
                    ss0 += x0 * x0;
                    if constexpr (PORTS == 2) {
                        hx1[t][j] = arw_rne(a1[j]);
                        const float x1 = arw_bf(hx1[t][j]);
                        ss1 += x1 * x1;
                    }
                }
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

        auto emit_port = [&](int kb, const uint16_t xh[4], const void* __restrict__ wp, float rs,
                             uint8_t* __restrict__ qp, float* __restrict__ sp,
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
                const uint16_t h = arw_rne(arw_bf(xh[j]) * rs * (gw[j] + A.wadd));
                ho[j] = h;
                v[j] = arw_bf(h);
            }
            if (yp) {
                uint16_t* yr = yp + (long)row * yld + c0;
                if (yvec) *reinterpret_cast<uint2*>(yr) = arw8_pack_u2(ho);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) yr[j] = ho[j];
                }
            }
            r4d_fwht_wave<128>(v, (int)lane);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = arw8_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0u) sp[(long)row * scld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint32_t*>(qp + (long)row * qld + c0) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        };

#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int kb = (int)wave + t * kNW;
            if (kb < ng) {
                emit_port(kb, hx0[t], A.w[0], rs0, A.q[0], A.sc[0], A.y[0], A.qld[0], A.scld[0],
                          A.yld[0], A.yvec[0]);
                if constexpr (PORTS == 2) {
                    emit_port(kb, hx1[t], A.w[1], rs1, A.q[1], A.sc[1], A.y[1], A.qld[1], A.scld[1],
                              A.yld[1], A.yvec[1]);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

template <int PORTS, bool WF32, class CH>
__global__ __launch_bounds__(512) void ar_wres_write_read_i8g_8rank_kernel(
    R4dArWresI8gArgs A, R4DArWidePeers<int4, 7> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int slot_stride16,
    int rank, int drain, int acq, int pub) {
    if (CH::on) r4d_chain_wait();

    constexpr int kNW = 16;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_lds[PORTS][kNW];

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const uint32_t lane = (uint32_t)(tid & 31);
    const uint32_t wave = (uint32_t)(tid >> 5);

    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const int M = A.M, n = A.n, ns = A.ns, ng = A.nkb;
    const int wpr = n >> 3;

    int4* ps[7];
#pragma unroll
    for (int p = 0; p < 7; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * 8 + (size_t)rank) * (size_t)slot_stride16;

    const int4* u4 = reinterpret_cast<const int4*>(A.u);
    const int4* u2_4 = reinterpret_cast<const int4*>(A.u2);
    for (int row = b; row < M; row += nb) {
        const int base_w = row * wpr;
        for (int w = tid; w < wpr; w += nt) {
            const int k = base_w + w;
            const int4 v = r4d_ar_wres_u_word(u4, u2_4, k);
#pragma unroll
            for (int p = 0; p < 7; ++p) ps[p][k] = v;
        }
    }

    R4dArWresCoeff wc;
    r4d_ar_wres_load_coeffs(A.wl, A.rl, ns, A.wbf16, A.wst, A.rbf16, A.rst, A.mf, wc);
    float f0[R4D_ARWRES_MAX], f1[R4D_ARWRES_MAX];
#pragma unroll
    for (int k = 0; k < R4D_ARWRES_MAX; ++k) {
        f0[k] = k < ns ? arw_rnd(arw_sigm(arw_coef_at(A.r[0], A.pbf16[0], A.rst_p[0], k))) : 0.0f;
        if constexpr (PORTS == 2)
            f1[k] = k < ns ? arw_rnd(arw_sigm(arw_coef_at(A.r[1], A.pbf16[1], A.rst_p[1], k))) : 0.0f;
        else
            f1[k] = 0.0f;
    }

    r4d_ar_handshake<8>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);

    const uint16_t* src_h[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        src_h[r] = (r == rank)
                       ? nullptr
                       : reinterpret_cast<const uint16_t*>(
                             my_base + ((size_t)parity * 8 + (size_t)r) * (size_t)slot_stride16);
    }
    const uint16_t* u_h = reinterpret_cast<const uint16_t*>(A.u);
    const uint16_t* u2_h = reinterpret_cast<const uint16_t*>(A.u2);

    auto emit_port = [&](int row, int kb, const uint16_t xh[4], const void* __restrict__ wp,
                         float rs, uint8_t* __restrict__ qp, float* __restrict__ sp,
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
            const uint16_t h = arw_rne(arw_bf(xh[j]) * rs * (gw[j] + A.wadd));
            ho[j] = h;
            v[j] = arw_bf(h);
        }
        if (yp) {
            uint16_t* yr = yp + (long)row * yld + c0;
            if (yvec) {
                *reinterpret_cast<uint2*>(yr) = arw8_pack_u2(ho);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) yr[j] = ho[j];
            }
        }
        r4d_fwht_wave<128>(v, (int)lane);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = arw8_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0u) sp[(long)row * scld + kb] = sc;
        const float isc = 1.0f / sc;
        *reinterpret_cast<uint32_t*>(qp + (long)row * qld + c0) =
            q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
    };

    for (int row = b; row < M; row += nb) {
        uint16_t hx0[3][4];
        uint16_t hx1[3][4];
        float ss0 = 0.0f, ss1 = 0.0f;
        uint16_t* srow = A.s_buf + (long)row * A.sld;

#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int kb = (int)wave + t * kNW;
            if (kb < ng) {
                const long c0 = (long)kb * 128 + (long)lane * 4;
                const long uoff = (long)row * n + c0;
                float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint16_t rh[4];
                    if (r == rank) {
                        arw8_load_local_u4(u_h, u2_h, uoff, rh);
                    } else {
                        arw8_unpack_u2(*reinterpret_cast<const uint2*>(src_h[r] + uoff), rh);
                    }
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
                    arw8_unpack_u2(*reinterpret_cast<const uint2*>(sk_ptr), sb);
                    const float gk = wc.gamma[k], bk = wc.beta[k];
                    const float rk0 = f0[k];
                    const float rk1 = f1[k];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float k0 = arw_rnd(arw_bf(sb[j]) * gk);
                        sn[j] = arw_rne(k0 + uv[j] * bk);
                        const float sv = arw_bf(sn[j]);
                        a0[j] += rk0 * sv;
                        if constexpr (PORTS == 2) a1[j] += rk1 * sv;
                    }
                    *reinterpret_cast<uint2*>(sk_ptr) = arw8_pack_u2(sn);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hx0[t][j] = arw_rne(a0[j]);
                    const float x0 = arw_bf(hx0[t][j]);
                    ss0 += x0 * x0;
                    if constexpr (PORTS == 2) {
                        hx1[t][j] = arw_rne(a1[j]);
                        const float x1 = arw_bf(hx1[t][j]);
                        ss1 += x1 * x1;
                    }
                }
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
        for (int t = 0; t < 3; ++t) {
            const int kb = (int)wave + t * kNW;
            if (kb < ng) {
                emit_port(row, kb, hx0[t], A.w[0], rs0, A.q[0], A.sc[0], A.y[0], A.qld[0],
                          A.scld[0], A.yld[0], A.yvec[0]);
                if constexpr (PORTS == 2) {
                    emit_port(row, kb, hx1[t], A.w[1], rs1, A.q[1], A.sc[1], A.y[1], A.qld[1],
                              A.scld[1], A.yld[1], A.yvec[1]);
                }
            }
        }
        if (row + nb < M) lds_barrier();
    }

    if (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(256) void ar_wres_write_8rank_kernel(
    const int4* __restrict__ u4, const int4* __restrict__ u2_4, const void* __restrict__ wl,
    const void* __restrict__ rl, uint16_t* __restrict__ s_buf, R4DArWidePeers<int4, 7> peers,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, int M, int n, int ns, long sld, int wbf16, long wst,
    int rbf16, long rst, float mf, int slot_stride16, int rank, int drain, int acq, int pub) {
    if (CH::on) r4d_chain_wait();

    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const int wpr = n >> 3;
    const int n16 = M * wpr;
    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;

    int4* ps[7];
#pragma unroll
    for (int p = 0; p < 7; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * 8 + (size_t)rank) * (size_t)slot_stride16;

    for (int k = start + tid; k < end; k += nt) {
        const int4 v = r4d_ar_wres_u_word(u4, u2_4, k);
#pragma unroll
        for (int p = 0; p < 7; ++p) ps[p][k] = v;
    }

    R4dArWresCoeff wc;
    r4d_ar_wres_load_coeffs(wl, rl, ns, wbf16, wst, rbf16, rst, mf, wc);

    r4d_ar_handshake<8>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);

    const int4* src[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        src[r] = (r == rank) ? nullptr
                             : (my_base + ((size_t)parity * 8 + (size_t)r) * (size_t)slot_stride16);
    }

    for (int k = start + tid; k < end; k += nt) {
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int4 v = (r == rank) ? r4d_ar_wres_u_word(u4, u2_4, k) : src[r][k];
            const uint32_t ww[4] = { (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[2 * q] += arw_bf((uint16_t)(ww[q] & 0xFFFFu));
                acc[2 * q + 1] += arw_bf((uint16_t)(ww[q] >> 16));
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
            o[q] = (uint32_t)arw_rne(acc[2 * q]) | ((uint32_t)arw_rne(acc[2 * q + 1]) << 16);
        const int4 u_sum = make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
        const int row = k / wpr;
        const int i0 = (k - row * wpr) * 8;
        r4d_ar_wres_word(s_buf, row, i0, n, ns, sld, u_sum, wc);
    }

    if (CH::on) r4d_chain_done();
}

template <bool WF32, class CH>
__global__ __launch_bounds__(256) void ar_rmsnorm_had_quant_i8g_8rank_kernel(
    uint16_t* __restrict__ x_buf, const void* __restrict__ w_gain, uint8_t* __restrict__ q_out,
    float* __restrict__ sc_out, uint16_t* __restrict__ y_out, R4DArWidePeers<int4, 7> peers,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, int M, int n, int ng, long qld, long scld, long yld,
    int yvec, float eps, float wadd, int slot_stride16, int rank, int drain, int acq, int pub) {
    if (CH::on) r4d_chain_wait();

    constexpr int kNW = 8;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_lds[kNW];

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const uint32_t lane = (uint32_t)(tid & 31);
    const uint32_t wave = (uint32_t)(tid >> 5);

    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const int wpr = n >> 3;
    int4* ps[7];
#pragma unroll
    for (int p = 0; p < 7; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * 8 + (size_t)rank) * (size_t)slot_stride16;

    const int4* x4 = reinterpret_cast<const int4*>(x_buf);
    for (int row = b; row < M; row += nb) {
        const int base_w = row * wpr;
        for (int w = tid; w < wpr; w += nt) {
            const int k = base_w + w;
            const int4 v = x4[k];
#pragma unroll
            for (int p = 0; p < 7; ++p) ps[p][k] = v;
        }
    }

    r4d_ar_handshake<8>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);

    const uint16_t* src_h[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        src_h[r] = (r == rank)
                       ? x_buf
                       : reinterpret_cast<const uint16_t*>(
                             my_base + ((size_t)parity * 8 + (size_t)r) * (size_t)slot_stride16);
    }

    for (int row = b; row < M; row += nb) {
        uint16_t xh[4][4];
        float ss = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int kb = (int)wave + t * kNW;
            if (kb < ng) {
                const long c0 = (long)kb * 128 + (long)lane * 4;
                const long off = (long)row * n + c0;
                float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint16_t rh[4];
                    arw8_unpack_u2(*reinterpret_cast<const uint2*>(src_h[r] + off), rh);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += arw_bf(rh[j]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xh[t][j] = arw_rne(acc[j]);
                    const float xv = arw_bf(xh[t][j]);
                    ss += xv * xv;
                }
                *reinterpret_cast<uint2*>(x_buf + off) = arw8_pack_u2(xh[t]);
            }
        }
        ss = r4d_wave_sum(ss);
        if (lane == 0u) s_lds[wave] = ss;
        lds_barrier();
        float bsum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < kNW; ++ww) bsum += s_lds[ww];
        const float rs = rsqrtf(bsum / (float)n + eps);

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int kb = (int)wave + t * kNW;
            if (kb < ng) {
                const long c0 = (long)kb * 128 + (long)lane * 4;
                typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
                typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
                float gw[4];
                if constexpr (WF32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)w_gain + c0);
                    gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
                } else {
                    const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)w_gain + c0);
                    gw[0] = arw_bf(gv[0]); gw[1] = arw_bf(gv[1]);
                    gw[2] = arw_bf(gv[2]); gw[3] = arw_bf(gv[3]);
                }
                uint16_t ho[4];
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t h = arw_rne(arw_bf(xh[t][j]) * rs * (gw[j] + wadd));
                    ho[j] = h;
                    v[j] = arw_bf(h);
                }
                if (y_out) {
                    uint16_t* yr = y_out + (long)row * yld + c0;
                    if (yvec) {
                        *reinterpret_cast<uint2*>(yr) = arw8_pack_u2(ho);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[j] = ho[j];
                    }
                }
                r4d_fwht_wave<128>(v, (int)lane);
                float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                m = arw8_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                if (lane == 0u) sc_out[(long)row * scld + kb] = sc;
                const float isc = 1.0f / sc;
                *reinterpret_cast<uint32_t*>(q_out + (long)row * qld + c0) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
            }
        }
        if (row + nb < M) lds_barrier();
    }

    if (CH::on) r4d_chain_done();
}

static bool fill_peers8(const long* peer_scratch, const long* peer_flags, int rank,
                        R4DArWidePeers<int4, 7>& peers) {
    for (int i = 0; i < 7; ++i) {
        if (!peer_scratch[i] || !peer_flags[i]) return false;
        peers.scratch[i] = reinterpret_cast<int4*>(peer_scratch[i]);
        peers.flags[i] = reinterpret_cast<unsigned int*>(peer_flags[i]);
        peers.rank[i] = (i < rank) ? i : i + 1;
    }
    return true;
}

}  // namespace

extern "C" int r4d_ar_wres_8rank_bf16_add_inplace(void* u, const void* u2, long n_elem,
                                                  long stream) {
    if (!u || !u2 || n_elem <= 0 || (n_elem & 7)) return -1;
    const long n16 = n_elem / 8;
    const unsigned grid = (unsigned)((n16 + 255) / 256);
    RadStream st = (RadStream)(uintptr_t)stream;
    const int rc = R4D_EMIT(st, arw8_bf16_add_inplace_kernel, dim3(grid), dim3(256), 0,
                            reinterpret_cast<int4*>(u), reinterpret_cast<const int4*>(u2), n16);
    return rc == RAD_OK ? 0 : -3;
}

extern "C" int r4d_wres_write_read_had_quant_i8g_local(const R4dArWresI8gArgs* args, int ports,
                                                       int chain, long stream) {
    if (!args || (ports != 1 && ports != 2)) return -1;
    if (args->n <= 0 || args->n > 6144 || (args->n & 127) || args->M <= 0) return -2;
    const bool use_ch = chain != 0 && args->M <= 16;
    RadStream st = (RadStream)(uintptr_t)stream;
    int rc = RAD_E_INVAL;
#define R4D_WWRL_EMIT(P_, WF_, CH_)                                                                \
    R4D_EMIT(st, (wres_write_read_i8g_local_kernel<P_, WF_, CH_>), dim3((unsigned)args->M),        \
             dim3(512), 0, *args)
    if (ports == 1) {
        if (args->wf32) rc = use_ch ? R4D_WWRL_EMIT(1, true, r4dchain) : R4D_WWRL_EMIT(1, true, R4dUnchained);
        else            rc = use_ch ? R4D_WWRL_EMIT(1, false, r4dchain) : R4D_WWRL_EMIT(1, false, R4dUnchained);
    } else {
        if (args->wf32) rc = use_ch ? R4D_WWRL_EMIT(2, true, r4dchain) : R4D_WWRL_EMIT(2, true, R4dUnchained);
        else            rc = use_ch ? R4D_WWRL_EMIT(2, false, r4dchain) : R4D_WWRL_EMIT(2, false, R4dUnchained);
    }
#undef R4D_WWRL_EMIT
    return rc == RAD_OK ? 0 : -3;
}

extern "C" int r4d_ar_wres_write_read_had_quant_i8g_8rank(
    const R4dArWresI8gArgs* args, const long* peer_scratch, const long* peer_flags,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16, int rank, int nblocks,
    int drain, int acq, int pub, int ports, int chain, long stream) {
    if (!args || !peer_scratch || !peer_flags || rank < 0 || rank >= 8) return -1;
    if (ports != 1 && ports != 2) return -2;
    if (args->n <= 0 || args->n > 6144 || (args->n & 127) || args->M <= 0 || args->M > 32)
        return -2;
    R4DArWidePeers<int4, 7> peers{};
    if (!fill_peers8(peer_scratch, peer_flags, rank, peers)) return -1;

    int nb = nblocks > 0 ? nblocks : (args->M < 16 ? args->M : 16);
    if (nb > args->M) nb = args->M;
    if (nb > 16) nb = 16;
    if (nb < 1) nb = 1;

    RadStream st = (RadStream)(uintptr_t)stream;
    int rc = RAD_E_INVAL;
#define R4D_AW8_EMIT(P_, WF_, CH_)                                                                 \
    R4D_EMIT(st, (ar_wres_write_read_i8g_8rank_kernel<P_, WF_, CH_>), dim3((unsigned)nb),          \
             dim3(512), 0, *args, peers, reinterpret_cast<const int4*>(my_scratch),                \
             reinterpret_cast<unsigned int*>(my_flags), reinterpret_cast<unsigned int*>(seq_ctrs), \
             (int)slot_stride16, rank, drain, acq, pub)
    if (ports == 1) {
        if (args->wf32) rc = chain ? R4D_AW8_EMIT(1, true, r4dchain) : R4D_AW8_EMIT(1, true, R4dUnchained);
        else            rc = chain ? R4D_AW8_EMIT(1, false, r4dchain) : R4D_AW8_EMIT(1, false, R4dUnchained);
    } else {
        if (args->wf32) rc = chain ? R4D_AW8_EMIT(2, true, r4dchain) : R4D_AW8_EMIT(2, true, R4dUnchained);
        else            rc = chain ? R4D_AW8_EMIT(2, false, r4dchain) : R4D_AW8_EMIT(2, false, R4dUnchained);
    }
#undef R4D_AW8_EMIT
    return rc == RAD_OK ? 0 : -3;
}

extern "C" int r4d_ar_wres_write_8rank(
    const void* u, const void* u2, const void* wl, const void* rl, uint16_t* s_buf, int M, int n,
    int ns, long sld, int wbf16, long wst, int rbf16, long rst, float mf, const long* peer_scratch,
    const long* peer_flags, long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    int rank, int nblocks, int drain, int acq, int pub, int chain, long stream) {
    if (!u || !wl || !rl || !s_buf || !peer_scratch || !peer_flags || rank < 0 || rank >= 8)
        return -1;
    if (n <= 0 || (n & 7) || M <= 0 || ns < 1 || ns > R4D_ARWRES_MAX) return -2;
    R4DArWidePeers<int4, 7> peers{};
    if (!fill_peers8(peer_scratch, peer_flags, rank, peers)) return -1;

    const int n16 = M * (n >> 3);
    int nb = nblocks > 0 ? nblocks : 16;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    if (nb > n16) nb = n16;
    if (nb < 1) nb = 1;

    RadStream st = (RadStream)(uintptr_t)stream;
    const int rc = chain
        ? R4D_EMIT(st, (ar_wres_write_8rank_kernel<r4dchain>), dim3((unsigned)nb), dim3(256), 0,
                   reinterpret_cast<const int4*>(u), reinterpret_cast<const int4*>(u2), wl, rl,
                   s_buf, peers, reinterpret_cast<const int4*>(my_scratch),
                   reinterpret_cast<unsigned int*>(my_flags),
                   reinterpret_cast<unsigned int*>(seq_ctrs), M, n, ns, sld, wbf16, wst, rbf16, rst,
                   mf, (int)slot_stride16, rank, drain, acq, pub)
        : R4D_EMIT(st, (ar_wres_write_8rank_kernel<R4dUnchained>), dim3((unsigned)nb), dim3(256), 0,
                   reinterpret_cast<const int4*>(u), reinterpret_cast<const int4*>(u2), wl, rl,
                   s_buf, peers, reinterpret_cast<const int4*>(my_scratch),
                   reinterpret_cast<unsigned int*>(my_flags),
                   reinterpret_cast<unsigned int*>(seq_ctrs), M, n, ns, sld, wbf16, wst, rbf16, rst,
                   mf, (int)slot_stride16, rank, drain, acq, pub);
    return rc == RAD_OK ? 0 : -3;
}

extern "C" int r4d_ar_rmsnorm_had_quant_i8g_8rank(
    uint16_t* x_buf, const void* w_gain, uint8_t* q_out, float* sc_out, uint16_t* y_out, int M,
    int n, long qld, long scld, long yld, int yvec, int wf32, float eps, float wadd,
    const long* peer_scratch, const long* peer_flags, long my_scratch, long my_flags, long seq_ctrs,
    long slot_stride16, int rank, int nblocks, int drain, int acq, int pub, int chain,
    long stream) {
    if (!x_buf || !w_gain || !q_out || !sc_out || !peer_scratch || !peer_flags || rank < 0 ||
        rank >= 8)
        return -1;
    if (n <= 0 || n > 4096 || (n & 127) || M <= 0 || M > 32) return -2;
    R4DArWidePeers<int4, 7> peers{};
    if (!fill_peers8(peer_scratch, peer_flags, rank, peers)) return -1;

    int nb = nblocks > 0 ? nblocks : (M < 16 ? M : 16);
    if (nb > M) nb = M;
    if (nb > 16) nb = 16;
    if (nb < 1) nb = 1;

    RadStream st = (RadStream)(uintptr_t)stream;
    int rc = RAD_E_INVAL;
#define R4D_ARL8_EMIT(WF_, CH_)                                                                    \
    R4D_EMIT(st, (ar_rmsnorm_had_quant_i8g_8rank_kernel<WF_, CH_>), dim3((unsigned)nb), dim3(256), \
             0, x_buf, w_gain, q_out, sc_out, y_out, peers,                                        \
             reinterpret_cast<const int4*>(my_scratch), reinterpret_cast<unsigned int*>(my_flags), \
             reinterpret_cast<unsigned int*>(seq_ctrs), M, n, n / 128, qld, scld, yld, yvec, eps,  \
             wadd, (int)slot_stride16, rank, drain, acq, pub)
    if (wf32) rc = chain ? R4D_ARL8_EMIT(true, r4dchain) : R4D_ARL8_EMIT(true, R4dUnchained);
    else      rc = chain ? R4D_ARL8_EMIT(false, r4dchain) : R4D_ARL8_EMIT(false, R4dUnchained);
#undef R4D_ARL8_EMIT
    return rc == RAD_OK ? 0 : -3;
}
