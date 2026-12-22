/* gen_solospec.hip -- hardware-neutral AMD GPU kernels (gfx9/gfx11/gfx12, wave32 & wave64 safe)
 * for SoloSpec ABI 53 ops plus low-priority fallback rows for `attn_paged` (causal=0) and
 * `attn_paged_tree` (causal=1). (`ngram_ids_draft`/`tree` extend gen_ngram_ids.hip directly.) */
#include "gen_plugin.h"
#include "gen_common.h"
#include "rad_gdn_anchor.h"

#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float ld_f(const void* p, uint32_t dt, int64_t i) {
    if (dt == RAD_BF16)   return gen_bf2f(((const uint16_t*)p)[i]);
    if (dt == RAD_F32)    return ((const float*)p)[i];
    if (dt == RAD_F8E4M3) return gen_e4m3_to_f32(((const uint8_t*)p)[i]);
    if (dt == RAD_I8)     return (float)((const int8_t*)p)[i];
    return 0.0f;
}
__device__ __forceinline__ float ld_bf(const void* p, uint8_t bf, int64_t i) {
    return bf ? gen_bf2f(((const uint16_t*)p)[i]) : ((const float*)p)[i];
}
__device__ __forceinline__ void st_bf(void* p, uint8_t bf, int64_t i, float v) {
    if (bf) ((uint16_t*)p)[i] = gen_f2bf(v); else ((float*)p)[i] = v;
}
__device__ __forceinline__ float gen_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x03ffu;
    if (!e) return m ? __uint_as_float(s) + (float)m * 0x1p-24f * (s ? -1.0f : 1.0f) : __uint_as_float(s);
    return __uint_as_float(s | ((e == 31u ? 255u : e + 112u) << 23) | (m << 13));
}
__device__ __forceinline__ float dev_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float dev_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float dev_softplus(float x, float thr) {
    return x > thr ? x : (x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x)));
}
__device__ __forceinline__ float dev_logsigmoid(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : x - log1pf(expf(x));
}
__device__ __forceinline__ int32_t dev_tree_parent(const int32_t* par, int32_t bos, int32_t t) {
    if (t <= 0) return -1;
    if (!par) return t - 1;
    const int32_t p = par[bos + t];
    return (p < -1 || p >= t) ? (t - 1) : p;
}

/* Wave32 & wave64 safe block reductions; trailing barrier makes smem reuse race-free. */
template <int N, bool IsMax, typename T>
__device__ __forceinline__ T blk_reduce(T* smem, int tid, T v) {
    if (tid < N) smem[tid] = v;
    __syncthreads();
    for (int off = N >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            if constexpr (IsMax) { if (smem[tid + off] > smem[tid]) smem[tid] = smem[tid + off]; }
            else smem[tid] += smem[tid + off];
        }
        __syncthreads();
    }
    const T res = smem[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ void blk_argmax_tie(float* sv, int32_t* si, int tid, float bv, int32_t bi,
                                               float* out_v, int32_t* out_i) {
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = sv[tid + off]; const int32_t oi = si[tid + off];
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov; si[tid] = oi;
            }
        }
        __syncthreads();
    }
    *out_v = sv[0]; *out_i = si[0];
    __syncthreads();
}

__device__ __forceinline__ float blk_row_softmax(const void* logits, uint8_t bf, int64_t off,
                                                 int E, int tid, float* s_tmp, float* s_red) {
    float tmx = -INFINITY;
    for (int e = tid; e < E; e += 256) tmx = fmaxf(tmx, ld_bf(logits, bf, off + e));
    const float mx = blk_reduce<256, true>(s_red, tid, tmx);
    float tsum = 0.0f;
    for (int e = tid; e < E; e += 256)
        tsum += (s_tmp[e] = isfinite(mx) ? expf(ld_bf(logits, bf, off + e) - mx) : 0.0f);
    const float se = blk_reduce<256, false>(s_red, tid, tsum);
    return se > 0.0f ? (1.0f / se) : 0.0f;
}

/* ================================================================== 1. solospec_carry_reduce */
__global__ __launch_bounds__(256)
void k_solospec_carry_reduce(const void* __restrict__ emb, uint8_t emb_bf, int64_t emb_rs,
                             const float* __restrict__ wts, int64_t wts_rs,
                             void* __restrict__ out, uint8_t out_bf, int64_t out_rs,
                             int64_t M, int64_t E, int64_t K) {
    const int64_t m = (int64_t)blockIdx.x, col = (int64_t)blockIdx.y * 256 + (int64_t)threadIdx.x;
    if (m >= M || col >= E) return;
    const float* wr = wts + m * wts_rs;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k)
        if (wr[k] != 0.0f) acc += wr[k] * ld_bf(emb, emb_bf, (m * K + k) * emb_rs + col);
    st_bf(out, out_bf, m * out_rs + col, acc);
}

/* ================================================================== 2. solospec_topk */
__global__ __launch_bounds__(256)
void k_solospec_topk(const void* __restrict__ logits, uint8_t l_bf, int64_t l_rs,
                     int32_t* __restrict__ ids, int64_t i_rs,
                     float* __restrict__ vals, int64_t v_rs, float* __restrict__ lse,
                     int64_t M, int64_t V, int64_t K, int64_t vocab_off, int64_t mask_col) {
    const int64_t m = (int64_t)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    __shared__ double s_d[256];
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];

    double tmx = -INFINITY, tse = 0.0;
    for (int64_t j = tid; j < V; j += 256) {
        if (j == mask_col) continue;
        const float v = ld_bf(logits, l_bf, m * l_rs + j);
        if (!isnan(v) && (double)v > tmx) tmx = (double)v;
    }
    const double mx = blk_reduce<256, true>(s_d, tid, tmx);
    if (isfinite(mx))
        for (int64_t j = tid; j < V; j += 256) {
            if (j == mask_col) continue;
            const float v = ld_bf(logits, l_bf, m * l_rs + j);
            if (!isnan(v) && v > -INFINITY) tse += exp((double)v - mx);
        }
    const double se = blk_reduce<256, false>(s_d, tid, tse);
    if (tid == 0) lse[m] = (isfinite(mx) && se > 0.0) ? (float)(mx + log(se)) : (float)mx;

    float pv = INFINITY; int32_t pi = -1;
    for (int64_t r = 0; r < K; ++r) {
        if (r == 0 || pi >= 0) {
            float bv = -INFINITY; int32_t bi = -1;
            for (int64_t j = tid; j < V; j += 256) {
                if (j == mask_col) continue;
                const float v = ld_bf(logits, l_bf, m * l_rs + j);
                const int32_t gid = (int32_t)(vocab_off + j);
                if (isnan(v) || v > pv || (v == pv && gid <= pi)) continue;
                if (bi < 0 || v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
            blk_argmax_tie(s_v, s_i, tid, bv, bi, &pv, &pi);
        }
        if (tid == 0) { ids[m * i_rs + r] = pi; vals[m * v_rs + r] = pi >= 0 ? pv : -INFINITY; }
    }
}

/* ================================================================== 3. moe_shared_route */
enum { kMoeMaxE = 1024, kMoeMaxK = 64, kMoeMaxB = 64 };
struct MoeRouteMeta {
    int32_t l_rs, oi_rs, ow_rs, M, E, K, out_k, B, n_res;
    float w_power, r_scale;
    uint8_t l_bf, b_bf, ow_bf, is_sig, renorm;
};

__global__ __launch_bounds__(256)
void k_moe_shared_route(const void* __restrict__ logits, const void* __restrict__ bias,
                        const float* __restrict__ row_w, const int32_t* __restrict__ reserved,
                        int32_t* __restrict__ out_ids, void* __restrict__ out_w, MoeRouteMeta m) {
    const int b0 = (int)blockIdx.x * m.B;
    if (b0 >= m.M) return;
    const int blen = b0 + m.B <= m.M ? m.B : m.M - b0, tid = (int)threadIdx.x;
    __shared__ float s_score[kMoeMaxE], s_bonus[kMoeMaxE], s_tmp[kMoeMaxE], s_rw[kMoeMaxB];
    __shared__ float s_red[256], s_bv[256];
    __shared__ int32_t s_bi[256], s_chosen[kMoeMaxK];

    for (int e = tid; e < m.E; e += 256) s_score[e] = s_bonus[e] = 0.0f;
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < blen; ++r) sum += (s_rw[r] = row_w[r]);
        for (int r = 0; r < blen; ++r) s_rw[r] = sum > 0.0f ? s_rw[r] / sum : 1.0f / (float)blen;
    }
    __syncthreads();

    auto row_probs = [&](int64_t row) {
        if (m.is_sig) {
            for (int e = tid; e < m.E; e += 256)
                s_tmp[e] = dev_sigmoid(ld_bf(logits, m.l_bf, row + e) +
                                       (m.is_sig == 2 && bias ? ld_bf(bias, m.b_bf, e) : 0.0f));
        } else {
            const float inv = blk_row_softmax(logits, m.l_bf, row, m.E, tid, s_tmp, s_red);
            for (int e = tid; e < m.E; e += 256) s_tmp[e] *= inv;
        }
        __syncthreads();
    };
    auto pick_topk = [&](const float* arr, int cnt, int32_t* dst, float bonus_val) {
        float pv = INFINITY; int32_t pi = -1;
        for (int k = 0; k < cnt; ++k) {
            if (k == 0 || pi >= 0) {
                float bv = -INFINITY; int32_t bi = -1;
                for (int e = tid; e < m.E; e += 256) {
                    const float v = arr[e];
                    if (isnan(v) || v > pv || (v == pv && (int32_t)e <= pi)) continue;
                    if (bi < 0 || v > bv || (v == bv && (int32_t)e < bi)) { bv = v; bi = (int32_t)e; }
                }
                blk_argmax_tie(s_bv, s_bi, tid, bv, bi, &pv, &pi);
            }
            if (tid == 0) { if (dst) dst[k] = pi; else if (pi >= 0) s_bonus[pi] = bonus_val; }
            __syncthreads();
        }
    };

    for (int r = 0; r < blen; ++r) {
        row_probs((int64_t)(b0 + r) * m.l_rs);
        for (int e = tid; e < m.E; e += 256) s_score[e] += s_tmp[e] * s_rw[r];
        __syncthreads();
    }
    if (bias && m.is_sig != 2) { for (int e = tid; e < m.E; e += 256) s_score[e] += ld_bf(bias, m.b_bf, e); __syncthreads(); }

    if (reserved && m.n_res > 0) {
        for (int p = m.n_res - 1; p >= 0; --p) {
            const int32_t rr = reserved[2 * p], cnt = reserved[2 * p + 1];
            if (rr < 0 || rr >= blen || cnt <= 0) continue;
            row_probs((int64_t)(b0 + rr) * m.l_rs);
            if (bias && m.is_sig != 2) { for (int e = tid; e < m.E; e += 256) s_tmp[e] += ld_bf(bias, m.b_bf, e); __syncthreads(); }
            pick_topk(s_tmp, cnt < m.E ? cnt : m.E, nullptr, 100.0f * (float)(m.n_res - p));
        }
        for (int e = tid; e < m.E; e += 256) s_score[e] += s_bonus[e];
        __syncthreads();
    }
    pick_topk(s_score, m.K, s_chosen, 0.0f);

    for (int r = 0; r < blen; ++r) {
        const int64_t lrow = (int64_t)(b0 + r) * m.l_rs,
                      oi_row = (int64_t)(b0 + r) * m.oi_rs, ow_row = (int64_t)(b0 + r) * m.ow_rs;
        const float sm_inv = m.is_sig ? 0.0f : blk_row_softmax(logits, m.l_bf, lrow, m.E, tid, s_tmp, s_red);
        if (tid == 0) {
            float* wl = s_bonus;
            for (int k = 0; k < m.out_k; ++k) out_ids[oi_row + k] = k < m.K ? s_chosen[k] : -1;
            for (int k = m.K; k < m.out_k; ++k) st_bf(out_w, m.ow_bf, ow_row + k, 0.0f);
            if (m.is_sig && m.renorm) {
                float mx = -INFINITY, sum = 0.0f;
                for (int k = 0; k < m.K; ++k) {
                    const int32_t e = s_chosen[k];
                    mx = fmaxf(mx, wl[k] = e >= 0 ? dev_logsigmoid(ld_bf(logits, m.l_bf, lrow + e)) * m.w_power : -INFINITY);
                }
                for (int k = 0; k < m.K; ++k)
                    sum += (wl[k] = (isfinite(mx) && wl[k] > -INFINITY) ? expf(wl[k] - mx) : 0.0f);
                const float sc = sum > 0.0f ? (m.r_scale / sum) : 0.0f;
                for (int k = 0; k < m.K; ++k) st_bf(out_w, m.ow_bf, ow_row + k, wl[k] * sc);
            } else {
                float wsum = 0.0f;
                for (int k = 0; k < m.K; ++k) {
                    const int32_t e = s_chosen[k];
                    wsum += (wl[k] = e < 0 ? 0.0f : (m.is_sig ? dev_sigmoid(ld_bf(logits, m.l_bf, lrow + e)) : s_tmp[e] * sm_inv));
                }
                const float sc = m.renorm ? (m.r_scale / (wsum > 1e-9f ? wsum : 1e-9f)) : m.r_scale;
                for (int k = 0; k < m.K; ++k) st_bf(out_w, m.ow_bf, ow_row + k, wl[k] * sc);
            }
        }
        __syncthreads();
    }
}

/* ================================================================== 4. gdn_conv_draft */
struct GdnConvMeta {
    int64_t x_rs, w_rs, cs_s0, cs_s1, cs_s2, qs0, qs1, ks0, ks1, vs0, vs1;
    int32_t n_seq, T, n_slots, Hg, H, K, V, cdim, width, state_len;
    uint8_t x_bf, w_bf, b_bf, cs_bf, o_bf;
};
__global__ __launch_bounds__(256)
void k_gdn_conv_draft(const void* __restrict__ x, const void* __restrict__ w,
                      const void* __restrict__ bias, const void* __restrict__ cs,
                      const int32_t* __restrict__ sidx, const int32_t* __restrict__ nacc,
                      const int32_t* __restrict__ cu, void* __restrict__ q,
                      void* __restrict__ k, void* __restrict__ v, GdnConvMeta m) {
    const int64_t nb = (m.cdim + 255) / 256, n = (int64_t)blockIdx.x / nb,
                  c = ((int64_t)blockIdx.x % nb) * 256 + (int64_t)threadIdx.x;
    if (n >= m.n_seq || c >= m.cdim) return;
    const int64_t bos = cu[n], eot = cu[n + 1], slen = eot - bos, slot = sidx ? sidx[n] : n,
                  off = nacc ? (int64_t)nacc[n] - 1 : 0;
    if (bos < 0 || slen <= 0 || eot > m.T || slot < 0 || slot >= m.n_slots ||
        off < 0 || off + m.width - 1 > m.state_len) return;
    const int64_t hk = (int64_t)m.Hg * m.K;
    void* out = c < hk ? q : (c < 2 * hk ? k : v);
    const int64_t os0 = c < hk ? m.qs0 : (c < 2 * hk ? m.ks0 : m.vs0),
                  os1 = c < hk ? m.qs1 : (c < 2 * hk ? m.ks1 : m.vs1),
                  oh  = c < hk ? c / m.K : (c < 2 * hk ? (c - hk) / m.K : (c - 2 * hk) / m.V),
                  od  = c < hk ? c % m.K : (c < 2 * hk ? (c - hk) % m.K : (c - 2 * hk) % m.V),
                  csb = slot * m.cs_s0 + c * m.cs_s1;
    const float bs = bias ? ld_bf(bias, m.b_bf, c) : 0.0f;
    for (int64_t t = 0; t < slen; ++t) {
        float acc = bs;
        for (int64_t j = 0; j < m.width; ++j) {
            const int64_t src = t - (m.width - 1) + j;
            const float xv = src >= 0 ? ld_bf(x, m.x_bf, (bos + src) * m.x_rs + c)
                                      : ld_bf(cs, m.cs_bf, csb + (off + src + m.width - 1) * m.cs_s2);
            acc += xv * ld_bf(w, m.w_bf, c * m.w_rs + j);
        }
        st_bf(out, m.o_bf, (bos + t) * os0 + oh * os1 + od, dev_silu(acc));
    }
}

/* ================================================================== 5. gdn_recurrent_draft */
struct GdnRecMeta {
    int64_t st_s0;
    int32_t q_s0, q_s1, k_s0, k_s1, v_s0, v_s1, a_s0, b_s0, z_s0, z_s1, o_s0, o_s1;
    int32_t oq_s0, osc_s0, st_s1, st_s2, si_s0, si_s1, sw;
    int32_t n_seq, T, n_slots, tmax, Hv, grp, K, V, groups, fstr, mark;
    float scale, l2eps, neps, spthr;
    uint32_t flags;  /* 0..9: bf16 (q,k,v,a,b,al,dt,z,nw,o); 10: sigmoid; 11: anchor */
};
__device__ __forceinline__ uint8_t gdn_fl(uint32_t fl, int b) { return (uint8_t)((fl >> b) & 1u); }
__global__ __launch_bounds__(256)
void k_gdn_recurrent_draft(const void* __restrict__ q, const void* __restrict__ k,
                           const void* __restrict__ v, const void* __restrict__ av,
                           const void* __restrict__ bv, const void* __restrict__ A_log,
                           const void* __restrict__ dt_bias, const float* __restrict__ state,
                           const int32_t* __restrict__ sidx, const int32_t* __restrict__ nacc,
                           const int32_t* __restrict__ cu, const void* __restrict__ z,
                           const void* __restrict__ nw, void* __restrict__ o,
                           uint8_t* __restrict__ oq, float* __restrict__ osc, GdnRecMeta m) {
    const int nh = (int)blockIdx.x;
    if (nh >= m.n_seq * m.Hv) return;
    const int n = nh / m.Hv, h = nh % m.Hv, hk = h / m.grp, bos = cu[n], eot = cu[n + 1], q_len = eot - bos;
    if (bos < 0 || q_len <= 0 || eot > m.T) return;
    const int tid = (int)threadIdx.x, w = tid >> 5, lane = tid & 31,
              na = nacc ? nacc[n] : 1, rd = na > 0 ? na - 1 : 0,
              vb = m.groups * m.K, gb = vb + m.V;
    const bool anchor = gdn_fl(m.flags, 11) != 0;
    if (na < 0 || (anchor && na > m.tmax)) return;

    int64_t slot_in = 0, fb = 0;
    if (anchor) {
        for (int c = 0; c < 6; ++c) {
            const int32_t sc = sidx[(int64_t)n * m.si_s0 + (int64_t)c * m.si_s1];
            if (sc < 0 || sc >= m.n_slots) return;
        }
        fb = (int64_t)sidx[(int64_t)n * m.si_s0 + 4LL * m.si_s1] * m.st_s0 + (int64_t)h * m.st_s1;
        const float fmk = state[fb + m.mark];
        const int mk = (fmk >= 0.5f && fmk <= 3.5f) ? ((int)(fmk + 0.5f) - 1) : 1;
        slot_in = (int64_t)sidx[(int64_t)n * m.si_s0 + (int64_t)(3 - mk) * m.si_s1];
    } else {
        slot_in = sidx ? (int64_t)sidx[(int64_t)n * m.si_s0 + (int64_t)(rd < m.sw ? rd : m.sw - 1) * m.si_s1] : n;
        if (slot_in < 0 || slot_in >= m.n_slots) return;
    }

    float S[16][4];
    const int64_t sb = slot_in * m.st_s0 + (int64_t)h * m.st_s1;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int e = w + r * 8;
        if (e < m.V)
#pragma unroll
            for (int j = 0; j < 4; ++j) S[r][j] = (lane + j * 32 < m.K) ? state[sb + (int64_t)e * m.st_s2 + lane + j * 32] : 0.0f;
    }
    if (anchor) {
        for (int t = 0; t < na; ++t) {
            const int64_t f = fb + (int64_t)t * m.fstr;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int e = w + r * 8;
                if (e >= m.V) continue;
                const int gi = e >> 5;
                const float dec = expf(state[f + gb + 2 * gi]), bt = state[f + gb + 2 * gi + 1], ve = state[f + vb + e];
                float kn[4], sk = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    kn[j] = (lane + j * 32 < m.K) ? state[f + gi * m.K + lane + j * 32] : 0.0f;
                    S[r][j] *= dec; sk += S[r][j] * kn[j];
                }
                const float u = bt * (ve - gen_wave_sum32(sk));
#pragma unroll
                for (int j = 0; j < 4; ++j) S[r][j] += u * kn[j];
            }
        }
    }

    __shared__ float s_q[128], s_k[128], s_o[128], s_red[256];
    const float alog = A_log ? ld_bf(A_log, gdn_fl(m.flags, 5), h) : 0.0f,
                dtb  = dt_bias ? ld_bf(dt_bias, gdn_fl(m.flags, 6), h) : 0.0f;
    for (int t = 0; t < q_len; ++t) {
        const int64_t tok = bos + t;
        const float dec = expf(-expf(alog) * dev_softplus(ld_bf(av, gdn_fl(m.flags, 3), tok * m.a_s0 + h) + dtb, m.spthr)),
                    bt  = dev_sigmoid(ld_bf(bv, gdn_fl(m.flags, 4), tok * m.b_s0 + h));
        const float uq = tid < m.K ? ld_bf(q, gdn_fl(m.flags, 0), tok * m.q_s0 + (int64_t)hk * m.q_s1 + tid) : 0.0f,
                    wk = tid < m.K ? ld_bf(k, gdn_fl(m.flags, 1), tok * m.k_s0 + (int64_t)hk * m.k_s1 + tid) : 0.0f;
        if (tid < 128) { s_q[tid] = uq; s_k[tid] = wk; }
        const float qs = rsqrtf(blk_reduce<128, false>(s_red, tid, uq * uq) + m.l2eps) * m.scale,
                    ks = rsqrtf(blk_reduce<128, false>(s_red, tid, wk * wk) + m.l2eps);
        if (tid < m.K) { s_q[tid] *= qs; s_k[tid] *= ks; }
        __syncthreads();

        float qn[4], kn[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qn[j] = (lane + j * 32 < m.K) ? s_q[lane + j * 32] : 0.0f;
            kn[j] = (lane + j * 32 < m.K) ? s_k[lane + j * 32] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int e = w + r * 8;
            if (e >= m.V) continue;
            float sk = 0.0f, ov = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { S[r][j] *= dec; sk += S[r][j] * kn[j]; }
            const float u = bt * (ld_bf(v, gdn_fl(m.flags, 2), tok * m.v_s0 + (int64_t)h * m.v_s1 + e) - gen_wave_sum32(sk));
#pragma unroll
            for (int j = 0; j < 4; ++j) { S[r][j] += u * kn[j]; ov += S[r][j] * qn[j]; }
            ov = gen_wave_sum32(ov);
            if (lane == 0) s_o[e] = ov;
        }
        __syncthreads();

        const float rsc = rsqrtf(blk_reduce<128, false>(s_red, tid, tid < m.V ? s_o[tid] * s_o[tid] : 0.0f) / (float)m.V + m.neps);
        if (tid < m.V) {
            float val = s_o[tid] * rsc;
            if (nw) val *= ld_bf(nw, gdn_fl(m.flags, 8), tid);
            if (z) {
                const float zz = ld_bf(z, gdn_fl(m.flags, 7), tok * m.z_s0 + (int64_t)h * m.z_s1 + tid);
                val *= gdn_fl(m.flags, 10) ? dev_sigmoid(zz) : dev_silu(zz);
            }
            const int64_t oidx = tok * m.o_s0 + (int64_t)h * m.o_s1 + tid;
            st_bf(o, gdn_fl(m.flags, 9), oidx, val);
            if (oq && osc) s_o[tid] = ld_bf(o, gdn_fl(m.flags, 9), oidx);
        }
        if (oq && osc) {
            __syncthreads();
            const float amax = blk_reduce<128, true>(s_red, tid, tid < m.V ? fabsf(s_o[tid]) : 0.0f),
                        qsc  = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f,
                        inv  = 1.0f / qsc;
            if (tid == 0) osc[tok * m.osc_s0 + h] = qsc;
            if (tid < m.V)
                oq[tok * m.oq_s0 + (int64_t)h * m.V + tid] = (uint8_t)gen_f32_to_e4m3(s_o[tid] * inv);
        }
        __syncthreads();
    }
}

/* ================================================================== 6 & 7. ssd_draft & ssd_update_tree */
struct SsdSoloMeta {
    int64_t ss0;
    int32_t xr, xh, br, bh, cr, ch, dr, dh, os0, os1, ss1, ss2, is0, is1;
    int32_t n_seq, T, H, P, Nst, per_group, slots, width, rec, deepest;
    uint8_t x_bf, o_bf, anchor, verify;
};
__device__ __forceinline__ int64_t ssd_foff(int64_t base, int i, int Nst, int ss2) {
    return base + (int64_t)(i / Nst) * ss2 + (i % Nst);
}
__device__ __forceinline__ void ssd_replay_row(float s[4], const float* state, int64_t fb,
                                               int e, int na, int lane, const SsdSoloMeta& m) {
    const float count = state[fb];
    if (!(count > 0.0f && count <= (float)m.deepest) || count != floorf(count) ||
        na < 1 || na > (int)count) return;
    for (int t = 0; t < na; ++t) {
        const int f = 1 + t * m.rec;
        const float decay = state[ssd_foff(fb, f, m.Nst, m.ss2)],
                    u     = state[ssd_foff(fb, f + 1 + e, m.Nst, m.ss2)];
#pragma unroll
        for (int d = 0; d < 4; ++d)
            if (lane + d * 32 < m.Nst)
                s[d] = fmaf(s[d], decay, u * state[ssd_foff(fb, f + 1 + m.P + lane + d * 32, m.Nst, m.ss2)]);
    }
}

__global__ __launch_bounds__(128)
void k_ssd_draft(const void* __restrict__ x, const void* __restrict__ B,
                 const void* __restrict__ C, const void* __restrict__ dt,
                 const float* __restrict__ alog, const float* __restrict__ dtb,
                 const float* __restrict__ dskip, const float* __restrict__ state, void* __restrict__ out,
                 const int32_t* __restrict__ idx, const int32_t* __restrict__ cu,
                 const int32_t* __restrict__ nacc, const int32_t* __restrict__ init, SsdSoloMeta m) {
    const int pb = (m.P + 3) / 4, gid = (int)blockIdx.x, sh = gid / pb, head = sh % m.H, seq = sh / m.H,
              lane = (int)(threadIdx.x & 31), e = (gid % pb) * 4 + (int)(threadIdx.x >> 5);
    if (seq >= m.n_seq || e >= m.P) return;
    const int begin = cu[seq], end = cu[seq + 1], na = nacc ? nacc[seq] : 1;
    if (begin < 0 || end <= begin || end > m.T || (m.verify && (na < 1 || (!m.anchor && na > m.width)))) return;
    const int read = idx[(int64_t)seq * m.is0 + (int64_t)(m.verify && !m.anchor ? (na - 1) : 0) * m.is1];
    if (read >= m.slots) return;
    if (read < 0) {
        if (lane == 0) for (int t = begin; t < end; ++t) st_bf(out, m.o_bf, (int64_t)t * m.os0 + (int64_t)head * m.os1 + e, 0.0f);
        return;
    }
    const bool warm = !init || init[seq] != 0;
    const int64_t sb = (int64_t)read * m.ss0 + (int64_t)head * m.ss1 + (int64_t)e * m.ss2;
    float s[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) s[d] = (warm && lane + d * 32 < m.Nst) ? state[sb + lane + d * 32] : 0.0f;
    if (m.anchor && m.verify && warm) {
        const int sc = idx[(int64_t)seq * m.is0 + (int64_t)(m.width / 2) * m.is1];
        if (sc >= 0 && sc < m.slots && sc != read)
            ssd_replay_row(s, state, (int64_t)sc * m.ss0 + (int64_t)head * m.ss1, e, na, lane, m);
    }
    const int grp = head / m.per_group;
    const float A = -expf(alog[head]), bias = dtb[head], skip = dskip[head];
    for (int t = begin; t < end; ++t) {
        const float step = dev_softplus(ld_bf(dt, m.x_bf, (int64_t)t * m.dr + (int64_t)head * m.dh) + bias, 20.0f),
                    decay = expf(step * A), xe = ld_bf(x, m.x_bf, (int64_t)t * m.xr + (int64_t)head * m.xh + e), u = step * xe;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int col = lane + d * 32;
            if (col < m.Nst) {
                s[d] = fmaf(s[d], decay, u * ld_bf(B, m.x_bf, (int64_t)t * m.br + (int64_t)grp * m.bh + col));
                acc += s[d] * ld_bf(C, m.x_bf, (int64_t)t * m.cr + (int64_t)grp * m.ch + col);
            }
        }
        const float y = gen_wave_sum32(acc) + skip * xe;
        if (lane == 0) st_bf(out, m.o_bf, (int64_t)t * m.os0 + (int64_t)head * m.os1 + e, y);
    }
}

__device__ __forceinline__ bool ssd_tree_seq_ok(int begin, int end, int na, const SsdSoloMeta& m) {
    const int q_len = end - begin;
    if (begin < 0 || q_len <= 0 || end > m.T || q_len > 64) return false;
    if (!m.verify) return true;
    return (m.anchor ? q_len <= m.deepest : q_len <= m.width) &&
           na >= 1 && (m.anchor ? na <= m.deepest : na <= m.width);
}

__global__ __launch_bounds__(128)
void k_ssd_tree_replay(float* __restrict__ state, const int32_t* __restrict__ idx,
                       const int32_t* __restrict__ cu, const int32_t* __restrict__ nacc,
                       const int32_t* __restrict__ init, SsdSoloMeta m) {
    const int pb = (m.P + 3) / 4, gid = (int)blockIdx.x, sh = gid / pb, head = sh % m.H, seq = sh / m.H,
              lane = (int)(threadIdx.x & 31), e = (gid % pb) * 4 + (int)(threadIdx.x >> 5);
    if (seq >= m.n_seq || e >= m.P) return;
    const int na = nacc ? nacc[seq] : 1;
    if (!ssd_tree_seq_ok(cu[seq], cu[seq + 1], na, m)) return;
    const int anc = idx[(int64_t)seq * m.is0], sc = idx[(int64_t)seq * m.is0 + (int64_t)(m.width / 2) * m.is1];
    if (anc < 0 || anc >= m.slots || sc < 0 || sc >= m.slots || anc == sc) return;
    const int64_t sb = (int64_t)anc * m.ss0 + (int64_t)head * m.ss1 + (int64_t)e * m.ss2;
    const bool warm = !init || init[seq] != 0;
    float s[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) s[d] = (warm && lane + d * 32 < m.Nst) ? state[sb + lane + d * 32] : 0.0f;
    if (warm) ssd_replay_row(s, state, (int64_t)sc * m.ss0 + (int64_t)head * m.ss1, e, na, lane, m);
#pragma unroll
    for (int d = 0; d < 4; ++d) if (lane + d * 32 < m.Nst) state[sb + lane + d * 32] = s[d];
}

__global__ __launch_bounds__(32)
void k_ssd_tree_scan(const void* __restrict__ x, const void* __restrict__ B,
                     const void* __restrict__ C, const void* __restrict__ dt,
                     const float* __restrict__ alog, const float* __restrict__ dtb,
                     const float* __restrict__ dskip, float* __restrict__ state, void* __restrict__ out,
                     const int32_t* __restrict__ idx, const int32_t* __restrict__ cu,
                     const int32_t* __restrict__ nacc, const int32_t* __restrict__ init,
                     const int32_t* __restrict__ par, SsdSoloMeta m) {
    const int gid = (int)blockIdx.x, e = gid % m.P, sh = gid / m.P, head = sh % m.H, seq = sh / m.H,
              lane = (int)(threadIdx.x & 31);
    if (seq >= m.n_seq || e >= m.P) return;
    const int begin = cu[seq], end = cu[seq + 1], q_len = end - begin, na = nacc ? nacc[seq] : 1;
    if (!ssd_tree_seq_ok(begin, end, na, m)) return;
    const int read = idx[(int64_t)seq * m.is0 + (int64_t)(m.verify && !m.anchor ? (na - 1) : 0) * m.is1];
    if (read >= m.slots) return;
    if (read < 0) {
        if (lane == 0) for (int t = begin; t < end; ++t) st_bf(out, m.o_bf, (int64_t)t * m.os0 + (int64_t)head * m.os1 + e, 0.0f);
        return;
    }
    const int sc = m.anchor ? idx[(int64_t)seq * m.is0 + (int64_t)(m.width / 2) * m.is1] : 0;
    if (m.anchor && (sc < 0 || sc >= m.slots || sc == read)) return;

    __shared__ float s_snap[65][128];
    const bool warm = (m.anchor && m.verify) || !init || init[seq] != 0;
    const int64_t sb = (int64_t)read * m.ss0 + (int64_t)head * m.ss1 + (int64_t)e * m.ss2,
                  fb = (int64_t)sc * m.ss0 + (int64_t)head * m.ss1;
#pragma unroll
    for (int d = 0; d < 4; ++d)
        s_snap[0][lane + d * 32] = (warm && lane + d * 32 < m.Nst) ? state[sb + lane + d * 32] : 0.0f;
    const int grp = head / m.per_group;
    const float A = -expf(alog[head]), bias = dtb[head], skip = dskip[head];
    for (int lt = 0; lt < q_len; ++lt) {
        const int t = begin + lt, f = 1 + lt * m.rec, p = dev_tree_parent(par, begin, lt);
        const float step = dev_softplus(ld_bf(dt, m.x_bf, (int64_t)t * m.dr + (int64_t)head * m.dh) + bias, 20.0f),
                    decay = expf(step * A), xe = ld_bf(x, m.x_bf, (int64_t)t * m.xr + (int64_t)head * m.xh + e), u = step * xe;
        if (m.anchor && m.verify && e == 0 && lane == 0) state[ssd_foff(fb, f, m.Nst, m.ss2)] = decay;
        if (m.anchor && m.verify && lane == 0) state[ssd_foff(fb, f + 1 + e, m.Nst, m.ss2)] = u;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int col = lane + d * 32;
            if (col < m.Nst) {
                const float bv = ld_bf(B, m.x_bf, (int64_t)t * m.br + (int64_t)grp * m.bh + col);
                if (m.anchor && m.verify && e == 0) state[ssd_foff(fb, f + 1 + m.P + col, m.Nst, m.ss2)] = bv;
                const float sv = fmaf(s_snap[p + 1][col], decay, u * bv);
                s_snap[lt + 1][col] = sv;
                acc += sv * ld_bf(C, m.x_bf, (int64_t)t * m.cr + (int64_t)grp * m.ch + col);
                if (!m.verify && lt + 1 == q_len) {
                    state[sb + col] = sv;
                } else if (!m.anchor && m.verify) {
                    const int wr = idx[(int64_t)seq * m.is0 + (int64_t)lt * m.is1];
                    if (wr >= 0 && wr < m.slots) state[(int64_t)wr * m.ss0 + (int64_t)head * m.ss1 + (int64_t)e * m.ss2 + col] = sv;
                }
            }
        }
        const float y = gen_wave_sum32(acc) + skip * xe;
        if (lane == 0) st_bf(out, m.o_bf, (int64_t)t * m.os0 + (int64_t)head * m.os1 + e, y);
    }
    if (m.anchor && e == 0 && lane == 0) state[fb] = m.verify ? (float)q_len : 0.0f;
}

/* ================================================================== 8. gdp_update_draft */
struct GdpDraftMeta {
    int64_t q_rs, k_rs, v_rs, a_rs, b_rs, o_rs, st_s0;
    int32_t st_s1, st_s2, si_s0, si_s1;
    int32_t N, T, H, K, V, n, slots, iw, R, tmax;
    float scale, eps, lower;
    uint16_t flags;  /* 0..7: bf16 (q,k,v,a,b,al,dt,o); 8: verify; 9: anchor */
};
__device__ __forceinline__ uint8_t gdp_fl(uint16_t fl, int b) { return (uint8_t)((fl >> b) & 1u); }

__global__ __launch_bounds__(256)
void k_gdp_update_draft(const void* __restrict__ q, const void* __restrict__ k,
                        const void* __restrict__ v, const void* __restrict__ av,
                        const void* __restrict__ bv, const void* __restrict__ A_log,
                        const void* __restrict__ dt_bias, const float* __restrict__ state,
                        const int32_t* __restrict__ sidx, const int32_t* __restrict__ cu,
                        const int32_t* __restrict__ acc, const int32_t* __restrict__ init,
                        void* __restrict__ o, GdpDraftMeta m) {
    const int h = (int)blockIdx.x, s = (int)blockIdx.y;
    if (h >= m.H || s >= m.N) return;
    const int b0 = cu[s], e0 = cu[s + 1], na = acc ? acc[s] : 1;
    if (b0 < 0 || e0 <= b0 || e0 > m.T || na < 1) return;
    const int tid = (int)threadIdx.x, w = tid >> 5, lane = tid & 31;
    const bool verify = gdp_fl(m.flags, 8) != 0, anchor = gdp_fl(m.flags, 9) != 0;
    int anc = -1, fac = -1;
    if (anchor) {
        if (na > m.tmax) return;
        anc = sidx[(int64_t)s * m.si_s0];
        fac = sidx[(int64_t)s * m.si_s0 + 3LL * m.si_s1];
        if (anc >= m.slots || fac >= m.slots) return;
    } else {
        const int rcol = verify ? na - 1 : 0;
        if (rcol < 0 || rcol >= m.iw) return;
        anc = sidx[(int64_t)s * m.si_s0 + (int64_t)rcol * m.si_s1];
        if (anc >= m.slots) return;
    }
    if (anc < 0 || (anchor && fac < 0)) {
        if (tid < m.V)
            for (int t = b0; t < e0; ++t)
                st_bf(o, gdp_fl(m.flags, 7), (int64_t)t * m.o_rs + (int64_t)h * m.V + tid, 0.0f);
        return;
    }

    const bool warm = !init || init[s] != 0;
    const int64_t sb = (int64_t)anc * m.st_s0 + (int64_t)h * m.st_s1;
    float S[16][4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int e = w + r * 8;
        if (e < m.V)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                S[r][c] = (warm && lane + c * 32 < m.K) ? state[sb + (int64_t)e * m.st_s2 + lane + c * 32] : 0.0f;
    }

    __shared__ float s_k[128], s_v[128], s_q[128], s_red[256];
    auto rank1_update = [&](float bt) {
        float kn[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) kn[c] = (lane + c * 32 < m.K) ? s_k[lane + c * 32] : 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int e = w + r * 8;
            if (e >= m.V) continue;
            float pred = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) pred += S[r][c] * kn[c];
            const float u = bt * (s_v[e] - gen_wave_sum32(pred));
#pragma unroll
            for (int c = 0; c < 4; ++c) S[r][c] += u * kn[c];
        }
    };

    if (anchor && warm) {
        const int64_t fb = (int64_t)fac * m.st_s0 + (int64_t)h * m.st_s1;
        auto rec_at = [&](int p) -> float { return state[fb + (int64_t)(p / m.K) * m.st_s2 + (p % m.K)]; };
        for (int i = 0; i < na; ++i) {
            const int base = i * m.R;
            const float alpha = expf(rec_at(base));
#pragma unroll
            for (int r = 0; r < 16; ++r)
                if (w + r * 8 < m.V)
#pragma unroll
                    for (int c = 0; c < 4; ++c) S[r][c] *= alpha;
            for (int j = 0; j < m.n; ++j) {
                const int kb = base + 1 + j * (m.K + m.V + 1);
                if (tid < m.K) s_k[tid] = rec_at(kb + tid);
                if (tid < m.V) s_v[tid] = rec_at(kb + m.K + tid);
                const float bt = rec_at(kb + m.K + m.V);
                __syncthreads();
                rank1_update(bt);
                __syncthreads();
            }
        }
    }

    const float alog = ld_bf(A_log, gdp_fl(m.flags, 5), h),
                dtb  = ld_bf(dt_bias, gdp_fl(m.flags, 6), h),
                neg_ea = -expf(alog);
    for (int t = b0; t < e0; ++t) {
        const float av_t = ld_bf(av, gdp_fl(m.flags, 3), (int64_t)t * m.a_rs + h);
        const float alpha = expf(fmaxf(neg_ea * dev_softplus(av_t + dtb, 20.0f), m.lower));
#pragma unroll
        for (int r = 0; r < 16; ++r)
            if (w + r * 8 < m.V)
#pragma unroll
                for (int c = 0; c < 4; ++c) S[r][c] *= alpha;
        for (int j = 0; j < m.n; ++j) {
            const float rk = tid < m.K ? ld_bf(k, gdp_fl(m.flags, 1), (int64_t)t * m.k_rs + (int64_t)(h * m.n + j) * m.K + tid) : 0.0f;
            const float kr = rsqrtf(blk_reduce<128, false>(s_red, tid, rk * rk) + m.eps);
            if (tid < m.K) s_k[tid] = rk * kr;
            if (tid < m.V) s_v[tid] = ld_bf(v, gdp_fl(m.flags, 2), (int64_t)t * m.v_rs + (int64_t)(h * m.n + j) * m.V + tid);
            const float bt = dev_sigmoid(ld_bf(bv, gdp_fl(m.flags, 4), (int64_t)t * m.b_rs + (int64_t)h * m.n + j));
            __syncthreads();
            rank1_update(bt);
            __syncthreads();
        }
        const float rq = tid < m.K ? ld_bf(q, gdp_fl(m.flags, 0), (int64_t)t * m.q_rs + (int64_t)h * m.K + tid) : 0.0f;
        const float qr = m.scale * rsqrtf(blk_reduce<128, false>(s_red, tid, rq * rq) + m.eps);
        if (tid < m.K) s_q[tid] = rq * qr;
        __syncthreads();
        float qn[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) qn[c] = (lane + c * 32 < m.K) ? s_q[lane + c * 32] : 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int e = w + r * 8;
            if (e >= m.V) continue;
            float acc_o = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) acc_o += S[r][c] * qn[c];
            const float ov = gen_wave_sum32(acc_o);
            if (lane == 0) st_bf(o, gdp_fl(m.flags, 7), (int64_t)t * m.o_rs + (int64_t)h * m.V + e, ov);
        }
        __syncthreads();
    }
}

/* ================================================================== 9 & 10. ple_conv_bias_draft / tree */
struct PleConvMeta {
    int64_t cs_s0;
    int32_t x_rs, w_rs, cs_s1, cs_s2, state_len, r_rs, y_rs, n_seq, T, n_slots, n, wid, dil;
    uint8_t x_bf, w_bf, cs_bf, r_bf, b_bf, y_bf, read_only;
};
__global__ __launch_bounds__(256)
void k_ple_conv_solospec(const void* __restrict__ x, const void* __restrict__ w,
                         void* __restrict__ cs, const int32_t* __restrict__ cu,
                         const void* __restrict__ resid, const int32_t* __restrict__ sidx,
                         const int32_t* __restrict__ hini, const int32_t* __restrict__ nacc,
                         const void* __restrict__ bias, const int32_t* __restrict__ par,
                         void* __restrict__ y, PleConvMeta m) {
    const int nb = (m.n + 255) / 256, s = (int)blockIdx.x / nb, c = ((int)blockIdx.x % nb) * 256 + (int)threadIdx.x;
    if (s >= m.n_seq || c >= m.n) return;
    const int bos = cu[s], eot = cu[s + 1], slen = eot - bos, slot = sidx ? sidx[s] : s,
              off = nacc ? nacc[s] - 1 : 0, hl = (m.wid - 1) * m.dil;
    if (bos < 0 || slen <= 0 || eot > m.T || slot < 0 || slot >= m.n_slots ||
        off < 0 || off + hl > m.state_len) return;
    const bool warm = !hini || hini[s] != 0;
    const int64_t base = (int64_t)slot * m.cs_s0 + (int64_t)c * m.cs_s1;
    const float bc = bias ? ld_bf(bias, m.b_bf, c) : 0.0f;
    auto ld_h = [&](int i) { return (warm && cs) ? ld_bf(cs, m.cs_bf, base + (int64_t)(off + i) * m.cs_s2) : 0.0f; };
    for (int t = 0; t < slen; ++t) {
        float acc = bc;
        if (par) {
            int anc = t, used = 0;
            for (int lag = 0; lag <= hl; ++lag) {
                const float v = anc >= 0 ? (ld_bf(x, m.x_bf, (int64_t)(bos + anc) * m.x_rs + c)) : ld_h(hl - 1 - used++);
                if (anc >= 0) anc = dev_tree_parent(par, bos, anc);
                if (lag % m.dil == 0) acc += v * ld_bf(w, m.w_bf, (int64_t)c * m.w_rs + (m.wid - 1 - lag / m.dil));
            }
        } else {
            for (int j = 0; j < m.wid; ++j) {
                const int src = t - hl + j * m.dil;
                acc += (src >= 0 ? ld_bf(x, m.x_bf, (int64_t)(bos + src) * m.x_rs + c) : ld_h(src + hl)) *
                       ld_bf(w, m.w_bf, (int64_t)c * m.w_rs + j);
            }
        }
        st_bf(y, m.y_bf, (int64_t)(bos + t) * m.y_rs + c,
              (resid ? ld_bf(resid, m.r_bf, (int64_t)(bos + t) * m.r_rs + c) : 0.0f) + dev_silu(acc));
    }
    if (m.read_only || !cs || hl == 0) return;
    if (nacc) {
        for (int i = 0; i + 1 < hl; ++i) st_bf(cs, m.cs_bf, base + (int64_t)i * m.cs_s2, ld_h(i + 1));
        for (int t = 0; t < slen && hl - 1 + t < m.state_len; ++t)
            st_bf(cs, m.cs_bf, base + (int64_t)(hl - 1 + t) * m.cs_s2, ld_bf(x, m.x_bf, (int64_t)(bos + t) * m.x_rs + c));
    } else {
        for (int i = 0; i < hl; ++i) {
            const int src = slen - hl + i;
            st_bf(cs, m.cs_bf, base + (int64_t)i * m.cs_s2,
                  src >= 0 ? ld_bf(x, m.x_bf, (int64_t)(bos + src) * m.x_rs + c) : ld_h(src + hl));
        }
    }
}

/* ================================================================== Universal Paged Attention Fallback */
struct AttnSoloMeta {
    int64_t kv_sb, kv_sh;
    int32_t q_rs, q_hs, kv_so, bt_rs, max_blocks, num_blocks, o_rs, o_hs;
    int32_t n_seq, rows, q_len_fixed, q_heads, kv_heads, gqa, head_dim, block_size, window;
    float scale;
    uint8_t q_bf, o_bf, kv_dt, causal;
};
__global__ __launch_bounds__(128)
void k_attn_paged_fallback(const void* __restrict__ q, const void* __restrict__ kv,
                           const int32_t* __restrict__ bt, const int32_t* __restrict__ su,
                           const float* __restrict__ kdes, const float* __restrict__ vdes,
                           const int32_t* __restrict__ cus, const int32_t* __restrict__ tpar,
                           void* __restrict__ out, AttnSoloMeta m) {
    const int unit = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if (unit >= m.rows * m.q_heads) return;
    const int lane = (int)(threadIdx.x & 31), tok = unit / m.q_heads, h = unit % m.q_heads, kh = h / m.gqa;
    int s = 0, qlen = m.q_len_fixed, bos = 0, qi = 0;
    if (cus) {
        while (s + 1 < m.n_seq && cus[s + 1] <= tok) ++s;
        bos = cus[s]; qlen = cus[s + 1] - bos; qi = tok - bos;
    } else { s = tok / m.q_len_fixed; bos = s * m.q_len_fixed; qi = tok - bos; }
    if (bos < 0 || qlen <= 0 || bos + qlen > m.rows || qi < 0 || qi >= qlen) return;
    const int ctx = su[s], base = ctx - qlen, pos = base + qi;

    bool tree = false; uint64_t tmask = 0; int tdep = 0;
    if (tpar && tpar[tok] != -2) {
        tree = true;
        if (qi < 64) tmask = 1ull << qi;
        for (int at = qi, pj = tpar[tok]; pj >= 0 && pj < at; ++tdep, at = pj, pj = tpar[bos + pj])
            if (pj < 64) tmask |= 1ull << pj;
    }
    const int64_t jcap = (int64_t)m.max_blocks * m.block_size;
    const int wpos = tree ? (base + tdep) : pos,
              jend = ctx > 0 ? (int)((int64_t)ctx < jcap ? (int64_t)ctx : jcap) : 0;
    const bool is_i8 = m.kv_dt == RAD_I8;
    const float kds = is_i8 || !kdes ? 1.0f : kdes[s * m.kv_heads + kh],
                vds = is_i8 || !vdes ? 1.0f : vdes[s * m.kv_heads + kh];
    float qf[16], acc[16];
    const int64_t qb = (int64_t)tok * m.q_rs + (int64_t)h * m.q_hs;
#pragma unroll
    for (int r = 0; r < 16; ++r) { qf[r] = lane + r * 32 < m.head_dim ? ld_bf(q, m.q_bf, qb + lane + r * 32) : 0.0f; acc[r] = 0.0f; }

    float mx = -INFINITY, lsum = 0.0f;
    const uint8_t* kv_bytes = (const uint8_t*)kv;
    for (int j = 0; j < jend; ++j) {
        if (m.causal && j > pos) continue;
        if (tree && j >= base) {
            const int d = j - base;
            bool ok = false;
            if (d < 64) {
                ok = ((tmask >> d) & 1ull) != 0;
            } else {
                for (int at = qi; at >= d; at = tpar[bos + at]) {
                    if (at == d) { ok = true; break; }
                    if (tpar[bos + at] < 0 || tpar[bos + at] >= at) break;
                }
            }
            if (!ok) continue;
        }
        if (m.window > 0 && (wpos - j >= m.window || (!m.causal && wpos - j <= -m.window))) continue;
        const int32_t blk = bt[(int64_t)s * m.bt_rs + j / m.block_size];
        if (blk < 0 || blk >= m.num_blocks) continue;
        const int64_t kb = (int64_t)blk * m.kv_sb + (int64_t)kh * m.kv_sh + (int64_t)(j % m.block_size) * m.kv_so;
        float km = kds, vm = vds;
        if (is_i8) {
            uint16_t hk = 0, hv = 0;
            memcpy(&hk, kv_bytes + kb + 2 * m.head_dim, 2); memcpy(&hv, kv_bytes + kb + 2 * m.head_dim + 2, 2);
            km = gen_f16_to_f32(hk); vm = gen_f16_to_f32(hv);
        }
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r)
            if (lane + r * 32 < m.head_dim) dot += qf[r] * (ld_f(kv, m.kv_dt, kb + lane + r * 32) * km);
        const float sj = gen_wave_sum32(dot) * m.scale, nmx = fmaxf(mx, sj),
                    alpha = (mx > -INFINITY && isfinite(nmx)) ? expf(mx - nmx) : 0.0f,
                    w = isfinite(nmx) ? expf(sj - nmx) : 0.0f;
        lsum = lsum * alpha + w;
#pragma unroll
        for (int r = 0; r < 16; ++r)
            if (lane + r * 32 < m.head_dim)
                acc[r] = acc[r] * alpha + w * (ld_f(kv, m.kv_dt, kb + m.head_dim + lane + r * 32) * vm);
        mx = nmx;
    }
    const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
    const int64_t ob = (int64_t)tok * m.o_rs + (int64_t)h * m.o_hs;
#pragma unroll
    for (int r = 0; r < 16; ++r)
        if (lane + r * 32 < m.head_dim) st_bf(out, m.o_bf, ob + lane + r * 32, acc[r] * inv);
}

/* ================================================================== Host Launcher Helpers */
template <typename... Ts> static inline bool all_nn(Ts... ts) { return ((ts != nullptr) && ...); }
template <typename... Ts> static inline bool all_bf(Ts... ts) { return ((!ts || ts->dtype == RAD_BF16 || ts->dtype == RAD_F32) && ...); }
template <typename... Ts> static inline bool all_dt(uint32_t dt, Ts... ts) { return ((!ts || ts->dtype == dt) && ...); }
static inline uint8_t bf_fl(const RadTensor* t) { return t && t->dtype == RAD_BF16 ? 1u : 0u; }
template <typename T> static inline T* ptr_of(const RadTensor* t) { return t ? (T*)t->data : nullptr; }
static inline long long solo_rows_pitch(const RadTensor* t, int64_t cols, long long* rows) {
    if (!t || (t->rank == 1 && !gen_contig(t))) return -1;
    return gen_rows_pitch(t, cols, rows);
}
static inline bool headed3_strides(const RadTensor* t, int64_t T, int64_t H, int64_t D,
                                   int64_t* s0, int64_t* s1) {
    if (!t || t->rank < 1 || t->stride[t->rank - 1] != 1) return false;
    if (t->rank >= 3) {
        if (t->shape[t->rank - 2] != H || t->shape[t->rank - 1] != D) return false;
        int64_t s_t = t->stride[t->rank - 3];
        if (t->shape[t->rank - 3] == 1)
            for (int i = (int)t->rank - 4; i >= 0; --i)
                if (t->shape[i] != 1) { s_t = t->stride[i]; break; }
        int64_t outer = 1, acc = s_t;
        for (int i = (int)t->rank - 3; i >= 0; --i) {
            if (t->shape[i] <= 0) return false;
            if (t->shape[i] != 1 && t->stride[i] != acc) return false;
            outer *= t->shape[i];
            acc *= t->shape[i];
        }
        if (outer < T || s_t < 0 || t->stride[t->rank - 2] < 0) return false;
        *s0 = s_t; *s1 = t->stride[t->rank - 2];
        return true;
    }
    long long Mt = 0;
    const long long rs = solo_rows_pitch(t, H * D, &Mt);
    if (rs < 0 || Mt < T) return false;
    *s0 = rs; *s1 = D;
    return true;
}
static inline void cs_strides(const RadTensor* cs, int64_t ch, int64_t sl, int64_t* s0, int64_t* s1, int64_t* s2) {
    *s0 = cs->rank >= 3 ? cs->stride[cs->rank - 3] : ch * sl;
    *s1 = cs->rank >= 3 ? cs->stride[cs->rank - 2] : sl;
    *s2 = cs->rank >= 3 ? cs->stride[cs->rank - 1] : 1;
}

}  /* namespace */

/* ================================================================== C ABI Launchers */
extern "C" int gen_rad_solospec_carry_reduce(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return GEN_NO(RAD_E_INVAL);
    const RadTensor *emb = gen_opt(a, 0), *wts = gen_opt(a, 1), *out = gen_opt(a, 2);
    if (!all_nn(emb, wts, out)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(emb, out) || !all_dt(RAD_F32, wts)) return GEN_NO(RAD_E_DTYPE);
    const int64_t E = gen_geti_or(a, "n_embd", out->rank >= 2 ? out->shape[out->rank - 1] : 0),
                  K = gen_geti_or(a, "carry_k", wts->rank >= 2 ? wts->shape[wts->rank - 1] : 0),
                  Mp = gen_geti_or(a, "M", 0);
    long long Mw = 0, Mo = 0, Me = 0;
    const long long w_rs = solo_rows_pitch(wts, K, &Mw), o_rs = solo_rows_pitch(out, E, &Mo), e_rs = solo_rows_pitch(emb, E, &Me);
    const int64_t M = Mw < Mo ? Mw : Mo, col_blks = (E + 255) / 256;
    if (Mp < 0 || (Mp > 0 && M > Mp) || E <= 0 || K <= 0 || w_rs < 0 || o_rs < 0 || e_rs < 0 ||
        M <= 0 || Me < M * K || col_blks > 65535) return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(stream, k_solospec_carry_reduce, dim3((unsigned)M, (unsigned)col_blks), dim3(256), 0,
                    emb->data, bf_fl(emb), (int64_t)e_rs, (const float*)wts->data, (int64_t)w_rs,
                    out->data, bf_fl(out), (int64_t)o_rs, M, E, K);
}

extern "C" int gen_rad_solospec_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return GEN_NO(RAD_E_INVAL);
    const RadTensor *lg = gen_opt(a, 0), *ids = gen_opt(a, 1), *vals = gen_opt(a, 2), *lse = gen_opt(a, 3);
    if (!all_nn(lg, ids, vals, lse)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(lg) || !all_dt(RAD_I32, ids) || !all_dt(RAD_F32, vals, lse)) return GEN_NO(RAD_E_DTYPE);
    const int64_t V = gen_geti_or(a, "n_vocab", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0),
                  K = gen_geti_or(a, "k", ids->rank >= 2 ? ids->shape[ids->rank - 1] : 0),
                  voff = gen_geti_or(a, "vocab_off", 0), mid = gen_geti_or(a, "mask_id", -1), Mp = gen_geti_or(a, "M", 0);
    long long Mt = 0, Mi = 0, Mv = 0;
    const long long l_rs = solo_rows_pitch(lg, V, &Mt), i_rs = solo_rows_pitch(ids, K, &Mi), v_rs = solo_rows_pitch(vals, K, &Mv);
    if (Mp < 0 || (Mp > 0 && Mt > Mp) || V <= 0 || K <= 0 || K > 64 || voff < 0 ||
        voff > (int64_t)INT32_MAX - V || l_rs < 0 || i_rs < 0 || v_rs < 0 ||
        Mt <= 0 || Mi < Mt || Mv < Mt || gen_numel(lse) < Mt || !gen_contig(lse))
        return GEN_NO(RAD_E_SHAPE);
    const int64_t mask_col = (mid >= voff && mid < voff + V) ? (mid - voff) : -1;
    return GEN_EMIT(stream, k_solospec_topk, dim3((unsigned)Mt), dim3(256), 0,
                    lg->data, bf_fl(lg), (int64_t)l_rs, (int32_t*)ids->data, (int64_t)i_rs,
                    (float*)vals->data, (int64_t)v_rs, (float*)lse->data, (int64_t)Mt, V, K, voff, mask_col);
}

extern "C" int gen_rad_moe_shared_route(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return GEN_NO(RAD_E_INVAL);
    const RadTensor *lg = gen_opt(a, 0), *bias = gen_opt(a, 1), *rw = gen_opt(a, 2),
                    *res = gen_opt(a, 3), *oids = gen_opt(a, 4), *ow = gen_opt(a, 5);
    if (!all_nn(lg, rw, oids, ow)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(lg, ow, bias) || !all_dt(RAD_F32, rw) || !all_dt(RAD_I32, oids, res)) return GEN_NO(RAD_E_DTYPE);
    const char* ms = gen_gets(a, "mode");
    const int is_sig = (ms && !strcmp(ms, "sigmoid")) ? 1 : ((ms && !strcmp(ms, "sigmoid_logit")) ? 2 : 0);
    if (!is_sig && ms && strcmp(ms, "softmax")) return GEN_NO(RAD_E_INVAL);
    const int64_t E = gen_geti_or(a, "n_expert", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0),
                  K = gen_geti_or(a, "top_k", 0), B = gen_geti_or(a, "draft_block", 0),
                  pr = gen_geti_or(a, "n_reserved", 0), n_res = res ? (pr > 0 ? pr : gen_numel(res) / 2) : pr,
                  out_k = oids->rank >= 2 ? oids->shape[oids->rank - 1] : K,
                  Mp = gen_geti_or(a, "M", 0);
    long long Mt = 0, Mi = 0, Mw = 0;
    const long long l_rs = solo_rows_pitch(lg, E, &Mt), oi_rs = solo_rows_pitch(oids, out_k, &Mi), ow_rs = solo_rows_pitch(ow, out_k, &Mw);
    if (Mp < 0 || (Mp > 0 && Mt > Mp) || E <= 0 || E > kMoeMaxE || K <= 0 || K > E || K > kMoeMaxK ||
        out_k < K || (ow->rank >= 2 && ow->shape[ow->rank - 1] != out_k) ||
        B <= 0 || B > kMoeMaxB || n_res < 0 || n_res > INT32_MAX / 2 ||
        l_rs < 0 || oi_rs < 0 || ow_rs < 0 || Mt <= 0 || Mi < Mt || Mw < Mt ||
        gen_numel(rw) < (B < Mt ? B : Mt) || !gen_contig(rw) ||
        (bias && (gen_numel(bias) < E || !gen_contig(bias))) ||
        (res && (gen_numel(res) < 2 * n_res || !gen_contig(res))))
        return GEN_NO(RAD_E_SHAPE);
    const MoeRouteMeta m{ (int32_t)l_rs, (int32_t)oi_rs, (int32_t)ow_rs, (int32_t)Mt, (int32_t)E, (int32_t)K,
                          (int32_t)out_k, (int32_t)B, (int32_t)n_res,
                          (float)gen_getf(a, "weight_power", 1.0), (float)gen_getf(a, "routed_scale", 1.0),
                          bf_fl(lg), bf_fl(bias), bf_fl(ow), (uint8_t)is_sig, (uint8_t)(gen_geti_or(a, "renorm", 1) != 0) };
    return GEN_EMIT(stream, k_moe_shared_route, dim3((unsigned)((Mt + B - 1) / B)), dim3(256), 0,
                    lg->data, ptr_of<const void>(bias), (const float*)rw->data,
                    ptr_of<const int32_t>(res), (int32_t*)oids->data, ow->data, m);
}

extern "C" int gen_rad_gdn_conv_draft(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 10) return GEN_NO(RAD_E_INVAL);
    const RadTensor *x = gen_opt(a, 0), *w = gen_opt(a, 1), *bias = gen_opt(a, 2), *cs = gen_opt(a, 3),
                    *si = gen_opt(a, 4), *na = gen_opt(a, 5), *cu = gen_opt(a, 6),
                    *q = gen_opt(a, 7), *k = gen_opt(a, 8), *v = gen_opt(a, 9);
    if (!all_nn(x, w, cs, cu, q, k, v)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(x, w, cs, q, bias) || q->dtype != k->dtype || q->dtype != v->dtype || !all_dt(RAD_I32, cu, si, na))
        return GEN_NO(RAD_E_DTYPE);
    const int64_t K = gen_geti_or(a, "head_k", 0), V = gen_geti_or(a, "head_v", 0),
                  wid = gen_geti_or(a, "conv_width", 0), n_seq = gen_numel(cu) - 1,
                  Hk_p = gen_geti_or(a, "n_head_k", 0), Hv_p = gen_geti_or(a, "n_head_v", 0),
                  H  = Hv_p > 0 ? Hv_p : (v->rank >= 3 ? v->shape[v->rank - 2] : (v->rank == 2 && V > 0 ? v->shape[1] / V : 0)),
                  Hg = Hk_p > 0 ? Hk_p : (q->rank >= 3 ? q->shape[q->rank - 2] : (q->rank == 2 && K > 0 ? q->shape[1] / K : 0)),
                  T  = (H > 0 && V > 0) ? gen_numel(v) / (H * V) : 0;
    if (K <= 0 || V <= 0 || wid <= 0 || wid > 16 || n_seq <= 0 || T <= 0 || Hg <= 0 || H <= 0 || H % Hg ||
        !gen_contig(cu) || (si && (gen_numel(si) < n_seq || !gen_contig(si))) ||
        (na && (gen_numel(na) < n_seq || !gen_contig(na))))
        return GEN_NO(RAD_E_SHAPE);
    const int64_t cdim = 2 * Hg * K + H * V, sl = cs->rank >= 3 ? cs->shape[cs->rank - 1] : (wid > 1 ? wid - 1 : 1),
                  n_slots = cs->rank >= 3 ? cs->shape[cs->rank - 3] : (cdim * sl > 0 ? gen_numel(cs) / (cdim * sl) : 0),
                  x_w = x->rank >= 2 ? x->shape[x->rank - 1] : cdim;
    long long Mx = 0, Mw = 0;
    const long long x_rs = x_w >= cdim ? solo_rows_pitch(x, x_w, &Mx) : -1,
                    w_rs = solo_rows_pitch(w, wid, &Mw);
    int64_t cs0, cs1, cs2, qs0, qs1, ks0, ks1, vs0, vs1;
    if (x_rs < 0 || w_rs < 0 || Mx < T || Mw < cdim || n_slots <= 0 ||
        (wid > 1 && sl < wid - 1) || (cs->rank < 3 && !gen_contig(cs)) ||
        (cs->rank >= 3 && cs->shape[cs->rank - 2] < cdim) ||
        (bias && (gen_numel(bias) < cdim || !gen_contig(bias))) ||
        !headed3_strides(q, T, Hg, K, &qs0, &qs1) || !headed3_strides(k, T, Hg, K, &ks0, &ks1) ||
        !headed3_strides(v, T, H, V, &vs0, &vs1))
        return GEN_NO(RAD_E_SHAPE);
    cs_strides(cs, cdim, sl, &cs0, &cs1, &cs2);
    const GdnConvMeta m{ (int64_t)x_rs, (int64_t)w_rs,
                         cs0, cs1, cs2, qs0, qs1, ks0, ks1, vs0, vs1,
                         (int32_t)n_seq, (int32_t)T, (int32_t)n_slots, (int32_t)Hg, (int32_t)H, (int32_t)K, (int32_t)V, (int32_t)cdim,
                         (int32_t)wid, (int32_t)sl, bf_fl(x), bf_fl(w), bf_fl(bias), bf_fl(cs), bf_fl(q) };
    return GEN_EMIT(stream, k_gdn_conv_draft, dim3((unsigned)(n_seq * ((cdim + 255) / 256))), dim3(256), 0,
                    x->data, w->data, ptr_of<const void>(bias), cs->data,
                    ptr_of<const int32_t>(si), ptr_of<const int32_t>(na), (const int32_t*)cu->data,
                    q->data, k->data, v->data, m);
}

extern "C" int gen_rad_gdn_recurrent_draft(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 14) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *v = gen_opt(a, 2), *av = gen_opt(a, 3),
                    *bv = gen_opt(a, 4), *al = gen_opt(a, 5), *dt = gen_opt(a, 6), *st = gen_opt(a, 7),
                    *si = gen_opt(a, 8), *na = gen_opt(a, 9), *cu = gen_opt(a, 10), *z = gen_opt(a, 11),
                    *nw = gen_opt(a, 12), *o = gen_opt(a, 13), *oq = gen_opt(a, 14), *osc = gen_opt(a, 15);
    if (!all_nn(q, k, v, av, bv, st, cu, o) || ((oq != nullptr) != (osc != nullptr))) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(q, k, v, av, bv, o, al, dt, z, nw) || !all_dt(RAD_F32, st, osc) ||
        !all_dt(RAD_I32, cu, si, na) || !all_dt(RAD_F8E4M3, oq)) return GEN_NO(RAD_E_DTYPE);
    const char* sf = gen_gets(a, "state_form");
    const int anc = (sf && !strcmp(sf, "anchor")) ? 1 : 0, nact = gen_act_code(a, "act", nullptr, 0);
    if (!anc && sf && strcmp(sf, "per_candidate")) return GEN_NO(RAD_E_UNSUPPORTED);
    if (nact != 0 && nact != 1) return GEN_NO(RAD_E_INVAL);
    const int64_t K = gen_geti_or(a, "head_k", 0), V = gen_geti_or(a, "head_v", 0),
                  Hv = gen_geti_or(a, "n_head_v", v->rank >= 3 ? v->shape[v->rank - 2] : 0),
                  Tk = (Hv > 0 && V > 0) ? gen_numel(v) / (Hv * V) : 0,
                  Hg = (Tk > 0 && K > 0) ? gen_numel(q) / (Tk * K) : 0,
                  n_seq = gen_numel(cu) - 1;
    const int64_t n_slots = st->rank == 4 ? st->shape[0] : (Hv * V * K > 0 ? gen_numel(st) / (Hv * V * K) : 0),
                  tmax = rad_gdn_anchor_tmax(K, V);
    int64_t sw = 1, si_s0 = 1, si_s1 = 1;
    if (si) {
        if (si->rank == 1) {
            if (!gen_contig(si) || n_seq <= 0 || gen_numel(si) < n_seq) return GEN_NO(RAD_E_SHAPE);
            sw = gen_numel(si) / n_seq; si_s0 = sw; si_s1 = 1;
        } else if (si->rank == 2) {
            if (si->shape[0] < n_seq || si->shape[1] < 1) return GEN_NO(RAD_E_SHAPE);
            sw = si->shape[1]; si_s0 = si->stride[0]; si_s1 = si->stride[1];
        } else return GEN_NO(RAD_E_SHAPE);
    }
    long long Mav = 0, Mbv = 0, Moq = 0, Mosc = 0;
    const long long av_rs  = solo_rows_pitch(av, Hv, &Mav), bv_rs = solo_rows_pitch(bv, Hv, &Mbv);
    const long long oq_rs  = (oq && osc) ? solo_rows_pitch(oq, Hv * V, &Moq) : 0;
    const long long osc_rs = (oq && osc) ? solo_rows_pitch(osc, Hv, &Mosc) : 0;
    int64_t qs0, qs1, ks0, ks1, vs0, vs1, os0, os1, zs0 = 0, zs1 = 0;
    if (K <= 0 || K > 128 || V <= 0 || V > 128 || Hv <= 0 || Tk <= 0 || Hg <= 0 || Hv % Hg || n_seq <= 0 ||
        n_slots <= 0 || !gen_contig(cu) || av_rs < 0 || bv_rs < 0 || Mav < Tk || Mbv < Tk ||
        !headed3_strides(q, Tk, Hg, K, &qs0, &qs1) || !headed3_strides(k, Tk, Hg, K, &ks0, &ks1) ||
        !headed3_strides(v, Tk, Hv, V, &vs0, &vs1) || !headed3_strides(o, Tk, Hv, V, &os0, &os1) ||
        (z && !headed3_strides(z, Tk, Hv, V, &zs0, &zs1)) ||
        (na && (gen_numel(na) < n_seq || !gen_contig(na))) ||
        (al && (gen_numel(al) < Hv || !gen_contig(al))) || (dt && (gen_numel(dt) < Hv || !gen_contig(dt))) ||
        (nw && (gen_numel(nw) < V || !gen_contig(nw))) ||
        (st->rank == 4 ? (st->shape[1] < Hv || st->shape[2] != V || st->shape[3] != K || st->stride[3] != 1)
                       : (st->rank > 4 || !gen_contig(st))) ||
        (anc && (!si || sw < 6 || st->rank != 4 || st->stride[2] != K || tmax < 1)) ||
        (oq && osc && (oq_rs < 0 || osc_rs < 0 || Moq < Tk || Mosc < Tk)))
        return GEN_NO(RAD_E_SHAPE);
    const GdnRecMeta m{
        st->rank == 4 ? st->stride[0] : Hv * V * K,
        (int32_t)qs0, (int32_t)qs1, (int32_t)ks0, (int32_t)ks1, (int32_t)vs0, (int32_t)vs1,
        (int32_t)av_rs, (int32_t)bv_rs, (int32_t)zs0, (int32_t)zs1,
        (int32_t)os0, (int32_t)os1, (int32_t)oq_rs, (int32_t)osc_rs,
        (int32_t)(st->rank == 4 ? st->stride[1] : V * K), (int32_t)(st->rank == 4 ? st->stride[2] : K),
        (int32_t)si_s0, (int32_t)si_s1,
        (int32_t)sw, (int32_t)n_seq, (int32_t)Tk, (int32_t)n_slots, (int32_t)tmax,
        (int32_t)Hv, (int32_t)(Hv / Hg), (int32_t)K, (int32_t)V,
        (int32_t)rad_gdn_anchor_groups(V), (int32_t)rad_gdn_anchor_fstr(K, V), (int32_t)rad_gdn_anchor_mark(K, V),
        (float)gen_getf(a, "scale", 1.0), (float)gen_getf(a, "l2_eps", 1e-6),
        (float)gen_getf(a, "eps", 1e-6), (float)gen_getf(a, "softplus_thr", 20.0),
        ((uint32_t)bf_fl(q) << 0) | ((uint32_t)bf_fl(k) << 1) | ((uint32_t)bf_fl(v) << 2) |
        ((uint32_t)bf_fl(av) << 3) | ((uint32_t)bf_fl(bv) << 4) | ((uint32_t)bf_fl(al) << 5) |
        ((uint32_t)bf_fl(dt) << 6) | ((uint32_t)bf_fl(z) << 7) | ((uint32_t)bf_fl(nw) << 8) |
        ((uint32_t)bf_fl(o) << 9) | ((uint32_t)(nact == 1) << 10) | ((uint32_t)anc << 11)
    };
    return GEN_EMIT(stream, k_gdn_recurrent_draft, dim3((unsigned)(n_seq * Hv)), dim3(256), 0,
                    q->data, k->data, v->data, av->data, bv->data,
                    ptr_of<const void>(al), ptr_of<const void>(dt), (const float*)st->data,
                    ptr_of<const int32_t>(si), ptr_of<const int32_t>(na), (const int32_t*)cu->data,
                    ptr_of<const void>(z), ptr_of<const void>(nw), o->data,
                    (oq && osc) ? (uint8_t*)oq->data : nullptr, (oq && osc) ? (float*)osc->data : nullptr, m);
}

static bool ssd_headed(const RadTensor* t, int64_t T, int64_t H, int64_t W) {
    if (t->rank == 3) return t->shape[0] == T && t->shape[1] == H && t->shape[2] == W && t->stride[2] == 1;
    if (t->rank == 2) return t->shape[0] == T && t->shape[1] == H * W && t->stride[1] == 1;
    return false;
}
static int parse_ssd_solo(const RadArgs* a, int out_idx, int read_only, SsdSoloMeta* m) {
    const RadTensor *x = gen_opt(a, 0), *B = gen_opt(a, 1), *C = gen_opt(a, 2), *dt = gen_opt(a, 3),
                    *al = gen_opt(a, 4), *dtb = gen_opt(a, 5), *ds = gen_opt(a, 6), *st = gen_opt(a, 7),
                    *idx = gen_opt(a, 8), *cu = gen_opt(a, 9), *na = gen_opt(a, 10), *in = gen_opt(a, 11),
                    *out = gen_opt(a, out_idx);
    if (!all_nn(x, B, C, dt, al, dtb, ds, st, idx, cu, out)) return RAD_E_INVAL;
    if (!all_bf(x, out) || x->dtype != B->dtype || x->dtype != C->dtype || x->dtype != dt->dtype ||
        !all_dt(RAD_F32, al, dtb, ds, st) || !all_dt(RAD_I32, idx, cu, na, in)) return RAD_E_DTYPE;
    const char* ms = gen_gets(a, "mode");
    const int verify = (!ms || !strcmp(ms, "verify") || (read_only && !strcmp(ms, "draft"))) ? 1 : 0;
    if (!verify && (!ms || strcmp(ms, "prefill"))) return RAD_E_INVAL;
    const char* sf = gen_gets(a, "state_form");
    const int anc = (sf && !strcmp(sf, "anchor")) ? 1 : 0;
    if (!anc && sf && strcmp(sf, "per_candidate")) return RAD_E_INVAL;
    const int64_t H = gen_geti_or(a, "heads", 0), P = gen_geti_or(a, "head_dim", 0),
                  Nst = gen_geti_or(a, "d_state", 0), G = gen_geti_or(a, "groups", 0),
                  n_seq = gen_numel(cu) - 1, T = x->rank >= 2 ? x->shape[0] : 0;
    const int64_t rec = 1 + P + Nst, fit = (P * Nst - 1) / rec, deepest = fit < 32 ? fit : 32;
    if (H <= 0 || P <= 0 || P > 256 || Nst <= 0 || Nst > 128 || G <= 0 || H % G ||
        n_seq <= 0 || T <= 0 || !gen_contig(cu) ||
        !ssd_headed(x, T, H, P) || !ssd_headed(B, T, G, Nst) || !ssd_headed(C, T, G, Nst) ||
        !ssd_headed(dt, T, H, 1) || !ssd_headed(out, T, H, P) ||
        gen_numel(al) != H || !gen_contig(al) || gen_numel(dtb) != H || !gen_contig(dtb) ||
        gen_numel(ds) != H || !gen_contig(ds) ||
        st->rank != 4 || st->shape[0] <= 0 || st->shape[1] != H || st->shape[2] != P ||
        st->shape[3] != Nst || st->stride[3] != 1 ||
        idx->rank != 2 || idx->shape[0] < n_seq || idx->shape[1] < 1 ||
        (na && (gen_numel(na) < n_seq || !gen_contig(na))) ||
        (in && (gen_numel(in) < n_seq || !gen_contig(in))) ||
        (anc && (deepest < 1 || idx->shape[1] < 2)))
        return RAD_E_SHAPE;
    auto hs = [](const RadTensor* t, int64_t w) { return (int32_t)(t->rank == 3 ? t->stride[1] : w * t->stride[1]); };
    *m = SsdSoloMeta{
        st->stride[0], (int32_t)x->stride[0], hs(x, P), (int32_t)B->stride[0], hs(B, Nst),
        (int32_t)C->stride[0], hs(C, Nst), (int32_t)dt->stride[0], (int32_t)dt->stride[1],
        (int32_t)out->stride[0], hs(out, P), (int32_t)st->stride[1], (int32_t)st->stride[2],
        (int32_t)idx->stride[0], (int32_t)idx->stride[1],
        (int32_t)n_seq, (int32_t)T, (int32_t)H, (int32_t)P, (int32_t)Nst, (int32_t)(H / G),
        (int32_t)st->shape[0], (int32_t)idx->shape[1], (int32_t)rec, (int32_t)deepest,
        bf_fl(x), bf_fl(out), (uint8_t)anc, (uint8_t)verify
    };
    return RAD_OK;
}

extern "C" int gen_rad_ssd_draft(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 13) return GEN_NO(RAD_E_INVAL);
    SsdSoloMeta m{};
    if (const int rc = parse_ssd_solo(a, 12, 1, &m); rc != RAD_OK) return GEN_NO(rc);
    return GEN_EMIT(s, k_ssd_draft, dim3((unsigned)((int64_t)m.n_seq * m.H * ((m.P + 3) / 4))), dim3(128), 0,
                    a->t[0].data, a->t[1].data, a->t[2].data, a->t[3].data,
                    (const float*)a->t[4].data, (const float*)a->t[5].data, (const float*)a->t[6].data,
                    (const float*)a->t[7].data, a->t[12].data, (const int32_t*)a->t[8].data,
                    (const int32_t*)a->t[9].data, ptr_of<const int32_t>(gen_opt(a, 10)),
                    ptr_of<const int32_t>(gen_opt(a, 11)), m);
}

extern "C" int gen_rad_ssd_update_tree(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 14) return GEN_NO(RAD_E_INVAL);
    const RadTensor* par = gen_opt(a, 12);
    if (!par) return GEN_NO(RAD_E_INVAL);
    GEN_DT(par, RAD_I32);
    SsdSoloMeta m{};
    if (const int rc = parse_ssd_solo(a, 13, 0, &m); rc != RAD_OK) return GEN_NO(rc);
    if (gen_numel(par) < m.T || !gen_contig(par) ||
        (m.n_seq == 1 && m.T > 64) || (!m.verify && m.T > 64) ||
        (m.verify && !m.anchor && m.width > 64))
        return GEN_NO(RAD_E_SHAPE);
    const int32_t *na = ptr_of<const int32_t>(gen_opt(a, 10)), *in = ptr_of<const int32_t>(gen_opt(a, 11));
    if (m.anchor && m.verify)
        if (const int r1 = GEN_EMIT(s, k_ssd_tree_replay, dim3((unsigned)((int64_t)m.n_seq * m.H * ((m.P + 3) / 4))),
                                    dim3(128), 0, (float*)a->t[7].data, (const int32_t*)a->t[8].data,
                                    (const int32_t*)a->t[9].data, na, in, m); r1 != RAD_OK) return r1;
    return GEN_EMIT(s, k_ssd_tree_scan, dim3((unsigned)((int64_t)m.n_seq * m.H * m.P)), dim3(32), 0,
                    a->t[0].data, a->t[1].data, a->t[2].data, a->t[3].data,
                    (const float*)a->t[4].data, (const float*)a->t[5].data, (const float*)a->t[6].data,
                    (float*)a->t[7].data, a->t[13].data, (const int32_t*)a->t[8].data,
                    (const int32_t*)a->t[9].data, na, in, (const int32_t*)par->data, m);
}

static inline bool gdp_rows_stride(const RadTensor* t, int64_t T, int64_t width, int64_t* rs) {
    if (!t || !t->data || t->rank < 1 || t->shape[0] != T || t->stride[t->rank - 1] != 1) return false;
    int64_t inner = 1, span = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] <= 0 || t->shape[i] > width / inner) return false;
        if (t->shape[i] != 1 && t->stride[i] != span) return false;
        inner *= t->shape[i];
        span *= t->shape[i];
    }
    if (inner != width) return false;
    const int64_t r = t->rank >= 2 ? t->stride[0] : width;
    if (r < width) return false;
    *rs = r;
    return true;
}

extern "C" int gen_rad_gdp_update_draft(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 13) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *v = gen_opt(a, 2), *av = gen_opt(a, 3),
                    *bv = gen_opt(a, 4), *al = gen_opt(a, 5), *dt = gen_opt(a, 6), *st = gen_opt(a, 7),
                    *idx = gen_opt(a, 8), *cu = gen_opt(a, 9), *acc = gen_opt(a, 10),
                    *init = gen_opt(a, 11), *o = gen_opt(a, 12);
    if (!all_nn(q, k, v, av, bv, al, dt, st, idx, cu, o)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(q, k, v, av, bv, al, dt, o) || !all_dt(RAD_F32, st) || !all_dt(RAD_I32, idx, cu, acc, init))
        return GEN_NO(RAD_E_DTYPE);
    const char* ms = gen_gets(a, "mode");
    const int verify = (ms && (!strcmp(ms, "verify") || !strcmp(ms, "draft"))) ? 1 : 0;
    if (!verify && (!ms || strcmp(ms, "prefill"))) return GEN_NO(RAD_E_INVAL);
    const char* sf = gen_gets(a, "state_form");
    const int anc = (verify && sf && !strcmp(sf, "anchor")) ? 1 : 0;
    if (verify && !anc && sf && strcmp(sf, "per_candidate")) return GEN_NO(RAD_E_INVAL);
    const int64_t H = gen_geti_or(a, "heads", 0), K = gen_geti_or(a, "head_k", 0),
                  V = gen_geti_or(a, "head_v", 0), n = gen_geti_or(a, "householder", 0);
    const float scale = (float)gen_getf(a, "scale", 1.0), eps = (float)gen_getf(a, "l2_eps", 1e-6),
                lower = (float)gen_getf(a, "lower_bound", -INFINITY);
    const int64_t N = (cu->rank == 1 && cu->shape[0] >= 2) ? (cu->shape[0] - 1) : 0,
                  T = q->rank >= 1 ? q->shape[0] : 0;
    const int64_t R = 1 + n * (K + V + 1), tmax = R > 0 ? (V * K) / R : 0;
    int64_t q_rs = 0, k_rs = 0, v_rs = 0, a_rs = 0, b_rs = 0, o_rs = 0;
    if (H < 1 || H > 65535 || K < 1 || K > 128 || V < 1 || V > 128 || n < 1 || n > 4 ||
        N < 1 || N > 65535 || T < 1 || T > INT32_MAX || !std::isfinite(scale) || !std::isfinite(eps) || eps <= 0.0f ||
        std::isnan(lower) || lower > 0.0f || !gen_contig(cu) ||
        !gdp_rows_stride(q, T, H * K, &q_rs) || !gdp_rows_stride(k, T, H * n * K, &k_rs) ||
        !gdp_rows_stride(v, T, H * n * V, &v_rs) || !gdp_rows_stride(av, T, H, &a_rs) ||
        !gdp_rows_stride(bv, T, H * n, &b_rs) || !gdp_rows_stride(o, T, H * V, &o_rs) ||
        gen_numel(al) != H || !gen_contig(al) || gen_numel(dt) != H || !gen_contig(dt) ||
        st->rank != 4 || st->shape[0] < 1 || st->shape[0] > INT32_MAX || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K ||
        st->stride[3] != 1 || st->stride[2] < K || st->stride[2] > INT32_MAX ||
        st->stride[1] < V * st->stride[2] || st->stride[1] > INT32_MAX ||
        st->stride[0] < H * st->stride[1] ||
        idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1 || idx->shape[1] > INT32_MAX ||
        idx->stride[0] < 0 || idx->stride[0] > INT32_MAX || idx->stride[1] < 0 || idx->stride[1] > INT32_MAX ||
        (acc && (gen_numel(acc) < N || !gen_contig(acc))) ||
        (init && (gen_numel(init) < N || !gen_contig(init))) ||
        (anc && (idx->shape[1] < 4 || tmax < 1)))
        return GEN_NO(RAD_E_SHAPE);
    const GdpDraftMeta m{
        q_rs, k_rs, v_rs, a_rs, b_rs, o_rs, st->stride[0],
        (int32_t)st->stride[1], (int32_t)st->stride[2], (int32_t)idx->stride[0], (int32_t)idx->stride[1],
        (int32_t)N, (int32_t)T, (int32_t)H, (int32_t)K, (int32_t)V, (int32_t)n,
        (int32_t)st->shape[0], (int32_t)idx->shape[1], (int32_t)R, (int32_t)tmax,
        scale, eps, lower,
        (uint16_t)(((uint32_t)bf_fl(q) << 0) | ((uint32_t)bf_fl(k) << 1) | ((uint32_t)bf_fl(v) << 2) |
                   ((uint32_t)bf_fl(av) << 3) | ((uint32_t)bf_fl(bv) << 4) | ((uint32_t)bf_fl(al) << 5) |
                   ((uint32_t)bf_fl(dt) << 6) | ((uint32_t)bf_fl(o) << 7) |
                   ((uint32_t)verify << 8) | ((uint32_t)anc << 9))
    };
    return GEN_EMIT(stream, k_gdp_update_draft, dim3((unsigned)H, (unsigned)N), dim3(256), 0,
                    q->data, k->data, v->data, av->data, bv->data, al->data, dt->data,
                    (const float*)st->data, (const int32_t*)idx->data, (const int32_t*)cu->data,
                    ptr_of<const int32_t>(acc), ptr_of<const int32_t>(init), o->data, m);
}

static int launch_ple_conv_solo(const RadArgs* a, RadStream s, int read_only, int has_par) {
    const int yi = has_par ? 10 : 9;
    if (!a || a->n_t < yi + 1) return GEN_NO(RAD_E_INVAL);
    const RadTensor *x = gen_opt(a, 0), *w = gen_opt(a, 1), *cs = gen_opt(a, 2), *cu = gen_opt(a, 3),
                    *res = gen_opt(a, 4), *si = gen_opt(a, 5), *hi = gen_opt(a, 6), *na = gen_opt(a, 7),
                    *bi = gen_opt(a, 8), *par = has_par ? gen_opt(a, 9) : nullptr, *y = gen_opt(a, yi);
    if (!all_nn(x, w, cs, cu, y) || (has_par && !par)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(x, w, cs, y, res, bi) || !all_dt(RAD_I32, cu, si, hi, na, par)) return GEN_NO(RAD_E_DTYPE);
    const int64_t n = gen_geti_or(a, "n", 0), wid = gen_geti_or(a, "width", 0),
                  dil = gen_geti_or(a, "dilation", 1), hl = (wid - 1) * dil,
                  n_seq = gen_numel(cu) - 1, Mp = gen_geti_or(a, "M", 0);
    long long Mx = 0, My = 0, Mr = 0, Mw = 0;
    const long long x_rs = solo_rows_pitch(x, n, &Mx), y_rs = solo_rows_pitch(y, n, &My),
                    r_rs = res ? solo_rows_pitch(res, n, &Mr) : 0, w_rs = solo_rows_pitch(w, wid, &Mw);
    const int64_t sl = cs->rank >= 3 ? cs->shape[cs->rank - 1] : hl,
                  n_slots = cs->rank >= 3 ? cs->shape[cs->rank - 3] : (n * sl > 0 ? gen_numel(cs) / (n * sl) : 1);
    if (Mp < 0 || (Mp > 0 && Mx > Mp) || n <= 0 || wid <= 0 || wid > 8 || dil <= 0 || hl > 64 ||
        n_seq <= 0 || Mx <= 0 || My < Mx || Mw < n || x_rs < 0 || y_rs < 0 || w_rs < 0 ||
        n_slots <= 0 || (hl > 0 && (sl < hl || (cs->rank < 3 && !gen_contig(cs)))) ||
        (cs->rank >= 3 && cs->shape[cs->rank - 2] < n) || !gen_contig(cu) ||
        (res && (r_rs < 0 || Mr < Mx)) || (bi && (gen_numel(bi) < n || !gen_contig(bi))) ||
        (si && (gen_numel(si) < n_seq || !gen_contig(si))) ||
        (hi && (gen_numel(hi) < n_seq || !gen_contig(hi))) ||
        (na && (gen_numel(na) < n_seq || !gen_contig(na))) ||
        (par && (gen_numel(par) < Mx || !gen_contig(par))))
        return GEN_NO(RAD_E_SHAPE);
    int64_t cs0, cs1, cs2;
    cs_strides(cs, n, sl, &cs0, &cs1, &cs2);
    const PleConvMeta m{ cs0, (int32_t)x_rs, (int32_t)w_rs, (int32_t)cs1, (int32_t)cs2, (int32_t)sl,
                         (int32_t)r_rs, (int32_t)y_rs, (int32_t)n_seq, (int32_t)Mx, (int32_t)n_slots,
                         (int32_t)n, (int32_t)wid, (int32_t)dil,
                         bf_fl(x), bf_fl(w), bf_fl(cs), bf_fl(res), bf_fl(bi), bf_fl(y), (uint8_t)read_only };
    return GEN_EMIT(s, k_ple_conv_solospec, dim3((unsigned)(n_seq * ((n + 255) / 256))), dim3(256), 0,
                    x->data, w->data, cs->data, (const int32_t*)cu->data, ptr_of<const void>(res),
                    ptr_of<const int32_t>(si), ptr_of<const int32_t>(hi), ptr_of<const int32_t>(na),
                    ptr_of<const void>(bi), ptr_of<const int32_t>(par), y->data, m);
}
extern "C" int gen_rad_ple_conv_bias_draft(const RadArgs* a, RadStream s) { return launch_ple_conv_solo(a, s, 1, 0); }
extern "C" int gen_rad_ple_conv_bias_tree (const RadArgs* a, RadStream s) { return launch_ple_conv_solo(a, s, 0, 1); }

static int launch_attn_paged_fallback(const RadArgs* a, RadStream s, int expect_tree) {
    if (!a || a->n_t < (expect_tree ? 9 : 8)) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = gen_opt(a, 0), *kv = gen_opt(a, 1), *bt = gen_opt(a, 2), *su = gen_opt(a, 3),
                    *kd = gen_opt(a, 4), *vd = gen_opt(a, 5), *cu = gen_opt(a, 6), *out = gen_opt(a, 7),
                    *tp = expect_tree ? gen_opt(a, 8) : nullptr;
    if (!all_nn(q, kv, bt, su, out) || (expect_tree && !tp)) return GEN_NO(RAD_E_INVAL);
    if (!all_bf(q, out) || (kv->dtype != RAD_BF16 && kv->dtype != RAD_F32 && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8) ||
        !all_dt(RAD_I32, bt, su, cu, tp) || !all_dt(RAD_F32, kd, vd)) return GEN_NO(RAD_E_DTYPE);
    const int64_t causal = gen_geti_or(a, "causal", expect_tree ? 1 : 0);
    if (causal != (expect_tree ? 1 : 0)) return GEN_NO(RAD_E_UNSUPPORTED);
    const int64_t hd = gen_geti_or(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0),
                  gqa = gen_geti_or(a, "gqa", 1), bs = gen_geti_or(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0),
                  kv_need = kv->dtype == RAD_I8 ? 2 * hd + 4 : 2 * hd;
    if (hd <= 0 || hd > 512 || gqa <= 0 || bs <= 0 || kv->rank != 4 || kv->shape[0] <= 0 ||
        kv->shape[2] != bs || kv->shape[3] < kv_need || kv->stride[3] != 1)
        return GEN_NO(RAD_E_SHAPE);
    const int64_t kvh = kv->shape[1], qh = kvh * gqa, n_seq = gen_numel(su),
                  max_blk = bt->rank == 2 ? bt->shape[1] : (bt->rank == 1 && n_seq > 0 ? gen_numel(bt) / n_seq : 0),
                  rows = (qh > 0 && hd > 0) ? gen_numel(q) / (qh * hd) : 0;
    int64_t q_rs = 0, q_hs = 0, o_rs = 0, o_hs = 0;
    if (kvh <= 0 || n_seq <= 0 || rows <= 0 || max_blk <= 0 ||
        (expect_tree && (gen_geti_or(a, "q_len", 0) > 64 || (!cu && rows / n_seq > 64) || (n_seq == 1 && rows > 64))) ||
        !headed3_strides(q, rows, qh, hd, &q_rs, &q_hs) || !headed3_strides(out, rows, qh, hd, &o_rs, &o_hs) ||
        (!cu && rows % n_seq) || (cu && (gen_numel(cu) < n_seq + 1 || !gen_contig(cu))) ||
        (tp && (gen_numel(tp) < rows || !gen_contig(tp))) || !gen_contig(su) ||
        (kd && (gen_numel(kd) < n_seq * kvh || !gen_contig(kd))) ||
        (vd && (gen_numel(vd) < n_seq * kvh || !gen_contig(vd))) ||
        (bt->rank == 1 ? (!gen_contig(bt) || gen_numel(bt) < n_seq * max_blk)
                       : (bt->rank != 2 || bt->shape[0] < n_seq || bt->stride[1] != 1)))
        return GEN_NO(RAD_E_SHAPE);
    const AttnSoloMeta m{
        kv->stride[0], kv->stride[1], (int32_t)q_rs, (int32_t)q_hs,
        (int32_t)kv->stride[2], (int32_t)(bt->rank >= 2 ? bt->stride[bt->rank - 2] : max_blk),
        (int32_t)max_blk, (int32_t)kv->shape[0], (int32_t)o_rs, (int32_t)o_hs,
        (int32_t)n_seq, (int32_t)rows, (int32_t)(cu ? 0 : rows / n_seq), (int32_t)qh, (int32_t)kvh,
        (int32_t)gqa, (int32_t)hd, (int32_t)bs, (int32_t)gen_geti_or(a, "window", 0),
        (float)gen_getf(a, "scale", 1.0 / sqrt((double)hd)), bf_fl(q), bf_fl(out),
        (uint8_t)kv->dtype, (uint8_t)causal
    };
    return GEN_EMIT(s, k_attn_paged_fallback, dim3((unsigned)((rows * qh + 3) / 4)), dim3(128), 0,
                    q->data, kv->data, (const int32_t*)bt->data, (const int32_t*)su->data,
                    ptr_of<const float>(kd), ptr_of<const float>(vd), ptr_of<const int32_t>(cu),
                    ptr_of<const int32_t>(tp), out->data, m);
}
extern "C" int gen_rad_attn_paged_nocausal(const RadArgs* a, RadStream s) { return launch_attn_paged_fallback(a, s, 0); }
extern "C" int gen_rad_attn_paged_tree    (const RadArgs* a, RadStream s) { return launch_attn_paged_fallback(a, s, 1); }
