/* gen_attn_cross.hip -- attn_cross, hardware-neutral: dense varlen attention whose keys are a run of
 * their own per entry (docs/OPS.md):
 *
 *     entry s: queries rows [cu[s], cu[s+1]) of q, keys and values rows [cu_k[s], cu_k[s+1]) of k, v
 *     causal:  query i of the entry sees key j of its run when j <= i, both counted from the start
 *     a query that sees no key is zero
 *
 * libr4d, libhalo and libcdna carry their own rows (WMMA / MFMA); libv20 (gfx906), libr3d (gfx11)
 * and libr2d (gfx1030..gfx1036) had none, so an architecture that issues attn_cross (d1set's set
 * attention, cross-attending generators) could not be served there. This row runs on any AMD GPU
 * family: it uses 32-lane groups only (a wave64 card runs two of them a wave), plain loads, and LDS
 * well under gfx906's 64 KiB.
 *
 * One workgroup a (query row, KV head); its 32-lane groups are the query heads that share that KV
 * head (up to 8 at a time, more in passes). The run's keys and values stream through LDS 32 rows
 * at a time; each lane scores one key of the tile against its group's query, d ascending in f32
 * (fp contract off: libref's dot, bit for bit), and the tile folds into an online softmax (running
 * maximum and sum, f32) and a 32-lane-strided f32 accumulator of head_dim / 32 values a lane. The
 * output is the accumulator over the sum, rounded once to bf16.
 *
 * libref takes the maximum over the whole run first and sums once; the online form rescales per
 * tile, so the two agree to f32 rounding, not byte for byte.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "gen_common.h"
#include "rad_host_common.h"

#pragma clang fp contract(off)

namespace gen_xattn {

enum { kTile = 32, kMaxGroups = 8, kMaxE = 8 };   /* head_dim = 32 E, E in 1..8 */

struct XArgs {
    const uint16_t* q; const uint16_t* k; const uint16_t* v; uint16_t* o;
    const int32_t* cu; const int32_t* cuk;
    long long q_ld, k_ld, v_ld, o_ld;              /* row pitches, elements */
    long long tk;                                  /* key rows k and v hold */
    int n_seq, gqa, causal;
    float scale;
};

template <int E>
__global__ __launch_bounds__(kMaxGroups * 32) void xattn_kernel(XArgs A)
{
    constexpr int HD = 32 * E;
    constexpr int KP = HD + 2;                     /* K row pitch in LDS: lanes read rows apart */
    __shared__ uint16_t ks[kTile * KP];
    __shared__ uint16_t vs[kTile * HD];
    __shared__ float    qs[kMaxGroups * HD];

    const long long i = blockIdx.x;
    const int kh = (int)blockIdx.y;

    /* The entry holding row i: the last s with cu[s] <= i (an empty entry never holds a row). */
    if (i < A.cu[0] || i >= A.cu[A.n_seq]) return;              /* uniform: before any barrier */
    int lo = 0, hi = A.n_seq;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (A.cu[mid] <= i) lo = mid; else hi = mid;
    }
    const long long b0 = A.cu[lo];
    const long long k0 = A.cuk[lo];
    long long k1 = A.cuk[lo + 1];
    if (k1 > A.tk) k1 = A.tk;
    long long jend = k1;
    if (A.causal && k0 + (i - b0) + 1 < jend) jend = k0 + (i - b0) + 1;

    const int lane = (int)(threadIdx.x & 31u), grp = (int)(threadIdx.x >> 5);
    const int G = (int)(blockDim.x >> 5);

    for (int h0 = 0; h0 < A.gqa; h0 += G) {
        const bool active = h0 + grp < A.gqa;
        const long long h = (long long)kh * A.gqa + h0 + grp;
        __syncthreads();                                         /* qs of the previous pass */
        if (active) {
#pragma unroll
            for (int e = 0; e < E; ++e)
                qs[grp * HD + lane + 32 * e] = gen_bf2f(A.q[i * A.q_ld + h * HD + lane + 32 * e]);
        }
        float m = -INFINITY, l = 0.0f, acc[E];
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;

        for (long long t0 = k0; t0 < jend; t0 += kTile) {
            const int nk = (int)((jend - t0) < kTile ? (jend - t0) : kTile);
            __syncthreads();                                     /* the previous tile is read */
            for (int idx = (int)threadIdx.x; idx < nk * HD; idx += (int)blockDim.x) {
                const int r = idx / HD, d = idx - r * HD;
                ks[r * KP + d] = A.k[(t0 + r) * A.k_ld + (long long)kh * HD + d];
                vs[r * HD + d] = A.v[(t0 + r) * A.v_ld + (long long)kh * HD + d];
            }
            __syncthreads();
            if (!active) continue;

            float sc = -INFINITY;
            if (lane < nk) {
                const float* qr = qs + grp * HD;
                const uint16_t* kr = ks + lane * KP;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qr[d] * gen_bf2f(kr[d]);
                sc = dot * A.scale;
            }
            const float m_new = fmaxf(m, gen_wave_max32(sc));
            if (m_new == -INFINITY) continue;                    /* nothing seen yet */
            const float alpha = m == -INFINITY ? 0.0f : expf(m - m_new);
            const float p = sc == -INFINITY ? 0.0f : expf(sc - m_new);
            l = l * alpha + gen_wave_sum32(p);
#pragma unroll
            for (int e = 0; e < E; ++e) acc[e] *= alpha;
            for (int u = 0; u < nk; ++u) {
                const float pu = __shfl(p, u, 32);
#pragma unroll
                for (int e = 0; e < E; ++e) acc[e] += pu * gen_bf2f(vs[u * HD + lane + 32 * e]);
            }
            m = m_new;
        }

        if (active) {
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e)
                A.o[i * A.o_ld + h * HD + lane + 32 * e] = gen_f2bf(l > 0.0f ? acc[e] * inv : 0.0f);
        }
    }
}

/* [tokens, heads, head_dim] or [tokens, heads * head_dim], each row's heads one dense run: the
 * token count, head count and row pitch. */
bool head_rows(const RadTensor* t, long long hd, long long* n_tok, long long* n_head,
               long long* ld)
{
    if (!t || t->rank < 2 || hd <= 0) return false;
    long long width = 1, dense = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != dense) return false;
        dense *= t->shape[i];
        width *= t->shape[i];
    }
    if (width % hd) return false;
    *n_head = width / hd;
    *n_tok = t->shape[0];
    *ld = t->stride[0];
    return *ld >= width || *n_tok == 1;
}

}  // namespace gen_xattn

/* attn_cross: q, k, v, cu_seqlens, cu_k, out. */
extern "C" int gen_rad_attn_cross(const RadArgs* a, RadStream stream)
{
    using namespace gen_xattn;
    if (!a || a->n_t < 6) return GEN_NO(RAD_E_INVAL);
    const RadTensor *Q = gen_opt(a, 0), *K = gen_opt(a, 1), *V = gen_opt(a, 2);
    const RadTensor *CU = gen_opt(a, 3), *CUK = gen_opt(a, 4), *O = gen_opt(a, 5);
    if (!Q || !K || !V || !CU || !CUK || !O || !Q->data || !K->data || !V->data || !CU->data ||
        !CUK->data || !O->data)
        return GEN_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16 || CU->dtype != RAD_I32 || CUK->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    const long long hd = gen_geti_or(a, "head_dim", 0), gqa = gen_geti_or(a, "gqa", 1);
    const long long causal = gen_geti_or(a, "causal", 0);
    if (hd <= 0 || gqa <= 0 || causal < 0 || causal > 1) return GEN_NO(RAD_E_SHAPE);
    if (hd % 32 || hd / 32 > kMaxE) return GEN_NO(RAD_E_UNSUPPORTED);
    if (!gen_contig(CU) || CU->rank != 1 || CU->shape[0] < 2 || !gen_contig(CUK) ||
        rad_host::numel(CUK) < CU->shape[0] || CU->shape[0] - 1 > 0x7fffffff)
        return GEN_NO(RAD_E_SHAPE);

    long long tq, nh, q_ld, tk, hk, k_ld, tv, hv, v_ld, to, ho, o_ld;
    if (!head_rows(Q, hd, &tq, &nh, &q_ld) || !head_rows(K, hd, &tk, &hk, &k_ld) ||
        !head_rows(V, hd, &tv, &hv, &v_ld) || !head_rows(O, hd, &to, &ho, &o_ld))
        return GEN_NO(RAD_E_STRIDE);
    if (hv != hk || ho != nh || hk * gqa != nh || to < tq || tq <= 0 || tq > 0x7fffffff ||
        hk > 65535)
        return GEN_NO(RAD_E_SHAPE);
    const long long band = gen_geti_or(a, "M", 0);
    if (band > 0 && tq > band) return GEN_NO(RAD_E_SHAPE);

    XArgs A{};
    A.q = (const uint16_t*)Q->data; A.k = (const uint16_t*)K->data;
    A.v = (const uint16_t*)V->data; A.o = (uint16_t*)O->data;
    A.cu = (const int32_t*)CU->data; A.cuk = (const int32_t*)CUK->data;
    A.q_ld = q_ld; A.k_ld = k_ld; A.v_ld = v_ld; A.o_ld = o_ld;
    A.tk = tk < tv ? tk : tv;
    A.n_seq = (int)(CU->shape[0] - 1);
    A.gqa = (int)gqa;
    A.causal = (int)causal;
    A.scale = (float)gen_getf(a, "scale", 1.0 / std::sqrt((double)hd));

    const int groups = gqa < kMaxGroups ? (int)gqa : kMaxGroups;
    const dim3 grid((unsigned)tq, (unsigned)hk), block((unsigned)(32 * groups));
    hipStream_t s = (hipStream_t)stream;
    switch (hd / 32) {
        case 1: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<1>), grid, block, s, A); break;
        case 2: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<2>), grid, block, s, A); break;
        case 3: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<3>), grid, block, s, A); break;
        case 4: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<4>), grid, block, s, A); break;
        case 5: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<5>), grid, block, s, A); break;
        case 6: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<6>), grid, block, s, A); break;
        case 7: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<7>), grid, block, s, A); break;
        default: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<8>), grid, block, s, A); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
