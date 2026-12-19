/* avx_nemochonk.cpp -- the host rows of arch/nemochonk's own ops: clamped_relu2, the wide residual's
 * wide_read / wide_write, and the Gated DeltaProduct's cu_mul, gdp_prep, gdp_recurrent_update and
 * gdp_gated_norm (abi/rad_op_schemas.h; abi/rad_gdp_anchor.h for the anchor state form).
 *
 * Each is libref's implementation (ref_elementwise.cpp, ref_gdn.cpp) carried over unchanged in its
 * arithmetic: the same f32 loops, the same rounding points, the same rad_host math (sc_tanh, sc_exp
 * and sc_log1p are rad_host's tanh, exp and log1p, as libref's ref_* are), so a host row of these ops
 * computes what the reference does. Scalar f32 loops parallelised over rows: these ops run on the
 * card in serving, and the host rows are the host-site fallback and rad-avx-check's coverage. */
#include "avx_vec.h"
#include "avx_common.h"
#include "rad_gdp_anchor.h"

#include <cmath>
#include <cstring>
#include <vector>

using namespace avx;

namespace {
/* libref's helpers, by the same definitions (libref/ref_common.h). */
inline bool have(const RadArgs* a, int n) { return rad_args_have(a, n) != 0; }
inline const RadTensor* t_in(const RadArgs* a, int i) { return rad_arg_in(a, i); }
inline int64_t cu_at(const RadTensor* cu, int64_t i) {
    return ld_int_dt(cu->dtype, cu->data, offlin(cu, i));
}
inline float act_sigmoid(float x) { return 1.0f / (1.0f + sc_exp(-x)); }
inline float act_silu(float x) { return x * act_sigmoid(x); }
inline float act_softplus(float x, float thr) {
    if (x > thr) return x;
    return x > 0.0f ? x + sc_log1p(sc_exp(-x)) : sc_log1p(sc_exp(x));
}
/* A per-thread f32 workspace (libref's ws_get): a recurrent state [head_v, head_k] and its vectors. */
inline float* ws_get(size_t n_floats) {
    static thread_local std::vector<float> v;
    if (v.size() < n_floats) v.resize(n_floats);
    return v.data();
}
}  // namespace

/* ------------------------------------------------------------------ clamped_relu2 */
/* y = relu(scale * tanh(x / scale))^2, each element in f32 and rounded once to y's dtype. */
AVX_KERNEL(clamped_relu2) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", numel(Y));
    const float scale = p_f32(a, "scale", 0.0f);
    if (n <= 0) return RAD_E_SHAPE;
    if (!std::isfinite(scale)) return RAD_E_INVAL;   /* scale <= 0: plain relu(x)^2 */
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(X) < rows * n) return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF((int64_t)(rows * n) >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(X, r, n), yb = rowoff(Y, r, n);
        const int64_t xs = laststride(X), ys = laststride(Y);
        for (int64_t i = 0; i < n; ++i) {
            float v = ldt(X, xb + i * xs);
            if (scale > 0.0f) v = scale * sc_tanh(v / scale);
            v = v > 0.0f ? v : 0.0f;
            stt(Y, yb + i * ys, v * v);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ wide residual */
/* Offset of [r, s, i] in a stream plane laid out [M, hc, n] (rank 3) or flattened
 * [M, hc * n] (rank 2), honouring its row pitch. */
static inline int64_t wide_off(const RadTensor* t, int64_t r, int64_t s, int64_t i,
                               int64_t n, int64_t hc) {
    if (t->rank >= 3) {
        const uint32_t k = t->rank;
        return r * t->stride[k - 3] + s * t->stride[k - 2] + i * t->stride[k - 1];
    }
    if (t->rank == 2) return r * t->stride[0] + (s * n + i) * t->stride[1];
    return (r * hc + s) * n + i;
}

AVX_KERNEL(wide_read) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *H = &a->t[0], *W = &a->t[1], *X = &a->t[2];
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    if (n <= 0 || hc < 1 || numel(W) < hc) return RAD_E_SHAPE;
    const int64_t rows = rows_of(X, n);
    if (rows <= 0 || numel(H) < rows * hc * n) return RAD_E_SHAPE;
    float factor[64];
    if (hc > 64) return RAD_E_UNSUPPORTED;
    const int64_t ws = W->rank >= 2 ? W->stride[W->rank - 1] : 1;
    for (int64_t s = 0; s < hc; ++s)
        factor[s] = narrow1(H->dtype, act_sigmoid(ldt(W, s * ws)));
    AVX_PARALLEL_FOR_IF((int64_t)(rows * n) >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(X, r, n), xs = laststride(X);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s)
                acc += factor[s] * ldt(H, wide_off(H, r, s, i, n, hc));
            stt(X, xb + i * xs, acc);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(wide_write) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *H = &a->t[0], *U = &a->t[1], *WL = &a->t[2], *RL = &a->t[3];
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const float max_forget = p_f32(a, "max_forget", 0.0f);
    if (n <= 0 || hc < 1 || numel(WL) < hc || numel(RL) < hc || max_forget < 0.0f ||
        !std::isfinite(max_forget))
        return RAD_E_SHAPE;
    const int64_t rows = rows_of(U, n);
    if (rows <= 0 || numel(U) < rows * n || numel(H) < rows * hc * n) return RAD_E_SHAPE;
    float wr[64], ret[64];
    if (hc > 64) return RAD_E_UNSUPPORTED;
    const int64_t wls = WL->rank >= 2 ? WL->stride[WL->rank - 1] : 1;
    const int64_t rls = RL->rank >= 2 ? RL->stride[RL->rank - 1] : 1;
    for (int64_t s = 0; s < hc; ++s) {
        wr[s] = 2.0f * act_sigmoid(ldt(WL, s * wls));
        ret[s] = 1.0f - max_forget * act_sigmoid(-ldt(RL, s * rls));
    }
    const RadTensor* Hm = H;
    AVX_PARALLEL_FOR_IF((int64_t)(rows * n) >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t ub = rowoff(U, r, n), us = laststride(U);
        for (int64_t i = 0; i < n; ++i) {
            const float upd = ldt(U, ub + i * us);
            for (int64_t s = 0; s < hc; ++s) {
                const int64_t off = wide_off(Hm, r, s, i, n, hc);
                const float old = ldt(Hm, off);
                stt(Hm, off, ret[s] * old + wr[s] * upd);
            }
        }
    }
    return RAD_OK;
}


/* [N, heads, head_v, head_k], the shape of the chunked scan's h0/ht and the paged recurrent state.
 * Strides are read off the tensor, not derived: a paged state cache is padded to match the
 * attention page, so a derived stride would misread every slot after the first. */
namespace {
struct V4 { const RadTensor* t; int64_t s0, s1, s2, s3; };
static inline V4 v4(const RadTensor* t, int64_t d1, int64_t d2, int64_t d3) {
    V4 v{ t, d1 * d2 * d3, d2 * d3, d3, 1 };
    if (t->rank >= 4) {
        v.s0 = t->stride[t->rank - 4];
        v.s1 = t->stride[t->rank - 3];
        v.s2 = t->stride[t->rank - 2];
        v.s3 = t->stride[t->rank - 1];
    }
    return v;
}
static inline int64_t at4(const V4& v, int64_t i, int64_t j, int64_t k, int64_t l) {
    return i * v.s0 + j * v.s1 + k * v.s2 + l * v.s3;
}
}  // namespace

/* ================================================================== gated delta product */
/* Gated DeltaProduct (GDP) ops. The layouts mirror libref/ref_gdn.cpp's conventions but use the
 * expanded-row form the architecture plugin consumes:
 *
 *   x          [M, conv_dim] bf16/f16/f32, channels [q (H*K) | k (H*U*K) | v (H*U*V)]
 *   a, b       [M, H] and [M, H*U] decay and beta logits
 *   A_log      [H], dt_bias [H] f32 weights
 *   q, k       [U*M, H*K] or rank-3 [U*M, H, K]
 *   v          [U*M, H*V] or rank-3 [U*M, H, V]
 *   g, beta    [U*M, H] f32
 *   state      [n_slots, H, V, K] f32 (last two dims compact, all strides honoured)
 *   state_idx  [N, width] i32, num_accepted [N] i32, cu [N+1] i32
 *   o          [M, H*V] or rank-3 [M, H, V] bf16
 *
 * `U` is `num_householder`. The prep op expands each token into U rows, l2-normalises q/k and
 * accumulates the chunk-local log-decay over expanded rows; the decode op applies the recurrence
 * one token at a time with U delta steps. */

namespace {

/* Element [r, c] of a row-major 2-D operand of width `cols`, honouring its row pitch. */
static inline int64_t gdp_mat_off(const RadTensor* t, int64_t r, int64_t c, int64_t cols) {
    if (t->rank >= 2 && t->shape[t->rank - 1] == cols)
        return rowoff(t, r, cols) + c * t->stride[t->rank - 1];
    if (t->rank == 2) return r * t->stride[0] + c * t->stride[1];
    return r * cols + c;
}

/* Logical shape checks for the expanded outputs. */
static bool gdp_shape3_ok(const RadTensor* t, int64_t rows, int64_t H, int64_t W) {
    if (!t || !t->data) return false;
    if (t->rank >= 3) {
        const uint32_t r = t->rank;
        return t->shape[r - 3] == rows && t->shape[r - 2] == H && t->shape[r - 1] == W;
    }
    if (t->rank == 2) {
        if (t->shape[1] == H * W) return t->shape[0] == rows;
        if (t->shape[1] == W) return t->shape[0] == rows * H;
        return false;
    }
    if (t->rank == 1) return numel(t) >= rows * H * W;
    return false;
}

static bool gdp_shape2_ok(const RadTensor* t, int64_t rows, int64_t H) {
    if (!t || !t->data) return false;
    if (t->rank >= 3) {
        const uint32_t r = t->rank;
        return t->shape[r - 3] == rows && t->shape[r - 2] == H && t->shape[r - 1] == 1;
    }
    if (t->rank == 2) {
        if (t->shape[1] == H) return t->shape[0] == rows;
        if (t->shape[1] == 1) return t->shape[0] == rows * H;
        return false;
    }
    if (t->rank == 1) return numel(t) >= rows * H;
    return false;
}

static inline int64_t gdp_out3_off(const RadTensor* t, int64_t rows, int64_t e, int64_t h,
                                   int64_t d, int64_t H, int64_t W) {
    const uint32_t r = t->rank;
    if (r >= 3)
        return e * t->stride[r - 3] + h * t->stride[r - 2] + d * t->stride[r - 1];
    if (r == 2) {
        if (t->shape[1] == H * W)
            return e * t->stride[0] + (h * W + d) * t->stride[1];
        if (t->shape[1] == W && t->shape[0] >= rows * H)
            return (e * H + h) * t->stride[0] + d * t->stride[1];
        return e * t->stride[0] + (h * W + d) * t->stride[1];
    }
    if (r == 1) return ((e * H + h) * W + d) * t->stride[0];
    return (e * H + h) * W + d;
}

static inline int64_t gdp_out2_off(const RadTensor* t, int64_t rows, int64_t e, int64_t h,
                                   int64_t H) {
    const uint32_t r = t->rank;
    if (r >= 3)
        return e * t->stride[r - 3] + h * t->stride[r - 2];
    if (r == 2) {
        if (t->shape[1] == H) return e * t->stride[0] + h * t->stride[1];
        if (t->shape[1] == 1 && t->shape[0] >= rows * H)
            return (e * H + h) * t->stride[0];
        return e * t->stride[0] + h * t->stride[1];
    }
    if (r == 1) return (e * H + h) * t->stride[0];
    return e * H + h;
}

static inline int64_t gdp_z_off(const RadTensor* z, int64_t t, int64_t h, int64_t d,
                                int64_t H, int64_t V) {
    const uint32_t r = z->rank;
    if (r >= 3)
        return t * z->stride[r - 3] + h * z->stride[r - 2] + d * z->stride[r - 1];
    if (r == 2) return t * z->stride[0] + (h * V + d) * z->stride[1];
    if (r == 1) return (t * H * V + h * V + d) * z->stride[0];
    return t * H * V + h * V + d;
}

static inline int64_t gdp_idx_off(const RadTensor* idx, int64_t s, int64_t col,
                                  int64_t width) {
    if (idx->rank >= 2)
        return rowoff(idx, s, width) + col * idx->stride[idx->rank - 1];
    return offlin(idx, s * width + col);
}

}  /* namespace */

/* ------------------------------------------------------------------ cu_mul */
AVX_KERNEL(cu_mul) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *len = &a->t[0], *out = &a->t[1];
    const int64_t M = numel(out);
    if (M <= 0 || numel(len) < M) return RAD_E_SHAPE;
    const int64_t mult = p_int(a, "mult", 1);
    const int64_t base = ld_int_dt(len->dtype, len->data, offlin(len, 0));
    AVX_PARALLEL_FOR_IF((int64_t)(M) >= AVX_PAR_MIN)
    for (int64_t j = 0; j < M; ++j) {
        const int64_t v = ld_int_dt(len->dtype, len->data, offlin(len, j));
        st_int_dt(out->dtype, out->data, offlin(out, j), mult * (v - base));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gdp_prep */
AVX_KERNEL(gdp_prep) {
    if (!a || a->n_t < 11 || !have(a, 11)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *av = &a->t[1], *bv = &a->t[2];
    const RadTensor *alog = &a->t[3], *dtb = &a->t[4], *cu = &a->t[5];
    const RadTensor *q = &a->t[6], *k = &a->t[7], *v = &a->t[8];
    const RadTensor *g = &a->t[9], *beta = &a->t[10];

    const int64_t K = p_int(a, "head_k", 0), V = p_int(a, "head_v", 0);
    const int64_t U = p_int(a, "num_householder", 0), chunk = p_int(a, "chunk", 0);
    if (K <= 0 || V <= 0 || U <= 0 || chunk <= 0) return RAD_E_SHAPE;
    const float l2eps = p_f32(a, "l2_eps", 1e-6f);
    const float spthr = p_f32(a, "softplus_thr", 20.0f);
    const RadParam* lbp = p_find(a, "lower_bound");
    const bool has_lb = lbp != nullptr;
    const float lb = has_lb ? p_f32(a, "lower_bound", 0.0f) : 0.0f;
    if (!std::isfinite(l2eps) || l2eps < 0 || !std::isfinite(spthr) ||
        (has_lb && !std::isfinite(lb)))
        return RAD_E_INVAL;

    if (x->rank < 2) return RAD_E_SHAPE;
    const int64_t conv_dim = x->shape[x->rank - 1];
    const int64_t per_head = K + U * K + U * V;
    if (per_head <= 0 || conv_dim <= 0 || conv_dim % per_head) return RAD_E_SHAPE;
    const int64_t H = conv_dim / per_head;
    if (H <= 0) return RAD_E_SHAPE;
    const int64_t M = numel(x) / conv_dim;
    if (M <= 0) return RAD_E_SHAPE;

    if (av->rank < 1 || (av->rank >= 2 && av->shape[av->rank - 1] != H) ||
        numel(av) < M * H)
        return RAD_E_SHAPE;
    if (bv->rank < 1 || (bv->rank >= 2 && bv->shape[bv->rank - 1] != H * U) ||
        numel(bv) < M * H * U)
        return RAD_E_SHAPE;
    if (numel(alog) < H || numel(dtb) < H) return RAD_E_SHAPE;
    if (numel(cu) < 1) return RAD_E_SHAPE;
    const int64_t N = numel(cu) - 1;
    const int64_t rows = U * M;
    if (!gdp_shape3_ok(q, rows, H, K) || !gdp_shape3_ok(k, rows, H, K) ||
        !gdp_shape3_ok(v, rows, H, V) || !gdp_shape2_ok(g, rows, H) ||
        !gdp_shape2_ok(beta, rows, H))
        return RAD_E_SHAPE;

    const int64_t qdim = H * K, kdim = H * U * K;
    const int64_t base = cu_at(cu, 0);

    AVX_PARALLEL_FOR_IF((int64_t)(M * H * (U * (K + V) + K)) >= AVX_PAR_MIN)
    for (int64_t th = 0; th < M * H; ++th) {
        const int64_t t = th / H, h = th % H;
        const float al = ldt(alog, offlin(alog, h));
        const float dt = ldt(dtb, offlin(dtb, h));
        float g0 = -sc_exp(al) *
                   act_softplus(ldt(av, gdp_mat_off(av, t, h, H)) + dt, spthr);
        if (has_lb && g0 < lb) g0 = lb;

        float sq = 0.0f;
        for (int64_t d = 0; d < K; ++d) {
            const float val = ldt(x, gdp_mat_off(x, t, h * K + d, conv_dim));
            sq += val * val;
        }
        const float qs = 1.0f / std::sqrt(sq + l2eps);

        for (int64_t j = 0; j < U; ++j) {
            const int64_t e = U * t + j;
            stt(g, gdp_out2_off(g, rows, e, h, H), j == 0 ? g0 : 0.0f);
            const float bval = ldt(bv, gdp_mat_off(bv, t, h * U + j, H * U));
            stt(beta, gdp_out2_off(beta, rows, e, h, H), act_sigmoid(bval));

            const int64_t kc = qdim + (h * U + j) * K;
            float sk = 0.0f;
            for (int64_t d = 0; d < K; ++d) {
                const float val = ldt(x, gdp_mat_off(x, t, kc + d, conv_dim));
                sk += val * val;
            }
            const float ks = 1.0f / std::sqrt(sk + l2eps);
            for (int64_t d = 0; d < K; ++d) {
                const float val = ldt(x, gdp_mat_off(x, t, kc + d, conv_dim));
                stt(k, gdp_out3_off(k, rows, e, h, d, H, K), val * ks);
            }
            const int64_t vc = qdim + kdim + (h * U + j) * V;
            for (int64_t d = 0; d < V; ++d) {
                const float val = ldt(x, gdp_mat_off(x, t, vc + d, conv_dim));
                stt(v, gdp_out3_off(v, rows, e, h, d, H, V), val);
            }
            if (j == U - 1) {
                for (int64_t d = 0; d < K; ++d) {
                    const float val = ldt(x, gdp_mat_off(x, t, h * K + d, conv_dim));
                    stt(q, gdp_out3_off(q, rows, e, h, d, H, K), val * qs);
                }
            } else {
                for (int64_t d = 0; d < K; ++d)
                    stt(q, gdp_out3_off(q, rows, e, h, d, H, K), 0.0f);
            }
        }
    }

    if (N > 0) {
        AVX_PARALLEL_FOR_IF((int64_t)(N * H * (int64_t)chunk * 8) >= AVX_PAR_MIN)
        for (int64_t sh = 0; sh < N * H; ++sh) {
            const int64_t s = sh / H, h = sh % H;
            int64_t t0 = cu_at(cu, s) - base;
            int64_t t1 = cu_at(cu, s + 1) - base;
            if (t0 < 0) t0 = 0;
            if (t1 > M) t1 = M;
            if (t1 <= t0) continue;
            const int64_t es = U * t0, ee = U * t1;
            for (int64_t c0 = es; c0 < ee; c0 += chunk) {
                const int64_t c1 = c0 + chunk < ee ? c0 + chunk : ee;
                float acc = 0.0f;
                for (int64_t e = c0; e < c1; ++e) {
                    const int64_t off = gdp_out2_off(g, rows, e, h, H);
                    acc += ldt(g, off);
                    stt(g, off, acc);
                }
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gdp_recurrent_update */
/* `state_form` per_candidate (the default): the initial state comes from state_idx column
 * num_accepted - 1 and token t writes column min(t, width - 1). `anchor` (rad_gdp_anchor.h): column
 * 0's slot is the committed state and column 3's the replay records; the first num_accepted records
 * of the previous step are replayed onto the anchor, the anchor is written back, and each token of
 * this step leaves its record and no state. The replay applies a record exactly as the token loop
 * applied it (the same decay exponent, normalised key, value and beta, in the same order), so an
 * accepted token's state is bit for bit the one the verify computed. */
AVX_KERNEL(gdp_recurrent_update) {
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    const char* sf = p_str(a, "state_form", "per_candidate");
    const bool anchor = sf && std::strcmp(sf, "anchor") == 0;
    if (!anchor && sf && std::strcmp(sf, "per_candidate") != 0) return RAD_E_UNSUPPORTED;
    const RadTensor *x = &a->t[0], *av = &a->t[1], *bv = &a->t[2];
    const RadTensor *alog = &a->t[3], *dtb = &a->t[4], *state = &a->t[5];
    const RadTensor *sidx = &a->t[6], *nacc = t_in(a, 7), *cu = &a->t[8];
    const RadTensor *o = &a->t[9];
    if (!x->data || !av->data || !bv->data || !alog->data || !dtb->data || !state->data ||
        !sidx->data || !cu->data || !o->data)
        return RAD_E_INVAL;

    const int64_t K = p_int(a, "head_k", 0), V = p_int(a, "head_v", 0);
    const int64_t U = p_int(a, "num_householder", 0);
    if (K <= 0 || V <= 0 || U <= 0) return RAD_E_SHAPE;
    const float scale = p_f32(a, "scale", 1.0f);
    const float l2eps = p_f32(a, "l2_eps", 1e-6f);
    const float spthr = p_f32(a, "softplus_thr", 20.0f);
    const RadParam* lbp = p_find(a, "lower_bound");
    const bool has_lb = lbp != nullptr;
    const float lb = has_lb ? p_f32(a, "lower_bound", 0.0f) : 0.0f;
    if (!std::isfinite(scale) || !std::isfinite(l2eps) || l2eps < 0 ||
        !std::isfinite(spthr) || (has_lb && !std::isfinite(lb)))
        return RAD_E_INVAL;

    if (x->rank < 2) return RAD_E_SHAPE;
    const int64_t conv_dim = x->shape[x->rank - 1];
    const int64_t per_head = K + U * K + U * V;
    if (per_head <= 0 || conv_dim <= 0 || conv_dim % per_head) return RAD_E_SHAPE;
    const int64_t H = conv_dim / per_head;
    if (H <= 0) return RAD_E_SHAPE;
    const int64_t M = numel(x) / conv_dim;
    if (M <= 0) return RAD_E_SHAPE;

    if (av->rank < 1 || (av->rank >= 2 && av->shape[av->rank - 1] != H) ||
        numel(av) < M * H)
        return RAD_E_SHAPE;
    if (bv->rank < 1 || (bv->rank >= 2 && bv->shape[bv->rank - 1] != H * U) ||
        numel(bv) < M * H * U)
        return RAD_E_SHAPE;
    if (numel(alog) < H || numel(dtb) < H) return RAD_E_SHAPE;
    if (numel(cu) < 2) return RAD_E_SHAPE;
    const int64_t N = numel(cu) - 1;
    if (nacc && numel(nacc) < N) return RAD_E_SHAPE;

    if (state->rank != 4 || state->shape[1] != H || state->shape[2] != V ||
        state->shape[3] != K || state->shape[0] <= 0)
        return RAD_E_SHAPE;
    const int64_t slots = state->shape[0];
    int64_t width = 1;
    if (sidx->rank >= 2) width = sidx->shape[sidx->rank - 1];
    else if (numel(sidx) >= N && N > 0) width = numel(sidx) / N;
    if (width <= 0 || numel(sidx) < N * width) return RAD_E_SHAPE;
    if (!gdp_shape3_ok(o, M, H, V)) return RAD_E_SHAPE;

    for (int64_t s = 0; s < N; ++s)
        for (int64_t c = 0; c < width; ++c) {
            const int64_t slot =
                ld_int_dt(sidx->dtype, sidx->data, gdp_idx_off(sidx, s, c, width));
            if (slot >= slots) return RAD_E_SHAPE;
        }

    const V4 stv = v4(state, H, V, K);
    const int64_t qdim = H * K, kdim = H * U * K;
    /* The anchor names its two slots in columns 0 and 3, reads a head's record block densely, and
     * holds every window's records and every accepted prefix in one block. Checked before any
     * write. */
    const int64_t rec = rad_gdp_anchor_rec(K, V, U), tmax = rad_gdp_anchor_tmax(K, V, U);
    if (anchor) {
        if (width < RAD_GDP_RECORD_COL + 1 || tmax < 1) return RAD_E_SHAPE;
        if (stv.s3 != 1 || stv.s2 != K) return RAD_E_STRIDE;
        for (int64_t s = 0; s < N; ++s) {
            const int64_t na = nacc ? ld_int_dt(nacc->dtype, nacc->data, offlin(nacc, s)) : 1;
            if (cu_at(cu, s + 1) - cu_at(cu, s) > tmax || na > tmax) return RAD_E_SHAPE;
        }
    }
    if (anchor) {
        AVX_PARALLEL_FOR_IF((int64_t)((int64_t)N * H * V * K) >= AVX_PAR_MIN)
        for (int64_t sh = 0; sh < N * H; ++sh) {
            const int64_t s = sh / H, h = sh % H;
            const int64_t bos = cu_at(cu, s), eos = cu_at(cu, s + 1);
            const int64_t t0 = bos < 0 ? 0 : bos;
            const int64_t t1 = eos > M ? M : eos;
            if (t1 <= t0) continue;
            int64_t na = nacc ? ld_int_dt(nacc->dtype, nacc->data, offlin(nacc, s)) : 1;
            if (na < 0) na = 0;
            const int64_t anc = ld_int_dt(sidx->dtype, sidx->data,
                                       gdp_idx_off(sidx, s, RAD_GDP_ANCHOR_COL, width));
            const int64_t fac = ld_int_dt(sidx->dtype, sidx->data,
                                       gdp_idx_off(sidx, s, RAD_GDP_RECORD_COL, width));
            float* S = ws_get((size_t)(V * K + K + V));
            float* kn = S + V * K;
            float* vv = kn + K;
            /* No anchor slot: start from zeros and keep nothing (per_candidate's absent slot). */
            for (int64_t e = 0; e < V; ++e)
                for (int64_t d = 0; d < K; ++d)
                    S[e * K + d] = anc >= 0 ? ldt(state, at4(stv, anc, h, e, d)) : 0.0f;
            const int64_t fb = fac >= 0 ? at4(stv, fac, h, 0, 0) : 0;
            /* One token's update: decay by e^g, then U delta steps from (k_j, v_j, beta_j). */
            auto delta = [&](const float* k, const float* v, float bt) {
                for (int64_t e = 0; e < V; ++e) {
                    float* row = S + e * K;
                    float pred = 0.0f;
                    for (int64_t d = 0; d < K; ++d) pred += row[d] * k[d];
                    const float u = bt * (v[e] - pred);
                    for (int64_t d = 0; d < K; ++d) row[d] += u * k[d];
                }
            };
            if (anc >= 0 && fac >= 0) {
                for (int64_t i = 0; i < na; ++i) {
                    const int64_t base = fb + i * rec;
                    const float dec = sc_exp(ldt(state, base));
                    for (int64_t k = 0; k < V * K; ++k) S[k] *= dec;
                    for (int64_t j = 0; j < U; ++j) {
                        const int64_t kb = base + 1 + j * (K + V + 1);
                        for (int64_t d = 0; d < K; ++d) kn[d] = ldt(state, kb + d);
                        for (int64_t e = 0; e < V; ++e) vv[e] = ldt(state, kb + K + e);
                        delta(kn, vv, ldt(state, kb + K + V));
                    }
                }
                /* The replay is done, so the anchor can take the advanced state. */
                for (int64_t e = 0; e < V; ++e)
                    for (int64_t d = 0; d < K; ++d)
                        stt(state, at4(stv, anc, h, e, d), S[e * K + d]);
            }
            const float al = ldt(alog, offlin(alog, h));
            const float dt = ldt(dtb, offlin(dtb, h));
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t base = fb + (t - bos) * rec;
                const bool keep = anc >= 0 && fac >= 0;
                const float aval = ldt(av, gdp_mat_off(av, t, h, H));
                float g0 = -sc_exp(al) * act_softplus(aval + dt, spthr);
                if (has_lb && g0 < lb) g0 = lb;
                if (keep) stt(state, base, g0);
                const float dec = sc_exp(g0);
                for (int64_t i = 0; i < V * K; ++i) S[i] *= dec;
                for (int64_t j = 0; j < U; ++j) {
                    const int64_t kc = qdim + (h * U + j) * K;
                    float sk = 0.0f;
                    for (int64_t d = 0; d < K; ++d) {
                        const float val = ldt(x, gdp_mat_off(x, t, kc + d, conv_dim));
                        sk += val * val;
                    }
                    const float ik = 1.0f / std::sqrt(sk + l2eps);
                    for (int64_t d = 0; d < K; ++d)
                        kn[d] = ldt(x, gdp_mat_off(x, t, kc + d, conv_dim)) * ik;
                    const float beta =
                        act_sigmoid(ldt(bv, gdp_mat_off(bv, t, h * U + j, H * U)));
                    const int64_t vc = qdim + kdim + (h * U + j) * V;
                    for (int64_t e = 0; e < V; ++e)
                        vv[e] = ldt(x, gdp_mat_off(x, t, vc + e, conv_dim));
                    if (keep) {
                        const int64_t kb = base + 1 + j * (K + V + 1);
                        for (int64_t d = 0; d < K; ++d) stt(state, kb + d, kn[d]);
                        for (int64_t e = 0; e < V; ++e) stt(state, kb + K + e, vv[e]);
                        stt(state, kb + K + V, beta);
                    }
                    delta(kn, vv, beta);
                }
                float sq = 0.0f;
                for (int64_t d = 0; d < K; ++d) {
                    const float val = ldt(x, gdp_mat_off(x, t, h * K + d, conv_dim));
                    sq += val * val;
                }
                const float iq = 1.0f / std::sqrt(sq + l2eps);
                for (int64_t d = 0; d < K; ++d)
                    kn[d] = ldt(x, gdp_mat_off(x, t, h * K + d, conv_dim)) * iq;
                for (int64_t d = 0; d < K; ++d) kn[d] *= scale;
                for (int64_t e = 0; e < V; ++e) {
                    const float* row = S + e * K;
                    float acc = 0.0f;
                    for (int64_t d = 0; d < K; ++d) acc += row[d] * kn[d];
                    stt(o, gdp_out3_off(o, M, t, h, e, H, V), acc);
                }
            }
        }
        return RAD_OK;
    }
    AVX_PARALLEL_FOR_IF((int64_t)((int64_t)N * H * V * K) >= AVX_PAR_MIN)
    for (int64_t sh = 0; sh < N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t bos = cu_at(cu, s), eos = cu_at(cu, s + 1);
        const int64_t t0 = bos < 0 ? 0 : bos;
        const int64_t t1 = eos > M ? M : eos;
        if (t1 <= t0) continue;
        const int64_t na = nacc ? ld_int_dt(nacc->dtype, nacc->data, offlin(nacc, s)) : 1;
        const int64_t rdcol = na > 0 ? std::min<int64_t>(na - 1, width - 1) : -1;
        const int64_t rslot =
            rdcol >= 0 ? ld_int_dt(sidx->dtype, sidx->data, gdp_idx_off(sidx, s, rdcol, width))
                       : -1;
        float* S = ws_get((size_t)(V * K + K));
        float* kn = S + V * K;
        if (rslot >= 0) {
            for (int64_t e = 0; e < V; ++e)
                for (int64_t d = 0; d < K; ++d)
                    S[e * K + d] = ldt(state, at4(stv, rslot, h, e, d));
        } else {
            for (int64_t i = 0; i < V * K; ++i) S[i] = 0.0f;
        }
        const float al = ldt(alog, offlin(alog, h));
        const float dt = ldt(dtb, offlin(dtb, h));
        for (int64_t t = t0; t < t1; ++t) {
            const float aval = ldt(av, gdp_mat_off(av, t, h, H));
            float g0 = -sc_exp(al) * act_softplus(aval + dt, spthr);
            if (has_lb && g0 < lb) g0 = lb;
            const float dec = sc_exp(g0);
            for (int64_t i = 0; i < V * K; ++i) S[i] *= dec;

            for (int64_t j = 0; j < U; ++j) {
                const int64_t kc = qdim + (h * U + j) * K;
                float sk = 0.0f;
                for (int64_t d = 0; d < K; ++d) {
                    const float val = ldt(x, gdp_mat_off(x, t, kc + d, conv_dim));
                    sk += val * val;
                }
                const float ik = 1.0f / std::sqrt(sk + l2eps);
                for (int64_t d = 0; d < K; ++d)
                    kn[d] = ldt(x, gdp_mat_off(x, t, kc + d, conv_dim)) * ik;
                const float beta =
                    act_sigmoid(ldt(bv, gdp_mat_off(bv, t, h * U + j, H * U)));
                const int64_t vc = qdim + kdim + (h * U + j) * V;
                for (int64_t e = 0; e < V; ++e) {
                    float* row = S + e * K;
                    float pred = 0.0f;
                    for (int64_t d = 0; d < K; ++d) pred += row[d] * kn[d];
                    const float vv = ldt(x, gdp_mat_off(x, t, vc + e, conv_dim));
                    const float u = beta * (vv - pred);
                    for (int64_t d = 0; d < K; ++d) row[d] += u * kn[d];
                }
            }

            float sq = 0.0f;
            for (int64_t d = 0; d < K; ++d) {
                const float val = ldt(x, gdp_mat_off(x, t, h * K + d, conv_dim));
                sq += val * val;
            }
            const float iq = 1.0f / std::sqrt(sq + l2eps);
            for (int64_t d = 0; d < K; ++d)
                kn[d] = ldt(x, gdp_mat_off(x, t, h * K + d, conv_dim)) * iq;
            for (int64_t d = 0; d < K; ++d) kn[d] *= scale;
            for (int64_t e = 0; e < V; ++e) {
                const float* row = S + e * K;
                float acc = 0.0f;
                for (int64_t d = 0; d < K; ++d) acc += row[d] * kn[d];
                stt(o, gdp_out3_off(o, M, t, h, e, H, V), acc);
            }

            int64_t tlocal = t - bos;
            if (tlocal < 0) tlocal = 0;
            const int64_t wcol = tlocal < width ? tlocal : width - 1;
            const int64_t wslot =
                ld_int_dt(sidx->dtype, sidx->data, gdp_idx_off(sidx, s, wcol, width));
            if (wslot >= 0)
                for (int64_t e = 0; e < V; ++e)
                    for (int64_t d = 0; d < K; ++d)
                        stt(state, at4(stv, wslot, h, e, d), S[e * K + d]);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gdp_gated_norm */
AVX_KERNEL(gdp_gated_norm) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *z = &a->t[1], *w = &a->t[2], *o = &a->t[3];
    const int64_t H = p_int(a, "heads", 0), V = p_int(a, "head_v", 0);
    const int64_t U = p_int(a, "num_householder", 0);
    const float eps = p_f32(a, "eps", 1e-5f);
    if (H <= 0 || V <= 0 || U <= 0 || !std::isfinite(eps) || eps < 0) return RAD_E_SHAPE;

    int64_t M = 0;
    if (o->rank >= 3) {
        const uint32_t r = o->rank;
        if (o->shape[r - 2] != H || o->shape[r - 1] != V) return RAD_E_SHAPE;
        M = o->shape[r - 3];
    } else if (o->rank == 2) {
        if (o->shape[1] == H * V) M = o->shape[0];
        else if (o->shape[1] == V && o->shape[0] % H == 0) M = o->shape[0] / H;
        else return RAD_E_SHAPE;
    } else if (o->rank == 1) {
        if (numel(o) % (H * V)) return RAD_E_SHAPE;
        M = numel(o) / (H * V);
    } else return RAD_E_SHAPE;
    if (M <= 0) return RAD_E_SHAPE;
    if (!gdp_shape3_ok(x, U * M, H, V) || !gdp_shape3_ok(o, M, H, V) ||
        numel(z) < M * H * V || numel(w) < H * V)
        return RAD_E_SHAPE;
    if (z->rank == 0 || (z->rank == 2 && (z->shape[0] < M || z->shape[1] < H * V)))
        return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF((int64_t)((int64_t)M * H * V) >= AVX_PAR_MIN)
    for (int64_t th = 0; th < M * H; ++th) {
        const int64_t t = th / H, h = th % H;
        const int64_t r = U * t + (U - 1);
        float* gbuf = ws_get((size_t)V);
        float ss = 0.0f;
        for (int64_t d = 0; d < V; ++d) {
            const float xv = ldt(x, gdp_out3_off(x, U * M, r, h, d, H, V));
            const float zv = ldt(z, gdp_z_off(z, t, h, d, H, V));
            const float gd = xv * act_silu(zv);
            gbuf[d] = gd;
            ss += gd * gd;
        }
        const float inv = 1.0f / std::sqrt(ss / (float)V + eps);
        for (int64_t d = 0; d < V; ++d) {
            const float wv = ldt(w, offlin(w, h * V + d));
            stt(o, gdp_out3_off(o, M, t, h, d, H, V), (gbuf[d] * inv) * wv);
        }
    }
    return RAD_OK;
}
