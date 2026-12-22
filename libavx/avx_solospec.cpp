/* avx_solospec.cpp -- x86 SIMD kernels for the 3 standalone SoloSpec ops (ABI 53):
 *   solospec_carry_reduce, solospec_topk, and moe_shared_route. */
#include "avx_vec.h"
#include "avx_common.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

using namespace avx;

namespace {

inline float act_sigmoid(float x) { return 1.0f / (1.0f + sc_exp(-x)); }
inline float act_logsigmoid(float x) { return x >= 0.0f ? -sc_log1p(sc_exp(-x)) : x - sc_log1p(sc_exp(x)); }

inline void vec_axpy(float* dst, const float* x, float a, int64_t n) {
    const vf va = vf_set1(a);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(dst + i, vf_fma(vf_loadu(x + i), va, vf_loadu(dst + i)));
    for (; i < n; ++i) dst[i] += a * x[i];
}

inline void topk_push(float* bv, int32_t* bi, int64_t k, float v, int32_t id) {
    if (std::isnan(v)) return;
    if (bi[k - 1] >= 0 && (v < bv[k - 1] || (v == bv[k - 1] && id > bi[k - 1]))) return;
    int64_t pos = k - 1;
    while (pos > 0 && !(bi[pos - 1] >= 0 && (bv[pos - 1] > v || (bv[pos - 1] == v && bi[pos - 1] < id)))) {
        bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; --pos;
    }
    bv[pos] = v; bi[pos] = id;
}

void select_topk_f32(const float* scores, int64_t n, int64_t k, int32_t* out_idx) {
    std::vector<float> bv((size_t)k, -INFINITY);
    std::vector<int32_t> bi((size_t)k, -1);
    for (int64_t i = 0; i < n; ++i) topk_push(bv.data(), bi.data(), k, scores[i], (int32_t)i);
    std::memcpy(out_idx, bi.data(), (size_t)k * sizeof(int32_t));
}

}  /* namespace */

AVX_KERNEL(solospec_carry_reduce) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *emb = rad_arg_in(a, 0), *wts = rad_arg_in(a, 1), *out = rad_arg_in(a, 2);
    if (!emb || !wts || !out) return RAD_E_INVAL;
    const int64_t E = p_int(a, "n_embd", out->rank >= 2 ? out->shape[out->rank - 1] : 0),
                  K = p_int(a, "carry_k", wts->rank >= 2 ? wts->shape[wts->rank - 1] : 0);
    if (E <= 0 || K <= 0) return RAD_E_SHAPE;
    const int64_t M = band_rows(std::min(numel(wts) / K, numel(out) / E), p_int(a, "M", 0));
    if (M <= 0 || numel(wts) < M * K || numel(out) < M * E || numel(emb) < M * K * E) return RAD_E_SHAPE;
    const int64_t wls = laststride(wts);
    AVX_PARALLEL_FOR_IF(M * K * E >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        float *acc = scratch_f32((size_t)E), *tmp = scratch_f32_b((size_t)E);
        std::memset(acc, 0, (size_t)E * sizeof(float));
        const int64_t wb = rowoff(wts, m, K);
        for (int64_t k = 0; k < K; ++k)
            if (const float w = ldt(wts, wb + k * wls); w != 0.0f)
                vec_axpy(acc, in_row(emb, rowoff(emb, m * K + k, E), E, tmp), w, E);
        out_row(out, rowoff(out, m, E), E, acc);
    }
    return RAD_OK;
}

AVX_KERNEL(solospec_topk) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *lg = rad_arg_in(a, 0), *ids = rad_arg_in(a, 1), *vals = rad_arg_in(a, 2), *lse = rad_arg_in(a, 3);
    if (!lg || !ids || !vals || !lse) return RAD_E_INVAL;
    const int64_t V = p_int(a, "n_vocab", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0),
                  K = p_int(a, "k", ids->rank >= 2 ? ids->shape[ids->rank - 1] : 0),
                  voff = p_int(a, "vocab_off", 0), mid = p_int(a, "mask_id", -1);
    if (V <= 0 || K <= 0 || voff < 0 || voff > (int64_t)INT32_MAX - V) return RAD_E_SHAPE;
    const int64_t M = band_rows(numel(lg) / V, p_int(a, "M", 0));
    if (M <= 0 || numel(lg) < M * V || numel(ids) < M * K || numel(vals) < M * K || numel(lse) < M) return RAD_E_SHAPE;
    const int64_t mask_col = (mid >= voff && mid < voff + V) ? (mid - voff) : -1;
    const int64_t ils = laststride(ids), vls = laststride(vals);
    AVX_PARALLEL_FOR_IF(M * V >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        const float* lrow = in_row(lg, rowoff(lg, m, V), V, scratch_f32((size_t)V));
        const int64_t ib = rowoff(ids, m, K), vb = rowoff(vals, m, K);
        std::vector<float> bv((size_t)K, -INFINITY);
        std::vector<int32_t> bi((size_t)K, -1);
        double mx = -INFINITY, se = 0.0;
        for (int64_t j = 0; j < V; ++j) {
            if (j == mask_col) continue;
            const float val = lrow[j];
            if (!std::isnan(val) && (double)val > mx) mx = (double)val;
            topk_push(bv.data(), bi.data(), K, val, (int32_t)(voff + j));
        }
        if (std::isfinite(mx))
            for (int64_t j = 0; j < V; ++j)
                if (j != mask_col && !std::isnan(lrow[j]) && lrow[j] != -INFINITY)
                    se += std::exp((double)lrow[j] - mx);
        stt(lse, offlin(lse, m), std::isfinite(mx) && se > 0.0 ? (float)(mx + std::log(se)) : (float)mx);
        for (int64_t i = 0; i < K; ++i) {
            st_int_dt(ids->dtype, ids->data, ib + i * ils, bi[(size_t)i]);
            stt(vals, vb + i * vls, bv[(size_t)i]);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(moe_shared_route) {
    if (a->n_t < 6) return RAD_E_INVAL;
    const RadTensor *lg = rad_arg_in(a, 0), *bias = rad_arg_in(a, 1), *row_w = rad_arg_in(a, 2),
                    *res = rad_arg_in(a, 3), *oids = rad_arg_in(a, 4), *ow = rad_arg_in(a, 5);
    if (!lg || !row_w || !oids || !ow) return RAD_E_INVAL;
    const int64_t E = p_int(a, "n_expert", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0),
                  K = p_int(a, "top_k", 0), B = p_int(a, "draft_block", 0), renorm = p_int(a, "renorm", 1),
                  p_res = p_int(a, "n_reserved", 0), n_res = res ? (p_res > 0 ? p_res : numel(res) / 2) : p_res;
    const float w_power = p_f32(a, "weight_power", 1.0f), r_scale = p_f32(a, "routed_scale", 1.0f);
    const char* ms = p_str(a, "mode", "softmax");
    const bool is_sig_logit = ms && !std::strcmp(ms, "sigmoid_logit");
    const bool is_sig = is_sig_logit || (ms && !std::strcmp(ms, "sigmoid"));
    if (!is_sig && !(ms && !std::strcmp(ms, "softmax"))) return RAD_E_INVAL;
    if (E <= 0 || K <= 0 || K > E || B <= 0 || n_res < 0) return RAD_E_SHAPE;
    const int64_t M = band_rows(numel(lg) / E, p_int(a, "M", 0)),
                  out_k = oids->rank >= 2 ? oids->shape[oids->rank - 1] : K;
    if (M <= 0 || out_k < K || numel(lg) < M * E || numel(oids) < M * out_k || numel(ow) < M * out_k ||
        (ow->rank >= 2 && ow->shape[ow->rank - 1] != out_k) ||
        (bias && numel(bias) < E) || numel(row_w) < std::min(B, M) || (res && n_res > 0 && numel(res) < 2 * n_res))
        return RAD_E_SHAPE;
    const int64_t lls = laststride(lg), bls = bias ? laststride(bias) : 0, ils = laststride(oids), wls = laststride(ow);
    AVX_PARALLEL_FOR_IF(M * E * 4 >= AVX_PAR_MIN)
    for (int64_t blk = 0; blk < (M + B - 1) / B; ++blk) {
        const int64_t b0 = blk * B, blen = std::min(B, M - b0);
        std::vector<float> probs((size_t)(blen * E)), rw((size_t)blen), score((size_t)E), wrow((size_t)K);
        float rw_sum = 0.0f;
        for (int64_t r = 0; r < blen; ++r) rw_sum += (rw[(size_t)r] = ldt(row_w, offlin(row_w, r)));
        for (int64_t r = 0; r < blen; ++r) rw[(size_t)r] = rw_sum > 0.0f ? rw[(size_t)r] / rw_sum : 1.0f / (float)blen;
        float* lscr = scratch_f32((size_t)E);
        for (int64_t r = 0; r < blen; ++r) {
            const float* lrow = in_row(lg, rowoff(lg, b0 + r, E), E, lscr);
            float* pr = probs.data() + (size_t)(r * E);
            if (is_sig) {
                for (int64_t e = 0; e < E; ++e)
                    pr[e] = act_sigmoid(lrow[e] + (is_sig_logit && bias ? ldt(bias, e * bls) : 0.0f));
            } else {
                float mx = -INFINITY, sum = 0.0f;
                for (int64_t e = 0; e < E; ++e) mx = std::max(mx, lrow[e]);
                for (int64_t e = 0; e < E; ++e) sum += (pr[e] = std::isfinite(mx) ? sc_exp(lrow[e] - mx) : 0.0f);
                const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                for (int64_t e = 0; e < E; ++e) pr[e] *= inv;
            }
        }
        for (int64_t e = 0; e < E; ++e) {
            float s = (bias && !is_sig_logit) ? ldt(bias, e * bls) : 0.0f;
            for (int64_t r = 0; r < blen; ++r) s += probs[(size_t)(r * E + e)] * rw[(size_t)r];
            score[(size_t)e] = s;
        }
        if (res && n_res > 0) {
            std::vector<float> bonus((size_t)E, 0.0f), rsc((size_t)E);
            std::vector<int32_t> own((size_t)E, -1);
            for (int64_t p = n_res - 1; p >= 0; --p) {
                const int64_t rr = ldi(res, offlin(res, 2 * p)), cnt = ldi(res, offlin(res, 2 * p + 1));
                if (rr < 0 || rr >= blen || cnt <= 0) continue;
                const int64_t c = std::min(cnt, E);
                for (int64_t e = 0; e < E; ++e)
                    rsc[(size_t)e] = probs[(size_t)(rr * E + e)] + ((bias && !is_sig_logit) ? ldt(bias, e * bls) : 0.0f);
                select_topk_f32(rsc.data(), E, c, own.data());
                for (int64_t j = 0; j < c; ++j) if (own[(size_t)j] >= 0) bonus[(size_t)own[(size_t)j]] = 100.0f * (float)(n_res - p);
            }
            for (int64_t e = 0; e < E; ++e) score[(size_t)e] += bonus[(size_t)e];
        }
        std::vector<int32_t> chosen((size_t)K, -1);
        select_topk_f32(score.data(), E, K, chosen.data());
        for (int64_t r = 0; r < blen; ++r) {
            const int64_t lb = rowoff(lg, b0 + r, E), ib = rowoff(oids, b0 + r, out_k), wb = rowoff(ow, b0 + r, out_k);
            for (int64_t j = 0; j < out_k; ++j) st_int_dt(oids->dtype, oids->data, ib + j * ils, j < K ? chosen[(size_t)j] : -1);
            for (int64_t j = K; j < out_k; ++j) stt(ow, wb + j * wls, 0.0f);
            if (is_sig && renorm) {
                float mx = -INFINITY, sum = 0.0f;
                for (int64_t j = 0; j < K; ++j) {
                    const int32_t e = chosen[(size_t)j];
                    mx = std::max(mx, wrow[(size_t)j] = e >= 0 ? act_logsigmoid(ldt(lg, lb + (int64_t)e * lls)) * w_power : -INFINITY);
                }
                for (int64_t j = 0; j < K; ++j)
                    sum += (wrow[(size_t)j] = std::isfinite(mx) && wrow[(size_t)j] > -INFINITY ? sc_exp(wrow[(size_t)j] - mx) : 0.0f);
                const float sc = sum > 0.0f ? r_scale / sum : 0.0f;
                for (int64_t j = 0; j < K; ++j) stt(ow, wb + j * wls, wrow[(size_t)j] * sc);
            } else {
                float sum = 0.0f;
                for (int64_t j = 0; j < K; ++j) {
                    const int32_t e = chosen[(size_t)j];
                    sum += (wrow[(size_t)j] = e < 0 ? 0.0f
                                                    : (is_sig_logit ? act_sigmoid(ldt(lg, lb + (int64_t)e * lls))
                                                                    : probs[(size_t)(r * E + e)]));
                }
                const float mult = renorm ? r_scale / (sum > 1e-9f ? sum : 1e-9f) : r_scale;
                for (int64_t j = 0; j < K; ++j) stt(ow, wb + j * wls, wrow[(size_t)j] * mult);
            }
        }
    }
    return RAD_OK;
}
