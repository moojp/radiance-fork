#ifndef RAD_BLOCK_COHEREASR_ENC_H
#define RAD_BLOCK_COHEREASR_ENC_H

#include "rad_types.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace rad {
namespace arch {
namespace cohenc {

using Issue = int (*)(void* ctx, const char* op, const RadTensor* t, int nt,
                      const RadParam* p, int np);

struct Geometry {
    int64_t hidden = 0;
    int64_t ffn = 0;
    int64_t heads = 0;
    int64_t head_dim = 0;
    int64_t conv_k = 0;
    double  eps = 0.0;
    double  theta = 10000.0;
    double  ffn_scale = 0.5;
    const char* dtype = "f32";
    int64_t qkv() const { return 3 * hidden; }
    int64_t gate_up() const { return 2 * ffn; }
    int64_t glu_in() const { return 2 * hidden; }
};

struct Layer {
    const float* ffn1_gateup = nullptr;
    const float* ffn1_gateup_b = nullptr;
    const float* ffn1_down = nullptr;
    const float* ffn1_down_b = nullptr;
    const float* att_qkv = nullptr;
    const float* att_o = nullptr;
    const float* att_o_b = nullptr;
    const float* att_qn = nullptr;
    const float* att_kn = nullptr;
    const float* conv_pw1 = nullptr;
    const float* conv_pw1_b = nullptr;
    const float* conv_dw = nullptr;
    const float* conv_dw_b = nullptr;
    const float* conv_pw2 = nullptr;
    const float* conv_pw2_b = nullptr;
    const float* norm_ffn1 = nullptr;
    const float* norm_att = nullptr;
    const float* norm_conv = nullptr;
    const float* norm_ffn2 = nullptr;
    const float* ffn2_gateup = nullptr;
    const float* ffn2_gateup_b = nullptr;
    const float* ffn2_down = nullptr;
    const float* ffn2_down_b = nullptr;
};

struct Workspace {
    int64_t rows = 0;
    std::vector<float> x, h, gu, u, qkv, att, pc1, glu, dw;
    std::vector<int32_t> cu;

    int init(const Geometry& g, int64_t rows) {
        if (g.hidden <= 0 || g.ffn <= 0 || g.heads <= 0 || g.head_dim <= 0 || g.conv_k <= 0 ||
            g.heads * g.head_dim != g.hidden || rows <= 0 || (g.conv_k & 1) == 0)
            return RAD_E_SHAPE;
        this->rows = rows;
        const int64_t H = g.hidden;
        x.assign((size_t)(rows * H), 0.0f);
        h.assign((size_t)(rows * H), 0.0f);
        gu.assign((size_t)(rows * g.gate_up()), 0.0f);
        u.assign((size_t)(rows * g.ffn), 0.0f);
        qkv.assign((size_t)(rows * g.qkv()), 0.0f);
        att.assign((size_t)(rows * H), 0.0f);
        pc1.assign((size_t)(rows * g.glu_in()), 0.0f);
        glu.assign((size_t)(rows * H), 0.0f);
        dw.assign((size_t)(rows * H), 0.0f);
        cu.assign(2, 0);
        cu[1] = (int32_t)rows;
        return RAD_OK;
    }
    void load(const float* in) { std::memcpy(x.data(), in, x.size() * sizeof(float)); }
    void store(float* out) const { std::memcpy(out, x.data(), x.size() * sizeof(float)); }
};

namespace detail {

inline RadTensor mat(void* d, uint32_t dt, int64_t rows, int64_t cols, int64_t stride) {
    RadTensor r{};
    r.data = d;
    r.dtype = dt;
    r.rank = 2;
    r.shape[0] = rows;
    r.shape[1] = cols;
    r.stride[0] = stride;
    r.stride[1] = 1;
    return r;
}

inline RadTensor wmat(void* d, uint32_t dt, int64_t rows, int64_t cols) {
    return mat(d, dt, rows, cols, cols);
}

inline RadTensor vec(void* d, uint32_t dt, int64_t n) {
    RadTensor r{};
    r.data = d;
    r.dtype = dt;
    r.rank = 1;
    r.shape[0] = n;
    r.stride[0] = 1;
    return r;
}

inline RadTensor none() {
    RadTensor r{};
    r.dtype = RAD_F32;
    r.rank = 2;
    return r;
}

inline int act_mul_slice(Issue issue, void* ctx, const char* dtype, const char* act,
                         float* a_base, int64_t a_rows, int64_t a_pitch, int64_t a_off,
                         float* b_base, int64_t b_off, float* y, int64_t rows, int64_t n) {
    RadTensor t[3] = { mat(a_base + a_off, RAD_F32, rows, n, a_pitch),
                       mat(b_base + b_off, RAD_F32, rows, n, a_pitch),
                       mat(y, RAD_F32, rows, n, n) };
    RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", n), RAD_STR("act", act),
                     RAD_STR("dtype", dtype) };
    (void)a_rows;
    return issue(ctx, "act_mul", t, 3, p, 4);
}

inline int gemm(Issue issue, void* ctx, const char* dtype, const RadTensor& a, const RadTensor& w,
                const RadTensor& bias, const RadTensor& res, const RadTensor& y,
                int64_t M, int64_t N, int64_t K) {
    RadTensor t[5] = { a, w, bias, res, y };
    RadParam p[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                     RAD_STR("dtype", dtype), RAD_STR("act", "none") };
    return issue(ctx, "gemm_nt_bias", t, 5, p, 5);
}

inline int rmsnorm(Issue issue, void* ctx, const char* dtype, const float* x, const float* w,
                   float* y, int64_t rows, int64_t n, double eps) {
    RadTensor t[3] = { mat(const_cast<float*>(x), RAD_F32, rows, n, n),
                       wmat(const_cast<float*>(w), RAD_F32, 1, n),
                       mat(y, RAD_F32, rows, n, n) };
    RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", n), RAD_F64("eps", eps),
                     RAD_STR("dtype", dtype) };
    return issue(ctx, "rmsnorm", t, 3, p, 4);
}

inline int silu(Issue issue, void* ctx, const char* dtype, float* io, int64_t rows, int64_t n) {
    RadTensor t[2] = { mat(io, RAD_F32, rows, n, n), mat(io, RAD_F32, rows, n, n) };
    RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", n), RAD_STR("dtype", dtype) };
    return issue(ctx, "silu", t, 2, p, 3);
}

inline int add_scaled(Issue issue, void* ctx, const char* dtype, float* x, const float* b,
                      double alpha, int64_t rows, int64_t n) {
    RadTensor t[3] = { mat(x, RAD_F32, rows, n, n),
                       mat(const_cast<float*>(b), RAD_F32, rows, n, n),
                       mat(x, RAD_F32, rows, n, n) };
    RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", n), RAD_F64("alpha", alpha),
                     RAD_STR("dtype", dtype) };
    return issue(ctx, "add_scaled", t, 3, p, 4);
}

inline int feed_forward(const Geometry& g, const float* gateup, const float* gateup_b,
                        const float* down, const float* down_b, const float* norm_w,
                        Workspace& ws, Issue issue, void* ctx, float* out_scaled) {
    const char* dt = g.dtype;
    const int64_t R = ws.rows, H = g.hidden, F = g.ffn;
    int rc = rmsnorm(issue, ctx, dt, ws.x.data(), norm_w, ws.h.data(), R, H, g.eps);
    if (rc) return rc;
    rc = gemm(issue, ctx, dt, detail::mat(ws.h.data(), RAD_F32, R, H, H),
              detail::wmat(const_cast<float*>(gateup), RAD_F32, 2 * F, H),
              detail::wmat(const_cast<float*>(gateup_b), RAD_F32, 1, 2 * F), detail::none(),
              detail::mat(ws.gu.data(), RAD_F32, R, 2 * F, 2 * F), R, 2 * F, H);
    if (rc) return rc;
    rc = act_mul_slice(issue, ctx, dt, "silu", ws.gu.data(), R, 2 * F, 0, ws.gu.data(), F,
                       ws.u.data(), R, F);
    if (rc) return rc;
    rc = gemm(issue, ctx, dt, detail::mat(ws.u.data(), RAD_F32, R, F, F),
              detail::wmat(const_cast<float*>(down), RAD_F32, H, F),
              detail::wmat(const_cast<float*>(down_b), RAD_F32, 1, H), detail::none(),
              detail::mat(out_scaled, RAD_F32, R, H, H), R, H, F);
    return rc;
}

}  /* namespace detail */

enum Stage { STAGE_FFN1 = 0, STAGE_ATTN = 1, STAGE_CONV = 2, STAGE_FFN2 = 3, STAGE_ALL = 4 };

inline int block(const Geometry& g, const Layer& L, Workspace& ws, Issue issue, void* ctx,
                 const int32_t* positions, Stage stop = STAGE_ALL) {
    using detail::mat;
    using detail::none;
    using detail::wmat;
    if (!issue || !positions) return RAD_E_INVAL;
    const char* dt = g.dtype;
    const int64_t R = ws.rows, H = g.hidden, hd = g.head_dim, nh = g.heads;
    std::vector<float> tmp((size_t)(R * H), 0.0f);
    int rc;

    rc = detail::feed_forward(g, L.ffn1_gateup, L.ffn1_gateup_b, L.ffn1_down, L.ffn1_down_b,
                              L.norm_ffn1, ws, issue, ctx, tmp.data());
    if (rc) return rc;
    rc = detail::add_scaled(issue, ctx, dt, ws.x.data(), tmp.data(), g.ffn_scale, R, H);
    if (rc) return rc;
    if (stop == STAGE_FFN1) return RAD_OK;

    rc = detail::rmsnorm(issue, ctx, dt, ws.x.data(), L.norm_att, ws.h.data(), R, H, g.eps);
    if (rc) return rc;
    rc = detail::gemm(issue, ctx, dt, mat(ws.h.data(), RAD_F32, R, H, H),
                      wmat(const_cast<float*>(L.att_qkv), RAD_F32, 3 * H, H),
                      none(), none(), mat(ws.qkv.data(), RAD_F32, R, 3 * H, 3 * H), R, 3 * H, H);
    if (rc) return rc;
    {
        RadTensor t[4] = { mat(ws.qkv.data(), RAD_F32, R, 3 * H, 3 * H),
                           detail::vec(const_cast<int32_t*>(positions), RAD_I32, R),
                           wmat(const_cast<float*>(L.att_qn), RAD_F32, 1, hd),
                           wmat(const_cast<float*>(L.att_kn), RAD_F32, 1, hd) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("head_dim", hd), RAD_INT("n_head", nh),
                         RAD_INT("n_head_kv", nh), RAD_F64("theta", g.theta),
                         RAD_F64("eps", g.eps), RAD_STR("mode", "neox") };
        rc = issue(ctx, "qk_norm_rope", t, 4, p, 7);
        if (rc) return rc;
    }
    {
        const int32_t pitch = 3 * (int32_t)H;
        RadTensor t[5] = { mat(ws.qkv.data(), RAD_F32, R, H, pitch),
                           mat(ws.qkv.data() + H, RAD_F32, R, H, pitch),
                           mat(ws.qkv.data() + 2 * H, RAD_F32, R, H, pitch),
                           detail::vec(ws.cu.data(), RAD_I32, 2),
                           mat(ws.att.data(), RAD_F32, R, H, H) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("head_dim", hd), RAD_INT("gqa", 1),
                         RAD_INT("causal", 0), RAD_STR("dtype", dt),
                         RAD_F64("scale", 1.0 / std::sqrt((double)hd)) };
        rc = issue(ctx, "attn_dense", t, 5, p, 6);
        if (rc) return rc;
    }
    rc = detail::gemm(issue, ctx, dt, mat(ws.att.data(), RAD_F32, R, H, H),
                      wmat(const_cast<float*>(L.att_o), RAD_F32, H, H),
                      wmat(const_cast<float*>(L.att_o_b), RAD_F32, 1, H),
                      mat(ws.x.data(), RAD_F32, R, H, H), mat(ws.x.data(), RAD_F32, R, H, H),
                      R, H, H);
    if (rc) return rc;
    if (stop == STAGE_ATTN) return RAD_OK;

    rc = detail::rmsnorm(issue, ctx, dt, ws.x.data(), L.norm_conv, ws.h.data(), R, H, g.eps);
    if (rc) return rc;
    rc = detail::gemm(issue, ctx, dt, mat(ws.h.data(), RAD_F32, R, H, H),
                      wmat(const_cast<float*>(L.conv_pw1), RAD_F32, 2 * H, H),
                      wmat(const_cast<float*>(L.conv_pw1_b), RAD_F32, 1, 2 * H), none(),
                      mat(ws.pc1.data(), RAD_F32, R, 2 * H, 2 * H), R, 2 * H, H);
    if (rc) return rc;
    rc = detail::act_mul_slice(issue, ctx, dt, "sigmoid", ws.pc1.data(), R, 2 * H, H,
                               ws.pc1.data(), 0, ws.glu.data(), R, H);
    if (rc) return rc;
    {
        RadTensor t[5] = { mat(ws.glu.data(), RAD_F32, R, H, H),
                           wmat(const_cast<float*>(L.conv_dw), RAD_F32, H, g.conv_k * g.conv_k),
                           wmat(const_cast<float*>(L.conv_dw_b), RAD_F32, 1, H),
                           none(),
                           mat(ws.dw.data(), RAD_F32, R, H, H) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("n", H), RAD_INT("width", 1),
                         RAD_INT("k", g.conv_k), RAD_STR("act", "none"), RAD_STR("dtype", dt) };
        rc = issue(ctx, "conv2d_dw", t, 5, p, 6);
        if (rc) return rc;
    }
    rc = detail::silu(issue, ctx, dt, ws.dw.data(), R, H);
    if (rc) return rc;
    rc = detail::gemm(issue, ctx, dt, mat(ws.dw.data(), RAD_F32, R, H, H),
                      wmat(const_cast<float*>(L.conv_pw2), RAD_F32, H, H),
                      wmat(const_cast<float*>(L.conv_pw2_b), RAD_F32, 1, H),
                      mat(ws.x.data(), RAD_F32, R, H, H), mat(ws.x.data(), RAD_F32, R, H, H),
                      R, H, H);
    if (rc) return rc;
    if (stop == STAGE_CONV) return RAD_OK;

    rc = detail::feed_forward(g, L.ffn2_gateup, L.ffn2_gateup_b, L.ffn2_down, L.ffn2_down_b,
                              L.norm_ffn2, ws, issue, ctx, tmp.data());
    if (rc) return rc;
    return detail::add_scaled(issue, ctx, dt, ws.x.data(), tmp.data(), g.ffn_scale, R, H);
}

inline int stack(const Geometry& g, const Layer* layers, int64_t depth, const float* final_norm_w,
                 Workspace& ws, Issue issue, void* ctx, const float* in, const int32_t* positions,
                 float* out) {
    if (!in || !out || !positions || depth < 0) return RAD_E_INVAL;
    ws.load(in);
    for (int64_t l = 0; l < depth; ++l) {
        const int rc = block(g, layers[l], ws, issue, ctx, positions);
        if (rc) return rc;
    }
    return detail::rmsnorm(issue, ctx, g.dtype, ws.x.data(), final_norm_w, out, ws.rows,
                           g.hidden, g.eps);
}
}  /* namespace cohenc */
}  /* namespace arch */
}  /* namespace rad */

#endif
