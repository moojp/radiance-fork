#ifndef RAD_BLOCK_COHEREASR_DEC_H
#define RAD_BLOCK_COHEREASR_DEC_H

#include "rad_types.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace rad {
namespace arch {
namespace cohdec {

using Issue = int (*)(void* ctx, const char* op, const RadTensor* t, int nt,
                      const RadParam* p, int np);

struct Geometry {
    int64_t hidden = 0;
    int64_t heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    int64_t ffn = 0;
    int64_t enc_hidden = 0;
    double  eps = 0.0;
    double  theta = 10000.0;
    const char* dtype = "f32";
    int64_t qkv() const { return (heads + 2 * kv_heads) * head_dim; }
    int64_t cross() const { return heads * head_dim; }
};

struct Layer {
    const float* self_qkv = nullptr;
    const float* self_o = nullptr;
    const float* self_qn = nullptr;
    const float* self_kn = nullptr;
    const float* cross_q = nullptr;
    const float* cross_k = nullptr;
    const float* cross_v = nullptr;
    const float* cross_o = nullptr;
    const float* cross_qn = nullptr;
    const float* cross_kn = nullptr;
    const float* ffn_gateup = nullptr;
    const float* ffn_down = nullptr;
    const float* norm_self = nullptr;
    const float* norm_cross = nullptr;
    const float* norm_ffn = nullptr;
};

struct Workspace {
    int64_t rows = 0, src = 0;
    std::vector<float> x, h, qkv, att, cq, gu, u;
    std::vector<float> bridged, kv_k, kv_v;
    std::vector<int32_t> cu, cu_k;

    int init(const Geometry& g, int64_t rows, int64_t src) {
        if (g.hidden <= 0 || g.heads <= 0 || g.kv_heads <= 0 || g.head_dim <= 0 || g.ffn <= 0 ||
            g.heads * g.head_dim != g.hidden || rows <= 0 || src <= 0)
            return RAD_E_SHAPE;
        this->rows = rows;
        this->src = src;
        const int64_t H = g.hidden;
        x.assign((size_t)(rows * H), 0.0f);
        h.assign((size_t)(rows * H), 0.0f);
        qkv.assign((size_t)(rows * g.qkv()), 0.0f);
        att.assign((size_t)(rows * H), 0.0f);
        cq.assign((size_t)(rows * H), 0.0f);
        gu.assign((size_t)(rows * 2 * g.ffn), 0.0f);
        u.assign((size_t)(rows * g.ffn), 0.0f);
        bridged.assign((size_t)(src * H), 0.0f);
        kv_k.assign((size_t)(src * g.cross()), 0.0f);
        kv_v.assign((size_t)(src * g.cross()), 0.0f);
        cu.assign(2, 0);
        cu[1] = (int32_t)rows;
        cu_k.assign(2, 0);
        cu_k[1] = (int32_t)src;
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

}  /* namespace detail */

enum Stage { STAGE_SELF = 0, STAGE_CROSS = 1, STAGE_FFN = 2, STAGE_ALL = 3 };

inline int bridge(const Geometry& g, Workspace& ws, Issue issue, void* ctx, const float* bridge_w,
                  const float* enc_rows) {
    using detail::gemm;
    using detail::mat;
    using detail::none;
    using detail::wmat;
    if (!issue || !bridge_w || !enc_rows) return RAD_E_INVAL;
    return gemm(issue, ctx, g.dtype, mat(const_cast<float*>(enc_rows), RAD_F32, ws.src,
                                         g.enc_hidden, g.enc_hidden),
                wmat(const_cast<float*>(bridge_w), RAD_F32, g.hidden, g.enc_hidden), none(),
                none(), mat(ws.bridged.data(), RAD_F32, ws.src, g.hidden, g.hidden),
                ws.src, g.hidden, g.enc_hidden);
}

inline int cross_kv(const Geometry& g, const Layer& L, Workspace& ws, Issue issue, void* ctx) {
    using detail::gemm;
    using detail::mat;
    using detail::none;
    using detail::wmat;
    const char* dt = g.dtype;
    const int64_t S = ws.src, H = g.hidden, CX = g.cross(), hd = g.head_dim;
    int rc = gemm(issue, ctx, dt, mat(ws.bridged.data(), RAD_F32, S, H, H),
                  wmat(const_cast<float*>(L.cross_k), RAD_F32, CX, H), none(), none(),
                  mat(ws.kv_k.data(), RAD_F32, S, CX, CX), S, CX, H);
    if (rc) return rc;
    rc = detail::rmsnorm(issue, ctx, dt, ws.kv_k.data(), L.cross_kn, ws.kv_k.data(),
                         S * g.heads, hd, g.eps);
    if (rc) return rc;
    return gemm(issue, ctx, dt, mat(ws.bridged.data(), RAD_F32, S, H, H),
                wmat(const_cast<float*>(L.cross_v), RAD_F32, CX, H), none(), none(),
                mat(ws.kv_v.data(), RAD_F32, S, CX, CX), S, CX, H);
}

inline int layer(const Geometry& g, const Layer& L, Workspace& ws, Issue issue, void* ctx,
                 const int32_t* positions, const float* kv_k, const float* kv_v,
                 Stage stop = STAGE_ALL) {
    using detail::gemm;
    using detail::mat;
    using detail::none;
    using detail::vec;
    using detail::wmat;
    if (!issue || !positions || !kv_k || !kv_v) return RAD_E_INVAL;
    const char* dt = g.dtype;
    const int64_t R = ws.rows, S = ws.src, H = g.hidden, hd = g.head_dim;
    const int64_t QKV = g.qkv(), CX = g.cross();
    int rc;

    rc = detail::rmsnorm(issue, ctx, dt, ws.x.data(), L.norm_self, ws.h.data(), R, H, g.eps);
    if (rc) return rc;
    rc = gemm(issue, ctx, dt, mat(ws.h.data(), RAD_F32, R, H, H),
              wmat(const_cast<float*>(L.self_qkv), RAD_F32, QKV, H), none(), none(),
              mat(ws.qkv.data(), RAD_F32, R, QKV, QKV), R, QKV, H);
    if (rc) return rc;
    {
        RadTensor t[4] = { mat(ws.qkv.data(), RAD_F32, R, QKV, QKV),
                           vec(const_cast<int32_t*>(positions), RAD_I32, R),
                           wmat(const_cast<float*>(L.self_qn), RAD_F32, 1, hd),
                           wmat(const_cast<float*>(L.self_kn), RAD_F32, 1, hd) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("head_dim", hd), RAD_INT("n_head", g.heads),
                         RAD_INT("n_head_kv", g.kv_heads), RAD_F64("theta", g.theta),
                         RAD_F64("eps", g.eps), RAD_STR("mode", "neox") };
        rc = issue(ctx, "qk_norm_rope", t, 4, p, 7);
        if (rc) return rc;
    }
    {
        const int32_t pitch = (int32_t)QKV;
        RadTensor t[5] = { mat(ws.qkv.data(), RAD_F32, R, H, pitch),
                           mat(ws.qkv.data() + H, RAD_F32, R, g.kv_heads * hd, pitch),
                           mat(ws.qkv.data() + H + g.kv_heads * hd, RAD_F32, R, g.kv_heads * hd,
                               pitch),
                           vec(ws.cu.data(), RAD_I32, 2),
                           mat(ws.att.data(), RAD_F32, R, H, H) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("head_dim", hd),
                         RAD_INT("gqa", g.heads / g.kv_heads), RAD_INT("causal", 1),
                         RAD_STR("dtype", dt), RAD_F64("scale", 1.0 / std::sqrt((double)hd)) };
        rc = issue(ctx, "attn_dense", t, 5, p, 6);
        if (rc) return rc;
    }
    rc = gemm(issue, ctx, dt, mat(ws.att.data(), RAD_F32, R, H, H),
              wmat(const_cast<float*>(L.self_o), RAD_F32, H, H), none(),
              mat(ws.x.data(), RAD_F32, R, H, H), mat(ws.x.data(), RAD_F32, R, H, H), R, H, H);
    if (rc) return rc;
    if (stop == STAGE_SELF) return RAD_OK;

    rc = detail::rmsnorm(issue, ctx, dt, ws.x.data(), L.norm_cross, ws.h.data(), R, H, g.eps);
    if (rc) return rc;
    rc = gemm(issue, ctx, dt, mat(ws.h.data(), RAD_F32, R, H, H),
              wmat(const_cast<float*>(L.cross_q), RAD_F32, CX, H), none(), none(),
              mat(ws.qkv.data(), RAD_F32, R, CX, CX), R, CX, H);
    if (rc) return rc;
    rc = detail::rmsnorm(issue, ctx, dt, ws.qkv.data(), L.cross_qn, ws.qkv.data(),
                         R * g.heads, hd, g.eps);
    if (rc) return rc;
    {
        RadTensor t[6] = { mat(ws.qkv.data(), RAD_F32, R, CX, CX),
                           mat(const_cast<float*>(kv_k), RAD_F32, S, CX, CX),
                           mat(const_cast<float*>(kv_v), RAD_F32, S, CX, CX),
                           vec(ws.cu.data(), RAD_I32, 2),
                           vec(ws.cu_k.data(), RAD_I32, 2),
                           mat(ws.cq.data(), RAD_F32, R, H, H) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("head_dim", hd), RAD_INT("gqa", 1),
                         RAD_INT("causal", 0), RAD_STR("dtype", dt),
                         RAD_F64("scale", 1.0 / std::sqrt((double)hd)) };
        rc = issue(ctx, "attn_cross", t, 6, p, 6);
        if (rc) return rc;
    }
    rc = gemm(issue, ctx, dt, mat(ws.cq.data(), RAD_F32, R, H, H),
              wmat(const_cast<float*>(L.cross_o), RAD_F32, H, H), none(),
              mat(ws.x.data(), RAD_F32, R, H, H), mat(ws.x.data(), RAD_F32, R, H, H), R, H, H);
    if (rc) return rc;
    if (stop == STAGE_CROSS) return RAD_OK;

    rc = detail::rmsnorm(issue, ctx, dt, ws.x.data(), L.norm_ffn, ws.h.data(), R, H, g.eps);
    if (rc) return rc;
    rc = gemm(issue, ctx, dt, mat(ws.h.data(), RAD_F32, R, H, H),
              wmat(const_cast<float*>(L.ffn_gateup), RAD_F32, 2 * g.ffn, H), none(), none(),
              mat(ws.gu.data(), RAD_F32, R, 2 * g.ffn, 2 * g.ffn), R, 2 * g.ffn, H);
    if (rc) return rc;
    {
        RadTensor t[3] = { mat(ws.gu.data(), RAD_F32, R, g.ffn, 2 * g.ffn),
                           mat(ws.gu.data() + g.ffn, RAD_F32, R, g.ffn, 2 * g.ffn),
                           mat(ws.u.data(), RAD_F32, R, g.ffn, g.ffn) };
        RadParam p[] = { RAD_INT("M", R), RAD_INT("n", g.ffn), RAD_STR("act", "silu"),
                         RAD_STR("dtype", dt) };
        rc = issue(ctx, "act_mul", t, 3, p, 4);
        if (rc) return rc;
    }
    return gemm(issue, ctx, dt, mat(ws.u.data(), RAD_F32, R, g.ffn, g.ffn),
                wmat(const_cast<float*>(L.ffn_down), RAD_F32, H, g.ffn), none(),
                mat(ws.x.data(), RAD_F32, R, H, H), mat(ws.x.data(), RAD_F32, R, H, H),
                R, H, g.ffn);
}
}  /* namespace cohdec */
}  /* namespace arch */
}  /* namespace rad */

#endif
