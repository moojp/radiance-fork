#ifndef RAD_BLOCK_COHEREASR_SUB_H
#define RAD_BLOCK_COHEREASR_SUB_H

#include "rad_types.h"

#include <cstddef>
#include <cstring>
#include <vector>

namespace rad {
namespace arch {
namespace cohsub {

using Issue = int (*)(void* ctx, const char* op, const RadTensor* t, int nt,
                      const RadParam* p, int np);

struct Geometry {
    int64_t mel = 0;
    int64_t chan = 0;
    int64_t hidden = 0;
    int64_t stages = 0;
    const char* dtype = "f32";
    int64_t merge() const { return int64_t(1) << stages; }
    int64_t mel_out() const { return mel >> stages; }
    int64_t flat() const { return chan * mel_out(); }
};

struct Weights {
    const float* c0_w = nullptr;
    const float* c0_b = nullptr;
    const float* c1_w = nullptr;
    const float* c1_b = nullptr;
    const float* p1_w = nullptr;
    const float* p1_b = nullptr;
    const float* c2_w = nullptr;
    const float* c2_b = nullptr;
    const float* p2_w = nullptr;
    const float* p2_b = nullptr;
    const float* out_w = nullptr;
    const float* out_b = nullptr;
};

struct Workspace {
    int64_t frames = 0;
    std::vector<float> s[4];
    std::vector<int32_t> cu;
    int init(const Geometry& g, int64_t frames) {
        const int64_t mg = g.merge();
        if (g.mel <= 0 || g.chan <= 0 || g.stages <= 0 || frames <= 0 || frames % mg ||
            g.mel % mg)
            return RAD_E_SHAPE;
        this->frames = frames;
        const int64_t C = g.chan;
        s[0].assign((size_t)((frames / 2) * (g.mel / 2) * C), 0.0f);
        s[1].assign((size_t)((frames / 4) * (g.mel / 4) * C), 0.0f);
        s[2].assign((size_t)((frames / 4) * (g.mel / 4) * C), 0.0f);
        s[3].assign((size_t)((frames / 8) * (g.mel / 8) * C), 0.0f);
        cu.assign(2, 0);
        cu[1] = (int32_t)frames;
        return RAD_OK;
    }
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

inline RadTensor wmat(void* d, uint32_t dt, int64_t n) { return mat(d, dt, n, 1, 1); }

inline RadTensor none() {
    RadTensor r{};
    r.data = nullptr;
    r.dtype = RAD_F32;
    r.rank = 2;
    return r;
}

}  /* namespace detail */

inline int conv2d(Issue issue, void* ctx, const char* dtype,
                  const RadTensor& x, const RadTensor& w, const RadTensor& cu,
                  const RadTensor& valid, const RadTensor& y, const RadTensor& b,
                  int64_t M, int64_t width, int64_t cin, int64_t cout, int64_t k,
                  int64_t stride, int64_t pad, int64_t cu_div, int64_t valid_stride) {
    RadTensor t[6] = { x, w, cu, valid, y, b };
    RadParam p[] = { RAD_INT("M", M), RAD_INT("width", width), RAD_INT("cin", cin),
                     RAD_INT("cout", cout), RAD_INT("kh", k), RAD_INT("kw", k),
                     RAD_INT("stride", stride), RAD_INT("pad", pad),
                     RAD_INT("cu_div", cu_div), RAD_INT("valid_stride", valid_stride),
                     RAD_STR("dtype", dtype) };
    return issue(ctx, "conv2d", t, 6, p, 11);
}

inline int gemm(Issue issue, void* ctx, const char* dtype,
                const RadTensor& a, const RadTensor& b, const RadTensor& bias,
                const RadTensor& res, const RadTensor& y, int64_t M, int64_t N, int64_t K) {
    RadTensor t[5] = { a, b, bias, res, y };
    RadParam p[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                     RAD_STR("dtype", dtype), RAD_STR("act", "none") };
    return issue(ctx, "gemm_nt_bias", t, 5, p, 5);
}

inline int silu(Issue issue, void* ctx, const char* dtype, float* io, int64_t rows, int64_t n) {
    RadTensor t[2] = { detail::mat(io, RAD_F32, rows, n, n),
                       detail::mat(io, RAD_F32, rows, n, n) };
    RadParam p[] = { RAD_INT("M", rows), RAD_INT("n", n), RAD_STR("dtype", dtype) };
    return issue(ctx, "silu", t, 2, p, 3);
}

inline int forward(const Geometry& g, const Weights& W, Workspace& ws, Issue issue, void* ctx,
                   const float* mel, const int32_t* valid, float* out) {
    using detail::mat;
    using detail::none;
    using detail::wmat;
    if (!issue || !mel || !valid || !out) return RAD_E_INVAL;
    const int64_t P = ws.frames, C = g.chan, mg = g.merge(), M = P / mg;
    const uint32_t F32 = RAD_F32, I32 = RAD_I32;
    const char* dt = g.dtype;
    const int64_t w0 = g.mel / 2, w1 = g.mel / 4, wq = g.mel_out();
    RadTensor v = mat(const_cast<int32_t*>(valid), I32, P, 1, 1);
    RadTensor cu = mat(ws.cu.data(), I32, 2, 1, 1);
    int rc;

    rc = conv2d(issue, ctx, dt, mat(const_cast<float*>(mel), F32, P, g.mel, g.mel),
                wmat(const_cast<float*>(W.c0_w), F32, C * 9), cu, v,
                mat(ws.s[0].data(), F32, P / 2, w0 * C, w0 * C),
                wmat(const_cast<float*>(W.c0_b), F32, C),
                P, g.mel, 1, C, 3, 2, 1, 1, 1);
    if (rc) return rc;
    rc = silu(issue, ctx, dt, ws.s[0].data(), (P / 2) * w0, C);
    if (rc) return rc;

    rc = conv2d(issue, ctx, dt, mat(ws.s[0].data(), F32, P / 2, w0 * C, w0 * C),
                wmat(const_cast<float*>(W.c1_w), F32, C * C * 9), cu, v,
                mat(ws.s[1].data(), F32, P / 4, w1 * C, w1 * C),
                wmat(const_cast<float*>(W.c1_b), F32, C),
                P / 2, w0, C, C, 3, 2, 1, 2, 2);
    if (rc) return rc;

    rc = gemm(issue, ctx, dt, mat(ws.s[1].data(), F32, (P / 4) * w1, C, C),
              mat(const_cast<float*>(W.p1_w), F32, C, C, C),
              mat(const_cast<float*>(W.p1_b), F32, 1, C, C), none(),
              mat(ws.s[2].data(), F32, (P / 4) * w1, C, C), (P / 4) * w1, C, C);
    if (rc) return rc;
    rc = silu(issue, ctx, dt, ws.s[2].data(), (P / 4) * w1, C);
    if (rc) return rc;

    rc = conv2d(issue, ctx, dt, mat(ws.s[2].data(), F32, P / 4, w1 * C, w1 * C),
                wmat(const_cast<float*>(W.c2_w), F32, C * C * 9), cu, v,
                mat(ws.s[3].data(), F32, M * wq, wq * C, wq * C),
                wmat(const_cast<float*>(W.c2_b), F32, C),
                P / 4, w1, C, C, 3, 2, 1, 4, 4);
    if (rc) return rc;

    const int64_t rows = M * wq;
    rc = gemm(issue, ctx, dt, mat(ws.s[3].data(), F32, rows, C, C),
              mat(const_cast<float*>(W.p2_w), F32, C, C, C),
              mat(const_cast<float*>(W.p2_b), F32, 1, C, C), none(),
              mat(ws.s[0].data(), F32, rows, C, C), rows, C, C);
    if (rc) return rc;
    rc = silu(issue, ctx, dt, ws.s[0].data(), rows, C);
    if (rc) return rc;
    return gemm(issue, ctx, dt, mat(ws.s[0].data(), F32, M, g.flat(), g.flat()),
                mat(const_cast<float*>(W.out_w), F32, g.hidden, g.flat(), g.flat()),
                mat(const_cast<float*>(W.out_b), F32, 1, g.hidden, g.hidden), none(),
                mat(out, F32, M, g.hidden, g.hidden), M, g.hidden, g.flat());
}
}  /* namespace cohsub */
}  /* namespace arch */
}  /* namespace rad */

#endif
