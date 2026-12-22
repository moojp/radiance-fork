/* core/solospec/litetree.cpp -- LiteTree conditional candidate scorer and greedy tree builder. */
#include "litetree.h"

#include "../format/safetensors.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "rad_types.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_set>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define RAD_LT_HAVE_X86_AVX2 1
#endif

namespace rad {
namespace solospec {

namespace {

int fail(std::string* err, int rc, std::string msg) { if (err) *err = std::move(msg); return rc; }

int load_vec(const SafeTensorsFile& st, const char* name, std::vector<float>* out,
             std::vector<int64_t>* shape_out, std::string* err) {
    const StTensor* t = st.find(name);
    if (!t || !t->data) return fail(err, RAD_E_FORMAT, std::string("litetree: missing tensor '") + name + "'");
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16 && t->dtype != RAD_F16)
        return fail(err, RAD_E_DTYPE, fmt("litetree: tensor '%s' has unsupported dtype '%s'", name, t->dtype_str.c_str()));
    int64_t n = 1;
    for (int64_t d : t->shape) {
        if (d <= 0 || n > (int64_t)(1ll << 30) / d) return fail(err, RAD_E_SHAPE, fmt("litetree: tensor '%s' has invalid shape", name));
        n *= d;
    }
    out->resize((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        const float v = rad_load_f32(t->data, t->dtype, i);
        if (!std::isfinite(v)) return fail(err, RAD_E_FORMAT, fmt("litetree: tensor '%s' contains non-finite value", name));
        (*out)[(size_t)i] = v;
    }
    if (shape_out) *shape_out = t->shape;
    return RAD_OK;
}

inline void rms_norm(const float* x, float* y, int64_t n) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / std::sqrt(ss / (double)n + 1e-5));
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv;
}

inline void layer_norm_inplace(float* x, int64_t n) {
    double sum = 0.0, var = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += (double)x[i];
    const double mean = sum / (double)n;
    for (int64_t i = 0; i < n; ++i) { const double d = (double)x[i] - mean; var += d * d; }
    const float inv = (float)(1.0 / std::sqrt(var / (double)n + 1e-5));
    for (int64_t i = 0; i < n; ++i) x[i] = (float)(((double)x[i] - mean) * inv);
}

#ifdef RAD_LT_HAVE_X86_AVX2
bool lt_has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

__attribute__((target("avx2,fma")))
float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
float dot_f32_avx2(const float* a, const float* b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float s = hsum256(s0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

/* C[M, N] = A[M, K] @ B[N, K]^T: outer over B rows so each row of B stays L1-resident across all M
 * rows of A (streamed once instead of M/4 times), tiled 4 rows of A at a time. */
__attribute__((target("avx2,fma")))
void gemm_nt_f32_avx2(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda,
                      const float* B, int64_t ldb, float* C, int64_t ldc) {
    for (int64_t n = 0; n < N; ++n) {
        const float* b = B + n * ldb;
        int64_t m = 0;
        for (; m + 4 <= M; m += 4) {
            const float *a0 = A + m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            __m256 v0a = _mm256_setzero_ps(), v0b = _mm256_setzero_ps();
            __m256 v1a = _mm256_setzero_ps(), v1b = _mm256_setzero_ps();
            __m256 v2a = _mm256_setzero_ps(), v2b = _mm256_setzero_ps();
            __m256 v3a = _mm256_setzero_ps(), v3b = _mm256_setzero_ps();
            int64_t k = 0;
            for (; k + 16 <= K; k += 16) {
                const __m256 ba = _mm256_loadu_ps(b + k), bb = _mm256_loadu_ps(b + k + 8);
                v0a = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), ba, v0a);
                v0b = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k + 8), bb, v0b);
                v1a = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), ba, v1a);
                v1b = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k + 8), bb, v1b);
                v2a = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), ba, v2a);
                v2b = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k + 8), bb, v2b);
                v3a = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), ba, v3a);
                v3b = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k + 8), bb, v3b);
            }
            v0a = _mm256_add_ps(v0a, v0b); v1a = _mm256_add_ps(v1a, v1b);
            v2a = _mm256_add_ps(v2a, v2b); v3a = _mm256_add_ps(v3a, v3b);
            for (; k + 8 <= K; k += 8) {
                const __m256 ba = _mm256_loadu_ps(b + k);
                v0a = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), ba, v0a);
                v1a = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), ba, v1a);
                v2a = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), ba, v2a);
                v3a = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), ba, v3a);
            }
            float r0 = hsum256(v0a), r1 = hsum256(v1a), r2 = hsum256(v2a), r3 = hsum256(v3a);
            for (; k < K; ++k) {
                const float bv = b[k];
                r0 += a0[k] * bv; r1 += a1[k] * bv; r2 += a2[k] * bv; r3 += a3[k] * bv;
            }
            C[m * ldc + n] = r0; C[(m + 1) * ldc + n] = r1;
            C[(m + 2) * ldc + n] = r2; C[(m + 3) * ldc + n] = r3;
        }
        for (; m < M; ++m) C[m * ldc + n] = dot_f32_avx2(A + m * lda, b, K);
    }
}
#endif

inline float dot_f32(const float* a, const float* b, int64_t n) {
#ifdef RAD_LT_HAVE_X86_AVX2
    if (lt_has_avx2_fma()) return dot_f32_avx2(a, b, n);
#endif
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i] * b[i];         s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4]; s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6]; s7 += a[i + 7] * b[i + 7];
    }
    float s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void gemm_nt_f32(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda,
                 const float* B, int64_t ldb, float* C, int64_t ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#ifdef RAD_LT_HAVE_X86_AVX2
    if (lt_has_avx2_fma()) { gemm_nt_f32_avx2(M, N, K, A, lda, B, ldb, C, ldc); return; }
#endif
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
            C[m * ldc + n] = dot_f32(A + m * lda, B + n * ldb, K);
}

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }
inline float get_1d(const std::vector<float>& v, int d) {
    return v.empty() ? 0.0f : v[v.size() == 1 ? 0 : (size_t)std::min(d, (int)v.size() - 1)];
}
inline float get_2d(const std::vector<float>& v, int64_t d0, int64_t d1, int i, int j) {
    if (v.empty()) return 0.0f;
    if (v.size() == 1) return v[0];
    if (d0 <= 1) return v[(size_t)std::min<int64_t>(j, (int64_t)v.size() - 1)];
    if (d1 <= 1) return v[(size_t)std::min<int64_t>(i, (int64_t)v.size() - 1)];
    return v[(size_t)(std::min<int64_t>(i, d0 - 1) * d1 + std::min<int64_t>(j, d1 - 1))];
}
void infer_2d(const std::vector<int64_t>& sh, int64_t* d0, int64_t* d1) {
    if (sh.empty()) { *d0 = *d1 = 1; return; }
    if (sh.size() == 1) { *d0 = sh[0]; *d1 = 1; return; }
    int64_t rest = 1;
    for (size_t i = 0; i + 1 < sh.size(); ++i) rest *= sh[i];
    *d0 = rest; *d1 = sh.back();
}

void log_softmax_write(const float* logits, int n_norm, float* dst, int n_write) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < n_norm; ++k) if (std::isfinite(logits[k])) mx = std::max(mx, logits[k]);
    double se = 0.0;
    if (std::isfinite(mx))
        for (int k = 0; k < n_norm; ++k) if (std::isfinite(logits[k])) se += std::exp((double)logits[k] - (double)mx);
    const bool ok = std::isfinite(mx) && se > 0.0;
    const float lse = ok ? (float)((double)mx + std::log(se)) : 0.0f;
    for (int k = 0; k < n_write; ++k)
        dst[k] = (ok && std::isfinite(logits[k])) ? (logits[k] - lse) : -std::numeric_limits<float>::infinity();
}

}  /* namespace */

void LiteTree::clear_cache() { cache_.clear(); lru_.clear(); }

int LiteTree::load(const std::string& path, int64_t exp_de, int64_t exp_dh, std::string* err) {
    schema_ = Schema::None;
    clear_cache();
    SafeTensorsFile st;
    if (st.open(path) != RAD_OK) return fail(err, RAD_E_IO, "litetree: cannot open safetensors file " + path);

    const bool has_can = st.find("w.weight") && st.find("M.weight") && st.find("Wm.weight") && st.find("q.weight");
    const bool has_shk = st.find("w_unary.weight") && st.find("pos_emb.weight") && st.find("scale_lp") && st.find("scale_bi");
    if (!has_can && !has_shk)
        return fail(err, RAD_E_FORMAT, "litetree: " + path + " matches neither NVIDIA Canonical nor SharkQuant schema");

    std::vector<int64_t> sh_wu, sh_wv, sh_wh, sh_m0w, sh_m2w;
    RAD_TRY(load_vec(st, "Wu.weight", &Wu_, &sh_wu, err));
    RAD_TRY(load_vec(st, "Wv.weight", &Wv_, &sh_wv, err));
    RAD_TRY(load_vec(st, "Wh.weight", &Wh_, &sh_wh, err));
    RAD_TRY(load_vec(st, "mlp.0.weight", &mlp0_w_, &sh_m0w, err));
    RAD_TRY(load_vec(st, "mlp.0.bias", &mlp0_b_, nullptr, err));
    RAD_TRY(load_vec(st, "mlp.2.weight", &mlp2_w_, &sh_m2w, err));
    RAD_TRY(load_vec(st, "mlp.2.bias", &mlp2_b_, nullptr, err));

    if (sh_wu.size() != 2 || sh_wv.size() != 2 || sh_wh.size() != 2 || sh_m0w.size() != 2 || sh_m2w.size() != 2)
        return fail(err, RAD_E_SHAPE, "litetree: expected 2D weight matrices in " + path);
    if (sh_wu != sh_wv) return fail(err, RAD_E_SHAPE, "litetree: Wu.weight and Wv.weight shapes disagree");
    if (sh_wu[0] < 1 || sh_wu[0] > 4096 || sh_wu[1] < 1 || sh_wh[1] < 1 ||
        sh_m0w[0] < 1 || sh_m0w[0] > 16384 || sh_m0w[1] < 1 || sh_m0w[1] > 65536)
        return fail(err, RAD_E_SHAPE, "litetree: weight dimensions out of range");
    R_ = (int)sh_wu[0]; d_embed_ = sh_wu[1]; d_h_ = sh_wh[1]; hid_ = (int)sh_m0w[0]; mlp0_in_ = (int)sh_m0w[1];
    if ((exp_de > 0 && d_embed_ != exp_de) || (exp_dh > 0 && d_h_ != exp_dh))
        return fail(err, RAD_E_SHAPE, fmt("litetree: head dims (%lld,%lld) != model (%lld,%lld)",
                                          (long long)d_embed_, (long long)d_h_, (long long)exp_de, (long long)exp_dh));
    if ((int64_t)mlp0_b_.size() != (int64_t)hid_ || sh_m2w[1] != (int64_t)hid_ || (int64_t)mlp2_b_.size() != sh_m2w[0])
        return fail(err, RAD_E_SHAPE, "litetree: MLP layer dimensions are inconsistent");

    if (has_can) {
        for (const char* mk : { "mk_in.weight", "alpha" }) {
            if (!st.find(mk)) continue;
            std::vector<float> mv;
            RAD_TRY(load_vec(st, mk, &mv, nullptr, err));
            for (float v : mv)
                if (v != 0.0f) return fail(err, RAD_E_UNSUPPORTED, fmt("litetree: non-zero Markov '%s' is not supported", mk));
        }
        std::vector<int64_t> sh_M, sh_Wm, sh_g, sh_gh, sh_T;
        RAD_TRY(load_vec(st, "w.weight", &w_unary_, nullptr, err));
        RAD_TRY(load_vec(st, "M.weight", &M_, &sh_M, err));
        RAD_TRY(load_vec(st, "Wm.weight", &Wm_, &sh_Wm, err));
        RAD_TRY(load_vec(st, "q.weight", &q_, nullptr, err));
        RAD_TRY(load_vec(st, "g", &g_, &sh_g, err));
        RAD_TRY(load_vec(st, "gh", &gh_, &sh_gh, err));
        RAD_TRY(load_vec(st, "log_a", &log_a_, nullptr, err));
        RAD_TRY(load_vec(st, "T", &T_, &sh_T, err));
        RAD_TRY(load_vec(st, "eq", &eq_, nullptr, err));
        RAD_TRY(load_vec(st, "bn", &bn_, nullptr, err));
        if ((int64_t)w_unary_.size() != d_embed_ || sh_wh[0] != R_ || sh_M.size() != 2 ||
            sh_M[0] != R_ || sh_M[1] != R_ || sh_Wm.size() != 2 || sh_Wm[1] != R_ ||
            sh_Wm[0] < 1 || sh_Wm[0] > 16384 || q_.size() < 4 || q_.size() % 2 != 0)
            return fail(err, RAD_E_SHAPE, "litetree: canonical head projection shapes are inconsistent");
        const int64_t slots64 = (int64_t)(q_.size() / 2), k64 = slots64 - 1, mh64 = sh_Wm[0];
        const int64_t dh64 = (int64_t)mlp0_in_ - (2 * k64 + 1 + 2 * slots64 + 1 + mh64);
        if (k64 < 1 || k64 > 64 || sh_m2w[0] != k64 + 2 || dh64 < 1 || dh64 > 128)
            return fail(err, RAD_E_SHAPE, "litetree: canonical MLP / depth dimensions out of range");
        m_h_ = (int)mh64; K_ = (int)k64; D_head_ = (int)dh64;
        infer_2d(sh_g, &g_dim0_, &g_dim1_); infer_2d(sh_gh, &gh_dim0_, &gh_dim1_); infer_2d(sh_T, &T_dim0_, &T_dim1_);
        g_2d_ = sh_g.size() >= 2;   g_1d_rank_  = !g_2d_  && sh_g.size() == 1  && sh_g[0] == R_  && sh_g[0] != D_head_;
        gh_2d_ = sh_gh.size() >= 2; gh_1d_rank_ = !gh_2d_ && sh_gh.size() == 1 && sh_gh[0] == R_ && sh_gh[0] != D_head_;
        T_2d_ = sh_T.size() >= 2;
        schema_ = Schema::Canonical;
    } else {
        std::vector<int64_t> sh_pe;
        std::vector<float> v_slp, v_sbi;
        RAD_TRY(load_vec(st, "w_unary.weight", &w_unary_, nullptr, err));
        RAD_TRY(load_vec(st, "pos_emb.weight", &pos_emb_, &sh_pe, err));
        RAD_TRY(load_vec(st, "scale_lp", &v_slp, nullptr, err));
        RAD_TRY(load_vec(st, "scale_bi", &v_sbi, nullptr, err));
        if ((int64_t)w_unary_.size() != d_embed_ || sh_pe.size() != 2 || sh_wh[0] < 1 || sh_wh[0] > 16384 ||
            sh_wh[0] != sh_pe[1] || sh_pe[0] < 1 || sh_pe[0] > 128 ||
            sh_m2w[0] != 1 || v_slp.size() != 1 || v_sbi.size() != 1 || (int64_t)mlp0_in_ != 2 + 2 * sh_wh[0])
            return fail(err, RAD_E_SHAPE, "litetree: SharkQuant head shapes are inconsistent");
        m_h_ = (int)sh_wh[0]; D_head_ = (int)sh_pe[0]; scale_lp_ = v_slp[0]; scale_bi_ = v_sbi[0]; K_ = 0;
        schema_ = Schema::SharkQuant;
    }
    return RAD_OK;
}

int LiteTree::fetch_projs(int D, int K, int32_t root_id, const int32_t* cand_ids, const EmbedFetcher& fetch,
                          const ProjEntry** root_out, std::vector<const ProjEntry*>* cproj_out, std::string* err) {
    /* Touch cache hits first so inserting misses never evicts an entry needed by this call, then
     * batch-project all unique missing token embeddings in two GEMMs (Wv and Wu streamed once). */
    std::vector<int32_t> miss_ids;
    std::unordered_set<int32_t> miss_seen;
    auto check_tid = [&](int32_t tid) {
        if (auto it = cache_.find(tid); it != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
        } else if (miss_seen.insert(tid).second) {
            miss_ids.push_back(tid);
        }
    };
    check_tid(root_id);
    for (int i = 0; i < D * K; ++i) if (cand_ids[i] >= 0) check_tid(cand_ids[i]);

    if (!miss_ids.empty()) {
        const int64_t M = (int64_t)miss_ids.size();
        if (!fetch) return fail(err, RAD_E_IO, "litetree: missing token embedding fetcher");
        std::vector<float> embs((size_t)(M * d_embed_)), ch((size_t)(M * R_)), pa((size_t)(M * R_));
        for (int64_t m = 0; m < M; ++m) {
            float* row = embs.data() + m * d_embed_;
            if (!fetch(miss_ids[(size_t)m], row, d_embed_))
                return fail(err, RAD_E_IO, fmt("litetree: failed to fetch token embedding for id %d", (int)miss_ids[(size_t)m]));
            rms_norm(row, row, d_embed_);
        }
        gemm_nt_f32(M, R_, d_embed_, embs.data(), d_embed_, Wv_.data(), d_embed_, ch.data(), R_);
        gemm_nt_f32(M, R_, d_embed_, embs.data(), d_embed_, Wu_.data(), d_embed_, pa.data(), R_);
        for (int64_t m = 0; m < M; ++m) {
            const int32_t tid = miss_ids[(size_t)m];
            ProjEntry e{
                dot_f32(w_unary_.data(), embs.data() + m * d_embed_, d_embed_),
                std::vector<float>(ch.begin() + (ptrdiff_t)(m * R_), ch.begin() + (ptrdiff_t)((m + 1) * R_)),
                std::vector<float>(pa.begin() + (ptrdiff_t)(m * R_), pa.begin() + (ptrdiff_t)((m + 1) * R_)),
            };
            layer_norm_inplace(e.parent.data(), R_);
            if (cache_.size() >= kMaxCacheEntries) { cache_.erase(lru_.back().first); lru_.pop_back(); }
            lru_.emplace_front(tid, std::move(e));
            cache_[tid] = lru_.begin();
        }
    }

    *root_out = &cache_.at(root_id)->second;
    cproj_out->assign((size_t)(D * K), nullptr);
    for (int i = 0; i < D * K; ++i)
        if (cand_ids[i] >= 0) (*cproj_out)[(size_t)i] = &cache_.at(cand_ids[i])->second;
    return RAD_OK;
}

int LiteTree::score(int D, int K, const int32_t* cand_ids, const float* cand_lp, int32_t root_id,
                    const float* hidden, const EmbedFetcher& fetch, std::vector<float>* out, std::string* err) {
    if (!loaded() || !cand_ids || !cand_lp || !hidden || !out || D <= 0 || K <= 0)
        return fail(err, RAD_E_INVAL, "litetree: invalid score() arguments");
    if (D > D_head_) return fail(err, RAD_E_SHAPE, fmt("litetree: depth %d exceeds head depth %d", D, D_head_));
    if (schema_ == Schema::Canonical && K != K_)
        return fail(err, RAD_E_SHAPE, fmt("litetree: canonical head expects K=%d, got %d", K_, K));
    if ((size_t)D * (size_t)K + 1 > kMaxCacheEntries)
        return fail(err, RAD_E_SHAPE, fmt("litetree: D*K=%d*%d exceeds projection cache capacity %zu", D, K, kMaxCacheEntries));
    const ProjEntry* root_proj = nullptr;
    std::vector<const ProjEntry*> cproj;
    RAD_TRY(fetch_projs(D, K, root_id, cand_ids, fetch, &root_proj, &cproj, err));
    out->resize((size_t)D * (size_t)(K + 1) * (size_t)K);
    return schema_ == Schema::Canonical
        ? score_canonical(D, K, cand_ids, cand_lp, root_id, hidden, root_proj, cproj, out, err)
        : score_sharkquant(D, K, cand_lp, hidden, root_proj, cproj, out);
}

int LiteTree::score_canonical(int D, int K, const int32_t* cand_ids, const float* cand_lp, int32_t root_id,
                              const float* hidden, const ProjEntry* root_proj,
                              const std::vector<const ProjEntry*>& cproj, std::vector<float>* out, std::string*) {
    const int slots = K + 1;
    const float inv_sqrt_r = 1.0f / std::sqrt((float)R_);
    std::vector<float> absent((size_t)D), h_all((size_t)(D * R_)), wm_h((size_t)(D * m_h_)),
                       m_h_vec((size_t)(D * R_)), h_rms((size_t)(D * d_h_));
    for (int d = 0; d < D; ++d) {
        const float* lpd = cand_lp + (size_t)d * (size_t)K;
        float mx = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < K; ++k) if (std::isfinite(lpd[k])) mx = std::max(mx, lpd[k]);
        double se = 0.0;
        if (std::isfinite(mx))
            for (int k = 0; k < K; ++k) if (std::isfinite(lpd[k])) se += std::exp((double)lpd[k] - (double)mx);
        absent[(size_t)d] = (std::isfinite(mx) && se > 0.0)
            ? (float)std::log(std::max(1e-6, -std::expm1(std::min(0.0, (double)mx + std::log(se))))) : 0.0f;
        rms_norm(hidden + (size_t)d * (size_t)d_h_, h_rms.data() + (size_t)d * (size_t)d_h_, d_h_);
    }
    gemm_nt_f32(D, R_, d_h_, h_rms.data(), d_h_, Wh_.data(), d_h_, h_all.data(), R_);
    for (int d = 0; d < D; ++d) layer_norm_inplace(h_all.data() + (size_t)d * (size_t)R_, R_);
    gemm_nt_f32(D, m_h_, R_, h_all.data(), R_, Wm_.data(), R_, wm_h.data(), m_h_);
    gemm_nt_f32(D, R_, R_, h_all.data(), R_, M_.data(), R_, m_h_vec.data(), R_);

    const int ctx_dim = 2 * K + 1 + D_head_, off_slot = ctx_dim, off_plp = off_slot + slots,
              off_rank = off_plp + 1, off_wm = off_rank + slots;
    std::vector<float> ctx((size_t)ctx_dim), row_base((size_t)hid_), act((size_t)hid_),
                       mlp_out((size_t)(K + 2)), query((size_t)R_), q_mul((size_t)R_), q_add((size_t)R_),
                       nb_bonus((size_t)K), logits((size_t)(K + 1));
    auto find_rank = [K](const int32_t* arr, int32_t tok) {
        if (arr && tok >= 0) for (int j = 0; j < K; ++j) if (arr[j] == tok) return j;
        return K;
    };

    for (int d = 0; d < D; ++d) {
        const int32_t *ids_d = cand_ids + d * K, *prev_ids = d > 0 ? ids_d - K : nullptr, *next_ids = d + 1 < D ? ids_d + K : nullptr;
        const float *lp_d = cand_lp + d * K, *prev_lp = d > 0 ? lp_d - K : nullptr;
        for (int k = 0; k < K; ++k) {
            const ProjEntry* cp = cproj[(size_t)(d * K + k)];
            nb_bonus[(size_t)k] = cp ? (cp->unary + q_[(size_t)find_rank(next_ids, ids_d[k])] +
                                        q_[(size_t)(slots + find_rank(prev_ids, ids_d[k]))]) : 0.0f;
        }
        std::fill(ctx.begin(), ctx.end(), 0.0f);
        for (int k = 0; k < K; ++k) {
            ctx[(size_t)k] = std::isfinite(lp_d[k]) ? lp_d[k] : -30.0f;
            ctx[(size_t)(K + k)] = prev_lp ? (std::isfinite(prev_lp[k]) ? prev_lp[k] : -30.0f) : 0.0f;
        }
        ctx[(size_t)(2 * K)] = absent[(size_t)d]; ctx[(size_t)(2 * K + 1 + d)] = 1.0f;
        const float *wmd = wm_h.data() + d * m_h_, *hd = h_all.data() + d * R_, *mhd = m_h_vec.data() + d * R_;
        for (int j = 0; j < hid_; ++j) {
            const float* wr = mlp0_w_.data() + (size_t)j * (size_t)mlp0_in_;
            row_base[(size_t)j] = mlp0_b_[(size_t)j] + dot_f32(wr, ctx.data(), ctx_dim) + dot_f32(wr + off_wm, wmd, m_h_);
        }
        const float la_d = get_1d(log_a_, d), eq_d = get_1d(eq_, d), bn_d = get_1d(bn_, d);
        for (int r = 0; r < R_; ++r) {
            const float g_dr  = g_2d_  ? get_2d(g_,  g_dim0_,  g_dim1_,  d, r) : get_1d(g_,  g_1d_rank_  ? r : d);
            const float gh_dr = gh_2d_ ? get_2d(gh_, gh_dim0_, gh_dim1_, d, r) : get_1d(gh_, gh_1d_rank_ ? r : d);
            q_mul[(size_t)r] = g_dr + mhd[r];
            q_add[(size_t)r] = gh_dr * hd[r];
        }
        for (int s = 0; s < slots; ++s) {
            const bool has_p = d > 0 && s < K;
            const int32_t par_tok = has_p ? prev_ids[s] : root_id;
            const ProjEntry* par_p = has_p ? cproj[(size_t)((d - 1) * K + s)] : root_proj;
            float* dst_row = out->data() + ((size_t)d * (size_t)slots + (size_t)s) * (size_t)K;
            if (!par_p || par_tok < 0) {
                std::fill(dst_row, dst_row + K, -std::numeric_limits<float>::infinity());
                continue;
            }
            const float prev_lp_s = has_p ? (std::isfinite(prev_lp[s]) ? prev_lp[s] : -30.0f) : 0.0f;
            const int rank_s = find_rank(ids_d, par_tok);
            for (int j = 0; j < hid_; ++j) {
                const float* wr = mlp0_w_.data() + (size_t)j * (size_t)mlp0_in_;
                act[(size_t)j] = silu_f32(row_base[(size_t)j] + wr[off_slot + s] + wr[off_plp] * prev_lp_s + wr[off_rank + rank_s]);
            }
            for (int o = 0; o < K + 2; ++o)
                mlp_out[(size_t)o] = mlp2_b_[(size_t)o] + dot_f32(mlp2_w_.data() + (size_t)o * (size_t)hid_, act.data(), hid_);
            const float a_scale = std::exp(std::clamp(la_d + mlp_out[(size_t)(K + 1)], -40.0f, 40.0f));
            for (int r = 0; r < R_; ++r) query[(size_t)r] = par_p->parent[(size_t)r] * q_mul[(size_t)r] + q_add[(size_t)r];
            for (int k = 0; k < K; ++k) {
                const ProjEntry* cp = cproj[(size_t)(d * K + k)];
                if (!cp || ids_d[k] < 0 || !std::isfinite(lp_d[k])) {
                    logits[(size_t)k] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const float bi = dot_f32(query.data(), cp->child.data(), R_) * inv_sqrt_r;
                const float t_dk = T_2d_ ? get_2d(T_, T_dim0_, T_dim1_, d, k) : get_1d(T_, d);
                logits[(size_t)k] = a_scale * lp_d[k] + mlp_out[(size_t)k] + t_dk + nb_bonus[(size_t)k] + bi + (par_tok == ids_d[k] ? eq_d : 0.0f);
            }
            logits[(size_t)K] = absent[(size_t)d] + bn_d + mlp_out[(size_t)K];
            log_softmax_write(logits.data(), K + 1, dst_row, K);
        }
    }
    return RAD_OK;
}

int LiteTree::score_sharkquant(int D, int K, const float* cand_lp, const float* hidden, const ProjEntry* root_proj,
                               const std::vector<const ProjEntry*>& cproj, std::vector<float>* out) {
    const int slots = K + 1;
    std::vector<float> h_rms((size_t)d_h_), ctx((size_t)(2 * m_h_)), row_base((size_t)hid_), logits((size_t)K);
    for (int d = 0; d < D; ++d) {
        const float* lp_d = cand_lp + d * K;
        rms_norm(hidden + (size_t)d * (size_t)d_h_, h_rms.data(), d_h_);
        for (int j = 0; j < m_h_; ++j) {
            ctx[(size_t)j] = dot_f32(Wh_.data() + (size_t)j * (size_t)d_h_, h_rms.data(), d_h_);
            ctx[(size_t)(m_h_ + j)] = pos_emb_[(size_t)(d * m_h_ + j)];
        }
        for (int j = 0; j < hid_; ++j)
            row_base[(size_t)j] = mlp0_b_[(size_t)j] + dot_f32(mlp0_w_.data() + (size_t)j * (size_t)mlp0_in_ + 2, ctx.data(), 2 * m_h_);
        for (int s = 0; s < slots; ++s) {
            const ProjEntry* par_p = (d > 0 && s < K) ? cproj[(size_t)((d - 1) * K + s)] : root_proj;
            float* dst_row = out->data() + ((size_t)d * (size_t)slots + (size_t)s) * (size_t)K;
            if (!par_p) {
                std::fill(dst_row, dst_row + K, -std::numeric_limits<float>::infinity());
                continue;
            }
            const float* pu = par_p->parent.data();
            for (int k = 0; k < K; ++k) {
                const ProjEntry* cp = cproj[(size_t)(d * K + k)];
                if (!cp || !std::isfinite(lp_d[k])) {
                    logits[(size_t)k] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const float bu = dot_f32(pu, cp->child.data(), R_) * scale_bi_ + cp->unary, lpk = lp_d[k];
                float delta = mlp2_b_[0];
                for (int j = 0; j < hid_; ++j) {
                    const float* wr = mlp0_w_.data() + (size_t)j * (size_t)mlp0_in_;
                    delta += mlp2_w_[(size_t)j] * silu_f32(row_base[(size_t)j] + wr[0] * lpk + wr[1] * bu);
                }
                logits[(size_t)k] = scale_lp_ * lpk + bu + delta;
            }
            log_softmax_write(logits.data(), K, dst_row, K);
        }
    }
    return RAD_OK;
}

TreeProposal LiteTree::build_tree(int D, int K, const int32_t* cand_ids, const float* cand_lp,
                                  int32_t root_id, int n_nodes, const float* scores, int stock_cands) {
    TreeProposal tp{ { root_id }, { -1 } };
    if (D <= 0 || K <= 0 || n_nodes <= 1 || !cand_ids || !cand_lp) return tp;
    const int max_draft = std::min(n_nodes - 1, D * K),
              width = scores ? K : std::min(K, std::max(1, stock_cands)), slots = K + 1;
    struct Edge {
        double cost; int64_t order; int depth, slot, parent;
        bool operator>(const Edge& o) const { return cost != o.cost ? cost > o.cost : order > o.order; }
    };
    std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> pq;
    int64_t ord = 0;
    auto push_children = [&](double base_cost, int nd, int pslot, int pidx) {
        for (int j = 0; j < width; ++j) {
            if (cand_ids[(size_t)(nd * K + j)] < 0) continue;
            const float sc = scores ? scores[((size_t)nd * (size_t)slots + (size_t)pslot) * (size_t)K + (size_t)j]
                                    : cand_lp[(size_t)nd * (size_t)K + (size_t)j];
            if (std::isfinite(sc) && sc > -1e20f) pq.push(Edge{ base_cost - (double)sc, ord++, nd, j, pidx });
        }
    };
    push_children(0.0, 0, K, 0);
    for (int step = 0; step < max_draft && !pq.empty(); ++step) {
        const Edge e = pq.top(); pq.pop();
        const int idx = (int)tp.tokens.size();
        tp.tokens.push_back(cand_ids[(size_t)(e.depth * K + e.slot)]);
        tp.parents.push_back(e.parent);
        if (e.depth + 1 < D) push_children(e.cost, e.depth + 1, e.slot, idx);
    }
    return tp;
}

}  /* namespace solospec */
}  /* namespace rad */
