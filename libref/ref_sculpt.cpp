/* ref_sculpt.cpp -- Sculpt-E sparse prefill attention (docs/CONTRACT.md of
 * fsn007fsn007/sculptattention-executorch, Section 2), as a paged-KV op.
 *
 * This is the oracle for the HIP `sculpt_attn` row: same operand layout as
 * `attn_paged` (q, kv, block_table, seqused, kdes, vdes, cu_seqlens, out),
 * plus Sculpt parameters. Selection is computed here from dequantized keys
 * exactly as the NumPy spec reference `sculpt-radiance/reference/sculpt_ref.py`
 * defines it (float64 there; f32 here, per libref's numeric contract), so a
 * device kernel is checked against the same rule the spec tests pin down.
 *
 * Per unit (one KV head x one query page of `page_size` tokens), a sparse
 * row attends to the disjoint union of:
 *   1. the header: keys [0, page_size * seg_pages),
 *   2. hot keys: per finalised far segment, the `page_size * hot_pages`
 *      keys farthest (squared distance) from the segment mean key,
 *      ties to the lower position,
 *   3. expansion pages (only when hash32(seed, kv_head, page) % 1024 <
 *      f_per1024): the top x_t far pages by query/key page-representative
 *      score (mean / peak / outlier, max over the 8 PAIRS), hot keys
 *      excluded, x_t = min((x_permille * (page + 1) + 500) / 1000, n_valid),
 *   4. the local window: keys [Lp * page_size, pos], causal, where
 *      Lp = floor(max(page - local_pages, 0) / seg_pages) * seg_pages.
 * A row is dense causal instead when kv_len <= dense_kv_threshold, when
 * the page has no finalised far segment, or when pos >= dense_from
 * (dense_from < 0 disables the tail rule). Decode-band rows (a sequence
 * whose query length is 1) are dense by construction: used == 0.
 *
 * Only the bf16/f16/f32/fp8 dense caches and the int8 cache (RAD_I8,
 * 2 * head_dim + 4 bytes per slot, per-token f16 K/V scales) are
 * supported; the rotated int4/int6 caches are refused. Summation order is
 * fixed (ascending key order in the order the union is built), no FMA.
 */
#include "ref_common.h"
#include "ref_ops.h"      /* REF_OP_DECL: gives ref_sculpt_attn C linkage */
#include "rad_kv_i4r.h"   /* rad_kvr_bits: refuse the rotated int4/int6 caches */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace ref;

namespace {

enum { SC_HD_MAX = 2048 };

/* Bit-exact with upstream kernel/sculpt_ref.py::hash32. */
uint32_t sculpt_hash32(int64_t seed, int64_t g, int64_t t) {
    uint32_t h = (uint32_t)((seed * 0x1E3779B1LL + g * 0x05EBCA77LL +
                             t * 0x42B2AE3DLL + 0x27D4EB2FL) & 0xFFFFFFFFLL);
    h ^= h >> 15;
    h = h * 0x2C1B3C6Du;
    h ^= h >> 12;
    h = h * 0x297A2D39u;
    h ^= h >> 15;
    return h;
}

/* (query rep, key rep): 0 mean, 1 peak, 2 outlier. */
const int kPairs[8][2] = {{0, 1}, {1, 0}, {1, 1}, {1, 2},
                          {2, 1}, {0, 2}, {2, 0}, {2, 2}};

struct SculptKV {
    const RadTensor* kv;
    int64_t sb, sh, so, sd;   /* cache strides: block, kv head, slot, element */
    int64_t head_dim, block_size;
    bool i8;
};

static inline float sculpt_i8_scale(const void* cache, int64_t row, int64_t head_dim,
                                    int half) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*)cache + row + 2 * head_dim + 2 * half, sizeof h);
    return f16_to_f32(h);
}

/* One dequantized K (half 0) or V (half 1) element at absolute position
 * `pos` of sequence `s`, KV head `kh`. Unmapped blocks read as zero. */
static inline float sculpt_kv_elem(const SculptKV& v, const RadTensor* bt, int64_t bt_rs,
                                   int64_t bt_cs, int64_t s, int64_t kh, int64_t pos,
                                   int half, int64_t d, float kds, float vds) {
    const int64_t blk = ld_int(bt->dtype, bt->data, s * bt_rs + (pos / v.block_size) * bt_cs);
    if (blk < 0) return 0.0f;
    const int64_t row = blk * v.sb + kh * v.sh + (pos % v.block_size) * v.so;
    if (v.i8) {
        const int8_t code = ((const int8_t*)v.kv->data)[row + half * v.head_dim + d];
        return (float)code * sculpt_i8_scale(v.kv->data, row, v.head_dim, half);
    }
    return ld_dt(v.kv->dtype, v.kv->data, row + (half * v.head_dim + d) * v.sd) *
           (half ? vds : kds);
}

/* Load a whole K row (head_dim floats) for a position. */
static inline void sculpt_load_k(const SculptKV& v, const RadTensor* bt, int64_t bt_rs,
                                 int64_t bt_cs, int64_t s, int64_t kh, int64_t pos,
                                 float kds, float* out) {
    for (int64_t d = 0; d < v.head_dim; ++d)
        out[d] = sculpt_kv_elem(v, bt, bt_rs, bt_cs, s, kh, pos, 0, d, kds, 1.0f);
}

/* Segment hot keys: local indices of the `nh` keys farthest from the
 * segment mean (ties: lower index), returned sorted ascending. */
static std::vector<int64_t> sculpt_seg_hot(const std::vector<float>& kseg, int64_t n,
                                           int64_t head_dim, int64_t nh) {
    std::vector<float> mu((size_t)head_dim, 0.0f);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t d = 0; d < head_dim; ++d) mu[(size_t)d] += kseg[(size_t)(i * head_dim + d)];
    for (int64_t d = 0; d < head_dim; ++d) mu[(size_t)d] /= (float)n;
    std::vector<float> dist((size_t)n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int64_t d = 0; d < head_dim; ++d) {
            const float diff = kseg[(size_t)(i * head_dim + d)] - mu[(size_t)d];
            acc += diff * diff;
        }
        dist[(size_t)i] = acc;
    }
    std::vector<int64_t> order((size_t)n);
    for (int64_t i = 0; i < n; ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (dist[(size_t)a] != dist[(size_t)b]) return dist[(size_t)a] > dist[(size_t)b];
        return a < b;
    });
    std::vector<int64_t> take(order.begin(), order.begin() + std::min<int64_t>(nh, n));
    std::sort(take.begin(), take.end());
    return take;
}

/* Page representatives over the non-hot rows of a page: (3, head_dim) --
 * mean, peak (argmax k . kmean), outlier (argmax |k - kmean|^2).
 * Returns false when every row of the page is hot. */
static bool sculpt_page_reps(const std::vector<float>& kp, int64_t bn, int64_t head_dim,
                             const std::vector<char>& hot, int64_t page_off,
                             std::vector<float>& reps) {
    std::vector<int64_t> rows;
    for (int64_t i = 0; i < bn; ++i)
        if (!hot[(size_t)(page_off + i)]) rows.push_back(i);
    if (rows.empty()) return false;
    reps.assign((size_t)(3 * head_dim), 0.0f);
    for (int64_t i : rows)
        for (int64_t d = 0; d < head_dim; ++d)
            reps[(size_t)d] += kp[(size_t)(i * head_dim + d)];
    for (int64_t d = 0; d < head_dim; ++d) reps[(size_t)d] /= (float)rows.size();
    int64_t peak = rows[0], outlier = rows[0];
    float best_pk = -INFINITY, best_ot = -INFINITY;
    for (int64_t i : rows) {
        float dot = 0.0f, sq = 0.0f;
        for (int64_t d = 0; d < head_dim; ++d) {
            const float x = kp[(size_t)(i * head_dim + d)];
            dot += x * reps[(size_t)d];
            const float diff = x - reps[(size_t)d];
            sq += diff * diff;
        }
        if (dot > best_pk) { best_pk = dot; peak = i; }
        if (sq > best_ot) { best_ot = sq; outlier = i; }
    }
    for (int64_t d = 0; d < head_dim; ++d) {
        reps[(size_t)(head_dim + d)] = kp[(size_t)(peak * head_dim + d)];
        reps[(size_t)(2 * head_dim + d)] = kp[(size_t)(outlier * head_dim + d)];
    }
    return true;
}

/* Query-page representatives over a flat (n, head_dim) row set. */
static void sculpt_query_reps(const std::vector<float>& xs, int64_t n, int64_t head_dim,
                              std::vector<float>& reps) {
    reps.assign((size_t)(3 * head_dim), 0.0f);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t d = 0; d < head_dim; ++d)
            reps[(size_t)d] += xs[(size_t)(i * head_dim + d)];
    for (int64_t d = 0; d < head_dim; ++d) reps[(size_t)d] /= (float)n;
    int64_t peak = 0, outlier = 0;
    float best_pk = -INFINITY, best_ot = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        float dot = 0.0f, sq = 0.0f;
        for (int64_t d = 0; d < head_dim; ++d) {
            const float x = xs[(size_t)(i * head_dim + d)];
            dot += x * reps[(size_t)d];
            const float diff = x - reps[(size_t)d];
            sq += diff * diff;
        }
        if (dot > best_pk) { best_pk = dot; peak = i; }
        if (sq > best_ot) { best_ot = sq; outlier = i; }
    }
    for (int64_t d = 0; d < head_dim; ++d) {
        reps[(size_t)(head_dim + d)] = xs[(size_t)(peak * head_dim + d)];
        reps[(size_t)(2 * head_dim + d)] = xs[(size_t)(outlier * head_dim + d)];
    }
}

}  // namespace

int ref_sculpt_attn(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *kv = &a->t[1], *bt = &a->t[2], *su = &a->t[3], *o = &a->t[7];
    const RadTensor* kdes = t_in(a, 4);
    const RadTensor* vdes = t_in(a, 5);
    const RadTensor* cus  = t_in(a, 6);
    if (!q->data || !kv->data || !bt->data || !su->data || !o->data) return RAD_E_INVAL;

    const int64_t head_dim   = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa        = p_int(a, "gqa", 1);
    const int64_t block_size = p_int(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const int64_t page_size  = p_int(a, "page_size", 128);
    const int64_t seg_pages  = p_int(a, "seg_pages", 32);
    const int64_t hot_pages  = p_int(a, "hot_pages", 1);
    const int64_t local_pages = p_int(a, "local_pages", 8);
    const int64_t x_permille = p_int(a, "x_permille", 60);
    const int64_t f_per1024  = p_int(a, "f_per1024", 512);
    const int64_t seed       = p_int(a, "seed", 0);
    const int64_t dense_thr  = p_int(a, "dense_kv_threshold", 16384);
    const int64_t dense_from = p_int(a, "dense_from", -1);
    if (head_dim <= 0 || head_dim > SC_HD_MAX || gqa <= 0 || block_size <= 0 ||
        page_size <= 0 || seg_pages <= 0 || local_pages < 0 || hot_pages < 0 ||
        x_permille < 0 || x_permille > 1000 || f_per1024 < 0 || f_per1024 > 1024 ||
        dense_thr < 0) return RAD_E_SHAPE;
    if (kv->rank != 4) return RAD_E_SHAPE;
    const int64_t kv_heads = kv->shape[1];
    if (kv_heads <= 0) return RAD_E_SHAPE;
    const int64_t q_heads = gqa * kv_heads;
    if (q->rank >= 3 && q->shape[q->rank - 2] != q_heads) return RAD_E_SHAPE;
    const int64_t n_seq = numel(su);
    const int64_t rows = numel(q) / (q_heads * head_dim);
    if (n_seq <= 0 || rows <= 0) return RAD_E_SHAPE;
    if (!cus && rows % n_seq != 0) return RAD_E_SHAPE;
    if (cus && numel(cus) != n_seq + 1) return RAD_E_SHAPE;
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    if (kv->shape[2] != block_size) return RAD_E_SHAPE;

    SculptKV v{};
    v.kv = kv;
    v.head_dim = head_dim;
    v.block_size = block_size;
    v.sb = kv->stride[0]; v.sh = kv->stride[1]; v.so = kv->stride[2]; v.sd = kv->stride[3];
    v.i8 = kv->dtype == RAD_I8;
    if (v.i8) {
        if (kv->shape[3] != 2 * head_dim + 4 || v.sd != 1) return RAD_E_SHAPE;
    } else if (rad_kvr_bits(kv->dtype) != 0 || kv->shape[3] < 2 * head_dim) {
        return RAD_E_SHAPE;  /* rotated int4/int6 caches: not supported here */
    }

    const int64_t max_blocks = bt->rank >= 2 ? bt->shape[bt->rank - 1] : numel(bt) / n_seq;
    const int64_t bt_rs = bt->rank >= 2 ? bt->stride[bt->rank - 2] : max_blocks;
    const int64_t bt_cs = bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1;
    const int64_t q_rs = row_stride(q, q_heads * head_dim);
    const int64_t q_hs = q->rank >= 3 ? q->stride[q->rank - 2] : head_dim;
    const int64_t q_ds = q->rank >= 2 ? q->stride[q->rank - 1] : 1;
    const int64_t o_rs = row_stride(o, q_heads * head_dim);
    const int64_t o_hs = o->rank >= 3 ? o->stride[o->rank - 2] : head_dim;
    const int64_t o_ds = o->rank >= 2 ? o->stride[o->rank - 1] : 1;
    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));

    const int64_t BN = page_size, G = seg_pages, N = BN * G;

    for (int64_t s = 0; s < n_seq; ++s) {
        const int64_t ctx = ld_int(su->dtype, su->data, offlin(su, s));
        int64_t qlen, qbase;
        if (cus) {
            qbase = cu_at(cus, s);
            qlen = cu_at(cus, s + 1) - qbase;
        } else {
            qlen = rows / n_seq;
            qbase = s * qlen;
        }
        if (qlen <= 0 || ctx <= 0) continue;
        const int64_t q_start = ctx - qlen;
        const bool sparse_call = ctx > dense_thr;

        for (int64_t kh = 0; kh < kv_heads; ++kh) {
            const float kds = v.i8 || !kdes ? 1.0f : ldt(kdes, s * kv_heads + kh);
            const float vds = v.i8 || !vdes ? 1.0f : ldt(vdes, s * kv_heads + kh);

            /* Hot lists for every finalised far segment (segment 1..,
             * fully inside ctx), plus the hot mask over the whole ctx. */
            std::vector<char> hot_mask((size_t)ctx, 0);
            std::vector<std::vector<int64_t>> hot_lists((size_t)(ctx / N + 1));
            if (sparse_call) {
                for (int64_t seg = 1; (seg + 1) * N <= ctx; ++seg) {
                    std::vector<float> kseg((size_t)(N * head_dim));
                    for (int64_t i = 0; i < N; ++i)
                        sculpt_load_k(v, bt, bt_rs, bt_cs, s, kh, seg * N + i, kds,
                                      &kseg[(size_t)(i * head_dim)]);
                    hot_lists[(size_t)seg] = sculpt_seg_hot(kseg, N, head_dim, BN * hot_pages);
                    for (int64_t li : hot_lists[(size_t)seg])
                        hot_mask[(size_t)(seg * N + li)] = 1;
                }
            }

            /* Page-representative cache, filled lazily. */
            std::vector<std::vector<float>> rep_cache((size_t)(ctx / BN + 1));
            std::vector<char> rep_done((size_t)(ctx / BN + 1), 0);
            auto page_reps = [&](int64_t p) -> const std::vector<float>* {
                if (rep_done[(size_t)p]) return rep_cache[(size_t)p].empty() ? nullptr
                                                                             : &rep_cache[(size_t)p];
                rep_done[(size_t)p] = 1;
                std::vector<float> kp((size_t)(BN * head_dim));
                for (int64_t i = 0; i < BN; ++i)
                    sculpt_load_k(v, bt, bt_rs, bt_cs, s, kh, p * BN + i, kds,
                                  &kp[(size_t)(i * head_dim)]);
                if (sculpt_page_reps(kp, BN, head_dim, hot_mask, p * BN, rep_cache[(size_t)p]))
                    return &rep_cache[(size_t)p];
                rep_cache[(size_t)p].clear();
                return nullptr;
            };

            for (int64_t t = q_start / BN; t <= (ctx - 1) / BN; ++t) {
                const int64_t r_lo = std::max(t * BN, q_start);
                const int64_t r_hi = std::min((t + 1) * BN, ctx);
                const int64_t Lp = (std::max(t - local_pages, (int64_t)0) / G) * G;
                const int64_t used = std::max(Lp / G - 1, (int64_t)0);
                const bool sparse = sparse_call && used > 0;

                std::vector<int64_t> keyset;
                if (sparse) {
                    for (int64_t j = 0; j < N; ++j) keyset.push_back(j);
                    for (int64_t seg = 1; seg <= used; ++seg)
                        for (int64_t li : hot_lists[(size_t)seg]) keyset.push_back(seg * N + li);
                    /* Global KV-head index: under TP sharding this rank
                     * sees only its own heads, so the draw must use the
                     * global index (rank * kv_heads + kh), not the local
                     * one, or ranks would draw different expansion sets. */
                    if ((sculpt_hash32(seed, a->rank * kv_heads + kh, t) % 1024) <
                        (uint32_t)f_per1024) {
                        std::vector<int64_t> cand;
                        for (int64_t p = G; p < Lp; ++p)
                            if (page_reps(p) != nullptr) cand.push_back(p);
                        const int64_t xt = std::min((x_permille * (t + 1) + 500) / 1000,
                                                    (int64_t)cand.size());
                        if (xt > 0) {
                            std::vector<float> xs;
                            xs.reserve((size_t)((r_hi - r_lo) * gqa * head_dim));
                            for (int64_t pos = r_lo; pos < r_hi; ++pos)
                                for (int64_t h = 0; h < gqa; ++h)
                                    for (int64_t d = 0; d < head_dim; ++d)
                                        xs.push_back(ldt(q, (qbase + pos - q_start) * q_rs +
                                                             (kh * gqa + h) * q_hs + d * q_ds));
                            std::vector<float> qr;
                            sculpt_query_reps(xs, (int64_t)xs.size() / head_dim, head_dim, qr);
                            std::vector<float> scores(cand.size(), -INFINITY);
                            for (size_t ci = 0; ci < cand.size(); ++ci) {
                                const std::vector<float>& kr = *page_reps(cand[ci]);
                                float best = -INFINITY;
                                for (const auto& pr : kPairs) {
                                    float dot = 0.0f;
                                    for (int64_t d = 0; d < head_dim; ++d)
                                        dot += qr[(size_t)(pr[0] * head_dim + d)] *
                                               kr[(size_t)(pr[1] * head_dim + d)];
                                    if (dot > best) best = dot;
                                }
                                scores[ci] = best;
                            }
                            std::vector<int64_t> order(cand.size());
                            for (size_t ci = 0; ci < cand.size(); ++ci) order[ci] = (int64_t)ci;
                            std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                                if (scores[(size_t)a] != scores[(size_t)b])
                                    return scores[(size_t)a] > scores[(size_t)b];
                                return cand[(size_t)a] < cand[(size_t)b];
                            });
                            std::vector<int64_t> sel;
                            for (int64_t ci : order) {
                                if ((int64_t)sel.size() >= xt) break;
                                sel.push_back(cand[(size_t)ci]);
                            }
                            std::sort(sel.begin(), sel.end());
                            for (int64_t p : sel)
                                for (int64_t i = 0; i < BN; ++i)
                                    if (!hot_mask[(size_t)(p * BN + i)])
                                        keyset.push_back(p * BN + i);
                        }
                    }
                }

                for (int64_t pos = r_lo; pos < r_hi; ++pos) {
                    const bool dense_row = !sparse || (dense_from >= 0 && pos >= dense_from);
                    std::vector<int64_t> idx;
                    if (dense_row) {
                        idx.reserve((size_t)(pos + 1));
                        for (int64_t j = 0; j <= pos; ++j) idx.push_back(j);
                    } else {
                        idx = keyset;
                        for (int64_t j = Lp * BN; j <= pos; ++j) idx.push_back(j);
                    }
                    for (int64_t h = 0; h < gqa; ++h) {
                        const int64_t gh = kh * gqa + h;
                        const int64_t qb = (qbase + pos - q_start) * q_rs + gh * q_hs;
                        const int64_t ob = (qbase + pos - q_start) * o_rs + gh * o_hs;
                        std::vector<float> qf((size_t)head_dim);
                        for (int64_t d = 0; d < head_dim; ++d) qf[(size_t)d] = ldt(q, qb + d * q_ds);
                        std::vector<float> sc(idx.size());
                        float mx = -INFINITY;
                        for (size_t ui = 0; ui < idx.size(); ++ui) {
                            float dot = 0.0f;
                            for (int64_t d = 0; d < head_dim; ++d)
                                dot += qf[(size_t)d] * sculpt_kv_elem(v, bt, bt_rs, bt_cs, s, kh,
                                                                      idx[ui], 0, d, kds, vds);
                            sc[ui] = dot * scale;
                            if (sc[ui] > mx) mx = sc[ui];
                        }
                        if (mx == -INFINITY) {
                            for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * o_ds, 0.0f);
                            continue;
                        }
                        std::vector<float> acc((size_t)head_dim, 0.0f);
                        float sum = 0.0f;
                        for (size_t ui = 0; ui < idx.size(); ++ui) {
                            const float w = ref_exp(sc[ui] - mx);
                            sum += w;
                            for (int64_t d = 0; d < head_dim; ++d)
                                acc[(size_t)d] += w * sculpt_kv_elem(v, bt, bt_rs, bt_cs, s, kh,
                                                                     idx[ui], 1, d, kds, vds);
                        }
                        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * o_ds, acc[(size_t)d] * inv);
                    }
                }
            }
        }
    }
    return RAD_OK;
}