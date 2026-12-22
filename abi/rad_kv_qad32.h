/* rad_kv_qad32.h -- the QAD group-32 INT4 KV cache (kv-cache-dtype qad32), defined once.
 *
 * A separate family from the rotated rad_kvr caches (abi/rad_kv_i4r.h): asymmetric, one f16 scale
 * AND one f16 FRACTIONAL offset per 32 elements along head_dim, no rotation, no midrise. It is the
 * QAT checkpoint's own encoding (Muse-Glimmer-1.5 qat_quantization_spec.json, kv_cache:
 * fractional_q4, group_size 32, axis head_dim per token per KV head, global_nope_only -- 13
 * full-attention layers; K post qk_norm, V post v_proj), so the store law below reproduces what
 * training simulated and must not be "cleaned up" (no integer zero-points, no absmax-only scales).
 *
 * A token's row in one head is head_dim + head_dim / 4 bytes (rad_kv_row_elems): head_dim code
 * bytes (K head_dim / 2, V head_dim / 2, two nibbles a byte, low nibble first -- element 2j of a
 * half in bits 0-3 of byte j), then per half head_dim / 16 bytes of f16 scales (head_dim / 32
 * groups) and head_dim / 16 bytes of f16 offsets:
 *
 *   [0, HD/2)                    K's codes
 *   [HD/2, HD)                   V's, the same packing
 *   [HD, HD + HD/16)             K's scales   (HD/32 groups x f16)
 *   [HD + HD/16, HD + HD/8)      K's offsets  (f16, fractional)
 *   [HD + HD/8, HD + HD + HD/16) V's scales
 *   [HD + HD + HD/16, HD + HD + HD/4)  V's offsets
 *
 * 160 bytes at head_dim 128 (256 codes + 64 metadata bytes a layer a token).
 *
 * The law, per group g of 32 elements (qat_quantization_spec.json, verbatim):
 *   span   = where(high - low > 0, high - low, abs(high))
 *   scale  = fp16(max(span / 15.0, 2^-24))
 *   offset = fp16(low / scale)                      -- FRACTIONAL zero-point, not rounded
 *   code   = rtne(x / scale - offset).clamp(0, 15)  -- u4
 *   dequant = (code + offset) * scale
 *
 * The offset is fractional: it carries the group's low over the scale's step, so a dequantised
 * value sits on the grid (code + offset) * scale, offset in f16. A reader that wants integer codes
 * in its main dot must not fold the offset into them; the decomposition
 *
 *   dot(a, (q + z) * s) = s * dot(a, q) + s * z * sum(a)
 *
 * keeps the u4 main dot exact and applies the fractional-offset correction and the group scale in
 * the epilogue, with the activation's group sums computed once at activation quantisation and
 * reused across output channels. The metadata (s, z per group) is stored exactly as the law
 * defines it for that; libr3d's qad32_x8_to_f16 (r3dh_dt16.h) is the level path for the kernels
 * that widen straight from the cache, and r3d_qad32::store_head (r3d_kv_i4r.h) is the device
 * store. Group g covers dims [32g, 32g + 32); a gfx11 wave-matrix lane's run t (dims 16t..16t+15)
 * belongs to group t / 2 -- two runs share a group's scale and offset.
 *
 * Every step is in f32 with one IEEE rounding an operation, in an order a GPU wave reproduces;
 * the code's rounding is round-to-nearest-even (rad_round_even_sat), the scale and offset's are
 * f16 conversions (rad_f32_to_f16). A store kernel that follows this writes the same bytes as
 * rad_kv_qad32_quant.
 *
 * Header-only C, no allocation: libref, libavx, the tests and the libr3d selftest share it. */
#ifndef RAD_KV_QAD32_H
#define RAD_KV_QAD32_H

#include <math.h>
#include <stdint.h>

#include "rad_plugin.h"   /* rad_f32_to_f16, rad_f16_to_f32, rad_round_even_sat */

#ifdef __cplusplus
extern "C" {
#endif

#define RAD_KV_QAD32_GROUP 32
#define RAD_KV_QAD32_MIN_SCALE 5.9604644775390625e-8f   /* 2^-24 */

/* A token's row in a head, bytes: the codes of K and V, then each half's scales and offsets. */
static inline int64_t rad_kv_qad32_row_bytes(int64_t head_dim) { return head_dim + head_dim / 4; }
static inline int rad_kv_qad32_hd_ok(int64_t head_dim) {
    return head_dim >= 32 && head_dim <= 256 && (head_dim & (head_dim - 1)) == 0
        && (head_dim % RAD_KV_QAD32_GROUP) == 0;
}
/* Where a half's (0 K, 1 V) codes, scales and offsets start in a row. */
static inline int64_t rad_kv_qad32_code_off(int64_t n, int half) { return (int64_t)half * (n / 2); }
static inline int64_t rad_kv_qad32_scale_off(int64_t n, int half) { return n + (int64_t)half * (n / 8); }
static inline int64_t rad_kv_qad32_zero_off(int64_t n, int half) {
    return n + (int64_t)half * (n / 8) + n / 16;
}

/* A group's scale and offset from its values (the law above), the scale as f16-rounded f32 and
 * the offset as f16-rounded f32. */
static inline void rad_kv_qad32_meta(const float* g, int n, float* scale, float* offset) {
    float hi = g[0], lo = g[0];
    for (int i = 1; i < n; ++i) { hi = fmaxf(hi, g[i]); lo = fminf(lo, g[i]); }
    const float span = (hi - lo > 0.0f) ? hi - lo : fabsf(hi);
    *scale = rad_f16_to_f32(rad_f32_to_f16(fmaxf(span / 15.0f, RAD_KV_QAD32_MIN_SCALE)));
    *offset = rad_f16_to_f32(rad_f32_to_f16(*scale > 0.0f ? lo / *scale : 0.0f));
}
/* x's code against a group's scale and offset: rtne(x / scale - offset), clamped to [0, 15]. */
static inline int rad_kv_qad32_code_of(float x, float scale, float offset) {
    if (!(scale > 0.0f)) return 0;
    return (int)rad_round_even_sat(x / scale - offset, 0.0, 15.0);
}
/* x's dequantised value: (code + offset) * scale. */
static inline float rad_kv_qad32_level(int c, float scale, float offset) {
    return ((float)c + offset) * scale;
}

/* Quantise a half's head x[0..n), n a multiple of 32: n/2 code bytes at `codes`, the head_dim/32
 * group scales at `scales` and offsets at `offsets` (f16 each). */
static inline void rad_kv_qad32_quant(const float* x, int n, uint8_t* codes,
                                      uint16_t* scales, uint16_t* offsets) {
    const int groups = n / RAD_KV_QAD32_GROUP;
    for (int g = 0; g < groups; ++g) {
        float s, z;
        rad_kv_qad32_meta(x + (size_t)g * RAD_KV_QAD32_GROUP, RAD_KV_QAD32_GROUP, &s, &z);
        scales[g] = rad_f32_to_f16(s);
        offsets[g] = rad_f32_to_f16(z);
    }
    for (int i = 0; i + 1 < n; i += 2) {
        const int g = i / RAD_KV_QAD32_GROUP;
        const float s = rad_f16_to_f32(scales[g]), z = rad_f16_to_f32(offsets[g]);
        const int c0 = rad_kv_qad32_code_of(x[i], s, z), c1 = rad_kv_qad32_code_of(x[i + 1], s, z);
        codes[i >> 1] = (uint8_t)(((unsigned)c0) | (((unsigned)c1) << 4));
    }
}
/* One head of K (half 0) or V (half 1) into its token's row `row` (rad_kv_qad32_row_bytes).
 * Touches only that half's bytes. */
static inline void rad_kv_qad32_put(uint8_t* row, int n, int half, const float* x) {
    rad_kv_qad32_quant(x, n, (uint8_t*)(row + rad_kv_qad32_code_off(n, half)),
                       (uint16_t*)(row + rad_kv_qad32_scale_off(n, half)),
                       (uint16_t*)(row + rad_kv_qad32_zero_off(n, half)));
}
/* A row's K (half 0) or V (half 1), dequantised: x[d] = (code + offset) * scale. */
static inline void rad_kv_qad32_get(const uint8_t* row, int n, int half, float* x) {
    const uint8_t* codes = row + rad_kv_qad32_code_off(n, half);
    const uint16_t* scales = (const uint16_t*)(row + rad_kv_qad32_scale_off(n, half));
    const uint16_t* offsets = (const uint16_t*)(row + rad_kv_qad32_zero_off(n, half));
    for (int i = 0; i < n; ++i) {
        const int g = i / RAD_KV_QAD32_GROUP;
        const int c = (codes[i >> 1] >> ((i & 1) * 4)) & 15;
        x[i] = rad_kv_qad32_level(c, rad_f16_to_f32(scales[g]), rad_f16_to_f32(offsets[g]));
    }
}
/* Element d's code of K (half 0) or V (half 1) in a row. */
static inline int rad_kv_qad32_code(const uint8_t* row, int n, int half, int d) {
    return ((row + rad_kv_qad32_code_off(n, half))[d >> 1] >> ((d & 1) * 4)) & 15;
}

#ifdef __cplusplus
}
#endif
#endif /* RAD_KV_QAD32_H */