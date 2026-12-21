/* r2d_w4nl_layout.cpp -- the codebook-int4 experts of `moe_gemm_q` at dtype w4nl64a8i8h, as the
 * read kernel wants them: the joined form of abi/rad_planes.h, `codes,table` and `scale,scale.1`.
 *
 * An expert is u4 codes into a sixteen-entry f32 table, one E4M3 scale per (row, 64 of K) and one
 * f32 second-level scale for the weight. Nothing about that is rearranged: the kernel resolves
 * each plane from the header the join writes and walks it where it lies, so this hook is the ABI's
 * own codebook check plus a join -- the shape libcdna's `cdna_layout_moe_cb` and libref's
 * ROW_CB have, and the one tag (`rad.planes`) every library that reads these weights stores them
 * under. Inventing a tag here would be a second stored form of one weight: a host row could no
 * longer read what this row wrote, and rad-kbench could not compare them.
 *
 * ================================================================== what the check decides
 *
 * abi/rad_planes.h's rad_moe_cb_check pins the codebook from the dtype string: `w4nl64a8i8h` is
 * u4 codes into a 16-entry f32 table with a block of one, an E4M3 scale per (row, 64) and an f32
 * `scale.1` covering the weight; the transform must be fwht128, because the activation this row
 * multiplies is the rotated int8 one (had_quant_act_i8g) and the rotation's 1/128 is inside the
 * stored scale. A weight of another width (`w4nl32a8i8h`), another level count (`w5nl*`) or
 * another transform is refused here, by name.
 *
 * ================================================================== what the check cannot
 *
 * The *values*. A layout hook is handed the planes' types and extents and no bytes, so the levels
 * themselves are compared where the bytes are:
 *
 *   - at load, below, out of the relayout's own input planes: a container whose table is not the
 *     w4nl codebook, or whose second-level scale is not a positive normal f32, is refused with a
 *     named load error. This is the only place that can see every expert;
 *   - at launch, in the kernel, once a block: the same sixteen numbers, because a *layout* tag
 *     names an arrangement and not a codebook, so a blob relaid out for another container (or
 *     reused from one by `rad-convert --reuse`) carries this tag and holds other numbers.
 *
 * Measured on models/qwen3.8-next-flash-iqr-v4.rad, the only container with this dtype: 25,590
 * w4nl expert weights, every one of them the w4nl table bit for bit and scale2 = 2^-13.
 */
#include "r2d_args.h"
#include "r2d_plugin.h"
#include "r2d_w4nl.h"
#include "rad_planes.h"

#include <cstring>

namespace {

/* moe_gemm_q's operand indices that take an expert's codes and its scales, in schema order: the
 * even experts' table and the odd one's. */
bool is_codes_operand(int operand) { return operand == 2 || operand == 6; }
bool is_scale_operand(int operand) { return operand == 3 || operand == 7; }

/* The join, when the dtype is this row's and the ABI's codebook check accepts the selection. */
int cb_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
              int n_planes, const RadTensor* planes, RadLayout* out) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    /* This row's dtype and no other: the hook is the row's claim, and the same op's other expert
     * forms are other rows' (plain int8 in r2d_moe_i8.hip, the trellis in its own unit). */
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    if (!dt || std::strcmp(dt, "w4nl64a8i8h") != 0) return RAD_E_UNSUPPORTED;
    const int rc = rad_moe_cb_check(p, n_p, operand, enc, sel, n_planes, 0);
    if (rc < 0) return rc;
    return rad_planes_layout(enc, sel, planes, n_planes, out);
}

/* The values the two joins carry, from the planes a load is laying out. `planes` are dense and
 * host-side here (engine_load.cpp fills them from the container's mapping), so this reads them.
 *
 * Returns RAD_OK, RAD_E_DTYPE for a codebook or a second-level scale this row cannot compute, or
 * RAD_E_INVAL when the caller has no bytes to check (a launch that re-asks the hook). */
int cb_values(int operand, const RadTensor* planes, int n_planes) {
    if (n_planes < 2) return RAD_E_DTYPE;
    /* planes[1] is the level above planes[0] in both joins: the codebook over the codes, and the
     * weight's second-level scale over the first-level ones. */
    const RadTensor& up = planes[1];
    if (!up.data) return RAD_E_INVAL;
    if (is_codes_operand(operand)) {
        if (up.dtype != RAD_F32) return RAD_E_DTYPE;
        if (rad_tensor_numel(&up) < r2d_w4nl::kEntries) return RAD_E_SHAPE;
        return r2d_w4nl::table_matches((const float*)up.data) ? RAD_OK : RAD_E_DTYPE;
    }
    if (is_scale_operand(operand)) {
        if (up.dtype != RAD_F32) return RAD_E_DTYPE;
        if (rad_tensor_numel(&up) < 1) return RAD_E_SHAPE;
        /* One f32 for the weight, folded once by the kernel. The container states 2^-13; a value
         * that is not a positive normal number would silently invert or zero the weight, and a
         * subnormal would lose the E4M3 scale's own three bits, so it is refused rather than
         * folded. */
        const float s2 = *(const float*)up.data;
        return (s2 > 0.0f && s2 < 3.0e38f) ? RAD_OK : RAD_E_DTYPE;
    }
    return RAD_E_UNSUPPORTED;
}

}  /* namespace */

extern "C" int r2d_rad_layout_moe_w4nl(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* planes, int n_planes, RadLayout* out) {
    return cb_layout(p, n_p, operand, enc, sel, n_planes, planes, out);
}

extern "C" int r2d_rad_relayout_moe_w4nl(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_planes, void* dst,
                                         int64_t dst_bytes) {
    RadLayout L{};
    const int rc = cb_layout(p, n_p, operand, enc, sel, n_planes, planes, &L);
    if (rc != RAD_OK) return rc;
    const int st = cb_values(operand, planes, n_planes);
    /* No bytes in hand: the hook was asked without them, so lay the join out and say nothing about
     * what is in it. */
    if (st != RAD_OK && st != RAD_E_INVAL) return st;
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int r2d_rad_unrelayout_moe_w4nl(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* planes, int n_planes) {
    RadLayout L{};
    const int rc = cb_layout(p, n_p, operand, enc, sel, n_planes, planes, &L);
    if (rc != RAD_OK) return rc;
    return rad_planes_unrelayout(enc, sel, src, src_bytes, planes, n_planes);
}

/* ================================================================== r4d.moew4nh64.{w,s} layout
 * Matches kernelcommon/rad_gpu_layout.h's `r4d.moew4nh64.w` (per-dword nibble-shuffled u4 codes,
 * dtype RAD_DT_PLUGIN_BASE + 7) and `r4d.moew4nh64.s` (raw E4M3 scales at fixed scale.1 = 2^-13)
 * bit for bit so RDNA2 can execute experts laid out by RDNA4/RDNA3/Halo directly as a GPU tail. */
namespace {

constexpr uint32_t kR4dDtMoew4   = RAD_DT_PLUGIN_BASE + 7;
constexpr float    kR4dW4G64S2   = 0x1p-13f;

inline uint32_t moew4_bytes32(uint32_t x) {
    return (x & 0xFF0000FFu) | ((x & 0x0000FF00u) << 8) | ((x >> 8) & 0x0000FF00u);
}
inline uint32_t moew4_nibbles32(uint32_t x) {
    return (x & 0xF00FF00Fu) | ((x & 0x00F000F0u) << 4) | ((x >> 4) & 0x00F000F0u);
}
void moew4_permute_r4d(const uint8_t* s, uint8_t* d, int64_t bytes, bool forward) {
    for (int64_t i = 0; i + 4 <= bytes; i += 4) {
        uint32_t w;
        std::memcpy(&w, s + i, 4);
        w = forward ? moew4_nibbles32(moew4_bytes32(w)) : moew4_bytes32(moew4_nibbles32(w));
        std::memcpy(d + i, &w, 4);
    }
}

int r4d_w4nl_layout_impl(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                         const int* sel, int n_planes, const RadTensor* planes,
                         RadLayout* out, int64_t* n_out, int64_t* k_out) {
    if (!out || !planes) return RAD_E_INVAL;
    if (n_planes != 2) return RAD_E_UNSUPPORTED;
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    if (!dt || std::strcmp(dt, "w4nl64a8i8h") != 0) return RAD_E_UNSUPPORTED;
    const int rc = rad_moe_cb_check(p, n_p, operand, enc, sel, n_planes, 0);
    if (rc < 0) return rc;
    const bool odd = (operand == 6 || operand == 7);
    const int64_t N0 = rad_param_geti(p, n_p, "N", 0);
    const int64_t K0 = rad_param_geti(p, n_p, "K", 0);
    const int64_t N = odd ? rad_param_geti(p, n_p, "N_odd", N0) : N0;
    const int64_t K = odd ? rad_param_geti(p, n_p, "K_odd", K0) : K0;
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 64) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2 || planes[0].shape[0] != N) return RAD_E_SHAPE;
    if (planes[1].dtype != RAD_F32) return RAD_E_DTYPE;
    if (n_out) *n_out = N;
    if (k_out) *k_out = K;
    std::memset(out, 0, sizeof *out);
    if (is_codes_operand(operand)) {
        if (planes[0].shape[1] != K || rad_tensor_numel(&planes[1]) < r2d_w4nl::kEntries)
            return RAD_E_SHAPE;
        out->tag      = "r4d.moew4nh64.w";
        out->dtype    = kR4dDtMoew4;
        out->rank     = 2;
        out->shape[0] = N;
        out->shape[1] = K;
        out->bytes    = N * (K / 2);
        out->align    = 256;
        return RAD_OK;
    }
    if (is_scale_operand(operand)) {
        if (planes[0].shape[1] != K / 64 || rad_tensor_numel(&planes[1]) < 1)
            return RAD_E_SHAPE;
        out->tag      = "r4d.moew4nh64.s";
        out->dtype    = RAD_F8E4M3;
        out->rank     = 2;
        out->shape[0] = N;
        out->shape[1] = K / 64;
        out->bytes    = N * (K / 64);
        out->align    = 256;
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

}  /* namespace */

extern "C" int r2d_rad_layout_moe_w4nl_r4d(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_planes, RadLayout* out) {
    return r4d_w4nl_layout_impl(p, n_p, operand, enc, sel, n_planes, planes, out, nullptr, nullptr);
}

extern "C" int r2d_rad_relayout_moe_w4nl_r4d(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* planes, int n_planes, void* dst,
                                             int64_t dst_bytes) {
    RadLayout L{};
    int64_t N = 0, K = 0;
    const int rc = r4d_w4nl_layout_impl(p, n_p, operand, enc, sel, n_planes, planes, &L, &N, &K);
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes || !planes[0].data || !planes[1].data) return RAD_E_SHAPE;
    if (is_scale_operand(operand)) {
        float s2 = 0.0f;
        std::memcpy(&s2, planes[1].data, sizeof s2);
        if (s2 != kR4dW4G64S2) return RAD_E_DTYPE;
        std::memcpy(dst, planes[0].data, (size_t)L.bytes);
        return RAD_OK;
    }
    if (!r2d_w4nl::table_matches((const float*)planes[1].data)) return RAD_E_DTYPE;
    moew4_permute_r4d((const uint8_t*)planes[0].data, (uint8_t*)dst, L.bytes, true);
    return RAD_OK;
}

extern "C" int r2d_rad_unrelayout_moe_w4nl_r4d(const RadParam* p, int n_p, int operand,
                                               const RadEncoding* enc, const int* sel,
                                               const void* src, int64_t src_bytes,
                                               const RadTensor* planes, int n_planes) {
    RadLayout L{};
    int64_t N = 0, K = 0;
    const int rc = r4d_w4nl_layout_impl(p, n_p, operand, enc, sel, n_planes, planes, &L, &N, &K);
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes != L.bytes || !planes[0].data || !planes[1].data) return RAD_E_SHAPE;
    if (is_scale_operand(operand)) {
        std::memcpy(planes[0].data, src, (size_t)L.bytes);
        std::memcpy(planes[1].data, &kR4dW4G64S2, sizeof kR4dW4G64S2);
        return RAD_OK;
    }
    moew4_permute_r4d((const uint8_t*)src, (uint8_t*)planes[0].data, L.bytes, false);
    std::memcpy(planes[1].data, r2d_w4nl::kTable, sizeof r2d_w4nl::kTable);
    return RAD_OK;
}
