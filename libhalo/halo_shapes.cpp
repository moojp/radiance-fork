/* halo_shapes.cpp -- libhalo RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "halo_plugin.h"
#include "rad_sample.h"

#define RAD_SHAPES_PFX     halo
#define RAD_SHAPES_UPFX    HALO
#define RAD_SHAPES_IS_R4D  0
#define RAD_SHAPES_IS_HALO 1

#include "rad_gpu_shapes.h"

/* plane_copy: src, ref and dst at [M, n] (dst may be one plane of a larger buffer at issue). */
extern "C" int halo_shape_plane_copy(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(dt, M, n), opd(dt, M, n), opd(dt, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0 || grp <= 0 || (H % grp) != 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd((uint32_t)RAD_I8, T, H),
        opd((uint32_t)RAD_F32, T, H / grp),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd(D, T, H),
        opd((uint32_t)RAD_F32, H),
        opd(D, T, H),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = (n + g - 1) / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_wres_read_had_quant_i8g_dual(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M, s * n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
    };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, s),
                             opd((uint32_t)RAD_F32, s), opd(D, M, s * n) };
    RAD_SHAPE_PICK(l);
}
