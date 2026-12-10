/* halo_shapes.cpp -- libhalo RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "halo_plugin.h"
#include "rad_sample.h"

#define RAD_SHAPES_PFX    halo
#define RAD_SHAPES_UPFX   HALO
#define RAD_SHAPES_IS_R4D 0

#include "rad_gpu_shapes.h"

/* plane_copy: src, ref and dst at [M, n] (dst may be one plane of a larger buffer at issue). */
extern "C" int halo_shape_plane_copy(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(dt, M, n), opd(dt, M, n), opd(dt, M, n) };
    RAD_SHAPE_PICK(l);
}
