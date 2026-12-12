// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae.h"

#include <algorithm>

/* The colour fix ComfyUI-SeedVR2 applies by default, StableSR's wavelet_reconstruction: the decoded
 * frame's detail over the input's colour. Five levels of wavelet_blur, at dilations 1, 2, 4, 8 and
 * 16 capped at an eighth of the shorter side, split a frame into its detail and the rest; the
 * output is the decoded frame's detail plus the input's rest. The blur is linear, so that is
 * out + L(in - out), one cascade over the difference. */
namespace seedvr2_colour {
using namespace rad::arch;

constexpr int kLevels = 5, kRgb = 3;

struct Fix {
    rad_buf diff = 0, blur = 0, geom = 0;
    rad_op sub = 0, level = 0, add = 0;
    int32_t host_geom[kLevels][4] = {};
};
static Fix fixes[RAD_MAX_SLOTS];

/* `out` holds the decoded frames, up to `capacity` pixels; the stem keeps the input. */
static int declare(RadBuilder* b, int slot, int64_t capacity, rad_buf out) {
    auto& f = fixes[slot];
    const rad_buf in = seedvr2_vae_stem::stems[slot].kept;
    f.diff = decl_b(b, "colour.diff", RAD_BF16, {capacity, kRgb});
    f.blur = decl_b(b, "colour.blur", RAD_BF16, {capacity, kRgb});
    f.geom = decl_b(b, "colour.geom", RAD_I32, {kLevels, 4}, RAD_BUF_PERSIST);
    if (!f.diff || !f.blur || !f.geom) return RAD_E_INVAL;
    f.sub = rw(b, RAD_OP(b, "add_scaled", RAD_PARAMS(RAD_RANGE("M", 1, capacity), RAD_INT("n", kRgb),
               RAD_F64("alpha", -1), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {in, out}, {f.diff});
    f.level = rw(b, RAD_OP(b, "wavelet_blur", RAD_PARAMS(RAD_RANGE("M", 1, capacity), RAD_INT("n", kRgb),
                 RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {f.diff, f.blur, f.geom}, {f.diff, f.blur});
    f.add = rows_op(b, "add", capacity, kRgb, {out, f.blur}, {out});
    return f.sub && f.level && f.add ? RAD_OK : RAD_E_NOKERNEL;
}

/* The fix on the first `frames` decoded frames of h x w pixels in `out`. */
static int apply(RadCtx* c, int slot, rad_buf out, int frames, int h, int w) {
    auto& f = fixes[slot];
    const int64_t rows = int64_t(frames) * h * w;
    const int cap = std::max(1, std::min(h, w) / 8);
    for (int i = 0; i < kLevels; ++i) {
        f.host_geom[i][0] = frames;
        f.host_geom[i][1] = h;
        f.host_geom[i][2] = w;
        f.host_geom[i][3] = std::min(1 << i, cap);
    }
    if (rad_memcpy_async(rad_buf_ptr(c, f.geom), f.host_geom, sizeof(f.host_geom), rad_stream(c)) < 0)
        return rad_step_fail(c, "SeedVR2 colour fix geometry upload failed");
    RAD_ARCH_TRY(RAD_ISSUE_N(c, f.sub, rows, brows(seedvr2_vae_stem::stems[slot].kept, rows), brows(out, rows),
                             brows(f.diff, rows)));
    rad_buf from = f.diff, to = f.blur;
    for (int i = 0; i < kLevels; ++i) {
        RAD_ARCH_TRY(RAD_ISSUE_N(c, f.level, rows, brows(from, rows), bcol_at(f.geom, i, 4, 0, 4, 1), brows(to, rows)));
        std::swap(from, to);
    }
    return RAD_ISSUE_N(c, f.add, rows, brows(out, rows), brows(from, rows), brows(out, rows));
}
} // namespace seedvr2_colour
