// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <arch/rad_arch.h>

namespace seedvr2_vae_stem {
using namespace rad::arch;

constexpr int rgb = 3, padded = 8, features = 128;

struct Stem {
    int64_t capacity;
    int32_t shape[3];
    rad_buf normalised, input, grid, output;
    rad_buf kept;  // the input in [-1, 1], kept past the encoder for the colour fix (colour.h)
    rad_weight weight, bias;
    rad_op to_unit, normalise, copy, tile_copy, zero, keep, conv;
};
static Stem stems[RAD_MAX_SLOTS];

static rad_op tile_copy(RadBuilder* b, const Stem& s) {
    return rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity), RAD_INT("n", rgb),
              RAD_STR("from", "bf16"), RAD_STR("to", "bf16")), RAD_NOWEIGHTS), {}, {s.input});
}

static int declare_stem(RadBuilder* b, const RadBuildCtx* ctx, bool temporal) {
    const int slot = rad_build_slot(ctx);
    if (ctx->rank || ctx->world_size != 1 || slot < 0 || slot >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Stem& s = stems[slot];
    // One NaDiT patch covers 16x16 pixels. Device convolution uses 32-bit input byte offsets.
    if (ctx->max_tok < 1 || ctx->max_tok > 0xffff0000LL / (256 * padded * 2))
        return RAD_E_SHAPE;
    s.capacity = ctx->max_tok * 256;
    s.grid = decl_b(b, "vae.pixel_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    s.input = decl_b(b, "vae.padded_rgb", RAD_BF16, {s.capacity, padded});
    s.output = decl_b(b, "encoder.stem", RAD_BF16, {s.capacity, features});
    s.kept = decl_b(b, "vae.kept_rgb", RAD_BF16, {s.capacity, rgb}, RAD_BUF_PERSIST);
    constexpr auto w = "encoder.conv_in.weight", bias = "encoder.conv_in.bias";
    // The convolution reads eight input channels; RGB's weights are zero-padded to them.
    RAD_ARCH_TRY(map_pad(b, w, w, 1, padded));
    RAD_ARCH_TRY(map_copy(b, bias, bias));
    s.weight = decl_w(b, w, RAD_BF16, {features, padded, 3, 3, 3}, RAD_ACCESS_PER_REQUEST,
                      RAD_SHARD_NONE, grp_model());
    s.bias = decl_w(b, bias, RAD_BF16, {features}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    if (!s.input || !s.grid || !s.output || !s.kept || !s.weight || !s.bias) return RAD_E_INVAL;
    s.normalise = s.tile_copy = 0;
    if (temporal) {
        s.normalised = decl_b(b, "vae.normalised_clip", RAD_F32, {s.capacity, rgb});
        if (!s.normalised) return RAD_E_INVAL;
        // The video ABI supplies F32 samples in 0..255. Normalise in the reference order before BF16.
        s.to_unit = rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity), RAD_INT("n", rgb),
                       RAD_STR("mul", "255 255 255"), RAD_STR("add", "0 0 0"), RAD_STR("mode", "inv"),
                       RAD_INT("round", 0), RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), {}, {s.normalised});
        s.normalise = rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity), RAD_INT("n", rgb),
                         RAD_STR("mul", "0.5 0.5 0.5"), RAD_STR("add", "0.5 0.5 0.5"), RAD_STR("mode", "inv"),
                         RAD_INT("round", 0), RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), {s.normalised}, {s.normalised});
        if (!s.to_unit || !s.normalise) return RAD_E_NOKERNEL;
        s.copy = cast_op(b, s.capacity, rgb, "f32", "bf16", s.normalised, s.input);
    } else {
        s.copy = s.tile_copy = tile_copy(b, s);
    }
    s.zero = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity),
                          RAD_INT("n", padded - rgb), RAD_STR("dtype", "bf16"), RAD_F64("value", 0)),
                          RAD_NOWEIGHTS), {}, {s.input});
    // The first frame supplies both missing history planes. Spatial padding is zero.
    s.conv = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity),
                          RAD_INT("cin", padded), RAD_INT("cout", features), RAD_INT("k", 3),
                          RAD_INT("kt", 3), RAD_STR("tpad", "causal"), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(s.weight, s.bias)), {s.input, s.grid}, {s.output});
    s.keep = cast_op(b, s.capacity, rgb, "bf16", "bf16", s.input, s.kept);
    return s.copy && s.zero && s.keep && s.conv ? RAD_OK : RAD_E_NOKERNEL;
}

static int encode(RadCtx* c, const RadBatch* batch) {
    auto& s = stems[rad_slot(c)];
    int frames = 1, h, w;
    const void* pixels;
    if (batch->gen == RAD_GEN_PASS_VENCODE) {
        const auto* clip = batch->vgen_b;
        // VENCODE carries the complete source volume. Each pass starts with frame-zero history.
        if (!s.normalise || !clip || !clip->enc_pixels ||
            clip->enc_frames < 1 || (clip->enc_frames - 1) % 4) {
            return rad_step_fail(c, "SeedVR2 encoder requires one fresh 4n+1 RGB clip");
        }
        frames = clip->enc_frames;
        h = clip->enc_height;
        w = clip->enc_width;
        pixels = clip->enc_pixels;
    } else {
        const auto* tile = batch->gen_b;
        if (!s.tile_copy || batch->gen != RAD_GEN_PASS_COND || !tile || tile->n_px != 1 || !tile->px || !tile->px_h ||
            tile->px_h[0] != 0) return rad_step_fail(c, "SeedVR2 VAE stem requires one RGB tile");
        h = tile->px_h[1];
        w = tile->px_h[2];
        pixels = tile->px;
    }
    if (h <= 0 || w <= 0 || h % 16 || w % 16 || int64_t(h) * w > s.capacity / frames) {
        return rad_step_fail(c, "SeedVR2 VAE stem requires a 16-aligned tile within capacity");
    }
    const int64_t rows = int64_t(frames) * h * w;
    s.shape[0] = frames;
    s.shape[1] = h;
    s.shape[2] = w;
    if (rad_memcpy_async(rad_buf_ptr(c, s.grid), s.shape, sizeof(s.shape), rad_stream(c)) < 0) {
        return rad_step_fail(c, "SeedVR2 VAE pixel grid upload failed");
    }
    RadOperand source;
    if (batch->gen == RAD_GEN_PASS_VENCODE) {
        source = brows(s.normalised, rows);
        RAD_ARCH_TRY(RAD_ISSUE_N(c, s.to_unit, rows, RAD_P_T2(pixels, RAD_F32, rows, rgb), source));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, s.normalise, rows, source, source));
    } else {
        source = RAD_P_T2(pixels, RAD_BF16, rows, rgb);
    }
    RAD_ARCH_TRY(RAD_ISSUE_N(c, batch->gen == RAD_GEN_PASS_VENCODE ? s.copy : s.tile_copy, rows, source, bcol(s.input, 0, rgb, rows)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, s.zero, rows, bcol(s.input, rgb, padded - rgb, rows)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, s.keep, rows, bcol(s.input, 0, rgb, rows), brows(s.kept, rows)));
    return RAD_ISSUE_N(c, s.conv, rows, brows(s.input, rows), RAD_W(s.weight), RAD_W(s.bias),
                       RAD_B(s.grid), RAD_NONE, brows(s.output, rows));
}
} // namespace seedvr2_vae_stem
