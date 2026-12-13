/* Z-Image (arch/zimage) on the recording builder: the declared generator, the rows a denoising
 * pass lays out and their rotary positions, the decoder's unpack, and lint-clean passes. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/zimage/zimage.cpp"

namespace {

/* Z-Image with every network cut: a three-layer Qwen3 of 512 (the DiT reads the second), a DiT of
 * 768 (six 128-wide heads, rotary axes 32 48 48) with one refiner each side and two blocks, and
 * FLUX.1's VAE shape. */
MetaKV zimage_meta() {
    RadModelMeta m{};
    m.arch_id = "zimage"; m.name = "test-z-image"; m.quant = "";
    m.n_layers = 3; m.n_embd = 512; m.n_head = 4; m.n_head_kv = 2; m.head_dim = 128;
    m.n_ff = 1024; m.n_vocab = 151936; m.n_ctx_train = 40960;
    m.rms_eps = 1e-6f; m.rope_theta = 1e6f; m.rope_scale = 1.0f;
    MetaKV k(m);
    k.set("pipeline._class_name", "ZImagePipeline")
     .set("bos_token_id", "151643")
     .set("transformer.all_patch_size", "2")
     .set("transformer.all_f_patch_size", "1")
     .set("transformer.in_channels", "16")
     .set("transformer.dim", "768")
     .set("transformer.n_heads", "6")
     .set("transformer.n_layers", "2")
     .set("transformer.n_refiner_layers", "1")
     .set("transformer.cap_feat_dim", "512")
     .set("transformer.axes_dims", "32 48 48")
     .set("transformer.rope_theta", "256")
     .set("scheduler.shift", "3")
     .set("scheduler.use_dynamic_shifting", "0")
     .set("vae.latent_channels", "16")
     .set("vae.block_out_channels", "128 256 512 512")
     .set("vae.use_post_quant_conv", "0")
     .set("vae.scaling_factor", "0.3611")
     .set("vae.shift_factor", "0.1159");
    return k;
}

RadBuildCtx zimage_ctx(int rank = 0, int world = 1) {
    RadBuildCtx c = build_ctx(rank, world);
    c.gen_max_pixels = 256 * 256;
    c.max_seqs = 2;
    const RadModelMeta meta{};
    RadArchProbe p{};
    p.gen_max_pixels = c.gen_max_pixels;
    zimage::probe(&meta, &p);
    c.max_tok = p.gen_rows;
    return c;
}

/* A pass of `kind`: COND over a 20-token prompt padded to 32, DENOISE over a prompt / negative
 * pair of 32 x 48 pixel images (2 x 3 tokens) with captions of 32 and 64 rows, DECODE of the
 * first. */
struct Pass {
    std::vector<int32_t> tok, pos, cu, valid, lane, flags, pair, entry, icu;
    std::vector<uint32_t> seed;
    std::vector<float> sigma, sigma_next, cfg;
    RadGenBatch g{};
    RadBatch b{};
};

std::unique_ptr<Pass> pass(int kind) {
    auto p = std::make_unique<Pass>();
    RadGenBatch& g = p->g;
    RadBatch& b = p->b;
    b.gen = kind;
    b.gen_b = &g;
    if (kind == RAD_GEN_PASS_COND) {
        for (int i = 0; i < 32; ++i) {
            p->tok.push_back(i < 20 ? 100 + i : 151643);
            p->pos.push_back(i);
        }
        p->cu = { 0, 32 };
        p->valid = { 0, 20 };
        p->lane = { 0 };
        p->sigma = { 0.0f };
        b.n_tok = 32;
        b.n_seq = 1;
        g.n_pad = 12;
        g.valid_cu = p->valid.data();
        g.n_lane = 1;
        g.branch = 0;
    } else if (kind == RAD_GEN_PASS_DENOISE) {
        p->entry = { 32, 32, 48, 0, 64, 32, 48, 1 };
        p->cu = { 0, 38, 108 };
        p->icu = { 0, 6, 12 };
        p->lane = { 0, 0 };
        p->pair = { 1, -2 };
        p->flags = { RAD_GEN_F_FIRST, RAD_GEN_F_FIRST };
        p->seed = { 7, 0, 7, 0 };
        p->sigma = { 1.0f, 1.0f };
        p->sigma_next = { 0.9f, 0.9f };
        p->cfg = { 1.0f, 1.0f };
        b.n_tok = 108;
        b.n_seq = 2;
        g.entry_h = p->entry.data();
        g.n_img = 12;
        g.img_cu = p->icu.data();
        g.pair = p->pair.data();
        g.flags = p->flags.data();
        g.seed = p->seed.data();
        g.sigma_next = p->sigma_next.data();
        g.cfg = p->cfg.data();
    } else {
        p->cu = { 0, 6 };
        b.n_tok = 6;
        b.n_seq = 1;
        g.dec_height = 32;
        g.dec_width = 48;
    }
    g.sigma = p->sigma.data();
    g.lane = p->lane.data();
    g.lane_dh = p->lane.data();
    g.lane_h = p->lane.data();
    b.token_ids = p->tok.data();
    b.positions = p->pos.data();
    b.cu_seqlens = p->cu.data();
    return p;
}

/* A converted container: the bf16 recipe's plain linears, or the IQ8R recipe's rotated int8 with
 * the DiT's attention outputs at a group of 128. */
void encodings(RadBuilder& b, bool i8) {
    if (!i8) {
        b.encs = { { "dit.blk.0.attn_qkv", rad_enc_plain(RAD_BF16) } };
        return;
    }
    RadEncoding g128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(g128.transform, "fwht128");
    b.encs = { { "dit.ctx.0.attn_output", g128 }, { "dit.noise.0.attn_output", g128 },
               { "dit.blk.0.attn_output", g128 }, { "dit.blk.1.attn_output", g128 } };
    for (const char* l :
         { "attn_qkv", "attn_output", "ffn_gate_up", "ffn_down", "ffn_in", "ffn_out" })
        b.encs.push_back({ l, rad_enc_iq8r() });
}

}  /* namespace */

/* The Turbo card's sampler (8 steps of the static shift 3, no guidance, card-style scale), the
 * reference's padding of every part to 32 rows, and the LoRA names ComfyUI and the original code
 * use. The language model stops before its last layer. */
TEST(zimage_declares_the_turbo_generator_and_comfyui_lora_names) {
    MetaKV mk = zimage_meta();
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = zimage_ctx(rank, world);
            REQUIRE_EQ(zimage::declare(&b, mk.meta(), &ctx), RAD_OK);
            const RadGeneratorDecl& d = b.generator;
            CHECK_EQ(b.generator_name, std::string("z-image"));
            CHECK_EQ(d.layout, RAD_GEN_LAYOUT_JOINT_STEP);
            CHECK_EQ(d.default_steps, 8);
            CHECK_EQ(d.n_sigmas, 0);
            CHECK_EQ(d.sigma_grid, 0);
            CHECK_EQ(d.shift, 3.0);
            CHECK_EQ(d.dyn_shift, 0);
            CHECK_EQ(d.default_cfg, 0.0);
            CHECK_EQ(d.cfg_original, 1);
            CHECK_EQ(d.pad_multiple, 32);
            CHECK_EQ(d.pad_token, 151643);
            CHECK_EQ(d.cond_rows, 512);
            CHECK_EQ(d.latent_channels, 64);
            CHECK_EQ(d.latent_scale, 16);
            CHECK_EQ(d.max_refs, 0);
            CHECK_EQ(d.max_tokens, 256);
            CHECK_EQ(d.default_width, 256);
            bool last_layer = false, second = false;
            for (const RecMap& mp : b.maps)
                for (const std::string& s : mp.src) {
                    last_layer |= s.rfind("model.layers.2.", 0) == 0;
                    second |= s.rfind("model.layers.1.", 0) == 0;
                }
            CHECK(second);
            CHECK(!last_layer);
        }
    }
    RadBuilder b;
    RadBuildCtx ctx = zimage_ctx();
    REQUIRE_EQ(zimage::declare(&b, mk.meta(), &ctx), RAD_OK);
    REQUIRE_EQ(b.lora_roots.size(), (size_t)1);
    CHECK_EQ(b.lora_roots[0].first, std::string("transformer."));
    bool k = false, out = false, x = false;
    for (const auto& a : b.lora_aliases) {
        if (a.from == "context_refiner.#.attention.qkv" &&
            a.to == "context_refiner.#.attention.to_k")
            k = a.from_lo == 768 && a.from_hi == 1536 && a.to_lo == 0;
        out |= a.from == "layers.#.attention.out" && a.to == "layers.#.attention.to_out.0";
        x |= a.from == "x_embedder" && a.to == "all_x_embedder.2-1";
    }
    CHECK(k);
    CHECK(out);
    CHECK(x);
}

/* The release stores the DiT f32: unconverted, it is refused with the recipe to use. */
TEST(zimage_refuses_the_release_f32_dit) {
    MetaKV mk = zimage_meta();
    RadBuilder b;
    b.encs = { { "dit.t1.weight", rad_enc_plain(RAD_F32) } };
    RadBuildCtx ctx = zimage_ctx();
    CHECK_EQ(zimage::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
}

/* As patchify_and_embed and _build_unified_sequence lay an entry out: the image tokens, their pad
 * rows at (0, 0, 0), then the caption from the conditioning store at (1 + i, 0, 0); a token at
 * (L + 1, row, column) for a caption of L rows. */
TEST(zimage_lays_out_pad_rows_and_positions_as_the_reference) {
    const int32_t entry[8] = { 32, 32, 48, 0, 64, 16, 16, 1 };
    const int32_t lane[2] = { 1, 1 };
    zimage::Plan p;
    zimage::plan_denoise(2, entry, lane, 512, &p);
    const int64_t nx = 32 + 32, nj = nx + 32 + 64;
    REQUIRE_EQ((int64_t)p.xsrc.size(), nx);
    REQUIRE_EQ((int64_t)p.jsrc.size(), nj);
    CHECK(p.xcu == std::vector<int32_t>({ 0, 32, 64 }));
    CHECK(p.jcu == std::vector<int32_t>({ 0, 64, 160 }));
    /* Entry 0: six tokens, 26 pad rows; entry 1: one token, 31 pad rows. */
    for (int i = 0; i < 6; ++i) CHECK_EQ(p.xsrc[(size_t)i], i);
    CHECK_EQ(p.xsrc[6], -1);
    CHECK_EQ(p.xsrc[32], 6);
    CHECK_EQ(p.xsrc[33], -1);
    CHECK(p.jimg == std::vector<int32_t>({ 0, 1, 2, 3, 4, 5, 64 }));
    /* Lane 1's prompt store rows, then its negative's. */
    CHECK_EQ(p.jsrc[0], -1);
    CHECK_EQ(p.jsrc[31], -32);
    CHECK_EQ(p.jsrc[32], 2 * 512);
    CHECK_EQ(p.jsrc[63], 2 * 512 + 31);
    CHECK_EQ(p.jsrc[64], -33);
    CHECK_EQ(p.jsrc[96], 3 * 512);
    auto pos = [&](const std::vector<float>& v, int64_t n, int64_t r) {
        return std::vector<float>({ v[(size_t)r], v[(size_t)(n + r)], v[(size_t)(2 * n + r)] });
    };
    CHECK(pos(p.jpos, nj, 4) == std::vector<float>({ 33, 1, 1 }));   /* row 1, column 1 of 3 */
    CHECK(pos(p.jpos, nj, 6) == std::vector<float>({ 0, 0, 0 }));
    CHECK(pos(p.jpos, nj, 32) == std::vector<float>({ 1, 0, 0 }));
    CHECK(pos(p.jpos, nj, 63) == std::vector<float>({ 32, 0, 0 }));
    CHECK(pos(p.jpos, nj, 64) == std::vector<float>({ 65, 0, 0 }));
    CHECK(pos(p.xpos, nx, 5) == std::vector<float>({ 33, 1, 2 }));
    CHECK(pos(p.xpos, nx, 33) == std::vector<float>({ 0, 0, 0 }));
    std::vector<float> cap;
    zimage::plan_caption(40, &cap);
    CHECK(pos(cap, 40, 39) == std::vector<float>({ 40, 0, 0 }));
}

/* unpatchify's "f h w pf ph pw c -> c (f pf) (h ph) (w pw)": the gathered rows of 32 are the
 * decoder's 16-channel latent pixels in raster order. */
TEST(zimage_unpacks_tokens_to_the_vae_latent_grid) {
    const int64_t H = 3, W = 5;
    std::vector<int32_t> idx;
    zimage::plan_unpack(H, W, &idx);
    REQUIRE_EQ((int64_t)idx.size(), 2 * H * W);
    for (int64_t y = 0; y < 2 * H; ++y)
        for (int64_t x = 0; x < 2 * W; ++x)
            for (int64_t c = 0; c < 16; ++c) {
                const int64_t h = y / 2, i = y % 2, w = x / 2, j = x % 2;
                const int64_t token_value = (h * W + w) * 64 + (i * 2 + j) * 16 + c;
                const int64_t pixel_value = (y * 2 * W + x) * 16 + c;
                const int64_t row = pixel_value / 32, col = pixel_value % 32;
                CHECK_EQ((int64_t)idx[(size_t)row] * 32 + col, token_value);
            }
}

/* A conditioning, a guided denoising step and a decode issue clean at bf16 and IQ8R, on one rank
 * and on two. */
TEST(zimage_passes_step_lint_clean) {
    MetaKV mk = zimage_meta();
    for (bool i8 : { false, true })
        for (int world : { 1, 2 })
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                encodings(b, i8);
                RadBuildCtx ctx = zimage_ctx(rank, world);
                REQUIRE_EQ(zimage::declare(&b, mk.meta(), &ctx), RAD_OK);
                for (int kind : { RAD_GEN_PASS_COND, RAD_GEN_PASS_DENOISE, RAD_GEN_PASS_DECODE }) {
                    auto p = pass(kind);
                    RadCtx c{ .b = &b, .batch = &p->b, .rank = rank, .world = world };
                    zimage::step(&c, &p->b);
                    CHECK(c.step_fail.empty());
                    CHECK_LINT(b, &c);
                    if (kind == RAD_GEN_PASS_DENOISE)
                        CHECK_EQ(c.copies.size(), (size_t)7);
                }
            }
}

RAD_TEST_MAIN()
