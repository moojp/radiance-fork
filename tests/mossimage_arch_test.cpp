/* MOSS-Image (arch/mossimage) on the recording builder: adapter key names and fused QKV LoRA
 * split aliases across single-rank, branch-split, and weight-sharded builds. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/mossimage/mossimage.cpp"

namespace {

MetaKV mossimage_meta() {
    RadModelMeta m{};
    m.arch_id = "mossimage"; m.name = "test-moss-image"; m.quant = "";
    m.n_layers = 4; m.n_embd = 4096; m.n_head = 16; m.n_head_kv = 4; m.head_dim = 256;
    m.n_ff = 12288; m.n_vocab = 248320; m.n_ctx_train = 4096;
    m.rms_eps = 1e-6f; m.rope_theta = 1e6f; m.rope_scale = 1.0f;
    MetaKV k(m);
    k.set("pipeline._class_name", "MOSSImagePipeline")
     .set("text_config.partial_rotary_factor", "0.25")
     .set("text_config.linear_num_key_heads", "16")
     .set("text_config.linear_num_value_heads", "32")
     .set("text_config.linear_key_head_dim", "128")
     .set("text_config.linear_value_head_dim", "128")
     .set("text_config.linear_conv_kernel_dim", "4")
     .set("text_config.full_attention_interval", "4")
     .set("transformer.num_heads", "24")
     .set("transformer.dim", "3072")
     .set("transformer.num_layers", "42")
     .set("transformer.ffn_dim", "8192")
     .set("transformer.text_dim", "4096")
     .set("transformer.latent_channels", "128")
     .set("transformer.eps", "1e-6")
     .set("transformer.rope_base", "10000")
     .set("vae.latent_channels", "32")
     .set("vae.block_out_channels", "128 256 512 512")
     .set("vae.layers_per_block", "2")
     .set("vae.batch_norm_eps", "1e-4");
    return k;
}

RadBuildCtx mossimage_ctx(int rank = 0, int world = 1) {
    RadBuildCtx c = build_ctx(rank, world);
    c.gen_max_pixels = 256 * 256;
    c.max_seqs = 2;
    const RadModelMeta meta{};
    RadArchProbe p{};
    p.gen_max_pixels = c.gen_max_pixels;
    mossimage::probe(&meta, &p);
    c.max_tok = p.gen_rows;
    return c;
}

}  /* namespace */

/* Fused `layers.#.proj.qkv` adapters split onto the checkpoint's separate `proj.q`, `proj.k`,
 * `proj.v` tensors at full DiT width across TP1, TP2 branch split, and TP2 weight split. */
TEST(mossimage_declares_fused_qkv_lora_aliases) {
    struct Case { int world; const char* tp_split; };
    const Case cases[] = {
        { 1, nullptr },
        { 2, "auto" },
        { 2, "weights" },
    };
    const int64_t D = 3072;
    (void)&mossimage::step;
    for (const Case& tc : cases) {
        for (int rank = 0; rank < tc.world; ++rank) {
            MetaKV mk = mossimage_meta();
            RadParam opt{};
            if (tc.tp_split) {
                opt = RAD_STR("tp-split", tc.tp_split);
                mk.m.options = &opt;
                mk.m.n_options = 1;
            }
            RadBuilder b;
            RadBuildCtx ctx = mossimage_ctx(rank, tc.world);
            REQUIRE_EQ(mossimage::declare(&b, mk.meta(), &ctx), RAD_OK);

            REQUIRE_EQ(b.lora_roots.size(), (size_t)1);
            CHECK_EQ(b.lora_roots[0].first, std::string("transformer."));
            CHECK(b.lora_roots[0].second.find("diffusion_model.") != std::string::npos);
            CHECK(b.lora_roots[0].second.find("lora_unet_") != std::string::npos);

            REQUIRE_EQ(b.lora_aliases.size(), (size_t)3);
            std::set<std::string> srcs;
            for (const RecMap& mp : b.maps)
                for (const std::string& s : mp.src) srcs.insert(s);

            const char* targets[3] = { "layers.#.proj.q", "layers.#.proj.k", "layers.#.proj.v" };
            for (int i = 0; i < 3; ++i) {
                const auto& a = b.lora_aliases[(size_t)i];
                CHECK_EQ(a.native, std::string("transformer."));
                CHECK_EQ(a.from, std::string("layers.#.proj.qkv"));
                CHECK_EQ(a.to, std::string(targets[i]));
                CHECK_EQ(a.from_lo, (int64_t)i * D);
                CHECK_EQ(a.from_hi, (int64_t)(i + 1) * D);
                CHECK_EQ(a.to_lo, (int64_t)0);

                for (const char* idx : { "0", "41" }) {
                    std::string ck = a.native + a.to;
                    ck.replace(ck.find('#'), 1, idx);
                    CHECK(srcs.count(ck + ".weight"));
                }
            }
        }
    }
}

RAD_TEST_MAIN()
