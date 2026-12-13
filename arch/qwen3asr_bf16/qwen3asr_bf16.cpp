/* qwen3asr_bf16 -- Qwen3-ASR: a Whisper-style audio encoder over a dense Qwen3 decoder, bf16
 * weights and bf16 activations.
 *
 * A speech recogniser served as the generative model it is: the clip goes through the audio
 * encoder (RadEncoderDecl, RAD_MM_AUDIO), its rows replace the prompt's <|audio_pad|>
 * placeholders, and the decoder writes the transcript, after "language <Name><asr_text>" when the
 * request forces a language and after naming it when it does not. POST /v1/audio/transcriptions
 * builds the prompt from rad_arch_audio_format (below); /v1/chat/completions takes the clip as an
 * input_audio part. The reference is transformers' modeling_qwen3_asr (5.18) with its
 * Qwen3ASRFeatureExtractor, which core/mm reproduces (AudioFamily::Qwen3ASR).
 *
 * The same plugin serves Qwen3-ForcedAligner, the family's token classifier over the same
 * encoder: POST /v1/audio/align (THE ALIGNER, below).
 *
 * ============================== The shape, at 1.7B ==============================
 *
 *   audio encoder: log-mel [frames, 128], convolved one second (100 frames) at a time: three
 *     Conv2d 3x3 / stride 2 / pad 1 over [mel, time] with 480 channels and exact gelu, 128 mel ->
 *     16 and 100 frames -> 13 rows; a row's 16 x 480 features through a 7680 -> 1024 linear (no
 *     bias); sinusoidal positions 0..12 added to each second's rows; 24 pre-LayerNorm layers (eps
 *     1e-5), d_model 1024, 16 heads of 64, biased q/k/v/o and FFN linears, FFN 4096 with exact
 *     gelu, attention bidirectional in blocks of 104 rows (n_window_infer 800 frames = 8 s) from
 *     the clip's start; a final LayerNorm.
 *   projector: 1024 -> 1024, gelu, 1024 -> 2048.
 *   decoder: Qwen3-1.7B: 28 layers, hidden 2048, 16 heads over 8 KV heads of 128 (GQA 2), per-head
 *     q/k RMS norms, NeoX rope over the whole head at theta 1e6, SwiGLU 6144, RMS eps 1e-6,
 *     vocab 151936, the lm_head tied to the embedding.
 *
 * ============================== What is easy to get wrong ==============================
 *
 * Each second is convolved on its own. The core lays a clip out so one convolution over it does
 * that (core/mm/processor.h, AudioFamily::Qwen3ASR): a whole second is staged as 104 frames whose
 * last four read as zero (RadBatch::enc_coord plane 1), and the last, shorter second as 8 x the
 * rows the reference keeps of it. `conv2d`'s `valid` at strides 1, 2 and 4 keeps one second's
 * convolution out of the next's, and every row the tower writes is a row the reference keeps, so
 * nothing is compacted.
 *
 * The convolutions run over [mel, time], so PyTorch's kernel is [cout, cin, mel, time] with time
 * last, where `conv2d` convolves (time, width); `t_last` reads the checkpoint as it is. The 7680 ->
 * 1024 linear takes its input channel-major (c * 16 + f) where the convolution writes
 * frequency-major (f * 480 + c); as a 1 x 16 convolution over the frequency axis, the checkpoint's
 * [1024, 7680] is the kernel [1024, 480, 1, 16] in PyTorch's layout, and nothing is permuted.
 *
 * The 480-channel convolutions are GEMMs. Two of them and the 7680 -> 1024 linear are 95% of the
 * tower's arithmetic outside its transformer (68 GMAC for 30 s), and a direct convolution re-reads
 * the weights for every output. `conv2d_unfold` writes each output position's receptive field as
 * a row, its columns in the weight's own order, so `gemm_nt_bias` against the checkpoint's kernel
 * read as [cout, cin * 9] (a reshape, not a relayout) is the convolution, with the bias and the
 * gelu in its epilogue. The first convolution has one input channel and nine taps, too narrow a K
 * for a GEMM, so it stays a `conv2d`.
 *
 * Positions restart every 13 rows (`seg_sinusoid`, per clip), and attention runs in blocks of 104
 * rows from the clip's start, the last one short (`attn_dense`'s `block`). A clip is one encoder
 * segment, so the segment bounds (in frames, read at cu_div 8) are the clip's.
 *
 * The decoder's positions are the tokens' indices. The checkpoint's text_config is plain Qwen3
 * (no mrope_section), and the reference's position ids count the placeholders like text.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_vit.h>
#include <rad_align.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace qwen3asr_bf16 {

using namespace rad::arch;

/* The longest clip one encoder pass carries, in seconds: for the recogniser the reference
 * extractor's own chunk length (`chunk_length`), the clip the transcription route cuts longer
 * audio into; for the aligner the five minutes it is released for, which its reference reads in
 * one pass (the extractor pads to 30 s and does not truncate). */
constexpr int64_t kPassSeconds = 30;
constexpr int64_t kAlignPassSeconds = 300;

/* Qwen3-ForcedAligner: the same checkpoint layout under a token classifier (THE ALIGNER, below). */
static bool is_aligner(const RadModelMeta* m) {
    return std::strstr(rad_meta_gets(m, "architectures", ""), "ForTokenClassification") != nullptr;
}

/* The aligner's pass is the plugin option align-seconds (kAlignPassSeconds unset): the encoder's
 * activations grow with it, and a clip it holds is timed exactly as the reference times it. */
static int64_t pass_seconds(const RadModelMeta* m) {
    if (!is_aligner(m)) return kPassSeconds;
    const int64_t s = rad_param_geti(m->options, m->n_options, "align-seconds", kAlignPassSeconds);
    return s < kPassSeconds ? kPassSeconds : s > kAlignPassSeconds ? kAlignPassSeconds : s;
}

/* Rows a chunk of `frames` keeps: three convolutions of kernel 3, stride 2, padding 1. */
static int64_t post_cnn(int64_t frames) {
    for (int i = 0; i < 3; ++i) frames = frames > 0 ? (frames - 1) / 2 + 1 : 0;
    return frames;
}

/* ============================== THE AUDIO ENCODER ============================== */
struct AudioTower {
    struct Layer {
        rad_weight ln1w = 0, ln1b = 0, qkv_w = 0, qkv_b = 0, o_w = 0, o_b = 0;
        rad_weight ln2w = 0, ln2b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
        rad_op op_ln1 = 0, op_qkv = 0, op_attn = 0, op_o = 0, op_ln2 = 0, op_fc1 = 0, op_fc2 = 0;
    };
    bool on = false;
    int64_t P = 0, R = 0, H = 0, heads = 0, hd = 0, ffn = 0, C = 0, nmel = 0, f3 = 0, w3 = 0;
    int64_t chunk_rows = 0, block = 0, n_embd = 0;
    static constexpr int64_t kMerge = 8;   /* three stride-2 convolutions: 8 frames a row */
    rad_weight w_c1 = 0, b_c1 = 0, w_c2 = 0, b_c2 = 0, w_c3 = 0, b_c3 = 0, w_co = 0;
    rad_weight ln_w = 0, ln_b = 0, p1_w = 0, p1_b = 0, p2_w = 0, p2_b = 0;
    rad_op op_c1 = 0, op_u2 = 0, op_c2 = 0, op_u3 = 0, op_c3 = 0, op_uo = 0, op_co = 0;
    rad_op op_pos = 0, op_add_pos = 0;
    rad_op op_ln = 0, op_p1 = 0, op_p2 = 0;
    rad_buf b_s1 = 0, b_u = 0, b_s2 = 0, b_s3 = 0, b_uo = 0, b_x = 0, b_h = 0, b_pos = 0;
    rad_buf b_qkv = 0, b_att = 0;
    rad_buf b_f = 0, b_p1 = 0, b_out = 0;
    std::vector<Layer> L;

    static bool present(const RadModelMeta* m) {
        const char* t = rad_meta_gets(m, "audio_config.model_type", "");
        return t && !std::strcmp(t, "qwen3_asr_encoder");
    }
    /* The frames a pass of pass_seconds stages: whole seconds of merge x 13 rows each. */
    static int64_t frames_for(const RadModelMeta* m) {
        const int64_t nw = rad_meta_geti(m, "audio_config.n_window", 0);
        if (nw <= 0) return 0;
        return pass_seconds(m) * kMerge * post_cnn(2 * nw);
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                int64_t model_embd, int first_group) {
        on = false;
        if (!present(m) || ctx->max_audio_frames <= 0) return RAD_OK;
        auto gi = [&](const char* k, int64_t d) {
            char key[96];
            std::snprintf(key, sizeof key, "audio_config.%s", k);
            return rad_meta_geti(m, key, d);
        };
        H     = gi("d_model", 0);
        heads = gi("encoder_attention_heads", 0);
        ffn   = gi("encoder_ffn_dim", 0);
        C     = gi("downsample_hidden_size", 0);
        nmel  = gi("num_mel_bins", 0);
        const int64_t depth  = gi("encoder_layers", 0);
        const int64_t nw     = gi("n_window", 0);
        const int64_t nwi    = gi("n_window_infer", 0);
        const int64_t out    = gi("output_dim", 0);
        const int64_t kvh    = gi("num_key_value_heads", heads);
        const char*   act    = rad_meta_gets(m, "audio_config.activation_function", "");
        hd = heads > 0 ? H / heads : 0;
        f3 = ((((nmel + 1) / 2) + 1) / 2 + 1) / 2;
        chunk_rows = post_cnn(2 * nw);
        block = nw > 0 && nwi % (2 * nw) == 0 ? chunk_rows * (nwi / (2 * nw)) : 0;
        /* What this tower does not carry is refused by name: a scaled embedding, grouped heads,
         * an activation other than exact gelu, a projector into some other width. */
        if (H <= 0 || heads <= 0 || hd * heads != H || ffn <= 0 || C <= 0 || nmel <= 0 ||
            depth <= 0 || nw <= 0 || block <= 0 || kvh != heads || out != model_embd ||
            std::strcmp(act ? act : "", "gelu") ||
            rad_meta_geti(m, "audio_config.scale_embedding", 0)) {
            fprintf(stderr, "radiance: qwen3asr: the container's audio_config is not the encoder "
                            "this plugin serves (d_model %lld, heads %lld, ffn %lld, channels %lld, "
                            "mel %lld, layers %lld, n_window %lld/%lld, output %lld for a %lld-wide "
                            "decoder, act %s)\n", (long long)H, (long long)heads, (long long)ffn,
                    (long long)C, (long long)nmel, (long long)depth, (long long)nw,
                    (long long)nwi, (long long)out, (long long)model_embd, act ? act : "");
            return RAD_E_UNSUPPORTED;
        }
        n_embd = model_embd;
        P = ctx->max_audio_frames;
        if (P % kMerge) return RAD_E_SHAPE;
        R = P / kMerge;
        const int AC = RAD_ACCESS_PER_REQUEST, N = RAD_SHARD_NONE;
        const char* T = "model.audio_tower";

        auto w = [&](const char* dn, const char* src, std::initializer_list<int64_t> shp,
                     RadWeightGroup g) -> rad_weight {
            if (map_copy(b, dn, src) < 0) return 0;
            return decl_w(b, dn, RAD_BF16, shp, AC, N, g);
        };
        /* q, k and v into one projection, weights and biases alike: one GEMM a layer, and the
         * attention reads three column slices of its row. */
        auto wcat = [&](const char* dn, std::initializer_list<const char*> src,
                        std::initializer_list<int64_t> shp, RadWeightGroup g) -> rad_weight {
            if (map_concat(b, dn, src, 0) < 0) return 0;
            return decl_w(b, dn, RAD_BF16, shp, AC, N, g);
        };
        w_c1 = w(nm.f("a.conv1.w"), nm.ckpt("%s.conv2d1.weight", T), {C, 1, 3, 3}, grp_model());
        b_c1 = w(nm.f("a.conv1.b"), nm.ckpt("%s.conv2d1.bias", T),   {C}, grp_model());
        /* The two 480-channel kernels as the [cout, cin * 9] matrices their GEMMs read: the
         * checkpoint's [C, C, 3, 3], row-major, is that matrix. */
        w_c2 = w(nm.f("a.conv2.w"), nm.ckpt("%s.conv2d2.weight", T), {C, C * 9}, grp_model());
        b_c2 = w(nm.f("a.conv2.b"), nm.ckpt("%s.conv2d2.bias", T),   {C}, grp_model());
        w_c3 = w(nm.f("a.conv3.w"), nm.ckpt("%s.conv2d3.weight", T), {C, C * 9}, grp_model());
        b_c3 = w(nm.f("a.conv3.b"), nm.ckpt("%s.conv2d3.bias", T),   {C}, grp_model());
        w_co = w(nm.f("a.conv_out.w"), nm.ckpt("%s.conv_out.weight", T), {H, C * f3}, grp_model());
        ln_w = w(nm.f("a.ln_post.w"), nm.ckpt("%s.ln_post.weight", T), {H}, grp_model());
        ln_b = w(nm.f("a.ln_post.b"), nm.ckpt("%s.ln_post.bias", T),   {H}, grp_model());
        p1_w = w(nm.f("a.proj1.w"), nm.ckpt("model.multi_modal_projector.linear_1.weight"), {H, H}, grp_model());
        p1_b = w(nm.f("a.proj1.b"), nm.ckpt("model.multi_modal_projector.linear_1.bias"),   {H}, grp_model());
        p2_w = w(nm.f("a.proj2.w"), nm.ckpt("model.multi_modal_projector.linear_2.weight"), {n_embd, H}, grp_model());
        p2_b = w(nm.f("a.proj2.b"), nm.ckpt("model.multi_modal_projector.linear_2.bias"),   {n_embd}, grp_model());
        if (!w_c1 || !b_c1 || !w_c2 || !b_c2 || !w_c3 || !b_c3 || !w_co || !ln_w || !ln_b ||
            !p1_w || !p1_b || !p2_w || !p2_b)
            return RAD_E_INVAL;
        L.assign((size_t)depth, Layer{});
        for (int64_t i = 0; i < depth; ++i) {
            Layer& l = L[(size_t)i];
            const RadWeightGroup g = grp_layer(first_group + (int)i);
            const int li = (int)i;
            const char* S = "model.audio_tower.layers";
            l.ln1w  = w(nm.f("a.blk.%d.ln1.w", li), nm.ckpt("%s.%d.self_attn_layer_norm.weight", S, li), {H}, g);
            l.ln1b  = w(nm.f("a.blk.%d.ln1.b", li), nm.ckpt("%s.%d.self_attn_layer_norm.bias", S, li),   {H}, g);
            l.qkv_w = wcat(nm.f("a.blk.%d.qkv.w", li),
                           { nm.ckpt("%s.%d.self_attn.q_proj.weight", S, li),
                             nm.ckpt("%s.%d.self_attn.k_proj.weight", S, li),
                             nm.ckpt("%s.%d.self_attn.v_proj.weight", S, li) }, {3 * H, H}, g);
            l.qkv_b = wcat(nm.f("a.blk.%d.qkv.b", li),
                           { nm.ckpt("%s.%d.self_attn.q_proj.bias", S, li),
                             nm.ckpt("%s.%d.self_attn.k_proj.bias", S, li),
                             nm.ckpt("%s.%d.self_attn.v_proj.bias", S, li) }, {3 * H}, g);
            l.o_w   = w(nm.f("a.blk.%d.o.w", li),   nm.ckpt("%s.%d.self_attn.out_proj.weight", S, li), {H, H}, g);
            l.o_b   = w(nm.f("a.blk.%d.o.b", li),   nm.ckpt("%s.%d.self_attn.out_proj.bias", S, li),   {H}, g);
            l.ln2w  = w(nm.f("a.blk.%d.ln2.w", li), nm.ckpt("%s.%d.final_layer_norm.weight", S, li),   {H}, g);
            l.ln2b  = w(nm.f("a.blk.%d.ln2.b", li), nm.ckpt("%s.%d.final_layer_norm.bias", S, li),     {H}, g);
            l.fc1_w = w(nm.f("a.blk.%d.fc1.w", li), nm.ckpt("%s.%d.fc1.weight", S, li), {ffn, H}, g);
            l.fc1_b = w(nm.f("a.blk.%d.fc1.b", li), nm.ckpt("%s.%d.fc1.bias", S, li),   {ffn}, g);
            l.fc2_w = w(nm.f("a.blk.%d.fc2.w", li), nm.ckpt("%s.%d.fc2.weight", S, li), {H, ffn}, g);
            l.fc2_b = w(nm.f("a.blk.%d.fc2.b", li), nm.ckpt("%s.%d.fc2.bias", S, li),   {H}, g);
            if (!l.ln1w || !l.ln1b || !l.qkv_w || !l.qkv_b || !l.o_w || !l.o_b || !l.ln2w ||
                !l.ln2b || !l.fc1_w || !l.fc1_b || !l.fc2_w || !l.fc2_b)
                return RAD_E_INVAL;
        }

        /* ---- activations: the convolutions' planes at their own widths, (time, mel, channel)
         * with the channel innermost; the rest at R rows. */
        /* The second and third convolutions' outputs are their GEMMs' [positions, C], which is the
         * same bytes as [time rows, width * C]: the next unfold reads them that way. */
        const int64_t w2 = (nmel + 1) / 2;
        w3 = (w2 + 1) / 2;
        b_s1  = decl_b(b, nm.f("a.s1"),  RAD_BF16, {P / 2, w2 * C});
        b_u   = decl_b(b, nm.f("a.unfold"), RAD_BF16, {P / 4 * w3, 9 * C});
        b_s2  = decl_b(b, nm.f("a.s2"),  RAD_BF16, {P / 4 * w3, C});
        b_s3  = decl_b(b, nm.f("a.s3"),  RAD_BF16, {R * f3, C});
        b_uo  = decl_b(b, nm.f("a.unfold_out"), RAD_BF16, {R, f3 * C});
        b_x   = decl_b(b, nm.f("a.x"),   RAD_BF16, {R, H});
        b_h   = decl_b(b, nm.f("a.h"),   RAD_BF16, {R, H});
        b_pos = decl_b(b, nm.f("a.pos"), RAD_BF16, {R, H});
        b_qkv = decl_b(b, nm.f("a.qkv"), RAD_BF16, {R, 3 * H});
        b_att = decl_b(b, nm.f("a.att"), RAD_BF16, {R, H});
        b_f   = decl_b(b, nm.f("a.f"),   RAD_BF16, {R, ffn});
        b_p1  = decl_b(b, nm.f("a.p1"),  RAD_BF16, {R, H});
        b_out = decl_b(b, nm.f("a.out"), RAD_BF16, {R, n_embd});

        /* The first convolution has one input channel, so it is direct: nine taps are too narrow
         * a K for a GEMM. */
        auto conv1 = [&](rad_weight wt, rad_weight bias) {
            return RAD_OP(b, "conv2d",
                          RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("width", nmel),
                                     RAD_INT("cin", 1), RAD_INT("cout", C), RAD_INT("kh", 3),
                                     RAD_INT("kw", 3), RAD_INT("stride", 2), RAD_INT("pad", 1),
                                     RAD_INT("cu_div", 1), RAD_INT("valid_stride", 1),
                                     RAD_STR("dtype", "bf16"), RAD_INT("t_last", 1),
                                     RAD_STR("act", "gelu")),
                          RAD_WEIGHTS(wt, bias));
        };
        auto gemm_m = [&](int64_t rows, int64_t Nn, int64_t K, const char* act_, rad_weight wt,
                          rad_weight bias) {
            return RAD_OP(b, "gemm_nt_bias",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", Nn), RAD_INT("K", K),
                                     RAD_STR("dtype", "bf16"), RAD_STR("act", act_)),
                          RAD_WEIGHTS(wt, bias));
        };
        auto gemm = [&](int64_t Nn, int64_t K, const char* act_, rad_weight wt, rad_weight bias) {
            return gemm_m(R, Nn, K, act_, wt, bias);
        };
        auto unfold = [&](int64_t rows, int64_t width, int64_t kh, int64_t kw, int64_t stride,
                          int64_t pad, int64_t cu_div, int tlast) {
            return RAD_OP(b, "conv2d_unfold",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("width", width),
                                     RAD_INT("cin", C), RAD_INT("kh", kh), RAD_INT("kw", kw),
                                     RAD_INT("stride", stride), RAD_INT("pad", pad),
                                     RAD_INT("cu_div", cu_div), RAD_INT("valid_stride", cu_div),
                                     RAD_INT("t_last", tlast), RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        };
        auto lnorm = [&](rad_weight wt, rad_weight bias) {
            return RAD_OP(b, "layernorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H), RAD_F64("eps", 1e-5),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(wt, bias));
        };

        op_c1 = rw(b, conv1(w_c1, b_c1), {}, {b_s1});
        op_u2 = rw(b, unfold(P / 2, w2, 3, 3, 2, 1, 2, 1), {b_s1}, {b_u});
        op_c2 = rw(b, gemm_m(P / 4 * w3, C, 9 * C, "gelu", w_c2, b_c2), {b_u}, {b_s2});
        op_u3 = rw(b, unfold(P / 4, w3, 3, 3, 2, 1, 4, 1), {b_s2}, {b_u});
        op_c3 = rw(b, gemm_m(R * f3, C, 9 * C, "gelu", w_c3, b_c3), {b_u}, {b_s3});
        /* The 7680 -> 1024 linear as a 1 x f3 convolution over the frequency axis, unfolded: its
         * rows are (channel, frequency), the checkpoint's own [H, C * f3] column order. */
        op_uo = rw(b, unfold(R, f3, 1, f3, 1, 0, kMerge, 0), {b_s3}, {b_uo});
        op_co = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("N", H),
                                        RAD_INT("K", C * f3), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(w_co)),
                   {b_uo}, {b_x});
        op_pos = rw(b, RAD_OP(b, "seg_sinusoid",
                              RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H),
                                         RAD_INT("period", chunk_rows),
                                         RAD_F64("max_timescale", 10000.0),
                                         RAD_INT("cu_div", kMerge), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    {}, {b_pos});
        op_add_pos = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        {b_x, b_pos}, {b_x});
        for (Layer& l : L) {
            l.op_ln1 = rw(b, lnorm(l.ln1w, l.ln1b), {b_x}, {b_h});
            l.op_qkv = rw(b, gemm(3 * H, H, "none", l.qkv_w, l.qkv_b), {b_h}, {b_qkv});
            l.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                     RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", hd),
                                                RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                                RAD_STR("dtype", "bf16"),
                                                RAD_F64("scale", 1.0 / std::sqrt((double)hd)),
                                                RAD_INT("max_seqlen", R),
                                                RAD_INT("cu_div", kMerge),
                                                RAD_INT("block", block)),
                                     RAD_NOWEIGHTS),
                           {b_qkv}, {b_att});
            /* The output projection and the second FFN linear add the residual in their epilogue,
             * rounded after the biased product as the reference's two tensors are. */
            l.op_o   = rw(b, gemm(H, H, "none", l.o_w, l.o_b), {b_att, b_x}, {b_x});
            l.op_ln2 = rw(b, lnorm(l.ln2w, l.ln2b), {b_x}, {b_h});
            l.op_fc1 = rw(b, gemm(ffn, H, "gelu", l.fc1_w, l.fc1_b), {b_h}, {b_f});
            l.op_fc2 = rw(b, gemm(H, ffn, "none", l.fc2_w, l.fc2_b), {b_f, b_x}, {b_x});
        }
        op_ln = rw(b, lnorm(ln_w, ln_b), {b_x}, {b_h});
        op_p1 = rw(b, gemm(H, H, "gelu", p1_w, p1_b), {b_h}, {b_p1});
        op_p2 = rw(b, gemm(n_embd, H, "none", p2_w, p2_b), {b_p1}, {b_out});

        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name        = "audio";
            e.modalities  = RAD_MM_AUDIO;
            e.patch_dim   = nmel;
            e.merge       = kMerge;
            e.max_patches = P;
            e.n_embd      = n_embd;
            e.out         = b_out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
            rad_note(b, "audio encoder: 3 convolutions of %lld channels over %lld mel bins, %lld "
                        "layers of %lld (%lld heads x %lld), ffn %lld, attention in blocks of %lld "
                        "rows; %lld frames a pass (%lld s) -> %lld rows of %lld",
                     (long long)C, (long long)nmel, (long long)depth, (long long)H,
                     (long long)heads, (long long)hd, (long long)ffn, (long long)block,
                     (long long)P, (long long)pass_seconds(m), (long long)R, (long long)n_embd);
        }
        on = true;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t Pn = batch->enc_n_patch, S = batch->enc_n_seg;
        if (!on || Pn <= 0 || Pn > P || Pn % kMerge || S <= 0) {
            rad_step_fail(c, "an audio pass this program's audio encoder cannot serve: none "
                             "declared, more frames than it was declared for, or not whole rows");
            return;
        }
        const int64_t Rn = Pn / kMerge;
        const RadOperand frames = praw2(batch->enc_pixels, RAD_BF16, Pn, nmel);
        /* Plane 1: whether a frame takes part in the convolution (item.cpp). */
        const RadOperand valid = praw(batch->enc_coord + Pn, RAD_I32, Pn);
        const RadOperand cu = praw(batch->enc_cu, RAD_I32, S + 1);

        RAD_ISSUE_N(c, op_c1, Pn, frames, RAD_W(w_c1), cu, valid, brows(b_s1, Pn / 2),
                    RAD_W(b_c1));
        const int64_t n2 = Pn / 4 * w3, n3 = Rn * f3;
        RAD_ISSUE_N(c, op_u2, Pn / 2, brows(b_s1, Pn / 2), cu, valid, brows(b_u, n2));
        RAD_ISSUE_N(c, op_c2, n2, brows(b_u, n2), RAD_W(w_c2), RAD_W(b_c2), RAD_NONE,
                    brows(b_s2, n2));
        RAD_ISSUE_N(c, op_u3, Pn / 4, brows(b_s2, n2), cu, valid, brows(b_u, n3));
        RAD_ISSUE_N(c, op_c3, n3, brows(b_u, n3), RAD_W(w_c3), RAD_W(b_c3), RAD_NONE,
                    brows(b_s3, n3));
        RAD_ISSUE_N(c, op_uo, Rn, brows(b_s3, n3), cu, RAD_NONE, brows(b_uo, Rn));
        RAD_ISSUE_N(c, op_co, Rn, brows(b_uo, Rn), RAD_W(w_co), brows(b_x, Rn));
        RAD_ISSUE_N(c, op_pos, Rn, cu, brows(b_pos, Rn));
        RAD_ISSUE_N(c, op_add_pos, Rn, brows(b_x, Rn), brows(b_pos, Rn), brows(b_x, Rn));
        for (const Layer& l : L) {
            RAD_ISSUE_N(c, l.op_ln1, Rn, brows(b_x, Rn), RAD_W(l.ln1w), RAD_W(l.ln1b),
                        brows(b_h, Rn));
            RAD_ISSUE_N(c, l.op_qkv, Rn, brows(b_h, Rn), RAD_W(l.qkv_w), RAD_W(l.qkv_b), RAD_NONE,
                        brows(b_qkv, Rn));
            RAD_ISSUE_N(c, l.op_attn, Rn, bcol(b_qkv, 0, H, Rn), bcol(b_qkv, H, H, Rn),
                        bcol(b_qkv, 2 * H, H, Rn), cu, brows(b_att, Rn));
            RAD_ISSUE_N(c, l.op_o, Rn, brows(b_att, Rn), RAD_W(l.o_w), RAD_W(l.o_b),
                        brows(b_x, Rn), brows(b_x, Rn));
            RAD_ISSUE_N(c, l.op_ln2, Rn, brows(b_x, Rn), RAD_W(l.ln2w), RAD_W(l.ln2b),
                        brows(b_h, Rn));
            RAD_ISSUE_N(c, l.op_fc1, Rn, brows(b_h, Rn), RAD_W(l.fc1_w), RAD_W(l.fc1_b), RAD_NONE,
                        brows(b_f, Rn));
            RAD_ISSUE_N(c, l.op_fc2, Rn, brows(b_f, Rn), RAD_W(l.fc2_w), RAD_W(l.fc2_b),
                        brows(b_x, Rn), brows(b_x, Rn));
        }
        RAD_ISSUE_N(c, op_ln, Rn, brows(b_x, Rn), RAD_W(ln_w), RAD_W(ln_b), brows(b_h, Rn));
        RAD_ISSUE_N(c, op_p1, Rn, brows(b_h, Rn), RAD_W(p1_w), RAD_W(p1_b), RAD_NONE,
                    brows(b_p1, Rn));
        RAD_ISSUE_N(c, op_p2, Rn, brows(b_p1, Rn), RAD_W(p2_w), RAD_W(p2_b), RAD_NONE,
                    brows(b_out, Rn));
    }
};

/* ============================== THE DECODER ============================== */
struct Layer {
    AttnQ    attn;
    MlpQ     mlp;
};

struct Model {
    Names nm{""};
    Geom  g{};
    rad_kvgroup kv = 0;
    rad_buf b_x = 0, b_h = 0, b_qkv = 0, b_q = 0, b_k = 0, b_attn = 0;
    rad_buf b_gate_up = 0, b_ffn = 0, b_hout = 0, b_logits = 0;
    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;
    bool media = false;
    MediaRows mrows{};
    AudioTower aud{};
    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

/* ============================== THE ALIGNER ==============================
 *
 * Qwen3-ForcedAligner (Qwen3ASRForTokenClassification): the recogniser's audio encoder and
 * projector over a Qwen3 decoder whose last hidden state goes, after the final norm, through a
 * bias-free `score` linear into timestamp classes, `timestamp_segment_time` ms each. The prompt is
 * the clip, then each word of the transcript followed by two <timestamp> markers, its start and
 * its end (the reference's chat template); the answer is the argmax class at every marker. One
 * forward pass, nothing generated.
 *
 * So it is served as an embedding model (rad_declare_pooled): the engine runs a request whole in
 * one step with no KV cache and no sampler, and the attention is dense and causal over the step's
 * sequences, as qwen3_embed's is. The server hands the markers' positions as the sequence's words
 * (abi/rad_align.h); the plugin gathers those rows, scores them in bf16 as the reference's bf16
 * linear does, and takes each row's argmax with row_topk (ties to the lower class, torch's
 * argmax). The pooled row is row_topk's (class, logit) pairs, copied byte for byte. */
struct Aligner {
    struct Layer {
        rad_weight norm = 0, ff_norm = 0, qkv = 0, qnorm = 0, knorm = 0, out = 0, gu = 0, down = 0;
        rad_op pre = 0, project = 0, qk_norm = 0, rotary = 0, attn = 0, output = 0, add = 0;
        rad_op pre_ff = 0, gate_up = 0, silu = 0, mul = 0, ffn_down = 0, add_ff = 0;
    };
    Geom g{};
    int64_t n_class = 0;
    rad_buf x = 0, h = 0, qkv = 0, a = 0, o = 0, gu = 0, ff = 0, marks = 0, scores = 0;
    rad_buf idx = 0, val = 0, pairs = 0, pooled = 0;
    rad_weight tok = 0, norm = 0, head = 0;
    rad_op embed = 0, final_norm = 0, gather = 0, project = 0, topk = 0, fill = 0, copy = 0;
    bool media = false;
    MediaRows mrows{};
    AudioTower aud{};
    std::vector<Layer> layers;
};

static Aligner g_align[MAX_SLOTS];
static bool g_aligns[MAX_SLOTS];

static int declare_aligner(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    Aligner& m = g_align[rad_build_slot(ctx)];
    m = Aligner{};
    if (ctx->world_size > 1 || ctx->rank || ctx->is_draft) {
        fprintf(stderr, "radiance: qwen3asr: the forced aligner runs at tensor parallelism 1 and "
                        "has no drafter\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    if (!(g.theta > 0.0f)) g.theta = (float)rad_meta_getf(meta, "rope_parameters.rope_theta", 0.0);
    if (meta->n_expert > 0 || rad_meta_geti(meta, "text_config.use_sliding_window", 0) ||
        !(g.theta > 0.0f) || g.head_dim <= 0 || g.head_dim % 2 || g.n_head_kv <= 0 ||
        g.n_head % g.n_head_kv) {
        fprintf(stderr, "radiance: qwen3asr: the aligner's decoder is not the dense, "
                        "full-attention Qwen3 this plugin serves\n");
        return RAD_E_UNSUPPORTED;
    }
    Names nm(ctx->scope);
    const int64_t T = g.max_tok, S = g.max_seqs, E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(),
                  F = g.n_ff, MK = RAD_ALIGN_MAX_MARKERS, PD = RAD_ALIGN_POOLED;
    RAD_ARCH_TRY(rad_declare_plugin_words(b, RAD_ALIGN_MAX_WORDS));

    /* ---- weights: the decoder as the recogniser's, with no lm_head; the score head. */
    const char* pre = "model.language_model";
    auto weight = [&](const char* dest, const char* src, std::initializer_list<int64_t> shape,
                      RadWeightGroup group, uint32_t dtype = RAD_BF16) -> rad_weight {
        if (map_copy(b, dest, src) < 0) return 0;
        return decl_w(b, dest, dtype, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
    };
    RAD_ARCH_TRY(map_copy(b, nm.f("score.weight"), nm.ckpt("score.weight")));
    int64_t hs[RAD_MAX_RANK] = {};
    uint32_t hr = 0;
    RadEncoding he{};
    if (rad_weight_encoding(b, nm.f("score.weight"), &he, hs, &hr) == RAD_OK && hr == 2 &&
        hs[1] == E)
        m.n_class = hs[0];
    /* row_topk reads a row eight columns at a time. */
    if (m.n_class <= 0 || m.n_class % 8) {
        fprintf(stderr, "radiance: qwen3asr: the aligner's score.weight is not [classes, %lld] "
                        "with a multiple of 8 classes\n", (long long)E);
        return RAD_E_UNSUPPORTED;
    }
    m.head = decl_w(b, nm.f("score.weight"), RAD_BF16, {m.n_class, E}, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_model());
    m.tok  = weight(nm.f("token_embd.weight"), nm.ckpt("%s.embed_tokens.weight", pre),
                    {g.n_vocab, E}, grp_model());
    m.norm = weight(nm.f("output_norm.weight"), nm.ckpt("%s.norm.weight", pre), {E}, grp_model(),
                    RAD_F32);
    if (!m.head || !m.tok || !m.norm) return RAD_E_INVAL;

    /* ---- activations. `pairs` is MK rows longer than any step's markers: the last sequence's
     * pooled row is copied from MK pairs, its own and then filler. */
    m.x      = decl_b(b, nm.f("x"),       RAD_BF16, {T, E});
    m.h      = decl_b(b, nm.f("h"),       RAD_BF16, {T, E});
    m.qkv    = decl_b(b, nm.f("qkv"),     RAD_BF16, {T, Q + 2 * K});
    m.a      = decl_b(b, nm.f("attn"),    RAD_BF16, {T, Q});
    m.o      = decl_b(b, nm.f("o"),       RAD_BF16, {T, E});
    m.gu     = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * F});
    m.ff     = decl_b(b, nm.f("ff"),      RAD_BF16, {T, F});
    m.marks  = decl_b(b, nm.f("marks"),   RAD_BF16, {T, E});
    m.scores = decl_b(b, nm.f("scores"),  RAD_BF16, {T, m.n_class});
    m.idx    = decl_b(b, nm.f("class"),   RAD_I32,  {T, 1});
    m.val    = decl_b(b, nm.f("logit"),   RAD_F32,  {T, 1});
    m.pairs  = decl_b(b, nm.f("pairs"),   RAD_F32,  {T + MK, 2});
    m.pooled = decl_b(b, nm.f("pooled"),  RAD_F32,  {S, PD}, RAD_BUF_PERSIST);
    if (!m.x || !m.h || !m.qkv || !m.a || !m.o || !m.gu || !m.ff || !m.marks || !m.scores ||
        !m.idx || !m.val || !m.pairs || !m.pooled)
        return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_pooled(b, m.pooled));

    auto rms = [&](rad_weight w) {
        return RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                      RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w));
    };
    auto gemm = [&](int64_t n, int64_t k, rad_weight w) {
        return RAD_OP(b, "gemm_nt", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", n),
                      RAD_INT("K", k), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w));
    };
    auto unary = [&](const char* op, int64_t n) {
        return RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", n),
                      RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS);
    };
    m.embed = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, T),
                 RAD_INT("n_embd", E), RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16")),
                 RAD_WEIGHTS(m.tok)), {}, {m.x});
    m.media = AudioTower::present(meta) && ctx->max_audio_frames > 0;
    if (m.media) RAD_ARCH_TRY(m.mrows.declare(b, T, E, m.x));

    m.layers.resize((size_t)g.n_layer);
    for (int i = 0; i < (int)g.n_layer; ++i) {
        Aligner::Layer& l = m.layers[(size_t)i];
        const RadWeightGroup group = grp_layer(i);
        const char* lp = "model.language_model.layers";
        l.norm    = weight(nm.f("blk.%d.attn_norm.weight", i),
                           nm.ckpt("%s.%d.input_layernorm.weight", lp, i), {E}, group, RAD_F32);
        l.ff_norm = weight(nm.f("blk.%d.ffn_norm.weight", i),
                           nm.ckpt("%s.%d.post_attention_layernorm.weight", lp, i), {E}, group,
                           RAD_F32);
        l.qnorm   = weight(nm.f("blk.%d.q_norm.weight", i),
                           nm.ckpt("%s.%d.self_attn.q_norm.weight", lp, i), {g.head_dim}, group,
                           RAD_F32);
        l.knorm   = weight(nm.f("blk.%d.k_norm.weight", i),
                           nm.ckpt("%s.%d.self_attn.k_norm.weight", lp, i), {g.head_dim}, group,
                           RAD_F32);
        l.out     = weight(nm.f("blk.%d.attn_o.weight", i),
                           nm.ckpt("%s.%d.self_attn.o_proj.weight", lp, i), {E, Q}, group);
        l.down    = weight(nm.f("blk.%d.ffn_down.weight", i),
                           nm.ckpt("%s.%d.mlp.down_proj.weight", lp, i), {E, F}, group);
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.qkv.weight", i),
            {nm.ckpt("%s.%d.self_attn.q_proj.weight", lp, i),
             nm.ckpt("%s.%d.self_attn.k_proj.weight", lp, i),
             nm.ckpt("%s.%d.self_attn.v_proj.weight", lp, i)}, 0));
        l.qkv = decl_w(b, nm.f("blk.%d.qkv.weight", i), RAD_BF16, {Q + 2 * K, E},
                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.gate_up.weight", i),
            {nm.ckpt("%s.%d.mlp.gate_proj.weight", lp, i),
             nm.ckpt("%s.%d.mlp.up_proj.weight", lp, i)}, 0));
        l.gu = decl_w(b, nm.f("blk.%d.gate_up.weight", i), RAD_BF16, {2 * F, E},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        if (!l.norm || !l.ff_norm || !l.qnorm || !l.knorm || !l.out || !l.down || !l.qkv || !l.gu)
            return RAD_E_INVAL;
        l.pre     = rw(b, rms(l.norm), {m.x}, {m.h});
        l.project = rw(b, gemm(Q + 2 * K, E, l.qkv), {m.h}, {m.qkv});
        l.qk_norm = rw(b, RAD_OP(b, "qk_norm_rope", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("n_head", g.n_head),
            RAD_INT("n_head_kv", g.n_head_kv), RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
            RAD_INT("rotary_dim", 0)), RAD_WEIGHTS(l.qnorm, l.knorm)), {m.qkv}, {m.qkv});
        /* Qwen's rotary casts cos/sin and rounds each product before adding (qwen3_embed). */
        l.rotary  = rw(b, RAD_OP(b, "ministral_rope", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("n_head", g.n_head),
            RAD_INT("n_head_kv", g.n_head_kv), RAD_F64("theta", g.theta),
            RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.qkv}, {m.qkv});
        l.attn    = rw(b, RAD_OP(b, "attn_dense", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
            RAD_INT("max_seqlen", std::min(T, g.max_ctx)), RAD_STR("dtype", "bf16"),
            RAD_F64("scale", 1.0 / std::sqrt(double(g.head_dim)))), RAD_NOWEIGHTS),
            {m.qkv}, {m.a});
        l.output   = rw(b, gemm(E, Q, l.out), {m.a}, {m.o});
        l.add      = rw(b, unary("add", E), {m.x, m.o}, {m.x});
        l.pre_ff   = rw(b, rms(l.ff_norm), {m.x}, {m.h});
        l.gate_up  = rw(b, gemm(2 * F, E, l.gu), {m.h}, {m.gu});
        /* Transformers rounds SiLU before the product with up. */
        l.silu     = rw(b, unary("silu", F), {m.gu}, {m.gu});
        l.mul      = rw(b, unary("mul", F), {m.gu}, {m.ff});
        l.ffn_down = rw(b, gemm(E, F, l.down), {m.ff}, {m.o});
        l.add_ff   = rw(b, unary("add", E), {m.x, m.o}, {m.x});
    }
    m.final_norm = rw(b, rms(m.norm), {m.x}, {m.h});
    /* The markers' rows, consecutive across sequences; a class a row. */
    m.gather  = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                   RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.h}, {m.marks});
    m.project = rw(b, gemm(m.n_class, E, m.head), {m.marks}, {m.scores});
    m.topk    = rw(b, RAD_OP(b, "row_topk", RAD_PARAMS(RAD_RANGE("M", 1, T),
                   RAD_INT("N", m.n_class), RAD_INT("R", 1), RAD_STR("dtype", "bf16")),
                   RAD_NOWEIGHTS), {m.scores}, {m.idx, m.val, m.pairs});
    m.fill    = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", PD),
                   RAD_STR("dtype", "f32"), RAD_F64("value", 0.0)), RAD_NOWEIGHTS), {}, {m.pairs});
    m.copy    = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", PD),
                   RAD_STR("from", "f32"), RAD_STR("to", "f32")), RAD_NOWEIGHTS),
                   {m.pairs}, {m.pooled});
    if (!m.embed || !m.final_norm || !m.gather || !m.project || !m.topk || !m.fill || !m.copy)
        return RAD_E_INVAL;

    rad_note(b, "Qwen3-ForcedAligner: %lld decoder layers, hidden %lld, %lld heads over %lld of "
                "%lld, ffn %lld, theta %g; %lld timestamp classes; at most %d markers a sequence",
             (long long)g.n_layer, (long long)E, (long long)g.n_head, (long long)g.n_head_kv,
             (long long)g.head_dim, (long long)F, (double)g.theta, (long long)m.n_class,
             (int)RAD_ALIGN_MAX_MARKERS);
    /* The audio tower last, so its activations share the arena with every buffer above. */
    if (m.media) RAD_ARCH_TRY(m.aud.declare(b, meta, ctx, nm, E, (int)g.n_layer + 64));
    return RAD_OK;
}

static void step_aligner(RadCtx* c, const RadBatch* batch) {
    const Aligner& m = g_align[rad_slot(c)];
    if (batch->enc) {
        m.aud.step(c, batch);
        return;
    }
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, Q = g.q_dim(), K = g.kv_dim(),
                  E = g.n_embd, F = g.n_ff, MK = RAD_ALIGN_MAX_MARKERS, PD = RAD_ALIGN_POOLED;
    if (T <= 0 || S <= 0) return;
    if (batch->phase != RAD_PHASE_PREFILL || T > g.max_tok || S > g.max_seqs ||
        !batch->token_ids || !batch->positions || !batch->cu_seqlens) {
        rad_step_fail(c, "qwen3asr aligner: a step that is not whole sequences within the "
                         "declared bounds");
        return;
    }
    if (!batch->plugin_cu_h || !batch->plugin_words_h || !batch->plugin_words) {
        rad_step_fail(c, "qwen3asr aligner: the step carries no words; every sequence comes from "
                         "/v1/audio/align with its markers");
        return;
    }
    /* Each sequence's first row and markers from its words: an embedding input runs whole in one
     * step, so the sequences' token counts add up to the step's. */
    std::vector<int64_t> first((size_t)S + 1, 0), mark((size_t)S + 1, 0);
    for (int64_t s = 0; s < S; ++s) {
        const int32_t w0 = batch->plugin_cu_h[s], w1 = batch->plugin_cu_h[s + 1];
        const int32_t* hw = batch->plugin_words_h + w0;
        const int64_t n = w1 - w0 > RAD_ALIGN_W_K ? hw[RAD_ALIGN_W_N] : -1;
        const int64_t k = w1 - w0 > RAD_ALIGN_W_K ? hw[RAD_ALIGN_W_K] : -1;
        bool ok = n > 0 && k >= 1 && k <= MK && w1 - w0 >= RAD_ALIGN_W_MARKERS + k;
        for (int64_t i = 0; ok && i < k; ++i) {
            const int32_t at = hw[RAD_ALIGN_W_MARKERS + i];
            ok = at >= 0 && at < n;
        }
        if (!ok) {
            rad_step_fail(c, "qwen3asr aligner: a sequence's words are not an alignment's markers");
            return;
        }
        first[(size_t)s + 1] = first[(size_t)s] + n;
        mark[(size_t)s + 1] = mark[(size_t)s] + k;
    }
    if (first[(size_t)S] != T) {
        rad_step_fail(c, "qwen3asr aligner: the words' token counts do not add up to the step's "
                         "tokens");
        return;
    }

    const auto pos = praw(batch->positions, RAD_I32, T);
    const auto cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE(c, m.embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    m.mrows.step(c, batch, m.x, T);
    for (const Aligner::Layer& l : m.layers) {
        RAD_ISSUE(c, l.pre, brows(m.x, T), RAD_W(l.norm), brows(m.h, T));
        RAD_ISSUE(c, l.project, brows(m.h, T), RAD_W(l.qkv), brows(m.qkv, T));
        RAD_ISSUE(c, l.qk_norm, brows(m.qkv, T), RAD_NONE, RAD_W(l.qnorm), RAD_W(l.knorm));
        RAD_ISSUE(c, l.rotary, brows(m.qkv, T), pos);
        RAD_ISSUE(c, l.attn, bcol(m.qkv, 0, Q, T), bcol(m.qkv, Q, K, T), bcol(m.qkv, Q + K, K, T),
                  cu, brows(m.a, T));
        RAD_ISSUE(c, l.output, brows(m.a, T), RAD_W(l.out), brows(m.o, T));
        RAD_ISSUE(c, l.add, brows(m.x, T), brows(m.o, T), brows(m.x, T));
        RAD_ISSUE(c, l.pre_ff, brows(m.x, T), RAD_W(l.ff_norm), brows(m.h, T));
        RAD_ISSUE(c, l.gate_up, brows(m.h, T), RAD_W(l.gu), brows(m.gu, T));
        RAD_ISSUE(c, l.silu, bcol(m.gu, 0, F, T), bcol(m.gu, 0, F, T));
        RAD_ISSUE(c, l.mul, bcol(m.gu, 0, F, T), bcol(m.gu, F, F, T), brows(m.ff, T));
        RAD_ISSUE(c, l.ffn_down, brows(m.ff, T), RAD_W(l.down), brows(m.o, T));
        RAD_ISSUE(c, l.add_ff, brows(m.x, T), brows(m.o, T), brows(m.x, T));
    }
    RAD_ISSUE(c, m.final_norm, brows(m.x, T), RAD_W(m.norm), brows(m.h, T));
    for (int64_t s = 0; s < S; ++s) {
        const int32_t* dw = batch->plugin_words + batch->plugin_cu_h[s];
        const int64_t r0 = first[(size_t)s], n = first[(size_t)s + 1] - r0;
        const int64_t k = mark[(size_t)s + 1] - mark[(size_t)s];
        RAD_ISSUE_N(c, m.gather, k, brow_slice(m.h, r0, n, E),
                    praw(dw + RAD_ALIGN_W_MARKERS, RAD_I32, k),
                    brow_slice(m.marks, mark[(size_t)s], k, E));
    }
    const int64_t KM = mark[(size_t)S];
    RAD_ISSUE_N(c, m.project, KM, brows(m.marks, KM), RAD_W(m.head), brows(m.scores, KM));
    RAD_ISSUE_N(c, m.topk, KM, brows(m.scores, KM), brows(m.idx, KM), brows(m.val, KM),
                brows(m.pairs, KM));
    /* Past the last marker's pair, MK filler pairs the last pooled row's copy may read. */
    RAD_ISSUE_N(c, m.fill, 1, brow_slice(m.pairs, KM, MK, 2));
    /* Each sequence's pooled row: its k pairs and, past them, the next pairs or filler, which the
     * server does not read. */
    for (int64_t s = 0; s < S; ++s)
        RAD_ISSUE_N(c, m.copy, 1, brow_slice(m.pairs, mark[(size_t)s], MK, 2),
                    bcol_at(m.pooled, s, PD, 0, PD, 1));
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    g_aligns[rad_build_slot(ctx)] = is_aligner(meta);
    if (g_aligns[rad_build_slot(ctx)]) return declare_aligner(b, meta, ctx);
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    Names& nm = m.nm;

    /* Plain Qwen3: every layer full attention, no sliding window, plain RMS gains. */
    if (meta->n_expert > 0 || rad_meta_geti(meta, "text_config.use_sliding_window", 0)) {
        fprintf(stderr, "radiance: qwen3asr: the decoder has experts or a sliding window; this "
                        "plugin serves the dense, full-attention Qwen3 decoder\n");
        return RAD_E_UNSUPPORTED;
    }
    if (!(g.theta > 0.0f)) g.theta = (float)rad_meta_getf(meta, "rope_parameters.rope_theta", 0.0);
    if (!(g.theta > 0.0f) || g.head_dim <= 0 || g.n_head % g.n_head_kv) {
        fprintf(stderr, "radiance: qwen3asr: the decoder's geometry is incomplete (theta %g, "
                        "head_dim %lld, heads %lld over %lld)\n", (double)g.theta,
                (long long)g.head_dim, (long long)g.n_head, (long long)g.n_head_kv);
        return RAD_E_INVAL;
    }
    g.wadd = 0.0f;
    g.wadd_qk = 0.0f;
    g.w_bf16 = true;

    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    g.kv_dtype = rad_dtype_name(fd.dtype);

    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h       = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qkv     = decl_b(b, nm.f("attn_qkv"), g.act_dtype, {g.max_tok, g.q_dim() + 2 * g.kv_dim()});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, g.q_dim()});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, g.kv_dim()});
    m.b_attn    = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, g.q_dim()});
    m.b_gate_up = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn     = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    m.b_hout    = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits  = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the vocabulary edges, both row-sharded; the head is tied to the embedding
     * (tie_word_embeddings, and the checkpoint ships no lm_head.weight). */
    const char* pre = "model.language_model";
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("%s.embed_tokens.weight", pre)));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("%s.norm.weight", pre)));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("%s.embed_tokens.weight", pre)));
    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_lm_head = decl_w(b, nm.f("output.weight"),
                         weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                         {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});
    /* The encoder's rows, over the lookup and before its reduction (MediaRows says why). */
    m.media = AudioTower::present(meta) && ctx->max_audio_frames > 0;
    if (m.media) RAD_ARCH_TRY(m.mrows.declare(b, g.max_tok, g.n_embd, m.b_x));
    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);

    AttnQ::Wire aw{};
    aw.x = m.b_x; aw.h.x = m.b_h; aw.qkv = m.b_qkv; aw.q = m.b_q; aw.k = m.b_k; aw.attn.x = m.b_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h.x = m.b_h; mw.gate_up = m.b_gate_up; mw.ffn.x = m.b_ffn;
    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const char* lp = "model.language_model.layers";
        const long long li = (long long)l;
        AttnQ::Src as{};
        as.norm   = nm.ckpt("%s.%lld.input_layernorm.weight",  lp, li);
        as.q      = nm.ckpt("%s.%lld.self_attn.q_proj.weight", lp, li);
        as.k      = nm.ckpt("%s.%lld.self_attn.k_proj.weight", lp, li);
        as.v      = nm.ckpt("%s.%lld.self_attn.v_proj.weight", lp, li);
        as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight", lp, li);
        as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight", lp, li);
        as.o      = nm.ckpt("%s.%lld.self_attn.o_proj.weight", lp, li);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv));
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv, g.head_dim, aw, as));
        MlpQ::Src ms{};
        ms.norm = nm.ckpt("%s.%lld.post_attention_layernorm.weight", lp, li);
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight",            lp, li);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",              lp, li);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight",            lp, li);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms));
    }

    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_h});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n_vocab", g.n_vocab),
                                    RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(m.w_lm_head)),
                     {m.b_hout}, {m.b_logits});

    rad_note(b, "rank %d/%d: %lld decoder layers, n_head=%lld n_head_kv=%lld head_dim=%lld "
                "n_ff=%lld theta=%g vocab=[%lld,%lld), lm_head tied",
             g.rank, g.world, (long long)g.n_layer, (long long)g.n_head, (long long)g.n_head_kv,
             (long long)g.head_dim, (long long)g.n_ff, (double)g.theta, (long long)g.vocab_off,
             (long long)(g.vocab_off + g.n_vocab));

    /* The audio tower last, so its activations share the arena with every buffer above. */
    if (m.media) RAD_ARCH_TRY(m.aud.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64));
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (g_aligns[rad_slot(c)]) {
        step_aligner(c, batch);
        return;
    }
    Model& m = g_model[rad_slot(c)];
    /* An encoder pass runs the audio tower and nothing else (RadBatch::enc). */
    if (batch->enc) {
        m.aud.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    m.mrows.step(c, batch, m.b_x, T);
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);
    for (const Layer& l : m.layers) {
        l.attn.step(c, batch);
        l.mlp.step(c, batch);
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_h, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out),
                    RAD_W(m.w_lm_head), brows(m.b_logits, batch->n_out));
    }
}

/* Before declare: the frames a pass carries, so the core sizes the audio encoder's pass. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    if (AudioTower::present(meta)) out->audio_frames = AudioTower::frames_for(meta);
    /* The aligner reads a clip and its words in one step: the clip's rows and its two markers,
     * every marker the words may carry (RAD_ALIGN_MAX_MARKERS) and as many tokens again for the
     * words themselves, rounded up to whole thousands. */
    if (is_aligner(meta) && out->audio_frames > 0) {
        const int64_t rows = out->audio_frames / AudioTower::kMerge + 2 + 2 * RAD_ALIGN_MAX_MARKERS;
        out->step_rows = (rows + 1023) / 1024 * 1024;
    }
    return RAD_OK;
}

/* Qwen3-ASR's audio format (RadAudioFormat): its clip markers; its transcription turn, which is
 * the reference processor's chat template with the request's prompt as the system text and the
 * clip as the user turn; and the forced-language prefix the model was trained with,
 * "language <Name><asr_text>". The language names are the reference processor's
 * LANGUAGE_CODE_TO_NAME. */
static const char* const kLanguages[] = {
    "ar", "Arabic",     "yue", "Cantonese",  "zh", "Chinese",   "cs", "Czech",
    "da", "Danish",     "nl", "Dutch",       "en", "English",   "fil", "Filipino",
    "fi", "Finnish",    "fr", "French",      "de", "German",    "el", "Greek",
    "hi", "Hindi",      "hu", "Hungarian",   "id", "Indonesian", "it", "Italian",
    "ja", "Japanese",   "ko", "Korean",      "mk", "Macedonian", "ms", "Malay",
    "fa", "Persian",    "pl", "Polish",      "pt", "Portuguese", "ro", "Romanian",
    "ru", "Russian",    "es", "Spanish",     "sv", "Swedish",   "th", "Thai",
    "tr", "Turkish",    "vi", "Vietnamese",
};

/* The aligner's languages: the reference processor's FORCED_ALIGNER_LANGUAGES. */
static const char* const kAlignLanguages[] = {
    "zh", "Chinese", "yue", "Cantonese", "en", "English",  "de", "German",
    "es", "Spanish", "fr",  "French",    "it", "Italian",  "pt", "Portuguese",
    "ru", "Russian", "ko",  "Korean",    "ja", "Japanese",
};

static const RadAudioFormat* audio_format(const RadModelMeta* meta) {
    if (!AudioTower::present(meta)) return nullptr;
    /* The aligner transcribes nothing: its turn is the clip and the words with their markers, as
     * the reference's chat template writes it (no system or user turn around them). */
    if (is_aligner(meta)) {
        static RadAudioFormat a{};
        a.struct_size   = (uint32_t)sizeof(RadAudioFormat);
        a.audio_open    = "<|audio_start|>";
        a.audio_close   = "<|audio_end|>";
        a.languages     = kAlignLanguages;
        a.n_languages   = (uint32_t)(sizeof(kAlignLanguages) / sizeof(kAlignLanguages[0]) / 2);
        a.align_prompt  = "{audio}{words}";
        a.align_marker  = "<timestamp>";
        a.align_unit_ms = (uint32_t)rad_meta_geti(meta, "timestamp_segment_time", 0);
        return a.align_unit_ms > 0 ? &a : nullptr;
    }
    static const RadAudioFormat f = {
        (uint32_t)sizeof(RadAudioFormat),
        "<|audio_start|>",
        "<|audio_end|>",
        "<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n{audio}<|im_end|>\n"
        "<|im_start|>assistant\n{language}",
        "language {language}<asr_text>",
        "<asr_text>",
        "language ",
        kLanguages,
        (uint32_t)(sizeof(kLanguages) / sizeof(kLanguages[0]) / 2),
    };
    return &f;
}

}  /* namespace qwen3asr_bf16 */

#ifndef RAD_ARCH_NO_EXPORTS
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(qwen3asr_bf16, "qwen3asr", "", "0.2.0",
                "Qwen3-ASR and Qwen3-ForcedAligner: a Whisper-style audio encoder over a dense "
                "Qwen3 decoder, a recogniser or a timestamp classifier; bf16 weights and "
                "activations")
RAD_ARCH_PROBE(qwen3asr_bf16)
RAD_ARCH_AUDIO_FORMAT(qwen3asr_bf16)
static const RadOptionSpec kOptions[] = {
    { "align-seconds", RAD_OPT_INT, "300", nullptr, 0,
      "Qwen3-ForcedAligner: the longest clip timed, 30 to 300 s; its audio encoder's memory grows "
      "with it, and a longer clip is refused" },
};
extern "C" int rad_plugin_option_count(void) { return 1; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return i == 0 ? &kOptions[0] : nullptr;
}
#endif
