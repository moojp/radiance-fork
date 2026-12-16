#include <arch/rad_arch.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cohereasr_bf16 {

using namespace rad::arch;

constexpr int64_t kMaxEncLayers = 64, kMaxDecLayers = 16;


#define RAD_M(ranged, M) ((ranged) ? RAD_RANGE("M", 1, (M)) : RAD_INT("M", (M)))

inline rad_op rwv(RadBuilder* b, rad_op h, const std::vector<rad_buf>& reads,
                  std::initializer_list<rad_buf> writes) {
    if (h == RAD_NULL_HANDLE) return h;
    rad_op_reads (b, h, reads.data(),  (int)reads.size());
    rad_op_writes(b, h, writes.begin(), (int)writes.size());
    return h;
}

static rad_op gemm_res_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t N,
                          int64_t K, rad_weight w, rad_weight bias, rad_buf res,
                          std::initializer_list<rad_buf> reads, rad_buf y) {
    rad_op h;
    if (bias)
        h = RAD_OP(b, "gemm_nt_bias",
                   RAD_PARAMS(RAD_M(ranged, M), RAD_INT("N", N), RAD_INT("K", K),
                              RAD_STR("dtype", dt), RAD_STR("act", "none")),
                   RAD_WEIGHTS(w, bias));
    else
        h = RAD_OP(b, "gemm_nt_bias",
                   RAD_PARAMS(RAD_M(ranged, M), RAD_INT("N", N), RAD_INT("K", K),
                              RAD_STR("dtype", dt), RAD_STR("act", "none")),
                   RAD_WEIGHTS(w));
    std::vector<rad_buf> r(reads);
    if (res) r.push_back(res);
    return rwv(b, h, r, { y });
}
static rad_op gemm_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t N, int64_t K,
                      rad_weight w, rad_weight bias, std::initializer_list<rad_buf> reads,
                      rad_buf y) {
    return gemm_res_op(b, ranged, dt, M, N, K, w, bias, 0, reads, y);
}
static rad_op gemm_plain_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t N,
                            int64_t K, rad_weight w, std::initializer_list<rad_buf> reads,
                            rad_buf y) {
    return rw(b, RAD_OP(b, "gemm_nt",
                        RAD_PARAMS(RAD_M(ranged, M), RAD_INT("N", N), RAD_INT("K", K),
                                   RAD_STR("dtype", dt)),
                        RAD_WEIGHTS(w)),
              reads, { y });
}

static rad_op norm_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t n, double eps,
                      rad_weight w, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_M(ranged, M), RAD_INT("n", n), RAD_F64("eps", eps),
                                   RAD_STR("dtype", dt)),
                        RAD_WEIGHTS(w)),
              { x }, { y });
}

static rad_op act_mul_op(RadBuilder* b, int ranged, const char* dt, const char* act, int64_t M,
                         int64_t n, rad_buf a, rad_buf bb, rad_buf y) {
    return rw(b, RAD_OP(b, "act_mul",
                        RAD_PARAMS(RAD_M(ranged, M), RAD_INT("n", n), RAD_STR("act", act),
                                   RAD_STR("dtype", dt)),
                        RAD_NOWEIGHTS),
              { a, bb }, { y });
}

static rad_op silu_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t n, rad_buf x) {
    return rw(b, RAD_OP(b, "silu",
                        RAD_PARAMS(RAD_M(ranged, M), RAD_INT("n", n), RAD_STR("dtype", dt)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

static rad_op add_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t n,
                     rad_buf a, rad_buf bb, rad_buf y) {
    return rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_M(ranged, M), RAD_INT("n", n), RAD_STR("dtype", dt)),
                        RAD_NOWEIGHTS),
              { a, bb }, { y });
}

static rad_op add_scaled_op(RadBuilder* b, int ranged, const char* dt, int64_t M, int64_t n,
                            double alpha, rad_buf x, rad_buf add, rad_buf y) {
    return rw(b, RAD_OP(b, "add_scaled",
                        RAD_PARAMS(RAD_M(ranged, M), RAD_INT("n", n), RAD_F64("alpha", alpha),
                                   RAD_STR("dtype", dt)),
                        RAD_NOWEIGHTS),
              { x, add }, { y });
}

static rad_op conv2d_op(RadBuilder* b, int ranged, const char* dt, int64_t Mmax, int64_t width,
                        int64_t cin, int64_t cout, int64_t kh, int64_t kw, int64_t stride,
                        int64_t pad, int64_t cu_div, int64_t valid_stride, rad_weight w,
                        rad_weight bias, rad_buf x, rad_buf y) {
    rad_op h;
    if (bias)
        h = RAD_OP(b, "conv2d",
                   RAD_PARAMS(RAD_M(ranged, Mmax), RAD_INT("width", width), RAD_INT("cin", cin), RAD_INT("cout", cout),
                              RAD_INT("kh", kh), RAD_INT("kw", kw),
                              RAD_INT("stride", stride), RAD_INT("pad", pad),
                              RAD_INT("cu_div", cu_div), RAD_INT("valid_stride", valid_stride),
                              RAD_STR("dtype", dt)),
                   RAD_WEIGHTS(w, bias));
    else
        h = RAD_OP(b, "conv2d",
                   RAD_PARAMS(RAD_M(ranged, Mmax), RAD_INT("width", width), RAD_INT("cin", cin), RAD_INT("cout", cout),
                              RAD_INT("kh", kh), RAD_INT("kw", kw),
                              RAD_INT("stride", stride), RAD_INT("pad", pad),
                              RAD_INT("cu_div", cu_div), RAD_INT("valid_stride", valid_stride),
                              RAD_STR("dtype", dt)),
                   RAD_WEIGHTS(w));
    return rw(b, h, { x }, { y });
}

struct Encoder {
    int64_t mel = 0, chan = 0, hidden = 0, ffn = 0, heads = 0, head_dim = 0, conv_k = 0;
    int64_t stages = 0, merge = 0, depth = 0;
    int64_t P = 0, R = 0;
    int64_t w0 = 0, w1 = 0, wq = 0;
    double  eps = 0.0, theta = 10000.0, ffn_scale = 0.5;
    bool    on = false;

    rad_weight s_c0_w = 0, s_c0_b = 0, s_c1_w = 0, s_c1_b = 0, s_p1_w = 0, s_p1_b = 0;
    rad_weight s_c2_w = 0, s_c2_b = 0, s_p2_w = 0, s_p2_b = 0, s_out_w = 0, s_out_b = 0;
    rad_buf b_s0 = 0, b_s1 = 0, b_s2 = 0, b_s3 = 0, b_s4 = 0, b_x = 0;
    rad_op  op_c0 = 0, op_silu0 = 0, op_c1 = 0, op_p1 = 0, op_silu1 = 0, op_c2 = 0, op_p2 = 0,
            op_silu2 = 0, op_out = 0, op_pos = 0;

    struct Layer {
        rad_weight ffn1_gu = 0, ffn1_gu_b = 0, ffn1_dn = 0, ffn1_dn_b = 0;
        rad_weight ffn2_gu = 0, ffn2_gu_b = 0, ffn2_dn = 0, ffn2_dn_b = 0;
        rad_weight att_qkv = 0, att_o = 0, att_o_b = 0, att_qn = 0, att_kn = 0;
        rad_weight pw1 = 0, pw1_b = 0, dw = 0, dw_b = 0, pw2 = 0, pw2_b = 0;
        rad_weight n_ffn1 = 0, n_att = 0, n_conv = 0, n_ffn2 = 0;
        rad_op ln_ffn1 = 0, f1gu = 0, f1glu = 0, f1dn = 0, a1 = 0;
        rad_op ln_att = 0, qkv = 0, qkr = 0, attn = 0, o = 0;
        rad_op ln_conv = 0, c1 = 0, glu = 0, dwc = 0, dsilu = 0, c2 = 0;
        rad_op ln_ffn2 = 0, f2gu = 0, f2glu = 0, f2dn = 0, a2 = 0;
    };
    std::vector<Layer> L;
    rad_weight w_norm = 0, w_bridge = 0;
    rad_buf b_h = 0, b_gu = 0, b_u = 0, b_tmp = 0, b_qkv = 0, b_att = 0;
    rad_buf b_pc1 = 0, b_glu = 0, b_dw = 0, b_pos = 0, b_out = 0;
    static constexpr int kMaxRegions = 8;
    int32_t regions = 1;
    rad_buf b_cu = 0, b_cuk = 0;
    mutable int32_t cuk_host[(kMaxRegions + 1) * 2] = { 0 };
    int32_t pass_region(const RadBatch* b) const {
        const int32_t reg = b->enc_item;
        return reg > 0 && reg <= regions ? reg : 0;
    }
    int32_t seq_region(const RadBatch* b, int64_t i) const {
        const int32_t reg = b->cross_slot ? b->cross_slot[i] : 0;
        return reg > 0 && reg <= regions ? reg : 0;
    }
    rad_buf b_bridge = 0;
    int64_t dhidden = 0;
    rad_op  op_norm = 0, op_bridge = 0;

    static bool present(const RadModelMeta* m) {
        return !std::strcmp(rad_meta_gets(m, "encoder_config.model_type", ""),
                            "cohere_asr_v2_encoder") &&
               rad_meta_geti(m, "encoder_config.num_hidden_layers", 0) > 0;
    }
    static int64_t frames_for(const RadModelMeta* m) {
        const int64_t rate = rad_meta_geti(m, "processor.feature_extractor.sampling_rate", 16000);
        const int64_t hop  = rad_meta_geti(m, "processor.feature_extractor.hop_length", 160);
        if (rate <= 0 || hop <= 0) return 0;
        const int64_t real = (30 * rate) / hop;
        return (real + 7) / 8 * 8;
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                int64_t dec_hidden);
    void step(RadCtx* c, const RadBatch* batch) const;
};

int Encoder::declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                     int64_t dec_hidden) {
    on = false;
    if (!present(m) || ctx->max_audio_frames <= 0) return RAD_OK;
    auto gi = [&](const char* k, int64_t d) { return rad_meta_geti(m, k, d); };
    mel    = gi("encoder_config.num_mel_bins", 0);
    chan   = gi("encoder_config.subsampling_conv_channels", 0);
    hidden = gi("encoder_config.hidden_size", 0);
    ffn    = gi("encoder_config.intermediate_size", 0);
    heads  = gi("encoder_config.num_attention_heads", 0);
    depth  = gi("encoder_config.num_hidden_layers", 0);
    conv_k = gi("encoder_config.conv_kernel_size", 0);
    stages = gi("encoder_config.subsampling_factor", 8);
    stages = stages == 8 ? 3 : (stages == 4 ? 2 : (stages == 2 ? 1 : 0));
    eps    = rad_meta_getf(m, "encoder_config.rms_norm_eps", 0.0);
    theta  = rad_meta_getf(m, "encoder_config.rope_parameters.rope_theta", 0.0);
    merge  = int64_t(1) << stages;
    head_dim = heads > 0 ? hidden / heads : 0;
    P = ctx->max_audio_frames;
    R = P / merge;
    regions = ctx->media_regions > 0 && ctx->media_regions <= kMaxRegions
                  ? (int32_t)ctx->media_regions : 1;
    dhidden = dec_hidden;
    w0 = mel / 2; w1 = mel / 4; wq = mel >> stages;
    if (mel <= 0 || chan <= 0 || hidden <= 0 || ffn <= 0 || heads <= 0 || depth <= 0 ||
        depth > kMaxEncLayers || conv_k <= 0 || (conv_k & 1) == 0 || stages == 0 ||
        dec_hidden <= 0 || heads * head_dim != hidden || !(eps > 0.0) || !(theta > 0.0) ||
        (P % merge) || (mel % merge)) {
        std::fprintf(stderr, "radiance: cohereasr: the container's encoder_config is incomplete "
                             "or not served (mel %lld, channels %lld, hidden %lld, ff %lld, "
                             "heads %lld, layers %lld, conv kernel %lld, subsampling %lld)\n",
                     (long long)mel, (long long)chan, (long long)hidden, (long long)ffn,
                     (long long)heads, (long long)depth, (long long)conv_k, (long long)merge);
        return RAD_E_INVAL;
    }
    const char* dt = "bf16";
    const int64_t flat = chan * wq;

    auto wgt = [&](const char* dn, uint32_t dt2, std::initializer_list<int64_t> shape) {
        const char* src = nm.ckpt("coh.%s", dn);
        if (map_copy(b, nm.f(dn), src) < 0) return (rad_weight)0;
        return decl_w(b, nm.f(dn), dt2, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    };
    s_c0_w = wgt("sub.c0_w", RAD_BF16, { chan, 1, 3, 3 });
    s_c0_b = wgt("sub.c0_b", RAD_BF16, { chan });
    s_c1_w = wgt("sub.c1_w", RAD_BF16, { chan, chan, 3, 3 });
    s_c1_b = wgt("sub.c1_b", RAD_BF16, { chan });
    s_p1_w = wgt("sub.p1_w", RAD_BF16, { chan, chan });
    s_p1_b = wgt("sub.p1_b", RAD_BF16, { chan });
    s_c2_w = wgt("sub.c2_w", RAD_BF16, { chan, chan, 3, 3 });
    s_c2_b = wgt("sub.c2_b", RAD_BF16, { chan });
    s_p2_w = wgt("sub.p2_w", RAD_BF16, { chan, chan });
    s_p2_b = wgt("sub.p2_b", RAD_BF16, { chan });
    s_out_w = wgt("sub.out_w", RAD_BF16, { hidden, flat });
    s_out_b = wgt("sub.out_b", RAD_BF16, { hidden });
    w_norm   = wgt("enc_final_norm", RAD_F32, { hidden });
    w_bridge = wgt("bridge", RAD_BF16, { dec_hidden, hidden });
    if (!s_c0_w || !s_c1_w || !s_p1_w || !s_c2_w || !s_p2_w || !s_out_w || !w_norm || !w_bridge) {
        std::fprintf(stderr, "radiance: cohereasr: the container holds none of the transformed "
                             "weights this plugin reads -- convert with the prep file "
                             "(mk_cohereasr_prep.py) merged in by `rad-convert --add`\n");
        return RAD_E_UNSUPPORTED;
    }

    b_s0 = decl_b(b, nm.f("sub.s0"), RAD_BF16, { (P / 2) * w0, chan });
    b_s1 = decl_b(b, nm.f("sub.s1"), RAD_BF16, { (P / 4) * w1, chan });
    b_s2 = decl_b(b, nm.f("sub.s2"), RAD_BF16, { (P / 4) * w1, chan });
    b_s3 = decl_b(b, nm.f("sub.s3"), RAD_BF16, { R * wq, chan });
    b_s4 = decl_b(b, nm.f("sub.s4"), RAD_BF16, { R, wq, chan });
    b_x  = decl_b(b, nm.f("enc.x"),   RAD_BF16, { R, hidden });
    op_c0 = conv2d_op(b, 1, dt, P, mel, 1, chan, 3, 3, 2, 1, 1, 1, s_c0_w, s_c0_b, b_s0, b_s0);
    op_silu0 = silu_op(b, 1, dt, (P / 2) * w0, chan, b_s0);
    op_c1 = conv2d_op(b, 1, dt, P / 2, w0, chan, chan, 3, 3, 2, 1, 2, 2, s_c1_w, s_c1_b,
                       b_s0, b_s1);
    op_p1 = gemm_op(b, 1, dt, (P / 4) * w1, chan, chan, s_p1_w, s_p1_b, { b_s1 }, b_s2);
    op_silu1 = silu_op(b, 1, dt, (P / 4) * w1, chan, b_s2);
    op_c2 = conv2d_op(b, 1, dt, P / 4, w1, chan, chan, 3, 3, 2, 1, 4, 4, s_c2_w, s_c2_b,
                       b_s2, b_s3);
    op_p2 = gemm_op(b, 1, dt, R * wq, chan, chan, s_p2_w, s_p2_b, { b_s3 }, b_s4);
    op_silu2 = silu_op(b, 1, dt, R * wq, chan, b_s4);
    op_out = gemm_op(b, 1, dt, R, hidden, flat, s_out_w, s_out_b, { b_s4 }, b_x);

    b_h   = decl_b(b, nm.f("enc.h"),   RAD_BF16, { R, hidden });
    b_gu  = decl_b(b, nm.f("enc.gu"),  RAD_BF16, { R, 2 * ffn });
    b_u   = decl_b(b, nm.f("enc.u"),   RAD_BF16, { R, ffn });
    b_tmp = decl_b(b, nm.f("enc.tmp"), RAD_BF16, { R, hidden });
    b_qkv = decl_b(b, nm.f("enc.qkv"), RAD_BF16, { R, 3 * hidden });
    b_att = decl_b(b, nm.f("enc.att"), RAD_BF16, { R, hidden });
    b_pc1 = decl_b(b, nm.f("enc.pc1"), RAD_BF16, { R, 2 * hidden });
    b_glu = decl_b(b, nm.f("enc.glu"), RAD_BF16, { R, hidden });
    b_dw  = decl_b(b, nm.f("enc.dw"),  RAD_BF16, { R, hidden });
    b_out = decl_b(b, nm.f("enc.out"), RAD_BF16, { R, hidden });
    b_cu  = decl_b(b, nm.f("enc.cu"),  RAD_I32, { 2 }, RAD_BUF_PERSIST);
    b_cuk = decl_b(b, nm.f("enc.cuk"), RAD_I32, { (kMaxRegions + 1) * 2 }, RAD_BUF_PERSIST);
    b_pos = decl_b(b, nm.f("enc.pos"), RAD_I32, { R });
    op_pos = rw(b, RAD_OP(b, "iota",
                          RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("start", 0),
                                     RAD_INT("step", 1)),
                          RAD_NOWEIGHTS),
                {}, { b_pos });
    b_bridge = decl_b(b, nm.f("enc.bridged"), RAD_BF16,
                      { (int64_t)(regions + 1) * R, dec_hidden }, RAD_BUF_PERSIST);

    L.resize((size_t)depth);
    for (int64_t l = 0; l < depth; ++l) {
        Layer& y = L[(size_t)l];
        const int grp = (int)l + 1;
        auto w = [&](const char* what, uint32_t dt2, std::initializer_list<int64_t> shape) {
            return wcopy(b, nm.f("e%d.%s", (int)l, what), nm.ckpt("coh.e%d.%s", (int)l, what),
                         dt2, shape, grp);
        };
        y.ffn1_gu = w("ffn1_gateup", RAD_BF16, { 2 * ffn, hidden });
        y.ffn1_gu_b = w("ffn1_gateup_b", RAD_BF16, { 2 * ffn });
        y.ffn1_dn = w("ffn1_down", RAD_BF16, { hidden, ffn });
        y.ffn1_dn_b = w("ffn1_down_b", RAD_BF16, { hidden });
        y.ffn2_gu = w("ffn2_gateup", RAD_BF16, { 2 * ffn, hidden });
        y.ffn2_gu_b = w("ffn2_gateup_b", RAD_BF16, { 2 * ffn });
        y.ffn2_dn = w("ffn2_down", RAD_BF16, { hidden, ffn });
        y.ffn2_dn_b = w("ffn2_down_b", RAD_BF16, { hidden });
        y.att_qkv = w("att_qkv", RAD_BF16, { 3 * hidden, hidden });
        y.att_o = w("att_o", RAD_BF16, { hidden, hidden });
        y.att_o_b = w("att_o_b", RAD_BF16, { hidden });
        y.att_qn = w("att_qn", RAD_F32, { head_dim });
        y.att_kn = w("att_kn", RAD_F32, { head_dim });
        y.pw1 = w("conv_pw1", RAD_BF16, { 2 * hidden, hidden });
        y.pw1_b = w("conv_pw1_b", RAD_BF16, { 2 * hidden });
        y.dw = w("conv_dw", RAD_BF16, { hidden, conv_k, conv_k });
        y.dw_b = w("conv_dw_b", RAD_BF16, { hidden });
        y.pw2 = w("conv_pw2", RAD_BF16, { hidden, hidden });
        y.pw2_b = w("conv_pw2_b", RAD_BF16, { hidden });
        y.n_ffn1 = w("norm_ffn1", RAD_F32, { hidden });
        y.n_att = w("norm_att", RAD_F32, { hidden });
        y.n_conv = w("norm_conv", RAD_F32, { hidden });
        y.n_ffn2 = w("norm_ffn2", RAD_F32, { hidden });
        if (!y.ffn1_gu || !y.att_qkv || !y.dw || !y.n_ffn2) return RAD_E_UNSUPPORTED;

        auto feed = [&](rad_weight nw, rad_weight gu, rad_weight gob, rad_weight dn,
                        rad_weight dob, rad_op& ln, rad_op& ogu, rad_op& oglu, rad_op& odown,
                        rad_op& oadd) {
            ln = norm_op(b, 1, dt, R, hidden, eps, nw, b_x, b_h);
            ogu = gemm_op(b, 1, dt, R, 2 * ffn, hidden, gu, gob, { b_h }, b_gu);
            oglu = act_mul_op(b, 1, dt, "silu", R, ffn, b_gu, b_gu, b_u);
            odown = gemm_op(b, 1, dt, R, hidden, ffn, dn, dob, { b_u }, b_tmp);
            oadd = add_scaled_op(b, 1, dt, R, hidden, ffn_scale, b_x, b_tmp, b_x);
        };
        feed(y.n_ffn1, y.ffn1_gu, y.ffn1_gu_b, y.ffn1_dn, y.ffn1_dn_b, y.ln_ffn1, y.f1gu,
             y.f1glu, y.f1dn, y.a1);
        feed(y.n_ffn2, y.ffn2_gu, y.ffn2_gu_b, y.ffn2_dn, y.ffn2_dn_b, y.ln_ffn2, y.f2gu,
             y.f2glu, y.f2dn, y.a2);

        y.ln_att = norm_op(b, 1, dt, R, hidden, eps, y.n_att, b_x, b_h);
        y.qkv = gemm_plain_op(b, 1, dt, R, 3 * hidden, hidden, y.att_qkv, { b_h }, b_qkv);
        y.qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                             RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", head_dim),
                                        RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                                        RAD_F64("theta", theta), RAD_F64("eps", eps),
                                        RAD_STR("mode", "neox")),
                             RAD_WEIGHTS(y.att_qn, y.att_kn)),
                   { b_qkv, b_pos }, { b_qkv });
        y.attn = rw(b, RAD_OP(b, "attn_dense",
                              RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", head_dim),
                                         RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                         RAD_STR("dtype", dt),
                                         RAD_F64("scale", 1.0 / std::sqrt((double)head_dim)),
                                         RAD_INT("max_seqlen", R), RAD_INT("cu_div", merge)),
                              RAD_NOWEIGHTS),
                   { b_qkv }, { b_att });
        y.o = gemm_res_op(b, 1, dt, R, hidden, hidden, y.att_o, y.att_o_b, b_x, { b_att }, b_x);

        y.ln_conv = norm_op(b, 1, dt, R, hidden, eps, y.n_conv, b_x, b_h);
        y.c1 = gemm_op(b, 1, dt, R, 2 * hidden, hidden, y.pw1, y.pw1_b, { b_h }, b_pc1);
        y.glu = act_mul_op(b, 1, dt, "sigmoid", R, hidden, b_pc1, b_pc1, b_glu);
        y.dwc = rw(b, RAD_OP(b, "conv2d_dw",
                             RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", hidden),
                                        RAD_INT("width", 1), RAD_INT("k", conv_k),
                                        RAD_STR("act", "none"), RAD_STR("dtype", dt)),
                             RAD_WEIGHTS(y.dw, y.dw_b)),
                   { b_glu }, { b_dw });
        y.dsilu = silu_op(b, 1, dt, R, hidden, b_dw);
        y.c2 = gemm_res_op(b, 1, dt, R, hidden, hidden, y.pw2, y.pw2_b, b_x, { b_dw }, b_x);
    }
    op_norm = norm_op(b, 1, dt, R, hidden, eps, w_norm, b_x, b_out);
    op_bridge = gemm_plain_op(b, 1, dt, R, dec_hidden, hidden, w_bridge, { b_out }, b_bridge);

    if (!ctx->shape_probe) {
        RadEncoderDecl e{};
        e.name        = "audio";
        e.modalities  = RAD_MM_AUDIO;
        e.patch_dim   = mel;
        e.merge       = merge;
        e.max_patches = P;
        e.n_embd      = hidden;
        e.out         = b_out;
        e.one_grid    = 1;
        e.per_item_region = 1;
        RAD_ARCH_TRY(rad_declare_encoder(b, &e));
    }
    rad_note(b, "cohere-asr encoder: %lld mel bins, %lld channels, merge %lld; %lld blocks of "
                "%lld (%lld heads x %lld, ff %lld, conv kernel %lld, ff residual 0.5); %lld "
                "frames a pass -> %lld rows",
             (long long)mel, (long long)chan, (long long)merge, (long long)depth,
             (long long)hidden, (long long)heads, (long long)head_dim, (long long)ffn,
             (long long)conv_k, (long long)P, (long long)R);
    on = true;
    return RAD_OK;
}

void Encoder::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t Pn = batch->enc_n_patch, S = batch->enc_n_seg;
    if (!on || Pn <= 0 || Pn > P || (Pn % merge) || S != 1) {
        rad_step_fail(c, "cohereasr: an audio pass this program's encoder cannot serve: none "
                         "declared, more frames than it was declared for, not whole merge rows, "
                         "or more than one clip a pass");
        return;
    }
    const int64_t Rn = Pn / merge;
    const RadOperand frames = praw2(batch->enc_pixels, RAD_BF16, Pn, mel);
    const RadOperand valid = praw(batch->enc_coord + Pn, RAD_I32, Pn);
    const RadOperand cu    = praw(batch->enc_cu, RAD_I32, S + 1);
    RAD_ISSUE_N(c, op_c0, Pn, frames, RAD_W(s_c0_w), cu, valid, brows(b_s0, (Pn / 2) * w0),
                RAD_W(s_c0_b));
    RAD_ISSUE_N(c, op_silu0, (Pn / 2) * w0, brows(b_s0, (Pn / 2) * w0),
                brows(b_s0, (Pn / 2) * w0));
    RAD_ISSUE_N(c, op_c1, Pn / 2, brows(b_s0, (Pn / 2) * w0), RAD_W(s_c1_w), cu, valid,
                brows(b_s1, (Pn / 4) * w1), RAD_W(s_c1_b));
    RAD_ISSUE_N(c, op_p1, (Pn / 4) * w1, brows(b_s1, (Pn / 4) * w1), RAD_W(s_p1_w),
                RAD_W(s_p1_b), RAD_NONE, brows(b_s2, (Pn / 4) * w1));
    RAD_ISSUE_N(c, op_silu1, (Pn / 4) * w1, brows(b_s2, (Pn / 4) * w1),
                brows(b_s2, (Pn / 4) * w1));
    RAD_ISSUE_N(c, op_c2, Pn / 4, brows(b_s2, (Pn / 4) * w1), RAD_W(s_c2_w), cu, valid,
                brows(b_s3, Rn * wq), RAD_W(s_c2_b));
    RAD_ISSUE_N(c, op_p2, Rn * wq, brows(b_s3, Rn * wq), RAD_W(s_p2_w), RAD_W(s_p2_b),
                RAD_NONE, brows(b_s4, Rn));
    RAD_ISSUE_N(c, op_silu2, Rn * wq, brows(b_s4, Rn), brows(b_s4, Rn));
    RAD_ISSUE_N(c, op_out, Rn, brows(b_s4, Rn), RAD_W(s_out_w), RAD_W(s_out_b), RAD_NONE,
                brows(b_x, Rn));
    RAD_ISSUE_N(c, op_pos, Rn, brows(b_pos, Rn));

    for (const Layer& y : L) {
        RAD_ISSUE_N(c, y.ln_ffn1, Rn, brows(b_x, Rn), RAD_W(y.n_ffn1), brows(b_h, Rn));
        RAD_ISSUE_N(c, y.f1gu, Rn, brows(b_h, Rn), RAD_W(y.ffn1_gu), RAD_W(y.ffn1_gu_b),
                    RAD_NONE, brows(b_gu, Rn));
        RAD_ISSUE_N(c, y.f1glu, Rn, bcol(b_gu, 0, ffn, Rn), bcol(b_gu, ffn, ffn, Rn),
                    brows(b_u, Rn));
        RAD_ISSUE_N(c, y.f1dn, Rn, brows(b_u, Rn), RAD_W(y.ffn1_dn), RAD_W(y.ffn1_dn_b),
                    RAD_NONE, brows(b_tmp, Rn));
        RAD_ISSUE_N(c, y.a1, Rn, brows(b_x, Rn), brows(b_tmp, Rn), brows(b_x, Rn));

        RAD_ISSUE_N(c, y.ln_att, Rn, brows(b_x, Rn), RAD_W(y.n_att), brows(b_h, Rn));
        RAD_ISSUE_N(c, y.qkv, Rn, brows(b_h, Rn), RAD_W(y.att_qkv), brows(b_qkv, Rn));
        RAD_ISSUE_N(c, y.qkr, Rn, brows(b_qkv, Rn), brows(b_pos, Rn), RAD_W(y.att_qn),
                    RAD_W(y.att_kn));
        RAD_ISSUE_N(c, y.attn, Rn, bcol(b_qkv, 0, hidden, Rn), bcol(b_qkv, hidden, hidden, Rn),
                    bcol(b_qkv, 2 * hidden, hidden, Rn), cu, brows(b_att, Rn));
        RAD_ISSUE_N(c, y.o, Rn, brows(b_att, Rn), RAD_W(y.att_o), RAD_W(y.att_o_b),
                    brows(b_x, Rn), brows(b_x, Rn));

        RAD_ISSUE_N(c, y.ln_conv, Rn, brows(b_x, Rn), RAD_W(y.n_conv), brows(b_h, Rn));
        RAD_ISSUE_N(c, y.c1, Rn, brows(b_h, Rn), RAD_W(y.pw1), RAD_W(y.pw1_b), RAD_NONE,
                    brows(b_pc1, Rn));
        RAD_ISSUE_N(c, y.glu, Rn, bcol(b_pc1, hidden, hidden, Rn), bcol(b_pc1, 0, hidden, Rn),
                    brows(b_glu, Rn));
        RAD_ISSUE_N(c, y.dwc, Rn, brows(b_glu, Rn), RAD_W(y.dw), RAD_W(y.dw_b), RAD_NONE,
                    brows(b_dw, Rn));
        RAD_ISSUE_N(c, y.dsilu, Rn, brows(b_dw, Rn), brows(b_dw, Rn));
        RAD_ISSUE_N(c, y.c2, Rn, brows(b_dw, Rn), RAD_W(y.pw2), RAD_W(y.pw2_b),
                    brows(b_x, Rn), brows(b_x, Rn));

        RAD_ISSUE_N(c, y.ln_ffn2, Rn, brows(b_x, Rn), RAD_W(y.n_ffn2), brows(b_h, Rn));
        RAD_ISSUE_N(c, y.f2gu, Rn, brows(b_h, Rn), RAD_W(y.ffn2_gu), RAD_W(y.ffn2_gu_b),
                    RAD_NONE, brows(b_gu, Rn));
        RAD_ISSUE_N(c, y.f2glu, Rn, bcol(b_gu, 0, ffn, Rn), bcol(b_gu, ffn, ffn, Rn),
                    brows(b_u, Rn));
        RAD_ISSUE_N(c, y.f2dn, Rn, brows(b_u, Rn), RAD_W(y.ffn2_dn), RAD_W(y.ffn2_dn_b),
                    RAD_NONE, brows(b_tmp, Rn));
        RAD_ISSUE_N(c, y.a2, Rn, brows(b_x, Rn), brows(b_tmp, Rn), brows(b_x, Rn));
    }
    RAD_ISSUE_N(c, op_norm, Rn, brows(b_x, Rn), RAD_W(w_norm), brows(b_out, Rn));
    const int32_t reg = pass_region(batch);
    RAD_ISSUE_N(c, op_bridge, Rn, brows(b_out, Rn), RAD_W(w_bridge),
                brow_slice(b_bridge, (int64_t)reg * R, Rn, dhidden));

    if (reg > 0) {
        cuk_host[reg * 2] = reg * (int32_t)R;
        cuk_host[reg * 2 + 1] = (int32_t)(reg * R + Rn);
        if (void* dst = rad_buf_ptr(c, b_cuk))
            rad_memcpy_async(static_cast<char*>(dst) + reg * 2 * sizeof(int32_t),
                             &cuk_host[reg * 2], 2 * sizeof(int32_t), rad_stream(c));
    }
}

static Encoder g_enc[MAX_SLOTS];

struct Decoder {
    int64_t H = 0, heads = 0, kv_heads = 0, hd = 0, ffn = 0, enc_H = 0, depth = 0, vocab = 0;
    int64_t T = 0, LR = 0, R = 0, CX = 0, KV = 0, QKV = 0;
    double  eps = 0.0, theta = 10000.0;
    bool    on = false;
    rad_kvgroup kv = 0;
    rad_weight w_embed = 0, w_norm = 0;

    struct Layer {
        rad_weight self_qkv = 0, self_o = 0, self_qn = 0, self_kn = 0;
        rad_weight cross_q = 0, cross_k = 0, cross_v = 0, cross_o = 0, cross_qn = 0, cross_kn = 0;
        rad_weight ffn_gu = 0, ffn_dn = 0, n_self = 0, n_cross = 0, n_ffn = 0;
        rad_op ln_self = 0, qkv = 0, qkr = 0, lift = 0, kvst = 0, attn = 0, so = 0, o = 0;
        rad_op ln_cross = 0, cq = 0, cqn = 0, cross = 0, co = 0, coad = 0;
        rad_op ln_ffn = 0, gu = 0, glu = 0, dn = 0, dna = 0;
        rad_buf b_k = 0, b_v = 0;
        rad_op  xk = 0, xkn = 0, xv = 0;
    };
    std::vector<Layer> L;

    rad_buf b_x = 0, b_h = 0, b_qkv = 0, b_qd = 0, b_att = 0, b_gu = 0, b_u = 0, b_n = 0, b_tmp = 0;
    rad_buf b_cq = 0;
    rad_buf b_hout = 0, b_logits = 0;
    rad_op  op_embed = 0, op_norm = 0, op_gather = 0, op_logits = 0;

    static bool present(const RadModelMeta* m) {
        return !std::strcmp(rad_meta_gets(m, "decoder_config.model_type", ""),
                            "cohere_asr_v2_decoder");
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                const Encoder& enc);
    void step(RadCtx* c, const RadBatch* batch, const Encoder& enc) const;
    void cross_step(RadCtx* c, const Encoder& enc, int64_t Rn, int32_t reg) const;
};

int Decoder::declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                     const Encoder& enc) {
    on = false;
    if (!present(m)) return RAD_OK;
    if (!enc.on) {
        std::fprintf(stderr, "radiance: cohereasr: the container names a decoder but no encoder "
                             "this plugin serves\n");
        return RAD_E_INVAL;
    }
    auto gi = [&](const char* k, int64_t d) { return rad_meta_geti(m, k, d); };
    H        = gi("decoder_config.hidden_size", 0);
    depth    = gi("decoder_config.num_hidden_layers", 0);
    heads    = gi("decoder_config.num_attention_heads", 0);
    kv_heads = gi("decoder_config.num_key_value_heads", heads);
    hd       = gi("decoder_config.head_dim", heads ? H / heads : 0);
    ffn      = gi("decoder_config.intermediate_size", 0);
    vocab    = gi("decoder_config.vocab_size", gi("vocab_size", 0));
    eps      = rad_meta_getf(m, "decoder_config.rms_norm_eps", 0.0);
    theta    = rad_meta_getf(m, "decoder_config.rope_parameters.rope_theta", 0.0);
    T        = ctx->max_tok;
    LR       = ctx->max_seqs * (ctx->max_spec > 0 ? ctx->max_spec + 1 : 1);
    if (ctx->max_out_rows > LR) LR = ctx->max_out_rows;
    if (LR > T) LR = T;
    R        = enc.R;
    CX       = heads * hd;
    KV       = kv_heads * hd;
    QKV      = H + 2 * KV;
    enc_H    = enc.hidden;
    if (H <= 0 || depth <= 0 || depth > kMaxDecLayers || heads <= 0 || kv_heads <= 0 || hd <= 0 ||
        heads % kv_heads || heads * hd != H || ffn <= 0 || vocab <= 0 || !(eps > 0.0) ||
        !(theta > 0.0) || T <= 0 || !enc.on) {
        std::fprintf(stderr, "radiance: cohereasr: the container's decoder_config is incomplete "
                             "or not served (hidden %lld, layers %lld, heads %lld over %lld of "
                             "%lld, ff %lld, vocab %lld)\n", (long long)H, (long long)depth,
                     (long long)heads, (long long)kv_heads, (long long)hd, (long long)ffn,
                     (long long)vocab);
        return RAD_E_INVAL;
    }
    const char* dt = "bf16";

    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = kv_heads;
    fd.head_dim  = hd;
    kv = rad_decl_kv_group(b, nm.f("kv_self"), &fd);
    const char* kdt = rad_dtype_name(fd.dtype);

    RAD_ARCH_TRY(map_copy(b, nm.f("embed"), nm.ckpt("coh.embed")));
    w_embed = decl_w(b, nm.f("embed"), RAD_BF16, {(int64_t)vocab, H}, RAD_ACCESS_VOCAB,
                     RAD_SHARD_NONE, grp_model());
    RAD_ARCH_TRY(map_copy(b, nm.f("dec_final_norm"), nm.ckpt("coh.dec_final_norm")));
    w_norm = decl_w(b, nm.f("dec_final_norm"), RAD_F32, {H}, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_model());
    if (!w_embed || !w_norm) return RAD_E_UNSUPPORTED;

    b_x     = decl_b(b, nm.f("dec.x"),   RAD_BF16, { T, H });
    b_h     = decl_b(b, nm.f("dec.h"),   RAD_BF16, { T, H });
    b_qkv   = decl_b(b, nm.f("dec.qkv"), RAD_BF16, { T, QKV });
    b_qd    = decl_b(b, nm.f("dec.qd"),  RAD_BF16, { T, H });
    b_att   = decl_b(b, nm.f("dec.att"), RAD_BF16, { T, H });
    b_gu    = decl_b(b, nm.f("dec.gu"),  RAD_BF16, { T, 2 * ffn });
    b_u     = decl_b(b, nm.f("dec.u"),   RAD_BF16, { T, ffn });
    b_n     = decl_b(b, nm.f("dec.norm"),RAD_BF16, { T, H });
    b_tmp   = decl_b(b, nm.f("dec.tmp"), RAD_BF16, { T, H });
    b_cq    = decl_b(b, nm.f("dec.cq"),  RAD_BF16, { T, CX });
    b_hout  = decl_b(b, nm.f("dec.hout"),RAD_BF16, { LR, H });
    b_logits = decl_b(b, nm.f("logits"), RAD_F32, { LR, vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, b_logits));

    op_embed = rw(b, RAD_OP(b, "embed_lookup",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", H),
                                       RAD_INT("n_vocab", vocab), RAD_STR("dtype", dt),
                                       RAD_INT("vocab_offset", 0)),
                            RAD_WEIGHTS(w_embed)),
                  {}, { b_x });

    L.resize((size_t)depth);
    for (int64_t l = 0; l < depth; ++l) {
        Layer& y = L[(size_t)l];
        const int grp = 100 + (int)l;
        auto w = [&](const char* what, uint32_t dt2, std::initializer_list<int64_t> shape) {
            return wcopy(b, nm.f("d%d.%s", (int)l, what), nm.ckpt("coh.d%d.%s", (int)l, what),
                         dt2, shape, grp);
        };
        y.self_qkv = w("self_qkv", RAD_BF16, { QKV, H });
        y.self_o   = w("self_o", RAD_BF16, { H, H });
        y.self_qn  = w("self_qn", RAD_F32, { hd });
        y.self_kn  = w("self_kn", RAD_F32, { hd });
        y.cross_q  = w("cross_q", RAD_BF16, { CX, H });
        y.cross_k  = w("cross_k", RAD_BF16, { CX, H });
        y.cross_v  = w("cross_v", RAD_BF16, { CX, H });
        y.cross_o  = w("cross_o", RAD_BF16, { H, H });
        y.cross_qn = w("cross_qn", RAD_F32, { hd });
        y.cross_kn = w("cross_kn", RAD_F32, { hd });
        y.ffn_gu   = w("ffn_gateup", RAD_BF16, { 2 * ffn, H });
        y.ffn_dn   = w("ffn_down", RAD_BF16, { H, ffn });
        y.n_self   = w("norm_self", RAD_F32, { H });
        y.n_cross  = w("norm_cross", RAD_F32, { H });
        y.n_ffn    = w("norm_ffn", RAD_F32, { H });
        if (!y.self_qkv || !y.cross_k || !y.ffn_gu || !y.n_ffn) return RAD_E_UNSUPPORTED;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, kv));

        y.ln_self = norm_op(b, 1, dt, T, H, eps, y.n_self, b_x, b_h);
        y.qkv = gemm_plain_op(b, 1, dt, T, QKV, H, y.self_qkv, { b_h }, b_qkv);
        y.qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                        RAD_INT("n_head", heads), RAD_INT("n_head_kv", kv_heads),
                                        RAD_F64("theta", theta), RAD_F64("eps", eps),
                                        RAD_STR("mode", "neox")),
                             RAD_WEIGHTS(y.self_qn, y.self_kn)),
                   { b_qkv }, { b_qkv });
        y.lift = cast_op(b, T, H, dt, dt, b_qkv, b_qd);
        y.kvst = rw(b, RAD_OP(b, "kv_store",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                         RAD_INT("n_head_kv", kv_heads),
                                         RAD_INT("block_size", RAD_KV_BLOCK),
                                         RAD_STR("kv_dtype", kdt)),
                              RAD_NOWEIGHTS),
                   { b_qkv }, {});
        y.attn = rw(b, RAD_OP(b, "attn_paged",
                              RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", hd),
                                         RAD_INT("gqa", heads / kv_heads), RAD_INT("causal", 1),
                                         RAD_INT("window", 0), RAD_INT("n_head", heads),
                                         RAD_INT("block_size", RAD_KV_BLOCK),
                                         RAD_INT("max_seqs", (int)ctx->max_seqs),
                                         RAD_INT("max_ctx", (int)ctx->max_ctx),
                                         RAD_STR("q_dtype", dt), RAD_STR("kv_dtype", kdt)),
                              RAD_NOWEIGHTS),
                   { b_qd }, { b_att });
        y.so = gemm_plain_op(b, 1, dt, T, H, H, y.self_o, { b_att }, b_tmp);
        y.o  = add_op(b, 1, dt, T, H, b_x, b_tmp, b_x);

        y.ln_cross = norm_op(b, 1, dt, T, H, eps, y.n_cross, b_x, b_h);
        y.cq  = gemm_plain_op(b, 1, dt, T, CX, H, y.cross_q, { b_h }, b_cq);
        y.cqn = norm_op(b, 1, dt, T * heads, hd, eps, y.cross_qn, b_cq, b_cq);
        y.cross = rw(b, RAD_OP(b, "attn_cross",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                          RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                          RAD_STR("dtype", dt),
                                          RAD_F64("scale", 1.0 / std::sqrt((double)hd))),
                               RAD_NOWEIGHTS),
                     { b_cq, y.b_k, y.b_v }, { b_att });
        y.co  = gemm_plain_op(b, 1, dt, T, H, H, y.cross_o, { b_att }, b_tmp);
        y.coad = add_op(b, 1, dt, T, H, b_x, b_tmp, b_x);

        y.ln_ffn = norm_op(b, 1, dt, T, H, eps, y.n_ffn, b_x, b_h);
        y.gu = gemm_plain_op(b, 1, dt, T, 2 * ffn, H, y.ffn_gu, { b_h }, b_gu);
        y.glu = act_mul_op(b, 1, dt, "silu", T, ffn, b_gu, b_gu, b_u);
        y.dn  = gemm_plain_op(b, 1, dt, T, H, ffn, y.ffn_dn, { b_u }, b_tmp);
        y.dna = add_op(b, 1, dt, T, H, b_x, b_tmp, b_x);

        const int64_t pool = (int64_t)(enc.regions + 1) * R;
        y.b_k = decl_b(b, nm.f("xk.%d", (int)l), RAD_BF16, { pool, CX }, RAD_BUF_PERSIST);
        y.b_v = decl_b(b, nm.f("xv.%d", (int)l), RAD_BF16, { pool, CX }, RAD_BUF_PERSIST);
        y.xk  = gemm_plain_op(b, 1, dt, R, CX, H, y.cross_k, { enc.b_bridge }, y.b_k);
        y.xkn = norm_op(b, 1, dt, R * heads, hd, eps, y.cross_kn, y.b_k, y.b_k);
        y.xv  = gemm_plain_op(b, 1, dt, R, CX, H, y.cross_v, { enc.b_bridge }, y.b_v);
    }

    op_norm   = norm_op(b, 1, dt, T, H, eps, w_norm, b_x, b_n);
    op_gather = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, LR), RAD_INT("n", H),
                                        RAD_STR("dtype", dt)),
                             RAD_NOWEIGHTS),
                   { b_n }, { b_hout });
    op_logits = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, LR), RAD_INT("n_vocab", vocab),
                                        RAD_INT("n_embd", H), RAD_STR("dtype", dt)),
                             RAD_WEIGHTS(w_embed)),
                   { b_hout }, { b_logits });
    rad_note(b, "cohere-asr decoder: %lld layers of %lld (%lld query heads over %lld of %lld, "
                "ff %lld), cross-attention over %lld rows of %lld, head tied over %lld pieces",
             (long long)depth, (long long)H, (long long)heads, (long long)kv_heads, (long long)hd,
             (long long)ffn, (long long)R, (long long)enc_H, (long long)vocab);
    on = true;
    return RAD_OK;
}

void Decoder::cross_step(RadCtx* c, const Encoder& enc, int64_t Rn, int32_t reg) const {
    const int64_t base = (int64_t)reg * R;
    const RadOperand bridged = brow_slice(enc.b_bridge, base, Rn, enc.dhidden);
    for (const Layer& y : L) {
        RAD_ISSUE_N(c, y.xk, Rn, bridged, RAD_W(y.cross_k),
                    brow_slice(y.b_k, base, Rn, CX));
        RAD_ISSUE_N(c, y.xkn, Rn * heads, brow_slice(y.b_k, base, Rn, CX), RAD_W(y.cross_kn),
                    brow_slice(y.b_k, base, Rn, CX));
        RAD_ISSUE_N(c, y.xv, Rn, bridged, RAD_W(y.cross_v),
                    brow_slice(y.b_v, base, Rn, CX));
    }
}

void Decoder::step(RadCtx* c, const RadBatch* batch, const Encoder& enc) const {
    const int64_t T = batch->n_tok;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    if (!on || !kvb || !kvb->slot_mapping || !kvb->block_table || !kvb->seqused ||
        (batch->n_seq > 0 && !batch->cross_slot)) {
        rad_step_fail(c, "cohereasr: a trunk step without its self-attention cache bounds, or "
                         "without the per-sequence cross-attention identity the program needs");
        return;
    }
    const RadOperand slot  = praw(kvb->slot_mapping, RAD_I32, T);
    const RadOperand table = praw2(kvb->block_table, RAD_I32, batch->n_seq,
                                   kvb->block_table_pitch);
    const RadOperand used  = praw(kvb->seqused, RAD_I32, batch->n_seq);
    const RadOperand cu    = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    const RadOperand pos   = praw(batch->positions, RAD_I32, T);
    const int32_t* const cuk_dev = static_cast<const int32_t*>(rad_buf_ptr(c, enc.b_cuk));

    RAD_ISSUE(c, op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(w_embed), brows(b_x, T));
    for (int64_t l = 0; l < depth; ++l) {
        const Layer& y = L[(size_t)l];
        RAD_ISSUE_N(c, y.ln_self, T, brows(b_x, T), RAD_W(y.n_self), brows(b_h, T));
        RAD_ISSUE_N(c, y.qkv, T, brows(b_h, T), RAD_W(y.self_qkv), brows(b_qkv, T));
        RAD_ISSUE_N(c, y.qkr, T, brows(b_qkv, T), pos, RAD_W(y.self_qn), RAD_W(y.self_kn));
        RAD_ISSUE_N(c, y.lift, T, bcol(b_qkv, 0, H, T), brows(b_qd, T));
        RAD_ISSUE_N(c, y.kvst, T, bcol(b_qkv, H, KV, T), bcol(b_qkv, H + KV, KV, T), slot,
                    kv_cache(kv, (int)l));
        RAD_ISSUE_N(c, y.attn, batch->max_q_len, brows(b_qd, T), kv_cache(kv, (int)l),
                    table, used, RAD_NONE, RAD_NONE, cu, brows(b_att, T));
        RAD_ISSUE_N(c, y.so, T, brows(b_att, T), RAD_W(y.self_o), brows(b_tmp, T));
        RAD_ISSUE_N(c, y.o, T, brows(b_x, T), brows(b_tmp, T), brows(b_x, T));

        RAD_ISSUE_N(c, y.ln_cross, T, brows(b_x, T), RAD_W(y.n_cross), brows(b_h, T));
        RAD_ISSUE_N(c, y.cq, T, brows(b_h, T), RAD_W(y.cross_q), brows(b_cq, T));
        RAD_ISSUE_N(c, y.cqn, T * heads, brows(b_cq, T), RAD_W(y.cross_qn), brows(b_cq, T));
        for (int64_t i = 0; i < batch->n_seq; ++i) {
            const int32_t reg = enc.seq_region(batch, i);
            RAD_ISSUE_N(c, y.cross, T,
                        brows(b_cq, T), RAD_B(y.b_k), RAD_B(y.b_v),
                        praw(batch->cu_seqlens + i, RAD_I32, 2),
                        praw(cuk_dev + 2 * reg, RAD_I32, 2),
                        brows(b_att, T));
        }
        RAD_ISSUE_N(c, y.co, T, brows(b_att, T), RAD_W(y.cross_o), brows(b_tmp, T));
        RAD_ISSUE_N(c, y.coad, T, brows(b_x, T), brows(b_tmp, T), brows(b_x, T));

        RAD_ISSUE_N(c, y.ln_ffn, T, brows(b_x, T), RAD_W(y.n_ffn), brows(b_h, T));
        RAD_ISSUE_N(c, y.gu, T, brows(b_h, T), RAD_W(y.ffn_gu), brows(b_gu, T));
        RAD_ISSUE_N(c, y.glu, T, bcol(b_gu, 0, ffn, T), bcol(b_gu, ffn, ffn, T), brows(b_u, T));
        RAD_ISSUE_N(c, y.dn, T, brows(b_u, T), RAD_W(y.ffn_dn), brows(b_tmp, T));
        RAD_ISSUE_N(c, y.dna, T, brows(b_x, T), brows(b_tmp, T), brows(b_x, T));
    }
    RAD_ISSUE(c, op_norm, brows(b_x, T), RAD_W(w_norm), brows(b_n, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, op_gather, batch->n_out, brows(b_n, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(b_hout, batch->n_out));
        RAD_ISSUE_N(c, op_logits, batch->n_out, brows(b_hout, batch->n_out), RAD_W(w_embed),
                    brows(b_logits, batch->n_out));
    }
}

static Decoder g_dec[MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (slot < 0 || slot >= MAX_SLOTS || ctx->rank != 0) {
        if (ctx->rank != 0) {
            std::fprintf(stderr, "radiance: cohereasr: tensor parallelism is not served\n");
            return RAD_E_UNSUPPORTED;
        }
        return RAD_E_INVAL;
    }
    Encoder& enc = g_enc[slot];
    Decoder& dec = g_dec[slot];
    enc = Encoder{};
    dec = Decoder{};
    Names nm(ctx->scope);
    const int64_t dec_hidden = rad_meta_geti(meta, "decoder_config.hidden_size", 0);
    RAD_ARCH_TRY(enc.declare(b, meta, ctx, nm, dec_hidden));
    RAD_ARCH_TRY(dec.declare(b, meta, ctx, nm, enc));
    if (!enc.on && !dec.on) {
        std::fprintf(stderr, "radiance: cohereasr: the container names neither of the two towers "
                             "this plugin serves\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    Encoder& enc = g_enc[slot];
    Decoder& dec = g_dec[slot];
    if (batch->enc == (int32_t)RAD_MM_AUDIO) {
        const int64_t Rn = batch->enc_n_patch / (enc.merge > 0 ? enc.merge : 1);
        enc.step(c, batch);
        if (dec.on) dec.cross_step(c, enc, Rn, enc.pass_region(batch));
        return;
    }
    dec.step(c, batch, enc);
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    if (Encoder::present(meta)) out->audio_frames = Encoder::frames_for(meta);
    return RAD_OK;
}

static const char* const kLanguages[] = {
    "ar", "<|ar|>", "de", "<|de|>", "el", "<|el|>", "en", "<|en|>", "es", "<|es|>",
    "fr", "<|fr|>", "it", "<|it|>", "ja", "<|ja|>", "ko", "<|ko|>", "nl", "<|nl|>",
    "pl", "<|pl|>", "pt", "<|pt|>", "vi", "<|vi|>", "zh", "<|zh|>",
};

static const RadAudioFormat* audio_format(const RadModelMeta* meta) {
    if (!Encoder::present(meta)) return nullptr;
    static const RadAudioFormat f = {
        (uint32_t)sizeof(RadAudioFormat),
        nullptr, nullptr,
        "{audio}<|pnc|><|verbatim|>{language}",
        "{language}",
        "",
        "",
        kLanguages,
        (uint32_t)(sizeof(kLanguages) / sizeof(kLanguages[0]) / 2),
    };
    (void)meta;
    return &f;
}

}  /* namespace cohereasr_bf16 */

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(cohereasr_bf16, "cohereasrv2", "", "0.1.0",
                "Cohere Transcribe 2: a conformer encoder whose rows a cross-attending decoder "
                "reads; bf16 weights and activations")
RAD_ARCH_PROBE(cohereasr_bf16)
RAD_ARCH_AUDIO_FORMAT(cohereasr_bf16)
