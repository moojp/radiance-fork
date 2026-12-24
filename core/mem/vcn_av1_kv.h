/* vcn_av1_kv.h -- Hardware VCN 5.0 (av1_vulkan) NV12 all-intra KV cache compression/decompression
 * for Radiance --prefix-cache-save. Pure in-memory libavcodec/libavutil (zero temp files/subprocesses).
 *
 * Env-gated (default OFF):
 *   RADIANCE_PREFIX_VCN_QP=N  (1..255, recommended 144 for ~3.1x @ 0% CU; 0 = disabled)
 */
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(RAD_HAVE_FFMPEG)
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixfmt.h>
}
#endif

namespace rad {

inline int vcn_kv_qp_env() {
    const char* e = std::getenv("RADIANCE_PREFIX_VCN_QP");
    if (!e || !e[0]) return 0;
    const int q = std::atoi(e);
    return (q >= 1 && q <= 255) ? q : 0;
}

/* Encode n_frames of Y-only [H, W] uint8 planes via R9700 VCN 5.0 av1_vulkan (NV12, all-intra -g 1, CQP).
 * Output format: sequence of [u32 pkt_size][pkt_bytes] packets. Returns true on success. */
inline bool vcn_av1_encode_nv12(const uint8_t* y_frames, int n_frames, int W, int H, int qp,
                                std::vector<uint8_t>* out_stream) {
#if !defined(RAD_HAVE_FFMPEG)
    (void)y_frames; (void)n_frames; (void)W; (void)H; (void)qp; (void)out_stream;
    return false;
#else
    if (!y_frames || !out_stream || n_frames <= 0 || W <= 0 || H <= 0) return false;
    out_stream->clear();

    const AVCodec* enc = avcodec_find_encoder_by_name("av1_vulkan");
    if (!enc) return false;

    AVBufferRef* hw_dev = nullptr;
    if (av_hwdevice_ctx_create(&hw_dev, AV_HWDEVICE_TYPE_VULKAN, "0", nullptr, 0) < 0) {
        return false;
    }

    AVBufferRef* hw_frames_ref = av_hwframe_ctx_alloc(hw_dev);
    if (!hw_frames_ref) {
        av_buffer_unref(&hw_dev);
        return false;
    }
    auto* fctx = reinterpret_cast<AVHWFramesContext*>(hw_frames_ref->data);
    fctx->format = AV_PIX_FMT_VULKAN;
    fctx->sw_format = AV_PIX_FMT_NV12;
    fctx->width = W;
    fctx->height = H;
    fctx->initial_pool_size = 8;
    if (av_hwframe_ctx_init(hw_frames_ref) < 0) {
        av_buffer_unref(&hw_frames_ref);
        av_buffer_unref(&hw_dev);
        return false;
    }

    AVCodecContext* ctx = avcodec_alloc_context3(enc);
    if (!ctx) {
        av_buffer_unref(&hw_frames_ref);
        av_buffer_unref(&hw_dev);
        return false;
    }
    ctx->width = W;
    ctx->height = H;
    ctx->time_base = AVRational{ 1, 30 };
    ctx->framerate = AVRational{ 30, 1 };
    ctx->pix_fmt = AV_PIX_FMT_VULKAN;
    ctx->gop_size = 1;
    ctx->max_b_frames = 0;
    ctx->hw_frames_ctx = av_buffer_ref(hw_frames_ref);
    (void)av_opt_set(ctx->priv_data, "rc_mode", "cqp", 0);
    (void)av_opt_set_int(ctx->priv_data, "qp", qp, 0);

    bool ok = false;
    AVFrame* sw_frame = nullptr;
    AVFrame* hw_frame = nullptr;
    AVPacket* pkt = nullptr;

    auto drain = [&]() -> bool {
        while (true) {
            const int r = avcodec_receive_packet(ctx, pkt);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return true;
            if (r < 0) return false;
            const uint32_t sz = (uint32_t)pkt->size;
            const size_t pos = out_stream->size();
            out_stream->resize(pos + 4 + sz);
            std::memcpy(out_stream->data() + pos, &sz, 4);
            std::memcpy(out_stream->data() + pos + 4, pkt->data, sz);
            av_packet_unref(pkt);
        }
    };

    if (avcodec_open2(ctx, enc, nullptr) >= 0) {
        sw_frame = av_frame_alloc();
        hw_frame = av_frame_alloc();
        pkt = av_packet_alloc();
        if (sw_frame && hw_frame && pkt) {
            sw_frame->format = AV_PIX_FMT_NV12;
            sw_frame->width = W;
            sw_frame->height = H;
            if (av_frame_get_buffer(sw_frame, 32) >= 0) {
                /* Neutral chroma plane (128) written once and reused for every frame. */
                for (int r = 0; r < H / 2; ++r) {
                    std::memset(sw_frame->data[1] + (size_t)r * sw_frame->linesize[1], 128, (size_t)W);
                }
                ok = true;
                for (int f = 0; f < n_frames; ++f) {
                    const uint8_t* src_y = y_frames + (size_t)f * (size_t)H * (size_t)W;
                    for (int r = 0; r < H; ++r) {
                        std::memcpy(sw_frame->data[0] + (size_t)r * sw_frame->linesize[0],
                                    src_y + (size_t)r * (size_t)W, (size_t)W);
                    }
                    av_frame_unref(hw_frame);
                    if (av_hwframe_get_buffer(hw_frames_ref, hw_frame, 0) < 0 ||
                        av_hwframe_transfer_data(hw_frame, sw_frame, 0) < 0) {
                        ok = false;
                        break;
                    }
                    hw_frame->pts = f;
                    if (avcodec_send_frame(ctx, hw_frame) < 0 || !drain()) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (avcodec_send_frame(ctx, nullptr) < 0 || !drain()) ok = false;
                }
            }
        }
    }

    av_packet_free(&pkt);
    av_frame_free(&hw_frame);
    av_frame_free(&sw_frame);
    avcodec_free_context(&ctx);
    av_buffer_unref(&hw_frames_ref);
    av_buffer_unref(&hw_dev);
    return ok && !out_stream->empty();
#endif
}

/* Decode length-prefixed AV1 packets into n_frames of Y-only [H, W] uint8 planes using multi-threaded
 * libdav1d (fast, zero Vulkan readback stall, works on any host). */
inline bool vcn_av1_decode_nv12(const uint8_t* stream, size_t stream_len, int n_frames, int W, int H,
                                std::vector<uint8_t>* out_y) {
#if !defined(RAD_HAVE_FFMPEG)
    (void)stream; (void)stream_len; (void)n_frames; (void)W; (void)H; (void)out_y;
    return false;
#else
    if (!stream || stream_len < 4 || !out_y || n_frames <= 0 || W <= 0 || H <= 0) return false;
    const AVCodec* dec = avcodec_find_decoder_by_name("libdav1d");
    if (!dec) dec = avcodec_find_decoder(AV_CODEC_ID_AV1);
    if (!dec) return false;

    AVCodecContext* ctx = avcodec_alloc_context3(dec);
    if (!ctx) return false;
    ctx->thread_count = 0; /* auto-detect CPU threads for maximum decode speed */
    if (avcodec_open2(ctx, dec, nullptr) < 0) {
        avcodec_free_context(&ctx);
        return false;
    }

    out_y->assign((size_t)n_frames * (size_t)H * (size_t)W, 128);
    AVFrame* frame = av_frame_alloc();
    AVPacket* pkt = av_packet_alloc();
    int got_frames = 0;
    bool ok = (frame && pkt);

    auto drain = [&]() -> bool {
        while (true) {
            const int r = avcodec_receive_frame(ctx, frame);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return true;
            if (r < 0) return false;
            if (got_frames < n_frames && frame->width == W && frame->height == H) {
                uint8_t* dst = out_y->data() + (size_t)got_frames * (size_t)H * (size_t)W;
                for (int row = 0; row < H; ++row) {
                    std::memcpy(dst + (size_t)row * (size_t)W,
                                frame->data[0] + (size_t)row * frame->linesize[0], (size_t)W);
                }
            }
            ++got_frames;
            av_frame_unref(frame);
        }
    };

    size_t pos = 0;
    while (ok && pos + 4 <= stream_len) {
        uint32_t sz = 0;
        std::memcpy(&sz, stream + pos, 4);
        pos += 4;
        if (sz == 0 || pos + sz > stream_len) { ok = false; break; }
        av_packet_unref(pkt);
        if (av_new_packet(pkt, (int)sz) < 0) { ok = false; break; }
        std::memcpy(pkt->data, stream + pos, sz);
        pos += sz;
        if (avcodec_send_packet(ctx, pkt) < 0 || !drain()) { ok = false; break; }
    }
    if (ok) {
        if (avcodec_send_packet(ctx, nullptr) < 0 || !drain()) ok = false;
    }

    av_packet_free(&pkt);
    av_frame_free(&frame);
    avcodec_free_context(&ctx);
    return ok && got_frames == n_frames;
#endif
}

}  /* namespace rad */
