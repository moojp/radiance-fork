// SPDX-License-Identifier: Apache-2.0
#include "restoration_driver.h"

#include "device/device.h"
#include "mm/imaging.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <new>

namespace rad::gen {
namespace {

constexpr int64_t channels = 3;

int64_t tile_bytes(const RadRestorationDecl& d) {
    return channels * d.tile_side * d.tile_side * sizeof(uint16_t);
}

} // namespace

RestorationDriver::~RestorationDriver() {
    if (staged_) {
        rad_dev_set(device_);
        rad_dev_free(staged_, RAD_MEM_DEVICE);
    }
    if (input_) rad_dev_free(input_, RAD_MEM_HOST_PINNED);
    if (output_) rad_dev_free(output_, RAD_MEM_HOST_PINNED);
}

int64_t RestorationDriver::device_bytes(const Program& prog) {
    return tile_bytes(prog.restoration) + 2 * sizeof(int32_t);
}

int RestorationDriver::init(const Program& prog, int device, RadStream stream) {
    decl_ = prog.restoration;
    device_ = device;
    stream_ = stream;
    bytes_ = tile_bytes(decl_);
    const auto bytes = device_bytes(prog);
    input_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    output_ = static_cast<uint16_t*>(rad_dev_alloc(bytes_, RAD_MEM_HOST_PINNED));
    const int status = rad_dev_set(device_);
    if (status < 0) return status;
    staged_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE));
    if (!input_ || !output_ || !staged_) return RAD_E_NOMEM;

    const int side = decl_.tile_side;
    info_.name = "restoration";
    info_.scale = 4;
    info_.scales = (1u << 1) | (1u << 2) | (1u << 4);
    info_.tile = side;
    info_.input = RAD_FILTER_INPUT_PRESCALED;
    info_.blend = RAD_FILTER_BLEND_HANN;
    info_.overlap = 25;
    info_.max_pixels = restoration_max_pixels;
    geometry_[1] = geometry_[2] = side;
    const int32_t rows = (side / decl_.latent_scale) * (side / decl_.latent_scale);
    const auto* cu_device = reinterpret_cast<int32_t*>(staged_ + bytes_ / sizeof(uint16_t));
    tile_.n_px = 1;
    tile_.px = staged_;
    tile_.px_h = geometry_;
    tile_.px_cu = cu_device;
    tile_.img_cu = cu_device;
    tile_.dec_width = tile_.dec_height = side;
    batch_.gen_b = &tile_;
    batch_.n_tok = rows;
    batch_.n_seq = 1;
    batch_.cu_seqlens = cu_device;
    batch_.n_plugin_words = 1;
    return RAD_OK;
}

int RestorationDriver::submit(std::unique_ptr<FilterRequest> r, std::string* why) {
    if (!r || !r->ticket) return RAD_E_INVAL;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const mm::FrameRGBA& p = r->picture;
    if (p.w <= 0 || p.h <= 0 || p.rgba.size() != size_t(p.w) * p.h * 4)
        return no("the picture is empty or not decoded");
    const int32_t scale = r->scale ? r->scale : info_.scale;
    if (!info_.serves(scale)) return no("scale " + std::to_string(r->scale) + " is not one this model serves (1, 2, 4)");
    if (r->level >= 0) return no("this model has no strength levels");
    if (!(r->outscale >= 0.0) || !std::isfinite(r->outscale) || r->outscale > 16.0)
        return no("outscale must be in (0, 16], or 0 for the scale itself");
    if (r->width < 0 || r->height < 0 || (r->width == 0) != (r->height == 0))
        return no("the output size must name both sides");
    int32_t ow = 0, oh = 0;
    filter_out_size(*r, scale, &ow, &oh);
    if (int64_t(p.w) * p.h * scale * scale > restoration_max_pixels ||
        int64_t(ow) * oh > restoration_max_pixels)
        return no("the result would be past " + std::to_string(restoration_max_pixels) + " pixels");
    FilterTicket& t = *r->ticket;
    t.tiles = int64_t(RestorationTiles::count(p.w, p.h, scale, decl_.tile_side));
    t.t_submit_ns = int64_t(rad_mono_ns());
    t.progress(0, t.tiles);
    std::lock_guard lock(mutex_);
    if (closed_) {
        if (why) *why = "the restoration engine stopped";
        return RAD_E_STATE;
    }
    waiting_.push_back(std::move(r));
    return RAD_OK;
}

int64_t RestorationDriver::queued() const {
    std::lock_guard lock(mutex_);
    return closed_ ? 0 : int64_t(waiting_.size());
}

int64_t RestorationDriver::running() const {
    std::lock_guard lock(mutex_);
    return !closed_ && request_;
}

void RestorationDriver::finish(int status, const char* why) {
    request_->ticket->t_done_ns = int64_t(rad_mono_ns());
    request_->ticket->finish(status, why);
    tiles_.reset();
    request_.reset();
    rgb_ = {};
    tile_index_ = 0;
    pass_ = RAD_GEN_PASS_COND;
    readbacks_.clear();
}

void RestorationDriver::shutdown(const char* why, int status) {
    std::lock_guard lock(mutex_);
    closed_ = true;
    const auto* reason = why ? why : "the restoration engine stopped";
    if (request_) request_->ticket->finish(status, reason);
    for (auto& r : waiting_) r->ticket->finish(status, reason);
    waiting_.clear();
}

const RadBatch* RestorationDriver::next(int step) {
    std::lock_guard lock(mutex_);
    if (closed_) return nullptr;
    while (!request_ && !waiting_.empty()) {
        request_ = std::move(waiting_.front());
        waiting_.pop_front();
        if (request_->ticket->cancel.load()) finish(RAD_E_CANCELLED, "the restoration was cancelled");
    }
    if (!request_) return nullptr;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return nullptr;
    }
    try {
        if (!tiles_) {
            const mm::FrameRGBA& p = request_->picture;
            factor_ = request_->scale ? request_->scale : info_.scale;
            rgb_.resize(size_t(p.w) * p.h * channels);
            for (size_t i = 0, n = size_t(p.w) * p.h; i < n; ++i)
                std::copy_n(&p.rgba[4 * i], channels, &rgb_[channels * i]);
            tiles_ = std::make_unique<RestorationTiles>(p.w, p.h, factor_, decl_.tile_side);
            request_->ticket->t_start_ns = int64_t(rad_mono_ns());
        }
        if (pass_ == RAD_GEN_PASS_COND) {
            const auto pixels = tiles_->prepare(rgb_, tile_index_);
            std::transform(pixels.begin(), pixels.end(), input_,
                           [](float v) { return rad_f32_to_bf16(2 * v - 1); });
            auto* cu = reinterpret_cast<int32_t*>(input_ + bytes_ / sizeof(uint16_t));
            cu[0] = 0;
            cu[1] = batch_.n_tok;
            fatal_ = rad_memcpy_async(staged_, input_, bytes_ + 2 * sizeof(int32_t), stream_);
            if (fatal_ < 0) return nullptr;
        }
        if (pass_ == RAD_GEN_PASS_DECODE)
            readbacks_.push_back({decl_.output, bytes_, output_});
        batch_.step = step;
        batch_.gen = pass_;
        batch_.plugin_words_h = &factor_;
        return &batch_;
    } catch (const std::bad_alloc&) {
        finish(RAD_E_NOMEM, "restoration workspace allocation failed");
        return nullptr;
    }
}

/* The stitched tiles, with the picture's alpha resized alike, at the request's size. */
void RestorationDriver::publish() {
    const mm::FrameRGBA& in = request_->picture;
    mm::FrameRGBA up;
    up.w = tiles_->width();
    up.h = tiles_->height();
    const auto merged = std::move(*tiles_).finish();
    up.rgba.resize(size_t(up.w) * up.h * 4);
    for (size_t i = 0, n = size_t(up.w) * up.h; i < n; ++i) {
        for (int c = 0; c < channels; ++c)
            up.rgba[4 * i + c] = static_cast<uint8_t>(
                std::nearbyint(255 * std::clamp(merged[channels * i + c], 0.0f, 1.0f)));
        up.rgba[4 * i + 3] = 255;
    }
    bool alpha = false;
    for (size_t i = 3; i < in.rgba.size() && !alpha; i += 4) alpha = in.rgba[i] != 255;
    if (alpha) {
        mm::FrameRGBA alpha;
        mm::resize_lanczos_rgba(in, up.w, up.h, &alpha);
        for (size_t i = 3; i < up.rgba.size(); i += 4) up.rgba[i] = alpha.rgba[i];
    }
    int32_t ow = 0, oh = 0;
    filter_out_size(*request_, factor_, &ow, &oh);
    if (ow != up.w || oh != up.h) {
        mm::FrameRGBA resized;
        mm::resize_lanczos_rgba(up, ow, oh, &resized);
        up = std::move(resized);
    }
    request_->ticket->set_picture(std::move(up));
    finish(RAD_OK);
}

int RestorationDriver::done() {
    std::lock_guard lock(mutex_);
    if (closed_ || !request_) return RAD_OK;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return RAD_OK;
    }
    if (pass_ == RAD_GEN_PASS_COND) {
        pass_ = RAD_GEN_PASS_DENOISE;
    } else if (pass_ == RAD_GEN_PASS_DENOISE) {
        pass_ = RAD_GEN_PASS_DECODE;
    } else {
        try {
            std::vector<float> pixels(static_cast<size_t>(bytes_) / sizeof(uint16_t));
            std::transform(output_, output_ + pixels.size(), pixels.begin(), [](uint16_t v) {
                return std::clamp(rad_bf16_to_f32(v) * 0.5f + 0.5f, 0.0f, 1.0f);
            });
            tiles_->blend(pixels);
            ++tile_index_;
            request_->ticket->progress(int64_t(tile_index_), int64_t(tiles_->tile_count()));
            if (tile_index_ == tiles_->tile_count()) publish();
            else pass_ = RAD_GEN_PASS_COND;
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "restoration output allocation failed");
        }
        readbacks_.clear();
    }
    return RAD_OK;
}

} // namespace rad::gen
