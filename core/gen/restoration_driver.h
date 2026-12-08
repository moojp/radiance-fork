// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "filter.h"
#include "gen.h"
#include "pass.h"
#include "restoration_tiles.h"

#include <deque>
#include <memory>

namespace rad::gen {

/* The most output pixels a restored picture may have. */
inline constexpr int64_t restoration_max_pixels = 16 * 1024 * 1024;

/* A native restoration engine (rad_declare_restoration) served as an image filter: requests in
 * through submit() as the filter's, run one at a time in tiles of RadRestorationDecl::tile_side
 * through the COND, DENOISE and DECODE passes, and out through their FilterTicket. */
class RestorationDriver final : public IPassDriver {
public:
    ~RestorationDriver() override;
    static int64_t device_bytes(const Program&);
    int init(const Program&, int device, RadStream);

    int submit(std::unique_ptr<FilterRequest>, std::string* why);
    /* As an image filter states it: scales 1, 2 and 4, the default 4, no levels. */
    const FilterInfo& info() const { return info_; }
    const RadRestorationDecl& decl() const { return decl_; }
    void shutdown(const char* why, int status) override;
    const RadBatch* next(int step) override;
    const RadBatch* batch_for(int) const override { return &batch_; }
    const std::vector<Readback>& readbacks() const override { return readbacks_; }
    int done() override;
    int64_t queued() const override;
    int64_t running() const override;

private:
    void finish(int status, const char* why = "");
    void publish();

    int device_ = 0;
    RadStream stream_ = nullptr;
    int64_t bytes_ = 0;
    uint16_t* input_ = nullptr;
    uint16_t* output_ = nullptr;
    uint16_t* staged_ = nullptr;

    int geometry_[3]{};
    RadGenBatch tile_{};
    RadBatch batch_{};
    std::vector<Readback> readbacks_;

    RadRestorationDecl decl_{};
    FilterInfo info_;
    mutable std::mutex mutex_;
    std::deque<std::unique_ptr<FilterRequest>> waiting_;
    std::unique_ptr<FilterRequest> request_;
    std::vector<uint8_t> rgb_;
    int factor_ = 1;
    std::unique_ptr<RestorationTiles> tiles_;
    size_t tile_index_ = 0;
    int pass_ = RAD_GEN_PASS_COND;
    bool closed_ = false;
};

} // namespace rad::gen
