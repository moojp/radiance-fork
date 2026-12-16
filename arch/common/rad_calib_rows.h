/* rad_calib_rows.h -- the device side of the calibration row sample: a tap copies the rows its
 * reservoir keeps (rad_row_reservoir.h, which also says what RADIANCE_CALIB_ROWS does and what the
 * file holds) from the activation buffer to the host. */
#pragma once

#include "rad_arch.h"
#include "rad_row_reservoir.h"

#include <map>
#include <mutex>
#include <utility>

namespace rad::arch {

/* The device side of one tap: copies the picked rows of the tap's input to the host, waiting for
 * the copy, then into their slots. Cheap to hold when off. */
struct CalibRows {
    RowReservoir res;
    bool failed = false;

    bool on() const { return calib_rows_cap() > 0 && !failed; }

    /* Rows [first, first + n) of a bf16 buffer whose rows are `pitch` elements apart, k wide. */
    void offer_bf16(RadCtx* c, rad_buf a, int64_t first, int64_t n, int64_t k, int64_t pitch) {
        if (!on() || n <= 0 || !a) return;
        const uint8_t* base = static_cast<const uint8_t*>(rad_buf_ptr(c, a));
        if (!base) { fail(rad_rank(c), "the activation buffer has no address"); return; }
        offer_bf16_at(rad_stream(c), rad_slot(c), rad_rank(c), base, first, n, k, pitch);
    }

    /* The same from an address: `stream` orders the copy, (`slot`, `rank`) name the staging. */
    void offer_bf16_at(RadStream stream, int slot, int rank, const uint8_t* base, int64_t first,
                       int64_t n, int64_t k, int64_t pitch) {
        if (!on() || n <= 0) return;
        if (!start(k, RAD_ROWS_BF16)) return;
        std::vector<RowReservoir::Pick> picks;
        res.plan(n, &picks);
        const int64_t rb = res.row_bytes();
        for (size_t at = 0; at < picks.size() && !failed;) {
            const size_t end = std::min(picks.size(), at + chunk_rows(rb));
            uint8_t* stage = staging(slot, rank, (int64_t)(end - at) * rb);
            if (!stage) { fail(rank, "no pinned staging"); return; }
            for (size_t i = at; i < end;) {        /* one copy per run of consecutive rows */
                size_t j = i + 1;
                while (j < end && picks[j].row == picks[j - 1].row + 1) ++j;
                if (rad_memcpy_2d_async(stage + (i - at) * (size_t)rb, rb,
                                        base + (size_t)((first + picks[i].row) * pitch * 2),
                                        pitch * 2, rb, (int64_t)(j - i), stream) < 0) {
                    fail(rank, "copying rows back failed");
                    return;
                }
                i = j;
            }
            if (rad_stream_sync(stream) < 0) { fail(rank, "waiting for the rows failed"); return; }
            for (size_t i = at; i < end; ++i) {
                uint8_t* d = res.slot(picks[i].slot);
                if (!d) { fail(rank, "the host cannot hold the reservoir"); return; }
                std::memcpy(d, stage + (i - at) * (size_t)rb, (size_t)rb);
            }
            at = end;
        }
    }

    /* The first `n` rows of an int8 input's codes `q` [n, k] and f32 scales `s` [n, k / group],
     * stored as the f32 values q * s (what the input's Gram sums). */
    void offer_i8(RadCtx* c, rad_buf q, rad_buf s, int64_t n, int64_t k, int64_t group) {
        if (!on() || n <= 0 || !q || !s) return;
        const int8_t* qb = static_cast<const int8_t*>(rad_buf_ptr(c, q));
        const uint8_t* sb = static_cast<const uint8_t*>(rad_buf_ptr(c, s));
        if (!qb || !sb) { fail(rad_rank(c), "the activation buffers have no address"); return; }
        offer_i8_at(rad_stream(c), rad_slot(c), rad_rank(c), qb, sb, n, k, group);
    }

    void offer_i8_at(RadStream stream, int slot, int rank, const int8_t* qb, const uint8_t* sb,
                     int64_t n, int64_t k, int64_t group) {
        if (!on() || n <= 0 || group <= 0) return;
        if (!start(k, RAD_ROWS_F32)) return;
        const int64_t ng = (k + group - 1) / group;
        const int64_t qrow = k, srow = ng * 4;
        std::vector<RowReservoir::Pick> picks;
        res.plan(n, &picks);
        for (size_t at = 0; at < picks.size() && !failed;) {
            const size_t end = std::min(picks.size(), at + chunk_rows(qrow + srow));
            const size_t cnt = end - at;
            uint8_t* stage = staging(slot, rank, (int64_t)cnt * (qrow + srow));
            if (!stage) { fail(rank, "no pinned staging"); return; }
            uint8_t* sq = stage;
            uint8_t* ss = stage + cnt * (size_t)qrow;
            for (size_t i = at; i < end;) {
                size_t j = i + 1;
                while (j < end && picks[j].row == picks[j - 1].row + 1) ++j;
                const int64_t r = picks[i].row, h = (int64_t)(j - i);
                if (rad_memcpy_2d_async(sq + (i - at) * (size_t)qrow, qrow, qb + r * qrow, qrow,
                                        qrow, h, stream) < 0 ||
                    rad_memcpy_2d_async(ss + (i - at) * (size_t)srow, srow, sb + r * srow, srow,
                                        srow, h, stream) < 0) {
                    fail(rank, "copying rows back failed");
                    return;
                }
                i = j;
            }
            if (rad_stream_sync(stream) < 0) { fail(rank, "waiting for the rows failed"); return; }
            for (size_t i = at; i < end; ++i) {
                float* d = reinterpret_cast<float*>(res.slot(picks[i].slot));
                if (!d) { fail(rank, "the host cannot hold the reservoir"); return; }
                const int8_t* cq = reinterpret_cast<const int8_t*>(sq + (i - at) * (size_t)qrow);
                const uint8_t* cs = ss + (i - at) * (size_t)srow;
                for (int64_t x = 0; x < k; ++x) {
                    float sc;
                    std::memcpy(&sc, cs + (x / group) * 4, 4);
                    d[x] = (float)cq[x] * sc;
                }
            }
            at = end;
        }
    }

    /* The file, when the tap saw any row. */
    bool write(const char* dir, const char* what, int rank, uint32_t domain) const {
        if (!on() || !res.ready() || res.seen() <= 0) return true;
        return res.write(dir, what, rank, domain);
    }

private:
    static constexpr int64_t kStageBytes = 64LL << 20;

    bool start(int64_t k, uint32_t dtype) {
        if (res.ready()) return true;
        if (k <= 0) { failed = true; return false; }
        res.init(k, calib_rows_cap(), dtype, calib_rows_seed());
        return true;
    }
    static size_t chunk_rows(int64_t row_bytes) {
        return (size_t)std::max<int64_t>(1, kStageBytes / std::max<int64_t>(1, row_bytes));
    }
    void fail(int rank, const char* why) {
        failed = true;
        std::fprintf(stderr, "radiance: calibration rows (rank %d): %s; the row sample stops\n",
                     rank, why);
    }

    /* A pinned buffer of at least `bytes` for this rank, held for the process lifetime. */
    static uint8_t* staging(int slot, int rank, int64_t bytes) {
        static std::mutex mu;
        static std::map<std::pair<int, int>, std::pair<void*, int64_t>> per_rank;
        std::lock_guard<std::mutex> lk(mu);
        std::pair<void*, int64_t>& s = per_rank[{ slot, rank }];
        if (s.second >= bytes) return static_cast<uint8_t*>(s.first);
        if (s.first) rad_dev_free(s.first, RAD_MEM_HOST_PINNED);
        s.first = rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED);
        s.second = s.first ? bytes : 0;
        return static_cast<uint8_t*>(s.first);
    }
};

}  /* namespace rad::arch */
