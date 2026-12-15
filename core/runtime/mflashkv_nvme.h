/* mflashkv_nvme.h -- GPU-initiated raw NVMe slab transport for TierExec via MFlashKV.
 *
 * Wraps the vendored MFlashKV local-HIP transport so TierExec can stream 4 KiB-aligned KV slabs
 * directly between VRAM staging and a raw NVMe namespace (/dev/mflashkv_target) on TierExec's own
 * AQL stream -- no host bounce buffer, no filesystem/page cache, and zero extra HIP hardware
 * queues (DeviceLink and SlabBatch uploads travel on TierExec::stream_ via rad_memcpy_async).
 *
 * Also provides an in-memory 4 KiB-block test backend (open_memory) so the host-only ctest suite
 * exercises the full NVMe tier state machine, slab coalescing, strided staging and fault handling
 * without a GPU or /dev/mflashkv_target. */
#pragma once
#include "device/device.h"
#include "rad_core.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rad {

class MFlashKVLink {
public:
    static constexpr int64_t kBlockBytes = 4096;
    static constexpr int     kDescRing   = 8;

    struct LocalConfig {
        std::string device_path = "/dev/mflashkv_target";
        int         gpu = 0;
        uint32_t    index = 0;
        uint32_t    qid = 1;
        uint64_t    first_block = 0;
        uint64_t    block_count = 0;   /* 0 = rest of namespace from first_block */
        uint32_t    chunk_blocks = 32; /* 128 KiB PRP-list chunks (32 x 4 KiB) */
        uint64_t    timeout_ns = 30ULL * 1000000000ULL;
    };

    struct SlabReq {
        void*    address = nullptr;    /* 4 KiB-aligned VRAM (or host-backend) buffer */
        uint64_t first_block = 0;      /* relative to this link's first_block */
        uint32_t block_count = 0;
    };

    struct Stats {
        uint64_t reads = 0;
        uint64_t writes = 0;
        uint64_t read_blocks = 0;
        uint64_t write_blocks = 0;
        uint64_t errors = 0;
    };

    MFlashKVLink();
    ~MFlashKVLink();
    MFlashKVLink(const MFlashKVLink&) = delete;
    MFlashKVLink& operator=(const MFlashKVLink&) = delete;

    /* Read-only MFLASHKV_LOCAL_QUERY ioctl (does not claim the QID). Returns total 4 KiB blocks
     * available on the namespace, or an error if the target device/QID cannot be queried. */
    static int query_capacity_blocks(const std::string& device_path, uint32_t index, uint32_t qid,
                                     uint64_t* blocks_out, uint32_t* depth_out = nullptr);

    /* Claim the local NVMe QID, map doorbells/SQ/CQ/staging into GPU address space, upload
     * DeviceLink on `stream`, and allocate the descriptor ring for up to `max_reqs` requests per
     * slab launch. */
    int  open_local(const LocalConfig& cfg, int64_t max_reqs, RadStream stream);

    /* Pure in-memory 4 KiB-block transport for host-only tests (and fault injection). */
    int  open_memory(uint64_t block_count, uint32_t chunk_blocks = 32,
                     std::shared_ptr<std::vector<uint8_t>> backing = nullptr);

    void close(RadStream stream = nullptr);

    bool     enabled() const { return mode_ != Mode::None; }
    bool     is_local() const { return mode_ == Mode::Local; }
    uint64_t block_count() const { return block_count_; }
    uint32_t chunk_blocks() const { return chunk_blocks_; }
    uint32_t queue_depth() const { return queue_depth_; }
    uint32_t qid() const { return qid_; }
    const Stats& stats() const { return stats_; }

    /* Test-only fault injection (memory mode): fail the next `n` enqueue/check calls. */
    void set_inject_fail(bool fail) { inject_fail_ = fail; }

    /* Enqueue a batch of SlabReqs asynchronously on `stream`. */
    int  enqueue_slabs(const SlabReq* reqs, int64_t count, bool is_write, RadStream stream);

    /* Non-blocking check of any descriptor ring slots whose stream event has completed.
     * Returns RAD_OK or RAD_E_IO if an NVMe completion reported an error/timeout. */
    int  check_completed();

    /* Synchronise `stream` and verify all in-flight descriptor ring slots. */
    int  wait_and_check(RadStream stream);

private:
    enum class Mode : uint8_t { None = 0, Local = 1, Memory = 2 };

    struct Impl;
    std::unique_ptr<Impl> impl_;

    Mode     mode_ = Mode::None;
    int      gpu_ = 0;
    uint32_t qid_ = 0;
    uint32_t queue_depth_ = 0;
    uint32_t chunk_blocks_ = 32;
    uint64_t block_count_ = 0;
    int64_t  max_reqs_ = 0;
    bool     inject_fail_ = false;
    Stats    stats_{};

    /* Memory-mode backing store. */
    std::shared_ptr<std::vector<uint8_t>> mem_;
};

}  /* namespace rad */
