/* mflashkv_nvme.cpp -- GPU-initiated local NVMe slab transport for TierExec via MFlashKV. */
#include "runtime/mflashkv_nvme.h"
#include "rad_internal.h"

#include "mflashkv/batch.hpp"
#include "mflashkv/local_uapi.h"
#include "mflashkv/target_uapi.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef RAD_HAVE_HIP
#include "mflashkv/hip_link.hpp"
#include <hip/hip_runtime.h>
extern "C" int rad_mflashkv_launch_slab(const void* d_batch, int is_write, int fua, void* stream);
#endif

namespace rad {

#ifdef RAD_HAVE_HIP
struct MFlashKVLink::Impl {
    struct Mapping {
        void*    host = nullptr;
        uint32_t bytes = 0;
        bool     registered = false;
    };

    struct DescSlot {
        mflashkv::SlabRequest* h_reqs = nullptr;
        mflashkv::SlabBatch*   h_batch = nullptr;
        mflashkv::IoStatus*    h_status = nullptr;
        mflashkv::SlabRequest* d_reqs = nullptr;
        mflashkv::SlabBatch*   d_batch = nullptr;
        mflashkv::IoStatus*    d_status = nullptr;
        RadEvent               done_ev = nullptr;
        bool                   in_use = false;
    };

    uint8_t* map_local_region(off_t offset, uint32_t bytes, unsigned int flags, int* err_out) {
        void* host = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, target_fd, offset);
        if (host == MAP_FAILED) {
            RAD_ERR("mflashkv: mmap(offset=0x%llx, bytes=%u) failed: %s",
                    (unsigned long long)offset, bytes, std::strerror(errno));
            *err_out = RAD_E_IO;
            return nullptr;
        }
        mappings.push_back({host, bytes, false});
        hipError_t reg = hipHostRegister(host, bytes, hipHostRegisterMapped | flags);
        if (reg != hipSuccess && (flags & hipHostRegisterIoMemory)) {
            /* Target configured with shadow_db=1 backs the doorbell page in host DRAM rather than
             * PCIe MMIO BAR; clear the stale HIP error and register as standard mapped host memory. */
            (void)hipGetLastError();
            reg = hipHostRegister(host, bytes, hipHostRegisterMapped);
        }
        if (reg != hipSuccess) {
            RAD_ERR("mflashkv: hipHostRegister(bytes=%u) failed: %s", bytes, hipGetErrorString(reg));
            *err_out = RAD_E_DEVICE;
            return nullptr;
        }
        mappings.back().registered = true;
        void* dev = nullptr;
        const hipError_t gp = hipHostGetDevicePointer(&dev, host, 0);
        if (gp != hipSuccess || !dev) {
            RAD_ERR("mflashkv: hipHostGetDevicePointer failed: %s", hipGetErrorString(gp));
            *err_out = RAD_E_DEVICE;
            return nullptr;
        }
        return static_cast<uint8_t*>(dev);
    }

    static int verify_slot_status(const DescSlot& slot, MFlashKVLink::Stats* st) {
        const mflashkv::IoStatus& s = *slot.h_status;
        if (s.code != mflashkv::IoCode::Success) {
            RAD_WARN("mflashkv: NVMe slab batch failed (code=%u sct=%u sc=%u)",
                     (unsigned)s.code, (unsigned)s.nvme_sct, (unsigned)s.nvme_sc);
            if (st) ++st->errors;
            return RAD_E_IO;
        }
        return RAD_OK;
    }

    int                      target_fd = -1;
    uint32_t                 buffer_kind = 0;
    uint64_t                 hbm_sq_addr = 0;
    mflashkv::hip::DeviceLink* d_link = nullptr;
    std::vector<Mapping>     mappings;
    DescSlot                 ring[kDescRing]{};
    int                      ring_next = 0;
    bool                     ring_err = false;
};
#else
struct MFlashKVLink::Impl {};
#endif

MFlashKVLink::MFlashKVLink() = default;

MFlashKVLink::~MFlashKVLink() {
    close(nullptr);
}

int MFlashKVLink::query_capacity_blocks(const std::string& device_path, uint32_t index,
                                        uint32_t qid, uint64_t* blocks_out, uint32_t* depth_out) {
    if (blocks_out) *blocks_out = 0;
    if (depth_out) *depth_out = 0;
    if (device_path.empty() || qid == 0 || qid > MFLASHKV_QPS) return RAD_E_INVAL;

    const int fd = ::open(device_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        RAD_ERR("mflashkv: open(%s) failed: %s (check device path and CAP_SYS_RAWIO)",
                device_path.c_str(), std::strerror(errno));
        return (errno == ENOENT) ? RAD_E_NOTFOUND : RAD_E_IO;
    }

    mflashkv_local_claim claim{};
    claim.target.index = index;
    claim.target.qid = qid;
    const int rc = ::ioctl(fd, MFLASHKV_LOCAL_QUERY, &claim);
    const int err = errno;
    ::close(fd);
    if (rc != 0) {
        RAD_ERR("mflashkv: MFLASHKV_LOCAL_QUERY(%s, index=%u, qid=%u) failed: %s",
                device_path.c_str(), index, qid, std::strerror(err));
        return RAD_E_IO;
    }

    const mflashkv_endpoint& e = claim.target.endpoint;
    if (e.abi != MFLASHKV_ABI || !e.nsid ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        e.ns_blocks == 0) {
        RAD_ERR("mflashkv: unsupported endpoint geometry on %s (abi=%u nsid=%u lba=%u depth=%u)",
                device_path.c_str(), e.abi, e.nsid, e.lba_bytes, e.depth);
        return RAD_E_UNSUPPORTED;
    }
    const uint64_t total_blocks = e.ns_blocks / (uint64_t)(kBlockBytes / e.lba_bytes);
    if (blocks_out) *blocks_out = total_blocks;
    if (depth_out) *depth_out = e.depth;
    return RAD_OK;
}

int MFlashKVLink::open_local(const LocalConfig& cfg, int64_t max_reqs, RadStream stream) {
    close(stream);
#ifndef RAD_HAVE_HIP
    (void)cfg; (void)max_reqs; (void)stream;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed))
        RAD_WARN("MFlashKVLink::open_local: built without HIP; raw NVMe KV tier is unsupported");
    return RAD_E_UNSUPPORTED;
#else
    if (cfg.device_path.empty() || cfg.gpu < 0 || cfg.qid == 0 || cfg.qid > MFLASHKV_QPS ||
        cfg.chunk_blocks == 0 || cfg.timeout_ns == 0 || max_reqs <= 0 || !stream)
        return RAD_E_INVAL;

    RAD_TRY(rad_dev_set(cfg.gpu));
    if (hipSetDevice(cfg.gpu) != hipSuccess) return RAD_E_DEVICE;

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, cfg.gpu) != hipSuccess || !prop.canMapHostMemory) {
        RAD_ERR("mflashkv: GPU %d does not support mapped host memory", cfg.gpu);
        return RAD_E_UNSUPPORTED;
    }
    int wall_khz = 0;
    if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, cfg.gpu) != hipSuccess ||
        wall_khz <= 0) {
        RAD_ERR("mflashkv: GPU %d has no readable wall clock rate", cfg.gpu);
        return RAD_E_UNSUPPORTED;
    }
    const uint64_t wall_clock_hz = (uint64_t)wall_khz * 1000ULL;

    impl_ = std::make_unique<Impl>();
    impl_->mappings.reserve(3);
    gpu_ = cfg.gpu;
    mode_ = Mode::Local;

    impl_->target_fd = ::open(cfg.device_path.c_str(), O_RDWR | O_CLOEXEC);
    if (impl_->target_fd < 0) {
        RAD_ERR("mflashkv: open(%s) failed: %s", cfg.device_path.c_str(), std::strerror(errno));
        const int rc = (errno == ENOENT) ? RAD_E_NOTFOUND : RAD_E_IO;
        close(stream);
        return rc;
    }

    mflashkv_local_claim claim{};
    claim.target.index = cfg.index;
    claim.target.qid = cfg.qid;
    if (::ioctl(impl_->target_fd, MFLASHKV_LOCAL_QUERY, &claim) != 0) {
        RAD_ERR("mflashkv: MFLASHKV_LOCAL_QUERY failed: %s", std::strerror(errno));
        close(stream);
        return RAD_E_IO;
    }

    const mflashkv_endpoint& qe = claim.target.endpoint;
    if (qe.abi != MFLASHKV_ABI || !qe.qid || qe.qid > MFLASHKV_QPS || !qe.nsid ||
        !mflashkv::hip::valid_queue_depth(qe.depth) || qe.buffer_slots != qe.depth ||
        qe.buffer_kind > MFLASHKV_BUFFER_HBM ||
        (qe.lba_bytes != 512 && qe.lba_bytes != 1024 && qe.lba_bytes != 2048 && qe.lba_bytes != 4096)) {
        RAD_ERR("mflashkv: invalid endpoint geometry (abi=%u qid=%u depth=%u lba=%u)",
                qe.abi, qe.qid, qe.depth, qe.lba_bytes);
        close(stream);
        return RAD_E_UNSUPPORTED;
    }
    const uint64_t total_blocks = qe.ns_blocks / (uint64_t)(kBlockBytes / qe.lba_bytes);
    if (cfg.first_block >= total_blocks || cfg.block_count > total_blocks - cfg.first_block) {
        RAD_ERR("mflashkv: requested LBA window [%llu, +%llu) exceeds namespace (%llu blocks)",
                (unsigned long long)cfg.first_block, (unsigned long long)cfg.block_count,
                (unsigned long long)total_blocks);
        close(stream);
        return RAD_E_INVAL;
    }
    const uint64_t win_blocks = cfg.block_count ? cfg.block_count : (total_blocks - cfg.first_block);

    auto initial = std::make_unique<mflashkv::hip::DeviceLink>();
    initial->transport = mflashkv::hip::LinkTransport::Local;
    initial->timeout_ns = cfg.timeout_ns;
    initial->wall_clock_hz = wall_clock_hz;
    initial->remote.nvme = { cfg.index, qe.nsid, qe.qid, qe.lba_bytes, qe.ns_blocks,
                             qe.depth, qe.buffer_slots, cfg.first_block, win_blocks };
    initial->remote.memory.buffer_kind = qe.buffer_kind;

    if (qe.buffer_kind == MFLASHKV_BUFFER_HBM) {
        hipUUID uuid{};
        if (hipDeviceGetUuid(&uuid, cfg.gpu) != hipSuccess ||
            std::memcmp(uuid.bytes, claim.ipc.gpu_uuid, sizeof(uuid.bytes)) != 0) {
            RAD_ERR("mflashkv: HBM target GPU UUID mismatch on GPU %d", cfg.gpu);
            close(stream);
            return RAD_E_UNSUPPORTED;
        }
    }

    if (::ioctl(impl_->target_fd, MFLASHKV_LOCAL_CLAIM, &claim) != 0) {
        RAD_ERR("mflashkv: MFLASHKV_LOCAL_CLAIM(index=%u, qid=%u) failed: %s",
                cfg.index, cfg.qid, std::strerror(errno));
        close(stream);
        return RAD_E_IO;
    }

    const mflashkv_endpoint& e = claim.target.endpoint;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1))) {
            RAD_ERR("mflashkv: invalid DMA slot address at slot %u", i);
            close(stream);
            return RAD_E_IO;
        }
        initial->remote.memory.data_dma[i] = e.data_dma[i];
    }

    int map_err = RAD_OK;
    uint8_t* db = impl_->map_local_region(MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes,
                                          hipHostRegisterIoMemory, &map_err);
    if (!db) { close(stream); return map_err; }
    initial->remote.memory.sqdb = { (uintptr_t)(db + e.sqdb.addr), 0, sizeof(uint32_t) };
    initial->remote.memory.cqdb = { (uintptr_t)(db + e.cqdb.addr), 0, sizeof(uint32_t) };

    const uint32_t sq_bytes = e.depth * (uint32_t)sizeof(mflashkv::nvme::Command);
    const uint32_t cq_bytes = e.depth * (uint32_t)sizeof(mflashkv::nvme::Completion);
    const uint32_t pool_bytes = e.depth * (uint32_t)kBlockBytes;
    size_t cq_offset = sq_bytes;
    uint8_t *queues = nullptr, *pool = nullptr;
    impl_->buffer_kind = e.buffer_kind;
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        hipIpcMemHandle_t handle{};
        std::memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        void* ptr = nullptr;
        if (hipIpcOpenMemHandle(&ptr, handle, hipIpcMemLazyEnablePeerAccess) != hipSuccess || !ptr) {
            RAD_ERR("mflashkv: hipIpcOpenMemHandle failed");
            close(stream);
            return RAD_E_DEVICE;
        }
        queues = static_cast<uint8_t*>(ptr);
        cq_offset = MFLASHKV_SQ_BYTES;
        pool = queues + MFLASHKV_QUEUE_BYTES;
        impl_->hbm_sq_addr = (uint64_t)(uintptr_t)queues;
    } else {
        queues = impl_->map_local_region(MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes, 0, &map_err);
        if (!queues) { close(stream); return map_err; }
        pool = impl_->map_local_region(MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes, 0, &map_err);
        if (!pool) { close(stream); return map_err; }
    }
    initial->remote.memory.sq   = { (uintptr_t)queues, 0, sq_bytes };
    initial->remote.memory.cq   = { (uintptr_t)(queues + cq_offset), 0, cq_bytes };
    initial->remote.memory.data = { (uintptr_t)pool, 0, pool_bytes };

    /* Upload DeviceLink on TierExec's AQL stream so we never instantiate HIP's default stream. */
    void* d_link_raw = rad_dev_alloc((int64_t)sizeof(mflashkv::hip::DeviceLink), RAD_MEM_DEVICE);
    if (!d_link_raw) { close(stream); return RAD_E_NOMEM; }
    impl_->d_link = static_cast<mflashkv::hip::DeviceLink*>(d_link_raw);

    void* h_stage = rad_dev_alloc((int64_t)sizeof(mflashkv::hip::DeviceLink), RAD_MEM_HOST_PINNED);
    if (!h_stage) { close(stream); return RAD_E_NOMEM; }
    std::memcpy(h_stage, initial.get(), sizeof(mflashkv::hip::DeviceLink));
    int st = rad_memcpy_async(impl_->d_link, h_stage, (int64_t)sizeof(mflashkv::hip::DeviceLink), stream);
    if (st == RAD_OK) st = rad_stream_sync(stream);
    rad_dev_free(h_stage, RAD_MEM_HOST_PINNED);
    if (st != RAD_OK) { close(stream); return st; }

    /* Allocate the descriptor ring for pipelined SlabBatch submissions. */
    const int64_t reqs_bytes = max_reqs * (int64_t)sizeof(mflashkv::SlabRequest);
    const int64_t stat_bytes = (int64_t)sizeof(mflashkv::IoStatus);
    const int64_t bat_bytes  = (int64_t)sizeof(mflashkv::SlabBatch);
    for (int i = 0; i < kDescRing; ++i) {
        auto& sl = impl_->ring[i];
        void* hr     = rad_dev_alloc(reqs_bytes, RAD_MEM_HOST_PINNED);
        void* hb     = rad_dev_alloc(bat_bytes,  RAD_MEM_HOST_PINNED);
        void* hs     = rad_dev_alloc(stat_bytes, RAD_MEM_HOST_PINNED);
        void* dr     = rad_dev_alloc(reqs_bytes, RAD_MEM_DEVICE);
        void* db_ptr = rad_dev_alloc(bat_bytes,  RAD_MEM_DEVICE);
        void* ds     = rad_dev_alloc(stat_bytes, RAD_MEM_DEVICE);
        if (!hr || !hb || !hs || !dr || !db_ptr || !ds ||
            rad_event_create(&sl.done_ev) != RAD_OK) {
            if (hr)     rad_dev_free(hr,     RAD_MEM_HOST_PINNED);
            if (hb)     rad_dev_free(hb,     RAD_MEM_HOST_PINNED);
            if (hs)     rad_dev_free(hs,     RAD_MEM_HOST_PINNED);
            if (dr)     rad_dev_free(dr,     RAD_MEM_DEVICE);
            if (db_ptr) rad_dev_free(db_ptr, RAD_MEM_DEVICE);
            if (ds)     rad_dev_free(ds,     RAD_MEM_DEVICE);
            close(stream);
            return RAD_E_NOMEM;
        }
        sl.h_reqs   = static_cast<mflashkv::SlabRequest*>(hr);
        sl.h_batch  = static_cast<mflashkv::SlabBatch*>(hb);
        sl.h_status = static_cast<mflashkv::IoStatus*>(hs);
        sl.d_reqs   = static_cast<mflashkv::SlabRequest*>(dr);
        sl.d_batch  = static_cast<mflashkv::SlabBatch*>(db_ptr);
        sl.d_status = static_cast<mflashkv::IoStatus*>(ds);
    }

    qid_ = e.qid;
    queue_depth_ = e.depth;
    chunk_blocks_ = std::min<uint32_t>(cfg.chunk_blocks, e.depth);
    block_count_ = win_blocks;
    max_reqs_ = max_reqs;
    stats_ = {};
    return RAD_OK;
#endif
}

int MFlashKVLink::open_memory(uint64_t block_count, uint32_t chunk_blocks,
                              std::shared_ptr<std::vector<uint8_t>> backing) {
    close(nullptr);
    if (block_count == 0 || chunk_blocks == 0) return RAD_E_INVAL;
    const uint64_t need_bytes = block_count * (uint64_t)kBlockBytes;
    if (backing) {
        if (backing->size() < need_bytes) backing->resize((size_t)need_bytes, 0);
        mem_ = std::move(backing);
    } else {
        mem_ = std::make_shared<std::vector<uint8_t>>((size_t)need_bytes, 0);
    }
    mode_ = Mode::Memory;
    qid_ = 1;
    queue_depth_ = 256;
    chunk_blocks_ = chunk_blocks;
    block_count_ = block_count;
    max_reqs_ = 1 << 20;
    inject_fail_ = false;
    stats_ = {};
    return RAD_OK;
}

void MFlashKVLink::close(RadStream stream) {
#ifdef RAD_HAVE_HIP
    if (mode_ == Mode::Local && impl_) {
        (void)rad_dev_set(gpu_);
        if (stream) (void)rad_stream_sync(stream);
        for (int i = 0; i < kDescRing; ++i) {
            auto& sl = impl_->ring[i];
            if (sl.done_ev) {
                if (!stream && sl.in_use) (void)rad_event_sync(sl.done_ev);
                rad_event_destroy(sl.done_ev);
                sl.done_ev = nullptr;
            }
            if (sl.h_reqs)   { rad_dev_free(sl.h_reqs,   RAD_MEM_HOST_PINNED); sl.h_reqs = nullptr; }
            if (sl.h_batch)  { rad_dev_free(sl.h_batch,  RAD_MEM_HOST_PINNED); sl.h_batch = nullptr; }
            if (sl.h_status) { rad_dev_free(sl.h_status, RAD_MEM_HOST_PINNED); sl.h_status = nullptr; }
            if (sl.d_reqs)   { rad_dev_free(sl.d_reqs,   RAD_MEM_DEVICE);      sl.d_reqs = nullptr; }
            if (sl.d_batch)  { rad_dev_free(sl.d_batch,  RAD_MEM_DEVICE);      sl.d_batch = nullptr; }
            if (sl.d_status) { rad_dev_free(sl.d_status, RAD_MEM_DEVICE);      sl.d_status = nullptr; }
            sl.in_use = false;
        }
        if (impl_->d_link) {
            rad_dev_free(impl_->d_link, RAD_MEM_DEVICE);
            impl_->d_link = nullptr;
        }
        while (!impl_->mappings.empty()) {
            auto& m = impl_->mappings.back();
            if (m.registered) {
                (void)hipHostUnregister(m.host);
                m.registered = false;
            }
            if (m.host) (void)::munmap(m.host, m.bytes);
            impl_->mappings.pop_back();
        }
        if (impl_->buffer_kind == MFLASHKV_BUFFER_HBM && impl_->hbm_sq_addr) {
            (void)hipIpcCloseMemHandle(reinterpret_cast<void*>(impl_->hbm_sq_addr));
            impl_->hbm_sq_addr = 0;
        }
        if (impl_->target_fd >= 0) {
            (void)::close(impl_->target_fd);
            impl_->target_fd = -1;
        }
    }
#else
    (void)stream;
#endif
    impl_.reset();
    mem_.reset();
    mode_ = Mode::None;
    qid_ = 0;
    queue_depth_ = 0;
    block_count_ = 0;
    max_reqs_ = 0;
    inject_fail_ = false;
}

int MFlashKVLink::enqueue_slabs(const SlabReq* reqs, int64_t count, bool is_write,
                                RadStream stream) {
    if (!enabled() || !reqs || count <= 0) return RAD_OK;
    if (inject_fail_) {
        ++stats_.errors;
        return RAD_E_IO;
    }
    for (int64_t i = 0; i < count; ++i) {
        const SlabReq& r = reqs[i];
        if (!r.address || ((uintptr_t)r.address % (uintptr_t)kBlockBytes) != 0 ||
            r.block_count == 0 || r.first_block >= block_count_ ||
            r.block_count > block_count_ - r.first_block) {
            RAD_ERR("mflashkv: invalid slab request (addr=%p first=%llu count=%u cap=%llu)",
                    r.address, (unsigned long long)r.first_block, r.block_count,
                    (unsigned long long)block_count_);
            return RAD_E_INVAL;
        }
    }

    if (mode_ == Mode::Memory) {
        uint8_t* base = mem_->data();
        for (int64_t i = 0; i < count; ++i) {
            const SlabReq& r = reqs[i];
            const int64_t bytes = (int64_t)r.block_count * kBlockBytes;
            uint8_t* nv = base + r.first_block * (uint64_t)kBlockBytes;
            const int st = is_write ? rad_memcpy_async(nv, r.address, bytes, stream)
                                    : rad_memcpy_async(r.address, nv, bytes, stream);
            if (st != RAD_OK) return st;
            if (is_write) { ++stats_.writes; stats_.write_blocks += r.block_count; }
            else          { ++stats_.reads;  stats_.read_blocks  += r.block_count; }
        }
        return RAD_OK;
    }

#ifdef RAD_HAVE_HIP
    if (mode_ == Mode::Local && impl_) {
        /* Split into chunks of max_reqs_ if a caller passes a larger vector. */
        for (int64_t off = 0; off < count; off += max_reqs_) {
            const int64_t n = std::min<int64_t>(max_reqs_, count - off);
            const int si = impl_->ring_next;
            impl_->ring_next = (impl_->ring_next + 1) % kDescRing;
            auto& sl = impl_->ring[si];

            if (sl.in_use) {
                const int ws = rad_event_sync(sl.done_ev);
                sl.in_use = false;
                if (ws != RAD_OK) return ws;
                const int vs = Impl::verify_slot_status(sl, &stats_);
                if (vs != RAD_OK) {
                    impl_->ring_err = true;
                    return vs;
                }
            }

            for (int64_t i = 0; i < n; ++i) {
                const SlabReq& r = reqs[off + i];
                sl.h_reqs[i].first_block = r.first_block;
                sl.h_reqs[i].block_count = r.block_count;
                sl.h_reqs[i].reserved    = 0;
                sl.h_reqs[i].address     = static_cast<uint8_t*>(r.address);
                if (is_write) { ++stats_.writes; stats_.write_blocks += r.block_count; }
                else          { ++stats_.reads;  stats_.read_blocks  += r.block_count; }
            }
            sl.h_batch->link         = impl_->d_link;
            sl.h_batch->items        = sl.d_reqs;
            sl.h_batch->count        = (uint32_t)n;
            sl.h_batch->chunk_blocks = chunk_blocks_;
            sl.h_batch->result       = sl.d_status;

            RAD_TRY(rad_memcpy_async(sl.d_reqs, sl.h_reqs,
                                     n * (int64_t)sizeof(mflashkv::SlabRequest), stream));
            RAD_TRY(rad_memcpy_async(sl.d_batch, sl.h_batch,
                                     (int64_t)sizeof(mflashkv::SlabBatch), stream));
            if (rad_mflashkv_launch_slab(sl.d_batch, is_write ? 1 : 0, /*fua=*/0, stream) != 0) {
                RAD_ERR("mflashkv: rad_mflashkv_launch_slab failed");
                return RAD_E_DEVICE;
            }
            RAD_TRY(rad_memcpy_async(sl.h_status, sl.d_status,
                                     (int64_t)sizeof(mflashkv::IoStatus), stream));
            RAD_TRY(rad_event_record(sl.done_ev, stream));
            sl.in_use = true;
        }
        return RAD_OK;
    }
#endif
    static std::atomic<bool> warned_mode{false};
    if (!warned_mode.exchange(true, std::memory_order_relaxed))
        RAD_WARN("MFlashKVLink::enqueue_slabs: unsupported link mode %d", (int)mode_);
    return RAD_E_UNSUPPORTED;
}

int MFlashKVLink::check_completed() {
    if (!enabled()) return RAD_OK;
    if (mode_ == Mode::Memory) return RAD_OK;
#ifdef RAD_HAVE_HIP
    if (mode_ == Mode::Local && impl_) {
        int rc = impl_->ring_err ? RAD_E_IO : RAD_OK;
        impl_->ring_err = false;
        for (int i = 0; i < kDescRing; ++i) {
            auto& sl = impl_->ring[i];
            if (!sl.in_use) continue;
            const int q = rad_event_query(sl.done_ev);
            if (q == 0) continue;
            sl.in_use = false;
            if (q < 0) {
                if (rc == RAD_OK) rc = q;
            } else {
                const int vs = Impl::verify_slot_status(sl, &stats_);
                if (vs != RAD_OK && rc == RAD_OK) rc = vs;
            }
        }
        return rc;
    }
#endif
    return RAD_OK;
}

int MFlashKVLink::wait_and_check(RadStream stream) {
    if (!enabled()) return RAD_OK;
    if (stream) RAD_TRY(rad_stream_sync(stream));
    return check_completed();
}

}  /* namespace rad */
