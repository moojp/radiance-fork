#pragma once
// Device-side local NVMe transport and multi-page slab streaming engine for AMD RDNA2/RDNA3/RDNA4.
#include "lanes.hpp"
#include "mflashkv/hip_link.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace mflashkv::hip::detail {
inline constexpr uint32_t kLocalSubmitThreads = 256; // 8 wave32s per link on submit
inline constexpr uint32_t kLocalReadWarps = 16;      // 16 wave32s per link on finish / slab
inline constexpr uint32_t kFinishThreads = 32 * kLocalReadWarps;
inline constexpr uint32_t kMaxSlabWindow = 256;

// System-scope cache coherency helpers for RDNA2 (gfx103x), RDNA3 (gfx11xx), and RDNA4 (gfx12xx).
// An RDNA WGP contains two CUs with private L0 vector caches, so every wave participating in
// staging reads/writes executes a system-scope acquire/release fence around workgroup barriers.
__device__ __forceinline__ void acquire_system_fence() {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

__device__ __forceinline__ void release_system_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
}

// System-scope NVMe doorbell store (works for both PCIe MMIO BAR and shadow_db=1 host DRAM).
__device__ __forceinline__ void nvme_doorbell(uint64_t addr, uint32_t value) {
    auto* ptr = reinterpret_cast<uint32_t*>(addr);
    __hip_atomic_store(ptr, value, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
}

// System-scope acquire load of the upper 64-bit word (sq_head, sq_id, cid, status) of a 16-byte NVMe CQE.
__device__ __forceinline__ uint64_t acquire_cqe_word(const nvme::Completion* cqe) {
    const auto* word = reinterpret_cast<const uint64_t*>(cqe) + 1;
    return __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint8_t* slot_address(const DeviceLink* q, uint32_t slot) {
    return reinterpret_cast<uint8_t*>(q->remote.memory.data.addr) + static_cast<size_t>(slot) * kBlockBytes;
}

__device__ __forceinline__ nvme::Command block_command(const DeviceLink* q, Operation op, uint32_t slot,
                                                       uint64_t block) {
    const auto& nv = q->remote.nvme;
    nvme::Command cmd{};
    nvme::fill_rw(cmd, op == Operation::Write ? nvme::kWrite : nvme::kRead,
                  nvme::advance_cid(q->state.nvme.next_cid, slot), nv.nsid, q->remote.memory.data_dma[slot],
                  nv.first_block + block, kBlockBytes / nv.lba_bytes);
    return cmd;
}

// Coalesced 32-lane (1 wave32) copy of a single 4 KiB page.
// Application buffers may start at any byte address.
__device__ __forceinline__ void copy_page_warp(uint32_t lane, uint8_t* dst, const uint8_t* src) {
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        constexpr uint32_t nvec = kBlockBytes / sizeof(uint4); // 256 x 16B = 4096B
        for (uint32_t i = lane; i < nvec; i += 32u)
            d4[i] = s4[i];
    } else {
        for (uint32_t i = lane; i < kBlockBytes; i += 32u)
            dst[i] = src[i];
    }
}

// Full-workgroup local NVMe wave submission (works for any blockDim.x multiple of 32).
__device__ inline bool post_local(DeviceLink* q, Operation op, const IoRequest* req, uint32_t n,
                                  IoStatus* results, uint32_t tail, uint32_t& s_bad) {
    const auto& nv = q->remote.nvme;
    if (!threadIdx.x)
        s_bad = 0;
    __syncthreads();

    bool bad = false;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        bad |= req[i].block_id >= nv.block_count;
    if (bad)
        atomicOr(&s_bad, 1u);
    __syncthreads();

    if (s_bad || q->state.fault)
        return false;

    if (op == Operation::Write) {
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t num_warps = blockDim.x >> 5;
        for (uint32_t i = warp; i < n; i += num_warps)
            copy_page_warp(lane, slot_address(q, i), req[i].address);
    }

    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t pos = nvme::ring_advance(q->state.nvme.sq_tail, i, nv.depth);
        sq[pos] = block_command(q, op, i, req[i].block_id);
        results[i] = {IoCode::Pending, 0, 0, 0};
    }

    // Flush all staging-slot and SQ writes from every CU in the WGP before ringing sqdb.
    release_system_fence();
    __syncthreads();
    if (!threadIdx.x)
        nvme_doorbell(q->remote.memory.sqdb.addr, tail);
    return true;
}

__device__ inline bool submit_local_wave(DeviceLink* q, Operation op, const IoRequest* items, uint32_t n,
                                         IoStatus* results, uint32_t& s_bad) {
    auto& state = q->state.nvme;
    const uint32_t tail = nvme::ring_advance(state.sq_tail, n, q->remote.nvme.depth);
    if (!post_local(q, op, items, n, results, tail, s_bad))
        return false;
    if (!threadIdx.x) {
        const uint16_t cid = state.next_cid;
        state.next_cid = nvme::advance_cid(cid, n);
        state.sq_tail = tail;
        q->state.submit = {n, cid, op, now_ns(q->wall_clock_hz) + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
    }
    __syncthreads();
    return true;
}

enum class LocalWaveResult { Success, NvmeError, TransportError };

// Shared state for unified-barrier finish_local (at most ~16.5 KiB LDS even at DEPTH=2048).
struct LocalFinishShared {
    uint32_t seen[(kQueueDepth + 31) / 32];
    union {
        uint64_t snapshot[kQueueDepth];    // Fused read CQ snapshot
        uint32_t ready_slots[kQueueDepth]; // Pipelined read confirmed slot indices
    };
    uint32_t completed;
    uint32_t errors;
    uint32_t abort;
    uint32_t ready_count;
    uint32_t bad;
};

// Consume the valid prefix of CQ entries using lanes 0..31 (one RDNA wave32).
template <class Load, class OnSuccess>
__device__ inline bool consume_cq_wave32(DeviceLink* q, const SubmitState& wave, uint32_t* seen,
                                         IoStatus* results, uint32_t& completed, uint32_t& errors,
                                         Load load, OnSuccess on_success) {
    const uint32_t lane = threadIdx.x & 31u;
    auto& state = q->state.nvme;
    const uint32_t depth = q->remote.nvme.depth;
    const uint32_t head = state.cq_head;
    const uint32_t phase = state.cq_phase;
    const uint32_t span = wave.count - completed;
    uint32_t advance = 0;

    for (uint32_t round = 0; round < span; round += 32u) {
        const uint32_t pos = round + lane;
        uint64_t cqe = 0;
        if (pos < span)
            cqe = load(pos);
        const uint32_t status = static_cast<uint32_t>(cqe >> 48);
        const bool valid_phase =
            pos < span && (status & 1u) == (phase ^ ((head + pos >= depth) ? 1u : 0u));
        const uint32_t live = static_cast<uint32_t>(__ballot(valid_phase));
        const uint32_t prefix = (~live) ? static_cast<uint32_t>(__ffs(~live) - 1) : 32u;
        const bool take = lane < prefix;
        const uint32_t slot = nvme::cid_slot(static_cast<uint16_t>(cqe >> 32), wave.base_cid);
        bool bad = take && (static_cast<uint16_t>(cqe >> 16) != q->remote.nvme.qid ||
                            static_cast<uint16_t>(cqe) >= depth || slot >= wave.count);
        if (take && !bad) {
            const uint32_t bit = 1u << (slot & 31u);
            bad = (atomicOr(&seen[slot >> 5], bit) & bit) != 0;
        }
        if (static_cast<uint32_t>(__ballot(bad)) != 0)
            return false;

        const bool err = take && ((status >> 1) != 0);
        if (err)
            results[slot] = {IoCode::NvmeError, static_cast<uint8_t>((status >> 9) & 7u),
                             static_cast<uint8_t>(status >> 1), 0};
        const bool ok = take && ((status >> 1) == 0);
        on_success(slot, ok);

        const uint32_t err_mask = static_cast<uint32_t>(__ballot(err));
        if (!lane)
            errors += __popc(err_mask);
        advance += prefix;
        if (prefix < 32u)
            break;
    }

    if (!lane) {
        completed += advance;
        state.cq_head = nvme::ring_advance(head, advance, depth);
        state.cq_phase = phase ^ ((head + advance >= depth) ? 1u : 0u);
    }
    return true;
}

template <bool Pipelined>
__device__ inline LocalWaveResult finish_local(DeviceLink* q, const SubmitState& wave,
                                               const IoRequest* req, IoStatus* results,
                                               LocalFinishShared& sh) {
    const bool read = (wave.op == Operation::Read);
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    const uint32_t depth = q->remote.nvme.depth;
    const uint32_t seen_words = (wave.count + 31u) / 32u;

    for (uint32_t i = threadIdx.x; i < seen_words; i += blockDim.x)
        sh.seen[i] = 0;
    if (!threadIdx.x) {
        sh.completed = 0;
        sh.errors = 0;
        sh.abort = 0;
        sh.ready_count = 0;
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    while (sh.completed < wave.count && !sh.abort) {
        if constexpr (!Pipelined) {
            if (read) {
                // Fused read: take a CQ snapshot on wave 0, copy all still-pending staging slots
                // across all 16 warps, then validate and publish results from the snapshot.
                if (threadIdx.x < 32u) {
                    const bool timed_out =
                        !lane && (now_ns(q->wall_clock_hz) > wave.deadline_ns);
                    if (static_cast<uint32_t>(__ballot(timed_out)) != 0) {
                        if (!lane)
                            sh.abort = 1;
                    } else {
                        const uint32_t head = q->state.nvme.cq_head;
                        const uint32_t span = wave.count - sh.completed;
                        if (!lane) {
                            ++q->statistics.cq_reads;
                            q->statistics.data_reads += span;
                        }
                        for (uint32_t i = lane; i < span; i += 32u)
                            sh.snapshot[i] = acquire_cqe_word(cq + nvme::ring_advance(head, i, depth));
                    }
                }
                __syncthreads();
                if (sh.abort)
                    return LocalWaveResult::TransportError;

                // Every CU in the WGP invalidates L0/L1/L2 before reading SSD-DMA'd staging slots.
                acquire_system_fence();
                const bool skip_completed = (sh.completed != 0);
                for (uint32_t slot = warp; slot < wave.count; slot += kLocalReadWarps) {
                    if (skip_completed && (sh.seen[slot >> 5] & (1u << (slot & 31u))))
                        continue;
                    copy_page_warp(lane, req[slot].address, slot_address(q, slot));
                }
                __syncthreads();

                if (threadIdx.x < 32u) {
                    auto load = [&](uint32_t pos) { return sh.snapshot[pos]; };
                    auto complete = [&](uint32_t slot, bool ok) {
                        if (ok)
                            results[slot] = {IoCode::Success, 0, 0, 0};
                    };
                    if (!consume_cq_wave32(q, wave, sh.seen, results, sh.completed, sh.errors, load,
                                           complete)) {
                        if (!lane)
                            sh.abort = 1;
                    }
                }
                __syncthreads();
                if (sh.abort)
                    return LocalWaveResult::TransportError;
                continue;
            }
        }

        // Pipelined read or Write: poll CQ directly with system-scope acquire loads on wave 0.
        if (threadIdx.x < 32u) {
            const bool timed_out = !lane && (now_ns(q->wall_clock_hz) > wave.deadline_ns);
            if (static_cast<uint32_t>(__ballot(timed_out)) != 0) {
                if (!lane)
                    sh.abort = 1;
            } else {
                const uint32_t head = q->state.nvme.cq_head;
                uint32_t ready_count = 0;
                if (!lane) {
                    ++q->statistics.cq_reads;
                    sh.ready_count = 0;
                }
                auto load = [&](uint32_t pos) {
                    return acquire_cqe_word(cq + nvme::ring_advance(head, pos, depth));
                };
                auto complete = [&](uint32_t slot, bool ok) {
                    if (Pipelined && read) {
                        const uint32_t ready_mask = static_cast<uint32_t>(__ballot(ok));
                        if (ready_mask) {
                            if (ok) {
                                const uint32_t idx =
                                    ready_count +
                                    static_cast<uint32_t>(__popc(ready_mask & ((1u << lane) - 1u)));
                                sh.ready_slots[idx] = slot;
                            }
                            ready_count += static_cast<uint32_t>(__popc(ready_mask));
                        }
                    } else if (ok) {
                        results[slot] = {IoCode::Success, 0, 0, 0};
                    }
                };
                if (!consume_cq_wave32(q, wave, sh.seen, results, sh.completed, sh.errors, load, complete)) {
                    if (!lane)
                        sh.abort = 1;
                } else if (Pipelined && read && !lane) {
                    sh.ready_count = ready_count;
                }
            }
        }
        __syncthreads();
        if (sh.abort)
            return LocalWaveResult::TransportError;

        if (Pipelined && read && sh.ready_count > 0) {
            acquire_system_fence();
            const uint32_t count = sh.ready_count;
            for (uint32_t i = warp; i < count; i += kLocalReadWarps) {
                const uint32_t slot = sh.ready_slots[i];
                copy_page_warp(lane, req[slot].address, slot_address(q, slot));
            }
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
                results[sh.ready_slots[i]] = {IoCode::Success, 0, 0, 0};
            if (!threadIdx.x)
                q->statistics.data_reads += count;
            __syncthreads();
        }
    }

    if (!threadIdx.x) {
        nvme_doorbell(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    __syncthreads();
    return sh.errors ? LocalWaveResult::NvmeError : LocalWaveResult::Success;
}

// --- Sliding-Window Multi-Page PRP-List Slab Streaming Engine ---

struct SlabSlotMeta {
    uint8_t* gpu_addr;
    uint64_t first_block;
    uint32_t num_blocks;
    uint16_t cid;
    uint8_t in_flight;
    uint8_t pad;
};

__device__ inline void copy_slab_chunk(uint8_t* dst, const uint8_t* src, size_t bytes) {
    if (((uintptr_t(dst) | uintptr_t(src) | bytes) & (alignof(uint4) - 1)) == 0) {
        const size_t nvec = bytes / sizeof(uint4);
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
            d4[i] = s4[i];
    } else {
        for (size_t i = threadIdx.x; i < bytes; i += blockDim.x)
            dst[i] = src[i];
    }
}

__device__ inline void run_local_slab(const SlabBatch& b, Operation op, bool fua) {
    __shared__ SlabSlotMeta slots[kMaxSlabWindow];
    __shared__ uint16_t active_list[kMaxSlabWindow];
    __shared__ uint32_t s_chunk_blocks, s_window, s_list_cnt, s_in_flight, s_abort;
    __shared__ uint32_t s_status_code, s_status_sct, s_status_sc;

    auto set_status = [&](IoCode code, uint8_t sct = 0, uint8_t sc = 0) {
        s_status_code = static_cast<uint32_t>(code);
        s_status_sct = sct;
        s_status_sc = sc;
    };
    auto get_status = [&]() -> IoStatus {
        return {static_cast<IoCode>(s_status_code), static_cast<uint8_t>(s_status_sct),
                static_cast<uint8_t>(s_status_sc), 0};
    };

    auto* q = static_cast<DeviceLink*>(b.link);
    const auto& nv = q->remote.nvme;
    const bool is_write = (op == Operation::Write);
    const uint32_t lbas_per_block = kBlockBytes / nv.lba_bytes;

    if (!threadIdx.x) {
        s_abort = 0;
        s_in_flight = 0;
        s_list_cnt = 0;
        set_status(IoCode::Success);

        if (q->transport != LinkTransport::Local || q->state.fault || !nv.depth || !nv.lba_bytes) {
            s_abort = 1;
            set_status(IoCode::TransportError);
        } else {
            // Default 16 blocks = 64 KiB per NVMe command; cap at 128 blocks (512 KiB, MDTS=7).
            uint32_t k = b.chunk_blocks ? b.chunk_blocks : 16u;
            if (k > 128u)
                k = 128u;
            if (k > nv.depth / 2u)
                k = nv.depth / 2u;
            if (!k)
                k = 1u;
            uint32_t w = (k >= 3u) ? (nv.depth / (k + 1u)) : (nv.depth / k);
            if (w >= nv.depth)
                w = nv.depth - 1u;
            if (w > kMaxSlabWindow)
                w = kMaxSlabWindow;
            if (!w) {
                k = 1u;
                w = umin(nv.depth - 1u, kMaxSlabWindow);
            }
            s_chunk_blocks = k;
            s_window = w;
            for (uint32_t i = 0; i < w; ++i)
                slots[i].in_flight = 0;
            // Validate all slab requests upfront.
            for (uint32_t r = 0; r < b.count; ++r) {
                const auto& req = b.items[r];
                if (req.first_block > nv.block_count ||
                    req.block_count > nv.block_count - req.first_block) {
                    s_abort = 1;
                    set_status(IoCode::NotCompleted);
                    break;
                }
            }
        }
    }
    __syncthreads();

    if (s_abort) {
        if (!threadIdx.x && b.result)
            *b.result = get_status();
        return;
    }

    const uint32_t K = s_chunk_blocks;
    const uint32_t W = s_window;

    // Populate per-window-slot PRP list pages in the tail of the staging pool (slots W*K .. W*K + W - 1).
    if (K >= 3u) {
        const uint32_t prp_entries = K - 1u;
        const uint32_t total_entries = W * prp_entries;
        for (uint32_t idx = threadIdx.x; idx < total_entries; idx += blockDim.x) {
            const uint32_t w = idx / prp_entries;
            const uint32_t p = idx % prp_entries;
            auto* prp_list = reinterpret_cast<uint64_t*>(slot_address(q, W * K + w));
            prp_list[p] = q->remote.memory.data_dma[w * K + 1u + p];
        }
        release_system_fence();
        __syncthreads();
    }

    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);

    // Cursor state owned exclusively by thread 0.
    uint32_t req_idx = 0;
    uint32_t req_blk_off = 0;
    uint64_t deadline_ns = 0;

    auto next_chunk = [&](uint32_t w) -> bool {
        while (req_idx < b.count && req_blk_off >= b.items[req_idx].block_count) {
            ++req_idx;
            req_blk_off = 0;
        }
        if (req_idx >= b.count)
            return false;
        const auto& req = b.items[req_idx];
        const uint32_t rem = req.block_count - req_blk_off;
        const uint32_t take = rem < K ? rem : K;
        slots[w].gpu_addr = req.address + static_cast<uint64_t>(req_blk_off) * kBlockBytes;
        slots[w].first_block = nv.first_block + req.first_block + req_blk_off;
        slots[w].num_blocks = take;
        slots[w].in_flight = 1;
        req_blk_off += take;
        return true;
    };

    auto submit_list = [&](uint32_t cnt) {
        auto& st = q->state.nvme;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t w = active_list[i];
            const uint32_t nblk = slots[w].num_blocks;
            const uint64_t prp1 = q->remote.memory.data_dma[w * K];
            const uint64_t prp2 =
                (nblk == 1u) ? 0ULL
                             : (nblk == 2u ? q->remote.memory.data_dma[w * K + 1u]
                                           : q->remote.memory.data_dma[W * K + w]);
            const uint16_t cid = st.next_cid;
            st.next_cid = nvme::advance_cid(cid, 1u);
            slots[w].cid = cid;
            nvme::Command cmd{};
            nvme::fill_rw_slab(cmd, is_write ? nvme::kWrite : nvme::kRead, cid, nv.nsid, prp1, prp2,
                               slots[w].first_block, nblk, lbas_per_block, fua);
            sq[st.sq_tail] = cmd;
            st.sq_tail = nvme::ring_advance(st.sq_tail, 1u, nv.depth);
            ++s_in_flight;
        }
        q->statistics.nvme_submitted += cnt;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
        deadline_ns = now_ns(q->wall_clock_hz) + q->timeout_ns;
        nvme_doorbell(q->remote.memory.sqdb.addr, st.sq_tail);
    };

    // Initial window fill.
    if (!threadIdx.x) {
        uint32_t cnt = 0;
        for (uint32_t w = 0; w < W; ++w) {
            if (!next_chunk(w))
                break;
            active_list[cnt++] = static_cast<uint16_t>(w);
        }
        s_list_cnt = cnt;
    }
    __syncthreads();

    if (s_list_cnt > 0) {
        if (is_write) {
            for (uint32_t i = 0; i < s_list_cnt; ++i) {
                const uint32_t w = active_list[i];
                copy_slab_chunk(slot_address(q, w * K), slots[w].gpu_addr,
                                static_cast<size_t>(slots[w].num_blocks) * kBlockBytes);
            }
            release_system_fence();
            __syncthreads();
        }
        if (!threadIdx.x)
            submit_list(s_list_cnt);
        __syncthreads();
    }

    // Sliding-window completion & refill loop: SSD stays continuously fed until every slab finishes.
    while (s_in_flight > 0 && !s_abort) {
        if (!threadIdx.x) {
            auto& st = q->state.nvme;
            uint32_t ready_cnt = 0;
            while (ready_cnt == 0) {
                if (now_ns(q->wall_clock_hz) > deadline_ns) {
                    q->state.fault = 1;
                    ++q->statistics.failures;
                    s_abort = 1;
                    set_status(IoCode::TransportError);
                    break;
                }
                ++q->statistics.cq_reads;
                while (ready_cnt < s_in_flight) {
                    const uint64_t entry = acquire_cqe_word(cq + st.cq_head);
                    const uint32_t status = static_cast<uint32_t>(entry >> 48);
                    if ((status & 1u) != st.cq_phase)
                        break;
                    const uint16_t sq_id = static_cast<uint16_t>(entry >> 16);
                    const uint16_t cid = static_cast<uint16_t>(entry >> 32);
                    st.cq_head = nvme::ring_advance(st.cq_head, 1u, nv.depth);
                    if (st.cq_head == 0)
                        st.cq_phase ^= 1u;

                    uint32_t found = W;
                    for (uint32_t w = 0; w < W; ++w) {
                        if (slots[w].in_flight && slots[w].cid == cid) {
                            found = w;
                            break;
                        }
                    }
                    if (sq_id != nv.qid || found >= W) {
                        q->state.fault = 1;
                        ++q->statistics.failures;
                        s_abort = 1;
                        set_status(IoCode::TransportError);
                        break;
                    }
                    slots[found].in_flight = 0;
                    if (status >> 1) {
                        if (static_cast<IoCode>(s_status_code) == IoCode::Success)
                            set_status(IoCode::NvmeError, static_cast<uint8_t>((status >> 9) & 7u),
                                       static_cast<uint8_t>(status >> 1));
                    }
                    active_list[ready_cnt++] = static_cast<uint16_t>(found);
                }
            }
            if (ready_cnt > 0) {
                s_in_flight -= ready_cnt;
                ++q->statistics.cq_doorbells;
                nvme_doorbell(q->remote.memory.cqdb.addr, st.cq_head);
                deadline_ns = now_ns(q->wall_clock_hz) + q->timeout_ns;
            }
            s_list_cnt = ready_cnt;
        }
        __syncthreads();

        if (s_abort)
            break;

        const uint32_t completed_cnt = s_list_cnt;
        if (!is_write && completed_cnt > 0) {
            // Invalidate every CU's L0/L1/L2 cache before copying newly DMA'd staging chunks.
            acquire_system_fence();
            for (uint32_t i = 0; i < completed_cnt; ++i) {
                const uint32_t w = active_list[i];
                copy_slab_chunk(slots[w].gpu_addr, slot_address(q, w * K),
                                static_cast<size_t>(slots[w].num_blocks) * kBlockBytes);
            }
            if (!threadIdx.x)
                q->statistics.data_reads += completed_cnt;
            __syncthreads();
        }

        // Refill the exact freed slots with the next chunks.
        if (!threadIdx.x) {
            uint32_t refill_cnt = 0;
            if (static_cast<IoCode>(s_status_code) == IoCode::Success) {
                for (uint32_t i = 0; i < completed_cnt; ++i) {
                    const uint32_t w = active_list[i];
                    if (!next_chunk(w))
                        break;
                    active_list[refill_cnt++] = static_cast<uint16_t>(w);
                }
            }
            s_list_cnt = refill_cnt;
        }
        __syncthreads();

        if (s_list_cnt > 0) {
            if (is_write) {
                for (uint32_t i = 0; i < s_list_cnt; ++i) {
                    const uint32_t w = active_list[i];
                    copy_slab_chunk(slot_address(q, w * K), slots[w].gpu_addr,
                                    static_cast<size_t>(slots[w].num_blocks) * kBlockBytes);
                }
                release_system_fence();
                __syncthreads();
            }
            if (!threadIdx.x)
                submit_list(s_list_cnt);
            __syncthreads();
        }
    }

    if (!threadIdx.x && b.result)
        *b.result = get_status();
}
} // namespace mflashkv::hip::detail
