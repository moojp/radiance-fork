/* gputail.h -- off-rank GPU expert tail backend (static Tier::PeerVRAM) and PeerSlab.
 *
 * Design:
 *   - PeerSlab owns the static Tier::PeerVRAM weight allocation on `tail_device` under the
 *     engine's VMem owner (sealed and refilled from the container across fleet park/unpark) and
 *     publishes peer weight pointers into Mover's ResidencyTable via Mover::publish_mapped — zero
 *     special-casing in core Mover or HeatEngine paging.
 *   - GpuTail synchronizes rank_stream <-> tail_stream via hardware AQL completion signals
 *     (rad_event_dma + rad_event_wait BARRIER_AND, zero rank-GPU spin-wait, zero PCIe AtomicOp
 *     RMWs to host RAM) over a bounded 2-slot ping-pong ring with single-writer host signal
 *     completion on non-empty passes and rank-side completion on empty/dead passes.
 *   - All kernel buckets, quantizer bands, scratch buffers, and peer pointer tables are pre-built
 *     in open(): zero allocations, zero mutexes, and zero lazy kernel init on the hot path.
 */
#pragma once
#include "rad_core.h"
#include "runtime/tail.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace rad {

class Mover;
class Program;
class Registry;
class ResolvedPluginOptions;
struct Plan;

/* Geometry and tile bounds for the off-rank GPU tail backend (Tier::PeerVRAM). */
constexpr int32_t kGpuTailMaxNe     = 512;
constexpr int32_t kGpuTailMaxEmbd   = 8192;
constexpr int32_t kGpuTailMaxFf     = 4096;
constexpr int32_t kGpuTailTileRows  = 2048;
constexpr int32_t kGpuTailTileSlots = 16384;

/* Parse a --gpu-tail specification ("0" shared by every rank, or comma list "2,3" / "0,0"
 * indexed by rank). Returns the device ordinal for `rank`, or -1 if empty / out of range / invalid. */
inline int tail_device_of(const std::string& spec, int rank) {
    if (spec.empty() || rank < 0) return -1;
    const bool single = spec.find(',') == std::string::npos;
    size_t pos = 0;
    int idx = 0;
    while (pos <= spec.size()) {
        size_t end = spec.find(',', pos);
        if (end == std::string::npos) end = spec.size();
        if (single || idx == rank) {
            if (end <= pos) return -1;
            const std::string tok = spec.substr(pos, end - pos);
            char* ep = nullptr;
            const long v = std::strtol(tok.c_str(), &ep, 10);
            if (!ep || *ep != '\0' || v < 0 || v > 63) return -1;
            return (int)v;
        }
        if (end == spec.size()) break;
        pos = end + 1;
        ++idx;
    }
    return -1;
}

/* Single-source eligibility probe result for Engine::plan() and GpuTail::open(). */
struct GpuTailProbe {
    std::vector<uint8_t> layers;          /* 1 = layer eligible for static Tier::PeerVRAM */
    int                  n_eligible = 0;
    int64_t              max_embd = 0;
    int64_t              max_ff = 0;
    int64_t              max_nas = 0;
    int64_t              eligible_bytes = 0;  /* total conditional expert bytes on eligible layers */
};

/* Probe which trunk routed MoE layers `tail_device` can execute with layout-compatible kernels
 * across the full M band [1, kGpuTailTileRows]. Returns the count of eligible layers. */
int gpu_tail_probe_layers(const Program& prog, Registry& base_reg,
                          const std::shared_ptr<const ResolvedPluginOptions>& opts,
                          int tail_device, GpuTailProbe* out);

/* Pinned host-mapped bytes GpuTail::open() allocates for one rank's 2-slot ring (for host RAM
 * budgeting before LoadBroker::host_room). */
int64_t gpu_tail_host_ring_bytes(int64_t max_embd, int64_t max_nas);

/* Self-contained static VRAM slab holding one rank's Tier::PeerVRAM weights on `tail_device`. */
class PeerSlab {
public:
    PeerSlab() = default;
    ~PeerSlab() { close(); }
    PeerSlab(const PeerSlab&) = delete;
    PeerSlab& operator=(const PeerSlab&) = delete;

    /* Allocate the contiguous Tier::PeerVRAM slab on `tail_device` and lay out all PeerVRAM
     * weights according to `plan`. No-op (returns RAD_OK) if `plan` has no PeerVRAM units. */
    int  open(int tail_device, const Program& prog, const Plan& plan);
    void close();
    /* Disarm destructor freeing when teardown detects a wedged tail GPU kernel still referencing
     * this slab (matches aql.cpp's undrained-queue leak policy). */
    void detach() {
        device_ = -1;
        base_ = nullptr;
        total_bytes_ = 0;
        expert_count_ = 0;
        ptrs_.clear();
    }

    /* Publish every Tier::PeerVRAM weight's peer device address into `mover` via publish_mapped. */
    void publish_to(Mover& mover) const;

    void*   weight_ptr(rad_weight w) const;
    bool    contains(const void* p, int64_t bytes) const;
    int     device() const { return device_; }
    void*   base() const { return base_; }
    int64_t total_bytes() const { return total_bytes_; }
    int64_t expert_count() const { return expert_count_; }

private:
    int                device_ = -1;
    void*              base_ = nullptr;
    int64_t            total_bytes_ = 0;
    int64_t            expert_count_ = 0;
    std::vector<void*> ptrs_;   /* indexed by rad_weight */
};

struct GpuTailConfig {
    int            rank = 0;
    int            world_size = 1;
    int            owner = 0;
    std::string    model_name;
    int            rank_device = -1;
    int            tail_device = -1;
    RadStream      rank_stream = nullptr;
    const Program* program = nullptr;
    const Plan*    plan = nullptr;
    const PeerSlab* peer_slab = nullptr;
    Registry*      base_registry = nullptr;
    std::shared_ptr<const ResolvedPluginOptions> plugin_options;
    /* Engine-wide dead latch shared across all TP ranks so a timeout/failure on any rank halts
     * sibling ranks symmetrically before any asymmetric TP collective can be issued. */
    std::shared_ptr<std::atomic<int>> group_dead;
    bool           check = false;   /* RADIANCE_GPU_TAIL_CHECK=1 self-verification */
};

/* Construct and open a GpuTail backend for one rank, or return null if no eligible layer has
 * Tier::PeerVRAM experts or the peer device / AQL signal support cannot initialize. */
std::unique_ptr<ExpertTail> make_gpu_tail(const GpuTailConfig& cfg);

}  /* namespace rad */
