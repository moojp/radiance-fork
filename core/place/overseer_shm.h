/* overseer_shm.h -- Lock-free /dev/shm telemetry & control block between Radiance (R9700)
 * and the out-of-band RTX 3070 NVOFA Overseer daemon.
 */
#pragma once
#include <atomic>
#include <cstdint>

namespace rad {

constexpr int kOverseerRows = 32;  /* up to 32 routed MoE layers (Mistral 5 Nano has 28) */
constexpr int kOverseerCols = 64;  /* 512 experts bucketed by 8 -> 64 columns */

struct alignas(64) RadOverseerShm {
    /* Radiance -> Overseer telemetry */
    std::atomic<uint64_t> step{0};
    std::atomic<uint64_t> total_swaps{0};
    std::atomic<int32_t>  max_moves{64};   /* init-time allocation cap */
    std::atomic<uint32_t> active_layers{0};
    uint8_t routing_frame[kOverseerRows * kOverseerCols]; /* 2048 B: layer x expert-bucket heat */

    /* Overseer -> Radiance dynamic control */
    std::atomic<uint32_t> ctrl_seq{0};
    std::atomic<int32_t>  heat_moves{64};
    std::atomic<float>    heat_hysteresis{1.50f};
    std::atomic<float>    heat_min_gain{1.50f};
    std::atomic<float>    last_nvofa_drift{0.0f};
    std::atomic<uint32_t> mode{0};         /* 0=init, 1=BURST (topic shift), 2=STEADY (converged) */
};

}  /* namespace rad */
