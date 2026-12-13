/* po_state.h -- the pooled reads' host state, held by the Ctx (Ctx::po_). See poolread.h. */
#pragma once
#include "poolread.h"
#include "rad_runtime.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace rad {

constexpr int kPoMaxPools = 4;

/* What every rank shares, owned by rank 0's state: each step's snapshot of the ranks' pooled
 * experts ([layer][expert] gate_up addresses, null where not pooled; a rank writes only its own
 * experts), double-buffered by the step count, and the pinned exchange area. */
struct PoShared {
    std::vector<void*> snap[2];
    PoArea area{};
};

/* A routed layer as this rank registered it at its first plan. */
struct PoLayer {
    bool    seen = false;
    int32_t ne = 0, base = 0, ne_all = 0;
    std::vector<rad_weight> gu;   /* this rank's gate_up handles, local expert order */
};

struct PoState {
    std::unique_ptr<PoShared> own;   /* rank 0 */
    PoShared* sh = nullptr;
    int world = 0;
    int n_pools = 0;
    uint64_t lo[kPoMaxPools] = {}, hi[kPoMaxPools] = {};
    void** ft = nullptr;             /* device: [kPoMaxLayers][kPoMaxNe] miss table */
    PoCtl* ctl = nullptr;            /* device */
    std::vector<void*> shadow;       /* the miss table as last patched */
    std::vector<PoLayer> layers;
    PoBases bases{};
    bool    bases_set = false;
    uint64_t n_cap = 0, n_app = 0;
    uint64_t n_plans = 0;
};

}  /* namespace rad */
