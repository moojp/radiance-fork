/* po_state.h -- the pooled reads' host state, held by the Ctx (Ctx::po_). See poolread.h. */
#pragma once
#include "poolread.h"
#include "rad_runtime.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace rad {

constexpr int kPoMaxPools = 4;

/* A card's PCIe link rate, GT/s times lanes, at the narrowest hop from the root port down (a card
 * with an on-board switch reports its own endpoint at full speed whatever the slot, so the slot
 * shows at the root port). `root` prefixes /sys ("" is the live system). 0 when sysfs has none. */
inline double po_link_rate(const std::string& root, const std::string& bdf) {
    namespace fs = std::filesystem;
    if (bdf.empty()) return 0;
    std::error_code ec;
    const fs::path real = fs::canonical(root + "/sys/bus/pci/devices/" + bdf, ec);
    if (ec) return 0;
    double rate = 0;
    for (const fs::path& part : real) {
        const std::string p = part.string();
        if (p.size() != 12 || p[4] != ':' || p[7] != ':' || p[10] != '.') continue;   /* not a PCI hop */
        const std::string at = root + "/sys/bus/pci/devices/" + p;
        std::ifstream sp(at + "/current_link_speed"), wd(at + "/current_link_width");
        double gts = 0;
        int lanes = 0;
        if (!(sp >> gts) || !(wd >> lanes) || gts <= 0 || lanes <= 0) continue;   /* no link files */
        if (rate == 0 || gts * lanes < rate) rate = gts * lanes;
    }
    return rate;
}

/* The reading ranks from the ranks' link rates: at three, all but the slowest (the highest rank of
 * the slowest on a tie, so unknown rates give 0 and 1), lower first; at two, both. */
inline void po_pick_readers(const double* rate, int world, int32_t rd[2]) {
    int slow = 2;
    if (world == 3)
        for (int r = 1; r >= 0; --r)
            if (rate[r] < rate[slow]) slow = r;
    rd[0] = slow == 0 ? 1 : 0;
    rd[1] = slow == 2 ? 1 : 2;
}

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
    int32_t rd[2] = { 0, 1 };        /* the reading ranks (po_pick_readers) */
    uint64_t n_cap = 0, n_app = 0;
    uint64_t n_plans = 0;
};

}  /* namespace rad */
