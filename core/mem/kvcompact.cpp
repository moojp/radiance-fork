#include "mem/kvcompact.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>

namespace rad {

static int64_t parse_or(const char* v, int64_t dflt) {
    if (!v || !*v) return dflt;
    errno = 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || n < 0) return 0;
    return (int64_t)n;
}

KvCompactConfig kv_compact_config(const char* mib, const char* blocks) {
    KvCompactConfig c;
    const int64_t m = parse_or(mib, c.min_bytes >> 20);
    /* A MiB count past what the shift can hold is no threshold anyone means: off. */
    c.min_bytes  = (m > 0 && m < (int64_t(1) << 40)) ? (m << 20) : 0;
    c.max_blocks = parse_or(blocks, c.max_blocks);
    return c;
}

void KvCompactor::configure(const KvCompactConfig& cfg, KVManager* kv, PrefixCache* pc,
                            Hooks hooks) {
    cfg_ = cfg;
    kv_ = kv;
    pc_ = pc;
    hooks_ = std::move(hooks);
    on_ = cfg_.on() && kv_ && pc_ && pc_->enabled() && hooks_.issue && hooks_.landed &&
          hooks_.drain && hooks_.slab_ceiling && hooks_.busy;
    pressure_ = false;
    evictions_seen_ = pc_ ? pc_->stats().evictions : 0;
    moving_.clear();
    st_ = Stats{};
}

void KvCompactor::fail(const char* why) {
    RAD_ERR("kv loan: a compaction pass of %zu blocks %s; the moved entries are forgotten and "
            "compaction stops", moving_.size(), why);
    /* Nothing says which copies ran: wait for all of it before any block changes hands, so a
     * late copy cannot write into a block's next owner. */
    hooks_.drain();
    (void)pc_->forget_moved(moving_);
    for (const PrefixCache::Move& mv : moving_) kv_->release_block(mv.group, mv.src);
    moving_.clear();
    ++st_.failures;
    on_ = false;
}

KvCompactor::Tick KvCompactor::tick() {
    if (!on_) return Tick::Off;
    bool landed = false;
    if (!moving_.empty()) {
        const int q = hooks_.landed();
        if (q == 0) return Tick::Waiting;
        if (q < 0) {
            fail("failed on the device");
            return Tick::Failed;
        }
        for (const PrefixCache::Move& mv : moving_) kv_->release_block(mv.group, mv.src);
        st_.moved += (int64_t)moving_.size();
        ++st_.passes;
        moving_.clear();
        landed = true;
    }
    const Tick quiet = landed ? Tick::Landed : Tick::Idle;

    const int64_t ev = pc_->stats().evictions;
    if (ev != evictions_seen_) { evictions_seen_ = ev; pressure_ = true; }
    if (!pressure_) return quiet;
    const KVManager::SpareSplit s = kv_->spare_split();
    if (s.group < 0) return quiet;
    const int64_t holes = std::max<int64_t>(s.held_top - s.held, 0) * s.block_bytes;
    if (holes < cfg_.min_bytes) { pressure_ = false; return quiet; }
    if (hooks_.slab_ceiling() <= s.spare_tokens) return quiet;
    if (hooks_.busy()) return landed ? Tick::Landed : Tick::Deferred;

    std::vector<PrefixCache::Move> moves;
    if (pc_->plan_compaction(cfg_.max_blocks, &moves) <= 0) {
        pressure_ = false;     /* the blocks above the holes are not the cache's alone */
        return quiet;
    }
    std::vector<BlockCopy> copies;
    copies.reserve(moves.size());
    for (const PrefixCache::Move& mv : moves) copies.push_back(BlockCopy{ mv.group, mv.src, mv.dst });
    moving_ = std::move(moves);
    if (!hooks_.issue(copies)) {
        fail("could not be issued");
        return Tick::Failed;
    }
    return Tick::Issued;
}

}  /* namespace rad */
