/* kv_prefix_state_test.cpp -- Deterministic multi-turn stateful property test over REAL
 * Pools + KVManager + CheckpointStore + PrefixCache + IdleTiers (no FakeKV).
 *
 * Targets historical bug classes:
 *   - #962: post-publish reserve trimming evicting active conversation's block 0 under >75% KV
 *   - ea03f049: saved prefix-cache reload colliding with fresh session IDs (SID 1)
 *   - KV block leaks, double-free/aliasing across live sequences, refcount drift
 */
#include "rad_test.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace rad;

namespace {

enum : int32_t { G_NULL = 0, G_FULL = 1, G_GDN = 2 };

struct LiveSeq {
    uint64_t sid = 0;
    std::vector<int32_t> tokens;
    int32_t n_filled = 0;
};

struct RealMemRig {
    Pools pools;
    CheckpointStore ck;
    KVManager kv;
    PrefixCache pc;
    Config cfg;

    int init(int64_t kv_mib = 1, int64_t ckpt_slots = 12) {
        cfg = Config{};
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = kv_mib;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 16;
        cfg.checkpoint_interval = 32;
        cfg.checkpoint_slots = ckpt_slots;
        cfg.prefix_cache = true;

        std::vector<KVGroupInfo> groups;
        groups.push_back(KVGroupInfo{});
        {
            KVGroupInfo full;
            full.name = "full";
            full.decl.kind = RAD_KV_FULL;
            full.decl.dtype = RAD_BF16;
            full.decl.n_head_kv = 2;
            full.decl.head_dim = 8;
            full.block_size = 16;
            full.layers = { 0, 1 };
            groups.push_back(full);
        }
        {
            KVGroupInfo gdn;
            gdn.name = "gdn";
            gdn.decl.kind = RAD_KV_LINEAR;
            gdn.decl.dtype = RAD_F32;
            gdn.decl.n_head_kv = 2;
            gdn.decl.state_dim[0] = 8;
            gdn.decl.state_dim[1] = 8;
            gdn.layers = { 2, 3 };
            groups.push_back(gdn);
        }

        int rc = pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator());
        if (rc < 0) return rc;
        rc = kv.configure(groups, cfg, pools.kv());
        if (rc < 0) return rc;
        if (kv.checkpoint_bytes() > 0 && ckpt_slots > 0) {
            rc = ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * ckpt_slots);
            if (rc < 0) return rc;
            kv.set_checkpoint_store(&ck, 0);
        }
        return pc.configure(cfg, &kv, cfg.checkpoint_interval);
    }

    int attach_host_tier(IdleTiers& tiers, int64_t cap_blocks = 128) {
        IdleTiers::Config ic;
        ic.entry_bytes = kv.plan(G_FULL)->bytes_per_block;
        ic.host_cap_bytes = ic.entry_bytes * cap_blocks;
        ic.ckpt_bytes = kv.checkpoint_bytes();
        ic.ckpt_slots = cfg.checkpoint_slots;
        ic.block_tokens = pc.block_size();
        const int rc = tiers.configure(ic);
        if (rc < 0) return rc;
        pc.set_tiers(&tiers);
        return RAD_OK;
    }

    void check_invariants(const std::map<uint64_t, LiveSeq>& live) const {
        const int64_t total_b = kv.total_blocks(G_FULL);
        const int64_t live_b = kv.live_blocks(G_FULL);
        const int64_t free_b = kv.free_blocks(G_FULL);
        CHECK(total_b > 0);
        CHECK(free_b >= 0 && free_b <= live_b);
        CHECK_EQ(kv.pool_bytes_used(G_FULL),
                 (live_b - free_b) * kv.plan(G_FULL)->bytes_per_block);

        /* CheckpointStore slot accounting must never go negative or exceed capacity. */
        if (kv.checkpoint_slots() > 0) {
            const int64_t free_ck = kv.free_checkpoint_slots();
            CHECK(free_ck >= 0 && free_ck <= kv.checkpoint_slots());
        }

        /* Every live sequence's block IDs must be valid, and two live sequences with different
         * token prefixes at block index i MUST NEVER alias the same physical block ID! */
        std::map<int32_t, std::vector<int32_t>> blk_tokens;
        const int32_t bsz = (int32_t)pc.block_size();
        for (const auto& [sid, seq] : live) {
            const auto& bt = kv.block_table(sid, G_FULL);
            for (size_t bi = 0; bi < bt.size(); ++bi) {
                const int32_t bid = bt[bi];
                CHECK(bid >= 0 && bid < total_b);
                const size_t t_end = std::min(seq.tokens.size(), (bi + 1) * (size_t)bsz);
                const size_t t_beg = bi * (size_t)bsz;
                if (t_beg < t_end && (int32_t)t_end <= seq.n_filled) {
                    std::vector<int32_t> slice(seq.tokens.begin() + (ptrdiff_t)t_beg,
                                               seq.tokens.begin() + (ptrdiff_t)t_end);
                    auto [it, inserted] = blk_tokens.emplace(bid, slice);
                    if (!inserted) {
                        /* Shared physical block is legal ONLY for identical prefix tokens. */
                        CHECK(it->second == slice);
                    }
                }
            }
        }
    }
};

}  // namespace

/* Property test: 250 randomized multi-turn admit/ensure/publish/trim_sparing/free operations
 * under tight KV pool pressure over real KVManager + PrefixCache. */
TEST(real_kv_and_prefix_cache_preserve_pool_and_active_chain_invariants_under_pressure) {
    RealMemRig rig;
    REQUIRE_OK(rig.init(/*kv_mib=*/1, /*ckpt_slots=*/16));

    /* Restrict pool to ~48 blocks (768 tokens) by loaning the rest so >75% pressure hits rapidly. */
    const int64_t total_blocks = rig.kv.total_blocks(G_FULL);
    const int64_t target_live = std::min<int64_t>(total_blocks, 48);
    if (total_blocks > target_live) {
        REQUIRE_OK(rig.kv.set_loan((total_blocks - target_live) * 16));
    }

    uint64_t rng = 0x123456789abcdef0ull;
    auto rnd = [&](int64_t mod) -> int64_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (int64_t)((rng >> 33) % (uint64_t)mod);
    };

    /* Shared conversation stems so prefix lookups hit, branch, and stress refcounts. */
    std::vector<std::vector<int32_t>> stems(4);
    for (int s = 0; s < 4; ++s) {
        stems[(size_t)s].resize(128);
        for (int i = 0; i < 128; ++i) stems[(size_t)s][(size_t)i] = 100 + s * 1000 + i;
    }

    std::map<uint64_t, LiveSeq> live;
    uint64_t next_sid = 1;

    for (int step = 0; step < 250; ++step) {
        rig.pc.begin_step();
        const int op = (int)rnd(5);
        if ((op == 0 || live.empty()) && live.size() < 6) {
            const auto& stem = stems[(size_t)rnd(4)];
            const int32_t plen = 32 + (int32_t)(rnd(6) * 16);
            std::vector<int32_t> prompt(stem.begin(), stem.begin() + std::min<size_t>(stem.size(), (size_t)plen));
            for (int i = 0; i < 16; ++i) prompt.push_back(5000 + (int32_t)rnd(8));

            std::vector<std::vector<int32_t>> hit_blocks;
            const uint64_t sid = next_sid++;
            const CacheHit hit = rig.pc.lookup(prompt, {}, &hit_blocks, nullptr, sid);

            if (rig.kv.add_sequence(sid) == RAD_OK) {
                if (hit.n_attn_tokens > 0 && !hit_blocks.empty()) {
                    CHECK_OK(rig.kv.adopt(sid, G_FULL, hit_blocks[0], hit.n_attn_tokens));
                }
                int rc = rig.kv.ensure(sid, (int64_t)prompt.size());
                if (rc == RAD_E_FULL) {
                    rig.pc.evict_lru(16);
                    rc = rig.kv.ensure(sid, (int64_t)prompt.size());
                }
                if (rc == RAD_OK) {
                    live[sid] = LiveSeq{ sid, std::move(prompt), hit.n_attn_tokens };
                } else {
                    rig.kv.free_sequence(sid);
                }
            }
        } else if (op == 1 && !live.empty()) {
            /* Advance a live sequence, publish its filled prefix + linear checkpoint on interval,
             * and trigger post-publish trim_sparing under >75% pressure (#962: block 0 MUST survive). */
            auto it = live.begin();
            std::advance(it, (ptrdiff_t)rnd((int64_t)live.size()));
            LiveSeq& seq = it->second;
            const int32_t grow = 16;
            const int64_t want_tok = (int64_t)seq.tokens.size() + grow;
            if (rig.kv.can_grow(seq.sid, want_tok)) {
                if (rig.kv.ensure(seq.sid, want_tok) == RAD_OK) {
                    for (int i = 0; i < grow; ++i) seq.tokens.push_back(9000 + (int32_t)rnd(16));
                    seq.n_filled = (int32_t)seq.tokens.size();
                    const std::vector<std::vector<int32_t>> blks = { rig.kv.block_table(seq.sid, G_FULL) };
                    CHECK_OK(rig.pc.insert(seq.sid, seq.tokens, {}, blks, seq.n_filled));
                    /* Exercise G_GDN CheckpointStore reserve + commit on checkpoint intervals. */
                    if (rig.pc.is_checkpoint(seq.n_filled)) {
                        const BlockHash pkey = rig.pc.prefix_key(seq.tokens, {}, seq.n_filled);
                        int32_t ck_slot = -1;
                        if (rig.pc.reserve_checkpoint(seq.sid, seq.n_filled, pkey, &ck_slot) == RAD_OK) {
                            CHECK(ck_slot >= 0 && ck_slot < rig.kv.checkpoint_slots());
                            void* ptr = rig.kv.checkpoint_ptr(ck_slot);
                            REQUIRE(ptr != nullptr);
                            std::memset(ptr, (int)(seq.sid & 0x7f), (size_t)rig.kv.checkpoint_bytes());
                            rig.pc.commit_checkpoint(pkey);
                        }
                    }
                    (void)rig.pc.trim_sparing(seq.tokens, {}, seq.n_filled, 8);
                    const CacheHit after = rig.pc.probe_hit(seq.tokens, {});
                    CHECK(after.n_attn_tokens >= 16);
                }
            }
        } else if (op == 2 && !live.empty()) {
            auto it = live.begin();
            std::advance(it, (ptrdiff_t)rnd((int64_t)live.size()));
            const uint64_t sid = it->first;
            rig.kv.free_sequence(sid);
            live.erase(it);
        } else if (op == 3) {
            (void)rig.pc.trim(4);
            (void)rig.pc.evict_lru(4);
            (void)rig.pc.sweep_dead();
        } else {
            if (live.empty()) {
                rig.pc.evict_lru(rig.pc.resident());
                (void)rig.pc.sweep_dead();
                CHECK_EQ(rig.kv.pool_bytes_used(G_FULL), 0ll);
            }
        }
        rig.check_invariants(live);
    }

    /* Final drain: freeing all live sequences and clearing prefix cache must return 100% of blocks
     * AND 100% of CheckpointStore slots (zero leaks!). */
    for (const auto& [sid, seq] : live) rig.kv.free_sequence(sid);
    live.clear();
    rig.pc.begin_step();
    rig.pc.clear();
    CHECK_EQ(rig.kv.pool_bytes_used(G_FULL), 0ll);
    CHECK_EQ(rig.kv.free_checkpoint_slots(), rig.kv.checkpoint_slots());
}

/* Regression for ea03f049: saving a prefix cache with session ID 1, loading into a fresh
 * process/rig, and then allocating fresh session ID 1 must NEVER collide or corrupt state. */
TEST(prefix_cache_save_reload_avoids_session_id_collision_with_fresh_sid_1) {
    const std::string path = radtest::tmp_path("kv_state_sid_collision.pcs");

    RealMemRig a;
    REQUIRE_OK(a.init(/*kv_mib=*/1, /*ckpt_slots=*/8));
    IdleTiers ta;
    REQUIRE_OK(a.attach_host_tier(ta));

    std::vector<int32_t> promptA(64);
    for (int i = 0; i < 64; ++i) promptA[(size_t)i] = 1000 + i;
    REQUIRE_OK(a.kv.add_sequence(1));
    REQUIRE_OK(a.kv.ensure(1, 64));
    const std::vector<std::vector<int32_t>> blksA = { a.kv.block_table(1, G_FULL) };
    REQUIRE_OK(a.pc.insert(1, promptA, {}, blksA, 64));
    a.kv.free_sequence(1);
    for (int k = 0; k < 32; ++k) {
        std::vector<TierJob> jobs;
        ta.plan_writeback(1 << 20, &jobs);
        if (jobs.empty()) break;
        for (const auto& j : jobs) ta.report(j, true);
    }

    PrefixCache::FileStats st{};
    REQUIRE_OK(a.pc.save(path, "model-x", a.ck.mem_arena(), &st));
    CHECK(st.entries > 0);

    RealMemRig b;
    REQUIRE_OK(b.init(/*kv_mib=*/1, /*ckpt_slots=*/8));
    IdleTiers tb;
    REQUIRE_OK(b.attach_host_tier(tb));
    REQUIRE_OK(b.pc.load(path, "model-x", b.ck.mem_arena(), &st));
    CHECK(st.entries > 0);

    /* Now allocate brand-new session ID 1 with a DIFFERENT prompt on the reloaded rig. */
    std::vector<int32_t> promptB(64);
    for (int i = 0; i < 64; ++i) promptB[(size_t)i] = 8000 + i;
    REQUIRE_OK(b.kv.add_sequence(1));
    REQUIRE_OK(b.kv.ensure(1, 64));
    const std::vector<std::vector<int32_t>> blksB = { b.kv.block_table(1, G_FULL) };
    REQUIRE_OK(b.pc.insert(1, promptB, {}, blksB, 64));

    std::vector<int32_t> qA = promptA; qA.push_back(7);
    std::vector<int32_t> qB = promptB; qB.push_back(9);
    const auto restorable = b.pc.restorable_from(qA, {});
    REQUIRE(restorable.size() >= 4u);
    CHECK(b.pc.probe_hit(qB, {}).n_attn_tokens >= 48);

    /* Actually restore qA's entries back into VRAM via reserve_blocks + rebind and verify
     * lookup() hits qA without disturbing qB! */
    for (const BlockHash& key : restorable) {
        std::vector<int32_t> rblks;
        REQUIRE_EQ(b.kv.reserve_blocks(G_FULL, 1, &rblks), 1);
        REQUIRE_OK(b.pc.rebind(key, rblks));
    }
    CHECK(b.pc.probe_hit(qA, {}).n_attn_tokens >= 64);
    CHECK(b.pc.probe_hit(qB, {}).n_attn_tokens >= 48);

    b.kv.free_sequence(1);
    b.pc.clear();
    CHECK_EQ(b.kv.pool_bytes_used(G_FULL), 0ll);
}

/* ------------------------------------------------------------------ kvstream park persistence
 *
 * Engine::park pages the elastic KV pool out (dev_page_out, discard_elastic) and unpark re-backs
 * it with fresh pages, resetting the residency maps (kvstream_fill -> KVStreamStore::init). A
 * streamed group's pinned host mirror (KVStreamStore::alloc, RAD_MEM_HOST_MAPPED) is host memory
 * the elastic page-out never touches, so its block rows outlive the park; a resident group's rows
 * do not, so the engine snapshots exactly the non-streamed groups' blocks the kept entries
 * reference into pinned host memory at park and scatters them back into the same block ids at
 * unpark (PrefixCache::ParkSnapshot, Engine::park_kv_snapshot_*). A multi-group model (qwen4:
 * kv_attn streamed + kv_qsa_bkey resident) indexes EVERY entry with EVERY paged group, so the
 * first attempt -- keep an entry only if all of its blocks stream -- kept nothing. These tests pin
 * the plan/commit split on REAL Pools + KVManager + PrefixCache; the device copy itself is engine
 * code the host backend cannot run, so the tests commit the plan as landed. */
namespace {

enum : int32_t { S_NULL = 0, S_FULL = 1, S_FULL2 = 2, S_GDN = 3 };

/* A rig whose S_FULL group streams (a --kv-resident ring plus a pinned host mirror), like
 * qwen4-35B-A3B's trunk on the production box. `extra_full` adds a second, resident FULL group --
 * qwen4's kv_qsa_bkey -- so every entry's block list spans a streamed AND a resident group, the
 * shape that defeated the first attempt. */
struct StreamRig {
    Pools pools;
    CheckpointStore ck;
    KVManager kv;
    PrefixCache pc;
    Config cfg;

    int init(int64_t kv_mib = 16, bool extra_full = false) {
        cfg = Config{};
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = kv_mib;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 4;
        cfg.max_ctx = 512;                 /* the streamed group's context: 4 * 32 = 128 blocks */
        cfg.checkpoint_interval = 32;
        cfg.checkpoint_slots = 12;
        cfg.prefix_cache = true;

        std::vector<KVGroupInfo> groups;
        groups.push_back(KVGroupInfo{});
        {
            KVGroupInfo full;
            full.name = "full";
            full.decl.kind = RAD_KV_FULL;
            full.decl.dtype = RAD_BF16;
            full.decl.n_head_kv = 2;
            full.decl.head_dim = 8;
            full.block_size = 16;
            full.layers = { 0, 1 };
            groups.push_back(full);
        }
        if (extra_full) {
            KVGroupInfo full2;
            full2.name = "full2";
            full2.decl.kind = RAD_KV_FULL;
            full2.decl.dtype = RAD_BF16;
            full2.decl.n_head_kv = 2;
            full2.decl.head_dim = 8;
            full2.block_size = 16;
            full2.layers = { 4, 5 };
            groups.push_back(full2);
        }
        {
            KVGroupInfo gdn;
            gdn.name = "gdn";
            gdn.decl.kind = RAD_KV_LINEAR;
            gdn.decl.dtype = RAD_F32;
            gdn.decl.n_head_kv = 2;
            gdn.decl.state_dim[0] = 8;
            gdn.decl.state_dim[1] = 8;
            gdn.layers = { 2, 3 };
            groups.push_back(gdn);
        }

        int rc = pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator());
        if (rc < 0) return rc;
        /* Stream S_FULL: cap it to a ring well below its context so it is a streamed group. The
         * order mirrors the engine (core/engine_kv.cpp): cap -> plan -> mirror+maps -> carve ->
         * reset the maps. */
        kv.cap_resident_tokens(S_FULL, 256);          /* 16 resident blocks of a 128-block context */
        rc = kv.plan_groups(groups, cfg);
        if (rc < 0) return rc;
        rc = kv.alloc_stream(rad_malloc_allocator(), pools.kv());
        if (rc < 0) return rc;
        rc = kv.carve(pools.kv());
        if (rc < 0) return rc;
        RadStream st = nullptr;
        rc = rad_stream_create(&st, 0);
        if (rc == RAD_OK) rc = kv.init_stream(st);
        if (rc == RAD_OK) rc = rad_stream_sync(st);
        if (st) rad_stream_destroy(st);
        if (rc < 0) return rc;
        if (kv.checkpoint_bytes() > 0 && cfg.checkpoint_slots > 0) {
            rc = ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * cfg.checkpoint_slots);
            if (rc < 0) return rc;
            kv.set_checkpoint_store(&ck, 0);
        }
        return pc.configure(cfg, &kv, cfg.checkpoint_interval);
    }

    /* Publish one conversation as a cache-only entry: fill a sequence, insert, free it. */
    int publish(uint64_t sid, const std::vector<int32_t>& prompt) {
        int rc = kv.add_sequence(sid);
        if (rc < 0) return rc;
        rc = kv.ensure(sid, (int64_t)prompt.size());
        if (rc < 0) { kv.free_sequence(sid); return rc; }
        std::vector<std::vector<int32_t>> blks;
        for (int32_t g : pc.cached_groups()) blks.push_back(kv.block_table(sid, g));
        rc = pc.insert(sid, prompt, {}, blks, (int64_t)prompt.size());
        kv.free_sequence(sid);
        return rc;
    }

    /* Engine::park's persistence pass minus the device copy: plan, then commit as if the snapshot
     * landed -- or, `landed == false`, the pre-feature drop-everything path a failed copy takes
     * (Scheduler::park_snapshot_commit's !landed branch is PrefixCache::drop_vram). */
    int64_t park(bool landed = true, int64_t cap = 0, PrefixCache::ParkSnapshot* snap = nullptr) {
        PrefixCache::ParkSnapshot plan;
        const int64_t dropped = pc.park_snapshot_plan(&plan, cap);
        if (dropped < 0) return dropped;
        if (snap) *snap = plan;
        if (landed) return pc.park_snapshot_commit(plan);
        return pc.drop_vram();
    }
};

std::vector<int32_t> make_prompt(int base, int n_tokens) {
    std::vector<int32_t> t((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i) t[(size_t)i] = base + i;
    return t;
}

}  // namespace

TEST(prefix_cache_park_keeps_a_streamed_groups_entries_and_they_still_hit) {
    StreamRig rig;
    REQUIRE_OK(rig.init());
    REQUIRE(rig.kv.plan(S_FULL)->streamed());        /* the group really streams */
    CHECK(!rig.pc.demotable());                     /* a streamed group blocks host-tier demotion */
    CHECK(rig.pc.needs_snapshot_persist());        /* ...so drop_vram takes the no-tier branch */
    const int64_t baseline = rig.kv.live_blocks(S_FULL);  /* a streamed group keeps a live-block floor */

    const std::vector<int32_t> promptA = make_prompt(1000, 64);   /* 4 blocks */
    const std::vector<int32_t> promptB = make_prompt(2000, 64);
    REQUIRE_OK(rig.publish(1, promptA));
    REQUIRE_OK(rig.publish(2, promptB));
    /* The cache indexes one entry per 16-token block: a 64-token prompt is 4 entries. */
    REQUIRE_EQ(rig.pc.size(), 8);
    const int64_t held_before = rig.kv.live_blocks(S_FULL);
    REQUIRE(held_before > 0);

    /* Park: every block belongs to the streamed group, so no snapshot is needed -- the plan keeps
     * all 8 (returns 0 dropped, 0 bytes) and the commit keeps their block references, because the
     * pinned mirror outlives the elastic page-out. */
    PrefixCache::ParkSnapshot snap;
    CHECK_EQ(rig.park(true, 0, &snap), 0);
    CHECK_EQ(snap.kept, 8);
    CHECK_EQ(snap.bytes, 0);
    CHECK_EQ(snap.groups.size(), (size_t)0);
    CHECK_EQ(rig.pc.size(), 8);
    CHECK_EQ(rig.pc.kvstream_park_kept(), 8);
    CHECK_EQ(rig.kv.live_blocks(S_FULL), held_before);

    /* Unpark: the engine re-backs the pool and resets the residency maps to "absent". The cache is
     * untouched by that, so both conversations still hit at full length. */
    RadStream st = nullptr;
    REQUIRE_EQ(rad_stream_create(&st, 0), RAD_OK);
    REQUIRE_OK(rig.kv.init_stream(st));
    REQUIRE_OK(rad_stream_sync(st));
    rad_stream_destroy(st);

    /* A continuing turn -- the cached prefix plus one new token -- reuses the whole cached prefix.
     * (probe_hit deliberately backs one block off when the query exactly equals a cached entry, so
     * the continuation query is what a resume actually sends.) */
    std::vector<int32_t> qA = promptA; qA.push_back(7);
    std::vector<int32_t> qB = promptB; qB.push_back(9);
    const CacheHit hitA = rig.pc.probe_hit(qA, {});
    const CacheHit hitB = rig.pc.probe_hit(qB, {});
    CHECK(hitA.n_attn_tokens >= 64);
    CHECK(hitB.n_attn_tokens >= 64);
    /* And a fresh prompt sharing neither head misses, so the kept entries are not a blanket hit. */
    const CacheHit miss = rig.pc.probe_hit(make_prompt(9000, 64), {});
    CHECK_EQ(miss.n_attn_tokens, 0);

    rig.pc.clear();
    CHECK_EQ(rig.kv.live_blocks(S_FULL), baseline);   /* clear() hands every block back */
}

TEST(prefix_cache_park_keeps_a_multi_group_conversation_and_snapshots_the_resident_group) {
    /* The qwen4 shape: TWO paged groups, only one streaming, so every entry's block list spans
     * both. This is exactly what the first attempt dropped entirely (0 of 512 kept); the plan must
     * keep the mixed entries and describe exactly the resident group's blocks for the snapshot. */
    StreamRig rig;
    REQUIRE_OK(rig.init(/*kv_mib=*/16, /*extra_full=*/true));
    REQUIRE(rig.kv.plan(S_FULL)->streamed());
    CHECK(!rig.kv.plan(S_FULL2)->streamed());       /* the second group stays resident */
    const int64_t baseline = rig.kv.live_blocks(S_FULL);

    const std::vector<int32_t> promptA = make_prompt(1000, 64);
    REQUIRE_OK(rig.publish(1, promptA));
    REQUIRE_EQ(rig.pc.size(), 4);               /* 64-token prompt = 4 block entries */

    /* The plan: nothing dropped, all 4 kept, and the snapshot describes exactly S_FULL2's blocks
     * -- deduped, ascending, one block per entry. Planning does not mutate the cache. */
    PrefixCache::ParkSnapshot snap;
    REQUIRE_EQ(rig.park(true, 0, &snap), 0);
    CHECK_EQ(rig.pc.size(), 4);
    CHECK_EQ(snap.kept, 4);
    REQUIRE_EQ(snap.groups.size(), (size_t)1);
    CHECK_EQ(snap.groups[0].group, (int32_t)S_FULL2);
    CHECK_EQ(snap.groups[0].blocks.size(), (size_t)4);
    CHECK_EQ(snap.groups[0].bytes_per_block, rig.kv.plan(S_FULL2)->bytes_per_block);
    CHECK_EQ(snap.bytes, 4 * rig.kv.plan(S_FULL2)->bytes_per_block);
    for (size_t i = 1; i < snap.groups[0].blocks.size(); ++i)
        CHECK(snap.groups[0].blocks[i - 1] < snap.groups[0].blocks[i]);
    /* The snapshot's blocks are the ones the entries hold: the plan kept their references. */
    for (const int32_t b : snap.groups[0].blocks)
        CHECK_EQ(rig.kv.block_refcount(S_FULL2, b), 1);

    /* Commit (the copy "landed"): entries and references stay. */
    CHECK_EQ(rig.pc.size(), 4);
    CHECK_EQ(rig.pc.kvstream_park_kept(), 4);
    for (const int32_t b : snap.groups[0].blocks)
        CHECK_EQ(rig.kv.block_refcount(S_FULL2, b), 1);

    /* Unpark: the maps come back absent; the conversations still hit at full length. */
    RadStream st = nullptr;
    REQUIRE_EQ(rad_stream_create(&st, 0), RAD_OK);
    REQUIRE_OK(rig.kv.init_stream(st));
    REQUIRE_OK(rad_stream_sync(st));
    rad_stream_destroy(st);
    std::vector<int32_t> qA = promptA; qA.push_back(7);
    const CacheHit hitA = rig.pc.probe_hit(qA, {});
    CHECK(hitA.n_attn_tokens >= 64);
    CHECK_EQ(rig.pc.probe_hit(make_prompt(9000, 64), {}).n_attn_tokens, 0);

    rig.pc.clear();
    CHECK_EQ(rig.kv.live_blocks(S_FULL), baseline);   /* clear() hands every block back */
}

TEST(prefix_cache_park_snapshots_a_shared_prefix_once) {
    /* Two sessions whose block lists overlap must snapshot the shared blocks ONCE: the plan
     * dedups with a set, and the engine's D2H/H2D copies each cover every listed block exactly
     * one time. The rig's KVManager is prefix-content-addressed -- the property test's own
     * invariant is "Shared physical block is legal ONLY for identical prefix tokens" -- so a
     * session that continues another's prefix adopts its blocks and extends them. */
    StreamRig rig;
    REQUIRE_OK(rig.init(/*kv_mib=*/16, /*extra_full=*/true));

    const std::vector<int32_t> promptA = make_prompt(1000, 64);   /* 4 blocks: b1..b4 */
    REQUIRE_OK(rig.publish(1, promptA));

    /* Session 2 continues from session 1's prefix: the lookup hits 4 entries, adopt() shares
     * b1..b4, ensure() adds two fresh ones. Its S_FULL2 table is b1..b6. */
    std::vector<int32_t> promptB = promptA;
    for (int i = 0; i < 32; ++i) promptB.push_back(5000 + i);
    const uint64_t sid = 2;
    REQUIRE_OK(rig.kv.add_sequence(sid));
    std::vector<std::vector<int32_t>> hit_blocks;
    const CacheHit hit = rig.pc.lookup(promptB, {}, &hit_blocks, nullptr, sid);
    REQUIRE(hit.n_attn_tokens >= 64);
    REQUIRE_EQ(hit_blocks.size(), rig.pc.cached_groups().size());
    for (size_t i = 0; i < hit_blocks.size(); ++i)
        REQUIRE_OK(rig.kv.adopt(sid, rig.pc.cached_groups()[i], hit_blocks[i], hit.n_attn_tokens));
    REQUIRE_OK(rig.kv.ensure(sid, (int64_t)promptB.size()));
    std::vector<std::vector<int32_t>> blks;
    for (int32_t g : rig.pc.cached_groups()) blks.push_back(rig.kv.block_table(sid, g));
    REQUIRE_OK(rig.pc.insert(sid, promptB, {}, blks, (int64_t)promptB.size()));
    rig.kv.free_sequence(sid);
    /* Content-addressed: session 2's first four block-ranges hash onto session 1's entries, so the
     * cache holds 6 entries (b1..b6), not 4 + 6 -- the shared prefix is cached once. */
    REQUIRE_EQ(rig.pc.size(), 6);

    /* The plan keeps all 6 entries and describes their blocks once each: b1..b4 are shared by both
     * sessions but cached once, so they are copied once, not twice. */
    PrefixCache::ParkSnapshot snap;
    REQUIRE_EQ(rig.park(true, 0, &snap), 0);
    CHECK_EQ(snap.kept, 6);
    REQUIRE_EQ(snap.groups.size(), (size_t)1);
    CHECK_EQ(snap.groups[0].group, (int32_t)S_FULL2);
    CHECK_EQ(snap.groups[0].blocks.size(), (size_t)6);
    CHECK_EQ(snap.bytes, 6 * rig.kv.plan(S_FULL2)->bytes_per_block);
    for (size_t i = 1; i < snap.groups[0].blocks.size(); ++i)
        CHECK(snap.groups[0].blocks[i - 1] < snap.groups[0].blocks[i]);
    /* Both sessions are freed, so every snapshot block is cache-held at refcount one (a block only
     * the cache holds sits at refcount one, kv.h): the park kept them all, none leaked. */
    for (const int32_t b : snap.groups[0].blocks)
        CHECK_EQ(rig.kv.block_refcount(S_FULL2, b), 1);

    rig.pc.clear();
}

TEST(prefix_cache_park_without_the_snapshot_drops_everything) {
    /* A plan the engine could not copy (allocation, transfer): the commit takes the pre-feature
     * path -- every entry out, blocks back -- rather than keep entries whose resident blocks
     * would be garbage after the park. */
    StreamRig rig;
    REQUIRE_OK(rig.init(/*kv_mib=*/16, /*extra_full=*/true));
    REQUIRE(rig.kv.plan(S_FULL)->streamed());
    const int64_t baseline = rig.kv.live_blocks(S_FULL);

    const std::vector<int32_t> promptA = make_prompt(1000, 64);
    REQUIRE_OK(rig.publish(1, promptA));
    REQUIRE_EQ(rig.pc.size(), 4);
    PrefixCache::ParkSnapshot snap;
    CHECK_EQ(rig.park(/*landed=*/false, 0, &snap), 4);
    CHECK_EQ(rig.pc.size(), 0);
    /* The diagnostic counter follows the cache: a park that kept nothing did not keep 4. */
    CHECK_EQ(rig.pc.kvstream_park_kept(), 0);
    CHECK_EQ(rig.kv.live_blocks(S_FULL), baseline);
    /* Every snapshot block's reference went back: nothing is held for a group that is gone. */
    for (const int32_t b : snap.groups.empty() ? std::vector<int32_t>{} : snap.groups[0].blocks)
        CHECK_EQ(rig.kv.block_refcount(S_FULL2, b), 0);

    rig.pc.clear();
}

TEST(prefix_cache_park_over_budget_drops_the_mixed_entries) {
    /* The budget: over it, the mixed entries take the old behaviour (drop). Streamed-only entries
     * need no snapshot, so the cap never touches them -- the single-group rig keeps all 8 even at
     * a 1-byte cap. */
    StreamRig rig;
    REQUIRE_OK(rig.init(/*kv_mib=*/16, /*extra_full=*/true));
    const std::vector<int32_t> promptA = make_prompt(1000, 64);
    REQUIRE_OK(rig.publish(1, promptA));
    REQUIRE_EQ(rig.pc.size(), 4);

    PrefixCache::ParkSnapshot snap;
    CHECK_EQ(rig.park(true, /*cap=*/1, &snap), 4);
    CHECK_EQ(snap.groups.size(), (size_t)0);
    CHECK_EQ(snap.bytes, 0);
    CHECK_EQ(snap.kept, 0);
    CHECK_EQ(rig.pc.size(), 0);
    rig.pc.clear();

    StreamRig one;
    REQUIRE_OK(one.init());
    REQUIRE_OK(one.publish(1, make_prompt(1000, 64)));
    REQUIRE_OK(one.publish(2, make_prompt(2000, 64)));
    REQUIRE_EQ(one.pc.size(), 8);
    PrefixCache::ParkSnapshot snap1;
    CHECK_EQ(one.park(true, /*cap=*/1, &snap1), 0);
    CHECK_EQ(snap1.kept, 8);
    CHECK_EQ(snap1.bytes, 0);
    CHECK_EQ(snap1.groups.size(), (size_t)0);
    CHECK_EQ(one.pc.size(), 8);
    one.pc.clear();
}

RAD_TEST_MAIN()
