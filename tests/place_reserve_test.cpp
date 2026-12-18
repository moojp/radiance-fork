/* place_reserve_test.cpp -- the expert slab's standing working reserve, and the two default-off
 * flags that trim it (--place-shadow-slots, --place-turnover-floor).
 *
 * A rank that holds most of its experts in the host pool pays for the reserve in resident experts
 * not held: the shadow slots out of the weights budget, and the turnover floor out of the loan.
 * The flags move slots from the reserve to residents. Placement only: no kernel, scale or output
 * byte changes. What these tests keep honest:
 *
 *   Off      a Config that names neither flag plans and initialises exactly as it did before
 *   Trimmed  a smaller shadow count is charged to the budget and buys residents with the
 *            difference; the mover's idle kept-free count follows the floor
 *   Ceiling  a trimmed shadow keeps the most turnover slots a burst of swaps can get back, since
 *            that is what the flag's `starved_slab` cost depends on
 *   Parsed   the flags reach the Config, and what is out of range is refused
 *
 * Its own file, not tests/place_test.cpp, which other open branches edit.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "device/device.h"
#include "mem/pools.h"
#include "place/mover.h"
#include "place/planner.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t MiB = 1024 * 1024;
constexpr int64_t KiB = 1024;

const RadKernelInfo g_dev_info = { "fake_dev", "gemm", "gemm", "", "", "",
                                   RAD_DOMAIN_DEVICE, 0, nullptr, 0, nullptr, 0,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
KernelRow g_dev_row;

/* One routed layer of `n` experts of `each` bytes and a small token table, as place_test's
 * build_moe declares them: the experts are the only conditional units, so they are the one
 * movable slab class. */
struct Moe {
    Program prog;

    Moe(int n, int64_t each) {
        g_dev_row.info = &g_dev_info;
        prog.weights.resize(1);        /* index 0 is the sentinel */
        prog.ctx.rank = 0;
        prog.ctx.world_size = 1;
        const rad_weight m = weight("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1);
        op("embed", {m});
        for (int e = 0; e < n; ++e)
            op("moe_gemm", {weight("blk.0.ffn_gate_exps." + std::to_string(e) + ".weight", each,
                                   RAD_ACCESS_CONDITIONAL, 0, e)});
    }

    rad_weight weight(const std::string& name, int64_t bytes, int access, int32_t layer,
                      int32_t expert) {
        WeightInfo w;
        w.name = name;
        w.decl.dtype = RAD_U8;
        w.decl.rank = 1;
        w.decl.shape[0] = bytes;
        w.decl.access = access;
        w.decl.shard = RAD_SHARD_NONE;
        w.decl.group.layer = layer;
        w.decl.group.expert = expert;
        w.logical_bytes = bytes;
        w.align = RAD_ALIGN_UNIT;
        prog.weights.push_back(w);
        return (rad_weight)(prog.weights.size() - 1);
    }

    void op(const std::string& name, const std::vector<rad_weight>& ws) {
        OpInfo o;
        o.op = name;
        o.index = (int32_t)prog.ops.size();
        o.weights = ws;
        Band b;
        b.hi = 1 << 20;
        b.dom[RAD_DOMAIN_DEVICE].row = &g_dev_row;
        b.miss[RAD_DOMAIN_HOST] = "no host kernel for this geometry";
        o.bands.push_back(b);
        for (rad_weight w : ws) {
            WeightInfo& wi = prog.weights[w];
            if (wi.first_use_op < 0) wi.first_use_op = o.index;
            wi.last_use_op = o.index;
        }
        prog.ops.push_back(o);
    }
};

/* 512 experts of 256 KiB (128 MiB) against a 64 MiB weights budget: about 220 stay resident, so
 * the quarter-of-the-slab cap does not bind and the shadow count is the flag's, whatever it is. */
constexpr int kExperts = 512;
constexpr int64_t kExpertBytes = 256 * KiB;

Config tiered(int64_t shadow_slots = 0) {
    Config c;
    c.placement = "expert_tiered";
    c.vram_weights_mib = 64;
    c.host_pool_mib = 256;
    c.place_shadow_slots = shadow_slots;
    return c;
}

int run_plan(const Moe& m, const Config& c, Plan* p) {
    PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
    return Planner(in).plan(p);
}

const SlabClass* expert_class(const Plan& p) {
    for (const SlabClass& sc : p.classes)
        if (sc.movable) return &sc;
    return nullptr;
}

int64_t residents(const Plan& p) {
    int64_t n = 0;
    for (const MoveUnit& mu : p.units)
        if (mu.expert >= 0 && mu.tier == Tier::VRAM) ++n;
    return n;
}

/* Every decision as one string, so two plans that differ anywhere differ here. */
std::string digest(const Moe& m, const Plan& p) {
    std::string s = fmt("strategy=%s dynamic=%d\n", strategy_name(p.strategy), (int)p.dynamic);
    for (const SlabClass& sc : p.classes)
        s += fmt("class %s stride=%lld slots=%lld shadow=%lld stage=%lld\n", sc.name.c_str(),
                 (long long)sc.stride, (long long)sc.n_slots, (long long)sc.n_shadow,
                 (long long)sc.n_stage);
    for (rad_weight w = 1; (size_t)w < m.prog.weights.size(); ++w)
        s += fmt("%s tier=%s site=%s slot=%d\n", m.prog.weights[w].name.c_str(),
                 tier_name(p.weight[w].tier), site_name(p.weight[w].site),
                 (int)p.weight[w].slab_slot);
    return s;
}

int parse(std::initializer_list<const char*> v, Config* c) {
    std::vector<std::string> args{ "--model", "/m/x.rad" };
    args.insert(args.end(), v.begin(), v.end());
    Argv a(std::move(args));
    return config_parse(a.argc(), a.argv.data(), c);
}

}  /* namespace */

/* ================================================================== the planner */

/* Naming the default count is naming nothing: the plan is the one a Config that leaves the flag
 * alone gets, byte for byte. */
TEST(a_default_shadow_count_plans_as_before) {
    Moe m(kExperts, kExpertBytes);
    Plan off, named, over;
    CHECK_OK(run_plan(m, tiered(0), &off));
    CHECK_OK(run_plan(m, tiered(RAD_PLACE_SHADOW_SLOTS), &named));
    /* More than the default is clamped to it: the flag only trims. */
    CHECK_OK(run_plan(m, tiered(1000), &over));
    const SlabClass* sc = expert_class(off);
    REQUIRE(sc != nullptr);
    CHECK_EQ(sc->n_shadow, (int64_t)RAD_PLACE_SHADOW_SLOTS);
    CHECK(residents(off) > 4 * RAD_PLACE_SHADOW_SLOTS);     /* the quarter-of-the-slab cap is idle */
    CHECK(digest(m, off) == digest(m, named));
    CHECK(digest(m, off) == digest(m, over));
}

/* A trimmed count is charged to the weights budget, so what it frees is resident experts: the
 * shadow slots given up, each a stride, come back as residents within the same budget. */
TEST(a_trimmed_shadow_count_is_spent_on_resident_experts) {
    Moe m(kExperts, kExpertBytes);
    Plan off, trim;
    CHECK_OK(run_plan(m, tiered(0), &off));
    CHECK_OK(run_plan(m, tiered(8), &trim));
    const SlabClass* a = expert_class(off);
    const SlabClass* b = expert_class(trim);
    REQUIRE(a != nullptr);
    REQUIRE(b != nullptr);
    CHECK_EQ(a->n_shadow, (int64_t)RAD_PLACE_SHADOW_SLOTS);
    CHECK_EQ(b->n_shadow, (int64_t)8);
    CHECK_EQ(a->stride, b->stride);
    const int64_t gave = a->n_shadow - b->n_shadow;        /* 24 slots */
    /* The 24 slots are a stride each; the plan fills them with residents, to within the one the
     * budget's rounding can take back. */
    CHECK(residents(trim) >= residents(off) + gave - 1);
    CHECK(residents(trim) <= residents(off) + gave);
    /* Still fits: residents, the shadow slots and the ring are inside the budget. */
    CHECK(trim.fits());
    CHECK(trim.totals.bytes[(int)Tier::VRAM] + trim.slab_overhead <= trim.vram_budget);
    CHECK(trim.slab_overhead < off.slab_overhead);
}

/* ================================================================== the mover */

namespace {
struct Idle {
    Moe  m{ kExperts, kExpertBytes };
    Plan plan;
    Mover mover;

    int init(int64_t plan_shadow, const MoverConfig& mc) {
        RAD_TRY(run_plan(m, tiered(plan_shadow), &plan));
        return mover.init(m.prog, plan, mc);
    }
};

MoverConfig adaptive(int floor = RAD_PLACE_SHADOW_SLOTS, int shadow_ref = 0) {
    MoverConfig mc;
    mc.turnover_adaptive = true;
    mc.turnover_floor = floor;
    mc.shadow_ref = shadow_ref;
    return mc;
}
}  /* namespace */

/* Off, the kept-free slots start at the default floor, 32 a class, out of the loan, and a burst
 * can take back all of RAD_PLACE_TURNOVER_SLOTS. */
TEST(the_default_floor_and_ceiling_are_unchanged) {
    Idle r;
    CHECK_OK(r.init(0, adaptive()));
    REQUIRE(expert_class(r.plan) != nullptr);
    CHECK_EQ(r.mover.turnover_now(), (int64_t)RAD_PLACE_SHADOW_SLOTS);
    CHECK_EQ(r.mover.turnover_slots(), (int64_t)RAD_PLACE_TURNOVER_SLOTS);
    /* A MoverConfig that is not adaptive is not touched by the floor at all. */
    Idle s;
    MoverConfig plain;
    plain.turnover_floor = 1;
    CHECK_OK(s.init(0, plain));
    CHECK_EQ(s.mover.turnover_now(), (int64_t)RAD_PLACE_TURNOVER_SLOTS);
}

/* --place-turnover-floor: the idle count is the floor, and the burst ceiling is where it was. */
TEST(a_lower_floor_keeps_fewer_slots_free_at_idle) {
    Idle r;
    CHECK_OK(r.init(0, adaptive(8)));
    CHECK_EQ(r.mover.turnover_now(), (int64_t)8);
    CHECK_EQ(r.mover.turnover_slots(), (int64_t)RAD_PLACE_TURNOVER_SLOTS);
    /* A floor above the ceiling is the ceiling, as before. */
    Idle t;
    CHECK_OK(t.init(0, adaptive(100000)));
    CHECK_EQ(t.mover.turnover_now(), (int64_t)RAD_PLACE_TURNOVER_SLOTS);
}

/* --place-shadow-slots: a plan trimmed to 8 shadow slots, told so, keeps the burst ceiling of
 * three steps of the move budget. Not told, the ceiling scales down with the shadow slots, which
 * is what a class the quarter-of-the-slab cap reduced wants. */
TEST(a_trimmed_shadow_keeps_the_turnover_ceiling) {
    Idle told;
    CHECK_OK(told.init(8, adaptive(8, 8)));
    CHECK_EQ(told.plan.classes[0].n_shadow + told.plan.classes[1].n_shadow, (int64_t)8);
    CHECK_EQ(told.mover.turnover_slots(), (int64_t)RAD_PLACE_TURNOVER_SLOTS);
    CHECK_EQ(told.mover.turnover_now(), (int64_t)8);
    Idle blind;
    CHECK_OK(blind.init(8, adaptive(8, 0)));
    CHECK_EQ(blind.mover.turnover_slots(),
             (int64_t)8 * RAD_PLACE_TURNOVER_SLOTS / RAD_PLACE_SHADOW_SLOTS);
}

/* ================================================================== the command line */

TEST(the_reserve_flags_parse_and_refuse_what_is_out_of_range) {
    Config d;
    CHECK_EQ(parse({}, &d), RAD_OK);
    CHECK_EQ(d.place_shadow_slots, 0ll);              /* off: the compiled-in 32 */
    CHECK_EQ(d.place_turnover_floor, -1ll);           /* off: the compiled-in 32 */

    Config c;
    CHECK_EQ(parse({ "--place-shadow-slots", "8", "--place-turnover-floor", "8" }, &c), RAD_OK);
    CHECK_EQ(c.place_shadow_slots, 8ll);
    CHECK_EQ(c.place_turnover_floor, 8ll);
    /* A floor of none is a choice, not the default. */
    Config z;
    CHECK_EQ(parse({ "--place-turnover-floor", "0" }, &z), RAD_OK);
    CHECK_EQ(z.place_turnover_floor, 0ll);

    /* The flag only trims: more than the planner's own count, or a negative one, is refused. */
    Config bad;
    CHECK(parse({ "--place-shadow-slots", "33" }, &bad) != RAD_OK);
    CHECK(parse({ "--place-shadow-slots", "-1" }, &bad) != RAD_OK);
    CHECK(parse({ "--place-turnover-floor", "-2" }, &bad) != RAD_OK);
    CHECK(parse({ "--place-turnover-floor", "x" }, &bad) != RAD_OK);
}
