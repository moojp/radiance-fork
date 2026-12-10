/* pool_test.cpp -- the byte pool and the multi-victim placement policy (core/place/pool.h).
 *
 * The placement A/B has two arms: the shipped slab-per-class (one swap, same size, "a swap stays
 * in its class") and a byte pool per projection, where a u6 expert may evict one u2 and one u3.
 * These cases pin the pool half before it is wired into the mover:
 *   - best fit, not first fit: the tightest run, so the big holes survive for the big units;
 *   - release coalesces both ways (a freed block joins its neighbours, so the pool does not
 *     fragment into crumbs);
 *   - the policy's victim count follows the bytes, not the units: zero when a shadow slot holds
 *     the candidate, one or more as the candidate's stride grows;
 *   - the guard: a pool cannot trade a hot unit for a nearly-as-hot one, and never evicts a pinned
 *     unit, so a resident set cannot be traded against itself.
 *
 * Registered by the tests/CMakeLists.txt *_test.cpp glob (since the 2.8.0 test consolidation);
 * run standalone: `bin/rad-test-one.sh <tree> pool_test`.
 */
#include "rad_test.h"

#include "place/pool.h"

#include <vector>

using namespace rad;

TEST(a_pool_allocates_best_fit_and_splits) {
    BytePool p;
    p.reset(1 << 20, 256);
    CHECK_EQ(p.capacity(), (int64_t)1 << 20);
    CHECK_EQ(p.free_bytes(), (int64_t)1 << 20);

    int64_t a = -1, b = -1, c = -1;
    REQUIRE(p.allocate(64 << 10, &a));
    REQUIRE(p.allocate(64 << 10, &b));
    REQUIRE(p.allocate(64 << 10, &c));
    CHECK_EQ(a, (int64_t)0);
    CHECK_EQ(b, 64 << 10);
    CHECK_EQ(c, 128 << 10);
    CHECK_EQ(p.used(), 3 * (64 << 10));

    /* Free the middle: a best fit puts the next same-size block there, not at the end. */
    REQUIRE(p.release(b));
    int64_t d = -1;
    REQUIRE(p.allocate(64 << 10, &d));
    CHECK_EQ(d, b);

    /* A block larger than any free run is refused. */
    int64_t big = -1;
    CHECK(!p.allocate(p.free_bytes() + 1, &big));
}

TEST(a_pool_coalesces_both_ways_on_release) {
    BytePool p;
    p.reset(256 << 10, 256);
    int64_t a = -1, b = -1, c = -1;
    REQUIRE(p.allocate(64 << 10, &a));   /* 0 */
    REQUIRE(p.allocate(64 << 10, &b));   /* 64k */
    REQUIRE(p.allocate(64 << 10, &c));   /* 128k */
    CHECK_EQ(p.blocks().size(), (size_t)4);   /* three used + the tail */

    /* Free the middle, then a neighbour: they must merge into one 128k run. */
    REQUIRE(p.release(b));
    REQUIRE(p.release(a));
    int64_t x = -1;
    REQUIRE(p.allocate(128 << 10, &x));   /* fits only if a and b merged */
    CHECK_EQ(x, (int64_t)0);

    /* Free all three regions; the pool is one block again, with nothing fragmented. */
    REQUIRE(p.release(x));
    REQUIRE(p.release(c));
    CHECK_EQ(p.blocks().size(), (size_t)1);
    CHECK_EQ(p.fragmented(), (int64_t)0);
    CHECK_EQ(p.free_bytes(), p.capacity());
}

TEST(fragmentation_is_what_the_largest_run_cannot_take) {
    BytePool p;
    p.reset(256 << 10, 256);
    int64_t k[4] = { 0, 0, 0, 0 };
    for (int64_t& v : k) REQUIRE(p.allocate(32 << 10, &v));
    /* Two non-adjacent holes, 0-32k and 64-96k, plus the 128k tail (blocks 0..128k are used). */
    REQUIRE(p.release(k[0]));
    REQUIRE(p.release(k[2]));
    CHECK_EQ(p.free_bytes(), (int64_t)(32 << 10) * 6);
    CHECK_EQ(p.largest_free(), (int64_t)(128 << 10));
    CHECK_EQ(p.fragmented(), (int64_t)(64 << 10));
    /* 160k is free in total but no single run holds it. */
    int64_t big = -1;
    CHECK(!p.allocate(160 << 10, &big));
    /* 128k does, in the tail. */
    int64_t fits = -1;
    REQUIRE(p.allocate(128 << 10, &fits));
    CHECK_EQ(fits, (int64_t)128 << 10);
}

TEST(a_pool_swap_evicts_as_many_units_as_the_bytes_need) {
    /* Three rates resident (u2, u3, u4) and a hot u6 candidate, with a pool holding 4 MiB free.
     * u6 is 8 MiB in this arithmetic, so 4 MiB more must come from victims. */
    const int64_t MiB = 1 << 20;
    std::vector<PoolUnit> u = {
        { 0, 2 * MiB, 1.0f, true, false },   /* coldest resident */
        { 1, 3 * MiB, 2.0f, true, false },
        { 2, 4 * MiB, 3.0f, true, false },   /* hottest resident */
        { 3, 8 * MiB, 9.0f, false, false },  /* the candidate (u6) */
    };
    PoolParams p;
    PoolSwap s;
    REQUIRE(pick_pool_swap(u, 4 * MiB, p, &s));
    CHECK_EQ(s.promote, 3);
    /* 4 free + 2 + 3 = 9 MiB fits; two victims, exactly as the bytes need. */
    REQUIRE_EQ(s.victims.size(), (size_t)2);
    CHECK_EQ(s.victims[0], 0);
    CHECK_EQ(s.victims[1], 1);
    CHECK_EQ(s.freed_bytes, 5 * MiB);

    /* A shadow slot already holds it: no victims at all. */
    PoolSwap t;
    REQUIRE(pick_pool_swap(u, 8 * MiB, p, &t));
    CHECK_EQ(t.promote, 3);
    CHECK(t.victims.empty());

    /* Pinned residents are never victims: with only a pinned unit resident, the swap is refused. */
    std::vector<PoolUnit> u2 = {
        { 0, 4 * MiB, 0.1f, true, true },
        { 1, 8 * MiB, 9.0f, false, false },
    };
    PoolSwap w;
    CHECK(!pick_pool_swap(u2, 0, p, &w));
}

TEST(a_pool_swap_respects_the_guard_and_the_ranking) {
    const int64_t MiB = 1 << 20;
    PoolParams p;   /* hysteresis 1.25, min_gain 1.5 */
    std::vector<PoolUnit> u = {
        { 0, 8 * MiB, 8.0f, true, false },
        { 1, 8 * MiB, 8.0f, false, false },   /* not 1.25 hot enough over the victim */
    };
    PoolSwap s;
    CHECK(!pick_pool_swap(u, 0, p, &s));

    /* Cold enough: one same-size victim, and the hottest non-resident wins over a cooler one. */
    u[0].heat = 1.0f;
    u.push_back({ 2, 8 * MiB, 2.0f, false, false });
    PoolSwap t;
    REQUIRE(pick_pool_swap(u, 0, p, &t));
    CHECK_EQ(t.promote, 1);
    REQUIRE_EQ(t.victims.size(), (size_t)1);
    CHECK_EQ(t.victims[0], 0);
    CHECK_EQ(t.freed_bytes, 8 * MiB);
}

RAD_TEST_MAIN()
