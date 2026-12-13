/* rank_cards_test.cpp -- the pairing of tensor-parallel ranks with cards core/rank_cards.h makes
 * when `expert-split` gives the ranks uneven runs of experts.
 *
 * The claim is that the ranks with the most experts end up on the widest links, and that nothing
 * moves otherwise: an even split, equal links, a split already paired, an unknown link, mixed
 * chips or VRAM, or a list that does not fit all keep the order the cards were given in. A rank
 * that moves is one that sat on the wrong class of link; the others keep their cards.
 */
#include "rad_test.h"

#include "rank_cards.h"

#include <string>
#include <vector>

namespace {

/* Rated rates as bring-up reads them: Gen5 x8, Gen5 x4 (an M.2 adapter), Gen4 x4 (a chipset slot). */
const int64_t kX8 = rad_link_rate("32.0 GT/s PCIe", 8);
const int64_t kX4 = rad_link_rate("32.0 GT/s PCIe", 4);
const int64_t kG4X4 = rad_link_rate("16.0 GT/s PCIe", 4);

std::vector<RankCard> cards(std::vector<int64_t> links, const std::string& chip = "gfx1201 34208743424") {
    std::vector<RankCard> v;
    for (int64_t l : links) v.push_back({ l, chip });
    return v;
}

/* "0,2,1": the card each rank takes, so a mismatch prints. */
std::string order(const std::string& split, const std::vector<RankCard>& c) {
    std::string s;
    for (int x : rad_rank_cards(split, c)) s += (s.empty() ? "" : ",") + std::to_string(x);
    return s;
}

}  /* namespace */

/* The rate is tenths of GT/s times lanes, and an unreadable speed or width is unknown, which keeps
 * the given order further down. */
TEST(a_link_rate_is_its_rated_speed_times_its_width) {
    CHECK_EQ(kX8, (int64_t)2560);
    CHECK_EQ(kX4, (int64_t)1280);
    CHECK_EQ(kG4X4, (int64_t)640);
    CHECK_EQ(rad_link_rate("2.5 GT/s PCIe", 1), (int64_t)25);
    CHECK_EQ(rad_link_rate("", 8), (int64_t)-1);
    CHECK_EQ(rad_link_rate("Unknown", 8), (int64_t)-1);
    CHECK_EQ(rad_link_rate("32.0 GT/s PCIe", -1), (int64_t)-1);
}

/* Three cards, the middle one on an x4 adapter, split 156,156,72: rank 1 would stream its off-card
 * experts over the x4. Rank 2's 72 fit in VRAM, so it takes the x4 card and rank 1 the x8 one; rank
 * 0 already sits on an x8 and keeps it. */
TEST(the_heaviest_ranks_take_the_widest_links) {
    CHECK_EQ(order("156,156,72", cards({ kX8, kX4, kX8 })), std::string("0,2,1"));
    CHECK_EQ(order("156,156,72", cards({ kG4X4, kX8, kX8 })), std::string("2,1,0"));
    CHECK_EQ(order("200,56", cards({ kX4, kX8 })), std::string("1,0"));
}

/* With an even split every rank streams the same, so no card is better for any of them. */
TEST(an_even_split_keeps_the_given_order) {
    CHECK_EQ(order("128,128,128", cards({ kX8, kX4, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("", cards({ kX8, kX4, kX8 })), std::string("0,1,2"));
}

/* Equal links are interchangeable: the split decides nothing about the cards. */
TEST(equal_links_keep_the_given_order) {
    CHECK_EQ(order("156,156,72", cards({ kX8, kX8, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("72,156,156", cards({ kX4, kX4, kX4 })), std::string("0,1,2"));
}

/* A deployment that already put its light rank on the narrow card is left as it was, whichever
 * position that rank has. */
TEST(a_split_already_paired_is_left_alone) {
    CHECK_EQ(order("156,156,72", cards({ kX8, kX8, kX4 })), std::string("0,1,2"));
    CHECK_EQ(order("72,156,156", cards({ kX4, kX8, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("156,72,156", cards({ kX8, kG4X4, kX8 })), std::string("0,1,2"));
}

/* Only the ranks on the wrong class of link move: here rank 3 (60) and rank 1 trade cards, and
 * ranks 0 and 2 keep theirs, though all three heavy ranks tie. */
TEST(only_the_ranks_on_the_wrong_link_move) {
    CHECK_EQ(order("100,100,100,60", cards({ kX8, kX4, kX8, kX8 })), std::string("0,3,2,1"));
    CHECK_EQ(order("100,100,60,60", cards({ kX4, kX8, kX8, kX4 })), std::string("2,1,0,3"));
}

/* A rank's work is the same on any card only if the cards are the same chip with the same VRAM,
 * and an unknown link cannot be ranked: either keeps the given order. */
TEST(mixed_cards_or_an_unknown_link_keep_the_given_order) {
    std::vector<RankCard> c = cards({ kX8, kX4, kX8 });
    c[2].chip = "gfx1200 17095983104";
    CHECK_EQ(order("156,156,72", c), std::string("0,1,2"));
    c = cards({ kX8, kX4, kX8 });
    c[0].chip = "gfx1201 25769803776";
    CHECK_EQ(order("156,156,72", c), std::string("0,1,2"));
    CHECK_EQ(order("156,156,72", cards({ kX8, kX4, -1 })), std::string("0,1,2"));
    CHECK_EQ(order("156,156,72", cards({ kX8, kX4, kX8 }, "")), std::string("0,1,2"));
}

/* A list that does not give one count a card is the architecture's to refuse; here it moves
 * nothing. */
TEST(a_list_that_does_not_fit_keeps_the_given_order) {
    CHECK_EQ(order("156,156", cards({ kX8, kX4, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("156,156,72,0", cards({ kX8, kX4, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("156;156;72", cards({ kX8, kX4, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("a,b,c", cards({ kX8, kX4, kX8 })), std::string("0,1,2"));
    CHECK_EQ(order("156", cards({ kX8 })), std::string("0"));
}

/* Whatever the inputs, every card is taken exactly once. */
TEST(every_card_is_taken_once) {
    const std::vector<std::vector<int64_t>> links = {
        { kX8, kX4, kX8, kG4X4 }, { kG4X4, kX4, kX8, kX8 }, { kX4, kX4, kX8, kX8 }, { kX8, kG4X4, kX4, kX8 } };
    const char* splits[] = { "96,64,64,32", "32,64,96,64", "64,64,64,64", "100,60,60,36", "36,100,60,60" };
    for (const auto& l : links)
        for (const char* s : splits) {
            std::vector<int> o = rad_rank_cards(s, cards(l));
            std::vector<int> seen(o.size(), 0);
            for (int x : o) {
                REQUIRE(x >= 0 && x < (int)o.size());
                ++seen[(size_t)x];
            }
            for (int n : seen) CHECK_EQ(n, 1);
        }
}

RAD_TEST_MAIN()
