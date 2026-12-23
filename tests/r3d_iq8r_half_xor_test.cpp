// CPU model of the narrow IQ8R K walk. Check group order and scale boundaries.
#include "r3dh_iq8r_half_xor.h"
#include <cstdio>
#include <utility>
#include <vector>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

// Model one wave's group walk. Returns the sequence of (k0, gabs) the kernel would use.
static std::vector<std::pair<int,int>> walk(int K, int SK, int ks, int ns, bool half_xor) {
    const int Kb = K / SK, kbase = ks * Kb, ngroups = Kb / 128, UG = 2;
    const int flip = r3dh_half_xor_flip(half_xor, 256, 4, kbase, ngroups, ns, ks);
    std::vector<std::pair<int,int>> out;
    for (int g = 0; g < ngroups; ++g)
        out.emplace_back((g ^ flip) * 128, (kbase / 128 + g) / UG);
    return out;
}

int main() {
    // Gate: only M == 64 with SB == 256.
    CHECK(r3dh_half_xor_opt_in(64, 256));
    for (int M : {1, 16, 32, 48, 63, 65, 128}) CHECK(!r3dh_half_xor_opt_in(M, 256));
    CHECK(!r3dh_half_xor_opt_in(64, 128));
    CHECK(!r3dh_half_xor_opt_in(63, 128));
    CHECK(!r3dh_half_xor_opt_in(65, 128));

    // Flip predicate: SB/MT guards, 256-alignment, even ngroups, (ns>>4)^ks parity.
    CHECK(r3dh_half_xor_flip(false, 256, 4, 0, 4, 0, 0) == 0);
    CHECK(r3dh_half_xor_flip(true, 128, 4, 0, 4, 0, 0) == 0);
    CHECK(r3dh_half_xor_flip(true, 256, 3, 0, 4, 0, 0) == 0);
    CHECK(r3dh_half_xor_flip(true, 256, 4, 128, 4, 0, 0) == 0);   // kbase not 256-aligned
    CHECK(r3dh_half_xor_flip(true, 256, 4, 0, 3, 0, 0) == 0);     // odd ngroups: partial pair
    CHECK(r3dh_half_xor_flip(true, 256, 4, 0, 4, 0, 0) == 0);
    CHECK(r3dh_half_xor_flip(true, 256, 4, 0, 4, 16, 0) == 1);    // column tile 1
    CHECK(r3dh_half_xor_flip(true, 256, 4, 0, 4, 0, 1) == 1);     // split 1
    CHECK(r3dh_half_xor_flip(true, 256, 4, 0, 4, 16, 1) == 0);    // parity cancels
    CHECK(r3dh_half_xor_flip(true, 256, 4, 256, 2, 16, 0) == 1);  // aligned split start

    // Walk invariants for unsplit and split launches.
    for (int SK : {1, 2, 4}) {
        for (int K : {512, 1024, 2048}) {
            if (K % (256 * SK)) continue;
            for (int ks = 0; ks < SK; ++ks)
            for (int ns : {0, 16, 32, 48, 64}) {
                auto w = walk(K, SK, ks, ns, true);
                const int Kb = K / SK;
                std::vector<int> seen(Kb / 128, 0);
                for (auto [k0, gabs] : w) {
                    CHECK(k0 >= 0 && k0 + 128 <= Kb);          // stays in this split
                    ++seen[k0 / 128];
                    // gabs comes from the unflipped group: both halves of a pair share it.
                    CHECK(gabs == (ks * Kb / 128 + (k0 / 128 & ~1)) / 2);
                }
                for (int s : seen) CHECK(s == 1);               // bijection over the split
                // Fold count: one per 256-K pair, in ascending gabs order.
                int last = -1;
                for (size_t i = 0; i + 1 < w.size(); i += 2) {
                    CHECK(w[i].second == w[i + 1].second);
                    CHECK(w[i].second > last); last = w[i].second;
                }
                // Unopted walk is the identity.
                auto plain = walk(K, SK, ks, ns, false);
                for (size_t i = 0; i < plain.size(); ++i) CHECK(plain[i].first == (int)i * 128);
            }
        }
    }

    // Odd ngroups (K not a whole number of 256 pairs per split): flip disabled, identity walk.
    {
        auto w = walk(384, 1, 0, 16, true);  // ngroups 3
        CHECK(w.size() == 3 && w[0].first == 0 && w[1].first == 128 && w[2].first == 256);
    }

    // Compare paired int32 dot products before the floating scale fold. Make the
    // two halves asymmetric so swapping just one operand would change the result.
    for (int ks = 0; ks < 2; ++ks) {
        for (int ns : {0, 16}) {
            auto plain = walk(2048, 2, ks, ns, false);
            auto flipped = walk(2048, 2, ks, ns, true);
            auto dot = [](int a, int w) {
                int sum = 0;
                for (int i = 0; i < 128; ++i)
                    sum += ((a + i) % 251 - 125) * ((w + i) % 241 - 120);
                return sum;
            };
            for (size_t i = 0; i < plain.size(); i += 2) {
                const int a = plain[i].first, b = plain[i + 1].first;
                const int x = flipped[i].first, y = flipped[i + 1].first;
                CHECK(dot(a, a) + dot(b, b) == dot(x, x) + dot(y, y));
                CHECK(dot(a, a) + dot(b, b) != dot(a, b) + dot(b, a));
            }
        }
    }

    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("r3d_iq8r_half_xor_test: ok\n");
    return 0;
}
