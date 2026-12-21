/* philox_dist_test -- CPU-side distribution check of abi/rad_philox.h's normal stream.
 * The er_sde golden parity test uses radiance's own noise on both sides, so it can never see a
 * wrong distribution; this checks the stream itself: mean, variance, skew, kurtosis, the
 * cos/sin pairing correlation, and lag-1 autocorrelation over several seeds. */
#include "rad_philox.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

int main() {
    const uint64_t seeds[] = { 20261217u, 0xDEADBEEFCAFEULL, 1ULL, 0xFFFFFFFFFFFFFFFFULL };
    const size_t N = 1u << 22; /* 4.2M elements per seed */
    double worst_dev = 0.0;
    for (uint64_t sd : seeds) {
        std::vector<float> x(N);
        for (size_t i = 0; i < N; ++i) x[i] = rad_philox_normal(sd, i);
        double s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        for (size_t i = 0; i < N; ++i) {
            s1 += x[i]; s2 += (double)x[i] * x[i];
            s3 += (double)x[i] * x[i] * x[i]; s4 += (double)x[i] * x[i] * x[i] * x[i];
        }
        double mean = s1 / N, var = s2 / N - mean * mean;
        double skew = (s3 / N - 3 * mean * s2 / N + 2 * mean * mean * mean) / std::pow(var, 1.5);
        double kurt = (s4 / N - 4 * mean * s3 / N + 6 * mean * mean * s2 / N - 3 * mean * mean * mean * mean) / (var * var);
        /* Pairing correlation: element 4g vs 4g+1, the first of the two cos/sin pairs a group of
         * four carries (rad_philox_normal puts cos on an even j and sin on the odd one), plus lag-1
         * over the whole stream. The statistic correlates genuinely adjacent draws; it does not
         * check every pair of a group. */
        double pc = 0, lag1 = 0, m1 = 0, m2 = 0;
        for (size_t g = 0; g + 1 < N; g += 2) pc += (double)x[g] * x[g + 1];
        pc /= (N / 2);
        for (size_t i = 0; i + 1 < N; ++i) { lag1 += (double)x[i] * x[i + 1]; m1 += x[i]; m2 += x[i + 1]; }
        lag1 = lag1 / (N - 1) - (m1 / (N - 1)) * (m2 / (N - 1));
        printf("seed %016llx: mean %+.5f var %.5f skew %+.4f kurt %+.4f pair_corr %+.5f lag1_corr %+.5f\n",
               (unsigned long long)sd, mean, var, skew, kurt, pc, lag1);
        worst_dev = std::max(worst_dev, std::fabs(var - 1.0));
        /* The variance is in the gate too: it is the statistic that catches a Box-Muller scaled by
         * the wrong constant, which skew and kurtosis would not. */
        if (std::fabs(mean) > 0.01 || std::fabs(var - 1.0) > 0.01 || std::fabs(skew) > 0.05 ||
            std::fabs(kurt - 3.0) > 0.1 || std::fabs(pc) > 0.01 || std::fabs(lag1) > 0.01) {
            printf("  ^^ OUT OF TOLERANCE\n");
            return 1;
        }
    }
    printf("worst var deviation from 1.0: %.6f\n", worst_dev);
    printf("PHILOX DIST OK\n");
    return 0;
}