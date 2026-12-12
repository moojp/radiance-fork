/* r2d_tile64.h -- the 64 x 64 output tile every bf16 GEMM in libr2d is built on.
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, f32 accumulation in ascending k, one narrowing per output
 *
 * 128 threads = 4 waves. Block tile 64 x 64, wave tile 32 x 32 (wave w: 32 rows at w>>1, 32
 * columns at w&1). Inside a wave the lanes are 8 rows x 4 columns, and a lane holds 4 rows
 * (lr + 8i) by 8 columns (lc + 4j) of that quarter: 32 f32 accumulators. Every output is owned by
 * one lane for the whole K, so the accumulation is a serial chain in ascending k -- libref's
 * definition -- with no cross-lane reduction anywhere.
 *
 * The stage stride is 20 dwords: 16 dwords of 32 bf16 plus 4 of padding. Rows land on banks
 * 20*i apart, whose low five bits are distinct for the 8 rows a lane group reads, so neither the
 * activation nor the weight fetch replays.
 *
 * A K tail stages zeros, and a zero product added to the chain is exact, so K need not be a
 * multiple of the tile.
 *
 * The tiling is three pieces so that a GEMM whose activation rows are gathered rather than strided
 * (moe_gemm) is the same tile over a different row source: `stage64` fills one LDS plane from a row
 * source, `tile64_mac` runs one K stage's products, `Ep` is the store. `tile64_kernel` is what the
 * three add up to for a dense operand, and it is what gemm_nt and gemm_nt_bias launch.
 *
 * Rows a source has no pointer for stage zeros, so a row outside the operand, or one the caller
 * says contributes nothing, costs the LDS traffic of a tile and no global read.
 *
 * `Ep` is the store: `uint16_t ep(int m, int n, float acc)` returns the bf16 the output holds, so
 * gemm_nt's store (one narrowing) and gemm_nt_bias's (bias, activation, residual, each rounded as
 * a separate tensor would be) are the same kernel over one arithmetic core. It runs in the thread
 * that owns the element, which is what lets a residual be the output's own memory.
 */
#ifndef R2D_TILE64_H
#define R2D_TILE64_H

#include "r2d_common.h"

namespace r2d {

constexpr int kTileThreads = 128;
constexpr int kTileKC        = 32;          /* bf16 per K stage */
constexpr int kTilePad       = kTileKC / 2 + 4;
constexpr int kTileTM        = 64;
constexpr int kTileTN        = 64;

/* One plane of a K stage: rows `k0 + 0 .. k0 + kTileKC` of the operand, from `row(i)` -- the base
 * of the stage's row i, or nullptr for a row of zeros. Sixteen-byte chunks where the geometry
 * allows one, else the scalar tail. */
template <bool ALIGNED16, int NROW, class RowFn>
__device__ __forceinline__ void stage64(uint32_t (&s)[NROW][kTilePad], RowFn row, int k0, int K,
                                       int tid) {
    constexpr int kUnits = kTileKC / 8;         /* 4 eight-element units a row */
    constexpr int kTotal = NROW * kUnits;
    for (int idx = tid; idx < kTotal; idx += kTileThreads) {
        const int r  = idx / kUnits;
        const int c8 = idx % kUnits;
        const int k  = k0 + c8 * 8;
        const uint16_t* __restrict__ p = row(r);
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        if (p && k < K) {
            p += k;
            if (k + 8 <= K && ALIGNED16) {
                const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
                d0 = v.x; d1 = v.y; d2 = v.z; d3 = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = (k + 2 * i < K) ? ldg_u16(p + 2 * i) : 0u;
                    const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(p + 2 * i + 1) : 0u;
                    const uint32_t d = lo | (hi << 16);
                    if (i == 0) d0 = d; else if (i == 1) d1 = d;
                    else if (i == 2) d2 = d; else d3 = d;
                }
            }
        }
        s[r][c8 * 4 + 0] = d0;
        s[r][c8 * 4 + 1] = d1;
        s[r][c8 * 4 + 2] = d2;
        s[r][c8 * 4 + 3] = d3;
    }
}

/* One K stage's products, into the lane's 4 x 8 quarter of the wave's 32 x 32: `qm`/`qn` are the
 * wave's corner in the tile and `lr`/`lc` the lane's in the wave. */
__device__ __forceinline__ void tile64_mac(const uint32_t (&sA)[kTileTM][kTilePad],
                                           const uint32_t (&sB)[kTileTN][kTilePad],
                                           int qm, int qn, int lr, int lc, float (&acc)[4][8]) {
#pragma unroll
    for (int s = 0; s < kTileKC / 8; ++s) {
        const int kc = s * 4;                   /* the stage's dword offset for this step */
        uint32_t aw[4][4];
        uint32_t bw[8][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sA[qm + lr + 8 * i][kc]);
            aw[i][0] = v.x; aw[i][1] = v.y; aw[i][2] = v.z; aw[i][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sB[qn + lc + 4 * j][kc]);
            bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float bv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = bf16w_lo(bw[j][d]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16w_lo(aw[i][d]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = bf16w_hi(bw[j][d]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16w_hi(aw[i][d]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
            }
        }
    }
}

/* The dense operand: row i of the tile is row mblk + i, and columns past M/N are zeros. */
template <bool ALIGNED16, class Ep>
__global__ __launch_bounds__(kTileThreads) R2D_WAVES(2) void tile64_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld, Ep ep) {
    __shared__ __align__(16) uint32_t sA[kTileTM][kTilePad];
    __shared__ __align__(16) uint32_t sB[kTileTN][kTilePad];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int lr   = lane & 7;                  /* 0..7  -- 4 rows each */
    const int lc   = lane >> 3;                 /* 0..3  -- 8 columns each */

    /* The tile's base, which the cooperatively loaded LDS planes are laid out from, and the wave's
     * own quarter of it, which this lane's accumulators cover. */
    const int mblk = (int)blockIdx.y * kTileTM;
    const int nblk = (int)blockIdx.x * kTileTN;
    const int qm   = (wave >> 1) * 32;          /* this wave's quarter, inside the tile */
    const int qn   = (wave & 1) * 32;
    const int m0   = mblk + qm;
    const int n0   = nblk + qn;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    auto row_a = [&](int r) -> const uint16_t* {
        const int m = mblk + r;
        return m < M ? A + (size_t)m * a_ld : nullptr;
    };
    auto row_b = [&](int r) -> const uint16_t* {
        const int n = nblk + r;
        return n < N ? B + (size_t)n * b_ld : nullptr;
    };

    for (int k0 = 0; k0 < K; k0 += kTileKC) {
        stage64<ALIGNED16, kTileTM>(sA, row_a, k0, K, tid);
        stage64<ALIGNED16, kTileTN>(sB, row_b, k0, K, tid);
        __syncthreads();
        tile64_mac(sA, sB, qm, qn, lr, lc, acc);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + lr + 8 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + lc + 4 * j;
            if (n < N) Y[(size_t)m * y_ld + n] = ep(m, n, acc[i][j]);
        }
    }
}

/* gemm_nt's store: the product alone. */
struct StorePlain {
    __device__ __forceinline__ uint16_t operator()(int, int, float acc) const {
        return f32_to_bf16(acc);
    }
};

/* ================================================================== the selectable tile
 *
 * `tile_kernel` is the tile above with two compile-time choices, which the bf16 GEMM rows
 * (gemm_nt's tiled arm and gemm_nt_bias) expose:
 *
 *   IMPL, the arithmetic, which the rows' `impl` tune axis selects:
 *     kImplDot2 (0): each K stage is staged as f16 pairs and folded by v_dot2_f32_f16, two MACs an
 *       instruction where the f32 chain spends a v_mul and a v_add on each (-ffp-contract=off) plus
 *       the bf16 widening. The widening is exact: a bf16 of magnitude in [2^-14, 65280] has seven
 *       mantissa bits and f16 ten, so the products are the reference's products; a product of two
 *       f16 fits f32 exactly; the instruction rounds a0*b0 + a1*b1 + acc once. The output differs
 *       from libref only by that fold's rounding (one rounding a pair where libref rounds twice),
 *       which moves well under 0.1% of outputs by one bf16 store step. Below 2^-14 an operand
 *       becomes an f16 subnormal (v_cvt_pkrtz truncates off its grid, flushes below 2^-24): an
 *       absolute error under 2^-24 an operand, as libr3d's bf16x2_to_f16x2 accounts. Above 65280
 *       the conversion does not round to infinity: v_cvt_pkrtz saturates to +-65504, silently. So
 *       every staged dword is tested, and a tile in which any operand is above 65280, infinite or
 *       NaN starts over on the f32 chain -- that tile is libref's arithmetic, bit for bit, and an
 *       Inf or NaN propagates as libref propagates it. The vote rides the stage's own barrier, so
 *       an in-range stage pays two integer ops a staged dword and a ballot.
 *     kImplF32 (1): the f32 chain of tile64_mac -- libref's bytes, bit for bit.
 *
 *   TM, the tile's height, 64 or 32 rows (2 * TM threads; the wave layout is unchanged, a wave
 *     still owns a 32 x 32 quarter, so TM = 32 is the top half of the 64-row tile). Each output
 *     is still one lane's chain in ascending k, so the height changes no bit of the result; it
 *     only stops a short M from paying for 64 rows: the rows past M stage zeros and multiply them.
 *     tile_rows_for() is the host's choice. */
constexpr int kImplDot2 = 0;
constexpr int kImplF32  = 1;

/* Bit 15 or 31 set iff that bf16 of the dword is above 65280 in magnitude, infinite or NaN: a
 * value f16's finite range does not hold exactly (0x477f is 65280, the largest bf16 not above
 * 65504). Both halves at once: a magnitude is at most 0x7fff, and 0x7fff + 0x3880 < 0x10000, so the
 * add carries into its own sign bit exactly when the magnitude is 0x4780 or more, never across. */
__device__ __forceinline__ uint32_t bf16x2_past_f16(uint32_t d) {
    return ((d & 0x7fff7fffu) + 0x38803880u) & 0x80008000u;
}

/* A dword of two bf16 as a dword of two f16; exact inside the range above. */
__device__ __forceinline__ uint32_t bf16x2_as_f16x2(uint32_t d) {
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(bf16w_lo(d), bf16w_hi(d)));
}

/* stage64 over NTHR threads; with F16, the plane is stored as f16 pairs and the return is nonzero
 * iff a staged value was out of f16's exact range (bf16x2_past_f16). */
template <bool ALIGNED16, int NROW, int NTHR, bool F16, class RowFn>
__device__ __forceinline__ uint32_t stage_rows(uint32_t (&s)[NROW][kTilePad], RowFn row, int k0, int K,
                                           int tid) {
    constexpr int kUnits = kTileKC / 8;
    constexpr int kTotal = NROW * kUnits;
    uint32_t past = 0u;
    for (int idx = tid; idx < kTotal; idx += NTHR) {
        const int r  = idx / kUnits;
        const int c8 = idx % kUnits;
        const int k  = k0 + c8 * 8;
        const uint16_t* __restrict__ p = row(r);
        uint32_t d[4] = { 0u, 0u, 0u, 0u };
        if (p && k < K) {
            p += k;
            if (k + 8 <= K && ALIGNED16) {
                const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = (k + 2 * i < K) ? ldg_u16(p + 2 * i) : 0u;
                    const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(p + 2 * i + 1) : 0u;
                    d[i] = lo | (hi << 16);
                }
            }
        }
        if constexpr (F16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                past |= bf16x2_past_f16(d[i]);
                d[i] = bf16x2_as_f16x2(d[i]);
            }
        }
        *(r2d_u32x4*)(&s[r][c8 * 4]) = r2d_u32x4{ d[0], d[1], d[2], d[3] };
    }
    return past;
}

/* tile64_mac for a tile of TMR rows: one K stage, f32 chain, the lane's 4 x 8 outputs. */
template <int TMR>
__device__ __forceinline__ void tile_mac_f32(const uint32_t (&sA)[TMR][kTilePad],
                                             const uint32_t (&sB)[kTileTN][kTilePad],
                                             int qm, int qn, int lr, int lc, float (&acc)[4][8]) {
#pragma unroll
    for (int s = 0; s < kTileKC / 8; ++s) {
        const int kc = s * 4;
        uint32_t aw[4][4];
        uint32_t bw[8][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sA[qm + lr + 8 * i][kc]);
            aw[i][0] = v.x; aw[i][1] = v.y; aw[i][2] = v.z; aw[i][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sB[qn + lc + 4 * j][kc]);
            bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float bv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = bf16w_lo(bw[j][d]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16w_lo(aw[i][d]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = bf16w_hi(bw[j][d]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16w_hi(aw[i][d]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
            }
        }
    }
}

/* The same stage over f16 pairs: one v_dot2_f32_f16 a (row, column, pair), k ascending. */
template <int TMR>
__device__ __forceinline__ void tile_mac_dot2(const uint32_t (&sA)[TMR][kTilePad],
                                              const uint32_t (&sB)[kTileTN][kTilePad],
                                              int qm, int qn, int lr, int lc, float (&acc)[4][8]) {
    typedef __fp16 h2 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int s = 0; s < kTileKC / 8; ++s) {
        const int kc = s * 4;
        uint32_t aw[4][4];
        uint32_t bw[8][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sA[qm + lr + 8 * i][kc]);
            aw[i][0] = v.x; aw[i][1] = v.y; aw[i][2] = v.z; aw[i][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sB[qn + lc + 4 * j][kc]);
            bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, aw[i][d]),
                                                       __builtin_bit_cast(h2, bw[j][d]),
                                                       acc[i][j], false);
    }
}

template <bool ALIGNED16, class Ep, int IMPL, int TM>
__global__ __launch_bounds__(TM * 2) R2D_WAVES(2) void tile_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld, Ep ep) {
    static_assert(TM == 64 || TM == 32, "the tile is 64 or 32 rows");
    static_assert(IMPL == kImplDot2 || IMPL == kImplF32, "impl 0 (dot2) or 1 (f32 chain)");
    constexpr int kThreads = TM * 2;
    __shared__ __align__(16) uint32_t sA[TM][kTilePad];
    __shared__ __align__(16) uint32_t sB[kTileTN][kTilePad];
    __shared__ uint32_t sPast[kThreads / kWave];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int lr   = lane & 7;
    const int lc   = lane >> 3;

    const int mblk = (int)blockIdx.y * TM;
    const int nblk = (int)blockIdx.x * kTileTN;
    const int qm   = (wave >> 1) * 32;
    const int qn   = (wave & 1) * 32;
    const int m0   = mblk + qm;
    const int n0   = nblk + qn;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    auto row_a = [&](int r) -> const uint16_t* {
        const int m = mblk + r;
        return m < M ? A + (size_t)m * a_ld : nullptr;
    };
    auto row_b = [&](int r) -> const uint16_t* {
        const int n = nblk + r;
        return n < N ? B + (size_t)n * b_ld : nullptr;
    };

    /* The f32 chain over the whole K: impl 1, and impl 0's restart. */
    auto run_f32 = [&]() {
        for (int k0 = 0; k0 < K; k0 += kTileKC) {
            stage_rows<ALIGNED16, TM, kThreads, false>(sA, row_a, k0, K, tid);
            stage_rows<ALIGNED16, kTileTN, kThreads, false>(sB, row_b, k0, K, tid);
            __syncthreads();
            tile_mac_f32<TM>(sA, sB, qm, qn, lr, lc, acc);
            __syncthreads();
        }
    };

    if constexpr (IMPL == kImplDot2) {
        /* A stage's vote rides its barrier: a wave's ballot into its slot, the barrier, then every
         * lane reads the TM / 16 slots. The previous stage's readers are past the barrier that
         * closed it, so the slots are free to write. A tile that meets a value f16 cannot carry
         * leaves the loop at that stage, every lane together, and runs the f32 chain from k = 0:
         * the tile is then libref's arithmetic, Inf and NaN included. The two loops are separate
         * so the dot2 loop's registers are its own. */
        bool past_any = false;
        for (int k0 = 0; k0 < K; k0 += kTileKC) {
            const uint32_t past = stage_rows<ALIGNED16, TM, kThreads, true>(sA, row_a, k0, K, tid) |
                                  stage_rows<ALIGNED16, kTileTN, kThreads, true>(sB, row_b, k0, K, tid);
            const bool wave_past = __ballot(past != 0u) != 0;
            if (lane == 0) sPast[wave] = wave_past ? 1u : 0u;
            __syncthreads();
            uint32_t any = 0u;
#pragma unroll
            for (int w = 0; w < kThreads / kWave; ++w) any |= sPast[w];
            if (any) { past_any = true; break; }
            tile_mac_dot2<TM>(sA, sB, qm, qn, lr, lc, acc);
            __syncthreads();
        }
        if (past_any) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
            run_f32();
        }
    } else {
        run_f32();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + lr + 8 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + lc + 4 * j;
            if (n < N) Y[(size_t)m * y_ld + n] = ep(m, n, acc[i][j]);
        }
    }
}

/* The tile height for M rows. 32 where the 64-row tile would leave more than half of its only
 * tile, or of one of its two, empty (M <= 32, or M mod 64 in 1..32 below 128 rows); else 64,
 * whose weight stage serves twice the rows. Measured on a 2-CU gfx1036 at N = 1024..4096,
 * K = 1024..3072: the 32-row tile is ahead at M = 17..32, 80 and 96, behind at 40..64 and 128 up. */
static inline int tile_rows_for(long long M) {
    const long long r = M % 64;
    return (M <= 32 || (M < 128 && r >= 1 && r <= 32)) ? 32 : 64;
}

/* Launch tile_kernel for (impl, M): the grid, the block and the four compiled forms. */
template <bool ALIGNED16, class Ep>
static inline void tile_launch(int impl, const uint16_t* A, const uint16_t* B, uint16_t* Y,
                               int M, int N, int K, int a_ld, int b_ld, int y_ld, Ep ep,
                               hipStream_t st) {
    const int tm = tile_rows_for(M);
    const dim3 grid((unsigned)((N + kTileTN - 1) / kTileTN), (unsigned)((M + tm - 1) / tm));
    const dim3 block((unsigned)(tm * 2));
#define R2D_TILE_GO(IM, TMV)                                                                     \
    tile_kernel<ALIGNED16, Ep, IM, TMV><<<grid, block, 0, st>>>(A, B, Y, M, N, K, a_ld, b_ld,   \
                                                                 y_ld, ep)
    if (impl == kImplF32) {
        if (tm == 32) R2D_TILE_GO(kImplF32, 32); else R2D_TILE_GO(kImplF32, 64);
    } else {
        if (tm == 32) R2D_TILE_GO(kImplDot2, 32); else R2D_TILE_GO(kImplDot2, 64);
    }
#undef R2D_TILE_GO
}

}  /* namespace r2d */

#endif /* R2D_TILE64_H */
