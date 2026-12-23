// Included in the asymmetric GEMM translation unit to share the plane validator
// and U4 decoder. A 256-column pair of gate/up tiles publishes one quantized
// activation group. Down consumes groups in ascending K order. The first
// producer records an ordered reset, including on tape replay.
namespace {
// A forward always resets all slots. Each slot is published exactly once.
constexpr uint64_t kFault = 1ull << 63;
constexpr int kFfnNff = 19968;
constexpr int kFfnNembd = 6656;
constexpr int kFfnGroup = 256;
constexpr int kFfnGroups = kFfnNff / kFfnGroup;  // 78
constexpr int kGuGroups = kFfnNembd / kFfnGroup; // 26
constexpr int kGuN = 2 * kFfnNff;                // 39936
constexpr int kGuBlksGrp = 32;                   // 16 gate + 16 up (16 cols/CTA)
constexpr int kMaxRows = 16;                     // strictly M in [1, 16]
constexpr int kSyncSliceSize = 1024;             // bytes per layer slice (power-of-2, 64B aligned)
constexpr float kTopI8 = 127.0f;

// Engine-owned per-layer sync slice (1024-byte slot, 64-byte aligned).
// Each layer uses a distinct slice: sync_base + layer_idx * kSyncSliceSize.
// Cleared by reset_ffn_tiles before Layer 0 FFN on every forward pass.
struct alignas(64) MgFfnTileSync {
    uint32_t gu_cnt[kFfnGroups]; // producer arrival count per group g (0..32)
    uint32_t status;             // 0 = OK, non-zero = producer/layout fault (prevents consumer hang)
    uint32_t pad0;
    uint64_t tile_ready[kFfnGroups]; // 0 pending, 1 complete, bit 63 producer fault
};
static_assert(sizeof(MgFfnTileSync) <= kSyncSliceSize, "MgFfnTileSync must fit in 1024-byte slice");
static_assert(alignof(MgFfnTileSync) == 64, "MgFfnTileSync must be 64-byte aligned");

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ int8_t f32_to_i8_rne(float v) {
    float r = rintf(v);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
    return (int8_t)(int)r;
}

__device__ __forceinline__ float wave_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

// ----------------------------------------------------------------------------
__device__ __forceinline__ void epilogue_silu_quant_group256(const uint16_t *__restrict__ b_gu,
                                                             uint8_t *__restrict__ q8, float *__restrict__ s8,
                                                             float *__restrict__ asum, int M, int g,
                                                             int gu_ld, int q_ld, int s_ld, int mpad) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; // 0..3
    const int cbase = g * kFfnGroup;

    for (int m = wave; m < M; m += 4) {
        const uint16_t *__restrict__ gr = b_gu + (size_t)m * gu_ld + cbase;
        const uint16_t *__restrict__ ur = b_gu + (size_t)m * gu_ld + kFfnNff + cbase;
        uint8_t *__restrict__ qr = q8 + (size_t)m * q_ld + cbase;

        float vals[8];
        float am = 0.0f;
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int c0 = sb * 128 + lane * 4;
            const uint2 gv = *(const uint2 *)(gr + c0);
            const uint2 uv = *(const uint2 *)(ur + c0);
            const uint16_t gb[4] = {(uint16_t)(gv.x & 0xffffu), (uint16_t)(gv.x >> 16),
                                    (uint16_t)(gv.y & 0xffffu), (uint16_t)(gv.y >> 16)};
            const uint16_t ub[4] = {(uint16_t)(uv.x & 0xffffu), (uint16_t)(uv.x >> 16),
                                    (uint16_t)(uv.y & 0xffffu), (uint16_t)(uv.y >> 16)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gf = bf16_bits_to_f32(gb[j]);
                const float uf = bf16_bits_to_f32(ub[j]);
                const float silu_f = gf / (1.0f + expf(-gf));
                const uint16_t prod_bf = f32_to_bf16_rne(silu_f * uf);
                const float v = bf16_bits_to_f32(prod_bf);
                vals[sb * 4 + j] = v;
                am = fmaxf(am, fabsf(v));
            }
        }

        am = wave_max32(am);
        const float sc = (am > 0.0f) ? (am * (1.0f / kTopI8)) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) s8[(size_t)m * s_ld + g] = sc;

        int lsum = 0;
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int c0 = sb * 128 + lane * 4;
            uint32_t packed = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t qv = f32_to_i8_rne(vals[sb * 4 + j] * inv);
                lsum += (int)qv;
                packed |= ((uint32_t)(uint8_t)qv) << (8 * j);
            }
            *(uint32_t *)(qr + c0) = packed;
        }

        if (asum) {
            const float gsum = wave_sum32((float)lsum);
            if (lane == 0) asum[(size_t)g * mpad + m] = gsum;
        }
    }
}

// ----------------------------------------------------------------------------
// Stage 1+2: Group-major GU GEMM (M <= 16, MT=1) + In-epilogue per-group SiLU+Quant
// Grid: dim3(2496, 1), Block: dim3(128) (BW=4, R=2, NT=true, MT=1, UN=4)
// ----------------------------------------------------------------------------
template <class CH>
__global__ __launch_bounds__(128) void muse_gu_silu_tile(
    const uint8_t *__restrict__ A, const float *__restrict__ As, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ b_gu,
    uint8_t *__restrict__ down_q8, float *__restrict__ down_s8, float *__restrict__ down_asum,
    MgFfnTileSync *__restrict__ sync, int M, int a_ld, int sa_ld, int mpad, int gu_ld, int down_q_ld,
    int down_s_ld, int down_mpad) {
    if constexpr (CH::on) r3dh_chain_wait();

    constexpr int BW = 4, R = 2, STEP = BW * R, ELTS = 2;
    const int g_out = (int)(blockIdx.x >> 5);
    const int local = (int)(blockIdx.x & 31);
    const int is_up = local >> 4;
    const int sub = local & 15;
    const int n_blk = (is_up ? (kFfnNff / 16) : 0) + g_out * 16 + sub;

    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int sr = 0, zr = 0;
    __shared__ float tmp[STEP][256];
    __shared__ int s_is_last;

    const bool planes_ok = w4a8i8_dev_planes(Bs, kGuN, kGuGroups, &Ws, &Off, &sr, &zr);
    if (planes_ok) {
        const int t = threadIdx.x, l = t & 31, w = t / 32;
        const int n = n_blk * 16 + (l & 15);
        const int m0 = min(l & 15, M - 1);

        float acc[ELTS] = {};
#pragma unroll 1
        for (int g0 = 0; g0 < kGuGroups; g0 += STEP) {
            if (g0) __syncthreads();
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int g = g0 + r * BW + w;
                if (g < kGuGroups) {
                    const float sc = w4a8i8_scale_f32(Ws[(size_t)n * (sr >> 1) + g]);
                    const float off = w4a8i8_scale_f32(Off[(size_t)n * (zr >> 1) + g]);
                    const float asc = As[(size_t)m0 * sa_ld + g];
                    const float sum = ASum[(size_t)g * mpad + m0];
                    v8i_ dot = (v8i_)0;
#pragma unroll 4
                    for (int j = 0; j < 8; ++j) {
                        // Read adjacent low/high nibbles in the public G256 row layout.
                        auto src = (const v4i_ *)Bc + (size_t)n * (kFfnNembd / 32) + g * 8 + j;
                        v4i_ b = __builtin_nontemporal_load(src);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            v4i_ wide;
                            u4x16_codes(make_uint2(b[2 * h], b[2 * h + 1]), wide);
                            auto a = ((const v4i_ *)(A + (size_t)m0 * a_ld + 256 * g))[2 * j + h];
                            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, wide, dot, false);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int row = 2 * j + (l >> 4);
                        const float val = (float)dot[j] + off * __shfl(sum, row);
                        tmp[r * BW + w][j * 32 + l] = (val * __shfl(asc, row)) * sc;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int e = 0; e < ELTS; ++e) {
                const int idx = t + e * 128;
                if (idx < 256) {
#pragma unroll
                    for (int u = 0; u < STEP; ++u)
                        if (g0 + u < kGuGroups) acc[e] += tmp[u][idx];
                }
            }
        }
#pragma unroll
        for (int e = 0; e < ELTS; ++e) {
            const int idx = t + e * 128, row = idx / 16;
            if (idx < 256 && row < M) {
                b_gu[(size_t)row * gu_ld + n_blk * 16 + (idx & 15)] = (__hip_bfloat16)acc[e];
            }
        }
    } else if (threadIdx.x == 0) {
        __hip_atomic_store(&sync->status, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev =
            __hip_atomic_fetch_add(&sync->gu_cnt[g_out], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (uint32_t)kGuBlksGrp) {
            __hip_atomic_store(&sync->gu_cnt[g_out], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        r3dh_chain_acquire();
        // Immutable GU metadata is identical for every wave.
        if (planes_ok) {
            epilogue_silu_quant_group256((const uint16_t *)b_gu, down_q8, down_s8, down_asum, M, g_out, gu_ld,
                                         down_q_ld, down_s_ld, down_mpad);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0) {
            // Always advance tile_ready even on fault so consumer Down CTAs never hang.
            __hip_atomic_store(&sync->tile_ready[g_out], planes_ok ? 1ull : (kFault | 1ull), __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    if constexpr (CH::on) r3dh_chain_done();
}

// ----------------------------------------------------------------------------
// Stage 3: Tile-async consumer Down GEMM (M <= 16, MT=1)
// Grid: dim3(416, 1), Block: dim3(256) (BW=8, R=2, NT=true, MT=1, UN=4)
// ----------------------------------------------------------------------------
template <class CH>
__global__ __launch_bounds__(256) void muse_down_tile(
    const uint8_t *__restrict__ A, const float *__restrict__ As, const uint8_t *__restrict__ Bc,
    const void *__restrict__ Bs, const float *__restrict__ ASum, __hip_bfloat16 *__restrict__ C,
    MgFfnTileSync *__restrict__ sync, int M, int a_ld, int sa_ld, int mpad, int c_ld) {
    __shared__ uint32_t failed;
    constexpr int BW = 8, R = 2, STEP = BW * R;
    const uint16_t *Ws = nullptr;
    const uint16_t *Off = nullptr;
    int sr = 0, zr = 0;
    __shared__ float tmp[STEP][256];

    const bool planes_ok = w4a8i8_dev_planes(Bs, kFfnNembd, kFfnGroups, &Ws, &Off, &sr, &zr);
    if (!planes_ok && threadIdx.x == 0) {
        __hip_atomic_store(&sync->status, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    const int t = threadIdx.x, l = t & 31, w = t / 32;
    const int n = (int)blockIdx.x * 16 + (l & 15);
    const int m0 = min(l & 15, M - 1);
    float acc = 0.0f;
    uint64_t flags = 0;

#pragma unroll 1
    for (int g0 = 0; g0 < kFfnGroups; g0 += STEP) {
        if (g0) __syncthreads();
        if (t == 0) {
            const int g_end = min(g0 + STEP, kFfnGroups);
            for (int gg = g0; gg < g_end; ++gg) {
                int spins = 0;
                uint64_t ready;
                while (!(ready = __hip_atomic_load(&sync->tile_ready[gg], __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT))) {
                    if (spins < R3DH_CHAIN_FAST) {
                        __builtin_amdgcn_s_sleep(1);
                        ++spins;
                    } else {
                        __builtin_amdgcn_s_sleep(R3DH_CHAIN_SLOW);
                    }
                }
                flags |= ready;
            }
            // Publish one decision to all waves before entering the reduction barrier.
            failed = (flags & kFault) != 0;
        }
        __syncthreads();
        r3dh_chain_acquire();

        if (planes_ok && failed == 0u) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int g = g0 + r * BW + w;
                if (g < kFfnGroups) {
                    const float sc = w4a8i8_scale_f32(Ws[(size_t)n * (sr >> 1) + g]);
                    const float off = w4a8i8_scale_f32(Off[(size_t)n * (zr >> 1) + g]);
                    const float asc = As[(size_t)m0 * sa_ld + g];
                    const float sum = ASum[(size_t)g * mpad + m0];
                    v8i_ dot = (v8i_)0;
#pragma unroll 4
                    for (int j = 0; j < 8; ++j) {
                        auto src = (const v4i_ *)Bc + (size_t)n * (kFfnNff / 32) + g * 8 + j;
                        v4i_ b = __builtin_nontemporal_load(src);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            v4i_ wide;
                            u4x16_codes(make_uint2(b[2 * h], b[2 * h + 1]), wide);
                            auto a = ((const v4i_ *)(A + (size_t)m0 * a_ld + 256 * g))[2 * j + h];
                            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, wide, dot, false);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int row = 2 * j + (l >> 4);
                        const float val = (float)dot[j] + off * __shfl(sum, row);
                        tmp[r * BW + w][j * 32 + l] = (val * __shfl(asc, row)) * sc;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int u = 0; u < STEP; ++u)
                if (g0 + u < kFfnGroups) acc += tmp[u][t];
        }
    }

    if (planes_ok && failed == 0u) {
        const int row = t / 16;
        if (row < M) {
            C[(size_t)row * c_ld + (size_t)blockIdx.x * 16 + (t & 15)] = (__hip_bfloat16)acc;
        }
    }

    if constexpr (CH::on) r3dh_chain_done();
}

// One ordered reset per forward pass. Each layer sees a distinct 1-KiB
// synchronization record and a shifted view of the reusable FFN workspace.
__global__ void reset_ffn_tiles(uint32_t *p) { p[blockIdx.x * 256 + threadIdx.x] = 0; }
struct TileView {
    MgFfnTileSync *sync;
    __hip_bfloat16 *gu;
    uint8_t *q;
    float *scale, *sum;
    explicit TileView(void *p) {
        sync = (MgFfnTileSync *)p;
        gu = (__hip_bfloat16 *)((uint8_t *)p + 52 * 1024);
        q = (uint8_t *)(gu + 16 * 39936);
        scale = (float *)(q + 16 * 19968);
        sum = scale + 16 * 78;
    }
};
static bool valid_workspace(const RadTensor &t) {
    return t.data && !((uintptr_t)t.data & 63) && t.dtype == RAD_I8 && t.rank == 2 && t.shape[0] >= 1664 &&
           t.shape[1] == 1024 && t.stride[0] == 1024 && t.stride[1] == 1;
}
// The codes and affine planes have the same contract as the public G256 GEMM.
// Validate the tensor views before recording any launch, including the reset.
static bool tile_weights(const RadTensor *t, int n, int k) {
    return t[2].data && t[3].data && t[2].rank == 2 && t[2].dtype == RAD_U4 && t[2].shape[0] == n &&
           t[2].shape[1] == k && rad_tensor_is_contiguous(t + 2) && r3dh_aligned(t[2].data, 16) &&
           r3dh_aligned(t[3].data, 8);
}
static bool tile_matrix(const RadTensor &t, int dtype, int rows, int cols, int align) {
    return t.data && t.rank == 2 && t.dtype == dtype && t.shape[0] == rows && t.shape[1] >= cols &&
           t.stride[1] == 1 && t.stride[0] >= cols && t.stride[0] <= INT32_MAX && r3dh_aligned(t.data, align);
}
} // namespace
extern "C" int r3dh_rad_mg_gu_silu_async(const RadArgs *a, RadStream s) {
    if (!a || !a->t || a->n_t < 6) return R3DH_NO(RAD_E_INVAL);
    auto t = a->t;
    const auto rows = t[0].shape[0];
    if (rows < 1 || rows > kMaxRows || !valid_workspace(t[4]) || !tile_weights(t, kGuN, kFfnNembd) ||
        !tile_matrix(t[0], RAD_I8, rows, kFfnNembd, 16) || (t[0].stride[0] & 15) ||
        !tile_matrix(t[1], RAD_F32, rows, kGuGroups, 4) || !tile_matrix(t[5], RAD_F32, kGuGroups, rows, 4))
        return R3DH_NO(RAD_E_SHAPE);
    const int m = (int)rows;
    TileView v(t[4].data);
    hipStream_t st = (hipStream_t)(uintptr_t)s;
    const char *dt = r3dh_gets(a, "dtype");
    if (!dt || (strcmp(dt, "mg_gu_first") && strcmp(dt, "mg_gu_silu_async"))) return R3DH_NO(RAD_E_DTYPE);
    if (!strcmp(dt, "mg_gu_first")) {
        hipLaunchKernelGGL(reset_ffn_tiles, dim3(52), dim3(256), 0, st, (uint32_t *)v.sync);
        if (hipGetLastError() != hipSuccess) return R3DH_NO(RAD_E_DEVICE);
    }
#define GU_TILE(CH)                                                                                          \
    hipLaunchKernelGGL((muse_gu_silu_tile<CH>), dim3(2496), dim3(128), 0, st, (const uint8_t *)t[0].data,    \
                       (const float *)t[1].data, (const uint8_t *)t[2].data, t[3].data,                      \
                       (const float *)t[5].data, v.gu, v.q, v.scale, v.sum, v.sync, m, (int)t[0].stride[0],  \
                       (int)t[1].stride[0], (int)t[5].stride[0], 39936, 19968, 78, 16)
    if (r3dh_chain_small(a, 16))
        GU_TILE(r4dchain);
    else
        GU_TILE(HaloUnchained);
#undef GU_TILE
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}
extern "C" int r3dh_rad_mg_down_async(const RadArgs *a, RadStream s) {
    if (!a || !a->t || a->n_t < 5) return R3DH_NO(RAD_E_INVAL);
    auto t = a->t;
    const auto rows = t[4].shape[0];
    if (rows < 1 || rows > kMaxRows || !valid_workspace(t[0]) || !tile_weights(t, kFfnNembd, kFfnNff) ||
        !tile_matrix(t[4], RAD_BF16, rows, kFfnNembd, 2) || t[4].stride[0] != kFfnNembd)
        return R3DH_NO(RAD_E_SHAPE);
    const int m = (int)rows;
    const char *dt = r3dh_gets(a, "dtype");
    if (!dt || strcmp(dt, "mg_down_async")) return R3DH_NO(RAD_E_DTYPE);
    TileView v(t[0].data);
#define DOWN_TILE(CH)                                                                                        \
    hipLaunchKernelGGL((muse_down_tile<CH>), dim3(416), dim3(256), 0, (hipStream_t)(uintptr_t)s, v.q,        \
                       v.scale, (const uint8_t *)t[2].data, t[3].data, v.sum, (__hip_bfloat16 *)t[4].data,   \
                       v.sync, m, 19968, 78, 16, 6656)
    if (r3dh_geti_or(a, "chain", 0))
        DOWN_TILE(r4dchain);
    else
        DOWN_TILE(HaloUnchained);
#undef DOWN_TILE
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}
