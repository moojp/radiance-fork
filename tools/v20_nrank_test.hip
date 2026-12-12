/* v20_nrank_test.hip -- libv20's three-to-eight-rank collectives (v20_collectives.hip, "three to
 * eight ranks") checked bit for bit: all_reduce against libref's rule (f32 from zero, ascending rank
 * order, one rounding) at every world from 3 to 6, in place and not, over the P2P and the
 * host-mailbox forms, eight message sizes up to 4M values, three rounds so both parity slots and the
 * sequence counters turn over; all_gather flat and row-interleaved. Each rank is a thread with its
 * own stream, as the engine runs ranks, on device rank % (visible devices): on a box of Vega 20
 * cards that is one card a rank and real peer traffic.
 *
 *   hipcc -std=c++17 -O2 -ffp-contract=off --offload-arch=gfx906 -Ilibv20 -Ikernelcommon -Iabi \
 *         -Icore/include tools/v20_nrank_test.hip -o v20_nrank_test -lpthread \
 *         -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
 *   (the -L and rpath keep the link on /opt/rocm where the distribution also ships an older
 *   libamdhip64.so.5 in /lib)
 *   ./v20_nrank_test [world_lo world_hi [small]]          (default 3 6)
 *
 * With fewer cards than ranks, several ranks share a card and their kernels spin waiting for each
 * other, so every rank needs its own hardware queue: GPU_MAX_HW_QUEUES=8. The kernels are wave64
 * code; for a protocol check on a wave32 card (an R9700 here) the source's wave64 guard is lifted
 * below and the lane exchanges then hash differently but identically on both ends. */
#include <hip/hip_runtime.h>
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 64
#undef __AMDGCN_WAVEFRONT_SIZE
#endif
#include "../libv20/v20_collectives.hip"
#include <thread>
#include <random>
#include <atomic>
#include <cmath>

static uint16_t h_f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static float h_bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }

static std::atomic<int> g_fail{0};

static RadTensor tens(void* d, uint32_t dt, int64_t n) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1; return t;
}
static RadTensor tens2(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1; return t;
}

static void rank_main(int world, int rank, int host, long long group, std::vector<long> sizes, int rounds) {
    int ndev = 1;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) ndev = 1;
    hipSetDevice(rank % ndev);
    hipStream_t st; hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
    long maxn = 0; for (long n : sizes) maxn = std::max(maxn, n);
    // all_reduce instance
    RadParam ps[] = { RAD_INT("world_size", world), RAD_STR("dtype", "bf16"), RAD_INT("numel", maxn),
                      RAD_INT("tp_group", group) };
    void* inst = nullptr;
    if (getenv("NR_TRACE")) fprintf(stderr, "r%d init start\n", rank);
    int rc = host ? v20_arn_host_init(ps, 4, rank, world, &inst) : v20_arn_init(ps, 4, rank, world, &inst);
    if (rc != RAD_OK) { fprintf(stderr, "rank %d init rc %d\n", rank, rc); g_fail++; return; }
    if (getenv("NR_TRACE")) fprintf(stderr, "r%d init done rc %d\n", rank, rc);
    if (rank == 0) printf("  world %d %s: mailbox %s\n", world, host ? "host-req" : "p2p-req",
                          static_cast<NInst*>(inst)->host ? "host" : "p2p");
    uint16_t *dx, *dy; hipMalloc(&dx, maxn * 2 + 64); hipMalloc(&dy, maxn * 2 + 64);
    std::vector<uint16_t> hx(maxn), hy(maxn);
    for (int round = 0; round < rounds; ++round)
    for (long n : sizes) {
        for (int inplace = 0; inplace < 2; ++inplace) {
            // every rank regenerates every rank's input to build the reference
            std::vector<float> ref(n, 0.0f);
            for (int r = 0; r < world; ++r) {
                std::mt19937 g((unsigned)(round * 1000003 + n * 31 + r * 7 + inplace));
                std::normal_distribution<float> d(0.f, 3.f);
                for (long i = 0; i < n; ++i) {
                    const uint16_t v = h_f2bf(d(g));
                    if (r == rank) hx[i] = v;
                    ref[i] = ref[i] + h_bf2f(v);   // ascending rank order from zero, f32
                }
            }
            hipMemcpyAsync(dx, hx.data(), n * 2, hipMemcpyHostToDevice, st);
            RadTensor t[2] = { tens(dx, RAD_BF16, n), tens(dy, RAD_BF16, n) };
            RadParam lp[] = { RAD_INT("world_size", world), RAD_STR("dtype", "bf16"), RAD_INT("numel", n),
                              RAD_INT("exact", 1) };
            RadArgs a{}; a.t = t; a.n_t = inplace ? 1 : 2; a.p = lp; a.n_p = 4; a.instance = inst;
            a.rank = rank; a.world_size = world;
            if (getenv("NR_TRACE")) fprintf(stderr, "r%d launch n=%ld inplace=%d round=%d\n", rank, n, inplace, round);
            rc = v20_rad_all_reduce_bf16_nrank(&a, (RadStream)st);
            if (rc != RAD_OK) { fprintf(stderr, "rank %d ar rc %d n %ld\n", rank, rc, n); g_fail++; return; }
            hipMemcpyAsync(hy.data(), inplace ? dx : dy, n * 2, hipMemcpyDeviceToHost, st);
            if (hipStreamSynchronize(st) != hipSuccess) { fprintf(stderr, "rank %d sync fail\n", rank); g_fail++; return; }
            long bad = 0;
            for (long i = 0; i < n; ++i) if (hy[i] != h_f2bf(ref[i])) { if (!bad) fprintf(stderr, "rank %d n %ld i %ld got %04x want %04x\n", rank, n, i, hy[i], h_f2bf(ref[i])); ++bad; }
            if (bad) { g_fail++; fprintf(stderr, "  all_reduce world %d rank %d n %ld inplace %d: %ld wrong\n", world, rank, n, inplace, bad); }
        }
    }
    v20_arn_fini(inst);
    hipFree(dx); hipFree(dy);

    // all_gather: flat and row-interleaved (row=44 as the vocab-parallel candidate merge)
    for (long row : {0L, 44L, 2048L}) {
        const long n = row ? row * 33 : 2816;
        RadParam gp[] = { RAD_INT("world_size", world), RAD_STR("dtype", "f32"), RAD_INT("numel", n),
                          RAD_INT("tp_group", group + 100 + row) };
        void* gi = nullptr;
        rc = host ? v20_arn_host_init(gp, 4, rank, world, &gi) : v20_arn_init(gp, 4, rank, world, &gi);
        if (rc != RAD_OK) { fprintf(stderr, "rank %d gather init rc %d\n", rank, rc); g_fail++; return; }
        uint32_t *gx, *gy; hipMalloc(&gx, n * 4); hipMalloc(&gy, n * 4 * world);
        std::vector<uint32_t> hgx(n), hgy(n * world);
        for (int round = 0; round < rounds; ++round) {
            for (long i = 0; i < n; ++i) hgx[i] = (uint32_t)(rank * 0x01000193u + i * 2654435761u + round);
            hipMemcpyAsync(gx, hgx.data(), n * 4, hipMemcpyHostToDevice, st);
            RadTensor t[2] = { row ? tens2(gx, RAD_U32, n / row, row) : tens(gx, RAD_U32, n),
                               row ? tens2(gy, RAD_U32, n / row, row * world) : tens(gy, RAD_U32, n * world) };
            RadParam lp[] = { RAD_INT("world_size", world), RAD_STR("dtype", "u32"), RAD_INT("numel", n),
                              RAD_INT("row", row) };
            RadArgs a{}; a.t = t; a.n_t = 2; a.p = lp; a.n_p = 4; a.instance = gi; a.rank = rank; a.world_size = world;
            rc = v20_rad_all_gather_f32_nrank(&a, (RadStream)st);
            if (rc != RAD_OK) { fprintf(stderr, "rank %d ag rc %d\n", rank, rc); g_fail++; return; }
            hipMemcpyAsync(hgy.data(), gy, n * 4 * world, hipMemcpyDeviceToHost, st);
            hipStreamSynchronize(st);
            long bad = 0;
            for (int r = 0; r < world; ++r)
                for (long i = 0; i < n; ++i) {
                    const uint32_t want = (uint32_t)(r * 0x01000193u + i * 2654435761u + round);
                    const long o = row ? (i / row) * (world * row) + r * row + (i % row) : r * n + i;
                    if (hgy[o] != want) ++bad;
                }
            if (bad) { g_fail++; fprintf(stderr, "  all_gather world %d rank %d row %ld: %ld wrong\n", world, rank, row, bad); }
        }
        v20_arn_fini(gi);
        hipFree(gx); hipFree(gy);
    }
    hipStreamDestroy(st);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int wlo = argc > 1 ? atoi(argv[1]) : 3, whi = argc > 2 ? atoi(argv[2]) : 6;
    const int small = argc > 3 ? atoi(argv[3]) : 0;
    std::vector<long> sizes = { 1, 7, 8, 1000, 2048, 2048 * 8 + 3, 2048 * 64, 2048 * 2048 };
    if (small) sizes = { 8, 1000 };
    const int rounds = 3;
    long long group = 1;
    for (int world = wlo; world <= whi; ++world)
        for (int host = 0; host < 2; ++host) {
            std::vector<std::thread> th;
            for (int r = 0; r < world; ++r) th.emplace_back(rank_main, world, r, host, group, sizes, rounds);
            for (auto& t : th) t.join();
            ++group;
            printf("world %d %s: %s\n", world, host ? "host mailbox" : "p2p", g_fail ? "FAIL" : "ok");
            if (g_fail) return 1;
        }
    v20_collectives_close();
    printf("all ok\n");
    return 0;
}
