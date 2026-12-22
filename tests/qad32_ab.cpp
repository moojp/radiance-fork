// Opt-in comparison of two independently built gfx1100 kernel plugins. No model required.
// From the repo root, with ROCm on PATH:
// hipcc -O3 -std=c++17 -Iabi -Ikernelcommon tests/qad32_ab.cpp -ldl -o qad32_ab
// ./qad32_ab /path/to/base/libr3d.so /path/to/new/libr3d.so [--long] [--per-seq]
// --long includes 896 Ki tokens per lane and needs about 8 GB of free device memory.
// --per-seq checks the gfx1100 per-sequence split policy. It allows rounding
// differences against the older split law, then requires bitwise invariance
// of lane zero when an unrelated, longer request joins it. Includes I8R.
// check: past count, lanes, first and second widths, elements, (mismatches, max error) per plugin.
// ms: same first four fields, round, baseline ms, candidate ms. Lanes have distinct page tables.
// For B1 the second width is unused. For B8 subsequent widths decrease down to one.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <random>
#include <vector>

#include "rad_abi.h"
#include "rad_kv_qad32.h"
#include "rad_planes.h"
#include "rad_kv_i4r.h"

#define HCHK(x)                                                                                            \
    do {                                                                                                   \
        hipError_t _e = (x);                                                                               \
        if (_e != hipSuccess) {                                                                            \
            fprintf(stderr, "HIP error %s at line %d: %s\n", #x, __LINE__, hipGetErrorString(_e));         \
            exit(2);                                                                                       \
        }                                                                                                  \
    } while (0)

using FnOp = int (*)(const RadArgs*, RadStream);
using FnScratch = int64_t (*)(const RadArgs*);

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    u += bias;
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static RadTensor make_t(void* data, uint32_t dtype, std::initializer_list<int64_t> sh) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = (int)sh.size();
    int i = 0;
    for (int64_t d : sh)
        t.shape[i++] = d;
    int64_t st = 1;
    for (int j = t.rank - 1; j >= 0; --j) {
        t.stride[j] = st;
        st *= t.shape[j];
    }
    return t;
}

static RadParam p_int(const char* k, int64_t v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

#define HX(x)                                                                                              \
    do {                                                                                                   \
        auto e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                            \
            fprintf(stderr, "%s:%d %s %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            abort();                                                                                       \
        }                                                                                                  \
    } while (0)
template <class T> struct Buf {
    T* p;
    size_t bytes;
    Buf(const T* h, size_t n) : bytes(n * sizeof(T)) {
        HX(hipMalloc(&p, bytes));
        if (h)
            put(h);
    }
    Buf(const Buf&) = delete;
    void put(const T* h) { HX(hipMemcpy(p, h, bytes, hipMemcpyHostToDevice)); }
    void get(T* h) { HX(hipMemcpy(h, p, bytes, hipMemcpyDeviceToHost)); }
    ~Buf() { HX(hipFree(p)); }
};
#include <numeric>
using namespace std;
#define CHECK(x)                                                                                           \
    do {                                                                                                   \
        if (!(x)) {                                                                                        \
            fprintf(stderr, "failed line %d: %s\n", __LINE__, #x);                                         \
            abort();                                                                                       \
        }                                                                                                  \
    } while (0)
struct Lib {
    FnOp op;
    FnScratch size;
    Lib(const char* name, bool local = false) {
        auto h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "%s\n", dlerror());
            exit(1);
        }
        op = (FnOp)dlsym(h, local ? "r3d_rad_attn_decode_h128_gqa16_i8r" : "r3d_rad_attn_decode_h128_gqa16_qad32");
        size = (FnScratch)dlsym(h, local ? "r3d_rad_attn_decode_h128_gqa16_i8r_scratch" : "r3d_rad_attn_decode_h128_gqa16_qad32_scratch");
        CHECK(op && size);
    }
};
constexpr int H = 32, K = 2, D = 128, bs = 16, W = 160;
vector<Lib> libs;
bool per_seq = false;
void test(int hist, int ns, int first, int second, int rounds) {
    const int layers = rounds ? 13 : 1, nb = (hist + 3 * (ns - 1) + 16 + 15) / 16, blocks = nb * ns;
    vector<int> cu{0}, used, bt(blocks);
    int maxq = 0;
    for (int i = 0; i < ns; i++) {
        int q = i ? max(1, second - i + 1) : first;
        cu.push_back(cu.back() + q);
        used.push_back(hist + i * 3 + q);
        maxq = max(maxq, q);
    }
    int M = cu.back();
    mt19937 rng(123 + hist + M);
    iota(bt.begin(), bt.end(), 0);
    shuffle(bt.begin(), bt.end(), rng);
    vector<uint16_t> q(M * H * D);
    normal_distribution<float> gen(0, .45);
    for (auto& a : q)
        a = f32_to_bf16(gen(rng));
    const size_t bytes = (size_t)blocks * K * bs * W;
    // Reuse a bounded tile of finite encoded data. Layers have separate device addresses.
    vector<unsigned char> page(min(bytes, size_t(1 << 15) * W));
    for (size_t i = 0; i < page.size(); i += W)
        for (int a = 0; a < 2; a++) {
            float f[D];
            for (auto& x : f)
                x = gen(rng);
            rad_kv_qad32_put(page.data() + i, D, a, f);
        }
    Buf<unsigned char> KV(nullptr, bytes * layers);
    for (size_t i = 0; i < bytes; i += page.size())
        HX(hipMemcpy(KV.p + i, page.data(), min(bytes - i, page.size()), hipMemcpyHostToDevice));
    for (int i = 1; i < layers; i++)
        HX(hipMemcpy(KV.p + i * bytes, KV.p, bytes, hipMemcpyDeviceToDevice));
    Buf<uint16_t> Q(q.data(), q.size()), O(nullptr, q.size());
    Buf<int> B(bt.data(), blocks), U(used.data(), ns), C(cu.data(), ns + 1);
    RadTensor t[] = {make_t(Q.p, RAD_BF16, {M, H, D}),
                     make_t(KV.p, RAD_QAD32, {blocks, K, bs, W}),
                     make_t(B.p, RAD_I32, {ns, nb}),
                     make_t(U.p, RAD_I32, {ns}),
                     {},
                     {},
                     make_t(C.p, RAD_I32, {ns + 1}),
                     make_t(O.p, RAD_BF16, {M, H, D})};
    RadParam ps[] = {p_int("head_dim", D),  p_int("gqa", 16),          p_int("causal", 1),
                     p_int("window", 0),    p_int("n_head", H),        p_int("block_size", bs),
                     p_int("max_seqs", ns), p_int("max_ctx", nb * bs), p_int("q_len", maxq)};
    RadArgs a{};
    a.t = t;
    a.n_t = 8;
    a.p = ps;
    a.n_p = 9;
    int64_t size = 0;
    for (auto& l : libs) {
        auto n = l.size(&a);
        CHECK(n > 0);
        size = max(size, n);
    }
    Buf<char> temp(nullptr, size);
    a.scratch = temp.p;
    auto run = [&](int k, int count) {
        a.scratch_bytes = libs[k].size(&a);
        for (int l = 0; l < count; l++) {
            t[1].data = KV.p + bytes * l;
            CHECK(libs[k].op(&a, 0) == 0);
        }
    };
    vector<uint16_t> ref(q.size()), out(q.size());
    printf("check %d %d %d %d %zu", hist, ns, first, second, q.size());
    for (int k = 0; k < (int)libs.size(); k++) {
        HX(hipMemset(O.p, 255, O.bytes));
        HX(hipMemset(temp.p, 255, temp.bytes));
        run(k, 1);
        O.get(out.data());
        if (!k)
            ref = out;
        float mx = 0;
        int diff = 0;
        for (size_t i = 0; i < out.size(); i++) {
            CHECK(isfinite(bf16_to_f32(out[i])));
            mx = max(mx, fabs(bf16_to_f32(out[i]) - bf16_to_f32(ref[i])));
            diff += out[i] != ref[i];
        }
        printf(" %d %.9g", diff, mx);
        CHECK(per_seq ? mx <= 0.005f : diff == 0);
    }
    puts("");
    if (!rounds)
        return;
    hipEvent_t x, y;
    HX(hipEventCreate(&x));
    HX(hipEventCreate(&y));
    const int n = libs.size();
    for (int j = 0; j < 2 * n; j++)
        run(j % n, layers);
    // Alternate ABBA and BAAB. Each time is the mean of two 13-layer event samples.
    for (int r = 0; r < rounds; r++) {
        vector<double> v(n);
        for (int j = 0; j < 2 * n; j++) {
            int k = (r + (j < n ? j : 2 * n - 1 - j)) % n;
            HX(hipEventRecord(x));
            run(k, layers);
            HX(hipEventRecord(y));
            HX(hipEventSynchronize(y));
            float ms;
            HX(hipEventElapsedTime(&ms, x, y));
            v[k] += .5 * ms;
        }
        printf("ms %d %d %d %d %d", hist, ns, first, second, r);
        for (auto f : v)
            printf(" %.6f", f);
        puts("");
    }
    HX(hipEventDestroy(x));
    HX(hipEventDestroy(y));
}
// Encode the same data for lane zero in both runs. Grow the page table
// and the declared context bound when a second request arrives.
vector<uint16_t> first_lane(const Lib& lib, bool local, int hist, int first, int other) {
    const int ns = other ? 2 : 1;
    int bound = (ns == 1 ? hist : max(hist, other)) + 16;
    const int width = local ? 260 : 160;
    const int nb = (bound + 15) / 16, blocks = nb * ns;
    vector<int> cu{0}, used, bt(blocks);
    int maxq = 0;
    for (int i = 0; i < ns; i++) {
        int q = i ? 16 : first;
        cu.push_back(cu.back() + q);
        used.push_back((i ? other : hist) + q);
        maxq = max(maxq, q);
    }
    int M = cu.back();
    mt19937 rng(123 + hist);
    iota(bt.begin(), bt.end(), 0);
    vector<uint16_t> q(M * H * D);
    normal_distribution<float> gen(0, .45);
    for (auto& a : q)
        a = f32_to_bf16(gen(rng));
    rng.seed(234);
    gen.reset();
    const size_t bytes = (size_t)blocks * K * bs * width;
    vector<unsigned char> page(min(bytes, size_t(512) * width));
    for (size_t i = 0; i < page.size(); i += width)
        for (int a = 0; a < 2; a++) {
            float f[D];
            for (auto& x : f)
                x = gen(rng);
            if (local)
                rad_kv_i8r_put(page.data() + i, D, a, f);
            else
                rad_kv_qad32_put(page.data() + i, D, a, f);
        }
    Buf<unsigned char> KV(nullptr, bytes);
    HX(hipMemcpy(KV.p, page.data(), page.size(), hipMemcpyHostToDevice));
    for (size_t i = page.size(); i < bytes; i *= 2)
        HX(hipMemcpy(KV.p + i, KV.p, min(i, bytes - i), hipMemcpyDeviceToDevice));
    Buf<uint16_t> Q(q.data(), q.size()), O(nullptr, q.size());
    Buf<int> B(bt.data(), blocks), U(used.data(), ns), C(cu.data(), ns + 1);
    RadTensor t[] = {make_t(Q.p, RAD_BF16, {M, H, D}),
                     make_t(KV.p, local ? RAD_I8R : RAD_QAD32, {blocks, K, bs, width}),
                     make_t(B.p, RAD_I32, {ns, nb}),
                     make_t(U.p, RAD_I32, {ns}),
                     {},
                     {},
                     make_t(C.p, RAD_I32, {ns + 1}),
                     make_t(O.p, RAD_BF16, {M, H, D})};
    RadParam ps[] = {p_int("head_dim", D),  p_int("gqa", 16),
                     p_int("causal", 1),    p_int("window", local ? 2048 : 0),
                     p_int("n_head", H),    p_int("block_size", bs),
                     p_int("max_seqs", ns), p_int("max_ctx", bound),
                     p_int("q_len", maxq)};
    RadArgs a{};
    a.t = t;
    a.n_t = 8;
    a.p = ps;
    a.n_p = 9;

    const auto bytes_needed = lib.size(&a);
    CHECK(bytes_needed > 0);
    Buf<char> mem(nullptr, bytes_needed);
    a.scratch = mem.p;
    a.scratch_bytes = bytes_needed;
    HX(hipMemset(mem.p, 255, bytes_needed));
    HX(hipMemset(O.p, 255, O.bytes));
    CHECK(lib.op(&a, 0) == 0);
    vector<uint16_t> y(q.size());
    O.get(y.data());
    for (auto e : y)
        CHECK(isfinite(bf16_to_f32(e)));
    y.resize(first * H * D);
    return y;
}

int main(int argc, char** argv) {
    CHECK(argc >= 3 && argc <= 5);
    bool extended = false;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--long")) extended = true;
        else if (!strcmp(argv[i], "--per-seq")) per_seq = true;
        else CHECK(false);
    }
    for (int j = 1; j <= 2; j++)
        libs.emplace_back(argv[j]);
    for (int h : {0, 13, 15, 16, 31, 32, 125, 1025, 4093})
        for (int w = 1; w <= 16; w++)
            test(h, w % 3 == 0 ? 8 : w % 3 == 1 ? 1 : 2, w, 17 - w, 0);
    for (int h : {4096, 32768, 131072, 524288, 917504}) {
        if (!extended && h > 32768)
            break;
        for (int w : {1, 4, 8, 16})
            test(h, 1, w, 0, 6);
        for (int w : {4, 8, 9, 12, 16})
            test(h, 2, w, w == 16 ? 16 : w <= 8 ? w : 16 - w, 6);
    }
    if (per_seq) {
        for (int w : {4, 8, 12, 16}) test(49152, 2, w, w, 6);
        for (bool local : {false, true}) {
            Lib candidate(argv[2], local);
            for (int h : {127, 1023, 16369, 24576, 32767, 49152, 65530, 81920, 131072}) {
                if (!extended && h > 32768) break;
                for (int w : {1, 2, 4, 7, 8, 9, 12, 13, 16}) {
                    auto ref = first_lane(candidate, local, h, w, 0);
                    for (int other : {32768, 131072, 917504}) {
                        if (!extended && other > 32768) break;
                        CHECK(ref == first_lane(candidate, local, h, w, other));
                    }
                }
            }
        }
        puts("per-sequence check passed");
    }
}
