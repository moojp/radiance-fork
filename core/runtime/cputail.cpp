/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "gputail.h"     /* Ctx::gt_ : the tail's mailbox and its check accumulator, passed below */
#include "rad_internal.h"
#include "rad_plugin.h"
#include "wtab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>   /* _mm_monitorx / _mm_mwaitx: clang declares them here, not in immintrin.h */
#include <linux/futex.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <unordered_map>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_ct_wall_clock_khz(int) { return 100000; }
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int, int, void* const*, rad::CtPools,
                                  const int8_t*, const float*, int, int, int, int, int, int,
                                  rad::CtBox*, const uint32_t*, rad::CtCtl*, int, int, int, int,
                                  rad::GtBox*, const uint32_t*, rad::CtStats*, const void*, int,
                                  int, void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint32_t*, const uint16_t*,
                                   uint16_t*, int, int, rad::CtStats*, const rad::CtBox*, float*,
                                   rad::GtCheck*, unsigned long long, int, void*) {
    return -1;
}
extern "C" int rad_ct_merge_add_launch(rad::CtCtl*, const uint32_t*, const rad::GtOutMeta*,
                                       const void*, uint16_t*, int, rad::CtStats*,
                                       unsigned long long, int, void*) {
    return -1;
}
extern "C" int rad_ct_tail_pub(uint32_t*, uint32_t, void*) { return -1; }
extern "C" int rad_gt_copy_pub(void*, const void*, uint64_t, uint32_t*, uint32_t, void*) { return -1; }
extern "C" int rad_gt_gather_pub(uint16_t*, const uint16_t*, const int32_t*, const uint16_t*,
                                 const float*, int, int, uint32_t*, uint32_t*, uint32_t*, uint32_t,
                                 void*) {
    return -1;
}
#endif

namespace rad {

namespace {

constexpr int kGuChunk = 32;     /* gate_up weight rows an item */
constexpr int kDnChunk = 64;     /* down weight rows an item */
}  /* namespace */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

/* Defined here and declared in cputail_state.h, because the tail card's worker (gputail.cpp) waits
 * the same way this arm's does: on a word a producer writes into a pinned line. */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4 us) */
bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

/* Intel's form of the same nap (WAITPKG: Tremont, Alder Lake and later): UMONITOR on the line,
 * UMWAIT in C0.2 until a store there or the TSC deadline. */
bool ct_have_waitpkg() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
    }();
    return have;
}
__attribute__((target("waitpkg"))) void ct_arm_u(const volatile void* line) {
    _umonitor(const_cast<void*>(line));
}
__attribute__((target("waitpkg"))) void ct_nap_u() { (void)_umwait(0, __rdtsc() + kNapCycles); }
void ct_futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void ct_futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
namespace {
using rad::ct_futex_wait;
using rad::ct_futex_wake_all;
inline void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) { ct_futex_wait(w, v, ms); }
inline void futex_wake_all(std::atomic<uint32_t>* w) { ct_futex_wake_all(w); }

/* Waits until done() or *stop; spins a while, then naps with MWAITX on `line` (a store there wakes
 * it). Every ~1 ms of naps it asks idle(), which may block the thread on a futex (and must return
 * promptly once work can come); the handoff stays a spin while steps are in flight. */
template <class Done, class Idle>
bool ct_wait(const volatile void* line, Done done, Idle idle, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_acquire)) return false;
    for (int i = 0; i < 4000; ++i) {
        if (done()) return true;
        _mm_pause();
    }
    if (stop.load(std::memory_order_acquire)) return false;
    const int nap = ct_have_mwaitx() ? 1 : ct_have_waitpkg() ? 2 : 0;
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            if (nap == 1) ct_arm(line); else ct_arm_u(line);
            if (done()) return true;
            if (stop.load(std::memory_order_acquire)) return false;
            if (nap == 1) ct_nap(); else ct_nap_u();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if (stop.load(std::memory_order_acquire)) return false;
        if ((k & 255u) == 0) {
            idle();
            if (stop.load(std::memory_order_acquire)) return false;
            if (done()) return true;
        }
    }
}

inline float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

/* Signed activation codes and per-lane 128*sum(a) bias for each 128-element block (n % 128 == 0).
 * Biasing weights to unsigned (w ^ 0x80) and subtracting this per-lane bias avoids int8_t(-128)
 * negation overflow when a < 0 and w == -128 (clamp=full). */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void prep_row(const int8_t* q, int n,
                                                                     int8_t* dst_q,
                                                                     int32_t* bias) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i c128 = _mm512_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        const __m512i a0 = _mm512_loadu_si512((const void*)(q + i));
        const __m512i a1 = _mm512_loadu_si512((const void*)(q + i + 64));
        _mm512_storeu_si512((void*)(dst_q + i), a0);
        _mm512_storeu_si512((void*)(dst_q + i + 64), a1);
        __m512i bsum = _mm512_dpbusd_epi32(z, c128, a0);
        bsum = _mm512_dpbusd_epi32(bsum, c128, a1);
        _mm512_storeu_si512((void*)(bias + (i / 128) * 16), bsum);
    }
}

/* out[r] = sum over nb 128-blocks of dot(a_r, w) * asc_r[b >> ash] * wsc[b], for R rows. The int8
 * product uses unsigned-biased weights (w ^ 0x80) against signed a_r (VNNI u8 x s8) minus the
 * precomputed per-lane 128*sum(a_r), exact across the full [-128, 127] x [-128, 127] range. */
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void dot_rows(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128)), c80);
        const __m512i w1 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128 + 64)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq[r] + b * 128));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq[r] + b * 128 + 64));
            const __m512i bs = _mm512_loadu_si512((const void*)(abias[r] + b * 16));
            __m512i acc = _mm512_dpbusd_epi32(z, w0, a0);
            acc = _mm512_dpbusd_epi32(acc, w1, a1);
            acc = _mm512_sub_epi32(acc, bs);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* dot_rows over any number of rows, four at a time. */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void dot_any(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same three on AVX-VNNI (VEX-encoded VPDPBUSD at 256 bits: Intel Alder Lake and later client
 * parts, Arrow Lake, Sierra Forest, and Zen 5 without AVX-512), for hosts without AVX-512 VNNI. A
 * 128-block is four 32-byte loads; its per-lane bias is 8 lanes, kept in the first half of the same
 * 16-lane slot so the buffers keep one layout. The arithmetic is the same exact u8 x s8 trick. */
__attribute__((target("avx2,fma,avxvnni"))) void prep_row_256(const int8_t* q, int n,
                                                              int8_t* dst_q, int32_t* bias) {
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        __m256i bsum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i*)(q + i + 32 * k));
            _mm256_storeu_si256((__m256i*)(dst_q + i + 32 * k), a);
            bsum = _mm256_dpbusd_avx_epi32(bsum, c128, a);
        }
        _mm256_storeu_si256((__m256i*)(bias + (i / 128) * 16), bsum);
    }
}

__attribute__((target("avx2,fma"))) inline float hsum_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int R>
__attribute__((target("avx2,fma,avxvnni"))) inline void dot_rows_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    const __m256i c80 = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        __m256i wv[4];
        for (int k = 0; k < 4; ++k)
            wv[k] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32 * k)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 4; ++k)
                acc = _mm256_dpbusd_avx_epi32(
                    acc, wv[k], _mm256_loadu_si256((const __m256i*)(aq[r] + b * 128 + 32 * k)));
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256((const __m256i*)(abias[r] + b * 16)));
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma,avxvnni"))) void dot_any_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_256<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_256<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows_256<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows_256<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The kernels the host runs (ct_isa()). */
inline void prep_sel(int isa, const int8_t* q, int n, int8_t* dst_q, int32_t* bias) {
    if (isa == 2) prep_row(q, n, dst_q, bias);
    else prep_row_256(q, n, dst_q, bias);
}
inline void dot_sel(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
                    const int32_t* const* abias, const float* const* asc, int ash, int nr,
                    float* out) {
    if (isa == 2) dot_any(w, ws, nb, aq, abias, asc, ash, nr, out);
    else dot_any_256(w, ws, nb, aq, abias, asc, ash, nr, out);
}

struct CtGroupRegistry {
    std::mutex mu;
    std::unordered_map<const void*, std::weak_ptr<std::atomic<int>>> map;
};
CtGroupRegistry& ct_groups() {
    static auto* reg = new CtGroupRegistry();
    return *reg;
}

}  // namespace

int ct_isa() {
    static const int isa = [] {
        const bool v512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512vnni");
        unsigned a0 = 0, b0 = 0, c0 = 0, d0 = 0;
        const bool has_7_1 = __get_cpuid_count(7, 0, &a0, &b0, &c0, &d0) && a0 >= 1u;
        unsigned a = 0, b = 0, c = 0, d = 0;
        const bool v256 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                          has_7_1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
        const char* want = std::getenv("RADIANCE_CPU_TAIL_ISA");
        if (want && std::strcmp(want, "avx2") == 0) return v256 ? 1 : 0;
        if (want && std::strcmp(want, "avx512") == 0) return v512 ? 2 : 0;
        return v512 ? 2 : v256 ? 1 : 0;
    }();
    return isa;
}

std::vector<int> ct_parse_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') break;
        long lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        long hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        if (hi < lo || hi >= CPU_SETSIZE) break;
        for (long c = lo; c <= hi; ++c) out.push_back((int)c);
    }
    return out;
}

int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    const int64_t k = (int64_t)rank * nthr + id;
    return k < (int64_t)cpus.size() ? cpus[(size_t)k] : -1;
}

namespace {
/* A hybrid Intel host lists its core types under /sys/devices/cpu_core (P) and cpu_atom (E). The
 * tail's workers go on one type (RADIANCE_CPU_TAIL_CORES=e, the default, or p), the engine's own
 * host threads keep the other; empty on a host with one core type. */
std::vector<int> ct_hybrid_cpus() {
    auto rd = [](const char* p) {
        std::ifstream f(p);
        std::string s;
        std::getline(f, s);
        return ct_parse_cpulist(s);
    };
    const std::vector<int> pc = rd("/sys/devices/cpu_core/cpus");
    const std::vector<int> ec = rd("/sys/devices/cpu_atom/cpus");
    if (pc.empty() || ec.empty()) return {};
    const char* want = std::getenv("RADIANCE_CPU_TAIL_CORES");
    return want && (want[0] == 'p' || want[0] == 'P') ? pc : ec;
}
}  // namespace

int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    int64_t cpu;
    if (base >= 0) {
        cpu = (int64_t)base + (int64_t)rank * nthr + id;
    } else if (nthr <= 8) {
        /* Rank r's workers on the top cores of CCD r (cpus 8r .. 8r+7), leaving the bottom ones. */
        cpu = (int64_t)rank * 8 + (8 - nthr) + id;
    } else {
        /* Beyond 8 threads per rank, stride by `nthr` so ranks never go negative or overlap. */
        cpu = (int64_t)rank * nthr + id;
    }
    if (cpu < 0 || cpu >= CPU_SETSIZE) return -1;
    if (ncpus > 0 && cpu >= ncpus) return -1;
    return (int)cpu;
}

unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz, unsigned long long* eff_khz) {
    const unsigned long long khz = wall_khz > 0 ? (unsigned long long)wall_khz : 100000ull;
    const unsigned long long ms = (unsigned long long)std::clamp(watchdog_ms, 1, 5000);
    if (eff_khz) *eff_khz = khz;
    return ms * khz;
}

std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key) {
    if (!key) return std::make_shared<std::atomic<int>>(0);
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& wp = g.map[key];
    if (auto sp = wp.lock()) return sp;
    auto sp = std::make_shared<std::atomic<int>>(0);
    wp = sp;
    return sp;
}

void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp) {
    if (!key) { sp.reset(); return; }
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    sp.reset();
    auto it = g.map.find(key);
    if (it != g.map.end() && it->second.expired()) g.map.erase(it);
}

void ct_stop_workers(CtState& x) {
    x.stop.store(true, std::memory_order_seq_cst);
    x.kick.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&x.kick);
    /* Thread 0 sets `go_stop`, increments `go`, and wakes helper threads before returning so
     * helpers cannot deadlock at a barrier on an in-flight layer or stall for 1 s in futex_wait. */
    for (auto& t : x.thr)
        if (t.joinable()) t.join();
    x.thr.clear();
}

/* The pool's main loop; `id` 0 waits for the mailbox. */
void ct_worker(CtState& x, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", x.rank, id);
    pthread_setname_np(pthread_self(), nm);
    {
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
        const int ncpus = ncpu_l > 0 ? (int)std::min<long>(ncpu_l, INT_MAX) : 0;
        static const std::vector<int> hybrid = ct_hybrid_cpus();
        const int cpu = base < 0 && !hybrid.empty()
                            ? ct_worker_cpu_list(hybrid, x.rank, x.nthr, id)
                            : ct_worker_cpu(x.rank, x.nthr, id, base, ncpus);
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof s, &s);
        }
    }
    uint32_t last = 0;
    uint64_t epoch = 0;
    const int n_thr = x.nthr;
    const int isa = ct_isa();
    auto barrier = [&] {
        const uint64_t target = (++epoch) * (uint64_t)n_thr;
        x.bar.fetch_add(1, std::memory_order_acq_rel);
        while (x.bar.load(std::memory_order_acquire) < target) _mm_pause();
    };
    auto wake_helpers_stop = [&] {
        x.go_stop.store(true, std::memory_order_release);
        x.go.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&x.go);
    };
    for (;;) {
        uint32_t seq = 0;
        uint64_t t0 = 0;
        if (id == 0) {
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            CtBox* b = x.box;
            auto load_seq = [&] { return __atomic_load_n(&b->seq, __ATOMIC_ACQUIRE); };
            auto idle = [&] {
                if (!x.eng_idle.load(std::memory_order_acquire)) return;
                const uint64_t since = x.idle_since_ns.load(std::memory_order_acquire);
                const uint64_t now = rad_mono_ns();
                if (now < since || now - since < x.idle_ns) return;
                /* Asleep until a step is issued; the 1 s timeout only re-checks the mailbox. */
                x.t0_sleeping.store(1);
                bool slept = false;
                for (;;) {
                    const uint32_t k = x.kick.load();
                    if (!x.eng_idle.load() || load_seq() != last || x.stop.load()) break;
                    slept = true;
                    futex_wait(&x.kick, k, 1000);
                }
                x.t0_sleeping.store(0);
                if (slept) {
                    ++x.t0_sleeps;
                    if (load_seq() != last) ++x.t0_late;
                }
            };
            if (!ct_wait(&b->seq, [&] { return load_seq() != last; }, idle, x.stop)) {
                wake_helpers_stop();
                return;
            }
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            t0 = rad_mono_ns();
            seq = load_seq();
            /* The layer's work. */
            x.n_jobs = std::clamp<int>((int)b->n_jobs, 0, kCtMaxJobs);
            x.rows = std::clamp<int>((int)b->rows, 0, kCtCpuRows);
            x.top_k = b->top_k; x.layer = b->layer;
            x.n_embd = std::clamp<int>((int)b->n_embd, 0, kCtMaxEmbd);
            x.a_group = b->a_group == 256 ? 256 : 128;
            const CtLayer& L = x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)];
            x.wq[0] = L.wq[0]; x.wq[1] = L.wq[1]; x.wmax = L.wmax;
            int ti = 0, ia = 0, ic = 0, n_cpu = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                /* `kind == 1` is the tail card's: the job is in the box only so that the merge's
                 * on-card fallback can recompute it from the expert's host addresses. */
                if (b->jobs[j].kind != 0) continue;
                CtJob& jslot = x.jobs[n_cpu];
                jslot = b->jobs[j];
                const CtJob& jb = jslot;
                const int jj = n_cpu;
                ++n_cpu;
                x.job_ti[jj] = ti;
                x.item0[0][jj] = ia;
                x.item0[2][jj] = ic;
                ia += (int)((2 * x.wq[jb.cls & 1] + kGuChunk - 1) / kGuChunk);
                ic += (x.n_embd + kDnChunk - 1) / kDnChunk;
                const int slot_cap = x.gpu_arm ? kCtMaxSlots : kCtCpuSlots;
                for (int i = 0; i < jb.n && ti < kCtCpuSlots; ++i) {
                    const int row = jb.row0 + i;
                    if (row < 0 || row >= slot_cap) continue;
                    x.ti_row[ti] = row;
                    x.ti_job[ti] = jj;
                    x.ti_tok[ti] = std::clamp(b->slot[row] / std::max(1, x.top_k), 0,
                                              std::max(0, x.rows - 1));
                    ++ti;
                }
            }
            /* The tail card's jobs are left in the box for the merge's fallback and are not this
             * arm's work, so the per-phase prefixes end at the CPU arm's own count. */
            x.n_jobs = n_cpu;
            x.job_ti[n_cpu] = ti;
            x.item0[0][n_cpu] = ia;
            x.item0[2][n_cpu] = ic;
            x.n_tail = ti;
            /* The activation rows, once: signed codes, per-lane bias, and scales. */
            const int nas = x.n_embd / x.a_group;
            for (int r = 0; r < x.rows; ++r) {
                prep_sel(isa, b->aq + (size_t)r * x.n_embd, x.n_embd,
                         x.a_q.data() + (size_t)r * kCtMaxEmbd,
                         x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                for (int s = 0; s < nas; ++s)
                    x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = b->as[(size_t)r * nas + s];
            }
            x.n_items[0] = ia; x.n_items[1] = ti; x.n_items[2] = ic;
            for (int p = 0; p < 3; ++p) x.base[p] = x.items[p].load(std::memory_order_relaxed);
            /* The test hook: one late answer, which the merge must survive. */
            if (x.stall_layer >= 0 && !x.stalled && x.rank == 0 && x.layer == x.stall_layer &&
                x.n_layers >= x.stall_after) {
                x.stalled = true;
                RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                         "sleep %d ms at layer %d, mailbox %u", x.rank, x.stall_ms, x.layer, seq);
                std::this_thread::sleep_for(std::chrono::milliseconds(x.stall_ms));
            }
            x.last_go_ns.store(rad_mono_ns(), std::memory_order_release);
            x.go.store(seq, std::memory_order_seq_cst);
            if (x.sleepers.load(std::memory_order_seq_cst) > 0) futex_wake_all(&x.go);
        } else {
            auto idle = [&] {
                const uint64_t now = rad_mono_ns();
                const uint64_t last_go = x.last_go_ns.load(std::memory_order_acquire);
                if (now < last_go || now - last_go < x.idle_ns) return;
                x.sleepers.fetch_add(1, std::memory_order_seq_cst);
                while (x.go.load(std::memory_order_seq_cst) == last)
                    futex_wait(&x.go, last, 1000);
                x.sleepers.fetch_sub(1, std::memory_order_seq_cst);
            };
            if (!ct_wait(&x.go, [&] { return x.go.load(std::memory_order_acquire) != last; }, idle,
                         x.go_stop))
                return;
            if (x.go_stop.load(std::memory_order_acquire)) return;
            seq = x.go.load(std::memory_order_acquire);
        }
        last = seq;
        const int64_t wmax = x.wmax;
        const int n_embd = x.n_embd;
        const int ash = x.a_group == 256 ? 1 : 0;

        /* Phase A: gate_up, items of kGuChunk weight rows of one job. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[0].fetch_add(1, std::memory_order_relaxed) - x.base[0]);
            if (k >= x.n_items[0]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int64_t n0 = (k - x.item0[0][j]) * kGuChunk;
            const int64_t n1 = std::min<int64_t>(n0 + kGuChunk, 2 * fc);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const int8_t* aq[kCtCpuSlots];
            const int32_t* abias[kCtCpuSlots];
            const float* asc[kCtCpuSlots];
            for (int r = 0; r < nr; ++r) {
                const int t = x.ti_tok[x.job_ti[j] + r];
                aq[r] = x.a_q.data() + (size_t)t * kCtMaxEmbd;
                abias[r] = x.a_bias.data() + (size_t)t * (kCtMaxEmbd / 8);
                asc[r] = x.a_sc.data() + (size_t)t * (kCtMaxEmbd / 128);
            }
            const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
            const uint16_t* S = (const uint16_t*)(uintptr_t)jb.gus;
            const int nb = n_embd / 128;
            float out[kCtCpuSlots];
            for (int64_t n = n0; n < n1; ++n) {
                dot_sel(isa, W + n * n_embd, S + n * nb, nb, aq, abias, asc, ash, nr, out);
                const int64_t col = (n / fc) * wmax + (n % fc);
                for (int r = 0; r < nr; ++r)
                    x.gbuf[(size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + col] = bfr(out[r]);
            }
        }
        barrier();

        /* Phase B: per tail row, silu(gate) * up, the rotation and the int8 quantiser. */
        for (;;) {
            const int64_t ti = (int64_t)(x.items[1].fetch_add(1, std::memory_order_relaxed) - x.base[1]);
            if (ti >= x.n_items[1]) break;
            const int64_t fc = x.wq[x.jobs[x.ti_job[ti]].cls & 1];
            const float* g = x.gbuf.data() + (size_t)ti * (2 * kCtMaxFf);
            float v[kCtMaxFf];
            for (int64_t i = 0; i < fc; ++i) {
                const float gt = g[i], up = g[wmax + i];
                v[i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
            }
            int8_t q[kCtMaxFf];
            for (int64_t b0 = 0; b0 < fc; b0 += 128) {
                fwht128(v + b0);
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[b0 + i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i) {
                    float c = v[b0 + i] * inv;
                    c = c > 127.f ? 127.f : (c < -127.f ? -127.f : c);
                    q[b0 + i] = (int8_t)std::nearbyint(c);
                }
                x.q_sc[(size_t)ti * (kCtMaxFf / 128) + b0 / 128] = sc;
            }
            prep_sel(isa, q, (int)fc, x.q_q.data() + (size_t)ti * kCtMaxFf,
                     x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8));
        }
        barrier();

        /* Phase C: down, items of kDnChunk weight rows of one job, bf16 rows into the plane. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[2].fetch_add(1, std::memory_order_relaxed) - x.base[2]);
            if (k >= x.n_items[2]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int nb = (int)(fc / 128);
            const int64_t n0 = (k - x.item0[2][j]) * kDnChunk;
            const int64_t n1 = std::min<int64_t>(n0 + kDnChunk, n_embd);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const int8_t* aq[kCtCpuSlots];
            const int32_t* abias[kCtCpuSlots];
            const float* asc[kCtCpuSlots];
            for (int r = 0; r < nr; ++r) {
                const int ti = x.job_ti[j] + r;
                aq[r] = x.q_q.data() + (size_t)ti * kCtMaxFf;
                abias[r] = x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8);
                asc[r] = x.q_sc.data() + (size_t)ti * (kCtMaxFf / 128);
            }
            const int8_t* W = (const int8_t*)(uintptr_t)jb.dn;
            const uint16_t* S = (const uint16_t*)(uintptr_t)jb.dns;
            float out[kCtCpuSlots];
            for (int64_t n = n0; n < n1; ++n) {
                dot_sel(isa, W + n * fc, S + n * nb, nb, aq, abias, asc, 0, nr, out);
                for (int r = 0; r < nr; ++r)
                    x.plane[(size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n] = rad_f32_to_bf16(out[r]);
            }
        }
        barrier();

        if (id == 0) {
            _mm_sfence();
            __atomic_store_n(x.done, seq, __ATOMIC_RELEASE);
            const uint64_t t1 = rad_mono_ns();
            ++x.n_layers;
            x.n_jobs_tot += (uint64_t)x.n_jobs;
            x.n_rows_tot += (uint64_t)x.n_tail;
            for (int j = 0; j < x.n_jobs; ++j) {
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                x.bytes_tot += (uint64_t)(2 * fc * n_embd + (int64_t)n_embd * fc) * 33 / 32;
            }
            x.busy_us += (double)(t1 - t0) * 1e-3;
            if (t1 - x.last_log_ns > 20000000000ull) {
                x.last_log_ns = t1;
                const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
                RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, "
                         "%.1f us a layer, %.1f GB/s; merge timeouts %llu; idle sleeps %llu, "
                         "late wakes %llu%s",
                         x.rank, (unsigned long long)x.n_layers,
                         (double)x.n_jobs_tot / (double)x.n_layers,
                         (double)x.n_rows_tot / (double)x.n_layers, x.busy_us / (double)x.n_layers,
                         x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                         (unsigned long long)x.hst->timeouts, (unsigned long long)x.t0_sleeps,
                         (unsigned long long)x.t0_late, "");
                if (x.check)
                    RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, "
                             "max abs %.3e", x.rank, (unsigned long long)x.hst->checked_rows, rel,
                             x.hst->max_abs);
            }
        }
    }
}

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n, const CtOpen& o) {
    if (ct_ || device_is_host()) return;
#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
    /* The post/merge kernels are HIP-only. */
    (void)lo; (void)hi; (void)n;
#else
    /* This arm runs on the kernels ct_isa() resolves -- AVX-512 F/BW/VNNI, or AVX2+FMA+VNNI, or it
     * does not run. The MAILBOX below is not the arm's: it is the GPU tail's substrate too, one
     * pinned plane and one merge that both producers publish into, so a host whose ISA cannot run
     * this arm still opens it and merely leaves the CPU claiming no expert (`cap` 0, no worker).
     * Refusing the whole open, as upstream does, is right for the arm and wrong for the tail. */
    const bool arm_ok = ct_isa() != 0;
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    x->nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", 7), 1, 32);
    /* The arm's own switch comes from bringup (CtOpen::cpu_arm, which reads the CPU arm's
     * RADIANCE_CPU_TAIL and turns it off when the model has a gpu-tail:): the mailbox, the plane
     * and the merge are opened for the GPU tail too, and with the CPU arm off this arm claims no
     * expert (cap 0). `isa_off` is the third way an arm can be off -- asked for, and this host
     * cannot run it -- and it is what the close-time line reports. */
    x->cpu_arm = o.cpu_arm && arm_ok;
    x->isa_off = o.cpu_arm && !arm_ok;
    x->gpu_arm = o.gpu_arm;
    x->cap = x->cpu_arm
                 ? std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtCpuMaxJobs), 0, kCtMaxJobs)
                 : 0;
    /* CHECK puts the MAILBOX in check mode, because the mode is a property of the pass (nothing is
     * permuted), not of an arm; both arms compare against the same rows. RADIANCE_CPU_TAIL_CHECK
     * stays as the CPU arm's own diagnostic switch. */
    x->check = o.check || env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    x->idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    const int watchdog_ms = env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000);
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0 && (!o.gpu_arm || o.cpu_arm)) return;
    if (rad_dev_set(device_) < 0) return;
    /* THE TILE THIS MAILBOX IS OPENED FOR (CtOpen::gpu_arm). With no tail on this rank the widest
     * pass that can reach the mailbox is the CPU arm's 16 rows, so its plane, its fallback buffer
     * and its host scratch keep the sizes they had before the mailbox grew: a CPU-tail run does not
     * pay 20 MiB of pinned plane and 12 MiB of fallback for a pass it refuses. */
    const int mslot = o.gpu_arm ? kCtMaxSlots : kCtCpuSlots;
    x->limit = ct_watchdog_ticks(watchdog_ms, rad_ct_wall_clock_khz(device_), &x->wall_khz);
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)mslot * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 4 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    /* ct_fallback_job indexes `fb` per merge block (kCtMergeBlocks x kCtCpuRows = 1.25 MiB fixed),
     * independent of the mailbox's tile width. */
    x->fb    = (float*)rad_dev_alloc((int64_t)kCtMergeBlocks * kCtCpuRows * 2 * kCtFbFf * 4,
                                     RAD_MEM_DEVICE);
    const bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
                    rad_dev_device_ptr(x->box) == (void*)x->box &&
                    (x->pools.n == 0 ||
                     rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) ==
                         (void*)(uintptr_t)x->pools.lo[0]) &&
                    rad_memset_async(x->ctl, 0, sizeof(CtCtl), stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    std::memset(x->done, 0, 64);
    std::memset(x->plane, 0, (size_t)mslot * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 4 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->layers.resize(kCtMaxLayers);
    if (x->cpu_arm) {
        x->a_q.assign((size_t)kCtCpuRows * kCtMaxEmbd, 0);
        x->a_bias.assign((size_t)kCtCpuRows * (kCtMaxEmbd / 8), 0);
        x->a_sc.assign((size_t)kCtCpuRows * (kCtMaxEmbd / 128), 0.f);
        x->gbuf.assign((size_t)kCtCpuSlots * 2 * kCtMaxFf, 0.f);
        x->q_q.assign((size_t)kCtCpuSlots * kCtMaxFf, 0);
        x->q_bias.assign((size_t)kCtCpuSlots * (kCtMaxFf / 8), 0);
        x->q_sc.assign((size_t)kCtCpuSlots * (kCtMaxFf / 128), 0.f);
    }
    x->last_log_ns = rad_mono_ns();
    x->group_key = registry_;
    x->group_dead = ct_group_dead_acquire(x->group_key);
    CtState* xs = x.get();
    const std::string stall_s =
        xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                   xs->stall_layer, (unsigned long long)xs->stall_after)
                             : std::string();
    const char* const stall = stall_s.c_str();
    if (xs->cpu_arm)
        RAD_INFO("rank %d: cpu tail armed (int8 rotated experts, AVX-512 VNNI): %d workers once a "
                 "layer binds, at most %d experts a layer%s, %d pool range(s), "
                 "workers block after %llu ms idle, watchdog %llu ms (%llu kHz wall clock) then the "
                 "card recomputes, off after %d timeouts%s",
                 rank_, xs->nthr, xs->cap,
                 xs->check ? ", CHECK mode (the card computes them too)" : "", xs->pools.n,
                 (unsigned long long)(xs->idle_ns / 1000000ull), xs->limit / xs->wall_khz,
                 xs->wall_khz, xs->max_timeouts, stall);
    else if (xs->isa_off)
        RAD_INFO("rank %d: cpu tail arm off (int8 rotated experts, AVX-512 F/BW/VNNI): this host "
                 "has no AVX-512 F/BW/VNNI, so the CPU claims no expert and starts no worker; the "
                 "mailbox %s: %d pool range(s), watchdog %llu ms (%llu kHz wall clock)%s",
                 rank_, xs->gpu_arm ? "is open for the GPU tail only" : "serves nothing here",
                 xs->pools.n, xs->limit / xs->wall_khz, xs->wall_khz, stall);
    else
        RAD_INFO("rank %d: cpu tail mailbox opened (int8 rotated experts) for the GPU tail only: "
                 "the CPU arm claims no expert (gpu-tail is set, and the two arms are exclusive); "
                 "%d pool range(s), watchdog %llu ms (%llu kHz wall clock)%s",
                 rank_, xs->pools.n, xs->limit / xs->wall_khz, xs->wall_khz, stall);
    ct_ = std::move(x);
#endif
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    ct_stop_workers(x);
    /* THE MAILBOX'S HEALTH, said whenever the card refused a launch: that is a layer-pass whose
     * rows nobody was handed, and it must never be silent. (The post declining on the host -- an
     * unbound table, a layer neither arm serves -- is not this: it is the architecture's own
     * answer and costs nothing.) */
    if (x.post_failed)
        RAD_INFO("rank %d: the card refused %llu of the %llu mailbox launches this run -- a refused "
                 "launch hands no arm its rows", x.rank, x.post_failed, x.post_calls);
    if (x.n_layers) {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, merge "
                 "timeouts %llu; check rows %llu rel l2 %.3e max abs %.3e", x.rank,
                 (unsigned long long)x.n_layers, (double)x.n_jobs_tot / (double)x.n_layers,
                 x.busy_us / (double)x.n_layers, (unsigned long long)x.hst->timeouts,
                 (unsigned long long)x.hst->checked_rows, rel, x.hst->max_abs);
        /* What the MERGE waited for the arm's done word, which is what the ladder actually costs:
         * the arm's own pass time says nothing about how long the rank card was blocked on it. */
        const double k = 1000.0 / (double)x.wall_khz;   /* ticks -> us (CtCtl's clock) */
        RAD_INFO("rank %d: the CPU arm's done word held a layer %.1f us", x.rank,
                 (double)x.hst->cwait_ticks * k / (double)x.n_layers);
    } else if (x.post_launched) {
        /* THE TAIL'S OWN FIGURES, all of them differences between stamps taken in different kernels
         * on the card's clock -- which is the only way they survive the compiler (CtCtl). Read back
         * once, here, from the counters the post and merge kernels keep in device memory.
         *   a layer-pass: publish to publish, the window a mailbox has to fit inside;
         *   window: how much of it had gone by when this rank's card came to collect;
         *   polls: the merge's iterations of the tail's done word -- polls, not the clock, because
         *     a clock read inside the loop folds against itself and reports nothing. One poll of a
         *     word that is not there costs ~0.9 us (a system-scope load), and an EXTRA poll of one
         *     that is there costs 0.168 us (5,000 of them cost 33.6 ms a step), which is how the
         *     loop is shown to be on the token's critical path rather than beside it. */
        CtCtl c;
        std::memset(&c, 0, sizeof(c));
        if (rad_memcpy_async(&c, x.ctl, sizeof(CtCtl), stream_) >= 0 &&
            rad_stream_sync(stream_) >= 0) {
            const double k = 1000.0 / (double)x.wall_khz;   /* ticks -> us (CtCtl's clock) */
            RAD_INFO("rank %d: gpu tail: a layer-pass is %.1f us on the card's clock, publish to "
                     "publish, over %u pass(es); a mailbox reached this card's merge %.1f us after "
                     "its publish and polled the tail's done word %.0f times (%u of %llu layer-passes "
                     "a mailbox was launched for)",
                     x.rank,
                     c.gpass_n ? (double)c.gpass_ticks * k / (double)c.gpass_n : 0.0, c.gpass_n,
                     c.gmerge_n ? (double)c.gwindow_ticks * k / (double)c.gmerge_n : 0.0,
                     c.gmerge_n ? (double)c.gmerge_spins / (double)c.gmerge_n : 0.0,
                     c.gmerge_n, (unsigned long long)x.post_launched);
        }
    } else if (x.cpu_arm) {
        /* Armed and never asked: the block calls the tail only for the form ct_bind accepts, and a
         * model with none of it (every routed expert a trellis/IQR codebook, bf16, or anything but
         * plain int8 rotated) never posts. Said at close so "RADIANCE_CPU_TAIL=1 changed nothing"
         * has a reason in the log instead of being read as a measurement. */
        RAD_INFO("rank %d: cpu tail: armed but never engaged: no routed layer of this model was "
                 "the form it serves (plain int8 rotated experts, i8 codes at group 128 with bf16 "
                 "1x128 scales, two parity classes) -- see docs/CPU-TAIL.md",
                 x.rank);
    } else if (x.isa_off) {
        /* Asked for and never armed: this host has no AVX-512 F/BW/VNNI (said at open). The mailbox
         * existed for the GPU tail, which may or may not have been asked for too -- either way this
         * arm ran nothing, and "RADIANCE_CPU_TAIL=1 changed nothing" has its reason in the log. */
        RAD_INFO("rank %d: cpu tail: arm off, this host has no AVX-512 F/BW/VNNI, so no expert was "
                 "computed on the CPU and no worker ever started%s -- see docs/CPU-TAIL.md",
                 x.rank,
                 x.gpu_arm ? "; the mailbox serves the GPU tail alone"
                           : ", and no tail card is armed here either, so the mailbox serves nothing");
    } else {
        /* Opened for the GPU tail only (CtOpen::cpu_arm false): the mailbox exists so ct_post has
         * a plane to hand the tail's rows to, and this arm never claimed an expert. That is the
         * arm's own switch, not a property of the model -- the model's form may well be one it
         * serves, and it still computes nothing here. */
        RAD_INFO("rank %d: cpu tail: mailbox closed, the CPU arm was never armed on this rank: the "
                 "mailbox was opened for the GPU tail alone (the arms are exclusive on every rank "
                 "that arms one) -- see docs/CPU-TAIL.md",
                 x.rank);
    }
    ct_group_dead_release(x.group_key, x.group_dead);
    ct_free(x);
    ct_.reset();
}

/* The layer's map from expert place to its four table entries; false until every table is bound.
 * Host memory only, so it may run inside a recorded pass. */
bool Ctx::ct_bind(int layer, const RadCpuTail& d) {
    CtState& x = *ct_;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 4;
    bool all = true;
    for (int64_t e = 0; e < d.n_reg; ++e) {
        void** ent[4] = {};
        int32_t part_slots[4] = { -1, -1, -1, -1 };
        const int64_t fc = d.wq[e & 1];
        /* `parts` is the CPU arm's own four handles and a tail-only pass has none: the map is then
         * all-null, which is exactly "no expert of this layer is the CPU arm's" and leaves the GPU
         * arm's list (built from the slot map) the only one. */
        bool usable = d.parts && fc > 0 && d.n_embd > 0 && program_ != nullptr;
        for (int k = 0; k < 4 && usable; ++k) {
            const rad_weight w = d.parts[e * 4 + k];
            if (!w || (size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0 ||
                (size_t)w >= program_->weights.size()) {
                usable = false;
                break;
            }
            /* Only plain row-major int8 codes + bf16 1x128 scales (no relayout / bit-packed
             * trellis / f32 scales) are readable by ct_worker and ct_fallback_job. */
            const WeightInfo& wi = program_->weights[(size_t)w];
            const uint32_t want_dt = (k == 0 || k == 2) ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
            const int64_t want_b = (k == 0) ? (2 * fc * d.n_embd)
                                 : (k == 1) ? (2 * fc * (d.n_embd / 128) * 2)
                                 : (k == 2) ? (d.n_embd * fc)
                                            : (d.n_embd * (fc / 128) * 2);
            const int64_t got_b = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
            if (!wi.layout_tag.empty() || wi.decl.dtype != want_dt || got_b != want_b) {
                usable = false;
                break;
            }
            const WMemb& m = wmemb_[(size_t)wmemb_head_[w]];
            if (m.next >= 0) { usable = false; break; }
            const WeightTable& t = wtabs_[(size_t)m.slot];
            if (!t.dev || !t.checked) { all = false; usable = false; break; }
            ent[k] = (void**)t.dev + m.entry;
            part_slots[k] = m.slot;
        }
        if (usable) {
            std::vector<int32_t>& sl = x.layers[(size_t)layer].slots;
            for (int k = 0; k < 4; ++k)
                if (part_slots[k] >= 0 && std::find(sl.begin(), sl.end(), part_slots[k]) == sl.end())
                    sl.push_back(part_slots[k]);
        }
        for (int k = 0; k < 4; ++k)
            __atomic_store_n(&map[e * 4 + k], usable ? (void*)ent[k] : nullptr, __ATOMIC_RELAXED);
    }
    return all;
}

/* table_refresh's patch walk for ct_post, which runs ahead of the GEMM that owns the table: an
 * entry that has no pointer yet (a file-tier unit the stager has not staged) is written null, so
 * ct_post leaves that expert on the card, instead of failing the step; and the pending entries stay
 * pending, so the GEMM's own refresh after the stager patches them again. */
int Ctx::ct_refresh_live(WeightTable& t) {
    if (!t.checked || !t.dev) return RAD_OK;
    WtabBatch b;
    const size_t slot = (size_t)(&t - wtabs_.data());
    auto one = [&](int64_t e) -> int {
        if (e < 0 || e >= t.n) return RAD_OK;
        void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
        for (uint32_t i = 0; i < b.patch.n; ++i)
            if (b.slot[i] == slot && b.ent[i] == e) { b.patch.val[i] = p; return RAD_OK; }
        if (t.cur[(size_t)e] == p) return RAD_OK;
        const uint32_t k = b.patch.n;
        b.patch.dst[k] = static_cast<void**>(t.dev) + e;
        b.patch.val[k] = p;
        b.slot[k] = slot;
        b.ent[k] = e;
        if (++b.patch.n == (uint32_t)kWtabPatch) RAD_TRY(wtab_dispatch(b));
        return RAD_OK;
    };
    if (t.full) {
        for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
    } else {
        for (int32_t e : t.pend) RAD_TRY(one(e));
    }
    return wtab_dispatch(b);
}

/* One weight table brought up to the mover's residency ahead of the post, recorded on a tape as a
 * kTapeCtTable step (the play refreshes the same table again). */
int Ctx::ct_refresh_slot(int32_t slot) {
    if (slot < 0 || (size_t)slot >= wtabs_.size()) return RAD_OK;
    WeightTable& t = wtabs_[(size_t)slot];
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtTable;
        st.lane = (uint8_t)lane_;
        st.opd = 1;
        st.a = slot;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (t.full || !t.pend.empty()) rc = ct_refresh_live(t);
    if (rec_) tape_pause(false);
    return rc;
}
int Ctx::ct_post(const RadCpuTail* d) {
    if (ct_) ++ct_->post_calls;
    /* THE HOST SKIP: a pass that NEITHER arm can serve must not launch the pair at all.
     *
     * Measured on this rig: with the machinery armed and both arms claiming nothing
     * (RADIANCE_CPU_TAIL=1 RADIANCE_CPU_TAIL_MAX=0), decode runs 157.3/160.2 tok/s against
     * 166.7/170.7 for the same binary with no tail armed at all -- the whole armed-arm loss, with
     * zero mailboxes, zero worker, zero merge wait. The two kernel boundaries ct_post and ct_merge
     * add to every layer-pass cost 31.6 us of a 147 us layer. A tail-off engine never creates this
     * machinery (ct_open is not called), so a rung that pays it unconditionally starts 7-9% down
     * before it computes anything.
     *
     * The decision needs no card read: the CPU arm's share is `cap`, and the tail's share of THIS
     * layer is the mirror's own plan (`L.bound`: at least one of the layer's experts is resident,
     * gputail.cpp). Returning 0 is the engine's existing "this layer stays on the card" answer, and
     * rad_block_moe_q.h:2312 skips the merge with it, so one answer removes both launches. */
    if (!ct_ || !d) return 0;
    CtState& x = *ct_;
    if (x.cap <= 0 && !(gt_ && d->layer >= 0 && d->layer < kCtMaxLayers &&
                        gt_->layers[(size_t)d->layer].bound)) {
        if (gt_) ++gt_->st.host_skip;
        return 0;   /* the host skip */
    }
    if (d->layer < 0 || d->layer >= kCtMaxLayers || d->rows <= 0 || d->rows > kCtMaxRows ||
        d->rows * d->top_k > kCtMaxSlots || d->n_reg <= 0 || d->n_reg > kCtMaxNe ||
        d->n_embd > kCtMaxEmbd || d->n_embd % 128 || (d->a_group != 128 && d->a_group != 256) ||
        d->n_embd % d->a_group ||
        d->wmax > kCtMaxFf || d->wq[0] % 128 || d->wq[1] % 128 ||
        d->n_embd > kCtFbEmbd || d->wmax > kCtFbFf || d->wq[0] > d->wmax || d->wq[1] > d->wmax)
        return 0;   /* outside what the merge's fallback serves: the layer stays on the card */
    /* THE CPU ARM'S OWN TILE, WHICH IS NOT THE MAILBOX'S. This pass may be up to kCtMaxRows wide
     * because the TILE is the tail's, but the CPU arm's kernels hold a 16-row activation tile in
     * LDS: a wider pass posted to it would compute sixteen rows' worth of tokens for every row of
     * the pass (its worker clamps each row's index into that tile). So a pass without a tail-served
     * layer has to fit the arm's tile, and one that does not stays on the card -- the same answer
     * as any other layer neither arm serves. */
    const bool tail_here = gt_ && d->layer >= 0 && d->layer < kCtMaxLayers &&
                           gt_->layers[(size_t)d->layer].bound;
    if (!tail_here && (d->rows > kCtCpuRows || d->rows * d->top_k > kCtCpuSlots)) return 0;
    /* `d->parts` is the CPU arm's four handles an expert and a layer the CPU arm cannot serve has
     * none: it used to be part of the test above, so a mailbox posted for the tail alone -- which is
     * every model whose experts are not plain int8 -- was refused here and the tail was never asked
     * anything (measured: 10,332 experts mirrored, 0 rows served). */
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.wq[0] = d->wq[0]; L.wq[1] = d->wq[1]; L.wmax = d->wmax;
        L.seen = true;
    }
    if (!L.bound) {
        L.slots.clear();
        L.bound = ct_bind(d->layer, *d);
        if (!L.bound) {
            /* Before the GEMMs' first issue: the pass stays on the card, and no recording of it is
             * kept (the next issue refreshes and posts; see ct_unready_). */
            ct_unready_ = true;
            return 0;
        }
        /* THE POOL EXISTS ONLY IF THE ARM DOES. `RADIANCE_CPU_TAIL` unset means this arm claims no
         * expert (`cap = 0`); its workers would then be seven host threads woken by `box->seq` on
         * every layer-pass to find nothing to do -- measured at 8.1 s of CPU inside a 4.2 s decode
         * window on an eight-core box, two cores burnt beside the rank's single-threaded host path,
         * which is where the ladder's ~10% went. */
        if (!x.started && x.cpu_arm) {
            x.started = true;
            CtState* xs = &x;
            for (int i = 0; i < xs->nthr; ++i) xs->thr.emplace_back([xs, i] { ct_worker(*xs, i); });
            RAD_INFO("rank %d: cpu tail: %d workers started at layer %d", rank_, xs->nthr,
                     d->layer);
        }
    }
    /* The card's entries as the mover has them now, not as the last pass left them (an expert
     * promoted out of the pool since may have its old slot refilled): a table is otherwise
     * refreshed only at its GEMM's issue, after this post. A host step on a tape (kTapeCtTable).
     * A file-tier entry not staged yet reads null: that expert stays on the card. */
    for (int32_t slot : L.slots) RAD_TRY(ct_refresh_slot(slot));
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    const char* aq = (const char*)buf_ptr(d->aq);
    const char* as = (const char*)buf_ptr(d->as);
    if (!eoff || !sorted || !aq || !as) return 0;
    const char* ew_base = d->ew ? (const char*)buf_ptr(d->ew) : nullptr;
    const void* ew = ew_base ? (const void*)(ew_base + d->r0 * d->top_k * (d->ew_f32 ? 4 : 2)) : nullptr;
    const int gather_mode = (tail_here && !x.cpu_arm && !x.check && d->gather_tail && ew &&
                             gt_ && gt_->d2h_mode > 0 && gt_->gmeta && gt_->done_cnt)
                                ? gt_->d2h_mode
                                : 0;
    /* Always pass host-pinned gt_->gdone to ct_post: it is published unconditionally on every
     * pass (gather_mode 0, 1, and GtRc::Nop), so timeout-recovery claims across gather_mode
     * transitions never poll a stale p2p_gdone. p2p_gdone is used exclusively by ct_merge_add. */
    const uint32_t* gd = gt_ ? gt_->gdone : nullptr;
    const int64_t n_as = d->n_embd / d->a_group;
    if (rad_ct_post_launch(eoff, sorted, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4), x.pools,
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, x.cap, x.check, x.box, x.done, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax,
                           gt_ ? gt_->box : nullptr, gd,
                           x.hst, ew, d->ew_f32, gather_mode, (void*)cur_stream())) {
        ++x.post_failed;      /* the card refused the launch: no arm was handed this pass */
        return RAD_E_DEVICE;
    }
    ++x.post_launched;
    return gather_mode > 0 ? 2 : 1;
}

int Ctx::ct_merge(rad_buf edn, int64_t n_embd) {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(edn);
    if (!y) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, gt_ ? gt_->gdone : nullptr, x.plane, y,
                            (int)n_embd,
                            x.check, x.hst, x.box, x.fb, gt_ ? gt_->gchk : nullptr, x.limit,
                            x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

int Ctx::ct_merge_add(rad_buf dst, int64_t r0, int64_t n_embd) {
    if (!ct_ || !gt_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(dst);
    if (!y) return RAD_E_INVAL;
    const uint32_t* gd = gt_->p2p_gdone ? gt_->p2p_gdone : gt_->gdone;
    const void* pl = gt_->p2p_plane ? (const void*)gt_->p2p_plane : (const void*)x.plane;
    if (rad_ct_merge_add_launch(x.ctl, gd, gt_->gmeta, pl, y + r0 * n_embd,
                                (int)n_embd, x.hst, x.limit, x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    const int was_idle = x.eng_idle.exchange(0, std::memory_order_acq_rel);
    x.kick.fetch_add(1, std::memory_order_release);
    if (was_idle || x.t0_sleeping.load(std::memory_order_acquire)) ct_futex_wake_all(&x.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(rad_mono_ns());
        x.eng_idle.store(1);
    }
}

/* Reconciles this rank's `hst->dead` with its engine's shared `group_dead` so sibling TP ranks of
 * the same engine stay on the same path without poisoning unrelated engines in a fleet process.
 * Returns true once when a peer rank switched off first and this rank must write `ctl->dead`. */
bool ct_poll_dead(CtState& x) {
    auto* gdead = x.group_dead.get();
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_RELAXED);
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for this engine "
                "(pure GPU path, requests unaffected)", x.rank, t);
        if (gdead) gdead->store(1, std::memory_order_release);
        return false;
    }
    if (!x.dead_told && gdead && gdead->load(std::memory_order_acquire)) {
        x.dead_told = true;
        return true;
    }
    return false;
}

/* After a step's collect: one WARN per merge that ran past the watchdog (the card recomputed its
 * jobs, the output is correct), one ERR when the tail switched itself off. */
int Ctx::ct_poll() {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t != x.told_timeouts) {
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (watchdog "
                 "%llu ms); the card recomputed its %u CPU experts, the step's output is unaffected "
                 "(event %llu of %d before the tail switches off%s)",
                 rank_, x.hst->err_layer, (double)x.hst->wait_ticks / (double)x.wall_khz,
                 x.limit / x.wall_khz,
                 x.hst->fallback_jobs, t, x.max_timeouts,
                 t - x.told_timeouts > 1 ? fmt("; %llu events since the last step",
                                               t - x.told_timeouts).c_str() : "");
        x.told_timeouts = t;
    }
    if (ct_poll_dead(x)) {
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too for "
                    "this engine (pure GPU path, requests unaffected)", rank_);
    }
    /* THE REFUSED POST. The mailbox could not be claimed while the tail held experts of the layer,
     * so the pass had no address on this card for them at all: ct_post_k dropped their runs and
     * flagged the mailbox. Nothing can serve those rows -- the pool was sized net of them -- so the
     * step is short by real work, not slow by a little. The engine stops, with the layer named. */
    if (__atomic_load_n(&x.hst->declined, __ATOMIC_ACQUIRE)) {
        RAD_ERR("rank %d: gpu tail: the post was refused at layer %d (a mailbox was still in flight, "
                "or an arm is off) and that layer's experts live on the tail card alone, so its rows "
                "have no address on this one. This run cannot continue: the engine stops here.",
                rank_, x.hst->err_layer);
        return RAD_E_STATE;
    }
    /* THE UNRECOVERABLE ONE. A merge that timed out with a tail expert the host pool no longer holds
     * could not recompute it -- the pool was sized net of the tail, so that expert's bytes exist on
     * one card and nowhere else. The step's rows are therefore not wrong by a little, they are
     * missing, and every later pass would read them from an address that is not there. There is no
     * fallback to build: the engine stops. */
    if (__atomic_load_n(&x.hst->unbacked, __ATOMIC_ACQUIRE)) {
        RAD_ERR("rank %d: gpu tail: the merge at layer %d timed out and one of its %u jobs was the "
                "tail's alone (its bytes are in that card's slab, not in the host pool), so the "
                "step's rows cannot be recomputed. This run cannot continue: the engine stops here.",
                rank_, x.hst->err_layer, x.hst->fallback_jobs);
        return RAD_E_STATE;
    }
    return RAD_OK;
}

}  /* namespace rad */
