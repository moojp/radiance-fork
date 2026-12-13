/* moe_probe.cpp -- where the GPU tail's per-mailbox time goes: the three launches the tail
 * dispatches, at the geometry the tail dispatches them at, one axis at a time.
 *
 * The question this answers is a deployment one and it was answered wrongly once already. The tail
 * card (gfx1031, RX 6700 XT) computes a mailbox's routed experts with libr2d's `moe_gemm_q`
 * (row `r2d_moe_gemm_q_i8`), a gated quantiser, and `moe_gemm_q` again. In the live engine that
 * chain measured 95 us for the gate_up, 98 us for the quantiser and 173 us for the down
 * (`RADIANCE_GPU_TAIL_SPLIT=1`), against 17.3 / - / 8.2 us for the *dense*
 * `gemm_nt_q` at the same N, K and one row -- a 4x and a 15x gap that was read as "the routed row is
 * slow".
 *
 * Two things are wrong with that comparison, and neither is the routed row's arithmetic:
 *
 *   1. it is not the same kernel. `gemm_nt_q` is libr2d's dense linear; the tail dispatches
 *      `moe_gemm_q`, a different row with a different tile (a segment of one expert's run against
 *      32 output columns, one wave per 4 columns). `rad-gt-bench` measured the proxy because the
 *      routed form has no plain weight: it takes a table of per-expert planes.
 *   2. it is not the same operands. The tail presents the expert as a POINTER TABLE into its slab
 *      (RAD_WTAB, stride[0] = 0), its activation is `a_order=sorted` and gathered by hand, its row
 *      count T is padded up to a multiple of `top_k` (8 at this model, so 8 rows for 1.4 real
 *      ones), and -- the one nothing in the design record mentions -- the DOWN GEMM STORES INTO
 *      PINNED HOST MEMORY, the merge's plane, which is a write across PCIe rather than into VRAM.
 *      The benchmark's output was a device buffer.
 *
 * So this tool times the three launcher calls with every one of those axes as a flag, and prints
 * per case: the grid the launcher will use, the live blocks and the bytes they read, the time, the
 * GB/s that implies, and what one expert costs if the case holds `--live` experts.
 *
 * ================================================================== the method, and its honesty
 *
 * Device events bracket a batch of `--iters` launches on the stream, the same way
 * tools/kbench_timer.cpp does, so host submission is outside the interval and nothing is measured
 * on a cold code object (a warm-up batch precedes the timed ones). Three
 * regimes, because the live path is not a back-to-back loop and two of its measured stages are
 * inflated by the instrument rather than by the card:
 *
 *   dense   `--iters` launches back to back, one event pair. The card's steady state: the DPM is
 *           boosted, the plane is hot in the Infinity Cache after the first launch.
 *   sync    a `rad_stream_sync` after every launch, which is exactly what
 *           `RADIANCE_GPU_TAIL_SPLIT=1` inserts before each of its stage marks (core/runtime/
 *           gputail.cpp, `mark`). The difference from `dense` is the instrument, not the kernel.
 *   sparse  one event pair around one launch, then a sleep of `--gap-us`: the live duty cycle, where
 *           the card is idle between mailboxes and the DPM may have fallen to another level. With
 *           `--clocks` the tool samples the card's DPM state throughout and reports the share of
 *           samples at each level, so "the card was at 500 MHz" is a measurement and not a theory.
 *
 * What these numbers are not: the operands are drawn from `--seed` and nothing is checked, so the
 * arithmetic is meaningless. A kernel that returned RAD_OK without computing would be timed as
 * zero. The bytes are the codes and the scale planes the launcher's grid makes the card read (the
 * kernel's own run/tile rule, recomputed here), which is the denominator a GB/s figure needs and
 * the one the design record used wrongly: a run of 7 rows with a segment of 4 reads its expert's
 * plane TWICE, and a padded row count is what produces a 7-row run for a 1-row expert.
 */
#include "iface.h"
#include "rad_device.h"
#include "device/device.h"
#include "device/aql.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

namespace {

/* ---- the expert the chain describes -------------------------------------------------------- */
constexpr int64_t kNe     = 2048;      /* hidden width: gate_up's K and down's N -- Qwen4-35B-A3B's */
constexpr int64_t kFf     = 512;       /* the expert's width: gate_up's half, down's K (the same model) */
constexpr int64_t kUpRows = 2 * kFf;   /* gate_up is [2*ff, n_embd], gate half first */
constexpr int64_t kGroup  = 128;       /* the quantiser's group along K on both sides */
constexpr const char* kDtype = "i8a8h";

constexpr int64_t kUpCodes        = kUpRows * kNe;   /* 2,097,152 B */
constexpr int64_t kDownCodes      = kNe * kFf;       /* 1,048,576 B */
constexpr int64_t kUpScaleBytes   = kUpRows * (kNe / kGroup) * 2;   /* 32,768 B */
constexpr int64_t kDownScaleBytes = kNe * (kFf / kGroup) * 2;       /* 16,384 B */

constexpr float    kScaleF32  = 1.0f / 512.0f;
constexpr uint16_t kScaleBf16 = 0x3B00;

/* One expert's four planes, in the slab the tail mirrors, in the order core/runtime/gputail.cpp's
 * gt_parts lays them down. */
constexpr int64_t kSlotBytes = kUpCodes + kUpScaleBytes + kDownCodes + kDownScaleBytes;
constexpr int64_t kGuOff = 0;
constexpr int64_t kGusOff = kGuOff + kUpCodes;
constexpr int64_t kDnOff = kGusOff + kUpScaleBytes;
constexpr int64_t kDnsOff = kDnOff + kDownCodes;

/* The row's own segment height: `avg = ceil(T / n_expert)` rounded up to a power of two, at most
 * 16. Recomputed so a case's arm and the number of blocks its runs cost can be stated -- MT is what
 * turns 8 padded rows into two reads of an expert's plane. */
int seg_mt(int64_t T, int64_t ne) {
    int64_t avg = (T + ne - 1) / ne;
    if (avg < 1) avg = 1;
    int mt = 1;
    while (mt < avg && mt < 16) mt <<= 1;
    return mt;
}

/* What the launcher's grid is: (ceil(N / 32), ceil(T/MT) + n_expert) blocks of 256 threads
 * (kSlots 32, kSegThreads 8 * kWave at kWave 32). */
struct Grid {
    int64_t x = 0, y = 0, live = 0, tiles = 0, nexp = 0;
    int64_t bytes = 0;              /* codes + scale planes the live blocks read */
};

Grid grid_of(int64_t N, int64_t K, int64_t T, int64_t ne, const std::vector<int32_t>& off,
             int64_t plane_codes, int64_t plane_scales) {
    Grid g;
    const int mt = seg_mt(T, ne);
    g.x = (N + 31) / 32;
    /* moe_tile_of: a run is [off[e], off[e+1]) with the last entry forced to T; a run of n rows is
     * ceil(n / MT) tiles. Every column block of a tile reads ITS 32 weight rows, so a tile's column
     * blocks together read the expert's plane exactly once -- and a SECOND tile of the same expert
     * reads it again. That is the figure that matters: the plane is the traffic. */
    int64_t lo = 0, ntiles = 0, nlive = 0;
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t raw = (e + 1 == ne) ? T : (int64_t)off[(size_t)e + 1];
        const int64_t hi = std::min<int64_t>(std::max<int64_t>(raw, lo), T);
        const int64_t n = (hi - lo + mt - 1) / mt;
        if (n > 0) {
            ++nlive;
            ntiles += n;
            g.bytes += n * (plane_codes + plane_scales);
        }
        lo = hi;
    }
    g.tiles = ntiles;
    g.nexp = nlive;
    /* One TILE is one set of column blocks: the grid is sized from the tiles' upper bound, and a
     * block past the last tile leaves at once. So the blocks that do work are tiles x column blocks,
     * not experts x column blocks -- a run of 7 rows at MT 4 is two tiles and two reads of its
     * plane. */
    g.live = ntiles * g.x;
    g.y = (T + mt - 1) / mt + ne;
    return g;
}

void usage() {
    std::printf(
        "rad-moe-probe -- the GPU tail's three launches, at the tail's geometry, one axis a flag\n"
        "\n"
        "usage: rad-moe-probe [options]\n"
        "\n"
        "  --device N        the card (default 0)\n"
        "\n"
        "The weight geometry is Qwen4-35B-A3B's -- n_embd 2048, ff 512, int8 rotated at group 128 --\n"
        "and is compiled in: --rows, --ne, --topk and --vrun move the LAUNCH, not the tensors. Another\n"
        "model's shapes are a change to kNe/kFf at the top of this file.\n"
        "\n"
        "  --home DIR        the plugin search path; default $RADIANCE_HOME\n"
        "  --kernels A:B     the kernel libraries to load, first wins\n"
        "  --reps N          timed batches, median reported (default 15)\n"
        "  --iters N         launches per batch (default 20)\n"
        "  --seed N          the draw the operands are filled from (default 1)\n"
        "  --rows T          the padded row count the projected GEMM is launched with (default 8,\n"
        "                    which is gt_pad_rows(1..8, top_k 8): what a real mailbox has)\n"
        "  --ne N            n_expert in the launch's frozen geometry (default 2, the compact space)\n"
        "  --live N          experts among `--ne` that own rows (default: same as --ne)\n"
        "  --runs a,b,...    the run lengths themselves, in expert order, over `--ne` entries (they\n"
        "                    must sum to --rows). Overrides --live. The live mailbox's are 1 and 7:\n"
        "                    one real row and the top_k pad, which is what makes the last expert read\n"
        "                    its plane twice.\n"
        "  --topk N          top_k in the launch's geometry; T %% top_k must be 0 (default 8, this\n"
        "                    model's; 1 is the value that would make the pad rows disappear)\n"
        "  --vary N          rotate the pointer tables by one expert every N launches, so the planes\n"
        "                    a launch reads are not the ones the launch before it cached\n"
        "  --table ptr|stack the weight operand: a pointer array (RAD_WTAB stride 0, what the tail\n"
        "                    hands the kernel) or one stacked dense table (default ptr)\n"
        "  --agroup N        the activation's scale group, 128 or 256 (default 128)\n"
        "  --ydst dev|host   where the projection's y lives: VRAM, or the merge's pinned plane\n"
        "  --asrc dev|host   where the gathered activation rows live: VRAM, or the pinned staging\n"
        "                    the post gathers them into (which is where the tail puts them)\n"
        "  --ykind p|m       the pinned plane's allocation: HOST_PINNED (what the merge's plane is) or\n"
        "                    HOST_MAPPED (write-combined, the kind that can burst a kernel's stores)\n"
        "  --then-copy       after every launch, copy the projection's rows from VRAM to the pinned\n"
        "                    plane with rad_memcpy_async: the fix for a kernel that stores to host\n"
        "                    (default: dev for the gate_up, host for the down -- what the tail does)\n"
        "  --regime dense|sync|sparse   the timing loop (default dense; see the file header)\n"
        "  --gap-us N        the idle gap in the sparse regime (default 2500, the measured wait\n"
        "                    between two mailboxes)\n"
        "  --op NAME         gu, dn, gq, dense_gu, dense_dn, chain, all (default all). `chain` is\n"
        "                    the tail's whole mailbox: gu -> gq -> dn, timed twice -- once with the\n"
        "                    SPLIT instrument's sync-and-mark between the stages (which is what the\n"
        "                    design record's per-stage microseconds are), once in one event pair\n"
        "  --clocks          sample the card's DPM clocks during every case and report the shares\n"
        "  --json            no report, one JSON object a case\n"
        "  -h, --help\n"
        "\n"
        "The cases: `gu` and `dn` are moe_gemm_q at gate_up [2*ff, n_embd] and down [n_embd, ff],\n"
        "`gq` is gated_had_quant_i8g over [T, 2*ff] -> [T, ff], and `dense_gu`/`dense_dn` are the\n"
        "DENSE gemm_nt_q at the same N, K and rows -- the proxy the design record compared against.\n");
}

struct Opts {
    int      device = 0;
    int      reps   = 15;
    int      iters  = 20;
    int64_t  rows   = 8;
    int      ne     = 2;
    int      topk   = 8;
    int      vary   = 0;
    int      live   = -1;
    std::string table = "ptr";
    int      agroup = 128;
    std::string ydst_gu = "dev";
    std::string ydst_dn = "host";
    std::string asrc = "dev";
    std::string ykind = "pinned";
    bool     then_copy = false;
    std::string regime = "dense";
    int      gap_us = 2500;
    int      copy_rows = 0;      /* 0: every row of T */
    std::vector<std::string> ops;
    std::vector<int> runs;
    bool     clocks = false;
    bool     json = false;
    uint64_t seed = 1;
    std::string home;
    std::vector<std::string> hierarchy;
};

struct DevBuf {
    void*   p = nullptr;
    int64_t bytes = 0;
    int     kind = RAD_MEM_DEVICE;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) rad_dev_free(p, kind); }
    bool alloc(int64_t n, int kind_ = RAD_MEM_DEVICE) {
        bytes = n; kind = kind_;
        p = rad_dev_alloc(n, kind);
        return p != nullptr;
    }
};

std::vector<uint8_t> draw_codes(int64_t bytes, uint64_t* rng) {
    std::vector<uint8_t> v((size_t)bytes);
    for (size_t i = 0; i < v.size(); i += 8) {
        const uint64_t w = splitmix64((*rng)++);
        const size_t n = std::min<size_t>(8, v.size() - i);
        std::memcpy(v.data() + i, &w, n);
    }
    return v;
}

std::vector<uint8_t> draw_f32(int64_t n, float v) {
    std::vector<uint8_t> b((size_t)(n * 4));
    for (int64_t i = 0; i < n; ++i) std::memcpy(b.data() + (size_t)i * 4, &v, 4);
    return b;
}

std::vector<uint8_t> draw_bf16(int64_t n, uint16_t bits) {
    std::vector<uint8_t> b((size_t)(n * 2));
    for (int64_t i = 0; i < n; ++i) {
        b[(size_t)i * 2]     = (uint8_t)(bits & 0xffu);
        b[(size_t)i * 2 + 1] = (uint8_t)(bits >> 8);
    }
    return b;
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* A dense row-major [r, c] operand. */
RadTensor t2(void* data, uint32_t dtype, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = data; t.dtype = dtype; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1;
    return t;
}

RadTensor t1(void* data, uint32_t dtype, int64_t n) {
    RadTensor t{};
    t.data = data; t.dtype = dtype; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}

/* A RAD_WTAB operand: `n` entries, `data` a device array of void* (stride 0) or the base of a
 * stacked plane (stride0 = one entry's bytes). */
RadTensor wtab(void* data, uint32_t dtype, int64_t n, int64_t rows, int64_t cols,
               int64_t stride0) {
    RadTensor t{};
    t.data = data; t.dtype = dtype; t.rank = 3;
    t.shape[0] = n; t.shape[1] = rows; t.shape[2] = cols;
    t.stride[0] = stride0; t.stride[1] = cols; t.stride[2] = 1;
    return t;
}

/* ================================================================== the clock sampler
 *
 * The DPM state of the card under test, read from sysfs while a case runs. The card a HIP device
 * index names is found through its PCI address (/sys/class/drm/cardN/device/uevent), because the
 * numbering the driver uses and the order the backend enumerates in are not the same fact -- which
 * is the point: the tail is HIP 0 and the desktop is on it, so "which card was at 500 MHz" has to
 * be answered by the card and not by the index.
 */
struct Clocks {
    std::string sclk_path, mclk_path;
    std::thread th;
    std::atomic<bool> stop{false};
    std::vector<std::string> sclk_seen, mclk_seen;

    static std::string read_file(const std::string& p) {
        FILE* f = std::fopen(p.c_str(), "r");
        if (!f) return std::string();
        char buf[2048];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        std::fclose(f);
        buf[n] = 0;
        return std::string(buf);
    }

    /* The level the driver marks with '*' in a pp_dpm_* file, e.g. "2: 2350Mhz *". */
    static std::string current_level(const std::string& txt) {
        size_t pos = 0;
        while (pos < txt.size()) {
            size_t e = txt.find('\n', pos);
            if (e == std::string::npos) e = txt.size();
            const std::string line = txt.substr(pos, e - pos);
            if (line.find('*') != std::string::npos) {
                std::string s = line;
                while (!s.empty() && (s.back() == ' ' || s.back() == '*')) s.pop_back();
                return s;
            }
            pos = e + 1;
        }
        return std::string("?");
    }

    /* Find the card the backend calls `name`. The sysfs cardN the driver numbers and the order the
     * backend enumerates in are two different facts -- on this rig the tail card (HIP 0, gfx1031)
     * is DRM card1 and the R9700 (HIP 1, gfx1201) is card0 -- so the match is on the total VRAM,
     * which is the card's own number, with the product name as the fallback. A wrong card's clocks
     * are worse than no clocks: nothing is guessed across a mismatch. */
    bool find(const std::string& want_name, int64_t want_vram) {
        for (int c = 0; c < 16; ++c) {
            const std::string base = "/sys/class/drm/card" + std::to_string(c) + "/device/";
            const std::string tot = read_file(base + "mem_info_vram_total");
            if (tot.empty()) continue;
            const long long bytes = std::atoll(tot.c_str());
            const std::string pn = read_file(base + "product_name");
            const bool vram_ok = want_vram > 0 && bytes > 0 &&
                                 (bytes - want_vram < want_vram / 20) &&
                                 (want_vram - bytes < want_vram / 20);
            const bool nm_ok = !want_name.empty() && !pn.empty() &&
                               (pn.find(want_name) != std::string::npos ||
                                want_name.find(pn) != std::string::npos);
            if (vram_ok || nm_ok) {
                sclk_path = base + "pp_dpm_sclk";
                mclk_path = base + "pp_dpm_mclk";
                return true;
            }
        }
        return false;
    }

    void start() {
        sclk_seen.clear(); mclk_seen.clear();
        stop = false;
        th = std::thread([this] {
            while (!stop.load(std::memory_order_relaxed)) {
                sclk_seen.push_back(current_level(read_file(sclk_path)));
                mclk_seen.push_back(current_level(read_file(mclk_path)));
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }
    void finish() {
        stop = true;
        if (th.joinable()) th.join();
    }
    void report(const char* tag) const {
        auto hist = [](const std::vector<std::string>& v) {
            std::vector<std::pair<std::string, int>> h;
            for (const std::string& s : v) {
                bool put = false;
                for (auto& e : h) if (e.first == s) { ++e.second; put = true; break; }
                if (!put) h.push_back({ s, 1 });
            }
            std::sort(h.begin(), h.end(), [](auto& a, auto& b) { return a.second > b.second; });
            std::string out;
            for (const auto& e : h)
                out += "        " + e.first + "  " +
                       std::to_string(v.empty() ? 0 : (100 * e.second) / (int)v.size()) + "%\n";
            return out;
        };
        if (sclk_seen.empty()) return;
        std::printf("      clocks (%s): sclk\n%s", tag, hist(sclk_seen).c_str());
        std::printf("      clocks (%s): mclk\n%s", tag, hist(mclk_seen).c_str());
    }
};

/* ================================================================== one case
 *
 * The operands a case reads, its resolved row, the launch arguments and the grid arithmetic.
 */
struct CaseResult {
    std::string name, note;
    double us = -1, us_sync = -1, us_sparse = -1;
    int64_t bytes = 0, live_blocks = 0, tiles = 0, grid_x = 0, grid_y = 0;
    int     mt = 0, live = 0, ne = 0;
    int64_t T = 0, N = 0, K = 0;
    std::string row_name;
};

struct Step {
    std::string op;
    std::string query;
    Resolved    resolved;
    std::vector<RadTensor> t;
    DevBuf      scratch;
    void*       instance = nullptr;
    void fini() {
        if (instance && resolved.row && resolved.row->info->init && resolved.row->info->fini)
            resolved.row->info->fini(instance);
        instance = nullptr;
    }
    ~Step() { fini(); }
    Step() = default;
    Step(const Step&) = delete;
    Step& operator=(const Step&) = delete;
};

RadArgs args_of(Step& s) {
    RadArgs a{};
    a.t = s.t.data();               a.n_t = (int)s.t.size();
    a.p = s.resolved.geom.params(); a.n_p = s.resolved.geom.n_params();
    a.scratch = s.scratch.p;        a.scratch_bytes = s.scratch.bytes;
    a.instance = s.instance;
    a.rank = 0;                     a.world_size = 1;
    return a;
}

int resolve(Step& s, Registry& reg, const char* op, const Geometry& g, int device,
            const char* arch) {
    SelectionTrace trace;
    s.resolved = reg.resolve(op, g, RAD_DOMAIN_DEVICE, &trace);
    s.op = op;
    s.query = trace.query;
    if (!s.resolved.row) {
        std::fprintf(stderr, "rad-moe-probe: %s did not resolve on device %d (%s) at %s\n",
                     op, device, arch, trace.query.c_str());
        std::fprintf(stderr, "              the selector said: %s\n",
                     trace.reason.empty() ? "no kernel matched" : trace.reason.c_str());
        size_t shown = 0;
        for (const SelectionTrace::Candidate& cd : trace.candidates) {
            if (cd.ok) continue;
            if (shown++ == 6) break;
            std::fprintf(stderr, "              %s/%s: %s\n", cd.plugin.c_str(),
                         cd.kernel.c_str(), cd.why.c_str());
        }
        return RAD_E_NOKERNEL;
    }
    if (!s.resolved.row->info->launch) {
        std::fprintf(stderr, "rad-moe-probe: %s resolved to %s/%s, which has no entry point\n", op,
                     s.resolved.row->plugin.c_str(), s.resolved.row->info->name);
        return RAD_E_NOKERNEL;
    }
    return RAD_OK;
}

int prepare(Step& s) {
    RadArgs args = args_of(s);
    const RadKernelInfo* k = s.resolved.row->info;
    if (k->scratch) {
        const int64_t need = k->scratch(&args);
        if (need > 0) {
            if (!s.scratch.alloc(need)) return RAD_E_NOMEM;
            args.scratch = s.scratch.p; args.scratch_bytes = need;
        }
    }
    if (k->init) {
        void* inst = nullptr;
        const int st = k->init(args.p, args.n_p, 0, 1, &inst);
        if (st < 0) {
            std::fprintf(stderr, "rad-moe-probe: %s/%s init() refused %s: %s\n",
                         s.resolved.row->plugin.c_str(), k->name, s.query.c_str(),
                         rad_strerror(st));
            return st;
        }
        s.instance = inst;
    }
    return RAD_OK;
}

std::string who(const Step& s) {
    std::string r = s.resolved.row->plugin + "/" + s.resolved.row->info->name;
    if (!s.resolved.choice.empty()) r += " " + s.resolved.choice;
    return r;
}

/* ================================================================== the chain
 *
 * The tail's three launches with `RADIANCE_GPU_TAIL_SPLIT=1`'s mark between them: sync the stream,
 * read the clock. That instrument is what the design record's 95.1 / 97.9 / 173.1 us a pass ARE, so
 * this reproduces it exactly -- including its cost, which is not the card's. The stage's interval is
 *
 *     [the previous mark] .. [after this stage's own sync]
 *
 * i.e. host submission + the kernel + a stream sync, which is why a 3.4 us quantiser can read as
 * 98 us and why that number must never be compared with a device-event benchmark of the kernel.
 */
/* ================================================================== the rig */
struct Rig {
    const Opts& o;
    Registry&   reg;
    const RadDeviceProps& props;
    RadStream   stream = nullptr;
    RadEvent    e0 = nullptr, e1 = nullptr;
    bool        events = true;

    /* Operands, allocated once: a slab of `ne_max` expert slots in the tail's own layout, the
     * pointer tables into it, the activation rows, the row map and the outputs. */
    static constexpr int kNeMax = 64;
    DevBuf slab;                 /* kNeMax slots, kSlotBytes each */
    DevBuf gu_tab, gus_tab, dn_tab, dns_tab;   /* device arrays of void* */
    DevBuf act_q, act_s;         /* [T][K] i8, [T][K/ag] f32, in VRAM */
    DevBuf hact_q, hact_s;       /* the same rows in the pinned staging the post gathers into */
    DevBuf sorted, off;          /* [T] i32, [ne+1] i32 */
    DevBuf egu;                  /* the gate_up's y, on card: [T][2*ff] bf16 */
    DevBuf qq, qs;               /* the quantiser's out: [T][ff] i8, [T][ff/128] f32 */
    DevBuf ydev;                 /* a device y for a projection */
    DevBuf yhost;                /* the merge's plane: pinned host y */
    DevBuf dtab_a, dtab_b;       /* dense (stacked) tables for the dense proxy */
    /* A stacked RAD_WTAB is one contiguous run of entries, so it needs its own memory: the pointer
     * arrays above are 8 bytes an entry and cannot stand in for it. kStack experts' worth. */
    static constexpr int kStack = 8;
    DevBuf stk_gu, stk_gus, stk_dn, stk_dns;

    int run_case(const std::string& name, CaseResult* out);
    int run_chain(std::vector<CaseResult>* out);
};

/* Bytes the launcher makes the card read for one tile of one column block: the codes' 32 rows plus
 * that plane's scale rows. A class narrower than the widest is not this shape: both parity classes
 * here have the same N and K, as Qwen4's do. */
struct PlaneBytes { int64_t codes; int64_t scales; };

int Rig::run_case(const std::string& name, CaseResult* out) {
    const int64_t T = o.rows;
    const int ne = std::max(1, o.ne);
    const int nlive = o.live < 0 ? ne : std::min(o.live, ne);
    const bool ptr = o.table == "ptr";
    CaseResult r;
    r.name = name;
    r.T = T; r.ne = ne; r.live = nlive;

    /* The runs: `nlive` experts hold the rows as evenly as the mailbox does, the rest are empty.
     * The launcher forces the LAST expert's end to T, so empty entries at the top are free and a
     * live last expert carries the pad rows, which is exactly the live shape. */
    /* --vary: the pointer tables' own bases, so a launch can be rotated onto another expert's
     * planes. A ring over the slab, and no per-launch copy: only the operand's base pointer moves. */
    void* tabbase[4] = { nullptr, nullptr, nullptr, nullptr };
    std::vector<int32_t> hoff((size_t)ne + 1, 0);
    if (!o.runs.empty()) {
        /* Explicit: the run lengths exactly as the mailbox has them, holes above. */
        int64_t acc = 0;
        for (size_t e = 0; e < (size_t)ne; ++e) {
            const int64_t n = e < o.runs.size() ? o.runs[e] : 0;
            acc = std::min<int64_t>(acc + std::max(0, (int)n), T);
            hoff[e + 1] = (int32_t)acc;
        }
    } else {
        for (int e = 0; e < ne; ++e) {
            if (e < nlive) {
                const int64_t base = T / nlive, rem = T % nlive;
                hoff[(size_t)e + 1] = (int32_t)(hoff[(size_t)e] + base + (e < rem ? 1 : 0));
            } else {
                hoff[(size_t)e + 1] = hoff[(size_t)e];
            }
        }
    }
    /* Sorted rows: every row of a live run is a real (token, slot); the pad rows of the last live
     * expert are dead (-1). The tail's pad rows are the rows past `ng`. */
    std::vector<int32_t> hsort((size_t)T, -1);
    for (int64_t i = 0; i < T; ++i) if (i < nlive) hsort[(size_t)i] = (int32_t)i;
    /* Nothing is checked, but a kernel that skipped a dead row must not be timed as if it read it:
     * leave them as the tail leaves them (dead) so the bytes figure is the honest one. */
    if (rad_memcpy_async(off.p, hoff.data(), (int64_t)((size_t)ne + 1) * 4, stream) < 0)
        return RAD_E_DEVICE;
    if (rad_memcpy_async(sorted.p, hsort.data(), T * 4, stream) < 0) return RAD_E_DEVICE;

    Step s;
    int rc = RAD_OK;
    if (name == "gu" || name == "dn" || name == "dense_gu" || name == "dense_dn") {
        const bool up = name == "gu" || name == "dense_gu";
        const int64_t N = up ? kUpRows : kNe;
        const int64_t K = up ? kNe : kFf;
        r.N = N; r.K = K;
        const int64_t ag = (int64_t)o.agroup;
        const int64_t nas = K / ag;
        const bool dense = name.rfind("dense", 0) == 0;
        r.mt = dense ? 0 : seg_mt(T, ne);
        PlaneBytes pb{ up ? kUpCodes : kDownCodes, up ? kUpScaleBytes : kDownScaleBytes };
        if (dense) {
            /* One expert's plane, read once: the dense row has no table and no runs. */
            r.bytes = pb.codes + pb.scales;
            r.grid_x = 0; r.grid_y = 0; r.live_blocks = 0; r.tiles = 1;
            r.note = std::string("y=") + (up ? o.ydst_gu : o.ydst_dn) + " a=" + o.asrc +
                     (o.then_copy ? " +copy" : "");
        } else {
            const Grid g = grid_of(N, K, T, ne, hoff, pb.codes, pb.scales);
            r.grid_x = g.x; r.grid_y = g.y; r.live_blocks = g.live; r.tiles = g.tiles;
            r.bytes = g.bytes;
        }

        const std::string& ydst = up ? o.ydst_gu : o.ydst_dn;
        void* const yd = ydst == "host" ? yhost.p : (up ? egu.p : ydev.p);
        /* Where the gathered rows are. The tail's are in pinned host memory: the post gathers them
         * there and copies the block once, so the GEMM reads its activation across PCIe. */
        const bool ahost = o.asrc == "host";
        void* const aq_p = ahost ? hact_q.p : act_q.p;
        void* const as_p = ahost ? hact_s.p : act_s.p;

        if (dense) {
            /* gemm_nt_q: a, a_scale, b, b_scale, y. One expert's plane, contiguous, in VRAM. */
            if (!dtab_a.p || !dtab_b.p) return RAD_E_NOMEM;
            Geometry geom;
            geom.set_i("M", T); geom.set_i("N", N); geom.set_i("K", K);
            geom.set_i("group", kGroup); geom.set_s("dtype", kDtype);
            rc = resolve(s, reg, "gemm_nt_q", geom, o.device, props.arch);
            if (rc < 0) return rc;
            s.t = { t2(aq_p, RAD_I8, T, K), t2(as_p, RAD_F32, T, nas),
                    t2(up ? dtab_a.p : dtab_b.p, RAD_I8, N, K),
                    t2(up ? dtab_b.p : dtab_a.p, RAD_BF16, N, K / kGroup),
                    t2(yd, RAD_BF16, T, N) };
        } else {
            Geometry geom;
            geom.set_i("M", 16);       /* the engine's declared bound; the row reads T from y */
            geom.set_i("N", N); geom.set_i("K", K);
            geom.set_i("N_odd", N); geom.set_i("K_odd", K);
            geom.set_i("n_expert", ne); geom.set_i("top_k", o.topk);
            geom.set_i("group", kGroup); geom.set_s("a_order", "sorted");
            geom.set_s("dtype", kDtype);
            geom.set_i("parts", up ? 2 : 1);
            geom.set_i("a_group", ag);
            rc = resolve(s, reg, "moe_gemm_q", geom, o.device, props.arch);
            if (rc < 0) return rc;
            const int64_t cnt0 = (ne + 1) / 2, cnt1 = ne / 2;
            /* The two parity classes' tables. A pointer table is stride 0 and entry e/2 of class
             * e%2; a stacked table is one dense run of entries, one class in its own run. */
            if (!ptr && ne > Rig::kStack) {
                std::fprintf(stderr, "rad-moe-probe: --table stack serves at most %d experts\n",
                             Rig::kStack);
                return RAD_E_UNSUPPORTED;
            }
            void* w0 = ptr ? (up ? gu_tab.p : dn_tab.p) : (up ? stk_gu.p : stk_dn.p);
            void* s0 = ptr ? (up ? gus_tab.p : dns_tab.p) : (up ? stk_gus.p : stk_dns.p);
            const int64_t w_s0 = ptr ? 0 : pb.codes;
            const int64_t s_s0 = ptr ? 0 : pb.scales;
            void* w1 = (void*)((uint8_t*)w0 + (size_t)cnt0 * (ptr ? 8 : (size_t)pb.codes));
            void* s1 = (void*)((uint8_t*)s0 + (size_t)cnt0 * (ptr ? 8 : (size_t)pb.scales));
            /* A one-expert space is a live case (a mailbox with one live expert): class 1 is empty,
             * but the schema still wants a non-null operand, exactly as the tail passes one. */
            void* w1p = cnt1 > 0 ? w1 : w0;
            void* s1p = cnt1 > 0 ? s1 : s0;
            s.t = { t2(aq_p, RAD_I8, T, K), t2(as_p, RAD_F32, T, nas),
                    wtab(w0, RAD_I8, cnt0, N, K, w_s0),
                    wtab(s0, RAD_BF16, cnt0, N, K / kGroup, s_s0),
                    t1(sorted.p, RAD_I32, T), t1(off.p, RAD_I32, ne + 1),
                    wtab(w1p, RAD_I8, std::max<int64_t>(cnt1, 1), N, K, w_s0),
                    wtab(s1p, RAD_BF16, std::max<int64_t>(cnt1, 1), N, K / kGroup, s_s0),
                    t2(yd, RAD_BF16, T, N) };
            tabbase[0] = w0; tabbase[1] = s0; tabbase[2] = w1p; tabbase[3] = s1p;
            r.note = std::string(ptr ? "ptr" : "stack") + " y=" + ydst +
                     (ydst == "host" ? o.ykind : "") + " a=" + o.asrc +
                     (o.then_copy ? " +copy" : "");
        }
        r.row_name = who(s);
    } else if (name == "gq") {
        /* gated_had_quant_i8g: gate_up [T][2*ff] bf16 -> q [T][ff] i8, scale [T][ff/128] f32. */
        const int64_t ff = kFf;
        Geometry geom;
        geom.set_i("M", T); geom.set_i("n", ff);
        geom.set_i("group", kGroup);
        /* The row reads a bf16 gate_up and writes int8 codes with an f32 scale: the tail resolves it
         * at the layer's own `dtype` of "bf16" (core/runtime/gputail.cpp, the k_gq geometry), not
         * at the projections' i8a8h. */
        geom.set_s("dtype", "bf16");
        /* The activation the layer declares: silu is Qwen4's swiglu, and the row refuses an absent
         * one rather than guessing. */
        geom.set_s("act", "silu");
        rc = resolve(s, reg, "gated_had_quant_i8g", geom, o.device, props.arch);
        if (rc < 0) return rc;
        s.t = { t2(egu.p, RAD_BF16, T, 2 * ff), t2(qq.p, RAD_I8, T, ff),
                t2(qs.p, RAD_F32, T, ff / 128), RadTensor{} };
        r.N = ff; r.K = 2 * ff;
        r.grid_x = 1; r.grid_y = 1; r.live_blocks = 0; r.tiles = 0;
        r.bytes = T * 2 * ff * 2 + (int64_t)T * ff + (int64_t)T * (ff / 128) * 4;
        r.note = "serial over T";
        r.row_name = who(s);
    } else {
        return RAD_E_UNSUPPORTED;
    }

    if ((rc = prepare(s)) < 0) return rc;
    const RadKernelInfo* k = s.resolved.row->info;

    /* The prototype of the fix for a host-stored projection: the kernel writes VRAM and the rows
     * follow over the link as one bulk copy, which the card's DMA engine bursts. `--then-copy`
     * times both, because the fix is only a fix if the pair is cheaper than the stores. */
    const int64_t copy_rows = o.copy_rows > 0 ? std::min<int64_t>(o.copy_rows, T) : T;
    const int64_t copy_bytes = (r.N > 0 ? copy_rows * r.N * 2 : 0);
    void* const copy_src = r.name == "gu" || r.name == "dense_gu" ? egu.p : ydev.p;
    int launched = 0;
    auto launch = [&]() -> int {
        if (o.vary > 0 && tabbase[0] && o.table == "ptr" && launched % o.vary == 0) {
            const int span = Rig::kNeMax - ne;
            const int rot = span > 0 ? (int)((launched / o.vary) % (unsigned)span) : 0;
            for (int i = 0; i < 4; ++i)
                if (tabbase[i]) s.t[(size_t)(i < 2 ? 2 + i : 4 + i)].data = tabbase[i];
            for (int i = 0; i < 4; ++i)
                if (tabbase[i]) s.t[(size_t)(i < 2 ? 2 + i : 4 + i)].data =
                    (uint8_t*)tabbase[i] + (size_t)rot * 8;
        }
        ++launched;
        RadArgs a = args_of(s);
        const int rc2 = k->launch(&a, stream);
        if (rc2 < 0) return rc2;
        if (o.then_copy && copy_bytes > 0)
            return rad_memcpy_async(yhost.p, copy_src, copy_bytes, stream);
        return rc2;
    };

    /* Warm-up: the code object's residency, the row's lazy setup and a cold L2 are not steady
     * state, and none of them is what this tool is measuring. */
    for (int w = 0; w < 3; ++w) {
        if ((rc = launch()) < 0) break;
        if (o.regime == "sync" && rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
    }
    if (rc < 0) {
        std::fprintf(stderr, "rad-moe-probe: %s: %s refused %s at launch: %s\n", name.c_str(),
                     s.op.c_str(), s.query.c_str(), rad_strerror(rc));
        return rc;
    }
    if (rad_stream_sync(stream) < 0) return RAD_E_DEVICE;

    std::vector<double> us;
    us.reserve((size_t)o.reps);
    const bool sync_each = o.regime == "sync";
    const bool sparse = o.regime == "sparse";
    for (int rep = 0; rep < o.reps; ++rep) {
        double ms = 0.0;
        if (sparse) {
            if (rep && o.gap_us > 0)
                std::this_thread::sleep_for(std::chrono::microseconds(o.gap_us));
            if (events && rad_event_record(e0, stream) < 0) return RAD_E_DEVICE;
            const auto t0 = std::chrono::steady_clock::now();
            if ((rc = launch()) < 0) break;
            if (events && rad_event_record(e1, stream) < 0) return RAD_E_DEVICE;
            if (rad_stream_sync(stream) < 0) return RAD_E_DEVICE;
            if (events) {
                float ems = 0.0f;
                if (rad_event_elapsed_ms(e0, e1, &ems) < 0) { events = false; continue; }
                ms = (double)ems;
            } else {
                ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
            }
        } else {
            if (events && rad_event_record(e0, stream) < 0) return RAD_E_DEVICE;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < o.iters; ++i) {
                if ((rc = launch()) < 0) break;
                if (sync_each && rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
            }
            if (rc < 0) break;
            if (events && rad_event_record(e1, stream) < 0) return RAD_E_DEVICE;
            if (rad_stream_sync(stream) < 0) return RAD_E_DEVICE;
            if (events) {
                float ems = 0.0f;
                if (rad_event_elapsed_ms(e0, e1, &ems) < 0) return RAD_E_UNSUPPORTED;
                ms = (double)ems;
            } else {
                ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
            }
            ms /= (double)o.iters;
        }
        us.push_back(ms * 1000.0);
    }
    if (rc < 0) {
        std::fprintf(stderr, "rad-moe-probe: %s: the timed launch failed: %s\n", name.c_str(),
                     rad_strerror(rc));
        return rc;
    }
    if (us.empty()) {
        std::fprintf(stderr, "rad-moe-probe: %s: no timed batch\n", name.c_str());
        return RAD_E_DEVICE;
    }
    r.us = median(us);
    *out = r;
    return RAD_OK;
}


/* The three launches of one mailbox, timed the way the tail's own SPLIT instrument times them, and
 * then again inside one event pair with no sync at all (the honest cost of the same three kernels
 * back to back). */
int Rig::run_chain(std::vector<CaseResult>* out) {
    const int64_t T = o.rows;
    const int ne = std::max(1, o.ne);
    const int nlive = o.live < 0 ? ne : std::min(o.live, ne);
    const bool ptr = o.table == "ptr";

    std::vector<int32_t> hoff((size_t)ne + 1, 0);
    if (!o.runs.empty()) {
        int64_t acc = 0;
        for (size_t e = 0; e < (size_t)ne; ++e) {
            const int64_t n = e < o.runs.size() ? o.runs[e] : 0;
            acc = std::min<int64_t>(acc + std::max(0, (int)n), T);
            hoff[e + 1] = (int32_t)acc;
        }
    } else {
        for (int e = 0; e < ne; ++e) {
            if (e < nlive) {
                const int64_t base = T / nlive, rem = T % nlive;
                hoff[(size_t)e + 1] = (int32_t)(hoff[(size_t)e] + base + (e < rem ? 1 : 0));
            } else {
                hoff[(size_t)e + 1] = hoff[(size_t)e];
            }
        }
    }
    std::vector<int32_t> hsort((size_t)T, -1);
    for (int64_t i = 0; i < T; ++i) if (i < nlive) hsort[(size_t)i] = (int32_t)i;
    if (rad_memcpy_async(off.p, hoff.data(), (int64_t)((size_t)ne + 1) * 4, stream) < 0)
        return RAD_E_DEVICE;
    if (rad_memcpy_async(sorted.p, hsort.data(), T * 4, stream) < 0) return RAD_E_DEVICE;

    const int64_t ag = (int64_t)o.agroup;
    const int64_t nas = kNe / ag;
    const bool ahost = o.asrc == "host";
    void* const aq_p = ahost ? hact_q.p : act_q.p;
    void* const as_p = ahost ? hact_s.p : act_s.p;

    Step sgu, sgq, sdn;
    int rc = RAD_OK;
    {
        Geometry geom;
        geom.set_i("M", 16); geom.set_i("N", kUpRows); geom.set_i("K", kNe);
        geom.set_i("N_odd", kUpRows); geom.set_i("K_odd", kNe);
        geom.set_i("n_expert", ne); geom.set_i("top_k", o.topk);
        geom.set_i("group", kGroup); geom.set_s("a_order", "sorted");
        geom.set_s("dtype", kDtype); geom.set_i("parts", 2); geom.set_i("a_group", ag);
        if ((rc = resolve(sgu, reg, "moe_gemm_q", geom, o.device, props.arch)) < 0) return rc;
        const int64_t cnt0 = (ne + 1) / 2, cnt1 = ne / 2;
        sgu.t = { t2(aq_p, RAD_I8, T, kNe), t2(as_p, RAD_F32, T, nas),
                  wtab(gu_tab.p, RAD_I8, cnt0, kUpRows, kNe, ptr ? 0 : kUpCodes),
                  wtab(gus_tab.p, RAD_BF16, cnt0, kUpRows, kNe / kGroup, ptr ? 0 : kUpScaleBytes),
                  t1(sorted.p, RAD_I32, T), t1(off.p, RAD_I32, ne + 1),
                  wtab((uint8_t*)gu_tab.p + (size_t)cnt0 * 8, RAD_I8, std::max<int64_t>(cnt1, 1),
                       kUpRows, kNe, 0),
                  wtab((uint8_t*)gus_tab.p + (size_t)cnt0 * 8, RAD_BF16,
                       std::max<int64_t>(cnt1, 1), kUpRows, kNe / kGroup, 0),
                  t2(egu.p, RAD_BF16, T, kUpRows) };
    }
    {
        Geometry geom;
        geom.set_i("M", T); geom.set_i("n", kFf); geom.set_i("group", kGroup);
        geom.set_s("dtype", "bf16"); geom.set_s("act", "silu");
        if ((rc = resolve(sgq, reg, "gated_had_quant_i8g", geom, o.device, props.arch)) < 0)
            return rc;
        sgq.t = { t2(egu.p, RAD_BF16, T, kUpRows), t2(qq.p, RAD_I8, T, kFf),
                  t2(qs.p, RAD_F32, T, kFf / 128), RadTensor{} };
    }
    {
        Geometry geom;
        geom.set_i("M", 16); geom.set_i("N", kNe); geom.set_i("K", kFf);
        geom.set_i("N_odd", kNe); geom.set_i("K_odd", kFf);
        geom.set_i("n_expert", ne); geom.set_i("top_k", o.topk);
        geom.set_i("group", kGroup); geom.set_s("a_order", "sorted");
        geom.set_s("dtype", kDtype); geom.set_i("parts", 1); geom.set_i("a_group", kGroup);
        if ((rc = resolve(sdn, reg, "moe_gemm_q", geom, o.device, props.arch)) < 0) return rc;
        const int64_t cnt0 = (ne + 1) / 2, cnt1 = ne / 2;
        void* const ydn = o.ydst_dn == "host" ? yhost.p : ydev.p;
        sdn.t = { t2(qq.p, RAD_I8, T, kFf), t2(qs.p, RAD_F32, T, kFf / 128),
                  wtab(dn_tab.p, RAD_I8, cnt0, kNe, kFf, ptr ? 0 : kDownCodes),
                  wtab(dns_tab.p, RAD_BF16, cnt0, kNe, kFf / kGroup, ptr ? 0 : kDownScaleBytes),
                  t1(sorted.p, RAD_I32, T), t1(off.p, RAD_I32, ne + 1),
                  wtab((uint8_t*)dn_tab.p + (size_t)cnt0 * 8, RAD_I8, std::max<int64_t>(cnt1, 1),
                       kNe, kFf, 0),
                  wtab((uint8_t*)dns_tab.p + (size_t)cnt0 * 8, RAD_BF16,
                       std::max<int64_t>(cnt1, 1), kNe, kFf / kGroup, 0),
                  t2(ydn, RAD_BF16, T, kNe) };
    }
    if ((rc = prepare(sgu)) < 0 || (rc = prepare(sgq)) < 0 || (rc = prepare(sdn)) < 0) return rc;

    /* The prototype of the fix, at the tail's level: the down GEMM writes VRAM and only the
     * mailbox's live rows follow over the link, as one bulk copy. */
    const int64_t live_rows = o.copy_rows > 0 ? std::min<int64_t>(o.copy_rows, T) : T;
    if (o.then_copy && o.ydst_dn == "host") sdn.t[8] = t2(ydev.p, RAD_BF16, T, kNe);

    const RadKernelInfo* kgu = sgu.resolved.row->info;
    const RadKernelInfo* kgq = sgq.resolved.row->info;
    const RadKernelInfo* kdn = sdn.resolved.row->info;
    auto run = [&](Step& st, const RadKernelInfo* k) -> int {
        RadArgs a = args_of(st);
        return k->launch(&a, stream);
    };
    auto run_dn = [&]() -> int {
        const int rcd = run(sdn, kdn);
        if (rcd < 0) return rcd;
        if (o.then_copy && o.ydst_dn == "host")
            return rad_memcpy_async((uint8_t*)yhost.p, ydev.p,
                                    (int64_t)live_rows * kNe * 2, stream);
        return rcd;
    };
    for (int w = 0; w < 3; ++w) {
        if ((rc = run(sgu, kgu)) < 0) break;
        if ((rc = run(sgq, kgq)) < 0) break;
        if ((rc = run(sdn, kdn)) < 0) break;
        if (rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
    }
    if (rc < 0) {
        std::fprintf(stderr, "rad-moe-probe: chain: a launch failed: %s\n", rad_strerror(rc));
        return rc;
    }

    /* The grid arithmetic, per stage, for the report. */
    const int mt = seg_mt(T, ne);
    const Grid gu = grid_of(kUpRows, kNe, T, ne, hoff, kUpCodes, kUpScaleBytes);
    const Grid dn = grid_of(kNe, kFf, T, ne, hoff, kDownCodes, kDownScaleBytes);

    std::vector<double> vgu, vgq, vdn, vall;
    vgu.reserve((size_t)o.reps); vgq.reserve((size_t)o.reps);
    vdn.reserve((size_t)o.reps); vall.reserve((size_t)o.reps);
    for (int rep = 0; rep < o.reps; ++rep) {
        uint64_t t0 = rad_mono_ns();
        if ((rc = run(sgu, kgu)) < 0) break;
        if (rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
        uint64_t t1 = rad_mono_ns();
        if ((rc = run(sgq, kgq)) < 0) break;
        if (rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
        uint64_t t2_ = rad_mono_ns();
        if ((rc = run_dn()) < 0) break;
        if (rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
        uint64_t t3 = rad_mono_ns();
        vgu.push_back((double)(t1 - t0) * 1e-3);
        vgq.push_back((double)(t2_ - t1) * 1e-3);
        vdn.push_back((double)(t3 - t2_) * 1e-3);
        /* The same three launches in ONE event pair, no sync: the card's own time for the pass. */
        if (events && rad_event_record(e0, stream) < 0) return RAD_E_DEVICE;
        t0 = rad_mono_ns();
        if ((rc = run(sgu, kgu)) < 0) break;
        if ((rc = run(sgq, kgq)) < 0) break;
        if ((rc = run_dn()) < 0) break;
        if (events && rad_event_record(e1, stream) < 0) return RAD_E_DEVICE;
        if (rad_stream_sync(stream) < 0) { rc = RAD_E_DEVICE; break; }
        float ems = 0.0f;
        if (events && rad_event_elapsed_ms(e0, e1, &ems) >= 0) vall.push_back((double)ems * 1e3);
        else vall.push_back((double)(rad_mono_ns() - t0) * 1e-3);
    }
    if (rc < 0) {
        std::fprintf(stderr, "rad-moe-probe: chain: the timed pass failed: %s\n", rad_strerror(rc));
        return rc;
    }

    auto emit = [&](const char* nm, double us, const Grid& g, int64_t codes, int64_t scales,
                    const char* how) {
        CaseResult r;
        r.name = nm; r.T = T; r.ne = ne; r.live = (int)g.nexp;
        r.mt = mt; r.N = codes > 0 ? 0 : 0;
        r.grid_x = g.x; r.grid_y = g.y; r.live_blocks = g.live; r.tiles = g.tiles;
        r.bytes = g.bytes; r.us = us; r.note = how;
        out->push_back(r);
    };
    const Grid gq{ 1, 1, 0, 0, 0, T * (2 * kFf * 2 + kFf + (kFf / 128) * 4) };
    emit("chain_gu", median(vgu), gu, kUpCodes, kUpScaleBytes, "split mark");
    emit("chain_gq", median(vgq), gq, 0, 0, "split mark");
    emit("chain_dn", median(vdn), dn, kDownCodes, kDownScaleBytes, "split mark");
    emit("chain", median(vall), gu, 0, 0, "one event pair");
    return RAD_OK;
}

/* ================================================================== the report */
double gbs(int64_t bytes, double us) { return us > 0.0 ? (double)bytes / (us * 1e3) : 0.0; }

void print_case(const CaseResult& r, const Opts& o) {
    std::printf("  %-9s T=%-3lld ne=%-3d live=%-3d %-24s mt=%d\n", r.name.c_str(), (long long)r.T,
                r.ne, r.live, r.note.c_str(), r.mt);
    std::printf("    row      %s\n", r.row_name.c_str());
    if (r.grid_x > 1 || r.grid_y > 1)
        std::printf("    grid     (%lld, %lld) = %lld blocks, %lld live  (%lld tiles x %lld "
                    "column blocks)\n", (long long)r.grid_x, (long long)r.grid_y,
                    (long long)(r.grid_x * r.grid_y), (long long)r.live_blocks,
                    (long long)r.tiles, (long long)r.grid_x);
    if (r.bytes > 0)
        std::printf("    bytes    %s read%s\n", humanb(r.bytes).c_str(),
                    r.live > 0 && r.N > 0 ? (" (" + humanb(r.bytes / std::max(1, r.live)) +
                                             " an expert)").c_str() : "");
    std::printf("    %-8s %9.2f us   %7.1f GB/s%s\n", o.regime.c_str(), r.us, gbs(r.bytes, r.us),
                o.regime == "dense" ? "" : "   (includes the instrument)");
    if (r.bytes > 0 && r.live > 0)
        std::printf("    per-expert %7.1f us an expert, at %lld expert(s)\n",
                    r.us / (double)r.live, (long long)r.live);
    std::printf("\n");
}

}  /* namespace */

int main(int argc, char** argv) {
    Opts o;
    o.home = rad_home();
    o.hierarchy = rad_hierarchy_from_env();

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* w) { return rad_flag_value("rad-moe-probe", argc, argv, &i, w); };
        auto num = [&](const char* w, int64_t lo, int64_t hi) {
            return rad_flag_int("rad-moe-probe", w, next(w), lo, hi);
        };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "--device")  o.device = (int)num("--device", 0, INT32_MAX);
        else if (a == "--home")    o.home = next("--home");
        else if (a == "--kernels") o.hierarchy = rad_split_list(next("--kernels"));
        else if (a == "--reps")    o.reps = (int)num("--reps", 1, INT32_MAX);
        else if (a == "--iters")   o.iters = (int)num("--iters", 1, INT32_MAX);
        else if (a == "--seed")    o.seed = (uint64_t)num("--seed", 0, INT64_MAX);
        else if (a == "--rows")    o.rows = num("--rows", 1, 16);
        else if (a == "--ne")      o.ne = (int)num("--ne", 1, Rig::kNeMax);
        else if (a == "--topk")    o.topk = (int)num("--topk", 1, 64);
        else if (a == "--vary")    o.vary = (int)num("--vary", 0, 1000);
        else if (a == "--live")    o.live = (int)num("--live", 0, Rig::kNeMax);
        else if (a == "--table")   o.table = next("--table");
        else if (a == "--agroup")  o.agroup = (int)num("--agroup", 128, 256);
        else if (a == "--ydst")    { o.ydst_gu = o.ydst_dn = next("--ydst"); }
        else if (a == "--asrc")    o.asrc = next("--asrc");
        else if (a == "--ykind")   o.ykind = next("--ykind");
        else if (a == "--then-copy") o.then_copy = true;
        else if (a == "--ydst-gu") o.ydst_gu = next("--ydst-gu");
        else if (a == "--ydst-dn") o.ydst_dn = next("--ydst-dn");
        else if (a == "--regime")  o.regime = next("--regime");
        else if (a == "--gap-us")  o.gap_us = (int)num("--gap-us", 0, 1000000);
        else if (a == "--copy-rows") o.copy_rows = (int)num("--copy-rows", 1, 16);
        else if (a == "--op") {
            /* Repeatable and comma-separated, so a matrix is one command line. */
            const std::string v = next("--op");
            size_t pos = 0;
            while (pos <= v.size()) {
                const size_t e = v.find(',', pos);
                const std::string f = v.substr(pos, e == std::string::npos ? v.size() - pos : e - pos);
                if (!f.empty()) o.ops.push_back(f);
                if (e == std::string::npos) break;
                pos = e + 1;
            }
        }
        else if (a == "--runs") {
            const std::string v = next("--runs");
            size_t pos = 0;
            while (pos <= v.size()) {
                const size_t e = v.find(',', pos);
                const std::string f = v.substr(pos, e == std::string::npos ? v.size() - pos : e - pos);
                if (!f.empty()) o.runs.push_back(atoi(f.c_str()));
                if (e == std::string::npos) break;
                pos = e + 1;
            }
        }
        else if (a == "--clocks")  o.clocks = true;
        else if (a == "--json")    o.json = true;
        else {
            std::fprintf(stderr, "rad-moe-probe: unrecognised argument '%s'. Try --help.\n",
                         a.c_str());
            return 2;
        }
    }
    if (o.asrc != "dev" && o.asrc != "host") {
        std::fprintf(stderr, "rad-moe-probe: --asrc %s: dev or host\n", o.asrc.c_str());
        return 2;
    }
    if (o.table != "ptr" && o.table != "stack") {
        std::fprintf(stderr, "rad-moe-probe: --table %s: ptr or stack\n", o.table.c_str());
        return 2;
    }
    if (o.regime != "dense" && o.regime != "sync" && o.regime != "sparse") {
        std::fprintf(stderr, "rad-moe-probe: --regime %s: dense, sync or sparse\n",
                     o.regime.c_str());
        return 2;
    }
    if (o.agroup != 128 && o.agroup != 256) {
        std::fprintf(stderr, "rad-moe-probe: --agroup %d: 128 or 256\n", o.agroup);
        return 2;
    }
    if (o.ops.empty()) o.ops = { "chain", "dense_gu", "dense_dn", "gu", "gq", "dn" };
    std::vector<std::string> ops;
    for (const std::string& s : o.ops) {
        if (s == "all") ops = { "chain", "dense_gu", "dense_dn", "gu", "gq", "dn" };
        else ops.push_back(s);
    }
    o.ops = ops;

    const int ndev = rad_dev_count();
    if (ndev <= 0) {
        std::fprintf(stderr, "rad-moe-probe: the backend reports no device\n");
        return 1;
    }
    if (o.device >= ndev) {
        std::fprintf(stderr, "rad-moe-probe: --device %d, and the backend reports %d device(s)\n",
                     o.device, ndev);
        return 2;
    }
    if (rad_dev_set(o.device) < 0) {
        std::fprintf(stderr, "rad-moe-probe: cannot bind device %d: %s\n", o.device,
                     rad_dev_last_error());
        return 1;
    }
    RadDeviceProps props{};
    if (rad_dev_props(o.device, &props) < 0) {
        std::fprintf(stderr, "rad-moe-probe: device %d reports no properties: %s\n", o.device,
                     rad_dev_last_error());
        return 1;
    }
    if (props.is_host_backend) {
        std::fprintf(stderr, "rad-moe-probe: device %d is the host backend; name a card\n",
                     o.device);
        return 1;
    }

    LoadedPlugins plugins;
    if (rad_tools_load_plugins(o.home, o.hierarchy, "", "", &plugins) < 0) {
        std::fprintf(stderr, "rad-moe-probe: no kernel library could be loaded from %s\n",
                     o.home.c_str());
        return 1;
    }
    Registry& reg = rad_tools_registry();
    for (const std::string& e : reg.load_errors())
        std::fprintf(stderr, "rad-moe-probe: plugin refused: %s\n", e.c_str());
    reg.set_code_device(o.device);

    struct StreamHandle { RadStream s = nullptr; ~StreamHandle() { if (s) rad_stream_destroy(s); } } stream;
    struct EventHandle  { RadEvent e = nullptr;  ~EventHandle()  { if (e) rad_event_destroy(e); } } e0, e1;
    if (rad_stream_create(&stream.s, 0) < 0 || rad_event_create(&e0.e) < 0 ||
        rad_event_create(&e1.e) < 0) {
        std::fprintf(stderr, "rad-moe-probe: device %d: %s\n", o.device, rad_dev_last_error());
        return 1;
    }
    aql::set_profiling_enabled(true);

    Rig rig{ o, reg, props, stream.s, e0.e, e1.e, true };
    /* Whether this backend stamps events at all. */
    {
        float ms = 0.0f;
        const bool ok = rad_event_record(e0.e, stream.s) >= 0 &&
                        rad_event_record(e1.e, stream.s) >= 0 && rad_stream_sync(stream.s) >= 0 &&
                        rad_event_elapsed_ms(e0.e, e1.e, &ms) >= 0;
        rig.events = ok;
    }

    std::printf("rad-moe-probe: the GPU tail's three launches, at the tail's geometry\n");
    std::printf("  device     %d  %s (%s), %d CU, %d lanes a wave\n", o.device, props.name,
                props.arch, props.n_cu, props.warp_size);
    std::printf("  memory     %s free of %s%s\n", humanb(props.vram_free).c_str(),
                humanb(props.vram_bytes).c_str(),
                props.mem_bw_bytes_per_s > 0
                    ? (" rated " + std::to_string((long long)(props.mem_bw_bytes_per_s / 1e9)) +
                       " GB/s").c_str() : "");
    std::printf("  kernels    %s\n", plugins.libraries().c_str());
    std::printf("  exponent   rows %lld, n_expert %d, live %s, table %s, a_group %d, regime %s\n",
                (long long)o.rows, o.ne, o.live < 0 ? "all" : std::to_string(o.live).c_str(),
                o.table.c_str(), o.agroup, o.regime.c_str());
    std::printf("  timing     %s\n\n", rig.events ? "device events (CP-profiled)"
                                                  : "the wall clock around a stream sync");

    /* ---- the operands ------------------------------------------------------------------- */
    {
        int64_t need = 0;
        const int64_t slot = kSlotBytes;
        need = slot * Rig::kNeMax;
        if (!rig.slab.alloc(need)) {
            std::fprintf(stderr, "rad-moe-probe: no %s of slab: %s\n", humanb(need).c_str(),
                         rad_dev_last_error());
            return 1;
        }
        /* Four pointer tables of kNeMax entries each, as one allocation each. */
        struct Tab { DevBuf* b; int64_t n; };
        const Tab tabs[] = { { &rig.gu_tab, Rig::kNeMax }, { &rig.gus_tab, Rig::kNeMax },
                             { &rig.dn_tab, Rig::kNeMax }, { &rig.dns_tab, Rig::kNeMax } };
        for (const Tab& t : tabs)
            if (!t.b->alloc(t.n * 8)) {
                std::fprintf(stderr, "rad-moe-probe: no pointer table: %s\n", rad_dev_last_error());
                return 1;
            }
        /* Every entry of every table points at its own slot's plane; entries past the card's own
         * count are holes that read slot 0, exactly as the tail's do. */
        std::vector<void*> h[4];
        for (int p = 0; p < 4; ++p) h[p].resize((size_t)Rig::kNeMax);
        for (int e = 0; e < Rig::kNeMax; ++e) {
            h[0][(size_t)e] = (uint8_t*)rig.slab.p + (size_t)e * slot + kGuOff;
            h[1][(size_t)e] = (uint8_t*)rig.slab.p + (size_t)e * slot + kGusOff;
            h[2][(size_t)e] = (uint8_t*)rig.slab.p + (size_t)e * slot + kDnOff;
            h[3][(size_t)e] = (uint8_t*)rig.slab.p + (size_t)e * slot + kDnsOff;
        }
        if (rad_memcpy_async(rig.gu_tab.p, h[0].data(), Rig::kNeMax * 8, stream.s) < 0 ||
            rad_memcpy_async(rig.gus_tab.p, h[1].data(), Rig::kNeMax * 8, stream.s) < 0 ||
            rad_memcpy_async(rig.dn_tab.p, h[2].data(), Rig::kNeMax * 8, stream.s) < 0 ||
            rad_memcpy_async(rig.dns_tab.p, h[3].data(), Rig::kNeMax * 8, stream.s) < 0) {
            std::fprintf(stderr, "rad-moe-probe: a pointer table could not be written: %s\n",
                         rad_dev_last_error());
            return 1;
        }

        const int64_t T = o.rows;
        const int64_t nas = kNe / o.agroup;
        struct Need { DevBuf* b; int64_t bytes; int kind; } needs[] = {
            { &rig.act_q,  T * kNe,            RAD_MEM_DEVICE },
            { &rig.act_s,  T * nas * 4,        RAD_MEM_DEVICE },
            { &rig.hact_q, T * kNe,            RAD_MEM_HOST_PINNED },
            { &rig.hact_s, T * nas * 4,        RAD_MEM_HOST_PINNED },
            { &rig.sorted, T * 4,              RAD_MEM_DEVICE },
            { &rig.off,    (o.ne + 1) * 4,     RAD_MEM_DEVICE },
            { &rig.egu,    T * kUpRows * 2,    RAD_MEM_DEVICE },
            { &rig.qq,     T * kFf,            RAD_MEM_DEVICE },
            { &rig.qs,     T * (kFf / 128) * 4, RAD_MEM_DEVICE },
            { &rig.ydev,   T * kNe * 2,        RAD_MEM_DEVICE },
            { &rig.yhost,  T * kNe * 2,
              o.ykind == "m" ? RAD_MEM_HOST_MAPPED : RAD_MEM_HOST_PINNED },
            { &rig.dtab_a, kUpCodes + kUpScaleBytes, RAD_MEM_DEVICE },
            { &rig.dtab_b, kDownCodes + kDownScaleBytes, RAD_MEM_DEVICE },
            { &rig.stk_gu,  kUpCodes * Rig::kStack,            RAD_MEM_DEVICE },
            { &rig.stk_gus, kUpScaleBytes * Rig::kStack,        RAD_MEM_DEVICE },
            { &rig.stk_dn,  kDownCodes * Rig::kStack,           RAD_MEM_DEVICE },
            { &rig.stk_dns, kDownScaleBytes * Rig::kStack,      RAD_MEM_DEVICE },
        };
        for (const Need& n : needs)
            if (!n.b->alloc(n.bytes, n.kind)) {
                std::fprintf(stderr, "rad-moe-probe: no %s: %s\n", humanb(n.bytes).c_str(),
                             rad_dev_last_error());
                return 1;
            }
        /* Fill every operand. The slab is `kNeMax` distinct experts, so a case that names `ne`
         * experts reads `ne` DIFFERENT planes: a footprint that grows with the case rather than
         * one plane read over and over, which is what a single-expert benchmark measures. */
        uint64_t rng = o.seed;
        std::vector<uint8_t> codes = draw_codes(kSlotBytes, &rng);
        if (rad_memcpy_async(rig.slab.p, codes.data(), kSlotBytes, stream.s) < 0) {
            std::fprintf(stderr, "rad-moe-probe: the slab could not be filled: %s\n",
                         rad_dev_last_error());
            return 1;
        }
        /* The rest of the slab: the same pattern, because the bytes are meaningless and a copy
         * per slot would cost more than the run. */
        {
            int64_t left = kSlotBytes * (Rig::kNeMax - 1);
            const uint8_t* src = (const uint8_t*)rig.slab.p;
            int64_t off_b = kSlotBytes;
            while (left > 0) {
                const int64_t n = std::min<int64_t>(left, kSlotBytes);
                if (rad_memcpy_async((uint8_t*)rig.slab.p + off_b, src, n, stream.s) < 0) break;
                off_b += n; left -= n;
            }
        }
        const std::vector<uint8_t> aq = draw_codes(T * kNe, &rng);
        if (rad_memcpy_async(rig.act_q.p, aq.data(), T * kNe, stream.s) < 0) return 1;
        const std::vector<uint8_t> as = draw_f32(T * nas, kScaleF32);
        if (rad_memcpy_async(rig.act_s.p, as.data(), T * nas * 4, stream.s) < 0) return 1;
        if (rad_memcpy_async(rig.hact_q.p, aq.data(), T * kNe, stream.s) < 0) return 1;
        if (rad_memcpy_async(rig.hact_s.p, as.data(), T * nas * 4, stream.s) < 0) return 1;
        const std::vector<uint8_t> da = draw_codes(kUpCodes + kUpScaleBytes, &rng);
        if (rad_memcpy_async(rig.dtab_a.p, da.data(), (int64_t)da.size(), stream.s) < 0) return 1;
        const std::vector<uint8_t> db = draw_codes(kDownCodes + kDownScaleBytes, &rng);
        if (rad_memcpy_async(rig.dtab_b.p, db.data(), (int64_t)db.size(), stream.s) < 0) return 1;
        /* gu's scale plane, for the dense proxy's b_scale: bf16 1/512. */
        {
            std::vector<uint8_t> sc = draw_bf16(kUpRows * (kNe / kGroup), kScaleBf16);
            if (rad_memcpy_async((uint8_t*)rig.dtab_a.p + kUpCodes, sc.data(),
                                 (int64_t)sc.size(), stream.s) < 0) return 1;
            sc = draw_bf16(kNe * (kFf / kGroup), kScaleBf16);
            if (rad_memcpy_async((uint8_t*)rig.dtab_b.p + kDownCodes, sc.data(),
                                 (int64_t)sc.size(), stream.s) < 0) return 1;
        }
        if (rad_stream_sync(stream.s) < 0) return 1;
    }

    /* ---- the clock sampler's card --------------------------------------------------------- */
    Clocks clk;
    if (o.clocks) {
        if (!clk.find(props.name, props.vram_bytes))
            std::printf("  clocks     no sysfs pp_dpm_* matched %s (%s of VRAM); the shares below "
                        "are absent\n\n", props.name, humanb(props.vram_bytes).c_str());
        else
            std::printf("  clocks     %s / %s\n\n", clk.sclk_path.c_str(), clk.mclk_path.c_str());
    }

    /* ---- the sync cost on its own ---------------------------------------------------------
     * The SPLIT instrument syncs the stream before every mark, so every stage it reports carries
     * one of these. Measured on an idle stream, ten times.
     */
    double sync_us = -1;
    {
        std::vector<double> v;
        for (int i = 0; i < 10; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int j = 0; j < 100; ++j)
                if (rad_stream_sync(stream.s) < 0) break;
            v.push_back(std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0).count() / 100.0);
        }
        sync_us = median(v);
        std::printf("  sync       %6.2f us a rad_stream_sync on an idle stream (what one SPLIT mark "
                    "adds)\n\n", sync_us);
    }

    std::vector<CaseResult> done;
    int status = 0;
    for (const std::string& name : o.ops) {
        if (o.clocks) clk.start();
        if (name == "chain") {
            std::vector<CaseResult> ch;
            const int rcc = rig.run_chain(&ch);
            if (o.clocks) clk.finish();
            if (rcc < 0) { status = 1; continue; }
            for (const CaseResult& r : ch) {
                if (o.json)
                    std::printf("{\"case\":\"%s\",\"us\":%.3f,\"bytes\":%lld,\"gbs\":%.2f}\n",
                                r.name.c_str(), r.us, (long long)r.bytes, gbs(r.bytes, r.us));
                else print_case(r, o);
                done.push_back(r);
            }
            if (o.clocks) clk.report(name.c_str());
            continue;
        }
        CaseResult r;
        const int rc = rig.run_case(name, &r);
        if (o.clocks) { clk.finish(); }
        if (rc < 0) {
            if (rc == RAD_E_NOKERNEL || rc == RAD_E_UNSUPPORTED) continue;
            std::fprintf(stderr, "rad-moe-probe: %s: %s\n", name.c_str(), rad_strerror(rc));
            status = 1;
            continue;
        }
        if (o.json) {
            std::printf("{\"case\":\"%s\",\"T\":%lld,\"ne\":%d,\"live\":%d,\"mt\":%d,\"grid\":"
                        "[%lld,%lld],\"live_blocks\":%lld,\"bytes\":%lld,\"us\":%.3f,"
                        "\"gbs\":%.2f}\n", r.name.c_str(), (long long)r.T, r.ne, r.live, r.mt,
                        (long long)r.grid_x, (long long)r.grid_y, (long long)r.live_blocks,
                        (long long)r.bytes, r.us, gbs(r.bytes, r.us));
        } else {
            print_case(r, o);
        }
        if (o.clocks) clk.report(name.c_str());
        done.push_back(r);
    }

    if (!o.json) {
        std::printf("  summary\n");
        std::printf("    %-10s %-34s %10s %9s %8s %8s\n", "case", "presentation", "us", "GB/s",
                    "blocks", "tiles");
        for (const CaseResult& r : done)
            std::printf("    %-10s T=%-3lld ne=%-3d live=%-3d %-9s %10.2f %9.1f %8lld %8lld\n",
                        r.name.c_str(), (long long)r.T, r.ne, r.live, r.note.c_str(), r.us,
                        gbs(r.bytes, r.us), (long long)r.live_blocks, (long long)r.tiles);
    }
    std::fflush(stdout);
    return status;
}
