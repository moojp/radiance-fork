/* ds41_u1_trellis_test.cpp -- the 1-bit computed trellis (u1, L=15, trellis.mad, f32 row and
 * 128-column scales, fwht128) through the host gemm_nt_q rows of libavx and libref.
 *
 * The weight is built the way the container holds it: u1 codes packed a row at a time, a 32768
 * entry signed table written from its MAD constants, one f32 scale a row and one f32 a 128 column
 * group. Both plugins' layouts and relayouts turn the planes into their stored bytes; the launch
 * then multiplies an identity activation (one at a known column) against the weight. Every output
 * must equal the scalar decode over the raw codes -- the trellis state walks the 15 previous rows
 * within the run, wraps at the run start, indexes the table, and scales by the row and column
 * factors (powers of two, so bf16 holds them exactly). The reference is written from the codes
 * alone and shares no decode code with either plugin. */
#include "rad_test.h"
#include "selftest_util.h"

#include <dlfcn.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

using CountFn = int (*)();
using AtFn = const RadKernelInfo* (*)(int);

struct HostPlugin {
    void* handle = nullptr;
    CountFn count = nullptr;
    AtFn at = nullptr;

    const RadKernelInfo* find(const char* name) const {
        if (!count || !at) return nullptr;
        const int n = count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = at(i);
            if (k && k->name && std::strcmp(k->name, name) == 0) return k;
        }
        return nullptr;
    }
};

bool open_plugin(const char* file, HostPlugin* out, std::string* why) {
    const std::string path = home() + "/kernels/" + file;
    if (::access(path.c_str(), R_OK) != 0) {
        *why = "missing " + path;
        return false;
    }
    out->handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!out->handle) {
        *why = std::string("dlopen ") + path + ": " + (::dlerror() ? ::dlerror() : "failed");
        return false;
    }
    out->count = reinterpret_cast<CountFn>(::dlsym(out->handle, "rad_kernel_count"));
    out->at = reinterpret_cast<AtFn>(::dlsym(out->handle, "rad_kernel_at"));
    if (!out->count || !out->at) {
        *why = "plugin exports rad_kernel_count/rad_kernel_at missing in " + path;
        return false;
    }
    return true;
}

/* One exact host case: build the weight, store it through the row's hooks, multiply by an
 * identity activation at column `k0`, and compare every output with the scalar decode. */
bool host_exact(const RadKernelInfo* row, const char* what, int64_t N, int64_t K, int64_t run,
                std::string* why) {
    if (!row || !row->layout || !row->relayout || !row->launch) {
        *why = "row or hooks missing";
        return false;
    }
    const int64_t nkb = K / 128;
    StSplitMix64 rnd(0x243F6A8885A308D3ull * (uint64_t)(N * 11 + K * 7 + run));
    Planes p;
    rad_enc_clear(&p.enc);
    rad_enc_copy_str(p.enc.scheme, "trellis");
    rad_enc_add_plane(&p.enc, "codes", RAD_U1, 1, 1);
    rad_enc_add_plane(&p.enc, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&p.enc, "trellis", RAD_I8, 32768, 1);
    p.enc.plane[t].block[0] = run;
    p.enc.plane[t].block[1] = 1;
    rad_enc_add_table(&p.enc, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&p.enc, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(p.enc.transform, "fwht128");
    p.size(N, K);
    const int ic = p.find("codes"), is = p.find("scale"), ia = p.find("trellis");
    const int im = p.find("trellis.mad"), icol = p.find("scale.col");
    for (auto& b : p.data[(size_t)ic]) b = (uint8_t)rnd();
    const uint32_t A = (uint32_t)(rnd() & 0xFFFFFFu) | 1u, Bc = (uint32_t)rnd();
    uint32_t* ab = (uint32_t*)p.data[(size_t)im].data();
    ab[0] = A;
    ab[1] = Bc;
    for (uint32_t st = 0; st < 32768u; ++st) {
        const uint32_t h = ((st & 0xFFFFFFu) * A + Bc) & 0x3F3F3F3Fu;
        p.data[(size_t)ia][st] = (uint8_t)(int8_t)((int)((h & 0xFFu) + ((h >> 8) & 0xFFu) +
                                                             ((h >> 16) & 0xFFu) + (h >> 24)) - 126);
    }
    std::vector<float> roww((size_t)N), colw((size_t)nkb);
    for (int64_t n = 0; n < N; ++n) roww[(size_t)n] = std::ldexp(1.0f, (int)(n % 3) - 1);
    for (int64_t g = 0; g < nkb; ++g) colw[(size_t)g] = std::ldexp(1.0f, (int)(g % 3) - 1);
    float* rp = (float*)p.data[(size_t)is].data();
    for (int64_t n = 0; n < N; ++n) rp[n] = roww[(size_t)n];
    float* cp = (float*)p.data[(size_t)icol].data();
    for (int64_t g = 0; g < nkb; ++g) cp[g] = colw[(size_t)g];

    const std::vector<RadParam> lp = { st_pi("N", N), st_pi("K", K), st_pi("N_odd", N),
                                        st_pi("K_odd", K), st_pi("group", 128),
                                        st_ps("dtype", "i8a8h") };
    std::vector<uint8_t> wq, wsc;
    RadLayout lw{}, ls{};
    const int rw = stored(row, lp, 2, p, { "codes", "trellis", "trellis.mad" }, &wq, &lw);
    const int rs = stored(row, lp, 3, p, { "scale", "scale.col" }, &wsc, &ls);
    if (rw != RAD_OK || rs != RAD_OK) {
        *why = "relayout rc " + std::to_string(rw) + "/" + std::to_string(rs);
        return false;
    }
    std::string inv;
    if (!restores(row, lp, 2, p, { "codes", "trellis", "trellis.mad" }, wq, &inv) ||
        !restores(row, lp, 3, p, { "scale", "scale.col" }, wsc, &inv)) {
        *why = "stores do not invert: " + inv;
        return false;
    }

    const int64_t k0 = nkb > 1 ? 141 : 13;
    std::vector<int8_t> act((size_t)K, 0);
    act[(size_t)k0] = 1;
    std::vector<float> act_scale((size_t)nkb, 1.0f);
    std::vector<uint16_t> out((size_t)N, rad_f32_to_bf16(123.0f));

    std::vector<RadTensor> ts = {
        st_tensor(act.data(), RAD_I8, { 1, K }),
        st_tensor(act_scale.data(), RAD_F32, { 1, nkb }),
        st_tensor(wq.data(), lw.dtype, { N, K }),
        st_tensor(wsc.data(), ls.dtype, { N, K }),   /* the host bind reads the joined scale as N x K */
        st_tensor(out.data(), RAD_BF16, { 1, N }),
        st_tensor(nullptr, RAD_F32, { 1 }),
        st_tensor(nullptr, RAD_U8, { 1 }) };
    st_absent(ts[5]);
    st_absent(ts[6]);
    const std::vector<RadParam> ps = { st_pi("M", 1), st_pi("N", N), st_pi("K", K),
                                       st_pi("group", 128), st_ps("dtype", "i8a8h") };
    RadArgs a;
    std::memset(&a, 0, sizeof a);
    a.t = ts.data();
    a.n_t = (int)ts.size();
    a.p = ps.data();
    a.n_p = (int)ps.size();
    a.world_size = 1;
    std::vector<uint8_t> scratch;
    if (row->scratch) {
        const int64_t need = row->scratch(&a);
        if (need < 0) {
            *why = "scratch rc " + std::to_string((int)need);
            return false;
        }
        if (need > 0) {
            scratch.assign((size_t)need, 0);
            a.scratch = scratch.data();
            a.scratch_bytes = need;
        }
    }
    const int rc = row->launch(&a, (RadStream)0);
    if (rc != RAD_OK) {
        *why = "launch rc " + std::to_string(rc);
        return false;
    }

    const int64_t rb = p.row_bytes(ic);
    const uint8_t* base = p.data[(size_t)ic].data();
    const int8_t* lut = (const int8_t*)p.data[(size_t)ia].data();
    int64_t bad = 0, first = -1;
    for (int64_t n = 0; n < N; ++n) {
        uint32_t s = 0;
        const int64_t start = n / run * run;
        const int64_t len = std::min(N - start, run);
        for (int j = 14; j >= 0; --j) {
            int64_t rr = n - j;
            if (rr < start) rr += len;
            s = (s << 1) | (uint32_t)rad_load_bits(base + rr * rb, 1, k0);
        }
        const float f = (float)lut[s & 0x7FFFu] * roww[(size_t)n] * colw[(size_t)(k0 / 128)];
        const uint16_t want = rad_f32_to_bf16(f);
        if (out[(size_t)n] != want) {
            if (first < 0) first = n;
            ++bad;
        }
    }
    if (bad) {
        *why = std::to_string(bad) + " of " + std::to_string(N) +
               " outputs differ from the scalar decode, first row " + std::to_string(first);
        return false;
    }
    (void)what;
    return true;
}

}  // namespace

TEST(u1_trellis_host_exact) {
    struct Shape {
        const char* what;
        int64_t N, K, run;
    };
    const Shape shapes[] = { { "gate/up", 4608, 5120, 512 }, { "down", 5120, 2304, 1024 } };
    const char* plugins[] = { "libavx.so", "libref.so" };
    const char* rows[] = { "avx_gemm_nt_q", "ref_gemm_nt_q" };
    for (int i = 0; i < 2; ++i) {
        HostPlugin pl;
        std::string why;
        const std::string path = home() + "/kernels/" + plugins[i];
        if (::access(path.c_str(), R_OK) != 0) ARTIFACT_MISSING(path);
        REQUIRE(open_plugin(plugins[i], &pl, &why));
        const RadKernelInfo* row = pl.find(rows[i]);
        REQUIRE(row != nullptr);
        for (const Shape& s : shapes) {
            std::string msg;
            const bool ok = host_exact(row, s.what, s.N, s.K, s.run, &msg);
            if (!ok)
                std::fprintf(stderr, "  %s %s N=%lld K=%lld run=%lld: %s\n", plugins[i], s.what,
                             (long long)s.N, (long long)s.K, (long long)s.run, msg.c_str());
            CHECK(ok);
        }
    }
}

RAD_TEST_MAIN()
