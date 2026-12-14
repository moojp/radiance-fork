/* seedvr2_parity_test.cpp -- arch/seedvr2's NaDiT against ComfyUI-SeedVR2's on the host:
 * tests/gen/mkseedvr2golden.py's tiny random release (E4M3 blocks and pos_emb.pt, as shipped),
 * folded by rad-convert's checkpoint reader, served at bf16 as data/recipes/seedvr2-3b-bf16.recipe
 * stores it, declared through the real builder and run by libref. One step from the reference's
 * noise and encoded latent on a still and a clip grid, each held to the reference's bf16 error
 * against its float64 run. */
#include "rad_test.h"
#define RAD_ARCH_NO_EXPORTS
#include "../arch/seedvr2/seedvr2.cpp"

#include "build/rad_build.h"
#include "device/device.h"
#include "format/checkpoint.h"
#include "plugin/registry.h"
#include "rad_core.h"
#include "runtime/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace rad;
using rad::arch::decl_b;

namespace {

const std::string kDir = std::string(RAD_GOLDEN_FIXTURES) + "/seedvr2_tiny";

/* mkseedvr2golden.py's GRIDS, in latent voxels, and the patch rows the DiT is declared for. */
constexpr int32_t kGrids[2][3] = { { 1, 48, 48 }, { 5, 4, 4 } };
constexpr int64_t kRows = 24 * 24, kFrames = 5, kSide = 24;

seedvr2::Dit g_dit;
std::array<int32_t, 3> g_patches{};

void dit_step(RadCtx* c, const RadBatch*) {
    if (g_dit.step(c, g_patches) < 0) rad_step_fail(c, "the SeedVR2 DiT step failed");
}

/* Every declared weight resolved through the checkpoint, in the form its kernel reads it. */
int load_weights(Checkpoint& ck, Program& prog, RadStream stream, std::vector<void*>* owned) {
    for (size_t i = 1; i < prog.weights.size(); ++i) {
        WeightInfo& w = prog.weights[i];
        CkptWeight cw;
        std::string why;
        RAD_TRY(ckpt_resolve(ck, prog, w.name, false, &cw, &why));
        std::vector<float> rows(size_t(cw.rows * cw.cols));
        RAD_TRY(ckpt_rows_f32(cw, 0, cw.rows, rows.data(), &why));
        const RadKernelInfo* ki = weight_layout_kernel(prog, w);
        const uint32_t dt = ki ? w.decl.dtype : w.stored_dtype;
        if (dt != RAD_BF16 && dt != RAD_F32) return RAD_E_DTYPE;
        std::vector<uint8_t> bytes(rows.size() * (dt == RAD_F32 ? 4 : 2));
        for (size_t k = 0; k < rows.size(); ++k) {
            if (dt == RAD_F32) std::memcpy(&bytes[4 * k], &rows[k], 4);
            else reinterpret_cast<uint16_t*>(bytes.data())[k] = rad_f32_to_bf16(rows[k]);
        }
        std::vector<uint8_t> laid;
        if (ki) {
            if (w.n_sel != 1 || !ki->relayout) return RAD_E_STATE;
            const Resolved& res = prog.ops[size_t(w.lay_op)].bands[size_t(w.lay_band)].dom[w.lay_dom];
            RadTensor planes[RAD_ENC_MAX_PLANES];
            weight_planes(w, planes);
            planes[0].data = bytes.data();
            laid.resize(size_t(w.stored_bytes));
            RAD_TRY(ki->relayout(res.geom.params(), res.geom.n_params(), w.lay_operand, &w.enc, w.sel, planes,
                                 w.n_sel, laid.data(), w.stored_bytes));
            bytes.swap(laid);
        }
        if (int64_t(bytes.size()) != w.stored_bytes) return RAD_E_SHAPE;
        void* p = rad_dev_alloc(w.stored_bytes, RAD_MEM_DEVICE);
        if (!p) return RAD_E_NOMEM;
        owned->push_back(p);
        RAD_TRY(rad_memcpy_async(p, bytes.data(), w.stored_bytes, stream));
        RAD_TRY(rad_stream_sync(stream));
        w.ptr = p;
    }
    return RAD_OK;
}

/* Within 25% of the bf16 reference's relative RMS error against float64, and 50% of its largest. */
void check_spread(const char* what, const std::vector<float>& native, const float* precise,
                  const uint16_t* upstream, size_t n) {
    double native_sum = 0, upstream_sum = 0, signal = 0, native_max = 0, upstream_max = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = native[i] - precise[i], u = rad_bf16_to_f32(upstream[i]) - precise[i];
        REQUIRE(std::isfinite(a));
        native_sum += a * a;
        upstream_sum += u * u;
        signal += double(precise[i]) * precise[i];
        native_max = std::max(native_max, std::abs(a));
        upstream_max = std::max(upstream_max, std::abs(u));
    }
    const double native_rel = std::sqrt(native_sum / signal), upstream_rel = std::sqrt(upstream_sum / signal);
    std::printf("  %s versus float64: native max %.4g relative %.4g, bf16 reference max %.4g relative %.4g\n",
                what, native_max, native_rel, upstream_max, upstream_rel);
    CHECK(native_rel <= 1.25 * upstream_rel);
    CHECK(native_max <= 1.5 * upstream_max);
}

}  // namespace

TEST(seedvr2_nadit_parity) {
    NEED_ARTIFACT(kDir + "/seedvr2_tiny.safetensors");
    const std::string golden = read_file(std::string(RAD_GOLDEN_FIXTURES) + "/seedvr2_golden.bin");
    size_t expect = 0;
    for (const auto& g : kGrids) expect += size_t(g[0]) * g[1] * g[2] * seedvr2::kLatent * (2 + 2 + 6);
    REQUIRE_EQ(golden.size(), expect);

    Checkpoint ck;
    REQUIRE_OK(ck.open(kDir + "/seedvr2_tiny.safetensors"));
    REQUIRE_OK(ck.add_file(kDir + "/pos_emb.pt"));
    REQUIRE_EQ(ck.meta().arch, std::string("seedvr2"));
    seedvr2::Dims dims;
    REQUIRE_OK(seedvr2::read_dims(&ck.meta().m, &dims));
    CHECK_EQ(dims.blocks, int64_t(3));
    CHECK_EQ(dims.mm_layers, int64_t(1));
    CHECK_EQ(dims.text_width, int64_t(64));

    Registry reg;
    REQUIRE(reg.load_plugin(home() + "/kernels/libref.so", 0) >= 0);
    RadBuildCtx bc{};
    bc.world_size = 1;
    bc.max_seqs = 1;
    bc.max_tok = kRows + seedvr2::kText;
    bc.scope = "";
    Builder b(reg, ck.meta().m, bc);
    // As the bf16 recipe stores them: the rotary table f32, everything else bf16.
    b.set_sources([&](const std::string& name, const Program& prog, WeightSource* out) -> int {
        CkptWeight w;
        std::string why;
        RAD_TRY(ckpt_resolve(ck, prog, name, false, &w, &why));
        out->enc = rad_enc_plain(name == "dit.rope.table" ? RAD_F32 : RAD_BF16);
        out->rank = w.rank;
        std::copy(w.shape, w.shape + RAD_MAX_RANK, out->shape);
        return RAD_OK;
    });
    rad::arch::Names nm;
    const int64_t voxels = 4 * kRows;
    const rad_buf x_t = decl_b(&b, "test.x_t", RAD_BF16, { voxels, seedvr2::kLatent }, RAD_BUF_PERSIST);
    const rad_buf lq = decl_b(&b, "test.lq", RAD_BF16, { voxels, seedvr2::kLatent }, RAD_BUF_PERSIST);
    const rad_buf denoised = decl_b(&b, "test.denoised", RAD_BF16, { voxels, seedvr2::kLatent }, RAD_BUF_PERSIST);
    REQUIRE(x_t && lq && denoised);
    REQUIRE_OK(g_dit.declare(&b, nm, dims, kRows, kFrames, kSide, x_t, lq, denoised));
    REQUIRE(b.finish() >= 0);
    Program prog = std::move(b.program());

    RadStream stream = nullptr;
    REQUIRE_OK(rad_stream_create(&stream, 0));
    std::vector<void*> owned;
    REQUIRE_OK(load_weights(ck, prog, stream, &owned));
    Ctx ctx;
    CtxDesc cd;
    cd.program = &prog;
    cd.arch_step = &dit_step;
    cd.record_passes = false;
    REQUIRE(ctx.init(cd) >= 0);
    for (size_t i = 1; i < prog.ops.size(); ++i) REQUIRE(ctx.set_op_domain(rad_op(i), RAD_DOMAIN_HOST) >= 0);

    const char* at = golden.data();
    for (const auto& g : kGrids) {
        const size_t n = size_t(g[0]) * g[1] * g[2] * seedvr2::kLatent;
        REQUIRE_OK(rad_memcpy_async(ctx.buf_ptr(x_t), at, int64_t(2 * n), ctx.stream()));
        REQUIRE_OK(rad_memcpy_async(ctx.buf_ptr(lq), at + 2 * n, int64_t(2 * n), ctx.stream()));
        const auto* precise = reinterpret_cast<const float*>(at + 4 * n);
        const auto* upstream = reinterpret_cast<const uint16_t*>(at + 8 * n);
        at += 10 * n;
        g_patches = { g[0], g[1] / 2, g[2] / 2 };
        RadBatch batch{};
        batch.n_seq = 1;
        batch.n_tok = g_patches[0] * g_patches[1] * g_patches[2];
        REQUIRE_OK(ctx.run_step(&batch));
        std::vector<uint16_t> raw(n);
        REQUIRE_OK(rad_memcpy_async(raw.data(), ctx.buf_ptr(denoised), int64_t(2 * n), ctx.stream()));
        REQUIRE_OK(rad_stream_sync(ctx.stream()));
        std::vector<float> native(n);
        for (size_t i = 0; i < n; ++i) native[i] = rad_bf16_to_f32(raw[i]);
        char what[64];
        std::snprintf(what, sizeof what, "endpoint on %d x %d x %d", g[0], g[1], g[2]);
        check_spread(what, native, precise, upstream, n);
    }

    ctx.shutdown();
    for (void* p : owned) rad_dev_free(p, RAD_MEM_DEVICE);
    rad_stream_destroy(stream);
}

RAD_TEST_MAIN()
