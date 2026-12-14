/* arch/seedvr2's NaDiT on the recording builder: what it declares at bf16 and at block FP8, and
 * what one pass issues; and the window layout it uploads. */
#include "arch_fakes.h"
#include "../arch/seedvr2/dit.h"

#include <cstring>
#include <set>

namespace {

using namespace rad::arch;

/* The blocks' linears at `linears`, every other weight plain bf16. */
void encodings(RadBuilder& b, const RadEncoding& linears) {
    for (const char* leaf : { ".qkv.weight", ".attn_out.weight", ".gate_up.weight", ".down.weight" })
        b.encs.push_back({ leaf, linears });
    b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });
}

struct Fixture {
    RadBuilder b{};
    Names nm;
    seedvr2::Dit dit;
    rad_buf x_t = 0, lq = 0, denoised = 0;

    /* A 64-pixel tile (4 x 4 patches) over `frames` latent frames. */
    int declare(const RadEncoding& linears, int64_t frames = 1) {
        encodings(b, linears);
        const int64_t rows = 16 * frames;
        x_t = decl_b(&b, "x_t", RAD_BF16, { 4 * rows, 16 }, RAD_BUF_PERSIST);
        lq = decl_b(&b, "lq", RAD_BF16, { 4 * rows, 16 }, RAD_BUF_PERSIST);
        denoised = decl_b(&b, "denoised", RAD_BF16, { 4 * rows, 16 }, RAD_BUF_PERSIST);
        return dit.declare(&b, nm, { 32, 10, 2560, 6912, 5120 }, rows, frames, 4, x_t, lq, denoised);
    }
};

}  // namespace

TEST(seedvr2_shares_its_activations_across_blocks) {
    Fixture f;
    REQUIRE_OK(f.declare(rad_enc_plain(RAD_BF16)));
    /* Only the host's window layout and the latent and patch grids persist, all i32; every
     * activation is a transient the planner may alias. */
    int persist = 0;
    for (const auto& buf : f.b.bufs) {
        if (buf.name.rfind("dit.", 0) != 0 || buf.d.kind != RAD_BUF_PERSIST) continue;
        ++persist;
        CHECK_EQ(buf.d.dtype, (uint32_t)RAD_I32);
    }
    CHECK_EQ(persist, 2 * 7 + 2);
    std::set<std::string> names;
    for (const auto& buf : f.b.bufs) CHECK(names.insert(buf.name).second);

    CHECK_EQ(count_op(f.b, "attn_dense"), 32);
    CHECK_EQ(count_op(f.b, "wan_rope"), 32);
    CHECK_EQ(count_op(f.b, "gather_rows"), 32 + 6);
    CHECK_EQ(count_op(f.b, "gemm_nt"), 4 * (2 * 10 + 22));
    CHECK_EQ(count_op(f.b, "gemm_nt_q"), 0);
    CHECK_EQ(count_op(f.b, "quant_act_fp8"), 0);
    CHECK_EQ(pint(find_op(f.b, "attn_dense"), "max_seqlen"), 16 + 58);

    /* Ten blocks of two streams, then shared weights. */
    CHECK(find_w(f.b, "dit.blocks.9.txt.qkv.weight") != nullptr);
    CHECK(find_w(f.b, "dit.blocks.10.all.qkv.weight") != nullptr);
    CHECK(find_w(f.b, "dit.blocks.10.txt.qkv.weight") == nullptr);
    const auto* gu = find_map(f.b, "dit.blocks.0.vid.gate_up.weight");
    REQUIRE(gu);
    REQUIRE_EQ(gu->src.size(), 2u);
    CHECK_EQ(gu->src[0], std::string("blocks.0.mlp.vid.proj_in_gate.weight"));
    CHECK_EQ(gu->src[1], std::string("blocks.0.mlp.vid.proj_in.weight"));
    /* The q gains for every head, then the k gains. */
    std::vector<std::string> gain;
    for (const auto& m : f.b.maps)
        if (m.declared == "dit.blocks.12.all.qk_gain")
            for (const auto& s : m.src) gain.push_back(s);
    REQUIRE_EQ(gain.size(), 40u);
    CHECK_EQ(gain[19], std::string("blocks.12.attn.norm_q.all.weight"));
    CHECK_EQ(gain[20], std::string("blocks.12.attn.norm_k.all.weight"));
    const auto* table = find_w(f.b, "dit.rope.table");
    REQUIRE(table);
    CHECK_EQ(table->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(table->d.shape[1], 44);
}

TEST(seedvr2_serves_block_fp8_linears_and_refuses_other_forms) {
    Fixture f;
    REQUIRE_OK(f.declare(rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128)));
    CHECK(f.dit.g.native_fp);
    CHECK_EQ(count_op(f.b, "gemm_nt_q"), 4 * (2 * 10 + 22));
    CHECK_EQ(count_op(f.b, "quant_act_fp8"), 3 * 32);
    CHECK_EQ(count_op(f.b, "gemm_nt"), 0);

    Fixture g;
    CHECK_EQ(stderr_of_rc([&] { return g.declare(rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)); }),
             RAD_E_UNSUPPORTED);
}

TEST(seedvr2_runs_a_pass_with_the_last_blocks_text_left_out) {
    for (const bool fp8 : { false, true }) {
        Fixture f;
        REQUIRE_OK(f.declare(fp8 ? rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128)
                                 : rad_enc_plain(RAD_BF16), 2));
        RadBatch batch{};
        RadCtx run{};
        run.b = &f.b;
        run.batch = &batch;
        run.capture_copies = true;
        REQUIRE_OK(f.dit.step(&run, { 2, 4, 4 }));
        REQUIRE(run.step_fail.empty());
        /* The patchify reads the latent grid and the unpatchify the patch grid. */
        auto grid_of = [&](const char* name) {
            std::vector<int32_t> g;
            for (const auto& issue : run.issues)
                if (f.b.op_of(issue.op)->op == name)
                    for (const auto& copy : run.copy_data)
                        if (copy.buf == issue.opd[1].handle && copy.data.size() == 3 * sizeof(int32_t)) {
                            g.resize(3);
                            std::memcpy(g.data(), copy.data.data(), copy.data.size());
                        }
            return g;
        };
        CHECK(grid_of("s2d3d") == (std::vector<int32_t>{ 2, 8, 8 }));
        CHECK(grid_of("d2s3d") == (std::vector<int32_t>{ 2, 4, 4 }));
        const int64_t rows = 32;
        int attention = 0;
        const RecIssue* last_act = nullptr;
        for (const auto& issue : run.issues) {
            const RecOp* op = f.b.op_of(issue.op);
            if (op->op == "attn_dense") {
                ++attention;
                const int mode = (attention - 1) % 2;
                CHECK_EQ(issue.n, (int64_t)f.dit.layouts[mode].host.joint.size());
            }
            if (op->op == "act_mul") last_act = &issue;
        }
        CHECK_EQ(attention, 32);
        REQUIRE(last_act);
        CHECK_EQ(last_act->n, rows);
        CHECK_EQ(issued_ops(f.b, run).back(), std::string("add"));
        CHECK_EQ(run.issues.back().opd.back().handle, f.denoised);
        CHECK_EQ(run.issues.back().n, 4 * rows);
        /* The text rows follow the visual rows in the stream. */
        for (const auto& issue : run.issues)
            if (f.b.op_of(issue.op)->op == "gemm_nt_bias" && issue.n == 58)
                CHECK_EQ(issue.opd.back().offset, rows * f.dit.dims.width);
        CHECK_LINT(f.b, &run);
    }
}

TEST(seedvr2_declared_again_takes_every_handle_from_the_new_builder) {
    /* The engine may declare a slot's model again on a fresh builder; a handle kept from the first
     * build names some other weight in the second. */
    Fixture f;
    REQUIRE_OK(f.declare(rad_enc_plain(RAD_BF16)));
    f.b = RadBuilder{};
    f.nm = Names{};
    REQUIRE_OK(f.declare(rad_enc_plain(RAD_BF16)));
    RadBatch batch{};
    RadCtx run{};
    run.b = &f.b;
    run.batch = &batch;
    run.capture_copies = true;
    REQUIRE_OK(f.dit.step(&run, { 1, 4, 4 }));
    REQUIRE(run.step_fail.empty());
    int gathers = 0;
    for (const auto& issue : run.issues)
        if (f.b.op_of(issue.op)->op == "gather_rows" && issue.opd[0].kind == RAD_OPK_WEIGHT) {
            ++gathers;
            CHECK_EQ(f.b.weights[issue.opd[0].handle - 1].name, std::string("dit.rope.table"));
        }
    CHECK_EQ(gathers, 6);   /* three axes for each of the two window layouts */
}

TEST(seedvr2_windows_cover_every_row_once_and_copy_the_text_into_each) {
    for (const bool shifted : { false, true })
        for (const std::array<int32_t, 3> grid : { std::array<int32_t, 3>{ 1, 64, 64 },
                                                   std::array<int32_t, 3>{ 3, 45, 80 },
                                                   std::array<int32_t, 3>{ 1, 1, 7 } }) {
            const auto l = seedvr2::windows(grid, shifted, 58, 128);
            const int32_t rows = grid[0] * grid[1] * grid[2];
            REQUIRE_EQ(l.rows, rows);
            REQUIRE_EQ(l.cu.size(), (size_t)l.count + 1);
            REQUIRE_EQ(l.joint.size(), (size_t)rows + (size_t)l.count * 58);
            std::vector<int> seen(rows + 58, 0);
            for (int32_t j : l.joint) ++seen.at(j);
            for (int32_t r = 0; r < rows; ++r) CHECK_EQ(seen[r], 1);
            for (int32_t j = 0; j < 58; ++j) CHECK_EQ(seen[rows + j], l.count);
            std::set<int32_t> out(l.restore.begin(), l.restore.end());
            CHECK_EQ(out.size(), l.restore.size());
            CHECK_EQ(*out.rbegin(), rows + 58 + l.count * 58 - 1);
            int32_t count = 0, longest = 0;
            seedvr2::window_bound(grid, &count, &longest);
            CHECK(l.count <= count);
            CHECK(l.max_seqlen <= longest + 58);
            for (int32_t r = 0; r < rows; ++r) CHECK(l.pos[0][r] >= 58);
            CHECK_EQ(l.pos[1][rows + 57], 57);
        }
}

RAD_TEST_MAIN()
