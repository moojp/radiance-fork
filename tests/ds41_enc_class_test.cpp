/* ds41_enc_class_test.cpp -- the encodings in Changlang1's DeepSeek-V4.1-Flash-1214 file
 * (and the same form at other trellis widths) are classified by the engine's expert form table,
 * and mixed-width expert layers group into the expected cohorts. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/common/rad_block_moe_q.h"

using namespace rad::arch;

namespace {

RadEncoding ds41_trellis(uint32_t codes_dt, int64_t extent, int64_t run) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", codes_dt, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, extent, 1);
    e.plane[t].block[0] = run;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

RadEncoding ds41_iq8r_head() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

}  // namespace

TEST(ds41_trellis_encodings_are_the_trellis_form) {
    struct Case {
        const char* what;
        uint32_t    codes_dt;
        int64_t     extent, run;
    };
    const Case cases[] = {
        { "u6 L16 run 64",   RAD_U6, 65536,   64 },
        { "u6 L16 run 128",  RAD_U6, 65536,  128 },
        { "u6 L16 run 256",  RAD_U6, 65536,  256 },
        { "u3 L16 run 512",  RAD_U3, 65536,  512 },
        { "u3 L16 run 1024", RAD_U3, 65536, 1024 },
        { "u2 L15 run 512",  RAD_U2, 32768,  512 },
        { "u2 L15 run 1024", RAD_U2, 32768, 1024 },
        { "u1 L15 run 512",  RAD_U1, 32768,  512 },
        { "u1 L15 run 1024", RAD_U1, 32768, 1024 },
    };
    for (const auto& c : cases) {
        const RadEncoding e = ds41_trellis(c.codes_dt, c.extent, c.run);
        CHECK_EQ(MoeQ::format_of(e), 11);
        CHECK(linear_w8h_form(e) == W8hForm::Trellis);
        CHECK(linear_w8h_mad(e));
        CHECK(linear_w8h_rowf(e));
        CHECK_EQ(linear_w8h_group(e), 128);
    }
}

TEST(ds41_iq8r_head_is_the_wide_i8_form) {
    const RadEncoding e = ds41_iq8r_head();
    CHECK(linear_is_iq8r(e));
    CHECK(linear_w8h_form(e) == W8hForm::I8);
    CHECK_EQ(linear_w8h_group(e), 256);
}

TEST(ds41_mixed_u1_u2_u3_experts_group_into_three_cohorts) {
    RadBuilder b;
    Names nm;
    const RadEncoding u3[2] = { ds41_trellis(RAD_U3, 65536, 512), ds41_trellis(RAD_U3, 65536, 1024) };
    const RadEncoding u2[2] = { ds41_trellis(RAD_U2, 32768, 512), ds41_trellis(RAD_U2, 32768, 1024) };
    const RadEncoding u1[2] = { ds41_trellis(RAD_U1, 32768, 512), ds41_trellis(RAD_U1, 32768, 1024) };
    const int order[6] = { 0, 1, 2, 0, 1, 2 };   /* u3, u2, u1, u3, u2, u1 */
    for (int e = 0; e < 6; ++e) {
        const RadEncoding* p = order[e] == 0 ? u3 : order[e] == 1 ? u2 : u1;
        b.encs.push_back({ "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight", p[0] });
        b.encs.push_back({ "blk.1.ffn_down_exps." + std::to_string(e) + ".weight", p[1] });
    }
    std::vector<int> grp;
    CHECK_EQ(MoeQ::rate_groups(&b, nm, 1, 6, &grp), RAD_OK);
    REQUIRE_EQ(grp.size(), (size_t)6);
    const int want[6] = { 0, 1, 2, 0, 1, 2 };
    for (int e = 0; e < 6; ++e) CHECK_EQ(grp[(size_t)e], want[e]);
}

RAD_TEST_MAIN()
