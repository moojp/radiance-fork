// SPDX-License-Identifier: Apache-2.0
#include "server_fakes.h"
#include "gen/restoration_driver.h"
#include "mm/media.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include <future>

namespace {

struct Bridge final : IImageFilter {
    gen::RestorationDriver& drv;
    explicit Bridge(gen::RestorationDriver& d) : drv(d) {}
    const gen::FilterInfo& info() const override { return drv.info(); }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string* why) override {
        return drv.submit(std::move(r), why);
    }
    int64_t queued() const override { return drv.queued(); }
    int64_t running() const override { return drv.running(); }
};

}  /* namespace */

TEST(images_edits_upscales_through_a_restoration_model) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    struct Stream {
        RadStream value = nullptr;
        ~Stream() { if (value) rad_stream_destroy(value); }
    } device;
    REQUIRE_EQ(rad_stream_create(&device.value, 0), RAD_OK);
    Program program;
    program.restoration = {16, 4, 1};
    gen::RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, device.value), RAD_OK);
    Bridge bridge(driver);
    Fixture fixture(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &bridge;
    }});
    const json caps = json::parse(fixture.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(caps.value("image_upscale", false));
    CHECK(caps["upscale_scales"] == json::array({1, 2, 4}));
    CHECK_EQ(caps.value("upscale_scale", 0), 4);
    CHECK_EQ(caps.value("upscale_levels", -1), 0);

    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    HttpRequest edit;
    edit.method = "POST";
    edit.path = "/v1/images/edits";
    edit.form = {{"model", "", "", "test-model"}, {"prompt", "", "", "ignored"},
                 {"creativity", "", "", "3"},
                 {"image", "a.png", "image/png", std::string(png.begin(), png.end())}};
    const auto refused = fixture.srv->router().dispatch(edit);
    CHECK_EQ(refused.status, 400);

    edit.form[2] = {"scale", "", "", "2"};
    auto reply = std::async(std::launch::async, [&] { return fixture.srv->router().dispatch(edit); });
    for (int i = 0; !driver.queued() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (int pass = 0; pass < 6; ++pass) {
        REQUIRE(driver.next(pass));
        if (pass % 3 == 2) {
            const auto& output = driver.readbacks().front();
            std::fill_n(static_cast<uint16_t*>(output.host), output.bytes / 2, 0);
        }
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    const auto done = reply.get();
    REQUIRE_EQ(done.status, 200);
    const json body = json::parse(done.body);
    CHECK_EQ(body["size"], "24x14");
    CHECK_EQ(body["scale"], 2);
    CHECK_EQ(body["model"], "test-model");
    CHECK_EQ(body["usage"]["tiles"], 2);
    std::vector<uint8_t> file;
    REQUIRE(base64_decode(body["data"][0]["b64_json"].get<std::string>(), &file));
    mm::Frame frame;
    REQUIRE_EQ(mm::decode_image(file.data(), file.size(), 1 << 20, &frame, &why), RAD_OK);
    CHECK_EQ(frame.w, 24);
    CHECK_EQ(frame.h, 14);

    /* A target and no scale run the smallest scale reaching it: two tiles at 2. */
    edit.form[2] = {"outscale", "", "", "1.5"};
    reply = std::async(std::launch::async, [&] { return fixture.srv->router().dispatch(edit); });
    for (int i = 0; !driver.queued() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    int passes = 0;
    for (; (driver.queued() || driver.running()) && passes < 100; ++passes) {
        REQUIRE(driver.next(passes));
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    CHECK_EQ(passes, 6);
    const auto smaller = reply.get();
    REQUIRE_EQ(smaller.status, 200);
    CHECK_EQ(json::parse(smaller.body)["size"], "18x11");
    CHECK_EQ(json::parse(smaller.body)["scale"], 2);
}

RAD_TEST_MAIN()
