#include "arch_fakes.h"
#include "plugin_loader.h"
#define RAD_ARCH_NO_EXPORTS
#include "../arch/flashvsr/flashvsr.cpp"
#include "../core/format/safetensors.h"
#include "../core/format/torch_zip.h"
#include "rad_plugin.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

static RadRestorationDecl declared_fv{};
extern "C" int rad_declare_restoration(RadBuilder*, const RadRestorationDecl* decl) {
    declared_fv = *decl;
    return RAD_OK;
}

namespace {

constexpr int64_t kSide = 256;

struct Fixture {
    RadBuilder b{};
    MetaKV     fields{ RadModelMeta{} };
    explicit Fixture(const char* side = "256") {
        fields.set("flashvsr.tile_side", side);
        auto build = build_ctx(0, 1);
        REQUIRE_EQ(fvsr::declare(&b, fields.meta(), &build), RAD_OK);
    }
    std::string op_name(const RecIssue& i) const { return b.op_of(i.op)->op; }
};

/* One pass on a context of its own, checked for a failure and the lint. */
std::unique_ptr<RadCtx> run_pass(Fixture& f, const RadBatch& batch) {
    auto c = std::make_unique<RadCtx>();
    c->b = &f.b;
    c->batch = &batch;
    fvsr::step(c.get(), &batch);
    CHECK(c->step_fail.empty());
    CHECK_LINT(f.b, c.get());
    return c;
}

}  /* namespace */

TEST(flashvsr_declares_a_streaming_restoration_engine) {
    Fixture f;
    CHECK_EQ(declared_fv.tile_side, (int32_t)kSide);
    CHECK_EQ(declared_fv.latent_scale, 8);
    CHECK_EQ(declared_fv.clip_frames, 16);
    CHECK_EQ(declared_fv.clip_history, 5);
    CHECK_EQ(declared_fv.clip_delay, 3);
    RadArchProbe probe{};
    REQUIRE_EQ(fvsr::probe(f.fields.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.gen_rows, kSide * kSide);
    CHECK_EQ(probe.gen_filter, 1);
    /* Six blocks keep three grids of keys and values, the rest one; a grid is 2 x 2 windows of 128. */
    const auto* first = find_b(f.b, "fv.blocks.0.kv_cache");
    const auto* second = find_b(f.b, "fv.blocks.1.kv_cache");
    REQUIRE(first && second);
    CHECK_EQ(first->d.kind, RAD_BUF_PERSIST);
    CHECK_EQ(first->d.shape[0], 3 * 4 * 128);
    CHECK_EQ(second->d.shape[0], 4 * 128);
    CHECK_EQ(first->d.shape[1], 2 * 1536);
    /* The release's split TGrow weights read their frame's rows. */
    const auto* grow = find_w(f.b, "fv.TCDecoder.decoder.15.conv.weight.rows256");
    REQUIRE(grow);
    CHECK_EQ(grow->d.shape[0], 256);

    MetaKV bad{ RadModelMeta{} };
    bad.set("flashvsr.tile_side", "200");
    RadBuilder b2{};
    auto build = build_ctx(0, 1);
    CHECK_EQ(fvsr::declare(&b2, bad.meta(), &build), RAD_E_UNSUPPORTED);
}

TEST(flashvsr_clip_windows_carry_the_attention_history) {
    Fixture f;
    std::vector<float> pixels(22 * 8 * 16 * 3);
    uint32_t seed[2] = { 7, 0 };
    RadVideoGenBatch v{};
    v.enc_pixels = pixels.data();
    v.enc_width = 16;
    v.enc_height = 8;
    v.seed = seed;
    RadBatch batch{};
    batch.vgen_b = &v;
    /* The select ops' pooled key rows, by block, for each window's transformer pass. */
    std::vector<std::vector<int64_t>> keys;
    for (int w = 0; w < 3; ++w) {
        v.chunk = w;
        batch.gen = RAD_GEN_PASS_VENCODE;
        auto enc = run_pass(f, batch);
        batch.gen = RAD_GEN_PASS_VSTEP;
        auto den = run_pass(f, batch);
        keys.emplace_back();
        for (const auto& i : den->issues)
            if (f.op_name(i) == "attn_block_select") keys.back().push_back(i.opd[1].rows);
        batch.gen = RAD_GEN_PASS_VDECODE;
        auto dec = run_pass(f, batch);
        int frames = 0;
        for (const auto& i : dec->issues) frames += f.op_name(i) == "to_rgba8";
        CHECK_EQ(frames, 16);
    }
    /* A 16 x 8 picture pads to one window a frame pair: G = 1. */
    REQUIRE_EQ(keys[0].size(), (size_t)30);
    CHECK_EQ(keys[0][0], 2);
    CHECK_EQ(keys[1][0], 4);
    CHECK_EQ(keys[2][0], 5);
    CHECK_EQ(keys[1][1], 3);
    CHECK_EQ(keys[2][1], 3);
    /* A new clip starts again from no history. */
    v.chunk = 0;
    batch.gen = RAD_GEN_PASS_VSTEP;
    auto again = run_pass(f, batch);
    for (const auto& i : again->issues)
        if (f.op_name(i) == "attn_block_select") CHECK_EQ(i.opd[1].rows, 2);
}

TEST(flashvsr_a_still_decodes_one_frame_into_its_output) {
    Fixture f;
    RadGenBatch g{};
    g.dec_width = g.dec_height = (int32_t)kSide;
    RadBatch batch{};
    batch.gen_b = &g;
    for (int32_t pass : { RAD_GEN_PASS_COND, RAD_GEN_PASS_DENOISE }) {
        batch.gen = pass;
        run_pass(f, batch);
    }
    batch.gen = RAD_GEN_PASS_DECODE;
    auto dec = run_pass(f, batch);
    int outputs = 0, bytes = 0;
    for (const auto& i : dec->issues) {
        bytes += f.op_name(i) == "to_rgba8";
        outputs += !i.opd.empty() && i.opd.back().handle == declared_fv.output;
    }
    CHECK_EQ(outputs, 1);
    CHECK_EQ(bytes, 0);
}

TEST(flashvsr_window_order_covers_every_token_and_latent_once) {
    fvsr::Model m;
    m.max = fvsr::size_of(512, 512, false);
    m.max_t = fvsr::tables_of(m.max);
    REQUIRE(fvsr::host_tables(m));
    const fvsr::Size s = fvsr::size_of(264, 392, false);
    const fvsr::Tables t = fvsr::tables_of(s);
    fvsr::fill_tables(m, s);
    std::vector<int32_t> perm(m.host + t.perm, m.host + t.perm + s.N);
    std::vector<int32_t> unpatch(m.host + t.unpatch, m.host + t.unpatch + 4 * s.N);
    std::sort(perm.begin(), perm.end());
    std::sort(unpatch.begin(), unpatch.end());
    for (int64_t i = 0; i < s.N; ++i) CHECK_EQ(perm[(size_t)i], (int32_t)i);
    for (int64_t i = 0; i < 4 * s.N; ++i) CHECK_EQ(unpatch[(size_t)i], (int32_t)i);
    /* Window 1's first token is the second window column of frame 0. */
    int64_t ft, y, x;
    fvsr::token_at(s, 128, &ft, &y, &x);
    CHECK_EQ(ft, 0);
    CHECK_EQ(y, 0);
    CHECK_EQ(x, 8);
    rad_dev_free(m.host, RAD_MEM_HOST_PINNED);
}

TEST(flashvsr_encode_geometry_is_one_window) {
    const int64_t in[3] = { 16, 264, 392 };
    CHECK_EQ(fvsr::encode_geom(RAD_GEN_PASS_VENCODE, in, nullptr, 0), 25);
    int32_t out[25];
    REQUIRE_EQ(fvsr::encode_geom(RAD_GEN_PASS_VENCODE, in, out, 25), 25);
    CHECK_EQ(out[0], 16);
    CHECK_EQ(out[1], 384 / 8);
    CHECK_EQ(out[2], 512 / 8);
    CHECK_EQ(out[23], 22);
    CHECK_EQ(out[24], 4);
    const int64_t odd[3] = { 16, 260, 392 };
    CHECK(fvsr::encode_geom(RAD_GEN_PASS_VENCODE, odd, nullptr, 0) < 0);
    CHECK(fvsr::encode_geom(RAD_GEN_PASS_VSTEP, in, nullptr, 0) < 0);
}

TEST(flashvsr_declarations_use_the_real_kernel_vocabulary) {
    const auto schemas = load_raw_schemas("libref.so");
    REQUIRE(!schemas.empty());
    Fixture f;
    for (const auto& op : f.b.ops) {
        REQUIRE(schemas.count(op.op) != 0);
        const auto* s = schemas.at(op.op);
        for (const auto& p : op.p) {
            bool known = false;
            for (int i = 0; i < s->n_params; ++i) known |= p.key == s->params[i].key;
            CHECK(known);
        }
        for (int i = 0; i < s->n_params; ++i)
            if (s->params[i].required)
                CHECK(std::any_of(op.p.begin(), op.p.end(),
                                  [&](const auto& p) { return p.key == s->params[i].key; }));
    }
}

/* ================================================================== parity with the release
 * The plugin's passes for one window, run on libref over the release's weights, against the
 * upstream reference's trace of the same window (tests/data/flashvsr/reference.py on the research
 * branch): the LQ grids, the patched input, each block, the latent and the decoded frames.
 *
 * Each block and the decoder start from the reference's own input. Run freely, a drift of 2% by
 * block 20, the size upstream shows between two of its attention backends, flips a near-tied
 * window selection (block 21 here, block 25 between upstream's backends) and the rest follows it.
 *
 *   RAD_TEST_FLASHVSR          the release: dit.safetensors, lq_proj_in.safetensors, TCDecoder.ckpt
 *   RAD_TEST_FLASHVSR_FIXTURE  input.rgb (9 x 128 x 128 RGB24), noise.bf16 (c, t, y, x), prompt.bf16
 *                              [512, 4096], reference.rgb, and the trace: lq.<k>.bf16,
 *                              conditioned.bf16, blocks.<l>.bf16, latent.bf16 */
namespace {

/* A precondition of the parity run; the case reports the exception. */
void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    need(f.good(), "cannot read " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

struct Diff { double mae = 0, max = 0, rel = 0; };

template <class A, class B>
Diff diff(int64_t n, A a, B b) {
    Diff d;
    double num = 0, den = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double x = a(i), y = b(i), e = std::fabs(x - y);
        d.mae += e;
        d.max = std::max(d.max, e);
        num += e * e;
        den += y * y;
    }
    d.mae /= double(n);
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

/* Runs recorded issues on libref: every buffer its own memory, the weights read from the
 * release as the converter maps them (core/format/checkpoint.cpp, open_flashvsr). */
struct Executor {
    RadBuilder&                       b;
    std::string                       dir;
    std::vector<uint8_t>              prompt;
    rad::SafeTensorsFile              dit, lq;
    rad::TorchZipFile                 dec;
    KernelPlugin                      ref;
    std::map<std::string, RadLaunchFn> launch;
    std::vector<std::vector<uint8_t>> mem;
    std::map<rad_weight, std::vector<uint16_t>> weights;

    Executor(RadBuilder& builder, const std::string& d, std::vector<uint8_t> p)
        : b(builder), dir(d), prompt(std::move(p)) {
        need(dit.open(dir + "/dit.safetensors") == RAD_OK, "dit.safetensors");
        need(lq.open(dir + "/lq_proj_in.safetensors") == RAD_OK, "lq_proj_in.safetensors");
        std::string why;
        need(dec.open(dir + "/TCDecoder.ckpt", &why) == RAD_OK, "TCDecoder.ckpt: " + why);
        need(ref.open_named("libref", false), "libref");
        for (int i = 0; i < ref.count(); ++i)
            if (const RadKernelInfo* k = ref.at(i); k->op && k->launch && !launch.count(k->op))
                launch[k->op] = k->launch;
        for (const auto& buf : b.bufs) {
            int64_t n = 1;
            for (uint32_t d = 0; d < buf.d.rank; ++d) n *= buf.d.shape[d];
            mem.emplace_back((size_t)rad_dtype_bytes(buf.d.dtype, n), 0);
            mem.back().resize(mem.back().size() + kGuard, kFill);
        }
    }

    /* Bytes past each buffer that no op may write. */
    static constexpr size_t  kGuard = 256;
    static constexpr uint8_t kFill = 0xA5;
    bool guarded(rad_buf h) const {
        const std::vector<uint8_t>& v = mem[h - 1];
        return std::all_of(v.end() - kGuard, v.end(), [](uint8_t c) { return c == kFill; });
    }

    uint8_t* at(rad_buf h) { return mem[h - 1].data(); }

    /* A source tensor as f32, its shape in `shape`. */
    std::vector<float> source(const std::string& name, std::vector<int64_t>* shape) {
        auto widen = [&](uint32_t dt, const uint8_t* p, int64_t n) {
            std::vector<float> v((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                if (dt == RAD_F32) std::memcpy(&v[(size_t)i], p + 4 * i, 4);
                else { uint16_t h; std::memcpy(&h, p + 2 * i, 2); v[(size_t)i] = rad_bf16_to_f32(h); }
            }
            return v;
        };
        if (name == "time_freq") {
            *shape = { 256 };
            std::vector<float> v(256);
            for (int i = 0; i < 128; ++i) {
                const double a = 1000.0 * std::pow(10000.0, -double(i) / 128);
                v[(size_t)i] = (float)std::cos(a);
                v[(size_t)i + 128] = (float)std::sin(a);
            }
            return v;
        }
        if (name == "posi_prompt") {
            *shape = { 512, 4096 };
            return widen(RAD_BF16, prompt.data(), 512 * 4096);
        }
        if (name.rfind("TCDecoder.", 0) == 0) {
            const std::string key = name.substr(10);
            for (const rad::TorchTensor& t : dec.tensors())
                if (t.name == key) {
                    *shape = t.shape;
                    return widen(t.dtype, t.data, (int64_t)t.bytes / (t.dtype == RAD_F32 ? 4 : 2));
                }
            /* A convolution saved without a bias has a zero one. */
            need(key.size() > 5 && key.compare(key.size() - 5, 5, ".bias") == 0, "no tensor " + name);
            for (const rad::TorchTensor& t : dec.tensors())
                if (t.name == key.substr(0, key.size() - 5) + ".weight") {
                    *shape = { t.shape[0] };
                    return std::vector<float>((size_t)t.shape[0], 0.0f);
                }
        }
        const bool in_lq = name.rfind("LQ_proj_in.", 0) == 0;
        const rad::StTensor* t = in_lq ? lq.find(name.substr(11)) : dit.find(name);
        need(t != nullptr, "no tensor " + name);
        *shape = t->shape;
        return widen(t->dtype, t->data, t->numel());
    }

    const uint16_t* weight(rad_weight h) {
        const RecWeight& w = b.weights[h - 1];
        /* One block's weights at a time. */
        if (w.d.group.layer >= 0 && w.d.group.layer < fvsr::kLayers)
            for (auto it = weights.begin(); it != weights.end();) {
                const int l = b.weights[it->first - 1].d.group.layer;
                it = l >= 0 && l < fvsr::kLayers && l != w.d.group.layer ? weights.erase(it) : std::next(it);
            }
        if (auto it = weights.find(h); it != weights.end()) return it->second.data();
        const RecMap* map = nullptr;
        for (const RecMap& m : b.maps) if (m.declared == w.name) map = &m;
        need(map != nullptr, "no map for " + w.name);
        std::vector<float> all;
        for (size_t i = 0; i < map->src.size(); ++i) {
            std::vector<int64_t> shape;
            std::vector<float> v = source(map->src[i], &shape);
            if (map->mode == RAD_MAP_ROWS) {
                const int64_t row = (int64_t)v.size() / shape[0];
                v = std::vector<float>(v.begin() + map->src_index[i] * row,
                                       v.begin() + (map->src_index[i] + map->src_rows[i]) * row);
            }
            all.insert(all.end(), v.begin(), v.end());
        }
        int64_t n = 1;
        for (uint32_t d = 0; d < w.d.rank; ++d) n *= w.d.shape[d];
        need((int64_t)all.size() == n, "a weight of another size: " + w.name);
        std::vector<uint16_t>& out = weights[h];
        out.resize(all.size());
        for (size_t i = 0; i < all.size(); ++i) out[i] = rad_f32_to_bf16(all[i]);
        return out.data();
    }

    /* An operand as issue.cpp makes it: packed strides, then rows and columns narrowed. */
    RadTensor tensor(const RadOperand& o) {
        RadTensor t{};
        uint8_t* base = nullptr;
        if (o.kind == RAD_OPK_NONE) return t;
        if (o.kind == RAD_OPK_RAW) {
            t.dtype = o.dtype;
            t.rank = o.cols > 0 ? 2 : 1;
            t.shape[0] = o.rows;
            t.shape[1] = o.cols;
            const uintptr_t u = (uintptr_t)o.raw;
            if (const rad_buf h = fake_buf_of(o.raw, b.bufs.size()))
                base = at(h) + (u & (((uintptr_t)1 << kFakePtrShift) - 1));
            else
                base = (uint8_t*)o.raw;
        } else if (o.kind == RAD_OPK_BUF) {
            const RecBuf& rb = b.bufs[o.handle - 1];
            t.dtype = rb.d.dtype;
            t.rank = rb.d.rank;
            std::copy_n(rb.d.shape, t.rank, t.shape);
            base = at(o.handle);
        } else {
            need(o.kind == RAD_OPK_WEIGHT, "an operand of another kind");
            const RecWeight& w = b.weights[o.handle - 1];
            t.dtype = w.d.dtype;
            t.rank = w.d.rank;
            std::copy_n(w.d.shape, t.rank, t.shape);
            base = (uint8_t*)weight(o.handle);
        }
        int64_t acc = 1;
        for (int d = (int)t.rank - 1; d >= 0; --d) { t.stride[d] = acc; acc *= t.shape[d]; }
        if (o.kind != RAD_OPK_RAW) {
            if (o.rows > 0) t.shape[0] = o.rows;
            if (o.cols > 0) t.shape[t.rank - 1] = o.cols;
        }
        t.data = base + rad_dtype_bytes(t.dtype, o.offset);
        return t;
    }

    /* The pass's issues in order, the recorded copies before theirs; `tap` sees each issue done. */
    template <class Tap>
    void run(const RadCtx& c, Tap tap) {
        size_t copy = 0;
        for (size_t i = 0; i < c.issues.size(); ++i) {
            for (; copy < c.copy_data.size() && c.copy_data[copy].at == i; ++copy)
                std::memcpy(at(c.copy_data[copy].buf), c.copy_data[copy].data.data(), c.copy_data[copy].data.size());
            const RecIssue& is = c.issues[i];
            const RecOp& op = *b.op_of(is.op);
            std::vector<RadTensor> ts;
            for (const RadOperand& o : is.opd) ts.push_back(tensor(o));
            std::vector<RadParam> ps;
            for (const RecParam& p : op.p) {
                RadParam q{};
                q.key = p.key.c_str();
                q.kind = p.kind == RAD_P_RANGE ? RAD_P_INT : p.kind;
                q.ival = p.kind == RAD_P_RANGE ? is.n : p.ival;
                q.ihi = p.ihi;
                q.sval = p.sval.c_str();
                q.dval = p.dval;
                ps.push_back(q);
            }
            RadArgs a{};
            a.t = ts.data();
            a.n_t = (int)ts.size();
            a.p = ps.data();
            a.n_p = (int)ps.size();
            a.world_size = 1;
            a.kv_used_max_h = -1;
            need(launch.count(op.op) != 0, "libref has no " + op.op);
            const int rc = launch[op.op](&a, nullptr);
            need(rc == RAD_OK, "issue " + std::to_string(i) + " (" + op.op + "): " + rad_strerror(rc));
            for (rad_buf h = 1; h <= (rad_buf)b.bufs.size(); ++h)
                if (!guarded(h))
                    need(false, "issue " + std::to_string(i) + " (" + op.op + ") wrote past " + b.bufs[h - 1].name);
            tap(is);
        }
    }
};

std::unique_ptr<RadCtx> record(Fixture& f, const RadBatch& batch) {
    auto c = std::make_unique<RadCtx>();
    c->b = &f.b;
    c->batch = &batch;
    c->capture_copies = true;
    fvsr::step(c.get(), &batch);
    need(c->step_fail.empty(), c->step_fail);
    return c;
}

}  /* namespace */

TEST(flashvsr_one_window_matches_the_reference_on_libref) {
    const char* weights = std::getenv("RAD_TEST_FLASHVSR");
    const char* fixture = std::getenv("RAD_TEST_FLASHVSR_FIXTURE");
    if (!weights || !*weights || !fixture || !*fixture)
        SKIP("RAD_TEST_FLASHVSR and RAD_TEST_FLASHVSR_FIXTURE name no release and fixture");
    const std::string fx(fixture);
    constexpr int64_t kSideFx = 128, kClip = 9, kPx = kSideFx * kSideFx, kTok = 256, kD = 1536;
    Fixture f("128");
    Executor x(f.b, weights, slurp(fx + "/prompt.bf16"));
    auto& m = fvsr::g_model[0];
    auto bf = [](const uint8_t* p, int64_t i) { uint16_t h; std::memcpy(&h, p + 2 * i, 2); return (double)rad_bf16_to_f32(h); };
    auto report = [](const char* what, const Diff& d) {
        fprintf(stderr, "    %-14s MAE %.3g max %.3g rel_l2 %.3g\n", what, d.mae, d.max, d.rel);
    };

    /* Window 0 stages clip frames -5 .. 16, clamped. */
    const std::vector<uint8_t> input = slurp(fx + "/input.rgb");
    REQUIRE_EQ((int64_t)input.size(), kClip * kPx * 3);
    std::vector<float> pixels(22 * kPx * 3);
    for (int64_t s = 0; s < 22; ++s) {
        const int64_t frame = std::clamp<int64_t>(s - 5, 0, kClip - 1);
        for (int64_t i = 0; i < kPx * 3; ++i) pixels[(size_t)(s * kPx * 3 + i)] = input[(size_t)(frame * kPx * 3 + i)];
    }
    uint32_t seed[2] = { 0, 0 };
    RadVideoGenBatch v{};
    v.enc_pixels = pixels.data();
    v.enc_width = v.enc_height = (int32_t)kSideFx;
    v.seed = seed;
    RadBatch batch{};
    batch.vgen_b = &v;
    batch.gen = RAD_GEN_PASS_VENCODE;
    x.run(*record(f, batch), [](const RecIssue&) {});
    /* The reference's noise, (c, t, y, x), in place of the plugin's draw. */
    const std::vector<uint8_t> noise = slurp(fx + "/noise.bf16");
    REQUIRE_EQ(noise.size(), (size_t)(16 * 4 * 16 * 16 * 2));
    uint16_t* lat = (uint16_t*)x.at(m.b_lat);
    for (int64_t c = 0; c < 16; ++c)
        for (int64_t r = 0; r < 4 * 16 * 16; ++r) std::memcpy(&lat[r * 16 + c], &noise[(size_t)(2 * (c * 1024 + r))], 2);

    batch.gen = RAD_GEN_PASS_VSTEP;
    const fvsr::Size s = fvsr::size_of(kSideFx, kSideFx, false);
    const fvsr::Tables t = fvsr::tables_of(s);
    /* Window order's token n is raster token perm[n]. */
    std::vector<int32_t> perm(m.host + t.perm, m.host + t.perm + kTok);
    auto trace = [&](const std::string& file) {
        std::vector<uint8_t> v = slurp(fx + "/" + file);
        need(v.size() == (size_t)(kTok * kD * 2), file);
        return v;
    };
    auto against_raster = [&](const char* what, const std::string& file) {
        const std::vector<uint8_t> want = trace(file);
        const uint8_t* got = x.at(m.b_x);
        const Diff d = diff(kTok * kD, [&](int64_t i) { return bf(got, (i / kD) * kD + i % kD); },
                            [&](int64_t i) { return bf(want.data(), perm[(size_t)(i / kD)] * kD + i % kD); });
        report(what, d);
        return d;
    };
    Diff last{};
    int layer = 0;
    auto den = record(f, batch);
    x.run(*den, [&](const RecIssue& is) {
        if (is.op == m.op_order) CHECK(against_raster("conditioned", "conditioned.bf16").rel < 0.005);
        if (layer < fvsr::kLayers && is.op == m.layer[layer].op_mod) {
            const std::vector<uint8_t> in = trace(layer ? "blocks." + std::to_string(layer - 1) + ".bf16"
                                                        : std::string("conditioned.bf16"));
            for (int64_t n = 0; n < kTok; ++n)
                std::memcpy(x.at(m.b_x) + 2 * n * kD, in.data() + 2 * perm[(size_t)n] * kD, 2 * kD);
        }
        if (layer < fvsr::kLayers && is.op == m.layer[layer].op_g2) {
            const std::string name = "blocks." + std::to_string(layer);
            last = against_raster(name.c_str(), name + ".bf16");
            CHECK(last.rel < 0.005);
            ++layer;
        }
    });
    for (int k = 0; k < 4; ++k) {
        const std::vector<uint8_t> want = slurp(fx + "/lq." + std::to_string(k) + ".bf16");
        const uint8_t* got = x.at(m.b_cond) + 2 * k * 64 * kD;
        const Diff d = diff(64 * kD, [&](int64_t i) { return bf(got, i); }, [&](int64_t i) { return bf(want.data(), i); });
        report(("lq." + std::to_string(k)).c_str(), d);
        CHECK(d.rel < 0.005);
    }
    const std::vector<uint8_t> want_lat = slurp(fx + "/latent.bf16");
    const Diff dl = diff(16 * 1024, [&](int64_t i) { return bf((const uint8_t*)lat, (i % 1024) * 16 + i / 1024); },
                         [&](int64_t i) { return bf(want_lat.data(), i); });
    report("latent", dl);
    CHECK(dl.rel < 0.02);

    /* The reference's latent, (c, t, y, x), into the decoder. */
    for (int64_t c = 0; c < 16; ++c)
        for (int64_t r = 0; r < 4 * 16 * 16; ++r) std::memcpy(&lat[r * 16 + c], &want_lat[(size_t)(2 * (c * 1024 + r))], 2);
    batch.gen = RAD_GEN_PASS_VDECODE;
    x.run(*record(f, batch), [](const RecIssue&) {});
    /* Output frame j is clip frame j - 3. */
    const std::vector<uint8_t> want_rgb = slurp(fx + "/reference.rgb");
    const uint8_t* got_rgb = x.at(m.b_clip) + 3 * kPx * 3;
    const Diff dr = diff(kClip * kPx * 3, [&](int64_t i) { return (double)got_rgb[i]; },
                         [&](int64_t i) { return (double)want_rgb[(size_t)i]; });
    report("frames", dr);
    CHECK(dr.mae < 1.0);
}

RAD_TEST_MAIN()
