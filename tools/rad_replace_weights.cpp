/* rad_replace_weights.cpp -- --replace-weights for rad-convert: a component checkpoint's weights
 * replace a base container's entries of the same name (quantised by the recipe), and everything
 * else the base holds (weights, metadata, profiles, vocabulary) is copied unchanged. */
#include "iface.h"
#include "format/checkpoint.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "plugin/registry.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>

namespace rad {
namespace {
std::string meta_value(const RadFile& f, const RadFileKV& kv) {
    if (kv.type == RAD_P_INT) return std::to_string(kv.v.i);
    if (kv.type == RAD_KV_F64) return fmt("%.17g", kv.v.f);
    return f.str(kv.v.s);
}

struct PendingOutput {
    std::string dir, path;
    ~PendingOutput() {
        if (dir.empty()) return;
        ::unlink(path.c_str());
        ::unlink((path + ".blob.tmp").c_str());
        ::rmdir(dir.c_str());
    }
    int begin(const std::string& out) {
        std::string pattern = out + ".tmp-XXXXXX";
        if (!::mkdtemp(pattern.data())) {
            RAD_ERR("%s: cannot stage output: %s", out.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        dir = std::move(pattern);
        path = dir + "/model.rad";
        return RAD_OK;
    }
};
int copy_vocab(RadWriter& writer, const RadFile& base, bool aux, const char* tag = "--add-vision") {
    const VocabSection section = aux ? base.aux_vocab() : base.vocab();
    if (!section) return RAD_OK;
    if (section.h->flags & ~uint64_t(RAD_VOCAB_IGNORE_MERGES)) {
        RAD_ERR("%s: the container's %svocabulary carries flags 0x%llx this tool "
                "does not copy", tag, aux ? "auxiliary " : "", (unsigned long long)section.h->flags);
        return RAD_E_UNSUPPORTED;
    }
    VocabBuild vocab;
    RAD_TRY(vocab_deserialize(base.base(), base.size(), section.h, vocab));
    struct Sink : StringSink {
        RadWriter& writer;
        explicit Sink(RadWriter& w) : writer(w) {}
        rad_stroff intern(std::string_view s) override { return writer.intern_string(s); }
    } sink(writer);
    std::vector<uint8_t> blob;
    RAD_TRY(vocab_serialize(vocab, sink, 0, blob));
    return aux ? writer.set_aux_vocab_section(blob.data(), blob.size())
               : writer.set_vocab_section(blob.data(), blob.size());
}
}  // namespace

int rad_replace_weights(const std::string& base_path, const std::string& input,
                         const std::string& config_dir, const std::string& recipe_file,
                         const std::string& out, const std::string& home,
                         const std::vector<std::string>& hierarchy, bool plan_only) {
    struct stat st{};
    if (::lstat(out.c_str(), &st) == 0 || errno != ENOENT) {
        RAD_ERR("%s: --replace-weights requires a new output path", out.c_str());
        return RAD_E_INVAL;
    }
    RadFile base;
    RAD_TRY(base.open(base_path.c_str()));
    const RadFileHeader& h = base.header();
    if (!base.vocab()) {
        RAD_ERR("--replace-weights requires a container with its vocabulary");
        return RAD_E_UNSUPPORTED;
    }
    MetaOwn meta;
    meta.arch = base.str(h.arch_id);
    meta.name = base.str(h.model_name);
    meta.quant = base.str(h.quant);
    base.get_i("n_layers", &meta.m.n_layers);
    base.get_i("n_embd", &meta.m.n_embd);
    base.get_i("n_head", &meta.m.n_head);
    base.get_i("n_head_kv", &meta.m.n_head_kv);
    base.get_i("head_dim", &meta.m.head_dim);
    base.get_i("n_ff", &meta.m.n_ff);
    base.get_i("n_vocab", &meta.m.n_vocab);
    base.get_i("n_expert", &meta.m.n_expert);
    base.get_i("n_ctx_train", &meta.m.n_ctx_train);
    base.get_i("n_expert_used", &meta.m.n_expert_used);
    base.get_i("n_expert_shared", &meta.m.n_expert_shared);
    double fval = 0;
    if (base.get_f("rms_eps", &fval)) meta.m.rms_eps = (float)fval;
    if (base.get_f("rope_theta", &fval)) meta.m.rope_theta = (float)fval;
    for (int64_t i = 0; i < base.meta_count(); ++i) {
        const RadFileKV& kv = base.meta_at(i);
        const char* key = base.str(kv.key);
        if (kv.type != RAD_P_STR && kv.type != RAD_P_INT && kv.type != RAD_KV_F64) {
            RAD_ERR("--replace-weights: cannot preserve the unknown metadata type of '%s'", key);
            return RAD_E_FORMAT;
        }
        meta.kv(key, meta_value(base, kv));
    }
    meta.finish();

    Checkpoint ck;
    if (!config_dir.empty()) ck.set_meta_dir(config_dir);
    RAD_TRY(ck.open_weights(input));
    LoadedPlugins plugins;
    RAD_TRY(rad_tools_load_plugins(home, hierarchy, meta.arch, meta.quant, &plugins));
    Registry& reg = rad_tools_registry();
    Recipe recipe;
    std::string why;
    if (!recipe_file.empty()) {
        std::ifstream rf(recipe_file);
        if (!rf) {
            RAD_ERR("--replace-weights: cannot read recipe '%s'", recipe_file.c_str());
            return RAD_E_IO;
        }
        std::ostringstream ss;
        ss << rf.rdbuf();
        if (recipe.add_text(ss.str(), recipe_file, &why) < 0) {
            RAD_ERR("--replace-weights: %s", why.c_str());
            return RAD_E_FORMAT;
        }
    }
    std::deque<CompiledRule> compiled;
    std::map<const RecipeRule*, const CompiledRule*> by_rule;
    for (const RecipeRule& r : recipe.rules()) {
        if (r.quantizer == kImportRule || is_rank_pattern(r.pattern)) continue;
        compiled.emplace_back();
        if (compiled.back().build(r, reg, &why) < 0) {
            RAD_ERR("--replace-weights: %s", why.c_str());
            return RAD_E_INVAL;
        }
        by_rule[&r] = &compiled.back();
    }
    RadArchProbe probe{};
    RAD_TRY(rad_tools_probe(plugins, meta.m, &probe));
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.max_tok = std::max<int64_t>(probe.gen_rows, 2048);
    ctx.max_seqs = 1;
    ctx.max_ctx = meta.m.n_ctx_train > 0 ? meta.m.n_ctx_train : 32768;
    ctx.max_spec = probe.draft_depth > 0 ? probe.draft_depth : 0;
    if (probe.enc_merge > 0) ctx.max_enc_patches = 16384 - 16384 % probe.enc_merge;
    ctx.scope = "";

    struct Replacement {
        CkptWeight cw;
        RadEncoding enc{};
        const CompiledRule* rule = nullptr;
        int32_t layer = -1, expert = -1, slot = 0;
    };
    const auto stored = rad_container_sources(base);
    std::map<std::string, Replacement> replacements;
    auto provide = [&](const std::string& name, const Program& p, WeightSource* ws) -> int {
        auto it = replacements.find(name);
        if (it == replacements.end()) {
            /* Only an entry the recipe selects is replaced. Unmatched entries stay at the base
             * container's encoding, even when the input happens to carry a tensor for them. */
            if (!recipe.match(name)) return stored(name, p, ws);
            Replacement replacement;
            std::string error;
            const int rc = ckpt_resolve(ck, p, name, true, &replacement.cw, &error);
            if (rc == RAD_E_NOTFOUND || rc == RAD_E_UNSUPPORTED) return stored(name, p, ws);
            if (rc < 0) {
                RAD_ERR("--replace-weights: %s: %s", name.c_str(), error.c_str());
                return rc;
            }
            const RecipeRule* rr = recipe.match(name);
            auto rule = rr ? by_rule.find(rr) : by_rule.end();
            if (rule != by_rule.end()) {
                replacement.rule = rule->second;
                RadQuantWeight qw{};
                qw.name = name.c_str();
                qw.rank = replacement.cw.rank;
                std::copy_n(replacement.cw.shape, RAD_MAX_RANK, qw.shape);
                qw.rows = replacement.cw.rows;
                qw.cols = replacement.cw.cols;
                const int qrc = replacement.rule->q->encoding(replacement.rule->params.data(),
                                                             (int)replacement.rule->params.size(), &qw,
                                                             &replacement.enc);
                if (qrc == RAD_E_UNSUPPORTED && replacement.cw.trivial) {
                    replacement.rule = nullptr;
                    replacement.enc = replacement.cw.enc;
                } else if (qrc != RAD_OK) {
                    RAD_ERR("--replace-weights: %s: %s", name.c_str(), rad_strerror(qrc));
                    return qrc;
                }
            } else {
                replacement.enc = replacement.cw.enc;
            }
            it = replacements.emplace(name, std::move(replacement)).first;
        }
        ws->enc = it->second.enc;
        ws->rank = it->second.cw.rank;
        std::copy_n(it->second.cw.shape, RAD_MAX_RANK, ws->shape);
        return RAD_OK;
    };
    Program prog;
    RAD_TRY(rad_tools_declare(plugins, meta.m, ctx, &prog, {}, nullptr, provide, false));
    struct Job {
        RadWriter::Weight weight;
        const RadFileEntry* base = nullptr;
        Replacement* replacement = nullptr;
        int64_t index = -1;
    };
    std::vector<Job> jobs;
    std::map<std::string, const RadFileEntry*> base_entries;
    for (int64_t i = 0; i < base.entry_count(); ++i)
        base_entries.emplace(base.str(base.entry(i).name), &base.entry(i));
    std::set<std::string> replaced;
    for (size_t i = 1; i < prog.weights.size(); ++i) {
        const WeightInfo& w = prog.weights[i];
        auto it = replacements.find(w.source);
        if (it == replacements.end()) continue;
        Replacement& replacement = it->second;
        if (!w.enc_known || !rad_enc_equal(&w.enc, &replacement.enc)) {
            RAD_ERR("--replace-weights: '%s' was declared over an encoding of '%s' other than the "
                    "one planned for it", w.name.c_str(), w.source.c_str());
            return RAD_E_SHAPE;
        }
        const auto& g = w.decl.group;
        (void)g;
        auto base_entry = base_entries.find(w.name);
        if (base_entry == base_entries.end()) {
            base_entry = base_entries.find(w.source);
            if (base_entry == base_entries.end()) {
                RAD_ERR("--replace-weights: '%s' is not an entry of the base container", w.name.c_str());
                return RAD_E_NOTFOUND;
            }
        }
        const std::string& entry_name = base_entry->first;
        if (replaced.count(entry_name)) continue;
        std::string quantizer, options;
        if (replacement.rule) {
            quantizer = replacement.rule->rule->quantizer;
            options = replacement.rule->rule->options_text();
        }
        RadWriter::Weight nw{entry_name, quantizer, options, replacement.enc, replacement.cw.rank};
        std::copy_n(replacement.cw.shape, RAD_MAX_RANK, nw.shape);
        nw.layer = base_entry->second->layer;
        nw.expert = base_entry->second->expert;
        nw.slot = base_entry->second->slot;
        jobs.push_back({std::move(nw), nullptr, &replacement, -1});
        replaced.insert(entry_name);
    }
    if (replaced.empty()) {
        RAD_ERR("--replace-weights: no declared weight of %s is present in %s", base_path.c_str(),
                input.c_str());
        return RAD_E_NOTFOUND;
    }
    for (const auto& [name, entry] : base_entries) {
        if (replaced.count(name)) continue;
        RadWriter::Weight nw{name, base.str(entry->quantizer), base.str(entry->options),
                             base.encoding(*entry), entry->rank};
        std::copy_n(entry->shape, RAD_MAX_RANK, nw.shape);
        nw.layer = entry->layer; nw.expert = entry->expert; nw.slot = entry->slot;
        jobs.push_back({std::move(nw), entry, nullptr, -1});
    }
    RAD_INFO("--replace-weights: replacing %zu weight(s) from %s; copying %lld base weight(s)",
             replaced.size(), input.c_str(), (long long)(jobs.size() - replaced.size()));
    if (plan_only) return RAD_OK;

    PendingOutput pending;
    RAD_TRY(pending.begin(out));
    RadWriter writer;
    RAD_TRY(writer.begin(pending.path.c_str()));
    writer.set_arch(meta.arch);
    writer.set_model_name(meta.name);
    writer.set_quant(meta.quant);
    writer.set_recipe(recipe_file.empty() ? base.str(h.recipe) : recipe.text());
    writer.set_created_by(fmt("--replace-weights from %s; base %s", input.c_str(), base_path.c_str()));
    for (int64_t i = 0; i < base.meta_count(); ++i) {
        const RadFileKV& kv = base.meta_at(i);
        const char* key = base.str(kv.key);
        if (kv.type == RAD_P_INT) writer.meta_i(key, kv.v.i);
        else if (kv.type == RAD_KV_F64) writer.meta_f(key, kv.v.f);
        else writer.meta_s(key, base.str(kv.v.s));
    }
    for (int64_t i = 0; i < base.profile_count(); ++i) {
        const RadFileProfile& p = base.profile()[i];
        writer.add_profile(p.layer, p.expert, p.share);
    }
    RAD_TRY(copy_vocab(writer, base, false, "--replace-weights"));
    RAD_TRY(copy_vocab(writer, base, true, "--replace-weights"));
    for (Job& job : jobs) {
        job.index = writer.add_weight(job.weight);
        if (job.index < 0) return (int)job.index;
    }
    RAD_TRY(writer.seal());
    constexpr int64_t chunk = 4 << 20;
    std::vector<uint8_t> buf((size_t)chunk);
    for (Job& job : jobs) {
        if (job.base) {
            for (uint32_t k = 0; k < job.base->n_planes; ++k) {
                const RadFilePlane& plane = base.plane(*job.base, (int)k);
                if (writer.plane_bytes(job.index, (int)k) != (int64_t)plane.bytes) return RAD_E_FORMAT;
                for (int64_t off = 0; off < (int64_t)plane.bytes; off += chunk) {
                    const int64_t n = std::min(chunk, (int64_t)plane.bytes - off);
                    RAD_TRY(base.read_at(buf.data(), n, plane.offset + off));
                    RAD_TRY(writer.write_plane(job.index, (int)k, off, buf.data(), n));
                }
                base.drop_range(plane.offset, plane.bytes);
            }
        } else {
            Replacement& replacement = *job.replacement;
            if (!replacement.rule) {
                for (int k = 0; k < replacement.enc.n_planes; ++k) {
                    int64_t pr = 0, pc = 0;
                    rad_enc_plane_dims(&replacement.enc.plane[k], replacement.cw.rows,
                                       replacement.cw.cols, &pr, &pc);
                    const int64_t rb = rad_enc_row_bytes(replacement.enc.plane[k].dtype, pc);
                    const int64_t step = std::max<int64_t>(1, chunk / std::max<int64_t>(rb, 1));
                    for (int64_t r0 = 0; r0 < pr; r0 += step) {
                        const int64_t nr = std::min(step, pr - r0);
                        buf.resize((size_t)std::max(chunk, nr * rb));
                        RAD_TRY(ckpt_plane_rows(replacement.cw, k, r0, nr, buf.data(), &why));
                        RAD_TRY(writer.write_plane(job.index, k, r0 * rb, buf.data(), nr * rb));
                    }
                }
            } else {
                RadQuantWeight qw{};
                qw.name = job.weight.name.c_str();
                qw.rank = replacement.cw.rank;
                std::copy_n(replacement.cw.shape, RAD_MAX_RANK, qw.shape);
                qw.rows = replacement.cw.rows;
                qw.cols = replacement.cw.cols;
                qw.layer = replacement.layer;
                qw.expert = replacement.expert;
                QuantIo io;
                io.read = [&](int64_t r0, int64_t n, float* out_f, std::string* w1) {
                    return ckpt_rows_f32(replacement.cw, r0, n, out_f, w1);
                };
                io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
                    return writer.write_plane(job.index, k, off, data, bytes);
                };
                const int status = quantise_weight(*replacement.rule->q, replacement.rule->params.data(),
                                                   (int)replacement.rule->params.size(), qw, replacement.enc,
                                                   kQuantBandBytes, io, &why);
                if (status != RAD_OK) {
                    RAD_ERR("--replace-weights: '%s': %s", job.weight.name.c_str(), why.c_str());
                    return status;
                }
            }
        }
    }
    RAD_TRY(writer.finish());
    if (::link(pending.path.c_str(), out.c_str()) != 0) {
        RAD_ERR("%s: cannot publish a new container: %s", out.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    RAD_INFO("--replace-weights: wrote %s", out.c_str());
    return RAD_OK;
}
}  /* namespace rad */
