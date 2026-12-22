/* RadFile over a manifest (radfile.h): the image of a container that mixes weights of several. */
#include "radfile.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unordered_map>

namespace rad {

namespace {

/* A manifest's relative path is taken from the manifest's own directory. */
std::string manifest_path(const std::string& manifest, const std::string& p) {
    if (p.empty() || p[0] == '/') return p;
    const size_t s = manifest.rfind('/');
    return s == std::string::npos ? p : manifest.substr(0, s + 1) + p;
}

uint64_t up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

/* A soft descriptor limit below `need` goes up to the hard one, at most 65536. */
void raise_nofile(size_t need) {
    struct rlimit r;
    if (getrlimit(RLIMIT_NOFILE, &r) != 0 || r.rlim_cur >= need) return;
    const rlim_t want = std::min<rlim_t>(r.rlim_max, 65536);
    if (want > r.rlim_cur) { r.rlim_cur = want; setrlimit(RLIMIT_NOFILE, &r); }
}

}  /* namespace */

bool rad_is_manifest(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char buf[1 << 16];                  /* the `base` line comes first, after any comments */
    const size_t n = std::fread(buf, 1, sizeof buf, f);
    std::fclose(f);
    for (size_t p = 0; p < n; ) {
        size_t e = p;
        while (e < n && buf[e] != '\n') ++e;
        if (e == p || buf[p] == '#') { p = e + 1; continue; }
        return e - p >= 5 && std::memcmp(buf + p, "base ", 5) == 0;
    }
    return false;
}

/* The image: the base's bytes up to its data, then a new string blob, directory, planes and
 * encodings, then the data section from a pool boundary with each weight at the next
 * RAD_ALIGN_UNIT. The data is not copied: each weight's pages are a mapping of its file. */
int RadFile::open_manifest(const char* path) {
    close();
    path_ = path;
    std::ifstream in(path);
    if (!in) { RAD_ERR("%s: %s", path, std::strerror(errno)); return RAD_E_IO; }
    auto fail = [&](int rc) { close(); return rc; };

    std::string base_path, line;
    std::map<std::string, std::string> mix, add;
    std::map<std::string, int> drop;
    for (int ln = 1; std::getline(in, line); ++ln) {
        std::istringstream ls(line);
        std::vector<std::string> t;
        for (std::string w; ls >> w; ) t.push_back(std::move(w));
        if (t.empty() || t[0][0] == '#') continue;
        if (t.size() == 2 && t[0] == "base" && base_path.empty()) base_path = t[1];
        else if (t.size() == 3 && t[0] == "add") add[t[1]] = t[2];
        else if (t.size() == 2 && t[0] == "drop") drop[t[1]] = 1;
        else if (t.size() == 2 && t[0] != "base") mix[t[0]] = t[1];
        else {
            RAD_ERR("%s:%d: not a manifest line: '%s'", path, ln, line.c_str());
            return fail(RAD_E_FORMAT);
        }
    }
    if (base_path.empty()) { RAD_ERR("%s: a manifest starts with `base PATH`", path); return fail(RAD_E_FORMAT); }

    /* Each source stays open, and a loader opens it again in every load thread: 8 descriptors a
     * source covers both, so a mix over many files needs more than the usual soft limit. */
    std::set<std::string> files{ manifest_path(path, base_path) };
    for (auto& kv : mix) files.insert(manifest_path(path, kv.second));
    for (auto& kv : add) files.insert(manifest_path(path, kv.second));
    raise_nofile(files.size() * 8 + 256);

    /* src_[0] is the base; each file is opened once, validated as any container. */
    std::map<std::string, size_t> src_of;
    auto source = [&](const std::string& raw, size_t* idx) -> int {
        const std::string p = manifest_path(path, raw);
        auto it = src_of.find(p);
        if (it != src_of.end()) { *idx = it->second; return RAD_OK; }
        if (rad_is_manifest(p.c_str())) {
            RAD_ERR("%s: %s is a manifest; a manifest names containers", path, p.c_str());
            return RAD_E_FORMAT;
        }
        auto r = std::make_unique<RadFile>();
        const int rc = r->open(p.c_str());
        if (rc < 0) return rc;
        *idx = src_.size(); src_of[p] = *idx; src_.push_back(std::move(r));
        return RAD_OK;
    };
    size_t b0 = 0;
    if (int rc = source(base_path, &b0)) return fail(rc);
    const RadFile& B = *src_[0];
    const RadFileHeader& bh = B.header();
    /* The head is the base's bytes below data_off; a table past them (a container extended in
     * place) would be lost. */
    for (uint64_t off : { bh.meta_off, bh.vocab_off, bh.prof_off, bh.aux_vocab_off })
        if (off >= bh.data_off) {
            RAD_ERR("%s: the base %s has tables after its data (extended in place); convert it again",
                    path, B.path());
            return fail(RAD_E_UNSUPPORTED);
        }

    for (auto& kv : mix)
        if (!B.find(kv.first)) { RAD_ERR("%s: base has no weight %s", path, kv.first.c_str()); return fail(RAD_E_NOTFOUND); }
    for (auto& kv : add)
        if (B.find(kv.first) || mix.count(kv.first)) { RAD_ERR("%s: add: base already has %s", path, kv.first.c_str()); return fail(RAD_E_INVAL); }
    for (auto& kv : drop) {
        if (!B.find(kv.first)) { RAD_ERR("%s: drop: base has no weight %s", path, kv.first.c_str()); return fail(RAD_E_NOTFOUND); }
        if (mix.count(kv.first)) { RAD_ERR("%s: drop: %s is also replaced", path, kv.first.c_str()); return fail(RAD_E_INVAL); }
    }

    /* The base's entries keep their string offsets; a string a donor brings is appended once. */
    std::string strs(B.str(0), bh.str_bytes);
    std::unordered_map<std::string, rad_stroff> appended;
    auto intern = [&](const char* s) -> rad_stroff {
        if (!*s) return 0;
        const auto [it, fresh] = appended.try_emplace(s, (rad_stroff)strs.size());
        if (fresh) { strs += s; strs += '\0'; }
        return it->second;
    };
    std::vector<RadEncoding> encs;
    for (int64_t i = 0; i < (int64_t)bh.enc_count; ++i) encs.push_back(B.encoding_at(i));
    auto enc_of = [&](const RadEncoding& e) -> uint32_t {
        for (size_t i = 0; i < encs.size(); ++i)
            if (!std::memcmp(&encs[i], &e, sizeof e)) return (uint32_t)i;
        encs.push_back(e);
        return (uint32_t)encs.size() - 1;
    };

    /* The directory: each entry from its file; the offsets are assigned below. */
    struct Pick { const RadFileEntry* e; size_t si; };
    std::vector<Pick> picks;
    std::vector<RadFileEntry> dir;
    std::vector<RadFilePlane> planes;
    auto place = [&](size_t si, const RadFileEntry* e, rad_stroff name) {
        const RadFile& s = *src_[si];
        RadFileEntry d = *e;
        d.name = name;
        if (si != 0) {
            d.quantizer = intern(s.str(e->quantizer));
            d.options = intern(s.str(e->options));
            d.enc = enc_of(s.encoding(*e));
        }
        d.plane_first = planes.size();
        for (uint32_t p = 0; p < e->n_planes; ++p) planes.push_back(s.plane(*e, (int)p));
        dir.push_back(d);
        picks.push_back({ e, si });
    };
    auto layer_of = [](const std::string& n) {          /* "blk.N." or "" */
        if (n.compare(0, 4, "blk.")) return std::string();
        const size_t p = n.find('.', 4);
        return p == std::string::npos ? std::string() : n.substr(0, p + 1);
    };
    /* An added weight goes after the last kept base weight of its layer, else at the end. */
    std::map<uint64_t, std::vector<std::string>> after;
    std::vector<std::string> at_end;
    for (auto& kv : add) {
        const std::string ly = layer_of(kv.first);
        int64_t last = -1;
        for (uint64_t i = 0; i < bh.dir_count && !ly.empty(); ++i) {
            const std::string n = B.str(B.entry((int64_t)i).name);
            if (!drop.count(n) && layer_of(n) == ly) last = (int64_t)i;
        }
        if (last >= 0) after[(uint64_t)last].push_back(kv.first); else at_end.push_back(kv.first);
    }
    auto place_added = [&](const std::string& name) -> int {
        size_t si = 0;
        if (int rc = source(add[name], &si)) return rc;
        const RadFileEntry* e = src_[si]->find(name);
        if (!e) { RAD_ERR("%s: add: %s has no weight %s", path, add[name].c_str(), name.c_str()); return RAD_E_NOTFOUND; }
        place(si, e, intern(name.c_str()));
        return RAD_OK;
    };
    for (uint64_t i = 0; i < bh.dir_count; ++i) {
        const RadFileEntry& be = B.entry((int64_t)i);
        const std::string name = B.str(be.name);
        if (!drop.count(name)) {
            size_t si = 0;
            const RadFileEntry* e = &be;
            const auto m = mix.find(name);
            if (m != mix.end()) {
                if (int rc = source(m->second, &si)) return fail(rc);
                e = src_[si]->find(name);
                if (!e) { RAD_ERR("%s: %s has no weight %s", path, m->second.c_str(), name.c_str()); return fail(RAD_E_NOTFOUND); }
                if (e->rank != be.rank || std::memcmp(e->shape, be.shape, sizeof be.shape)) {
                    RAD_ERR("%s: %s: shape differs in %s", path, name.c_str(), m->second.c_str());
                    return fail(RAD_E_FORMAT);
                }
            }
            place(si, e, be.name);
        }
        const auto a = after.find(i);
        if (a != after.end())
            for (auto& n : a->second)
                if (int rc = place_added(n)) return fail(rc);
    }
    for (auto& n : at_end)
        if (int rc = place_added(n)) return fail(rc);

    /* The layout: the base's head, the new tables, then the data. */
    const uint64_t pre = bh.data_off;
    uint64_t o = up(pre, 256);
    RadFileHeader h = bh;
    h.str_off = o;   h.str_bytes = strs.size();     o = up(o + strs.size(), 256);
    h.dir_off = o;   h.dir_count = dir.size();      o = up(o + dir.size() * sizeof(RadFileEntry), 256);
    h.plane_off = o; h.plane_count = planes.size(); o = up(o + planes.size() * sizeof(RadFilePlane), 256);
    h.enc_off = o;   h.enc_count = encs.size();     o = up(o + encs.size() * sizeof(RadEncoding), 256);
    h.data_off = up(o, RAD_ALIGN_POOL);
    uint64_t cur = h.data_off;
    for (size_t i = 0; i < dir.size(); ++i) {
        RadFileEntry& d = dir[i];
        const RadFileEntry* e = picks[i].e;
        if (e->offset % RAD_ALIGN_UNIT) {
            RAD_ERR("%s: a weight's data is not page-aligned in %s", path, src_[picks[i].si]->path());
            return fail(RAD_E_FORMAT);
        }
        cur = up(cur, RAD_ALIGN_UNIT);
        for (uint32_t p = 0; p < d.n_planes; ++p)
            planes[d.plane_first + p].offset = cur + (planes[d.plane_first + p].offset - e->offset);
        d.offset = cur;
        cur += d.bytes;
    }
    h.data_bytes = up(cur, RAD_ALIGN_UNIT) - h.data_off;
    h.file_bytes = h.data_off + h.data_bytes;

    /* Reserve the image, fill the head, map each weight over its place. */
    void* m = ::mmap(nullptr, (size_t)h.file_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        RAD_ERR("%s: mmap of the %llu-byte image: %s", path, (unsigned long long)h.file_bytes, std::strerror(errno));
        return fail(RAD_E_IO);
    }
    base_ = (uint8_t*)m; size_ = (int64_t)h.file_bytes; head_bytes_ = (int64_t)h.data_off;
    if (::mmap(base_, (size_t)h.data_off, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) {
        RAD_ERR("%s: mmap of the image head: %s", path, std::strerror(errno));
        return fail(RAD_E_IO);
    }
    std::memcpy(base_, B.base_, (size_t)pre);
    std::memcpy(base_ + h.str_off, strs.data(), strs.size());
    std::memcpy(base_ + h.dir_off, dir.data(), dir.size() * sizeof(RadFileEntry));
    std::memcpy(base_ + h.plane_off, planes.data(), planes.size() * sizeof(RadFilePlane));
    std::memcpy(base_ + h.enc_off, encs.data(), encs.size() * sizeof(RadEncoding));
    std::memcpy(base_, &h, sizeof h);
    ::mprotect(base_, (size_t)h.data_off, PROT_READ);

    for (size_t i = 0; i < dir.size(); ++i)
        pieces_.push_back({ dir[i].offset, up(dir[i].bytes, RAD_ALIGN_UNIT), picks[i].e->offset, (uint32_t)picks[i].si });
    for (const Piece& p : pieces_) {
        const RadFile& s = *src_[p.src];
        const uint64_t ssz = (uint64_t)s.size();
        /* The file's pages up to its end (a page past it cannot be mapped); the rest is zero. */
        const uint64_t fl = p.src_off < ssz ? std::min<uint64_t>(p.len, up(ssz - p.src_off, RAD_ALIGN_UNIT)) : 0;
        if (fl && ::mmap(base_ + p.v0, (size_t)fl, PROT_READ, MAP_PRIVATE | MAP_FIXED, s.fd_, (off_t)p.src_off) == MAP_FAILED) {
            RAD_ERR("%s: mmap of %s at %llu: %s", path, s.path(), (unsigned long long)p.src_off, std::strerror(errno));
            return fail(RAD_E_IO);
        }
        if (p.len > fl && ::mmap(base_ + p.v0 + fl, (size_t)(p.len - fl), PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) {
            RAD_ERR("%s: zero pages of the image: %s", path, std::strerror(errno));
            return fail(RAD_E_IO);
        }
    }

    int s = validate();
    if (s < 0) return fail(s);
    s = index_all();
    if (s < 0) return fail(s);
    return RAD_OK;
}

const RadFile::Piece* RadFile::piece_at(int64_t off) const {
    auto it = std::upper_bound(pieces_.begin(), pieces_.end(), (uint64_t)off,
                               [](uint64_t x, const Piece& p) { return x < p.v0; });
    if (it == pieces_.begin()) return nullptr;
    --it;
    return (uint64_t)off < it->v0 + it->len ? &*it : nullptr;
}

RadFile::Span RadFile::locate(int64_t off) const {
    const Piece* pc = is_virtual() ? piece_at(off) : nullptr;
    if (!pc) return { this, off, size_ - off };
    return { src_[pc->src].get(), (int64_t)(pc->src_off + ((uint64_t)off - pc->v0)),
             (int64_t)(pc->v0 + pc->len - (uint64_t)off) };
}

/* read_at on the image: the head from memory, each weight from the file that holds it. Past that
 * file's end (the padding of its last block) the bytes are zero, as the mapping's are. */
int RadFile::read_virtual(void* dst, int64_t bytes, int64_t off) const {
    if (off < 0 || bytes < 0 || off > size_ || bytes > size_ - off) {
        RAD_ERR("read_at [%lld, %lld) is outside the %lld-byte container",
                (long long)off, (long long)(off + bytes), (long long)size_);
        return RAD_E_FORMAT;
    }
    uint8_t* p = (uint8_t*)dst;
    while (bytes > 0) {
        int64_t n;
        if (off < head_bytes_) {
            n = std::min(bytes, head_bytes_ - off);
            std::memcpy(p, base_ + off, (size_t)n);
        } else {
            const Piece* pc = piece_at(off);
            if (!pc) { RAD_ERR("%s: no data at offset %lld", path_.c_str(), (long long)off); return RAD_E_FORMAT; }
            n = std::min(bytes, (int64_t)(pc->v0 + pc->len - (uint64_t)off));
            const int64_t so = (int64_t)(pc->src_off + ((uint64_t)off - pc->v0));
            const RadFile& s = *src_[pc->src];
            const int64_t avail = so < s.size() ? std::min(n, s.size() - so) : 0;
            if (avail > 0) RAD_TRY(s.read_at(p, avail, so));
            std::memset(p + avail, 0, (size_t)(n - avail));
        }
        p += n; off += n; bytes -= n;
    }
    return RAD_OK;
}

}  /* namespace rad */
