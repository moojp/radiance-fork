/* tower_share.cpp -- see tower_share.h. */
#include "tower_share.h"

#include "../device/device.h"
#include "../format/encoding.h"
#include "../format/radfile.h"
#include "../format/share.h"
#include "../rad_internal.h"
#include "../util/simd.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>

namespace rad {

struct TowerEntry {
    enum class State { Filling, Ready, Withdrawn };
    std::string key;            /* empty for a private allocation, which is never in g_entries */
    uint8_t*    base = nullptr;
    int64_t     bytes = 0;
    int         holders = 0;
    State       state = State::Filling;
};

namespace {

std::mutex                                         g_mu;
std::condition_variable                            g_cv;
std::map<std::string, std::shared_ptr<TowerEntry>> g_entries;   /* by id and digest */

std::string key_of(const std::string& id, uint64_t digest) {
    return fmt("%s-%016llx", id.c_str(), (unsigned long long)digest);
}

/* Under g_mu. */
void drop(TowerEntry& e) {
    if (--e.holders > 0) return;
    if (!e.key.empty()) {
        const auto it = g_entries.find(e.key);
        if (it != g_entries.end() && it->second.get() == &e) g_entries.erase(it);
    }
    rad_dev_free(e.base, RAD_MEM_HOST_MAPPED);
    e.base = nullptr;
}

}  // namespace

int tower_layouts(const Program& prog, const std::vector<rad_weight>& weights, const RadFile* file,
                  int world, int index, std::vector<TowerLayout>* out, std::string* why) {
    if (!out || !why) return RAD_E_INVAL;
    struct Part {
        std::string desc;
        rad_weight  w;
        std::vector<std::pair<const uint8_t*, int64_t>> src;
    };
    std::vector<Part> parts[2];   /* held whole, cut into shares */
    for (rad_weight wi : weights) {
        const WeightInfo& w = prog.weights[wi];
        if (!file) {
            parts[0].push_back(Part{ std::string(), wi, {} });
            continue;
        }
        const RadFileEntry* e = file->find(w.source);
        if (!e && w.decl.optional) continue;   /* the load skips it too */
        if (!e) {
            *why = fmt("'%s' is declared over '%s', which is not in %s", w.name.c_str(),
                       w.source.c_str(), file->path());
            return RAD_E_NOTFOUND;
        }
        PlaneShare sh[RAD_ENC_MAX_PLANES];
        std::string cut;
        if (weight_share(w, file->encoding(*e), e->rank, e->shape, world, index, sh, &cut) !=
            RAD_OK) {
            *why = fmt("'%s': %s", w.name.c_str(), cut.c_str());
            return RAD_E_SHAPE;
        }
        bool whole = true;
        std::vector<std::pair<const uint8_t*, int64_t>> src;
        std::string d = w.source + "\n" + enc_name(file->encoding(*e));
        for (uint32_t k = 0; k < e->rank; ++k) d += fmt(" %lld", (long long)e->shape[k]);
        d += fmt("\n%s %d%d%d %u", w.layout_tag.c_str(), (int)w.identity, (int)w.widen,
                 (int)w.narrow, (unsigned)w.stored_dtype);
        for (uint32_t k = 0; k < w.stored_rank; ++k)
            d += fmt(" %lld", (long long)w.stored_shape[k]);
        d += fmt(" %lld %lld\n", (long long)w.stored_bytes, (long long)w.align);
        for (int k = 0; k < w.n_sel; ++k) {
            const RadFilePlane& pl = file->plane(*e, w.sel[k]);
            const int64_t plane = (int64_t)pl.bytes, rb = sh[k].row_bytes;
            int64_t taken = 0;
            d += fmt("%d %lld", (int)w.sel[k], (long long)plane);
            for (const PlaneShare::Rect& q : sh[k].rects) {
                d += fmt(" %lld,%lld,%lld,%lld", (long long)q.row0, (long long)q.rows,
                         (long long)q.byte0, (long long)q.bytes);
                taken += q.rows * q.bytes;
                /* The bytes the load reads, as it reads them (engine_load.cpp). */
                const uint8_t* at = file->data(pl) + q.row0 * rb + q.byte0;
                if (q.byte0 == 0 && q.bytes == rb)
                    src.push_back({ at, q.rows * q.bytes });
                else
                    for (int64_t r = 0; r < q.rows; ++r) src.push_back({ at + r * rb, q.bytes });
            }
            if (taken != plane) whole = false;
            d += "\n";
        }
        for (int32_t r : w.row_order) d += fmt("%d ", (int)r);
        parts[whole ? 0 : 1].push_back(Part{ std::move(d), wi, std::move(src) });
    }
    for (std::vector<Part>& ps : parts) {
        if (ps.empty()) continue;
        if (file)
            std::sort(ps.begin(), ps.end(),
                      [](const Part& a, const Part& b) { return a.desc < b.desc; });
        TowerLayout lay;
        uint64_t h = kFnv1a64Basis;
        for (const Part& p : ps) {
            const WeightInfo& w = prog.weights[p.w];
            h = fnv1a64(p.desc, h);
            lay.bytes = align_up(lay.bytes, std::max<int64_t>(w.align, RAD_ALIGN_UNIT));
            lay.at.push_back({ p.w, lay.bytes });
            lay.bytes += w.stored_bytes;
            lay.planes.insert(lay.planes.end(), p.src.begin(), p.src.end());
        }
        if (file) lay.id = fmt("%016llx", (unsigned long long)h);
        out->push_back(std::move(lay));
    }
    return RAD_OK;
}

uint64_t tower_digest(const std::vector<std::pair<const uint8_t*, int64_t>>& parts) {
    /* Each part in 64 MiB pieces, each hashed alone through eight lanes (util/simd.h, XXH3's
     * accumulation) and folded in order, so the threads may take the pieces in any order. The
     * parts' lengths are folded too: bytes moved from one part to the next are other content. */
    constexpr int64_t kPiece = (int64_t)64 << 20;
    struct Piece { const uint8_t* p; int64_t n; };
    std::vector<Piece> pieces;
    for (const auto& part : parts)
        for (int64_t o = 0; o < part.second; o += kPiece)
            pieces.push_back(Piece{ part.first + o, std::min(kPiece, part.second - o) });
    std::vector<uint64_t> h(pieces.size());
    std::atomic<size_t> next{ 0 };
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
            const Piece& q = pieces[i];
            uint64_t lane[8] = { 0xc2b2ae3d27d4eb4full, 0x9e3779b185ebca87ull,
                                 0x165667b19e3779f9ull, 0x85ebca77c2b2ae63ull,
                                 0x27d4eb2f165667c5ull, 0x9e3779b97f4a7c15ull,
                                 0x94d049bb133111ebull, 0xbf58476d1ce4e5b9ull };
            const size_t stripes = (size_t)q.n / 64;
            simd::stripe_acc_u64x8(lane, q.p, stripes);
            uint64_t a = splitmix64((uint64_t)q.n);
            for (int j = 0; j < 8; ++j) a = splitmix64(a ^ lane[j]) + (uint64_t)j;
            for (int64_t k = (int64_t)stripes * 64; k < q.n; ++k) a = splitmix64(a ^ q.p[k]);
            h[i] = a;
        }
    };
    const size_t nt = std::max<size_t>(
        1, std::min<size_t>({ 16, (size_t)std::thread::hardware_concurrency(), pieces.size() }));
    std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (std::thread& t : th) t.join();
    uint64_t d = kFnv1a64Basis;
    for (const auto& part : parts) d = fnv1a64(&part.second, sizeof part.second, d);
    for (uint64_t x : h) d = fnv1a64(&x, sizeof x, d);
    return d;
}

int tower_share_acquire(const std::string& id, uint64_t digest, int64_t bytes, TowerHold* out,
                        std::string* why) {
    if (!out || !why || bytes <= 0) return RAD_E_INVAL;
    *out = TowerHold{};
    const std::string key = id.empty() ? std::string() : key_of(id, digest);
    std::unique_lock<std::mutex> lk(g_mu);
    for (;;) {
        const auto it = key.empty() ? g_entries.end() : g_entries.find(key);
        if (it == g_entries.end()) break;
        const std::shared_ptr<TowerEntry> e = it->second;
        g_cv.wait(lk, [&] { return e->state != TowerEntry::State::Filling; });
        if (e->state != TowerEntry::State::Ready) continue;   /* withdrawn: start over */
        ++e->holders;
        *out = TowerHold{ e, e->base, e->bytes, false };
        return RAD_OK;
    }
    /* Pinned outside the lock, which a pin of tens of GiB would hold for seconds; a holder
     * arriving meanwhile waits for the fill as for any other. */
    auto e = std::make_shared<TowerEntry>();
    e->key = key;
    e->bytes = bytes;
    e->holders = 1;
    if (!key.empty()) g_entries[key] = e;
    lk.unlock();
    uint8_t* base = static_cast<uint8_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_MAPPED));
    lk.lock();
    if (!base) {
        *why = fmt("pinning %s: %s", humanb(bytes).c_str(), rad_dev_last_error());
        e->state = TowerEntry::State::Withdrawn;
        drop(*e);
        lk.unlock();
        g_cv.notify_all();
        return RAD_E_NOMEM;
    }
    e->base = base;
    *out = TowerHold{ e, base, bytes, true };
    return RAD_OK;
}

void tower_share_ready(TowerHold* h) {
    if (!h || !h->entry || !h->fill) return;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        h->entry->state = TowerEntry::State::Ready;
    }
    h->fill = false;
    g_cv.notify_all();
}

void tower_share_release(TowerHold* h) {
    if (!h || !h->entry) return;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        TowerEntry& e = *h->entry;
        if (h->fill && e.state == TowerEntry::State::Filling) {
            e.state = TowerEntry::State::Withdrawn;
            const auto it = g_entries.find(e.key);
            if (it != g_entries.end() && it->second.get() == &e) g_entries.erase(it);
        }
        drop(e);
    }
    g_cv.notify_all();
    *h = TowerHold{};
}

bool tower_share_held(const std::string& id) {
    if (id.empty()) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    const std::string prefix = id + "-";
    const auto it = g_entries.lower_bound(prefix);
    return it != g_entries.end() && it->first.compare(0, prefix.size(), prefix) == 0;
}

bool tower_share_held(const std::string& id, uint64_t digest) {
    if (id.empty()) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    return g_entries.count(key_of(id, digest)) > 0;
}

int64_t tower_share_freed_by(const std::vector<TowerHold>& holds) {
    std::lock_guard<std::mutex> lk(g_mu);
    int64_t n = 0;
    for (const TowerHold& h : holds)
        if (h.entry && h.entry->holders == 1) n += h.entry->bytes;
    return n;
}

}  /* namespace rad */
