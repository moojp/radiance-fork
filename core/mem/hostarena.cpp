/* hostarena.cpp -- see hostarena.h. */
#include "mem/hostarena.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

constexpr int     kMaxOpenRetries = 1024;
constexpr int64_t kCoalescePunchBytes = 256ll << 10;   /* 256 KiB auto-flush threshold */

std::atomic<uint64_t>           g_kv_seq{0};
std::mutex                      g_open_kv_mu;
std::unordered_set<std::string> g_open_kv_paths;

std::string kv_path_key(const std::string& p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(p, ec);
    return ec ? p : c.string();
}

std::string new_kv_file(const char* dir) {
    std::string p(dir);
    if (!p.empty() && p.back() != '/') p.push_back('/');
    p += "radiance-kv-" + std::to_string((long long)::getpid()) + "-" +
         std::to_string((unsigned long long)g_kv_seq.fetch_add(1)) + ".bin";
    return p;
}

/* Sweep stale `radiance-kv-<PID>-<N>.bin` files in `dir` owned by dead PIDs or by this PID
 * (e.g. PID 1 in a restarted container after SIGKILL) when not currently open in this process. */
void sweep_stale_kv_files(const char* dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const long long self_pid = (long long)::getpid();
    for (const auto& f : fs::directory_iterator(dir, ec)) {
        const std::string n = f.path().filename().string();
        long long pid = 0;
        unsigned long long seq = 0;
        int consumed = 0;
        if (std::sscanf(n.c_str(), "radiance-kv-%lld-%llu.bin%n", &pid, &seq, &consumed) != 2 ||
            pid <= 0 || consumed != (int)n.size())
            continue;
        if (pid == self_pid) {
            const std::string key = kv_path_key(f.path().string());
            std::lock_guard<std::mutex> lk(g_open_kv_mu);
            if (g_open_kv_paths.count(key)) continue;
            fs::remove(f.path(), ec);
        } else if (::kill((pid_t)pid, 0) != 0 && errno == ESRCH) {
            fs::remove(f.path(), ec);
        }
    }
}

}  /* namespace */

HostArena::~HostArena() { close(); }

int HostArena::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    if (slot_bytes <= 0 || cap_bytes < slot_bytes) return RAD_E_INVAL;
    const int64_t n = cap_bytes / slot_bytes;
    /* Pinned or nothing: an async copy to pageable memory serialises against the stream, so a
     * pageable fallback would run the store at a fraction of its budgeted rate. */
    base_ = rad_dev_alloc(n * slot_bytes, RAD_MEM_HOST_PINNED);
    if (!base_) return RAD_E_NOMEM;
    mmap_mode_ = false;
    slot_bytes_ = slot_bytes;
    used_ = 0;
    cap_slots_ = n;
    cursor_ = 0;
    bits_.assign((size_t)((n + 63) / 64), 0ull);
    pin_cnt_.assign((size_t)n, 0u);
    deferred_free_.assign(bits_.size(), 0ull);
    return RAD_OK;
}

int HostArena::open_mmap(const char* dir, int64_t slot_bytes, int64_t cap_bytes,
                         int64_t wb_bounce_slots, int64_t restore_bounce_slots) {
    close();
    if (!dir || !*dir || slot_bytes <= 0 || cap_bytes < slot_bytes) return RAD_E_INVAL;
    const int64_t n = cap_bytes / slot_bytes;
    if (n <= 0 || n > INT64_MAX / slot_bytes) return RAD_E_NOMEM;
    const int64_t total_bytes = n * slot_bytes;

    sweep_stale_kv_files(dir);

    std::string path;
    std::string path_key;
    int fd = -1;
    for (int attempt = 0; attempt < kMaxOpenRetries; ++attempt) {
        path = new_kv_file(dir);
        path_key = kv_path_key(path);
        {
            std::lock_guard<std::mutex> lk(g_open_kv_mu);
            g_open_kv_paths.insert(path_key);
        }
        fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd >= 0) break;
        const int err = errno;
        {
            std::lock_guard<std::mutex> lk(g_open_kv_mu);
            g_open_kv_paths.erase(path_key);
        }
        path_key.clear();
        if (err != EEXIST) {
            RAD_WARN("kv arena: cannot create sparse file in %s: %s", dir, std::strerror(err));
            return RAD_E_IO;
        }
    }
    if (fd < 0) {
        RAD_WARN("kv arena: could not create unique sparse file in %s after %d attempts",
                 dir, kMaxOpenRetries);
        return RAD_E_IO;
    }

    if (::ftruncate(fd, (off_t)total_bytes) != 0) {
        RAD_WARN("kv arena: ftruncate(%s, %lld) failed: %s", path.c_str(), (long long)total_bytes,
                 std::strerror(errno));
        ::close(fd);
        ::unlink(path.c_str());
        {
            std::lock_guard<std::mutex> lk(g_open_kv_mu);
            g_open_kv_paths.erase(path_key);
        }
        return RAD_E_IO;
    }

    const int rc = init_mmap_from_fd(fd, std::move(path), /*persistent=*/false, slot_bytes, n,
                                     wb_bounce_slots, restore_bounce_slots);
    if (rc != RAD_OK) {
        std::lock_guard<std::mutex> lk(g_open_kv_mu);
        g_open_kv_paths.erase(path_key);
        return rc;
    }
    open_path_key_ = std::move(path_key);
    return RAD_OK;
}

int HostArena::open_mmap_persistent(const char* path, bool preserve_existing, int64_t slot_bytes,
                                    int64_t cap_bytes, int64_t wb_bounce_slots,
                                    int64_t restore_bounce_slots) {
    close();
    if (!path || !*path || slot_bytes <= 0 || cap_bytes < slot_bytes) return RAD_E_INVAL;
    const int64_t n = cap_bytes / slot_bytes;
    if (n <= 0 || n > INT64_MAX / slot_bytes) return RAD_E_NOMEM;
    const int64_t total_bytes = n * slot_bytes;

    const int oflags = (preserve_existing ? 0 : O_CREAT) | O_RDWR | O_NOFOLLOW | O_CLOEXEC;
    const int fd = ::open(path, oflags, 0600);
    if (fd < 0) {
        RAD_WARN("kv arena: cannot open persistent file %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    if (preserve_existing) {
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (int64_t)st.st_size != total_bytes) {
            ::close(fd);
            return RAD_E_FORMAT;
        }
    } else {
        if (::ftruncate(fd, 0) != 0 || ::ftruncate(fd, (off_t)total_bytes) != 0) {
            RAD_WARN("kv arena: ftruncate(%s, %lld) failed: %s", path, (long long)total_bytes,
                     std::strerror(errno));
            ::close(fd);
            return RAD_E_IO;
        }
    }
    return init_mmap_from_fd(fd, std::string(path), /*persistent=*/true, slot_bytes, n,
                             wb_bounce_slots, restore_bounce_slots);
}

int HostArena::init_mmap_from_fd(int fd, std::string path, bool persistent, int64_t slot_bytes,
                                 int64_t n, int64_t wb_bounce_slots, int64_t restore_bounce_slots) {
    const int64_t total_bytes = n * slot_bytes;
    void* mapped = ::mmap(nullptr, (size_t)total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        RAD_WARN("kv arena: mmap(%s, %lld) failed: %s", path.c_str(), (long long)total_bytes,
                 std::strerror(errno));
        ::close(fd);
        if (!persistent) ::unlink(path.c_str());
        return RAD_E_NOMEM;
    }

    const int64_t max_wb_default = std::max<int64_t>(1, kDefaultMaxWbBounceBytes / slot_bytes);
    const int64_t max_rs_default = std::max<int64_t>(1, kDefaultMaxRestoreBounceBytes / slot_bytes);
    const int64_t wb_slots = std::clamp<int64_t>(
        wb_bounce_slots > 0 ? wb_bounce_slots : max_wb_default, 1, n);
    const int64_t rs_slots = std::clamp<int64_t>(
        restore_bounce_slots > 0 ? restore_bounce_slots : max_rs_default, 1, n);

    void* wb_buf = rad_dev_alloc(wb_slots * slot_bytes, RAD_MEM_HOST_PINNED);
    if (!wb_buf) {
        ::munmap(mapped, (size_t)total_bytes);
        ::close(fd);
        if (!persistent) ::unlink(path.c_str());
        return RAD_E_NOMEM;
    }
    void* rs_buf = rad_dev_alloc(rs_slots * slot_bytes, RAD_MEM_HOST_PINNED);
    if (!rs_buf) {
        rad_dev_free(wb_buf, RAD_MEM_HOST_PINNED);
        ::munmap(mapped, (size_t)total_bytes);
        ::close(fd);
        if (!persistent) ::unlink(path.c_str());
        return RAD_E_NOMEM;
    }

    const long ps = ::sysconf(_SC_PAGESIZE);
    page_size_ = ps > 0 ? (int64_t)ps : 4096;

    base_            = mapped;
    fd_              = fd;
    mapped_bytes_    = total_bytes;
    mmap_mode_       = true;
    persistent_      = persistent;
    punch_supported_ = true;
    punch_lo_        = -1;
    punch_hi_        = -1;
    punching_lo_     = -1;
    punching_hi_     = -1;
    punch_queue_.clear();
    disk_path_       = std::move(path);

    slot_bytes_       = slot_bytes;
    used_             = 0;
    cap_slots_        = n;
    cursor_           = 0;
    bits_.assign((size_t)((n + 63) / 64), 0ull);
    pin_cnt_.assign((size_t)n, 0u);
    deferred_free_.assign(bits_.size(), 0ull);

    wb_base_          = wb_buf;
    wb_cap_           = wb_slots;
    wb_head_          = 0;
    wb_tail_          = 0;
    wb_used_          = 0;
    wb_next_batch_id_ = 1;
    restore_base_     = rs_buf;
    restore_cap_      = rs_slots;
    wb_stop_          = false;

    wb_writes_.store(0, std::memory_order_relaxed);
    wb_overlay_hits_.store(0, std::memory_order_relaxed);
    doomed_frees_.store(0, std::memory_order_relaxed);
    holes_punched_.store(0, std::memory_order_relaxed);

    wb_thread_ = std::thread(&HostArena::wb_writer_loop, this);
    return RAD_OK;
}

void HostArena::close() {
    if (mmap_mode_) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            wb_stop_ = true;
        }
        wb_cv_.notify_all();
        wb_free_cv_.notify_all();
        if (wb_thread_.joinable()) wb_thread_.join();

        if (wb_base_) {
            rad_dev_free(wb_base_, RAD_MEM_HOST_PINNED);
            wb_base_ = nullptr;
        }
        if (restore_base_) {
            rad_dev_free(restore_base_, RAD_MEM_HOST_PINNED);
            restore_base_ = nullptr;
        }
        if (base_) {
            ::munmap(base_, (size_t)mapped_bytes_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (!disk_path_.empty()) {
            if (!persistent_) ::unlink(disk_path_.c_str());
            disk_path_.clear();
        }
        if (!open_path_key_.empty()) {
            if (!persistent_) {
                std::lock_guard<std::mutex> lk(g_open_kv_mu);
                g_open_kv_paths.erase(open_path_key_);
            }
            open_path_key_.clear();
        }
        wb_ring_.clear();
        in_flight_wb_.clear();
        restore_pins_.clear();
        doomed_slots_.clear();
        wb_delay_hook_ = nullptr;
        mmap_mode_     = false;
        persistent_    = false;
        mapped_bytes_  = 0;
        wb_cap_        = 0;
        wb_head_       = 0;
        wb_tail_       = 0;
        wb_used_       = 0;
        restore_cap_   = 0;
        punch_lo_      = -1;
        punch_hi_      = -1;
        punching_lo_   = -1;
        punching_hi_   = -1;
        punch_queue_.clear();
        wb_stop_       = false;
    } else if (base_) {
        rad_dev_free(base_, RAD_MEM_HOST_PINNED);
        base_ = nullptr;
    }
    slot_bytes_ = 0;
    used_ = 0;
    cap_slots_ = 0;
    cursor_ = 0;
    bits_.clear();
    pin_cnt_.clear();
    deferred_free_.clear();
}

int64_t HostArena::used_slots() const {
    if (!mmap_mode_) return used_;
    std::lock_guard<std::mutex> lk(mu_);
    return used_;
}

bool HostArena::in_use(int32_t slot) const {
    if (!mmap_mode_) {
        return slot >= 0 && slot < cap_slots_ && is_used_locked(slot) && !is_deferred_locked(slot);
    }
    std::lock_guard<std::mutex> lk(mu_);
    return slot >= 0 && slot < cap_slots_ && is_used_locked(slot) && !is_deferred_locked(slot) &&
           !doomed_slots_.count(slot);
}

bool HostArena::is_pinned(int32_t slot) const {
    if (!mmap_mode_) {
        return slot >= 0 && slot < cap_slots_ && !pin_cnt_.empty() && pin_cnt_[(size_t)slot] > 0;
    }
    std::lock_guard<std::mutex> lk(mu_);
    return slot >= 0 && slot < cap_slots_ && !pin_cnt_.empty() && pin_cnt_[(size_t)slot] > 0;
}

/* First free run at or after the cursor, wrapping once. A fully used word is skipped in one
 * compare, so a nearly full arena costs one bitmap scan. The cursor makes consecutive calls hand
 * out consecutive slots, so a batch transfers as one copy per run. */
int32_t HostArena::alloc_run(int32_t want, int32_t* got) {
    *got = 0;
    if (want <= 0 || !base_) return -1;
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (mmap_mode_) lk.lock();
    int64_t s = -1;
    for (;;) {
        if (used_ >= cap_slots_) return -1;
        s = -1;
        for (int pass = 0; pass < 2 && s < 0; ++pass) {
            const int64_t lo = pass == 0 ? cursor_ : 0;
            const int64_t hi = pass == 0 ? cap_slots_ : cursor_;
            for (int64_t i = lo; i < hi;) {
                const uint64_t w = bits_[(size_t)(i >> 6)];
                if ((i & 63) == 0 && w == ~0ull) { i += 64; continue; }
                if (!is_used_locked(i) && !is_punching_locked(i)) { s = i; break; }
                ++i;
            }
        }
        if (s >= 0) break;
        if (!mmap_mode_ || punching_lo_ < 0 || wb_stop_) return -1;
        wb_free_cv_.wait(lk);
    }
    int64_t n = 0;
    while (n < want && s + n < cap_slots_ && !is_used_locked(s + n) && !is_punching_locked(s + n)) {
        bits_[(size_t)((s + n) >> 6)] |= 1ull << ((s + n) & 63);
        ++n;
    }
    used_ += n;
    cursor_ = s + n >= cap_slots_ ? 0 : s + n;
    /* Hot reuse of just-freed slots cancels any pending hole-punch covering them so we never
     * issue a redundant fallocate before immediately overwriting the same pages. */
    if (mmap_mode_ && punch_lo_ >= 0 && s < punch_hi_ && s + n > punch_lo_) {
        if (s <= punch_lo_ && s + n >= punch_hi_) {
            punch_lo_ = punch_hi_ = -1;
        } else if (s <= punch_lo_) {
            punch_lo_ = (int32_t)(s + n);
        } else if (s + n >= punch_hi_) {
            punch_hi_ = (int32_t)s;
        } else {
            /* Split in the middle: drop the pending range (the slots will be reused soon). */
            punch_lo_ = punch_hi_ = -1;
        }
    }
    *got = (int32_t)n;
    return (int32_t)s;
}

void HostArena::release_slot_bitmap_locked(int32_t slot) {
    bits_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
    --used_;
    if (mmap_mode_) queue_punch_locked(slot);
}

void HostArena::maybe_reap_doomed_locked(int32_t slot) {
    if (!doomed_slots_.count(slot)) return;
    if (in_flight_wb_.count(slot)) return;
    if (restore_pins_.count(slot)) return;
    if (!pin_cnt_.empty() && pin_cnt_[(size_t)slot] > 0) return;
    doomed_slots_.erase(slot);
    if (slot >= 0 && slot < cap_slots_) {
        if (!deferred_free_.empty())
            deferred_free_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
        if (is_used_locked(slot))
            release_slot_bitmap_locked(slot);
    }
}

void HostArena::queue_punch_locked(int32_t slot) {
    if (!punch_supported_ || fd_ < 0) return;
    if (punch_lo_ < 0) {
        punch_lo_ = slot;
        punch_hi_ = slot + 1;
    } else if (slot == punch_hi_) {
        punch_hi_ = slot + 1;
    } else if (slot + 1 == punch_lo_) {
        punch_lo_ = slot;
    } else {
        enqueue_punch_range_locked(kCoalescePunchBytes);
        punch_lo_ = slot;
        punch_hi_ = slot + 1;
    }
    if ((int64_t)(punch_hi_ - punch_lo_) * slot_bytes_ >= kCoalescePunchBytes)
        enqueue_punch_range_locked(kCoalescePunchBytes);
}

void HostArena::enqueue_punch_range_locked(int64_t min_bytes) {
    if (!mmap_mode_ || !punch_supported_ || fd_ < 0 || punch_lo_ < 0 || punch_hi_ <= punch_lo_)
        return;
    const int64_t raw_lo = (int64_t)punch_lo_ * slot_bytes_;
    const int64_t raw_hi = (int64_t)punch_hi_ * slot_bytes_;
    const int64_t p_lo = align_up(raw_lo, page_size_);
    const int64_t p_hi = (raw_hi / page_size_) * page_size_;
    if (p_hi - p_lo < std::max<int64_t>(page_size_, min_bytes)) return;
    punch_queue_.push_back(PunchRange{ punch_lo_, punch_hi_ });
    punch_lo_ = punch_hi_ = -1;
    wb_cv_.notify_one();
}

void HostArena::free(int32_t slot) {
    if (slot < 0 || slot >= cap_slots_) return;
    if (!mmap_mode_) {
        /* A double free is ignored so the used count, which `full` and the sessions view read,
         * stays correct. */
        if (!is_used_locked(slot)) return;
        if (!pin_cnt_.empty() && pin_cnt_[(size_t)slot] > 0) {
            deferred_free_[(size_t)(slot >> 6)] |= 1ull << (slot & 63);
            return;
        }
        bits_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
        --used_;
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!is_used_locked(slot) || is_deferred_locked(slot) || doomed_slots_.count(slot)) return;
    const bool pinned = !pin_cnt_.empty() && pin_cnt_[(size_t)slot] > 0;
    const bool busy   = in_flight_wb_.count(slot) || restore_pins_.count(slot);
    if (pinned || busy) {
        if (pinned) {
            deferred_free_[(size_t)(slot >> 6)] |= 1ull << (slot & 63);
        }
        if (busy) {
            /* Background write-back or unlocked pre-stage restore still references this slot: defer
             * bitmap recycling until all finish so a new alloc_run() cannot race on the same bytes. */
            doomed_slots_.insert(slot);
            doomed_frees_.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    release_slot_bitmap_locked(slot);
}

void HostArena::flush_freed() {
    if (!mmap_mode_) return;
    std::lock_guard<std::mutex> lk(mu_);
    enqueue_punch_range_locked(page_size_);
}

bool HostArena::pin(int32_t slot) {
    if (!base_ || slot < 0 || slot >= cap_slots_) return false;
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (mmap_mode_) lk.lock();
    if (!is_used_locked(slot) || is_deferred_locked(slot) ||
        (mmap_mode_ && doomed_slots_.count(slot)))
        return false;
    if (pin_cnt_.empty() || pin_cnt_[(size_t)slot] == UINT32_MAX) return false;
    ++pin_cnt_[(size_t)slot];
    return true;
}

bool HostArena::unpin(int32_t slot) {
    if (!base_ || slot < 0 || slot >= cap_slots_) return false;
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (mmap_mode_) lk.lock();
    if (pin_cnt_.empty() || pin_cnt_[(size_t)slot] == 0) return false;
    if (--pin_cnt_[(size_t)slot] != 0) return false;
    if (!is_deferred_locked(slot)) return false;
    deferred_free_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
    if (mmap_mode_ && (in_flight_wb_.count(slot) || restore_pins_.count(slot))) {
        doomed_slots_.insert(slot);
        return false;
    }
    if (mmap_mode_) doomed_slots_.erase(slot);
    if (!is_used_locked(slot)) return false;
    release_slot_bitmap_locked(slot);
    return true;
}

void* HostArena::at(int32_t slot) const {
    if (!base_ || slot < 0 || slot >= cap_slots_) return nullptr;
    return (char*)base_ + (int64_t)slot * slot_bytes_;
}

int HostArena::sync_mmap() {
    if (!mmap_mode_ || !base_ || fd_ < 0) return RAD_OK;
    drain_wb();
    if (::msync(base_, (size_t)mapped_bytes_, MS_SYNC) != 0) return RAD_E_IO;
    if (::fdatasync(fd_) != 0) return RAD_E_IO;
    return RAD_OK;
}

bool HostArena::stat_backing(uint64_t* ino, int64_t* size) const {
    if (!mmap_mode_ || fd_ < 0) return false;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return false;
    if (ino) *ino = (uint64_t)st.st_ino;
    if (size) *size = (int64_t)st.st_size;
    return true;
}

bool HostArena::mark_slot_used(int32_t slot) {
    if (!base_ || slot < 0 || slot >= cap_slots_) return false;
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (mmap_mode_) lk.lock();
    if (is_used_locked(slot)) return false;
    bits_[(size_t)(slot >> 6)] |= 1ull << (slot & 63);
    ++used_;
    if (slot + 1 > cursor_) cursor_ = slot + 1 >= cap_slots_ ? 0 : slot + 1;
    return true;
}

/* ------------------------------------------------------------------ mmap write-back bounce ring */

int64_t HostArena::wb_free_slots() const {
    if (!mmap_mode_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return wb_cap_ - wb_used_;
}

bool HostArena::wb_try_acquire(int32_t count, WbBatch* out) {
    if (out) *out = WbBatch{};
    if (!mmap_mode_ || count <= 0 || count > wb_cap_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (wb_stop_ || wb_cap_ - wb_used_ < count) return false;
    WbRingEntry e;
    e.batch_id = wb_next_batch_id_++;
    e.start    = wb_head_;
    e.count    = count;
    e.building = true;
    e.done     = false;
    wb_ring_.push_back(std::move(e));
    const int32_t s = wb_head_;
    wb_head_ = (int32_t)((wb_head_ + count) % wb_cap_);
    wb_used_ += count;
    if (out) *out = WbBatch{ s, count, (int32_t)wb_cap_ };
    return true;
}

bool HostArena::wb_wait_free(int32_t want) {
    if (!mmap_mode_ || want <= 0 || want > wb_cap_) return false;
    std::unique_lock<std::mutex> lk(mu_);
    wb_free_cv_.wait(lk, [&] { return wb_stop_ || (wb_cap_ - wb_used_ >= want); });
    return !wb_stop_ && (wb_cap_ - wb_used_ >= want);
}

void* HostArena::wb_bounce_at(int32_t bounce_slot) const {
    if (!mmap_mode_ || !wb_base_ || bounce_slot < 0 || bounce_slot >= wb_cap_) return nullptr;
    return (char*)wb_base_ + (int64_t)bounce_slot * slot_bytes_;
}

void HostArena::wb_commit(const WbBatch& b, const int32_t* host_slots, int32_t count) {
    if (!mmap_mode_ || !b.valid() || !host_slots || count != b.count) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        WbRingEntry* target = nullptr;
        for (auto it = wb_ring_.rbegin(); it != wb_ring_.rend(); ++it) {
            if (it->building && it->start == b.start && it->count == b.count) {
                target = &(*it);
                break;
            }
        }
        if (!target) return;
        target->building = false;
        target->host_slots.assign(host_slots, host_slots + count);
        for (int32_t i = 0; i < count; ++i) {
            const int32_t hs = host_slots[i];
            if (hs >= 0 && hs < cap_slots_ && is_used_locked(hs) &&
                !is_deferred_locked(hs) && !doomed_slots_.count(hs)) {
                in_flight_wb_[hs] = InFlightLoc{ target->batch_id, b.slot_at(i) };
            } else {
                target->host_slots[(size_t)i] = -1;
            }
        }
    }
    wb_cv_.notify_one();
}

void HostArena::wb_abort(const WbBatch& b) {
    if (!mmap_mode_ || !b.valid()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!wb_ring_.empty() && wb_ring_.back().building &&
            wb_ring_.back().start == b.start && wb_ring_.back().count == b.count) {
            wb_head_ = b.start;
            wb_used_ -= b.count;
            wb_ring_.pop_back();
        } else {
            for (WbRingEntry& e : wb_ring_) {
                if (e.building && e.start == b.start && e.count == b.count) {
                    e.building = false;
                    e.done = true;
                    break;
                }
            }
            reclaim_wb_front_locked();
        }
    }
    wb_free_cv_.notify_all();
}

void HostArena::reclaim_wb_front_locked() {
    while (!wb_ring_.empty() && wb_ring_.front().done && wb_ring_.front().active_reads == 0) {
        const int32_t c = wb_ring_.front().count;
        wb_tail_ = (int32_t)((wb_tail_ + c) % wb_cap_);
        wb_used_ -= c;
        wb_ring_.pop_front();
    }
}

void HostArena::drain_wb() {
    if (!mmap_mode_) return;
    std::unique_lock<std::mutex> lk(mu_);
    wb_free_cv_.wait(lk, [&] {
        for (const WbRingEntry& e : wb_ring_)
            if (!e.building && !e.done) return false;
        return punch_queue_.empty() && punching_lo_ < 0;
    });
}

void HostArena::wb_writer_loop() {
    for (;;) {
        uint64_t batch_id = 0;
        int32_t  start = -1;
        int32_t  count = 0;
        std::vector<int32_t> host_slots;
        std::function<void(int32_t)> delay_hook;
        PunchRange punch{};

        {
            std::unique_lock<std::mutex> lk(mu_);
            auto find_next = [&]() -> WbRingEntry* {
                for (WbRingEntry& e : wb_ring_)
                    if (!e.building && !e.done) return &e;
                return nullptr;
            };
            wb_cv_.wait(lk, [&] {
                return wb_stop_ || find_next() != nullptr || !punch_queue_.empty();
            });
            if (wb_stop_) return;
            if (WbRingEntry* e = find_next()) {
                batch_id   = e->batch_id;
                start      = e->start;
                count      = e->count;
                host_slots = e->host_slots;
                delay_hook = wb_delay_hook_;
            } else if (!punch_queue_.empty()) {
                punch = punch_queue_.front();
                punch_queue_.pop_front();
                /* Verify contiguous still-free sub-ranges and mark punching_lo_/hi_ while
                 * running fallocate unlocked so alloc_run() never hands out a slot mid-punch. */
                int32_t sub_lo = punch.lo;
                while (sub_lo < punch.hi && is_used_locked(sub_lo)) ++sub_lo;
                int32_t sub_hi = sub_lo;
                while (sub_hi < punch.hi && !is_used_locked(sub_hi)) ++sub_hi;
                if (sub_hi < punch.hi)
                    punch_queue_.push_front(PunchRange{ sub_hi, punch.hi });
                punch = PunchRange{ sub_lo, sub_hi };
                if (punch_supported_ && fd_ >= 0 && punch.hi > punch.lo) {
                    const int64_t p_lo = align_up((int64_t)punch.lo * slot_bytes_, page_size_);
                    const int64_t p_hi = (((int64_t)punch.hi * slot_bytes_) / page_size_) * page_size_;
                    if (p_hi > p_lo) {
                        punching_lo_ = punch.lo;
                        punching_hi_ = punch.hi;
                    } else {
                        punch = PunchRange{};
                    }
                } else {
                    punch = PunchRange{};
                }
            }
        }

        if (batch_id == 0) {
            if (punch.lo >= 0 && punch.hi > punch.lo) {
                const int64_t p_lo = align_up((int64_t)punch.lo * slot_bytes_, page_size_);
                const int64_t p_hi = (((int64_t)punch.hi * slot_bytes_) / page_size_) * page_size_;
                bool disable_punch = false;
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
                if (::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                                (off_t)p_lo, (off_t)(p_hi - p_lo)) == 0) {
                    holes_punched_.fetch_add(1, std::memory_order_relaxed);
                } else if (errno == EOPNOTSUPP || errno == ENOSYS) {
                    disable_punch = true;
                    (void)::madvise((char*)base_ + p_lo, (size_t)(p_hi - p_lo), MADV_DONTNEED);
                }
#else
                (void)::madvise((char*)base_ + p_lo, (size_t)(p_hi - p_lo), MADV_DONTNEED);
                holes_punched_.fetch_add(1, std::memory_order_relaxed);
#endif
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (disable_punch) punch_supported_ = false;
                    punching_lo_ = punching_hi_ = -1;
                }
                wb_free_cv_.notify_all();
            } else {
                wb_free_cv_.notify_all();
            }
            continue;
        }

        for (int32_t i = 0; i < count; ++i) {
            const int32_t hs = host_slots[(size_t)i];
            if (hs < 0 || hs >= cap_slots_) continue;
            if (delay_hook) delay_hook(hs);
            bool skip = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                skip = wb_stop_ || doomed_slots_.count(hs) > 0;
            }
            if (skip) continue;
            const int32_t bs = (int32_t)((start + i) % wb_cap_);
            std::memcpy((char*)base_ + (int64_t)hs * slot_bytes_,
                        (const char*)wb_base_ + (int64_t)bs * slot_bytes_,
                        (size_t)slot_bytes_);
            wb_writes_.fetch_add(1, std::memory_order_relaxed);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int32_t i = 0; i < count; ++i) {
                const int32_t hs = host_slots[(size_t)i];
                auto it = in_flight_wb_.find(hs);
                if (it != in_flight_wb_.end() && it->second.batch_id == batch_id)
                    in_flight_wb_.erase(it);
                maybe_reap_doomed_locked(hs);
            }
            for (WbRingEntry& e : wb_ring_) {
                if (e.batch_id == batch_id) {
                    e.done = true;
                    break;
                }
            }
            reclaim_wb_front_locked();
        }
        wb_free_cv_.notify_all();
    }
}

/* ------------------------------------------------------------------ mmap restore helpers */

void* HostArena::restore_bounce_at(int32_t bounce_slot) const {
    if (!mmap_mode_ || !restore_base_ || bounce_slot < 0 || bounce_slot >= restore_cap_)
        return nullptr;
    return (char*)restore_base_ + (int64_t)bounce_slot * slot_bytes_;
}

void HostArena::advise_willneed(const int32_t* slots, size_t n) const {
    if (!mmap_mode_ || !base_ || !slots || n == 0) return;
    size_t i = 0;
    while (i < n) {
        const int32_t s0 = slots[i];
        if (s0 < 0 || s0 >= cap_slots_) { ++i; continue; }
        size_t run = 1;
        while (i + run < n && slots[i + run] == s0 + (int32_t)run && s0 + (int32_t)run < cap_slots_)
            ++run;
        const int64_t off = (int64_t)s0 * slot_bytes_;
        const int64_t len = (int64_t)run * slot_bytes_;
        const int64_t p0  = (off / page_size_) * page_size_;
        const int64_t p1  = std::min<int64_t>(align_up(off + len, page_size_), mapped_bytes_);
        if (p1 > p0) (void)::madvise((char*)base_ + p0, (size_t)(p1 - p0), MADV_WILLNEED);
        i += run;
    }
}

void HostArena::prefault_slot(int32_t slot) const {
    if (!mmap_mode_ || !base_ || slot < 0 || slot >= cap_slots_) return;
    const volatile char* p = (const volatile char*)base_ + (int64_t)slot * slot_bytes_;
    volatile uint8_t sink = 0;
    for (int64_t off = 0; off < slot_bytes_; off += page_size_)
        sink ^= (uint8_t)p[off];
    if (slot_bytes_ > 0) sink ^= (uint8_t)p[slot_bytes_ - 1];
    (void)sink;
}

void HostArena::pin_restore_slots(const int32_t* slots, size_t n) {
    if (!mmap_mode_ || !slots || n == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i) {
        const int32_t s = slots[i];
        if (s >= 0 && s < cap_slots_) ++restore_pins_[s];
    }
}

void HostArena::unpin_restore_slots(const int32_t* slots, size_t n) {
    if (!mmap_mode_ || !slots || n == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i) {
        const int32_t s = slots[i];
        auto it = restore_pins_.find(s);
        if (it == restore_pins_.end()) continue;
        if (--it->second <= 0) {
            restore_pins_.erase(it);
            maybe_reap_doomed_locked(s);
        }
    }
}

bool HostArena::read_slot_full(int32_t slot, void* dst) const {
    if (!base_ || !dst || slot < 0 || slot >= cap_slots_) return false;
    if (!mmap_mode_) {
        std::memcpy(dst, (const char*)base_ + (int64_t)slot * slot_bytes_, (size_t)slot_bytes_);
        return true;
    }
    uint64_t pinned_batch = 0;
    int32_t  bs = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = in_flight_wb_.find(slot);
        if (it != in_flight_wb_.end()) {
            for (const WbRingEntry& e : wb_ring_) {
                if (e.batch_id == it->second.batch_id) {
                    const_cast<WbRingEntry&>(e).active_reads++;
                    pinned_batch = e.batch_id;
                    bs = it->second.bounce_slot;
                    break;
                }
            }
        }
    }
    if (bs >= 0) {
        std::memcpy(dst, (const char*)wb_base_ + (int64_t)bs * slot_bytes_, (size_t)slot_bytes_);
        wb_overlay_hits_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const WbRingEntry& e : wb_ring_) {
                if (e.batch_id == pinned_batch) {
                    const_cast<WbRingEntry&>(e).active_reads--;
                    break;
                }
            }
            const_cast<HostArena*>(this)->reclaim_wb_front_locked();
        }
        const_cast<HostArena*>(this)->wb_free_cv_.notify_all();
        return true;
    }
    std::memcpy(dst, (const char*)base_ + (int64_t)slot * slot_bytes_, (size_t)slot_bytes_);
    return true;
}

bool HostArena::read_slot_windows(int32_t slot, void* dst_rep, int64_t rep_bytes,
                                  void* dst_own, int64_t own_off, int64_t own_bytes) const {
    if (!base_ || slot < 0 || slot >= cap_slots_) return false;
    auto copy_from = [&](const char* src) {
        if (rep_bytes > 0 && dst_rep) std::memcpy(dst_rep, src, (size_t)rep_bytes);
        if (own_bytes > 0 && dst_own) std::memcpy(dst_own, src + own_off, (size_t)own_bytes);
    };
    if (!mmap_mode_) {
        copy_from((const char*)base_ + (int64_t)slot * slot_bytes_);
        return true;
    }
    uint64_t pinned_batch = 0;
    int32_t  bs = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = in_flight_wb_.find(slot);
        if (it != in_flight_wb_.end()) {
            for (const WbRingEntry& e : wb_ring_) {
                if (e.batch_id == it->second.batch_id) {
                    const_cast<WbRingEntry&>(e).active_reads++;
                    pinned_batch = e.batch_id;
                    bs = it->second.bounce_slot;
                    break;
                }
            }
        }
    }
    if (bs >= 0) {
        copy_from((const char*)wb_base_ + (int64_t)bs * slot_bytes_);
        wb_overlay_hits_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const WbRingEntry& e : wb_ring_) {
                if (e.batch_id == pinned_batch) {
                    const_cast<WbRingEntry&>(e).active_reads--;
                    break;
                }
            }
            const_cast<HostArena*>(this)->reclaim_wb_front_locked();
        }
        const_cast<HostArena*>(this)->wb_free_cv_.notify_all();
        return true;
    }
    copy_from((const char*)base_ + (int64_t)slot * slot_bytes_);
    return true;
}

void HostArena::set_wb_delay_hook(std::function<void(int32_t host_slot)> hook) {
    std::lock_guard<std::mutex> lk(mu_);
    wb_delay_hook_ = std::move(hook);
}

}  /* namespace rad */
