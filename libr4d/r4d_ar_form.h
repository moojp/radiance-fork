// r4d_ar_form.h -- which form the two-rank bf16 collectives' launches took: the coded push (12.1 bits
// a value) or the plain one.
//
// Both forms give the same bytes, so a message that could have gone coded and went plain shows
// nowhere but in the time. Each launcher counts its launch beside the launch itself, by site and
// form; the first of each also prints one line. The entries that choose the form run when a pass is
// issued in full, so a pass played back from a tape is not counted again (its packets are the ones
// that were counted). Relaxed atomics, one add a launch.
//
// Host C++ with no HIP in it: tests/r4d_ar_links_test.cpp compiles it.
#ifndef R4D_AR_FORM_H
#define R4D_AR_FORM_H

#include <atomic>
#include <cstdio>

/* The coded push's floor in 16-byte words: 512 KiB, 262144 bf16 values (R4D_AR_CODED_MIN_BYTES,
 * kernelcommon/rad_ar_entry.h, where the measurements are). A message of exactly this size is
 * coded. */
enum { R4D_AR_CODED_MIN16 = 32768 };

enum R4dArSite {
    R4D_ARS_ONESHOT = 0,             /* ar_oneshot_2rank_exact */
    R4D_ARS_HC_WRITE,                /* ar_hc_write */
    R4D_ARS_GATHER_HC_WRITE,         /* ar_gather_hc_write */
    R4D_ARS_WRES_WRITE,              /* ar_wres_write */
    R4D_ARS_WRES_WRITE_READ,         /* ar_wres_write_read_had_quant_i8g / iq8r */
    R4D_ARS_RMSNORM,                 /* ar_rmsnorm_had_quant_i8g / iq8r */
    R4D_ARS_GATHER_RMSNORM,          /* ar_gather_rmsnorm_had_quant_i8g / iq8r */
    R4D_ARS_COUNT
};
enum R4dArForm {
    R4D_ARF_CODED = 0,
    R4D_ARF_PLAIN,                   /* under the floor, where plain is the choice */
    R4D_ARF_PLAIN_OVER,              /* at or above the floor: the message does not fit the coded
                                      * form, or a test pinned the plain one */
    R4D_ARF_COUNT
};

inline const char* r4d_ar_site_name(int s) {
    static const char* const k[R4D_ARS_COUNT] = {
        "oneshot", "hc_write", "gather_hc_write", "wres_write", "wres_write_read_had_quant",
        "rmsnorm_had_quant", "gather_rmsnorm_had_quant" };
    return s >= 0 && s < R4D_ARS_COUNT ? k[s] : "";
}
inline const char* r4d_ar_form_name(int f) {
    static const char* const k[R4D_ARF_COUNT] = { "coded", "plain", "plain_over_floor" };
    return f >= 0 && f < R4D_ARF_COUNT ? k[f] : "";
}

/* Whether the plain one-shot's message of `n16` words goes coded: bf16 (dtype code 0), from the
 * floor, and fitting the form (r4d_ar_coded2_ok). */
inline bool r4d_ar_oneshot_coded(long dtype, long n16, bool fits) {
    return dtype == 0 && n16 >= R4D_AR_CODED_MIN16 && fits;
}

struct R4dArForms {
    std::atomic<long long> calls[R4D_ARS_COUNT][R4D_ARF_COUNT] = {};
    std::atomic<long long> bytes[R4D_ARS_COUNT][R4D_ARF_COUNT] = {};

    /* One launch of `n16` words at `site`. True for the first launch of its site and form. */
    bool add(int site, bool coded, long n16) {
        const int f = form(coded, n16);
        bytes[site][f].fetch_add((long long)n16 * 16, std::memory_order_relaxed);
        return calls[site][f].fetch_add(1, std::memory_order_relaxed) == 0;
    }
    static int form(bool coded, long n16) {
        return coded ? R4D_ARF_CODED : n16 >= R4D_AR_CODED_MIN16 ? R4D_ARF_PLAIN_OVER : R4D_ARF_PLAIN;
    }
    /* Row `i` of the table, sites by forms; returns how many rows there are. */
    int row(int i, const char** site, const char** form, long long* n, long long* b) const {
        if (i >= 0 && i < R4D_ARS_COUNT * R4D_ARF_COUNT) {
            const int s = i / R4D_ARF_COUNT, f = i % R4D_ARF_COUNT;
            if (site) *site = r4d_ar_site_name(s);
            if (form) *form = r4d_ar_form_name(f);
            if (n) *n = calls[s][f].load(std::memory_order_relaxed);
            if (b) *b = bytes[s][f].load(std::memory_order_relaxed);
        }
        return R4D_ARS_COUNT * R4D_ARF_COUNT;
    }
};

/* The line a site's first launch of a form prints. */
inline int r4d_ar_form_line(char* out, size_t cap, int site, bool coded, long n16, long slot16) {
    const int f = R4dArForms::form(coded, n16);
    const long long b = (long long)n16 * 16;
    if (f == R4D_ARF_CODED)
        return std::snprintf(out, cap, "[r4d] two-rank %s: coded form in use (first message %lld bytes)",
                             r4d_ar_site_name(site), b);
    if (f == R4D_ARF_PLAIN)
        return std::snprintf(out, cap, "[r4d] two-rank %s: plain form in use under the %lld-byte floor "
                             "(first message %lld bytes)", r4d_ar_site_name(site),
                             (long long)R4D_AR_CODED_MIN16 * 16, b);
    return std::snprintf(out, cap, "[r4d] two-rank %s: PLAIN form at or above the %lld-byte floor "
                         "(first message %lld bytes, %s whole 512-byte waves, slot %lld bytes)",
                         r4d_ar_site_name(site), (long long)R4D_AR_CODED_MIN16 * 16, b,
                         n16 % 32 == 0 ? "of" : "not of", (long long)slot16 * 16);
}

/* Defined beside the launchers (r4d_ar_oneshot_2rank_exact.hip): counts one launch, and prints the
 * line if it is the first of its site and form. */
void r4d_ar_form_note(int site, bool coded, long n16, long slot16);

/* The table for readers outside the library (the server's /stats, r4d_selftest): row `i`'s names,
 * launches and payload bytes over both ranks; returns the number of rows. */
extern "C" int r4d_ar_form_row(int i, const char** site, const char** form, long long* calls,
                               long long* bytes);

#endif
