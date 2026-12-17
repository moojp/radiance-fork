/* cputail.hip -- the CPU tail's two kernels (see cputail.h): ct_post after the scatter, ct_merge
 * after the routed down GEMM. Both take only arguments that are the same at every play, so a
 * recorded pass records them like any other dispatch. */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "cputail.h"
#include "gputail.h"   /* GtBox/GtCheck: dereferenced below, so the definitions must follow cputail.h */
#include "../device/chain_kernel.h"
#include "../device/device.h"

namespace {

constexpr int kPostThreads = 512;

/* Exclusive prefix of `v` over the block, every thread calling; `*tot` gets the sum. */
__device__ int ct_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

__device__ __forceinline__ float ct_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t ct_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ void ct_post_body(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::CtPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax, rad::GtBox* gbox,
    const uint32_t* gdone, rad::CtStats* host_st, const void* ew, int ew_f32, int gather_mode) {
    /* Keep the 10 KiB LDS copy for small/decode passes; spill wider prefill passes to ctl->sorted_tmp
     * in VRAM so the kernel never exceeds RDNA's 64 KiB LDS budget. */
    constexpr int kPostLdsSlots = 2560;
    __shared__ int s_sorted[kPostLdsSlots];
    int32_t* const s_tmp = (T <= kPostLdsSlots) ? s_sorted : ctl->sorted_tmp;
    __shared__ int s_w[33];
    __shared__ int s_ok, s_skip;
    const int tid = threadIdx.x;
    /* Skip offloading if either tail is dead, or if a prior timed-out mailbox is still in flight on
     * either arm's producer; never overwrite `box` until both done words are observed with acquire
     * at the current sequence. */
    /* The tail's slot map, from the rank card's copy: -1 for an expert the tail does not hold. Read
     * before the claim, because a refused claim has to look at it (see the declined branch). */
    const int32_t* gmap = (gbox && gbox->slot_dev)
                              ? (const int32_t*)(uintptr_t)gbox->slot_dev
                              : nullptr;
    if (tid == 0) {
        ctl->layer = layer;
        const int skip = !rad::ct_ctl_try_claim_box(ctl, done, gdone);
        s_skip = skip;
        if (skip) { ctl->n_list = 0; ctl->n_glist = 0; }
    }
    __syncthreads();
    if (s_skip) {
        /* A REFUSED POST ON A LAYER THE TAIL HOLDS IS FATAL, NOT FREE. It used to be free: every
         * expert had an address on the rank card, so a refused mailbox meant "the card computes this
         * pass itself" -- slower, correct. It is NOT free once the host pool is netted for the
         * tail's experts: their bytes are in the slab and nowhere else, the table's entry for them
         * is null by construction (issue.cpp, table_refresh), and a GEMM that ran their runs would
         * read that null.
         *
         * So their runs are dropped here, which makes the pass harmless, and the step is declared
         * unrecoverable: the host stops the engine with the layer named (Ctx::ct_poll). The
         * alternative, computing those rows from a weight that is not there, is a wrong answer --
         * and a wrong answer is worse than a stop, which is the whole contract of this tail. */
        if (!gmap) return;
        int c0 = 0, cnt = 0, mine = 0;
        if (tid < ne) {
            c0   = eoff[tid];
            cnt  = eoff[tid + 1] - c0;
            mine = cnt > 0 && gmap[(size_t)layer * rad::kCtMaxNe + tid] >= 0;
        }
        int n_mine = 0;
        ct_scan(mine, s_w, &n_mine);
        if (n_mine == 0) return;    /* nothing the tail holds had a row: the card's pass is whole */
        for (int i = tid; i < T; i += blockDim.x) s_tmp[i] = sorted[i];
        int vt = 0;
        const int pre = ct_scan(mine ? 0 : cnt, s_w, &vt);
        if (tid < ne) eoff[tid] = pre;
        if (tid == 0) eoff[ne] = vt;
        if (cnt > 0 && !mine)
            for (int i = 0; i < cnt; ++i) sorted[pre + i] = s_tmp[c0 + i];
        if (tid == 0) {
            __hip_atomic_store(&host_st->err_layer, layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&host_st->declined, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    for (int i = tid; i < T; i += blockDim.x) s_tmp[i] = sorted[i];
    if (tid == 0) s_ok = map != nullptr && eoff[ne] == T;
    int c0 = 0, cnt = 0, host = 0, gts = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map && pools.n > 0) {
            host = 1;
            for (int k = 0; k < 4; ++k) {
                void* const* ent = (void* const*)__hip_atomic_load(
                    (uint64_t*)&map[(size_t)tid * 4 + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!ent) { host = 0; break; }
                p[k] = (uint64_t)(uintptr_t)*ent;
                if (!ct_in_pool(p[k], pools)) { host = 0; break; }
            }
        }
        /* The tail card's, if it holds this expert's slab slot -- decided from the slot map ALONE,
         * not from the pool. `host` says "the rank's card can serve this expert where it lies", and
         * that is now false for the experts the tail was given: their bytes are in the tail's slab
         * and nowhere else, so an expert the tail holds must leave the card's runs whether or not
         * the pool still has a copy of it (docs/GPU-TAIL.md, "the memory trade"). `gmap` is null
         * with the tail off, so this arm is unreachable then. */
        if (cnt > 0 && gmap)
            gts = gmap[(size_t)layer * rad::kCtMaxNe + tid] >= 0;
    }
    __syncthreads();
    if (!s_ok) { host = 0; gts = 0; }
    /* `cap` is the CPU arm's own share (RADIANCE_CPU_TAIL_MAX, and 0 with the CPU arm off): the
     * first `cap` host experts in expert order are its candidates, exactly as before the tail
     * existed, so a tail-only configuration (`cap == 0`) leaves the CPU arm nothing. */
    int n_host = 0;
    const int hpos = ct_scan(host, s_w, &n_host);
    const int cpu = host && !gts && rows <= rad::kCtCpuRows && T <= rad::kCtCpuSlots &&
                    hpos < cap && hpos < rad::kCtMaxJobs;
    /* `box->jobs` is read by the merge's fallback, and both arms need an entry there: if together
     * they want more than it holds, NOTHING is offloaded this pass. No list, no job, no sequence:
     * the card computes every row, which is the same contract as a skipped claim, and neither arm
     * is ever left holding a mailbox it cannot service. */
    int nj_tot = 0, ng_tot = 0;
    ct_scan(cpu, s_w, &nj_tot);
    ct_scan(gts, s_w, &ng_tot);
    if (tid == 0 && nj_tot + ng_tot > rad::kCtMaxJobs) s_skip = 1;
    __syncthreads();
    if (s_skip) { if (tid == 0) { ctl->n_list = 0; ctl->n_glist = 0; } return; }
    /* Three prefixes over one block: the rows that stay on the card, the CPU arm's, the tail's. The
     * tail's block follows the CPU arm's, so a tail expert's rows are contiguous in the plane and
     * the down GEMM's stores are the merge's rows (gputail.cpp checks that at every mailbox). */
    const int offloaded = cpu || gts;
    int vt = 0, ct_tot = 0, gt_tot = 0;
    const int vpre = ct_scan(offloaded ? 0 : cnt, s_w, &vt);
    const int cpre = ct_scan(cpu ? cnt : 0, s_w, &ct_tot);
    const int gpre = ct_scan(gts ? cnt : 0, s_w, &gt_tot);
    int nj = 0, ng = 0;
    const int jc = ct_scan(cpu ? 1 : 0, s_w, &nj);
    const int jg = ct_scan(gts ? 1 : 0, s_w, &ng);
    const int n_all = nj + ng;
    if (check) {
        /* Nothing moves: both arms name the rows where the card writes them too. */
    } else if (n_all > 0) {
        if (tid < ne) eoff[tid] = vpre;
        if (tid == 0) eoff[ne] = vt;
        if (cnt > 0 && !offloaded)
            for (int i = 0; i < cnt; ++i) sorted[vpre + i] = s_tmp[c0 + i];
    }
    const int row0 = check ? c0 : vt + cpre;
    const int grow0 = check ? c0 : vt + ct_tot + gpre;
    if (cpu) {
        box->jobs[jc] = { p[0], p[1], p[2], p[3], tid & 1, row0, cnt, 0, 0, { 0 } };
        for (int i = 0; i < cnt; ++i) {
            if (!check) sorted[row0 + i] = s_tmp[c0 + i];
            box->slot[row0 + i] = s_tmp[c0 + i];
            ctl->list[cpre + i] = row0 + i;
        }
    }
    if (gts) {
        /* The same job with the host addresses, marked as the tail's: the CPU workers skip it by
         * `kind`, and the merge's fallback recomputes it from exactly these addresses if the tail
         * card does not answer. */
        box->jobs[nj + jg] = { p[0], p[1], p[2], p[3], tid & 1, grow0, cnt, 0,
                               host ? rad::kCtJobTail : rad::kCtJobTailOnly, { 0 } };
        for (int i = 0; i < cnt; ++i) {
            const int f = s_tmp[c0 + i];
            if (!check) sorted[grow0 + i] = gather_mode ? -1 : f;
            box->slot[grow0 + i] = f;
            ctl->glist[gpre + i] = grow0 + i;
            gbox->slot[gpre + i] = f;
            gbox->row[gpre + i] = grow0 + i;
            if (gather_mode && ew)
                gbox->ew[gpre + i] = ew_f32 ? ((const float*)ew)[f] : ct_bf(((const uint16_t*)ew)[f]);
        }
    }
    /* The tail's offsets, for EVERY expert of the layer: an expert the tail does not hold must
     * carry its predecessor's count (that zero-length run is what keeps it out of the launch), and a
     * pass with no tail rows at all must say so with a zero row count rather than leave the previous
     * mailbox's geometry in place. */
    if (gbox && gt_tot > 0) {
        if (tid < ne) gbox->off[tid] = gpre;
        if (tid == 0) gbox->off[ne] = gt_tot;
    }
    if (tid == 0) {
        ctl->n_list = nj > 0 ? ct_tot : 0;
        ctl->n_glist = ng > 0 ? gt_tot : 0;
        /* The tail's diagnosis, from inside the pass that decides (see GtBox). */
        if (gbox) {
            ++gbox->seen_pass;
            gbox->seen_host += (uint32_t)n_host;
            gbox->seen_tail += (uint32_t)ng_tot;
            gbox->seen_rows += (uint32_t)gt_tot;
            /* A QUIET PASS: no expert of this layer-pass resolved to the tail card. Counted, because
             * that is the number that says whether a mailbox is dense. */
            if (gt_tot == 0) ++gbox->seen_quiet;
        }
    }
    if (n_all > 0) {
        /* The pass's activation rows: n_embd int8 codes and n_as f32 scales each. Both arms gather
         * from these, so the copy happens for either. */
        const int nq = rows * n_embd / 16;
        for (int i = tid; i < nq; i += blockDim.x)
            ((uint4*)box->aq)[i] = ((const uint4*)aq)[i];
        for (int i = tid; i < rows * n_as; i += blockDim.x) box->as[i] = as[i];
        if (tid == 0) {
            box->n_jobs = n_all; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
            box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
            if (gbox) {
                gbox->layer = layer; gbox->n_reg = ne; gbox->top_k = top_k; gbox->rows = rows;
                gbox->n_embd = n_embd; gbox->a_group = n_embd / n_as;
                gbox->wq0 = wq0; gbox->wq1 = wq1; gbox->wmax = wmax; gbox->n_rows = gt_tot;
                gbox->gather_mode = gather_mode;
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && n_all > 0) {
        /* THE LAYER-PASS, ON THE CARD'S CLOCK, from two kernels' stamps: this pass's publish and the
         * one before it. It is the window a mailbox has to fit inside (CtCtl, and the note there on
         * why nothing here is timed inside a single kernel). */
        const uint64_t now_pub = wall_clock64();
        if (ctl->gpass_last) ctl->gpass_ticks += now_pub - ctl->gpass_last;
        ctl->gpass_last = now_pub;
        ctl->gpub = now_pub;
        ++ctl->gpass_n;
        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
        ctl->ctr = s;
        const uint32_t fl = (nj > 0 ? 1u : 0u) | ((gbox && gt_tot > 0) ? 2u : 0u);
        __hip_atomic_store(&ctl->in_flight, fl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        /* The CPU arm's mailbox, published only when this pass has rows FOR the CPU arm. An armed
         * arm with `cap = 0` claims no expert, and publishing to it costs a wake of its whole pool
         * (17,880 times in one run) for nothing. `ct_ctl_try_claim_box` no longer waits for `done`
         * when `n_list == 0`, so a quiet CPU arm blocks nothing. */
        if (nj > 0)
            __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        /* The tail card's mailbox, published after the same fence -- AND ONLY WHEN IT HAS ROWS.
         * `gbox->seq` is what wakes the worker, and the worker is a host thread sharing the rank's
         * single-threaded step loop: publishing a pass with no tail rows costs a wake (through the
         * worker's 20-200 us backoff) and a dispatch that returns "nothing to do", ~4.4 times a
         * token at this model's routing (17,960 publications in one four-request run). A pass with no
         * tail rows is not a mailbox: ct_merge_k does not wait for one (it requires n_glist > 0) and
         * ct_ctl_try_claim_box accepts the box back without the tail's word. */
        if (gbox && gt_tot > 0)
            __hip_atomic_store(&gbox->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(kPostThreads) void ct_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::CtPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax, rad::GtBox* gbox,
    const uint32_t* gdone, rad::CtStats* host_st, const void* ew, int ew_f32, int gather_mode) {
    ct_post_body(eoff, sorted, T, ne, map, pools, aq, as, rows, n_embd, n_as, top_k, cap, check,
                 box, done, ctl, layer, wq0, wq1, wmax, gbox, gdone, host_st, ew, ew_f32,
                 gather_mode);
}

__global__ __launch_bounds__(kPostThreads) void r4dchain_ct_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::CtPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax, rad::GtBox* gbox,
    const uint32_t* gdone, rad::CtStats* host_st, const void* ew, int ew_f32, int gather_mode) {
    rad_chain_wait();
    ct_post_body(eoff, sorted, T, ne, map, pools, aq, as, rows, n_embd, n_as, top_k, cap, check,
                 box, done, ctl, layer, wq0, wq1, wmax, gbox, gdone, host_st, ew, ew_f32,
                 gather_mode);
    rad_chain_done();
}

constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks = rad::kCtMergeBlocks;

__device__ __forceinline__ int ct_dot16(uint4 a, uint4 w) {
    const uint32_t av[4] = { a.x, a.y, a.z, a.w }, wv[4] = { w.x, w.y, w.z, w.w };
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += (int)(int8_t)(av[i] >> (8 * k)) * (int)(int8_t)(wv[i] >> (8 * k));
    return s;
}

/* The on-card fallback for one job: the CPU's arithmetic (gate_up, bf16, silu x up, bf16, FWHT128,
 * int8 per 128, down, bf16) by one block, reading the weights over the link. Only after a timeout. */
__device__ void ct_fallback_job(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                uint16_t* edn, int n_embd, unsigned char* lds) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0, wmax = box->wmax;
    const int nr = jb.n, top_k = box->top_k, ag = box->a_group, n_as = n_embd / ag;
    const int ash = ag == 256 ? 1 : 0, nb = n_embd / 128, nbk = fc / 128;
    int8_t* s_a = (int8_t*)lds;                                   /* [16][kCtFbEmbd] */
    float*  s_v = (float*)lds;                                    /* [16][kCtFbFf], after phase 1 */
    int8_t* s_q = (int8_t*)(lds + rad::kCtCpuRows * rad::kCtFbEmbd);   /* [16][kCtFbFf] */
    float*  s_as = (float*)(s_q + rad::kCtCpuRows * rad::kCtFbFf);     /* [16][20] */
    float*  s_qs = s_as + rad::kCtCpuRows * (rad::kCtFbEmbd / 128);    /* [16][kCtFbFf / 128] */
    for (int r = 0; r < nr; ++r) {
        const int t = box->slot[jb.row0 + r] / top_k;
        const uint4* src = (const uint4*)(box->aq + (size_t)t * n_embd);
        for (int i = tid; i < n_embd / 16; i += nt) ((uint4*)(s_a + r * rad::kCtFbEmbd))[i] = src[i];
        for (int i = tid; i < n_as; i += nt) s_as[r * (rad::kCtFbEmbd / 128) + i] = box->as[t * n_as + i];
    }
    __syncthreads();
    const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
    const uint16_t* WS = (const uint16_t*)(uintptr_t)jb.gus;
    for (int o = tid; o < 2 * fc; o += nt) {
        float acc[rad::kCtCpuRows];
#pragma unroll
        for (int r = 0; r < rad::kCtCpuRows; ++r) acc[r] = 0.f;
        for (int b = 0; b < nb; ++b) {
            int id[rad::kCtCpuRows];
#pragma unroll
            for (int r = 0; r < rad::kCtCpuRows; ++r) id[r] = 0;
            for (int c = 0; c < 8; ++c) {
                const uint4 w16 = *(const uint4*)(W + (size_t)o * n_embd + b * 128 + c * 16);
#pragma unroll
                for (int r = 0; r < rad::kCtCpuRows; ++r)
                    if (r < nr) id[r] += ct_dot16(*(const uint4*)(s_a + r * rad::kCtFbEmbd + b * 128 + c * 16), w16);
            }
            const float ws = ct_bf(WS[(size_t)o * nb + b]);
#pragma unroll
            for (int r = 0; r < rad::kCtCpuRows; ++r)
                if (r < nr) acc[r] += (float)id[r] * (s_as[r * (rad::kCtFbEmbd / 128) + (b >> ash)] * ws);
        }
        const int col = (o / fc) * wmax + (o % fc);
        for (int r = 0; r < nr; ++r)
            fb[(size_t)(blockIdx.x * rad::kCtCpuRows + r) * (2 * rad::kCtFbFf) + col] = ct_bf(ct_f2bf(acc[r]));
    }
    __syncthreads();
    /* silu x up, rotation and quantiser, one thread a (row, 128-block). */
    for (int p = tid; p < nr * nbk; p += nt) {
        const int r = p / nbk, b0 = (p % nbk) * 128;
        const float* g = fb + (size_t)(blockIdx.x * rad::kCtCpuRows + r) * (2 * rad::kCtFbFf);
        float* v = s_v + r * rad::kCtFbFf + b0;
        for (int i = 0; i < 128; ++i) {
            const float gt = g[b0 + i], up = g[wmax + b0 + i];
            v[i] = ct_bf(ct_f2bf(gt / (1.0f + __expf(-gt)) * up));
        }
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = fminf(fmaxf(v[i] * inv, -127.f), 127.f);
            s_q[r * rad::kCtFbFf + b0 + i] = (int8_t)__float2int_rn(c);
        }
        /* The stride is the TILE's width, never a literal: s_qs is [kCtCpuRows][kCtFbFf / 128], and
         * a 3 here outlived kCtFbFf 384 -- every row after the first then wrote its scales into the
         * next row's slots and the last row ran past the region (the 640-column tile this tail
         * widened to is the case that reads it). */
        s_qs[r * (rad::kCtFbFf / 128) + b0 / 128] = sc;
    }
    __syncthreads();
    const int8_t* D = (const int8_t*)(uintptr_t)jb.dn;
    const uint16_t* DS = (const uint16_t*)(uintptr_t)jb.dns;
    for (int o = tid; o < n_embd; o += nt) {
        float acc[rad::kCtCpuRows];
#pragma unroll
        for (int r = 0; r < rad::kCtCpuRows; ++r) acc[r] = 0.f;
        for (int b = 0; b < nbk; ++b) {
            int id[rad::kCtCpuRows];
#pragma unroll
            for (int r = 0; r < rad::kCtCpuRows; ++r) id[r] = 0;
            for (int c = 0; c < 8; ++c) {
                const uint4 w16 = *(const uint4*)(D + (size_t)o * fc + b * 128 + c * 16);
#pragma unroll
                for (int r = 0; r < rad::kCtCpuRows; ++r)
                    if (r < nr) id[r] += ct_dot16(*(const uint4*)(s_q + r * rad::kCtFbFf + b * 128 + c * 16), w16);
            }
            const float ws = ct_bf(DS[(size_t)o * nbk + b]);
#pragma unroll
            for (int r = 0; r < rad::kCtCpuRows; ++r)
                if (r < nr) acc[r] += (float)id[r] * (s_qs[r * (rad::kCtFbFf / 128) + b] * ws);
        }
        for (int r = 0; r < nr; ++r) edn[(size_t)(jb.row0 + r) * n_embd + o] = ct_f2bf(acc[r]);
    }
    __syncthreads();
}

/* The tile's three regions (s_a, s_q, s_as+s_qs), with s_qs's width the tile's own. The merge's
 * scalars are separate __shared__ arrays below, so they are not in this number -- but the budget
 * they share with it is checked against the protocol's formula, which counts both, and the two
 * figures must agree: a stride written twice is how the s_qs region came to be 128 bytes short. */
constexpr int kFbLds = rad::kCtCpuRows * rad::kCtFbEmbd + rad::kCtCpuRows * rad::kCtFbFf +
                       4 * rad::kCtCpuRows * (rad::kCtFbEmbd / 128 + rad::kCtFbFf / 128);
constexpr int kFbScalars = 4 + 3 * (kMergeThreads / 32) * 8;
static_assert(kFbLds + kFbScalars == rad::tail_fb_tile_lds(kMergeThreads),
              "kFbLds disagrees with tail_limits.h's tile: one of the two widths was written twice");
static_assert(rad::tail_fb_tile_fits(kMergeThreads),
              "the fallback tile exceeds a block's 64 KiB of LDS on this merge's thread count");

__device__ __forceinline__ void ct_merge_body(rad::CtCtl* ctl, const uint32_t* done,
                                              const uint32_t* gdone,
                                              const uint16_t* plane, uint16_t* edn,
                                              int n_embd, int check,
                                              rad::CtStats* host_st,
                                              const rad::CtBox* box, float* fb,
                                              rad::GtCheck* gchk,
                                              unsigned long long limit,
                                              int max_timeouts) {
    const int n = ctl->n_list;
    const int n_g = ctl->n_glist;
    if (n <= 0 && n_g <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    __shared__ double s_d2[kMergeThreads / 32], s_r2[kMergeThreads / 32], s_mx[kMergeThreads / 32];
    __shared__ __attribute__((aligned(16))) unsigned char s_lds[kFbLds];
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            /* Block 0 waits for both arms of this mailbox and tells the others, so every block
             * takes the same path. The CPU word first (it is the older producer); the tail card's
             * only exists when the GPU tail is on. */
            const uint64_t t0 = wall_clock64();
            uint64_t t1 = t0;
            /* THE SAME GUARD FOR THE CPU ARM'S WORD, and for the same reason: `done` advances only
             * when a CPU worker claims the box, and an UNARMED CPU arm (`RADIANCE_CPU_TAIL` unset)
             * now starts no workers at all -- they were seven host threads burning two cores to
             * serve nothing. Without this guard every mailbox the TAIL
             * serves waits for a word no one will write: measured as three 2000 ms watchdogs on a
             * 3-mailbox run, after which the CPU arm switched itself off and the check pass never
             * compared a row. `n_list == 0` means no CPU worker was handed this mailbox, so there
             * is nothing to wait for. */
            if (ctl->n_list > 0) {
                while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                    t1 = wall_clock64();
                    if (t1 - t0 > limit) { ok = 0; break; }
                    __builtin_amdgcn_s_sleep(8);
                }
            }
            __hip_atomic_fetch_add(&host_st->cwait_ticks, (unsigned long long)(t1 - t0),
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            /* THE GUARD: a layer with no tail jobs must not enter a wait at all. `gdone` is a
             * publish-per-mailbox word, so waiting on it for a mailbox the tail card was never
             * handed spins until the watchdog: the word only advances when the worker serves a
             * mailbox, and with `n_glist == 0` there is nothing for it to serve. Every layer-pass
             * then pays a wait for work that does not exist -- a per-layer constant that has
             * nothing to do with the tail's own cost. */
            if (ok && gdone && ctl->n_glist > 0) {
                /* THE POLL IS COUNTED, AND THE ONLY CLOCK HERE IS SUBTRACTED AGAINST THE POST'S
                 * STAMP. Clocking the loop with two reads of its own was wrong twice over: the read
                 * before it and the read after it are one value to the compiler (a pure intrinsic),
                 * so the wait measured 0.0 us however long it was -- and the fetch_add that carried
                 * it was a system-scope RMW into pinned host memory, a coherent round trip a pass for
                 * a counter only the close reads. See CtCtl's note. */
                const uint64_t tpub = ctl->gpub;
                const uint64_t g0 = wall_clock64();
                uint64_t g1 = g0;
                unsigned int spins = 0;
                while (__hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                    ++spins;
                    g1 = wall_clock64();
                    if (g1 - t0 > limit) { ok = 0; break; }
                    __builtin_amdgcn_s_sleep(8);
                }
                ctl->gwindow_ticks += g0 - tpub;
                ctl->gmerge_spins += (unsigned long long)spins;
                ++ctl->gmerge_n;
                t1 = g1;
            }
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                /* Leave `ctl->in_flight = 1` so subsequent `ct_post_k` calls skip offloading until
                 * the late arm finishes this mailbox and publishes its done word. */
                const unsigned long long t = ++ctl->st.timeouts;
                __hip_atomic_store(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->fallback_jobs, (uint32_t)box->n_jobs, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->wait_ticks, (unsigned long long)(t1 - t0), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->timeouts, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (t >= (unsigned long long)max_timeouts) {
                    __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    const int w64 = n_embd / 4;
    if (!s_ok) {
        /* Late: in check mode the card already computed every row; otherwise recompute the jobs the
         * mailbox carries -- BOTH arms' jobs, since each carries the expert's host addresses, which
         * is what makes a late tail yield the CPU arm's arithmetic instead of the tail's rows. */
        if (check) return;
        const int nj = box->n_jobs;
        for (int j = blockIdx.x; j < nj; j += gridDim.x) {
            const rad::CtJob jb = box->jobs[j];
            /* A NETTED expert has no host copy left to recompute from (kCtJobTailOnly): the pool
             * was sized net of the tail, so these rows exist only in the tail's slab. There is
             * nothing to fall back to, so the step is unrecoverable -- say so once, switch the
             * engine off, and let the host stop rather than serve a row nobody computed. */
            if (jb.kind >= rad::kCtJobTailOnly) {
                if (threadIdx.x == 0) {
                    __hip_atomic_store(&host_st->unbacked, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                continue;
            }
            /* A JOB IS AN EXPERT, AND AN EXPERT CAN OWN MORE ROWS THAN THE FALLBACK'S TILE holds in
             * one go: `cnt` is however many of the pass's rows routed to it, up to the mailbox's
             * whole row count. The tile is kCtCpuRows, so a wider job is recomputed in sub-tiles of
             * it -- `fb` and `edn` are indexed by the row's own absolute position, so shifting row0
             * is all a sub-tile needs. Without this the fallback read and wrote past its LDS tile
             * (acc[16], s_a[16][..]) on the first prefill that timed out. */
            for (int r0 = 0; r0 < jb.n; r0 += (int)rad::kCtCpuRows) {
                rad::CtJob sub = jb;
                sub.row0 = jb.row0 + r0;
                sub.n = jb.n - r0 < (int)rad::kCtCpuRows ? jb.n - r0 : (int)rad::kCtCpuRows;
                ct_fallback_job(box, sub, fb, edn, n_embd, s_lds);
            }
        }
        return;
    }
    if (!check) {
        for (int r = blockIdx.x; r < n + n_g; r += gridDim.x) {
            const int row = r < n ? ctl->list[r] : ctl->glist[r - n];
            const uint64_t* src = (const uint64_t*)(plane + (size_t)row * n_embd);
            uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
            for (int w = threadIdx.x; w < w64; w += blockDim.x)
                dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    /* Check: one block (the launcher's grid), the two arms against the card's own rows, each into
     * its OWN accumulator: the CPU arm's residual stays in CtStats and the tail's goes to GtCheck,
     * so a wrong tail cannot be averaged into the CPU arm's number (gputail.cpp applies the
     * threshold, and it is the tail's number it judges). */
    for (int pass = 0; pass < 2; ++pass) {
        const int cnt = pass ? n_g : n;
        const int32_t* lst = pass ? ctl->glist : ctl->list;
        if (cnt > 0) {
            double d2 = 0, r2 = 0, mx = 0;
            for (int r = 0; r < cnt; ++r) {
                const int row = lst[r];
                const uint16_t* src = plane + (size_t)row * n_embd;
                const uint16_t* ref = edn + (size_t)row * n_embd;
                for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
                    const uint16_t a = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    const float fa = __uint_as_float((uint32_t)a << 16);
                    const float fb2 = __uint_as_float((uint32_t)ref[i] << 16);
                    const double d = (double)fa - (double)fb2;
                    d2 += d * d;
                    r2 += (double)fb2 * fb2;
                    if (fabs(d) > mx) mx = fabs(d);
                }
            }
            for (int o = warpSize / 2; o > 0; o >>= 1) {
                d2 += __shfl_down(d2, o, warpSize);
                r2 += __shfl_down(r2, o, warpSize);
                mx = fmax(mx, __shfl_down(mx, o, warpSize));
            }
            const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
            if (lane == 0) { s_d2[wave] = d2; s_r2[wave] = r2; s_mx[wave] = mx; }
            __syncthreads();
            if (threadIdx.x == 0) {
                for (int w = 1; w < (int)(blockDim.x / warpSize); ++w) {
                    d2 += s_d2[w]; r2 += s_r2[w]; mx = fmax(mx, s_mx[w]);
                }
                if (pass == 0) {
                    rad::CtStats& st = ctl->st;
                    st.sum_d2 += d2;
                    st.sum_r2 += r2;
                    if (mx > st.max_abs) st.max_abs = mx;
                    st.checked_rows += (unsigned long long)cnt;
                    __hip_atomic_store(&host_st->sum_d2, st.sum_d2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&host_st->sum_r2, st.sum_r2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&host_st->max_abs, st.max_abs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&host_st->checked_rows, st.checked_rows, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                } else if (gchk) {
                    /* Pinned host memory, read by the host at the close: system-scope stores, the
                     * same discipline the CPU arm's counters already use. */
                    __hip_atomic_store(&gchk->sum_d2, gchk->sum_d2 + d2, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&gchk->sum_r2, gchk->sum_r2 + r2, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&gchk->max_abs, fmaxf(gchk->max_abs, (float)mx), __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&gchk->rows, gchk->rows + (unsigned long long)cnt, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&gchk->seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kMergeThreads) void ct_merge_k(rad::CtCtl* ctl, const uint32_t* done,
                                                          const uint32_t* gdone,
                                                          const uint16_t* plane, uint16_t* edn,
                                                          int n_embd, int check,
                                                          rad::CtStats* host_st,
                                                          const rad::CtBox* box, float* fb,
                                                          rad::GtCheck* gchk,
                                                          unsigned long long limit,
                                                          int max_timeouts) {
    ct_merge_body(ctl, done, gdone, plane, edn, n_embd, check, host_st, box, fb, gchk, limit,
                  max_timeouts);
}

__global__ __launch_bounds__(kMergeThreads) void r4dchain_ct_merge_k(
    rad::CtCtl* ctl, const uint32_t* done, const uint32_t* gdone, const uint16_t* plane,
    uint16_t* edn, int n_embd, int check, rad::CtStats* host_st, const rad::CtBox* box, float* fb,
    rad::GtCheck* gchk, unsigned long long limit, int max_timeouts) {
    rad_chain_wait();
    ct_merge_body(ctl, done, gdone, plane, edn, n_embd, check, host_st, box, fb, gchk, limit,
                  max_timeouts);
    rad_chain_done();
}

/* Fused D2H link copy (128 threads, 16 uint4 loads in flight = 32 KiB BDP, matching aql_copy_link)
 * plus system-scope publish of gdone: eliminates one full kernel launch and HSA barrier per pass. */
__global__ __launch_bounds__(128) void gt_copy_pub_k(uint4* __restrict__ dst,
                                                     const uint4* __restrict__ src, uint64_t n16,
                                                     uint32_t* done, uint32_t seq) {
    constexpr int kDepth = 16;
    uint64_t i = threadIdx.x;
    for (; i + (uint64_t)(kDepth - 1) * 128 < n16; i += (uint64_t)kDepth * 128) {
        uint4 v[kDepth];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) v[k] = src[i + (uint64_t)k * 128];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) dst[i + (uint64_t)k * 128] = v[k];
    }
    if (i < n16) {
        uint4 v[kDepth];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const uint64_t j = i + (uint64_t)k * 128;
            v[k] = src[j < n16 ? j : n16 - 1];
        }
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const uint64_t j = i + (uint64_t)k * 128;
            if (j < n16) dst[j] = v[k];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_store(done, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* On-tail-GPU weighted top-k partial gather in native bf16 + optional fused last-block gdone
 * publish. Reduces `y_out` [ng, n_embd] into `n_tok` per-token bf16 partial sums directly into
 * pinned host `plane`, then publishes `gdone` (when non-null) once all blocks finish. */
__device__ __forceinline__ void gt_gather_pub_body(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd,
    uint32_t* done_cnt, uint32_t* gdone, uint32_t* gdone_peer, uint32_t seq) {
    constexpr int kMaxSlots = 32;
    __shared__ uint16_t s_ridx[kMaxSlots];
    __shared__ float    s_w[kMaxSlots];
    const int tid = threadIdx.x;

    for (int u = blockIdx.x; u < n_tok; u += gridDim.x) {
        const int p0 = tok_off[u];
        const int p1 = tok_off[u + 1];
        const int cnt = p1 - p0;
        const int cached = cnt <= kMaxSlots ? cnt : 0;
        if (tid < cached) {
            s_ridx[tid] = tok_ridx[p0 + tid];
            s_w[tid] = tok_w[p0 + tid];
        }
        __syncthreads();

        /* BF16 output: 8 cols (uint4 = 16 B) per thread -> 512 B coalesced PCIe bursts. */
        uint16_t* dst = plane + (size_t)u * n_embd;
        for (int c = tid * 8; c < n_embd; c += 128 * 8) {
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (int k = 0; k < cnt; ++k) {
                const int r = cached ? (int)s_ridx[k] : (int)tok_ridx[p0 + k];
                const float w = cached ? s_w[k] : tok_w[p0 + k];
                const uint4 v = *(const uint4*)(y_out + (size_t)r * n_embd + c);
                const uint32_t d[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a[2 * q]     += w * ct_bf((uint16_t)(d[q] & 0xFFFFu));
                    a[2 * q + 1] += w * ct_bf((uint16_t)(d[q] >> 16));
                }
            }
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint16_t lo = ct_f2bf(a[2 * q]);
                const uint16_t hi = ct_f2bf(a[2 * q + 1]);
                o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *(uint4*)(dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    }

    __threadfence_system();
    __syncthreads();
    if ((gdone || gdone_peer) && tid == 0) {
        if (gridDim.x == 1) {
            if (gdone_peer)
                __hip_atomic_store(gdone_peer, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (gdone)
                __hip_atomic_store(gdone, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
            const unsigned prev =
                __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == gridDim.x) {
                __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (gdone_peer)
                    __hip_atomic_store(gdone_peer, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (gdone)
                    __hip_atomic_store(gdone, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

__global__ __launch_bounds__(128) void gt_gather_pub_k(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd,
    uint32_t* done_cnt, uint32_t* gdone, uint32_t* gdone_peer, uint32_t seq) {
    gt_gather_pub_body(plane, y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd, done_cnt, gdone,
                       gdone_peer, seq);
}

__global__ __launch_bounds__(128) void r4dchain_gt_gather_pub_k(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd,
    uint32_t* done_cnt, uint32_t* gdone, uint32_t* gdone_peer, uint32_t seq) {
    rad_chain_wait();
    gt_gather_pub_body(plane, y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd, done_cnt, gdone,
                       gdone_peer, seq);
    rad_chain_done();
}

/* Rank-card post-gather merge: waits for the tail GPU's partial sums (extending the overlap window
 * by sh_down + moe_gather) and adds the n_tok reduced rows directly into `dst` (w.h.x / w.moe). */
__device__ __forceinline__ void ct_merge_add_body(
    rad::CtCtl* ctl, const uint32_t* gdone, const rad::GtOutMeta* gmeta, const void* plane,
    uint16_t* dst, int n_embd, rad::CtStats* host_st, unsigned long long limit, int max_timeouts) {
    const int n_g = ctl->n_glist;
    if (n_g <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            const uint64_t tpub = ctl->gpub;
            const uint64_t g0 = wall_clock64();
            uint64_t g1 = g0;
            unsigned int spins = 0;
            if (gdone) {
                while (__hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                    ++spins;
                    g1 = wall_clock64();
                    if (g1 - g0 > limit) { ok = 0; break; }
                    __builtin_amdgcn_s_sleep(8);
                }
            }
            ctl->gwindow_ticks += g0 - tpub;
            ctl->gmerge_spins += (unsigned long long)spins;
            ++ctl->gmerge_n;
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                const unsigned long long t = ++ctl->st.timeouts;
                __hip_atomic_store(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->wait_ticks, (unsigned long long)(g1 - g0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->timeouts, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->unbacked, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                (void)max_timeouts;
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    if (!s_ok || !gmeta) return;

    __shared__ int s_ntok, s_tok;
    if (threadIdx.x == 0)
        s_ntok = (int)__hip_atomic_load(&gmeta->n_tok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    const int n_tok = s_ntok;
    const int w4 = n_embd / 4;

    for (int u = blockIdx.x; u < n_tok; u += gridDim.x) {
        if (threadIdx.x == 0)
            s_tok = (int)__hip_atomic_load(&gmeta->tok[u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        const int t = s_tok;
        uint64_t* dst64 = (uint64_t*)(dst + (size_t)t * n_embd);
        const uint64_t* src64 = (const uint64_t*)((const uint16_t*)plane + (size_t)u * n_embd);
        for (int w = threadIdx.x; w < w4; w += blockDim.x) {
            const uint64_t sv = __hip_atomic_load(src64 + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t dv = dst64[w];
            uint64_t out = 0ull;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t a = (uint16_t)((dv >> (16 * k)) & 0xFFFFu);
                const uint16_t b = (uint16_t)((sv >> (16 * k)) & 0xFFFFu);
                const uint16_t s = ct_f2bf(ct_bf(a) + ct_bf(b));
                out |= ((uint64_t)s) << (16 * k);
            }
            dst64[w] = out;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kMergeThreads) void ct_merge_add_k(
    rad::CtCtl* ctl, const uint32_t* gdone, const rad::GtOutMeta* gmeta, const void* plane,
    uint16_t* dst, int n_embd, rad::CtStats* host_st, unsigned long long limit, int max_timeouts) {
    ct_merge_add_body(ctl, gdone, gmeta, plane, dst, n_embd, host_st, limit, max_timeouts);
}

__global__ __launch_bounds__(kMergeThreads) void r4dchain_ct_merge_add_k(
    rad::CtCtl* ctl, const uint32_t* gdone, const rad::GtOutMeta* gmeta, const void* plane,
    uint16_t* dst, int n_embd, rad::CtStats* host_st, unsigned long long limit, int max_timeouts) {
    rad_chain_wait();
    ct_merge_add_body(ctl, gdone, gmeta, plane, dst, n_embd, host_st, limit, max_timeouts);
    rad_chain_done();
}

/* THE TAIL'S PUBLISH, ON THE CARD. The worker used to publish the tail's done word itself, after
 * `rad_stream_sync` returned -- and on this rig that sync's sleep-and-wake costs ~90 us a pass over
 * the enqueued work it waits for (measured: a pass's stream is 244.5 us and the sync around it
 * 329.3 at RADIANCE_AQL_PROFILE=1; the clean pair is ~220 and ~312). The merge reads the done word
 * on the rank card, so the host was in the path only for the wait. One thread, one packet, last on
 * the pass's stream: the merge now sees the word the instant the card's own work is complete, and
 * whatever the host spends afterwards is off the token's critical path. */
__global__ void ct_tail_pub_k(uint32_t* done, uint32_t seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(done, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace

extern "C" int rad_ct_wall_clock_khz(int device) {
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) == hipSuccess &&
        khz > 0)
        return khz;
    return 100000;
}

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int T, int ne, void* const* map,
                                  rad::CtPools pools, const int8_t* aq, const float* as, int rows,
                                  int n_embd, int n_as, int top_k, int cap, int check,
                                  rad::CtBox* box, const uint32_t* done, rad::CtCtl* ctl, int layer,
                                  int wq0, int wq1, int wmax, rad::GtBox* gbox,
                                  const uint32_t* gdone, rad::CtStats* host_st, const void* ew,
                                  int ew_f32, int gather_mode, void* stream) {
    /* The pass's bound is the MAILBOX's tile, not the fallback's: a pass wider than this is one
     * `ct_post` never posted, and for a netted expert that pass has no address anywhere. The
     * fallback's own 16-row tile is the merge's, and a job wider than it is recomputed in as many
     * sub-tiles (ct_merge_k). */
    if (ne > kPostThreads || T > rad::kCtMaxSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || n_embd % 16)
        return -1;
    if (rad_dev_chain_enabled() && rows <= 16 && !check)
        hipLaunchKernelGGL(r4dchain_ct_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream,
                           eoff, sorted, T, ne, map, pools, aq, as, rows, n_embd, n_as, top_k, cap,
                           check, box, done, ctl, layer, wq0, wq1, wmax, gbox, gdone, host_st, ew,
                           ew_f32, gather_mode);
    else
        hipLaunchKernelGGL(ct_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream, eoff,
                           sorted, T, ne, map, pools, aq, as, rows, n_embd, n_as, top_k, cap, check,
                           box, done, ctl, layer, wq0, wq1, wmax, gbox, gdone, host_st, ew, ew_f32,
                           gather_mode);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_tail_pub(uint32_t* done, uint32_t seq, void* stream) {
    hipLaunchKernelGGL(ct_tail_pub_k, dim3(1), dim3(1), 0, (hipStream_t)stream, done, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_copy_pub(void* dst, const void* src, uint64_t bytes, uint32_t* done,
                               uint32_t seq, void* stream) {
    if (((uintptr_t)dst | (uintptr_t)src | (uintptr_t)bytes) & 15u) return -1;
    hipLaunchKernelGGL(gt_copy_pub_k, dim3(1), dim3(128), 0, (hipStream_t)stream, (uint4*)dst,
                       (const uint4*)src, bytes / 16, done, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_gather_pub(uint16_t* plane, const uint16_t* y_out, const int32_t* tok_off,
                                 const uint16_t* tok_ridx, const float* tok_w, int n_tok,
                                 int n_embd, uint32_t* done_cnt, uint32_t* gdone,
                                 uint32_t* gdone_peer, uint32_t seq, void* stream) {
    if (n_tok <= 0 || n_embd <= 0 || (n_embd % 8) != 0 || n_embd > rad::kCtMaxEmbd) return -1;
    const int cap = n_tok <= 16 ? n_tok : 32;
    const unsigned blocks = (unsigned)(n_tok < cap ? n_tok : cap);
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_gather_pub_k, dim3(blocks), dim3(128), 0,
                           (hipStream_t)stream, plane, y_out, tok_off, tok_ridx, tok_w, n_tok,
                           n_embd, done_cnt, gdone, gdone_peer, seq);
    else
        hipLaunchKernelGGL(gt_gather_pub_k, dim3(blocks), dim3(128), 0, (hipStream_t)stream, plane,
                           y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd, done_cnt, gdone,
                           gdone_peer, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint32_t* gdone,
                                   const uint16_t* plane, uint16_t* edn, int n_embd, int check,
                                   rad::CtStats* host_st, const rad::CtBox* box, float* fb,
                                   rad::GtCheck* gchk, unsigned long long limit, int max_timeouts,
                                   void* stream) {
    if (n_embd % 4 || n_embd > rad::kCtFbEmbd) return -1;
    if (rad_dev_chain_enabled() && !check)
        hipLaunchKernelGGL(r4dchain_ct_merge_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, done, gdone, plane, edn, n_embd, check,
                           host_st, box, fb, gchk, limit, max_timeouts);
    else
        hipLaunchKernelGGL(ct_merge_k, dim3(check ? 1 : kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, done, gdone, plane, edn, n_embd, check,
                           host_st, box, fb, gchk, limit, max_timeouts);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_add_launch(rad::CtCtl* ctl, const uint32_t* gdone,
                                       const rad::GtOutMeta* gmeta, const void* plane,
                                       uint16_t* dst, int n_embd, rad::CtStats* host_st,
                                       unsigned long long limit, int max_timeouts, void* stream) {
    if (n_embd % 64 || n_embd > rad::kCtMaxEmbd) return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_ct_merge_add_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, gdone, gmeta, plane, dst, n_embd, host_st,
                           limit, max_timeouts);
    else
        hipLaunchKernelGGL(ct_merge_add_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, gdone, gmeta, plane, dst, n_embd, host_st,
                           limit, max_timeouts);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
