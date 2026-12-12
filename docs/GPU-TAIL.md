# GPU tail: a second card as the experts' next home

The `gpu-tail` key on a fleet's model entry turns it on: a device index, 0-based, as `--device`/`cards:`
number them, unset for off. Without it nothing changes. It is off when the rank's own card is the only
GPU, and with it set the engine disables the CPU arm (the two are exclusive).

This document is the design plus the measurements taken on the rig it was built for: one R9700
(gfx1201, 34.2 GB) as rank 0 and one RX 6700 XT (gfx1031, 12.8 GB) as the tail, with the R9700's
host DRAM as the last rung. It is written before the integration is finished; see *Status*.

## Why a second card is a home and not a pipe

The CPU tail (`docs/CPU-TAIL.md`) wins because the CPU reads the same bytes from its own DRAM while
the card's zero-copy reads of scattered expert slices run below what the CPU gets. A second *GPU*
reading that same host pool over PCIe would gain nothing: it would use the same kind of link that is
already the bottleneck, over a narrower one.

What a second card has that a link does not is VRAM. So the tail card holds a **copy** of the
hottest experts the rank's card could not keep, and computes them there. Nothing is copied at
decode: an expert stays in the tail card's slab for as long as it owns that expert.

That is also where the ladder's shape comes from. The rungs are ordered by the rate each one reads
its expert bytes at, and every rung but the last one *computes*:

| rung | holds | reads its bytes at | what it costs an expert (i8a8h, M<=16) |
|---|---|---|---|
| R9700 VRAM | what fits | ~1 TB/s (WMMA, VRAM) | 10.7 us measured |
| 6700 XT VRAM | the next hottest | ~330 GB/s (VALU, VRAM) | 25.5 us measured |
| host DRAM | the rest | ~25 GB/s (PCIe 4.0/5.0) | ~126 us estimated |
| CPU | what the operator routes there | ~59 GB/s (DDR5, 16 threads) | ~100 us (docs/CPU-TAIL.md) |

A rung that only *stores* is worth nothing to a card that has to fetch from it: PCIe hands over at
about the same rate the host pool already does.

## Measured

`rad-kbench --bench` on the MoE fixture, one card at a time, same cases, both cards idle except the
6700 XT's desktop. Operands and weights are drawn per case and read cold from VRAM; the timing is
device timestamps around a batch queued behind a gate, so host submission and synchronisation are
outside the interval.

Per expert an expert is two GEMMs at Qwen4-35B-A3B's routed shape (hidden 2048, ff 512, int8 codes
with bf16 1x128 scales, group 128): gate_up `[2*ff, 2048]` and down `[2048, ff]`, 3.05 MiB of codes.

| op | N | K | M | 6700 XT | R9700 | ratio |
|---|---|---|---|---|---|---|
| `gemm_nt_q` gate_up | 1024 | 2048 | 1 | 17.3 us | 6.2 us | 2.8x |
| | | | 8 | 24.5 us | 6.1 us | 4.0x |
| | | | 16 | 31.0 us | 6.1 us | 5.1x |
| `gemm_nt_q` down | 2048 | 512 | 1 | 8.2 us | 4.5 us | 1.8x |
| | | | 8 | 10.1 us | 4.5 us | 2.3x |
| | | | 16 | ~12 us | 4.5 us | 2.7x |

`gemm_nt_q` is the *dense* linear, not the routed GEMM: the routed experts' GEMM is `moe_gemm_q`
(declared and driven from `arch/common/rad_block_moe_q.h` as `op_gu`/`op_hq`/`op_dn`; libr2d's row is
`r2d_moe_gemm_q_i8`, `libr2d/r2d_rows.cpp:438`). So the table above is a *proxy*: it weighs the bytes
one expert costs this card at decode heights, one launch each way, which is what a per-expert chain
would pay. It is not the shape the tail dispatches; see *the tail's sub-problem*.

So one expert's chain is **~25.5 us on the 6700 XT against ~10.7 us on the R9700**, and 3.05 MiB in
25.5 us is **120 GB/s effective** -- not the card's 330 GB/s ceiling, because at these heights the
launch floor is a large share of the interval (`rad-kbench` measures 3.25 us a launch back to back
and 7.56 us alone between two events, and the chain is three launches).

Three consequences the design follows:

- **M must stay at or below 16.** At M=18 the 6700 XT's gate_up goes from 24.5 us to 65.9 us: above
  a tile the kernel switches to the tiled arm. A decode, verify or draft pass is at most 16 rows
  (`kCtMaxRows`), so the tail is offered exactly the passes it is good at.
- **The tail is worth ~5x the link.** The same 3.05 MiB over PCIe at the ~25 GB/s the CPU tail
  measures is ~126 us. Residency is the whole gain; a non-resident second card would be slower
  than the CPU rung.
- **Launch overhead decides the dispatch's shape.** Three launches *an expert* is a quarter of the
  cost, which is why the tail issues one launch a **projection** for the layer's whole expert set
  instead: see below.

## The tail's sub-problem: how a subset is presented to `moe_gemm_q`

The engine's routed GEMM is driven over **all** of a rank's `n_reg` experts: `sorted_tok` is the
(token, slot) order, `expert_offset` the runs' boundaries, and two weight tables (one per parity
class) whose entry `e / 2` is expert `e`. The tail owns a *subset* of those experts. What it must
present is a sub-problem the kernel already understands, and it can, because of how the kernel finds
its work:

**Evidence (read, not assumed).**

1. `moe_tile_of` (`libr2d/r2d_moe.h`) maps a block of the launch's upper-bound grid back onto the run
   it serves:

   ```c
   for (uint32_t e = 0; e < n_expert; ++e) {
       const int64_t raw = (e + 1 == n_expert) ? (int64_t)T : (int64_t)off[e + 1];
       const uint32_t hi = raw < (int64_t)lo ? lo : (raw > (int64_t)T ? T : (uint32_t)raw);
       const uint32_t n  = (hi - lo + MT - 1) / MT;
       if (j < acc + n) { *e_out = e; *r0_out = lo + (j - acc) * MT; *re_out = hi; return true; }
       acc += n; lo = hi;
   }
   return false;                      /* past the last tile: the block leaves at once */
   ```

   Three things follow, and they are the whole mechanism:
   - the runs are a **monotone partition of `[0, T)`** that starts at 0 (`lo` only ever advances);
   - a run of zero length contributes `ceil(0 / MT) = 0` tiles, so **an expert whose `off` range is
     empty costs nothing at all** -- no block is ever assigned to it;
   - the **last** expert's end is forced to `T`, not read from `off[n_expert]`.
2. The grid is `(N / 32) x (ceil(T/MT) + n_expert)`, i.e. sized from the *upper bound* of the tiles,
   and a block past the last real tile returns immediately after the offset walk. **CORRECTION
   (measured, 2026-12-12): the upper bound is NOT free.** It costs a block per table entry per
   column block, plus that block's walk over `off` -- measured at 9056 us a mailbox for a 256-entry
   table against 686 us for the same live runs compacted to 1-2 entries (see "The compact expert
   space", below). Zero-length runs cost no *tiles*, but the grid is sized from `n_expert` and every
   block scans the table, so a sparse subset MUST be renumbered into a compact one.
3. `moe_i8_seg_kernel` reads the activation of a row only when its `sorted_tok` entry is `>= 0` and
   the row is inside the run (`s_tok[r]`, then `if (t >= 0 && k < kk)`), and stores
   `f32_to_bf16(col_live && s_tok >= 0 ? acc : 0)`. A row whose `sorted` entry is `-1` is a **dead
   row**: no activation read, +0 written. (A dropped slot in the engine is exactly that.)
4. The weight pointer of a block is resolved **unconditionally** (`Wp = moe_wtab_at(...)`, then
   `b_row = Wp + wrow * w_ld`) and read whenever the block's columns are live, including for a dead
   row. A null table entry faults; every entry must be a real plane of the class's shape.
5. The launcher's own refusals (`r2d_rad_moe_gemm_q_i8`): `dtype` in `i8a8h i8a8`, `group == 128`,
   `T = yrows` (the **row count of the y operand**, not a parameter), `T % top_k == 0`,
   `numel(sorted_tok) >= T`, `numel(expert_offset) >= n_expert + 1`, `N_q % parts == 0`,
   `a_group` 128 or 256, and `a_order` **`sorted` only** -- `"token"` is refused outright
   (`return R2D_NO(RAD_E_UNSUPPORTED)`), which is why libr2d never serves the engine's gate_up (the
   architecture declares it `a_order=token`). `moe_i8_cls_of` accepts a class table with
   `shape[0] >= cnt`, `cnt` = `ceil(n_expert/2)` for class 0 and `floor` for class 1.

**The presentation.** Per layer-pass, the tail builds its own `T`, `sorted`, `off` and tables:

- `off[e]` = the number of tail rows belonging to experts *below* `e`. An expert the tail does not
  hold gets the same value as its predecessor, so it has a zero-length run and no tiles. `off[n_reg]`
  = the tail's live row count `ng`.
- The tail's rows are **packed from 0** in expert order, so the partition invariant holds. Its own
  `sorted[i]` is the `(token * top_k + j)` slot of packed row `i`, which is what the activation
  gather reads.
- `T = gt_pad_rows(ng, top_k)`: `ng` rounded up to a multiple of `top_k`, because of the launcher's
  divisibility rule; rows `[ng, T)` are dead (their `sorted` entry is `-1`) and, by rule 1's third
  point, they fall on the last expert's forced run. They cost one padded row of work each (a pad row
  is its own tile: `MT = ceil(T / n_expert)` is 1 at any decode height), which is why the pad is a
  measured statistic (`GtStats::pads`) and not silently forgotten.
- `a_group` is the layer's declared activation group and `group` is 128; both projections are
  dispatched at `a_order="sorted"`, so the tail gathers its activation rows itself: one row a
  (token, slot), `ng` rows, built on the host from the pass's int8 codes and f32 scales and copied
  once into card-1 VRAM. Copying `ng` rows is 16 KiB at a decode and 256 KiB at sixteen tokens;
  reading them over the link *inside* the GEMM would be 32 times that, once per column block.
- Both projections write `T` contiguous rows from row 0, which is why the tail's rows are packed
  after the CPU arm's in the merge's plane: the down GEMM's stores are the merge's rows, with no
  copy between the two cards.

Nothing in this depends on this model's expert count, on `top_k`, or on the parity classes being
equal: the classes may differ in N and K (`N_odd`/`K_odd`), and each class's table holds exactly its
own entries.

## What a layer costs

One launch a projection, for the layer's **whole** expert set, plus its quantiser -- **three launches
a layer**, whatever the count:

| | per expert (v1's shape) | grouped (this) |
|---|---|---|
| launches, 8 experts | 24 | 3 |
| launch overhead at 3.25 us | 78 us | 9.75 us |
| copies a layer | -- | 2 (activation rows, offsets+sorted) |

At eight experts a layer the tail card reads 24 MiB of expert bytes (8 x 2 MiB gate_up + 8 x 1 MiB
down at Qwen4-35B-A3B's widths). At the 120 GB/s the per-expert probe above measured that is ~200 us
of work; at the ~250 GB/s the grouped form should reach, with three launches instead of twenty-four,
it is ~96 us. Either way it fits inside the routed layer it overlaps (a few hundred microseconds on
the R9700), so the tail can take every host-resident expert of a decode step rather than the ~3.5
the CPU arm takes.

## What it serves, and what it needs

One layer form: `MoeQ`'s int8 rotated experts (`arch/common/rad_block_moe_q.h`), i8a8h for both
projections, two parity classes, no relayout -- the same form `ct_bind` accepts for the CPU tail, and
`moe_gemm_q` (not `moe_gemm_q_mod4`: four classes are refused by name and the layer stays on the card).
Where the pool's bytes *are* that image, the slab is filled by copying from the host pool, with no
container parsing and no relayout.

Where they are not — a computed trellis `gate_up`, a codebook `down` — the mirror decodes them into
it, on the host, once an expert: `core/runtime/gtconvert.{h,cpp}` (`gt_convert_can`,
`gt_convert_expert_layout`, `gt_convert_run`, and the table of forms they drive). The converted slot is byte-for-byte the slot
the copy path already lays
out (`gt_convert_expert_layout(2560, 640, 2)` is 4,992,000 bytes, the same as `gt_parts(2560, 640)`),
so nothing downstream of the mirror changes; the price is slab capacity, 1935 experts instead of
3774, and about 20 s of one core's load time. That is used when a routed expert's encoding resolves
to a form with a decode, and only then: `i8a8h` names a trellis expert, a codebook expert and a plain
int8 one alike, so the encoding decides and the dtype never does.

Requirements: a second card on an architecture a kernel library in the search path serves (libr2d
for gfx103x), a rank-0 card that addresses the host pool at its host address (so the pinned mailbox
and the activation rows are the same addresses on both cards), and a layer within the merge's
on-card fallback tile, as for the CPU tail.

## How it fits

Per routed layer and rank:

1. `ct_post` (on rank 0's card, unchanged in shape) tests each routed expert against two maps: the
   four host-pool table entries, as today, and the tail's slot map, an int32 an expert in the rank
   card's own VRAM. Three states: `-1` keeps it on the card, `0` hands it to the CPU arm, `1..`
   hands it to the tail card and names its slab slot. An expert of the tail card's is offloaded
   exactly as a CPU arm expert is: its run is emptied and its rows move past the live count -- after
   the CPU arm's rows, so the tail's block is contiguous.
2. The tail's worker thread (one per rank, its own stream on its own device) sees the mailbox's new
   sequence number, gathers the activation rows, copies the offsets and the sorted pair, and issues
   gate_up -> quantiser -> down on the tail card.
3. `ct_merge` (on rank 0's card) waits for **both** done words up to the watchdog and copies both
   arms' rows out of the one pinned plane into `edn`. Late, the rank's card recomputes the jobs from
   the mailbox with the same arithmetic (`ct_fallback_job`), and that is true only for an expert the
   pool still holds: the fallback reads the *host* addresses the mailbox carries, and an expert the
   plan netted for the tail has none (see *the memory trade*, below). After
   `RADIANCE_CPU_TAIL_MAX_TIMEOUTS` events the tails switch off.

The two producer words mean the CPU arm and the GPU arm can hold disjoint jobs of one mailbox: the
ladder's middle and last rungs run at the same time on the same layer.

## The memory trade: the plan reserves, the tail does not copy

**With `gpu-tail` set, the experts the tail holds are decided BEFORE `--host-pool-mib` becomes an
allocation.** Those units are marked `MoveUnit::tail`; the planner keeps them off the rank card and
out of the pool and puts them on the file tier (`Tier::SSD`, so the container is their home and the
file stager can serve them on a pass the mailbox does not); the pool is reduced by exactly their
`slot_bytes` (the reduction in whole MiB, rounded down, so the pool may end up a fraction larger
than the plan needs and never smaller); and `gt_open` mirrors that list and only that list
(`gt_reserve` then `GtOpen::claim`, `core/engine_bringup.cpp`, before `Pools::configure` reads the
flag). Host RAM therefore falls by the bytes the slab takes, and the tail is no longer a duplicate:
not one expert it holds has a pool copy.

**The consequence for the measured rows is that they measured a different feature.** The qwen4 row
of record (-6.2 % on the pair; -6.6 % standalone) mirrored experts that were
ALREADY in the host pool - at fill, all
1,365 host-tier experts, 4.06 GiB - so it paid the mailbox and freed nothing. That configuration
is no longer what the feature does. What the netting does not change is the density: the experts a
mailbox carries is a property of the routing and of the coverage (`docs/GPU-TAIL-REPORT.md` §4),
so those deltas still price the mailbox, not the host RAM the netting returns.

**The failure contract is the price of the trade, and it is not a warning.** The tail is a
first-class device of the fleet, so an error in it is fatal. A merge that times out on a mailbox
whose job was a netted expert - no host copy to recompute from - stops the engine with a named ERR
and `RAD_E_STATE` from `Ctx::ct_poll` (`core/runtime/cputail.cpp`), instead of serving a row nobody
computed; and `gt_open` failing where the plan reserved experts is an error, not a warning, because
the pool is already smaller by their bytes (`core/engine_bringup.cpp`). The card recomputes its
experts only where the pool still holds them.

**The stager's rule follows from the same fact.** On a pass the mailbox serves (`rows <= 16` and
`rows * top_k <= 256`: `kCtMaxRows`, `kCtMaxSlots`) the file stager does not read the tail's
experts at all - they are the tail's, and nothing on the rank card reads them - so no disk read
lands in a decode step. On any wider pass (a prefill chunk) and under `--gpu-tail-check` it stages
them like any other file-tier expert, because there the rank card computes every row (a CHECK pass
by definition). Hence the trade: decode loses the PCIe stream for those experts, prefill reads them
from the container a layer at a time.

## Knobs

The tail is configured by keys on the model entry - the environment is left for diagnostics only
(section 7 of `docs/GPU-TAIL-REPORT.md` has the invocation):

| key | default | effect |
|---|---|---|
| `gpu-tail` | unset (off) | the tail card's HIP device index; a comma list is indexed by rank |
| `gpu-tail-budget-mib` | 0 = auto | the slab's ceiling; auto is `vram_free - reserve` |
| `gpu-tail-reserve-mib` | 1024 | VRAM left free on the tail card (it may drive a desktop) |
| `gpu-tail-max-experts` | 0 (all) | experts to mirror at most |
| `gpu-tail-check` | off | the card computes the tail's rows too and the merge compares by value |

The ranking is not a key of its own: *which* experts the tail holds is the plan's decision
(`--expert-profile` ranks it, above), and the tail mirrors that list.

The environment keeps the diagnostics that hide work or serialise stages (`RADIANCE_GPU_TAIL_SPLIT`,
`_VERIFY`, `_TEST_NE`, `_NO`, `_IDLE_US`); none of them is a measurement setting.

The watchdog, the per-layer expert cap of the CPU arm and the switch-off count are the CPU tail's
(`docs/CPU-TAIL.md`): one mailbox, one merge, one policy, so a timeout of either arm is reported by
the same line and switches both off.

## ctx.h and ctx.cpp: applied

`gputail.h`/`gputail.cpp` are self-contained: they compile and link with nothing calling them. Two
of the three hooks are in this tree already, because without them the tree does not build (`Ctx`
holds a `unique_ptr<GtState>`, so the type must complete, and the close must be ordered against the
CPU arm's):

1. **`core/runtime/ctx.h`**: `struct GtState;` and `struct GtOpen;` beside `struct CtState;`; after
   `ct_poll()` the pair `void gt_open(const GtOpen& o);` / `void gt_close();`, and beside `ct_` the
   member `std::unique_ptr<GtState> gt_;`.
2. **`core/runtime/ctx.cpp`**: `#include "gputail.h"` beside `cputail_state.h`, and in
   `Ctx::shutdown()`, before `ct_close()`:
   ```c++
   gt_close();      /* the GPU tail shares the CPU arm's mailbox and plane: close it first */
   ```
   (`gt_close` logs the close line and resets `gt_`; the state's destructor stops the worker, syncs
   and destroys its stream, and frees the slab and the tables.)

## engine_bringup: APPLIED (2026-12-10, first live run)

**`core/engine_bringup.cpp`**, in the CPU tail's block (`RADIANCE_CPU_TAIL`, ~line 3603): open the
   tail *after* the CPU arm, because it shares its mailbox. Replace the `if` with a block that runs
   `ct_open` when either feature is on, then `gt_open`:

   ```c++
   const char* gt_env = getenv("RADIANCE_GPU_TAIL");
   const bool gt_on = gt_env && *gt_env && atoi(gt_env) >= 0;
   const char* ct_env = getenv("RADIANCE_CPU_TAIL");
   const bool ct_on = ct_env && atoi(ct_env) > 0;
   if ((ct_on || gt_on) && cfg_.deterministic)
       RAD_WARN("RADIANCE_CPU_TAIL/RADIANCE_GPU_TAIL are ignored under --deterministic: their rows "
                "are not bit-identical to the card's");
   else if (ct_on || gt_on)
       for (auto& r : ranks_) {
           RAD_TRY(rad_dev_set(r->device));
           uint64_t lo[kXpMaxPools], hi[kXpMaxPools], st[kXpMaxPools];
           const int n = r->mover.pool_ranges(lo, hi, st, kXpMaxPools);
           if (n > 0) r->ctx.ct_open(lo, hi, n);
           if (gt_on && n > 0) {
               rad::GtOpen o;
               o.plan = &r->plan;
               o.radiance_home = cfg_.radiance_home.c_str();
               o.device = atoi(gt_env);      /* as --device numbers them */
               o.pool_lo = lo; o.pool_hi = hi; o.n_pools = n;
               r->ctx.gt_open(o);            /* never throws; off is a logged line */
           }
       }
   (void)rad_dev_set(ranks_[0]->device);
   ```
   (`#include "runtime/gputail.h"` at the top of the file. `GtOpen`'s `plan` is the rank's own
   `Plan`, which carries the host-tier units and their `profile_share`.)

## cputail integration: APPLIED (2026-12-10, first live run)

Anchors are given by *text*, not by line: these four files are being edited concurrently (the
`kCtFbFf` 384 -> 640 change and the AVX2 ISA level are in the working tree as this is written), and
every anchor below is a stable construct of `ct_post`, `ct_merge`, `ct_open` or `CtJob`/`CtCtl`
rather than a position. Sixteen edits in four files. Nothing here changes a single number when
`RADIANCE_GPU_TAIL` is unset: `gbox`/`gdone` are null and every new branch is on them.

### 1. `core/runtime/cputail.h`

**1a.** Above `namespace rad {`, after `#include <cstdint>`:
```c++
#include "gputail.h"     /* GtBox: the GPU arm's decisions (gputail.h -- one include a side, no cycle) */
```
(`gputail.h` includes `cputail.h` for `kCtMax*`; `gputail.h` never includes this one. `CtBox` below
is what `cputail.hip` needs.)

**1b.** `struct CtJob`: one field, last, so the struct stays trivially copyable and 8-byte aligned:
```c++
struct CtJob {
    uint64_t gu, gus, dn, dns;      /* host addresses: codes [N, K] int8, scales [N, K/128] bf16 */
    int32_t  cls, row0, n, pad;     /* parity class; first `edn` row; rows */
    int32_t  kind;                  /* 0 = the CPU arm computes it, 1 = the tail card does; either
                                     * way the merge's fallback recomputes it from these addresses */
    int32_t  pad2[1];
};
```

**1c.** `struct CtCtl`: after `int32_t list[kCtMaxSlots];`
```c++
    int32_t  n_glist;                       /* the GPU arm's rows in `edn`, as `n_list` is the CPU's */
    int32_t  glist[kCtMaxSlots];
```
and after `uint32_t in_flight;` the comment that it is now "1 while mailbox `ctr` may still be in use
by either arm's producer" plus a `uint32_t late_g;` "the last timed-out merge was waiting on the
tail card (1) rather than the CPU (0)". No new flag is needed: `in_flight` gates both arms because
`ct_ctl_try_claim_box` now waits for both words (edit 1d).

**1d.** `ct_ctl_try_claim_box`: take a second done word and wait for both.
```c++
RAD_CT_HD inline bool ct_ctl_try_claim_box(CtCtl* ctl, const uint32_t* done, const uint32_t* gdone) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__hip_atomic_load(&ctl->dead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return false;
    if (__hip_atomic_load(&ctl->in_flight, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) {
        const uint32_t cur = ctl->ctr;
        /* Both producers of mailbox `cur` must have published before this box may be rewritten. */
        if (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != cur) return false;
        if (gdone && __hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != cur)
            return false;
        __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    return true;
#else
    ... the same three lines with __atomic_load_n/store_n ...
#endif
}
```

**1e.** The two launchers' signatures: `rad_ct_post_launch` gains `rad::GtBox* gbox` before its
`void* stream` argument, and `rad_ct_merge_launch` gains `rad::GtBox* gbox, const uint32_t* gdone`
before its `void* stream`.

### 2. `core/runtime/cputail_state.h`

`struct CtState`, after `int check = 0;`:
```c++
    /* The CPU arm's own switch. With the GPU tail on and RADIANCE_CPU_TAIL unset, the state, the
     * mailbox, the pinned plane and the merge exist for the tail card and the CPU arm takes nothing
     * (ct_open sets `cap = 0`). */
    int cpu_arm = 1;
```

### 3. `core/runtime/cputail.hip`

**3a.** `ct_post_k`: three states. Replace the block from `/* Skip offloading if ... */` down to the
`if (tid == 0 && nj > 0)` at the end with the version below. It adds one scan (the GPU arm's rows), a
second job index, and the tail's designation from `gbox`; every existing branch keeps its meaning.

```c++
__global__ __launch_bounds__(kPostThreads) void ct_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::CtPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax, rad::GtBox* gbox, const uint32_t* gdone) {
    __shared__ int s_sorted[rad::kCtMaxSlots];
    __shared__ int s_w[33];
    __shared__ int s_ok, s_skip;
    const int tid = threadIdx.x;
    if (tid == 0) {
        ctl->layer = layer;
        const int skip = !rad::ct_ctl_try_claim_box(ctl, done, gdone);
        s_skip = skip;
        if (skip) { ctl->n_list = 0; ctl->n_glist = 0; }
    }
    __syncthreads();
    if (s_skip) return;
    for (int i = tid; i < T; i += blockDim.x) s_sorted[i] = sorted[i];
    if (tid == 0) s_ok = map != nullptr && eoff[ne] == T;
    /* The tail's slot map, from the rank card's copy: -1 for an expert the tail does not hold. */
    const int32_t* gmap = (gbox && gbox->slot_dev)
                              ? (const int32_t*)(uintptr_t)gbox->slot_dev
                              : nullptr;
    int c0 = 0, cnt = 0, host = 0, gts = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map) {
            host = 1;
            for (int k = 0; k < 4; ++k) {
                void* const* ent = (void* const*)__hip_atomic_load(
                    (uint64_t*)&map[(size_t)tid * 4 + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!ent) { host = 0; break; }
                p[k] = (uint64_t)(uintptr_t)*ent;
                if (!ct_in_pool(p[k], pools)) { host = 0; break; }
            }
        }
        if (host && gmap) {
            const int32_t sl = gmap[(size_t)layer * rad::kCtMaxNe + tid];
            gts = sl >= 0;
        }
    }
    __syncthreads();
    if (!s_ok) { host = 0; gts = 0; }
    const int cpu = host && !gts;
    /* Three prefixes over one block: the rows that stay on the card, the CPU arm's, the tail's. The
     * tail's block follows the CPU arm's, so the down GEMM's contiguous stores are its rows. */
    int vt = 0, ct = 0, gt = 0;
    const int vpre = ct_scan(host ? 0 : cnt, s_w, &vt);
    const int cpre = ct_scan(cpu ? cnt : 0, s_w, &ct);
    const int gpre = ct_scan(gts ? cnt : 0, s_w, &gt);
    int nj = 0, ng = 0;
    const int jc = ct_scan(cpu ? 1 : 0, s_w, &nj);
    const int jg = ct_scan(gts ? 1 : 0, s_w, &ng);
    const int n_all = nj + ng;
    if (host && (nj > 0 || ng > 0)) {
        if (tid < ne) eoff[tid] = vpre;
        if (tid == 0) eoff[ne] = vt;
        if (cnt > 0 && !host)
            for (int i = 0; i < cnt; ++i) sorted[vpre + i] = s_sorted[c0 + i];
    }
    if (cpu) {
        const int row0 = vt + cpre;
        box->jobs[jc] = { p[0], p[1], p[2], p[3], tid & 1, row0, cnt, 0, 0, { 0 } };
        for (int i = 0; i < cnt; ++i) {
            if (!check) sorted[row0 + i] = s_sorted[c0 + i];
            box->slot[row0 + i] = s_sorted[c0 + i];
            ctl->list[cpre + i] = row0 + i;
        }
    }
    if (gts) {
        /* The same job, with the host addresses: the merge's fallback recomputes a late tail expert
         * from here, and the CPU workers skip it by `kind`. */
        const int row0 = vt + ct + gpre;
        box->jobs[nj + jg] = { p[0], p[1], p[2], p[3], tid & 1, check ? c0 : row0, cnt, 0, 1, { 0 } };
        for (int i = 0; i < cnt; ++i) {
            if (!check) sorted[row0 + i] = s_sorted[c0 + i];
            ctl->glist[gpre + i] = check ? c0 + i : row0 + i;
            gbox->slot[gpre + i] = s_sorted[c0 + i];
            gbox->row[gpre + i] = check ? c0 + i : row0 + i;
        }
    }
    /* `off` is written for EVERY expert, held or not: an expert the tail does not hold must carry
     * its predecessor's count (a zero-length run), and a pass with no tail experts at all must say
     * so -- the worker runs for every sequence, and a stale `off` would recompute an old layer. */
    if (gbox) {
        if (tid < ne) gbox->off[tid] = gpre;
        if (tid == 0) gbox->off[ne] = gt;
    }
    if (tid == 0) { ctl->n_list = nj > 0 ? ct : 0; ctl->n_glist = ng > 0 ? gt : 0; }
    if (nj > 0 || ng > 0) {
        /* The pass's activation rows: n_embd int8 codes and n_as f32 scales each. Both arms gather
         * from these, so the copy happens for either. */
        const int nq = rows * n_embd / 16;
        for (int i = tid; i < nq; i += blockDim.x) ((uint4*)box->aq)[i] = ((const uint4*)aq)[i];
        for (int i = tid; i < rows * n_as; i += blockDim.x) box->as[i] = as[i];
        if (tid == 0) {
            box->n_jobs = n_all; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
            box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
            if (ng > 0) {
                gbox->layer = layer; gbox->n_reg = ne; gbox->top_k = top_k; gbox->rows = rows;
                gbox->n_embd = n_embd; gbox->a_group = n_embd / n_as;
                gbox->wq0 = wq0; gbox->wq1 = wq1; gbox->wmax = wmax;
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && n_all > 0) {
        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
        ctl->ctr = s;
        __hip_atomic_store(&ctl->in_flight, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        /* The tail card's mailbox, published after the same fence: its worker reads everything
         * above with acquire ordering on this word. With no tail experts this pass's `off` is all
         * zeros and the worker has nothing to do -- it still publishes `gdone` for this sequence,
         * which is what the claim gate above waits on. */
        if (gbox)
            __hip_atomic_store(&gbox->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
```

Notes for the applier:
- `ct_scan` writes `s_w` and takes a `__syncthreads()` per call; five calls is five barriers on one
  block of 512 threads, which is nothing against the layer's GEMMs.
- `jg` numbers the GPU jobs after the CPU ones, which is why `box->jobs[nj + jg]` and
  `ctl->n_list`/`n_glist` are separate counts: `nj + ng <= kCtMaxJobs` is the cap (add
  `if (nj + ng > rad::kCtMaxJobs)` to the `ct_post` host-side refusal if a model can exceed it --
  with `RADIANCE_CPU_TAIL_MAX` at its default of `kCtMaxJobs` the CPU arm can already claim them
  all, and the tail then gets nothing, which is the correct outcome).
- `gbox->off[]` must be written for **every** `e < ne`, including experts the tail does not hold
  (`gpre` is the same for them as for their predecessor, which is what makes their run empty).
- In CHECK mode nothing moves: `row0` is the job's original `c0` for the tail's job (so the merge
  compares the same row), while `ctl->glist[]` still names the rows the merge compares.

**3b.** `ct_merge_k`: wait for both words, copy both lists. Replace from `const uint32_t want =
ctl->ctr;` down to the end of the non-check branch:

```c++
    const int n  = ctl->n_list;
    const int n_g = ctl->n_glist;
    if (n <= 0 && n_g <= 0) return;
    const uint32_t want = ctl->ctr;
    ...
        if (blockIdx.x == 0) {
            const uint64_t t0 = wall_clock64();
            uint64_t t1 = t0;
            /* Both arms of this mailbox. The CPU word first (it is the older producer); the tail's
             * only exists when the GPU tail is on. */
            int which = 0;
            while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                t1 = wall_clock64();
                if (t1 - t0 > limit) { ok = 0; break; }
                __builtin_amdgcn_s_sleep(8);
            }
            if (ok && gdone) {
                which = 1;
                while (__hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                    t1 = wall_clock64();
                    if (t1 - t0 > limit) { ok = 0; break; }
                    __builtin_amdgcn_s_sleep(8);
                }
            }
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                __hip_atomic_store(&ctl->late_g, (uint32_t)which, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                ... the existing timeout block, unchanged ...
            }
        }
    ...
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
    /* Check: the CPU arm's rows and the tail's, both against the card's. */
    for (int pass = 0; pass < 2; ++pass) {
        const int cnt = pass ? n_g : n;
        const int32_t* lst = pass ? ctl->glist : ctl->list;
        for (int r = 0; r < cnt; ++r) { ... the existing compare body, with `lst[r]` for `list[r]` ... }
    }
```

Plus the launcher: `rad_ct_merge_launch(..., rad::GtBox* gbox, const uint32_t* gdone, ...)`, passing
`gbox`/`gdone` into the kernel. (`kFbLds` and `ct_fallback_job` are untouched: the fallback runs the
same job list with the host addresses, which is exactly what a tail expert's job carries.)

**3c.** The second producer's ordering is already right: `ct_post_k` writes everything, then
`__threadfence_system()`, `__syncthreads()`, then `gbox->seq`. The worker's acquire load of that word
orders its reads of `off`/`slot`/`row` and of `box->aq`/`as`.

### 4. `core/runtime/cputail.cpp`

**4a.** `#include "gputail.h"` at the top (with the other project headers), so `gt_`'s type is
complete here.

**4b.** `Ctx::ct_open`, the expert cap:
```c++
    x->cpu_arm = env_int("RADIANCE_CPU_TAIL", 0) > 0;
    x->cap = x->cpu_arm ? std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs) : 0;
```
(and `x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;` stays; `gt_open` ORs
`RADIANCE_GPU_TAIL_CHECK` into its own copy of the flag, and the two must agree -- so make it
`x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0 || env_int("RADIANCE_GPU_TAIL_CHECK", 0) != 0;`
here, and `gt_open` reads `ct_->check` as it already does).

**4c.** `Ctx::ct_post`, the launcher call: pass the tail's mailbox.
```c++
    if (rad_ct_post_launch(eoff, sorted, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4), x.pools,
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, x.cap, x.check, x.box, x.done, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax,
                           gt_ ? gt_->box : nullptr, gt_ ? gt_->gdone : nullptr,
                           (void*)cur_stream()))
```

**4d.** `Ctx::ct_merge`, the launcher call: the same two pointers.
```c++
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, (int)n_embd, x.check, x.hst, x.box, x.fb,
                            x.limit, x.max_timeouts, gt_ ? gt_->box : nullptr,
                            gt_ ? gt_->gdone : nullptr, (void*)cur_stream()))
```

**4e.** The worker's job list must skip the tail's jobs (they are only there for the fallback). In
`ct_worker`, the loop that copies `b->jobs[j]` into `x.jobs[j]`:

```c++
            int ti = 0, ia = 0, ic = 0, n_cpu = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                const CtJob& jb0 = b->jobs[j];
                if (jb0.kind != 0) continue;      /* the tail card computes this one */
                CtJob& jb = x.jobs[n_cpu];
                jb = jb0;
                ...
                ++n_cpu;
            }
            x.n_jobs = n_cpu;
```
with `x.jobs` (not `b->jobs`) read from there on, and the `item0`/`job_ti` prefix loops indexing
`x.jobs[j]` as they already do. Everything else in the worker (phases A/B/C, the plane, `done`) is
unchanged. With the CPU arm off (`cap == 0`) there are no CPU jobs and the workers compute nothing
while the tail card works -- which is the "RDNA4 + RDNA2" arm of the benchmark table.

**4f.** `Ctx::ct_poll`'s WARN line: name the arm that was late, from `ctl->late_g`, so a timeout says
which rung stalled. One extra `%s` argument.

## Measured on the rig (first live run, 2026-12-10)

qwen4-35b-a3b, one model on the R9700 (HIP 1), the tail on the RX 6700 XT (HIP 0), 256 generated
tokens, temp 0, seed 1234, `ignore_eos`, one warm-up discarded, same prompt for every arm.

| arm | env | tok/s |
|---|---|---|
| RDNA4 only (the baseline to beat) | *(no tail)* | **170.5** (143.8 cold, then 167.3) |
| RDNA4 + the RDNA2 tail (row 3) | `RADIANCE_GPU_TAIL=0`, `_BUDGET_MIB=4096`, `_MAX=64` | **122.1** (109.3 cold, then 153.0) |
| RDNA4 + RDNA2 + the CPU arm (row 4) | row 3 + `RADIANCE_CPU_TAIL=1` | 100.2 |

The baseline reproduces the 171.1 this rig was measured at; the tail is **-28 %**. It is not a
regression in the experts' arithmetic — it is a regression in *scheduling*, and the counters say
exactly why.

### The tail's rows are exact

`RADIANCE_GPU_TAIL_CHECK=1`, 88 tail rows compared by the merge against the rank card's own result
for the same rows: **rel L2 0.000e+00, max abs 0.000e+00**. libr2d's `r2d_moe_gemm_q_i8` +
`r2d_gated_had_quant_i8g_g128` at `a_order="sorted"` over a host-gathered activation reproduce
libr4d's `token`-order result bit for bit. That validates, at once: the offset partition (empty runs
for experts the tail does not hold), the pad rule, the pointer-array weight tables, the per-run
plane rows, and the pinned-plane handoff.

### What a pass costs, and why it loses

`RADIANCE_GPU_TAIL_SPLIT=1` (sync after each stage), 79 mailboxes, 1.29 experts and 1.49 rows a
mailbox:

| stage | us a pass |
|---|---|
| the three gathered-row copies | 521 |
| `moe_gemm_q` gate_up (N=1024, K=2048) | 2915 |
| `gated_had_quant_i8g` (n=512) | 111 |
| `moe_gemm_q` down (N=2048, K=512) | 5734 |
| **total** | **9285** |

Three facts from the same run:

- **The cost is the layer's expert count, not the work.** 1.5 rows cost the same 9 ms as 3 rows, and
  `RADIANCE_GPU_TAIL_MAX` 8 and 64 measured 9.9 ms and 9.3 ms. The quantiser, which does real
  arithmetic over `[T][512]`, costs 111 us; the two `moe_gemm_q` launches cost 8.6 ms. So the
  grouped launch pays O(n_expert) per call (256 here) whatever the tail holds.
- **The mailbox barely carries anything.** The post looked at 4480 layer-passes; 1814 of their
  experts resolved in the host pool (0.4 a pass), and the tail held 77 of those (4 %). The host
  pool of this model at decode is *nearly empty*: 30.5 GiB of routed experts (10,240 x 3,194,880
  B) against 29.38 GiB of VRAM, and the heat engine promotes the hot ones within a step. The experts
  the tail mirrors are the *hottest* pool experts by construction, i.e. exactly the ones the mover
  promotes first: 34 of its 64 residents never received a single row.
- **The mailbox is on card 0's critical path.** `ct_merge` waits for `gdone` on the rank card's own
  stream, so each 9 ms pass stalls the R9700 for 9 ms. 79 passes x 9.3 ms = 0.73 s of a 2.1 s
  request: the -35 % on the request is that wait, to within noise.

### The boundary, measured

- link (zero-copy read of one expert on the R9700): **~126 us** an expert
- CPU arm (this host, 7 threads, no AVX-512): 135-167 us an expert
- tail card (this build, this row): **~6200 us an expert** at 1.5 experts a mailbox, and ~9.3 ms a
  mailbox however many experts it carries

So the tail card breaks even only if a mailbox carries **>= 74 experts** (~9.3 ms / 126 us), or if
its row stops paying O(n_expert). Both are reachable and neither is reachable *today*: `top_k` 8 at
one token gives at most 8 rows a layer, and this model's pool holds 0.4 experts a layer. The two
fixes, in order of leverage:

1. **Take the mailbox off the critical path.** The merge waits for the tail's done word in the same
   step; a one-layer lookahead (serve layer L's tail rows while the card runs L+1) would hide the
   whole 9 ms. This is the change that makes the rung viable at any expert count.
2. **Make the row's cost O(live rows).** 8.6 ms of the 9.3 is two launches that walk the layer's
   256-expert tables. The grid is already sized from the live runs (`moe_tile_of` gives an empty
   run no tiles), so the walk is inside the row: the next measurement is a per-block timer in
   `r2d_moe_i8` at `n_expert` 256 vs 512 (the second model), which separates "grid covers every
   expert" from "each block touches every expert's pointer".

Both are measured claims, not guesses: the first from the wait accounting above, the second from
the split above and from `MAX` 8 vs 64 costing the same.

### What the counters answer for the next round

`GtStats` now prints, at close: layer-passes, experts and rows a pass, us a pass, us waiting for the
next mailbox, GB/s of expert bytes *actually read* (live experts only, each its own class's width),
MiB a pass, activation MiB over the link, pad rows, empty mailboxes, failed mailboxes, the slowest
pass and how many exceeded 1 ms, the widest padded row count against the buffers, the highest plane
row against the merge's plane, the post's own view of the pool (passes, host-tier experts, how many
the tail held, rows carried), the busiest layers, and the per-expert row counts with how many
mirrored experts were never used. That last pair is the evidence a re-mirror should rank on:
`profile_share` picked 64 experts of which 34 were never asked.

## Status (final, 2026-12-12)

The rung is built, correct, and measured end to end on both target models. It is off unless asked for,
and **on this rig it does not win - for a reason that is now measured rather than argued: coverage is
not density** (see *The boundary*, below). Everything in this document up to here is the record of how
that was established; this section is the state of the tree.

Delivered:

- **The tail as a resident tier.** A slab on a second card, filled at load from the container's own
  planes (the experts it holds are no longer in the host pool), and the experts it holds computed
  there with a *grouped* `moe_gemm_q`: one launch for the layer's gate_up over the tail's whole set,
  one for the gated quantiser, one for the down - three launches a layer, not three an expert.
- **The compact expert space.** The tail renumbers its own subset to `0..n_live-1` and passes that as
  `n_expert`. This is the single change that made the rung possible: a mailbox went from **9285 us to
  ~300 us**, and the un-compacted form degrades with the table exactly as measured (`n_expert` 2 -> 64
  drives the down GEMM from 9.15 to 372 us).
- **A second `Registry` over the same plugin set** (`share()` + `set_code_device` + its own tune
  cache), never a second load - which would silently disable the per-device filter.
- **The three-state mailbox**: rank card / tail card / CPU, with a second done word, and the guards
  that keep a pass with no tail rows from publishing, waking a worker, or waiting on either word.
- **Correctness as a gate, not a log line.** `RADIANCE_GPU_TAIL_CHECK=1` compares the rung's rows by
  value against the rank card's: **rel L2 0.000e+00** over 93-259 rows in every run. The comparator was
  proved able to fail by flipping one bf16 bit (rel L2 1.6e-2 against its 1e-3 limit).
- **The CPU rung, made able to serve these models at all**: `kCtFbFf` 384 -> 640 with both bounds as
  `static_assert`s (the alias bound and the 64 KiB LDS budget), an AVX2 `vpmaddwd` tier so a Zen 3 with
  no AVX-512 can run it, and the `s_qs` LDS accounting that 384 had baked in. The AVX2 tier was later
  **removed** with the mailbox/arm split: the CPU arm now refuses on a host without AVX-512 and the
  mailbox still opens (see `docs/GPU-TAIL-REPORT.md` §3).
- **`gtconvert`**: the two exotic expert forms decoded into the int8 IQ8R form at mirror time - the
  trellis *exactly* (its values are already int8 and its scale has the same shape), the w4nl codebook
  as a bounded re-quantisation (rel L2 6.6e-3) - verified byte-identical over 54 real projections of
  `qwen3.8-next-flash`, at the price of 1.95x the bytes.
- **The measurement kit**: `rad-moe-probe` and `tools/gt_tail_bench.sh` (one command a model, the
  arms a YAML difference, a witness a row), and the documents this one cites.

The numbers are in `docs/GPU-TAIL-REPORT.md`.

The knobs above are fleet keys now (`gpu-tail` and its four companions on the model entry), not
environment variables; the two-row table of record, its paired delta and the CHECK numbers are in
`docs/GPU-TAIL-REPORT.md` §2 and §6. The **memory trade** is applied - the plan takes the tail's
experts out of the host pool before it is allocated, so the rung's capacity costs host RAM and not
a second copy (*the memory trade*, above) - and `docs/TAIL-ENGINE.md` is that design.

### The boundary, in the two costs that decide it

The tail must beat the link, and now both sides are measured on the same card with the same kernel:

| | per expert | per mailbox |
|---|---|---|
| PCIe link to the rank card | ~126 us | - |
| tail card, kernels only (1.33 experts) | ~24-38 us | 37 us |
| tail card, whole mailbox as built | ~200 us | **300 us**, of which the worker's path to its first launch is the bulk |

So the fixed part is ~274 us a mailbox and the marginal part ~20 us an expert, which breaks even
against the link at **~3 experts a mailbox** - not the nine that the earlier (instrumented) figures
implied. That number is the whole design question.

**qwen4-35b-a3b cannot reach it, at any coverage.** A 4 GiB slab was filled with 1343 experts spread
over all 40 routed layers, and a mailbox still carried **1.24 experts**. The reason is structural, not
an artifact of the ranking: the rank card keeps ~80% of this model's experts in its own VRAM, so the
host pool holds exactly the experts that are *rarely routed* - the pool is the cold tail of the
distribution. Coverage cannot create density, because the pool is the complement of the hot set.

**qwen3.8-next-flash can reach it and has not been made to.** Its expert planes are 59.7 GiB
(25,088 x 2,554,012 B) and its host pool is `host-pool-mib 34500` = 33.69 GiB, so the pool holds ~57%
of them, not "the whole set": a layer-pass routes ~5-6 of its top-10 into the pool (qwen4: 0.4 of 8),
so a mailbox there is intrinsically denser. What blocked it was the encoding (no gfx1031 row), now
solvable with `gtconvert`; what the one run showed was
that the mirror was *concentrated* by the container's prefill profile into 7 of 49 layers, and those
layers are exactly where the rank card keeps 355 of 512 units resident, so the post found nothing in the
pool. Spreading the mirror over all layers is the experiment that decides whether the middle rung pays
on a model that does not fit, and it has not been run.

### Not done, in the order it should be done

1. **Spread the mirror for flash-next** (equal shares a layer rather than top-N by profile) and measure
   it. That is the one run that could turn this rung from parity into a win, and the break-even is now
   known to be 3 visits a mailbox rather than 9.
2. **The worker's pre-launch path**, still ~274 us: the row map is 344 us of the 616 the instrumented
   build showed, now one bulk read of the box; the rest is the gather and four staging copies. It is
   0.8% of throughput on qwen4 but it is 16x the kernels and it is what limits a denser mailbox.
3. **The two native RDNA2 rows** (`libr2d/r2d_moe_iqr.hip`, `libr2d/r2d_moe_w4nl.hip`, ~1050 lines with
   their layout, shared decode headers and a 705-line offline reference check) are written but
   **unverified, unbuilt, and not registered** in `libr2d/r2d_rows.cpp`/`CMakeLists.txt`. They are worth
   twice the resident set and are exact, so they retire `gtconvert`'s 1.95x capacity price and its 6.6e-3
   codebook error, but they are the last thing that should be trusted before they are checked.
4. **The heat-driven re-mirror** (the ranking is fixed at load; a re-mirror must be a load-time safe
   point, never inside a recorded pass).
5. **Per-rank tail devices**: today one tail index serves every rank, which is wrong for a two-rank
   fleet the moment there are two tail cards.


## What could still break the grouped approach

- **The pad.** `moe_gemm_q` refuses a row count that is not a multiple of `top_k`, so the tail rounds
  its own row count up and pays one padded row of work per pad row. At one token with five tail
  experts and `top_k` 8 that is three padded rows against five real ones: +60% of the two GEMMs'
  work at the smallest heights. If a measurement shows that dominating, the fix is to hand the
  kernel `top_k=1` (which, under `a_order="sorted"`, the kernel uses only for that divisibility and
  for the activation's row count) -- deliberately NOT done here, because it is a parameter that
  would then mean nothing.
- **`moe_gemm_q`'s `a_order="sorted"` only.** The tail gathers its activation rows to satisfy it. If
  libr2d ever grows a gather of its own, that host gather becomes one launch instead.
- **The tail card's architecture must be served by a kernel library in the search path.** With only
  gfx1201 rows loaded, `Registry::select("moe_gemm_q", ...)` finds nothing on gfx1031 and the tail
  logs one line and stays off: it does not silently compute on the wrong card.
- **Peer access is not used, and is not needed.** The activation rows and the merge's plane are
  pinned host memory, which is locked against every card at its host address; nothing reads the
  other card's VRAM.

## The compact expert space (measured, 2026-12-12)

The first live run (above) priced a mailbox at **9285 us** for 1.29 experts. The arithmetic said the
tail was paying for all 256 experts of each layer, not the three it held, and the static read of
`r2d_moe_i8.hip` agreed: `ny = ceil(T/mt) + n_expert`, `grid.x = ceil(N/32)`, and every block walks
`moe_tile_of` over the whole table. The fix is not in libr2d: the tail renumbers its OWN subset.

**How the sub-problem is presented now.** For each mailbox the dispatch builds, on the host:

- the live set: the full-table experts with a non-empty run, in packed order (the runs are already
  consecutive there, so compaction only drops the zero-length ones);
- a compact count `n_live'` = the smallest POWER OF TWO >= the live count (so a run pays at most
  `log2(kCtMaxNe)` selections a layer shape, each cached per layer -- a selection inside a pass is
  host work on the critical path);
- the compact `expert_offset`: the same run boundaries with the empty runs removed, padded with `ng`
  to `n_live' + 1` entries;
- two per-parity-class pointer tables of `n_live'` entries holding CARD-1 VAs: compact expert `k`
  goes to class `(k & 1)`, entry `k / 2`, pointing at the plane of the expert it stands for (its own
  class's width), and every padded entry points at slot 0. This is why the pointer-array form of
  `RAD_WTAB` (stride 0) matters: parity is a *placement*, not an identity, so a compact id can
  always land in the class its parity demands;
- `n_expert = n_live'` in the frozen geometry of a row resolved for that count (read from the
  registry with the weight refusal filter, cached per (layer, count)).

`T`, `sorted`, the packed row order, the plane rows and the merge's list are untouched.

**The mechanism, measured (one experiment, `RADIANCE_GPU_TAIL_TEST_NE` pads the compact count).**
Same run of the model, same live runs (1.39 experts, 1.64 rows a mailbox), only `n_expert` differs:

| `n_expert` | gate_up | quantiser | down | mailbox | decode |
|---|---|---|---|---|---|
| compact (1-2) | **101.1 us** | 67.3 us | **172.8 us** | **686.4 us** | 136.4 tok/s |
| 256, padded | 2899.2 us | 67.7 us | 5709.4 us | 9055.8 us | 110.8 tok/s |

The ratio is 28.7x on the gate_up and 33.0x on the down for a 128-256x wider table, and at BOTH counts
`gate_up : down = 1 : 1.97` -- exactly `N` 1024 : 2048. The cost is per (column block, table entry),
i.e. the walk. So (a) the time scales with `n_expert` at fixed live runs, and (b) rows are nearly free
compared with it: 1.00 experts / 4.00 rows cost 902.9 us while 1.29 experts / 2.51 rows cost 383.0 us
in the same configuration.

**What the fix bought.**

| | before (full table) | after (compact) |
|---|---|---|
| mailbox | 9285 us | **383.0 us** (24.2x) |
| gate_up | 2915 us | 90.4 us |
| quantiser | 111 us | 57.7 us |
| down | 5734 us | 180.3 us |
| host gather + copies | ~300 us | 141.2 + 72.3 us |
| expert bytes / s | 0.5 GB/s | 10.8 GB/s |
| decode, qwen4-35b-a3b | 122.1 tok/s | **160.0 tok/s** |
| against the tail-off baseline | -28% | **-6.4%** |

Baseline measured in the same session with the same binary and prompt: 167.8 / 171.0 / 170.9 tok/s
(the user's 171.1 reproduced). Tail on, `RADIANCE_GPU_TAIL_MAX=64`, decode-ranked:
151.2 / 159.9 / 160.1.

**Correctness.** `RADIANCE_GPU_TAIL_CHECK=1` on the compact path: rel L2 **0.000e+00**, max abs
0.000e+00 over **259** tail rows (99 mailboxes, 54 of 64 mirrored experts used, spread over 36 of 40
layers). The comparator is the one proved able to fail (one flipped bf16 bit -> rel L2 1.618e-02,
RAD_ERR).

**Where the remaining -6.4% is NOT.** With `RADIANCE_GPU_TAIL_MAX=1` -- a single mirrored expert and
three mailboxes in the whole four-request run -- decode is 156.9 / 160.4 / 160.5 tok/s, the same
-6.4% as with 64 experts and 106 mailboxes. The tail's own busy time at MAX=64 is 106 x 383 us = 40 ms
of a 6.4 s decode (0.6%). So the loss is the price of the shared mailbox being ARMED: `ct_post`'s
per-expert decision, the merge's wait on two done words and the pinned plane's per-layer copy, which
the CPU arm installs for the tail to use. That is a floor on this engine, not on the tail card, and no
GPU-side work can win it back.

**The boundary the goal file asks for, in the two costs measured on this rig.**

- the link: **126 us an expert** (streaming one expert's 3.05 MiB from the host pool to the rank card)
- the tail: **~254 us an expert** of GPU stage time (328 us of stages / 1.29 experts) plus ~210 us of
  per-mailbox fixed cost -- it reads one expert's plane in ONE WAVE of 32-64 blocks, which is
  latency-bound at ~11 GB/s of a card that can do far more with more blocks
- so a mailbox must carry **>= 6 experts** just to pay for itself, and **>= 9** to beat the link per
  expert; routing at this model's density gives 1.3, and the coverage that would give 9 (every expert
  of every layer, 30.5 GiB) does not fit the 12.8 GB card

**Which experts were worth tailing: none, at this density** -- and the counters say why: 2779
pool-resolved expert-visits over a 4-request run, of which the tail held 137 (4.9%), and each visit
cost it a whole mailbox. With the decode ranking (`RADIANCE_GPU_TAIL_PROFILE`) coverage rose from
34 of 64 experts ever used to 54 of 64, and the mailbox got *denser* (2.51 rows against 1.55), but
the count did not move enough to cross the boundary.

**Ranking (what changed).** The mirror is ranked by the previous run's decode histogram when
`RADIANCE_GPU_TAIL_PROFILE=<expert-stats.json>` names one -- parsed by `xs_profile_load`, the same
function `--expert-profile` uses, so the tail and the planner can never disagree about a count -- and
by the container's activation profile otherwise, which is prefill-heavy and ranks exactly the experts
the heat engine then promotes into the rank card's VRAM (measured: 30 of 64 never got a row). One
`RAD_INFO` line says which, including how many pool experts the file actually reached.

## qwen3.8-next-flash: the dense-pool case, and what the conversion bought (2026-12-12)

qwen4 was the wrong model to test the idea on: it resolves 1.3 pool experts a layer, so no per-mailbox
cost can ever pay for itself there. This one is the opposite -- 114 GiB container, 59.7 GiB of routed
expert planes (25,088 x 2,554,012 B), of which the 33.69 GiB pool holds ~57% -- and it was blocked only
by the codec. Its routed experts are **not** the int8 form the tail's row reads: a computed trellis for
the gate_up and a w4nl codebook for the down, on 14,434 pool experts. `core/runtime/gtconvert.{h,cpp}`
(k-convert2) decodes either into it; this session wired that in.

**The shape, from the log:** `n_expert` 512 / 510 / 508 by layer, `top_k` 10, gate_up `N 1280 K 2560`
(ff 640) with `N_odd`/`K_odd` present (two parity classes), down `N 2560 K 640`, `a_group` 128,
`kCtMaxNe` 512 exactly. The census: **0 already the row's, 14,434 decodable** (codebook 14,729
projections, trellis 14,139), **0 refused** -- so the preference order never even reaches a refusal,
and the conversion is the model's only route onto this card.

**The decode, measured:** 1,934 experts into a 9.00 GiB slab (4.76 MiB a slot, `gt_parts(2560, 640)`
exactly) in **19.1 s**: trellis 3.7 ms a projection, codebook 6.3 ms, 4.60 GiB read -> 8.99 GiB
written. 1.29 GiB left free for the desktop, never touched. Rows resolve at every compact expert
count the layers use (508/510/512), so the compact space and the decode compose.

**The bug the first live run found, and the rule it leaves:** the mirror converted the bytes and then
*refused what it had just built* -- `no moe_gemm_q row that can read this model's routed gate_up
experts`. The admission test (`weight_refusal`) judges the planes a weight SELECTS, which are still
the container's trellis even when the slab holds plain int8. **Admission must be asked about the form
the card will read.** A decoded layer now resolves its rows through `gt_dest_filter`: four single-plane
admissions (codes i8, scales bf16 a 128) at the destination dtype `i8a8h`. Nothing about the
container's encoding is consulted for what the slab holds, and that is also what makes the next exotic
form work without touching this code.

**The economics, stated as coverage rather than as a verdict:**

| | value |
|---|---|
| pool experts | 14,434 |
| slab (9.00 GiB) | 1,934 experts = **13.4% of the pool** |
| expert bytes a layer | 512 x 4.76 MiB = 2.38 GiB (49 layers = 114 GiB converted) |
| experts a layer in the slab | 39 if spread over all 49 layers, 276 if concentrated |
| expert-visits a layer-pass at `top_k` 10 | 10 x (39/512) = **0.76** spread, 10 x (276/512) = 5.4 concentrated |
| the threshold this card needs | **>= 9 visits a mailbox** (a mailbox must carry >= 9 experts; 126 us an expert on the link against ~254 us on the card plus ~210 us fixed) |

So the slab's 9 GiB against 49 x 512 x 4.76 MiB is 7.9% of the expert space: below the threshold either
way, and the *concentrated* arrangement is the one the container's profile produced (**1,934 experts in
7 of 49 layers**) -- exactly the seven whose experts the heat engine keeps resident on the rank card
(355 of 512 units a layer, measured), so the post never resolved one of them in the pool. **The tail
armed and was never asked: zero mailboxes in four requests.**

**What that measured, and what it did not.** With the tail armed and idle, decode was **154.1 / 154.2
tok/s** against a tail-off baseline of **154.1 / 154.5 / 155.1** on this box today (the 158.0 in the
brief is not reproducible here now; same prompt, seed, `ignore_eos`, one process an arm). So the
"arming floor" measured on qwen4 at -6.4% with 3 mailboxes **does not transfer**: it is not a per-layer
constant of having the tail armed, and it cannot be attributed to mailbox cost either (three
mailboxes). It stays UNATTRIBUTED, with two candidates named and neither confirmed: `ct_merge`'s
second done-word wait running for a mailbox whose tail arm posted nothing (structurally visible:
`ct_merge_k` waits on `gdone` whenever `gdone != nullptr`, whatever `n_glist` is), and the worker's
wake latency gating that wait. The next run should test them by skipping the second wait whenever
`ctl->n_glist == 0` and re-running qwen4 -- and if the -6.4% survives that, it is not the merge.

**The decode ranking could not be exercised on this model:** `--expert-profile` (and the tail's
`RADIANCE_GPU_TAIL_PROFILE`, which shares `xs_profile_load`) refuses this stats file with "no decode
selections", so both the planner and the tail fell back to the container's prefill profile. The
concentration above is that profile's doing. A decode-ranked mirror would spread 39 experts a layer
over all 49 -- 0.76 visits a mailbox, which is *worse* per mailbox than the concentrated case, so the
spread is not the fix either: at this size the slab simply cannot cover a layer.

## The four arms, and where the fixed cost is (2026-12-12, current binary)

The merge guard is in (`ct_merge_k`: a layer with no tail jobs does not enter the wait at all), and the
merge's own wait is now counted (`CtStats::cwait_ticks/gwait_ticks/gwait_n`, printed at close). qwen4,
one process an arm, same prompt/seed/length/`ignore_eos`, four requests each, first request cold:

| arm | samples (tok/s) | steady | vs tail-off |
|---|---|---|---|
| 1  tail off | 132.1 / 167.9 / 171.1 / 171.2 | **171.1** | -- |
| 2  CPU arm only (`RADIANCE_CPU_TAIL=1`) | 127.6 / 146.9 / 161.4 / 152.7 | ~153.7 | **-10.2%** |
| 3  GPU tail (`=0`, 4096 MiB, MAX 64) | 137.7 / 149.1 / 157.0 / 159.7 | ~159.8 | **-6.6%** |
| 4  both | 124.3 / 156.1 / 147.6 / 154.8 | ~152.8 | **-10.7%** |

Arms 2 and 4 are noisy (spread 147-161); arm 3's last three samples are still climbing. What is certain
is the ordering: the GPU tail costs less than the CPU arm and recovers nothing of it.

**What the guard did and did not fix.** With the guard in, the merge's wait for the tail card's done
word measures **0.0 us a tailed mailbox over all 87 mailboxes** (and 0.0 us a layer). So the merge
never blocks on the tail: the tail publishes before the rank card asks. The -6.6% is therefore **not**
the second done-word wait, and it is not the tail's pass time either (87 x 660 us = 57 ms of a 6.4 s
run, 0.9%). It is also not a per-layer constant of *arming*, since flash-next armed and idle measured
0.0%. **It stays unattributed**, with what is left now narrow: the worker's dispatches on the
*empty* mailboxes (17,960 publications in this run, ~4.4 a token, each waking the worker through a
20-200 us sleep and a dispatch that returns "nothing to do"), and PCIe/host-bandwidth contention
between the two cards' pool reads.

**Where a mailbox's time goes** (`RADIANCE_GPU_TAIL_SPLIT=1`, 79 mailboxes, 1.38 experts and 1.56 rows
a pass, 943 us a pass with the four extra syncs; 660 us with them off):

| stage | us a pass |
|---|---|
| everything before the first launch: mailbox read, row map, host gather, four copies, two syncs | **576.4** |
| gate_up | 95.1 |
| gated quantiser | 97.9 |
| down + sync | 173.1 |
| detach (fence + publish) | **0.1** |

Two marks collided in that run (both written to stage 1), so the 576.4 is the WHOLE pre-launch path --
mailbox read, row map, gather, four copies, two syncs -- and the split of it into host work and syncs
is not measured yet. What is measured is where it is not: the protocol's two ends are free (0.1 us to
publish, and the consumer never waits), and the three launches are 366 us. So the fixed part of a
mailbox is **the worker's own path to its first launch**, ~576 us in a split pass and ~250-290 us when
the pass pipelines (660 - 366). That is the ~210 us the ladder is priced on, and the next instrument
run should put a mark between the row map, the gather and the copies to say which of the three.

**The arithmetic the rung has to pass, in the numbers measured on this rig.** A decode layer is
~146 us (171.1 tok/s / 40 layers). A mailbox must fit inside one to be free. At 1.38 experts a mailbox
the three launches alone are 366 us, the fixed host part is 210-290 us, and the marginal is ~254 us an
expert against the link's 126: **at this density the rung cannot win on any model, and more coverage
makes it worse, not better** -- which is what qwen4 and flash-next between them measured. The two
shapes that could win are (i) a fixed part under ~50 us, i.e. the gather and the staging out of the
worker's hot path, and (ii) amortising across layers -- and (ii) cannot be done inside this mailbox:
`ct_post` decides *in* the layer, the merge consumes the plane *in* the same layer, and the rank card's
GEMM is emptied of the tail's experts before the tail has answered, so the dataflow needs the tail's
rows to exist **before** the layer that needs them. That is a different contract: the tail drains a
queue one step ahead and the rank card consumes a *previous* step's result, with a defined fallback
when the tail is late -- a pipeline, not a mailbox, and one that costs a step of latency and a second
plane.

## CORRECTION (measured): where a mailbox's microseconds are, and what the 4x/15x was

The three launches are re-measured by `tools/moe_probe.cpp` (`rad-moe-probe`), which times one
launcher call at a time with every axis of
the live presentation a flag (the pointer table, the padded row count, the compact expert count, the
activation's and the output's location, the timing loop itself). Three of the numbers this document
quotes above are wrong, and one thing it never priced is 128 us:

- **`gemm_nt_q` is not the tail's arithmetic.** It is the dense linear; the tail dispatches
  `moe_gemm_q`. At the same N, K, rows and card, the routed row reads its planes at **259 GB/s
  (gate_up) and 351 GB/s (down)** against the card's 384 GB/s roofline. It is 1.8x and 1.4x the
  dense row, not 4x and 15x, and both are at the memory roofline. There is nothing to win in the
  tile shape here.
- **The per-stage microseconds above are the SPLIT instrument, not the card.** `mark()` syncs the
  stream before reading the clock, so each stage's interval is *host submission + kernel + a
  `rad_stream_sync`*: 35.6 us for the sync alone and ~12 us of solo-launch ramp, measured. The same
  three launches in one event pair are **153 us a mailbox** where the stage sum is 366.
- **The down GEMM stores into the merge's pinned host plane, and that store costs 128 us.** The
  kernel's store is `global_store_short` (two bytes a lane), so a block's 32 columns of a row leave
  as eight 8-byte PCIe transactions; the penalty is linear in rows (~15.7 us a row: 28.1 / 62.6 /
  126.8 / 251.2 us at T = 2 / 4 / 8 / 16) and the allocation kind makes no difference. The same
  kernel writing VRAM is 6.2-9.7 us, and one `rad_memcpy_async` of the live rows afterwards costs
  3.5 us. **Moving the down's output to the card and copying the rows is worth 101 us a mailbox**;
  the prototype measures the pass at 51.7 us against 153.0.
- **`MT` is not 1 at decode heights.** `gt_pad_rows(ng, top_k)` makes `T` 8 at this model's
  `top_k`, so `MT = ceil(T / n_expert)` is 4 at the compact count 2 and 8 at 1 — and the last live
  expert's run is *seven* rows at a 1.4-row mailbox, which is two tiles and **two reads of its
  plane**. The gate_up's real traffic at that shape is 6.09 MiB, not 4, which is where the "11.5
  GB/s effective" came from: the denominator. It reads 259 GB/s.
- The six candidates, one at a time: the table indirection costs 0.5 us (2%); `a_group` 128 and 256
  measure the same; the slab's alignment is fine (16- and 128-byte aligned, `global_load_dwordx4`);
  the DPM never leaves level 2/4 (2650 MHz sclk, 1000 mclk) even with a 2.5 ms gap between launches;
  the compact expert space's O(n_expert) walk is real and reproduced (2 live experts with
  `n_expert` 2 / 16 / 64: gate_up 23.4 / 38.6 / 211.3 us); and the activation must stay in
  `x.act_q`, because reading it from the pinned staging instead costs **+41 us** on the gate_up (a
  `__syncthreads` after each group's staging turns 16 groups into 16 serialized PCIe round trips).

**What it changes for the rung.** The card's share of a mailbox is 153 us today and 52 with the
store moved, i.e. **111 -> 38 us an expert** against the link's 126: the card's side is not what
loses, and never was. The other ~490 us of the 660 is still the worker's path to its first launch,
so the break-even against the link moves from 5.1 to 4.3 experts a mailbox — better, and still three
times this model's density. The boundary above stands; its *reason* does not.

## The two gap changes, applied and measured (2026-12-12, current binary)

Both of the changes are in `core/runtime/gputail.cpp` /
`cputail.{h,hip}`:

1. **The down GEMM never stores into the merge's plane.** `y` is the tail card's own VRAM in every
   mode, and the live rows are copied into the pinned plane by ONE bulk move (`ng` rows, one
   `rad_memcpy_async`, enqueued after the launch, covered by the sync that precedes the publish).
   `RADIANCE_GPU_TAIL_VERIFY` now tests that copy -- the only remaining place a row can be lost --
   by comparing the plane's live rows against the device buffer, byte for byte. CHECK still passes
   exactly (rel L2 0.000e+00 over 104 rows), so the change is value-neutral on the served rows.
2. **A quiet pass publishes nothing.** `ct_post` writes `gbox->seq` only when the pass has tail rows
   (and writes no `off[]` for a quiet pass); `ct_merge_k` and `ct_ctl_try_claim_box` already require
   the tail's word only when `n_glist > 0`, so nothing waits for a publication that never comes.
   `GtBox::seen_quiet` counts them: **17,794 of 17,880 layer-passes were quiet, 86 mailboxes served**
   over four requests -- i.e. the worker is woken ~86 times instead of ~17,880.

**The four arms, same harness as the table above** (one process an arm, four requests, first cold,
`ignore_eos`, same prompt/seed, tail 0, 4096 MiB, MAX 64):

| arm | samples (tok/s) | steady | vs tail-off |
|---|---|---|---|
| tail off | 144.3 / 167.9 / 171.1 / 171.2 | **171.1** | -- |
| CPU arm only | 127.3 / 149.4 / 159.0 / 145.2 | ~151.2 | -11.6% |
| GPU tail | 142.9 / 155.6 / 147.0 / 156.0 | ~152.9 | **-10.6%** |
| both | 121.7 / 160.3 / 156.3 / 161.9 | ~159.5 | -6.8% |

Counters for the GPU arm: **86 mailboxes served, 1.36 experts and 1.64 rows a mailbox, 616.5 us a
mailbox**, 17,794 quiet passes, merge wait for the tail **0.0 us a mailbox**, 0 failed, CHECK exact.

**Negative result, stated plainly.** The two changes did not make the rung pay: the GPU arm is
-10.6% against tail-off, and the three tail arms are indistinguishable from each other inside a
+-5% run-to-run spread. Two things are now measured that bound why:

- **The mailbox is still 616.5 us while its kernels are ~37 us** (gu 24.69 + gq 3.44 + dn 9.15 into
  VRAM). Moving the store off the link and silencing the quiet wakes took the
  mailbox from 660 to 616 us -- 6% -- which is the size of the effect those two changes could have.
  The remaining ~490 us is the **worker's pre-launch path** (mailbox read, row map, the gather of
  ~4 KB into pinned staging, four copies, the staging's first touch), which the GAP doc also flags
  as unmeasured. That is the next instrument, not a guess: a mark between the row map, the gather
  and the copies.
- **The -6.8..-10.6% is not the mailbox.** 86 x 616 us = 53 ms of a 6.4 s decode (0.8%), the merge
  never waits (0.0), and quiet passes no longer wake anyone. What is left on the list is the worker
  thread itself and PCIe/host-bandwidth contention between the two cards' pool reads -- and neither
  has a number yet.
