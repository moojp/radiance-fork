# GPU tail: a second card for the experts a rank card cannot keep

`gpu-tail:` on a fleet's model entry names one more GPU, and that card holds and computes the routed
experts the rank card could not keep, instead of streaming them from the pinned host pool at every
pass. Unset, nothing changes: no state is opened, no slab is allocated and no mailbox is posted. It
is off when the list gives this rank no card, off under `--deterministic`, and exclusive with the
CPU arm on every rank that arms one. This is the tail's design and operating contract: what it is,
why it is built this way, what it costs, what it needs from a card and a model, how to configure it
and what it does when it fails.

## Why a second card is a home and not a pipe

The CPU tail (`docs/CPU-TAIL.md`) wins or loses on one question: does the CPU read an expert's bytes
faster than the rank card can stream them over the link? A second *GPU* reading that same host pool
over PCIe would gain nothing by being a GPU: the pool is host memory, so it reads through the same
kind of link the rank card already reads through, at the same ~25 GB/s, one pass at a time.

What a second card has that a link does not is VRAM, so it can pay for those bytes once and then read
them at its own VRAM's rate. The tail holds a **copy** of the experts the rank card could not keep,
and computes them there. Nothing is copied at decode: an expert's bytes stay in the tail card's slab
for as long as it owns that expert, and the only traffic a layer adds is the pass's activation rows
and the rows it computes.

The ladder's shape follows from the rate each rung reads its own bytes at (`core/mem/vram_budget.cpp`):

| rung | holds | reads its own bytes at | computes |
|---|---|---|---|
| the rank card's VRAM | what fits, hottest first | ~1 TB/s | yes |
| each tail card's VRAM | the band the rank card cannot hold | ~330 GB/s | yes |
| the pinned host pool | the plan's remaining experts | ~25 GB/s over the link | no |
| the CPU arm | whatever the plan gives it | its own DRAM | yes |

An expert the rank card cannot keep costs one of two reads: ~330 GB/s from the tail card's own VRAM,
or ~25 GB/s from the pinned pool. A layer whose experts are split between the rank card and the tail
card therefore finishes sooner than the same layer with those experts streamed from the pool,
because the two cards read and compute their own sets in parallel and the merge is the join. That is
the whole claim, and it is not a claim that the tail card is faster than the rank card: it is not.

Two consequences the design takes seriously. A rung that only *stores* is worth nothing to a card
that has to fetch from it, which is why the second card is never a copy engine. And the tail never
carries a collective: it serves this rank's experts on this rank's stream, `--tp` is untouched, and
`gt_open` refuses a device that is any rank's compute card in the process.

What this does not prove: the rates above are the ladder's stated ceilings, not a measurement of
either card at these heights. The launch floor and the mailbox's fixed cost are not in the ratio;
*What a layer costs* is where they are.

## The ladder, and why it has one tail rung

Every routed expert of a rank's layer has one home, and the homes are a stack ordered by read rate:

0. the rank card's VRAM — the mover's slab, filled first, and never given up for a slower rung
1. the tail card, from `gpu-tail:`'s entry for this rank
2. the pinned host pool — the reservoir: it holds bytes and computes nothing
3. the CPU arm, which holds nothing of its own and reads the pool

Rung 0 needs no entry anywhere: "the rank card keeps it" is the absence of a claim. A claim is rung 1,
and `TailClaim` (`core/runtime/tail_limits.h`) is its unit — one routed expert, keyed by (layer,
expert). The claim, the plan's counter, the weight tables' permission and the mailbox's view of an
expert are all keyed by that one pair.

**This PR arms exactly one tail rung a rank.** `gpu-tail:`'s entry for a rank is one device; a comma
list is one entry a rank, not a list of cards for one rank. Nothing here orders several tail cards,
re-balances between them, or ranks one band of a slab against another: with one tail there is no
order to choose, and the first PR is scoped so it can be reviewed and tested as one mechanism. A
rank that named two cards would need the claim, the plan's counters, the map below and the mailbox
to carry a rung id — the design has room for that, and this is where the room is stated rather than
widened.

**The two arms are exclusive on every rank that arms a tail.** The GPU tail lives inside the CPU
arm's mailbox: `ct_post` decides per expert whether the rank card keeps it, the CPU arm computes it,
or the tail card does, and `ct_merge` copies both arms' rows out of one pinned plane. One mailbox is
one per-layer fixed cost, and paying it twice measured worse than either arm alone, so bringup opens
the machinery with `cpu_arm` false on those ranks — the CPU claims no expert there and
`RADIANCE_CPU_TAIL` has no effect on them. A rank the list gives no card keeps the CPU arm, and that
arm still needs `RADIANCE_CPU_TAIL` to claim anything (`docs/CPU-TAIL.md`). A rank whose entry names
a card it cannot use (its own, or one past the device count) keeps the CPU arm as well: the arm is
given up only where a tail actually opens. The engine logs a line when both are named.

**The map is a sign and a slot.** The rank card holds one int32 per (layer, expert) in its own VRAM
(`GtBox::slot_dev`):

    v <  0    this rank's card keeps the expert; no tail holds it
    v >= 0    the tail holds it, in slab slot v (0-based)

`ct_post` reads only the sign (`gmap[...] >= 0`, `core/runtime/cputail.hip`), and with one tail card
there is nothing further to encode; the slot is there for the readers that need the bytes (the
ladder check at open, `gt_ladder_addr`). The CPU arm is deliberately not in this map: it holds no
bytes of its own, so "the CPU can read it here" is the pool test `ct_post` already makes against its
pool ranges, not a slot, and a sentinel for it would collide with slot 0.

What this does not prove: the ladder is a plan, not a balancer. Which rung holds a given expert is
decided at bring-up — *The memory trade*, below — and nothing re-balances it while the process runs.

## The memory trade

`--host-pool-mib` is pinned at bring-up and cannot shrink afterwards, so the experts a tail will hold
are decided while it is still a number. That order is the whole trade (`core/engine_bringup.cpp`):

1. A rank whose entry names a card gets `--weights-disk-tier` forced on, because the tail's home is
   the container: the experts it takes are read from the file tier, and the probe below must see it.
2. A `probe` plan runs — unit arithmetic only, it allocates nothing — and `gt_reserve` is asked what
   the tail takes: the plan's own ranking, hottest first, priced by the slab's slot, up to the card's
   capacity.
3. The claimed units' bytes are summed, and `--host-pool-mib` is reduced by them, floored at the file
   tier's pinned staging (`file_stage_reserve`), rounded up to whole MiB and strictly above the floor.
4. The real plan runs against the reduced pool with the claims named: every claimed unit becomes
   `MoveUnit::rung = claim.rung` and goes to the file tier, whatever room the pool has, because a
   host-pool copy of it is exactly the RAM the tail exists to free.
5. `gt_open` mirrors that list and no other, in that order, so the plan's promise and the slab's
   contents cannot drift.

The order inside that list is the plan's, not a ranking of the tail's: `rank` is the position the
planner's own expert ranking gave the unit, which is the order the host pool was filled in. Taking
the tail's set in that order is what makes it the pool's set, spread over the layers as the pool
spread them. Re-ranked by popularity, a skewed profile would put a whole slab's worth into a handful
of layers and leave the rest with nothing on the card and everything on the drive.

`gt_capacity` is the one place the arithmetic lives, and it is asked twice — by the reserve, and
again by `gt_open`: the card's free VRAM, less what this process already committed to another tail on
that card, less `gpu-tail-reserve-mib`, less the mailbox's fixed buffers (64 MiB reserved; measured
at 6–8 MiB for these geometries), capped by `gpu-tail-budget-mib`. It does **not** come off the rank
card's ceiling: the rungs are a stack, so the rank card keeps every byte it can hold and `gt_reserve`
skips any unit the plan already put in VRAM. A pool sized by subtracting the slab from the rank
card's share is what once made a bigger slab slower instead of additive.

**The pool is reduced only where it has room to give, and a pool at the floor nets nothing.** A pool
already smaller than the tail's reserve never held those experts — the tail takes the ranking's head
and the pool holds the rank card's overflow — so subtracting the slab could only take that overflow's
room and move it to the drive. On this rig a pool at the floor decodes at a seventh of the same plan
with the pool intact (14.8 against 108.6 tok/s at a 24 GiB slab) and the same loss appears at every
slab size, so the floor is measured, not caution. A tail that cannot free RAM still serves, and says
so in one line.

The reserve's estimate pads each slot by 4 KiB; `gt_open` charges exactly, and a claim it cannot back
is not absorbed quietly. If the card no longer gives what the plan took, `gt_open` refuses to open
rather than opening smaller than the plan promised: those experts have no pool slot, so a smaller
slab would leave them with no address at all. That is an `ERR`, and bringup turns "the plan reserved
experts and the tail did not open" into a failed start, with the way out named — lower
`gpu-tail-budget-mib`, or clear `gpu-tail`.

What this does not prove: the tail's set is only as good as the plan's order. A wrong ranking costs
residency, not correctness — the tail computes every expert it holds, and every expert it does not
hold is where the plan put it.

## The slab's slot

The slab is one allocation, filled once at open and never written again. Its unit is a slot: one
expert's four regions —

| region | holds |
|---|---|
| 0 | gate_up codes |
| 1 | gate_up scales |
| 2 | down codes |
| 3 | down scales |

— each 256-byte aligned, each sized at the **wider** of the layer's two parity classes, so a class-1
read of a class-0 slot stays inside its own slot however the classes' shapes differ. Each layer has
its own stride, and the allocation reserves one guard slot of the widest layer's stride after the
last expert, so a table entry that points at slot 0 can never read past the allocation.
`gt_slot_regions` is the only place this arithmetic lives: `gt_reserve` prices a claim with it and
`gt_open` allocates with it, which is why the bytes the plan takes out of the pool are the bytes the
card charges.

An expert reaches the slab by one of three sources, decided from encodings and shapes alone, before
anything is allocated:

- **native** — a row the launch would use reads the container's own planes, both projections. The
  mirror is a byte copy of the host pool's slot, and the slot is priced in the stored form.
- **relay** — a projection no row reads where it lies, but a row lays it out for itself at mirror
  time (`GT_SRC_RELAY`). The slot is the hook's own arrangement and the launch's weight table carries
  the hook's dtype and shape, so the card computes with the hook's bytes.
- **decode** — a projection neither reads, which a codec decodes into the destination form
  (`core/runtime/gtconvert.h`), at the error its row states. The slot is the logical int8 image, and
  the decode reads the *container's* planes: the pool holds the rank card's kernel's relaid image of
  that weight, which is nobody else's form to decode.

**The slot's bytes are not the container's bytes**, and they are not the plan's either. `GtParts`
counts both families: `gu/gus/dn/dns` is the decoded form and `gu_st/gus_st/dn_st/dns_st` what the
container stores. A native mirror copies the stored planes, so charging the decoded form prices it
twice the bytes it writes — which is how this slab once refused a 4-bit model at every budget, with
half of a 24 GiB slab empty. A decoded slot is the other way round: ~1.95x the stored bytes on the
containers measured, and that is the price of admission for a form no row can read. The source picks
which family is charged, and the source is resolved before the slab is sized, so a slot is never
priced in one family and filled in the other.

The tables are the slab's index: one device array of pointers a (layer, part), holding both parity
classes' entries, filled once. An entry for an expert the tail does not hold points at slot 0's
plane, because the kernel resolves a block's weight pointer unconditionally and a null entry would
fault. The slab is allocated with the engine's owner cleared — an ordinary device allocation rather
than a pageable one, so a fleet transition cannot page the residents out — and because that keeps it
out of the fleet's per-owner accounting, this file keeps its own process-wide ledger of what each
card has been committed and subtracts it from the next tail's capacity.

What this does not prove: a slot's layout is a layout, not a format check. What refuses a row that
would read a multi-plane encoding as plain int8 is the weight filter at selection, and what refuses
a form no codec decodes is the codec table's own refusal, by name.

## What a layer costs

What a layer costs is a mailbox pair, one pass's traffic and three launches — and the first is paid
even on a pass whose routing puts no row on the tail card.

**The mailbox pair.** `ct_post` runs before the routed GEMMs and `ct_merge` after them: two kernel
boundaries, and on this rig they cost 31.6 us of a 147 us layer (`core/runtime/cputail.cpp`). A pass
neither arm can serve is not posted at all — `ct_post` answers "the layer stays on the card" from the
mirror's own record of that layer, with no card read, and `rad_block_moe_q.h` then skips the merge on
the same answer, so one decision removes both launches. A posted pass that turns out to hold no tail
expert publishes nothing to the worker and does not wake it (a *quiet* pass).

**The tile.** A routed layer's pass is handed to the mailbox only when it fits `kCtMaxRows` rows and
`kCtMaxSlots` slots (`abi/rad_tail_tile.h`: 256 and 2560, the second being rows × `top_k`). A wider
pass is not posted at all: the tail is not asked, and its experts are read from the file tier by the
rank card on the critical path — the exact cost the tail exists to remove. The tile is therefore the
prefill's throughput knob, and `core/sched/scheduler.cpp` caps the prefill budget to it whenever a
tail is configured, after every other branch has written the budget and against both bounds, since a
model with `top_k` past 10 would otherwise be capped at a row count that can never be posted. A
geometry whose own minimum is past the tile keeps that minimum — the engine is never handed a chunk
that ends off a boundary — and the tail then serves decode only.

Why 256 rows: a 64-row pass re-reads each layer's experts four times more often per row than a
256-row one, and at 64 rows the pair measured 849.6 tok/s of prefill against 1406.7 on the single
card at a 3,570-token prompt, a ratio of 0.60 that is the tile. At 256 rows the pass amortises the
same reads over four times the rows, the mailbox stays 21 MiB of merge plane and 1 MiB of pinned
activation, and decode is untouched: a decode, verify or draft pass is 1..16 rows either way.

**Three launches on the tail card**, whatever the number of experts the layer has:

    moe_gemm_q             gate_up over every expert the tail holds  -> [T, parts * ff] bf16
    gated_had_quant_i8g    silu(gate) * up, FWHT128, int8 a 128       -> [T, ff] i8 + scales
    moe_gemm_q             down over the same set                     -> the merge's plane

One launch a projection, not one an expert: a launch costs ~3.25 us back to back on this rig, so
three launches an expert would be a quarter of the cost. The subset is expressed as a partition —
`expert_offset` gives an expert the tail does not hold a zero-length run and the launcher's block
walk gives it no tiles — and the tail's rows are packed from zero in expert order, with `T` padded up
to a multiple of `top_k` because the kernel forces the last expert's run to end at `T`. Pad rows are
dead (`-1` in `sorted`), cost one padded row of work each and write zeros nobody reads; they are
counted, not forgotten. The kernels are resolved at `M` = `kCtMaxKernM`, 16, because `M` selects the
row of the kernel's table while the tensor's own count is what the kernel tiles, and 16 is where the
stripe arm wins: above it the same kernel takes its tiled arm, which costs more than it saves on a
gate_up of this width.

The pass's traffic is one staged prefix: the activation rows the tail's experts need, gathered on the
host into (token, slot) order — both projections read `a_order="sorted"`, because the launcher has no
gather — copied to the card together with their scales, the compact offsets and the sorted rows. One
copy, not four: a `rad_memcpy_async` on this card is a launch and a round trip, and the tail's four
measured 47 us of a mailbox's attach, more than its three launches.

**The layer-pass window and the poll loop.** A mailbox has to fit inside one layer-pass (~150 us here)
to be free. The merged step waits for the tail's done word in a poll loop, one poll ~0.17 us, and the
merge *counts* its polls rather than timing them — two clock reads inside one kernel are one value to
the compiler, which is how the tail's wait once read 0.0–1.2 us for a wait of ~210 us. Two stamps from
different kernels carry the timing instead: two posts' publishes give the layer-pass, and one post's
publish to a merge's collect gives the window. The done word is published by the card, as the last
packet of the pass's stream (`ct_tail_pub_k`), so the merge sees it when the card finishes and not
when the host's stream sync returns. The worker spins for about one pass's worth and then, on a host
with MWAITX, naps on the mailbox's own line, so a store to `seq` ends the nap; without it, it keeps
spinning.

What this does not prove: 31.6 us, ~150 us, 3.25 us and 0.17 us are this rig's numbers, and the tile's
256 rests on one measured prefill ratio. A card with a different launch floor or link moves them.

## What it serves, and what it needs

A layer is the tail's only if all of this holds, checked at open before anything is allocated:

- its routed GEMM is exactly two `moe_gemm_q` ops, the gate_up and the down of one gated expert
  projection, `[parts * ff, n_embd]` against `[n_embd, ff]`. A layer declaring four classes
  (`moe_gemm_q_mod4`), a third op or a shape that is not that pair stays on the card, with one line
  saying so.
- the gated quantiser is the routed block's own `gated_had_quant_i8g`: the nearest preceding one
  whose `n` is the layer's wider class, not the first op with that name, because a real model
  declares that op for its attention gates and its shared expert as well.
- `n_embd` ≤ 2560 (`kCtFbEmbd`) and the wider class ≤ 640 (`kCtFbFf`), both 128-aligned, with both
  scale groups dividing their axes. Those are the merge's on-card fallback bounds: a layer that
  cannot be recomputed on the rank card when the tail is late is never handed to it.
- the experts are int8 rotated codes read at `i8a8h`, in exactly two parity classes by expert number.

The expert forms it can mirror are the three of *The slab's slot*: the row's own layout, a row's own
hook (`GT_SRC_RELAY`), then a decode with the error the form table states — `trellis` at 2.30e-3 and
`codebook` at 7.60e-3 relative L2 worst case, over a mean of 1.97e-3 and 6.72e-3 on the container
they were measured from (`core/runtime/gtconvert.cpp`). A form in none of the three is refused by
name, before any allocation, with the sentence the codec table gives.

It resolves **two rows**: `moe_gemm_q`, at two geometries — the gate_up and the down — and
`gated_had_quant_i8g` for the activation. Each is asked at the geometry the dispatch will freeze and
each with the weight filter, so a row that would read a multi-plane encoding as plain int8 is refused
at selection instead of computing somebody else's bytes at full speed. Selections are cached by
geometry, so forty identical layers pay three selections rather than a hundred and twenty.

A card whose plugin set resolves neither cannot be a tail. Every one of them is resolved in a
pre-flight before a byte is allocated, and a failure refuses the whole tail with one line naming the
row that refused —

    rank 0: gpu tail off: card 1 (gfx1201) has no moe_gemm_q row that can read this model's routed
    gate_up experts (layer 3, dtype 'i8a8h', ff 512/512); the tail takes no VRAM and serves nothing

— and the same shape for the down projection and for the quantiser, which names `n`, `group` and
`act`. The machinery also has to be there: the tail is off if the mailbox did not open on that rank,
if there is no host pool to mirror from, or if there is no placement plan in reach. A plan whose
claims resolve to no routed expert of this rank is not a quiet off but an error, because the RAM for
them has already been given up.

The card itself is checked as well. `gt_open` refuses a device that is this rank's own card, a device
that is any rank's compute card in this process, a device that already holds another rank's tail, and
a device with no accelerator behind it. The registry is `share()`d from the engine's, never loaded a
second time, filtered to the tail card's architecture and given that card's own tuning cache; peer
access is set false, because nothing the tail runs crosses to another card's memory — it reads pinned
*host* memory.

The numbers in *Measured* were taken on an RDNA4 card (gfx1201) whose library serves those rows for
these models. A card whose library does not cannot be a tail at all, however much VRAM it has.

### The load line says which

The mirror counts its sources as it fills, and `gt_open` prints them, because a line that names only
a number of experts hides the price of the conversion:

    gpu tail: <n> expert(s) copied as the pool holds them, <n> laid out by the row's own hook,
    <n> decoded into the row's int8 form at mirror time -- <form> <n> proj, <rate> us a value

where the tail of the line is the codec tally, per form that was used, with the rate the load
actually reached. When no decode was needed the line ends `no decode was needed` instead. Two lines
above it say what was available: the claimed experts by form — already the row's, laid out by the
row's own hook, decodable, refused — and, when any were refused, how many and the first refusal
verbatim. A model where *none* of them can be served gets one line, takes no VRAM and serves nothing.

What this does not prove: a decode is a different kernel's rounding, not the rank card's arithmetic,
and its bound is a property of the module measured on nine layers of one container. The load line
tells you the decode happened and what it reached; it does not promise the rank card would have
agreed bit for bit.

## Knobs

Five keys, all on the model entry, all spelled exactly as the command-line flag without its leading
dashes (`core/fleet/config.h`). A fleet file that names a sixth is refused at load rather than
silently ignored.

| flag | fleet spelling | default | effect |
|---|---|---|---|
| `--gpu-tail DEV` | `gpu-tail:` | off | HIP index of the tail card, as `cards:` numbers them. A comma list is indexed by rank (at most 16 entries, one a rank, and no two ranks may name the same card — refused at load); a single index applies to every rank. Ignored under `--deterministic`. A card that is the rank's own compute card, another rank's, one already holding another rank's tail, or one with no accelerator gets no tail: the tail does not open, the rank keeps the CPU arm, and the line says which of the five it was |
| `--gpu-tail-budget-mib N` | `gpu-tail-budget-mib:` | 0 (what fits) | the slab's ceiling, on top of `gpu-tail-reserve-mib` and of what an earlier tail of this process committed to that card |
| `--gpu-tail-reserve-mib N` | `gpu-tail-reserve-mib:` | 1024 | VRAM the tail leaves on its card for everything else — a card that also drives a desktop needs this |
| `--gpu-tail-max-experts N` | `gpu-tail-max-experts:` | 0 (fills the slab) | the most experts to mirror; a cap, not a target |
| `--gpu-tail-check MODE` | `gpu-tail-check:` | off | `on` computes the tail's rows on the rank card too and compares them by value. An instrument: it doubles the work it measures |

`--gpu-tail-check` must be off for any measurement. It is the validation pass (*Correctness, and
what a failure does*), not a faster or slower tail.

The environment carries diagnostics only, never deployment settings:

| variable | values | effect |
|---|---|---|
| `RADIANCE_GPU_TAIL_SPLIT` | 0, 1, 2 | `1` syncs and times a pass at every stage mark, so its figures pay the launch floor at each mark. `2` keeps the host half's five marks and drops the stage table, and its figures are the pass as the token pays it |
| `RADIANCE_GPU_TAIL_VERIFY` | n | the first n mailboxes read the merge's plane back and compare it byte for byte against the buffer the kernel wrote, then the mode is spent |

Nothing else is read. A name that is not in these two tables is not a knob.

## Correctness, and what a failure does

`--gpu-tail-check on` runs the tail with nothing permuted: the rank card computes the tail's rows as
well, and the merge compares them against the tail card's instead of copying them. The comparison
accumulates in `GtCheck`, its own struct with its own denominator, so a tail that is wrong in every
row moves its own number rather than being averaged into the CPU arm's. The limit is **two bf16 ulps,
7.8e-3 relative L2** (`gputail.cpp`, `gt_check_report`), and that is not a tuning decision: a bf16 has
8 significand bits, so eps is 7.81e-3 and one ulp is 3.91e-3 relative. A row whose last bit rounds the
other way already reads ~3.9e-3, a set of such rows reads the root-mean-square of that, and this arm
measures 3.120e-03 over 21,031 rows. No environment variable moves the limit. A wrong layout, a dropped
row or a bad scale still reads 0.1–1.0 and is caught as before. CHECK mode that compared *no* row is an
`ERR`, not a pass: an instrument that covered nothing proves nothing.

A tail that is late is correct. The merge waits for the tail's done word up to the CPU arm's watchdog
(`RADIANCE_CPU_TAIL_WATCHDOG_MS`, 2000 by default) and past it the rank card recomputes that layer's
tail jobs from the mailbox with the same arithmetic — that is what a job's four host addresses are
for. The step's output is unaffected, a late pass that has published by the next post lets that post
reclaim the box, and each event is one `WARN` naming the layer. After `RADIANCE_CPU_TAIL_MAX_TIMEOUTS`
events (3) the sticky dead word switches the whole mailbox off for the engine.

Two paths are unrecoverable, and they stop the engine rather than serving a short layer. Both come
from the same fact: the pool was sized *net of* the tail's experts, so those bytes are on one card
and nowhere else.

- **a refused post.** The mailbox could not be claimed while the tail held experts of the layer — a
  mailbox still in flight, or an arm switched off. `ct_post` drops their runs, which makes the pass
  harmless, and flags `declined`. It cannot do better: their weight table entries are null by
  construction and the post has only the slot map to go on, so computing those rows from a weight
  that is not there would be a wrong answer, and a wrong answer is worse than a stop.
- **a timed-out job whose bytes the pool no longer holds** (`kCtJobTailOnly`). The merge's fallback
  has nothing to recompute from, so it flags `unbacked`: the step's rows are not wrong by a little,
  they are missing, and every later pass would read them from an address that is not there.

Both are reported once, by name and layer, by `Ctx::ct_poll` at the step's collect, and its return
stops the engine. A pass that *fails* — any `GtRc::Fail`, which publishes nothing — ends in the first
of the two, because a mailbox that never published stays claimed and the next layer the tail serves is
then refused. So the tail degrades by the timeout, not by the failure: a slow card that still
publishes costs a layer's recomputation, and a broken one ends the run. An expert whose bytes the pool
*still* holds (`kCtJobTail`) is the ordinary case above — correct and slow, never fatal.

What this does not prove: the check compares the tail's rows with the rank card's rows for the same
pass, and only while it is on. It is not a claim that the model's text is bit-identical to a
one-card run: two bf16 kernel tilings do not generate the same text past a near-tie, and the tail's
rows come from a second card's kernels.

## What the counters mean

The load line says whether the tail armed, where, how much slab it took, in slots of what stride,
what budget it was given, what VRAM is left after it, and which modes it opened in. The rest is the
run's account of it, printed at close except where a row below says otherwise:

| counter | answers |
|---|---|
| `layer-passes`, `experts` and `rows` a pass | the tail's shape against the plan's expert count |
| `us a pass`, `us waiting` | the mailbox's wall time, and the time the next one kept it waiting. Waiting small means the tail is the critical path |
| `GB/s of expert bytes read`, `MiB a pass`, `MiB of activation` | the three launches' reads, and the link side reported apart from them |
| `pad rows`, `max padded rows` | what the `top_k` padding cost, and the widest padded row count seen |
| `empty`, `failed` | mailboxes with no tail row, and mailboxes that published nothing |
| `slowest pass`, `over 1 ms` | whether a first pass's module load is the max or every pass is slow |
| `highest plane row` | how far down the merge's plane the down GEMM stored |
| the post's own counters | the layer-passes the post looked at, the host-tier experts that resolved in the pool, the ones the tail held, the rows they carried, and the **quiet** passes — the density of a mailbox, without another run |
| layer-passes never posted | the passes the host skipped entirely, against those it posted: the machinery's exposure at this coverage |
| mirrored experts used, never used | whether the mirror's ranking earned its VRAM; the busiest (layer/expert) pairs follow it |
| the ladder's map | (layer, part) pairs where the map's own resolution came back at the address the fill wrote, printed at open. A mismatch is a mapping bug, said there and not a wrong token later |

`RADIANCE_GPU_TAIL_SPLIT` adds the stage table (at 1) and the worker's host half (at 1 or 2), which
say which side a pass is spent on: the host enqueuing, or the card computing what the host then waits
for.

## Measured

Two models on one rig: an RDNA4 rank card and a second RDNA4 card as the tail. Every row is one
process an arm, 16 warm-up requests discarded, 4 measured, a 29,360-token prompt, 256 tokens out,
`temperature 0`, `ignore_eos`, and the prefix cache reset before each request (the response's own
`cache_n` must be 0, which is how the reset is proven rather than trusted).

| model | arm | prefill tok/s | decode tok/s | ttft | pinned host pool | tail slab |
|---|---|---|---|---|---|---|
| qwen4-35b-a3b | rank card only, experts from the pool | 4,926 | 112.6 | 6.0 s | 25.78 GiB | -- |
| qwen4-35b-a3b | + a second card as the tail, 977 experts | 4,395 | 91.7 | 6.7 s | 22.87 GiB | 2.91 GiB |
| qwen3.8-next-flash | rank card only, experts from the pool | 846 | 46.7 | 34.7 s | 35.71 GiB | -- |
| qwen3.8-next-flash | + a second card as the tail, 11,628 experts | see below | see below | see below | 8.74 GiB | 26.96 GiB |

With the container's own drafter on (the shipped configuration), the qwen4 pair reads 4,773 against
4,109 tok/s of prefill and 189.5 against 157.4 of decode.

**What the qwen4 rows say.** The tail takes 2.91 GiB of host pool away and costs 10.8% of prefill,
18.6% of decode and 0.7 s of ttft. That is the model that does not need a tail: its expert plane is
30.5 GiB, the rank card keeps 27.5 of it, and the pool holds the rest at no per-pass price the two
cards could beat. A second card here is a slower rung used for experts the first card had room for.

**What the flash rows say: an open defect, not a result.** The tail opens on flash -- 11,628 experts
mirrored, the slab verified byte for byte against its sources, the map reproducing the mirror's own
addresses on all 46,512 (layer, part) pairs -- and it takes 26.96 GiB of host RAM away (35.71 to
8.74 GiB). But the first 256-row prefill pass does not come back: the merge's watchdog expires and
the next post is refused, which is the `declined` path and stops the engine. At the 64-row tile the
same first pass times out without a fault; at 256 rows the rank card's routed kernel takes a GPU
page fault first. Both are the same exposure, and neither is understood yet.

That defect is why the tile exists and why this release should not be read as having the prefill it
describes on this model. Before the tile was fixed at all, a wide pass was refused at the card's
launcher and its netted experts were read from address zero -- silently wrong output, which is worse
than the stop above. The next step is the flash path itself: the relay form's first pass on the tail
card is the only shape that has not been made to work, and the two cards' rows for it are the same
rows the one-card run already uses.

### The 2026-12-14 re-measure, and the tile a row can take

Both rows below are `scripts/experiments/gt_tail_bench.sh` on the same rig, one process an arm, one discarded
generation and three measured, 32 tokens out, `temperature 0`, `ignore_eos`, the prompt cold (the
response's own `cache_n` 0), the box shared (each arm's three generations spread ~27%, so a delta
below that is not separable here):

| model | arm | decode tok/s | vs streaming | pinned host pool | tail slab |
|---|---|---|---|---|---|
| qwen4-35b-a3b | rank card only | 138.95 | -- | 10.00 GiB | -- |
| qwen4-35b-a3b | + tail, 1,365 experts | 127.42 | **-8.3%** | 7.05 GiB | 4.06 GiB |
| qwen3.8-next-flash | rank card only | 55.69 | -- | 34.69 GiB | -- |
| qwen3.8-next-flash | + tail, 3,874 experts | 43.76 | **-21.4%** | 25.70 GiB | 8.99 GiB |

The two models run at different prefill tiles, and the reason is the defect this section opened
with. The mailbox compacts the rank card's routing (ct_post_k empties the runs the tail holds and
packs the survivors to the front), so the card's routed launch afterwards carries fewer live rows
than the pass has slots, and the rows past the last live run become the run map's dropped-slot
entries. `moe_gemm_i8a8` (qwen4's gate_up) serves that at the mailbox's full tile: 256-row passes,
measured on both sides. The IQR trellis (`moe_gemm_iqr`, flash's gate_up) does not, above a width
this document can only state empirically:

| flash prefill chunk | what happened |
|---|---|
| 64 rows (1280-row prompt, then 14 requests to 4,244 tokens) | **works**: 5,131 layer-passes, no fault |
| 128 rows | the card's queue faults on the first wide pass (3 of 3) |
| 256 rows | same (3 of 3), and one sitting completed the 68-, 191- and 340-token prompts first |

Every fault is the same one: `HSA_STATUS_ERROR_MEMORY_FAULT` in `moe_iqr_kernel` (MAP true, PK
false) with `moe_blockmap_kernel` as the packet before it, on the rank card's compute queue. 64 rows
is 640 slots, inside the trellis row's decode band (`2 * T <= 3 * n_expert` = 768 here,
libr4d/r4d_moe.hip's `r4d_moe_decode_band`), and that is the only width measured to survive -- but
the band is not the whole story: a 191-row pass (1,910 slots, outside it) completed, so what a
compacted pass may be wide is a limit this sitting bounds and does not explain.

So flash runs `max-num-batched-tokens: 64` and qwen4 runs at 2048, which the mailbox clamps to its
256-row tile. At 64 rows a pass amortises each layer's expert reads over four times fewer rows than
at 256, which is most of the 21.4% above and the reason flash's row is worse than the one the earlier
sitting reported. Making the trellis row serve a compacted pass wider than 64 rows is the work that
closes it, and it is the one thing in this document that is still open.

## Running it

The tail is configured like the rest of the engine, in the fleet file:

```yaml
models:
  qwen4-35b-a3b:
    model: /models/qwen4-35b-a3b-iq8r.rad
    cards: [1]                  # the rank card
    tp: 1
    placement: expert_tiered
    host-pool-mib: 10240        # reduced at bring-up by the bytes the tail takes, floored at
                                # the file tier's pinned staging
    gpu-tail: 0                 # HIP 0 is the tail card, not this rank's card
    gpu-tail-budget-mib: 8192   # the slab's ceiling; 0 would take what the card has
    gpu-tail-reserve-mib: 2560  # left on that card for everything else (a desktop may live there)
    gpu-tail-max-experts: 0     # 0 fills the slab
    gpu-tail-check: off         # an instrument; off for any measurement
```

Then:

```
radiance --config radiance_gpu_tail.yaml
scripts/experiments/gt_tail_bench.sh --fleet radiance_gpu_tail.yaml --model qwen4-35b-a3b
```

The bench derives both arms from the one fleet: the streaming arm is the same entry with every
`gpu-tail*` key removed, the tail arm the same entry with them written in, and it asserts that the
two files differ in nothing else. It grades a row on readiness, on the discarded warm-ups, on the
prompt being cold, on the completion length matching what was asked, and on the row's own server log
showing the mechanism engaged — and prints `FAILED` with the engine's line rather than a number when
it did not. `-h` has the rest of its arguments.
