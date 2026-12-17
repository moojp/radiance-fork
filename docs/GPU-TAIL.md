# GPU tail: a second card for routed experts a rank card cannot keep

`--gpu-tail` (fleet YAML: `gpu-tail:`) names a second GPU per rank to hold and compute routed
experts that do not fit on the rank card, instead of streaming them from pinned host RAM on every
pass. Unset, nothing changes: no state is opened, no slab is allocated, and normal TP and CPU-tail
paths have zero overhead. It is disabled under `--deterministic` and is exclusive with the CPU arm
on any rank that arms a GPU tail.

## How it works

Streaming experts from pinned host RAM is bounded by the PCIe link (~25 GB/s). A second GPU cannot
help by acting as a copy engine, because reading from it over PCIe hits the same link. Instead, the
tail card mirrors its assigned experts once at load into its own VRAM slab and computes them in
place, in parallel with the rank card. Only the pass's activation rows and computed expert outputs
cross the link.

Each routed expert has one home in a fixed hierarchy:

0. **Rank card VRAM** — filled first, hottest experts first.
1. **Tail card VRAM** (`gpu-tail:`) — single tail tier per rank (`TailClaim`, `core/runtime/tail_limits.h`).
2. **Pinned host pool** (`host-pool-mib`) — remaining experts, streamed zero-copy (or served by the
   CPU arm on ranks without a GPU tail).

The tail never participates in TP collectives, leaves `--tp` unchanged, and executes strictly
through the existing kernel plugin ABI (`moe_gemm_q`, `gated_had_quant_i8g`) via a shared
architecture-filtered `Registry` on the tail card.

### Memory trade and bring-up

Because `--host-pool-mib` is pinned at bring-up, tail placement is resolved before allocation
(`core/engine_bringup.cpp`):

1. Ranks with a valid `gpu-tail` entry enable `--weights-disk-tier` so claimed experts can be backed
   by the container instead of pinned RAM.
2. A lightweight probe plan runs and `gt_reserve` selects experts (in the planner's ranking order,
   skipping VRAM-resident experts) up to `gt_capacity`: free VRAM on the tail card minus
   `gpu-tail-headroom-mib`, minus any slab already committed on that card by this process, minus
   `320 MiB` for fixed pass buffers and the tail stream queue, capped by `gpu-tail-memory-mib`.
3. `--host-pool-mib` is reduced by the claimed units' host-pool `slot_bytes` whenever the pool
   exceeds that total (floored strictly above the file stager's pinned staging reserve; a pool
   already smaller than the claimed total nets 0 bytes so overflow experts are not pushed to disk).
4. The real plan marks claimed units with `MoveUnit::tail = true` (skipping host-pool residency) and
   `gt_open` mirrors that exact list into one contiguous VRAM slab. If the tail card can no longer
   back every claimed expert at `gt_open`, startup fails cleanly rather than leaving unbacked slots.

### Slab layout and expert sources

The slab stores one slot per mirrored expert — four 256-byte-aligned regions (`gate_up` codes,
`gate_up` scales, `down` codes, `down` scales) sized to the wider parity class, plus one trailing
guard slot. Each expert is mirrored via one of three paths decided before allocation:

- **native**: the tail card's plugin row reads the container's stored planes directly (byte copy).
- **relay**: the plugin row's layout hook repacks the planes at mirror time (`GT_SRC_RELAY`).
- **decode**: `core/runtime/gtconvert.h` decodes trellis (`~2.3e-3` rel L2) or codebook (`~7.6e-3`
  rel L2) weights into int8 rotated form at mirror time.

The load log reports exact counts per source (and decode rate when used).

### Per-layer execution

The GPU tail shares the CPU arm's mailbox (`core/runtime/cputail.h`, `core/runtime/cputail.hip`):

1. `ct_post_k` checks the rank card's per-`(layer, expert)` slot map (`GtBox::slot_dev`, `>= 0` for
   tail-owned experts), compacts surviving rank-card runs in place (using LDS up to 2,560 slots and
   `CtCtl::sorted_tmp` in rank VRAM for wider prefill passes), and publishes the tail's routing and
   quantised activations to pinned memory. Passes with no tail rows are *quiet* and do not wake the
   worker.
2. The tail worker compacts the active experts for the pass, packs gathered activations, scales,
   offsets, sorted indices, and the four compact weight-pointer tables into a single staged prefix
   (`GtPack`), copies it to the tail card in one `rad_memcpy_async`, and runs three launches on the
   tail card's stream:
   - `moe_gemm_q` (gate_up)
   - `gated_had_quant_i8g` (SiLU * up + FWHT-128 + int8 quantise)
   - `moe_gemm_q` (down) → bulk copy of live rows to the pinned merge plane
   - `ct_tail_pub_k` publishes the done word directly from the tail card.
3. `ct_merge_k` on the rank card waits for the done word and copies the tail rows into `edn`.

Compact `n_expert` kernel rows (`1..32` exact for decode, plus multiples of `32` up to `n_reg` for
wide prefill) are pre-warmed at `gt_open`, and kernel scratch is sized at `M = kCtMaxRows` so
`libr4d` allocates its blockmap for wide prefill passes.

**Tile bounds** (`abi/rad_tail_tile.h`): the GPU tail mailbox accepts passes up to
`RAD_TAIL_TILE_ROWS = 2048` rows and `RAD_TAIL_TILE_SLOTS = 20480` slots (matching default
2048-token prefill chunks up to `top_k = 10` without disabling the >1024-token prefill stager). The
scheduler clamps `--max-num-batched-tokens` to this tile when `gpu-tail` is configured. The CPU arm
keeps its own `16`-row / `256`-slot LDS tile unchanged.

## Requirements

Checked at open before allocating any VRAM:

- Routed layer uses a two-op gated `moe_gemm_q` pair (`gate_up` + `down`) with `gated_had_quant_i8g`,
  int8 rotated activations (`i8a8h`), two equal-width parity classes (`wq0 == wq1`), `n_reg <= 512`,
  `n_embd <= 2560`, and `ff <= 640` (128-aligned, matching `kCtFbEmbd` / `kCtFbFf`).
- The tail card's kernel plugins resolve both `moe_gemm_q` projections and `gated_had_quant_i8g`.
- The tail device is not any rank's compute card, is not already claimed by another rank's tail, and
  has a real accelerator behind it. Ranks whose entry is invalid fall back to the CPU arm and log
  why.

## Configuration

Three CLI / fleet YAML options on the model entry:

| CLI flag | fleet YAML | default | effect |
|---|---|---|---|
| `--gpu-tail DEV` | `gpu-tail:` | off | Tail card HIP index (`--tp 1`: single index; `--tp > 1`: comma list of distinct tail cards, one per rank, max 16). Ignored under `--deterministic`. |
| `--gpu-tail-memory-mib N` | `gpu-tail-memory-mib:` | `0` (auto) | Max VRAM for the tail slab (`0` uses free VRAM minus headroom and fixed buffers). |
| `--gpu-tail-headroom-mib N` | `gpu-tail-headroom-mib:` | `1024` | VRAM left free on the tail card (raise if the card also drives a display). |

Diagnostic environment variables (not deployment knobs):

| variable | values | effect |
|---|---|---|
| `RADIANCE_GPU_TAIL_CHECK` | `0`, `1` | Rank card also computes tail rows and `ct_merge_k` compares them in `GtCheck` (doubles work; validation only). |
| `RADIANCE_GPU_TAIL_MAX_EXPERTS` | `N` | Debug cap on mirrored experts (`0` = fill budget). |
| `RADIANCE_GPU_TAIL_SPLIT` | `0`, `1`, `2` | `1`: per-stage synced timing table + host breakdown; `2`: host-side timing marks without extra syncs. |
| `RADIANCE_GPU_TAIL_VERIFY` | `N` | Byte-for-byte readback check of the merge plane on the first `N` mailboxes. |

Example fleet entry:

```yaml
models:
  qwen4-35b-a3b:
    model: /models/qwen4-35b-a3b-iq8r.rad
    cards: [1]
    tp: 1
    placement: expert_tiered
    host-pool-mib: 10240
    gpu-tail: 0
    gpu-tail-memory-mib: 8192
    gpu-tail-headroom-mib: 2560
```

## Correctness and failure contract

- **Validation (`RADIANCE_GPU_TAIL_CHECK=1`)**: compares every tail row against the rank card's own
  computation in `GtCheck` against a fixed `7.8e-3` relative L2 limit (~2 bf16 ulps). Passing with 0
  checked rows is treated as an error.
- **Timeouts**: `ct_merge_k` waits up to `RADIANCE_CPU_TAIL_WATCHDOG_MS` (default `2000` ms).
  - If the expert still has a host-pool copy (`kCtJobTail`), the rank card recomputes it on-card in
    16-row sub-tiles (`ct_fallback_job`, fixed `1.25 MiB` scratch) and logs a `WARN`. After
    `RADIANCE_CPU_TAIL_MAX_TIMEOUTS` (3), the mailbox switches off cleanly.
  - If the expert's host-pool bytes were netted away (`kCtJobTailOnly`), or if a post cannot claim
    the mailbox while the tail owns experts of the layer (`declined`), the engine stops with an
    `ERR` naming the layer rather than serving corrupt output.

Live telemetry is exposed on `/metrics` (`radiance:gpu_tail_*` gauges and counters, omitted when
GPU tailing is off) and in the dashboard Performance view (`/stats` `gpu_tail` + pass time and
throughput charts). At shutdown, the close summary logs layer-pass counts, mean experts/rows per
pass, pass wall time vs wait time, effective VRAM bandwidth, quiet/failed passes, and merge poll
counts.

## Measured

Hardware: 2× AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB each), Ryzen 7 5800X, 62.7 GiB RAM.
Rank card: HIP 1 (PCIe Gen4 x8, headless). Tail card: HIP 0 (PCIe Gen3 x4 behind chipset, driving
desktop compositor). Model: `qwen4-35b-a3b` (`40L × 256E`, `top_k = 8`, `30.5 GiB` experts, DFlash2
speculation on).

- **Numerical parity (`RADIANCE_GPU_TAIL_CHECK=1`)**: `rel L2 0.000e+00`, `max abs 0.000e+00` across
  `252,677` tail rows (5,665-token prompt + decode, 2048-row prefill tiles, 0 failures).
- **Low-offload A/B (`32k` ctx, 13.4% experts on tail = 1,368 experts / 4.07 GiB slab)**:
  - **System RAM**: pinned host RAM dropped **14.72 GiB → 10.67 GiB** (`-4.05 GiB`).
  - **Decode** (BetterBench 8 categories × 20 passes): `175.0 tok/s` vs `189.1 tok/s` streaming
    (`-7.5%`; concurrency `c=2..8`: `-3.1%` to `-5.3%`, 192/192 OK, 0 failed over 1.87M passes).
  - **Prefill** (2048-row tile): `5,194–5,527 tok/s` across 2k–29k tokens (bounded by HIP 0's
    PCIe Gen3 x4 link at ~3.1 GB/s; 2k depth beats streaming `5,312` vs `3,540 tok/s`).
- **High-context serving (`4×500k` ctx, 81.9% experts on tail = 8,383 experts / 24.95 GiB slab)**:
  - Fits in **21.6 GiB** pinned host RAM (streaming without GPU tail OOMs ~48 GiB RAM), sustaining
    **~107–131 tok/s** decode and **~1,390 tok/s** prefill over the x4 link.
