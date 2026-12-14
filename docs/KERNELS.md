# Kernel Libraries & Benchmarking

Radiance loads kernel libraries from `$RADIANCE_HOME/kernels/*.so` in alphabetical hierarchy order (first matching kernel row wins; `libref` is the last-resort oracle and is refused for production serving unless explicitly requested).

## Shipped Kernel Libraries

| Library | Target | Role |
|---|---|---|
| `libr4d` | AMD RDNA4 (`^gfx12`: `gfx1200`, `gfx1201`, `gfx12-generic`) | Production HIP kernels for RDNA4 |
| `libhalo` | AMD RDNA 3.5 (`^gfx115`: `gfx1151`, `gfx1152`) | Production WMMA HIP kernels (preferred over `libr3d` on `gfx115x`) |
| `libr3d` | AMD RDNA3 (`^gfx11`: `gfx1100..1103`, `gfx1150..1151`, `gfx11-generic`) | RDNA3 HIP kernels (libhalo's, ported); the only device library on `gfx110x` |
| `libr2d` | AMD RDNA2 (`^gfx103`: `gfx1030`..`gfx1036`, `gfx10-3-generic`) | RDNA2 HIP kernels; wave32 VALU, since the family has no matrix cores |
| `libv20` | AMD Vega 20 (`^gfx906`: Instinct MI50/MI60, Radeon VII) | Production HIP kernels for Vega 20 (opt-in via `-DRAD_GPU_TARGETS=gfx906`) |
| `libcdna` | AMD CDNA1 (`^gfx908`: Instinct MI100) | Production MFMA HIP kernels for CDNA1 (opt-in via `-DRAD_GPU_TARGETS=gfx908`) |
| `libgeneric` | All AMD GPU targets (`^gfx`) | Shared hardware-neutral HIP kernels loaded behind `libr4d`, `libhalo`, `libr3d`, `libr2d`, `libv20` and `libcdna` |
| `libavx` | x86-64 CPU (AVX-512 / AVX2+FMA / AVX / scalar) | Production host kernels, runtime-dispatched by CPU feature |
| `libref` | Host C++ | Reference oracle for `rad-kbench` and unit tests |
| `plugin/glm` | AMD RDNA4 (`^gfx12`) + host ref | Fused GLM-5.3-Flash SwiGLU/quant and int8 MLA kernels |
| `plugin/spechub` | AMD RDNA3/4 (`^gfx1[12]`) + host ref | Maximal-coupling speculative draft verification kernels |

## Verifying & Benchmarking with `rad-kbench`

`rad-kbench` verifies every kernel row against `libref` and optionally benchmarks throughput on the local hardware. Rather than committing a stale multi-megabyte snapshot to the repository, generate a report for your own cards and build:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home

# Correctness against recorded fixtures (no model weights required)
build/bin/rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb

# Correctness + speed benchmark + markdown report
build/bin/rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb \
  --bench --report kernels-report.md

# Verify against a specific model container
build/bin/rad-kbench --model /path/to/model.rad --bench
```

### What `rad-kbench` Measures

- **Correctness:** Compares each kernel's output against `libref` (max absolute and relative error) over recorded or model-declared geometries.
- **Speed:** Device kernels are timed via GPU timestamps (`hipEventElapsedTime`) across timed runs after warmup; host kernels use wall-clock time. Memory bandwidth (`GB/s`) is derived from operand bytes read and written.
- **Memory safety:** Allocates 64 KiB red-zone guards on both sides of every operand and verifies they remain untouched after launch (zero out-of-bounds writes).
- **Not covered:** Multi-rank collectives (`allreduce_sum*`, `allgather`, `reduce_scatter`), which require a live tensor-parallel world and are verified by the multi-GPU `ctest --preset gpu` suite instead.

See [`docs/TOOLS.md`](TOOLS.md) for all `rad-kbench` flags and [`docs/OPS.md`](OPS.md) for the op schema contract.

## Checking libgeneric's rows on a card that has none of its own

On Vega 20, MI100, RDNA2 and RDNA3 some ops have no chip-library row, and libgeneric's row serves them (d1set's `attn_cross` and `lora_expand` on libv20, libr2d and libr3d, for example). To check those rows on such a card, name the chip library first, as production loads it, and filter to the ops:

```sh
rad-kbench -m d1-2b-bf16.rad --kernels libv20,libgeneric,libref --op attn_cross --op lora_expand
```

On a card whose chip library has its own row (`gfx1201`), put libgeneric first (`--kernels libgeneric,libref`, or `server.kernels: "libgeneric,libr4d,libref"` for a whole serve) so that libgeneric's row runs instead. `debug-selection: true` under a model prints which row each op resolved to. As of this writing, libgeneric's `attn_cross_bf16` and `lora_expand_scalar` have been run only on `gfx1201`. On `gfx906`, `gfx908`, `gfx103x` and `gfx110x` they have only been compiled.

### Qwen4-Exp's rows (`gen_moe_gemm_iqr`, `gen_hc_*`, `gen_qsa_score_bf16`, `gen_attn_dense_*`, `gen_moe_scatter_i32`, `gen_moe_gather_bf16`)

kbench checks these against libref, except `moe_gemm_q` over IQR experts: libref has no kernel for IQR experts, and kbench reads a stacked table entry's size from `rad_dtype_bytes()`, which is 0 for the plugin-private IQR dtypes. It falls back to drawn weights that the oracle and the kernel do not share, so every IQR expert row, libr4d's included, fails there on zeros. Check those rows end to end instead: serve with `debug-selection: true` to confirm `moe_gemm_q` resolved to `gen_moe_gemm_iqr`, then compare next-token distributions on fixed contexts against the card's own library (`/v1/completions` with `max_tokens: 1` and `logprobs: 20` at each position of one continuation).

On an R9700 (u3 container, TP1, 300 positions of fiction) that gave:

| kernels compared with `libr4d,libref` | top-1 agreement | mean KL (top-20) |
|---|---|---|
| `libr4d,libref` with `deterministic: true` | 297 / 300 | 1.5e-3 |
| `libgeneric,libr4d,libref`, only `gen_moe_gemm_iqr` | 282 / 300 | 1.7e-2 |
| `libgeneric,libr4d,libref`, only the `gen_hc_*` rows | 278 / 300 | 1.9e-2 |
| `libgeneric,libr4d,libref`, every row | 280 / 300 | 1.6e-2 |

That is rounding, not a defect. Against libref, libr4d's own `hc_read_e4m3` and `hc_write_read_e4m3` miss by the same amount as libgeneric's (rel_l2 1.1e-2 and 1.3e-2 on the e4m3/int8 twin codes, where a one-step code flip is expected; 2.1e-3 and 2.5e-3 on the bf16 outputs). This model turns any change in where an e4m3 code or a top-8 expert choice flips into about 1e-2 of KL. Deterministic mode leaves those roundings alone, so it moves the distribution less. Greedy outputs stay fluent and correct either way. They first diverge after 30 to 130 tokens.

On Vega 20 (MI50, `gfx906`, 100 W, TP1, u3 container, `profile-ops`), `hc_write_read` was measured at 49% of a decode step's device time (365 us a call) and `moe_gemm_q` at 30% (216 us), with decode at 18 to 21 tok/s from one to six cards (at 7a7f1c5). Both rows were shaped for many rows: at M = 1 the hc read launched 1, 32 and 16 workgroups on 60 CUs, and the expert kernel put four sorted rows (four different experts at decode) in one workgroup, walked them one after another, and needed 135 VGPRs for it, one wave a SIMD. Up to 32 rows `gen_hc_read*` / `gen_hc_write_read*` now take four launches shaped for the mixing matrices (`gen_hc.hip`'s header), and `gen_moe_gemm_iqr` takes one sorted row a workgroup whenever a call has fewer sorted rows than experts (about 51 VGPRs on `gfx906`, four waves a SIMD). Both were checked on the host with [HIP-CPU](https://github.com/ROCm/HIP-CPU), whose waves are 64 lanes wide: the expert kernel's outputs are bit for bit the four-row kernel's, and the new hc launches match the old ones to rounding (h bit for bit; x, the inject gates and the twins identical in 22 of 23 cases, and in the other one x value of 4,096 one bf16 step apart, with its twin codes; n 256 to 2048, hc 2 to 4, lowrank 64 to 256, M 1 to 32, bf16 and E4M3 mixing, fused and not). Measured by Dale/Gadget at dce0083 on one MI50: `hc_write_read` 55 us a call, `moe_gemm_q` 66 us, decode 60 tok/s at TP1 (71 at TP2), and `rad-kbench --op hc_` against libref on the u3 container 120 of 120 passed (worst rel_l2 1.7e-2).

At prefill the same measurement (about 3,500-token prompts, one MI50, dce0083) put `moe_gemm_q` at 61% of device time, about 1 TOPS of int8 work against about 13 for the dense `gemm_nt_q` on the same card, and `hc_read` at 24%. A call with at least as many sorted rows as experts now takes `gen_moe_iqr.hip`'s grouped kernel: 32 sorted rows and one 16-row weight tile a workgroup, the tile decoded once for each run of rows that share an expert, eight 128-K blocks at a time into LDS as packed int8, and one dot4 per four (weight, row) products (120 to 124 VGPRs on `gfx906`, two waves a SIMD). Past 32 rows `hc_read`'s down and mix launches share each mixing-matrix load across 16 rows instead of 4. Both keep every row's arithmetic in the same order, and on HIP-CPU their outputs are bit for bit the previous kernels' (the expert kernel in 22 cases, including ragged expert groups, experts with no rows, dropped slots and rows outside the sorted range; the hc launches in 13). Measured by Dale/Gadget at e268a41 (one MI50, same prompts): prefill 245 -> 384 tok/s on one card and 394 -> 574 on four, `moe_gemm_q` gate_up 1.00 -> 1.82 TOPS and down 0.58 -> 0.84, `hc_read` 43.0 -> 19.5 ms a call, decode unchanged with byte-identical greedy output.

The down projection's K is 512, four 128-K blocks a run, so a run's fixed cost weighs more there. The grouped expert kernel now forms a row's sixteen sums together by halving (the same lane pairs as `gen_wave_sum32`, in its order, so the same bits: 16 shuffles a row instead of 80), and at 2- and 3-bit codes a slab of four blocks or fewer is decoded by two groups a block, half the tile rows each (not at 4 to 7 bits, where the second decode body spills on `gfx906`). Past 32 rows `hc_read`'s down product takes two lowrank outputs a group, so each load of N serves both (57 to 64 VGPRs on `gfx906`, four waves a SIMD). Both are bit for bit their previous output on HIP-CPU (22 and 15 cases) and are not yet timed on Vega 20.

Measured by Dale/Gadget at 5a030b2 (one MI50, same prompts): prefill 384 -> 465 tok/s, `moe_gemm_q` down 0.84 -> 1.30 TOPS and gate_up 1.82 -> 2.30, and `hc_read` unchanged at 19.4 ms a call (19.5 before), so the down product's N loads were not what held it. `--profile-ops` times `hc_read` as one op. To see where a prefill read's time goes, set `RADIANCE_HC_SPLIT_TIMING=1` in the server's environment alongside `profile-ops: true`: `gen_hc.hip` then synchronises the stream before the norm launch and after each of norm, down and mix, reads the host clock at each point, and writes a cumulative line to stderr every 80 prefill reads per device and once at exit (`[hc_read split] device D ...: R prefill reads, rows/read; norm ... ms (us/read), down ..., mix ...`). Reads of 32 rows or fewer (decode) are not timed; a read whose synchronisation fails is counted on its own `NOT timed` line with the error. Syncs and not HIP events: the AQL backend owns the engine's streams and refuses `hipEventRecord` on them (error 801, as Dale/Gadget found on the first version), while it serves `hipStreamSynchronize`. The waits serialise host and device, so only the split is meaningful, never the step time it was taken in. Unset, or set to anything other than `1`, nothing changes: the device code is byte-identical to 5a030b2's on `gfx906` and `gfx1201`, and on HIP-CPU the outputs are bit for bit 5a030b2's in all 15 hc cases with the switch off and with it on.

Against llama.cpp on the same cards (its MMQ path, `ggml-cuda/mmq-vec-dot.cuh` and `vecdotq.cuh`) and against libv20's own dense `iqr_tiled_kernel` (`v20_gemm_iqr.hip`, about 13 TOPS on one MI50 on this trellis format), the grouped expert kernel's inner loop is the outlier: both of those form a whole quant block's dot in int32 per output and scale it once, about 35 VALU operations per 128 multiply-adds, where the grouped kernel gives each lane four K values of a block and so follows every dot4 with a conversion, a multiply and an add, about 128. Keeping its output bits keeps that layout. Prefill-shaped expert calls (at least as many sorted rows as experts) are now served by default by `moe_iqr_tiled_kernel` instead (it was opt-in behind `RADIANCE_MOE_IQR_TILED=1` until Dale/Gadget measured it, below; that variable is no longer read): libv20's shape and chain, 32 sorted rows and 128 output columns a workgroup, the eight 16-row weight tiles decoded into LDS per 128-K block beside the run's activation words, an exact int32 block dot per output, and `acc + (float)sub * (a_scale * fold)` once per block. That is a numeric change: on HIP-CPU over the 22 expert cases it matches a host transcription of that chain bit for bit in every computed output, writes the grouped kernel's zero and untouched rows, and differs from the grouped kernel in 0.005% to 0.012% of outputs (2,104 of 2,232 differences one bf16 step, 50 two, 75 more only at |y| <= 1.5e-5 where the median |y| is 0.4, and 3 where the exact block sum is 0); the mean error against a double-precision reference is the same to three digits. On `gfx906` it takes 85 to 88 VGPRs with no VGPR spills (SGPR spills to 32 to 64 B of scratch at 3, 5, 6 and 7 bits, against the grouped kernel's 16 B), 21,376 B of LDS, two waves a SIMD. Measured by Dale/Gadget at f8f9c7a with it switched on (one MI50, about 3,500-token prompts): prefill 464 -> 705 tok/s, `moe_gemm_q` gate_up 5.89 TOPS and down 5.17, decode unchanged; greedy output forks from the exact path's at character 138 of his test, as expected: that 62-token prompt's 496 sorted rows already take the tiled kernel. **The default therefore changes the last bits of prefill expert outputs, and so greedy text, against every earlier commit.** `RADIANCE_MOE_IQR_EXACT=1` in the server's environment restores the grouped kernel: with it set the output is byte for byte what the default gave before this change (on HIP-CPU, all 22 expert cases), and with nothing set it is byte for byte what `RADIANCE_MOE_IQR_TILED=1` gave before (same 22). The device code is unchanged (identical `gfx906` and `gfx1201` assembly); only the host-side choice moved. Decode-shaped calls never take the tiled kernel.
