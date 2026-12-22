# BENCHMARKS — Protocol and Results

No number is recorded here without: arm, flags, context length, reps,
cache state, and container/image revision. "Speedup" always means
matched dense twin on identical flags — never vs. a different config.

## Arms (dense twin rule)

| Arm | Build | KV | Draft | Sculpt |
|---|---|---|---|---|
| `dense` | Dev build, flag off | `i8` | DFlash2, 7 tokens | off |
| `sculpt-x06` | Dev build, flag on | `i8` | DFlash2, 7 tokens | `x=0.06, f=0.5` |
| `sculpt-x20` | Dev build, flag on | `i8` | DFlash2, 7 tokens | `x=0.20, f=1.0` |

All arms: TP=2, `max-model-len: 262144`, `max-num-batched-tokens: 2048`,
`max-num-seqs: 1`, same model file (`muse15-u5.rad`), same port harness.
Record the exact flag set once (`SC-003`) and do not change it mid-study.

## Protocol

1. **Cold cache:** distinct prompt per rep (unique tag), or
   `POST /reset_prefix_cache` before each arm. Verify `cache_n == 0` /
   `n_cached == 0` in the response; discard and re-run if not.
2. **Warm-up:** one unmeasured run per shape first (tape recording,
   code objects, pool growth).
3. **Reps:** ≥2 per cell (target 3); report median + spread. A cell with
   spread >5% is `UNSTABLE`, not a result.
4. **Lengths:** 32,612 · 65,168 · 129,261 · ~260,000 tokens (mirror
   upstream table) plus `--diagnose-prefill 1024,4096,16384,65536,
   131072,262144` for step-level data.
5. **Metrics per request:** `prompt_ms`, `prompt_per_second`,
   `ttft_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`,
   `cache_n`, `prompt_n` (from `/v1/completions` `timings`).
6. **Tools:** `radiance-compose/glimmer-ab-bench.py` (PP/decode probes)
   and `radiance --diagnose` (prefill sweep, step p95). `--profile-ops`
   only for relative op attribution, never for headline speed.
7. **Quality (separate from speed):** needle harness — single-needle,
   multi-key, multi-value, multi-query, distractor keys — scored as
   fraction of reference values in the final answer, greedy, same seeds
   in every arm. Speed and quality are reported in separate tables.

## Results — speed (empty until Phase 5)

| Prompt tokens | Dense TTFT | Sculpt x=0.06 TTFT | Ratio | Sculpt x=0.20 TTFT | Ratio | Reps / spread |
|---:|---:|---:|---:|---:|---:|---|
| 32,612 | — | — | — | — | — | — |
| 65,168 | — | — | — | — | — | — |
| 129,261 | — | — | — | — | — | — |
| ~260,000 | — | — | — | — | — | — |

## Results — quality (empty until Phase 5)

| Context | Dense | Sculpt x=0.06 (easy / hard) | Sculpt x=0.20 (easy / hard) | n per cell |
|---:|---|---|---|---|
| 32K | — | — | — | — |
| 65K | — | — | — | — |
| 130K | — | — | — | — |
| 260K | — | — | — | — |

## Baseline (Phase 0 — dense only, before any Sculpt build)

### `--diagnose` prefill sweep (SC-001, 2026-12-20)

Dev build `/build/gpu` (pinned 2.11.0 + Sculpt integration, flag **off**),
TP=2, `kv-cache-dtype: i8`, `max-model-len: 262144`,
`max-num-batched-tokens: 2048`, `max-num-seqs: 1`, DFlash2 7 tokens,
`diagnose-runs: 2` (one unmeasured warm-up), `diagnose-tokens: 32`,
prefix cache emptied before every run. Verdict: valid, stable.
Results: `/tmp/opencode/sculpt-serve-20261220-023631/diagnose.json`.

| Requested | Prompt tokens | prefill tok/s (median / min–max) | TTFT ms (median) | Prefill chunk ms (median) | ms/decode step |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1,011 | 3,246.1 / 3,246.1–3,262.2 | 309.9 | 316.9 | 27.79 |
| 4,096 | 4,055 | 3,348.6 / 3,348.6–3,357.4 | 1,207.8 | 606.9 | 28.77 |
| 16,384 | 16,213 | 3,251.6 / 3,251.6–3,255.7 | 4,979.8 | 620.3 | 29.02 |
| 65,536 | 64,928 | 2,813.3 / 2,813.3–2,818.7 | 23,034.8 | 713.2 | 29.78 |
| 131,072 | 129,879 | 2,364.2 / 2,364.2–2,374.6 | 54,694.8 | 844.6 | 30.69 |

262,144 skipped by the engine: a 262,144-token prompt plus 32 decode
tokens exceeds `max-model-len`. The 262K A/B cell (SC-050) must use a
prompt of ≤262,112 tokens. Caveats from the run: raw-text prompts (no
chat template), host load average 10.4, cards started runs at
61–85 °C — treat as a baseline shape, not a headline number.

### `glimmer-ab-bench.py` (SC-002)

| Source | Lengths | prompt_per_second | ttft_ms | Notes |
|---|---|---|---|---|
| `glimmer-ab-bench.py` | 16K, 65K | — | — | pending (next GPU window) |

## Profile attribution — pristine dense vs. Sculpt x=0.06 (SC-041, 2026-12-20)

`--profile-ops` window (`radiance-compose/sculpt-profile-run.sh`):
pristine tag `v2.11.0` built from a clean worktree (`/build/pristine`)
vs. modified tree (`/build/gpu`), identical TP=2 / i8 / DFlash2 /
`max-model-len: 262144` / 2048-token chunk config, 32K + 65K fox
probes, `max_tokens: 16`, `RADIANCE_PROFILE_EVERY=16`. Profiled runs
are **not** comparable with unprofiled runs (syncs restored); use only
for op attribution. Raw logs:
`/tmp/opencode/sculpt-profile-20261220-074246/`.

| Probe | Pristine dense | Sculpt x=0.06 |
|---|---:|---:|
| 32,516 tokens | 2,622 tok/s, TTFT 12,401 ms | 290 tok/s, TTFT 112,234 ms |
| 65,016 tokens | 2,335 tok/s, TTFT 27,841 ms | 256 tok/s, TTFT 254,452 ms |

Final cumulative dump (rank 0; rank 1 within ~3%):

| Op | Pristine dense | Sculpt x=0.06 |
|---|---:|---:|
| `sculpt_attn_sel` | — | 624 calls, 314,796 ms, 504 ms/call (**86%** of sculpt total) |
| `sculpt_select` | — | 624 calls, 12,585 ms, 20.2 ms/call (3.4%) |
| `attn_paged` | 3,076 calls, 6,780 ms, 2.20 ms/call | 2,110 calls, 2,076 ms, 0.98 ms/call |
| `gemm_nt_q` | 21,298 calls, 18,441 ms | 19,042 calls, 21,199 ms |
| `all_reduce` | 6,222 calls, 11,229 ms | 5,526 calls, 11,792 ms |
| **Total (rank 0)** | **40,032 ms** | **366,263 ms** |

Conclusion: `sculpt_attn_sel_kernel` dominates the *current* gap
(86% of the sculpt total), but `sculpt_select` is already too slow
to ever win on its own. Split by layer type (final rank-0 dump):

| Path | Calls | Total | Avg/call |
|---|---:|---:|---:|
| Pristine `attn_paged`, full layers (`window=0`) | 754 | 4,475 ms | 5.94 ms |
| Pristine `attn_paged`, sliding layers | 2,322 | 2,305 ms | 0.99 ms |
| Sculpt `sculpt_select` (replaces full-layer `attn_paged`) | 624 | 12,585 ms | 20.17 ms |
| Sculpt `sculpt_attn_sel` | 624 | 314,796 ms | 504.48 ms |

`sculpt_select` alone is 2.81× the entire dense full-layer
`attn_paged` cost it replaced (2.69× on rank 1: 12,585 vs. 4,684 ms).
Even with `sculpt_attn_sel` at 0 ms, the sculpt total would be
51,467 ms vs. pristine 40,032 ms — still slower. Per-chunk selection
recompute is therefore *not* negligible in absolute terms; it just
pales next to the attention kernel today.

**Win condition:** `sculpt_select` + `sculpt_attn_sel` combined must
beat dense full-layer `attn_paged` (4,475 ms / 754 calls, rank 0) —
i.e. < ~7.2 ms/call combined at the sculpt call count (624), assuming
other ops unchanged. Both kernels need work: tiled
`sculpt_attn_sel_kernel`, and a faster `sculpt_select` (currently
20.17 ms/call vs. a 5.94 ms/call dense-attention budget).

### Hot vs. expand split (Phase A, 2026-12-20)

`r4d_sculpt_device_test` with `R4D_SPLIT_TIMING=1`, plain `hipEvent`
timing at serve grid sizes (`max_seg=64`, `max_page=2048`, `qlen=2048`,
i8, single seq, median of 5). Entry skips one kernel via
`R4D_SKIP_HOT` / `R4D_SKIP_EXPAND` (diagnostic only). Raw:
`/tmp/opencode/sculpt-split-20261220-093235/split-timing.log`.

| ctx | full | hot_only | expand_only | hot share |
|---:|---:|---:|---:|---:|
| 32,516 | 25.334 ms | 2.406 ms | 22.873 ms | 9.5% |
| 65,016 | 49.408 ms | 2.532 ms | 46.647 ms | 5.1% |

Conclusion: **expansion dominates** — 90% at 32K, 94% at 65K, and it
doubles with `ctx` (candidate-page rescan per query page). Hot is
flat (~2.5 ms/call) because it only recomputes finalized segments
and the 128-pass argmax loop is bounded by segment count, not `ctx`
per se. Caching hot alone would save at most ~2.5 ms/call; the fix
that matters is cached page representatives for expansion scoring.
(Serve `--profile-ops` average was 20.17 ms/call; device-test full
25.3/49.4 ms at the two ctx values brackets it — serve calls span
all ctx values from 2048 up, not just the final chunk.)

### Phase B `sculpt_attn_sel` diag variants (2026-12-20)

Device-test `R4D_ATTN_TIMING=1`, hipEvent median of 5, `qlen=2048`,
i8, single seq. Gate: < ~5 ms/call (dense chunks no worse than
`attn_paged`). Raw: `/tmp/opencode/sculpt-gpu-20261220-153901/`.

| Variant | ctx 4096 (dense) | ctx 20000 | ctx 65016 | Notes |
|---|---:|---:|---:|---|
| v3 `__shfl_xor_sync`, `B_SUB=8` | 38.9 | 96.1 | 145.1 ms/call | vgpr 141, sgpr_spill 91 |
| `R4D_ATTN_DIAG_DSSWIZZLE` (`warp_sum4_xor32`) | 37.3 | 86.1 | 132.7 | vgpr 136, sgpr_spill 144 |
| `R4D_ATTN_DIAG_BSUB4` (+ `ok_mask`) | 36.1 | 90.7 | 134.8 | `ok_mask` now unconditional |
| `DSSWIZZLE + BSUB4` | **31.4** | **78.3** | **117.1** | vgpr 116, sgpr_spill 70 (i8) |
| `R4D_ATTN_DIAG_NOSHFL` (floor) | 23.8 | 59.9 | 90.9 | shuffle ≈ 38% of cost |
| `R4D_ATTN_DIAG_NOGATHER` | 35.9 | 89.9 | 136.5 | global gather ≈ 7% |

Disassembly ground truth (extracted `.hsaco`): `__shfl_xor_sync`
lowers to `ds_bpermute_b32` with per-step permute-vector setup;
`ds_swizzle` buys only ~10% because LLVM already batches all 4 rows
per XOR step. `v_writelane`/`v_readlane` present (1,236 in the i8
kernel alone) confirming SGPR-spill traffic; `B_SUB=4` + `ok_mask`
halves it but the kernel is still ~6–23× over the gate. Scalar
wave32 dot-loop micro-optimisation is shelved: next structural step
is `(q_tile, kv_head)` sharing / WMMA for contiguous tiles.

## Acceptance thresholds (to be set before Phase 5, not after)

- Speed: Sculpt must beat dense on `prompt_per_second` at ≥130K with
  spread <5%, and not regress decode (`predicted_per_second`,
  draft acceptance) beyond measurement noise.
- Quality: shipped `x` must not lose single-needle answers; hard-case
  loss vs. dense must be reported with CIs, and `x=0.20` is the fallback
  if `x=0.06` loses materially. Thresholds are recorded here when set —
  do not move them after seeing results.
### Phase B WMMA `sculpt_attn_sel` (2026-12-20, promoted to production)

Device test `R4D_ATTN_TIMING=1`, i8, qlen 2048, median of 5, unsharded
(32 q heads / 2 kv heads, single launch). Default path after promotion
(window 20261220-192757): parity PASS all cases (worst rel 0.0076 bf16
sparse, 0.00688 i8), rank-3 + rank-2.

| ctx | WMMA ms/call | Best scalar diag (DSSWIZZLE+BSUB4) | Speedup |
|---|---|---|---|
| 4096 (dense) | 2.47 | 31.4 | 12.7x |
| 20000 (sparse) | 6.01 | 78.3 | 13.0x |
| 65016 (sparse) | 10.27 | 117.1 | 11.4x |

qlen 256: 0.67-1.73 ms/call. Gate < ~5 ms/call met only at ctx 4096 on
the unsharded device test; TP=2 serve has 1 kv head per rank (half the
grid.y work), so per-rank serve cost is expected ~half. Bugs fixed en
route: partial-tile stale `key_pos` (idx<n mask), i8 double-scale
(`i8x8_to_f16x4w` already folds scale), bf16 WMMA precision (DT16<1>
f16 for both paths, as dense prefill), and per-warp `hi=pos` tile
walk (block-uniform blk_hi/blk_lo/blk_max_used/tt range with
blk_any_d/blk_any_s guards; warp 0 passed, warps 1-15 re-scored stale
keys). Hot/expansion empty iterations already skip `load_tile`:
`tile_n==0` guard per tile, `sel_count==0` skips the page loop
entirely, `p<0` continues before staging.

### Phase C cached `sculpt_select` (2026-12-20, window 20261220-205122)

Device test `R4D_SPLIT_TIMING=1`, i8, qlen 2048, median of 5, warm
cache (first call populates, reps timed after). Uncached numbers
re-measured in the same window (full 27.606/54.652 ms).

| ctx | uncached full | cached warm full | uncached expand | cached warm expand | cached hot |
|---|---|---|---|---|---|
| 32516 | 27.606 ms | 11.665 ms | 24.975 ms | 11.465 ms | 0.013 ms |
| 65016 | 54.652 ms | 19.633 ms | 52.028 ms | 19.659 ms | 0.013 ms |

Hot cache hits make the hot kernel a no-op (0.013 ms). Rep cache
halves expansion cost; the remainder is per-chunk query reps +
scoring + top-xt (query reps are deliberately not cached). Cached
tables are index-identical to the libref oracle in all 8
interleaved/reset cases (2 layers, shared transient scratch).

### Serve --profile-ops gate check (2026-12-20, window 20261220-210629)

TP=2, x=0.06, probes 32,516 + 65,016 tokens, both ranks aggregated.
Profile-ops perturbs absolute timing; use for relative attribution.
Per-op us/call (avg over all rows):

| op | avg us/call | note |
|---|---|---|
| sculpt_select (cached, warm) | 8,696 | reset+hot+expand in one op |
| sculpt_attn_sel (WMMA) | 4,113 | beats dense full-layer attn |
| dense attn_paged window=0 (pristine) | 4,226 | full layers only |

Combined sculpt cost 12.8 ms/call vs dense 4.2 ms/call: the
~7.2 ms/call combined win condition is NOT met. WMMA attention
alone is at parity with dense; sculpt_select (8.7 ms/call) is the
whole regression. End-to-end probe rates (profiled): sculpt
2,278/2,086 tok/s vs pristine 2,563/2,304 (32k/65k) — ~11% slower,
attention being a minority of prefill cost. Next target: expand
kernel scoring/top-xt, not attention.

### Parallel expand scoring + top-xt (2026-12-20, window 20261220-214053)

Candidate scoring parallelized (one ci per thread, d ascending,
strict-> over kPairs in order, streaming reps from rep_cache) and
top-xt parallelized (strided scan + shared top_bv/top_bi reduction,
LDS uint64_t taken_bits). Parity PASS all cases incl. 8 cached
interleaved/reset. Cached warm split timing (qlen 2048, i8):

| ctx | cached full (before) | cached full (after) | cached expand (after) |
|---|---|---|---|
| 32516 | 11.665 ms | 6.052 ms | 6.112 ms |
| 65016 | 19.633 ms | 6.608 ms | 6.596 ms |

Nearly flat with ctx (was linear). Remaining cost is the per-ci
build loop (barriers + cached rep loads), not scoring/top-xt.
Bug found en route: nvalid was tid-0-local, so threads 1..127
computed xt=0 and exited, leaving stale top_bv/top_bi for thread
0's reduction -- fixed with shared nvalid_sh.

### Cached-branch staging + query-rep stride (2026-12-20, window 20261220-215248)

Cached branch no longer stages reps into shared kr (parallel
scoring streams rep_cache directly); query-rep peak/outlier scan
strided over (pos, h) pairs instead of every thread scanning all
2048 pairs. Parity PASS all cases. Cached warm split timing:

| ctx | cached full (prev) | cached full (now) | cached expand (now) |
|---|---|---|---|
| 32516 | 6.052 ms | 0.715 ms | 0.698 ms |
| 65016 | 6.608 ms | 1.023 ms | 1.030 ms |

The redundant staging/scan was the remaining bottleneck, not
scoring or top-xt. Uncached path unchanged in structure (still
~20.8/44.1 ms full) -- serve always uses the cached form.

### Serve gate re-check after expand fix (2026-12-20, window 20261220-215951)

TP=2, x=0.06, probes 32,516 + 65,016, both ranks aggregated:

| op | avg us/call | previous (210629) |
|---|---|---|
| sculpt_select | 2,196 | 8,696 |
| sculpt_attn_sel | 4,013 | 4,113 |
| dense attn_paged window=0 (pristine) | 5,946 | 4,226 (outlier; 5,983 in 214800) |

Combined sculpt 6,209 us/call vs dense 5,946: at parity, and the
~7.2 ms/call combined win condition is met. End-to-end probes:
sculpt 2,426 / 2,349 tok/s vs pristine 2,515 / 2,306 (32k/65k) --
sculpt now faster at 65k. The remaining sculpt_select cost is
first-chunk/uncached work (device-test cached warm is 0.7-1.0 ms).

### SC-050 speed A/B at 130K/260K, x=0.06 (2026-12-20, window 20261220-220918)

TP=2 / i8 / 262144 / 2048 batched / DFlash2 7, matched max_tokens=16,
2 cold reps per cell (fox + city bodies), 120s cooldown between arms.
Median prompt rate / TTFT:

| target | dense tok/s | sculpt-x06 tok/s | ratio | dense TTFT | sculpt TTFT |
|---|---|---|---|---|---|
| 129,261 | 2,385.2 | 2,587.5 | 1.085x | 54,206 ms | 49,971 ms |
| 260,000 | 1,830.9 | 2,477.8 | 1.354x | 142,053 ms | 104,974 ms |

Wide net TTFT gap at 260K (35.1 s saved). Decode probe (uncontrolled
single sample): dense 149.4 tok/s draft_acc 193/448 (43.1%) vs
sculpt-x06 145.6 tok/s draft_acc 210/322 (65.2%) -- denominators
differ, so this is not an SC-051 measurement.

### SC-052 needle recall (2026-12-20, window 20261220-222826)

Single (3 needles) + multi (4 needles) recall over fox distractor
filler, greedy decoding, identical prompts per arm. Note: fox body
is ~40 tokens/repeat, so actual prompt_n is 50,091 / 100,091 /
198,891 (targets 32,612 / 65,168 / 129,261). Recall by length:

| arm | 32K target | 65K target | 130K target | overall |
|---|---|---|---|---|
| dense | 0.875 | 1.000 | 1.000 | 0.958 |
| sculpt-x06 | 0.833 | 1.000 | 1.000 | 0.944 |
| sculpt-x20 | 0.875 | 1.000 | 1.000 | 0.958 |

Each arm missed exactly one depth-0.90 needle at the smallest
length (dense and x20 both missed gold/9471; x06 missed
crimson/1904). No x=0.06-specific dip at 65K/130K; small sample
(7 needles/arm/length), so treat as parity, not proof.

### SC-051 draft acceptance A/B (2026-12-20, window 20261220-231115)

32K fox prefill + 256-token generation, 10 reps/arm, aggregate
draft_n_accepted / draft_n:

| arm | draft_acc | prompt tok/s | pred tok/s (median) |
|---|---|---|---|
| dense | 2240/2240 (1.000) | 2000.3 | 195.5 |
| sculpt-x06 | 2091/3297 (0.634) | 2547.7 | 270.2 |
| sculpt-x20 | 2012/3871 (0.520) | 1949.1 | 186.1 |

Bimodal: most sculpt reps accept 224/224 (and run faster than
dense, ~270 tok/s), but 2-3 of 10 reps collapse to ~15-30%
acceptance (43-94 tok/s). x=0.20 does not fix it (3 bad reps,
aggregate 0.520). Previous 10-rep window agreed: x06 0.507.
Sparse prefill perturbs hidden states enough that generation
sometimes leaves the easy-to-draft manifold; decode acceptance
is a real cost of enabling Sculpt, independent of x.

### SC-051 follow-up: greedy isolation (2026-12-21, windows 20261221-035319 / -040006)

Same 32K fox prompt, `temperature: 0`, `return_tokens: true`
(token-id SHA-256 recorded per rep; first divergence vs. rep 0).
5 reps/arm in window -040006 (10 reps/arm in -035319):

| arm | draft_acc | prompt tok/s (median) | pred tok/s (median) | token_sha256 (all reps) |
|---|---|---|---|---|
| dense | 1120/1120 (1.000) | 2241.9 | 270.9 | `e01e61a5dd7488bf` |
| sculpt-x06 | 1120/1120 (1.000) | 2340.9 | 198.8 | `e01e61a5dd7488bf` |

Every rep in both arms is token-for-token identical to rep 0
(`first_divergent_token_vs_rep0: null`, `all_reps_token_identical:
true`), and the sculpt output hash equals the dense hash — so
under greedy decoding sparse prefill does not shift the tail
argmax path for this prompt, and Phase C cache reset is clean
on back-to-back identical requests (no rep-1 vs. reps 2+ split).
The sampled bimodality above is therefore sampling-sensitivity
(near-tie flips amplified by draft verification), not a
stateful reset bug and not deterministic tail-chunk drift on
this prompt. Caveat: single prompt, greedy only; the sampled
acceptance cost remains real for sampled serving. Note:
`pred tok/s` flipped between the two greedy windows (dense
199.7 / sculpt 271.0 in -035319 vs. dense 270.9 / sculpt 198.8
in -040006) despite identical acceptance and token hashes, so
treat pred tok/s from this harness as unstable, not an arm
signal. The level is not order-dependent (second arm was
faster in -035319, slower in -040006) and is uniform within
each arm, consistent with a clock/DPM state latched at server
start (clocks unmeasured — hypothesis only). No dense-tail-
chunk test is indicated by this result.

### DFlash2 depth × temperature sweep, Sculpt on (2026-12-21, window 20261221-043002)

Sculpt x=0.06/f=512, TP=2, 32K fox prefill (prompt_n=50016) +
256-token decode, 10 reps × 5 temperatures per depth arm,
temperature set per request with paired seeds (round-robin over
reps, so temperature is measured inside one server process).
Depth 7 vs. 15 is the only config difference. Depth 15's
"good" state is 250/255 (0.980) — its structural ceiling, not
a partial collapse.

| depth | T | draft_acc (aggregate) | collapsed reps | pred tok/s (mean / median) | prompt tok/s (median) |
|---|---|---|---|---|---|
| 7 | 0.6 | 2240/2240 (1.000) | 0/10 | 197.2 / 197.2 | 2308.9 |
| 7 | 0.7 | 2243/2247 (0.998) | 0/10 | 196.6 / 197.1 | 2307.1 |
| 7 | 0.8 | 2240/2240 (1.000) | 0/10 | 197.1 / 197.1 | 2309.7 |
| 7 | 0.9 | 2181/2730 (0.799) | 1/10 | 175.4 / 197.0 | 2307.8 |
| 7 | 1.0 | 2145/2891 (0.742) | 2/10 | 172.5 / 197.1 | 2311.0 |
| 15 | 0.6 | 2500/2550 (0.980) | 0/10 | 260.2 / 260.1 | 1251.1 |
| 15 | 0.7 | 2500/2565 (0.975) | 0/10 | 258.7 / 259.8 | 1250.3 |
| 15 | 0.8 | 2500/2550 (0.980) | 0/10 | 260.1 / 260.2 | 1250.6 |
| 15 | 0.9 | 2367/4320 (0.548) | 2/10 | 216.3 / 259.7 | 1250.9 |
| 15 | 1.0 | 2302/5130 (0.449) | 3/10 | 200.9 / 259.8 | 1250.3 |

Findings:
- **Temperature threshold is sharp and depth-independent in
  location:** 0.6–0.8 are indistinguishable (no collapses at
  either depth); 0.9+ collapses appear, and depth 15 is more
  fragile (0.449 vs. 0.742 at T=1.0). Best temperature in the
  tested range: **0.8** (highest value with zero collapses).
- **Depth 15 decodes ~32% faster** (260 vs. 197 tok/s) when
  not collapsed, but **halves prefill throughput** (~1251 vs.
  ~2310 tok/s steady-state, single-variable effect, mechanism
  uninvestigated). End-to-end for this 50K+256 workload at
  T=0.8: depth 7 ≈ 23.0 s vs. depth 15 ≈ 41.0 s — depth 7
  wins wall-clock for prefill-heavy work; depth 15 wins only
  for decode-only (already-prefilled) traffic at T ≤ 0.8.
- Recommendation (Sculpt on): **depth 7, temperature ≤ 0.8**.
  Depth 15 is a decode-only option, not a general default.

### 2-axis sweep at T=0.9/1.0, Sculpt on (2026-12-21, window 20261221-050356)

Same prompt/seeds as the depth×temperature sweep (seed =
1000*rep + canonical temp index, so T=0.9/1.0 reuse seeds
1000*rep+3/+4); top_k=64, top_p=0.95 held per request. Axis 1:
min_p 0.0/0.05/0.10, coupling off. Axis 2: coupling on,
min_p 0.0/0.05. Baseline min_p=0.0 reproduced the previous
window exactly (0.799/0.742 depth 7; 0.548/0.449 depth 15).

| depth / coupling | T | min_p 0.0 | min_p 0.05 | min_p 0.10 |
|---|---|---|---|---|
| 7 / off | 0.9 | 0.799 (1/10) | 0.835 (1/10) | **1.000 (0/10)** |
| 7 / off | 1.0 | 0.742 (2/10) | 0.849 (1/10) | 0.868 (1/10) |
| 15 / off | 0.9 | 0.548 (2/10) | 0.694 (1/10) | **0.980 (0/10)** |
| 15 / off | 1.0 | 0.449 (3/10) | 0.700 (1/10) | 0.812 (1/10) |
| 7 / on | 0.9 | 0.754 (2/10) | 0.843 (1/10) | — |
| 7 / on | 1.0 | 0.737 (2/10) | 0.879 (1/10) | — |
| 15 / on | 0.9 | 0.554 (2/10) | 0.748 (1/10) | — |
| 15 / on | 1.0 | 0.508 (3/10) | 0.826 (1/10) | — |

(cells: aggregate draft_acc, collapsed reps <0.5; depth 15's
ceiling is 0.980 = 250/255.)

Findings: min_p is monotone and is the only lever that fully
clears T=0.9 (0.10 → 0/10 collapses at both depths), but no
setting clears T=1.0 — every T=1.0 cell still has ≥1
collapsed rep; best is depth 7, coupling off, min_p=0.10
(0.868). `draft-coupling: on` at min_p=0.0 does **not**
eliminate collapses (0.754/0.737 depth 7; 0.554/0.508 depth
15 — indistinguishable from off), so outcome 2 is rejected;
coupling only adds a little on top of min_p=0.05. Prefill
halving at depth 15 persists (~1211 vs ~2500 tok/s).
Recommended preset (Sculpt on): **depth 7, coupling off,
min_p=0.10 for T≥0.9** (or cap T≤0.8 for a zero-collapse
guarantee); depth 15 remains decode-only.

### Dispatch-guard experiment: `max_q_len > 8` vs. `> 16` (2026-12-21, window 20261221-080633)

Depth 15, coupling off, T=0.8 / min_p=0.10, top_k=64 / top_p=0.95,
10 paired-seed reps (seed = 1000*rep+2), same 50,016-token fox
prompt + 256 decode as SC-051. Only difference: `sculpt-guard16`
(`c0d7c83a`) raises the Sculpt dispatch guard in
`arch/museglimmer/museglimmer.cpp` from `> 8` to `> 16`, so 15+1
verify steps stay on dense `attn_paged`. Prefill chunks (2048 rows)
use Sculpt in both arms by code inspection.

| arm | draft_acc | collapsed | prompt tok/s (median) | pred tok/s (median) |
|---|---|---|---|---|
| guard8-d15 (`> 8`) | 2500/2550 (0.980) | 0/10 | 1254.6 | 260.9 |
| guard16-d15 (`> 16`) | 2500/2550 (0.980) | 0/10 | 2306.9 | 191.1 |

All 20 reps hit the 250/255 ceiling with identical token SHA-256
(`e01e61a5dd7488bf`), so acceptance is guard-independent here.
Decode is faster with Sculpt verify (261 vs. 191 tok/s, 1.37×).
Harness: `sculpt-guard-test.sh` / `sculpt-guard-run.sh`.

**Correction (2026-12-21, profile + timings windows): the
prompt-speed conclusion above was wrong.** The reps 1–9
`prompt_per_second` values are prefix-cache tail measurements,
not full prefills. Timings window `20261221-082752` (2 identical
requests per arm, unprofiled): req0 is a full prefill in both
arms (`prompt_n=50016`, `cache_n=0`, prompt 2794 vs. 2822 tok/s,
`prompt_ms` 17.90 vs. 17.72 s); req1 is a cache hit in both
(`prompt_n=864`, `cache_n=49152`) with `prompt_ms` 693 vs. 373 ms.
The `--profile-ops` delta window `20261221-081709` (1-req vs.
2-req shutdown dumps) confirms it: the second request adds only
~3.5 s of device op time vs. ~43.6 s for the first, with similar
device deltas in both arms (3576.7 vs. 3541.6 ms) — the
guard8/guard16 tail `prompt_ms` gap is host/clock state, not
device kernel time. Full-prefill end-to-end is a wash
(guard8 ≈ 18.9 s vs. guard16 ≈ 19.1 s for req0); cache-hit
requests are also tied (~1.67 vs. ~1.73 s). Guard `> 8`
(Sculpt verify) is therefore fine — `> 16` buys nothing.
Harnesses: `sculpt-guard-profile-test.sh` /
`sculpt-guard-timings-test.sh`.

### T=1.0 follow-up: min_p 0.12–0.15 / top_p 0.90 (2026-12-21, window 20261221-090256)

Depth 7, coupling off, T=1.0, `top_k=64`, 10 paired seeds
(`1000*rep+4`), same 50,016-token prompt. Control
(`top_p=0.95`, `min_p=0.10`) reproduced the 2-axis window
exactly (2199/2534, 0.868, 1/10 collapsed — rep 1, seed 1004,
183/518). `min_p ≥ 0.12` clears it at both `top_p` values
(2240/2240, 1.000, 0/10); `top_p=0.90` alone does not
(`min_p=0.10` still collapses rep 1 identically, 183/518).
`min_p=0.12` and `0.15` are indistinguishable on pred speed
(~269.4 tok/s median). Recommended T=1.0 preset (Sculpt on):
**depth 7, coupling off, `min_p=0.12`** (0.15 equally good;
no need to lower `top_p`). Harness: `sculpt-draft-t1-test.sh`
/ `-run.sh`; bench gained `--top-ps`.

### 512K-context prefill A/B (2026-12-21, window 20261221-091944)

`max-model-len: 1048576`, TP=2 / i8 / DFlash2 7, 2 cold reps
(fox 19,700 repeats = 512,219 tokens; city 17,000 = 510,020),
16-token generation so `prompt_per_second`/`ttft_ms` measure
prefill alone. All reps `cache_n=0` (cold).

| arm | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|
| dense | 1277.6 | 400,080 |
| sculpt x=0.06, f=512 | **2465.2 (1.93×)** | 207,396 |
| sculpt x=0.20, f=1024 | 2160.6 (1.69×) | 236,592 |

x=0.06 dominates x=0.20 at 512K too (1.14× faster than x=0.20),
extending the SC-050 trend (1.085× at 130K, 1.354× at 260K).
Harness: `sculpt-512k-test.sh` / `-run.sh` (reuses
`sculpt-ab-test.sh` via `SCULPT_AB_LENGTHS` /
`SCULPT_AB_MAX_MODEL_LEN`).

### Needle recall at 512K/1M — first run FLAWED (2026-12-21, window 20261221-112654)

`max-model-len: 1048576`, TP=2 / i8 / DFlash2 7, greedy,
single 3 + multi 4, `max_tokens=64`. Raw substring recall:

| arm | 512K | 1M | overall |
|---|---|---|---|
| dense | 0.750 | 0.583 | 0.667 |
| sculpt x=0.06, f=512 | 0.292 | 0.292 | 0.292 |
| sculpt x=0.20, f=1024 | 0.292 | 0.292 | 0.292 |

**Do not interpret as attention loss:** all 12 completions were
truncated mid-thought at 64 tokens (232–279 chars). Dense
surfaced 2–3 codes verbatim before the cap; both sculpt arms
reasoned first ("only one memo?") and surfaced only the
depth-0.10 needle. Even dense 1M single was cut at "190"
(code 1904 split). Harness fixed to `max_tokens=256` and
rerun pending; the 0.292/0.292 x06/x20 identity is a
truncation artifact until then. Harness:
`sculpt-needle-large-test.sh` / `-run.sh`.

### Needle recall at 512K/1M — corrected rerun (2026-12-21, window 20261221-132647)

Same arms/config as the flawed run, `max_tokens=256` (was 64).
Greedy, single 3 + multi 4, identical prompt_n per length
(512,091/512,110; 1,000,091/1,000,110).

| arm | 512K | 1M | overall |
|---|---|---|---|
| dense | 1.000 | 1.000 | 1.000 |
| sculpt x=0.06, f=512 | 0.667 | 0.292 | 0.479 |
| sculpt x=0.20, f=1024 | 1.000 | 0.292 | 0.646 |

Per-case: x=0.20 is perfect at 512K (single 3/3, multi 4/4);
x=0.06 gets multi 4/4 at 512K but single 1/3. At 1M both
sculpt arms are identical (0.292): only the depth-0.10 needle
(amber 4821 / teal 6302) is ever surfaced; deeper needles
(depth >= 0.35) are absent from all 256-token completions,
which end mid-search ("need to find others"). Dense emits
all codes within the same cap at both lengths.

Caveats: failing sculpt completions still hit the 256-token
cap mid-thought, so "absent" is not proof the tokens were
unattended — but dense and x20@512K answer within the cap,
so the 1M sculpt failure is a real quality regression, not
purely a cap artifact. The identical x06/x20 result at 1M
is budget-insensitive (only the first needle survives),
which points away from expansion budget and toward a
large-ctx selection/coverage issue worth investigating
before any 1M claim. Do not start another test yet
(user, 2026-12-21).

### Needle recall at 512K/1M — after expansion-ceiling fix (2026-12-21, window 20261221-185352)

Fix under test: `sculpt_expand_kernel` candidate budget raised
2048 → 8192 (`kMaxCand`) and `xt` capped at `max_sel` (256) to
match the libref oracle. Device test first: `ctx=50000` i8
(window 20261221-184353) and `ctx=272000` i8, x=200
(ncand=2080 > old 2048 guard, xt_raw=425 > max_sel)
(window 20261221-184751) both PASS — selection tables
identical vs libref, attention worst rel 0.00618.

Same arms/config as the corrected rerun, `max_tokens=256`,
greedy, single 3 + multi 4, identical prompt_n per length
(512,091/512,110; 1,000,091/1,000,110):

| arm | 512K | 1M | overall |
|---|---|---|---|
| dense | 1.000 | 1.000 | 1.000 |
| sculpt x=0.06, f=512 | 1.000 | 1.000 | 1.000 |
| sculpt x=0.20, f=1024 | 1.000 | 1.000 | 1.000 |

Every case 3/3 single and 4/4 multi at both lengths. The
previous 1M sculpt failure (0.292 for both arms) is gone:
the 2048 candidate ceiling was the cause — expansion had
returned `sel_count=0` for query pages beyond ~267K. No
hot-key coverage investigation needed on this evidence.
Harness: `sculpt-needle-large-test.sh` / `-run.sh`.

### PP + decode, sculpt x=0.20 only (2026-12-21, window 20261221-205959)

Sculpt on, x=200 / f=1024, TP=2 / i8 / DFlash2 7,
`max-model-len: 1048576`, 2048 batched, 2 cold reps per
length (fox + city bodies, `cache_n=0` both reps), 16-token
generation so `prompt_per_second`/`ttft_ms` measure prefill
alone; one 256-token decode probe (short prompt). Single
arm — no dense/x06 comparison in this window.

| target | prompt_n (median) | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|---|
| 16384 | 16,384.5 | 3105.0 | 5,281 |
| 256000 | 256,019.5 | 1974.6 | 129,664 |
| 512000 | 511,119.5 | 1821.4 | 280,643 |

Decode probe: 80.6 tok/s predicted (256 tokens, 3,165 ms
predicted, TTFT 45 ms, draft acceptance 176/588 = 0.299).
Note the 512K rate (1821.4) is below the 512K A/B x20
figure (2160.6, window 20261221-091944) — different
window/clock state; do not average the two. Harness:
`sculpt-x20-pp-test.sh` / `-run.sh` (new 16384/256000 rows
in `sculpt-ab-bench.py` LENGTHS).

### PP + decode, dense only (2026-12-21, window 20261221-212542)

Dense (`sculpt: off`), TP=2 / i8 / DFlash2 7,
`max-model-len: 1048576`, 2048 batched, 2 cold reps per
length (fox + city bodies, `cache_n=0` both reps), 16-token
generation; one 256-token decode probe. Same config as the
x=0.20 PP window above, for direct comparison:

| target | prompt_n (median) | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|---|
| 16384 | 16,384.5 | 3282.9 | 4,993 |
| 256000 | 256,019.5 | 1835.2 | 139,515 |

Decode probe: 170.6 tok/s predicted (256 tokens, 1,495 ms
predicted, TTFT 27 ms, draft acceptance 199/392 = 0.508).

Comparison with sculpt x=0.20 (window 20261221-205959):
dense is faster at 16K (3282.9 vs 3105.0 tok/s, 1.06×) —
at this length the prompt is at/below the dense threshold
and Sculpt has no headroom — while x=0.20 is faster at
256K (1974.6 vs 1835.2 tok/s, 1.08×). Decode probes are
single samples (no reps) and differ (170.6 vs 80.6 tok/s,
draft acc 0.508 vs 0.299); treat as unreplicated — do not
claim a decode regression from one probe each. Harness:
`sculpt-dense-pp-test.sh` / `-run.sh`.

### Serve --profile-ops gate re-measurement (2026-12-21, window 20261221-220142)

Re-run of the 20261220-215951 gate check (pristine dense vs.
sculpt x=0.06, 32K + 65K probes, both ranks aggregated over
all profile dumps; dense comparator is `attn_paged window=0`,
full layers only). Current tree includes the 1M expansion
ceiling fix (`kMaxCand` 8192, `xt` cap).

| op | avg us/call | previous (215951) |
|---|---|---|
| sculpt_select | 2,158 | 2,196 |
| sculpt_attn_sel | 3,962 | 4,013 |
| dense attn_paged window=0 (pristine) | 5,964 | 5,946 |

Combined sculpt 6,120 us/call vs dense 5,964 — at parity
(slightly above dense, as before) and the ~7.2 ms/call
combined win condition is still met. No regression vs.
215951 (both sculpt ops ~1–2% faster). End-to-end probes:
pristine 2,535 / 2,314 tok/s vs sculpt 2,423 / 2,350
(32k/65k). Harness: `sculpt-profile-test.sh` / `-run.sh`.

### PP, sculpt x=0.06 only at 512K (2026-12-21, window 20261221-220936)

Sculpt on, x=60 / f=512, TP=2 / i8 / DFlash2 7,
`max-model-len: 1048576`, 2048 batched, 2 cold reps
(fox + city bodies, `cache_n=0` both reps), 16-token
generation; one 256-token decode probe.

| target | prompt_n (median) | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|---|
| 512000 | 511,119.5 | 2164.1 | 236,248 |

Decode probe: 139.3 tok/s predicted (256 tokens, 1,830 ms
predicted, TTFT 45 ms, draft acceptance 213/336 = 0.634).
This is below the 512K A/B x06 figure (2,465.2 tok/s,
window 20261221-091944) — single window, 2 reps; window/
clock variance of this size also appeared for x20 at 512K
(2,160.6 vs. 1,821.4). Do not read as a regression without
a same-window dense/x20 comparison. Harness:
`sculpt-x06-512k-test.sh` / `-run.sh`.

### Serve --profile-ops gate on 2.12.0 (2026-12-21, window 20261221-225604)

Same gate check as 20261221-220142, but the modified build
is the `sculpt-212` branch (2.12.0 + Sculpt rebase);
pristine comparator unchanged (2.11.0 tag build). 32K + 65K
probes, both ranks aggregated over all profile dumps; dense
comparator is `attn_paged window=0` (full layers only).

| op | avg us/call | 2.11.0 re-measure (220142) |
|---|---|---|
| sculpt_select | 2,228 | 2,158 |
| sculpt_attn_sel | 4,004 | 3,962 |
| dense attn_paged window=0 (pristine) | 5,890 | 5,964 |

Combined sculpt 6,232 us/call vs dense 5,890 — at parity
and the ~7.2 ms/call combined win condition is met on
2.12.0. End-to-end probes: pristine 2,579 / 2,340 tok/s
vs sculpt 2,444 / 2,365 (32k/65k). Harness:
`sculpt-212-profile-test.sh` / `-run.sh`.

### PP, sculpt x=0.06 only at 512K on 2.12.0 (2026-12-21, window 20261221-231201)

Sculpt on, x=60 / f=512, on the `sculpt-212` branch
(2.12.0 + Sculpt rebase), TP=2 / i8 / DFlash2 7,
`max-model-len: 1048576`, 2048 batched, 2 cold reps
(fox + city bodies, `cache_n=0` both reps), 16-token
generation; one 256-token decode probe.

| target | prompt_n (median) | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|---|
| 512000 | 511,119.5 | 2045.7 | 249,883 |

Decode probe: 152.5 tok/s predicted (256 tokens, draft
acceptance 190/455 = 0.418). Within the window-to-window
spread seen for x06 at 512K on 2.11.0 (2,465.2 and
2,164.1). Harness: `sculpt-212-x06-512k-test.sh` /
`-run.sh`.

### 260K split + attn timing on 2.12.0 (2026-12-21, window 20261221-234938)

HIP-event medians of 5, `r4d_sculpt_device_test`
(`R4D_ATTN_TIMING=1` + `R4D_SPLIT_TIMING=1`), i8, single
seq, qlen 2048, serve-shaped grids (`max_seg` 64,
`max_page` 2048). Selection page = 128 tokens
(`seg_pages` 32 → 4096-token segments); paged KV block
is 16. Selection is per **KV head** (grid
`(max_page, kv_heads, n_seq)`, `blockIdx.y = kh`;
query reps aggregate the 16 GQA heads of that KV head),
not per Q head.

`sculpt_select` hot/expand split (uncached / cached-warm):

| ctx | full | hot_only | expand_only | cached full |
|---:|---:|---:|---:|---:|
| 32,516 | 20.544 ms | 2.284 ms | 18.065 ms | 0.793 ms |
| 65,016 | 43.951 ms | 2.395 ms | 42.140 ms | 1.137 ms |
| 260,000 | 186.672 ms | 3.538 ms | 179.491 ms | 3.093 ms |

`sculpt_attn_sel` (qlen 2048, i8): 2.525 ms/call at
ctx 4096, 6.191 at 20000, 10.270 at 65016, **24.924 at
260000**. At 260K uncached, `sculpt_select` (186.7 ms)
dominates `sculpt_attn_sel` (24.9 ms) ~7.5:1; with the
Phase C cache warm, `sculpt_select` drops to 3.09 ms
(expand 3.10, hot 0.012), below `sculpt_attn_sel`.
Harness: `sculpt-212-timing-test.sh` / `-run.sh`.

### 1M-context prefill A/B on 2.12.0 (2026-12-22, window 20261222-055938)

Dense vs. sculpt x=0.06/f=512 vs. sculpt x=0.20/f=1024, on the
`sculpt-212` branch (2.12.0 + Sculpt rebase, `kMaxCand` 8192),
TP=2 / i8 / DFlash2 7, `max-model-len: 1048576`, 2048 batched,
2 cold reps (fox 40,000 repeats = 1,040,020 tokens; city 34,667
= 1,040,031), `cache_n=0` both reps, 16-token generation so
`prompt_per_second`/`ttft_ms` measure prefill alone; one
256-token decode probe per arm. 120s cooldown between arms.

| arm | prompt_n (median) | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|---|
| dense | 1,040,025.5 | 774.3 | 1,343,251 |
| sculpt x=0.06, f=512 | 1,040,025.5 | **1790.7 (2.31×)** | 580,845 |
| sculpt x=0.20, f=1024 | 1,040,025.5 | **1598.4 (2.06×)** | 650,714 |

x=0.06 is 1.12× faster than x=0.20 at 1M, extending the
512K trend (1.14× on 2.11.0, window 20261221-091944) to the
full context. Decode probes are single samples (no reps):
dense 100.7 tok/s (draft 160/693), x06 125.9 (178/553),
x20 113.0 (168/616) — treat as unreplicated, do not claim a
decode regression from one probe each. Harness:
`sculpt-212-1m-test.sh` / `-run.sh` (new 1040000 row in
`sculpt-ab-bench.py` LENGTHS; HTTP timeout raised 600→1800s
for the ~22 min dense reps).

### Step 1 dense-threshold gate verification on 2.12.0 (2026-12-22, windows 20261222-085132 / 20261222-085804)

Step 1 change (uncommitted on `sculpt-212`): `sculpt_dense_thr`
default 16384 → 32768; `step()` gates Sculpt on the post-step
ctx bound (`max_ctx_len + max_q_len > thr`, since `max_ctx_len`
is a pre-step `q_start` bucket); `m.sculpt_on` forced off when
`g.max_ctx <= thr`; `prev_ctx` invalidated via a per-layer
`fill` (sentinel 1e9) on fresh batches (`max_ctx_len == 0`);
`sculpt_reset_kernel` also resets when `prev != q_start`.
Device test PASS (window 085132, incl. cached/reset cases
identical vs libref). Serve check, sculpt x=0.06/f=512 only,
TP=2 / i8 / DFlash2 7, `max-model-len: 1048576`, 2 cold reps
(fox 512,219 / city 510,020 tokens, `cache_n=0` both):

| target | prompt_n (median) | prompt tok/s (median) | ttft_ms (median) |
|---|---|---|---|
| 512000 | 511,119.5 | 2053.4 | 248,937 |

Within the prior x06@512K spread on 2.12.0 (2045.7,
window 20261221-231201) and 2.11.0 (2164.1 / 2465.2) — a
correctness/verification run, not a speedup claim: the first
~16 chunks now run dense, the rest Sculpt as before. Decode
probe: 95.8 tok/s (single sample, draft 152/728).
Harness: `sculpt-212-gpu-test.sh` / `-run.sh` and
`sculpt-212-x06-512k-test.sh` / `-run.sh`.

### T1/T2 Step 1 validation gates on 2.12.0 (2026-12-22, windows 20261222-092540 / 20261222-093226)

**T1 — Kernel & transition parity** (`check_cached_transition`,
new in `r4d_sculpt_device_test.cpp`): fresh-cache first sparse
chunk at ctx=34,816/q_start=32,768 (dense chunks 0..15 never
called `sculpt_select`) and cross-request stale-`prev_ctx`
(req A ends ctx=33,000 → req B first sparse chunk ctx=34,816)
both index-identical to the uncached libref oracle, along with
all pre-existing cached/reset cases. `r4d_sculpt_device_test:
PASS`.

**T2 — Short-context zero-tax** (TP=2 / i8 / DFlash2 7,
5 cold reps/arm, `cache_n=0` everywhere, 120s cooldown,
`--profile-ops` on, `sculpt-212-t2-test.sh` / `-run.sh`):

| phase | target | dense tok/s | x06 tok/s | dense TTFT | x06 TTFT |
|---|---|---|---|---|---|
| 1 (`max-model-len` 1048576) | 4096 | 2677.0 | 2681.6 (+0.2%) | 1542 ms | 1540 ms |
| 1 | 24576 | 2496.9 | 2505.1 (+0.3%) | 9849 ms | 9817 ms |

Phase 1 `--profile-ops` dumps contain `attn_paged` rows but
**zero** `sculpt_select` / `sculpt_attn_sel` rows for the x06
arm at ≤24,576 — the gate routes everything dense. Phase 2
(`max-model-len` 32768, `sculpt: on`) shows no
`sculpt_select`/`sculpt_attn_sel` op-mapping lines at startup
at all (`g.max_ctx <= sculpt_dense_thr` forces `m.sculpt_on`
off) and x06 matches dense within 0.4% (2685.9 / 2538.9 tok/s).
Decode probes are single samples per arm (dense 124.3, x06
109.1 phase 1 / 117.1 phase 2 tok/s) — same-config decode
variance across phases is ~7%, so the ±2% decode bar is not
meaningfully testable from one probe each; the decode path
itself is untouched (`max_q_len <= 8` stays dense). Prefill
and TTFT (5 reps, medians) are well inside ±2%.

### T3 Step 2 adaptive speculative depth (2026-12-22, window 20261222-101715)

Patch (uncommitted on `sculpt-212`): `SchedReq.low_acc_streak` /
`sculpt_auto_off`; `scheduler.cpp:5109` `acc_off` no longer gated
on `cfg_.draft_min_accept > 0`; new `else if (cfg_.sculpt &&
!e.ngram && !e.suffix)` fast-trip in the commit acceptance handler
— 2 consecutive blocks with `n_spec >= 3 && accepted <= 1` trip
the existing `spec_off`/`probe_at` machinery (probe cadence
16→32→64→128 generated tokens; recovery at `accepted >=
max(2, n_spec/2)`). `SamplingParams` untouched.

Harness: `sculpt-212-t3-test.sh` / `-run.sh`, single arm
`sculpt-x06` (TP=2 / i8 / DFlash2 7, `max-model-len` 262144,
2048 batched, `num-speculative-tokens` 7), `sculpt-t3-bench.py`:
2 prompts (32K fox `prompt_n=32514`, ~48K generated prose
`prompt_n=37733`) × T = 0.7 / 0.9 / 1.0 × 10 paired seeds,
256-token generations, `min_p=0.0`, `ignore_eos`. Cache state:
first rep per prompt `cache_n=0`, later reps prefix-cached
(`cache_n=30720`/`36864`) — decode measurements are unaffected
by prompt cache.

| prompt | T | pred median | pred min | pred max | draft_acc median | draft_acc min |
|---|---|---|---|---|---|---|
| fox32k | 0.7 | 272.1 | 272.0 | 272.5 | 0.974 | 0.974 |
| fox32k | 0.9 | 271.7 | 76.2 | 272.0 | 0.974 | 0.714 |
| fox32k | 1.0 | 271.3 | 59.0 | 271.6 | 0.974 | 0.321 |
| prose48k | 0.7 | 173.8 | 49.8 | 237.5 | 0.725 | 0.230 |
| prose48k | 0.9 | 66.8 | 46.8 | 271.1 | 0.511 | 0.118 |
| prose48k | 1.0 | 54.0 | 47.4 | 271.2 | 0.320 | 0.208 |

Mechanism evidence: 65 `drafting off` / 41 `drafting on again`
transitions in the server log. Collapsed rows show suppressed
`draft_n` (70–140 vs 231–280 on healthy rows), i.e. most steps
ran as single-token decodes — the ~47 tok/s floor is the
non-speculative decode rate at 32–48K context, not wasted
drafting. Honest caveats: (1) no pre-patch control arm was run
in this window, so no A/B speedup is claimed; (2) the prose
prompt collapses even at T=0.7 (prompt entropy, not temperature)
— the fast-trip is acceptance-driven, not temperature-gated, so
"T ≤ 0.8 untouched" holds for repetitive prompts (fox: 10/10 at
272 tok/s) but not for non-repetitive prose.

### T4 Step 3 diffuse quality & long-context anchor (2026-12-22, window 20261222-121814)

Harness: `sculpt-212-t4-test.sh` / `-run.sh`, `sculpt-t4-bench.py`
(48 LEDGER entries spread across 64K/128K filler; 12 scenarios
per length — count/sum/threshold/argmax × 3 items — T=0,
3072-token cap, first well-formed `FINAL:` line scored).
Gate (pre-registered): dense anchor ≥0.5 per length; x06 within
0.17 of dense per length and 0.10 overall. Two earlier attempts
were harness failures, not quality signals: the 1024-token cap
truncated enumeration before any answer (dense 0.000, window
20261222-103228), and the first `FINAL:` scorer took the last
occurrence. Small-sample logic check (dense, 8K/16K, 4
scenarios each, window 20261222-121157) scored 0.750 recorded /
8/8 on re-score with the fixed scorer.

| arm | 65536 | 131072 | overall | by_qtype |
|---|---|---|---|---|
| dense | 1.000 | 1.000 | 1.000 | count/sum/threshold/argmax all 1.0 |
| sculpt-x06 | 1.000 | 1.000 | 1.000 | all 1.0 |
| sculpt-x20 | 1.000 | 1.000 | 1.000 | all 1.0 |

`cache_n=0` on all 72 scenarios. **T4 PASS**: dense anchor is
1.000 (task fully solvable), x06 matches dense exactly at both
lengths. Caveat: every completion has `finish=length` at 3072
tokens — the model enumerates, emits `FINAL:` at ~36–57% of the
completion, then degenerately repeats it until the cap
(`ignore_eos=True`); the scorer takes the first well-formed
`FINAL:`, so a pass means "correct answer present", not clean
termination. The watchdog's 3600s deadline fired during
cooldown after x20 finished; its restore attempt failed and
`:8003` was started manually (verified healthy/resident).

### Default flip PP check (2026-12-22, window 20261222-141015)

`--sculpt` flipped on by default at x=0.06/f=512
(`Config::sculpt = true`; plugin defaults resolve unset
x/f/threshold to 60/512/32768). Harness:
`sculpt-212-default-pp-test.sh` / `-run.sh` — `default` arm
writes **no sculpt keys at all** in its config, vs. explicit
`sculpt: off`; TP=2 / i8 / DFlash2 7, `max-model-len` 262144,
3 reps, `cache_n=0` everywhere:

| target | default (no keys) | dense (`sculpt: off`) | ratio | default TTFT | dense TTFT |
|---|---|---|---|---|---|
| 16384 | 3216.0 tok/s | 3218.2 tok/s | 1.00× | 5093 ms | 5089 ms |
| 256000 | 2274.4 tok/s | 1746.7 tok/s | 1.30× | 112,622 ms | 146,639 ms |

The `default` server log shows `sculpt_select` /
`sculpt_attn_sel` op-mapping lines (flip engaged); 16K is
identical because the 32,768 dense-threshold gate routes it
dense. Single-sample decode probes (default 63.7, dense
168.4 tok/s) differ for a specific reason, not variance:
the probe uses server-default sampling (`ignore_eos`,
256 tokens, no temperature/min_p/seed) on a code prompt,
and the default arm's server log shows 7 `sculpt auto-off`
transitions — the Step 2 fast-trip (gated on `cfg_.sculpt`,
so the dense arm never trips) paused drafting for most of
the probe: `draft_n` 147 vs dense 413, at nearly identical
acceptance (72/147 = 49.0% vs 198/413 = 48.0%). The
streak trigger (2 consecutive blocks with `accepted <= 1`)
can fire on a trajectory whose overall acceptance is
~49%, so the probe ran mostly as single-token steps.
Canonical `:8003` verified healthy/resident after the
window.

**Fast-trip fix + re-verification** (window
20261222-145245, same `default` vs `dense` PP harness):
the branch is now armed only when `r.n_computed` exceeds
the dense threshold (32768 default), trips on 4
consecutive blocks with `n_spec >= 5 && accepted <= 1`
(was 2 blocks, `n_spec >= 3`), and recovers at
`accepted >= 2` (was `max(2, n_spec/2)`). Decode probe:
default 155.6 tok/s (`draft_n` 448, acc 192/448 = 42.9%)
vs dense 117.0 (`draft_n` 595, acc 173/595 = 29.1%) — no
longer throttled; the only `sculpt auto-off` transition in
the default log is request 6, a 256K cell tripping on a
genuine 4-block streak (generation ended before its +16
probe). PP unchanged: 16K default 3208.2 vs dense 3212.4
tok/s; 256K default 2278.4 vs dense 1751.7 (1.30×).
