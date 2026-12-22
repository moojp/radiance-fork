# LOG — Append-Only Session Log

Newest entries at the top. One entry per work session: date, what was
done, evidence (files/commands), state changes (tasks/decisions), and
what's next. Never edit past entries; correct them with a new entry.

## 2026-12-20 (continued) — HIP sculpt kernels written

- `libr4d/r4d_sculpt.hip`: `sculpt_select` as two kernels
  (`sculpt_hot_kernel`: one block per segment, shared-memory top-nh
  with (distance desc, position asc) tie-breaking; `sculpt_expand_kernel`:
  one block per query page, query/key page reps over non-hot rows,
  top-x_t by the 8-pair score) and `sculpt_attn_sel` (one block per
  query row × head, online softmax over header + hot + expansion
  pages with hot excluded + local window). Global KV-head index in
  the hash draw; bf16 + i8 caches; head_dim 128 / gqa 16 / block 16.
- Registered: rows `sculpt_select_h128_gqa16_{i8,bf16kv}` and
  `sculpt_attn_sel_h128_gqa16_{i8,bf16kv}` in `r4d_rows.cpp`,
  `r4d_shape_sculpt_{select,attn_sel}` in `r4d_shapes.cpp`,
  declarations in `r4d_plugin.h`, unit in `libr4d/CMakeLists.txt`.
  Build issues fixed along the way: constraint tables must live
  outside the row-table initializer; `hipLaunchKernelGGL` takes
  `(kernel, grid, block, sharedMem, stream, …)`; `__shfl_xor_sync`
  mask must be 64-bit.
- Verified: `libr4d.so` builds in `/build-hip` (`-j32`) and exports
  both entries + shape hooks. **Not yet executed** — both RX 9070s
  are held by live TP=2 inference; `rad-kbench` vs. the split
  oracles (SC-024) needs a GPU window with inference stopped.
- **State changes:** SC-021, SC-022 → IN_PROGRESS (code done,
  execution pending). SC-023 (priority/banding) and SC-030+
  (integration) still TODO.
- **Next:** GPU window → `rad-kbench` for the four new rows; then
  SC-023 priority/banding and SC-030 arch declaration.

---

## 2026-12-20 — Split-op oracles verified; HIP build started

- Split form implemented in `libref/ref_sculpt_split.cpp`:
  `sculpt_select` (hot + expansion-page tables) and
  `sculpt_attn_sel` (attention over those tables), registered in
  `ref_registry.cpp`/`ref_ops.h`, shape fns in `ref_shapes.cpp`,
  sorted schema entries `kRadSp_307/308`, `kRadSo_343/344` in
  `abi/rad_op_schemas.h`, `ref_test` vocabulary + sweep geometries
  (constrained-rows count 7 → 9). `ref_test` passes.
- Host harness `reference/test_ref_sculpt_split.cpp` (same
  `gen_case.py` case, permuted block table): split pair vs. Python
  spec `2.76e-07`, split vs. fused `ref_sculpt_attn` `0` — PASS.
  Split contract documented in `reference/SPEC.md`.
- HIP cross-compile build started in `radiance-dev`:
  `cmake -S /src -B /build-hip -DRAD_GPU_TARGETS=gfx1201
  -DRAD_BUILD_TESTS=OFF`, target `libr4d` (first attempt failed
  only because `/build-hip` did not exist; created + chowned).
  Next: SC-021 HIP `sculpt_select` kernel(s) against the split
  oracle, then SC-022 attention kernel.

---

## 2026-12-19 (continued 4) — Dev image + host test pass

- Dev image built successfully (`radiance-dev-dev:latest` from the
  `build` stage, ROCm 10.1.0-full). Started `radiance-dev` (no GPU
  devices) and ran `./build.sh --no-hip -b /build`. First attempt hit
  a root-owned `/build` volume (chowned to uid 1000, then succeeded).
- Host fast suite: **195/196 pass**. Fixing the new op's registration
  took four rounds, each caught by a different test:
  1. missing `ref_sculpt_attn_shape` hook (undefined symbol in
     `libref.so`) → added `SHAPE_FN(sculpt_attn)` delegating to the
     `attn_paged` shape impl;
  2. `sculpt_attn` missing from `abi/rad_op_schemas.h` →
     added a schema entry — initially inserted unsorted, which broke
     the binary search for *other* ops in plugins rebuilt in that
     window; moved to its sorted position and did a clean rebuild
     (deleted all `.o` files — ninja was not tracking the header);
  3. `ref_test`: added `sculpt_attn` to `op_vocabulary` and a sweep
     geometry, and bumped the constrained-rows count 6 → 7;
  4. `avx_check` coverage: libavx must implement every libref op →
     added scalar host row `libavx/avx_sculpt.cpp` (same rule/order
     as the oracle), registered in `avx_registry.cpp` + `AVX_OP_LIST`.
- Sole remaining failure: `plugin_test` aborts with LLVM
  `spirv-expand-step` duplicate registration when loading `libr4d`
  on the host backend. Assessed pre-existing/environmental
  (ROCm LLVM, no libr4d/LLVM code touched) — recorded as R-14.
- **State changes:** none in TASKS (SC-010/SC-011/SC-012 already
  DONE); dev environment now usable for baselines.
- **Next:** `SC-001`/`SC-002` dense baselines on the dev build
  (needs a GPU window for `--diagnose`); `SC-021` HIP selection
  kernel against the `ref_sculpt_attn` oracle.

---

## 2026-12-19 (continued 3) — SC-012 chunk/TP2 spec tests

- Added `TestTP2Sharding` and `TestChunk2048Style` to
  `reference/test_sculpt_ref.py`. The TP2 test initially failed:
  rank-local calls drew different expansion pages because
  `hash32(seed, g, t)` used the rank-local KV-head index. Fixed by
  using the global head index everywhere — `head_offset` param in
  `sculpt_ref.py`, `a->rank * kv_heads + kh` in `ref_sculpt.cpp` —
  and documented in `reference/SPEC.md`. All 11 Python tests pass;
  the C++ harness still passes (f32 + i8).
- Dev image build still running in the background (last seen at
  1493/1509 build steps); no new image yet.
- **State changes:** SC-012 DONE.
- **Next:** dev image completion → CPU-only test pass → baselines;
  SC-021 HIP selection kernel.

---

## 2026-12-19 (continued 2) — libref oracle + spec doc

- Created pinned worktree `/home/usr/radiance-2.11.0` at tag `v2.11.0`
  (`127f1647`); pointed `radiance-compose/dev.yaml` at it (build context
  and `/src` bind). Started dev image build in the background
  (`docker compose -f dev.yaml build`, ROCm 10.1 pull); inference
  container untouched.
- `SC-010` DONE: implemented C++ oracle
  `radiance-2.11.0/libref/ref_sculpt.cpp` (`ref_sculpt_attn`, paged-KV
  op mirroring `attn_paged`, dense + `RAD_I8` caches, i4r/i6r refused),
  declared in `ref_ops.h` and registered in `ref_registry.cpp`.
  Verified with host harness `reference/test_ref_sculpt.cpp` against
  the Python spec: dense-equivalent and sparse cases match to
  2.8e-07 (f32) and 3.0e-07 (i8) through a permuted block table
  (`reference/gen_case.py`, `reference/gen_case_i8.py`).
- `SC-011` DONE: op contract written to `reference/SPEC.md`.
- **State changes:** SC-010 DONE, SC-011 DONE.
- **Next:** dev image build completion → CPU-only test pass →
  baselines (SC-001/SC-002); SC-012 chunk/TP2 spec tests; SC-021 HIP
  selection kernel.

---

## 2026-12-19 (continued) — Dev scaffold + spec reference

- Treated "continue" as go-ahead for D-003/D-004/D-005/D-007; recorded
  them ACCEPTED in `DECISIONS.md` (reverting any is a new entry).
- Verified the 2.11.0 pin: `git ls-remote` shows tag `v2.11.0` peeling
  to `127f164786e107d2c93c7021d9711db1c06a4a43`. Corrected the tracker:
  the image label `33f80e9d9037` was not present in the local shallow
  fetch, so the tag commit is the pin. Fetched the tag locally
  (`git fetch --depth 1 origin tag v2.11.0`); v2.9.0 checkout untouched.
- `SC-020` DONE: created `radiance-compose/dev.yaml` (project
  `radiance-dev`, build target `build`, no GPU devices by default,
  `sleep infinity`). `docker compose -f dev.yaml config` validates;
  inference container still up and untouched. Image not built yet
  (ROCm 10.1 pull pending).
- `SC-010` IN_PROGRESS: wrote `reference/sculpt_ref.py` (NumPy port of
  upstream CONTRACT §2, float64 spec reference) and
  `reference/test_sculpt_ref.py`. All 9 tests pass: dense equivalence
  at `x=1.0, f=1.0`, threshold fallback, `dense_from` tail, hot-key
  tie-breaking, page-aligned chunk invariance, determinism.
- **State changes:** SC-020 DONE, SC-022a DONE, SC-010 IN_PROGRESS;
  D-003/D-004/D-005/D-007 ACCEPTED.
- **Next:** pinned 2.11.0 worktree + dev image build, then baselines
  (SC-001/SC-002) and the C++ `libref` port of the reference.

---

## 2026-12-19 — Tracking setup + feasibility assessment

- Read upstream `fsn007fsn007/sculptattention-executorch` (README,
  `docs/CONTRACT.md`, `docs/RESULTS.md`, `kernel/sculpt_sdpa.py`):
  Triton sparse prefill for ExecuTorch CUDA, 13 global layers, measured
  1.93× TTFT at ~260K, not lossless at default `x=0.06`. → `RESEARCH.md` §1.
- Inspected local Radiance tree (v2.9.0) and live container
  (`radiance-trial-glimmer-tp2`, 2.11.0, `:8003`, TP=2, `i8` KV):
  HIP/C++20 port required; geometry matches (`h128/gqa16`, 13 full
  layers). → `RESEARCH.md` §2, `STATUS.md`.
- Assessed second-Docker dev setup and stats sufficiency: existing
  timings/`--diagnose`/`--profile-ops` suffice for A/B; selection
  counters are the only stats gap. → `DEVENV.md`, `RESEARCH.md` §4,
  decisions D-003/D-004/D-005 (PROPOSED).
- Created this tracking directory: `README.md`, `STATUS.md`, `PLAN.md`,
  `TASKS.md`, `RESEARCH.md`, `DECISIONS.md`, `RISKS.md`,
  `BENCHMARKS.md`, `DEVENV.md`, `LOG.md`.
- **State changes:** none — no code written; all tasks `TODO`.
- **Next:** confirm D-003/D-004/D-005, then `SC-020` (dev Docker
  scaffold) and `SC-001` (dense baseline).

---

## Entry template

```
## YYYY-MM-DD — Title

- What was done (with file paths / commands).
- Evidence gathered (measurements, test output) — or "none".
- State changes: SC-### → status; D-### added/accepted.
- Next: ...
```
## 2026-12-20 — SC-021/SC-022/SC-024: HIP Sculpt rows verified on GPU

- Watchdog adoption: `radiance-compose/sculpt-gpu-run.sh` arms the
  existing `glimmer-watchdog.sh` detached (setsid, 3600 s) before any
  container is touched; `sculpt-gpu-test.sh` trap-restores canonical
  glimmer-tp2 on EXIT/INT/TERM. Verified across ~10 windows — every
  run, pass or fail, ended with `canonical: healthy` +
  `muse15 resident`.
- `rad-kbench --record-rows` cannot seed cases for brand-new ops (it
  moves existing fixture cases into row constraints; no fixture case
  of `sculpt_select`/`sculpt_attn_sel` exists). Replaced with a direct
  device test: `tests/r4d_sculpt_device_test.cpp` (registered via
  `rad_plugin_device_test`, excluded from the generic `*_test.cpp`
  glob) comparing HIP rows against the libref split oracles.
- Bugs fixed during verification:
  1. `bf16_to_f32(q[...])` on `__hip_bfloat16` zeroed query
     representatives — use `__bfloat162float` (5 call sites).
  2. Expansion top-`xt` selection: shared `taken[]` init writes by
     other threads were not visible to the scan (only `taken[0]`
     read back zeroed); replaced with a thread-0-local taken mask.
     Also made `sculpt_block_argmax`/`sculpt_block_sum` take
     kernel-owned shared scratch instead of function-local `__shared__`.
  3. `sel_count` was written after the `-1` padding loop ran `w` to
     `max_sel` (256 instead of 9); capture `nsel` before padding.
- Evidence: `r4d_sculpt_device_test: PASS` — selection tables
  identical, worst attention rel err 0.0062–0.0071 over 1,048,576
  outputs per case; ctx 20000 (sparse) + 4096 (dense), bf16 + i8.
  Results: `/tmp/opencode/sculpt-gpu-20261220-001329/`.
- State changes: SC-021 → DONE, SC-022 → DONE, SC-024 → DONE.
- Next: SC-023 (row priority / `q_len > 8` banding), then SC-030.

## 2026-12-20 — Phase 3 integration (SC-030/031/032)

- Flag plumbing: `--sculpt on|off` (default off), `--sculpt-x`,
  `--sculpt-f`, `--sculpt-dense-threshold` in `core/config.cpp` /
  `core/rad_core.h`, threaded through `RadBuildCtx` (appended fields
  past the 240-byte end; `abi/rad_abi_layout_rows.h` + `abi_layout_test`
  updated, offsets 240/248/256/264, sizeof 272).
- `arch/museglimmer/museglimmer.cpp`: full (window 0) layers only
  declare `sculpt_select` + `sculpt_attn_sel` (seed = layer index,
  shared max_ctx/max_seqs scratch); `step()` issues the two-op path
  only when `max_q_len > 8`. Sliding layers and flag-off builds are
  untouched.
- `libavx`: scalar `sculpt_select` / `sculpt_attn_sel` rows added
  (same rule as libref split oracles) so host-backend declare and
  `avx_check` cover the split ops.
- Verification: host suite **196/196 pass**. Host-backend `--diagnose`
  declare on the real model: sculpt-on 2671 ops / 1131 buffers,
  sculpt-off 2645 ops / 1128 buffers (13×2 ops + 3 scratch buffers),
  262144-context declare clean (arena 617.09 MiB).
- State changes: SC-030 → DONE, SC-031 → DONE, SC-032 → DONE.
- Next: SC-033 (servable GPU build), SC-001/SC-002 baselines.

## 2026-12-20 — SC-033 smoke + SC-001 dense baseline (GPU window)

- New harness: `radiance-compose/sculpt-serve-run.sh` +
  `sculpt-serve-test.sh` (watchdog-armed, trap-restore; deadline 7200s).
- SC-033: `/build/gpu` TP=2 serve with `sculpt: on` on :8004 — `/health`
  ok, `/v1/completions` "The capital of France is" -> " Paris. ..."
  (SC-033 SMOKE PASS). Serve process stopped cleanly afterwards.
- SC-001: dense `--diagnose` prefill sweep (sculpt off, live shape,
  2 reps): prefill tok/s 3246 (1K) -> 3349 (4K) -> 3252 (16K) ->
  2813 (65K) -> 2364 (131K); 262144 skipped (prompt + 32 decode
  exceeds max-model-len). Full table in BENCHMARKS.md; raw
  `/tmp/opencode/sculpt-serve-20261220-023631/diagnose.json`.
- Canonical glimmer-tp2 restored healthy + resident (trap and
  watchdog both verified).
- State changes: SC-033 -> DONE, SC-001 -> DONE.
- Next: SC-002 (glimmer-ab-bench PP/decode), then SC-050 A/B.

## 2026-12-20 — Profile attribution: pristine dense vs. Sculpt x=0.06 (SC-041)

- New harness: `radiance-compose/sculpt-profile-run.sh` +
  `sculpt-profile-test.sh` (watchdog-armed, trap-restore; deadline
  5400s). Pristine `v2.11.0` built from clean worktree
  `/home/usr/radiance-2.11.0-pristine` into `/build/pristine`; modified
  tree incrementally rebuilt into `/build/gpu`. Both served with
  `--profile-ops` on :8004, 32K + 65K probes.
- Result: `sculpt_attn_sel` dominates — 624 calls, 314,796 ms
  (504 ms/call, 86% of sculpt total) vs. `sculpt_select` 12,585 ms
  (20.2 ms/call, 3.4%). Pristine dense total 40,032 ms vs. sculpt
  366,263 ms (rank 0). Selection recompute is NOT the bottleneck.
- State changes: SC-041 -> DONE. Next: tiled `sculpt_attn_sel_kernel`
  rewrite, then re-run A/B (SC-050).
- Canonical glimmer-tp2 restored healthy + resident (watchdog verified).

## 2026-12-20 — Correction: sculpt_select is not negligible in absolute terms

Re-split final rank-0 dump by window: pristine full-layer attn_paged
754 calls / 4,475 ms (5.94 ms/call) vs. sculpt_select 624 calls /
12,585 ms (20.17 ms/call) = 2.81x the dense cost it replaced (2.69x
on rank 1). Even at sculpt_attn_sel = 0 ms, sculpt total 51,467 ms
> pristine 40,032 ms. Win condition recorded in BENCHMARKS.md:
select + attn_sel combined < dense full-layer attn_paged cost.
Both kernels need optimization, not just sculpt_attn_sel.

## 2026-12-20 — Phase A complete: hot vs. expand split (device-test timing)

- Engine-event split attempts failed 3x (hipEventRecord refused on
  engine streams; rad_event_* undefined in standalone dlopen;
  dispatch timestamps unstamped without CP profiling; host sync
  deadlocked during tape capture). Pivoted to plain hipEvent timing
  in r4d_sculpt_device_test with env-gated R4D_SKIP_HOT /
  R4D_SKIP_EXPAND in r4d_rad_sculpt_select (diagnostic only).
- Result (serve grids, qlen 2048, i8, median of 5): ctx 32516
  full 25.334 ms = hot 2.406 + expand 22.873; ctx 65016 full
  49.408 = hot 2.532 + expand 46.647. Expansion is 90-94% and
  doubles with ctx; hot is flat ~2.5 ms/call.
- State: Phase A DONE. Next: Phase B tiled sculpt_attn_sel, then
  Phase C cached page reps for expansion (hot caching alone is
  worth at most ~2.5 ms/call).
- Canonical glimmer-tp2 restored healthy + resident.

## 2026-12-20 — Phase B diag: ds_swizzle, B_SUB=4, ok_mask (all still over gate)

- Disassembly ground truth from extracted .hsaco: __shfl_xor_sync ->
  ds_bpermute_b32 (1630 DS ops file-wide), no ds_swizzle/v_permlane;
  LLVM already batches 4 rows per XOR step. vgpr_spill 0 but
  sgpr_spill 91 (i8) / 91 (bf16); v_writelane/v_readlane confirmed.
- warp_sum4_xor32 (static ds_swizzle, diag-gated): 37.3/86.1/132.7
  vs 38.9/96.1/145.1 ms/call — ~10% only, sgpr_spill rose to 144.
- B_SUB=4 + uint8_t ok_mask[4] (ok_mask now unconditional in
  production): 36.1/90.7/134.8; combined with DSSWIZZLE 31.4/78.3/
  117.1, vgpr 116, sgpr_spill 70 (i8). Still 6-23x over the
  <~5 ms/call gate; NOSHFL floor 23.8/59.9/90.9 proves scalar
  wave32 dot-loop micro-opt is shelved.
- ccache: /usr/bin/ccache present; CMAKE_HIP_COMPILER_LAUNCHER=ccache
  wired into sculpt-gpu-test.sh configure calls, but ccache stats
  show 0 calls (HIP launcher not effective in this CMake/Ninja
  setup) — shelved.
- SCULPT_DIAG_DEF now comma-separated in libr4d/CMakeLists.txt.
- Device test PASS in all builds. Canonical restored healthy +
  resident. Next: structural (q_tile, kv_head) sharing / WMMA for
  contiguous tiles, not more scalar-loop tuning.

## 2026-12-20 — ccache verified working (no sccache needed)

- Root cause of earlier 0-stats: CCACHE_DIR was unset, so ccache
  used ~/.cache/ccache in the ephemeral container layer, wiped by
  the cleanup recreate. Fixed by setting CCACHE_DIR=/ccache
  (existing named volume) + CCACHE_MAXSIZE=30G in dev.yaml and
  CXX/HIP compiler launchers in sculpt-gpu-test.sh.
- Verified after a full SCULPT_DIAG=1 window (timings reproduced:
  BSUB4 36.1/90.9/134.5, DSSWIZZLE+BSUB4 31.4/78.5/117.8):
  ccache -s shows 439 cacheable calls, 254 hits (57.9%), 66M
  stored, surviving container recreate.
- Added CCACHE_COMPILERCHECK=content (image-rebuild-safe hashing).
  CCACHE_NOHASHDIR / CCACHE_SLOPPINESS deliberately NOT adopted:
  our Ninja builds use fixed /src and /build/gpu paths (no JIT
  temp dirs), and sloppiness would weaken header-change detection
  in a correctness-sensitive dev loop. sccache shelved.

## 2026-12-20 — Phase B facts verified; WMMA kernel written (UNTESTED)

- Verified all 7 pre-design questions against the working tree
  (recorded in PHASE-B-FACTS-2026-12-20.md): both
  sculpt_attn_sel_kernel instantiations live in one TU
  (r4d_sculpt.hip); -ffp-contract=off is target-wide via
  rad_hipify, -mllvm=-amdgpu-enable-vopd=false via
  rad_hip_repeatable (dev builds get it); dense attn_paged gqa16
  is WMMA (DT16, f32 accumulators, 24 warps, BQ=24); TP=2 is
  16 q heads / 1 kv head per rank; selection buffers are
  hot [seq, kh, max_seg, 128] local offsets, sel_pages
  [seq, kh, max_page, 256] page ids, sel_count [seq, kh,
  max_page]; current kernel is ALREADY (q_tile, kv_head) with
  512 threads / 16 warps / 4 rows per warp / 32-key LDS tiles;
  parity is exact int32 for selection and 0.01 rel err
  (|want|+1e-3 denominator) for attention, same for i8/bf16.
- Key correction: the (q_tile, kv_head) sharing already exists;
  the gap is scalar v_fmac + ds_swizzle per warp vs. dense
  attn_paged's WMMA M=16 (all 16 GQA heads of one position).
- Implemented sculpt_attn_sel_wmma_kernel<I8> in
  r4d_sculpt.hip (diag-gated R4D_ATTN_DIAG_WMMA, q_ds/o_ds==1
  stride guard, falls through to scalar otherwise): one warp per
  query position, DT16<1> f16 WMMA, CONTIG LDS restaging
  (sK[key][dim] stride 136, sV[dim][key] stride 40), LAZY
  reference-max softmax (GROW=14), 5-phase walk preserved with
  warp-uniform predicates. NOT YET BUILT OR TESTED.
- Next: SCULPT_DIAG=1 window with R4D_ATTN_DIAG_WMMA in the diag
  loop; parity first, then timing vs. 38.9/96.1/145.1 ms/call
  scalar baselines (gate < ~5 ms/call).

## 2026-12-20 — Phase B WMMA: parity PASS, promoted to production

- WMMA kernel (one warp per query position, 16 GQA heads as M axis,
  DT16<1> f16, block-uniform phase walk) passes all device-test
  cases: worst rel 0.0076 (bf16 sparse) / 0.00688 (i8), rank-3 and
  rank-2, sparse + dense + used-flip.
- Timing (qlen 2048, i8, unsharded): 2.47 / 6.01 / 10.27 ms/call at
  ctx 4096/20000/65016 vs scalar best diag 31.4/78.3/117.1.
  Promoted from R4D_ATTN_DIAG_WMMA to production dispatch
  (scalar fallback only for q_ds/o_ds != 1); default-path window
  20261220-192757 PASS, same timings.
- Phase C next: cached page reps for sculpt_expand_kernel (f32
  reps, sequential per-dim mean order, strict-> tie-breaking) and
  per-layer hot done flags; reset on q_start==0 / ctx<prev_ctx.

## 2026-12-20 — Phase C cached path: root cause was test cu semantics

- Cached `sculpt_expand_kernel` fault was NOT a kernel bug: the
  device test passed `cu_seqlens` as token positions `{q_start, ctx}`
  while the kernel (and libref oracle) expect row offsets into the
  q buffer. With qbase=17952 the query-rep read ran up to 17952 rows
  past the 2048-row q buffer. Fixed 3 sites in
  `tests/r4d_sculpt_device_test.cpp` (one_chunk, probes,
  split_timing cached) to `{0, qlen}`. Serve passes
  `batch->cu_seqlens` (absolute row offsets) — correct already.
- All BISECT disables reverted; top-xt first-candidate tie guard
  added (`bi < 0 ||` — a valid -INFINITY score was silently skipped).
  Window 20261220-204753: full PASS incl. 8 cached interleaved/reset
  cases, index-identical to libref.
- Cached warm split timing (window 20261220-205122): 11.665 ms
  (ctx 32516) / 19.633 ms (ctx 65016) vs uncached 27.606 / 54.652;
  hot 0.013 ms (cache hit), expand 11.465 / 19.659 ms. Recorded in
  BENCHMARKS.md. Next: serve smoke + --profile-ops gate check.

## 2026-12-20 — Serve gate check: combined cost still loses to dense

- Fixed Phase C build break: per-layer cache fields were declared
  on Model but used via Layer (device test never builds the
  radiance binary, so it slipped). Moved fields to Layer.
- Profile window 20261220-210629 (TP=2, x=0.06, 32k+65k probes):
  sculpt_select 8,696 us/call, sculpt_attn_sel 4,113 us/call vs
  dense window=0 attn_paged 4,226 us/call. Combined 12.8 vs 4.2
  ms/call — win condition NOT met; WMMA attn alone is at parity,
  sculpt_select dominates. End-to-end: sculpt 2,278/2,086 vs
  pristine 2,563/2,304 tok/s (~11% slower). SC-042 gate decision:
  FAIL on serve numbers; next work is expand scoring/top-xt.

## 2026-12-20 — sculpt_expand_kernel fixed: gate met

- Parallel scoring (one ci/thread, d ascending, strict-> kPairs
  order) + parallel top-xt (strided scan, shared top_bv/top_bi
  reduction, LDS uint64_t taken_bits). Bug en route: nvalid was
  tid-0-local -> threads 1..127 computed xt=0 and exited, leaving
  stale top_bv/top_bi; fixed with shared nvalid_sh.
- Then removed redundant cached-branch kr staging (phase 2 streams
  rep_cache) and strided the query-rep peak/outlier scan over
  (pos, h) pairs. Cached warm expand: 11.47 -> 6.11 -> 0.70 ms
  (32K), 19.66 -> 6.60 -> 1.03 ms (65K). Parity PASS throughout.
- Serve gate (window 20261220-215951): sculpt_select 2,196 us/call
  (was 8,696), sculpt_attn_sel 4,013, combined 6,209 vs dense
  window=0 5,946 -- parity, win condition met. Probes: sculpt
  2,426/2,349 vs pristine 2,515/2,306 tok/s.

## 2026-12-20 — SC-050 130K/260K A/B at x=0.06: win

- Parameterized sculpt-ab-test.sh (SCULPT_AB_ARMS / SCULPT_AB_LENGTHS
  / SCULPT_AB_COOLDOWN) + bench.py --lengths; new sculpt-ab130-run.sh
  (dense + sculpt-x06 only, 129261/260000, 120s cooldown).
- Window 20261220-220918: 130K 2,587.5 vs 2,385.2 tok/s (1.085x,
  TTFT 49,971 vs 54,206 ms); 260K 2,477.8 vs 1,830.9 (1.354x,
  TTFT 104,974 vs 142,053 ms). Recorded in BENCHMARKS.md.
  Next: SC-052 needle recall across x=0.06 / x=0.20, then SC-051.

## 2026-12-20 — SC-052 needle recall: x=0.06 at parity

- New sculpt-needle-bench.py / sculpt-needle-test.sh / -run.sh
  (3 arms, single+multi at 3 lengths, greedy, substring scoring).
- Window 20261220-222826: dense 0.958, x06 0.944, x20 0.958
  overall; all perfect at 65K/130K targets. One depth-0.90 miss
  per arm at the smallest length (same gold/9471 for dense and
  x20). No x=0.06 dip. Next: SC-051 draft acceptance at x=0.06.

## 2026-12-20 — SC-051: draft acceptance hurt by Sculpt, x does not fix it

- New sculpt-draft-bench.py / -test.sh / -run.sh (32K prefill +
  256-token decode, 10 reps/arm, aggregate draft acceptance).
- Window 20261220-231115: dense 1.000, x06 0.634, x20 0.520.
  Bimodal per rep: perfect 224/224 (faster than dense) vs
  collapsed ~15-30% acceptance. x=0.20 no better than x=0.06.
  SC-053 decision: x=0.06 (speed + needle parity); decode cost
  is x-independent, so ship Sculpt opt-in (default off) pending
  a decode-side fix or acceptance with the regression.

## 2026-12-21 — SC-051 greedy isolation: cache reset clean, bimodality is sampling

- Extended sculpt-draft-bench.py: `--greedy` (temperature 0),
  `return_tokens: true`, per-rep token-id SHA-256 +
  `first_divergent_token_vs_rep0`; sculpt-draft-test.sh gained
  `SCULPT_DRAFT_REPS` passthrough.
- Window 20261221-035319 (greedy, 10 reps/arm): dense and
  sculpt-x06 both 2240/2240 (1.000).
- Window 20261221-040006 (greedy, 5 reps/arm): both 1120/1120;
  all 10 reps share token hash `e01e61a5dd7488bf`, identical
  across arms and reps. Cache reset is clean; no deterministic
  tail drift on this prompt. Sampled bimodality = near-tie
  sampling sensitivity. pred tok/s flipped between windows
  despite identical tokens — unstable harness signal.
  Dense-tail-chunk test not indicated. SC-060 still opt-in
  (D-009) pending sampled-serving acceptance decision.

## 2026-12-21 — DFlash2 depth x temperature sweep, Sculpt on

- New sculpt-draft-bench.py --temp-sweep (per-request
  temperature, paired seeds, round-robin) + sculpt-draft-sweep-
  test.sh/-run.sh (depth 7 vs 15, both sculpt x06/f512).
- Window 20261221-043002: 10 reps x 5 temps per depth.
  T<=0.8 indistinguishable, zero collapses at both depths;
  T=0.9/1.0 collapse, worse at depth 15 (0.449 vs 0.742 at
  T=1.0). Depth 15 decodes 260 vs 197 tok/s but halves
  prefill (~1251 vs ~2310 tok/s) -> depth 7 wins end-to-end
  for prefill-heavy work (~23.0s vs ~41.0s at 50K+256).
  Recommendation: depth 7, temperature <= 0.8 (0.8 is the
  highest safe value). Recorded in BENCHMARKS.md.

## 2026-12-21 — 2-axis sweep at T=0.9/1.0 (min_p x draft-coupling)

- New sculpt-draft-bench.py --axis-sweep + sculpt-draft-axis-
  test.sh/-run.sh (depth 7/15 x coupling off/on, paired seeds
  reused from the temperature sweep, top_k=64/top_p=0.95 held).
- Window 20261221-050356: baseline min_p=0.0 reproduced the
  previous window exactly. min_p=0.10 clears T=0.9 (0/10
  collapses both depths) but no setting clears T=1.0 (best
  depth 7/off/0.10: 0.868, 1/10). draft-coupling on at
  min_p=0.0 does not fix collapses (0.754/0.737, 0.554/0.508).
  Preset: depth 7, coupling off, min_p=0.10 for T>=0.9, or
  cap T<=0.8. Recorded in BENCHMARKS.md.

## 2026-12-21 — Dispatch-guard experiment (> 8 vs. > 16)

- Tag sculpt-pr-ready -> 07974b9e; branch sculpt-guard16 ->
  c0d7c83a (guard > 16 only). New sculpt-guard-test.sh/-run.sh:
  depth 15, coupling off, T=0.8 / min_p=0.10, 10 paired-seed
  reps, branch checkout verified by guard grep before each build.
- Window 20261221-080633: acceptance identical (2500/2550,
  0.980, 0 collapses, identical token hashes), pred 260.9 vs.
  191.1 tok/s (Sculpt verify faster), but prompt 1254.6 vs.
  2306.9 tok/s (guard16 restores prefill; rep 0 ~2820 both,
  reps 1-9 diverge). End-to-end ~40.9s vs. ~23.0s per request.
  Mechanism for prompt effect is cross-request state, not
  identified. Host restored to sculpt-prefill, clean; .rad MD5
  unchanged (12f5b30ed999fc1b46dd5d030e1ea256). Recorded in
  BENCHMARKS.md.

## 2026-12-21 — Guard prompt conclusion corrected (profile + timings)

- Profile window 20261221-081709 (1-req vs. 2-req --profile-ops
  deltas): second request adds only ~3.5s device time vs. ~43.6s
  for the first, similar in both arms (3576.7 vs. 3541.6 ms) --
  reps 1-9 are prefix-cache tail requests, not full prefills.
- Timings window 20261221-082752 confirms: req0 full prefill
  (prompt_n=50016, cache_n=0, 2794 vs. 2822 tok/s); req1 cache
  hit (prompt_n=864, cache_n=49152, prompt_ms 693 vs. 373 ms).
  Full-prefill end-to-end is a wash (~18.9s vs. ~19.1s);
  guard > 8 (Sculpt verify) is fine, > 16 buys nothing.
  BENCHMARKS.md guard section corrected.

## 2026-12-21 — Prefix-cache hygiene for future sweeps

- sculpt-draft-bench.py now records timings prompt_n/cache_n/
  prompt_ms per request in all modes (axis, temp-sweep, default)
  and prompt_n/cache_n medians in summaries; new
  --bust-prefix-cache flag POSTs /reset_prefix_cache before every
  measured request (off by default, so draft-acceptance sweeps
  keep their fast cache-tail setup; use it when prefill
  throughput is the measurement). sculpt-ab-bench.py records
  timings prompt_n/cache_n alongside usage cached_tokens.
  Verified: py_compile + --help only (no live-server reset).

## 2026-12-21 — T=1.0 follow-up: min_p 0.12-0.15 / top_p 0.90

- New sculpt-draft-t1-test.sh/-run.sh (depth 7, coupling off,
  T=1.0, top_k=64, paired seeds 1000*rep+4); bench gained
  --top-ps for --axis-sweep.
- Window 20261221-090256: control (top_p 0.95, min_p 0.10)
  reproduced 0.868 / 1 collapsed exactly (rep 1, 183/518).
  min_p 0.12 and 0.15 -> 2240/2240 (1.000), 0/10 at both
  top_p 0.95 and 0.90. top_p 0.90 alone does not fix it.
  Preset: depth 7, coupling off, min_p=0.12 at T=1.0.
  Recorded in BENCHMARKS.md.

## 2026-12-21 — 512K-context prefill A/B

- New sculpt-512k-test.sh/-run.sh (reuses sculpt-ab-test.sh via
  SCULPT_AB_LENGTHS=512000, SCULPT_AB_MAX_MODEL_LEN=1048576,
  cooldown 120s); bench gained 512000 LENGTHS row.
- Window 20261221-091944: dense 1277.6 tok/s (TTFT 400,080 ms)
  vs. sculpt x06 2465.2 tok/s (1.93x, TTFT 207,396 ms) vs.
  sculpt x20 2160.6 tok/s (1.69x). All reps cold (cache_n=0).
  x=0.06 dominates x=0.20 at 512K too. Recorded in BENCHMARKS.md.

## 2026-12-21 — 1M expansion ceiling fixed; needle recall restored

- Diagnosis (TODO-NEXT-SESSION-1M-EXPANSION.md): `sculpt_expand_kernel`
  shared budget was 2048 candidates with `if (ncand > 2048) return;`,
  so expansion returned sel_count=0 for query pages beyond ~267K.
  Also `xt` was uncapped at `max_sel` (256), spilling into the next
  query page's row for large t. Fix: `kMaxCand = 8192`, guard and
  taken_bits sized from it, `xt` capped at `max_sel`.
- Device test: `check_case` parameterized on `x_permille`; added
  unconditional `ctx=50000` i8 and `ctx=272000` i8 x=200 cases
  (ncand=2080, xt_raw=425 — 270000 would give ncand=2048 exactly,
  so the old guard would not trip). Windows 20261221-184353 and
  -184751: PASS, tables identical, attn worst rel 0.00618.
- Needle rerun window 20261221-185352 (512K/1M, dense/x06/x20,
  max_tokens=256): all arms 1.000 at both lengths (3/3 single,
  4/4 multi). Previous 1M sculpt 0.292 was the ceiling, not
  hot-key coverage. Recorded in BENCHMARKS.md. Canonical :8003
  verified healthy/resident after each window.

## 2026-12-21 — PP + decode, sculpt x=0.20 only (16K/256K/512K)

- New sculpt-x20-pp-test.sh/-run.sh (single arm sculpt-x20,
  x=200/f=1024, max-model-len 1048576) reusing sculpt-ab-test.sh;
  added 16384 and 256000 rows to sculpt-ab-bench.py LENGTHS
  (existing rows untouched).
- Window 20261221-205959: 16K 3105.0 tok/s (TTFT 5,281 ms),
  256K 1974.6 tok/s (129,664 ms), 512K 1821.4 tok/s
  (280,643 ms), all 2 cold reps (cache_n=0); decode probe
  80.6 tok/s, draft acc 176/588. 512K rate below the earlier
  512K A/B x20 figure (2160.6) — window/clock difference,
  flagged in BENCHMARKS.md. Recorded in BENCHMARKS.md.
  Canonical :8003 verified healthy/resident after the window.

## 2026-12-21 — PP + decode, dense only (16K/256K)

- New sculpt-dense-pp-test.sh/-run.sh (single arm dense,
  sculpt: off, max-model-len 1048576) reusing sculpt-ab-test.sh.
- Window 20261221-212542: 16K 3282.9 tok/s (TTFT 4,993 ms),
  256K 1835.2 tok/s (139,515 ms), all 2 cold reps
  (cache_n=0); decode probe 170.6 tok/s, draft acc 199/392.
  vs. x=0.20: dense faster at 16K (1.06x), x20 faster at
  256K (1.08x); decode probes single-sample, flagged
  unreplicated in BENCHMARKS.md. Recorded in BENCHMARKS.md.
  Canonical :8003 verified healthy/resident after the window.

## 2026-12-21 — Serve --profile-ops gate re-measurement

- Re-ran sculpt-profile-run.sh (pristine dense vs. sculpt
  x=0.06, 32K/65K probes) on the current tree (includes the
  1M expansion-ceiling fix). Aggregated all profile dumps,
  both ranks: sculpt_select 2,158 us/call (was 2,196),
  sculpt_attn_sel 3,962 (was 4,013), dense attn_paged
  window=0 5,964 (was 5,946). Combined 6,120 vs. 6,209
  previously — no regression; 7.2 ms combined condition
  still met. Recorded in BENCHMARKS.md. Canonical :8003
  verified healthy/resident after the window.

## 2026-12-21 — PP, sculpt x=0.06 only at 512K

- New sculpt-x06-512k-test.sh/-run.sh (single arm
  sculpt-x06, x=60/f=512, max-model-len 1048576) reusing
  sculpt-ab-test.sh.
- Window 20261221-220936: 512K 2164.1 tok/s (TTFT
  236,248 ms), 2 cold reps (cache_n=0); decode probe
  139.3 tok/s, draft acc 213/336. Below the earlier
  512K A/B x06 figure (2465.2) — single window, flagged
  as window/clock variance, not a regression claim.
  Recorded in BENCHMARKS.md. Canonical :8003 verified
  healthy/resident after the window.

## 2026-12-21 — Sculpt rebased onto Radiance 2.12.0 (sculpt-212)

- v2.12.0 is a single squashed commit (45bdf760) on v2.11.0,
  no Sculpt in it. Rebased sculpt-prefill onto it in a new
  worktree /home/usr/radiance-2.12.0-sculpt (branch
  sculpt-212, HEAD b4366955); sculpt-prefill kept as
  fallback. Only conflicts: museglimmer.cpp (4 hunks —
  re-anchored Sculpt dispatch after upstream's qkv_store
  if/else, kept gate_mul/kRotO/fuse_junc handling) and
  tests/CMakeLists.txt (union of exclude lists).
- New sculpt-212-gpu-test.sh/-run.sh remount /src to the
  2.12.0 worktree via compose override (dev.yaml untouched)
  and drop stale *.o before building. Window
  20261221-223420: r4d_sculpt_device_test PASS, incl.
  ctx=272000 x=200 tables identical, attn worst rel 0.00618.
  ccache enabled identically (CXX/HIP launcher, CCACHE_DIR
  /ccache). Canonical :8003 verified healthy/resident.

## 2026-12-21 — 2.12.0 gate + x06 512K re-measurement

- New sculpt-212-profile-* and sculpt-212-x06-512k-*
  wrappers remount /src to the 2.12.0-sculpt worktree via
  SCULPT_PROFILE_SRC_DIR / SCULPT_AB_SRC_DIR hooks added to
  sculpt-profile-test.sh / sculpt-ab-test.sh.
- Profile window 20261221-225604 (pristine 2.11.0 dense vs.
  sculpt-212 x06): sculpt_select 2,228 us/call,
  sculpt_attn_sel 4,004, dense attn_paged window=0 5,890.
  Combined 6,232 — 7.2 ms condition met on 2.12.0.
- x06 512K window 20261221-231201: 2045.7 tok/s (TTFT
  249,883 ms), 2 cold reps; decode probe 152.5 tok/s.
  Recorded in BENCHMARKS.md. Canonical :8003 verified
  healthy/resident after both windows.

## 2026-12-21 — 260K split + attn timing on 2.12.0

- Added Case{260000, 2048, true} to split_timing and the
  R4D_ATTN_TIMING block in r4d_sculpt_device_test.cpp
  (sculpt-212 worktree); new sculpt-212-timing-test.sh /
  -run.sh (R4D_ATTN_TIMING=1 + R4D_SPLIT_TIMING=1).
- Window 20261221-234938: PASS. At 260K (qlen 2048, i8):
  sculpt_select full 186.672 ms (hot 3.538, expand
  179.491; cached-warm full 3.093 ms), sculpt_attn_sel
  24.924 ms/call. Selection page is 128 tokens, per KV
  head. Recorded in BENCHMARKS.md. Canonical :8003
  verified healthy/resident.

- 1M prefill A/B on sculpt-212 (window 20261222-055938,
  sculpt-212-1m-test.sh/-run.sh, new 1040000 LENGTHS row,
  HTTP timeout 600->1800s): dense 774.3 tok/s (TTFT
  1,343,251 ms), x06/f512 1790.7 (580,845 ms, 2.31x),
  x20/f1024 1598.4 (650,714 ms, 2.06x); x06 1.12x faster
  than x20. cache_n=0 both reps all arms. Recorded in
  BENCHMARKS.md. Canonical :8003 verified healthy/resident
  after window.

- Step 1 (dense-threshold gate) implemented on sculpt-212,
  uncommitted: sculpt_dense_thr default 32768; step() gate
  on max_ctx_len + max_q_len > thr; sculpt_on forced off
  when g.max_ctx <= thr; per-layer fill prev_ctx invalidation
  on max_ctx_len == 0; reset kernel also on prev != q_start.
  Device test PASS (window 20261222-085132); x06 512K serve
  2053.4 tok/s, cache_n=0 (window 20261222-085804), within
  prior spread. Recorded in BENCHMARKS.md. Canonical :8003
  verified healthy/resident after both windows.

- T1/T2 Step 1 validation gates: T1 new check_cached_transition
  cases (dense-to-sparse ctx=34816; stale prev 33000->34816)
  PASS vs libref (window 20261222-092540). T2 (window
  20261222-093226): x06 within 0.4% of dense at 4096/24576,
  zero sculpt op calls in --profile-ops dumps, zero sculpt
  op declarations at max-model-len 32768. Decode single-sample
  probes vary ~7% run-to-run; prefill/TTFT medians pass +-2%.
  Recorded in BENCHMARKS.md. Canonical :8003 verified
  healthy/resident after window.

- Step 2 (adaptive speculative depth) implemented on
  sculpt-212, uncommitted: SchedReq.low_acc_streak /
  sculpt_auto_off; scheduler.cpp:5109 acc_off dropped the
  cfg_.draft_min_accept > 0 conjunct; new else-if
  (cfg_.sculpt && !ngram && !suffix) fast-trip in commit:
  2 consecutive n_spec>=3 && accepted<=1 blocks trip
  spec_off, probe cadence 16->32->64->128, recovery at
  accepted >= max(2, n_spec/2). T3 (window
  20261222-101715, sculpt-212-t3-test.sh/-run.sh,
  sculpt-t3-bench.py, 2 prompts x T 0.7/0.9/1.0 x 10 seeds,
  256 tokens, min_p=0.0): fox medians 272.1/271.7/271.3
  tok/s, floors 272.0/76.2/59.0; prose medians
  173.8/66.8/54.0, floors 49.8/46.8/47.4. 65 off / 41 on
  transitions; collapsed rows show suppressed draft_n
  (70-140 vs 231-280 healthy) -- floor is non-spec decode
  rate at 32-48K ctx. No pre-patch control arm; no A/B
  speedup claimed. Recorded in BENCHMARKS.md. Canonical
  :8003 verified healthy/resident after window.

- T4 (Step 3 diffuse quality & long-context anchor) PASS:
  window 20261222-121814, sculpt-t4-bench.py (48 ledger
  entries across 64K/128K filler, 12 scenarios/length,
  count/sum/threshold/argmax, T=0, 3072-token cap, first
  well-formed FINAL: scored). dense/x06/x20 all 1.000 at
  both lengths (24/24 each), cache_n=0. First attempt
  (window 20261222-103228) was a harness failure: 1024-token
  cap truncated enumeration (dense 0.000); small-sample
  check (20261222-121157, dense 8K/16K) validated fixed
  harness/scorer. All completions finish=length: model
  answers at ~36-57% then repeats FINAL: until cap
  (ignore_eos). Watchdog 3600s deadline fired during
  cooldown after x20; restore failed, :8003 started
  manually, verified healthy/resident. Recorded in
  BENCHMARKS.md.

- --sculpt flipped on by default at x=0.06/f=512
  (Config::sculpt=true; plugin defaults resolve unset
  x/f/threshold to 60/512/32768; help text, rad_builder.h,
  docs/SCULPT.md updated). Post-flip PP check (window
  20261222-141015, sculpt-212-default-pp-test.sh/-run.sh,
  default arm with NO sculpt keys vs explicit sculpt: off,
  3 reps, cache_n=0): 16K default 3216.0 vs dense 3218.2
  tok/s (1.00x, below 32,768 threshold); 256K default
  2274.4 vs dense 1746.7 (1.30x, TTFT 112,622 vs 146,639
  ms). Default log shows sculpt op-mapping lines. Recorded
  in BENCHMARKS.md. Canonical :8003 verified
  healthy/resident after window.

- Correction to default-flip PP note: decode probe gap
  (default 63.7 vs dense 168.4 tok/s) is Step 2 fast-trip,
  not variance. Default arm log: 7 sculpt auto-off
  transitions; draft_n 147 vs dense 413 at acceptance
  49.0% vs 48.0%. Probe uses server-default sampling on a
  code prompt; streak trigger (2x accepted<=1) fires even
  at ~49% overall acceptance. BENCHMARKS.md caveat
  corrected.

- Fast-trip fix (Step 2 middle band): scheduler.cpp
  fast-trip now armed only when r.n_computed exceeds the
  dense threshold (32768 default), trips on 4 consecutive
  n_spec>=5 && accepted<=1 blocks (was 2, n_spec>=3),
  recovers at accepted>=2 (was max(2, n_spec/2)).
  Re-verified (window 20261222-145245, default vs dense
  PP): decode probe default 155.6 vs dense 117.0 tok/s
  (draft_n 448 vs 595); only 1 auto-off transition, a
  256K cell (request 6). PP: 16K 3208.2 vs 3212.4;
  256K 2278.4 vs 1751.7 (1.30x). Recorded in
  BENCHMARKS.md. Canonical :8003 healthy/resident.
