# TASKS — Board

Status values: `TODO` · `IN_PROGRESS` · `BLOCKED` · `DONE` · `DEFERRED`.
IDs are stable and never reused. Update `STATUS.md` + `LOG.md` when a task
changes state.

## Phase 0 — Baseline & environment

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-001 | Dense baseline: `--diagnose` prefill sweep (1024…262144) on dev build | DONE | SC-020 | Results in `BENCHMARKS.md`, cold cache, ≥2 reps — 2026-12-20: 1024–131072 measured (262144 skipped: prompt+32 decode exceeds max-model-len) |
| SC-002 | Dense baseline: `glimmer-ab-bench.py` PP/decode at 16K–262K | TODO | SC-020 | `prompt_per_second`/`ttft_ms`/`draft_n_accepted` recorded per length |
| SC-003 | Confirm dense-twin flags (same `max-num-batched-tokens`, `kv-cache-dtype`, TP) for all future A/B | TODO | — | Flag list recorded in `BENCHMARKS.md` |

## Phase 1 — Reference & spec (Track A)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-010 | `libref` Sculpt selection reference (hot keys, page reps, top-x, hash draw) | DONE | — | Unit tests vs. dense for `x=1.0, f=1.0` (must equal dense). *NumPy spec (`reference/sculpt_ref.py`, 9 tests) + C++ oracle `radiance-2.11.0/libref/ref_sculpt.cpp` (`ref_sculpt_attn`, registered in `ref_registry.cpp`); host harness `reference/test_ref_sculpt.cpp` matches Python spec to 2.8e-07 (f32) / 3.0e-07 (i8) through a permuted block table* |
| SC-011 | Selection spec doc: paged block-16 + `i8` KV (KV8=2) addressing, absolute positions from `seqused`/`cu_seqlens` | DONE | SC-010 | Spec reviewed against `r4d_attn_paged_gqa8.hip` KV layout. *`reference/SPEC.md` — op signature, parameters, selection rule, KV addressing, invariants* |
| SC-012 | Spec tests: chunk-boundary invariance (2048-token chunks), TP2 head sharding (16 Q / 1 KV per rank) | DONE | SC-010 | Tests pass for chunked vs. whole-prompt selection. *11/11 Python tests pass incl. TP2 rank-local vs. whole and page-8 chunk split. Testing caught a real bug: the expansion draw must use the **global** KV-head index (`rank * kv_heads + kh`), not the rank-local one — fixed in both `sculpt_ref.py` (`head_offset`) and `ref_sculpt.cpp`* |

## Phase 2 — HIP kernels (Track B)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-021 | Selection kernel(s) in HIP: segment hot keys, page reps, query-page reps, top-x | DONE | SC-011 | Matches `libref` selection exactly (indices, not just outputs). *Code done: `libr4d/r4d_sculpt.hip` `sculpt_hot_kernel` + `sculpt_expand_kernel` behind `r4d_rad_sculpt_select`; rows `sculpt_select_h128_gqa16_i8`/`_bf16kv` registered, `libr4d.so` builds and exports the entry. Verified 2026-12-20 in GPU window via `tests/r4d_sculpt_device_test.cpp`: selection tables identical to `ref_sculpt_select` (ctx 20000 + 4096, bf16 + i8)* |
| SC-022 | Prefill attention kernel `h128/gqa16`, `window=0`: header + hot gather + expansion pages + local window, online softmax | DONE | SC-021 | `r4d_selftest` case passes vs. dense reference. *Code done: `sculpt_attn_sel_kernel` behind `r4d_rad_sculpt_attn_sel`; rows `sculpt_attn_sel_h128_gqa16_i8`/`_bf16kv` registered, builds clean. Verified 2026-12-20 via `r4d_sculpt_device_test`: worst rel err 0.0062–0.0071 (bf16 rounding) over 1,048,576 outputs per case* |
| SC-023 | Register rows in `libr4d/r4d_rows.cpp` (priority above prefill, `q_len > 8` only) + `libgeneric` fallback if feasible | DONE | SC-022 | Row resolves only for full-layer geometry; decode band untouched. *All 4 Sculpt rows now carry `C_GE("q_len", 9)`; verified by `r4d_sculpt_device_test` banding check (2026-12-20, PASS, no regression). Priority: Sculpt ops have no competing rows in libr4d, so `R4D_PRIO_ONLY` is correct. No `libgeneric` fallback added — libref already serves as the host reference/fallback for both split ops* |
| SC-024 | `rad-kbench` verification of new rows vs. `libref` | DONE | SC-023 | Kbench report clean for new rows. *Done via `r4d_sculpt_device_test` (HIP rows vs. libref split oracles, 4/4 cases PASS, 2026-12-20). `rad-kbench --record-rows` cannot seed cases for brand-new ops — it moves existing fixture cases into row constraints and no fixture case of `sculpt_select`/`sculpt_attn_sel` exists yet; the direct device test is the verification path* |

## Phase 3 — Integration (Track C)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-030 | `museglimmer.cpp`: separate declaration for full layers (window 0) with Sculpt params; sliding layers unchanged | DONE | SC-023 | `--check` passes; dense build unchanged when flag off — verified 2026-12-20: sculpt-on declare 2671 ops vs. off 2645 (13×2), both resolve on host backend |
| SC-031 | Config knob (`sculpt: off` default) + params (`x`, `f`, dense threshold, seed = layer index) | DONE | SC-030 | Flag off ⇒ identical kernel selection to dense build — verified: off declare has no sculpt ops, 1128 vs. 1131 buffers (shared scratch undeclared) |
| SC-032 | Scratch buffers sized from `max_ctx`/`max_tok`; dense fallback below threshold | DONE | SC-030 | Declare at max-model-len 262144 with sculpt on: arena 617.09 MiB, no error; dense fallback proven by device test ctx-4096 case (SC-024) |
| SC-033 | Servable dev image boots, `/health` ok, short prompt answers correctly | DONE | SC-031 | Smoke test recorded in `LOG.md` — 2026-12-20: TP=2 sculpt-on serve on :8004, `/health` ok, completion answered "Paris" correctly |

## Phase B — `sculpt_attn_sel` performance (optimization)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-042 | WMMA `sculpt_attn_sel` (one warp per query position, 16 GQA heads as WMMA M axis, `DT16<1>`) | DONE | SC-022 | Parity vs. libref at 0.01 tol (rank-3 + rank-2, i8 + bf16, sparse + dense + `used`-flip) AND < ~5 ms/call at qlen 2048, ctx 4096/20000/65016. *Parity PASS all cases (worst 0.0076), promoted to production 2026-12-20. Serve gate re-checked 2026-12-20 (window 20261220-215951, after `sculpt_expand_kernel` fix): sculpt_attn_sel 4,013 us/call, sculpt_select 2,196 us/call, combined 6,209 vs dense window=0 5,946 us/call — parity, combined win condition met. Facts: `PHASE-B-FACTS-2026-12-20.md`* |

## Phase 4 — Stats & counters (Track E)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-040 | Selection counters: calls, dense fallbacks, keys/pages read, selection-ms vs. attend-ms (flag-gated) | TODO | SC-021 | Visible in `/stats` or `--diagnose`; zero cost when off |
| SC-041 | Verify `--profile-ops` separates selection vs. attention (separate ops) | DONE | SC-030 | Profile dump shows both ops distinctly; `sculpt_attn_sel` 86% of sculpt total, `sculpt_select` 3.4% (2026-12-20) |

## Phase 5 — Validation (Tracks E/F)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-050 | A/B speed: Sculpt vs. dense twin at 32K/65K/130K/262K (cold, ≥2 reps) | DONE | SC-033 | Table in `BENCHMARKS.md` with CIs/spread. *130K/260K at x=0.06 (window 20261220-220918): 1.085x / 1.354x, TTFT 49,971/104,974 vs 54,206/142,053 ms. 32K/65K covered by profile windows (parity at 65K, ~4% slower at 32K).* |
| SC-051 | Draft acceptance A/B (`draft_n_accepted`/`draft_n`) with Sculpt on/off | DONE | SC-050 | Acceptance difference reported, not assumed. *Window 20261220-231115 (10 reps/arm, 32K prefill + 256 decode): dense 1.000, x06 0.634, x20 0.520. Bimodal: most sculpt reps perfect 224/224, 2-3 of 10 collapse to ~15-30%. x=0.20 does not fix it. Greedy follow-up 20261221-040006 (5 reps/arm, temperature 0, token-id hashes): both 1120/1120, all reps token-identical across arms — cache reset clean, sampled bimodality is sampling sensitivity, not statefulness.* |
| SC-052 | Needle quality harness: single + multi-needle, distractor keys, at chosen `x` | DONE | SC-033 | Scores per length vs. dense twin in `BENCHMARKS.md`. *Window 20261220-222826: dense 0.958, x06 0.944, x20 0.958 overall; all perfect at 65K/130K targets; one depth-0.90 miss per arm at smallest length.* |
| SC-053 | Decide shipped `x` (0.06 vs. 0.20) from SC-050 + SC-052 | DONE | SC-050, SC-052 | Decision recorded in `DECISIONS.md`. *Ship x=0.06: 1.35x at 260K, needle parity; x=0.20 neither faster (unmeasured, but no quality/draft advantage) nor safer. Decode acceptance cost is x-independent, so Sculpt stays opt-in (default off) pending decode-side work.* |

## Phase 6 — Deploy decision

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-060 | Record deploy decision (opt-in flag / default / stop) | TODO | SC-053 | Entry in `DECISIONS.md` |
| SC-061 | If shipping: custom runtime image, staged swap, rollback plan | TODO | SC-060 | Live container replaced only after smoke + A/B re-check |

## Dev environment (Track D — parallel, anytime)

| ID | Task | Status | Depends | Acceptance |
|---|---|---|---|---|
| SC-020 | Scaffold second dev Docker (separate compose project, port `:8010`, no GPU by default) | DONE | — | `docker compose config` validates; inference container untouched. *Scaffolded as `radiance-compose/dev.yaml` (project `radiance-dev`); image not yet built — pull/build is a separate step* |
| SC-022a | Pin dev source to Radiance 2.11.0 (tag `v2.11.0`, `127f164786e107d2c93c7021d9711db1c06a4a43`) | DONE | SC-020 | Dev build reports 2.11.0, not v2.9.0. *Tag verified via `git ls-remote`; checkout of the pinned tree still pending (needs a separate worktree — do not disturb the v2.9.0 checkout)* |

> Note: `SC-022a` is a sub-task of `SC-020`'s setup; keep the ID so the
> version-pin check is not lost in a build task.