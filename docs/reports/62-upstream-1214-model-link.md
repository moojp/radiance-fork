# 62 — Verify the 1214 uncensored container on upstream v2.10.1 and add the model link

**Base:** `v2.10.1` (`fb0b4a3c`). **Branch:** `night/62-upstream-1214-model-link`.

## What changed

- Ported the DSpark MXFP4 stage declaration from the 1214 line to 2.10.1:
  `deepseek41` now sets `allow_mxfp4`, declares the DSpark activation and down
  code pairs, and issues `quant_act_fp8` before the stage MoE; `MoeQ::declare`
  passes the quantised-expert `gq` geometry (`w_bf16` follows `act_bf16()`).
- Added `bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance` to the DeepSeek-V4.1
  row of `README.md`.
- Appended the v2.10.1 compatibility note to `MEMORY.md`.

## Open 1214 PRs — not needed for this container

Checked #1318 (E4M3 Engram: ours is IQ4_NL), #1359 (quantiser sign fix), #1360
(IQ2_XXS speed), #1373/#1377 (TP6), #1380 (broad TP6/mixed-rate integration),
#1383 (IQR experts), #1390 (conversion pad), #1402 (opt-in prefill skip).
None is required for this TP4 IQ2_XXS/IQ3_XXS + IQ4_NL Engram + MXFP4 DSpark
container; no competing PR is opened here.

## Stock v2.10.1 boot evidence

Before the port, the full config failed at declare:

```
radiance: 'blk.40.ffn_gate_up_exps.0.weight' is stored as MXFP4, which this build does not serve.
radiance: deepseek41: MoeQ::probe(b, nm, l, s, &s.cfg) refused (-18)
radiance: deepseek41: dsp_stage_ops(b, m, L) refused (-18)
E[0] deepseek41: rad_arch_declare returned unsupported
```

The `prefill-staging` config key is also gone in 2.10.1 (`... is not a key`); it
was removed from the test launch. With the DSpark MXFP4 port and the daily's
tested flags (DSpark 5, `spec-ngram: 0`, `draft-hybrid: on`, TP4 exact, host
pool 72 GiB, fp8 KV, disk n-gram), stock v2.10.1 + this patch:

- loaded `ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad` in **17.9 s**,
  holding 30.67 GiB a card, 9 KV groups, 103.00 GiB n-gram mapped;
- answered `Reply with exactly: OK` with `content: "OK"` (HTTP 200, 0.16 s);
- restored the live daily (`:8010` resident, watchdog active, `RESTORE_RC=0`).

Artifacts: `/home/don/.hermes/profiles/ai/cache/scratch/62/window-fix.log`,
`answer-trunk.json`; test window 02:30:42–02:31:46 CST.

## Gate

`radiance-1214-hip` on the v2.10.1 worktree: **pass**, digest `c5f89a3e190482c2`
(configure + build, 727 ms).

## HF card follow-up

The model card's `RUNNING.md` still points at the fork branch and includes the
removed `--prefill-staging off` flag; update it to the v2.10.1 release once this
PR lands.
