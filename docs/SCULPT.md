# Sculpt-E: sparse prefill attention

The full-attention (window 0) layers of Muse Glimmer 1.5 30B do not have
to attend to the whole history during prefill. With `--sculpt on`, a
prefill step with `q_len > 8` selects a sparse key set per query page
and attends only to it; decode (`q_len <= 8`, including DFlash2 verify),
sliding-window layers, and every layer when `--sculpt` is off stay on
dense `attn_paged`. The flag is off by default: the default budget is
not lossless (see Quality).

The declaration side is `arch/museglimmer/museglimmer.cpp`. The kernels
are libr4d's `sculpt_select` and `sculpt_attn_sel` (`libr4d/r4d_sculpt.hip`);
the fused `sculpt_attn` op is the reference definition only (libref
oracle + libavx host row). Schemas and operand contracts are in
`abi/rad_op_schemas.h`.

## Shape

Geometry is fixed by the checkpoint: `head_dim` 128, 32 query heads /
2 KV heads (GQA 16), KV block 16. Selection is per KV head: all 16
query heads in a GQA group share one key set. Pages are 128 tokens,
segments are 32 pages (4096 tokens), the local window is 8 pages.

## Computation

For each query page (128 query positions) and KV head, the key set is
the disjoint union of:

- **Header**: the first segment (4096 tokens).
- **Hot keys**: for each finalised far segment (a segment whose last
  token is already in the KV cache), the `page_size * hot_pages`
  (128) keys farthest from the segment's mean key.
- **Expansion pages**: far pages ranked by query/key page-representative
  score (mean, peak and outlier representatives), keeping the top
  `x_permille` fraction; a unit draws expansion pages only when
  `hash32(seed, global KV head, page) / 2^32 < f_per1024 / 1024`.
- **Local window**: the last `local_pages` (8) pages, always dense.

Below `dense_kv_threshold` KV tokens (default 32768), and for query
pages with no finalised far segment, attention is dense causal.
Selection is cached per layer (hot keys and page representatives in
f32, with done flags gated on segment finalisation and a reset on
`q_start == 0` or a shrinking context), so later chunks reuse earlier
work instead of recomputing it.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--sculpt` | `off` | Enable Sculpt-E on full layers. |
| `--sculpt-x` | `60` | Expansion budget in permille (1–1000). |
| `--sculpt-f` | `512` | Fraction of units drawing expansion pages, per 1024 (1–1024). |
| `--sculpt-dense-threshold` | `32768` | Dense fallback below this many KV tokens. |

## Quality

Sculpt-E trades retrieval quality for prefill speed. Measured on
Muse Glimmer 1.5 30B (TP=2, i8 KV): at `x = 0.06` prefill is
1.09× faster at 130K and 1.35× at 260K tokens with needle recall
0.944 vs. 0.958 dense; `x = 0.20` restores recall (0.958) at a
smaller speedup. Draft acceptance under sampled decoding also drops
at high temperature (T ≥ 0.9); the Step 2 sculpt fast-trip
pauses drafting after four consecutive low-acceptance blocks
and probes back, without touching `min_p`. Sculpt is on by
default at `x = 0.06` (T1–T4 gates passed 2026-12-22);
`--sculpt off` restores dense prefill.