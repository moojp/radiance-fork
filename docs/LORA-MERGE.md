# Merged LoRA for image and video generators (`--lora-merge`)

A generator normally serves a request's adapters from a runtime slot: every targeted GEMM gets a
`lora_shrink` / `lora_expand` pair after it, and the slot holds the request's combination at the
slot rank (`--max-lora-rank`, 64 by default). Two costs come with that:

- every pass pays the low-rank ops, in proportion to the combination's rank, and
- a combination wider than the slot (four rank-32 LoRAs are rank 128), or one with full-rank
  LoHa / LoKr modules, is truncated to the slot rank by a randomized SVD.

`--lora-merge` (YAML `lora-merge:`) adds the combination into the base weights instead, so the
GEMMs read `W + sum(s_i B_i A_i)` directly: exact at any total rank, and the passes are the base
model's. Only one combination can be in the weights at a time.

| mode | what happens |
|---|---|
| `off` (default) | slots only, as before |
| `on` | every combination is merged; a request with no adapters waits for the weights to hold none |
| `auto` | a combination the slot holds exactly (low-rank, total rank within `--max-lora-rank`) takes a slot on the base weights; anything wider, or with full-rank modules, is merged |

## How requests are admitted

The weights hold one key: the base, or one combination. The image endpoint's turn queue admits
requests in arrival order. A request whose combination is the one in the weights (or the base,
with `auto`'s slot combinations riding on it) is admitted at once, and any number of them run and
batch together. A request for another combination waits until the requests running on the
current one finish, then the weights are swapped and it runs. Requests keep their order, so a
queue that alternates combinations swaps every time. Group your requests by combination when you
can.

## What a swap costs

A swap restores the weights the previous combination changed, then adds the new one:

1. **Backup**, once per weight for the engine's life. Before a weight is first written, its
   pristine bytes are copied to pinned host memory. Only weights an adapter reaches are backed up
   (about 16 GB for MOSS-Image's DiT).
2. **Restore**: those bytes are copied back. Subtracting the old delta would drift by bf16
   rounding, so it is never done.
3. **Compose and pack** on the CPU (the slot path's own code), into per-weight factors. The last
   four combinations (up to 8 GiB) stay cached, so swapping back to a recent one skips this step.
4. **Add**: libcdna's `lora_expand_mm`, run over each weight as its output `y`, computes
   `W += B A` with f32 accumulation and one bf16 rounding per rank chunk.

MOSS-Image on the MI100 (PCIe 3 x16), 164 targeted weights, four rank-32 LoRAs:

| step | time |
|---|---|
| first merge (backup + compose + pack + add) | 13.5 s |
| compose + pack, a new combination | 6.8 s |
| restore the base | 1.4 s |
| swap back to a cached combination (add only) | 0.6 s |

At 30 steps and 1024x1024 that combination costs about 9 to 17 s more per picture in a slot,
truncated to rank 64 (the worst module kept 89% of its delta). Merged, it costs nothing per
picture once the weights hold it, and it is exact. One rank-32 LoRA gives the same picture either
way (PSNR 36 dB between the two, the difference being bf16 rounding of the merged weight). After a
merge, a picture with no adapters is bit-identical to one from a server that never merged.

## Requirements and limits

- Each targeted weight must be a plain bf16, f16 or f32 `[N, K]` matrix resident in VRAM (an
  unquantised DiT such as the `*-bf16dit.rad` MOSS containers). A quantised, relaid, offloaded or
  mapped weight is refused, the request fails, and the weights go back to the base.
- The slot pools are still allocated in `on` mode (set `max-loras: 1` to keep them small).
- LoHa and LoKr modules are not low-rank. A merge approximates them at the merge's rank, as a slot
  does at its own.
- Bias and row-mixer deltas are written into their weights as the merged values.
