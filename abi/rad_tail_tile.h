/* -*- mode: c++ -*-
 * The two tiles a routed layer's pass is posted against: the CPU arm's, and the mailbox's (the GPU
 * tail's), each in rows and in rows * top_k.
 *
 * ONE DEFINITION, THREE READERS, and that is the point. The arch decides whether a routed layer
 * posts a mailbox at all (arch/common/rad_block_moe_q.h), the post decides whether what it is
 * handed fits (core/runtime/cputail.cpp, ct_post), and the stager decides whether to skip its
 * experts' reads (core/place/stager.cpp). While the arch tested its own literals (`rows <= 16 &&
 * rows * k <= 256`) and the post took what its buffers held, every prefill pass was refused at the
 * arch -- the engine's narrowest prefill tile is 64 rows, because a chunk must end on a linear-state
 * boundary -- so a resident pair read its experts from the pool instead of computing them on the
 * tail card, and paid 18.4 s of ttft where 1.3 s was enough. The tile is therefore a number the
 * arch can name.
 *
 * TWO TILES, NOT ONE, because the two arms serve what their own kernels hold. The CPU arm's kernels
 * keep the whole activation tile in LDS (16 rows; 64 would be 160 KiB on a 64 KiB CU), so a pass
 * wider than RAD_CPU_TAIL_MAX_ROWS is not its to serve and its post refuses one. The mailbox's tile
 * is the tail card's: 256 rows, because the tail is also the prefill's throughput knob -- a 64-row
 * pass re-reads each layer's experts 32x more often per row than a 2048-row pass, and the pair
 * measured 849.6 tok/s of prefill against the single card's 1406.7 on a 3,570-token prompt -- a
 * ratio of 0.60, which is the tile. At 256 rows the pass amortises the same reads over 4x more rows
 * while the mailbox stays 21 MiB of merge plane and 1 MiB of pinned activation, and decode is
 * untouched (it is 1..16 rows either way). 256 rows and top_k 10 of them is 2,560 slots.
 *
 * The arch therefore asks which arm serves the pass and tests that arm's tile: a run with no tail
 * posts exactly the passes it posted before this file existed, and pays no call to find out.
 *
 * This is deliberately NOT in abi/rad_runtime.h: it is not ABI, it is a build-wide constant, and
 * every translation unit that includes the ABI would rebuild for a tuning number.
 */
#ifndef RAD_TAIL_TILE_H
#define RAD_TAIL_TILE_H

/* The CPU arm's own tile: one mailbox it can compute from LDS, and its job list's slot space. */
#define RAD_CPU_TAIL_MAX_ROWS   16
#define RAD_CPU_TAIL_MAX_SLOTS  256

/* The mailbox's tile: a pass the tail card computes, whatever the CPU arm can serve. Sized to
 * match the default 2048-token prefill chunk (up to top_k=10 -> 20,480 slots) so GPU tailing does
 * not chop prefill into narrow passes or disable the >1024-token prefill stager. */
#define RAD_TAIL_TILE_ROWS      2048
#define RAD_TAIL_TILE_SLOTS     20480

#endif /* RAD_TAIL_TILE_H */
