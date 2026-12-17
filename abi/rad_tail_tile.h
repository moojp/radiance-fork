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
 * is the tail card's: 2048 rows (matching the default prefill chunk, up to top_k=10 -> 20,480
 * slots) so GPU tailing does not chop prefill into narrow passes or disable the >1024-token prefill
 * stager, while decode stays 1..16 rows either way.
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
