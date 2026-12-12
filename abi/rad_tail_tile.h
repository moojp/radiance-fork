/* -*- mode: c++ -*-
 * The mailbox's tile: the widest pass rad_cpu_tail_post accepts, in rows and in rows * top_k.
 *
 * ONE DEFINITION, TWO READERS, and that is the point. The arch decides whether a routed layer posts
 * a mailbox at all (arch/common/rad_block_moe_q.h), the post decides whether what it is handed fits
 * (core/runtime/cputail_post), and the stager decides whether to skip its experts' reads
 * (core/place/stager.cpp). While the arch tested its own literals (`rows <= 16 && rows * k <= 256`)
 * and the post took what its buffers held, every prefill pass was refused at the arch -- the
 * engine's narrowest prefill tile is 64 rows, because a chunk must end on a linear-state boundary --
 * so a resident pair read its experts from the pool instead of computing them on the tail card, and
 * paid 18.4 s of ttft where 1.3 s was enough. The tile is therefore a number the arch can name.
 *
 * The tile is also a THROUGHPUT knob, and 64 rows (the floor a prefill chunk needs) is not a good
 * one: a 64-row pass re-reads each layer's experts 32x more often per row than a 2048-row pass, and
 * the pair measured 849.6 tok/s of prefill against the single card's 1406.7 on a 3,570-token prompt
 * -- a ratio of 0.60, which is the tile. At 256 rows the pass amortises the same reads over 4x more
 * rows while the mailbox stays 21 MiB of merge plane and 1 MiB of pinned activation, and decode is
 * untouched (it is 1..16 rows either way). 256 rows and top_k 10 of them is 2,560 slots.
 *
 * This is deliberately NOT in abi/rad_runtime.h: it is not ABI, it is a build-wide constant, and
 * every translation unit that includes the ABI would rebuild for a tuning number.
 */
#ifndef RAD_TAIL_TILE_H
#define RAD_TAIL_TILE_H

#define RAD_CPU_TAIL_MAX_ROWS   256
#define RAD_CPU_TAIL_MAX_SLOTS  2560

#endif /* RAD_TAIL_TILE_H */
