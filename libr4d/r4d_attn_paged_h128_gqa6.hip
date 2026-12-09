// R4D attention at six queries per KV head, head_dim 128: Laguna S 2.1's 12 global layers
// (48 query heads over 8 KV heads). The gqa-16 unit's wrapper at another ratio.
//
//   decode verify width   64 / gqa = 10 query rows (the block of 8 fits)
//   prefill block width   384 / gqa = 64 query positions
//
// No head_dim 256 leg: nothing in scope is gqa 6 at 256.
#define R4D_ATTN_GQA  6
#define G8_MAX_DECODE_ROWS 64
#define R4D_ATTN_H128 1
#define R4D_ATTN_H256 0

#include "r4d_attn_paged_gqa8.hip"
