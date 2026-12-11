/* d1set -- LiquidAI's d1 decision models over the LFM3 trunk (d1-2B), bf16 activations over bf16
 * or int8 (IQ8R) linears, one rank, served on /v1/systemone (core/server/adapters/d1set.cpp).
 *
 * The trunk is lfm3_bf16's (arch/lfm2_bf16/lfm_body.h at LFM_VER 3) with LFM_D1 set: the program
 * declares a pooled output, so the engine reads every prompt whole in one step; the full-attention
 * layers read d1's `set` attention (each state over its row, each question over the state and
 * itself) through attn_cross over gathered keys, while the sliding-window and convolution layers
 * stay causal over the packed row as the release reads them; and the answer slots are read into
 * the pooled row (abi/rad_d1set.h).
 *
 * The checkpoint's text weights are LFM3's under `model.` (rad-convert of the language model of
 * LiquidAI/d1-2B; its vision tower is not served).
 */
#define LFM_VER 3
#define LFM_D1  1
#define LFM_NS  d1set
#include "../lfm2_bf16/lfm_body.h"
#undef LFM_VER
#undef LFM_D1
#undef LFM_NS
