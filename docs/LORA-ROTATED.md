# Runtime LoRA on a rotated int8 trunk

A rotated int8 or IQR container (IQ8R, IQR-V4, W8A8 `fwht128` recipes) stores most trunk linears
as int8 codes, or narrower codes that decode to int8, in the 128-wide Hadamard domain, and multiplies
them by `gemm_nt_q` at `i8a8h` (or `w4a8i8_asym` for a rotated asymmetric U4 weight) against int8
codes of the activation rotated the same way. A runtime PEFT adapter (`lora:` in YAML or `POST
/v1/load_lora_adapter`, docs/GUIDE.md) binds to those GEMMs directly, on text models and generators
alike, with no copy of the weight and no extra kernel library.

## 1. Why the adapter is exact in the rotated basis

The GEMM's input is the int8 codes of `H128(x)` with one f32 scale per code group, row-major: what
`had_quant_act_i8g` writes, or what a fused `_had_quant_i8g` producer (a norm, a gated activation)
writes. `H` is the unnormalised 128-point Walsh-Hadamard matrix, and a group of 256 is two
128-wide rotations under one scale. The adapter's shrink reads those same codes and scales. Its
`A` is rotated into their basis when the slot is packed: each 128-column block of a row of `A` goes
through the same transform and is divided by 128 (`pack_fwht128_row`, `core/lora/lora.cpp`).
Since `H . H = 128 I`,

    (A H / 128) . (H x) = A x

so `lora_shrink` returns `A . x` with no rotation at run time, and `lora_expand` adds
`scale . B . t` to the GEMM's own output, before a row-parallel GEMM's all-reduce, as for any other
site. What it costs is the activation's int8 rounding, which the base GEMM already pays.

## 2. What is a site, and what is refused

`accepts_fwht128_input()` (`core/lora/lora.cpp`) decides from the op and the weight alone:

- `gemm_nt_q` at `i8a8h` over an `fwht128` int8, `trellis` or `affine` weight at a scale group of
  128 or 256;
- `gemm_nt_q` at `w4a8i8_asym` over an `fwht128` affine U4 weight with an f16 scale and a u8/u4
  zero per 128.

`lora_declare` then requires the GEMM's read set to be a full row of int8 codes and one f32 scale
per group. Refused at startup, each by its reason:

- the int8 GEMMs that read `quant_act_i8`'s codes in the WMMA's step order (`w4a8`, `w8a8`,
  `w2a8`);
- a GEMM over rotated parts (`pb1`/`pb2`) or a widened input (K beyond the weight's columns);
- `gemm_nt_q_bias` and every transform other than `fwht128`;
- a weight slice whose first column is not on a 128-column block: a row-parallel weight whose
  per-rank width is not a multiple of 128, an uneven column span, or a column slice of a
  checkpoint tensor (`RAD_MAP_COLS`) starting inside a block. A generator drops such a site and
  serves its module from the base; a text model stops.

A kernel library serves the pair if its `lora_shrink` takes `i8` activations with their f32 scale
stream. A library that does not leaves the op unresolved, and declare refuses it; nothing computes
in the wrong basis.

A plain fp GEMM (`gemm_nt`, `gemm_nt_bias` without `act`) over a transform-basis weight is also a
site: it is fed plain activations, provided the kernel library presents the planes in the plain
basis at load (a kernel with no such layout hook is refused at declare by its own layout). A
`prefetch` neither carries nor invalidates an adapter: it only stages the planes.

## 3. Addressing

A runtime adapter is selected by the model name, `"<base>:<adapter>"` (the per-request `loras`
field is image/video only; chat routes by `model`). Strength is fixed per card at load -- not
settable per request in this build. A single resident container serves both the base and the
adapted card. Loaded adapters are children in the fleet view too -- `/admin/fleet` (and so the
built-in dashboard) lists each as id `base:adapter` with `parent` set and no bytes of its own;
an adapter is not a model one parks or unloads, the parent carries it.

With an adapter loaded, a fused op that reads a targeted weight other than through a plain GEMM
(`gemm_nt_q_multi` over q|k|v, the gated folds) is declined and its GEMMs run unfused, base requests
included.

## 4. Cost and verification

Two small ops per targeted GEMM and the slot pools (`max-loras` x `max-lora-rank`). The tests:

- `tests/lora_ops_test.cpp`: libref's quantiser, libref's and libavx's shrink over the rotated
  codes at group 128 and 256, two slots and base rows, held to the double-precision `A x` within
  half a code.
- `tests/lora_test.cpp`: sites and refusals on a text model's program, including the alignment
  rules at one, two and three ranks.
- `tests/engine_e2e_test.cpp`: a tiny LLaMA in a rotated int8 container, on the host backend at
  one rank, with a runtime adapter on all seven projections scores as the same container converted
  from the merged checkpoint; base rows, mixed base/adapter steps and side-by-side decode are
  exact.

## 5. The bf16 detour on qwen4exp / qwen35

Before this, the core refused a text model's adapter on a rotated GEMM (the gate was generators
only). On qwen4exp / qwen35 the residual-writing projections (`attn_output`, `ssm_out`,
`ffn_down_shexp`) still take a detour when an adapter targets them (#475, #479): a plain bf16
`gemm_nt` over a view of the weight's planes, which a kernel library (`plugin/lora_plain`, removed
from the tree in 2.5.0) decodes to plain bf16 at load. Without that plugin those modules cannot
carry an adapter, and the startup fails (#587). The rotated int8 GEMM above can carry them
instead.
