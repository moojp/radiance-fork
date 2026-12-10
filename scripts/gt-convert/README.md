# gt-convert: can the two exotic expert forms be converted to int8 IQ8R at mirror time?

`models/qwen3.8-next-flash-iqr-v4.rad`'s routed experts are two forms gfx1031 has no row for: the
`gate_up` is a **computed trellis** (`tcq_code=mad`, 2^16 states, 4-bit codes, runs of 128 rows, one
f32 scale a row times one f32 a 128-column block) and the `down` is the **w4nl codebook** (u4 codes,
a 16-level f32 table, an E4M3 scale per row and 64 of K under one fixed f32 of 2^-13). Both are
declared `i8a8h`, and both are told apart from plain int8 only by their layout hooks.

This directory answers one question with evidence rather than argument: **can each of them be
converted, once, at mirror time, into the plain rotated int8 form `r2d_moe_gemm_q_i8` already
serves — so the tail card needs no new kernel at all?**

It is plain host C++: no HIP, no device, no build system, and it never writes anything. It reads one
real expert out of the container with the tree's own reader (`core/format/radfile.*`), reconstructs
each projection both ways, computes the same product against the same fixed random activation twice,
and reports the difference.

**It is also the self-check of `core/runtime/gtconvert.{h,cpp}`** — the production unit this study
became. Section 6 of a run drives `gt_convert_run` over N experts of each form and asserts, per
projection, that the module's int8 image (codes *and* bf16 bit patterns) is bit-identical to this
program's own reconstruction and that the product's relative L2 is inside the row's own
`GtCodec::bound`; section 7 asserts the refusals by name. A module whose only evidence is the study
that produced it is not verified, and if the error moves this program exits non-zero and says by how
much.

## Build and run

```sh
g++ -std=gnu++20 -O2 -fopenmp -ffp-contract=off -I core -I abi -I libquant -I build/rad_include \
    scripts/gt-convert/gt-convert.cpp core/runtime/gtconvert.cpp \
    core/format/radfile.cpp libquant/lq_grid.cpp -o /tmp/gt-convert

/tmp/gt-convert ../models/qwen3.8-next-flash-iqr-v4.rad --layer 0 --expert 0 --draws 8
```

`--layer`, `--expert`, `--draws` (activation draws), `--slab GIB` (the capacity budget, 9 by default),
`--experts 0,7,300` (the experts section 6 drives the module over — the sweep's own picks) and
`--threads N` (section 6's parallel pass: the same item set decoded once single-threaded and then
across N threads, which is where the slab's thread count comes from). One expert takes about 60 ms
plus 1.4 ms a draw.

`lq_grid.cpp` is in the build for one reason: its `grid_tcq_decode` is the tree's own host decoder of
the trellis, and the program checks its own walk of the same state machine against it, run by run, on
every layer it is pointed at. That check is `max diff 0.000e+00`, not "close".

## What it establishes

**Form A, the computed trellis (`gate_up`), is a decode, not a re-quantisation.**

* The `trellis` plane is `i8{65536x1}`: the value of a state is an integer between −117 and +120 in
  this container (238 distinct values, out of int8's −128..127), and `trellis.mad`'s
  `A=0x00B5297B B=0x2545F491` regenerates that table byte for byte.
* The scale is one f32 a row **times** one f32 a 128-column block, i.e. exactly one f32 per
  (row, 128 of K) — the same shape as the bf16 scale `r2d_moe_gemm_q_i8` already folds.
* So the conversion moves **no code at all** (verified: the products are the same bits when the
  scale is left in f32), and the single rounding left is that per-(row, 128) scale going to bf16:
  `|dS/S|` mean 1.6e-3, max 3.7e-3, against bf16's unit roundoff 2^-8 = 3.9e-3.
* On the product: **rel L2 1.73e-3 .. 2.13e-3** over nine layers and three experts. For comparison,
  rounding the *true* product to bf16 — which the tail's output plane does to every row whatever
  computed it — is 1.65e-3. The conversion costs one bf16 rounding.

**Form B, the w4nl codebook (`down`), cannot be exact — and that is provable, not measured.**

* The table is `±{1.125, 3.25, 5.5, 8, 11, 14, 18, 22}`, i.e. eighths `±{9,26,44,64,88,112,144,176}`.
  Their gcd is 1 and the largest is 176: any single factor that puts the smallest magnitude on the
  int8 code 1 must put the largest on 19.6, and int8 stops at 127. No int8 grid can hold even one
  64-group of these values. (This also rules out the "one per-expert scale" hope: the factor cancels
  out of the argument.)
* The int8 form is therefore a **re-quantisation**: per (row, 128 of K), `S = bf16(amax/127)`,
  `code = rint(w/S)`. Its error is the uniform grid's: at most 0.5/127 = 3.9e-3 of the block's amax,
  weight rel L2 6.6e-3, **product rel L2 6.60e-3 .. 7.05e-3**.
* The consequence of `group` being fixed at 128 for the int8 row — two 64-groups sharing one scale —
  is negligible: 1.04-1.05x the error of a group of 64. The 8-bit grid is 6.1x finer than the
  codebook's own smallest level gap, so the re-quantisation is well inside the noise of the form it
  replaces (that form's own held-out output error is 0.0943, `docs/MOE-W4.md`).
**For scale, the row being written in parallel does better, and it is worth saying why.**
`libr2d/r2d_w4nl.h` reads the same table as a *fitted* int8 level set — `6 17 29 42 58 74 95 116`
times `0.18965`, which reproduces the sixteen levels to within 0.16% of amax — and keeps the
container's own per-64 E4M3 scale. Its loss is 2.4e-3 on the weight, 2.7x less than this
conversion's 6.6e-3, and it costs no bytes. The conversion cannot do that: `r2d_moe_gemm_q_i8`'s
`group` is fixed at 128, so two 64-groups have to share one scale, and with one scale a *fitted*
level set can no longer be exact for both — a free 8-bit grid is what is left.

* Layer 48 is the case that must not be assumed away: its `gate_up` is a codebook too, and it takes
  the same treatment (6.58e-3 .. 7.16e-3).

**The module reproduces all of it, bit for bit.** `core/runtime/gtconvert.cpp` decodes an expert's two
projections into the int8 IQ8R image the tail card reads, and section 6 of every run asserts that image
byte-identical to this program's own reconstruction on every projection of nine layers x three experts
(codes and bf16 scales), with the sweep below reproducing line for line. The measured pass:

| | a projection | the module's rate |
|---|---|---|
| trellis, `gate_up` [1280, 2560] | 3.2 ms | 1.01 Gvalues/s |
| codebook, `down` [2560, 640] | 7.3 ms | 0.22 Gvalues/s |
| one expert of this model | 10.5 ms | 0.47 Gvalues/s |

so a 9 GiB slab's 1935 converted experts cost **about 20 s on one core, or about 2.5 s across sixteen
logical threads** (measured 8.1-8.8x), reading 4.60 GiB of container planes and writing 9.00 GiB of
image. `results-slab.txt` has the commands, the thread scaling and what the numbers do and do not
include.

**The price is capacity, and it is 2x.**

| | one expert | a 9 GiB slab | a layer of 512 experts |
|---|---|---|---|
| as the container stores it | 2.44 MiB | 3774 experts | 78.6 |
| converted to int8 IQ8R | 4.76 MiB | 1935 experts | 40.3 |
| — of which `gate_up` codes+scales | 3.12 MiB + 50 KiB | | |
| — of which `down` codes+scales | 1.56 MiB + 25 KiB | | |
| convert `gate_up` only (still needs a `down` kernel) | 3.98 MiB | 2315 | 48.2 |
| convert `down` only (still needs a `gate_up` kernel) | 3.22 MiB | 2864 | 59.7 |

The converted slot is `4,992,000` bytes, which is **exactly** what `gputail.cpp`'s own fallback
`gt_parts(2560, 640)` already computes — the tail's slot layout does not change at all.

**The pass is one pass, at load.** 4.60 GiB read (the container's planes), 9.00 GiB written (the
slab's image), 10.8 ms of decode a converted expert on one core (600-740 Mvalues/s for the trellis, 255
Mvalues/s for the codebook's amax-then-quantise), i.e. ~21 s on one core or ~2 s on sixteen for the
whole slab. `gt_open` already fills the slab exactly once and never touches it again, so that is
where it goes: the four `rad_memcpy_async` calls that copy an expert's parts become one decode into a
staging buffer and four copies of its result.

## Files

| file | what it is |
|---|---|
| `gt-convert.cpp` | the program: one expert, both forms, both ways, one product, twice, and the module's own self-check |
| `results-layer0.txt` | a full run on layer 0 (trellis `gate_up`, codebook `down`), module section included |
| `results-layer48.txt` | a full run on layer 48 (codebook in both slots — nothing assumes the pairs) |
| `results-sweep.txt` | the rel L2 of nine layers x three experts, the stability of the numbers |
| `results-slab.txt` | what the module's pass costs: per form, per expert, the whole 9 GiB slab, and the thread scaling |

The module proper is `core/runtime/gtconvert.h` (the API, the table and the argument for both) and
`core/runtime/gtconvert.cpp` (the two decodes). `docs/GPU-TAIL-CONVERT.md` section 5 is the record.
