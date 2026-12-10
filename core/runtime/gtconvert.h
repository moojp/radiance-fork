/* gtconvert.h -- the host-side decode that turns an expert form the tail card has no row for into
 * the one it does: int8 codes with one bf16 scale a 128 columns, which is r2d_moe_gemm_q_i8's
 * operand. Once, per expert, at mirror time, in the tail's own staging buffer.
 *
 * ---- what this is ----------------------------------------------------------------------------
 *
 * The GPU tail serves exactly one expert form (docs/GPU-TAIL.md). A container whose routed experts
 * are something else -- a computed trellis, a codebook -- is dropped today, layer by layer. Some of
 * those forms can be *decoded* into the form the tail serves: the codes are already int8, or can be
 * put on int8's grid once with a bounded error, and the scales have the destination's own shape.
 * docs/GPU-TAIL-CONVERT.md measured that for the two forms this container holds and
 * scripts/gt-convert/ is the proof harness. This unit is the production half of that study: the
 * decode, its preconditions, and its error bound, as a table the tail drives.
 *
 * It is deliberately standalone. It includes no engine header, no gputail.h, and it logs nothing:
 * it answers with a name and a number, and the caller prints. That is what lets the proof harness
 * link it against nothing but abi/, and lets the tail's author include this from gputail.cpp
 * without either header knowing the other.
 *
 * ---- the five properties, and why each one is here --------------------------------------------
 *
 * (1) A TABLE, not an if-chain. `GtCodec` is one row a form: the planes it reads, the structure of
 *     its scales, the decode, and the error bound it was measured at -- all of them data. The
 *     alternative (an `if (trellis) ... else if (codebook) ...` in the middle of gt_open) is what
 *     makes this class of change expensive: the log cannot say what it accepted, the harness cannot
 *     enumerate what it should be checking, and adding a third codec means editing a function that
 *     already works. Here a new codec is a row plus its decode function, and every consumer --
 *     the tail's load line, the self-check, a future `rad-info --convert` -- reads the same table.
 *     Anything that only works for one container is a defect in this design: every assumption is a
 *     field of a row, is checked by `gt_convert_can` against the encoding alone, and is listed in
 *     "the assumptions, and where each one enters" below.
 *
 * (2) Decidable before allocation. `gt_convert_can` answers, from an encoding and a shape and
 *     nothing else, whether a projection can be mirrored -- so gt_open can rank and size the slab
 *     and then find out that 40% of it cannot be filled, rather than allocating 9 GiB, failing
 *     halfway, and leaving a half-built slab. It reads no plane pointer, allocates nothing, and its
 *     refusals are strings the caller can log verbatim.
 *
 * (3) Host-side, once an expert, no per-expert allocation. The staging buffer belongs to the
 *     caller: `gt_convert_expert_layout` says how big it must be and where each of the four parts
 *     goes, `gt_convert_scratch` says how much working set the decode needs, and `gt_convert_run`
 *     writes into exactly those bytes. It allocates nothing, copies nothing, and touches no device.
 *     A tail that decodes 1935 experts therefore makes one allocation, not 1935 -- and there is no
 *     vector, no string and no temporary in either decode's inner loop, because a per-expert
 *     malloc of 7.5 MiB would cost more than the decode it serves.
 *
 *     `GtConvStat::ns` is the run's own wall time, and `gt_convert_tally_line` prints the rate that
 *     was actually reached, per form. A study's number is an average over a machine; the tail needs
 *     the number its own load got, in the line it already logs.
 *
 * (4) Refuse by name. The dtype string `i8a8h` names a trellis expert, a codebook expert and a
 *     plain int8 one alike -- the container spells its routed experts' codes `i8` in all three
 *     cases, because that is what the *declaration* says the layer computes in. So the dtype cannot
 *     be trusted to tell them apart, and a form read as plain int8 is not an error the arithmetic
 *     will notice: it is 3 MiB of codes indexed as if they were bytes, at full speed, into garbage
 *     logits. This unit's refusal is the last line of defence, and it is why `gt_convert_can` has
 *     three answers and not two: GT_CONV_FORM (one row decodes it), GT_CONV_NATIVE (already the
 *     destination image, nothing to do), GT_CONV_NONE (no decode -- the caller must not read these
 *     bytes as int8 unless its own admission test says so). A form with no row produces
 *
 *         form %s: no decode into int8
 *
 *     and a form with a row whose planes are not what that row reads produces the plane, the role
 *     and what the decode expected instead. The tail logs the string it is given; it does not
 *     compose its own sentence, so the two can never disagree.
 *
 * (5) Self-check stays runnable. `scripts/gt-convert/` is the study that produced these numbers. It
 *     still runs, and it now also drives *this* unit over N experts of each form: it asserts that
 *     the module's int8 image is bit-identical to the study's own reconstruction, and that the
 *     product's relative L2 stays inside `GtCodec::bound` -- the table's number, not a copy of it
 *     in the test. A module whose only evidence is the study that produced it is not verified; if
 *     the error moves, the harness fails and says by how much.
 *
 * ---- the contract the caller must honour (the one thing that can go wrong silently) ------------
 *
 * The staging buffer is reused per expert and the copies are asynchronous.
 *
 *     decode expert N into the staging buffer
 *     rad_memcpy_async(slot + off[k], staging + off[k], bytes[k], stream)   for k = 0..3
 *     decode expert N+1 into the SAME staging buffer      <-- the race
 *
 * `rad_memcpy_async` on the tail's stream has not necessarily read the buffer when it returns, so
 * the next expert's decode overwrites bytes the device may still be reading. That is not a
 * correctness bug the card reports: it is a later layer's experts being wrong, at a rate that
 * depends on PCIe timing. Two ways to be right, and the price of each is in docs/GPU-TAIL-CONVERT.md:
 * synchronise the stream once an expert (a 4.76 MiB copy at the link's rate is ~2% of the decode,
 * so this is the cheap answer), or give the ring K > 1 staging buffers and synchronise every K. Do
 * one of them; there is no third option in which one buffer and no synchronisation is safe.
 *
 * Two lesser rules, both of which the API makes hard to break and neither of which is a race:
 *
 *   - the destination is not one contiguous blob. A slot's parts are 256-byte aligned
 *     (gputail.cpp's `align`), so `gt_convert_expert_layout`'s offsets are *packed* while the
 *     slot's are aligned; copy the four parts separately (`bytes[k]` each), or the scale planes
 *     land in the middle of the codes. In this model the packs happen to coincide, which is exactly
 *     why a single flat copy would look right here and break on the next container;
 *   - `codes` then `scales`, in that order, per projection -- the order `r2d_moe_gemm_q_i8` reads
 *     them and the order `gt_parts` sizes them in. The scale plane is bf16 *bit patterns*
 *     (`uint16_t`), never f32 values: a caller that writes f32 scales and a kernel that reads bf16
 *     get the right numbers divided by 65536, which is a plausible-looking logits bug.
 *
 * ---- the assumptions, and where each one enters -----------------------------------------------
 *
 * Every one of these is a field of a row, or a check in `gt_convert_can`, or a line of a decode.
 * None of them is implicit, and a form that violates one is refused by name rather than decoded.
 *
 *   A1  the destination's group is 128 (kGtGroup). It is r2d_moe_gemm_q_i8's own `group`, and this
 *       module cannot choose it. Enters: `gt_convert_expert_layout` (the scale plane's width) and
 *       every check of `cols % 128`. A form whose natural scale group is wider than 128 is not
 *       convertible; one narrower is, by folding it -- that is exactly the codebook's case.
 *   A2  the decode writes the *stored* basis, never the logical one. A `fwhtN` weight is stored
 *       rotated and the destination kernel's activation is rotated the same way, so undoing the
 *       transform here would produce a weight that computes the identity's product: everything
 *       finite, everything wrong. Enters: each row's `transforms[]` (the transform strings the row
 *       carries) and the fact that NO row calls rad_enc_fwht's inverse. Do not "fix" this.
 *   A3  the form's codes are a packed unsigned integer of the row's own width
 *       (rad_dtype_packed_int, unsigned), read bit-exactly as the format defines them. Enters:
 *       `GT_DT_PACKED_UINT` in the plane table, and `bits = rad_dtype_bits(...)` in each decode.
 *   A4  a trellis's state machine is the format's (abi/rad_quant.h, lq_grid.h): state_r =
 *       (state_{r-1} << bits | code_r) mod 2^L, one state a column, and each run of `run` rows is
 *       tail-biting with a seam of ceil(L / bits) codes. `L` enters from the table's extent and
 *       `run` from its block, so a trellis of another order is the same row. A run shorter than its
 *       own seam cannot be decoded and is refused.
 *   A5  a trellis's `trellis` plane is the values, as i8. Its `trellis.mad` pair is NOT read: the
 *       table is the ground truth for the bytes the kernel reads, and A/B are the container's
 *       provenance for having generated it (the harness checks them, run by run). Enters: the row's
 *       `ignore[]` list, which `can` prints when it declines to read a plane.
 *   A6  a codebook's `table` is a scalar codebook (one f32 a code) and its codes index it directly.
 *       A *vector* codebook (`grid`) is a different form and a different row; refused by name.
 *   A7  a codebook's extra scale level (`scale.1`) is one value for the whole tensor. Enters: the
 *       row's block rule for that plane; a per-block second level would need its own row.
 *   A8  the codebook re-quantisation's rounding is round-half-away-from-zero
 *       (`std::round`), S = bf16(amax / 127), and codes clamp to +-127 rather than +-128. That is
 *       the study's grid and its numbers are stated against it; a different rounding moves the
 *       bytes without moving the bound. Enters: `decode_codebook`, and the `saturations` counter,
 *       which exists because a bf16 scale rounded *below* amax/127 can put amax on code 128.
 *   A9  an all-zero block gets S = 1.0f, which decodes to zeros either way. Enters: decode.
 *   A10 the tail's own semantics -- `parts` stacked gate_up rows, the parity classes, the expert's
 *       four parts in gu/gus/dn/dns order -- are the caller's, and this module only sizes and fills
 *       them. `gt_convert_expert_layout` takes `parts` rather than assuming 2.
 *   A11 nothing in either decode is an `a * b + c`, so no compiler can contract one: the bits do not
 *       depend on -ffp-contract, which matters because the tree's C++ build leaves it at GCC's
 *       default `fast` while the harness's documented line turns it off. Verified, not assumed:
 *       both builds produce the same bytes and the same numbers.
 *
 * ---- the measured cost ------------------------------------------------------------------------
 *
 * docs/GPU-TAIL-CONVERT.md carries the numbers this module was built to, and the section it now
 * carries in place of an estimate is this module's own, measured on a real container: the decode's
 * rate per form, and what the whole 9 GiB slab's worth (1935 experts at 4.76 MiB) costs to convert.
 * The tail prints the same numbers from `gt_convert_tally_line` on the load it actually performs.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "rad_encoding.h"

namespace rad {

/* ================================================================== the destination */
/* The one thing about the destination this module is not free to choose: r2d_moe_gemm_q_i8's
 * `group`, one bf16 scale per 128 columns of an int8 plane. Named here because every size, every
 * check and both decodes are stated against it (A1). */
enum : int32_t {
    kGtGroup    = 128,
    kGtCodecMax = 8,    /* rows the table holds; the tally's per-form arrays are this wide */
    kGtPlaneMax = 6     /* planes a row may require */
};

/* "don't care", in a plane requirement's block. (0 is a *value*: a block extent of 0 means the
 * whole extent in abi/rad_encoding.h, which is how a per-row or per-tensor plane is spelled.) */
enum : int64_t { kGtAny = -1 };

/* ================================================================== what a form is */
/* One plane a row reads. Everything here is a statement about the *encoding*, so `gt_convert_can`
 * can check it before a byte of data is read. */
enum GtDtClass {
    GT_DT_EXACT = 0,     /* dtypes[] holds exactly the dtypes the decode reads */
    GT_DT_PACKED_UINT,   /* any unsigned packed integer: the code width comes from the dtype (A3) */
    GT_DT_FLOAT          /* a float scale: f32, f16, bf16, fp8_e4m3, fp8_e5m2, e8m0 */
};

/* How a plane's block is checked -- the difference between "one scale a row" (an exact block) and
 * "one scale a group of the form's own width" (a rule), which is the codebook's shape and the
 * reason a constant would not do. */
enum GtBlockRule {
    GT_BLK_ANY = 0,      /* a TABLE plane, or a per-tensor scalar: not read as a block */
    GT_BLK_EXACT,        /* block[] must match exactly */
    GT_BLK_GROUP         /* block[0] == 1, block[1] > 0, and block[1] divides kGtGroup */
};

struct GtPlaneReq {
    const char*  role;          /* the role string in the encoding */
    uint32_t     kind;          /* RAD_PLANE_TILED | RAD_PLANE_TABLE */
    GtDtClass    cls;
    uint32_t     dtypes[2];     /* GT_DT_EXACT only; unused entries are 0 */
    GtBlockRule rule;
    int64_t      block[2];      /* GT_BLK_EXACT only */
    const char*  reads;         /* how the decode reads it, quoted by a refusal */
};

/* The structure of a form's scales. The destination is always one bf16 a (row, 128); these are the
 * two shapes a form's own scales can have and still land on it. A third is a new row. */
enum GtScaleStruct {
    /* one f32 a row times one f32 a 128-column block. That product IS the destination's grid, so
     * the decode moves no code at all and rounds one number to bf16. */
    GT_SS_ROW_X_BLOCK = 0,
    /* one stored scale a (row, G of K) with G dividing kGtGroup, times one f32 for the tensor:
     * two of the form's groups share one destination scale, so the value must be re-quantised. */
    GT_SS_GROUP_X_FIXED = 1
};

/* What a conversion costs in accuracy -- measured, not asserted, and carried as data so the tail's
 * load line can say what it accepted and the harness can assert against the same number. */
struct GtBound {
    bool   codes_move;      /* true: the stored codes ARE the int8 codes (a decode, exact but for
                             * the scale plane's rounding); false: a re-quantisation, bounded */
    double rel_l2_mean;     /* the product's, mean over draws, on the container it was measured */
    double rel_l2_worst;    /* the worst draw: the number a self-check asserts against */
    double weight_rel_l2;   /* the weight's own; 0 when codes_move */
    const char* what;       /* the sentence the load line prints: what the error IS */
};

struct GtCodec;
struct GtConvIn;
struct GtConvOut;
struct GtConvStat;

/* The working set a decode needs beyond its output, from the shape alone. 0 when it needs none. */
typedef int64_t (*GtScratchFn)(int64_t rows, int64_t cols);
/* The form's own geometry checks -- everything a shape can be wrong about that is specific to this
 * form (a trellis's run against its seam, a codebook's level count against its code width). */
typedef bool (*GtCheckFn)(const GtCodec* row, const RadEncoding* enc, int64_t rows, int64_t cols,
                          std::string* why);
/* The decode itself. `audit` also measures the form's own rounding error into st->max_rel_err,
 * which costs a little and is for the harness rather than the load. */
typedef int (*GtDecodeFn)(const GtCodec* row, const GtConvIn* in, const GtConvOut* out, bool audit,
                          GtConvStat* st);

/* One row: a form, the planes it reads, its scale structure, its bound, its decode. */
struct GtCodec {
    const char*   form;             /* "trellis", "codebook": the name a refusal and the log use */
    const char*   scheme;           /* the encoding scheme this row recognises */
    const char*   transforms[3];    /* the `transform` strings the row carries; "" is none (A2) */
    const char*   ignores[3];       /* roles the row proves it need not read (A5) */
    int           n_planes;
    GtPlaneReq    plane[kGtPlaneMax];
    GtScaleStruct scales;
    GtBound       bound;
    GtCheckFn     check;
    GtScratchFn   scratch;
    GtDecodeFn    decode;
};

/* The table, in a fixed order, for a log that wants to enumerate what this build can do and for the
 * self-check that asserts every row's bound. `*n` is how many rows are live. */
const GtCodec* const* gt_convert_codecs(int* n);

/* ================================================================== 1. decidable, no data */
enum GtConvVerdict {
    /* already the destination image: int8 codes one a value and one bf16 scale a 128 columns,
     * nothing else. Advisory -- the tail's own admission test stays authoritative for its native
     * path -- but stated so "no decode" is never confused with "nothing to do". */
    GT_CONV_NATIVE = 0,
    /* one row decodes it: *row is the row, and its bound is what the caller may rely on. */
    GT_CONV_FORM   = 1,
    /* no decode into int8. `why` carries the sentence to log, always of the form
     * "form %s: no decode into int8" or "form %s: plane %s is ...". NEVER read these bytes as
     * plain int8 on the strength of the dtype alone (property 4). */
    GT_CONV_NONE   = 2
};

GtConvVerdict gt_convert_can(const RadEncoding* enc, int64_t rows, int64_t cols,
                             const GtCodec** row, std::string* why);

/* ================================================================== 2. the sizes, no data */
/* Where the four parts of one converted expert go inside the caller's staging buffer, in the
 * tail's own order (gu, gus, dn, dns), plus the working set the decode needs beyond them.
 *
 * Packed -- no alignment between the parts, because the decode writes them contiguously and the
 * slot's own alignment is the caller's business (see "the contract"). `scratch` is the worst case
 * over the table's rows for this geometry (the trellis keeps one u32 a column and the codebook
 * keeps nothing), so one buffer serves whichever form arrives. */
struct GtConvExpertLayout {
    int64_t off[4];
    int64_t bytes[4];
    int64_t total;
    int64_t scratch;
};
/* `parts` is gate_up's stacked parts from the declaration (2 for a silu gate, A10). All-zero on a
 * geometry that cannot be laid out (a non-positive or non-multiple-of-128 width), so a bad call is
 * a zero buffer rather than a wrong one. */
GtConvExpertLayout gt_convert_expert_layout(int64_t n_embd, int64_t fc, int64_t parts);

/* One projection's working set, from its row and its shape. 0 when the row needs none. */
int64_t gt_convert_scratch(const GtCodec* row, int64_t rows, int64_t cols);

/* One projection's image, for a caller that wants the two parts' sizes without the expert's
 * layout -- the harness checks a projection at a time. */
void gt_convert_projection_bytes(int64_t rows, int64_t cols, int64_t* codes, int64_t* scales);

/* ================================================================== 3. the decode */
struct GtConvIn {
    const RadEncoding* enc = nullptr;   /* the declaration's encoding, as `can` was given it */
    int64_t            rows = 0, cols = 0;
    const void* const* plane = nullptr; /* enc->n_planes plane starts, in encoding order */
};

struct GtConvOut {
    int8_t*   codes  = nullptr;         /* rows * cols bytes, exactly */
    uint16_t* scales = nullptr;         /* rows * (cols / kGtGroup) bf16 bit patterns, exactly */
    void*     scratch = nullptr;        /* >= gt_convert_scratch(row, rows, cols) */
};

struct GtConvStat {
    int64_t values = 0, scales = 0;     /* written */
    int64_t read_bytes = 0;             /* the planes this decode read (the container's bytes) */
    int64_t out_bytes = 0;              /* values + scales * 2 */
    int64_t ns = 0;                     /* the run's own wall time: the rate in the real path */
    int64_t saturations = 0;            /* codes the +-127 clamp caught (expected for A8, never
                                         * for a decode that moves its codes) */
    int     max_abs_code = 0;           /* the largest magnitude the decode could write (a decode:
                                         * its table's) or did write (a re-quantisation's) */
    double  max_rel_err = 0.0;          /* `audit`: the form's own rounding, in the denominator
                                         * `bound.what` names */
};

/* Decode one projection into the caller's bytes. `in->enc` must be the encoding `can` was asked
 * about; the plane pointers are not checked for length here -- the container validated them. */
int gt_convert_run(const GtCodec* row, const GtConvIn* in, const GtConvOut* out, bool audit,
                   GtConvStat* st, std::string* why);

/* ================================================================== 4. what it achieved */
/* Accumulated over a whole mirror, so the load line reports the rate that was reached rather than
 * the study's. Add one expert (or one projection, twice) a time. */
struct GtConvertTally {
    uint64_t experts = 0;               /* gt_convert_tally_expert, once an expert */
    uint64_t projections = 0;
    uint64_t refused = 0;               /* can() said GT_CONV_NONE */
    uint64_t values = 0, scales = 0;
    uint64_t read_bytes = 0, out_bytes = 0;
    uint64_t ns = 0;
    uint64_t saturations = 0;
    int      max_abs_code = 0;
    double   max_rel_err = 0.0;
    /* per row of the table: the same fields, so one line can name the forms it took. Counted in
     * projections, not experts, because a layer may take two forms (this container's layer 48 is a
     * codebook in both slots) and a per-form expert count would then have to mean nothing. */
    uint64_t form_projections[kGtCodecMax] = {};
    uint64_t form_values[kGtCodecMax] = {};
    uint64_t form_ns[kGtCodecMax] = {};
};
void gt_convert_tally_add(GtConvertTally* t, const GtCodec* row, const GtConvStat& st);
void gt_convert_tally_expert(GtConvertTally* t);
void gt_convert_tally_refused(GtConvertTally* t);
/* "1935 experts (3870 projections) in 20.86 s: 5.68 Gvalues/s, 9.00 GiB written from 4.60 GiB read,
 *  trellis 1938 proj at 5.7 ms (5.7 Gvalues/s), codebook 1932 proj at 9.3 ms (2.4 Gvalues/s)" */
std::string gt_convert_tally_line(const GtConvertTally* t);

/* A byte count with the tree's units, for the line above. Here rather than in the caller so the
 * module stays includable from a unit with no util/log.h. */
std::string gt_convert_bytes(int64_t n);

}  /* namespace rad */
