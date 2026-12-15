/* r4d_ds41_walk_shapes.inc -- operand descriptions of dspark_walk_step (the DSpark walk); included at the end of
 * r4d_shapes.cpp for its helpers (opd, opd_idx, R4D_PICK, pi).
 *
 * In schema order: logits [M * steps, N] f32, anchor (ids < n_vocab at anchor_stride), prev [M, 4 * world]
 * (the previous step's gathered key slots: a u64 key and 8 bytes of padding each), pred / succ [n_vocab, rank] bf16, keys [M, 4] (this
 * step's key slot a sequence, its u64 max-ed into), tokens [M, steps] i32. Random keys are legal input:
 * a key decodes to some id, and an id outside [0, n_vocab) contributes zeros. */
extern "C" int r4d_shape_dspark_walk_step(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), steps = pi(p, n_p, "steps"), R = pi(p, n_p, "rank");
    const int64_t V = pi(p, n_p, "n_vocab"), N = pi(p, n_p, "N"), voff = pi(p, n_p, "vocab_off", 0);
    const int64_t world = pi(p, n_p, "world"), astr = pi(p, n_p, "anchor_stride", 1);
    const int64_t succ_sharded = pi(p, n_p, "succ_sharded", 0);
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V || world <= 0 || astr < 1)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),           /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, 0, V),              /* anchor */
        opd((uint32_t)RAD_F32, M, 4 * world),           /* prev, gathered key slots */
        opd((uint32_t)RAD_BF16, V, R),                  /* pred */
        opd((uint32_t)RAD_BF16, succ_sharded ? N : V, R), /* succ */
        opd((uint32_t)RAD_F32, M, 4),                   /* keys, one slot a sequence */
        opd_idx(M, steps, V),                           /* tokens */
        opd((uint32_t)RAD_F32, 4),                      /* mm_r, optional multimax boundaries */
        opd((uint32_t)RAD_F32, 4),                      /* mm_t, optional multimax coefficients */
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dspark_walk_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), step = pi(p, n_p, "step", -1), steps = pi(p, n_p, "steps");
    const int64_t top_k = pi(p, n_p, "top_k"), R = pi(p, n_p, "rank"), V = pi(p, n_p, "n_vocab");
    const int64_t N = pi(p, n_p, "N"), voff = pi(p, n_p, "vocab_off", 0);
    const int64_t astr = pi(p, n_p, "anchor_stride", 1);
    const int64_t form = pi(p, n_p, "form", 0), succ_sharded = pi(p, n_p, "succ_sharded", 0);
    if (M <= 0 || steps <= 0 || step < 0 || step >= steps || top_k < 1 || top_k > 8 ||
        R < 32 || R > 512 || (R % 32) != 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V ||
        astr < 1 || form < 0 || form > 1 || succ_sharded < 0 || succ_sharded > 1)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),            /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, 0, V),               /* anchor */
        opd_idx(M, 0, V),                                /* prev */
        opd((uint32_t)RAD_BF16, V, R),                   /* pred */
        opd((uint32_t)RAD_BF16, succ_sharded ? N : V, R), /* succ */
        opd((uint32_t)RAD_F32, 4),                       /* mm_r, optional multimax boundaries */
        opd((uint32_t)RAD_F32, 4),                       /* mm_t, optional multimax coefficients */
        opd((uint32_t)RAD_I32, M, top_k),                /* idx */
        opd((uint32_t)RAD_F32, M, top_k),                /* val */
        opd((uint32_t)RAD_F32, M, top_k, 2),             /* pairs */
    };
    R4D_PICK(l);
}
