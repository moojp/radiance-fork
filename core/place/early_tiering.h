/* early_tiering.h -- move a pipelined model/sampler pair's single placement tick
 * to the model release. The scheduler controls eligibility. Each rank owns its
 * own pairing state, used only between two join barriers. */
#pragma once
#include "rad_runtime.h"

namespace rad {

class EarlyTiering {
public:
    /* The tick moves to the model release of a lone sequence's decode step: the engine has all
     * ranks parked between two join barriers there, and that is what makes the pairing safe. It is
     * a property of the batch and of the barriers, not of how many ranks are behind them -- the
     * same all_of over the ranks runs at one or at eight. Which shapes are priced on it is
     * `ready`'s question (and the --expert-early-promote flag's, upstream of both). */
    static bool eligible(const RadBatch& b, int tp) {
        return tp >= 1 && b.phase == RAD_PHASE_DECODE && b.n_seq == 1 &&
               b.n_tok > 0 && b.n_tok <= 16 && b.n_out > 0 &&
               !b.enc && !b.n_mm_rows && !b.n_bidi && !b.score_only && !b.draft_pass;
    }

    static bool ready(int trunk, int routes, bool heat, bool dma) {
        return trunk > 0 && routes > 0 && heat && dma;
    }

    /* Consume on the very next release. An unrelated model or a different step
     * cannot suppress a later sampler's tick, even if its step number recurs. */
    bool take(int step, bool sampler) {
        const bool paired = pending_ && sampler && step == step_;
        pending_ = false;
        return paired;
    }

    void arm(int step) {
        step_ = step;
        pending_ = true;
    }

private:
    int step_ = 0;
    bool pending_ = false;
};

}  /* namespace rad */
