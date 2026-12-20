#pragma once

namespace rad {

/* Scope cancellation to the host encoder thread. A cancelled operation must
 * stop the rest of this pass even if the architecture issues further ops. */
struct EncoderCancel {
    using Check = bool (*)(const void*);
    const void* state;
    Check check;
    EncoderCancel* prev;
    bool skipped = false;
    static inline thread_local EncoderCancel* current = nullptr;

    EncoderCancel(const void* s, Check fn) : state(s), check(fn), prev(current) { current = this; }
    ~EncoderCancel() { current = prev; }
    EncoderCancel(const EncoderCancel&) = delete;
    EncoderCancel& operator=(const EncoderCancel&) = delete;
    bool stop() {
        if (!skipped) skipped = check(state);
        return skipped;
    }
};

}  /* namespace rad */
