/* tests/r4d_emu/model_stubs.cpp -- the libr4d_hy4flash entry point r4d_model_bf16.hip names but
 * that lives in a unit the emulator does not build: the peer copy r4d_rad_cast falls back to across
 * two devices (r4d_ar_oneshot_2rank_exact.hip).
 *
 * No test in tests/r4d_emu takes this path -- the emulator is one device -- so it answers
 * RAD_E_UNSUPPORTED, which makes a launch that ever does reach it fail loudly instead of running
 * something made up. Needed only because the emulator links the units' object files whole. */
#include "rad_abi.h"

extern "C" {

int r4d_p2p_copy2d(long dst, long src, long dpitch, long spitch, long width, long height,
                   long stream) {
    (void)dst; (void)src; (void)dpitch; (void)spitch; (void)width; (void)height; (void)stream;
    return -100;   /* what the real copy answers when the card refuses: RAD_E_DEVICE at the caller */
}

}  /* extern "C" */
