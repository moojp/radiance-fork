#pragma once
/* Alternate aligned halves only within one 256-wide integer dot product.
 * The same address permutation applies to both operands. */
#ifdef __HIPCC__
#define R3DH_HX_HD __host__ __device__
#else
#define R3DH_HX_HD
#endif
inline R3DH_HX_HD bool r3dh_half_xor_opt_in(int M, int sb) { return M == 64 && sb == 256; }

inline R3DH_HX_HD int r3dh_half_xor_flip(bool half_xor, int SB, int MT, int kbase, int ngroups,
                              int ns, int ks) {
    if (!half_xor || SB != 256 || MT != 4) return 0;
    if ((kbase % 256) != 0 || (ngroups & 1)) return 0;
    return ((ns >> 4) ^ ks) & 1;
}
#undef R3DH_HX_HD
