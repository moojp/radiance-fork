/* r4d_ar_wres_i8g.h -- internal interface between r4d_ar_entry.hip and r4d_ar_wres_i8g.hip for
 * the two-rank exact all-reduce fused with NemoChonk's wide-residual write and 1- or 2-port
 * read + RMSNorm + width-128 FWHT + per-group int8 quantisation.
 *
 * Kept out of r4d.h so editing or adding this fused collective does not recompile libr4d's other
 * HIP translation units. */
#pragma once

#include <cstdint>

struct R4dArWresI8gArgs {
    const void* u;
    const void* u2;
    const void* wl;
    const void* rl;
    uint16_t*   s_buf;
    const void* r[2];
    const void* w[2];
    uint8_t*    q[2];
    float*      sc[2];
    uint16_t*   y[2];
    long        sld;
    long        wst;
    long        rst;
    long        rst_p[2];
    long        qld[2];
    long        scld[2];
    long        yld[2];
    int         M;
    int         n;
    int         ns;
    int         nkb;
    int         wbf16;
    int         rbf16;
    int         pbf16[2];
    int         wf32;
    int         yvec[2];
    float       mf;
    float       eps;
    float       wadd;
};

extern "C" int r4d_ar_wres_write_read_had_quant_i8g(
    const R4dArWresI8gArgs* args,
    long peer_scratch, long my_scratch,
    long peer_flags, long my_flags,
    long seq_ctrs, long slot_stride16,
    int nblocks, int drain, int acq,
    long stage, long gate, long gate_ctr,
    int ports, int group, int chain, int coded,
    long stream);

extern "C" int r4d_ar_wres_8rank_bf16_add_inplace(void* u, const void* u2, long n_elem,
                                                  long stream);

extern "C" int r4d_ar_wres_write_read_had_quant_i8g_8rank(
    const R4dArWresI8gArgs* args, const long* peer_scratch, const long* peer_flags,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16, int rank, int nblocks,
    int drain, int acq, int pub, int ports, int chain, long stream);

extern "C" int r4d_ar_wres_write_8rank(
    const void* u, const void* u2, const void* wl, const void* rl, uint16_t* s_buf, int M, int n,
    int ns, long sld, int wbf16, long wst, int rbf16, long rst, float mf, const long* peer_scratch,
    const long* peer_flags, long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    int rank, int nblocks, int drain, int acq, int pub, int chain, long stream);

extern "C" int r4d_ar_rmsnorm_had_quant_i8g_8rank(
    uint16_t* x_buf, const void* w_gain, uint8_t* q_out, float* sc_out, uint16_t* y_out, int M,
    int n, long qld, long scld, long yld, int yvec, int wf32, float eps, float wadd,
    const long* peer_scratch, const long* peer_flags, long my_scratch, long my_flags, long seq_ctrs,
    long slot_stride16, int rank, int nblocks, int drain, int acq, int pub, int chain,
    long stream);

extern "C" int r4d_wres_write_read_had_quant_i8g_local(const R4dArWresI8gArgs* args, int ports,
                                                       int chain, long stream);
