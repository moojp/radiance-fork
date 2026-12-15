#include "r4d.h"
#include "r4d_ar_ti8.h"
#include "r4d_ar_wide.h"
#define RAD_AR_PFX     r4d
#define RAD_AR_UPFX    R4D
#define RAD_AR_PEERS_T R4DArWidePeers
#include "../kernelcommon/rad_gpu_ar_twoshot_Nrank_ti8.h"
#include "r4d_ar_twoshot_4rank_wht.h"
#include "r4d_ar_twoshot_4rank_coded_u4.h"

void r4d_ar_twoshot_4rank_wht4_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                 long peer_flags0, long peer_flags1, long peer_flags2,
                                 long my_scratch, long my_flags, long seq_ctrs,
                                 long slot_stride_bytes, long inp, long out, long n_elem,
                                 long dtype, long rank, long stream, long nblocks,
                                 long nthreads, long drain, long acq, long pub, long gate,
                                 long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_wht4::launch_4rank_wht<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                                out, n_elem, dtype, rank, stream, nblocks, nthreads, drain, acq,
                                pub, gate, gate_ctr, shard_weights, pieces);
}

void r4d_ar_twoshot_4rank_wht5_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                 long peer_flags0, long peer_flags1, long peer_flags2,
                                 long my_scratch, long my_flags, long seq_ctrs,
                                 long slot_stride_bytes, long inp, long out, long n_elem,
                                 long dtype, long rank, long stream, long nblocks,
                                 long nthreads, long drain, long acq, long pub, long gate,
                                 long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_wht4::launch_4rank_wht<5>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                                out, n_elem, dtype, rank, stream, nblocks, nthreads, drain, acq,
                                pub, gate, gate_ctr, shard_weights, pieces);
}

void r4d_ar_twoshot_4rank_wht6_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                 long peer_flags0, long peer_flags1, long peer_flags2,
                                 long my_scratch, long my_flags, long seq_ctrs,
                                 long slot_stride_bytes, long inp, long out, long n_elem,
                                 long dtype, long rank, long stream, long nblocks,
                                 long nthreads, long drain, long acq, long pub, long gate,
                                 long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_wht4::launch_4rank_wht<6>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                                out, n_elem, dtype, rank, stream, nblocks, nthreads, drain, acq,
                                pub, gate, gate_ctr, shard_weights, pieces);
}

void r4d_ar_twoshot_4rank_wht8_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                 long peer_flags0, long peer_flags1, long peer_flags2,
                                 long my_scratch, long my_flags, long seq_ctrs,
                                 long slot_stride_bytes, long inp, long out, long n_elem,
                                 long dtype, long rank, long stream, long nblocks,
                                 long nthreads, long drain, long acq, long pub, long gate,
                                 long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_wht4::launch_4rank_wht<8>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                                out, n_elem, dtype, rank, stream, nblocks, nthreads, drain, acq,
                                pub, gate, gate_ctr, shard_weights, pieces);
}

void r4d_ar_twoshot_4rank_wht12_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                  long peer_flags0, long peer_flags1, long peer_flags2,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride_bytes, long inp, long out, long n_elem,
                                  long dtype, long rank, long stream, long nblocks,
                                  long nthreads, long drain, long acq, long pub, long gate,
                                  long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_wht4::launch_4rank_wht<12>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                                 out, n_elem, dtype, rank, stream, nblocks, nthreads, drain, acq,
                                 pub, gate, gate_ctr, shard_weights, pieces);
}

void r4d_ar_twoshot_4rank_coded_u4_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                     long peer_flags0, long peer_flags1, long peer_flags2,
                                     long my_scratch, long my_flags, long seq_ctrs,
                                     long slot_stride_bytes, long inp, long out, long n_elem,
                                     long dtype, long rank, long stream, long nblocks,
                                     long nthreads, long drain, long acq, long pub, long gate,
                                     long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_coded4::launch_4rank_coded_u4(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                                    out, n_elem, dtype, rank, stream, nblocks, nthreads, drain,
                                    acq, pub, gate, gate_ctr, shard_weights, pieces);
}
