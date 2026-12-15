// Shared N-rank two-shot TI8 all-reduce kernel (libr4d & libhalo/libr3d).
#define RAD_AR_CAT2(a, b) a##b
#define RAD_AR_CAT(a, b) RAD_AR_CAT2(a, b)
#define RAD_AR_F(x) RAD_AR_CAT(RAD_AR_PFX, _ar_##x)
#define RAD_AR_P(x) RAD_AR_CAT(RAD_AR_PFX, _##x)
#define RAD_AR_U(x) RAD_AR_CAT(RAD_AR_UPFX, _AR_##x)
// r4d_ar_twoshot_Nrank_ti8.hip: RAD_AR_F(twoshot_){3,4}rank_ti8 -- reduce-scatter + all-gather with
// the tiered-int8 wire on both hops, at 3 or 4 ranks. Codec (tiers 1/2/3) from RAD_AR_F(ti8).h,
// transport from r4d_ar_twoshot_Nrank_exact.hip. The second hop costs 38/64 of its exact bytes.
// The own contribution is read exact from the input at fold time.
//
// Cross-rank identity: the phase-2 encode input is the deterministic fp32 fold, and the owner
// stores the decode of the words it published, never the exact fold, so every rank holds the same
// bytes for every shard.
//
// Slot: region A = ti8 wire (38*sg bytes, codes | rec | scales), region B at align16(A end)
// a second wire image of the same layout; the stride must hold both.
//
// Uneven shards, in whole groups (the exact two-shot's rule applied to groups): ng = numel/32
// groups split ng/ws per shard and the first ng % ws take one more, so shard s starts at group
// s*base + min(s, rem). Every slot is laid out for the longest shard (sg_max), so writer and reader
// agree on sg_max alone. At 4 ranks the entry requires numel to tile 32 x 4, so the split is even;
// at 3, a 2048-wide row is 64 groups.
#include "rad_gpu_ar_shards.h"
#include <stdexcept>
#include <string>

template <int WS>
struct RAD_AR_F(ti8_shard_off) {
  int off[WS + 1];
  int sh_max;
};

template <typename T, int WS, bool PIECED = false>
__global__ void RAD_AR_F(twoshot_wide_ti8_kernel)(
    const T* __restrict__ in, RAD_AR_PEERS_T<char, WS - 1> peers, char* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, T* __restrict__ out,
    unsigned int* __restrict__ seq_ctrs, RAD_AR_F(ti8_shard_off)<WS> sh, long slot_stride_bytes,
    long b_off_bytes, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr, int pieces_arg) {
  constexpr int NPEERS = WS - 1;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = RAD_AR_F(link_word)(gate, (unsigned int)tid);
  RAD_AR_F(seq_take)(seq_ctrs, RAD_AR_U(WIDE_MAX_BLOCKS), s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  // shard s = groups [sh.off[s], sh.off[s + 1]); sg = sh.sh_max is the longest shard
  const int sg = sh.sh_max;
#define R4D_TI8_OFF(s) ((size_t)sh.off[(s)] * TI8_GROUP)
#define R4D_TI8_LEN(s) (sh.off[(s) + 1] - sh.off[(s)])
  const int rec_off = TI8_REC_OFF * sg, sc_off = TI8_SC_OFF * sg;  // wire layout: codes | rec | scales
  const int gpb = (sg + nb - 1) / nb;      // block b owns shard groups [gA, gB)
  const int gA = b * gpb;
  const int gB = (gA + gpb < sg) ? gA + gpb : sg;
  const int pg = PIECED ? ((gpb + pieces - 1) / pieces) : gpb;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  const T* my_in = in + R4D_TI8_OFF(rank);
  T* my_out = out + R4D_TI8_OFF(rank);

  // ---- phase 1: encode my contribution to each peer-owned shard into its owner's region A. My
  // own shard's contribution stays exact, read from the input at fold time.
  auto push1 = [&](int j) {
    const int pA = PIECED ? (gA + j * pg) : gA;
    const int pB = PIECED ? (pA + pg < gB ? pA + pg : gB) : gB;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = (i + rank) % NPEERS;
      const T* src = in + R4D_TI8_OFF(peers.rank[p]);
      const int gE = pB < R4D_TI8_LEN(peers.rank[p]) ? pB : R4D_TI8_LEN(peers.rank[p]);
      for (int k = 4 * pA + tid; k < 4 * gE; k += nt) {
        const int lig = k & 3;
        const int g = k >> 2;
        uint2 codes;
        unsigned int rec;
        __half scale;
        ti8_encode_group<T>(src + k * TI8_EPL, lig, &codes, &rec, &scale);
        ((uint2*)pslot[p])[k] = codes;
        if (lig == 0) {
          ((unsigned int*)(pslot[p] + rec_off))[g] = rec;
          ((__half*)(pslot[p] + sc_off))[g] = scale;
        }
      }
    }
  };

  // ---- reduce my shard: own contribution exact, peers decoded from region A, fp32 fold in
  // ascending rank order. The reduced group is re-encoded to every peer's region B and the owner
  // keeps its decode.
  auto reduce2 = [&](int j) {
    const int pA = PIECED ? (gA + j * pg) : gA;
    const int pB = PIECED ? (pA + pg < gB ? pA + pg : gB) : gB;
    const int gM = pB < R4D_TI8_LEN(rank) ? pB : R4D_TI8_LEN(rank);
    for (int k = 4 * pA + tid; k < 4 * gM; k += nt) {
      const int lig = k & 3;
      const int g = k >> 2;
      float acc[TI8_EPL];
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.f;
      for (int r = 0; r < WS; ++r) {  // ascending source order, own exact from the input
        float v[TI8_EPL];
        if (r == rank) {
          ti8_load8(my_in + k * TI8_EPL, v);
        } else {
          const char* base =
              my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
          const uint2 c = ((const uint2*)base)[k];
          const unsigned int rc = ((const unsigned int*)(base + rec_off))[g];
          const float scl = __half2float(((const __half*)(base + sc_off))[g]);
          ti8_decode_group<T>(c, rc, scl, lig, v);
        }
#pragma unroll
        for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
      }
      uint2 codes;
      unsigned int rc2;
      __half scl2;
      ti8_encode_group_v<T>(acc, lig, &codes, &rc2, &scl2);
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        char* bB = pslot[p] + b_off_bytes;
        ((uint2*)bB)[k] = codes;
        if (lig == 0) {
          ((unsigned int*)(bB + rec_off))[g] = rc2;
          ((__half*)(bB + sc_off))[g] = scl2;
        }
      }
      float v2[TI8_EPL];
      ti8_decode_group<T>(codes, rc2, __half2float(scl2), lig, v2);
      ti8_store8(my_out + k * TI8_EPL, v2);
    }
  };

  // ---- assemble: decode each peer-owned shard from region B, matching the owner's roundtrip
  // store.
  auto assemble_range = [&](int pA, int pB) {
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const char* baseB = my_base +
          ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
      T* dst = out + R4D_TI8_OFF(owner);
      const int gE = pB < R4D_TI8_LEN(owner) ? pB : R4D_TI8_LEN(owner);
      for (int k = 4 * pA + tid; k < 4 * gE; k += nt) {
        const int lig = k & 3;
        const int g = k >> 2;
        const uint2 c = ((const uint2*)baseB)[k];
        const unsigned int rc2 = ((const unsigned int*)(baseB + rec_off))[g];
        const float scl = __half2float(((const __half*)(baseB + sc_off))[g]);
        float v[TI8_EPL];
        ti8_decode_group<T>(c, rc2, scl, lig, v);
        ti8_store8(dst + k * TI8_EPL, v);
      }
    }
  };

  /* Pipelined pieces run reduce2(j) (owners pushing phase-2 to peers, including any zero-weight
   * slow rank's RX) alongside push1(j+1) (zero-weight slow rank's TX), keeping asymmetric links
   * full-duplex instead of half-duplex. Local assemble runs after link_landed so local decode
   * never stalls a handshake. */
  push1(0);
  RAD_AR_F(handshake)<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    RAD_AR_F(handshake)<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
  }
  /* As in the exact two-shot, the hold ends after the last handshake: the reduce above is fused
   * with the phase-2 wire push. Only local decode-assemble is left. */
  RAD_AR_F(link_landed)(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  assemble_range(gA, gB);
#undef R4D_TI8_OFF
#undef R4D_TI8_LEN
}

// ---------------------------------------------------------------------------------- host side
template <int WS>
static void ar_twoshot_ti8_launch(const long* peer_scratch, const long* peer_flags,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride_bytes, long inp, long out, long n_elem,
                                  long dtype, long rank, long stream_i, long nblocks,
                                  long nthreads, long drain, long acq, long pub, long gate,
                                  long gate_ctr, const int* shard_weights = nullptr,
                                  long pieces = 1L) {
  constexpr int NPEERS = WS - 1;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("ti8 ar: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  if (dtype != 0 && dtype != 1) throw std::runtime_error("ti8 ar: only bf16/fp16 payloads");
  if (n_elem % TI8_GROUP != 0)
    throw std::runtime_error("ti8 ar: n_elem must be whole " + std::to_string(TI8_GROUP) +
                             "-elem groups");
  const long n_groups = n_elem / TI8_GROUP;
  if (!shard_weights && n_groups < WS)
    throw std::runtime_error("ti8 ar: fewer groups than ranks");
  if (n_groups < 1) throw std::runtime_error("ti8 ar: empty message");
  if (shard_weights) {
    long wsum = 0;
    for (int s = 0; s < WS; ++s) {
      if (shard_weights[s] < 0 || shard_weights[s] > RAD_GPU_AR_SHARD_WEIGHT_MAX)
        throw std::runtime_error("ti8 ar: shard weight out of range");
      wsum += shard_weights[s];
    }
    if (wsum <= 0) throw std::runtime_error("ti8 ar: shard weights sum to zero");
  }
  long off[WS + 1];
  const long sg_l = rad_gpu_ar_shard_table(n_groups, WS, shard_weights, off);
  RAD_AR_F(ti8_shard_off)<WS> sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sg_l;
  const int sg = sh.sh_max;
  const long b_off = ((long)TI8_GROUP_BYTES * sg + 15) / 16 * 16;  // one wire image, 16B-aligned
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("ti8 ar: slot stride " + std::to_string(slot_stride_bytes) +
                             " too small for two wire images (needs " +
                             std::to_string(2 * b_off) + " bytes)");

  int nb = (int)nblocks;
  if (nb < 1) nb = RAD_AR_U(NB_DESIGN);
  if (nb > sg) nb = sg;
  if (nb > RAD_AR_U(WIDE_MAX_BLOCKS)) nb = RAD_AR_U(WIDE_MAX_BLOCKS);
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  // A wire group is TI8_LPG adjacent lanes (codec shuffles use masks below TI8_LPG), so it must
  // land on lanes 4j..4j+3. The kernel walks k = 4*gA + tid in steps of nt, which keeps
  // k%TI8_LPG == lane%TI8_LPG only while TI8_LPG divides nt; otherwise the results are silently
  // wrong, so refuse rather than clamp.
  if (nt % TI8_LPG)
    throw std::runtime_error("ti8 ar: nthreads must be a multiple of " +
                             std::to_string(TI8_LPG) + " (a wire group is that many "
                             "adjacent lanes); got " + std::to_string(nt));
  if (pieces < 1 || pieces > RAD_AR_U(TS_MAX_PIECES))
    throw std::runtime_error("ti8 ar: pieces " + std::to_string(pieces) + " out of range");
  const long groups_a_block = (sg + nb - 1) / nb;
  const int np = (int)(pieces < groups_a_block ? pieces : groups_a_block);

  RAD_AR_PEERS_T<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("ti8 ar: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  // Checked against the allocations: scratch backs 2*WS slots of the stride, flags one word per
  // (block, source rank), seq a handshake and a parity word per block of capacity (RAD_AR_F(seq).h).
  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  RAD_AR_F(check_extent)(my_scratch, slot_bytes, "ti8 ar", "my_scratch");
  RAD_AR_F(check_extent)(my_flags, flag_bytes, "ti8 ar", "my_flags");
  RAD_AR_F(check_extent)(seq_ctrs, 2L * RAD_AR_U(WIDE_MAX_BLOCKS) * (long)sizeof(unsigned int),
                      "ti8 ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    RAD_AR_F(check_extent)(peer_scratch[i], slot_bytes, "ti8 ar", "peer scratch");
    RAD_AR_F(check_extent)(peer_flags[i], flag_bytes, "ti8 ar", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
#define RAD_AR_TS8_LAUNCH_P(T, P)                                                         \
  RAD_AR_F(twoshot_wide_ti8_kernel)<T, WS, P><<<nb, nt, 0, st>>>(                         \
      (const T*)inp, peers, (char*)my_scratch, (unsigned int*)my_flags, (T*)out,          \
      (unsigned int*)seq_ctrs, sh, (long)slot_stride_bytes, b_off, (int)rank,             \
      (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr, np)
#define RAD_AR_TS8_LAUNCH(T)                                                              \
  do {                                                                                    \
    if (np > 1) RAD_AR_TS8_LAUNCH_P(T, true);                                             \
    else RAD_AR_TS8_LAUNCH_P(T, false);                                                   \
  } while (0)
  if (dtype == 0) RAD_AR_TS8_LAUNCH(__hip_bfloat16);
  else RAD_AR_TS8_LAUNCH(__half);
#undef RAD_AR_TS8_LAUNCH
#undef RAD_AR_TS8_LAUNCH_P
}

void RAD_AR_F(twoshot_3rank_ti8)(long peer_scratch0, long peer_scratch1, long peer_flags0,
                              long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride_bytes, long inp, long out, long n_elem,
                              long dtype, long rank, long stream, long nblocks,
                              long nthreads, long drain, long acq, long pub) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  /* No link gate at three ranks: the row answers 1, the engine releases by barrier. */
  ar_twoshot_ti8_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                           out, n_elem, dtype, rank, stream, nblocks, nthreads, drain,
                           acq, pub, 0L, 0L);
}

void RAD_AR_F(twoshot_4rank_ti8_w)(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                 long peer_flags0, long peer_flags1, long peer_flags2,
                                 long my_scratch, long my_flags, long seq_ctrs,
                                 long slot_stride_bytes, long inp, long out, long n_elem,
                                 long dtype, long rank, long stream, long nblocks,
                                 long nthreads, long drain, long acq, long pub, long gate,
                                 long gate_ctr, const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_ti8_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                           out, n_elem, dtype, rank, stream, nblocks, nthreads, drain,
                           acq, pub, gate, gate_ctr, shard_weights, pieces);
}

void RAD_AR_F(twoshot_4rank_ti8)(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                              long peer_flags0, long peer_flags1, long peer_flags2,
                              long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride_bytes, long inp, long out, long n_elem,
                              long dtype, long rank, long stream, long nblocks,
                              long nthreads, long drain, long acq, long pub, long gate,
                              long gate_ctr) {
  RAD_AR_F(twoshot_4rank_ti8_w)(peer_scratch0, peer_scratch1, peer_scratch2,
                                peer_flags0, peer_flags1, peer_flags2,
                                my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp, out,
                                n_elem, dtype, rank, stream, nblocks, nthreads, drain, acq, pub,
                                gate, gate_ctr, nullptr, 1L);
}

// Tiered-int8 wire format dimensions, for sizing the caller's packed scratch.
void RAD_AR_F(ti8_dims)(int* group, int* group_bytes) {
  if (group)       *group       = TI8_GROUP;
  if (group_bytes) *group_bytes = TI8_GROUP_BYTES;
}

#undef RAD_AR_F
#undef RAD_AR_P
#undef RAD_AR_U
#undef RAD_AR_CAT
#undef RAD_AR_CAT2
