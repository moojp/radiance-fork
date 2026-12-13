/* r4d_ar_entry.hip -- libr4d all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_chain.h"
#include "r4d_ihc.h"

#define RAD_AR_PFX      r4d
#define RAD_AR_UPFX     R4D
#define RAD_AR_TAG      "r4d"
#define RAD_AR_LINK_T   R4DArLink
#define RAD_AR_AR8SET_T R4DAr8Settings
#define RAD_AR_CFG_T    R4dArCfg
#define RAD_AR_EXTENDED 1

#include "rad_ar_entry.h"

int r4d_ihc_junction_args(const RadArgs* a, r4d_ihc::R4dIhcJunction* o);

extern "C" int r4d_rad_ar_rmsnorm_ihc_junction_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    r4d_ihc::R4dIhcJunction j;
    const int rc = r4d_ihc_junction_args(a, &j);
    if (rc != RAD_OK) return rc;
    if (j.hc != 2 && j.hc != 4 && j.hc != 8) return RAD_E_UNSUPPORTED;
    if (j.ap != (long long)j.r.n) return RAD_E_STRIDE;
    if (j.M * (long long)j.r.n > in->max_numel) return RAD_E_SHAPE;
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (int)j.M;
    if (nb > (int)j.M) nb = (int)j.M;
    if (nb > 256) nb = 256;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;
    const int chain = r4d_geti_or(a, "chain", 0) != 0 && j.M <= 64 ? 1 : 0;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int e = r4d_ar_ihc_junction_4rank(
        in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
        in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
        in->slot16, &j, (int)in->rank, (long)(uintptr_t)s, nb, cfgv.drain, cfgv.acq,
        cfgv.pub, chain, early, early ? in->gate_ctr : 0L);
    if (e != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}
