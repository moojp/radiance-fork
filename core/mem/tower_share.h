/* tower_share.h -- encoder towers pinned once a process (--vision-tower-placement ram).
 *
 * A tower's weights are read once a request, so ram keeps them in pinned host memory the cards
 * read in place. The ranks of an engine hold the same tower weights wherever tensor parallelism
 * does not cut them, and models converted from the same encoder (two diffusion models over one
 * text encoder) hold the same weights again. Each distinct content is one allocation, pinned for
 * every card (rad_dev_alloc RAD_MEM_HOST_MAPPED, one range at one address on host and cards),
 * which every rank and engine of the process that holds those weights reads.
 *
 * A rank's tower weights make up to two allocations (tower_layouts): the weights every rank holds
 * whole, which the ranks share, and this rank's shares of the weights tensor parallelism cuts,
 * which only the same rank of another engine can share. Each is named by what it holds, not where:
 * the id hashes a sorted description of its weights, so programs that declare them in another
 * order, at other offsets in their containers, beside other weights, lay them out alike. A digest
 * of the container bytes they are made from (this rank's share of each plane, what the load
 * reads) must match too, so an engine whose bytes differ pins its own copy and never reads
 * another's.
 *
 * The first holder fills the allocation through its load's normal sweep and then marks it ready;
 * one that arrives meanwhile waits for that. A holder that leaves before marking it ready (a failed
 * load) withdraws it, and the waiters start over: nothing reads a half-filled allocation. The last
 * holder to leave frees it. */
#pragma once
#include "../rad_core.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rad {

/* One allocation's worth of a rank's tower weights: each weight at its offset in it, in the form
 * the load gives it, and the container bytes it is made from, this rank's share of each plane. `id` is empty for weights that are
 * not all read from a container, which have nothing to be named by and are never shared. */
struct TowerLayout {
    std::string id;
    int64_t     bytes = 0;
    std::vector<std::pair<rad_weight, int64_t>>     at;
    std::vector<std::pair<const uint8_t*, int64_t>> planes;
};

/* The layouts of rank `index` of `world`'s tower `weights` from `file` (null: a checkpoint, or a
 * sidecar standing in for some of them), appended to `out`: those every rank holds whole and those
 * cut into shares, each left out when empty. The id is FNV-1a 64 over each weight's source entry,
 * encoding, logical and stored shape, load form, the planes' lengths and this rank's share of
 * them, in sorted order, which is also the order they are laid out in. An optional weight `file`
 * lacks is left out, as the load leaves it. RAD_E_NOTFOUND or RAD_E_SHAPE with the reason in `why`
 * when another weight's source is not in `file` or a share cannot be cut. */
int tower_layouts(const Program& prog, const std::vector<rad_weight>& weights, const RadFile* file,
                  int world, int index, std::vector<TowerLayout>* out, std::string* why);

/* A content digest of `parts`, in order, read on up to 16 threads. */
uint64_t tower_digest(const std::vector<std::pair<const uint8_t*, int64_t>>& parts);

struct TowerEntry;

/* One holder's part in an allocation. `fill`: this holder fills it, then calls tower_share_ready. */
struct TowerHold {
    std::shared_ptr<TowerEntry> entry;
    uint8_t*                    base = nullptr;
    int64_t                     bytes = 0;
    bool                        fill = false;
};

/* Hold the allocation of `id` (empty: a private one) and `digest`, `bytes` long: a ready one, or a
 * new one this holder fills, after waiting for a fill in flight. RAD_E_NOMEM with the reason in
 * `why` when it cannot be pinned. */
int     tower_share_acquire(const std::string& id, uint64_t digest, int64_t bytes, TowerHold* out,
                            std::string* why);
/* The filler's allocation is complete: holders waiting for it read it. */
void    tower_share_ready(TowerHold* h);
/* Leave: the last holder frees the allocation, and a filler that leaves before it is ready
 * withdraws it. Safe on a hold never acquired. */
void    tower_share_release(TowerHold* h);
/* Whether this process holds an allocation of `id` (of `digest`, where given) now: one more holder
 * of it pins nothing. */
bool    tower_share_held(const std::string& id);
bool    tower_share_held(const std::string& id, uint64_t digest);
/* What releasing `holds` would free now: the allocations no one else holds. */
int64_t tower_share_freed_by(const std::vector<TowerHold>& holds);

}  /* namespace rad */
