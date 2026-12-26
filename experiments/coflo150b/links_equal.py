"""links_equal.py [at=[5,17,29]] [small=0.04] [one=1] [set={..}] [against={..}]: whether the link relation of the moving Dining Room, after an update a frame, is the one that a build
from nothing gives at the same poses. At the frames ``at`` of the motion (profile_moving.path_of(k, 40)) a second relation is built with the arguments of the renderer's own and the two
are compared: the number of entries, those that only one of them has (and between which surfaces they are), those whose numbers differ in a bit, and the flux between every two patches
and every two surfaces as a share of the largest one. against: settings of the second relation in place of the first one's (links_equal.py set={"probe":4} against={"probe":0}: the rule with ``probe`` against the full rule).
save="file.npz": the entries of the relation as it is built, by key, and nothing else; links_equal.py compare a.npz b.npz: two such files, of two states of the code, against each other."""
import collections
import json
import sys
import time

import numpy as np

if sys.argv[1:2] == ["compare"]:
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    ka, kb = a["key"], b["key"]
    both, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    x, y = a["data"][ia], b["data"][ib]
    other = x != y
    other[:, 4] = False
    cx, cy = x[:, 5].copy().view(np.float32).astype(np.float64), y[:, 5].copy().view(np.float32).astype(np.float64)
    d = np.abs(cx - cy) / np.maximum(np.abs(cy), 1e-30)
    print(f"entries {len(ka):,} against {len(kb):,}: in both {len(both):,}, only in the first {len(ka) - len(both):,}, only in the second {len(kb) - len(both):,}; of those in both {int(other.any(1).sum()):,} differ in a bit "
          f"(coefficient {int(other[:, 5].sum()):,}); relative difference of a coefficient above 1e-6: {int((d > 1e-6).sum()):,}, above 1e-4: {int((d > 1e-4).sum()):,}, above 1e-2: {int((d > 1e-2).sum()):,}, largest {d.max():.2e}; "
          f"sum of the coefficients {cx.sum() / cy.sum() - 1:+.2e}")
    sys.exit(0)

import dining                                                           # first
import torch
import coflo.transport.links_kernels as LK
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of

P = dict(at=[5, 17, 29], small=None, one=0, set={}, against=None, save=None, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1))
P.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[1:])})
MOTION, made, wait = 40, [], torch.cuda.synchronize
init = LK.KernelLinkRelation.__init__


def kept(self, *a, **kw):
    made.append((a, kw))
    init(self, *a, **kw)


def placed(k):
    v = path_of(k, MOTION)
    return [v[0], *path_of(0, MOTION)[1:]] if P["one"] else v


def keys(rel):
    """As KernelLinkRelation.ent's key (the link and the receiver's bin), without the views that it makes beside."""
    key = torch.div(rel.row, rel.NB, rounding_mode="floor").long()
    for v, bits in ((rel.cell >> 16, 3), ((rel.cell >> 8) & 255, 7), (rel.cell & 255, 7), (torch.div(rel.col, rel.NB, rounding_mode="floor"), 12), (rel.sender >> 16, 3),
                    ((rel.sender >> 8) & 255, 7), (rel.sender & 255, 7)):
        key = (key << bits) | v.long()
    return (key << 6) | (rel.row % rel.NB).long()


def flux(rel, car):
    """[NP * NP] float64: the flux between every two patches (tests/test_coflo_links.py: between)."""
    pair = torch.div(rel.row, car.NB, rounding_mode="floor").long() * car.NP + torch.div(rel.col, car.NB, rounding_mode="floor")
    return torch.zeros(car.NP ** 2, dtype=torch.float64, device=car.device).index_add_(0, pair, car.bin_projected[rel.row % car.NB].double() * rel.coef)


def compare(a, b, car):
    """One line: relation a (after the updates) against b (built from nothing)."""
    ka, kb = keys(a), keys(b)
    oa, ob = torch.argsort(ka), torch.argsort(kb)
    sa, sb = ka[oa], kb[ob]
    only_a, only_b = int((~torch.isin(sa, sb, assume_unique=False)).sum()), int((~torch.isin(sb, sa, assume_unique=False)).sum())
    twice = int((sa[1:] == sa[:-1]).sum())
    said = f"entries {len(ka):,} against {len(kb):,}; only in the updated one {only_a:,}, only in the built one {only_b:,} (keys that occur twice {twice})"
    if 0 < only_a + only_b <= 10000:                                    # where the entries are that only one of them has
        surface, top = a.car.patch_surface.tolist(), float(b.coef.abs().max())
        names = lambda rel, rows: collections.Counter(f"{a.car.specs[surface[r]].shape_id} <- {a.car.specs[surface[s]].shape_id}" for r, s in zip(
            torch.div(rel.row[rows], rel.NB, rounding_mode="floor").tolist(), torch.div(rel.col[rows], rel.NB, rounding_mode="floor").tolist()))
        for which, rel, rows in (("updated", a, oa[~torch.isin(sa, sb)]), ("built", b, ob[~torch.isin(sb, sa)])):
            if len(rows):
                said += (f"; those only in the {which} one: " + ", ".join(f"{k} {n}" for k, n in names(rel, rows).most_common(8))
                         + f", their largest coefficient {float(rel.coef[rows].abs().max()) / top:.1e} of the largest of all")
    if len(ka) == len(kb) and not only_a and not only_b:
        other = (a.data[:a.count][oa] != b.data[:b.count][ob])
        other[:, 4] = False                                             # (the row of the leaf that owns an entry is no property of the relation)
        rows = other.any(1)
        x, y = a.coef[oa].double(), b.coef[ob].double()
        rel_d = ((x - y).abs() / y.abs().clamp_min(1e-30))
        said += (f"; entries with another bit {int(rows.sum()):,} (coefficient {int(other[:, 5].sum()):,}, largest relative difference of a coefficient {float(rel_d.max()):.2e}, "
                 f"sum of the differences over the sum {float((x - y).abs().sum() / y.sum()):.2e})")
    fa, fb = flux(a, car), flux(b, car)
    S, surf = len(car.specs), car.patch_surface.long()
    index = (surf[:, None] * S + surf[None, :]).reshape(-1)
    ga, gb = (torch.zeros(S * S, dtype=torch.float64, device=car.device).index_add_(0, index, f) for f in (fa, fb))
    said += (f"; flux between two patches: largest difference {float((fa - fb).abs().max() / fb.abs().max()):.2e} of the largest, all {float((fa - fb).norm() / fb.norm()):.2e} (L2); "
             f"between two surfaces: largest difference {float((ga - gb).abs().max() / gb.abs().max()):.2e} of the largest, all {float((ga - gb).norm() / gb.norm()):.2e} (L2)")
    return said


LK.KernelLinkRelation.__init__ = kept
room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=dict(P["links"], **P["set"]), small=P["small"])
rel, car = R.coupling.rel, room.carrier
args, settings = made[0]
print(f"{car.NP} patches on {len(car.specs)} surfaces, {rel.stats['leaves']:,} leaves, {len(rel.row):,} entries; settings {json.dumps(dict(P['links'], **P['set']))}, small {P['small']}, "
      f"{'one group moves' if P['one'] else 'all five groups move'}; the second relation: {json.dumps(P['against']) if P['against'] else 'the same settings'}")
if P["save"]:
    order = torch.argsort(keys(rel))
    np.savez(P["save"], key=keys(rel)[order].cpu().numpy(), data=rel.data[:rel.count][order].cpu().numpy())
    print(f"saved to {P['save']}")
    dining.end()
for k in range(max(P["at"]) + 1):
    room.place(placed(k))
    told = R.coupling.update()[0]
    if k in P["at"]:
        wait(); t = time.perf_counter()
        fresh = LK.KernelLinkRelation(*args, **dict(settings, **(P["against"] or {})))
        wait()
        print(f"frame {k}: after {k + 1} updates (the last one: {told['leaves_rebuilt']:,} leaves made anew, {told['leaves_reevaluated']:,} evaluated again, {told['entries_kept']:,} entries kept) "
              f"against a build from nothing ({time.perf_counter() - t:.1f} s; leaves {rel.stats['leaves']:,} against {fresh.stats['leaves']:,}): {compare(rel, fresh, car)}", flush=True)
        del fresh
        torch.cuda.empty_cache()
print(f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
sys.stdout.flush()
dining.end()
