"""links_equal.py [at=[3,5,11,17,23,29,37]] [back=1] [small=0.04] [one=1] [set={..}] [against={..}]: whether the link relation of the moving Dining Room, after an update a frame, is the
one that a build from nothing gives at the same poses. At the frames ``at`` of the motion (profile_moving.path_of(k, 40); at 11 and 37 the lamps are farthest from where they were) a second
relation is built with the arguments of the renderer's own and the two are compared: the number of entries, those that only one of them has, of those that both have the ones whose numbers
differ in a bit (each with the surfaces they are between), the leaves with what is kept of them (their marks, what their segments met), and the flux between every two patches and every two
surfaces as a share of the largest one. back: after the last frame the room is placed as at the first one of ``at`` again: the relation against a build, and against itself as it was then.
against: settings of the second relation in place of the first one's (links_equal.py set={"probe":4} against={"probe":0}: the rule with ``probe`` against the full rule).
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

P = dict(at=[3, 5, 11, 17, 23, 29, 37], back=1, small=None, one=0, set={}, against=None, save=None, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1))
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


def leaves(rel):
    """Of every leaf, in the order of its two elements' addresses: the two as one number, whether it is split for its visibility, and what its segments met (Links.seen)."""
    code = rel.codes[:rel.rows]
    live = code[:, 0] != -1
    a, b = (code[live, k].long() for k in (0, 1))
    key, order = torch.sort((a & 0x7fffffff) << 32 | (b & 0x7fffffff))
    return key, (b[order] >> 31) & 1, rel.seen[:rel.rows][live][order] if rel.seen is not None else torch.zeros(len(key), dtype=torch.int32, device=key.device)


def compare(a, b, car):
    """Relation a (after the updates) against b (built from nothing), as text."""
    S, surf = len(car.specs), car.patch_surface.long()
    between = lambda r, s: ", ".join(f"{a.car.specs[k // len(a.car.specs)].shape_id} <- {a.car.specs[k % len(a.car.specs)].shape_id} {n:,}" for k, n in
                                     collections.Counter((a.car.patch_surface[r].long() * len(a.car.specs) + a.car.patch_surface[s].long()).tolist()).most_common(8))
    ends = lambda rel, rows: between(torch.div(rel.row[rows], rel.NB, rounding_mode="floor").long(), torch.div(rel.col[rows], rel.NB, rounding_mode="floor").long())
    ka, kb = keys(a), keys(b)
    oa, ob = torch.argsort(ka), torch.argsort(kb)
    sa, sb = ka[oa], kb[ob]
    in_b, in_a = torch.isin(sa, sb), torch.isin(sb, sa)
    only_a, only_b, twice, top = int((~in_b).sum()), int((~in_a).sum()), int((sa[1:] == sa[:-1]).sum()), float(b.coef.abs().max())
    said = f"entries {len(ka):,} against {len(kb):,}; only in the updated one {only_a:,}, only in the built one {only_b:,} (keys that occur twice {twice})"
    if 0 < only_a + only_b <= 10000:                                    # where the entries are that only one of them has
        for which, rel, rows in (("updated", a, oa[~in_b]), ("built", b, ob[~in_a])):
            if len(rows):
                said += f"; those only in the {which} one: {ends(rel, rows)}, their largest coefficient {float(rel.coef[rows].abs().max()) / top:.1e} of the largest of all"
    ra, rb = oa[in_b], ob[in_a]                                         # the entries that both have
    if len(ra) == len(rb):
        other = a.data[:a.count][ra] != b.data[:b.count][rb]
        other[:, 4] = False                                             # (the row of the leaf that owns an entry is no property of the relation)
        rows, x, y = torch.nonzero(other.any(1))[:, 0], a.coef[ra].double(), b.coef[rb].double()
        said += f"; of the {len(ra):,} entries that both have {len(rows):,} have another bit"
        if len(rows):
            said += (f" (coefficient {int(other[:, 5].sum()):,}, largest difference of a coefficient {float((x - y).abs().max()) / top:.2e} of the largest of all and {float(((x - y).abs() / y.abs().clamp_min(1e-30)).max()):.2e} "
                     f"of itself, sum of the differences over the sum {float((x - y).abs().sum() / y.sum()):.2e})" + (f": {ends(a, ra[rows])}" if len(rows) <= 1000000 else ""))
        del other, x, y
    (la, fa, ma), (lb, fb, mb) = leaves(a), leaves(b)
    if len(la) != len(lb) or not torch.equal(la, lb):
        said += f"; LEAVES: {len(la):,} against {len(lb):,}, only in the updated one {int((~torch.isin(la, lb)).sum()):,}, only in the built one {int((~torch.isin(lb, la)).sum()):,}"
    else:
        rows = torch.nonzero((fa != fb) | (ma != mb))[:, 0]
        said += f"; the same {len(la):,} leaves, with another mark or other segments that met something {len(rows):,}"
        if 0 < len(rows) <= 1000000:
            said += f" ({between((la[rows] >> 47) & 0xffff, (la[rows] >> 15) & 0xffff)}; before the rays {int(((ma ^ mb)[rows] & 0xffff != 0).sum()):,})"
    del la, fa, ma, lb, fb, mb
    fa, fb = flux(a, car), flux(b, car)
    index = (surf[:, None] * S + surf[None, :]).reshape(-1)
    ga, gb = (torch.zeros(S * S, dtype=torch.float64, device=car.device).index_add_(0, index, f) for f in (fa, fb))
    said += (f"; flux between two patches: largest difference {float((fa - fb).abs().max() / fb.abs().max()):.2e} of the largest, all {float((fa - fb).norm() / fb.norm()):.2e} (L2); "
             f"between two surfaces: largest difference {float((ga - gb).abs().max() / gb.abs().max()):.2e} of the largest, all {float((ga - gb).norm() / gb.norm()):.2e} (L2)")
    return said


LK.KernelLinkRelation.__init__ = kept
room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=dict(P["links"], **P["set"]), small=P["small"], reconstructor=None)
rel, car = R.coupling.rel, room.carrier
args, settings = made[0]
print(f"{car.NP} patches on {len(car.specs)} surfaces, {rel.stats['leaves']:,} leaves, {len(rel.row):,} entries; settings {json.dumps(dict(P['links'], **P['set']))}, small {P['small']}, "
      f"{'one group moves' if P['one'] else 'all five groups move'}; the second relation: {json.dumps(P['against']) if P['against'] else 'the same settings'}")
if P["save"]:
    order = torch.argsort(keys(rel))
    np.savez(P["save"], key=keys(rel)[order].cpu().numpy(), data=rel.data[:rel.count][order].cpu().numpy())
    print(f"saved to {P['save']}")
    dining.end()
carried = lambda: int(((rel.codes[:rel.rows, 0] < -1)).sum())            # leaves with the mark links_kernels.CARRIED (its bit is the sign)
then, last = None, max(P["at"])
for n, k in enumerate([*range(last + 1)] + ([P["at"][0]] if P["back"] else [])):
    room.place(placed(k))
    told = R.coupling.update()[0]
    if k in P["at"]:
        wait(); t = time.perf_counter()
        fresh = LK.KernelLinkRelation(*args, **dict(settings, **(P["against"] or {})))
        wait()
        print(f"frame {k}{' AGAIN' if n > last else ''}: after {n + 1} updates (the last one: {told['leaves_rebuilt']:,} leaves made anew, {told['leaves_reevaluated']:,} evaluated again, {told['entries_kept']:,} entries kept, "
              f"{carried():,} leaves with the numbers of an earlier pose) against a build from nothing ({time.perf_counter() - t:.1f} s; margins the same: {fresh.margin == rel.margin}): {compare(rel, fresh, car)}", flush=True)
        del fresh
        if P["back"] and k == P["at"][0]:                               # (kept on the host: the two times lie a whole motion apart)
            key, order = torch.sort(keys(rel))
            data = rel.data[:rel.count][order]
            data[:, 4] = 0
            now = key.cpu(), data.cpu()
            if n > last:
                print(f"frame {k} AGAIN against itself as it was then: {'the same ' + format(len(now[0]), ',') + ' entries bit for bit' if all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(now, then)) else f'OTHER entries, {len(now[0]):,} against {len(then[0]):,}'}", flush=True)
            then = now
            del key, order, data
        torch.cuda.empty_cache()
print(f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
sys.stdout.flush()
dining.end()
