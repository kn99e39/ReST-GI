"""links_census.py [frames=4] [small=0.04] [one=1] [set={..}]: counts of the link relation of the moving Dining Room, for whoever works on it next.
What an update makes anew that ends up as it was: of the leaves made anew at a frame (those between surfaces that moved against each other) the share that the relation held before the
update between the same two elements, and of the leaves made anew the share whose entries are the same bit for bit, that have none before and after, and whose coefficients sum to the same
within 1e-6 and within 1e-3; of the leaves that were evaluated again the share whose entries are others than before. Why a leaf made anew has no entry: none of its segments passes
before a ray is traced (the two ends do not face each other, its closed form is nothing, or covers and shapes of closed form stop all), or the meshes stop all that were traced
(KernelLinkRelation.seen). Medians over the frames.
Where the leaves and the entries are: by the size of the receiving patch (classes of its area) and by the pairs of the material groups of the receiving and the sending patch."""
import json
import sys

import dining                                                           # first
import numpy as np
import torch
import coflo.transport.links_kernels as LK
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of

P = dict(frames=4, small=None, one=0, set={}, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1))
P.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[1:])})
MOTION, said, renew = 40, {}, LK.KernelLinkRelation._renew
MIX = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5, 0x85EBCA77C2B2AE63, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53, 0x2545F4914F6CDD1D, 0x9FB21C651E98DF25,
       0xD6E8FEB86659FD93, 0xA0761D6478BD642F)


def told(self, moves=None, seen=0):
    n = renew(self, moves, seen)
    said.update(n, bodies=None if moves is None else list(moves.bodies))
    return n


def placed(k):
    v = path_of(k, MOTION)
    return [v[0], *path_of(0, MOTION)[1:]] if P["one"] else v


def elements(codes):
    """Of the rows of leaves: which hold one, the patches of its two elements, and the two elements as one number."""
    live = codes[:, 0] != -1
    a, b = codes[:, 0].long() & 0x7fffffff, codes[:, 1].long() & 0x7fffffff          # (without the marks: links_kernels.CARRIED, SPLIT)
    return live, torch.where(live, (a >> 15) & 0xffff, 0), torch.where(live, (b >> 15) & 0xffff, 0), (a << 32) | b


def snapshot(rel):
    """Of every row of leaves: its two elements, and of its entries a hash of all their numbers, how many they are and the sum of their coefficients."""
    data, dev = rel.data[:rel.count], rel.data.device
    owner, h = data[:, 4].long(), torch.zeros(rel.count, dtype=torch.int64, device=dev)
    for c, k in zip((0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11), MIX):
        h = (h ^ (data[:, c].long() & 0xffffffff)) * (k - (1 << 64) if k >> 63 else k)
        h = h ^ (h >> 29)
    return dict(codes=rel.codes[:rel.rows].clone(), hash=torch.zeros(rel.rows, dtype=torch.int64, device=dev).index_add_(0, owner, h),
                count=torch.bincount(owner, minlength=rel.rows).int(), total=torch.zeros(rel.rows, dtype=torch.float64, device=dev).index_add_(0, owner, rel.coef.double()))


LK.KernelLinkRelation._renew = told
room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=dict(P["links"], **P["set"]), small=P["small"], reconstructor=None)
rel, car = R.coupling.rel, room.carrier
surface = car.patch_surface.long()
print(f"{car.NP} patches on {len(car.specs)} surfaces, {rel.stats['leaves']:,} leaves, {len(rel.row):,} entries; settings {json.dumps(dict(P['links'], **P['set']))}, small {P['small']}, "
      f"{'one group moves' if P['one'] else 'all five groups move'}")
for k in range(3):
    room.place(placed(k)); R.coupling.update()
rows = []
for k in range(3, 3 + int(P["frames"])):
    before = snapshot(rel)
    room.place(placed(k)); R.coupling.update()
    after = snapshot(rel)
    body = torch.tensor(said["bodies"], device=car.device)
    live, rp, sp, pair = elements(after["codes"])
    anew = live & (body[surface[rp]] != body[surface[sp]])
    was_live, _, _, was_pair = elements(before["codes"])
    old_rows = torch.nonzero(was_live)[:, 0]
    order = torch.argsort(was_pair[old_rows])
    known, new_rows = was_pair[old_rows][order], torch.nonzero(anew)[:, 0]
    at = torch.searchsorted(known, pair[new_rows]).clamp(max=len(known) - 1)
    there = known[at] == pair[new_rows]
    old = old_rows[order][at]
    count, was_count = after["count"][new_rows], before["count"][old]
    same = there & (after["hash"][new_rows] == before["hash"][old]) & (count == was_count)
    x, y = after["total"][new_rows], before["total"][old]
    within = lambda tolerance: there & ((x - y).abs() <= tolerance * y.abs())
    n = min(len(before["codes"]), len(after["codes"]))                  # the leaves that stayed in their rows
    stayed = live[:n] & ~anew[:n] & was_live[:n] & (pair[:n] == was_pair[:n])
    other = stayed & ((after["hash"][:n] != before["hash"][:n]) | (after["count"][:n] != before["count"][:n]))
    full = (1 << len(rel._at_r[0])) - 1
    met = rel.seen[:rel.rows][new_rows].long() if rel.seen is not None else torch.zeros(len(new_rows), dtype=torch.long, device=car.device)
    dark, stopped = (met & full) == full, ((met & full) != full) & (((met >> 16) & full) == full)
    rows.append(dict(anew=int(anew.sum()), there=int(there.sum()), same=int(same.sum()), none=int((same & (count == 0)).sum()), within6=int(within(1e-6).sum()), within3=int(within(1e-3).sum()),
                     entries=int(count.sum()), entries_same=int(count[same].sum()), again=said["again"], other=int(other.sum()), stayed=int(stayed.sum()),
                     empty=int((count == 0).sum()), dark=int(dark.sum()), stopped=int(stopped.sum()), dark_before=int((dark & same).sum()), stopped_before=int((stopped & same).sum())))
    del before, after
m = {name: float(np.median([r[name] for r in rows])) for name in rows[0]}
share = lambda a, b: f"{100 * m[a] / max(m[b], 1):.2f} %"
print(f"an update, medians over {len(rows)} frames: {m['anew']:,.0f} leaves made anew with {m['entries']:,.0f} entries; before the update the relation held a leaf between the same two elements for {share('there', 'anew')} "
      f"of them; the same entries bit for bit: {share('same', 'anew')} of the leaves ({m['same']:,.0f}; of them without an entry before and after {m['none']:,.0f}; the others hold {share('entries_same', 'entries')} of the "
      f"new entries); coefficients that sum to the same within 1e-6: {share('within6', 'anew')}, within 1e-3: {share('within3', 'anew')}")
print(f"   {m['again']:,.0f} leaves evaluated again, of the {m['stayed']:,.0f} that stayed {m['other']:,.0f} have other entries than before ({share('other', 'again')} of those evaluated again)")
print(f"   of the leaves made anew {m['empty']:,.0f} have no entry ({share('empty', 'anew')}): of {m['dark']:,.0f} ({share('dark', 'anew')}) no segment passes before a ray is traced "
      f"(they had no entry before the update either: {m['dark_before']:,.0f}), of {m['stopped']:,.0f} ({share('stopped', 'anew')}) the meshes stop every traced segment (no entry before either: "
      f"{m['stopped_before']:,.0f}), {m['empty'] - m['dark'] - m['stopped']:,.0f} write none though a segment passes")

live, rp, sp, _ = elements(rel.codes[:rel.rows])
rp, sp = rp[live], sp[live]
er, es = torch.div(rel.row, car.NB, rounding_mode="floor").long(), torch.div(rel.col, car.NB, rounding_mode="floor").long()
area = car.patch_area.double()
edges = torch.tensor([4., 16., 64., 256., 1024., 4096.], dtype=torch.float64, device=car.device) * 1e-4
size = torch.bucketize(area, edges)
names = ["below 4 cm2", "4 - 16", "16 - 64", "64 - 256", "256 - 1,024", "1,024 - 4,096", "above 4,096 cm2"]
tally = lambda index, n: torch.bincount(index, minlength=n).tolist()
leaves, entries, patches, total = tally(size[rp], len(names)), tally(size[er], len(names)), tally(size, len(names)), float(area.sum())
print(f"by the area of the receiving patch ({len(rp):,} leaves, {len(er):,} entries): class: patches, share of the area of all patches, leaves (share), entries (share), entries a patch")
for c, name in enumerate(names):
    print(f"   {name:16s} {patches[c]:5d} {100 * float(area[size == c].sum()) / total:6.2f} %  {leaves[c]:11,d} ({100 * leaves[c] / len(rp):5.2f} %)  {entries[c]:11,d} ({100 * entries[c] / len(er):5.2f} %)  "
          f"{entries[c] / max(patches[c], 1):9,.0f}")
group, G = room.groups.patch_group.long(), len(room.groups.info)
label = [f"{g['id']}" for g in room.groups.info]
pair_leaves, pair_entries = (torch.bincount(group[a] * G + group[b], minlength=G * G).view(G, G) for a, b in ((rp, sp), (er, es)))
print("by the material group of the receiving patch: group: patches, share of the area, leaves (share), entries (share)")
for g in range(G):
    on = group == g
    print(f"   {label[g]:22s} {int(on.sum()):5d} {100 * float(area[on].sum()) / total:6.2f} %  {int(pair_leaves[g].sum()):11,d} ({100 * int(pair_leaves[g].sum()) / len(rp):5.2f} %)  "
          f"{int(pair_entries[g].sum()):11,d} ({100 * int(pair_entries[g].sum()) / len(er):5.2f} %)")
print("by the pair of material groups (receiving <- sending), the thirty with the most entries: leaves (share), entries (share)")
for k in torch.argsort(pair_entries.reshape(-1), descending=True)[:30].tolist():
    a, b = divmod(k, G)
    print(f"   {label[a]:22s} <- {label[b]:22s} {int(pair_leaves[a, b]):11,d} ({100 * int(pair_leaves[a, b]) / len(rp):5.2f} %)  {int(pair_entries[a, b]):11,d} ({100 * int(pair_entries[a, b]) / len(er):5.2f} %)")
print(f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
sys.stdout.flush()
dining.end()
