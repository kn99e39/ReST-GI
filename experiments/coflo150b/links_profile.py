"""links_profile.py [frames=N] [small=0.04] [one=1] [set={..}] [scene=1]: the update of the link relation of the moving Dining Room alone, taken apart. First the update as it
runs (awaited at its end only), then with every named step and every kernel awaited (so that their sum is more than the update that runs freely); ms an update, medians over the
frames; and what the kernels counted. set: settings of the relation beside those of the room (links_profile.py set={"sparse":4}). scene=1: the meshes of the scene, one line each."""
import collections
import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
import coflo.physical.ray_kernel as RK
import coflo.physical.shapes as SH
import coflo.transport.exposure as EX
import coflo.transport.link_coupling as LC
import coflo.transport.links_kernels as LK
from coflo.physical.cuda_kernel import Kernel
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of

P = dict(frames=12, small=None, one=0, scene=0, set={}, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1))
P.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[1:])})
wait, acc, stack = torch.cuda.synchronize, collections.defaultdict(list), []
MOTION = 40                                                             # frames of one turn of the motion, as profile_moving.py --frames 40


def timed(f, name):
    def g(*a, **kw):
        wait(); t = time.perf_counter(); stack.append(0.)
        try:
            return f(*a, **kw)
        finally:
            wait(); d = time.perf_counter() - t; inner = stack.pop()
            if stack:
                stack[-1] += d
            acc[name].append((d - inner, d))
    return g


def placed(k):
    v = path_of(k, MOTION)
    return [v[0], *path_of(0, MOTION)[1:]] if P["one"] else v


room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=dict(P["links"], **P["set"]), small=P["small"], reconstructor=None)
rel, car = R.coupling.rel, room.carrier
print(f"{car.NP} patches on {len(car.specs)} surfaces, {rel.stats['leaves']:,} leaves, {len(rel.row):,} entries; settings {json.dumps(dict(P['links'], **P['set']))}, small {P['small']}, {'one group moves' if P['one'] else 'all five groups move'}")
if P["scene"]:
    flat, loose, surf = rel.planar, rel.loose, car.patch_surface
    moving = {n for names, _, _ in dining.moves() for n in names}
    print("surface: patches (planes, loose), triangles, size of its box [m], moves")
    for i, s in enumerate(car.specs):
        on = surf == i
        b = next((b for b, (_, j) in enumerate(rel.shapes.shapes) if j == i), None)
        size = [0., 0., 0.] if b is None else 2 * torch.linalg.inv(torch.cat((rel.shapes.into[b], torch.tensor([[0., 0., 0., 1.]], dtype=torch.float64))))[:3, :3].norm(dim=0)
        print(f"  {s.shape_id:22s} {s.kind:6s} {int(on.sum()):5d} ({int((on & flat).sum()):4d}, {int((on & loose).sum()):4d}) {len(s.mesh.faces) if s.kind == 'mesh' else 0:7d}  {size[0]:6.3f} {size[1]:6.3f} {size[2]:6.3f}  "
              f"{'blocks' if b is not None else 'no blocker'} {'moves' if s.shape_id in moving else ''}")
for k in range(3):                                                      # whole frames: the relation is as a run leaves it
    room.place(placed(k)); R.update(); wait(); R.image(1, k); wait()
told, renew = [], LK.KernelLinkRelation._renew
TALLY_NAMES = (*LK.TALLY, "rows", "count", "queued")


def counted(self, *a, **kw):
    n = renew(self, *a, **kw)
    told.append(dict(n, rows=self.rows, count=self.count, queued=self.queued, **getattr(self, "told", {})))
    return n


LK.KernelLinkRelation._renew = counted
N, free, reports = int(P["frames"]), [], []
for k in range(3, 3 + N):
    room.place(placed(k)); wait(); t = time.perf_counter()
    reports.append(R.coupling.update()[0]); wait(); free.append(1e3 * (time.perf_counter() - t))
print(f"update as it runs: median {np.median(free):.1f} ms, least {min(free):.1f}, most {max(free):.1f} over {N} frames; device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
counts = told[-N:]
print("counts, medians: " + ", ".join(f"{name} {int(np.median([c[name] for c in counts])):,}" for name in counts[-1]))
print("reports, medians: " + ", ".join(f"{name} {int(np.median([r[name] for r in reports])):,}" for name in reports[-1]))
WRAP = ((LC.LinkCoupling, ("update",)), (LK.KernelLinkRelation, ("update", "_renew", "_pose", "_covers", "_finish", "_roots", "_room")), (EX.Exposure, ("update",)), (EX.ShapeCover, ("asked", "sample", "_points", "_on_meshes")),
        (SH.Shapes, ("follow",)), (RK.Group, ("place",)))
for owner, names in WRAP:
    for name in names:
        if name in owner.__dict__:
            setattr(owner, name, timed(owner.__dict__[name], f"{owner.__name__}.{name}"))
for cls, call in {Kernel: Kernel.__call__, RK.RayKernel: RK.RayKernel.__call__}.items():
    def launch(self, lanes, *a, call=call, kind="rays" if cls is RK.RayKernel else "kernel"):
        r = a[4] if self.name == "see" else a[-3] if self.name == "trace" else a[-2] if self.name in ("ask", "settle") and isinstance(a[-2], int) else None     # the round
        name = f"{kind} {self.name}" + ("" if r is None else f" round {r}" if self.name == "see" else f" round {min(r, 1)}{'+' * (r > 0)}")
        return timed(call, name)(self, lanes, *a)
    cls.__call__ = launch
rel.census = True
for k in range(3 + N, 3 + 2 * N):
    room.place(placed(k)); wait()
    R.coupling.update()
counts = told[-N:]
print("what the kernels did, medians: " + ", ".join(f"{name} {int(np.median([c.get(name, 0) for c in counts])):,}" for name in counts[-1] if name not in TALLY_NAMES))
whole = np.median([w for _, w in acc["LinkCoupling.update"]])
print(f"update with every step awaited: median {1e3 * whole:.1f} ms")
print("ms an update (sum over its calls, median over the frames): own / with what it calls; calls an update")
table = []
for name, rows in acc.items():
    per = len(rows) / N
    if per != int(per):
        table.append((name, 1e3 * sum(o for o, _ in rows) / N, 1e3 * sum(w for _, w in rows) / N, per))
        continue
    per = int(per)
    own, total = (np.median([sum(r[c] for r in rows[f * per:(f + 1) * per]) for f in range(N)]) for c in (0, 1))
    table.append((name, 1e3 * own, 1e3 * total, per))
for name, own, total, per in sorted(table, key=lambda x: -x[2]):
    if total >= .05:
        print(f"  {name:34s} {own:8.2f} {total:8.2f}   {per:5.1f}")
sys.stdout.flush()
dining.end()
