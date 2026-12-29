"""links_probe.py [leaves=N]: what the rays of the links of the Dining Room cost by themselves: the segments of leaves with a moved surface at one end and of leaves between surfaces that
stand, traced one leaf a lane, several leaves a lane, one ray a lane, as numbers without the tables, with idle lanes between the others, in the order of the rows and shuffled, against the
moved meshes or the standing ones alone, and with the work of a round's ``ask`` in the same kernel. ms a launch (median of 5, awaited), rays a second, and how many rays something stops."""
import json
import sys
import time
from pathlib import Path

import dining                                                           # first
import numpy as np
import torch
from coflo.physical.cuda_kernel import Program
from coflo.physical.ray_kernel import Group, ray_kernel
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of

P = dict(leaves=1 << 21, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1))
P.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[1:])})
wait = torch.cuda.synchronize
room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=P["links"], reconstructor=None)
rel, car = R.coupling.rel, room.carrier
for k in range(2):
    room.place(path_of(k, 40)); R.coupling.update(); wait()
probe = Program(Path(__file__).with_suffix(".cu"))
given = lambda s: probe.struct(s._declared.name, **s._given)
patches, rules, shapes, meshes = given(rel._patches), given(rel._rules), given(rel.shapes.given), given(rel._meshes)
moving = torch.zeros(len(car.specs), dtype=torch.bool, device="cuda")
moving[[car.index[n] for names, _, _ in dining.moves() for n in names]] = True
codes = rel.codes[:rel.rows]
live = codes[:, 0] != -1
rp, sp = (torch.where(live, (codes[:, k] >> 15) & 0xffff, 0).long() for k in (0, 1))
ends = moving[car.patch_surface[rp]].long() + moving[car.patch_surface[sp]].long()
torch.manual_seed(3)


def some(mask, n):
    rows = torch.nonzero(mask)[:, 0]
    return rows[torch.randperm(len(rows), device="cuda")[:n]].sort().values.to(torch.int32).contiguous()


lists = dict(moved=some(live & (ends == 1), P["leaves"]), standing=some(live & (ends == 0), P["leaves"]))
shoot, one, given_rays = (ray_kernel(probe, name) for name in ("shoot", "shoot_one", "shoot_given"))
S = 16


def clock(name, launch, rays=None):
    told = torch.zeros(2, dtype=torch.int32, device="cuda")
    launch(told); wait()
    times = []
    for _ in range(5):
        told.zero_(); wait(); t = time.perf_counter()
        launch(told); wait(); times.append(1e3 * (time.perf_counter() - t))
    n, hit = told.tolist()
    n = n or rays
    print(f"  {name:58s} {np.median(times):7.2f} ms  {n / 1e6:6.2f} M rays, {100 * hit / max(n, 1):5.1f} % stopped, {n / np.median(times) / 1e6:6.2f} G rays/s")


sub = lambda keep: (lambda b: probe.struct("Shapes", **dict(rel.shapes.given._given, meshes=b)))(keep)
meshed = rel.shapes._meshed
is_moving = [bool(moving[rel.shapes.shapes[b][1]]) for b in meshed]
square = torch.eye(4, dtype=torch.float64).repeat(len(meshed), 1, 1)
square[:, :3] = rel.shapes.into[meshed]
out = torch.linalg.inv(square)[:, :3]
groups = {}
for name, keep in (("the moved meshes alone", is_moving), ("the standing meshes alone", [not m for m in is_moving])):
    g = Group(m for m, k in zip(rel.shapes.meshes.meshes, keep) if k)
    g.place(out[torch.tensor(keep)])
    groups[name] = g
for which, rows in lists.items():
    n = len(rows)
    print(f"{n:,} leaves with {'a moved surface at one end' if which == 'moved' else 'both surfaces standing'}")
    clock("all segments, one leaf a lane", lambda told: shoot(n, patches, rules, shapes, meshes, rel.codes, rows, 1, 0, 0, told))
    clock("all segments, four leaves a lane", lambda told: shoot(n // 4, patches, rules, shapes, meshes, rel.codes, rows, 4, 0, 0, told))
    clock("all segments, one ray a lane", lambda told: one(n * S, patches, rules, shapes, rel.codes, rows, told), n * S)
    start, way = (torch.empty((n * S, 3), dtype=torch.float32, device="cuda") for _ in range(2))
    probe.rays(n * S, patches, rules, rel.codes, rows, start, way); wait()
    clock("all segments as numbers, one ray a lane", lambda told: given_rays(n * S, shapes, start, way, told), n * S)
    for name, g in groups.items():
        clock(f"  the same against {name}", lambda told: given_rays(n * S, sub(g.handle), start, way, told), n * S)
    order = torch.randperm(n * S, device="cuda")
    start, way = start[order].contiguous(), way[order].contiguous()
    clock("  the same, shuffled", lambda told: given_rays(n * S, shapes, start, way, told), n * S)
    del start, way, order
    clock("all segments, one leaf a lane, every second lane idle", lambda told: shoot(n, patches, rules, shapes, meshes, rel.codes, rows, 1, 1, 0, told))
    clock("all segments, one leaf a lane, three of four lanes idle", lambda told: shoot(n, patches, rules, shapes, meshes, rel.codes, rows, 1, 3, 0, told))
    clock("all segments, one leaf a lane, lanes 32..63 of 64 idle", lambda told: shoot(n, patches, rules, shapes, meshes, rel.codes, rows, 1, 32, 0, told))
    shuffled = rows[torch.randperm(n, device="cuda")].contiguous()
    clock("all segments, one leaf a lane, leaves shuffled", lambda told: shoot(n, patches, rules, shapes, meshes, rel.codes, shuffled, 1, 0, 0, told))
    clock("as a round asks (term, closed forms first), one leaf a lane", lambda told: shoot(n, patches, rules, shapes, meshes, rel.codes, rows, 1, 0, 1, told))
    clock("as a round asks, four leaves a lane", lambda told: shoot(n // 4, patches, rules, shapes, meshes, rel.codes, rows, 4, 0, 1, told))
sys.stdout.flush()
dining.end()
