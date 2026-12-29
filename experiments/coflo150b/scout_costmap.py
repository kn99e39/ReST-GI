"""scout_costmap.py out.npz [small=0.04] [base=6] [spp=4]: what belongs to every patch of the Dining Room at one frame of the motion (profile_moving.path_of), for tables
of what a frame's cost scales with (scout_costmap_tables.py reads the file; nothing is tabulated here).

Per patch: area, surface, material group, kind of its chart in the atlas (uv, uv_part, uv_axis, geometry, packed; -1: no mesh), the triangle pieces it consists of,
whether its state is flat, whether it lies on a chain surface, whether it is among the smallest patches that hold 4 % of the area; the numbers of its incident and
outgoing state; the link leaves and entries it has as receiver and as sender, the entries by the level of their cells; the flux that leaves it in the composed state
X = q + G (per colour); from a camera pass with ``spp`` samples a pixel: the samples whose first hit lies on it, the samples that read the state on it, and what these
reads bring to the image. And for the pairs of kinds (flat, lobed by columns, lobed by direction nodes) of receiver and sender: their entries and the time of the
coupling's kernel on these entries alone."""

import json
import sys
import time

import dining                                                           # first
import numpy as np
import teach
import torch
from coflo.physical.cuda_kernel import Kernel
from coflo.physical.interop import index_torch, to_torch3
from coflo.training.global_training import load
from coflo.transport.lobes import Mirror
from coflo.transport.split_states import INCIDENT, OUTGOING, smallest_patches
from profile_moving import path_of
from scout_lib import apply_rows, camera_pass, read, senders

GENERATOR = "C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt"
P = dict(dict(small=None, base=6, spp=4), **{k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
wait, t0 = torch.cuda.synchronize, time.time()


def say(text):
    print(f"[{time.time() - t0:6.1f} s] {text}", flush=True)


def main():
    model, meta = load(GENERATOR)
    S = meta["settings"]
    room = dining.Room(512, 512, S["patch_size"], S["budget"], log=say).compile()
    r = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
    car, C = room.carrier, r.coupling
    NP, NB, split, rel = int(car.NP), int(car.NB), r.states.split, r.coupling.rel
    got, host = {}, lambda x: x.cpu().numpy()
    for k in range(int(P["base"]) - 3, int(P["base"])):
        room.place(path_of(k, 48)); r.update(); r.image(1, k); wait()
    room.place(path_of(int(P["base"]), 48))
    X, incident, chain, seen = senders(r)
    say(f"{NP} patches, {rel.count:,} entries, {rel.stats['leaves']:,} leaves")
    # ---- the patches
    got["area"], got["surface"], got["names"] = host(car.patch_area), host(car.patch_surface), np.array([s.shape_id for s in car.specs])
    got["group"], got["groups"] = host(room.groups.patch_group), np.array([f"{g['bsdf']}:{g['id']}" for g in room.groups.info])
    got["flat"], got["unread"], got["smallest"] = host(split.flat), host(r.chains.unread), host(smallest_patches(car, .04))
    got["centre"], got["received"] = host(room.centres()), host(seen["received"])
    kind, count, curved = (np.full(NP, -1, np.int64) for _ in range(3))
    local = host(torch.arange(NP, device="cuda") - torch.tensor(car.face_base, device="cuda")[car.patch_face])
    surface = got["surface"]
    charts = {}
    for i, spec in enumerate(car.specs):
        if spec.kind != "mesh":
            continue
        chart, rows = car._charts[i][0], np.flatnonzero(surface == i)
        g = local[rows] % chart.G
        if hasattr(chart, "p_kind"):
            kind[rows], count[rows], curved[rows] = host(chart.p_kind)[g], host(chart.p_cnt)[g], host(chart.p_curved)[g]
            charts[spec.shape_id] = dict(charts=int(chart.charts), patches=int(chart.G), sides=2 if chart.two_sided else 1, triangles=int(chart.triangles), area=float(chart.mesh_area),
                                         patch_size=float(chart.patch_size))
    got["chart_kind"], got["pieces"], got["curved"], got["charts"] = kind, count, curved, np.array(json.dumps(charts))
    numbers, operator = np.zeros((2, NP)), np.zeros(NP, np.int64)       # operator: 0 flat, 1 columns, 2 direction nodes (a mirror)
    for nodes, row in zip((INCIDENT, OUTGOING), numbers):
        row[host(split.flat_patches)] = nodes[0] ** 2 * 3
        for part in split.parts:
            row[host(part.patches)] += part.numbers(nodes[1]) * nodes[0] ** 2 * 3
    for part in split.parts:
        at = host(part.patches)
        operator[at] = np.maximum(operator[at], 2 if isinstance(part.op, Mirror) else 1)
    got["numbers"], got["operator"] = numbers, operator
    got["parts"] = np.array(json.dumps([dict(patches=len(p), numbers=int(p.op.numbers), leaving=int(p.op.leaving), mirror=isinstance(p.op, Mirror)) for p in split.parts]))
    # ---- leaves and entries
    data = rel.data[:rel.count]
    rp, sp = torch.div(data[:, 0], NB, rounding_mode="floor"), torch.div(data[:, 1], NB, rounding_mode="floor")
    count = lambda index, mask=None: host(torch.bincount((index if mask is None else index[mask]).long(), minlength=NP))
    got["as_receiver"], got["as_sender"] = count(rp), count(sp)
    level_r, level_s = data[:, 2] >> 16, data[:, 3] >> 16
    got["receiver_levels"] = np.stack([count(rp, level_r == l) for l in range(7)])
    got["sender_levels"] = np.stack([count(sp, level_s == l) for l in range(7)])
    leaf = rel.leaf
    got["leaves_as_receiver"], got["leaves_as_sender"] = count(leaf[0]), count(leaf[4])
    del leaf
    # ---- the flux that leaves a patch in the composed state
    bins, _ = teach.fluxes(X)
    got["flux"] = host(bins.sum(1).double())
    del bins
    # ---- the coupling's kernel by the kinds of its two patches
    op = torch.as_tensor(operator, dtype=torch.int8, device="cuda")
    pair = op[rp.long()] * 3 + op[sp.long()]
    del rp, sp
    spent, launch = [], Kernel.__call__

    def timed(self, lanes, *a):
        wait(); t = time.perf_counter()
        out = launch(self, lanes, *a)
        wait()
        if self.name == "apply":
            spent.append(time.perf_counter() - t)
        return out
    pairs = np.zeros((9, 3))
    Kernel.__call__ = timed
    for k in range(-1, 9):
        rows = data if k < 0 else data[pair == k].contiguous()
        times = []
        for _ in range(4 if len(rows) else 0):
            spent.clear()
            wait(); t = time.perf_counter()
            apply_rows(C, rows, X, chain.unread, incident)              # (written over: the card holds no third state)
            wait(); whole = time.perf_counter() - t
            times.append((sum(spent), whole))
        if k < 0:
            got["all_entries_ms"] = 1e3 * np.median(np.array(times), 0)
        elif len(rows):
            pairs[k] = len(rows), *(1e3 * np.median(np.array(times[1:]), 0))
        del rows
    Kernel.__call__ = launch
    got["pairs"] = pairs
    say("entries and kernel ms by (receiver, sender) kind: " + "; ".join(f"{'FCM'[k // 3]}<-{'FCM'[k % 3]} {int(n):,} {a:.1f}/{b:.1f}" for k, (n, a, b) in enumerate(pairs)) + f"; all {got['all_entries_ms']}")
    del data, pair
    # ---- the camera
    R = read(r, X, incident, chain)
    del X, incident
    spp, a = int(P["spp"]), r.adapter
    base, records, camera = camera_pass(r, spp, 1000)
    address = camera._addresses(records)
    if address is None:
        address = car.address(records["surface"], records["point"], records["direction"], records.get("prim"))[:3]
    patch, bins, q = address[0].long(), address[1], address[2]
    reads, light = torch.zeros(NP, dtype=torch.float64, device="cuda"), torch.zeros((NP, 3), dtype=torch.float64, device="cuda")
    material = records.get("material")
    for k in range(0, len(patch), 1 << 19):
        at = slice(k, k + (1 << 19))
        value = R.radiance(patch[at], bins[at], q[at], material=None if material is None else (material[0][at], material[1][at])).double() * records["weight"][at]
        reads.index_add_(0, patch[at], torch.ones(len(patch[at]), dtype=torch.float64, device="cuda"))
        light.index_add_(0, patch[at], value)
    pixels = base.shape[0]
    got["reads"], got["read_light"], got["samples"] = host(reads), host(light / (pixels * spp)), np.array(pixels * spp)
    H = camera.read(records, R)
    got["image_mean"], got["state_mean"] = host((base + H).mean(0)), host(H.mean(0))
    ray, _ = a.rays(7919, spp)
    si = a.scene.ray_intersect(ray)
    index = index_torch(a.shape_index(si))
    on = index < len(a.specs)
    hit = car.address(index[on], to_torch3(si.p)[on], -to_torch3(ray.d)[on], index_torch(si.prim_index)[on])[0]
    got["first_hits"], got["first_hits_elsewhere"] = host(torch.bincount(hit, minlength=NP)), np.array(int((~on).sum()))
    got["settings"] = np.array(json.dumps(dict(P, generator=GENERATOR, settings=S, entries=int(rel.count), leaves=int(rel.stats["leaves"]))))
    np.savez_compressed(sys.argv[1], **got)
    say(f"image mean {got['image_mean']}, state's part {got['state_mean']}, read light summed {got['read_light'].sum(0)}; {dining.bound()}")
    dining.end()


if __name__ == "__main__":
    main()
