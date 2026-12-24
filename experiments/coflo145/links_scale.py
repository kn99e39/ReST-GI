"""WL145 development probe (not a protocol): cost of the selective update of the link relation as the scene grows.

A closed room of 6 x 6 x 2.4 m (wall patches of 0.5 m) holds N objects on a 4 x 4 grid of slots (boxes of 0.7 m on the
floor and spheres of radius 0.4 m, alternating). One object is moved inside its slot; the relation is updated in
place and compared, entry by entry, with a relation built from nothing at the new pose.

    python links_scale.py <out.json> [--objects 2 4 8 16] [--repeat 2]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec                 # noqa: E402
import links_blocks as K                                                        # noqa: E402

W, D, H = 6., 6., 2.4
SLOTS = [(-1.8 + 1.2 * (k % 4), -1.8 + 1.2 * (k // 4)) for k in (5, 10, 0, 15, 3, 12, 6, 9, 1, 14, 7, 8, 2, 13, 4, 11)]


def rect(centre, u, v, hu, hv):
    m = np.eye(4)
    u, v = np.asarray(u, float), np.asarray(v, float)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = hu * u, hv * v, np.cross(u, v), centre
    return m


def turn(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def placed(kind, x, y, angle, lift=0.):
    """Object-to-world of object ``kind`` in a slot: a box of half size 0.35 on the floor, a sphere of radius 0.4."""
    m = np.eye(4)
    size = .35 if kind == "box" else .4
    m[:3, :3] = turn(angle) * size
    m[:3, 3] = (x, y, size + .01 + lift)
    return m


def scene(n, seed=145900):
    rng = np.random.default_rng(seed)
    walls = [("floor", rect((0, 0, 0), (1, 0, 0), (0, 1, 0), W / 2, D / 2)), ("ceiling", rect((0, 0, H), (1, 0, 0), (0, -1, 0), W / 2, D / 2)),
             ("left", rect((-W / 2, 0, H / 2), (0, 1, 0), (0, 0, 1), D / 2, H / 2)), ("right", rect((W / 2, 0, H / 2), (0, -1, 0), (0, 0, 1), D / 2, H / 2)),
             ("front", rect((0, -D / 2, H / 2), (-1, 0, 0), (0, 0, 1), W / 2, H / 2)), ("back", rect((0, D / 2, H / 2), (1, 0, 0), (0, 0, 1), W / 2, H / 2))]
    specs = [SurfaceSpec(name, "rect", tuple(m.reshape(-1).tolist()), .5) for name, m in walls]
    objects = []
    for k in range(n):
        kind = "box" if k % 2 == 0 else "sphere"
        x, y = SLOTS[k]
        angle = float(rng.uniform(0, math.pi / 2))
        lift = 0. if kind == "box" else float(rng.uniform(0, .6))
        m = placed(kind, x, y, angle, lift)
        objects.append((f"{kind}{k}", kind, x, y, angle, lift))
        specs.append(SurfaceSpec(f"{kind}{k}", kind, tuple(m.reshape(-1).tolist()), .35 if kind == "box" else .27))
    return specs, objects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--objects", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--setting", default="1.0,6,2,1,4.0,2")
    ap.add_argument("--fused", action="store_true", help="the Dr.Jit kernels of links_fused.py")
    a = ap.parse_args()
    p = a.setting.split(",")
    cfg = dict(eps=float(p[0]), max_level=int(p[1]), vis_level=int(p[2]), r0=int(p[3]), eps_r=float(p[4]), max_r=int(p[5]), keys=True)
    rows = []
    for n in a.objects:
        specs, objects = scene(n)
        car = SurfaceCarrier(specs, device="cuda")
        tables = K.Elements(car, max(cfg["max_level"], cfg["vis_level"]))
        if a.fused:
            from links_fused import FusedLinks
            build = lambda: FusedLinks(car, tables=tables, chunk=1 << 21, **cfg)
            build()                                                     # compiles the kernels of this blocker count
        else:
            build = lambda: K.BlockLinks(car, tables=tables, **cfg)
        rel, seconds = None, []
        for _ in range(a.repeat):                                       # one relation alive at a time
            del rel
            rel = build()
            seconds.append(round(rel.seconds, 4))
        base = dict(objects=n, patches=int(car.NP), **rel.stats, full_s=seconds)
        for name, kind, x, y, angle, lift in objects[:2]:               # the first box and the first sphere
            old = np.array(car._matrices[car.index[name]][0].cpu())
            car.set_pose(name, placed(kind, x + .15, y + .10, angle + .4, lift))
            counts = rel.update()
            row = dict(base, moved=name, update_s=round(rel.seconds, 4), update_times={k: round(v, 4) for k, v in rel.times.items()},
                       **{f"update_{k}": v for k, v in counts.items()})
            again, seconds = None, []
            for _ in range(a.repeat):
                del again
                again = build()
                seconds.append(round(again.seconds, 4))
            ok, diff = K.same_entries(rel, again)
            row.update(full_at_target_s=seconds, same_as_full_rebuild=ok, differing=diff)
            del again
            car.set_pose(name, old)
            back = rel.update()
            row.update(update_back_s=round(rel.seconds, 4), update_back_times={k: round(v, 4) for k, v in rel.times.items()},
                       share_of_full=round(min(row["update_s"], rel.seconds) / min(row["full_at_target_s"]), 4),
                       entries_kept_share=round(counts["entries_kept"] / counts["entries"], 4))
            rows.append(row)
            print(json.dumps(row), flush=True)
        del rel, tables, car
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(dict(setting=a.setting, fused=a.fused, room=(W, D, H), rows=rows, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30),
                                      indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
