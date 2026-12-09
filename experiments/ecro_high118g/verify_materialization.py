"""Identical-sample execution comparison before using explicit evaluation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from diagnose118g import F, T, args_for, collision_pairs, pack, seed, table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grouped", action="store_true")
    grouped = ap.parse_args().grouped
    scene = "bmw"
    xml, cameras, previous = args_for(scene)
    lr, _ = F.load_scene(scene, xml, cameras)
    pointers = T.mi.ShapePtr(lr.scene.shapes())
    checkpoint = Path.home() / "rest_high118g/results/bmw"
    geometry = pack(checkpoint / "geometry.npz")
    chosen = pack(checkpoint / "query_index.npz")["index"]
    query = {k: v[chosen] for k, v in pack(previous/"queries.npz").items() if k != "keys"}
    observed = {k[4:]: v for k, v in geometry.items() if k.startswith("obs_")}
    timings, values = [], []
    for eager in (False, True):
        tick = time.perf_counter()
        sd = seed(scene, 0, 0, 0, 0)
        spp = 256 if grouped else 64
        options = {"group": 4 if eager else 1} if grouped else {"materialize": eager}
        bank = table(lr, pointers, geometry, spp, sd, **options)
        paths = collision_pairs(lr, query, observed, geometry, pointers, spp, sd+50, **options)
        timings.append(time.perf_counter()-tick)
        values.append((bank, paths))
    delta = {}
    equivalent = True
    for label, a, b in zip(("rgb", "support_counts", "position_sums", "pair_ids", "pair_rgb", "pair_stats"),
                           (*values[0][0], *values[0][1]), (*values[1][0], *values[1][1])):
        delta[label] = dict(max_abs=float(np.abs(a-b).max(initial=0.)),
                            relative_l1=float(np.abs(a-b).sum()/max(np.abs(a).sum(), 1e-30)))
        if label in ("support_counts", "pair_ids", "pair_stats"):
            equivalent &= np.array_equal(a, b)
        else:
            equivalent &= delta[label]["relative_l1"] <= 1e-6
    print(json.dumps(dict(seconds=timings, differences=delta, speedup=timings[0]/timings[1],
                          grouped=grouped, equivalent=equivalent), indent=2))
    assert equivalent


if __name__ == "__main__":
    main()
