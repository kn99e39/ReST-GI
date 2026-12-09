"""Identical-sample execution comparison before using explicit evaluation."""

import json
import time
from pathlib import Path

import numpy as np

from diagnose118g import F, T, args_for, collision_pairs, pack, seed, table


def main():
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
        bank = table(lr, pointers, geometry, 64, sd, materialize=eager)
        paths = collision_pairs(lr, query, observed, geometry, pointers, 64, sd+50, materialize=eager)
        timings.append(time.perf_counter()-tick)
        values.append((bank, paths))
    delta = {}
    for label, a, b in zip(("rgb", "support_counts", "position_sums", "pair_ids", "pair_rgb", "pair_stats"),
                           (*values[0][0], *values[0][1]), (*values[1][0], *values[1][1])):
        delta[label] = dict(max_abs=float(np.abs(a-b).max(initial=0.)),
                            relative_l1=float(np.abs(a-b).sum()/max(np.abs(a).sum(), 1e-30)))
        if label in ("support_counts", "pair_ids", "pair_stats"):
            np.testing.assert_array_equal(a, b)
        else:
            assert delta[label]["relative_l1"] <= 1e-6
    print(json.dumps(dict(seconds=timings, differences=delta, speedup=timings[0]/timings[1]), indent=2))


if __name__ == "__main__":
    main()
