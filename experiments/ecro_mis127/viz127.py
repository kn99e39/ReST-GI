"""Post hoc reviewer visualisation of the WL127 pilot target tables (non-evidence; written after the pilot outcome).

For each scene, pilot panel (0, 5) and camera (BMW27 views 0 / 2 / 3, LR3 scene sensor 0) this renders:
- an independent physical camera Balance MIS reference, two halves of 512 spp, through the unchanged render127.physical;
- native frame9 readouts, through the unchanged render127.frame, of the stored pilot banks: the pooled 2 x 512 MIS
  predictor, each 512-proposal half, and the first 64-proposal NEE and MIS replicas, each as its Single Flight and its
  Global table.

All readouts of one (panel, view) share the frame9 camera samples, so their differences are table differences. No bank is
generated or changed. The seeds are disjoint from every WL127 evidence stream. Nothing here enters a WL127 decision.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from area127 import T
from render127 import BMW_VIEWS, CAM_PATH, RES, frame, physical
from scene127 import activate_scene_light, digest, save

PANELS = (0, 5)
BASE = 1297700000          # disjoint from evidence seeds (1277…, 1278…, 1279…, 128x…, 1289…)
REF_SPP = 512              # per physical half (two halves), as render127


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("f2", "fhF", "counts", "seed", "spp", "arm")}


def pooled(a, b):
    ca, cb = a["counts"][:, None], b["counts"][:, None]
    return {k: ((a[k] * ca + b[k] * cb) / np.maximum(ca + cb, 1)).astype(np.float32) for k in ("f2", "fhF")}


def run(root, out, kind, views, panels, probe):
    home = root / kind
    lr = T.L3.LR3(str(home / "scene.xml"))
    shape = (lr.N, T.P.NB, 3)
    if kind == "bmw":
        cams = list(json.loads(CAM_PATH.read_text())["cameras"].values())
        cams = [(i, T.L3.sensor(cams[i], RES)) for i in views]
    else:
        cams = [(0, lr.scene.sensors()[0])]
    target = out / ("probe" if probe else "") / kind
    target.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        activate_scene_light(lr, panel)
        src = home / f"pilot_panel{panel:02d}"
        banks = {name: load(src / f"{name}.npz") for name in ("reference_0", "reference_1", "nee_0", "mis_0")}
        sources = dict(predictor_pooled=pooled(banks["reference_0"], banks["reference_1"]),
                       predictor_half0=banks["reference_0"], predictor_half1=banks["reference_1"],
                       nee64=banks["nee_0"], mis64=banks["mis_0"])
        # Single Flight (f2) and Global (fhF) are read separately; frame9 is linear in the table with common camera
        # samples, so the whole-table readout is their sum.
        tables = {f"{name}_{part}": record[key] for name, record in sources.items()
                  for part, key in (("single", "f2"), ("global", "fhF"))}
        for view, sensor in cams:
            path = target / f"panel{panel:02d}_view{view}.npz"
            if path.exists():
                continue
            offset = BASE + (kind == "lr3") * 10000 + 100 * panel + 10 * view
            tick = time.perf_counter()
            refs = np.asarray([physical(lr, sensor, offset + r, REF_SPP) for r in range(2)], np.float32)
            ref_seconds = time.perf_counter() - tick
            images, seconds = {}, {}
            for name, table in tables.items():
                tick = time.perf_counter()
                images[name] = frame(lr, table.reshape(shape), sensor, offset + 5).astype(np.float32)
                seconds[name] = time.perf_counter() - tick
                if probe:
                    break
            T.save(path, physical=refs, **images)
            save(target / f"panel{panel:02d}_view{view}.json",
                 dict(scene=kind, panel=panel, view=view, res=list(RES), physical_spp_per_half=REF_SPP,
                      physical_seconds=ref_seconds, frame_seconds=seconds,
                      bank_sha256={n: digest(src / f"{n}.npz") for n in banks},
                      bank_seeds={n: int(b["seed"]) for n, b in banks.items()}, seed_offset=offset, probe=probe))
            print("VIZ", kind, panel, view, round(ref_seconds, 1), {k: round(v, 1) for k, v in seconds.items()}, flush=True)
            if probe:
                return


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("scene", choices=("bmw", "lr3"))
    ap.add_argument("--probe", action="store_true", help="one panel / view, one readout: timing check only")
    a = ap.parse_args()
    run(a.root, a.out, a.scene, BMW_VIEWS, PANELS, a.probe)
