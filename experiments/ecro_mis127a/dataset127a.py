"""dataset127 with the qualified evaluation predictor as validation targets (protocol127a.json datasets).

Identical to dataset127.materialize (training banks, 64 proposals, configurations, seeds, sources, item format, A0 / A1 pairing
use the dataset127 functions and constants) except that a validation item takes f2 / fhF from the qualified half 0 and f2b / fhFb
from half 1 of ladder127a (accepted-count-weighted pool at the panel's final tier, float32), times the frozen brightness scale.

    python dataset127a.py ROOT PRIOR SCENE [--full] [--arms nee,mis] [--workers N]
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ecro_mis127"))
import dataset127 as D  # noqa: E402
import ladder127a as L  # noqa: E402
from scene127 import digest, save  # noqa: E402
from area127 import T  # noqa: E402


def materialize(root, prior, kind, full=False, arms=("nee", "mis"), workers=D.WORKERS):
    home = root/kind
    ladder = json.loads((home/"ladder.json").read_text())
    assert ladder["validation"] == "VALIDATION_QUALIFIED" or D.SEED_OFFSET, ladder["validation"]
    dst = home/("full" if full else "probe")
    dst.mkdir(exist_ok=True)
    xml = str(home/"scene.xml")
    geo = home/"geometry.npz"
    if not geo.exists():
        D.geometry(T.L3.LR3(xml), geo)
    with np.load(geo) as z:
        n = len(z["pc"])
    dim = (n, T.P.NB, 3)
    src = home/"sources"
    src.mkdir(exist_ok=True)
    for arm in arms:
        c = dst/arm
        for sp in ("train", "val"):
            (c/sp).mkdir(parents=True, exist_ok=True)
        D.weak_link(geo, c/"geometry.npz")
    val = dst/"validation"
    (val/"val").mkdir(parents=True, exist_ok=True)
    D.weak_link(geo, val/"geometry.npz")
    train_n = 128 if full else 12
    val_n = 16 if full else 4
    layout = {sp: D.configurations(kind, sp, n_) for sp, n_ in (("train", train_n), ("val", val_n))}
    save(dst/"split_config.json", layout)
    work = home/"banks"
    work.mkdir(exist_ok=True)
    domain = 1280000000+1000000*(kind == "lr3")
    jobs = [("source", str(src/f"source_{i:02d}.npz"), i, D.SOURCE_SAMPLES, 1279250000+D.SEED_OFFSET+i) for i in range(20)]
    tb = lambda arm, item, j, p: (str(work/f"{arm}_{item:03d}_{j}.npz"), p, D.TRAIN_SPP, D.SEED_OFFSET+domain+item*10+j, arm)
    jobs += [("bank", *tb(arm, item, j, c["panel"])) for item, config in enumerate(layout["train"])
             for j, c in enumerate(config) for arm in arms]
    D.produce(xml, jobs, workers)
    val_panels = sorted({c["panel"] for config in layout["val"] for c in config})
    halves = {}
    for p in val_panels:
        tier = ladder["final_tier"][str(p)]
        halves[p] = [L.pool_chunks(L.half_records(home.parent, prior, kind, p, h, tier)) for h in (0, 1)]
    for item, config in enumerate(layout["val"]):
        target = val/"val"/f"g{item:03d}.npz"
        if not target.exists():
            s = []
            fields = {key: [] for key in ("f2", "fhF", "f2b", "fhFb")}
            for c in config:
                p, v = c["panel"], c["scale"]
                s.append(D.encoded(src, p)*v)
                for suffix, h in (("", 0), ("b", 1)):
                    fields["f2"+suffix].append((halves[p][h]["f2"].reshape(dim)*v).astype(np.float32))
                    fields["fhF"+suffix].append((halves[p][h]["fhF"].reshape(dim)*v).astype(np.float32))
            D.save_plain(target, s=np.stack(s), **{k: np.stack(v) for k, v in fields.items()},
                         emitters=json.dumps(config), K_star=96)
        for arm in arms:
            D.weak_link(target, dst/arm/"val"/target.name)
    for item, config in enumerate(layout["train"]):
        for arm in arms:
            file = dst/arm/"train"/f"g{item:03d}.npz"
            if file.exists():
                continue
            t2 = []; th = []; s = []; counts = []
            for j, c in enumerate(config):
                p, v = c["panel"], c["scale"]
                path, _, spp, seed, a = tb(arm, item, j, p)
                b = D.load(path)
                assert int(b["seed"]) == seed and int(b["spp"]) == spp and str(b["arm"]) == a
                s.append(D.encoded(src, p)*v)
                t2.append(b["f2"].reshape(dim)*v)
                th.append(b["fhF"].reshape(dim)*v)
                counts.append(b["counts"].reshape(dim[:2]))
            D.save_plain(file, s=np.stack(s), f2=np.stack(t2), fhF=np.stack(th), counts=np.stack(counts),
                         emitters=json.dumps(config), K_star=96)
        if len(arms) == 2:
            paths = [dst/arm/"train"/f"g{item:03d}.npz" for arm in arms]
            with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
                for key in ("s", "counts", "emitters", "K_star"):
                    np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    groups = {x: {f.name: digest(f) for f in sorted((dst/x/"train").glob("*.npz"))} for x in arms}
    save(dst/"dataset.json", dict(geometry=digest(geo), splits=layout, arms=list(arms), paired=len(arms) == 2, train_hashes=groups,
                                  independent_validation_panel_count=len(val_panels),
                                  validation_predictor={str(p): dict(tier=ladder["final_tier"][str(p)],
                                                                     chunks=ladder["panels"][str(p)]["chunk_sha256"])
                                                        for p in val_panels},
                                  val_hashes={f.name: digest(f) for f in sorted((val/"val").glob("*.npz"))},
                                  sources={f.name: digest(f) for f in sorted(src.glob("source_*.npz"))}))
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("prior", type=Path)
    ap.add_argument("scene", choices=("bmw", "lr3"))
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--arms", default="nee,mis")
    ap.add_argument("--workers", type=int, default=D.WORKERS)
    a = ap.parse_args()
    materialize(a.root, a.prior, a.scene, a.full, tuple(a.arms.split(",")), a.workers)
