"""Records of WL145: python build_records.py --out DIR --split train|val|test --count N [--worker i --workers n]"""
import argparse, time
from pathlib import Path
import lib145 as B
from lib145 import torch

SPLITS = dict(train=(145100, 145000000), val=(145200, 145400000), test=(145300, 145600000))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--split", required=True, choices=tuple(SPLITS)); ap.add_argument("--count", type=int, required=True)
ap.add_argument("--launches", type=int, default=16); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--workers", type=int, default=1)
a = ap.parse_args()
pose_seed, seed0 = SPLITS[a.split]
names = B.add_placements(a.split, a.count, pose_seed)
if a.split == "test":
    names = ["rest", *B.L.EDITS] + names               # the poses of WL142 and held random placements
out = Path(a.out) / a.split
out.mkdir(parents=True, exist_ok=True)
room = B.Room()
for i, name in enumerate(names):
    path = out / f"{name}.pt"
    if i % a.workers != a.worker or path.exists():
        continue
    t = time.time()
    fx, d = room.inputs(name, seed0 + 1000 * i, (1 << 22, a.launches))
    t1 = time.time()
    y = room.target(fx, seed0 + 1000 * i, (1 << 22, a.launches))
    d["target"] = (B.SCALE * y).to(torch.float16).cpu()
    if a.split != "train":                              # a second, independent estimate: the target's own noise
        d["again"] = (B.SCALE * room.target(fx, seed0 + 1000 * i + 500, (1 << 22, a.launches))).to(torch.float16).cpu()
    tmp = path.with_suffix(".tmp"); torch.save(d, tmp); tmp.replace(path)
    print(name, "inputs", round(t1 - t, 1), "target", round(time.time() - t1, 1), "max", float(y.max()), flush=True)
    del fx, d, y
    B.L.release()
