"""Replay the exact old PCG lanes of a high-variance address on the serial path."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnose118g import F, T, args_for, pack, table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("address", type=int)
    args = ap.parse_args()
    xml, cameras, _ = args_for("bmw")
    lr, _ = F.load_scene("bmw", xml, cameras)
    ptrs = T.mi.ShapePtr(lr.scene.shapes())
    a = pack(args.checkpoint.parent / "geometry.npz")
    old = pack(args.checkpoint)
    i = args.address
    row = {k: a[k][i:i+1] for k in ("parent", "bin", "object", "start", "end", "side")}
    row.update({k: a[k] for k in ("prim", "uv", "cdf")})
    rgb, acceptance, _ = table(lr, ptrs, row, int(old["spp"]), int(old["seed"]), focus=(len(a["parent"]), i))
    old_rgb = old["value"][:, i]
    new_rgb = rgb[:, 0]
    rel = np.abs(old_rgb-new_rgb).sum()/np.abs(old_rgb).sum()
    equal = np.array_equal(acceptance[:, 0], old["metrics"][:, i])
    print(json.dumps(dict(address=i, native_parent=int(row["parent"][0]), bin=int(row["bin"][0]),
                          checkpoint=args.checkpoint.name, total_spp=int(old["spp"]),
                          archived_rgb=old_rgb.tolist(), serial_rgb=new_rgb.tolist(), counts_equal=equal,
                          relative_l1=float(rel)), indent=2))
    assert rel <= 1e-6 and equal
