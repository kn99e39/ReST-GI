"""WL142B, after the primary run (not part of the frozen protocol): the kept records of a selectively updated coupling
table that differ from the full re-trace. Builds the two coupling tables of run_edit_b.py for one arm, record seed and
edit (no source table, no states), finds the differing records and writes what each of them is:

    python diagnose_kept.py --arm C --seed 142002 --edit nudge --out results/coflo142b/diag1

For every differing record: its sender, its ray, its receiver endpoint in the rest table, the selectively updated table
and the fully re-traced table, the validity test's inputs (slab distances to the padded box of the moved object), the
clearance of the segment from the moved object's vertices, and the same record traced alone and inside a block of
neighbours in the rest scene, in a second instance of the rest scene, and in the edited scene.
"""
import argparse
import json
from pathlib import Path

import lib142b as B
from lib142b import L, np, torch
from coflo.transport import records as R

SHIFT = 7


def fields(table, rows, carrier):
    out = []
    for i in rows.tolist():
        p, b, q = int(table["patch"][i]), int(table["bin"][i]), [float(v) for v in table["q"][i]]
        row = dict(patch=p, bin=b, q=q, surface=int(table["surface"][i]), t=float(table["t"][i]), version=int(table["version"][i]))
        if p >= 0:
            dev = carrier.device
            x = carrier.rays(torch.tensor([p], device=dev), torch.tensor([b], device=dev), torch.tensor([q], dtype=R.DT, device=dev))[0][0]
            row.update(point=[float(v) for v in x], receiver_surface=carrier.specs[int(carrier.patch_surface[p])].shape_id)
        out.append(row)
    return out


def live(table):
    return {k: getattr(table, k) for k in ("patch", "bin", "q", "surface", "t", "version")}


def clearance(point, w, length, vertices):
    """Smallest distance from the segment to the vertices (world), and that vertex's parameter along the ray."""
    v = torch.as_tensor(vertices, dtype=R.DT, device=point.device) - point
    s = (v @ w).clamp(0.0, float(length))
    d = torch.linalg.norm(v - s[:, None] * w, dim=-1)
    k = int(d.argmin())
    return dict(distance=float(d[k]), along=float(s[k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="C")
    ap.add_argument("--seed", type=int, default=142002)
    ap.add_argument("--edit", default="nudge")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-address", type=int, default=1024)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--rows", default="", help="records to describe besides the differing ones (comma separated; to check this script)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fx0 = B.fixture(args.arm, "rest", args.resolution)
    car = fx0.carrier
    names = [s.shape_id for s in car.specs]
    res = dict(arm=args.arm, seed=args.seed, edit=args.edit, surfaces=names, tables={})
    fx = B.fixture(args.arm, args.edit, args.resolution)
    fx0b = B.fixture(args.arm, "rest", args.resolution)                   # a second instance of the rest scene
    moved = [names.index(n) for n in B.MOVED[args.edit]]
    for mode in ("address", "stored"):
        t = L.CouplingRecords(car, args.per_address, args.seed + SHIFT, rays=mode)
        t.build(fx0.adapter)
        rest = t.snapshot()
        counts = t.update(fx.adapter, fx.carrier)
        sel = t.snapshot()
        t.build(fx.adapter, fx.carrier)
        full = t.snapshot()
        cmp = L.compare(sel, full, fx.carrier)
        rows = cmp["rows"]
        if args.rows:
            rows = torch.cat([rows, torch.tensor([int(v) for v in args.rows.split(",")], device=rows.device)])
        kept = (sel["version"][rows.cpu()] == rest["revision"])
        entry = dict(update={k: v for k, v in counts.items()}, counts=L.table_counts(cmp), rows=rows.tolist(), kept=kept.tolist(), records=[])
        boxes = R._bounds(fx.adapter, fx.carrier, moved, 1e-3)
        for i in rows.tolist():
            index = torch.tensor([i], device=car.device)
            rec = dict(index=i, sender_patch=i // t.block, sender_surface=names[int(car.patch_surface[i // t.block])])
            if mode == "address":
                p, b, q = t.sender(index)
                rec.update(sender_bin=int(b[0]), sender_q=[float(v) for v in q[0]])
            rays = {}
            for tag, f in (("rest", fx0), ("edit", fx)):
                point, w = t._rays(f.carrier, index)
                rays[tag] = dict(origin=[float(v) for v in point[0]], direction=[float(v) for v in w[0]])
            rec["ray"] = rays
            rec["rest"], rec["selective"], rec["full"] = (fields(s, index, fx.carrier)[0] for s in (rest, sel, full))
            point, w = t._rays(fx.carrier, index)
            length = rest["t"][i].to(R.DT).clamp_max(R.FAR).to(car.device) + 2e-3
            lo, hi = boxes[0]
            a, b_ = (lo - point) / w, (hi - point) / w
            rec["validity_test"] = dict(box=[[float(v) for v in lo], [float(v) for v in hi]], length=float(length),
                                        near=float(torch.minimum(a, b_).amax(-1)[0]), far=float(torch.maximum(a, b_).amin(-1)[0]),
                                        meets=bool(R._segment_meets(point, w, length, boxes)[0]))
            rec["clearance"] = {}
            for name in B.MOVED[args.edit]:
                v = np.asarray(B.OBJECTS[name][0], dtype=np.float64)
                for tag in ("rest", args.edit):
                    m = np.asarray(B.POSES[tag][name], dtype=np.float64)
                    rec["clearance"][f"{name}_{tag}"] = clearance(point[0], w[0], length, v @ m[:3, :3].T + m[:3, 3])
            # the record traced again: alone and inside a block of its neighbours, in three scenes
            again = {}
            for tag, f in (("rest_scene", fx0), ("rest_scene_second_instance", fx0b), ("edit_scene", fx)):
                for label, idx in (("alone", index), ("block", torch.arange(max(0, i - 4096), min(t.count, i + 4096), device=car.device))):
                    t.restore(full)
                    t._trace(f.adapter, f.carrier, idx)
                    again[f"{tag}_{label}"] = fields(live(t), index, f.carrier)[0]
            t.restore(full)
            rec["again"] = again
            entry["records"].append(rec)
        res["tables"][mode] = entry
        print(mode, json.dumps(entry), flush=True)
        del t, rest, sel, full
        L.release()
    (out / f"kept_{args.arm}_{args.seed}_{args.edit}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
