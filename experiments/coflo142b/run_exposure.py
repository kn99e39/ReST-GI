"""WL142B Amendment 3 (worklog 142B, section 17): how often a selectively updated table differs from its full re-trace.

    python run_exposure.py --arm C --out results/coflo142b/amend3

More record seeds than the primary run, tables only (source table and coupling table with kept rays; no states, no
images, no evaluated-ray table). Per seed and edit: the rest tables are updated selectively and, separately, traced in
full at the edited state, and compared. Every differing record is written with its endpoints in both tables.
Output: <out>/exposure_<arm>.json.
"""
import argparse
import json
import time
from pathlib import Path

import lib142b as B
from lib142b import L, torch

SEEDS = (142011, 142012, 142013, 142014, 142015, 142016)
SHIFT = 7


def describe(rows, sel, full, rest_revision, car, names, block):
    out = []
    for i in rows.tolist()[:256]:
        d = dict(index=i, kept=bool(int(sel["version"][i]) == rest_revision))
        if block:
            d["sender_surface"] = names[int(car.patch_surface[i // block])]
        for tag, snap in (("selective", sel), ("full", full)):
            s = int(snap["surface"][i])
            d[tag] = dict(patch=int(snap["patch"][i]), surface=names[s] if 0 <= s < len(names) else s, t=float(snap["t"][i]))
        d["same_surface_and_distance"] = bool(d["selective"]["surface"] == d["full"]["surface"] and d["selective"]["t"] == d["full"]["t"])
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(B.ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-address", type=int, default=1024)
    ap.add_argument("--source-launches", type=int, default=8)
    ap.add_argument("--source-packets", type=int, default=22)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fx0 = B.fixture(args.arm, "rest", args.resolution)
    car = fx0.carrier
    names = [s.shape_id for s in car.specs]
    fxs = {e: B.fixture(args.arm, e, args.resolution) for e in B.EDITS}
    res = dict(arm=args.arm, patches=int(car.NP), rows=[])
    for seed in (int(s) for s in args.seeds.split(",")):
        t_seed = time.time()
        src = L.SourceRecords(car, 1 << args.source_packets, args.source_launches, seed)
        cpl = L.CouplingRecords(car, args.per_address, seed + SHIFT, rays="stored")
        src.build(fx0.adapter)
        cpl.build(fx0.adapter)
        rest = dict(source=src.snapshot(), coupling=cpl.snapshot())
        for edit in B.EDITS:
            fx = fxs[edit]
            row = dict(seed=seed, edit=edit)
            for name, table in (("source", src), ("coupling", cpl)):
                table.restore(rest[name])
                counts = table.update(fx.adapter, fx.carrier)
                sel = table.snapshot()
                table.build(fx.adapter, fx.carrier)
                full = table.snapshot()
                cmp = L.compare(sel, full, fx.carrier)
                rows = cmp["rows"].cpu()
                kept = sel["version"][rows] == rest[name]["revision"]
                row[name] = dict(records=table.count, traced=counts["traced"], identical=cmp["identical"], same_point=cmp["same_point"],
                                 different=cmp["different"], kept_different=int(kept.sum()), traced_different=int((~kept).sum()),
                                 details=describe(rows, sel, full, rest[name]["revision"], car, names, cpl.block if name == "coupling" else 0))
                del sel, full, cmp
            res["rows"].append(row)
            print(args.arm, seed, edit, json.dumps({k: {x: row[k][x] for x in ("different", "kept_different", "traced_different")} for k in ("source", "coupling")}), flush=True)
            (out / f"exposure_{args.arm}.json").write_text(json.dumps(res, indent=1))
        for name, table in (("source", src), ("coupling", cpl)):
            table.restore(rest[name])
        del src, cpl, rest
        L.release()
        print(args.arm, seed, "done", round(time.time() - t_seed, 1), "s", flush=True)


if __name__ == "__main__":
    main()
