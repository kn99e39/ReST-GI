"""WL141A E1: synthetic controls (protocol section of the worklog). Writes controls.json.

    python run_controls.py --out DIR [--only PREFIX,PREFIX]

Per control: the regime the unwrap lands in (kinds of charts, reasons for UV left out), the WL141 contract checks
(C1 determinism, C2 round trip, C3 area, C4 measure, C5 / C6 rigid edits, C7 ownership) on the atlas arm U, the
geometric quality of U against the WL141 candidate C at the same patch size, and the field witness (field A).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import lib141a as L
import controls141a as K
from lib141a import RF, R


def stacked_check(car):
    """U7: points with the same UV on the two stacked islands have different addresses."""
    chart = L.chart_of(car)
    g = torch.Generator(device=L.DEV).manual_seed(41)
    n = 20_000
    x = torch.rand((n, 2), dtype=L.DT, generator=g, device=L.DEV) * torch.tensor([0.5, 1.0], dtype=L.DT, device=L.DEV)
    x = x * 0.98 + 0.01 * torch.tensor([0.5, 1.0], dtype=L.DT, device=L.DEV)
    left = torch.cat((x, torch.zeros(n, 1, dtype=L.DT, device=L.DEV)), 1)
    right = left.clone()
    right[:, 0] = 1.0 - left[:, 0]                       # the mirrored point: same UV on the other island
    m = car._matrices[0][0]
    to_world = lambda p: p @ m[:3, :3].T + m[:3, 3]
    srf = torch.zeros(n, dtype=torch.long, device=L.DEV)
    pa = car.locate(srf, to_world(left))[0]
    pb = car.locate(srf, to_world(right))[0]
    return dict(pairs=n, same_patch=int((pa == pb).sum()), charts=int(chart.charts),
                patches_left=int(len(torch.unique(pa))), patches_right=int(len(torch.unique(pb))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "controls.json"
    results = {}
    for number, (name, fx) in enumerate(K.controls().items()):
        if args.only and not any(name.startswith(o) for o in args.only.split(",")):
            continue
        t0 = time.time()
        rng = np.random.default_rng([1411, number])
        base = RF.random_pose(rng, fx["scale"])
        row = dict(triangles=int(sum(len(m[1]) for _, m, _ in fx["surfaces"])), patch_size=fx["size"], expect=fx["expect"],
                   has_uv=fx["surfaces"][0][1][3] is not None)
        row["C1"], car = L.determinism(fx, L.ATLAS, base, rng)
        r = dict(L.contract(fx, car, L.ATLAS, base, np.random.default_rng([14110, number])))
        r["quality"] = L.quality(car, fx["size"])
        w, _, _ = L.witness(car, fx, R.smooth_field, ("A", "R"))
        r["witness"] = w
        if name.startswith("U7"):
            r["stacked"] = stacked_check(car)
        row["U"] = r
        del car
        car = L.build(fx, base, L.CANDIDATE)
        w, _, _ = L.witness(car, fx, R.smooth_field, ("R",))
        row["C"] = dict(quality=L.quality(car, fx["size"]), witness=w)
        del car
        torch.cuda.empty_cache()
        row["seconds"] = round(time.time() - t0, 1)
        results[name] = row
        a = row["U"]["quality"].get("atlas", {})
        print(name, "| U patches", row["U"]["quality"]["patches"], "C patches", row["C"]["quality"]["patches"],
              "| kinds", {k: round(v, 3) for k, v in a.get("area_by_kind", {}).items() if v},
              "| reasons", {k: round(v, 3) for k, v in a.get("area_by_reason", {}).items() if v},
              "| C2", row["U"]["C2"]["with triangle"]["equal"], "%.1e" % row["U"]["C2"]["with triangle"]["dq_max"],
              "by point", round(row["U"]["C2"]["by point"]["equal"], 5),
              "| C3 %.1e" % row["U"]["C3"], "| C4 chi2", round(row["U"]["C4"]["chi2_per_dof"], 3), "const %.1e" % row["U"]["C4"]["constant_error"],
              "| C5", row["U"]["C5"]["worst"], "| C6", row["U"]["C5"]["rebuild"].get("equal"),
              "| pieces>1 U/C", row["U"]["quality"]["several_pieces"]["patches"], row["C"]["quality"]["several_pieces"]["patches"],
              "| edge rms U/C %.4f %.4f" % (row["U"]["witness"]["R"]["edge_rms"], row["C"]["witness"]["R"]["edge_rms"]),
              "| rms U/C %.4f %.4f" % (row["U"]["witness"]["R"]["rms"], row["C"]["witness"]["R"]["rms"]),
              "|", row["seconds"], "s", flush=True)
        path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
