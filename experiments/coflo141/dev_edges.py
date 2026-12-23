"""WL141 development check (no result of the batch): where do the edge steps of the assembled mesh readout remain?"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch
import repr141 as R
from dev_sphere import sphere_mesh, RADIUS
from coflo.transport.readout import node_correspondence


def breakdown(name, car):
    frame = R.Frame(car, 0, RADIUS)
    field = R.project(car, frame, R.smooth_field)
    asm = R.assembled_copy(field)
    chart = car._charts[0][0]
    size = field.lattice.sizes[0]
    table = node_correspondence(car, size)
    patch, node, group, mu = table["patch"], table["node"], table["group"], table["measure"]
    rec = R.assembled_copy(field, reconstruct=True)
    # joined flags per (patch, node)
    joined = torch.zeros(car.NP, size * size, dtype=torch.bool, device=car.device)
    joined[patch, node] = True
    iu, iv = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    iu, iv = iu.reshape(-1).to(car.device), iv.reshape(-1).to(car.device)
    on = [iu == 0, iu == size - 1, iv == 0, iv == size - 1]
    frac = torch.stack([joined[:, m].double().mean(1) for m in on], 1)          # [NP, 4] joined share per edge
    out = dict(name=name, patches=int(car.NP), joined=int(len(patch)), groups=int(group.max()) + 1 if len(group) else 0)
    # measure ratios inside groups
    hi = torch.zeros(out["groups"], dtype=mu.dtype, device=mu.device).scatter_reduce(0, group, mu, "amax")
    lo = torch.full((out["groups"],), 1e30, dtype=mu.dtype, device=mu.device).scatter_reduce(0, group, mu, "amin")
    ratio = hi / lo
    out["measure_ratio"] = dict(median=float(ratio.median()), p90=float(ratio.quantile(.9)), max=float(ratio.max()))
    for ro, fld in (("L", field), ("A", asm), ("R", rec)):
        j = R.edge_jumps(fld, frame, R.smooth_field, 0)
        rj = (j["jump"] / j["truth"])[:, 0]
        live = ~j["collapsed"] & ~j["gap"]
        p, o, e = j["patch"], j["other"], j["edge"]
        same_cls = chart.p_cls[p] == chart.p_cls[o]
        f = frac[p, e]
        tip = torch.zeros(car.NP, 4, dtype=torch.bool, device=car.device)       # edges next to a collapsed edge of the patch
        cp, ce = j["patch"][j["collapsed"]], j["edge"][j["collapsed"]]
        col = torch.zeros(car.NP, 4, dtype=torch.bool, device=car.device); col[cp, ce] = True
        has_tip = col.any(1)
        cats = {"same class, edge fully joined": same_cls & (f > 0.99),
                "patch with a collapsed edge": has_tip[p] | has_tip[o],
                "no collapsed edge, same class": same_cls & ~(has_tip[p] | has_tip[o]),
                "no collapsed edge, class bnd": ~same_cls & ~(has_tip[p] | has_tip[o]),
                "same class, partly joined": same_cls & (f <= 0.99) & (f > 0.01),
                "same class, not joined": same_cls & (f <= 0.01),
                "class boundary": ~same_cls,
                "self (other == patch)": p == o}
        rows = {}
        for k, m in cats.items():
            m = m & live
            if int(m.sum()):
                rows[k] = dict(n=int(m.sum()), rms=float(rj[m].pow(2).mean().sqrt()), p99=float(rj[m].abs().quantile(.99)))
        by_edge = {int(k): dict(n=int((live & (e == k)).sum()), rms=float(rj[live & (e == k)].pow(2).mean().sqrt())) for k in range(4)}
        out[ro] = dict(categories=rows, by_edge=by_edge, collapsed=int(j["collapsed"].sum()), gap=int(j["gap"].sum()))
        # worst interior errors
        s = R.interior_error(fld, frame, R.smooth_field, 400_000, 3)
        rel = ((s["read"] - s["truth"]) / s["truth"])[:, 0].abs()
        top = torch.topk(rel, 5)
        out[ro]["worst"] = [dict(err=float(rel[i]), patch=int(s["patch"][i]), q=[round(float(x), 3) for x in s["q"][i]],
                                 area=float(car.patch_area[s["patch"][i]]), cls=int(chart.p_cls[s["patch"][i]]))
                            for i in top.indices] if "patch" in s and "q" in s else [float(x) for x in top.values]
    return out


if __name__ == "__main__":
    levels = [int(x) for x in sys.argv[1:]] or [4]
    cases = [("linear 1/3", dict(size=1 / 3, chart="linear")), ("linear tilt 1/3", dict(size=1 / 3, chart="linear", sweep="tilt", frame="object")),
             ("linear 0.25", dict(size=0.25, chart="linear")), ("linear tilt 0.25", dict(size=0.25, chart="linear", sweep="tilt", frame="object"))]
    for name, make in [(f"{n} level {lv}", (lambda kw=kw, lv=lv: sphere_mesh(level=lv, **kw))) for lv in levels for n, kw in cases]:
        o = breakdown(name, make())
        print("==", o["name"], o["patches"], "joined", o["joined"], "groups", o["groups"], o["measure_ratio"], flush=True)
        for ro in "LAR":
            print(" ", ro, "collapsed", o[ro]["collapsed"], "gap", o[ro]["gap"])
            for k, v in o[ro]["categories"].items():
                print("    %-32s n=%6d rms=%.4f p99=%.4f" % (k, v["n"], v["rms"], v["p99"]))
            print("    by_edge", {k: (v["n"], round(v["rms"], 4)) for k, v in o[ro]["by_edge"].items()})
            for w in o[ro]["worst"]:
                print("    worst", json.dumps(w), flush=True)
