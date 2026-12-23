"""Summary of the WL140 retention protocol: primary rows of the layout states beside the reference states.

    python retention_summary.py <results dir with <fixture>_rows.json and the run logs> <out json>
"""

import json
import math
import sys
from pathlib import Path

ORDER = {"ADEQUATE": 2, "PRECISION_LIMITED": 1, "INADEQUATE": 0}
FIXTURES = ["area_baseline", "coat_test83_iid_1_L2", "coat_test83_iid_0_L2", "coat_test83_hard_1_L1", "near_0", "sss_0"]
PAIRS = {"E": ("E-L@x1", "E-F2@x1"), "B": ("B-L@x2", "B-F2@x2")}


def find(rows, arm, mode="composed", against="R0", roi="surface", band="n3p"):
    for r in rows:
        if (r["arm"], r["mode"], r["against"], r["roi"], r["band"]) == (arm, mode, against, roi, band):
            return r
    return None


def main():
    root, dest = Path(sys.argv[1]), Path(sys.argv[2])
    out = dict(primary=[], sizes={}, layouts={}, medium=[])
    for f in FIXTURES:
        path = root / f"{f}_rows.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf8"))
        for kind, (new, ref) in PAIRS.items():
            a, b = find(rows, new), find(rows, ref)
            if a is None or b is None:
                continue
            delta = a["eps"] - b["eps"]
            se = math.hypot(a["se"] or 0., b["se"] or 0.)
            if delta >= .05 and delta - 1.96 * se > 0:
                label = "LOSS_REINTRODUCED"
            elif a["verdict"] in ORDER and b["verdict"] in ORDER and ORDER[a["verdict"]] < ORDER[b["verdict"]]:
                label = "VERDICT_WORSE"
            elif a["verdict"] not in ORDER or b["verdict"] not in ORDER:
                label = "NOT_EVALUABLE"
            else:
                label = "RETAINED"
            out["primary"].append(dict(fixture=f, kind=kind, layout=dict(eps=a["eps"], se=a["se"], verdict=a["verdict"], energy=a["energy"]),
                                       reference=dict(eps=b["eps"], se=b["se"], verdict=b["verdict"], energy=b["energy"]),
                                       n_eff=a["n_eff"], delta=delta, delta_se=se, finding=label))
        for new, ref in (("B-L@x1", "B-F2@x1"),):
            a, b = find(rows, new, roi="medium"), find(rows, ref, roi="medium")
            if a is not None and b is not None:
                out["medium"].append(dict(fixture=f, layout=dict(eps=a["eps"], se=a["se"], verdict=a["verdict"]),
                                          reference=dict(eps=b["eps"], se=b["se"], verdict=b["verdict"]), n_eff=a["n_eff"]))
        for log in sorted(root.glob(f"{f}_composed_*.json")):
            d = json.loads(log.read_text(encoding="utf8"))
            out["sizes"].setdefault(f, {}).update(d["field_bytes"])
            out["sizes"][f].setdefault("seconds", {})["_".join(d["reps"])] = sum(d["timing"].values())
            out["sizes"][f].setdefault("peak_gpu_bytes", {})["_".join(d["reps"])] = d["peak_gpu_bytes"]
            out["layouts"][f] = d["layout"]
    judged = [r for r in out["primary"] if r["finding"] != "NOT_EVALUABLE"]
    failing = [f"{r['fixture']} {r['kind']}: {r['finding']}" for r in judged if r["finding"] != "RETAINED"]
    out["T2_overall"] = dict(label="INFORMATION_RETAINED" if judged and not failing else "NOT_RETAINED", failing=failing,
                             judged=len(judged), rows=len(out["primary"]))
    dest.write_text(json.dumps(out, indent=1), encoding="utf8")
    for r in out["primary"]:
        print(f"{r['fixture']:24s} {r['kind']}  L {r['layout']['eps']:.4f}+-{r['layout']['se']:.4f} {r['layout']['verdict']:18s} "
              f"F2 {r['reference']['eps']:.4f}+-{r['reference']['se']:.4f} {r['reference']['verdict']:18s} {r['finding']}")
    print(json.dumps(out["T2_overall"]))
    for f, s in out["sizes"].items():
        print(f, {k: v for k, v in s.items() if k not in ("seconds", "peak_gpu_bytes")}, s.get("seconds"))


if __name__ == "__main__":
    main()
