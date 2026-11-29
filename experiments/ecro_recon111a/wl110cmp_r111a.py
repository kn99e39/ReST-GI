"""WL111A owner-requested addition: compare WL110's original S0 quality records with the corrected run (wl110fix_r111a.py).

  V0  environment control: identical seeds and code path, WL110 (Main RTX 5080, Mitsuba 3.9.1) vs this run (LabServer70
      RTX 3080 Ti, Mitsuba 3.8.0): per (arm, spp) differences of the mean metrics
  H1 / H2  original (V0-camera images in H1 / H2 masks: invalid) vs corrected

python wl110cmp_r111a.py WL110_QUALITY_DIR FIX_QUALITY_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np


def summarize(path):
    q = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {"reference_self": {"half_vs_half_rel_rmse": q["reference_self"]["half_vs_half"]["rel_rmse"],
                              "D6_vs_FULL_rel_rmse": q["reference_self"]["D6_vs_FULL"]["full"]["rel_rmse"],
                              "D6_vs_FULL_near_rel_signed": q["reference_self"]["D6_vs_FULL"].get("near_rel_signed")},
           "mean_ref": q["rows"][0]["vs_full"]["full"]["mean_ref"], "arms": {}}
    groups = {}
    for r in q["rows"]:
        groups.setdefault(f"{r['arm']}_{r['spp']}", []).append(r["vs_full"])
    for k, rows in groups.items():
        e = {"n": len(rows)}
        for roi in ("full", "sphere_interior", "silhouette", "off_target"):
            if roi in rows[0]:
                e[f"{roi}_rel_rmse"] = float(np.mean([x[roi]["rel_rmse"] for x in rows]))
                e[f"{roi}_rel_bias"] = float(np.mean([x[roi]["rel_bias"] for x in rows]))
        for s in ("near_rel_signed", "near_minus_flank_excess"):
            if s in rows[0]:
                e[s] = float(np.mean([x[s] for x in rows]))
        out["arms"][k] = e
    return out


def diff(a, b):
    return {k: {m: (b["arms"][k][m] - a["arms"][k][m]) for m in a["arms"][k] if m != "n" and m in b["arms"].get(k, {})}
            for k in a["arms"] if k in b["arms"]}


def main(orig, fix, out):
    orig, fix = Path(orig), Path(fix)
    res = {}
    for v in ("V0", "H1", "H2"):
        a, b = summarize(orig / f"S0_{v}.json"), summarize(fix / f"S0_{v}.json")
        res[v] = {"wl110_original": a, "corrected_lab70": b, "corrected_minus_original": diff(a, b)}
    v = res["V0"]["corrected_minus_original"]
    rel = []
    for k, d in v.items():
        a = res["V0"]["wl110_original"]["arms"][k]
        if a.get("full_rel_rmse"):
            rel.append(abs(d["full_rel_rmse"]) / a["full_rel_rmse"])
    res["V0_environment_control"] = {"max_relative_change_of_full_rel_rmse": float(max(rel)),
                                     "median_relative_change_of_full_rel_rmse": float(np.median(rel)),
                                     "mean_ref_ratio": res["V0"]["corrected_lab70"]["mean_ref"] / res["V0"]["wl110_original"]["mean_ref"]}
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("V0 control", res["V0_environment_control"])
    for v in ("H1", "H2"):
        for k in ("ECRO_16", "ECRO_CONV_4096", "PT_16", "PTDN_1", "PTDN_16"):
            a, b = res[v]["wl110_original"]["arms"].get(k), res[v]["corrected_lab70"]["arms"].get(k)
            if a and b:
                print(v, k, "full rel RMSE", round(a["full_rel_rmse"], 4), "->", round(b["full_rel_rmse"], 4),
                      "near rel signed", round(a.get("near_rel_signed", float("nan")), 4), "->", round(b.get("near_rel_signed", float("nan")), 4))


if __name__ == "__main__":
    main(*sys.argv[1:4])
