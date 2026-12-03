"""WL116 analysis and the frozen decision mapping (protocol rep116.json 'criteria' / 'verdicts'; numpy only, no GPU).

Inputs: OUT/<eval>/CAR1, CAR2, lr3 items (eval_r116), OUT/timing/timing_sss.json, timing_lr3.json.
python analyze_r116.py      -> OUT/analysis/analysis.json, OUT/analysis/verdict.json
"""
import json
import math
import os

import numpy as np

import common_r116 as C
import analyze_r115 as A5  # noqa: E402
import analyze_r114 as A4  # noqa: E402

EV = os.environ.get("REP116_EVAL", "eval")
OUT = C.OUT / os.environ.get("REP116_ANALYSIS", "analysis")
IMP_SSS = ("silhouette", "material_boundary", "texture_boundary", "sss_interior", "mixed_coverage")
IMP_LR3 = ("silhouette", "texture_boundary", "fine_geometry", "light_boundary", "mixed_coverage")
ROIS_SSS = ("primary", "transport_boundary", "tb_high", "tb_low") + IMP_SSS + ("contact", "shadow", "key_only_boundary", "control",
                                                                               "cls_car_seam", "cls_sss_rim", "cls_smooth")
ROIS_LR3 = ("primary", "transport_boundary", "tb_high", "tb_low") + IMP_LR3 + ("shadow", "key_only_boundary", "cls_smooth")
PAIRS = (("T", "U"), ("G", "U"), ("D", "U"), ("T", "G"), ("T", "D"), ("G", "D"))
REAL = 6


def load(sub):
    d = C.OUT / EV / sub
    items = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        items[(r["tag"], r["spp"])] = r
    return items


def paired(items, views, num, den, spp=4, roi="primary", comp="total"):
    return A5.paired(items, views, num, den, spp, roi, 0, comp)


def comparisons(items, views, sfx, rois, spp=4):
    out = {}
    for a, b in PAIRS:
        na = a + sfx
        nb = "U" if b == "U" else b + sfx
        for roi in rois:
            out[f"{a}/{b}|{roi}"] = paired(items, views, na, nb, spp, roi)
        for roi in ("primary", "transport_boundary"):
            for comp in ("low", "high"):
                out[f"{a}/{b}|{roi}|{comp}"] = paired(items, views, na, nb, spp, roi, comp)
    return out


def hi(d):
    return None if not d or d.get("gm") is None else d["hi95"]


def lo(d):
    return None if not d or d.get("gm") is None else d["lo95"]


def contract(items, views, X):
    return A5.contract_c(items, views, X, 4)


def bias_rois(items, views, arm, rois, spp=4):
    return {r: A4.signed_bias(items, views, arm, spp, r) for r in rois}


def main():
    P = C.P
    an, verdict = {"protocol_sha256": C.sha(C.PROTOCOL)}, {}
    # ---------------------------------------------------------------- SSS decision (sealed116)
    it1 = load("CAR1")
    sealed = A5.views_of(it1, "sealed116")
    q = A5.qualify(it1, sealed, ("U", "T", "G", "D"), (1, 2, 4, 6, 8), ("transport_boundary",) + IMP_SSS)
    qv = [v for v, r in q.items() if r["qualified"]]
    an["sss_qualification"] = {"views": q, "qualified": qv, "n_qualified": len(qv)}
    cmp_ = comparisons(it1, qv, "", ROIS_SSS)
    an["sss"] = cmp_
    an["sss_by_spp"] = {f"{a}/{b}|{roi}|spp{s}": paired(it1, qv, a, b, s, roi) for s in (1, 2, 4, 6, 8)
                        for a, b in (("T", "U"), ("G", "U"), ("T", "G"), ("T", "D")) for roi in ("primary", "transport_boundary")}
    an["sss_tables"] = {roi: A5.fam_mean_table(it1, qv, ("R0", "R3C", "M", "U", "G", "T", "D"), (1, 2, 4, 6, 8), roi)
                        for roi in ("primary", "transport_boundary")}
    an["sss_texture"] = {"T/U": paired(it1, qv, "T", "U", 4, "texture_boundary"), "T/M": paired(it1, qv, "T", "M", 4, "texture_boundary"),
                         "G/U": paired(it1, qv, "G", "U", 4, "texture_boundary"), "U/M": paired(it1, qv, "U", "M", 4, "texture_boundary")}
    cT, cU = contract(it1, qv, "T"), contract(it1, qv, "U")
    att = {}
    for k in cT["per_realization"]:
        fT = set(cT["per_realization"][k]["fails"])
        fU = set(cU["per_realization"].get(k, {}).get("fails", []))
        att[k] = {"new": sorted(fT - fU), "pre_existing": sorted(fT & fU), "resolved": sorted(fU - fT)}
    an["sss_absolute"] = {"T": cT, "U": cU, "G": contract(it1, qv, "G"), "attribution_T_vs_U": att}
    an["sss_bias"] = {a: bias_rois(it1, qv, a, A4.BIAS_ROIS + ("transport_boundary", "mixed_coverage", "shadow"))
                      for a in sorted({x for it in it1.values() for x in it["arms"]}) if a != "R0"}
    # continuity / other workloads (descriptive)
    for cls in ("sealed115", "sealed", "dev"):
        vs = A5.views_of(it1, cls)
        an[f"sss_{cls}"] = {k: v for k, v in comparisons(it1, vs, "", ("primary", "transport_boundary", "texture_boundary")).items()
                            if "|low" not in k and "|high" not in k}
    ed = A5.views_of(it1, "edited")
    an["sss_edited"] = {f"{a}/{b}|{roi}|spp{s}": paired(it1, ed, a, b, s, roi) for s in (1, 4) for a, b in (("T", "U"), ("G", "U"), ("T", "G"))
                        for roi in ("primary", "transport_boundary")}
    it2 = load("CAR2")
    if it2:
        v2 = sorted({t for (t, s) in it2})
        an["car2"] = {f"{a}/{b}|{roi}|spp{s}": paired(it2, v2, a, b, s, roi) for s in (1, 4) for a, b in (("T", "U"), ("G", "U"), ("T", "G"))
                      for roi in ("primary", "transport_boundary")}
    # ---------------------------------------------------------------- LR3 decision (final116)
    il = load("lr3")
    lv = A5.views_of(il, "final116")
    ql = A5.qualify(il, lv, ("U", "T_LR3", "G_LR3", "D_LR3"), (1, 2, 4, 8), ("transport_boundary",) + IMP_LR3)
    qlv = [v for v, r in ql.items() if r["qualified"]]
    an["lr3_qualification"] = {"views": ql, "qualified": qlv, "n_qualified": len(qlv)}
    lcmp = {}
    for a, b in PAIRS:
        na, nb = a + "_LR3", ("U" if b == "U" else b + "_LR3")
        for roi in ROIS_LR3:
            lcmp[f"{a}/{b}|{roi}"] = paired(il, qlv, na, nb, 4, roi)
        for comp in ("low", "high"):
            lcmp[f"{a}/{b}|transport_boundary|{comp}"] = paired(il, qlv, na, nb, 4, "transport_boundary", comp)
    an["lr3"] = lcmp
    an["lr3_tables"] = {roi: A5.fam_mean_table(il, qlv, ("R0", "R3U", "U", "G_LR3", "T_LR3", "D_LR3"), (1, 2, 4, 8), roi)
                        for roi in ("primary", "transport_boundary")}
    an["lr3_bias"] = {a: bias_rois(il, qlv, a, ("primary", "shadow", "mixed_coverage", "transport_boundary", "silhouette"))
                      for a in sorted({x for it in il.values() for x in it["arms"]}) if a != "R0"}
    hist_lr3 = A5.views_of(il, "final")
    an["lr3_continuity"] = {f"{a}/U|{roi}": paired(il, hist_lr3, a + "_LR3", "U", 4, roi) for a in ("T", "G", "D") for roi in ("primary", "transport_boundary")}
    # ---------------------------------------------------------------- cost
    ts = C.read(C.OUT / "timing" / "timing_sss.json") if (C.OUT / "timing" / "timing_sss.json").exists() else None
    tl = C.read(C.OUT / "timing" / "timing_lr3.json") if (C.OUT / "timing" / "timing_lr3.json").exists() else None
    an["cost"] = {"sss": ts and {"ratios": ts["ratios"], "components": ts["components"], "clean": ts.get("clean"), "equality": ts.get("equality")},
                  "lr3": tl and {k: {"ratios": v["ratios"], "components": v["components"], "equality": v["equality"]} for k, v in tl.items()
                                 if isinstance(v, dict) and "ratios" in v},
                  "lr3_clean": tl and tl.get("clean")}
    cost_ok = None
    if ts and tl:
        cost_ok = ts["ratios"]["sub_T_over_U"] <= 1.15 and tl["640x360"]["ratios"]["sub_T_over_U"] <= 1.15
    an["cost_ok"] = cost_ok
    # ---------------------------------------------------------------- frozen verdict mapping
    s_ok = len(qv) >= 10
    l_ok = len(qlv) >= 8
    TU, GU, TG, TD = (cmp_[f"{p}|transport_boundary"] for p in ("T/U", "G/U", "T/G", "T/D"))
    TDh = cmp_["T/D|transport_boundary|high"]
    LTD, LTU, LTUp = lcmp["T/D|transport_boundary"], lcmp["T/U|transport_boundary"], lcmp["T/U|primary"]
    # INFORMATION_UTILITY (decided on the HIGH component of transport_boundary: protocol component_declaration)
    LTDh = lcmp["T/D|transport_boundary|high"]
    if not s_ok:
        verdict["INFORMATION_UTILITY"] = "INCONCLUSIVE"
    elif hi(TDh) is not None and hi(TDh) < 1.0 and l_ok and hi(LTDh) is not None and hi(LTDh) < 1.0:
        verdict["INFORMATION_UTILITY"] = "SUPPORTED"
    elif (hi(TDh) is not None and hi(TDh) < 1.0) or (l_ok and hi(LTDh) is not None and hi(LTDh) < 1.0):
        verdict["INFORMATION_UTILITY"] = "LOCALIZED_SUPPORT"
    elif lo(TDh) is not None and lo(TDh) >= 1.0:
        verdict["INFORMATION_UTILITY"] = "NOT_SUPPORTED"
    else:
        verdict["INFORMATION_UTILITY"] = "INCONCLUSIVE"
    # QUALITY_PRESERVATION
    pr = cmp_["T/U|primary"]
    imp = {r: A5.sq(cmp_[f"T/U|{r}"]) for r in IMP_SSS if cmp_[f"T/U|{r}"] and cmp_[f"T/U|{r}"].get("gm") is not None
           and min(cmp_[f"T/U|{r}"]["views"].values()) >= 3}
    an["sss_preservation_important_evaluated"] = sorted(imp)
    new_fail_real = sum(1 for k in att if att[k]["new"])
    prs = A5.sq(pr)
    if not s_ok or prs is None:
        verdict["QUALITY_PRESERVATION"] = "INCONCLUSIVE"
    elif prs["rmse_lo95"] > 1.05 or any(r["rmse_lo95"] > 1.10 for r in imp.values()) or new_fail_real >= 3:
        verdict["QUALITY_PRESERVATION"] = "NOT_SUPPORTED"
    elif prs["rmse_hi95"] <= 1.05 and all(r["rmse_hi95"] <= 1.10 for r in imp.values()) and new_fail_real == 0:
        verdict["QUALITY_PRESERVATION"] = "SUPPORTED"
    else:
        verdict["QUALITY_PRESERVATION"] = "INCONCLUSIVE"
    # TRANSPORT_CORRESPONDENCE_MECHANISM
    if not s_ok or TU is None or TU.get("gm") is None:
        verdict["TRANSPORT_CORRESPONDENCE_MECHANISM"] = "INCONCLUSIVE"
    elif TU["gm"] <= 0.90 and TU["hi95"] < 1.0 and verdict["QUALITY_PRESERVATION"] == "SUPPORTED":
        verdict["TRANSPORT_CORRESPONDENCE_MECHANISM"] = "SUPPORTED"
    elif TU["hi95"] < 1.0 and verdict["QUALITY_PRESERVATION"] != "NOT_SUPPORTED":
        verdict["TRANSPORT_CORRESPONDENCE_MECHANISM"] = "LOCALIZED_SUPPORT"
    elif TU["lo95"] >= 1.0:
        verdict["TRANSPORT_CORRESPONDENCE_MECHANISM"] = "NOT_SUPPORTED"
    else:
        verdict["TRANSPORT_CORRESPONDENCE_MECHANISM"] = "INCONCLUSIVE"
    # ECRO_INCREMENTAL_UTILITY (HIGH component of transport_boundary, TOTAL non-inferiority)
    TGh = cmp_["T/G|transport_boundary|high"]
    if not s_ok:
        verdict["ECRO_INCREMENTAL_UTILITY"] = "INCONCLUSIVE"
    elif hi(TGh) is not None and hi(TGh) < 1.0 and hi(TDh) is not None and hi(TDh) < 1.0 and hi(TG) is not None and hi(TG) <= 1.05:
        verdict["ECRO_INCREMENTAL_UTILITY"] = "SUPPORTED"
    elif hi(GU) is not None and hi(GU) < 1.0 and hi(TGh) is not None and hi(TGh) >= 1.0:
        verdict["ECRO_INCREMENTAL_UTILITY"] = "GENERIC_ONLY"
    elif lo(TGh) is not None and lo(TGh) >= 1.0 and hi(GU) is not None and hi(GU) >= 1.0:
        verdict["ECRO_INCREMENTAL_UTILITY"] = "NOT_SUPPORTED"
    else:
        verdict["ECRO_INCREMENTAL_UTILITY"] = "INCONCLUSIVE"
    # PRACTICAL_SCENE_UTILITY
    lps = A5.sq(LTUp)
    if not il:
        verdict["PRACTICAL_SCENE_UTILITY"] = "NOT_EVALUATED"
    elif not l_ok or lps is None or LTU is None or LTU.get("gm") is None:
        verdict["PRACTICAL_SCENE_UTILITY"] = "INCONCLUSIVE"
    elif lps["rmse_hi95"] <= 1.05 and LTU["hi95"] < 1.0:
        verdict["PRACTICAL_SCENE_UTILITY"] = "SUPPORTED"
    elif lps["rmse_lo95"] > 1.05 or LTU["lo95"] >= 1.0:
        verdict["PRACTICAL_SCENE_UTILITY"] = "NOT_SUPPORTED"
    else:
        verdict["PRACTICAL_SCENE_UTILITY"] = "INCONCLUSIVE"
    # QUALITY_PERFORMANCE
    m = verdict["TRANSPORT_CORRESPONDENCE_MECHANISM"]
    if m in ("SUPPORTED", "LOCALIZED_SUPPORT"):
        verdict["QUALITY_PERFORMANCE"] = "SUPPORTED" if cost_ok else ("QUALITY_GAIN_COST_UNQUALIFIED" if cost_ok is False else "INCONCLUSIVE")
    elif m == "NOT_SUPPORTED":
        verdict["QUALITY_PERFORMANCE"] = "NOT_SUPPORTED"
    else:
        verdict["QUALITY_PERFORMANCE"] = "INCONCLUSIVE"
    # MAIN_INTEGRATION_CANDIDACY
    if (verdict["ECRO_INCREMENTAL_UTILITY"] == "SUPPORTED" and m in ("SUPPORTED", "LOCALIZED_SUPPORT")
            and verdict["QUALITY_PRESERVATION"] == "SUPPORTED" and verdict["QUALITY_PERFORMANCE"] == "SUPPORTED"
            and verdict["PRACTICAL_SCENE_UTILITY"] == "SUPPORTED"):
        verdict["MAIN_INTEGRATION_CANDIDACY"] = "READY_FOR_REVIEW"
    elif verdict["ECRO_INCREMENTAL_UTILITY"] in ("NOT_SUPPORTED", "GENERIC_ONLY") or m == "NOT_SUPPORTED" or verdict["QUALITY_PRESERVATION"] == "NOT_SUPPORTED":
        verdict["MAIN_INTEGRATION_CANDIDACY"] = "NOT_READY"
    else:
        verdict["MAIN_INTEGRATION_CANDIDACY"] = "INCONCLUSIVE"
    tex = {k: A5.sq(v) for k, v in an["sss_texture"].items()}
    an["texture_issue_addressed"] = bool(tex["T/U"] and tex["T/U"].get("gm") is not None and tex["T/U"]["rmse_hi95"] <= 1.0
                                         and tex["T/M"] and tex["T/M"].get("gm") is not None and tex["T/M"]["rmse_hi95"] <= 1.0)
    an["verdict"] = verdict
    OUT.mkdir(parents=True, exist_ok=True)
    C.write(OUT / "analysis.json", an)
    C.write(OUT / "verdict.json", verdict)
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
