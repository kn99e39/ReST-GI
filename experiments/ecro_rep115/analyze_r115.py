"""WL115 analysis and frozen decision mapping (protocol rep115.json decision; numpy / scipy only, no GPU).

python analyze_r115.py      -> OUT/analysis/analysis.json, OUT/analysis/verdict.json
"""
import json
import math
import os

import numpy as np

import common_r115 as C  # noqa: I001  (sys.path for the WL114 modules)
import analyze_r114 as A4  # noqa: E402

OUT = C.OUT / os.environ.get("REP115_ANALYSIS", "analysis")
REAL = 6
IMP_SSS = ("silhouette", "material_boundary", "texture_boundary", "sss_interior", "mixed_coverage", "key_only_boundary")
IMP_LR3 = ("silhouette", "texture_boundary", "fine_geometry")
ALL_SSS_ROIS = ("primary", "sss_interior", "silhouette", "material_boundary", "control", "contact", "texture_boundary", "cell_seam",
                "bin_seam", "shadow", "mixed_coverage", "key_only_boundary")
ALL_LR3_ROIS = ("primary", "silhouette", "fine_geometry", "texture_boundary", "light_boundary", "shadow", "mixed_coverage",
                "key_only_boundary")
fam, dmse, rmse, log_gm = A4.fam, A4.dmse, A4.rmse, A4.log_gm


def load(sub):
    d = C.OUT / os.environ.get("REP115_EVAL", "eval") / sub
    items = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        items[(r["tag"], r["spp"])] = r
    return items


def views_of(items, cls):
    return sorted({t for (t, s), it in items.items() if it["cls"] == cls})


def sq(d):
    """MSE-ratio summary -> add RMSE-ratio fields."""
    if d is None or d.get("gm") is None:
        return d
    d = dict(d)
    d.update({"rmse_ratio": math.sqrt(d["gm"]), "rmse_lo95": math.sqrt(d["lo95"]), "rmse_hi95": math.sqrt(d["hi95"])})
    return d


def qualify(items, views, dec_fams, spp_grid, rois):
    out = {}
    for v in views:
        its = [items[(v, s)] for s in spp_grid if (v, s) in items]
        if not its:
            continue
        dec = [a for a in its[0]["arms"] if fam(a) in dec_fams]
        se = math.sqrt(its[0]["rois"]["primary"]["var_ref_total"] / its[0]["rois"]["primary"]["ref2_total"])
        mn = min(x for x in (rmse(it, a) for it in its for a in dec if a in it["arms"]) if x is not None)
        roi_ok = {}
        it4 = items.get((v, 4))
        for roi in rois:
            if it4 is None or roi not in it4["rois"] or it4["rois"][roi]["n"] < 200:
                continue
            se_r = math.sqrt(it4["rois"][roi]["var_ref_total"] / it4["rois"][roi]["ref2_total"])
            xs = [x for x in (rmse(it4, a, roi) for a in dec) if x is not None and x > 0]
            if not xs:
                continue
            roi_ok[roi] = {"se": se_r, "min_rmse": min(xs), "ok": se_r <= 0.10 * min(xs)}
        out[v] = {"ref_rel_se": se, "min_arm_rmse": mn, "ratio": se / mn, "primary_ok": se <= 0.10 * mn, "rois": roi_ok,
                  "qualified": se <= 0.10 * mn and all(r["ok"] for r in roi_ok.values())}
    return out


def paired(items, views, num, den, spp=4, roi="primary", min_n=0, comp="total"):
    """Training-level paired ratio num_k / den_k (same k), or num_k / den (realization-free den, e.g. R0)."""
    per = {}
    for k in range(REAL):
        a = f"{num}_r{k}"
        b = f"{den}_r{k}" if den != "R0" else "R0"
        logs = []
        for v in views:
            it = items.get((v, spp))
            if it is None or a not in it["arms"] or b not in it["arms"] or roi not in it["rois"] or it["rois"][roi]["n"] < max(min_n, 1):
                continue
            x, y = dmse(it, a, roi, comp), dmse(it, b, roi, comp)
            if x is None or y is None or x <= 0 or y <= 0:
                continue
            logs.append(math.log(x / y))
        if logs:
            per[k] = {"log_gm": float(np.mean(logs)), "views": len(logs)}
    if len(per) < 2:
        return {"per_realization": {k: math.exp(p["log_gm"]) for k, p in per.items()}, "gm": None, "n": len(per)}
    gm, lo, hi, n, sd = C.tstat_interval([p["log_gm"] for p in per.values()])
    return sq({"per_realization": {k: math.exp(p["log_gm"]) for k, p in per.items()}, "gm": gm, "lo95": lo, "hi95": hi, "n": n,
               "sd_log": sd, "views": {k: p["views"] for k, p in per.items()}})


def within_spread(items, views, num, den, spp=4):
    """Within-realization spread: sd over views of log per-view ratio (mean over realizations) and the replicate-level
    sd of per-replicate log MSE ratios (mean over views / realizations)."""
    sv, sr = [], []
    for k in range(REAL):
        a, b = f"{num}_r{k}", f"{den}_r{k}" if den != "R0" else "R0"
        lv = []
        for v in views:
            it = items.get((v, spp))
            if it is None or a not in it["arms"]:
                continue
            x, y = dmse(it, a), dmse(it, b)
            if x and y and x > 0 and y > 0:
                lv.append(math.log(x / y))
            rr = [math.log(rep[a]["total"]["primary"]["mse"] / rep[b]["total"]["primary"]["mse"]) for rep in it["replicates"]]
            sr.append(float(np.std(rr, ddof=1)))
        if len(lv) > 1:
            sv.append(float(np.std(lv, ddof=1)))
    return {"sd_log_over_views": float(np.mean(sv)) if sv else None, "sd_log_over_replicates": float(np.mean(sr)) if sr else None}


def gm_table(items, views, arms, spp_grid, roi="primary"):
    t = {}
    for a in arms:
        t[a] = {}
        for s in spp_grid:
            lg = log_gm(items, views, a, s, roi)
            t[a][s] = math.sqrt(math.exp(lg)) if lg is not None else None
    return t


def fam_mean_table(items, views, fams, spp_grid, roi="primary"):
    arms = A4.arms_of(items)
    out = {}
    for f in fams:
        out[f] = {}
        for s in spp_grid:
            xs = [log_gm(items, views, a, s, roi) for a in arms if fam(a) == f]
            xs = [x for x in xs if x is not None]
            out[f][s] = math.sqrt(math.exp(float(np.mean(xs)))) if xs else None
    return out


def bias_table(items, views, arms, spp, rois):
    return {a: {r: A4.signed_bias(items, views, a, spp, r) for r in rois if any(r in items[(v, spp)]["rois"] for v in views if (v, spp) in items)}
            for a in arms}


def contract_c(items, views, X, spp=4):
    per = {}
    for k in range(REAL):
        arm = f"{X}_r{k}"
        if not any(arm in it["arms"] for it in items.values()):
            continue
        b = {roi: A4.signed_bias(items, views, arm, spp, roi) for roi in A4.BIAS_ROIS}
        g = A4.grad_ratio(items, views, arm, spp)
        fails = [r for r, x in b.items() if x is not None and abs(x) > 0.01]
        if g is None or not (0.8 <= g <= 1.2):
            fails.append("sil_grad_ratio")
        per[k] = {"bias": b, "sil_grad_ratio": g, "ok": not fails, "fails": fails}
    rr = {roi: A4.cross(items, views, X, spp, "R3C", 4, roi, 200) for roi in ("silhouette", "material_boundary")}
    roi_ok = all(r is not None and r["rmse_hi95"] <= 1.05 for r in rr.values())
    return {"per_realization": per, "roi_vs_R3C": rr, "roi_ok": roi_ok, "pass": all(p["ok"] for p in per.values()) and roi_ok}


def equal_quality_raw_spp(items, views, target_log_rmse):
    """log-log interpolation of R0's GM relative RMSE over its spp grid to the target RMSE -> raw spp."""
    pts = []
    for s in (1, 2, 4, 8, 16, 32, 64, 128):
        lg = log_gm(items, views, "R0", s)
        if lg is not None:
            pts.append((math.log(s), 0.5 * lg))
    if len(pts) < 2:
        return None
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if target_log_rmse < ys.min():
        sl = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return {"spp": float(math.exp(xs[-1] + (target_log_rmse - ys[-1]) / sl)), "extrapolated": True}
    o = np.argsort(ys)
    return {"spp": float(math.exp(np.interp(target_log_rmse, ys[o], xs[o]))), "extrapolated": False}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    an, verdict = {}, {}
    # ------------------------------------------------------------------ input contract
    synth = C.read(C.OUT / "stageC" / "synthetic_contract.json")
    csss = C.read(C.OUT / "stageC" / "contract_sss.json")
    clr3 = C.read(C.OUT / "stageC" / "contract_lr3.json")
    tchk = C.read(C.OUT / "stageC" / "train_contract_check.json")
    perm_ok = all(v["ref_invariant"] and v["fused_invariant"] and v["fused_eq_ref"] and v["channels"] == 9
                  for v in synth["permutation_and_scene_count"].values())
    an["input_contract"] = {"synthetic_permutation_ok": perm_ok, "sss_pass": csss["pass"], "lr3_pass": clr3["pass"],
                            "training_contract": {k: {x: v[x] for x in ("M_init_equal", "U_init_equal_M", "M_first_loss_equal", "same_radiance_batch")}
                                                  for k, v in tchk.items()}}
    inv_fail = (not perm_ok) or not all(r["scf_identical"] and r["u_output_identical"] for r in csss["relabel"].values()) or \
        not all(r["scf_identical"] and r["u_output_identical"] for r in clr3["relabel"].values()) or \
        not (clr3["objects"]["scf_identical"] and clr3["objects"]["keys_identical"]) or clr3["dims"]["stem_in_channels"] != 24
    verdict["INPUT_CONTRACT"] = "QUALIFIED" if (perm_ok and csss["pass"] and clr3["pass"]) else ("NOT_SUPPORTED" if inv_fail else "INCONCLUSIVE")
    # ------------------------------------------------------------------ controlled fixture
    it1 = load("CAR1")
    sealed = views_of(it1, "sealed115")
    q = qualify(it1, sealed, ("U", "M", "R3C"), (1, 2, 3, 4, 6, 8, 12), IMP_SSS)
    qv = [v for v, r in q.items() if r["qualified"]]
    an["sss_qualification"] = {"views": q, "qualified": qv, "n_qualified": len(qv)}
    n_u = sum(1 for k in range(REAL) if (C.MODELS / f"U_r{k}.pt").exists())
    pres = {"primary": paired(it1, qv, "U", "M")}
    for roi in ALL_SSS_ROIS[1:]:
        pres[roi] = paired(it1, qv, "U", "M", 4, roi, 200)
    pres["LOW"] = paired(it1, qv, "U", "M", 4, "primary", 0, "low")
    pres["HIGH"] = paired(it1, qv, "U", "M", 4, "primary", 0, "high")
    pres["by_spp"] = {s: paired(it1, qv, "U", "M", s) for s in (1, 2, 3, 4, 6, 8, 12)}
    pres["within_spread"] = within_spread(it1, qv, "U", "M")
    an["sss_preservation"] = pres
    imp_eval = {r: pres[r] for r in IMP_SSS if pres[r].get("gm") is not None and min(pres[r].get("views", {0: 0}).values()) >= 3}
    if len(qv) < 10 or n_u < 5:
        verdict["CONTROLLED_FIXTURE_PRESERVATION"] = "INCONCLUSIVE"
    elif pres["primary"]["rmse_lo95"] > 1.05 or any(r["rmse_lo95"] > 1.10 for r in imp_eval.values()):
        verdict["CONTROLLED_FIXTURE_PRESERVATION"] = "NOT_SUPPORTED"
    elif pres["primary"]["rmse_hi95"] <= 1.05 and all(r["rmse_hi95"] <= 1.10 for r in imp_eval.values()):
        verdict["CONTROLLED_FIXTURE_PRESERVATION"] = "SUPPORTED"
    else:
        verdict["CONTROLLED_FIXTURE_PRESERVATION"] = "INCONCLUSIVE"
    an["sss_preservation_important_evaluated"] = sorted(imp_eval)
    # other SSS sets (descriptive)
    hist_sealed = views_of(it1, "sealed")
    an["sss_historical_sealed"] = {"primary": paired(it1, hist_sealed, "U", "M"),
                                   "rois": {r: paired(it1, hist_sealed, "U", "M", 4, r, 200) for r in IMP_SSS}}
    w114 = C.read(C.OUT114 / "analysis" / "analysis.json")
    edited_q = list(w114["edited"]["qualified"])                     # WL114's frozen qualification of the edited states
    an["sss_edited"] = {"wl114_qualified": edited_q, "U_over_M": paired(it1, edited_q, "U", "M"),
                        "per_state": {t: paired(it1, [t], "U", "M") for t in edited_q}}
    an["sss_dev"] = paired(it1, views_of(it1, "dev"), "U", "M")
    it2 = load("CAR2")
    an["car2_transfer"] = {"U_over_M": paired(it2, sorted({t for t, s in it2}), "U", "M"),
                           "table": fam_mean_table(it2, sorted({t for t, s in it2}), ("R0", "R3C", "M", "U"), (1, 4))}
    an["sss_tables"] = {"sealed115": fam_mean_table(it1, qv, ("R0", "R3C", "M", "U"), (1, 2, 3, 4, 6, 8, 12)),
                        "historical_sealed": fam_mean_table(it1, hist_sealed, ("R0", "R3C", "M", "U"), (1, 2, 4, 6, 8))}
    arms1 = A4.arms_of(it1)
    an["sss_bias"] = bias_table(it1, qv, [a for a in arms1 if fam(a) in ("U", "M", "R3C")], 4, A4.BIAS_ROIS + ("key_only_boundary", "mixed_coverage"))
    an["sss_accounting"] = {a: A4.accounting(it1, qv, a, 4) for a in arms1 if a in ("U_r0", "M_r0", "R3C_r0")}
    # absolute quality
    cu, cm = contract_c(it1, qv, "U"), contract_c(it1, qv, "M")
    attrib = {}
    for k, p in cu["per_realization"].items():
        pm = cm["per_realization"].get(k, {"fails": []})
        attrib[k] = {"new": sorted(set(p["fails"]) - set(pm["fails"])), "pre_existing": sorted(set(p["fails"]) & set(pm["fails"])),
                     "resolved": sorted(set(pm["fails"]) - set(p["fails"]))}
    an["absolute_quality"] = {"U": cu, "M": cm, "attribution": attrib}
    verdict["ABSOLUTE_QUALITY"] = "INCONCLUSIVE" if len(qv) < 10 else ("QUALIFIED" if cu["pass"] else "UNQUALIFIED")
    # cost + frontier
    tim = C.read(C.OUT / "timing" / "timing.json") if (C.OUT / "timing" / "timing.json").exists() else None
    cost = None
    if tim:
        comp = tim["components"]["result"]
        cost = {"sub_ratio": comp["ratio_sub_U_over_M"], "sub_ratio_boot95": comp["ratio_sub_U_over_M_boot95"],
                "recon_ratio": comp["ratio_recon_U_over_M"], "sub_U_ms": comp["sub_U"], "sub_M_ms": comp["sub_M"],
                "recon_U_ms": comp["recon_U"], "recon_M_ms": comp["recon_M"], "guides4_U_ms": comp["guides4_U"],
                "guides4_M_ms": comp["guides4_M"], "scf_only_ms": comp["scf_only"], "clean": all(tim[b]["clean"] for b in ("static", "moving", "edit", "components")),
                "static_e2e_ms": {s: {a: tim["static"]["result"][str(s)][a]["median_ms"] for a in tim["static"]["result"][str(s)]} for s in (1, 2, 3, 4, 6, 8, 12)},
                "moving_e2e_ms": {s: {a: tim["moving"]["result"][str(s)][a]["median_ms"] for a in tim["moving"]["result"][str(s)]} for s in (1, 2, 3, 4, 6, 8, 12)},
                "edit_e2e_ms": {s: {a: tim["edit"]["result"][str(s)][a]["median_ms"] for a in tim["edit"]["result"][str(s)]} for s in (1, 4, 12)}}
        verdict["COST"] = "PRESERVED" if (cost["sub_ratio"] <= 1.15 and cost["recon_ratio"] <= 1.15) else "FUTILE"
        rows = {}
        for s in (1, 2, 3, 4, 6, 8, 12):
            qq = A4.cross(it1, qv, "U", s, "R3C", 4)
            t = A4.timing_ratio(tim["static"]["result"], "U_r0", s, "R3C_r0", 4)
            rr = {roi: A4.cross(it1, qv, "U", s, "R3C", 4, roi, 200) for roi in A4.DEC_ROIS}
            roi_ok = all(r is not None and r["rmse_ratio"] <= 1.05 and r["rmse_hi95"] <= 1.10 for r in rr.values())
            rows[s] = {"quality": qq, "time": t, "rois": rr, "roi_ok": roi_ok,
                       "U_vs_M_equal_spp": paired(it1, qv, "U", "M", s),
                       "time_U_vs_M_equal_spp": A4.timing_ratio(tim["static"]["result"], "U_r0", s, "M_r0", s)}
        ra = [s for s, r in rows.items() if r["quality"] and r["quality"]["rmse_hi95"] <= 1.05 and r["time"]["ratio"] <= 0.85 and
              r["time"]["hi95"] < 1.0 and r["roi_ok"]]
        cand_b = [s for s, r in rows.items() if r["time"]["ratio"] <= 1.0]
        sb = max(cand_b) if cand_b else None
        rb = sb is not None and rows[sb]["quality"] and rows[sb]["quality"]["rmse_ratio"] <= 0.90 and rows[sb]["quality"]["rmse_hi95"] < 1.0 and rows[sb]["roi_ok"]
        an["frontier"] = {"rows": rows, "route_A": ra, "route_B": sb if rb else None, "route_B_candidate": sb}
    else:
        verdict["COST"] = "INCONCLUSIVE"
    an["cost"] = cost
    # ------------------------------------------------------------------ LR3
    itl = load("LR3")
    lr3 = {}
    if itl:
        final = views_of(itl, "final")
        ql = qualify(itl, final, ("UL", "R3U", "ZS"), (1, 2, 4, 8), IMP_LR3)
        qlv = [v for v, r in ql.items() if r["qualified"]]
        lr3["qualification"] = {"views": ql, "qualified": qlv, "n_qualified": len(qlv)}
        n_ul = sum(1 for k in range(REAL) if (C.MODELS / f"U_LR3_r{k}.pt").exists())
        lr3["UL_over_R0"] = {roi: paired(itl, qlv, "UL", "R0", 4, roi, 200 if roi != "primary" else 0) for roi in ALL_LR3_ROIS}
        lr3["ZS_over_R0"] = {roi: paired(itl, qlv, "ZS", "R0", 4, roi, 200 if roi != "primary" else 0) for roi in ALL_LR3_ROIS}
        lr3["R3U_over_R0"] = paired(itl, qlv, "R3U", "R0", 4)
        lr3["UL_over_R0_by_spp"] = {s: paired(itl, qlv, "UL", "R0", s) for s in (1, 2, 4, 8)}
        lr3["ZS_vs_UL"] = {roi: A4.cross(itl, qlv, "ZS", 4, "UL", 4, roi, 200 if roi != "primary" else 0) for roi in ALL_LR3_ROIS}
        lr3["UL_vs_R3U"] = {roi: A4.cross(itl, qlv, "UL", 4, "R3U", 4, roi, 200 if roi != "primary" else 0) for roi in ALL_LR3_ROIS}
        lr3["table"] = fam_mean_table(itl, qlv, ("R0", "ZS", "UL", "R3U"), (1, 2, 4, 8))
        lr3["raw_table"] = gm_table(itl, qlv, ["R0"], (1, 2, 4, 8, 16, 32, 64, 128))["R0"]
        ul4 = [log_gm(itl, qlv, a, 4) for a in A4.arms_of(itl) if fam(a) == "UL"]
        ul4 = [x for x in ul4 if x is not None]
        lr3["equal_quality_raw_spp_of_UL4"] = equal_quality_raw_spp(itl, qlv, 0.5 * float(np.mean(ul4))) if ul4 else None
        lr3["bias"] = bias_table(itl, qlv, [a for a in A4.arms_of(itl) if fam(a) in ("UL", "ZS", "R3U")], 4, ALL_LR3_ROIS)
        lr3["accounting"] = {a: A4.accounting(itl, qlv, a, 4) for a in ("UL_r0", "ZS_r0", "R3U_r0", "R0") if a in A4.arms_of(itl)}
        lr3["hist_V0"] = {f: [rmse(itl[("V0", 4)], a) for a in itl[("V0", 4)]["arms"] if fam(a) == f] for f in ("R0", "ZS", "UL", "R3U")} if ("V0", 4) in itl else None
        lr3["dev"] = fam_mean_table(itl, views_of(itl, "dev"), ("R0", "ZS", "UL", "R3U"), (1, 2, 4, 8))
        for sub in ("LR3_512x512", "LR3_1280x720"):
            its = load(sub)
            if its:
                vv = sorted({t for t, s in its})
                lr3[sub] = {"table": fam_mean_table(its, vv, ("R0", "ZS", "UL", "R3U"), (4,)),
                            "UL_over_R0": paired(its, vv, "UL", "R0", 4), "ZS_vs_UL": A4.cross(its, vv, "ZS", 4, "UL", 4)}
        tl = C.read(C.OUT / "timing" / "timing_lr3.json") if (C.OUT / "timing" / "timing_lr3.json").exists() else None
        lr3["timing"] = {k: {"components": {x: y for x, y in v["components"]["result"].items() if not isinstance(y, dict)},
                             "static_ms": {a: x["median_ms"] for a, x in v["static"]["result"].items()},
                             "moving_ms": {a: x["median_ms"] for a, x in v["moving"]["result"].items()},
                             "clean": all(v[b]["clean"] for b in ("components", "static", "moving"))}
                         for k, v in tl.items() if isinstance(v, dict) and "components" in v} if tl else None
        exec_id = bool(clr3["pass"]) and all(it.get("camera_identity") for it in itl.values())
        prim = lr3["UL_over_R0"]["primary"]
        useful = n_ul >= 3 and prim.get("gm") is not None and len(qlv) >= 1 and prim["rmse_hi95"] <= 0.5 and \
            all(lr3["UL_over_R0"][r].get("gm") is not None and lr3["UL_over_R0"][r]["rmse_hi95"] < 1.0 for r in IMP_LR3)
        lr3["usefulness"] = {"n_UL": n_ul, "execution_identity": exec_id, "useful": useful}
        if not exec_id:
            verdict["PRACTICAL_SCENE_PORTABILITY"] = "NOT_SUPPORTED"
        else:
            verdict["PRACTICAL_SCENE_PORTABILITY"] = "QUALIFIED" if useful else "EXECUTION_ONLY"
        zv = lr3["ZS_vs_UL"]["primary"]
        zr = lr3["ZS_over_R0"]["primary"]
        if zv is None or n_ul < 2:
            verdict["ZERO_SHOT_GENERALIZATION"] = "NOT_SUPPORTED" if (zr.get("gm") and zr["rmse_lo95"] >= 1.0) else "INCONCLUSIVE"
        elif zv["rmse_hi95"] <= 1.10 and zr.get("gm") is not None and zr["rmse_hi95"] < 1.0:
            verdict["ZERO_SHOT_GENERALIZATION"] = "SUPPORTED"
        elif zv["rmse_lo95"] > 1.10 or (zr.get("gm") is not None and zr["rmse_lo95"] >= 1.0):
            verdict["ZERO_SHOT_GENERALIZATION"] = "NOT_SUPPORTED"
        else:
            verdict["ZERO_SHOT_GENERALIZATION"] = "INCONCLUSIVE"
    else:
        verdict["PRACTICAL_SCENE_PORTABILITY"] = "NOT_EVALUATED"
        verdict["ZERO_SHOT_GENERALIZATION"] = "NOT_EVALUATED"
    an["lr3"] = lr3
    # ------------------------------------------------------------------ readiness
    if (verdict["INPUT_CONTRACT"] == "QUALIFIED" and verdict["CONTROLLED_FIXTURE_PRESERVATION"] == "SUPPORTED" and
            verdict["COST"] == "PRESERVED" and verdict["PRACTICAL_SCENE_PORTABILITY"] == "QUALIFIED"):
        verdict["MAIN_INTEGRATION_READINESS"] = "READY_FOR_EXPERIMENTAL_INTEGRATION_REVIEW"
    elif (verdict["INPUT_CONTRACT"] == "NOT_SUPPORTED" or verdict["CONTROLLED_FIXTURE_PRESERVATION"] == "NOT_SUPPORTED" or
          verdict["COST"] == "FUTILE" or verdict["PRACTICAL_SCENE_PORTABILITY"] in ("NOT_SUPPORTED", "EXECUTION_ONLY")):
        verdict["MAIN_INTEGRATION_READINESS"] = "NOT_READY"
    else:
        verdict["MAIN_INTEGRATION_READINESS"] = "INCONCLUSIVE"
    an["verdict"] = verdict
    C.write(OUT / "analysis.json", an)
    C.write(OUT / "verdict.json", verdict)
    print(json.dumps(verdict, indent=1), flush=True)


if __name__ == "__main__":
    main()
