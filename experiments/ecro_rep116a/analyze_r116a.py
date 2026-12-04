"""WL116A analysis and the frozen decision mapping (protocol/rep116a.json 'verdicts'; numpy / scipy only, no GPU).

Inputs: OUT/stageA (auth, stages, nsys), OUT/stageB (synthetic, replay, devkern, nsys), OUT/stageC (acquisition equivalence),
OUT/timing (final timing of every generation), OUT/stageD (only if Stage D was executed), and WL116's eval items (REP116_OUT,
read-only) for the quality side of the frontier (the exact generations replay them bitwise).
python analyze_r116a.py      -> OUT/analysis/analysis.json, OUT/analysis/verdict.json
"""
import json
import math

import numpy as np

import common_r116a as C
import analyze_r115 as A5  # noqa: E402
import analyze_r114 as A4  # noqa: E402

OUT = C.OUT / "analysis"
REAL = 6
IMP = {"sss": ("silhouette", "material_boundary", "texture_boundary", "sss_interior", "mixed_coverage"),
       "lr3": ("silhouette", "texture_boundary", "fine_geometry", "light_boundary", "mixed_coverage")}
SPP_Q = {"sss": (1, 2, 4, 6, 8), "lr3": (1, 2, 4, 8)}
SFX = {"sss": "", "lr3": "_LR3"}


def rd(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_items(sub):
    d = C.OUT116 / "eval" / sub
    items = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        items[(r["tag"], r["spp"])] = r
    return items


def paired_x(items, views, num, s1, den, s2, roi="primary", min_n=1):
    """realization-paired GM over views of dmse(num_k @ s1) / dmse(den_k @ s2) (den 'R0' realization-free), t interval."""
    per = {}
    for k in range(REAL):
        a = f"{num}_r{k}"
        b = f"{den}_r{k}" if den != "R0" else "R0"
        logs = []
        for v in views:
            i1, i2 = items.get((v, s1)), items.get((v, s2))
            if i1 is None or i2 is None or roi not in i1["rois"] or roi not in i2["rois"] or i1["rois"][roi]["n"] < min_n:
                continue
            if a not in i1["arms"] or b not in i2["arms"]:
                continue
            x, y = A4.dmse(i1, a, roi), A4.dmse(i2, b, roi)
            if x is None or y is None or x <= 0 or y <= 0:
                continue
            logs.append(math.log(x / y))
        if logs:
            per[k] = {"log_gm": float(np.mean(logs)), "views": len(logs)}
    if len(per) < 2:
        return {"gm": None, "n": len(per)}
    gm, lo, hi, n, sd = C.C6.tstat_interval([p["log_gm"] for p in per.values()])
    return A5.sq({"gm": gm, "lo95": lo, "hi95": hi, "n": n, "per_realization": {k: math.exp(p["log_gm"]) for k, p in per.items()},
                  "views": {k: p["views"] for k, p in per.items()}})


def imp_ok(items, views, num, s1, den, s2, scene, lim):
    out = {}
    for roi in IMP[scene]:
        nv = sum(1 for v in views if (v, s1) in items and roi in items[(v, s1)]["rois"] and items[(v, s1)]["rois"][roi]["n"] >= 200)
        if nv < 3:
            continue
        d = paired_x(items, views, num, s1, den, s2, roi, 200)
        out[roi] = {"rmse_gm": d.get("rmse_ratio"), "rmse_hi95": d.get("rmse_hi95"), "ok": d.get("rmse_hi95") is not None and d["rmse_hi95"] <= lim}
    return out


def med(t, k):
    return t["wall"][k]["median"] if k in t["wall"] else None


def frontier(scene, items, views, tim, res):
    """E2E costs (final timing, this resolution) x quality (WL116 eval items) and the frozen routes A / B."""
    T = tim[res]["T"]
    Gg = tim[res]["G"]
    sfx = SFX[scene]
    sub = {"U": med(T, "sub_U"), "T_orig": med(T, "sub_T_orig"), "T_exact": med(T, "sub_T_exact"), "T_exec": med(T, "sub_T_exec"),
           "G_exact": med(Gg, "sub_G_exact"), "G_orig": med(Gg, "sub_G_orig"), "R0": 0.0}
    rec = {"U": med(T, "recon_U"), "T_orig": med(T, "recon_T_orig"), "T_exact": med(T, "recon_T_exec"), "T_exec": med(T, "recon_T_exec"),
           "G_exact": med(Gg, "recon_G_exec"), "G_orig": med(Gg, "recon_G_orig"), "R0": 0.0}
    frames = {s: med(T, f"frame{s}") for s in (1, 2, 4, 6, 8)}
    fam = {"U": "U", "T_orig": f"T{sfx}", "T_exact": f"T{sfx}", "T_exec": f"T{sfx}", "G_exact": f"G{sfx}", "G_orig": f"G{sfx}", "R0": "R0"}
    table = A5.fam_mean_table(items, views, ("R0", "U", f"G{sfx}", f"T{sfx}") + (("R3C",) if scene == "sss" else ("R3U",)), SPP_Q[scene], "primary")
    pts = []
    for arm in ("R0", "U", "G_exact", "T_exact", "T_orig"):
        for s in SPP_Q[scene]:
            f_ = frames.get(s)
            if f_ is None:
                continue
            pts.append({"arm": arm, "spp": s, "e2e_camera_ms": f_ + sub[arm], "e2e_static_ms": f_ + rec[arm],
                        "primary_rmse": table[fam[arm]].get(s)})
    routes = {"A": [], "B": []}
    for X in ("U", "R0"):
        for s in SPP_Q[scene]:
            for s2 in SPP_Q[scene]:
                eT, eX = frames[s] + sub["T_exact"], frames[s2] + sub[X]
                d = paired_x(items, views, f"T{sfx}", s, X, s2)
                if d.get("gm") is None:
                    continue
                row = {"T_spp": s, "X": X, "X_spp": s2, "e2e_T": eT, "e2e_X": eX, "cost_ratio": eT / eX, "rmse_gm": d["rmse_ratio"],
                       "rmse_lo95": d["rmse_lo95"], "rmse_hi95": d["rmse_hi95"]}
                if d["rmse_hi95"] <= 1.05 and eT <= 0.85 * eX:
                    row["imp"] = imp_ok(items, views, f"T{sfx}", s, X, s2, scene, 1.10)
                    row["holds"] = all(r["ok"] for r in row["imp"].values())
                    routes["A"].append(row)
                if abs(eT / eX - 1) <= 0.05 and d["rmse_ratio"] <= 0.90 and d["rmse_hi95"] < 1.0:
                    row = dict(row)
                    row["imp"] = imp_ok(items, views, f"T{sfx}", s, X, s2, scene, 1.10)
                    row["holds"] = all(r["ok"] for r in row["imp"].values())
                    routes["B"].append(row)
    nearest = []                                       # descriptive: for each T@s, the cost-nearest U point and its quality ratio
    for s in SPP_Q[scene]:
        eT = frames[s] + sub["T_exact"]
        best = min(SPP_Q[scene], key=lambda s2: abs(frames[s2] + sub["U"] - eT))
        d = paired_x(items, views, f"T{sfx}", s, "U", best)
        nearest.append({"T_spp": s, "e2e_T": eT, "U_spp": best, "e2e_U": frames[best] + sub["U"], "rmse_gm": d.get("rmse_ratio"),
                        "rmse_hi95": d.get("rmse_hi95")})
    budgets = {}
    for b in (10.0, 15.0, 20.0):
        budgets[f"{int(b)}ms"] = {arm: [s for s in SPP_Q[scene] if frames[s] + sub[arm] <= b] for arm in ("R0", "U", "G_exact", "T_exact", "T_orig")}
    return {"subsystem_ms": sub, "recon_ms": rec, "frames_ms": frames, "quality_table_primary_rmse": table, "points": pts,
            "routes": routes, "route_A_holds": any(r.get("holds") for r in routes["A"]), "route_B_holds": any(r.get("holds") for r in routes["B"]),
            "nearest_cost_U": nearest, "owner_budgets": budgets}


def cost_block(tim):
    out = {}
    for res, r in tim.items():
        if not isinstance(r, dict) or not isinstance(r.get("T"), dict) or "ratios" not in r["T"]:
            continue
        T, Gg = r["T"], r["G"]
        out[res] = {"T": {k: v for k, v in T["ratios"].items()}, "G": {k: v for k, v in Gg["ratios"].items()},
                    "wall_T": {k: v["median"] for k, v in T["wall"].items()}, "wall_G": {k: v["median"] for k, v in Gg["wall"].items()},
                    "tails_T": {k: {"p90": v["p90"], "p99": v["p99"]} for k, v in T["wall"].items()},
                    "graph_device": {**{k: v["median"] for k, v in T["graph_device"].items()}, **{k: v["median"] for k, v in Gg["graph_device"].items()}},
                    "drjit_device": {**T["drjit_device_ms"], **Gg["drjit_device_ms"]}, "pools_mb": {**T["pools_mb"], **Gg["pools_mb"]},
                    "vram": [T["vram"], Gg["vram"]],
                    "bitwise": {"T_graph": T["graph_exec_vs_orig_bitwise"], "T_guides": T["guides_exact_vs_orig_bitwise"],
                                "G_graph": Gg["graph_exec_vs_orig_bitwise"], "G_guides": Gg["guides_exact_vs_orig_bitwise"]}}
    return out


def main():
    P = json.loads((C.HERE / "protocol" / "rep116a.json").read_text(encoding="utf-8"))
    an = {"protocol_sha256": C.file_sha(C.HERE / "protocol" / "rep116a.json")}
    v = {}
    # ---------------------------------------------------------------- Stage A
    A = C.OUT / "stageA"
    an["stageA"] = {"auth": {k: rd(A / f"auth_{k}.json") and {q: rd(A / f"auth_{k}.json").get(q) for q in ("protocol116_ok", "checkpoints_ok", "replay_ok", "replay")}
                             for k in ("sss_1", "sss_2", "sss_3", "lr3")}}
    for sc in ("sss", "lr3"):
        s = rd(A / f"stages_{sc}.json")
        if s:
            an["stageA"][f"stages_{sc}"] = {r: {"wall": {k: x["median"] for k, x in s[r]["wall"].items()},
                                                "graph_device": {k: x["median"] for k, x in s[r]["graph_device"].items()},
                                                "attribution": s[r]["attribution"], "vram": s[r]["vram"], "equality": s[r]["equality"]}
                                            for r in s if isinstance(s[r], dict) and "wall" in s[r]}
            an["stageA"][f"stages_{sc}"]["clean"] = s["clean"]
    an["stageA"]["wl116_timing_replay"] = {sc: rd(C.OUT / "wl116_replay" / "timing" / f"timing_{sc}.json") for sc in ("sss", "lr3")}
    an["stageA"]["nsys"] = {f.stem: rd(f)["per_call"] for f in sorted(A.glob("nsys_*.json")) if rd(f)}
    # ---------------------------------------------------------------- Stage B
    B = C.OUT / "stageB"
    syn = rd(B / "equiv_synthetic.json")
    rep = {sc: rd(B / f"replay_{sc}.json") for sc in ("sss", "lr3")}
    an["stageB"] = {"synthetic": syn and {k: syn[k] for k in ("n_cases", "all_bitwise", "max_normalization_dev", "min_output_nonneg_cases", "constant_max_dev")},
                    "replay": {sc: r and r["totals"] for sc, r in rep.items()},
                    "devkern": {n: rd(C.OUT / "stageB_dev" / f"devkern_{n}.json") for n in ("sss_512x512", "lr3_640x360", "lr3_1280x720")},
                    "nsys": {f.stem: rd(f)["per_call"] for f in sorted(B.glob("nsys_*.json")) if rd(f)}}
    for sc in ("sss", "lr3"):
        s = rd(C.OUT / "stageA" / f"stages_{sc}_stageB.json")
        if s:
            an["stageB"][f"stages_{sc}"] = {r: {"wall_exec_group": {k: x["median"] for k, x in s[r].get("wall_exec_group", {}).items()},
                                                "graph_device_exec_group": {k: x["median"] for k, x in s[r].get("graph_device_exec_group", {}).items()},
                                                "attribution_exec": {k: s[r]["attribution"][k] for k in ("recon_Gx", "recon_Tx") if k in s[r]["attribution"]},
                                                "equality": s[r]["equality"]}
                                            for r in s if isinstance(s[r], dict) and "wall" in s[r]}
    eq_ok = bool(syn and syn["all_bitwise"] and all(r and r["totals"]["outputs"] == r["totals"]["outputs_bitwise"] and
                                                     r["totals"]["graph_checks"] == r["totals"]["graph_bitwise"] for r in rep.values()))
    an["stageB"]["equivalence_bitwise"] = eq_ok
    an["stageB"]["native_repeatability_vs_stored"] = {sc: r and {"metrics": r["totals"]["metrics"], "metrics_bitwise": r["totals"]["metrics_bitwise"],
                                                                  "max_rel_mse_vs_stored": r["totals"]["max_rel_mse_vs_stored"]} for sc, r in rep.items()}
    # ---------------------------------------------------------------- Stage C
    Cc = C.OUT / "stageC"
    acq = {k: rd(Cc / f"acq_equiv_{k}.json") for k in ("sss_CAR1", "sss_CAR2", "lr3")}
    an["stageC"] = {k: a and {q: a.get(q) for q in ("n_views", "all_bitwise", "frame_independence", "first_call_fused_guides_G")} for k, a in acq.items()}
    an["stageC"]["field_timing"] = {k: {q: a[q] for q in a if q.startswith("field_timing")} for k, a in acq.items() if a}
    acq_eq = all(a is not None and a["all_bitwise"] for a in acq.values())
    an["stageC"]["equivalence_bitwise"] = acq_eq
    # ---------------------------------------------------------------- final timing
    tim = {sc: rd(C.OUT / "timing" / f"timing_{sc}.json") for sc in ("sss", "lr3")}
    an["cost"] = {sc: t and {**cost_block(t), "clean": t["clean"], "edits": t.get("edits") and {k: {"wall": {q: x["median"] for q, x in e["wall"].items()},
                                                                                                    "ratios": e["ratios"]} for k, e in t["edits"].items()},
                             "regen_ms": t.get("regen_ms")} for sc, t in tim.items()}
    # ---------------------------------------------------------------- frontier (quality: WL116 items; exact generations replay them)
    it1, il = load_items("CAR1"), load_items("lr3")
    w116 = rd(C.OUT116 / "analysis" / "analysis.json")
    qv = w116["sss_qualification"]["qualified"] if w116 else A5.views_of(it1, "sealed116")
    qlv = w116["lr3_qualification"]["qualified"] if w116 else A5.views_of(il, "final116")
    an["frontier"] = {}
    if tim["sss"]:
        an["frontier"]["sss_512x512"] = frontier("sss", it1, qv, tim["sss"], "512x512")
    if tim["lr3"]:
        an["frontier"]["lr3_640x360"] = frontier("lr3", il, qlv, tim["lr3"], "640x360")
        an["frontier"]["lr3_1280x720_cost_only"] = {"subsystem_ms": {k: med(tim["lr3"]["1280x720"]["T"], f"sub_{k}") for k in ("U", "T_orig", "T_exec", "T_exact")},
                                                    "frames_ms": {s: med(tim["lr3"]["1280x720"]["T"], f"frame{s}") for s in (1, 2, 4, 6, 8)}}
    an["frontier"]["wl116_quality_reference"] = {"sss_T/U_primary_rmse": w116 and w116["sss"].get("T/U|primary"),
                                                  "lr3_T/U_primary": w116 and w116["lr3"].get("T/U|primary")}
    # ---------------------------------------------------------------- Stage D
    D_ = rd(C.OUT / "stageD" / "stageD.json")
    if D_ is None:                                     # Stage D stopped at the gate: summarize the D1 probe and the D2 diagnosis
        pr = {sc: rd(C.OUT / "stageD" / f"probe_{sc}.json") for sc in ("sss", "lr3")}
        dg = {sc: rd(C.OUT / "stageD" / f"probe_{sc}_diag.json") for sc in ("sss", "lr3")}
        rule = {}
        for sc, r in pr.items():
            if not r:
                continue
            a = r["aggregate_mse_ratio"]
            for cand in r["variants"]:
                g = lambda k: a.get(k, {}).get("gm")
                imp = [g(f"T_{cand}/exact|{roi}") for roi in IMP[sc] if g(f"T_{cand}/exact|{roi}") is not None]
                rule[f"{sc}_{cand}"] = {"primary": g(f"T_{cand}/exact|primary"), "transport_boundary": g(f"T_{cand}/exact|transport_boundary"),
                                        "tb_HIGH": g(f"T_{cand}/exact|tb_HIGH"), "max_important": max(imp) if imp else None,
                                        "eligible": bool(g(f"T_{cand}/exact|primary") is not None and g(f"T_{cand}/exact|primary") <= 1.02
                                                         and g(f"T_{cand}/exact|transport_boundary") <= 1.05 and g(f"T_{cand}/exact|tb_HIGH") <= 1.05
                                                         and (not imp or max(imp) <= 1.10))}
        diag = {sc: r and {k: {q: round(x["gm"], 4) for q, x in [(q, r["aggregate_mse_ratio"][q]) for q in r["aggregate_mse_ratio"]]
                               if q.startswith("T_") and q.split("|")[0].endswith(k) and q.split("|")[1] in ("primary", "transport_boundary", "tb_HIGH") + IMP[sc]}
                           for k in ("_feat/exact", "_rel/exact")} for sc, r in dg.items()}
        D_ = {"probe_rule": rule, "diagnosis": diag, "executed": False,
              "verdict": "NOT_EVALUATED" if rule and not any(x["eligible"] for x in rule.values()) else "INCONCLUSIVE",
              "reason": "no candidate met the D1 development rule with the existing checkpoints (amendments D1 / D2)"}
    an["stageD"] = D_
    # ---------------------------------------------------------------- verdicts (frozen mapping)
    faster = all(an["cost"][sc] and all(an["cost"][sc][r]["T"][f"recon_T_exec_over_U"]["ratio"] < an["cost"][sc][r]["T"]["recon_T_orig_over_U"]["ratio"]
                                        for r in an["cost"][sc] if r in ("512x512", "640x360", "1280x720"))
                 for sc in ("sss", "lr3"))
    v["EXACT_EXECUTION"] = "QUALIFIED" if (eq_ok and faster) else ("NOT_SUPPORTED" if (syn and not syn["all_bitwise"]) else "INCONCLUSIVE")
    red = {}
    for sc, res in (("sss", "512x512"), ("lr3", "640x360"), ("lr3", "1280x720")):
        c = an["cost"].get(sc)
        if c and res in c:
            red[f"{sc}_{res}"] = 1.0 - c[res]["T"]["added_acq_T_exact_over_orig"]["ratio"]
    an["exact_acquisition_reduction"] = red
    if not acq_eq:
        v["EXACT_ACQUISITION"] = "NOT_SUPPORTED" if all(a is not None for a in acq.values()) else "INCONCLUSIVE"
    else:
        v["EXACT_ACQUISITION"] = "QUALIFIED" if red and all(x >= 0.20 for x in red.values()) else "NO_MATERIAL_GAIN"
    v["APPROXIMATE_ACQUISITION"] = (D_ or {}).get("verdict", "NOT_EVALUATED")
    approx_used = v["APPROXIMATE_ACQUISITION"] == "SUPPORTED"
    v["QUALITY_PRESERVATION"] = ("SUPPORTED" if (eq_ok and acq_eq) else ("NOT_SUPPORTED" if (syn and not syn["all_bitwise"]) else "INCONCLUSIVE"))
    best = {}
    for sc, res in (("sss", "512x512"), ("lr3", "640x360"), ("lr3", "1280x720")):
        c = an["cost"].get(sc)
        if not c or res not in c:
            continue
        cand = {"T_orig": c[res]["T"]["sub_T_orig_over_U"]["ratio"], "T_exec": c[res]["T"]["sub_T_exec_over_U"]["ratio"],
                "T_exact": c[res]["T"]["sub_T_exact_over_U"]["ratio"]}
        if approx_used and D_ and f"{sc}_{res}" in D_.get("cost_ratio", {}):
            cand["T_approx"] = D_["cost_ratio"][f"{sc}_{res}"]
        best[f"{sc}_{res}"] = {"best": min(cand, key=cand.get), "ratio": min(cand.values()), "all": cand, "met": min(cand.values()) <= 1.15}
    an["budget"] = best
    clean = all(t and t["clean"] for t in tim.values())
    if not clean:
        v["COST_BUDGET"] = "INCONCLUSIVE"
    elif best.get("sss_512x512", {}).get("met") and best.get("lr3_640x360", {}).get("met"):
        v["COST_BUDGET"] = "MET"
    else:
        v["COST_BUDGET"] = "NOT_MET"
    fr = an["frontier"]
    route = any(fr.get(k, {}).get("route_A_holds") or fr.get(k, {}).get("route_B_holds") for k in ("sss_512x512", "lr3_640x360"))
    subset = any(x["met"] for x in best.values())
    if v["QUALITY_PRESERVATION"] == "NOT_SUPPORTED":
        v["QUALITY_PERFORMANCE"] = "NOT_SUPPORTED"
    elif v["QUALITY_PRESERVATION"] == "SUPPORTED" and v["COST_BUDGET"] == "MET":
        v["QUALITY_PERFORMANCE"] = "SUPPORTED"
    elif v["QUALITY_PRESERVATION"] == "SUPPORTED" and (route or subset):
        v["QUALITY_PERFORMANCE"] = "PARTIAL_PRACTICAL_GAIN"
    elif v["QUALITY_PRESERVATION"] == "SUPPORTED":
        v["QUALITY_PERFORMANCE"] = "QUALITY_GAIN_COST_UNQUALIFIED"
    else:
        v["QUALITY_PERFORMANCE"] = "INCONCLUSIVE"
    if v["EXACT_EXECUTION"] == "QUALIFIED" and v["QUALITY_PRESERVATION"] == "SUPPORTED" and v["COST_BUDGET"] == "MET":
        v["MAIN_INTEGRATION_CANDIDACY"] = "READY_FOR_REVIEW"
    elif (not best.get("sss_512x512", {}).get("met", True)) or v["QUALITY_PRESERVATION"] == "NOT_SUPPORTED" or v["EXACT_EXECUTION"] == "NOT_SUPPORTED":
        v["MAIN_INTEGRATION_CANDIDACY"] = "NOT_READY"
    else:
        v["MAIN_INTEGRATION_CANDIDACY"] = "INCONCLUSIVE"
    v["note"] = P["verdicts"]["MAIN_INTEGRATION_CANDIDACY"]["note"] + "; WL116 ECRO_INCREMENTAL_UTILITY stays INCONCLUSIVE (not re-decided)"
    OUT.mkdir(parents=True, exist_ok=True)
    C.write(OUT / "analysis.json", an)
    C.write(OUT / "verdict.json", v)
    print(json.dumps(v, indent=1))
    print("BUDGET", json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
