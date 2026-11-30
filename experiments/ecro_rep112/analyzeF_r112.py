"""WL112 frozen final analysis (protocol/rep112.json "decision"). numpy only; reads OUT/final.

python analyzeF_r112.py [FINAL_DIR]     -> FINAL_DIR/analysis.json
"""
import math
import sys
from pathlib import Path

import numpy as np

import common_r112 as K
import analyze_r111 as AZ
import analyzeF_r111a as AF

C = K.C
P = C.read(K.HERE / "protocol" / "rep112.json")
D = P["decision"]
GRID = P["quality"]["spp_grid"]
TAGS = P["training"]["tags"]
CAND = P["arms"]["candidate"]
MATCHED = P["arms"]["matched"]
ROIS = ("primary", "sss_interior", "silhouette", "material_boundary", "control", "contact")
BOOT = D["bootstrap_seed"]
DRAWS = 2000


def load(root):
    recs = {}
    for f in sorted((root / "quality").glob("*_spp*.json")):
        r = C.read(f)
        recs[(r["key"], r["spp"])] = r
    return recs


def arms_of(recs):
    r = next(iter(recs.values()))
    return [k for k in r["reps"][0] if k not in ("seed", "graph_vs_eager_rel_l1")]


def tables(recs, target="total"):
    data = {}
    arms = arms_of(recs)
    for (key, spp), r in recs.items():
        for rep in r["reps"]:
            for arm in arms:
                met = rep[arm].get(target)
                if met is None:
                    continue
                for roi, m in met.items():
                    d = data.setdefault(key, {}).setdefault(arm, {}).setdefault(spp, {}).setdefault("single", {}).setdefault(
                        roi, {"mse": [], "bias": [], "var_ref": m["var_ref"], "ref2": m["ref2"], "grad_ratio": [], "grad_error": []})
                    d["mse"].append(m["mse"])
                    d["bias"].append(m["bias"])
                    if "grad_ratio" in m:
                        d["grad_ratio"].append(m["grad_ratio"])
                        d["grad_error"].append(m["grad_error"])
    return data


def comp_cell(recs, key, arm, spp, comp, roi):
    r = recs.get((key, spp))
    if r is None or roi not in r["reps"][0][arm][comp]:
        return None
    x = r["reps"][0][arm][comp][roi]
    return {"mse": [rep[arm][comp][roi]["mse"] for rep in r["reps"]], "var_ref": x["var_ref"] or 0.0, "ref2": x["ref2"]}


def dmse(c, idx=None):
    """Debiased MSE of one (view, arm, spp, roi) cell over replicates (optionally resampled)."""
    m = np.asarray(c["mse"], np.float64)
    if idx is not None:
        m = m[idx]
    return max(m.mean() - c["var_ref"], 1e-30)


def mse_ratio(cells_num, cells_den, seed_):
    """GM over views of debiased-MSE ratio (num / den); paired two-level bootstrap (views, then replicate indices shared by
    num and den: the same seeds). cells_*: list over views. -> point, [lo, hi]."""
    pairs = [(a, b) for a, b in zip(cells_num, cells_den) if a is not None and b is not None]
    if not pairs:
        return None, [float("nan"), float("nan")]
    pt = math.exp(np.mean([math.log(dmse(a) / dmse(b)) for a, b in pairs]))
    rs = np.random.default_rng(seed_)
    bs = []
    for _ in range(DRAWS):
        vs = rs.integers(0, len(pairs), len(pairs))
        logs = []
        for v in vs:
            a, b = pairs[v]
            idx = rs.integers(0, len(a["mse"]), len(a["mse"]))
            logs.append(math.log(dmse(a, idx) / dmse(b, idx)))
        bs.append(math.exp(np.mean(logs)))
    return float(pt), C.ci95(bs)


def cells(data, recs, views, arm, spp, roi="primary", comp="total"):
    if comp == "total":
        return [AZ.cell(data, v, arm, spp, "single", roi) for v in views]
    return [comp_cell(recs, v, arm, spp, comp, roi) for v in views]


def compare(data, recs, views, num, den, spp, seed_, roi="primary", comp="total"):
    pt, ci = mse_ratio(cells(data, recs, views, num, spp, roi, comp), cells(data, recs, views, den, spp, roi, comp), seed_)
    return {"mse_ratio": pt, "ci95": ci}


def qualification(recs, data, views, arms):
    """Reference SE <= 0.10 x the smallest debiased primary RMSE of any decision arm on the grid, and per decision ROI
    <= 0.10 x the smallest RMSE of that ROI at the 4-spp mechanism anchor."""
    out = {}
    for v in views:
        r4 = recs.get((v, 4))
        if r4 is None:
            out[v] = {"qualifies": False, "reason": "missing"}
            continue
        se = r4["ref_precision"]
        mins = min(x for a in arms for s in GRID if (x := AF.rm(data, v, a, s)) is not None)
        roi = {}
        for q in D["decision_rois"]:
            m4 = [x for a in arms if (x := AF.rm(data, v, a, 4, q)) is not None]
            if m4 and q in se:
                roi[q] = {"ref_se": se[q], "min_rmse_4spp": min(m4), "ok": se[q] <= 0.10 * min(m4)}
        ok = se["primary"] <= 0.10 * mins and all(x["ok"] for x in roi.values())
        out[v] = {"ref_se_primary": se["primary"], "min_rmse_primary_grid": mins, "ratio": se["primary"] / mins, "rois": roi,
                  "qualifies": bool(ok)}
    return out


def edited_qualification(root, recs, data):
    out = {}
    for key, s in C.read(root / "states.json").items():
        r3 = AF.rm(data, key, "R3", 4)
        prec = r3 is not None and s["ref_precision"]["primary"] <= 0.10 * r3
        chg = s["total_change"] >= 0.01 and s["total_change"] >= 10 * s["noise_total"]
        out[key] = {**s, "R3_4spp_rmse": r3, "precision_ok": bool(prec), "change_ok": bool(chg), "qualifies": bool(prec and chg)}
    return out


def timing(root):
    t = {}
    for name in ("static", "edit"):
        p = root / "timing" / f"{name}.json"
        if p.exists():
            raw = C.read(p)["times_ms"]
            t[name] = {}
            for k, v in raw.items():
                if not isinstance(v, list):
                    continue
                a, spp = k.rsplit("_", 1)
                names = {"S111A": ["S111A_r0", "S111A_r1"], "R0": ["R0"], "R3": ["R3"]}.get(a, [f"{tg}_{a}" for tg in TAGS])
                for n in names:
                    t[name][f"{n}_{spp}"] = v
    return t


def main(root):
    root = Path(root)
    recs = load(root)
    data = tables(recs)
    t = timing(root)
    V = P["views"]
    dec_all = V["sealed"]
    hist = V["historical"] + V["historical_K"] + V["historical_N"]
    dec_arms = ["R3"] + [f"{tg}_{a}" for tg in TAGS for a in MATCHED]
    res = {"protocol_sha256": C.sha(K.HERE / "protocol" / "rep112.json"), "integrity": AF.integrity(recs)}
    q = qualification(recs, data, dec_all, dec_arms)
    res["qualification"] = q
    dec = [v for v in dec_all if q[v]["qualifies"]]
    dec_ok = len(dec) >= D["min_qualified_decision_views"]
    eq = edited_qualification(root, recs, data)
    res["edited_qualification"] = eq
    qed = [k for k, v in eq.items() if v["qualifies"]]
    res["decision_views"], res["edited_views"] = dec, qed
    ident = all(r.get("camera_identity", {}).get("valid_equal", False) for r in recs.values())
    res["camera_identity_all"] = ident
    # ---- matched comparisons per triplet (mechanism anchor 4 spp)
    mech = {}
    for i, tg in enumerate(TAGS):
        c, b, a, d = (f"{tg}_{x}" for x in (CAND, "B", "A", "D"))
        e = {"C_vs_B": compare(data, recs, dec, c, b, 4, BOOT + 10 * i), "B_vs_A": compare(data, recs, dec, b, a, 4, BOOT + 10 * i + 1),
             "C_vs_A": compare(data, recs, dec, c, a, 4, BOOT + 10 * i + 2), "C_vs_D": compare(data, recs, dec, c, d, 4, BOOT + 10 * i + 3),
             "D_vs_B": compare(data, recs, dec, d, b, 4, BOOT + 10 * i + 4)}
        e["C_vs_B_by_spp"] = {str(s): compare(data, recs, dec, c, b, s, BOOT + 100 + 10 * i + s) for s in GRID}
        e["C_vs_B_rois"] = {roi: compare(data, recs, dec, c, b, 4, BOOT + 200 + 10 * i, roi) for roi in ROIS}
        e["C_vs_B_components"] = {f"{comp}_{roi}": compare(data, recs, dec, c, b, 4, BOOT + 300 + 10 * i, roi, comp)
                                  for comp in ("low", "high") for roi in ("primary", "silhouette", "material_boundary", "sss_interior")}
        e["C_vs_B_edited"] = compare(data, recs, qed, c, b, 4, BOOT + 400 + 10 * i) if qed else None
        e["C_vs_B_historical"] = compare(data, recs, hist, c, b, 4, BOOT + 500 + 10 * i)
        cb = e["C_vs_B"]
        e["C_vs_B_criterion"] = bool(cb["mse_ratio"] is not None and cb["mse_ratio"] <= D["mechanism"]["max_mse_ratio"] and cb["ci95"][1] < 1.0)
        ba = e["B_vs_A"]
        e["generic_pass"] = bool(ba["mse_ratio"] is not None and ba["mse_ratio"] <= D["mechanism"]["max_mse_ratio"] and ba["ci95"][1] < 1.0)
        cd = e["C_vs_D"]
        e["semantic_attribution_pass"] = bool(cd["mse_ratio"] is not None and cd["ci95"][1] < 1.0)
        e["mechanism_pass"] = e["C_vs_B_criterion"] and e["semantic_attribution_pass"]
        e["C_vs_D_rois"] = {roi: compare(data, recs, dec, c, d, 4, BOOT + 600 + 10 * i, roi) for roi in D["localized"]["rois"]}
        e["C_vs_D_components"] = {k: compare(data, recs, dec, c, d, 4, BOOT + 700 + 10 * i, k.split("_", 1)[1], k.split("_", 1)[0])
                                  for k in D["localized"]["components"]}
        okr = lambda x: x["mse_ratio"] is not None and x["mse_ratio"] <= D["mechanism"]["max_mse_ratio"] and x["ci95"][1] < 1.0
        okd = lambda x: x["mse_ratio"] is not None and x["ci95"][1] < 1.0
        loc = [f"roi:{r}" for r in D["localized"]["rois"] if okr(e["C_vs_B_rois"][r]) and okd(e["C_vs_D_rois"][r])]
        loc += [f"comp:{k}" for k in D["localized"]["components"] if okr(e["C_vs_B_components"][k]) and okd(e["C_vs_D_components"][k])]
        e["localized_passes"] = loc
        mech[tg] = e
    res["matched"] = mech
    # ---- routes vs R3 at 4 spp (WL111 rule unchanged) and frontier vs B
    res["routes"] = {}
    for regime, views, treg, off in (("static", dec, "static", 0), ("edited", qed, "edit", 1000), ("historical", hist, "static", 2000)):
        if not views or treg not in t:
            res["routes"][regime] = {"evaluable": False}
            continue
        res["routes"][regime] = {tg: {x: AZ.routes(data, views, t, treg, f"{tg}_{x}", "single", 4, GRID, None, BOOT + off + 10 * i + j)
                                      for j, x in enumerate((CAND, "B", "A"))} for i, tg in enumerate(TAGS)}
    fr = {}
    for i, tg in enumerate(TAGS):
        c, b = f"{tg}_{CAND}", f"{tg}_B"
        tc = AZ.e2e(t, "static", c, 4)[0]
        pts = sorted((s, AZ.e2e(t, "static", b, s)[0]) for s in GRID if AZ.e2e(t, "static", b, s)[0] is not None)
        bracket = next((s for s, e_ in pts if e_ >= tc), None)
        if bracket is None:
            cmp_ = {"mse_ratio": None, "ci95": [None, None]}
        else:
            pt, ci = mse_ratio(cells(data, recs, dec, c, 4), cells(data, recs, dec, b, bracket), BOOT + 3000 + i)
            cmp_ = {"mse_ratio": pt, "ci95": ci}
        overhead = tc / AZ.e2e(t, "static", b, 4)[0] - 1 if tc else None
        fr[tg] = {"C_e2e_4": tc, "B_point_bracketing": bracket, "C4_vs_B_bracket": cmp_, "C_overhead_over_B_4spp": overhead,
                  "pass": bool(cmp_["mse_ratio"] is not None and cmp_["ci95"][1] is not None and cmp_["ci95"][1] < 1.0)}
    res["frontier_vs_B"] = fr
    # ---- contract C per triplet (candidate, static routed point else 4 spp)
    cc = {}
    for i, tg in enumerate(TAGS):
        arm = f"{tg}_{CAND}"
        rr = res["routes"]["static"].get(tg, {}).get(CAND, {}) if res["routes"]["static"].get("evaluable", True) else {}
        p = next((rr[x]["point"] for x in ("A", "B") if rr.get(x, {}).get("pass")), 4)
        c = {"point": p, "bias": {roi: AZ.mean_bias(data, dec, arm, p, "single", roi) for roi in C.BIAS_ROIS},
             "silhouette_grad_ratio": AZ.mean_grad(data, dec, arm, p, "single"),
             "boundary_vs_R3": {roi: AZ.ratio_ci(data, dec, (arm, p, "single"), ("R3", 4, "single"), roi, BOOT + 4000 + i)
                                for roi in ("silhouette", "material_boundary")}}
        c["pass"] = bool(all(b is not None and abs(b) <= 0.01 for b in c["bias"].values())
                         and c["silhouette_grad_ratio"] is not None and 0.8 <= c["silhouette_grad_ratio"] <= 1.2
                         and all(v[1][1] <= 1.05 for v in c["boundary_vs_R3"].values()))
        cc[tg] = c
    res["contract_C"] = cc
    # ---- descriptive tables
    res["per_view_4spp"] = {v: {a: AF.rm(data, v, a, 4) for a in arms_of(recs)} for v in dec + hist + qed}
    res["mean_rmse"] = {s: {a: float(np.mean([x for v in dec if (x := AF.rm(data, v, a, s)) is not None]))
                            for a in arms_of(recs)} for s in GRID}
    res["decomposition_4spp"] = {a: {f"{c}_{roi}": {k: float(np.mean([recs[(v, 4)]["decomposition"][a][c][roi][k] for v in dec
                                                                       if roi in recs[(v, 4)]["decomposition"][a][c]
                                                                       and recs[(v, 4)]["decomposition"][a][c][roi][k] is not None]))
                                                    for k in ("rel_rmse", "rel_bias_rms", "rel_std")}
                                     for c in ("total", "low", "high") for roi in ROIS}
                                 for a in arms_of(recs)}
    res["timing"] = {k: {kk: AZ.med(vv) for kk, vv in v.items()} for k, v in t.items()}
    comp = root / "timing" / "components.json"
    if comp.exists():
        cj = C.read(comp)["components"]
        res["timing"]["components"] = {"median_ms": cj["median_ms"], "taps_median_ms": cj["taps_median_ms"], "torch_memory": cj["torch_memory"]}
    # ---- verdict
    allp = lambda key: all(mech[tg][key] for tg in TAGS)
    route_static = all(any(res["routes"]["static"].get(tg, {}).get(CAND, {}).get(x, {}).get("pass") for x in ("A", "B")) for tg in TAGS) \
        if res["routes"]["static"].get("evaluable", True) else False
    front_b = all(fr[tg]["pass"] for tg in TAGS)
    cpass = all(cc[tg]["pass"] for tg in TAGS)
    excl = all(C.read(root / "timing" / f"{n}.json")["exclusivity"] for n in ("static", "edit")) if t else False
    integ = res["integrity"]["graph_eager_ok"] and res["integrity"]["seeds_unique"] and ident
    loc_all = sorted(set.intersection(*[set(mech[tg]["localized_passes"]) for tg in TAGS])) if TAGS else []
    if not (dec_ok and integ and excl):
        verdict = "INCONCLUSIVE"
    elif allp("mechanism_pass") and route_static and front_b and cpass:
        verdict = "ECRO_AWARE_FRONTIER_SUPPORTED"
    elif allp("mechanism_pass"):
        verdict = "ECRO_INFORMATION_SUPPORTED_ONLY"
    elif loc_all:
        verdict = "LOCALIZED_MECHANISM_SUPPORT"
    elif allp("generic_pass"):
        verdict = "GENERIC_TRANSPORT_ONLY_SUPPORTED"
    else:
        verdict = "NOT_SUPPORTED"
    res["verdict_inputs"] = {"decision_views_qualified": len(dec), "decision_set_ok": dec_ok, "integrity": integ, "camera_identity": ident,
                             "timing_exclusivity": excl, "mechanism_all": allp("mechanism_pass"), "generic_all": allp("generic_pass"),
                             "semantic_attribution_all": allp("semantic_attribution_pass"), "C_vs_B_criterion_all": allp("C_vs_B_criterion"), "route_static_all": route_static,
                             "frontier_vs_B_all": front_b, "contract_C_all": cpass, "localized_common": loc_all,
                             "edited": {"qualifying": qed, "claim_allowed": len(qed) >= D["min_qualified_edited_states"]}}
    res["verdict"] = verdict
    C.write(root / "analysis.json", res)
    print("VERDICT", verdict, res["verdict_inputs"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else K.OUT / "final")
