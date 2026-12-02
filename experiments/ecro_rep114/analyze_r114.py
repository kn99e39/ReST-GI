"""WL114 analysis and frozen decision mapping (protocol rep114.json decision; numpy / scipy only, no GPU).

python analyze_r114.py      -> OUT/analysis/analysis.json, OUT/analysis/verdict.json
"""
import json
import math
from collections import defaultdict

import numpy as np

import common_r114 as C

P = C.P
OUT = C.OUT / "analysis"
REAL = 6
DEC_ROIS = ("silhouette", "sss_interior", "material_boundary")
BIAS_ROIS = ("primary", "sss_interior", "silhouette", "material_boundary", "control")


def load(car="CAR1"):
    d = C.OUT / "eval" / car
    items = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        items[(r["tag"], r["spp"])] = r
    return items


def dmse(item, arm, roi="primary", comp="total"):
    """debiased MSE (mean over replicates of MSE - mean reference variance) of an arm on a ROI, or None."""
    if roi not in item["rois"]:
        return None
    if comp == "total":
        ms = [rep[arm]["total"][roi]["mse"] for rep in item["replicates"] if arm in rep]
        vr = item["rois"][roi]["var_ref_total"]
    else:
        ms = [rep[arm][comp][roi] for rep in item["replicates"] if arm in rep]
        vr = item["rois"][roi][f"var_ref_{comp}"]
    if not ms:
        return None
    return float(np.mean(ms)) - vr


def ref2(item, roi="primary", comp="total"):
    return item["rois"][roi][f"ref2_{comp}"]


def rmse(item, arm, roi="primary"):
    d = dmse(item, arm, roi)
    return None if d is None else math.sqrt(max(d, 0.0) / ref2(item, roi))


def arms_of(items):
    a = set()
    for it in items.values():
        a.update(it["arms"])
    return sorted(a)


def fam(arm):
    return arm.split("_r")[0]


def realizations(arms, f):
    return sorted(int(a.split("_r")[1]) for a in arms if fam(a) == f and "_r" in a)


def gm_ratio(items, views, num, den, spp_n, spp_d, roi="primary", min_n=0):
    """GM over views of dMSE(num @ spp_n) / dMSE(den @ spp_d); views with a non-positive term are excluded (reported)."""
    logs, excl = [], []
    for v in views:
        a, b = items.get((v, spp_n)), items.get((v, spp_d))
        if a is None or b is None or roi not in a["rois"] or a["rois"][roi]["n"] < max(min_n, 1):
            continue
        x, y = dmse(a, num, roi), dmse(b, den, roi)
        if x is None or y is None or x <= 0 or y <= 0:
            excl.append(v)
            continue
        logs.append(math.log(x / y))
    return (float(np.mean(logs)) if logs else None), len(logs), excl


def log_gm(items, views, arm, spp, roi="primary", min_n=0):
    logs = []
    for v in views:
        it = items.get((v, spp))
        if it is None or roi not in it["rois"] or it["rois"][roi]["n"] < max(min_n, 1):
            continue
        x = dmse(it, arm, roi)
        if x is None or x <= 0:
            continue
        logs.append(math.log(x / ref2(it, roi)))
    return float(np.mean(logs)) if logs else None


# ------------------------------------------------------------------------------------------------ qualification
def qualify(items, views, arms, spp_grid):
    dec_arms = [a for a in arms if fam(a) in ("R3C", "A", "M")]
    out = {}
    for v in views:
        its = [items[(v, s)] for s in spp_grid if (v, s) in items]
        if not its:
            continue
        it0 = its[0]
        se = math.sqrt(it0["rois"]["primary"]["var_ref_total"] / it0["rois"]["primary"]["ref2_total"])
        mins = [rmse(it, a) for it in its for a in dec_arms]
        mn = min(x for x in mins if x is not None)
        ok = se <= 0.10 * mn
        roi_ok = {}
        it4 = items.get((v, 4))
        for roi in DEC_ROIS:
            if it4 is None or roi not in it4["rois"] or it4["rois"][roi]["n"] < 200:
                continue
            se_r = math.sqrt(it4["rois"][roi]["var_ref_total"] / it4["rois"][roi]["ref2_total"])
            mr = min(x for x in (rmse(it4, a, roi) for a in dec_arms) if x is not None)
            roi_ok[roi] = {"se": se_r, "min_rmse": mr, "ok": se_r <= 0.10 * mr}
        out[v] = {"ref_rel_se": se, "min_arm_rmse": mn, "ratio": se / mn, "primary_ok": ok, "rois": roi_ok,
                  "qualified": ok and all(r["ok"] for r in roi_ok.values())}
    return out


# ------------------------------------------------------------------------------------------------ statistics
def paired_training(items, views, f_num, f_den, real, spp=4, roi="primary", min_n=0):
    per = {}
    for k in real:
        m, n, ex = gm_ratio(items, views, f"{f_num}_r{k}", f"{f_den}_r{k}", spp, spp, roi, min_n)
        if m is not None:
            per[k] = {"log_gm": m, "views": n, "excluded": ex}
    gm, lo, hi, n, sd = C.tstat_interval([p["log_gm"] for p in per.values()]) if len(per) >= 2 else (None,) * 5
    return {"per_realization": {k: math.exp(p["log_gm"]) for k, p in per.items()}, "gm": gm, "lo95": lo, "hi95": hi,
            "n": n, "sd_log": sd, "detail": per}


def cross(items, views, a_num, spp_n, a_den, spp_d, roi="primary", min_n=0):
    """Welch on per-realization log GM dMSE (independent architectures); returns MSE and RMSE ratios."""
    arms = arms_of(items)
    xa = [log_gm(items, views, a, spp_n, roi, min_n) for a in arms if fam(a) == a_num]
    xb = [log_gm(items, views, a, spp_d, roi, min_n) for a in arms if fam(a) == a_den]
    xa, xb = [x for x in xa if x is not None], [x for x in xb if x is not None]
    if len(xa) < 2 or len(xb) < 2:
        return None
    r, lo, hi, df = C.welch_interval(xa, xb)
    return {"mse_ratio": r, "mse_lo95": lo, "mse_hi95": hi, "rmse_ratio": math.sqrt(r), "rmse_lo95": math.sqrt(lo),
            "rmse_hi95": math.sqrt(hi), "df": df, "n": [len(xa), len(xb)]}


def signed_bias(items, views, arm, spp, roi):
    b = [rep[arm]["total"][roi]["bias"] for v in views if (v, spp) in items and roi in items[(v, spp)]["rois"]
         for rep in items[(v, spp)]["replicates"] if rep[arm]["total"][roi]["bias"] is not None]
    return float(np.mean(b)) if b else None


def grad_ratio(items, views, arm, spp, roi="silhouette"):
    g = [rep[arm]["total"][roi]["grad_ratio"] for v in views if (v, spp) in items and roi in items[(v, spp)]["rois"]
         for rep in items[(v, spp)]["replicates"] if rep[arm]["total"][roi].get("grad_ratio") is not None]
    return float(np.mean(g)) if g else None


# ------------------------------------------------------------------------------------------------ accounting
def accounting(items, views, arm, spp=4):
    """Disjoint-class shares of the arm's debiased TOTAL / LOW / HIGH squared error and its bias^2 / variance split."""
    acc = defaultdict(lambda: defaultdict(float))
    for v in views:
        it = items.get((v, spp))
        if it is None:
            continue
        dec = it["decomposition"][arm]
        for q in ("total", "low", "high"):
            for k, x in dec[q].items():
                if k.startswith("cls_") or k in ("all", "shadow", "texture_boundary"):
                    acc[q][k + "|bias2"] += x["sse_bias2"]
                    acc[q][k + "|var"] += x["sse_var"]
                    acc[q][k + "|n"] += x["n_pix"]
    out = {}
    for q, d in acc.items():
        tot = d["all|bias2"] + d["all|var"]
        out[q] = {k.split("|")[0]: {"share": (d[k.split("|")[0] + "|bias2"] + d[k.split("|")[0] + "|var"]) / tot,
                                    "bias2_share_of_class": d[k.split("|")[0] + "|bias2"] / max(d[k.split("|")[0] + "|bias2"] + d[k.split("|")[0] + "|var"], 1e-300),
                                    "pixels": d[k.split("|")[0] + "|n"],
                                    "rel_per_pixel": ((d[k.split("|")[0] + "|bias2"] + d[k.split("|")[0] + "|var"]) / max(d[k.split("|")[0] + "|n"], 1)) /
                                    (tot / max(d["all|n"], 1))}
                  for k in d if k.endswith("|n")}
        out[q]["_total_sse"] = tot
    return out


def coupling(items, views, xfam, real):
    rows = {}
    for k in real:
        arm = f"{xfam}_r{k}"
        num_s = den_s = num_h = num_l = 0.0
        rhos = []
        for v in views:
            it = items.get((v, 4))
            if it is None:
                continue
            ro = it["rois"]
            d_all, d_sh = dmse(it, arm, "all"), dmse(it, arm, "shadow") if "shadow" in ro else None
            den_s += d_all * ro["all"]["n"]
            if d_sh is not None:
                num_s += d_sh * ro["shadow"]["n"]
            num_h += dmse(it, arm, "all", "high") * ro["all"]["n"]
            num_l += dmse(it, arm, "all", "low") * ro["all"]["n"]
            if "shadow" in ro and ro["shadow"]["n"] >= 1000 and d_sh and d_sh > 0:
                pw = it["prior_witness"]["shadow"]["mse_debiased"]
                if pw > 0:
                    rhos.append(math.log(pw / d_sh))
        rows[k] = {"s_shadow": num_s / den_s, "s_H": num_h / (num_h + num_l), "log_rho": float(np.mean(rhos)) if rhos else None,
                   "rho_views": len(rhos)}
    s_sh = float(np.mean([r["s_shadow"] for r in rows.values()]))
    s_h = float(np.mean([r["s_H"] for r in rows.values()]))
    lr = [r["log_rho"] for r in rows.values() if r["log_rho"] is not None]
    rho = math.exp(float(np.mean(lr))) if lr else None
    if rho is not None and (s_sh >= 0.20 or s_h >= 0.30) and rho <= 0.8:
        v = "IDENTIFIED"
    elif (s_sh < 0.10 and s_h < 0.15) or (rho is not None and rho >= 1.25):
        v = "NO_ACTIONABLE_EVIDENCE"
    else:
        v = "UNRESOLVED"
    return {"per_realization": rows, "s_shadow": s_sh, "s_H": s_h, "rho": rho, "verdict": v}


# ------------------------------------------------------------------------------------------------ timing / routes
def timing_ratio(tim, arm, spp, base_arm, base_spp, draws=2000, seed=C.BOOT_SEED):
    a = np.asarray(tim[str(spp)][arm]["ms"])
    b = np.asarray(tim[str(base_spp)][base_arm]["ms"])
    rs = np.random.default_rng(seed)
    bs = [np.median(rs.choice(a, a.size)) / np.median(rs.choice(b, b.size)) for _ in range(draws)]
    return {"ratio": float(np.median(a) / np.median(b)), "lo95": float(np.percentile(bs, 2.5)), "hi95": float(np.percentile(bs, 97.5)),
            "ms": float(np.median(a)), "base_ms": float(np.median(b))}


def routes(items, views, X, tim, spp_grid):
    xarm = {"A": "A_r0", "M": "M_r0"}[X]
    rows = {}
    for s in spp_grid:
        q = cross(items, views, X, s, "R3C", 4)
        t = timing_ratio(tim, xarm, s, "R3C_r0", 4) if tim else None
        rr = {roi: cross(items, views, X, s, "R3C", 4, roi, 200) for roi in DEC_ROIS}
        roi_ok = all(r is not None and r["rmse_ratio"] <= 1.05 and r["rmse_hi95"] <= 1.10 for r in rr.values())
        rows[s] = {"quality": q, "time": t, "rois": rr, "roi_ok": roi_ok}
    ra = [s for s, r in rows.items() if r["quality"] and r["time"] and r["quality"]["rmse_hi95"] <= 1.05 and
          r["time"]["ratio"] <= 0.85 and r["time"]["hi95"] < 1.0 and r["roi_ok"]]
    cand_b = [s for s, r in rows.items() if r["time"] and r["time"]["ratio"] <= 1.0]
    sb = max(cand_b) if cand_b else None
    rb = sb is not None and rows[sb]["quality"] and rows[sb]["quality"]["rmse_ratio"] <= 0.90 and \
        rows[sb]["quality"]["rmse_hi95"] < 1.0 and rows[sb]["roi_ok"]
    return rows, ra, (sb if rb else None), sb


def contract_c(items, views, X, real, spp):
    per = {}
    for k in real:
        arm = f"{X}_r{k}"
        b = {roi: signed_bias(items, views, arm, spp, roi) for roi in BIAS_ROIS}
        g = grad_ratio(items, views, arm, spp)
        per[k] = {"bias": b, "sil_grad_ratio": g,
                  "ok": all(x is not None and abs(x) <= 0.01 for x in b.values() if x is not None) and g is not None and 0.8 <= g <= 1.2}
    rr = {roi: cross(items, views, X, spp, "R3C", 4, roi, 200) for roi in ("silhouette", "material_boundary")}
    roi_ok = all(r is not None and r["rmse_hi95"] <= 1.05 for r in rr.values())
    return {"per_realization": per, "roi_vs_R3C": rr, "pass": all(p["ok"] for p in per.values()) and roi_ok}


# ------------------------------------------------------------------------------------------------ edited states
def edited_qualification(V, xfam, items):
    out = {}
    for tag, v in V.items():
        if v["cls"] != "edited":
            continue
        with np.load(C.OUT / "refs" / "CAR1" / f"{tag}.npz") as z:
            me, ve = z["mean"].astype(np.float64), z["var"].astype(np.float64)
        with np.load(C.OUT / "refs" / "CAR1" / f"{v['base']}.npz") as z:
            mb, vb = z["mean"].astype(np.float64), z["var"].astype(np.float64)
        ae, ab = np.load(C.OUT / "refs" / f"aux_{tag}.npz"), np.load(C.OUT / "refs" / f"aux_{v['base']}.npz")
        valid = (ae["valid_frac"] > 0) & (ab["valid_frac"] > 0)
        if v["edit"] == "geometry":
            sph = C.dilate((ae["cover"][6] > 0) | (ab["cover"][6] > 0), 2)
            stat = valid & (ae["pid"] == ab["pid"]) & ~sph
        else:
            stat = valid
        te, tb_ = me[0:3] + me[3:6] + me[6:9], mb[0:3] + mb[3:6] + mb[6:9]
        change = float(np.abs(te - tb_)[:, stat].mean() / tb_[:, stat].mean())
        noise = float(np.sqrt((ve[12:15] + vb[12:15])[:, stat].mean()) / tb_[:, stat].mean())
        it4 = items.get((tag, 4))
        xs = [rmse(it4, a) for a in it4["arms"] if fam(a) == xfam] if it4 else []
        se = math.sqrt(it4["rois"]["primary"]["var_ref_total"] / it4["rois"]["primary"]["ref2_total"]) if it4 else None
        ref_ok = bool(it4) and se <= 0.10 * min(xs)
        out[tag] = {"edit": v["edit"], "base": v["base"], "stationary_px": int(stat.sum()), "change_rel_l1": change,
                    "noise_rel": noise, "ref_rel_se": se, "ref_ok": ref_ok,
                    "qualified": ref_ok and change >= 0.01 and change >= 10 * noise}
    return out


# ------------------------------------------------------------------------------------------------ main
def table(items, views, arms, spp_grid, roi="primary"):
    t = {}
    for a in arms:
        t[a] = {}
        for s in spp_grid:
            lg = log_gm(items, views, a, s, roi)
            t[a][s] = math.sqrt(math.exp(lg)) if lg is not None else None      # GM relative RMSE over views
    return t


def main():
    import views_r114 as VW
    OUT.mkdir(parents=True, exist_ok=True)
    V = VW.load()
    items = load("CAR1")
    arms = arms_of(items)
    sets = {c: sorted(t for t, v in V.items() if v["cls"] == c) for c in ("sealed", "hist", "held", "dev", "edited")}
    grid = (1, 2, 3, 4, 6, 8, 12)
    res = {"arms": arms}
    qual = qualify(items, sets["sealed"], arms, grid)
    res["qualification"] = qual
    Q = [v for v, q in qual.items() if q["qualified"]]
    res["qualified_sealed"] = Q
    real = {f: realizations(arms, f) for f in ("A", "M", "R3C")}
    res["realizations"] = real
    stageA = C.read(C.OUT / "stageA" / "summary.json") if (C.OUT / "stageA" / "summary.json").exists() else {"pass": False}
    integrity = all(it.get("camera_identity") in (True, None) for it in items.values()) and \
        all(x <= 1e-3 for it in items.values() for x in (it.get("graph_check") or {}).values())
    res["integrity"] = integrity
    fams = ("R3C", "A", "M")
    means = {f: float(np.mean([log_gm(items, Q, f"{f}_r{k}", 4) for k in real[f]])) for f in fams if real[f]}
    Xs = min(means, key=means.get) if means else None
    baseline = "QUALIFIED" if (stageA.get("pass") and len(Q) >= 10 and all(len(real[f]) >= 5 for f in fams) and integrity) else "INCONCLUSIVE"
    res["baseline"] = {"verdict": baseline, "stageA": stageA.get("pass"), "n_qualified": len(Q), "strongest": Xs,
                       "family_log_gm_mse_4spp": means}
    # tables
    res["tables"] = {name: {roi: table(items, vs if name != "sealed" else Q, arms, grid if name == "sealed" else (1, 2, 4, 8), roi)
                            for roi in ("primary",) + DEC_ROIS + ("texture_boundary", "contact")}
                     for name, vs in sets.items()}
    # material
    mat = paired_training(items, Q, "M", "A", sorted(set(real["A"]) & set(real["M"])))
    tex = paired_training(items, Q, "M", "A", sorted(set(real["A"]) & set(real["M"])), roi="texture_boundary", min_n=200)
    if mat["gm"] is not None and mat["gm"] <= 0.90 and mat["hi95"] < 1.0:
        mv = "SUPPORTED"
    elif tex["gm"] is not None and tex["gm"] <= 0.90 and tex["hi95"] < 1.0 and mat["hi95"] is not None and mat["hi95"] <= 1.05:
        mv = "LOCALIZED_SUPPORT"
    elif mat["lo95"] is not None and mat["lo95"] > 0.90:
        mv = "NOT_SUPPORTED"
    else:
        mv = "INCONCLUSIVE"
    regional = {roi: paired_training(items, Q, "M", "A", sorted(set(real["A"]) & set(real["M"])), roi=roi, min_n=200)
                for roi in ("primary",) + DEC_ROIS + ("texture_boundary", "contact", "cell_seam", "shadow")}
    res["material"] = {"verdict": mv, "primary": mat, "texture_boundary": tex, "regional": regional,
                       "by_spp": {s: paired_training(items, Q, "M", "A", sorted(set(real["A"]) & set(real["M"])), spp=s)
                                  for s in grid}}
    # quality-performance
    tim_p = C.OUT / "timing" / "timing.json"
    tim = C.read(tim_p) if tim_p.exists() else None
    X = "A" if means.get("A", 1e9) <= means.get("M", 1e9) else "M"
    qp = {"candidate": X}
    if tim:
        rows, ra, rb, sb = routes(items, Q, X, tim["static"]["result"], grid)
        point = (ra[0] if ra else rb) or 4
        cc = contract_c(items, Q, X, real[X], point)
        clean = tim["static"]["clean"]
        if baseline != "QUALIFIED" or not clean:
            qv = "INCONCLUSIVE"
        elif (ra or rb) and cc["pass"]:
            qv = "SUPPORTED"
        elif ra or rb:
            qv = "FRONTIER_GAIN_BUT_QUALITY_UNQUALIFIED"
        else:
            qv = "NOT_SUPPORTED"
        qp.update({"rows": rows, "route_A_points": ra, "route_B_point": rb, "route_B_largest_equal_cost": sb,
                   "contract_C": cc, "static_clean": clean, "verdict": qv})
        qp["contract_C_all_arms_4spp"] = {f: contract_c(items, Q, f, real[f], 4) for f in fams if real[f]}
    else:
        qp["verdict"] = "INCONCLUSIVE"
    res["quality_performance"] = qp
    # equal-spp comparisons
    res["equal_spp"] = {s: {"A_vs_R3C": cross(items, Q, "A", s, "R3C", s), "M_vs_R3C": cross(items, Q, "M", s, "R3C", s)} for s in grid}
    # accounting and coupling
    if Xs:
        res["accounting"] = {f: {k: accounting(items, Q, f"{f}_r{k}") for k in real[f]} for f in fams}
        res["accounting_R0"] = accounting(items, Q, "R0")
        res["coupling"] = coupling(items, Q, Xs, real[Xs])
    # edited
    eq = edited_qualification(V, Xs, items) if Xs else {}
    EQ = [t for t, e in eq.items() if e["qualified"]]
    res["edited"] = {"qualification": eq, "qualified": EQ,
                     "material": paired_training(items, EQ, "M", "A", sorted(set(real["A"]) & set(real["M"]))) if len(EQ) >= 2 else None,
                     "claims_allowed": len(EQ) >= 4}
    # CAR2 transfer
    it2 = load("CAR2")
    if it2:
        c2v = sorted({t for t, _ in it2})
        res["car2"] = {"views": c2v, "material": paired_training(it2, c2v, "M", "A", sorted(set(real["A"]) & set(real["M"]))),
                       "tables": table(it2, c2v, arms, (1, 2, 4, 8)),
                       "car1_same_views": table(items, c2v, arms, (1, 2, 4, 8))}
    # physical attribution (held / hist / dev / edited geometry)
    phys = {}
    for name in ("held", "hist", "dev", "edited"):
        rows = {}
        for v in sets[name]:
            it = items.get((v, 4))
            if it is None or it["rois"]["primary"].get("ref2_phys") is None:
                continue
            rows[v] = {a: (float(np.mean([rep[a]["total_phys"]["primary"] for rep in it["replicates"]])) -
                           it["rois"]["primary"]["var_ref_phys"]) / it["rois"]["primary"]["ref2_phys"]
                       for a in ("R0", f"{Xs}_r0")}
        phys[name] = rows
    res["physical"] = phys
    C.write(OUT / "analysis.json", res)
    verdict = {"BASELINE": baseline, "MATERIAL_INFORMATION": mv, "QUALITY_PERFORMANCE": qp["verdict"],
               "REPRESENTATION_COUPLING_OPPORTUNITY": res.get("coupling", {}).get("verdict", "UNRESOLVED"),
               "strongest_conventional": Xs, "qualified_sealed": len(Q)}
    C.write(OUT / "verdict.json", verdict)
    print("VERDICT", verdict, flush=True)


if __name__ == "__main__":
    main()
