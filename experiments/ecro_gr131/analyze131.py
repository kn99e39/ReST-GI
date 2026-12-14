"""WL131 analysis (protocol gr131_v1). Written and committed before any primary result was read.

Reads the primary outputs (results/primary/{complete,contract,b1,wl126,h2sub,life,csa}) and applies the frozen verdict
mappings. Where the protocol lists overlapping clauses without a precedence, this script fixes the order
SUPPORTED -> NOT_SUPPORTED -> CONDITIONALLY_SUPPORTED -> INCONCLUSIVE, and an outcome combination the mapping does not
cover is INCONCLUSIVE with the reason stated (disclosed in the worklog as an analysis-time clarification made before results).
python analyze131.py RESULTS_PRIMARY_DIR OUT.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

PROTO = json.loads((Path(__file__).resolve().parent / "protocol" / "gr131.json").read_text(encoding="utf-8"))
REAL = set(PROTO["cases"]["real_scenes"])
SEEDS = PROTO["seeds"]["arms_primary"]
LADDER = PROTO["parameters"]["ladder"]


def load(p):
    return json.loads(Path(p).read_text())


def mstat(x):
    x = np.asarray([v for v in x if v is not None], np.float64)
    if not len(x):
        return dict(n=0, mean=None, se=None)
    return dict(n=int(len(x)), mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0)


def compare(cand, ref):
    """Protocol significance rules on seed means (Welch)."""
    if not cand["n"] or not ref["n"]:
        return dict(cls="missing")
    d = cand["mean"] - ref["mean"]
    se = math.hypot(cand["se"], ref["se"])
    m = ref["mean"]
    imp = d < 0 and abs(d) > 2 * se and abs(d) >= 0.05 * m
    reg = d > 0 and d > 2 * se and d >= 0.10 * m
    return dict(delta=d, se=se, rel=d / m if m else None, cls="improvement" if imp else ("regression" if reg else "neutral"),
                non_inferior=bool(d <= 2 * se + 0.05 * m))


def verdict_count(rows, unit_name):
    """GR-H1 / GR-H2 mapping over qualified units: rows = [dict(case, qualified, cls)]."""
    q = [r for r in rows if r["qualified"]]
    Q = len(q)
    imp = [r for r in q if r["cls"] == "improvement"]
    reg = [r for r in q if r["cls"] == "regression"]
    real_imp = any(r["case"] in REAL for r in imp)
    info = dict(qualified=Q, improvements=len(imp), regressions=len(reg), real_scene_improvement=real_imp,
                improved=[r["case"] for r in imp], regressed=[r["case"] for r in reg], unit=unit_name)
    if Q < 4:
        return "INCONCLUSIVE", dict(info, reason="fewer than 4 qualified cases")
    if len(imp) >= 2 * Q / 3 and real_imp and not reg:
        return "SUPPORTED", info
    if len(imp) < Q / 2 or len(reg) >= Q / 3:
        return "NOT_SUPPORTED", info
    if (len(imp) >= 2 * Q / 3 and real_imp and reg) or (Q / 2 <= len(imp) < 2 * Q / 3 and not reg):
        return "CONDITIONALLY_SUPPORTED", info
    return "INCONCLUSIVE", dict(info, reason="outcome combination not covered by the frozen mapping")


# ------------------------------------------------------------------------------------------------------------ static
def b1_case(r):
    arms = r["arms"]

    def per(base, field="physical", key="total_l1"):
        return [arms[f"{base}_s{s}"][field][key] for s in SEEDS if f"{base}_s{s}" in arms]

    out = dict(N=r["N"], n_eval=r["n_eval"], dense_precision=r["dense_precision"],
               dense_pooled=r["dense_precision"]["physical"] / 2, arms={}, discovery=r["discovery_eval_receivers"],
               t_hierarchy=r.get("t_hierarchy"))
    out["arms"]["R0"] = {k: arms["R0"]["physical"][k] for k in ("total_l1", "missing_share", "within_l1", "signed")}
    for K in LADDER:
        for base in (f"R1_SA_{K}", f"R1_A_{K}", f"R3_{K}", f"R4_{K}"):
            e = dict(total=mstat(per(base)), missing=mstat(per(base, key="missing_share")), within=mstat(per(base, key="within_l1")),
                     signed=mstat(per(base, key="signed")), cancellation=mstat(per(base, key="cancellation")),
                     trace_s=mstat([arms[f"{base}_s{s}"]["trace_seconds"] for s in SEEDS if f"{base}_s{s}" in arms]),
                     expectation=r["expectation_physical"].get(base),
                     endpoint_outside=sum(arms[f"{base}_s{s}"]["endpoint"]["endpoint_outside_patch_box"] for s in SEEDS if f"{base}_s{s}" in arms))
            for f in ("diffuse", "lobe"):
                e[f"total_{f}"] = mstat(per(base, f))
            if base.startswith("R3"):
                e["alloc_s"] = mstat([arms[f"{base}_s{s}"]["alloc_seconds"] for s in SEEDS if f"{base}_s{s}" in arms])
            if base.startswith("R4"):
                e["alloc_s"] = mstat([arms[f"{base}_s{s}"]["alloc_seconds_incl_pilot_trace"] for s in SEEDS if f"{base}_s{s}" in arms])
                e["techniques"] = {k: mstat([arms[f"{base}_s{s}"][k] for s in SEEDS if f"{base}_s{s}" in arms])
                                   for k in ("candidates", "observed", "refuted", "unobserved", "techniques", "tech_rays")}
            out["arms"][base] = e
    a = out["arms"]
    best = min(v for v in (a["R1_SA_512"]["total"]["mean"], a["R3_512"]["total"]["mean"], a["R4_512"]["total"]["mean"]) if v is not None)
    out["qualified"] = bool(out["dense_pooled"] <= best / 3)
    return out


def wl126_case(r):
    arms = r["arms"]

    def per(base, key="total_l1"):
        return [arms[f"{base}_s{s}"][key] for s in SEEDS if f"{base}_s{s}" in arms]

    out = dict(dense=r["dense"], dense_pooled=r["dense"]["precision_pooled_est"], arms={}, discovery=r["discovery"])
    out["arms"]["R0"] = {k: arms["R0"][k] for k in ("total_l1", "missing_share", "within_l1", "signed")}
    for K in LADDER:
        for base in (f"R1_SA_{K}", f"R1_A_{K}", f"R3_{K}", f"R4_{K}"):
            e = dict(total=mstat(per(base)), missing=mstat(per(base, "missing_share")), within=mstat(per(base, "within_l1")),
                     signed=mstat(per(base, "signed")), cancellation=mstat(per(base, "cancellation")),
                     expectation=r["expectation"].get(base))
            out["arms"][base] = e
    a = out["arms"]
    best = min(v for v in (a["R1_SA_512"]["total"]["mean"], a["R3_512"]["total"]["mean"], a["R4_512"]["total"]["mean"]) if v is not None)
    out["qualified"] = bool(out["dense_pooled"] <= best / 3)
    return out


def ladder_keq(a, cand_total):
    """K_eq for R1_SA: piecewise log-log interpolation of its seed-mean ladder (128, 256, 512); outside that range,
    extrapolation by the least-squares log-log slope of the three points (labelled 'extrapolated')."""
    K = np.array(sorted(LADDER), np.float64)
    y = np.array([a[f"R1_SA_{int(k)}"]["total"]["mean"] for k in K], dtype=object)
    if cand_total is None or any(v is None for v in y):
        return dict(K_eq=None, reason="ladder or candidate missing")
    y = y.astype(np.float64); lk, ly, lc = np.log(K), np.log(y), math.log(cand_total)
    b, c = np.polyfit(lk, ly, 1)
    ext = True
    for i in range(len(K) - 1):
        lo, hi = sorted((ly[i], ly[i + 1]))
        if lo <= lc <= hi and ly[i] != ly[i + 1]:
            t = (lc - ly[i]) / (ly[i + 1] - ly[i]); keq = float(np.exp(lk[i] + t * (lk[i + 1] - lk[i]))); ext = False
            break
    if ext:
        anchor = len(K) - 1 if lc < ly[-1] else 0
        keq = float(np.exp(lk[anchor] + (lc - ly[anchor]) / b)) if b < 0 else None
    return dict(slope=float(b), K_eq=keq, saving=(keq / 512) if keq else None, extrapolated=bool(ext),
                monotone=bool(np.all(np.diff(ly) < 0)))


# ------------------------------------------------------------------------------------------------------------ main
def main():
    P = Path(sys.argv[1]); out_p = Path(sys.argv[2])
    A = dict(protocol=PROTO["protocol"], gates={}, static={}, verdicts={})
    for g in ("complete", "contract"):
        f = P.parent.parent / "logs" / f"gate_{g}.json"
        A["gates"][g] = load(f) if f.exists() else None
    # contracts
    A["contracts"] = {}
    for f in sorted((P / "contract").glob("contract_*.json")):
        r = load(f)
        A["contracts"][r["case"]] = dict(C5=r["C5"], C4a={k: {kk: v.get(kk) for kk in ("pooled_rel", "pooled_z", "ks_t_p", "max_abs_z", "cells_abs_t_gt5", "expected_cells_abs_t_gt5")}
                                                         for k, v in r["C4a"].items()},
                                         C4b={fld: {k: {kk: v.get(kk) for kk in ("pooled_rel", "pooled_se_rel", "pooled_z", "expectation_l1")}
                                                    for k, v in x["arms"].items()} for fld, x in r["C4b"].items()})
    A["complete"] = {}
    for f in sorted((P / "complete").glob("complete_*.json")):
        r = load(f)
        A["complete"][f.stem] = {k: r[k] for k in ("relation_q_vs_state_rays_q", "control_offsets_copy_equal", "completeness_native",
                                                    "discovery", "completeness_native_all", "discovery_all", "N", "nodes") if k in r}
    # static
    rows_h1, rows_h2, rows_h2b, econ = [], [], [], {}
    for f in sorted((P / "b1").glob("b1_*.json")):
        r = load(f); c = r["case"]
        s = b1_case(r); s["lineage"] = "B1-Q"; A["static"][c] = s
        a = s["arms"]
        s["R3_vs_R1SA"] = compare(a["R3_512"]["total"], a["R1_SA_512"]["total"])
        s["R4_vs_R3"] = compare(a["R4_512"]["total"], a["R3_512"]["total"])
        s["R4_vs_R1SA"] = compare(a["R4_512"]["total"], a["R1_SA_512"]["total"])
        s["R3_vs_R1A"] = compare(a["R3_512"]["total"], a["R1_A_512"]["total"])
        rows_h1.append(dict(case=c, qualified=s["qualified"], cls=s["R3_vs_R1SA"]["cls"]))
        rows_h2.append(dict(case=c, qualified=s["qualified"], cls=s["R4_vs_R3"]["cls"]))
        # economics (B1-Q: separately measured trace / allocation / discovery seconds)
        disc = s["discovery"]["seconds"]
        e = {}
        for cand in ("R3", "R4"):
            ke = ladder_keq(a, a[f"{cand}_512"]["total"]["mean"])
            parts_ = [a[f"{cand}_512"]["trace_s"]["mean"], a[f"{cand}_512"]["alloc_s"]["mean"], disc, s["t_hierarchy"] or 0]
            t_c = sum(parts_) if all(v is not None for v in parts_) else None
            t_r = a["R1_SA_512"]["trace_s"]["mean"] * ke["K_eq"] / 512 if ke.get("K_eq") else None
            e[cand] = dict(ke, t_candidate_s=t_c, t_R1_at_Keq_s=t_r, cheaper=(bool(t_c < t_r) if (t_r is not None and t_c is not None) else None),
                           parts=dict(trace=a[f"{cand}_512"]["trace_s"]["mean"], alloc=a[f"{cand}_512"]["alloc_s"]["mean"],
                                      discovery=disc, hierarchy=s["t_hierarchy"]))
        econ[c] = dict(qualified=s["qualified"], **e)
    for f in sorted((P / "wl126").glob("wl126_*.json")):
        r = load(f); c = r["tag"]
        s = wl126_case(r); s["lineage"] = "WL86"; A["static"][c] = s
        a = s["arms"]
        s["R3_vs_R1SA"] = compare(a["R3_512"]["total"], a["R1_SA_512"]["total"])
        s["R4_vs_R3"] = compare(a["R4_512"]["total"], a["R3_512"]["total"])
        s["R4_vs_R1SA"] = compare(a["R4_512"]["total"], a["R1_SA_512"]["total"])
        s["R3_vs_R1A"] = compare(a["R3_512"]["total"], a["R1_A_512"]["total"])
        rows_h1.append(dict(case=c, qualified=s["qualified"], cls=s["R3_vs_R1SA"]["cls"]))
        rows_h2.append(dict(case=c, qualified=s["qualified"], cls=s["R4_vs_R3"]["cls"]))
        econ[c] = dict(qualified=s["qualified"], counts_only=True,
                       **{cand: ladder_keq(a, a[f"{cand}_512"]["total"]["mean"]) for cand in ("R3", "R4")})
    A["economics"] = econ
    v, info = verdict_count(rows_h1, "R3 vs R1_SA at 512")
    A["verdicts"]["GR-H1"] = dict(verdict=v, **info)
    gates_ok = all(A["gates"].get(g) and not A["gates"][g]["stop"] for g in ("complete", "contract"))
    if gates_ok:
        v, info = verdict_count(rows_h2, "R4 vs R3 at 512")
        A["verdicts"]["GR-H2"] = dict(verdict=v, **info)
    else:
        A["verdicts"]["GR-H2"] = dict(verdict="NOT_EVALUATED", reason="R3 contract gate not passed")
    # H5 (B1-Q cases with measured times; WL126 fixtures counts only)
    for cand in ("R3", "R4"):
        q = [c for c, e in econ.items() if e["qualified"] and not e.get("counts_only") and e[cand]["cheaper"] is not None]
        ch = [c for c in q if econ[c][cand]["cheaper"]]
        if not q:
            vv = "INCONCLUSIVE"
        elif len(ch) >= 2 * len(q) / 3:
            vv = "SUPPORTED"
        elif len(q) - len(ch) >= 2 * len(q) / 3:
            vv = "NOT_SUPPORTED"
        else:
            vv = "MIXED"
        A["verdicts"][f"GR-H5_{cand}"] = dict(verdict=vv, qualified_timed=q, cheaper=ch,
                                              note="WL126 fixtures: counts only (no separately measured trace time), excluded from the time rule")
    # H3
    h3 = dict(views={})
    units, contract_failed = [], False
    for f in sorted((P / "h2sub").glob("h2sub_*.json")):
        r = load(f); vname = r["view"]; arms = r["arms"]
        need = [f"{k}_s{s}" for k in ("R1_SA", "R1_A", "R3", "R4") for s in SEEDS]
        missing = [k for k in need if k not in arms]
        if missing:
            contract_failed = True
        vr = dict(precision=r["precision_halfA_vs_B"], missing=missing, units={})
        for snd in ("FF", "SS"):
            for sd in (1268101, 1268102):
                key = f"{snd}/{sd}"
                g = lambda base: mstat([arms[f"{base}_s{s}"][key]["err_vs_TB"] for s in SEEDS if f"{base}_s{s}" in arms])
                r1, r1a, r3, r4 = g("R1_SA"), g("R1_A"), g("R3"), g("R4")
                r0, r2 = arms["R0"][key]["err_vs_TB"], arms["R2"][key]["err_vs_TB"]
                ent = dict(R0=r0, R2=r2, R1_SA=r1, R1_A=r1a, R3=r3, R4=r4,
                           R3_vs_R1SA=compare(r3, r1), R4_vs_R1SA=compare(r4, r1), R4_vs_R3=compare(r4, r3))
                den = r1["mean"] - r2
                meaningful = bool(den > 2 * r1["se"] + r["precision_halfA_vs_B"])
                ent["recovery_meaningful"] = meaningful
                if meaningful:
                    ent["recovery_R3"] = (r1["mean"] - r3["mean"]) / den
                    ent["recovery_R4"] = (r1["mean"] - r4["mean"]) / den
                vr["units"][key] = ent
        q = vr["precision"] <= 0.5 * vr["units"]["FF/1268101"]["R1_SA"]["mean"]
        vr["qualified"] = bool(q)
        vr["witness"] = {k: arms[k].get("witness") for k in arms if arms[k].get("witness")}
        h3["views"][vname] = vr
        if q:
            for snd in ("FF", "SS"):
                units.append(dict(view=vname, sender=snd, ni=vr["units"][f"{snd}/1268101"]["R3_vs_R1SA"]["non_inferior"],
                                  ni_R4=vr["units"][f"{snd}/1268101"]["R4_vs_R1SA"]["non_inferior"]))
    if contract_failed:
        vv = "CONTRACT_FAILED"
    elif not units:
        vv = "INCONCLUSIVE"
    elif all(u["ni"] for u in units):
        vv = "SUPPORTED"
    elif sum(u["ni"] for u in units) >= 2 * len(units) / 3:
        vv = "CONDITIONALLY_SUPPORTED"
    else:
        vv = "NOT_SUPPORTED"
    A["h2sub"] = h3
    A["verdicts"]["GR-H3"] = dict(verdict=vv, units=units, R4_non_inferior=sum(u["ni_R4"] for u in units), n_units=len(units))
    # H4
    life = dict(cases={})
    allx, steps, ret_ok, rep_ok = True, 0, True, True
    for f in sorted((P / "life").glob("life_*_head.json")):
        h = load(f); c = h["case"]
        rep_ok &= bool(h["T0_repeat_equal"])
        ed = {}
        for g in sorted((P / "life").glob(f"life_{c}_*.json")):
            if g.name.endswith("_head.json"):
                continue
            e = load(g)
            st = []
            for s in e["steps"]:
                steps += 1
                allx &= bool(s["selective_vs_fresh"]["exact"])
                if "return_to_T0_selective" in s:
                    ret_ok &= bool(s["return_to_T0_selective"]["exact"])
                acc = s["accounting"]
                st.append(dict(step=s["step"], op=s["op"], exact=s["selective_vs_fresh"]["exact"],
                               D_frac=acc["D"] / acc["receivers"], retraced={p: acc[p]["retraced_frac"] for p in ("r3", "p1", "p2")},
                               retraced_changed={p: acc[p]["retraced_and_changed_vs_stored"] for p in ("r3", "p1", "p2")},
                               changed_vs_prev={p: s["changed_vs_prev_fresh"][p]["changed"] for p in ("r3", "p1", "p2")},
                               rays={p: acc[p]["rays"] for p in ("r3", "p1", "p2")},
                               fresh_s=s["fresh_s"], selective_s=s["selective_s"], identity=s["pose_is_identity"],
                               return_exact=s.get("return_to_T0_selective", {}).get("exact"), gpu_peak_GB=s["gpu_peak_GB"],
                               # Amendment 1 item 2: raw diagnostic differences (not persistent state), reported separately
                               raw_diagnostic=s["selective_vs_fresh"].get("raw_diagnostic")))
            ed[e["id"]] = st
        life["cases"][c] = dict(N=h["N"], T0_repeat_equal=h["T0_repeat_equal"], T0_rays=h["T0_rays"], edits=ed)
    life["steps"] = steps
    expected = 32
    if not allx or not ret_ok or not rep_ok:
        vv = "CONTRACT_FAILED"
    elif steps < expected:
        vv = "INCONCLUSIVE"
    else:
        vv = "SUPPORTED"
    A["lifecycle"] = life
    A["verdicts"]["GR-H4"] = dict(verdict=vv, steps=steps, expected_steps=expected, all_exact=allx, return_to_T0_exact=ret_ok,
                                  T0_repeat_equal=rep_ok,
                                  persistent_state="gr131_amendment1 item 2: exact = every persistent field bitwise; raw miss "
                                                   "hbin and flags bit 1 are diagnostic fields reported per step (raw_diagnostic)")
    # CSA
    A["csa"] = {f.stem: load(f) for f in sorted((P / "csa").glob("csa_*.json"))}
    # H6 (K2 measured)
    sep = [(w["receiver_sep_functional"], w["receiver_sep_pointwise"], w["sender_sep_functional"], w["sender_sep_pointwise"])
           for vr in h3["views"].values() for k, w in vr["witness"].items() if k.startswith(("R3", "R4")) and w.get("receiver_pairs")]
    k2 = dict(n=len(sep))
    if sep:
        s_ = np.array([[x if x is not None else np.nan for x in t] for t in sep])
        k2.update(receiver_functional_min=float(np.nanmin(s_[:, 0])), receiver_pointwise_max=float(np.nanmax(s_[:, 1])),
                  sender_functional_min=float(np.nanmin(s_[:, 2])), sender_pointwise_max=float(np.nanmax(s_[:, 3])))
    A["verdicts"]["GR-H6"] = dict(K1="analysis", K2=k2, K3="analysis", K4="analysis")
    out_p.write_text(json.dumps(A, indent=1, default=float))
    print(json.dumps(A["verdicts"], indent=1, default=float))


if __name__ == "__main__":
    main()
