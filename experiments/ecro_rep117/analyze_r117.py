"""WL117 analysis and the frozen decision mapping (protocol/rep117.json; numpy only, no GPU; run on the Main host where the evidence is).

Inputs (OUT = REP117_OUT): auth/auth.json, native_main/ (Main's own native tests on the imported copy), tests/test_<scene>.json,
refs_check_<scene>.json, eval_replay/{CAR1,lr3} (+ WL116's stored eval items, read-only), eval_fresh/{CAR1,lr3}, timing/timing_<scene>.json.
python analyze_r117.py      -> OUT/analysis/analysis.json, OUT/analysis/verdict.json
"""
import json
import math

import numpy as np

import common_r117 as C
import analyze_r114 as A4  # noqa: E402
import analyze_r115 as A5  # noqa: E402
import analyze_r116 as A6  # noqa: E402
import analyze_r116a as A6A  # noqa: E402

OUT = C.OUT / "analysis"
REAL = 6
TOL = {"table_rel_l1": 1e-4, "table_max_rel": 1e-2, "frame_mean_rel": 1e-4, "shift_max": 1e-2}
IMP = {"sss": A6.IMP_SSS, "lr3": A6.IMP_LR3}
SPP_Q = {"sss": (1, 2, 4, 6, 8), "lr3": (1, 2, 4, 8)}
SFX = {"sss": "", "lr3": "_LR3"}
DEC_RES = {"sss": "512x512", "lr3": "640x360"}
SUB = {"sss": "CAR1", "lr3": "lr3"}


def rd(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load(d):
    items = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        items[(r["tag"], r["spp"])] = r
    return items


def hi(d):
    return None if not d or d.get("gm") is None else d["hi95"]


def lo(d):
    return None if not d or d.get("gm") is None else d["lo95"]


def tstat(logs):
    gm, l_, h_, n, sd = C.C6A.C6.tstat_interval(logs)
    return {"gm": gm, "lo95": l_, "hi95": h_, "n": n, "sd_log": sd}


# ------------------------------------------------------------------------------------------------ upstream / native / information
def upstream(an):
    au = rd(C.OUT / "auth" / "auth.json") or {}
    man = json.loads((C.HERE / "upstream" / "manifest117.json").read_text(encoding="utf-8"))
    ml = rd(C.OUT / "native_main" / "main_test117_lr3.json") or {}
    mb = rd(C.OUT / "native_main" / "main_bench117_rep.json") or {}
    lr3_exec = {k: v for k, v in ml.items() if k.endswith("_pass")}
    lr3_ok = bool(lr3_exec) and all(v for v in lr3_exec.values() if v is not None)
    car = ((mb.get("arms") or {}).get("CAR1") or {}).get("checks") or {}
    rel = {k: v for k, v in car.items() if k.endswith("_rel_l1")}
    mx = {k: v for k, v in car.items() if k.endswith("_max_rel")}
    rep_ok = bool(car) and all(v <= TOL["table_rel_l1"] for v in rel.values()) and all(v <= TOL["table_max_rel"] for v in mx.values())
    an["upstream"] = {"auth": {k: au.get(k) for k in ("transport_ok", "reconstruction_ok", "runtime_files_equal_main_worktree")},
                      "runtime_files_differing": [k for k, v in (au.get("runtime_files") or {}).items() if not v.get("equal")],
                      "transport": au.get("transport"), "selected_source": man.get("selected_source_commit"),
                      "main_test117_lr3": {"executed_pass_flags": lr3_exec, "ok": lr3_ok, "T8": ml.get("T8_readout_vs_wl114c")},
                      "main_bench117_rep_CAR1": {"checks": car, "ok": rep_ok, "uncontended": mb.get("uncontended")}}
    # post hoc diagnosis (descriptive; the frozen mapping above is unchanged): Main WL117's own worklog records T3 / T8 as FAIL on this
    # machine (stored WL114C references generated on an RTX 3090; both pass on LabServer69, where T2 fails instead), so "T1-T8 all_pass"
    # cannot hold on any single machine. Same-machine reproduction rule (Main WL117's 'SUPPORTED (same machine)' reading): every test
    # whose reference was generated on this machine passes, and the cross-GPU values reproduce Main's recorded local values within 25 %.
    rec_main = {"T3_source_rel_l1": 1.7e-4, "T8": {"e1": 1.4e-3, "e2": 1.1e-4, "hl": 1.1e-4}}
    same = {k: v for k, v in lr3_exec.items() if k not in ("T3_pass", "T8_pass", "all_pass")}
    t3 = ml.get("T3_source_rel_l1_vs_wl114c")
    t8 = ml.get("T8_readout_vs_wl114c") or {}
    repro = t3 is not None and abs(t3 / rec_main["T3_source_rel_l1"] - 1) <= 0.25 and all(
        abs(h["component_mean_rel"][c] / rec_main["T8"][c] - 1) <= 0.25 for h in t8.values() if "component_mean_rel" in h for c in ("e1", "e2", "hl"))
    an["upstream"]["post_hoc_diagnosis"] = {"main_wl117_recorded_local": rec_main, "ours_T3_rel_l1": t3,
                                            "ours_T8": {k: h.get("component_mean_rel") for k, h in t8.items()},
                                            "same_machine_tests_pass": bool(same) and all(same.values()), "cross_gpu_values_reproduce_main_record": bool(repro),
                                            "same_machine_rule_holds": bool(same) and all(same.values()) and bool(repro) and rep_ok,
                                            "label": "POST HOC, not part of the frozen mapping; requires an owner-approved amendment to be used"}
    ok = bool(au.get("transport_ok") and au.get("reconstruction_ok") and lr3_ok and rep_ok)
    bad = au and (au.get("transport_ok") is False or au.get("reconstruction_ok") is False)
    return "QUALIFIED" if ok else ("NOT_SUPPORTED" if bad else "INCONCLUSIVE")


def classify(mean_rel, adapter=True, bitwise=False):
    if mean_rel is None:
        return "UNAVAILABLE"
    if bitwise or mean_rel <= TOL["frame_mean_rel"]:
        return "SEMANTICALLY_COMPATIBLE_WITH_ADAPTER" if adapter else "EXACTLY_COMPATIBLE"
    if mean_rel <= TOL["shift_max"]:
        return "COMPATIBLE_BUT_DISTRIBUTION_SHIFTED"
    return "SEMANTICALLY_INCOMPATIBLE"


def info_contract(an, tests):
    mat = {}
    for scene in ("sss", "lr3"):
        t = tests.get(scene) or {}
        nat = t.get("native", {})
        worst = {}

        def upd(field, x, bitwise=None):
            if x is None:
                return
            w = worst.setdefault(field, {"mean_rel": 0.0, "bitwise": True})
            w["mean_rel"] = max(w["mean_rel"], x)
            w["bitwise"] = w["bitwise"] and bool(bitwise)
        for case, r in nat.items():
            tab = r.get("table") or r.get("table_vs_wl115")
            upd("transport_table", tab and tab["mean_rel"], tab and tab["bitwise"])
            fr = r.get("frame_vs_hist")
            upd("native_LOW_HIGH_TOTAL", fr and fr["mean_rel"], fr and fr["bitwise"])
            g = r.get("guidesT_vs_hist", {})
            gu = r.get("guidesU_vs_hist", {})
            for f, ks in (("SCF-9", ("scf",)), ("material_guides", ("alb", "alb_std")), ("geometry_guides", ("normal", "depth", "valid_frac"))):
                for k in ks:
                    for src in (g, gu):
                        if k in src:
                            upd(f, src[k]["mean_rel"], src[k]["bitwise"])
            for rel in ("edir", "R1"):
                for k in ("x_feat", "x_mu", "x_sig", "x_valid"):
                    s = g.get(f"{k}|{rel}")
                    if s:
                        upd(f"{rel}_field", s["mean_rel"], s["bitwise"])
            for k in ("recon_T_r0_cur_vs_hist", "recon_U_r0_cur_vs_hist"):
                if k in r:
                    upd("reconstruction_on_own_inputs_" + k.split("_")[1], r[k]["mean_rel"], r[k]["bitwise"])
        cls = {}
        for f, w in worst.items():
            cls[f] = {"class": classify(w["mean_rel"], adapter=(f != "transport_table"), bitwise=w["bitwise"]), **w}
        if "R1_field" in cls:
            cls["R1D_field"] = {"class": cls["R1_field"]["class"], "note": "R1 statements on WL116's within-object derangement of the current table (by construction; D guides = eager tested)"}
        mat[scene] = cls
    an["information_matrix"] = mat
    an["information_semantic_audit"] = {
        "R1": "primary-vertex lookup of the native table unchanged (CAR: patch / bin / sub-cell 'pc' addressing, HIGH = camera events 3-24; LR3: patch / direction-bin rows of the VDEN coarse table, depth 'MI' kmax 2), outgoing direction -d at the primary hit, ownership = the native transport table of the current state; after geometry / light / transport updates the cache key forces re-acquisition from the updated table",
        "edir": "BSDF-free direct irradiance at the primary hit (SSS: the fixture's spot lights with visibility; LR3: 8 emitter samples per sub-pixel), not E1",
        "SCF-9": "scene-independent surface correspondence of the 4 x 4 lattice keys; equal under the Mitsuba 3.6.4 -> 3.9.1 shape-id relabeling (LR3 guides bitwise)",
        "material": "evaluated diffuse reflectance (SSS: per-state lambda_0; LR3: Mitsuba eval_diffuse_reflectance)",
        "leakage": "guides / descriptors read scene, camera, lights and the native table only (no reference input path in rtsss_r117 / rtlr3_r117 / pipe_r117)"}
    u_fields = ("native_LOW_HIGH_TOTAL", "SCF-9", "material_guides", "geometry_guides")
    bad = lambda c: c in ("SEMANTICALLY_INCOMPATIBLE", "UNAVAILABLE")
    if any(bad(mat[s].get(f, {"class": "UNAVAILABLE"})["class"]) for s in mat for f in u_fields):
        return "NOT_SUPPORTED"
    if any(bad(mat[s].get(f, {"class": "UNAVAILABLE"})["class"]) for s in mat for f in ("edir_field", "R1_field")):
        return "PARTIALLY_COMPATIBLE"
    if all(f in mat[s] for s in mat for f in u_fields + ("edir_field", "R1_field")):
        return "QUALIFIED"
    return "INCONCLUSIVE"


def execution(an, tests, tim):
    ex = {}
    fails = []
    for scene in ("sss", "lr3"):
        e = (tests.get(scene) or {}).get("execution") or {}
        flags = {}
        for k, v in e.items():
            if isinstance(v, bool):
                flags[k] = v
            elif k == "mode_switch_sequence":
                flags[k] = all(s["graph_vs_eager_direct_bitwise"] and s["nonneg"] and s["finite"] for s in v)
            elif isinstance(v, dict) and "bitwise" in v:
                if k in ("light_update_vs_full_regeneration_table", "revisit_table", "revisit_frame", "source_update_table_vs_before"):
                    flags[k] = v["mean_rel"] <= TOL["table_rel_l1"]
                elif k.startswith("camera_cycle") or k.startswith("rng_"):
                    flags[k] = v["bitwise"]
        for k, v in flags.items():
            if not v and k not in ("E_lgt1_geometry_equals_F0",):
                fails.append(f"{scene}:{k}")
        ex[scene] = flags
    miss = {}
    for scene, T in tim.items():
        if not T:
            continue
        calls = T.get("rounds", 0) + T.get("warm", 0)
        for res, r in T.items():
            if isinstance(r, dict) and "camera_cache_misses" in r:
                m = dict(r["camera_cache_misses"])
                # Amendment 1: every motion call that acquires guides uses a NEW camera and must miss too; timing_r117 counted
                # only the alternating-camera calls as expected (motion_sub_* and motion_{U,G,T}_spp*, LR3 motion_fresh_sensor_T)
                mk = [k for k in r.get("wall", {}) if (k.startswith("motion_sub_") or (k.startswith("motion_") and k.split("_")[1] in ("U", "G", "T"))
                                                     or k == "motion_fresh_sensor_T_spp4")]       # (Amendment 2: the fresh block is outside 'wall')
                m["expected_alternating"] = m["expected"]
                m["expected_motion"] = calls * len(mk)
                m["expected"] = m["expected_alternating"] + m["expected_motion"]
                miss[f"{scene}_{res}"] = m
                if m["expected"] != m["observed"] or m.get("hits", 0) != 0:
                    fails.append(f"{scene}_{res}:camera_cache_misses")
    an["execution_tests"] = {"flags": ex, "timing_cache_misses": miss, "failures": fails}
    infra = ("raw_bypass_bitwise_vs_native_frame", "raw_no_reconstruction_resources", "rng_frame_before_after_acquisition",
             "camera_cycle_frame_A_vs_A2", "camera_cycle_frame_B_vs_eagerB", "camera_cycle_guides_B_vs_eagerB_bitwise",
             "cache_camera_change_miss", "cache_cameraB_equals_eager", "release_empties")
    if not tests.get("sss") or not tests.get("lr3"):
        return "INCONCLUSIVE", fails
    if any(f.split(":")[1] in infra or "cache" in f for f in fails):
        return "NOT_SUPPORTED", fails
    if fails:
        return "PARTIALLY_QUALIFIED", fails
    return "QUALIFIED", fails


def native(an, tests, tim):
    rec = {}
    raw = {}
    for scene, T in tim.items():
        if not T:
            continue
        for res, r in T.items():
            if not isinstance(r, dict) or "ratios" not in r:
                continue
            for s in (1, 4, 8):
                R = r["ratios"]
                o, aa, d = R.get(f"raw_overhead_spp{s}"), R.get(f"native_AA_spp{s}"), R.get(f"raw_overhead_ms_spp{s}", {}).get("diff_median_ms")
                if o is None:
                    continue
                if aa["hi95"] > 1.05:
                    st = "INCONCLUSIVE"
                elif o["lo95"] > 1.05 and d > 0.10:
                    st = "FAIL"
                elif o["hi95"] <= 1.05 or d <= 0.10:
                    st = "PASS"
                else:
                    st = "INCONCLUSIVE"
                raw[f"{scene}_{res}_spp{s}"] = {"ratio": o, "AA": aa, "diff_ms": d,
                                                "native_ms": r["wall"][f"native_main_spp{s}"]["median"],
                                                "integrated_ms": r["wall"][f"raw_integrated_same_camera_spp{s}"]["median"], "status": st}
    rec["raw_overhead"] = raw
    keys = ("raw_bypass_bitwise_vs_native_frame", "raw_no_reconstruction_resources", "rng_frame_before_after_acquisition",
            "camera_cycle_frame_A_vs_A2", "camera_cycle_frame_B_vs_eagerB", "camera_cycle_frame_A_differs_B")
    fl = an["execution_tests"]["flags"]
    core = {s: {k: fl.get(s, {}).get(k) for k in keys} for s in ("sss", "lr3")}
    trans = {"sss": {k: fl.get("sss", {}).get(k) for k in ("light_update_vs_full_regeneration_table", "revisit_table", "revisit_frame")},
             "lr3": {k: fl.get("lr3", {}).get(k) for k in ("source_update_table_vs_before",)}}
    rec["core"], rec["transitions"] = core, trans
    rep = {}
    for scene in ("sss", "lr3"):
        for case, r in ((tests.get(scene) or {}).get("native") or {}).items():
            rep[f"{scene}_{case}"] = {k: r[k]["mean_rel"] for k in ("frame_vs_hist", "frame_repeat_current", "frame_frozen_vs_eager") if k in r}
    rec["historical_runtime_replay"] = rep
    an["native_preservation"] = rec
    sts = [v["status"] for v in raw.values()]
    allc = [v for s in core.values() for v in s.values()] + [v for s in trans.values() for v in s.values()]
    if any(v is False for s in core.values() for v in s.values()) or "FAIL" in sts:
        return "NOT_SUPPORTED"
    if allc and all(v is True for v in allc) and sts and all(x == "PASS" for x in sts):
        return "QUALIFIED"
    return "INCONCLUSIVE"


# ------------------------------------------------------------------------------------------------ references
def references(an, tests):
    chk = rd(C.OUT / "refs_check_sss.json") or {}
    nat = (tests.get("sss") or {}).get("native") or {}
    c1 = bool(nat) and all(r["frame_vs_hist"]["mean_rel"] <= 1e-4 and (r.get("table") or {"mean_rel": 1})["mean_rel"] <= 1e-4 for r in nat.values())
    c3 = bool(chk) and all(v["z2_mean"] <= 1.5 and v["frac_abs_z_gt3"] <= 0.01 and abs(v["global_diff_over_se"]) <= 4 for v in chk.values())
    an["references"] = {"sss_reuse": {"native_replay_ok": c1, "independent_block_check": chk, "identity_ok": c3, "reuse": c1 and c3},
                        "lr3_stack_shift_check": rd(C.OUT / "refs_check_lr3.json")}
    return c1 and c3


# ------------------------------------------------------------------------------------------------ transfer (paired replay)
def transfer(an):
    out = {}
    worst_dev, all_in = 0.0, True
    for scene in ("sss", "lr3"):
        cur = load(C.OUT / "eval_replay" / SUB[scene])
        his = load(C.C6A.OUT116 / "eval" / SUB[scene])
        keys = [k for k in cur if k in his]
        if not keys:
            continue
        arms = sorted({a for k in keys for a in cur[k]["arms"] if a in his[k]["arms"]})
        fams = sorted({A4.fam(a) for a in arms})
        res = {}
        for f in fams:
            for roi in ("primary", "transport_boundary"):
                per = []
                for a in [x for x in arms if A4.fam(x) == f]:
                    lg = []
                    for k in keys:
                        if roi not in cur[k]["rois"]:
                            continue
                        x = np.mean([r[a]["total"][roi]["mse"] for r in cur[k]["replicates"]])
                        y = np.mean([r[a]["total"][roi]["mse"] for r in his[k]["replicates"]])
                        if x > 0 and y > 0:
                            lg.append(math.log(x / y))
                    if lg:
                        per.append(float(np.mean(lg)))
                if not per:
                    continue
                d = tstat(per) if len(per) >= 2 else {"gm": math.exp(per[0]), "lo95": math.exp(per[0]), "hi95": math.exp(per[0]), "n": 1}
                d["per_realization"] = [math.exp(x) for x in per]
                res[f"{f}|{roi}"] = d
                # protocol 'criteria.transfer': every family, primary AND transport_boundary
                worst_dev = max(worst_dev, max(abs(math.exp(x) - 1) for x in per))
                all_in = all_in and d["lo95"] >= 0.95 and d["hi95"] <= 1.05
        r0 = [abs(np.mean([r["R0"]["total"]["primary"]["mse"] for r in cur[k]["replicates"]]) / np.mean([r["R0"]["total"]["primary"]["mse"] for r in his[k]["replicates"]]) - 1) for k in keys]
        out[scene] = {"items": len(keys), "families": res, "R0_max_rel_dev": float(max(r0))}
    cls = "TRANSFER_EXACT" if out and worst_dev <= 1e-3 else ("TRANSFER_PRESERVED" if out and all_in else ("TRANSFER_SHIFTED" if out else None))
    out["class"] = cls
    out["worst_rel_dev_primary_and_transport_boundary"] = worst_dev
    an["transfer"] = out
    return cls


# ------------------------------------------------------------------------------------------------ utility / quality
def contract_lr3(items, views, X):
    per = {}
    for k in range(REAL):
        arm = f"{X}_r{k}"
        if not any(arm in it["arms"] for it in items.values()):
            continue
        b = {roi: A4.signed_bias(items, views, arm, 4, roi) for roi in ("primary", "silhouette")}
        g = A4.grad_ratio(items, views, arm, 4)
        fails = [r for r, x in b.items() if x is not None and abs(x) > 0.01]
        if g is None or not (0.8 <= g <= 1.2):
            fails.append("sil_grad_ratio")
        per[k] = {"bias": b, "sil_grad_ratio": g, "ok": not fails, "fails": fails}
    rr = {"silhouette": A4.cross(items, views, X, 4, "R3U", 4, "silhouette", 200)}
    roi_ok = all(r is not None and r["rmse_hi95"] <= 1.05 for r in rr.values())
    return {"per_realization": per, "roi_vs_R3U": rr, "roi_ok": roi_ok, "pass": bool(per) and all(p["ok"] for p in per.values()) and roi_ok}


def contract(scene, items, views, X):
    return A5.contract_c(items, views, X, 4) if scene == "sss" else contract_lr3(items, views, X)


FRESH = {"sss": "eval_fresh", "lr3": "eval_fresh"}       # SSS: 'eval_fresh_regen' when the frozen reuse rule fails (main())


def scene_eval(an, scene):
    it = load(C.OUT / FRESH[scene] / SUB[scene])
    if not it:
        return None
    cls_ = "sealed116" if scene == "sss" else "final116"
    views = A5.views_of(it, cls_)
    sfx = SFX[scene]
    fams = ("U",) + tuple(f + sfx for f in ("T", "G", "D"))
    q = A5.qualify(it, views, fams, SPP_Q[scene], ("transport_boundary",) + IMP[scene])
    qv = [v for v, r in q.items() if r["qualified"]]
    s = {"qualification": {"views": q, "qualified": qv, "n": len(qv), "ok": len(qv) >= (10 if scene == "sss" else 8)}}
    rois = A6.ROIS_SSS if scene == "sss" else A6.ROIS_LR3
    cmp_ = {}
    for a, b in A6.PAIRS:
        na, nb = a + sfx, ("U" if b == "U" else b + sfx)
        for roi in rois:
            cmp_[f"{a}/{b}|{roi}"] = A5.paired(it, qv, na, nb, 4, roi)
        for roi in ("primary", "transport_boundary"):
            for comp in ("low", "high"):
                cmp_[f"{a}/{b}|{roi}|{comp}"] = A5.paired(it, qv, na, nb, 4, roi, 0, comp)
    for f in ("U", "G", "T"):
        cmp_[f"{f}/R0|primary"] = A5.paired(it, qv, f if f == "U" else f + sfx, "R0", 4, "primary")
    s["cmp"] = cmp_
    s["by_spp"] = {f"{a}/{b}|{roi}|spp{p}": A5.paired(it, qv, a + sfx if a != "U" else "U", (b + sfx) if b not in ("U", "R0") else b, p, roi)
                   for p in SPP_Q[scene] for a, b in (("T", "U"), ("G", "U"), ("U", "R0"), ("T", "G")) for roi in ("primary", "transport_boundary")}
    s["tables"] = {roi: A5.fam_mean_table(it, qv, ("R0", "R3C" if scene == "sss" else "R3U", "U") + tuple(f + sfx for f in ("G", "T", "D")),
                                          SPP_Q[scene], roi) for roi in ("primary", "transport_boundary")}
    his = load(C.C6A.OUT116 / "eval" / SUB[scene])
    s["contract"], s["contract_hist"], s["attribution"] = {}, {}, {}
    for X in ("U", "G", "T"):
        Xn = X if X == "U" else X + sfx
        cc, ch = contract(scene, it, qv, Xn), contract(scene, his, qv, Xn)
        att = {}
        for k in cc["per_realization"]:
            fT = set(cc["per_realization"][k]["fails"])
            fH = set(ch["per_realization"].get(k, {}).get("fails", []))
            att[k] = {"new": sorted(fT - fH), "pre_existing": sorted(fT & fH), "resolved": sorted(fH - fT)}
        s["contract"][X], s["contract_hist"][X], s["attribution"][X] = cc, ch, att
    s["bias"] = {a: {r: A4.signed_bias(it, qv, a, 4, r) for r in ("primary", "transport_boundary", "mixed_coverage", "shadow", "silhouette")}
                 for a in sorted({x for v in it.values() for x in v["arms"]}) if a != "R0"}
    s["safety"] = {}
    for X in ("U", "G", "T", "D"):
        Xn = X if X == "U" else X + sfx
        bad = [(t, sp, a) for (t, sp), v in it.items() for rep in v["replicates"] for a in rep if isinstance(rep.get(a), dict)
               and A4.fam(a) == Xn and not (rep[a]["nonneg"] and rep[a]["finite"])]
        newf = sum(1 for k, x in s["attribution"].get(X, {}).items() if x["new"]) if X != "D" else 0
        s["safety"][X] = {"invalid_reconstructions": len(bad), "new_contract_failure_realizations": newf, "blocked": bool(bad) or newf >= 3}
    if scene == "sss":
        ed = A5.views_of(it, "edited")
        s["edited"] = {f"{a}/{b}|{roi}": A5.paired(it, ed, a, b, 4, roi) for a, b in (("T", "U"), ("G", "U"), ("T", "G"), ("U", "R0"))
                       for roi in ("primary", "transport_boundary")}
    an[f"{scene}_eval"] = s
    return s


def utility(an, S):
    v = {}
    sc = {k: x for k, x in S.items() if x}
    ok = {k: x["qualification"]["ok"] for k, x in sc.items()}

    def get(scene, key):
        return sc[scene]["cmp"].get(key) if scene in sc else None
    # U
    hold = {s: (ok[s] and hi(get(s, "U/R0|primary")) is not None and hi(get(s, "U/R0|primary")) < 1.0) for s in sc}
    if len(sc) == 2 and all(hold.values()):
        v["U"] = "SUPPORTED"
    elif any(hold.values()):
        v["U"] = "LOCALIZED_SUPPORT"
    elif len(sc) == 2 and all(lo(get(s, "U/R0|primary")) is not None and lo(get(s, "U/R0|primary")) >= 1.0 for s in sc):
        v["U"] = "NOT_SUPPORTED"
    else:
        v["U"] = "INCONCLUSIVE"
    # G
    def g_hold(s):
        p, t = A5.sq(get(s, "G/U|primary")), get(s, "G/U|transport_boundary")
        return ok[s] and p is not None and p.get("gm") is not None and p["rmse_hi95"] <= 1.05 and hi(t) is not None and hi(t) < 1.0

    def g_fail(s):
        p, t = A5.sq(get(s, "G/U|primary")), get(s, "G/U|transport_boundary")
        return (lo(t) is not None and lo(t) >= 1.0) or (p is not None and p.get("gm") is not None and p["rmse_lo95"] > 1.05)
    hold = {s: g_hold(s) for s in sc}
    v["G"] = ("SUPPORTED" if len(sc) == 2 and all(hold.values()) else "LOCALIZED_SUPPORT" if any(hold.values())
              else "NOT_SUPPORTED" if len(sc) == 2 and all(g_fail(s) for s in sc) else "INCONCLUSIVE")
    # T
    def t_sss():
        if "sss" not in sc or not ok["sss"]:
            return None
        tu, p = get("sss", "T/U|transport_boundary"), A5.sq(get("sss", "T/U|primary"))
        imp = [A5.sq(get("sss", f"T/U|{r}")) for r in IMP["sss"]]
        imp = [x for x in imp if x and x.get("gm") is not None and min(x["views"].values()) >= 3]
        return bool(tu and tu.get("gm") is not None and tu["gm"] <= 0.90 and tu["hi95"] < 1.0 and p and p["rmse_hi95"] <= 1.05
                    and all(x["rmse_hi95"] <= 1.10 for x in imp))

    def t_lr3():
        if "lr3" not in sc or not ok["lr3"]:
            return None
        tu, p = get("lr3", "T/U|transport_boundary"), A5.sq(get("lr3", "T/U|primary"))
        return bool(p and p.get("gm") is not None and p["rmse_hi95"] <= 1.05 and hi(tu) is not None and hi(tu) < 1.0)

    def t_local(s):
        tu, p = get(s, "T/U|transport_boundary"), A5.sq(get(s, "T/U|primary"))
        return ok.get(s) and hi(tu) is not None and hi(tu) < 1.0 and not (p and p.get("gm") is not None and p["rmse_lo95"] > 1.05)

    def t_fail(s):
        tu, p = get(s, "T/U|transport_boundary"), A5.sq(get(s, "T/U|primary"))
        return (lo(tu) is not None and lo(tu) >= 1.0) or (p is not None and p.get("gm") is not None and p["rmse_lo95"] > 1.05)
    a_, b_ = t_sss(), t_lr3()
    if a_ and b_:
        v["T"] = "SUPPORTED"
    elif a_ or b_ or any(t_local(s) for s in sc):
        v["T"] = "LOCALIZED_SUPPORT"
    elif len(sc) == 2 and all(t_fail(s) for s in sc):
        v["T"] = "NOT_SUPPORTED"
    else:
        v["T"] = "INCONCLUSIVE"
    an["utility_detail"] = {"T_sss_criterion": a_, "T_lr3_criterion": b_, "qualified_ok": ok}
    # descriptive WL116 ECRO increment on current-runtime evidence
    if "sss" in sc:
        TGh, TDh, TG, GU = (get("sss", k) for k in ("T/G|transport_boundary|high", "T/D|transport_boundary|high", "T/G|transport_boundary", "G/U|transport_boundary"))
        if hi(TGh) is not None and hi(TGh) < 1.0 and hi(TDh) is not None and hi(TDh) < 1.0 and hi(TG) is not None and hi(TG) <= 1.05:
            e = "SUPPORTED"
        elif hi(GU) is not None and hi(GU) < 1.0 and hi(TGh) is not None and hi(TGh) >= 1.0:
            e = "GENERIC_ONLY"
        elif lo(TGh) is not None and lo(TGh) >= 1.0 and hi(GU) is not None and hi(GU) >= 1.0:
            e = "NOT_SUPPORTED"
        else:
            e = "INCONCLUSIVE"
        an["ecro_increment_descriptive_sss"] = e
    return v


def absolute(an, S):
    out = {}
    for X in ("U", "G", "T"):
        ps = []
        for scene, s in S.items():
            if not s:
                ps.append(None)
                continue
            ps.append(s["contract"][X]["pass"] if s["qualification"]["ok"] else None)
        out[X] = "INCONCLUSIVE" if any(p is None for p in ps) else ("QUALIFIED" if all(ps) else "UNQUALIFIED")
    return out


# ------------------------------------------------------------------------------------------------ cost / frontier
FRESH_SENSOR = rd(C.OUT / "timing" / "timing_lr3_fresh_sensor.json")      # Amendment 2 (own process)


def cost(an, tim):
    rows = {}
    met, clean = [], []
    for scene, T in tim.items():
        if not T:
            continue
        clean.append(bool(T.get("clean")))
        r = T.get(DEC_RES[scene])
        for res, g in T.items():
            if isinstance(g, dict) and "ratios" in g:
                rows[f"{scene}_{res}"] = {"sub_T_over_U": g["ratios"]["sub_T_over_U"], "sub_G_over_U": g["ratios"]["sub_G_over_U"],
                                          "sub_ms": {m: g["wall"][f"sub_{m}"]["median"] for m in ("U", "G", "T")},
                                          "camera_spp4_ms": {m: g["wall"][f"camera_{m}_spp4"]["median"] for m in ("RAW", "U", "G", "T")},
                                          "static_spp4_ms": {m: g["wall"][f"static_{m}_spp4"]["median"] for m in ("RAW", "U", "G", "T")},
                                          "camera_spp4_p99_ms": {m: g["wall"][f"camera_{m}_spp4"]["p99"] for m in ("RAW", "U", "G", "T")},
                                          "graph_pools_mb": g.get("graph_pools_mb"), "vram_smi_after_frames": g["vram_after_frames"]["smi"].get("memory.used"),
                                          "torch_max_reserved_mb": g["vram_after_breakdown"]["torch_max_reserved_mb"],
                                          # Amendment 1 (descriptive): a new camera every frame
                                          "motion_spp4_ms": {m: g["wall"][f"motion_{m}_spp4"]["median"] for m in ("RAW", "U", "G", "T") if f"motion_{m}_spp4" in g["wall"]},
                                          "motion_spp4_p99_ms": {m: g["wall"][f"motion_{m}_spp4"]["p99"] for m in ("RAW", "U", "G", "T") if f"motion_{m}_spp4" in g["wall"]},
                                          "motion_sub_T_over_U": g["ratios"].get("motion_sub_T_over_U"), "motion_sub_G_over_U": g["ratios"].get("motion_sub_G_over_U"),
                                          "motion_fresh_sensor_spp4_ms": ({k.split("_")[3]: v["median"] for k, v in FRESH_SENSOR["wall"].items()}
                                                                          if FRESH_SENSOR and scene == "lr3" and res == "640x360" else None),
                                          "motion_over_camera_spp4": {m: g["ratios"].get(f"motion_{m}_over_camera_{m}_spp4") for m in ("RAW", "U", "G", "T")},
                                          "frozen_recordings": g.get("frozen_recordings"), "motion_frames": g.get("motion_frames")}
        if r:
            met.append(r["ratios"]["sub_T_over_U"]["ratio"] <= 1.15)
    an["cost"] = {"rows": rows, "clean": clean}
    if len(met) < 2:
        return "INCONCLUSIVE"
    if not all(clean):
        return "INCONCLUSIVE"
    return "MET" if all(met) else "NOT_MET"


def frontier(an, S, tim):
    fr = {}
    any_route = False
    for scene in ("sss", "lr3"):
        s, T = S.get(scene), tim.get(scene)
        if not s or not T or DEC_RES[scene] not in T:
            continue
        g = T[DEC_RES[scene]]
        it = load(C.OUT / FRESH[scene] / SUB[scene])
        qv = s["qualification"]["qualified"]
        sfx = SFX[scene]
        fam = {"R0": "R0", "U": "U", "G": "G" + sfx, "T": "T" + sfx}
        mode = {"R0": "RAW", "U": "U", "G": "G", "T": "T"}
        e2e = {(X, p): g["wall"][f"camera_{mode[X]}_spp{p}"]["median"] for X in fam for p in SPP_Q[scene] if f"camera_{mode[X]}_spp{p}" in g["wall"]}
        e2s = {(X, p): g["wall"][f"static_{mode[X]}_spp{p}"]["median"] for X in fam for p in SPP_Q[scene] if f"static_{mode[X]}_spp{p}" in g["wall"]}
        tab = A5.fam_mean_table(it, qv, tuple(fam.values()), SPP_Q[scene], "primary")
        pts = [{"X": X, "spp": p, "e2e_camera_ms": e2e.get((X, p)), "e2e_static_ms": e2s.get((X, p)), "primary_rmse": tab[fam[X]].get(p)}
               for X in fam for p in SPP_Q[scene]]
        routes = {"A": [], "B": []}
        for X, Ys in (("U", ("R0",)), ("G", ("R0", "U")), ("T", ("R0", "U"))):
            for Y in Ys:
                for p in SPP_Q[scene]:
                    for p2 in SPP_Q[scene]:
                        eX, eY = e2e.get((X, p)), e2e.get((Y, p2))
                        if eX is None or eY is None:
                            continue
                        d = A6A.paired_x(it, qv, fam[X], p, fam[Y], p2)
                        if d.get("gm") is None:
                            continue
                        row = {"X": X, "X_spp": p, "Y": Y, "Y_spp": p2, "e2e_X": eX, "e2e_Y": eY, "cost_ratio": eX / eY,
                               "rmse_ratio": d["rmse_ratio"], "rmse_lo95": d["rmse_lo95"], "rmse_hi95": d["rmse_hi95"]}
                        if d["rmse_hi95"] <= 1.05 and eX <= 0.85 * eY:
                            r2 = dict(row)
                            r2["imp"] = A6A.imp_ok(it, qv, fam[X], p, fam[Y], p2, scene, 1.10)
                            r2["holds"] = all(x["ok"] for x in r2["imp"].values())
                            routes["A"].append(r2)
                        if abs(eX / eY - 1) <= 0.05 and d["rmse_ratio"] <= 0.90 and d["rmse_hi95"] < 1.0:
                            r2 = dict(row)
                            r2["imp"] = A6A.imp_ok(it, qv, fam[X], p, fam[Y], p2, scene, 1.10)
                            r2["holds"] = all(x["ok"] for x in r2["imp"].values())
                            routes["B"].append(r2)
        ra, rb = any(r["holds"] for r in routes["A"]), any(r["holds"] for r in routes["B"])
        any_route = any_route or ra or rb
        fr[scene] = {"resolution": DEC_RES[scene], "points": pts, "routes": routes, "route_A_holds": ra, "route_B_holds": rb,
                     "routes_holding": sorted({f"{r['X']}@{r['X_spp']} vs {r['Y']}@{r['Y_spp']} ({k})" for k in "AB" for r in routes[k] if r.get("holds")})}
    budgets = {}
    for scene, T in tim.items():
        if not T:
            continue
        for res, g in T.items():
            if not isinstance(g, dict) or "wall" not in g:
                continue
            for b in (10.0, 15.0, 20.0):
                budgets[f"{scene}_{res}_{int(b)}ms"] = {m: {"camera": [p for p in (1, 2, 4, 6, 8) if g["wall"][f"camera_{m}_spp{p}"]["median"] <= b],
                                                            "static": [p for p in (1, 2, 4, 6, 8) if g["wall"][f"static_{m}_spp{p}"]["median"] <= b]}
                                                        for m in ("RAW", "U", "G", "T")}
    an["frontier"] = fr
    an["owner_budgets"] = budgets
    return any_route


# ------------------------------------------------------------------------------------------------ main
def main():
    an, v = {"protocol_sha256": C.file_sha(C.PROTOCOL)}, {}
    tests = {s: rd(C.OUT / "tests" / f"test_{s}.json") for s in ("sss", "lr3")}
    tim = {s: rd(C.OUT / "timing" / f"timing_{s}.json") for s in ("sss", "lr3")}
    v["UPSTREAM_SYNCHRONIZATION"] = upstream(an)
    v["INFORMATION_CONTRACT"] = info_contract(an, tests)
    v["INTEGRATED_EXECUTION"], fails = execution(an, tests, tim)
    v["NATIVE_TRANSPORT_PRESERVATION"] = native(an, tests, tim)
    an["sss_reference_reuse"] = references(an, tests)
    if not an["sss_reference_reuse"]:
        FRESH["sss"] = "eval_fresh_regen"           # frozen fallback: SSS decisions against the regenerated current-runtime references
    an["sss_decision_items"] = FRESH["sss"]
    v["TRANSFER (stage E, reported)"] = transfer(an)
    S = {s: scene_eval(an, s) for s in ("sss", "lr3")}
    if FRESH["sss"] != "eval_fresh" and (C.OUT / "eval_fresh" / "CAR1").exists():
        itr = load(C.OUT / "eval_fresh" / "CAR1")
        qv = (S.get("sss") or {}).get("qualification", {}).get("qualified", [])
        an["sss_reused_reference_variant"] = {k: A5.paired(itr, qv, a, b, 4, r) for k, a, b, r in (
            ("T/U|primary", "T", "U", "primary"), ("T/U|transport_boundary", "T", "U", "transport_boundary"),
            ("G/U|transport_boundary", "G", "U", "transport_boundary"), ("U/R0|primary", "U", "R0", "primary"))}
    util = utility(an, S)
    v["RECONSTRUCTION_UTILITY"] = util
    v["ABSOLUTE_QUALITY"] = absolute(an, S)
    v["COST_BUDGET"] = cost(an, tim)
    route = frontier(an, S, tim)
    tU = util.get("T")
    if tU in ("SUPPORTED", "LOCALIZED_SUPPORT") and v["COST_BUDGET"] == "MET":
        v["QUALITY_PERFORMANCE"] = "SUPPORTED"
    elif route and (v["COST_BUDGET"] != "MET" or tU not in ("SUPPORTED", "LOCALIZED_SUPPORT")):
        v["QUALITY_PERFORMANCE"] = "PARTIAL_PRACTICAL_GAIN"
    elif tU in ("SUPPORTED", "LOCALIZED_SUPPORT") and v["COST_BUDGET"] == "NOT_MET":
        v["QUALITY_PERFORMANCE"] = "QUALITY_GAIN_COST_UNQUALIFIED"
    elif tU == "NOT_SUPPORTED" and util.get("G") == "NOT_SUPPORTED" and not route:
        v["QUALITY_PERFORMANCE"] = "NOT_SUPPORTED"
    else:
        v["QUALITY_PERFORMANCE"] = "INCONCLUSIVE"
    # candidate eligibility
    mat = an["information_matrix"]
    bad = lambda c: c in ("SEMANTICALLY_INCOMPATIBLE", "UNAVAILABLE")
    need = {"U": ("native_LOW_HIGH_TOTAL", "SCF-9", "material_guides", "geometry_guides"), "G": ("edir_field",), "T": ("edir_field", "R1_field")}
    # VRAM term: each candidate's OWN integrated single-mode session (vram_r117, one process per scene / resolution / mode; post hoc
    # measurement, disclosed) - the timing harness total holds every mode at once and is reported, not attributed to a candidate
    vr = {}
    for p in sorted((C.OUT / "vram").glob("*.json")) if (C.OUT / "vram").exists() else []:
        r = json.loads(p.read_text(encoding="utf-8"))
        vr[f"{r['scene']}_{r['res'][0]}x{r['res'][1]}_{r['mode']}"] = r
    an["vram_per_candidate"] = {k: {"process_footprint_mb": r["process_footprint_mb"], "torch_max_reserved_mb": r["torch_max_reserved_mb"],
                                    "smi_end_mb": r["smi_end_mb"]} for k, r in vr.items()}
    an["vram_harness_total"] = {k: r.get("vram_smi_after_frames") for k, r in an["cost"]["rows"].items()}
    elig = {}
    for X in ("U", "G", "T"):
        fields = need["U"] + (need[X] if X != "U" else ())
        info_ok = all(not bad(mat[s].get(f, {"class": "UNAVAILABLE"})["class"]) for s in mat for f in fields)
        exec_ok = not any((f.split(":")[1] == "mode_switch_sequence") for f in fails)
        safe = all(not (S[s] or {}).get("safety", {}).get(X, {}).get("blocked", False) for s in S)
        useful = util.get(X) in ("SUPPORTED", "LOCALIZED_SUPPORT")
        mine = [r for k, r in vr.items() if k.endswith(f"_{X}")]
        vram_ok = bool(mine) and all(r["process_footprint_mb"] <= 12 * 1024 for r in mine)
        elig[X] = {"information": info_ok, "execution": exec_ok, "useful": useful, "safety": safe, "vram": vram_ok,
                   "vram_peak_mb": max((r["process_footprint_mb"] for r in mine), default=None),
                   "eligible": info_ok and exec_ok and useful and safe and vram_ok}
    an["candidate_eligibility"] = elig
    infra = (v["UPSTREAM_SYNCHRONIZATION"] == "QUALIFIED" and v["NATIVE_TRANSPORT_PRESERVATION"] == "QUALIFIED")
    if (v["NATIVE_TRANSPORT_PRESERVATION"] == "NOT_SUPPORTED" or v["INTEGRATED_EXECUTION"] == "NOT_SUPPORTED"
            or v["INFORMATION_CONTRACT"] == "NOT_SUPPORTED" or (infra and not any(e["eligible"] for e in elig.values())
                                                                 and all(u != "INCONCLUSIVE" for u in util.values()))):
        v["EXPERIMENTAL_INTEGRATION_READINESS"] = "NOT_READY"
    elif (infra and v["INTEGRATED_EXECUTION"] == "QUALIFIED" and v["INFORMATION_CONTRACT"] == "QUALIFIED" and not fails
          and all(e["eligible"] for e in elig.values())):
        v["EXPERIMENTAL_INTEGRATION_READINESS"] = "READY_FOR_REVIEW"
    elif (infra and v["INTEGRATED_EXECUTION"] in ("QUALIFIED", "PARTIALLY_QUALIFIED")
          and v["INFORMATION_CONTRACT"] in ("QUALIFIED", "PARTIALLY_COMPATIBLE") and any(e["eligible"] for e in elig.values())):
        v["EXPERIMENTAL_INTEGRATION_READINESS"] = "PARTIAL_INTEGRATION_READY"
    else:
        v["EXPERIMENTAL_INTEGRATION_READINESS"] = "INCONCLUSIVE"
    v["PRODUCTION_ADOPTION"] = "NOT_DECIDED_IN_THIS_BATCH"
    # descriptive: the same mapping with UPSTREAM_SYNCHRONIZATION under the post hoc same-machine rule (not a verdict)
    ph = an["upstream"].get("post_hoc_diagnosis", {})
    if v["UPSTREAM_SYNCHRONIZATION"] != "QUALIFIED" and ph.get("same_machine_rule_holds") and an["upstream"]["auth"].get("transport_ok") and an["upstream"]["auth"].get("reconstruction_ok"):
        infra2 = v["NATIVE_TRANSPORT_PRESERVATION"] == "QUALIFIED"
        if (infra2 and v["INTEGRATED_EXECUTION"] == "QUALIFIED" and v["INFORMATION_CONTRACT"] == "QUALIFIED" and not fails
                and all(e["eligible"] for e in elig.values())):
            alt = "READY_FOR_REVIEW"
        elif (infra2 and v["INTEGRATED_EXECUTION"] in ("QUALIFIED", "PARTIALLY_QUALIFIED")
              and v["INFORMATION_CONTRACT"] in ("QUALIFIED", "PARTIALLY_COMPATIBLE") and any(e["eligible"] for e in elig.values())):
            alt = "PARTIAL_INTEGRATION_READY"
        elif v["EXPERIMENTAL_INTEGRATION_READINESS"] == "NOT_READY":
            alt = "NOT_READY"
        else:
            alt = "INCONCLUSIVE"
        an["post_hoc_alternative"] = {"UPSTREAM_SYNCHRONIZATION": "QUALIFIED (same-machine rule, post hoc)",
                                      "EXPERIMENTAL_INTEGRATION_READINESS": alt, "label": ph.get("label")}
    an["verdict"] = v
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(an, indent=1, default=str), encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
