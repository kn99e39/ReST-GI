"""WL117 Amendment QC analysis (protocol rep117_amendment_qc.json; numpy only, no GPU).

Inputs (OUT/amend_qc): up_{A1,A2,B1,B2}_{lr3,sss}.npz/.json (upcmp_qc), A/ and B/ (test117_lr3 and bench117_rep outputs of each tree),
upint_qc.json, rawqc_lr3.json, trees/*.json (git blob lists of d00221f2:experiments and of the deployed commit's experiments/ecro_rt117),
and WL117's final analysis (OUT/analysis/analysis.json) for the readiness recomputation.
python analyze_qc.py [--A-root C:/Projects/rep117a/up]   -> OUT/amend_qc/analysis_qc.json, verdict_qc.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

import common_r117 as C  # noqa: E402

D = C.OUT / "amend_qc"
TOL = {"geometry_abs": 1e-6, "relation_mismatch_frac": 1e-4, "source_max_rel": 1e-5, "factor_rel_l1": 1e-5, "table_rel_l1": 1e-4,
       "table_max_rel": 1e-2, "frame_mean_rel": 1e-4}


def rd(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------------------------------------ Task A: arrays
def cls_of(k):
    if k.startswith("rng") or k.startswith("S_rng"):
        return "rng"
    if k.startswith("T1_"):
        return "geometry"
    if k.startswith("T2_") or k.startswith("S_gs_"):
        return "relation"
    if k.startswith("T3_") or k == "S_src":
        return "source"
    if k.startswith("T4_f"):
        return "factors"
    if k.startswith(("T4_B", "T5_", "T6_", "S_b1_", "S_b3_", "S_t1_", "S_flat3")):
        return "tables"
    return "frames"                                            # T7_*, T8_*, N_*, S_frame_*


def comps(x, k):
    if k.startswith("T8_"):                                    # readouts (H, W, 3): components = channels
        return [x[..., c] for c in range(x.shape[-1])]
    if x.ndim >= 2 and k.startswith(("T7_comp", "N_", "S_frame_")):
        return [x[i] for i in range(x.shape[0])]
    return [x]


def metrics(a, b, k):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a64 - b64)
    sb = float(np.abs(b64).sum())
    floor = 1e-6 * float(np.abs(b64).max()) if b64.size else 0.0
    m = {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(d.max()) if d.size else 0.0,
         "rel_l1": float(d.sum() / sb) if sb > 0 else (0.0 if float(d.max() if d.size else 0) == 0 else float("inf")),
         "max_rel_floor": float((d / np.maximum(np.abs(b64), max(floor, 1e-300))).max()) if d.size else 0.0,
         "mismatch_frac": float((a != b).mean()) if a.size else 0.0}
    cm = []
    for ca, cb in zip(comps(a64, k), comps(b64, k)):
        mb = float(cb.mean())
        cm.append(abs(float(ca.mean()) / mb - 1.0) if mb != 0 else abs(float(ca.mean())))
    m["component_mean_rel_max"] = float(max(cm)) if cm else 0.0
    return m


def within(m, c, a):
    if c == "rng":
        return m["bitwise"]
    if c == "geometry":
        return m["bitwise"] if np.issubdtype(a.dtype, np.integer) or a.dtype == bool else m["max_abs"] <= TOL["geometry_abs"]
    if c == "relation":
        return m["mismatch_frac"] <= TOL["relation_mismatch_frac"]
    if c == "source":
        return m["max_rel_floor"] <= TOL["source_max_rel"]
    if c == "factors":
        return m["rel_l1"] <= TOL["factor_rel_l1"]
    if c == "tables":
        return m["rel_l1"] <= TOL["table_rel_l1"] and m["max_rel_floor"] <= TOL["table_max_rel"]
    return m["component_mean_rel_max"] <= TOL["frame_mean_rel"]


def arrays(scene):
    runs = {r: (D / f"up_{r}_{scene}.npz") for r in ("A1", "A2", "B1", "B2")}
    if not all(p.exists() for p in runs.values()):
        return None
    Z = {r: np.load(p) for r, p in runs.items()}
    keys = sorted(Z["A1"].files)
    out, ok = {}, True
    for k in keys:
        if any(k not in Z[r].files for r in ("A2", "B1", "B2")):
            out[k] = {"ok": False, "reason": "missing"}
            ok = False
            continue
        a1, a2, b1, b2 = (Z[r][k] for r in ("A1", "A2", "B1", "B2"))
        if not (a1.shape == a2.shape == b1.shape == b2.shape) or a1.dtype != b1.dtype:
            out[k] = {"ok": False, "reason": "shape / dtype"}
            ok = False
            continue
        c = cls_of(k)
        mAA, mAB1, mAB2, mBB = metrics(a2, a1, k), metrics(b1, a1, k), metrics(b2, a1, k), metrics(b2, b1, k)
        if mAA["bitwise"]:
            good = mAB1["bitwise"] and mAB2["bitwise"]
            rule = "bitwise (native repeat bitwise)"
        else:
            good = within(mAB1, c, a1) and within(mAB2, c, a1)
            rule = f"Main tolerance '{c}' (native repeat not bitwise)"
        ok = ok and good
        out[k] = {"class": c, "rule": rule, "ok": bool(good), "A1_vs_A2": mAA, "A1_vs_B1": mAB1, "A1_vs_B2": mAB2, "B1_vs_B2": mBB}
    return {"ok": ok, "n": len(keys), "n_bitwise_AB": sum(1 for v in out.values() if v.get("A1_vs_B1", {}).get("bitwise")),
            "n_native_repeat_bitwise": sum(1 for v in out.values() if v.get("A1_vs_A2", {}).get("bitwise")), "quantities": out}


# ------------------------------------------------------------------------------------------------ Task A: identities
def blob_sha1(p):
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def tree_check(root, listing):
    """every file of a git tree listing ({path: blob sha1}) present under root with that blob hash."""
    if listing is None or not Path(root).exists():
        return {"ok": None}
    bad, missing = [], []
    for rel, sha in listing.items():
        p = Path(root) / rel
        if not p.exists():
            missing.append(rel)
        elif blob_sha1(p) != sha:
            bad.append(rel)
    return {"ok": not bad and not missing, "files": len(listing), "mismatch": bad[:20], "missing": missing[:20]}


VKEYS = ("mitsuba", "drjit", "freeze", "mi_dir", "torch", "cuda_torch", "numpy", "python", "host", "gpu", "cc")


def identities(a_root):
    out = {}
    for scene in ("lr3", "sss"):
        M = {r: rd(D / f"up_{r}_{scene}.json") for r in ("A1", "A2", "B1", "B2")}
        if not all(M.values()):
            out[scene] = {"ok": None}
            continue
        provA = {k: (v["rel"], v["sha256_lf"]) for k, v in M["A1"]["provenance"].items()}
        provB = {k: (v["rel"], v["sha256_lf"]) for k, v in M["B1"]["provenance"].items()}
        s = {"provenance_equal": provA == provB, "modules": len(provA),
             "provenance_diff": sorted(set(provA.items()) ^ set(provB.items()))[:10],
             "no_ecro_module_outside_root": all(not M[r]["ecro_modules_outside_root"] for r in M),
             "builds_equal": M["A1"]["builds"] == M["B1"]["builds"],
             "inputs_equal": M["A1"]["inputs"] == M["B1"]["inputs"], "inputs_A": M["A1"]["inputs"],
             "script_equal": len({M[r]["script_sha256"] for r in M}) == 1,
             "script_matches_commit": M["A1"]["script_sha256"] == C.file_sha(HERE / "upcmp_qc.py")}
        va, vb = M["A1"].get("versions", {}), M["B1"].get("versions", {})
        s["versions_equal"] = all(va.get(k) == vb.get(k) for k in VKEYS if k in va or k in vb)
        s["versions_A"] = {k: va.get(k) for k in VKEYS}
        s["roots"] = {r: M[r]["root"] for r in M}
        s["ok"] = all(s[k] for k in ("provenance_equal", "no_ecro_module_outside_root", "builds_equal", "inputs_equal", "script_equal",
                                     "script_matches_commit", "versions_equal"))
        out[scene] = s
    trees = {n: rd(D / "trees" / f"{n}.json") for n in ("d00221f2_experiments", "deployed_ecro_rt117")}
    out["A_pristine_vs_d00221f2"] = tree_check(Path(a_root), trees["d00221f2_experiments"] and {f"experiments/{k}": v for k, v in trees["d00221f2_experiments"]["blobs"].items()})
    out["B_ecro_rt117_vs_import"] = tree_check(C.REPO, trees["deployed_ecro_rt117"] and {f"experiments/ecro_rt117/{k}": v for k, v in trees["deployed_ecro_rt117"]["blobs"].items()})
    out["tree_hashes"] = {n: (t or {}).get("tree") for n, t in trees.items()}
    out["ok"] = bool(out.get("lr3", {}).get("ok") and out.get("sss", {}).get("ok") and out["A_pristine_vs_d00221f2"]["ok"]
                     and out["B_ecro_rt117_vs_import"]["ok"] and trees["deployed_ecro_rt117"] and trees["d00221f2_experiments"]
                     and trees["deployed_ecro_rt117"]["tree"] == trees["d00221f2_experiments"]["ecro_rt117_tree"])
    return out


def upstream_tests():
    ta, tb = rd(D / "A" / "main_test117_lr3.json"), rd(D / "B" / "main_test117_lr3.json")
    ba, bb = rd(D / "A" / "main_bench117_rep.json"), rd(D / "B" / "main_bench117_rep.json")
    out = {}
    if ta and tb:
        keys = sorted(k for k in ta if k.endswith("_pass"))
        out["test117_lr3"] = {"A": {k: ta[k] for k in keys}, "B": {k: tb.get(k) for k in keys},
                              "new_failures": [k for k in keys if ta[k] is True and tb.get(k) is not True and k != "all_pass"],
                              "values": {k: {"A": ta.get(k), "B": tb.get(k)} for k in ("T3_source_rel_l1_vs_wl114c", "T3_source_maxrel_vs_wl114c",
                                                                                      "T3_source_maxrel_vs_eager_numpy", "T8_readout_vs_wl114c",
                                                                                      "T2_relation_mismatch_vs_npz", "T4_table_B2_vs_wl114c")}}
    if ba and bb:
        ca, cb = ba["arms"]["CAR1"]["checks"], bb["arms"]["CAR1"]["checks"]

        def rep_ok(c):
            return (all(v <= TOL["table_rel_l1"] for k, v in c.items() if k.endswith("_rel_l1"))
                    and all(v <= TOL["table_max_rel"] for k, v in c.items() if k.endswith("_max_rel")))
        fa, fb = D / "A" / "rep_frame_new_CAR1.npz", D / "B" / "rep_frame_new_CAR1.npz"
        fr = None
        if fa.exists() and fb.exists():
            za, zb = np.load(fa), np.load(fb)
            fr = all(np.array_equal(za[k], zb[k]) for k in za.files)
        out["bench117_rep_CAR1"] = {"A": ca, "B": cb, "A_ok": rep_ok(ca), "B_ok": rep_ok(cb), "frame_A_vs_B_bitwise": fr}
    return out


# ------------------------------------------------------------------------------------------------ Task B
def task_b():
    r = rd(D / "rawqc_lr3.json")
    if r is None:
        return {"disposition": "INCONCLUSIVE", "reason": "not executed"}
    mb = [b for b in r["blocks"] if b["phase"] == "measured"]
    X = {lab: np.array([b[lab] for b in mb]) for lab in ("A0", "A1", "B")}
    n = len(mb)

    def summ(v):
        m = float(np.median(v))
        return {"median": m, "mean": float(v.mean()), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99)), "max": float(v.max()), "min": float(v.min()),
                "frac_above_1p5_median": float((v > 1.5 * m).mean()), "n": int(v.size)}
    out = {"valid": r["valid"], "validity": r["validity"], "n_measured": n, "summary": {lab: summ(v) for lab, v in X.items()}}
    med = {lab: float(np.median(v)) for lab, v in X.items()}
    aa, ov = med["A1"] / med["A0"], med["B"] / med["A0"]
    diff = med["B"] - med["A0"]
    rng = np.random.default_rng(C.seed("timing", 8, 2, 0))
    bA, bO = [], []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        m0 = np.median(X["A0"][i])
        bA.append(np.median(X["A1"][i]) / m0)
        bO.append(np.median(X["B"][i]) / m0)
    rng2 = np.random.default_rng(C.seed("timing", 8, 2, 0))
    uA, uO = [], []
    for _ in range(2000):
        m0 = np.median(X["A0"][rng2.integers(0, n, n)])
        uA.append(np.median(X["A1"][rng2.integers(0, n, n)]) / m0)
        uO.append(np.median(X["B"][rng2.integers(0, n, n)]) / m0)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["AA"] = {"ratio": aa, "ci95_block": ci(bA), "ci95_unit_original": ci(uA)}
    out["overhead"] = {"ratio": ov, "ci95_block": ci(bO), "ci95_unit_original": ci(uO), "diff_ms": diff, "relative": ov - 1.0}
    lo_aa, hi_aa = out["AA"]["ci95_block"]
    lo_o, hi_o = out["overhead"]["ci95_block"]
    if not r["valid"]:
        disp, why = "INCONCLUSIVE", "invalid execution: " + ", ".join(k for k, v in r["validity"].items() if not v)
    elif hi_aa > 1.05:
        disp, why = "INCONCLUSIVE", "A / A upper95 > 1.05 (measurement noise)"
    elif hi_o <= 1.05:
        disp, why = "QUALIFIED", "A / A upper95 <= 1.05 and overhead upper95 <= 1.05"
    elif lo_o > 1.05 and diff > 0.10:
        disp, why = "FAIL", "resolved overhead regression (lower95 > 1.05 and difference > 0.10 ms)"
    else:
        disp, why = "INCONCLUSIVE", "insufficient precision" + (" (original absolute 0.10 ms clause would pass)" if diff <= 0.10 else "")
    out["disposition"], out["reason"] = disp, why
    out["original_point_wl117"] = {"AA_hi95": 1.056, "ratio": 0.999, "ci95": [0.97, 1.03], "diff_ms": -0.001}
    out["recordings"] = {k: r.get(k) for k in ("recordings_after_checks", "recordings_after_warm_up", "recordings_after_measured")}
    out["checks"] = {"before": r["checks_before"], "after": r["checks_after"]}
    out["environment"] = {k: r.get(k) for k in ("excl_before", "excl_after", "smi_before", "smi_after", "torch_before", "torch_after", "versions", "gate")}
    return out


# ------------------------------------------------------------------------------------------------ readiness
def readiness(up, native):
    an = rd(C.OUT / "analysis" / "analysis.json")
    v = an["verdict"]
    fails = an["execution_tests"]["failures"]
    elig = an["candidate_eligibility"]
    util = v["RECONSTRUCTION_UTILITY"]
    infra = up == "QUALIFIED" and native == "QUALIFIED"
    IE, IC = v["INTEGRATED_EXECUTION"], v["INFORMATION_CONTRACT"]
    if (native == "NOT_SUPPORTED" or up == "NOT_SUPPORTED" or IE == "NOT_SUPPORTED" or IC == "NOT_SUPPORTED"
            or (infra and not any(e["eligible"] for e in elig.values()) and all(u != "INCONCLUSIVE" for u in util.values()))):
        r = "NOT_READY"
    elif infra and IE == "QUALIFIED" and IC == "QUALIFIED" and not fails and all(e["eligible"] for e in elig.values()):
        r = "READY_FOR_REVIEW"
    elif infra and IE in ("QUALIFIED", "PARTIALLY_QUALIFIED") and IC in ("QUALIFIED", "PARTIALLY_COMPATIBLE") and any(e["eligible"] for e in elig.values()):
        r = "PARTIAL_INTEGRATION_READY"
    else:
        r = "INCONCLUSIVE"
    return r, v, {"execution_failures": fails, "eligibility": elig}


def main(a_root):
    an = {"protocol_sha256": C.file_sha(C.HERE / "protocol" / "rep117_amendment_qc.json"),
          "base_protocol_sha256": C.file_sha(C.HERE / "protocol" / "rep117.json")}
    an["arrays"] = {s: arrays(s) for s in ("lr3", "sss")}
    an["identities"] = identities(a_root)
    an["upstream_tests"] = upstream_tests()
    ui = rd(D / "upint_qc.json")
    if ui:
        prog = {k: v for k, v in ui.items() if "_program_vs_native_" in k}
        pipe = {k: v for k, v in ui.items() if "_pipeline_raw_vs_native_" in k}
        an["integrated_C"] = {"program_bitwise_all": all(v["bitwise"] for v in prog.values()),
                              "pipeline_component_mean_rel_max": max(v["component_mean_rel_max"] for v in pipe.values()),
                              "resources_empty": bool(ui.get("lr3_raw_resources_empty") and ui.get("sss_raw_resources_empty")), "detail": ui}
        an["integrated_C"]["ok"] = bool(an["integrated_C"]["program_bitwise_all"] and an["integrated_C"]["pipeline_component_mean_rel_max"] <= 1e-4
                                        and an["integrated_C"]["resources_empty"])
    t = an["upstream_tests"].get("test117_lr3")
    orig = "INCONCLUSIVE" if not t else ("PASS" if all(v for k, v in t["A"].items() if v is not None) else "FAIL")
    ok_arrays = all((an["arrays"][s] or {}).get("ok") for s in ("lr3", "sss"))
    present = all(an["arrays"][s] is not None for s in ("lr3", "sss")) and t is not None and ui is not None and "bench117_rep_CAR1" in an["upstream_tests"]
    bench = an["upstream_tests"].get("bench117_rep_CAR1", {})
    regress = (t and t["new_failures"]) or (an["arrays"]["lr3"] and not an["arrays"]["lr3"]["ok"]) or (an["arrays"]["sss"] and not an["arrays"]["sss"]["ok"]) \
        or (ui and not an["integrated_C"]["ok"]) or (bench and (bench.get("A_ok") and not bench.get("B_ok")))
    if not present:
        up = "INCONCLUSIVE"
    elif an["identities"]["ok"] is False or regress:
        up = "NOT_SUPPORTED"
    elif an["identities"]["ok"] and ok_arrays and not t["new_failures"] and an["integrated_C"]["ok"] and bench.get("B_ok") and bench.get("A_ok") is not None:
        up = "QUALIFIED"
    else:
        up = "INCONCLUSIVE"
    tb = task_b()
    an["task_B"] = tb
    raw = tb["disposition"]
    native = {"QUALIFIED": "QUALIFIED", "FAIL": "NOT_SUPPORTED"}.get(raw, "INCONCLUSIVE")
    ready, v0, rinfo = readiness(up, native)
    an["readiness_inputs"] = rinfo
    verdict = {"ORIGINAL_UPSTREAM_REFERENCE_TESTS": orig, "UPSTREAM_SYNCHRONIZATION_AMENDED": up, "RAW_OVERHEAD_POINT": raw,
               "NATIVE_TRANSPORT_PRESERVATION_AMENDED": native, "EXPERIMENTAL_INTEGRATION_READINESS_AMENDED": ready,
               "PRODUCTION_ADOPTION": "NOT_DECIDED_IN_THIS_BATCH",
               "unchanged_WL117": {k: v0[k] for k in ("INFORMATION_CONTRACT", "INTEGRATED_EXECUTION", "RECONSTRUCTION_UTILITY", "ABSOLUTE_QUALITY",
                                                      "COST_BUDGET", "QUALITY_PERFORMANCE")},
               "original_WL117": {k: v0[k] for k in ("UPSTREAM_SYNCHRONIZATION", "NATIVE_TRANSPORT_PRESERVATION", "EXPERIMENTAL_INTEGRATION_READINESS")}}
    an["verdict"] = verdict
    (D / "analysis_qc.json").write_text(json.dumps(an, indent=1, default=str), encoding="utf-8")
    (D / "verdict_qc.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--A-root", default=r"C:\Projects\rep117a\up")
    main(ap.parse_args().A_root)
