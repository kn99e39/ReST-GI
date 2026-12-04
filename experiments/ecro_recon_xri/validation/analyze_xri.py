"""XRI validation analysis (frozen protocol ../protocol/xri_validation.json; numpy only, no GPU). Applies the predeclared rules to the
run folders under --root (one folder per run, named as in the protocol's run list) and writes analysis_xri.json + verdict_xri.json.
python analyze_xri.py --root C:/Projects/recon_xri/out --blobs C:/Projects/recon_xri/blobs   -> <root>/analysis/
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import rules_xri as RL  # noqa: E402

VKEYS = ("mitsuba", "drjit", "freeze", "mi_dir", "torch", "cuda_torch", "numpy", "python", "host", "gpu", "cc")
TEST_KEYS = ("T3_source_rel_l1_vs_wl114c", "T3_source_maxrel_vs_wl114c", "T3_source_maxrel_vs_eager_numpy", "T8_readout_vs_wl114c",
             "T2_relation_mismatch_vs_npz", "T4_table_B2_vs_wl114c")
SEEDS = {"lr3": (1_190_000_000 + 3 * 100_000 + 1 * 1000 + 993), "sss": (1_190_000_000 + 3 * 100_000 + 0 * 1000 + 993)}


def rd(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def leaves_true(d):
    return all(bool(v) for v in d.values())


# ------------------------------------------------------------------ S: identity
def identity(R):
    b, a = rd(R / "id_before" / "identity.json"), rd(R / "id_after" / "identity.json")
    out = {"before": b and {"ok": b["ok"], "trees": {k: v["ok"] for k, v in b["trees"].items()}, "store": b.get("store")},
           "after": a and {"ok": a["ok"], "trees": {k: v["ok"] for k, v in a["trees"].items()}, "store": a.get("store")}}
    out["evidence_unchanged"] = bool(b and a and b["evidence"] == a["evidence"] and all(v is not None for v in b["evidence"].values()))
    out["evidence_sha256"] = b and b["evidence"]
    out["ok"] = bool(b and a and b["ok"] and a["ok"] and out["evidence_unchanged"])
    return out


def runtime_trees(blobdir):
    """the integrated tree's native runtime (ecro_rt117 + its dependency trees) blob-equal to the pre-integration tree A."""
    A, Cc = rd(Path(blobdir) / "blobs_A.json"), rd(Path(blobdir) / "blobs_C.json")
    deps = rd(Path(blobdir) / "runtime_dirs.json")["dirs"]
    res = {}
    for d in deps:
        pa = {k: v for k, v in A["blobs"].items() if k.startswith(f"experiments/{d}/")}
        pc = {k: v for k, v in Cc["blobs"].items() if k.startswith(f"experiments/{d}/")}
        res[d] = {"files": len(pa), "equal": pa == pc and len(pa) > 0}
    changed = sorted(k for k in A["blobs"] if Cc["blobs"].get(k) != A["blobs"][k])
    added = sorted(k for k in Cc["blobs"] if k not in A["blobs"])
    return {"dirs": res, "main_owned_files_changed_or_removed": changed, "n_added": len(added),
            "ok": all(v["equal"] for v in res.values()) and not changed}


# ------------------------------------------------------------------ N1 / N2: native A vs C
def n1(R):
    out = {}
    for scene in ("lr3", "sss"):
        P = {r: R / f"n1_{r}_{scene}" / "up" for r in ("A1", "A2", "C1")}
        if not all(Path(str(p) + ".npz").exists() for p in P.values()):
            out[scene] = {"ok": None, "reason": "missing"}
            continue
        Z = {r: np.load(str(p) + ".npz") for r, p in P.items()}
        M = {r: rd(str(p) + ".json") for r, p in P.items()}
        arr = RL.native_arrays(Z["A1"], Z["A2"], Z["C1"])
        provA = {k: (v["rel"], v["sha256_lf"]) for k, v in M["A1"]["provenance"].items()}
        provC = {k: (v["rel"], v["sha256_lf"]) for k, v in M["C1"]["provenance"].items()}
        va, vc = M["A1"].get("versions", {}), M["C1"].get("versions", {})
        ids = {"provenance_equal": provA == provC, "modules": len(provA), "provenance_diff": sorted(set(provA.items()) ^ set(provC.items()))[:10],
               "no_ecro_module_outside_root": all(not M[r]["ecro_modules_outside_root"] for r in M),
               "builds_equal": M["A1"]["builds"] == M["C1"]["builds"], "inputs_equal": M["A1"]["inputs"] == M["C1"]["inputs"],
               "versions_equal": all(va.get(k) == vc.get(k) for k in VKEYS if k in va or k in vc),
               "script_equal": len({M[r]["script_sha256"] for r in M}) == 1}
        ids["ok"] = all(ids[k] for k in ("provenance_equal", "no_ecro_module_outside_root", "builds_equal", "inputs_equal", "versions_equal", "script_equal"))
        out[scene] = {"arrays": {k: v for k, v in arr.items() if k != "quantities"}, "quantities": arr["quantities"], "identities": ids,
                      "ok": bool(arr["ok"] and ids["ok"])}
    out["ok"] = all(out.get(s, {}).get("ok") for s in ("lr3", "sss"))
    return out


def n2(R):
    ta, tc = rd(R / "n2_A" / "main_test117_lr3.json"), rd(R / "n2_C" / "main_test117_lr3.json")
    ba, bc = rd(R / "n2_A" / "main_bench117_rep.json"), rd(R / "n2_C" / "main_bench117_rep.json")
    out = {}
    if ta and tc:
        keys = sorted(k for k in ta if k.endswith("_pass"))
        out["test117_lr3"] = {"A": {k: ta[k] for k in keys}, "C": {k: tc.get(k) for k in keys},
                              "same_pass_fail": all(ta[k] == tc.get(k) for k in keys),
                              "new_failures": [k for k in keys if ta[k] is True and tc.get(k) is not True and k != "all_pass"],
                              "values": {k: {"A": ta.get(k), "C": tc.get(k), "equal": ta.get(k) == tc.get(k)} for k in TEST_KEYS},
                              "inherited_failures": [k for k in keys if ta[k] is False and k != "all_pass"]}
        out["test117_lr3"]["T3_T8_values_equal"] = all(out["test117_lr3"]["values"][k]["equal"] for k in
                                                       ("T3_source_rel_l1_vs_wl114c", "T8_readout_vs_wl114c"))
    if ba and bc:
        ca, cc = ba["arms"]["CAR1"]["checks"], bc["arms"]["CAR1"]["checks"]

        def rep_ok(c):
            return (all(v <= RL.TOL["table_rel_l1"] for k, v in c.items() if k.endswith("_rel_l1"))
                    and all(v <= RL.TOL["table_max_rel"] for k, v in c.items() if k.endswith("_max_rel")))
        fa, fc = R / "n2_A" / "rep_frame_new_CAR1.npz", R / "n2_C" / "rep_frame_new_CAR1.npz"
        fr = None
        if fa.exists() and fc.exists():
            za, zc = np.load(fa), np.load(fc)
            fr = all(np.array_equal(za[k], zc[k]) for k in za.files)
        out["bench117_rep_CAR1"] = {"A": ca, "C": cc, "A_ok": rep_ok(ca), "C_ok": rep_ok(cc), "frame_A_vs_C_bitwise": fr}
    t = out.get("test117_lr3", {})
    bch = out.get("bench117_rep_CAR1", {})
    out["ok"] = bool(t and t["same_pass_fail"] and not t["new_failures"] and t["T3_T8_values_equal"] and bch and bch["A_ok"] == bch["C_ok"]
                     and bch["frame_A_vs_C_bitwise"])
    return out


# ------------------------------------------------------------------ T: timing
def timing(R):
    out = {}
    for scene, run in (("lr3", "t1_lr3"), ("sss", "t2_sss")):
        r = rd(R / run / f"rawqc_{scene}.json")
        if r is None:
            out[scene] = {"disposition": "INCONCLUSIVE", "reason": "not executed"}
            continue
        mb = [b for b in r["blocks"] if b["phase"] == "measured"]
        X = {lab: np.array([b[lab] for b in mb]) for lab in r["labels"]}
        sd = SEEDS[scene]

        def summ(v):
            m = float(np.median(v))
            return {"median": m, "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "p99": float(np.percentile(v, 99)),
                    "max": float(v.max()), "frac_above_1p5_median": float((v > 1.5 * m).mean()), "n": int(v.size)}
        aa = RL.block_bootstrap(X, "A1", "A0", sd)
        ba = RL.block_bootstrap(X, "B", "A0", sd)
        qa = RL.block_bootstrap(X, "Q", "A0", sd)
        bq = RL.block_bootstrap(X, "B", "Q", sd)
        o = {"valid": r["valid"], "validity": r["validity"], "n_measured": len(mb), "summary": {k: summ(v) for k, v in X.items()},
             "AA": aa, "public_over_native": ba, "qualified_class_over_native": qa, "public_over_qualified_class": bq,
             "checks_before": r["checks_before"], "checks_after": r["checks_after"], "gate": r.get("gate"),
             "excl": {"before": r.get("excl_before"), "after": r.get("excl_after")}}
        if scene == "lr3":
            o["decision_1p05_contract"] = RL.amendment_decision(aa, ba, r["valid"])
        else:
            o["disposition_base_rule_descriptive"] = RL.base_rule_decision(aa, ba, r["valid"])
            o["disposition_amendment_rule_descriptive"] = RL.amendment_decision(aa, ba, r["valid"])
        if not r["valid"] or aa["ci95"][1] > 1.05:
            integ = ("INCONCLUSIVE", "invalid or A / A upper95 > 1.05")
        elif bq["ci95"][1] <= 1.05:
            integ = ("NOT_MATERIAL", "public / qualified-class upper95 <= 1.05")
        elif bq["ci95"][0] > 1.05 and bq["diff_ms"] > 0.10:
            integ = ("MATERIAL", "public / qualified-class lower95 > 1.05 and difference > 0.10 ms")
        else:
            integ = ("INCONCLUSIVE", "insufficient precision")
        o["integration_overhead"] = integ
        out[scene] = o
    return out


# ------------------------------------------------------------------ focused, raw-only, test_r117, equivalence, devcam, replay
def focused(R):
    out = {}
    for scene in ("sss", "lr3"):
        f = rd(R / f"f_{scene}" / f"focused_{scene}.json")
        out[scene] = None if f is None else {"checks": f["checks"], "failed": [k for k, v in f["checks"].items() if not v], "ok": f["all_checks_pass"],
                                             "info": f["info"], "outside_root": f["provenance"]["ecro_modules_outside_root"]}
    out["ok"] = all(out[s] and out[s]["ok"] and not out[s]["outside_root"] for s in ("sss", "lr3"))
    return out


def rawonly(R):
    out = {}
    for scene in ("sss", "lr3"):
        f = rd(R / f"n6_{scene}" / f"rawonly_{scene}.json")
        out[scene] = None if f is None else {"checks": f["checks"], "ok": f["all_checks_pass"], "info": f["info"]}
    out["ok"] = all(out[s] and out[s]["ok"] for s in ("sss", "lr3"))
    return out


def test_flags(t):
    """WL117 analyze_r117.execution() flag extraction (verbatim logic) for one scene's test_r117 output."""
    e = (t or {}).get("execution") or {}
    flags = {}
    for k, v in e.items():
        if isinstance(v, bool):
            flags[k] = v
        elif k == "mode_switch_sequence":
            flags[k] = all(s["graph_vs_eager_direct_bitwise"] and s["nonneg"] and s["finite"] for s in v)
        elif isinstance(v, dict) and "bitwise" in v:
            if k in ("light_update_vs_full_regeneration_table", "revisit_table", "revisit_frame", "source_update_table_vs_before"):
                flags[k] = v["mean_rel"] <= RL.TOL["table_rel_l1"]
            elif k.startswith("camera_cycle") or k.startswith("rng_"):
                flags[k] = v["bitwise"]
    nat = {}
    for case, r in ((t or {}).get("native") or {}).items():
        nat[case] = {"frame_repeat_current_bitwise": r["frame_repeat_current"]["bitwise"], "frame_frozen_vs_eager_bitwise": r["frame_frozen_vs_eager"]["bitwise"],
                     "frame_vs_hist_mean_rel": r["frame_vs_hist"]["mean_rel"]}
    return flags, nat


def r4(R):
    out = {}
    for scene in ("sss", "lr3"):
        tc, td = rd(R / f"r4_C_{scene}" / "rep117" / "tests" / f"test_{scene}.json"), rd(R / f"r4_D_{scene}" / "rep117" / "tests" / f"test_{scene}.json")
        if tc is None or td is None:
            out[scene] = {"ok": None}
            continue
        fc, nc = test_flags(tc)
        fd, nd = test_flags(td)
        req = {k: v for k, v in fc.items() if k != "E_lgt1_geometry_equals_F0"}
        o = {"C": fc, "D": fd, "flags_equal": fc == fd, "all_true_C": all(req.values()),
             "native_C": nc, "native_D": nd,
             "native_within_process_bitwise_C": all(v["frame_repeat_current_bitwise"] and v["frame_frozen_vs_eager_bitwise"] for v in nc.values())}
        o["ok"] = bool(o["flags_equal"] and o["all_true_C"] and o["native_within_process_bitwise_C"] and set(nc) == set(nd))
        out[scene] = o
    out["ok"] = all(out[s].get("ok") for s in ("sss", "lr3"))
    return out


def r5a(R):
    e = rd(R / "r5a_C" / "rep116a" / "stageB" / "equiv_synthetic_xri.json")
    if e is None:
        return {"ok": None}
    return {"n_cases": e.get("n_cases"), "all_bitwise": e.get("all_bitwise"), "ok": bool(e.get("all_bitwise") and e.get("n_cases") == 96)}


def devcam(R):
    d = rd(R / "r8_C" / "rep117" / "devcam" / "devcam_lr3.json")
    if d is None:
        return {"ok": None}
    p = d["persistent"]
    rec = {k: v for k, v in p["n_recordings"].items() if v is not None}
    o = {"frames_bitwise": all(c["frame_bitwise_vs_fresh_sensor_eager"] for c in p["cameras"]),
         "guides_bitwise": all(c["guides_bitwise_vs_fresh_sensor_eager"] for c in p["cameras"]), "n_cameras": len(p["cameras"]),
         "persistent_recordings": rec, "recordings_le_2": all(v <= 2 for v in rec.values())}
    o["ok"] = bool(o["frames_bitwise"] and o["guides_bitwise"] and o["recordings_le_2"] and o["n_cameras"] == 10)
    return o


def replay(R):
    out = {}
    for scene in ("sss", "lr3"):
        dmp, chk = rd(R / f"rp_dump_{scene}" / f"replay_dump_{scene}.json"), rd(R / f"rp_check_{scene}" / f"replay_check_{scene}.json")
        if dmp is None or chk is None:
            out[scene] = {"ok": None}
            continue
        o = {"C_integrated_api": dmp["integrated_api"], "D_integrated_api": chk["integrated_api"],
             "C_vs_stored_wl117": dmp["ok_vs_stored_all"], "D_vs_stored_wl117": chk["ok_vs_stored_all"],
             "C_vs_D_end_to_end": chk["ok_vs_dumped_tree_all"], "identical_inputs_bitwise": chk["identical_inputs_bitwise_all"],
             "identical_inputs_within_stage_b": chk["identical_inputs_within_stage_b_all"],
             "items_C": {k: {kk: (vv if not isinstance(vv, dict) else {x: vv[x] for x in ("bitwise", "rel_l1", "component_mean_rel_max")})
                             for kk, vv in v.items()} for k, v in dmp["items"].items()},
             "items_D": {k: {kk: (vv if not isinstance(vv, dict) else {x: vv[x] for x in ("bitwise", "rel_l1", "component_mean_rel_max")})
                             for kk, vv in v.items()} for k, v in chk["items"].items()},
             "identical_inputs": {k: {"bitwise": v["bitwise"], "stage_b": v["stage_b"]} for k, v in chk["identical_inputs"].items()},
             "outside_root": {"C": dmp["modules_outside_root"], "D": chk["modules_outside_root"]}}
        o["ok"] = bool(o["C_integrated_api"] and not o["D_integrated_api"] and o["C_vs_stored_wl117"] and o["D_vs_stored_wl117"] and o["C_vs_D_end_to_end"]
                       and o["identical_inputs_within_stage_b"] and not o["outside_root"]["C"] and not o["outside_root"]["D"])
        out[scene] = o
    out["ok"] = all(out[s].get("ok") for s in ("sss", "lr3"))
    return out


def main(root, blobdir):
    R = Path(root)
    an = {"protocol": "xri_validation.json", "S_identity": identity(R), "S_runtime_trees": runtime_trees(blobdir), "N1_native_arrays": n1(R),
          "N2_main_tests": n2(R), "T_timing": timing(R), "focused": focused(R), "N6_raw_only": rawonly(R), "R4_test_r117": r4(R),
          "R5a_tck_synthetic": r5a(R), "R8_devcam": devcam(R), "R1_R2_replay": replay(R)}
    f = an["focused"]
    t = an["T_timing"]
    lr3_dec = (t.get("lr3", {}).get("decision_1p05_contract") or ("INCONCLUSIVE", "not executed"))[0]
    integ = [t.get(s, {}).get("integration_overhead", ("INCONCLUSIVE",))[0] for s in ("lr3", "sss")]
    nat_ck = ("N3", "N4")
    native_focus = all(v for s in ("sss", "lr3") if f.get(s) for k, v in f[s]["checks"].items() if k.startswith(nat_ck))
    native_core = bool(an["S_identity"]["ok"] and an["S_runtime_trees"]["ok"] and an["N1_native_arrays"]["ok"] and an["N2_main_tests"]["ok"]
                       and native_focus and an["N6_raw_only"]["ok"])
    if not native_core or lr3_dec == "FAIL" or "MATERIAL" in integ:
        ntp = "NOT_SUPPORTED"
    elif lr3_dec == "QUALIFIED" and all(x == "NOT_MATERIAL" for x in integ):
        ntp = "QUALIFIED"
    else:
        ntp = "INCONCLUSIVE"
    recon = bool(an["R1_R2_replay"]["ok"] and an["R4_test_r117"]["ok"] and an["R5a_tck_synthetic"]["ok"]
                 and all(v for s in ("sss", "lr3") if f.get(s) for k, v in f[s]["checks"].items() if k.startswith(("R5b", "R6"))))
    contract = bool(f["ok"] and an["R8_devcam"]["ok"] and an["N6_raw_only"]["ok"])
    rp = "QUALIFIED" if recon else "NOT_SUPPORTED"
    an["verdict"] = {"NATIVE_TRANSPORT_PRESERVATION": ntp, "RECONSTRUCTION_PRESERVATION": rp,
                     "ACTIVATION_CACHE_RESOURCE_CONTRACT": "QUALIFIED" if contract else "NOT_SUPPORTED",
                     "RAW_OVERHEAD_LR3_640x360_1spp_1p05_CONTRACT": lr3_dec,
                     "INTEGRATION_OVERHEAD": {"lr3": integ[0], "sss": integ[1]},
                     "push_gate": bool(native_core and lr3_dec != "FAIL" and "MATERIAL" not in integ and recon and contract),
                     "PRODUCTION_ADOPTION": "NOT_DECIDED"}
    (R / "analysis").mkdir(parents=True, exist_ok=True)
    (R / "analysis" / "analysis_xri.json").write_text(json.dumps(an, indent=1, default=str), encoding="utf-8")
    (R / "analysis" / "verdict_xri.json").write_text(json.dumps(an["verdict"], indent=1), encoding="utf-8")
    print("XRI_ANALYSIS", json.dumps(an["verdict"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--blobs", required=True)
    a = ap.parse_args()
    main(a.root, a.blobs)
