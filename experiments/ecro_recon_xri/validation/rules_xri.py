"""Frozen comparison rules of the XRI validation (numpy only).

TOL, cls_of, comps, metrics and within are copied VERBATIM from the already-qualified WL117 Amendment rule
(Denoise_Reconstructor @ 18d94c94: experiments/ecro_rep117/amend_qc/analyze_qc.py; protocol rep117_amendment_qc.json
task_A.equivalence_rule). The timing decision functions reproduce that protocol's task_B rule (block bootstrap of the ratio of
medians, 2,000 draws) and the WL117 base rule (rep117.json raw_overhead) exactly; they are parameterized only by labels and the
generator seed, which the XRI protocol fixes before any evidence run.
"""
import numpy as np

TOL = {"geometry_abs": 1e-6, "relation_mismatch_frac": 1e-4, "source_max_rel": 1e-5, "factor_rel_l1": 1e-5, "table_rel_l1": 1e-4,
       "table_max_rel": 1e-2, "frame_mean_rel": 1e-4}
RECON_REL_L1 = 1e-4            # rep117.json EXACTLY_COMPATIBLE (reconstructions across processes)
STAGE_B = (1e-5, 1e-3)         # WL116A stage_b tolerance |d| <= 1e-5 * (|y_ref| + 1e-3) (identical inputs, if not bitwise)


# ------------------------------------------------------------------ verbatim from analyze_qc.py (18d94c94)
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
# ------------------------------------------------------------------ end of the verbatim block


def native_arrays(A1, A2, B1):
    """Task A rule on dumped arrays: if A1 == A2 bitwise then B1 == A1 bitwise, else the class tolerance (B1 vs A1)."""
    keys = sorted(A1.files)
    out, ok = {}, True
    for k in keys:
        if k not in A2.files or k not in B1.files:
            out[k] = {"ok": False, "reason": "missing"}
            ok = False
            continue
        a1, a2, b1 = A1[k], A2[k], B1[k]
        if not (a1.shape == a2.shape == b1.shape) or a1.dtype != b1.dtype:
            out[k] = {"ok": False, "reason": "shape / dtype"}
            ok = False
            continue
        c = cls_of(k)
        mAA, mAB = metrics(a2, a1, k), metrics(b1, a1, k)
        if mAA["bitwise"]:
            good, rule = mAB["bitwise"], "bitwise (native repeat bitwise)"
        else:
            good, rule = within(mAB, c, a1), f"Main tolerance '{c}' (native repeat not bitwise)"
        ok = ok and good
        out[k] = {"class": c, "rule": rule, "ok": bool(good), "A1_vs_A2": mAA, "A1_vs_B1": mAB}
    return {"ok": ok, "n": len(keys), "n_bitwise_AB": sum(1 for v in out.values() if v.get("A1_vs_B1", {}).get("bitwise")),
            "n_native_repeat_bitwise": sum(1 for v in out.values() if v.get("A1_vs_A2", {}).get("bitwise")), "quantities": out}


def frame_ok(s):
    """frames / readouts: bitwise, or per-component mean rel <= 1e-4."""
    return bool(s["bitwise"] or s.get("component_mean_rel_max", np.inf) <= TOL["frame_mean_rel"])


def recon_ok(s):
    """reconstructions across processes: bitwise, or rel L1 <= 1e-4 (rep117.json EXACTLY_COMPATIBLE)."""
    return bool(s["bitwise"] or s["rel_l1"] <= RECON_REL_L1)


def stage_b_ok(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return bool(np.all(np.abs(a - b) <= STAGE_B[0] * (np.abs(b) + STAGE_B[1])))


# ------------------------------------------------------------------ timing
def block_bootstrap(X, num, den, seed, n_draw=2000):
    """ratio of medians median(X[num]) / median(X[den]) with the 95 % percentile interval of the block bootstrap (resample measured
    blocks with replacement, keeping each block's labels together; numpy default_rng(seed)); the amendment's statistic."""
    n = len(X[den])
    rng = np.random.default_rng(seed)
    r = []
    for _ in range(n_draw):
        i = rng.integers(0, n, n)
        r.append(np.median(X[num][i]) / np.median(X[den][i]))
    return {"ratio": float(np.median(X[num]) / np.median(X[den])), "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
            "diff_ms": float(np.median(X[num]) - np.median(X[den]))}


def amendment_decision(aa, ov, valid):
    """rep117_amendment_qc.json task_B.decision (A / A noise gate; overhead upper95 <= 1.05; FAIL = resolved regression)."""
    if not valid:
        return "INCONCLUSIVE", "invalid execution"
    if aa["ci95"][1] > 1.05:
        return "INCONCLUSIVE", "A / A upper95 > 1.05 (measurement noise)"
    if ov["ci95"][1] <= 1.05:
        return "QUALIFIED", "A / A upper95 <= 1.05 and overhead upper95 <= 1.05"
    if ov["ci95"][0] > 1.05 and ov["diff_ms"] > 0.10:
        return "FAIL", "resolved overhead regression (lower95 > 1.05 and difference > 0.10 ms)"
    return "INCONCLUSIVE", "insufficient precision"


def base_rule_decision(aa, ov, valid):
    """WL117 base rule (rep117.json raw_overhead): INCONCLUSIVE iff A / A upper95 > 1.05; FAIL iff lower95 > 1.05 and difference
    > 0.10 ms; PASS iff upper95 <= 1.05 or difference <= 0.10 ms."""
    if not valid:
        return "INCONCLUSIVE", "invalid execution"
    if aa["ci95"][1] > 1.05:
        return "INCONCLUSIVE", "A / A upper95 > 1.05"
    if ov["ci95"][0] > 1.05 and ov["diff_ms"] > 0.10:
        return "FAIL", "lower95 > 1.05 and difference > 0.10 ms"
    if ov["ci95"][1] <= 1.05:
        return "PASS", "upper95 <= 1.05"
    if ov["diff_ms"] <= 0.10:
        return "PASS", "median difference <= 0.10 ms (absolute clause)"
    return "INCONCLUSIVE", "otherwise"
