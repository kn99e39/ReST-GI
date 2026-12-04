"""XRI post hoc analysis correction of N2 (LABELLED POST HOC; the frozen analysis output is preserved unchanged).

Defect: the frozen analysis_xri.py n2() required the whole test117_lr3 'T8_readout_vs_wl114c' dict to be exactly equal in trees A and C.
That dict carries a wall-clock field ('readout_s', different in every run) and the HIGH-readout error ('hl', 'gi_*'), which the
qualified native runtime does not repeat bitwise across processes (gen117 B3 tables; the frozen N1 rule classes these readouts as
'frames / readouts' because the native repeat A1 vs A2 is not bitwise). The check could not pass by construction.
Correction (no evidence re-run, no limit changed): identical PASS / FAIL per test (frozen); T3 values exactly equal (frozen);
T8 E1 / E2 error values exactly equal; T8 HIGH and GI-pixel error values equal within the frozen frame tolerance (relative 1e-4);
the wall-clock field excluded. The corrected native verdict then follows the frozen verdict mapping unchanged.
python posthoc_n2_xri.py --eval evaluation/XRI   -> evaluation/XRI/posthoc_n2_xri.json
"""
import argparse
import json
from pathlib import Path

REL = 1e-4


def main(ev):
    E = Path(ev)
    ta = json.loads((E / "n2_A__main_test117_lr3.json").read_text(encoding="utf-8"))
    tc = json.loads((E / "n2_C__main_test117_lr3.json").read_text(encoding="utf-8"))
    an = json.loads((E / "analysis__analysis_xri.json").read_text(encoding="utf-8"))
    keys = sorted(k for k in ta if k.endswith("_pass"))
    out = {"label": "POST HOC analysis correction (frozen output preserved)", "same_pass_fail": all(ta[k] == tc.get(k) for k in keys),
           "inherited_failures": [k for k in keys if ta[k] is False and k != "all_pass"],
           "new_failures": [k for k in keys if ta[k] is True and tc.get(k) is not True and k != "all_pass"]}
    t3 = {k: {"A": ta[k], "C": tc[k], "equal": ta[k] == tc[k]} for k in ("T3_source_rel_l1_vs_wl114c", "T3_source_maxrel_vs_wl114c", "T3_source_maxrel_vs_eager_numpy")}
    t8 = {}
    for h in ("h0", "h1"):
        A, Cc = ta["T8_readout_vs_wl114c"][h], tc["T8_readout_vs_wl114c"][h]
        for c in ("e1", "e2"):
            t8[f"{h}.{c}"] = {"A": A["component_mean_rel"][c], "C": Cc["component_mean_rel"][c], "rule": "exact", "ok": A["component_mean_rel"][c] == Cc["component_mean_rel"][c]}
        for name, a, c in (("hl", A["component_mean_rel"]["hl"], Cc["component_mean_rel"]["hl"]), ("gi_pixel_rmse_rel", A["gi_pixel_rmse_rel"], Cc["gi_pixel_rmse_rel"]),
                           ("gi_pixel_max_abs", A["gi_pixel_max_abs"], Cc["gi_pixel_max_abs"])):
            rel = abs(a - c) / abs(a) if a else abs(c)
            t8[f"{h}.{name}"] = {"A": a, "C": c, "rel_diff": rel, "rule": f"relative <= {REL} (frozen frame class; native repeat not bitwise)", "ok": rel <= REL}
        t8[f"{h}.readout_s"] = {"A": A["readout_s"], "C": Cc["readout_s"], "rule": "excluded (wall-clock time)"}
    n1_t8 = {k: v["ok"] for scene in ("lr3",) for k, v in an["N1_native_arrays"][scene]["quantities"].items() if k.startswith("T8_")}
    out["T3"] = t3
    out["T8"] = t8
    out["N1_T8_arrays_frozen_rule"] = n1_t8
    b = an["N2_main_tests"]["bench117_rep_CAR1"]
    out["bench117_rep"] = {"A_ok": b["A_ok"], "C_ok": b["C_ok"], "frame_A_vs_C_bitwise": b["frame_A_vs_C_bitwise"]}
    out["N2_corrected_ok"] = bool(out["same_pass_fail"] and not out["new_failures"] and all(v["equal"] for v in t3.values())
                                  and all(v["ok"] for v in t8.values() if "ok" in v) and all(n1_t8.values()) and b["A_ok"] == b["C_ok"]
                                  and b["frame_A_vs_C_bitwise"])
    f = an["focused"]
    native_focus = all(v for s in ("sss", "lr3") for k, v in f[s]["checks"].items() if k.startswith(("N3", "N4")))
    core = bool(an["S_identity"]["ok"] and an["S_runtime_trees"]["ok"] and an["N1_native_arrays"]["ok"] and out["N2_corrected_ok"]
                and native_focus and an["N6_raw_only"]["ok"])
    t = an["T_timing"]
    lr3 = t["lr3"]["decision_1p05_contract"][0]
    integ = [t[s]["integration_overhead"][0] for s in ("lr3", "sss")]
    if not core or lr3 == "FAIL" or "MATERIAL" in integ:
        ntp = "NOT_SUPPORTED"
    elif lr3 == "QUALIFIED" and all(x == "NOT_MATERIAL" for x in integ):
        ntp = "QUALIFIED"
    else:
        ntp = "INCONCLUSIVE"
    v = an["verdict"]
    out["verdict_frozen"] = v
    out["verdict_corrected"] = dict(v, NATIVE_TRANSPORT_PRESERVATION=ntp,
                                    push_gate=bool(core and lr3 != "FAIL" and "MATERIAL" not in integ and v["RECONSTRUCTION_PRESERVATION"] == "QUALIFIED"
                                                   and v["ACTIVATION_CACHE_RESOURCE_CONTRACT"] == "QUALIFIED"))
    (E / "posthoc_n2_xri.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("POSTHOC_N2", out["N2_corrected_ok"], json.dumps(out["verdict_corrected"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    main(ap.parse_args().eval)
