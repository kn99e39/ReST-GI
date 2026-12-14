"""WL131 chain stop gates (protocol gr131_v1 stop conditions). Exit 0 = continue, 3 = stop condition met (reasons printed).
python gate131.py complete RESULTS_DIR     C2 (relation_q = state_rays_q record for record, control copy equal) and C6 (0 uncovered)
python gate131.py contract RESULTS_DIR     C4 / C5 for R3 (stop: inconsistent measure / linearity violation)"""
import json
import sys
from pathlib import Path


def complete(d):
    bad = []
    for f in sorted(d.glob("complete_b1_*.json")):
        r = json.loads(f.read_text())
        q = r["relation_q_vs_state_rays_q"]
        if not (q["hit_equal"] == q["n"] and q["bin_equal_on_hits"] == q["n"] and q["flags_equal"] == q["n"]):
            bad.append(f"{f.name}: C2 relation_q != state_rays_q {q}")
        if not r["control_offsets_copy_equal"]:
            bad.append(f"{f.name}: R-Control copy differs")
        if r["completeness_native"]["uncovered"]:
            bad.append(f"{f.name}: C6 uncovered {r['completeness_native']['uncovered']}")
    for f in sorted(d.glob("complete_wl126_*.json")):
        r = json.loads(f.read_text())
        if r["completeness_native_all"]["uncovered"]:
            bad.append(f"{f.name}: C6 uncovered {r['completeness_native_all']['uncovered']}")
    return bad


def contract(d):
    bad = []
    for f in sorted(d.glob("contract_*.json")):
        r = json.loads(f.read_text())
        if not r["C5"]["rays_identical_under_field_change"] or (r["C5"]["linearity_max_rel"] or 0) > 1e-9:
            bad.append(f"{f.name}: C5 {r['C5']}")
        for k, v in r["C4a"].items():
            if k.startswith("R3") and (abs(v["pooled_z"]) > 4 or v["ks_t_p"] < 1e-3):
                bad.append(f"{f.name}: C4a {k} pooled_z {v['pooled_z']:.2f} ks_p {v['ks_t_p']:.2g}")
        for fld, x in r["C4b"].items():
            for k, v in x["arms"].items():
                if k.startswith("R3") and abs(v["pooled_z"]) > 4:
                    bad.append(f"{f.name}: C4b {fld} {k} pooled_z {v['pooled_z']:.2f}")
    return bad


if __name__ == "__main__":
    kind, d = sys.argv[1], Path(sys.argv[2])
    bad = complete(d) if kind == "complete" else contract(d)
    print(json.dumps(dict(gate=kind, stop=bool(bad), reasons=bad), indent=1))
    sys.exit(3 if bad else 0)
