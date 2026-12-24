"""WL142: criteria of the declared protocol (worklog 142, section 4) evaluated from the raw outputs. Writes summary.json.

    python analyze142.py --raw results/coflo142/primary --out results/coflo142/primary

Every threshold below is the one of the protocol; nothing here is fitted to the results.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo141"))
import analyze141 as A                                           # noqa: E402  (the transport criterion of WL141, unchanged)

# record arm -> (canonical control with this batch's response, stored canonical arm of WL141, reference kind, readout)
ARMS = {"P": ("KP", "P0", "primitive", "A"), "C": ("KC", "C", "mesh", "R")}
EDITS = ("nudge", "sphere_far", "cube_turn", "both")
STATE_TOLERANCE = 1e-6


def tables_hold(t):
    return bool(t["different"] == 0 and t.get("kept_different", 0) == 0 and t.get("traced_different", 0) == 0)


def edits(raw, arm):
    rows = [json.loads(p.read_text()) for p in sorted(Path(raw).glob(f"edits_{arm}_*.json"))]
    out = dict(seeds=[r["seed"] for r in rows], patches=rows[0]["patches"], records=rows[0]["records"], edits={}, rest=[r["rest"] for r in rows])
    k0 = all(r["no_edit"][k]["traced"] == 0 for r in rows for k in ("source", "coupling"))
    k1 = k2 = k3 = True
    for e in EDITS:
        per = []
        for r in rows:
            x = r["edits"][e]
            h1 = all(tables_hold(x["tables"][k]) for k in ("source", "coupling"))
            h2 = all(v <= STATE_TOLERANCE for v in x["state_relative_l2"].values())
            h3 = all(x["return"][k]["different"] == 0 for k in ("source", "coupling"))
            k1, k2, k3 = k1 and h1, k2 and h2, k3 and h3
            share = {}
            for k in ("source", "coupling"):
                u, t = x["selective"][k], x["tables"][k]
                n = u["records"]
                share[k] = dict(records=n, A=u["A"] / n, B=u["B"] / n, C=u["C"] / n, traced=u["traced"] / n, changed=t["changed_address"] / n,
                                traced_unchanged=(u["traced"] - u["changed"]) / n, kept=t["kept"] / n, kept_different=t["kept_different"],
                                identical=t["identical"], same_point=t["same_point"], different=t["different"],
                                test_s=u["test_s"], trace_s=u["trace_s"], full_s=x["full"][f"{k}_s"])
            per.append(dict(seed=r["seed"], K1=h1, K2=h2, K3=h3, share=share, state_relative_l2=x["state_relative_l2"],
                            apply_s=(x["selective"]["apply_s"], x["full"]["apply_s"]), value_change=x["value_change"],
                            canonical_b2_change=x.get("canonical_b2_change"), operator_difference=x["operator_difference"],
                            pose_update_s=x["pose_update_s"]))
        out["edits"][e] = per
    chain = all(r["chain"][k]["different"] == 0 for r in rows for k in ("source", "coupling"))
    out["chain"] = [dict(seed=r["seed"], **{k: r["chain"][k] for k in ("source", "coupling")}) for r in rows]
    out["floors"] = dict(canonical=next((r["canonical_seed_floor"] for r in rows if "canonical_seed_floor" in r), None),
                         records=next((r["record_seed_floor"] for r in rows if "record_seed_floor" in r), None))
    out["criteria"] = dict(K0=bool(k0), K1=bool(k1 and chain), K2=bool(k2), K3=bool(k3))
    return out


def fidelity(units, arm):
    """K4 against the canonical control built with this batch's response. The same criterion against the stored units of WL141,
    and the control against those stored units (the effect of the response instance), are reported beside it."""
    control, stored, kind, readout = ARMS[arm]
    record, objects, ref = "R" + arm, ("sphere", "cube"), (lambda a: kind)
    table, crit = A.transport(units, (control, stored, record), objects, ref, (record, readout), (control, readout))
    _, against_stored = A.transport(units, (stored, record), objects, ref, (record, readout), (stored, readout))
    _, instance = A.transport(units, (stored, control), objects, ref, (control, readout), (stored, readout))
    return dict(table=table, criteria=crit, against_stored=against_stored, response_instance=instance,
                K4=bool(crit and all(c["fidelity"] and c["flux_holds"] for c in crit.values()) and len(crit) == 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw)
    s = dict(arms={}, fidelity={})
    for arm in ARMS:
        s["arms"][arm] = edits(raw, arm)
        s["fidelity"][arm] = fidelity(raw / "units", arm)
    reg = raw / "regression" / "regression.json"
    s["regression"] = json.loads(reg.read_text()) if reg.exists() else None
    c = {k: all(s["arms"][a]["criteria"][k] for a in ARMS) for k in ("K0", "K1", "K2", "K3")}
    c["K4"] = all(s["fidelity"][a]["K4"] for a in ARMS)
    c["tests"] = bool(s["regression"] and s["regression"]["returncode"] == 0)
    s["criteria"] = c
    yes = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    s["verdicts"] = dict(V1=yes(c["K0"] and c["K1"] and c["K3"] and c["tests"]), V2=yes(c["K2"]), V3=yes(c["K4"]), V4="MEASURED")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(criteria=c, verdicts=s["verdicts"],
                          per_arm={a: s["arms"][a]["criteria"] for a in ARMS},
                          fidelity={a: {p: dict(fidelity=v["fidelity"], flux=v["flux_holds"]) for p, v in s["fidelity"][a]["criteria"].items()} for a in ARMS}), indent=1))


if __name__ == "__main__":
    main()
