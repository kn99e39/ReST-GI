"""WL142A: criteria of the declared protocol (worklog 142A, section 3) evaluated from the raw outputs. Writes summary.json.

    python analyze142a.py --raw results/coflo142a/primary --out results/coflo142a/primary

Every threshold below is the one of the protocol; nothing here is fitted to the results.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo141"))
import analyze141 as A                                           # noqa: E402  (the transport criterion of WL141, unchanged)

# arm -> (canonical control of WL142, record arm of WL142, reference kind, readout of the criterion)
ARMS = {"P": ("KP", "RP", "primitive", "A"), "C": ("KC", "RC", "mesh", "R")}
EDITS = ("nudge", "sphere_far", "cube_turn", "both")
STATE_TOLERANCE = 1e-6          # J2: states of one table, selective against full
RAY_TOLERANCE = 1e-5            # J3: stored against evaluated sender ray (origin in world units, direction)
POINT_SHARE = 1e-4              # J3: share of records whose receiver point differs by more than 1e-4 world units
STORAGE_TOLERANCE = 1e-3        # J3: relative L2 of the states of the two tables
COST_MARGIN = 0.15              # J5: selective seconds / full seconds <= traced share + margin (mesh arm)
COST_ARM = "C"


def arm(raw, name):
    rows = [json.loads(p.read_text()) for p in sorted(Path(raw).glob(f"rays_{name}_*.json"))]
    out = dict(seeds=[r["seed"] for r in rows], patches=rows[0]["patches"], records=rows[0]["records"], per_surface=rows[0]["per_surface"],
               rest=[r["rest"] for r in rows], edits={})
    j0 = all(r["no_edit"]["traced"] == 0 for r in rows)
    j1 = j2 = j3 = j5 = True
    for r in rows:
        x = r["rest"]
        j3 = j3 and max(x["rays"].values()) <= RAY_TOLERANCE and x["stored_against_address"]["different"] <= POINT_SHARE * r["records"]["coupling"] \
            and max(x["stored_against_address"]["state_relative_l2"].values()) <= STORAGE_TOLERANCE
    for e in EDITS:
        per = []
        for r in rows:
            x, n = r["edits"][e], r["records"]["coupling"]
            s, a = x["stored"], x["address"]
            t = s["tables"]
            h1 = t["different"] == 0 and t["kept_different"] == 0 and t["traced_different"] == 0 and x["return"]["tables"]["different"] == 0
            h2 = all(v <= STATE_TOLERANCE for v in s["state_relative_l2"].values())
            v = x["stored_against_address"]
            h3 = v["different"] <= POINT_SHARE * n and max(v["state_relative_l2"].values()) <= STORAGE_TOLERANCE \
                and ("rays" not in x or max(x["rays"].values()) <= RAY_TOLERANCE)
            sel_s = s["selective"]["test_s"] + s["selective"]["trace_s"]
            adr_s = a["selective"]["test_s"] + a["selective"]["trace_s"]
            share = s["selective"]["traced"] / n
            ratio = sel_s / s["full_s"]
            h5 = ratio <= share + COST_MARGIN
            j1, j2, j3 = j1 and h1, j2 and h2, j3 and h3
            if name == COST_ARM:
                j5 = j5 and h5
            per.append(dict(seed=r["seed"], J1=bool(h1), J2=bool(h2), J3=bool(h3), J5=bool(h5), traced=share,
                            causes={k: s["selective"][k] / n for k in ("A", "B", "C")},
                            stored=dict(test_s=s["selective"]["test_s"], trace_s=s["selective"]["trace_s"], selective_s=sel_s, full_s=s["full_s"], ratio=ratio,
                                        identical=t["identical"], same_point=t["same_point"], different=t["different"], kept=t["kept"],
                                        kept_different=t["kept_different"], state_relative_l2=s["state_relative_l2"], apply_s=s["apply_s"]),
                            address=dict(test_s=a["selective"]["test_s"], trace_s=a["selective"]["trace_s"], selective_s=adr_s, full_s=a["full_s"],
                                         ratio=adr_s / a["full_s"], traced=a["selective"]["traced"] / n, different=a["tables"]["different"],
                                         identical=a["tables"]["identical"]),
                            stored_against_address=v, rays=x.get("rays"), fresh=x.get("fresh"), source=x["source"], ret=x["return"]["tables"],
                            operator_difference=x["operator_difference"]))
        out["edits"][e] = per
    chain = all(r["chain"]["tables"]["different"] == 0 for r in rows)
    out["chain"] = [dict(seed=r["seed"], **r["chain"]["tables"]) for r in rows]
    out["criteria"] = dict(J0=bool(j0), J1=bool(j1 and chain), J2=bool(j2), J3=bool(j3), J5=bool(j5) if name == COST_ARM else None)
    return out


def fidelity(units, name):
    """J4: the stored-ray record state against the canonical control of WL142 (same compiled response), by the transport
    criterion of WL141. The record units of WL142 (evaluated rays) are in the table beside it."""
    control, record142, kind, readout = ARMS[name]
    record = "S" + name
    table, crit = A.transport(units, (control, record142, record), ("sphere", "cube"), (lambda a: kind), (record, readout), (control, readout))
    return dict(table=table, criteria=crit, J4=bool(crit and all(c["fidelity"] and c["flux_holds"] for c in crit.values()) and len(crit) == 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw)
    s = dict(arms={a: arm(raw, a) for a in ARMS}, fidelity={a: fidelity(raw / "units", a) for a in ARMS})
    reg = raw / "regression" / "regression.json"
    s["regression"] = json.loads(reg.read_text()) if reg.exists() else None
    c = {k: all(s["arms"][a]["criteria"][k] for a in ARMS) for k in ("J0", "J1", "J2", "J3")}
    c["J4"] = all(s["fidelity"][a]["J4"] for a in ARMS)
    c["J5"] = bool(s["arms"][COST_ARM]["criteria"]["J5"])
    c["tests"] = bool(s["regression"] and s["regression"]["returncode"] == 0)
    s["criteria"] = c
    yes = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    s["verdicts"] = dict(V1=yes(c["J0"] and c["J1"] and c["J2"] and c["tests"]), V2=yes(c["J3"] and c["J4"]), V3=yes(c["J5"]), V4="MEASURED")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(criteria=c, verdicts=s["verdicts"], per_arm={a: s["arms"][a]["criteria"] for a in ARMS},
                          fidelity={a: {p: dict(fidelity=v["fidelity"], flux=v["flux_holds"]) for p, v in s["fidelity"][a]["criteria"].items()} for a in ARMS}), indent=1))


if __name__ == "__main__":
    main()
