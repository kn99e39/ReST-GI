"""WL142B: criteria of the declared protocol (worklog 142B, section 3) evaluated from the raw outputs. Writes summary.json.

    python analyze142b.py --raw results/coflo142b/primary --out results/coflo142b/primary

Every threshold below is the one of the protocol; nothing here is fitted to the results.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo141"))
import analyze141 as A                                           # noqa: E402  (the transport criterion of WL141, unchanged)

ARMS = ("C", "U")
OBJECTS = ("cushion", "cube")
READOUT = "R"
EDITS = ("nudge", "far", "cube_turn", "both")
STATE_TOLERANCE = 1e-6          # B2: states of one set of tables, selective against full
RAY_TOLERANCE = 1e-5            # B3: kept against evaluated sender ray (origin in world units, direction)
POINT_SHARE = 1e-4              # B3: share of records whose receiver point differs by more than 1e-4 world units
STORAGE_TOLERANCE = 1e-3        # B3: relative L2 of the states of the two coupling tables


def holds(t):
    return bool(t["different"] == 0 and t.get("kept_different", 0) == 0 and t.get("traced_different", 0) == 0)


def arm(raw, name):
    rows = [json.loads(p.read_text()) for p in sorted(Path(raw).glob(f"edits_{name}_*.json"))]
    out = dict(seeds=[r["seed"] for r in rows], patches=rows[0]["patches"], records=rows[0]["records"], per_surface=rows[0]["per_surface"],
               rest=[r["rest"] for r in rows], edits={})
    b0 = all(r["no_edit"][k]["traced"] == 0 for r in rows for k in ("source", "coupling", "address"))
    b1 = b2 = b3 = True
    for r in rows:
        x = r["rest"]
        b3 = b3 and max(x["rays"].values()) <= RAY_TOLERANCE and x["stored_against_address"]["different"] <= POINT_SHARE * r["records"]["coupling"] \
            and max(x["stored_against_address"]["state_relative_l2"].values()) <= STORAGE_TOLERANCE
    for e in EDITS:
        per = []
        for r in rows:
            x, n, ns = r["edits"][e], r["records"]["coupling"], r["records"]["source"]
            h1 = all(holds(x[k]["tables"]) for k in ("source", "stored", "address")) and all(x["return"][k]["different"] == 0 for k in ("source", "coupling"))
            h2 = all(v <= STATE_TOLERANCE for v in x["stored"]["state_relative_l2"].values())
            v = x["stored_against_address"]
            h3 = v["different"] <= POINT_SHARE * n and max(v["state_relative_l2"].values()) <= STORAGE_TOLERANCE \
                and ("rays" not in x or max(x["rays"].values()) <= RAY_TOLERANCE)
            b1, b2, b3 = b1 and h1, b2 and h2, b3 and h3

            def table(k, count):
                u, t = x[k]["selective"], x[k]["tables"]
                return dict(traced=u["traced"] / count, causes={c: u[c] / count for c in ("A", "B", "C")}, changed=u["changed"] / count,
                            test_s=u["test_s"], trace_s=u["trace_s"], selective_s=u["test_s"] + u["trace_s"], full_s=x[k]["full_s"],
                            ratio=(u["test_s"] + u["trace_s"]) / x[k]["full_s"], identical=t["identical"], same_point=t["same_point"],
                            different=t["different"], kept=t["kept"] / count, kept_different=t["kept_different"])
            per.append(dict(seed=r["seed"], B1=bool(h1), B2=bool(h2), B3=bool(h3), source=table("source", ns), stored=table("stored", n), address=table("address", n),
                            state_relative_l2=x["stored"]["state_relative_l2"], apply_s=x["stored"]["apply_s"], stored_against_address=v, rays=x.get("rays"),
                            fresh=x.get("fresh"), ret=x["return"], value_change=x["value_change"], operator_difference=x["operator_difference"],
                            pose_update_s=x["pose_update_s"]))
        out["edits"][e] = per
    chain = all(r["chain"][k]["different"] == 0 for r in rows for k in ("source", "coupling"))
    out["chain"] = [dict(seed=r["seed"], source=r["chain"]["source"], coupling=r["chain"]["coupling"]) for r in rows]
    out["criteria"] = dict(B0=bool(b0), B1=bool(b1 and chain), B2=bool(b2), B3=bool(b3))
    return out


def fidelity(units, name):
    """B4: the record state (kept rays; the edit state from selectively updated tables) against the canonical control with
    the same compiled response, by the transport criterion of WL141."""
    control, record = "K" + name, "S" + name
    table, crit = A.transport(units, (control, record), OBJECTS, (lambda a: "mesh"), (record, READOUT), (control, READOUT))
    return dict(table=table, criteria=crit, B4=bool(crit and all(c["fidelity"] and c["flux_holds"] for c in crit.values()) and len(crit) == 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw)
    s = dict(arms={a: arm(raw, a) for a in ARMS}, fidelity={a: fidelity(raw / "units", a) for a in ARMS})
    reg = raw / "regression" / "regression.json"
    s["regression"] = json.loads(reg.read_text()) if reg.exists() else None
    c = {k: all(s["arms"][a]["criteria"][k] for a in ARMS) for k in ("B0", "B1", "B2", "B3")}
    c["B4"] = all(s["fidelity"][a]["B4"] for a in ARMS)
    c["tests"] = bool(s["regression"] and s["regression"]["returncode"] == 0)
    s["criteria"] = c
    yes = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    per = lambda a: yes(all(s["arms"][a]["criteria"][k] for k in ("B0", "B1", "B2")) and c["tests"])
    s["verdicts"] = dict(V1=yes(c["B0"] and c["B1"] and c["B2"] and c["tests"]), V1_C=per("C"), V1_U=per("U"), V2=yes(c["B3"]), V3=yes(c["B4"]), V4="MEASURED")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(criteria=c, verdicts=s["verdicts"], per_arm={a: s["arms"][a]["criteria"] for a in ARMS},
                          fidelity={a: {p: dict(fidelity=v["fidelity"], flux=v["flux_holds"]) for p, v in s["fidelity"][a]["criteria"].items()} for a in ARMS}), indent=1))


if __name__ == "__main__":
    main()
