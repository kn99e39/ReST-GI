"""WL141A: criteria of the declared protocol (section 5 of the worklog) evaluated from the raw outputs. Writes summary.json.

    python analyze141a.py --raw results/coflo141a/primary --out results/coflo141a/primary

Every threshold below is the one of the protocol; nothing here is fitted to the results.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo141"))
import analyze141 as A                                           # noqa: E402  (the transport criterion of WL141, unchanged)

OBJECTS = ("cushion", "sofa", "car_shell")
PAIRINGS = (("Um", "C"), ("U", "Cm"))                            # (atlas arm, grid arm) at matched patch counts
MATCH = 0.15


def controls(path):
    d = json.loads(Path(path).read_text())
    rows = {}
    for name, r in d.items():
        u = r["U"]
        kinds = u["quality"].get("atlas", {}).get("area_by_kind", {})
        top = max(kinds, key=kinds.get) if kinds else None
        c2, c4, c5, c6, c7 = u["C2"], u["C4"], u["C5"]["worst"], u["C5"]["rebuild"], u["C7"]
        row = dict(
            A1=bool(top == r["expect"] and ("stacked" not in u or u["stacked"]["same_patch"] == 0)),
            C1=bool(r["C1"]["identity_and_charts_equal"]),
            C2=bool(c2["with triangle"]["equal"] == 1.0 and c2["with triangle"]["dq_max"] <= 1e-7
                    and c2["by point"]["equal"] == 1.0 and (c2["by point"]["dq_max"] or 0) <= 1e-7),
            C3=bool(u["C3"] <= 1e-9),
            C4=bool(c4["mass_sum_error"] <= 1e-12 and abs(c4["chi2_per_dof"] - 1) <= c4["chi2_bound"] and c4["constant_error"] <= 1e-9),
            C5=bool(c5["equal"] == 1.0 and c5["dq"] <= 1e-7 and c5["field"] <= 1e-9 and c5["identity"] and c5["tables"]
                    and c5["same_chart_objects"] and u["C5"]["pose_hash_returns"]),
            C6=bool(c6["identity_equal"] and c6.get("equal", 0.0) == 1.0 and (c6.get("dq_max") or 0.0) <= 1e-7),
            C7=bool(c7["groups_spanning"]["surface"] == 0 and c7["groups_spanning"]["side"] == 0
                    and c7["address_own_surface"] == 1.0 and c7["address_own_side"] == 1.0))
        rows[name] = dict(criteria=row, regime=top, expect=r["expect"])
    keys = ("A1", "C1", "C2", "C3", "C4", "C5", "C6", "C7")
    return rows, {k: all(r["criteria"][k] for r in rows.values()) for k in keys}


def sphere(path):
    d = json.loads(Path(path).read_text())
    out = {}
    for field in ("A", "B"):
        p0 = d["P0"]["fields"][field]["A"]
        for arm in ("G", "U"):
            for budget in ("54", "96"):
                r = d[f"{arm}-{budget}"]["fields"][field]["R"]
                c = d[f"C-{budget}"]["fields"][field]["R"]
                out[f"{field} {arm}-{budget}"] = dict(
                    holds=bool(r["pole_rms"] <= 0.25 * p0["pole_rms"] and r["worst_cap_rms"] <= p0["worst_cap_rms"]),
                    pole=(r["pole_rms"], p0["pole_rms"], c["pole_rms"]), worst_cap=(r["worst_cap_rms"], p0["worst_cap_rms"], c["worst_cap_rms"]),
                    edge=(r["edge_rms"], c["edge_rms"]), rms=(r["rms"], c["rms"]),
                    patches=(d[f"{arm}-{budget}"]["patches"], d[f"C-{budget}"]["patches"]))
    return out, all(v["holds"] for v in out.values())


def share(q, key):
    if key == "small":
        return q["area_over_nominal"]["below_5pct"] / q["patches"]
    if key == "nodes":
        return q["nodes_below_1pct_mass"] / (25 * q["patches"])
    return q["edges"]["tangent_turn_deg"]["share_above_45"]


def objects(path):
    d = json.loads(Path(path).read_text())
    out = {}
    for name in OBJECTS:
        r = d[name]
        row = dict(patches={a: r[a]["patches"] for a in ("M0", "C", "U", "G", "Um", "Cm") if a in r},
                   sizes={a: r[a]["patch_size"] for a in ("C", "U", "Um", "Cm") if a in r}, contract={}, pairings={})
        for arm in ("U", "G"):
            if arm not in r:
                continue
            c = r[arm]["contract"]
            c2, c4, c5, c7 = c["C2"], c["C4"], c["C5"]["worst"], c["C7"]
            row["contract"][arm] = bool(
                c2["with triangle"]["equal"] >= 0.999 and c2["by point"]["equal"] >= 0.999 and c["C3"] <= 1e-9
                and c4["mass_sum_error"] <= 1e-12 and abs(c4["chi2_per_dof"] - 1) <= c4["chi2_bound"] and c4["constant_error"] <= 1e-9
                and c5["equal"] == 1.0 and c5["dq"] <= 1e-6 and c5["identity"] and c5["tables"]
                and c7["groups_spanning"]["surface"] == 0 and c7["groups_spanning"]["side"] == 0
                and c7["address_own_surface"] == 1.0 and c7["address_own_side"] == 1.0)
        for a, g in PAIRINGS:
            qa, qg = r[a]["quality"], r[g]["quality"]
            matched = abs(r[a]["patches"] / r[g]["patches"] - 1) <= MATCH
            packed = qa.get("atlas", {}).get("patches_by_kind", {}).get("packed", 0)
            p = dict(matched=bool(matched), patches=(r[a]["patches"], r[g]["patches"]),
                     Q1=bool(qa["several_pieces"]["patches"] <= qg["several_pieces"]["patches"] and qa["several_pieces"]["patches"] <= packed),
                     Q2=bool(share(qa, "small") <= share(qg, "small")), Q3=bool(share(qa, "nodes") <= share(qg, "nodes")),
                     Q4=bool(share(qa, "turn") <= share(qg, "turn")),
                     values=dict(several=(qa["several_pieces"]["patches"], qg["several_pieces"]["patches"]), packed=packed,
                                 small=(share(qa, "small"), share(qg, "small")), nodes=(share(qa, "nodes"), share(qg, "nodes")),
                                 turn=(share(qa, "turn"), share(qg, "turn"))), fields={})
            for field in ("A", "B"):
                wa, wg = r[a]["witness"][field]["R"], r[g]["witness"][field]["R"]
                p["fields"][field] = dict(W1=bool(wa["edge_rms"] <= wg["edge_rms"]),
                                          W2=bool(wa["rms"] <= 1.10 * wg["rms"] and wa["edge_p99"] <= 1.10 * wg["edge_p99"]),
                                          edge=(wa["edge_rms"], wg["edge_rms"]), edge_p99=(wa["edge_p99"], wg["edge_p99"]),
                                          rms=(wa["rms"], wg["rms"]))
            p["Q"] = bool(matched and p["Q1"] and p["Q2"] and p["Q3"] and p["Q4"])
            p["W"] = bool(matched and all(f["W1"] and f["W2"] for f in p["fields"].values()))
            row["pairings"][f"{a} vs {g}"] = p
        out[name] = row
    return out


def scenes(folder):
    out = {}
    for path in sorted(Path(folder).glob("scene_*.json")):
        d = json.loads(path.read_text())
        u, c = d["arms"]["U"], d["arms"]["C"]
        hits = u["camera_hits"]
        out[d["scene"]] = dict(
            R1=bool(hits["with triangle"]["maps_back"] >= 0.999 and hits["by point"]["maps_back"] >= 0.999
                    and u["edit"]["identity_unchanged"] and u["edit"]["patches_unchanged"] and u["edit"]["tables_unchanged"]),
            R5=bool(u["patches"] / c["patches"] <= 1.15), ratio=u["patches"] / c["patches"], patches=(u["patches"], c["patches"]))
    return out


def rooms(folder):
    out = {}
    for room in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        arms = json.loads((room / "arms.json").read_text())
        names = tuple(arms["sizes"][arms["arms"][0]])               # the mesh objects of the room
        row = dict(arms=arms, baselines={})
        for base in [a for a in arms["arms"] if a != "U"]:
            table, crit = A.transport(room, tuple(arms["arms"]), names, lambda arm: "mesh", ("U", "R"), (base, "R"), poses=("rest",))
            row["table"] = table
            row["baselines"][base] = crit["rest"]
        row["T1"] = all(c["fidelity"] for c in row["baselines"].values())
        row["T2"] = all(c["flux_holds"] for c in row["baselines"].values())
        out[room.name] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw)
    s = {}
    s["E0"] = {k: v["total"] for k, v in json.loads((raw / "audit" / "uv_audit.json").read_text()).items()}
    s["E1"], e1 = controls(raw / "controls" / "controls.json")
    s["E2"], s1 = sphere(raw / "objects" / "sphere.json")
    s["E3"] = objects(raw / "objects" / "objects.json")
    s["E4"] = scenes(raw / "scene")
    s["E5"] = rooms(raw / "room")
    s["E6"] = json.loads((raw / "regression" / "regression.json").read_text())
    e3, e4, e5 = s["E3"], s["E4"], s["E5"]
    pair = lambda names, key: all(p[key] for n in names for p in e3[n]["pairings"].values())
    matched = all(p["matched"] for n in OBJECTS for p in e3[n]["pairings"].values())
    c = dict(e1, S1=bool(s1), O1=all(v for n in OBJECTS for v in e3[n]["contract"].values()),
             Q_all=pair(OBJECTS, "Q"), Q_lr3=pair(("cushion", "sofa"), "Q"), W_all=pair(OBJECTS, "W"), W_lr3=pair(("cushion", "sofa"), "W"),
             R1=all(v["R1"] for v in e4.values()), R5=all(v["R5"] for v in e4.values()), matched=bool(matched),
             T1=all(v["T1"] for v in e5.values()), T2=all(v["T2"] for v in e5.values()), E6=bool(s["E6"]["returncode"] == 0))
    s["criteria"] = c
    three = lambda full, part: "SUPPORTED" if full else ("PARTIALLY SUPPORTED" if part else "NOT SUPPORTED")
    yes = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    s["verdicts"] = dict(
        V1=yes(c["A1"]),
        V2=three(c["Q_all"], c["Q_lr3"]),
        V3=yes(all(c[k] for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "O1", "R1", "E6"))),
        V4=three(c["S1"] and c["W_all"], c["W_lr3"]),
        V5=yes(c["T1"] and c["T2"]),
        V6=yes(c["R5"] and c["matched"]))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(criteria=c, verdicts=s["verdicts"]), indent=1))


if __name__ == "__main__":
    main()
