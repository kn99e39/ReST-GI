"""Apply the frozen Phase A rules (protocol_phase_a.json: precondition, PA1-PA4) to the confirmatory outputs.

Written after the freeze (c88ddece) and before any confirmatory result was read; it implements the protocol text only.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from phase_a_score import score_fixture

FIXTURES = ("area:baseline", "coat:test83_iid_1_L2", "coat:test83_iid_0_L2", "coat:test83_hard_1_L1", "near:0", "sss:0")
RES = ("A", "F1", "F2")
PATHS = {"E@x1": ("E-{}@x1", {"A": 1, "F1": 441, "F2": 2401}), "B@x2": ("B-{}@x2", {"A": 1, "F1": 441, "F2": 3025})}
REPS = ("E-A", "E-F1", "E-F2", "B-A", "B-F1", "B-F2")


def tag(f):
    return f.replace(":", "_")


def pick(rows, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return out[0] if out else None


def meaningful(a, b):
    """delta = eps(a) - eps(b) >= 0.05 and delta - 1.96 hypot(SE) > 0 (WL130B 'meaningful improvement')."""
    if a is None or b is None or not all(np.isfinite([a["eps"], b["eps"], a["se"], b["se"]])):
        return None
    d = a["eps"] - b["eps"]
    return dict(delta=d, se=math.hypot(a["se"], b["se"]), established=bool(d >= .05 and d - 1.96 * math.hypot(a["se"], b["se"]) > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/coflo139/phase_a")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.results)
    summary = dict(fixtures={}, rows={})
    primary_ok = {}
    for f in FIXTURES:
        t = tag(f)
        control = root / f"{t}_readout_E-A_E-F1_E-F2.npz"
        reference = root / f"{t}_R0.npz"
        arms = [root / f"{t}_readout_E-A_E-F1_E-F2.npz", root / f"{t}_readout_B-A_B-F1_B-F2.npz"]
        arms += [root / f"{t}_composed_{r}.npz" for r in REPS]
        missing = [p.name for p in [control, reference] + arms if not p.exists()]
        if control.exists() is False or reference.exists() is False:
            summary["fixtures"][f] = dict(status="MISSING", missing=missing)
            continue
        rows = score_fixture([p for p in arms if p.exists()], control, reference)
        summary["rows"][f] = rows
        pre = [pick(rows, arm="X", against="R0", roi="surface", band=b) for b in ("n1", "n2", "n3p")]
        control_failed = any(r is not None and r["verdict"] == "INADEQUATE" for r in pre)
        fx = dict(status="CONTROL_FAILED" if control_failed else "OK", missing=missing,
                  precondition={r["band"]: r["verdict"] for r in pre if r is not None})
        prim = {}
        for path, (pattern, _) in PATHS.items():
            for res in RES:
                arm = pattern.format(res)
                prim[arm] = pick(rows, arm=arm, mode="composed", against="R0", roi="surface", band="n3p")
        fx["primary"] = {k: (None if v is None else dict(eps=v["eps"], se=v["se"], n_eff=v["n_eff"], energy=v["energy"],
                                                         verdict=v["verdict"])) for k, v in prim.items()}
        v = lambda arm: prim[arm]["verdict"] if prim.get(arm) else "MISSING"
        if control_failed:
            fx["PA1"] = "NOT_EVALUABLE"
        elif v("E-A@x1") == "INADEQUATE" and v("B-A@x2") == "INADEQUATE":
            fx["PA1"] = "LOSS_PRESENT"
        elif "ADEQUATE" in (v("E-A@x1"), v("B-A@x2")):
            fx["PA1"] = "NO_LOSS_SHOWN"
        else:
            fx["PA1"] = "NOT_ESTABLISHED"
        fx["PA2"] = {}
        for path, (pattern, _) in PATHS.items():
            smallest = next((res for res in ("F1", "F2") if v(pattern.format(res)) == "ADEQUATE"), None)
            fx["PA2"][path] = dict(smallest_adequate_functional=smallest,
                                   improvement={res: meaningful(prim[pattern.format("A")], prim[pattern.format(res)])
                                                for res in ("F1", "F2")})
        fx["PA3"] = {}
        for path, (pattern, _) in PATHS.items():
            for res in RES:
                arm = pattern.format(res)
                comp = prim[arm]
                read = pick(rows, arm=arm, mode="readout", against="R0", roi="surface", band="n3p")
                m = meaningful(comp, read)
                fx["PA3"][arm] = None if m is None else dict(delta_c=m["delta"], se=m["se"],
                                                             label="COMPOUNDING" if m["established"] else "NOT_SHOWN")
        summary["fixtures"][f] = fx
        primary_ok[f] = (not control_failed, {arm: v(arm) for arm in prim})
    # PA4 selection
    sel = {}
    evaluable = [f for f, (ok, _) in primary_ok.items() if ok]
    for path, (pattern, moments) in PATHS.items():
        covered = {res: {f for f in evaluable if primary_ok[f][1][pattern.format(res)] == "ADEQUATE"} for res in RES}
        union = set().union(*covered.values())
        chosen = next((res for res in RES if covered[res] == union), None)
        if chosen is None:
            chosen = sorted(RES, key=lambda r: (-len(covered[r]), RES.index(r)))[0]
        outside = {}
        for f in evaluable:
            if f in covered[chosen]:
                continue
            verdicts = [primary_ok[f][1][pattern.format(res)] for res in RES]
            outside[f] = "INADEQUATE_AT_ALL_TESTED" if all(x == "INADEQUATE" for x in verdicts) else "NOT_ESTABLISHED"
        sel[path] = dict(covered={r: sorted(c) for r, c in covered.items()}, selected=chosen, moments=moments[chosen],
                         cover=sorted(covered[chosen]), outside=outside)
    order = sorted(PATHS, key=lambda p: (-len(sel[p]["cover"]), sel[p]["moments"], 0 if p == "B@x2" else 1))
    summary["PA4"] = dict(paths=sel, default_state=f"{order[0]} {sel[order[0]]['selected']}", evaluable=evaluable)
    Path(a.out).write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    for f, fx in summary["fixtures"].items():
        print(f, fx.get("status"), fx.get("precondition"), "PA1", fx.get("PA1"))
        for arm, r in (fx.get("primary") or {}).items():
            if r:
                print(f"   {arm:8s} eps {r['eps']:.4f} se {r['se']:.4f} energy {r['energy']:.4f} {r['verdict']}")
    print(json.dumps(summary["PA4"], indent=1))


if __name__ == "__main__":
    main()
