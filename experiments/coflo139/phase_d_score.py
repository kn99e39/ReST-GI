"""Score WL139 Phase D (protocol_phase_d.json): primary and secondary rows with the project's block statistics
(experiments/ecro_d01b/stats_b.py, unchanged) and the frozen findings D1-D8. Writes <out>/scores.json."""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/ecro_d01b"))
import stats_b as SB  # noqa: E402

P = json.loads((HERE / "protocol_phase_d.json").read_text(encoding="utf8"))
if os.environ.get("COFLO139_D_DEV"):           # development smoke only
    P["out"] = json.loads(Path(os.environ["COFLO139_D_DEV"]).read_text(encoding="utf8"))["out"]
OUT = ROOT / P["out"]
TOL, SE_MAX = 0.05, 0.015
BANDS = ("n1", "n2", "n3p", "total")


def tag(view):
    return view.replace(":", "_").replace("@", "_at")


def with_total(x):
    """[2, 3, H, W, 3] -> [2, 4, H, W, 3]."""
    return np.concatenate([x, x.sum(1, keepdims=True)], 1)


def row(kind, arm, against, roi, band, a, r, mask, **extra):
    """a, r: [2, H, W, 3] halves."""
    st = SB.debiased(a[0], r[0], a[1], r[1], mask)
    energy = float(SB.lum(a.mean(0))[mask].sum() / max(SB.lum(r.mean(0))[mask].sum(), 1e-30))
    se = st.get("se", float("nan"))
    verdict = SB.three_state(st["eps"], se, TOL, st.get("n_eff"), se_max=SE_MAX)
    return dict(kind=kind, arm=arm, against=against, roi=roi, band=band, eps=float(st["eps"]),
                se=None if se is None else float(se), n_eff=st.get("n_eff"), energy=energy, verdict=verdict, **extra)


def delta_rule(a, b, positive, negative):
    """a - b with the frozen significance rule (>= 0.05 and delta - 1.96 hypot(SE) > 0)."""
    d = a["eps"] - b["eps"]
    s = math.hypot(a["se"] or 0., b["se"] or 0.)
    if d >= .05 and d - 1.96 * s > 0:
        return dict(delta=d, se=s, finding=positive)
    if -d >= .05 and -d - 1.96 * s > 0:
        return dict(delta=d, se=s, finding=negative)
    return dict(delta=d, se=s, finding="NOT_SHOWN")


def load_halves(path0):
    z0, z1 = np.load(path0), np.load(str(path0).replace("_h0.npz", "_h1.npz"))
    return z0, z1


def pair(z0, z1, key):
    return np.stack([z0[key], z1[key]]).astype(np.float64)


def score_groups():
    rows, findings = [], {}
    for group, g in P["groups"].items():
        family = g["family"]
        gdir = OUT / "groups" / group
        for c in g["configs"]:
            view = c["view"]
            z0, z1 = load_halves(gdir / f"{tag(view)}_h0.npz")
            for pose in c["cameras"]:
                rv = view if pose == "A" else view + "@B"
                ref = with_total(np.load(OUT / "reference" / f"{tag(rv)}_R0.npz")["R0"].astype(np.float64))
                surface = z0[f"roi_surface@{pose}"] & z1[f"roi_surface@{pose}"]
                medium = z0[f"roi_medium@{pose}"] & z1[f"roi_medium@{pose}"]
                arms = [k.split("@")[0] for k in z0.files if k.endswith(f"@{pose}") and not k.startswith(("roi_", "part_", "phys_", "EMIT"))]
                for arm in arms:
                    a = with_total(pair(z0, z1, f"{arm}@{pose}"))
                    for k, band in enumerate(BANDS):
                        kind = ("primary" if band in ("total", "n3p") and arm in ("prod", "stale") else "secondary")
                        rows.append(row(kind, arm, "R0", "surface", band, a[:, k], ref[:, k], surface,
                                        group=group, view=view, pose=pose))
                        if medium.sum() >= 64:
                            rows.append(row("secondary", arm, "R0", "medium", band, a[:, k], ref[:, k], medium,
                                            group=group, view=view, pose=pose))
            # state-space rows (pose A): the states against the physical states through the same camera records
            surface = z0["roi_surface@A"] & z1["roi_surface@A"]
            ph = {k[5:-2]: pair(z0, z1, k) for k in z0.files if k.startswith("phys_")}
            part = {k[5:-2]: pair(z0, z1, k) for k in z0.files if k.startswith("part_")}
            ss = []
            if "single" in part:
                ss.append(("single", part["single"], "phys_Y2", ph["Y2"]))
            if "Yh" in ph and "explicit" in part:
                ss.append(("explicit+learned", part["explicit"] + part["learned"], "phys_Yh", ph["Yh"]))
                ss.append(("explicit+learned_scale", part["explicit"] + part["learned_scale"], "phys_Yh", ph["Yh"]))
                ss.append(("explicit", part["explicit"], "phys_Yh", ph["Yh"]))
                ss.append(("single+explicit+learned", part["single"] + part["explicit"] + part["learned"], "phys_Y2+Yh",
                           ph["Y2"] + ph["Yh"]))
            if "explicit_orders" in part and "Yh" in ph:
                ss.append(("explicit_orders", part["explicit_orders"], "phys_Yh", ph["Yh"]))
            if family == "coat":
                prod_n3 = pair(z0, z1, "prod@A")[:, 2]
                ss.append(("prod_n3p", prod_n3, "phys_Y2", ph["Y2"]))
                if "oracle@A" in z0.files:
                    ss.append(("oracle_n3p", pair(z0, z1, "oracle@A")[:, 2], "phys_Y2", ph["Y2"]))
            for arm, a, against, r in ss:
                rows.append(row("state", arm, against, "surface", "state", a, r, surface, group=group, view=view, pose="A"))
            # D8 descriptive shares
            prod = pair(z0, z1, "prod@A").mean(0)
            lum = lambda x: float(SB.lum(x)[surface].sum())
            share = dict(n3p_of_total=lum(prod[2]) / max(lum(prod.sum(0)), 1e-30))
            if "learned" in part:
                share["learned_of_n3p"] = lum(part["learned"].mean(0)) / max(lum(prod[2]), 1e-30)
            findings.setdefault("D8_learned_share", {})[view] = share
    # findings D1-D5
    get = lambda **k: next((r for r in rows if all(r.get(a) == b for a, b in k.items())), None)
    for r in rows:
        if r["kind"] == "primary" and r["arm"] == "prod":
            findings.setdefault("D1_fidelity", {})[f"{r['view']}@{r['pose']} {r['band']}"] = r["verdict"]
    for group, g in P["groups"].items():
        for c in g["configs"]:
            view = c["view"]
            prod = get(arm="prod", view=view, pose="A", band="n3p", roi="surface")
            noG = get(arm="noG", view=view, pose="A", band="n3p", roi="surface")
            scale = get(arm="scale", view=view, pose="A", band="n3p", roi="surface")
            if noG:
                findings.setdefault("D2_global_tail", {})[view] = delta_rule(noG, prod, "GLOBAL_TAIL_HELPS", "GLOBAL_TAIL_HURTS")
            if scale:
                findings.setdefault("D3_training", {})[view] = delta_rule(scale, prod, "TRAINING_HELPS", "TRAINING_HURTS")
            if "B" in c["cameras"]:
                b = get(arm="prod", view=view, pose="B", band="total", roi="surface")
                findings.setdefault("D5_camera_reuse", {})[view] = dict(
                    verdict=b["verdict"], finding="REUSE_SUPPORTED" if b["verdict"] == "ADEQUATE" else b["verdict"])
        for e in g.get("edits", []):
            up_n3 = get(arm="prod", view=e["to"], pose="A", band="n3p", roi="surface")
            up_t = get(arm="prod", view=e["to"], pose="A", band="total", roi="surface")
            st_t = get(arm="stale", view=e["to"], pose="A", band="total", roi="surface")
            d = delta_rule(st_t, up_t, "STALE_DETECTED", "STALE_BETTER") if st_t else None
            findings.setdefault("D4_edit", {})[f"{e['from']}->{e['to']}"] = dict(
                update="UPDATE_SUPPORTED" if up_n3["verdict"] == "ADEQUATE" else f"UPDATE_{up_n3['verdict']}",
                stale=None if d is None else dict(d, finding=d["finding"] if d["finding"] == "STALE_DETECTED"
                                                  else "EDIT_NOT_RESOLVED"))
    return rows, findings


def score_sequences():
    rows, findings = [], {}
    for name in P["sequences"]:
        f = OUT / "sequences" / f"{name}.npz"
        if not f.exists():
            findings[name] = "MISSING"
            continue
        z = np.load(f)
        mask = z["roi_surface"]
        ph = np.stack([z["phys_h0"], z["phys_h1"]]).astype(np.float64)
        out = {}
        for arm in ("learned", "oracle"):
            if f"{arm}_h0" in z.files:
                a = np.stack([z[f"{arm}_h0"], z[f"{arm}_h1"]]).astype(np.float64)
                r = row("primary" if arm == "learned" else "secondary", arm, "phys", "surface", "sequence", a, ph, mask,
                        sequence=name)
                rows.append(r)
                out[arm] = r["verdict"]
        findings[name] = out
    return rows, findings


def score_dielectric():
    rows, findings = [], {}
    f = OUT / "dielectric" / "S128.npz"
    if not f.exists():
        return rows, dict(S128="MISSING")
    z = np.load(f)
    mask = z["roi_surface"]
    h = lambda k: np.stack([z[f"{k}_h0"], z[f"{k}_h1"]]).astype(np.float64)
    verdicts = {}
    for arm in ("learn", "phys", "uninformed"):
        for name, against in (("q", "phys_q"), ("single", "phys_Y2"), ("explicit", "phys_b3")):
            r = row("primary", f"{arm}_{name}", against, "surface", "state", h(f"{arm}_{name}"), h(against), mask)
            rows.append(r)
            verdicts[(arm, name)] = r["verdict"]
    split = any(verdicts[("uninformed", n)] == "INADEQUATE" and verdicts[("learn", n)] == "ADEQUATE" for n in ("q", "single"))
    findings["split"] = "SPLIT_DETECTED" if split else "SPLIT_NOT_DETECTED"
    findings["verdicts"] = {f"{a}_{n}": v for (a, n), v in verdicts.items()}
    req = ROOT / "results/coflo139/i5_requalify/comparison.json"
    if req.exists():
        rep = json.loads(req.read_text())
        ok = all(v["bitwise_equal"] == v["arrays"] for v in rep.values())
        findings["requalify"] = dict(finding="REQUALIFIED" if ok else "NOT_REQUALIFIED",
                                     arrays={k: f"{v['bitwise_equal']}/{v['arrays']}" for k, v in rep.items()})
    else:
        findings["requalify"] = "MISSING"
    return rows, findings


def main():
    g_rows, g_find = score_groups()
    s_rows, s_find = score_sequences()
    d_rows, d_find = score_dielectric()
    findings = dict(g_find, D6_sequence=s_find, D7_dielectric=d_find)
    doc = dict(protocol="protocol_phase_d.json", rows=g_rows + s_rows + d_rows, findings=findings)
    (OUT / "scores.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf8")
    for r in doc["rows"]:
        if r["kind"] in ("primary", "state"):
            where = r.get("view") or r.get("sequence") or "S128"
            print(f"{r['kind']:8s} {where:24s} {r.get('pose', ''):1s} {r['arm']:26s} vs {r['against']:10s} {r['band']:8s} "
                  f"eps {r['eps']:.4f} se {r['se'] if r['se'] is None else round(r['se'], 4)} E {r['energy']:.3f} {r['verdict']}")
    print(json.dumps(findings, indent=1, default=str))


if __name__ == "__main__":
    main()
