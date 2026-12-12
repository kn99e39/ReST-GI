"""WL127A Stage D: OWN scale diagnostics against the qualified independent predictor (diagnostic only; no objective changes).

pilot127.gamma (unchanged) of the original WL127 64-proposal pilot replicas (nee_0-3, mis_0-3 of panels 0 and 5, read-only)
against the pooled qualified predictor and against each half alone; stratified loss accounting (protocol127a.json
own_diagnostics). Writes <root>/<scene>/own.json.

    python own127a.py ROOT PRIOR SCENE
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ecro_mis127"))
import ladder127a as L  # noqa: E402

REPLICAS, REPLICA_SPP = 4, 64           # WL127 pilot replicas (test127a overrides the budget)


def weights(t2, th, nb):
    """The OWN weight 1 / den^2 of pilot127.gamma (den = per patch-channel mean over bins + 0.5 x global mean)."""
    total = (t2+th).reshape(-1, nb, 3)
    den = total.mean(1, keepdims=True)+.5*total.mean()
    return (1/np.square(den)).repeat(nb, axis=1).reshape(-1, 3), den[:, 0, :]


def strata(p, t, p0, p1, nb):
    """Exclusive whole-slot classes and their shares of the OWN sums, per term (whole, single, global)."""
    pw, tw = (x[0]+x[1] for x in (p, t))
    ps, ts = pw.sum(1), tw.sum(1)
    h0, h1 = (x[0].sum(1)+x[1].sum(1) for x in (p0, p1))
    pos = ps > 0
    cut = [np.quantile(h[h > 0], .99) if (h > 0).any() else np.inf for h in (h0, h1)]
    high = (h0 >= cut[0]) & (h1 >= cut[1]) & (h0 > 0) & (h1 > 0)       # top 1 % of positive slots in BOTH halves
    median = np.median(ps[pos]) if pos.any() else 0.
    classes = {}
    classes["target_zero_predictor_positive"] = (ts == 0) & pos
    classes["both_zero"] = (ts == 0) & ~pos
    classes["target_positive_predictor_zero"] = (ts > 0) & ~pos
    rest = (ts > 0) & pos
    classes["persistent_high_energy"] = rest & high
    classes["low_energy"] = rest & ~high & (ps <= median)
    classes["other"] = rest & ~high & (ps > median)
    assert sum(c.astype(int) for c in classes.values()).max() == 1
    w, den_t = weights(t[0], t[1], nb)
    _, den_p = weights(p[0], p[1], nb)
    terms = {"whole": (pw, tw), "single": (p[0], t[0]), "global": (p[1], t[1])}
    out = dict(classes={}, dominance={}, denominator={})
    totals = {}
    for name, (a, b) in terms.items():
        totals[name] = dict(wpp=(w*a*a).sum(1), wpt=(w*a*b).sum(1), wtt=(w*b*b).sum(1), wdd=(w*(a-b)**2).sum(1),
                            p=a.sum(1), t=b.sum(1))
    for cname, mask in classes.items():
        row = dict(slot_fraction=float(mask.mean()))
        for name, tot in totals.items():
            row[name] = {k: float(v[mask].sum()/max(v.sum(), 1e-300)) for k, v in tot.items()}
        out["classes"][cname] = row

    def carrying(v, fraction):
        s = np.sort(v)[::-1]
        c = np.cumsum(s)
        return float((np.searchsorted(c, fraction*c[-1])+1)/len(v)) if c[-1] > 0 else float("nan")
    for name, tot in totals.items():
        out["dominance"][name] = {f"{k}_slot_fraction_for_{int(f*100)}pct": carrying(tot[k], f)
                                  for k in ("wtt", "wdd") for f in (.5, .9)}
    r = (den_t/np.maximum(den_p, 1e-300)).repeat(nb, axis=0).reshape(-1, 3)
    pe = pw
    wpp = w*pw*pw
    order = np.argsort(r.ravel())
    cum = np.cumsum(pe.ravel()[order])
    q = {f"q{int(x*100)}": float(r.ravel()[order][min(np.searchsorted(cum, x*cum[-1]), len(order)-1)]) for x in (.1, .5, .9)}
    out["denominator"] = dict(ratio_target_over_predictor_energy_weighted_quantiles=q,
                              predictor_energy_share_ratio_above_2=float(pe[r > 2].sum()/max(pe.sum(), 1e-300)),
                              predictor_energy_share_ratio_below_half=float(pe[r < .5].sum()/max(pe.sum(), 1e-300)),
                              weighted_predictor_energy_share_ratio_above_2=float(wpp[r > 2].sum()/max(wpp.sum(), 1e-300)),
                              weighted_predictor_energy_share_ratio_below_half=float(wpp[r < .5].sum()/max(wpp.sum(), 1e-300)))
    return out


def run(root, prior, kind):
    import pilot127 as P
    from area127 import T
    from scene127 import digest, save
    nb = T.P.NB
    ladder = json.loads((root/kind/"ladder.json").read_text())
    result = dict(scene=kind, predictor_status=ladder["predictor"],
                  label="resolved" if ladder["predictor"] == "PREDICTOR_QUALIFIED" else "unresolved", panels={})
    for panel in L.PILOT:
        tier = ladder["panels"][str(panel)]["final_tier"]
        ra, rb = (L.half_records(root, prior, kind, panel, h, tier) for h in (0, 1))
        h0, h1 = L.pool_chunks(ra), L.pool_chunks(rb)
        both = L.pool_chunks(ra+rb)
        predictors = {"pooled": both, "half0": h0, "half1": h1}
        folder = prior/kind/f"pilot_panel{panel:02d}"
        row = dict(tier=tier, targets={}, gamma={}, strata={})
        for arm in ("nee", "mis"):
            for rep in range(REPLICAS):
                path = folder/f"{arm}_{rep}.npz"
                rec = L.load(path)
                assert int(rec["spp"]) == REPLICA_SPP and str(rec["arm"]) == arm
                key = f"{arm}_{rep}"
                row["targets"][key] = dict(sha256=digest(path), seed=int(rec["seed"]))
                target = (rec["f2"].astype(np.float64), rec["fhF"].astype(np.float64))
                row["gamma"][key] = {name: P.gamma((pr["f2"], pr["fhF"]), target) for name, pr in predictors.items()}
                row["strata"][key] = strata((both["f2"], both["fhF"]), target, (h0["f2"], h0["fhF"]), (h1["f2"], h1["fhF"]), nb)
        result["panels"][str(panel)] = row
    save(root/kind/"own.json", result)
    g = [v["pooled"]["own"]["common_gamma"] for r in result["panels"].values() for v in r["gamma"].values()]
    print("OWN", kind, result["label"], "gamma* range", round(min(g), 4), round(max(g), 4), flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("prior", type=Path)
    ap.add_argument("scene", choices=("bmw", "lr3"))
    a = ap.parse_args()
    run(a.root, a.prior, a.scene)
