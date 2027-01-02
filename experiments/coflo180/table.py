"""table.py OUT.json [SCENE..]: worklog 180 (A7): from held_<scene>.npz (held.py) and light_<scene>.npz (light.py): the error of the generator on the held records by how often a patch was compared in the
training, by what it is, and inside strata of equal class and flux (the stated rule: results/coflo180/PROTOCOL_BEFORE_NUMBERS.md). Host only.

Error of a set of patches: sqrt(sum (x - A)(x - B) / sum A B) over its patches, the colours and the 8 held records (free of the targets' noise, as train.py's check); its spread: the standard error of the 8
per-record values. Noise of a set: sqrt(sum (A - B)^2 / 4 / sum A B): what the mean of the two halves is off the truth by."""
import json, sys
import numpy as np
O = "C:/Projects/ReST-GI/results/coflo180/"; out, scenes = sys.argv[1], sys.argv[2:] or ["original", "pillars", "floor"]
res = {}


def err(x, a, b, on):
    """(pooled error, standard error over the records, noise) of the patches ``on``."""
    if not on.any(): return None
    num, den = ((x - a) * (x - b))[:, on].sum((1, 2)), (a * b)[:, on].sum((1, 2))
    per = np.sign(num) * np.sqrt(np.abs(num) / den); pooled = np.sign(num.sum()) * np.sqrt(abs(num.sum()) / den.sum())
    return float(pooled), float(per.std(ddof=1) / np.sqrt(len(per))), float(np.sqrt(((a - b) ** 2)[:, on].sum() / 4 / den.sum()))


def row(x, a, b, on, light, f, **more):
    e = err(x, a, b, on)
    return dict(more, patches=int(on.sum()), light_share=float(light[on].sum() / light.sum()), compared=float(f[on].mean()) if on.any() else None, error=e and e[0], spread=e and e[1], noise=e and e[2])


for s in scenes:
    h, l = np.load(O + f"held_{s}.npz"), np.load(O + f"light_{s}.npz")
    x, a, b = h["x"], h["a"], h["b"]; f, mean, cv = l["bright"], l["mean"], l["spread"] / np.maximum(l["mean"], 1e-300)
    border, moves, pillar, chain, flat = (h[k].astype(bool) for k in ("border", "moves", "pillar", "chain", "flat"))
    target = ((a + b) / 2).sum(2).mean(0)                               # [P]: the held records' mean flux
    classes = {"ship, read by the camera": moves & ~border & ~chain, "ship, chain surfaces": moves & ~border & chain, "ground and backdrop": ~moves & ~pillar & ~border, "pillars": pillar & ~border, "canopy boundary": border}
    kind = np.select(list(classes.values()), list(range(len(classes))), -1)
    inside = ~border                                                    # (the boundary holds E, the others S E: two quantities; the tables below are of the surfaces)
    R = dict(patches=int(len(f)), bright_set_mean=float(l["sizes"].mean()), always=int((f == 1).sum()), never=int((f == 0).sum()), all=row(x, a, b, inside, mean, f))
    R["by_class"] = [row(x, a, b, on, mean, f, name=n) for n, on in classes.items() if on.any()]
    fb = [("never (f = 0)", f == 0), ("seldom (0 < f < 0.5)", (f > 0) & (f < .5)), ("often (0.5 <= f < 1)", (f >= .5) & (f < 1)), ("always (f = 1)", f == 1)]
    R["by_compared"] = [row(x, a, b, on & inside, mean, f, name=n) for n, on in fb]
    q = np.quantile(mean[inside], [.25, .5, .75]); quart = np.digitize(mean, q)
    R["by_flux_quartile"] = [row(x, a, b, (quart == k) & inside, mean, f, name=f"quartile {k + 1} of the mean flux") for k in range(4)]
    c = np.quantile(cv[inside], [.25, .5, .75]); cq = np.digitize(cv, c)
    R["by_spread_over_placements"] = [row(x, a, b, (cq == k) & inside, mean, f, name=f"quartile {k + 1} of spread / mean over placements") for k in range(4)]
    R["by_state"] = [row(x, a, b, on & inside, mean, f, name=n) for n, on in (("flat (flux alone)", flat), ("holds directions or is full", ~flat))]
    # the stated rule: strata of equal class and flux quartile that hold both always-compared and seldom-compared patches
    strata, per_record = [], []
    for k, n in enumerate(classes):
        if n == "canopy boundary": continue
        for g in range(4):
            on = (kind == k) & (quart == g); hi, lo = on & (f == 1), on & (f < .5)
            if hi.sum() < 8 or lo.sum() < 8: continue
            eh, el = err(x, a, b, hi), err(x, a, b, lo)
            d = []
            for i in range(len(x)):                                    # the difference record by record, for its spread
                one = lambda m: float(np.sign(v := ((x[i] - a[i]) * (x[i] - b[i]))[m].sum()) * np.sqrt(abs(v) / (a[i] * b[i])[m].sum()))
                d.append(one(lo) - one(hi))
            se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
            strata.append(dict(surface=n, quartile=g + 1, always=int(hi.sum()), seldom=int(lo.sum()), error_always=eh[0], error_seldom=el[0], difference=el[0] - eh[0], spread=se, noise_always=eh[2], noise_seldom=el[2],
                               flux_always=float(mean[hi].mean()), flux_seldom=float(mean[lo].mean())))
    higher = sum(1 for t in strata if t["difference"] > t["spread"]); lower = sum(1 for t in strata if t["difference"] < -t["spread"])
    R["strata"], R["rule"] = strata, dict(strata=len(strata), seldom_higher_beyond_spread=higher, seldom_lower_beyond_spread=lower,
                                          verdict="no stratum holds both kinds" if not strata else "supported" if higher > .75 * len(strata) else "not supported" if higher < .5 * len(strata) else "not decided")
    # beside the rule: the patch's own error against what it is, all at once (patches of the surfaces with light; error per patch over the 8 records, floored)
    num, den = ((x - a) * (x - b)).sum((0, 2)), (a * b).sum((0, 2)); ok = inside & (den > 0) & (target > 1e-6 * target.max())
    y = np.log10(np.sqrt(np.maximum(num[ok], 0) / den[ok]) + 1e-4)
    noise = np.log10(np.sqrt(((a - b) ** 2).sum((0, 2))[ok] / 4 / den[ok]) + 1e-6)
    cols = dict(compared=f[ok], log_flux=np.log10(mean[ok] + 1e-300), log_noise=noise, spread_over_placements=np.minimum(cv[ok], 5.), holds_directions=(~flat[ok]).astype(float),
                **{"is " + n: (kind[ok] == k).astype(float) for k, n in enumerate(classes) if n not in ("canopy boundary", "ground and backdrop") and (kind[ok] == k).any()})
    M = np.stack([(v - v.mean()) / (v.std() + 1e-12) for v in cols.values()], 1); M1 = np.concatenate((M, np.ones((len(M), 1))), 1)
    beta = np.linalg.lstsq(M1, y, rcond=None)[0]; fit = M1 @ beta
    R["regression"] = dict(patches=int(ok.sum()), r2=float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()), standardised={k: float(v) for k, v in zip(cols, beta)},
                           alone={k: float(np.corrcoef(v, y)[0, 1]) for k, v in cols.items()})
    res[s] = R
    pc = lambda v, w=6: "-".rjust(w) if v is None else f"{100 * v:{w}.2f}"

    def pr(t):
        seen = "-" if t["compared"] is None else f"{t['compared']:.3f}"
        return f"{t['name'][:44]:44s} {t['patches']:6d}  light {100 * t['light_share']:6.2f} %  compared {seen}  error {pc(t['error'])} %  +- {pc(t['spread'], 5)}  noise {pc(t['noise'], 5)} %"
    print(f"\n===== {s}: {R['patches']} patches; the bright set holds {R['bright_set_mean']:.0f} in the mean; always {R['always']}, never {R['never']}")
    print(pr(dict(R["all"], name="all surfaces")))
    for key in ("by_class", "by_compared", "by_flux_quartile", "by_spread_over_placements", "by_state"):
        print("--", key)
        for t in R[key]: print(pr(t))
    print("-- strata of equal class and flux quartile with both kinds (error of seldom - always, its spread over the records)")
    for t in strata: print(f"{t['surface'][:26]:26s} q{t['quartile']}  always {t['always']:5d} ({100 * t['error_always']:6.2f} %, noise {100 * t['noise_always']:5.2f})  seldom {t['seldom']:5d} ({100 * t['error_seldom']:6.2f} %, noise {100 * t['noise_seldom']:5.2f})  difference {100 * t['difference']:+6.2f} +- {100 * t['spread']:5.2f}")
    print("rule:", R["rule"]); print("regression:", {k: round(v, 3) for k, v in R["regression"]["standardised"].items()}, "r2", round(R["regression"]["r2"], 3), "| alone:", {k: round(v, 3) for k, v in R["regression"]["alone"].items()})
json.dump(res, open(out, "w"), indent=1)
