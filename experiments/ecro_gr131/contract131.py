"""WL131 contracts C4 (one measure, unbiased) and C5 (source independence, linearity) on a B1-Q case.

C4a  analytic measure: for every arm, E[ sum of the weights of the arm's rays in (receiver p, bin b) ] must equal
     the exact integral of cos over the bin, dphi (z_hi^2 - z_lo^2) / 2. S independent seeds; per-cell z scores (seed SE),
     pooled signed relative error with its SE. Field independent; no tracing except the R4 pilot.
C4b  scene expectation: mean over S seeds of the arm's E1 (diffuse and physical WL129 fields) against the dense E1 (both
     halves pooled); pooled signed relative error, its SE (seed SE and dense half-split variance), per-receiver z.
C5   the arms' rays are generated from geometry and pilot hit identities / distances only (no field argument exists in
     gr131.stratified_rays / r4_plan); checked numerically: rays bitwise identical when the field tables differ, and
     E1(f1 + f2) = E1(f1) + E1(f2).
python contract131.py CASE OUT_DIR --seeds S... [--n-eval 256 --budgets 512 256 128 --kappa-dense 512]
"""
import envb1_131 as EB  # noqa: F401  (must be first)
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import gr131 as G
import eval_b1_131 as V


def exact_bin_integral():
    out = np.zeros(G.NB)
    for b in range(G.NB):
        iz = b // G.NPHI
        zl, zh = iz / G.NZ, (iz + 1) / G.NZ
        out[b] = (2 * math.pi / G.NPHI) * (zh * zh - zl * zl) / 2
    return out


def wsum(R, r):
    w = r["w"] if r.get("w") is not None else V.native_w(r, r.get("kappa", 8))
    slot = np.searchsorted(R, r["pid"]) * G.NB + r["b"]
    return np.bincount(slot, weights=w, minlength=len(R) * G.NB).reshape(len(R), G.NB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n-eval", type=int, default=256); ap.add_argument("--budgets", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--kappa-dense", type=int, default=512); ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--tmax", type=int, default=64)
    ap.add_argument("--table-seed", type=int, default=131450); ap.add_argument("--dense-seed", type=int, default=131750)
    ap.add_argument("--eval-seed", type=int, default=131550)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    js = a.out / f"contract_{a.case}.json"
    if js.exists():
        print("exists", js); return
    ci = V.CASE_INDEX[a.case]
    case = V.B1Case(a.case, a.cap, a.n_eval, a.eval_seed)
    R, N = case.recv, case.N
    res = dict(case=a.case, env=EB.device(), args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
               n_eval=len(R), S=len(a.seeds))
    tabs = case.tables(512, a.table_seed + 1000 * ci)
    fields = ("diffuse", "physical")
    dense = V.DenseB1(case, R, a.kappa_dense, a.dense_seed + 1000 * ci)
    Dh = {f: dense.keyed(tabs[f], N)[2] for f in fields}
    recs, fp = case.discover(R)
    exact = exact_bin_integral()
    W, E = {}, {f: {} for f in fields}
    lin = []
    t0 = time.perf_counter()
    for s in a.seeds:
        arms = {}
        for K in a.budgets:
            kap = K // G.NB
            for kind in ("SA", "A"):
                arms[f"R1_{kind}_{K}"] = V.arm_rcontrol(N, R, kind, s + 7 * K, kap)
            arms[f"R3_{K}"], _ = V.arm_r3(R, recs, fp, s, case.dev, K)
            arms[f"R4_{K}"], _, _ = V.arm_r4(case, R, recs, fp, s, K, a.tmax)
        for name, r in arms.items():
            W.setdefault(name, []).append(wsum(R, r))
            tr = case.trace(r)
            e = {}
            for f in fields:
                e[f], _, _ = V.e1_and_keys(R, r, tr, tabs[f], N)
                E[f].setdefault(name, []).append(e[f])
            if name.startswith("R4_512") and len(lin) < 4:
                e12, _, _ = V.e1_and_keys(R, r, tr, tabs["diffuse"] + tabs["physical"], N)
                lin.append(float(np.abs(e12 - e["diffuse"] - e["physical"]).max() / max(np.abs(e12).max(), 1e-30)))
        print("seed", s, round(time.perf_counter() - t0, 1), flush=True)
    # C5 source independence: regenerate the R4 rays of the first seed after replacing the tables (no field input exists)
    r_a, _, _ = V.arm_r4(case, R, recs, fp, a.seeds[0], 512, a.tmax)
    saved = {f: tabs[f].copy() for f in fields}
    for f in fields:
        tabs[f][:] = np.random.default_rng(7).random(tabs[f].shape)
    r_b, _, _ = V.arm_r4(case, R, recs, fp, a.seeds[0], 512, a.tmax)
    tabs.update(saved)
    res["C5"] = dict(rays_identical_under_field_change=bool(all(np.array_equal(r_a[k], r_b[k]) for k in ("pid", "b", "u0", "u1", "u2", "u3", "w"))),
                     linearity_max_rel=max(lin) if lin else None)
    # C4a
    S = len(a.seeds)
    c4a = {}
    cells = len(R) * G.NB
    for name, ws in W.items():
        x = np.stack(ws)                                    # [S, n, NB]
        m, sd = x.mean(0), x.std(0, ddof=1)
        se = sd / math.sqrt(S)
        ex = np.broadcast_to(exact, m.shape)
        z = np.where(se > 0, (m - ex) / np.maximum(se, 1e-300), np.where(np.abs(m - ex) <= 1e-12 * ex, 0.0, np.inf))
        tot = x.sum((1, 2))
        c4a[name] = dict(pooled_rel=float((m.sum() - ex.sum()) / ex.sum()), pooled_z=float((tot.mean() - ex.sum()) / (tot.std(ddof=1) / math.sqrt(S) + 1e-300)),
                         max_abs_z=float(np.abs(z).max()), frac_abs_z_gt4=float((np.abs(z) > 4).mean()), cells=cells,
                         deterministic_cells=int((se == 0).sum()), max_abs_rel=float(np.abs((m - ex) / ex).max()),
                         rel_at_max_z=float(((m - ex) / ex).ravel()[np.argmax(np.abs(z))]),
                         se_rel_at_max_z=float((se / ex).ravel()[np.argmax(np.abs(z))]),
                         cells_fail_z5_and_rel1e5=int(((np.abs(z) > 5) & (np.abs((m - ex) / ex) > 1e-5)).sum()),
                         ks_t_p=float(stats.kstest(z[np.isfinite(z)].ravel(), stats.t(df=S - 1).cdf).pvalue),
                         expected_cells_abs_t_gt5=float(cells * 2 * stats.t(df=S - 1).sf(5.0)),
                         cells_abs_t_gt5=int((np.abs(z) > 5).sum()))
    res["C4a"] = c4a
    # C4b
    c4b = {}
    for f in fields:
        D = 0.5 * (Dh[f][0] + Dh[f][1])
        varD = (0.5 * (Dh[f][0] - Dh[f][1])) ** 2             # variance of the half mean, one-sample estimate per cell
        sD = D.sum()
        out = {}
        for name, es in E[f].items():
            x = np.stack(es)                                 # [S, n, NB, 3]
            m = x.mean(0)
            per_seed_tot = x.sum((1, 2, 3))
            se_seed = per_seed_tot.std(ddof=1) / math.sqrt(S)
            se_dense = math.sqrt(varD.sum())
            pr = (m - D).sum((1, 2))
            pr_se = np.sqrt((x.sum((2, 3)).std(0, ddof=1) / math.sqrt(S)) ** 2 + varD.sum((1, 2)))
            zr = np.where(pr_se > 0, pr / np.maximum(pr_se, 1e-300), 0.0)
            out[name] = dict(pooled_rel=float((m.sum() - sD) / sD), pooled_se_rel=float(math.hypot(se_seed, se_dense) / sD),
                             pooled_z=float((m.sum() - sD) / max(math.hypot(se_seed, se_dense), 1e-300)),
                             receiver_max_abs_z=float(np.abs(zr).max()), receiver_frac_abs_z_gt3=float((np.abs(zr) > 3).mean()),
                             expectation_l1=float(np.abs(m - D).sum() / sD))
        c4b[f] = dict(arms=out, dense_precision=float(np.abs(Dh[f][0] - Dh[f][1]).sum() / max(np.abs(Dh[f][1]).sum(), 1e-30)))
    res["C4b"] = c4b
    res["seconds"] = time.perf_counter() - t0
    js.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"C5": res["C5"], "C4a": {k: (round(v["pooled_rel"], 6), round(v["pooled_z"], 2), round(v["max_abs_z"], 2)) for k, v in c4a.items()},
                      "C4b": {f: {k: (round(v["pooled_rel"], 5), round(v["pooled_z"], 2), round(v["receiver_max_abs_z"], 2)) for k, v in c4b[f]["arms"].items()} for f in fields}}), flush=True)


if __name__ == "__main__":
    main()
