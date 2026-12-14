"""WL131 common-domain physical coupling on the WL126 fixtures (N5, N7, E2_T0, E2_T1; WL86 grid, 16 receivers each).

Reference: the WL126 dense physical action (couple126.trace_bank, 128 Sobol rays per bin per receiver per bank) over the
stored WL126 banks plus prospectively seeded extra banks (seed 13170000 + 3001 i; the stored WL126 seeds are < 7.1e6), so
that every fixture has at least --dense-total banks (E2_T0 requalification: the stored 16 banks gave a dev half-split
precision of 0.145). Dense precision = half-split (even / odd banks) relative L1.
Arms (same measure; coupling126 action, couple126.moments with the arm's per-ray weights):
  R0 native (traced), R1 'SA' / 'A' (WL129 controls, kappa = K / 64), R3 (gr131), R4 (gr131.r4_plan), budgets K.
Per (arm, seed, K): missing share, within-key L1, total L1, signed, cancellation (eval126_131.decompose), and per (arm, K)
the seed-mean action's L1 against D (expectation error) and signed bias with its seed SE.
python run126_131.py TAG OUT_DIR --seeds S... [--budgets 512 256 128 --dense-total 64 --cap 1024 --tmax 64]
"""
import env131  # noqa: F401  (must be first)
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import coverage126 as CV
from couple126 import BANK, trace_bank, receiver_tensors, moments, tensor

import adapt131 as AD
import eval126_131 as EV
import gr131 as G

DENSE_BASE, DENSE_STEP = 13170000, 3001
RESP_BASE = 15000000


class LeanDense:
    """Dense banks kept as (code, q, bn, ww, value); moments recomputed per bank on demand (memory O(banks x rays))."""

    def __init__(self, fx, seeds):
        self.fx, self.seeds = fx, list(seeds)
        self.banks = []
        for s in self.seeds:
            ray = trace_bank(fx.ctx, fx.recv, fx.patches, fx.cfg, fx.sss, s, 128)
            self.banks.append(dict(code=CV.pair_codes(ray, fx.patches, len(fx.recv)), q=ray["q"], bn=ray["bn"], ww=ray["ww"],
                                   value=np.ascontiguousarray(np.asarray(ray["ref"]).mean(0), np.float32)))
        self._D = None

    def _bank_action(self, bk, keys):
        ray = dict(q=bk["q"], bn=bk["bn"], ww=bk["ww"])
        _, p, _, w = receiver_tensors(ray, len(self.fx.recv), BANK)
        v = tensor(bk["value"]).reshape(len(self.fx.recv), -1, 3)
        if keys is not None:
            v = v * tensor(np.isin(bk["code"], keys)).reshape(len(self.fx.recv), -1, 1)
        return moments(v, p, w)

    def action(self, keys=None, subset=None):
        idx = range(len(self.banks)) if subset is None else subset
        if keys is None and subset is None and self._D is not None:
            return self._D
        tot = 0
        for k in idx:
            tot = tot + self._bank_action(self.banks[k], keys)
        out = tot * self.fx.rgb[:, None, :] / (math.pi * len(idx))
        if keys is None and subset is None:
            self._D = out
        return out


def decompose(dense, ray, per, fx):
    code = CV.pair_codes(ray, fx.patches, len(fx.recv))
    have = np.unique(code[code >= 0])
    N = EV.action_of(fx, ray, per)
    D = dense.action()
    A = dense.action(keys=have)
    s = D.sum().clamp_min(1e-20)
    missed, within, final = D - A, N - A, N - D
    return dict(missing_share=float(missed.sum() / s), within_l1=float(within.abs().sum() / s),
                total_l1=float(final.abs().sum() / s), signed=float(final.sum() / s),
                missing_abs=float(missed.abs().sum() / s), keys=int(len(have)),
                cancellation=float((missed.abs().sum() + within.abs().sum() - final.abs().sum()) / s)), N


def rcontrol(fx, kind, seed, kappa):
    off = AD.control_offsets(kind, fx.ctx.N, seed, kappa)[:, fx.recv]
    n = len(fx.recv); k = np.arange(G.NB * kappa)
    return dict(pid=np.repeat(fx.recv, len(k)), b=np.tile(k // kappa, n), u0=off[0].ravel(), u1=off[1].ravel(),
                u2=off[2].ravel(), u3=off[3].ravel(), w=None, kappa=kappa)


def trace_arm(fx, r, seed_resp):
    tr = AD.trace86(fx.ctx, r["pid"], r["b"], r["u0"], r["u1"], r["u2"], r["u3"], fx.patches, fx.cfg, fx.sss, 128, seed_resp)
    kap = r.get("kappa", 8)
    w = r["w"] if r["w"] is not None else (r["b"] // G.NPHI + r["u2"].astype(np.float64)) / G.NZ * G.DOMEGA / kap
    return dict(q=tr["q"], bn=tr["bn"], ww=np.asarray(w, np.float32), src=tr["src"], sq=tr["sq"], sb=tr["sb"], ref=tr["ref"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--dense-total", type=int, default=64)
    ap.add_argument("--cap", type=int, default=1024); ap.add_argument("--tmax", type=int, default=64)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    js = a.out / f"wl126_{a.tag}.json"
    if js.exists():
        print("exists", js); return
    t_all = time.perf_counter()
    canon = None
    if a.tag == "E2_T1":                                    # canonical hierarchy topology from the T0 layout
        from couple126 import make
        canon = make("E2_T0")[0].G
    fx = EV.Fixture(a.tag, a.cap, canon_geom=canon)
    res = dict(tag=a.tag, env=env131.device(), args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
               receivers=[int(x) for x in fx.recv], sources=int(len(fx.patches)), nodes=int(fx.H.M))
    stored = [b["seed"] for b in fx.cmp["dense_geometry_banks"]]
    extra = [DENSE_BASE + DENSE_STEP * i for i in range(max(0, a.dense_total - len(stored)))]
    assert not set(stored) & set(extra) and max(stored) + 16 * 173 < DENSE_BASE
    t0 = time.perf_counter()
    dense = LeanDense(fx, stored + extra)
    nb = len(dense.banks)
    D = dense.action()
    DA = dense.action(subset=list(range(0, nb, 2))); DB = dense.action(subset=list(range(1, nb, 2)))
    DS = dense.action(subset=list(range(len(stored))))
    res["dense"] = dict(banks=nb, stored=len(stored), extra=len(extra), seconds=time.perf_counter() - t0,
                        precision_half_split=float((DA - DB).abs().sum() / DB.abs().sum()),
                        precision_pooled_est=float((DA - DB).abs().sum() / DB.abs().sum() / 2),
                        stored_only_vs_all_l1=float((DS - D).abs().sum() / D.abs().sum()))
    print("dense", json.dumps(res["dense"]), flush=True)
    recs, fp = fx.discover(fx.recv)
    c = G.bin_weights(fp, recs, len(fx.recv), fx.dev).cpu().numpy()
    res["discovery"] = dict(recs["stats"], seconds=recs["seconds"])
    arms, Ns = {}, {}
    k_resp = [0]

    def run(name, r, K, base, extra_=None):
        k_resp[0] += 1
        t0 = time.perf_counter()
        r, per = EV.order_by_receiver(fx, r)
        assert per == K
        ray = trace_arm(fx, r, RESP_BASE + 7919 * k_resp[0])
        d, N = decompose(dense, ray, K // G.NB, fx)
        d.update(extra_ or {}, seconds=time.perf_counter() - t0, response_seed=RESP_BASE + 7919 * k_resp[0])
        arms[name] = d
        Ns.setdefault(base, []).append(N)

    run("R0", EV.arm_native(fx), 512, "R0")

    def trace_p1(p):
        return AD.trace86(fx.ctx, p["pid"], p["b"], p["u0"], p["u1"], p["u2"], p["u3"], fx.patches, fx.cfg, fx.sss, 0, 0,
                          response=False)

    for s in a.seeds:
        for K in a.budgets:
            for kind in ("SA", "A"):
                run(f"R1_{kind}_{K}_s{s}", rcontrol(fx, kind, s + 7 * K, K // G.NB), K, f"R1_{kind}_{K}")
            r3 = G.stratified_rays(G.apportion(K, c), fx.recv, s, 3)
            run(f"R3_{K}_s{s}", dict(r3), K, f"R3_{K}")
            t0 = time.perf_counter()
            r4, st4, _ = G.r4_plan(fx.recv, recs, fp, fx.H, s, K, a.tmax, trace_p1, fx.dev)
            run(f"R4_{K}_s{s}", r4, K, f"R4_{K}", dict(st4, plan_seconds=time.perf_counter() - t0))
        print("seed", s, round(time.perf_counter() - t_all, 1), flush=True)
    s_ = D.sum().clamp_min(1e-20)
    exp = {}
    for base, L in Ns.items():
        X = torch.stack(L)
        m = X.mean(0)
        tot = (X - D).sum(dim=tuple(range(1, X.dim()))) / s_
        exp[base] = dict(n=len(L), mean_l1=float((m - D).abs().sum() / s_), mean_signed=float(tot.mean()),
                         signed_se=float(tot.std() / math.sqrt(len(L))) if len(L) > 1 else None)
    res["arms"], res["expectation"] = arms, exp
    res["seconds"] = time.perf_counter() - t_all
    js.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: round(v["total_l1"], 4) for k, v in arms.items()}), flush=True)


if __name__ == "__main__":
    main()
