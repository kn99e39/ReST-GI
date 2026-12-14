"""WL131 development smoke on one WL126 fixture (NOT evidence): discovery statistics and completeness against the native rays
of every patch and the dense banks of the 16 receivers; one seed of R0 / R1 / R3 / R4 through the coverage decomposition.
python dev131_126.py OUT.json TAG [cap] [seed]"""
import env131  # noqa: F401
import json
import math
import sys
import time

import numpy as np
import torch

import couple126 as CP
import gr131 as G
import adapt131 as AD
import eval126_131 as EV


def main():
    out = sys.argv[1]; tag = sys.argv[2]
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 990001
    env131.configure()
    res = dict(env=env131.device(), tag=tag, cap=cap, seed=seed)
    fx = EV.Fixture(tag, cap)
    res["N"] = fx.ctx.N; res["nodes"] = fx.H.M; res["t_hierarchy"] = fx.t_hierarchy
    # discovery for every patch (economics / completeness) and the 16 receivers
    allp = np.arange(fx.ctx.N)
    recs_all, fp_all = fx.discover(allp)
    res["discovery_all"] = dict(recs_all["stats"], seconds=recs_all["seconds"],
                                pairs_all=int(fx.ctx.N) ** 2)
    hit, hb, _ = fx.ctx.state_rays()
    hit = np.asarray(hit).reshape(fx.ctx.N, -1)
    u = fx.ctx.u_state_np[:, 0]
    k = np.arange(512)
    z = (k // 8 // G.NPHI + u[2].astype(np.float64)) / G.NZ
    ph = (k // 8 % G.NPHI + u[3].astype(np.float64)) * G.TWO_PI / G.NPHI - math.pi
    pid = np.repeat(allp, 512)
    ok, sub = G.covered(fx.H, recs_all, fp_all, pid, hit.ravel(), np.tile(z, fx.ctx.N), np.tile(ph, fx.ctx.N), fx.dev)
    h = hit.ravel() >= 0
    res["completeness_native_all"] = dict(hit_rays=int(h.sum()), uncovered=int((~ok).sum()), uncovered_subtree=int((~sub).sum()))
    if (~ok).any():
        bad = np.flatnonzero(~ok)[:20]
        res["uncovered_examples"] = [dict(p=int(pid[i]), hit=int(hit.ravel()[i]), z=float(np.tile(z, fx.ctx.N)[i])) for i in bad]
    # 16 receivers
    recs, fp = fx.discover(fx.recv)
    res["discovery_recv"] = dict(recs["stats"], seconds=recs["seconds"])
    dense = EV.Dense(fx, [b["seed"] for b in fx.cmp["dense_geometry_banks"]])
    # dense completeness at the receivers (cohort hits only are stored in the banks)
    arms = {}
    stage_hit, _, _ = fx.ctx.state_rays()
    r0 = CP.native(fx.ctx, np.asarray(stage_hit), fx.patches, fx.recv, fx.stage)
    d0, N0 = EV.decompose(dense, r0, 8, fx)
    arms["R0_pinned"] = d0
    t0 = time.perf_counter()
    rn, _ = EV.order_by_receiver(fx, EV.arm_native(fx))
    ray, tr = EV.trace_arm(fx, rn, 131001)
    arms["R0_traced"], _ = EV.decompose(dense, ray, 8, fx)
    arms["R0_traced"]["seconds"] = time.perf_counter() - t0
    for kind in ("SA", "A"):
        r, _ = EV.order_by_receiver(fx, EV.arm_rcontrol(fx, kind, seed))
        ray, tr = EV.trace_arm(fx, r, 131002)
        arms[f"R1_{kind}"], _ = EV.decompose(dense, ray, 8, fx)
    t0 = time.perf_counter()
    r3, counts, c = EV.arm_r3(fx, recs, fp, seed)
    r3, per = EV.order_by_receiver(fx, r3)
    ray, tr = EV.trace_arm(fx, r3, 131003)
    arms["R3"], _ = EV.decompose(dense, ray, 8, fx)
    arms["R3"]["seconds"] = time.perf_counter() - t0
    arms["R3"]["counts_min_max"] = [int(counts.min()), int(counts.max())]
    t0 = time.perf_counter()
    r4, st4, tr1 = EV.arm_r4(fx, recs, fp, seed)
    r4, per = EV.order_by_receiver(fx, r4)
    ray, tr = EV.trace_arm(fx, r4, 131004)
    arms["R4"], _ = EV.decompose(dense, ray, 8, fx)
    arms["R4"].update(st4, seconds=time.perf_counter() - t0)
    # weight sanity: sum of weights per receiver vs projected solid angle pi
    arms["R4"]["weight_sum_over_pi"] = float(np.bincount(G._rows(fx.recv, r4["pid"]), weights=r4["w"]).mean() / math.pi)
    arms["R3"]["weight_sum_over_pi"] = float(np.bincount(G._rows(fx.recv, r3["pid"]), weights=r3["w"]).mean() / math.pi)
    res["arms"] = arms
    # dense precision (half split)
    nb = len(dense.banks)
    DA = dense.action(subset=list(range(0, nb, 2))); DB = dense.action(subset=list(range(1, nb, 2)))
    res["dense_precision_halves"] = float((DA - DB).abs().sum() / DB.abs().sum())
    print(json.dumps(res, indent=1))
    open(out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
