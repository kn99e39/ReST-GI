"""WL131 C2 / C6 check on one B1-Q case (run as a development smoke before the freeze and as the primary C2 / C6 stage in the
chain; the allocation smoke at the end is descriptive): relation_q with the native offsets vs CtxQ.state_rays_q (record
equality), R-Control offset copy vs eval129, B1-Q proxies / hierarchy / discovery statistics and completeness against every
native relation hit of every patch. python devb1_131.py OUT.json CASE [cap]"""
import envb1_131 as EB  # noqa: F401  (must be first)
import json
import math
import sys
import time

import numpy as np

import adapt131 as AD
import gr131 as G


def main():
    out, case = sys.argv[1], sys.argv[2]
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    res = dict(env=EB.device(), case=case, cap=cap)
    t0 = time.perf_counter(); st = EB.build(case); res["t_build"] = time.perf_counter() - t0
    ctx = st["ctx"]; N = int(ctx.N); res["N"] = N
    # R-Control copy
    res["control_offsets_copy_equal"] = bool(all(np.array_equal(AD.control_offsets(k, 7, 12345, kap), EB.E9.control_offsets(k, 7, 12345, kap))
                                                 for k in ("SA", "A", "iid") for kap in (8, 4, 2)))
    # native relation via relation_q vs state_rays_q
    t0 = time.perf_counter(); hq, bq, segq, fq = ctx.state_rays_q(); res["t_state_rays_q"] = time.perf_counter() - t0
    u = ctx.u_state_np[:, 0]
    k = np.arange(512)
    pid = np.repeat(np.arange(N), 512); bb = np.tile(k // 8, N)
    t0 = time.perf_counter()
    h, hb, z, tt, fl = AD.relation_q(ctx, pid, bb, np.tile(u[0], N), np.tile(u[1], N), np.tile(u[2], N), np.tile(u[3], N))
    res["t_relation_q"] = time.perf_counter() - t0
    hq = hq.astype(np.int32)
    res["relation_q_vs_state_rays_q"] = dict(hit_equal=int((h == hq).sum()), n=int(len(h)),
                                             bin_equal_on_hits=int(((hb == bq) | (hq < 0)).sum()), flags_equal=int((fl == fq).sum()))
    # proxies, hierarchy, discovery
    import torch
    dev = "cuda"
    t0 = time.perf_counter()
    px = AD.proxiesB1(ctx, st["tab"])
    H = G.Hierarchy(px.obj, np.asarray(st["tab"].PC, np.float64))
    nodes = H.refit(px)
    res["t_hierarchy"] = time.perf_counter() - t0; res["nodes"] = H.M
    t0 = time.perf_counter()
    recs = G.discover(px, H, nodes, np.arange(N), cap, dev)
    recs["kleaf"] = H.KLEAF[recs["node"].cpu().numpy()]
    fp = G.footprints(px, nodes, recs, dev)
    torch.cuda.synchronize()
    res["discovery"] = dict(recs["stats"], seconds=time.perf_counter() - t0, pairs_all=N * N,
                            peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    zz = np.tile((k // 8 // G.NPHI + u[2].astype(np.float64)) / G.NZ, N)
    ph = np.tile((k // 8 % G.NPHI + u[3].astype(np.float64)) * G.TWO_PI / G.NPHI - math.pi, N)
    ok, sub = G.covered(H, recs, fp, pid, hq, zz, ph, dev)
    res["completeness_native"] = dict(hit_rays=int((hq >= 0).sum()), uncovered=int((~ok).sum()), uncovered_subtree=int((~sub).sum()))
    if (~ok).any():
        bad = np.flatnonzero(~ok)[:20]
        res["uncovered_examples"] = [dict(p=int(pid[i]), hit=int(hq[i]), z=float(zz[i]), subtree=bool(sub[i])) for i in bad]
    # allocation smoke
    c = G.bin_weights(fp, recs, N, dev).cpu().numpy()
    counts = G.apportion(512, c)
    res["alloc"] = dict(min=int(counts.min()), max=int(counts.max()), mean_max=float(counts.max(1).mean()),
                        uniform_receivers=int((counts == 8).all(1).sum()))
    print(json.dumps(res, indent=1))
    open(out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
