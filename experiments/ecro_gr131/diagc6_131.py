"""WL131 post-hoc diagnostic (after the frozen C6 completeness gate stopped the primary chain; read-only, no evidence for any
hypothesis): attribute every native hit ray of one B1-Q case that no discovery record covers.

For each uncovered ray: the hit leaf's root path for its receiver, the first node rejected and by which cull (receiver plane /
sender facing cone) with its margin; the ray's B1-Q flags (bit0 coincident, bit1 canonical differs, bit2 residual, bit3 tie),
the historical hit, the front-side flags of the historical and canonical hits, the direction against the hit patch normal,
the hit distance and the receiver origin height over the receiver plane. Also: how many native hits overall are back-side
or canonical-reassigned, and how many of those are covered.
python diagc6_131.py OUT.json CASE [cap]"""
import envb1_131 as EB  # noqa: F401  (must be first)
import json
import math
import sys

import numpy as np
import torch

import adapt131 as AD
import gr131 as G


def main():
    out, case = sys.argv[1], sys.argv[2]
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    st = EB.build(case); ctx = st["ctx"]; N = int(ctx.N)
    u = ctx.u_state_np[:, 0]
    k = np.arange(512)
    pid = np.repeat(np.arange(N), 512); bb = np.tile(k // 8, N)
    h, hb, z, tt, fl, seg, hs = AD.relation_q(ctx, pid, bb, np.tile(u[0], N), np.tile(u[1], N), np.tile(u[2], N), np.tile(u[3], N),
                                              seg=True, hist=True)
    px = AD.proxiesB1(ctx, st["tab"])
    H = G.Hierarchy(px.obj, np.asarray(st["tab"].PC, np.float64))
    nodes = H.refit(px)
    dev = "cuda"
    recs = G.discover(px, H, nodes, np.arange(N), cap, dev)
    fp = G.footprints(px, nodes, recs, dev)
    zz = np.tile((k // 8 // G.NPHI + u[2].astype(np.float64)) / G.NZ, N)
    ph = np.tile((k // 8 % G.NPHI + u[3].astype(np.float64)) * G.TWO_PI / G.NPHI - math.pi, N)
    hq = h.astype(np.int64)
    ok, sub = G.covered(H, recs, fp, pid, hq, zz, ph, dev)
    hit = hq >= 0
    fl = np.asarray(fl).astype(np.int64)
    front = np.asarray(hs["front"]).astype(np.int64); front_c = np.asarray(hs["front_c"]).astype(np.int64)
    hist_hit = np.asarray(hs["hist_hit"]).astype(np.int64)
    seg = np.asarray(seg, np.float64)
    w = seg[:, 3:] - seg[:, :3]; tl = np.linalg.norm(w, axis=1); w = w / np.maximum(tl, 1e-30)[:, None]
    canon = (fl & 2) > 0
    res = dict(case=case, N=N, cap=cap, hit_rays=int(hit.sum()), uncovered=int((~ok).sum()), uncovered_subtree=int((~sub).sum()),
               population=dict(flag_any=int((hit & (fl > 0)).sum()), coincident=int((hit & ((fl & 1) > 0)).sum()),
                               canon_differs=int((hit & canon).sum()), residual=int((hit & ((fl & 4) > 0)).sum()),
                               tie=int((hit & ((fl & 8) > 0)).sum()), back_hist=int((hit & (front == 0)).sum()),
                               hit_ne_hist=int((hit & (hq != hist_hit)).sum()),
                               uncovered_among_canon=int((~ok & canon).sum()), uncovered_among_hit_ne_hist=int((~ok & (hq != hist_hit)).sum()),
                               uncovered_among_back_hist=int((~ok & (front == 0)).sum())))
    # parent map
    par = np.full(H.M, -1, np.int64)
    for kk in range(H.M):
        if H.LEAF[kk] < 0:
            par[H.L[kk]] = kk; par[H.R[kk]] = kk
    leaf_of = np.full(int(H.LEAF.max()) + 1, -1, np.int64)
    leaf_of[H.LEAF[H.LEAF >= 0]] = np.flatnonzero(H.LEAF >= 0)
    lo, hi, c_s, r_s, a_s, b_s = (np.asarray(nodes[x]) for x in ("lo", "hi", "c", "r", "a", "beta"))
    rows = []
    for i in np.flatnonzero(~ok):
        p, q = int(pid[i]), int(hq[i])
        path = []
        n = leaf_of[q]
        while n >= 0:
            path.append(int(n)); n = par[n]
        path = path[::-1]
        first = None
        for depth, n in enumerate(path):
            nv = px.n[p]
            sup = float((np.where(nv > 0, hi[n], lo[n]) * nv).sum())
            ok_plane = sup > px.recv_min[p]
            d = px.c[p] - c_s[n]; dist = float(np.linalg.norm(d)); uu = d / max(dist, 1e-30)
            rad = px.r[p] + r_s[n]
            delta = math.asin(min(rad / max(dist, 1e-30), 1.0)) if dist > rad else math.pi
            ang = math.acos(float(np.clip((a_s[n] * uu).sum(), -1, 1)))
            margin = ang - b_s[n] - delta - math.pi / 2
            if not ok_plane or not (margin < 0):
                first = dict(depth=depth, path_len=len(path), node=int(n), leaf=bool(H.LEAF[n] >= 0),
                             cull="plane" if not ok_plane else "facing", plane_margin=sup - float(px.recv_min[p]), facing_margin=margin,
                             node_beta=float(b_s[n]), node_r=float(r_s[n]), dist=dist)
                break
        rows.append(dict(ray=int(i), recv=p, hit=q, hist_hit=int(hist_hit[i]), obj_recv=int(px.obj[p]), obj_hit=int(px.obj[q]),
                         flags=int(fl[i]), front_hist=int(front[i]), front_canon=int(front_c[i]), z=float(zz[i]), t=float(tl[i]),
                         dir_dot_hit_normal=float((w[i] * px.n[q]).sum()), dir_dot_recv_normal=float((w[i] * px.n[p]).sum()),
                         origin_height=float((seg[i, :3] * px.n[p]).sum() - px.recv_min[p]), subtree_covered=bool(sub[i]),
                         first_cull=first))
    res["rays"] = rows
    agg = {}
    for r in rows:
        key = (r["first_cull"]["cull"] if r["first_cull"] else "none(covered by subtree, footprint miss)",
               "canon" if r["flags"] & 2 else "plain", "back" if r["dir_dot_hit_normal"] > 0 else "front")
        agg[" / ".join(key)] = agg.get(" / ".join(key), 0) + 1
    res["summary"] = agg
    res["pairs"] = sorted({(r["recv"], r["hit"]) for r in rows})
    print(json.dumps(dict(summary=agg, population=res["population"], pairs=res["pairs"][:40]), indent=1))
    open(out, "w").write(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
