"""WL131 post-hoc diagnostic, part 2 (read-only): for the uncovered rays of diagc6_131 (OUT of part 1), the distance of the stored
segment end point to the AABB of the B1-Q addressed hit patch and of the historical hit patch, and the receiver / hit objects.
python diagc6b_131.py PART1.json OUT.json CASE"""
import envb1_131 as EB  # noqa: F401  (must be first)
import json
import sys

import numpy as np

import adapt131 as AD


def boxdist(e, lo, hi):
    return float(np.linalg.norm(np.maximum(0, np.maximum(lo - e, e - hi))))


def main():
    p1, out, case = sys.argv[1], sys.argv[2], sys.argv[3]
    P = json.load(open(p1))
    st = EB.build(case); ctx = st["ctx"]
    u = ctx.u_state_np[:, 0]
    rays = np.array([r["ray"] for r in P["rays"]], np.int64)
    pid, k = rays // 512, rays % 512
    h, hb, z, tt, fl, seg, hs = AD.relation_q(ctx, pid, k // 8, u[0][k], u[1][k], u[2][k], u[3][k], seg=True, hist=True)
    px = AD.proxiesB1(ctx, st["tab"])
    rows = []
    for j, r in enumerate(P["rays"]):
        e = np.asarray(seg[j, 3:], np.float64)
        q, hh = int(h[j]), int(hs["hist_hit"][j])
        rows.append(dict(ray=r["ray"], recv=int(pid[j]), hit=q, hist_hit=hh, same_as_part1=bool(q == r["hit"]),
                         end_to_hit_box=boxdist(e, px.lo[q], px.hi[q]), end_to_hist_box=boxdist(e, px.lo[hh], px.hi[hh]) if hh >= 0 else None,
                         end_to_recv_box=boxdist(e, px.lo[int(pid[j])], px.hi[int(pid[j])]), t=float(np.linalg.norm(seg[j, 3:] - seg[j, :3]))))
    d = np.array([x["end_to_hit_box"] for x in rows]); dh = np.array([x["end_to_hist_box"] for x in rows if x["end_to_hist_box"] is not None])
    res = dict(case=case, n=len(rows), end_to_hit_box=dict(min=float(d.min()), median=float(np.median(d)), max=float(d.max()),
                                                          over_1mm=int((d > 1e-3).sum())),
               end_to_hist_box=dict(min=float(dh.min()), median=float(np.median(dh)), max=float(dh.max()), over_1mm=int((dh > 1e-3).sum())),
               rays=rows)
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "rays"}, indent=1))
    open(out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
