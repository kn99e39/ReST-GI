"""WL129 post hoc attribution of the A1 C1 GPU/CPU lookup disagreements (descriptive; does not change any contract result).

Reruns the frozen contracts check (stageA129.gpu_lookup_check, same seed 129032, same 2^20 rays) and, for every disagreeing hit:
the smallest |a.x - b| (spatial node) or |a.n - b| (normal node) along the float64 CPU path, the CPU lookup repeated in float32
arithmetic (the GPU's precision), and whether the two patches are both leaves that contain the hit triangle.

  python diagC1_129.py OUT.json CASE [CASE ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import ctx129 as X
import moduleE129 as ME

mi, dr = X.mi, X.dr
P = X.P


def path_margin(a1, oid, tg, x, prec):
    node = int(a1.ROOT[oid]); nrm = a1.fn_all[tg].astype(prec); x = x.astype(prec)
    m = np.inf
    while a1.NODE_TYPE[node] > 0:
        A = a1.NODE_A[node].astype(prec); b = prec(a1.NODE_B[node])
        v = (x @ A) if a1.NODE_TYPE[node] == 1 else (nrm @ A)
        if a1.NODE_TYPE[node] == 1:
            m = min(m, float(abs(np.float64(v) - np.float64(b))))
        node = int(a1.NODE_R[node] if v >= b else a1.NODE_L[node])
    return m, int(a1.NODE_G[node])


def run(case, root):
    sc, objs, b1, a1 = ME.load_case(case, root)
    ctx = X.Ctx129(sc, objs, a1, 'A1')
    n, seed = 1 << 20, 129032
    rng = mi.PCG32(size=n, initstate=mi.UInt64(seed), initseq=mi.UInt64(0))
    pid = P.U(np.random.default_rng(seed).integers(0, ctx.N, n).astype(np.uint32))
    p, nn, _ = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
    d = mi.Frame3f(nn).to_world(mi.warp.square_to_cosine_hemisphere(mi.Point2f(rng.next_float32(), rng.next_float32())))
    si = ctx.scene.ray_intersect(mi.Ray3f(p + nn * 1e-4, d))
    sid = ctx.shape_id(si)
    gp, front = ctx.patch_of(si, sid, -d)
    x = ctx.to_object(sid, si.p)
    vals = [si.is_valid(), sid, si.prim_index, x.x, x.y, x.z, front, gp]
    dr.eval(vals); dr.sync_thread()
    v = [np.asarray(a) for a in vals]
    ok = v[0].astype(bool)
    oid = v[1][ok].astype(np.int64); tri = v[2][ok].astype(np.int64)
    xo = np.stack([v[3][ok], v[4][ok], v[5][ok]], 1).astype(np.float64)
    fr = v[6][ok].astype(bool)
    cpu = a1.lookup_np(objs, oid, tri, xo, fr)
    gpu = v[7][ok].astype(np.int64)
    bad = np.nonzero(cpu != gpu)[0]
    off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
    rows = []
    for i in bad:
        tg = int(off[oid[i]] + tri[i])
        m64, g64 = path_margin(a1, int(oid[i]), tg, xo[i], np.float64)
        m32, g32 = path_margin(a1, int(oid[i]), tg, xo[i], np.float32)
        side = 0 if fr[i] else 1
        rows.append(dict(object=objs[oid[i]].sid, triangle_split=bool(a1.TRI_GROUP[tg] < 0), cpu_pid=int(cpu[i]), gpu_pid=int(gpu[i]),
                         min_spatial_margin_m_float64_path=m64,
                         float32_cpu_pid=int(a1.tab.G2P[g32, side]) if g32 >= 0 else -1,
                         float32_cpu_equals_gpu=bool(g32 >= 0 and int(a1.tab.G2P[g32, side]) == int(gpu[i]))))
    return {'case': case, 'rays': n, 'hits': int(ok.sum()), 'disagree': int(len(bad)), 'rows': rows}


if __name__ == '__main__':
    out = Path(sys.argv[1])
    root = Path.home() / 'rest_apf129' / 'results'
    rep = [run(c, root) for c in sys.argv[2:]]
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
