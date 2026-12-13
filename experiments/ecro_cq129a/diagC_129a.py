"""WL129A coincident-surface census at T0 (pre-freeze, CPU): python diagC_129a.py OUT.json CASE [CASE ...]"""
import sys
import time

import numpy as np

import coincide129a as CO
import cq129a as Q
import carrier129 as C
from diagI_129a import load_objs


def run(case):
    sc, objs = load_objs(case)
    Vs = CO.renderer_vertices(objs, C.identity_poses(len(objs)))
    delta, L = CO.delta_for(Vs)
    t0 = time.perf_counter()
    r = CO.detect(Vs, [o.F for o in objs], delta, log=Q.log)
    dt = time.perf_counter() - t0
    P = r['pairs']; to = r['tri_obj']
    pairs = {}
    for (a, b), ov, ori in zip(P, r['overlap'], r['orientation']):
        k = f"{objs[to[a]].sid} | {objs[to[b]].sid} | {'same' if ori > 0 else 'opposite'}"
        e = pairs.setdefault(k, [0, 0.0]); e[0] += 1; e[1] += float(ov)
    tris = np.unique(P.ravel()) if len(P) else np.zeros(0, np.int64)
    return {'case': case, 'delta_m': delta, 'scene_diag_m': L, 'seconds': dt, 'pairs': int(len(P)),
            'triangles_in_pairs': int(len(tris)), 'triangles_total': int(len(to)),
            'area_in_pairs_m2': float(r['area'][tris].sum()), 'area_total_m2': float(r['area'].sum()),
            'object_pairs': dict(sorted(pairs.items(), key=lambda kv: -kv[1][1])[:40])}


if __name__ == '__main__':
    out = {}
    for c in sys.argv[2:]:
        out[c] = run(c)
        Q.log(c, {k: v for k, v in out[c].items() if k != 'object_pairs'})
        Q.save_json(sys.argv[1], out)
