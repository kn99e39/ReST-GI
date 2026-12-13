"""WL129A development check (pre-freeze): connected components of the coincidence partner graph at T0.
python compsize129a.py OUT.json CASE [CASE ...]"""
import sys

import numpy as np

import cq129a as Q
import b1q129a as BQ
import carrier129 as C
import coincide129a as CO
from diagI_129a import load_objs


def components(n, pairs):
    par = np.arange(n)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


out = {}
for case in sys.argv[2:]:
    sc, objs = load_objs(case)
    poses0 = C.identity_poses(len(objs))
    delta, _ = CO.delta_for(CO.renderer_vertices(objs, poses0))
    pairs = BQ.detect_full(objs, poses0, delta)
    tris = np.unique(pairs.ravel())
    ci = {t: i for i, t in enumerate(tris)}
    lab = components(len(tris), [(ci[a], ci[b]) for a, b in pairs])
    _, cnt = np.unique(lab, return_counts=True)
    deg = np.bincount(np.concatenate([[ci[a] for a, _ in pairs], [ci[b] for _, b in pairs]]), minlength=len(tris))
    out[case] = {'pairs': int(len(pairs)), 'triangles': int(len(tris)), 'components': int(len(cnt)),
                 'comp_size_max': int(cnt.max()) if len(cnt) else 0, 'comp_size_p99': float(np.percentile(cnt, 99)) if len(cnt) else 0,
                 'comp_size_hist': {str(k): int(v) for k, v in zip(*np.unique(np.minimum(cnt, 64), return_counts=True))},
                 'degree_max': int(deg.max()) if len(deg) else 0}
    Q.log(case, out[case])
Q.save_json(sys.argv[1], out)
