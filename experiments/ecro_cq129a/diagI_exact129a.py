"""WL129A Experiment I independent reference (pre-freeze, CPU, exact rational arithmetic).

  python diagI_exact129a.py OUT.json DIAGI.json CASE

mesh102 builds a B1 piece by clipping the source triangle at the 25 cm cell planes in float64 (cell_pieces / _clip) and keys it by
the cell of the piece centroid. For every triangle that carries a round-trip disagreement recorded by diagI_129a.py, the same clip
is re-run in exact rational arithmetic (the float32-exact vertex values as Fractions, the same Sutherland-Hodgman rule, a piece is
kept only if its exact area is positive). Each float64 fan triangle of that source triangle is matched to an exact fan triangle
(same key cell, every vertex within 1e-12 m). A float64 piece without an exact counterpart is a clipping round-off artifact with no
surface measure; the record reports whether the disagreeing piece is such an artifact, its float64 area, and how far its vertices
lie from the cell plane that separates its key cell from the cell of the sample point.
"""
import json
import sys
from fractions import Fraction as Fr

import numpy as np

import cq129a as Q
import carrier129 as C
from diagI_129a import load_objs

MG = C.MG


def _clip_exact(poly, axis, val):
    lo, hi = [], []
    k = len(poly)
    for i in range(k):
        p, q = poly[i], poly[(i + 1) % k]
        dp, dq = p[axis] - val, q[axis] - val
        if dp <= 0:
            lo.append(p)
        if dp >= 0:
            hi.append(p)
        if (dp < 0 < dq) or (dq < 0 < dp):
            t = dp / (dp - dq)
            x = tuple(p[j] + (q[j] - p[j]) * t for j in range(3))
            lo.append(x); hi.append(x)

    def f(l):
        if len(l) < 3:
            return None
        return l if _area2(l) > 0 else None
    return f(lo), f(hi)


def _area2(P):
    sx = sy = sz = Fr(0)
    for j in range(1, len(P) - 1):
        a = [P[j][k] - P[0][k] for k in range(3)]; b = [P[j + 1][k] - P[0][k] for k in range(3)]
        sx += a[1] * b[2] - a[2] * b[1]; sy += a[2] * b[0] - a[0] * b[2]; sz += a[0] * b[1] - a[1] * b[0]
    return sx * sx + sy * sy + sz * sz


def _floor(x, c):
    return int((x / c).__floor__())


def cell_pieces_exact(tri, cell):
    c = Fr(cell)
    polys = [[tuple(Fr(float(v)) for v in p) for p in tri]]
    for ax in range(3):
        out = []
        for P in polys:
            c0 = _floor(min(p[ax] for p in P), c); c1 = _floor(max(p[ax] for p in P), c)
            cur = P
            for cc in range(c0 + 1, c1 + 1):
                lo, cur = _clip_exact(cur, ax, c * cc)
                if lo is not None:
                    out.append(lo)
                if cur is None:
                    break
            if cur is not None:
                out.append(cur)
        polys = out
    fans = []
    for P in polys:
        cen = [sum(p[k] for p in P) / len(P) for k in range(3)]
        cc = tuple(_floor(cen[k], c) for k in range(3))
        for j in range(1, len(P) - 1):
            T = [P[0], P[j], P[j + 1]]
            if _area2(T) > 0:
                fans.append((cc, np.array([[float(v) for v in p] for p in T])))
    return fans


def cell_pieces_float(tri, cell):
    fans = []
    for P in MG.cell_pieces(tri, cell):
        cc = tuple(np.floor(P.mean(0) / cell).astype(np.int64).tolist())
        for j in range(1, len(P) - 1):
            e1, e2 = P[j] - P[0], P[j + 1] - P[0]
            if 0.5 * np.linalg.norm(np.cross(e1, e2)) > 0:
                fans.append((cc, np.stack([P[0], P[j], P[j + 1]])))
    return fans


def run(case, diag):
    sc, objs = load_objs(case)
    recs = diag[case]['records']
    cell = 0.25
    out, done = [], {}
    for r in recs:
        o = [x for x in objs if x.sid == r['object']][0]
        key = (r['object'], r['triangle_local'])
        if key not in done:
            tri = o.V[o.F[r['triangle_local']]]
            fe = cell_pieces_exact(tri, cell); ff = cell_pieces_float(tri, cell)
            matched = []
            for cc, T in ff:
                ok = any(cc == ce and np.max(np.abs(T - Te)) <= 1e-12 for ce, Te in fe)
                matched.append(ok)
            done[key] = (fe, ff, matched)
        fe, ff, matched = done[key]
        pv = np.asarray(r['piece_vertices'])
        idx = [i for i, (cc, T) in enumerate(ff) if np.max(np.abs(T - pv)) <= 1e-12 and list(cc) == r['key_cell']]
        ax = int(np.argmax(np.abs(np.asarray(r['key_cell']) - np.asarray(r['point_cell']))))
        plane = max(r['key_cell'][ax], r['point_cell'][ax]) * cell
        out.append(dict(point_index=r['point_index'], object=r['object'], triangle_local=r['triangle_local'],
                        key_cell=r['key_cell'], point_cell=r['point_cell'], separating_axis=ax, separating_plane=plane,
                        piece_vertex_offsets_from_plane_m=(pv[:, ax] - plane).tolist(),
                        float64_piece_area_m2=r['piece_area'], piece_found_in_float_rerun=bool(idx),
                        piece_has_exact_counterpart=bool(idx and matched[idx[0]]),
                        triangle_float_fans=len(ff), triangle_exact_fans=len(fe),
                        triangle_unmatched_float_fans=int(len(ff) - sum(matched)),
                        triangle_unmatched_float_area_m2=float(sum(0.5 * np.linalg.norm(np.cross(T[1] - T[0], T[2] - T[0]))
                                                                   for (cc, T), m in zip(ff, matched) if not m))))
    return {'case': case, 'records': out,
            'artifact_pieces': sum((not x['piece_has_exact_counterpart']) and x['piece_found_in_float_rerun'] for x in out),
            'records_total': len(out)}


if __name__ == '__main__':
    diag = json.load(open(sys.argv[2]))
    res = {c: run(c, diag) for c in sys.argv[3:]}
    Q.save_json(sys.argv[1], res)
    for c, r in res.items():
        Q.log(c, r['artifact_pieces'], r['records_total'])
