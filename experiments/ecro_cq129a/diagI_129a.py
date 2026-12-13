"""WL129A Experiment I diagnosis (pre-freeze, CPU only): reproduce the WL129 B1 piece-interior lookup round trip exactly
(contracts129: rng 129031, tests129.piece_interior_points, B1.lookup_np) and record every disagreement individually.

  python diagI_129a.py OUT.json CASE [CASE ...]

Per disagreement: the piece (patch, source triangle, vertices, area, shortest edge / height), the point, its patch key cell vs the
cell of the point, signed distance of the point and of every piece vertex to the faces of the patch-key cell, the triangle's
dominant-axis class, what the lookup returned (patch, its key) and why (which dz probe matched).
"""
import sys
from pathlib import Path

import numpy as np

import cq129a as Q
import carrier129 as C
import common129 as CM
import tests129 as TS

sys.setrecursionlimit(10000)


def load_objs(case):
    import ctx129 as X
    if case in CM.SCENES:
        _, sc = CM.load(case)
    elif case == 'R1':
        import fixQ129a as FQ
        d, _ = FQ.fixture(Path.home() / 'rest_cq129a' / 'scenes')
        sc = X.mi.load_dict(d, optimize=False)
    else:
        import scenes129 as SC
        d, _ = SC.fixture(case, Path.home() / 'rest_cq129a' / 'scenes')
        sc = X.mi.load_dict(d, optimize=False)
    return sc, C.objects_from_scene(sc, X.mi)


def key_cell(g, code):
    """Inverse of MeshGeom.encode: code -> (obj, cls, cell[3])."""
    c2 = code % g.CDIM[2]; r = code // g.CDIM[2]
    c1 = r % g.CDIM[1]; r //= g.CDIM[1]
    c0 = r % g.CDIM[0]; r //= g.CDIM[0]
    cls = r % 6; obj = r // 6
    return obj, cls, np.stack([c0, c1, c2], -1) + g.CMIN


def run(case):
    sc, objs = load_objs(case)
    b1 = C.B1(objs)
    g, tab = b1.geom, b1.tab
    rng = np.random.default_rng(129031)          # contracts129.run: coverage() draws nothing, B1 round trip is the first draw
    P, pid, tri = TS.piece_interior_points(tab, rng)
    oid, tl = TS.tri_to_obj(objs, tri)
    front = tab.PSIDE[pid] > 0
    got = b1.lookup_np(objs, oid, tl, P, front)
    bad = np.nonzero(got != pid)[0]
    # patch -> key code
    pcode = np.full(tab.N, -1, np.int64)
    m = g.KFRONT >= 0; pcode[g.KFRONT[m]] = g.KEYS[m]
    m = g.KBACK >= 0; pcode[g.KBACK[m]] = g.KEYS[m]
    rep = {'case': case, 'points': int(len(P)), 'disagree': int(len(bad)), 'records': []}
    tri_off = b1.tab_tri_offset(objs)
    for i in bad:
        j = i // 3                                   # piece index (piece_interior_points: 3 points per piece)
        v0, e1, e2 = tab.T_V0[j], tab.T_E1[j], tab.T_E2[j]
        V = np.stack([v0, v0 + e1, v0 + e2])
        o_, cls_, cell_ = key_cell(g, pcode[pid[i]])
        lo = cell_ * g.cell; hi = lo + g.cell
        pt_cell = np.floor(P[i] / g.cell).astype(np.int64)
        gcode = pcode[got[i]] if got[i] >= 0 else -1
        gk = key_cell(g, gcode) if gcode >= 0 else None
        o = objs[oid[i]]
        Vt = o.V[o.F[tl[i]]]
        edges = np.linalg.norm(Vt[[1, 2, 0]] - Vt, axis=1)
        tarea = 0.5 * np.linalg.norm(np.cross(Vt[1] - Vt[0], Vt[2] - Vt[0]))
        parea = 0.5 * np.linalg.norm(np.cross(e1, e2))
        pedges = np.linalg.norm(V[[1, 2, 0]] - V, axis=1)
        rep['records'].append(dict(
            point_index=int(i), piece=int(j), patch=int(pid[i]), object=o.sid, triangle_local=int(tl[i]),
            triangle_class=int(g.FACE_CLS[tri_off[oid[i]] + tl[i]]), key_class=int(cls_), key_cell=cell_.tolist(),
            point=P[i].tolist(), point_cell=pt_cell.tolist(),
            point_minus_cell_lo=(P[i] - lo).tolist(), cell_hi_minus_point=(hi - P[i]).tolist(),
            piece_vertices=V.tolist(), piece_vertex_cells=np.floor(V / g.cell).astype(np.int64).tolist(),
            piece_area=float(parea), piece_edges=pedges.tolist(), piece_min_height=float(2 * parea / max(pedges.max(), 1e-300)),
            triangle_vertices=Vt.tolist(), triangle_edges=edges.tolist(), triangle_area=float(tarea),
            got=int(got[i]), got_key_class=(int(gk[1]) if gk else None), got_key_cell=(gk[2].tolist() if gk else None),
            got_object=(objs[int(gk[0])].sid if gk else None),
            note='lookup tries the point cell, then -1 / +1 along the triangle class axis; first existing key wins'))
    # summary of mechanism: does the point lie outside the key cell of its own piece?
    out_cell = [r for r in rep['records'] if r['point_cell'] != r['key_cell']]
    rep['summary'] = {'point_outside_own_key_cell': len(out_cell),
                      'class_differs': sum(r['triangle_class'] != r['key_class'] for r in rep['records']),
                      'got_minus1': sum(r['got'] < 0 for r in rep['records'])}
    return rep


if __name__ == '__main__':
    out = {c: run(c) for c in sys.argv[2:]}
    Q.save_json(sys.argv[1], out)
    for c, r in out.items():
        Q.log(c, r['points'], r['disagree'], r['summary'])
