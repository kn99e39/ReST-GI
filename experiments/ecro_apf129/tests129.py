"""WL129 carrier contract tests (CPU, numpy). Usage: python tests129.py [out.json]

C1 coverage / unique ownership / area / side / object ownership, lookup round trip on piece-interior points, deterministic build,
C2 rigid-pose transforms (identity, area, frame orthonormality, local/world round trip, lookup invariance), B1 == B0 at T0,
C3 retessellation smoke (equal total area and comparable allocation), A1 budget exactness.
"""
import json
import sys
import time

import numpy as np

import carrier129 as C
import fixtures129 as X


def piece_interior_points(tab, rng, per_piece=3, margin=0.05):
    r = rng.random((len(tab.T_V0), per_piece, 2))
    r = margin + (1 - 3 * margin) * r
    s = r.sum(-1) > (1 - margin)
    r[s] = (1 - margin) - r[s][:, ::-1] * 0.999
    r = np.clip(r, margin * 0.5, None)
    over = r.sum(-1) > 1 - margin * 0.5
    r[over] *= (1 - margin) / r[over].sum(-1, keepdims=True)
    P = tab.T_V0[:, None] + r[..., :1] * tab.T_E1[:, None] + r[..., 1:] * tab.T_E2[:, None]
    return P.reshape(-1, 3), np.repeat(tab.T_PID, per_piece), np.repeat(tab.T_TRI, per_piece)


def tri_to_obj(objs, tri_g):
    off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])])
    oid = np.searchsorted(off, tri_g, side='right') - 1
    return oid, tri_g - off[oid]


def coverage(objs, tab):
    out = {}
    mesh_area = np.array([C.face_normals(o.V, o.F)[1].sum() for o in objs])
    for side in (1, -1):
        m = tab.PSIDE == side
        per_obj = np.bincount(tab.POBJ[m], weights=tab.PAREA[m], minlength=len(objs))
        want = np.array([mesh_area[k] if side in objs[k].sides else 0.0 for k in range(len(objs))])
        out[f'side{side}_max_rel_area_err'] = float(np.max(np.abs(per_obj - want) / np.maximum(want, 1e-300) * (want > 0)))
    # per-triangle ownership: per side, the pieces of a triangle sum to its area
    tri_area = np.concatenate([C.face_normals(o.V, o.F)[1] for o in objs])
    side_p = tab.PSIDE[tab.T_PID]
    errs = []
    for side in (1, -1):
        m = side_p == side
        if not m.any():
            continue
        s = np.bincount(tab.T_TRI[m], weights=tab.T_A[m], minlength=len(tri_area))
        oid, _ = tri_to_obj(objs, np.arange(len(tri_area)))
        has = np.array([side in objs[k].sides for k in oid]) & (tri_area > 0)
        errs.append(np.max(np.abs(s[has] - tri_area[has]) / tri_area[has]))
    out['triangle_max_rel_area_err'] = float(max(errs))
    # piece object / side consistency
    out['piece_object_consistent'] = bool(np.all(tab.POBJ[tab.T_PID] == tri_to_obj(objs, tab.T_TRI)[0]))
    out['patch_area_matches_pieces'] = float(np.max(np.abs(np.bincount(tab.T_PID, weights=tab.T_A, minlength=tab.N) - tab.PAREA)
                                                   / tab.PAREA))
    return out


def roundtrip(objs, car, tab, rng, poses=None):
    P, pid, tri = piece_interior_points(tab, rng)
    oid, tl = tri_to_obj(objs, tri)
    front = tab.PSIDE[pid] > 0
    if poses is not None:                                   # points given in world at the pose; lookup works in object frame
        R = np.stack([p[0] for p in poses]); t = np.stack([p[1] for p in poses])
        Pw = np.einsum('nij,nj->ni', R[oid], P) + t[oid]
        P = np.einsum('nji,nj->ni', R[oid], Pw - t[oid])    # R^T (x - t)
    got = car.lookup_np(objs, oid, tl, P, front)
    return float(np.mean(got == pid)), int((got != pid).sum()), int(len(pid))


def random_pose(rng, scale=1.0):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, rng.normal(size=3) * scale


def const_ell(value):
    return lambda so, sx, sn: {1: np.full(len(sx), value), -1: np.full(len(sx), value)}


def scene_fixture():
    floor = X.obj('floor', X.grid_quad((-1, 0, -1), (0, 0, 2), (2, 0, 0), 2, 2), two=True)
    boxo = X.obj('box', X.box((0.1, 0.25, 0.05), (0.2, 0.25, 0.15), n=3))
    plate = X.obj('plate', X.fold(3, 0.8, 0.6, 25.0, 4, 4, 'jitter', origin=(-0.6, 0.0, -0.7)), two=True)
    return [floor, boxo, plate]


def main(out=None):
    rng = np.random.default_rng(129)
    rep = {'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
    objs = scene_fixture()
    b0 = C.B0(objs)
    b1 = C.B1(objs)
    t0 = C.tables_from_meshgeom(b0.geom)
    rep['B0_N'] = int(b0.geom.N)
    rep['B1_equals_B0_at_T0'] = bool(all(np.array_equal(getattr(t0, k), getattr(b1.tab, k)) for k in
                                         ('PC', 'PN', 'PT', 'PB', 'PAREA', 'POBJ', 'PSIDE', 'T_V0', 'T_E1', 'T_E2', 'T_CDF')))
    rep['B1_coverage'] = coverage(objs, b1.tab)
    rep['B1_roundtrip_T0'] = roundtrip(objs, b1, b1.tab, rng)
    # ell: smaller near the box (contact-like weighting) to exercise adaptivity
    def ell(so, sx, sn):
        d = np.linalg.norm(sx - np.array([0.1, 0.25, 0.05]), axis=1)
        e = np.clip(d, 0.02, 4.0)
        return {1: e, -1: e}
    a1 = C.A1(objs, b0.geom.N, ell)
    rep['A1_N'] = int(a1.tab.N); rep['A1_budget_exact'] = abs(int(a1.tab.N) - int(b0.geom.N)) <= 1
    rep['A1_coverage'] = coverage(objs, a1.tab)
    rep['A1_roundtrip_T0'] = roundtrip(objs, a1, a1.tab, rng)
    rep['A1_maxdepth'] = a1.MAXDEPTH
    rep['A1_split_triangles'] = int(a1.TRI_SPLIT.sum())
    a1b = C.A1(objs, b0.geom.N, ell)
    rep['A1_deterministic'] = bool(np.array_equal(a1.tab.PC, a1b.tab.PC) and np.array_equal(a1.NODE_B, a1b.NODE_B))
    # rigid poses: roundtrip lookup and table invariants
    for name, car in (('B1', b1), ('A1', a1)):
        res = []
        for k in range(4):
            poses = [random_pose(rng, 2.0) for _ in objs]
            w = C.transform_tables(car.tab, objs, poses)
            orth = max(float(np.max(np.abs(np.einsum('ij,ij->i', w.PN, w.PT)))), float(np.max(np.abs(np.linalg.norm(w.PN, axis=1) - 1))))
            area = float(np.max(np.abs(0.5 * np.linalg.norm(np.cross(w.T_E1, w.T_E2), axis=1) - car.tab.T_A) / car.tab.T_A))
            rt = roundtrip(objs, car, car.tab, rng, poses)
            res.append(dict(frame_orthonormal_err=orth, piece_area_rel_err=area, roundtrip=rt))
        rep[f'{name}_poses'] = res
    # retessellation smoke on the plane fixture
    tess = {}
    for lev, pat in ((1, 'regular'), (4, 'alternate'), (16, 'jitter')):
        o = X.tess_family('plane', lev, pat)
        bb = C.B0(o)
        aa = C.A1(o, bb.geom.N, const_ell(1.0))
        tess[f'{lev}_{pat}'] = dict(tri=int(len(o[0].F)), B0_N=int(bb.geom.N), A1_N=int(aa.tab.N),
                                   A1_area_q=[float(np.quantile(aa.tab.PAREA, q)) for q in (0, .5, 1)],
                                   B0_area_q=[float(np.quantile(bb.geom.PAREA, q)) for q in (0, .5, 1)])
    rep['tess_plane'] = tess
    ok = (rep['B1_equals_B0_at_T0'] and rep['A1_budget_exact'] and rep['A1_deterministic']
          and all(rep[k]['side1_max_rel_area_err'] < 1e-9 and rep[k]['triangle_max_rel_area_err'] < 1e-9 and rep[k]['piece_object_consistent']
                  for k in ('B1_coverage', 'A1_coverage'))
          and rep['B1_roundtrip_T0'][0] == 1.0 and rep['A1_roundtrip_T0'][0] == 1.0
          and all(p['roundtrip'][0] > 0.9999 and p['piece_area_rel_err'] < 1e-9 for n in ('B1', 'A1') for p in rep[f'{n}_poses']))
    rep['PASS'] = bool(ok)
    print(json.dumps(rep, indent=1))
    if out:
        with open(out, 'w') as f:
            json.dump(rep, f, indent=1)
    return ok


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else None) else 1)
