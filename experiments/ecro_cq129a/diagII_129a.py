"""WL129A Experiment II diagnosis (pre-freeze, CPU only): the WL129 Module G posed-geometry check, replayed exactly and attributed.

  python diagII_129a.py OUT.json CASE [CASE ...]

For every frozen edit step (moduleG129.compose) the posed Mitsuba vertices are reproduced exactly as ctx129.ScenePoser writes
them (float32(V R^T + t) for moved objects, the loaded float32 vertices otherwise) and the frozen check
(moduleG129.posed_geometry_check) is recomputed. For the pieces with the largest barycentric excess the record holds the triangle
(edges, area, aspect, height), the coordinate magnitudes, the excess and plane distance against (a) the float32 posed triangle
(frozen check), (b) the exact float64 posed triangle (independent reference without the renderer's vertex rounding), (c) the
object-frame source triangle (T0 conditioning), and the displacement of the posed piece vertex from the float32 posed triangle
together with the rounding displacement of that triangle's vertices (the bound a point of the exact triangle can be displaced).
"""
import sys

import numpy as np

import cq129a as Q
import carrier129 as C
import moduleG129 as G
from diagI_129a import load_objs

TOPK = 12


def bary(A, B, Cc, P):
    v0, v1, v2 = B - A, Cc - A, P - A
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
    v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    return 1 - v - w, v, w


def excess(A, B, Cc, P):
    u, v, w = bary(A, B, Cc, P)
    return np.maximum(0, -np.minimum(np.minimum(u, v), w))


def plane_dist(A, B, Cc, P):
    n = np.cross(B - A, Cc - A); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    return np.abs(((P - A) * n).sum(1))


def closest_on_tri(A, B, Cc, P):
    """Distance from P to the triangle (Ericson's closest-point, vectorised)."""
    ab, ac, ap = B - A, Cc - A, P - A
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = P - B; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = P - Cc; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = np.maximum(va + vb + vc, 1e-300)
    v = vb / den; w = vc / den
    Q_ = A + ab * v[:, None] + ac * w[:, None]
    # regions
    Q_ = np.where(((d1 <= 0) & (d2 <= 0))[:, None], A, Q_)
    Q_ = np.where(((d3 >= 0) & (d4 <= d3))[:, None], B, Q_)
    Q_ = np.where(((d6 >= 0) & (d5 <= d6))[:, None], Cc, Q_)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    Q_ = np.where(m[:, None], A + ab * (d1 / np.maximum(d1 - d3, 1e-300))[:, None], Q_)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    Q_ = np.where(m[:, None], A + ac * (d2 / np.maximum(d2 - d6, 1e-300))[:, None], Q_)
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-300)
    Q_ = np.where(m[:, None], B + (Cc - B) * t[:, None], Q_)
    return np.linalg.norm(P - Q_, axis=1)


def step_report(objs, tab, poses, ids_moved):
    tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
    tab_w = C.transform_tables(tab, objs, poses)
    oid = np.searchsorted(tri_off, tab_w.T_TRI, side='right') - 1
    rows = []
    for k, o in enumerate(objs):
        m = np.nonzero(oid == k)[0]
        if not len(m):
            continue
        R, t = poses[k]
        moved = not (np.array_equal(R, np.eye(3)) and not np.any(t))
        V64 = o.V @ R.T + t
        V32 = V64.astype(np.float32).astype(np.float64) if moved else o.V
        tl = tab_w.T_TRI[m] - tri_off[k]
        F = o.F[tl]
        for vi, (Pw, Po) in enumerate(((tab_w.T_V0[m], tab.T_V0[m]), (tab_w.T_V0[m] + tab_w.T_E1[m], tab.T_V0[m] + tab.T_E1[m]),
                                       (tab_w.T_V0[m] + tab_w.T_E2[m], tab.T_V0[m] + tab.T_E2[m]))):
            ex32 = excess(V32[F[:, 0]], V32[F[:, 1]], V32[F[:, 2]], Pw)
            rows.append((k, m, vi, ex32, Pw, Po, F, V32, V64, moved))
    # global max and top-k
    allex = np.concatenate([r[3] for r in rows])
    rep = {'bary_excess_max_frozen': float(allex.max()), 'pieces_vertices': int(len(allex)),
           'excess_gt_1e-5': int((allex > 1e-5).sum()), 'top': []}
    # gather top-k across rows
    cand = []
    for ri, r in enumerate(rows):
        ex = r[3]
        if not len(ex):
            continue
        idx = np.argsort(-ex)[:TOPK]
        cand += [(float(ex[i]), ri, int(i)) for i in idx]
    cand.sort(reverse=True)
    # per-row aggregate statistics: how many violators on moved vs stationary objects; reference checks on all violators
    viol_moved = sum(int((r[3] > 1e-5).sum()) for r in rows if r[9])
    viol_stat = sum(int((r[3] > 1e-5).sum()) for r in rows if not r[9])
    rep['excess_gt_1e-5_on_moved'] = viol_moved; rep['excess_gt_1e-5_on_stationary'] = viol_stat
    ex64_max, ex0_max, disp_ratio_max, disp_max = 0.0, 0.0, 0.0, 0.0
    for r in rows:
        k, m, vi, ex32, Pw, Po, F, V32, V64, moved = r
        o = objs[k]
        sel = ex32 > 1e-5
        if not sel.any():
            continue
        Fs = F[sel]
        ex64 = excess(V64[Fs[:, 0]], V64[Fs[:, 1]], V64[Fs[:, 2]], Pw[sel])
        ex0 = excess(o.V[Fs[:, 0]], o.V[Fs[:, 1]], o.V[Fs[:, 2]], Po[sel])
        disp = closest_on_tri(V32[Fs[:, 0]], V32[Fs[:, 1]], V32[Fs[:, 2]], Pw[sel])
        vround = np.max(np.linalg.norm(V32[Fs] - V64[Fs], axis=2), 1)
        ex64_max = max(ex64_max, float(ex64.max())); ex0_max = max(ex0_max, float(ex0.max()))
        disp_max = max(disp_max, float(disp.max()))
        disp_ratio_max = max(disp_ratio_max, float(np.max(disp / np.maximum(vround, 1e-300))) if moved else 0.0)
    rep['violators_reference'] = {'bary_excess_max_vs_exact_float64_posed': ex64_max, 'bary_excess_max_vs_object_frame_T0': ex0_max,
                                  'displacement_max_m_from_float32_posed_triangle': disp_max,
                                  'displacement_over_vertex_rounding_max_moved': disp_ratio_max}
    for ex, ri, i in cand[:TOPK]:
        k, m, vi, ex32, Pw, Po, F, V32, V64, moved = rows[ri]
        o = objs[k]
        f = F[i]
        A32, B32, C32 = V32[f]; A64, B64, C64 = V64[f]; A0, B0, C0 = o.V[f]
        e = np.linalg.norm(np.stack([B0 - A0, C0 - B0, A0 - C0]), axis=1)
        ar = 0.5 * np.linalg.norm(np.cross(B0 - A0, C0 - A0))
        p = Pw[i][None]
        rec = dict(object=o.sid, moved=bool(moved), triangle_global=int(tab.T_TRI[m[i]]),
                   piece=int(m[i]), piece_vertex=int(vi), excess_frozen=ex,
                   bary_frozen=[float(x[0]) for x in bary(A32[None], B32[None], C32[None], p)],
                   excess_vs_exact_float64_posed=float(excess(A64[None], B64[None], C64[None], p)[0]),
                   excess_vs_object_frame_T0=float(excess(A0[None], B0[None], C0[None], Po[i][None])[0]),
                   bary_object_frame_T0=[float(x[0]) for x in bary(A0[None], B0[None], C0[None], Po[i][None])],
                   plane_dist_frozen_m=float(plane_dist(A32[None], B32[None], C32[None], p)[0]),
                   displacement_m=float(closest_on_tri(A32[None], B32[None], C32[None], p)[0]),
                   vertex_rounding_m=float(np.max(np.linalg.norm(V32[f] - V64[f], axis=1))),
                   edges_m=e.tolist(), area_m2=float(ar), height_min_m=float(2 * ar / e.max()), aspect=float(e.max() ** 2 / (2 * ar + 1e-300)),
                   world_coord_abs_max=float(np.abs(V64[f]).max()), object_coord_abs_max=float(np.abs(o.V[f]).max()))
        rep['top'].append(rec)
    return rep


def run(case):
    sc, objs = load_objs(case)
    b1 = C.B1(objs)
    pg = G.PROTO['moduleG']
    out = {'case': case, 'T0': step_report(objs, b1.tab, C.identity_poses(len(objs)), []), 'edits': []}
    for ed in pg['edits'][case]:
        ids = G.resolve_movers(objs, ed['movers'])
        poses = C.identity_poses(len(objs))
        er = {'id': ed['id'], 'movers': [objs[k].sid for k in ids], 'steps': []}
        for si_, step in enumerate(ed['steps']):
            poses = G.compose(poses, ids, step, objs)
            r = step_report(objs, b1.tab, poses, ids)
            r['op'] = step
            r['pose_t'] = [poses[k][1].tolist() for k in ids[:1]]
            er['steps'].append(r)
            Q.log(case, ed['id'], si_, r['bary_excess_max_frozen'], r['excess_gt_1e-5'], r['violators_reference'])
        out['edits'].append(er)
    return out


if __name__ == '__main__':
    out = {c: run(c) for c in sys.argv[2:]}
    Q.save_json(sys.argv[1], out)
