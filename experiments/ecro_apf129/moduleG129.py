"""WL129 Module G: rigid-edit persistence (C2) and coupling correctness / validity (C7) of B0 (rebuilt), B1 and A1 (persistent).

  python moduleG129.py OUT CASE

For every edit sequence of the case (protocol moduleG.edits[CASE]) and every step:
  identity      persistent arms: same N, ids, piece geometry in the object frame and areas; frames moved by the pose
                (|R n0 - n1| etc.); B0: rebuilt patch count, stationary-patch id shifts, re-partitioned mover patches
  posed geom.   persistent arms: every transformed piece vertex lies on its posed source triangle as Mitsuba holds it
                (plane distance and barycentric tolerance)
  lookup        GPU vs CPU lookup at the pose (stageA129.gpu_lookup_check)
  relation      fresh native relation at the pose; records changed against T0 by T0 class (sender on a mover / T0 receiver on a
                mover / T0 stationary-stationary or stationary-miss: occlusion by the mover); conservative invalidation set
                (sender or T0 / T1 receiver on a mover, or T0 / T1 segment meeting the mover's T0 or T1 AABB expanded by
                protocol tolerance) and its coverage of the changed records (must be 1)
  return        a step whose poses equal T0: tables and relation identical to T0
  Module E      for steps flagged in the protocol: moduleE129.run at the pose (references at the pose)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X
import moduleE129 as ME
import stageA129 as SA

mi, dr = X.mi, X.dr
PROTO = ME.PROTO


def rot(axis, deg):
    a = np.asarray(axis, np.float64); a /= np.linalg.norm(a)
    th = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def resolve_movers(objs, spec):
    names = [o.sid for o in objs]
    if 'objects' in spec:
        ids = [names.index(n) for n in spec['objects']]
    else:                                   # group rule: the anchor and every object whose AABB lies in the anchor's AABB + pad
        a = names.index(spec['group_anchor'])
        lo, hi = objs[a].V.min(0) - spec['group_pad_m'], objs[a].V.max(0) + spec['group_pad_m']
        ids = [k for k, o in enumerate(objs) if k == a or (np.all(o.V.min(0) >= lo) and np.all(o.V.max(0) <= hi))]
    return sorted(ids)


def centroid(objs, ids):
    num, den = np.zeros(3), 0.0
    for k in ids:
        fn, ar = C.face_normals(objs[k].V, objs[k].F)
        c = objs[k].V[objs[k].F].mean(1)
        num += (ar[:, None] * c).sum(0); den += ar.sum()
    return num / den


def compose(poses, ids, step, objs):
    """Apply one step (world-space) to the current poses of the movers."""
    out = [(R.copy(), t.copy()) for R, t in poses]
    if step['op'] == 'identity':
        for k in ids:
            out[k] = (np.eye(3), np.zeros(3))
        return out
    if step['op'] == 'translate':
        d = np.asarray(step['d'], np.float64)
        for k in ids:
            out[k] = (out[k][0], out[k][1] + d)
        return out
    if step['op'] == 'rotate':
        Rw = rot(step['axis'], step['deg'])
        c0 = centroid(objs, ids)                              # T0 centroid, moved by the current pose of the first mover
        R0, t0 = out[ids[0]]
        c = R0 @ c0 + t0
        for k in ids:
            R, t = out[k]
            out[k] = (Rw @ R, Rw @ (t - c) + c)
        return out
    raise KeyError(step['op'])


def aabb(objs, ids, poses, pad):
    P_ = np.concatenate([objs[k].V @ poses[k][0].T + poses[k][1] for k in ids])
    return P_.min(0) - pad, P_.max(0) + pad


def seg_box(o, e, lo, hi):
    """Segments o->e meeting the box [lo, hi] (slab test, vectorised)."""
    d = e - o
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / d
        t1 = (lo - o) * inv; t2 = (hi - o) * inv
    tmin = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)); tmax = np.where(np.isnan(t2), np.inf, np.maximum(t1, t2))
    inside_par = (d == 0) & ((o < lo) | (o > hi))
    tmin = np.where(inside_par, np.inf, tmin)
    a = np.max(tmin, 1); b = np.min(tmax, 1)
    return (a <= b) & (b >= 0) & (a <= 1)


def posed_geometry_check(objs, tab_w, scene_params, poser):
    """Distance of transformed piece vertices to the plane of the posed source triangle (Mitsuba float32 vertices) and barycentric
    excess. Returns max plane distance (m) and max barycentric violation."""
    tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
    oid = np.searchsorted(tri_off, tab_w.T_TRI, side='right') - 1
    dmax, bmax = 0.0, 0.0
    for k, o in enumerate(objs):
        m = oid == k
        if not m.any():
            continue
        kp = poser.keys[k][0]
        Vp = np.asarray(scene_params[kp], np.float64).reshape(-1, 3) if kp is not None else o.V
        tl = tab_w.T_TRI[m] - tri_off[k]
        A_, B_, Cc = Vp[o.F[tl, 0]], Vp[o.F[tl, 1]], Vp[o.F[tl, 2]]
        n = np.cross(B_ - A_, Cc - A_); ln = np.linalg.norm(n, axis=1); n /= np.maximum(ln, 1e-300)[:, None]
        for Pv in (tab_w.T_V0[m], tab_w.T_V0[m] + tab_w.T_E1[m], tab_w.T_V0[m] + tab_w.T_E2[m]):
            dmax = max(dmax, float(np.max(np.abs(((Pv - A_) * n).sum(1)))))
            # barycentric
            v0, v1, v2 = B_ - A_, Cc - A_, Pv - A_
            d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
            den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
            v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den; u = 1 - v - w
            bmax = max(bmax, float(np.max(np.maximum(0, -np.minimum(np.minimum(u, v), w)))))
    return dmax, bmax


def relation_change(objs, tab0, hit0, seg0, hit1, bin0, bin1, seg1, movers_set, boxes, K):
    pobj = tab0.POBJ
    send = np.repeat(np.arange(tab0.N), K)
    s_mov = np.isin(pobj[send], movers_set)
    r0 = hit0.astype(np.int64); r1 = hit1.astype(np.int64)
    r0_mov = (r0 >= 0) & np.isin(pobj[np.maximum(r0, 0)], movers_set)
    r1_mov = (r1 >= 0) & np.isin(pobj[np.maximum(r1, 0)], movers_set)
    changed = (r0 != r1) | ((bin0 != bin1) & (r0 >= 0))
    cls = np.where(s_mov, 0, np.where(r0_mov, 1, 2))
    inv = s_mov | r0_mov | r1_mov
    for lo, hi in boxes:
        inv |= seg_box(seg0[:, :3].astype(np.float64), seg0[:, 3:].astype(np.float64), lo, hi)
        inv |= seg_box(seg1[:, :3].astype(np.float64), seg1[:, 3:].astype(np.float64), lo, hi)
    n = len(r0)
    return {'records': int(n), 'changed': int(changed.sum()), 'changed_frac': float(changed.mean()),
            'changed_by_T0_class': {'sender_on_mover': int((changed & (cls == 0)).sum()),
                                     'T0_receiver_on_mover': int((changed & (cls == 1)).sum()),
                                     'T0_stationary_stationary_or_miss': int((changed & (cls == 2)).sum())},
            'stationary_sender_changed_to_mover': int((changed & ~s_mov & r1_mov & ~r0_mov).sum()),
            'invalidated': int(inv.sum()), 'invalidated_frac': float(inv.mean()),
            'invalidated_stationary_stationary_T0': int((inv & (cls == 2)).sum()),
            'coverage': float((changed & inv).sum() / changed.sum()) if changed.any() else 1.0,   # nothing changed: vacuously covered
            'uncovered': int((changed & ~inv).sum())}


def b0_report(objs, sc, poses, g0):
    g1 = X.P.MG.MeshGeom(X.P.MG.mesh_arrays(sc, mi))
    pobj0 = g0.POBJ; pobj1 = g1.POBJ
    moved = [k for k, (R, t) in enumerate(poses) if not (np.array_equal(R, np.eye(3)) and not np.any(t))]
    stat0 = ~np.isin(pobj0, moved)
    ids0 = np.nonzero(stat0)[0]
    # stationary patches matched by (object, centroid, area); id shift if the matched id differs
    key1 = {(int(o), tuple(np.round(c, 6)), round(float(a), 9)): i for i, (o, c, a) in enumerate(zip(pobj1, g1.PC, g1.PAREA))}
    shift, unmatched = 0, 0
    for i in ids0:
        j = key1.get((int(pobj0[i]), tuple(np.round(g0.PC[i], 6)), round(float(g0.PAREA[i]), 9)))
        if j is None:
            unmatched += 1
        elif j != i:
            shift += 1
    mov0 = int(np.isin(pobj0, moved).sum()); mov1 = int(np.isin(pobj1, moved).sum())
    return {'N_T0': int(g0.N), 'N_T1': int(g1.N), 'mover_patches_T0': mov0, 'mover_patches_T1': mov1,
            'stationary_patches': int(stat0.sum()), 'stationary_id_shift': shift, 'stationary_unmatched': unmatched}


def run(out, case):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pg = PROTO['moduleG']
    sc, objs, b1, a1 = ME.load_case(case, out.parent)
    ctxs = {'B1': X.Ctx129(sc, objs, b1, 'B1'), 'A1': X.Ctx129(sc, objs, a1, 'A1')}
    cars = {'B1': b1, 'A1': a1}
    K = X.P.S.K
    g0 = X.P.MG.MeshGeom(X.P.MG.mesh_arrays(sc, mi))
    T0rel = {arm: c.state_rays() for arm, c in ctxs.items()}
    rep = {'case': case, 'edits': []}
    for ed in pg['edits'][case]:
        ids = resolve_movers(objs, ed['movers'])
        er = {'id': ed['id'], 'movers': [objs[k].sid for k in ids], 'steps': []}
        poses = C.identity_poses(len(objs))
        for si_, step in enumerate(ed['steps']):
            prev = poses
            poses = compose(poses, ids, step, objs)
            sr = {'step': si_, 'op': step}
            boxes = [aabb(objs, ids, C.identity_poses(len(objs)), pg['aabb_pad_m']), aabb(objs, ids, poses, pg['aabb_pad_m'])]
            is_t0 = all(np.allclose(R, np.eye(3), atol=0) and not np.any(t) for R, t in poses)
            for arm, ctx in ctxs.items():
                ctx.set_poses(poses)
                tab_w = C.transform_tables(cars[arm].tab, objs, poses)
                a = {}
                dmax, bmax = posed_geometry_check(objs, tab_w, ctx.poser.params, ctx.poser)
                a['posed_plane_dist_max_m'] = dmax; a['posed_bary_excess_max'] = bmax
                Rm = np.stack([poses[k][0] for k in cars[arm].tab.POBJ])
                a['frame_transport_err_max'] = float(np.max(np.abs(np.einsum('nij,nj->ni', Rm, cars[arm].tab.PN) - tab_w.PN)))
                a['N'] = int(tab_w.N); a['area_identical'] = bool(np.array_equal(tab_w.PAREA, cars[arm].tab.PAREA))
                a['lookup'] = SA.gpu_lookup_check(ctx, cars[arm], n=pg['lookup_rays'], seed=129020 + si_)
                hit1, bin1, seg1 = ctx.state_rays()
                hit0, bin0, seg0 = T0rel[arm]
                a['relation'] = relation_change(objs, cars[arm].tab, hit0, seg0, hit1, bin0, bin1, seg1, ids, boxes, K)
                if is_t0:
                    a['return_to_T0'] = {'hit_equal': bool(np.array_equal(hit0, hit1)), 'bin_equal': bool(np.array_equal(bin0, bin1)),
                                         'seg_max_abs': float(np.max(np.abs(seg0 - seg1)))}
                sr[arm] = a
            sr['B0'] = b0_report(objs, sc, poses, g0)
            CM.log(case, ed['id'], si_, json.dumps({k: (v['relation']['coverage'], v['relation']['changed_frac'])
                                                   for k, v in sr.items() if k in ('B1', 'A1')}), json.dumps(sr['B0']))
            if step.get('moduleE'):
                for c in ctxs.values():
                    c.set_poses(C.identity_poses(len(objs)))
                sr['moduleE'] = ME.run(out / 'E', case, poses=poses, tag=f"{ed['id']}_s{si_}", work=out.parent)['summary']
            er['steps'].append(sr)
        for c in ctxs.values():
            c.set_poses(C.identity_poses(len(objs)))
        rep['edits'].append(er)
        CM.save_json(out / f'G_{case}.json', rep)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('case')
    a = ap.parse_args()
    run(a.out, a.case)
