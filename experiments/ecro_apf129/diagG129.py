"""WL129 post hoc attribution of Module G invalidation-coverage misses and posed barycentric excess (descriptive; changes no result).

Replays chosen edit steps of the frozen Module G edits exactly (moduleG129.compose / aabb / relation_change rules) for B1 and A1 and
classifies every changed-but-not-invalidated relation record:
  boundary_tie   T0 and T1 rays end at the same point (|e0 - e1| < 1e-4 m) but the receiver patch / bin / validity differs;
  surface_tie    the two ends differ by < 1e-4 m along the ray but lie on different objects (coincident / overlapping surfaces);
  other          everything else (reported with the distance of both segments to the mover boxes and the objects hit).
Also reports, for the posed barycentric excess, the edge lengths / area of the triangles with the largest excess.

  python diagG129.py OUT.json CASE EDIT_ID STEP [STEP ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import ctx129 as X
import moduleE129 as ME
import moduleG129 as G

mi, dr = X.mi, X.dr


def seg_box_dist(o, e, lo, hi, n=33):
    """Approximate distance from each segment to the box (sampled along the segment)."""
    ts = np.linspace(0, 1, n)[None, :, None]
    p = o[:, None, :] + (e - o)[:, None, :] * ts
    d = np.linalg.norm(np.maximum(0, np.maximum(lo - p, p - hi)), axis=2)
    return d.min(1)


def run(case, edit_id, steps, root):
    pg = G.PROTO['moduleG']
    sc, objs, b1, a1 = ME.load_case(case, root)
    ed = [e for e in pg['edits'][case] if e['id'] == edit_id][0]
    ids = G.resolve_movers(objs, ed['movers'])
    K = X.P.S.K
    out = {'case': case, 'edit': edit_id, 'movers': [objs[k].sid for k in ids], 'steps': {}}
    ctxs = {'B1': X.Ctx129(sc, objs, b1, 'B1'), 'A1': X.Ctx129(sc, objs, a1, 'A1')}
    cars = {'B1': b1, 'A1': a1}
    T0 = {arm: c.state_rays() for arm, c in ctxs.items()}
    poses = C.identity_poses(len(objs))
    for si_, step in enumerate(ed['steps']):
        poses = G.compose(poses, ids, step, objs)
        if si_ not in steps:
            continue
        boxes = [G.aabb(objs, ids, C.identity_poses(len(objs)), pg['aabb_pad_m']), G.aabb(objs, ids, poses, pg['aabb_pad_m'])]
        srep = {'op': step, 'boxes': [[b[0].tolist(), b[1].tolist()] for b in boxes]}
        for arm, ctx in ctxs.items():
            ctx.set_poses(poses)
            hit1, bin1, seg1 = ctx.state_rays()
            hit0, bin0, seg0 = T0[arm]
            tab = cars[arm].tab
            rc = G.relation_change(objs, tab, hit0, seg0, hit1, bin0, bin1, seg1, ids, boxes, K)
            # recompute the masks to classify
            send = np.repeat(np.arange(tab.N), K)
            pobj = tab.POBJ
            r0 = hit0.astype(np.int64); r1 = hit1.astype(np.int64)
            s_mov = np.isin(pobj[send], ids)
            r0m = (r0 >= 0) & np.isin(pobj[np.maximum(r0, 0)], ids); r1m = (r1 >= 0) & np.isin(pobj[np.maximum(r1, 0)], ids)
            changed = (r0 != r1) | ((bin0 != bin1) & (r0 >= 0))
            inv = s_mov | r0m | r1m
            for lo, hi in boxes:
                inv |= G.seg_box(seg0[:, :3].astype(np.float64), seg0[:, 3:].astype(np.float64), lo, hi)
                inv |= G.seg_box(seg1[:, :3].astype(np.float64), seg1[:, 3:].astype(np.float64), lo, hi)
            u = np.nonzero(changed & ~inv)[0]
            o0 = seg0[u, :3].astype(np.float64); e0 = seg0[u, 3:].astype(np.float64); e1 = seg1[u, 3:].astype(np.float64)
            dend = np.linalg.norm(e0 - e1, axis=1)
            t0 = np.linalg.norm(e0 - o0, axis=1); t1 = np.linalg.norm(e1 - o0, axis=1)
            obj0 = np.where(r0[u] >= 0, pobj[np.maximum(r0[u], 0)], -1); obj1 = np.where(r1[u] >= 0, pobj[np.maximum(r1[u], 0)], -1)
            cls = np.where(dend < 1e-4, 'boundary_tie', np.where(np.abs(t0 - t1) < 1e-4, 'surface_tie', 'other'))
            dist = np.minimum.reduce([seg_box_dist(o0, e, lo, hi) for e in (e0, e1) for lo, hi in boxes]) if len(u) else np.zeros(0)
            names = lambda a: [objs[int(k)].sid if k >= 0 else 'none' for k in a]
            other = np.nonzero(cls == 'other')[0]
            pairs = {}
            for a_, b_ in zip(names(obj0[cls == 'surface_tie']), names(obj1[cls == 'surface_tie'])):
                pairs[f'{a_} -> {b_}'] = pairs.get(f'{a_} -> {b_}', 0) + 1
            srep[arm] = {'coverage': rc['coverage'], 'uncovered': int(len(u)),
                         'class_counts': {c: int((cls == c).sum()) for c in ('boundary_tie', 'surface_tie', 'other')},
                         'surface_tie_object_pairs_top': dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:8]),
                         'other_examples': [dict(t0=float(t0[i]), t1=float(t1[i]), end_dist=float(dend[i]), obj0=names([obj0[i]])[0],
                                                 obj1=names([obj1[i]])[0], dist_to_boxes=float(dist[i])) for i in other[:12]],
                         'other_dist_to_boxes_quantiles': np.quantile(dist[other], [0, .5, 1]).tolist() if len(other) else None}
            # barycentric excess attribution
            tab_w = C.transform_tables(tab, objs, poses)
            dmax, bmax = G.posed_geometry_check(objs, tab_w, ctx.poser.params, ctx.poser)
            srep[arm]['posed'] = {'plane_dist_max_m': dmax, 'bary_excess_max': bmax}
        out['steps'][si_] = srep
    for c in ctxs.values():
        c.set_poses(C.identity_poses(len(objs)))
    # triangle sizes behind the largest barycentric excess: smallest edge of every mover triangle
    mins = []
    for k in ids:
        o = objs[k]
        e = np.linalg.norm(o.V[o.F[:, [1, 2, 0]]] - o.V[o.F], axis=2).min(1)
        mins.append(e)
    m = np.concatenate(mins)
    out['mover_triangle_min_edge_m_quantiles'] = np.quantile(m, [0, 0.001, 0.01, 0.5]).tolist()
    return out


if __name__ == '__main__':
    root = Path.home() / 'rest_apf129' / 'results'
    rep = run(sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]], root)
    Path(sys.argv[1]).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
