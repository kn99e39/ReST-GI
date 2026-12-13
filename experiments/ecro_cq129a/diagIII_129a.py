"""WL129A Experiment III diagnosis (pre-freeze, GPU): receiver-label instability of the B1-Historical relation records.

  python diagIII_129a.py OUTDIR CASE EDIT_ID [--ref T0.npz]

Replays a frozen Module G edit (moduleG129.compose / aabb / relation_change rules) with B1-Historical and, at every step:
  repeat     T0 evaluated twice in this process (same-process determinism) and, with --ref, against another process's T0 arrays
  change     records changed T0 -> step and previous step -> step; the frozen conservative rule and its uncovered records
  records    for every uncovered record (and a sample of covered changed ones) the extended record at T0 and at the step:
             origin, direction, t, shape, primitive, hit point, geometric / shading normal, side, raw patch, bin, object-frame point
  ties       float64 ray-triangle distances of the T0 and step primitives for the same ray (posed float32 vertices as Mitsuba
             holds them): a near-equal pair is an intersection tie resolved differently by the rebuilt acceleration structure
Writes OUTDIR/diagIII_<case>_<edit>.json and OUTDIR/T0_<case>.npz (basic T0 arrays for the cross-process check).
"""
import argparse
from pathlib import Path

import numpy as np

import addr129a as A
import carrier129 as C
import cq129a as Q
import ctx129 as X
import moduleG129 as G
from diagI_129a import load_objs

mi, dr = X.mi, X.dr
K = X.P.S.K


def shared_vertices(o, f0, f1):
    return int(len(set(o.F[f0].tolist()) & set(o.F[f1].tolist())))


def classify(objs, e0, e1, ctx, poses0, poses1):
    """Per uncovered record: mechanism class from the two extended records (T0 = e0, step = e1, same index order)."""
    n = len(e0['hit'])
    out = []
    for i in range(n):
        r = {}
        for tag, e in (('T0', e0), ('T1', e1)):
            r[tag] = {k: (float(e[k][i]) if e[k].dtype.kind == 'f' else int(e[k][i])) for k in e}
        s0, s1 = r['T0']['sid'], r['T1']['sid']
        v0, v1 = bool(r['T0']['valid']), bool(r['T1']['valid'])
        p0 = np.array([r['T0'][k] for k in ('px', 'py', 'pz')]); p1 = np.array([r['T1'][k] for k in ('px', 'py', 'pz')])
        if v0 != v1:
            cls = 'hit_vs_miss'
        elif not v0:
            cls = 'both_miss'                       # cannot change a label; kept for completeness
        elif s0 != s1:
            cls = 'different_object'
        elif r['T0']['prim'] != r['T1']['prim']:
            o = objs[s0]
            sv = shared_vertices(o, r['T0']['prim'], r['T1']['prim'])
            cls = {0: 'same_object_disjoint_triangles', 1: 'same_object_shared_vertex', 2: 'same_object_shared_edge',
                   3: 'same_object_duplicate_triangle'}[sv]
        else:
            cls = 'same_triangle'
        r['class'] = cls
        r['obj_T0'] = objs[s0].sid if v0 else None
        r['obj_T1'] = objs[s1].sid if v1 else None
        r['end_dist'] = float(np.linalg.norm(p1 - p0)) if (v0 and v1) else None
        # what differs in the address
        r['diff'] = {k: (r['T0'][k] != r['T1'][k]) for k in ('hit', 'bin', 'pid_raw', 'front', 'sid', 'prim', 'valid')}
        # tie test: both primitives against the same ray (posed float32 vertices as Mitsuba holds them)
        o_ = np.array([r['T0'][k] for k in ('ox', 'oy', 'oz')], np.float64)
        d_ = np.array([r['T0'][k] for k in ('wx', 'wy', 'wz')], np.float64)
        ties = {}
        for tag, poses in (('T0', poses0), ('T1', poses1)):
            if not r[tag]['valid']:
                continue
            sid, prim = r[tag]['sid'], r[tag]['prim']
            ob = objs[sid]; R, t = poses[sid]
            moved = not (np.array_equal(R, np.eye(3)) and not np.any(t))
            Vp = (ob.V @ R.T + t).astype(np.float32).astype(np.float64) if moved else ob.V
            for ptag, pp in (('T0pose', poses0), ('T1pose', poses1)):
                R2, t2 = pp[sid]
                mv2 = not (np.array_equal(R2, np.eye(3)) and not np.any(t2))
                V2 = (ob.V @ R2.T + t2).astype(np.float32).astype(np.float64) if mv2 else ob.V
                A_, B_, C_ = (V2[ob.F[prim, j]][None] for j in range(3))
                tt, uu, vv = A.tri_hit_t(o_[None], d_[None], A_, B_, C_)
                ties[f'{tag}_prim_at_{ptag}'] = dict(t=float(tt[0]), u=float(uu[0]), v=float(vv[0]))
            del Vp
        r['tri_tests'] = ties
        # geometric quantities
        if v0 and v1:
            n0 = np.array([r['T0'][k] for k in ('nx', 'ny', 'nz')]); n1 = np.array([r['T1'][k] for k in ('nx', 'ny', 'nz')])
            r['cos_dir_n0'] = float(abs(d_ @ n0)); r['cos_dir_n1'] = float(abs(d_ @ n1)); r['n0_dot_n1'] = float(n0 @ n1)
        out.append(r)
    return out


def run(outdir, case, edit_id, ref=None, sample_covered=64):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    pg = G.PROTO['moduleG']
    sc, objs = load_objs(case)
    b1 = C.B1(objs)
    ctx = X.Ctx129(sc, objs, b1, 'B1')
    ed = [e for e in pg['edits'][case] if e['id'] == edit_id][0]
    ids = G.resolve_movers(objs, ed['movers'])
    T0a = ctx.state_rays(); T0b = ctx.state_rays()
    rep = {'case': case, 'edit': edit_id, 'movers': [objs[k].sid for k in ids], 'N': int(ctx.N), 'records': int(ctx.N * K),
           'repeat_same_process_T0': {'hit': bool(np.array_equal(T0a[0], T0b[0])), 'bin': bool(np.array_equal(T0a[1], T0b[1])),
                                      'seg_max_abs': float(np.max(np.abs(T0a[2] - T0b[2])))}, 'steps': []}
    np.savez_compressed(outdir / f'T0_{case}_{edit_id}.npz', hit=T0a[0], bin=T0a[1], seg=T0a[2])
    if ref:
        z = np.load(ref)
        rep['repeat_cross_process_T0'] = {'hit_diff': int((z['hit'] != T0a[0]).sum()), 'bin_diff': int((z['bin'] != T0a[1]).sum()),
                                          'seg_max_abs': float(np.max(np.abs(z['seg'] - T0a[2])))}
    poses0 = C.identity_poses(len(objs))
    poses = poses0
    prev_state = T0a
    rng = np.random.default_rng(129100)
    for si_, step in enumerate(ed['steps']):
        prev_poses = poses
        poses = G.compose(poses, ids, step, objs)
        ctx.set_poses(poses)
        T1 = ctx.state_rays()
        T1b = ctx.state_rays()
        sr = {'step': si_, 'op': step,
              'repeat_same_process_step': {'hit': bool(np.array_equal(T1[0], T1b[0])), 'bin': bool(np.array_equal(T1[1], T1b[1]))}}
        for tag, ref_state, ref_poses in (('vs_T0', T0a, poses0), ('vs_prev', prev_state, prev_poses)):
            boxes = [G.aabb(objs, ids, ref_poses, pg['aabb_pad_m']), G.aabb(objs, ids, poses, pg['aabb_pad_m'])]
            rc = G.relation_change(objs, b1.tab, ref_state[0], ref_state[2], T1[0], ref_state[1], T1[1], T1[2], ids, boxes, K)
            r0 = ref_state[0].astype(np.int64); r1 = T1[0].astype(np.int64)
            changed = (r0 != r1) | ((ref_state[1] != T1[1]) & (r0 >= 0))
            send = np.repeat(np.arange(ctx.N), K)
            pobj = b1.tab.POBJ
            inv = np.isin(pobj[send], ids) | ((r0 >= 0) & np.isin(pobj[np.maximum(r0, 0)], ids)) | \
                ((r1 >= 0) & np.isin(pobj[np.maximum(r1, 0)], ids))
            for lo, hi in boxes:
                inv |= G.seg_box(ref_state[2][:, :3].astype(np.float64), ref_state[2][:, 3:].astype(np.float64), lo, hi)
                inv |= G.seg_box(T1[2][:, :3].astype(np.float64), T1[2][:, 3:].astype(np.float64), lo, hi)
            unc = np.nonzero(changed & ~inv)[0]
            cov = np.nonzero(changed & inv)[0]
            sr[tag] = {'relation_change': rc, 'uncovered_idx_count': int(len(unc))}
            pick_c = rng.choice(cov, min(sample_covered, len(cov)), replace=False) if len(cov) else np.zeros(0, np.int64)
            sel = np.concatenate([unc, pick_c]).astype(np.int64)
            if len(sel):
                e1 = A.state_rays_ext(ctx, sel)
                ctx.set_poses(ref_poses)
                e0 = A.state_rays_ext(ctx, sel)
                ctx.set_poses(poses)
                cl = classify(objs, {k: v[:len(unc)] for k, v in e0.items()}, {k: v[:len(unc)] for k, v in e1.items()}, ctx,
                              ref_poses, poses)
                sr[tag]['uncovered_class_counts'] = {c: sum(r['class'] == c for r in cl) for c in sorted({r['class'] for r in cl})}
                sr[tag]['uncovered_diff_counts'] = {k: sum(r['diff'][k] for r in cl) for k in ('hit', 'bin', 'pid_raw', 'front', 'sid',
                                                                                                'prim', 'valid')}
                pairs = {}
                for r_ in cl:
                    kk = f"{r_['obj_T0']} -> {r_['obj_T1']} [{r_['class']}]"
                    pairs[kk] = pairs.get(kk, 0) + 1
                sr[tag]['uncovered_object_pairs'] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:20])
                sr[tag]['uncovered_records'] = cl[:200]
                sr[tag]['uncovered_records_total'] = len(cl)
                clc = classify(objs, {k: v[len(unc):] for k, v in e0.items()}, {k: v[len(unc):] for k, v in e1.items()}, ctx,
                               ref_poses, poses)
                sr[tag]['covered_sample_class_counts'] = {c: sum(r['class'] == c for r in clc) for c in sorted({r['class'] for r in clc})}
                np.savez_compressed(outdir / f'unc_{case}_{edit_id}_s{si_}_{tag}.npz', idx=unc,
                                    **{f'T0_{k}': v[:len(unc)] for k, v in e0.items()}, **{f'T1_{k}': v[:len(unc)] for k, v in e1.items()})
            Q.log(case, edit_id, si_, tag, rc['changed'], rc['uncovered'], sr[tag].get('uncovered_class_counts'))
        prev_state = T1
        rep['steps'].append(sr)
        Q.save_json(outdir / f'diagIII_{case}_{edit_id}.json', rep)
    ctx.set_poses(poses0)
    T0c = ctx.state_rays()
    rep['return_T0_after_sequence'] = {'hit': bool(np.array_equal(T0a[0], T0c[0])), 'bin': bool(np.array_equal(T0a[1], T0c[1]))}
    Q.save_json(outdir / f'diagIII_{case}_{edit_id}.json', rep)
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir'); ap.add_argument('case'); ap.add_argument('edit'); ap.add_argument('--ref', default=None)
    a = ap.parse_args()
    run(a.outdir, a.case, a.edit, a.ref)
