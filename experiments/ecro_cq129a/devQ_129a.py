"""WL129A development smoke of B1-Q (pre-freeze): python devQ_129a.py OUT.json CASE EDIT STEP"""
import sys
import time

import numpy as np

import b1q129a as BQ
import carrier129 as C
import coincide129a as CO
import cq129a as Q
import ctx129 as X
import inval129a as IV
import moduleG129 as G
from diagI_129a import load_objs

K = X.P.S.K


def main(out, case, edit, step):
    pg = G.PROTO['moduleG']
    sc, objs = load_objs(case)
    b1 = C.B1(objs)
    poses0 = C.identity_poses(len(objs))
    delta, L = CO.delta_for(CO.renderer_vertices(objs, poses0))
    T = {}
    t0 = time.perf_counter(); pairs0 = BQ.detect_full(objs, poses0, delta, log=Q.log); T['detect_T0'] = time.perf_counter() - t0
    co0 = BQ.Coincidence(objs, poses0, pairs0, delta)
    ctxH = X.Ctx129(sc, objs, b1, 'B1')
    ctxQ = BQ.CtxQ(sc, objs, b1, co0)
    rep = {'case': case, 'edit': edit, 'delta': delta, 'pairs_T0': int(len(pairs0)), 'MAXP': co0.MAXP, 'co_bytes': co0.nbytes()}
    t0 = time.perf_counter(); H0 = ctxH.state_rays(); T['H_full'] = time.perf_counter() - t0
    t0 = time.perf_counter(); Q0 = ctxQ.state_rays_q(); T['Q_full_first'] = time.perf_counter() - t0
    t0 = time.perf_counter(); Q0b = ctxQ.state_rays_q(); T['Q_full'] = time.perf_counter() - t0
    rep['Q_repeat_T0'] = bool(all(np.array_equal(a, b) for a, b in zip(Q0, Q0b)))
    diff = IV.changed(H0[0], H0[1], Q0[0], Q0[1])
    rep['T0_Q_vs_H'] = {'records_diff': int(diff.sum()), 'seg_maxabs_nondiff': float(np.max(np.abs(H0[2][~diff] - Q0[2][~diff]))),
                        'flag_coincident': int(((Q0[3] & 1) > 0).sum()), 'flag_canon_differs': int(((Q0[3] & 2) > 0).sum()),
                        'flag_residual': int(((Q0[3] & 4) > 0).sum()), 'flag_tie': int(((Q0[3] & 8) > 0).sum())}
    ed = [e for e in pg['edits'][case] if e['id'] == edit][0]
    ids = G.resolve_movers(objs, ed['movers'])
    poses = poses0
    for si_, st in enumerate(ed['steps']):
        prev_poses = poses
        poses = G.compose(poses, ids, st, objs)
        if si_ == step:
            break
    # coincidence at the pose: incremental (static pairs + mover-focused detection) vs full
    tri_obj = np.searchsorted(co0.off, np.arange(co0.off[-1]), side='right') - 1
    focus = np.isin(tri_obj, ids)
    t0 = time.perf_counter()
    stat = pairs0[~(focus[pairs0[:, 0]] | focus[pairs0[:, 1]])]
    dyn = CO.detect(CO.renderer_vertices(objs, poses), [o.F for o in objs], delta, log=Q.log, focus=focus)['pairs']
    pairs1 = np.unique(np.concatenate([stat, dyn]), axis=0) if len(dyn) else stat
    T['detect_incremental'] = time.perf_counter() - t0
    t0 = time.perf_counter(); pairs1f = BQ.detect_full(objs, poses, delta); T['detect_full_T1'] = time.perf_counter() - t0
    rep['pairs_T1_incremental_equals_full'] = bool(np.array_equal(pairs1, pairs1f))
    rep['pairs_T1'] = int(len(pairs1))
    ctxH.set_poses(poses); ctxQ.set_poses(poses); ctxQ.set_coincidence(BQ.Coincidence(objs, poses, pairs1, delta))
    t0 = time.perf_counter(); H1 = ctxH.state_rays(); T['H_full_T1'] = time.perf_counter() - t0
    t0 = time.perf_counter(); Q1 = ctxQ.state_rays_q(); T['Q_full_T1'] = time.perf_counter() - t0
    boxes = [G.aabb(objs, ids, poses0, pg['aabb_pad_m']), G.aabb(objs, ids, poses, pg['aabb_pad_m'])]
    for arm, S0, S1, fl in (('H', H0, H1, None), ('Q', Q0, Q1, Q0[3])):
        inv_f = IV.frozen_rule(b1.tab, K, ids, S0, S1, boxes)
        inv_l, parts = IV.legit_rule(b1.tab, K, ids, S0, boxes, fl)
        a_f, ch = IV.account(S0, S1, inv_f); a_l, _ = IV.account(S0, S1, inv_l)
        rep[arm] = {'frozen_rule': a_f, 'legit_rule': a_l, 'legit_parts': parts}
        if arm == 'Q':
            t0 = time.perf_counter()
            idx = np.nonzero(inv_l)[0]
            part = ctxQ.state_rays_q(idx)
            T['Q_partial'] = time.perf_counter() - t0
            R = [a.copy() for a in S0]
            for a, b in zip(R, part):
                a[idx] = b
            rep['Q_recon'] = {'hit_equal': bool(np.array_equal(R[0], S1[0])), 'bin_equal': bool(np.array_equal(R[1], S1[1])),
                              'seg_equal': bool(np.array_equal(R[2], S1[2])), 'flags_equal': bool(np.array_equal(R[3], S1[3])),
                              'records_diff': int(IV.changed(S1[0], S1[1], R[0], R[1]).sum()),
                              'seg_maxabs': float(np.max(np.abs(R[2] - S1[2])))}
            bd = R[1] != S1[1]
            fd = R[3] != S1[3]
            rep['Q_recon_detail'] = {
                'bin_diff': int(bd.sum()), 'bin_diff_hit_R': np.unique(R[0][bd]).tolist()[:20], 'bin_diff_hit_S1': np.unique(S1[0][bd]).tolist()[:20],
                'bin_diff_invalidated': int((bd & inv_l).sum()), 'bin_diff_S0_eq_R': int((bd & (S0[1] == R[1])).sum()),
                'bin_diff_patch_sender': np.unique(np.nonzero(bd)[0] // K).tolist()[:20],
                'flag_diff': int(fd.sum()), 'flag_diff_bits': {b: int((((R[3] ^ S1[3]) & (1 << b)) > 0).sum()) for b in range(4)},
                'flag_diff_invalidated': int((fd & inv_l).sum()),
                'resid_T1_not_invalidated': int((((S1[3] & 4) > 0) & ~inv_l).sum())}
            rep['Q_T1_flags'] = {'coincident': int(((S1[3] & 1) > 0).sum()), 'canon_differs': int(((S1[3] & 2) > 0).sum()),
                                 'residual': int(((S1[3] & 4) > 0).sum()), 'tie': int(((S1[3] & 8) > 0).sum())}
    rep['timing_s'] = T
    ctxH.set_poses(poses0); ctxQ.set_poses(poses0); ctxQ.set_coincidence(co0)
    Q0c = ctxQ.state_rays_q()
    rep['Q_return_T0_equal'] = bool(all(np.array_equal(a, b) for a, b in zip(Q0, Q0c)))
    Q.save_json(out, rep)
    Q.log(Q.jdump(rep))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
