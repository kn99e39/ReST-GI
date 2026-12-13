"""WL129A cross-process reproducibility (protocol cq129a_v1, experiment VII): python repro129a.py OUT.json CASE

One independent process: carrier tables and T0 coincidence pairs (hash), B1-Historical and B1-Q records at T0, at step 0 of the
case's first edit, back at T0 (rebuilt acceleration structure), and at T0 after a fresh scene load in the same process (a new
scene and acceleration structure). Record hashes use eval129a's canonical form (B1-Q: + persistent residual flag).
"""
import sys
import time

import numpy as np

import cq129a as Q
import b1q129a as BQ
import carrier129 as C
import ctx129 as X
import coincide129a as CO
import diagI_129a as DI
import eval129a as E
import moduleG129 as G

mi, dr = X.mi, X.dr


def states(ctxH, ctxQ):
    H = ctxH.state_rays(); Qs = ctxQ.state_rays_q()
    return {'H': E.rec_hash(H), 'Q': E.rec_hash(Qs, Qs[3]), 'Q_flags_all': E.hashlib.sha256(Qs[3].tobytes()).hexdigest()}


def main(out, case):
    rep = {'case': case, 'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
    sc, objs = DI.load_objs(case)
    b1 = C.B1(objs)
    poses0 = C.identity_poses(len(objs))
    delta, _ = CO.delta_for(CO.renderer_vertices(objs, poses0))
    pairs0 = BQ.detect_full(objs, poses0, delta)
    rep['tables_pairs_hash'] = E.tab_hash(b1.tab, pairs0)
    co0 = BQ.Coincidence(objs, poses0, pairs0, delta)
    ctxH = X.Ctx129(sc, objs, b1, 'B1'); ctxQ = BQ.CtxQ(sc, objs, b1, co0)
    rep['T0'] = states(ctxH, ctxQ)
    ed = E.edits_for(case)[0]
    ids = G.resolve_movers(objs, ed['movers'])
    poses = G.compose(poses0, ids, ed['steps'][0], objs)
    pf = BQ.detect_full(objs, poses, delta)
    rep['step0_pairs_hash'] = E.hashlib.sha256(np.ascontiguousarray(pf).tobytes()).hexdigest()
    ctxH.set_poses(poses); ctxQ.set_poses(poses); ctxQ.set_coincidence(BQ.Coincidence(objs, poses, pf, delta))
    rep['step0'] = states(ctxH, ctxQ)
    ctxH.set_poses(poses0); ctxQ.set_poses(poses0); ctxQ.set_coincidence(co0)
    rep['T0_return'] = states(ctxH, ctxQ)
    del ctxH, ctxQ
    sc2, objs2 = DI.load_objs(case)
    b1b = C.B1(objs2)
    pairs2 = BQ.detect_full(objs2, poses0, delta)
    rep['reload_tables_pairs_hash'] = E.tab_hash(b1b.tab, pairs2)
    ctxH2 = X.Ctx129(sc2, objs2, b1b, 'B1'); ctxQ2 = BQ.CtxQ(sc2, objs2, b1b, BQ.Coincidence(objs2, poses0, pairs2, delta))
    rep['T0_reload'] = states(ctxH2, ctxQ2)
    rep['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    Q.save_json(out, rep)
    Q.log(Q.jdump(rep))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
