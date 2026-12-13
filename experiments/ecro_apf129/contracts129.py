"""WL129 contracts C1 / C4 / C5 / C6 on a case's frozen carriers (B1 and A1), plus allocation statistics.

  python contracts129.py OUT CASE

C1  coverage per object and side, per-triangle ownership, piece object consistency, piece-interior lookup round trip (CPU),
    GPU lookup = CPU lookup, connected components per patch (reported)
C4  area identities (relative tolerance protocol.contracts.area_rel_tol); patch area = sum of its pieces
C5  N_P equal, N_R = N_P * 512 equal, N_F = N_P * 64 * 3 equal; partition metadata bytes per arm
C6  one relation record layout (sender patch, sender point, direction, receiver patch, receiver point, weight) for every arm
A1 also: max normal deviation of a patch (cone constraint), refine / coarsen counts against B1 per object.
"""
import json
import sys
from pathlib import Path

import numpy as np

import analysis129 as AN
import carrier129 as C
import common129 as CM
import ctx129 as X
import moduleE129 as ME
import stageA129 as SA
import tests129 as TS

PROTO = ME.PROTO


def relation_record(ctx, n=4096, seed=129030):
    """C6: a sample of relation records r = (i, x_i, w_i, j, x_j, w_r) from the native relation of a context."""
    hit, bh, seg = ctx.state_rays()
    rng = np.random.default_rng(seed)
    K = X.P.S.K
    idx = rng.choice(len(hit), n, replace=False)
    i = idx // K
    o, e = seg[idx, :3], seg[idx, 3:]
    w = (e - o) / np.maximum(np.linalg.norm(e - o, axis=1, keepdims=True), 1e-30)
    return {'fields': ['i', 'x_i', 'omega_i', 'j', 'x_j', 'w_r'], 'n': int(n),
            'shapes': {'i': list(i.shape), 'x_i': list(o.shape), 'omega_i': list(w.shape), 'j': list(hit[idx].shape),
                       'x_j': list(e.shape)}, 'hit_frac': float(np.mean(hit[idx] >= 0))}


def run(out, case):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sc, objs, b1, a1 = ME.load_case(case, out.parent)
    rng = np.random.default_rng(129031)
    tol = PROTO['contracts']['area_rel_tol']
    rep = {'case': case, 'N_B1': int(b1.tab.N), 'N_A1': int(a1.tab.N)}
    b0meta = int(sum(getattr(b1.geom, k).nbytes for k in ('KEYS', 'KFRONT', 'KBACK', 'FACE_CLS')))
    for arm, car in (('B1', b1), ('A1', a1)):
        cov = TS.coverage(objs, car.tab)
        rt = TS.roundtrip(objs, car, car.tab, rng)
        ctx = X.Ctx129(sc, objs, car, arm)
        gl = SA.gpu_lookup_check(ctx, car, n=1 << 20, seed=129032)
        st, per = AN.alloc_stats(objs, car.tab)
        c1 = (cov['side1_max_rel_area_err'] <= tol and cov['side-1_max_rel_area_err'] <= tol and cov['triangle_max_rel_area_err'] <= tol
              and cov['piece_object_consistent'] and rt[1] == 0 and gl['disagree'] == 0)
        rep[arm] = dict(coverage=cov, roundtrip=dict(agree=rt[0], disagree=rt[1], points=rt[2]), gpu_lookup=gl, alloc=st,
                        C1_pass=bool(c1), C4_pass=bool(cov['patch_area_matches_pieces'] <= tol and cov['triangle_max_rel_area_err'] <= tol),
                        relation_record=relation_record(ctx))
        CM.save_npz(out / f'contracts_{case}_{arm}_patch.npz', area=car.tab.PAREA, obj=car.tab.POBJ, side=car.tab.PSIDE, pc=car.tab.PC,
                    pn=car.tab.PN, **per)
    rep['A1']['max_normal_dev_deg_max'] = float(np.max(np.load(out / f'contracts_{case}_A1_patch.npz')['dev']))
    rep['A1']['cone_pass'] = bool(rep['A1']['max_normal_dev_deg_max'] <= C.A1Config().cone_deg + 1e-6)
    pb = np.bincount(b1.tab.POBJ, minlength=len(objs)); pa = np.bincount(a1.tab.POBJ, minlength=len(objs))
    rep['refine_coarsen'] = {'objects_refined': int((pa > pb).sum()), 'objects_coarsened': int((pa < pb).sum()),
                             'objects_equal': int((pa == pb).sum())}
    rep['C5'] = {'N_P_equal': bool(b1.tab.N == a1.tab.N), 'N_R': int(b1.tab.N * X.P.S.K), 'N_F': int(b1.tab.N * 64 * 3),
                 'metadata_bytes': {'B1_key_tables': b0meta, 'A1_tree': int(a1.metadata_bytes())}}
    rep['C5_pass'] = rep['C5']['N_P_equal']
    CM.save_json(out / f'contracts_{case}.json', rep)
    CM.log(case, json.dumps({a: (rep[a]['C1_pass'], rep[a]['C4_pass']) for a in ('B1', 'A1')}), rep['refine_coarsen'])
    return rep


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
