"""WL129 development driver (designated development fixtures only): end-to-end smoke of Module E on D1 / D2, precision sizing.

  python dev129.py OUT FIXTURE [R_ref S_proj kappa_dense Q]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X
import eval129 as E
import scenes129 as SC

mi, dr = X.mi, X.dr


def build(scene_name, outdir):
    d, meta = SC.fixture(scene_name, outdir)
    sc = mi.load_dict(d, optimize=False)
    objs = C.objects_from_scene(sc, mi)
    return sc, objs, meta


def carriers(sc, objs, cfg=None):
    b1 = C.B1(objs)
    cfg = cfg or C.A1Config()
    a1 = C.A1(objs, b1.tab.N, lambda so, sx, sn: X.coupling_length(sc, so, sx, sn, objs, cfg), cfg, log=CM.log)
    return b1, a1


def evaluate(sc, objs, car, kind, fields, Q, R, S_, kd, seed):
    ctx = X.Ctx129(sc, objs, car, kind)
    E.install_hasback(ctx)
    T = CM.Timer()
    tabw = C.transform_tables(car.tab, objs, ctx.poser.poses) if kind != 'B0' else C.tables_from_meshgeom(car.geom)
    qpatch = car.lookup_np(objs, Q['obj'], Q['tri'], Q['x'], Q['side'] > 0)
    xw, nw, Tq, Bq = E.world_queries(Q, ctx.poser.poses)
    frames_q = (Tq, Bq, nw)
    frames_p = (tabw.PT, tabw.PB, tabw.PN)
    res = {}
    with T('relation_native'):
        h, b, z = E.relation(ctx, S.KAPPA, E.native_offsets())
    up = np.unique(qpatch[qpatch >= 0])
    rng = np.random.default_rng(seed)
    with T('relation_dense'):
        off = rng.random((4, len(up), E.NB * kd)).astype(np.float32)
        hd, bd, zd = E.relation(ctx, kd, off, pids=up)
    proj = {}
    for f in fields:
        with T(f'proj_{f.name}'):
            proj[f.name] = E.project(ctx, f, S_, seed + 11)
    for f in fields:
        ctx.proj_tables = {'proj': X.P.fl(proj[f.name].astype(np.float32).ravel())}
        with T(f'ref_{f.name}'):
            ref = E.reference(ctx, f, xw, frames_q, R, seed + 23)
        E1n = E.gather(h, b, z, S.KAPPA, proj[f.name])
        E1d_ = E.gather(hd, bd, zd, kd, proj[f.name])
        E1d = np.zeros_like(E1n); E1d[up] = E1d_
        nat = E.readout(E1n, qpatch, frames_q, frames_p)
        den = E.readout(E1d, qpatch, frames_q, frames_p)
        r_ref = ref['ref'].mean(0); r_proj = ref['proj'].mean(0)
        tot = r_ref.sum()
        m = lambda a: float(np.abs(a).sum() / tot)
        res[f.name] = dict(total_l1=m(nat - r_ref), relation_l1=m(nat - den), readout_l1=m(den - r_proj), projection_l1=m(r_proj - r_ref),
                           bias=float((nat - r_ref).sum() / tot), ref_noise_l1=m(ref['ref'][0] - ref['ref'][1]) / 2,
                           proj_noise_l1=m(ref['proj'][0] - ref['proj'][1]) / 2,
                           irr_total_l1=float(np.abs(nat.sum(1) - r_ref.sum(1)).sum() / tot))
    res['timing_s'] = T.t
    res['N'] = int(car.tab.N)
    return res


S = E.S


def main(out, name, R=64, S_=64, kd=64, nq=4096):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sc, objs, meta = build(name, out / 'scenes')
    T = CM.Timer()
    with T('carriers'):
        b1, a1 = carriers(sc, objs)
    Q = E.make_queries(objs, nq, 129100)
    cen = Q['x'][0]
    fields = [E.Uniform(), E.Spot(cen, 0.1), E.Lobe((0.3, 0.8, 0.5), 100.0), E.Physical()]
    rep = {'fixture': name, 'N': int(b1.tab.N), 'A1_N': int(a1.tab.N), 'R': R, 'S': S_, 'kd': kd, 'Q': nq, 'timing': T.t}
    for kind, car in (('B1', b1), ('A1', a1)):
        rep[kind] = evaluate(sc, objs, car, kind, fields, Q, R, S_, kd, 129200)
        CM.log(kind, json.dumps(rep[kind])[:2000])
    CM.save_json(out / f'dev_{name}.json', rep)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], *(int(x) for x in a[3:]))
