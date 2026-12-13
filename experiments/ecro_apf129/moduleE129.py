"""WL129 Module E on a held-out case at one pose: common-domain coupling operator evaluation of B1, A1 and the R-Control relation
placements (on the B1 support), with per-query error vectors for paired bootstrap.

  python moduleE129.py OUT CASE [--edit EDIT_ID]     CASE in H1 H2 H3 bmw lr3 (or D1 D2 for the pipeline smoke)

Precision, seeds and fields are read from the frozen protocol (protocol/apf129.json).
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X
import eval129 as E
import scenes129 as SC

mi, dr = X.mi, X.dr
HERE = Path(__file__).resolve().parent
PROTO = json.loads((HERE / 'protocol' / 'apf129.json').read_text())
CASE_INDEX = {'D1': 90, 'D2': 91, 'H1': 1, 'H2': 2, 'H3': 3, 'bmw': 4, 'lr3': 5}


def load_case(case, work):
    """Scene, objects and the frozen carriers (B1 built here; A1 from the frozen build if present, else built with the frozen
    config at the B1 count)."""
    if case in CM.SCENES:
        _, sc = CM.load(case)
    else:
        d, _ = SC.fixture(case, Path(work) / 'scenes')
        sc = mi.load_dict(d, optimize=False)
    objs = C.objects_from_scene(sc, mi)
    b1 = C.B1(objs)
    pk = Path(work) / 'carriers' / f'A1_{case}.pkl'
    if pk.exists():
        with open(pk, 'rb') as f:
            a1 = pickle.load(f)
    else:
        cfg = C.A1Config(**PROTO['A1']['config'])
        a1 = C.A1(objs, b1.tab.N, lambda so, sx, sn: X.coupling_length(sc, so, sx, sn, objs, cfg), cfg, log=CM.log)
        pk.parent.mkdir(parents=True, exist_ok=True)
        with open(pk, 'wb') as f:
            pickle.dump(a1, f, protocol=4)
    assert a1.tab.N == b1.tab.N, (a1.tab.N, b1.tab.N)
    return sc, objs, b1, a1


def fields_for(case, Q):
    pe = PROTO['moduleE']
    out = [E.Uniform(), E.Lobe(pe['lobe_dir'], pe['lobe_kappa']), E.Physical()]
    for k in range(pe['n_spots']):
        f = E.Spot(Q['x'][k], pe['spot_sigma_m'])
        f.name = f'spot{k}'
        out.append(f)
    return out


def run(out, case, poses=None, tag='T0', work=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pe = PROTO['moduleE']
    ci = CASE_INDEX[case]
    seeds = {k: v + 1000 * ci for k, v in PROTO['seeds'].items() if isinstance(v, int)}
    T = CM.Timer()
    with T('load_carriers'):
        sc, objs, b1, a1 = load_case(case, work or out.parent)
    Q = E.make_queries(objs, pe['Q'], seeds['queries'])
    fields = fields_for(case, Q)
    R, S_, kd = pe['R_ref'], pe['S_proj'], pe['kappa_dense']
    ctxs = {'B1': X.Ctx129(sc, objs, b1, 'B1'), 'A1': X.Ctx129(sc, objs, a1, 'A1')}
    if poses is not None:
        for c in ctxs.values():
            c.set_poses(poses)
    cur = ctxs['B1'].poser.poses
    xw, nw, Tq, Bq = E.world_queries(Q, cur)
    frames_q = (Tq, Bq, nw)
    arrays = {}
    rep = dict(case=case, tag=tag, N=int(b1.tab.N), Q=int(pe['Q']), R=R, S=S_, kappa_dense=kd,
               fields=[f.name for f in fields], arms={})
    ref_keep = {}
    for arm, car in (('B1', b1), ('A1', a1)):
        ctx = ctxs[arm]
        E.install_hasback(ctx)
        tabw = C.transform_tables(car.tab, objs, cur)
        qpatch = car.lookup_np(objs, Q['obj'], Q['tri'], Q['x'], Q['side'] > 0)
        frames_p = (tabw.PT, tabw.PB, tabw.PN)
        up = np.unique(qpatch[qpatch >= 0])
        with T(f'{arm}_proj'):
            proj = {f.name: E.project(ctx, f, S_, seeds['projection']) for f in fields}
        tables = [proj[f.name] for f in fields]
        relations = {'native': E.native_offsets()}
        if arm == 'B1':
            for kind in PROTO['R_control']['kinds']:
                relations[f'R_{kind}'] = E.control_offsets(kind, car.tab.N, seeds['rcontrol'] + PROTO['R_control']['kinds'].index(kind))
        with T(f'{arm}_relations'):
            E1 = {}
            for rn, off in relations.items():
                h, b, z = E.relation(ctx, E.S.KAPPA, off)
                E1[rn] = [E.gather(h, b, z, E.S.KAPPA, t) for t in tables]
                if rn == 'native':
                    hit_native = h
            E1d = E.relation_E1(ctx, kd, seeds['dense'], tables, pids=up)
        rep['arms'][arm] = dict(n_query_patches=int(len(up)), query_without_patch=int((qpatch < 0).sum()),
                                relation_miss_or_nopatch=float(np.mean(hit_native < 0)))
        for fi, f in enumerate(fields):
            ctx.proj_tables = {'proj': X.P.fl(proj[f.name].astype(np.float32).ravel())}
            with T(f'{arm}_ref_{f.name}'):
                ref = E.reference(ctx, f, xw, frames_q, R, seeds['reference'] + fi)
            if f.name in ref_keep:
                d_ = float(np.abs(ref_keep[f.name] - ref['ref']).max() / max(np.abs(ref_keep[f.name]).max(), 1e-30))
                rep.setdefault('crn_ref_max_rel_diff', {})[f.name] = d_       # float64 atomic scatter order only
                assert d_ < 1e-9, f'reference differs between arms (CRN broken): {d_}'
            else:
                ref_keep[f.name] = ref['ref']
            r_ref = ref['ref'].mean(0); r_proj = ref['proj'].mean(0)
            dense = np.zeros(tables[fi].shape); dense[up] = E1d[fi]
            den = E.readout(dense, qpatch, frames_q, frames_p)
            arrays[f'{f.name}__ref_q'] = r_ref.sum((1, 2))
            arrays[f'{f.name}__refnoise_q'] = np.abs(ref['ref'][0] - ref['ref'][1]).sum((1, 2)) / 2
            for rn in relations:
                name = arm if rn == 'native' else rn
                nat = E.readout(E1[rn][fi], qpatch, frames_q, frames_p)
                arrays[f'{f.name}__{name}__total_q'] = np.abs(nat - r_ref).sum((1, 2))
                arrays[f'{f.name}__{name}__relation_q'] = np.abs(nat - den).sum((1, 2))
                arrays[f'{f.name}__{name}__signed_q'] = (nat - r_ref).sum((1, 2))
            arrays[f'{f.name}__{arm}__readout_q'] = np.abs(den - r_proj).sum((1, 2))
            arrays[f'{f.name}__{arm}__projection_q'] = np.abs(r_proj - r_ref).sum((1, 2))
    rep['timing_s'] = T.t
    rep['summary'] = summarize(arrays, [f.name for f in fields], ['B1', 'A1'] + [f'R_{k}' for k in PROTO['R_control']['kinds']])
    CM.save_npz(out / f'E_{case}_{tag}.npz', **arrays)
    CM.save_json(out / f'E_{case}_{tag}.json', rep)
    return rep


def summarize(a, fields, arms):
    s = {}
    for f in fields:
        tot = a[f'{f}__ref_q'].sum()
        s[f] = {'ref_noise_l1': float(a[f'{f}__refnoise_q'].sum() / tot)}
        for arm in arms:
            k = f'{f}__{arm}__total_q'
            if k not in a:
                continue
            d = {'total_l1': float(a[k].sum() / tot), 'relation_l1': float(a[f'{f}__{arm}__relation_q'].sum() / tot),
                 'bias': float(a[f'{f}__{arm}__signed_q'].sum() / tot)}
            for c in ('readout', 'projection'):
                kk = f'{f}__{arm}__{c}_q'
                if kk in a:
                    d[f'{c}_l1'] = float(a[kk].sum() / tot)
            s[f][arm] = d
    return s


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('case')
    a = ap.parse_args()
    run(a.out, a.case)
