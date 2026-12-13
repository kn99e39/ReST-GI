"""WL129 Module F: physical oracle transport on BMW27 smooth NoGlass (WL118K-S frozen pipeline) for the B1 and A1 carriers.

Per arm: the four WL118J Balance-MIS opaque tables (512 proposals per slot, WL118K-S seeds 1973000000 + replica) are built on the
arm's patches; the camera higher-order readout (WL118K readout, WL118K-S seeds 1974000000 + 10000 view + r) is compared with the
qualified partition-independent WL118K-S references and region masks through the frozen WL118K comparison (scales 1 / 4 / 16).
B1 equals B0 at T0, so its tables and readouts must reproduce the WL118K-S files bit for bit (authentication).

  python moduleF129.py OUT [--arms B1 A1]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X

HOME = Path.home()
KS_ROOT = HOME / 'rest_mis118ks/results'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ecro_mis118ks'))
sys.path.insert(0, str(HOME / 'rest_mis118j'))
import evidence118ks as KS  # noqa: E402
from evidence118k import (CAMERAS, HIGH, T, combine, comparison, load_npz, readout)  # noqa: E402
from qualify118k import digest, load  # noqa: E402

mi = X.mi
PILOTS = (128, 384, 1024)


def references(view):
    """The retained WL118K-S reference replicas (all tiers present), combined per replica."""
    d = KS_ROOT / 'smooth_opaque' / f'cam{view:02d}'
    banks = []
    for r in range(4):
        rows = []
        for tier in range(3):
            p = d / f'reference_t{tier}_r{r}.npz'
            if p.exists():
                rows.append(load_npz(p))
        banks.append(rows)
    reps = [combine(b) for b in banks]
    return np.stack([sum(a[k] for k in HIGH) for a in reps]), [[int(x['spp']) for x in b] for b in banks]


def main(out, arms):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    scene = load(KS_ROOT / 'smooth_scene_validation.json')
    path = Path(scene['smooth_path'])
    assert digest(path) == scene['smooth_xml_sha256'] == CM.SCENE_SHA['bmw'], 'scene differs from the WL129 bmw scene'
    cams = list(load(Path(scene['camera_path']))['cameras'].values())
    lr = T.L3.LR3(str(path))
    objs = C.objects_from_scene(lr.scene, mi)
    rep = {'scene_sha256': scene['smooth_xml_sha256'], 'arms': {}}
    for arm in arms:
        if arm == 'B1':
            car = C.B1(objs)
        else:
            with open(out.parent / 'carriers' / 'A1_bmw.pkl', 'rb') as f:
                car = pickle.load(f)
        ctx = X.Ctx129(lr.scene, objs, car, arm)
        lr.ctx = ctx; lr.N = ctx.N
        od = out / arm; od.mkdir(exist_ok=True)
        KS.build_tables(lr, od)
        tables, info = {}, []
        for i in range(4):
            z = load_npz(od / f'table_{i}.npz')
            for tag, key in (('high', 'native'), ('single', 'f2')):
                tables[f'{tag}{i}'] = T.native_table(lr, z[key])
            info.append(dict(sha256=digest(od / f'table_{i}.npz'), seed=int(z['seed']), spp=int(z['spp']),
                             empty_slots=int((z['counts'] == 0).sum()), seconds=float(z['seconds'])))
            if arm == 'B1':
                h = load_npz(KS_ROOT / 'smooth_opaque' / f'table_{i}.npz')
                info[-1]['equals_WL118KS'] = bool(np.array_equal(h['native'], z['native']) and np.array_equal(h['counts'], z['counts']))
        ar = {'tables': info, 'cameras': {}}
        for v in CAMERAS:
            dst = od / f'cam{v:02d}'; dst.mkdir(exist_ok=True)
            parts = [readout(lr, cams[v], tables, 1974000000 + 10000 * v + r, dst / f'readout{r}.npz') for r in range(4)]
            if arm == 'B1':
                ident = []
                for r in range(4):
                    h = load_npz(KS_ROOT / 'smooth_opaque' / f'cam{v:02d}' / f'readout{r}.npz')
                    ident.append(bool(all(np.array_equal(h[k], parts[r][k]) for k in h if k.startswith(('high', 'single', 'e1', 'e2')))))
            high, spp = references(v)
            masks = load_npz(KS_ROOT / 'smooth_opaque' / f'regions_cam{v:02d}.npz')
            scores, oracle = comparison(high, parts, masks)
            ar['cameras'][v] = dict(regions=scores, reference_spp_per_replica=spp,
                                    readout_equals_WL118KS=ident if arm == 'B1' else None)
            T.save(dst / 'maps.npz', ref_high=high.mean(0).astype(np.float32), oracle_high=oracle.mean((0, 1)).astype(np.float32))
            CM.log(arm, v, json.dumps({s: round(scores['full'][s]['relative_l1'], 4) for s in (1, 4, 16)}))
        rep['arms'][arm] = ar
        CM.save_json(out / 'F_bmw.json', rep)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--arms', nargs='+', default=['B1', 'A1'])
    a = ap.parse_args()
    main(a.out, a.arms)
