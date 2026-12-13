"""WL129 patch-support visualisation: per case and camera, the first-hit patch id of B1 and A1 (pixel-centre rays), shading term
and patch area, stored as npz for the reviewer package (no radiance, not evidence).

  python viz129.py RESULTS_ROOT CASE
"""
import json
import sys
from pathlib import Path

import numpy as np

import common129 as CM
import ctx129 as X
import moduleE129 as ME

mi, dr = X.mi, X.dr
F, U = X.P.F, X.P.U
RES = (640, 360)
HOME = Path.home()


def cameras(case):
    if case == 'bmw':
        sv = json.loads((HOME / 'rest_mis118ks/results/smooth_scene_validation.json').read_text())
        cams = list(json.loads(Path(sv['camera_path']).read_text())['cameras'].values())
        return {f'cam{i:02d}': cams[i] for i in (0, 2, 3)}
    if case == 'lr3':
        v = json.loads((HOME / 'rest_high118e/repo/experiments/ecro_high118e/protocol/lr3_development_views.json').read_text())['views']
        return {k: v[k]['cam'] for k in ('LD00', 'LD02')}
    return {'front': {'origin': [0, 1.6, 1.9], 'target': [0, 0.6, -1.0], 'up': [0, 1, 0], 'fov_deg': 75.0},
            'corner': {'origin': [1.8, 2.3, 1.8], 'target': [-0.3, 0.3, -0.5], 'up': [0, 1, 0], 'fov_deg': 70.0}}


def sensor(cam):
    W, H = RES
    return mi.load_dict({'type': 'perspective', 'fov': float(cam['fov_deg']), 'fov_axis': 'x',
                         'to_world': mi.ScalarTransform4f().look_at(origin=cam['origin'], target=cam['target'], up=cam.get('up', [0, 1, 0])),
                         'film': {'type': 'hdrfilm', 'width': W, 'height': H}})


def main(root, case):
    root = Path(root)
    sc, objs, b1, a1 = ME.load_case(case, root)
    out = root / 'viz'; out.mkdir(parents=True, exist_ok=True)
    W, H = RES
    n = W * H
    lane = dr.arange(U, n)
    pos = mi.Point2f((F(lane % W) + 0.5) / W, (F(lane // W) + 0.5) / H)
    arrays = {}
    for tag, cam in cameras(case).items():
        sens = sensor(cam)
        ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
        ray = mi.Ray3f(ray)
        for arm, car in (('B1', b1), ('A1', a1)):
            ctx = X.Ctx129(sc, objs, car, arm)
            si = sc.ray_intersect(ray)
            sid = ctx.shape_id(si)
            pid, front = ctx.patch_of(si, sid, -ray.d)
            shade = dr.abs(dr.dot(si.n, ray.d))
            vals = [pid, shade, si.is_valid(), sid]
            dr.eval(vals); dr.sync_thread()
            arrays[f'{tag}__{arm}__pid'] = np.asarray(vals[0]).reshape(H, W).astype(np.int32)
            arrays[f'{tag}__shade'] = np.asarray(vals[1]).reshape(H, W).astype(np.float32)
            arrays[f'{tag}__sid'] = np.where(np.asarray(vals[2]), np.asarray(vals[3]), -1).reshape(H, W).astype(np.int32)
        arrays['B1__area'] = b1.tab.PAREA; arrays['A1__area'] = a1.tab.PAREA
    CM.save_npz(out / f'viz_{case}.npz', **arrays)
    CM.log(case, 'viz', list(cameras(case)))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
