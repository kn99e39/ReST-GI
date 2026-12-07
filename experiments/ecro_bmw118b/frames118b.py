"""WL118B frames at the six Blender cameras (640 x 360), for the reviewer package:

  ref_pt     pt114a-semantics physical reference (the transport ECRO is trained to reproduce: glass ends a path, no emission at
             hits / misses), camera events 1..96 with NEE on the scene's emitter (SceneLights(64)); trace_deep 'cam' mode run as
             the fast118b symbolic loop; components by camera event bucket (e1, e2, h = 3..6, c7_12, ..., c49_96)
  ecro       the WL117 / WL115 ECRO runtime frame (lr3_r115.LR3.frame9: e1 + e2 by NEE, hl = learned table read at the
             event-2 vertex) with the table of the collapsed VDEN probe checkpoint (12 full-spp items, 700 steps), divided by
             its target unit k

Before rendering, the symbolic 'cam' loop is checked against the original Python loop on camera 0 at 8 spp (bit identity).
Resumable per camera.

    python frames118b.py <scene.xml> <export_bmw118b.json> <data_root> <checkpoint_dir> <out_dir> [ref_spp] [ecro_spp]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_rep115'))
import gen118b  # noqa: E402,F401  (env117, optimize=False, fast118b installed)
import fast118b  # noqa: E402
import lr3_r115 as L3  # noqa: E402

P, mi, dr = L3.P, L3.mi, L3.dr
RES = (640, 360)
KSTAR = 96
REF_B = int(os.environ.get('WL118B_REF_B', 64))      # spp per launch (8 left the GPU at ~20 % load; 64: 3.6x / 7.7x faster)
ECRO_B = int(os.environ.get('WL118B_ECRO_B', 64))


def ref_deep(lr, cam, spp, seed, b=8):
    W, H = RES
    n = W * H
    sens = L3.sensor(cam, RES)
    acc = {}
    for launch, done in enumerate(range(0, spp, b)):
        bb = min(b, spp - done)
        sd = dr.opaque(mi.UInt64, L3.launch_seed(seed, launch))
        rng = mi.PCG32(size=n * bb, initstate=sd, initseq=mi.UInt64(0))
        ray, pix = lr.gen_rays(sens, RES, bb, rng)
        out, _ = lr.ctx.trace_deep(ray, rng, lr.L, 'cam', KSTAR, pix, n)
        for k, v in out.items():
            acc[k] = acc.get(k, 0.) + v
    dr.flush_malloc_cache()
    return {k: (v / spp).reshape(H, W) for k, v in acc.items()}


def stack(d, name):
    return np.stack([d.get(f'{name}{c}', np.zeros((RES[1], RES[0]))) for c in range(3)], -1)


def main(xml, export_json, data_root, ckpt, out, ref_spp=4096, ecro_spp=1024):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ref_spp, ecro_spp = int(ref_spp), int(ecro_spp)
    cams = list(json.loads(Path(export_json).read_text())['cameras'].items())
    lr = L3.LR3(xml)
    k = json.loads((Path(ckpt) / 'calibration118b.json').read_text())['k']
    B, s = L3.LR3.table_from_checkpoint(lr.ctx, Path(ckpt), Path(data_root))
    lr.set_table(B / k)
    meta = {'checkpoint': str(ckpt), 'k': k, 'table_max': float((B / k).max()), 'table_mean': float((B / k).mean()),
            'ref_spp': ref_spp, 'ecro_spp': ecro_spp, 'cameras': [c for c, _ in cams]}
    vf = out / 'loop_identity_cam_mode.json'
    if not vf.exists():
        rec = {}
        for name, f in (('orig', fast118b._ORIG), ('sym', fast118b.trace_deep_sym)):
            P.Ctx.trace_deep = f
            t0 = time.perf_counter(); rec[name] = (ref_deep(lr, cams[0][1], 8, 99), time.perf_counter() - t0)
        fast118b.install()
        a, b_ = rec['orig'][0], rec['sym'][0]
        res = {n: float(np.abs(a[n] - b_[n]).sum() / max(np.abs(a[n]).sum(), 1e-30)) for n in a}
        vf.write_text(json.dumps({'rel_l1_by_bucket': res, 'same_keys': sorted(a) == sorted(b_), 't_orig': rec['orig'][1],
                                  't_sym': rec['sym'][1]}, indent=1))
        print('IDENTITY', res, flush=True)
    for ci, (name, cam) in enumerate(cams):
        fn = out / f'frames_{ci:02d}.npz'
        if fn.exists():
            continue
        t0 = time.perf_counter()
        ref = ref_deep(lr, cam, ref_spp, 118_500 + ci, b=REF_B)
        t1 = time.perf_counter()
        e9 = lr.frame9(cam, RES, ecro_spp, 118_600 + ci, b=ECRO_B)
        t2 = time.perf_counter()
        buckets = {n: stack(ref, n) for n in P.CAM_NAMES if f'{n}0' in ref}
        np.savez(fn, camera=name, **{f'ref_{n}': v.astype(np.float32) for n, v in buckets.items()},
                 ecro_e1=e9[0:3].transpose(1, 2, 0).astype(np.float32), ecro_e2=e9[3:6].transpose(1, 2, 0).astype(np.float32),
                 ecro_hl=e9[6:9].transpose(1, 2, 0).astype(np.float32), ref_seconds=t1 - t0, ecro_seconds=t2 - t1)
        print('FRAMES', ci, name, 'ref %.1f s' % (t1 - t0), 'ecro %.1f s' % (t2 - t1), flush=True)
    (out / 'frames_meta.json').write_text(json.dumps(meta, indent=1))
    print('FRAMES_COMPLETE', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
