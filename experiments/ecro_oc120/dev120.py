"""WL120 development smoke (not evidence; development seeds only): camera pass with recorded class-2 reads on a fixture-view at low
spp, WL119B probes (pt, SA_coarse_m1) and the OCQ engine (pt120, ocq_x, S levels, a first-order map), with ROI sums and timings.

  python dev120.py FIX CAM SPP [maplevel m order]
"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer120 as T  # noqa: E402
import corr120 as CR  # noqa: E402
import common_b as CB  # noqa: E402
import common_d01 as C  # noqa: E402

DEV_SEED = 1209000000      # development seed base (primary seeds use 1201...)


def main():
    fix, cam, spp = sys.argv[1], sys.argv[2], int(sys.argv[3])
    lev, m, order = (int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1, 1, 1)
    root = Path.home() / 'rest_oc120' / 'devlens'
    root.mkdir(parents=True, exist_ok=True)
    cfg = CB.FIX[fix]
    t0 = time.perf_counter()
    ctx = T.Ctx120(cfg, cam, 256, root=str(root))
    t1 = time.perf_counter()
    o = ctx.camera_b(spp, DEV_SEED + 1, record='c2', chunk=min(spp, 32))
    t2 = time.perf_counter()
    rd = o['reads']
    print(f'init {t1 - t0:.1f}s camera {t2 - t1:.1f}s reads {len(rd["pix"])} cls2 {(rd["cls"] == 2).sum()}', flush=True)
    variants = [('pt', 1, 1, 'pt', 2), ('SA_coarse_m1', 1, 1, 'SA', 2)] if ctx.obj_sphere else [('pt', 1, 1, 'pt', 2)]
    gridded = ctx.obj_sphere or ctx.obj_lens
    pr = ctx.probe_reads(rd, variants, DEV_SEED + 2, K=4) if gridded else {}
    t3 = time.perf_counter()
    maps = []
    if gridded:
        cmap = CR.CorrMap(ctx, ctx.ior, lev, m, order=order)
        maps = [(f'm{order}_L{lev}_m{m}', cmap, None, None, (1,))]
        print(f'map bytes {cmap.nbytes} valid {cmap.valid_frac:.3f} build {cmap.build_s:.1f}s', flush=True)
    t4 = time.perf_counter()
    print(f'probe_reads {t3 - t2:.1f}s', flush=True)
    oc, diag, _ = ctx.ocq_reads(rd, DEV_SEED + 3, K=4, levels=(1, 2, 4), maps=maps)
    t5 = time.perf_counter()
    print(f'ocq_reads {t5 - t4:.1f}s diag ' + json.dumps({k: round(v, 4) for k, v in diag.items()}), flush=True)
    cls, P = ctx.masks()
    R = CB.rois(cls, P, cfg)
    allv = {**{k: v['img'] for k, v in pr.items()}, **{k: v['img'] for k, v in oc.items()}}
    for roi in ('receiver', 'floor_caustic', 'ceiling', 'floor_near', 'walls', 'focal', 'annulus'):
        if roi not in R or R[roi].sum() < 64:
            continue
        msk = R[roi]
        line = [f'{roi:14s} n={int(msk.sum()):6d}']
        ref = allv['pt' if 'pt' in allv else 'pt120'][msk].sum()
        for k, img in allv.items():
            s = img[msk].sum()
            line.append(f'{k}={s / max(ref, 1e-30):.4f}')
        print('  '.join(line), flush=True)
    np.savez_compressed(root / f'dev_{fix}_{cam}_{spp}.npz', **{k: v.astype(np.float32) for k, v in allv.items()})
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
    import os
    os._exit(0)
