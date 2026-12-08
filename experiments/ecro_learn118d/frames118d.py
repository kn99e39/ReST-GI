"""WL118D Stage A2 precision controls for the BMW27 oracle comparison (scene emitter, six WL118B cameras, 640 x 360).

Unchanged estimators (frames118c / frames118b / lr3_r115, env117 stack): only budgets and seeds are new.
  reference   frames118b.ref_deep (pt114a transport semantics, camera events 1-96), extra halves h = 2..7 of ref_half_spp each
              (seed 1_184_600_000 + 20 h + ci); halves 0 / 1 are WL118C Amendment 1's (seeds 118_500 + 20 h + ci), linked
  oracle      field_deep(SceneLights(64)) full depth (f2 + fh + deep buckets <= K* = 96, frames118c.oracle's sum), replicas
              r = 0..R-1 of oracle_spp each (seed 1_184_500_000 + r), stored per replica; tables T_A = mean of replicas 0..R/2-1,
              T_B = mean of replicas R/2..R-1 (independent)
  readout     lr3_r115.LR3.frame9 (runtime frame: e1, e2 by NEE, hl = table read at the event-2 vertex) for tables
              O512 (WL118C Amendment 1 oracle_table.npz, 2 x 256 spp), T_A and T_B, camera halves q = 0..Q-1 of cam_half_spp each
              (seed 1_184_700_000 + 20 q + ci; the SAME camera samples for every table, so readout differences between tables
              are table noise only; the readout is linear in the table)
  groups      NG = 8 independent group tables G_g = mean of replicas g R/8 .. (g + 1) R/8 - 1, each read out once with its own
              camera samples (cam_half_spp, seed 1_184_800_000 + 20 g + ci) and paired with reference half h = g: 8 fully
              independent (table, camera, reference) differences give the bias standard error (7 degrees of freedom)

    python frames118d.py <scene.xml> <export.json> <data_root> <amd1_frames_dir> <out> <ref_half_spp> <n_ref_halves>
                         <oracle_spp> <oracle_replicas> <cam_half_spp> <cam_halves>
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_bmw118b')); sys.path.insert(0, str(HERE.parent / 'ecro_rep115'))
import gen118b  # noqa: E402,F401
import frames118b as FB  # noqa: E402
import lr3_r115 as L3  # noqa: E402

P = L3.P
RES = FB.RES
KSTAR = 96


def oracle_replica(ctx, spp, seed):
    fd, cnt = ctx.field_deep(P.SceneLights(64), spp, seed, KSTAR - 1, b=16)
    F = fd['f2'] + fd['fh'] + sum((fd[n] for n in P.deep_through(KSTAR) if n in fd), np.zeros_like(fd['fh']))
    return F.astype(np.float32), cnt


def savez_atomic(fn, **kw):
    tmp = str(fn) + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **kw)
    os.replace(tmp, fn)


NG = 8


def main(xml, export_json, data_root, amd1, out, ref_half_spp, n_ref_halves, oracle_spp, oracle_replicas, cam_half_spp, cam_halves):
    out, amd1 = Path(out), Path(amd1); out.mkdir(parents=True, exist_ok=True)
    ref_half_spp, n_ref_halves, oracle_spp, R = int(ref_half_spp), int(n_ref_halves), int(oracle_spp), int(oracle_replicas)
    cam_half_spp, Q = int(cam_half_spp), int(cam_halves)
    cams = list(json.loads(Path(export_json).read_text())['cameras'].items())
    lr = L3.LR3(xml)
    meta_p = out / 'frames118d_meta.json'
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {'cameras': [c for c, _ in cams]}
    meta.update(ref_half_spp=ref_half_spp, n_ref_halves=n_ref_halves, oracle_spp=oracle_spp, oracle_replicas=R,
                cam_half_spp=cam_half_spp, cam_halves=Q, gpu=os.popen('nvidia-smi --query-gpu=name --format=csv,noheader').read().strip())
    # ---- oracle replicas first (the readouts need them) ----
    od = out / 'oracle'; od.mkdir(exist_ok=True)
    for r in range(R):
        fn = od / f'oracle_r{r:03d}.npy'
        if fn.exists():
            continue
        t0 = time.perf_counter()
        F, cnt = oracle_replica(lr.ctx, oracle_spp, 1_184_500_000 + r)
        assert np.isfinite(F).all()
        np.save(str(fn) + '.tmp.npy', F); os.replace(str(fn) + '.tmp.npy', fn)
        np.save(str(od / f'count_r{r:03d}.npy') + '.tmp.npy', cnt.astype(np.float32)); os.replace(str(od / f'count_r{r:03d}.npy') + '.tmp.npy', od / f'count_r{r:03d}.npy')
        print('ORACLE', r, '%.1f s' % (time.perf_counter() - t0), 'zero-count slots', int((cnt == 0).sum()), flush=True)
    tabs = {}
    for nm, rr in (('TA', range(0, R // 2)), ('TB', range(R // 2, R))):
        tabs[nm] = (sum(np.load(od / f'oracle_r{r:03d}.npy').astype(np.float64) for r in rr) / len(rr)).astype(np.float32)
    tabs['O512'] = np.load(amd1 / 'oracle_table.npz')['B'].astype(np.float32)
    for nm, B in tabs.items():
        meta.setdefault('tables', {})[nm] = {'sum': float(B.astype(np.float64).sum()), 'max': float(B.max()), 'finite': bool(np.isfinite(B).all()),
                                            'sha256': hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest()}
    meta_p.write_text(json.dumps(meta, indent=1))
    # ---- readouts (same camera samples for every table) ----
    for nm in ('O512', 'TA', 'TB'):
        lr.set_table(tabs[nm])
        for ci, (name, cam) in enumerate(cams):
            for q in range(Q):
                fn = out / f'readout_{nm}_cam{ci:02d}_q{q}.npz'
                if fn.exists():
                    continue
                t0 = time.perf_counter()
                e9 = lr.frame9(cam, RES, cam_half_spp, 1_184_700_000 + 20 * q + ci, b=FB.ECRO_B)
                savez_atomic(fn, camera=name, ecro_e1=e9[0:3].transpose(1, 2, 0).astype(np.float32), ecro_e2=e9[3:6].transpose(1, 2, 0).astype(np.float32),
                         ecro_hl=e9[6:9].transpose(1, 2, 0).astype(np.float32), seconds=time.perf_counter() - t0, spp=cam_half_spp)
                print('READOUT', nm, ci, q, '%.1f s' % (time.perf_counter() - t0), flush=True)
    # ---- group tables: independent (table, camera samples) per group for the bias standard error ----
    assert R % NG == 0 and n_ref_halves == NG, (R, n_ref_halves)
    gsz = R // NG
    for g in range(NG):
        todo = [(ci, name, cam) for ci, (name, cam) in enumerate(cams) if not (out / f'readout_G{g}_cam{ci:02d}_q0.npz').exists()]
        if not todo:
            continue
        Bg = (sum(np.load(od / f'oracle_r{r:03d}.npy').astype(np.float64) for r in range(g * gsz, (g + 1) * gsz)) / gsz).astype(np.float32)
        meta.setdefault('group_tables', {})[f'G{g}'] = {'replicas': [g * gsz, (g + 1) * gsz - 1], 'sum': float(Bg.astype(np.float64).sum()),
                                                        'sha256': hashlib.sha256(np.ascontiguousarray(Bg).tobytes()).hexdigest()}
        lr.set_table(Bg)
        for ci, name, cam in todo:
            fn = out / f'readout_G{g}_cam{ci:02d}_q0.npz'
            t0 = time.perf_counter()
            e9 = lr.frame9(cam, RES, cam_half_spp, 1_184_800_000 + 20 * g + ci, b=FB.ECRO_B)
            savez_atomic(fn, camera=name, ecro_e1=e9[0:3].transpose(1, 2, 0).astype(np.float32), ecro_e2=e9[3:6].transpose(1, 2, 0).astype(np.float32),
                         ecro_hl=e9[6:9].transpose(1, 2, 0).astype(np.float32), seconds=time.perf_counter() - t0, spp=cam_half_spp)
            print('READOUT_GROUP', g, ci, '%.1f s' % (time.perf_counter() - t0), flush=True)
    meta['n_groups'] = NG
    meta_p.write_text(json.dumps(meta, indent=1))
    # ---- reference halves (existing h0 / h1 linked from WL118C Amendment 1) ----
    for ci, (name, cam) in enumerate(cams):
        for h in range(n_ref_halves):
            fn = out / f'reference_cam{ci:02d}_h{h}.npz'
            if fn.exists():
                continue
            if h < 2:
                os.symlink(amd1 / f'reference_cam{ci:02d}_h{h}.npz', fn)
                continue
            t0 = time.perf_counter()
            ref = FB.ref_deep(lr, cam, ref_half_spp, 1_184_600_000 + 20 * h + ci, b=FB.REF_B)
            buckets = {n: FB.stack(ref, n) for n in P.CAM_NAMES if f'{n}0' in ref}
            savez_atomic(fn, camera=name, spp=ref_half_spp, seconds=time.perf_counter() - t0, **{f'ref_{n}': v.astype(np.float32) for n, v in buckets.items()})
            print('REFERENCE', ci, h, '%.1f s' % (time.perf_counter() - t0), flush=True)
    meta_p.write_text(json.dumps(meta, indent=1))
    print('FRAMES118D_COMPLETE', flush=True)
    sys.stdout.flush(); os._exit(0)


if __name__ == '__main__':
    main(*sys.argv[1:])
