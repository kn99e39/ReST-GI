"""WL118C Stage D native RAW frames of BMW27 at the six Blender cameras (640 x 360), WL118B scene adaptation unchanged.

  reference   pt114a-semantics physical reference (frames118b.ref_deep: camera events 1..96, NEE on the scene emitter quad
              (SceneLights(64)), a dielectric ends the path, no emission at hits / misses) - the transport ECRO is trained to
              reproduce (transport-semantics-matched primary reference); bucketed by camera event (e1, e2, h = 3..6, c7_12, ...);
              two independent halves of ref_spp / 2 (seeds 118_500 + ci and 118_520 + ci) for its noise
  oracle      the representation's own oracle table for the scene emitter: field_deep(SceneLights(64)) full depth (events <= 96,
              the training-target definition f2 + fhF) in two replicas of oracle_spp (seeds 118_801 / 118_802), as WL114A's LR3
              oracle (eval114a: 2 x 256); rendered with the same runtime frame as the learned tables (learned vs oracle = learning
              error, oracle vs reference = the table representation's own error)
  ecro        the WL115 / WL117 runtime frame (lr3_r115.LR3.frame9: e1 + e2 by NEE, hl = table read at the event-2 vertex) with the
              table of each checkpoint, computed by train118c.factors (so any WL118C arm is evaluated with its own generator) and
              model86.apply for the scene emitter source, divided by the checkpoint's target unit k; two halves of ecro_spp / 2
              (seeds 118_600 + ci and 118_620 + ci)
Every image of one run comes from this machine (LabServer69). The scene emitter is never a training source (training uses point
lights). Resumable per (tag, camera, half).

    python frames118c.py <scene.xml> <export_bmw118b.json> <data_root> <out_dir> <ref_spp> <ecro_spp> <oracle_spp> TAG=RUN_DIR [...]
RUN_DIR holds model.pt and meta.json (train118c: k, arm). TAG=oracle renders the oracle table.
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_bmw118b')); sys.path.insert(0, str(HERE.parent / 'ecro_rep115')); sys.path.insert(0, str(HERE))
import gen118b  # noqa: E402,F401  (env117 stack, optimize=False, fast118b symbolic deep loop installed)
import frames118b as FB  # noqa: E402
import lr3_r115 as L3  # noqa: E402

P = L3.P
RES = FB.RES
KSTAR = 96


def table(ctx, run_dir, data_root):
    import torch
    import train118c as TR
    meta = json.loads((Path(run_dir) / 'meta.json').read_text())
    gs, rows = TR.T.geostate(Path(data_root))
    s = ctx.source(P.SceneLights(64))
    torch.manual_seed(meta['seed'])
    model = TR.M.ECRO().to(TR.DEV); model.mat_states = rows
    TR.STAB.init_arm(model, meta['arm'])
    sd = torch.load(Path(run_dir) / 'model.pt', map_location=TR.DEV)
    model.load_state_dict(sd); model.eval()
    with torch.no_grad():
        f = TR.factors(model, TR.T.input_state(gs), meta['arm'])
        B = model.apply(f, gs, torch.as_tensor(s, device=TR.DEV)[None])[0]
    Bn = B.detach().cpu().numpy().astype(np.float32) / meta['k']
    del model, f
    torch.cuda.empty_cache()
    return Bn, {'run_dir': str(run_dir), 'k': meta['k'], 'arm': meta['arm'], 'seed': meta['seed'],
                'model_sha256': hashlib.sha256((Path(run_dir) / 'model.pt').read_bytes()).hexdigest()}


def oracle(ctx, out, spp):
    fn = out / 'oracle_table.npz'
    if not fn.exists():
        reps = []
        for r, seed in enumerate((118_801, 118_802)):
            t0 = time.perf_counter()
            fd, cnt = ctx.field_deep(P.SceneLights(64), spp, seed, KSTAR - 1, b=16)
            F = fd['f2'] + fd['fh'] + sum((fd[n] for n in P.deep_through(KSTAR) if n in fd), np.zeros_like(fd['fh']))
            reps.append(F.astype(np.float32))
            print('ORACLE replica', r, '%.1f s' % (time.perf_counter() - t0), 'count min', float(cnt.min()), flush=True)
        np.savez_compressed(fn, B=0.5 * (reps[0] + reps[1]), B_r0=reps[0], B_r1=reps[1], spp_per_replica=spp)
    z = np.load(fn)
    return z['B'].astype(np.float32), {'table_file': str(fn), 'table_sha256': hashlib.sha256(fn.read_bytes()).hexdigest(),
                                       'spp_per_replica': int(z['spp_per_replica'])}


def main(xml, export_json, data_root, out, ref_spp, ecro_spp, oracle_spp, *specs):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ref_spp, ecro_spp, oracle_spp = int(ref_spp), int(ecro_spp), int(oracle_spp)
    cams = list(json.loads(Path(export_json).read_text())['cameras'].items())
    lr = L3.LR3(xml)
    mp = out / 'frames_meta.json'
    meta_all = json.loads(mp.read_text()) if mp.exists() else {'cameras': [c for c, _ in cams]}
    meta_all.update(ref_spp=ref_spp, ecro_spp=ecro_spp, oracle_spp=oracle_spp)
    for ci, (name, cam) in enumerate(cams):
        for h in (0, 1):
            fn = out / f'reference_cam{ci:02d}_h{h}.npz'
            if fn.exists():
                continue
            t0 = time.perf_counter()
            ref = FB.ref_deep(lr, cam, ref_spp // 2, 118_500 + 20 * h + ci, b=FB.REF_B)
            buckets = {n: FB.stack(ref, n) for n in P.CAM_NAMES if f'{n}0' in ref}
            np.savez(fn, camera=name, spp=ref_spp // 2, seconds=time.perf_counter() - t0, **{f'ref_{n}': v.astype(np.float32) for n, v in buckets.items()})
            print('REFERENCE', ci, h, name, '%.1f s' % (time.perf_counter() - t0), flush=True)
    for spec in specs:
        tag, rd = spec.split('=', 1)
        if all((out / f'{tag}_cam{ci:02d}_h{h}.npz').exists() for ci in range(len(cams)) for h in (0, 1)):
            continue
        if rd == 'oracle':
            B, src = oracle(lr.ctx, out, oracle_spp)
        else:
            B, src = table(lr.ctx, rd, data_root)
        lr.set_table(B)
        meta_all[tag] = {**src, 'table_max': float(B.max()), 'table_mean': float(B.mean()), 'table_min': float(B.min()),
                         'table_finite': bool(np.isfinite(B).all()), 'table_sum': float(B.astype(np.float64).sum())}
        for ci, (name, cam) in enumerate(cams):
            for h in (0, 1):
                fn = out / f'{tag}_cam{ci:02d}_h{h}.npz'
                if fn.exists():
                    continue
                t0 = time.perf_counter()
                e9 = lr.frame9(cam, RES, ecro_spp // 2, 118_600 + 20 * h + ci, b=FB.ECRO_B)
                np.savez(fn, camera=name, ecro_e1=e9[0:3].transpose(1, 2, 0).astype(np.float32), ecro_e2=e9[3:6].transpose(1, 2, 0).astype(np.float32),
                         ecro_hl=e9[6:9].transpose(1, 2, 0).astype(np.float32), seconds=time.perf_counter() - t0)
                print('ECRO', tag, ci, h, name, '%.1f s' % (time.perf_counter() - t0), flush=True)
        mp.write_text(json.dumps(meta_all, indent=1))
    mp.write_text(json.dumps(meta_all, indent=1))
    print('FRAMES_COMPLETE', flush=True)
    sys.stdout.flush(); os._exit(0)


if __name__ == '__main__':
    main(*sys.argv[1:])
