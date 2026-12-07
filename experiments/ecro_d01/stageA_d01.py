"""WL119A (D01) Stage A jobs: independent physical references (arm P), the corrected offline estimator's tagged decomposition (arm Q),
the original ECRO estimator rules (arm B), deployable-LOW noise and primary-ray masks. One job per call; every output is written
atomically and an existing output is skipped (resumable).

  python stageA_d01.py ROOT ref FIX CAM INTEGRATOR HALF SPP
  python stageA_d01.py ROOT dec FIX CAM SEEDIDX SPP
  python stageA_d01.py ROOT barm FIX SEEDIDX SPP
  python stageA_d01.py ROOT deploy FIX SPP REP
  python stageA_d01.py ROOT masks FIX CAM
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402

RES = 256
FIXI = {k: i for i, k in enumerate(C.FIXTURES)}
CAMI = {'V0': 0, 'V1': 1}


def seed_of(kind, fix, cam, a):
    """Deterministic, disjoint seed per (job kind, fixture, camera, replica)."""
    base = {'ref_path': 11, 'ref_ptracer': 12, 'dec': 13, 'barm': 14, 'deploy': 15}[kind]
    return 1190000000 + base * 1000000 + FIXI[fix] * 10000 + CAMI[cam] * 1000 + int(a)


def save(path, arr):
    tmp = Path(str(path) + '.tmp.npy'); np.save(tmp, arr); os.replace(tmp, path)


def log(rec, root):
    with open(Path(root) / 'A' / 'jobs.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


def main():
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    out = root / 'A'; out.mkdir(parents=True, exist_ok=True)
    import tracer_d01 as T
    t0 = time.perf_counter()
    if job == 'ref':
        fix, cam, integ, half, spp = a[0], a[1], a[2], int(a[3]), int(a[4])
        fn = out / f'ref_{fix}_{cam}_{integ}_h{half}.npy'
        if fn.exists():
            return
        img = T.reference(C.FIXTURES[fix], cam, RES, spp, seed_of('ref_' + integ, fix, cam, half), integ)
        save(fn, img)
    elif job == 'dec':
        fix, cam, k, spp = a[0], a[1], int(a[2]), int(a[3])
        fn = out / f'dec_{fix}_{cam}_s{k}.npy'
        if fn.exists():
            return
        ctx = T.Ctx(C.FIXTURES[fix], cam, RES)
        save(fn, ctx.camera(spp, seed_of('dec', fix, cam, k)).astype(np.float32))
    elif job == 'barm':
        fix, k, spp = a[0], int(a[1]), int(a[2])
        fn = out / f'barm_{fix}_V0_s{k}.npy'
        if fn.exists():
            return
        ctx = T.Ctx(C.FIXTURES[fix], 'V0', RES)
        save(fn, ctx.render_b(spp, seed_of('barm', fix, 'V0', k)).astype(np.float32))
    elif job == 'deploy':
        fix, spp, rep = a[0], int(a[1]), int(a[2])
        fn = out / f'deploy_{fix}_spp{spp}_r{rep}.npy'
        if fn.exists():
            return
        ctx = T.Ctx(C.FIXTURES[fix], 'V0', RES)
        dec = ctx.camera(spp, seed_of('deploy', fix, 'V0', spp * 100 + rep), chunk=min(spp, 32))
        # R1 LOW by family: REACH e1, REACH e2, UNREACH e1, UNREACH e2; plus EMITVIS
        sel = [2 + 6 + 0, 2 + 6 + 1, 2 + 6 + 3, 2 + 6 + 4, T.B_EMITVIS]
        save(fn, dec[..., sel, :].astype(np.float32))
    elif job == 'masks':
        fix, cam = a[0], a[1]
        fn = out / f'masks_{fix}_{cam}.npz'
        if fn.exists():
            return
        ctx = T.Ctx(C.FIXTURES[fix], cam, RES)
        cls, P = ctx.masks()
        tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, cls=cls, P=P); os.replace(tmp, fn)
    else:
        raise ValueError(job)
    log({'job': job, 'args': a, 's': round(time.perf_counter() - t0, 2), 't': time.strftime('%Y-%m-%d %H:%M:%S')}, root)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
