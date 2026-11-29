"""WL116 Stage D dataset D116: within-bin basis moments of the selected Stage B basis for the D114 configurations (D114 / D115 are reused
unchanged).

Per configuration (D113 / D114 train_config; same geometry and the same 4 lights) and light:
  support (candidate115.support, geometry only) and a joint construction on the support patches at 16 x 16 cells x 64 bins x 4 x 4
  sub-bins with n = 2 per sub-bin (= 32 per (child, bin), the D115 budget; val: a second half with seed + 8), seeds 11619000 / 11619500;
  moments m_j[child, bin, colour] = sum_s S_s hbar_j(s) / sum_s w_s (hbar_j(s) = mean of the basis function over Ka = 4 sub-bin s): the
  uniform-measure moment E_U[HF h_j] with h_j piecewise-constant within each 4 x 4 sub-bin (disclosed approximation of the continuous
  moment; exact for the piecewise-constant bases).
  -> stageD/d116/<split>/g<i>.npz: pids, m [L, P, 256, NB, 3, J] float16 (+ mb for val), cnt [L, P, 256, NB] (counted proposals).
  python data116.py ROOT SPLIT START STOP
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import candidate115 as CA  # noqa: E402
import stageC116 as SC  # noqa: E402

PT = T6.PT
KA_D = 4


def moments(W, Sm, A4):
    w = W.sum(-1).astype(np.float64)                     # [P, 256, NB, 16]
    S = Sm.sum(-1).astype(np.float64)                    # [P, 256, NB, 16, 3]
    m = np.einsum('pkbsc,sj->pkbcj', S, A4) / np.maximum(w.sum(-1), 1e-30)[..., None, None]
    return m, w.sum(-1)


def main(root, split, start, stop):
    root = Path(root)
    rung = SC.selection()
    A4, _, _ = T6.subbin_design(rung, KA_D)
    n = C.dv(2, 1)
    out = root / 'stageD' / 'd116' / split; out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for i in range(int(start), int(stop)):
        fn = out / f'g{i:05d}.npz'
        if fn.exists():
            continue
        cfg = C.C114.train_config(split, i)
        ctx = T6.Ctx116(cfg['geom'], 'C')
        w4, pids, _ = CA.support(ctx)
        ms, mbs, cs = [], [], []
        for li, ls in enumerate(cfg['lights']):
            light = PT.Lights(ls)
            seed = (C.SEED_D116[split] + C.SO) * 100 + i * 16 + li
            W, Sm, _ = ctx.construct_j(light, n, seed, 16, KA_D, pids, C.dv(16, 16), b=2)
            m, c = moments(W, Sm, A4); ms.append(m.astype(np.float16)); cs.append(c.astype(np.uint16))
            if split == 'val':
                W, Sm, _ = ctx.construct_j(light, n, seed + 8, 16, KA_D, pids, C.dv(16, 16), b=2)
                mbs.append(moments(W, Sm, A4)[0].astype(np.float16))
        data = {'config_hash': C.C114.digest(cfg), 'pids': pids, 'w4': w4, 'm': np.stack(ms), 'cnt': np.stack(cs), 'rung': rung}
        if mbs:
            data['mb'] = np.stack(mbs)
        tmp = fn.with_name(fn.stem + '.tmp.npz')
        np.savez(tmp, **data); os.replace(tmp, fn)
        del ctx
        print('GEN116', split, i, len(pids), round(time.perf_counter() - t0, 1), flush=True)
    (out / f'done_{start}_{stop}').write_text('DONE')


if __name__ == '__main__':
    main(*sys.argv[1:])
    sys.stdout.flush(); os._exit(0)
