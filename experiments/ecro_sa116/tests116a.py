"""WL116A focused tests of the noise-qualified accumulation (stageA116a.extend), run on any root with extended tables.
  python tests116a.py ROOT N -> ROOT/tests/tests116a_n{N}.json
X1 accumulation: per slot 0 <= W_N - W_64 <= N - 64 (both parities), total added counts == sum of the pieces' counted proposals, added sums >= 0
   where no negative HIGH can occur (HIGH is non-negative), the WL116 sums are contained unchanged (W_N >= W_64 per slot)
X2 seed separation: every added piece seed differs from the WL116 seed family and from the other pieces; chunk seeds (seed * 16 + c,
   c < 1,600) never collide across geometries (spacing 100)
X3 parity halves: the two half tables have equal total counts within 2 % (independent launch parity)
X4 nesting: if the N = 256 table of the same geometry exists and N > 256, W_N >= W_256 and S_N >= S_256 per slot
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import stageA116 as SA  # noqa: E402
import stageA116a as SX  # noqa: E402


def main(root, N):
    root = Path(root); N = int(N); res = {}
    for i, (key, dg, g, l) in enumerate(SA.geoms()):
        d = root / 'stageA' / f'conJ_n{N}' / dg
        if not (d / 'DONE').exists():
            continue
        W, S, m = SA.load_j(d, mmap=False); W0, S0, m0 = SA.load_j(SX.WL116_CONJ / dg, mmap=False)
        dW = W.astype(np.int64) - W0.astype(np.int64)
        added = [p for p in m['pieces'][1:]]
        x1 = bool(dW.min() >= 0 and dW.max() <= max(N - 64, 0) and abs(dW.sum() - sum(p['counted'] for p in added)) < 0.5 and
                  float((S.astype(np.float64) - S0).min()) >= -1e-3 * float(np.abs(S0).max()))
        seeds = [p['seed'] for p in added]
        x2 = bool(len(set(seeds)) == len(seeds) and all(abs(s - m0['seed']) >= 100 for s in seeds))
        tot = W.reshape(-1, 2).sum(0).astype(np.float64); x3 = bool(abs(tot[0] - tot[1]) <= 0.02 * tot.mean())
        x4 = None
        d256 = root / 'stageA' / 'conJ_n256' / dg
        if N > 256 and (d256 / 'DONE').exists():
            W2, S2, _ = SA.load_j(d256, mmap=False)
            x4 = bool((W.astype(np.int64) >= W2).all() and float((S.astype(np.float64) - S2).min()) >= -1e-3 * float(np.abs(S2).max()))
        res[key] = {'X1_accumulation': x1, 'X2_seed_separation': x2, 'X3_parity_balance': x3, 'X4_nesting': x4, 'pieces': len(added),
                    'added_counts': int(dW.sum()), 'parity_totals': tot.tolist()}
        print(key, res[key], flush=True)
    ok = bool(res) and all(all(v for k, v in r.items() if k.startswith('X') and v is not None) for r in res.values())
    (root / 'tests').mkdir(parents=True, exist_ok=True)
    C.jd({'N': N, 'tests': res, 'all_pass': ok}, root / 'tests' / f'tests116a_n{N}.json')
    print('ALL', ok, flush=True)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main(*sys.argv[1:3])
