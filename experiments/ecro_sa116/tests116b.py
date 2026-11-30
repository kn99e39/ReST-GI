"""WL116B focused tests of the precision-ladder accumulation (stageA116b.extend / extendC), run on any root with level-N tables.
  python tests116b.py ROOT STAGE N    STAGE = A (SELECTION, stageA/conJ_n{N}) or C (Stage C, stageC/conJ_n{N}) -> ROOT/tests/tests116b_{STAGE}_n{N}.json
Y1 accumulation: per slot 0 <= W_N - W_src <= N - n_src (both parities); added counts == the WL116B pieces' counted proposals; S_N >= S_src
   (HIGH is non-negative); the source sums are contained unchanged
Y2 seed separation: every chunk seed (piece seed * 16 + c over the piece's chunks) of every WL116B piece is unique over all WL116B pieces
   of all geometries of the stage and differs from every chunk seed of the copied source pieces (WL116 / WL116A / WL116B-C n = 2,048);
   the known WL116A within-geometry aliasing (piece k chunk c + 16 = piece k + 1 chunk c) is REPORTED, not failed
Y3 parity halves: equal total counts within 2 %
Y4 nesting: W_N >= W_M and S_N >= S_M for every completed lower level M of the same geometry (WL116 64, WL116A 256 / 1,024, WL116B 2,048)
Y5 sample accounting: meta n == N == source n + sum of WL116B piece n; the valid-proposal fraction of the added samples equals that of the
   source within 0.5 % (the fraction is < 1: proposals without a valid slot address are not counted; ~0.94 at WL116A n = 1,024)
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import stageA116 as SA  # noqa: E402
import stageA116b as SX  # noqa: E402


def resolve_source(root, sub, dg, m):
    """portable source path (constructions may be moved between Windows and Linux machines): source_rel, else the label mapping."""
    cands = []
    if m.get('source_rel'):
        cands.append(C.REPO / m['source_rel'])
    lab = m.get('source_label', '')
    if lab == 'WL116 n64':
        cands.append(SX.WL116_CONJ / dg)
    elif lab == 'WL116A n1024':
        cands.append(SX.WL116A_ROOT / 'stageA' / 'conJ_n1024' / dg)
    elif lab.startswith('WL116B stageC n'):
        cands.append(root / 'stageC' / f'conJ_n{lab.split("n")[-1]}' / dg)
    elif lab.startswith('WL116B n'):
        cands.append(root / 'stageA' / f'conJ_n{lab.split("n")[-1]}' / dg)
    cands.append(Path(m['source']))
    for c in cands:
        if (c / 'DONE').exists():
            return c
    raise FileNotFoundError(f'source construction of {dg} not found: {lab}')


def chunk_seeds(p, n_chunks):
    return {p['seed'] * 16 + c for c in range(n_chunks)}


def main(root, stage, N):
    root = Path(root); N = int(N); res = {}; all_new = {}
    if stage == 'A':
        G = [(key, dg) for key, dg, g, l in SA.geoms()]; sub = 'stageA'
    else:
        import stageC116 as SC
        G = [(key, dg) for key, dg, cls, g, l in SC.geoms()]; sub = 'stageC'
    for key, dg in G:
        d = root / sub / f'conJ_n{N}' / dg
        if not (d / 'DONE').exists():
            continue
        W, S, m = SA.load_j(d, mmap=False)
        if 'source' not in m:                                   # Stage C N = 2,048: built from scratch (one WL116 Stage C seed)
            tot = W.reshape(-1, 2).sum(0, dtype=np.int64).astype(np.float64); slots = int(np.prod(W.shape[:-1], dtype=np.int64))
            res[key] = {'Y3_parity_balance': bool(abs(tot[0] - tot[1]) <= 0.02 * tot.mean()),
                        'Y5_accounting': bool(m['n'] == N and 0.85 <= W.astype(np.float64).sum() / (N * slots) <= 1.0),
                        'seed': m['seed'], 'count_per_slot_ratio': float(W.astype(np.float64).sum() / (N * slots)), 'parity_totals': tot.tolist()}
            all_new[key] = {m['seed'] * 16 + c for c in range(int(np.ceil(len(m['pids']) / C.CHUNK)))}
            print(key, res[key], flush=True); del W, S
            continue
        src = resolve_source(root, sub, dg, m); Ws, Ss, ms = SA.load_j(src, mmap=False)
        new = [p for p in m['pieces'] if p.get('family') == 'WL116B' and p not in (ms.get('pieces') or [])]
        dW = W.astype(np.int64) - Ws.astype(np.int64)
        y1 = bool(dW.min() >= 0 and dW.max() <= N - ms['n'] and abs(dW.sum() - sum(p['counted'] for p in new)) < 0.5 and
                  float((S.astype(np.float64) - Ss).min()) >= -1e-3 * float(np.abs(Ss).max()))
        nch = int(np.ceil(len(m['pids']) / SX.CHUNK_X))
        seeds_new = [s for p in new for s in chunk_seeds(p, p.get('n_chunks', nch))]
        old = ms.get('pieces') or [{'seed': ms['seed']}]
        seeds_old = set()
        for p in old:
            seeds_old |= chunk_seeds(p, 64)
        y2_local = bool(len(set(seeds_new)) == len(seeds_new) and not (set(seeds_new) & seeds_old))
        all_new[key] = set(seeds_new)
        alias = []
        a_pieces = [p for p in old if p.get('seed', 0) // 10000 == 1163]          # WL116A family
        for p in a_pieces:
            for q in a_pieces:
                if q['seed'] == p['seed'] + 1:
                    alias.append([p['seed'], q['seed']])
        tot = W.reshape(-1, 2).sum(0, dtype=np.int64).astype(np.float64); y3 = bool(abs(tot[0] - tot[1]) <= 0.02 * tot.mean())
        lower = [SX.WL116_CONJ / dg, SX.WL116A_ROOT / 'stageA' / 'conJ_n256' / dg, SX.WL116A_ROOT / 'stageA' / 'conJ_n1024' / dg] if stage == 'A' else []
        lower += [root / sub / f'conJ_n{M}' / dg for M in SX.LEVELS if M < N]
        y4 = True
        for ld in lower:
            if (ld / 'DONE').exists():
                Wl, Sl, _ = SA.load_j(ld, mmap=False)
                y4 = y4 and bool((W.astype(np.int64) >= Wl).all() and float((S.astype(np.float64) - Sl).min()) >= -1e-3 * float(np.abs(Sl).max()))
                del Wl, Sl
        slots = int(np.prod(W.shape[:-1], dtype=np.int64))
        r_src = float(Ws.astype(np.float64).sum() / (ms['n'] * slots)); r_add = float(dW.sum() / ((N - ms['n']) * slots))
        y5 = bool(m['n'] == N == ms['n'] + sum(p['n'] for p in new) and abs(r_add / r_src - 1) <= 0.005)
        res[key] = {'Y1_accumulation': y1, 'Y2_seed_separation': y2_local, 'Y3_parity_balance': y3, 'Y4_nesting': y4, 'Y5_accounting': y5,
                    'source': m['source_label'], 'n_source': ms['n'], 'new_pieces': len(new), 'added_counts': int(dW.sum()),
                    'parity_totals': tot.tolist(), 'count_per_slot_ratio': float(W.astype(np.float64).sum() / (N * slots)), 'valid_fraction_source_added': [r_src, r_add],
                    'WL116A_aliasing_pairs_in_source (reported)': alias}
        print(key, {k: v for k, v in res[key].items() if k.startswith('Y')}, flush=True)
        del W, S, Ws, Ss
    keys = list(all_new)
    cross = all(not (all_new[a] & all_new[b]) for i, a in enumerate(keys) for b in keys[i + 1:])
    ok = bool(res) and cross and all(all(v for k, v in r.items() if k.startswith('Y')) for r in res.values())
    (root / 'tests').mkdir(parents=True, exist_ok=True)
    C.jd({'stage': stage, 'N': N, 'tests': res, 'Y2_cross_geometry_unique': cross, 'all_pass': ok}, root / 'tests' / f'tests116b_{stage}_n{N}.json')
    print('ALL', ok, flush=True)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
