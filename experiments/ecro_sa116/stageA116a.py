"""WL116A Stage A1-A3 - noise-qualified joint physical construction at the FIXED WL116 resolution (16 x 16 cells x 64 bins x 8 x 8
sub-bins on the CAR-16 support), protocol protocol/sa116a.json.

  python stageA116a.py extend  ROOT N [KEY ...]  extend the WL116 joint construction of every SELECTION geometry (or the listed keys) to
                                                N proposals per slot: the existing WL116 sums (n = 64, seeds 11610000 + 100 i) are copied
                                                unchanged and independent samples are ADDED with new seeds (11630000 + 100 i; launch seed =
                                                chunk seed * 1000003 + launch as in tracer112-116) in pieces of 256 per slot; counts uint16,
                                                sums float32, both kept per launch parity (two independent half tables of N / 2 each).
                                                -> ROOT/stageA/conJ_n{N}/<digest>/{W,S,w4,m}.npy + meta.json (provenance of every piece)
  python stageA116a.py streams ROOT N [TAG ...]  readouts at the WL114 reference seeds of the WL116 arms built from the N-table (PC4, CAR,
                                                J4_1/4/8, J16_1/4/8, CARA4, CARA8) + the parity half tables J16_8h0/h1 and CARA8h0/h1 at
                                                EVERY SELECTION view (capture views also Q16_1 / Q16_4) -> ROOT/stageA/streams_n{N}/
Nothing in the WL116 directories is modified.
"""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import stageA116 as SA  # noqa: E402
import candidate115 as CA  # noqa: E402

T, PT = T6.T, T6.PT
SPP = C.dv(4096, 64)
WL116_CONJ = C.REPO / 'results' / 'ecro_sa116' / 'primary' / 'stageA' / 'conJ'      # bit-identical to the vislab70 evidence run
SEED_X_SEL = 11630000
PIECE = C.dv(256, 2)
CHUNK_X, B_X = C.dv(2, 16), C.dv(8, 1)


def extend_geometry(i, key, dg, g, l, N, root):
    d = root / 'stageA' / f'conJ_n{N}' / dg
    if (d / 'DONE').exists():
        return None
    src = WL116_CONJ / dg
    W0, S0, m0 = SA.load_j(src, mmap=False)
    assert m0['n'] == 64 and m0['seed'] == C.SEED_J_SEL + 100 * i, 'unexpected WL116 construction provenance'
    lower = [M for M in (256,) if M < N and (root / 'stageA' / f'conJ_n{M}' / dg / 'DONE').exists()]
    if lower:                                   # nested: start from the largest completed lower level (its samples are kept)
        Wl, Sl, ml = SA.load_j(root / 'stageA' / f'conJ_n{lower[-1]}' / dg, mmap=False)
        W = Wl.astype(np.uint16); S = Sl.astype(np.float32); pieces = ml['pieces']; n_have = ml['n']
    else:
        W = W0.astype(np.uint16); S = S0.astype(np.float32); n_have = 64
        pieces = [{'source': 'WL116 conJ (copied)', 'n': 64, 'seed': m0['seed'], 'chunk': 8, 'b': 2}]
    pids = np.asarray(m0['pids'], np.int64)
    ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
    w4, pids_now, _ = CA.support(ctx)
    assert np.array_equal(pids_now, pids), 'support differs from WL116'
    t0 = time.perf_counter()
    while n_have < N:
        k = len(pieces) - 1                     # global piece index: piece k covers samples [64 + 256 (k - 1) + ..., ...)
        n_add = min((PIECE - 64 if not C.DEV else PIECE) if k == 0 else PIECE, N - n_have)   # piece 0 tops 64 up to 256
        seed = SEED_X_SEL + 100 * i + k + C.SO
        Wa, Sa, dga = ctx.construct_j(light, n_add, seed, 16, 8, pids, CHUNK_X, b=B_X)
        assert dga['mismatch'] / max(dga['counted'], 1) <= 1e-4, 'address mismatch'
        W += Wa; S += Sa
        pieces.append({'n': n_add, 'seed': seed, 'chunk': CHUNK_X, 'b': B_X, 'seconds': dga['seconds'],
                       'mismatch_rate': dga['mismatch'] / max(dga['counted'], 1), 'counted': dga['counted']})
        n_have += n_add
        del Wa, Sa
        print('  piece', key, n_have, round(time.perf_counter() - t0, 1), flush=True)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'w4.npy', np.load(src / 'w4.npy')); np.save(d / 'm.npy', np.load(src / 'm.npy'))
    meta = dict(m0, n=N, pieces=pieces, seconds_added=time.perf_counter() - t0, chunk=CHUNK_X, b=B_X,
                note='WL116 n = 64 sums + independent added samples (new seeds); per-parity counts / sums accumulate across pieces')
    SA.save_j(d, W, S, meta)
    return meta


def extend(root, N, only=None):
    for i, (key, dg, g, l) in enumerate(SA.geoms()):
        if only and key not in only:
            continue
        meta = extend_geometry(i, key, dg, g, l, int(N), root)
        if meta:
            print('EXTEND', key, N, round(meta['seconds_added'], 1), flush=True)


def streams(root, N, only=None):
    N = int(N); sub = f'stageA/conJ_n{N}'
    d = root / 'stageA' / f'streams_n{N}'; d.mkdir(parents=True, exist_ok=True)
    V = SA.views(); bykey = {}
    for tag, v in V.items():
        if only and not any(tag.startswith(o) for o in only):
            continue
        bykey.setdefault(v[0], []).append(tag)
    for key, tags in bykey.items():
        g, l, dg = V[tags[0]][2], V[tags[0]][3], V[tags[0]][1]
        if not (root / sub / dg / 'DONE').exists():
            continue
        todo = [(tag, j, s) for tag in tags for j, s in enumerate(V[tag][5]) if not (d / f'stream_{tag}_{j}.npz').exists()]
        if not todo:
            continue
        ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
        T4 = SA.dense_T4(dg); Ft = SA.fine_tables(root, dg, sub=sub)
        common = SA.arms_common(T4, Ft)
        import gc
        def _free():  # execution only (WL116A execution fix): release Dr.Jit's cached blocks between readout passes; no numerical effect
            gc.collect(); T.dr.flush_malloc_cache()
        halves = {}
        for p_ in (0, 1):
            Fh = SA.fine_tables(root, dg, parity=p_, sub=sub)
            halves[f'J16_8h{p_}'] = T6.pca_rep(T4, Fh['J16_8'], 16, 8, Ft['pids'])
            halves[f'CARA8h{p_}'] = T6.pca_rep(T4, T6.blend_fine(T4[Ft['pids']], Fh['J16_8'], Ft['w4'][Ft['pids']]), 16, 8, Ft['pids'])
            del Fh
            _free()
        for tag, j, s in todo:
            cam = V[tag][4]; t0 = time.perf_counter(); _free()
            img = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, common, b=64, group=4)
            rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32)}
            rec.update({f'hl|{nm}': img[nm].astype(np.float32) for nm in common}); _free()
            img2 = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, halves, b=64, group=4)
            assert np.abs(img2['e1'] - img['e1']).max() <= 1e-4 * max(np.abs(img['e1']).max(), 1e-9) + 1e-6, 'LOW pairing across readout passes'
            rec.update({f'hl|{nm}': img2[nm].astype(np.float32) for nm in halves})
            if tag in C.CAPTURE_VIEWS:
                _free()
                cp = C.REPO / 'results' / 'ecro_sa116' / 'primary' / 'stageA' / 'capture' / f'capj_{tag}.npz'
                with np.load(cp) as zc:
                    cap = {k_: zc[k_] for k_ in zc.files}
                assert np.array_equal(cap['pids'], Ft['pids'])
                Q1, Q4 = SA.query_fine(cap, Ft['J16_4'], Ft['J16_1'])
                reps3 = {'Q16_1': T6.pca_rep(T4, Q1, 16, 1, Ft['pids']), 'Q16_4': T6.pca_rep(T4, Q4, 16, 4, Ft['pids'])}
                img3 = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, reps3, b=64, group=4)
                rec.update({f'hl|{nm}': img3[nm].astype(np.float32) for nm in reps3})
                del reps3
            tmp = d / f'stream_{tag}_{j}.tmp.npz'
            np.savez_compressed(tmp, meta=json.dumps({'tag': tag, 'seed': s, 'spp': SPP, 'N': N, 'reps': [k_[3:] for k_ in rec if k_.startswith('hl|')],
                                                      'seconds': time.perf_counter() - t0}), **rec)
            os.replace(tmp, d / f'stream_{tag}_{j}.npz')
            print('STREAMA1', N, tag, j, round(time.perf_counter() - t0, 1), flush=True)
        del ctx, common, halves, Ft
        import gc; gc.collect(); T.dr.flush_malloc_cache()


if __name__ == '__main__':
    cmd, root, N, *rest = sys.argv[1:]
    {'extend': extend, 'streams': streams}[cmd](Path(root), N, rest or None)
    sys.stdout.flush(); os._exit(0)
