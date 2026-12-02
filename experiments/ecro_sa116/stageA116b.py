"""WL116B Stage A1 / A2 / C-extension - precision ladder N in {2,048, 4,096} per finest slot at the FIXED WL116 resolution (16 x 16 cells x
64 bins x 8 x 8 sub-bins on the CAR-16 support), protocol protocol/sa116b.json.

  python stageA116b.py extend   ROOT N KEY ...      extend SELECTION geometries to N per slot, starting from the largest authenticated
                                                    level (WL116B conJ_n2048 > WL116A conJ_n1024 > WL116 n = 64); the existing sums are
                                                    copied unchanged, independent samples are ADDED (new seed family below)
  python stageA116b.py extendC  ROOT N KEY ...      the same for Stage C evaluation geometries (source: WL116B stageC/conJ_n2048)
  python stageA116b.py streams  ROOT N TAG ...      SELECTION readouts of the WL116 Stage A arms + the parity half tables at level N
                                                    (pass-outer execution: one representation set resident on the GPU at a time)
  python stageA116b.py check    ROOT                execution-fix validation: re-run one WL116A n = 1,024 stream with the pass-outer code
                                                    into ROOT/stage0/check and compare with the authenticated WL116A file

New-sample seeds (WL116B; fixes the WL116A chunk-seed aliasing, see the protocol): piece m (m = 0, 1, ... counted per geometry over WL116B
pieces only) uses seed = FAMILY + 100 i + 4 m, so every chunk seed seed * 16 + c (c < 64) is unique over pieces and geometries; launch
seed = chunk seed * 1000003 + launch (tracer112-116). FAMILY = 11640000 (SELECTION, i = SELECTION geometry index) / 11650000 (Stage C,
i = Stage C geometry index). Execution: 2 support patches per launch group, 16 proposals per slot per launch (estimator unchanged).
Nothing in the WL116 / WL116A directories is modified.
"""
import gc, json, os, sys, time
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
WL116_CONJ = C.REPO / 'results' / 'ecro_sa116' / 'primary' / 'stageA' / 'conJ'            # authenticated (server digest, Stage 0)
WL116A_ROOT = C.REPO / 'results' / 'ecro_sa116a' / 'primary'                              # authenticated (evaluation/116A manifest)
FAMILY_SEL, FAMILY_C = 11640000, 11650000
PIECE = C.dv(256, 2)
CHUNK_X, B_X = C.dv(2, 16), C.dv(16, 1)
LEVELS = (2048, 4096)


def _free():
    gc.collect(); T.dr.flush_malloc_cache()


def source_dir(root, dg, N, stage):
    """largest completed level below N: (dir, label)."""
    if stage == 'A':
        cands = [(root / 'stageA' / f'conJ_n{M}' / dg, f'WL116B n{M}') for M in LEVELS if M < N] + \
                [(WL116A_ROOT / 'stageA' / 'conJ_n1024' / dg, 'WL116A n1024'), (WL116_CONJ / dg, 'WL116 n64')]
    else:
        cands = [(root / 'stageC' / f'conJ_n{M}' / dg, f'WL116B stageC n{M}') for M in LEVELS if M < N]
    cands = sorted([c for c in cands if (c[0] / 'DONE').exists()], key=lambda c: -json.loads((c[0] / 'meta.json').read_text())['n'])
    if not cands:
        raise RuntimeError(f'no authenticated source construction for {dg} below N = {N}')
    return cands[0]


def extend_geometry(i, key, dg, g, l, N, root, stage):
    sub = 'stageA' if stage == 'A' else 'stageC'
    d = root / sub / f'conJ_n{N}' / dg
    if (d / 'DONE').exists():
        return None
    src, label = source_dir(root, dg, N, stage)
    part = root / sub / f'conJ_n{N}' / f'{dg}.partial'           # execution only: piece-level resume (handover / interruption)
    cur = part / 'CURRENT'
    if cur.exists() and json.loads(cur.read_text())['source_label'] == label:
        c_ = json.loads(cur.read_text())
        m0 = json.loads((src / 'meta.json').read_text())
        W = np.load(part / f'W_{c_["n"]}.npy').astype(np.uint16); S = np.load(part / f'S_{c_["n"]}.npy').astype(np.float32)
        n_have = int(c_['n']); pieces = c_['pieces']
        print('  resume', key, 'from partial n =', n_have, flush=True)
    else:
        W, S, m0 = SA.load_j(src, mmap=False)
        W = W.astype(np.uint16); S = S.astype(np.float32)
        n_have = int(m0['n'])
        pieces = list(m0.get('pieces') or [{'source': label, 'n': n_have, 'seed': m0['seed']}])
    m_b = sum(1 for p in pieces if p.get('family') == 'WL116B')
    pids = np.asarray(m0['pids'], np.int64)
    ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
    w4, pids_now, _ = CA.support(ctx)
    assert np.array_equal(pids_now, pids), 'support differs from the source construction'
    fam = FAMILY_SEL if stage == 'A' else FAMILY_C
    t0 = time.perf_counter()
    while n_have < N:
        n_add = min(PIECE, N - n_have)
        seed = fam + 100 * i + 4 * m_b + C.SO
        Wa, Sa, dga = ctx.construct_j(light, n_add, seed, 16, 8, pids, CHUNK_X, b=B_X)
        assert dga['mismatch'] / max(dga['counted'], 1) <= 1e-4, 'address mismatch'
        W += Wa; S += Sa
        pieces.append({'family': 'WL116B', 'm': m_b, 'n': n_add, 'seed': seed, 'chunk': CHUNK_X, 'b': B_X, 'seconds': dga['seconds'],
                       'mismatch_rate': dga['mismatch'] / max(dga['counted'], 1), 'counted': dga['counted'],
                       'n_chunks': len(dga['chunks'])})
        n_have += n_add; m_b += 1
        del Wa, Sa; _free()
        if n_have < N:                                            # versioned partial state; CURRENT is replaced atomically last
            part.mkdir(parents=True, exist_ok=True)
            np.save(part / f'W_{n_have}.npy', W); np.save(part / f'S_{n_have}.npy', S)
            tmp = part / 'CURRENT.tmp'; tmp.write_text(json.dumps({'n': n_have, 'pieces': pieces, 'source_label': label}))
            os.replace(tmp, cur)
            for f in part.glob('*.npy'):
                if not f.stem.endswith(f'_{n_have}'):
                    f.unlink()
        print('  piece', key, n_have, round(time.perf_counter() - t0, 1), flush=True)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'w4.npy', np.load(src / 'w4.npy')); np.save(d / 'm.npy', np.load(src / 'm.npy'))
    meta = dict(m0, n=N, pieces=pieces, source=str(src), source_rel=os.path.relpath(src, C.REPO).replace(os.sep, '/'), source_label=label,
                seconds_added=time.perf_counter() - t0, chunk=CHUNK_X, b=B_X,
                note='source sums copied unchanged + independent WL116B samples (seed family %d + 100 i + 4 m)' % fam)
    SA.save_j(d, W, S, meta)
    if part.exists():
        import shutil; shutil.rmtree(part, ignore_errors=True)
    del ctx
    return meta


def extend(root, N, keys, stage='A'):
    if stage == 'A':
        G = [(i, key, dg, g, l) for i, (key, dg, g, l) in enumerate(SA.geoms())]
    else:
        import stageC116 as SC
        G = [(i, key, dg, g, l) for i, (key, dg, cls, g, l) in enumerate(SC.geoms())]
    for i, key, dg, g, l in G:
        if keys and key not in keys:
            continue
        meta = extend_geometry(i, key, dg, g, l, int(N), root, stage)
        if meta:
            print('EXTEND', stage, key, N, round(meta['seconds_added'], 1), flush=True)
        _free()


# ---------------------------------------------------------------------------------------------------- readouts (pass-outer)
def _passes_A(root, dg, sub):
    """yields (pass name, builder) - each builder returns {rep name: rep} and is called only when its pass runs."""
    def common():
        T4 = SA.dense_T4(dg); Ft = SA.fine_tables(root, dg, sub=sub)
        return SA.arms_common(T4, Ft)

    def halves():
        T4 = SA.dense_T4(dg); Ft = SA.fine_tables(root, dg, sub=sub); out = {}
        for p_ in (0, 1):
            Fh = SA.fine_tables(root, dg, parity=p_, sub=sub)
            out[f'J16_8h{p_}'] = T6.pca_rep(T4, Fh['J16_8'], 16, 8, Ft['pids'])
            out[f'CARA8h{p_}'] = T6.pca_rep(T4, T6.blend_fine(T4[Ft['pids']], Fh['J16_8'], Ft['w4'][Ft['pids']]), 16, 8, Ft['pids'])
            del Fh; _free()
        return out
    return [('common', common), ('halves', halves)]


def _capture_reps(root, dg, sub, tag):
    T4 = SA.dense_T4(dg); Ft = SA.fine_tables(root, dg, sub=sub)
    cp = C.REPO / 'results' / 'ecro_sa116' / 'primary' / 'stageA' / 'capture' / f'capj_{tag}.npz'
    with np.load(cp) as zc:
        cap = {k_: zc[k_] for k_ in zc.files}
    assert np.array_equal(cap['pids'], Ft['pids'])
    Q1, Q4 = SA.query_fine(cap, Ft['J16_4'], Ft['J16_1'])
    return {'Q16_1': T6.pca_rep(T4, Q1, 16, 1, Ft['pids']), 'Q16_4': T6.pca_rep(T4, Q4, 16, 4, Ft['pids'])}


def run_passes(ctx, light, jobs, passes, outdir, group=4):
    """jobs: [(tag, j, seed, cam)], passes: [(name, builder)] -> partial files outdir/part_{name}_{tag}_{j}.npz; one rep set resident."""
    for name, build in passes:
        todo = [jb for jb in jobs if not (outdir / f'part_{name}_{jb[0]}_{jb[1]}.npz').exists()]
        if not todo:
            continue
        reps = build(); _free()
        for tag, j, s, cam in todo:
            t0 = time.perf_counter()
            img = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, reps, b=64, group=group)
            rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32)}
            rec.update({f'hl|{nm}': img[nm].astype(np.float32) for nm in reps})
            tmp = outdir / f'part_{name}_{tag}_{j}.tmp.npz'
            np.savez(tmp, meta=json.dumps({'tag': tag, 'seed': s, 'pass': name, 'seconds': time.perf_counter() - t0}), **rec)
            os.replace(tmp, outdir / f'part_{name}_{tag}_{j}.npz')
            print('PASS', name, tag, j, round(time.perf_counter() - t0, 1), flush=True)
            del img, rec; _free()
        del reps; _free()


def merge_parts(outdir, tag, j, names, final, extra_meta):
    rec, secs, e1 = {}, 0.0, None
    for nm in names:
        with np.load(outdir / f'part_{nm}_{tag}_{j}.npz') as z:
            if e1 is None:
                e1 = z['ro_e1']; rec['ro_e1'] = z['ro_e1']; rec['ro_e2'] = z['ro_e2']
            else:
                assert np.abs(z['ro_e1'] - e1).max() <= 1e-4 * max(np.abs(e1).max(), 1e-9) + 1e-6, 'LOW pairing across readout passes'
            rec.update({k: z[k] for k in z.files if k.startswith('hl|')})
            secs += json.loads(str(z['meta']))['seconds']
    tmp = final.with_name(final.stem + '.tmp.npz')
    np.savez_compressed(tmp, meta=json.dumps(dict(extra_meta, reps=[k[3:] for k in rec if k.startswith('hl|')], seconds=secs)), **rec)
    os.replace(tmp, final)
    for nm in names:
        (outdir / f'part_{nm}_{tag}_{j}.npz').unlink()


def streams(root, N, only=None, outdir=None, src_root=None):
    N = int(N); src_root = Path(src_root or root); sub = f'stageA/conJ_n{N}'
    d = Path(outdir) if outdir else root / 'stageA' / f'streams_n{N}'; d.mkdir(parents=True, exist_ok=True)
    V = SA.views(); bykey = {}
    dgs = {v[1] for v in V.values() if only and v[0] in only}      # Amendment 1: a listed geometry key selects every view of its digest
    for tag, v in V.items():
        if only and not (v[1] in dgs or any(tag == o or tag.startswith(o + '_') for o in only)):
            continue
        bykey.setdefault(v[0], []).append(tag)
    for key, tags in bykey.items():
        g, l, dg = V[tags[0]][2], V[tags[0]][3], V[tags[0]][1]
        if not (src_root / sub / dg / 'DONE').exists():
            print('SKIP (no table)', key, N, flush=True); continue
        jobs = [(tag, j, s, V[tag][4]) for tag in tags for j, s in enumerate(V[tag][5]) if not (d / f'stream_{tag}_{j}.npz').exists()]
        if not jobs:
            continue
        ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
        run_passes(ctx, light, jobs, _passes_A(src_root, dg, sub), d)
        capj = [jb for jb in jobs if jb[0] in C.CAPTURE_VIEWS]
        for tag in sorted({jb[0] for jb in capj}):
            run_passes(ctx, light, [jb for jb in capj if jb[0] == tag], [('capture', lambda t=tag: _capture_reps(src_root, dg, sub, t))], d)
        for tag, j, s, cam in jobs:
            names = ['common', 'halves'] + (['capture'] if tag in C.CAPTURE_VIEWS else [])
            merge_parts(d, tag, j, names, d / f'stream_{tag}_{j}.npz', {'tag': tag, 'seed': s, 'spp': SPP, 'N': N, 'execution': 'WL116B pass-outer'})
            print('STREAMA', N, tag, j, flush=True)
        del ctx; _free()


def check(root):
    """execution-fix validation on an authenticated table: F3_W0 stream 1 (the slowest WL116A pass, 1,629 s) recomputed from the WL116A
    n = 1,024 table with the pass-outer code; every array must equal the authenticated WL116A stream."""
    out = root / 'stage0' / 'check'; out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    streams(WL116A_ROOT, 1024, ['F3_W0'], outdir=out, src_root=WL116A_ROOT)
    res = {}
    for j in (0, 1):
        new = np.load(out / f'stream_F3_W0_{j}.npz'); old = np.load(WL116A_ROOT / 'stageA' / 'streams_n1024' / f'stream_F3_W0_{j}.npz')
        keys = sorted(k for k in old.files if k != 'meta')
        assert sorted(k for k in new.files if k != 'meta') == keys, 'array set differs'
        res[j] = {k: float(np.abs(new[k].astype(np.float64) - old[k]).max() / max(float(np.abs(old[k]).max()), 1e-30)) for k in keys}
        res[j]['seconds_new'] = json.loads(str(new['meta']))['seconds']; res[j]['seconds_wl116a'] = json.loads(str(old['meta']))['seconds']
    worst = max(v for r in res.values() for k, v in r.items() if not k.startswith('seconds'))
    C.jd({'per_stream_max_rel_diff': res, 'worst': worst, 'wall_seconds': time.perf_counter() - t0, 'PASS': bool(worst <= 1e-6)}, out / 'check.json')
    print('CHECK worst', worst, 'PASS', worst <= 1e-6, flush=True)


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    root = Path(root)
    if cmd == 'extend':
        extend(root, rest[0], rest[1:], 'A')
    elif cmd == 'extendC':
        extend(root, rest[0], rest[1:], 'C')
    elif cmd == 'streams':
        streams(root, rest[0], rest[1:] or None)
    elif cmd == 'check':
        check(root)
    sys.stdout.flush(); os._exit(0)
