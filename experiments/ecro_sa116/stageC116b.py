"""WL116B Stage B probes and Stage C precision-qualified independent oracle (protocol protocol/sa116b.json). Unchanged WL116 code is used
for everything else (stageB116 tensor / streams, stageC116 refs / dense, analyzeB116, analyzeC116).

  python stageC116b.py probesB   ROOT              Stage B source probes (C.PROBE_KEYS x 2 lights) constructed from scratch at the FINAL
                                                   level of their SELECTION geometry (analysis/levels.json), WL116 probe seeds
  python stageC116b.py conC      ROOT N [KEY ...]  Stage C joint construction J of every evaluation geometry from scratch at N (= 2,048;
                                                   WL116 Stage C seeds 11612000 + 100 i) -> stageC/conJ_n{N}
  python stageC116b.py streamsC  ROOT N [PFX ...]  Stage C readouts at level N: PC4_O, CAR_O, FINE_O, J16_8_O, CMP_O + parity halves
                                                   J16_8_Oh0/h1, FINE_Oh0/h1 (pass-outer) -> stageC/streams_n{N}
  python stageC116b.py precisionC ROOT N LABEL     frozen P1-P3 (formula-identical, generic) for J16_8_O and FINE_O (P1 control PC4_O) at
                                                   every contact-valid evaluation view whose geometry has level-N streams
  python stageC116b.py finalizeC ROOT              per-geometry final level + link trees stageC/conJ, stageC/streams
  python stageC116b.py probesC   ROOT              FRESH2 probes N9 / N12 at the final level of their geometry + N9_W0 / N12_W0 captures
  python stageC116b.py decideC   ROOT              WL116B Stage C admission = original C1-C7 (analyzeC116) AND precision (protocol)
  python stageC116b.py worker    ROOT probesB | conC N [KEY ...] | probesC
                                                   Amendment 2: the second construction process of a probesB / conC / probesC step
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import stageA116 as SA  # noqa: E402
import stageA116b as SX  # noqa: E402
import stageB116 as SB  # noqa: E402
import stageC116 as SC  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import analyzeA116b as AY  # noqa: E402
import analyzeB115 as AB  # noqa: E402

T, PT = T6.T, T6.PT
SPP = C.dv(4096, 64)


def set_nj(N):
    C.N_J = int(N)                     # construct_geometry reads common116.N_J at call time


# ---------------------------------------------------------------------------------------------------- Amendment 2: two construction processes
EXEC_A2 = 'WL116B Amendment 2: constructions started after the amendment run as two processes (main + worker, one lock per directory)'


def _alive(pid):
    if os.name == 'nt':                                        # never os.kill(pid, 0) on Windows (it terminates the process)
        import ctypes
        k32 = ctypes.windll.kernel32; h = k32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong(); k32.GetExitCodeProcess(h, ctypes.byref(code)); k32.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(int(pid), 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim(d):
    """exactly one process builds construction directory d: atomic mkdir lock <d>.lock holding the owner pid / host. The lock of a dead
    owner on this host (or an owner-less lock older than 120 s) is taken over by an atomic rename, so only one claimant succeeds."""
    import socket
    lk = d.parent / f'{d.name}.lock'; lk.parent.mkdir(parents=True, exist_ok=True)
    me = {'pid': os.getpid(), 'host': socket.gethostname(), 'time': time.time()}
    try:
        os.mkdir(lk)
    except FileExistsError:
        try:
            info = json.loads((lk / 'owner.json').read_text()); stale = info.get('host') == me['host'] and not _alive(info['pid'])
        except Exception:
            stale = time.time() - lk.stat().st_mtime > 120
        if not stale:
            return False
        try:
            os.rename(lk, lk.with_name(f'{lk.name}.stale_{os.getpid()}_{int(time.time())}'))
        except OSError:
            return False
        return claim(d)
    (lk / 'owner.json').write_text(json.dumps(me))
    return True


def _release(d):
    import shutil
    shutil.rmtree(d.parent / f'{d.name}.lock', ignore_errors=True)


def build_all(items, worker=False, poll=30):
    """items: [(lock dir, done(), build(cache))]. Every process walks the list (the worker in reverse order) and builds what it claims; it
    returns only when every item is done (a dead owner's item is taken over), so the chain step ends when both processes are finished."""
    items = list(reversed(items)) if worker else list(items)
    cache = {}
    while True:
        pending = [it for it in items if not it[1]()]
        if not pending:
            break
        built = False
        for d, done, build in pending:
            if done() or not claim(d):
                continue
            try:
                build(cache)
            finally:
                _release(d)
            built = True
        if not built:
            cache.clear(); SX._free(); time.sleep(poll)
    cache.clear(); SX._free()


def _ctx(cache, key, g):
    if key not in cache:
        cache.clear(); SX._free(); cache[key] = T6.Ctx116(g, 'C')
    return cache[key]


def _xmeta():
    return {'chunk': C.CHUNK, 'con_b': C.CON_B, 'execution': EXEC_A2}


def probesB(root, worker=False):
    L = json.loads((root / 'analysis' / 'levels.json').read_text()); items = []
    for i, key, dg, g, l, pls in SB.probe_geoms():
        for k, pl in enumerate(pls):
            d = root / 'stageB' / 'probeJ' / f'{dg}_L{k + 1}'

            def build(cache, i=i, key=key, dg=dg, g=g, k=k, pl=pl, d=d):
                set_nj(L[key]['N']); ctx = _ctx(cache, key, g)
                meta = SA.construct_geometry(ctx, PT.Lights(pl), C.SEED_J_PROBE + 100 * i + 10 * k + C.SO, d,
                                             dict({'key': key, 'digest': dg, 'probe_light': k + 1, 'light': pl, 'level_of_base_geometry': L[key]['N']}, **_xmeta()))
                print('PROBEJ', key, k + 1, C.N_J, round(meta['seconds'], 1), 'b', C.CON_B, 'worker' if worker else 'main', flush=True)
                SX._free()
            items.append((d, lambda d=d: (d / 'DONE').exists(), build))
    build_all(items, worker)


def conC(root, N=2048, keys=None, worker=False):
    set_nj(N); items = []
    for i, (key, dg, cls, g, l) in enumerate(SC.geoms()):
        if keys and key not in keys:
            continue
        d = SA.jdir(root, dg, f'stageC/conJ_n{int(N)}')

        def build(cache, i=i, key=key, dg=dg, cls=cls, g=g, l=l, d=d):
            ctx = _ctx(cache, key, g)
            meta = SA.construct_geometry(ctx, PT.Lights(l), C.SEED_J_EVAL + 100 * i + C.SO, d, dict({'key': key, 'cls': cls, 'digest': dg, 'light': l}, **_xmeta()))
            print('CONJC', key, cls, C.N_J, meta['support_patches'], round(meta['seconds'], 1), 'mismatch',
                  meta['diag']['mismatch'] / max(meta['diag']['counted'], 1), 'b', C.CON_B, 'worker' if worker else 'main', flush=True)
            cache.clear(); SX._free()
        items.append((d, lambda d=d: (d / 'DONE').exists(), build))
    build_all(items, worker)


def streamsC(root, N, only=None):
    N = int(N); sub = f'stageC/conJ_n{N}'
    d = root / 'stageC' / f'streams_n{N}'; d.mkdir(parents=True, exist_ok=True)
    rung = SC.selection(); V = SC.eval_views(); bykey = {}
    dgs = {C.gdigest(v['g']) for v in V.values() if only and v['key'] in only}   # Amendment 1: a geometry key selects every view of its digest
    for tag, v in V.items():
        if only and not (C.gdigest(v['g']) in dgs or any(tag == o or tag.startswith(o + '_') for o in only)):
            continue
        bykey.setdefault(v['key'], []).append(tag)
    for key, tags in bykey.items():
        v0 = V[tags[0]]; dg = C.gdigest(v0['g'])
        if not (root / sub / dg / 'DONE').exists():
            continue
        jobs = [(tag, j, s, V[tag]['cam']) for tag in tags for j, s in enumerate(V[tag]['seeds']) if not (d / f'stream_{tag}_{j}.npz').exists()]
        if not jobs:
            continue
        ctx = T6.Ctx116(v0['g'], 'C'); light = PT.Lights(v0['l'])

        def main_reps():
            T4 = SC.dense_T4(root, v0, dg); Ft = SA.fine_tables(root, dg, sub=sub)
            return SC.oracle_reps(T4, Ft, rung)

        def half_reps():
            T4 = SC.dense_T4(root, v0, dg); Ft = SA.fine_tables(root, dg, sub=sub); out = {}
            for p_ in (0, 1):
                Fh = SA.fine_tables(root, dg, parity=p_, sub=sub)
                out[f'J16_8_Oh{p_}'] = T6.pca_rep(T4, Fh['J16_8'], 16, 8, Ft['pids'])
                out[f'FINE_Oh{p_}'] = T6.pca_rep(T4, T6.blend_fine(T4[Ft['pids']], Fh['J16_8'], Ft['w4'][Ft['pids']]), 16, 8, Ft['pids'])
                del Fh; SX._free()
            return out
        SX.run_passes(ctx, light, jobs, [('main', main_reps), ('halves', half_reps)], d, group=5)
        for tag, j, s, cam in jobs:
            SX.merge_parts(d, tag, j, ['main', 'halves'], d / f'stream_{tag}_{j}.npz', {'tag': tag, 'seed': s, 'rung': rung, 'N': N, 'execution': 'WL116B pass-outer'})
            print('STREAMC', N, tag, j, flush=True)
        del ctx; SX._free()


def precisionC(root, N, label):
    root = Path(root); N = int(N); V = SC.eval_views(); sd = root / 'stageC' / f'streams_n{N}'; out = {}
    for tag, v in V.items():
        if not (sd / f'stream_{tag}_1.npz').exists():
            continue
        st, gb = AB.load_refs(v.get('ref_root') or root, tag, dict(v, cls='HELD_SEEN') if v['cls'] == 'HELD_SEEN' else dict(v, cls='FRESH'))
        ex = []
        for j in range(2):
            with np.load(sd / f'stream_{tag}_{j}.npz') as z:
                ex.append({k: z[k] for k in z.files if k.startswith('hl|') or k.startswith('ro_')})
        arms = ['PC4_O', 'J16_8_O', 'J16_8_Oh0', 'J16_8_Oh1', 'FINE_O', 'FINE_Oh0', 'FINE_Oh1']
        o, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, v, arms, ex)
        r = {'contact_valid': o['contact_valid'], 'cls': v['cls'], 'key': v['key']}
        if o['contact_valid']:
            for a in ('J16_8_O', 'FINE_O'):
                r[a] = AY.precision_generic(Mc, Rf, g3, kap, 'PC4_O', a, boot=True)
            print('PRECISIONC', N, tag, {a: (r[a]['qualified'], round(100 * r[a]['P1_sil_noise_rmse'], 3), round(100 * r[a]['P1_limit_half'], 3),
                                             round(100 * r[a]['P2_window_noise_sd_p99'], 3), round(100 * r[a]['P3_max_half_bias_diff'], 3)) for a in ('J16_8_O', 'FINE_O')}, flush=True)
        out[tag] = r
    cv = {t: r for t, r in out.items() if r['contact_valid']}
    gk = {dg: key for key, dg, cls, g, l in SC.geoms()}               # Amendment 1: failing GEOMETRY keys (via the view digest)
    failing = sorted({gk[C.gdigest(V[t]['g'])] for t, r in cv.items() if not all(r[a]['qualified'] for a in ('J16_8_O', 'FINE_O'))})
    res = {'N': N, 'label': label, 'views': out, 'failing_keys': failing,
           'PRECISION_QUALIFIED': bool(cv) and not failing}
    C.jd(res, root / 'analysis' / f'precisionC_{label}.json')
    print('PRECISIONC_QUALIFIED', label, res['PRECISION_QUALIFIED'], 'failing', ' '.join(failing), flush=True)


def levelsC(root):
    V = SC.eval_views(); out = {}
    for key, dg, cls, g, l in SC.geoms():
        tags = [t for t, v in V.items() if C.gdigest(v['g']) == dg]   # Amendment 1: every view read from this geometry's table
        lv = [N for N in (4096, 2048) if (root / 'stageC' / f'conJ_n{N}' / dg / 'DONE').exists() and
              all((root / 'stageC' / f'streams_n{N}' / f'stream_{t}_{j}.npz').exists() for t in tags for j in (0, 1))]
        out[key] = {'digest': dg, 'cls': cls, 'N': lv[0] if lv else None, 'views': tags}
    return out


def finalizeC(root):
    L = levelsC(root)
    assert all(x['N'] for x in L.values()), 'a Stage C geometry has no complete WL116B level'
    C.jd(L, root / 'analysis' / 'levelsC.json')
    (root / 'stageC' / 'conJ').mkdir(parents=True, exist_ok=True); (root / 'stageC' / 'streams').mkdir(parents=True, exist_ok=True)
    for key, x in L.items():
        AY.dlink(root / 'stageC' / 'conJ' / x['digest'], root / 'stageC' / f'conJ_n{x["N"]}' / x['digest'])
        for t in x['views']:
            for j in (0, 1):
                dst = root / 'stageC' / 'streams' / f'stream_{t}_{j}.npz'
                if not dst.exists():
                    os.link(root / 'stageC' / f'streams_n{x["N"]}' / f'stream_{t}_{j}.npz', dst)
    print('FINALIZEC', {k: x['N'] for k, x in L.items()}, flush=True)


def probesC(root, worker=False):
    L = json.loads((root / 'analysis' / 'levelsC.json').read_text())
    V = SC.fresh2_views(); items = []
    for i, key in enumerate(C.PROBE_F2_KEYS):
        v = V[f'{key}_W0']; g = v['g']; dg = C.gdigest(g)
        pl = C.probe_lights(g, 1, 100 + i)[0]
        d = root / 'stageC' / 'probeJ' / f'{dg}_L1'
        p = root / 'stageC' / 'capture' / f'capj_{key}_W0.npz'

        def build(cache, i=i, key=key, v=v, g=g, dg=dg, pl=pl, d=d, p=p):
            ctx = _ctx(cache, key, g)
            if not (d / 'DONE').exists():
                set_nj(L[key]['N'])
                meta = SA.construct_geometry(ctx, PT.Lights(pl), C.SEED_J_PROBE + 5000 + 100 * i + C.SO, d,
                                             dict({'key': key, 'digest': dg, 'probe_light': 1, 'light': pl, 'level_of_base_geometry': L[key]['N']}, **_xmeta()))
                print('PROBEJC', key, C.N_J, round(meta['seconds'], 1), 'b', C.CON_B, 'worker' if worker else 'main', flush=True)
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                pids = np.asarray(json.loads((SA.jdir(root, dg, 'stageC/conJ') / 'meta.json').read_text())['pids'], np.int64)
                img, cells = ctx.capture_j(PT.Lights(v['l']), dict(v['cam'], res=C.RES), C.RES, SPP, C.SEED_CAP + 500 + 10 * i + C.SO, pids, 16, 4, b=16)
                tmp = p.with_name(p.stem + '.tmp.npz')
                np.savez(tmp, meta=json.dumps({'tag': f'{key}_W0', 'seed': C.SEED_CAP + 500 + 10 * i + C.SO, 'spp': SPP}), pids=pids,
                         **{k: x.astype(np.float32) for k, x in cells.items()})
                os.replace(tmp, p)
                print('CAPJC', key, flush=True)
            cache.clear(); SX._free()
        items.append((d, lambda d=d, p=p: (d / 'DONE').exists() and p.exists(), build))
    build_all(items, worker)


def decideC(root):
    dec = json.loads((root / 'analysis' / 'stageC_decision.json').read_text())
    L = json.loads((root / 'analysis' / 'levelsC.json').read_text())
    V = SC.eval_views(); Ld = {x['digest']: x['N'] for x in L.values()}   # Amendment 1: level of the view's geometry (digest)
    prec = {}
    for N in (2048, 4096):
        p = root / 'analysis' / f'precisionC_n{N}.json'
        if p.exists():
            for t, r in json.loads(p.read_text())['views'].items():
                if Ld[C.gdigest(V[t]['g'])] == N:
                    prec[t] = r
    cv = {t: r for t, r in prec.items() if r['contact_valid']}
    unq = sorted(t for t, r in cv.items() if not all(r[a]['qualified'] for a in ('J16_8_O', 'FINE_O')))
    unq_f2 = [t for t in unq if cv[t]['cls'] == 'FRESH2']
    frac = 1 - len(unq) / max(len(cv), 1)
    precise = bool(not unq_f2 and frac >= 0.9)
    q = bool(dec['QUALIFIED'] and precise)
    if q:
        verdict = 'QUALIFIED'
    elif dec['QUALIFIED']:
        verdict = 'PRECISION_UNRESOLVED'
    else:
        verdict = 'NOT_QUALIFIED'
    out = {'original_rules': dec['rules'], 'original_QUALIFIED': dec['QUALIFIED'], 'levels': {k: x['N'] for k, x in L.items()},
           'n_contact_valid_precision': len(cv), 'unqualified_views': unq, 'unqualified_FRESH2': unq_f2, 'fraction_qualified': frac,
           'PRECISE': precise, 'QUALIFIED_116B': q, 'VERDICT': verdict}
    C.jd(out, root / 'analysis' / 'stageC_decision_116b.json')
    print('DECIDEC', json.dumps({k: out[k] for k in ('original_rules', 'fraction_qualified', 'unqualified_FRESH2', 'VERDICT')}), flush=True)


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    root = Path(root)
    if cmd == 'probesB':
        probesB(root)
    elif cmd == 'worker':                                     # Amendment 2: second construction process (same items, reverse order)
        kind = rest[0]
        if kind == 'probesB':
            probesB(root, worker=True)
        elif kind == 'conC':
            conC(root, int(rest[1]), rest[2:] or None, worker=True)
        elif kind == 'probesC':
            probesC(root, worker=True)
    elif cmd == 'conC':
        conC(root, int(rest[0]), rest[1:] or None)
    elif cmd == 'streamsC':
        streamsC(root, rest[0], rest[1:] or None)
    elif cmd == 'precisionC':
        precisionC(root, rest[0], rest[1])
    elif cmd == 'finalizeC':
        finalizeC(root)
    elif cmd == 'probesC':
        probesC(root)
    elif cmd == 'decideC':
        decideC(root)
    sys.stdout.flush(); os._exit(0)
