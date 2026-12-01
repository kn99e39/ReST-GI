"""WL113 (Denoise_Reconstructor) Stage B: representation contract qualification of the imported WL115 candidate on LabServer69.

  python stageB113.py ident        checkpoint sha256 and imported-code git-blob hashes against upstream/manifest113.json
  python stageB113.py smoke        one tiny frame + prior pass (CAR1) - executability
  python stageB113.py prefix       Ctx113.frame (native seeds) == Ctx115.readout_multi (same seeds), bitwise
  python stageB113.py tables       fresh-process learned tables (CAR1 incl. support, B1) vs the stored WL115 Stage D tables
  python stageB113.py streams      native 4096-spp readouts (CAR1, B1) vs the stored WL115 Stage D streams (same seeds)
  python stageB113.py cycle RUN    camera cycling V0 -> H1 -> V0 (frame + prior) in one process; saves for the cross-process check
  python stageB113.py cyclecmp     RUN a vs RUN b (separate processes) and the in-process revisit
  python stageB113.py edit         geometry revisit (SEQ_A_lift 0 -> 3 -> 0) and light superposition / scaling of tables and frames
  python stageB113.py semantics    component and primary-vertex prior maps (CAR1, CAR2, coarse B / Bq, historical WL100 coarse
                                   model under the same C-semantics stack) for the F0 cameras and two other states -> Stage C input
Rules (tolerances) are frozen in protocol/rep113.json stage_B before the run. Outputs: OUT/stageB/*.json|npz.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core113 as K  # noqa: E402

D = K.OUT / 'stageB'
PROTO = json.loads((HERE / 'protocol' / 'rep113.json').read_text())
RB = PROTO['stage_B']


def mrel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def rrmse(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).mean()) / max(np.sqrt((b ** 2).mean()), 1e-30))


def gpu_mem():
    try:
        import torch
        return {'torch_peak_alloc_MiB': torch.cuda.max_memory_allocated() / 2 ** 20}
    except Exception:
        return {}


def blob_sha1(path):
    import hashlib
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ ident
def ident():
    man = json.loads(K.MANIFEST.read_text())
    res = {'checkpoints': {}, 'code': {}}
    paths = {'CAR1': K.SR115 / 'stageC' / 'CAR1' / 'model.pt', 'CAR2': K.SR115 / 'stageC' / 'CAR2' / 'model.pt',
             'B1': K.C.WL114_ROOT / 'stageC' / 'B1' / 'model.pt', 'B2': K.C.WL114_ROOT / 'stageC' / 'B2' / 'model.pt'}
    for k, p in paths.items():
        h = K.sha256(p)
        res['checkpoints'][k] = {'path': str(p), 'sha256': h, 'equal': h == man['checkpoints'][k]['sha256']}
    hist = K.REPO / 'results' / 'ecro_material100' / 'sss' / 'model.pt'
    res['checkpoints']['HIST_WL100'] = {'path': str(hist), 'sha256': K.sha256(hist)}
    bad = [f for f, b in man['imported_blobs'].items() if blob_sha1(K.REPO / f) != b]
    res['code'] = {'files': len(man['imported_blobs']), 'mismatch': bad}
    res['pass'] = all(v['equal'] for k, v in res['checkpoints'].items() if 'equal' in v) and not bad
    K.jd(res, D / 'ident.json'); print('IDENT', res['pass'], flush=True)


# ------------------------------------------------------------------------------------------------------------------ smoke
def smoke():
    V = K.views(); v = V['F0_V0']; A = K.arms()
    t0 = time.perf_counter()
    tb = K.learned_tables(A['CAR1'], v['g'], v['l'], 'car')
    t1 = time.perf_counter()
    ctx = K.Ctx113(v['g'], 'C'); light = K.PT.Lights(v['l'])
    img = ctx.frame(light, dict(v['cam'], res=64), 64, 8, 113000001, {'CAR1': tb['rep']})
    pr = ctx.prior_pass(dict(v['cam'], res=64), 64, {'CAR1': tb['rep'], 'Bq': K.coarse_rep(tb['Bq'])})
    ok = all(np.isfinite(x).all() for x in list(img.values()) + [pr['CAR1'], pr['Bq']])
    res = {'pass': bool(ok and img['e1'].sum() > 0 and pr['cov'].mean() > 0.5), 'tables_s': t1 - t0, 'frame_prior_s': time.perf_counter() - t1,
           'means': {k: float(np.mean(x)) for k, x in img.items()}, 'prior_means': {k: float(np.mean(x)) for k, x in pr.items()},
           'support_patches': int(len(tb['pids'])), **gpu_mem()}
    K.jd(res, D / 'smoke.json'); print('SMOKE', res['pass'], flush=True)


# ------------------------------------------------------------------------------------------------------------------ prefix
def frame_ok(x, ref):
    """Amendment 1 frame-equality rule: equal up to float32 summation-order rounding of the GPU atomic pixel accumulation."""
    A1 = PROTO['stage_B_amendment_1']['frame_rule']
    return mrel(x, ref) <= A1['max_rel'] and rrmse(x, ref) <= A1['rel_rmse']


def prefix(run=''):
    V = K.views(); v = V['F0_V0']; A = K.arms()
    tb = K.learned_tables(A['CAR1'], v['g'], v['l'], 'car')
    ctx = K.Ctx113(v['g'], 'C'); light = K.PT.Lights(v['l']); res_ = RB['prefix']['res']; spp = RB['prefix']['spp']
    cam = dict(v['cam'], res=res_)
    a = ctx.readout_multi(light, cam, res_, spp, 11310010, {'CAR1': tb['rep']}, b=64)
    b = ctx.frame(light, cam, res_, spp, 11310010, {'CAR1': tb['rep']}, seed_mode='native', b=64)
    d = {k: float(np.abs(a[k] - b[k]).max()) for k in a}
    res = {'max_abs_diff': d, 'pass': all(x == 0.0 for x in d.values())}
    if run == 'r3':                       # amendment 1: native self-repeat control + tolerance rule
        a2 = ctx.readout_multi(light, cam, res_, spp, 11310010, {'CAR1': tb['rep']}, b=64)
        res = {'frame_vs_native': {k: {'max_rel': mrel(b[k], a[k]), 'rel_rmse': rrmse(b[k], a[k])} for k in a},
               'native_vs_native': {k: {'max_rel': mrel(a2[k], a[k]), 'rel_rmse': rrmse(a2[k], a[k]), 'bitwise': bool(np.array_equal(a2[k], a[k]))} for k in a},
               'rule': PROTO['stage_B_amendment_1']['frame_rule']}
        res['pass'] = all(frame_ok(b[k], a[k]) for k in a)
    K.jd(res, D / f"prefix{'_' + run if run else ''}.json"); print('PREFIX', run, res, flush=True)


# ------------------------------------------------------------------------------------------------------------------ tables
def tables():
    V = {v['key']: v for v in K.views().values()}; A = K.arms(); st = K.SR115 / 'stageD'; out = {}
    for key in RB['tables']['keys']:
        v = V[key]
        z = np.load(st / f'table_{key}_CAR1.npz')
        tb = K.learned_tables(A['CAR1'], v['g'], v['l'], 'car')
        Bt = K.learned_tables(A['B1'], v['g'], v['l'], 'dense')['T']; Bref = np.load(st / f'table_{key}_B1.npy')
        out[key] = {'CAR1_T4_max_rel': mrel(tb['T4'], z['T4']),
                    'CAR1_T16_max_rel': mrel(tb['T16'], z['T16']) if tb['T16'].shape == z['T16'].shape else float('inf'),
                    'CAR1_w_max_abs': float(np.abs(tb['w'] - z['w']).max()), 'CAR1_pids_equal': bool(np.array_equal(tb['pids'], z['pids'])),
                    'B1_max_rel': mrel(Bt, Bref)}
        K.release(); print('TABLES', key, out[key], flush=True)
    tol = RB['tables']['max_rel']
    ok = all(r['CAR1_pids_equal'] and r['CAR1_w_max_abs'] <= RB['tables']['w_max_abs'] and max(r['CAR1_T4_max_rel'], r['CAR1_T16_max_rel'], r['B1_max_rel']) <= tol
             for r in out.values())
    exact = all(max(r['CAR1_T4_max_rel'], r['CAR1_T16_max_rel'], r['B1_max_rel'], r['CAR1_w_max_abs']) == 0.0 for r in out.values())
    K.jd({'keys': out, 'pass': ok, 'bitwise': exact, 'rule': RB['tables']}, D / 'tables.json'); print('TABLES', ok, exact, flush=True)


# ------------------------------------------------------------------------------------------------------------------ streams
def streams():
    V = K.views(); A = K.arms(); st = K.SR115 / 'stageD'; out = {}
    for tag in RB['streams']['tags']:
        v = V[tag]
        z = np.load(st / f'stream_{tag}_0.npz'); meta = json.loads(str(z['meta']))
        reps = {'CAR1': K.learned_tables(A['CAR1'], v['g'], v['l'], 'car')['rep'], 'B1': K.learned_tables(A['B1'], v['g'], v['l'], 'dense')['rep']}
        K.release()
        ctx = K.Ctx113(v['g'], 'C'); light = K.PT.Lights(v['l'])
        t0 = time.perf_counter()
        img = ctx.frame(light, dict(v['cam'], res=K.RES), K.RES, RB['streams']['spp'], meta['seed'], reps, seed_mode='native', b=64)
        sec = time.perf_counter() - t0
        r = {'seed': meta['seed'], 'seconds': sec}
        for mine, ref in (('e1', 'ro_e1'), ('e2', 'ro_e2'), ('CAR1', 'hl|CAR1'), ('B1', 'hl|B1')):
            r[mine] = {'max_rel': mrel(img[mine], z[ref]), 'rel_rmse': rrmse(img[mine], z[ref]), 'bitwise': bool(np.array_equal(img[mine].astype(np.float32), z[ref]))}
        out[tag] = r; del ctx; K.release(); print('STREAM', tag, r, flush=True)
    R = RB['streams']
    ok = all(r[c]['rel_rmse'] <= (R['low_rel_rmse'] if c in ('e1', 'e2') else R['high_rel_rmse']) for r in out.values() for c in ('e1', 'e2', 'CAR1', 'B1'))
    K.jd({'tags': out, 'pass': ok, 'rule': R}, D / 'streams.json'); print('STREAMS', ok, flush=True)


# ------------------------------------------------------------------------------------------------------------------ cycle
def cycle(run):
    V = K.views(); A = K.arms(); v0 = V['F0_V0']; v1 = V['F0_H1']
    tb = K.learned_tables(A['CAR1'], v0['g'], v0['l'], 'car'); rep = {'CAR1': tb['rep']}; K.release()
    ctx = K.Ctx113(v0['g'], 'C'); light = K.PT.Lights(v0['l']); r_ = RB['cycle']['res']; spp = RB['cycle']['spp']; s = RB['cycle']['seed']
    seq = []
    for v in (v0, v1, v0):
        cam = dict(v['cam'], res=r_)
        f = ctx.frame(light, cam, r_, spp, s, rep); p = ctx.prior_pass(cam, r_, rep)
        seq.append({**{f'f_{k}': x for k, x in f.items()}, **{f'p_{k}': x for k, x in p.items()}})
    np.savez_compressed(D / f'cycle_{run}.npz', **{f'{i}_{k}': x for i, d in enumerate(seq) for k, x in d.items()})
    rev = {k: float(np.abs(seq[0][k] - seq[2][k]).max()) for k in seq[0]}
    diff01 = float(np.abs(seq[0]['p_CAR1'] - seq[1]['p_CAR1']).mean())
    K.jd({'revisit_max_abs': rev, 'revisit_pass': all(x == 0.0 for x in rev.values()), 'V0_vs_H1_prior_mean_abs': diff01}, D / f'cycle_{run}.json')
    print('CYCLE', run, rev, flush=True)


def cyclecmp(ra='a', rb='b', tag=''):
    a = np.load(D / f'cycle_{ra}.npz'); b = np.load(D / f'cycle_{rb}.npz')
    d = {k: float(np.abs(a[k] - b[k]).max()) for k in a.files}
    ja = json.loads((D / f'cycle_{ra}.json').read_text()); jb = json.loads((D / f'cycle_{rb}.json').read_text())
    res = {'cross_process_max_abs': d, 'cross_process_pass': all(x == 0.0 for x in d.values()),
           'revisit_pass': ja['revisit_pass'] and jb['revisit_pass'], 'views_differ': ja['V0_vs_H1_prior_mean_abs'] > 0}
    res['pass'] = res['cross_process_pass'] and res['revisit_pass'] and res['views_differ']
    if tag:                               # amendment 1: priors bitwise, frames within the summation-order rule
        pk = [k for k in a.files if '_p_' in k]; fk = [k for k in a.files if '_f_' in k]
        res['prior_cross_process_bitwise'] = all(np.array_equal(a[k], b[k]) for k in pk)
        res['prior_revisit_bitwise'] = all(np.array_equal(x[f'0_{k[2:]}'], x[f'2_{k[2:]}']) for x in (a, b) for k in pk if k.startswith('0_'))
        res['frame_cross_process_ok'] = all(frame_ok(b[k], a[k]) for k in fk)
        res['frame_revisit_ok'] = all(frame_ok(x[f'2_{k[2:]}'], x[f'0_{k[2:]}']) for x in (a, b) for k in fk if k.startswith('0_'))
        res['pass'] = (res['prior_cross_process_bitwise'] and res['prior_revisit_bitwise'] and res['frame_cross_process_ok']
                       and res['frame_revisit_ok'] and res['views_differ'])
    K.jd(res, D / f"cycle{'_' + tag if tag else ''}.json"); print('CYCLECMP', tag, res['pass'], flush=True)


# ------------------------------------------------------------------------------------------------------------------ edit
def edit():
    seqs = K.C.sequences(); A = K.arms(); out = {}
    q = seqs['SEQ_A_lift']; order = RB['edit']['revisit_states']
    tabs = []
    for i in order:
        tabs.append(K.learned_tables(A['CAR1'], q['states'][i], q['light'], 'car')); K.release()
    first, last = tabs[0], tabs[-1]
    out['geometry_revisit'] = {'states': order, 'T4_max_abs': float(np.abs(first['T4'] - last['T4']).max()),
                               'T16_max_abs': float(np.abs(first['T16'] - last['T16']).max()), 'pids_equal': bool(np.array_equal(first['pids'], last['pids'])),
                               'w_max_abs': float(np.abs(first['w'] - last['w']).max()),
                               'changed_between_states': float(np.abs(tabs[0]['T4'] - tabs[1]['T4']).max() / max(np.abs(tabs[0]['T4']).max(), 1e-30))}
    out['geometry_revisit']['pass'] = (out['geometry_revisit']['T4_max_abs'] == 0 and out['geometry_revisit']['T16_max_abs'] == 0
                                       and out['geometry_revisit']['pids_equal'] and out['geometry_revisit']['changed_between_states'] > 0)
    # light edit at fixed geometry: superposition over the lights and scaling (the candidate is linear in the source)
    V = K.views(); v = V['F0_V0']; L = list(v['l'])
    full = K.learned_tables(A['CAR1'], v['g'], L, 'car'); K.release()
    parts = []
    for i in range(len(L)):
        parts.append(K.learned_tables(A['CAR1'], v['g'], [L[i]], 'car')); K.release()
    same = all(np.array_equal(p['pids'], full['pids']) for p in parts)
    sup = {k: mrel(sum(p[k] for p in parts), full[k]) for k in ('T4', 'B', 'Bq')}
    sup['T16'] = mrel(sum(p['T16'] for p in parts), full['T16']) if same else float('inf')
    out['light_superposition'] = {'n_lights': len(L), 'max_rel': sup, 'pass': max(sup.values()) <= RB['edit']['superposition_max_rel'],
                                  'support_light_independent': same}
    # frame level: one-light-removed state renders through its own regenerated table (camera, seeds unchanged)
    if len(L) > 1:
        ctx = K.Ctx113(v['g'], 'C'); cam = dict(v['cam'], res=128)
        fa = ctx.frame(K.PT.Lights(L), cam, 128, 64, 113000003, {'CAR1': full['rep']})
        fb = ctx.frame(K.PT.Lights(L[1:]), cam, 128, 64, 113000003, {'CAR1': parts[1]['rep'] if len(L) == 2 else K.learned_tables(A['CAR1'], v['g'], L[1:], 'car')['rep']})
        out['light_edit_frame'] = {'e1_mean_ratio': float(fb['e1'].mean() / max(fa['e1'].mean(), 1e-30)),
                                   'hl_mean_ratio': float(fb['CAR1'].mean() / max(fa['CAR1'].mean(), 1e-30))}
    out['full_vs_selective'] = ('NOT APPLICABLE: the imported candidate regenerates the complete table (state rays, factors, support, '
                                'response) at every geometry / source state (evalD115.learned_car); no selective update is part of its '
                                'contract. Exactness of the update = fresh-process rebuild (tables) and revisit (above).')
    out['pass'] = out['geometry_revisit']['pass'] and out['light_superposition']['pass']
    K.jd(out, D / 'edit.json'); print('EDIT', out['pass'], flush=True)


# ------------------------------------------------------------------------------------------------------------------ semantics
def semantics():
    V = K.views(); A = K.arms(); R = RB['semantics']
    hist_path = K.REPO / 'results' / 'ecro_material100' / 'sss' / 'model.pt'
    done = {}
    for i, tag in enumerate(R['tags']):
        p = D / f'sem_{tag}.npz'
        if p.exists():
            continue
        v = V[tag]
        t0 = time.perf_counter()
        car1 = K.learned_tables(A['CAR1'], v['g'], v['l'], 'car'); K.release()
        car2 = K.learned_tables(A['CAR2'], v['g'], v['l'], 'car'); K.release()
        hist = K.learned_tables(hist_path, v['g'], v['l'], 'hist'); K.release()
        tg = time.perf_counter() - t0
        reps_hl = {'CAR1': car1['rep'], 'CAR2': car2['rep'], 'HIST': hist['rep']}
        reps_p = {'P_CAR1': car1['rep'], 'P_CAR2': car2['rep'], 'P_B1c': K.coarse_rep(car1['B']), 'P_Bq1': K.coarse_rep(car1['Bq']),
                  'P_Bq2': K.coarse_rep(car2['Bq']), 'P_HIST': hist['rep'], 'P_HISTq': K.coarse_rep(hist['Bq'])}
        ctx = K.Ctx113(v['g'], 'C'); light = K.PT.Lights(v['l']); cam = dict(v['cam'], res=K.RES)
        t1 = time.perf_counter()
        f = ctx.frame(light, cam, K.RES, R['spp'], R['seed0'] + i, reps_hl)
        tf = time.perf_counter() - t1
        t2 = time.perf_counter()
        pr = ctx.prior_pass(cam, K.RES, reps_p, nsub=R['nsub'])
        tp = time.perf_counter() - t2
        np.savez_compressed(p, meta=json.dumps({'tag': tag, 'key': v['key'], 'cls': v['cls'], 'spp': R['spp'], 'seed': R['seed0'] + i,
                                                'nsub': R['nsub'], 'tables_s': tg, 'frame_s': tf, 'prior_s': tp}),
                            **{f'x_{k}': x.astype(np.float32) for k, x in f.items()}, **{f'p_{k}': np.asarray(x, np.float32) for k, x in pr.items()},
                            Bq1=car1['Bq'], B1c=car1['B'], Bh=hist['B'], Bqh=hist['Bq'])
        del ctx; K.release()
        print('SEM', tag, round(tg, 1), round(tf, 1), round(tp, 2), flush=True)
    # summary statistics (descriptive; Stage C owns the diagnostics)
    for tag in R['tags']:
        z = np.load(D / f'sem_{tag}.npz')
        m = z['p_cov'] > 0.999
        sph = z['p_sph'] > 0.999
        X_gi = z['x_e2'] + z['x_CAR1']
        def st(P, X, mask):
            P = P[mask].ravel(); X = X[mask].ravel()
            return {'corr': float(np.corrcoef(P, X)[0, 1]) if P.std() > 0 and X.std() > 0 else None,
                    'rel_bias': float((P.sum() - X.sum()) / max(abs(X.sum()), 1e-30)), 'rel_l1': float(np.abs(P - X).sum() / max(np.abs(X).sum(), 1e-30))}
        done[tag] = {
            'P_CAR1_vs_e2+hl': {'all': st(z['p_P_CAR1'], X_gi, m), 'sphere': st(z['p_P_CAR1'], X_gi, m & sph), 'nonsphere': st(z['p_P_CAR1'], X_gi, m & ~sph)},
            'P_B1c_vs_e2+hl': {'all': st(z['p_P_B1c'], X_gi, m)},
            'P_Bq1_vs_e1': {'all': st(z['p_P_Bq1'], z['x_e1'], m), 'sphere': st(z['p_P_Bq1'], z['x_e1'], m & sph), 'nonsphere': st(z['p_P_Bq1'], z['x_e1'], m & ~sph)},
            'P_HIST_vs_e2+hlHIST': {'all': st(z['p_P_HIST'], z['x_e2'] + z['x_HIST'], m)},
            'P_HISTq_vs_e1': {'all': st(z['p_P_HISTq'], z['x_e1'], m)},
            'hl_CAR1_over_HIST_mean': float(z['x_CAR1'][m].mean() / max(z['x_HIST'][m].mean(), 1e-30)),
            'share': {k: float(z[f'x_{k}'][m].mean()) for k in ('e1', 'e2', 'CAR1', 'CAR2', 'HIST')}}
    K.jd(done, D / 'semantics.json'); print('SEMANTICS done', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    D.mkdir(parents=True, exist_ok=True)
    if cmd == 'cycle':
        cycle(sys.argv[2])
    elif cmd == 'prefix':
        prefix(sys.argv[2] if len(sys.argv) > 2 else '')
    elif cmd == 'cyclecmp' and len(sys.argv) > 2:
        cyclecmp(*sys.argv[2:5])
    else:
        {'ident': ident, 'smoke': smoke, 'prefix': prefix, 'tables': tables, 'streams': streams, 'cyclecmp': cyclecmp,
         'edit': edit, 'semantics': semantics}[cmd]()
    sys.stdout.flush(); os._exit(0)
