"""WL116 Stage F source-response validation (protocol stage_F.source_response, frozen).

  python srcF116.py refs    ROOT    independent references for L_b and L_ab at N9_W0 and SEQ_F_fresh2_3_W0 (two 4,096-spp deep passes each)
  python srcF116.py tables  ROOT    learned tables of CAM1 / CAM2 / CAR1 / B1 under L_a, L_b, L_ab = L_a + L_b and 2 L_a at both geometries:
                                    algebraic additivity / homogeneity, source independence of the transport state (factors, support,
                                    activation, modulation coefficients), and readout streams for L_b and L_ab (reference seeds)
  -> analysis/source_response.json (algebraic part); streams in stageF/streams for analyzeE116 (empirical part)
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_fd114', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro86', HERE.parent / 'ecro_material100'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import candidate115 as CA  # noqa: E402
import evalD115 as E5  # noqa: E402
import evalE116 as EE  # noqa: E402
import stageC116 as SC  # noqa: E402

T, PT = T6.T, T6.PT
SPP = C.dv(4096, 64)
TAGS = ('N9_W0', 'SEQ_F_fresh2_3_W0')


def setups():
    V = SC.fresh2_views(); out = {}
    for i, tag in enumerate(TAGS):
        v = V[tag]; la = v['l']
        lb = C.probe_lights(v['g'], 1, 300 + i)[0]
        out[tag] = {'v': v, 'lights': {'L_a': la, 'L_b': lb, 'L_ab': la + lb, '2L_a': [dict(x, rgb=[2 * c for c in x['rgb']]) for x in la]},
                    'seeds': {'L_b': [C.SEED_REF_SRC + 100 * i + j + C.SO for j in range(2)], 'L_ab': [C.SEED_REF_SRC + 100 * i + 10 + j + C.SO for j in range(2)]}}
    return out


def refs(root):
    d = root / 'stageF' / 'refs'; d.mkdir(parents=True, exist_ok=True)
    for tag, s in setups().items():
        v = s['v']; ctx = T6.Ctx116(v['g'], 'C'); cam = dict(v['cam'], res=C.RES)
        for L in ('L_b', 'L_ab'):
            for j, sd in enumerate(s['seeds'][L]):
                p = d / f'ref_{tag}_{L}_{j}.npz'
                if p.exists():
                    continue
                t0 = time.perf_counter()
                img, dg = ctx.deep_pass(PT.Lights(s['lights'][L]), cam, C.RES, SPP, sd, 24, b=64)
                tmp = p.with_name(p.stem + '.tmp.npz')
                np.savez_compressed(tmp, meta=json.dumps({'seed': sd, 'spp': SPP, 'light': s['lights'][L], 'seconds': time.perf_counter() - t0}),
                                    **{f'phys_{k}': x.astype(np.float32) for k, x in img.items()})
                os.replace(tmp, p)
                print('REFF', tag, L, j, round(time.perf_counter() - t0, 1), flush=True)
        del ctx


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def tables(root):
    A = EE.arms(root); rung = SC.selection()
    sd = root / 'stageF' / 'streams'; sd.mkdir(parents=True, exist_ok=True)
    res = {}
    for tag, s in setups().items():
        v = s['v']; r = {}
        tabs = {}
        for arm in ('CAM1', 'CAM2'):
            out = {L: EE.learned_carm(A[arm], v['g'], s['lights'][L], rung, return_factors=True) for L in s['lights']}
            rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))
            T4 = {L: o[0] for L, o in out.items()}; T16 = {L: o[1] for L, o in out.items()}
            fac_hash = {L: {k: h(x) for k, x in o[5].items()} for L, o in out.items()}
            state_same = all(fac_hash[L] == fac_hash['L_a'] for L in fac_hash) and all(np.array_equal(out[L][2], out['L_a'][2]) and
                                                                                     np.array_equal(out[L][3], out['L_a'][3]) and
                                                                                     np.array_equal(out[L][4], out['L_a'][4]) for L in out)
            r[arm] = {'additivity_T4': rel(T4['L_ab'], T4['L_a'] + T4['L_b']), 'additivity_T16': rel(T16['L_ab'], T16['L_a'] + T16['L_b']),
                      'homogeneity_T4': rel(T4['2L_a'], 2 * T4['L_a']), 'homogeneity_T16': rel(T16['2L_a'], 2 * T16['L_a']),
                      'state_identical_across_sources': bool(state_same)}
            for L in ('L_b', 'L_ab'):
                o = out[L]; tabs[f'{arm}|{L}'] = EE.carm_rep(o[0], o[1], o[2], o[3], o[4], rung)
            del out
        for arm in ('CAR1',):
            for L in ('L_b', 'L_ab'):
                T4, T16, w, pids = E5.learned_car(A[arm], v['g'], s['lights'][L]); tabs[f'{arm}|{L}'] = CA.rep(T4, T16, w, pids)
        for arm in ('B1',):
            for L in ('L_b', 'L_ab'):
                tabs[f'{arm}|{L}'] = T.pc_uniform(E5.learned_dense(A[arm], v['g'], s['lights'][L]), 4)
        r['pass_algebraic'] = bool(all(max(r[a][k] for k in r[a] if k.startswith(('add', 'homo'))) <= 1e-5 and r[a]['state_identical_across_sources'] for a in ('CAM1', 'CAM2')))
        res[tag] = r
        import torch, gc
        gc.collect(); torch.cuda.empty_cache()
        ctx = T6.Ctx116(v['g'], 'C')
        for L in ('L_b', 'L_ab'):
            reps = {k.split('|')[0]: x for k, x in tabs.items() if k.endswith('|' + L)}
            for j, seed in enumerate(s['seeds'][L]):
                p = sd / f'stream_{tag}_{L}_{j}.npz'
                if p.exists():
                    continue
                img = ctx.readout_multi(PT.Lights(s['lights'][L]), dict(v['cam'], res=C.RES), C.RES, SPP, seed, reps, b=64, group=5)
                rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32), **{f'hl|{n}': img[n].astype(np.float32) for n in reps}}
                tmp = p.with_name(p.stem + '.tmp.npz'); np.savez_compressed(tmp, **rec); os.replace(tmp, p)
                print('STREAMF', tag, L, j, flush=True)
        del ctx, tabs
        print('SRC', tag, json.dumps(r), flush=True)
    (root / 'analysis').mkdir(exist_ok=True)
    C.jd(res, root / 'analysis' / 'source_response.json')


if __name__ == '__main__':
    cmd, root = sys.argv[1:3]
    {'refs': refs, 'tables': tables}[cmd](Path(root))
    sys.stdout.flush(); os._exit(0)
