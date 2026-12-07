"""WL118C frozen gates (protocol/stageCD_118c.json), computed automatically by the server chain.

  python gate118c.py floor <scene> <data_root> <lo:hi> <out.json>      (merged into out.json under the scene key)
        target noise floor of rel L1 per component on validation items [lo, hi): F_c = sum |h0 - h1| / 2 / sum t, t = (h0 + h1) / 2
        (the expected rel L1 of the expectation itself against the averaged target, exact for Gaussian noise; an estimate otherwise)
  python gate118c.py stageC <results_dir> <floors.json> <out.json>
        Stage C short-run gate over CAND_{bmw,lr3}_s{10202,10203,10208} and their matched BASE_* runs (criteria C1-C6)
  python gate118c.py stageD <results_dir> <floors.json> <out.json> FULL_<scene>_s<seed> [...]
        Stage D full-training stability rule (WL114C S1-S4 verbatim + WL118B collapse + the Stage C progress rule at the end) over
        the whole 24,000-step run: steps 1-3000 from CAND_<scene>_s<seed> (Stage C), 3001-24000 from FULL_<scene>_s<seed> (resumed
        from its step-3000 checkpoint)
"""
import json, sys
from pathlib import Path

import numpy as np

SEEDS = (10202, 10203, 10208)
SCENES = ('bmw', 'lr3')


def floor(scene, data_root, rng, outp):
    lo, hi = (int(x) for x in rng.split(':'))
    files = sorted((Path(data_root) / 'val').glob('g*.npz'))[lo:hi]
    n = np.zeros(3); t = np.zeros(3)
    for f in files:
        z = np.load(f)
        h = {0: (z['f2'].astype(np.float64), z['fhF'].astype(np.float64)), 1: (z['f2b'].astype(np.float64), z['fhFb'].astype(np.float64))}
        for i, (x0, x1) in enumerate([(h[0][0] + h[0][1], h[1][0] + h[1][1]), (h[0][0], h[1][0]), (h[0][1], h[1][1])]):
            n[i] += np.abs(x0 - x1).sum() / 2; t[i] += (0.5 * (x0 + x1)).sum()
    F = (n / t).tolist()
    res = {'items': [f.name for f in files], 'floor_rel_l1_whole_single_global': F,
           'progress_threshold_whole_single_global': [(1 + x) / 2 for x in F]}
    allf = json.loads(Path(outp).read_text()) if Path(outp).exists() else {}
    allf[scene] = res
    Path(outp).write_text(json.dumps(allf, indent=1)); print(scene, json.dumps(res))


def load(rd):
    rd = Path(rd)
    res = json.loads((rd / 'result.json').read_text())
    steps = [json.loads(l) for l in open(rd / 'steps.jsonl')]
    return res, steps


def hist_collapse(steps):
    """WL118B: prediction / target < 0.05 at some step > 25 and never > 0.2 afterwards within the run."""
    first = next((i for i, r in enumerate(steps) if r['step'] > 25 and 'pred_over_target' in r and r['pred_over_target'] < 0.05), None)
    if first is None:
        return False, None
    return (not any(r.get('pred_over_target', 0) > 0.2 for r in steps[first:])), steps[first]['step']


def vat(res, step):
    v = [h for h in res['val_history'] if h['step'] == step]
    return v[0] if v else None


def progress(v, thr):
    """C4: rel L1 per component <= (1 + F_c) / 2 and validation prediction / target per component in [0.5, 2]."""
    r, q = v['rel_l1_whole_single_global'], v['pred_over_target_whole_single_global']
    return {'rel_l1': r, 'threshold': thr, 'pred_over_target': q,
            'pass': bool(all(x <= y for x, y in zip(r, thr)) and all(0.5 <= x <= 2.0 for x in q))}


def stage_c_run(rd, thr, horizon=3000):
    res, steps = load(rd)
    out = {'status': res['status'], 'last_step': res['last_step'], 'seconds': res['seconds'], 'peak_mib': res['peak_mib']}
    out['C1_finite_complete'] = bool(res['status'] == 'completed' and res['last_step'] == horizon)
    col, at = hist_collapse(steps); out['historical_collapse_WL118B'] = col; out['first_below_005_step'] = at
    out['C2_no_historical_collapse'] = not col
    late = [r for r in steps if horizon - 500 < r['step'] <= horizon]
    if late:
        med = lambda k: float(np.median([r[k] for r in late]))
        out['late_medians'] = {'pred_over_target': med('pred_over_target'), 'single_over_t2': med('single_over_t2'),
                               'global_over_th': med('global_over_th'), **{f'dead_{h}': med(f'dead_{h}') for h in 'caQP'}}
        m = out['late_medians']
        out['C3_no_persistent_dead_output'] = bool(0.5 <= m['pred_over_target'] <= 2 and 1 / 3 <= m['single_over_t2'] <= 3 and
                                                   1 / 3 <= m['global_over_th'] <= 3 and all(m[f'dead_{h}'] < 0.5 for h in 'caQP'))
    else:
        out['C3_no_persistent_dead_output'] = False
    v3, v2 = vat(res, horizon), vat(res, horizon - 1000)
    out['C4_component_progress'] = progress(v3, thr) if v3 else {'pass': False}
    lw = [r['pred_over_target'] for r in steps if horizon - 1000 < r['step'] <= horizon and 'pred_over_target' in r]
    out['C5_late_stability'] = {'min_train_pred_over_target_last_1000': float(min(lw)) if lw else None,
                                'val_whole_at_horizon': v3['rel_l1_whole_single_global'][0] if v3 else None,
                                'val_whole_1000_before': v2['rel_l1_whole_single_global'][0] if v2 else None}
    c5 = out['C5_late_stability']
    c5['pass'] = bool(lw and v3 and v2 and c5['min_train_pred_over_target_last_1000'] >= 0.05 and c5['val_whole_at_horizon'] <= c5['val_whole_1000_before'] + 0.05)
    return out


def last_val(rd):
    res = json.loads((Path(rd) / 'result.json').read_text())
    return res['val_history'][-1] if res['val_history'] else None


def stage_c(rdir, floors, outp):
    rdir = Path(rdir); fl = json.loads(Path(floors).read_text())
    res = {'protocol': 'wl118c_stageCD_v1', 'floors': fl, 'runs': {}}
    ok = True
    for sc in SCENES:
        thr = fl[sc]['progress_threshold_whole_single_global']
        for s in SEEDS:
            c = rdir / f'CAND_{sc}_s{s}'; b = rdir / f'BASE_{sc}_s{s}'
            r = stage_c_run(c, thr)
            vb = last_val(b); vc = vat(json.loads((c / 'result.json').read_text()), 3000)
            bres = json.loads((b / 'result.json').read_text())
            r['baseline'] = {'status': bres['status'], 'last_step': bres['last_step'], 'last_val': vb,
                             'historical_collapse_WL118B': hist_collapse(load(b)[1])[0]}
            if vb is None or vc is None:
                r['C6_matched'] = {'pass': False, 'reason': 'missing validation'}
            elif sc == 'bmw':
                r['C6_matched'] = {'rule': 'candidate val whole rel L1 at 3000 <= baseline val whole rel L1 at its last validation',
                                   'pass': bool(vc['rel_l1_whole_single_global'][0] <= vb['rel_l1_whole_single_global'][0])}
            else:
                lim = [1.10 * x + 0.01 for x in vb['rel_l1_whole_single_global']]
                r['C6_matched'] = {'rule': 'candidate val rel L1 per component at 3000 <= 1.10 x baseline (same seed, step 3000) + 0.01',
                                   'limit': lim, 'pass': bool(vb['step'] == 3000 and all(x <= y for x, y in zip(vc['rel_l1_whole_single_global'], lim)))}
            r['pass'] = bool(r['C1_finite_complete'] and r['C2_no_historical_collapse'] and r['C3_no_persistent_dead_output'] and
                             r['C4_component_progress']['pass'] and r['C5_late_stability']['pass'] and r['C6_matched']['pass'])
            res['runs'][f'CAND_{sc}_s{s}'] = r
            ok = ok and r['pass']
    res['GATE_C'] = 'PASS' if ok else 'FAIL'
    Path(outp).write_text(json.dumps(res, indent=1)); print('GATE_C', res['GATE_C'])
    for k, v in res['runs'].items():
        print(k, v['pass'], {c: (v[c]['pass'] if isinstance(v[c], dict) else v[c]) for c in ('C1_finite_complete', 'C2_no_historical_collapse',
              'C3_no_persistent_dead_output', 'C4_component_progress', 'C5_late_stability', 'C6_matched')})


def stage_d(rdir, floors, outp, tags):
    rdir = Path(rdir); fl = json.loads(Path(floors).read_text())
    res = json.loads(Path(outp).read_text()) if Path(outp).exists() else {'protocol': 'wl118c_stageCD_v1', 'runs': {}}
    for tag in tags:
        sc = tag.split('_')[1]
        r_, steps = load(rdir / tag)
        steps = load(rdir / tag.replace('FULL_', 'CAND_'))[1] + steps
        vh = r_['val_history']
        o = {'status': r_['status'], 'last_step': r_['last_step'], 'seconds': r_['seconds'], 'peak_mib': r_['peak_mib']}
        o['S1_finite'] = bool(r_['status'] == 'completed' and r_['last_step'] == 24000)
        o['S2_not_collapsed'] = bool(vh and vh[-1]['step'] == 24000 and vh[-1]['rel_l1_whole_single_global'][0] < 0.99)
        o['S3_no_transient_collapse'] = bool(all(h['rel_l1_whole_single_global'][0] < 0.99 for h in vh if h['step'] >= 4000))
        o['S4_no_dead_head'] = bool(all(r.get(f'dead_{h}', 0.0) < 0.5 for r in steps if r['step'] > 2000 for h in 'caQP'))
        col, _ = hist_collapse(steps); o['historical_collapse_WL118B'] = col
        o['final_progress'] = progress(vh[-1], fl[sc]['progress_threshold_whole_single_global']) if vh and vh[-1]['step'] == 24000 else {'pass': False}
        o['stable'] = bool(o['S1_finite'] and o['S2_not_collapsed'] and o['S3_no_transient_collapse'] and o['S4_no_dead_head'] and not col)
        o['stable_and_progress'] = bool(o['stable'] and o['final_progress']['pass'])
        res['runs'][tag] = o
        print(tag, o['stable'], o['stable_and_progress'])
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'floor':
        floor(*sys.argv[2:6])
    elif cmd == 'stageC':
        stage_c(*sys.argv[2:5])
    elif cmd == 'stageD':
        stage_d(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
