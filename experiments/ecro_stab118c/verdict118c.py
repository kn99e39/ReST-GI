"""WL118C verdict aggregation (frozen mapping of protocol/stageCD_118c.json), CPU only. Reads the pulled stageCD results.

    python verdict118c.py <stageCD_dir> <out.json>
Expects GATE_C.json, GATE_D.json (if Stage D ran), eval/tab_*_held.json, eval/img_bmw.json, eval/img_lr3.json, eval/lr3_nonreg.json,
eval/contract_*.json. Missing parts give NOT_RUN.
"""
import json, sys
from pathlib import Path


def J(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def table_rule(t, F):
    e = {k: (t['rel_l1'][k] - F[k]) / (1 - F[k]) for k in ('whole', 'single', 'global')}
    q = t['pred_over_target']
    return {'excess': e, 'F1': bool(all(v <= 0.25 for v in e.values())), 'F2': bool(all(0.8 <= q[k] <= 1.25 for k in q)), 'pred_over_target': q}


def main(rd, outp):
    rd = Path(rd); ev = rd / 'eval'
    gc, gd = J(rd / 'GATE_C.json'), J(rd / 'GATE_D.json')
    out = {'short_run_stabilization': 'NOT_RUN' if gc is None else ('SUPPORTED' if gc['GATE_C'] == 'PASS' else 'NOT_SUPPORTED')}
    if gc is None or gc['GATE_C'] != 'PASS' or gd is None:
        for k in ('full_training_stability', 'single_global_fidelity', 'cross_scene_non_regression', 'contracts'):
            out[k] = 'NOT_RUN'
        out['eligibility'] = 'NOT ELIGIBLE' + ('' if gc is None else f" (Stage C {gc['GATE_C']})")
        Path(outp).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); return
    runs = gd['runs']
    ft = {}
    for sc in ('bmw', 'lr3'):
        rs = {k: v for k, v in runs.items() if k.startswith(f'FULL_{sc}_')}
        n, k = len(rs), sum(v['stable_and_progress'] for v in rs.values())
        ft[sc] = {'realizations': n, 'stable_and_progress': k,
                  'verdict': 'SUPPORTED' if (k == n and n >= 2) else ('CONDITIONAL' if k > n / 2 else 'NOT_SUPPORTED')}
    out['full_training_stability'] = ft
    fid = {}
    img = {'bmw': J(ev / 'img_bmw.json'), 'lr3': J(ev / 'img_lr3.json')}
    for sc in ('bmw', 'lr3'):
        tab = J(ev / f'tab_{sc}_held.json') or {}
        stable = [t for t, v in runs.items() if t.startswith(f'FULL_{sc}_') and v['stable']]
        per = {}
        for t in stable:
            if t not in tab:
                continue
            r = table_rule(tab[t], tab[t]['target_noise_floor_rel_l1'])
            im = (img[sc] or {}).get('tags', {}).get(t)
            r['I1'] = im['I1'] if im else None; r['I2'] = im['I2'] if im else None
            r['I2_representation_limited'] = im['I2_representation_limited'] if im else None
            r['pass'] = bool(r['F1'] and r['F2'] and r['I1'])
            per[t] = r
        k = sum(v['pass'] for v in per.values())
        v = 'NOT_RUN' if not per else ('SUPPORTED' if k == len(per) else ('NOT_SUPPORTED' if k == 0 else 'CONDITIONAL'))
        fid[sc] = {'per_realization': per, 'verdict': v,
                   'physically_qualified_rendering': bool(per and all(x['I2'] and not x['I2_representation_limited'] for x in per.values()))}
    out['single_global_fidelity'] = fid
    nr = J(ev / 'lr3_nonreg.json')
    out['cross_scene_non_regression'] = nr['verdict'] if nr else 'NOT_RUN'
    con = [J(ev / f'contract_{sc}.json') for sc in ('bmw', 'lr3')]
    if all(c is not None for c in con):
        ok = all(v.get('pass', False) for c in con for t, v in c.items() if not t.startswith('_'))
        out['contracts'] = 'SUPPORTED' if ok else 'NOT_SUPPORTED'
    else:
        out['contracts'] = 'NOT_RUN'
    blockers = []
    if out['short_run_stabilization'] != 'SUPPORTED':
        blockers.append('Stage C')
    blockers += [f'full training {sc}' for sc in ft if ft[sc]['verdict'] != 'SUPPORTED']
    blockers += [f'fidelity {sc}' for sc in fid if fid[sc]['verdict'] != 'SUPPORTED']
    if out['cross_scene_non_regression'] != 'SUPPORTED':
        blockers.append('LR3 non-regression ' + out['cross_scene_non_regression'])
    if out['contracts'] != 'SUPPORTED':
        blockers.append('contracts')
    out['eligibility'] = 'ELIGIBLE (not adoption)' if not blockers else 'NOT ELIGIBLE'
    out['blockers'] = blockers
    Path(outp).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
