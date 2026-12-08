"""WL118D Stage A3 rules (protocol/stageA_118d.json, fixed before any A3 evidence) evaluated from eval118d outputs.

Run tags: <loss>_<tgt>_s<seed>@<step>   loss in own / prd, tgt in ord (stored 64-spp targets) / hp (1,024-spp targets).
Sets: EVAL (independent 2 x 512-spp targets of the 48 training lights), DEVHP (2 x 2,048-spp targets of the 16 dev lights, unseen
sources), VAL118C (stored 2 x 128-spp dev items, WL118C comparability).
  C4form(r)  every component: rel_l1 <= progress_thr (= (1 + floor) / 2 of that set) and 0.5 <= pred_over_target <= 2
  L1  reliable-target learnability on training sources: C4form on EVAL at step 3000, both seeds          (per scene, loss)
  L2  noisy supervision is a failure cause: [L1(loss, hp) and not L1(loss, ord)] or EVAL whole nc_rel_rmse(hp) <= 0.8 x (ord)
      on both seeds                                                                                     (per scene, loss)
  L3  generalisation to unseen sources: C4form on DEVHP at step 3000, both seeds                       (per scene, loss, tgt)
  L4  OWN collapse is supervision-noise driven: own_ord shows the WL118B historical collapse on both seeds and own_hp on neither
  A3x conditional horizon extension (BMW27 only): if neither own_hp nor prd_hp meets L1, take the hp arm with the lower mean EVAL
      whole rel L1 at 3000; if its EVAL whole rel L1 fell by >= 0.05 from 2000 to 3000 on both seeds, continue it to 9,000 steps
      (both seeds) from ckpt_03000 and evaluate L1 again at 9000 (L1x)

    python decide118d.py a3  <results_dir> <out_json>        (writes A3X.txt with 'none' or the arm name)
    python decide118d.py a3x <results_dir> <out_json>
    python decide118d.py a12 <results_dir> <out_json>        (A1 N1-N4, A2 R1-R3, evaluation completeness; see a12)
A3x: the arm is the lower-error hp arm among both; it is extended only if it is eligible (scored at 2000 / 3000 on both seeds
and ckpt_03000.pt exists); otherwise no extension.
"""
import json, sys
from pathlib import Path

import numpy as np

SEEDS = (10202, 10203)
COMPS = ('whole', 'single', 'global')


def c4(r):
    return all(r[c]['rel_l1'] <= r[c]['progress_thr'] and 0.5 <= r[c]['pred_over_target'] <= 2 for c in COMPS)


def collapsed(steps_path):
    rows = [json.loads(l) for l in open(steps_path)]
    v = [(r['step'], r['pred_over_target']) for r in rows if 'pred_over_target' in r]
    for i, (s, p) in enumerate(v):
        if s > 25 and p < 0.05 and all(q < 0.2 for _, q in v[i + 1:]):
            return True
    return False


def load(rd, scene, set_):
    p = Path(rd) / 'eval' / f'eval_{scene}_{set_}.json'
    return json.loads(p.read_text()) if p.exists() else {}


def a3(rd, out):
    res = {}
    for scene in ('bmw', 'lr3'):
        E, D = load(rd, scene, 'EVAL'), load(rd, scene, 'DEVHP')
        g = lambda S, loss, tgt, seed, step=3000: S.get(f'{loss}_{tgt}_s{seed}@{step}')
        sc = {'L1': {}, 'L2': {}, 'L3': {}, 'detail': {}}
        for loss in ('own', 'prd'):
            for tgt in ('ord', 'hp'):
                rs = [g(E, loss, tgt, s) for s in SEEDS]; ds = [g(D, loss, tgt, s) for s in SEEDS]
                sc['detail'][f'{loss}_{tgt}'] = {'EVAL_C4form': [bool(r and c4(r)) for r in rs], 'DEVHP_C4form': [bool(r and c4(r)) for r in ds],
                                                 'EVAL_whole_rel_l1': [r['whole']['rel_l1'] if r else None for r in rs],
                                                 'EVAL_whole_nc_rel_rmse': [r['whole']['nc_rel_rmse'] if r else None for r in rs],
                                                 'collapsed': [collapsed(Path(rd) / 'runs' / f'{scene}_{loss}_{tgt}_s{s}' / 'steps.jsonl') for s in SEEDS]}
                sc['L3'][f'{loss}_{tgt}'] = all(sc['detail'][f'{loss}_{tgt}']['DEVHP_C4form'])
            sc['L1'][loss] = all(sc['detail'][f'{loss}_hp']['EVAL_C4form'])
            l1_ord = all(sc['detail'][f'{loss}_ord']['EVAL_C4form'])
            nh, no = sc['detail'][f'{loss}_hp']['EVAL_whole_nc_rel_rmse'], sc['detail'][f'{loss}_ord']['EVAL_whole_nc_rel_rmse']
            sc['L2'][loss] = bool((sc['L1'][loss] and not l1_ord) or all(h is not None and o is not None and h <= 0.8 * o for h, o in zip(nh, no)))
            sc['detail'][f'{loss}_ord']['L1_equivalent'] = l1_ord
        sc['L4'] = all(sc['detail']['own_ord']['collapsed']) and not any(sc['detail']['own_hp']['collapsed'])
        res[scene] = sc
    E = load(rd, 'bmw', 'EVAL')
    a3x = 'none'
    if not (res['bmw']['L1']['own'] or res['bmw']['L1']['prd']):
        # eligible only if both seeds have scored checkpoints at 2000 and 3000 and an actual ckpt_03000.pt to resume (a run stopped early is not extended)
        ok = lambda loss: all(f'{loss}_hp_s{s}@{st}' in E for s in SEEDS for st in (2000, 3000)) and \
            all((Path(rd) / 'runs' / f'bmw_{loss}_hp_s{s}' / 'ckpt_03000.pt').exists() for s in SEEDS)
        m = {loss: sum(E[f'{loss}_hp_s{s}@3000']['whole']['rel_l1'] for s in SEEDS) / 2 for loss in ('own', 'prd')
             if all(f'{loss}_hp_s{s}@3000' in E for s in SEEDS)}
        best = min(m, key=m.get) if m else None
        res['A3x_eligibility'] = {'best_hp_arm': best, 'eligible': bool(best and ok(best))}
        if best and ok(best):
            drop = [E[f'{best}_hp_s{s}@2000']['whole']['rel_l1'] - E[f'{best}_hp_s{s}@3000']['whole']['rel_l1'] for s in SEEDS]
            res['A3x_rule'] = {'best_hp_arm': best, 'mean_EVAL_whole_rel_l1_3000': m, 'drop_2000_to_3000': drop}
            if all(d >= 0.05 for d in drop):
                a3x = best
    res['A3x'] = a3x
    Path(out).write_text(json.dumps(res, indent=1))
    (Path(rd) / 'A3X.txt').write_text(a3x + '\n')
    print('A3', json.dumps({s: {k: res[s][k] for k in ('L1', 'L2', 'L4')} for s in ('bmw', 'lr3')}), 'A3X', a3x, flush=True)


def a3x(rd, out):
    arm = (Path(rd) / 'A3X.txt').read_text().strip()
    E = load(rd, 'bmw', 'EVAL')
    r = {'arm': arm, 'C4form_EVAL_9000': [bool(E.get(f'{arm}_hp_s{s}@9000') and c4(E[f'{arm}_hp_s{s}@9000'])) for s in SEEDS],
         'EVAL_whole_rel_l1': {st: [E.get(f'{arm}_hp_s{s}@{st}', {}).get('whole', {}).get('rel_l1') for s in SEEDS] for st in (3000, 5000, 7000, 9000)}}
    r['L1x'] = all(r['C4form_EVAL_9000'])
    Path(out).write_text(json.dumps(r, indent=1))
    print('A3X_RESULT', json.dumps(r), flush=True)


def a12(rd, out):
    """A1 rules N1-N4 (pooled per scene; N3 'largest budget' = 1,024 spp, the largest budget every light has), A2 rules R1-R3 /
    established / valid_comparison (R2 / R3 bias and SE from the CG group bias, 7 degrees of freedom), and the evaluation-
    completeness part of M_e (A1: 16 lights per scene; A3: every one of the 16 runs scored at 3,000 on EVAL)."""
    rd = Path(rd); r = {}
    for scene in ('bmw', 'lr3'):
        a = json.loads((rd / f'a1_{scene}.json').read_text())
        P = a['pooled_weighted_by_light_sum_P']; L = a['loss_scale']
        pl = a['per_light']; w = np.array([x['comp']['whole']['sum_P'] for x in pl]); w = w / w.sum()
        ref01 = float(sum(wi * x['comp']['whole']['ref_top01_share'] for wi, x in zip(w, pl)))
        g = lambda spp: L[spp]['own']['gamma_common']['median'] / L[spp]['prd']['gamma_common']['median']
        vr = {c: {spp: P[c][spp]['var_ratio'] for spp in ('64', '128', '256', '512')} for c in COMPS}
        r[scene] = {'n_lights': len(pl), 'A1_established': len(pl) == 16,
                    'N1': {'value': P['whole']['64']['energy_frac_rse_gt_1'], 'holds': P['whole']['64']['energy_frac_rse_gt_1'] >= 0.5},
                    'N2': {'var_ratio': vr, 'holds': all(0.5 <= v <= 2 for c in vr for v in vr[c].values())},
                    'N3': {'ref_top01_share': ref01, 'top1_precision_1024': P['whole']['1024']['top1_precision'],
                           'holds': ref01 >= 0.10 and P['whole']['1024']['top1_precision'] >= 0.8},
                    'N4': {'ratio_64': g('64'), 'ratio_1024': g('1024'), 'holds': g('64') <= 0.5 and g('1024') >= 2 * g('64')}}
        E = load(rd, scene, 'EVAL')
        miss = [f'{l}_{t}_s{s}@3000' for l in ('own', 'prd') for t in ('ord', 'hp') for s in SEEDS if f'{l}_{t}_s{s}@3000' not in E]
        r[scene]['A3_established'] = not miss; r[scene]['A3_missing'] = miss
    a2 = json.loads((rd / 'a2.json').read_text())
    c0 = a2['C0_wl118c_condition']['HIGH']['rel_l1']; full = a2['C1_ladder'][-1]
    c2 = a2['C2']['block16']; c4 = a2['C4_LOW']['block16']; gh = a2['CG_group_bias']['HIGH']['pooled']; gl = a2['CG_group_bias']['LOW']['pooled']
    r['A2'] = {'C0_HIGH_rel_l1': c0, 'full_precision': full,
               'R1': {'holds': full['rel_l1'] <= 0.5 * c0},
               'C2_block16_established': c2['established'], 'valid_comparison': c2['established'],
               'R2': {'nc_sys_rel_rmse_block16': c2['nc_sys_rel_rmse'], 'bias': gh['bias'], 'se': gh['se'],
                      'representation_limited': bool(c2['established'] and (c2['nc_sys_rel_rmse'] >= 0.25 or (abs(gh['bias']) >= 0.10 and abs(gh['bias']) > 3 * gh['se'])))},
               'R3': {'nc_sys_rel_rmse_block16': c4['nc_sys_rel_rmse'], 'bias': gl['bias'], 'se': gl['se'],
                      'LOW_equivalent': bool(c4['nc_sys_rel_rmse'] <= 0.02 and abs(gl['bias']) <= 0.01)}}
    r['M_e_evaluation_incomplete'] = not all(r[s]['A1_established'] and r[s]['A3_established'] for s in ('bmw', 'lr3'))
    Path(out).write_text(json.dumps(r, indent=1))
    print('A12', json.dumps({s: {k: r[s][k]['holds'] for k in ('N1', 'N2', 'N3', 'N4')} for s in ('bmw', 'lr3')}),
          json.dumps({k: r['A2'][k] for k in ('R1', 'valid_comparison')}), 'M_e', r['M_e_evaluation_incomplete'], flush=True)


if __name__ == '__main__':
    {'a3': a3, 'a3x': a3x, 'a12': a12}[sys.argv[1]](*sys.argv[2:])
