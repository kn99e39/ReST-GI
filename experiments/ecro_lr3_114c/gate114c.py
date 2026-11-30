"""WL114C stability gate (protocol stability_rule_per_run): per run S1-S4 + descriptive statistics; recipe STABLE iff all runs pass.
  python gate114c.py RESULTS_ROOT RECIPE      -> RESULTS_ROOT/gate_<RECIPE>.json
"""
import json, sys
from pathlib import Path

R, rec = Path(sys.argv[1]), sys.argv[2]
SEEDS, DEPTHS = (10202, 10203, 10208), ('D6', 'F')
out = {'recipe': rec, 'runs': {}}
for s in SEEDS:
    for d in DEPTHS:
        o = R / rec / f'{d}_{s}'
        if not (o / 'training.json').exists():
            out['runs'][f'{d}_{s}'] = {'missing': True, 'stable': False}; continue
        t = json.loads((o / 'training.json').read_text())
        st = [json.loads(l) for l in open(o / 'steps.jsonl')]
        vh = t['val_history']
        S1 = t['failure'] is None
        S2 = not t['collapsed']
        S3 = all(v['whole_rel_l1'] < 0.99 for v in vh if v['step'] >= 4000)
        dead = [(x['step'], k) for x in st if x['step'] > 2000 for k in ('c', 'a', 'Q', 'P') if x[k][2] >= 0.5]
        S4 = not dead
        pts = [(x['pred_over_target'], x['step']) for x in st]
        mn = min(pts)
        out['runs'][f'{d}_{s}'] = {'S1_finite': S1, 'S2_not_collapsed': S2, 'S3_no_transient_collapse': S3, 'S4_no_dead_head': S4,
                                   'stable': bool(S1 and S2 and S3 and S4), 'final_val_whole_rel_l1': t['validation']['whole_rel_l1'],
                                   'val_trajectory': [[v['step'], round(v['whole_rel_l1'], 4)] for v in vh],
                                   'min_pred_over_target': mn[0], 'step_of_min': mn[1], 'first_dead_head': dead[0] if dead else None,
                                   'max_gnorm_pre': max(x['gnorm_pre'] for x in st), 'train_s': t['train_s'], 'peak_mib': t['peak_mib'],
                                   'resumed_from_step': t.get('resumed_from_step', 0), 'init_sha256': t['init_sha256'], 'checkpoint_sha256': t['checkpoint_sha256']}
out['recipe_STABLE'] = all(r['stable'] for r in out['runs'].values())
out['matched_init_within_pairs'] = all(out['runs'].get(f'D6_{s}', {}).get('init_sha256') == out['runs'].get(f'F_{s}', {}).get('init_sha256') for s in SEEDS)
json.dump(out, open(R / f'gate_{rec}.json', 'w'), indent=1)
print(json.dumps({'recipe_STABLE': out['recipe_STABLE'], 'matched_init': out['matched_init_within_pairs'],
                  'runs': {k: [v.get('stable'), round(v.get('final_val_whole_rel_l1', -1), 4)] for k, v in out['runs'].items()}}))
