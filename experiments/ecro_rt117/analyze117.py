"""WL117 analysis: aggregates the LabServer69 outputs (out/dev, out/prim) and the WL101 historical evidence (B0) into
analysis117.json (tables used by the worklog and figures).

  python analyze117.py OUT_ROOT [B0_ROOT]       OUT_ROOT = local copy of ~/rest_rt117/out; B0_ROOT = results/ecro_dyn101/evidence69
"""
import json, sys
from pathlib import Path

OBJ = {'optimal_10ms': 10.0, 'preferred_15ms': 15.0, 'acceptable_20ms': 20.0}


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def meets(ms):
    return {k: (ms is not None and ms <= v) for k, v in OBJ.items()}


def lr3(phase_dir):
    out = {}
    for p in sorted((phase_dir / 'lr3').glob('*.json')):
        d = jl(p)
        ops = {k: {kk: v.get(kk) for kk in ('median_ms', 'p95_ms', 'p99_ms', 'min_ms', 'max_ms', 'n', 'cold_ms', 'syncs_per_op')} | {'peak_alloc_mib': v['mem']['max_allocated_mib'], 'peak_reserved_mib': v['mem']['max_reserved_mib']}
               for k, v in d['ops'].items()}
        out[p.stem] = {'mode': d['mode'], 'uncontended': d.get('uncontended'), 'mitsuba': d['versions']['mitsuba'], 'torch': d['versions']['torch'],
                       'init': d['init'], 'ops': ops, 'persistent_bytes': d.get('persistent_bytes'), 'quick': d.get('quick')}
    ref = out.get('B1')
    if ref:
        for k, v in out.items():
            for op, r in v['ops'].items():
                b = ref['ops'].get(op, {}).get('median_ms')
                r['speedup_vs_B1'] = (b / r['median_ms']) if (b and r['median_ms']) else None
                r['objectives'] = meets(r['median_ms'])
    return out


def scene86(phase_dir, b0):
    rows = {}
    for p in sorted((phase_dir / 'scene86').glob('*.json')):
        d = jl(p)
        s = d['summary']
        rows[p.stem] = {'N': d['N'], 'arm': d['arm'], 'workload': d['workload'],
                        'dynamic_frame_ms': {k: {'median': v['median'], 'p95': v.get('p95'), 'p99': v.get('p99')} for k, v in s['dynamic_frame_ms'].items()},
                        'parts_median_ms': {k: v['median'] for k, v in s['parts_ms'].items()},
                        'static_frame_ms': {k: v['median'] for k, v in d.get('static_frame_ms', {}).items()},
                        'table_rel_l1_vs_model86_max': s.get('table_rel_l1_vs_model86_max'), 'memory': d.get('memory'),
                        'revisit_equal': sum(1 for e in d['events'] if e.get('revisit_digest_equal')),
                        'revisit_unequal': sum(1 for e in d['events'] if e.get('revisit_digest_equal') is False)}
    hist = {}
    if b0:
        for p in sorted((Path(b0) / 'timing').glob('*_B_*r1.json')) + sorted((Path(b0) / 'timing').glob('*_A_sel_r1.json')):
            d = jl(p)
            hist[p.stem] = {k: v['median'] for k, v in d['summary']['dynamic_frame_ms'].items()}
    return rows, hist


def scaling(phase_dir, b0):
    out = {}
    for p in sorted((phase_dir / 'scale').glob('*.json')):
        d = jl(p)
        s = d['summary']
        out[p.stem] = {'N': d['N'], 'arm': d['arm'], 'scale': d['scale'], 'dynamic_ms': s['dynamic_frame_ms']['512x1']['median'],
                       'generator_apply_ms': s['parts_ms']['generator_apply']['median'], 'relation_ms': s['parts_ms']['relation_update']['median'],
                       'geometry_ms': s['parts_ms']['geometry_update']['median'], 'frame_ms': s['parts_ms']['frame']['median'],
                       'torch_peak_mib': d['memory']['torch_peak_mib'], 'profile_original': d.get('profile_original'),
                       'profile_gen117': d.get('profile_gen117'), 'relation_structure': d.get('relation_structure')}
    if b0:
        for p in sorted((Path(b0) / 'scaling').glob('V_SSS_TOUR_B_full_s*.json')):
            d = jl(p)
            out['B0_' + p.stem] = {'N': d['N'], 'arm': 'B0 ' + d['arm'], 'scale': d['scale'], 'dynamic_ms': d['summary']['dynamic_frame_ms']['512x1']['median'],
                                   'generator_apply_ms': d['summary']['parts_ms']['generator_apply']['median']}
    return out


def rep(phase_dir):
    out = {}
    for st in ('new', 'orig'):
        d = jl(phase_dir / f'rep_{st}.json')
        if not d:
            continue
        for arm, r in d['arms'].items():
            out[f'{st}_{arm}'] = {k: (v['median_ms'] if isinstance(v, dict) and 'median_ms' in v else v) for k, v in r.items()
                                  if k not in ('profile_original', 'profile_gen117')}
            out[f'{st}_{arm}']['uncontended'] = d.get('uncontended')
            if 'profile_original' in r:
                out[f'{st}_{arm}']['profile_original'] = r['profile_original']; out[f'{st}_{arm}']['profile_gen117'] = r['profile_gen117']
    try:
        import numpy as np
        xs = {}
        for arm in ('OB1', 'B1', 'CAR1'):
            a, b = phase_dir / f'rep_frame_new_{arm}.npz', phase_dir / f'rep_frame_orig_{arm}.npz'
            if a.exists() and b.exists():
                za, zb = np.load(a), np.load(b)
                xs[arm] = {k: abs(float(za[k].astype(np.float64).mean() / zb[k].astype(np.float64).mean()) - 1.0) for k in za.files if k in zb.files}
        out['cross_stack_frame_mean_rel'] = xs
    except Exception as e:                                       # noqa: BLE001
        out['cross_stack_frame_error'] = repr(e)
    return out


def tests(dev):
    t = {}
    for p in sorted(dev.glob('test117_*.json')) + sorted(dev.glob('diag_relation_*.json')):
        t[p.stem] = jl(p)
    return t


def main():
    root = Path(sys.argv[1]); b0 = sys.argv[2] if len(sys.argv) > 2 else None
    res = {}
    for ph in ('dev', 'prim'):
        d = root / ph
        if not d.exists():
            continue
        res[ph] = {'lr3': lr3(d), 'scaling': scaling(d, b0), 'rep': rep(d)}
        res[ph]['scene86'], res[ph]['scene86_B0'] = scene86(d, b0)
        res[ph]['profile_lr3'] = jl(d / 'prof117_lr3.json')
    res['tests'] = tests(root / 'dev')
    (root / 'analysis117.json').write_text(json.dumps(res, indent=1))
    print('wrote', root / 'analysis117.json')


if __name__ == '__main__':
    main()
