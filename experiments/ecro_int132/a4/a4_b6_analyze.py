"""WL132 Amendment 4, B6 analysis of probe launches (numpy only).

Inputs: a launch directory per launch (a4_b6_probe.py output) and the stored WL126D tables (results/dft126d/stageD/tables).
Arms by launch-name prefix: H (historical driver), I (B6 replay path), IF (I, memory fraction 0.4), ID (I, deterministic control);
S = the stored WL126D artifact. For every table key of every view and every comparison group it reports bitwise equality,
max |d|, max |d| / max |ref|, float32 ULP distance distribution, signed mean deviation, and the per-entry spread; per table the
cross-process envelopes E_HH / E_II = max |d| over the within-arm launch pairs; the stored-artifact totals against the fresh
launch distribution (systematic check); the downstream WL126D table metrics (all21 and probes rel L1 vs the physical half B,
render126d.table_errors definitions) for every realization; and the intermediate-state hash agreement per stage.

  python a4_b6_analyze.py --launches DIR... --out OUT.json [--stored results/dft126d/stageD/tables]
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def arm_of(name):
    for p in ('ID', 'IF', 'H', 'I'):
        if name.startswith(p + '_'):
            return p
    return name.split('_')[0]


def load_launch(d):
    d = Path(d)
    pj = json.loads((d / 'probe.json').read_text(encoding='utf-8'))
    tabs, reruns = {}, {}
    for v in pj['views']:
        if pj['mode'] == 'H':
            z = np.load(d / 'root' / 'tables' / f'{v}.npz')
        else:
            z = np.load(d / f'tables_{v}.npz')
            zr = np.load(d / f'tables_rerun_{v}.npz')
            reruns[v] = {k: zr[k] for k in zr.files}
        tabs[v] = {k: z[k] for k in z.files if k not in ('recv', 'patches') and not k.startswith('T|STALE_')}
    return {'name': d.name, 'arm': arm_of(d.name), 'probe': pj, 'tables': tabs, 'reruns': reruns}


def ulp32(a, b):
    a = np.ascontiguousarray(a, np.float32).view(np.int32).astype(np.int64)
    b = np.ascontiguousarray(b, np.float32).view(np.int32).astype(np.int64)
    a = np.where(a < 0, -(a & 0x7FFFFFFF), a)          # monotone integer map of float32
    b = np.where(b < 0, -(b & 0x7FFFFFFF), b)
    return np.abs(a - b)


def cmp(a, b):
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = a64 - b64
    mx = float(np.abs(d).max()) if d.size else 0.0
    ref = float(np.abs(b64).max()) if d.size else 0.0
    out = {'bitwise': bool(np.array_equal(a, b)), 'maxabs': mx, 'maxrel': mx / max(ref, 1e-30), 'mean_signed': float(d.mean()),
           'mean_signed_rel': float(d.mean() / max(np.abs(b64).mean(), 1e-30)), 'frac_entries_differ': float((d != 0).mean())}
    if np.asarray(a).dtype == np.float32 and np.asarray(b).dtype == np.float32:
        u = ulp32(a, b)
        out['ulp'] = {'max': int(u.max()), 'p99': float(np.quantile(u, 0.99)), 'median': float(np.median(u)), 'mean': float(u.mean())}
    return out


def metrics(T, TB):
    """render126d.table_errors all21 / probes (rel L1 vs half-B physical)."""
    T = np.asarray(T, np.float64); TB = np.asarray(TB, np.float64)
    f = lambda x, y: float(np.abs(x - y).sum() / max(np.abs(y).sum(), 1e-30))  # noqa: E731
    return {'all21': f(T, TB), 'probes': f(T.reshape(-1, 7, 3)[:, :4], TB.reshape(-1, 7, 3)[:, :4])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--launches', nargs='+', required=True)
    ap.add_argument('--stored', default=str(REPO / 'results' / 'dft126d' / 'stageD' / 'tables'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    L = [load_launch(d) for d in a.launches]
    views = sorted(set.intersection(*[set(l['tables']) for l in L]))
    stored = {}
    for v in views:
        z = np.load(Path(a.stored) / f'{v}.npz')
        stored[v] = {k: z[k] for k in z.files if k not in ('recv', 'patches') and not k.startswith('T|STALE_')}
    arms = sorted({l['arm'] for l in L})
    by = {ar: [l for l in L if l['arm'] == ar] for ar in arms}
    res = {'launches': [{'name': l['name'], 'arm': l['arm'], 'pid': l['probe']['env']['pid'], 'env': l['probe']['env'],
                         'seconds': l['probe']['seconds']} for l in L], 'views': {}, 'stored_dir': a.stored}
    summary = defaultdict(lambda: defaultdict(list))
    for v in views:
        keys = sorted(stored[v])
        V = {}
        for k in keys:
            row = {'groups': {}}
            # within-arm pairs (cross-process)
            for ar in arms:
                pr = [cmp(x['tables'][v][k], y['tables'][v][k]) for x, y in itertools.combinations(by[ar], 2)]
                if pr:
                    row['groups'][f'{ar}-{ar}'] = {'pairs': len(pr), 'bitwise_all': all(p['bitwise'] for p in pr),
                                                   'maxabs_max': max(p['maxabs'] for p in pr), 'maxabs_each': [p['maxabs'] for p in pr],
                                                   'ulp_max': max(p.get('ulp', {}).get('max', 0) for p in pr)}
            for a1, a2 in itertools.combinations(arms, 2):
                pr = [cmp(x['tables'][v][k], y['tables'][v][k]) for x in by[a1] for y in by[a2]]
                row['groups'][f'{a1}-{a2}'] = {'pairs': len(pr), 'bitwise_all': all(p['bitwise'] for p in pr),
                                               'maxabs_max': max(p['maxabs'] for p in pr), 'maxabs_each': [p['maxabs'] for p in pr],
                                               'ulp_max': max(p.get('ulp', {}).get('max', 0) for p in pr),
                                               'mean_signed_rel_each': [p['mean_signed_rel'] for p in pr]}
            for ar in arms:
                pr = [cmp(x['tables'][v][k], stored[v][k]) for x in by[ar]]
                row['groups'][f'S-{ar}'] = {'pairs': len(pr), 'bitwise_all': all(p['bitwise'] for p in pr),
                                            'maxabs_max': max(p['maxabs'] for p in pr), 'maxabs_each': [p['maxabs'] for p in pr],
                                            'maxrel_max': max(p['maxrel'] for p in pr), 'ulp': [p.get('ulp') for p in pr],
                                            'mean_signed_rel_each': [p['mean_signed_rel'] for p in pr]}
            # in-process rerun (frozen rule's control), I-type arms
            rr = [cmp(x['tables'][v][k], x['reruns'][v][k]) for x in L if x['reruns']]
            row['inprocess_rerun_maxabs_max'] = max(p['maxabs'] for p in rr) if rr else None
            # systematic check: stored total vs fresh totals of each arm
            for ar in arms:
                tots = np.array([np.asarray(x['tables'][v][k], np.float64).sum() for x in by[ar]])
                ts = float(np.asarray(stored[v][k], np.float64).sum())
                sd = float(tots.std(ddof=1)) if len(tots) > 1 else 0.0
                row['groups'][f'S-{ar}']['total_stored_minus_mean'] = ts - float(tots.mean())
                row['groups'][f'S-{ar}']['total_sd_launches'] = sd
                row['groups'][f'S-{ar}']['total_z'] = (ts - float(tots.mean())) / sd if sd > 0 else (0.0 if ts == tots.mean() else float('inf'))
                row['groups'][f'S-{ar}']['total_rel'] = (ts - float(tots.mean())) / max(abs(ts), 1e-30)
            # downstream metrics
            if k.startswith('T|') and 'TP' in stored[v]:
                TBs = stored[v]['TP'][1]
                row['metrics_stored'] = metrics(stored[v][k], TBs)
                for ar in arms:
                    ms = [metrics(x['tables'][v][k], x['tables'][v]['TP'][1]) for x in by[ar]]
                    row[f'metrics_{ar}'] = {m: [q[m] for q in ms] for m in ('all21', 'probes')}
            for g_, r_ in row['groups'].items():
                summary[v][g_].append((k, r_['maxabs_max'], r_.get('bitwise_all')))
            V[k] = row
        # intermediate-state hash agreement per stage, per arm
        hag = {}
        for ar in arms:
            hs = [x['probe']['views'][v].get('hashes', {}) for x in by[ar]]
            if len(hs) > 1 and hs[0]:
                common = set.intersection(*[set(h) for h in hs])
                hag[ar] = sorted(k_ for k_ in common if len({str(h[k_]) for h in hs}) > 1 and not k_.startswith('x_inprocess'))
                hag[ar + '_x_inprocess_repeat'] = [(h.get('x_inprocess_repeat_equal'), h.get('x_inprocess_repeat_maxabs')) for h in hs]
        res['views'][v] = {'tables': V, 'hash_states_differing_within_arm': hag}
    # compact table
    lines = []
    for v in views:
        for k, row in res['views'][v]['tables'].items():
            g = row['groups']
            ent = {key: (g[key]['maxabs_max'] if key in g else None) for key in
                   ['H-H', 'I-I', 'IF-IF', 'ID-ID', 'H-I', 'S-H', 'S-I', 'S-IF', 'S-ID']}
            lines.append({'view': v, 'table': k, **ent, 'rerun': row['inprocess_rerun_maxabs_max']})
    res['compact'] = lines
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(f"{'view':12s} {'table':34s} " + ' '.join(f'{c:>9s}' for c in ['H-H', 'I-I', 'ID-ID', 'H-I', 'S-H', 'S-I', 'S-ID', 'rerun']))
    for r in lines:
        f = lambda x: '        -' if x is None else f'{x:9.1e}'  # noqa: E731
        print(f"{r['view']:12s} {r['table']:34s} " + ' '.join(f(r[c]) for c in ['H-H', 'I-I', 'ID-ID', 'H-I', 'S-H', 'S-I', 'S-ID', 'rerun']))


if __name__ == '__main__':
    main()
