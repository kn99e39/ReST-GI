"""WL118 Stage C selection (frozen rules, protocol/wl118_bcd.json), development workloads only.

  python selectC118.py STAGEC_DEV_DIR OUT_JSON
tau*: the largest grid value meeting, at every development edit (every state after the first; no reset) of every development
      workload and arm: Delta_A <= 0.05 x Delta_S for the read table (B coarse, B_sub dense / CAR) where Delta_S exists, Delta_A <=
      1e-3 for every read table (B_ch included), scene86 paired frame image rel L1 <= 5e-4.
phi*(N): the largest selected-row fraction whose bucketed row-subset head program is faster than the full-head program (median of the
      graph replays), per development scale.
"""
import glob, json, os, re, sys

TAUS = (0.0005, 0.001, 0.002, 0.003, 0.005, 0.01)
REL, ABS, FRAME = 0.05, 1e-3, 5e-4


def read_tables(kind):
    return ('B',) if kind == 'coarse' else ('B_sub', 'B_ch')


def check(path):
    d = json.load(open(path))
    kind = d.get('kind', 'coarse')
    rt = read_tables(kind)
    worst = {'rel_ratio': 0.0, 'abs': 0.0, 'frame': 0.0}
    breaches = []
    rows = []
    for e in d['events'][1:]:
        rows.append(e['rows'] / d['events'][0]['rows'])
        for t in rt:
            a = e['err_A'].get(t)
            if a is None:
                continue
            worst['abs'] = max(worst['abs'], a)
            if a > ABS:
                breaches.append((e['i'], t, 'abs', a))
            sS = (e.get('err_S') or {}).get(t)
            if t != 'B_ch' and sS is not None:
                r = a / max(sS, 1e-30)
                worst['rel_ratio'] = max(worst['rel_ratio'], r)
                if a > REL * sS:
                    breaches.append((e['i'], t, 'rel', r))
        fr = (e.get('frame') or {}).get('image_rel_l1')
        if fr is not None:
            worst['frame'] = max(worst['frame'], fr)
            if fr > FRAME:
                breaches.append((e['i'], 'frame', 'frame', fr))
    rows.sort()
    return {'kind': kind, 'events': len(d['events']) - 1, 'worst': worst, 'breaches': breaches[:20], 'n_breaches': len(breaches),
            'recomputed_frac_median': rows[len(rows) // 2] if rows else None, 'recomputed_frac_max': rows[-1] if rows else None,
            'full_refresh_events': sum(1 for e in d['events'][1:] if e['full_refresh'])}


def main(dev, out):
    res = {'rules': {'rel': REL, 'abs': ABS, 'frame': FRAME}, 'by_tau': {}, 'bucket': {}}
    for tau in TAUS:
        files = sorted(glob.glob(os.path.join(dev, 'simA', f'*_{tau:g}.json')))
        per = {os.path.basename(f)[:-(len(f'_{tau:g}.json'))]: check(f) for f in files}
        res['by_tau'][f'{tau:g}'] = {'files': len(files), 'pass': all(v['n_breaches'] == 0 for v in per.values()) and len(files) == 12, 'workloads': per}
    ok = [t for t in TAUS if res['by_tau'][f'{t:g}']['pass']]
    res['tau_star'] = max(ok) if ok else None
    for f in sorted(glob.glob(os.path.join(dev, 'bucket', '*.json'))):
        d = json.load(open(f))
        bc = d['bucket_cost']; N = d['N']
        full = bc['full']['median_ms']
        faster = [int(b) for b in bc if b.isdigit() and bc[b]['median_ms'] < full]
        res['bucket'][str(N)] = {'scale': d['scale'], 'full_ms': full, 'tok_ms': bc['tok']['median_ms'], 'apply_ms': bc['apply']['median_ms'],
                                 'buckets_ms': {b: bc[b]['median_ms'] for b in bc if b.isdigit()},
                                 'phi_star': (max(faster) / N) if faster else 0.0}
    json.dump(res, open(out, 'w'), indent=1)
    for t, v in res['by_tau'].items():
        print('tau', t, 'pass', v['pass'], 'files', v['files'])
        for k, w in v['workloads'].items():
            print(f"   {k:34s} breaches={w['n_breaches']:3d} worst rel={w['worst']['rel_ratio']:.3f} abs={w['worst']['abs']:.1e} frame={w['worst']['frame']:.1e} "
                  f"rows med={w['recomputed_frac_median']:.2f} max={w['recomputed_frac_max']:.2f} refresh={w['full_refresh_events']}")
    print('tau*', res['tau_star'])
    for N, b in res['bucket'].items():
        print('N', N, 'phi*', round(b['phi_star'], 3), 'full', round(b['full_ms'], 3), 'tok', round(b['tok_ms'], 3), 'apply', round(b['apply_ms'], 3))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
