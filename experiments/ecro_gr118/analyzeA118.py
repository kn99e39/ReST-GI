"""WL118 Stage A summary (CPU): per development workload, medians / maxima over edits of the dependency-attribution records.

  python analyzeA118.py STAGEA_DIR OUT_JSON
"""
import glob, json, os, statistics, sys

TAUS = ('1e-05', '0.0001', '0.0003', '0.001', '0.003', '0.01', '0.03', '0.1')


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def mx(v):
    v = [x for x in v if x is not None]
    return max(v) if v else None


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        if isinstance(d, list):
            if not (isinstance(k, int) and k < len(d)):
                return None
        elif k not in d:
            return None
        d = d[k]
    return d


def summarise(path):
    d = json.load(open(path))
    ev = [e for e in d['events'] if not e.get('warm')] or d['events']
    outs = [o for o in ('B', 'B_sub', 'B_ch') if o in ev[0]['counterfactual']['hop0']['err']]
    read = 'B_sub' if 'B_sub' in outs else 'B'
    s = {'file': os.path.basename(path), 'mode': d['mode'], 'N': d.get('N', 1270), 'events': len(ev), 'kind': d.get('kind', 'coarse'),
         'capture_check_max': max(d['capture_check'].values()), 'peak_mib': d.get('peak_mib'), 'seconds': d.get('seconds')}
    s['counts_median'] = {k: med([e['counts'].get(k, 0) for e in ev]) for k in ('moved', 'rel_only', 'hop1', 'hop2', 'hop3', 'far')}
    s['seed_frac_median'] = med([(e['counts'].get('moved', 0) + e['counts'].get('rel_only', 0)) / e['counts']['all'] for e in ev])
    s['gm_rel_change'] = {'median': [med([e['gm_rel_change'][l] for e in ev]) for l in range(3)], 'max': [mx([e['gm_rel_change'][l] for e in ev]) for l in range(3)]}
    s['token_final_change_by_class_median'] = {c: med([g(e, 'token_rel_change', 3, c, 'median') for e in ev])
                                               for c in ('moved', 'rel_only', 'hop1', 'hop2', 'far', 'all')}
    s['response_change_rel_l1_median'] = {o: med([g(e, 'response_change', o, 'rel_l1') for e in ev]) for o in outs}
    s['source_changed_frac_median'] = med([e['source_changed_patches'] / e['counts']['all'] for e in ev])
    cf = {}
    for name in ['stale', 'gm_frozen'] + [f'hop{h}' for h in range(4)] + [f'tau{t}' for t in TAUS] + [f'tauonly{t}' for t in TAUS]:
        rows = [e['counterfactual'].get(name) for e in ev]
        rows = [r for r in rows if r is not None]
        if not rows:
            continue
        fr = [r['frac'] if not isinstance(r['frac'], dict) else r['frac'].get('c') for r in rows]
        cf[name] = {'frac_recomputed_median': med(fr), 'frac_recomputed_max': mx(fr),
                    'err': {o: {'median': med([g(r, 'err', o, 'rel_l1') for r in rows]), 'max': mx([g(r, 'err', o, 'rel_l1') for r in rows]),
                                'row_max': mx([g(r, 'err', o, 'row_rel_l1_max') for r in rows])} for o in outs}}
        if outs and 'B_ch' in outs:
            cf[name]['frac_a_ch_median'] = med([r['frac'].get('a_ch') for r in rows if isinstance(r['frac'], dict)])
    s['counterfactual'] = cf
    if 'frames' in ev[0]:
        s['frames_image_rel_l1'] = {k: {'median': med([g(e, 'frames', k, 'image_rel_l1') for e in ev]), 'max': mx([g(e, 'frames', k, 'image_rel_l1') for e in ev]),
                                        'pixel_p99_max': mx([g(e, 'frames', k, 'pixel_rel_p99') for e in ev])} for k in ev[0]['frames']}
    s['revisit_equal'] = [e.get('revisit_table_equal') for e in d['events'] if e.get('revisit_table_equal') is not None]
    return s


def main(stage_dir, out):
    res = {os.path.basename(p)[:-5]: summarise(p) for p in sorted(glob.glob(os.path.join(stage_dir, 'dep', '*.json')))}
    json.dump(res, open(out, 'w'), indent=1)
    for k, s in res.items():
        cf = s['counterfactual']
        o = 'B_sub' if 'B_sub' in cf['hop0']['err'] else 'B'
        print(f"{k:34s} N={s['N']:5d} seed={s['seed_frac_median']:.2f} gm={[round(x, 4) for x in s['gm_rel_change']['median']]} "
              f"tok_far={s['token_final_change_by_class_median'].get('far') or s['token_final_change_by_class_median'].get('hop1')}")
        for t in ('0.001', '0.003', '0.01', '0.03'):
            r = cf.get(f'tauonly{t}')
            print(f"    tauonly{t:6s} frac={r['frac_recomputed_median']:.3f}/{r['frac_recomputed_max']:.3f} err[{o}] med={r['err'][o]['median']:.2e} max={r['err'][o]['max']:.2e} rowmax={r['err'][o]['row_max']:.2e}"
                  + (f" B_ch max={r['err']['B_ch']['max']:.2e}" if 'B_ch' in r['err'] else ''))
        for n in ('stale', 'gm_frozen'):
            if n in cf:
                print(f"    {n:14s} err[{o}] med={cf[n]['err'][o]['median']:.2e} max={cf[n]['err'][o]['max']:.2e}")
        if 'frames_image_rel_l1' in s:
            print('    frames', {k: (round(v['median'], 6), round(v['max'], 6)) for k, v in s['frames_image_rel_l1'].items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
