"""WL118 Stage D analysis (CPU): performance criterion and equivalence per arm / workload (protocol wl118_bcd.json), generator headroom
bound from the diagnostic S arm, refined-path cost attribution.

  python analyzeD118.py RESULTS_DIR OUT_JSON
"""
import glob, json, os, sys

EQ_REL = 1e-6


def main(res_dir, out):
    rows = {}
    for f in sorted(glob.glob(os.path.join(res_dir, 'stageD', 'rt', '*.json'))):
        d = json.load(open(f))
        s = d['summary']
        rows[(d['workload'], d['scale'], d['arm'])] = {
            'N': d['N'], 'median_ms': s['dynamic_frame_ms']['median'], 'p90_ms': s['dynamic_frame_ms']['p90'],
            'generator_apply_median_ms': s['parts_ms']['generator_apply']['median'], 'generator_apply_p90_ms': s['parts_ms']['generator_apply']['p90'],
            'parts_median_ms': {k: v['median'] for k, v in s['parts_ms'].items()},
            'table_rel_l1_vs_F_max': s['table_rel_l1_vs_F_max'], 'table_min_min': s['table_min_min'],
            'frame_image_rel_l1_vs_F_max': max([e.get('frame_image_rel_l1_vs_F', 0.0) for e in d['events']] or [0.0]),
            'memo_hits': (d.get('arm_stats') or {}).get('memo_hits'), 'memo_misses': (d.get('arm_stats') or {}).get('memo_misses'),
            'memory': d['memory'], 'source_only_ms': (d.get('source_only') or {}).get('median_ms'), 'camera_only_frame_ms': d['camera_only_frame']['median_ms'],
            'init_ms_incl_capture': d['init_ms_incl_capture'],
            'miss_events_ms': [sum(e['parts_ms'].values()) for e in d['events'] if not e['warm'] and d['arm'] == 'E2' and e['i'] < 12],
            'hit_events_ms': [sum(e['parts_ms'].values()) for e in d['events'] if not e['warm'] and d['arm'] == 'E2' and e['i'] >= 12]}
    outd = {'criterion': 'median <= 0.95 x F and p90 <= 1.02 x F (same workload, same machine); exact arms: table rel L1 vs F <= 1e-6', 'rows': []}
    for (wl, sc, arm), r in sorted(rows.items(), key=lambda x: (x[0][0], x[0][1], 'F E1 E2 S'.split().index(x[0][2]))):
        F = rows[(wl, sc, 'F')]
        row = dict(workload=wl, scale=sc, arm=arm, **r, median_ratio=r['median_ms'] / F['median_ms'], p90_ratio=r['p90_ms'] / F['p90_ms'])
        row['equivalent'] = r['table_rel_l1_vs_F_max'] <= EQ_REL if arm != 'S' else False
        row['meets_performance_criterion'] = (arm in ('E1', 'E2')) and row['equivalent'] and row['median_ratio'] <= 0.95 and row['p90_ratio'] <= 1.02
        row['generator_headroom_bound_ms'] = F['median_ms'] - rows[(wl, sc, 'S')]['median_ms'] if (wl, sc, 'S') in rows else None
        outd['rows'].append(row)
    c = os.path.join(res_dir, 'stageD', 'cost', 'cost_sss_refined.json')
    if os.path.exists(c):
        outd['refined_costs'] = json.load(open(c))['arms']
    json.dump(outd, open(out, 'w'), indent=1)
    for r in outd['rows']:
        print(f"{r['workload']:12s} s{r['scale']:<4g} {r['arm']:2s} med {r['median_ms']:6.2f} x{r['median_ratio']:.4f} p90 {r['p90_ms']:6.2f} x{r['p90_ratio']:.4f} "
              f"eq={r['equivalent']} crit={r['meets_performance_criterion']} headroom={r['generator_headroom_bound_ms'] and round(r['generator_headroom_bound_ms'], 2)}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
