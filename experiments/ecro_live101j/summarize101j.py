"""WL101J summary: per-run timing statistics, per-frame execution-evidence invariants, determinism, figures.
  python summarize101j.py <plan.json>    plan: {"runs": {label: tag}, "determinism": [tagA, tagB], "primary": label,
                                                 "baseline": {label: path to run_b101 JSON}, "out": dir}
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUNS = REPO / 'results' / 'ecro_live101j' / 'runs'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
S1, S2 = '#2a78d6', '#eb6834'


def st(v):
    v = np.asarray([x for x in v if x is not None], np.float64)
    if not v.size:
        return None
    q = np.percentile(v, [50, 95, 99])
    return {'n': int(v.size), 'median': float(q[0]), 'p95': float(q[1]), 'p99': float(q[2]), 'mean': float(v.mean()), 'max': float(v.max()), 'min': float(v.min())}


def load(tag):
    fr = [json.loads(l) for l in open(RUNS / f'{tag}_frames.jsonl')]
    meta = json.loads((RUNS / f'{tag}_meta.json').read_text())
    return fr, meta


def run_summary(tag):
    fr, meta = load(tag)
    a = meta['args']
    tp = [f['t_present'] for f in fr]
    span = tp[-1] - tp[0] if len(tp) > 1 else float('nan')
    rec = meta.get('recording') or {}
    s = {'tag': tag, 'case': a['case'], 'anim': a['anim'], 'spp': a['spp'], 'res': a['res'], 'relation': a['relation'],
         'recon_start': bool(a['recon']), 'pace': a['pace'], 'clock': a['clock'], 'part_sync': a['part_sync'], 'headless': a['headless'],
         'recording': bool(rec.get('file')), 'frames': len(fr), 'seconds': meta['run_seconds'],
         'presented_fps': (len(fr) - 1) / span if span > 0 else None,
         'interval_ms': st([f['interval_ms'] for f in fr]), 'compute_ms': st([f['compute_ms'] for f in fr]),
         'present_call_ms': st([f['present_ms'] for f in fr]), 'evidence_ms': st([f['evidence_ms'] for f in fr]),
         'parts_ms': {k: st([f['parts_ms'].get(k) for f in fr]) for k in fr[0]['parts_ms']} if fr else {},
         'missed_deadlines': sum(f['missed_deadline'] for f in fr), 'missed_fraction': sum(f['missed_deadline'] for f in fr) / max(len(fr), 1),
         'intervals_over_50ms': sum((f['interval_ms'] or 0) > 50 for f in fr),
         'dirty_rays': st([f['dirty_rays'] for f in fr if f['moved']]),
         'moving_frames': sum(bool(f['moved']) for f in fr), 'hold_frames': sum(not f['moved'] for f in fr),
         'memory': meta['memory'], 'recordings': meta['recordings'], 'torch_load_calls': meta['torch_load_calls'],
         'model_unchanged': meta['model_unchanged'], 'checkpoint_sha256': meta['checkpoint_sha256'],
         'checkpoint_unchanged': meta['checkpoint_sha256_end'] == meta['checkpoint_sha256'], 'status': meta['status'],
         'commit': meta['commit'], 'versions': meta['versions'], 'gpu_before': meta['gpu_snapshot_before'], 'gpu_after': meta['gpu_snapshot_after']}
    if rec.get('file'):
        win = [f for f in fr if rec['start_frame'] <= f['k'] < rec.get('end_frame', 10 ** 9)]
        s['recording_window'] = {'frames': len(win), 'interval_ms': st([f['interval_ms'] for f in win]), 'compute_ms': st([f['compute_ms'] for f in win]),
                                 'missed': sum(f['missed_deadline'] for f in win), **{k: rec[k] for k in rec if k != 'file'}}
        rest = [f for f in fr if not (rec['start_frame'] <= f['k'] < rec.get('end_frame', 10 ** 9)) and f['k'] > 0]
        s['outside_recording'] = {'frames': len(rest), 'interval_ms': st([f['interval_ms'] for f in rest]), 'compute_ms': st([f['compute_ms'] for f in rest])}
    # ---- per-frame execution evidence invariants
    v = {'table_changed_iff_moved_violations': 0, 'checked': 0, 'moving_without_table_change': 0, 'hold_with_table_change': 0,
         'recon_edit_frames': 0, 'recon_edit_history_not_reset': 0, 'recon_reset_control_checked': 0, 'recon_reset_control_equal': 0,
         'hit_changed_on_moving_frames': 0}
    prev = None
    for f in fr:
        if prev is not None and f['table_changed_vs_prev'] is not None:
            v['checked'] += 1
            mv = bool(f['moved'])
            if f['table_changed_vs_prev'] != mv:
                v['table_changed_iff_moved_violations'] += 1
                v['moving_without_table_change'] += int(mv); v['hold_with_table_change'] += int(not mv)
            if mv and (f['hit_sum'], f['hit_wsum']) != (prev['hit_sum'], prev['hit_wsum']):
                v['hit_changed_on_moving_frames'] += 1
        if f['recon'] and f['moved']:
            v['recon_edit_frames'] += 1
            v['recon_edit_history_not_reset'] += int(f['history_max'] != 1.0)
        if f.get('recon_reset_equal_control') is not None:
            v['recon_reset_control_checked'] += 1; v['recon_reset_control_equal'] += int(f['recon_reset_equal_control'])
        prev = f
    s['evidence'] = v
    return s


def determinism(ta, tb, fps):
    A, _ = load(ta); B, mb = load(tb)
    n = min(len(A), len(B))
    keys = ('t_sim', 'seed', 'pose', 'table_sum', 'table_wsum', 'hit_sum', 'hit_wsum', 'raw_mean')
    mism = {k: sum(A[i][k] != B[i][k] for i in range(n)) for k in keys}
    period = int(round(mb['animation']['period_s'] * fps))
    per = [(A[i]['table_sum'], A[i]['table_wsum'], A[i]['hit_wsum']) == (A[i + period]['table_sum'], A[i + period]['table_wsum'], A[i + period]['hit_wsum'])
           for i in range(n - period)] if n > period else []
    return {'runs': [ta, tb], 'frames_compared': n, 'mismatches': mism, 'all_identical': all(v == 0 for v in mism.values()),
            'period_frames': period, 'periodic_pairs': len(per), 'periodic_table_state_identical': sum(per)}


def fig_timeline(tag, label, path):
    fr, meta = load(tag)
    k = [f['k'] for f in fr]
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=130)
    ax.plot(k, [f['compute_ms'] for f in fr], color=S1, lw=1.2, label='compute: edit -> displayable image (synchronised)')
    ax.plot(k[1:], [f['interval_ms'] for f in fr[1:]], color=S2, lw=1.2, label='presented frame interval')
    if meta['args']['pace']:
        ax.axhline(1000 / meta['args']['pace'], color=INK2, lw=1, ls='--')
        ax.text(k[-1], 1000 / meta['args']['pace'], f'  {meta["args"]["pace"]:g} FPS deadline', color=INK2, va='bottom', ha='right', fontsize=8)
    ax.set_xlabel('presented frame index', color=INK2); ax.set_ylabel('milliseconds', color=INK2)
    ax.set_title(f'WL101J live loop, {label}: per-frame compute time and presented interval', color=INK, fontsize=11, loc='left')
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_ylim(0, max(60, float(np.percentile([f['interval_ms'] or 0 for f in fr], 99.5)) * 1.15))
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_parts(summ, label, path):
    P = summ['parts_ms']
    names = [k for k in P if P[k]]
    med = [P[k]['median'] for k in names]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    y = np.arange(len(names))[::-1]
    ax.barh(y, med, color=S1, height=0.6)
    for yy, m, nm in zip(y, med, names):
        ax.text(m, yy, f' {m:.2f} ms (p95 {P[nm]["p95"]:.2f})', va='center', fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names, color=INK2)
    ax.set_xlabel('median milliseconds per frame (device-synchronised part timers)', color=INK2)
    ax.set_title(f'WL101J live loop, {label}: where a frame\'s time goes', color=INK, fontsize=11, loc='left')
    ax.set_xlim(0, max(med) * 1.6); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def baseline_summary(path):
    r = json.loads(Path(path).read_text())
    s = r['summary']
    return {'path': str(path), 'workload': r['workload'], 'arm': r['arm'], 'gpu': r['gpu_name'], 'versions': r['versions'],
            'dynamic_frame_ms': s['dynamic_frame_ms'], 'parts_ms_median': {k: v['median'] for k, v in s['parts_ms'].items()},
            'static_frame_ms': r['static_frame_ms'], 'selective_equals_full': [e.get('selective_equals_full') for e in r['events'] if not e['warm']],
            'checkpoint_sha256': r['checkpoint_sha256']}


def main(plan_path):
    plan = json.loads(Path(plan_path).read_text())
    out = Path(plan['out']); out.mkdir(parents=True, exist_ok=True)
    res = {'runs': {}, 'baseline_local': {}, 'determinism': None}
    for label, tag in plan['runs'].items():
        if (RUNS / f'{tag}_meta.json').exists():
            res['runs'][label] = run_summary(tag)
    for label, p in plan.get('baseline', {}).items():
        if Path(p).exists():
            res['baseline_local'][label] = baseline_summary(p)
    if plan.get('determinism'):
        res['determinism'] = determinism(*plan['determinism'], plan.get('fixed_fps', 30.0))
    for kind in ('verify', 'frozen_cmp'):
        for tag in plan.get(kind, []):
            p = RUNS / f'{tag}_{kind}.json'
            if p.exists():
                res.setdefault(kind, {})[tag] = json.loads(p.read_text())['summary']
    for label, fname in plan.get('figures', {}).items():
        if label in res['runs']:
            fig_timeline(plan['runs'][label], label, out / f'{fname}_frame_time_timeline.png')
            fig_parts(res['runs'][label], label, out / f'{fname}_frame_time_parts.png')
    (out / 'summary101j.json').write_text(json.dumps(res, indent=1))
    for label, s in res['runs'].items():
        print(f"{label:34s} fps {s['presented_fps'] or 0:6.2f}  interval med {s['interval_ms']['median']:6.2f} p95 {s['interval_ms']['p95']:6.2f}  "
              f"compute med {s['compute_ms']['median']:6.2f} p95 {s['compute_ms']['p95']:6.2f}  missed {s['missed_deadlines']}/{s['frames']}  "
              f"viol {s['evidence']['table_changed_iff_moved_violations']}")
    print(json.dumps({'determinism': res['determinism'], 'verify': res.get('verify'), 'frozen_cmp': res.get('frozen_cmp')}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
