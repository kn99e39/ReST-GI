"""WL114C reviewer package: sha256 manifest of raw results + figures, copies of the metric / gate JSONs, index.html.
  python package114c.py RESULTS_ROOT EVAL_DIR
"""
import hashlib, html, json, sys
from pathlib import Path

R = Path(sys.argv[1]); E = Path(sys.argv[2])


def h(p):
    d = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            d.update(b)
    return d.hexdigest()


raw = {p.relative_to(R).as_posix(): h(p) for p in sorted(R.rglob('*')) if p.is_file()}
figs = json.load(open(E / 'figures.json'))
fig_entries = [{'file': f, 'sha256': h(E / f)} for f in figs['figures']]
copies = {'analysis/wl114c_metrics.json': 'wl114c_metrics.json', 'dark.json': 'wl114c_dark_region_table_metrics.json',
          'server/gate_VDEN.json': 'wl114c_stability_gate_VDEN.json', 'prep/zero_stats.json': 'wl114c_zero_target_statistics.json',
          'prep/data_manifest.json': 'wl114c_data_authentication_manifest.json'}
for src, dst in copies.items():
    if (R / src).exists():
        (E / dst).write_bytes((R / src).read_bytes())
m = json.load(open(R / 'analysis/wl114c_metrics.json'))
man = {'batch': 'WL114C (suffix of WL114A / WL114B): LR3 training stability and full-depth learning closure',
       'worklog': 'docs/worklogs/114C_WORKLOG_LR3_TRAINING_STABILITY_AND_FULL_DEPTH_CLOSURE.md',
       'protocol': 'experiments/ecro_lr3_114c/protocol/wl114c.json', 'protocol_commit': 'a307d5c2',
       'commits': ['a307d5c2', 'ab63af9e', 'cd26358e', '91158dc9'],
       'training_machine': 'LabServer69 RTX 3090, torch 2.3.1+cu121', 'evaluation_machine': 'LabServer69, Mitsuba 3.6.4 / Dr.Jit 1.0.5 / torch 2.6 (Amendment 1)',
       'checkpoint_sha256': {k: v['model_sha256'] for k, v in m['eval_meta'].items()},
       'verdicts': {'recipe_STABLE': m['gates']['VDEN']['recipe_STABLE'], 'H1_LR3_pairs': {k: v['verdict'] for k, v in m['H1_LR3_pairs'].items()},
                    'H1_LR3_WL114C': m['H1_LR3_WL114C'], 'reproduction': m['reproduction']['verdict'],
                    'dark_acceptance': {k: v['accept'] for k, v in m['dark_acceptance'].items()}, 'recipe_eligibility': m['recipe_eligibility']},
       'raw_root': R.as_posix(), 'raw_sha256': raw, 'copied_json': copies, 'figures': fig_entries,
       'display': {k: v for k, v in figs.items() if k != 'figures'}}
json.dump(man, open(E / 'manifest.json', 'w'), indent=1)

v = man['verdicts']
rows = [('Full-horizon stability (6 runs, 24,000 steps)', 'STABLE' if v['recipe_STABLE'] else 'UNSTABLE'),
        ('H1-LR3 per pair (10202 / 10203 / 10208)', ' / '.join(v['H1_LR3_pairs'][s] for s in ('10202', '10203', '10208'))),
        ('H1-LR3 aggregate', v['H1_LR3_WL114C']), ('Reproduction of WL114A full-depth quality', v['reproduction']),
        ('Dark-region acceptance', ', '.join(f'{k}: {"pass" if a else "FAIL"}' for k, a in v['dark_acceptance'].items())),
        ('Recipe eligibility (not adoption)', 'ELIGIBLE' if v['recipe_eligibility']['eligible'] else 'NOT ELIGIBLE: ' + '; '.join(v['recipe_eligibility']['blockers']))]
tbl = ''.join(f'<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>' for a, b in rows)
fh = ''.join(f'<figure><img src="{html.escape(f["file"])}" alt="{html.escape(f["file"])}"><figcaption>{html.escape(f["file"])}</figcaption></figure>' for f in fig_entries)
page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL114C LR3 Training</title>
<style>:root{{--bg:#fff;--fg:#1a1a1a;--mute:#555;--line:#999}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141414;--fg:#e8e8e8;--mute:#aaa;--line:#666}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:16px}}
img{{max-width:100%;height:auto;background:#fff}} figure{{margin:28px 0}} figcaption{{color:var(--mute);font-size:13px}}
table{{border-collapse:collapse}} td,th{{border:1px solid var(--line);padding:4px 8px;font-size:13px;text-align:left}}</style></head><body>
<h1>WL114C: LR3 training stability and full-depth learning closure</h1>
<p>Suffix batch of WL114A / WL114B. Recipe VDEN (OWN per-light floor 0.05 &rarr; 0.5), matched D6 / full-depth (K* = 96) pairs, seeds
10202 / 10203 / 10208, 24,000 steps. Worklog <code>docs/worklogs/114C_WORKLOG_LR3_TRAINING_STABILITY_AND_FULL_DEPTH_CLOSURE.md</code>.
Nothing is adopted; WL114 / WL114A verdicts unchanged.</p>
<table><tr><th>Item</th><th>Result</th></tr>{tbl}</table>
<p>Full-depth learned GI LDR RMSE vs Ref-65: 0.0157 / 0.0160 / 0.0157 (oracle 0.0152, WL114A 0.0157); D6 arms 0.102 (D6 oracle 0.0999).</p>
{fh}</body></html>'''
(E / 'index.html').write_text(page, encoding='utf-8')
print(len(raw), 'raw files;', len(fig_entries), 'figures')
