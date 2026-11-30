"""XDT reviewer package: sha256 manifest of raw results + figures, copies of the metric JSONs, index.html.
  python package_xdt.py RESULTS_ROOT EVAL_DIR
"""
import hashlib, html, json, sys
from pathlib import Path

R = Path(sys.argv[1]); E = Path(sys.argv[2])


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


raw = {p.relative_to(R).as_posix(): h(p) for p in sorted(R.rglob('*')) if p.is_file()}
figs = json.load(open(E / 'figures_manifest.json'))
for f in figs['figures']:
    f['sha256'] = h(E / f['file'])
copied = ['stageA_metrics.json', 'stageB_metrics.json', 'stageB_tablenoise_posthoc.json']
for k in copied:
    (E / k).write_bytes((R / k).read_bytes())
man = {'batch': 'XDT - Dielectric Transmission Compatibility and Feasibility Preflight (non-numbered; closed by the owner after Stage B, 2026-11-30)',
       'worklog': 'docs/worklogs/XDT_WORKLOG_DIELECTRIC_TRANSMISSION_FEASIBILITY.md',
       'protocol': 'experiments/ecro_diel_xdt/protocol/xdt.json', 'protocol_commit': '95574fe4',
       'code_commits': ['95574fe4', 'feccbdee', 'cc3de1c6', '298b0de2'],
       'machine': 'vislab70 RTX 3090 (GPU-ab3bc073...), Mitsuba 3.5.1 cuda_ad_rgb / Dr.Jit 0.4.6 (glibc container lab70/ctr_xdt.sh); '
                  'figures and post hoc analysis CPU-only on the local PC',
       'stages': {'A': 'run', 'B': 'run', 'C': 'NOT_RUN (owner instruction 2026-11-30)', 'D': 'NOT_RUN (owner instruction 2026-11-30)'},
       'posthoc': 'experiments/ecro_diel_xdt/analyzeB_tablenoise_xdt.py (stored tables only; labelled post hoc)',
       'figure_generator': 'experiments/ecro_diel_xdt/fig_xdt.py',
       'raw_root': R.as_posix(), 'raw_sha256': raw, 'copied_metrics': copied,
       'figures': figs['figures'], 'display': figs['display']}
json.dump(man, open(E / 'manifest.json', 'w'), indent=1)

CLS = [('Physical dielectric adapter (experiment-local)', 'CONDITIONAL'),
       ('Boundary and event ownership', 'CONDITIONAL (current per-interaction counting: address mismatch; excursion counting consistent, not adopted)'),
       ('Existing HIGH output representation', 'CONDITIONAL (NEE-reachable family) / NOT SUPPORTED (light-side-delta family, absent from the targets)'),
       ('Source encoding', 'NOT RUN'), ('Existing operator capacity', 'NOT RUN'), ('Learned dielectric feasibility', 'NOT RUN'),
       ('Dynamic dielectric transport reuse', 'CONDITIONAL (oracle level: stale +21 % vs rebuilt +1.5 % bias on the glass object)'),
       ('Refractive caustic reference validity', 'SUPPORTED')]
rows = ''.join(f'<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>' for a, b in CLS)
figs_html = ''.join(f'<figure><img src="{html.escape(f["file"])}" alt="{html.escape(f["caption"])}"><figcaption><b>{html.escape(f["file"])}</b><br>'
                    f'{html.escape(f["caption"])}</figcaption></figure>' for f in figs['figures'])
page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>XDT Dielectric Preflight</title>
<style>:root{{--bg:#fff;--fg:#1a1a1a;--mute:#555;--line:#999}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141414;--fg:#e8e8e8;--mute:#aaa;--line:#666}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:16px}}
img{{max-width:100%;height:auto;background:#fff}} figure{{margin:28px 0}} figcaption{{color:var(--mute);font-size:13px}}
table{{border-collapse:collapse}} td,th{{border:1px solid var(--line);padding:4px 8px;font-size:13px;text-align:left}}</style></head><body>
<h1>XDT: dielectric transmission compatibility and feasibility preflight</h1>
<p>Non-numbered batch, closed by the owner after Stage B (2026-11-30). Stages C and D: <b>NOT RUN</b>.
Worklog <code>docs/worklogs/XDT_WORKLOG_DIELECTRIC_TRANSMISSION_FEASIBILITY.md</code>.</p>
<table><tr><th>Item</th><th>Classification</th></tr>{rows}</table>
<p><b>Dominant blocker:</b> NEE-only physical LOW and HIGH-target estimation cannot produce light that reaches diffuse surfaces only
through the glass: 17-55 % of stationary-receiver radiance, 62 % of the background seen through the slab. The learned ECRO operator was
not tested, so this is not an ECRO architecture failure.</p>
<p><b>Correction:</b> the refined-table error on glass pixels is consistent with table Monte Carlo noise (post hoc); those pixels read the
Lambertian floor's table, so angular information is not the cause. An earlier interim attribution to angular sharpness is withdrawn.</p>
<p>Display: renders share one exposure per quantity class; difference / error maps share one maximum per class on a square-root
scale (values in <code>figures_manifest.json</code>).</p>
{figs_html}</body></html>'''
(E / 'index.html').write_text(page, encoding='utf-8')
print(len(raw), 'raw files hashed;', len(figs['figures']), 'figures')
