"""WL118 reviewer package -> evaluation/118: review copies of the summary JSONs, figure list, manifest (sha256), index.html and its PDF.
Run from the repository root after figures118.py output and the LabServer69 sha256 list were copied into evaluation/118.

  python experiments/ecro_gr118/package118.py
"""
import glob, hashlib, html, json, shutil, subprocess
from pathlib import Path

P = Path('results/ecro_gr118'); E = Path('evaluation/118')
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


copies = {'stageA/summaryA.json': 'stageA_dependency_attribution_summary_development_workloads.json',
          'stageA/cost/cost_lr3.json': 'stageA_cost_attribution_LR3_same_geometry_compiled.json',
          'stageA/cost/cost_s86_scale1.json': 'stageA_cost_attribution_scene86_N1270_compiled.json',
          'stageA/cost/cost_s86_scale3.json': 'stageA_cost_attribution_scene86_N11430_compiled.json',
          'stageA/timing/F_lr3_B3.json': 'stageA_F_timing_LR3_same_geometry_RTX3090.json',
          'stageC_dev/selection.json': 'stageC_development_tau_grid_selection_frozen_rules.json',
          'stageD/analysisD.json': 'stageD_independent_arms_F_E1_E2_S_performance_and_equivalence.json',
          'stageD/cost/cost_sss_refined.json': 'stageD_refined_path_cost_attribution_OB1_B1_CAR1.json'}
out = []
for s, d in copies.items():
    src = P / s
    if src.exists():
        shutil.copyfile(src, E / d); out.append({'file': d, 'from': f'LabServer69 ~/rest_wl118/repo/results/ecro_gr118/{s}', 'sha256': sha(E / d)})
figs = json.loads((E / 'figures_manifest.json').read_text())
A = json.loads((E / 'stageA_dependency_attribution_summary_development_workloads.json').read_text())
S = json.loads((E / 'stageC_development_tau_grid_selection_frozen_rules.json').read_text())
D = json.loads((E / 'stageD_independent_arms_F_E1_E2_S_performance_and_equivalence.json').read_text())
man = {'batch': 'WL118 (regular): Generator Dependency and Incremental Transport Evaluation',
       'machine': 'LabServer69 RTX 3090 24 GB (driver 550.54.15); torch 2.3.1+cu121, Mitsuba 3.8.0 / Dr.Jit 1.3.1; owner OK 2026-12-04; RTX 5080 not used',
       'protocol_files': ['experiments/ecro_gr118/protocol/wl118.json', 'experiments/ecro_gr118/protocol/wl118_bcd.json', 'experiments/ecro_gr118/protocol/wl118_frozen.json'],
       'raw_root': 'LabServer69 ~/rest_wl118/repo/results/ecro_gr118',
       'raw_sha256_list': {'file': 'raw_results_sha256_labserver69.txt', 'sha256': sha(E / 'raw_results_sha256_labserver69.txt')},
       'deployed_checkpoints': {'file': 'deployed_checkpoint_hashes_labserver69.txt', 'sha256': sha(E / 'deployed_checkpoint_hashes_labserver69.txt')},
       'review_copies': out, 'figures': [dict(f, sha256=sha(E / f['file'])) for f in figs['figures']], 'figures_skipped': figs.get('skipped', []),
       'residual_scale_max_abs_luminance': figs.get('residual_scale_max_abs_luminance'),
       'note': 'Stage A and Stage C evidence is development data (scene86 SEL / V_SSS_ANIM, SSS SEQ_A / B / C); Stage D is independent (V_SSS_TOUR, '
               'V_NEAR_TOUR, scaled V_SSS_TOUR). Counterfactual reuse and the S arm are diagnostics, never deployable results.'}
(E / 'manifest.json').write_text(json.dumps(man, indent=1))

# ------------------------------------------------------------------------------------------------ index.html
drow = ''.join(f"<tr><td>{r['workload']}</td><td>{r['scale']:g}</td><td>{r['N']:,}</td><td>{r['arm']}</td><td>{r['median_ms']:.2f}</td><td>{r['median_ratio']:.3f}</td>"
               f"<td>{r['p90_ms']:.2f}</td><td>{r['p90_ratio']:.3f}</td><td>{r['generator_apply_median_ms']:.2f}</td><td>{r['table_rel_l1_vs_F_max']:.1e}</td>"
               + ("<td>n/a</td>" if r['arm'] in ('F', 'S') else f"<td class=\"{'ok' if r['meets_performance_criterion'] else 'no'}\">{'yes' if r['meets_performance_criterion'] else 'no'}</td>")
               + f"<td>{'' if r['memo_hits'] is None else str(r['memo_hits']) + ' / ' + str(r['memo_misses'])}</td></tr>" for r in D['rows'])
arow = ''.join(f"<tr><td>{k}</td><td>{v['N']:,}</td><td>{v['events']}</td><td>{v['seed_frac_median']:.2f}</td>"
               f"<td>{', '.join(f'{x:.4f}' for x in v['gm_rel_change']['median'])}</td>"
               f"<td>{v['counterfactual']['tauonly0.003']['frac_recomputed_median']:.2f}</td><td>{v['counterfactual']['tauonly0.01']['frac_recomputed_median']:.2f}</td></tr>"
               for k, v in A.items())
srow = ''.join(f"<tr><td>{t}</td><td class=\"{'ok' if v['pass'] else 'no'}\">{'yes' if v['pass'] else 'no'}</td>"
               f"<td>{sum(w['n_breaches'] for w in v['workloads'].values())}</td><td>{max(w['worst']['rel_ratio'] for w in v['workloads'].values()):.3f}</td></tr>"
               for t, v in S['by_tau'].items())
rc = D.get('refined_costs', {})
rrow = ''.join(f"<tr><td>{a}</td><td>{v['kind']}</td><td>{v['substages_compiled']['_total']:.2f}</td><td>{sum(v['prepare_eager_ms_warm'].values()):.1f}</td></tr>" for a, v in rc.items())
fig_html = '\n'.join('<figure><img src="%s" alt="%s"><figcaption><b>%s</b><br>%s</figcaption></figure>' % (
    html.escape(f['file']), html.escape(f['file']), html.escape(f['file']), html.escape(f['caption'])) for f in figs['figures'])
links = ' | '.join('<a href="%s">%s</a>' % (c['file'], c['file']) for c in out)
page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL118 reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#1d1d1d;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
th{{background:#f3f3f3}} td.ok{{background:#e3f2e6}} td.no{{background:#f8e1e1}}
.box{{background:#f6f6f6;border-left:4px solid #2a78d6;padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}}}
</style></head><body>
<h1>WL118: generator dependency and incremental transport evaluation (ECRO, LabServer69 RTX 3090)</h1>
<p>Worklog: docs/worklogs/118_WORKLOG_GENERATOR_DEPENDENCY_AND_INCREMENTAL_TRANSPORT_EVALUATION.md. Protocols: experiments/ecro_gr118/protocol/wl118.json,
wl118_bcd.json, wl118_frozen.json. Baseline F = WL117 optimised full recompute re-measured on this machine. Nothing adopted.</p>
<div class="box"><b>Outcome.</b> Every geometry edit structurally changes 54-98 % of the relation rows and, through the per-round global mean, every token;
the only exact reuse for a new geometry is the geometry-invariant token input (E1: no measurable gain). An exact geometry-state memo (E2) is
equivalent and halves the median only on exact revisits, while misses raise p90 by 2-8 % (frozen criterion not met). Token-gated head reuse (A)
is not admitted: no tau of the frozen grid keeps the additional table error within 5 % of the edit response on the development edits, and
where it nearly does, 90-100 % of the head rows are re-evaluated. Generator + apply is the bound on any generator reuse: 1.5 ms of 9.2 ms
at N = 1,270, 17 ms of 32 ms at N = 11,430.</div>
<h2>Stage A dependency attribution (development workloads)</h2>
<table><tr><th>workload</th><th>N</th><th>edits</th><th>moved + relation-changed (median)</th><th>gm change rounds 0 / 1 / 2 (median)</th><th>heads re-evaluated at tau 3e-3</th><th>at tau 1e-2</th></tr>{arow}</table>
<h2>Stage C frozen tau selection (development)</h2>
<table><tr><th>tau</th><th>budget met everywhere</th><th>breaching edits</th><th>worst error / edit response</th></tr>{srow}</table>
<p>tau* = {S['tau_star']} (arm A not admitted).</p>
<h2>Stage D independent workloads (criterion: median &le; 0.95 x F and p90 &le; 1.02 x F, exact equivalence &le; 1e-6)</h2>
<table><tr><th>workload</th><th>scale</th><th>N</th><th>arm</th><th>median ms</th><th>x F</th><th>p90 ms</th><th>x F</th><th>generator + apply ms</th><th>table rel L1 vs F (max)</th><th>criterion</th><th>memo hits / misses</th></tr>{drow}</table>
<p>S is a diagnostic lower bound (previous factors, no generator), not deployable.</p>
<h2>Refined path (SSS room, RTX 3090)</h2>
<table><tr><th>arm</th><th>kind</th><th>compiled generator + apply ms</th><th>eager edit preparation ms (warm)</th></tr>{rrow}</table>
<h2>Figures</h2>
{fig_html}
<h2>Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69; their sha256 list is raw_results_sha256_labserver69.txt. manifest.json lists every file of this folder with its sha256.</p>
</body></html>'''
(E / 'index.html').write_text(page, encoding='utf-8')
pdf = (E / 'index.pdf').resolve()
subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', (E / 'index.html').resolve().as_uri()],
               check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
(E / 'manifest.json').write_text(json.dumps(man, indent=1))
print(len(out), 'copies;', len(figs['figures']), 'figures; pdf', pdf.stat().st_size)
