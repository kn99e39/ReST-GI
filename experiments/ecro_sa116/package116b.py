"""WL116B reviewer package -> evaluation/116B (copies of the decision / precision / test / diagnostic / post hoc JSONs, the LabServer69 raw-result
sha256 list, figure list, index.html and its PDF rendering). Run from the repository root after figures116b.py (whose output was copied into
evaluation/116B) and after the raw sha256 list was copied to evaluation/116B/raw_results_sha256_labserver69.txt.

  python experiments/ecro_sa116/package116b.py
"""
import json, hashlib, shutil, html, subprocess
from pathlib import Path

P = Path('results/ecro_sa116b/labserver69_final'); E = Path('evaluation/116B')
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


copies = {
    'analysis/precision_a1_n2048.json': 'stageA1_pilot_precision_n2048.json',
    'analysis/precision_a2_n2048.json': 'stageA2_selection_precision_n2048.json',
    'analysis/precision_a2_n4096.json': 'stageA2_selection_precision_n4096_F0_F3.json',
    'analysis/levels.json': 'stageA_final_sample_level_per_geometry.json',
    'analysis/stageA3_decision.json': 'stageA3_decision_joint_and_form_adequacy.json',
    'analysis/stageB_decision.json': 'stageB_decision_frozen_rule_s1_s5_STOP_COMPRESSION_INADEQUATE.json',
    'analysis/stageB_tensor.json': 'stageB_tensor_analyses_and_s5_source_transfer.json',
    'analysis/am3/early_s14.json': 'amendment3_stage1A_early_s1_s4_exploratory.json',
    'analysis/am3/splithalf.json': 'amendment3_stage1A_split_half_table_diagnostic_exploratory.json',
    'analysis/am3/s5_early.json': 'amendment3_stage1B_early_source_transfer_3_lights_exploratory.json',
    'analysis/am3/early_decision.json': 'amendment3_stage1C_early_outcome_exploratory.json',
    'analysis/posthoc_B/s5_matched_noise_null.json': 'posthoc_stageB_s5_matched_noise_transfer_null.json',
    'tests/tests116b_A_n2048.json': 'tests116b_accumulation_n2048.json',
    'tests/tests116b_A_n4096.json': 'tests116b_accumulation_n4096.json',
    'status.txt': 'chain116b_status_labserver69.txt',
}
out = []
for s, d in copies.items():
    src = P / s
    if not src.exists():
        print('missing', s); continue
    shutil.copyfile(src, E / d); out.append({'file': d, 'from': f'LabServer69 ~/rest_sa116b/repo/results/ecro_sa116b/primary/{s}', 'sha256': sha(E / d)})
figs = json.loads((E / 'figures_manifest.json').read_text())
dec = json.loads((E / 'stageB_decision_frozen_rule_s1_s5_STOP_COMPRESSION_INADEQUATE.json').read_text())
a3 = json.loads((E / 'stageA3_decision_joint_and_form_adequacy.json').read_text())
ph = json.loads((E / 'posthoc_stageB_s5_matched_noise_transfer_null.json').read_text())
acc = json.loads((E / 'resource_accounting_gpu_hours_by_activity.json').read_text()) if (E / 'resource_accounting_gpu_hours_by_activity.json').exists() else None
raw_list = E / 'raw_results_sha256_labserver69.txt'
man = {'batch': 'WL116B (suffix batch of WL116; Amendments 1-3)',
       'machines': {'RTX 5080 (local, 2026-11-30 21:59 - 2026-12-02 01:55)': 'Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.7.1',
                    'LabServer69 RTX 3090 GPU 0 (from 2026-12-02 01:56)': 'Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.3.1'},
       'protocol_commit': '141d90d8', 'amendment_commits': {'1': '7ec2787f', '2': '25db1114', '3': ['7659a556', '56e19bea', '7559e3e9', 'fab62ce2']},
       'execution_commits': ['d999681a', '4bd26a08', 'a9388f1e', 'a326dd41'], 'staged_commit_on_labserver69': '0712686d',
       'raw_root': 'LabServer69 ~/rest_sa116b/repo/results/ecro_sa116b/primary',
       'raw_sha256_list': {'file': raw_list.name, 'sha256': sha(raw_list)} if raw_list.exists() else None,
       'review_copies': out,
       'figures': [dict(f, sha256=sha(E / f['file'])) for f in figs['figures']], 'figures_skipped': figs.get('skipped', []),
       'residual_scale_max_abs_luminance': figs.get('residual_scale_max_abs_luminance'),
       'resource_accounting': {'file': 'resource_accounting_gpu_hours_by_activity.json', 'sha256': sha(E / 'resource_accounting_gpu_hours_by_activity.json')} if acc else None,
       'note': 'Stage A complete (A3 = D_JOINT_AND_FORM_ADEQUATE); formal Stage B stop STOP_COMPRESSION_INADEQUATE (no CARM rung satisfies s1-s5: only '
               'hat5x3 meets s1-s4, its s5 median is 1.326 > 1.25). Stages C-H NOT_RUN. amendment3_* files are exploratory (evidence class B); posthoc_* '
               'is POST HOC, descriptive, written after the formal stop, with no decision role.'}
(E / 'manifest.json').write_text(json.dumps(man, indent=1))

# ---------------------------------------------------------------------------------------------------------------- index.html
S = dec['summary']; R = dec['rule']
rows = ''.join(f'<tr><td>{html.escape(r)}</td><td>{R[r]["J"] if "J" in R[r] else ""}</td><td>{S["CMP_" + r]["all_pass"]}</td><td>{S["CMP_" + r]["R1L_failing_total"]:,}</td>'
               f'<td>{100 * S["CMP_" + r]["near_bias_mean"]:+.2f} %</td>' + ''.join(f'<td class="{"ok" if R[r][k] else "no"}">{"yes" if R[r][k] else "no"}</td>' for k in ('s1', 's2', 's3', 's4', 's5'))
               + f'<td>{R[r].get("s5_median_ratio", float("nan")):.3f}</td></tr>' for r in R)
ref = S['CARA8']
G = ph['geometries']
LAD = list(R)
med = lambda k, r: sorted(G[g]['lights'][L]['rungs'][r][k] for g in G for L in G[g]['lights'])
import statistics as st
prow = ''.join(f'<tr><td>{r}</td><td>{st.median(med("ratio_null_same_light", r)):.3f}</td><td>{st.median(med("ratio_h_cross_light", r)):.3f}</td>'
               f'<td>{st.median(med("M_fix_over_indep", r)):.3f} ({min(med("M_fix_over_indep", r)):.3f}-{max(med("M_fix_over_indep", r)):.3f})</td></tr>' for r in LAD)
a3s = a3['summary']
a3rows = ''.join(f'<tr><td>{a}</td><td>{a3s[a]["all_pass"]}</td><td>{a3s[a]["R1L_failing_total"]:,}</td><td>{100 * a3s[a]["near_bias_mean"]:+.2f} %</td></tr>'
                 for a in ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8') if a in a3s)
acc_rows = ''
if acc:
    acc_rows = ''.join(f'<tr><td>{html.escape(x["machine"])}</td><td>{html.escape(x["activity"])}</td><td>{x["wall_h"]:.2f}</td><td>{x["active_h"]:.2f}</td>'
                       f'<td>{x["utilisation_weighted_h"]:.2f}</td><td>{x["memory_held_idle_h"]:.2f}</td></tr>' for x in acc['segments'])
fig_html = '\n'.join('<figure><img src="%s" alt="%s"><figcaption><b>%s</b><br>%s</figcaption></figure>' % (
    html.escape(f['file']), html.escape(f['file']), html.escape(f['file']), html.escape(f['caption'])) for f in figs['figures'])
links = ' | '.join('<a href="%s">%s</a>' % (c['file'], c['file']) for c in out)
page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL116B reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#1d1d1d;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
th{{background:#f3f3f3}} table.acc td:nth-child(2),table.acc th:nth-child(2){{text-align:left}} td.ok{{background:#e3f2e6}} td.no{{background:#f8e1e1}}
.box{{background:#f6f6f6;border-left:4px solid #6250d6;padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}}}
</style></head><body>
<h1>WL116B: precision-qualified compact spatio-angular HIGH representation (stopped at Stage B)</h1>
<p>Worklog: docs/worklogs/116B_WORKLOG_PRECISION_QUALIFIED_SPATIO_ANGULAR_CONTINUATION.md. Protocol experiments/ecro_sa116/protocol/sa116b.json (141d90d8) and
Amendments 1-3. Mandatory SSS Gate: NOT_RESOLVED. Nothing selected, trained or adopted.</p>
<div class="box"><b>Outcome.</b> Stage A: precision qualified at every contact-valid SELECTION view (F0 / F3 at 4,096 samples per slot, the other 9 geometries at 2,048);
A3 = D_JOINT_AND_FORM_ADEQUATE (J16_8 46 / 48, CARA8 45 / 48 full-gate passes, need 44; R7 holds).
Stage B (frozen rule s1-s5, reference CARA8): <b>STOP_COMPRESSION_INADEQUATE</b> - only hat5x3 (J = 15) meets s1-s4; its source-transfer s5 median over the 8 probe
lights is 1.326 (limit 1.25; every light 1.281-1.401). Stages C-H were not run.<br>
<b>Post hoc (descriptive, no decision role):</b> on half tables with matched noise, the same-light null of the s5 statistic for hat5x3 is already near the limit, and the
fixture-light fit is consistently slightly worse than an independent same-light fit (table below), so the formal s5 failure mixes the statistic's estimator-noise
floor with a small measured light dependence of the within-bin profile; their separation at full-table noise is not established.</div>
<h2>Stage A3 (original WL116 Stage A rule on the final tables; 48 contact-valid SELECTION views)</h2>
<table><tr><th>arm</th><th>full-gate passes</th><th>R1L failing windows</th><th>mean near bias</th></tr>{a3rows}</table>
<h2>Stage B frozen selection rule (reference CARA8: {ref["all_pass"]} passes, R1L {ref["R1L_failing_total"]}, near bias {100 * ref["near_bias_mean"]:+.2f} %)</h2>
<table><tr><th>rung</th><th>J</th><th>full-gate passes</th><th>R1L failing</th><th>near bias</th><th>s1</th><th>s2</th><th>s3</th><th>s4</th><th>s5</th><th>s5 median ratio</th></tr>{rows}</table>
<h2>Post hoc matched-noise transfer null (half tables; medians over the 8 probe lights)</h2>
<table><tr><th>rung</th><th>same-light null ratio</th><th>cross-light ratio</th><th>fixture fit / independent same-light fit (range)</th></tr>{prow}</table>
<h2>GPU resources by activity (hours)</h2>
<table class="acc"><tr><th>machine</th><th>activity</th><th>wall</th><th>GPU active</th><th>utilisation-weighted</th><th>memory held, GPU idle</th></tr>{acc_rows}</table>
<p>The RTX 3090 GPU log did not run during the Amendment 1 streams (~0.8 h of GPU work, 2026-12-02 10:47-11:34) and the decideA3 idle period.</p>
<h2>Figures</h2>
{fig_html}
<h2>Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (results are git-ignored); their sha256 list is raw_results_sha256_labserver69.txt. manifest.json lists every file of this folder with its sha256.</p>
</body></html>'''
(E / 'index.html').write_text(page, encoding='utf-8')
pdf = (E / 'index.pdf').resolve()
subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', (E / 'index.html').resolve().as_uri()],
               check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
(E / 'manifest.json').write_text(json.dumps(man, indent=1))
print(len(out), 'copies;', len(figs['figures']), 'figures; pdf', pdf.stat().st_size, 'bytes')
