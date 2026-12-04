"""WL119A (D01) reviewer package -> evaluation/119A: review copies of the decision / summary JSONs, the figures, a manifest (sha256),
index.html and its PDF. Run from the repository root after the run root was copied from LabServer69 (decision JSONs, figures from
fig_d01.py, the raw sha256 list) into SRC.

  python experiments/ecro_d01/package_d01.py SRC [OUTCOME_TXT]
    SRC          local copy of the run root (e.g. results/ecro_d01/primary; results/ is gitignored)
    OUTCOME_TXT  optional plain-text outcome paragraph for the summary box (written after the results)"""
import hashlib, html, json, os, shutil, subprocess, sys
from pathlib import Path

E = Path(os.environ.get('D01_PKG_OUT', 'evaluation/119A'))       # override only for a development test of the package
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def f3(x, nd=3):
    if isinstance(x, bool):
        return 'yes' if x else 'no'
    return '' if x is None else (f'{x:.{nd}f}' if isinstance(x, (int, float)) else html.escape(str(x)))


def kv_table(d):
    """A flat dict as a two-column table (decisions)."""
    return '<table>' + ''.join(f'<tr><td>{html.escape(str(k))}</td>{td(v)}</tr>' for k, v in (d or {}).items()) + '</table>'


def cls_of(v):
    v = str(v)
    return 'ok' if v.startswith('SUPPORTED') or v == 'True' or v == 'ADEQUATE' else ('no' if v.startswith('NOT SUPPORTED') or v == 'False' or v == 'INADEQUATE'
                                                                                    else ('mid' if v.startswith(('CONDITIONAL', 'INCONCLUSIVE', 'PRECISION')) else ''))


def td(v, nd=3):
    return f'<td class="{cls_of(v)}">{f3(v, nd)}</td>'


def main(src, outcome=None):
    src = Path(src); E.mkdir(parents=True, exist_ok=True)
    copies = {'verdicts.json': 'final_scoped_verdicts_amendment1_and_brief_categories.json',
              'A/stageA_decisions.json': 'stageA_decisions_reference_estimator_ownership_workload_gates.json',
              'A/stageA_metrics.json': 'stageA_metrics_per_fixture_view_roi_shares_missing_light_and_deployable_low_noise.json',
              'B/tests_rough_bsdf.json': 'stageB_rough_dielectric_bsdf_tests_energy_sampling_reciprocity_smooth_limit.json',
              'B/xdt_smooth_tests/tests_dielectric_bsdf.json': 'stageB_xdt_smooth_dielectric_bsdf_stack_check.json',
              'C/stageC1.json': 'stageC1_physical_oracle_table_output_representation_coarse_spr_uniform_refined.json',
              'C2F/stageC2.json': 'stageC2_existing_factorization_fixed_geometry_fits_source_encoding_and_admission.json',
              'C2F/srcenc_S.json': 'stageC2_source_encoding_exc_vs_probed_first_event_per_light.json',
              'D/stageD.json': 'stageD_learned_dielectric_high_feasibility_per_seed_criteria.json',
              'E/stageE.json': 'stageE_frozen_checkpoint_dynamic_sequence_per_frame_and_criteria.json',
              'chain.log': 'chain_log_labserver69.txt', 'gpu.csv': 'gpu_utilisation_labserver69.csv',
              'raw_results_sha256_labserver69.txt': 'raw_results_sha256_labserver69.txt'}
    for fn in sorted(src.glob('D/train_*.json')):
        copies[f'D/{fn.name}'] = f'stageD_training_log_and_split_errors_{fn.stem.replace("train_", "seed_")}.json'
    for fn in sorted(src.glob('D/exportE_*.json')):
        copies[f'D/{fn.name}'] = f'stageE_export_contracts_timing_memory_{fn.stem.replace("exportE_", "seed_")}.json'
    out = []
    proto = Path(__file__).resolve().parent / 'protocol' / 'd01.json'     # the frozen protocol (repository copy, committed before the run)
    shutil.copyfile(proto, E / 'protocol_d01_frozen.json')
    out.append({'file': 'protocol_d01_frozen.json', 'from': 'experiments/ecro_d01/protocol/d01.json', 'sha256': sha(E / 'protocol_d01_frozen.json')})
    for s, d in copies.items():
        p = src / s
        if p.exists():
            shutil.copyfile(p, E / d); out.append({'file': d, 'from': f'LabServer69 ~/rest_d01/primary/{s}', 'sha256': sha(E / d)})
    figs = load(src / 'figs' / 'figures_manifest.json') or {'figures': [], 'skipped': []}
    for f in figs['figures']:
        shutil.copyfile(src / 'figs' / f['file'], E / f['file'])
    V = load(src / 'verdicts.json')
    A = load(src / 'A' / 'stageA_decisions.json'); AM = load(src / 'A' / 'stageA_metrics.json')
    C1 = load(src / 'C' / 'stageC1.json'); C2 = load(src / 'C2F' / 'stageC2.json'); D = load(src / 'D' / 'stageD.json')
    ES = load(src / 'E' / 'stageE.json')
    commit = 'unknown'                      # the staged copy's COMMIT file as logged by the chain's START line
    if (src / 'chain.log').exists():
        for line in (src / 'chain.log').read_text(errors='replace').splitlines():
            if ' START ' in line and 'commit=' in line:
                commit = line.split('commit=')[1].split()[0]

    # ------------------------------------------------------------------ tables
    vrow = ''.join(f'<tr><td>{html.escape(k)}</td>{td(v["verdict"])}</tr>' for k, v in (V or {}).get('amendment1_verdicts', {}).items())
    brow = ''.join(f'<tr><td>{html.escape(k)}</td>{td(v["verdict"])}</tr>' for k, v in (V or {}).get('brief_categories', {}).items())
    arow = ''
    if A and AM:
        for k in A['Q_qualified']:
            r = AM['fixtures'][k]['rois'].get('receiver', {})
            arow += (f'<tr><td>{k}</td>{td(A["references_qualified"][k])}{td(A["Q_qualified"][k])}{td(A["accounting_identity_ok"][k])}'
                     f'{td(A["B_emulation_ok"][k])}{td(A["address_consistent"][k]["R0"])}{td(A["address_consistent"][k]["R1"])}'
                     f'<td>{f3(r.get("R1", {}).get("HIGH"))}</td><td>{f3(r.get("missing_share_of_P"))}</td><td>{f3(r.get("UNREACH_all"))}</td></tr>')
    c0 = ''
    if AM:
        q = AM['C0']['per_roi'].get('receiver', {})
        e = q.get('edit_response', {})
        c0 = (f'<p>C0 workload (S receiver): HIGH share {f3(q.get("HIGH_share"))}, dielectric-mediated HIGH share {f3(q.get("dmed_HIGH_share"), 4)} '
              f'(seed noise {f3(q.get("dmed_HIGH_rel_noise"))}), edit response S &rarr; S_moved {f3(e.get("S_to_S_moved", {}).get("rel_rms_dHIGH_debiased"))} '
              f'&plusmn; {f3(e.get("S_to_S_moved", {}).get("se"))} (opaque control {f3(e.get("O_to_O_moved", {}).get("rel_rms_dHIGH_debiased"))}); '
              f'checks {html.escape(json.dumps(AM["C0"]["checks"]))}.</p>')
    c1row = ''
    if C1:
        for fx in ('S', 'O'):
            for roi, x in C1['fixtures'][fx]['rois'].items():
                cells = ''.join(f'<td class="{cls_of((x.get(l) or {}).get("verdict"))}">{f3((x.get(l) or {}).get("eps"))} &plusmn; {f3((x.get(l) or {}).get("se"))}'
                                f' <span title="integrated ROI energy, table readout / camera HIGH">[{f3(None if (x.get(l) or {}).get("signed_bias") is None else 1 + x[l]["signed_bias"])}]</span></td>'
                                for l in ('coarse', 'spr', 'refined'))
                c1row += f'<tr><td>{fx}</td><td>{roi}</td>{cells}</tr>'
    c2row = ''
    if C2:
        for k, x in C2['fits'].items():
            if x['all']['heldout'] is None:
                continue
            c2row += f'<tr><td>{k}</td>' + ''.join(f'<td>{f3(x[r]["heldout"])} / {f3(x[r]["train"])}</td>' for r in ('all', 'room', 'glass', 'floor_caustic')) + '</tr>'
    sdrow = ''.join(f'<tr><td>{html.escape(k)}</td><td>{html.escape(str(x.get("steps")))}</td><td>{f3(x.get("min_ratio"))}</td>{td(x.get("still_improving"))}</tr>'
                    for k, x in (C2 or {}).get('step_doubling', {}).items())
    drow = ''
    if D:
        for t, x in D['seeds'].items():
            if 'criteria' not in x:
                drow += f'<tr><td>{t}</td><td colspan="8">{html.escape(str(x.get("status")))}</td></tr>'; continue
            drow += f'<tr><td>{t}</td>' + ''.join(td(v) for v in x['criteria'].values()) + td(x['pass']) + '</tr>'
        dhead = ''.join(f'<th>{html.escape(k)}</th>' for k in next((x['criteria'] for x in D['seeds'].values() if 'criteria' in x), {}))
    erow = ''
    if ES and ES.get('decisions'):
        for t, x in ES['decisions'].items():
            erow += (f'<tr><td>{t}</td><td>{f3(x["dH_slope"])}</td><td>{f3(x["dH_corr"])}</td><td>{f3(x["stale_ratio_median"])}</td>'
                     + ''.join(td(v) for v in x['criteria'].values()) + td(x['pass']) + '</tr>')
    fig_html = '\n'.join('<figure><img src="%s" alt="%s"><figcaption><b>%s</b><br>%s</figcaption></figure>' % (
        html.escape(f['file']), html.escape(f['file']), html.escape(f['file']), html.escape(f['caption'])) for f in figs['figures'])
    links = ' | '.join('<a href="%s">%s</a>' % (c['file'], c['file']) for c in out)
    box = html.escape(Path(outcome).read_text(encoding='utf-8')) if outcome else 'Outcome paragraph not yet written.'
    stops = ', '.join(f'{k}: {v}' for k, v in (V or {}).get('stops', {}).items()) or 'none'
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL119A (D01) reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#1d1d1d;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
th{{background:#f3f3f3}} td.ok{{background:#e3f2e6}} td.no{{background:#f8e1e1}} td.mid{{background:#fdf3d8}}
.box{{background:#f6f6f6;border-left:4px solid #2a78d6;padding:8px 12px;margin:10px 0;white-space:pre-wrap}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}}}
</style></head><body>
<h1>WL119A (D01): dielectric transport compatibility and representation feasibility of ECRO</h1>
<p>Worklog: docs/worklogs/119A_WORKLOG_DIELECTRIC_TRANSPORT_COMPATIBILITY_AND_REPRESENTATION_FEASIBILITY.md. Protocol: experiments/ecro_d01/protocol/d01.json
(copy: protocol_d01_frozen.json). Branch ecro_dielectric; code commit {html.escape(commit)}. Machine: LabServer69 RTX 3090. XDT is recorded as WL119 by alias only.
Nothing is adopted or merged; no successor batch is authorised.</p>
<div class="box">{box}</div>
<p>Rule-based stops: {html.escape(stops)}.</p>
<h2>Final scoped verdicts (Amendment 1 list)</h2>
<table><tr><th>category</th><th>verdict</th></tr>{vrow}</table>
<h2>The brief's eleven categories</h2>
<table><tr><th>category</th><th>verdict</th></tr>{brow}</table>
<p>Basis, rules and the per-item evidence of every verdict: final_scoped_verdicts_amendment1_and_brief_categories.json (verdicts_d01.py, frozen with the protocol).</p>
<h2>Stage A: references, complete estimator Q, original estimator B, ownership (V0 unless stated)</h2>
<table><tr><th>fixture / view</th><th>references qualified</th><th>Q qualified</th><th>accounting identity</th><th>B emulation</th><th>address-consistent R0</th>
<th>address-consistent R1</th><th>receiver HIGH share (R1)</th><th>receiver light missing from B</th><th>receiver light-side-delta share</th></tr>{arow}</table>
{c0}
<h2>Stage C1: physical oracle tables read on camera (debiased block relative RMS &plusmn; SE [integrated ROI energy ratio])</h2>
<p>Layout decision: {html.escape(str((C1 or {}).get("decisions", {}).get("layout")))}; boundary: {html.escape(str((C1 or {}).get("decisions", {}).get("C1_boundary")))}.
Stale S tables read on S_moved / rebuilt (receiver): {f3((C1 or {}).get("decisions", {}).get("stale_ratio_receiver"))}.</p>
<table><tr><th>fixture</th><th>ROI</th><th>coarse ECRO</th><th>SPR</th><th>uniform 4 x 4 (attribution)</th></tr>{c1row}</table>
<h2>Stage C2: fixed-geometry factor fits (field debiased relative RMS, held-out / training lights, max over seeds)</h2>
<p>S, O: existing ECRO layout; Ss, Os: SPR layout (only when C1 selected it).</p>
<table><tr><th>fit</th><th>all</th><th>room</th><th>glass</th><th>floor caustic</th></tr>{c2row}</table>
<p>Step-doubling convergence control (seed 1: held-out error at the full step budget / at half the steps; below 0.90 on a rule region = still improving):</p>
<table><tr><th>fit</th><th>steps (half, full)</th><th>minimum ratio full / half</th><th>still improving</th></tr>{sdrow}</table>
<p>Decisions:</p>{kv_table((C2 or {}).get("decisions", {}))}
<h2>Stage D: learned feasibility (per seed)</h2>
{f'<table><tr><th>seed</th>{dhead}<th>pass</th></tr>{drow}</table>' if D else '<p>NOT_RUN.</p>'}
<h2>Stage E: frozen-checkpoint dynamic sequence</h2>
{f'<table><tr><th>seed</th><th>change slope</th><th>change correlation</th><th>stale / current (median)</th><th>slope</th><th>correlation</th><th>stale ratio</th><th>revisit</th><th>contracts</th><th>pass</th></tr>{erow}</table>' if erow else '<p>NOT_RUN.</p>'}
<h2>Figures</h2>
{fig_html}
<h2>Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (~/rest_d01/primary); their sha256 list is raw_results_sha256_labserver69.txt. manifest.json lists every file of this folder with its sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8')
    man = {'batch': 'WL119A (D01): Dielectric Transport Compatibility and Representation Feasibility',
           'machine': 'LabServer69 RTX 3090 24 GB (driver 550.54.15); Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, torch 2.3.1; RTX 5080 not used for evidence',
           'protocol_file': 'experiments/ecro_d01/protocol/d01.json', 'code_commit': commit, 'raw_root': 'LabServer69 ~/rest_d01/primary',
           'review_copies': out, 'figures': [dict(f, sha256=sha(E / f['file'])) for f in figs['figures']], 'figures_skipped': figs.get('skipped', []),
           'figure_scales': figs.get('scales'),
           'note': 'Development runs (devrun, devchain, probes) are not evidence; their disclosures are in the protocol (development_runs).'}
    pdf = (E / 'index.pdf').resolve()
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', (E / 'index.html').resolve().as_uri()],
                   check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(len(out), 'copies;', len(figs['figures']), 'figures; pdf', pdf.stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
