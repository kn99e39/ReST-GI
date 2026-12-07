"""WL120 (OCQ v1) reviewer package -> evaluation/120: review copies of the decision JSONs, the figures, a manifest (sha256), index.html
and its PDF.  Run from the repository root after the run root's decision files and figures were copied from LabServer69 into SRC.
  python experiments/ecro_oc120/package120.py SRC [OUTCOME_TXT]
    SRC          local copy of the run root (results/ is gitignored)
    OUTCOME_TXT  optional plain-text outcome paragraph for the summary box"""
import hashlib, html, json, os, re, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

E = Path(os.environ.get('OC120_PKG_OUT', 'evaluation/120'))
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
LABELS = [('optical', 'Optical representation adequacy'), ('input', 'Input-field sufficiency'), ('output', 'Output-field sufficiency'),
          ('H_EFF', 'Quality-cost advantage (H_EFF)'), ('H_REUSE', 'Source and geometry reusability (H_REUSE)'),
          ('H_COMPOSE', 'Higher-order transport composition (H_COMPOSE)'), ('rough', 'Rough dielectric coverage'),
          ('ecro_compatibility', 'Existing ECRO compatibility'), ('learned_integration', 'Learned integration'),
          ('H_MAP', 'Information loss vs cell averaging (H_MAP)'),
          ('H_MAP_practical', 'Compressed map with a practical external field (H_MAP_practical, Q3)'), ('lens', 'Transfer to the lens (Q6)')]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def cls_of(v):
    v = str(v)
    return ('ok' if v in ('SUPPORTED', 'True', 'ADEQUATE') else 'no' if v in ('NOT_SUPPORTED', 'False', 'INADEQUATE')
            else 'mid' if v in ('CONDITIONAL', 'INCONCLUSIVE', 'PRECISION_LIMITED', 'NOT_EVALUABLE', 'NOT_RUN') else '')


def main(src, outcome=None):
    src = Path(src)
    V = load(src / 'verdicts.json') or {}
    reg = V.get('regime') or {}
    if reg.get('dev') is not False and os.environ.get('OC120_PKG_ALLOW_DEV') != '1':
        raise SystemExit(f'refused: {src} is not an evidence root (regime {reg}); set OC120_PKG_ALLOW_DEV=1 for a development package')
    regime_txt = (f"evidence regime (DEV 0, SCALE {reg.get('scale')}, seeds checked: {reg.get('seeds_ok')})" if reg.get('dev') is False
                  else f'DEVELOPMENT ROOT (not evidence): {reg}')
    E.mkdir(parents=True, exist_ok=True)
    copies = {'verdicts.json': 'final_scoped_verdicts_and_phase1_gate.json',
              'analysis.json': 'analysis_rows_labels_reasons_costs_storage_per_view_roi_arm.json',
              'GATE1.json': 'gate1_semantics_information_loss_and_input_sufficiency_on_gated_sphere_rois.json',
              'B/contract.json': 'stageB_optical_correspondence_contract_tests.json',
              'C/e1_sph.json': 'stageC_input_interface_first_event_dielectric_field_sphere.json',
              'C/e1_lens.json': 'stageC_input_interface_first_event_dielectric_field_lens.json',
              'E/bench.json': 'stageE_costs_per_read_storage_construction.json',
              'inputs_sha256.txt': 'read_only_inputs_sha256_labserver69.txt',
              'chain.log': 'chain_log_labserver69.txt', 'gpu.csv': 'gpu_utilisation_labserver69.csv',
              'raw_results_sha256_labserver69.txt': 'raw_results_sha256_labserver69.txt'}
    out = []
    pdir = Path(__file__).resolve().parent / 'protocol'
    for s_, d_ in (('oc120.json', 'protocol_oc120_frozen.json'), ('prefreeze_notes_120.md', 'provenance_prefreeze_development_notes.md'),
                   ('prefreeze_review_120.md', 'provenance_prefreeze_adversarial_review_round1_findings.md'),
                   ('prefreeze_review2_120.md', 'provenance_prefreeze_adversarial_review_round2_findings.md'),
                   ('prefreeze_review3_120.md', 'provenance_prefreeze_adversarial_review_round3_findings.md')):
        if (pdir / s_).exists():
            shutil.copyfile(pdir / s_, E / d_)
            out.append({'file': d_, 'from': f'experiments/ecro_oc120/protocol/{s_}', 'sha256': sha(E / d_)})
    for s, d in copies.items():
        p = src / s
        if p.exists():
            shutil.copyfile(p, E / d); out.append({'file': d, 'from': f'LabServer69 ~/rest_oc120/primary/{s}', 'sha256': sha(E / d)})
    figs = load(src / 'figs' / 'figs.json') or []
    for f in figs:
        shutil.copyfile(src / 'figs' / f['file'], E / f['file'])

    L = V.get('labels', {}); ph = V.get('phase1', {})
    commit = 'unknown'
    if (src / 'chain.log').exists():
        for line in (src / 'chain.log').read_text(errors='replace').splitlines():
            if ' START ' in line and 'commit=' in line:
                commit = line.split('commit=')[1].split()[0]
    rows = ''.join(f'<tr><td>{html.escape(t)}</td><td class="{cls_of(L.get(k))}">{html.escape(str(L.get(k)))}</td></tr>' for k, t in LABELS)
    # Presentation (post-run, see the worklog section 2.8): sentences repeated in >= 3 captions (arm glossary, state rule, residual-map
    # scale, error bars) are shown once under "How to read the figures"; each caption keeps only its figure-specific sentences.
    split = lambda c: [s for s in re.split(r'(?<=[.)])\s+(?=[A-Z])', c or '') if s]
    count = Counter(s for f in figs for s in dict.fromkeys(split(f.get('caption', ''))))
    shared = [s for s in dict.fromkeys(s for f in figs for s in split(f.get('caption', ''))) if count[s] >= 3]
    def own(c):
        kept = [s for s in split(c) if s not in shared]
        return ' '.join(kept) + (' Shared definitions: see "How to read the figures".' if len(kept) < len(split(c)) else '')
    items = []
    for x in shared:  # a short heading sentence ("Arm names.") joins the definition that follows it
        if items and len(items[-1]) <= 12:
            items[-1] += ' ' + x
        else:
            items.append(x)
    shared_html = '<ul class="defs">' + ''.join(f'<li>{html.escape(x)}</li>' for x in items) + '</ul>' if items else ''
    def aspect(p):  # PNG width / height from the IHDR chunk
        b = Path(p).read_bytes()[16:24]
        return int.from_bytes(b[:4], 'big') / max(1, int.from_bytes(b[4:], 'big'))
    wide = lambda f: ' class="wide"' if aspect(E / f['file']) > 1.6 else ''
    fig_html = '\n'.join(f'<figure{wide(f)}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption><b>{html.escape(f["title"])}</b>'
                         f'<br>{html.escape(own(f.get("caption", "")))}</figcaption></figure>' for f in figs)
    links = ' | '.join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in out)
    box = html.escape(Path(outcome).read_text(encoding='utf-8')) if outcome else 'Outcome paragraph not yet written.'
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL120 reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#1d1d1d;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:left}}
th{{background:#f3f3f3}} td.ok{{background:#e3f2e6}} td.no{{background:#f8e1e1}} td.mid{{background:#fdf3d8}}
.box{{background:#f6f6f6;border-left:4px solid #2a78d6;padding:8px 12px;margin:10px 0;white-space:pre-wrap}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:215mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs + figure{{break-before:auto}}
figure.wide{{page:wide}} figure.wide img{{max-height:150mm}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL120: optical correspondence representation for smooth dielectric transport (OCQ v1)</h1>
<p>Worklog: docs/worklogs/120_WORKLOG_OPTICAL_CORRESPONDENCE_DIELECTRIC_REPRESENTATION.md. Design: docs/plans/OPTICAL_CORRESPONDENCE_DIELECTRIC_V1.md.
Protocol: experiments/ecro_oc120/protocol/oc120.json (copy: protocol_oc120_frozen.json). Branch ecro_dielectric; code commit {html.escape(commit)}.
Run: {html.escape(regime_txt)}. Machine: LabServer69 RTX 3090. The owner's brief was titled WL110 and renamed WL120 by the owner. XDT, WL119A and WL119B verdicts are retained
unchanged. Nothing is adopted; no successor batch is authorised. (2026-12-07: the branch was merged into ecro_lr3_adapter on the owner's
instruction; the merge adopts nothing.)</p>
<div class="box">{box}</div>
<h2>Scoped verdicts (frozen rules, verdicts120.py)</h2>
<table><tr><th>scope</th><th>label</th></tr>{rows}</table>
<p>Phase 1 gate (brief question 12): demonstrated = {html.escape(str(ph.get("demonstrated")))}; failing = {html.escape(str(ph.get("failing")))};
blockers = {html.escape(str(ph.get("blockers")))}; not run = {html.escape(str(ph.get("not_run")))}; relocations =
{html.escape(str(ph.get("relocations")))}; caveats = {html.escape(str(ph.get("caveats")))}.</p>
<h2>How to read the figures</h2>
{shared_html}
<h2 class="newpage figs">Figures</h2>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (~/rest_oc120/primary); their sha256 list is raw_results_sha256_labserver69.txt. manifest.json lists every file of
this folder with its sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8')
    man = {'batch': 'WL120: Optical Correspondence-based Transport Representation (OCQ v1)',
           'machine': 'LabServer69 RTX 3090 24 GB; Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, torch 2.3.1; the RTX 5080 was not used',
           'protocol_file': 'experiments/ecro_oc120/protocol/oc120.json', 'code_commit': commit, 'raw_root': 'LabServer69 ~/rest_oc120/primary',
           'regime': reg,
           'review_copies': out, 'figures': [{'file': f['file'], 'sha256': sha(E / f['file']), 'scale_M': f.get('scale_M')} for f in figs],
           'note': 'Development runs (dev roots) are not evidence.',
           'post_run_changes': [{'file': 'experiments/ecro_oc120/package120.py',
                                 'kind': 'presentation only (PDF layout: one figure per A4 page with its caption; sentences shared by >= 3 captions '
                                         'shown once under "How to read the figures"; merge note in the header); no decision reads this file',
                                 'frozen_sha256': '09cfeac1d392480acefb5d9f9e0104c2705e98542da98ba26dfa9811809d0ff5',
                                 'closeout_sha256': sha(Path(__file__)),
                                 'disclosure': 'docs/worklogs/120_WORKLOG_OPTICAL_CORRESPONDENCE_DIELECTRIC_REPRESENTATION.md section 2.8'}]}
    pdf = (E / 'index.pdf').resolve()
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', (E / 'index.html').resolve().as_uri()],
                   check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(len(out), 'copies;', len(figs), 'figures; pdf', pdf.stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
