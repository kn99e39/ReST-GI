"""WL121 reviewer package -> evaluation/121 (presentation only; no decision reads this file): review copies of the decision JSONs,
the figures under readable names with captions, manifest.json (sha256), index.html and its PDF (one figure per A4 page with its whole
caption). Run from the repository root after the run root's decision files and figures were copied from LabServer69 into SRC.
  python experiments/ecro_rc121/package121.py SRC [OUTCOME_TXT]"""
import hashlib, html, json, os, re, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

E = Path(os.environ.get('RC121_PKG_OUT', 'evaluation/121'))
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
HERE = Path(__file__).resolve().parent
LABELS = [('tests_ok', 'Contract tests T1-T7 (inconsistent-mechanism stop)'),
          ('H_MATERIAL', 'Material difference from the cell table at the same input cells (Q1)'),
          ('H_CONC_practical', 'Concentrated transport, ECRO practical source (Q2)'),
          ('H_CONC_dense', 'Concentrated transport, dense constructible source (diagnostic for Q4)'),
          ('H_DIST', 'Distributed control, same principle (Q3)'),
          ('H_SRC', 'Advantage with constructible source information (Q4)'),
          ('H_RELOC', 'Bottleneck not relocated (Q5)'),
          ('ARCHITECTURE', 'Larger investigation justified (Q6)')]
ARMS = ('REF: exact first-object transport, two independent halves. G_<lv>_<r>: ECRO-compatible cell table from input '
        'level lv (E / S / F: object patch x direction bin cells; E1 / S1 for the opaque control) to room cells of level r (1: 25 cm, '
        '2: 12.5 cm, 4: 6.25 cm, 8: 3.125 cm). Gfit: ridge table on ECRO input fitted on dictionary lights. Gstar_r: the reference\'s own '
        'room-cell average (information limit of the room cells). C_<lv>: the relation candidate (per input cell, branch group and room '
        'face a shared affine landing map and a 4-component Gaussian response, applied to each source ray). C1_<lv>: the same relations '
        'with one Gaussian (ablation). Cb_<lv>: C fed the binned source (isolates missing input). O: exact per-ray correspondence '
        '(dielectric only). Suffix _p: ECRO practical source (16 points per patch x 64 light samples); _d: dense constructible source '
        '(2^20 light samples on the object).')
ERR = ('Debiased relative L2 error of the 1 cm disk-averaged object-direct irradiance over the 32 held-out lights (reference and '
       'arm Monte-Carlo noise removed using independent halves); bars: cluster-bootstrap 95 % interval over lights; dashed line: '
       'tolerance 0.05.')
FIGS = [
    ('fig1_quality_vs_operator_size_practical_source.png', 'quality_vs_persistent_operator_bytes_per_estimand_practical_source_scatter.png',
     'Quality versus persistent operator size, ECRO practical source',
     'One panel per estimand (concentrated: sphere floor caustic, lens focal and annulus, through-sphere and through-lens reads; '
     'distributed control: opaque sphere ROIs). x: persistent operator bytes (log); y: debiased error (log). ' + ERR + ' ' + ARMS),
    ('fig1_quality_vs_operator_size_dense_source.png', 'quality_vs_persistent_operator_bytes_per_estimand_dense_source_scatter.png',
     'Quality versus persistent operator size, dense constructible source',
     'As the previous figure, with the dense constructible source (2^20 light samples on the object) for G, C and C1. ' + ERR + ' ' + ARMS),
    ('fig2_errors_by_estimand_concentrated.png', 'error_by_arm_concentrated_estimands_practical_source_bars.png',
     'Error by arm, concentrated estimands, practical source',
     'Per concentrated estimand (lens annulus, lens focal disc, through-lens read, sphere floor caustic, through-sphere read): the level-E G '
     'at 25 cm, G_fit, the best practical G, C fed the binned source, the K = 1 ablation, the candidate C, the exact correspondence O and '
     'the reference cell average at 3.125 cm. ' + ERR + ' ' + ARMS),
    ('fig2_errors_by_estimand_distributed_control.png', 'error_by_arm_distributed_control_opaque_sphere_practical_source_bars.png',
     'Error by arm, distributed control (opaque Lambert sphere), practical source',
     'Per control ROI (ceiling, far floor, near floor, walls): the level-E1 G at 25 cm, G_fit, the best practical G, C fed the binned '
     'source, the K = 1 ablation, the candidate C and the reference cell average at 3.125 cm ("0" = the debiased difference is below the '
     'noise). ' + ERR + ' ' + ARMS),
]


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
    return ('ok' if v in ('SUPPORTED', 'True', 'ADEQUATE', 'MATERIAL', 'AVOIDED', 'JUSTIFIED') else
            'no' if v in ('NOT_SUPPORTED', 'False', 'INADEQUATE', 'NOT_JUSTIFIED', 'STOPPED_INCONSISTENT') else
            'mid' if v in ('CONDITIONAL', 'INCONCLUSIVE', 'PRECISION_LIMITED', 'PARTIAL', 'NOT_APPLICABLE', 'NOT_SHOWN') else '')


def render_figs(src):
    out = []
    names = {'S': 'glass_sphere', 'LZ': 'glass_lens', 'O': 'opaque_sphere_control'}
    views = {'VCS': 'floor_caustic_zoom', 'VCC': 'ceiling_zoom', 'V0': 'through_sphere_view', 'VTL': 'through_lens_view', 'VCL': 'focal_floor_zoom',
             'V0in': 'room_view_post_run'}
    notes = {'V0': ' View V0 sits outside the open front of the room, so only the pixels seen through the sphere carry room light '
                   '(the evidence read read_V0 uses only those pixels).',
             'V0in': ' Post-run descriptive view (post121_render.py): the V0 direction moved just inside the open front; the frozen '
                     'fixture job re-run with this view only, every arm value identical to the frozen job.'}
    for p in sorted((src / 'figs').glob('fig3_render_*.png')):
        m = re.match(r'fig3_render_(\w+?)_(\w+)\.png', p.name)
        obj, view = m.group(1), m.group(2)
        out.append((p.name, f'{names.get(obj, obj)}_{views.get(view, view)}_object_direct_render_reference_vs_arms_matched_exposure_and_residual.png',
                    f'{names.get(obj, obj)}, {views.get(view, view)}: matched-exposure renders and residuals (fixture light)',
                    'Top row: object-direct irradiance seen by the camera (room faces through the exact object correspondence), one exposure '
                    'for every panel (white = 99.5 % quantile of the reference, gamma 2.2). Bottom row: arm minus reference on one shared '
                    'absolute scale (blue negative, red positive) with the whole-image relative L2 error. The fixture light is a '
                    'development light (descriptive, not held-out evidence).' + notes.get(view, '') + ' ' + ARMS))
    return out


def main(src, outcome=None):
    src = Path(src)
    E.mkdir(parents=True, exist_ok=True)
    V = load(src / 'verdicts.json') or {}
    copies = {'verdicts.json': 'final_verdicts_and_comparison_rows.json', 'table.json': 'analysis_table_error_ci_bytes_per_object_estimand_arm.json',
              'tests/tests.json': 'contract_tests_T1_T7.json', 'bench/bench.json': 'costs_construction_storage_state_apply_query.json',
              'obj/meta_S.json': 'construction_meta_glass_sphere.json', 'obj/meta_LZ.json': 'construction_meta_glass_lens.json',
              'obj/meta_O.json': 'construction_meta_opaque_sphere.json', 'chain.status': 'chain_status_labserver69.txt',
              'raw_results_sha256_labserver69.txt': 'raw_results_sha256_labserver69.txt',
              'post/cost.json': 'post_run_descriptive_evaluation_path_cost.json'}
    out = []
    for s_, d_ in (('protocol/rc121.json', 'protocol_rc121_frozen.json'), ('protocol/rc121_amendment1.json', 'protocol_rc121_amendment1.json'),
                   ('protocol/rc121_amendment2.json', 'protocol_rc121_amendment2.json')):
        if (HERE / s_).exists():
            shutil.copyfile(HERE / s_, E / d_)
            out.append({'file': d_, 'from': f'experiments/ecro_rc121/{s_}', 'sha256': sha(E / d_)})
    for s, d in copies.items():
        p = src / s
        if p.exists():
            root = 'post/' if s.startswith('post/') else 'run/'
            shutil.copyfile(p, E / d); out.append({'file': d, 'from': f'LabServer69 ~/rest_rc121/primary/{root}{s.removeprefix("post/")}', 'sha256': sha(E / d)})
    figs = []
    for s_, d_, title, cap in FIGS + render_figs(src):
        if (src / 'figs' / s_).exists():
            shutil.copyfile(src / 'figs' / s_, E / d_)
            figs.append({'file': d_, 'from': f'figs/{s_}', 'title': title, 'caption': cap})
    rows = ''.join(f'<tr><td>{html.escape(t)}</td><td class="{cls_of(V.get(k))}">{html.escape(str(V.get(k)))}</td></tr>' for k, t in LABELS)
    split = lambda c: [s for s in re.split(r'(?<=[.)])\s+(?=[A-Z])', c or '') if s]
    count = Counter(s for f in figs for s in dict.fromkeys(split(f['caption'])))
    shared = [s for s in dict.fromkeys(s for f in figs for s in split(f['caption'])) if count[s] >= 3]

    def own(c):
        kept = [s for s in split(c) if s not in shared]
        return ' '.join(kept) + (' Shared definitions: see "How to read the figures".' if len(kept) < len(split(c)) else '')
    shared_html = '<ul class="defs">' + ''.join(f'<li>{html.escape(x)}</li>' for x in shared) + '</ul>' if shared else ''

    def aspect(p):
        b = Path(p).read_bytes()[16:24]
        return int.from_bytes(b[:4], 'big') / max(1, int.from_bytes(b[4:], 'big'))
    wide = lambda f: ' class="wide"' if aspect(E / f['file']) > 1.6 else ''
    fig_html = '\n'.join(f'<figure{wide(f)}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption><b>{html.escape(f["title"])}</b>'
                         f'<br>{html.escape(own(f["caption"]))}</figcaption></figure>' for f in figs)
    links = ' | '.join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in out)
    box = html.escape(Path(outcome).read_text(encoding='utf-8')) if outcome else 'Outcome paragraph not yet written.'
    commit = os.environ.get('RC121_COMMIT', 'see manifest')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL121 reviewer package</title>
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
img{{display:block;max-width:100%;max-height:200mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs + figure{{break-before:auto}}
figure.wide{{page:wide}} figure.wide img{{max-height:140mm}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL121: relationship-centric transport representation, rapid feasibility</h1>
<p>Worklog: docs/worklogs/121_WORKLOG_RELATIONSHIP_CENTRIC_TRANSPORT_REPRESENTATION.md. Protocol: experiments/ecro_rc121/protocol/rc121.json
(frozen), rc121_amendment1.json (execution only) and rc121_amendment2.json (floor-disc ROI existence). Branch ecro_dielectric; code {html.escape(commit)}. Machine: LabServer69 RTX 3090
(torch 2.3.1, float64, deterministic kernels). Estimand: first-object (object-direct) irradiance on the room faces, 1 cm disk average,
read at held-out continuous points and through the objects. Nothing is adopted; no successor batch is authorised.</p>
<div class="box">{box}</div>
<h2>Frozen verdicts (verdicts121.py)</h2>
<table><tr><th>question</th><th>label</th></tr>{rows}</table>
<h2>How to read the figures</h2>
{shared_html}
<h2 class="newpage figs">Figures</h2>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (~/rest_rc121/primary/run); their sha256 list is raw_results_sha256_labserver69.txt. manifest.json lists every
file of this folder with its sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8')
    man = {'batch': 'WL121: Relationship-centric Transport Representation, Rapid Feasibility',
           'machine': 'LabServer69 RTX 3090 24 GB; torch 2.3.1 float64 (deterministic algorithms); the RTX 5080 was not used',
           'protocol_files': ['experiments/ecro_rc121/protocol/rc121.json', 'experiments/ecro_rc121/protocol/rc121_amendment1.json',
                              'experiments/ecro_rc121/protocol/rc121_amendment2.json'],
           'code_commit': commit, 'raw_root': 'LabServer69 ~/rest_rc121/primary/run', 'review_copies': out,
           'figures': [{'file': f['file'], 'from': f['from'], 'sha256': sha(E / f['file'])} for f in figs],
           'note': 'Development runs (~/rest_rc121/dev) are not evidence. package121.py is presentation only. ~/rest_rc121/primary/post holds '
                   'post-run descriptive outputs (V0in render, evaluation-path cost) that no decision reads.'}
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    import tempfile  # a separate profile: with a running Edge the headless call hands off and returns without writing the PDF
    prof = tempfile.mkdtemp(prefix='edge121_')
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()],
                   check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import time  # the Edge launcher may return before the PDF is written: wait until it exists and its size is stable
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(len(out), 'copies;', len(figs), 'figures; pdf', pdf.stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
