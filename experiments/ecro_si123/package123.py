"""WL123 reviewer package (presentation only; no decision reads it). python package123.py RUNROOT FIGDIR
Copies the Stage A / B figures (made by fig123.py / fig123b.py into FIGDIR) under readable names, the frozen result / protocol files, and
writes evaluation/123/index.html, its PDF (Edge headless, one figure per page) and manifest.json (sha256 of every file)."""
import hashlib, html, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E = REPO / 'evaluation' / '123'
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
COMMITS = ('Stage A freeze 9f52636e, amendments 1351280c / 14bc37d5 / 9759f6cf; Stage B freeze ab712240, amendments 377e48d9 / '
           '2f50f098 (branch ecro_dielectric, not pushed)')

FIGS = [  # (source in FIGDIR, readable name, title, caption)
    ('stageA_attribution.png', 'stageA_HIGH_error_by_output_and_input_encoding_bars.png',
     'Stage A: HIGH error by output x input encoding (4 gated ROIs)',
     'Factorial with the exact or the Stage A ECRO output arm and five source encodings. The material source potential is only on the '
     'lens focal spot seen through the lens (0.611 vs 0.414); there the angular x16 input recovers most of it, the spatial x16 input almost '
     'nothing. Frozen Stage A outcome: PROCEED_B.'),
    ('stageA_attribution_image.png', 'stageA_complete_image_error_by_output_and_input_encoding_bars.png',
     'Stage A: complete-image error by output x input encoding',
     'Same arms on the complete image (all camera events), same ROIs.'),
    ('render_S_ZC.png', 'stageA_glass_sphere_floor_caustic_zoom_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage A render: glass sphere, floor caustic zoom (held-out light 128)',
     'Top: HIGH of each arm. Bottom: absolute residual against the reference. The sharp caustic ring of the reference (bright rim, darker '
     'centre) is blurred in every arm; the residual concentrates on the ring.'),
    ('render_S_V0.png', 'stageA_glass_sphere_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage A render: glass sphere, room view (held-out light 134)',
     'Receivers minus the caustic: small errors everywhere.'),
    ('render_L_VTLL.png', 'stageA_lens_through_lens_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage A render: lens, view through the lens toward the light (held-out light 132)',
     'The lit focal region seen through the lens. The ECRO input (c1) arms carry the largest residual; the angular x16 input (c16) '
     'reduces it toward the ECRO-output, exact-input arm.'),
    ('render_L_V0.png', 'stageA_lens_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage A render: lens, room view (held-out light 141)',
     'Receivers: small errors everywhere.'),
    ('stageB_arms_high.png', 'stageB_HIGH_error_by_output_chain_and_input_bars.png',
     'Stage B: HIGH error by output chain x input (4 gated ROIs)',
     'Through the lens, the ECRO output chain with an exact input already gives 0.608; the candidate moves the ECRO-input chain from '
     '0.698 to 0.632, unchanged by practical acquisition (0.632) and fitted EXC tables (0.633). On the sphere caustic the candidate '
     'changes nothing (class-2 component, reflected incident field). Frozen Stage B outcome: STOP_OUTPUT_DOMINANT.'),
    ('stageB_arms_image.png', 'stageB_complete_image_error_by_output_chain_and_input_bars.png',
     'Stage B: complete-image error by output chain x input',
     'Same arms on the complete image. Through the lens: 0.527 (exact input), 0.606 (ECRO input), 0.548 (candidate).'),
    ('stageB_first_object.png', 'stageB_first_object_direct_light_outgoing_table_error_bars.png',
     'Stage B: first-object error of the object\'s direct-light outgoing table',
     'Held-out lights, ECRO output slots, EXC realisations A / B, WL119B C.5 bin metric. Candidate: sphere 0.445 -> 0.234 (oracle) / '
     '0.259 (practical); lens 0.564 -> 0.179 / 0.182. Dashed: WL119B bin tolerance 0.10. Bars: light-bootstrap 95 % CI.'),
    ('renderB_S_ZC.png', 'stageB_glass_sphere_floor_caustic_zoom_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: glass sphere, floor caustic zoom (held-out light 128)',
     'The candidate and the fitted practical chain leave the caustic residual of the ECRO-input chain unchanged (the caustic HIGH reads '
     'only the reflected incident field).'),
    ('renderB_S_V0.png', 'stageB_glass_sphere_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: glass sphere, room view (held-out light 134)', 'Receivers minus the caustic.'),
    ('renderB_L_VTLL.png', 'stageB_lens_through_lens_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: lens, view through the lens toward the light (held-out light 132)',
     'The ECRO output chain with an exact input (third panel) already leaves about the residual of the Stage A output arm with the ECRO '
     'input (second); the candidate (fifth) and the fitted practical chain (sixth) remove only part of the extra residual of the '
     'ECRO-input chain (fourth).'),
    ('renderB_L_V0.png', 'stageB_lens_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: lens, room view (held-out light 141)', 'Receivers: small errors everywhere.'),
]
COPIES = [  # (source relative to the run root or the repo, readable name)
    ('run:A/stageA.json', 'stageA_results_frozen_analysis.json'),
    ('run:B/stageB.json', 'stageB_results_frozen_analysis.json'),
    ('run:B/cost_S.json', 'stageB_cost_glass_sphere.json'),
    ('run:B/cost_L.json', 'stageB_cost_lens.json'),
    ('run:chainB.status', 'stageB_chain_status_local_5080.txt'),
    ('repo:experiments/ecro_si123/protocol/si123.json', 'protocol_stageA_si123.json'),
    ('repo:experiments/ecro_si123/protocol/si123b.json', 'protocol_stageB_si123b.json'),
]
HOWTO = [
    'Metric: WL119B Stage D debiased block metric, relative L2 against the exact probe (exact output, exact input); two independent '
    'camera seeds; error bars +- 2 SE (launch jackknife). Dashed line in the error bar charts: tolerance 0.05.',
    'HIGH = camera events >= 3 (R1 counting). Class 1 = reads on the stationary rectangles; class 2 = reads on the object surface.',
    'Inputs (the object\'s incident field): exact; c1 = ECRO encoding (level-1 cells x 64 bins); s1 = spatial x16; c16 = angular x16 '
    '(4 x 4 sub-bins); s16 = both (x256); cd16 = candidate (direct part at x16 angular, reflected part at c1; 8.5x state); p1 / pd16 = '
    'practical c1 / cd16 from the existing 16-point source recipe.',
    'Output chains: Stage A output arm (room S1 25 cm patch, object SA level 1); ECRO output chain = Stage A arm plus the object\'s sender '
    'table where the room reads the object (SA level 1, m 1); fitted EXC = the same chain with the sender / output tables computed from '
    'one finite EXC chain realisation (no learned generator).',
    'Render figures: one held-out light per gated ROI (the workload with the most ROI pixels), mean of the two camera seeds, HIGH only. '
    'Top row: linear exposure, white = 99th-percentile reference radiance in the outlined ROI, gamma 1/2.2. Bottom row: absolute residual '
    '|arm - reference| (mean over RGB) on ONE scale for every WL123 render figure, [0, 2.07] radiance units, square-root display, colour '
    'bar in real units; values above 2.07 clip. 2.07 = the largest per-figure 99th-percentile in-ROI residual over all eight render figures.',
]
OUTCOME = (
    'Stage A (frozen outcome PROCEED_B): material source-side potential only on the lens focal spot seen through the lens (0.197); the '
    'angular x16 input recovers 0.152 of it.\n'
    'Stage B (frozen outcome STOP_OUTPUT_DOMINANT): with the object\'s sender table in the chain, an exact source still leaves 0.608 '
    '(through-lens focal HIGH) and 0.426 (sphere floor caustic HIGH) against the 0.05 tolerance. The candidate (direct incident part at x16 '
    'angular sub-bins, 8.5x input state, 5.5-6.8x EXC entries) improves the through-lens focal HIGH by 0.066 (0.698 -> 0.632), and this '
    'survives practical acquisition and fitted EXC tables (0.633). It does not change the sphere caustic (class-2, reflected incident field). '
    'First-object tables: sphere 0.445 -> 0.259, lens 0.564 -> 0.182 (practical).\n'
    'Nothing is adopted; no successor is authorised. Learned (trained-generator) behaviour is unmeasured.')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def aspect(p):
    b = Path(p).read_bytes()[16:24]
    return int.from_bytes(b[:4], 'big') / max(1, int.from_bytes(b[4:], 'big'))


def main(run, figdir):
    run, figdir = Path(run), Path(figdir)
    E.mkdir(parents=True, exist_ok=True)
    figs = []
    for src, dst, title, cap in FIGS:
        shutil.copyfile(figdir / src, E / dst)
        figs.append({'file': dst, 'from': f'{figdir.name}/{src} (fig123.py / fig123b.py)', 'title': title, 'caption': cap})
    copies = []
    for src, dst in COPIES:
        kind, rel = src.split(':', 1)
        p = (run if kind == 'run' else REPO) / rel
        shutil.copyfile(p, E / dst)
        copies.append({'file': dst, 'from': ('results/si123/primary/' if kind == 'run' else '') + rel, 'sha256': sha(E / dst)})
    idx = {**json.loads((figdir / 'fig_index.json').read_text()), 'stageB': json.loads((figdir / 'figB_index.json').read_text())}
    VB = json.loads((run / 'B' / 'stageB.json').read_text())
    gates = VB['gates']
    gate_cols = ['pot_material', 'G_ideal', 'G_prac', 'G_fit', 'out_dom', 'residual', 'masked', 'harm']
    rows = ''.join(f'<tr><td>{html.escape(k)}</td>' + ''.join(f'<td class="{"ok" if g[c] else ""}">{g[c]}</td>' for c in gate_cols) + '</tr>'
                   for k, g in gates.items())
    gate_tab = '<table><tr><th>ROI</th>' + ''.join(f'<th>{c}</th>' for c in gate_cols) + f'</tr>{rows}</table>'
    wide = lambda f: ' class="wide"' if aspect(E / f['file']) > 1.6 else ''
    fig_html = '\n'.join(f'<figure{wide(f)}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption><b>'
                         f'{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in figs)
    links = ' | '.join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in copies)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL123 reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#1d1d1d;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:left}}
th{{background:#f3f3f3}} td.ok{{background:#e3f2e6}}
.box{{background:#f6f6f6;border-left:4px solid #2a78d6;padding:8px 12px;margin:10px 0;white-space:pre-wrap}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:200mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs + figure{{break-before:auto}}
figure.wide{{page:wide}} figure.wide img{{max-height:150mm}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL123: ECRO source information preservation</h1>
<p>Worklog: docs/worklogs/123_WORKLOG_ECRO_SOURCE_INFORMATION_PRESERVATION.md. Code: experiments/ecro_si123/; {html.escape(COMMITS)}.
Machine: local RTX 5080 16 GB (owner placement). Workloads: WL119A glass sphere (held-out lights 128-143), WL119B fixture lens (held-out
lights 128-157), opaque sphere control (128-135). No learned generator was trained; nothing is adopted; no successor batch is authorised.</p>
<div class="box">{html.escape(OUTCOME)}</div>
<h2>Stage B frozen gates (analyze123b.py; HIGH, gated and control ROIs)</h2>
{gate_tab}
<p>Outcome: <b>{html.escape(VB['outcome'])}</b>; tests_ok {VB['tests_ok']}, contract_ok {VB['contract_ok']}, cost_ok {VB['cost_ok']}.</p>
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay in the worktree run root results/si123/primary (gitignored). manifest.json lists every file of this folder with its
sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8')
    man = {'batch': 'WL123: ECRO Source Information Preservation',
           'machine': 'local RTX 5080 16 GB (driver 610.88), owner placement',
           'code_commits': COMMITS, 'raw_root': 'results/si123/primary (worktree d01, gitignored)',
           'figure_scripts': 'experiments/ecro_si123/fig123.py, fig123b.py (presentation only), run with WL123_RES_SCALE=2.0667',
           'residual_scale_all_render_figures': 2.0667, 'render_figure_index': idx,
           'review_copies': copies,
           'figures': [{'file': f['file'], 'from': f['from'], 'sha256': sha(E / f['file'])} for f in figs],
           'note': 'Presentation only; no decision reads this folder. Development runs are not evidence.'}
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge123_')  # separate profile: with a running Edge the headless call hands off without writing
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):  # the launcher may return before the PDF is written: wait until its size is stable
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(len(copies), 'copies;', len(figs), 'figures; pdf', pdf.stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
