"""WL123A reviewer package (presentation only; no decision reads it). python package123a.py RUNROOT FIGROOT
FIGROOT holds figA_final / figB_final / figC_final made by figA123a.py / figB123a.py / figC123a.py with WL123A_RES_SCALE=1.9812 (one
absolute residual scale for every render figure). Copies the figures (already readable names), the frozen result / protocol files, and
writes evaluation/123A/index.html, its PDF (Edge headless, one figure per page) and manifest.json (sha256 of every file)."""
import hashlib, html, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E = REPO / 'evaluation' / '123A'
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
RES_SCALE = 1.9812
COMMITS = ('Stage A freeze 10fb0fc9, amendment 1 5542b315; Stage B freeze 4db98195; Stage C freeze 3bbd1a61 (branch ecro_dielectric, '
           'worktree d01, not pushed)')
REND = ('Top: HIGH of each arm at one exposure (white = 99th-percentile reference radiance in the outlined ROI). Bottom: absolute residual '
        'against the reference on the common scale.')

FIGS = [  # (figure dir, file, title, caption)
    ('figA_final', 'stageA_HIGH_error_vs_output_table_resolution_ladders.png',
     'Stage A: output-chain error vs output-table resolution, exact source',
     'One output table refined at a time, the other exact. Sphere floor caustic: the loss is the sender table (readout 0.000), mainly '
     'spatial (S1 0.406 vs A1 0.131); only the joint SA8m64 tier (4096x the ECRO sender) reaches 0.049. Lens through-focal: readout '
     '0.414 and sender 0.508 (mainly angular); the finest tested pair (R8, SA8m64) 0.057 misses the tolerance. Frozen outcome A_PARTIAL.'),
    ('figA_final', 'stageA_glass_sphere_floor_caustic_zoom_HIGH_render_reference_vs_output_arms_and_residual.png',
     'Stage A render: glass sphere, floor caustic zoom (held-out light 128)', REND),
    ('figA_final', 'stageA_glass_sphere_room_view_HIGH_render_reference_vs_output_arms_and_residual.png',
     'Stage A render: glass sphere, room view (held-out light 134)', REND + ' Receivers: small residuals at this scale.'),
    ('figA_final', 'stageA_lens_through_lens_view_HIGH_render_reference_vs_output_arms_and_residual.png',
     'Stage A render: lens, view through the lens (held-out light 132)', REND),
    ('figA_final', 'stageA_lens_room_view_HIGH_render_reference_vs_output_arms_and_residual.png',
     'Stage A render: lens, room view (held-out light 141)', REND + ' Receivers: small residuals at this scale.'),
    ('figB_final', 'stageB_HIGH_error_by_arm_bars.png', 'Stage B: HIGH error per arm (selective two-tier refinement R and controls)',
     'Lens through-focal: R 0.027 (adequate; ECRO 0.608). Sphere floor caustic: R 0.096 (inadequate; ECRO 0.425); the same fine tier '
     'on every slot 0.033 (adequate); sender part with the flux mask 0.096 vs everywhere 0.033: the remaining loss is in slots outside '
     'the mask. Frozen outcome B_PARTIAL.'),
    ('figB_final', 'stageB_complete_image_error_by_arm_bars.png', 'Stage B: complete-image error per arm', 'Same arms, complete image.'),
    ('figB_final', 'stageB_output_state_size_by_arm.png', 'Stage B: output state per held-out workload',
     'Float entries of the output tables (object + room), log scale. Median selective / uniform fine: 0.101 (sphere), 0.081 (lens); '
     'selective / ECRO about 300x.'),
    ('figB_final', 'stageB_glass_sphere_floor_caustic_zoom_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: glass sphere, floor caustic zoom (held-out light 128)', REND),
    ('figB_final', 'stageB_glass_sphere_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: glass sphere, room view (held-out light 134)', REND),
    ('figB_final', 'stageB_lens_through_lens_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: lens, view through the lens (held-out light 132)',
     REND + ' The ECRO chain loses the focal structure entirely; R and the uniform fine tiers restore it, with residual at the '
     'shadow edges.'),
    ('figB_final', 'stageB_lens_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage B render: lens, room view (held-out light 141)', REND),
    ('figC_final', 'stageC_HIGH_error_by_arm_bars.png', 'Stage C: HIGH error per arm (first-order sub-slot term F, oracle)',
     'F halves the loss but is adequate on neither loss ROI: sphere floor caustic 0.226 (ECRO 0.425, R 0.098, uniform 0.035), lens '
     'through-focal 0.267 (ECRO 0.607, R 0.027). Ablations: the sphere gain is spatial (spatial dims 0.239, angular 0.407), the lens '
     'gain mostly angular (0.293 vs 0.485). Frozen outcome C_INSUFFICIENT.'),
    ('figC_final', 'stageC_complete_image_error_by_arm_bars.png', 'Stage C: complete-image error per arm', 'Same arms, complete image.'),
    ('figC_final', 'stageC_nonnegativity_excess_by_part.png', 'Stage C: non-negativity of the first-order term',
     'Per family and part: pooled negative fraction of L_F (luminance) and its permuted-value floor. The object sender under the class-1 '
     'counting (the object\'s own delta run to a source included) exceeds the rule (excess 0.044 sphere, 0.035 lens); the class-2 part '
     '(0.008 / 0.002) and the room readout (0.000 / 0.000) hold.'),
    ('figC_final', 'stageC_glass_sphere_floor_caustic_zoom_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage C render: glass sphere, floor caustic zoom (held-out light 128)',
     REND + ' The F image carries per-read signed-weight noise (dark speckle = negative pixels, clipped at 0 in the display); the '
     'debiased metric removes the noise variance.'),
    ('figC_final', 'stageC_glass_sphere_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage C render: glass sphere, room view (held-out light 134)', REND),
    ('figC_final', 'stageC_lens_through_lens_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage C render: lens, view through the lens (held-out light 132)',
     REND + ' F restores little of the focal shadow structure that R and the uniform fine tiers recover.'),
    ('figC_final', 'stageC_lens_room_view_HIGH_render_reference_vs_arms_and_residual.png',
     'Stage C render: lens, room view (held-out light 141)', REND),
]
COPIES = [  # (source relative to the run root or the repo, readable name)
    ('run:A/stageA.json', 'stageA_results_frozen_analysis.json'),
    ('run:B/stageB.json', 'stageB_results_frozen_analysis.json'),
    ('run:C/stageC.json', 'stageC_results_frozen_analysis.json'),
    ('run:chainA.status', 'stageA_chain_status_local_5080.txt'),
    ('run:chainB.status', 'stageB_chain_status_local_5080.txt'),
    ('run:chainC.status', 'stageC_chain_status_local_5080.txt'),
    ('repo:experiments/ecro_oi123a/protocol/oi123a.json', 'protocol_stageA_oi123a.json'),
    ('repo:experiments/ecro_oi123a/protocol/oi123a_b.json', 'protocol_stageB_oi123a_b.json'),
    ('repo:experiments/ecro_oi123a/protocol/oi123a_c.json', 'protocol_stageC_oi123a_c.json'),
]
HOWTO = [
    'Metric: WL119B Stage D debiased block metric, relative L2 against the exact probe (exact output tables, exact source); two '
    'independent camera seeds; error bars +- 2 SE (launch jackknife). Adequate = verdict ADEQUATE and eps + SE <= 0.05. Dashed line: '
    'tolerance 0.05.',
    'HIGH = camera events >= 3 (R1 counting). Class 1 = reads on the stationary room rectangles (they read the room readout table and, '
    'where a walk enters the object, the object sender table); class 2 = camera event 2 on the dielectric (it reads the object sender '
    'table directly).',
    'Arms: ECRO output chain = room readout R1 (25 cm patch) + object sender SA1m1 (level-1 cell x 64 bins). R = Stage B selective '
    'two-tier refinement (fine tier on slots / patches flagged by light-traced direct-source flux). Uniform fine = the same fine tiers on '
    'every slot. F = Stage C first-order sub-slot term on every ECRO entry (least squares on the slot\'s valid set), oracle-estimated.',
    'Every arm uses the exact source and exact local transport (oracle output capacity). Practical source acquisition, EXC realisations '
    'and learned integration were not run (Stage D was not reached).',
    f'Render figures: one held-out light per ROI (the workload with the most ROI pixels), mean of the two camera seeds, HIGH only. Top '
    f'row: linear exposure, white = 99th-percentile reference radiance in the outlined ROI, gamma 1/2.2. Bottom row: absolute residual '
    f'|arm - reference| (mean over RGB) on ONE scale for every WL123A render figure, [0, {RES_SCALE}] radiance units, square-root '
    f'display, colour bar in real units; {RES_SCALE} = the largest per-figure 99th-percentile in-ROI residual over all twelve render '
    f'figures. The caustic-zoom and through-lens views are the crops of the two loss ROIs.',
]
OUTCOME = (
    'Stage A (A_PARTIAL): with the exact source, the sphere floor-caustic loss is the object sender table (mainly spatial); the lens '
    'through-focal loss is the room readout plus the sender (mainly angular). Uniform adequate states need about 4096x the ECRO sender.\n'
    'Stage B (B_PARTIAL): selective two-tier refinement R resolves the lens through-focal ROI (0.027) at a median 0.08 of the uniform '
    'fine state (about 300x the ECRO tables); on the sphere floor caustic it leaves 0.096 (the uniform fine tier gives 0.033).\n'
    'Stage C (C_INSUFFICIENT): one first-order sub-slot term F on every ECRO entry (5x object / 3x room state) gives 0.226 (sphere) and '
    '0.267 (lens): better than ECRO, worse than R on both loss ROIs; its class-1 sender part fails the non-negativity rule.\n'
    'Stage D was not run (no candidate met the frozen sufficiency rule). Nothing is adopted; no successor is authorised. Practical-source, '
    'EXC and learned (trained-generator) behaviour of every candidate is unmeasured.')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def aspect(p):
    b = Path(p).read_bytes()[16:24]
    return int.from_bytes(b[:4], 'big') / max(1, int.from_bytes(b[4:], 'big'))


def table(VB, VC):
    rows = [('sphere floor caustic (loss ROI)', 'S_ZC:floor_caustic'), ('lens through-focal (loss ROI)', 'L_VTLL:through_focal'),
            ('sphere receivers minus caustic (control)', 'S_V0:receiver_minus_caustic'), ('lens receivers (control)', 'L_V0:receiver'),
            ('opaque floor near (control)', 'O_V0:floor_near')]

    def cell(V, roi, a):
        r = V['rois'].get(roi, {}).get('high', {}).get(a)
        if not r or r.get('eps') is None:
            return '<td>-</td>'
        ok = r['verdict'] == 'ADEQUATE' and r['eps'] + r['se'] <= 0.05
        return f'<td class="{"ok" if ok else ""}">{r["eps"]:.3f} &plusmn; {r["se"]:.3f}</td>'
    h = ('<table><tr><th>ROI (HIGH)</th><th>ECRO</th><th>R (selective)</th><th>uniform fine</th><th>F (first-order)</th>'
         '<th>F sender only</th><th>F readout only</th></tr>')
    for lab, roi in rows:
        h += (f'<tr><td>{lab}</td>' + cell(VC, roi, 'base') + cell(VB, roi, 'sel') + cell(VB, roi, 'uni') + cell(VC, roi, 'F')
              + cell(VC, roi, 'FS') + cell(VC, roi, 'FR') + '</tr>')
    return h + '</table><p>Green: adequate. ECRO / F columns from the Stage C run; R / uniform from the Stage B run (Stage C repeats them on its own reads: R 0.098 / 0.027, uniform 0.035 / 0.025 on the two loss ROIs).</p>'


def main(run, figroot):
    run, figroot = Path(run), Path(figroot)
    E.mkdir(parents=True, exist_ok=True)
    figs = []
    for d, fn, title, cap in FIGS:
        shutil.copyfile(figroot / d / fn, E / fn)
        figs.append({'file': fn, 'from': f'{d}/{fn} (fig{d[3]}123a.py, WL123A_RES_SCALE={RES_SCALE})', 'title': title, 'caption': cap})
    copies = []
    for src, dst in COPIES:
        kind, rel = src.split(':', 1)
        p = (run if kind == 'run' else REPO) / rel
        shutil.copyfile(p, E / dst)
        copies.append({'file': dst, 'from': ('results/oi123a/primary/' if kind == 'run' else '') + rel, 'sha256': sha(E / dst)})
    idx = {k: json.loads((figroot / f'fig{k}_final' / f'fig{k}_index.json').read_text()) for k in 'ABC'}
    VB = json.loads((run / 'B' / 'stageB.json').read_text()); VC = json.loads((run / 'C' / 'stageC.json').read_text())
    VA = json.loads((run / 'A' / 'stageA.json').read_text())
    wide = lambda f: ' class="wide"' if aspect(E / f['file']) > 1.6 else ''
    fig_html = '\n'.join(f'<figure{wide(f)}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption><b>'
                         f'{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in figs)
    links = ' | '.join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in copies)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL123A reviewer package</title>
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
<h1>WL123A: ECRO output information preservation</h1>
<p>Worklog: docs/worklogs/123A_WORKLOG_ECRO_OUTPUT_INFORMATION_PRESERVATION.md. Code: experiments/ecro_oi123a/; {html.escape(COMMITS)}.
Machine: local RTX 5080 16 GB (owner placement). Workloads: WL119A glass sphere (held-out lights 128-143), WL119B fixture lens (held-out
lights 128-157), opaque sphere control (128-135); two camera seeds each. No learned generator was trained; nothing is adopted; no
successor batch is authorised.</p>
<div class="box">{html.escape(OUTCOME)}</div>
<h2>Frozen outcomes</h2>
<p>Stage A <b>{html.escape(VA['outcome'])}</b>; Stage B <b>{html.escape(VB['outcome'])}</b> (tests_ok {VB['tests_ok']}, contract_ok
{VB['contract_ok']}, cost_ok {VB['cost_ok']}); Stage C <b>{html.escape(VC['outcome'])}</b> (tests_ok {VC['tests_ok']}, contract_ok
{VC['contract_ok']}, nonneg_ok {VC['nonneg_ok']}). Stage D: not run.</p>
{table(VB, VC)}
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
<h2 class="figs">Figures</h2>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay in the worktree run root results/oi123a/primary (gitignored). manifest.json lists every file of this folder with its
sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    man = {'batch': 'WL123A: ECRO Output Information Preservation',
           'machine': 'local RTX 5080 16 GB, owner placement',
           'code_commits': COMMITS, 'raw_root': 'results/oi123a/primary (worktree d01, gitignored)',
           'figure_scripts': f'experiments/ecro_oi123a/figA123a.py, figB123a.py, figC123a.py (presentation only), WL123A_RES_SCALE={RES_SCALE}',
           'residual_scale_all_render_figures': RES_SCALE, 'render_figure_index': idx,
           'review_copies': copies,
           'figures': [{'file': f['file'], 'from': f['from'], 'sha256': sha(E / f['file'])} for f in figs],
           'note': 'Presentation only; no decision reads this folder. Development runs are not evidence.'}
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge123a_')  # separate profile: with a running Edge the headless call hands off without writing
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
    (E / 'manifest.json').write_text(json.dumps(man, indent=1), newline='\n')
    print(len(copies), 'copies;', len(figs), 'figures; pdf', pdf.stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
