"""WL122 reviewer package -> evaluation/122 (presentation only; no decision reads this file): review copies of the decision JSONs and
both protocols, the figures under readable names with captions, manifest.json (sha256), index.html and its PDF (one figure per A4 page
with its whole caption). Run from the repository root after both chains completed:
  python experiments/ecro_cl122/package122.py results/cl122/primary [OUTCOME_TXT]"""
import hashlib, html, json, os, re, shutil, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

E = Path(os.environ.get('CL122_PKG_OUT', 'evaluation/122'))
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
HERE = Path(__file__).resolve().parent
LABELS_A = [('tests_ok', 'Stage A contract tests T1-T6'),
            ('H_EFF_practical', 'Sub-cell efficiency vs matched-budget grid refinement, ECRO practical source (Q1, Q3)'),
            ('H_EFF_dense', 'Same, dense constructible source (ideal)'),
            ('H_DIST_by_rung', 'Distributed control (opaque Lambert sphere), per rung (Q2)'),
            ('H_SRC', 'Does the practical source remove the ideal advantage? (Q3)'),
            ('STAGE_A', 'Stage A outcome (gate rung for Stage B)')]
ARMS = ('C<din><dout>_<l>: candidate rung, joint spatial-angular Legendre input basis of total degree din on each object input cell '
        '(patch x incident-direction bin), output basis of degree dout on room cells of level l (1 / 2 / 4 / 8: 25 / 12.5 / 6.25 / '
        '3.125 cm); operator T = K G^-1 projected from exact transport (no training). G_<lv>_<l>: cell grid (the constant-basis case) at '
        'object input level lv (E / S / F; opaque control E1 / S1) and room level l. R_<lv>: WL121 relation arm (descriptive; its '
        'per-source state is the practical ray list). Suffix _p: ECRO practical source (16 points per patch x 64 light samples); _d: '
        'dense constructible source (2^20 light samples).')
ERR = ('Debiased relative L2 error of the 1 cm disk-averaged irradiance over the 32 held-out lights (reference and arm Monte-Carlo '
       'noise removed with independent halves and replicate constructions); bars: cluster-bootstrap 95 % interval over lights; dashed '
       'line: tolerance 0.05.')
ARMS_B = ('SEQ_<rung>: sequential application in coefficient space (B1: room->room Lambert operator after the object operator; B2: '
          'object operator after the room->object-cell operator). DIR_<rung>: the composed operator projected directly (no '
          'intermediate projection). GSEQ_<lv>_<l>: grid composition (constant basis) at object input level lv and room level l. '
          'GDIR_<l>: directly composed grid (descriptive). Gated rung C11_2; C22_2 descriptive. Bytes: sum of the persistent bytes of '
          'the arm\'s operators.')
FIGS = [
    ('figs/fig1_concentrated_error_vs_bytes_practical_source.png', 'stageA_concentrated_error_vs_operator_bytes_practical_source.png',
     'Stage A: concentrated estimands, error versus persistent operator bytes, ECRO practical source',
     'Panels: glass-sphere floor caustic, lens focal disc, through-lens read (the three gated concentrated estimands). x: persistent '
     'operator bytes per object (log); y: debiased error (log). ' + ERR + ' ' + ARMS),
    ('figs/fig2_concentrated_error_vs_bytes_dense_source.png', 'stageA_concentrated_error_vs_operator_bytes_dense_source.png',
     'Stage A: concentrated estimands, error versus persistent operator bytes, dense constructible source',
     'As the previous figure with the dense source (ideal regime). ' + ERR + ' ' + ARMS),
    ('post/post_fig_concentrated_error_vs_bytes_with_wl121_relations.png',
     'stageA_concentrated_error_vs_bytes_with_wl121_relation_arms_post_run_descriptive.png',
     'Post-run descriptive: Stage A practical-source comparison with the WL121 relation arms added',
     'The first figure with WL121\'s relation arms R_E / R_S / R_F (persistent bytes from WL121; descriptive because their per-source '
     'state is the practical ray list, 0.40 MB per source for the sphere and 1.05 MB for the lens, while the candidate\'s per-source '
     'state is a moment vector of 69-178 KB). Written after both chains completed (post122_relation_fig.py); no decision reads it. '
     + ERR + ' ' + ARMS),
    ('figs/fig5_descriptive_concentrated_error_vs_bytes_practical_source.png',
     'stageA_descriptive_concentrated_error_vs_operator_bytes_practical_source.png',
     'Stage A: descriptive concentrated estimands (through-sphere read, lens annulus), practical source',
     'Not gated. ' + ERR + ' ' + ARMS),
    ('figs/fig3_distributed_error_vs_bytes_practical_source.png', 'stageA_distributed_control_error_vs_operator_bytes_practical_source.png',
     'Stage A: distributed control (opaque Lambert sphere), error versus persistent operator bytes, practical source',
     'Panels: ceiling, far floor, near floor, walls. A rung FAILs the distributed rule if its paired lower bound against the matched '
     'grid exceeds 0.02. ' + ERR + ' ' + ARMS),
    ('figs/figB1_B1_error_vs_bytes.png', 'stageB_B1_concentrated_to_distributed_error_vs_chain_bytes.png',
     'Stage B, B1 (light -> glass sphere -> room -> Lambert -> room): error versus chain bytes',
     'Gated: ceiling, walls, far floor, near floor; floor caustic descriptive. ' + ERR + ' ' + ARMS_B),
    ('figs/figB2_B2_error_vs_bytes.png', 'stageB_B2_distributed_to_concentrated_HIGH_family_error_vs_chain_bytes.png',
     'Stage B, B2 (light -> room Lambert -> glass sphere -> room; HIGH path family): error versus chain bytes',
     'Gated: ceiling, walls, far floor, near floor; floor caustic descriptive. ' + ERR + ' ' + ARMS_B),
    ('figs/figB3_floor_render_B1.png', 'stageB_B1_floor_render_reference_vs_arms_matched_exposure.png',
     'Stage B, B1: floor irradiance, physical composition P versus arms (held-out light 0, descriptive)',
     'Floor irradiance of the composed transport for the first of the 32 held-out lights, one exposure for every panel (white = 99.5 % '
     'quantile of P, gamma 2.2); panels P, the C11_2 sequential and direct arms, the matched grid composition and the descriptive C22_2 '
     'arms. Picture only: the estimands are the disk-averaged ROIs of the error figures. ' + ARMS_B),
    ('figs/figB3_floor_render_B2.png', 'stageB_B2_floor_render_reference_vs_arms_matched_exposure.png',
     'Stage B, B2: floor irradiance, physical composition P versus arms (held-out light 0, descriptive)',
     'Floor irradiance of the composed transport for the first of the 32 held-out lights, one exposure for every panel (white = 99.5 % '
     'quantile of P, gamma 2.2); panels P, the C11_2 sequential and direct arms, the matched grid composition and the descriptive C22_2 '
     'arms. Picture only: the estimands are the disk-averaged ROIs of the error figures. ' + ARMS_B),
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
    if v in ('SUPPORTED', 'True', 'RETAINED', 'PRESERVED', 'PROCEED_TO_B', 'PASS'):
        return 'ok'
    if v in ('NOT_SUPPORTED', 'False', 'NO_INTRINSIC_ADVANTAGE', 'DESTROYED', 'REMOVED') or v.startswith('STOP'):
        return 'no'
    return 'mid' if v in ('CONDITIONAL', 'INCONCLUSIVE') or 'INCONCLUSIVE' in v else ''


def render_figs():
    names = {'S': 'glass_sphere', 'LZ': 'glass_lens', 'O': 'opaque_sphere_control'}
    views = {'VCS': 'floor_caustic_zoom', 'VCC': 'ceiling_zoom', 'V0': 'through_sphere_view', 'VTL': 'through_lens_view',
             'VCL': 'focal_floor_zoom'}
    out = []
    note = {('S', 'V0'): ' View V0 sits outside the open front of the room, so only the pixels seen through the sphere carry room '
                         'light (the evidence read read_V0 uses only those pixels).'}
    # O / V0 is omitted: from outside the open front an opaque sphere shows no room light, every panel is black (manifest note)
    for obj, view in (('S', 'VCS'), ('S', 'VCC'), ('S', 'V0'), ('LZ', 'VCL'), ('LZ', 'VTL')):
        n, v = names[obj], views[view]
        out.append((f'figs/fig4_fixture_render_{obj}_{view}.png', f'stageA_{n}_{v}_render_reference_vs_arms_matched_exposure.png',
                    f'Stage A: {n.replace("_", " ")}, {v.replace("_", " ")}: matched-exposure renders (fixture light)',
                    'Object-direct irradiance seen by the camera (room faces through the exact object correspondence), one '
                    'exposure for every panel (white = 99.5 % quantile of REF, gamma 2.2). Panels: REF, the WL121 relation arm R_E '
                    '(descriptive), the level-8 grids and the four candidate rungs. Fixture light: a development light, not '
                    'held-out evidence.' + note.get((obj, view), '') + ' ' + ARMS))
    return out


def main(src, outcome=None):
    src = Path(src)
    E.mkdir(parents=True, exist_ok=True)
    VA = load(src / 'verdicts.json') or {}
    VB = load(src / 'verdictsB.json') or {}
    copies = {'verdicts.json': 'stageA_final_verdicts_and_comparison_rows.json',
              'table.json': 'stageA_analysis_table_error_ci_bytes_per_object_estimand_arm.json',
              'tests/tests.json': 'stageA_contract_tests_T1_T6.json',
              'verdictsB.json': 'stageB_final_verdicts_and_comparison_rows.json',
              'tableB.json': 'stageB_analysis_table_error_ci_bytes_per_scenario_estimand_arm.json',
              'testsB.json': 'stageB_contract_tests_TB1_TB5.json',
              'chain.status': 'stageA_chain_status.txt', 'chainB.status': 'stageB_chain_status.txt',
              'post/post_relation_comparison.json': 'post_run_descriptive_wl121_relation_comparison.json'}
    out = []
    for s_, d_ in (('protocol/cl122.json', 'protocol_cl122_stageA_frozen.json'),
                   ('protocol/cl122_stageB.json', 'protocol_cl122_stageB_frozen.json')):
        shutil.copyfile(HERE / s_, E / d_)
        out.append({'file': d_, 'from': f'experiments/ecro_cl122/{s_}', 'sha256': sha(E / d_)})
    for s, d in copies.items():
        if (src / s).exists():
            shutil.copyfile(src / s, E / d)
            out.append({'file': d, 'from': f'results/cl122/primary/{s}', 'sha256': sha(E / d)})
    figs = []
    for s_, d_, title, cap in FIGS[:5] + render_figs() + FIGS[5:]:
        if (src / s_).exists():
            shutil.copyfile(src / s_, E / d_)
            figs.append({'file': d_, 'from': f'results/cl122/primary/{s_}', 'title': title, 'caption': cap})
    rows = ''
    for k, t in LABELS_A:
        v = VA.get(k)
        if isinstance(v, dict):
            v = ', '.join(f'{a} {b}' for a, b in v.items())
        if k == 'STAGE_A':
            v = f'{v} (rung {VA.get("STAGE_B_GATE", {}).get("rung")})'
        rows += f'<tr><td>A</td><td>{html.escape(t)}</td><td class="{cls_of(VA.get(k) if not isinstance(VA.get(k), dict) else v)}">{html.escape(str(v))}</td></tr>'
    rows += f'<tr><td>B</td><td>Stage B contract tests TB1-TB5</td><td class="{cls_of(VB.get("tests_ok"))}">{VB.get("tests_ok")}</td></tr>'
    qs = {'H_COMP': 'Sequential coefficient composition vs matched grid composition (Q4)', 'H_COMP_DIR': 'Directly projected composed operator vs matched grid composition',
          'H_COMP_C22_2 (descriptive)': 'Rung C22_2 sequential (descriptive)', 'H_INTER': 'Does the intermediate projection destroy the information?'}
    for sc, lab in (('B1', 'B1 concentrated -> distributed'), ('B2', 'B2 distributed -> concentrated (HIGH family)')):
        for k, t in qs.items():
            v = VB.get('H', {}).get(sc, {}).get(k)
            rows += f'<tr><td>B</td><td>{html.escape(lab)}: {html.escape(t)}</td><td class="{cls_of(v)}">{html.escape(str(v))}</td></tr>'
    rows += f'<tr><td>B</td><td>Stage B outcome</td><td class="{cls_of(VB.get("STAGE_B"))}">{html.escape(str(VB.get("STAGE_B")))}</td></tr>'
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
    commit = os.environ.get('CL122_COMMIT', '26b9e57c (Stage A freeze), 4a481985 (Stage B freeze)')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL122 reviewer package</title>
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
<h1>WL122: continuous local transport operator, rapid feasibility</h1>
<p>Worklog: docs/worklogs/122_WORKLOG_CONTINUOUS_LOCAL_TRANSPORT_OPERATOR.md. Protocols: experiments/ecro_cl122/protocol/cl122.json (Stage A,
frozen before Stage A evidence) and cl122_stageB.json (Stage B, frozen after the Stage A result and before Stage B evidence). Branch
ecro_dielectric; code {html.escape(commit)}. Machine: local RTX 5080 16 GB (owner placement). Stage A estimand: first-object irradiance on
the room faces (1 cm disk average) for a glass sphere, a glass lens and an opaque Lambert control; Stage B: two two-event chains on the
glass sphere. Every operator is projected from exact transport on fixed geometry (no training). Nothing is adopted; no successor batch
is authorised.</p>
<div class="box">{box}</div>
<h2>Frozen verdicts (verdicts122.py, verdictsb122.py)</h2>
<table><tr><th>stage</th><th>question</th><th>label</th></tr>{rows}</table>
<h2>How to read the figures</h2>
{shared_html}
<h2 class="newpage figs">Figures</h2>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay in the worktree run root results/cl122/primary (gitignored). manifest.json lists every file of this folder with its
sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8')
    man = {'batch': 'WL122: Continuous Local Transport Operator, Rapid Feasibility',
           'machine': 'local RTX 5080 16 GB (driver 610.88), owner placement; LabServer69 not used (WL121 references copied from its run)',
           'protocol_files': ['experiments/ecro_cl122/protocol/cl122.json', 'experiments/ecro_cl122/protocol/cl122_stageB.json'],
           'code_commit': commit, 'raw_root': 'results/cl122/primary (worktree d01, gitignored)', 'review_copies': out,
           'figures': [{'file': f['file'], 'from': f['from'], 'sha256': sha(E / f['file'])} for f in figs],
           'note': 'Development runs are not evidence. package122.py and post122_relation_fig.py are presentation / post-run descriptive '
                   'only; no decision reads them. figs/fig4_fixture_render_O_V0.png (chain output) is not copied: view V0 sits outside the open front of the room,'
                   ' so the opaque control shows no room light there and every panel is black.'}
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge122_')  # separate profile: with a running Edge the headless call hands off without writing
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()],
                   check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):  # the launcher may return before the PDF is written: wait until its size is stable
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
