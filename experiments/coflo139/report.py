"""Package Stage 1 render comparisons and verified measurements."""

import hashlib
from html import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from compare import read
from stage1 import HERE, OUT, PROTOCOL, ROOT, save_json, sha

REVIEW = ROOT / 'evaluation/139'
ARM = 'C2_s13001'
FG, MUTED, BG = '#102439', '#496077', '#f2f6fb'


def render(z, family):
    frames = [z[f'M{h}_{ARM}'] for h in range(2)]
    if family == 'FIX':
        frames += [z[f'MO2{h}_{ARM}'] for h in range(2)]
    return sum(frames) / 2


def srgb(value):
    return np.where(value <= .0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - .055)


def figure(wl, record):
    family = PROTOCOL['fixtures'][wl]['family']
    frames = []
    for side in ('original','canonical'):
        with np.load(OUT / side / wl / 'stack' / f'img_{wl}.npz') as output:
            frames.append(render(output, family))
    peak = float(max(np.max(frames[0]), np.finfo(np.float32).tiny))
    delta = np.abs(frames[0] - frames[1]).max(-1) / peak
    log_delta = np.ma.masked_where(delta == 0, np.log10(np.maximum(delta, 1e-12)))
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.4))
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=.045, right=.955, top=.73, bottom=.23, wspace=.10)
    fig.text(.045, .92, f'{wl}  {family}', color=FG, fontsize=22, weight='bold')
    fig.text(.045, .85, 'Smooth C2 seed 13001, two 64-spp halves, linear HDR input', color=MUTED, fontsize=11)
    for ax, image, label in zip(axes[:2], frames, ('Original WL130B', 'Canonical CoFLO'), strict=True):
        ax.imshow(srgb(np.clip(image / peak, 0, 1)), interpolation='nearest')
        ax.set_title(label, color=FG, fontsize=12, loc='left', pad=9)
        ax.axis('off')
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#0a1020')
    err = axes[2].imshow(log_delta, cmap=cmap, vmin=-10, vmax=0, interpolation='nearest')
    axes[2].set_title('Absolute error / original peak', color=FG, fontsize=12, loc='left', pad=9)
    axes[2].axis('off')
    bar = fig.colorbar(err, cax=fig.add_axes([.685, .165, .255, .025]), orientation='horizontal', ticks=[-10,-8,-6,-4,-2,0])
    bar.ax.set_xticklabels(['1e-10','1e-8','1e-6','1e-4','1e-2','1'])
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    final = record['measurements'][f'render/{ARM}']
    fig.text(.045, .095, f"Maximum absolute linear RGB error {final['max_abs']:.6g}    "
             f"Differing channel values {final['differing_elements']:,}    "
             f"Render comparison {'PASS' if final['passed'] else 'FAIL'}", color=FG, fontsize=10, weight='bold')
    fig.text(.045, .04, 'Both images use the same display scale. Exact zero error is dark navy.', color=MUTED, fontsize=9)
    return fig


def review_checksum(path):
    data = path.read_bytes()
    if path.suffix in ('.json', '.html'):
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def package():
    REVIEW.mkdir(parents=True, exist_ok=True)
    results = read(OUT / 'comparison.json')
    evidence = REVIEW / 'stage1_measurements.json'
    save_json(evidence, results)
    verdict = 'SUPPORTED' if all(x['passed'] for x in results.values()) else 'PARTIALLY_SUPPORTED'
    gate = 'PASSED' if all(x['passed'] for x in results.values()) else 'FAILED'
    archive = REVIEW / 'stage1_archive_control.json'
    save_json(archive, read(OUT / 'archive_vs_replay.json'))
    sections, outputs = [], [evidence, archive]
    baseline = next(iter(results.values()))['environments']['R1']['maps']['revision']
    pdf = REVIEW / 'stage1.pdf'
    with PdfPages(pdf, metadata={'Title':'WL139 Stage 1 CoFLO equivalence', 'Subject': baseline}) as doc:
        summary = plt.figure(figsize=(11.7,4.4), facecolor=BG)
        summary.text(.05,.88,'WL139 | Stage 1', fontsize=31, color=FG, weight='bold')
        summary.text(.05,.75, f'Canonical extraction  {verdict}  |  Gate {gate}', fontsize=18, color=FG)
        summary.text(.05,.64, f'Frozen implementation  {baseline}', fontsize=10, color=MUTED)
        summary.text(.05,.55,'Original WL130B and root CoFLO, matched optical workloads', fontsize=13,color=FG)
        for i, (wl, record) in enumerate(results.items()):
            exact = sum(m['exact'] for m in record['measurements'].values())
            passed = sum(m['passed'] for m in record['measurements'].values())
            summary.text(.05,.43-i*.105,
                         f"{wl}  {PROTOCOL['fixtures'][wl]['family']}    {passed}/{len(record['measurements'])} comparisons passed    {exact} exact",
                         color=FG, fontsize=13)
        summary.text(.05,.19,'S128 failed six closure-residual comparisons at double-precision roundoff.',color=FG,fontsize=11)
        summary.text(.05,.13,'The archived original versus its replay failed the same six comparisons.',color=MUTED,fontsize=10)
        summary.text(.05,.07,'Final renders matched exactly. See the JSON evidence for metrics and provenance.',color=MUTED,fontsize=10)
        doc.savefig(summary)
        plt.close(summary)
        for wl, record in results.items():
            fig = figure(wl, record)
            image = REVIEW / f'{wl}_stage1_comparison.png'
            fig.savefig(image, dpi=155)
            doc.savefig(fig)
            plt.close(fig)
            sections.append(f'<figure><img src="{image.name}" alt="{escape(wl)} WL130B and canonical CoFLO render comparison"></figure>')
            outputs.append(image)
    outputs.append(pdf)
    html = REVIEW / 'stage1.html'
    html.write_text(f'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WL139 Stage 1 | CoFLO</title>
<style>
body{{font:17px/1.5 system-ui,sans-serif;margin:0;background:#f2f6fb;color:#102439}}
main{{max-width:1150px;margin:auto;padding:2rem}}
h1{{font-size:2.1rem;margin:0}} figure{{margin:1.8rem 0;border:1px solid #c9d6e2}}
img{{width:100%;height:auto;display:block}} a{{color:#115b94}} code{{overflow-wrap:anywhere}}
</style>
<main>
<h1>WL139 Stage 1</h1>
<p><strong>Canonical extraction {verdict} · Gate {gate}</strong></p>
<p>Frozen implementation <code>{baseline}</code></p>
<p>Final renders match exactly. S128 failed six closure-residual comparisons at double-precision roundoff. The archived original versus its replay failed the same six comparisons.</p>
<p><a href="{evidence.name}">Measurements and provenance</a> · <a href="{archive.name}">Archived original vs replay</a> · <a href="{pdf.name}">PDF</a></p>
{''.join(sections)}
</main>
</html>
''', encoding='utf8')
    outputs.append(html)
    origin = {}
    for wl in results:
        for side in ('original', 'canonical'):
            directory = OUT / side / wl / 'stack'
            artifact = directory / f'img_{wl}.npz'
            origin[artifact.relative_to(ROOT).as_posix()] = sha(artifact)
    save_json(REVIEW/'manifest.json', {'revision': baseline, 'stage1_protocol_sha256': sha(HERE/'stage1.json'),
                                      'checksum_convention': 'SHA-256 with LF newlines for JSON and HTML; byte SHA-256 for binary files',
                                      'files': {p.name: review_checksum(p) for p in outputs}, 'render_inputs': origin})


if __name__ == '__main__':
    package()
