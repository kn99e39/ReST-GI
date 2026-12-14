"""WL130B reviewer package: evaluation/130B/ (figures, index.html, manifest.json; the PDF is printed from the HTML by the chain).
  python package130b.py

Frames: linear radiance of the matched estimand (and of the historical HIGH for context), one exposure per workload (white = 99th
percentile of the R0 matched luminance inside the loss ROI), display gamma 2.2 only; nothing is denoised, filtered or tone-mapped
otherwise (RAW estimator output: the mean of the arm's two realisations). Error maps: |mean(X) - mean(R0)| luminance on ONE absolute
log scale for every workload: M = 99.9th percentile of the R0 matched luminance inside the loss ROIs of every displayed workload
(floor M x 1e-3); the error maps contain the realisations' noise (the metric removes it, the maps do not).
"""
import html, json, math, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common130b as CM  # noqa: E402
import analyze130b as AN  # noqa: E402

EV = CM.REPO / 'evaluation' / ('130B' if not CM.DEV_MODE else '130B_dev')
LUM = np.array([0.2126, 0.7152, 0.0722])
ARMS = ['R0', 'R1', 'R2', 'R3', 'R4a', 'R4b']
LABEL = {'R0': 'R0 exact reference', 'R1': 'R1 historical native scalar', 'R2': 'R2 historical fine oracle', 'R3': 'R3 current, physical response',
         'R4a': 'R4 current, learned s13001', 'R4b': 'R4 current, learned s13002', 'B0': 'B0 oracle maps (diag.)'}
COL = {'R1': '#257de0', 'R2': '#f47230', 'R3': '#00b894', 'R4a': '#f2a600', 'R4b': '#ee7fac', 'B0': '#008a17', 'R0': '#3b3b3b'}
FIGS = []


def tone(x, white):
    return np.clip(np.clip(x / white, 0, None) ** (1 / 2.2), 0, 1)


def save(fig, name, title, caption):
    fn = EV / f'{name}.png'
    fig.savefig(fn, dpi=110, bbox_inches='tight'); plt.close(fig)
    FIGS.append((fn.name, title, caption))


def crop_box(m, pad=6):
    ys, xs = np.nonzero(m)
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, m.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, m.shape[1])


def workload_fig(wl, scene, V, S_, Q, M):
    m = AN.roi_of(V, scene)
    img = {a: sum(AN.arm_imgs(V, S_, 'match', a)) / 2 for a in ARMS}
    hi = (AN.himg(V, 'high', 'ref', 0) + AN.himg(V, 'high', 'ref', 1)) / 2
    white = float(np.percentile((img['R0'] @ LUM)[m], 99))
    y0, y1, x0, x1 = crop_box(m)
    cols = ['Q', 'HIGH'] + ARMS
    ar = max((y1 - y0) / (x1 - x0), 0.12)
    fig, ax = plt.subplots(3, len(cols), figsize=(2.05 * len(cols), 2.05 * (1 + 2 * ar) + 0.9),
                           gridspec_kw={'height_ratios': [1, ar, ar], 'hspace': 0.25, 'wspace': 0.06})
    fig.subplots_adjust(left=0.03, right=0.9, top=0.9, bottom=0.04)
    for j, c in enumerate(cols):
        if c == 'Q':
            ax[0, j].imshow(tone(Q, float(np.percentile((Q @ LUM)[m], 99)))); ax[0, j].set_title('Mitsuba path (context;\nown exposure)', fontsize=7)
            ax[0, j].contour(m, levels=[0.5], colors='w', linewidths=0.5)
            ax[1, j].axis('off'); ax[2, j].axis('off'); ax[0, j].axis('off')
            continue
        x = hi if c == 'HIGH' else img[c]
        ax[0, j].imshow(tone(x, white)); ax[0, j].set_title('R0 historical HIGH\n(all families)' if c == 'HIGH' else LABEL[c].replace(', ', ',\n'), fontsize=7)
        ax[1, j].imshow(tone(x[y0:y1, x0:x1], white)); ax[1, j].contour(m[y0:y1, x0:x1], levels=[0.5], colors='w', linewidths=0.4)
        if c in ('HIGH', 'R0'):
            ax[2, j].axis('off')
        else:
            e = np.abs((x - img['R0']) @ LUM)[y0:y1, x0:x1]
            im = ax[2, j].imshow(np.maximum(e, M * 1e-3), norm=LogNorm(M * 1e-3, M), cmap='inferno', interpolation='nearest')
        for r in range(3):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
    p2 = ax[2, -1].get_position()
    cax = fig.add_axes([0.915, p2.y0, 0.008, max(p2.height, 0.12)])
    cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6)
    cb.set_label(f'|X - R0| luminance\nlog, M = {M:.3g}', fontsize=7)
    est = 'class-2 BOUNCE1 (light -> one room vertex -> sphere -> floor)' if scene == 'sphere' else 'class-1 FIX through the lens (light -> lens -> floor, seen through the lens)'
    save(fig, f'{wl}_{CM.workloads()[wl]}_matched_images', f'{wl} ({CM.workloads()[wl]}): matched estimand, every arm',
         f'Matched estimand: {est}; loss ROI {CM.LOSS_ROI[scene]} outlined. One exposure for every panel of this workload (white {white:.3g} = '
         f'99th percentile of the R0 matched luminance inside the ROI), linear radiance, display gamma 2.2; rows: full frame, loss-ROI crop, ROI-crop error. The R0 historical HIGH '
         f'panel (second column) holds every class-1 + class-2 HIGH family at the same exposure. Row 3: per-pixel |X - R0| on the common '
         f'log scale M = {M:.3g} (realisation noise included). Mitsuba panel: independent path-traced full frame for orientation only.')


def eps_chart(an):
    fig, axs = plt.subplots(1, len(an['scenes']), figsize=(5.2 * len(an['scenes']), 3.4), squeeze=False)
    for ax, (scene, sc) in zip(axs[0], an['scenes'].items()):
        arms = ['R1', 'R2', 'R3', 'R4a', 'R4b', 'B0']
        e = [sc['match'][a]['eps'] for a in arms]; s = [sc['match'][a]['se'] for a in arms]
        ax.bar(range(len(arms)), e, yerr=[1.96 * x for x in s], color=[COL[a] for a in arms], width=0.6, capsize=3)
        ax.axhline(AN.TOL, color='#9c9c9c', lw=1, ls='--'); ax.text(len(arms) - 0.5, AN.TOL, ' tol 0.05', va='bottom', ha='right', fontsize=7, color='#5f5f5f')
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([LABEL[a].split(' ')[0] + ('\n' + LABEL[a].split(', ')[-1] if ',' in LABEL[a] else '') for a in arms], fontsize=7)
        for i, v in enumerate(e):
            ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
        ax.set_ylabel('debiased relative L2 vs R0 (matched)'); ax.set_title(f'{scene}: {sc["roi"]}', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'matched_error_by_arm', 'Matched-estimand error of every arm (primary estimator)',
         'Historical debiased relative L2 against R0 on the matched estimand, pooled over the scene\'s two workloads, masked-pixel block '
         'bootstrap for every arm (bars: 95 % interval). Dashed: the historical adequacy tolerance 0.05.')


def radial_chart(an):
    wls = [(s, w) for s, sc in an['scenes'].items() for w in sc['workloads']]
    fig, axs = plt.subplots(1, len(wls), figsize=(3.6 * len(wls), 3.0), squeeze=False)
    for ax, (scene, wl) in zip(axs[0], wls):
        fp = an['scenes'][scene]['footprint'][wl]
        r = 100 * (np.asarray(fp['radial_edges_m'][:-1]) + 0.01)
        for a in ['R0', 'R1', 'R2', 'R3', 'R4a', 'R4b']:
            ax.plot(r, fp['arms'][a]['radial_energy'], color=COL[a], lw=2 if a == 'R0' else 1.2, label=a)
        ax.set_xlabel('distance from the R0 centroid (cm)'); ax.set_title(wl, fontsize=9); ax.spines[['top', 'right']].set_visible(False)
    axs[0, 0].set_ylabel('ROI radiance per 2 cm ring (sum)'); axs[0, -1].legend(fontsize=7, frameon=False)
    save(fig, 'radial_profiles', 'Footprint radial profiles (matched estimand)',
         'Sum of the matched-estimand radiance (RGB summed, mean of the two realisations) of the loss-ROI pixels per 2 cm ring about the R0 '
         'centroid on the floor (sphere: the pixel\'s first-hit floor point; lens: the mesh\'s through-lens landing point).')


def f3(x, nd=3):
    if x is None:
        return '-'
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return 'nan'
    return f'{x:.{nd}g}' if isinstance(x, float) and (abs(x) >= 1e3 or (abs(x) < 1e-3 and x != 0)) else (f'{x:.{nd}f}' if isinstance(x, float) else html.escape(str(x)))


def table(head, rows):
    h = ''.join(f'<th>{html.escape(str(c))}</th>' for c in head)
    b = ''.join('<tr>' + ''.join(f'<td>{c if isinstance(c, str) and c.startswith("<") else f3(c)}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table><tr>{h}</tr>{b}</table>'


def main():
    if EV.exists():
        shutil.rmtree(EV)
    EV.mkdir(parents=True)
    an = json.loads((CM.OUT / 'analysis' / 'analysis130b.json').read_text())
    data = {}
    lum_all = []
    for scene, wls in CM.scenes().items():
        for wl in wls:
            V = AN.load_probe(wl); S_, extra, Gm = AN.load_stack(wl)
            Q = np.load(CM.OUT / 'probe' / f'q_{wl}.npz')['Q'].astype(np.float64)
            data[wl] = (scene, V, S_, Q)
            r0 = sum(AN.arm_imgs(V, S_, 'match', 'R0')) / 2
            lum_all.append((r0 @ LUM)[AN.roi_of(V, scene)])
    M = float(np.percentile(np.concatenate(lum_all), 99.9))
    for wl, (scene, V, S_, Q) in data.items():
        workload_fig(wl, scene, V, S_, Q, M)
    eps_chart(an); radial_chart(an)
    V_ = an['verdicts']
    parts = ['<h2>Verdicts</h2>', table(['item', 'verdict'], [[k, V_[k]] for k in ('V1', 'V2', 'V3', 'V4', 'V5')])]
    rows = []
    for scene, sc in an['scenes'].items():
        for a in ['R1', 'R2', 'R3', 'R4a', 'R4b', 'B0']:
            r = sc['match'][a]; lb = sc['l1_bias_wl130a_style'][a]
            rows.append([scene, LABEL[a], r['eps'], r['se'], r['verdict'], r.get('n_eff'), lb['bias'], lb['noise']])
    parts += ['<h2>Matched estimand: every arm against R0</h2>',
              table(['scene', 'arm', 'eps (debiased rel. L2)', 'SE', 'three-state', 'n_eff', 'WL130A-style L1 bias (different estimand)', 'L1 noise'], rows)]
    rows = []
    for scene, sc in an['scenes'].items():
        for k, d in sc['diffs'].items():
            if d:
                rows.append([scene, k, d['delta'], d['se'], f'[{d["ci95"][0]:.3f}, {d["ci95"][1]:.3f}]', d['meaningful'], d['no_meaningful']])
    parts += ['<h2>Differences (meaningful improvement rule)</h2>', table(['scene', 'difference', 'delta', 'SE', '95 % CI', 'meaningful', 'no meaningful'], rows)]
    rows = []
    for scene, sc in an['scenes'].items():
        for k, r in sc['hist'].items():
            if r:
                rows.append([scene, k, r['eps'], r['se'], r['verdict'], r.get('se_kind'), r.get('energy_ratio')])
        for wl, rr in sc['hist_per_wl'].items():
            old = (an['wl123a_preserved'].get(wl) or {})
            for a in ('R1', 'R2'):
                n = rr.get(f'high:{a}'); o = old.get(a)
                rows.append([scene, f'{wl} high:{a} (new / WL123A)', n['eps'] if n else None, n['se'] if n else None,
                             f'{o["eps"]:.4f} +- {o["se"]:.4f}' if o else '-', '-', '-'])
    parts += ['<h2>Historical estimand and estimator (V1)</h2>', table(['scene', 'row', 'eps', 'SE', 'verdict / WL123A', 'SE kind', 'energy ratio'], rows)]
    rows = []
    for scene, sc in an['scenes'].items():
        rows.append([scene, sc['coverage'], sc['contract']['eps'], sc['contract']['energy_ratio'], sc['contract']['ok'], sc['complement']['max_rel'],
                     sc['b0_alignment']['energy_ratio_B0_over_R0'], sc['geometry'].get('p50_mm'), sc['geometry'].get('p95_mm'),
                     sc['geometry']['only_one_frac'], ', '.join(k for k, v in sc['stops'].items() if v) or 'none'])
    parts += ['<h2>Checks and stop conditions</h2>', table(['scene', 'matched coverage of the class HIGH', 'contract eps', 'contract energy', 'contract ok',
                                                            'complement max rel', 'B0 / R0 energy', 'geometry p50 mm', 'geometry p95 mm', 'only-one frac', 'stops'], rows)]
    rows = []
    for scene, sc in an['scenes'].items():
        for wl, fp in sc['footprint'].items():
            for a in ['R1', 'R2', 'R3', 'R4a', 'R4b', 'B0']:
                f = fp['arms'][a]
                rows.append([wl, LABEL[a], f['energy_ratio'], f['centroid_shift_mm'], f['r50_ratio'], f['peak_ratio'], f['shape_corr_blocks']])
    parts += ['<h2>Footprint (matched estimand, mean of the two realisations)</h2>',
              table(['workload', 'arm', 'energy / R0', 'centroid shift (mm)', 'r50 / R0', 'peak block / R0', 'block shape corr. with R0'], rows)]
    rows = []
    for scene, sc in an['scenes'].items():
        for a, r in sc['learned_vs_physical'].items():
            rows.append([scene, f'{a} vs R3', r['eps'], r['se'], r['verdict']])
    parts += ['<h2>Learned vs physical response (R3 as reference)</h2>', table(['scene', 'pair', 'eps', 'SE', 'three-state'], rows)]
    res = json.loads((CM.OUT / 'analysis' / 'resources.json').read_text()) if (CM.OUT / 'analysis' / 'resources.json').exists() else {}
    if res:
        parts += ['<h2>Runtime and memory (descriptive)</h2>', table(['item', 'value'], [[k, v] for k, v in res.items()])]
    figs = ''.join(f'<div class="fig"><h3>{html.escape(t)}</h3><img src="{f}"><p class="cap">{html.escape(c)}</p></div>' for f, t, c in FIGS)
    conv = html.escape('Frames: ' + __doc__.split('Frames: ')[1].strip())
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL130B Historical Transport Information Loss Regression</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;font-size:11px;margin:18px;color:#1c1c1c}} table{{border-collapse:collapse;margin:6px 0 14px}}
td,th{{border:1px solid #ccc;padding:2px 5px;font-size:10px}} th{{background:#f3f3f3}} .fig{{page-break-inside:avoid;break-inside:avoid;page-break-before:always;margin:8px 0}}
.fig img{{max-width:100%}} .cap{{font-size:10px;color:#3b3b3b}} h2{{font-size:14px;margin-top:16px}} h3{{font-size:12px}}</style></head><body>
<h1>WL130B: Historical Transport Information Loss Regression</h1>
<p>Frozen WL130 / WL130A optical transport mechanisms re-evaluated on the historical WL123A loss ROIs (sphere floor caustic, lens through-focal).
Workloads: {html.escape(json.dumps(CM.scenes()))}. Protocol: experiments/ecro_hist130b/protocol/protocol130b.json.</p>
<ul><li>{conv}</li></ul>
{''.join(parts)}<h2>Figures</h2>{figs}</body></html>"""
    (EV / 'index.html').write_text(doc, encoding='utf8')
    man = {'figures': [{'file': f, 'title': t, 'sha256': CM.sha_file(EV / f)} for f, t, c in FIGS],
           'error_map_scale_M': M, 'error_map_scale_rule': '99.9th percentile of the R0 matched luminance inside the loss ROIs of every displayed workload',
           'frame_exposure_rule': 'per workload: white = 99th percentile of the R0 matched luminance inside the loss ROI; linear, display gamma 2.2',
           'sources': {'analysis': str((CM.OUT / 'analysis' / 'analysis130b.json').relative_to(CM.REPO)),
                       'analysis_sha256': CM.sha_file(CM.OUT / 'analysis' / 'analysis130b.json')}, 'env': CM.env()}
    CM.jd(man, EV / 'manifest.json')
    shutil.copy2(CM.OUT / 'analysis' / 'analysis130b.json', EV / 'analysis130b.json')
    if CM.PROTOCOL.exists():
        shutil.copy2(CM.PROTOCOL, EV / 'protocol130b.json')


if __name__ == '__main__':
    main()
