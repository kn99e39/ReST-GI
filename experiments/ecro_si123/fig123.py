"""WL123 Stage A figures (presentation only; not a decision input). python fig123.py ROOT OUTDIR
  stageA_attribution.png        per gated ROI: HIGH relative error of the factorial arms (output x input encoding), +- 2 SE
  stageA_attribution_image.png  the same on the complete image
  render_<wl>_<view>.png        matched-exposure HIGH images of one held-out light (the first planned workload whose ROI has the most
                                pixels; named in the title) for the arms pt.X (reference), ec.X, pt.c1, ec.c1, ec.c16, and their
                                absolute residuals against pt.X on the one WL123 scale (env WL123_RES_SCALE); mean of the two camera seeds"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import os
RS_ALL = float(os.environ.get('WL123_RES_SCALE', '0')) or None
RS_SEEN = {}

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze123 as A  # noqa: E402

ARMS = [('e_out', 'exact input,\nECRO output'), ('e_in_c1', 'ECRO input (c1),\nexact output'), ('e_in_c16', 'angular x16 input (c16),\nexact output'),
        ('e_comb_c1', 'ECRO input (c1),\nECRO output'), ('e_comb_s1', 'spatial x16 input (s1),\nECRO output'),
        ('e_comb_c16', 'angular x16 input (c16),\nECRO output'), ('e_comb_s16', 'both x256 input (s16),\nECRO output')]
COL = {'e_out': '#4a6fa5', 'e_in_c1': '#c0504d', 'e_in_c16': '#e39a98', 'e_comb_c1': '#6b6b6b', 'e_comb_s1': '#9b9b9b',
       'e_comb_c16': '#2e8b57', 'e_comb_s16': '#8fbc8f'}
TITLE = {'S_ZC:floor_caustic': 'glass sphere, floor caustic (caustic zoom)', 'S_V0:receiver_minus_caustic': 'glass sphere, receivers minus caustic (V0)',
         'L_VTLL:through_focal': 'lens, focal spot seen through the lens', 'L_V0:receiver': 'lens, receivers (V0)'}


def attribution(res, est, fn):
    keys = [f'{f}_{v}:{r}' for f, v, r in A.GATED]
    fig, axs = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.6), sharey=False)
    for ax, k in zip(axs, keys):
        b = res['rois'].get(k)
        ax.set_title(TITLE.get(k, k) + (f"\n({b['n_parts']} lights)" if b else '\n(missing)'), fontsize=9)
        if not b:
            continue
        e = b[est]
        for j, (a, lab) in enumerate(ARMS):
            r = e.get(a)
            if not r or r.get('eps') is None:
                continue
            ax.bar(j, r['eps'], color=COL[a], width=0.7, label=lab.replace('\n', ' '))
            if r.get('se') is not None:
                ax.errorbar(j, r['eps'], yerr=2 * r['se'], color='k', lw=1, capsize=2)
        ax.set_xticks([]); ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
        ax.axhline(0.05, color='#aa3333', lw=0.8, ls='--')
        ax.set_ylabel('relative L2 error (debiased)' if ax is axs[0] else '')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"WL123 Stage A: {'HIGH' if est == 'high' else 'complete-image'} error by output x input arm "
                 f"(reference: exact output, exact input; dashed: tol 0.05; bars +- 2 SE)", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 0.94)); fig.savefig(fn, dpi=130); plt.close(fig)


def tone(x, s):
    return np.clip(x / s, 0, 1) ** (1 / 2.2)          # linear exposure: white = the 99th-percentile reference radiance in the ROI


def render(root, plan, fam, view, roi, fn):
    best = None
    for wl in plan['families'][fam]:
        if view not in plan['workloads'].get(wl, []):
            continue
        V = A.load(root, wl, view)
        if V is None:
            continue
        n = int(V['rois'].get(roi, np.zeros(1)).sum())
        if best is None or n > best[0]:
            best = (n, wl, V)
    if best is None:
        return None
    n, wl, V = best
    m = V['rois'][roi]
    arms = [('pt', 'X', 'reference: exact output, exact input'), ('ec', 'X', 'ECRO output, exact input'), ('pt', 'c1', 'exact output, ECRO input c1'),
            ('ec', 'c1', 'ECRO output, ECRO input c1'), ('ec', 'c16', 'ECRO output, angular x16 input c16')]
    ims = [np.mean([A.comb(V, k, 'i', 'high', o, i)[0] for k in (0, 1)], 0) for o, i, _ in arms]
    ref = ims[0]
    s = float(np.percentile(ref.sum(-1)[m] / 3, 99)) or 1.0
    res = [np.abs(x - ref).sum(-1) / 3 for x in ims[1:]]
    rs = float(np.percentile(np.concatenate([r[m] for r in res]), 99)) or 1.0
    RS_SEEN[fn.name] = rs
    M = RS_ALL or rs
    fig, axs = plt.subplots(2, len(arms), figsize=(3.2 * len(arms), 6.8))
    for j, (x, (o, i, lab)) in enumerate(zip(ims, arms)):
        axs[0, j].imshow(tone(x, s)); axs[0, j].set_title(lab, fontsize=8); axs[0, j].axis('off')
        axs[0, j].contour(m, levels=[0.5], colors='y', linewidths=0.5)
        if j == 0:
            axs[1, 0].axis('off')
            axs[1, 0].text(0.5, 0.5, 'absolute residual |arm - reference|\n(mean over RGB, scene radiance units)\n'
                          f'one scale for every WL123 render figure: [0, {M:.3g}],\nsquare-root display; values above clip\n'
                          f'(this figure: 99th percentile in the ROI = {rs:.3g})', ha='center', va='center', fontsize=8)
            continue
        last = axs[1, j].imshow(res[j - 1], cmap='magma', norm=PowerNorm(0.5, vmin=0, vmax=M)); axs[1, j].axis('off')
    fig.suptitle(f'WL123 Stage A, held-out workload {wl}, view {view}: HIGH (camera events >= 3) of each arm, one exposure '
                 f'(99th-percentile reference radiance in the ROI {roi}, outlined) ; mean of the two camera seeds', fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.95, 0.95))
    cb = fig.colorbar(last, ax=list(axs[1, 1:]), fraction=0.012, pad=0.01, label='absolute residual (radiance)')
    cb.set_ticks([t for t in (0, 0.02, 0.1, 0.25, 0.5, 1, 2) if t <= M])
    fig.savefig(fn, dpi=120); plt.close(fig)
    return wl


if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((root / 'A' / 'stageA.json').read_text())
    plan = res['plan']
    attribution(res, 'high', out / 'stageA_attribution.png')
    attribution(res, 'img', out / 'stageA_attribution_image.png')
    used = {}
    for fam, view, roi in A.GATED:
        used[f'{fam}_{view}'] = render(root, plan, fam, view, roi, out / f'render_{fam}_{view}.png')
    (out / 'fig_index.json').write_text(json.dumps({'workloads': used, 'residual_p99_in_roi': RS_SEEN, 'residual_scale_all': RS_ALL}, indent=1))
    print('figures', used)
