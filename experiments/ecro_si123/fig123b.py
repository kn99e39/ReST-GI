"""WL123 Stage B figures (presentation only; not a decision input). python fig123b.py ROOT OUTDIR
  stageB_arms_high.png    per gated ROI: HIGH relative error of the Stage B arms (output chain x input), +- 2 SE, tolerance line
  stageB_arms_image.png   the same on the complete image
  stageB_first_object.png first-object (direct-light outgoing table of the object) error per input, sphere / lens, light-bootstrap CI
  renderB_<fam>_<view>.png matched-exposure HIGH images of one held-out light (largest ROI; named in the title) for P.X (reference),
                          A.c1, E.X, E.c1, E.cd16, F.pd16, and their absolute residuals against P.X on the one WL123 scale (env WL123_RES_SCALE); mean of the two seeds"""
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
import analyze123b as AB  # noqa: E402

ARMS = [('e_A_X', 'Stage A output, exact input', '#9db7d5'), ('e_A_c1', 'Stage A output, ECRO input c1', '#c9c9c9'),
        ('e_E_X', 'ECRO output chain, exact input', '#4a6fa5'), ('e_E_c1', 'ECRO chain, ECRO input c1 (B)', '#6b6b6b'),
        ('e_E_cd16', 'ECRO chain, candidate cd16 (C, ideal)', '#2e8b57'), ('e_E_c16', 'ECRO chain, angular x16 c16 (O)', '#8fbc8f'),
        ('e_E_p1', 'ECRO chain, practical c1', '#a0a0a0'), ('e_E_pd16', 'ECRO chain, practical cd16', '#57b38a'),
        ('e_F_p1', 'fitted EXC, practical c1', '#c0504d'), ('e_F_pd16', 'fitted EXC, practical cd16', '#e39a98')]
TITLE = {'S_ZC:floor_caustic': 'glass sphere, floor caustic (caustic zoom)', 'S_V0:receiver_minus_caustic': 'glass sphere, receivers minus caustic (V0)',
         'L_VTLL:through_focal': 'lens, focal spot seen through the lens', 'L_V0:receiver': 'lens, receivers (V0)'}


def arms(res, est, fn):
    keys = [f'{f}_{v}:{r}' for f, v, r in AB.GATED]
    fig, axs = plt.subplots(1, len(keys), figsize=(4.4 * len(keys), 4.8))
    for ax, k in zip(axs, keys):
        b = res['rois'].get(k)
        ax.set_title(TITLE.get(k, k) + (f"\n({b['n_parts']} lights)" if b else '\n(missing)'), fontsize=9)
        ax.set_xticks([]); ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
        ax.axhline(0.05, color='#aa3333', lw=0.8, ls='--')
        if not b:
            continue
        e = b[est]
        for j, (a, lab, col) in enumerate(ARMS):
            r = e.get(a)
            if not r or r.get('eps') is None:
                continue
            ax.bar(j, r['eps'], color=col, width=0.72, label=lab, edgecolor='white', linewidth=1)
            if r.get('se') is not None:
                ax.errorbar(j, r['eps'], yerr=2 * r['se'], color='k', lw=1, capsize=2)
        ax.set_ylabel('relative L2 error (debiased)' if ax is axs[0] else '')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"WL123 Stage B: {'HIGH' if est == 'high' else 'complete-image'} error per output chain x input "
                 f"(reference: exact output, exact input; dashed: tol 0.05; bars +- 2 SE)", fontsize=10)
    fig.tight_layout(rect=(0, 0.13, 1, 0.93)); fig.savefig(fn, dpi=130); plt.close(fig)


def first(res, fn):
    fo = res.get('first_object') or {}
    lab = {'c1': 'ECRO input c1 (oracle)', 'd16': 'candidate G_S x16 (oracle)', 'p1': 'ECRO input c1 (practical)', 'pd16': 'candidate (practical)'}
    col = {'c1': '#6b6b6b', 'd16': '#2e8b57', 'p1': '#a0a0a0', 'pd16': '#57b38a'}
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (fam, name) in zip(axs, (('S', 'glass sphere'), ('L', 'lens'))):
        d = fo.get(fam)
        ax.set_title(f'{name} ({d["c1"]["n_lights"]} held-out lights)' if d else f'{name} (missing)', fontsize=9)
        ax.set_xticks([]); ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
        ax.axhline(0.10, color='#aa3333', lw=0.8, ls='--')
        if not d:
            continue
        for j, nm in enumerate(('c1', 'd16', 'p1', 'pd16')):
            r = d[nm]
            ax.bar(j, r['pooled'], color=col[nm], width=0.72, label=lab[nm], edgecolor='white', linewidth=1)
            ax.errorbar(j, r['pooled'], yerr=[[r['pooled'] - r['ci95'][0]], [r['ci95'][1] - r['pooled']]], color='k', lw=1, capsize=2)
        ax.set_ylabel('first-object relative L2 error (debiased)' if ax is axs[0] else '')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.suptitle('WL123 Stage B: first-object error of the object\'s direct-light outgoing table (ECRO slots; EXC realisations A / B)\n'
                 'dashed: WL119B bin tolerance 0.10; bars: light-bootstrap 95 % CI', fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.92)); fig.savefig(fn, dpi=130); plt.close(fig)


def tone(x, s):
    return np.clip(x / s, 0, 1) ** (1 / 2.2)          # linear exposure: white = the 99th-percentile reference radiance in the ROI


def render(root, plan, fam, view, roi, fn):
    best = None
    for wl in plan['families'][fam]:
        if view not in plan['workloads'].get(wl, []):
            continue
        V = AB.load(root, wl, view)
        if V is None:
            continue
        n = int(V['rois'].get(roi, np.zeros(1)).sum())
        if best is None or n > best[0]:
            best = (n, wl, V)
    if best is None:
        return None
    n, wl, V = best
    m = V['rois'][roi]
    arms_ = [('P', 'X', 'reference: exact output, exact input'), ('A', 'c1', 'Stage A output, ECRO input c1'),
             ('E', 'X', 'ECRO output chain, exact input'), ('E', 'c1', 'ECRO chain, ECRO input c1'),
             ('E', 'cd16', 'ECRO chain, candidate cd16'), ('F', 'pd16', 'fitted EXC, practical cd16')]
    ims = [np.mean([AB.comb(V, k, 'i', 'high', o, i)[0] for k in (0, 1)], 0) for o, i, _ in arms_]
    ref = ims[0]
    s = float(np.percentile(ref.sum(-1)[m] / 3, 99)) or 1.0
    rr = [np.abs(x - ref).sum(-1) / 3 for x in ims[1:]]
    rs = float(np.percentile(np.concatenate([r[m] for r in rr]), 99)) or 1.0
    RS_SEEN[fn.name] = rs
    M = RS_ALL or rs
    fig, axs = plt.subplots(2, len(arms_), figsize=(3.1 * len(arms_), 6.6))
    for j, (x, (o, i, lab)) in enumerate(zip(ims, arms_)):
        axs[0, j].imshow(tone(x, s)); axs[0, j].set_title(lab, fontsize=8); axs[0, j].axis('off')
        axs[0, j].contour(m, levels=[0.5], colors='y', linewidths=0.5)
        if j == 0:
            axs[1, 0].axis('off')
            axs[1, 0].axis('off')
            axs[1, 0].text(0.5, 0.5, 'absolute residual |arm - reference|\n(mean over RGB, scene radiance units)\n'
                          f'one scale for every WL123 render figure: [0, {M:.3g}],\nsquare-root display; values above clip\n'
                          f'(this figure: 99th percentile in the ROI = {rs:.3g})', ha='center', va='center', fontsize=8)
            continue
        last = axs[1, j].imshow(rr[j - 1], cmap='magma', norm=PowerNorm(0.5, vmin=0, vmax=M)); axs[1, j].axis('off')
    fig.suptitle(f'WL123 Stage B, held-out workload {wl}, view {view}: HIGH (camera events >= 3) of each arm at one exposure '
                 f'(99th-percentile reference radiance in the ROI {roi}, outlined); mean of the two camera seeds', fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.95, 0.95))
    cb = fig.colorbar(last, ax=list(axs[1, 1:]), fraction=0.012, pad=0.01, label='absolute residual (radiance)')
    cb.set_ticks([t for t in (0, 0.02, 0.1, 0.25, 0.5, 1, 2) if t <= M])
    fig.savefig(fn, dpi=120); plt.close(fig)
    return wl


if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((root / 'B' / 'stageB.json').read_text())
    plan = res['plan']
    arms(res, 'high', out / 'stageB_arms_high.png')
    arms(res, 'img', out / 'stageB_arms_image.png')
    first(res, out / 'stageB_first_object.png')
    used = {}
    for fam, view, roi in AB.GATED:
        used[f'{fam}_{view}'] = render(root, plan, fam, view, roi, out / f'renderB_{fam}_{view}.png')
    (out / 'figB_index.json').write_text(json.dumps({'workloads': used, 'residual_p99_in_roi': RS_SEEN, 'residual_scale_all': RS_ALL}, indent=1))
    print('figures', used)
