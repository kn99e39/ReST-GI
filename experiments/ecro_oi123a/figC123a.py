"""WL123A Stage C figures (presentation only; not a decision input). python figC123a.py ROOT OUTDIR
  stageC_HIGH_error_by_arm_bars.png            per gated ROI (+ the descriptive sphere receiver ROI): HIGH relative error of the Stage C
                                               arms, +- 2 SE, tolerance line
  stageC_complete_image_error_by_arm_bars.png  the same on the complete image
  stageC_nonnegativity_excess_by_part.png      per dielectric family and part: negative integral fraction of L_F, its permuted floor,
                                               and the rule threshold
  stageC_<scene>_HIGH_render_reference_vs_arms_and_residual.png
                                               matched-exposure HIGH images of one held-out light (largest ROI; named in the title) for the
                                               exact output (reference), the ECRO output chain, the first-order term (candidate F), the
                                               Stage B selective refinement and the uniform fine tiers on the same reads, and their absolute
                                               residuals on one scale (env WL123A_RES_SCALE); mean of the two camera seeds"""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyzeC123a as AB  # noqa: E402

RS_ALL = float(os.environ.get('WL123A_RES_SCALE', '0')) or None
RS_SEEN = {}
ARMS = [('base', 'ECRO output chain (R1, SA1m1)', '#6b6b6b'), ('F', 'first-order term (candidate F)', '#c46a1b'),
        ('FS', 'F sender term only (exact readout)', '#e3a66b'), ('FR', 'F readout term only (exact sender)', '#c9c9c9'),
        ('Fsp', 'F spatial sender dims only', '#d9c27a'), ('Fang', 'F angular sender dims only', '#a88bc2'),
        ('sel', 'Stage B selective refinement (R)', '#2e8b57'), ('uni', 'uniform fine tiers everywhere', '#4a6fa5')]
TITLE = {'S_ZC:floor_caustic': 'glass sphere, floor caustic (caustic zoom)', 'S_V0:receiver_minus_caustic': 'glass sphere, receivers minus caustic (V0)',
         'L_VTLL:through_focal': 'lens, focal spot seen through the lens', 'L_V0:receiver': 'lens, receivers (V0)',
         'S_ZC:receiver': 'glass sphere, receivers in the caustic zoom (descriptive)'}
SCENE = {('S', 'ZC'): 'glass_sphere_floor_caustic_zoom', ('S', 'V0'): 'glass_sphere_room_view', ('L', 'VTLL'): 'lens_through_lens_view',
         ('L', 'V0'): 'lens_room_view'}


def bars(res, est, fn):
    keys = [f'{f}_{v}:{r}' for f, v, r in AB.GATED] + ['S_ZC:receiver']
    fig, axs = plt.subplots(1, len(keys), figsize=(3.9 * len(keys), 4.8))
    for ax, k in zip(axs, keys):
        b = res['rois'].get(k)
        ax.set_title(TITLE.get(k, k) + (f"\n({b['n_parts']} lights)" if b else '\n(missing)'), fontsize=9)
        ax.set_xticks([]); ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
        ax.axhline(0.05, color='#aa3333', lw=0.8, ls='--')
        if not b or est not in b:
            continue
        for j, (a, lab, col) in enumerate(ARMS):
            r = b[est].get(a)
            if not r or r.get('eps') is None:
                continue
            ax.bar(j, r['eps'], color=col, width=0.72, label=lab, edgecolor='white', linewidth=1)
            if r.get('se') is not None:
                ax.errorbar(j, r['eps'], yerr=2 * r['se'], color='k', lw=1, capsize=2)
        ax.set_ylabel('relative L2 error (debiased)' if ax is axs[0] else '')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"WL123A Stage C: {'HIGH' if est == 'high' else 'complete-image'} error per output-table arm, exact source "
                 f"(reference: exact output; dashed: tolerance 0.05; bars +- 2 SE)", fontsize=10)
    fig.tight_layout(rect=(0, 0.13, 1, 0.93)); fig.savefig(fn, dpi=130); plt.close(fig)


def nonneg_fig(res, fn):
    nn = res['nonneg']
    parts = [('obj_c2', 'object sender,\nclass-2 counting'), ('obj_c1', 'object sender,\nclass-1 counting'), ('room', 'room readout\n(F sender)')]
    fams = [f for f in ('S', 'L') if nn.get(f, {}).get('parts')]
    fig, axs = plt.subplots(1, max(1, len(fams)), figsize=(5.2 * max(1, len(fams)), 4.4), squeeze=False)
    for ax, f in zip(axs[0], fams):
        p = nn[f]['parts']; x = np.arange(len(parts))
        ax.bar(x - 0.18, [p[k]['pooled_neg_frac'] for k, _ in parts], width=0.36, color='#c46a1b', label='negative fraction of L_F')
        ax.bar(x + 0.18, [p[k]['pooled_noise_floor'] for k, _ in parts], width=0.36, color='#c9c9c9', label='permuted-value floor')
        for xi, (k, _) in zip(x, parts):
            ax.plot([xi - 0.4, xi + 0.4], [p[k]['pooled_noise_floor'] + AB.NONNEG_MAX] * 2, color='#aa3333', lw=0.9, ls='--')
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in parts], fontsize=8)
        ax.set_title(f"{'glass sphere' if f == 'S' else 'lens'} ({nn[f]['n_workloads']} workload{'s' if nn[f]['n_workloads'] != 1 else ''}): "
                     + ('rule holds' if nn[f]['ok'] else 'rule fails'), fontsize=9)
        ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
        ax.set_ylabel('pooled fraction of the absolute integral' if ax is axs[0, 0] else '')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color='#aa3333', ls='--')], l + [f'floor + {AB.NONNEG_MAX} (rule limit)'], loc='lower center',
               ncol=3, fontsize=8, frameon=False)
    fig.suptitle('WL123A Stage C: non-negativity of the first-order term (luminance), per family and part', fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94)); fig.savefig(fn, dpi=130); plt.close(fig)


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
    arms_ = [('ref', 'reference: exact output tables'), ('base', 'ECRO output chain'), ('F', 'first-order term (candidate F)'),
             ('sel', 'Stage B selective refinement'), ('uni', 'uniform fine tiers')]
    ims = []
    for a, _ in arms_:
        q = [AB.comb(V, k, 'i', 'high', 'base' if a == 'ref' else a) for k in (0, 1)]
        ims.append(np.mean([x[1] if a == 'ref' else x[0] for x in q], 0))
    ref = ims[0]
    s = float(np.percentile(ref.sum(-1)[m] / 3, 99)) or 1.0
    rr = [np.abs(x - ref).sum(-1) / 3 for x in ims[1:]]
    rs = float(np.percentile(np.concatenate([r[m] for r in rr]), 99)) or 1.0
    RS_SEEN[fn.name] = rs
    M = RS_ALL or rs
    fig, axs = plt.subplots(2, len(arms_), figsize=(3.1 * len(arms_), 6.6))
    for j, (x, (a, lab)) in enumerate(zip(ims, arms_)):
        axs[0, j].imshow(tone(x, s)); axs[0, j].set_title(lab, fontsize=8); axs[0, j].axis('off')
        axs[0, j].contour(m, levels=[0.5], colors='y', linewidths=0.5)
        if j == 0:
            axs[1, 0].axis('off')
            axs[1, 0].text(0.5, 0.5, 'absolute residual |arm - reference|\n(mean over RGB, scene radiance units)\n'
                           f'one scale for every WL123A render figure: [0, {M:.3g}],\nsquare-root display; values above clip\n'
                           f'(this figure: 99th percentile in the ROI = {rs:.3g})', ha='center', va='center', fontsize=8)
            continue
        last = axs[1, j].imshow(rr[j - 1], cmap='magma', norm=PowerNorm(0.5, vmin=0, vmax=M)); axs[1, j].axis('off')
    fig.suptitle(f'WL123A Stage C, held-out workload {wl}, view {view}: HIGH (camera events >= 3) of each arm at one exposure '
                 f'(99th-percentile reference radiance in the ROI {roi}, outlined); exact source; mean of the two camera seeds', fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.95, 0.95))
    cb = fig.colorbar(last, ax=list(axs[1, 1:]), fraction=0.012, pad=0.01, label='absolute residual (radiance, RGB mean)')
    cb.set_ticks([t for t in (0, 0.02, 0.1, 0.25, 0.5, 1, 2, 5) if t <= M])
    fig.savefig(fn, dpi=120); plt.close(fig)
    return wl


if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((root / 'C' / 'stageC.json').read_text())
    plan = res['plan']
    bars(res, 'high', out / 'stageC_HIGH_error_by_arm_bars.png')
    bars(res, 'img', out / 'stageC_complete_image_error_by_arm_bars.png')
    nonneg_fig(res, out / 'stageC_nonnegativity_excess_by_part.png')
    used = {}
    for fam, view, roi in AB.GATED:
        if (fam, view) in SCENE:
            used[f'{fam}_{view}'] = render(root, plan, fam, view, roi,
                                           out / f'stageC_{SCENE[(fam, view)]}_HIGH_render_reference_vs_arms_and_residual.png')
    (out / 'figC_index.json').write_text(json.dumps({'workloads': used, 'residual_p99_in_roi': RS_SEEN, 'residual_scale_all': RS_ALL}, indent=1),
                                         newline='\n')
    print('figures', used)
