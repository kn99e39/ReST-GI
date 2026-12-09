"""WL123A Stage A figures (presentation only; not a decision input). python figA123a.py ROOT OUTDIR
  stageA_HIGH_error_vs_output_table_resolution_ladders.png
      per gated ROI (top HIGH, bottom class-2 reads only): relative error against the state multiplier of one output table refined alone (the other exact): room readout
      R<L> (x L^2), sender spatial S<l> (x l^2), sender angular A<m> (x m), sender joint SA<l>m<m> on the diagonal (x l^2 m); the ECRO chain
      (R1, SA1m1) and the finest tested pair (R8, SA8m64) as points; +- 2 SE; tolerance line
  stageA_<scene>_HIGH_render_reference_vs_output_arms_and_residual.png
      matched-exposure HIGH of one held-out light (largest ROI): exact output, ECRO output chain, readout alone, sender alone, the finest
      tested pair; absolute residuals on one scale (env WL123A_RES_SCALE); mean of the two camera seeds"""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze123a as AA  # noqa: E402

RS_ALL = float(os.environ.get('WL123A_RES_SCALE', '0')) or None
RS_SEEN = {}
TITLE = {'S_ZC:floor_caustic': 'glass sphere, floor caustic (caustic zoom)', 'S_V0:receiver_minus_caustic': 'glass sphere, receivers minus caustic (V0)',
         'L_VTLL:through_focal': 'lens, focal spot seen through the lens', 'L_V0:receiver': 'lens, receivers (V0)'}
SCENE = {('S', 'ZC'): 'glass_sphere_floor_caustic_zoom', ('S', 'V0'): 'glass_sphere_room_view', ('L', 'VTLL'): 'lens_through_lens_view',
         ('L', 'V0'): 'lens_room_view'}
LADDERS = [('room readout alone (R1..R8, exact sender)', '#4a6fa5', [(L * L, f'R{L}|x') for L in (1, 2, 4, 8)]),
           ('sender spatial alone (S1..S8)', '#c0504d', [(l * l, f'pt|S{l}') for l in (1, 2, 4, 8)]),
           ('sender angular alone (A1..A64)', '#e39a98', [(m, f'pt|A{m}') for m in (1, 4, 16, 64)]),
           ('sender joint alone (SA1m1, SA2m4, SA4m16, SA8m64)', '#2e8b57', [(l * l * m, f'pt|SA{l}m{m}') for l, m in ((1, 1), (2, 4), (4, 16), (8, 64))])]


C2LAD = [('sender spatial (S1..S8)', '#c0504d', [(l * l, f'S{l}') for l in (1, 2, 4, 8)]),
         ('sender angular (A1..A64)', '#e39a98', [(m, f'A{m}') for m in (1, 4, 16, 64)]),
         ('sender joint (SA1m1, SA2m4, SA4m16, SA8m64)', '#2e8b57', [(l * l * m, f'SA{l}m{m}') for l, m in ((1, 1), (2, 4), (4, 16), (8, 64))])]


def _plot(ax, h, lads):
    for lab, col, pts in lads:
        q = [(x, h.get(a)) for x, a in pts if h.get(a) and h[a].get('eps') is not None]
        if q:
            ax.errorbar([x for x, _ in q], [r['eps'] for _, r in q], yerr=[2 * (r['se'] or 0) for _, r in q], color=col, marker='o', ms=4,
                        lw=1.2, capsize=2, label=lab)


def ladders(res, fn):
    keys = [f'{f}_{v}:{r}' for f, v, r in AA.GATED]
    fig, axs = plt.subplots(2, len(keys), figsize=(4.4 * len(keys), 8.6))
    for j, k in enumerate(keys):
        b = res['rois'].get(k)
        for i in (0, 1):
            ax = axs[i, j]
            ax.set_xscale('log', base=2); ax.grid(color='#dddddd', lw=0.6); ax.set_axisbelow(True)
            ax.axhline(0.05, color='#aa3333', lw=0.8, ls='--')
        axs[0, j].set_title(TITLE.get(k, k) + (f"\n({b['n_parts']} lights)" if b else '\n(missing)'), fontsize=9)
        axs[1, j].set_xlabel('state multiplier of the refined table')
        if not b:
            continue
        h = b['high']
        _plot(axs[0, j], h, LADDERS)
        for a, lab, mk in (('R1|SA1m1', 'ECRO output chain (R1, SA1m1)', 'k'), ('R8|SA8m64', 'finest tested pair (R8, SA8m64)', '#8a2be2')):
            r = h.get(a)
            if r and r.get('eps') is not None:
                axs[0, j].errorbar([1 if a == 'R1|SA1m1' else 4096], [r['eps']], yerr=[2 * (r['se'] or 0)], color=mk, marker='s', ms=6, lw=0,
                                   elinewidth=1, capsize=2, label=lab)
        if 'c2' in b and any(r and r.get('eps') is not None for r in b['c2'].values()):
            _plot(axs[1, j], b['c2'], C2LAD)
            axs[1, j].set_title('class 2 only (camera event 2 on the dielectric)', fontsize=8)
        elif 'c2' in b:
            axs[1, j].set_title('class 2 not evaluable in this ROI (too few class-2 reads)', fontsize=8)
        else:
            axs[1, j].set_title('no class-2 reads (no dielectric in view)', fontsize=8)
    axs[0, 0].set_ylabel('HIGH relative L2 error (debiased)'); axs[1, 0].set_ylabel('class-2 HIGH relative L2 error (debiased)')
    hd, lb = axs[0, 0].get_legend_handles_labels()
    hd2, lb2 = axs[1, 0].get_legend_handles_labels()
    fig.legend(hd + hd2, [f'HIGH: {x}' for x in lb] + [f'class 2: {x}' for x in lb2], loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.suptitle('WL123A Stage A: output-chain error with the exact source, one output table refined at a time (the other exact); '
                 'dashed: tolerance 0.05; bars +- 2 SE\ntop: HIGH (class 1 + class 2); bottom: class-2 reads only (the sphere HIGH ladders '
                 'beyond SA1m1 were run for class 2 only)', fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94)); fig.savefig(fn, dpi=130); plt.close(fig)


def tone(x, s):
    return np.clip(x / s, 0, 1) ** (1 / 2.2)


def render(root, plan, fam, view, roi, fn):
    best = None
    for wl in plan['families'][fam]:
        if view not in plan['workloads'].get(wl, []):
            continue
        V = AA.load(root, wl, view)
        if V is None:
            continue
        n = int(V['rois'].get(roi, np.zeros(1)).sum())
        if best is None or n > best[0]:
            best = (n, wl, V)
    if best is None:
        return None
    n, wl, V = best
    m = V['rois'][roi]
    arms_ = [(('pt', 'x'), 'reference: exact output tables'), (('R1', 'SA1m1'), 'ECRO output chain (R1, SA1m1)'),
             (('R1', 'x'), 'room readout alone (R1, exact sender)'), (('pt', 'SA1m1'), 'sender alone (exact readout, SA1m1)'),
             (('R8', 'SA8m64'), 'finest tested pair (R8, SA8m64)')]
    ims = []
    for a, _ in arms_:
        q = [AA.comb(V, k, 'i', 'high', ('R1', 'SA1m1') if a == ('pt', 'x') else a) for k in (0, 1)]
        ims.append(np.mean([x[1] if a == ('pt', 'x') else x[0] for x in q], 0))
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
    fig.suptitle(f'WL123A Stage A, held-out workload {wl}, view {view}: HIGH (camera events >= 3) of each output arm at one exposure '
                 f'(99th-percentile reference radiance in the ROI {roi}, outlined); exact source; mean of the two camera seeds', fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.95, 0.95))
    cb = fig.colorbar(last, ax=list(axs[1, 1:]), fraction=0.012, pad=0.01, label='absolute residual (radiance, RGB mean)')
    cb.set_ticks([t for t in (0, 0.02, 0.1, 0.25, 0.5, 1, 2, 5) if t <= M])
    fig.savefig(fn, dpi=120); plt.close(fig)
    return wl


if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((root / 'A' / 'stageA.json').read_text())
    plan = res['plan']
    ladders(res, out / 'stageA_HIGH_error_vs_output_table_resolution_ladders.png')
    used = {}
    for fam, view, roi in AA.GATED:
        if (fam, view) in SCENE:
            used[f'{fam}_{view}'] = render(root, plan, fam, view, roi,
                                           out / f'stageA_{SCENE[(fam, view)]}_HIGH_render_reference_vs_output_arms_and_residual.png')
    (out / 'figA_index.json').write_text(json.dumps({'workloads': used, 'residual_p99_in_roi': RS_SEEN, 'residual_scale_all': RS_ALL}, indent=1),
                                         newline='\n')
    print('figures', used)
