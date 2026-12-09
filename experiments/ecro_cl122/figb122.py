"""WL122 Stage B figures (presentation only; reads tableB.json / verdictsB.json / B_heldout_000.npz). Writes <run>/figs/figB*.png."""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import verdictsb122 as VB

INK = '#222222'
COL = {'GSEQ_E': '#9cc0e6', 'GSEQ_S': '#4a7ab5', 'GSEQ_F': '#1f3f6e', 'GDIR': '#8a8a8a', 'SEQ_C11': '#c0471c', 'DIR_C11': '#e6a87c',
       'SEQ_C22': '#7a2a0e', 'DIR_C22': '#d9895a'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#888888', 'axes.grid': True, 'grid.color': '#dddddd', 'axes.axisbelow': True})
SCN = {'B1': 'B1: light -> glass sphere -> room -> Lambert -> room', 'B2': 'B2: light -> room Lambert -> glass sphere -> room'}


def fam(arm):
    m = re.match(r'(GSEQ_[ESF]|GDIR|SEQ_C11|DIR_C11|SEQ_C22|DIR_C22)', arm)
    return m.group(1) if m else None


def frontier(T, run, sc, fname):
    ests = list(VB.GATED) + ['floor_caustic']
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), squeeze=False)
    for ax, est in zip(axs.ravel(), ests):
        for k, r in T.items():
            s, e, arm = k.split('|')
            if s != sc or e != est or r.get('bytes') is None or fam(arm) is None:
                continue
            c = COL[fam(arm)]; mk = 'D' if arm.startswith(('SEQ', 'DIR')) else ('s' if arm.startswith('GDIR') else 'o')
            ax.errorbar(r['bytes'], r['eps'], yerr=[[max(r['eps'] - r['lo'], 0)], [max(r['hi'] - r['eps'], 0)]], c=c, lw=1, zorder=2)
            ax.scatter(r['bytes'], r['eps'], s=50 if mk == 'D' else 32, c=c, marker=mk, edgecolors='white', linewidths=0.8, zorder=3)
            ax.annotate(arm, (r['bytes'], r['eps']), fontsize=6.5, color=INK, xytext=(3, 3), textcoords='offset points')
        ax.axhline(VB.TOL, color='#aa3333', lw=0.8, ls='--')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_title(f'{est}' + (' (descriptive)' if est == 'floor_caustic' else ' (gated)'))
        ax.set_xlabel('persistent operator bytes (sum over the chain)'); ax.set_ylabel('debiased relative error vs P')
    axs.ravel()[-1].axis('off')
    h = [plt.Line2D([], [], marker='o', ls='', c=COL['GSEQ_E'], label='grid composition, input E'),
         plt.Line2D([], [], marker='o', ls='', c=COL['GSEQ_S'], label='grid composition, input S'),
         plt.Line2D([], [], marker='o', ls='', c=COL['GSEQ_F'], label='grid composition, input F'),
         plt.Line2D([], [], marker='s', ls='', c=COL['GDIR'], label='grid, direct composed (descriptive)'),
         plt.Line2D([], [], marker='D', ls='', c=COL['SEQ_C11'], label='C11_2 sequential (gated)'),
         plt.Line2D([], [], marker='D', ls='', c=COL['DIR_C11'], label='C11_2 direct composed'),
         plt.Line2D([], [], marker='D', ls='', c=COL['SEQ_C22'], label='C22_2 sequential (descriptive)'),
         plt.Line2D([], [], marker='D', ls='', c=COL['DIR_C22'], label='C22_2 direct composed (descriptive)')]
    axs.ravel()[-1].legend(handles=h, loc='center', frameon=False)
    fig.suptitle(SCN[sc])
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(run / 'figs' / fname, dpi=140); plt.close(fig)


def renders(run, sc, D):
    z = np.load(run / 'B' / 'B_heldout_000.npz')
    gq = {}
    for r in D['rows'][f'{sc}/SEQ_C11_2']:
        gq[r['matched_g']] = 1
    arms = ['REF', 'SEQ_C11_2', 'DIR_C11_2'] + sorted(gq) + ['SEQ_C22_2', 'DIR_C22_2']
    arms = [a for a in arms if f'img/{sc}/{a}' in z.files]
    ref = z[f'img/{sc}/REF']; vmax = float(np.quantile(ref[ref > 0], 0.995)) if (ref > 0).any() else 1.0
    n = len(arms); cols = min(n, 4); rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows), squeeze=False)
    for ax, a in zip(axs.ravel(), arms):
        ax.imshow(np.clip(z[f'img/{sc}/{a}'] / vmax, 0, 1) ** (1 / 2.2), cmap='gray', vmin=0, vmax=1, origin='lower')
        ax.set_title(a if a != 'REF' else 'P (physical composition)', fontsize=9); ax.axis('off')
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f'{SCN[sc]}: floor irradiance, held-out light 0 (one exposure: P 99.5 % quantile; gamma 2.2)')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    name = f'figB3_floor_render_{sc}.png'
    fig.savefig(run / 'figs' / name, dpi=130); plt.close(fig)
    return name


def main(run):
    run = Path(run); (run / 'figs').mkdir(exist_ok=True)
    T = json.loads((run / 'tableB.json').read_text()); D = json.loads((run / 'verdictsB.json').read_text())
    frontier(T, run, 'B1', 'figB1_B1_error_vs_bytes.png')
    frontier(T, run, 'B2', 'figB2_B2_error_vs_bytes.png')
    print([renders(run, sc, D) for sc in VB.SCEN])


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'])
