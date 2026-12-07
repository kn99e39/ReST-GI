"""WL122 figures (presentation only; reads table.json / verdicts.json / the fixture npz files). Writes <run>/figs/*.png."""
import glob, json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import verdicts122 as V

INK = '#222222'; GRID = '#dddddd'
COL = {'E': '#9cc0e6', 'E1': '#9cc0e6', 'S': '#4a7ab5', 'S1': '#4a7ab5', 'F': '#1f3f6e', 'C1': '#e6a87c', 'C2': '#c0471c'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#888888', 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})


def frontier(T, run, ests, sfx, fname, title):
    n = len(ests); cols = min(n, 2); rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.4 * rows), squeeze=False)
    for ax, (obj, est) in zip(axs.ravel(), ests):
        for k, r in T.items():
            if not k.startswith(f'{obj}|{est}|'):
                continue
            arm = k.split('|')[2]
            if r.get('bytes') is None or not arm.endswith('_' + sfx) or arm.startswith('cr_'):
                continue
            m = re.match(r'G_(\w+?)_(\d)_', arm)
            if m:
                c, mk, sz = COL[m.group(1)], 'o', 34
            else:
                c, mk, sz = COL['C' + arm[2]], 'D', 52
            ax.errorbar(r['bytes'], r['eps'], yerr=[[max(r['eps'] - r['lo'], 0)], [max(r['hi'] - r['eps'], 0)]], c=c, lw=1, zorder=2)
            ax.scatter(r['bytes'], r['eps'], s=sz, c=c, marker=mk, edgecolors='white', linewidths=0.8, zorder=3)
            ax.annotate(re.sub(r'_[pd]$', '', arm), (r['bytes'], r['eps']), fontsize=7, color=INK, xytext=(3, 3), textcoords='offset points')
        ax.axhline(V.TOL, color='#aa3333', lw=0.8, ls='--')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_title(f'{obj} {est}'); ax.set_xlabel('persistent operator bytes'); ax.set_ylabel('debiased relative error')
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    h = [plt.Line2D([], [], marker='o', ls='', c=COL['E'], label='G, input level E / E1'),
         plt.Line2D([], [], marker='o', ls='', c=COL['S'], label='G, input level S / S1'),
         plt.Line2D([], [], marker='o', ls='', c=COL['F'], label='G, input level F'),
         plt.Line2D([], [], marker='D', ls='', c=COL['C1'], label='C, degree 1'),
         plt.Line2D([], [], marker='D', ls='', c=COL['C2'], label='C, degree 2'),
         plt.Line2D([], [], ls='--', c='#aa3333', label='tolerance 0.05')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(run / 'figs' / fname, dpi=150)
    plt.close(fig)


def renders(run, D):
    """Fixture renders at one exposure per view: REF, the constant-basis grid at level 8, the matched grid of each rung and the rungs."""
    rung = D['STAGE_B_GATE']['rung'] or 'C22_2'
    out = []
    for fn in sorted(glob.glob(f'{run}/obj/*_fixture_000.npz')):
        z = np.load(fn)
        obj = Path(fn).name.split('_')[0]
        views = sorted({k.split('/')[1] for k in z.files if k.startswith('img/')})
        for v in views:
            arms = [a for a in ('REF', 'R_' + ('E1' if obj == 'O' else 'E') + '_p') if f'img/{v}/{a}' in z.files]
            arms += sorted(k.split('/')[2] for k in z.files if k.startswith(f'img/{v}/G_') and k.endswith('_8_p'))
            arms += sorted(k.split('/')[2] for k in z.files if k.startswith(f'img/{v}/C'))
            imgs = [z[f'img/{v}/{a}'] for a in arms]
            ref = imgs[0]
            vmax = float(np.quantile(ref[ref > 0], 0.995)) if (ref > 0).any() else 1.0
            n = len(arms); cols = min(n, 4); rows = (n + cols - 1) // cols
            fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
            for ax, a, im in zip(axs.ravel(), arms, imgs):
                ax.imshow(np.clip(im / vmax, 0, 1) ** (1 / 2.2), cmap='gray', vmin=0, vmax=1, origin='lower')
                ax.set_title(re.sub(r'_p$', '', a), fontsize=9); ax.axis('off')
            for ax in axs.ravel()[n:]:
                ax.axis('off')
            fig.suptitle(f'{obj} fixture view {v} (one exposure: REF 99.5 % quantile; gamma 2.2)')
            fig.tight_layout()
            name = f'fig4_fixture_render_{obj}_{v}.png'
            fig.savefig(run / 'figs' / name, dpi=130); plt.close(fig); out.append(name)
    return out


def main(run):
    run = Path(run)
    (run / 'figs').mkdir(exist_ok=True)
    T = json.loads((run / 'table.json').read_text()); D = json.loads((run / 'verdicts.json').read_text())
    frontier(T, run, V.GATED_CONC, 'p', 'fig1_concentrated_error_vs_bytes_practical_source.png', 'Gated concentrated estimands, practical source')
    frontier(T, run, V.GATED_CONC, 'd', 'fig2_concentrated_error_vs_bytes_dense_source.png', 'Gated concentrated estimands, dense source')
    frontier(T, run, V.DIST, 'p', 'fig3_distributed_error_vs_bytes_practical_source.png', 'Distributed control (Lambert sphere), practical source')
    frontier(T, run, V.DESC_CONC, 'p', 'fig5_descriptive_concentrated_error_vs_bytes_practical_source.png', 'Descriptive concentrated estimands, practical source')
    print(renders(run, D))


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'])
