"""WL121 figures (presentation only; reads table.json / verdicts.json / the fixture npz files). Writes <run>/figs/*.png."""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import eval121 as E

INK = '#222222'; GRID = '#dddddd'
COL = {'G': '#4a7ab5', 'Gfit': '#2b4f7e', 'C': '#d0663a', 'C1': '#8c3b1c', 'Cb': '#e6a87c', 'O': '#3f8f5a', 'Gstar': '#9a9a9a'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#888888', 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})


def fam(arm):
    if arm.startswith('Gfit'):
        return 'Gfit'
    if arm.startswith('Gstar'):
        return 'Gstar'
    return arm.split('_')[0]


def frontier(T, run, sfx='p'):
    ests = sorted(E.CONCENTRATED) + sorted(E.CONTROL)
    n = len(ests); cols = 3; rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(12, 3.4 * rows), squeeze=False)
    for ax, (obj, est) in zip(axs.ravel(), ests):
        for k, r in T.items():
            if not k.startswith(f'{obj}|{est}|'):
                continue
            arm = k.split('|')[2]
            if r.get('persistent_bytes') is None or not (arm.endswith('_' + sfx)):
                continue
            f = fam(arm)
            if f not in ('G', 'Gfit', 'C', 'C1'):
                continue
            ax.scatter(r['persistent_bytes'], r['eps'], s=30 if f not in ('C', 'C1') else 46, c=COL[f], marker={'C': 'D', 'C1': 's'}.get(f, 'o'),
                       edgecolors='white', linewidths=0.8, zorder=3)
            ax.errorbar(r['persistent_bytes'], r['eps'], yerr=[[max(r['eps'] - r['lo'], 0)], [max(r['hi'] - r['eps'], 0)]], c=COL[f],
                        lw=1, zorder=2)
            lab = re.sub(r'_[pd]$', '', arm)
            ax.annotate(lab, (r['persistent_bytes'], r['eps']), fontsize=6.5, color=INK, xytext=(3, 3), textcoords='offset points')
        ax.axhline(0.05, color='#aa3333', lw=0.8, ls='--')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_title(f'{obj} {est}', fontsize=9); ax.set_xlabel('persistent operator bytes'); ax.set_ylabel('debiased relative error')
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    h = [plt.Line2D([], [], marker='o', ls='', c=COL['G'], label='G (cell-uniform grid)'),
         plt.Line2D([], [], marker='o', ls='', c=COL['Gfit'], label='G_fit (ridge, ECRO input)'),
         plt.Line2D([], [], marker='D', ls='', c=COL['C'], label='C (relations, K=4 mixture)'),
         plt.Line2D([], [], marker='s', ls='', c=COL['C1'], label='C1 (relations, K=1 ablation)'),
         plt.Line2D([], [], ls='--', c='#aa3333', label='tolerance 0.05')]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(run / 'figs' / f'fig1_quality_vs_operator_size_{"practical" if sfx == "p" else "dense"}_source.png', dpi=150)
    plt.close(fig)


def bars(T, run):
    """Post-run presentation fix (worklog): one figure per estimand group (concentrated, distributed control) with larger text; the single
    nine-panel figure was unreadable on a printed page."""
    for name, ests in (('concentrated', sorted(E.CONCENTRATED)), ('distributed_control', sorted(E.CONTROL))):
        _bars(T, run, ests, name)


def _bars(T, run, ests, name):
    fig, axs = plt.subplots(len(ests), 1, figsize=(9, 2.3 * len(ests)), squeeze=False)
    for ax, (obj, est) in zip(axs[:, 0], ests):
        prim = E.OBJECTS[obj][4]; lv0 = E.OBJECTS[obj][3][0]
        arms = [f'G_{lv0}_1_p', f'Gfit_p']
        gs = [(T[k]['eps'], k.split('|')[2]) for k in T if k.startswith(f'{obj}|{est}|G_') and k.endswith('_p')]
        if gs:
            arms.append(min(gs)[1])
        arms += [f'Cb_{prim}_p', f'C1_{prim}_p', f'C_{prim}_p', 'O_p', 'Gstar_8']
        arms = [a for i, a in enumerate(arms) if a not in arms[:i] and f'{obj}|{est}|{a}' in T]
        y = np.arange(len(arms))
        v = [T[f'{obj}|{est}|{a}']['eps'] for a in arms]
        lo = [T[f'{obj}|{est}|{a}']['lo'] for a in arms]; hi = [T[f'{obj}|{est}|{a}']['hi'] for a in arms]
        ax.barh(y, v, color=[COL[fam(a)] for a in arms], height=0.6)
        ax.errorbar(v, y, xerr=[np.maximum(np.array(v) - lo, 0), np.maximum(np.array(hi) - v, 0)], fmt='none', ecolor=INK, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(arms, fontsize=9); ax.invert_yaxis()
        ax.axvline(0.05, color='#aa3333', lw=0.8, ls='--')
        for yy, vv in zip(y, v):
            if vv <= 0:
                ax.text(0.01, yy, '0 (difference below the noise)', fontsize=8, va='center', transform=ax.get_yaxis_transform())
        ax.set_xscale('log'); ax.set_title(f'{obj} {est}', fontsize=10, loc='left'); ax.tick_params(axis='x', labelsize=9)
    axs[-1, 0].set_xlabel('debiased relative error (log); dashed = 0.05', fontsize=10)
    fig.tight_layout()
    fig.savefig(run / 'figs' / f'fig2_errors_by_estimand_{name}.png', dpi=150)
    plt.close(fig)


def renders(run, objdir=None, out=None):
    """Matched-exposure renders (fixture light). Post-run presentation fixes (worklog): the best practical G (primary input level,
    3.125 cm) instead of the level-E one, the K = 1 ablation is not rendered (not recorded by the job), constrained layout (the
    residual titles overlapped the top row), and the empty bottom-left panel carries the residual legend."""
    objdir = Path(objdir) if objdir else run / 'obj'
    out = Path(out) if out else run / 'figs'
    for obj in E.OBJECTS:
        fn = objdir / f'{obj}_fixture_000.npz'
        if not fn.exists():
            continue
        z = np.load(fn)
        prim = E.OBJECTS[obj][4]; lv0 = E.OBJECTS[obj][3][0]
        views = sorted({k.split('/')[1] for k in z.files if k.startswith('img/')})
        for view in views:
            arms = ['REF', f'G_{lv0}_1_p', f'G_{prim}_8_p', 'Gfit_p', f'Cb_{prim}_p', f'C_{prim}_p', 'O_p']
            arms = [a for a in arms if f'img/{view}/{a}' in z.files]
            ref = z[f'img/{view}/REF']
            cls = z[f'cls/{view}']
            vis = cls >= 0
            vmax = np.quantile(ref[vis], 0.995) if vis.any() else ref.max()
            if vmax <= 0:
                print('skip empty render', obj, view)
                continue
            rmax = vmax * 0.5
            fig, axs = plt.subplots(2, len(arms), figsize=(2.3 * len(arms), 5.4), layout='constrained')
            for j, a in enumerate(arms):
                im = z[f'img/{view}/{a}']
                axs[0, j].imshow(np.clip(im / vmax, 0, 1) ** (1 / 2.2), cmap='gray', vmin=0, vmax=1)
                axs[0, j].set_title(a, fontsize=8)
                if a != 'REF':
                    axs[1, j].imshow(im - ref, cmap='RdBu_r', vmin=-rmax, vmax=rmax)
                    e = np.sqrt(((im - ref) ** 2).sum() / max((ref ** 2).sum(), 1e-30))
                    axs[1, j].set_title(f'residual, rel L2 {e:.3f}', fontsize=7)
                for ax in axs[:, j]:
                    ax.set_xticks([]); ax.set_yticks([])
            axs[1, 0].axis('off')
            legend_txt = '\n'.join(['Bottom row:', 'arm minus REF', 'shared scale', f'+/- {rmax:.3g}', 'blue: too dark', 'red: too bright'])
            axs[1, 0].text(0.02, 0.5, legend_txt, fontsize=7.5,
                           va='center', transform=axs[1, 0].transAxes)
            fig.suptitle(f'{obj} view {view}, fixture light: object-direct radiance, one exposure (REF 99.5 % = white, gamma 2.2)', fontsize=8.5)
            fig.savefig(out / f'fig3_render_{obj}_{view}.png', dpi=130)
            plt.close(fig)


def main(run, post=None):
    run = Path(run); (run / 'figs').mkdir(exist_ok=True)
    T = json.loads((run / 'table.json').read_text())
    frontier(T, run, 'p'); frontier(T, run, 'd'); bars(T, run); renders(run)
    if post:                                   # post-run descriptive renders (post121_render.py), written next to the others
        renders(run, objdir=post, out=run / 'figs')
    print('figures written')


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'], kw.get('post'))
