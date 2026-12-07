"""WL122 post-run presentation (descriptive, not a decision input): concentrated-estimand error versus persistent bytes with the
WL121 relation arm R added. R's errors are from this run's copy of the WL121 held-out arrays (R_<lv>_p; WL121 rays, LabServer69);
its persistent bytes and per-source state (the practical ray list) are WL121's own accounting (evaluation/121 analysis table).
usage: post122_relation_fig.py run=<run dir> wl121_table=<evaluation/121/analysis_table_...json>"""
import json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COL = {'G': '#4a7ab5', 'C1': '#e6a87c', 'C2': '#c0471c', 'R': '#3f8f5a'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#888888', 'axes.grid': True, 'grid.color': '#dddddd', 'axes.axisbelow': True})
ESTS = [('S', 'floor_caustic'), ('LZ', 'focal'), ('LZ', 'read_VTL'), ('S', 'read_V0')]


def main(run, t121):
    run = Path(run)
    T = json.loads((run / 'table.json').read_text()); W = json.loads(Path(t121).read_text())
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    out = {}
    for ax, (obj, est) in zip(axs.ravel(), ESTS):
        for k, r in T.items():
            o, e, arm = k.split('|')
            if o != obj or e != est or not arm.endswith('_p') or arm.startswith('cr_'):
                continue
            if arm.startswith('R_'):
                lv = arm.split('_')[1]
                w = W.get(f'{obj}|{est}|C_{lv}_p')
                if not w:
                    continue
                b, c, mk, lab = w['persistent_bytes'], COL['R'], 's', f'R_{lv} (WL121 relations; state = ray list {w["state_bytes"] / 1e6:.2f} MB)'
                out[f'{obj}|{est}|{arm}'] = {'eps': r['eps'], 'lo': r['lo'], 'hi': r['hi'], 'bytes_wl121': b, 'ray_state_bytes_wl121': w['state_bytes']}
            elif r.get('bytes') is None:
                continue
            elif arm.startswith('G_'):
                b, c, mk, lab = r['bytes'], COL['G'], 'o', None
            else:
                b, c, mk, lab = r['bytes'], COL['C' + arm[2]], 'D', None
            ax.errorbar(b, r['eps'], yerr=[[max(r['eps'] - r['lo'], 0)], [max(r['hi'] - r['eps'], 0)]], c=c, lw=1)
            ax.scatter(b, r['eps'], s=46, c=c, marker=mk, edgecolors='white', linewidths=0.8, zorder=3)
            ax.annotate(re.sub(r'_p$', '', arm), (b, r['eps']), fontsize=7, xytext=(3, 3), textcoords='offset points')
        ax.axhline(0.05, color='#aa3333', lw=0.8, ls='--')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(f'{obj} {est}')
        ax.set_xlabel('persistent operator bytes'); ax.set_ylabel('debiased relative error (practical source)')
    h = [plt.Line2D([], [], marker='o', ls='', c=COL['G'], label='G cell grid (WL122 run)'),
         plt.Line2D([], [], marker='D', ls='', c=COL['C1'], label='C degree 1 (WL122)'),
         plt.Line2D([], [], marker='D', ls='', c=COL['C2'], label='C degree 2 (WL122)'),
         plt.Line2D([], [], marker='s', ls='', c=COL['R'], label='R WL121 relations (per-source state = practical ray list)'),
         plt.Line2D([], [], ls='--', c='#aa3333', label='tolerance 0.05')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Post-run descriptive: WL122 candidate and grid with the WL121 relation arm (different state contract)')
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    (run / 'post').mkdir(exist_ok=True)
    fig.savefig(run / 'post' / 'post_fig_concentrated_error_vs_bytes_with_wl121_relations.png', dpi=140)
    (run / 'post' / 'post_relation_comparison.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'], kw['wl121_table'])
