"""WL116 POST HOC (after the frozen Stage A decision; labelled; changes no verdict): does table (estimator) noise explain the J16_8 failing
classes? At the 8 capture views, compare the pooled J16_8 table with its two independent parity half tables (each with half the samples):
silhouette relative RMSE (R5a), silhouette bias and R1L failing windows. Pure estimator noise predicts RMSE(half) ~ sqrt(2) x RMSE(pooled),
near-zero bias change, and more failing windows for the halves.
  python posthocA116.py ROOT OUT   -> ROOT/analysis/posthoc_stageA_table_noise.json, OUT/<figure>
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def main(root, out):
    root, out = Path(root), Path(out)
    m = json.loads((root / 'analysis' / 'stageA_metrics.json').read_text())
    rows = {}
    for tag, r in m.items():
        if not r.get('capture'):
            continue
        a = r['arms']
        rows[tag] = {k: {'sil_rmse': a[k]['R5a_sil_rmse'], 'sil_bias': a[k]['R5a_sil_bias']['b'], 'R1L_failing': a[k]['R1L']['failing'],
                         'near_bias': a[k]['b_near']} for k in ('PC4', 'J16_4', 'J16_8', 'J16_8h0', 'J16_8h1', 'Q16_4') if k in a}
    ratio = [0.5 * (v['J16_8h0']['sil_rmse'] + v['J16_8h1']['sil_rmse']) / v['J16_8']['sil_rmse'] for v in rows.values()]
    summ = {'note': 'POST HOC, after the frozen Stage A decision; descriptive only',
            'half_over_pooled_sil_rmse_median': float(np.median(ratio)), 'sqrt2': float(np.sqrt(2)),
            'R1L_failing_total': {k: int(sum(v[k]['R1L_failing'] for v in rows.values())) for k in ('J16_4', 'J16_8', 'J16_8h0', 'J16_8h1', 'Q16_4')},
            'sil_bias_abs_max_J16_8': float(max(abs(v['J16_8']['sil_bias']) for v in rows.values())), 'views': rows}
    (root / 'analysis' / 'posthoc_stageA_table_noise.json').write_text(json.dumps(summ, indent=1))
    tags = list(rows)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
    x = np.arange(len(tags))
    for i, (k, c) in enumerate((('PC4', '#3c3c3c'), ('J16_4', '#b35a8c'), ('J16_8', '#6250d6'), ('J16_8h0', '#9d93e8'), ('J16_8h1', '#c7c1f2'))):
        axs[0].bar(x + 0.16 * (i - 2), [100 * rows[t][k]['sil_rmse'] for t in tags], 0.16, color=c, label=k)
        axs[1].bar(x + 0.16 * (i - 2), [rows[t][k]['R1L_failing'] for t in tags], 0.16, color=c, label=k)
    for ax, t_ in zip(axs, ('silhouette relative HDR RMSE (%)', 'R1L failing 5 x 5 windows')):
        ax.set_xticks(x); ax.set_xticklabels(tags, rotation=30, ha='right', fontsize=7); ax.set_title(t_, fontsize=9); ax.legend(fontsize=7)
    fig.suptitle(f'Post hoc (after the frozen Stage A decision): pooled 8x8 sub-bin table vs its two half-sample tables at the capture views; '
                 f'half / pooled silhouette RMSE median {summ["half_over_pooled_sil_rmse_median"]:.2f} (pure noise: 1.41)', fontsize=9)
    out.mkdir(parents=True, exist_ok=True)
    name = 'stageA_posthoc_silhouette_rmse_and_R1L_pooled_vs_half_sample_8x8_tables_bar.png'
    fig.savefig(out / name, dpi=120, bbox_inches='tight'); plt.close(fig)
    man = out / 'figures_manifest.json'
    mm = json.loads(man.read_text()) if man.exists() else {'figures': [], 'skipped': []}
    mm['figures'] = [f for f in mm['figures'] if f['file'] != name] + [{'file': name, 'caption':
        'POST HOC: silhouette relative RMSE (R5a) and R1L failing windows of the joint 16 x 16 x 8 x 8 table (J16_8, n = 64 per slot) and of its two '
        'independent half tables (n = 32), with the dense 4 x 4 (PC4) and the 16 x 16 x 4 x 4 (J16_4, n = 256 per slot) references, at the 8 capture '
        'views. RMSE scaling ~sqrt(2) between half and pooled tables with ~zero bias indicates table (estimator) noise.'}]
    man.write_text(json.dumps(mm, indent=1))
    print(json.dumps({k: summ[k] for k in ('half_over_pooled_sil_rmse_median', 'R1L_failing_total', 'sil_bias_abs_max_J16_8')}))


if __name__ == '__main__':
    main(*sys.argv[1:3])
