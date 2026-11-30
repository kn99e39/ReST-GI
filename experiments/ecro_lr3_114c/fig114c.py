"""WL114C reviewer figures (plain descriptive names; residual maps on one absolute shared scale over all outputs of the batch).
  python fig114c.py ROOT OUT_EVAL_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS = (10202, 10203, 10208)
LS = {10202: '-', 10203: '--', 10208: ':'}
COL = {'D6': '#c06c3e', 'F': '#2f6db5'}


def ldr(x):
    return np.clip(np.asarray(x, np.float64), 0, 1) ** (1 / 2.2)


def main(root, out):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    srv = root / 'server'; res = json.loads((root / 'analysis' / 'wl114c_metrics.json').read_text())
    recs = [r for r in ('VDEN', 'VLR') if (srv / r).exists()]
    runs = {}
    for r in recs:
        for s in SEEDS:
            for d in ('D6', 'F'):
                o = srv / r / f'{d}_{s}'
                if (o / 'training.json').exists():
                    runs[(r, d, s)] = (json.loads((o / 'training.json').read_text()), [json.loads(l) for l in open(o / 'steps.jsonl')])
    written = []
    for r in recs:
        rr = {k: v for k, v in runs.items() if k[0] == r}
        if not rr:
            continue
        # 1 loss + validation, 2 prediction / target
        fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
        for (_, d, s), (t, st) in rr.items():
            sp = [x['step'] for x in st]; lab = f'{"D6" if d == "D6" else "full depth"} seed {s}'
            ax[0].semilogy(sp, [sum(x['losses']) for x in st], color=COL[d], ls=LS[s], lw=.8, label=lab)
            ax[1].plot([v['step'] for v in t['val_history']], [v['whole_rel_l1'] for v in t['val_history']], color=COL[d], ls=LS[s], marker='.', label=lab)
            ax[2].semilogy(sp, [max(x['pred_over_target'], 1e-12) for x in st], color=COL[d], ls=LS[s], lw=.8, label=lab)
        ax[0].set_title('training loss (OWN, this recipe; not comparable across recipes)'); ax[1].set_title('validation whole relative L1 (own-depth targets)')
        ax[2].set_title('prediction / target (training item, sum)'); ax[1].axhline(0.99, color='k', lw=.6, ls='--'); ax[1].set_ylim(0, 1.05)
        for a in ax:
            a.set_xlabel('training step')
        ax[1].legend(fontsize=8)
        fig.suptitle(f'WL114C Living Room 3 ECRO training, recipe {r}: loss, validation and prediction / target for D6 and full-depth arms, 3 seeds')
        fig.tight_layout(); n = f'living_room_3_ECRO_{r}_training_loss_validation_and_prediction_ratio.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
        # 3 heads
        fig, ax = plt.subplots(2, 4, figsize=(20, 7.5))
        for (_, d, s), (t, st) in rr.items():
            sp = [x['step'] for x in st]
            for j, k in enumerate(('c', 'a', 'Q', 'P')):
                ax[0, j].plot(sp, [x[k][2] for x in st], color=COL[d], ls=LS[s], lw=.8)
                ax[1, j].plot(sp, [x[k][3] for x in st], color=COL[d], ls=LS[s], lw=.8)
        for j, k in enumerate(('c', 'a', 'Q', 'P')):
            ax[0, j].set_title(f'head {k}: fraction of outputs < 1e-6'); ax[1, j].set_title(f'head {k}: mean final pre-activation (softplus input)')
            ax[1, j].set_xlabel('training step'); ax[0, j].set_ylim(-.02, 1.02)
        fig.suptitle(f'WL114C Living Room 3 ECRO, recipe {r}: softplus factor-head statistics (orange D6, blue full depth; line style = seed)')
        fig.tight_layout(); n = f'living_room_3_ECRO_{r}_softplus_head_statistics.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
        # 4 gradients / updates, 5 loss shares
        fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
        for (_, d, s), (t, st) in rr.items():
            sp = [x['step'] for x in st]
            ax[0].semilogy(sp, [max(x['gnorm_pre'], 1e-12) for x in st], color=COL[d], ls=LS[s], lw=.7)
            ax[1].semilogy(sp, [max(x['update_rel'], 1e-14) for x in st], color=COL[d], ls=LS[s], lw=.7)
            ax[2].plot(sp, [x['loss_share']['zero'] for x in st], color=COL[d], ls=LS[s], lw=.7)
            ax[3].plot(sp, [x['loss_share']['low_positive'] for x in st], color=COL[d], ls=LS[s], lw=.7)
        ax[0].axhline(10, color='k', lw=.6, ls='--')
        for a, tt in zip(ax, ('pre-clip gradient norm (clip 10 dashed; post-clip = min)', 'relative parameter update per step', 'loss share of zero-target cells',
                              'loss share of low-positive cells (per-light bottom quartile)')):
            a.set_title(tt, fontsize=10); a.set_xlabel('training step')
        fig.suptitle(f'WL114C Living Room 3 ECRO, recipe {r}: gradients, updates and loss composition')
        fig.tight_layout(); n = f'living_room_3_ECRO_{r}_gradients_updates_and_loss_shares.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
        # 5b validation category errors over training
        fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
        for (_, d, s), (t, st) in rr.items():
            vh = t['val_history']; vs = [v['step'] for v in vh]
            ax[0].plot(vs, [v['categories']['SD']['pred_frac_of_total'] * 100 for v in vh], color=COL[d], ls=LS[s], marker='.')
            ax[1].plot(vs, [v['categories']['FZ']['pred_frac_of_total'] * 100 for v in vh], color=COL[d], ls=LS[s], marker='.')
            ax[2].plot(vs, [v['categories']['LP']['rel_l1'] for v in vh], color=COL[d], ls=LS[s], marker='.')
            ax[3].plot(vs, [v['categories']['BR']['rel_l1'] for v in vh], color=COL[d], ls=LS[s], marker='.')
        for a, tt in zip(ax, ('predicted energy in structurally dark cells (% of total target)', 'predicted energy in other zero-target cells (%)',
                              'low-positive cells: relative L1', 'bright cells (top decile): relative L1')):
            a.set_title(tt, fontsize=10); a.set_xlabel('training step')
        fig.suptitle(f'WL114C Living Room 3 ECRO, recipe {r}: validation error by target category during training (2 x 128-spp targets include sampling noise)')
        fig.tight_layout(); n = f'living_room_3_ECRO_{r}_validation_error_by_target_category.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
    # 6/7/8 renders, residuals, dark crops
    mp = np.load(root / 'analysis' / 'wl114c_maps.npz'); rec = res['comparison_recipe']
    tiles = [('Ref-7 (6 events)', mp['ref7_gi']), ('Ref-65 (full depth)', mp['ref65_gi']), ('D6 oracle table', mp['oracle_D6']), ('full-depth oracle table', mp['oracle_F'])]
    if 'HIST_B' in mp.files:
        tiles.append(('WL114A full-depth learned (seed 10203, original recipe)', mp['HIST_B']))
    for s in SEEDS:
        for d, nm in (('D6', 'D6 learned'), ('F', 'full-depth learned')):
            k = f'{rec}_{d}_{s}'
            if k in mp.files:
                tiles.append((f'{nm} {rec} seed {s}', mp[k]))
    nc = 4; nr = int(np.ceil(len(tiles) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(5 * nc, 3 * nr))
    for a, (tt, im) in zip(ax.ravel(), tiles):
        a.imshow(ldr(im)); a.set_title(tt, fontsize=9); a.axis('off')
    for a in ax.ravel()[len(tiles):]:
        a.axis('off')
    fig.suptitle(f'WL114C Living Room 3, scene area light: global illumination (GI = e2 + HIGH), references, oracles and learned arms ({rec}), LDR gamma 2.2')
    fig.tight_layout(); n = 'living_room_3_gi_references_oracles_and_learned_D6_vs_full_depth.png'; fig.savefig(out / n, dpi=90); plt.close(fig); written.append(n)
    res_t = [(tt, im - mp['ref65_gi']) for tt, im in tiles if not tt.startswith('Ref-65')]
    scale = max(float(np.abs(r_.mean(-1)).max()) for _, r_ in res_t)
    nr = int(np.ceil(len(res_t) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(5 * nc, 3 * nr))
    for a, (tt, r_) in zip(ax.ravel(), res_t):
        h = a.imshow(r_.mean(-1), cmap='RdBu_r', vmin=-scale, vmax=scale); a.set_title(tt + ' - Ref-65', fontsize=9); a.axis('off')
    for a in ax.ravel()[len(res_t):]:
        a.axis('off')
    fig.colorbar(h, ax=ax.ravel().tolist(), shrink=.6, label='signed HDR GI residual vs Ref-65 (RGB mean), shared absolute scale')
    fig.suptitle('WL114C Living Room 3: signed HDR GI residual vs Ref-65, one shared absolute scale over all panels')
    n = 'living_room_3_gi_signed_hdr_residual_vs_ref65_shared_scale.png'; fig.savefig(out / n, dpi=90); plt.close(fig); written.append(n)
    dark = mp['dark']; H, W = dark.shape; best = (0, 0, 0)
    for y in range(0, H - 96, 8):
        for x in range(0, W - 128, 8):
            c = int(dark[y:y + 96, x:x + 128].sum())
            if c > best[0]:
                best = (c, y, x)
    _, y0, x0 = best; ex = 0.5 / max(float(mp['ref65_gi'][dark].mean()), 1e-6)
    fig, ax = plt.subplots(int(np.ceil(len(tiles) / nc)), nc, figsize=(4.2 * nc, 3.4 * int(np.ceil(len(tiles) / nc))))
    for a, (tt, im) in zip(ax.ravel(), tiles):
        a.imshow(ldr(im[y0:y0 + 96, x0:x0 + 128] * ex)); a.contour(dark[y0:y0 + 96, x0:x0 + 128], levels=[.5], colors='lime', linewidths=.5)
        a.set_title(tt, fontsize=8); a.axis('off')
    for a in ax.ravel()[len(tiles):]:
        a.axis('off')
    fig.suptitle(f'WL114C Living Room 3: darkest-region crop (rows {y0}-{y0 + 95}, cols {x0}-{x0 + 127}), exposure x{ex:.1f} for all panels; green = dark-pixel set (lowest 10 % of Ref-65 GI)')
    fig.tight_layout(); n = 'living_room_3_gi_dark_region_crop_references_vs_learned.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
    # 9 regional errors
    regs = ['full_frame'] + [k for k in res['vs_Ref65'][next(iter(res['vs_Ref65']))] if k != 'full_frame']
    keys = [k for k in res['vs_Ref65'] if k.startswith(rec + '_') or k in ('HIST_B', 'oracle_F', 'oracle_D6')]
    fig, ax = plt.subplots(figsize=(16, 5)); w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(regs)) + i * w, [res['vs_Ref65'][k][r_]['ldr_rmse'] for r_ in regs], w, label=k)
    ax.set_xticks(np.arange(len(regs)) + 0.4); ax.set_xticklabels(regs); ax.set_ylabel('GI LDR RMSE vs Ref-65'); ax.set_yscale('log'); ax.legend(fontsize=7, ncol=3)
    ax.set_title('WL114C Living Room 3: GI LDR RMSE vs Ref-65 by region (D6 arms carry the 6-event truncation)')
    fig.tight_layout(); n = 'living_room_3_gi_error_by_region_learned_arms_and_oracles.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
    # 5c probe-level category errors
    dk = json.loads((root / 'dark.json').read_text())['models']
    cats = ['SD', 'FZ', 'LP', 'MID', 'BR']; ks = [k for k in dk]
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.8)); w = 0.8 / len(ks)
    for i, k in enumerate(ks):
        c = dk[k]['probe']['categories']
        ax[0].bar(np.arange(2) + i * w, [c['SD']['pred_frac_of_total'] * 100, c['FZ']['pred_frac_of_total'] * 100], w, label=k)
        ax[1].bar(np.arange(3) + i * w, [c[x].get('rel_l1', np.nan) for x in ('LP', 'MID', 'BR')], w, label=k)
    ax[0].set_xticks(np.arange(2) + .4); ax[0].set_xticklabels(['structurally dark cells', 'other zero cells']); ax[0].set_ylabel('predicted energy, % of total target')
    ax[1].set_xticks(np.arange(3) + .4); ax[1].set_xticklabels(['low-positive', 'middle', 'bright']); ax[1].set_ylabel('relative L1 vs 2 x 2048-spp probe target')
    ax[1].legend(fontsize=7, ncol=2)
    fig.suptitle('WL114C Living Room 3: zero / low / positive target error on 16 higher-precision probe lights (own-depth targets)')
    fig.tight_layout(); n = 'living_room_3_ECRO_zero_low_positive_target_error_on_probe_lights.png'; fig.savefig(out / n, dpi=100); plt.close(fig); written.append(n)
    json.dump({'figures': written, 'residual_scale': scale, 'dark_crop': [int(y0), int(x0)]}, open(out / 'figures.json', 'w'), indent=1)
    print('FIGURES', len(written))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
