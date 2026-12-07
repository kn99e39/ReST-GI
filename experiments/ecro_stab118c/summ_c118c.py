"""WL118C Stage C figures and table (descriptive; the gate itself is gate118c.py on the server).

    python summ_c118c.py <stageCD results dir> <out dir>
"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS = (10202, 10203, 10208)
SC = {'bmw': 'BMW27', 'lr3': 'LR3'}


def load(rd):
    if not (rd / 'steps.jsonl').exists():
        return None, None
    rows = [json.loads(l) for l in open(rd / 'steps.jsonl')]
    res = json.loads((rd / 'result.json').read_text()) if (rd / 'result.json').exists() else None
    return rows, res


def main(rdir, out):
    rdir, out = Path(rdir), Path(out); out.mkdir(parents=True, exist_ok=True)
    runs = {p.name: load(p) for p in rdir.iterdir() if p.is_dir() and p.name.startswith(('CAND_', 'BASE_'))}
    col = {10202: 'C0', 10203: 'C1', 10208: 'C2'}

    def series(rows, key):
        x, y = [], []
        for r in rows:
            v = r
            try:
                for k in key.split('/'):
                    v = v[k] if isinstance(v, dict) else v[int(k)]
            except (KeyError, IndexError, TypeError):
                continue
            x.append(r['step']); y.append(v)
        return np.array(x), np.array(y, float)

    def smooth(y, w=9):
        if len(y) <= w:
            return y
        yp = np.pad(y, (w // 2, w // 2), mode='edge')                      # edge padding: no artificial drop at the ends
        return np.convolve(yp, np.ones(w) / w, mode='valid')

    for sc in SC:
        specs = [('pred_over_target', 'prediction / target (whole)', True), ('single_over_t2', 'single / its target', True),
                 ('global_over_th', 'global / its target', True), ('t3_rms', 'trunk RMS after round 3', True),
                 ('own_scale/gamma_star', 'OWN-loss optimal common scale gamma*', True), ('dead_Q', 'fraction of Q-head outputs < 1e-6', False)]
        fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
        for ax, (key, lab, logy) in zip(axs.flat, specs):
            for s in SEEDS:
                for arm, ls in (('CAND', '-'), ('BASE', ':')):
                    rows = (runs.get(f'{arm}_{sc}_s{s}') or (None,))[0]
                    if rows is None:
                        continue
                    k_ = key if not (arm == 'BASE' and key.startswith('own_scale')) else 'gamma_star'
                    x, y = series(rows, k_)
                    if len(x):
                        ax.plot(x, smooth(y) if key != 'dead_Q' else y, ls=ls, color=col[s], lw=1.1,
                                label=f"{'PRD candidate' if arm == 'CAND' else 'OWN baseline'} seed {s}")
            if logy:
                ax.set_yscale('log')
            if key in ('pred_over_target', 'single_over_t2', 'global_over_th', 'own_scale/gamma_star'):
                ax.axhline(1, color='k', lw=.5, ls='--')
            ax.set_title(lab, fontsize=10); ax.set_xlabel('training step'); ax.set_xlim(0, 3000)
        axs[0, 0].legend(fontsize=7, ncol=2)
        fig.suptitle(f'{SC[sc]}, Stage C (3,000 steps of the 24,000-step schedule): PRD candidate (solid) vs unchanged OWN baseline (dotted), k = 1', fontsize=11)
        fig.tight_layout(); fig.savefig(out / f'{SC[sc].lower()}_stage_c_training_dynamics_prd_candidate_vs_own_baseline.png', dpi=120); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    for i, sc in enumerate(SC):
        for j, comp in enumerate(('whole', 'single', 'global')):
            ax = axs[i, j]
            for s in SEEDS:
                for arm, ls in (('CAND', '-'), ('BASE', ':')):
                    res = (runs.get(f'{arm}_{sc}_s{s}') or (None, None))[1]
                    if not res:
                        continue
                    vh = res['val_history']
                    ax.plot([h['step'] for h in vh], [h['rel_l1_whole_single_global'][j] for h in vh], ls=ls, color=col[s], marker='o', ms=3,
                            label=f"{'PRD' if arm == 'CAND' else 'OWN'} {s}")
            ax.axhline(1.0, color='k', lw=.6, ls='--')
            ax.set_title(f'{SC[sc]} dev validation rel L1, {comp} (zero output = 1)', fontsize=10); ax.set_xlabel('training step')
        axs[i, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / 'stage_c_dev_validation_rel_l1_by_component_prd_vs_own.png', dpi=120); plt.close(fig)

    tab = {}
    for n, (rows, res) in sorted(runs.items()):
        if not res:
            continue
        vh = res['val_history']
        tab[n] = {'status': res['status'], 'last_step': res['last_step'], 'seconds': res['seconds'], 'peak_mib': res['peak_mib'],
                  'last_val': vh[-1] if vh else None, 's_per_step': res['seconds'] / max(res['last_step'], 1)}
    (out / 'stage_c_runs_summary.json').write_text(json.dumps(tab, indent=1))
    for n, v in tab.items():
        lv = v['last_val']
        print(f"{n:18s} {v['status']:14s} {v['last_step']:5d} {v['s_per_step']:.2f} s/step", lv and [round(x, 3) for x in lv['rel_l1_whole_single_global']],
              lv and [round(x, 3) for x in lv['pred_over_target_whole_single_global']])


if __name__ == '__main__':
    main(*sys.argv[1:])
