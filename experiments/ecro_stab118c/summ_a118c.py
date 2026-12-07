"""WL118C Stage A summary: per-run collapse / dead-state / recovery classification (protocol definitions), dynamics read-outs at
fixed steps, and figures with readable names.

    python summ_a118c.py <stageA results dir> <out dir>
"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEPS_AT = (1, 40, 55, 65, 75, 90, 150, 300, 600, 1000)
LABEL = {
    'A1_bmw128_s10202': 'BMW27 128 items seed 10202', 'A1_bmw128_s10203': 'BMW27 128 items seed 10203', 'A1_bmw128_s10208': 'BMW27 128 items seed 10208',
    'A1_bmw12_s10202': 'BMW27 12 items (WL118B probe set)', 'A1_bmw128_k1_s10202': 'BMW27 128 items, original target units',
    'A1_lr3_128_s10202': 'LR3 128 items seed 10202', 'A1_lr3_128_s10203': 'LR3 128 items seed 10203', 'A1_lr3_128_s10208': 'LR3 128 items seed 10208',
    'A1_lr3_12_s10202': 'LR3 12 items seed 10202', 'A1_lr3_12_s10203': 'LR3 12 items seed 10203', 'A1_lr3_12_s10208': 'LR3 12 items seed 10208',
    'A1_lr3_128_krule_s10202': 'LR3 128 items, k-rule target units',
    'D_bmw_scalefree': 'BMW27 diag: loss at optimal output scale', 'D_bmw_headrms': 'BMW27 diag: heads read RMS-normalised tokens',
    'D_bmw_trunkfrozen': 'BMW27 diag: trunk frozen', 'D_bmw_nogm': 'BMW27 diag: no per-round global mean', 'D_bmw_nomsg': 'BMW27 diag: no relation message',
    'D_bmw_adamreset90': 'BMW27 diag: fresh Adam at step 90', 'D_bmw_adamreset65': 'BMW27 diag: fresh Adam at step 65'}


def load(rd):
    rows = [json.loads(l) for l in open(rd / 'steps.jsonl')]
    return rows, json.loads((rd / 'result.json').read_text()) if (rd / 'result.json').exists() else {}


def classify(rows):
    st = np.array([r['step'] for r in rows]); pt = np.array([r['pred_over_target'] for r in rows])
    after = st > 25
    hist = False
    lo = np.where(after & (pt < 0.05))[0]
    if len(lo):
        hist = not (pt[lo[0]:] > 0.2).any()
    last = rows[-200:]
    c_sig = float(np.median([r['pre_c'][6] for r in last])); q20 = float(np.median([r['pre_Q'][5] for r in last]))
    dead = bool(hist and (c_sig < 1e-3 or q20 > 0.5))
    rec = False
    if len(lo):
        rec = bool((pt[lo[0]:] > 0.2).any() and np.median(pt[-100:]) > 0.2)
    w = (st >= 25) & (st <= 300)
    tr = np.array([r['t3_rms'] for r in rows])
    gam = np.array([r['gamma_star'] for r in rows])
    up = st[(st > 25) & (gam > 1)]
    return {'historical_collapse': bool(hist), 'dead_output_state': dead, 'recovered': rec,
            'dip_depth_min_pt_25_300': float(pt[w].min()) if w.any() else None, 'dip_step': int(st[w][pt[w].argmin()]) if w.any() else None,
            'peak_trunk_rms': float(tr.max()), 'peak_trunk_step': int(st[tr.argmax()]), 'last100_median_pt': float(np.median(pt[-100:])),
            'last200_median_c_sigmoid': c_sig, 'last200_median_Q_frac_below_m20': q20,
            'first_step_gamma_star_above_1': int(up[0]) if len(up) else None,
            'min_gamma_star_25_300': float(gam[w].min()) if w.any() else None,
            'monitor_last': next((r['monitor_rel_l1'] for r in reversed(rows) if 'monitor_rel_l1' in r), None)}


def at(rows, s, key):
    for r in rows:
        if r['step'] == s:
            v = r
            try:
                for k in key.split('/'):
                    v = v[k] if isinstance(v, dict) else v[int(k)]
            except (KeyError, IndexError, TypeError):
                return None                      # e.g. no Adam state for frozen trunk parameters
            return v
    return None


def main(rdir, out):
    rdir, out = Path(rdir), Path(out); out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for rd in sorted(p for p in rdir.iterdir() if p.is_dir() and (p / 'steps.jsonl').exists()):
        rows, res = load(rd)
        runs[rd.name] = (rows, res)
    summ = {}
    for n, (rows, res) in runs.items():
        c = classify(rows)
        c['status'] = res.get('status'); c['k'] = res.get('k'); c['seconds'] = res.get('seconds'); c['peak_mib'] = res.get('peak_mib')
        c['at'] = {s: {k: at(rows, s, k) for k in ('pred_over_target', 'single_over_t2', 'global_over_th', 'gamma_star', 'alpha_star', 'beta_star',
                                                   't1_rms', 't2_rms', 't3_rms', 'd0_rms', 'd1_rms', 'd2_rms', 'm2_rms', 'gm2_rms', 'gt2_rms',
                                                   'c2_t', 'c2_m', 'c2_gm', 'gnorm_pre', 'pre_c/0', 'pre_c/6', 'pre_Q/0', 'pre_Q/5',
                                                   'adam/upd/1', 'adam/head_Q/1', 'adam/head_c/1', 'upd/upd/1', 'upd/head_c/1')} for s in STEPS_AT}
        summ[n] = c
    for f in sorted(rdir.glob('auth_lr3_*.json')):
        summ.setdefault('_authentication', {})[f.stem] = json.loads(f.read_text())
    (out / 'stageA_summary.json').write_text(json.dumps(summ, indent=1))

    def plot(names, key, fname, title, ylab, logy=True, xmax=1000, hline=None):
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for n in names:
            if n not in runs:
                continue
            rows = runs[n][0]
            x = [r['step'] for r in rows if key in r]; y = [r[key] for r in rows if key in r]
            ax.plot(x, y, lw=1.2, label=LABEL.get(n, n), color=('C3' if 'bmw' in n else 'C0') if len(names) <= 2 else None)
        if logy:
            ax.set_yscale('log')
        if hline is not None:
            ax.axhline(hline, color='k', lw=.6, ls='--')
        ax.set_xlim(0, xmax); ax.set_xlabel('training step'); ax.set_ylabel(ylab); ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out / fname, dpi=130); plt.close(fig)

    base = [n for n in runs if n.startswith('A1_')]
    diag = ['A1_bmw128_s10202'] + [n for n in runs if n.startswith('D_')]
    plot(base, 'pred_over_target', 'bmw27_and_lr3_baseline_prediction_over_target_by_step.png',
         'Baseline generator, VDEN recipe: summed prediction / summed target of the step\'s training item', 'prediction / target', hline=0.05)
    plot(base, 't3_rms', 'bmw27_and_lr3_baseline_last_round_trunk_feature_rms_by_step.png',
         'Baseline generator: RMS of the token features after the third message round', 'trunk RMS (round 3)', logy=False, xmax=400)
    plot(base, 'gamma_star', 'bmw27_and_lr3_baseline_loss_optimal_common_output_scale_by_step.png',
         'Loss-optimal common output scale gamma* (below 1: the OWN loss pulls all outputs down)', 'gamma*', xmax=400, hline=1.0)
    plot(diag, 'pred_over_target', 'bmw27_diagnostic_arms_prediction_over_target_by_step.png',
         'BMW27 (128 items, seed 10202): baseline vs single-change diagnostic arms', 'prediction / target', xmax=1000, hline=0.05)
    plot(diag, 't3_rms', 'bmw27_diagnostic_arms_last_round_trunk_feature_rms_by_step.png',
         'BMW27 diagnostic arms: trunk RMS after round 3', 'trunk RMS (round 3)', logy=True, xmax=600)
    # Adam restoring ratio
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, n in zip(axs, ('A1_bmw128_s10202', 'A1_lr3_128_s10202')):
        if n not in runs:
            continue
        rows = runs[n][0]
        for mn in ('upd', 'msg', 'glb', 'head_c', 'head_a', 'head_Q', 'head_P'):
            x = [r['step'] for r in rows if 'adam' in r and mn in r['adam']]; y = [r['adam'][mn][1] for r in rows if 'adam' in r and mn in r['adam']]
            ax.plot(x, y, lw=1, label=mn)
        ax.set_yscale('log'); ax.set_xlim(0, 600); ax.set_title(LABEL[n] + ': ||g|| / ||sqrt(v_hat)|| per module', fontsize=9); ax.set_xlabel('training step')
        ax.axvline(75, color='k', lw=.5, ls=':')
    axs[0].set_ylabel('current gradient / Adam second-moment RMS'); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'bmw27_vs_lr3_adam_current_gradient_over_second_moment_by_module.png', dpi=130); plt.close(fig)
    # per-term gradients on the shared trunk
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for j, n in enumerate(('A1_bmw128_s10202', 'A1_lr3_128_s10202')):
        if n not in runs:
            continue
        rows = [r for r in runs[n][0] if 'tg_trunk' in r]
        x = [r['step'] for r in rows]
        for i, lab in enumerate(('whole', 'single', 'global')):
            axs[0, j].plot(x, [r['tg_trunk']['norm_whole_single_global'][i] for r in rows], lw=1, label=lab)
        for k_, lab in (('cos_ws', 'whole vs single'), ('cos_wg', 'whole vs global'), ('cos_sg', 'single vs global')):
            axs[1, j].plot(x, [r['tg_trunk'][k_] for r in rows], lw=1, label=lab)
        axs[0, j].set_yscale('log'); axs[0, j].set_title(LABEL[n] + ': per-term gradient norm on the trunk', fontsize=9)
        axs[1, j].set_title('cosine between per-term trunk gradients', fontsize=9); axs[1, j].set_xlim(0, 400); axs[1, j].set_xlabel('training step')
        axs[0, j].legend(fontsize=7); axs[1, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'bmw27_vs_lr3_per_loss_term_trunk_gradient_norm_and_cosine.png', dpi=130); plt.close(fig)
    # head saturation
    fig, ax = plt.subplots(figsize=(10, 5))
    for n, col in (('A1_bmw128_s10202', 'C3'), ('A1_lr3_128_s10202', 'C0')):
        if n not in runs:
            continue
        rows = runs[n][0]
        for h, ls in (('c', '-'), ('Q', '--')):
            ax.plot([r['step'] for r in rows], [r['pre_' + h][5] for r in rows], color=col, ls=ls, lw=1.1, label=f'{LABEL[n]}: head {h}')
    ax.set_xlim(0, 1000); ax.set_xlabel('training step'); ax.set_ylabel('fraction of pre-activations below -20')
    ax.set_title('Head saturation: fraction of softplus pre-activations below -20 (gradient factor < 2e-9)', fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'bmw27_vs_lr3_head_preactivation_saturation_fraction.png', dpi=130); plt.close(fig)
    print(json.dumps({n: {k: v for k, v in c.items() if k != 'at'} for n, c in summ.items() if not n.startswith('_')}, indent=0)[:6000])


if __name__ == '__main__':
    main(*sys.argv[1:])
