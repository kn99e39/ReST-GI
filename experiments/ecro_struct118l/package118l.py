"""WL118L reviewer package (local): figures, index.html and manifest from the copied server results.

    python package118l.py <results_dir> <evaluation_dir>
results_dir = local copy of LabServer69 ~/rest_struct118l/results/primary (arms/*/{stats,strat,gen_times,lights}.json,
patch_attrs.npz, runs/*/{steps.jsonl,result.json}, render/*.npy, verdicts.json, tests.json, chain.log).
"""
import hashlib, html, json, shutil, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms118l as A  # noqa: E402
import decide118l as D  # noqa: E402

INK, MUTED, GRID = '#1f2328', '#59636e', '#d0d7de'
C_COLL, C_OK, C_MIX = '#c4314b', '#1a7f37', '#9a6700'
C_SEED = ('#0969da', '#8250df')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'figure.dpi': 130, 'savefig.bbox': 'tight'})
LABEL = {a: f'{a} {A.NAMES[a]}' for a in A.ARMS}


def jl(p):
    return json.loads(Path(p).read_text())


def series(p):
    return [(r['step'], r['pred_over_target']) for r in map(json.loads, open(p)) if 'pred_over_target' in r]


def tonemap(img, scale):
    x = np.clip(img * scale, 0, None)
    x = x / (1 + x)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def fig_previews(res, out):
    bmw = [a for a in A.BMW_ARMS if (res / 'render' / f'{a}.npy').exists()]
    lr3 = [a for a in A.LR3_ARMS if (res / 'render' / f'{a}.npy').exists()]
    rows = [bmw[:4], bmw[4:], lr3]
    fig, axs = plt.subplots(3, 4, figsize=(12, 5.6))
    for r, arms in enumerate(rows):
        base = 'B0' if r < 2 else 'L0'
        b = np.load(res / 'render' / f'{base}.npy')
        scale = 0.18 / max(float(np.median(b.mean(-1)[b.mean(-1) > 0])), 1e-6)
        for c in range(4):
            ax = axs[r, c]; ax.axis('off')
            if c < len(arms):
                ax.imshow(tonemap(np.load(res / 'render' / f'{arms[c]}.npy'), scale))
                ax.set_title(LABEL[arms[c]], fontsize=8, color=INK)
    fig.suptitle('Scene variants, Mitsuba path render at the scene camera (illustration; one exposure per scene, set on its base)',
                 fontsize=9, color=MUTED)
    fig.savefig(out); plt.close(fig)


def fig_lights(res, out):
    pa = np.load(res / 'arms' / 'B0' / 'patch_attrs.npz')
    objs = jl(res / 'arms' / 'B0' / 'patch_attrs.json')['objects']
    car = np.array([not o['id'].startswith(A.CAR_EXCLUDE_PREFIX) for o in objs])[pa['pobj']]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for ax, a in zip(axs, ('B0', 'B7')):
        L = np.array([p for it in jl(res / 'arms' / a / 'lights.json')['train'][:12] for p in it])
        ax.scatter(pa['pc'][~car, 0], pa['pc'][~car, 2], s=0.2, c=GRID, rasterized=True)
        ax.scatter(pa['pc'][car, 0], pa['pc'][car, 2], s=0.2, c=MUTED, rasterized=True)
        ax.scatter(L[:, 0], L[:, 2], s=14, c=C_SEED[0], edgecolors='white', linewidths=0.6, label='training lights (12 items x 4)')
        ax.set_title(f'{LABEL[a]}: training lights, top view (x, z)', fontsize=9); ax.set_aspect('equal'); ax.set_xlabel('x (m)')
    axs[0].set_ylabel('z (m)'); axs[0].legend(loc='upper right', fontsize=7, frameon=False)
    fig.savefig(out); plt.close(fig)


def fig_gamma(res, arms, ver, out):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(arms))
    for i, a in enumerate(arms):
        st = jl(res / 'arms' / a / 'stats.json')
        g = [r['gamma_star'] for r in st['rows']]
        pr = ver['arms'][a]['probe']
        col = {'COLLAPSE': C_COLL, 'NO_COLLAPSE': C_OK}.get(pr, C_MIX)
        ax.scatter(np.full(len(g), i), g, s=7, c=col, alpha=0.45, linewidths=0)
        ax.plot([i - .3, i + .3], [st['median_gamma_star']] * 2, c=col, lw=2.2, solid_capstyle='round')
    ax.set_yscale('log'); ax.set_xticks(x, [LABEL[a] for a in arms], rotation=35, ha='right', fontsize=7.5)
    for y, t in ((0.5, 'REMOVES threshold 0.5'), (0.1, 'INDUCES threshold 0.1')):
        ax.axhline(y, c=MUTED, lw=0.8, ls='--'); ax.text(-0.45, y * 1.12, t, fontsize=7, color=MUTED, ha='left')
    ax.axvline(len(A.BMW_ARMS) - .5, c=GRID, lw=1)
    ax.set_ylabel('OWN-optimal scale gamma* (p = h0, t = h1)')
    ax.set_title('Loss-level statistic per arm: per validation item (dots) and median (bar); colour = training-probe outcome '
                 '(red collapse, green no collapse, amber mixed)', fontsize=8.5)
    fig.savefig(out); plt.close(fig)


def fig_traj(res, arms, ver, out):
    n = len(arms); cols = 4; rows_ = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows_, cols, figsize=(12, 2.3 * rows_), sharex=True, sharey=True)
    for k, a in enumerate(arms):
        ax = axs.flat[k]
        ax.axvspan(*D.WINDOW, color=GRID, alpha=0.5, lw=0)
        for j, s in enumerate(D.SEEDS):
            p = res / 'runs' / f'{a}_s{s}' / 'steps.jsonl'
            if p.exists():
                st = np.array(series(p))
                ax.plot(st[:, 0], np.clip(st[:, 1], 1e-4, None), c=C_SEED[j], lw=1, label=f'seed {s}')
        ax.set_yscale('log'); ax.axhline(0.2, c=C_COLL, lw=0.7, ls='--'); ax.axhline(0.5, c=C_OK, lw=0.7, ls='--')
        ax.set_title(f"{LABEL[a]}: {ver['arms'][a]['probe']}", fontsize=8)
    for ax in axs.flat[n:]:
        ax.axis('off')
    axs.flat[0].legend(fontsize=7, frameon=False)
    fig.supxlabel('training step (600 of the 24,000-step schedule; grey = rule window 401-600)', fontsize=8, color=MUTED)
    fig.supylabel('prediction / target (train monitor)', fontsize=8, color=MUTED)
    fig.savefig(out); plt.close(fig)


def fig_conc(res, arms, out):
    st = {a: jl(res / 'arms' / a / 'stats.json') for a in arms}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    x = np.arange(len(arms))
    vals = [[st[a]['top_share_median']['0.001'] for a in arms], [st[a]['bin_cv_q_onehalf'][1] for a in arms],
            [st[a]['median_rel_l1_half'][0] for a in arms]]
    titles = ['top-0.1 % slots (ranked on h0): share of h1 energy', 'in-patch across-bin CV of one 128-spp half (median)',
              'half-vs-half rel L1, whole (median over items)']
    for ax, v, t in zip(axs, vals, titles):
        ax.bar(x, v, color=[C_SEED[0] if a.startswith('B') else C_SEED[1] for a in arms], width=0.7)
        ax.set_xticks(x, arms, fontsize=7.5); ax.set_title(t, fontsize=8)
    fig.savefig(out); plt.close(fig)


def fig_strat(res, out, arms=('B0', 'L0')):
    parts = ('material', 'albedo', 'area', 'planarity', 'group')
    fig, axs = plt.subplots(len(arms), len(parts), figsize=(19, 3.1 * len(arms)), gridspec_kw={'wspace': 1.15})
    for r, a in enumerate(arms):
        s = jl(res / 'arms' / a / 'strat.json')
        for c, p in enumerate(parts):
            ax = axs[r, c]; rows = s['partitions'][p]
            ks = sorted(rows, key=lambda k: -rows[k]['loss_half_share'])[:8]
            y = np.arange(len(ks))
            ax.barh(y - 0.2, [rows[k]['loss_half_share'] for k in ks], height=0.38, color=C_COLL, label='OWN loss share at p = h0')
            ax.barh(y + 0.2, [rows[k]['energy_share'] for k in ks], height=0.38, color=MUTED, label='target energy share')
            ax.set_yticks(y, ks, fontsize=7)
            for yy, k_ in zip(y, ks):
                ax.text(1.02, yy, f"rest g* {rows[k_]['gamma_without_median']:.2g}", fontsize=6.5, color=MUTED, va='center',
                        transform=ax.get_yaxis_transform(), clip_on=False)
            ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_title(f'{LABEL[a]}: {p}', fontsize=8)
    axs[0, 0].legend(fontsize=6.5, frameon=False, loc='lower right')
    fig.suptitle('Stratified attribution (validation halves): where the OWN loss of an unbiased predictor sits, and gamma* of the '
                 'scene with that class left out', fontsize=9, color=MUTED)
    fig.savefig(out); plt.close(fig)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def table(head, rows):
    h = ''.join(f'<th>{html.escape(str(x))}</th>' for x in head)
    b = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in r) + '</tr>' for r in rows)
    return f'<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def main(res, ev):
    res, ev = Path(res), Path(ev); ev.mkdir(parents=True, exist_ok=True)
    ver = jl(res / 'verdicts.json')
    arms = [a for a in A.ARMS if (res / 'arms' / a / 'stats.json').exists()]
    figs = {'scene_variant_previews_bmw27_and_lr3.png': lambda o: fig_previews(res, o),
            'bmw27_training_light_positions_b0_vs_b7_top_view.png': lambda o: fig_lights(res, o),
            'own_optimal_scale_gamma_star_by_arm.png': lambda o: fig_gamma(res, arms, ver, o),
            'training_probe_prediction_over_target_by_step_per_arm.png': lambda o: fig_traj(res, arms, ver, o),
            'target_concentration_bin_cv_and_half_noise_by_arm.png': lambda o: fig_conc(res, arms, o),
            'stratified_loss_share_by_patch_class_b0_and_l0.png': lambda o: fig_strat(res, o)}
    for n, f in figs.items():
        f(ev / n)
    st = {a: jl(res / 'arms' / a / 'stats.json') for a in arms}
    rows = []
    for a in arms:
        s, v = st[a], ver['arms'][a]
        rows.append([LABEL[a], f"{s['median_gamma_star']:.4g}", f"{s['median_gamma_star_bin']:.4g}", ' / '.join(v['runs'].values()), v['probe'],
                     ver['verdicts'].get(a, 'base'), f"{s['top_share_median']['0.001']:.3f}", f"{s['bin_cv_q_onehalf'][1]:.2f}",
                     f"{s['median_rel_l1_half'][0]:.3f}", f"{s['median_single_share']:.2f}"])
    t_arms = table(['arm', 'G = median gamma*', 'gamma* bin-mean', 'probe s10202 / s10203', 'probe', 'verdict', 'top-0.1 % share',
                    'bin CV (half)', 'half rel L1', 'single share'], rows)
    t_fam = table(['factor family', 'result'], [[k, v] for k, v in ver['families'].items()])
    tests = jl(res / 'tests.json')
    t_tests = table(['test', 'result'], [[k, 'PASS' if v['pass'] else 'FAIL'] for k, v in tests['tests'].items()])
    body = f"""<h1>WL118L — Scene-structure attribution of the BMW27 ECRO training collapse</h1>
<p class=m>Suffix of WL118B / WL118C / WL118D. Frozen protocol, LabServer69 RTX 3090. Baseline reproduced: <b>{ver['baseline_reproduced']}</b>.</p>
<h2>Factor families</h2>{t_fam}
<h2>Arms</h2>{t_arms}
<h2>Scene variants</h2><img src="scene_variant_previews_bmw27_and_lr3.png">
<img src="bmw27_training_light_positions_b0_vs_b7_top_view.png">
<h2>Loss-level statistic</h2><img src="own_optimal_scale_gamma_star_by_arm.png">
<h2>Training probes</h2><img src="training_probe_prediction_over_target_by_step_per_arm.png">
<h2>Target structure</h2><img src="target_concentration_bin_cv_and_half_noise_by_arm.png">
<h2>Stratified attribution</h2><img src="stratified_loss_share_by_patch_class_b0_and_l0.png">
<h2>Focused tests</h2>{t_tests}
<h2>Rules</h2><pre>{html.escape(D.__doc__)}</pre>"""
    css = ('body{font-family:Segoe UI,Arial,sans-serif;max-width:1200px;margin:24px auto;color:#1f2328;font-size:13px}'
           'img{max-width:100%;margin:8px 0;page-break-inside:avoid}table{border-collapse:collapse;margin:8px 0;font-size:11.5px}'
           'td,th{border:1px solid #d0d7de;padding:3px 7px;text-align:left}th{background:#f6f8fa}.m{color:#59636e}'
           'pre{font-size:10px;white-space:pre-wrap;background:#f6f8fa;padding:8px}h2{page-break-before:auto;margin-top:22px}')
    (ev / 'index.html').write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL118L</title><style>{css}</style></head>'
                                   f'<body>{body}</body></html>', encoding='utf-8')
    for f in ('verdicts.json', 'tests.json'):
        shutil.copy2(res / f, ev / f)
    stats_all = {a: {k: v for k, v in st[a].items() if k != 'rows'} for a in arms}
    (ev / 'stats_by_arm.json').write_text(json.dumps(stats_all, indent=1))
    strat_all = {a: jl(res / 'arms' / a / 'strat.json') for a in arms if (res / 'arms' / a / 'strat.json').exists()}
    (ev / 'strat_by_arm.json').write_text(json.dumps(strat_all, indent=1))
    man = {'batch': 'WL118L', 'source_results': 'LabServer69 ~/rest_struct118l/results/primary (local copy results/struct118l/primary)',
           'files': {p.name: sha(p) for p in sorted(ev.iterdir()) if p.is_file() and p.name != 'manifest.json'}}
    (ev / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('package written', ev)


if __name__ == '__main__':
    main(*sys.argv[1:3])
