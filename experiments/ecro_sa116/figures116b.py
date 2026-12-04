"""WL116B reviewer figures -> OUT (evaluation/116B). Reads results only; readable file names; absolute residual maps on ONE shared absolute
scale over every residual map of WL116B (sqrt colour map with a real-unit colour bar). Reuses figures116.fig_stageA / fig_stageB (Stage A / B
summaries of the frozen WL116 analyses) and adds the WL116B precision ladder, the Stage B rule quantities, the s5 components, the post hoc
matched-noise transfer null, reference / prediction / residual panels and the GPU resource accounting. Image loading runs in a process pool.

  python figures116b.py ROOT OUT
"""
import csv, json, math, sys
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures116 as F  # noqa: E402

LADDER = ('hat2x1', 'hat3x1', 'hat2x2', 'pcs2', 'hat5x1', 'hat3x2', 'hat3x3', 'hat5x3', 'pcs4')
JN = {'hat2x1': 2, 'hat3x1': 3, 'hat2x2': 4, 'pcs2': 4, 'hat5x1': 5, 'hat3x2': 6, 'hat3x3': 9, 'hat5x3': 15, 'pcs4': 16}
PROBES = ('F0', 'F2', 'SEQ_A_lift_3', 'SEQ_C_independent_1')
PCOL = {'F0': '#2a78d6', 'F2': '#e34948', 'SEQ_A_lift_3': '#1baf7a', 'SEQ_C_independent_1': '#eda100'}
IMG_VIEWS = ('F0_V0', 'F2_W1', 'F2_W2', 'SEQ_C_independent_1_W0')
IMG_ARMS = ('CARA8', 'CMP_hat5x1', 'CMP_hat5x3', 'CMP_pcs4')
NAMES = {'CARA8': 'CARA8 (explicit 8x8 sub-bins, reference arm)', 'CMP_hat5x1': 'CARM hat5x1 (J = 5)', 'CMP_hat5x3': 'CARM hat5x3 (J = 15)',
         'CMP_pcs4': 'CARM pcs4 (J = 16)'}
save, made, skipped = F.save, F.made, F.skipped


def rd(p):
    return F.rd(p)


# ------------------------------------------------------------------------------------------------------------ Stage A precision ladder
def fig_precision(root, out):
    lim = {'P2': 0.005, 'P3': 0.003}
    fig, axs = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    a2 = rd(root / 'analysis' / 'precision_a2_n2048.json'); a4 = rd(root / 'analysis' / 'precision_a2_n4096.json')
    if not a2:
        skipped.append('precision'); plt.close(fig); return
    tags = sorted(v for v in a2['views'] if a2['views'][v].get('contact_valid'))
    x = {t: i for i, t in enumerate(tags)}

    def ratios(v):
        return {'P1': v['P1_sil_noise_rmse'] / v['P1_limit_half'], 'P2': v['P2_window_noise_sd_p99'] / lim['P2'],
                'P3': v['P3_max_half_bias_diff'] / lim['P3']}
    for N, P, mk in ((2048, a2, 'o'), (4096, a4, 's')):
        if not P:
            continue
        for arm, col in (('J16_8', '#6250d6'), ('CARA8', '#0f7a52')):
            pts = [(x[t], ratios(P['views'][t][arm])) for t in P['views'] if t in x and arm in P['views'][t]]
            for ax, k in zip(axs, ('P1', 'P2', 'P3')):
                ax.scatter([p[0] + (0.15 if arm == 'CARA8' else -0.15) for p in pts], [p[1][k] for p in pts], marker=mk, s=22 if N == 2048 else 30,
                           facecolors='none' if N == 2048 else col, edgecolors=col, label=f'{arm} at {N:,} samples per slot')
    titles = {'P1': 'P1: silhouette table-noise RMSE / (0.5 x 1.10 x PC4 silhouette RMSE)', 'P2': 'P2: p99 R1L-window noise SD / 0.5 %',
              'P3': 'P3: max |half-table bias difference| / 2 / 0.3 %'}
    for ax, k in zip(axs, ('P1', 'P2', 'P3')):
        ax.axhline(1, color='#b00', lw=0.9, ls='--'); ax.set_ylabel('ratio to frozen limit'); ax.set_title(titles[k], fontsize=9)
    axs[0].legend(fontsize=7, ncol=4)
    axs[2].set_xticks(range(len(tags))); axs[2].set_xticklabels(tags, rotation=75, fontsize=6)
    fig.suptitle('Stage A2 oracle precision per contact-valid SELECTION view (ratio <= 1 qualifies; F0 / F3 views re-measured at 4,096)', fontsize=10)
    save(fig, out, 'stageA_oracle_precision_P1_P2_P3_ratio_to_frozen_limit_per_selection_view_at_2048_and_4096_samples_dots.png',
         'Precision rules P1-P3 for the explicit joint table J16_8 and the CAR-blend form CARA8, from the two parity half tables of the same level, '
         'at every contact-valid SELECTION view: open markers 2,048 samples per slot (all 48 views), filled squares 4,096 (the 16 contact-valid views '
         'of the F0 / F3 geometries, the only ones with an unqualified view at 2,048). Red dashed: the frozen limit.')


# ------------------------------------------------------------------------------------------------------------ Stage B rule quantities
def fig_rule_quantities(root, out):
    dec = rd(root / 'analysis' / 'stageB_decision.json')
    if not dec:
        skipped.append('stageB rule quantities'); return
    S = dec['summary']; ref = S['CARA8']; n = ref['n']
    need = ref['all_pass'] - max(2, math.ceil(0.05 * n)); r1l = 1.25 * ref['R1L_failing_total'] + 50
    arms = ['CARA8'] + [f'CMP_{r}' for r in LADDER]
    lab = ['CARA8\n(ref.)'] + [f'{r}\nJ={JN[r]}' for r in LADDER]
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6))
    vals = [([S[a]['all_pass'] for a in arms], 'views passing the full 3 %% gate (of %d)' % n, need, '>='),
            ([S[a]['R1L_failing_total'] for a in arms], 'R1L failing 5 x 5 windows (total, log scale)', r1l, '<='),
            ([100 * S[a]['near_bias_mean'] for a in arms], 'mean near-floor bias (%)', None, None)]
    for k, (ax, (v, t, thr, op)) in enumerate(zip(axs, vals)):
        if k < 2:
            ok = [True] + [(x >= thr) if op == '>=' else (x <= thr) for x in v[1:]]
        else:
            ok = [True] + [abs(x - v[0]) <= 0.5 for x in v[1:]]
        cols = ['#0f7a52'] + ['#4a4a4a' if o else '#e34948' for o in ok[1:]]
        ax.bar(range(len(arms)), v, color=cols, edgecolor='white', linewidth=2)
        for i, (x, o) in enumerate(zip(v, ok)):
            ax.annotate(('%d' % x if k < 2 else '%.2f' % x) + ('' if i == 0 else (' ok' if o else ' fail')), (i, x), ha='center', va='bottom', fontsize=7)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(lab, fontsize=7); ax.set_title(t, fontsize=9)
        if k == 1:
            ax.set_yscale('log')
        if thr is not None:
            ax.axhline(thr, color='#b00', ls='--', lw=0.9)
        else:
            ax.axhspan(v[0] - 0.5, v[0] + 0.5, color='#cfe8cf', alpha=0.6, zorder=0)
            for p in ax.patches[:len(arms)]:
                p.set_zorder(2)
    axs[0].set_ylabel('views'); axs[1].set_ylabel('windows'); axs[2].set_ylabel('%')
    fig.suptitle('Stage B frozen rule s1-s3 per CARM ladder rung vs CARA8 (red dashed: s1 >= %d views, s2 <= %.2f windows; green band: s3 = CARA8 +- 0.5 pp; '
                 'red bars fail)' % (need, r1l), fontsize=9)
    save(fig, out, 'stageB_frozen_rule_s1_s2_s3_gate_pass_R1L_and_near_bias_by_CARM_ladder_rung_vs_CARA8_bar.png',
         'The three gate-derived selection criteria on the 48 contact-valid SELECTION views: full-gate pass count (s1), total R1L failing windows (s2) and '
         'mean near-floor bias (s3), for every CARM rung (CAR child value x fitted geometry-only within-bin modulation, J coefficients per child, bin and '
         'colour) against the explicit CARA8 arm. s4 (R7 tracking) holds for every rung. Only hat5x3 meets s1-s3.')


# ------------------------------------------------------------------------------------------------------------ s5 components and post hoc null
def fig_s5_components(root, out):
    tz = rd(root / 'analysis' / 'stageB_tensor.json'); ph = rd(root / 'analysis' / 'posthoc_B' / 's5_matched_noise_null.json')
    if not tz:
        skipped.append('s5 components'); return
    s5 = tz['s5']; J = [JN[r] for r in LADDER]; X = np.arange(len(LADDER)); XL = [f'{r}\nJ={JN[r]}' for r in LADDER]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    med = lambda f: [float(np.median([f(s5[g][L][r]) for g in s5 for L in s5[g]])) for r in LADDER]
    axs[0].plot(X, [100 * v for v in med(lambda x: x['e_trans'])], marker='o', color='#e34948', label='e_transfer (fitted under the fixture light)')
    axs[0].plot(X, [100 * v for v in med(lambda x: x['e_same'])], marker='o', color='#2a78d6', label='e_same (fitted in sample on the probe table)')
    axs[0].plot(X, [100 * v for v in med(lambda x: x['e_noise'])], ls=':', color='#555', label='e_noise (probe truth half-noise)')
    axs[0].set_xticks(X); axs[0].set_xticklabels(XL, fontsize=7)
    axs[0].set_xlabel('CARM ladder rung (frozen order)'); axs[0].set_ylabel('query-weighted relative L1 (%), median over the 8 probe lights')
    axs[0].set_title('s5 components per rung', fontsize=9); axs[0].legend(fontsize=7)
    obs = med(lambda x: x['ratio'])
    axs[1].plot(X, obs, marker='o', color='#e34948', lw=2, label='formal s5 ratio (full tables, median of 8 lights)')
    axs[1].plot(X, [math.sqrt((1 + j / 64) / (1 - j / 64)) for j in J], ls='--', marker='.', color='#888',
                label='noise-only expectation sqrt((1 + J/64) / (1 - J/64)) (post hoc, analytic)')
    if ph:
        G = ph['geometries']
        rh = [float(np.median([G[g]['lights'][L]['rungs'][r]['ratio_h_cross_light'] for g in G for L in G[g]['lights']])) for r in LADDER]
        rn = [float(np.median([G[g]['lights'][L]['rungs'][r]['ratio_null_same_light'] for g in G for L in G[g]['lights']])) for r in LADDER]
        axs[1].plot(X, rh, marker='^', color='#b02a2a', label='cross-light ratio at half-table noise (post hoc)')
        axs[1].plot(X, rn, marker='v', color='#2a78d6', label='same-light null at half-table noise (post hoc)')
    axs[1].axhline(1.25, color='#b00', ls=':', lw=1); axs[1].text(0, 1.255, 's5 limit 1.25', fontsize=7, color='#b00')
    axs[1].set_xticks(X); axs[1].set_xticklabels(XL, fontsize=7)
    axs[1].set_xlabel('CARM ladder rung (frozen order)'); axs[1].set_ylabel('e_transfer / max(e_same, e_noise)')
    axs[1].set_title('s5 ratio vs J: formal value, noise-only expectation and the post hoc matched-noise null', fontsize=9); axs[1].legend(fontsize=7)
    save(fig, out, 'stageB_source_transfer_s5_error_components_and_ratio_vs_coefficient_count_with_posthoc_noise_null_line.png',
         'Left: medians over the 8 probe lights of the s5 errors of each rung (Ka = 8 luminance sub-bin table, capture-view query weights). Right: the '
         'formal s5 ratio, the analytic in-sample / out-of-sample noise-only expectation, and the POST HOC matched-noise comparison on half tables: '
         'same-light null (fit on one probe half, evaluated on the other) and cross-light (fit on a fixture-light half, evaluated on the same probe '
         'half), both with the same denominator. Post hoc curves are descriptive and have no decision role.')
    if ph:
        G = ph['geometries']
        fig, ax = plt.subplots(figsize=(12, 4.5))
        for gi, g in enumerate(PROBES):
            if g not in G:
                continue
            for li, L in enumerate(sorted(G[g]['lights'])):
                v = [G[g]['lights'][L]['rungs'][r]['M_fix_over_indep'] for r in LADDER]
                ax.plot(np.arange(len(LADDER)) + 0.06 * (2 * gi + li - 3.5), v, marker='o' if li == 0 else 's', ls='none', color=PCOL[g],
                        label=f'{g} probe light {L[1:]} (noise ratio probe / fixture {G[g]["lights"][L]["sigma_ratio_probe_over_fixture"]:.2f})')
        ax.axhline(1, color='#555', lw=0.8)
        ax.set_xticks(range(len(LADDER))); ax.set_xticklabels([f'{r}\nJ={JN[r]}' for r in LADDER], fontsize=8)
        ax.set_ylabel('error of fixture-light fit / error of independent same-light fit')
        ax.set_title('POST HOC matched-noise transfer: modulation fitted on a fixture-light half table vs on the other half of the probe table, both '
                     'evaluated on the same probe half', fontsize=9)
        ax.legend(fontsize=6, ncol=2)
        save(fig, out, 'stageB_posthoc_matched_noise_transfer_fixture_light_fit_over_independent_same_light_fit_by_rung_and_probe_light_dots.png',
             'POST HOC (descriptive, after the formal STOP): for every rung and probe light, the error on one half of the probe table when the modulation '
             'is fitted on a half table of the fixture light, divided by the error when it is fitted on the other (independent) half of the same probe '
             'table; 1 = the geometry-only modulation transfers across lights as well as across independent same-light samples. The fixture and probe '
             'tables can differ in relative noise (legend).')


# ------------------------------------------------------------------------------------------------------------ images
def _load_view(args):
    root, tag = args
    sys.path.insert(0, str(HERE))
    import figures116 as F_
    ref, imgs, gb = F_.view_images(Path(root), tag, [(Path(root) / 'stageA' / 'streams', ('CARA8',)), (Path(root) / 'stageB' / 'streams', IMG_ARMS[1:])], None)
    return tag, ref, imgs


RES = []


def fig_images(root, out):
    with ProcessPoolExecutor(max_workers=len(IMG_VIEWS)) as ex:
        loaded = list(ex.map(_load_view, [(str(root), t) for t in IMG_VIEWS]))
    met = rd(root / 'analysis' / 'stageB_metrics.json') or {}
    for tag, ref, imgs in loaded:
        for a, im in imgs.items():
            RES.append(float(np.abs(F.lum(im) - F.lum(ref)).max()))
    scale = max(RES)
    tone = lambda x: np.clip((x / (1 + x)) ** (1 / 2.2), 0, 1)
    for tag, ref, imgs in loaded:
        arms = [a for a in IMG_ARMS if a in imgs]
        n = len(arms) + 1
        fig, axs = plt.subplots(2, n, figsize=(3.2 * n, 6.8))
        axs[0, 0].imshow(tone(ref)); axs[0, 0].set_title('reference (full depth, physical)', fontsize=8); axs[1, 0].axis('off')
        for i, a in enumerate(arms, 1):
            m = met.get(tag, {}).get('arms', {}).get(a, {})
            st = '' if not m else f"\ngate {'PASS' if m.get('all_pass') else 'FAIL'}, R1L failing windows {m['R1L']['failing']}"
            axs[0, i].imshow(tone(imgs[a])); axs[0, i].set_title(NAMES[a] + st, fontsize=7)
            im = axs[1, i].imshow(np.sqrt(np.abs(F.lum(imgs[a]) - F.lum(ref))), cmap='magma', vmin=0, vmax=math.sqrt(scale))
            axs[1, i].set_title(f'|{a} - reference| luminance', fontsize=8)
        for ax in axs.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        cb = fig.colorbar(im, ax=axs[1, :].tolist(), shrink=0.8)
        tv = np.linspace(0, math.sqrt(scale), 5); cb.set_ticks(tv); cb.set_ticklabels([f'{t * t:.3g}' for t in tv])
        cb.set_label('|HDR luminance error|\n(one WL116B scale, sqrt)', fontsize=7)
        fig.suptitle(f'{tag}: full-depth reference, physical-oracle frames and |frame - reference| (shared absolute scale, max {scale:.3g})', fontsize=9)
        save(fig, out, f'stageB_{tag}_reference_CARA8_and_CARM_hat5x1_hat5x3_pcs4_frames_with_absolute_residual_maps.png',
             f'{tag} (SELECTION; {"the three views where CARA8 and hat5x3 fail the gate are F2_W1, F2_W2 and SEQ_C_independent_1_W0" if tag != "F0_V0" else "a view where every shown arm passes"}): '
             'tone-mapped full-depth reference and frames of the explicit CARA8 arm and three CARM rungs (LOW e1 + e2 paired with the WL114 reference '
             'seeds + the arm\'s HIGH readout; mean of the two 4,096-spp streams), with absolute luminance residuals on one scale shared by every '
             f'residual map of WL116B (max {scale:.3g}), sqrt colour map.')
    return scale


# ------------------------------------------------------------------------------------------------------------ resources
SEG = [  # (start, end, machine, activity) on the clock of the machine that wrote the GPU log
    ('2026-11-30 21:59:43', '2026-12-01 00:23:17', 'RTX 5080', 'A1 extensions 1,024 -> 2,048 (4 pilot geometries)'),
    ('2026-12-01 00:23:17', '2026-12-01 00:36:20', 'RTX 5080', 'A1 tests, streams, precision'),
    ('2026-12-01 00:36:20', '2026-12-01 14:59:56', 'RTX 5080', 'A2 extension until the PC shutdown at 00:42, then down'),
    ('2026-12-01 14:59:56', '2026-12-02 00:09:43', 'RTX 5080', 'A2 extensions 64 -> 2,048 (7 geometries; WL117 pause 19:12-19:57)'),
    ('2026-12-02 00:09:43', '2026-12-02 00:28:29', 'RTX 5080', 'A2 tests, streams, precision at 2,048'),
    ('2026-12-02 00:28:29', '2026-12-02 01:55:25', 'RTX 5080', 'F0 / F3 extension to 4,096 (5080 part)'),
    ('2026-12-02 01:56:37', '2026-12-02 05:03:30', 'RTX 3090', 'F3 extension to 4,096 (3090 part) + Stage C FRESH2 references (side)'),
    ('2026-12-02 05:03:30', '2026-12-02 05:25:19', 'RTX 3090', 'A2 tests, streams, precision at 4,096, finalize'),
    ('2026-12-02 05:25:19', '2026-12-02 10:45:20', 'RTX 3090', 'IDLE: decideA3 failure, waiters lost with the session'),
    ('2026-12-02 10:45:20', '2026-12-02 11:43:44', 'RTX 3090', 'Amendment 1: streams of 20 views, precision, A3'),
    ('2026-12-02 11:43:44', '2026-12-02 16:53:44', 'RTX 3090', 'Stage B probes, 1 process x 16 per launch (incl. ~34 min of F0 L2 discarded)'),
    ('2026-12-02 16:53:44', '2026-12-02 20:48:32', 'RTX 3090', 'Stage B probes, 2 processes x 8 per launch'),
    ('2026-12-02 20:48:32', '2026-12-03 00:27:00', 'RTX 3090', 'Stage B in-flight probes under the Am.3 hold + Stage B streams (side)'),
    ('2026-12-03 00:27:00', '2026-12-03 08:53:11', 'RTX 3090', 'IDLE: Am.3 hold, Stage 1 follow-up waiter lost with the session'),
    ('2026-12-03 08:53:11', '2026-12-03 20:00:28', 'RTX 3090', 'Stage B probes (5 held items), 2 processes x 8 per launch'),
    ('2026-12-03 20:00:28', '2026-12-03 20:19:31', 'RTX 3090', 'Stage B tensor analysis and decision (CPU only)'),
]


def resources(root, out):
    p = root / 'logs' / 'gpu_util.csv'
    if not p.exists():
        skipped.append('resources'); return None
    ts, ut, mem = [], [], []
    with open(p) as f:
        for row in csv.reader(f):
            try:
                ts.append(datetime.strptime(row[0].strip()[:19], '%Y/%m/%d %H:%M:%S').timestamp())
                ut.append(float(row[1].strip().rstrip('%').strip())); mem.append(float(row[2].strip().split()[0]))
            except Exception:
                continue
    ts, ut, mem = np.array(ts), np.array(ut), np.array(mem)
    dt = np.minimum(np.diff(ts, append=ts[-1] + 5), 30.0)               # gaps > 30 s (machine off / log stopped) count 30 s at most
    active = ut >= 5                                                    # kernels running
    held = (mem >= 2000) & ~active                                      # memory held by a process but no kernels (e.g. waiting on a lock)
    rows = []
    for a, b, mach, act in SEG:
        ta, tb = datetime.strptime(a, '%Y-%m-%d %H:%M:%S').timestamp(), datetime.strptime(b, '%Y-%m-%d %H:%M:%S').timestamp()
        s = (ts >= ta) & (ts < tb)
        rows.append({'start': a, 'end': b, 'machine': mach, 'activity': act, 'wall_h': (tb - ta) / 3600, 'logged_h': float(dt[s].sum() / 3600),
                     'active_h': float((dt * active)[s].sum() / 3600), 'memory_held_idle_h': float((dt * held)[s].sum() / 3600),
                     'utilisation_weighted_h': float((dt * ut / 100)[s].sum() / 3600),
                     'mean_util_when_active_pct': float((ut * dt * active)[s].sum() / max((dt * active)[s].sum(), 1e-9))})
    tot = {m: {k: sum(r[k] for r in rows if r['machine'] == m) for k in ('wall_h', 'logged_h', 'active_h', 'memory_held_idle_h', 'utilisation_weighted_h')}
           for m in ('RTX 5080', 'RTX 3090')}
    acc = {'source': 'logs/gpu_util.csv (nvidia-smi every 5 s, device level; the RTX 5080 part was copied at the handover and the RTX 3090 part appended)',
           'rules': {'active': 'utilisation >= 5 %', 'memory_held_idle': 'memory used >= 2,000 MiB and utilisation < 5 %',
                     'utilisation_weighted': 'sum of utilisation x sample interval', 'gaps': 'sample intervals capped at 30 s (machine off / log stopped)'},
           'segments': rows, 'totals': tot}
    fig, axs = plt.subplots(2, 1, figsize=(16, 8.5), gridspec_kw={'height_ratios': [1, 1.25]})
    t0 = ts[0]
    th = (ts - t0) / 3600; uu = ut.astype(float).copy(); uu[np.r_[np.diff(ts) > 30, False]] = np.nan   # break the line at log gaps
    axs[0].plot(th, uu, lw=0.3, color='#2a78d6')
    for a, b, mach, act in SEG:
        ta = (datetime.strptime(a, '%Y-%m-%d %H:%M:%S').timestamp() - t0) / 3600
        if act.startswith('IDLE'):
            tb = (datetime.strptime(b, '%Y-%m-%d %H:%M:%S').timestamp() - t0) / 3600
            axs[0].axvspan(ta, tb, color='#e34948', alpha=0.15)
        axs[0].axvline(ta, color='#999', lw=0.5)
    ho = (datetime.strptime('2026-12-02 01:56:37', '%Y-%m-%d %H:%M:%S').timestamp() - t0) / 3600
    axs[0].axvline(ho, color='k', lw=1.2); axs[0].text(ho, 103, ' handover RTX 5080 -> RTX 3090', fontsize=7)
    axs[0].set_ylabel('GPU utilisation (%)'); axs[0].set_xlabel('hours since chain start (2026-11-30 21:59)')
    axs[0].set_title('GPU utilisation over the whole batch (red bands: idle periods caused by lost session-bound waiters)', fontsize=9)
    y = np.arange(len(rows))
    axs[1].barh(y - 0.27, [r['active_h'] for r in rows], height=0.27, color='#9a9a9a', label='GPU active, utilisation >= 5 % (h)')
    axs[1].barh(y, [r['utilisation_weighted_h'] for r in rows], height=0.27, color='#2a78d6', label='utilisation-weighted (h)')
    axs[1].barh(y + 0.27, [r['memory_held_idle_h'] for r in rows], height=0.27, color='#e34948', label='memory held, GPU idle (h)')
    for i, r in enumerate(rows):
        axs[1].text(max(r['active_h'], r['utilisation_weighted_h'], r['memory_held_idle_h']) + 0.05, i, f"wall {r['wall_h']:.1f} h", va='center', fontsize=6)
    axs[1].set_yticks(y); axs[1].set_yticklabels([f"[{r['machine']}] {r['activity']}" for r in rows], fontsize=7); axs[1].invert_yaxis()
    axs[1].set_xlabel('GPU hours'); axs[1].legend(fontsize=7)
    axs[1].set_title('GPU hours per activity: RTX 5080 active %.1f h (weighted %.1f h), RTX 3090 active %.1f h (weighted %.1f h, memory held idle %.1f h)' % (
        tot['RTX 5080']['active_h'], tot['RTX 5080']['utilisation_weighted_h'], tot['RTX 3090']['active_h'], tot['RTX 3090']['utilisation_weighted_h'],
        tot['RTX 3090']['memory_held_idle_h']), fontsize=9)
    fig.tight_layout()
    save(fig, out, 'resources_gpu_utilisation_timeline_and_gpu_hours_by_activity_RTX5080_then_RTX3090.png',
         'Device-level GPU utilisation for the whole WL116B execution (RTX 5080 until the owner-ordered handover, then the LabServer69 RTX 3090) and '
         'the GPU hours per activity: active (utilisation >= 5 %), utilisation-weighted, and memory held while idle (>= 2,000 MiB, utilisation < 5 %: '
         'processes waiting on a lock or a dead waiter). Activity boundaries come from '
         'status.txt; side jobs share their segment. Values are device level (another process on the device would be counted).')
    return acc


def main(root, out):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    extra = {}
    for f in (F.fig_stageA, F.fig_stageB, fig_precision, fig_rule_quantities, fig_s5_components):
        try:
            f(root, out)
        except Exception as e:
            import traceback
            skipped.append(f'{f.__name__}: {e!r} {traceback.format_exc()[-400:]}')
    try:
        extra['residual_scale_max_abs_luminance'] = fig_images(root, out)
    except Exception as e:
        import traceback
        skipped.append(f'fig_images: {e!r} {traceback.format_exc()[-400:]}')
    try:
        acc = resources(root, out)
        if acc:
            (out / 'resource_accounting_gpu_hours_by_activity.json').write_text(json.dumps(acc, indent=1))
    except Exception as e:
        import traceback
        skipped.append(f'resources: {e!r} {traceback.format_exc()[-400:]}')
    (out / 'figures_manifest.json').write_text(json.dumps(dict({'figures': made, 'skipped': skipped}, **extra), indent=1))
    print('figures', len(made), 'skipped', len(skipped), skipped, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
