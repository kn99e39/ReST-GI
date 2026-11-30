"""WL116A POST HOC, DESCRIPTIVE ONLY (written after the frozen stop A_PRECISION_UNRESOLVED at N = 1,024; not a protocol decision, not A3,
not a gate replacement). On the four PILOT views only (chosen in A1 for difficulty: every one failed WL116), it reports how the ORIGINAL
WL116 gate quantities and the frozen precision quantities change with the per-slot sample count N = 64 (WL116 streams, vislab70),
256 and 1,024 (WL116A streams). The pilot views are not the 48-view SELECTION set; nothing here is a joint / form adequacy decision.

  python posthocA116a.py ROOT_116A OUT     -> ROOT_116A/analysis/posthoc_pilot_gate_by_N.json and reviewer figures in OUT (evaluation/116A)
"""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import metrics113 as MX  # noqa: E402
import stageA116 as SA  # noqa: E402
from a1_116a import window_stats  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

PILOT = ('F3_W0', 'F0_V0', 'SEQ_A_lift_3_V0', 'SEQ_B_slide_2_V0')
GATE_ARMS = ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8')
LUMW = np.array([0.2126, 0.7152, 0.0722])
REQS = AA.REQS


def stream_dir(root, N):
    return C.REPO / 'results' / 'ecro_sa116' / 'vislab70' / 'stageA' / 'streams' if N == 64 else root / 'stageA' / f'streams_n{N}'


def precision_arm(Mc, Rf, g3, kap, a, limit):
    """frozen P1-P3 quantities (identical formulas to analyzeA116a.precision_view) for one arm with half tables."""
    cen = g3['win_floor'] | g3['win_sphere_low'] | g3['silhouette']; sil = g3['silhouette']
    ref = 0.5 * (Rf[0] + Rf[1]); refm = float(np.mean(ref[sil] ** 2)) ** 0.5
    h0, h1 = Mc[f'{a}h0'], Mc[f'{a}h1']
    dimg = (0.5 * (h0[0] + h0[1]) - 0.5 * (h1[0] + h1[1])) / 2
    p1 = math.sqrt(float(np.mean(dimg[sil] ** 2))) / refm
    e0, _, _ = window_stats(h0, Rf, cen, kap); e1, _, _ = window_stats(h1, Rf, cen, kap)
    ys, xs = np.nonzero(cen); iv = np.zeros(cen.shape); im = np.zeros(cen.shape)
    iv[ys, xs] = ((e0 - e1) / 2) ** 2; im[ys, xs] = 1
    p2 = float(np.percentile(np.sqrt((uniform_filter(iv, 5) / np.maximum(uniform_filter(im, 5), 1e-12))[ys, xs]), 99))
    p3 = [abs(MX.rel_bias(h0, Rf, m, kap)['b'] - MX.rel_bias(h1, Rf, m, kap)['b']) / 2
          for m in ([g3['near']] if g3['near'].any() else []) + [x for x in g3['rings'] if x.any()]]
    return {'P1_ratio': p1 / (0.5 * limit), 'P2_ratio': p2 / 0.005, 'P3_ratio': (max(p3) if p3 else 0.0) / 0.003,
            'P1': p1, 'P2': p2, 'P3': max(p3) if p3 else 0.0}


def one(root, N, tag, v):
    sd = stream_dir(root, N)
    r = AA.view_metrics(root, tag, v, sd, GATE_ARMS)
    st, gb = AB.load_refs(root, tag, dict(v, cls='HELD_SEEN'))
    ex = []
    for j in range(2):
        with np.load(sd / f'stream_{tag}_{j}.npz') as z:
            ex.append({k: z[k] for k in z.files if k.startswith('hl|') or k.startswith('ro_')})
    harms = [a for a in ('J16_8h0', 'J16_8h1', 'CARA8h0', 'CARA8h1') if f'hl|{a}' in ex[0]]
    _, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, v, ['PC4', 'J16_8', 'CARA8'] + harms, ex)
    limit = 1.10 * MX.rel_rmse(Mc['PC4'], Rf, g3['silhouette'])
    prec = {a: precision_arm(Mc, Rf, g3, kap, a, limit) for a in ('J16_8', 'CARA8') if f'{a}h0' in Mc}
    arms = {a: {'all_pass': r['arms'][a]['all_pass'], 'pass': r['arms'][a]['pass'], 'R1L_failing': r['arms'][a]['R1L']['failing'],
                'R1L_max_abs_e': r['arms'][a]['R1L']['max_abs_e'], 'b_near': r['arms'][a]['b_near'],
                'failing': [k for k, x in r['arms'][a]['pass'].items() if not x]} for a in GATE_ARMS if a in r['arms']}
    # images for the residual figure: LOW e1 + e2 (paired with the reference seeds) + the arm's HIGH readout, mean of the two streams
    imgs = {a: 0.5 * sum(ex[j]['ro_e1'] + ex[j]['ro_e2'] + ex[j][f'hl|{a}'] for j in range(2)) for a in ('PC4', 'J16_8', 'CARA8')}
    ref = 0.5 * sum(st[j]['phys_e1'] + st[j]['phys_e2'] + st[j]['phys_h'] + st[j]['phys_c7_12'] + st[j]['phys_c13_24'] for j in range(2))
    return {'contact_valid': r['contact_valid'], 'arms': arms, 'precision': prec}, imgs, ref


def main(root, out):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    V = SA.views(); res = {}; IM = {}
    for N in (64, 256, 1024):
        for tag in PILOT:
            key, dg, g, l, cam, seeds = V[tag]
            r, imgs, ref = one(root, N, tag, {'g': g, 'l': l, 'cls': 'SELECTION', 'key': key})
            res.setdefault(tag, {})[str(N)] = r; IM[(tag, N)] = (imgs, ref)
            print('POSTHOC', N, tag, {a: (r['arms'][a]['all_pass'], r['arms'][a]['R1L_failing'], round(100 * r['arms'][a]['b_near'], 2), r['arms'][a]['failing'])
                                      for a in ('PC4', 'J16_8', 'CARA8')}, flush=True)
    # consistency with the stored WL116 metrics at N = 64 (same code, different machine run)
    hist = json.loads((C.REPO / 'results' / 'ecro_sa116' / 'vislab70' / 'analysis' / 'stageA_metrics.json').read_text())
    cons = {t: {a: [hist[t]['arms'][a]['R1L']['failing'], res[t]['64']['arms'][a]['R1L_failing'], hist[t]['arms'][a]['all_pass'], res[t]['64']['arms'][a]['all_pass']]
                for a in GATE_ARMS} for t in PILOT}
    doc = {'label': 'POST HOC, DESCRIPTIVE ONLY: four pilot views (all WL116 failures, chosen for difficulty); not a joint / form decision',
           'views': res, 'n64_recomputed_vs_stored_WL116 [stored R1L, recomputed R1L, stored all_pass, recomputed all_pass]': cons}
    C.jd(doc, root / 'analysis' / 'posthoc_pilot_gate_by_N.json')
    figures(res, IM, out)


COL = {'PC4': '#3c3c3c', 'CAR': '#eda100', 'J16_4': '#b35a8c', 'J16_8': '#6250d6', 'CARA4': '#1baf7a', 'CARA8': '#0f7a52'}
made = []


def save(fig, out, name, caption):
    fig.savefig(out / name, dpi=120, bbox_inches='tight'); plt.close(fig); made.append({'file': name, 'caption': caption})


def figures(res, IM, out):
    Ns = (64, 256, 1024)
    # 1. precision quantities relative to their frozen limits (one shared axis: value / limit; <= 1 passes)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (k, t) in zip(axs, (('P1_ratio', 'P1 silhouette table-noise RMSE / (0.5 x R5a limit)'),
                                ('P2_ratio', 'P2 99th-pct window noise SD / 0.5 %'), ('P3_ratio', 'P3 half-table bias difference / 0.3 %'))):
        for vi, tag in enumerate(PILOT):
            for ai, (a, mk) in enumerate((('J16_8', 'o'), ('CARA8', 's'))):
                xs, ys = [], []
                for ni, N in enumerate(Ns):
                    p = res[tag][str(N)]['precision'].get(a)
                    if p:
                        xs.append(vi + (ni - 1) * 0.25 + (ai - 0.5) * 0.08); ys.append(p[k])
                ax.plot(xs, ys, color=COL[a], marker=mk, lw=1, ms=8 if mk == 'o' else 7, label=a if vi == 0 else None)
                for x, y, N in zip(xs, ys, [N for N in Ns if res[tag][str(N)]['precision'].get(a)]):
                    if a == 'J16_8':
                        ax.annotate(str(N), (x, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=6.5, color='#555')
        ax.axhline(1, color='#b00', ls='--', lw=1); ax.set_yscale('log')
        ax.set_xticks(range(len(PILOT))); ax.set_xticklabels(PILOT, rotation=20, fontsize=8); ax.set_title(t, fontsize=9)
    axs[0].set_ylabel('value / frozen limit (log; <= 1 passes)'); axs[0].legend(fontsize=8)
    fig.suptitle('WL116A pilot precision P1-P3 vs per-slot samples N = 64 / 256 / 1,024 (labels on J16_8 points; CARA8 half tables absent at N = 64)', fontsize=10)
    save(fig, out, 'pilot_precision_P1_P2_P3_relative_to_frozen_limits_vs_samples_N64_N256_N1024_dots.png',
         'Frozen precision quantities of the two independent parity half tables at the four pilot views, divided by their frozen limits (P1: 0.5 x the R5a limit 1.10 x PC4 '
         'silhouette RMSE; P2: 0.5 %; P3: 0.3 %); <= 1 passes (dashed). N = 64 = WL116 streams (J16_8 half tables exist only there; no CARA8 halves); 256 and 1,024 = WL116A. '
         'N = 1,024 fails only P2 of J16_8 at F3_W0 (1.04 x the limit), which stops the batch (A_PRECISION_UNRESOLVED).')
    # 2. original gate quantities at the pilot views vs N (descriptive)
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.2))
    for vi, tag in enumerate(PILOT):
        for row, (k, t, u) in enumerate((('R1L_failing', 'R1L failing 5 x 5 windows', 'windows'), ('b_near', 'near-floor bias', '%'))):
            ax = axs[row, vi]
            for ai, a in enumerate(GATE_ARMS):
                ys = [res[tag][str(N)]['arms'][a][k] * (100 if k == 'b_near' else 1) for N in Ns]
                ax.plot(range(3), ys, color=COL[a], marker='o', lw=1.2, label=a)
            ax.set_xticks(range(3)); ax.set_xticklabels([f'N={N}' for N in Ns], fontsize=8); ax.set_ylabel(u, fontsize=8)
            ax.set_title(f'{tag}: {t}', fontsize=9)
            if k == 'b_near':
                ax.axhline(3, color='#b00', ls='--', lw=0.8); ax.axhline(-3, color='#b00', ls='--', lw=0.8); ax.axhline(0, color='#bbb', lw=0.6)
            else:
                ax.axhline(0, color='#b00', ls='--', lw=0.8)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle('WL116A pilot views (POST HOC, descriptive): original WL116 gate quantities vs per-slot samples N - not the 48-view A3 decision', fontsize=10)
    save(fig, out, 'pilot_views_R1L_failing_windows_and_near_floor_bias_vs_samples_N64_N256_N1024_by_arm_lines.png',
         'Original WL116 gate quantities at the four pilot views (all WL116 failures) for every physical oracle arm at N = 64 (WL116), 256, 1,024 (WL116A): '
         'R1L failing windows (pass = 0) and the near-floor bias (pass within +-3 %, dashed). Descriptive only; the pilot set is not the SELECTION set.')
    # 3. requirement pass matrix (arm x N) per view
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, tag in zip(axs, PILOT):
        rows = [(a, N) for a in ('PC4', 'J16_8', 'CARA8') for N in Ns]
        M = np.array([[1.0 if res[tag][str(N)]['arms'][a]['pass'].get(q, True) else 0.0 for q in REQS] for a, N in rows])
        ax.imshow(M, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(REQS))); ax.set_xticklabels(REQS, rotation=60, ha='right', fontsize=7)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([f'{a} N={N}' for a, N in rows], fontsize=7); ax.set_title(tag, fontsize=9)
    fig.suptitle('WL116A pilot views (POST HOC, descriptive): pass (green) / fail (red) of each original WL116 requirement by arm and per-slot samples N', fontsize=10)
    save(fig, out, 'pilot_views_original_gate_requirement_pass_fail_matrix_by_arm_and_samples_N.png',
         'Per-requirement pass / fail of the original WL116 static gate at the four pilot views for PC4, J16_8 and CARA8 at N = 64 / 256 / 1,024. Descriptive only.')
    # 4. residual maps, ONE absolute scale shared by every residual map of this worklog
    lum = lambda x: x @ LUMW
    scale = max(float(np.abs(lum(IM[(t, N)][0][a]) - lum(IM[(t, N)][1])).max()) for t in PILOT for N in Ns for a in ('PC4', 'J16_8', 'CARA8'))
    tone = lambda x: np.clip((x / (1 + x)) ** (1 / 2.2), 0, 1)
    for tag in PILOT:
        fig, axs = plt.subplots(2, 5, figsize=(16, 6.6))
        ref = IM[(tag, 1024)][1]
        axs[0, 0].imshow(tone(ref)); axs[0, 0].set_title('reference (full depth)', fontsize=8); axs[1, 0].axis('off')
        cols = [('PC4', 1024), ('J16_8', 64), ('J16_8', 256), ('J16_8', 1024)]
        for i, (a, N) in enumerate(cols, 1):
            im_ = IM[(tag, N)][0][a]
            axs[0, i].imshow(tone(im_)); axs[0, i].set_title(f'{a} N={N} (prediction)', fontsize=8)
            h = axs[1, i].imshow(np.sqrt(np.abs(lum(im_) - lum(ref))), cmap='magma', vmin=0, vmax=math.sqrt(scale))
            axs[1, i].set_title(f'|{a} N={N} - reference| luminance', fontsize=8)
        for ax in axs.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        cb = fig.colorbar(h, ax=axs[1, :].tolist(), shrink=0.8)
        tv = np.linspace(0, math.sqrt(scale), 5); cb.set_ticks(tv); cb.set_ticklabels([f'{t * t:.3g}' for t in tv])
        cb.set_label('absolute HDR luminance error (one scale over every residual map of WL116A; sqrt mapping)', fontsize=7)
        fig.suptitle(f'{tag}: reference, PC4 and J16_8 at N = 64 / 256 / 1,024 with |prediction - reference| (shared absolute scale)', fontsize=9)
        save(fig, out, f'pilot_{tag}_reference_PC4_and_J16_8_at_N64_N256_N1024_with_absolute_residual_maps.png',
             f'{tag}: tone-mapped full-depth reference and frames (LOW e1 + e2 paired with the reference seeds + the arm HIGH readout, mean of the two 4,096-spp streams) '
             f'for PC4 (N = 1,024) and J16_8 at N = 64 / 256 / 1,024, with absolute luminance residuals on one scale shared by every residual map of WL116A (max {scale:.3g}), sqrt colour map.')
    C.jd({'figures': made, 'residual_scale_max_abs_luminance': scale}, out / 'figures_manifest.json')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
    import os; sys.stdout.flush(); os._exit(0)
