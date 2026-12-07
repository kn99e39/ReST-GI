"""WL118C reviewer package -> evaluation/118C: figures, review JSONs, protocol copies, manifest (sha256), index.html and its PDF.
Run from the repository root with a python that has numpy + matplotlib + scikit-image (TransGI_Reproduction venv):
    python experiments/ecro_stab118c/package118c.py
Reads results/ecro_stab118c (gitignored local copy of the LabServer69 results, no checkpoints): stageA_summary, stageC_summary,
stageCD (GATE_C, floors, auth), amd1 (Amendment 1 renders, contracts, imgan JSONs), and the WL114C LR3 server readouts
results/ecro_lr3_114c/eval. Every render figure is descriptive (Stage C checkpoints at step 3,000; Amendment 1)."""
import hashlib, html, json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

E = Path(os.environ.get('WL118C_PKG_OUT', 'evaluation/118C'))
R = Path('results/ecro_stab118c')
FR = R / 'amd1' / 'bmw_frames'
LR = R / 'amd1' / 'lr3_render'
W114 = Path('results/ecro_lr3_114c/eval')
REF65 = Path(r'C:\Users\dna10\TransGI-Reproduction-data\runs\living_room_3\reference\static_V0.npz')
P = Path('experiments/ecro_stab118c/protocol')
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
HIGHB = ('h', 'c7_12', 'c13_24', 'c25_48', 'c49_96')
TAGS = ['CAND_bmw_s10202', 'CAND_bmw_s10203', 'CAND_bmw_s10208', 'BASE_bmw_s10202']
LAB = {'oracle': 'oracle table (own representation)', 'CAND_bmw_s10202': 'PRD candidate, seed 10202', 'CAND_bmw_s10203': 'PRD candidate, seed 10203',
       'CAND_bmw_s10208': 'PRD candidate, seed 10208', 'BASE_bmw_s10202': 'OWN baseline, seed 10202 (collapsed, step 1,081)'}
# crop boxes (row0, row1, col0, col1) on the 640 x 360 frames, chosen on the reference images only (before looking at any ECRO frame)
CROPS = [(0, (150, 270, 440, 600), 'glossy paint, side'), (1, (230, 350, 80, 240), 'near-black: rear underbody shadow'),
         (2, (200, 320, 160, 320), 'wheel'), (4, (100, 220, 160, 320), 'headlight interior (reflective)'),
         (5, (240, 360, 380, 540), 'floor contact shadow'), (3, (160, 280, 120, 280), 'exhaust / wheel-arch cavity')]
PCT = 99.9          # error display scale: M = this percentile of |error| luminance pooled over every error panel of the scene; values above M saturate


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def srgb(img, expo=1.0):
    img = np.clip(img * expo, 0, None)
    return np.clip(np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(img, 1 / 2.4) - 0.055), 0, 1)


def lum(img):
    return img @ np.array([0.2126, 0.7152, 0.0722])


def mean_halves(p0, p1):
    a, b = np.load(p0), np.load(p1)
    return {k: 0.5 * (a[k].astype(np.float64) + b[k].astype(np.float64)) for k in a.files if a[k].ndim == 3}


def bmw_frames():
    meta = json.loads((FR / 'frames_meta.json').read_text())
    out = []
    for ci, name in enumerate(meta['cameras']):
        r = mean_halves(FR / f'reference_cam{ci:02d}_h0.npz', FR / f'reference_cam{ci:02d}_h1.npz')
        high = sum(r[f'ref_{b}'] for b in HIGHB if f'ref_{b}' in r)
        f = {'name': name, 'ref': r['ref_e1'] + r['ref_e2'] + high, 'ref_high': high}
        for t in ['oracle'] + TAGS:
            z = mean_halves(FR / f'{t}_cam{ci:02d}_h0.npz', FR / f'{t}_cam{ci:02d}_h1.npz')
            f[t] = z['ecro_e1'] + z['ecro_e2'] + z['ecro_hl']; f[t + '_hl'] = z['ecro_hl']
        out.append(f)
    return meta, out


def err_panel(a, x, ref, M):
    return a.imshow(np.abs(lum(x) - lum(ref)), cmap='magma', norm=matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=M))


def fig_bmw_full(path, fr, idx, M, expo):
    cols = [('ref', 'reference (ECRO semantics,\nevents 1-96, 16,384 spp)'), ('oracle', 'ECRO frame, oracle table'),
            ('CAND_bmw_s10202', 'ECRO frame, PRD candidate\nseed 10202, step 3,000'), ('BASE_bmw_s10202', 'ECRO frame, OWN baseline\nseed 10202 (collapsed, step 1,081)'),
            ('e:oracle', '|oracle - reference|'), ('e:CAND_bmw_s10202', '|PRD candidate - reference|'), ('e:BASE_bmw_s10202', '|OWN baseline - reference|')]
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(22, 2.15 * len(idx) + 1.1), gridspec_kw={'hspace': 0.1, 'wspace': 0.03})
    for r, i in enumerate(idx):
        f = fr[i]
        for c, (k, t) in enumerate(cols):
            a = axs[r, c]
            if k.startswith('e:'):
                im = err_panel(a, f[k[2:]], f['ref'], M)
            else:
                a.imshow(srgb(f[k], expo))
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(t, fontsize=9.5)
            if c == 0:
                a.set_ylabel(f'camera {i + 1}\n"{f["name"]}"', fontsize=9)
    fig.subplots_adjust(left=.035, right=.95, top=.88, bottom=.02)
    cax = fig.add_axes([.955, .08, .008, .76]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(f'absolute error, luminance (radiance units), square-root display 0..M, M = {M:.3g}', fontsize=8.5)
    fig.suptitle(f'BMW27, cameras {idx[0] + 1}-{idx[-1] + 1}: whole ECRO frame (events 1-2 explicit + learned table) vs the reference '
                 f'(sRGB, exposure x{expo:g}; errors on one absolute scale for every BMW27 error panel)', fontsize=11)
    fig.savefig(path, dpi=100); plt.close(fig)


def fig_bmw_high(path, fr, M, expo, errors):
    keys = ['oracle'] + TAGS
    if errors:
        cols = [(k, '|' + LAB[k] + '\nlearned part - reference events 3-96|') for k in keys]
    else:
        cols = [('ref_high', 'reference, events 3-96\n(what the table must supply)')] + [(k, LAB[k].replace(', ', ',\n', 1)) for k in keys]
    fig, axs = plt.subplots(6, len(cols), figsize=(3.3 * len(cols) + 1.2, 12.2), gridspec_kw={'hspace': 0.08, 'wspace': 0.03})
    for r, f in enumerate(fr):
        for c, (k, t) in enumerate(cols):
            a = axs[r, c]
            if errors:
                im = err_panel(a, f[k + '_hl'], f['ref_high'], M)
            else:
                a.imshow(srgb(f[k] if k == 'ref_high' else f[k + '_hl'], expo))
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(t, fontsize=9)
            if c == 0:
                a.set_ylabel(f'camera {r + 1}', fontsize=9)
    if errors:
        fig.subplots_adjust(left=.03, right=.93, top=.91, bottom=.01)
        cax = fig.add_axes([.94, .08, .01, .78]); cb = fig.colorbar(im, cax=cax)
        cb.set_label(f'absolute error, luminance, square-root display 0..M, M = {M:.3g}', fontsize=9)
        fig.suptitle('BMW27, learned part only: |table read at the event-2 vertex - reference events 3-96| (one absolute scale, the same M as the '
                     'whole-frame error figures)', fontsize=11)
    else:
        fig.subplots_adjust(left=.03, right=.99, top=.91, bottom=.01)
        fig.suptitle(f'BMW27, learned part only: reference events 3-96 vs the ECRO table read at the event-2 vertex (sRGB, exposure x{expo:g}, '
                     'all panels the same exposure)', fontsize=11)
    fig.savefig(path, dpi=95); plt.close(fig)


def fig_bmw_crops(path, fr, M, expo):
    keys = ['oracle', 'CAND_bmw_s10202', 'CAND_bmw_s10203', 'CAND_bmw_s10208', 'BASE_bmw_s10202']
    cols = [('ref', 'reference')] + [(k, LAB[k].replace(', ', ',\n', 1)) for k in keys] + [('e:' + k, '|' + k.split('_')[0].replace('CAND', 'PRD').replace('BASE', 'OWN').replace('oracle', 'oracle') +
                                                                                           (' ' + k.split('_')[-1] if '_' in k else '') + ' - ref|') for k in keys]
    fig, axs = plt.subplots(len(CROPS), len(cols), figsize=(2.0 * len(cols) + 1.0, 2.05 * len(CROPS) + 1.0), gridspec_kw={'hspace': 0.12, 'wspace': 0.03})
    for r, (ci, (r0, r1, c0, c1), lab) in enumerate(CROPS):
        f = fr[ci]
        for c, (k, t) in enumerate(cols):
            a = axs[r, c]
            if k.startswith('e:'):
                im = err_panel(a, f[k[2:]][r0:r1, c0:c1], f['ref'][r0:r1, c0:c1], M)
            else:
                a.imshow(srgb(f[k][r0:r1, c0:c1], expo), interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(t, fontsize=7.5)
            if c == 0:
                a.set_ylabel(f'{lab}\ncam {ci + 1}, rows {r0}-{r1}\ncols {c0}-{c1}', fontsize=7.5)
    fig.subplots_adjust(left=.07, right=.95, top=.9, bottom=.02)
    cax = fig.add_axes([.955, .08, .008, .76]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(f'absolute error, luminance, sqrt display 0..M, M = {M:.3g}', fontsize=8)
    fig.suptitle(f'BMW27 crops (whole frame, sRGB exposure x{expo:g}; errors on the same absolute scale M as every BMW27 error panel)', fontsize=11)
    fig.savefig(path, dpi=110); plt.close(fig)


def lr3_frames():
    rd = lambda d, t: mean_halves(d / f'{t}_spp512_h0.npz', d / f'{t}_spp512_h1.npz')
    out = {}
    for t, d in [('oracle_F', W114), ('VDEN_F_10202', W114), ('CAND_lr3_s10202', LR), ('BASE_lr3_s10202', LR)]:
        z = rd(d, t); out[t] = z['e2'] + z['hl']
    out['Ref65'] = np.load(REF65)['gi'].astype(np.float64)
    return out


def fig_lr3(path, L, M, expo):
    keys = [('Ref65', 'reference Ref-65 GI'), ('oracle_F', 'WL114C oracle table F'), ('VDEN_F_10202', 'WL114C VDEN F, seed 10202\n(24,000 steps)'),
            ('CAND_lr3_s10202', 'PRD candidate, seed 10202\n(step 3,000)'), ('BASE_lr3_s10202', 'OWN baseline, seed 10202\n(step 3,000)')]
    fig, axs = plt.subplots(2, 5, figsize=(22, 6.3), gridspec_kw={'hspace': 0.12, 'wspace': 0.03})
    for c, (k, t) in enumerate(keys):
        axs[0, c].imshow(srgb(L[k], expo)); axs[0, c].set_title(t, fontsize=10)
        if k == 'Ref65':
            axs[1, c].axis('off'); axs[1, c].text(.5, .5, 'error maps:\n|GI - Ref-65 GI|\n(luminance)', ha='center', va='center', fontsize=11)
        else:
            im = err_panel(axs[1, c], L[k], L['Ref65'], M)
        for a in axs[:, c]:
            a.set_xticks([]); a.set_yticks([])
    fig.subplots_adjust(left=.01, right=.95, top=.88, bottom=.02)
    cax = fig.add_axes([.955, .05, .008, .4]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(f'absolute error, luminance, sqrt 0..M, M = {M:.3g}', fontsize=8.5)
    fig.suptitle(f'LR3 evaluation view: GI = e2 + learned table (2 x 512 spp readouts, sRGB exposure x{expo:g}) vs Ref-65; one absolute error scale '
                 'for every LR3 error panel', fontsize=11)
    fig.savefig(path, dpi=100); plt.close(fig)


def main():
    E.mkdir(parents=True, exist_ok=True)
    meta, fr = bmw_frames()
    errs = [np.abs(lum(f[k]) - lum(f['ref'])).ravel() for f in fr for k in ['oracle'] + TAGS] + \
           [np.abs(lum(f[k + '_hl']) - lum(f['ref_high'])).ravel() for f in fr for k in ['oracle'] + TAGS]
    allerr = np.concatenate(errs)
    M = float(np.percentile(allerr, PCT)); Mmax = float(allerr.max())
    L = lr3_frames()
    lerr = np.concatenate([np.abs(lum(L[k]) - lum(L['Ref65'])).ravel() for k in ('oracle_F', 'VDEN_F_10202', 'CAND_lr3_s10202', 'BASE_lr3_s10202')])
    ML = float(np.percentile(lerr, PCT)); MLmax = float(lerr.max())
    ib = json.loads((R / 'amd1' / 'imgan_bmw.json').read_text()); il = json.loads((R / 'amd1' / 'imgan_lr3.json').read_text())
    g = json.loads((R / 'stageCD' / 'GATE_C.json').read_text())
    pct = lambda x: f'{100 * x:+.1f} %'
    bt = lambda t: ib['tags'][t]
    cap_bmw = ('Columns 1-4: the reference in ECRO transport semantics (pt114a: camera events 1-96, a dielectric ends the path, no emission at '
               'hits or misses; 2 x 8,192 spp) and three ECRO runtime frames (events 1-2 by explicit NEE + the table read at the event-2 vertex; '
               '2 x 256 spp). Oracle table = the representation\'s own field probe (full depth, 2 x 256 spp). Columns 5-7: '
               f'|frame - reference| in luminance on one absolute scale M = {M:.3g} (the {PCT}th percentile of every BMW27 error panel of '
               f'this package; the maximum is {Mmax:.3g}, isolated fireflies; values above M saturate). Stage C checkpoints, descriptive (not a full-training result; Amendment 1): candidates at step 3,000, the baseline at its '
               'stop step 1,081: GATE_C failed and Stage D did not run. Most of the error of the oracle and the collapsed baseline '
               'is Monte-Carlo noise of the explicit events; the learned part alone is shown two figures later.')
    figs = [
        ('bmw27_reference_vs_ecro_oracle_prd_candidate_own_baseline_whole_frame_and_error_cameras_1_to_3.png',
         lambda p: fig_bmw_full(p, fr, [0, 1, 2], M, 1.0), 'BMW27 whole frames and absolute error, cameras 1-3', cap_bmw),
        ('bmw27_reference_vs_ecro_oracle_prd_candidate_own_baseline_whole_frame_and_error_cameras_4_to_6.png',
         lambda p: fig_bmw_full(p, fr, [3, 4, 5], M, 1.0), 'BMW27 whole frames and absolute error, cameras 4-6', 'As the previous figure (same exposure, same scale M).'),
        ('bmw27_learned_part_reference_events_3_to_96_vs_oracle_and_learned_tables_six_cameras.png',
         lambda p: fig_bmw_high(p, fr, M, 8.0, False), 'BMW27 learned part: reference events 3-96 vs the tables',
         'Pooled over the six cameras, learned part vs the oracle table\'s (rule I1 quantities, descriptive): ' +
         '; '.join(f'{LAB[t]}: rel L1 {bt(t)["I1_high_vs_oracle"]["rel_l1"]:.3f}, bias {pct(bt(t)["I1_high_vs_oracle"]["bias_rel"])}' for t in TAGS) +
         f'. Oracle table vs reference events 3-96: rel L1 {ib["oracle"]["HIGH_vs_reference_HIGH"]["rel_l1"]:.3f}, bias '
         f'{pct(ib["oracle"]["HIGH_vs_reference_HIGH"]["bias_rel"])}.'),
        ('bmw27_learned_part_absolute_error_vs_reference_events_3_to_96_six_cameras.png',
         lambda p: fig_bmw_high(p, fr, M, 8.0, True), 'BMW27 learned part: absolute error',
         'Same scale M as the whole-frame error figures. ' + '; '.join(
             f'{LAB[t]}: GI (e2 + learned) vs reference rel L1 {bt(t)["GI_vs_reference"]["rel_l1"]:.3f}, bias {pct(bt(t)["GI_vs_reference"]["bias_rel"])}'
             for t in TAGS) + f'; oracle table GI vs reference rel L1 {ib["oracle"]["GI_vs_reference"]["rel_l1"]:.3f}, bias '
         f'{pct(ib["oracle"]["GI_vs_reference"]["bias_rel"])}.'),
    ]
    if CROPS:
        figs.append(('bmw27_crops_glossy_paint_near_black_wheel_interior_floor_reference_vs_tables_and_error.png',
                     lambda p: fig_bmw_crops(p, fr, M, 1.0), 'BMW27 crops: glossy paint, near-black, wheel, interior, floor',
                     'Crop boxes were chosen on the reference frames. Whole ECRO frames (explicit events + table), exposure x1, nearest-neighbour '
                     'display; error panels on the package scale M.'))
    lr = lambda t: il['tags'][t]
    figs.append(('lr3_ref65_vs_wl114c_oracle_and_vden_f_vs_prd_candidate_and_own_baseline_step_3000_gi_and_error.png',
                 lambda p: fig_lr3(p, L, ML, 1.0), 'LR3 evaluation view: GI and absolute error',
                 f'Readouts 2 x 512 spp on LabServer69 (Mitsuba 3.6.4, the WL114C Amendment-1 platform); WL114C oracle F and VDEN F readouts from '
                 f'that batch. Error scale M = {ML:.3g} ({PCT}th percentile of every LR3 error panel; maximum {MLmax:.3g}). GI rel L1 vs Ref-65 / '
                 f'bias: oracle F {il["oracle_GI_vs_Ref65"]["rel_l1"]:.3f} / {pct(il["oracle_GI_vs_Ref65"]["bias_rel"])}; ' +
                 '; '.join(f'{t} {lr(t)["GI_vs_reference"]["rel_l1"]:.3f} / {pct(lr(t)["GI_vs_reference"]["bias_rel"])} (learned vs oracle '
                           f'rel L1 {lr(t)["I1_high_vs_oracle"]["rel_l1"]:.3f})' for t in ('VDEN_F_10202', 'CAND_lr3_s10202', 'BASE_lr3_s10202')) +
                 '. The step-3,000 checkpoints are 1/8 of the WL114C training horizon.'))
    for f, fn, *_ in figs:
        fn(E / f)
    copied = [
        (R / 'stageA_summary' / 'bmw27_and_lr3_baseline_prediction_over_target_by_step.png', 'Stage A: prediction / target, BMW27 and LR3 baselines',
         'Every BMW27 control (12 / 128 items, three seeds, k rule and original units) falls below 0.05 between steps 95 and 190 and stays there; '
         'every LR3 control passes through a minimum of 0.03-0.05 around step 75-80 and recovers. Log scale.'),
        (R / 'stageA_summary' / 'bmw27_and_lr3_baseline_loss_optimal_common_output_scale_by_step.png', 'Stage A: loss-optimal common output scale',
         'The factor gamma* by which scaling every output would minimise the step\'s OWN loss. At initialisation BMW27 0.021, LR3 0.196; after '
         'the collapse BMW27 sits at gamma* ~ 1 (its own loss optimum) with prediction / target ~ 0.02.'),
        (R / 'stageA_summary' / 'bmw27_and_lr3_baseline_last_round_trunk_feature_rms_by_step.png', 'Stage A: trunk feature RMS after the last round',
         'BMW27 runs away to 8-11 (k rule) and 20.6 (original units) during the descent; LR3 peaks at 2.9-3.8.'),
        (R / 'stageA_summary' / 'bmw27_diagnostic_arms_prediction_over_target_by_step.png', 'Stage A: diagnostic arms, prediction / target',
         'One change per arm (BMW27, 128 items, k rule, seed 10202). Every arm except scale_free falls to ~0.02; scale_free avoids the collapse '
         'but does not fit (rel L1 ~ 1 at its optimal scale).'),
        (R / 'stageA_summary' / 'bmw27_diagnostic_arms_last_round_trunk_feature_rms_by_step.png', 'Stage A: diagnostic arms, trunk RMS',
         'Trunk-frozen and RMS-normalised heads collapse without a runaway: the runaway is the route, not the cause.'),
        (R / 'stageA_summary' / 'bmw27_vs_lr3_per_loss_term_trunk_gradient_norm_and_cosine.png', 'Stage A: per-term trunk gradients',
         'Up to step ~70 the whole / single / global trunk gradients are aligned on both scenes (cosine 0.6-1.0): no gradient conflict.'),
        (R / 'stageA_summary' / 'bmw27_vs_lr3_adam_current_gradient_over_second_moment_by_module.png', 'Stage A: Adam effective-update ratio',
         'After the collapse BMW27\'s c-head current gradient / sqrt(second moment) falls to 0.007-0.015 (LR3 0.13-0.79); a fresh Adam state does '
         'not recover (diagnostic arms).'),
        (R / 'stageA_summary' / 'bmw27_vs_lr3_head_preactivation_saturation_fraction.png', 'Stage A: head saturation',
         'Fraction of head pre-activations below -20. Only the original-unit BMW27 run saturates (dead state).'),
        (R / 'stageC_summary' / 'bmw27_stage_c_training_dynamics_prd_candidate_vs_own_baseline.png', 'Stage C: BMW27 training dynamics, PRD vs OWN',
         'Three seeds each. The OWN baseline collapses and is stopped by the dead-output rule at ~1,080 steps; the PRD candidate stays on scale '
         '(training prediction / target 1.09-1.14 late) with the PRD loss\'s optimal scale ~1, while the OWN loss at the same prediction still asks '
         'for 0.03-0.05.'),
        (R / 'stageC_summary' / 'lr3_stage_c_training_dynamics_prd_candidate_vs_own_baseline.png', 'Stage C: LR3 training dynamics, PRD vs OWN',
         'Three seeds each; both arms train.'),
        (R / 'stageC_summary' / 'stage_c_dev_validation_rel_l1_by_component_prd_vs_own.png', 'Stage C: dev validation rel L1 by component',
         'Dashed line: the zero output (rel L1 1.0). The frozen progress thresholds T_c = (1 + F_c) / 2 (not drawn) are BMW27 0.67 / 0.67 / 0.73 '
         'and LR3 0.54 / 0.55 / 0.55 (whole / single / global). Solid: PRD candidate; dotted: OWN baseline (BMW27 OWN stops at step ~1,080). BMW27 PRD ends at 1.23-1.38 (whole), above the '
         'zero output (1.0) and far above T (0.67); LR3 PRD 0.12-0.13, at or below the same-seed OWN baseline. GATE_C = FAIL.'),
    ]
    for src, *_ in copied:
        shutil.copy2(src, E / src.name)
    figs_all = [(s.name, None, t, c) for s, t, c in copied[:8]] + [(s.name, None, t, c) for s, t, c in copied[8:]] + figs
    for src, dst in [(R / 'stageA_summary' / 'stageA_summary.json', 'stage_a_runs_summary.json'),
                     (R / 'stageA' / 'probe_transplant.json', 'stage_a_transplant_probe_same_parameters_both_geometries.json'),
                     (R / 'stageA' / 'stats_bmw.json', 'stage_a_scene_and_target_statistics_bmw27.json'),
                     (R / 'stageA' / 'stats_lr3.json', 'stage_a_scene_and_target_statistics_lr3.json'),
                     (R / 'dev_exploratory' / 'bias_bmw.json', 'exploratory_loss_optimal_scale_of_unbiased_predictor_bmw27.json'),
                     (R / 'dev_exploratory' / 'bias_lr3.json', 'exploratory_loss_optimal_scale_of_unbiased_predictor_lr3.json'),
                     (R / 'dev_exploratory' / 'noise_bmw.json', 'exploratory_target_half_vs_half_noise_bmw27.json'),
                     (R / 'dev_exploratory' / 'noise_lr3.json', 'exploratory_target_half_vs_half_noise_lr3.json'),
                     (R / 'stageCD' / 'GATE_C.json', 'stage_c_gate_result.json'),
                     (R / 'stageCD' / 'floors.json', 'stage_c_noise_floors_and_progress_thresholds.json'),
                     (R / 'stageCD' / 'auth_base_bmw_10202.json', 'stage_c_authentication_base_bmw27_vs_stage_a.json'),
                     (R / 'stageCD' / 'auth_base_lr3_10202.json', 'stage_c_authentication_base_lr3_vs_wl114c.json'),
                     (R / 'stageC_summary' / 'stage_c_runs_summary.json', 'stage_c_runs_summary.json'),
                     (R / 'amd1' / 'imgan_bmw.json', 'amendment1_bmw27_image_metrics_stage_c_checkpoints.json'),
                     (R / 'amd1' / 'imgan_lr3.json', 'amendment1_lr3_image_metrics_stage_c_checkpoints.json'),
                     (R / 'amd1' / 'contract_bmw.json', 'amendment1_contract_checks_bmw27.json'),
                     (R / 'amd1' / 'contract_lr3.json', 'amendment1_contract_checks_lr3.json'),
                     (P / 'stageA_118c.json', 'protocol_stageA_118c.json'), (P / 'stageCD_118c.json', 'protocol_stageCD_118c.json'),
                     (P / 'amendment1_118c.json', 'protocol_amendment1_118c.json')]:
        shutil.copy2(src, E / dst)
    stats = {'bmw27_error_scale_M': M, 'bmw27_error_max': Mmax, 'lr3_error_scale_M': ML, 'lr3_error_max': MLmax,
             'rule': f'M = {PCT}th percentile of |error| luminance pooled over every error panel of the scene (whole-frame and learned-part panels '
                     'for BMW27), square-root display 0..M (PowerNorm 0.5), magma; values above M saturate', 'crops': CROPS,
             'frames_meta': meta}
    (E / 'render_figure_error_scales_and_crops.json').write_text(json.dumps(stats, indent=1))
    rows = ''.join(
        f'<tr><td>{k}</td>' + ''.join(f'<td>{"pass" if v[c] else "<b>fail</b>"}</td>' for c in
                                     ('C1_finite_complete', 'C2_no_historical_collapse', 'C3_no_persistent_dead_output')) +
        f'<td>{" / ".join("%.3f" % x for x in v["C4_component_progress"]["rel_l1"])} '
        f'({"pass" if v["C4_component_progress"]["pass"] else "<b>fail</b>"})</td>'
        f'<td>{" / ".join("%.2f" % x for x in v["C4_component_progress"]["pred_over_target"])}</td>'
        f'<td>{"pass" if v["C5_late_stability"]["pass"] else "<b>fail</b>"}</td><td>{"pass" if v["C6_matched"]["pass"] else "<b>fail</b>"}</td>'
        f'<td>{"pass" if v["pass"] else "<b>fail</b>"}</td></tr>' for k, v in g['runs'].items())
    fl = g['floors']
    fig_html = '\n'.join(f'<figure><img src="{html.escape(f)}" alt="{html.escape(t)}"><figcaption><b>{i + 1}. {html.escape(t)}.</b> '
                         f'{html.escape(c)}</figcaption></figure>' for i, (f, _, t, c) in enumerate(figs_all))
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL118C Cross-scene generator stability</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;font-size:14px;line-height:1.45}}
table{{border-collapse:collapse;font-size:12px}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}}
.box{{background:#f4f6f8;border:1px solid #ccd;padding:10px 14px}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}}
figcaption{{font-size:13px;margin-top:6px}}
@media print{{@page{{size:A4 landscape;margin:9mm}} body{{max-width:none;margin:0}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:148mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2{{break-after:avoid}} h2.figs{{break-before:page}} h2.figs + figure{{break-before:auto}}}}</style></head><body>
<h1>WL118C &mdash; Cross-scene generator stability and collapse resolution (2026-12-07/08)</h1>
<div class="box"><b>Outcome.</b> <b>Stage A</b> (19 training runs, scene statistics, transplant probe): the BMW27 collapse reproduces on
3 / 3 seeds, with 12 and 128 items, with the WL118B target unit and in original units; LR3 recovers on every run. Attribution: the VDEN
OWN loss's denominator is computed from the same noisy target sample, which moves its optimum toward zero output on BMW27's heavy-tailed
targets (optimal common scale at initialisation 0.021 vs LR3 0.196; for an unbiased predictor 0.0007 vs 0.95). Only the diagnostic arm that
removes the loss's pull on the common scale avoids the collapse. <b>Stage B</b> froze one candidate, PRD (the same loss with a detached
prediction-referenced denominator, training-only). <b>Stage C</b> (3 seeds x 2 scenes, 3,000 steps): <b>GATE_C = FAIL</b>. PRD removes the
collapse on BMW27 (no run below prediction / target 0.05) but does not learn it: dev validation rel L1 1.23-1.38, worse than the zero output;
LR3 passes 3 / 3. Per the frozen protocol the intervention ends: <b>Stage D was not run</b>, nothing is adopted. The renders below
(Amendment 1) are descriptive images of the Stage C checkpoints.</div>
<h2>Stage C gate (frozen rules C1-C6; dev items val g000-g003)</h2>
<p>Noise floors F (whole / single / global): BMW27 {' / '.join('%.3f' % x for x in fl['bmw']['floor_rel_l1_whole_single_global'])}, LR3
{' / '.join('%.3f' % x for x in fl['lr3']['floor_rel_l1_whole_single_global'])}. Progress threshold T = (1 + F) / 2: BMW27
{' / '.join('%.3f' % x for x in fl['bmw']['progress_threshold_whole_single_global'])}, LR3
{' / '.join('%.3f' % x for x in fl['lr3']['progress_threshold_whole_single_global'])}. The matched OWN baseline on BMW27 collapses on every seed
(validation rel L1 1.000).</p>
<table><tr><th>candidate run</th><th>C1 finite</th><th>C2 no collapse</th><th>C3 not dead</th><th>C4 val rel L1 at 3,000 (whole / single / global)</th>
<th>val prediction / target</th><th>C5 late</th><th>C6 matched</th><th>pass</th></tr>{rows}</table>
<h2 class="figs">Figures</h2>
{fig_html}
</body></html>"""
    (E / 'index.html').write_text(doc, encoding='utf-8')
    pdf = (E / 'index.pdf').resolve()
    if pdf.exists():
        pdf.unlink()
    udd = Path(os.environ.get('TEMP', '.')) / 'edge_pkg118c'
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={udd}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()], check=True, capture_output=True, timeout=240)
    import time
    t0, last = time.time(), -1                     # Edge may finish writing the PDF after the launcher returns
    while time.time() - t0 < 300:
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n; time.sleep(3)
    assert pdf.exists() and pdf.stat().st_size > 0, 'PDF not written'
    man = {'worklog': 'docs/worklogs/118C_WORKLOG_CROSS_SCENE_GENERATOR_STABILITY.md',
           'files': {p.name: sha(p) for p in sorted(E.iterdir()) if p.name != 'manifest.json'},
           'error_scale': stats | {'frames_meta': None},
           'sources': {'bmw_frames': {p.name: sha(p) for p in sorted(FR.glob('*.npz'))},
                       'lr3_readouts': {p.name: sha(p) for p in sorted(LR.glob('*_spp512_h*.npz'))},
                       'wl114c_readouts': {f'{t}_spp512_h{h}.npz': sha(W114 / f'{t}_spp512_h{h}.npz') for t in ('oracle_F', 'VDEN_F_10202') for h in (0, 1)},
                       'ref65': {'path': str(REF65), 'sha256': sha(REF65)},
                       'stage_c_steps': {d.name: sha(d / 'steps.jsonl') for d in sorted((R / 'stageCD').glob('*_s102*')) if (d / 'steps.jsonl').exists()}}}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('PACKAGE', E, len(man['files']), 'files; M bmw', M, 'lr3', ML)


if __name__ == '__main__':
    main()
