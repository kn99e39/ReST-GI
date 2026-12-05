"""WL119B (D01B) reviewer figures (CPU: numpy + matplotlib; not part of the frozen decisions).
  python fig_b.py ROOT OUTDIR        -> OUTDIR/*.png + OUTDIR/figures_manifest.json
Conventions: readable names (scene, what vs what, quantity, plot kind); renders tone-mapped with ONE matched exposure; every map of one
quantity type shares one absolute scale over the batch (recorded in the manifest), sqrt display with colorbars in radiance units (RGB
sum); categorical colours in fixed order."""
import json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, FuncNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))

SER = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fd', '#9cc3f0', '#257de0', '#0b3f80', '#061f40'])
DIV = LinearSegmentedColormap.from_list('div', ['#0b3f80', '#257de0', '#d9d9d9', '#f47230', '#8a3008'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titlesize': 9, 'figure.dpi': 110, 'savefig.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
RULES = ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')
FAMS = ('F0_none', 'F1_ext_refl', 'F2_simple_trans', 'F3p_int_refl', 'F3t_tir', 'F4_reentry', 'F4c_controlled_reentry', 'F5_rough')
FIXNAME = {'S': 'smooth_glass_sphere', 'R': 'rough_glass_sphere', 'M': 'index_matched_sphere', 'N': 'empty_room', 'L': 'glass_slab',
           'S_moved': 'smooth_glass_sphere_moved', 'S105': 'low_index_glass_sphere_ior105', 'R001': 'near_smooth_rough_sphere_alpha001',
           'LZ': 'glass_lens', 'LZ_O': 'opaque_lens', 'LZ_M': 'index_matched_lens', 'LZ_moved': 'glass_lens_moved', 'LZ_P': 'glass_lens_in_black_plate'}
CAMNAME = {'V0': 'main_view', 'V1': 'side_view', 'VCL': 'lens_focal_spot_zoom', 'VTL': 'through_lens_view', 'VCS': 'sphere_caustic_zoom',
           'VCC': 'ceiling_zoom'}
ROOT = OUT = None
MANIFEST = {}


def lum(x):
    return np.asarray(x, np.float64).sum(-1)


def sqrt_norm(vmin, vmax, signed=False):
    if signed:
        f = lambda x: np.sign(x) * np.sqrt(np.abs(x)); fi = lambda y: np.sign(y) * y * y
    else:
        f = lambda x: np.sqrt(np.maximum(x, 0)); fi = lambda y: y * y
    return FuncNorm((f, fi), vmin=vmin, vmax=vmax)


def tonemap(img, k):
    return np.clip(np.asarray(img, np.float64) * k, 0, 1) ** (1 / 2.2)


def jl(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def savefig(fig, name, scale=None):
    fig.savefig(OUT / name, bbox_inches='tight', facecolor='white'); plt.close(fig)
    MANIFEST[name] = {'scale': scale}
    return name


def imshow(ax, img, title, **kw):
    im = ax.imshow(img, **kw); ax.set_title(title, color=INK); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def cbar(fig, im, ax, label):
    c = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); c.set_label(label, color=INK2); c.ax.tick_params(colors=INK2)


def ref_img(fix, cam):
    fs = sorted((ROOT / 'A').glob(f'ref_{fix}_{cam}_path_p*.npy')) or sorted((ROOT / 'wl119a' / 'A').glob(f'ref_{fix}_{cam}_path_h*.npy'))
    return np.mean([np.load(f).astype(np.float64) for f in fs], 0) if fs else None


def dec_img(fix, cam):
    fs = [ROOT / 'A' / f'dec_{fix}_{cam}_s{k}.npz' for k in (0, 1)]
    if not all(f.exists() for f in fs):
        return None
    return 0.5 * sum(np.load(f)['dec'].astype(np.float64) for f in fs)


# ------------------------------------------------------------------------------------------------------------------ Stage A
def fig_A_renders():
    """Reference (Mitsuba path) and complete-estimator Q renders of the new fixture-views, one matched exposure."""
    fvs = [('S105', 'V0'), ('R001', 'V0'), ('LZ', 'V0'), ('LZ', 'VCL'), ('LZ', 'VTL'), ('LZ_P', 'VTL'), ('S', 'VCS'), ('S', 'VCC')]
    S = ref_img('S', 'V0')
    if S is None:
        return
    k = float(1.0 / np.percentile(S.max(-1), 99.0))
    fig, axs = plt.subplots(2, len(fvs), figsize=(2.1 * len(fvs), 4.6))
    for i, (f, c) in enumerate(fvs):
        P = ref_img(f, c); D = dec_img(f, c)
        if P is not None:
            imshow(axs[0, i], tonemap(P, k), f'{FIXNAME[f].replace("_", " ")}\n{CAMNAME[c].replace("_", " ")}\nreference')
            axs[0, i].title.set_fontsize(7)
        if D is not None:
            imshow(axs[1, i], tonemap(D[..., 0, :], k), 'complete estimator Q')
    savefig(fig, 'stageA_new_fixture_views_reference_vs_complete_estimator_renders_matched_exposure.png', {'exposure': k})


def fig_A_rules(A):
    """Per counting rule: LOW and HIGH share of the receiver / through-lens radiance, per fixture-view."""
    fvs = [k for k in ('S_V0', 'R_V0', 'M_V0', 'N_V0', 'S105_V0', 'R001_V0', 'LZ_V0', 'LZ_VTL', 'LZ_P_VTL', 'LZ_M_VTL') if k in A['fixture_views']]
    roi_of = lambda k: 'through_focal' if k.endswith('VTL') else 'receiver'
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=False)
    for j, part in enumerate(('LOW', 'HIGH')):
        ax = axs[j]
        w = 0.8 / len(RULES)
        for r, rn in enumerate(RULES):
            v = []; e = []
            for k in fvs:
                x = A['fixture_views'][k]['rois'].get(roi_of(k))
                v.append(x[rn][part][0] if x else np.nan); e.append(2 * x[rn][part][1] if x else 0)
            ax.bar(np.arange(len(fvs)) + (r - len(RULES) / 2 + 0.5) * w, v, w, yerr=e, color=SER[r], label=rn)
        ax.set_xticks(np.arange(len(fvs))); ax.set_xticklabels([k.replace('_', ' ') for k in fvs], rotation=40, ha='right')
        ax.set_ylabel(f'{part} share of total radiance'); ax.set_title(f'{part} (camera events {"1-2" if part == "LOW" else ">= 3"}) by counting rule')
        ax.grid(axis='y', color=GRID)
    axs[0].legend(ncol=3, frameon=False)
    savefig(fig, 'stageA_low_and_high_share_of_receiver_radiance_by_counting_rule_and_fixture_view_bars.png')


def fig_A_families(A):
    fvs = [k for k in ('S_V0', 'R_V0', 'S105_V0', 'LZ_V0', 'LZ_VCL', 'LZ_VTL', 'LZ_P_VTL', 'LZ_M_VTL', 'S_VCS') if k in A['fixture_views']]
    roi_of = lambda k: 'through_focal' if k.endswith('VTL') else ('floor_caustic' if k == 'S_VCS' else ('focal' if k.endswith('VCL') else 'receiver'))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bottom = np.zeros(len(fvs))
    for f, fn in enumerate(FAMS):
        v = np.array([(A['fixture_views'][k]['rois'].get(roi_of(k)) or {}).get('families', {}).get(fn, [0, 0])[0] for k in fvs])
        ax.bar(np.arange(len(fvs)), v, bottom=bottom, color=SER[f % len(SER)], label=fn.replace('_', ' '), edgecolor='white', linewidth=0.5)
        bottom += v
    ax.set_xticks(np.arange(len(fvs))); ax.set_xticklabels([f'{k.replace("_", " ")}\n({roi_of(k)})' for k in fvs], rotation=0, fontsize=7)
    ax.set_ylabel('share of total radiance'); ax.set_title('Exclusive dielectric path families per fixture-view (ROI in brackets)')
    ax.legend(ncol=4, frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    savefig(fig, 'stageA_dielectric_path_family_shares_per_fixture_view_stacked_bars.png')


def fig_A_address(A):
    fvs = [k for k in A['fixture_views']]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    w = 0.8 / len(RULES)
    for r, rn in enumerate(RULES):
        v = [max([u for x in A['fixture_views'][k]['rois'].values() for u in [x[rn]['addr_c3_over_HIGH'][0]]
                  if u is not None and math.isfinite(u)] or [0]) for k in fvs]
        ax.bar(np.arange(len(fvs)) + (r - len(RULES) / 2 + 0.5) * w, v, w, color=SER[r], label=rn)
    ax.axhline(0.001, color=INK, lw=0.8, ls='--'); ax.text(len(fvs) - 0.5, 0.0011, 'rule 0.001', ha='right', fontsize=7, color=INK2)
    ax.set_yscale('symlog', linthresh=1e-4); ax.set_xticks(np.arange(len(fvs))); ax.set_xticklabels(fvs, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('back-face (class-3) share of HIGH, max over ROIs'); ax.set_title('Unaddressable higher-order radiance by counting rule')
    ax.legend(ncol=6, frameon=False, fontsize=7)
    savefig(fig, 'stageA_unaddressable_back_face_high_order_share_by_counting_rule_bars.png')


def fig_A_null(A):
    ni = A['null_invariance']['M_vs_N_V0']['per_roi']
    rois = list(ni)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    w = 0.8 / len(RULES)
    for r, rn in enumerate(RULES):
        v = [ni[q][rn]['delta_LOW_share'] for q in rois]; e = [2 * ni[q][rn]['se'] for q in rois]
        ax.bar(np.arange(len(rois)) + (r - len(RULES) / 2 + 0.5) * w, v, w, yerr=e, color=SER[r], label=rn)
    ax.axhspan(-0.003, 0.003, color=GRID, zorder=0)
    ax.set_xticks(np.arange(len(rois))); ax.set_xticklabels(rois, rotation=30, ha='right')
    ax.set_ylabel('LOW share: index-matched sphere minus empty room'); ax.set_title('Null-interface invariance by counting rule (band = 0.003 rule, bars = 2 SE)')
    ax.legend(ncol=6, frameon=False, fontsize=7)
    savefig(fig, 'stageA_index_matched_sphere_minus_empty_room_low_share_shift_by_counting_rule_bars.png')


def fig_A_burden(A):
    lb = A.get('low_burden') or {}
    keys = [k for k in ('S_V0', 'M_V0', 'LZ_V0', 'LZ_VTL') if k in lb]
    if not keys:
        return
    fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    for i, k in enumerate(keys):
        roi = 'through_focal' if k.endswith('VTL') and 'through_focal' in lb[k] else 'receiver'
        if roi not in lb[k]:
            continue
        ax = axs[i]
        for r, rn in enumerate(RULES):
            spp = [1, 4, 16]
            v = [lb[k][roi].get(f'spp{s}', {}).get(rn, {}).get('block_median_rel_std', np.nan) for s in spp]
            ax.plot(spp, v, '-o', color=SER[r], ms=3, label=rn)
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_title(f'{k.replace("_", " ")} ({roi})'); ax.set_xlabel('samples per pixel')
        ax.grid(color=GRID)
    axs[0].set_ylabel('8x8-block median relative std of LOW'); axs[0].legend(frameon=False, fontsize=7)
    savefig(fig, 'stageA_deployable_low_estimator_relative_noise_vs_samples_per_pixel_by_counting_rule_lines.png')


def fig_A_f4c_maps():
    fvs = [('LZ', 'VTL'), ('LZ_P', 'VTL'), ('LZ_M', 'VTL')]
    fam = 7 + 0                                                   # bucket index computed below
    imgs = []
    for f, c in fvs:
        D = dec_img(f, c)
        if D is None:
            return
        b = 2 + 6 * 6 + 6 * 3 + 3 + 3 + FAMS.index('F4c_controlled_reentry')
        tot = lum(D[..., 0, :]); f4 = lum(D[..., b, :])
        imgs.append((f, f4, tot))
    M = max(float(np.percentile(x[2], 99.5)) for x in imgs)
    fig, axs = plt.subplots(2, 3, figsize=(9, 6))
    for i, (f, f4, tot) in enumerate(imgs):
        im = imshow(axs[0, i], tot, f'{FIXNAME[f]} through-lens view\ntotal radiance', cmap=SEQ, norm=sqrt_norm(0, M))
        im2 = imshow(axs[1, i], f4, 'controlled re-entry (F4c) radiance', cmap=SEQ, norm=sqrt_norm(0, M))
    cbar(fig, im, axs[0, -1], 'radiance (RGB sum)'); cbar(fig, im2, axs[1, -1], 'radiance (RGB sum)')
    savefig(fig, 'stageA_through_lens_view_total_and_controlled_reentry_radiance_maps_shared_scale.png', {'radiance_max': M})


# ------------------------------------------------------------------------------------------------------------------ Stage B
def fig_B_maps():
    import lens_analytic_b as LA
    out = []
    for pose in ('LZ', 'LZ_moved'):
        zs = sorted((ROOT / 'B').glob(f'photons_{pose}_s*.npz'))
        an = ROOT / 'B' / f'analytic_{pose}_ior1.5.npz'
        if not zs or not an.exists():
            continue
        Em = np.mean([np.load(z)['direct'] + np.load(z)['object'] for z in zs], 0)
        a = np.load(an); Ea = a['direct'] + a['object']
        out.append((pose, Em, Ea))
    if not out:
        return
    M = max(max(float(e.max()), float(a.max())) for _, e, a in out); D = max(float(np.abs(e - a).max()) for _, e, a in out)
    fig, axs = plt.subplots(len(out), 3, figsize=(10, 3.2 * len(out)))
    axs = np.atleast_2d(axs)
    for i, (pose, Em, Ea) in enumerate(out):
        ext = None
        im = imshow(axs[i, 0], Em, f'{FIXNAME[pose]}: Mitsuba light tracing\nfloor irradiance (direct + through lens)', cmap=SEQ, norm=sqrt_norm(0, M), origin='lower')
        imshow(axs[i, 1], Ea, 'independent analytic trace', cmap=SEQ, norm=sqrt_norm(0, M), origin='lower')
        im3 = imshow(axs[i, 2], Em - Ea, 'Mitsuba minus analytic', cmap=DIV, norm=sqrt_norm(-D, D, True), origin='lower')
    cbar(fig, im, axs[-1, 1], 'irradiance (W m^-2)'); cbar(fig, im3, axs[-1, 2], 'irradiance difference (W m^-2)')
    savefig(fig, 'stageB_glass_lens_floor_irradiance_mitsuba_light_tracing_vs_analytic_trace_maps_and_difference.png', {'irradiance_max': M, 'diff_max': D})


def fig_B_metrics(Bj):
    pv = Bj.get('photon_vs_analytic', {})
    keys = ['centroid_dist_from_foot', 'r50', 'r80', 'through_lens_power_W', 'concentration', 'annulus_deficit_W']
    fig, axs = plt.subplots(1, len(keys), figsize=(2.3 * len(keys), 2.8))
    for i, k in enumerate(keys):
        ax = axs[i]
        for j, pose in enumerate(('LZ', 'LZ_moved')):
            r = pv.get(pose, {}).get(k)
            if not r:
                continue
            ax.errorbar([j - 0.12], [r['mitsuba']], yerr=[2 * r['se']], fmt='o', color=SER[0], ms=4, label='Mitsuba' if (i == 0 and j == 0) else None)
            ax.errorbar([j + 0.12], [r['analytic']], fmt='s', color=SER[1], ms=4, label='analytic' if (i == 0 and j == 0) else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['lens', 'moved'], fontsize=7); ax.set_title(k.replace('_', ' '), fontsize=8); ax.grid(axis='y', color=GRID)
    axs[0].legend(frameon=False, fontsize=7)
    savefig(fig, 'stageB_glass_lens_focal_metrics_mitsuba_vs_analytic_dots.png')


# ------------------------------------------------------------------------------------------------------------------ Stage C
def fig_C_factorial(Cj):
    f = (Cj.get('C2_factorial') or {}).get('corners') or {}
    keys = [k for k in f if k.split('|')[1] in ('s16r0', 'sconvA')]
    if not keys:
        return
    keys = sorted(keys, key=lambda k: (k.split('|')[0], k.split('|')[1], k.split('|')[2]))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    v = [f[k]['bin'] for k in keys]; lo = [f[k]['bin'] - f[k]['bin_ci95'][0] for k in keys]; hi = [f[k]['bin_ci95'][1] - f[k]['bin'] for k in keys]
    col = [SER[0] if k.startswith('chain') else SER[1] if k.startswith('exc1') else SER[2] for k in keys]
    ax.bar(np.arange(len(keys)), v, yerr=[lo, hi], color=col)
    ax.axhline(0.10, color=INK, lw=0.8, ls='--')
    ax.set_xticks(np.arange(len(keys)))
    nm = lambda k: k.replace('chain', 'chain-set operator').replace('exc1', 'WL119A EXC').replace('exc2', 'second EXC').replace('s16r0', 's16 (deployable)').replace('sconvA', 's converged').replace('|om', ' | frame measure').replace('|ws', ' | true measure').replace('|', '\n')
    ax.set_xticklabels([nm(k) for k in keys], fontsize=6)
    ax.set_ylabel('debiased relative error vs exact first event (bin level)'); ax.set_title('First-event glass response: operator x source x measure factorial (dashed: 0.10)')
    savefig(fig, 'stageC_first_event_glass_response_error_operator_source_measure_factorial_bars.png')


def fig_C_ladder(Cj):
    lad = (Cj.get('C5_ladder') or {}).get('sph') or {}
    if not lad:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    items = sorted(lad.items(), key=lambda kv: kv[1]['n_in'])
    x = [v['n_in'] for _, v in items]
    for j, (key, lab) in enumerate((('conv_select', 'converged source'), ('dep1_select', 'deployable source'), ('conv_heldout', 'converged, held-out C2 lights'))):
        y = [v[key]['bin']['pooled'] for _, v in items]
        ax.plot(x, y, 'o-' if j < 2 else 's--', color=SER[j], ms=4, label=lab)
    for (k, v), xx in zip(items, x):
        ax.annotate(k.replace('_', ' '), (xx, v['conv_select']['bin']['pooled']), fontsize=6, color=INK2, xytext=(3, 3), textcoords='offset points')
    ax.axhline(0.10, color=INK, lw=0.8, ls='--'); ax.set_xscale('log'); ax.set_xlabel('input state size (cells x bins x sub-bins)')
    ax.set_ylabel('debiased relative error (bin level)'); ax.set_title('Source encoding resolution ladder (selection lights)'); ax.legend(frameon=False, fontsize=7)
    ax.grid(color=GRID)
    savefig(fig, 'stageC_source_encoding_resolution_ladder_first_event_error_vs_input_state_size_lines.png')


def fig_C_floors(Cj):
    fl = Cj.get('C3_floor')
    if not fl:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    lc = fl['learning_curve']
    n = sorted(int(k) for k in lc)
    for j, kind in enumerate(('unconstrained', 'nonneg')):
        y = [lc[str(k)][kind]['bin'] for k in n]; e = [[lc[str(k)][kind]['bin'] - lc[str(k)][kind]['bin_ci95'][0] for k in n], [lc[str(k)][kind]['bin_ci95'][1] - lc[str(k)][kind]['bin'] for k in n]]
        axs[0].errorbar(n, y, yerr=e, fmt='o-', color=SER[j], ms=4, label=f'linear decoder ({kind})')
    axs[0].axhline(0.10, color=INK, lw=0.8, ls='--'); axs[0].set_xlabel('training dictionary lights'); axs[0].set_ylabel('held-out debiased error (bin)')
    axs[0].set_title('Decoder-independent information floor'); axs[0].legend(frameon=False, fontsize=7); axs[0].grid(color=GRID)
    loc = (Cj.get('C6_locality') or {}).get('floor', {})
    fam = fl.get('family_transfer_E1_fields') or {}
    bars = [('full linear decoder', fl['floor_at_1536']['unconstrained']['bin']), ('per-patch (local) decoder', (loc.get('heldout_dictionary') or {}).get('bin', np.nan)),
            ('full decoder on room-reflected fields', (fam.get('unconstrained') or {}).get('bin', np.nan))]
    axs[1].bar(range(len(bars)), [b[1] for b in bars], color=SER[:3]); axs[1].set_xticks(range(len(bars))); axs[1].set_xticklabels([b[0] for b in bars], fontsize=7, rotation=15)
    axs[1].axhline(0.10, color=INK, lw=0.8, ls='--'); axs[1].set_title('Floors: information vs locality vs incident-field family')
    savefig(fig, 'stageC_first_event_decoder_information_floor_learning_curve_and_locality_bars.png')


def fig_C_f2(Cj):
    f2 = Cj.get('C7_f2') or {}
    r = f2.get('rungs') or {}
    order = ['room_patch', 'bin_s', 'bin_E1', 'state_E1', 'state_frame', 'exc1']
    order = [k for k in order if k in r]
    if not order:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(range(len(order)), [r[k]['bin_pooled_heldout'] for k in order], color=SER[0], label='bin level')
    ax.bar(np.arange(len(order)) + 0.0, [r[k]['cell_pooled_heldout'] for k in order], color=SER[1], width=0.4, label='cell level (cosine-weighted)')
    lab = {'room_patch': 'room patch\naveraging', 'bin_s': 'cell-uniform\ntrue measure', 'bin_E1': 'state-ray\nmeasure', 'state_E1': 'state-ray\nquadrature',
           'state_frame': 'frame\nmeasure', 'exc1': 'WL119A EXC\noperator'}
    ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[k] for k in order], fontsize=7)
    ax.set_ylabel('debiased error vs exact single flight'); ax.set_title('Glass single flight (second event): information ladder, held-out lights'); ax.legend(frameon=False, fontsize=7)
    savefig(fig, 'stageC_glass_single_flight_second_event_information_ladder_bars.png')


# ------------------------------------------------------------------------------------------------------------------ Stage D
def fig_D_candidates(Dj):
    c = Dj.get('candidates') or {}
    if not c:
        return
    names = sorted(c, key=lambda k: c[k]['state_size'])
    rois = sorted({r for v in c.values() for r in v['rois']})
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.8 / max(len(rois), 1)
    for j, rr in enumerate(rois):
        v = [c[n]['rois'].get(rr, {}).get('eps', np.nan) for n in names]; e = [2 * c[n]['rois'].get(rr, {}).get('se', 0) for n in names]
        ax.bar(np.arange(len(names)) + (j - len(rois) / 2 + 0.5) * w, v, w, yerr=e, color=SER[j % len(SER)], label=rr.replace('_', ' '))
    ax.axhline(0.05, color=INK, lw=0.8, ls='--')
    ax.set_xticks(np.arange(len(names))); ax.set_xticklabels([f'{n}\n({c[n]["state_size"]})' for n in names], fontsize=7)
    ax.set_ylabel('debiased error of the output-cell average\nvs the exact read (relative to class-2 HIGH)'); ax.set_title('Output representation candidates on gated sphere ROIs (dashed: 0.05)')
    ax.legend(frameon=False, fontsize=6, ncol=3)
    savefig(fig, 'stageD_output_representation_candidates_glass_surface_read_error_by_gated_roi_bars.png')


# ------------------------------------------------------------------------------------------------------------------ Stage E
def fig_E_arms(Ej):
    tab = Ej.get('table') or {}
    keys = [k for k in tab if k.startswith('S:')]
    if not keys:
        return
    regions = ('all', 'room', 'glass', 'floor_caustic')
    fig, axs = plt.subplots(1, len(regions), figsize=(3.4 * len(regions), 3.4), sharey=False)
    for i, r in enumerate(regions):
        ax = axs[i]
        for j, split in enumerate(('heldout', 'train')):
            v = [np.nanmean([x for x in tab[k][r][split] if x is not None] or [np.nan]) for k in keys]
            ax.bar(np.arange(len(keys)) + (j - 0.5) * 0.38, v, 0.38, color=SER[j], label=split if i == 0 else None)
        tol = (Ej.get('tol') or {}).get(r)
        if tol:
            ax.axhline(tol, color=INK, lw=0.8, ls='--')
        ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels([k[2:] for k in keys], rotation=45, ha='right', fontsize=7); ax.set_title(r.replace('_', ' '))
    axs[0].set_ylabel('debiased relative error (seed mean, last rung)'); axs[0].legend(frameon=False, fontsize=7)
    savefig(fig, 'stageE_existing_factorization_fit_error_by_arm_and_region_heldout_vs_training_bars.png')


def fig_E_curves():
    fs = sorted((ROOT / 'E').glob('fit_S_*_s1_k*.json'))
    if not fs:
        return
    arms = {}
    for f in fs:
        z = json.loads(f.read_text())
        arms.setdefault(z['arm'], []).append((z['steps'], z['log']))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (arm, runs) in enumerate(sorted(arms.items())):
        steps, log = max(runs, key=lambda t: t[0])
        ax.plot([l['step'] for l in log], [l['loss'] for l in log], color=SER[i % len(SER)], lw=1, label=f'{arm} ({steps // 1000}k)')
    ax.set_yscale('log'); ax.set_xlabel('step'); ax.set_ylabel('training loss'); ax.set_title('Training loss of the longest rung per arm (seed 1)')
    ax.legend(frameon=False, fontsize=6, ncol=2); ax.grid(color=GRID)
    savefig(fig, 'stageE_factor_fit_training_loss_longest_rung_per_arm_lines.png')


def main():
    global ROOT, OUT
    ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
    A, Bj, Cj, Dj, Ej = jl('A/stageA.json'), jl('B/stageB.json'), jl('C/stageC.json'), jl('D/stageD.json'), jl('E/stageE.json')
    jobs = [('renders', fig_A_renders, ()), ('f4c', fig_A_f4c_maps, ()), ('Bmaps', fig_B_maps, ()), ('Ecurves', fig_E_curves, ())]
    if A:
        jobs += [('rules', fig_A_rules, (A,)), ('fams', fig_A_families, (A,)), ('addr', fig_A_address, (A,)), ('null', fig_A_null, (A,)), ('burden', fig_A_burden, (A,))]
    if Bj:
        jobs.append(('Bmetrics', fig_B_metrics, (Bj,)))
    if Cj:
        jobs += [('Cfac', fig_C_factorial, (Cj,)), ('Clad', fig_C_ladder, (Cj,)), ('Cfloor', fig_C_floors, (Cj,)), ('Cf2', fig_C_f2, (Cj,))]
    if Dj:
        jobs.append(('Dcand', fig_D_candidates, (Dj,)))
    if Ej:
        jobs.append(('Earms', fig_E_arms, (Ej,)))
    errs = {}
    for name, fn, args in jobs:
        try:
            fn(*args)
        except Exception as e:                                                   # a figure failure never blocks the package
            errs[name] = repr(e)[:300]
    (OUT / 'figures_manifest.json').write_text(json.dumps({'figures': MANIFEST, 'errors': errs}, indent=1))
    print(json.dumps({'n': len(MANIFEST), 'errors': errs}), flush=True)


if __name__ == '__main__':
    main()
