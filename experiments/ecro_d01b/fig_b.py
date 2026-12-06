"""WL119B (D01B) reviewer figures (CPU: numpy + matplotlib; not part of the frozen decisions: no decision reads a figure).
  python fig_b.py ROOT OUTDIR        -> OUTDIR/*.png + OUTDIR/figures_manifest.json
Conventions (owner's reviewer-package rules): readable names (scene, what vs what, quantity, plot kind) and axis labels with units; a
legend for every multi-series panel; error bars and reference lines defined inside the figure; renders tone-mapped with ONE matched
exposure and compared through a signed residual map on one shared symmetric scale; every map of one quantity shares one absolute
scale over the batch (recorded in the manifest), sqrt display with colorbars in radiance / irradiance units; categorical colours in a
fixed order. Labels: counting rules and path families as defined in tracer_b.py, Stage E arms from protocol/d01b.json stage_E.arms,
thresholds from the decision JSONs / the protocol (fallback: the frozen values).
Revised after the figure review of the primary run (post-freeze, presentation only): readable labels, in-figure definitions of error
bars / thresholds / budgets, the render residual row, stored CI elements, layout. Every plotted value is read unchanged from the
decision JSONs and the run arrays; no plotted quantity was added or removed except those residual / CI / legend elements."""
import json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, FuncNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator, ScalarFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))

SER = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BAND = '#cfcfcf'                     # tolerance / rule bands (visible on white, drawn below the data)
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fd', '#9cc3f0', '#257de0', '#0b3f80', '#061f40'])
DIV = LinearSegmentedColormap.from_list('div', ['#0b3f80', '#257de0', '#d9d9d9', '#f47230', '#8a3008'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titlesize': 9, 'figure.dpi': 110, 'savefig.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
EKW = {'elinewidth': 0.8, 'capsize': 1.5, 'ecolor': INK}
RULES = ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')
FAMS = ('F0_none', 'F1_ext_refl', 'F2_simple_trans', 'F3p_int_refl', 'F3t_tir', 'F4_reentry', 'F4c_controlled_reentry', 'F5_rough')
FIXNAME = {'S': 'smooth_glass_sphere', 'R': 'rough_glass_sphere', 'M': 'index_matched_sphere', 'N': 'empty_room', 'L': 'glass_slab',
           'S_moved': 'smooth_glass_sphere_moved', 'S105': 'low_index_glass_sphere_ior105', 'R001': 'near_smooth_rough_sphere_alpha001',
           'LZ': 'glass_lens', 'LZ_O': 'opaque_lens', 'LZ_M': 'index_matched_lens', 'LZ_moved': 'glass_lens_moved', 'LZ_P': 'glass_lens_in_black_plate'}
CAMNAME = {'V0': 'main_view', 'V1': 'side_view', 'VCL': 'lens_focal_spot_zoom', 'VTL': 'through_lens_view', 'VCS': 'sphere_caustic_zoom',
           'VCC': 'ceiling_zoom'}
# counting rules and exclusive path families: definitions of tracer_b.py (module docstring, camera_b merges, _family)
RULE_LABEL = {'R0': 'R0: every vertex counts', 'R1': 'R1: consecutive delta-glass vertices merged',
              'R1x': 'R1x: consecutive object vertices merged', 'R1n': 'R1n: R1, and index-matched delta interactions never count',
              'RdtT': 'RdtT: delta glass free except external reflection', 'RdtA': 'RdtA: all delta glass free'}
FAM_LABEL = {'F0_none': 'F0: no dielectric interaction', 'F1_ext_refl': 'F1: external reflection only',
             'F2_simple_trans': 'F2: one entering run, no internal reflection', 'F3p_int_refl': 'F3p: internal reflection, no TIR',
             'F3t_tir': 'F3t: internal reflection with TIR', 'F4_reentry': 'F4: re-entry (>= 2 entering runs)',
             'F4c_controlled_reentry': 'F4c: controlled re-entry (through-run, one\nnon-dielectric vertex, through-run, emitter)',
             'F5_rough': 'F5: rough dielectric'}
LS = ['-', '--', ':', '-.', (0, (5, 1)), (0, (1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (8, 2))]   # fixed order: coincident series stay visible
MK = ['o', 's', 'D', '^', 'v', 'x', 'P', '*']
PROTO = HERE / 'protocol' / 'd01b.json'
ROOT = OUT = None
MANIFEST = {}
_PROTO = None


def proto():
    """The frozen protocol (labels, thresholds, budgets); {} when it is not next to this script."""
    global _PROTO
    if _PROTO is None:
        try:
            _PROTO = json.loads(PROTO.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            _PROTO = {}
    return _PROTO


def pget(path, default):
    """Protocol value at a dotted path, or default."""
    x = proto()
    for k in path.split('.'):
        if not isinstance(x, dict) or k not in x:
            return default
        x = x[k]
    return x


def run_scale():
    """The run's budget divisor (ROOT/SCALE, written by chain_b.sh; 1 = the frozen budgets)."""
    try:
        return int((ROOT / 'SCALE').read_text().strip())
    except (OSError, ValueError):
        return 1


def nm(s):
    return str(s).replace('_', ' ')


def fvname(k, sep=', '):
    """'LZ_P_VTL' -> 'glass lens in black plate, through lens view'."""
    fix, cam = k.rsplit('_', 1)
    return nm(FIXNAME.get(fix, fix)) + sep + nm(CAMNAME.get(cam, cam))


def arm_label(arm):
    """Stage E arm label: protocol stage_E.arms text and the arm code ('@g0': the WL119A group-0 state, fit_b.py)."""
    base = arm.split('@')[0]
    lab = (pget('stage_E.arms', {}) or {}).get(base, base)
    return lab + (', on the WL119A group-0 state (reproduction)' if arm.endswith('@g0') else '') + f' [{arm}]'


def fmt(x, spec='.3g'):
    return '?' if x is None else format(x, spec)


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


def imshow(ax, img, title, ticks=False, **kw):
    im = ax.imshow(img, **kw); ax.set_title(title, color=INK)
    if not ticks:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    return im


def blank(ax, title):
    """A panel without data (missing array): title only, no frame."""
    ax.set_title(title, color=INK2); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def cbar(fig, im, ax, label, extend='neither', **kw):
    kw = {'fraction': 0.046, 'pad': 0.02, **kw}
    c = fig.colorbar(im, ax=ax, extend=extend, **kw); c.set_label(label, color=INK2); c.ax.tick_params(colors=INK2)
    return c


def ref_files(fix, cam):
    """Path-reference passes of a fixture-view: WL119B passes p*, else the WL119A halves h*."""
    return sorted((ROOT / 'A').glob(f'ref_{fix}_{cam}_path_p*.npy')) or sorted((ROOT / 'wl119a' / 'A').glob(f'ref_{fix}_{cam}_path_h*.npy'))


def ref_img(fix, cam):
    fs = ref_files(fix, cam)
    return np.mean([np.load(f).astype(np.float64) for f in fs], 0) if fs else None


def dec_img(fix, cam):
    fs = [ROOT / 'A' / f'dec_{fix}_{cam}_s{k}.npz' for k in (0, 1)]
    if not all(f.exists() for f in fs):
        return None
    return 0.5 * sum(np.load(f)['dec'].astype(np.float64) for f in fs)


# ------------------------------------------------------------------------------------------------------------------ Stage A
def fig_A_renders():
    """Reference (Mitsuba path) and complete-estimator Q renders of the new fixture-views at one matched exposure, and the signed
    residual Q - reference (RGB-summed radiance) on one shared symmetric scale [-M, M], M = the largest |difference| over the panels."""
    fvs = [('S105', 'V0'), ('R001', 'V0'), ('LZ', 'V0'), ('LZ', 'VCL'), ('LZ', 'VTL'), ('LZ_P', 'VTL'), ('S', 'VCS'), ('S', 'VCC')]
    S = ref_img('S', 'V0')
    if S is None:
        return
    k = float(1.0 / np.percentile(S.max(-1), 99.0))
    tot = lambda D: None if D is None else D[..., 0, :].copy()        # the total bucket only (a copy: the full array is freed)
    rows = [(f, c, ref_img(f, c), tot(dec_img(f, c)), len(ref_files(f, c))) for f, c in fvs]
    res = [lum(D) - lum(P) for _, _, P, D, _ in rows if P is not None and D is not None]
    R = max(float(np.abs(r).max()) for r in res) if res else None
    clip = lambda img: 100.0 * float(np.mean(np.asarray(img, np.float64).max(-1) * k >= 1.0))     # % pixels with a channel clipped
    bud = pget('budgets_all', {}) or {}
    s = run_scale()
    sc = lambda key: max(1, int(bud[key]) // s) if key in bud else '?'                            # plan_b.sc
    npass = sorted({n for *_, n in rows if n})
    fig, axs = plt.subplots(3, len(fvs), figsize=(2.1 * len(fvs), 8.4), layout='constrained')
    im3 = None
    for i, (f, c, P, D, n) in enumerate(rows):
        hdr = f'{nm(FIXNAME[f])}\n{nm(CAMNAME[c])}'
        if P is not None:
            imshow(axs[0, i], tonemap(P, k), f'{hdr}\nreference\n({clip(P):.1f} % of pixels clipped)')
        else:
            blank(axs[0, i], f'{hdr}\nreference\nnot available')
        if D is not None:
            imshow(axs[1, i], tonemap(D, k), f'complete estimator Q\n({clip(D):.1f} % of pixels clipped)')
        else:
            blank(axs[1, i], 'complete estimator Q\nnot available')
        if P is not None and D is not None:
            im3 = imshow(axs[2, i], lum(D) - lum(P), 'Q minus reference', cmap=DIV, norm=sqrt_norm(-R, R, True))
        else:
            blank(axs[2, i], 'Q minus reference\nnot available')
        for a in axs[:, i]:
            a.title.set_fontsize(7)
    if im3 is not None:
        cbar(fig, im3, axs[2, :].tolist(), 'Q minus reference: radiance summed over RGB\n(W m$^{-2}$ sr$^{-1}$; signed sqrt scale, not clipped)',
             location='bottom', shrink=0.45, aspect=45, fraction=0.05)
    fig.suptitle(f'New fixture-views. Row 1: Mitsuba path-traced reference, mean of {"/".join(map(str, npass)) or "?"} independent passes '
                 f'x {sc("ref_spp_pass")} spp. Row 2: complete estimator Q (total), mean of 2 seeds x {sc("dec_spp_v0")} spp (main view) / '
                 f'{sc("dec_spp_other")} spp (other views){f"; budgets at SCALE {s}" if s != 1 else ""}.\n'
                 f'Rows 1-2: one exposure k = {k:.3f} = 1 / the 99th percentile (max channel) of the smooth glass sphere main-view reference '
                 f'(not shown); radiance x k clipped to [0, 1] (white = clipped; share in each title), gamma 2.2.\n'
                 f'Row 3: Q minus reference, radiance summed over RGB, on one signed sqrt scale [-M, M], M = {fmt(R)} '
                 f'(the largest |difference| over all panels).', fontsize=8)
    savefig(fig, 'stageA_new_fixture_views_reference_vs_complete_estimator_renders_matched_exposure.png', {'exposure': k, 'residual_max': R})


def fig_A_rules(A):
    """Per counting rule: LOW and HIGH share of the complete estimator's ROI radiance (receiver ROI; through-focal ROI for the
    through-lens views), per fixture-view."""
    fvs = [k for k in ('S_V0', 'R_V0', 'M_V0', 'N_V0', 'S105_V0', 'R001_V0', 'LZ_V0', 'LZ_VTL', 'LZ_P_VTL', 'LZ_M_VTL') if k in A['fixture_views']]
    roi_of = lambda k: 'through_focal' if k.endswith('VTL') else 'receiver'
    x = np.arange(len(fvs)); w = 0.8 / len(RULES)
    fig, axs = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True, layout='constrained')
    for j, part in enumerate(('LOW', 'HIGH')):
        ax = axs[j]
        for r, rn in enumerate(RULES):
            v = []; e = []
            for k in fvs:
                xr = A['fixture_views'][k]['rois'].get(roi_of(k))
                v.append(xr[rn][part][0] if xr else np.nan); e.append(2 * xr[rn][part][1] if xr else 0)
            ax.bar(x + (r - len(RULES) / 2 + 0.5) * w, v, w, yerr=e, color=SER[r], label=RULE_LABEL[rn], error_kw=EKW)
        ax.set_ylabel(f'{part} share of the\nROI radiance of Q')
        ax.set_title(f'{part}: camera events {"1-2" if part == "LOW" else ">= 3"} as counted by each rule')
        ax.set_ylim(0, 1.05); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels([f'{fvname(k)}\n({nm(roi_of(k))} ROI)' for k in fvs], rotation=30, ha='right', fontsize=7.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False, fontsize=7.5, title='counting rule',
               title_fontsize=7.5)
    fig.suptitle('Complete estimator Q: LOW / HIGH share of the ROI radiance per counting rule and fixture-view\n'
                 '(error bars ±2 SE, launch jackknife; LOW + HIGH + EMITVIS = 1 for every rule, EMITVIS = the emitter seen through delta glass only)')
    savefig(fig, 'stageA_low_and_high_share_of_receiver_radiance_by_counting_rule_and_fixture_view_bars.png')


def fig_A_families(A):
    fvs = [k for k in ('S_V0', 'R_V0', 'S105_V0', 'LZ_V0', 'LZ_VCL', 'LZ_VTL', 'LZ_P_VTL', 'LZ_M_VTL', 'S_VCS') if k in A['fixture_views']]
    roi_of = lambda k: 'through_focal' if k.endswith('VTL') else ('floor_caustic' if k == 'S_VCS' else ('focal' if k.endswith('VCL') else 'receiver'))
    fig, ax = plt.subplots(figsize=(11.5, 5.0), layout='constrained')
    bottom = np.zeros(len(fvs))
    for f, fn in enumerate(FAMS):
        v = np.array([(A['fixture_views'][k]['rois'].get(roi_of(k)) or {}).get('families', {}).get(fn, [0, 0])[0] for k in fvs])
        ax.bar(np.arange(len(fvs)), v, bottom=bottom, color=SER[f % len(SER)], label=FAM_LABEL[fn], edgecolor='white', linewidth=0.5)
        bottom += v
    ax.set_xticks(np.arange(len(fvs)))
    ax.set_xticklabels([f'{fvname(k)}\n({nm(roi_of(k))} ROI)' for k in fvs], rotation=30, ha='right', fontsize=7.5)
    ax.set_ylabel('share of the ROI radiance of Q'); ax.set_ylim(0, 1.02)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=7.5, labelspacing=0.8,
              title='path family (top to bottom\nas stacked in the bars)', title_fontsize=7.5)
    fig.suptitle('Complete estimator Q: exclusive dielectric path families per fixture-view (ROI below each bar)\n'
                 '(each path in one family by priority F5 > F4c > F4 > F3t > F3p > F2 > F1 > F0; '
                 'the shares include the emitter seen through delta glass and sum to 1)')
    savefig(fig, 'stageA_dielectric_path_family_shares_per_fixture_view_stacked_bars.png')


def fig_A_address(A):
    fvs = [k for k in A['fixture_views']]
    tol = float((A.get('rules') or {}).get('addr_c3_max', 0.001))
    x = np.arange(len(fvs)); w = 0.8 / len(RULES)
    fig, ax = plt.subplots(figsize=(13, 5.4), layout='constrained')
    for r, rn in enumerate(RULES):
        v = []; e = []
        for k in fvs:                          # the ROI with the largest finite class-3 share, and its launch-jackknife SE
            cand = [(x_[rn]['addr_c3_over_HIGH'][0], x_[rn]['addr_c3_over_HIGH'][1]) for x_ in A['fixture_views'][k]['rois'].values()]
            cand = [(u, s) for u, s in cand if u is not None and math.isfinite(u)]
            if cand:
                u, s = max(cand, key=lambda t: t[0])
                v.append(u); e.append(2 * s if s is not None and math.isfinite(s) else 0.0)
            else:
                v.append(np.nan); e.append(0.0)       # undefined (HIGH = 0 in every ROI): never drawn as a measured 0
        xs = x + (r - len(RULES) / 2 + 0.5) * w
        ax.bar(xs, v, w, yerr=e, color=SER[r], label=RULE_LABEL[rn], error_kw={**EKW, 'capsize': 0})
        for xi, u in zip(xs, v):
            if not math.isfinite(u):
                ax.text(xi, 0, 'n/a', rotation=90, fontsize=5, ha='center', va='bottom', color=INK2)
    ax.axhline(tol, color=INK, lw=0.8, ls='--')
    ax.text(1.005, tol, f'address rule\n{tol:g}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7, color=INK2)
    ax.set_yscale('symlog', linthresh=1e-4); ax.set_ylim(0, 2.0)
    ax.yaxis.set_major_locator(FixedLocator([0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}')); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(x); ax.set_xticklabels([fvname(k) for k in fvs], rotation=45, ha='right', fontsize=7)
    ax.set_xlim(-0.6, len(fvs) - 0.4)
    ax.set_ylabel('class-3 (back-face) share of HIGH,\nmaximum over the ROIs')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False, fontsize=7.5, title='counting rule',
               title_fontsize=7.5)
    fig.suptitle('Complete estimator Q: unaddressable back-face (class-3) share of the higher-order (HIGH) radiance per counting rule and fixture-view\n'
                 "(bar: maximum over the fixture-view's ROIs; error bars ±2 SE, launch jackknife, of that ROI; dashed: the 0.001 address rule; "
                 'symlog axis, linear below 1e-4, so values < 1e-4 plot as ~0)')
    savefig(fig, 'stageA_unaddressable_back_face_high_order_share_by_counting_rule_bars.png')


def fig_A_null(A):
    ni = A['null_invariance']['M_vs_N_V0']['per_roi']
    rois = list(ni)
    ru = A.get('rules') or {}
    band = float(ru.get('null_pts_min', 0.003)); sig = float(ru.get('null_sig', 2.0))
    fig, ax = plt.subplots(figsize=(10, 5.0), layout='constrained')
    w = 0.8 / len(RULES)
    lo, hi = -band, band
    for r, rn in enumerate(RULES):
        v = [ni[q][rn]['delta_LOW_share'] for q in rois]; e = [2 * ni[q][rn]['se'] for q in rois]
        ax.bar(np.arange(len(rois)) + (r - len(RULES) / 2 + 0.5) * w, v, w, yerr=e, color=SER[r], label=RULE_LABEL[rn], error_kw=EKW)
        lo = min([lo] + [a - b for a, b in zip(v, e)]); hi = max([hi] + [a + b for a, b in zip(v, e)])
    hb = ax.axhspan(-band, band, color=BAND, zorder=0, lw=0)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_yscale('symlog', linthresh=band, linscale=0.8)
    ylo = -10 ** math.ceil(math.log10(-lo)) if lo < -band else -3 * band
    yhi = 10 ** math.ceil(math.log10(hi)) if hi > band else 3 * band
    ax.set_ylim(ylo, yhi)
    ax.yaxis.set_major_locator(FixedLocator([t for t in (-1, -0.3, -0.1, -0.03, -0.01, -0.003, 0, 0.003, 0.01, 0.03, 0.1, 0.3, 1)
                                             if ylo <= t <= yhi]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}')); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(np.arange(len(rois))); ax.set_xticklabels([nm(q) for q in rois], rotation=30, ha='right')
    ax.set_xlabel('ROI (main view)')
    ax.set_ylabel('LOW-share difference\n(index-matched sphere − empty room)')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h + [hb], l + [f'±{band:g} band (the rule floor)'], loc='outside lower center', ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle('Null-interface invariance, main view, complete estimator Q: LOW share of the index-matched sphere minus the empty room, per ROI '
                 'and counting rule\n'
                 f'(symlog axis, linear within ±{band:g}; grey band ±{band:g}; rule per ROI: |Δ| ≤ max({band:g}, {sig:g} SE); '
                 'error bars ±2 SE, launch jackknife, the two renders in quadrature)')
    savefig(fig, 'stageA_index_matched_sphere_minus_empty_room_low_share_shift_by_counting_rule_bars.png')


def fig_A_burden(A):
    lb = A.get('low_burden') or {}
    keys = [k for k in ('S_V0', 'M_V0', 'LZ_V0', 'LZ_VTL') if k in lb]
    if not keys:
        return
    nrep = pget('budgets_all.deploy_reps', 16)
    fig, axs = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 4.4), sharey=True, layout='constrained')
    axs = np.atleast_1d(axs)
    spp = [1, 4, 16]
    for i, k in enumerate(keys):
        roi = 'through_focal' if k.endswith('VTL') and 'through_focal' in lb[k] else 'receiver'
        if roi not in lb[k]:
            continue
        ax = axs[i]
        for r, rn in enumerate(RULES):
            ent = [lb[k][roi].get(f'spp{s}', {}).get(rn, {}) for s in spp]
            v = [np.nan if e.get('block_median_rel_std') is None else e['block_median_rel_std'] for e in ent]
            xs = [s * 2 ** ((r - 2.5) * 0.08) for s in spp]               # display-only x offsets (coincident rules)
            for xx, e in zip(xs, ent):                                    # stored replica-bootstrap 95 % interval (see the note)
                ci = e.get('block_median_rel_std_ci95')
                if ci:
                    ax.plot([xx, xx], ci, color=SER[r], lw=2.4, alpha=0.35, solid_capstyle='butt')
            ax.plot(xs, v, ls=LS[r], marker=MK[r], mfc='none', color=SER[r], ms=4.5, lw=1.1, label=RULE_LABEL[rn])
        ax.set_xscale('log', base=2); ax.set_yscale('log')
        ax.set_xticks(spp); ax.set_xticklabels([str(s) for s in spp]); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f'{fvname(k)}\n({nm(roi)} ROI)', fontsize=8); ax.set_xlabel('samples per pixel')
        ax.grid(color=GRID); ax.set_axisbelow(True)
    axs[0].yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0))); axs[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel(f'median over 8 x 8 blocks of the\nrelative std of the deployable\nLOW over {nrep} replicas')
    h, l = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=2.4, alpha=0.35)); l.append('stored replica-bootstrap 95 % interval (see the title)')
    fig.legend(h, l, loc='outside lower center', ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle(f'Deployable LOW estimator: block noise over {nrep} replicas vs samples per pixel, per counting rule (log-log; markers '
                 'offset slightly in x to separate coincident rules)\n'
                 'Vertical bars: the stored replica-bootstrap 95 % intervals; they lie below the points because a with-replacement resample '
                 f'of {nrep} replicas biases the std low,\nso they show the resampling spread, not an interval centred on the point')
    savefig(fig, 'stageA_deployable_low_estimator_relative_noise_vs_samples_per_pixel_by_counting_rule_lines.png')


def fig_A_f4c_maps():
    fvs = [('LZ', 'VTL'), ('LZ_P', 'VTL'), ('LZ_M', 'VTL')]
    imgs = []
    for f, c in fvs:
        D = dec_img(f, c)
        if D is None:
            return
        b = 2 + 6 * 6 + 6 * 3 + 3 + 3 + FAMS.index('F4c_controlled_reentry')       # tracer_b.B_FAM + the F4c family index (= 68)
        tot = lum(D[..., 0, :]); f4 = lum(D[..., b, :])
        imgs.append((f, f4, tot))
    M = max(float(np.percentile(x[2], 99.5)) for x in imgs)
    fig, axs = plt.subplots(2, 3, figsize=(10, 7.6), layout='constrained')
    for i, (f, f4, tot) in enumerate(imgs):
        im = imshow(axs[0, i], tot, f'{nm(FIXNAME[f])}\nQ total', cmap=SEQ, norm=sqrt_norm(0, M))
        imshow(axs[1, i], f4, f'{nm(FIXNAME[f])}\nQ controlled re-entry part (F4c)', cmap=SEQ, norm=sqrt_norm(0, M))
    cbar(fig, im, axs.ravel().tolist(), 'radiance summed over RGB (W m$^{-2}$ sr$^{-1}$; sqrt scale; values above the top are clipped)',
         extend='max', shrink=0.85)
    fig.suptitle('Through-lens view, complete estimator Q (mean of 2 seeds): total radiance (top) vs its controlled re-entry family F4c '
                 '(bottom), one shared scale\n'
                 f'(F4c: camera -> entering through-run -> one non-dielectric vertex -> entering through-run -> emitter; scale top M = {M:.3g} '
                 '= 99.5th percentile of the totals)')
    savefig(fig, 'stageA_through_lens_view_total_and_controlled_reentry_radiance_maps_shared_scale.png', {'radiance_max': M})


# ------------------------------------------------------------------------------------------------------------------ Stage B
def fig_B_maps():
    out = []
    for pose in ('LZ', 'LZ_moved'):
        zs = sorted((ROOT / 'B').glob(f'photons_{pose}_s*.npz'))
        an = ROOT / 'B' / f'analytic_{pose}_ior1.5.npz'
        if not zs or not an.exists():
            continue
        Em = np.mean([np.load(z)['direct'] + np.load(z)['object'] for z in zs], 0)
        a = np.load(an); Ea = a['direct'] + a['object']
        g = json.loads(str(np.load(zs[0])['grid']))                 # [iz, ix] maps (tracer_b.floor_photons; analyzeB asserts the same grid)
        (cx, cz), h = g['centre_xz'], float(g['half'])
        try:
            na = json.loads(str(a['meta'])).get('reps', '?')
        except (KeyError, ValueError):
            na = '?'
        out.append((pose, Em, Ea, [cx - h, cx + h, cz - h, cz + h], len(zs), na))
    if not out:
        return
    M = max(max(float(e.max()), float(a.max())) for _, e, a, *_ in out); D = max(float(np.abs(e - a).max()) for _, e, a, *_ in out)
    # height: the square maps must be width-limited, otherwise constrained layout under-reserves the title / label rows
    fig, axs = plt.subplots(len(out), 3, figsize=(11.5, 4.1 * len(out) + 1.6), layout='constrained', squeeze=False)
    for i, (pose, Em, Ea, ext, n, na) in enumerate(out):
        kw = dict(origin='lower', extent=ext, ticks=True)
        im = imshow(axs[i, 0], Em, f'{nm(FIXNAME[pose])}: Mitsuba light tracing\n(mean of {n} replicas)', cmap=SEQ, norm=sqrt_norm(0, M), **kw)
        imshow(axs[i, 1], Ea, f'{nm(FIXNAME[pose])}: independent analytic trace\n(mean of {na} replicas)', cmap=SEQ, norm=sqrt_norm(0, M), **kw)
        im3 = imshow(axs[i, 2], Em - Ea, f'{nm(FIXNAME[pose])}:\nMitsuba minus analytic', cmap=DIV, norm=sqrt_norm(-D, D, True), **kw)
        for ax in axs[i]:
            ax.title.set_fontsize(8); ax.set_xlabel('floor x (m)', fontsize=8); ax.tick_params(labelsize=7)
        axs[i, 0].set_ylabel('floor z (m)', fontsize=8)
    cbar(fig, im, axs[:, :2].ravel().tolist(), 'floor irradiance, colour channel 0 (W m$^{-2}$; sqrt scale)', location='bottom',
         shrink=0.7, aspect=40, fraction=0.05)
    cbar(fig, im3, axs[:, 2].tolist(), 'Mitsuba minus analytic (W m$^{-2}$; signed sqrt scale)', location='bottom', shrink=0.95,
         aspect=20, fraction=0.05)
    fig.suptitle('Glass lens, 1 m x 1 m floor window: first-floor-hit irradiance = direct + via the lens (>= 1 delta interaction with the lens: '
                 'refracted or Fresnel-reflected)\n'
                 f'one colour channel (channel 0); one shared scale per quantity: irradiance top {M:.3g} W m$^{{-2}}$, difference ±{D:.3g} W m$^{{-2}}$ '
                 '(the largest values over both poses; not clipped)')
    savefig(fig, 'stageB_glass_lens_floor_irradiance_mitsuba_light_tracing_vs_analytic_trace_maps_and_difference.png', {'irradiance_max': M, 'diff_max': D})


# metric definitions: lens_analytic_b.map_metrics (FOCAL_R 0.10 m, ANNULUS_R 0.30 m about the chief-ray foot)
B_METRIC_LABEL = {'centroid_dist_from_foot': 'through-lens power centroid:\ndistance from the chief-ray foot (m)',
                  'r50': 'r50: radius about the centroid holding\n50 % of the through-lens power (m)',
                  'r80': 'r80: radius about the centroid holding\n80 % of the through-lens power (m)',
                  'through_lens_power_W': 'through-lens floor power\nin the window (W)',
                  'concentration': 'concentration: (direct + lens) power in the r50\ndisc / analytic no-lens power there (ratio)',
                  'annulus_deficit_W': 'shadow-annulus deficit: no-lens minus actual\npower, 0.10-0.30 m about the foot (W)'}


def fig_B_metrics(Bj):
    pv = Bj.get('photon_vs_analytic', {})
    keys = ['centroid_dist_from_foot', 'r50', 'r80', 'through_lens_power_W', 'concentration', 'annulus_deficit_W']
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.6), layout='constrained')
    for i, k in enumerate(keys):
        ax = axs.flat[i]
        for j, pose in enumerate(('LZ', 'LZ_moved')):
            r = pv.get(pose, {}).get(k)
            if not r:
                continue
            first = (i == 0 and j == 0)
            ax.fill_between([j - 0.32, j + 0.32], r['analytic'] - r['tol'], r['analytic'] + r['tol'], color=BAND, lw=0, zorder=0,
                            label='analytic ± tolerance' if first else None)
            ax.errorbar([j - 0.1], [r['mitsuba']], yerr=[2 * r['se']], fmt='o', color=SER[0], ms=4.5, capsize=2.5, elinewidth=1,
                        label='Mitsuba light tracing, mean (bar: ±2 SE of the Mitsuba − analytic difference)' if first else None)
            ax.plot([j + 0.1], [r['analytic']], 's', color=SER[1], ms=4.5, label='independent analytic trace, mean' if first else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['glass lens', 'glass lens moved'], fontsize=7.5); ax.set_xlim(-0.6, 1.6)
        ax.set_title(B_METRIC_LABEL[k], fontsize=8)
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.tick_params(axis='y', labelsize=7)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False, fontsize=7.5)
    fig.suptitle(f'Glass lens focal metrics on the 1 m x 1 m floor window: Mitsuba light tracing ({pget("budgets_all.photon_reps", "?")} replicas) '
                 f'vs the independent analytic trace ({pget("budgets_all.lens_analytic_reps", "?")} replicas)\n'
                 'pass iff |Mitsuba − analytic| ≤ tolerance + 2 SE, i.e. iff the blue bar reaches the grey band (tolerance: 0.002 m for the '
                 'centroid, else 2 % / 1 % / 3 % / 3 % of the analytic value)')
    savefig(fig, 'stageB_glass_lens_focal_metrics_mitsuba_vs_analytic_dots.png')


# ------------------------------------------------------------------------------------------------------------------ Stage C
def fig_C_factorial(Cj):
    f = (Cj.get('C2_factorial') or {}).get('corners') or {}
    keys = [k for k in f if k.split('|')[1] in ('s16r0', 'sconvA')]
    if not keys:
        return
    keys = sorted(keys, key=lambda k: (k.split('|')[0], k.split('|')[1], k.split('|')[2]))
    OPS = {'chain': 'chain-set operator', 'exc1': 'WL119A EXC operator', 'exc2': 'second EXC operator'}
    SRC = {'s16r0': 's16 r0', 'sconvA': 's_conv A'}
    MEAS = {'om': 'frame', 'ws': 'true W_s'}
    tol = pget('stage_C.selection.bin_tol', 0.10)
    ops = [o for o in OPS if any(k.split('|')[0] == o for k in keys)]
    pos = {}
    for o, op in enumerate(ops):                                   # grouped by operator, one gap between the groups
        for j, k in enumerate([k for k in keys if k.split('|')[0] == op]):
            pos[k] = o * 5 + j
    fig, ax = plt.subplots(figsize=(11, 5.0), layout='constrained')
    for o, op in enumerate(ops):
        ks = [k for k in keys if k.split('|')[0] == op]
        v = [f[k]['bin'] for k in ks]
        lo = [f[k]['bin'] - f[k]['bin_ci95'][0] for k in ks]; hi = [f[k]['bin_ci95'][1] - f[k]['bin'] for k in ks]
        ax.bar([pos[k] for k in ks], v, 0.8, yerr=[lo, hi], color=SER[o], label=OPS.get(op, op), error_kw=EKW)
    ax.axhline(tol, color=INK, lw=0.8, ls='--')
    ax.set_xticks([pos[k] for k in keys])
    ax.set_xticklabels([f'{SRC.get(k.split("|")[1], k.split("|")[1])}\n{MEAS.get(k.split("|")[2], k.split("|")[2])}' for k in keys],
                       fontsize=7.5)
    ax.set_xlabel('source corner (s16 r0 = deployable source, s16 recipe, realisation r0; s_conv A = converged source, set A)\n'
                  'and measure (frame = the frame measure of the WL119A EXC convention; true W_s = the true measure)', fontsize=8)
    ax.set_ylabel('debiased relative error vs the\nexact first event (bin level)')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.legend(title='operator', frameon=False, fontsize=7.5, title_fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.suptitle('Smooth glass sphere, 160 Stage C2 lights: first-event glass-response error per operator x source x measure corner of the '
                 'factorial\n(source corners shown: s16 realisation r0 and s_conv set A; error bars: 95 % CI, bootstrap over lights; '
                 f'dashed: Stage C bin tolerance {tol:g})')
    savefig(fig, 'stageC_first_event_glass_response_error_operator_source_measure_factorial_bars.png')


def fig_C_ladder(Cj):
    lad = (Cj.get('C5_ladder') or {}).get('sph') or {}
    if not lad:
        return
    LEV = {1: 'coarse (spatial level 1)', 2: 'h2 (spatial level 2)', 4: 'spr (spatial level 4)', 8: 'f8 (spatial level 8)'}
    # (key, label, marker, line style, display-only x factor: the three sources of one rung share its state size)
    SRCS = (('conv_select', 'converged source, selection lights', 'o', '-', 1.0),
            ('dep1_select', 'deployable source, selection lights', '^', '--', 1.12),
            ('conv_heldout', 'converged source, held-out C2 lights', 's', ':', 1 / 1.12))
    tol = pget('stage_C.selection.bin_tol', 0.10)
    n_of = lambda key: next((v[key]['bin'].get('n') for v in lad.values() if v.get(key)), '?')
    levels = sorted({v['level'] for v in lad.values()})
    fig, ax = plt.subplots(figsize=(9.6, 5.8), layout='constrained')
    for li, lev in enumerate(levels):
        rungs = sorted([v for v in lad.values() if v['level'] == lev], key=lambda v: v['m'])
        for key, lab, mk, ls, fx in SRCS:
            x = [v['n_in'] * fx for v in rungs]
            y = [v[key]['bin']['pooled'] for v in rungs]
            ci = [v[key]['bin'].get('ci95') or [np.nan, np.nan] for v in rungs]
            ax.errorbar(x, y, yerr=[[a - c[0] for a, c in zip(y, ci)], [c[1] - a for a, c in zip(y, ci)]], marker=mk, ls=ls,
                        mfc='white' if key == 'conv_heldout' else SER[li], color=SER[li], ms=5, lw=1.1, capsize=2, elinewidth=0.8)
        for q, v in enumerate(rungs):          # rung label: left of the rung, the last rung of a level right of it (off its own line)
            last = q == len(rungs) - 1 and len(rungs) > 1
            ax.annotate(f'{LEV.get(lev, lev).split()[0]} m{v["m"]}',
                        (v['n_in'] * (1.12 if last else 1 / 1.12), v['dep1_select' if last else 'conv_heldout']['bin']['pooled']),
                        fontsize=7, color=SER[li], xytext=(7, 0) if last else (-6, -2), textcoords='offset points',
                        ha='left' if last else 'right', va='center' if last else 'top')
    xs = sorted({v['n_in'] for v in lad.values()})
    ax.set_xscale('log'); ax.set_xticks(xs); ax.set_xticklabels([f'{x:,}' for x in xs], fontsize=7.5)
    ax.xaxis.set_minor_locator(NullLocator())
    hl = [Line2D([], [], color=SER[li], lw=2, label=LEV.get(lev, f'level {lev}')) for li, lev in enumerate(levels)]
    hl += [Line2D([], [], color=INK2, marker=mk, ls=ls, mfc='white' if key == 'conv_heldout' else INK2, label=f'{lab} (n = {n_of(key)})')
           for key, lab, mk, ls, _ in SRCS]
    hl.append(Line2D([], [], color=INK, lw=0.8, ls='--', label=f'selection bin tolerance {tol:g}'))
    ax.axhline(tol, color=INK, lw=0.8, ls='--')
    ax.set_xlabel('input state size (cells x 64 bins x m angular sub-bins); the three sources of a rung are offset slightly in x')
    ax.set_ylabel('debiased relative error vs the exact first event (bin level)')
    ax.grid(color=GRID); ax.set_axisbelow(True)
    fig.legend(handles=hl, frameon=False, fontsize=7.5, ncol=2, loc='outside lower center')
    ax.set_title('Smooth glass sphere: source-encoding resolution ladder; lines join the angular sub-bins m1 -> m4 -> m16 of one spatial level\n'
                 '(rung labels beside each rung; selection lights = 128 training C2 lights + 256 dictionary lights; '
                 'error bars 95 % CI, bootstrap over lights)', fontsize=9)
    savefig(fig, 'stageC_source_encoding_resolution_ladder_first_event_error_vs_input_state_size_lines.png')


def fig_C_floors(Cj):
    fl = Cj.get('C3_floor')
    if not fl:
        return
    tol = pget('stage_C.rules.tol_info', 0.10)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    lc = fl['learning_curve']
    n = sorted(int(k) for k in lc)
    KIND = {'unconstrained': 'unconstrained ridge decoder (used by the decision)', 'nonneg': 'nonnegative (projected) decoder (descriptive)'}
    for j, kind in enumerate(('unconstrained', 'nonneg')):
        y = [lc[str(k)][kind]['bin'] for k in n]; e = [[lc[str(k)][kind]['bin'] - lc[str(k)][kind]['bin_ci95'][0] for k in n], [lc[str(k)][kind]['bin_ci95'][1] - lc[str(k)][kind]['bin'] for k in n]]
        axs[0].errorbar(n, y, yerr=e, fmt='o-', color=SER[j], ms=4, capsize=2, label=KIND[kind])
    axs[0].axhline(tol, color=INK, lw=0.8, ls='--', label=f'Stage C information tolerance {tol:g}')
    nho = lc[str(n[-1])]['unconstrained'].get('n', '?')
    axs[0].set_xlabel('training dictionary lights'); axs[0].set_ylabel('held-out debiased relative error vs\nthe exact first event (bin level)')
    axs[0].set_title(f'Best linear decoder: coarse source s_conv -> exact first event F1\n(held-out dictionary lights n = {nho}; '
                     'error bars 95 % CI, bootstrap over lights)', fontsize=8.5)
    axs[0].set_xticks(n); axs[0].set_xticklabels([str(k) for k in n])
    axs[0].legend(frameon=False, fontsize=7.5); axs[0].grid(color=GRID); axs[0].set_axisbelow(True)
    loc = (Cj.get('C6_locality') or {}).get('floor', {})
    fam = fl.get('family_transfer_E1_fields') or {}
    bars = [('full linear decoder', fl['floor_at_1536']['unconstrained'], 'held-out dictionary lights'),
            ('per-patch (local) decoder', loc.get('heldout_dictionary') or {}, 'held-out dictionary lights'),
            ('full decoder applied to\nroom-reflected incident\nfields (E1)', fam.get('unconstrained') or {}, nm(fam.get('lights', 'lights')))]
    v = [b[1].get('bin', np.nan) for b in bars]
    ci = [b[1].get('bin_ci95') or [np.nan, np.nan] for b in bars]
    axs[1].bar(range(len(bars)), v, 0.6, yerr=[[a - c[0] for a, c in zip(v, ci)], [c[1] - a for a, c in zip(v, ci)]], color=SER[:3],
               error_kw=EKW)
    axs[1].set_xticks(range(len(bars)))
    axs[1].set_xticklabels([f'{b[0]}\n(n = {b[1].get("n", "?")}:\n{b[2]})'.replace(' + the ', ' +\nthe ') for b in bars], fontsize=7)
    axs[1].axhline(tol, color=INK, lw=0.8, ls='--')
    axs[1].set_ylabel('held-out debiased relative error vs\nthe exact first event (bin level)')
    axs[1].set_title('Floors at 1,536 training lights: information vs locality vs incident-field family\n'
                     f'(unconstrained ridge decoders; error bars 95 % CI, bootstrap over lights; dashed: {tol:g})', fontsize=8.5)
    axs[1].grid(axis='y', color=GRID); axs[1].set_axisbelow(True)
    fig.suptitle('Smooth glass sphere: decoder-independent information floor of the coarse source encoding (ridge decoders, '
                 'lambda by 5-fold cross-validation on the training lights)')
    savefig(fig, 'stageC_first_event_decoder_information_floor_learning_curve_and_locality_bars.png')


def fig_C_f2(Cj):
    f2 = Cj.get('C7_f2') or {}
    r = f2.get('rungs') or {}
    order = ['room_patch', 'bin_s', 'bin_E1', 'state_E1', 'state_frame', 'exc1']
    order = [k for k in order if k in r]
    if not order:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout='constrained')
    x = np.arange(len(order))
    ax.bar(x - 0.2, [r[k]['bin_pooled_heldout'] for k in order], 0.4, color=SER[0], label='bin level')
    ax.bar(x + 0.2, [r[k]['cell_pooled_heldout'] for k in order], 0.4, color=SER[1], label='cell level (cosine-weighted)')
    lab = {'room_patch': 'room patch\naveraging', 'bin_s': 'cell-uniform\ntrue measure', 'bin_E1': 'state-ray\nmeasure', 'state_E1': 'state-ray\nquadrature',
           'state_frame': 'frame\nmeasure', 'exc1': 'WL119A EXC\noperator'}
    ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in order], fontsize=7.5)
    ax.set_xlabel('information rung (predictor of the exact single flight)')
    ax.set_ylabel('debiased relative error vs the exact\nsingle flight (pooled, red channel)')
    ax.legend(frameon=False, fontsize=7.5, loc='upper left')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.set_title('Smooth glass sphere, glass single flight (light -> one room vertex -> glass run -> out), NEE scope: information ladder\n'
                 '(two separate error measures per rung, pooled over the 32 held-out C2 lights 128-159; no CI stored)', fontsize=9)
    savefig(fig, 'stageC_glass_single_flight_second_event_information_ladder_bars.png')


# ------------------------------------------------------------------------------------------------------------------ Stage D
def fig_D_candidates(Dj):
    c = Dj.get('candidates') or {}
    if not c:
        return
    names = sorted(c, key=lambda k: c[k]['state_size'])
    rois = sorted({r for v in c.values() for r in v['rois']})
    tol = float((Dj.get('rules') or {}).get('tol', 0.05))
    nl = next((x.get('n_launch') for v in c.values() for x in v['rois'].values() if x.get('n_launch')), None)
    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout='constrained')
    w = 0.8 / max(len(rois), 1)
    for j, rr in enumerate(rois):
        v = [c[n]['rois'].get(rr, {}).get('eps', np.nan) for n in names]; e = [2 * c[n]['rois'].get(rr, {}).get('se', 0) for n in names]
        fv, roi = rr.split(':', 1) if ':' in rr else (rr, rr)
        cam = fv.rsplit('_', 1)[-1]
        ax.bar(np.arange(len(names)) + (j - len(rois) / 2 + 0.5) * w, v, w, yerr=e, color=SER[j % len(SER)],
               label=f'{nm(CAMNAME.get(cam, cam))}: {nm(roi)} ROI', error_kw=EKW)
    ht = ax.axhline(tol, color=INK, lw=0.8, ls='--')
    ax.set_xticks(np.arange(len(names))); ax.set_xticklabels([f'{nm(n)}\n({c[n]["state_size"]:,} states)' for n in names], fontsize=7.5)
    levels = sorted({n.rsplit('_m', 1)[0] for n in names}, key=lambda s: min(c[n]['state_size'] for n in names if n.startswith(s + '_m')))
    ax.set_xlabel(f'output representation candidate: spatial level ({" / ".join(levels)}) x angular sub-bins m (state size)')
    ax.set_ylabel('debiased error of the output-cell average\nvs the exact read (relative to class-2 HIGH)')
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h + [ht], l + [f'Stage D tolerance {tol:g}'], loc='outside lower center', ncol=4, frameon=False, fontsize=7.5)
    fixes = sorted({rr.split(':', 1)[0].rsplit('_', 1)[0] for rr in rois})
    fig.suptitle(f'{nm(FIXNAME.get(fixes[0], fixes[0])).capitalize() if len(fixes) == 1 else "Output candidates"}: '
                 'output representation candidates on the gated ROIs\n'
                 '(error bars ±2 SE, launch jackknife' + (f' over {len(nl)} seeds x {nl[0]} launches' if nl and len(set(nl)) == 1 else '') +
                 f'; dashed: Stage D tolerance {tol:g})')
    savefig(fig, 'stageD_output_representation_candidates_glass_surface_read_error_by_gated_roi_bars.png')


# ------------------------------------------------------------------------------------------------------------------ Stage E
def fig_E_arms(Ej):
    tab = Ej.get('table') or {}
    keys = [k for k in tab if k.startswith('S:')]
    if not keys:
        return
    regions = ('all', 'room', 'glass', 'floor_caustic')
    tolj = Ej.get('tol') or {}
    rungs = sorted({(Ej.get('status') or {}).get(k, {}).get('last_rung') for k in keys} - {None})
    nseed = max(len(tab[k][r][s]) for k in keys for r in regions for s in ('heldout', 'train'))
    y = np.arange(len(keys))[::-1].astype(float); h = 0.38                # first arm on top
    fig, axs = plt.subplots(1, len(regions), figsize=(3.0 * len(regions) + 3.2, 0.5 * len(keys) + 2.4), sharey=True, layout='constrained')
    for i, r in enumerate(regions):
        ax = axs[i]
        for j, split in enumerate(('heldout', 'train')):
            ys = y + (0.5 - j) * h                                          # held-out above training within an arm
            v = [np.nanmean([x for x in tab[k][r][split] if x is not None] or [np.nan]) for k in keys]
            ax.barh(ys, v, h, color=SER[j], label=(('held-out lights 128-159' if split == 'heldout' else 'training lights 0-127') +
                                                     f', mean of {nseed} seeds') if i == 0 else None)
            for y0, k in zip(ys, keys):
                s = [x for x in tab[k][r][split] if x is not None]
                ax.plot(s, [y0] * len(s), 'o', color=INK, ms=2.5, label='single seed' if (i == 0 and j == 0 and k == keys[0]) else None)
        tol = tolj.get(r)
        if tol:
            ax.axvline(tol, color=INK, lw=0.9, ls='--', label='tolerance (pass iff the held-out error of every seed ≤ tolerance)' if i == 0 else None)
            ax.set_title(f'{nm(r)} region\n(tolerance {tol:.4f})')
        else:
            ax.set_title(f'{nm(r)} region\n(report only: no tolerance)')
        ax.set_xlabel('debiased relative error'); ax.set_xlim(left=0)
        ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
    axs[0].set_yticks(y); axs[0].set_yticklabels([arm_label(k[2:]) for k in keys], fontsize=7.5)
    axs[0].tick_params(axis='y', length=0)
    hl = dict(zip(*axs[0].get_legend_handles_labels()[::-1]))           # label -> handle; bars first, then seeds and the tolerance
    order = sorted(hl, key=lambda s: (not s.startswith('held-out'), not s.startswith('training'), not s.startswith('single'), s))
    fig.legend([hl[s] for s in order], order, loc='outside lower center', ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle('Smooth glass sphere, C2 set S: existing ECRO factorization fitted at fixed geometry, error per arm and region at the last rung'
                 + (f' ({"/".join(f"{x // 1000}k" for x in rungs)} steps)' if rungs else '') + '\n'
                 '(arm labels: protocol stage_E.arms; Bq[g] = the once-scattered sender of the glass rows, W_s = the true measure, as in fit_b.py)')
    savefig(fig, 'stageE_existing_factorization_fit_error_by_arm_and_region_heldout_vs_training_bars.png')


def fig_E_curves():
    fs = sorted((ROOT / 'E').glob('fit_S_*_s1_k*.json'))
    if not fs:
        return
    arms = {}
    for f in fs:
        z = json.loads(f.read_text())
        arms.setdefault(z['arm'], []).append((z['steps'], z['log']))
    fig, ax = plt.subplots(figsize=(8.8, 5.6), layout='constrained')
    na = len(arms)
    for i, (arm, runs) in enumerate(sorted(arms.items())):
        steps, log = max(runs, key=lambda t: t[0])
        ax.plot([l['step'] for l in log], [l['loss'] for l in log], color=SER[i % len(SER)], lw=1.1,
                ls=(0, (7, 3)) if arm.endswith('@g0') else LS[i % len(LS)], marker=MK[i % len(MK)], ms=4, mfc='none',
                markevery=(i % max(na, 1), max(na, 1)), label=f'{arm_label(arm)}, {steps // 1000}k steps')
    ax.set_yscale('log'); ax.set_xlabel('optimizer step')
    ax.set_ylabel('training loss (model86 loss vs the replica-mean\ntarget; mean over each 1,000-step logging interval)')
    ax.grid(color=GRID); ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, ncol=2, loc='outside lower center')
    ax.set_title('Smooth glass sphere, C2 set S: training loss of the longest rung per arm, seed 1\n'
                 '(line style and marker per arm: coinciding curves stay distinguishable; markers staggered between arms)', fontsize=9)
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
            plt.close('all')
    (OUT / 'figures_manifest.json').write_text(json.dumps({'figures': MANIFEST, 'errors': errs}, indent=1))
    print(json.dumps({'n': len(MANIFEST), 'errors': errs}), flush=True)


if __name__ == '__main__':
    main()
