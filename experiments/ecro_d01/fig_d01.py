"""WL119A (D01) reviewer figures (CPU only: numpy + matplotlib; process pool over figures).
  python fig_d01.py ROOT OUTDIR        -> OUTDIR/*.png + OUTDIR/figures_manifest.json
Conventions: readable names; renders tone-mapped with ONE matched exposure; every map of one quantity type shares one absolute scale over
the whole batch (block HIGH error, signed missing light, signed HIGH change), sqrt display with colorbars in radiance units (RGB sum);
categorical colours in fixed order (dataviz reference palette)."""
import json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, FuncNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import metrics_d01 as Mx  # noqa: E402

SER = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fd', '#9cc3f0', '#257de0', '#0b3f80', '#061f40'])
DIV = LinearSegmentedColormap.from_list('div', ['#0b3f80', '#257de0', '#d9d9d9', '#f47230', '#8a3008'])
K_HIGH, K_LOW = [5, 6], [1, 2, 3, 4]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titlesize': 9, 'figure.dpi': 110, 'savefig.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
ROOT = OUT = None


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


def block_map(x, m, b=8):
    """8 x 8 block means of a scalar image over the ROI pixels (NaN where fewer than 16 ROI pixels), upsampled to the image grid."""
    H, W = x.shape
    xs = (x * m).reshape(H // b, b, W // b, b).sum((1, 3)); cs = m.reshape(H // b, b, W // b, b).sum((1, 3))
    v = np.where(cs >= 16, xs / np.maximum(cs, 1), np.nan)
    return np.kron(v, np.ones((b, b)))


def ro(name):
    z = [np.load(ROOT / 'C' / f'ro_{name}_s{k}.npz') for k in (0, 1)]
    cfg = json.loads(str(z[0]['cfg']))
    return z, C.rois(z[0]['cls'], z[0]['P'], cfg), cfg


def high_mean(z):
    return 0.5 * (lum(z[0]['dec'][..., K_HIGH, :].sum(-2)) + lum(z[1]['dec'][..., K_HIGH, :].sum(-2)))


def read_mean(z, ta, tb):
    return 0.5 * (lum(z[0]['rd'][..., ta, :, :].sum(-2)) + lum(z[1]['rd'][..., tb, :, :].sum(-2)))


def exists(*p):
    return all((ROOT / q).exists() for q in p)


def savefig(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight', facecolor='white'); plt.close(fig)
    return name


def imshow(ax, img, title, **kw):
    im = ax.imshow(img, **kw); ax.set_title(title, color=INK); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def cbar(fig, im, ax, label):
    c = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); c.set_label(label, color=INK2); c.ax.tick_params(colors=INK2)


# ------------------------------------------------------------------------------------------------------------------ scales
def scales():
    """Batch-wide absolute scales: matched exposure, max HIGH block error, max |P - B|, max |HIGH change|, max HIGH level."""
    S = {}
    ref = 0.5 * (np.load(ROOT / 'A' / 'ref_S_V0_path_h0.npy') + np.load(ROOT / 'A' / 'ref_S_V0_path_h1.npy'))
    S['exposure'] = float(1.0 / np.percentile(ref.max(-1), 99.0))
    mpb = []
    for fix in ('S', 'R', 'O', 'M', 'N', 'L'):
        if exists(f'A/ref_{fix}_V0_path_h0.npy', f'A/barm_{fix}_V0_s0.npy'):
            P = 0.5 * (np.load(ROOT / 'A' / f'ref_{fix}_V0_path_h0.npy') + np.load(ROOT / 'A' / f'ref_{fix}_V0_path_h1.npy'))
            B = 0.5 * (np.load(ROOT / 'A' / f'barm_{fix}_V0_s0.npy')[..., 3, :] + np.load(ROOT / 'A' / f'barm_{fix}_V0_s1.npy')[..., 3, :])
            mpb.append(np.percentile(np.abs(lum(P) - lum(B)), 99.9))
    S['missing_max'] = float(max(mpb)) if mpb else 1.0
    un, hi = [], []
    for fix in ('S', 'R', 'O', 'M', 'N', 'L'):
        if exists(f'A/dec_{fix}_V0_s0.npy', f'A/dec_{fix}_V0_s1.npy'):
            D = 0.5 * (np.load(ROOT / 'A' / f'dec_{fix}_V0_s0.npy').astype(np.float64) + np.load(ROOT / 'A' / f'dec_{fix}_V0_s1.npy'))
            un.append(np.percentile(lum(D[..., [5, 6, 7], :].sum(-2)), 99.9)); hi.append(np.percentile(lum(D[..., [10, 13], :].sum(-2)), 99.9))
    S['unreach_max'] = float(max(un)) if un else 1.0
    S['high_map_max'] = float(max(hi)) if hi else 1.0
    errs, levels, dh = [], [], []
    for name, pairs in err_sources():
        z, rois, cfg = ro(name)
        m = rois['receiver'] | rois['object']
        h = high_mean(z); levels.append(np.nanmax(block_map(h, m)))
        for ta, tb in pairs:
            errs.append(np.nanmax(np.abs(block_map(read_mean(z, ta, tb), m) - block_map(h, m))))
    S['high_block_err_max'] = float(max(errs)) if errs else 1.0
    S['high_level_max'] = float(max(levels)) if levels else 1.0
    if exists('C/ro_E_f0_s0.npz'):
        z0, r0, _ = ro('E_f0'); h0 = high_mean(z0)
        for f in range(1, 8):
            if exists(f'C/ro_E_f{f}_s0.npz'):
                z, rois, _ = ro(f'E_f{f}')
                m = rois['receiver'] & r0['receiver']
                dh.append(np.nanmax(np.abs(block_map(high_mean(z) - h0, m))))
    S['high_change_max'] = float(max(dh)) if dh else 1.0
    return S


def err_sources():
    out = []
    for fix in ('S', 'O'):
        if exists(f'C/ro_C1_{fix}_s0.npz'):
            out.append((f'C1_{fix}', [(0, 1), (2, 3)]))
        if exists(f'C/ro_C1_{fix}_spr_s0.npz'):
            out.append((f'C1_{fix}_spr', [(0, 1)]))
    for fn in sorted((ROOT / 'C').glob('ro_D_v*_s0.npz')):
        name = fn.name[3:-7]
        n = np.load(fn)['rd'].shape[2]
        out.append((name, [(0, 1)] + [(t, t) for t in range(2, n)]))
    for fn in sorted((ROOT / 'C').glob('ro_E_f*_s0.npz')):
        name = fn.name[3:-7]
        n = np.load(fn)['rd'].shape[2]
        out.append((name, [(t, t) if t >= 2 else (0, 1) for t in range(0, n, 1) if t != 1]))
    return out


# ------------------------------------------------------------------------------------------------------------------ Stage A
FIXNAME = {'S': 'smooth_glass_sphere', 'R': 'rough_glass_sphere', 'O': 'opaque_sphere_control', 'M': 'index_matched_sphere_null',
           'N': 'no_object', 'L': 'glass_slab', 'S_moved': 'smooth_glass_sphere_moved', 'O_moved': 'opaque_sphere_moved'}


def fig_stageA_fixture(args):
    fix, S = args
    A = ROOT / 'A'
    if not exists(f'A/ref_{fix}_V0_path_h0.npy', f'A/barm_{fix}_V0_s0.npy', f'A/dec_{fix}_V0_s0.npy'):
        return None
    P = 0.5 * (np.load(A / f'ref_{fix}_V0_path_h0.npy') + np.load(A / f'ref_{fix}_V0_path_h1.npy'))
    B = 0.5 * (np.load(A / f'barm_{fix}_V0_s0.npy')[..., 3, :] + np.load(A / f'barm_{fix}_V0_s1.npy')[..., 3, :])
    D = 0.5 * (np.load(A / f'dec_{fix}_V0_s0.npy').astype(np.float64) + np.load(A / f'dec_{fix}_V0_s1.npy'))
    unreach = lum(D[..., [5, 6, 7], :].sum(-2))          # R0 UNREACH events 1, 2, 3+ (light-side-delta family)
    high = lum(D[..., [10, 13], :].sum(-2))              # R1 REACH + UNREACH events >= 3
    fig, ax = plt.subplots(1, 5, figsize=(19, 3.9), layout='constrained')
    imshow(ax[0], tonemap(P, S['exposure']), 'physical reference P (Mitsuba path, total)')
    imshow(ax[1], tonemap(B, S['exposure']), 'original ECRO estimator B (NEE only, total)')
    M = S['missing_max']
    im = imshow(ax[2], lum(P) - lum(B), 'light missing from B: P - B', cmap=DIV, norm=sqrt_norm(-M, M, True))
    cbar(fig, im, ax[2], 'radiance (RGB sum)')
    im = imshow(ax[3], unreach, 'light-side-delta family (UNREACH, all events)', cmap=SEQ, norm=sqrt_norm(0, S['unreach_max']))
    cbar(fig, im, ax[3], 'radiance (RGB sum)')
    im = imshow(ax[4], high, 'higher order under R1 (events >= 3)', cmap=SEQ, norm=sqrt_norm(0, S['high_map_max']))
    cbar(fig, im, ax[4], 'radiance (RGB sum)')
    fig.suptitle(f'Stage A, fixture {fix} ({FIXNAME[fix].replace("_", " ")}), camera V0', color=INK)
    name = savefig(fig, f'stageA_{FIXNAME[fix]}_reference_vs_original_estimator_missing_light_light_side_delta_and_higher_order_maps.png')
    return {'file': name, 'caption': f'Fixture {fix} at V0: the physical reference (Mitsuba path, 2 x 65,536 spp), the original NEE-only ECRO '
            'estimator B, their signed difference, the light-side-delta (UNREACH) family and the R1 higher-order part of the complete '
            'estimator Q. Renders share one exposure; each map type has one scale over all fixtures (signed P - B; UNREACH; HIGH; sqrt '
            'display, colour limits at the batch-wide 99.9th percentile).'}


def fig_stageA_shares(S):
    M = json.loads((ROOT / 'A' / 'stageA_metrics.json').read_text())
    fx = [f for f in ('S', 'R', 'O', 'M', 'N', 'L') if f'{f}_V0' in M['fixtures']]
    rec = [M['fixtures'][f'{f}_V0']['rois']['receiver'] for f in fx]
    parts = [('LOW, light reached by NEE (REACH e1-2)', lambda r: r['R1']['REACH_e1'] + r['R1']['REACH_e2']),
             ('LOW, light-side-delta (UNREACH e1-2)', lambda r: r['R1']['UNREACH_e1'] + r['R1']['UNREACH_e2']),
             ('HIGH (events >= 3)', lambda r: r['R1']['HIGH']), ('emitter seen through glass', lambda r: r['EMITVIS'])]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), layout='constrained')
    x = np.arange(len(fx)); bottom = np.zeros(len(fx))
    xl = [f + '\n' + FIXNAME[f].replace('_', ' ').replace(' sphere', '\nsphere').replace(' object', '\nobject').replace(' slab', '\nslab')
          for f in fx]
    for i, (lab, fn) in enumerate(parts):
        v = np.array([fn(r) for r in rec])
        ax[0].bar(x, v, 0.6, bottom=bottom, color=SER[i], label=lab, edgecolor='white', linewidth=1.5); bottom += v
    ax[0].set_xticks(x, xl, fontsize=7)
    ax[0].set_ylabel('share of receiver radiance (R1 ownership)')
    ax[0].legend(fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2)
    ax[0].set_title('Complete estimator Q: receiver radiance by family and event (R1)', color=INK)
    mp = [('light-side-delta (UNREACH)', 'UNREACH_light_side_delta'), ('NEE-reachable but outside B rules', 'REACH_not_Bcov'),
          ('emitter through glass', 'EMITVIS')]
    bottom = np.zeros(len(fx))
    for i, (lab, k) in enumerate(mp):
        v = np.array([r['missing_parts'][k] if 'missing_parts' in r else 0 for r in rec])
        ax[1].bar(x, v, 0.6, bottom=bottom, color=SER[i], label=lab, edgecolor='white', linewidth=1.5); bottom += v
    tot = [r.get('missing_share_of_P', 0) for r in rec]
    ax[1].plot(x, tot, 'o', color=INK, ms=5, label='measured (P - B) / P')
    ax[1].set_xticks(x, xl, fontsize=7); ax[1].set_ylabel('share of receiver radiance')
    ax[1].set_title('Receiver radiance missing from the original estimator B, by part', color=INK)
    ax[1].legend(fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2); ax[1].axhline(0, color=INK2, lw=0.8)
    for a in ax:
        a.grid(axis='y', color=GRID); a.set_axisbelow(True)
    name = savefig(fig, 'stageA_receiver_radiance_shares_by_family_and_event_and_missing_from_original_estimator_bars.png')
    return {'file': name, 'caption': 'Left: receiver-ROI radiance of the complete estimator Q split by family and R1 event (V0). Right: the '
            'share of receiver radiance absent from the original estimator B, decomposed into the light-side-delta family, NEE-reachable '
            'paths outside the original rules and emitter visibility; dots are the directly measured (P - B) / P.'}


def fig_stageA_ownership(S):
    M = json.loads((ROOT / 'A' / 'stageA_metrics.json').read_text())
    keys = [k for k in ('S_V0', 'R_V0', 'M_V0', 'L_V0', 'S_moved_V0', 'S_V1', 'R_V1') if k in M['fixtures']]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    x = np.arange(len(keys)); w = 0.26
    for i, rn in enumerate(('R0', 'R1', 'R1x')):
        v = [M['fixtures'][k]['rois']['object'][rn]['addr_c3_over_HIGH'] if 'object' in M['fixtures'][k]['rois'] else np.nan for k in keys]
        ax[0].bar(x + (i - 1) * w, v, w * 0.92, color=SER[i], label=rn)
    ax[0].set_xticks(x, keys, fontsize=7); ax[0].set_ylabel('back-face share of HIGH (object pixels)')
    ax[0].set_title('HIGH whose event-2 vertex is a dielectric back face (unaddressable)', color=INK); ax[0].legend(frameon=False, fontsize=7)
    nul = M.get('null_interface_M_minus_N', {}).get('receiver', {})
    ks = [k for k in nul if k not in ('total_rel', 'LOW', 'HIGH', 'addr_c3_over_HIGH')]
    ax[1].bar(np.arange(len(ks)), [nul[k] * 100 for k in ks], 0.6, color=SER[0])
    ax[1].set_xticks(np.arange(len(ks)), ks, fontsize=7, rotation=30); ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_ylabel('M - N share (percentage points)')
    ax[1].set_title(f'Index-matched sphere vs no object, receiver, R1 (total change {nul.get("total_rel", float("nan")) * 100:.3f} %)', color=INK)
    for a in ax:
        a.grid(axis='y', color=GRID); a.set_axisbelow(True)
    name = savefig(fig, 'stageA_event_ownership_back_face_share_by_rule_and_index_matched_null_shift_bars.png')
    return {'file': name, 'caption': 'Left: share of the HIGH radiance of camera-visible object pixels whose rule event 2 lies on a dielectric '
            'back face (not addressable by the front-hemisphere representation), under R0, R1 and the diagnostic R1x. Right: change of the R1 '
            'family / event shares on the receiver when an index-matched (physically invisible) sphere is added: the total is unchanged, '
            'ownership moves between LOW and HIGH.'}


def fig_stageA_deploy(S):
    M = json.loads((ROOT / 'A' / 'stageA_metrics.json').read_text())['deployable_LOW']
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for j, roi in enumerate(('receiver', 'floor_caustic')):
        for i, part in enumerate(('LOW_REACH', 'LOW_UNREACH', 'LOW_all')):
            xs, ys = [], []
            for spp in (1, 4, 16):
                k = f'S_spp{spp}_{roi}_{part}'
                if k in M:
                    xs.append(spp); ys.append(M[k]['block_rel_std_median'])
            if xs:
                ax[j].plot(xs, ys, '-o', color=SER[i], lw=2, ms=6, label=part.replace('_', ' '))
        ax[j].set_xscale('log', base=2); ax[j].set_yscale('log'); ax[j].set_xlabel('samples per pixel')
        ax[j].set_title(f'smooth glass sphere, {roi.replace("_", " ")} ROI', color=INK); ax[j].grid(color=GRID)
    ax[0].set_ylabel('8 x 8 block relative std (median)'); ax[0].legend(frameon=False, fontsize=7)
    name = savefig(fig, 'stageA_deployable_low_estimator_noise_vs_samples_per_pixel_smooth_glass_sphere_lines.png')
    return {'file': name, 'caption': 'Noise of the complete estimator\'s LOW (R1 events 1-2) at 1 / 4 / 16 spp over 16 replicas (median 8 x 8 '
            'block relative standard deviation): the light-side-delta caustic part is the noisy one. Descriptive; no runtime claim.'}


# ------------------------------------------------------------------------------------------------------------------ Stage C1
def fig_C1_maps(args):
    fix, S = args
    if not exists(f'C/ro_C1_{fix}_s0.npz', f'C/ro_C1_{fix}_spr_s0.npz'):
        return None
    z, rois, cfg = ro(f'C1_{fix}'); zd, rd_, _ = ro(f'C1_{fix}_spr')
    m = rois['receiver'] | rois['object']
    h = high_mean(z); hd = high_mean(zd)
    maps = [('camera HIGH reference (Q, R1 events >= 3)', h, None), ('coarse ECRO table readout', read_mean(z, 0, 1), h),
            ('SPR table readout', read_mean(zd, 0, 1), hd), ('uniform 4 x 4 table readout (attribution)', read_mean(z, 2, 3), h)]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.6), layout='constrained')
    L, E = S['high_level_max'], S['high_block_err_max']
    for j, (t, x, ref) in enumerate(maps):
        im = imshow(ax[0, j], block_map(x, m), t, cmap=SEQ, norm=sqrt_norm(0, L))
        cbar(fig, im, ax[0, j], 'radiance (RGB sum), 8 x 8 blocks')
        if ref is None:
            ax[1, j].axis('off'); continue
        im = imshow(ax[1, j], np.abs(block_map(x, m) - block_map(ref, m)), 'block |readout - reference|', cmap=SEQ, norm=sqrt_norm(0, E))
        cbar(fig, im, ax[1, j], 'radiance (RGB sum)')
    fig.suptitle(f'Stage C1 oracle tables, fixture {fix} ({FIXNAME[fix].replace("_", " ")}), V0: higher-order radiance', color=INK)
    name = savefig(fig, f'stageC1_{FIXNAME[fix]}_camera_higher_order_reference_vs_coarse_spr_and_uniform_refined_table_readouts_block_error_maps.png')
    return {'file': name, 'caption': f'Fixture {fix}: camera HIGH (R1 events >= 3) of the complete estimator and the readouts of the '
            'physical oracle tables (mean of the two replica / camera-seed pairs), 8 x 8 block means; bottom: block absolute errors on the '
            'batch-wide error scale (noise included). SPR uses its own camera run (same physics, independent seeds).'}


def fig_C1_bars(S):
    J = json.loads((ROOT / 'C' / 'stageC1.json').read_text())
    rois = ['receiver', 'floor_caustic', 'floor_near', 'floor_far', 'walls', 'ceiling', 'object']
    fig, ax = plt.subplots(2, 2, figsize=(14, 7), layout='constrained')
    CAP = 0.6
    for col, fix in enumerate(('S', 'O')):
        R = J['fixtures'][fix]['rois']
        rr = [r for r in rois if r in R]
        x = np.arange(len(rr)); w = 0.26
        for row, cls in enumerate((None, 'x2_class1')):
            a = ax[row, col]
            if cls and fix == 'O':
                a.axis('off')
                a.text(0.5, 0.5, 'O: not applicable\n(the opaque control has no dielectric-surface table)', ha='center', va='center',
                       color=INK2, transform=a.transAxes)
                continue
            for i, lab in enumerate(('coarse', 'spr', 'refined')):
                v, e, nm = [], [], []
                for r in rr:
                    q = R[r].get(lab)
                    q = (q['classes'][cls] if (q and cls) else q) if q else None
                    nm.append(bool(q) and q.get('verdict') == 'NOT_MATERIAL')
                    ok = q and q['eps'] is not None and not nm[-1]
                    v.append(q['eps'] if ok else np.nan); e.append(q['se'] if ok and q['se'] is not None else 0)
                a.bar(x + (i - 1) * w, v, w * 0.92, yerr=2 * np.array(e), color=SER[i], label={'coarse': 'coarse ECRO', 'spr': 'SPR',
                      'refined': 'uniform 4 x 4'}[lab], error_kw={'ecolor': INK2, 'lw': 0.8, 'capsize': 2})
                for xi, vi, ei, ni in zip(x + (i - 1) * w, v, e, nm):
                    if np.isfinite(vi) and vi > CAP:
                        a.text(xi, CAP * 0.97, f'{vi:.2f} +- {2 * ei:.2f}', ha='center', va='top', fontsize=6, color=INK, rotation=90,
                               bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
                    if ni:
                        a.text(xi, 0.01 * CAP, 'not material', ha='center', va='bottom', fontsize=6, color=INK2, rotation=90)
            a.set_ylim(-0.1 * CAP, CAP)
            a.axhline(J['rules']['tol'], color=INK, lw=1, ls='--'); a.text(len(rr) - 0.5, J['rules']['tol'], ' tol', va='bottom', color=INK, fontsize=7)
            a.set_xticks(x, [r.replace('_', ' ') for r in rr], fontsize=7); a.grid(axis='y', color=GRID); a.set_axisbelow(True)
            a.set_ylabel('debiased relative RMS (8 x 8 blocks)')
            a.set_title(f'{fix}: {"all HIGH" if cls is None else "HIGH read from the dielectric-surface table (x2 class 1)"}', color=INK)
            if row == 0 and col == 0:
                a.legend(frameon=False, fontsize=7)
    name = savefig(fig, 'stageC1_oracle_table_representation_error_by_roi_coarse_spr_uniform_refined_glass_vs_opaque_bars.png')
    return {'file': name, 'caption': 'Debiased block-level relative RMS of the oracle table readouts against the camera HIGH (two independent '
            'table replicas x two camera seeds), whiskers 2 SE (bootstrap over blocks); dashed: the 5 % tolerance. Bottom: the part read from '
            'tables of the dielectric outer surface (glass fixture only; "not material" where that part is below 1 % of the ROI HIGH). The axis '
            'is capped at 0.6; an off-scale bar carries its value and 2 SE as text.'}


# ------------------------------------------------------------------------------------------------------------------ Stage C2
def fig_C2(S):
    J = json.loads((ROOT / 'C2F' / 'stageC2.json').read_text())
    regions = ['all', 'room', 'glass', 'floor_caustic']
    VCOL = {'full': SER[0], 'local': SER[1], 'global': SER[2], 'exc': SER[3]}
    has = lambda k: k in J['fits'] and J['fits'][k]['all']['heldout'] is not None
    panels = [('S', 'ECRO layout'), ('O', 'ECRO layout')] + ([('Ss', 'SPR layout'), ('Os', 'SPR layout')] if has('Ss_full') else [])
    fig, ax = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), sharey=True, squeeze=False, layout='constrained')
    for col, (fix, lay) in enumerate(panels):
        a = ax[0, col]
        vs = [v for v in ('full', 'local', 'global', 'exc') if has(f'{fix}_{v}')]
        x = np.arange(len(regions)); w = 0.8 / max(len(vs), 1)
        for i, v in enumerate(vs):
            y = [J['fits'][f'{fix}_{v}'][r]['heldout'] if J['fits'][f'{fix}_{v}'][r]['heldout'] is not None else np.nan for r in regions]
            a.bar(x + (i - (len(vs) - 1) / 2) * w, y, w * 0.92, color=VCOL[v], label=v)
        a.axhline(J['rules']['tol_fit'], color=INK, lw=1, ls='--')
        a.set_xticks(x, [r.replace('_', ' ') for r in regions], fontsize=7); a.grid(axis='y', color=GRID); a.set_axisbelow(True)
        a.set_title(f'{fix[0]} ({FIXNAME[fix[0]].replace("_", " ")}), {lay}', color=INK); a.legend(frameon=False, fontsize=7)
    ax[0, 0].set_ylabel('field debiased relative RMS (held-out lights)')
    name = savefig(fig, 'stageC2_existing_ecro_factorization_fixed_geometry_fit_heldout_light_field_error_by_region_and_variant_bars.png')
    out = [{'file': name, 'caption': 'Free per-patch ECRO factors fitted at the fixture geometry on 128 lights, evaluated on 32 held-out lights '
            '(field level, debiased with two target replicas, max over seeds): full = single + global terms, local / global = component '
            'diagnostics (one seed), exc = with the analytic excursion operator on the glass patches (ECRO layout, only if triggered). The '
            'existing-factorization verdict uses the ECRO layout; the SPR panels (only when Stage C1 selected SPR) decide Stage D admission. '
            'Dashed: tolerance.'}]
    imgs = [(k, lab) for k, lab in (('image_full', 'ECRO layout, full'), ('image_exc', 'ECRO layout, exc'), ('image_spr', 'SPR layout, full')) if k in J]
    if imgs:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3.4), layout='constrained')
        xl, i = [], 0
        for k, lab in imgs:
            for fix in ('S', 'O'):
                r = J[k].get(fix, {}).get('receiver')
                if not r:
                    continue
                for j, src in enumerate(('oracle', 'fit')):
                    e = r[src]
                    ax.bar(i + (j - 0.5) * 0.38, e['eps'] if e['eps'] is not None else np.nan, 0.36, yerr=2 * (e['se'] or 0), color=SER[j],
                           label=('physical oracle table' if src == 'oracle' else 'fitted factors') if i == 0 else None,
                           error_kw={'ecolor': INK2, 'lw': 0.8, 'capsize': 2})
                xl.append(f'{fix}\n{lab}'); i += 1
        ax.axhline(J['rules']['tol_fit'], color=INK, lw=1, ls='--'); ax.set_xticks(np.arange(len(xl)), xl, fontsize=7)
        ax.set_ylabel('debiased relative RMS, receiver ROI'); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7)
        ax.set_title('Camera check on held-out lights 128-131 (pooled)', color=INK)
        out.append({'file': savefig(fig, 'stageC2_camera_check_heldout_lights_fitted_factors_vs_oracle_tables_receiver_bars.png'),
                    'caption': 'Camera readouts of the held-out lights 128-131: the physical oracle tables and the fitted factors against the '
                               'camera HIGH (debiased, whiskers 2 SE). The rule compares the fit with the oracle of the same layout.'})
    fn = ROOT / 'C2F' / 'srcenc_S.json'
    if fn.exists():
        se = json.loads(fn.read_text())['per_light']
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.3))
        li = [p['light'] for p in se]
        ax[0].plot(li, [p['rel_rms_debiased'] for p in se], 'o', color=SER[0], ms=4, label='per bin')
        ax[0].plot(li, [p['patch_rel_rms_debiased'] for p in se], 'o', color=SER[1], ms=4, label='per patch (bins summed)')
        ax[0].set_ylabel('debiased relative RMS'); ax[0].set_xlabel('light'); ax[0].legend(frameon=False, fontsize=7); ax[0].grid(color=GRID)
        ax[0].set_title('EXC(source) vs probed first-event glass radiance', color=INK)
        ax[1].plot(li, [p['flux_ratio_exc_over_probe'] for p in se], 'o', color=SER[0], ms=4); ax[1].axhline(1, color=INK2, lw=0.8)
        ax[1].set_ylabel('flux ratio EXC / probe'); ax[1].set_xlabel('light'); ax[1].grid(color=GRID)
        ax[1].set_title('outgoing glass flux of the first event', color=INK)
        out.append({'file': savefig(fig, 'stageC2_source_encoding_exc_operator_vs_probed_first_event_glass_radiance_per_light_dots.png'),
                    'caption': 'Source-encoding diagnostic: the analytic excursion operator applied to the bin-averaged direct irradiance '
                               's of the glass patches against the independently probed first-event outgoing radiance F1, per light.'})
    fits = sorted((ROOT / 'C2F').glob('fit_*_s*.json'))
    if fits:
        fixes = [fx for fx in ('S', 'O', 'Ss', 'Os') if any(fn.stem.split('_')[1] == fx for fn in fits)]
        order = ['full_s1', 'full_s2', 'local_s1', 'global_s1', 'exc_s1', 'exc_s2']
        fig, ax = plt.subplots(1, len(fixes), figsize=(4.6 * len(fixes), 3.3), sharey=True, squeeze=False, layout='constrained')
        for c, fx in enumerate(fixes):
            a = ax[0, c]
            for fn in fits:
                p = fn.stem.split('_')              # fit, FIX, VARIANT, sSEED[, half]
                if p[1] != fx or f'{p[2]}_{p[3]}' not in order:
                    continue
                half = len(p) == 5 and p[4] == 'half'
                T = json.loads(fn.read_text())
                a.plot([l['step'] for l in T['log']], [l['loss'] for l in T['log']], color=SER[order.index(f'{p[2]}_{p[3]}')],
                       lw=1.2 if p[3] == 's2' else 2.6, ls='--' if half else '-', marker='s' if half else 'o', ms=3,
                       label=f'{p[2]}, seed {p[3][1:]}' + (', half the steps (convergence control)' if half else ''))
            a.set_yscale('log'); a.set_xlabel('step'); a.grid(color=GRID)
            a.set_title(f'{fx} ({"SPR" if len(fx) == 2 else "ECRO"} layout)', color=INK)
        ax[0, 0].set_ylabel('fit loss (model86, 1,000-step mean)')
        hl = {}
        for a in ax[0]:
            for h, lab in zip(*a.get_legend_handles_labels()):
                hl.setdefault(lab, h)
        labs = sorted(hl, key=lambda s: (order.index(s.split(',')[0] + '_s' + s.split('seed ')[1][0]), 'half' in s))
        fig.legend([hl[k] for k in labs], labs, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=min(4, len(labs)), frameon=False,
                   fontsize=7)
        out.append({'file': savefig(fig, 'stageC2_factor_fit_training_loss_per_fixture_variant_and_seed_lines.png'),
                    'caption': 'Stage C2 fit loss (1,000-step means; Adam, warm-up then cosine decay of the learning rate to 1e-4). '
                               'Thin lines: seed 2, drawn over seed 1 (thick) of the same variant and colour. '
                               'Dashed: the step-doubling convergence control (seed 1 at half the steps, its own cosine schedule). The '
                               'last / previous 1,000-step test is weak at the end of a cosine schedule; the verdict also uses the held-out '
                               'error ratio of the full and half step budgets (stageC2.json step_doubling).'})
    return out


# ------------------------------------------------------------------------------------------------------------------ Stage D
def fig_D_curves(S):
    out = []
    files = sorted((ROOT / 'D').glob('train_*.json'))
    if not files:
        return out
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.4))
    for i, fn in enumerate(files):
        T = json.loads(fn.read_text())
        ax.plot([l['step'] for l in T['log']], [l['loss'] for l in T['log']], color=SER[i], lw=2, label=fn.stem.replace('train_', 'seed '))
    ax.set_yscale('log'); ax.set_xlabel('step'); ax.set_ylabel('training loss (model86, 500-step mean)'); ax.grid(color=GRID)
    ax.legend(frameon=False); ax.set_title('Stage D training (ECRO86 recipe)', color=INK)
    out.append({'file': savefig(fig, 'stageD_learned_ecro_training_loss_two_seeds_lines.png'), 'caption': 'Training loss of both seeds.'})
    J = json.loads((ROOT / 'D' / 'stageD.json').read_text()) if (ROOT / 'D' / 'stageD.json').exists() else None
    if J:
        keys = ['diel/all', 'diel/room', 'diel/glass', 'opaque/all', 'opaque/room']
        fig, ax = plt.subplots(1, len(J['seeds']), figsize=(7 * len(J['seeds']), 3.4), sharey=True, squeeze=False)
        for c, (tg, x) in enumerate(J['seeds'].items()):
            if 'val' not in x:
                continue
            for i, split in enumerate(('trainhq', 'val', 'src')):
                y = [x[split].get(k) if x[split].get(k) is not None else np.nan for k in keys]
                ax[0, c].bar(np.arange(len(keys)) + (i - 1) * 0.26, y, 0.24, color=SER[i], label={'trainhq': 'training geometries',
                             'val': 'held-out geometries', 'src': 'held-out lights'}[split])
            ax[0, c].set_xticks(np.arange(len(keys)), keys, fontsize=7); ax[0, c].grid(axis='y', color=GRID); ax[0, c].set_axisbelow(True)
            ax[0, c].set_title(f'{tg}', color=INK)
        ax[0, 0].set_ylabel('field debiased relative RMS'); ax[0, 0].legend(frameon=False, fontsize=7)
        out.append({'file': savefig(fig, 'stageD_learned_field_error_training_vs_heldout_geometry_vs_heldout_light_bars.png'),
                    'caption': 'Field-level debiased error of the learned operator on the training geometries (independent second replica), '
                               'held-out geometries and held-out lights, by material and region.'})
    return out


def fig_D_config(args):
    name, S = args
    z, rois, cfg = ro(name)
    m = rois['receiver'] | rois['object']
    nt = z[0]['rd'].shape[2]
    h = high_mean(z)
    labs = ['oracle table', 'learned seed 11901', 'learned seed 11902', 'material-blind substitute 11901', 'material-blind substitute 11902'][:nt - 1]
    cols = [('camera HIGH reference', h, None)] + [(labs[0], read_mean(z, 0, 1), h)] + [(labs[t - 1], read_mean(z, t, t), h) for t in range(2, min(nt, 5))]
    fig, ax = plt.subplots(2, len(cols), figsize=(3.9 * len(cols), 7.0), squeeze=False, layout='constrained')
    L, E = S['high_level_max'], S['high_block_err_max']
    for j, (t, x, ref) in enumerate(cols):
        im = imshow(ax[0, j], block_map(x, m), t, cmap=SEQ, norm=sqrt_norm(0, L)); cbar(fig, im, ax[0, j], 'radiance (RGB sum)')
        if ref is None:
            ax[1, j].axis('off'); continue
        im = imshow(ax[1, j], np.abs(block_map(x, m) - block_map(ref, m)), 'block |x - reference|', cmap=SEQ, norm=sqrt_norm(0, E))
        cbar(fig, im, ax[1, j], 'radiance (RGB sum)')
    kind = cfg['object']['kind']
    fig.suptitle(f'Stage D held-out geometry {name[3:]} ({"smooth glass" if kind == "diel" else "opaque"} sphere at '
                 f'{", ".join(f"{v:.2f}" for v in cfg["object"]["c"])}): higher-order radiance', color=INK)
    fname = savefig(fig, f'stageD_heldout_geometry_{name[3:]}_{"glass" if kind == "diel" else "opaque"}_sphere_higher_order_reference_oracle_learned_and_substitute_block_error_maps.png')
    return {'file': fname, 'caption': f'Held-out geometry {name[3:]} ({kind}): camera HIGH, the physical oracle table readout, the learned '
            'operator of both seeds (frozen, no geometry-specific training) and, for glass, the material-blind substitute (same model, sphere '
            'material id set to opaque); block absolute errors on the batch-wide scale.'}


# ------------------------------------------------------------------------------------------------------------------ Stage E
def fig_E(S):
    out = []
    if not exists('E/stageE.json', 'C/ro_E_f0_s0.npz'):
        return out
    J = json.loads((ROOT / 'E' / 'stageE.json').read_text())
    tags = J.get('tags', [])
    if not tags:
        return out
    nt = len(tags)
    frames = [f for f in (0, 2, 4, 7) if exists(f'C/ro_E_f{f}_s0.npz')]
    fig, ax = plt.subplots(4, len(frames), figsize=(4.4 * len(frames), 15), squeeze=False, layout='constrained')
    z0, r0, _ = ro('E_f0'); h0 = high_mean(z0)
    for j, f in enumerate(frames):
        z, rois, cfg = ro(f'E_f{f}')
        tot = 0.5 * (z[0]['dec'][..., 0, :] + z[1]['dec'][..., 0, :]).astype(np.float64)
        hi = 0.5 * (z[0]['dec'][..., K_HIGH, :].sum(-2) + z[1]['dec'][..., K_HIGH, :].sum(-2)).astype(np.float64)
        L_ = 0.5 * (z[0]['rd'][..., 2, :, :].sum(-2) + z[1]['rd'][..., 2, :, :].sum(-2)).astype(np.float64)
        St = 0.5 * (z[0]['rd'][..., 2 + nt, :, :].sum(-2) + z[1]['rd'][..., 2 + nt, :, :].sum(-2)).astype(np.float64)
        imshow(ax[0, j], tonemap(tot, S['exposure']), f'frame {f}: reference total (Q)')
        imshow(ax[1, j], tonemap(tot - hi + L_, S['exposure']), f'physical LOW + learned HIGH ({tags[0]})')
        imshow(ax[2, j], tonemap(tot - hi + St, S['exposure']), 'physical LOW + stale learned HIGH (frame 0)')
        m = rois['receiver'] & r0['receiver']
        D = S['high_change_max']
        if not f:
            ax[3, j].axis('off'); continue
        im = imshow(ax[3, j], block_map(lum(L_) - read0(z0, 2), m), 'learned HIGH change since frame 0', cmap=DIV, norm=sqrt_norm(-D, D, True))
        cbar(fig, im, ax[3, j], 'radiance (RGB sum)')
    fig.suptitle('Stage E: frozen-checkpoint dynamic sequence (glass sphere moving, receivers stationary)', color=INK)
    out.append({'file': savefig(fig, 'stageE_dynamic_sequence_reference_vs_physical_low_plus_learned_high_and_stale_high_frames.png'),
                'caption': 'Frames 0 / 2 / 4 / 7: reference total, physical LOW + learned HIGH (state recomputed per frame, frozen weights), '
                           'physical LOW + the stale frame-0 learned HIGH, and the learned HIGH change since frame 0 (shared signed scale).'})
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    fr = sorted(int(k) for k in J['frames'])
    series = [('oracle table', 'oracle'), ('oracle stale (frame 0)', 'oracle_stale')] + \
             [(f'learned {t}', f'L_{t}') for t in tags] + [(f'learned stale {t}', f'Lstale_{t}') for t in tags]
    for i, (lab, k) in enumerate(series):
        ax[0].plot(fr, [J['frames'][str(f)][k]['eps'] for f in fr], '-o', color=SER[i], lw=2, ms=5, label=lab)
    ax[0].set_xlabel('frame'); ax[0].set_ylabel('debiased relative RMS, receiver'); ax[0].grid(color=GRID); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title('HIGH error per frame', color=INK)
    for i, t in enumerate(tags):
        ax[1].plot(fr[1:], [J['frames'][str(f)][f'dH_{t}']['slope'] for f in fr[1:]], '-o', color=SER[i], lw=2, ms=5, label=f'slope {t}')
        ax[1].plot(fr[1:], [J['frames'][str(f)][f'dH_{t}']['corr'] for f in fr[1:]], '--s', color=SER[i], lw=1.5, ms=5, label=f'correlation {t}')
    ax[1].axhspan(0.75, 1.25, color=GRID, zorder=0); ax[1].set_xlabel('frame'); ax[1].grid(color=GRID); ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_title('learned vs reference HIGH change since frame 0', color=INK)
    out.append({'file': savefig(fig, 'stageE_higher_order_error_per_frame_and_change_tracking_slope_correlation_lines.png'),
                'caption': 'Per frame: debiased HIGH error of the oracle, the learned operator and the stale controls (receiver ROI); '
                           'debiased slope and correlation of the learned HIGH change on the reference change (band: slope rule).'})
    return out


def read0(z0, t):
    return 0.5 * (lum(z0[0]['rd'][..., t, :, :].sum(-2)) + lum(z0[1]['rd'][..., t, :, :].sum(-2)))


def run(job):
    fn, arg = job
    try:
        r = fn(arg)
    except Exception as e:      # a missing stage must not stop the package
        return {'skipped': f'{fn.__name__}({arg if not isinstance(arg, tuple) else arg[0]}): {type(e).__name__}: {e}'}
    return r


def init(root, out):
    global ROOT, OUT
    ROOT, OUT = Path(root), Path(out)


def main():
    init(sys.argv[1], sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
    S = scales()
    jobs = [(fig_stageA_fixture, (f, S)) for f in ('S', 'R', 'O', 'M', 'N', 'L')]
    jobs += [(fig_stageA_shares, S), (fig_stageA_ownership, S), (fig_stageA_deploy, S)]
    if (ROOT / 'C' / 'stageC1.json').exists():
        jobs += [(fig_C1_maps, (f, S)) for f in ('S', 'O')] + [(fig_C1_bars, S)]
    if (ROOT / 'C2F' / 'stageC2.json').exists():
        jobs += [(fig_C2, S)]
    jobs += [(fig_D_curves, S)]
    jobs += [(fig_D_config, (fn.name[3:-7], S)) for fn in sorted((ROOT / 'C').glob('ro_D_v*_s0.npz'))]
    jobs += [(fig_E, S)]
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 4)     # honours taskset
    with ProcessPoolExecutor(min(len(jobs), ncpu), initializer=init, initargs=(str(ROOT), str(OUT))) as ex:
        res = list(ex.map(run, jobs))
    figs, skipped = [], []
    for r in res:
        for x in (r if isinstance(r, list) else [r]):
            if x is None:
                continue
            (skipped if 'skipped' in x else figs).append(x)
    man = {'figures': figs, 'skipped': skipped, 'scales': S,
           'scale_note': 'exposure: 1 / p99 of the max channel of fixture S V0 path reference; high_block_err_max: largest 8 x 8 block '
                         '|readout - camera HIGH| over every C1 / D / E map; missing_max: p99.9 of |P - B| over the Stage A fixtures; '
                         'high_change_max: largest block |HIGH change| over the Stage E frames; maps use a sqrt display'}
    (OUT / 'figures_manifest.json').write_text(json.dumps(man, indent=1))
    print(len(figs), 'figures;', len(skipped), 'skipped')
    for s in skipped:
        print('SKIPPED', s['skipped'])


if __name__ == '__main__':
    main()
