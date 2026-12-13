"""WL128 reviewer package (presentation only, post hoc; no decision reads it).

Reads a WL128 run root (results/opt128, gitignored: stageA/, stageBC/<fixture>/, stageD/<fixture>[_moved]/, stageE/<fixture>_moved/,
verdicts.json) and writes evaluation/128/: figures, index.html, its PDF (Edge headless, one figure per page) and manifest.json
(sha256 of every file). Every error map in the package uses one absolute scale M (radiance, W m^-2 sr^-1, luminance).

usage: python package128.py [run_root] [out_dir]
"""
import hashlib, html, json, math, shutil, subprocess, sys, tempfile, textwrap, time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import scene128 as S  # noqa: E402

EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
LIGHT_COL = {'FIX': '#257de0', 'H1': '#f47230', 'H2': '#8e5cd9', 'H3': '#00a37a'}
LUM = np.array([0.2126, 0.7152, 0.0722])
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8,
                     'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 150})

FIXN = {'SLAB': 'glass slab', 'PRISM': 'tinted glass prism (internal reflection)', 'SPH': 'smooth glass sphere',
        'RSPH': 'rough glass sphere'}
FILEN = {'SLAB': 'glass_slab', 'PRISM': 'tinted_prism', 'SPH': 'smooth_sphere', 'RSPH': 'rough_sphere'}
FACEN = ('floor', 'back wall', 'left wall', 'right wall', 'ceiling')
FACEAX = (('x (m)', 'z (m)'), ('x (m)', 'y (m)'), ('z (m)', 'y (m)'), ('z (m)', 'y (m)'), ('x (m)', 'z (m)'))
ARMN = {'B0': 'exact oracle', 'C0': 'oracle, 24 learned branches only', 'B0a': 'oracle fed by the H2 source state (7x3)',
        'B0af': 'oracle fed by the fine source state (7x7)', 'B2': 'explicit lattice composition', 'B2f': 'explicit lattice composition (fine)',
        'B3': 'ordinary table (outgoing projection)', 'B3f': 'ordinary table (outgoing projection, fine)', 'B4': 'correspondence table',
        'B4f': 'correspondence table (fine)', 'C1': 'scalar cell table', 'C4': 'reflection + direct transmission only',
        'C4a': 'reflection + direct transmission via H2 source', 'C3': 'learned response (exact atoms)', 'C3h': 'learned response, hybrid',
        'C3a': 'learned response via H2 source', 'C3af': 'learned response via fine source', 'C2a': 'learned, projected, via H2 source',
        'C2af': 'learned, projected, via fine source'}
PHYS_ORDER = ['C0', 'B0a', 'B0af', 'B2', 'B2f', 'B3', 'B3f', 'B4', 'B4f', 'C1', 'C4', 'C4a']
LEARN_ORDER = ['C3', 'C3h', 'C3a', 'C3af', 'C2a', 'C2af']
LIGHTS = ('FIX', 'H1', 'H2', 'H3')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def arm_name(a, seeds):
    if a.startswith('stale:'):
        return 'stale (before-edit output) ' + arm_name(a[6:], seeds)
    base, _, s = a.partition('_s')
    n = ARMN.get(base, base)
    if s:
        n += f', training run {seeds.index(s) + 1}' if s in seeds else ''
    return n


def lum(x):
    return x @ LUM


def tone(x, white):
    return np.clip(np.maximum(x, 0) / max(white, 1e-30), 0, 1) ** (1 / 2.2)


# ------------------------------------------------------------------------------------------------ figure registry (two passes)
FIGS, JOBS = [], []
EMAX = [0.0]


def add(file, title, caption, wide=False):
    FIGS.append(dict(file=file, title=title, caption=caption, wide=wide))


def grid(file, rows, suptitle, extent=None, row_labels=None):
    """rows: list of lists of panels ('img', rgb, white, title) | ('err', |lum diff|, title) | None. Error panels update the one
    package scale; drawing happens in pass 2 (draw_jobs)."""
    for row in rows:
        for p in row:
            if p is not None and p[0] == 'err':
                EMAX[0] = max(EMAX[0], float(np.nanmax(p[1])) if p[1].size else 0.0)
    JOBS.append((file, rows, suptitle, extent, row_labels))


def draw_jobs(E, M):
    for file, rows, sup, ext, rlab in JOBS:
        nr, nc = len(rows), max(len(r) for r in rows)
        fig, axs = plt.subplots(nr, nc, figsize=(2.45 * nc + (1.6 if rlab else 0.9), 2.35 * nr + 0.6), squeeze=False, layout='constrained')
        im_err = None
        for i, row in enumerate(rows):
            for j in range(nc):
                ax = axs[i, j]
                p = row[j] if j < len(row) else None
                if p is None:
                    ax.axis('off'); continue
                e = ext[i][j] if ext is not None and ext[i] is not None else None
                if p[0] == 'img':
                    ax.imshow(tone(p[1], p[2]), origin='lower' if e else 'upper', extent=e, interpolation='nearest')
                    if len(p) > 4 and p[4] is not None:
                        ax.contour(p[4].astype(float), levels=[0.5], colors='#00e5ff', linewidths=0.6)  # contour indices follow the imshow(origin='upper') axis
                    ax.set_title(textwrap.fill(p[3], 34), fontsize=7.8, color=INK)
                else:
                    im_err = ax.imshow(np.maximum(p[1], M * 1e-5), norm=LogNorm(M * 1e-5, M), cmap='inferno',
                                       origin='lower' if e else 'upper', extent=e, interpolation='nearest')
                    ax.set_title(textwrap.fill(p[2], 34), fontsize=7.8, color=INK)
                if e is None:
                    ax.axis('off')
                else:
                    ax.grid(False); ax.tick_params(labelsize=6.5)
            if rlab and rlab[i]:
                a0 = axs[i, 0]
                a0.set_ylabel(textwrap.fill(rlab[i], 20), fontsize=8.2, rotation=0, ha='right', va='center', color=INK, labelpad=10)
        if im_err is not None:
            cb = fig.colorbar(im_err, ax=axs.ravel().tolist(), fraction=.02, pad=.01)
            cb.ax.tick_params(labelsize=7)
            cb.set_label(f'|luminance radiance difference| W m$^{{-2}}$ sr$^{{-1}}$ (log, one scale for every WL128 error map, M = {M:.3g})',
                         fontsize=7)
        fig.suptitle(sup, fontsize=10, color=INK)
        fig.savefig(E / file, bbox_inches='tight')
        plt.close(fig)


# ------------------------------------------------------------------------------------------------ receiver maps
def recv_rad(m):
    """flux maps [NFAM (+1), NBIN, 3] (torch) -> per-face radiance (numpy [nv, nu, 3]) of the families, pooled 2 x 2 (1.5625 cm)."""
    x = S.radiance_rgb(m[:S.NFAM].sum(0).double().to(S.DEV))
    out = []
    for fc in range(5):
        v = S.face_view(x, fc).cpu().numpy()
        nv, nu = v.shape[:2]
        out.append(v.reshape(nv // 2, 2, nu // 2, 2, 3).mean((1, 3)))
    return out


def face_extent(fc):
    su, sv = S.G.FACE_SIZE[fc]
    return [0, su, 0, sv]


def top_faces(rad_ref, k=2):
    fl = [float(lum(r).sum()) for r in rad_ref]
    return list(np.argsort(fl)[::-1][:k])


def crop_box(r, frac=0.002):
    """bounding box (metres, on the face) holding the face's signal above frac of its peak, with margin; full face if empty."""
    L = lum(r)
    if L.max() <= 0:
        return None
    m = L >= frac * L.max()
    ii, jj = np.where(m)
    return ii.min(), ii.max() + 1, jj.min(), jj.max() + 1


def receiver_grid(file, title, ref, arms, faces, seeds, ref_title, per_row=2):
    """Main face only (the one holding most of the reference optical flux), cropped to the reference support. Panels: reference,
    then per arm its radiance and |difference from the reference| (one package error scale); per_row arms per row."""
    fc = faces[0]
    nv, nu = ref[fc].shape[:2]
    b = crop_box(ref[fc]) or (0, nv, 0, nu)
    pad = 6
    a_, b_, c_, d_ = max(b[0] - pad, 0), min(b[1] + pad, nv), max(b[2] - pad, 0), min(b[3] + pad, nu)
    hb = 2 * S.HB_R
    cut = lambda x: x[a_:b_, c_:d_]
    ex = [c_ * hb, d_ * hb, a_ * hb, b_ * hb]
    white = float(np.percentile(lum(cut(ref[fc])), 99.7))
    rows, exts = [[('img', cut(ref[fc]), white, f'{ref_title} ({FACEN[fc]})')]], [[ex]]
    for i in range(0, len(arms), per_row):
        r1, e1 = [], []
        for a, rad in arms[i:i + per_row]:
            r1 += [('img', cut(rad[fc]), white, arm_name(a, seeds)), ('err', np.abs(lum(cut(rad[fc] - ref[fc]))), '|difference from ' + ref_title + '|')]
            e1 += [ex, ex]
        rows.append(r1); exts.append(e1)
    grid(file, rows, f'{title}: {FACEN[fc]} ({FACEAX[fc][0]} horizontal, {FACEAX[fc][1]} vertical)', exts)


# ------------------------------------------------------------------------------------------------ dot plots
def dotplot_bc(bc, name, seeds, E, file):
    rows = []
    for a in PHYS_ORDER:
        if a in bc['B']['FIX']['metrics']:
            rows.append((ARMN[a], {c: [bc['B'][c]['metrics'][a]['bias_3.125']] for c in LIGHTS}))
    if 'C' in bc:
        for b in LEARN_ORDER:
            for s in seeds:
                a = f'{b}_s{s}'
                if a in bc['C']['FIX']['metrics']:
                    rows.append((arm_name(a, seeds), {c: [bc['C'][c]['metrics'][a]['bias_3.125']] for c in LIGHTS}))
    fig, ax = plt.subplots(figsize=(9.2, 0.27 * len(rows) + 1.4))
    for i, (lab, d) in enumerate(rows):
        for j, c in enumerate(LIGHTS):
            v = max(d[c][0], 1e-4)
            ax.plot([v], [i + (j - 1.5) * 0.12], 'o', ms=4.2, color=LIGHT_COL[c], label=c if i == 0 else None)
    nz = [bc['B'][c]['noise']['noise_3.125'] for c in LIGHTS]
    ax.axvspan(min(nz), max(nz), color='#bbbbbb', alpha=.45, lw=0, label='oracle half-A vs half-B precision')
    for x, ls in ((0.10, '--'),):
        ax.axvline(x, color=INK2, ls=ls, lw=.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5); ax.invert_yaxis()
    ax.set_xscale('log'); ax.set_xlim(1e-4, 3)
    ax.set_xlabel('bias against the exact oracle at 3.125 cm receiver cells (relative L1 with Monte Carlo noise removed; log)')
    ax.set_title(f'{FIXN[name]}: receiver error of every arm at the fixed and three held lights', fontsize=10)
    ax.legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=5)
    ax.set_title(f'{FIXN[name]}: receiver error of every arm at the fixed and three held lights (values below 1e-4 drawn at 1e-4)',
                 fontsize=10, pad=26)
    fig.savefig(E / file, bbox_inches='tight'); plt.close(fig)


def fig_stage_a(A, E, file):
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, col in zip(A['fixtures'], ('#257de0', '#f47230', '#8e5cd9', '#00a37a')):
        sh = np.array(A['fixtures'][name]['branch_share'])
        x = np.arange(len(sh)); m = sh > 0
        ax.plot(x[m], sh[m], '-o', ms=2.5, lw=1.2, color=col, label=FIXN[name])
    ax.axvline(24.5, color=INK2, ls='--', lw=.8)
    ax.text(25, 0.5, 'branches beyond the 24 learned ones', fontsize=7.5, color=INK2)
    ax.set_yscale('log'); ax.set_ylim(1e-7, 1.5)
    ax.set_xlabel('exit branch: 0 = external reflection, 1 = direct transmission, 1 + k = k internal reflections')
    ax.set_ylabel('share of the oracle optical flux (log)')
    ax.set_title('Oracle optical flux by number of internal reflections (fixed light)', fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(E / file, bbox_inches='tight'); plt.close(fig)


def fig_beams(BC, seeds, E, file):
    names = [n for n in BC if BC[n] and 'scalar_ambiguity' in BC[n]]
    if not names:
        return False
    arms = ['C1', 'C4a', 'B0a', 'B0af', 'B2f', 'B4f'] + [f'C3_s{seeds[0]}', f'C3a_s{seeds[0]}', f'C3af_s{seeds[0]}']
    fig, axs = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2), squeeze=False, sharey=True)
    for ax, n in zip(axs[0], names):
        sa = BC[n]['scalar_ambiguity']
        ar = [a for a in arms if a in sa]
        y = np.arange(len(ar))
        ax.barh(y - 0.18, [sa[a]['sep'] for a in ar], 0.34, color='#257de0', label='separation (oracle = 1)')
        ax.barh(y + 0.18, [sa[a]['err'] for a in ar], 0.34, color='#f47230', label='error of the difference')
        ax.axvline(1, color=INK2, ls='--', lw=.8)
        ax.set_yticks(y); ax.set_yticklabels([arm_name(a, seeds) for a in ar], fontsize=7.5); ax.invert_yaxis()
        ax.set_title(FIXN[n], fontsize=9)
        ax.set_xlabel('relative to the oracle difference |A - B|')
    axs[0][0].legend(fontsize=7.5, loc='lower right')
    fig.suptitle('Two beams entering the same port cell in the same direction at different positions', fontsize=10)
    fig.savefig(E / file, bbox_inches='tight'); plt.close(fig)
    return True


def fig_training(BC, seeds, E, file):
    names = [n for n in BC if BC[n] and 'C_train' in BC[n]]
    if not names:
        return False
    fig, axs = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.3), squeeze=False)
    for ax, n in zip(axs[0], names):
        for s, ls in zip(seeds, ('-', '--')):
            h = BC[n]['C_train'][s]['hist']
            ax.plot([x['step'] for x in h], [x['val'] for x in h], ls, color='#257de0', lw=1.2, label=f'validation, run {seeds.index(s) + 1}')
            ax.plot([x['step'] for x in h], [x['train'] for x in h], ls, color='#f47230', lw=.9, label=f'training batch, run {seeds.index(s) + 1}')
        ax.set_yscale('log'); ax.set_title(FIXN[n], fontsize=9); ax.set_xlabel('step')
    axs[0][0].set_ylabel('loss (log)'); axs[0][0].legend(fontsize=7)
    fig.suptitle('Learned response training: loss on fresh held validation samples', fontsize=10)
    fig.savefig(E / file, bbox_inches='tight'); plt.close(fig)
    return True


def fig_recovery(Ds, seeds, prim, E, file, title):
    rows = []
    for key, D in Ds.items():
        for c in D['G_D']['views']:
            arms = D['G_D']['views'][c]['arms']
            for a, r in arms.items():
                rows.append((key, c, a, r['roi_pool4']['R'], r['roi_pool4']['resolvable']))
    if not rows:
        return False
    keys = list(dict.fromkeys((k, c) for k, c, *_ in rows))
    arms = list(dict.fromkeys(a for _, _, a, *_ in rows))
    fig, ax = plt.subplots(figsize=(9.5, 0.3 * len(arms) + 1.6))
    cols = ['#257de0', '#f47230', '#8e5cd9', '#00a37a', '#d4a017', '#e0457b', '#555555', '#2bb3c0']
    seen = set()
    for ki, kc in enumerate(keys):
        for i, a in enumerate(arms):
            v = [r for r in rows if (r[0], r[1]) == kc and r[2] == a]
            if not v or v[0][3] is None:
                continue
            x = float(np.clip(v[0][3], -1.0, 1.5))
            lab = None
            if kc not in seen:
                seen.add(kc)
                lab = f'{FIXN.get(kc[0].replace("_moved", ""), kc[0])}{" after the edit" if kc[0].endswith("_moved") else ""}, view {kc[1]}'
            ax.plot([x], [i + (ki - len(keys) / 2) * 0.08], 'o' if v[0][4] else 'x', ms=4, color=cols[ki % len(cols)], label=lab)
    for x, ls in ((0.8, '--'), (0.5, ':'), (0.0, '-'), (1.0, '-')):
        ax.axvline(x, color=INK2, ls=ls, lw=.7)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([arm_name(a, seeds) for a in arms], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.55)
    ax.set_xlabel('recovery R of the oracle frame improvement over native (4 x 4-pooled ROI; 1 = oracle, 0 = native; clipped to [-1, 1.5])')
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.savefig(E / file, bbox_inches='tight'); plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------------ rendered frames
def bbox_mask(m, pad, shape):
    if not m.any():
        return None
    ii, jj = np.where(m)
    return slice(max(ii.min() - pad, 0), min(ii.max() + pad + 1, shape[0])), slice(max(jj.min() - pad, 0), min(jj.max() + pad + 1, shape[1]))


def frame_figs(run, key, D, seeds, prim, E, moved):
    name = key.replace('_moved', '')
    out = []
    for cam in D['views']:
        f = run / 'stageD' / key / f'images_{cam}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        Q = (z['Q0'] + z['Q1']) / 2
        N = (z['N0'][..., 3, :] + z['N1'][..., 3, :]) / 2
        roi = z['roi']

        def opt(a):
            k = a.replace(':', '-')
            return ((z[f'OPT0_{k}'] + z[f'OPT1_{k}']) / 2).sum((0, 1))
        arms_present = [k[5:].replace('-', ':') for k in z.files if k.startswith('OPT0_')]
        p1 = f'{prim}_s{seeds[0]}'
        white = float(np.percentile(lum(Q), 99.5))
        lead = 'after the rigid edit, ' if moved else ''
        base = f'{FILEN[name]}{"_after_rigid_edit" if moved else ""}_view_{cam.lower()}'
        B0 = opt('B0')
        top = [('img', Q, white, 'physical reference (Mitsuba)', roi), ('img', N, white, 'native ECRO (no optical object transport)'),
               ('img', N + B0, white, 'native + exact oracle optical component')]
        bot = [None, ('err', np.abs(lum(N - Q)), '|native - reference|'), ('err', np.abs(lum(N + B0 - Q)), '|native + oracle - reference|')]
        if p1 in arms_present:
            L1 = opt(p1)
            top.append(('img', N + L1, white, 'native + learned optical component'))
            bot.append(('err', np.abs(lum(N + L1 - Q)), '|native + learned - reference|'))
        st = f'stale:{p1}'
        if moved and st in arms_present:
            Ls = opt(st)
            top.append(('img', N + Ls, white, 'native + stale learned component'))
            bot.append(('err', np.abs(lum(N + Ls - Q)), '|native + stale - reference|'))
        fn = f'{base}_full_frame_reference_native_oracle_learned.png'
        grid(fn, [top, bot], f'{FIXN[name]}, {lead}view {cam}: full frame (cyan outline: evaluation ROI)')
        out.append((fn, f'{FIXN[name]}, {lead}view {cam}: full frame',
                    'Top: the Mitsuba reference, native ECRO alone and native plus the optical component read out of each arm\'s receiver maps. '
                    'Bottom: absolute error against the reference on the one package scale. The reference also contains paths outside the '
                    'evaluated scope (residual).'))
        # optical component alone
        comp_arms = [a for a in ['B0', 'B2f', 'B4f', 'C1', 'C4a', 'B0a', 'B0af', p1, f'C3a_s{seeds[0]}', f'C3af_s{seeds[0]}'] if a in arms_present]
        if moved and st in arms_present:
            comp_arms.append(st)
        wc = float(np.percentile(lum(B0)[roi], 99.5)) if roi.any() else float(lum(B0).max())
        rows = []
        for i in range(0, len(comp_arms), 5):
            ch = comp_arms[i:i + 5]
            rows.append([('img', opt(a), wc, arm_name(a, seeds)) for a in ch])
            rows.append([None if a == 'B0' else ('err', np.abs(lum(opt(a) - B0)), f'|{arm_name(a, seeds)} - oracle|') for a in ch])
        fn2 = f'{base}_optical_component_by_arm.png'
        grid(fn2, rows, f'{FIXN[name]}, {lead}view {cam}: optical component read out at the camera')
        out.append((fn2, f'{FIXN[name]}, {lead}view {cam}: optical component by arm',
                    'The optical component alone (OPT1 + OPT2 readout of each arm\'s receiver maps through the same camera samples) and its '
                    'absolute difference from the exact oracle\'s component.'))
        sl = bbox_mask(roi, 10, roi.shape)
        if sl is not None:
            ys, xs = sl
            ct = [('img', Q[ys, xs], white, 'reference'), ('img', (N + B0)[ys, xs], white, 'native + oracle')]
            cb = [('err', np.abs(lum(N - Q))[ys, xs], '|native - reference|'), ('err', np.abs(lum(N + B0 - Q))[ys, xs], '|native + oracle - reference|')]
            if p1 in arms_present:
                L1 = opt(p1)
                ct.append(('img', (N + L1)[ys, xs], white, 'native + learned'))
                cb.append(('err', np.abs(lum(N + L1 - Q))[ys, xs], '|native + learned - reference|'))
            fn3 = f'{base}_crop_on_optical_roi.png'
            grid(fn3, [ct, cb], f'{FIXN[name]}, {lead}view {cam}: crop on the evaluation ROI')
            out.append((fn3, f'{FIXN[name]}, {lead}view {cam}: crop on the ROI', 'Nearest-neighbour enlargement of the ROI bounding box.'))
    return out


# ------------------------------------------------------------------------------------------------ HTML tables
def tr(cells, th=False):
    t = 'th' if th else 'td'
    return '<tr>' + ''.join(f'<{t}>{html.escape(str(c))}</{t}>' for c in cells) + '</tr>'


def f3(x):
    return '-' if x is None else (f'{x:.3f}' if isinstance(x, float) else str(x))


def verdict_table(V):
    if V is None:
        return '<p>verdicts.json missing.</p>'
    names = {'V1': 'two-sided boundary contract', 'V2': 'object-local internal geometry coupling', 'V3': 'cross-boundary correspondence',
             'V4': 'repeated internal interaction composition', 'V5': 'effective compiled response', 'V6': 'H2 compatibility',
             'V7': 'ordinary vs correspondence-aware', 'V8': 'actual learned response', 'V9': 'event ownership',
             'V10': 'rendered optical contribution', 'V11': 'whole-frame utility', 'V12': 'rigid motion reuse',
             'V13': 'intrinsic response economics', 'central': 'central verdict'}
    rows = [tr(['item', 'question', 'label', 'detail'], True)]
    for k, v in V['verdicts'].items():
        det = v.get('reason', '')
        if k in ('V8', 'V10') and 'per_fixture' in v:
            det = '; '.join(f'{f}: {x["label"]}' for f, x in v['per_fixture'].items())
        elif k == 'V12' and 'per_edit' in v:
            det = '; '.join(f'{f}: G_E {x["G_E"]}, moved D {x.get("moved_D_ok")}' for f, x in v['per_edit'].items())
        elif k == 'V7' and 'n_comparisons' in v:
            det = f'correspondence-aware lower in {v["n_correspondence_lower"]} of {v["n_comparisons"]} comparisons'
        elif k == 'V11' and 'n_entries' in v:
            det = f'{v["n_resolvable"]} of {v["n_entries"]} view/run entries resolvable'
        elif k in ('V5', 'V4', 'V6') and 'per_fixture' in v:
            det = '; '.join(f'{f}: ' + ', '.join(f'{a}={b}' for a, b in x.items() if isinstance(b, bool)) for f, x in v['per_fixture'].items())
        elif k in ('V2',) and 'G_B' in v:
            det = 'G_B ' + ', '.join(f'{f}={x}' for f, x in v['G_B'].items()) + f'; rigid tests {v["rigid_tests_pass"]}'
        elif k == 'V3' and 'a_learned_correspondence' in v:
            det = f'learned correspondence {v["a_learned_correspondence"]}; receiver placement {v["b_receiver_placement"]}'
        elif k == 'V1' and 'tests' in v:
            det = f'tests {v["tests"]}; fixtures ' + ', '.join(f'{f}={g["pass"]}' for f, g in v['fixture_gates'].items())
        elif k == 'V9' and 'null_optics_tests' in v:
            det = f'null optics {v["null_optics_tests"]}; ledger closure {v["ledger_closure"]}; ownership ' + str(v['ownership'])
        elif k == 'V13' and 'storage_le_B4f_all' in v:
            det = f'learned storage <= correspondence table: {v["storage_le_B4f_all"]}; learned evaluation <= oracle: {v["eval_le_B0_all"]}'
        rows.append(tr([k, names.get(k, k), v['label'], det]))
    return '<table>' + ''.join(rows) + '</table>'


def stage_a_table(A):
    if A is None:
        return '<p>Stage A missing.</p>'
    rows = [tr(['fixture', 'flux Mitsuba / oracle - 1', 'bias 3.125 cm', 'bias 25 cm', 'flux beyond 24 branches', 'trapped', 'gate'], True)]
    for n, r in A['fixtures'].items():
        m = r['metrics_mitsuba_vs_oracle']
        rows.append(tr([FIXN[n], f3(m['flux_rel']), f3(m['bias_3.125']), f3(m['bias_25.0']), f'{r["beyond_KB_share"]:.2e}',
                        f'{r["trapped_share"]:.2e}', 'pass' if r['gate']['pass'] else 'fail']))
    return f'<p>Analytic tests: {A["tests"]["n_pass"]} / {A["tests"]["n"]} pass.</p><table>' + ''.join(rows) + '</table>'


def stage_bc_table(BC, seeds):
    rows = [tr(['fixture', 'G_B', 'composition ledger closes', 'lattice composition (fine) agrees with oracle: flux / families',
                'oracle 24 branches: flux, bias', 'G_C',
                'learned (atoms) bias 3.125 cm, run 1 / run 2 at FIX H1 H2 H3', 'beyond correspondence-only'], True)]
    for n, b in BC.items():
        if b is None:
            rows.append(tr([FIXN[n], 'not run'] + [''] * 6)); continue
        g = b['G_B']
        if 'accounting_B2' in g:
            led = 'all (max {:.1e})'.format(max(max(v.values()) for v in g['b2_closure_rel'].values())) if all(g['accounting_B2'].values()) \
                else ', '.join(c for c, v in g['accounting_B2'].items() if not v) + ' fail'
        else:
            led = 'not recorded'
        agr = g.get('b2f_vs_oracle', g.get('accounting_B2f', {}))
        acc = 'all' if all(agr.values()) else ', '.join(c for c, v in agr.items() if not v) + ' differ'
        cap = ' '.join(f'{b["B"][c]["metrics"]["C0"]["flux_rel"]:+.4f}/{b["B"][c]["metrics"]["C0"]["bias_3.125"]:.3f}' for c in LIGHTS)
        if 'C' in b:
            c3 = ' | '.join(' '.join(f'{b["C"][c]["metrics"][f"C3_s{s}"]["bias_3.125"]:.3f}' for c in LIGHTS) for s in seeds)
            gc = 'pass' if b['G_C']['pass'] else 'fail'
            b4 = ' / '.join(str(b['G_C']['beyond_C4'][s]) for s in seeds)
        else:
            c3, gc, b4 = 'not run', 'not run', '-'
        rows.append(tr([FIXN[n], 'pass' if g['pass'] else 'fail', led, acc, cap, gc, c3, b4]))
    return '<table>' + ''.join(rows) + '</table>'


def stage_d_table(Ds, seeds, prim):
    rows = [tr(['fixture', 'view', 'ROI px', 'oracle / (reference - native) on ROI', 'optical share of reference', 'ownership',
                'native bias', 'R oracle-fed via H2 source', 'R scalar table', f'R learned run 1 / run 2', 'G_D'], True)]
    for key, D in Ds.items():
        for c, v in D['views'].items():
            g = D['G_D']['views'][c]
            R = lambda a: f3(g['arms'][a]['roi_pool4']['R']) if a in g['arms'] else '-'
            rows.append(tr([key, c, v['roi_px'], f3(v['coverage_B0_over_QmN']), f3(v['opt_share_of_Q_roi']),
                            'ok' if g['ownership_residual_nonneg'] else 'FAIL', f3(v['native_only']['roi_pool4']['bias']), R('B0a'), R('C1'),
                            ' / '.join(R(f'{prim}_s{s}') for s in seeds), 'pass' if D['G_D']['pass'] else 'fail']))
    return '<table>' + ''.join(rows) + '</table>'


def stage_e_table(Es, seeds, prim):
    rows = [tr(['edit', 'weights frozen', 'domain identity', 'scalar table unchanged', 'changed-region error: learned run 1 / run 2',
                'stale oracle', 'stale learned', 'T1 bias 3.125 cm', 'G_E'], True)]
    for n, e in Es.items():
        if e is None:
            continue
        if e.get('not_run'):
            rows.append(tr([FIXN[n], 'not run', str(e['prerequisites'])] + [''] * 6)); continue
        m = e['metrics']
        rows.append(tr([FIXN[n], ' / '.join(str(e['frozen'][s]['frozen']) for s in seeds), e['domain_identity_unchanged'], e['C1_table']['unchanged'],
                        ' / '.join(f3(m[f'{prim}_s{s}']['changed_region_relL1']) for s in seeds), f3(e['stale_B0_changed_region_relL1']),
                        ' / '.join(f3(m[f'{prim}_s{s}'].get('stale_changed_region_relL1')) for s in seeds),
                        ' / '.join(f3(m[f'{prim}_s{s}']['bias_3.125']) for s in seeds), 'pass' if e['G_E']['pass'] else 'fail']))
    return '<table>' + ''.join(rows) + '</table>'


def resource_table(BC, seeds):
    rows = [tr(['fixture', 'learned parameters', 'correspondence table (fine) bytes', 'scalar table bytes', 'training s (run 1 / 2)',
                'peak GPU bytes (training)', 'FIX config seconds: oracle / learned run 1 / scalar'], True)]
    for n, b in BC.items():
        if b is None or 'C_train' not in b:
            continue
        t = b['tables']; i = b['C']['FIX']['info']
        rows.append(tr([FIXN[n], b['C_train'][seeds[0]]['n_params'], t.get('B4f', {}).get('bytes', '-'), t['C1']['bytes'],
                        ' / '.join(f'{b["C_train"][s]["seconds"]:.0f}' for s in seeds),
                        ' / '.join(f'{b["C_train"][s].get("peak_gpu_bytes_training", 0) / 2**30:.2f} GiB' for s in seeds),
                        f'{i["B0"]["seconds"]:.1f} / {i[f"C3_s{seeds[0]}"]["seconds"]:.1f} / {b["B"]["FIX"]["info"]["C1"]["seconds"]:.1f}']))
    return '<table>' + ''.join(rows) + '</table>'


HOWTO = [
    'Exact oracle: every exit branch (external reflection and transmission after k = 0 .. 63 internal reflections) of every light atom, '
    'traced through the object-local optics and flown to the room. Two independent halves give the Monte Carlo precision.',
    'Bias: relative L1 between an arm and the oracle on receiver cells of the stated size, with the half-difference noise removed '
    '(sqrt(L1^2 - noise^2)); 0 means indistinguishable from the oracle at that noise.',
    'H2 source state (7x3) and fine source state (7x7): the incoming light projected onto the port lattice of H2 before transport; arms '
    '"fed by" or "via" a source state see only that projection.',
    'Learned response: one network per fixture and training run, mapping an incoming boundary atom to 24 exit branches (throughput, exit '
    'position, exit direction; footprint spreads on the rough sphere). Two independent training runs per fixture.',
    'Rendered frames: reference = Mitsuba path tracing (volpath for the tinted prism); native = the ECRO estimand without optical object '
    'transport; optical component = each arm\'s receiver maps read out at the first and second camera vertex. ROI = receiver pixels where '
    'the oracle component is at least 10 % of native + oracle.',
    'Recovery R = (b_native - b_arm) / (b_native - b_oracle) on the 4 x 4-pooled ROI: 1 recovers the oracle improvement, 0 none.',
    'Error maps: |luminance difference| of radiance (W m^-2 sr^-1), log display on [M 1e-5, M] with one M for every error map of the package.',
    'Rigid edit: the object is moved; learned weights, the object-local scalar table and the domain are reused unchanged; "stale" shows the '
    'before-edit output kept in place.',
]


def main(run, E):
    run, E = Path(run), Path(E)
    E.mkdir(parents=True, exist_ok=True)
    pr = json.loads((HERE / 'protocol' / 'protocol128.json').read_text(encoding='utf8'))
    seeds = [str(s) for s in pr['stageC']['seeds']]
    prim = pr['stageD']['primary_learned_arm']
    A = load(run / 'stageA' / 'stageA.json')
    BC = {n: load(run / 'stageBC' / n / 'stageBC.json') for n in pr['fixtures']}
    Ds = {n: load(run / 'stageD' / n / 'stageD.json') for n in pr['fixtures']}
    Ds = {k: v for k, v in Ds.items() if v}
    Dm = {f'{n}_moved': load(run / 'stageD' / f'{n}_moved' / 'stageD.json') for n in pr['stageE']['edits']}
    Dm = {k: v for k, v in Dm.items() if v}
    Es = {n: load(run / 'stageE' / f'{n}_moved' / 'stageE.json') for n in pr['stageE']['edits']}
    V = load(run / 'verdicts.json')
    ARMN['MI'] = 'Mitsuba light tracer'
    # ---------------------------------------------------------------- Stage A
    if A:
        fig_stage_a(A, E, 'stage_a_oracle_flux_by_internal_reflection_count.png')
        add('stage_a_oracle_flux_by_internal_reflection_count.png', 'Stage A: where the optical flux goes, by internal reflection count',
            'Share of the oracle optical flux per exit branch at the fixed light. The learned response represents the first 24 branches; the '
            'rest is reported as truncation (table).')
        for n in pr['fixtures']:
            f = run / 'stageA' / f'maps_{n}.pt'
            if not f.exists():
                continue
            m = torch.load(f)
            ref = recv_rad(m['B0'].mean(0)); mi = torch.zeros_like(m['B0'].mean(0)); mi[:S.NFAM] = m['MI'].mean(0)
            mir = recv_rad(mi)
            fn = f'stage_a_{FILEN[n]}_oracle_vs_mitsuba_light_tracer_receiver_radiance.png'
            receiver_grid(fn, f'{FIXN[n]}: object-local oracle vs Mitsuba light tracer on the room receivers', ref,
                          [('MI', mir)], top_faces(ref), seeds, 'exact oracle')
            add(fn, f'Stage A, {FIXN[n]}: oracle against the independent Mitsuba light tracer',
                'Receiver radiance of the optical families (1.5625 cm cells, cropped to the oracle support) on the room face holding most '
                'of the optical flux; the Mitsuba panel is the independent tracer, its error panel the absolute difference.')
    # ---------------------------------------------------------------- Stage B / C
    for n, b in BC.items():
        if b is None:
            continue
        fn = f'stage_bc_{FILEN[n]}_receiver_error_every_arm_every_light.png'
        dotplot_bc(b, n, seeds, E, fn)
        add(fn, f'Stage B / C, {FIXN[n]}: receiver error of every arm',
            'One dot per light (fixed light and three held lights). Grey band: the oracle\'s own precision (half A vs half B). Dashed line: 0.10.')
        mp = run / 'stageBC' / n / ('maps_BC.pt' if (run / 'stageBC' / n / 'maps_BC.pt').exists() else 'maps_B.pt')
        maps = torch.load(mp)
        ref = recv_rad(maps['B0']); faces = top_faces(ref)
        phys = [a for a in ['C0', 'B2f', 'B3f', 'B4f', 'C1', 'C4a', 'B0a', 'B0af'] if a in maps]
        fn = f'stage_b_{FILEN[n]}_receiver_radiance_physical_arms_fixed_light.png'
        receiver_grid(fn, f'{FIXN[n]}: physical arms on the room receivers (fixed light)', ref, [(a, recv_rad(maps[a])) for a in phys],
                      faces, seeds, 'exact oracle')
        add(fn, f'Stage B, {FIXN[n]}: physical arms on the receivers',
            'Receiver radiance of the optical families and the absolute error against the oracle on the face holding most of the optical '
            'flux, cropped to the oracle support.')
        learned = [a for a in [f'{prim}_s{s}' for s in seeds] + [f'C3a_s{seeds[0]}', f'C3af_s{seeds[0]}', f'C2a_s{seeds[0]}',
                                                                f'C3h_s{seeds[0]}'] if a in maps]
        if learned:
            fn = f'stage_c_{FILEN[n]}_receiver_radiance_learned_arms_fixed_light.png'
            receiver_grid(fn, f'{FIXN[n]}: learned arms on the room receivers (fixed light)', ref, [(a, recv_rad(maps[a])) for a in learned],
                          faces, seeds, 'exact oracle')
            add(fn, f'Stage C, {FIXN[n]}: learned arms on the receivers',
                'As the physical-arm figure, for the learned response fed by exact atoms (both training runs), via the source states, projected, '
                'and the hybrid.')
    if fig_beams(BC, seeds, E, 'stage_bc_beam_pair_position_resolution_by_arm.png'):
        add('stage_bc_beam_pair_position_resolution_by_arm.png', 'Scalar ambiguity witness: two beams, same port cell, same direction',
            'Separation = how much of the oracle\'s difference between the two beams\' receiver maps an arm reproduces (1 = all); error = the '
            'L1 error of the difference. A cell-scalar state cannot separate the beams by construction.', wide=True)
    if fig_training(BC, seeds, E, 'stage_c_training_loss_by_fixture.png'):
        add('stage_c_training_loss_by_fixture.png', 'Stage C: training curves', 'Loss of both training runs per fixture.', wide=True)
    # ---------------------------------------------------------------- Stage D
    if Ds:
        if fig_recovery(Ds, seeds, prim, E, 'stage_d_recovery_by_arm_fixture_view.png', 'Rendered frames: recovery of the oracle improvement'):
            add('stage_d_recovery_by_arm_fixture_view.png', 'Stage D: recovery by arm, fixture and view',
                'Circles: resolvable (oracle improvement above twice the native noise); crosses: not resolvable. Dashed 0.8 (pass), dotted 0.5.')
        for key, D in Ds.items():
            for fn, t, c in frame_figs(run, key, D, seeds, prim, E, False):
                add(fn, f'Stage D, {t}', c, wide=True)
    # ---------------------------------------------------------------- Stage E
    for n, e in Es.items():
        if e is None or e.get('not_run'):
            continue
        maps = torch.load(run / 'stageE' / f'{n}_moved' / 'maps_E.pt')
        ref = recv_rad(maps['B0']); r0 = recv_rad(maps['stale:B0'])
        faces = top_faces([a + b for a, b in zip(ref, r0)])
        arms = [('stale:B0', r0)] + [(a, recv_rad(maps[a])) for a in [f'{prim}_s{s}' for s in seeds] + [f'stale:{prim}_s{seeds[0]}', 'C1', 'B0a']
                                     if a in maps]
        fn = f'stage_e_{FILEN[n]}_rigid_edit_receivers_after_edit_reused_vs_stale.png'
        receiver_grid(fn, f'{FIXN[n]} after the rigid edit: receivers, reused frozen response vs stale output', ref, arms, faces, seeds,
                      'oracle after the edit')
        add(fn, f'Stage E, {FIXN[n]}: rigid edit on the receivers',
            'Reference: the oracle after the edit. Rows: the before-edit oracle left in place (stale), the frozen learned response re-evaluated '
            'with the moved object (both runs), the stale learned output, the reused scalar table and the oracle fed by the H2 source.')
    if Dm:
        if fig_recovery(Dm, seeds, prim, E, 'stage_e_rendered_recovery_after_rigid_edit.png', 'Rendered frames after the rigid edit: recovery'):
            add('stage_e_rendered_recovery_after_rigid_edit.png', 'Stage E: rendered recovery after the edit (reused vs stale)',
                'As Stage D, for the moved scenes; stale arms keep the before-edit receiver maps.')
        for key, D in Dm.items():
            for fn, t, c in frame_figs(run, key, D, seeds, prim, E, True):
                add(fn, f'Stage E, {t}', c, wide=True)
    # ---------------------------------------------------------------- draw with the one error scale
    M = EMAX[0] if EMAX[0] > 0 else 1.0
    draw_jobs(E, M)
    fig_html = '\n'.join(f'<figure{" class=wide" if f["wide"] else ""}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}">'
                         f'<figcaption><b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    central = V['verdicts']['central'] if V else None
    box = (f'Central verdict: {central["label"]} ({central["reason"]}).' if central else 'verdicts.json missing')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL128 reviewer package: object-local boundary-to-boundary optical transport</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:11.5px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left;vertical-align:top}}
th{{background:#f3f3f3}}
.box{{background:#f6f6f6;border-left:4px solid #257de0;padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figure.wide img{{max-height:155mm}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs{{display:none}}
figure.wide{{page:wide}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL128: object-local boundary-to-boundary functional optical transport</h1>
<p>Worklog: docs/worklogs/128_WORKLOG_OBJECT_LOCAL_BOUNDARY_TO_BOUNDARY_FUNCTIONAL_OPTICAL_TRANSPORT.md. Contract: docs/plans/INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md.
Code: experiments/ecro_opt128 (protocol/protocol128.json, verdict128.py). Machine: local RTX 5080 (owner placement). Run root: {html.escape(str(run))}.</p>
<div class="box">{html.escape(box)}</div>
<h2>Verdicts (verdict128.py, frozen protocol rules)</h2>
{verdict_table(V)}
<h2>Stage A: oracle qualification</h2>
{stage_a_table(A)}
<h2>Stages B and C: physical and learned arms</h2>
{stage_bc_table(BC, seeds)}
<h2>Stage D: rendered frames</h2>
{stage_d_table(Ds, seeds, prim) if Ds else '<p>not run</p>'}
<h2>Stage E: rigid edit</h2>
{stage_e_table(Es, seeds, prim)}
{stage_d_table(Dm, seeds, prim) if Dm else ''}
<h2>Resources</h2>
{resource_table(BC, seeds)}
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
<h2 class="figs">Figures</h2>
{fig_html}
<h2 class="newpage">Files</h2><p>manifest.json lists every file of this folder with its sha256; the stage result files and verdicts.json are
copied next to the figures.</p>
</body></html>'''
    copies = []
    srcs = [run / 'verdicts.json', run / 'stageA' / 'stageA.json'] + [run / 'stageBC' / n / 'stageBC.json' for n in pr['fixtures']] + \
           [run / 'stageD' / k / 'stageD.json' for k in list(Ds) + list(Dm)] + [run / 'stageE' / f'{n}_moved' / 'stageE.json' for n in pr['stageE']['edits']]
    for src in srcs:
        if not src.exists():
            continue
        dst = E / '_'.join(src.relative_to(run).parts)
        shutil.copyfile(src, dst)
        copies.append({'file': dst.name, 'from': str(src), 'sha256': sha(dst)})
    (E / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge128_')
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man = {'batch': 'WL128', 'run_root': str(run), 'error_map_scale_M': M,
           'error_map_display': '|luminance difference| of radiance (W m^-2 sr^-1, Rec. 709 weights), log on [M*1e-5, M], one M for every error map',
           'receiver_display': 'optical families, Lambert radiance rho / pi E per 1.5625 cm cell, cropped to the oracle support',
           'copies': copies, 'figures': [{'file': f['file'], 'title': f['title'], 'sha256': sha(E / f['file'])} for f in FIGS],
           'index_html_sha256': sha(E / 'index.html'), 'index_pdf_sha256': sha(pdf), 'note': 'Presentation only; no decision reads this folder.'}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n')
    print(len(FIGS), 'figures; M', M, '; pdf', pdf.stat().st_size, flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / 'results/opt128', sys.argv[2] if len(sys.argv) > 2 else REPO / 'evaluation/128')
