"""WL130 reviewer package (presentation only, post hoc; no gate or verdict reads it).

Reads a WL130 run root (results/mch130, gitignored: stageA/, stageB/<FIX>/, stageT/, stageC/<FIX>/, stageD/<FIX>[_moved]/,
stageE/<FIX>_moved/, verdict130.json) and writes the reviewer folder: figures, index.html, its PDF (Edge headless, one figure per
page) and manifest.json (sha256 of every file). Every error map uses one absolute scale M (radiance, W m^-2 sr^-1, luminance), chosen
once from the exact oracle's radiance (see choose_m) and stated on every error figure and in the manifest. A stage that did not run
(missing JSON or a `not_run` record) produces an explicit "not run (reason)" page.

usage: python package130.py [run_root] [out_dir]        (defaults results/mch130 and evaluation/130)
"""
import hashlib, html, json, math, shutil, subprocess, sys, tempfile, textwrap, time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'ecro_opt128'))
import scene128 as S  # noqa: E402  (room bins, faces, albedo; WL128 module imported unchanged)

EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
LUM = np.array([0.2126, 0.7152, 0.0722])
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8,
                     'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 150})

FIXTURES = ['SLAB', 'PRISM', 'SPH', 'RSPH']
FIXN = {'SLAB': 'glass slab', 'PRISM': 'tinted glass prism (internal reflection)', 'SPH': 'smooth glass sphere',
        'RSPH': 'rough glass sphere'}
FILEN = {'SLAB': 'glass_slab', 'PRISM': 'tinted_prism', 'SPH': 'smooth_sphere', 'RSPH': 'rough_sphere'}
FACEN = ('floor', 'back wall', 'left wall', 'right wall', 'ceiling')
FACEAX = (('x (m)', 'z (m)'), ('x (m)', 'y (m)'), ('z (m)', 'y (m)'), ('z (m)', 'y (m)'), ('x (m)', 'z (m)'))
CFGN = {'FIX': 'fixed light', 'H1': 'held light 1', 'H2': 'held light 2', 'H3': 'held light 3', 'BEAM_A': 'beam A', 'BEAM_B': 'beam B',
        'TIR_P': 'beam at TIR +1 deg', 'TIR_M': 'beam at TIR -1 deg', 'BOUNCE': 'room bounce', 'MIX': 'light + bounce'}
ORDL = ['R'] + [f'k={k}' for k in range(7)] + ['k>=7']
FAML = ('R', 'TT', 'TRT', 'TRkT')
C3_SEEDS = ['12801', '12802']
# plain-language arm legend (overview) and short names used in figure legends
ARM_LEGEND = [
    ('B0', 'exact oracle', 'WL128 object-local optics on the exact incident atoms; every exit branch flown to the room (the reference of every receiver metric).'),
    ('B1', 'no dielectric path (native)', 'the native ECRO estimand carries no optical-object family: zero optical receiver maps.'),
    ('B2', 'WL128 explicit lattice composition', 'WL128 two-sided explicit composition on the interior (5, 11) lattice, unchanged.'),
    ('B3', 'existing H2 moment state', 'source moments on the H2 source lattice (7 spatial x 3 angular), outgoing moments (3 x 7), exact physical response.'),
    ('B4d', 'fine moment state', 'fine source moments (7 x 7) and fine outgoing moments (5 x 11), exact physical response.'),
    ('B4', 'selected medium-aware state, physical response (= C0)', 'concentrated atoms at dielectric ports for every incident field, H2 moments at opaque ports, exact physical response.'),
    ('B4m', 'selected state, gathered light projected onto moments', 'as B4, but the gathered (room-bounce) incident light is projected onto the H2 source moments.'),
    ('C1', 'WL128 scalar table', 'WL128 compiled scalar cell table (stored, hash-checked) on the scalar source state.'),
    ('C2', 'learned interface response', 'learned medium-aware H2 boundary response on the B4 state contract; two independent training runs.'),
    ('C3', 'WL128 object-level learned response', 'WL128 object-level learned compiled response (stored checkpoints); two training runs.'),
    ('C4', 'structural prior (constant Fresnel F0)', 'constant reflectance F0 = 0.04 (1 under total internal reflection), singular lobe, on the B4 state contract.'),
]
ARMN = {k: n for k, n, _ in ARM_LEGEND}
# fixed colour per arm (colour follows the entity) and marker as secondary encoding
ARMC = {'B0': '#191919', 'B1': '#999999', 'B2': '#d4a017', 'B3': '#e0457b', 'B4': '#257de0', 'B4d': '#2bb3c0', 'B4m': '#8e5cd9',
        'C1': '#555555', 'C2': '#00a37a', 'C3': '#f47230', 'C4': '#a0522d'}
ARMMK = {'B0': 'o', 'B1': 'X', 'B2': 'D', 'B3': 's', 'B4': 'o', 'B4d': '^', 'B4m': 'v', 'C1': 'P', 'C2': 'o', 'C3': 's', 'C4': 'D'}
FIXC = {'SLAB': '#257de0', 'PRISM': '#f47230', 'SPH': '#8e5cd9', 'RSPH': '#00a37a'}
SEEDS = ['13001', '13002']          # replaced from the protocol in main()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding='utf8')) if Path(p).exists() else None


def lum(x):
    return x @ LUM


def tone(x, white):
    return np.clip(np.maximum(x, 0) / max(white, 1e-30), 0, 1) ** (1 / 2.2)


def base_of(a):
    a = a[6:] if a.startswith('stale:') else a
    return a.replace('+BOUNCE', '').split('_s')[0]


def run_of(a):
    a = a.replace('+BOUNCE', '')
    s = a.partition('_s')[2]
    if not s:
        return None
    if s in SEEDS:
        return SEEDS.index(s) + 1
    if s in C3_SEEDS:
        return C3_SEEDS.index(s) + 1
    return s


def arm_label(a, code=True):
    stale = a.startswith('stale:')
    a0 = a[6:] if stale else a
    b = base_of(a0)
    n = ARMN.get(b, b) + (f' ({b})' if code else '')
    r = run_of(a0)
    if r is not None:
        n += f', run {r}'
    if a0.endswith('+BOUNCE'):
        n += ' + bounce'
    return ('stale before-edit output of ' + n) if stale else n


def arm_style(a):
    b = base_of(a)
    r = run_of(a)
    return dict(color=ARMC.get(b, INK), marker=ARMMK.get(b, 'o'), mfc='white' if r == 2 or a.startswith('stale:') else ARMC.get(b, INK))


def f3(x, nd=3):
    if x is None:
        return '-'
    if isinstance(x, bool):
        return 'yes' if x else 'NO'
    if isinstance(x, float):
        return f'{x:.{nd}g}' if (abs(x) < 1e-3 and x != 0) or abs(x) >= 1e4 else f'{x:.{nd}f}'
    return str(x)


def enc(a):
    return a.replace(':', '-').replace('+', 'p')


# ------------------------------------------------------------------------------------------------ figure registry (two passes)
FIGS, JOBS, ORACLE = [], [], []
ERRMAX = [0.0]


def add(file, title, caption, wide=False):
    FIGS.append(dict(kind='fig', file=file, title=title, caption=caption, wide=wide))


def add_note(title, text):
    FIGS.append(dict(kind='note', title=title, caption=text))


def grid(file, rows, suptitle, extent=None, row_labels=None):
    """rows: list of lists of panels ('img', rgb, white, title[, roi]) | ('err', |lum diff|, title) | None; drawn in pass 2 with M."""
    for row in rows:
        for p in row:
            if p is not None and p[0] == 'err' and p[1].size:
                ERRMAX[0] = max(ERRMAX[0], float(np.nanmax(p[1])))
    JOBS.append((file, rows, suptitle, extent, row_labels))


def draw_jobs(E, M):
    for file, rows, sup, ext, rlab in JOBS:
        nr, nc = len(rows), max(len(r) for r in rows)
        fig, axs = plt.subplots(nr, nc, figsize=(2.45 * nc + (1.7 if rlab else 0.9), 2.35 * nr + 0.7), squeeze=False, layout='constrained')
        im_err = None
        for i, row in enumerate(rows):
            for j in range(nc):
                ax = axs[i, j]
                p = row[j] if j < len(row) else None
                if p is None:
                    ax.axis('off')
                    continue
                e = ext[i][j] if ext is not None and ext[i] is not None else None
                if p[0] == 'img':
                    ax.imshow(tone(p[1], p[2]), origin='lower' if e else 'upper', extent=e, interpolation='nearest')
                    if len(p) > 4 and p[4] is not None and p[4].any():
                        ax.contour(p[4].astype(float), levels=[0.5], colors='#00e5ff', linewidths=0.6)
                    ax.set_title(textwrap.fill(p[3], 32), fontsize=7.6, color=INK)
                else:
                    im_err = ax.imshow(np.maximum(p[1], M * 1e-5), norm=LogNorm(M * 1e-5, M), cmap='inferno',
                                       origin='lower' if e else 'upper', extent=e, interpolation='nearest')
                    ax.set_title(textwrap.fill(p[2], 32), fontsize=7.6, color=INK)
                if e is None:
                    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                else:
                    ax.grid(False); ax.tick_params(labelsize=6.5)
            if rlab and rlab[i]:
                axs[i, 0].set_ylabel(textwrap.fill(rlab[i], 18), fontsize=8.2, rotation=0, ha='right', va='center', color=INK, labelpad=8)
        if im_err is not None:
            cb = fig.colorbar(im_err, ax=axs.ravel().tolist(), fraction=.02, pad=.01)
            cb.ax.tick_params(labelsize=7)
            cb.set_label(f'|luminance radiance difference| W m$^{{-2}}$ sr$^{{-1}}$ (log; one scale for every WL130 error map, M = {M:.3g})',
                         fontsize=7)
        fig.suptitle(sup, fontsize=10, color=INK)
        fig.savefig(E / file, bbox_inches='tight')
        plt.close(fig)


def save(fig, E, file):
    fig.savefig(E / file, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ receiver maps
def recv_rad(m):
    """flux maps [2 halves, NFAM + 1, NBIN, 3] or [NFAM + 1, NBIN, 3] -> per-face Lambert radiance of the optical families, numpy
    [nv, nu, 3] per face, pooled 2 x 2 (1.5625 cm cells)."""
    x = m.double()
    if x.dim() == 4:
        x = x.mean(0)
    x = x[:S.NFAM].sum(0).cpu().numpy()
    out = []
    for fc in range(5):
        nu, nv = S.FACE_NB[fc]
        v = x[S.FACE_OFF[fc]:S.FACE_OFF[fc] + nu * nv].reshape(nv, nu, 3) / (S.HB_R * S.HB_R) * S.FACE_RGB[fc] / math.pi
        out.append(v.reshape(nv // 2, 2, nu // 2, 2, 3).mean((1, 3)))
    return out


def top_face(rad):
    return int(np.argmax([float(lum(r).sum()) for r in rad]))


def crop_box(r, frac=0.002):
    L = lum(r)
    if L.max() <= 0:
        return None
    ii, jj = np.where(L >= frac * L.max())
    return ii.min(), ii.max() + 1, jj.min(), jj.max() + 1


def receiver_figure(file, title, ref, arms, ref_title='exact oracle (B0)'):
    """ref: per-face radiance of the reference; arms: [(arm, per-face radiance)]. Face with most reference flux, cropped to the
    reference support. Row 1: reference + arms (one tone scale); row 2: |arm - reference| (one package error scale)."""
    fc = top_face(ref)
    nv, nu = ref[fc].shape[:2]
    b = crop_box(ref[fc]) or (0, nv, 0, nu)
    pad = 6
    a_, b_, c_, d_ = max(b[0] - pad, 0), min(b[1] + pad, nv), max(b[2] - pad, 0), min(b[3] + pad, nu)
    hb = 2 * S.HB_R
    cut = lambda x: x[a_:b_, c_:d_]
    ex = [c_ * hb, d_ * hb, a_ * hb, b_ * hb]
    Lr = lum(cut(ref[fc]))
    ORACLE.append(Lr[Lr > 0].ravel())
    white = float(np.percentile(Lr, 99.7)) if Lr.max() > 0 else 1.0
    top = [('img', cut(ref[fc]), white, ref_title)]
    bot = [None]
    for a, rad in arms:
        top.append(('img', cut(rad[fc]), white, arm_label(a)))
        bot.append(('err', np.abs(lum(cut(rad[fc] - ref[fc]))), f'|{arm_label(a)} - oracle|'))
    grid(file, [top, bot], f'{title}: {FACEN[fc]} ({FACEAX[fc][0]} horizontal, {FACEAX[fc][1]} vertical)', [[ex] * len(top), [ex] * len(bot)])
    return fc


# ------------------------------------------------------------------------------------------------ Stage A
DIAG_LAT = [('SRC', 'H2 source 7x3'), ('SRCF', 'fine source 7x7'), ('L441', 'lattice 3x7'), ('L511', 'lattice 5x11')]
DIAG_KIND = [('lm', 'lumped-mass decode'), ('nd', 'nodal-quadrature decode'), ('ws', 'spatial same-moment witness'),
             ('wa', 'angular same-moment witness')]
DIAG_SWEEP = [('ws7', 'spatial witness sweep 7x3'), ('ws13', 'spatial witness sweep 13x3'), ('ws17', 'spatial witness sweep 17x3'),
              ('wa3', 'angular witness sweep 3x3'), ('wa7', 'angular witness sweep 3x7'), ('wa15', 'angular witness sweep 3x15')]


def fig_stage_a_diag(name, sd, E, file):
    rows = [(f'{l}_{k}', f'{ln}: {kn}') for l, ln in DIAG_LAT for k, kn in DIAG_KIND] + DIAG_SWEEP
    cfgs = list(sd)
    rows = [r for r in rows if any(r[0] in sd[c] for c in cfgs)]
    V = np.full((len(rows) + 1, len(cfgs)), np.nan)
    for j, c in enumerate(cfgs):
        for i, (k, _) in enumerate(rows):
            if k in sd[c]:
                V[i, j] = sd[c][k]['bias_3.125']
        V[-1, j] = sd[c]['noise_B0']['noise_3.125']
    fig, ax = plt.subplots(figsize=(1.25 * len(cfgs) + 4.2, 0.3 * (len(rows) + 1) + 1.6))
    im = ax.imshow(np.maximum(V, 1e-4), norm=LogNorm(1e-4, 1), cmap='Blues', aspect='auto')
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            if np.isfinite(V[i, j]):
                ax.text(j, i, f'{V[i, j]:.3f}', ha='center', va='center', fontsize=6.8, color='white' if V[i, j] > 0.05 else INK)
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([CFGN.get(c, c) for c in cfgs], fontsize=7.5, rotation=20, ha='right')
    ax.set_yticks(range(V.shape[0])); ax.set_yticklabels([r[1] for r in rows] + ['oracle halves noise (precision floor)'], fontsize=7.5)
    ax.axhline(len(rows) - 6.5, color=INK2, lw=.8); ax.axhline(len(rows) - .5, color=INK2, lw=.8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.set_label('bias vs exact atoms at 3.125 cm (log)', fontsize=7.5)
    ax.set_title(f'{FIXN[name]}: receiver bias when the exact response is fed from a moment state instead of exact atoms', fontsize=9.5)
    save(fig, E, file)


def fig_bounce_ref(br, E, file):
    names = [n for n in FIXTURES if n in br]
    if not names:
        return False
    sc = [0.78125, 1.5625, 3.125, 6.25, 25.0]
    fig, axs = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.8), squeeze=False, sharey=True, layout='constrained')
    for ax, n in zip(axs[0], names):
        m = br[n]['metrics_forward_vs_gather']
        ax.plot(sc, [m[f'L1_{s}'] for s in sc], '-o', ms=4, color='#257de0', label='relative L1, forward vs gather')
        ax.plot(sc, [m[f'noise_{s}'] for s in sc], '--', color=INK2, lw=1, label='expected Monte Carlo noise of the pair')
        ax.plot(sc, [max(m[f'bias_{s}'], 1e-4) for s in sc], '-s', ms=4, color='#f47230', label='bias (noise removed)')
        ax.plot([6.25, 25.0], [0.03, 0.01], 'v', ms=7, color='#e0457b', label='gate limit on the bias (6.25 / 25 cm)')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-4, 3)
        ax.set_xticks(sc); ax.set_xticklabels(['0.78', '1.56', '3.125', '6.25', '25'], fontsize=7)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel('receiver cell size (cm)')
        ax.set_title(f'{FIXN[n]}\nflux forward / gather - 1 = {m["flux_rel"]:+.4f}\ngate {"pass" if br[n]["gate"]["pass"] else "FAIL"}', fontsize=8.5)
    axs[0][0].set_ylabel('relative difference (log)')
    axs[0][0].legend(fontsize=7, loc='lower left')
    fig.suptitle('Room-bounce reference: per-hit gather estimator (oracle input) vs the independent forward estimator (bias below 1e-4 drawn at 1e-4)', fontsize=10)
    save(fig, E, file)
    return True


# ------------------------------------------------------------------------------------------------ Stage B / C charts
def fig_config_bias(name, rep, arms, E, file, title, floor=1e-5):
    cfgs = list(rep)
    fig, ax = plt.subplots(figsize=(max(7.5, 0.95 * len(cfgs) + 3.5), 5.4))
    na = len(arms)
    for j, c in enumerate(cfgs):
        nz = rep[c]['noise']['noise_3.125']
        ax.plot([j - .42, j + .42], [nz, nz], color='#bbbbbb', lw=3, solid_capstyle='butt', label='oracle halves noise' if j == 0 else None)
    for i, a in enumerate(arms):
        xs, ys = [], []
        for j, c in enumerate(cfgs):
            m = rep[c]['metrics'].get(a)
            if m is None:
                continue
            xs.append(j + (i - (na - 1) / 2) * 0.1); ys.append(max(m['bias_3.125'], floor))
        if xs:
            st = arm_style(a)
            ax.plot(xs, ys, ls='none', ms=6, mew=1.2, mec=st['color'], **st, label=arm_label(a))
    ax.set_yscale('log'); ax.set_ylim(floor * 0.7, 3)
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([CFGN.get(c, c) for c in cfgs], rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('bias vs exact oracle at 3.125 cm (log)')
    ax.set_title(f'{title}\n(values below {floor:g} drawn at {floor:g})', fontsize=10)
    ax.legend(fontsize=7.2, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    save(fig, E, file)


def fig_order_growth(Bs, E, file):
    names = [n for n in FIXTURES if Bs.get(n)]
    if not names:
        return False
    cfgs = ['FIX', 'BOUNCE']
    fig, axs = plt.subplots(2, len(names), figsize=(3.3 * len(names) + 1.5, 6.6), squeeze=False, sharey=True, layout='constrained')
    for j, n in enumerate(names):
        for i, c in enumerate(cfgs):
            ax = axs[i, j]
            for a in ('B3', 'B4d', 'B4m'):
                rows = Bs[n]['B'].get(c, {}).get('metrics', {}).get(a, {}).get('orders', [])
                rows = [r for r in rows if 'recv3_bias' in r]
                if not rows:
                    continue
                st = arm_style(a)
                ax.plot([r['group'] for r in rows], [max(r['recv3_bias'], 1e-4) for r in rows], '-', color=st['color'], lw=1)
                for r in rows:
                    ax.plot([r['group']], [max(r['recv3_bias'], 1e-4)], st['marker'], ms=5, color=st['color'],
                            mfc=st['color'] if r['share'] >= 0.01 else 'white')
                ax.plot([], [], '-' + st['marker'], color=st['color'], ms=5, label=arm_label(a))
            ax.set_yscale('log'); ax.set_ylim(1e-4, 5)
            ax.set_xticks(range(len(ORDL))); ax.set_xticklabels(ORDL, fontsize=6.5, rotation=45)
            ax.set_title(f'{FIXN[n]}\n{CFGN[c]}', fontsize=8.5)
    axs[0][0].legend(fontsize=7, loc='lower left')
    fig.supylabel('receiver bias of the order group at 3.125 cm (log)', fontsize=9)
    fig.supxlabel('order group: R = exterior reflection; k = internal reflections between entry and exit (hollow: share < 1 % of the oracle flux; below 1e-4 drawn at 1e-4)',
                  fontsize=8)
    fig.suptitle('Receiver error growth with the number of internal interactions (moment-state controls vs exact oracle)', fontsize=10)
    save(fig, E, file)
    return True


def fig_order_ratio(Cs, pr, E, file):
    names = [n for n in FIXTURES if Cs.get(n)]
    if not names:
        return False
    cfgs = ['FIX', 'BOUNCE']
    fig, axs = plt.subplots(2, len(names), figsize=(3.3 * len(names) + 1.5, 6.6), squeeze=False, layout='constrained')
    for j, n in enumerate(names):
        g = pr['stageC']['gate']['rough' if n == 'RSPH' else 'smooth']['order_flux_rel']
        for i, c in enumerate(cfgs):
            ax = axs[i, j]
            m = Cs[n]['C'].get(c, {}).get('metrics', {})
            ob4 = {r['group']: r for r in m.get('B4', {}).get('orders', []) if 'flux_rel' in r}
            ax.axhspan(-g, g, color='#dddddd', alpha=.6, lw=0, label=f'gate band +-{g:g} (plus 2 x noise)')
            ax.axhline(0, color=INK2, lw=.7)
            for si, s in enumerate(SEEDS):
                a = f'C2_s{s}'
                rows = [r for r in m.get(a, {}).get('orders', []) if 'flux_rel' in r and r['group'] in ob4]
                st = arm_style(a)
                for r in rows:
                    y = (1 + r['flux_rel']) / (1 + ob4[r['group']]['flux_rel']) - 1
                    ax.errorbar([r['group'] + (si - .5) * 0.25], [y], yerr=[2 * r.get('flux_noise', 0.0)], fmt=st['marker'], ms=4.5,
                                color=st['color'], mfc=st['mfc'] if r['share'] >= 0.01 else '#dddddd', elinewidth=.8, capsize=2)
                ax.plot([], [], st['marker'], color=st['color'], mfc=st['mfc'], label=arm_label(a))
            ax.set_xticks(range(len(ORDL))); ax.set_xticklabels(ORDL, fontsize=6.5, rotation=45)
            ax.set_title(f'{FIXN[n]}\n{CFGN[c]}', fontsize=8.5)
    axs[0][0].legend(fontsize=6.8, loc='lower left')
    fig.supylabel('order-group flux: learned / physical (B4) - 1', fontsize=9)
    fig.supxlabel('order group (grey-filled markers: share < 1 %, not gated); bars: +-2 x halves noise of the group flux difference', fontsize=8)
    fig.suptitle('Repeated learned composition: per-order flux of the learned response relative to the physical response on the same state',
                 fontsize=10)
    save(fig, E, file)
    return True


def fig_families(Cs, pr, E, file):
    names = [n for n in FIXTURES if Cs.get(n)]
    if not names:
        return False
    arms = [f'C2_s{s}' for s in SEEDS] + [f'C3_s{C3_SEEDS[0]}', 'C4', 'C1']
    fig, axs = plt.subplots(2, len(names), figsize=(3.4 * len(names) + 1.8, 7.0), squeeze=False, sharey=True, layout='constrained')
    for j, n in enumerate(names):
        rep = Cs[n]['C']
        cfgs = list(rep)
        gfam = pr['stageC']['gate']['rough' if n == 'RSPH' else 'smooth']['fam_bias3']
        for i, (k, fname) in enumerate(((2, 'TRT (one internal reflection)'), (3, 'TRkT (two or more internal reflections)'))):
            ax = axs[i, j]
            for ai, a in enumerate(arms):
                xs, ys = [], []
                for ci, c in enumerate(cfgs):
                    m = rep[c]['metrics'].get(a)
                    if m is None or m['fam_bias3'][k] is None:
                        continue
                    xs.append(ci + (ai - 2) * 0.1); ys.append(max(m['fam_bias3'][k], 1e-4))
                st = arm_style(a)
                ax.plot(xs, ys, ls='none', ms=5, mec=st['color'], **st, label=arm_label(a) if (i, j) == (0, 0) else None)
            for ci, c in enumerate(cfgs):
                if rep[c]['B0_share'][k] < 0.05:
                    ax.axvspan(ci - .45, ci + .45, color='#f2f2f2', lw=0)
            ax.axhline(gfam, color=INK2, ls='--', lw=.8)
            ax.set_yscale('log'); ax.set_ylim(1e-4, 5)
            ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([CFGN.get(c, c) for c in cfgs], fontsize=6.3, rotation=40, ha='right')
            ax.set_title(f'{FIXN[n]}\n{fname}', fontsize=8)
    fig.supylabel('family bias at 3.125 cm (log)', fontsize=9)
    fig.legend(fontsize=7.2, loc='outside lower center', ncol=5)
    fig.suptitle('Interior families: bias of the internal-reflection families (dashed: G_C family limit; shaded: family share < 5 %, not gated)',
                 fontsize=10)
    save(fig, E, file)
    return True


def fig_beams(Bs, Cs, E, file):
    names = [n for n in FIXTURES if (Bs.get(n) and 'beam_separation' in Bs[n]) or (Cs.get(n) and 'beam_separation' in Cs[n])]
    if not names:
        return False
    order = ['B2', 'B3', 'B4d', 'B4m', 'B4', 'C1', f'C2_s{SEEDS[0]}', f'C2_s{SEEDS[1]}', f'C3_s{C3_SEEDS[0]}', f'C3_s{C3_SEEDS[1]}', 'C4']
    fig, axs = plt.subplots(1, len(names), figsize=(3.6 * len(names) + 2.5, 5.0), squeeze=False, sharey=True, layout='constrained')
    for ax, n in zip(axs[0], names):
        sep = {}
        for src in (Bs.get(n), Cs.get(n)):
            if src and 'beam_separation' in src:
                sep.update({k: v for k, v in src['beam_separation'].items() if isinstance(v, dict)})
        y = np.arange(len(order))
        ax.barh(y - 0.18, [sep[a]['sep'] if a in sep else 0 for a in order], 0.34, color='#257de0', label='separation (oracle = 1)')
        ax.barh(y + 0.18, [sep[a]['err'] if a in sep else 0 for a in order], 0.34, color='#f47230', label='error of the difference')
        for i, a in enumerate(order):
            if a not in sep:
                ax.text(0.02, i, 'not evaluated', fontsize=6.5, color=INK2, va='center')
        ax.axvline(1, color=INK2, ls='--', lw=.8); ax.axvline(0.10, color='#e0457b', ls=':', lw=.9)
        ax.set_yticks(y); ax.set_yticklabels([arm_label(a) for a in order], fontsize=7); ax.invert_yaxis()
        ax.set_title(FIXN[n], fontsize=9); ax.set_xlabel('relative to the oracle difference |A - B|')
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc='outside lower center', ncol=2)
    fig.suptitle('Two beams entering the same port cell in the same direction at different positions (dotted: V7 error limit 0.10)', fontsize=10)
    save(fig, E, file)
    return True


# ------------------------------------------------------------------------------------------------ Stage T charts
BLOCKN = {'K_ee': 'exterior reflection', 'K_ie': 'entry transmission', 'K_ii': 'interior reflection', 'K_ei': 'exit transmission'}


def fig_t_accuracy(T, pr, E, file):
    mats = [m for m in ('SMOOTH', 'ROUGH') if m in T['materials']]
    fig, axs = plt.subplots(1, len(mats), figsize=(6.2 * len(mats), 4.4), squeeze=False, sharey=True)
    for ax, mat in zip(axs[0], mats):
        g = pr['stageT']['gate']['rough' if mat == 'ROUGH' else 'smooth']
        d = T['materials'][mat]
        seeds = list(d)
        cats = [(b, 'mae', 'mae_prior_C4', g['mae'], f'{b}\n{BLOCKN[b]}') for b in BLOCKN] + \
               [(b, 'near_critical_mae', 'near_critical_prior_mae', g['near_critical_mae'], f'{b}\nnear-critical\nband')
                for b in ('K_ii', 'K_ei')]
        x = np.arange(len(cats)); w = 0.26
        for si, s in enumerate(seeds):
            iv = d[s]['interface']
            ax.bar(x + (si - 1) * w, [iv[b].get(k, np.nan) for b, k, *_ in cats], w * .92, color='#00a37a' if si == 0 else '#8fd6c0',
                   label=f'learned interface response (C2), run {si + 1}')
        iv = d[seeds[0]]['interface']
        ax.bar(x + w, [iv[b].get(kp, np.nan) for b, _, kp, *_ in cats], w * .92, color='#a0522d', label='structural prior (C4)')
        for i, c in enumerate(cats):
            ax.plot([i - 1.5 * w, i + 1.5 * w], [c[3], c[3]], color='#e0457b', lw=1.4, label='G_T limit' if i == 0 else None)
        ax.set_yscale('log')
        ax.set_xticks(x); ax.set_xticklabels(['\n'.join(textwrap.fill(l, 12) for l in c[4].split('\n')) for c in cats], fontsize=7)
        ax.set_title(f'{mat.lower()} interface material', fontsize=9.5)
    axs[0][0].set_ylabel('mean absolute error of the branch throughput (log)')
    axs[0][0].legend(fontsize=7.2, loc='upper left')
    fig.suptitle('Stage T: interface response accuracy on the held dense grid, by block', fontsize=10)
    save(fig, E, file)


def fig_t_lobes(T, pr, E, file):
    if 'ROUGH' not in T['materials']:
        return False
    g = pr['stageT']['gate']['rough']
    d = T['materials']['ROUGH']
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    x = np.arange(4); w = 0.2
    for si, s in enumerate(d):
        iv = d[s]['interface']
        for qi, q in enumerate(('q50', 'q90')):
            v = [iv[b][f'lobe_{q}_mae_deg'] / max(iv[b][f'lobe_{q}_target_deg'], 1e-12) for b in BLOCKN]
            ax.bar(x + (2 * si + qi - 1.5) * w, v, w * .92, color=('#257de0', '#8e5cd9')[qi], alpha=1.0 if si == 0 else .5,
                   label=f'{q} quantile, run {si + 1}')
    ax.axhline(g['lobe_q50_rel'], color='#257de0', ls='--', lw=.9, label=f'q50 limit {g["lobe_q50_rel"]}')
    ax.axhline(g['lobe_q90_rel'], color='#8e5cd9', ls='--', lw=.9, label=f'q90 limit {g["lobe_q90_rel"]}')
    ax.set_xticks(x); ax.set_xticklabels([f'{BLOCKN[b]} {b}' for b in BLOCKN], fontsize=8)
    ax.set_ylabel('angular-quantile MAE / target quantile')
    ax.set_title('Stage T, rough material: lobe width (throughput-weighted angular deviation quantiles)', fontsize=10)
    ax.legend(fontsize=7.2, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    save(fig, E, file)
    return True


def fig_t_training(T, E, file):
    mats = [m for m in ('SMOOTH', 'ROUGH') if m in T['materials']]
    fig, axs = plt.subplots(1, len(mats), figsize=(5.2 * len(mats), 3.6), squeeze=False)
    for ax, mat in zip(axs[0], mats):
        for si, (s, tr) in enumerate(T['materials'][mat].items()):
            h = tr['hist']
            ls = '-' if si == 0 else '--'
            ax.plot([x['step'] for x in h], [x['val'] for x in h], ls, marker='o', ms=2.5, color='#257de0', lw=1.2, label=f'validation, run {si + 1}')
            ax.plot([x['step'] for x in h], [x['train'] for x in h], ls, marker='.', ms=2, color='#f47230', lw=.9, label=f'training batch, run {si + 1}')
        ax.set_xlabel('step'); ax.set_title(f'{mat.lower()} interface material', fontsize=9)
    axs[0][0].set_ylabel('training objective (linear; may be negative)'); axs[0][0].legend(fontsize=7)
    fig.suptitle('Stage T: training curves of the learned interface response (held validation set)', fontsize=10)
    save(fig, E, file)


# ------------------------------------------------------------------------------------------------ Stage D / E
def stage_d_reference(z, D, cam, shape):
    """Q, N (total) and the source description; None when neither the npz nor the named WL128 file holds the halves."""
    if 'Q0' in z.files and 'N0' in z.files:
        return (z['Q0'] + z['Q1']) / 2, (z['N0'][..., 3, :] + z['N1'][..., 3, :]) / 2, 'rendered in WL130 (stored with the readout)'
    src = D['views'][cam].get('reference', {}).get('source', '')
    p = REPO / src.replace('\\', '/') if src and src.endswith('.npz') else None
    if p is not None and p.exists():
        r = np.load(p)
        Q, N = (r['Q0'] + r['Q1']) / 2, (r['N0'][..., 3, :] + r['N1'][..., 3, :]) / 2
        if Q.shape[:2] != shape:
            return None, None, f'{src} has {Q.shape[:2]} pixels, readout {shape}: not comparable'
        return Q, N, f'WL128 reference {src}'
    return None, None, (f'reference halves not stored in images_{cam}.npz (stageD.json source: "{src or "-"}")')


def frame_figs(run, key, D, E, moved):
    name = key.replace('_moved', '')
    out = []
    lead = 'after the rigid edit, ' if moved else ''
    for cam in D['views']:
        f = run / 'stageD' / key / f'images_{cam}.npz'
        if not f.exists():
            out.append(('note', f'Stage {"E" if moved else "D"}, {FIXN[name]}, {lead}view {cam}: images missing', f'{f} does not exist.'))
            continue
        z = np.load(f)
        have = lambda a: f'OPT0_{enc(a)}' in z.files
        opt = lambda a: ((z[f'OPT0_{enc(a)}'] + z[f'OPT1_{enc(a)}']) / 2).sum((0, 1))
        if not have('B0'):
            out.append(('note', f'{FIXN[name]}, {lead}view {cam}: no oracle readout', 'images npz holds no OPT_B0 arrays.'))
            continue
        shape = z['OPT0_B0'].shape[2:4]
        Q, N, src = stage_d_reference(z, D, cam, shape)
        roi = z['roi'] if 'roi' in z.files else None
        c2, c3, st = f'C2_s{SEEDS[0]}', f'C3_s{C3_SEEDS[0]}', f'stale:C2_s{SEEDS[0]}'
        missing = [arm_label(a) for a in (c2, c3) if not have(a)]
        rows, rlab = [], []
        for v, vlab in (('', 'frame: light -> object -> room'), ('+BOUNCE', 'frame + bounce: light -> room -> object -> room')):
            b0 = opt('B0' + v)
            L0 = lum(b0)
            ORACLE.append(L0[L0 > 0].ravel())
            # fixed column slots across both rows (absent arms leave an empty panel, so columns stay aligned)
            slots = [c2, c3] + (['B4'] if Q is None and any(have('B4' + w) for w in ('', '+BOUNCE')) else []) + \
                    ([st] if moved and have(st) else [])
            if Q is not None:
                # tone white from the room receiver pixels (the emitter would otherwise set it); all panels of the figure share it
                recv = z['recv'] if 'recv' in z.files and z['recv'].any() else None
                white = float(np.percentile(lum(Q)[recv], 99.5)) if recv is not None else float(np.percentile(lum(Q), 95))
                top = [('img', Q, white, 'physical reference Q (Mitsuba)', roi), ('img', N, white, 'native ECRO N (no optical object)'),
                       ('img', N + b0, white, 'N + exact oracle (B0)')]
                bot = [None, ('err', np.abs(lum(N - Q)), '|N - Q|'), ('err', np.abs(lum(N + b0 - Q)), '|N + oracle - Q|')]
            else:
                white = float(np.percentile(L0[L0 > 0], 99.5)) if (L0 > 0).any() else 1.0
                top = [('img', b0, white, 'exact oracle (B0) optical component', roi)]
                bot = [None]
            for a in slots:
                aa = a if a.startswith('stale:') else a + v
                if (a.startswith('stale:') and v) or not have(aa):
                    top.append(None); bot.append(None); continue
                if Q is not None:
                    top.append(('img', N + opt(aa), white, 'N + ' + arm_label(aa)))
                    bot.append(('err', np.abs(lum(N + opt(aa) - Q)), f'|N + {arm_label(aa, False)} - Q|'))
                else:
                    top.append(('img', opt(aa), white, arm_label(aa)))
                    bot.append(('err', np.abs(lum(opt(aa) - b0)), f'|{arm_label(aa, False)} - oracle|'))
            rows += [top, bot]; rlab += [vlab, '']
        nc = max(len(r) for r in rows)
        rows = [r + [None] * (nc - len(r)) for r in rows]
        stem = f'{FILEN[name]}{"_after_rigid_edit" if moved else ""}_view_{cam.lower()}'
        if Q is not None:
            fn = f'{stem}_frames_reference_native_oracle_learned.png'
            cap = ('Rows 1 and 3: the Mitsuba reference Q (cyan outline: evaluation ROI), native ECRO N, and N plus the optical component read out '
                   'of each arm\'s receiver maps, without and with the room-bounce family. Rows 2 and 4: absolute luminance error against Q on '
                   f'the one package scale. Reference: {src}.')
        else:
            fn = f'{stem}_optical_component_oracle_vs_learned.png'
            cap = ('The reference Q and native N are not available for this view, so only the optical component (OPT1 + OPT2 readout of '
                   'each arm\'s receiver maps through the same camera samples) is shown, with its absolute error against the exact '
                   f'oracle\'s component on the one package scale. Reason: {src}.')
        cap += (' In the bounce rows the arms draw the gathered room light from independent random streams, so their differences from the '
                'oracle include Monte Carlo noise of the bounce family.')
        if moved:
            cap += ' The stale arm keeps the before-edit receiver maps of the learned response (run 1) in place; it has no bounce variant.'
        if missing:
            cap += ' Not rendered for this scene: ' + ', '.join(missing) + (' (learned arms are rendered only when G_C passed).' if not D.get('learned_qualified') else '.')
        grid(fn, rows, f'{FIXN[name]}, {lead}view {cam}' + ('' if Q is not None else ': optical component only (no reference stored)'),
             row_labels=rlab)
        out.append(('fig', fn, f'Stage {"E" if moved else "D"}, {FIXN[name]}, {lead}view {cam}', cap))
    return out


def fig_recovery(Ds, E, file, title):
    rows = []
    for key, D in Ds.items():
        for cam, v in D['views'].items():
            for fr in ('frame', 'frame+BOUNCE'):
                for a, r in v.get(fr, {}).get('arms', {}).items():
                    rc = r.get('recovery', {}).get('frame_roi_pool4')
                    if rc is None or base_of(a) == 'B0':
                        continue
                    rows.append((key, cam, fr, a.replace('+BOUNCE', ''), rc['R'], rc['resolvable']))
    if not rows:
        return False
    arms = list(dict.fromkeys(r[3] for r in rows))
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 0.32 * len(arms) + 1.9), sharey=True)
    keys = list(Ds)
    for ax, fr in zip(axs, ('frame', 'frame+BOUNCE')):
        for ki, key in enumerate(keys):
            for vi, cam in enumerate(Ds[key]['views']):
                for i, a in enumerate(arms):
                    v = [r for r in rows if r[0] == key and r[1] == cam and r[2] == fr and r[3] == a]
                    if not v or v[0][4] is None:
                        continue
                    x = float(np.clip(v[0][4], -1.0, 1.5))
                    col = FIXC.get(key.replace('_moved', ''), INK)
                    ax.plot([x], [i + (ki * 2 + vi - len(keys)) * 0.06], 'os'[vi % 2], ms=4.5, color=col, mfc=col if v[0][5] else 'white')
        for x, ls in ((0.8, '--'), (0.5, ':'), (0.0, '-'), (1.0, '-')):
            ax.axvline(x, color=INK2, ls=ls, lw=.7)
        ax.set_xlim(-1.05, 1.55); ax.set_title('frame' if fr == 'frame' else 'frame + room bounce', fontsize=9)
        ax.set_xlabel('recovery R (1 = oracle, 0 = native; 4 x 4-pooled ROI; clipped to [-1, 1.5])', fontsize=8)
    axs[0].set_yticks(range(len(arms))); axs[0].set_yticklabels([arm_label(a) for a in arms], fontsize=7.3); axs[0].invert_yaxis()
    for key in keys:
        col = FIXC.get(key.replace('_moved', ''), INK)
        axs[1].plot([], [], 'o', color=col, label=FIXN.get(key.replace('_moved', ''), key) + (' after the edit' if key.endswith('_moved') else ''))
    axs[1].plot([], [], 'o', color=INK2, label='view V0'); axs[1].plot([], [], 's', color=INK2, label='view V1')
    axs[1].plot([], [], 'o', color=INK2, mfc='white', label='hollow: not resolvable (oracle gain <= 2 x native noise)')
    axs[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.suptitle(title, fontsize=10)
    save(fig, E, file)
    return True


def fig_changed(Es, E, file):
    eds = [n for n in FIXTURES if Es.get(n) and not Es[n].get('not_run')]
    if not eds:
        return False
    s1, s2 = SEEDS
    items = [(f'C2_s{s1}', 'arm'), (f'C2_s{s2}', 'arm'), ('B4', 'arm'), (f'C3_s{C3_SEEDS[0]}', 'arm'), (f'C3_s{C3_SEEDS[1]}', 'arm'),
             ('C1', 'arm'), ('stale:B0', 'stale_B0'), (f'stale:C2_s{s1}', 'stale')]
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.9 * len(eds) * len(items) * 0.16 + 2.6), sharey=True)
    for ax, c in zip(axs, ('FIX', 'BOUNCE')):
        for ei, n in enumerate(eds):
            rc = Es[n]['changed'].get(c)
            if rc is None:
                continue
            for ii, (a, kind) in enumerate(items):
                if kind == 'stale_B0':
                    v = rc['stale_B0']
                elif kind == 'stale':
                    v = rc['arms'].get(a[6:], {}).get('stale_changed_region_relL1')
                else:
                    v = rc['arms'].get(a, {}).get('changed_region_relL1')
                if v is None:
                    continue
                y = ei + (ii - (len(items) - 1) / 2) * 0.1
                st = arm_style(a)
                ax.barh([y], [max(v, 1e-5)], 0.09, color=st['color'], alpha=.45 if a.startswith('stale:') or run_of(a) == 2 else 1.0,
                        hatch='////' if a.startswith('stale:') else None, edgecolor=st['color'],
                        label=arm_label(a) if ei == 0 else None)
            ax.plot([rc['oracle_noise']] * 2, [ei - .45, ei + .45], color=INK2, lw=1.5, ls=':', label='after-edit oracle halves noise' if ei == 0 else None)
        ax.set_xscale('log'); ax.set_xlim(1e-5, 5)
        ax.set_title(CFGN[c], fontsize=9)
        ax.set_xlabel('changed-region relative L1 vs the after-edit oracle at 3.125 cm (log; below 1e-5 drawn at 1e-5)', fontsize=7.5)
    axs[0].set_yticks(range(len(eds))); axs[0].set_yticklabels([FIXN[n] for n in eds], fontsize=8); axs[0].invert_yaxis()
    axs[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.suptitle('Stage E, rigid edit: error in the changed region, reused (frozen) responses vs stale before-edit output', fontsize=10)
    save(fig, E, file)
    return True


# ------------------------------------------------------------------------------------------------ HTML tables
def tr(cells, th=False):
    t = 'th' if th else 'td'
    return '<tr>' + ''.join(f'<{t}>{html.escape(str(c))}</{t}>' for c in cells) + '</tr>'


def table(rows):
    return '<table>' + ''.join(rows) + '</table>'


def fails(d, skip=('pass',)):
    """names of False entries of a (nested) gate dict."""
    out = []
    for k, v in d.items():
        if k in skip:
            continue
        if isinstance(v, dict):
            out += [f'{k}:{x}' for x in fails(v)]
        elif v is False:
            out.append(str(k))
    return out


def summarize(ev, depth=0):
    if not isinstance(ev, dict):
        return f3(ev) if not isinstance(ev, list) else '[' + ', '.join(f3(x) for x in ev) + ']'
    parts = []
    for k, v in ev.items():
        if isinstance(v, dict) and 'frame' in v and 'pass' in v:
            parts.append(f'{k}: pass {f3(v["pass"])}, R_min frame {f3((v.get("frame") or {}).get("R_min"))} / +bounce '
                         f'{f3((v.get("frame+BOUNCE") or {}).get("R_min"))}')
        elif isinstance(v, dict) and 'ok' in v:
            parts.append(f'{k} ok {f3(v["ok"])}')
        elif isinstance(v, dict) and depth < 1:
            parts.append(f'{k}: ' + summarize(v, depth + 1))
        elif isinstance(v, dict):
            parts.append(f'{k}: ...')
        else:
            parts.append(f'{k} {summarize(v)}')
    s = '; '.join(parts) if depth == 0 else ', '.join(parts)
    return s if len(s) < 420 else s[:417] + '...'


def verdict_table(V, pr):
    if V is None:
        return '<p><b>verdict130.json missing (verdicts not computed for this run root).</b></p>'
    q = {k.split('_')[0]: k.split('_', 1)[1].replace('_', ' ') for k in pr.get('verdict_rules', {}) if k.startswith('V')}
    rows = [tr(['item', 'question', 'label', 'required for central', 'evidence (verdict130.json)'], True)]
    req = V.get('required', [])
    for k in sorted(V['verdicts'], key=lambda x: int(x[1:])):
        rows.append(tr([k, q.get(k, k), V['verdicts'][k], 'yes' if k in req else 'no', summarize(V.get('evidence', {}).get(k, {}))]))
    rows.append(tr(['central', 'central verdict (required items: ' + ', '.join(req) + ')', V.get('central'), '', '']))
    return table(rows)


def gate_summary(A, Bs, T, Cs, Ds, Es):
    rows = [tr(['gate', 'scope', 'result', 'failing items / note'], True)]
    if A:
        g = A['G_A']
        rows.append(tr(['G_A', 'tests, opaque regression, bounce reference', 'pass' if g['pass'] else 'FAIL',
                        f'tests {A["tests"]["n_pass"]} / {A["tests"]["n"]}; opaque {f3(g["opaque"])}; bounce reference ' +
                        ', '.join(f'{k} {f3(v)}' for k, v in g['bounce_reference'].items())]))
    else:
        rows.append(tr(['G_A', '-', 'not run', 'stageA.json missing']))
    for n in FIXTURES:
        b = Bs.get(n)
        rows.append(tr(['G_B', FIXN[n], ('pass' if b['G_B']['pass'] else 'FAIL') if b else 'not run', ', '.join(fails(b['G_B'])) if b else 'stageB.json missing']))
    if T:
        for k, v in T['G_T'].items():
            if k == 'pass':
                continue
            m, s = k.split(':')
            rows.append(tr(['G_T', f'{m.lower()} material, run {SEEDS.index(s) + 1 if s in SEEDS else s}', 'pass' if v else 'FAIL',
                            ', '.join(fails(T['materials'][m][s]['gate']))]))
    else:
        rows.append(tr(['G_T', '-', 'not run', 'stageT.json missing']))
    for n in FIXTURES:
        c = Cs.get(n)
        if c is None:
            rows.append(tr(['G_C', FIXN[n], 'not run', 'stageC.json missing']))
        elif c.get('not_run'):
            rows.append(tr(['G_C', FIXN[n], 'not run', 'prerequisites ' + summarize(c.get('prerequisites', {}))]))
        else:
            g = c['G_C']
            rows.append(tr(['G_C', FIXN[n], 'pass' if g['pass'] else 'FAIL',
                            '; '.join(f'run {i + 1}: ' + (', '.join(fails(g[f"C2_s{s}"])) or 'none') for i, s in enumerate(SEEDS)) +
                            f'; run spread of bias 3.125 cm {f3(g.get("seed_spread_bias3"))}']))
    for key, D in Ds.items():
        if D is None:
            rows.append(tr(['G_D', key, 'not run', 'stageD.json missing']))
        elif D.get('not_run'):
            rows.append(tr(['G_D', key, 'not run', D.get('reason', '')]))
        else:
            g = D['G_D']
            note = g.get('note', '')
            rr = '; '.join(f'{fr}: R_min {f3(g[fr]["R_min"])} over {g[fr]["n"]}, ownership {f3(g[fr]["ownership"])}' for fr in ('frame', 'frame+BOUNCE') if fr in g)
            rows.append(tr(['G_D', key.replace('_moved', ' after the edit'), 'pass' if g['pass'] else 'FAIL', '; '.join(x for x in (rr, note) if x)]))
    for n in FIXTURES:
        e = Es.get(n)
        if e is None:
            rows.append(tr(['G_E', FIXN[n] + ' edit', 'not run', 'stageE.json missing']))
        elif e.get('not_run'):
            rows.append(tr(['G_E', FIXN[n] + ' edit', 'not run', 'prerequisites ' + summarize(e.get('prerequisites', {}))]))
        else:
            pre = e.get('prerequisites', {})
            note = '' if all(pre.values()) else ' (ran with prerequisites not met: ' + ', '.join(k for k, v in pre.items() if not v) + '; development forcing)'
            rows.append(tr(['G_E', FIXN[n] + ' edit', 'pass' if e['G_E']['pass'] else 'FAIL', (', '.join(fails(e['G_E'])) or 'none') + note]))
    return table(rows)


def legend_table():
    return table([tr(['code', 'plain name', 'what it is'], True)] + [tr(r) for r in ARM_LEGEND])


def stage_a_tables(A):
    if A is None:
        return '<p>Stage A not run (stageA.json missing).</p>'
    bad = [t['test'] for t in A['tests']['tests'] if not t['pass']]
    o = A['opaque_regression']
    sm = o.get('summary', {})
    s = (f'<p>Focused tests: {A["tests"]["n_pass"]} / {A["tests"]["n"]} pass' + (f' (failing: {", ".join(bad)})' if bad else '') +
         f'. WL126D opaque regression: {"pass" if o["pass"] else "FAIL"} (return code {o["returncode"]}, max metric relative difference '
         f'{f3(sm.get("max_metric_rel_diff"))}, parameters unchanged {f3(sm.get("all_params_unchanged"))}, digests match '
         f'{f3(sm.get("all_digests_match_stored"))}, {o["seconds"]:.0f} s).</p>')
    rows = [tr(['fixture', 'flux forward / gather - 1', 'bias 6.25 cm', 'bias 25 cm', 'noise 3.125 cm gather / forward', 'gate', 'seconds'], True)]
    for n, r in A.get('bounce_reference', {}).items():
        m = r['metrics_forward_vs_gather']
        rows.append(tr([FIXN[n], f'{m["flux_rel"]:+.4f}', f3(m['bias_6.25']), f3(m['bias_25.0']),
                        f'{f3(r["noise_gather"]["noise_3.125"])} / {f3(r["noise_forward"]["noise_3.125"])}', 'pass' if r['gate']['pass'] else 'FAIL',
                        f'{r["seconds"]:.0f}']))
    return s + '<p>Room-bounce reference qualification:</p>' + table(rows)


def stage_b_table(Bs):
    rows = [tr(['fixture', 'G_B', 'B4 = B0: max |flux_rel| / max L1 3.125 cm (light and beam configs)', 'B4 bounce / mix: flux_rel, bias 25 cm',
                'ledger closure', 'B3 / B4d / B4m bias 3.125 cm at the fixed light', 'room state bytes / s'], True)]
    for n in FIXTURES:
        b = Bs.get(n)
        if b is None:
            rows.append(tr([FIXN[n], 'not run', '', '', '', '', ''])); continue
        lc = [c for c in b['B'] if c not in ('BOUNCE', 'MIX')]
        fx = max(abs(b['B'][c]['metrics']['B4']['flux_rel']) for c in lc)
        l1 = max(b['B'][c]['metrics']['B4']['L1_3.125'] for c in lc)
        bm = '; '.join(f'{c}: {b["B"][c]["metrics"]["B4"]["flux_rel"]:+.4f}, {f3(b["B"][c]["metrics"]["B4"]["bias_25.0"])}' for c in ('BOUNCE', 'MIX') if c in b['B'])
        fb = b['B']['FIX']['metrics']
        rows.append(tr([FIXN[n], 'pass' if b['G_B']['pass'] else 'FAIL', f'{fx:.1e} / {l1:.1e}', bm,
                        'all' if all(b['G_B']['closure'].values()) else 'fails: ' + ', '.join(fails(b['G_B']['closure'])),
                        ' / '.join(f3(fb[a]['bias_3.125']) for a in ('B3', 'B4d', 'B4m')),
                        f'{b["room_state"]["bytes"]} / {b["room_state"]["seconds"]:.2f}']))
    return table(rows)


def stage_t_table(T, pr):
    if T is None:
        return '<p>Stage T not run (stageT.json missing).</p>'
    rows = [tr(['material', 'run', 'parameters', 'training s', 'peak GPU (training)', 'steps', 'MAE K_ee / K_ie / K_ii / K_ei',
                'max |error| (max over blocks)', 'pred / target std (min-max)', 'passive max', 'TIR transmission max', 'G_T', 'failing'], True)]
    for mat, d in T['materials'].items():
        for i, (s, t) in enumerate(d.items()):
            iv = t['interface']
            sr = [iv[b]['pred_std'] / max(iv[b]['target_std'], 1e-12) for b in BLOCKN]
            rows.append(tr([mat.lower(), f'{i + 1} (seed {s})', t['n_params'], f'{t["seconds"]:.0f}', f'{t["peak_gpu_bytes_training"] / 2**30:.2f} GiB',
                            t['steps'], ' / '.join(f'{iv[b]["mae"]:.4f}' for b in BLOCKN), f'{max(iv[b]["max_abs"] for b in BLOCKN):.4f}',
                            f'{min(sr):.3f}-{max(sr):.3f}', f3(iv['passive_max_total'], 6), f3(iv.get('tir_transmission_max')),
                            'pass' if t['gate']['pass'] else 'FAIL', ', '.join(fails(t['gate'])) or 'none']))
    return table(rows)


def stage_c_table(Cs):
    rows = [tr(['fixture', 'status', 'G_C', 'C2 run 1 / run 2 bias 3.125 cm at the fixed light', 'C3 run 1 / C1 / C4 / B4 at the fixed light',
                'C2 vs B4 at bounce (bias 3.125 cm, run 1 / 2)', 'B0 reproduces Stage B', 'beam separation error C2 run 1 / 2'], True)]
    for n in FIXTURES:
        c = Cs.get(n)
        if c is None or c.get('not_run'):
            rows.append(tr([FIXN[n], 'not run' + ('' if c is None else ' (prerequisites ' + summarize(c.get('prerequisites', {})) + ')')] + [''] * 6))
            continue
        m = c['C']['FIX']['metrics']
        vc = c['vs_capacity'].get('BOUNCE', {})
        rows.append(tr([FIXN[n], 'ran', 'pass' if c['G_C']['pass'] else 'FAIL', ' / '.join(f3(m[f'C2_s{s}']['bias_3.125']) for s in SEEDS),
                        ' / '.join(f3(m[a]['bias_3.125']) for a in (f'C3_s{C3_SEEDS[0]}', 'C1', 'C4', 'B4')),
                        ' / '.join(f3(vc.get(f'C2_s{s}', {}).get('bias_3.125')) for s in SEEDS),
                        ', '.join(f'{k} {v:.1e}' for k, v in c.get('b0_repro', {}).items()),
                        ' / '.join(f3(c['beam_separation'].get(f'C2_s{s}', {}).get('err')) for s in SEEDS)]))
    return table(rows)


def stage_d_tables(Ds):
    if not Ds:
        return '<p>not run</p>'
    r1 = [tr(['scene', 'view', 'ROI px (>= min)', 'reference', 'coverage B0 / (Q - N): frame / + bounce', 'same on all receivers',
              'ownership residual (Q - N - B0) / Q: frame / + bounce', 'native events LOW e1 / e2, HIGH e3+', 'optical share of Q',
              'B0 family shares R / TT / TRT / TRkT'], True)]
    arms = []
    for D in Ds.values():
        for v in D['views'].values():
            for a in v.get('frame', {}).get('arms', {}):
                if a not in arms and base_of(a) != 'B0':
                    arms.append(a)
    r2 = [tr(['scene', 'view', 'frame'] + arms, True)]
    for key, D in Ds.items():
        for cam, v in D['views'].items():
            f, fb = v['frame'], v.get('frame+BOUNCE', {})
            g = D['G_D']['views'].get(cam, {})
            fs = f['arms'].get('B0', {}).get('family_share_roi', {})
            fam = ' / '.join(f3(fs.get(f'OPT1:{k}', 0) + fs.get(f'OPT2:{k}', 0)) for k in FAML)
            ref = v.get('reference', {}).get('source', '-')
            r1.append(tr([key, cam, f'{f["roi_px"]} ({f3(g.get("frame", {}).get("roi_ok"))})', ref,
                          f'{f3(f["coverage_B0_over_QmN"])} / {f3(fb.get("coverage_B0_over_QmN"))}',
                          f'{f3(f["coverage_B0_over_QmN_recv"])} / {f3(fb.get("coverage_B0_over_QmN_recv"))}',
                          f'{f3(f["residual_Q_minus_N_minus_B0_roi"])} / {f3(fb.get("residual_Q_minus_N_minus_B0_roi"))}',
                          ' / '.join(f3(f['native_events_share_roi'][k]) for k in ('e1', 'e2', 'e3plus')), f3(f['opt_share_of_Q_roi']), fam]))
            for fr, vv in (('frame', f), ('frame+BOUNCE', fb)):
                cells = []
                for a in arms:
                    aa = a if (fr == 'frame' or a.startswith('stale:')) else a + '+BOUNCE'
                    rc = vv.get('arms', {}).get(aa, {}).get('recovery', {}).get('frame_roi_pool4') if not (fr != 'frame' and a.startswith('stale:')) else None
                    cells.append('-' if rc is None or rc['R'] is None else f'{rc["R"]:.3f}' + ('' if rc['resolvable'] else ' (nr)'))
                r2.append(tr([key, cam, fr] + cells))
    return (table(r1) + '<p>Recovery R of the oracle improvement on the 4 x 4-pooled ROI (frame_roi_pool4; 1 = oracle, 0 = native); '
            '"(nr)" = not resolvable (oracle gain <= 2 x native noise); "-" = arm not rendered.</p>' + table(r2))


def stage_e_tables(Es):
    rows = [tr(['edit', 'status', 'G_E', 'C2 run 1 / 2: changed-region relL1 FIX | BOUNCE', 'stale oracle FIX | BOUNCE',
                'stale C2 run 1 FIX', 'B4 / C3 run 1 / C1 FIX', 'T1 bias 3.125 cm C2 run 1 / 2 (FIX)', 'changed cells / signal change / oracle noise (FIX)'], True)]
    rid = [tr(['edit', 'run', 'Stage T parameter hash', 'loaded = Stage T', 'after = Stage T', 'checkpoint sha256 unchanged', 'frozen',
               'domain identity unchanged', 'inside the room', 'update: room state s / context s'], True)]
    for n in FIXTURES:
        e = Es.get(n)
        if e is None or e.get('not_run'):
            rows.append(tr([FIXN[n], 'not run' + ('' if e is None else ' (prerequisites ' + summarize(e.get('prerequisites', {})) + ')')] + [''] * 7))
            continue
        ch = e['changed']
        A_ = lambda c, a, k='changed_region_relL1': ch[c]['arms'].get(a, {}).get(k)
        rows.append(tr([FIXN[n], 'ran', 'pass' if e['G_E']['pass'] else 'FAIL',
                        ' | '.join(' / '.join(f3(A_(c, f'C2_s{s}')) for s in SEEDS) for c in ('FIX', 'BOUNCE')),
                        ' | '.join(f3(ch[c]['stale_B0']) for c in ('FIX', 'BOUNCE')), f3(A_('FIX', f'C2_s{SEEDS[0]}', 'stale_changed_region_relL1')),
                        ' / '.join(f3(A_('FIX', a)) for a in ('B4', f'C3_s{C3_SEEDS[0]}', 'C1')),
                        ' / '.join(f3(A_('FIX', f'C2_s{s}', 'bias_3.125')) for s in SEEDS),
                        f'{ch["FIX"]["cells"]} / {f3(ch["FIX"]["signal_change_rel"])} / {f3(ch["FIX"]["oracle_noise"])}']))
        for i, (s, fz) in enumerate(e['frozen'].items()):
            rid.append(tr([FIXN[n], i + 1, fz['stageT_param_hash'][:16], f3(fz['loaded_param_hash'] == fz['stageT_param_hash']),
                           f3(fz['after_param_hash'] == fz['stageT_param_hash']), f3(fz['after_sha256'] == fz['stageT_sha256']), f3(fz['frozen']),
                           f3(e['domain_identity_unchanged']), f3(e['in_room']),
                           f'{e["update_cost"]["room_state_seconds"]:.2f} / {e["update_cost"]["total_context_seconds"]:.2f}']))
    return (table(rows) + '<p>Parameter and domain identity across the edit (the WL128 C3 checkpoints and C1 table are loaded hash-checked by '
            'the driver; C3 / C1 before / after identity is in stageE.json historical_identity where recorded):</p>' + table(rid))


def resource_tables(A, Bs, T, Cs, Ds, Es, V):
    out = ''
    if T and 'bench' in T:
        b = T['bench']
        rows = [tr(['fixture', 'atoms', 'physical response ms', 'learned response ms', 'prior response ms', 'internal coupling ms',
                    'composition s: physical / learned (no receivers)', 'orders composed'], True)]
        for n in FIXTURES:
            if n in b:
                r = b[n]
                rows.append(tr([FIXN[n], r['n_atoms'], f'{r["K_phys_ms"]:.2f}', f'{r["K_learn_ms"]:.2f}', f'{r["K_prior_ms"]:.2f}',
                                f'{r["C_int_ms"]:.2f}', f'{r["compose_phys_s_no_receivers"]:.3f} / {r["compose_learn_s_no_receivers"]:.3f}',
                                f'{r["compose_phys_orders"]} / {r["compose_learn_orders"]}']))
        p3 = ((V or {}).get('evidence', {}).get('V13', {}) or {}).get('params_C3')
        out += ('<p>Stage T micro-benchmarks (uncontended, one evaluation on the stated number of atoms). Parameters: learned interface response '
                f'smooth {b["params"]["SMOOTH"]}, rough {b["params"]["ROUGH"]}' +
                (f'; WL128 C3 smooth {p3.get("false")}, rough {p3.get("true")}' if p3 else '') +
                f'; benchmark peak GPU {b.get("peak_gpu_bytes", 0) / 2**30:.2f} GiB.</p>' + table(rows))
    rows = [tr(['stage', 'scope', 'seconds (sum of configurations / views)', 'peak GPU GiB'], True)]
    if A:
        sd = sum(r.get('seconds', 0) for f in A['source_diagnosis'].values() for r in f.values())
        sb = sum(r.get('seconds', 0) for r in A['bounce_reference'].values())
        rows.append(tr(['A', 'source diagnosis / bounce reference / opaque regression', f'{sd:.0f} / {sb:.0f} / {A["opaque_regression"]["seconds"]:.0f}',
                        f'{A.get("peak_gpu_bytes_stage", 0) / 2**30:.2f}']))
    for n in FIXTURES:
        if Bs.get(n):
            rows.append(tr(['B', FIXN[n], f'{sum(c["seconds"] for c in Bs[n]["B"].values()):.0f}', f'{Bs[n].get("peak_gpu_bytes_stage", 0) / 2**30:.2f}']))
    if T:
        rows.append(tr(['T', 'training (all runs)', f'{sum(t["seconds"] for d in T["materials"].values() for t in d.values()):.0f}',
                        f'{max(t["peak_gpu_bytes_training"] for d in T["materials"].values() for t in d.values()) / 2**30:.2f}']))
    for n in FIXTURES:
        c = Cs.get(n)
        if c and not c.get('not_run'):
            rows.append(tr(['C', FIXN[n], f'{sum(x["seconds"] for x in c["C"].values()):.0f}', f'{c.get("peak_gpu_bytes_stage", 0) / 2**30:.2f}']))
    for key, D in Ds.items():
        if D and not D.get('not_run'):
            s = sum(sum(v.get('seconds', {}).values()) for v in D['views'].values())
            rows.append(tr(['D', key, f'{s:.0f}', '-']))
    for n in FIXTURES:
        e = Es.get(n)
        if e and not e.get('not_run'):
            rows.append(tr(['E', FIXN[n] + ' edit', f'{sum(x["seconds"] for x in e["E"].values()):.0f}', f'{e.get("peak_gpu_bytes_stage", 0) / 2**30:.2f}']))
    out += table(rows)
    rows = [tr(['fixture', 'config', 'arm seconds (accumulated over both halves)'], True)]
    for n in FIXTURES:
        c = Cs.get(n)
        src = c['C'] if c and not c.get('not_run') else (Bs[n]['B'] if Bs.get(n) else None)
        if src and 'FIX' in src:
            rows.append(tr([FIXN[n], 'fixed light', ', '.join(f'{a} {i["seconds"]:.2f}' for a, i in src['FIX']['info'].items())]))
    return out + table(rows)


HOWTO = [
    'Bias: relative L1 between an arm and the exact oracle on receiver cells of the stated size, with the half-difference Monte Carlo noise '
    'removed (sqrt(L1^2 - noise^2)); 0 = indistinguishable from the oracle at that noise. Floors drawn on log axes are stated on each chart.',
    'Order groups: R = exterior reflection; k = number of internal reflections between entry and exit (k = 0 is direct transmission TT); '
    'the last group collects k >= 7. Families: R, TT, TRT (k = 1), TRkT (k >= 2).',
    'Room bounce: emitter -> Lambert room receiver -> dielectric entry -> internal composition -> exit -> room receivers. The room\'s '
    'opaque outgoing state is the H2 scalar cell state at 3.125 cm; B0 uses the exact per-hit irradiance; C2 and C4 are gated against B4 '
    'on the same state for bounce and light + bounce.',
    'Receiver maps: Lambert radiance (rho / pi x irradiance) of the optical families on the room face holding most of the oracle flux, '
    '1.5625 cm cells, cropped to the oracle support; one tone scale per figure.',
    'Rendered frames: Q = Mitsuba reference, N = native ECRO without optical-object transport, N + arm = native plus the optical component '
    'read out of the arm\'s receiver maps at the first and second camera vertex. ROI = receiver pixels where the oracle component is at '
    'least 10 % of N + oracle. R = (b_N - b_arm) / (b_N - b_oracle) on the 4 x 4-pooled ROI.',
    'Error maps: |luminance difference| of radiance (W m^-2 sr^-1, Rec. 709 weights), log display on [M x 1e-5, M] with one M for '
    'every error map in the package (receiver and camera); values above M saturate.',
    'Rigid edit: the object is moved; the learned interface weights, the object-local domain and the WL128 tables are reused unchanged; '
    '"stale" keeps the before-edit receiver output in place.',
]


def choose_m():
    """M = 99.9th percentile of the exact oracle's optical luminance radiance over every displayed receiver crop (fixed light and room
    bounce, all fixtures) and every non-zero pixel of the oracle optical component in every rendered view (W m^-2 sr^-1)."""
    v = np.concatenate([x for x in ORACLE if x.size]) if any(x.size for x in ORACLE) else np.array([1.0])
    return float(np.percentile(v, 99.9)), int(v.size)


# ------------------------------------------------------------------------------------------------ main
def main(run, E):
    global SEEDS
    run, E = Path(run).resolve(), Path(E).resolve()
    E.mkdir(parents=True, exist_ok=True)
    dev = '/dev/' in run.as_posix() + '/'
    V = load(run / 'verdict130.json')
    pfile = HERE / 'protocol' / ('protocol130_dev.json' if dev or (V and V.get('protocol', '').endswith('_dev')) else 'protocol130.json')
    pr = json.loads(pfile.read_text(encoding='utf8'))
    SEEDS = [str(s) for s in pr['stageT']['seeds']]
    A = load(run / 'stageA' / 'stageA.json')
    Bs = {n: load(run / 'stageB' / n / 'stageB.json') for n in FIXTURES}
    T = load(run / 'stageT' / 'stageT.json')
    Rj = load(run / 'stageR' / 'stageR.json')          # resource micro-benchmarks (stage R, run alone after the other stages)
    if T is not None and Rj and 'bench' in Rj:
        T = {**T, 'bench': Rj['bench']}
    Cs = {n: load(run / 'stageC' / n / 'stageC.json') for n in FIXTURES}
    Ds = {n: load(run / 'stageD' / n / 'stageD.json') for n in FIXTURES}
    Dm = {f'{n}_moved': load(run / 'stageD' / f'{n}_moved' / 'stageD.json') for n in FIXTURES}
    Es = {n: load(run / 'stageE' / f'{n}_moved' / 'stageE.json') for n in FIXTURES}
    Cr = {n: c for n, c in Cs.items() if c and not c.get('not_run')}
    t_start = time.time()
    # ---------------------------------------------------------------- Stage A
    if A is None:
        add_note('Stage A: not run', 'stageA.json is missing under the run root.')
    else:
        for n in FIXTURES:
            sd = A['source_diagnosis'].get(n)
            if not sd:
                add_note(f'Stage A, {FIXN[n]}: source diagnosis not run', 'no entry in stageA.json source_diagnosis.'); continue
            fn = f'stage_a_{FILEN[n]}_source_state_information_loss.png'
            fig_stage_a_diag(n, sd, E, fn)
            add(fn, f'Stage A, {FIXN[n]}: source-information diagnosis',
                'Every row feeds the exact optical response and exact flight; only the source state differs. Decode rows: the moments of '
                'the lattice consumed by lumped-mass importance decoding or by nodal quadrature. Witness rows: atoms moved inside their '
                'lattice sub-cells so that every moment is unchanged; any linear consumer of those moments returns the same output, so its '
                'error is at least half the witness bias. Sweep rows: witnesses at finer spatial (n x 3) or angular (3 x n) lattices. '
                'Bottom row: the oracle\'s own halves noise.')
        if fig_bounce_ref(A.get('bounce_reference', {}), E, 'stage_a_room_bounce_reference_gather_vs_forward.png'):
            add('stage_a_room_bounce_reference_gather_vs_forward.png', 'Stage A: room-bounce reference check',
                'Relative L1 between the per-hit gather estimator (the oracle input for the bounce family) and an independent forward '
                'estimator, against the expected Monte Carlo noise of the pair; the bias removes that noise. Triangles: G_A limits.', wide=True)
    # ---------------------------------------------------------------- Stage B
    for n in FIXTURES:
        b = Bs.get(n)
        if b is None:
            add_note(f'Stage B, {FIXN[n]}: not run', 'stageB.json is missing.'); continue
        fn = f'stage_b_{FILEN[n]}_receiver_bias_physical_arms_every_configuration.png'
        fig_config_bias(n, b['B'], ['B1', 'B2', 'B3', 'B4d', 'B4m', 'B4'], E, fn,
                        f'{FIXN[n]}: physical arms against the exact oracle at every configuration')
        add(fn, f'Stage B, {FIXN[n]}: receiver bias of the physical arms',
            'One marker per arm and configuration (bias at 3.125 cm receiver cells). Grey bar: the oracle\'s halves noise. The selected '
            'state with the physical response (B4) equals the oracle on light and beam configurations by construction of G_B; at bounce '
            'it carries the opaque cell-state discretization.', wide=True)
    if fig_order_growth(Bs, E, 'stage_b_receiver_error_growth_by_internal_reflection_order.png'):
        add('stage_b_receiver_error_growth_by_internal_reflection_order.png', 'Stage B: error growth with internal-reflection order',
            'Receiver bias of each order group for the moment-state controls (B3, B4d, B4m). The WL128 lattice composition (B2) writes '
            'family maps only and has no per-order record; B4 equals the oracle per order.', wide=True)
    # ---------------------------------------------------------------- Stage T
    if T is None:
        add_note('Stage T: not run', 'stageT.json is missing.')
    else:
        fig_t_accuracy(T, pr, E, 'stage_t_interface_accuracy_by_block_learned_vs_prior.png')
        add('stage_t_interface_accuracy_by_block_learned_vs_prior.png', 'Stage T: interface accuracy, learned vs structural prior',
            'Mean absolute error of the branch throughput per block (exterior reflection, entry transmission, interior reflection, exit '
            'transmission) for both training runs and the constant-F0 prior; the last two groups restrict the interior blocks to the '
            'near-critical band |cos - cos_c| < 0.02. Red bars: G_T limits.', wide=True)
        if fig_t_lobes(T, pr, E, 'stage_t_rough_lobe_width_quantiles.png'):
            add('stage_t_rough_lobe_width_quantiles.png', 'Stage T: rough lobe width',
                'Throughput-weighted q50 / q90 angular deviation: mean absolute error divided by the target quantile, per block and run; '
                'dashed: G_T limits. Rough targets are Monte Carlo; target noise is part of the error.')
        fig_t_training(T, E, 'stage_t_training_curves.png')
        add('stage_t_training_curves.png', 'Stage T: training curves', 'Training-batch and held-validation objective of both runs per material.', wide=True)
    # ---------------------------------------------------------------- Stage C
    for n in FIXTURES:
        c = Cs.get(n)
        if c is None:
            add_note(f'Stage C, {FIXN[n]}: not run', 'stageC.json is missing.'); continue
        if c.get('not_run'):
            add_note(f'Stage C, {FIXN[n]}: not run (prerequisites)', 'prerequisites: ' + summarize(c.get('prerequisites', {}))); continue
        fn = f'stage_c_{FILEN[n]}_receiver_bias_learned_vs_wl128_and_prior.png'
        arms = [f'C2_s{s}' for s in SEEDS] + [f'C3_s{s}' for s in C3_SEEDS] + ['C1', 'C4', 'B4']
        fig_config_bias(n, c['C'], arms, E, fn, f'{FIXN[n]}: learned interface response vs WL128 responses and the prior')
        add(fn, f'Stage C, {FIXN[n]}: receiver bias of the learned and comparison arms',
            'Bias against the exact oracle at 3.125 cm for both learned runs, both WL128 object-level runs, the WL128 scalar table, the '
            'structural prior and the physical response on the same state (B4). At bounce and light + bounce G_C compares the learned arm '
            'with B4 (table); this chart shows the bias against the oracle for every configuration.', wide=True)
    if fig_order_ratio(Cr, pr, E, 'stage_c_per_order_flux_learned_vs_physical.png'):
        add('stage_c_per_order_flux_learned_vs_physical.png', 'Stage C: per-order flux, learned vs physical on the same state',
            'Each order group\'s receiver flux of the learned response (its own outputs re-entering the next order) relative to the '
            'physical response, both runs, with 2 x halves noise bars; grey band: the order component of G_C.', wide=True)
    if fig_families(Cr, pr, E, 'stage_c_interior_family_bias_trt_trkt.png'):
        add('stage_c_interior_family_bias_trt_trkt.png', 'Stage C: interior-family bias',
            'Bias at 3.125 cm of the one-internal-reflection (TRT) and multi-reflection (TRkT) families.', wide=True)
    if fig_beams(Bs, Cr, E, 'stage_bc_beam_pair_position_separation_by_arm.png'):
        add('stage_bc_beam_pair_position_separation_by_arm.png', 'Beam-pair witness: two beams, same port cell, same direction',
            'Separation = how much of the oracle difference between the two beams\' receiver maps an arm reproduces (1 = all); error = L1 '
            'error of that difference. Physical arms from Stage B, learned and comparison arms from Stage C.', wide=True)
    # ---------------------------------------------------------------- receiver maps
    for n in FIXTURES:
        mc_p = run / 'stageC' / n / 'maps_C.pt'
        mb_p = run / 'stageB' / n / 'maps_B.pt'
        mc = torch.load(mc_p, mmap=True, weights_only=True) if mc_p.exists() and n in Cr else None
        mb = torch.load(mb_p, mmap=True, weights_only=True) if mb_p.exists() else None
        if mc is None and mb is None:
            add_note(f'Receiver maps, {FIXN[n]}: not available', 'neither maps_C.pt nor maps_B.pt exists.'); continue
        for cfg in ('FIX', 'BOUNCE'):
            src0 = mc if mc is not None and f'{cfg}:B0' in mc else mb
            if src0 is None or f'{cfg}:B0' not in src0:
                continue
            ref = recv_rad(src0[f'{cfg}:B0']['maps'])
            arms = []
            for a in (f'C2_s{SEEDS[0]}', f'C3_s{C3_SEEDS[0]}'):
                if mc is not None and f'{cfg}:{a}' in mc:
                    arms.append((a, recv_rad(mc[f'{cfg}:{a}']['maps'])))
            if not arms and mb is not None and f'{cfg}:B4' in mb:
                arms.append(('B4', recv_rad(mb[f'{cfg}:B4']['maps'])))
            if mb is not None and f'{cfg}:B3' in mb:
                arms.append(('B3', recv_rad(mb[f'{cfg}:B3']['maps'])))
            fc = top_face(ref)
            fn = f'{FILEN[n]}_receiver_{FACEN[fc].replace(" ", "_")}_{cfg.lower()}_learned_vs_oracle.png'
            receiver_figure(fn, f'{FIXN[n]}, {CFGN[cfg]}: room receivers', ref, arms)
            note = '' if mc is not None else ' Stage C did not run for this fixture: the selected physical state (B4) is shown instead of the learned arms.'
            add(fn, f'Receiver maps, {FIXN[n]}, {CFGN[cfg]}',
                'Top: Lambert radiance of the optical families on the face holding most of the oracle flux (one tone scale): exact oracle, '
                'learned interface response run 1, WL128 object-level learned response run 1, existing H2 moment state. Bottom: absolute '
                'luminance difference from the oracle on the one package scale.' + note, wide=True)
        del mc, mb
    # ---------------------------------------------------------------- Stage D
    Dr = {k: d for k, d in Ds.items() if d and not d.get('not_run')}
    for k, d in Ds.items():
        if d is None:
            add_note(f'Stage D, {FIXN[k]}: not run', 'stageD.json is missing.')
        elif d.get('not_run'):
            add_note(f'Stage D, {FIXN[k]}: not run', d.get('reason', 'not_run record'))
    if fig_recovery(Dr, E, 'stage_d_recovery_by_arm_fixture_view.png', 'Rendered frames: recovery of the oracle improvement over native'):
        add('stage_d_recovery_by_arm_fixture_view.png', 'Stage D: recovery by arm, fixture and view',
            'Left: frame (light -> object -> room); right: frame + room bounce. Colour = fixture, circle / square = view, hollow = not '
            'resolvable. Dashed 0.8 = G_D pass, dotted 0.5 = conditional.', wide=True)
    for key, D in Dr.items():
        for item in frame_figs(run, key, D, E, False):
            if item[0] == 'note':
                add_note(item[1], item[2])
            else:
                add(item[1], item[2], item[3], wide=True)
    # ---------------------------------------------------------------- Stage E
    for n in FIXTURES:
        e = Es.get(n)
        if e is None:
            add_note(f'Stage E, {FIXN[n]} edit: not run', 'stageE.json is missing.')
        elif e.get('not_run'):
            add_note(f'Stage E, {FIXN[n]} edit: not run (prerequisites)', 'prerequisites: ' + summarize(e.get('prerequisites', {})))
    if fig_changed(Es, E, 'stage_e_rigid_edit_changed_region_error_reused_vs_stale.png'):
        add('stage_e_rigid_edit_changed_region_error_reused_vs_stale.png', 'Stage E: changed-region error after the rigid edit',
            'Changed region = union of the before / after oracle 50 % flux cores. Solid: responses re-evaluated with the moved object '
            '(frozen learned weights, both runs; physical B4; WL128 C3 and C1 reused); hatched: the before-edit output kept in place '
            '(stale oracle, stale learned run 1). Dotted: the after-edit oracle halves noise.', wide=True)
    Dmr = {k: d for k, d in Dm.items() if d and not d.get('not_run')}
    for k, d in Dm.items():
        e_ = Es.get(k.replace('_moved', ''))
        if d is None and e_ and not e_.get('not_run'):
            add_note(f'Stage E rendering, {FIXN[k.replace("_moved", "")]} after the edit: not run', 'stageD.json of the moved scene is missing although Stage E ran.')
        if d is not None and d.get('not_run'):
            add_note(f'Stage E rendering, {FIXN[k.replace("_moved", "")]} after the edit: not run', d.get('reason', 'not_run record'))
    if fig_recovery(Dmr, E, 'stage_e_rendered_recovery_after_rigid_edit.png', 'Rendered frames after the rigid edit: recovery (reused vs stale)'):
        add('stage_e_rendered_recovery_after_rigid_edit.png', 'Stage E: rendered recovery after the edit',
            'As the Stage D recovery chart for the moved scenes; stale arms keep the before-edit receiver maps (frame only).', wide=True)
    for key, D in Dmr.items():
        for item in frame_figs(run, key, D, E, True):
            if item[0] == 'note':
                add_note(item[1], item[2])
            else:
                add(item[1], item[2], item[3], wide=True)
    # ---------------------------------------------------------------- draw with the one error scale
    M, n_m = choose_m()
    draw_jobs(E, M)
    t_figs = time.time() - t_start
    parts = []
    for f in FIGS:
        if f['kind'] == 'note':
            parts.append(f'<section class="note"><h3>{html.escape(f["title"])}</h3><p>{html.escape(f["caption"])}</p></section>')
        else:
            parts.append(f'<figure{" class=wide" if f["wide"] else ""}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}">'
                         f'<figcaption><b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>')
    central = V.get('central') if V else None
    devtag = 'DEVELOPMENT RUN (non-evidence; development lights, reduced samples) - ' if dev else ''
    title = f'{devtag}WL130 reviewer package: medium-aware composable H2 transport'
    box = (f'Central verdict: {central}.' if central else 'verdict130.json missing: no verdict for this run root.') + \
        (' This package was built from a development run root; its numbers are calibration only and carry no evidence.' if dev else '')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:21px}} h2{{font-size:16px;margin-top:24px;border-bottom:1px solid #ddd;padding-bottom:4px}} h3{{font-size:15px}}
table{{border-collapse:collapse;font-size:10.5px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:2px 5px;text-align:left;vertical-align:top}}
th{{background:#f3f3f3}}
.box{{background:#f6f6f6;border-left:4px solid {'#e0457b' if dev else '#257de0'};padding:8px 12px;margin:10px 0}}
.dev{{color:#b00040;font-weight:600}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:12.5px;margin-top:6px}}
section.note{{border:1px dashed #b00040;padding:10px 14px;margin:0 0 20px}}
.defs{{font-size:12.5px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4 landscape;margin:10mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:auto}} tr{{break-inside:avoid}}
figure,section.note{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:160mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs{{display:none}}}}
</style></head><body>
<h1>{html.escape(title)}</h1>
{'<p class="dev">Development run root: not evidence. Lights, sample counts and resolution differ from the primary protocol.</p>' if dev else ''}
<p>Worklog: docs/worklogs/130_WORKLOG_MEDIUM_AWARE_COMPOSABLE_H2_TRANSPORT.md. Code: experiments/ecro_mch130 (protocol/{pfile.name},
stage130.py, verdict130.py). Run root: {html.escape(str(run))}. Protocol id in the verdict file: {html.escape(str((V or {}).get('protocol', '-')))}.
Presentation only: no gate or verdict reads this package.</p>
<div class="box">{html.escape(box)}</div>
<h2>Verdicts (verdict130.py, frozen protocol rules)</h2>
{verdict_table(V, pr)}
<h2>Gate summary</h2>
{gate_summary(A, Bs, T, Cs, {**Ds, **Dm}, Es)}
<h2>Arms</h2>
{legend_table()}
<h2>Stage A: tests, opaque regression and the room-bounce reference</h2>
{stage_a_tables(A)}
<h2>Stage B: physical composable H2</h2>
{stage_b_table(Bs)}
<h2>Stage T: learned interface response</h2>
{stage_t_table(T, pr)}
<h2>Stage C: learned composition</h2>
{stage_c_table(Cs)}
<h2>Stage D: rendered frames</h2>
{stage_d_tables(Dr)}
<h2>Stage E: frozen-weight rigid edit</h2>
{stage_e_tables(Es)}
<h3>Rendered frames after the edit</h3>
{stage_d_tables(Dmr)}
<h2>Resources</h2>
{resource_tables(A, Bs, T, Cs, Dr, Es, V)}
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}
<li>{html.escape(f'Error-map scale of this package: M = {M:.4g} W m^-2 sr^-1 (the 99.9th percentile of the exact oracle optical luminance radiance over {n_m} displayed receiver cells and rendered pixels).')}</li></ul>
<h2 class="figs">Figures</h2>
{chr(10).join(parts)}
<h2 class="newpage">Files</h2><p>manifest.json lists every file of this folder with its sha256; the stage result JSON files and verdict130.json are
copied next to the figures.</p>
</body></html>'''
    copies = []
    srcs = [run / 'verdict130.json', run / 'stageA' / 'stageA.json', run / 'stageT' / 'stageT.json', run / 'stageR' / 'stageR.json'] + \
           [run / 'stageB' / n / 'stageB.json' for n in FIXTURES] + [run / 'stageC' / n / 'stageC.json' for n in FIXTURES] + \
           [run / 'stageD' / k / 'stageD.json' for k in list(Ds) + list(Dm)] + [run / 'stageE' / f'{n}_moved' / 'stageE.json' for n in FIXTURES]
    for src in srcs:
        if not src.exists():
            continue
        dst = E / '_'.join(src.relative_to(run).parts)
        shutil.copyfile(src, dst)
        copies.append({'file': dst.name, 'from': str(src), 'sha256': sha(dst)})
    (E / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge130_')
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        sz = pdf.stat().st_size if pdf.exists() else -1
        if sz > 0 and sz == last:
            break
        last = sz
    shutil.rmtree(prof, ignore_errors=True)
    figs = [f for f in FIGS if f['kind'] == 'fig']
    man = {'batch': 'WL130', 'development_run': dev, 'run_root': str(run), 'protocol_file': pfile.name,
           'error_map_scale_M': M, 'error_map_scale_rule': ' '.join(choose_m.__doc__.split()), 'error_map_scale_n_values': n_m,
           'max_displayed_error_over_M': ERRMAX[0] / M if M > 0 else None,
           'error_map_display': '|luminance difference| of radiance (W m^-2 sr^-1, Rec. 709 weights), log on [M*1e-5, M], one M for every error map',
           'receiver_display': 'optical families, Lambert radiance rho / pi E per 1.5625 cm cell, face with most oracle flux, cropped to the oracle support',
           'n_figures': len(figs), 'n_not_run_pages': sum(f['kind'] == 'note' for f in FIGS), 'figure_seconds': t_figs,
           'copies': copies, 'figures': [{'file': f['file'], 'title': f['title'], 'sha256': sha(E / f['file'])} for f in figs],
           'not_run_pages': [{'title': f['title'], 'text': f['caption']} for f in FIGS if f['kind'] == 'note'],
           'index_html_sha256': sha(E / 'index.html'), 'index_pdf_sha256': sha(pdf) if pdf.exists() else None,
           'note': 'Presentation only; no gate or verdict reads this folder.'}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n')
    print(len(figs), 'figures,', man['n_not_run_pages'], 'not-run pages; M', M, '; pdf', pdf.stat().st_size if pdf.exists() else None, flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / 'results/mch130', sys.argv[2] if len(sys.argv) > 2 else REPO / 'evaluation/130')
