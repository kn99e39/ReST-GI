"""WL130A reviewer package (presentation only; no gate or verdict reads it). Written while the primary chain ran (disclosed in the
worklog); it reads the run root and writes figures, index.html, its PDF (Edge headless, one figure per page) and manifest.json.

Display rules:
  frames      linear HDR radiance, one exposure per scene (white = 99th percentile of the reference luminance outside the dilated
              emitter, both views), gamma 2.2 for display only; the emitter clips to white.
  error maps  |luminance(arm - reference)| (mean of the two halves), log scale on [M 1e-4, M] with ONE M for the whole package:
              M = 99.9th percentile of the reference luminance outside the dilated emitter over every displayed view.
usage: python package130a.py [run_root] [out_dir]     (defaults results/cam130a and evaluation/130A)
"""
import hashlib, html, json, shutil, subprocess, sys, tempfile, textwrap, time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval130a as EV  # noqa: E402

EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
LUM = np.array([0.2126, 0.7152, 0.0722])
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8,
                     'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 140})

ARMS = ['B1_s13001', 'B2', 'B3_s13001', 'B3_s13002', 'B4']
ARMN = {'REF': 'reference (Mitsuba path / volpath)', 'B1_s13001': 'original WL130 rendering (run 1)', 'B1_s13002': 'original WL130 rendering (run 2)',
        'B1_phys': 'original rendering, oracle receivers', 'B2': 'corrected physical readout', 'B3_s13001': 'corrected learned readout, run 1',
        'B3_s13002': 'corrected learned readout, run 2', 'B4': 'learned camera excursion, oracle receivers'}
ARMC = {'B1_s13001': '#999999', 'B1_s13002': '#999999', 'B1_phys': '#555555', 'B2': '#d4a017', 'B3_s13001': '#00a37a', 'B3_s13002': '#00a37a',
        'B4': '#8e5cd9', 'REF': '#191919'}
ARMMK = {'B1_s13001': 'X', 'B1_s13002': 'X', 'B1_phys': 'P', 'B2': 'D', 'B3_s13001': 'o', 'B3_s13002': 'o', 'B4': 's', 'REF': '*'}
CHC = ('#d03030', '#2a9d3a', '#2f6fd6')
SCN = {'A_SPH': 'smooth glass sphere, plain room (WL130 fixture)', 'A_RSPH': 'rough glass sphere, plain room (WL130 fixture)',
       'A_SLAB': 'glass slab, plain room (WL130 fixture)', 'A_PRISM': 'tinted glass prism, plain room (WL130 fixture)',
       'B_SPH': 'smooth glass sphere, checkerboard room', 'B_RSPH': 'rough glass sphere, checkerboard room',
       'C1_RGB': 'smooth sphere, red + green + blue lights', 'C2_TSPH': 'tinted smooth sphere (absorbing interior)',
       'C3_CCHK': 'smooth sphere, coloured checkerboard room', 'C4_RTSPH': 'tinted rough sphere',
       'E1_COL': 'edit: light colour changed (warm)', 'E2_MOV': 'edit: sphere moved', 'E3_L1': 'two-light mix: light 1 alone',
       'E3_L2': 'two-light mix: light 2 alone', 'E3_MIX': 'two-light mix: both lights', 'E4_TSPH2': 'edit: interior absorption changed'}
FILEN = {k: k.lower() + '_' + v.split(',')[0].split(':')[-1].strip().replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'and')
         for k, v in SCN.items()}
SEP_SCENES = ['B_SPH', 'B_RSPH', 'C2_TSPH', 'C1_RGB', 'A_PRISM']
SEPN = {'direct_emission': 'direct emitter radiance', 'native_LOW_e1e2': 'native LOW (events 1 + 2)', 'native_TAIL_e3plus': 'native tail (events >= 3)',
        'camera_reflection_R': 'camera-side reflection R', 'camera_transmission_T0': 'camera-side transmission T0',
        'camera_internal_reflection_T1_T2p': 'camera-side internal reflection T1 + T2+', 'external_receiver_room_first': 'room receivers, light (room-first)',
        'BOUNCE_room_first': 'room receivers, room bounce (room-first)', 'optical_HIGH': 'optical HIGH total', 'complete_frame': 'complete frame'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding='utf8')) if Path(p).exists() else None


def tone(x, white):
    return np.clip(np.maximum(x, 0) / max(white, 1e-30), 0, 1) ** (1 / 2.2)


def f3(x, nd=3):
    if x is None:
        return '-'
    if isinstance(x, bool):
        return 'yes' if x else 'NO'
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return f'{x:.{nd}g}' if (abs(x) < 1e-3 and x != 0) or abs(x) >= 1e4 else f'{x:.{nd}f}'
    if isinstance(x, (list, tuple)):
        return ' / '.join(f3(v, nd) for v in x)
    return str(x)


def tr(cells, head=False):
    t = 'th' if head else 'td'
    return '<tr>' + ''.join(f'<{t}>{html.escape(str(c))}</{t}>' for c in cells) + '</tr>'


def table(rows):
    return '<table>' + ''.join(rows) + '</table>'


FIGS, JOBS, MPOOL = [], [], []


def add(file, title, caption):
    FIGS.append(dict(kind='fig', file=file, title=title, caption=caption))


def add_note(title, text):
    FIGS.append(dict(kind='note', title=title, caption=text))


def save(fig, E, file):
    fig.savefig(E / file, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ image figures (two passes)
def obj_crop(rg, shape, pad=24):
    m = rg['OBJ'] | rg['RING_IN']
    if not m.any():
        return None
    ii, jj = np.where(m)
    a, b, c, d = ii.min() - pad, ii.max() + 1 + pad, jj.min() - pad, jj.max() + 1 + pad
    return max(a, 0), min(b, shape[0]), max(c, 0), min(d, shape[1])


def view_data(z, pr):
    rg = EV.regions(z, pr['eval']['roi_frac'], pr['eval']['emit_dilate'], pr['eval']['ring_px'])
    F = EV.frames(z)
    Fm = {a: (v[0] + v[1]) / 2 for a, v in F.items()}
    Q = (z['Q0'] + z['Q1']) / 2
    cov = (z['cover0'] + z['cover1']) / 2
    noemit = ~EV.dilate(cov[..., 3] > 0, pr['eval']['emit_dilate'])
    return rg, Fm, Q, noemit


def draw_jobs(E, M):
    for file, rows, sup, rlab in JOBS:
        nr, nc = len(rows), max(len(r) for r in rows)
        fig, axs = plt.subplots(nr, nc, figsize=(2.3 * nc + 1.6, 2.3 * nr + 0.8), squeeze=False, layout='constrained')
        im_err = None
        for i, row in enumerate(rows):
            for j in range(nc):
                ax = axs[i, j]
                p = row[j] if j < len(row) else None
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if p is None:
                    ax.axis('off'); continue
                if p[0] == 'img':
                    ax.imshow(tone(p[1], p[2]), interpolation='nearest')
                    ax.set_title(textwrap.fill(p[3], 30), fontsize=7.4, color=INK)
                else:
                    im_err = ax.imshow(np.maximum(p[1], M * 1e-4), norm=LogNorm(M * 1e-4, M), cmap='inferno', interpolation='nearest')
                    ax.set_title(textwrap.fill(p[2], 30), fontsize=7.4, color=INK)
            if rlab and rlab[i]:
                axs[i, 0].set_ylabel(textwrap.fill(rlab[i], 16), fontsize=8, rotation=0, ha='right', va='center', color=INK, labelpad=8)
        if im_err is not None:
            cb = fig.colorbar(im_err, ax=axs.ravel().tolist(), fraction=.02, pad=.01)
            cb.ax.tick_params(labelsize=7)
            cb.set_label(f'|luminance difference| W m$^{{-2}}$ sr$^{{-1}}$ (log; one scale for every error map, M = {M:.3g})', fontsize=7)
        fig.suptitle(sup, fontsize=10, color=INK)
        fig.savefig(E / file, bbox_inches='tight')
        plt.close(fig)


def scene_figs(run, sc, pr, views):
    zs = {v: EV.load_view(run / 'scenes' / sc / f'images_{v}.npz') for v in views if (run / 'scenes' / sc / f'images_{v}.npz').exists()}
    if not zs:
        add_note(f'{sc}: not rendered', f'{SCN.get(sc, sc)}: images file missing in this run root.')
        return
    D = {v: view_data(z, pr) for v, z in zs.items()}
    white = float(np.percentile(np.concatenate([(Q @ LUM)[ne] for rg, Fm, Q, ne in D.values()]), 99))
    for rg, Fm, Q, ne in D.values():
        MPOOL.append((Q @ LUM)[ne])
    name = SCN.get(sc, sc)
    rows, rlab, erows, elab = [], [], [], []
    for v, (rg, Fm, Q, ne) in D.items():
        rows.append([('img', Q, white, ARMN['REF'])] + [('img', Fm[a], white, ARMN[a]) for a in ARMS])
        rlab.append(f'view {v}, full frame')
        cb = obj_crop(rg, Q.shape)
        if cb:
            a0, a1, b0, b1 = cb
            rows.append([('img', Q[a0:a1, b0:b1], white, 'reference, object crop')] +
                        [('img', Fm[a][a0:a1, b0:b1], white, ARMN[a] + ', crop') for a in ARMS])
            rlab.append(f'view {v}, object crop')
        erows.append([None] + [('err', np.abs((Fm[a] - Q) @ LUM), f'|{ARMN[a]} - reference|') for a in ARMS])
        elab.append(f'view {v}, full frame')
        if cb:
            erows.append([None] + [('err', np.abs((Fm[a] - Q)[a0:a1, b0:b1] @ LUM), 'object crop') for a in ARMS])
            elab.append(f'view {v}, object crop')
    fn = f'frames_{FILEN[sc]}.png'
    JOBS.append((fn, rows, f'{name}: reference and rendered frames (linear HDR, one exposure for this scene)', rlab))
    add(fn, f'{name}: frames',
        f'Columns: reference, original WL130 rendering, corrected physical readout, corrected learned readout (runs 1 and 2), learned '
        f'camera excursion with oracle receivers. Linear radiance, common white {white:.3g} W m^-2 sr^-1 (99th percentile of the '
        f'reference luminance outside the emitter), display gamma 2.2. The emitter clips to white.')
    fn = f'errors_{FILEN[sc]}.png'
    JOBS.append((fn, erows, f'{name}: |luminance error| against the reference (one absolute scale for the package)', elab))
    add(fn, f'{name}: error maps', 'Absolute luminance radiance error of each arm (mean of the two halves) against the reference, '
        'the package-wide log scale; the first column is empty so that the columns align with the frame figure.')
    if sc in SEP_SCENES and 'V0' in zs:
        z = zs['V0']
        for arm, src in (('B3_s13001', 'C2_s13001'),):
            S = EV.separated(z, arm, src)
            ks = list(SEPN)
            rows = [[('img', S[k], white, SEPN[k]) for k in ks[:5]], [('img', S[k], white, SEPN[k]) for k in ks[5:]]]
            fn = f'separated_outputs_{FILEN[sc]}.png'
            JOBS.append((fn, rows, f'{name}, view V0: separated outputs of the corrected learned readout (run 1), scene exposure', None))
            add(fn, f'{name}: separated outputs (learned, run 1)',
                'Every component shown at the scene exposure, so that its share of the frame is visible: direct emitter radiance, '
                'native LOW / tail (opaque events), camera-side reflection, transmission and internal reflection (camera excursion '
                'through the learned response), the room-first optical receivers (light and room bounce), the optical HIGH total and '
                'the complete frame.')
    if sc == 'B_SPH' and 'V0' in zs:
        rg = D['V0'][0]
        cols = {'EMIT': (1, 1, 0), 'OBJ': (0.2, 0.5, 1), 'REFR': (0, 0.9, 0.9), 'CAUSTIC': (1, 0.4, 0), 'SURR': (0.6, 0.6, 0.6),
                'RING_IN': (1, 0, 1), 'RING_OUT': (0.6, 0, 0.6)}
        img = np.zeros(D['V0'][2].shape)
        for k, c in cols.items():
            img[rg[k]] = c
        fig, ax = plt.subplots(figsize=(6.4, 6.4), layout='constrained')
        ax.imshow(img, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=k) for k, c in cols.items()], loc='lower left', fontsize=8, frameon=True)
        ax.set_title('Evaluation regions, smooth sphere in the checkerboard room, view V0 (REFR is a subset of OBJ)', fontsize=9)
        FIGS_DEFER.append((fig, 'regions_smooth_sphere_view_v0.png', 'Evaluation regions (example)',
                           'Arm-independent regions from camera-sample coverage: EMIT emitter, OBJ dielectric domain, REFR object pixels whose '
                           'transmission reaches the room, CAUSTIC room pixels with an oracle optical share >= 10 %, SURR other room pixels, '
                           'inner / outer silhouette rings. Overlaps are drawn in the listed order (later wins).'))


FIGS_DEFER = []


# ------------------------------------------------------------------------------------------------ charts
def per_scene_chart(E, an, pr, views):
    """OBJ energy ratio per channel per arm, every scene-view."""
    keys = [k for k in an['views'] if k.split(':')[1] in views]
    if not keys:
        return
    arms = ['B1_s13001', 'B2', 'B3_s13001', 'B3_s13002', 'B4']
    fig, axs = plt.subplots(3, 1, figsize=(13, 9.6), sharex=True, layout='constrained')
    x = np.arange(len(keys))
    for c in range(3):
        ax = axs[c]
        for i, a in enumerate(arms):
            y = []
            for k in keys:
                r = (an['views'][k]['arms'].get(a) or {}).get('OBJ')
                y.append(r['channels']['energy_ratio'][c] if r and r.get('channels') else np.nan)
            ax.plot(x + (i - 2) * 0.12, y, ls='none', marker=ARMMK[a], ms=6, color=ARMC[a], mfc='white' if a.endswith('13002') else ARMC[a],
                    label=ARMN[a])
        ax.axhline(1, color=INK2, lw=.8)
        ax.set_ylabel(f'{"RGB"[c]} energy ratio arm / reference')
        ax.set_ylim(0, 1.3)
    axs[-1].set_xticks(x, [k.replace(':', '\n') for k in keys], fontsize=7, rotation=90)
    axs[0].legend(ncol=5, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Object region (OBJ): energy ratio per channel (1 = reference)', fontsize=10)
    fn = 'object_energy_ratio_per_channel_all_scenes.png'
    save(fig, E, fn)
    add(fn, 'Object region energy ratio per channel, every scene-view',
        'Ratio of the arm energy to the reference energy on the camera-visible dielectric (OBJ, 4 x 4 pooled cells), per RGB channel. '
        'The original WL130 rendering (grey X) shows the object nearly black; ratios are clipped at 1.3 for display.')


def bias_chart(E, an, views):
    keys = [k for k in an['views'] if k.split(':')[1] in views]
    regs = ['EMIT', 'OBJ', 'REFR', 'CAUSTIC', 'SURR', 'WHOLE']
    arms = ['B1_s13001', 'B2', 'B3_s13001', 'B3_s13002']
    fig, axs = plt.subplots(len(regs), 1, figsize=(13, 2.1 * len(regs) + 1), sharex=True, layout='constrained')
    x = np.arange(len(keys))
    for ri, rn in enumerate(regs):
        ax = axs[ri]
        for i, a in enumerate(arms):
            y = []
            for k in keys:
                r = (an['views'][k]['arms'].get(a) or {}).get(rn)
                y.append(r['pool4']['bias'] if r and r.get('pool4') else np.nan)
            ax.plot(x + (i - 1.5) * 0.14, y, ls='none', marker=ARMMK[a], ms=5.5, color=ARMC[a], mfc='white' if a.endswith('13002') else ARMC[a],
                    label=ARMN[a])
        ax.set_yscale('log'); ax.set_ylim(1e-4, 2)
        ax.set_ylabel(f'{rn}\nbias', fontsize=8)
    axs[-1].set_xticks(x, [k.replace(':', '\n') for k in keys], fontsize=7, rotation=90)
    axs[0].legend(ncol=4, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Noise-corrected relative L1 bias per region (4 x 4 pooled; log)', fontsize=10)
    fn = 'region_bias_all_scenes.png'
    save(fig, E, fn)
    add(fn, 'Region-qualified bias, every scene-view',
        'Noise-corrected relative L1 bias (sqrt(relL1^2 - noise^2), the two independent halves) on each region. Missing points: region '
        'below the minimum pixel count or bias 0.')


def component_chart(E, an, views):
    keys = [k for k in an['views'] if k.split(':')[1] in views and an['views'][k].get('components')]
    arms = ['B2', 'B3_s13001', 'B3_s13002', 'B4']
    fig, axs = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True, layout='constrained')
    x = np.arange(len(keys))
    for ti, tn in enumerate(('R', 'T0', 'IR')):
        ax = axs[ti]
        for i, a in enumerate(arms):
            y = []
            for k in keys:
                c = an['views'][k]['components'].get(a, {}).get(tn)
                ch = c and c.get('channels')
                y.append(float(np.mean(ch['energy_ratio'])) if ch else np.nan)
            ax.plot(x + (i - 1.5) * 0.14, y, ls='none', marker=ARMMK[a], ms=5.5, color=ARMC[a], mfc='white' if a.endswith('13002') else ARMC[a],
                    label=ARMN[a])
        ax.axhline(1, color=INK2, lw=.8)
        ax.set_ylabel({'R': 'reflection R', 'T0': 'transmission T0', 'IR': 'internal refl. T1+T2+'}[tn] + '\nratio vs tagged ref.', fontsize=8)
        ax.set_ylim(0.5, 1.3)
    axs[-1].set_xticks(x, [k.replace(':', '\n') for k in keys], fontsize=7, rotation=90)
    axs[0].legend(ncol=4, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Camera-side components vs the tagged reference QD on OBJ (channel-mean energy ratio)', fontsize=10)
    fn = 'camera_components_vs_tagged_reference.png'
    save(fig, E, fn)
    add(fn, 'Camera-side reflection, transmission and internal reflection vs the tagged reference',
        'Each camera-side exit tag of the arm (first exterior exit by reflection R, direct transmission T0, transmission after one or '
        'more internal reflections) against the same bucket of the independent tagged path tracer QD, on OBJ. Ratios clipped to '
        '[0.5, 1.3] for display.')


def chroma_chart(E, an, views):
    keys = [k for k in an['views'] if k.split(':')[0] in ('C1_RGB', 'C2_TSPH', 'C3_CCHK', 'C4_RTSPH', 'E1_COL', 'E3_MIX', 'E4_TSPH2', 'B_SPH')
            and k.split(':')[1] in views]
    arms = ['B1_s13001', 'B2', 'B3_s13001', 'B3_s13002']
    fig, axs = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout='constrained')
    x = np.arange(len(keys))
    for ri, rn in enumerate(('OBJ', 'CAUSTIC')):
        ax = axs[ri]
        fl = []
        for i, a in enumerate(arms):
            y = []
            for k in keys:
                r = (an['views'][k]['arms'].get(a) or {}).get(rn)
                c = r and r.get('chroma')
                y.append(c['chroma_L1'] if c else np.nan)
                if i == 0:
                    fl.append(c['floor'] if c else np.nan)
            ax.plot(x + (i - 1.5) * 0.14, y, ls='none', marker=ARMMK[a], ms=5.5, color=ARMC[a], mfc='white' if a.endswith('13002') else ARMC[a],
                    label=ARMN[a])
        ax.plot(x, fl, ls='none', marker='_', ms=18, color=INK, label='reference half-vs-half floor')
        ax.set_yscale('log'); ax.set_ylabel(f'{rn}\nchromaticity L1 (lit cells)', fontsize=8)
    axs[-1].set_xticks(x, [k.replace(':', '\n') for k in keys], fontsize=7.5)
    axs[0].legend(ncol=5, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Chromaticity error on lit cells (rgb / sum, L1), with the reference noise floor', fontsize=10)
    fn = 'chromaticity_error_rgb_scenes.png'
    save(fig, E, fn)
    add(fn, 'Chromaticity error on lit cells, RGB scenes',
        'Mean L1 distance of the chromaticity (r, g, b) / (r + g + b) between arm and reference on lit 4 x 4 cells (reference luminance '
        '>= 5 % of the region 99th percentile; low-energy cells excluded by this predeclared rule). Black bar: the reference half-vs-half floor.')


def absorption_chart(E, an):
    ab = an.get('absorption') or {}
    if not ab:
        add_note('Absorption vs path length: not run', 'No absorption pair in analysis.json.'); return
    keys = list(ab)
    fig, axs = plt.subplots(1, len(keys), figsize=(3.4 * len(keys) + 1, 3.8), squeeze=False, layout='constrained')
    for j, k in enumerate(keys):
        ax = axs[0, j]
        s = ab[k]['sigma_true']
        for i, (a, lab) in enumerate((('reference_QD_T0', 'tagged reference'), ('B2', ARMN['B2']), ('B3_s13001', ARMN['B3_s13001']),
                                      ('B3_s13002', ARMN['B3_s13002']))):
            r = ab[k].get(a)
            if not r:
                continue
            for c in range(3):
                ax.plot(c + (i - 1.5) * 0.15, r[c]['sigma_eff'], marker=ARMMK.get(a, '*'), color=CHC[c], ls='none', ms=6,
                        mfc='white' if a.endswith('13002') else CHC[c], label=lab if c == 0 else None)
        for c in range(3):
            ax.plot([c - .35, c + .35], [s[c]] * 2, color=INK, lw=1.2)
            ax.fill_between([c - .35, c + .35], s[c] * .9, s[c] * 1.1, color=GRID, zorder=0)
        ax.set_xticks(range(3), ['R', 'G', 'B']); ax.set_title(k.replace(':', ', view '), fontsize=8.5)
        ax.set_ylabel('sigma_eff (1/m)')
    axs[0, 0].legend(fontsize=6.8, loc='upper left')
    fig.suptitle('Absorption vs path length: fitted sigma_eff per channel (black line = true sigma_a, band = +-10 %)', fontsize=10)
    fn = 'absorption_sigma_fit_per_channel.png'
    save(fig, E, fn)
    add(fn, 'Absorption vs chord length', 'sigma_eff from -log(T0 tinted / T0 clear) against the camera-ray T0 chord length per 4 x 4 cell '
        '(least squares through the origin), on cells whose clear-scene transmission is >= 95 % native continuation. Markers: tagged '
        'reference, physical readout, learned runs 1 and 2 (open = run 2); colour = channel.')


def edit_chart(E, an):
    ed = an.get('edits') or {}
    if not ed:
        add_note('Frozen-weight edits: not run', 'No edit pair in analysis.json.'); return
    keys, vals = [], []
    for k, r in ed.items():
        for rn in ('CHANGED_OBJECT', 'CHANGED_RECEIVERS'):
            if r.get(rn):
                keys.append(f'{k}\n{rn.split("_")[1].lower()}')
                vals.append(r[rn])
    if not keys:
        add_note('Frozen-weight edits: no changed region', 'Every changed region was below the minimum pixel count.'); return
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(keys)), 4.6), layout='constrained')
    x = np.arange(len(keys))
    series = [('B3_s13001', 'T1', 'learned run 1, after edit', ARMC['B3_s13001'], 'o', None),
              ('B3_s13002', 'T1', 'learned run 2, after edit', ARMC['B3_s13002'], 'o', 'white'),
              ('B3_s13001', 'stale_T0_frame', 'stale before-edit frame (run 1)', '#e0457b', 'v', None),
              ('B3_s13001', 'T0_same_region', 'learned run 1 before edit, same region', INK2, '_', None),
              ('B2', 'T1', ARMN['B2'] + ', after edit', ARMC['B2'], 'D', None)]
    for i, (a, key, lab, c, mk, mf) in enumerate(series):
        y = [(v.get(a) or {}).get(key, {}) for v in vals]
        y = [d.get('bias') if d else np.nan for d in y]
        ax.plot(x + (i - 2) * 0.12, y, ls='none', marker=mk, ms=7, color=c, mfc=mf or c, label=lab)
    y = [(v.get('original_WL130_B1_T1') or {}).get('bias', np.nan) for v in vals]
    ax.plot(x + 0.36, y, ls='none', marker='X', ms=7, color=ARMC['B1_s13001'], label='original WL130 rendering, after edit')
    ax.set_yscale('log'); ax.set_xticks(x, keys, fontsize=7.5)
    ax.set_ylabel('bias vs the after-edit reference')
    ax.legend(fontsize=7.2, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Frozen-weight edits: changed object and changed receivers', fontsize=10, y=1.08)
    fn = 'frozen_weight_edits_bias.png'
    save(fig, E, fn)
    add(fn, 'Frozen-weight edits', 'Bias on the changed region (reference change > 3 x its noise and > 2 % of the after-edit reference) of '
        'the after-edit frame, the stale before-edit frame and the before-edit frame on the same region. Weights are frozen; only the scene '
        'state changes.')


def resource_chart(E, res):
    if not res:
        add_note('Resource stage: not run', 'resource.json missing.'); return
    cs = res.get('cases', {})
    keys = list(cs)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    for j, k in enumerate(keys):
        t = cs[k]['timings']
        items = [('N_split', t.get(next((x for x in t if x.startswith('N_split')), ''), np.nan))] if any(x.startswith('N_split') for x in t) else []
        items += [('OPT room-first', t.get('OPT_room_first_3maps', np.nan))]
        items += [(a.replace('camera_side_', 'camera ' ), t[a]['seconds']) for a in t if a.startswith('camera_side_')]
        axs[0].barh([f'{k}: {n}' for n, _ in items], [v for _, v in items], color=['#257de0'] * len(items), height=0.6)
        if 'after_shared_chain' in cs[k]:
            axs[1].bar([k + '\nper-arm chains', k + '\nshared chain'], [cs[k]['before_per_arm']['seconds'], cs[k]['after_shared_chain']['seconds']],
                       color=['#999999', '#00a37a'])
        else:
            axs[1].bar([k + '\nper-arm (no smooth chain)'], [cs[k]['before_per_arm']['seconds']], color=['#999999'])
    axs[0].set_xlabel('seconds'); axs[1].set_ylabel('seconds (camera side, all corrected arms)')
    axs[0].tick_params(axis='y', labelsize=7)
    fig.suptitle(f'Resource stage ({res.get("res", "?")} px, {res.get("spp", "?")} spp per pixel)', fontsize=10)
    fn = 'resource_timings_and_shared_chain.png'
    save(fig, E, fn)
    add(fn, 'Resource accounting: component times and the shared smooth chain',
        'Left: wall-clock seconds of each frame component at the resource-stage resolution. Right: camera-side seconds of all corrected '
        'arms with one analytic chain per arm (before) and one chain shared by every arm (after, bounded semantics-preserving optimisation; '
        'the maximum absolute output difference is in the resource table).')


# ------------------------------------------------------------------------------------------------ tables
def verdict_table(V, pr):
    if V is None:
        return '<p><b>verdict130a.json missing.</b></p>'
    q = pr['verdict_rules']
    rows = [tr(['item', 'rule (protocol)', 'label', 'checks', 'failures at 1x / 2x', 'first failures'], True)]
    for k, r in V['V'].items():
        fl = r.get('failures_at_1x') or r.get('failures') or []
        first = '; '.join(f'{d.get("what")}{" = " + f3(d.get("value")) if "value" in d else ""}{" (limit " + f3(d.get("limit")) + ")" if "limit" in d else ""}'
                          if isinstance(d, dict) else str(d) for d in fl[:4])
        rows.append(tr([k, q.get(k, ''), r.get('verdict'), r.get('checks', '-'), f'{r.get("n_fail_1x", len(fl))} / {r.get("n_fail_2x", "-")}', first]))
    rows.append(tr(['central', q.get('central', ''), V.get('central'), '', '', '']))
    return table(rows)


def summary_table(an, views):
    rows = [tr(['scene:view', 'region px (EMIT / OBJ / REFR / CAUSTIC / SURR)', 'arm', 'EMIT bias', 'OBJ bias', 'OBJ RGB ratio', 'REFR bias',
                'CAUSTIC bias', 'SURR bias', 'WHOLE bias', 'rings in / out signed'], True)]
    for k, r in an['views'].items():
        if k.split(':')[1] not in views:
            continue
        rp = r['regions_px']
        for a in ('B1_s13001', 'B2', 'B3_s13001', 'B3_s13002', 'B4'):
            ra = r['arms'].get(a) or {}
            g = lambda rn: f3(((ra.get(rn) or {}).get('pool4') or {}).get('bias'))
            obj = ra.get('OBJ') or {}
            rr = ra.get('rings') or {}
            rows.append(tr([k, ' / '.join(str(rp[x]) for x in ('EMIT', 'OBJ', 'REFR', 'CAUSTIC', 'SURR')), ARMN[a], g('EMIT'), g('OBJ'),
                            f3((obj.get('channels') or {}).get('energy_ratio')), g('REFR'), g('CAUSTIC'), g('SURR'), g('WHOLE'),
                            f3([(rr.get(x) or {}).get('signed_rel') for x in ('RING_IN', 'RING_OUT')])]))
    return table(rows)


def attribution_table(an, views):
    rows = [tr(['scene:view', 'difference', 'OBJ relL1', 'REFR relL1', 'CAUSTIC relL1', 'SURR relL1', 'preservation (pure room, run 1 / 2)',
                'REFR correspondence ratio (run 1)', 'reference Q vs QD OBJ bias'], True)]
    lab = {'learned_total_vs_physical': 'learned run 1 - physical', 'learned_camera_excursion': 'learned excursion (B4) - physical',
           'learned_receiver_maps': 'learned run 1 - B4 (receiver maps)', 'learned_total_vs_physical_s13002': 'learned run 2 - physical'}
    for k, r in an['views'].items():
        if k.split(':')[1] not in views:
            continue
        for d, x in r['learned_attribution'].items():
            g = lambda rn: f3((x.get(rn) or {}).get('relL1'))
            cor = (r['arms'].get('B3_s13001') or {}).get('REFR_correspondence') or {}
            rq = ((r.get('reference_qualification') or {}).get('OBJ') or {}).get('pool4') or {}
            rows.append(tr([k, lab.get(d, d), g('OBJ'), g('REFR'), g('CAUSTIC'), g('SURR'), f3(list(r['preservation_pure_room'].values())),
                            f3(cor.get('ratio')), f3(rq.get('bias'))]))
    return table(rows)


def other_tables(an, res):
    out = ''
    sp = an.get('superposition') or {}
    if sp:
        rows = [tr(['view', 'arm', 'region', 'superposed vs direct bias', 'superposed vs reference bias', 'direct vs reference bias',
                    'reference linearity bias (WHOLE)'], True)]
        for v, r in sp.items():
            for a in ('B2', 'B3_s13001', 'B3_s13002'):
                for rn, x in (r.get(a) or {}).items():
                    rows.append(tr([v, ARMN[a], rn, f3((x['superposed_vs_direct'] or {}).get('bias')), f3((x['superposed_vs_ref'] or {}).get('bias')),
                                    f3((x['direct_vs_ref'] or {}).get('bias')), f3(((r['reference_linearity'] or {}).get('WHOLE') or {}).get('bias'))]))
        out += '<h3>Superposition (two-light mix)</h3>' + table(rows)
    ab = an.get('absorption') or {}
    if ab:
        rows = [tr(['pair:view', 'arm', 'sigma_a true (R / G / B)', 'sigma_eff', 'relative error', 'cells', 'corr'], True)]
        for k, r in ab.items():
            for a in ('reference_QD_T0', 'B2', 'B3_s13001', 'B3_s13002'):
                if r.get(a):
                    rows.append(tr([k, a, f3(r['sigma_true']), f3([c['sigma_eff'] for c in r[a]]), f3([c['rel_err'] for c in r[a]]),
                                    f3([c['n_cells'] for c in r[a]]), f3([c['corr'] for c in r[a]])]))
        out += '<h3>Absorption vs path length</h3>' + table(rows)
    ed = an.get('edits') or {}
    if ed:
        rows = [tr(['edit:view', 'region (px)', 'arm', 'after-edit bias', 'stale bias', 'before-edit same-region bias'], True)]
        for k, r in ed.items():
            for rn in ('CHANGED_OBJECT', 'CHANGED_RECEIVERS'):
                x = r.get(rn)
                if not x:
                    rows.append(tr([k, f'{rn} ({r["changed_px"][rn]}): below minimum', '', '', '', ''])); continue
                for a in ('B2', 'B3_s13001', 'B3_s13002'):
                    rows.append(tr([k, f'{rn} ({r["changed_px"][rn]})', ARMN[a], f3(x[a]['T1']['bias']), f3(x[a]['stale_T0_frame']['bias']),
                                    f3(x[a]['T0_same_region']['bias'])]))
        out += '<h3>Frozen-weight edits</h3>' + table(rows)
    if res:
        rows = [tr(['case', 'per-arm chains s', 'shared chain s', 'speedup', 'max abs difference per arm', 'component seconds'], True)]
        for k, c in res['cases'].items():
            rows.append(tr([k, f3(c['before_per_arm']['seconds']), f3((c.get('after_shared_chain') or {}).get('seconds')), f3(c.get('speedup')),
                            f3(list((c.get('max_abs_diff') or {}).values()) or None),
                            '; '.join(f'{n}: {f3(v if not isinstance(v, dict) else v["seconds"])}' for n, v in c['timings'].items())]))
        out += '<h3>Resources</h3>' + table(rows)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(run, E):
    t0 = time.time()
    run, E = Path(run).resolve(), Path(E).resolve()
    E.mkdir(parents=True, exist_ok=True)
    dev = '/dev/' in run.as_posix() + '/'
    an = load(run / 'analysis.json')
    V = load(run / 'verdict130a.json')
    res = load(run / 'resource' / 'resource.json')
    tests = load(run / 'tests' / 'tests.json')
    pfile = HERE / 'protocol' / ('dev_full.json' if dev else 'protocol130a.json')
    pr = json.loads(pfile.read_text(encoding='utf8'))
    views = pr['render']['views']
    views = list(views) if isinstance(views, (list, dict)) else [views]
    scs = sorted(p.name for p in (run / 'scenes').iterdir() if p.is_dir()) if (run / 'scenes').exists() else []
    order = list(SCN) + [s for s in scs if s not in SCN]
    for s in order:
        if s in scs:
            FILEN.setdefault(s, s.lower())
            SCN.setdefault(s, s)
            scene_figs(run, s, pr, views)
    for fig, fn, title, cap in FIGS_DEFER:
        save(fig, E, fn); add(fn, title, cap)
    v = np.concatenate(MPOOL) if MPOOL else np.array([1.0])
    M = float(np.percentile(v, 99.9))
    draw_jobs(E, M)
    if an:
        per_scene_chart(E, an, pr, views); bias_chart(E, an, views); component_chart(E, an, views); chroma_chart(E, an, views)
        absorption_chart(E, an); edit_chart(E, an)
    resource_chart(E, res)
    parts = []
    for f in FIGS:
        if f['kind'] == 'note':
            parts.append(f'<section class="note"><h3>{html.escape(f["title"])}</h3><p>{html.escape(f["caption"])}</p></section>')
        else:
            parts.append(f'<figure><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}">'
                         f'<figcaption><b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>')
    central = V.get('central') if V else None
    title = ('DEVELOPMENT RUN (non-evidence) - ' if dev else '') + 'WL130A reviewer package: camera-visible optical appearance and RGB transport'
    tests_s = ', '.join(f'{k}: {"pass" if (x or {}).get("pass") else "FAIL"}' for k, x in (tests or {}).items() if isinstance(x, dict) and 'pass' in x)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;color:#191919;line-height:1.45}}
h1{{font-size:21px}} h2{{font-size:16px;margin-top:24px;border-bottom:1px solid #ddd;padding-bottom:4px}} h3{{font-size:14px}}
table{{border-collapse:collapse;font-size:10px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:2px 5px;text-align:left;vertical-align:top}}
th{{background:#f3f3f3}} .box{{background:#f6f6f6;border-left:4px solid {'#e0457b' if dev else '#257de0'};padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:12.5px;margin-top:6px}}
section.note{{border:1px dashed #b00040;padding:10px 14px;margin:0 0 20px}} .defs{{font-size:12.5px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4 landscape;margin:10mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} tr{{break-inside:avoid}}
figure,section.note{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:158mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs{{display:none}}}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Worklog: docs/worklogs/130A_WORKLOG_CAMERA_VISIBLE_OPTICAL_APPEARANCE_AND_RGB_TRANSPORT.md. Code: experiments/ecro_cam130a (protocol/{pfile.name},
stage130a.py, eval130a.py, verdict130a.py). Run root: {html.escape(str(run))}. Presentation only: no gate or verdict reads this package.</p>
<div class="box">Central verdict: {html.escape(str(central))}.{' Development run root: calibration only, no evidence.' if dev else ''}</div>
<h2>Verdicts (verdict130a.py, frozen protocol rules)</h2>{verdict_table(V, pr)}
<h2>Arms</h2>{table([tr(['arm', 'meaning'], True)] + [tr([k, v]) for k, v in pr['arms'].items()])}
<h2>Focused tests</h2><p>{html.escape(tests_s or 'tests.json missing')}</p>
<h2>Region-qualified metrics per scene-view</h2>{summary_table(an, views) if an else '<p>analysis.json missing.</p>'}
<h2>Learned attribution, preservation, correspondence and reference qualification</h2>{attribution_table(an, views) if an else ''}
<h2>Cross-scene analyses</h2>{other_tables(an or {}, res)}
<h2>How to read the figures</h2><ul class="defs">
<li>Frames are linear HDR radiance with one exposure per scene for every arm (white = 99th percentile of the reference luminance outside the dilated emitter); gamma 2.2 is for display only.</li>
<li>{html.escape(f'Every error map uses one absolute log scale: M = {M:.4g} W m^-2 sr^-1 = 99.9th percentile of the reference luminance outside the dilated emitter over {v.size} displayed pixels; floor M x 1e-4.')}</li>
<li>bias = sqrt(relL1^2 - noise^2) of the mean difference over 4 x 4 pooled cells, noise from the two independent halves; ratio = arm energy / reference energy.</li>
<li>"original WL130 rendering" = N + room-first optical receivers without the camera-visible readout; "corrected" arms add the emitter and the camera-side excursion through the interface response.</li></ul>
<h2 class="figs">Figures</h2>
{chr(10).join(parts)}
<h2 class="newpage">Files</h2><p>manifest.json lists every file with its sha256; analysis.json, verdict130a.json, tests.json and resource.json are copied here.</p>
</body></html>'''
    copies = []
    for src in (run / 'analysis.json', run / 'verdict130a.json', run / 'tests' / 'tests.json', run / 'resource' / 'resource.json'):
        if src.exists():
            dst = E / src.name
            shutil.copyfile(src, dst)
            copies.append({'file': dst.name, 'from': str(src), 'sha256': sha(dst)})
    (E / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge130a_')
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
    man = {'batch': 'WL130A', 'development_run': dev, 'run_root': str(run), 'protocol_file': pfile.name, 'error_map_scale_M': M,
           'error_map_scale_rule': '99.9th percentile of the reference luminance outside the dilated emitter over every displayed view',
           'error_map_scale_n_values': int(v.size), 'frame_exposure_rule': 'per scene: white = 99th percentile of the reference luminance '
           'outside the dilated emitter (both views); linear radiance, display gamma 2.2', 'n_figures': len(figs),
           'figure_seconds': time.time() - t0, 'copies': copies,
           'figures': [{'file': f['file'], 'title': f['title'], 'sha256': sha(E / f['file'])} for f in figs],
           'not_run_pages': [{'title': f['title'], 'text': f['caption']} for f in FIGS if f['kind'] == 'note'],
           'index_html_sha256': sha(E / 'index.html'), 'index_pdf_sha256': sha(pdf) if pdf.exists() else None,
           'note': 'Presentation only; written while the primary chain ran; no gate or verdict reads this folder.'}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n')
    print(len(figs), 'figures; M', M, '; pdf', pdf.stat().st_size if pdf.exists() else None, flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / 'results/cam130a', sys.argv[2] if len(sys.argv) > 2 else REPO / 'evaluation/130A')
