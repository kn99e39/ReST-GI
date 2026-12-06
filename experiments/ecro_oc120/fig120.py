"""WL120 (OCQ v1) reviewer figures (CPU only: numpy + matplotlib with the Agg backend; no Mitsuba).

  python fig120.py ROOT [OUTDIR]          OUTDIR defaults to ROOT/figs

Reads (never writes) under ROOT: P/cp_<VIEW>_s<k>.npz (camera passes, seeds k = 0, 1), analysis.json (rows, storage, bench, e1; while it
is absent the gated rows and the storage table fall back to GATE1.json), C/e1_sph.json and C/e1_lens.json (E1 metrics with 95 % CIs),
E/bench.json (when analysis.json carries no bench), SCALE and chain.log (development-run banner).
Writes OUTDIR/<name>.png (dpi 120) and OUTDIR/figs.json = [{file, title, caption, inputs, scale_M}], rewritten after every figure.

Every figure is built inside its own try/except: a missing input skips that figure (one log line), an error in one figure is logged with
its traceback and never stops the others; the script exits 0.  Residual maps (figures 5 and 6) share ONE absolute scale: M = the largest
|residual| over every residual panel of every residual figure, displayed as sign(R) sqrt(|R| / M) with colorbar ticks at real values; M
is recorded in figs.json for every residual figure."""
import json, math, os, re, sys, traceback
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import Bbox, blended_transform_factory  # noqa: E402

DPI = 120
TOL, SE_MAX = 0.05, 0.015                    # WL119B Stage D three-state rule (analyzeD_b.TOL / SE_MAX), unchanged in WL120
INA, PRL, NEV = 'INADEQUATE', 'PRECISION_LIMITED', 'NOT_EVALUABLE'      # ADEQUATE (and no state) draws a solid bar

# ------------------------------------------------------------------------------------------------ style
INK, INK2, GRID, AXIS, WARN = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#b3261e'
FS = 8.5                                     # base font size (pt)
ROW_H = 0.25                                 # inches per bar row
BAR_H = 0.66                                 # bar thickness in row units
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.titlesize': FS + 0.5, 'axes.labelsize': FS, 'xtick.labelsize': FS - 0.5,
    'ytick.labelsize': FS - 0.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'hatch.linewidth': 0.9, 'legend.frameon': False, 'axes.titlecolor': INK,
    'axes.titlepad': 5.0})
# one colour per family in every figure (validated adjacent order G, exact, practical, map: CVD dE >= 12.6, normal dE >= 23; the
# diagnostics / controls are de-emphasised gray); every bar / point also carries its arm name, so colour is never the only identity
# channel.  Verdict states are fill styles (solid / white hatch / hollow outline), shown in the legend in near-black ink.
FAM = {
    'G': ('glass radiance table (G)', '#257de0'),
    'exact': ('optical correspondence, exact external field', '#00b894'),
    'practical': ('optical correspondence, room-cell external field', '#f47230'),
    'map': ('compressed correspondence map', '#6a4ce2'),
    'diag': ('diagnostic decomposition / control', '#a3a3a3'),
}
DIV = LinearSegmentedColormap.from_list('wl120_div', ['#0e3d7e', '#338ced', '#efefef', '#ec6a6a', '#9e1a1b'])
RND = RendererAgg(16, 16, DPI)               # text measurement with the renderer's own hinting (= the saved PNG's text widths)

# ------------------------------------------------------------------------------------------------ arms, views, ROIs
G_SPH = ['SA_coarse_m1', 'SA_coarse_m4', 'SA_spr_m1', 'SA_spr_m4', 'SA_f8_m1', 'SA_f8_m4', 'SA_coarse_m16', 'SA_spr_m16']
G_LENS = ['SA_L72_m1', 'SA_L72_m4', 'SA_L72x4_m1', 'SA_L72x4_m4']
OCQ = ['ocq_x', 'ocq_S1', 'ocq_S2', 'ocq_S4', 'ocq_S8']
LADDER = ['ocq_x', 'ocq_S1', 'ocq_S2', 'ocq_S4', 'ocq_S8', 'ocq_Sd1', 'ocq_Sd4', 'ocq_Sd8', 'ocq_Sdd1', 'ocq_Sdd4', 'ocq_Sdd8']
ROOM_ARMS = ['ocq_S1', 'ocq_S2', 'ocq_S4', 'ocq_S8']
MAPS_SPH = ['m1_coarse_m1', 'm1_coarse_m4', 'm1_spr_m1', 'm1_spr_m4', 'm1_f8_m4', 'm0_coarse_m1', 'm0_spr_m4']
MAPS_LENS = ['m1_L72_m1', 'm1_L72_m4', 'm1_L72x4_m1', 'm1_L72x4_m4', 'm0_L72_m1', 'm0_L72x4_m4']
INTER_SPH = ['m1_coarse_m1_S1', 'm1_spr_m4_S4']
RE_INTER = re.compile(r'^m[01]_.+_S\d+$')
GATED = [('S_V0', 'receiver_minus_caustic'), ('S_VCS', 'floor_caustic'), ('S_VCC', 'ceiling')]
VIEW_TXT = {
    'S_V0': 'glass sphere, room view', 'S_VCS': 'glass sphere, floor-caustic zoom', 'S_VCC': 'glass sphere, ceiling zoom',
    'S105_V0': 'glass sphere IOR 1.05, room view', 'S_moved_V0': 'glass sphere moved (rigid edit), room view',
    'M_V0': 'index-matched sphere (IOR 1.0), room view', 'O_V0': 'opaque sphere, room view', 'L_V0': 'glass slab, room view',
    'S_V0_l128': 'glass sphere, held-out light 128, room view', 'S_V0_l129': 'glass sphere, held-out light 129, room view',
    'S_ZC_l128': 'glass sphere, held-out light 128, caustic zoom', 'S_ZC_l129': 'glass sphere, held-out light 129, caustic zoom',
    'LZ_V0': 'glass lens, room view', 'LZ_VCL': 'glass lens, focal floor view', 'LZ_VTL': 'glass lens, through-lens view',
    'LZ_P_VTL': 'glass lens in a black plate, through-lens view', 'LZ_M_VCL': 'index-matched lens (IOR 1.0), focal floor view',
    'LZ_moved_VCL': 'glass lens moved (rigid edit), focal floor view',
    'LZ_rot_VCL': 'glass lens rotated 25 deg (rigid edit), focal floor view',
    'LZ_P_V0': 'glass lens in a black plate (external geometry changed), room view'}
ROI_TXT = {
    'receiver_minus_caustic': 'room receivers without the floor caustic', 'floor_caustic': 'floor caustic', 'ceiling': 'ceiling',
    'annulus': 'floor annulus around the focal spot', 'floor_near': 'floor near the lens', 'receiver': 'all room receivers',
    'through_focal': 'lens pixels showing the focal spot', 'focal': 'focal spot', 'walls': 'walls', 'object': 'object pixels',
    'floor_far': 'floor far from the lens'}
ROI_SHORT = {'receiver_minus_caustic': 'receivers without caustic', 'annulus': 'focal annulus', 'floor_near': 'floor near lens',
             'through_focal': 'lens pixels showing the focal spot'}
REUSE_HEAD = {'S_V0_l128': 'held-out light 128, room view', 'S_V0_l129': 'held-out light 129, room view',
              'S_ZC_l128': 'held-out light 128, caustic zoom', 'S_ZC_l129': 'held-out light 129, caustic zoom',
              'S_moved_V0': 'sphere moved (rigid edit), room view', 'LZ_VCL': 'canonical pose, focal floor view',
              'LZ_moved_VCL': 'lens moved (rigid edit), focal floor view',
              'LZ_rot_VCL': 'lens rotated 25 deg (rigid edit), focal floor view',
              'LZ_V0': 'canonical scene, room view', 'LZ_P_V0': 'black plate added (external geometry), room view'}
ROOM_CM = {1: '25', 2: '12.5', 4: '6.25', 8: '3.125'}
NAMING = ('Arm names. SA_<cells>_m<k>: glass radiance table G on <cells> (sphere: coarse 8x4, spr 32x16, f8 64x32 cells; lens: L72 = 72 '
          'patches, L72x4 = 1,152 sub-patches) x 64 ECRO direction bins x k angular sub-bins, scored against the WL119B exact read pt. '
          'ocq_x: exact optical correspondence + exact external field. ocq_S1 / S2 / S4 / S8: exact correspondence + external field '
          'averaged over 25 / 12.5 / 6.25 / 3.125 cm room cells (S1 = the existing ECRO room layout). m1_<layout> / m0_<layout>: '
          'first- / zeroth-order compressed correspondence map on that slot layout with the exact external field; m1_<layout>_S<l>: '
          'map + room cells of level l. Correspondence and map arms are scored against this batch\'s exact read pt120.')
LADDER_NOTE = (' ocq_Sd<l>: as ocq_S<l>, but the direct light is evaluated at the exact external hit point; ocq_Sdd<l>: direct and '
               'dielectric-direct light at the exact point (diagnostic decompositions of the room-cell error).')
EPS_AXIS = 'class-2 read error ε (debiased relative RMS over 8x8-pixel blocks)'
STATE_NOTE = (f'States (WL119B rule, tolerance {TOL}): adequate = ε <= {TOL} and SE <= {SE_MAX}; inadequate = ε - 2 SE > {TOL}; '
              'precision limited = neither; not evaluable (n/e) = the support gate failed. Error bars: +-2 SE (launch jackknife, or '
              'masked-pixel block bootstrap when blocks are few).')


class Missing(Exception):
    """An expected input is absent: the figure is skipped with one log line."""


def log(msg):
    print(f'fig120: {msg}', flush=True)


def jload(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as e:                   # a malformed file counts as missing
        log(f'unreadable {p.name}: {type(e).__name__}: {e}')
        return None


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def family(arm):
    if arm.startswith(('SA_', 'G_')) or arm in ('F1_8', 'F1_dense', 'X8', 'EXC8'):
        return 'G'
    if arm in ('ocq_x', 'OCQ_x', 'OCQ_x_all', 'C8', 'Cpush', 'Cpush_D', 'Cpush_1r'):
        return 'exact'
    if re.fullmatch(r'(ocq|c1)_S\d+', arm):
        return 'practical'
    if re.match(r'(rb_)?m[01]_', arm) or arm.startswith(('OCQ_m1_', 'map_')):
        return 'map'
    return 'diag'


def color(arm):
    return FAM[family(arm)][1]


def ref_of(arm):
    if arm.startswith('SA_'):
        return 'pt'
    if arm.startswith('c1_'):
        return 'c1_pt1'
    return 'pt120'


def where(view, roi):
    return f'{VIEW_TXT.get(view, view)}: {ROI_TXT.get(roi, roi)}'


def roi_short(roi):
    return ROI_SHORT.get(roi, ROI_TXT.get(roi, roi))


def arm_phrase(arm):
    """Plain-language name of an arm for panel titles."""
    m = re.fullmatch(r'ocq_S(\d+)', arm)
    if m:
        return f'correspondence + {ROOM_CM.get(int(m.group(1)), "?")} cm room cells ({arm})'
    if arm == 'ocq_x':
        return 'exact correspondence (ocq_x)'
    if arm.startswith('SA_'):
        return f'glass table {arm}'
    if re.match(r'm1_', arm):
        return f'first-order map {arm}'
    if re.match(r'm0_', arm):
        return f'zeroth-order map {arm}'
    m = re.fullmatch(r'c1_S(\d+)', arm)
    if m:
        return f'receiver table, {ROOM_CM.get(int(m.group(1)), "?")} cm cells ({arm})'
    m = re.fullmatch(r'c1_Ddd(\d+)', arm)
    if m:
        return f'{ROOM_CM.get(int(m.group(1)), "?")} cm cells, dielectric-direct exact ({arm})'
    return arm


def fmt_v(e):
    a = abs(e)
    if a < 0.1:
        return f'{e:.3f}'
    return f'{e:.2f}' if a < 10 else f'{e:.3g}'


def fmt_bytes(b):
    for u, s in ((1e9, 'GB'), (1e6, 'MB'), (1e3, 'kB')):
        if b >= u:
            return f'{b / u:.3g} {s}'
    return f'{b:.0f} B'


def fmt_signed(v):
    if v == 0:
        return '0'
    return f'{v:+.2g}'.replace('e-0', 'e-').replace('e+0', 'e+')


# ------------------------------------------------------------------------------------------------ data
class Data:
    """Read-only access to one run root; camera-pass images are seed means, loaded on demand and cached (lobe-summed RGB float64)."""

    def __init__(self, root):
        self.root = Path(root)
        self.analysis = jload(self.root / 'analysis.json')
        self.gate1 = jload(self.root / 'GATE1.json')
        a, g = self.analysis or {}, self.gate1 or {}
        if a.get('rows'):
            self.rows, self.rows_file = a['rows'], 'analysis.json'
        elif g.get('rows'):
            self.rows, self.rows_file = g['rows'], 'GATE1.json'
        else:
            self.rows, self.rows_file = {}, None
        self.storage = a.get('storage') or g.get('storage') or {}
        self.storage_file = 'analysis.json' if a.get('storage') else ('GATE1.json' if g.get('storage') else None)
        self.bench, self.bench_file = a.get('bench'), 'analysis.json'
        if not self.bench:
            self.bench, self.bench_file = jload(self.root / 'E' / 'bench.json'), 'E/bench.json'
        self._img, self._names, self.nseed = {}, {}, {}
        self.banner = self._banner()

    def _banner(self):
        scale = None
        try:
            scale = (self.root / 'SCALE').read_text().strip()
        except OSError:
            pass
        dev = False
        try:
            starts = [l for l in (self.root / 'chain.log').read_text().splitlines() if ' START ' in l]
            dev = bool(starts) and ' dev=1' in starts[-1]
        except OSError:
            pass
        if dev or (scale and scale != '1'):
            return (f'Development run (sample budgets / {scale or "?"}{", development seeds" if dev else ""}): '
                    f'layout check only, not evidence')
        return None

    def rowset(self, view, roi):
        rs = self.rows.get(f'{view}:{roi}')
        return rs if isinstance(rs, dict) else None

    def row(self, view, roi, arm):
        r = (self.rowset(view, roi) or {}).get(arm)
        return r if isinstance(r, dict) else None

    def arms_at(self, view, roi):
        return [a for a, r in (self.rowset(view, roi) or {}).items() if not a.startswith('_') and isinstance(r, dict)]

    def cp_files(self, view):
        return [p for p in (self.root / 'P' / f'cp_{view}_s{k}.npz' for k in (0, 1)) if p.exists()]

    def names(self, view):
        if view not in self._names:
            fs = self.cp_files(view)
            if not fs:
                return []
            with np.load(fs[0]) as z:
                self._names[view] = [str(x) for x in z['names']]
        return self._names[view]

    def images(self, view, arms):
        """{arm: seed-mean lobe-summed RGB image [H, W, 3]} for the requested arms present in every available seed file; the keys '_Q'
        (camera estimator: total radiance) and '_Q_c2' (its R1 HIGH class-2 bucket) come from 'dec'.  Raises Missing without files."""
        fs = self.cp_files(view)
        if not fs:
            raise Missing(f'no camera pass P/cp_{view}_s*.npz')
        c = self._img.setdefault(view, {})
        need = [a for a in arms if a not in c]
        if need:
            acc = {a: [] for a in need}
            for f in fs:
                with np.load(f) as z:
                    names = [str(x) for x in z['names']]
                    dec = img = None
                    for a in need:
                        if a in ('_Q', '_Q_c2'):
                            if dec is None:
                                dec = np.asarray(z['dec'], np.float64)
                            acc[a].append(dec[..., 0, :] if a == '_Q' else dec[..., 2, :])
                        elif a in names:
                            if img is None:
                                img = z['img']
                            acc[a].append(np.asarray(img[names.index(a)], np.float64).sum(2))
                    del dec, img
            for a in need:
                c[a] = sum(acc[a]) / len(acc[a]) if len(acc[a]) == len(fs) else None
            self.nseed[view] = len(fs)
        return {a: c[a] for a in arms if c.get(a) is not None}

    def cp_inputs(self, view):
        return [str(p.relative_to(self.root)) for p in self.cp_files(view)]


def best_arm(D, view, roi, arms):
    """The arm with the lowest numeric eps on (view, roi), or None."""
    sc = [(num((D.row(view, roi, a) or {}).get('eps')), a) for a in arms]
    sc = [(e, a) for e, a in sc if e is not None]
    return min(sc)[1] if sc else None


# ------------------------------------------------------------------------------------------------ layout helpers
def text_w(s, size=FS, weight='normal'):
    """Rendered width of the widest line of s at DPI, inches."""
    prop = FontProperties(family='DejaVu Sans', size=size, weight=weight)
    return max((RND.get_text_width_height_descent(l, prop, ismath=False)[0] for l in str(s).split('\n') if l), default=0.0) / DPI


_WW = {}


def _word_w(w, size, weight):
    k = (w, size, weight)
    if k not in _WW:
        _WW[k] = text_w(w, size, weight)
    return _WW[k]


def wrap(s, width_in, size, weight='normal'):
    """Greedy word wrap of every line of s to a measured width (inches)."""
    sp = _word_w('x x', size, weight) - 2 * _word_w('x', size, weight)
    out = []
    for para in s.split('\n'):
        cur, cw = [], 0.0
        for w in para.split(' '):
            ww = _word_w(w, size, weight)
            add = ww if not cur else cw + sp + ww
            if cur and add > width_in:
                out.append(' '.join(cur))
                cur, cw = [w], ww
            else:
                cur.append(w)
                cw = add
        out.append(' '.join(cur))
    return '\n'.join(out)


def nlines(s):
    return s.count('\n') + 1 if s else 0


def wrap_title(s, width_in, size=FS):
    """Wrap every line of a panel title to the measured panel width."""
    return wrap(s, width_in, size)


def fit_text(s, width_in, size, weight='bold', min_size=FS - 2):
    """(text, size) fitting width_in: shrink the font down to min_size, then truncate with an ellipsis."""
    while size > min_size and text_w(s, size, weight) > width_in:
        size -= 0.5
    if text_w(s, size, weight) > width_in:
        while len(s) > 4 and text_w(s + '…', size, weight) > width_in:
            s = s[:-1]
        s += '…'
    return s, size


def line_h(size):
    return size * 1.32 / 72


class Page:
    """Inch-based figure layout: a header (wrapped title + optional banner), panel columns with their own left label margins, and a
    footer (legend + wrapped notes)."""

    def __init__(self, title, banner, ncols, nrows, pw, ph, lefts, right=0.45, hgap=0.62, ptitle_lines=2, xlabel=True,
                 legend=(), notes='', ncol=None, extra_right=0.0):
        phs = list(ph) if isinstance(ph, (list, tuple)) else [ph] * nrows
        self.W = sum(lefts) + ncols * pw + right + extra_right
        self.title = wrap(title, self.W - 0.45, FS + 2.5, 'bold')
        self.banner = banner
        head = 0.14 + nlines(self.title) * line_h(FS + 2.5) + (line_h(FS) + 0.04 if banner else 0.0)
        top = head + 0.12 + ptitle_lines * line_h(FS + 0.5)
        self.legend = list(legend)
        avail = self.W - 0.5
        if self.legend:
            colw = max(text_w(l, FS - 0.5) for _, l in self.legend) + 0.62
            self.ncol = ncol or max(1, min(len(self.legend), int(avail // colw)))
            self.leg_h = math.ceil(len(self.legend) / self.ncol) * (FS - 0.5) * 1.75 / 72 + 0.06
        else:
            self.ncol, self.leg_h = 1, 0.0
        self.notes = wrap(notes, avail, FS - 1) if notes else ''
        self.notes_h = nlines(self.notes) * line_h(FS - 1) + 0.05 if notes else 0.0
        self.xl_h = 0.46 if xlabel else 0.12
        bottom = self.xl_h + self.leg_h + self.notes_h + 0.12
        self.H = top + sum(phs) + (nrows - 1) * hgap + bottom
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.axes = [[None] * ncols for _ in range(nrows)]
        x = 0.0
        for c in range(ncols):
            x += lefts[c]
            for r in range(nrows):
                y = bottom + sum(phs[r + 1:]) + (nrows - 1 - r) * hgap
                self.axes[r][c] = self.fig.add_axes([x / self.W, y / self.H, pw / self.W, phs[r] / self.H])
            x += pw
        self.bottom, self.top_in = bottom, top
        f = self.fig
        f.text(0.2 / self.W, 1 - 0.12 / self.H, self.title, ha='left', va='top', fontsize=FS + 2.5, weight='bold', color=INK)
        if banner:
            yb = 0.12 + nlines(self.title) * line_h(FS + 2.5) + 0.04
            f.text(0.2 / self.W, 1 - yb / self.H, banner, ha='left', va='top', fontsize=FS, color=WARN, weight='bold')
        y0 = self.bottom - self.xl_h
        if self.legend:
            f.legend([h for h, _ in self.legend], [l for _, l in self.legend], loc='upper left', bbox_to_anchor=(0.2 / self.W, y0 / self.H),
                     ncol=self.ncol, fontsize=FS - 0.5, handlelength=1.8, handleheight=0.9, columnspacing=1.2, borderaxespad=0.0,
                     borderpad=0.0, labelcolor=INK)
        if self.notes:
            f.text(0.2 / self.W, (y0 - self.leg_h - 0.02) / self.H, self.notes, ha='left', va='top', fontsize=FS - 1, color=INK2)

    def ax_inches(self, ax):
        b = ax.get_position()
        return b.x0 * self.W, b.y0 * self.H, b.width * self.W, b.height * self.H


class Out:
    def __init__(self, outdir):
        self.dir = Path(outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.items = []

    def save(self, fig, name, title, caption, inputs, scale_M=None):
        tmp = self.dir / (name[:-4] + '.tmp.png')
        fig.savefig(tmp, dpi=DPI)
        plt.close(fig)
        os.replace(tmp, self.dir / name)
        self.items = [x for x in self.items if x['file'] != name]
        self.items.append({'file': name, 'title': title, 'caption': caption, 'inputs': sorted(set(inputs)),
                           'scale_M': None if scale_M is None else float(scale_M)})
        self.write()
        log(f'wrote {name}')

    def write(self):
        tmp = self.dir / 'figs.json.tmp'
        tmp.write_text(json.dumps(self.items, indent=1))
        os.replace(tmp, self.dir / 'figs.json')


def with_banner(D, caption):
    return (D.banner + '. ' if D.banner else '') + caption


# ------------------------------------------------------------------------------------------------ bar drawing
def robust_top(vals, floor=2.5 * TOL):
    """Axis end for bar / point plots: every value unless the largest exceeds 1.6 x (2 x the 80th percentile); then that cap (longer
    bars are cut and labelled)."""
    v = np.array([x for x in vals if x is not None and np.isfinite(x) and x > 0], float)
    if not len(v):
        return floor * 1.06
    vmax = float(v.max())
    cap = max(floor, 2.0 * float(np.percentile(v, 80)))
    return max(floor, vmax if vmax <= 1.6 * cap else cap) * 1.06


def bar_item(rw, y, arm, missing='not run on this view'):
    """A bar from an analysis row {eps, se, state}: whiskers +-2 SE."""
    if rw is None:
        return {'y': y, 'v': None, 'note': missing}
    e, se = num(rw.get('eps')), num(rw.get('se'))
    st = rw.get('state') or rw.get('verdict')
    if e is None:
        return {'y': y, 'v': None, 'note': 'not evaluable'}
    return {'y': y, 'v': e, 'lo': None if se is None else e - 2 * se, 'hi': None if se is None else e + 2 * se,
            'pm': None if se is None else 2 * se, 'state': st, 'color': color(arm)}


def draw_bars(ax, items, top, tol=True, xlabel=EPS_AXIS, bold_values=()):
    """Horizontal bars (solid: adequate / no state; white hatch: INADEQUATE; hollow outline: PRECISION_LIMITED or NOT_EVALUABLE),
    whiskers, a value label at each bar end; bars beyond `top` are cut (white break mark, the label carries the value and '(cut)')."""
    xmax = top * 1.27
    ax.set_xlim(0, xmax)
    ticks = [t for t in MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, top) if -1e-12 <= t <= top * (1 + 1e-9)]
    ax.set_xticks(ticks)
    ax.grid(axis='x', color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['left'].set_color(AXIS)
    ax.tick_params(axis='y', length=0, pad=4)
    ax.tick_params(axis='x', length=3, color=AXIS)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=FS - 0.5)
    pad = 0.012 * xmax
    for it in items:
        y, v = it['y'], it['v']
        if v is None:
            ax.text(pad, y, it.get('note', ''), ha='left', va='center', fontsize=FS - 1.5, color=INK2, style='italic', zorder=5)
            continue
        st = it.get('state')
        cut = v > top
        w = min(max(v, 0.0), top)
        if st in (PRL, NEV):
            ax.barh(y, w, height=BAR_H * 0.92, facecolor='white', edgecolor=it['color'], linewidth=1.3, zorder=2)
        else:
            ax.barh(y, w, height=BAR_H, color=it['color'], linewidth=0, zorder=2)
        if st == INA:
            ax.barh(y, w, height=BAR_H, facecolor='none', edgecolor='white', hatch='////', linewidth=0, zorder=3)
        if cut:
            for dx in (0.93, 0.955):
                ax.plot([top * dx, top * (dx + 0.02)], [y + BAR_H / 2, y - BAR_H / 2], color='white', lw=2.0, zorder=4,
                        solid_capstyle='butt')
        lo, hi = it.get('lo'), it.get('hi')
        if not cut and lo is not None and hi is not None:
            ax.errorbar(v, y, xerr=[[max(v - lo, 0.0)], [max(hi - v, 0.0)]], fmt='none', ecolor=INK, elinewidth=0.9, capsize=2.2,
                        capthick=0.9, zorder=4)
        if cut:
            lab, xl = fmt_v(v) + ' (cut)', top
        else:
            lab, xl = fmt_v(v), min(max(hi if hi is not None else w, w), xmax)
        if st == NEV:
            lab += ' n/e'
        b = it.get('arm') in bold_values
        ax.text(xl + pad, y, lab, ha='left', va='center', fontsize=FS - 1.5, color=INK if b else INK2, weight='bold' if b else 'normal',
                zorder=6, clip_on=False, bbox=dict(facecolor='white', edgecolor='none', pad=0.4, alpha=0.85))
    if tol and TOL <= top:
        ax.axvline(TOL, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=5)


def state_legend():
    return [(Patch(facecolor=INK, linewidth=0), 'solid: adequate'),
            (Patch(facecolor=INK, edgecolor='white', hatch='////', linewidth=0), 'white hatch: inadequate'),
            (Patch(facecolor='white', edgecolor=INK, linewidth=1.3), 'hollow: precision limited (n/e: not evaluable)'),
            (Line2D([0], [0], color=INK, lw=1.0, ls=(0, (4, 3))), 'tolerance 0.05'),
            (Line2D([0], [0], color=INK, lw=0.9, marker='|', markersize=7, markeredgewidth=0.9), '±2 SE')]


def fam_legend(fams, labels=None):
    labels = labels or {}
    return [(Patch(facecolor=FAM[f][1], linewidth=0), labels.get(f, FAM[f][0])) for f in fams]


def y_layout(arms, gap=0.45):
    """Row positions (top to bottom) with a gap between families."""
    ys, y, prev = [], 0.0, None
    for a in arms:
        f = family(a)
        if prev is not None and f != prev:
            y += gap
        ys.append(y)
        y += 1.0
        prev = f
    return ys


def set_rows(ax, ys, labels, show=True, bold=(), span=None):
    """Row ticks / labels top to bottom; span = the row extent the panel was sized for (keeps one row height across panels)."""
    ax.set_yticks(ys)
    ax.set_yticklabels(labels if show else [''] * len(ys))
    lo = min(ys) if ys else 0.0
    ax.set_ylim(lo + (span if span is not None else (max(ys) - lo if ys else 0.0)) + 0.75, lo - 0.75)
    if show and bold:
        for t, l in zip(ax.get_yticklabels(), labels):
            if l.strip() in bold:
                t.set_fontweight('bold')


# ------------------------------------------------------------------------------------------------ figures 1 and 3
def gated_bars(D, O, name, arms, title, caption, notes, fam_labels=None):
    present = [k for k in GATED if D.rowset(*k)]
    if not present:
        raise Missing('no gated rows (analysis.json / GATE1.json)')
    arms = [a for a in arms if any(D.row(v, r, a) for v, r in GATED)]
    if not arms:
        raise Missing('none of the listed arms has a gated row')
    ys = y_layout(arms)
    lab = ['pt120 vs pt (exact reads)' if a == 'pt120_vs_pt' else a for a in arms]
    vals = []
    for v, r in GATED:
        for a in arms:
            it = bar_item(D.row(v, r, a), 0, a)
            if it['v'] is not None:
                vals.append(it['hi'] if it.get('hi') is not None else it['v'])
    top = robust_top(vals)
    fams = [f for f in FAM if any(family(a) == f for a in arms)]
    leg = fam_legend(fams, fam_labels) + state_legend()
    lw = text_w('\n'.join(lab), FS - 0.5) + 0.3
    P = Page(title, D.banner, 3, 1, 3.85, (max(ys) + 1.5) * ROW_H, [lw, 0.32, 0.32], legend=leg, notes=notes)
    for j, (v, r) in enumerate(GATED):
        ax = P.axes[0][j]
        if not D.rowset(v, r):
            ax.text(0.5, 0.5, 'no rows for this view\n(camera pass not run)', transform=ax.transAxes, ha='center', va='center',
                    color=INK2, style='italic')
            items = []
        else:
            items = []
            for a, y in zip(arms, ys):
                it = bar_item(D.row(v, r, a), y, a)
                it['arm'] = a
                items.append(it)
        draw_bars(ax, items, top, xlabel=EPS_AXIS if j == 1 else '')
        set_rows(ax, ys, lab, show=(j == 0))
        ax.set_title(f'{VIEW_TXT.get(v, v)}\n{ROI_TXT.get(r, r)}', loc='left')
    inputs = [D.rows_file] if D.rows_file else []
    O.save(P.fig, name, title, with_banner(D, caption), inputs)


def fig1(D, O):
    extra = sorted({a for v, r in GATED for a in D.arms_at(v, r) if re.match(r'm[01]_', a)} - set(MAPS_SPH) - set(INTER_SPH))
    arms = ['pt120_vs_pt'] + G_SPH + OCQ + MAPS_SPH + INTER_SPH + extra
    title = ('Glass sphere, three gated regions: class-2 read error of glass radiance tables vs optical correspondence and '
             'compressed maps (bars, ±2 SE)')
    cap = ('Per arm, the debiased block error ε of its class-2 reads (camera paths whose second vertex lies on the glass) against '
           'the exact read on the same camera launches, on the three gated regions: room view without the floor caustic, floor-caustic '
           'zoom, ceiling zoom. Colour = family; white hatch = INADEQUATE; hollow = PRECISION_LIMITED. The top row (gray) compares the '
           'two exact reads (pt120 vs WL119B pt). ' + STATE_NOTE + ' Bars beyond the axis end are cut and labelled. ' + NAMING)
    gated_bars(D, O, 'class2_read_error_on_gated_rois_glass_tables_vs_optical_correspondence_bars.png', arms, title, cap,
               STATE_NOTE + ' ' + NAMING, fam_labels={'diag': 'control: the two exact reads compared (pt120 vs WL119B pt)'})


def fig3(D, O):
    title = ('Glass sphere, three gated regions: class-2 read error along the external-field resolution ladder (exact, 25 / 12.5 / '
             '6.25 / 3.125 cm room cells) with direct and dielectric-direct diagnostics (bars, ±2 SE)')
    cap = ('Exact optical correspondence with the external field evaluated exactly (ocq_x) or averaged over room cells of 25 / 12.5 / '
           '6.25 / 3.125 cm (ocq_S1 / S2 / S4 / S8), and two diagnostic decompositions that restore the direct (ocq_Sd) or the direct and '
           'dielectric-direct (ocq_Sdd) parts at the exact point, scored against the exact read pt120. ' + STATE_NOTE + LADDER_NOTE)
    gated_bars(D, O, 'external_field_resolution_ladder_class2_error_with_direct_and_dielectric_direct_diagnostics_bars.png', LADDER,
               title, cap, STATE_NOTE + LADDER_NOTE,
               fam_labels={'diag': 'diagnostic decomposition (Sd: direct exact; Sdd: direct + dielectric-direct exact)'})


# ------------------------------------------------------------------------------------------------ figure 2
def place_labels(ax, pts, size=FS - 1.5):
    """Greedy collision-avoiding point labels: pts = [(x, y, text)] in data coordinates."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    marks = []
    for x, y, _ in pts:
        px, py = ax.transData.transform((x, y))
        marks.append(Bbox.from_bounds(px - 5, py - 5, 10, 10))
    axbb = ax.get_window_extent(r)
    placed = []
    offs = [(6, 4, 'left', 'bottom'), (6, -4, 'left', 'top'), (-6, 4, 'right', 'bottom'), (-6, -4, 'right', 'top'),
            (0, 8, 'center', 'bottom'), (0, -8, 'center', 'top'), (10, 13, 'left', 'bottom'), (10, -13, 'left', 'top'),
            (-10, 13, 'right', 'bottom'), (-10, -13, 'right', 'top'), (0, 20, 'center', 'bottom'), (0, -20, 'center', 'top')]
    for x, y, s in pts:
        chosen = None
        for dx, dy, ha, va in offs:
            t = ax.annotate(s, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=size, color=INK2, zorder=6)
            bb = t.get_window_extent(r)
            ok = (bb.x0 >= axbb.x0 - 2 and bb.x1 <= axbb.x1 + 40 and bb.y0 >= axbb.y0 and bb.y1 <= axbb.y1 + 2
                  and not any(bb.overlaps(o) for o in placed + marks))
            if ok:
                chosen = bb
                break
            t.remove()
        if chosen is None:
            t = ax.annotate(s, (x, y), xytext=offs[0][:2], textcoords='offset points', ha='left', va='bottom', fontsize=size,
                            color=INK2, zorder=6)
            chosen = t.get_window_extent(r)
        placed.append(chosen)


def fig2(D, O):
    v, roi = 'S_VCS', 'floor_caustic'
    rs = D.rowset(v, roi)
    if not rs:
        raise Missing('no rows for S_VCS:floor_caustic')
    S = D.storage
    if not S:
        raise Missing('no storage table')
    def sph_maps(prefix, inter=False):       # listed sphere maps first, then any other sphere map with a row here
        listed = INTER_SPH if inter else [a for a in MAPS_SPH if a.startswith(prefix)]
        more = sorted(a for a in rs if a.startswith(prefix) and bool(RE_INTER.match(a)) == inter and 'L72' not in a and a not in listed)
        return listed + more
    m1, m0, inter = sph_maps('m1_'), sph_maps('m0_'), sph_maps('m', inter=True)
    col_m = FAM['map'][1]
    series = [('glass radiance tables (G), connected in storage order', G_SPH, 'o', True, FAM['G'][1], True),
              ('first-order maps, exact external field', m1, 's', True, col_m, True),
              ('zeroth-order maps, exact external field', m0, 's', True, col_m, False),
              ('exact correspondence + room cells (extra room-table bytes)', ROOM_ARMS, '^', True, FAM['practical'][1], True),
              ('first-order map + room cells', inter, 'P', False, col_m, True)]
    pts = []
    for (lab, arms, mk, line, col, fill) in series:
        ps = []
        for a in arms:
            rw = D.row(v, roi, a)
            b = num(S.get(a))
            if rw is None or b is None:
                continue
            e, se = num(rw.get('eps')), num(rw.get('se'))
            if e is None:
                continue
            ps.append((b, e, se or 0.0, a))
        if ps:
            pts.append((lab, sorted(ps), mk, line, col, fill))
    if not pts:
        raise Missing('no arm with both a floor-caustic row and a storage entry')
    allb = [p[0] for s in pts for p in s[1]]
    pos = [b for b in allb if b > 0]
    lo_dec = math.floor(math.log10(min(pos))) if pos else 3
    hi_dec = math.ceil(math.log10(max(pos))) if pos else 4
    xz = 10.0 ** (lo_dec - 1)                       # where zero extra bytes are drawn (left of an axis break)
    X = lambda b: b if b > 0 else xz
    top = robust_top([p[1] + 2 * p[2] for s in pts for p in s[1]])
    leg = [(Line2D([0], [0], color=col, lw=1.6 if line else 0, marker=mk, markersize=7, markerfacecolor=col if fill else 'white',
                   markeredgecolor=col, markeredgewidth=1.4), lab) for (lab, _, mk, line, col, fill) in pts]
    leg += [(Line2D([0], [0], color=INK, lw=1.0, ls=(0, (4, 3))), 'tolerance 0.05'),
            (Line2D([0], [0], color=INK2, lw=0, marker='|', markersize=10, markeredgewidth=1.0), '±2 SE (vertical whiskers)')]
    title = ('Glass sphere, floor-caustic zoom: class-2 read error on the floor caustic vs persistent storage, glass radiance tables vs '
             'correspondence maps and room-cell refinement (lines and points, ±2 SE)')
    notes = ('Storage: unique stored values x 4 bytes (G: cells x 64 bins x k sub-bins x RGB; maps: their arrays; room cells: the extra '
             'isotropic values beyond the existing 25 cm room tables, so ocq_S1 adds 0 bytes and is drawn left of the axis break). '
             'ocq_x (exact traversal with the exact external field) stores no table and is not drawn. ' + NAMING)
    P = Page(title, D.banner, 1, 1, 9.6, 4.6, [0.75], legend=leg, notes=notes, ptitle_lines=1, ncol=2)
    ax = P.axes[0][0]
    ax.set_xscale('log')
    lp = []
    for (lab, ps, mk, line, col, fill) in pts:
        xs = [X(b) for b, _, _, _ in ps]
        ys = [min(e, top / 1.06) for _, e, _, _ in ps]
        if line and len(ps) > 1:
            ax.plot(xs, ys, color=col, lw=1.1, alpha=0.8, zorder=2)
        for (b, e, se, a), x, y in zip(ps, xs, ys):
            cut = e > top / 1.06
            if se > 0 and not cut:
                ax.errorbar(x, e, yerr=2 * se, fmt='none', ecolor=col, elinewidth=0.9, capsize=2.2, zorder=3)
            ax.plot([x], [y], marker='^' if cut else mk, markersize=7.5, color=col, markerfacecolor=col if fill else 'white',
                    markeredgecolor=col, markeredgewidth=1.4, zorder=4, clip_on=False)
            short = re.sub(r'^(SA_|m[01]_)', '', a)
            if a.startswith('ocq_S'):
                short = f'S{a[5:]} ({ROOM_CM.get(int(a[5:]), "?")} cm)'
            lp.append((x, y, short + (f' {fmt_v(e)} (cut)' if cut else '')))
    ax.set_ylim(0, top)
    ax.set_xlim(xz / 2.2, 10.0 ** hi_dec * 1.8)
    ticks = [10.0 ** k for k in range(lo_dec, hi_dec + 1)]
    ax.set_xticks([xz] + ticks)
    ax.set_xticklabels(['0 B'] + [fmt_bytes(t) for t in ticks])
    ax.minorticks_off()
    ax.tick_params(axis='x', which='both', length=3, color=AXIS)
    xb = math.sqrt(xz * 10.0 ** lo_dec)
    ax.text(xb, 0, '//', transform=blended_transform_factory(ax.transData, ax.transAxes), ha='center', va='center', fontsize=FS,
            color=INK2, bbox=dict(facecolor='white', edgecolor='none', pad=0.5), zorder=7, clip_on=False)
    ax.axvline(xb, color=GRID, lw=0.8, zorder=0)
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    if TOL <= top:
        ax.axhline(TOL, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel('persistent storage of the arm (bytes, log scale)', color=INK2)
    ax.set_ylabel('class-2 read error ε on the floor caustic', color=INK2)
    ax.set_title(where(v, roi), loc='left')
    place_labels(ax, lp)
    cap = ('Floor caustic of the glass sphere (floor-caustic zoom view): ε of each arm against its exact read vs the bytes it '
           'stores. ' + notes + ' ' + STATE_NOTE)
    ins = [D.rows_file] + ([D.storage_file] if D.storage_file else [])
    O.save(P.fig, 'floor_caustic_class2_error_vs_storage_bytes_glass_tables_vs_correspondence_maps_lines.png', title,
           with_banner(D, cap), ins)


# ------------------------------------------------------------------------------------------------ figures 4, 5, 6
RENDER_VIEWS = [  # view, scene words, the ROI that ranks the arms, object
    ('S_VCS', 'glass_sphere_floor_caustic_zoom', 'floor_caustic', 'sph'),
    ('S_VCC', 'glass_sphere_ceiling_zoom', 'ceiling', 'sph'),
    ('S_V0', 'glass_sphere_room_view', 'receiver_minus_caustic', 'sph'),
    ('LZ_VCL', 'glass_lens_focal_floor_view', 'annulus', 'lens')]
C1_VIEWS = ['LZ_VTL', 'LZ_P_VTL']
C1_ARMS = ['c1_S1', 'c1_S4', 'c1_S8', 'c1_Ddd1', 'c1_Ddd4', 'c1_Ddd8']


def pick_arms(D, view, roi, obj):
    """Render / residual arms of a view: [(role, arm, why)] for the best G, ocq_S1, ocq_S4 and the best first-order map."""
    names = D.names(view)
    gl = [a for a in (G_SPH if obj == 'sph' else G_LENS) if a in names]
    g = best_arm(D, view, roi, gl)
    gwhy = f'lowest ε on {roi_short(roi)}'
    if g is None:
        d = 'SA_coarse_m1' if obj == 'sph' else 'SA_L72_m1'
        g = d if d in names else (gl[0] if gl else None)
        gwhy = 'default (no rows)'
    ml = [a for a in names if a.startswith('m1_') and not RE_INTER.match(a)]
    order = MAPS_SPH if obj == 'sph' else MAPS_LENS
    ml = [a for a in order if a in ml] + [a for a in ml if a not in order]
    mp = best_arm(D, view, roi, ml)
    mwhy = f'lowest ε on {roi_short(roi)}'
    if mp is None:
        mp = ml[0] if ml else None
        mwhy = 'default (no rows)'
    out = [('G', g, gwhy), ('S1', 'ocq_S1', ''), ('S4', 'ocq_S4', ''), ('map', mp, mwhy)]
    return [(r, a, w) for r, a, w in out if a and a in names]


def tonemap(rgb, exposure):
    return np.clip(np.nan_to_num(rgb * exposure, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) ** (1.0 / 2.2)


def exposure_of(Q):
    p = float(np.percentile(np.nan_to_num(Q, nan=0.0).mean(-1), 99))
    return 0.85 / p if p > 0 else 1.0


def residual_sets(D):
    """Every residual panel of figures 5 and 6 (computed before any is drawn, for the shared scale M)."""
    sets = {}
    for view, words, roi, obj in RENDER_VIEWS:
        try:
            if not D.cp_files(view):
                continue
            arms = [('x', 'ocq_x', 'Monte Carlo noise reference')] + pick_arms(D, view, roi, obj)
            want = sorted({a for _, a, _ in arms} | {ref_of(a) for _, a, _ in arms})
            im = D.images(view, want)
            panels = []
            for role, a, why in arms:
                h = ref_of(a)
                if a in im and h in im:
                    panels.append((a, h, (im[a] - im[h]).sum(-1), why))
            if panels:
                sets[('c2', view)] = panels
        except Exception:
            log(f'residuals {view}: FAILED\n' + traceback.format_exc(limit=4))
    for view in C1_VIEWS:
        try:
            if not D.cp_files(view):
                continue
            im = D.images(view, C1_ARMS + ['c1_pt1'])
            panels = [(a, 'c1_pt1', (im[a] - im['c1_pt1']).sum(-1), '') for a in C1_ARMS if a in im and 'c1_pt1' in im]
            if panels:
                sets[('c1', view)] = panels
        except Exception:
            log(f'residuals {view}: FAILED\n' + traceback.format_exc(limit=4))
    vals = [float(np.abs(R[np.isfinite(R)]).max()) for ps in sets.values() for _, _, R, _ in ps if np.isfinite(R).any()]
    M = max(vals) if vals else None
    return sets, (M if M and M > 0 else None)


def show_img(ax, img, title):
    ax.imshow(img, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc='left', fontsize=FS)


def show_res(ax, R, M, title):
    d = np.sign(R) * np.sqrt(np.abs(np.nan_to_num(R)) / M)
    im = ax.imshow(d, cmap=DIV, vmin=-1, vmax=1, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc='left', fontsize=FS)
    return im


def res_colorbar(P, im, M, ax_top, ax_bot=None):
    """Colorbar right of ax_top (spanning down to ax_bot), ticks at real residual values on the sqrt display scale."""
    x, y, w, h = P.ax_inches(ax_top)
    if ax_bot is not None:
        _, yb, _, _ = P.ax_inches(ax_bot)
        h, y = y + h - yb, yb
    cax = P.fig.add_axes([(x + w + 0.18) / P.W, y / P.H, 0.16 / P.W, h / P.H])
    cb = P.fig.colorbar(im, cax=cax)
    fr = [1.0, 1 / 4, 1 / 16, 1 / 64]
    pos = [-math.sqrt(f) for f in fr] + [0.0] + [math.sqrt(f) for f in reversed(fr)]
    vals = [-f * M for f in fr] + [0.0] + [f * M for f in reversed(fr)]
    cb.set_ticks(pos)
    cb.set_ticklabels([fmt_signed(v) for v in vals])
    cb.ax.tick_params(labelsize=FS - 1, length=2, color=AXIS)
    cb.outline.set_visible(False)
    cb.set_label('signed residual R (W sr$^{-1}$ m$^{-2}$, RGB summed)\nred: arm brighter than the exact read\n'
                 'colour scale sign(R) $\\sqrt{|R|/M}$', fontsize=FS - 1, color=INK2)
    return cb


RES_NOTE = ('Residual R = (arm image - exact-read image) summed over the two lobe slots and RGB, mean of the camera seeds; glass-table '
            'arms (SA_*) against the WL119B exact read pt, every other arm against this batch\'s exact read pt120 (common camera '
            'launches). Colour = sign(R) sqrt(|R| / M) on ONE absolute scale M shared by every residual map of this batch (the '
            'largest |R| over all of them); colorbar ticks at real values.')


def fig4(D, O, view, words, roi, obj):
    arms = pick_arms(D, view, roi, obj)
    im = D.images(view, ['_Q', '_Q_c2'] + [a for _, a, _ in arms])
    if '_Q' not in im or '_Q_c2' not in im:
        raise Missing(f'no camera buckets in P/cp_{view}')
    Q = im['_Q']
    ex = exposure_of(Q)
    pw = 3.0
    panels = [(Q, 'camera estimator Q\n(complete transport)')]
    for role, a, why in arms:
        if a not in im:
            continue
        comp = Q - im['_Q_c2'] + im[a]
        panels.append((comp, f'Q, class-2 reads from\n{arm_phrase(a)}' + (f'\n({why})' if why else '')))
    panels = [(img, wrap_title(t, pw - 0.05)) for img, t in panels]
    n = len(panels)
    title = (f'{VIEW_TXT.get(view, view).capitalize()}: complete-transport render, camera estimator vs class-2 reads replaced by '
             f'glass table / optical correspondence / compressed map (images, matched exposure)')
    notes = (f'Panel 1: the camera estimator Q (all transport, mean of {D.nseed.get(view, "?")} camera seed(s)). Other panels: Q with '
             f'its R1 HIGH class-2 bucket replaced by the arm\'s class-2 read sums (Q - Q_class2 + arm). One exposure for every panel: '
             f'the 99th percentile of Q\'s luminance (RGB mean) maps to 0.85 (x {ex:.3g}); display clip(exposure x RGB, 0, 1)^(1/2.2).')
    P = Page(title, D.banner, n, 1, pw, pw, [0.2] + [0.12] * (n - 1), right=0.2, ptitle_lines=max(nlines(t) for _, t in panels),
             xlabel=False, notes=notes)
    for j, (img, t) in enumerate(panels):
        show_img(P.axes[0][j], tonemap(img, ex), t)
    cap = (f'{where(view, roi)}. ' + notes + ' Arms: the glass table and first-order map with the lowest class-2 error on this '
           f'view\'s ranking region ({ROI_TXT.get(roi, roi)}), and the exact correspondence with 25 cm (ocq_S1) and 6.25 cm (ocq_S4) '
           f'room cells. ' + NAMING)
    O.save(P.fig, f'{words}_complete_transport_render_reference_vs_glass_table_vs_correspondence_matched_exposure.png', title,
           with_banner(D, cap), D.cp_inputs(view) + ([D.rows_file] if D.rows_file else []))


def fig5(D, O, view, words, roi, panels, M):
    n = len(panels)
    pw = 3.0
    title = (f'{VIEW_TXT.get(view, view).capitalize()}: class-2 read residual vs the exact read, per arm (signed maps, shared '
             f'absolute scale)')
    tt = []
    for a, h, R, why in panels:
        hn = 'WL119B exact read pt' if h == 'pt' else 'exact read pt120'
        tt.append(wrap_title(f'{arm_phrase(a)}\nminus {hn}' + (f'\n({why})' if why else ''), pw - 0.05))
    P = Page(title, D.banner, n, 1, pw, pw, [0.2] + [0.12] * (n - 1), right=1.5, ptitle_lines=max(nlines(t) for t in tt), xlabel=False,
             notes=RES_NOTE + f' M = {M:.4g}.')
    im = None
    for j, ((a, h, R, why), t) in enumerate(zip(panels, tt)):
        im = show_res(P.axes[0][j], R, M, t)
    res_colorbar(P, im, M, P.axes[0][n - 1])
    cap = f'{where(view, roi)}. ' + RES_NOTE + f' M = {M:.4g}. First panel: exact correspondence minus pt120 (Monte Carlo noise only). '
    O.save(P.fig, f'{words}_class2_residual_vs_exact_read_shared_absolute_scale_maps.png', title, with_banner(D, cap + NAMING),
           D.cp_inputs(view) + ([D.rows_file] if D.rows_file else []), scale_M=M)


def fig6(D, O, sets, M):
    views = [v for v in C1_VIEWS if ('c1', v) in sets]
    if not views:
        raise Missing('no class-1 diagnostic residuals (LZ_VTL / LZ_P_VTL)')
    levels = sorted({int(re.search(r'(\d+)$', a).group(1)) for v in views for a, *_ in sets[('c1', v)]})
    ncol = 1 + len(levels)
    title = ('Glass lens, through-lens views: class-1 receiver tables vs dielectric-direct diagnostic, residual vs the exact receiver '
             'gather (render and signed maps, shared absolute scale)')
    lv = ', '.join(f'{ROOM_CM.get(l, "?")} cm (l = {l})' for l in levels)
    notes = ('Class-1 reads: the camera path\'s second vertex lies on a room receiver seen through the lens. Upper row of each view: '
             f'c1_S<l>, the receiver\'s gather averaged over room cells of {lv}; lower row: c1_Ddd<l>, the same cells but the '
             'dielectric-direct part evaluated at the exact point (diagnostic). Residuals against the exact-point gather c1_pt1. Left: '
             'camera estimator Q at matched exposure (99th percentile of the luminance -> 0.85). ' + RES_NOTE + f' M = {M:.4g}.')
    pw = 2.55
    tt = {a: wrap_title(f'{arm_phrase(a)}\nminus the exact gather c1_pt1', pw - 0.05) for v in views for a, *_ in sets[('c1', v)]}
    tq = {v: wrap_title(f'{VIEW_TXT.get(v, v)}: camera estimator Q', pw - 0.05) for v in views}
    pl = max([nlines(t) for t in tt.values()] + [nlines(t) for t in tq.values()])
    P = Page(title, D.banner, ncol, 2 * len(views), pw, pw, [0.2] + [0.12] * (ncol - 1), right=1.5, ptitle_lines=pl, xlabel=False,
             hgap=0.2 + pl * line_h(FS), notes=notes)
    im = None
    for i, v in enumerate(views):
        pan = {a: R for a, _, R, _ in sets[('c1', v)]}
        rs, rd = 2 * i, 2 * i + 1
        Q = D.images(v, ['_Q']).get('_Q')
        if Q is not None:
            show_img(P.axes[rs][0], tonemap(Q, exposure_of(Q)), tq[v])
        else:
            P.axes[rs][0].axis('off')
        ax = P.axes[rd][0]
        ax.axis('off')
        ax.text(0.0, 0.95, wrap_title(f'{VIEW_TXT.get(v, v)}:', pw - 0.1) + '\n\nupper row: receiver tables,\nc1_S<l> minus c1_pt1\n\n'
                'lower row: same cells, dielectric-\ndirect part at the exact point,\nc1_Ddd<l> minus c1_pt1', transform=ax.transAxes,
                ha='left', va='top', fontsize=FS, color=INK2)
        for j, l in enumerate(levels):
            for r, a in ((rs, f'c1_S{l}'), (rd, f'c1_Ddd{l}')):
                ax = P.axes[r][j + 1]
                if a in pan:
                    im = show_res(ax, pan[a], M, tt[a])
                else:
                    ax.axis('off')
                    ax.text(0.5, 0.5, f'{a}: not run on this view', transform=ax.transAxes, ha='center', va='center', color=INK2,
                            style='italic', fontsize=FS - 0.5)
    res_colorbar(P, im, M, P.axes[0][ncol - 1], P.axes[-1][ncol - 1])
    ins = [p for v in views for p in D.cp_inputs(v)]
    O.save(P.fig, 'glass_lens_through_lens_view_class1_receiver_tables_vs_dielectric_direct_diagnostic_residual_maps.png', title,
           with_banner(D, notes), ins, scale_M=M)


# ------------------------------------------------------------------------------------------------ figure 7
E1_ARMS = [('Cpush_D', 'Cpush_D: light-side push, deployable budget (decides)'),
           ('Cpush_1r', 'Cpush 2^22 pairs, one realisation'),
           ('Cpush', 'Cpush 2^22 pairs, bias only (two pushes)'),
           ('C8', 'C8: receiver gather through the exact correspondence'),
           ('F1_8', 'F1_8: oracle binned glass sender, ECRO state rays'),
           ('F1_dense', 'F1_dense: oracle binned glass sender, dense rays'),
           ('X8', 'X8: cell-uniform chain predictor (sphere only)'),
           ('EXC8', 'EXC8: WL119A EXC predictor (sphere only)'),
           ('opq8', 'opq8: control, opaque room senders (direct)')]


def e1_metrics(D, obj):
    j = jload(D.root / 'C' / f'e1_{obj}.json')
    if j and isinstance(j.get('metrics'), dict):
        out = {}
        for k, v in j['metrics'].items():
            if isinstance(v, dict):
                ci = v.get('ci95') or [None, None]
                out[k] = (num(v.get('value')), num(ci[0]), num(ci[1]))
            else:
                out[k] = (num(v), None, None)
        return out, f'C/e1_{obj}.json'
    e = ((D.analysis or {}).get('e1') or {}).get(obj)
    if isinstance(e, dict):
        return {k: (num(v), None, None) for k, v in e.items()}, 'analysis.json'
    return None, None


def fig7(D, O):
    objs = []
    for obj, nm in (('sph', 'glass sphere'), ('lens', 'glass lens')):
        m, src = e1_metrics(D, obj)
        objs.append((obj, nm, m, src))
    if not any(m for _, _, m, _ in objs):
        raise Missing('no E1 metrics (C/e1_sph.json, C/e1_lens.json, analysis.json e1)')
    levels = [('bin', 'per room patch x incident ECRO bin'), ('patch', 'per room patch (bins summed)')]
    ys = list(range(len(E1_ARMS)))
    labels = [l for _, l in E1_ARMS]
    tops = {}
    for lev, _ in levels:
        vals = []
        for _, _, m, _ in objs:
            for a, _ in E1_ARMS:
                if m and f'{a}|room|{lev}' in m:
                    v, lo, hi = m[f'{a}|room|{lev}']
                    vals.append(hi if hi is not None else v)
                for nk in ('dense_noise', 'dense_AB_noise'):
                    if m and f'{nk}|room|{lev}' in m:
                        vals.append(m[f'{nk}|room|{lev}'][0])
        tops[lev] = robust_top(vals, floor=0.1)
    fl = {'exact': 'optical correspondence (input through the correspondence)', 'G': 'binned glass sender / table predictor',
          'diag': 'control (no dielectric transport)'}
    leg = fam_legend(['exact', 'G', 'diag'], fl)
    leg += [(Line2D([0], [0], color=INK, lw=0.9, marker='|', markersize=7), '95 % CI (bootstrap over held-out lights)'),
            (Line2D([0], [0], color=INK2, lw=1.2, ls=(0, (1, 1.5))), 'dense reference: set A vs set B difference')]
    title = ('First-event dielectric field at the room patches (input interface E1): error of each input arm, glass sphere vs glass '
             'lens (bars, 95 % CI)')
    notes = ('E1: for each held-out light, the incident field at every room patch that has passed through the dielectric once (light -> '
             'one dielectric excursion -> patch), as patch-averaged irradiance per incident ECRO bin. Error: relative RMS (reference side '
             'debiased) against '
             'the dense receiver-side gather (two independent ray sets A / B), pooled over the held-out lights; region: all room patches. '
             'Cpush_D is the correspondence-native light-side push at the declared deployable budget (2^18 light-object pairs per light), '
             'scored as one realisation (its sampling noise counted), like the C8 / opq8 gathers on the ECRO state rays; Cpush at 2^22 '
             'pairs is shown as one realisation and bias only (two independent pushes). The dotted line marks the relative RMS difference '
             'between the two dense reference sets.')
    lw = text_w('\n'.join(labels), FS - 0.5, 'bold') + 0.3
    P = Page(title, D.banner, 2, 2, 4.1, len(E1_ARMS) * ROW_H + 0.3, [lw, 0.35], legend=leg, notes=notes, ptitle_lines=2, hgap=0.85,
             ncol=2)
    srcs = []
    for c, (obj, nm, m, src) in enumerate(objs):
        if src:
            srcs.append(src)
        for r, (lev, ldesc) in enumerate(levels):
            ax = P.axes[r][c]
            items = []
            for (a, _), y in zip(E1_ARMS, ys):
                k = f'{a}|room|{lev}'
                if not m:
                    continue
                if k not in m or m[k][0] is None:
                    note = 'not measured for the lens' if (obj == 'lens' and a in ('X8', 'EXC8')) else 'not available'
                    items.append({'y': y, 'v': None, 'note': note})
                    continue
                v, lo, hi = m[k]
                items.append({'y': y, 'v': v, 'lo': lo, 'hi': hi, 'pm': None if hi is None else hi - v, 'state': None,
                              'color': color(a), 'arm': a})
            draw_bars(ax, items, tops[lev], tol=False, xlabel='relative RMS error of E1' if r == 1 else '',
                      bold_values=('Cpush_D',))
            set_rows(ax, ys, labels, show=(c == 0), bold=(labels[0],))
            for nk in ('dense_noise', 'dense_AB_noise'):
                if m and f'{nk}|room|{lev}' in m and m[f'{nk}|room|{lev}'][0] is not None:
                    xn = m[f'{nk}|room|{lev}'][0]
                    if xn <= tops[lev]:
                        ax.axvline(xn, color=INK2, lw=1.2, ls=(0, (1, 1.5)), zorder=5)
                    break
            ax.set_title(f'{nm}: all room patches\n{ldesc}', loc='left')
            if not m:
                ax.text(0.5, 0.5, 'E1 not measured', transform=ax.transAxes, ha='center', va='center', color=INK2, style='italic')
    O.save(P.fig, 'input_interface_first_event_dielectric_field_error_by_arm_sphere_and_lens_bars.png', title,
           with_banner(D, notes), srcs)


# ------------------------------------------------------------------------------------------------ figure 8
def fig8(D, O):
    B = (D.bench or {}).get('views') if isinstance(D.bench, dict) else None
    if not B:
        raise Missing('no bench timings (analysis.json bench / E/bench.json)')
    views = [v for v in ('S_V0', 'LZ_VCL') if v in B]
    if not views:
        raise Missing('bench has neither S_V0 nor LZ_VCL')
    rows_t, rows_s = {}, {}
    for v in views:
        V = B[v]
        sph = v.startswith('S')
        lays = [l[2:] for l in (G_SPH if sph else G_LENS)]
        t = []
        for l in lays + sorted(k[2:-3] for k in V if re.fullmatch(r'G_.+_ms', k) and k[2:-3] not in lays):
            if num(V.get(f'G_{l}_ms')) is not None:
                t.append((f'glass table lookup, {l}', V[f'G_{l}_ms'], 'G'))
        if num(V.get('OCQ_x_room1_ms')) is not None:
            t.append(('correspondence, exact traversal, 1 sampled branch', V['OCQ_x_room1_ms'], 'exact'))
        if num(V.get('OCQ_x_all_room1_ms')) is not None:
            t.append(('correspondence, exact traversal, all branches', V['OCQ_x_all_room1_ms'], 'exact'))
        for k in sorted(k for k in V if re.fullmatch(r'OCQ_m1_.+_ms', k)):
            if num(V.get(k)) is not None:
                t.append((f'first-order map {k[7:-3]}, 1 sampled branch', V[k], 'map'))
        rows_t[v] = t
        s = []
        gl = G_SPH if sph else G_LENS
        ml = MAPS_SPH if sph else MAPS_LENS
        for a in gl:
            b = num(D.storage.get(a)) if D.storage else None
            b = b if b is not None else num(V.get(f'G_{a[3:]}_table_bytes'))
            if b is not None:
                s.append((f'glass table {a[3:]}', b, 'G'))
        for a in ml + sorted(k for k in D.storage if re.match(r'm[01]_', k) and not RE_INTER.match(k) and (('L72' in k) != sph)
                             and k not in ml):
            b = num(D.storage.get(a)) if D.storage else None
            if b is None and a.startswith('m1_'):
                b = num(V.get(f'map_{a}_bytes'))
            if b is not None:
                s.append((f'{"first" if a.startswith("m1") else "zeroth"}-order map {a[3:]}', b, 'map'))
        for l in (2, 4, 8):
            b = num(D.storage.get(f'ocq_S{l}')) if D.storage else None
            if b is not None and b > 0:
                s.append((f'room cells {ROOM_CM[l]} cm (extra over 25 cm)', b, 'practical'))
        rows_s[v] = s
    if not any(rows_t.values()) and not any(rows_s.values()):
        raise Missing('bench views carry no timings / bytes')
    nt = max(1, max(len(rows_t[v]) for v in views))
    ns = max(1, max(len(rows_s[v]) for v in views))
    lefts = []
    for c, v in enumerate(views):
        w = text_w('\n'.join(l for l, _, _ in rows_t[v] + rows_s[v]) or 'x', FS - 0.5) + 0.3
        lefts.append(w if c == 0 else w + 0.35)
    leg = fam_legend([f for f in ('G', 'exact', 'map', 'practical') if any(r[2] == f for v in views for r in rows_t[v] + rows_s[v])])
    title = ('Cost per class-2 read: GPU time per 2^20 reads and persistent storage, glass radiance tables vs optical correspondence '
             'and compressed maps (bars)')
    notes = ('Time: median of 7 timed repetitions after warm-up, 2^20 recorded class-2 read states, Dr.Jit evaluation and sync inside '
             'the timed region: wall time including host-side tracing and kernel-launch overhead (not isolated kernel time), bench stage '
             '(GPU exclusivity recorded in E/bench.json). Glass table: layout lookup + RGB gather. Correspondence: exact branch enumeration '
             '(internal re-intersections), one sampled branch (or every branch with tau > 1e-4), its external ray and a 25 cm room-table '
             'gather. First-order map: map query + exact external reflection + one sampled branch + external ray + room gather. '
             'Storage: unique stored values x 4 bytes; refined room cells in the ECRO slot form (64 bins x RGB per extra sub-cell); the '
             '25 cm room tables themselves are shared by every arm and not counted.'
             + (f' Device: {D.bench.get("device")}.' if D.bench.get('device') else ''))
    P = Page(title, D.banner, len(views), 2, 3.6, [nt * ROW_H + 0.25, ns * ROW_H + 0.25], lefts, legend=leg, notes=notes, hgap=0.95)
    ttop = max([x for v in views for _, x, _ in rows_t[v]] or [1.0]) * 1.06
    sb = [x for v in views for _, x, _ in rows_s[v] if x > 0]
    lo = 10.0 ** math.floor(math.log10(min(sb))) if sb else 1e3
    hi = 10.0 ** math.ceil(math.log10(max(sb)) + 0.35) if sb else 1e6
    for c, v in enumerate(views):
        V = B[v]
        ax = P.axes[0][c]
        t = rows_t[v]
        if t:
            ys = list(range(len(t)))
            items = [{'y': y, 'v': x, 'state': None, 'color': FAM[f][1]} for y, (_, x, f) in zip(ys, t)]
            draw_bars(ax, items, ttop, tol=False, xlabel='ms per 2^20 class-2 reads (median)')
            set_rows(ax, ys, [l for l, _, _ in t], span=nt - 1)
        else:
            ax.axis('off')
        ax.set_title(f'{VIEW_TXT.get(v, v)}: GPU time per read\n'
                     f'({num(V.get("class2_reads_per_camera_sample")) or 0:.3g} class-2 reads per camera sample)', loc='left')
        ax = P.axes[1][c]
        s = rows_s[v]
        if s:
            ys = list(range(len(s)))
            ax.set_xscale('log')
            for y, (_, x, f) in zip(ys, s):
                ax.barh(y, x - lo, left=lo, height=BAR_H, color=FAM[f][1], linewidth=0, zorder=2)
                ax.text(x * 1.12, y, fmt_bytes(x), ha='left', va='center', fontsize=FS - 1.5, color=INK2, zorder=5)
            ax.set_xlim(lo, hi)
            ticks = [10.0 ** k for k in range(int(round(math.log10(lo))), int(round(math.log10(hi))) + 1)]
            ax.set_xticks(ticks)
            ax.set_xticklabels([fmt_bytes(x) for x in ticks])
            ax.minorticks_off()
            ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis='y', length=0, pad=4)
            ax.tick_params(axis='x', length=3, color=AXIS)
            set_rows(ax, ys, [l for l, _, _ in s], span=ns - 1)
            ax.set_xlabel('persistent bytes (log scale)', color=INK2, fontsize=FS - 0.5)
        else:
            ax.axis('off')
        ax.set_title(f'{VIEW_TXT.get(v, v).split(",")[0]}: persistent storage\n(tables and maps of this object)', loc='left')
    ins = [D.bench_file] + ([D.storage_file] if D.storage_file else [])
    O.save(P.fig, 'cost_per_class2_read_time_and_persistent_storage_glass_tables_vs_correspondence_bars.png', title,
           with_banner(D, notes), ins)


# ------------------------------------------------------------------------------------------------ figures 9 and 10
def group_panel(D, ax, groups, top, width_in, heads_txt, span):
    """Horizontal bars grouped by (view, ROI): a bold header row per group (fitted to the panel width), then one row per arm; a group
    whose view has no rows keeps its full height with one note."""
    ys, labels, items, heads = [], [], [], []
    y = 0.0
    for gi, (v, r, arms) in enumerate(groups):
        if gi:
            y += 0.35
        heads.append((y, heads_txt[gi]))
        ys.append(y)
        labels.append('')
        y0 = y + 1.0
        if not D.rowset(v, r):
            items.append({'y': y0, 'v': None, 'note': 'no rows (view not run)'})
        else:
            for k, a in enumerate(arms):
                it = bar_item(D.row(v, r, a), y0 + k, a)
                it['arm'] = a
                items.append(it)
                ys.append(y0 + k)
                labels.append(a)
        y = y0 + max(1, len(arms))
    draw_bars(ax, items, top)
    set_rows(ax, ys, labels, span=span)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yh, txt in heads:
        s, size = fit_text(txt, width_in - 0.08, FS - 0.5)
        ax.text(0.004, yh, s, transform=tr, ha='left', va='center', fontsize=size, weight='bold', color=INK, zorder=7,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6))


def group_vals(D, groups):
    out = []
    for v, r, arms in groups:
        for a in arms:
            it = bar_item(D.row(v, r, a), 0, a)
            if it['v'] is not None:
                out.append(it['hi'] if it.get('hi') is not None else it['v'])
    return out


def group_rows(groups):
    """Row extent of a grouped panel (first row to last row, in row units), as laid out by group_panel."""
    return sum(1 + max(1, len(arms)) for _, _, arms in groups) + 0.35 * (len(groups) - 1) - 1


def fig9(D, O):
    sph = [('S_V0_l128', 'receiver_minus_caustic'), ('S_V0_l129', 'receiver_minus_caustic'), ('S_ZC_l128', 'floor_caustic'),
           ('S_ZC_l129', 'floor_caustic'), ('S_moved_V0', 'receiver_minus_caustic')]
    lr = [k.split(':', 1)[1] for k in (((D.analysis or {}).get('lens_why') or {}).get('lens_rois') or []) if k.startswith('LZ_VCL:')]
    lens = [(v, r) for v in ('LZ_VCL', 'LZ_moved_VCL', 'LZ_rot_VCL') for r in (lr or ['focal', 'annulus'])]
    lens += [('LZ_V0', 'receiver'), ('LZ_P_V0', 'receiver')]
    if not any(D.rowset(v, r) for v, r in sph + lens):
        raise Missing('no rows for the held-out-light / rigid-edit views')
    # ocq_S8 (3.125 cm room cells) only where the run has it
    arm_a = [a for a in ['ocq_S1', 'ocq_S4', 'ocq_S8', 'm1_coarse_m4', 'm1_spr_m4']
             if a != 'ocq_S8' or any(D.row(v, r, a) for v, r in sph)]
    arm_b = [a for a in ['m1_L72_m4', 'm1_L72x4_m4', 'ocq_S1', 'ocq_S8'] if a != 'ocq_S8' or any(D.row(v, r, a) for v, r in lens)]
    # reuse control: the same maps rebuilt in the translated scene (only where the run has them)
    arm_a += [a for a in ['rb_m1_coarse_m4', 'rb_m1_spr_m4'] if any(D.row(v, r, a) for v, r in sph)]
    arm_b += [a for a in ['rb_m1_L72_m4', 'rb_m1_L72x4_m4'] if any(D.row(v, r, a) for v, r in lens)]
    ga = [(v, r, arm_a) for v, r in sph]
    gb = [(v, r, arm_b) for v, r in lens]
    top = robust_top(group_vals(D, ga + gb))
    la = text_w('\n'.join(arm_a), FS - 0.5) + 0.3
    lb = text_w('\n'.join(arm_b), FS - 0.5) + 0.3
    span = max(group_rows(ga), group_rows(gb))
    pw = 4.8
    leg = fam_legend(['practical', 'map']) + state_legend()
    title = ('Reuse under held-out lights, rigid edits and an external geometry change: class-2 read error of correspondence with room '
             'cells and of canonical-pose maps (bars, ±2 SE)')
    notes = ('Held-out lights 128 / 129: the fixture sphere lit by one held-out light; the maps are the ones built at the canonical pose '
             'and the room cells are read from the room tables of that lighting. Rigid edits: the glass object moved (or the lens rotated '
             'by 25 deg about its centre); every map is the canonical-pose map queried through the rigid transform, never rebuilt. '
             'External geometry: an opaque black annular plate added around the lens (LZ_P), the canonical maps reused unchanged. '
             'rb_<map>: the same map rebuilt in the translated scene (reuse control; H_REUSE compares it with the reused map on the same '
             'reads). '
             'Lens regions: the material lens decision ROIs of the focal floor view (class-2 share of HIGH >= 1 %). ' +
             STATE_NOTE + ' ' + NAMING)
    P = Page(title, D.banner, 2, 1, pw, (span + 1.5) * ROW_H, [la, lb + 0.4], legend=leg, notes=notes, ptitle_lines=1)
    group_panel(D, P.axes[0][0], ga, top, pw, [f'{REUSE_HEAD.get(v, v)}: {roi_short(r)}' for v, r, _ in ga], span)
    P.axes[0][0].set_title('glass sphere', loc='left')
    group_panel(D, P.axes[0][1], gb, top, pw, [f'{REUSE_HEAD.get(v, v)}: {roi_short(r)}' for v, r, _ in gb], span)
    P.axes[0][1].set_title('glass lens', loc='left')
    O.save(P.fig, 'reuse_heldout_lights_and_rigid_edits_class2_error_bars.png', title, with_banner(D, notes),
           [D.rows_file] if D.rows_file else [])


def fig10(D, O):
    keys = [('LZ_VCL', 'focal'), ('LZ_VCL', 'annulus'), ('LZ_VCL', 'floor_near'), ('LZ_V0', 'receiver'), ('L_V0', 'receiver'),
            ('M_V0', 'receiver_minus_caustic'), ('LZ_M_VCL', 'annulus'), ('S105_V0', 'receiver_minus_caustic')]
    groups = []
    for v, r in keys:
        have = set(D.arms_at(v, r))
        g = [a for a in G_SPH + G_LENS if a in have]
        groups.append((v, r, ['ocq_x', 'ocq_S1', 'ocq_S4'] + g))
    if not any(D.rowset(v, r) for v, r, _ in groups):
        raise Missing('no rows for the lens / slab / index-matched / IOR views')
    top = robust_top(group_vals(D, groups))
    arms = sorted({a for _, _, al in groups for a in al})
    lw = text_w('\n'.join(arms), FS - 0.5) + 0.3
    fams = [f for f in ('G', 'exact', 'practical') if any(family(a) == f for a in arms)]
    leg = fam_legend(fams) + state_legend()
    title = ('Glass lens, glass slab, index-matched (IOR 1.0) and IOR 1.05 objects: class-2 read error of exact and room-cell '
             'correspondence vs glass tables (bars, ±2 SE)')
    notes = ('Index-matched objects (IOR 1.0) carry no refraction: their class-2 reads test the null case. The slab has no glass-table '
             'arm. Glass tables are the WL119B layouts probed on each view. ' + STATE_NOTE + ' ' + NAMING)
    span, pw = group_rows(groups), 6.4
    P = Page(title, D.banner, 1, 1, pw, (span + 1.5) * ROW_H, [lw], legend=leg, notes=notes, ptitle_lines=1)
    group_panel(D, P.axes[0][0], groups, top, pw, [f'{VIEW_TXT.get(v, v)}: {roi_short(r)}' for v, r, _ in groups], span)
    P.axes[0][0].set_title('per view and region', loc='left')
    O.save(P.fig, 'lens_slab_index_matched_and_ior_views_class2_error_bars.png', title, with_banner(D, notes),
           [D.rows_file] if D.rows_file else [])


# ------------------------------------------------------------------------------------------------ main
def run(label, fn, *a):
    try:
        fn(*a)
    except Missing as e:
        log(f'{label}: skipped ({e})')
    except Exception:
        log(f'{label}: FAILED\n' + traceback.format_exc(limit=6))
        plt.close('all')


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: python fig120.py ROOT [OUTDIR]')
    root = Path(sys.argv[1]).resolve()
    D = Data(root)
    O = Out(Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'figs')
    log(f'root {root} rows from {D.rows_file} ({len(D.rows)} view:ROI keys) storage {len(D.storage)} bench '
        f'{"yes" if D.bench else "no"} banner {D.banner!r}')
    run('fig 1 gated bars', fig1, D, O)
    run('fig 2 storage', fig2, D, O)
    run('fig 3 ladder', fig3, D, O)
    sets, M = {}, None
    try:
        sets, M = residual_sets(D)
        log(f'residual scale M = {M} over {sum(len(p) for p in sets.values())} panels')
    except Exception:
        log('residual scale: FAILED\n' + traceback.format_exc(limit=6))
    for view, words, roi, obj in RENDER_VIEWS:
        run(f'fig 4 render {view}', fig4, D, O, view, words, roi, obj)
        if ('c2', view) in sets and M:
            run(f'fig 5 residual {view}', fig5, D, O, view, words, roi, sets[('c2', view)], M)
        else:
            log(f'fig 5 residual {view}: skipped (no residual panels)')
    if M:
        run('fig 6 class-1 through-lens', fig6, D, O, sets, M)
    else:
        log('fig 6 class-1 through-lens: skipped (no residual scale)')
    run('fig 7 E1', fig7, D, O)
    run('fig 8 cost', fig8, D, O)
    run('fig 9 reuse', fig9, D, O)
    run('fig 10 lens / slab / IOR', fig10, D, O)
    O.write()
    log(f'done: {len(O.items)} figures in {O.dir}')


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        log('FAILED\n' + traceback.format_exc())
    sys.exit(0)
