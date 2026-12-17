"""WL132 reviewer package (presentation only: no gate or verdict reads it). Reads results/int132, writes evaluation/132:
figures, index.html, index.pdf (Edge headless, one figure per page), metrics.json, manifest.json.

Display rules:
  images      analyze114a.ldr (clip to [0, 1], display gamma), no per-image exposure, the same for both scenes.
  error maps  mean over RGB of |ldr(image) - ldr(reference)| on ONE absolute scale, 0 to 0.25 display units, for the whole package.
usage: python package132.py
"""
import hashlib, html, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
from analyze114a import ldr  # noqa: E402

RUN = REPO / 'results' / 'int132'
EV = RUN / 'primary' / 'eval'
OUT = REPO / 'evaluation' / '132'
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
EMAX, DMAX = 0.25, 0.05
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'font.size': 10, 'font.family': 'Segoe UI', 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': .8, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 140})
FIGS, MET, SRC = [], {}, {}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def J(p):
    p = Path(p); SRC[p.relative_to(REPO).as_posix()] = sha(p)
    return json.loads(p.read_text(encoding='utf-8'))


def Z(p):
    p = Path(p); SRC[p.relative_to(REPO).as_posix()] = sha(p)
    return np.load(p)


def err(a, r):
    return np.abs(ldr(a) - ldr(r)).mean(-1)


def rms(a, r, m=None):
    d = (ldr(a) - ldr(r)) ** 2
    return float(np.sqrt((d if m is None else d[m]).mean()))


def save(fig, name, title, cap):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
    FIGS.append({'file': f'{name}.png', 'title': title, 'caption': cap})


def sheet(name, title, cap, ref, arms, refname='Path-traced reference', mask=None, w=4.6, asp=9 / 16):
    """First column = reference; every arm = image above, error map below."""
    n = len(arms) + 1
    fig, ax = plt.subplots(2, n, figsize=(w * n, 2 * w * asp + .9), constrained_layout=True, squeeze=False)
    ax[0, 0].imshow(ldr(ref), interpolation='nearest'); ax[0, 0].set_title(refname)
    ax[1, 0].axis('off'); im = None
    for i, (k, a) in enumerate(arms.items(), 1):
        ax[0, i].imshow(ldr(a), interpolation='nearest'); ax[0, i].set_title(k)
        im = ax[1, i].imshow(err(a, ref), vmin=0, vmax=EMAX, cmap='magma', interpolation='nearest')
        t = f'RMSE {rms(a, ref):.4f}'
        if mask is not None:
            t += f'   changed region {rms(a, ref, mask):.4f}'
        ax[1, i].set_title(t)
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([]); x.grid(False)
    fig.colorbar(im, ax=ax[1, :].tolist(), shrink=.85, label='absolute error (display units)')
    save(fig, name, title, cap)


# -------------------------------------------------------------------------------------------------------------------- living room
def lr3():
    ref = Z(EV / 'refs' / 'ref_T0_scene.npz')

    def arm(t):
        h = [Z(EV / 'lr3' / 'frames' / f'{t}_h{i}.npz') for i in (0, 1)]
        m = {k: np.mean([x[k] for x in h], 0, dtype=np.float64) for k in ('EMIT', 'E1', 'E2', 'HIGH_single', 'HIGH_tail')}
        gi = m['E2'] + m['HIGH_single'] + m['HIGH_tail']
        return gi, m['EMIT'] + m['E1'] + gi
    A = {'Native ECRO': arm('C2'), 'Scalar, run 1': arm('C3s_s13201'), 'H2, run 1': arm('C3_s13201'), 'H2, run 2': arm('C3_s13202')}
    sc2 = arm('C3s_s13202')
    note = ' Each frame averages 2 x 512 samples per pixel; the reference uses 65,536. About 0.010 of every RMSE is sampling noise of the frames (half-difference estimate, indirect light).'
    sheet('living_room_full_image', 'Living room: full image', 'Native ECRO uses the WL114C weights through the integrated renderer.' + note,
          ref['full'].astype(np.float64), {k: v[1] for k, v in A.items()})
    sheet('living_room_indirect_light', 'Living room: indirect light only', 'Direct light and the lamps are removed, so the learned part is easier to see.' + note,
          ref['gi'].astype(np.float64), {k: v[0] for k, v in A.items()})
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), constrained_layout=True)
    L = lambda x: ldr(x).mean(-1)  # noqa: E731
    P = [('H2 minus scalar, run 1', L(A['H2, run 1'][0]) - L(A['Scalar, run 1'][0])), ('H2 minus scalar, run 2', L(A['H2, run 2'][0]) - L(sc2[0])),
         ('H2 run 2 minus H2 run 1 (seed spread)', L(A['H2, run 2'][0]) - L(A['H2, run 1'][0]))]
    for x, (t, d) in zip(ax, P):
        im = x.imshow(d, vmin=-DMAX, vmax=DMAX, cmap='RdBu_r'); x.set_xticks([]); x.set_yticks([]); x.grid(False)
        x.set_title(f'{t}: RMS {np.sqrt((d ** 2).mean()):.4f}'); MET['lr3_signed_' + t] = float(np.sqrt((d ** 2).mean()))
    fig.colorbar(im, ax=ax.tolist(), shrink=.9, label='display units')
    save(fig, 'living_room_h2_minus_scalar', 'Living room: H2 minus scalar, indirect light', 'Signed differences. The difference between H2 and scalar is 1.2 to 1.4 '
         'times the difference between two H2 training runs. Scale: -0.05 to 0.05 display units (a signed scale, separate from the error maps).')
    # training curves
    fig, ax = plt.subplots(figsize=(8.6, 4.4), constrained_layout=True)
    ends = []
    for run, c, ls, lab in (('lr3_scalar_s13201', BLUE, '-', 'scalar, run 1'), ('lr3_scalar_s13202', BLUE, '--', 'scalar, run 2'),
                            ('lr3_h2_s13201', ORANGE, '-', 'H2, run 1'), ('lr3_h2_s13202', ORANGE, '--', 'H2, run 2')):
        t = J(RUN / 'primary' / 'train' / run / 'training.json'); vh = t['val_history']
        st = [v.get('step') or (i + 1) * t['steps'] // len(vh) for i, v in enumerate(vh)]
        y = [v['rel_l1']['whole'] * 100 for v in vh]
        ax.plot(st, y, color=c, ls=ls, lw=2, label=lab); ends.append((lab, y[-1], t['validation']['rel_l1']['whole'] * 100))
    nat = J(EV / 'lr3' / 'lr3_result.json')['V_inputs']
    ax.axhline(10.897, color=INK2, lw=1.5, ls=(0, (6, 4))); ax.text(400, 10.5, 'historical native run 10.90 %', color=INK2, va='top')
    ax.set_xlabel('training step'); ax.set_ylabel('validation error of the radiance table (relative L1, %)'); ax.set_ylim(8, None); ax.legend()
    MET['lr3_val_final'] = ends; _ = nat
    save(fig, 'living_room_training_curves', 'Living room: training curves', 'Validation error on 16 held-out lightings. No run collapsed. Final values: '
         + ', '.join(f'{a} {c:.2f} %' for a, b, c in ends) + '.')


def lr3edit():
    z = Z(EV / 'lr3edit' / 'lr3edit_frames.npz'); m = z['changed_region'] > 0
    f = lambda k: (z[k + '_h0'].astype(np.float64) + z[k + '_h1']) / 2  # noqa: E731
    sheet('living_room_sofa_move', 'Living room: the sofa is moved and turned (indirect light)',
          'Nothing is retrained. "Updated" rebuilds the light paths for the new geometry in 2.3 s; "not updated" keeps the old ones. The second RMSE covers the pixels that the move changes (11 % of the image).',
          z['ref_T1_gi'].astype(np.float64), {'H2, updated': f('C3__T1_rebuilt__GI'), 'H2, not updated': f('C3__T1_stale__GI'), 'Scalar, updated': f('C3s__T1_rebuilt__GI')},
          'Reference after the move', m)
    ks = [k[:-3] for k in z.files if k.startswith('C3__L_point') and k.endswith('GI_h0')]
    st = [k for k in ks if 'stale' in k][0]
    sheet('living_room_light_change', 'Living room: the lights are replaced by one point light (indirect light)', 'Nothing is retrained. Updating the source and the light state takes 0.57 s.',
          z['ref_point_gi'].astype(np.float64), {'H2, updated': f('C3__L_point__GI'), 'H2, not updated': f(st), 'Scalar, updated': f('C3s__L_point__GI')}, 'Reference with the new light')


# --------------------------------------------------------------------------------------------------------------------- glass room
def d01():
    U = EV / 'd01' / 'units'
    mean = lambda p, k: Z(U / f'{p}.npz')[k].astype(np.float64).mean(0)  # noqa: E731
    N = {'All physical': 'D2P', 'H2 (integrated)': 'D3_h2_s13211', 'Scalar state': 'D3S_scalar_s13211'}
    for k, kr, nm, ti in (('complete', 'total_px', 'full_image', 'full image'), ('gi', 'gi_px', 'indirect_light', 'indirect light only')):
        r = mean('ref_SPH', kr); A = {a: mean(f'frm_SPH_{b}', k) for a, b in N.items()}
        sheet(f'glass_room_smooth_sphere_{nm}', f'Room with a smooth glass sphere: {ti}', '"All physical" replaces every learned part and is the control for path bookkeeping. '
              'The grain is sampling noise; the structured error is on the bright spot under the sphere, where the scalar state is constant over whole wall and floor patches and H2 varies inside them.', r, A, w=3.5, asp=1)
        for a, x in A.items():
            MET[f'd01_SPH_{k}_{a}'] = {'ldr_rmse': rms(x, r), 'rel_l1': float(np.abs(x - r).sum() / r.sum()), 'energy_ratio': float(x.sum() / r.sum())}
    p, h, s = (mean(f'frm_RSPH_{b}', 'gi') for b in N.values())
    sheet('glass_room_rough_sphere_indirect_light', 'Room with a rough glass sphere: indirect light against the all-physical render',
          'No pixel reference was stored for this room, so the comparison image is the all-physical control. Light seen directly through the rough sphere is missing in every panel (deferred camera path), '
          'which is why the sphere is dark; this is the reason the frame-completeness verdict is open.', p, {'H2 (integrated)': h, 'Scalar state': s}, 'All-physical render', w=3.5, asp=1)
    r = mean('ref_SPH_moved', 'total_px'); a, b = mean('edit_E_D01_geo_rebuilt', 'complete'), mean('edit_E_D01_geo_stale', 'complete')
    sheet('glass_room_sphere_move', 'Room with a glass sphere: the sphere is moved', '"Not updated" keeps only the old learned room state; the glass itself is already at its new place in both. '
          'That is why the two look almost equal. Error in the changed region (relative L1, averaged frame): 4.42 % updated, 4.77 % not updated.', r, {'Updated': a, 'Room state not updated': b},
          'Reference after the move', w=3.5, asp=1)
    r = mean('ref_SPH_rgb', 'gi_px'); a, b = mean('edit_E_D01_rgb_rebuilt', 'gi'), mean('edit_E_D01_rgb_stale', 'gi')
    sheet('glass_room_light_colour_change', 'Room with a glass sphere: the lamp turns orange (indirect light)', 'Nothing is retrained. The updated state follows the new colour; the old state keeps white bounce light.',
          r, {'Updated': a, 'Room state not updated': b}, 'Reference with the new light', w=3.5, asp=1)


def corrected():
    """Post hoc, descriptive: squared error of linear indirect light with the sampling noise removed, from the 10 independent batches of the arm
    and of the reference: sum |mean_a - mean_r|^2 - (var_a + var_r) / 10, over sum |mean_r|^2; delete-one-batch jackknife SE."""
    U = EV / 'd01' / 'units'; r = Z(U / 'ref_SPH.npz')['gi_px'].astype(np.float64)

    def e(a, b):
        d = ((a.mean(0) - b.mean(0)) ** 2).sum(); return (d - a.var(0, ddof=1).sum() / len(a) - b.var(0, ddof=1).sum() / len(b)) / (b.mean(0) ** 2).sum()
    for a in ('D2P', 'D2_h2_s13211', 'D3_h2_s13211', 'D3_h2_s13212', 'D3S_scalar_s13211', 'D4Q_h2_s13211', 'D4R_h2_s13211'):
        x = Z(U / f'frm_SPH_{a}.npz')['gi'].astype(np.float64); k = np.arange(10)
        jk = np.array([e(x[k != i], r[k != i]) for i in k])
        MET[f'd01_SPH_gi_noise_corrected_rel_mse_{a}'] = [float(e(x, r)), float(np.sqrt(.9 * ((jk - jk.mean()) ** 2).sum()))]


def ratios():
    D = J(EV / 'd01' / 'd01_result.json')['stageD']['configs']
    rows = [('Light entering the glass after a room bounce', 'witness', 'A_bounce_all'), ('Light leaving the glass, read by the learned receiver', 'witness', 'B_learned_receiver_x1x2'),
            ('Lamp light focused by the glass (HIGH)', 'groups_vs_restricted_reference', 'HIGH_LS'), ('Second pass through the glass', 'witness', 'D_second_pass'),
            ('Paths that never touch the glass (HIGH)', 'groups_vs_restricted_reference', 'HIGH_opq'), ('Complete frame', None, 'complete_frame_vs_full_reference')]
    arms = [('All physical', 'D2P', '#191919', 'D'), ('H2, run 1', 'D3_h2_s13211', BLUE, 'o'), ('H2, run 2', 'D3_h2_s13212', BLUE, 's'), ('Scalar state', 'D3S_scalar_s13211', ORANGE, 'o'),
            ('H2 receiver, physical query', 'D4Q_h2_s13211', AQUA, '^'), ('H2 query, physical receiver', 'D4R_h2_s13211', AQUA, 'v')]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True, constrained_layout=True)
    for x, (c, t) in zip(ax, (('SPH', 'Smooth sphere'), ('RSPH', 'Rough sphere'))):
        x.axvspan(.75, 1.33, color=GRID, alpha=.45, lw=0); x.axvline(1, color=INK2, lw=1.5, ls=(0, (6, 4)))
        for j, (lab, a, col, mk) in enumerate(arms):
            for i, (rl, sec, key) in enumerate(rows):
                A = D[c]['arms'][a]; key2 = key
                if a in ('D2P', 'D4R_h2_s13211') and key == 'B_learned_receiver_x1x2':
                    key2 = 'RX12_any_receiver_x1x2'
                v = A[key] if sec is None else A[sec].get(key2)
                q = (v or {}).get('ratio')
                if q:
                    MET[f'd01_ratio_{c}_{a}_{key}'] = [q, v.get('ratio_se')]
                    x.plot(q, i + (j - 2.5) * .12, mk, color=col, ms=8, mec='white', mew=1, label=lab if i == 0 else None)
        x.set_title(t); x.set_xlabel('rendered energy / reference energy'); x.set_xlim(.73, 1.36)
        x.set_yticks(range(len(rows)), [r[0] for r in rows]); x.invert_yaxis() if c == 'SPH' else None
        x.grid(axis='y', visible=False)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=6, fontsize=9.5)
    save(fig, 'glass_room_energy_by_path_family', 'Room with a glass sphere: energy of each path family against the reference',
         'Dashed line = exact. Grey band = the accepted range of the witness rules (0.75 to 1.33). Standard errors are below 0.016, smaller than the markers. Each arm is compared with a reference restricted to '
         'the paths that arm covers. For light entering the glass, the H2 query alone is about 7 % low and the learned receiver alone 16 to 17 % high; together they give 6 to 8 % high, so the two errors partly cancel. The rough-sphere frame is 1.7 % low because the camera path through rough glass is missing.')


# ------------------------------------------------------------------------------------------------------ reconstruction, resources
def recon():
    ref = Z(EV / 'refs' / 'ref_T0_scene.npz')['full'].astype(np.float64)
    for n, t, lab in (('C2', 'native_ecro', 'native ECRO'), ('C3_lr3_h2_s13201', 'h2', 'H2, run 1')):
        z = Z(EV / 'xri' / f'child_{n}.npz'); g = lambda k: np.moveaxis(z[f'{k}_TOTAL_rep0'], 0, -1).astype(np.float64)  # noqa: E731
        sheet(f'reconstruction_{t}', f'Reconstruction of a 4-sample frame: {lab}', 'One noisy 4-sample frame and the three reconstruction modes (U spatial, G guided, T tail). The reconstruction networks were trained on native ECRO frames only.',
              ref, {'4 samples per pixel': g('RAW'), 'Mode U': g('U0'), 'Mode G': g('G0'), 'Mode T': g('T0')})


def resources():
    C = J(EV / 'res' / 'res_result.json')['components']
    rows = [('Relation rebuild (geometry change)', lambda c, a: c['relation_build']['warm_full_ms' if a == 'C1' else 'warm_rebuild_ms']['median']),
            ('Source (light change)', lambda c, a: c['source']['warm_ms']['median']),
            ('Generator network', lambda c, a: c['generator']['gen117_factors_eager_ms' if a == 'C1' else 'warm_ms']['median']),
            ('Light transport step', lambda c, a: c['generator']['apply_graph_ms']['median'] if a == 'C1' else c['flight']['warm_ms']['median']),
            ('Camera frame, 640 x 360, 1 sample', lambda c, a: c['camera_readout']['frame_ms']['median'])]
    fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
    for j, (a, lab, col) in enumerate((('C1', 'historical native code', '#191919'), ('C2', 'integrated framework, native weights', BLUE), ('C3', 'integrated framework, H2', ORANGE))):
        for i, (r, f) in enumerate(rows):
            v = f(C[a], a); MET[f'ms_{a}_{r}'] = v
            y = i + (j - 1) * .24
            ax.plot(v, y, 'o', color=col, ms=9, mec='white', label=lab if i == 0 else None)
            ax.text(v * 1.14, y, f'{v:,.1f}', va='center', fontsize=9, color=INK)
    ax.set_xscale('log'); ax.set_xlim(.7, 3000); ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set_xlabel('time (ms, log scale), RTX 5080, median'); ax.legend(loc='upper center', bbox_to_anchor=(.4, -.14), ncol=3)
    save(fig, 'living_room_cost_by_stage', 'Living room: cost of each stage', 'The historical code runs its camera frame, relation and source as recorded (frozen) GPU programs. The integrated framework runs them without recording, '
         'and returns each frame through the host. The light transport step of the historical code includes the tail.')


# ---------------------------------------------------------------------------------------------------------------------- page
MEANING = {'V1': 'Historical results are reproduced', 'V2': 'Functional state and targets are correct', 'V3': 'H2 trains to the end', 'V4': 'H2 state is used by native coupling', 'V5': 'H2 output varies within a patch and helps',
           'V6': 'Learned opaque state runs with the optical module', 'V7': 'Learned room light enters the glass', 'V8': 'Glass light reaches the learned receiver', 'V9': 'Both in one path', 'V10': 'No path is counted twice',
           'V11': 'Every frame is complete', 'V12': 'H2 quality on the living room', 'V13': 'Edits without retraining', 'V14a': 'Reconstruction: native results preserved', 'V14b': 'Reconstruction: H2 input accepted',
           'V14c': 'Reconstruction on the glass room (diagnostic)', 'V14d': 'Reconstruction: same gain on H2 frames', 'V14e': 'Reconstruction: switching and overhead', 'V15': 'BMW27', 'V16': 'Relation backends', 'V17': 'Cost against the historical renderer'}
WHY = {'V1': 'B6: 23 of 152 comparisons with stored WL126D tables differ by about 1e-7 and exceed the frozen bound', 'V2': 'one clause: group z spread 2.13 outside 0.9 to 1.1 (its own null control gives 1.88); all other clauses pass',
       'V3': 'both runs completed 24,000 steps', 'V4': 'needs B6; the other clauses pass', 'V5': 'the output varies (spread 0.60 / 0.61) but does not explain more of the targets than scalar', 'V6': 'both glass types',
       'V7': 'energy ratio 1.078 / 1.070 (run 2: 1.069 / 1.062)', 'V8': '1.149 / 1.124 (run 2: 1.159 / 1.137)', 'V9': '1.081 / 1.073 (run 2: 1.072 / 1.065)', 'V10': 'the physical control is clean; the learned arm is above the reference, which the flag cannot separate from double counting',
       'V11': 'rough glass has no camera path; living room and smooth glass are complete', 'V12': 'error within 1.10 x of scalar on both runs; no gain over scalar', 'V13': '4 of 4 edits; selective update not measured', 'V14a': 'bitwise',
       'V14b': 'qualification passes', 'V14c': 'diagnostic only', 'V14d': 'within 1.10 x in all three modes', 'V14e': 'overhead 1.049 [1.019, 1.071], bound 1.05', 'V15': 'not run; needs its own amendment', 'V16': 'selective update not measured',
       'V17': 'integrated native frame 6.26 x the historical one (6.44 against 1.03 ms); bound 1.25 x'}


def page(V, A4):
    t = lambda rows: '<table>' + ''.join('<tr>' + ''.join(f'<{"th" if i == 0 else "td"}>{html.escape(str(c))}</{"th" if i == 0 else "td"}>' for c in r) + '</tr>' for i, r in enumerate(rows)) + '</table>'  # noqa: E731
    vt = t([('', 'Question', 'Frozen verdict', 'Deciding evidence')] + [(k, MEANING[k], V['labels'][k].replace('_', ' '), WHY[k]) for k in V['labels']])
    q = A4['amendment4_qualification']
    figs = '\n'.join(f'<figure><img src="{f["file"]}" alt="{html.escape(f["title"])}"><figcaption><b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL132: unified ECRO framework integration</title><style>
body{{font-family:"Segoe UI",system-ui,sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;color:#191919;line-height:1.45}}
h1{{font-size:21px}} h2{{font-size:16px;margin-top:22px}} table{{border-collapse:collapse;font-size:12px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 7px;text-align:left;vertical-align:top}} th{{background:#f3f3f3}}
.box{{background:#f6f6f6;padding:8px 12px;margin:10px 0}} figure{{margin:0 0 28px;break-inside:avoid}} img{{max-width:100%;height:auto}} figcaption{{font-size:13px;margin-top:6px}}
@page{{size:A4 landscape;margin:10mm}} @media print{{body{{max-width:none;margin:0}} table{{font-size:9.5px}} td,th{{padding:1.5px 5px}} figure{{break-before:page;margin:0}} img{{display:block;max-height:158mm;width:auto;object-fit:contain}} h2.figs{{display:none}}}}
</style></head><body><h1>WL132: unified ECRO framework integration</h1>
<div class="box"><b>Central verdict (frozen rules): {V["central"].replace("_", " ")}.</b> Corrected central under Amendment 4: {A4["corrected_central"].replace("_", " ")}
(B6 {q["A4-B6"].lower()}, V2 statistics {q["A4-V2"].lower()}). The central verdict is negative because V1 and V2 fail; V14, V15 and V17 do not enter it.</div>
{vt}
<p>H2 = the learned functional state with position and angle terms; scalar = the same network with one value per patch and direction bin. Two scenes: the living room (LR3) and a small room with one glass sphere (D01).
Error maps share one absolute scale, 0 to 0.25 display units. Details and limits: docs/worklogs/132_WORKLOG_UNIFIED_ECRO_FRAMEWORK_INTEGRATION.md. This page is presentation only.</p>
<h2 class="figs">Figures</h2>{figs}</body></html>'''


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    V = J(RUN / 'primary' / 'verdict132.json'); A4 = J(RUN / 'amendment4' / 'corrected_central.json')
    lr3(); lr3edit(); d01(); corrected(); ratios(); recon(); resources()
    (OUT / 'index.html').write_text(page(V, A4), encoding='utf-8', newline='\n')
    (OUT / 'metrics.json').write_text(json.dumps(MET, indent=1), encoding='utf-8', newline='\n')
    copies = []
    for s in (RUN / 'primary' / 'verdict132.json', RUN / 'amendment4' / 'corrected_central.json', RUN / 'amendment4' / 'phaseB' / 'verdict_a4.json'):
        shutil.copyfile(s, OUT / s.name); copies.append({'file': s.name, 'from': s.relative_to(REPO).as_posix(), 'sha256': sha(s)})
    pdf = OUT / 'index.pdf'; pdf.unlink(missing_ok=True); prof = tempfile.mkdtemp(prefix='edge132_')
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}', (OUT / 'index.html').as_uri()],
                   check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(120):
        time.sleep(1); sz = pdf.stat().st_size if pdf.exists() else -1
        if sz > 0 and sz == last:
            break
        last = sz
    shutil.rmtree(prof, ignore_errors=True)
    man = {'batch': 'WL132', 'display': 'analyze114a.ldr', 'error_scale': [0, EMAX], 'signed_scale': [-DMAX, DMAX], 'figures': [{**f, 'sha256': sha(OUT / f['file'])} for f in FIGS], 'copies': copies,
           'index_html_sha256': sha(OUT / 'index.html'), 'index_pdf_sha256': sha(pdf), 'sources_sha256': SRC, 'script_sha256': sha(__file__), 'seconds': time.time() - t0}
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n')
    print(len(FIGS), 'figures', pdf.stat().st_size); print(json.dumps(MET, indent=0)[:6000])


if __name__ == '__main__':
    main()
