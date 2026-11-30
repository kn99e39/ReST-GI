"""XDT reviewer figures (CPU only, stored results only). Writes readable-named PNGs + figures_manifest.json to OUT.
  python fig_xdt.py RESULTS_ROOT OUT

Display rules (repo convention): renders share ONE global exposure per quantity class (full radiance; higher-order HIGH, which is
~100x smaller, is shown at its own single global exposure and labelled); every error / difference map of one quantity class uses one
global maximum M (two passes) on a square-root display mapping, with colourbar ticks in real units.
Decomposition images (Physical LOW / HIGH / missing family) come from the experiment-local tracer at 256 x 256, 512 spp (noisy);
references are Mitsuba 'path' 2 x 16,384 spp at 512 x 512, box-downsampled to 256 where they are compared with the decomposition.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ref, A, B = R / 'ref', R / 'A', R / 'B'
FIXNAME = {'A': 'fixture A (glass slab before a checkerboard)', 'B': 'fixture B (glass sphere over a grey floor)',
           'C': 'fixture C (glass sphere, light above, caustic on the floor)'}


def lref(fix, var, light='area', integ='path', spp=16384):
    return (np.load(ref / f'{fix}_{var}_{light}_{integ}_spp{spp}_s1.npy').astype(np.float64)
            + np.load(ref / f'{fix}_{var}_{light}_{integ}_spp{spp}_s2.npy').astype(np.float64)) / 2


def ds(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 3).mean((1, 3))


def dec(fix, var='diel', light='area'):
    d = np.load(A / f'dec_{fix}_{var}_{light}_spp512_s7.npy').astype(np.float64)   # (256,256,13,3); R1 buckets 6..11
    return {'low': d[..., 6, :] + d[..., 7, :], 'high': d[..., 8, :], 'reach': d[..., 6:9, :].sum(2),
            'missing': d[..., 9:12, :].sum(2), 'direct': d[..., 12, :]}


def ro(fix, var, tab):
    z = [np.load(B / f'readout_{fix}_{var}_with_{tab}_s1_spp512_s{s}.npz') for s in (3, 4)]
    return {'readout': (z[0]['reach'][..., :3] + z[1]['reach'][..., :3]) / 2, 'true': (z[0]['reach'][..., 3:] + z[1]['reach'][..., 3:]) / 2,
            'unreach': (z[0]['unreach'][..., 3:] + z[1]['unreach'][..., 3:]) / 2}


def tm(x, k):
    return np.clip(x * k, 0, 1) ** (1 / 2.2)


figs = []


def save(fig, name, caption):
    p = OUT / name; fig.savefig(p, dpi=110, bbox_inches='tight'); plt.close(fig); figs.append({'file': name, 'caption': caption})


# ---------- pass 1: data and global scales
refs = {(f, v): lref(f, v) for f in 'ABC' for v in ('diel', 'match', 'opaque', 'rough', 'moved')}
D = {f: dec(f) for f in 'ABC'}
sb = {('B', 'coarse'): ro('B', 'diel', 'B_diel_coarse'), ('B', 'fine'): ro('B', 'diel', 'B_diel_fine'),
      ('C', 'coarse'): ro('C', 'diel', 'C_diel_coarse'), ('C', 'fine'): ro('C', 'diel', 'C_diel_fine'),
      ('B', 'opaque'): ro('B', 'opaque', 'B_opaque_coarse'), ('C', 'stale'): ro('C', 'moved', 'C_diel_coarse'),
      ('C', 'rebuilt'): ro('C', 'moved', 'C_moved_coarse')}
pt = {f: (ds(lref(f, 'diel', 'point', 'path', 4096)), ds(lref(f, 'diel', 'point', 'ptracer', 16384))) for f in 'ABC'}
lum = lambda x: x.mean(-1)
k_rad = 1.0 / (2.0 * np.percentile(np.concatenate([refs[(f, 'diel')].mean(-1).ravel() for f in 'ABC']), 99))
k_high = 1.0 / (2.0 * np.percentile(np.concatenate([lum(v['true']).ravel() for v in sb.values()]), 99.5))
# radiance-class differences: reference - NEE-reachable, missing family, point-light ptracer - path, displacement
rad_maps = [lum(ds(refs[(f, 'diel')]) - D[f]['reach'] - D[f]['direct']) for f in 'ABC'] + [lum(D[f]['missing']) for f in 'ABC'] \
    + [lum(pt[f][1] - pt[f][0]) for f in 'ABC'] + [lum(refs[(f, 'moved')] - refs[(f, 'diel')]) for f in 'ABC']
M_rad = float(max(np.percentile(np.abs(m), 99.9) for m in rad_maps))


def blk(img, k=8):                                   # 8 x 8-pixel block means (the Stage B metric unit), shown at full size
    H = img.shape[0] // k
    return np.kron(img.reshape(H, k, H, k).mean((1, 3)), np.ones((k, k)))


M_high = float(max(np.abs(blk(lum(v['readout'] - v['true']))).max() for v in sb.values()))        # HIGH readout error, block level
M_unr = float(max(np.percentile(lum(v['unreach']), 99.9) for v in sb.values()))                   # missing-family HIGH


def show_map(ax, img, M, title, signed=True):
    if signed:
        v = np.sign(img) * np.sqrt(np.abs(img) / M); h = ax.imshow(np.clip(v, -1, 1), cmap='RdBu_r', vmin=-1, vmax=1)
        ticks = [-1, -0.5, 0, 0.5, 1]
    else:
        v = np.sqrt(np.abs(img) / M); h = ax.imshow(np.clip(v, 0, 1), cmap='magma', vmin=0, vmax=1); ticks = [0, 0.5, 1]
    cb = plt.colorbar(h, ax=ax, fraction=0.046, pad=0.02, ticks=ticks)
    cb.ax.set_yticklabels([f'{np.sign(t) * t * t * M:.2g}' for t in ticks]); cb.ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=7); ax.axis('off')


def show_img(ax, img, k, title):
    ax.imshow(tm(img, k)); ax.set_title(title, fontsize=7); ax.axis('off')


# ---------- 1. reference sheet with controls
fig, axs = plt.subplots(3, 5, figsize=(15, 9.3))
for i, f in enumerate('ABC'):
    for j, (v, lab) in enumerate((('diel', 'glass (ior 1.5)'), ('match', 'index-matched control (ior 1.0)'), ('opaque', 'opaque diffuse control'),
                                  ('rough', 'rough glass (GGX 0.1)'), ('moved', 'glass moved +15 cm (held-out edit)'))):
        show_img(axs[i, j], refs[(f, v)], k_rad, f'{f}: {lab}')
fig.suptitle('Reference renders (Mitsuba path tracing, 2 x 16,384 spp, area light), one shared exposure', fontsize=10)
save(fig, 'reference_renders_all_fixtures_glass_and_controls.png', 'Qualified references (Stage A) for fixtures A / B / C: glass, index-matched, opaque, rough and moved variants; one exposure.')

# ---------- 2. per fixture: reference vs Physical LOW / HIGH oracle target / missing light-side-delta transport
for f in 'ABC':
    d = D[f]; r = ds(refs[(f, 'diel')])
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.6))
    show_img(axs[0, 0], r, k_rad, 'Reference (complete transport, 32k spp)')
    show_img(axs[0, 1], d['low'], k_rad, 'Physical LOW (NEE-reachable, events 1-2, rule R1)')
    show_img(axs[0, 2], d['high'], k_high, f'HIGH oracle target (NEE-reachable, events >= 3)\nshown x{k_high / k_rad:.0f} brighter')
    show_img(axs[0, 3], d['reach'] + d['direct'], k_rad, 'Everything an NEE-only estimator produces\n(LOW + HIGH + light seen directly)')
    show_map(axs[1, 0], lum(r - d['reach'] - d['direct']), M_rad, 'Reference minus NEE-only estimator\n(signed; missing transport + 512-spp noise)')
    show_map(axs[1, 1], lum(d['missing']), M_rad, 'Missing family itself: light-side-delta paths\n(light reached only through glass)', signed=False)
    show_map(axs[1, 2], lum(r - ds(refs[(f, 'match')])), M_rad, 'Glass minus index-matched control\n(signed; what refraction changes)')
    show_map(axs[1, 3], lum(pt[f][1] - pt[f][0]), M_rad, 'Point light: complete (light tracing)\nminus NEE-reachable (path); signed')
    fig.suptitle(f'{FIXNAME[f]}: reference, physical LOW, HIGH oracle target and the transport an NEE-only estimator misses', fontsize=10)
    save(fig, f'fixture_{f}_reference_vs_physical_low_high_and_missing_light_through_glass_maps.png',
         f'{FIXNAME[f]}: reference vs the NEE-only decomposition (R1), the missing light-side-delta family, glass-minus-matched, point-light completeness.')

# ---------- 3. Stage B: HIGH oracle readout (ECRO table interface) vs true HIGH
for f in 'BC':
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.6))
    t = sb[(f, 'coarse')]['true']
    show_img(axs[0, 0], t, k_high, 'True HIGH, NEE-reachable (camera events >= 3)')
    show_img(axs[0, 1], sb[(f, 'coarse')]['readout'], k_high, 'Table readout, coarse patches (25 cm)')
    show_img(axs[0, 2], sb[(f, 'fine')]['readout'], k_high, 'Table readout, refined patches (6.25 cm)')
    show_map(axs[0, 3], lum(sb[(f, 'coarse')]['unreach']), M_unr, 'True HIGH of the missing family\n(not in the NEE-reachable table)', signed=False)
    show_map(axs[1, 1], blk(lum(sb[(f, 'coarse')]['readout'] - t)), M_high, 'Readout minus true, coarse\n(signed, 8 x 8-pixel block means)')
    show_map(axs[1, 2], blk(lum(sb[(f, 'fine')]['readout'] - t)), M_high, 'Readout minus true, refined\n(signed, 8 x 8-pixel block means)')
    axs[1, 0].axis('off'); axs[1, 3].axis('off')
    axs[1, 0].text(0, 0.5, 'NEE-reachable HIGH is ~0.5-0.7 % of the floor\nradiance near the sphere (opaque control ~4 %);\nimages share one HIGH exposure,\nmaps one HIGH-error scale.\nRefined-table error on the glass pixels\n= table Monte Carlo noise (post hoc).', fontsize=8, va='center')
    fig.suptitle(f'{FIXNAME[f]}: physical HIGH oracle on the ECRO table interface (4 x 16 front-hemisphere bins)', fontsize=10)
    save(fig, f'fixture_{f}_higher_order_oracle_table_readout_vs_true_coarse_and_refined.png',
         f'{FIXNAME[f]}: Stage B readout vs true NEE-reachable HIGH, coarse and refined, with the missing-family HIGH.')

# ---------- 4. opaque control and rigid displacement
fig, axs = plt.subplots(1, 3, figsize=(11.5, 4))
o = sb[('B', 'opaque')]
show_img(axs[0], o['true'], k_high, 'Opaque sphere: true HIGH'); show_img(axs[1], o['readout'], k_high, 'Opaque sphere: coarse table readout')
show_map(axs[2], blk(lum(o['readout'] - o['true'])), M_high, 'Readout minus true\n(signed, 8 x 8-pixel block means)')
fig.suptitle('Fixture B, opaque diffuse control: the coarse 25 cm table is inadequate without any glass', fontsize=10)
save(fig, 'fixture_B_opaque_control_higher_order_coarse_readout_vs_true.png', 'Opaque control for Stage B (no dielectric).')

fig, axs = plt.subplots(1, 5, figsize=(19, 4))
st, rb = sb[('C', 'stale')], sb[('C', 'rebuilt')]
show_map(axs[0], lum(refs[('C', 'moved')] - refs[('C', 'diel')]), M_rad, 'Reference change after the move\n(moved minus original, signed)')
show_img(axs[1], st['true'], k_high, 'Moved scene: true HIGH')
show_img(axs[2], st['readout'], k_high, 'Stale table (built before the move)')
show_map(axs[3], blk(lum(st['readout'] - st['true'])), M_high, 'Stale readout minus true\n(signed, 8 x 8 block means)')
show_map(axs[4], blk(lum(rb['readout'] - rb['true'])), M_high, 'Rebuilt table readout minus true\n(signed, 8 x 8 block means)')
fig.suptitle('Fixture C, glass sphere moved +15 cm: stale vs rebuilt coarse HIGH table', fontsize=10)
save(fig, 'fixture_C_glass_moved_stale_vs_rebuilt_higher_order_table.png', 'Rigid displacement: reference change, stale vs rebuilt HIGH table readout.')

# ---------- 5. quantitative bars
mA = json.load(open(R / 'stageA_metrics.json')); mB = json.load(open(R / 'stageB_metrics.json')); mN = json.load(open(R / 'stageB_tablenoise_posthoc.json'))
fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
labs = ['A receiver', 'A behind slab', 'B receiver', 'C receiver']
vals = [mA['decomposition']['dec_A_diel_area_spp512_s7']['receiver']['unreachable_share'], mA['decomposition']['dec_A_diel_area_spp512_s7']['object']['unreachable_share'],
        mA['decomposition']['dec_B_diel_area_spp512_s7']['receiver']['unreachable_share'], mA['decomposition']['dec_C_diel_area_spp512_s7']['receiver']['unreachable_share']]
ptv = [mA['point_light_completeness']['A']['receiver']['unreachable_share_of_complete'], np.nan,
       mA['point_light_completeness']['B']['receiver']['unreachable_share_of_complete'], mA['point_light_completeness']['C']['receiver']['unreachable_share_of_complete']]
x = np.arange(4); axs[0].bar(x - 0.2, np.array(vals) * 100, 0.4, label='area light: tracer decomposition')
axs[0].bar(x + 0.2, np.array(ptv) * 100, 0.4, label='point light: light tracing minus path')
axs[0].set_xticks(x, labs, fontsize=8); axs[0].set_ylabel('% of ROI radiance'); axs[0].legend(fontsize=7)
axs[0].set_title('Share of radiance an NEE-only physical estimator cannot produce', fontsize=9)
keys = [('B_opaque_with_B_opaque_coarse_s1', 'B opaque\ncoarse'), ('B_diel_with_B_diel_coarse_s1', 'B glass\ncoarse'), ('B_diel_with_B_diel_fine_s1', 'B glass\nrefined'),
        ('C_diel_with_C_diel_coarse_s1', 'C glass\ncoarse'), ('C_diel_with_C_diel_fine_s1', 'C glass\nrefined')]
for ax, roi, ttl in ((axs[1], 'receiver', 'Floor near the sphere (reads the glass-surface table)'), (axs[2], 'object', 'Glass pixels (read the floor table seen through the glass)')):
    e = [mB[k][roi]['block_rel_rmse'] * 100 for k, _ in keys]; nz = [mB[k][roi]['noise_floor'] * 100 for k, _ in keys]
    ax.bar(np.arange(5) - 0.2, e, 0.4, label='HIGH readout error (block rel. RMSE)'); ax.bar(np.arange(5) + 0.2, nz, 0.4, label='readout-only noise floor')
    if roi == 'object':
        tn = [np.nan, mN['B_coarse']['object']['table_noise_only_block_rel_rmse'] * 100, mN['B_fine']['object']['table_noise_only_block_rel_rmse'] * 100,
              mN['C_coarse']['object']['table_noise_only_block_rel_rmse'] * 100, mN['C_fine']['object']['table_noise_only_block_rel_rmse'] * 100]
        ax.plot(np.arange(5), tn, 'k^', label='table Monte Carlo noise alone (post hoc)')
    else:
        ax.axhline(5, color='grey', ls='--', lw=0.8, label='5 % adequacy floor')
    ax.set_xticks(np.arange(5), [l for _, l in keys], fontsize=8); ax.set_ylabel('% of true HIGH'); ax.legend(fontsize=7); ax.set_title(ttl, fontsize=9)
fig.suptitle('XDT quantitative summary', fontsize=10)
save(fig, 'summary_missing_transport_share_and_higher_order_readout_error_bars.png', 'Missing-family shares (Stage A) and Stage B readout errors with noise floors and the post hoc table-noise estimate.')

json.dump({'figures': figs, 'display': {'render_exposure_radiance': k_rad, 'render_exposure_HIGH': k_high,
                                        'M_radiance_maps': M_rad, 'M_HIGH_readout_error_block_maps': M_high, 'M_missing_family_HIGH_maps': M_unr, 'mapping': 'sqrt(|x| / M), clipped; colourbar in real units (mean RGB radiance)',
                                        'M_rule': 'radiance and missing-family maps: 99.9th percentile of |x| over all maps of the class; HIGH readout error: max |8x8 block mean| over all Stage B maps; one value per class for the whole batch'}},
          open(OUT / 'figures_manifest.json', 'w'), indent=1)
print('\n'.join(f['file'] for f in figs))
