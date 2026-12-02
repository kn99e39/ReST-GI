"""WL114D reviewer figures (CPU). Reads the frozen WL114C maps, results/ecro_lr3_114d/*.json and the group mask.
    python fig114d.py REPO OUT_DIR
Palette: reference categorical slots 1-4 in fixed order (blue, orange, aqua, yellow); ink #191919 / #666666; hairline grid.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

repo, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
R = repo / 'results' / 'ecro_lr3_114d'
C = ['#257de0', '#f47230', '#00b894', '#f2a600']; INK, INK2, GRID, AX = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': AX, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titlecolor': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'text.color': INK})
mp = np.load(repo / 'results' / 'ecro_lr3_114c' / 'analysis' / 'wl114c_maps.npz')
g = np.load(R / 'crease_groups.npy')
dec = json.load(open(R / 'decompose114d.json')); agg = json.load(open(R / 'agg114d.json')); spl = json.load(open(R / 'agg_split114d.json'))
files = {}

# 1. crops with a shared tonemap, signed residuals on one absolute scale, pixel groups
y0, y1, x0, x1 = 140, 260, 80, 500
ims = [('Ref-65 (65,536 spp path traced)', mp['ref65_gi']), ('Full-depth oracle table readout', mp['oracle_F']),
       ('Learned ECRO, VDEN full depth, seed 10202', mp['VDEN_F_10202']), ('Physical path tracing, 96 events (no table)', mp['phys_deep96_local'])]
tm = lambda a: np.clip(a, 0, None) ** (1 / 2.2)
norm = np.percentile(tm(mp['ref65_gi'][y0:y1, x0:x1]), 99.5)
res = {k: (a - mp['ref65_gi']).mean(-1)[y0:y1, x0:x1]
       for k, a in (('oracle', mp['oracle_F']), ('learned', mp['VDEN_F_10202']), ('deep96', mp['phys_deep96_local']))}
sc = max(np.abs(v).max() for v in res.values())
fig, ax = plt.subplots(4, 2, figsize=(13, 10.5))
for a, (t, im) in zip(ax[:2].ravel(), ims):
    a.imshow(np.clip(tm(im[y0:y1, x0:x1]) / norm, 0, 1)); a.set_title(t + ', GI, gamma 2.2, shared scale', fontsize=9); a.axis('off')
for a, (k, t) in zip([ax[2, 0], ax[2, 1], ax[3, 0]], (('oracle', 'Oracle table minus Ref-65'), ('learned', 'Learned minus Ref-65'),
                                                     ('deep96', 'Physical 96 events minus Ref-65'))):
    a.imshow(res[k], cmap='RdBu_r', vmin=-sc, vmax=sc)
    a.set_title(t + f' (signed GI, blue = darker, shared scale +-{sc:.2f})', fontsize=9); a.axis('off')
gc = g[y0:y1, x0:x1]; ov = np.zeros(gc.shape + (4,))
base = np.clip(tm(mp['ref65_gi'][y0:y1, x0:x1]).mean(-1) / norm, 0, 1)
ax[3, 1].imshow(base, cmap='gray', vmin=0, vmax=1)
for code, col in ((1, C[0]), (3, C[1]), (2, C[2])):
    m = gc == code; ov[m, :3] = matplotlib.colors.to_rgb(col); ov[m, 3] = 0.55 if code == 2 else 0.95
ax[3, 1].imshow(ov); ax[3, 1].axis('off')
ax[3, 1].set_title('Pixel groups: vertical gap (blue, 152 px), seat crease (orange, 694 px), ring 4-10 px (aqua)', fontsize=9)
fig.suptitle('LR3 sofa crease: the full-depth table readout and learned ECRO show a dark line that the references do not have', fontsize=11)
fig.tight_layout(); p = 'living_room_3_sofa_crease_gi_crops_ref65_oracle_learned_physical_and_pixel_groups.png'
fig.savefig(out / p, dpi=100); plt.close(fig)
files[p] = 'GI crops (shared tonemap), signed residuals vs Ref-65 on one absolute scale, and the crease / ring pixel groups.'

# 2. crease / ring ratio per component (split-half, both directions)
comps = [('ref65_total', 'Ref-65 total GI'), ('deep96_e2', 'Physical: event 2 (e2)'), ('deep96_events_ge3', 'Physical: events >= 3'),
         ('pointwiseD6_h_events3to6', 'Physical D6: events 3-6'), ('tableF_e2', 'Table readout: e2'),
         ('tableD6_hl', 'D6 table: hl (events 3-6)'), ('tableF_hl', 'Full-depth table: hl')]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for a, grp, title in ((ax[0], 'vertical_gap', 'Vertical cushion gap'), (ax[1], 'seat_crease', 'Seat crease line')):
    v = np.array([[dec[f'split_half_s{s}'][grp][k]['ratio'] for s in (0, 1)] for k, _ in comps])
    y = np.arange(len(comps))[::-1]
    for i, (k, lab) in enumerate(comps):
        col = C[1] if k.startswith('table') else (INK2 if k == 'ref65_total' else C[0])
        a.plot(v[i], [y[i]] * 2, color=col, lw=2, solid_capstyle='round')
        a.scatter(v[i].mean(), y[i], s=60, color=col, zorder=3, edgecolor='white', linewidth=2)
        a.text(v[i].max() + 0.015, y[i], f'{v[i].mean():.2f}', va='center', fontsize=9, color=INK)
    a.axvline(1.0, color=AX, lw=1); a.set_yticks(y); a.set_yticklabels([l for _, l in comps]); a.set_xlim(0.5, 1.3)
    a.set_title(title + ' (split-half selection)', fontsize=10); a.set_xlabel('crease mean / ring mean (1 = no line)')
fig.suptitle('Only the table term hl darkens the crease; physical events >= 3 brighten it '
             '(blue = physical, orange = table readout; line = the two split directions, dot = their mean)', fontsize=10)
fig.tight_layout(); p = 'living_room_3_sofa_crease_over_ring_ratio_by_gi_component_split_half.png'; fig.savefig(out / p, dpi=110); plt.close(fig)
files[p] = 'Crease / ring ratio per GI component with split-half selection (select on one readout half, measure on the other).'

# 3. pointwise / table by v1-v2 distance (diag_crease)
buckets = list(agg['vertical_gap']['by_segment'].keys()); labs = ['< 1 cm', '1-3 cm', '3-10 cm', '10-30 cm', '> 30 cm']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
x = np.arange(len(buckets))
for i, (grp, lab) in enumerate((('vertical_gap', 'Vertical gap'), ('seat_crease', 'Seat crease'), ('ring_sample', 'Ring (1,500 px sample)'))):
    r = [agg[grp]['by_segment'][b]['pointwise_over_table'] for b in buckets]
    se = [agg[grp]['by_segment'][b]['ratio_se'] for b in buckets]
    sh = [agg[grp]['by_segment'][b]['table_deficit_share'] for b in buckets]
    ax[0].errorbar(x + (i - 1) * 0.08, r, yerr=se, color=C[i], lw=2, marker='o', ms=8, mec='white', mew=2, capsize=0, label=lab)
    ax[1].bar(x + (i - 1) * 0.27, sh, width=0.25, color=C[i], label=lab)
ax[0].axhline(1, color=AX, lw=1); ax[0].set_xticks(x); ax[0].set_xticklabels(labs)
ax[0].set_xlabel('distance from the camera point v1 to the next surface v2'); ax[0].set_ylabel('pointwise / table (camera events 3-6)')
ax[0].legend(); ax[0].set_title('Pointwise radiance leaving v2 toward v1, relative to the D6 table value', fontsize=9)
ax[1].axhline(0, color=AX, lw=1); ax[1].set_xticks(x); ax[1].set_xticklabels(labs); ax[1].set_ylabel("share of the group's table deficit")
ax[1].legend(); ax[1].set_title('Where the deficit comes from (crease groups: 92-94 % from v2 within 10 cm)', fontsize=9)
fig.suptitle('Table deficit by v1-v2 distance (fresh seeds, 1,024 spp per pixel, SE over 16 launches)', fontsize=10)
fig.tight_layout(); p = 'living_room_3_sofa_crease_pointwise_over_table_by_v1_v2_distance.png'; fig.savefig(out / p, dpi=110); plt.close(fig)
files[p] = 'Pointwise / table ratio and deficit share by v1-v2 segment length (diag_crease.py).'

# 4. spatial vs angular averaging (diag_split114d)
est = [('E', 'exact point, exact direction'), ('A', 'exact point, direction averaged over the bin'),
       ('S', 'point averaged over the 25 cm patch, exact direction'), ('B', 'both averaged (table definition)')]
keys = ['all', '0-0.03', '0.03-0.1', '0.1-0.3', '0.3-inf']; kl = ['all', '< 3 cm', '3-10 cm', '10-30 cm', '> 30 cm']
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
for a, (grp, title) in zip(ax, (('vertical_gap', 'Vertical gap'), ('seat_crease', 'Seat crease'), ('ring_sample', 'Ring sample'))):
    x = np.arange(len(keys))
    for i, (e, lab) in enumerate(est):
        r = [spl[grp][k][e]['ratio_to_table'] for k in keys]; se = [spl[grp][k][e]['se'] for k in keys]
        a.errorbar(x + (i - 1.5) * 0.09, r, yerr=se, color=C[i], lw=2, marker='o', ms=7, mec='white', mew=1.5, capsize=0, label=f'{e}: {lab}')
    a.axhline(1, color=AX, lw=1); a.set_xticks(x); a.set_xticklabels(kl); a.set_title(title, fontsize=10); a.set_xlabel('v1-v2 distance')
ax[0].set_ylabel('one-probe estimate / D6 table (same samples)')
hd, lb = ax[0].get_legend_handles_labels(); fig.legend(hd, lb, ncol=4, loc='lower center', fontsize=9)
fig.suptitle('Averaging the point over the patch (S) reproduces the table; averaging the direction over the bin (A) leaves the exact value (E) unchanged',
             fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1)); p = 'living_room_3_sofa_crease_spatial_vs_angular_averaging_ratio_to_table.png'; fig.savefig(out / p, dpi=110); plt.close(fig)
files[p] = 'E / A / S / B one-probe estimates relative to the D6 table, overall and by v1-v2 distance (diag_split114d.py).'
json.dump({'figures': files, 'residual_scale_abs': float(sc), 'crop_rows_cols': [y0, y1, x0, x1]}, open(out / 'figures.json', 'w'), indent=1)
print(json.dumps(files, indent=1))
