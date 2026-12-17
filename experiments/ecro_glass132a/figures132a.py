"""WL132A figures (CPU): H2 frame vs path-traced reference, absolute error on one scale, and the learned light alone.
  python figures132a.py FRAMES OUT"""
import hashlib
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FR, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ERR, GAIN = 0.25, 8.0
ldr = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)
rows, man = [], {}
for i in range(6):
    r, h = np.load(FR / f'ref_{i:02d}.npz'), np.load(FR / f'h2_{i:02d}.npz')
    rd = r['EMIT'] + r['e1'] + r['e2']; rh = sum(r[k] for k in ('h', 'c7_12', 'c13_24', 'c25_48', 'c49_96'))
    hd = h['EMIT'] + h['E1'] + h['E2']; hh = h['HIGH_single'] + h['HIGH_tail']
    R, H = rd + rh, hd + hh
    err = np.abs(ldr(H) - ldr(R)).mean(-1)
    m = {'camera': i + 1, 'ldr_rmse_full': float(np.sqrt(((ldr(H) - ldr(R)) ** 2).mean())), 'learned_light_share_of_reference': float(rh.sum() / R.sum()),
         'learned_light_h2_over_reference': float(hh.sum() / rh.sum()), 'learned_light_rel_l1': float(np.abs(hh - rh).sum() / rh.sum())}
    man[f'camera_{i + 1}'] = m; rows.append((R, H, err, rh, hh, m))
    plt.imsave(OUT / f'camera_{i + 1}_h2.png', ldr(H)); plt.imsave(OUT / f'camera_{i + 1}_reference.png', ldr(R))


def sheet(name, items, title):
    fig, ax = plt.subplots(len(items), 5, figsize=(25, 3.15 * len(items) + 1.3), constrained_layout=True, squeeze=False)
    for a, (R, H, err, rh, hh, m) in zip(ax, items):
        for x, im in zip(a, (ldr(R), ldr(H), None, ldr(GAIN * rh), ldr(GAIN * hh))):
            if im is not None:
                x.imshow(im)
            x.set_xticks([]); x.set_yticks([])
        e = a[2].imshow(err, vmin=0, vmax=ERR, cmap='magma')
        a[0].set_ylabel(f"Camera {m['camera']}", fontsize=14)
        a[2].set_xlabel(f"display RMSE {m['ldr_rmse_full']:.4f}", fontsize=12)
        a[3].set_xlabel(f"{100 * m['learned_light_share_of_reference']:.1f} % of the image's light", fontsize=12)
        a[4].set_xlabel(f"{100 * m['learned_light_h2_over_reference']:.1f} % of the reference amount", fontsize=12)
    for x, t in zip(ax[0], ('Path-traced reference, 4,096 spp', 'H2 (training stopped at step 1,075)', 'Absolute error (display units)',
                            f'Light from bounce 3 on, reference (x{GAIN:g})', f'Light from bounce 3 on, H2 (x{GAIN:g})')):
        x.set_title(t, fontsize=14)
    fig.colorbar(e, ax=ax[:, 2], location='bottom', shrink=.8, aspect=40)
    fig.suptitle(title + '\n', fontsize=16); fig.savefig(OUT / name, dpi=75 if len(items) > 1 else 95, bbox_inches='tight'); plt.close(fig)


T = 'BMW27 with glass, H2 seed 13201: the learned part collapsed; bounces 1 and 2 are ray traced, not learned'
sheet('all_cameras_comparison.png', rows, T)
for x in rows:
    sheet(f"camera_{x[5]['camera']}_comparison.png", [x], T)
man['sources_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FR.glob('*.npz'))}
(OUT / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n')
for k in list(man)[:6]:
    print(man[k])
