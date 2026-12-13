"""WL128 development (non-evidence): oracle smoke run per fixture at the D01 fixed light; receiver previews for placement."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import optics128 as O
import scene128 as S
import oracle128 as OR

OUT = Path(__file__).resolve().parents[2] / 'results' / 'opt128' / 'dev' / 'place'
OUT.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 23
names = sys.argv[2].split(',') if len(sys.argv) > 2 else ['SPH', 'RSPH', 'SLAB', 'PRISM']
rep = {}
for name in names:
    pl = S.placement(name)
    assert S.domain_in_room(pl), name
    r = OR.run(pl, S.FIX_LIGHT, n, seed=900 + len(rep))
    m = r['maps'].sum(0)
    fam = {S.FAMS[k]: m[k].sum(0).cpu().numpy().tolist() for k in range(S.NFAM)}
    fam['TIR'] = m[S.NFAM].sum(0).cpu().numpy().tolist()
    kf = r['kflux'][:, 1].cpu().numpy()
    rep[name] = {'seconds': r['seconds'], 'closure': r['closure'], 'ledger': r['ledger'], 'fam_flux_G': fam,
                 'k_share_G': (kf / kf.sum()).round(5).tolist()[:12]}
    print(name, json.dumps({k: rep[name][k] for k in ('seconds', 'closure')}), {k: round(v[1], 5) for k, v in fam.items()},
          'k-share', rep[name]['k_share_G'][:8], flush=True)
    tot = m[:S.NFAM].sum(0)
    fig, ax = plt.subplots(1, 5, figsize=(25, 5))
    for fc in range(5):
        x = S.face_view(tot, fc).sum(-1).cpu().numpy() / S.HB_R ** 2
        ax[fc].imshow(np.log10(x + 1e-3), origin='lower', vmin=-3, vmax=2, cmap='magma')
        ax[fc].set_title(f'{name} {["floor", "back", "left", "right", "ceiling"][fc]} log10 E')
    fig.savefig(OUT / f'{name}_faces.png', dpi=60); plt.close(fig)
json.dump(rep, open(OUT / 'smoke.json', 'w'), indent=1)
