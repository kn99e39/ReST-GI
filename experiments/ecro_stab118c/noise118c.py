"""WL118C Stage A2: OWN-loss noise floor of the targets (observational; validation halves are read only for their target noise, no model).

For every validation item (two independent halves h0, h1 of N spp each) and the VDEN OWN loss (g = 0.5):
  L_half      = OWN(pred = h0 components, target = h1 components)         (two noisy estimates: ~ 2 x the noise of an N-spp target)
  L_zero      = OWN(pred = 0, target = h1)                                  (the zero-output loss)
  floor_64spp = L_half / 2 x (N / 64)   estimate of the irreducible OWN loss of a perfect model against one 64-spp training item
Reported per scene: median over items of L_half, L_zero, floor_64spp / L_zero.

    python noise118c.py <scene> <data_root> <out.json>
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
from loss114c import own_losses  # noqa: E402


@torch.no_grad()
def main(scene, root, out, spp_half=128):
    files = sorted((Path(root) / 'val').glob('g*.npz'))
    rows = []
    for f in files:
        z = np.load(f)
        g = lambda k: torch.as_tensor(z[k], device='cuda').double()
        a0, b0, a1, b1 = g('f2'), g('fhF'), g('f2b'), g('fhFb')
        Lh = [float(x) for x in own_losses(a0, b0, a1, b1, 0.5)[0]]
        Lz = [float(x) for x in own_losses(torch.zeros_like(a1), torch.zeros_like(b1), a1, b1, 0.5)[0]]
        rows.append({'item': f.name, 'L_half': Lh, 'L_zero': Lz,
                     'floor64_over_zero': [lh / 2 * (spp_half / 64) / max(lz, 1e-30) for lh, lz in zip(Lh, Lz)]})
    med = lambda k, i: float(np.median([r[k][i] for r in rows]))
    res = {'scene': scene, 'items': len(rows), 'terms': ['whole', 'single', 'global'],
           'median_L_half': [med('L_half', i) for i in range(3)], 'median_L_zero': [med('L_zero', i) for i in range(3)],
           'median_floor64_over_zero': [med('floor64_over_zero', i) for i in range(3)], 'rows': rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}))


if __name__ == '__main__':
    main(*sys.argv[1:])
