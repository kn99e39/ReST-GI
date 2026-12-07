"""WL118C Stage A2: does the VDEN OWN loss itself prefer under-prediction of an UNBIASED estimate of the target? (no model)

For every validation item with independent halves h0, h1 (N spp each): prediction p = h0 (unbiased estimate of the expectation,
independent of h1) and p_bin = per-(light, patch, channel) bin mean of h0 broadcast over the 64 bins (a smoother unbiased estimate of
the patch level), target = h1. Reports the OWN-loss-optimal common scale gamma* (as train118c.scale_stats) and the loss at scales
{1, 0.3, 0.1, 0.03, 0.01, 0}. An unbiased loss has gamma* ~ 1 for an unbiased, independent predictor whose noise is small; gamma* << 1
means the loss's own weighting (denominator from the noisy target sample) pulls predictions of the expectation down.
Also the same with the den computed from h0 + h1 averaged ('den from an independent / pooled sample') for contrast.

    python bias118c.py <scene> <data_root> <out.json>
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
from loss114c import own_den  # noqa: E402
from train118c import scale_stats  # noqa: E402


def own(a, b, t2, th, den):
    t = t2 + th
    return float((((a + b - t) / den) ** 2).mean() + (((a - t2) / den) ** 2).mean() + (((b - th) / den) ** 2).mean())


@torch.no_grad()
def main(scene, root, out):
    files = sorted((Path(root) / 'val').glob('g*.npz'))
    rows = []
    for f in files:
        z = np.load(f)
        g = lambda k: torch.as_tensor(z[k], device='cuda').double()
        a0, b0, a1, b1 = g('f2'), g('fhF'), g('f2b'), g('fhFb')
        r = {'item': f.name}
        for name, (pa, pb) in {'p_h0': (a0, b0), 'p_h0_binmean': (a0.mean(2, keepdim=True).expand_as(a0), b0.mean(2, keepdim=True).expand_as(b0))}.items():
            den = own_den(a1 + b1, 0.5)
            r[name] = {'gamma_star': scale_stats(pa, pb, a1, b1, den)['gamma_star'],
                       'loss_at_scale': {str(c): own(c * pa, c * pb, a1, b1, den) for c in (1, .3, .1, .03, .01, 0)}}
            denp = own_den(.5 * (a0 + b0 + a1 + b1), 0.5)
            r[name]['gamma_star_den_pooled'] = scale_stats(pa, pb, a1, b1, denp)['gamma_star']
        rows.append(r)
    med = lambda f_: float(np.median([f_(r) for r in rows]))
    res = {'scene': scene, 'items': len(rows)}
    for name in ('p_h0', 'p_h0_binmean'):
        res[name] = {'median_gamma_star': med(lambda r: r[name]['gamma_star']), 'median_gamma_star_den_pooled': med(lambda r: r[name]['gamma_star_den_pooled']),
                     'median_loss_at_scale': {c: med(lambda r: r[name]['loss_at_scale'][c]) for c in ('1', '0.3', '0.1', '0.03', '0.01', '0')}}
    res['rows'] = rows
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}))


if __name__ == '__main__':
    main(*sys.argv[1:])
