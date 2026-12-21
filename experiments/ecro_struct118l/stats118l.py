"""WL118L model-free target statistics of one arm (validation halves only; no model, no training).

Per validation item (4 lights, halves h0 / h1 of 128 spp each, single = f2, global = fhF, as the WL118C trainer reads them):
  gamma_star        VDEN OWN loss-optimal common scale of the unbiased predictor p = h0 against t = h1 (WL118C bias118c,
                    train118c.scale_stats, den from t = h1, g = 0.5). PRIMARY statistic: median over items.
  gamma_star_bin    the same with p = per-(light, patch, channel) bin mean of h0 broadcast over the 64 bins
  own_half / own_zero   the three OWN terms (whole, single, global) at p = h0 and at p = 0 (WL118C noise118c)
  rel_l1_half       sum |h0 - h1| / sum |h1| for whole / single / global
  bin_cv            in-patch across-bin coefficient of variation of the half mean (h0 + h1) / 2, per (light, patch, channel) with
                    a positive bin mean; also of one half (128 spp)
  top_share         energy concentration with independent selection: per light, the top 0.1 % (and 1 %) of (patch, bin)
                    slots ranked on h0 energy (channel sum), their share of h1 energy
  single_share, zero_cell_fraction, light_energy (sum of the half-mean target per light)

    python stats118l.py <arm> <arm_root> <out.json>
"""
import json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_stab118c'))
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
from loss114c import own_den, own_losses  # noqa: E402
from train118c import scale_stats  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
G = 0.5
TOPS = (0.001, 0.01)


def q(x, qs=(.1, .5, .9)):
    x = x.detach().double().reshape(-1)
    if x.numel() == 0:
        return [float('nan')] * len(qs)
    if x.numel() > 4_000_000:
        x = x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[:4_000_000].to(x.device)]
    return [float(x.quantile(v)) for v in qs]


def top_share(e0, e1, frac):
    """e0, e1: [L, S] slot energies of two independent halves; per light share of e1 in the top-frac slots of e0."""
    out = []
    for l in range(e0.shape[0]):
        k = max(1, int(round(frac * e0.shape[1])))
        idx = torch.topk(e0[l], k).indices
        tot = float(e1[l].sum())
        out.append(float(e1[l, idx].sum()) / tot if tot > 0 else float('nan'))
    return out


def bin_cv(t):
    mu, sd = t.mean(2), t.std(2)
    ok = mu > 0
    return (sd[ok] / mu[ok]).reshape(-1)


@torch.no_grad()
def item_stats(z):
    g = lambda k: torch.as_tensor(z[k], device=DEV).double()
    a0, b0, a1, b1 = g('f2'), g('fhF'), g('f2b'), g('fhFb')
    den = own_den(a1 + b1, G)
    r = {}
    r['gamma_star'] = scale_stats(a0, b0, a1, b1, den)['gamma_star']
    r['gamma_star_bin'] = scale_stats(a0.mean(2, keepdim=True).expand_as(a0), b0.mean(2, keepdim=True).expand_as(b0), a1, b1, den)['gamma_star']
    r['own_half'] = [float(x) for x in own_losses(a0, b0, a1, b1, G)[0]]
    r['own_zero'] = [float(x) for x in own_losses(torch.zeros_like(a1), torch.zeros_like(b1), a1, b1, G)[0]]
    w0, w1 = a0 + b0, a1 + b1
    r['rel_l1_half'] = [float((w0 - w1).abs().sum() / w1.abs().sum().clamp_min(1e-300)),
                        float((a0 - a1).abs().sum() / a1.abs().sum().clamp_min(1e-300)),
                        float((b0 - b1).abs().sum() / b1.abs().sum().clamp_min(1e-300))]
    tm = .5 * (w0 + w1)
    e0, e1 = w0.sum(-1).reshape(w0.shape[0], -1), w1.sum(-1).reshape(w1.shape[0], -1)
    r['top_share'] = {str(f): top_share(e0, e1, f) for f in TOPS}
    r['single_share'] = float((a0 + a1).sum() / (w0 + w1).sum().clamp_min(1e-300))
    r['zero_cell_fraction'] = float((tm.sum(-1) <= 0).double().mean())
    r['light_energy'] = [float(x) for x in tm.sum((1, 2, 3))]
    return r, bin_cv(tm), bin_cv(w1)


def main(arm, root, out):
    files = sorted((Path(root) / 'val').glob('g[0-9][0-9][0-9].npz'))
    assert files, 'no validation items'
    rows, cvm, cvh = [], [], []
    for f in files:
        r, c1, c2 = item_stats(np.load(f))
        r['item'] = f.name; rows.append(r); cvm.append(c1.cpu()); cvh.append(c2.cpu())
    med = lambda fn: float(np.median([fn(r) for r in rows]))
    allv = lambda k: [x for r in rows for x in r['top_share'][k]]
    res = {'arm': arm, 'items': len(rows), 'dev': bool(os.environ.get('STRUCT118L_DEV') or os.environ.get('STRUCT118L_PROBE')),
           'median_gamma_star': med(lambda r: r['gamma_star']), 'median_gamma_star_bin': med(lambda r: r['gamma_star_bin']),
           'median_own_half': [med(lambda r: r['own_half'][i]) for i in range(3)],
           'median_own_zero': [med(lambda r: r['own_zero'][i]) for i in range(3)],
           'median_own_half_over_zero': [med(lambda r: r['own_half'][i] / max(r['own_zero'][i], 1e-300)) for i in range(3)],
           'median_rel_l1_half': [med(lambda r: r['rel_l1_half'][i]) for i in range(3)],
           'bin_cv_q_halfmean': q(torch.cat(cvm)), 'bin_cv_q_onehalf': q(torch.cat(cvh)),
           'top_share_median': {k: float(np.nanmedian(allv(k))) for k in map(str, TOPS)},
           'median_single_share': med(lambda r: r['single_share']), 'median_zero_cell_fraction': med(lambda r: r['zero_cell_fraction']),
           'median_light_energy': float(np.median([x for r in rows for x in r['light_energy']])),
           'terms': ['whole', 'single', 'global'], 'rows': rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
