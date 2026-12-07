"""WL118C Stage A2: static scene / target / initial-model statistics, BMW27 vs LR3 (no training; observational).

Per scene (geometry of the dataset, all used training items, target unit k as given):
  geometry   N, total area, generator inputs (centre x 0.5 RMS, log-area input mean / std, openness 1 - sum_j F_ij), form-factor row
             sums, relation degree (distinct hit patches per patch), missing-ray fraction
  targets    zero-cell fraction ((l, n, d) channel-summed), patches zero in every bin of every item, single / global share, patch-mean
             distribution relative to the light-table mean, OWN weight 1 / den^2 concentration (top 1 % / 10 % cells), in-patch bin
             variation (coefficient of variation over the 64 bins)
  init model (seed 10202 initial ECRO, train114c init order) per-path log10(prediction / target) per (l, n, c) patch mean
             (quantiles), share of the initial OWN loss from patches over-predicted > 10x, loss-optimal scales gamma* / alpha* / beta*

    python stats118c.py <scene> <data_root> <k> <out.json> [n_items|all]
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118c as TR  # noqa: E402

T, M, DEV = TR.T, TR.M, TR.DEV
from loss114c import own_losses  # noqa: E402


def q(x, qs=(.01, .1, .5, .9, .99)):
    x = x.detach().double().reshape(-1)
    if x.numel() > 2_000_000:
        x = x[torch.randperm(x.numel(), generator=torch.Generator(device='cpu').manual_seed(0)).to(x.device)[:2_000_000]]
    return [float(x.quantile(v)) for v in qs]


@torch.no_grad()
def main(scene, root, k, out, n_items='all'):
    root = Path(root); TR.K[0] = float(k)
    torch.manual_seed(10202); np.random.seed(10202)
    gs, rows = T.geostate(root); gin = T.input_state(gs)
    files = sorted((root / 'train').glob('g*.npz'))
    if n_items != 'all':
        files = files[:int(n_items)]
    model = M.ECRO().to(DEV); model.mat_states = rows
    N = gs.N
    Ft = model.form_factors(gs)
    rs = Ft.sum(1)
    deg = (Ft > 0).sum(1).double()
    res = {'scene': scene, 'k': float(k), 'items': len(files), 'N': N, 'total_area': float(gs.area.double().sum()),
           'area_q': q(gs.area), 'log_area_input_mean_std': [float((torch.log(gs.area) + 3).mean()), float((torch.log(gs.area) + 3).std())],
           'cen_input_rms': float((gs.cen * .5).pow(2).mean().sqrt()), 'openness_q': q(1 - rs), 'openness_mean': float((1 - rs).mean()),
           'ff_rowsum_mean': float(rs.mean()), 'relation_degree_q': q(deg), 'missing_ray_fraction': float((gs.hit < 0).double().mean())}
    rec = {}
    f = TR.factors(model, gin, 'base', rec)
    res['init_trunk'] = {k_: v for k_, v in rec.items() if not k_.startswith('pre_')}
    res['init_pre'] = {k_: v for k_, v in rec.items() if k_.startswith('pre_')}
    zc = tot = 0; sh2 = sth = 0.0
    pmean, wtop1, wtop10, cv, lr_s, lr_g, over_share = [], [], [], [], [], [], []
    A = dict(AA=0., BB=0., AB=0., AT=0., BT=0., AT2=0., BTH=0.); cnt = 0
    patch_zero = None
    for p in files:
        s, t2, th = TR.LazyItem(p).tensors()
        t = t2 + th
        ts = t.sum(-1)
        zc += int((ts <= 0).sum()); tot += ts.numel()
        pz = (t.sum((2, 3)) <= 0).all(0)
        patch_zero = pz if patch_zero is None else (patch_zero & pz)
        sh2 += float(t2.double().sum()); sth += float(th.double().sum())
        den = t.mean(2, keepdim=True) + .5 * t.mean(dim=(1, 2, 3), keepdim=True)
        lm = t.mean(dim=(1, 2, 3), keepdim=True)
        pmean.append((t.mean(2) / lm[:, :, 0]).reshape(-1))
        w = (1.0 / den ** 2).expand_as(t).reshape(-1).double()
        ws = w.sort(descending=True).values; W = float(ws.sum())
        wtop1.append(float(ws[:max(1, len(ws) // 100)].sum()) / W); wtop10.append(float(ws[:max(1, len(ws) // 10)].sum()) / W)
        mu = t.mean(2); sd = t.std(2)
        okp = mu > 0
        cv.append((sd[okp] / mu[okp]).reshape(-1))
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        m2, mh = t2.mean(2), th.mean(2); ma, mb = a.mean(2), b.mean(2)
        lr_s.append(torch.log10(ma[m2 > 0] / m2[m2 > 0]).reshape(-1)); lr_g.append(torch.log10(mb[mh > 0] / mh[mh > 0]).reshape(-1))
        r = ((a + b - t) / den) ** 2
        over = ((a + b).mean(2, keepdim=True) > 10 * t.mean(2, keepdim=True)).expand_as(r)
        over_share.append(float((r * over).sum() / r.sum()))
        Aa, Bb, Tt, T2, TH = a / den, b / den, t / den, t2 / den, th / den
        for k_, v in (('AA', Aa * Aa), ('BB', Bb * Bb), ('AB', Aa * Bb), ('AT', Aa * Tt), ('BT', Bb * Tt), ('AT2', Aa * T2), ('BTH', Bb * TH)):
            A[k_] += float(v.double().sum())
        cnt += Aa.numel()
    for k_ in A:
        A[k_] /= cnt
    gam = (A['AT'] + A['BT'] + A['AT2'] + A['BTH']) / (2 * A['AA'] + 2 * A['BB'] + 2 * A['AB'])
    det = 4 * A['AA'] * A['BB'] - A['AB'] ** 2
    al = (2 * A['BB'] * (A['AT'] + A['AT2']) - A['AB'] * (A['BT'] + A['BTH'])) / det
    be = (2 * A['AA'] * (A['BT'] + A['BTH']) - A['AB'] * (A['AT'] + A['AT2'])) / det
    res.update({'zero_cell_fraction': zc / tot, 'patch_zero_all_items_fraction': float(patch_zero.double().mean()),
                'single_share_of_target': sh2 / (sh2 + sth), 'patch_mean_over_light_mean_q': q(torch.cat(pmean)),
                'own_weight_share_top1pct_cells': float(np.mean(wtop1)), 'own_weight_share_top10pct_cells': float(np.mean(wtop10)),
                'in_patch_bin_cv_q': q(torch.cat(cv)), 'init_log10_pred_over_target_single_q': q(torch.cat(lr_s)),
                'init_log10_pred_over_target_global_q': q(torch.cat(lr_g)), 'init_loss_share_overpredicted_10x': float(np.mean(over_share)),
                'init_scale_star_all_items': {'gamma': gam, 'alpha_single': al, 'beta_global': be}})
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k_: v for k_, v in res.items() if not isinstance(v, dict)}, indent=0)[:3000], flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
