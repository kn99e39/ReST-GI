"""WL118D checkpoint evaluation against targets with two independent halves (GPU, no training).

Target sets are directories in the validation format (geometry.npz + val/g###.npz with s, f2, fhF, f2b, fhFb; t = mean of the
halves): A3 EVAL items (train lights, 2 x 512 spp), the A1 dev set (val g000-g003 lights, 2 x 2,048 spp from the even / odd
replicas), the WL118C validation items (2 x 128 spp), held-out items.

Per component c (whole = single + global, single, global), pooled over all lights of the set:
  rel_l1           sum |p - t| / sum t                        (t = mean of halves; includes target noise)
  floor            sum |h0 - h1| / 2 / sum t                  (WL118C F_c: the noise level of the comparison, not a floor of p)
  progress_thr     (1 + floor) / 2                            (WL118C C4 threshold form)
  pred_over_target sum p / sum t
  nc_rel_rmse      sqrt(max(sum[(p - t)^2 - (h0 - h1)^2 / 4], 0) / sum t^2)   noise-corrected systematic relative RMS error
  noise_rel_rmse   sqrt(sum (h0 - h1)^2 / 4 / sum t^2)        (the variance of t that nc_rel_rmse removes)
Cell classes on the whole component (channel-summed, per (light, patch, bin)), SELECTED ON HALF 0 AND SCORED ON HALF 1 (no
selection bias): concentrated = top 1 % of h0 per light; low_positive = h0 > 0 and <= the per-light 25th percentile of positive
h0; zero = h0 = 0 and h1 = 0: prediction energy share. Concentrated / low-positive report p / h1 and rel L1 vs h1 (and h1 / h0
as the selection-regression reference: the share of the selected h0 energy that persists in the independent half).

    python eval118d.py <set_dir> <out_json> TAG=CKPT [...]        CKPT = a train118c run dir (model.pt) or a ckpt_XXXXX.pt
"""
import json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_stab118c'))
import train118c as TR  # noqa: E402

T, M, DEV = TR.T, TR.M, TR.DEV


def load_model(ck, rows):
    ck = Path(ck)
    if ck.is_dir():
        meta = json.loads((ck / 'meta.json').read_text()); sd = torch.load(ck / 'model.pt', map_location=DEV); step = 'final'
    else:
        meta = json.loads((ck.parent / 'meta.json').read_text()); st = torch.load(ck, map_location=DEV, weights_only=False)
        sd = st['model']; step = st['step']
    torch.manual_seed(meta['seed'])
    model = M.ECRO().to(DEV); model.mat_states = rows
    TR.STAB.init_arm(model, meta['arm'])
    model.load_state_dict(sd); model.eval()
    return model, meta, step


def items(set_dir):
    for f in sorted((Path(set_dir) / 'val').glob('g*.npz')):
        z = np.load(f)
        yield f.name, z['s'], (z['f2'], z['fhF']), (z['f2b'], z['fhFb'])


@torch.no_grad()
def evaluate(model, meta, gs, gin, set_dir):
    f = TR.factors(model, gin, meta['arm'])
    k = meta['k']
    acc = {c: np.zeros(7) for c in ('whole', 'single', 'global')}     # sum|p-t|, sum t, sum|h0-h1|/2, sum p, sum (p-t)^2, sum (h0-h1)^2/4, sum t^2
    cls = {'concentrated': np.zeros(4), 'low_positive': np.zeros(4)}  # sum p, sum h1, sum |p - h1|, sum h0
    zero_p = 0.0; tot_p = 0.0
    for name, s, h0, h1 in items(set_dir):
        s_ = torch.as_tensor(s, device=DEV)
        a = model.apply(f, gs, s_, use_global=False) / k; b = model.apply(f, gs, s_, use_single=False) / k
        pr = {'single': a, 'global': b, 'whole': a + b}
        H0 = {'single': torch.as_tensor(h0[0], device=DEV), 'global': torch.as_tensor(h0[1], device=DEV)}
        H1 = {'single': torch.as_tensor(h1[0], device=DEV), 'global': torch.as_tensor(h1[1], device=DEV)}
        H0['whole'] = H0['single'] + H0['global']; H1['whole'] = H1['single'] + H1['global']
        for c in acc:
            p, x0, x1 = pr[c].double(), H0[c].double(), H1[c].double(); t = .5 * (x0 + x1)
            acc[c] += [float((p - t).abs().sum()), float(t.sum()), float((x0 - x1).abs().sum() / 2), float(p.sum()),
                       float(((p - t) ** 2).sum()), float(((x0 - x1) ** 2).sum() / 4), float((t ** 2).sum())]
        p, x0, x1 = (pr['whole'].double().sum(-1), H0['whole'].double().sum(-1), H1['whole'].double().sum(-1))   # (L, N, D)
        for l in range(p.shape[0]):
            v0 = x0[l].reshape(-1); v1 = x1[l].reshape(-1); pv = p[l].reshape(-1)
            n_top = max(1, int(0.01 * v0.numel()))
            top = torch.topk(v0, n_top).indices
            pos = v0 > 0
            q25 = torch.quantile(v0[pos].float(), 0.25).double() if pos.any() else torch.tensor(0.0, device=DEV, dtype=torch.float64)
            low = pos & (v0 <= q25)
            for nm, idx in (('concentrated', top), ('low_positive', low)):
                cls[nm] += [float(pv[idx].sum()), float(v1[idx].sum()), float((pv[idx] - v1[idx]).abs().sum()), float(v0[idx].sum())]
            z = (v0 == 0) & (v1 == 0)
            zero_p += float(pv[z].sum()); tot_p += float(pv.sum())
    out = {}
    for c, v in acc.items():
        fl = v[2] / max(v[1], 1e-300)
        out[c] = {'rel_l1': v[0] / max(v[1], 1e-300), 'floor': fl, 'progress_thr': (1 + fl) / 2, 'pred_over_target': v[3] / max(v[1], 1e-300),
                  # noise-corrected numerator AND denominator: sum t^2 - sum (h0 - h1)^2 / 4 estimates sum E[t]^2
                  'nc_rel_rmse': float(np.sqrt(max(v[4] - v[5], 0) / max(v[6] - v[5], 1e-300))), 'noise_rel_rmse': float(np.sqrt(v[5] / max(v[6], 1e-300))),
                  'raw_rel_rmse': float(np.sqrt(v[4] / max(v[6], 1e-300)))}
    for nm, v in cls.items():
        out[nm] = {'pred_over_h1': v[0] / max(v[1], 1e-300), 'rel_l1_vs_h1': v[2] / max(v[1], 1e-300), 'h1_over_h0': v[1] / max(v[3], 1e-300)}
    out['zero_cells_pred_energy_share'] = zero_p / max(tot_p, 1e-300)
    return out


def main(set_dir, out_json, *specs):
    gs, rows = T.geostate(Path(set_dir)); gin = T.input_state(gs)
    res = json.loads(Path(out_json).read_text()) if Path(out_json).exists() else {}
    for spec in specs:
        tag, ck = spec.split('=', 1)
        if tag in res:
            continue
        model, meta, step = load_model(ck, rows)
        r = evaluate(model, meta, gs, gin, set_dir)
        res[tag] = {'checkpoint': ck, 'step': step, 'loss_arm': meta['loss_arm'], 'seed': meta['seed'], 'k': meta['k'], **r}
        print('EVAL', tag, json.dumps({c: [round(r[c]['rel_l1'], 4), round(r[c]['pred_over_target'], 3), round(r[c]['nc_rel_rmse'], 4)] for c in ('whole', 'single', 'global')}), flush=True)
        Path(out_json).write_text(json.dumps(res, indent=1))
        del model
        torch.cuda.empty_cache()
    print('EVAL_DONE', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
