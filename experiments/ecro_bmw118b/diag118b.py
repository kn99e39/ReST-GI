"""WL118B collapse attribution at initialization (no training): where does the OWN loss / gradient of the seeded initial
ECRO come from, on BMW27 (k-calibrated targets, as train118b) and on LR3 (WL114A primary data, k = 1, the historical run)?

Per item (first n train items) and per cell class / patch group:
  loss share        share of the whole-term OWN loss ((a + b - t) / den)^2
  over / under      share of the loss in cells with prediction > target / < target
  concentration     share of the loss carried by the top 1 % / 0.1 % (light, patch) rows
  bias push         d loss_group / d (final-layer bias of head c, a, Q, P), summed over the bias vector: > 0 means the
                    group pushes that head's softplus pre-activation DOWN under gradient descent
Groups: BMW aux118b groups (+ 'emitter' = the black light quad), and target classes zero / positive for both scenes.

    python diag118b.py <bmw_data_root> <bmw_aux.npz> <lr3_data_root> <out.json> [n_items]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118b as W  # noqa: E402

T, M, DEV = W.T, W.M, W.DEV
from loss114c import own_den  # noqa: E402


def init_model(root):
    torch.manual_seed(W.SEED); np.random.seed(W.SEED)
    gs, rows = T.geostate(Path(root)); gin = T.input_state(gs)
    model = M.ECRO().to(DEV); model.mat_states = rows
    return model, gs, gin


def analyse(root, k, groups, n_items):
    W.K[0] = k
    model, gs, gin = init_model(root)
    biases = {h: getattr(model, 'head_' + h)[-1].bias for h in 'caQP'}
    files = sorted((Path(root) / 'train').glob('g*.npz'))[:n_items]
    acc = {}

    def add(key, v):
        acc[key] = acc.get(key, 0.0) + float(v)

    for p in files:
        s, t2, th = W.LazyItem(p, 'F').tensors()
        f = model.factors(gin)
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        t = t2 + th
        den = own_den(t, 0.5)
        r = ((a + b - t) / den) ** 2                       # [L, N, NB, C]
        tot = r.sum()
        rows = r.sum((2, 3)).flatten()                      # (light, patch)
        srt = rows.sort(descending=True).values
        add('top1pct', srt[: max(1, len(srt) // 100)].sum() / tot)
        add('top01pct', srt[: max(1, len(srt) // 1000)].sum() / tot)
        over = (a + b > t)
        add('over', (r * over).sum() / tot); add('under', (r * ~over).sum() / tot)
        zero = (t.sum((2, 3), keepdim=True) == 0).expand_as(r)
        add('pred_over_target', (a + b).sum() / t.sum())
        masks = {'class:zero_target': zero, 'class:positive_target': ~zero}
        for gname, gm in groups.items():
            masks['group:' + gname] = torch.as_tensor(gm, device=DEV).view(1, -1, 1, 1).expand_as(r)
        for name, m in masks.items():
            add(f'{name}|loss_share', (r * m).sum() / tot)
            lg = (r * m).sum() / r.numel()
            g = torch.autograd.grad(lg, list(biases.values()), retain_graph=True)
            for h, gh in zip(biases, g):
                add(f'{name}|bias_push_{h}', gh.sum())
        del f, a, b, r
        torch.cuda.empty_cache()
    return {kk: v / len(files) if not kk.split('|')[-1].startswith('bias_push') else v / len(files) for kk, v in acc.items()}


def main(bmw_root, bmw_aux, lr3_root, out, n_items=12):
    n_items = int(n_items)
    k = json.loads((Path(bmw_root).parent / 'train' / 'calibration118b.json').read_text())['k'] \
        if (Path(bmw_root).parent / 'train' / 'calibration118b.json').exists() else None
    if k is None:
        k, _ = W.calibrate(Path(bmw_root))
    ax = np.load(bmw_aux)
    names = json.loads(str(ax['gnames']))
    groups = {n: ax['group'] == i for i, n in enumerate(names)}
    groups['emitter'] = W.structural_zero(bmw_root)
    res = {'bmw': {'k': k, 'n_items': n_items, **analyse(bmw_root, k, groups, n_items)},
           'lr3': {'k': 1.0, 'n_items': n_items, **analyse(lr3_root, 1.0, {}, n_items)}}
    Path(out).write_text(json.dumps(res, indent=1))
    for sc in res:
        print(sc, json.dumps({kk: round(v, 4) for kk, v in res[sc].items() if isinstance(v, float)}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
