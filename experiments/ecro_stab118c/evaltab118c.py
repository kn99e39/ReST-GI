"""WL118C Stage D held-out table fidelity (BMW27 and LR3), own full-depth targets of the held-out items (validation, and BMW's test).

Per checkpoint (train118c run dir: model.pt, meta.json with k and arm), targets in the run's training unit k (relative metrics are
unit-free; prediction / target is the physical ratio):
  whole / single / global rel L1 and prediction / target; target noise floor (sum |half0 - half1| / 2 / sum target) for each
  component; compensation index (sum|a - t2| + sum|b - th|) / sum|a + b - t| (1 = no cancellation between the paths);
  cell classes (train114c.phys_metrics definitions: SD = structurally dark aux cells, FZ = other zero cells, LP <= per-light 25th
  percentile of positive cells, BR >= 90th, MID): target / prediction / abs-error fractions, rel L1 and bias;
  material groups (aux group / gnames): rel L1 and bias; direction rings (scene86 NZ elevation rings of the 64 bins): rel L1.

    python evaltab118c.py <data_root> <aux.npz> <out.json> <items: val|test|val+test> TAG=RUN_DIR [...]
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118c as TR  # noqa: E402
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
from train114c import cell_classes  # noqa: E402

T, M, DEV = TR.T, TR.M, TR.DEV


class HalfItem:
    def __init__(self, path):
        self.path = str(path)

    def tensors(self):
        z = np.load(self.path)
        g = lambda k: torch.as_tensor(z[k], device=DEV) * TR.K[0]
        return torch.as_tensor(z['s'], device=DEV), (g('f2'), g('f2b')), (g('fhF'), g('fhFb'))


@torch.no_grad()
def evaluate(run_dir, gs, gin, rows, items, sd, group, gnames):
    meta = json.loads((Path(run_dir) / 'meta.json').read_text())
    TR.K[0] = meta['k']
    torch.manual_seed(meta['seed'])
    model = M.ECRO().to(DEV); model.mat_states = rows
    TR.STAB.init_arm(model, meta['arm'])
    model.load_state_dict(torch.load(Path(run_dir) / 'model.pt', map_location=DEV)); model.eval()
    f = TR.factors(model, gin, meta['arm'])
    NZ = M.S.NZ; NPHI = M.S.NPHI
    ring = torch.arange(M.NB, device=DEV) // NPHI
    acc = {k: 0.0 for k in ('ew', 'es', 'eg', 'tw', 'ts', 'tg', 'pw', 'ps', 'pg', 'nw', 'ns', 'ng', 'neg')}
    cat = {c: np.zeros(3) for c in ('SD', 'FZ', 'LP', 'MID', 'BR')}
    G = len(gnames); reg = np.zeros((G, 3)); rg = np.zeros((NZ, 2))
    for it in items:
        s, (t2a, t2b), (tha, thb) = it.tensors()
        t2, th = .5 * (t2a + t2b), .5 * (tha + thb)
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False); p = a + b; t = t2 + th
        acc['neg'] += float((p < 0).sum())
        acc['ew'] += float((p - t).abs().sum()); acc['es'] += float((a - t2).abs().sum()); acc['eg'] += float((b - th).abs().sum())
        acc['tw'] += float(t.sum()); acc['ts'] += float(t2.sum()); acc['tg'] += float(th.sum())
        acc['pw'] += float(p.sum()); acc['ps'] += float(a.sum()); acc['pg'] += float(b.sum())
        acc['nw'] += float(((t2a + tha) - (t2b + thb)).abs().sum()) / 2; acc['ns'] += float((t2a - t2b).abs().sum()) / 2
        acc['ng'] += float((tha - thb).abs().sum()) / 2
        ts, ps, es = t.sum(-1), p.sum(-1), (p - t).abs().sum(-1)
        zero, pos, lo, hi = cell_classes(ts)
        sdm = sd[None].expand_as(ts)
        for c, m in {'SD': zero & sdm, 'FZ': zero & ~sdm, 'LP': lo, 'BR': hi, 'MID': pos & ~lo & ~hi}.items():
            cat[c] += [float(ts[m].sum()), float(ps[m].sum()), float(es[m].sum())]
        gi = group[None].expand(ts.shape[0], -1).reshape(-1)
        for k, src in enumerate((ts.sum(-1), ps.sum(-1), es.sum(-1))):
            reg[:, k] += torch.zeros(G, device=DEV, dtype=torch.float64).index_add_(0, gi, src.reshape(-1).double()).cpu().numpy()
        ri = ring[None, None].expand_as(ts).reshape(-1)
        for k, src in enumerate((ts, es)):
            rg[:, k] += torch.zeros(NZ, device=DEV, dtype=torch.float64).index_add_(0, ri, src.reshape(-1).double()).cpu().numpy()
    tw = acc['tw']
    out = {'arm': meta['arm'], 'seed': meta['seed'], 'k': meta['k'], 'items': len(items),
           'rel_l1': {'whole': acc['ew'] / tw, 'single': acc['es'] / acc['ts'], 'global': acc['eg'] / acc['tg']},
           'pred_over_target': {'whole': acc['pw'] / tw, 'single': acc['ps'] / acc['ts'], 'global': acc['pg'] / acc['tg']},
           'target_noise_floor_rel_l1': {'whole': acc['nw'] / tw, 'single': acc['ns'] / acc['ts'], 'global': acc['ng'] / acc['tg']},
           'compensation_index': (acc['es'] + acc['eg']) / max(acc['ew'], 1e-30), 'negative_outputs': acc['neg'], 'categories': {}, 'groups': {},
           'direction_rings_rel_l1': (rg[:, 1] / np.maximum(rg[:, 0], 1e-30)).tolist(), 'direction_rings_target_share': (rg[:, 0] / rg[:, 0].sum()).tolist()}
    for c, (tt, pp, ee) in cat.items():
        out['categories'][c] = {'target_frac': tt / tw, 'pred_frac': pp / tw, 'abs_err_frac': ee / tw}
        if tt > 0:
            out['categories'][c].update(rel_l1=ee / tt, bias_rel=(pp - tt) / tt)
    for g in range(G):
        out['groups'][gnames[g]] = {'target_frac': reg[g, 0] / tw, 'rel_l1': reg[g, 2] / max(reg[g, 0], 1e-30), 'bias_rel': (reg[g, 1] - reg[g, 0]) / max(reg[g, 0], 1e-30)}
    del model, f
    torch.cuda.empty_cache()
    return out


def main(data, auxp, outp, which, *specs):
    data = Path(data)
    gs, rows = T.geostate(data); gin = T.input_state(gs)
    files = [f for sp in which.split('+') for f in sorted((data / sp).glob('g*.npz'))]      # val | test | val+test
    items = [HalfItem(f) for f in files]
    ax = np.load(auxp)
    sd = torch.as_tensor(ax['sd'], device=DEV); group = torch.as_tensor(ax['group'], device=DEV).long(); gnames = json.loads(str(ax['gnames']))
    res = json.loads(Path(outp).read_text()) if Path(outp).exists() else {}
    res['_items'] = [f.parent.name + '/' + f.name for f in files]
    for spec in specs:
        tag, rd = spec.split('=', 1)
        if tag in res:
            continue
        res[tag] = evaluate(rd, gs, gin, rows, items, sd, group, gnames)
        res[tag]['run_dir'] = rd
        Path(outp).write_text(json.dumps(res, indent=1))
        print('EVAL', tag, json.dumps({k: res[tag][k] for k in ('rel_l1', 'pred_over_target', 'compensation_index')}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
