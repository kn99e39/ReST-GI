"""WL114B diagnostic (follow-up of WL114A; not evidence for any architecture, nothing adopted): why ECRO training on the LR3 dataset
collapses to a zero output during / right after the warm-up.

Every run reproduces the frozen WL114A / train102 recipe step by step (same seeding and RNG call order: torch.manual_seed, np seed,
model construction, Adam, item permutation rng; OWN loss; cosine schedule with warm-up; clip 10) and changes AT MOST ONE variable:
  V0    original
  VEPS  Adam eps 1e-8 -> 1e-16        (tests: updates stall because gradients fall below Adam's eps)
  VLR   peak learning rate 1e-3 -> 3e-4
  VWU   warm-up 500 -> 2,000 steps
  VDEN  OWN denominator global floor 0.05 -> 0.5 x the item's global target mean (tests: low-target patches dominate the loss)
  VZERO cells whose target (single + global) is exactly 0 are excluded from the three loss means (tests: the structurally dark,
        exactly-zero-target cells - 35-45 % of LR3 cells, with valid probe counts - drive the collapse)
Per step (every step up to LOG_DENSE, then every 25): lr, item, the three losses, pre-clip gradient norm, prediction / target sum
ratio, per-patch loss decomposition by target-mean decile (loss share and prediction / target of the lowest, middle and highest
deciles; median area of the top-1 % loss patches vs all patches), per-factor statistics of c, a, Q, P (mean, max, fraction < 1e-6) and of their final-layer pre-activations (mean, min, max,
fraction < -10), per-module gradient norms, item source maximum. End of run: validation relative L1 (train102.evaluate).

  python diag114b.py DATA_ROOT OUT_DIR RUN [RUN ...]       RUN = <D6|F>:<seed>:<variant>:<steps>
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_102'))
import train102 as T  # noqa: E402

M = T.M
DEV = T.DEV
LOG_DENSE = 2000
MODULES = ('mat_mlp', 'inp', 'msg', 'glb', 'upd', 'bin_emb', 'head_c', 'head_a', 'head_Q', 'head_P')


class Item:
    def __init__(self, path):
        z = np.load(path)
        avg = lambda k: (.5 * (z[k] + z[k + 'b'])) if (k + 'b') in z.files else z[k]
        self.s, self.f2, self.fh, self.fhF = z['s'], avg('f2'), avg('fh'), avg('fhF')
        self.smax = float(self.s.max())

    def tensors(self, depth):
        g = self.fh if depth == 'D6' else self.fhF
        return [torch.as_tensor(x, device=DEV) for x in (self.s, self.f2, g)]


class ValF:
    """validation item with the full-depth global target (train102.evaluate interface)."""
    def __init__(self, it):
        self.s, self.f2, self.fh = it.s, it.f2, it.fhF

    def tensors(self):
        return [torch.as_tensor(x, device=DEV) for x in (self.s, self.f2, self.fh)]


def run(gs, rows, train, val, depth, seed, variant, steps, out):
    TR = dict(T.TR, seed=seed)
    if variant == 'VLR':
        TR['lr'] = 3e-4
    if variant == 'VWU':
        TR['warmup'] = 2000
    eps = 1e-16 if variant == 'VEPS' else 1e-8
    gfloor = 0.5 if variant == 'VDEN' else 0.05
    area = gs.area
    torch.manual_seed(TR['seed']); np.random.seed(TR['seed'])
    model = M.ECRO().to(DEV); model.mat_states = rows
    assert sum(x.numel() for x in model.parameters()) == 735664
    opt = torch.optim.Adam(model.parameters(), lr=TR['lr'], eps=eps); rng = np.random.default_rng(TR['seed']); order = []
    pre = {}
    hooks = [getattr(model, h)[-1].register_forward_hook(lambda m, i, o, h=h: pre.__setitem__(h, o.detach())) for h in ('head_c', 'head_a', 'head_Q', 'head_P')]
    tag = f'{depth}_{seed}_{variant}'
    fo = open(out / f'steps_{tag}.jsonl', 'w')
    t0 = time.perf_counter()
    for step in range(steps):
        if not order:
            order = rng.permutation(len(train)).tolist()
        ii = order.pop(); item = train[ii]
        lr = TR['lr'] * (step + 1) / TR['warmup'] if step < TR['warmup'] else \
            TR['lr_final'] + .5 * (TR['lr'] - TR['lr_final']) * (1 + math.cos(math.pi * (step - TR['warmup']) / max(steps - TR['warmup'], 1)))
        for gr in opt.param_groups:
            gr['lr'] = lr
        s, t2, th = item.tensors(depth); f = model.factors(gs)
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        t = t2 + th; den = t.mean(2, keepdim=True) + gfloor * t.mean(dim=(1, 2, 3), keepdim=True)
        if variant == 'VZERO':
            mz = (t.sum(-1, keepdim=True) > 0).expand_as(t).float(); nz = mz.sum().clamp(min=1)
            losses = [((((a + b - t) / den) ** 2) * mz).sum() / nz, ((((a - t2) / den) ** 2) * mz).sum() / nz, ((((b - th) / den) ** 2) * mz).sum() / nz]
        else:
            losses = [(((a + b - t) / den) ** 2).mean(), (((a - t2) / den) ** 2).mean(), (((b - th) / den) ** 2).mean()]
        loss = sum(losses)
        if not torch.isfinite(loss):
            fo.write(json.dumps({'step': step + 1, 'nonfinite': True}) + '\n'); break
        opt.zero_grad(set_to_none=True); loss.backward()
        log = step < LOG_DENSE or (step + 1) % 25 == 0
        if log:
            gm = {}
            for mname in MODULES:
                ps = [p for n_, p in model.named_parameters() if n_.split('.')[0] == mname and p.grad is not None]
                gm[mname] = float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in ps))) if ps else 0.0
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), TR['clip'])
        opt.step()
        if log:
            with torch.no_grad():
                row = {'step': step + 1, 'lr': lr, 'item': ii, 'smax': item.smax, 'losses': [float(x) for x in losses], 'gnorm': float(norm),
                       'pred_over_target': float((a + b).sum() / t.sum()), 'single_over_t2': float(a.sum() / t2.sum()), 'global_over_th': float(b.sum() / th.sum()),
                       'gmod': gm}
                lp = (((a + b - t) / den) ** 2).mean(dim=(0, 2, 3)); tm = t.mean(dim=(0, 2, 3)); pm = (a + b).mean(dim=(0, 2, 3))
                order_t = torch.argsort(tm); n10 = max(len(tm) // 10, 1)
                grp = {'low': order_t[:n10], 'mid': order_t[len(tm) // 2 - n10 // 2: len(tm) // 2 + n10 // 2], 'high': order_t[-n10:]}
                row['patch'] = {g_: [float(lp[ix].sum() / lp.sum()), float(pm[ix].sum() / tm[ix].sum().clamp(min=1e-30))] for g_, ix in grp.items()}
                top = torch.argsort(lp)[-max(len(lp) // 100, 1):]
                row['patch']['top1pct_share'] = float(lp[top].sum() / lp.sum())
                cz = (t.sum(-1, keepdim=True) <= 0).expand_as(t); full = ((a + b - t) / den) ** 2
                row['patch']['zero_target_cell_frac'] = float(cz.float().mean())
                row['patch']['zero_target_loss_share'] = float(full[cz].sum() / full.sum().clamp(min=1e-30))
                row['patch']['top1pct_median_area_over_all'] = float(area[top].median() / area.median())
                row['patch']['top1pct_median_tmean_over_all'] = float(tm[top].median() / tm.median().clamp(min=1e-30))
                for k in ('c', 'a', 'Q', 'P'):
                    v = f[k]; hp = pre['head_' + k]
                    row[k] = [float(v.mean()), float(v.max()), float((v < 1e-6).float().mean()), float(hp.mean()), float(hp.min()), float(hp.max()),
                              float((hp < -10).float().mean())]
            fo.write(json.dumps(row) + '\n')
            if (step + 1) % 500 == 0:
                fo.flush()
    for h in hooks:
        h.remove()
    fo.close()
    v = T.evaluate(model, gs, val)
    res = {'run': tag, 'depth': depth, 'seed': seed, 'variant': variant, 'steps': steps, 'adam_eps': eps, 'own_global_floor': gfloor, 'recipe': TR, 'seconds': time.perf_counter() - t0,
           'validation': v, 'collapsed': bool(v['whole_rel_l1'] >= 0.99), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
    json.dump(res, open(out / f'result_{tag}.json', 'w'), indent=1)
    print('RUN', json.dumps({k: res[k] for k in ('run', 'seconds', 'validation', 'collapsed')}), flush=True)
    del model, opt; torch.cuda.empty_cache()


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    runs = [r.split(':') for r in sys.argv[3:]]
    gs, rows = T.geostate(data)
    t0 = time.perf_counter()
    train = [Item(f) for f in sorted((data / 'train').glob('g*.npz'))]
    val = [T.Item(f) for f in sorted((data / 'val').glob('g*.npz'))]
    valF = [ValF(Item(f)) for f in sorted((data / 'val').glob('g*.npz'))]
    print('LOADED', len(train), len(val), round(time.perf_counter() - t0, 1), flush=True)
    for depth, seed, variant, steps in runs:
        if (out / f'result_{depth}_{seed}_{variant}.json').exists():
            continue
        vv = val if depth == 'D6' else valF
        run(gs, rows, train, vv, depth, int(seed), variant, int(steps), out)


if __name__ == '__main__':
    main()
