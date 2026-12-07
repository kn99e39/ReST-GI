"""WL118B collapse attribution, part 2: instrumented first steps of the WL114C VDEN F training on BMW27 and on LR3.

The step is train114c's (same seed / initialisation, item order, warmup-cosine lr, Adam, clip 10, OWN loss with g = 0.5; BMW
targets k-calibrated as train118b, LR3 k = 1). Per step it records, without changing the computation:
  trunk      RMS of the token features t after the input MLP and after every message round (and of each round's increment)
  heads      mean / std / min / max of the final-layer pre-activations of c, a, Q, P
  params     relative change ||theta - theta_0|| / ||theta_0|| per module
  loss       the three OWN terms, prediction / target, loss share of zero-target cells
Writes one JSON per scene.

    python diag2_118b.py <scene: bmw|lr3> <data_root> <out.json> [steps] [n_items]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118b as W  # noqa: E402

TC, T, M, DEV = W.TC, W.T, W.M, W.DEV
from loss114c import own_losses  # noqa: E402

MODULES = ('mat_mlp', 'inp', 'msg', 'glb', 'upd', 'bin_emb', 'head_c', 'head_a', 'head_Q', 'head_P')


def factors_logged(model, gs, rec):
    """model86.ECRO.factors with RMS records of the trunk (identical arithmetic)."""
    N = gs.N
    Ft = model.form_factors(gs)
    opn = 1.0 - Ft.sum(1, keepdim=True)
    x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, model.mat_mlp(model.mat_states[gs.mat]), opn], 1)
    rec['x_rms'] = float(x.detach().pow(2).mean().sqrt())
    t = model.inp(x)
    rec['t0_rms'] = float(t.detach().pow(2).mean().sqrt())
    for l in range(model.rounds):
        m = Ft @ model.msg[l](t)
        gm = model.glb[l](t).mean(0, keepdim=True).expand(N, -1)
        d = model.upd[l](torch.cat([t, m, gm], 1))
        rec[f'm{l}_rms'] = float(m.detach().pow(2).mean().sqrt())
        rec[f'd{l}_rms'] = float(d.detach().pow(2).mean().sqrt())
        t = t + d
        rec[f't{l + 1}_rms'] = float(t.detach().pow(2).mean().sqrt())
    NB = M.NB
    be = torch.cat([model.bin_dirs, model.bin_emb], 1)
    tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
    pre = {'c': model.head_c(tb), 'a': model.head_a(tb), 'Q': model.head_Q(t), 'P': model.head_P(t)}
    for h, v in pre.items():
        v = v.detach()
        rec[f'pre_{h}'] = [float(v.mean()), float(v.std()), float(v.min()), float(v.max())]
    c = Fn.softplus(pre['c']).view(N, NB, 3, model.R)
    a = Fn.softplus(pre['a']).view(N, NB, 3, model.R)
    Q = Fn.softplus(pre['Q']).view(N, 3, model.RHO, model.R)
    Pm = Fn.softplus(pre['P']).view(N, 3, model.R, model.RHO)
    return {'c': c, 'a': a, 'Q': Q, 'P': Pm}


def main(scene, root, out, steps=200, n_items=12):
    root, steps, n_items = Path(root), int(steps), int(n_items)
    if scene == 'bmw':
        cp = root.parent / 'train' / 'calibration118b.json'
        W.K[0] = json.loads(cp.read_text())['k']
    else:
        W.K[0] = 1.0
    if W.COORD == 'lr3' and scene == 'bmw':
        W.install_coord(W.coord_map(root))
    TR = dict(T.TR, seed=W.SEED, lr=TC.RECIPES['VDEN']['lr'])
    torch.manual_seed(TR['seed']); np.random.seed(TR['seed'])
    gs, rows = T.geostate(root); gin = T.input_state(gs)
    train = [W.LazyItem(f, 'F') for f in sorted((root / 'train').glob('g*.npz'))[:n_items]]
    model = M.ECRO().to(DEV); model.mat_states = rows
    opt = torch.optim.Adam(model.parameters(), lr=TR['lr']); rng = np.random.default_rng(TR['seed']); order = []
    theta0 = {mn: torch.cat([p.detach().reshape(-1) for n_, p in model.named_parameters() if n_.split('.')[0] == mn]).clone()
              for mn in MODULES}
    log = []
    for step in range(steps):
        if not order:
            order = rng.permutation(len(train)).tolist()
        ii = order.pop(); item = train[ii]
        lr = TR['lr'] * (step + 1) / TR['warmup'] if step < TR['warmup'] else \
            TR['lr_final'] + .5 * (TR['lr'] - TR['lr_final']) * (1 + math.cos(math.pi * (step - TR['warmup']) / max(TR['steps'] - TR['warmup'], 1)))
        for gr in opt.param_groups:
            gr['lr'] = lr
        s, t2, th = item.tensors()
        rec = {'step': step + 1, 'lr': lr, 'item': ii}
        f = factors_logged(model, gin, rec)
        if step == 0:
            with torch.no_grad():
                fr = model.factors(gin)
                rec['identity_max_abs'] = max(float((f[k_] - fr[k_]).abs().max()) for k_ in fr)
            print('IDENTITY', rec['identity_max_abs'], flush=True)
            del fr
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        losses, den = own_losses(a, b, t2, th, 0.5)
        loss = sum(losses)
        opt.zero_grad(set_to_none=True); loss.backward()
        rec['gnorm'] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), TR['clip']))
        opt.step()
        with torch.no_grad():
            t = t2 + th
            rec['losses'] = [float(x) for x in losses]
            rec['pred_over_target'] = float((a + b).sum() / t.sum())
            r = ((a + b - t) / den) ** 2
            zero = (t.sum((2, 3), keepdim=True) == 0).expand_as(r)
            rec['zero_share'] = float((r * zero).sum() / r.sum())
            for mn in MODULES:
                cur = torch.cat([p.detach().reshape(-1) for n_, p in model.named_parameters() if n_.split('.')[0] == mn])
                rec[f'dtheta_{mn}'] = float((cur - theta0[mn]).norm() / theta0[mn].norm().clamp(min=1e-30))
        log.append(rec)
        if (step + 1) % 25 == 0:
            print(scene, step + 1, 'p/t %.3g' % rec['pred_over_target'], 't_rms', [round(rec[k_], 2) for k_ in rec if k_.endswith('_rms') and k_.startswith('t')],
                  'pre_c', [round(x, 2) for x in rec['pre_c']], flush=True)
    Path(out).write_text(json.dumps({'scene': scene, 'root': str(root), 'k': W.K[0], 'steps': log}, indent=0))


if __name__ == '__main__':
    main(*sys.argv[1:])
