"""WL114C LR3 training (suffix of WL114A / WL114B; nothing adopted): the train102 / train114a loop verbatim (ECRO v0 735,664
parameters, OWN loss, Adam 1e-3 -> 1e-5 cosine, warm-up 500, clip 10, 24,000 steps, final step, one item = 4 lights, no area
floor, same seeding and RNG call order, same item order) with ONE recipe parameter set:
    VDEN  OWN global floor 0.05 -> 0.5 (primary)          ORIG  train102 unchanged (tests only)
    VLR   peak lr 1e-3 -> 3e-4, original loss (predeclared fallback)
and instrumentation that does not touch the optimisation (no RNG use, no extra backward):
    per logged step (every step <= LOG_DENSE, then every LOG_EVERY): lr, losses, pre / post-clip gradient norm, parameter update
    norm (absolute and relative), per-module gradient norms, prediction / target, loss shares of zero / low-positive / other-
    positive target cells, per-head output and final-layer pre-activation statistics;
    every VAL_EVERY steps: validation (train102.evaluate definitions) + loss-independent physical metrics (cell categories incl.
    structurally dark cells, positive-target deciles, regions).
Resumable (resume.pt every CKPT_EVERY steps: model, Adam, item-order RNG state, remaining order, step log length).

  python train114c.py DATA_ROOT AUX_NPZ OUT_DIR DEPTH SEED RECIPE [STEPS]       DEPTH in D6, F
"""
import hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_102')); sys.path.insert(0, str(HERE))
os.environ.pop('WL102_AREA_FLOOR', None)
import train102 as T  # noqa: E402
from loss114c import own_losses  # noqa: E402

M, DEV = T.M, T.DEV
RECIPES = {'ORIG': dict(gfloor=0.05, lr=1e-3), 'VDEN': dict(gfloor=0.5, lr=1e-3), 'VLR': dict(gfloor=0.05, lr=3e-4)}
LOG_DENSE, LOG_EVERY, VAL_EVERY, CKPT_EVERY = 1000, 25, 1000, int(os.environ.get('WL114C_CKPT_EVERY', '2000'))
STOP_AT = int(os.environ.get('WL114C_STOP_AT', '0'))       # tests only: exit right after the resume checkpoint of this step
HEADS = ('c', 'a', 'Q', 'P')
MODULES = ('mat_mlp', 'inp', 'msg', 'glb', 'upd', 'bin_emb', 'head_c', 'head_a', 'head_Q', 'head_P')


class Item:
    """train114a.Item verbatim (D6: global target fh, full: fhF; halves averaged)."""
    def __init__(self, path, depth):
        z = np.load(path)
        gk = 'fh' if depth == 'D6' else 'fhF'
        self.s, self.f2, self.fh = z['s'], z['f2'], z[gk]
        if 'f2b' in z.files:
            self.f2 = .5 * (self.f2 + z['f2b']); self.fh = .5 * (self.fh + z[gk + 'b'])

    def tensors(self):
        return [torch.as_tensor(x, device=DEV) for x in (self.s, self.f2, self.fh)]


def sha_state(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cell_classes(ts):
    """ts (L, N, D) channel-summed target -> zero, low-positive (<= per-light 25th pct of positive), bright (>= 90th pct), positive."""
    zero = ts <= 0; pos = ~zero
    lo = torch.zeros_like(pos); hi = torch.zeros_like(pos)
    for l in range(ts.shape[0]):
        v = ts[l][pos[l]]
        if v.numel():
            sv = v.sort().values                                                  # deterministic order statistics, no RNG
            q25, q90 = sv[int(.25 * (len(sv) - 1))], sv[int(.9 * (len(sv) - 1))]
            lo[l] = pos[l] & (ts[l] <= q25); hi[l] = pos[l] & (ts[l] >= q90)
    return zero, pos, lo, hi


@torch.no_grad()
def phys_metrics(model, gs, items, sd, group, gnames):
    """Loss-independent physical metrics of the model on items (own-depth targets). sd (N, D) bool structurally dark cells."""
    f = model.factors(T.input_state(gs))
    G = len(gnames)
    acc = {k: 0.0 for k in ('e_w', 't_w', 'e_s', 't_s', 'e_g', 't_g', 'p_w')}
    cat = {c: np.zeros(3) for c in ('SD', 'FZ', 'LP', 'MID', 'BR')}            # [target, prediction, abs error]
    dec = np.zeros((10, 3)); reg = np.zeros((G, 3))
    for it in items:
        s, t2, th = it.tensors()
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False); p = a + b; t = t2 + th
        acc['e_w'] += float((p - t).abs().sum()); acc['t_w'] += float(t.sum()); acc['p_w'] += float(p.sum())
        acc['e_s'] += float((a - t2).abs().sum()); acc['t_s'] += float(t2.sum())
        acc['e_g'] += float((b - th).abs().sum()); acc['t_g'] += float(th.sum())
        ts, ps, es = t.sum(-1), p.sum(-1), (p - t).abs().sum(-1)                 # (L, N, D)
        zero, pos, lo, hi = cell_classes(ts)
        sdm = sd[None].expand_as(ts)
        masks = {'SD': zero & sdm, 'FZ': zero & ~sdm, 'LP': lo, 'BR': hi, 'MID': pos & ~lo & ~hi}
        for c, m in masks.items():
            cat[c] += [float(ts[m].sum()), float(ps[m].sum()), float(es[m].sum())]
        for l in range(ts.shape[0]):
            v = ts[l][pos[l]]; order = torch.argsort(v); r = torch.empty_like(order); r[order] = torch.arange(len(v), device=v.device)
            d = torch.clamp(r * 10 // max(len(v), 1), max=9)
            for k, src in enumerate((v, ps[l][pos[l]], es[l][pos[l]])):
                dec[:, k] += torch.zeros(10, device=v.device, dtype=torch.float64).index_add_(0, d, src.double()).cpu().numpy()
        gi = group[None].expand(ts.shape[0], -1).reshape(-1)
        for k, src in enumerate((ts.sum(-1), ps.sum(-1), es.sum(-1))):
            reg[:, k] += torch.zeros(G, device=ts.device, dtype=torch.float64).index_add_(0, gi, src.reshape(-1).double()).cpu().numpy()
    tw = max(acc['t_w'], 1e-30)
    out = {'whole_rel_l1': acc['e_w'] / tw, 'single_rel_l1': acc['e_s'] / max(acc['t_s'], 1e-30), 'global_rel_l1': acc['e_g'] / max(acc['t_g'], 1e-30),
           'pred_over_target': acc['p_w'] / tw, 'categories': {}}
    for c, (tt, pp, ee) in cat.items():
        out['categories'][c] = {'target_frac_of_total': tt / tw, 'pred_frac_of_total': pp / tw, 'abs_err_frac_of_total': ee / tw}
        if tt > 0:
            out['categories'][c].update(rel_l1=ee / tt, bias_rel=(pp - tt) / tt)
    out['positive_deciles'] = [{'decile': i, 'target_frac_of_total': dec[i, 0] / tw, 'rel_l1': dec[i, 2] / max(dec[i, 0], 1e-30),
                                'pred_over_target': dec[i, 1] / max(dec[i, 0], 1e-30)} for i in range(10)]
    out['regions'] = {gnames[g]: {'target_frac_of_total': reg[g, 0] / tw, 'rel_l1': reg[g, 2] / max(reg[g, 0], 1e-30),
                                  'bias_rel': (reg[g, 1] - reg[g, 0]) / max(reg[g, 0], 1e-30)} for g in range(G)}
    return out


def main(root, auxp, out, depth, seed, recipe, steps=None):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    assert depth in ('D6', 'F') and recipe in RECIPES
    R = RECIPES[recipe]
    TR = dict(T.TR, seed=int(seed), lr=R['lr']); steps = int(steps or TR['steps']); TR['steps'] = steps
    gfloor = R['gfloor']
    # --- train102 order: seeds, geometry, items, model, Adam, item-order rng ---
    torch.manual_seed(TR['seed']); np.random.seed(TR['seed'])
    gs, rows = T.geostate(root); gin = T.input_state(gs)
    train = [Item(f, depth) for f in sorted((root / 'train').glob('g*.npz'))]
    val = [Item(f, depth) for f in sorted((root / 'val').glob('g*.npz'))]
    model = M.ECRO().to(DEV); model.mat_states = rows
    count = sum(x.numel() for x in model.parameters()); assert count == 735664
    init_sha = sha_state(model)
    opt = torch.optim.Adam(model.parameters(), lr=TR['lr']); rng = np.random.default_rng(TR['seed']); order = []
    ax = np.load(auxp); sd = torch.as_tensor(ax['sd'], device=DEV); group = torch.as_tensor(ax['group'], device=DEV); gnames = json.loads(str(ax['gnames']))
    params = list(model.parameters())
    pre = {}
    hooks = [getattr(model, 'head_' + h)[-1].register_forward_hook(lambda m, i, o, h=h: pre.__setitem__(h, o.detach())) for h in HEADS]
    slog = out / 'steps.jsonl'; ck = out / 'resume.pt'
    start, n_lines, vhist, t_prev, log500, running = 0, 0, [], 0.0, [], []
    if ck.exists():
        st = torch.load(ck, map_location=DEV, weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); rng.bit_generator.state = st['rng']; order = st['order']
        start, n_lines, vhist, t_prev, log500 = st['step'], st['n_lines'], st['vhist'], st['elapsed'], st['log500']
        assert st['init_sha'] == init_sha and st['recipe'] == recipe and st['depth'] == depth
        lines = slog.read_text().splitlines()[:n_lines]; slog.write_text(''.join(l + '\n' for l in lines))
        print('RESUME', start, flush=True)
    fo = open(slog, 'a')
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter() - t_prev
    print('TRAIN_START', json.dumps({'depth': depth, 'seed': TR['seed'], 'recipe': recipe, 'gfloor': gfloor, 'lr': TR['lr'], 'steps': steps,
                                     'init_sha': init_sha, 'train': len(train), 'val': len(val)}), flush=True)
    failure = None
    for step in range(start, steps):
        if not order:
            order = rng.permutation(len(train)).tolist()
        ii = order.pop(); item = train[ii]
        lr = TR['lr'] * (step + 1) / TR['warmup'] if step < TR['warmup'] else \
            TR['lr_final'] + .5 * (TR['lr'] - TR['lr_final']) * (1 + math.cos(math.pi * (step - TR['warmup']) / max(steps - TR['warmup'], 1)))
        for gr in opt.param_groups:
            gr['lr'] = lr
        s, t2, th = item.tensors(); f = model.factors(gin)
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        losses, den = own_losses(a, b, t2, th, gfloor)
        loss = sum(losses)
        if not torch.isfinite(loss):
            failure = {'step': step + 1, 'kind': 'STOP_NONFINITE_LOSS'}; break
        opt.zero_grad(set_to_none=True); loss.backward()
        log = step < LOG_DENSE or (step + 1) % LOG_EVERY == 0
        if log:
            gm = {}
            for mname in MODULES:
                ps_ = [p for n_, p in model.named_parameters() if n_.split('.')[0] == mname and p.grad is not None]
                gm[mname] = float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in ps_))) if ps_ else 0.0
        norm = torch.nn.utils.clip_grad_norm_(params, TR['clip'])
        if not torch.isfinite(norm):
            failure = {'step': step + 1, 'kind': 'STOP_NONFINITE_GRADIENT'}; break
        if log:
            post = float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in params if p.grad is not None)))
            before = torch.cat([p.detach().reshape(-1) for p in params]).clone()
        opt.step(); running.append([float(x.detach()) for x in losses])
        if log:
            with torch.no_grad():
                after = torch.cat([p.detach().reshape(-1) for p in params])
                t = t2 + th; full = ((a + b - t) / den) ** 2; ts = t.sum(-1)
                zero, pos, lo, hi = cell_classes(ts)
                fl = full.sum(-1); tot = fl.sum().clamp(min=1e-30)
                row = {'step': step + 1, 'lr': lr, 'item': ii, 'losses': [float(x) for x in losses], 'gnorm_pre': float(norm), 'gnorm_post': post,
                       'update_norm': float((after - before).norm()), 'update_rel': float((after - before).norm() / before.norm().clamp(min=1e-30)),
                       'pred_over_target': float((a + b).sum() / t.sum()), 'single_over_t2': float(a.sum() / t2.sum()), 'global_over_th': float(b.sum() / th.sum()),
                       'loss_share': {'zero': float(fl[zero].sum() / tot), 'low_positive': float(fl[lo].sum() / tot), 'other_positive': float(fl[pos & ~lo].sum() / tot)},
                       'gmod': gm}
                for k in HEADS:
                    v = f[k]; hp = pre[k]
                    row[k] = [float(v.mean()), float(v.max()), float((v < 1e-6).float().mean()), float(hp.mean()), float(hp.min()), float(hp.max()),
                              float((hp < -10).float().mean())]
            fo.write(json.dumps(row) + '\n'); n_lines += 1
        if (step + 1) % 500 == 0 or step + 1 == steps:
            log500.append({'step': step + 1, 'losses': np.mean(running, axis=0).tolist(), 'seconds': time.perf_counter() - t0}); running = []
        if (step + 1) % VAL_EVERY == 0 or step + 1 == steps:
            v = phys_metrics(model, gs, val, sd, group, gnames); v['step'] = step + 1; v['seconds'] = time.perf_counter() - t0
            vhist.append(v); fo.flush()
            print('VAL', json.dumps({'step': step + 1, 'whole_rel_l1': round(v['whole_rel_l1'], 4), 'pred_over_target': round(v['pred_over_target'], 4),
                                     'SD_pred_frac': round(v['categories']['SD']['pred_frac_of_total'], 5), 's': round(v['seconds'])}), flush=True)
        if (step + 1) % CKPT_EVERY == 0 and step + 1 < steps:
            fo.flush()
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'order': order, 'step': step + 1,
                        'n_lines': n_lines, 'vhist': vhist, 'elapsed': time.perf_counter() - t0, 'log500': log500, 'init_sha': init_sha,
                        'recipe': recipe, 'depth': depth}, str(ck) + '.tmp')
            os.replace(str(ck) + '.tmp', ck)
            if STOP_AT and step + 1 == STOP_AT:
                fo.close(); print('TEST_STOP', step + 1, flush=True); sys.exit(3)
    for h in hooks:
        h.remove()
    fo.close()
    torch.cuda.synchronize(); train_s = time.perf_counter() - t0
    mp = out / 'model.pt'; torch.save(model.state_dict(), mp)
    valid = T.evaluate(model, gs, val)
    res = {'seed': TR['seed'], 'depth': depth, 'recipe_name': recipe, 'steps': steps, 'params': count, 'train_s': train_s, 'train_items': len(train),
           'val_items': len(val), 'N': gs.N, 'area_input_floor': T.AREA_FLOOR, 'log': log500, 'val_history': vhist, 'validation': valid,
           'collapsed': bool(valid['whole_rel_l1'] >= 0.99), 'failure': failure, 'recipe': TR, 'own_global_floor': gfloor, 'adam_eps': 1e-8,
           'objective': f'WL92A OWN (1,1,1), den = patch-channel bin mean + {gfloor} x light table mean (loss114c.own_losses)',
           'architecture_changed': False, 'init_sha256': init_sha,
           'model86_sha256': hashlib.sha256((HERE.parent / 'ecro86' / 'model86.py').read_bytes()).hexdigest(),
           'loss114c_sha256': hashlib.sha256((HERE / 'loss114c.py').read_bytes()).hexdigest(),
           'checkpoint_sha256': hashlib.sha256(mp.read_bytes()).hexdigest(), 'torch': torch.__version__,
           'gpu': torch.cuda.get_device_name(0), 'peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'resumed_from_step': start}
    json.dump(res, open(out / 'training.json', 'w'), indent=1)
    if ck.exists():
        ck.unlink()
    print('TRAIN_COMPLETE', json.dumps({'train_s': round(train_s), 'validation': valid, 'failure': failure}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
