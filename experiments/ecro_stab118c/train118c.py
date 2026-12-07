"""WL118C instrumented ECRO trainer (suffix of WL118B; nothing adopted).

The training step is train114c.main's (WL114C VDEN, F depth) verbatim: same seeding and RNG call order (torch / numpy seed ->
geometry -> items -> ECRO init -> Adam -> item-order rng), same item order rule, warm-up 500 + cosine lr whose horizon is the full
24,000-step schedule (also when a probe stops earlier: WL118B's 700-step probes had their cosine compressed to 700 steps), OWN
loss with g = 0.5 (loss114c.own_losses), clip 10, Adam(eps 1e-8). The forward is model86.ECRO.factors re-written op by op
(identity checked at step 1) so that the trunk can be measured; it changes nothing unless an --arm says so.

Controlled variables (each run sets them explicitly):
  --scene bmw|lr3, --data ROOT, --items N|all (first N sorted train items), --seed, --kunit rule|<float>
      kunit rule = WL118B's target unit k = sum(initial prediction) / sum(target) over the used training items, with the
      seed-10202 initial model (no training signal); training targets are multiplied by k (inference divides by k).
  --arm  base                    unchanged generator / optimiser
         no_gm | no_msg          diagnostic: remove the per-round global-mean (resp. relation-message) input of the update MLP
         trunk_frozen            diagnostic: trunk parameters (mat_mlp, inp, msg, glb, upd) not optimised
         head_rmsnorm            diagnostic: heads read the trunk divided by its per-token RMS (no parameters)
         (a Stage B candidate is added as a separate, frozen arm)
  --loss-arm own | scale_free    diagnostic: scale_free evaluates the OWN loss at the loss-optimal common output scale gamma*
                                 (a no-grad scalar per step), removing the loss's pull on the overall output scale
             prd                 Stage B frozen candidate (stab118c.prd_losses): the same three OWN terms with the denominator
                                 computed from the detached prediction instead of the target sample (training-only)
  --resume CKPT [--adam-reset]   continue from a saved state (diagnostic continuation; --adam-reset = fresh Adam state)

Instrumentation (no RNG use, no change to the optimisation):
  every step <= 1000 (then every 25): lr, three OWN terms, pred / target (whole, single a / t2, global b / th), pre-clip
      gradient norm, per-module gradient and update norms, Adam state per module (|m_hat| / (sqrt(v_hat) + eps) mean,
      ||g|| / ||sqrt(v_hat)||), trunk RMS per round (t_l, increment d_l, message m_l, global mean gm_l, token-level glb output,
      first-layer contributions of t / m / gm to each update MLP), head pre-activation statistics (mean, std, min, max,
      fraction < -10 / < -20, mean softplus' = sigmoid), loss share of zero-target cells, the loss-optimal output scales
      (common gamma*, separate alpha* (single) / beta* (global)) and d loss / d log scale at 1 for each path;
  per-term gradients (whole, single, global) on the shared trunk and on the shared heads c / a: norms and pairwise cosines,
      every 2 steps <= 300, then every 25 (autograd.grad on the retained graph; the training backward is loss.backward()
      as in the trainer);
  every 100 steps: train-fit monitor (rel L1 whole / single / global on the first 4 used training items, no_grad);
  checkpoints (model + Adam + rng + order) at --ckpt-steps.

  python train118c.py --scene bmw --data ROOT --out OUT --seed 10202 --items 12 --kunit rule --arm base --steps 1000
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c')); sys.path.insert(0, str(HERE.parent / 'ecro_lr3_102'))
os.environ.pop('WL102_AREA_FLOOR', None)
import train102 as T  # noqa: E402
from loss114c import own_losses  # noqa: E402
import stab118c as STAB  # noqa: E402  (candidate mechanism; inactive unless --arm names it)

M, DEV = T.M, T.DEV
GFLOOR, LR, HORIZON = 0.5, 1e-3, 24000                  # VDEN; train102 TR: warmup 500, lr_final 1e-5, clip 10
TRUNK = ('mat_mlp', 'inp', 'msg', 'glb', 'upd')
MODULES = ('mat_mlp', 'inp', 'msg', 'glb', 'upd', 'bin_emb', 'head_c', 'head_a', 'head_Q', 'head_P')
HEADS = ('c', 'a', 'Q', 'P')
ARMS = ('base', 'no_gm', 'no_msg', 'trunk_frozen', 'head_rmsnorm') + tuple(STAB.ARMS)
K = [1.0]


class LazyItem:
    """train114c.Item values (halves averaged in numpy, F depth), read on use; targets x K[0]."""
    def __init__(self, path):
        self.path = str(path)

    def tensors(self):
        z = np.load(self.path)
        s, f2, fh = z['s'], z['f2'], z['fhF']
        if 'f2b' in z.files:
            f2 = .5 * (f2 + z['f2b']); fh = .5 * (fh + z['fhFb'])
        t2, th = torch.as_tensor(f2, device=DEV), torch.as_tensor(fh, device=DEV)
        if K[0] != 1.0:
            t2, th = t2 * K[0], th * K[0]
        return torch.as_tensor(s, device=DEV), t2, th


def rms(x):
    return float(x.detach().double().pow(2).mean().sqrt())


def factors(model, gs, arm, rec=None):
    """model86.ECRO.factors op by op (+ arm modifications and optional records)."""
    N = gs.N
    Ft = model.form_factors(gs)
    opn = 1.0 - Ft.sum(1, keepdim=True)
    x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, model.mat_mlp(model.mat_states[gs.mat]), opn], 1)
    t = model.inp(x)
    if rec is not None:
        rec['x_rms'] = rms(x); rec['t0_rms'] = rms(t)
    for l in range(model.rounds):
        m = Ft @ model.msg[l](t)
        gt = model.glb[l](t)
        gm = gt.mean(0, keepdim=True).expand(N, -1)
        if arm == 'no_gm':
            gm = torch.zeros_like(gm)
        if arm == 'no_msg':
            m = torch.zeros_like(m)
        u = torch.cat([t, m, gm], 1)
        d = STAB.round_update(model, l, u, t, arm) if arm in STAB.ARMS else model.upd[l](u)
        if rec is not None:
            with torch.no_grad():
                W = model.upd[l][0].weight; dd = t.shape[1]
                rec[f'm{l}_rms'] = rms(m); rec[f'gm{l}_rms'] = rms(gm[:1]); rec[f'gt{l}_rms'] = rms(gt)
                rec[f'c{l}_t'] = rms(t @ W[:, :dd].T); rec[f'c{l}_m'] = rms(m @ W[:, dd:2 * dd].T); rec[f'c{l}_gm'] = rms(gm[:1] @ W[:, 2 * dd:].T)
                rec[f'd{l}_rms'] = rms(d)
        t = t + d
        if rec is not None:
            rec[f't{l + 1}_rms'] = rms(t)
            if l == model.rounds - 1:
                with torch.no_grad():
                    tn = t.detach().double().pow(2).mean(1).sqrt()
                    rec['tok_rms_p50_p99_max'] = [float(tn.quantile(.5)), float(tn.quantile(.99)), float(tn.max())]
    th_ = STAB.head_input(t, arm) if arm in STAB.ARMS else t
    if arm == 'head_rmsnorm':
        th_ = t / t.pow(2).mean(1, keepdim=True).add(1e-6).sqrt()
    NB = M.NB
    be = torch.cat([model.bin_dirs, model.bin_emb], 1)
    tb = torch.cat([th_.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
    pre = {'c': model.head_c(tb), 'a': model.head_a(tb), 'Q': model.head_Q(th_), 'P': model.head_P(th_)}
    if rec is not None:
        with torch.no_grad():
            for h, v in pre.items():
                v = v.detach()
                rec[f'pre_{h}'] = [float(v.mean()), float(v.std()), float(v.min()), float(v.max()), float((v < -10).float().mean()),
                                   float((v < -20).float().mean()), float(torch.sigmoid(v).mean())]
                rec[f'dead_{h}'] = float((Fn.softplus(v) < 1e-6).float().mean())       # WL114C S4: fraction of head outputs < 1e-6
    c = Fn.softplus(pre['c']).view(N, NB, 3, model.R)
    a = Fn.softplus(pre['a']).view(N, NB, 3, model.R)
    Q = Fn.softplus(pre['Q']).view(N, 3, model.RHO, model.R)
    Pm = Fn.softplus(pre['P']).view(N, 3, model.R, model.RHO)
    return {'c': c, 'a': a, 'Q': Q, 'P': Pm}


@torch.no_grad()
def scale_stats(a, b, t2, th, den):
    """Loss-optimal output scales of the three-term OWN loss and d loss / d log scale at 1 (per path)."""
    A, B = (a / den).double(), (b / den).double()
    Tt, T2, TH = ((t2 + th) / den).double(), (t2 / den).double(), (th / den).double()
    mm = lambda x: float(x.mean())
    AA, BB, AB = mm(A * A), mm(B * B), mm(A * B)
    AT, BT, AT2, BTH = mm(A * Tt), mm(B * Tt), mm(A * T2), mm(B * TH)
    gam = (AT + BT + AT2 + BTH) / max(2 * AA + 2 * BB + 2 * AB, 1e-300)             # <(A+B)^2> + <A^2> + <B^2>
    det = 4 * AA * BB - AB * AB
    al = (2 * BB * (AT + AT2) - AB * (BT + BTH)) / det if det > 0 else float('nan')
    be = (2 * AA * (BT + BTH) - AB * (AT + AT2)) / det if det > 0 else float('nan')
    dla = 2 * (AA + AB - AT) + 2 * (AA - AT2)                                         # d L / d log alpha at alpha = beta = 1
    dlb = 2 * (BB + AB - BT) + 2 * (BB - BTH)
    return {'gamma_star': gam, 'alpha_star': al, 'beta_star': be, 'dL_dlog_single': dla, 'dL_dlog_global': dlb}


def calibrate(gs, gin, files, rows, arm):
    """WL118B rule: k = sum(initial prediction) / sum(target) over the used training items, seed-10202 initial model."""
    torch.manual_seed(10202); np.random.seed(10202)
    model = M.ECRO().to(DEV); model.mat_states = rows
    num = den = 0.0
    K0 = K[0]; K[0] = 1.0
    with torch.no_grad():
        f = factors(model, gin, arm)
        for p in files:
            s, t2, th = LazyItem(p).tensors()
            num += float(model.apply(f, gs, s).double().sum()); den += float((t2 + th).double().sum())
    K[0] = K0
    del model, f
    torch.cuda.empty_cache()
    return num / den


def lr_at(step):
    if step < 500:
        return LR * (step + 1) / 500
    return 1e-5 + .5 * (LR - 1e-5) * (1 + math.cos(math.pi * (step - 500) / (HORIZON - 500)))


def sha_state(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--items', default='all'); ap.add_argument('--kunit', default='1')
    ap.add_argument('--arm', default='base', choices=ARMS); ap.add_argument('--loss-arm', default='own', choices=('own', 'scale_free', 'prd')); ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--ckpt-steps', default=''); ap.add_argument('--resume', default=''); ap.add_argument('--adam-reset', action='store_true')
    ap.add_argument('--log-full', type=int, default=1000); ap.add_argument('--log-every', type=int, default=25)
    ap.add_argument('--term-grad-dense', type=int, default=300); ap.add_argument('--no-term-grads', action='store_true')
    ap.add_argument('--stop-dead', type=int, default=0, help='stop when the dead-output state has held this many steps (0 = never)')
    ap.add_argument('--val-every', type=int, default=0); ap.add_argument('--val-items', default='')
    ap.add_argument('--ckpt-every', type=int, default=0)
    A = ap.parse_args()
    root, out = Path(A.data), Path(A.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_steps = {int(x) for x in A.ckpt_steps.split(',') if x}
    # --- train114c order: seeds, geometry, items, model, Adam, item-order rng ---
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    gs, rows = T.geostate(root); gin = T.input_state(gs)
    files = sorted((root / 'train').glob('g*.npz'))
    if A.items != 'all':
        files = files[:int(A.items)]
    train = [LazyItem(f) for f in files]
    model = M.ECRO().to(DEV); model.mat_states = rows
    STAB.init_arm(model, A.arm)
    count = sum(x.numel() for x in model.parameters())
    init_sha = sha_state(model)
    params = list(model.parameters())
    if A.arm == 'trunk_frozen':
        for n_, p in model.named_parameters():
            if n_.split('.')[0] in TRUNK:
                p.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=LR); rng = np.random.default_rng(A.seed); order = []
    # --- target unit (after the RNG-consuming initialisation, so the seeded init and item order are unchanged) ---
    rng_state = torch.random.get_rng_state(); cuda_state = torch.cuda.get_rng_state(); np_state = np.random.get_state()
    if A.kunit == 'rule':
        K[0] = calibrate(gs, gin, files, rows, 'base')
    else:
        K[0] = float(A.kunit)
    torch.random.set_rng_state(rng_state); torch.cuda.set_rng_state(cuda_state); np.random.set_state(np_state)
    start = 0
    if A.resume:
        st = torch.load(A.resume, map_location=DEV, weights_only=False)
        model.load_state_dict(st['model'])
        if not A.adam_reset:
            opt.load_state_dict(st['opt'])
        rng.bit_generator.state = st['rng']; order = st['order']; start = st['step']
        assert abs(st['k'] - K[0]) <= 1e-9 * max(1.0, K[0]), (st['k'], K[0])
    val = []
    if A.val_items:
        vf = sorted((root / 'val').glob('g*.npz'))
        lo_, hi_ = (int(x) for x in A.val_items.split(':'))
        val = [LazyItem(f) for f in vf[lo_:hi_]]
    mon = train[:4]
    shared = {'trunk': [p for n_, p in model.named_parameters() if n_.split('.')[0] in TRUNK and p.requires_grad],
              'head_ca': [p for n_, p in model.named_parameters() if n_.split('.')[0] in ('head_c', 'head_a', 'bin_emb')]}
    modp = {mn: [p for n_, p in model.named_parameters() if n_.split('.')[0] == mn] for mn in MODULES}
    meta = {'scene': A.scene, 'data': str(root), 'seed': A.seed, 'items': len(files), 'item_files': [f.name for f in files], 'k': K[0],
            'kunit': A.kunit, 'arm': A.arm, 'loss_arm': A.loss_arm, 'steps': A.steps, 'horizon': HORIZON, 'gfloor': GFLOOR, 'params': count, 'init_sha256': init_sha,
            'N': gs.N, 'resume': A.resume, 'adam_reset': A.adam_reset, 'start': start, 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0), 'stab118c_sha256': hashlib.sha256((HERE / 'stab118c.py').read_bytes()).hexdigest(),
            'train118c_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('START', json.dumps({k: v for k, v in meta.items() if k != 'item_files'}), flush=True)
    fo = open(out / 'steps.jsonl', 'a' if A.resume else 'w')
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    dead_run, status, vhist = 0, 'completed', []
    for step in range(start, A.steps):
        if not order:
            order = rng.permutation(len(train)).tolist()
        ii = order.pop(); item = train[ii]
        lr = lr_at(step)
        for gr in opt.param_groups:
            gr['lr'] = lr
        log = step < A.log_full or (step + 1) % A.log_every == 0
        tg = (not A.no_term_grads) and ((step < A.term_grad_dense and step % 2 == 0) or (step + 1) % 25 == 0)
        rec = {'step': step + 1, 'lr': lr, 'item': ii} if log else None
        s, t2, th = item.tensors()
        f = factors(model, gin, A.arm, rec)
        if step == start and rec is not None:
            with torch.no_grad():
                fr = model.factors(gin) if A.arm == 'base' else factors(model, gin, A.arm)
                rec['identity_max_abs'] = max(float((f[k_] - fr[k_]).abs().max()) for k_ in fr)
            del fr
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        losses, den = own_losses(a, b, t2, th, GFLOOR)
        if A.loss_arm == 'prd':
            own_l, own_den = losses, den
            losses, den = STAB.prd_losses(a, b, t2, th, GFLOOR)
        if A.loss_arm == 'scale_free':
            g_ = scale_stats(a, b, t2, th, den)['gamma_star']
            a_raw, b_raw = a, b
            losses, den = own_losses(a * g_, b * g_, t2, th, GFLOOR)
            if rec is not None:
                rec['scale_free_gamma'] = g_
        loss = sum(losses)
        if not torch.isfinite(loss):
            status = 'STOP_NONFINITE_LOSS'; break
        if tg:
            for grp, ps_ in shared.items():
                if not ps_:
                    continue
                gv = []
                for i in range(3):
                    gi = torch.autograd.grad(losses[i], ps_, retain_graph=True, allow_unused=True)
                    gv.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gi, ps_)]).double())
                nr = [float(g.norm()) for g in gv]
                cs = lambda u, v: float((u @ v) / max(float(u.norm() * v.norm()), 1e-300))
                rec = rec if rec is not None else {'step': step + 1, 'lr': lr, 'item': ii}
                rec[f'tg_{grp}'] = {'norm_whole_single_global': nr, 'cos_ws': cs(gv[0], gv[1]), 'cos_wg': cs(gv[0], gv[2]), 'cos_sg': cs(gv[1], gv[2])}
                del gv
        opt.zero_grad(set_to_none=True); loss.backward()
        if rec is not None:
            gmod = {}
            for mn, ps_ in modp.items():
                gl = [p.grad.double().pow(2).sum() for p in ps_ if p.grad is not None]
                gmod[mn] = float(torch.sqrt(sum(gl))) if gl else 0.0
            before = {mn: torch.cat([p.detach().reshape(-1) for p in ps_]).clone() for mn, ps_ in modp.items()}
        norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
        if not torch.isfinite(norm):
            status = 'STOP_NONFINITE_GRADIENT'; break
        opt.step()
        if A.loss_arm == 'scale_free':
            a, b = a_raw, b_raw
            den = own_losses(a, b, t2, th, GFLOOR)[1]
        with torch.no_grad():
            pt = float((a + b).sum() / (t2 + th).sum())
            if rec is not None:
                t_ = t2 + th
                rec['losses'] = [float(x) for x in losses]; rec['gnorm_pre'] = float(norm)
                rec['pred_over_target'] = pt; rec['single_over_t2'] = float(a.sum() / t2.sum()); rec['global_over_th'] = float(b.sum() / th.sum())
                r = ((a + b - t_) / den) ** 2
                zero = (t_.sum((2, 3), keepdim=True) == 0).expand_as(r)
                rec['zero_share'] = float((r * zero).sum() / r.sum())
                rec.update(scale_stats(a, b, t2, th, den))
                if A.loss_arm == 'prd':
                    rec['own_losses'] = [float(x) for x in own_l]
                    rec['own_scale'] = scale_stats(a, b, t2, th, own_den)
                rec['gmod'] = gmod
                upd, adam = {}, {}
                for mn, ps_ in modp.items():
                    cur = torch.cat([p.detach().reshape(-1) for p in ps_])
                    upd[mn] = [float((cur - before[mn]).norm()), float((cur - before[mn]).norm() / cur.norm().clamp(min=1e-30))]
                    ms, vs, gs_ = [], [], []
                    for p in ps_:
                        stt = opt.state.get(p, {})
                        if 'exp_avg' not in stt:
                            continue
                        n_step = float(stt['step'])
                        mh = stt['exp_avg'] / (1 - 0.9 ** n_step); vh = stt['exp_avg_sq'] / (1 - 0.999 ** n_step)
                        ms.append((mh.abs() / (vh.sqrt() + 1e-8)).reshape(-1)); vs.append(vh.sqrt().reshape(-1))
                        if p.grad is not None:
                            gs_.append(p.grad.reshape(-1))
                    if ms:
                        mcat, vcat = torch.cat(ms), torch.cat(vs)
                        adam[mn] = [float(mcat.mean()), float(torch.cat(gs_).norm() / vcat.norm().clamp(min=1e-30)) if gs_ else 0.0]
                rec['upd'] = upd; rec['adam'] = adam
        if rec is not None:
            if (step + 1) % 100 == 0 or step == start:
                with torch.no_grad():
                    fm = factors(model, gin, A.arm)
                    e = np.zeros(3); tt = np.zeros(3)
                    for it in mon:
                        s_, u2, uh = it.tensors()
                        aa = model.apply(fm, gs, s_, use_global=False); bb = model.apply(fm, gs, s_, use_single=False)
                        for i_, (p_, q_) in enumerate([(aa + bb, u2 + uh), (aa, u2), (bb, uh)]):
                            e[i_] += float((p_ - q_).abs().sum()); tt[i_] += float(q_.sum())
                    rec['monitor_rel_l1'] = (e / np.maximum(tt, 1e-30)).tolist()
                    del fm
            fo.write(json.dumps(rec) + '\n')
        if A.val_every and val and ((step + 1) % A.val_every == 0 or step + 1 == A.steps):
            with torch.no_grad():
                fm = factors(model, gin, A.arm)
                e = np.zeros(3); tt = np.zeros(3); pp = np.zeros(3)
                for it in val:
                    s_, u2, uh = it.tensors()
                    aa = model.apply(fm, gs, s_, use_global=False); bb = model.apply(fm, gs, s_, use_single=False)
                    for i_, (p_, q_) in enumerate([(aa + bb, u2 + uh), (aa, u2), (bb, uh)]):
                        e[i_] += float((p_ - q_).abs().sum()); tt[i_] += float(q_.sum()); pp[i_] += float(p_.sum())
                vh_ = {'step': step + 1, 'rel_l1_whole_single_global': (e / np.maximum(tt, 1e-30)).tolist(), 'pred_over_target': pp[0] / tt[0],
                       'pred_over_target_whole_single_global': (pp / np.maximum(tt, 1e-30)).tolist(), 'seconds': time.perf_counter() - t0}
                vhist.append(vh_); print('VAL', json.dumps(vh_), flush=True)
                del fm
        dead = pt < 0.05
        dead_run = dead_run + 1 if dead else 0
        if (step + 1) in ckpt_steps or (A.ckpt_every and (step + 1) % A.ckpt_every == 0):
            fo.flush()
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'order': list(order),
                        'step': step + 1, 'k': K[0], 'arm': A.arm, 'seed': A.seed}, out / f'ckpt_{step + 1:05d}.pt')
        if (step + 1) % 100 == 0:
            print('STEP', step + 1, 'p/t %.4g' % pt, 'loss', ['%.4g' % float(x) for x in losses], 'gn %.3g' % float(norm),
                  '%.0fs' % (time.perf_counter() - t0), flush=True)
        if A.stop_dead and dead_run >= A.stop_dead:
            status = f'STOP_DEAD_{A.stop_dead}'; break
    fo.close()
    torch.cuda.synchronize()
    torch.save(model.state_dict(), out / 'model.pt')
    res = dict(meta, status=status, last_step=step + 1, seconds=time.perf_counter() - t0, peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
               val_history=vhist, checkpoint_sha256=hashlib.sha256((out / 'model.pt').read_bytes()).hexdigest())
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    print('DONE', status, step + 1, flush=True)


if __name__ == '__main__':
    main()
