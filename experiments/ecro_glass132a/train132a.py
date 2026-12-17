"""WL132A trainer: the WL132 H2 arm (core132.ECROH2 Basis(3,3,3,3), OWN + pointwise deviation loss, VDEN recipe) with the same
mathematics as train132.py and a cheaper evaluation order, needed because N = 20k does not fit on 24 GB with train132.

  * the learned flight is linear in the functional outgoing table b [N, S, 64, A, 3]: e = D (S b) with two fixed sparse matrices built from
    the relation records (S: sender hats x angular hats x ray weight, D: receiver deposit); core132.flight evaluates the same sum ray by ray
  * lights are processed one at a time with gradient accumulation on the factors; the generator is back-propagated once per step
  * head evaluations and table contractions run per patch block under activation checkpointing
`check` compares losses and gradients with train132.forward on the LR3 probe item.

Target unit (as train118b): k = sum(initial prediction) / sum(target) over the training items with the seeded initial model. Targets are
multiplied by k, the rendered table is divided by k. Nothing else of the recipe changes. Learning rate: cosine over `steps`.

  python train132a.py check LR3_DATA LR3_RELATION LR3_SIDECAR
  python train132a.py train ROOT OUT [--steps 3000] [--seed 13201] [--stop-at N] [--items N]
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint as ck

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_int132'))
import train132 as T  # noqa: E402
C, NB = T.C, T.NB
DEV = torch.device('cuda')
BASIS = C.Basis(3, 3, 3, 3)
BLK = 1024


# ------------------------------------------------------------------------------------------------------------------ sparse flight
def _csr(row, col, val, shape):
    """row sorted ascending."""
    crow = torch.zeros(shape[0] + 1, dtype=torch.int64, device=row.device)
    crow[1:] = torch.cumsum(torch.bincount(row, minlength=shape[0]), 0)
    return torch.sparse_csr_tensor(crow.int(), col.int(), val, shape)


def _pair(row, col, val, shape):
    A = _csr(row, col, val, shape)
    o = torch.argsort(col, stable=True)
    At = _csr(col[o], row[o], val[o], (shape[1], shape[0]))
    return A, At


class _Spmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, A, At):
        ctx.At = At
        return A @ x

    @staticmethod
    def backward(ctx, g):
        return ctx.At @ g, None, None


spmm = _Spmm.apply


class Flight:
    """e[N, S, 64, 3] = D S b, b [N, S, 64, A, 3]; equals core132.flight on the functional records of `rel`."""

    def __init__(self, rel, basis=BASIS):
        S, A, N, K = basis.S, basis.A, rel.N, rel.K
        v = torch.nonzero(rel.hit >= 0).view(-1)
        r_, c_, w_, dr_, dc_, dw_ = [], [], [], [], [], []
        for a in range(0, v.numel(), 1 << 20):
            k = v[a:a + (1 << 20)]
            W = (rel.hs[k].unsqueeze(2) * rel.ga[k].unsqueeze(1)).flatten(1) * rel.rw[k].unsqueeze(1)        # [k, S * A]
            i, sa = torch.nonzero(W, as_tuple=True)
            j, d = rel.hit[k][i], rel.dbin[k][i]
            s, q = sa // A, sa % A
            r_.append((i + a).int()); c_.append((((j * S + s) * NB + d) * A + q).int()); w_.append(W[i, sa])
            i, s = torch.nonzero(rel.hr[k], as_tuple=True)
            kk = k[i]
            recv, m = kk // K, (kk % K) // rel.kappa
            dr_.append(((recv * S + s) * NB + m).int()); dc_.append((i + a).int()); dw_.append(rel.hr[kk, s])
        n = v.numel()
        self.S, self.St = _pair(torch.cat(r_), torch.cat(c_), torch.cat(w_), (n, N * S * NB * A))
        del r_, c_, w_, W
        torch.cuda.empty_cache()
        rr, cc, ww = torch.cat(dr_), torch.cat(dc_), torch.cat(dw_)
        o = torch.argsort(rr, stable=True)
        self.D, self.Dt = _pair(rr[o], cc[o], ww[o], (N * S * NB, n))
        self.shape = (N, S, NB, 3)
        del rr, cc, ww, o
        torch.cuda.empty_cache()

    def __call__(self, b):
        return spmm(spmm(b.reshape(-1, 3), self.S, self.St), self.D, self.Dt).view(self.shape)


# ------------------------------------------------------------------------------------------------------------------ generator
def form_rows(m, gs):
    """model86 form factors [N, N] as a fixed sparse matrix (and its transpose)."""
    N, K = gs.hit.shape
    ok = gs.hit >= 0
    w = (m.rw / math.pi).view(1, K).expand(N, K)
    r = torch.arange(N, device=w.device).view(N, 1).expand(N, K)
    A = torch.sparse_coo_tensor(torch.stack([r[ok], gs.hit[ok]]), w[ok], (N, N)).coalesce()
    (i, j), x = A.indices(), A.values()
    return _pair(i, j, x, (N, N))


def blocks(fn, n, *xs):
    outs = []
    for a in range(0, n, BLK):
        z = [x[a:a + BLK] for x in xs]
        outs.append(ck(fn, *z, use_reentrant=False) if torch.is_grad_enabled() else fn(*z))
    return [torch.cat(o) for o in zip(*outs)] if isinstance(outs[0], tuple) else torch.cat(outs)


def factors(model, gs, Ft):
    """core132.ECROH2.factors, with the form factors given as a fixed sparse matrix and the heads evaluated per patch block."""
    m = model.native; N = gs.N
    opn = 1.0 - Ft[0] @ torch.ones(N, 1, device=DEV)
    x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, m.mat_mlp(m.mat_states[gs.mat]), opn], 1)
    t = m.inp(x)
    for l in range(m.rounds):
        msg = spmm(m.msg[l](t), *Ft)
        gm = m.glb[l](t).mean(0, keepdim=True).expand(N, -1)
        t = t + m.upd[l](torch.cat([t, msg, gm], 1))
    be = torch.cat([m.bin_dirs, m.bin_emb], 1)

    def heads(tt):
        n = tt.shape[0]
        tb = torch.cat([tt.view(n, 1, -1).expand(n, NB, -1), be.view(1, NB, 16).expand(n, NB, 16)], 2)
        w = Fn.softplus(model.head_phi(tb)).view(n, NB, m.R, BASIS.A) + 1e-6
        return (Fn.softplus(m.head_c(tb)).view(n, NB, 3, m.R), Fn.softplus(m.head_a(tb)).view(n, NB, 3, m.R),
                w / (w * model.mu).sum(-1, keepdim=True))
    c, a, phi = blocks(heads, N, t)
    return {'c': c, 'a': a, 'phi': phi, 'Q': Fn.softplus(m.head_Q(t)).view(N, 3, m.RHO, m.R), 'P': Fn.softplus(m.head_P(t)).view(N, 3, m.R, m.RHO)}


def outgoing(a, y, phi):
    """b [n, S, 64, A, 3] = sum_r a[n, d, c, r] y[n, s, c, r] phi[n, d, r, q]."""
    ay = a.unsqueeze(2) * y.unsqueeze(1)                                                  # [n, d, s, c, r]
    n, d, s, c, r = ay.shape
    return torch.matmul(ay.reshape(n, d, s * c, r), phi).view(n, d, s, c, -1).permute(0, 2, 1, 4, 3)


def shape_table(a, phi):
    """w [n, 3, 64 * A, R] = a[n, d, c, r] phi[n, d, r, q]: the light-independent part of `outgoing`."""
    n, d, c, r = a.shape
    return (a.unsqueeze(3) * phi.transpose(2, 3).unsqueeze(2)).permute(0, 2, 1, 3, 4).reshape(n, c, -1, r)


def outgoing_w(w, y):
    """outgoing(a, y, phi) from w = shape_table(a, phi): one batched product per patch and channel."""
    n, s, c, r = y.shape
    b = torch.matmul(w, y.permute(0, 2, 3, 1))                                             # [n, c, d * q, s]
    return b.view(n, c, NB, -1, s).permute(0, 4, 2, 3, 1)


def node_act(c, sg):
    return torch.einsum('nmcr,nsmc->nscr', c, sg)


# ------------------------------------------------------------------------------------------------------------------ one light
def light_state(f, gs, fl, sigma, mass):
    """-> y [N, S, 3, R] (functional single flight latent), yt [N, 3, R] (tail latent)."""
    u = node_act(f['c'], sigma)
    w = f['w'] if 'w' in f else shape_table(f['a'], f['phi'])
    y = node_act(f['c'], fl(outgoing_w(w, u)))
    um = torch.einsum('ns,nscr->ncr', mass, u)
    return y, C.tail(f, gs, um.unsqueeze(0))[0]


def light_loss(f, gs, fl, mass, act, d, l, gfloor, n_ok, Ls):
    """Loss share of light l (summing over the lights gives train132's loss terms). d: device item."""
    sg = d['sigma'][l].float() * float(d['sigma_scale'][l])
    y, yt = light_state(f, gs, fl, sg, mass)
    ybar = torch.einsum('ns,nscr->ncr', mass, y)
    Bs = torch.einsum('ndcr,ncr->ndc', f['a'], ybar); Bt = torch.einsum('ndcr,ncr->ndc', f['a'], yt)
    losses, den = T.own_losses(Bs[None], Bt[None], d['f2'][l][None], d['fh'][l][None], gfloor)
    den = den[0]                                                                           # [N, 1, 3]
    vs = float(d['val_scale'][l])

    def dev(a, phi, y, Bs, f2, den, q, val, ok, act):
        x = q.float() / 65535
        h = BASIS.spatial(x[..., 0], x[..., 1])                                            # [n, d, m, S]
        h = C.Chart._renorm(h.reshape(-1, BASIS.S), act[:, None, None].expand(h.shape).reshape(-1, BASIS.S).float()).view(h.shape)
        g = BASIS.angular(x[..., 2], x[..., 3])                                            # [n, d, m, A]
        n, D, m_, _ = h.shape
        yx = torch.matmul(h.view(n, D * m_, -1), y.flatten(2)).view(n, D, m_, 3, -1)       # latent at the sample point
        px = torch.matmul(g, phi.transpose(2, 3))                                          # [n, d, m, R] within-bin shape at the sample direction
        Dv = torch.einsum('ndmcr,ndcr,ndmr->ndmc', yx, a, px) - Bs.unsqueeze(2)
        Tv = val.float() * vs - f2.unsqueeze(2)
        o = ok.unsqueeze(-1).float() / den.unsqueeze(2)
        r = (Dv - Tv) * o
        return (r * r).sum((1, 2, 3)), ((Tv * o) ** 2).sum((1, 2, 3)).detach()
    sse, sst = blocks(dev, gs.N, f['a'], f['phi'], y, Bs, d['f2'][l], den, d['q'][l], d['val'][l], d['ok'][l], act)
    terms = [x / Ls for x in losses] + [sse.sum() / (3 * n_ok)]
    return terms, Bs, Bt, float(sst.double().sum()), float(sse.detach().double().sum())


def step_grad(model, gs, Ft, fl, mass, act, d, gfloor, grad=True):
    """Forward (+ backward into model.grad). Returns the loss terms and scalar statistics."""
    Ls = d['s'].shape[0]
    n_ok = int(d['ok'].sum())
    with torch.set_grad_enabled(grad):
        f = factors(model, gs, Ft)
    with torch.set_grad_enabled(grad):
        f['w'] = shape_table(f['a'], f['phi'])
    fd = {k: v.detach().requires_grad_(grad) for k, v in f.items()}
    tot = torch.zeros(4, dtype=torch.float64, device=DEV)
    st = dict(A=0., B=0., T2=0., TH=0., e1=0., e1s=0., e1g=0., sst=0., sse=0.)
    for l in range(Ls):
        with torch.set_grad_enabled(grad):
            terms, Bs, Bt, sst, sse = light_loss(fd, gs, fl, mass, act, d, l, gfloor, n_ok, Ls)
        if grad:
            sum(terms).backward()
        tot += torch.stack([x.detach().double() for x in terms])
        t2, th = d['f2'][l], d['fh'][l]
        for k, v in (('A', Bs), ('B', Bt), ('T2', t2), ('TH', th), ('e1', (Bs + Bt - t2 - th).abs()), ('e1s', (Bs - t2).abs()), ('e1g', (Bt - th).abs())):
            st[k] += float(v.detach().double().sum())
        st['sst'] += sst; st['sse'] += sse
    if grad:
        ks = list(f)
        torch.autograd.backward([f[k] for k in ks], [fd[k].grad for k in ks])
    return tot.tolist(), st


# ------------------------------------------------------------------------------------------------------------------ data
def to_dev(d, k=1.0):
    o = {x: d[x].to(DEV, non_blocking=True) for x in ('s', 'f2', 'fh', 'sigma', 'q', 'val', 'ok')}
    o['f2'] = o['f2'] * k; o['fh'] = o['fh'] * k
    o['sigma_scale'] = d['sigma_scale']; o['val_scale'] = d['val_scale'] * k
    return o


def load_item(p):
    return torch.load(p, map_location='cpu', weights_only=True)


class Prefetch:
    def __init__(self, files):
        self.files = files; self.pool = ThreadPoolExecutor(3); self.f = {}

    def want(self, ii):
        for i in ii:
            if i not in self.f:
                self.f[i] = self.pool.submit(load_item, self.files[i])

    def get(self, i):
        self.want([i]); return self.f.pop(i).result()


def setup(rel_path):
    B = T.load_relation(rel_path, DEV)
    fl = Flight(B.rel)
    for k in ('hr', 'hs', 'ga'):
        setattr(B.rel, k, None)
    torch.cuda.empty_cache()
    return B, fl


def train(a):
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    B, fl = setup(root / 'relation.pt')
    gs, mass, act = B.gs, B.mass, B.active
    tr = sorted((root / 'train').glob('g???.pt'))[:a.items]; va = sorted((root / 'val').glob('g???.pt'))
    model = T.build_model('h2', BASIS).to(DEV); T.set_rows(model, B.rows)
    Ft = form_rows(model.native, gs)
    R = T.RECIPES['VDEN']; lr0, gf = R['lr'], R['gfloor']
    cf = out / 'calibration.json'
    if cf.exists():
        k = json.loads(cf.read_text())['k']
    else:
        A = As = Tt = T2 = 0.0; pf = Prefetch(tr)
        with torch.no_grad():
            f = factors(model, gs, Ft)
            for i in range(len(tr)):
                pf.want(range(i, min(i + 4, len(tr))))
                d = to_dev(pf.get(i))
                for l in range(d['s'].shape[0]):
                    y, yt = light_state(f, gs, fl, d['sigma'][l].float() * float(d['sigma_scale'][l]), mass)
                    ay = float(torch.einsum('ndcr,ncr->', f['a'].double(), torch.einsum('ns,nscr->ncr', mass, y).double()))
                    As += ay; A += ay + float(torch.einsum('ndcr,ncr->', f['a'].double(), yt.double()))
                T2 += float(d['f2'].double().sum()); Tt += float((d['f2'].double() + d['fh']).sum())
        k = A / Tt
        cf.write_text(json.dumps({'k': k, 'initial_prediction_sum': A, 'target_sum': Tt, 'single_ratio': As / T2,
                                  'tail_ratio': (A - As) / (Tt - T2), 'items': len(tr)}))
        del f, d
        torch.cuda.empty_cache()
    print('CALIBRATION', cf.read_text(), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr0); params = list(model.parameters())
    rng = np.random.default_rng(a.seed); order = []; start = 0; vh = []; dead = 0; t_prev = 0.0
    cks = sorted(out.glob('ckpt_?????.pt'))
    if cks:
        st = torch.load(cks[-1], map_location=DEV, weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); rng.bit_generator.state = st['rng']
        order, start, vh, dead, t_prev = st['order'], st['step'], st['vh'], st['dead'], st['t']
        print('RESUME', start, flush=True)
    log = open(out / 'steps.jsonl', 'a'); pf = Prefetch(tr); status = 'completed'
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter() - t_prev

    def save(step):
        T.atomic_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'order': order, 'step': step,
                       'vh': vh, 'dead': dead, 't': time.perf_counter() - t0, 'k': k, 'seed': a.seed, 'steps': a.steps}, out / f'ckpt_{step:05d}.pt')

    def validate(step):
        E = {}
        pv = Prefetch(va)
        for i in range(len(va)):
            pv.want(range(i, min(i + 3, len(va))))
            _, s_ = step_grad(model, gs, Ft, fl, mass, act, to_dev(pv.get(i), k), gf, grad=False)
            for q, v in s_.items():
                E[q] = E.get(q, 0.) + v
        r = {'step': step, 'whole_rel_l1': E['e1'] / (E['T2'] + E['TH']), 'single_rel_l1': E['e1s'] / E['T2'], 'tail_rel_l1': E['e1g'] / E['TH'],
             'pred_over_target': (E['A'] + E['B']) / (E['T2'] + E['TH']), 'dev_explained': 1 - E['sse'] / E['sst']}
        vh.append(r); print('VAL', json.dumps(r), flush=True)
    if not start and va:
        validate(0)
    step = start
    for step in range(start, a.steps):
        while len(order) < 4:
            order = rng.permutation(len(tr)).tolist() + order
        ii = order.pop(); pf.want([order[-1], order[-2]])
        d = to_dev(pf.get(ii), k)
        lr = T.lr_at(step, lr0, a.steps, None)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        loss, st = step_grad(model, gs, Ft, fl, mass, act, d, gf)
        norm = float(torch.nn.utils.clip_grad_norm_(params, T.TR['clip']))
        if not (math.isfinite(sum(loss)) and math.isfinite(norm)):
            status = 'STOP_NONFINITE'; break
        opt.step()
        pt = (st['A'] + st['B']) / (st['T2'] + st['TH'])
        dead = dead + 1 if pt < T.DEAD_RATIO else 0
        row = dict(step=step + 1, item=ii, lr=lr, losses=loss, gnorm=norm, pred_over_target=pt, single_over=st['A'] / st['T2'], tail_over=st['B'] / st['TH'],
                   rel_l1=st['e1'] / (st['T2'] + st['TH']), dev_explained=1 - st['sse'] / max(st['sst'], 1e-300), dead=dead,
                   t=time.perf_counter() - t0, mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        log.write(json.dumps(row) + '\n'); log.flush()
        if step < 20 or (step + 1) % 50 == 0:
            print('STEP', json.dumps({q: (round(v, 5) if isinstance(v, float) else v) for q, v in row.items() if q != 'losses'}), flush=True)
        if ((step + 1) % 500 == 0 or step + 1 == a.steps) and va:
            validate(step + 1)
        if (step + 1) % 250 == 0 or step + 1 in (50, 100):
            save(step + 1)
        if a.stop_at and step + 1 >= a.stop_at:
            print('TEST_STOP', flush=True); return
        if dead >= T.DEAD_STEPS:
            status = 'STOP_DEAD_1000'; validate(step + 1); break
    T.atomic_save({'model': model.state_dict(), 'k': k, 'step': step + 1, 'status': status}, out / 'model.pt')
    T.atomic_json({'status': status, 'last_step': step + 1, 'k': k, 'val': vh, 'seconds': time.perf_counter() - t0,
                   'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30, 'seed': a.seed, 'steps': a.steps}, out / 'training.json')
    print('TRAIN_COMPLETE', status, step + 1, flush=True)


# ------------------------------------------------------------------------------------------------------------------ check vs train132
def check(a):
    """Losses and parameter gradients of one LR3 item: train132.forward (reference) vs step_grad."""
    B = T.load_relation(a.relation, DEV)
    it = T.Item(T.list_items(a.root, 'train')[0], 'F', a.sidecar); raw = it.load()
    N = B.gs.N; Ls = raw['s'].shape[0]; m = raw['pid'].shape[1] // (N * 64)
    assert all(np.array_equal(raw['pid'][l].astype(np.int64) * 64 + raw['bn'][l], np.tile(np.arange(N * 64), m)) for l in range(Ls))
    rs = lambda x: np.moveaxis(x.reshape((Ls, m, N, 64) + x.shape[2:]), 1, 3)
    qq = {k_: np.round(np.clip(raw[k_].astype(np.float64), 0, 1) * 65535) for k_ in ('u', 'v', 'tz', 'tp')}
    d = {'s': raw['s'], 'f2': raw['f2'], 'fh': raw['fh'], 'sigma': raw['sigma'],
         'q': rs(np.stack([qq[k_] for k_ in ('u', 'v', 'tz', 'tp')], -1)).astype(np.uint16), 'val': rs(raw['val']), 'ok': rs(raw['ok'])}
    d = {k_: torch.from_numpy(np.ascontiguousarray(v)) for k_, v in d.items()}
    d['sigma_scale'] = d['val_scale'] = torch.ones(Ls, dtype=torch.float64)
    torch.manual_seed(13201)
    model = T.build_model('h2', BASIS).to(DEV); T.set_rows(model, B.rows)
    with torch.no_grad():                            # a clearly non-uniform phi
        model.head_phi[-1].weight.mul_(10)
    batch = T.to_device(raw, DEV)
    batch.update({k_: torch.as_tensor((qq[k_] / 65535).astype(np.float32), device=DEV) for k_ in qq})     # same quantised coordinates
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    fw = T.forward(model, 'h2', B, batch, 0.5); ref = [float(x) for x in fw['losses']]
    sum(fw['losses']).backward(); torch.cuda.synchronize()
    t1 = time.perf_counter() - t0; pk = torch.cuda.max_memory_allocated() / 2 ** 30
    g0 = {n: p.grad.clone() for n, p in model.named_parameters()}
    del fw, batch
    model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    t0 = time.perf_counter(); fl = Flight(B.rel); torch.cuda.synchronize(); tb = time.perf_counter() - t0
    Ft = form_rows(model.native, B.gs); dd = to_dev(d)
    step_grad(model, B.gs, Ft, fl, B.mass, B.active, dd, 0.5); model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    new, _ = step_grad(model, B.gs, Ft, fl, B.mass, B.active, dd, 0.5); torch.cuda.synchronize()
    t2 = time.perf_counter() - t0
    rel = {n: float((p.grad - g0[n]).double().norm() / g0[n].double().norm().clamp(min=1e-30)) for n, p in model.named_parameters()}
    w = max(rel, key=rel.get)
    r = {'loss_train132': ref, 'loss_132a': new, 'loss_rel_diff': [abs(x - y) / abs(x) for x, y in zip(ref, new)], 'grad_rel_diff_max': [w, rel[w]],
         'step_s_train132': t1, 'step_s_132a': t2, 'peak_gib_train132': pk, 'peak_gib_132a': torch.cuda.max_memory_allocated() / 2 ** 30, 'flight_build_s': tb}
    print('CHECK', json.dumps(r, indent=1), flush=True)
    assert max(r['loss_rel_diff']) < 1e-4 and rel[w] < 1e-2, 'CHECK FAILED'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check'); c.add_argument('root'); c.add_argument('relation'); c.add_argument('sidecar')
    t = sub.add_parser('train'); t.add_argument('root'); t.add_argument('out'); t.add_argument('--steps', type=int, default=3000)
    t.add_argument('--seed', type=int, default=13201); t.add_argument('--stop-at', type=int, default=0); t.add_argument('--items', type=int)
    a = ap.parse_args()
    (check if a.cmd == 'check' else train)(a)
