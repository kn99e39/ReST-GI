"""WL128 Stage C: learned correspondence-aware compiled optical response (C3) of one optical domain (object-local, intrinsic).

Response contract (per entering ray z_i = (entry point x, local normal n, incident direction d_in); flux-linear by construction):
  b_ext(z_o) = R_ext(z_i)                                   analytic interface reflection (smooth: Fresnel mirror; rough: GGX VNDF
                                                            sample) -- the local physical interface response, not learned
             + sum_{k < KB} tau_k(z_i) delta(z_o - Phi_k(z_i))      smooth domains: learned branch correspondence Phi_k (exit point,
                                                            exit direction) and learned RGB throughput tau_k (Fresnel products,
                                                            internal reflections incl. TIR, Beer attenuation), k = internal reflections
             (rough: delta -> isotropic Gaussian footprint with learned positional / angular spread per branch)
Structural prior (known analytic physics, given as inputs, not learned): the entry refraction direction w_t and T_in = 1 - F.
The network learns the composed internal transport (C_int, R_int, T_out over k internal interactions) of the domain, i.e. where and
how much light exits per branch. Branches k >= KB are not represented (their oracle share is reported as truncation).
Inputs (object-local): x / R_s, n, d_in, w_t, T_in; Fourier features of x / R_s, w_t, d_in (6 octaves). MLP 4 x 384, SiLU.
"""
import hashlib, io, math, time
import numpy as np
import torch
import torch.nn as nn

import optics128 as O
import arms128 as A
import scene128 as S

DT, DEV = O.DT, O.DEV
KB = A.KB
NOCT = 6
HID = 384
NLAY = 4


def domain_scale(dom):
    return {'SPH': O.R_SPH, 'RSPH': O.R_SPH, 'SLAB': float(np.linalg.norm(O.SLAB_HALF)), 'PRISM': O.PRISM_A}[dom.name]


def fast_normal(dom, P, f):
    """Domain.normal without host synchronisation (masked selects instead of boolean indexing; identical values)."""
    n = torch.zeros_like(P)
    for i, (k, a, b) in enumerate(dom.cons):
        v = a.expand_as(P) if k == 'plane' else P - a
        n = torch.where((f == i)[:, None], v, n)
    return O.normalize(n)


def features(dom, Pb, f, d_in):
    n = fast_normal(dom, Pb, f)
    w_r, w_t, F0 = O.smooth_interact(d_in, n, False, dom.ior)
    xs = Pb / domain_scale(dom)
    base = torch.cat([xs, n, d_in, w_t, (1 - F0)[:, None]], -1)
    enc = [base]
    for v in (xs, w_t, d_in):
        for l in range(NOCT):
            a = (2.0 ** l) * math.pi * v
            enc += [torch.sin(a), torch.cos(a)]
    return torch.cat(enc, -1).float()


NFEAT = 13 + 3 * 3 * 2 * NOCT


class Net(nn.Module):
    def __init__(self, rough):
        super().__init__()
        self.rough = rough
        self.per = 9 + (2 if rough else 0)
        layers = []
        d = NFEAT
        for _ in range(NLAY):
            layers += [nn.Linear(d, HID), nn.SiLU()]
            d = HID
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(HID, KB * self.per)

    def forward(self, x):
        y = self.head(self.body(x)).view(-1, KB, self.per)
        out = {'p': y[..., 0:3], 'w': y[..., 3:6], 'tau': torch.sigmoid(y[..., 6:9])}
        if self.rough:
            out['lsp'] = y[..., 9] - 4.0          # log sigma_pos [object-scale units], init ~ e^-4
            out['lsa'] = y[..., 10] - 3.0         # log sigma_ang [rad]
        return out


def param_hash(net):
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


# ------------------------------------------------------------------------------------------------ training data (exact physics)
def sample_inputs(pl, n, gen):
    """Training inputs: area-uniform boundary point, incident direction cosine-distributed over the exterior hemisphere."""
    Pb, f = pl.ports.sample_boundary(n, gen)
    nrm = pl.dom.normal(Pb, f)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    w = O.G.cosine_dir(nrm, u[:, 0], u[:, 1])
    return Pb, f, -w


def targets_smooth(pl, Pb, f, d_in):
    ex = O.smooth_exits(pl.dom, Pb, f, d_in, kmax=KB)
    s = domain_scale(pl.dom)
    p = torch.stack([ex.o[1 + k] for k in range(KB)], 1) / s
    w = torch.stack([ex.w[1 + k] for k in range(KB)], 1)
    tau = torch.stack([ex.tau[1 + k] for k in range(KB)], 1)
    face = torch.stack([ex.face[1 + k] for k in range(KB)], 1)
    return {'p': p.float(), 'w': w.float(), 'tau': tau.float(), 'face': face}


def targets_rough(pl, Pb, f, d_in, gen, M=32):
    n = Pb.shape[0]
    rep = lambda x: x.repeat_interleave(M, 0)
    ex = O.rough_exits(pl.dom, rep(Pb), rep(f), rep(d_in), gen, kmax=KB)
    s = domain_scale(pl.dom)
    out = {'p': [], 'w': [], 'tau': [], 'sp': [], 'sa': []}
    for k in range(KB):
        o = ex.o[1 + k].view(n, M, 3) / s; w = ex.w[1 + k].view(n, M, 3); t = ex.tau[1 + k].view(n, M, 3)
        lum = t.mean(-1)                                           # [n, M]
        W = lum.sum(1).clamp(min=1e-30)
        pm = (o * lum[..., None]).sum(1) / W[:, None]
        wm = O.normalize((w * lum[..., None]).sum(1) + 1e-30)
        sp2 = (((o - pm[:, None]) ** 2).sum(-1) * lum).sum(1) / W / 2
        ang = torch.acos((w * wm[:, None]).sum(-1).clamp(-1, 1))
        sa2 = ((ang ** 2) * lum).sum(1) / W / 2
        out['p'].append(pm); out['w'].append(wm); out['tau'].append(t.mean(1))
        out['sp'].append(torch.sqrt(sp2).clamp(min=1e-4)); out['sa'].append(torch.sqrt(sa2).clamp(min=1e-4))
    return {k: torch.stack(v, 1).float() for k, v in out.items()}


class Pool:
    """Exact-physics training pool: raw inputs (entry point, face, incident direction) + branch targets; features are computed per
    batch. refresh(frac) regenerates a rotating slice with fresh samples (no fixed finite training set is memorised)."""

    def __init__(self, pl, n, seed, M=32, chunk=1 << 19):
        self.pl, self.n, self.M, self.chunk = pl, n, M, chunk
        self.g = torch.Generator(device=DEV); self.g.manual_seed(seed)
        self.rough = pl.dom.alpha > 0
        self.P = torch.zeros((n, 3), dtype=torch.float32, device=DEV); self.f = torch.zeros(n, dtype=torch.int8, device=DEV)
        self.d = torch.zeros((n, 3), dtype=torch.float32, device=DEV)
        self.Y = {'p': torch.zeros((n, KB, 3), dtype=torch.float32, device=DEV), 'w': torch.zeros((n, KB, 3), dtype=torch.float32, device=DEV),
                  'tau': torch.zeros((n, KB, 3), dtype=torch.float32, device=DEV)}
        if self.rough:
            self.Y['sp'] = torch.zeros((n, KB), dtype=torch.float32, device=DEV); self.Y['sa'] = torch.zeros((n, KB), dtype=torch.float32, device=DEV)
        else:
            self.Y['face'] = torch.zeros((n, KB), dtype=torch.int8, device=DEV)
        self.cursor = 0
        self.generated = 0
        self.fill(0, n)

    def fill(self, a, b):
        ch = self.chunk // (self.M if self.rough else 1)
        for s in range(a, b, ch):
            e = min(b, s + ch)
            Pb, f, d_in = sample_inputs(self.pl, e - s, self.g)
            self.P[s:e] = Pb.float(); self.f[s:e] = f.to(torch.int8); self.d[s:e] = d_in.float()
            T = targets_rough(self.pl, Pb, f, d_in, self.g, self.M) if self.rough else targets_smooth(self.pl, Pb, f, d_in)
            for k, v in T.items():
                self.Y[k][s:e] = v.to(self.Y[k].dtype)
        self.generated += b - a

    def refresh(self, frac):
        m = int(self.n * frac)
        a = self.cursor; b = min(self.n, a + m)
        self.fill(a, b)
        self.cursor = 0 if b >= self.n else b

    def batch(self, idx):
        P = self.P[idx].double(); f = self.f[idx].long(); d = O.normalize(self.d[idx].double())
        P = snap_to(self.pl.dom, P, f)
        return features(self.pl.dom, P, f, d), {k: v[idx] for k, v in self.Y.items()}


def snap_to(dom, P, f):
    """Re-project float32-stored boundary points onto their face (float64)."""
    out = P
    for i, (k, a, b) in enumerate(dom.cons):
        v = P - (O.vdot(P, a) - b)[:, None] * a[None, :] if k == 'plane' else a + b * O.normalize(P - a)
        out = torch.where((f == i)[:, None], v, out)
    return out


# ------------------------------------------------------------------------------------------------ loss / training
LAM_TAU = 4.0


def loss_fn(out, y, rough):
    lum = y['tau'].mean(-1)                                          # [b, KB]
    lt = ((out['tau'] - y['tau']) ** 2).sum(-1)
    lp = ((out['p'] - y['p']) ** 2).sum(-1)
    lw = ((out['w'] / out['w'].norm(dim=-1, keepdim=True).clamp(min=1e-6) - y['w']) ** 2).sum(-1)
    L = LAM_TAU * lt + lum * (lp + lw)
    if rough:
        L = L + 0.1 * lum * ((out['lsp'] - torch.log(y['sp'])) ** 2 + (out['lsa'] - torch.log(y['sa'])) ** 2)
    return L.sum(1).mean()


def train(pl, seed, n_train, n_val, steps, batch=16384, lr=2e-3, log=None, refresh_every=2000, refresh_frac=0.125, M=32):
    t0 = time.time()
    torch.manual_seed(seed)
    tr = Pool(pl, n_train, seed * 10 + 1, M=M)
    va = Pool(pl, n_val, seed * 10 + 2, M=M)
    t_data = time.time() - t0
    rough = pl.dom.alpha > 0
    net = Net(rough).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=DEV); g.manual_seed(seed * 10 + 3)
    hist = []
    vi = torch.arange(0, min(n_val, 262144), device=DEV)
    Xva, Yva = va.batch(vi)
    for it in range(steps):
        if it and it % refresh_every == 0:
            tr.refresh(refresh_frac)
        idx = torch.randint(0, n_train, (batch,), generator=g, device=DEV)
        X, Y = tr.batch(idx)
        out = net(X)
        Lb = loss_fn(out, Y, rough)
        opt.zero_grad(set_to_none=True); Lb.backward(); opt.step(); sched.step()
        if it % 2000 == 0 or it == steps - 1:
            with torch.no_grad():
                Lv = float(loss_fn(net(Xva), Yva, rough))
            hist.append({'step': it, 'train': float(Lb.detach()), 'val': Lv, 't': time.time() - t0})
            if log:
                log(f'  step {it} train {float(Lb.detach()):.5f} val {Lv:.5f} ({time.time() - t0:.0f} s)')
    return net, {'hist': hist, 'seconds': time.time() - t0, 'data_seconds': t_data, 'n_params': sum(p.numel() for p in net.parameters()),
                 'samples_generated': tr.generated, 'param_hash': param_hash(net), 'val': validate(net, pl, Xva, Yva)}


@torch.no_grad()
def wstd(x, wgt):
    """Throughput-weighted spread of exit positions (mean over the 3 coordinates). A zero-throughput branch sample carries no
    flux and its position is unconstrained by the loss, so it must not enter the non-collapse statistic."""
    W = wgt.sum().clamp(min=1e-30)
    m = (x * wgt[:, None]).sum(0) / W
    return float(torch.sqrt(((x - m) ** 2 * wgt[:, None]).sum(0) / W).mean())


def validate(net, pl, X, Y, n=262144):
    """Held validation (fresh exact samples): per branch throughput error, tau-weighted exit position / angle error, exit-face
    agreement, output magnitude and non-collapse statistics."""
    out = net(X); y = Y
    s = domain_scale(pl.dom)
    rep = {}
    for k in range(KB):
        lum = y['tau'][:, k].mean(-1); W = float(lum.sum())
        if W <= 0:
            continue
        pe = (out['p'][:, k] - y['p'][:, k]).norm(dim=-1) * s
        wv = out['w'][:, k] / out['w'][:, k].norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ae = torch.acos((wv * y['w'][:, k]).sum(-1).clamp(-1, 1))
        r = {'tau_mean_target': float(y['tau'][:, k].mean()), 'tau_mean_pred': float(out['tau'][:, k].mean()),
             'tau_abs_err': float((out['tau'][:, k] - y['tau'][:, k]).abs().mean()),
             'pos_err_cm_w': 100 * float((pe * lum).sum() / W), 'ang_err_deg_w': math.degrees(float((ae * lum).sum() / W)),
             'pos_std_target': wstd(y['p'][:, k] * s, lum), 'pos_std_pred': wstd(out['p'][:, k] * s, lum)}
        if 'face' in y:
            _, fp = snap(pl.dom, (out['p'][:, k] * s).double())
            r['face_agree_w'] = float(((fp == y['face'][:, k].long()).float() * lum).sum() / W)
        if net.rough:
            r['sp_ratio_w'] = float(((out['lsp'][:, k].exp() / y['sp'][:, k]) * lum).sum() / W)
            r['sa_ratio_w'] = float(((out['lsa'][:, k].exp() / y['sa'][:, k]) * lum).sum() / W)
        rep[k] = r
    return rep


def snap(dom, p):
    """Snap predicted exit points onto the domain boundary: face = the constraint with the smallest |signed distance| whose
    projection lies inside every other constraint (fallback: smallest |distance|)."""
    best = torch.full_like(p[:, 0], math.inf); fi = torch.zeros(p.shape[0], dtype=torch.long, device=p.device)
    proj = []
    for i, (k, a, b) in enumerate(dom.cons):
        if k == 'plane':
            pr = p - (O.vdot(p, a) - b)[:, None] * a[None, :]
            d = (O.vdot(p, a) - b).abs()
        else:
            pr = a + b * O.normalize(p - a); d = (torch.linalg.norm(p - a, dim=-1) - b).abs()
        ok = dom.inside(pr, 1e-6)
        dd = torch.where(ok, d, d + 1e3)
        upd = dd < best
        best = torch.where(upd, dd, best); fi = torch.where(upd, torch.full_like(fi, i), fi)
        proj.append(pr)
    out = torch.zeros_like(p)
    for i, pr in enumerate(proj):
        m = fi == i
        out[m] = pr[m]
    return out, fi


# ------------------------------------------------------------------------------------------------ evaluation on atoms
class Learned:
    """Frozen learned response of one domain. mode: 'all' (learned k = 0 .. KB - 1), 'hyb' (exact T T + learned k >= 1)."""

    def __init__(self, pl, net, mode='all', m_rough=8):
        self.pl, self.net, self.mode, self.m_rough = pl, net.eval(), mode, m_rough
        self.s = domain_scale(pl.dom)

    @torch.no_grad()
    def eval(self, sink, Pb, f, d_in, flux, gen, chunk=1 << 20):
        dom = self.pl.dom
        for st in range(0, Pb.shape[0], chunk):
            sl = slice(st, st + chunk)
            P_, f_, d_, fl = Pb[sl], f[sl], d_in[sl], flux[sl]
            n0 = dom.normal(P_, f_)
            if dom.alpha > 0:
                w_r, wt_r, _, _ = O.rough_interact(d_, n0, False, dom.ior, dom.alpha, gen)
            else:
                w_r, _, wt_r = O.smooth_interact(d_, n0, False, dom.ior)
            sink.put(0, P_, w_r, fl * wt_r[:, None])
            out = self.net(features(dom, P_, f_, d_))
            k0 = 0
            if self.mode == 'hyb':
                ex = O.smooth_exits(dom, P_, f_, d_, kmax=1)
                sink.put(1, ex.o[1], ex.w[1], fl * ex.tau[1])
                k0 = 1
            for k in range(k0, KB):
                p = out['p'][:, k].double() * self.s
                w = out['w'][:, k].double(); w = w / w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                tau = out['tau'][:, k].double()
                if dom.alpha > 0:
                    M = self.m_rough
                    sp = out['lsp'][:, k].double().exp() * self.s; sa = out['lsa'][:, k].double().exp()
                    p = p.repeat_interleave(M, 0); w = w.repeat_interleave(M, 0); tau = tau.repeat_interleave(M, 0) / M
                    flk = fl.repeat_interleave(M, 0)
                    o, fi = snap(dom, p)
                    nn_ = dom.normal(o, fi)
                    t1, t2 = O.onb(nn_)
                    g = torch.randn((o.shape[0], 4), generator=gen, dtype=DT, device=DEV)
                    o, fi = snap(dom, o + (g[:, 0:1] * t1 + g[:, 1:2] * t2) * sp.repeat_interleave(M, 0)[:, None])
                    tw, bw = O.onb(w)
                    w = O.normalize(w + (g[:, 2:3] * tw + g[:, 3:4] * bw) * sa.repeat_interleave(M, 0)[:, None])
                else:
                    flk = fl
                    o, fi = snap(dom, p)
                nn_ = dom.normal(o, fi)
                cw = O.dot(w, nn_)
                w = torch.where((cw < 0)[:, None], w - 2 * cw[:, None] * nn_, w)        # an exit leaves the domain
                sink.put(A.fam_of_k(k), o, w, flk * tau)
