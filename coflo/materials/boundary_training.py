"""Interface-only training for the dielectric boundary network."""

import hashlib
import io
import time

import torch

from ..geometry.convex import Domain, dot, normalize, onb
from . import dielectric as RS
from .microfacet import fresnel, ggx_g1, ggx_vndf, rough_interact, smooth_interact

DT = torch.float64
LAM = 4.0
M_LOBE = 64
LAM_LOBE = 0.01


def frame_inputs(cos_i, side):
    """Canonical local geometry: normal +z, incident direction d travelling towards the surface in the xz-plane."""
    device = cos_i.device
    n = cos_i.shape[0]
    s = torch.sqrt(torch.clamp(1 - cos_i * cos_i, min=0.0))
    nz = torch.zeros(n, dtype=DT, device=device)
    n_out = torch.stack([nz, nz, torch.ones_like(nz)], -1)
    # exterior incidence: d points down (-z) onto the outward normal; interior incidence: d points up (+z) from inside
    dz = torch.where(side > 0, -cos_i, cos_i)
    d = torch.stack([s, nz, dz], -1)
    return d, n_out


def rough_samples(d, n_out, inside, ior, alpha, gen):
    """optics128.rough_interact (identical arithmetic and random stream) that also returns the sampled visible normal m."""
    cd = dot(d, n_out)
    nn = torch.where((cd < 0)[:, None], n_out, -n_out)
    wi = -d
    t, b = onb(nn)
    wi_l = torch.stack([dot(wi, t), dot(wi, b), dot(wi, nn)], -1)
    u = torch.rand((d.shape[0], 2), generator=gen, dtype=DT, device=d.device)
    m_l = ggx_vndf(wi_l, alpha, u[:, 0], u[:, 1])
    m = normalize(t * m_l[:, 0:1] + b * m_l[:, 1:2] + nn * m_l[:, 2:3])
    eta = (1.0 / ior) if inside else ior
    ci = dot(wi, m)
    F, ct = fresnel(torch.clamp(ci, min=0.0), torch.full_like(ci, eta))
    w_r = normalize(-wi + (2 * ci)[:, None] * m)
    e = 1.0 / eta
    w_t = normalize(-e * wi + (e * ci - ct)[:, None] * m)
    ok = ci > 0
    r_ok = ok & (dot(w_r, nn) > 0)
    t_ok = ok & (dot(w_t, nn) < 0) & (F < 1.0)
    g_r = ggx_g1(dot(w_r, nn), alpha); g_t = ggx_g1(dot(w_t, nn), alpha)
    wt_r = torch.where(r_ok, F * g_r, torch.zeros_like(F))
    wt_t = torch.where(t_ok, (1.0 - F) * g_t, torch.zeros_like(F))
    return w_r, wt_r, w_t, wt_t, m, nn


def targets(dom, cos_i, side, gen, M=128):
    """Throughput targets (exact smooth Fresnel; rough: Monte Carlo means over M VNDF samples)."""
    d, n_out = frame_inputs(cos_i, side)
    tr = torch.zeros_like(cos_i); tt = torch.zeros_like(cos_i)
    for sgn in (1, -1):
        m = side == sgn
        if not bool(m.any()):
            continue
        ins = sgn < 0
        dm, nm = d[m], n_out[m]
        if dom.alpha == 0:
            _, _, F = smooth_interact(dm, nm, ins, dom.ior)
            tr[m] = F; tt[m] = 1 - F
            continue
        k = int(m.sum())
        rep = lambda x: x.repeat_interleave(M, 0)
        _, wt_r, _, wt_t = rough_interact(rep(dm), rep(nm), ins, dom.ior, dom.alpha, gen)
        tr[m] = wt_r.view(k, M).mean(1); tt[m] = wt_t.view(k, M).mean(1)
    return {'tr': tr, 'tt': tt}


def lobe_samples(dom, cos_i, side, gen, M):
    """Fresh physical facet-slope samples per input: {branch: (s1, s2, weight)} [k, M] in the response130 slope frame."""
    d, n_out = frame_inputs(cos_i, side)
    device = cos_i.device
    k = cos_i.shape[0]
    out = {key: [torch.zeros((k, M), dtype=DT, device=device) for _ in range(3)] for key in ('r', 't')}
    for sgn in (1, -1):
        msk = side == sgn
        if not bool(msk.any()):
            continue
        kk = int(msk.sum())
        rep = lambda x: x.repeat_interleave(M, 0)
        dm, nm = rep(d[msk]), rep(n_out[msk])
        w_r, wt_r, w_t, wt_t, mm, nn = rough_samples(dm, nm, sgn < 0, dom.ior, dom.alpha, gen)
        e1, e2 = RS.slope_frame(nn, dm)
        s1, s2 = RS.slopes(mm, nn, e1, e2)
        for key, wt in (('r', wt_r), ('t', wt_t)):
            for j, v in enumerate((s1, s2, wt)):
                out[key][j][msk] = v.view(kk, M)
    return out


def inputs_features(dom, cos_i, side):
    device = cos_i.device
    d, n_out = frame_inputs(cos_i, side)
    X = torch.zeros((cos_i.shape[0], RS.NFEAT), dtype=torch.float32, device=device)
    tirs = torch.zeros(cos_i.shape[0], dtype=torch.bool, device=device)
    for sgn in (1, -1):
        m = side == sgn
        if not bool(m.any()):
            continue
        _, ci, _, _, ct, tir = RS.prior(d[m], n_out[m], sgn < 0, dom.ior)
        X[m] = RS.features(ci, torch.full_like(ci, float(sgn)), ct, tir)
        tirs[m] = tir
    return X, tirs


def sample(n, gen):
    device = gen.device
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=device)
    cos_i = (1 - u[:, 0]).clamp(min=1e-6)
    side = torch.where(u[:, 1] < 0.5, torch.ones_like(cos_i), -torch.ones_like(cos_i))
    return cos_i, side


def loss_tau(y, tir, T, rough):
    tr, tt, _ = RS.decode_out(y, tir, rough)
    return LAM * ((tr - T['tr'].float()) ** 2 + (tt - T['tt'].float()) ** 2).mean()


def loss_lobe(y, tir, lob_s):
    """Throughput-weighted negative log-likelihood of the physical facet slopes under the learned Student-t (per branch)."""
    _, _, lob = RS.decode_out(y, tir, True)
    L = 0.0
    for k in ('r', 't'):
        s1, s2, w = (v.float() for v in lob_s[k])
        mu, ls, nu = lob[f'mu_{k}'], lob[f'ls_{k}'], lob[f'nu_{k}']
        z1 = (s1 - mu[:, 0:1]) / ls[:, 0:1].exp(); z2 = (s2 - mu[:, 1:2]) / ls[:, 1:2].exp()
        lp = RS.student2_logpdf(z1, z2, nu[:, None]) - ls[:, 0:1] - ls[:, 1:2]
        L = L - LAM_LOBE * (w * lp).sum() / w.sum().clamp(min=1e-12)
    return L


def param_hash(net):
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


class Pool:
    def __init__(self, dom, n, seed, M):
        device = dom.sigma_a.device
        g = torch.Generator(device=device); g.manual_seed(seed)
        self.cos_i, self.side = sample(n, g)
        self.X, self.tir = inputs_features(dom, self.cos_i, self.side)
        T = {}
        ch = 1 << 16
        for s in range(0, n, ch):
            t = targets(dom, self.cos_i[s:s + ch], self.side[s:s + ch], g, M)
            for k, v in t.items():
                T.setdefault(k, []).append(v)
        self.T = {k: torch.cat(v) for k, v in T.items()}
        self.n = n


def train_boundary(rough, seed, n_train, n_val, steps, batch=8192, lr=2e-3, M=128, log=None, *, device=None, ior=1.5, roughness=0.1):
    """Fit a WL130-compatible boundary network against local interface targets."""
    device = torch.device(device) if device is not None else torch.device("cpu")
    t0 = time.time()
    torch.manual_seed(seed)
    dom = Domain("training interface", [], ior=ior, alpha=roughness if rough else 0.0, device=device)
    tr = Pool(dom, n_train, seed * 10 + 1, M)
    va = Pool(dom, n_val, seed * 10 + 2, M)
    t_data = time.time() - t0
    net = RS.Net(rough).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=device); g.manual_seed(seed * 10 + 3)
    hist = []
    nl = batch // 8
    gv = torch.Generator(device=device); gv.manual_seed(seed * 10 + 4)
    nv = min(va.n, 4096)
    lob_v = lobe_samples(dom, va.cos_i[:nv], va.side[:nv], gv, M_LOBE) if rough else None
    for it in range(steps):
        idx = torch.randint(0, tr.n, (batch,), generator=g, device=device)
        y = net(tr.X[idx])
        Lb = loss_tau(y, tr.tir[idx], {k: v[idx] for k, v in tr.T.items()}, rough)
        if rough:                                    # fresh physical facet samples every step (no finite lobe pool)
            Lb = Lb + loss_lobe(y[:nl], tr.tir[idx[:nl]], lobe_samples(dom, tr.cos_i[idx[:nl]], tr.side[idx[:nl]], g, M_LOBE))
        opt.zero_grad(set_to_none=True); Lb.backward(); opt.step(); sched.step()
        if it % 2000 == 0 or it == steps - 1:
            with torch.no_grad():
                yv = net(va.X)
                Lv = float(loss_tau(yv, va.tir, va.T, rough))
                if rough:
                    Lv += float(loss_lobe(yv[:nv], va.tir[:nv], lob_v))
            hist.append({'step': it, 'train': float(Lb.detach()), 'val': Lv, 't': time.time() - t0})
            if log:
                log(f'  step {it} train {float(Lb.detach()):.4e} val {Lv:.4e} ({time.time() - t0:.0f} s)')
    net.eval()
    return net, {'hist': hist, 'seconds': time.time() - t0, 'data_seconds': t_data, 'n_params': sum(p.numel() for p in net.parameters()),
                 'param_hash': param_hash(net), 'n_train': n_train, 'n_val': n_val, 'steps': steps, 'M': M}
