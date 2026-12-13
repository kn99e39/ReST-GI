"""WL130 Stage C: interface-level training of the learned medium-aware boundary response (response130.Net / LearnK).

Training contract (light-free, interface-level; no composed path, fixture, light or receiver is used):
  input   incident cosine cos_i ~ U(0, 1] and side in {exterior, interior} (equal shares) of one material (smooth glass ior 1.5:
          SLAB / PRISM / SPH; rough GGX alpha 0.1 ior 1.5: RSPH)
  target  smooth: exact unpolarised Fresnel throughputs (tau_R = F, tau_T = 1 - F; TIR: tau_R = 1)
          rough: Monte Carlo moments of the exact GGX VNDF splitting response (M microfacet samples per input): expected
          throughputs E[wt_R], E[wt_T] and the throughput-weighted mean / standard deviation of the outgoing direction in the
          gnomonic tangent plane of the prior (mirror / Snell) direction
  loss    4 (tau_R - y_R)^2 + 4 (tau_T - y_T)^2 (+ rough: tau-weighted squared error of the lobe offset and log spread)
Held evaluation: a disjoint seed and a deterministic dense grid of cos_i on both sides (incl. the near-critical band).
"""
import hashlib, io, math, time
import torch

import optics128 as O
import response130 as RS

DT, DEV = O.DT, O.DEV


def material_domain(rough):
    return O.sphere_domain('RSPH', O.RSPH_ALPHA) if rough else O.sphere_domain('SPH')


def frame_inputs(cos_i, side):
    """Canonical local geometry: normal +z, incident direction d travelling towards the surface in the xz-plane."""
    n = cos_i.shape[0]
    s = torch.sqrt(torch.clamp(1 - cos_i * cos_i, min=0.0))
    nz = torch.zeros(n, dtype=DT, device=DEV)
    n_out = torch.stack([nz, nz, torch.ones_like(nz)], -1)
    # exterior incidence: d points down (-z) onto the outward normal; interior incidence: d points up (+z) from inside
    dz = torch.where(side > 0, -cos_i, cos_i)
    d = torch.stack([s, nz, dz], -1)
    return d, n_out


def rough_samples(d, n_out, inside, ior, alpha, gen):
    """optics128.rough_interact (identical arithmetic and random stream) that also returns the sampled visible normal m."""
    G = O.G
    cd = O.dot(d, n_out)
    nn = torch.where((cd < 0)[:, None], n_out, -n_out)
    wi = -d
    t, b = O.onb(nn)
    wi_l = torch.stack([O.dot(wi, t), O.dot(wi, b), O.dot(wi, nn)], -1)
    u = torch.rand((d.shape[0], 2), generator=gen, dtype=DT, device=d.device)
    m_l = O.ggx_vndf(wi_l, alpha, u[:, 0], u[:, 1])
    m = O.normalize(t * m_l[:, 0:1] + b * m_l[:, 1:2] + nn * m_l[:, 2:3])
    eta = (1.0 / ior) if inside else ior
    ci = O.dot(wi, m)
    F, ct = G.fresnel(torch.clamp(ci, min=0.0), torch.full_like(ci, eta))
    w_r = O.normalize(-wi + (2 * ci)[:, None] * m)
    e = 1.0 / eta
    w_t = O.normalize(-e * wi + (e * ci - ct)[:, None] * m)
    ok = ci > 0
    r_ok = ok & (O.dot(w_r, nn) > 0)
    t_ok = ok & (O.dot(w_t, nn) < 0) & (F < 1.0)
    g_r = O.ggx_g1(O.dot(w_r, nn), alpha); g_t = O.ggx_g1(O.dot(w_t, nn), alpha)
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
            _, _, F = O.smooth_interact(dm, nm, ins, dom.ior)
            tr[m] = F; tt[m] = 1 - F
            continue
        k = int(m.sum())
        rep = lambda x: x.repeat_interleave(M, 0)
        _, wt_r, _, wt_t = O.rough_interact(rep(dm), rep(nm), ins, dom.ior, dom.alpha, gen)
        tr[m] = wt_r.view(k, M).mean(1); tt[m] = wt_t.view(k, M).mean(1)
    return {'tr': tr, 'tt': tt}


def lobe_samples(dom, cos_i, side, gen, M):
    """Fresh physical facet-slope samples per input: {branch: (s1, s2, weight)} [k, M] in the response130 slope frame."""
    d, n_out = frame_inputs(cos_i, side)
    k = cos_i.shape[0]
    out = {key: [torch.zeros((k, M), dtype=DT, device=DEV) for _ in range(3)] for key in ('r', 't')}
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
    d, n_out = frame_inputs(cos_i, side)
    X = torch.zeros((cos_i.shape[0], RS.NFEAT), dtype=torch.float32, device=DEV)
    tirs = torch.zeros(cos_i.shape[0], dtype=torch.bool, device=DEV)
    for sgn in (1, -1):
        m = side == sgn
        if not bool(m.any()):
            continue
        _, ci, _, _, ct, tir = RS.prior(d[m], n_out[m], sgn < 0, dom.ior)
        X[m] = RS.features(ci, torch.full_like(ci, float(sgn)), ct, tir)
        tirs[m] = tir
    return X, tirs


def sample(n, gen):
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    cos_i = (1 - u[:, 0]).clamp(min=1e-6)
    side = torch.where(u[:, 1] < 0.5, torch.ones_like(cos_i), -torch.ones_like(cos_i))
    return cos_i, side


def grid(n=4096):
    c = (torch.arange(n, dtype=DT, device=DEV) + 0.5) / n
    cos_i = torch.cat([c, c]); side = torch.cat([torch.ones_like(c), -torch.ones_like(c)])
    return cos_i, side


LAM = 4.0
M_LOBE = 64
LAM_LOBE = 0.01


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
        g = torch.Generator(device=DEV); g.manual_seed(seed)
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


def train(rough, seed, n_train, n_val, steps, batch=8192, lr=2e-3, M=128, log=None):
    t0 = time.time()
    torch.manual_seed(seed)
    dom = material_domain(rough)
    tr = Pool(dom, n_train, seed * 10 + 1, M)
    va = Pool(dom, n_val, seed * 10 + 2, M)
    t_data = time.time() - t0
    net = RS.Net(rough).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=DEV); g.manual_seed(seed * 10 + 3)
    hist = []
    nl = batch // 8
    gv = torch.Generator(device=DEV); gv.manual_seed(seed * 10 + 4)
    nv = min(va.n, 4096)
    lob_v = lobe_samples(dom, va.cos_i[:nv], va.side[:nv], gv, M_LOBE) if rough else None
    for it in range(steps):
        idx = torch.randint(0, tr.n, (batch,), generator=g, device=DEV)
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


@torch.no_grad()
def interface_eval(net, rough, seed=None, M=1024, n_grid=4096):
    """Held interface accuracy per block (K_ee exterior reflection, K_ie entry transmission, K_ii interior reflection, K_ei exit
    transmission) on the dense grid (fresh rough targets with M samples), plus the near-critical band and the C4 prior control."""
    dom = material_domain(rough)
    cos_i, side = grid(n_grid)
    g = torch.Generator(device=DEV); g.manual_seed(1302000)
    T = targets(dom, cos_i, side, g, M)
    X, tir = inputs_features(dom, cos_i, side)
    y = net.eval_fixed(X)
    tr, tt, lob = RS.decode_out(y, tir, rough)
    tr, tt = tr.double(), tt.double()
    F0 = ((dom.ior - 1) / (dom.ior + 1)) ** 2
    pr_r = torch.where(tir, torch.ones_like(tr), torch.full_like(tr, F0)); pr_t = 1 - pr_r
    cos_c = math.sqrt(1 - 1 / dom.ior ** 2)
    out = {}
    blocks = {'K_ee': (side > 0, 'r'), 'K_ie': (side > 0, 't'), 'K_ii': (side < 0, 'r'), 'K_ei': (side < 0, 't')}
    for name, (m, br) in blocks.items():
        p = (tr if br == 'r' else tt)[m]; t = T['t' + br][m]; c = (pr_r if br == 'r' else pr_t)[m]
        r = {'mean_target': float(t.mean()), 'mean_pred': float(p.mean()), 'mae': float((p - t).abs().mean()),
             'max_abs': float((p - t).abs().max()), 'mae_prior_C4': float((c - t).abs().mean()),
             'pred_std': float(p.std()), 'target_std': float(t.std())}
        if name in ('K_ii', 'K_ei'):
            band = (cos_i[m] - cos_c).abs() < 0.02
            r['near_critical_mae'] = float((p - t)[band].abs().mean()); r['near_critical_max'] = float((p - t)[band].abs().max())
            r['near_critical_prior_mae'] = float((c - t)[band].abs().mean())
        if rough:
            r.update(lobe_compare(dom, net, cos_i[m][::max(1, n_grid // 256)], side[m][::max(1, n_grid // 256)], br))
        out[name] = r
    out['passive_max_total'] = float((tr + tt).max())
    out['tir_transmission_max'] = float(tt[tir].max()) if (not rough and bool(tir.any())) else None
    return out


def wquantile(x, w, q):
    xs, i = torch.sort(x, 1)
    ws = torch.gather(w, 1, i)
    c = torch.cumsum(ws, 1)
    c = c / c[:, -1:].clamp(min=1e-30)
    j = torch.searchsorted(c, torch.full((x.shape[0], 1), q, dtype=c.dtype, device=c.device)).clamp(max=x.shape[1] - 1)
    return torch.gather(xs, 1, j)[:, 0]


@torch.no_grad()
def lobe_compare(dom, net, cos_i, side, br, M=2048, seed=1302100):
    """Outgoing-direction distribution of one branch, learned vs physical: throughput-weighted quantiles (50 / 90 %) of the angle
    between the outgoing direction and the macro prior direction, per input; mean absolute quantile difference [deg]."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    d, n_out = frame_inputs(cos_i, side)
    res = {}
    out = {f'q{q}': [] for q in (50, 90)}
    tq = {f'q{q}': [] for q in (50, 90)}
    for sgn in (1, -1):
        msk = side == sgn
        if not bool(msk.any()):
            continue
        k = int(msk.sum())
        rep = lambda x: x.repeat_interleave(M, 0)
        dm, nm = rep(d[msk]), rep(n_out[msk])
        ins = sgn < 0
        w_r, wt_r, w_t, wt_t, _, nn = rough_samples(dm, nm, ins, dom.ior, dom.alpha, g)
        _, _, w_m, w_s, _, _ = RS.prior(dm, nm, ins, dom.ior)
        w0 = w_m if br == 'r' else w_s
        wp, wtp = (w_r, wt_r) if br == 'r' else (w_t, wt_t)
        lr, tr_, lt, tt_, _ = RS.LearnK(dom, net).interact(dm, nm, ins, g)
        wl = lr if br == 'r' else lt
        for key, (w, wt) in (('phys', (wp, wtp)), ('learn', (wl, torch.ones_like(wtp)))):
            ang = torch.rad2deg(torch.acos(O.dot(w, w0).clamp(-1, 1))).view(k, M)
            ww = wt.view(k, M)
            for q in (50, 90):
                (tq if key == 'phys' else out)[f'q{q}'].append(wquantile(ang, ww, q / 100))
    for q in (50, 90):
        t = torch.cat(tq[f'q{q}']); p = torch.cat(out[f'q{q}'])
        res[f'lobe_q{q}_target_deg'] = float(t.mean()); res[f'lobe_q{q}_mae_deg'] = float((p - t).abs().mean())
    return res
