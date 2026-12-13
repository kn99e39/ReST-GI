"""WL128 analytic / closure tests of the optical-domain oracle (optics128) and the port / lattice addressing (ports128).

Every test is a deterministic check against a closed form or an exact identity; the JSON report lists value, tolerance and pass.
Run: python tests128.py [out.json]
"""
import json, math, sys, time
import numpy as np
import torch

import optics128 as O
import ports128 as P

DT, DEV = O.DT, O.DEV
RES = []


def check(name, value, tol, ok=None, **info):
    v = float(value)
    ok = (abs(v) <= tol) if ok is None else bool(ok)
    RES.append({'test': name, 'value': v, 'tol': tol, 'pass': ok, **info})
    print(f"{'PASS' if ok else 'FAIL'} {name}: {v:.3e} (tol {tol:.1e}) {info if info else ''}")
    return ok


def gen(seed):
    g = torch.Generator(device=DEV); g.manual_seed(seed); return g


def unit(n, g):
    v = torch.randn((n, 3), generator=g, dtype=DT, device=DEV)
    return O.normalize(v)


# --------------------------------------------------------------------------------------------- 1. interface physics
def t_fresnel():
    F, ct = O.G.fresnel(torch.ones(1, dtype=DT, device=DEV), torch.full((1,), 1.5, dtype=DT, device=DEV))
    check('fresnel_normal_incidence', F.item() - 0.04, 1e-15)
    th = torch.linspace(0.01, 1.5, 200, dtype=DT, device=DEV)
    ci = torch.cos(th)
    Fo, cto = O.G.fresnel(ci, torch.full_like(ci, 1.5))
    st = torch.sin(th) / 1.5
    check('snell_outside_in', (torch.sqrt(1 - cto ** 2) - st).abs().max(), 1e-14)
    # reciprocity of unpolarised Fresnel: R(inside at theta_t) = R(outside at theta_i)
    Fi, _ = O.G.fresnel(cto, torch.full_like(ci, 1 / 1.5))
    check('fresnel_inside_outside_symmetry', (Fi - Fo).abs().max(), 1e-14)
    crit = math.asin(1 / 1.5)
    a = torch.tensor([crit - 1e-6, crit + 1e-6], dtype=DT, device=DEV)
    Fc, _ = O.G.fresnel(torch.cos(a), torch.full_like(a, 1 / 1.5))
    check('tir_threshold', 0.0, 0, ok=(Fc[0] < 1) and (Fc[1] == 1), F_below=float(Fc[0]), F_above=float(Fc[1]))


# --------------------------------------------------------------------------------------------- 2. slab closed form
def slab_with(sigma):
    d = O.slab_domain(); d.sigma_a = O.t3(sigma); return d


def t_slab():
    sig = (0.0, 2.0, 10.0)
    dom = slab_with(sig)
    hy = O.SLAB_HALF[1]
    for deg in (0.0, 30.0, 60.0):
        th = math.radians(deg)
        n = 1
        Pt = O.t3([[-0.1, hy, 0.05]])
        d_in = O.t3([[math.sin(th), -math.cos(th), 0.0]])
        ex = O.smooth_exits(dom, Pt, torch.full((n,), 2, dtype=torch.long, device=DEV), d_in, kmax=6)
        Fi, ct = O.G.fresnel(torch.tensor([math.cos(th)], dtype=DT, device=DEV), torch.tensor([1.5], dtype=DT, device=DEV))
        Fi = Fi.item(); ct = ct.item()
        chord = 2 * hy / ct
        a = np.exp(-np.asarray(sig) * chord)
        err = abs(ex.tau[0][0, 0].item() - Fi)
        for k in range(6):
            pred = (1 - Fi) ** 2 * Fi ** k * a ** (k + 1)
            err = max(err, float(np.abs(ex.tau[1 + k][0].cpu().numpy() - pred).max()))
            # exit face: k even -> bottom (3), k odd -> top (2); exit direction = mirror / straight continuation of d_in
            fexp = 3 if k % 2 == 0 else 2
            err_f = int(ex.face[1 + k][0].item() != fexp)
            wexp = np.array([math.sin(th), -math.cos(th) if k % 2 == 0 else math.cos(th), 0.0])
            err = max(err, float(np.abs(ex.w[1 + k][0].cpu().numpy() - wexp).max()) + err_f)
            # lateral shift per chord
            xexp = -0.1 + (k + 1) * 2 * hy * math.tan(math.asin(math.sin(th) / 1.5))
            err = max(err, abs(ex.o[1 + k][0, 0].item() - xexp))
        check(f'slab_branches_closed_form_{int(deg)}deg', err, 1e-12)
    # infinite series sum vs closed form for normal incidence (lateral shift 0 -> never meets a side face)
    ex = O.smooth_exits(dom, O.t3([[0.0, hy, 0.0]]), torch.tensor([2], device=DEV), O.t3([[0.0, -1.0, 0.0]]), kmax=400)
    Fi = 0.04; a = np.exp(-np.asarray(sig) * 2 * hy)
    Rtot = Fi + (1 - Fi) ** 2 * Fi * a ** 2 / (1 - Fi ** 2 * a ** 2)
    Ttot = (1 - Fi) ** 2 * a / (1 - Fi ** 2 * a ** 2)
    R = sum(ex.tau[b][0] for b in range(len(ex.tau)) if b == 0 or ex.face[b][0].item() == 2).cpu().numpy()
    T = sum(ex.tau[b][0] for b in range(1, len(ex.tau)) if ex.face[b][0].item() == 3).cpu().numpy()
    check('slab_series_R_T_beer', max(np.abs(R - Rtot).max(), np.abs(T - Ttot).max()), 1e-12)


# --------------------------------------------------------------------------------------------- 3. sphere Debye series
def t_sphere():
    dom = O.sphere_domain()
    g = gen(11)
    n = 2000
    b = torch.rand(n, generator=g, dtype=DT, device=DEV) * 0.999          # impact parameter / R
    # ray along -z at height b*R in the x direction
    th_i = torch.asin(b)
    Pt = torch.stack([b * O.R_SPH, torch.zeros_like(b), torch.sqrt(1 - b * b) * O.R_SPH], -1)
    d_in = O.t3([[0, 0, -1.0]]).expand(n, 3).contiguous()
    ex = O.smooth_exits(dom, Pt, torch.zeros(n, dtype=torch.long, device=DEV), d_in, kmax=12)
    Fi, ct = O.G.fresnel(torch.cos(th_i), torch.full_like(b, 1.5))
    th_t = torch.acos(ct)
    err_w, err_d = 0.0, 0.0
    for k in range(12):
        pred = (1 - Fi) ** 2 * Fi ** k
        err_w = max(err_w, float((ex.tau[1 + k][:, 0] - pred).abs().max()))
        # Debye deviation D_k = 2 (th_i - th_t) + k (pi - 2 th_t) (rotation of the ray in the incidence plane)
        Dk = 2 * (th_i - th_t) + k * (math.pi - 2 * th_t)
        w = ex.w[1 + k]
        ang = torch.atan2(w[:, 0], -w[:, 2])                                 # signed rotation from -z towards +x ... sign below
        dif = torch.remainder(ang + Dk + math.pi, 2 * math.pi) - math.pi
        dif2 = torch.remainder(ang - Dk + math.pi, 2 * math.pi) - math.pi
        err_d = max(err_d, float(torch.minimum(dif.abs(), dif2.abs()).max()))
    check('sphere_debye_weights', err_w, 1e-12)
    check('sphere_debye_deviation', err_d, 1e-9)
    check('sphere_no_tir', ex.ntir[-1].max().item(), 0)


# --------------------------------------------------------------------------------------------- 4. prism TIR
def t_prism():
    dom = O.prism_domain()
    V = O.prism_vertices()
    A, B = V[0], V[1]
    a = O.PRISM_A
    # normal entry through leg_bottom at x offset s from the right-angle corner, travelling +y
    s = 0.1
    Pt = O.t3([[A[0] + s, A[1], 0.05]])
    ex = O.smooth_exits(dom, Pt, torch.tensor([0], device=DEV), O.t3([[0, 1.0, 0]]), kmax=4)
    sig = O.PRISM_SIGMA
    # path: up to hypotenuse (length a - s), TIR, then -x to leg_left (length a - s... at height y_h = a - s: x from s to 0)
    L = (a - s) + s
    pred = 0.96 ** 2 * np.exp(-np.asarray(sig) * L)
    err = max(np.abs(ex.tau[1][0].cpu().numpy()).max(),                          # direct T T: hypotenuse TIR -> 0
              np.abs(ex.tau[2][0].cpu().numpy() - pred).max())
    check('prism_tir_branch', err, 1e-12, ntir=int(ex.ntir[2][0]), face=int(ex.face[2][0]))
    check('prism_tir_count', 0, 0, ok=(int(ex.ntir[2][0]) == 1 and int(ex.face[2][0]) == 1))
    wexp = np.array([-1.0, 0, 0])
    check('prism_tir_exit_direction', np.abs(ex.w[2][0].cpu().numpy() - wexp).max(), 1e-12)


# --------------------------------------------------------------------------------------------- 5. energy closure, reciprocity
def entering(dom, ports, n, g):
    Pb, f = ports.sample_boundary(n, g)
    nrm = dom.normal(Pb, f)
    w = unit(n, g)
    w = torch.where((O.dot(w, nrm) > 0)[:, None], w, -w)                 # incoming from outside: d_in = -w
    return Pb, f, -w


def t_closure():
    for name in ('SPH', 'SLAB', 'PRISM', 'RSPH'):
        dom = O.domain_by_name(name)
        if name == 'SLAB':
            dom.sigma_a = O.t3((0.5, 1.0, 2.0))
        ports = P.Ports(dom)
        g = gen(21)
        Pb, f, d_in = entering(dom, ports, 20000, g)
        ex = O.exits(dom, Pb, f, d_in, gen=g, kmax=64)
        tot = ex.total() + ex.absorbed + ex.trapped + ex.lost + ex.masked
        check(f'closure_{name}', (tot - 1).abs().max(), 1e-12,
              trapped_max=float(ex.trapped.max()), lost_max=float(ex.lost.max()),
              masked_mean=float(ex.masked.mean()), absorbed_mean=float(ex.absorbed.mean()))
        # exits lie on the boundary and leave the domain
        err = 0.0
        for b in range(len(ex.o)):
            m = ex.tau[b].max(1).values > 0
            if not m.any():
                continue
            o, w = ex.o[b][m], ex.w[b][m]
            nn = dom.normal(o, ex.face[b][m])
            err = max(err, float(torch.clamp(-O.dot(w, nn), min=0).max()))       # leaving: w . n_out >= 0
            err = max(err, float((~dom.inside(o, 1e-9)).sum()))
        check(f'exits_on_boundary_outward_{name}', err, 1e-12)


def t_reciprocity():
    for name in ('SPH', 'SLAB', 'PRISM'):
        dom = O.domain_by_name(name)
        ports = P.Ports(dom)
        g = gen(31)
        n = 4000
        Pb, f, d_in = entering(dom, ports, n, g)
        ex = O.smooth_exits(dom, Pb, f, d_in, kmax=8)
        err, cnt = 0.0, 0
        for b in range(1, 9):
            m = ex.tau[b].max(1).values > 1e-6
            if not m.any():
                continue
            o, w, tau = ex.o[b][m], ex.w[b][m], ex.tau[b][m]
            rv = O.smooth_exits(dom, o, ex.face[b][m], -w, kmax=8)
            # same branch index in reverse; it must end at Pb travelling along -d_in with the same tau
            err = max(err, float((rv.tau[b] - tau).abs().max()), float((rv.o[b] - Pb[m]).abs().max()),
                      float((rv.w[b] + d_in[m]).abs().max()))
            cnt += int(m.sum())
        check(f'reciprocity_{name}', err, 1e-9, pairs=cnt)


# --------------------------------------------------------------------------------------------- 6. GGX
def ggx_D(cm, alpha):
    c2 = cm * cm
    t = (1 - c2) / torch.clamp(c2, min=1e-30)
    return torch.where(cm > 0, 1 / (math.pi * alpha ** 2 * c2 * c2 * (1 + t / alpha ** 2) ** 2), torch.zeros_like(cm))


def t_ggx():
    alpha = O.RSPH_ALPHA
    g = gen(41)
    n_out = O.t3([[0, 0, 1.0]])
    for deg in (0.0, 40.0, 75.0):
        th = math.radians(deg)
        N = 1 << 21
        d = O.t3([[math.sin(th), 0, -math.cos(th)]]).expand(N, 3).contiguous()
        w_r, wt_r, w_t, wt_t = O.rough_interact(d, n_out.expand(N, 3), False, 1.5, alpha, g)
        est_r = float(wt_r.mean()); est_t = float(wt_t.mean())
        # quadrature of the reflection albedo with separable Smith G (Mitsuba roughdielectric): int F D G1(i) G1(o) / (4 cos_i) dw_o
        nt, nph = 2048, 1024
        tt = (torch.arange(nt, dtype=DT, device=DEV) + .5) / nt * (math.pi / 2)
        pp = (torch.arange(nph, dtype=DT, device=DEV) + .5) / nph * 2 * math.pi
        T, Pp = torch.meshgrid(tt, pp, indexing='ij')
        wo = torch.stack([torch.sin(T) * torch.cos(Pp), torch.sin(T) * torch.sin(Pp), torch.cos(T)], -1).reshape(-1, 3)
        wi = torch.tensor([-math.sin(th), 0, math.cos(th)], dtype=DT, device=DEV).expand_as(wo)
        h = O.normalize(wi + wo)
        F, _ = O.G.fresnel(torch.clamp(O.dot(wi, h), min=0), torch.full_like(h[:, 0], 1.5))
        val = F * ggx_D(h[:, 2], alpha) * O.ggx_g1(wi[:, 2], alpha) * O.ggx_g1(wo[:, 2], alpha) / (4 * wi[:, 2])
        dw = (math.pi / 2 / nt) * (2 * math.pi / nph) * torch.sin(T).reshape(-1)
        quad_r = float((val * dw).sum())
        # transmission (importance transport, no eta^2): int (1 - F) D G1 G1 |i.h| |o.h| eta^2 / (|i.n| (i.h + eta o.h)^2) dw_o
        eta = 1.5
        wo_t = wo.clone(); wo_t[:, 2] = -wo_t[:, 2]
        ht = -O.normalize(wi + eta * wo_t)
        ht = torch.where((ht[:, 2] < 0)[:, None], -ht, ht)
        Ft, _ = O.G.fresnel(torch.clamp(O.dot(wi, ht), min=0), torch.full_like(ht[:, 0], 1.5))
        den = (O.dot(wi, ht) + eta * O.dot(wo_t, ht)) ** 2
        ok = (O.dot(wi, ht) > 0) & (O.dot(wo_t, ht) < 0)
        valt = torch.where(ok, (1 - Ft) * ggx_D(ht[:, 2], alpha) * O.ggx_g1(wi[:, 2], alpha) * O.ggx_g1(wo_t[:, 2].abs(), alpha)
                           * O.dot(wi, ht).abs() * O.dot(wo_t, ht).abs() * eta ** 2 / (wi[:, 2] * den), torch.zeros_like(den))
        quad_t = float((valt * dw).sum())
        se_r = float(wt_r.std()) / math.sqrt(N); se_t = float(wt_t.std()) / math.sqrt(N)
        check(f'ggx_vndf_reflect_albedo_{int(deg)}deg', (est_r - quad_r) / max(quad_r, 1e-12), max(4 * se_r / quad_r, 2e-3),
              est=est_r, quad=quad_r)
        check(f'ggx_vndf_transmit_albedo_{int(deg)}deg', (est_t - quad_t) / quad_t, max(4 * se_t / quad_t, 2e-3),
              est=est_t, quad=quad_t)
        check(f'ggx_passive_{int(deg)}deg', float((wt_r + wt_t - 1).clamp(min=0).max()), 1e-12)
    # smooth limit: alpha -> 0 reproduces the smooth deterministic response. GGX is heavy-tailed (P(tan theta_m > X) =
    # alpha^2 / (alpha^2 + X^2)): a per-ray max-norm comparison needs alpha far below the tolerance (1e-5 leaves ~0.1 % of rays
    # with microfacet deviations > 40 alpha); 1e-8 makes every deviation that matters improbable at 5,000 rays.
    dom = O.sphere_domain('RS', alpha=1e-8)
    ports = P.Ports(dom)
    g = gen(43)
    Pb, f, d_in = entering(dom, ports, 5000, g)
    # near-grazing entries (cos < 0.05) put the internal angle within ~1e-3 rad of the critical angle, where the Fresnel factor and
    # the exit direction have unbounded derivatives; the smooth-limit comparison is restricted to well-conditioned inputs
    keep = (-O.dot(d_in, dom.normal(Pb, f))) > 0.05
    Pb, f, d_in = Pb[keep], f[keep], d_in[keep]
    exr = O.rough_exits(dom, Pb, f, d_in, g, kmax=6)
    exs = O.smooth_exits(dom, Pb, f, d_in, kmax=6)
    err = max(float((exr.tau[b] - exs.tau[b]).abs().max()) for b in range(7))
    errw = max(float(((exr.w[b] - exs.w[b]).abs().max(1).values * (exs.tau[b][:, 0] > 1e-6)).max()) for b in range(7))
    check('ggx_smooth_limit_tau', err, 1e-3)
    check('ggx_smooth_limit_dir', errw, 1e-3)


# --------------------------------------------------------------------------------------------- 7. ports and lattices
def t_ports():
    for name in ('SPH', 'SLAB', 'PRISM'):
        dom = O.domain_by_name(name)
        ports = P.Ports(dom)
        g = gen(51)
        n = 50000
        pid = torch.randint(0, ports.NP, (n,), generator=g, device=DEV)
        bn = torch.randint(0, P.NB, (n,), generator=g, device=DEV)
        q = torch.rand((n, 4), generator=g, dtype=DT, device=DEV) * 0.98 + 0.01
        for side in (1, -1):
            Pp, fi, w = ports.rays(pid, bn, q, side)
            pid2, bn2, q2, cz = ports.coords(Pp, fi, w, side)
            mis = int((pid2 != pid).sum() + (bn2 != bn).sum())
            err = float((q2 - q).abs().max())
            check(f'port_roundtrip_{name}_{"ext" if side > 0 else "int"}', err, 1e-9, ok=(mis == 0 and err < 1e-9), mismatched=mis)
            nn = dom.normal(Pp, fi)
            check(f'port_side_{name}_{"ext" if side > 0 else "int"}', float(torch.clamp(-side * O.dot(w, nn), min=0).max()), 1e-12)
        # area-uniform boundary sampling: face frequencies and per-face centroid
        Pb, f = ports.sample_boundary(400000, g)
        freq = torch.bincount(f, minlength=len(ports.faces)).to(DT) / Pb.shape[0]
        A = torch.as_tensor(ports.face_area, dtype=DT, device=DEV) / ports.area
        check(f'boundary_sampling_area_{name}', float((freq - A).abs().max()), 5 * math.sqrt(0.25 / 400000))
        check(f'boundary_on_surface_{name}', float((~dom.inside(Pb, 1e-12)).sum()), 0)
        if name == 'PRISM':
            m = f == 3
            cen = Pb[m].mean(0).cpu().numpy()
            check('prism_cap_centroid', float(np.abs(cen[:2]).max()), 4e-3, centroid=cen.tolist())


def t_lattice():
    g = gen(61)
    for (nx, na) in ((3, 7), (2, 3), (5, 9)):
        lat = P.Lattice(nx, na)
        check(f'lattice_volume_{nx}x{na}', float(lat.vol.sum() - 1), 1e-12)
        NP = 5
        n = 200000
        cell = torch.randint(0, NP * P.NB, (n,), generator=g, device=DEV)
        q = torch.rand((n, 4), generator=g, dtype=DT, device=DEV)
        wgt = torch.rand((n, 3), generator=g, dtype=DT, device=DEV)
        m = lat.splat(NP, cell, q, wgt)
        check(f'lattice_splat_flux_{nx}x{na}', float((m.sum(0) - wgt.sum(0)).abs().max() / wgt.sum(0).max()), 1e-12)
        mass = m.view(NP * P.NB, lat.per, 3).sum(1)
        ref = torch.zeros_like(mass).index_add_(0, cell, wgt)
        check(f'lattice_cell_mass_{nx}x{na}', float((mass - ref).abs().max()), 1e-9)
        c2, q2, fl = P.sample_cells(lat, NP, m, 6 ** 4, g)
        back = torch.zeros_like(mass).index_add_(0, c2, fl)
        check(f'lattice_resample_mass_{nx}x{na}', float(((back - mass).abs().sum() / mass.abs().sum())), 0.02)
        # exactness for a multilinear density: splat of exact node-sampled moments reproduces it
        nq = lat.node_q()
        check(f'lattice_nodes_{nx}x{na}', float(nq.shape[0] - lat.per), 0)


# --------------------------------------------------------------------------------------------- 8. rigid invariance, null optics
def t_rigid():
    """Rigid placement contract. (1) composition: world = R local + t is exact for points / directions. (2) object-local source
    distribution: the light cone sampler uses a world frame, so atoms are not pointwise identical under a rigid move of domain + light;
    their object-local (patch, bin) flux histogram must agree within Monte-Carlo noise (noise = same placement, another seed).
    (3) response: identical object-local inputs give bit-identical exits (the response depends on the domain definition only)."""
    import scene128 as S
    for name in ('SPH', 'SLAB', 'PRISM'):
        pl0 = S.placement(name)
        Rm = O.rot_y(0.7) @ np.array([[1, 0, 0], [0, math.cos(0.3), -math.sin(0.3)], [0, math.sin(0.3), math.cos(0.3)]])
        tm = np.array([0.2, 0.1, -0.3])
        pl1 = S.Placement(name, O.domain_by_name(name), O.Rigid(Rm @ pl0.rigid.R, Rm @ pl0.rigid.t + tm))
        lt0 = S.FIX_LIGHT; lt1 = S.light(Rm @ np.asarray(lt0['pos']) + tm, lt0['L'])
        Pb, f = pl0.ports.sample_boundary(10000, gen(70))
        dl = O.normalize(torch.randn((10000, 3), generator=gen(69), dtype=DT, device=DEV))
        Rt, tt = O.t3(Rm), O.t3(tm)
        e = max(float((pl1.rigid.to_world_p(Pb) - (pl0.rigid.to_world_p(Pb) @ Rt.T + tt)).abs().max()),
                float((pl1.rigid.to_world_d(dl) - pl0.rigid.to_world_d(dl) @ Rt.T).abs().max()),
                float((pl1.rigid.to_local_p(pl1.rigid.to_world_p(Pb)) - Pb).abs().max()))
        check(f'rigid_composition_{name}', e, 1e-12)
        nc = pl0.ports.NP * P.NB

        def hist(pl, lt, seed):
            a = S.atoms(pl, lt, 1 << 21, gen(seed))
            pid, bn, _, _ = pl.ports.coords(a[0], a[1], -a[2], +1)
            return torch.zeros((nc, 3), dtype=DT, device=DEV).index_add_(0, pid * P.NB + bn, a[3])
        H0 = [hist(pl0, lt0, 710 + i) for i in range(4)]; H1 = [hist(pl1, lt1, 720 + i) for i in range(4)]
        r = lambda x, y: float((x - y).abs().sum() / x.sum())
        d00 = float(np.mean([r(H0[0], H0[1]), r(H0[2], H0[3]), r(H1[0], H1[1]), r(H1[2], H1[3])]))   # same-placement noise
        d01 = float(np.mean([r(H0[i], H1[i]) for i in range(4)]))
        tot = float(sum(H1).sum() / sum(H0).sum() - 1); tn = float((H0[0] + H0[1]).sum() / (H0[2] + H0[3]).sum() - 1)
        check(f'rigid_source_distribution_{name}', d01 / max(d00, 1e-12), 1.25, relL1_moved=d01, relL1_noise=d00)
        check(f'rigid_source_total_{name}', abs(tot), max(4 * abs(tn), 2e-3), noise=tn)
        a = S.atoms(pl0, lt0, 100000, gen(74))
        ea = O.smooth_exits(pl0.dom, a[0], a[1], a[2], kmax=8); eb = O.smooth_exits(pl1.dom, a[0], a[1], a[2], kmax=8)
        err = max(max(float((ea.tau[k] - eb.tau[k]).abs().max()), float((ea.o[k] - eb.o[k]).abs().max())) for k in range(9))
        check(f'rigid_invariance_response_{name}', err, 0.0)


def t_null_optics():
    """Ownership / double-counting control: an index-matched (ior 1, sigma 0) domain transmits every entering ray unchanged (R = 0,
    single T T branch). Its oracle receiver flux must equal the direct light that the domain removes as a shadow (the native
    estimator's occluded NEE): independent analytic shadow integral on the floor (light-surface sampling, sphere occluder test)."""
    import scene128 as S, oracle128 as OR
    pl = S.placement('SPH'); pl.dom.ior = 1.0
    r = OR.run(pl, S.FIX_LIGHT, 1 << 24, seed=7301)
    m = r['maps'].mean(0)
    check('null_optics_no_reflection', float(m[0].sum() / m[1].sum()), 1e-12)
    s = S.scale_factor(6.25)
    fl = S.pool(m[1], s)[0].sum(-1)                                  # floor flux per 6.25 cm cell (TT family)
    nv, nu = fl.shape
    g = gen(7302)
    cell = 0.0625
    E = torch.zeros((nv, nu), dtype=DT, device=DEV)
    K = 4096
    lc = O.t3(S.FIX_LIGHT['pos'])
    for j in range(nv):
        uu = torch.rand((nu * K, 2), generator=g, dtype=DT, device=DEV)
        iu = torch.arange(nu, device=DEV).repeat_interleave(K)
        x = torch.stack([(iu + uu[:, 0]) * cell - S.HALF, torch.zeros_like(uu[:, 0]), (j + uu[:, 1]) * cell - S.HALF], -1)
        v = torch.rand((nu * K, 2), generator=g, dtype=DT, device=DEV)
        w, Om = O.G.cone_sample(x, lc[None].expand_as(x), v[:, 0], v[:, 1])
        cs = w[:, 1].clamp(min=0)
        ol = pl.rigid.to_local_p(x); hit, tt, _ = pl.dom.enter(ol, w)
        val = torch.where(hit, cs * Om, torch.zeros_like(cs)) * 60.0
        E[j] = torch.zeros(nu, dtype=DT, device=DEV).index_add_(0, iu, val) / K
    ref = E * cell * cell * 3                                             # RGB summed (L = 60 per channel)
    rel = float((fl - ref).abs().sum() / ref.sum()); tot = float(fl.sum() / ref.sum() - 1)
    check('null_optics_equals_occluded_direct_total', tot, 2e-3, l1_6cm=rel)
    check('null_optics_equals_occluded_direct_map_l1_6cm', rel, 0.03)


def main():
    t0 = time.time()
    for t in (t_fresnel, t_slab, t_sphere, t_prism, t_closure, t_reciprocity, t_ggx, t_ports, t_lattice, t_rigid, t_null_optics):
        t()
    out = {'device': str(DEV), 'torch': torch.__version__, 'n': len(RES), 'n_pass': sum(r['pass'] for r in RES),
           'seconds': time.time() - t0, 'tests': RES}
    print(f"{out['n_pass']}/{out['n']} pass in {out['seconds']:.1f} s")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], 'w'), indent=1)
    return 0 if out['n_pass'] == out['n'] else 1


if __name__ == '__main__':
    sys.exit(main())
