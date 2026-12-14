"""WL132 core tests (torch only). Run: python tests132.py  (any stack with torch; GPU if available).

T1 scalar parity: ECROH2(SCALAR).factors + apply_h2 + bin_mean_tables == model86.ECRO.apply (single and global), same weights.
T2 trunk parity: ECROH2(Basis()).factors c/a/Q/P == model86.ECRO.factors bitwise (phi is an addition only).
T3 hats: spatial / angular partition of unity, masses sum to 1, phi mass-normalised.
T4 functional scalar compatibility: node-mass mean of the functional single-flight latent == scalar flight on the node-mass mean
   source (exact up to float rounding) when all spatial sender hats are equal to the mass (uniform sender interpolation).
T5 linearity / non-negativity of the functional chain (superposition, zero -> zero).
T6 active-node rule on a partially covered chart (triangle + diagonal sliver; inactive nodes), with exact masses (set_mass_exact):
   partition of unity of h~, deposit identity sum_s m~_s (h~_s / m~_s) = 1, zero weight on inactive nodes, fallback behaviour
   (raw hats only on inactive nodes -> uniform over active, hat_diag leak / fallback), m~ vs an independent high-count Monte Carlo,
   and a functional flight with a non-uniform sender: inactive-node activations have no influence, receiver inactive nodes get 0,
   deposit scalar compatibility sum_s m~_s e_s == scalar flight of the hat-interpolated sender.
T7 exact chart integrator (fan_cells + fan_integrate) vs brute-force quadrature on random triangles (incl. collinear projections):
   int h_s dA and int h_s (a + b u + c v) dA; and the exact mass of full rectangles == analytic tent masses to float64 rounding.
"""
import math, sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core132 as C  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class FakeGS:
    def __init__(self, N, K, dev, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.N = N
        self.cen = torch.rand(N, 3, generator=g).to(dev) * 4 - 2
        n = torch.randn(N, 3, generator=g); self.nrm = (n / n.norm(dim=1, keepdim=True)).to(dev)
        t = torch.randn(N, 3, generator=g); t = t - (t * n).sum(1, keepdim=True) * n
        self.tan = (t / t.norm(dim=1, keepdim=True)).to(dev)
        self.area = (torch.rand(N, generator=g) * 0.05 + 0.01).to(dev)
        self.mat = torch.randint(0, 6, (N,), generator=g).to(dev)
        hit = torch.randint(-1, N, (N, K), generator=g)
        self.hit = hit.to(dev)
        self.dbin = torch.randint(0, C.NB, (N, K), generator=g).to(dev)


def t1_t2(res):
    torch.manual_seed(1)
    N, K = 300, 512
    gs = FakeGS(N, K, DEV)
    nat = C.M86.ECRO().to(DEV)
    with torch.no_grad():
        for p in nat.parameters():
            p.add_(0.05 * torch.randn_like(p))
    s = torch.rand(2, N, C.NB, 3, device=DEV)
    with torch.no_grad():
        f0 = nat.factors(gs)
        B1 = nat.apply(f0, gs, s, use_global=False); B2 = nat.apply(f0, gs, s, use_single=False)
        h2s = C.ECROH2(C.SCALAR, native=nat).to(DEV)
        f1 = h2s.factors(gs)
        res['T2_trunk_bitwise_scalar'] = all(bool(torch.equal(f0[k], f1[k])) for k in 'caQP')
        h2f = C.ECROH2(C.Basis(), native=nat).to(DEV)
        f2 = h2f.factors(gs)
        res['T2_trunk_bitwise_functional'] = all(bool(torch.equal(f0[k], f2[k])) for k in 'caQP')
        rel = C.relation_from_native(gs, rw_shared=nat.rw)
        out = C.apply_h2(f1, gs, rel, s.unsqueeze(2), torch.ones(N, 1, device=DEV), C.SCALAR)
        Bs, Bt = C.bin_mean_tables(f1, out['y_single'], out['y_tail'], torch.ones(N, 1, device=DEV))
        rs = float((Bs - B1).abs().max() / B1.abs().max()); rt = float((Bt - B2).abs().max() / B2.abs().max())
        res['T1_single_max_rel'] = rs; res['T1_tail_max_rel'] = rt
        res['T1_pass'] = rs < 1e-5 and rt < 1e-5


def t3(res):
    b = C.Basis()
    u = torch.rand(10000, dtype=torch.float64); v = torch.rand(10000, dtype=torch.float64)
    h = b.spatial(u, v)
    res['T3_spatial_pou'] = float((h.sum(-1) - 1).abs().max())
    res['T3_spatial_mass_mc'] = h.mean(0).tolist()
    res['T3_angular_mass'] = b.angular_mass().tolist()
    res['T3_angular_mass_sum'] = float(b.angular_mass().sum())
    res['T3_pass'] = res['T3_spatial_pou'] < 1e-12 and abs(res['T3_angular_mass_sum'] - 1) < 1e-6


def t4_t5(res):
    torch.manual_seed(2)
    N, K = 200, 512
    gs = FakeGS(N, K, DEV, seed=3)
    b = C.Basis()
    h2 = C.ECROH2(b).to(DEV)
    with torch.no_grad():
        for p in h2.parameters():
            p.add_(0.05 * torch.randn_like(p))
        f = h2.factors(gs)
        mu = h2.mu
        res['T3_phi_mass_norm_err'] = float(((f['phi'] * mu).sum(-1) - 1).abs().max())
        S, A = b.S, b.A
        g = torch.Generator().manual_seed(5)
        mass = torch.full((N, S), 0.0, device=DEV)
        mass[:] = (C.tent_mass(3).view(3, 1) * C.tent_mass(3).view(1, 3)).flatten().to(DEV)
        # uniform sender interpolation: hs = mass (so interpolated u = mass-mean u); hr = hat / mass at random origins
        uo = torch.rand(N * K, generator=g).to(DEV); vo = torch.rand(N * K, generator=g).to(DEV)
        hr = b.spatial(uo, vo) / mass.repeat_interleave(K, 0)
        tz = torch.rand(N * K, generator=g).to(DEV); tp = torch.rand(N * K, generator=g).to(DEV)
        ga = b.angular(tz, tp)
        rw = h2.native.rw.view(1, K).expand(N, K).reshape(-1)
        rel = C.Relation(N, K, K // C.NB, gs.hit.reshape(-1), gs.dbin.reshape(-1), rw, hr=hr,
                         hs=mass.repeat_interleave(K, 0) * 0 + mass[0], ga=ga)
        sigma = torch.rand(2, N, S, C.NB, 3, device=DEV)
        out = C.apply_h2(f, gs, rel, sigma, mass, b)
        e = out['e']
        # scalar compatibility of the deposit: sum_s m_s e_s == scalar E1 of the same rays
        relS = C.Relation(N, K, K // C.NB, rel.hit, rel.dbin, rw, hr=torch.ones(N * K, 1, device=DEV),
                          hs=torch.ones(N * K, 1, device=DEV), ga=ga)
        u = C.node_activations(f, sigma)
        um = torch.einsum('ns,lnscr->lncr', mass, u).unsqueeze(2)
        eS = C.flight(f, relS, um, C.Basis(1, 1, 3, 3))
        em = torch.einsum('ns,lnsmc->lnmc', mass, e)
        res['T4_deposit_scalar_compat_max_rel'] = float((em - eS[:, :, 0]).abs().max() / eS.abs().max())
        # linearity
        s2 = torch.rand_like(sigma)
        o2 = C.apply_h2(f, gs, rel, s2, mass, b); o12 = C.apply_h2(f, gs, rel, sigma + s2, mass, b)
        res['T5_superposition_max_rel'] = float((o12['y_single'] - out['y_single'] - o2['y_single']).abs().max()
                                                / o12['y_single'].abs().max())
        oz = C.apply_h2(f, gs, rel, torch.zeros_like(sigma), mass, b)
        res['T5_zero'] = float(oz['y_single'].abs().max()) == 0.0
        res['T5_nonneg'] = bool((out['y_single'] >= 0).all())
        res['T45_pass'] = (res['T4_deposit_scalar_compat_max_rel'] < 1e-5 and res['T5_superposition_max_rel'] < 1e-5
                           and res['T5_zero'] and res['T5_nonneg'] and res['T3_phi_mass_norm_err'] < 1e-5)


def brute_tri(uv, area, fn, n=300):
    """Brute-force reference: centroid rule on the n x n regular subdivision of each triangle (n^2 sub-triangles; no clipping,
    no knowledge of the tent cells). uv [T, 3, 2], area [T] -> [T, k] float64 (numpy)."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    up = (i + j) < n
    c_up = np.stack([(i[up] + 1 / 3) / n, (j[up] + 1 / 3) / n], 1)
    dn = (i + j) < n - 1
    c_dn = np.stack([(i[dn] + 2 / 3) / n, (j[dn] + 2 / 3) / n], 1)
    bc = np.concatenate([c_up, c_dn])                       # n^2 centroids, each sub-triangle area = 1 / n^2 of the triangle
    out = []
    for t in range(uv.shape[0]):
        p = uv[t, 0] + bc[:, :1] * (uv[t, 1] - uv[t, 0]) + bc[:, 1:] * (uv[t, 2] - uv[t, 0])
        val = fn(torch.as_tensor(p[:, 0]), torch.as_tensor(p[:, 1])).numpy()
        out.append(val.mean(0) * area[t])
    return np.stack(out)


def t7(res):
    b = C.Basis()
    rng = np.random.default_rng(71)
    T = 40
    uv = rng.random((T, 3, 2))
    uv[0] = [[0.1, 0.1], [0.9, 0.9], [0.5, 0.5]]           # collinear projection (edge-on triangle)
    uv[1] = [[0.2, 0.7], [0.2, 0.7], [0.8, 0.1]]           # coincident corners (segment)
    uv[2] = [[0.5, 0.0], [0.5, 1.0], [0.0, 0.5]]           # corner and edge exactly on the cell lines
    area = rng.random(T) * 0.3 + 0.01                       # true areas (tilted pieces: unrelated to the projected area)
    fan = C.fan_cells(uv, area, np.arange(T), b)
    lin = rng.uniform(-1, 1, (T, 3)); lin[:, 0] = 1.0
    lt = torch.as_tensor(lin)
    f_h = lambda p, u, v: b.spatial(u, v)
    f_lin = lambda p, u, v: b.spatial(u, v) * (lt[p, 0] + lt[p, 1] * u + lt[p, 2] * v).unsqueeze(-1)
    ex_h = C.fan_integrate(fan, f_h, T).numpy()
    ex_lin = C.fan_integrate(fan, f_lin, T).numpy()
    ex_lin_l2 = C.fan_integrate(fan, f_lin, T, level=2).numpy()
    br_h = brute_tri(uv, area, lambda u, v: b.spatial(u, v))
    br_lin = np.stack([brute_tri(uv[t:t + 1], area[t:t + 1], lambda u, v, t=t: b.spatial(u, v) * (lin[t, 0] + lin[t, 1] * u + lin[t, 2] * v).unsqueeze(-1))[0]
                       for t in range(T)])
    sc = area.max()
    br_h150 = brute_tri(uv, area, lambda u, v: b.spatial(u, v), n=150)
    res['T7_brute_n150_vs_exact_max_abs_over_area'] = float(np.abs(ex_h - br_h150).max() / sc)   # O(1/n^2) brute-force error:
    res['T7_fan_stats'] = fan.stats                                                              # ~4x the n = 300 value
    res['T7_area_closure_max_rel'] = float(np.abs(ex_h.sum(1) - area).max() / sc)
    res['T7_hat_vs_brute_max_abs_over_area'] = float(np.abs(ex_h - br_h).max() / sc)
    res['T7_linear_vs_brute_max_abs_over_area'] = float(np.abs(ex_lin - br_lin).max() / sc)
    res['T7_linear_level0_vs_level2_max_abs_over_area'] = float(np.abs(ex_lin - ex_lin_l2).max() / sc)
    # negative control: a single 7-point rule on the UNclipped triangle (no cell split) must miss the kinks visibly
    lam = C.TRI_RULE5_PTS; w = C.TRI_RULE5_W
    q = np.einsum('pj,tjc->tpc', lam, uv)
    nc = np.einsum('tpk,p,t->tk', b.spatial(torch.as_tensor(q[..., 0]), torch.as_tensor(q[..., 1])).numpy(), w, area)
    res['T7_negative_control_unclipped_rule_max_abs_over_area'] = float(np.abs(nc - br_h).max() / sc)
    # full rectangles: two triangles covering [0, 1]^2 (true size wx x wy) -> analytic tent masses (exact up to float64 rounding)
    errs = []
    for k, (wx, wy) in enumerate(((1.0, 1.0), (0.37, 0.011), (3.3, 0.2))):
        for bas in (C.Basis(), C.Basis(4, 2, 1, 1), C.Basis(2, 5, 1, 1)):
            uvr = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], np.float64)
            fr = C.fan_cells(uvr, np.array([0.5, 0.5]) * wx * wy, np.zeros(2, np.int64), bas)
            m = C.fan_integrate(fr, lambda p, u, v, bb=bas: bb.spatial(u, v), 1).numpy()[0] / (wx * wy)
            an = (C.tent_mass(bas.su, torch.float64).view(-1, 1) * C.tent_mass(bas.sv, torch.float64).view(1, -1)).flatten().numpy()
            errs.append(float(np.abs(m - an).max()))
    res['T7_full_rectangle_exact_vs_analytic_max_abs'] = max(errs)
    # sub-rectangle with an interior corner: analytic tent_interval_mass product
    uvr = np.array([[[0.13, 0.21], [0.77, 0.21], [0.77, 0.94]], [[0.13, 0.21], [0.77, 0.94], [0.13, 0.94]]], np.float64)
    A_ = (0.77 - 0.13) * (0.94 - 0.21)
    fr = C.fan_cells(uvr, np.array([0.5, 0.5]) * A_, np.zeros(2, np.int64), b)
    m = C.fan_integrate(fr, f_h, 1).numpy()[0]
    an = np.outer(C.tent_interval_mass(3, 0.13, 0.77), C.tent_interval_mass(3, 0.21, 0.94)).flatten()
    res['T7_subrectangle_exact_vs_analytic_max_abs'] = float(np.abs(m - an).max())
    res['T7_pass'] = (res['T7_hat_vs_brute_max_abs_over_area'] < 1e-5 and res['T7_linear_vs_brute_max_abs_over_area'] < 1e-5
                      and res['T7_linear_level0_vs_level2_max_abs_over_area'] < 1e-13 and res['T7_area_closure_max_rel'] < 1e-13
                      and res['T7_full_rectangle_exact_vs_analytic_max_abs'] < 1e-14
                      and res['T7_subrectangle_exact_vs_analytic_max_abs'] < 1e-14
                      and res['T7_negative_control_unclipped_rule_max_abs_over_area'] > 1e-4)


def t6(res):
    """Partial chart: one patch made of the lower-left half triangle of its box plus a thin sliver from the diagonal to the far
    corner (1, 1) (the sliver makes the box the full unit square, while the node (1, 1) and its neighbours carry little area)."""
    b = C.Basis()
    tri_uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                       [[0.49, 0.51], [0.51, 0.49], [1.0, 1.0]]], np.float64)
    e1 = tri_uv[:, 1] - tri_uv[:, 0]; e2 = tri_uv[:, 2] - tri_uv[:, 0]
    tri_area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])                      # planar patch: true = projected area
    N = 1
    ch = C.Chart(np.zeros((N, 3)), np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]), np.zeros((N, 2)), np.ones((N, 2)), basis=b)
    fan = C.fan_cells(tri_uv, tri_area, np.zeros(2, np.int64), b)
    m_t, st = C.exact_chart_masses(ch, fan, N, patch_area=[tri_area.sum()], level=4)
    res['T6_raw_mass'] = ch.raw_mass[0].tolist(); res['T6_active'] = ch.active[0].tolist(); res['T6_mass_tilde'] = m_t[0].tolist()
    res['T6_mass_stats'] = st
    res['T6_has_inactive'] = bool((~ch.active).any())
    res['T6_mass_mode'] = ch.mass_mode
    # independent Monte Carlo of the raw and effective masses (area-uniform points on the two triangles)
    rng = np.random.default_rng(61)
    n = 4_000_000
    which = rng.random(n) < tri_area[1] / tri_area.sum()
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    bc1, bc2 = 1 - sq, sq * r2
    V = tri_uv[which.astype(int)]
    p = V[:, 0] + bc1[:, None] * (V[:, 1] - V[:, 0]) + bc2[:, None] * (V[:, 2] - V[:, 0])
    u, v = torch.as_tensor(p[:, 0]), torch.as_tensor(p[:, 1])
    pid = torch.zeros(n, dtype=torch.long)
    hraw = b.spatial(u, v)
    ht = ch.hats(pid, u, v)
    se_raw = (hraw.std(0) / math.sqrt(n)).numpy(); se_t = (ht.std(0) / math.sqrt(n)).numpy()
    res['T6_raw_mass_vs_mc_max_z'] = float((np.abs(hraw.mean(0).numpy() - ch.raw_mass[0]) / np.maximum(se_raw, 1e-300)).max())
    res['T6_mass_tilde_vs_mc_max_z'] = float((np.abs(ht.mean(0).numpy() - m_t[0]) / np.maximum(se_t, 1e-300)).max())
    # partition of unity, zero inactive weight, deposit identity
    act = torch.as_tensor(ch.active)[0]
    res['T6_pou_max_err'] = float((ht.sum(1) - 1).abs().max())
    res['T6_inactive_weight_max'] = float(ht[:, ~act].abs().max()) if bool((~act).any()) else 0.0
    w = ch.deposit(pid, u, v)
    res['T6_deposit_identity_max_err'] = float(((w * torch.as_tensor(ch.mass[0])).sum(1) - 1).abs().max())
    leak, fb = ch.hat_diag(pid, u, v)
    res['T6_leak_points_frac'] = float((leak > 0).double().mean()); res['T6_leak_max'] = float(leak.max())
    res['T6_fallback_points_mc'] = int(fb.sum())
    # fallback: a point whose raw hats touch only inactive nodes (the corner of an inactive node)
    s_in = int(torch.nonzero(~act)[0]) if bool((~act).any()) else None
    if s_in is not None:
        uc = torch.tensor([(s_in // b.sv) / (b.su - 1)], dtype=torch.float64); vc = torch.tensor([(s_in % b.sv) / (b.sv - 1)], dtype=torch.float64)
        hc = ch.hats(torch.zeros(1, dtype=torch.long), uc, vc)[0]
        lk, fbc = ch.hat_diag(torch.zeros(1, dtype=torch.long), uc, vc)
        nact = int(act.sum())
        res['T6_fallback_point'] = {'node': s_in, 'hat_diag_fallback': bool(fbc[0]), 'hat_diag_leak': float(lk[0]),
                                    'h_tilde_uniform_over_active_max_err': float((hc[act] - 1.0 / nact).abs().max()),
                                    'h_tilde_inactive_max': float(hc[~act].abs().max())}
    # MC path (set_mass) on the same chart: same active set, masses within MC error
    ch2 = C.Chart(ch.cen, ch.t, ch.b, ch.lo, ch.hi, basis=b)
    pp = np.concatenate([p, np.zeros((n, 1))], 1)
    ch2.set_mass(np.zeros(n, np.int64), pp, N)
    res['T6_mc_path_same_active'] = bool(np.array_equal(ch2.active, ch.active))
    res['T6_mc_path_mass_tilde_max_abs_diff'] = float(np.abs(ch2.mass - ch.mass).max())
    # functional flight with a non-uniform sender on this chart (sender = receiver patch, synthetic relation)
    torch.manual_seed(6)
    gs = FakeGS(1, 512, 'cpu', seed=6)
    gs.hit = torch.zeros(1, 512, dtype=torch.long)
    h2 = C.ECROH2(b)
    with torch.no_grad():
        for prm in h2.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
        f = h2.factors(gs)
        K = 512
        k_idx = torch.randint(0, n, (K,))
        k_idx2 = torch.randint(0, n, (K,))
        hr = ch.deposit(torch.zeros(K, dtype=torch.long), u[k_idx], v[k_idx]).float()
        hs = ch.hats(torch.zeros(K, dtype=torch.long), u[k_idx2], v[k_idx2]).float()
        ga = b.angular(torch.rand(K), torch.rand(K))
        rw = h2.native.rw.view(-1)
        rel = C.Relation(1, K, K // C.NB, gs.hit.reshape(-1), gs.dbin.reshape(-1), rw, hr=hr, hs=hs, ga=ga)
        sig = torch.rand(1, 1, b.S, C.NB, 3) * torch.linspace(0.1, 3.0, b.S).view(1, 1, b.S, 1, 1)   # non-uniform per node
        u0 = C.node_activations(f, sig)
        e0 = C.flight(f, rel, u0, b)
        u1 = u0.clone(); u1[:, :, ~act] = 1e6                                                   # garbage on inactive nodes
        e1 = C.flight(f, rel, u1, b)
        res['T6_flight_inactive_sender_influence_max_abs'] = float((e1 - e0).abs().max())
        res['T6_flight_inactive_receiver_max_abs'] = float(e0[:, :, ~act].abs().max()) if bool((~act).any()) else 0.0
        # scalar compatibility: sum_s m~_s e_s == scalar flight whose sender value is the hat-interpolated u at each hit
        mt = torch.as_tensor(ch.mass, dtype=torch.float32)
        em = torch.einsum('ns,lnsmc->lnmc', mt, e0)
        a, phi = f['a'], f['phi']
        A_k = a[rel.hit, rel.dbin] * torch.einsum('ka,kra->kr', ga, phi[rel.hit, rel.dbin]).unsqueeze(1)
        u_k = torch.einsum('ks,lkscr->lkcr', hs, u0[:, rel.hit])
        Lk = (A_k.unsqueeze(0) * u_k).sum(-1) * rw.view(1, -1, 1)
        eS = torch.zeros(1, C.NB, 3).index_add_(1, torch.arange(K) // (K // C.NB), Lk)
        res['T6_flight_scalar_compat_max_rel'] = float((em[:, 0] - eS).abs().max() / eS.abs().max())
    res['T6_pass'] = (res['T6_has_inactive'] and res['T6_pou_max_err'] < 1e-12 and res['T6_inactive_weight_max'] == 0.0
                      and res['T6_deposit_identity_max_err'] < 1e-12 and res['T6_raw_mass_vs_mc_max_z'] < 5
                      and res['T6_mass_tilde_vs_mc_max_z'] < 5 and res['T6_mass_stats']['tilde_mass_level_diff_max_abs'] < 1e-6
                      and abs(sum(res['T6_mass_tilde']) - 1) < 1e-12 and res['T6_leak_max'] > 0
                      and res.get('T6_fallback_point', {}).get('hat_diag_fallback', False)
                      and res['T6_fallback_point']['h_tilde_uniform_over_active_max_err'] < 1e-15
                      and res['T6_mc_path_same_active'] and res['T6_flight_inactive_sender_influence_max_abs'] == 0.0
                      and res['T6_flight_inactive_receiver_max_abs'] == 0.0 and res['T6_flight_scalar_compat_max_rel'] < 1e-5)


if __name__ == '__main__':
    res = {'device': DEV, 'torch': torch.__version__}
    t1_t2(res); t3(res); t4_t5(res); t6(res); t7(res)
    res['all_pass'] = bool(res['T1_pass'] and res['T2_trunk_bitwise_scalar'] and res['T2_trunk_bitwise_functional']
                           and res['T3_pass'] and res['T45_pass'] and res['T6_pass'] and res['T7_pass'])
    print(json.dumps(res, indent=1))
    sys.exit(0 if res['all_pass'] else 1)
