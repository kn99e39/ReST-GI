"""WL120 (OCQ v1) input-interface estimand E_E1 (object level; Stage C).  For each held-out C2 light l (primary: 128-159; development
runs, OC120_DEV=1: 96-127, disjoint) and each room patch p x incident ECRO bin m: the first-event incident field through the dielectric
(light -> one dielectric excursion -> the patch, no other event), as patch-averaged irradiance by incident bin (the quantity ECRO's
state-ray gather E1 estimates: E[sum_k cz_k L_k (2 pi / 64) / kappa] = (1 / A_p) int_p int_bin L cos dw dA).  It is the dielectric part
of the E1 input of an ECRO-form operator.

Arms:
  C8        receiver-side gather on ECRO's own state rays (kappa = 8 per bin: the WL119A tracer_d01.Ctx.state_rays draws,
            default_rng(86001) over all N x K lanes, reproduced lane by lane as ecro_d01b.eprep_b.state_rays_full does; traced in the
            light-free scene, the light handled by the blocked rule as ECRO's E1): a state ray hitting the dielectric is continued
            through the exact correspondence; each branch's pre-image ray contributes tau * L_l if it reaches light l first
  Cpush_D   the correspondence-native input at the declared deployable budget: light-side push with NPUSH_D light-object pairs per light
            (single realisation, replica A decides; replica B reported).  Pairs (q on light l, y on the object surface, uniform areas)
            with the entry state (y, d_in = (y - q) / |y - q|); its exit rays are the branches of the reversed state (y, -d_in)
            (reciprocity of the smooth dielectric correspondence); each exit ray's first room hit receives the flux
            L tau cos_q cos_y / r^2 A_l A_obj / N in the patch's incident bin of the direction back towards the object; E1 = deposited
            flux / patch area
  Cpush     the same push with NPUSH pairs per light, scored bias-only (two independent pushes; descriptive: the push's bias level) and
            as a single realisation ('Cpush_1r'; descriptive)
  F1_8, F1_dense   ECRO path with the oracle binned sender F1_exact[l, cell, dbin] (WL119B C/f1exact_*_L1.npz, sets A / B) read at the
            dielectric hit of the state ray / of the dense rays
  X8, EXC8  sphere only: the cell-uniform chain predictor X(s_conv / W_s) and the WL119A EXC applied to s_conv / Omega_frame, read like
            F1_8 (descriptive; X is rebuilt from WL119B's single 1,024-sample chain set, so its chain noise is common to both replicas and
            counted as error: X8 overstates the WL119B-qualified X loss)
  opq8      control: room senders' direct radiance rho / pi * E_l(y) (analytic sphere-light irradiance, point visibility of the light
            centre, the dielectric opaque as in ECRO's source term) gathered by ECRO's state rays; its reference opqA / opqB uses the
            dense rays
  dense     the reference: the receiver-side gather with kappa = KD rays per bin, two independent ray sets A / B
A state ray that crosses light l's sphere before its hit carries 0 for that light (ECRO's E1 excludes the direct field).
Metric: relative RMS sqrt(max(sum (X_a - R_A)(X_b - R_B), 0) / sum R_A R_B) pooled over the lights, with a 400-resample bootstrap over
lights (95 % CI), at the (patch, bin) and patch levels, over the room patches, the floor_caustic patches (floor patches within 0.3 m of
the light's paraxial caustic centre) and the rest.  X_a = X_b = one realisation (C8, opq8, Cpush_D, Cpush_1r: the full error of that
realisation, its sampling noise included; the reference side stays debiased) or two independent replicas (F1 sets, s_conv replicas,
Cpush bias-only: the debiased error).  Paired differences e[a] - e[b] (H_COMPOSE (c): Cpush_D - opq8) resample the lights jointly.
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer120 as T  # noqa: E402
import corr120 as CR  # noqa: E402
import tracer_b as TB  # noqa: E402
import common_b as CB  # noqa: E402
import common_d01 as C  # noqa: E402
import lens_b as LB  # noqa: E402

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
from views120 import dev_regime  # noqa: E402
DEVRUN = dev_regime()
HO = list(range(96, 128)) if DEVRUN else list(range(128, 160))     # development lights are disjoint from the evaluation lights
KD = 1024
NPUSH = 1 << 22           # bias-level push (descriptive)
NPUSH_D = 1 << 18         # declared deployable push budget: 262,144 pairs per light ~ the 294,912 rays of ECRO's room state-ray set
PCH = 32                  # room patches per dense-ray chunk
DEV = 'cuda'
WL119B = Path.home() / 'rest_d01b' / 'primary'
ECRO_STATE_SEED = 86001   # WL119A tracer_d01.Ctx.state_rays


def lights(obj):
    if obj == 'lens':
        return C.sample_lights(np.random.default_rng(1190603), 160, LB.LENS_C, L=60.0)
    return C.c2_lights(160)


def tt(a, dt=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)


def dj3(v):
    dr.eval(v); dr.sync_thread()
    return torch.stack([tt(np.asarray(v.x)), tt(np.asarray(v.y)), tt(np.asarray(v.z))], 1)


def hit_dist(ctx, o, d):
    """First-hit distance of rays (torch [n, 3]) in the light-free scene (inf when nothing is hit)."""
    si = ctx.scene.ray_intersect(mi.Ray3f(mi.Point3f(*[F(o[:, k].cpu().numpy()) for k in range(3)]),
                                          mi.Vector3f(*[F(d[:, k].cpu().numpy()) for k in range(3)])))
    dr.eval(si.t); dr.sync_thread()
    t = tt(np.asarray(si.t)); t[~tt(np.asarray(si.is_valid()), torch.bool)] = float('inf')
    return t, si


def sphere_t(o, d, c, r):
    """Entry distance of rays (o, d) [n, 3] into spheres c [L, 3] of radius r: [L, n] (inf if none / behind)."""
    oc = o[None] - c[:, None]
    b = (oc * d[None]).sum(-1); cc = (oc * oc).sum(-1) - r * r
    disc = b * b - cc
    t0 = -b - torch.sqrt(torch.clamp(disc, min=0))
    return torch.where((disc >= 0) & (t0 > 0), t0, torch.full_like(t0, float('inf')))


class E1Acc:
    def __init__(self, nl, npatch):
        self.v = torch.zeros(nl, npatch * C.NB, dtype=torch.float64, device=DEV)

    def add(self, vals, slot):            # vals [L, n], slot [n]
        self.v.index_add_(1, slot, vals.double())

    def get(self, npatch):
        return self.v.reshape(-1, npatch, C.NB).cpu().numpy()


def ecro_state_uniforms(ctx):
    """The uniforms of ECRO's state rays: default_rng(86001).random((4, N * K)) over every patch of the layout (tracer_d01.Ctx.state_rays,
    eprep_b.state_rays_full); lane = patch * K + bin * KAPPA + j."""
    assert C.K == C.NB * C.KAPPA
    return np.random.default_rng(ECRO_STATE_SEED).random((4, ctx.L.N * C.K)).astype(np.float32)


def ray_batch(ctx, p0, p1, kappa, seed, us=None):
    """State-ray-semantics rays of room patches p0..p1-1: kappa per bin (uniform point, uniform direction in the bin); us: the uniforms
    [4, (p1 - p0) * 64 * kappa] (ECRO's own state rays: ecro_state_uniforms sliced), else drawn from default_rng([seed, p0])."""
    n = (p1 - p0) * C.NB * kappa
    if us is None:
        rs = np.random.default_rng([seed, p0])
        us = rs.random((4, n)).astype(np.float32)
    assert us.shape == (4, n)
    ri = dr.arange(U, n); pid = U(p0) + ri // (C.NB * kappa); bn = (ri // kappa) % C.NB
    p, nn = ctx.patch_point(pid, F(us[0]), F(us[1]))
    t, bv, nf = ctx.frame(pid)
    wl = TB.T0.Ctx.dir_in_bin(bn, F(us[2]), F(us[3]))
    w = t * wl.x + bv * wl.y + nf * wl.z
    ok = dr.dot(w, nn) > 1e-3
    o = p + nn * 1e-4
    si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
    valid = ok & si.is_valid()
    front = dr.dot(si.n, -w) > 1e-6
    ph, bh, _ = ctx.locate(si, -w)
    hit = dr.select(valid & front & (ph >= 0), ph, I32(-1))
    on_obj = valid & dr.eq(si.shape, ctx.obj)
    dr.eval(hit, bh, o, w, si.t, si.p, on_obj, wl.z, pid, bn); dr.sync_thread()
    tv = tt(np.asarray(si.t)); tv[~tt(np.asarray(valid), torch.bool)] = float('inf')
    return {'pid': tt(np.asarray(pid), torch.int64), 'bin': tt(np.asarray(bn), torch.int64), 'cz': tt(np.asarray(wl.z)), 'o': dj3(o),
            'w': dj3(w), 't': tv, 'hit': tt(np.asarray(hit), torch.int64), 'dbin': tt(np.asarray(bh), torch.int64), 'p': dj3(si.p),
            'on_obj': tt(np.asarray(on_obj), torch.bool), 'kappa': kappa}


def gather_arms(ctx, R, Lc, Lr, nrect, accs, senders):
    """Accumulate the gather arms of one ray batch R: 'C' (exact correspondence), every binned sender in `senders` (name -> torch
    [L, ncell, 64]) and the opaque control 'opq'."""
    w = R['cz'] * (2 * math.pi / C.NB) / R['kappa']
    slot = R['pid'] * C.NB + R['bin']
    blocked = sphere_t(R['o'], R['w'], Lc, C.R_LIGHT) < R['t'][None]                    # [L, n]
    # exact correspondence of the rays that hit the dielectric
    sel = torch.nonzero(R['on_obj']).squeeze(1)
    if len(sel):
        P = mi.Point3f(*[F(R['p'][sel, k].cpu().numpy()) for k in range(3)]); W = mi.Vector3f(*[F((-R['w'][sel, k]).cpu().numpy()) for k in range(3)])
        b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W)
        ok = tt(np.asarray(b['ok']), torch.bool)
        for j in range(len(b['tau'])):
            tj = tt(np.asarray(b['tau'][j])) * ok
            keep = tj > 1e-6
            if not bool(keep.any()):
                continue
            o, d = dj3(b['org'][j])[keep], dj3(b['dir'][j])[keep]
            troom, _ = hit_dist(ctx, o, d)
            hitl = sphere_t(o, d, Lc, C.R_LIGHT) < troom[None]
            ri = sel[keep]
            v = torch.where(hitl & ~blocked[:, ri], tj[keep][None] * Lr[:, None], torch.zeros((), device=DEV)) * w[ri][None]
            accs['C'].add(v, slot[ri])
        # binned senders at the dielectric hit (cell = hit patch - nrect, the hit's outgoing bin)
        g = sel[R['hit'][sel] >= nrect]
        cell = R['hit'][g] - nrect; db = R['dbin'][g]
        for nm, S in senders.items():
            v = torch.where(blocked[:, g], torch.zeros((), device=DEV), S[:, cell, db]) * w[g][None]
            accs[nm].add(v, slot[g])
    # opaque control: room senders' direct radiance
    gr = torch.nonzero((R['hit'] >= 0) & (R['hit'] < nrect)).squeeze(1)
    if len(gr):
        y = R['p'][gr]; hp = R['hit'][gr]
        nh = tt(ctx.L.PN)[hp]; alb = tt(np.array([np.mean(C.ALBEDO.get(int(m), (0, 0, 0))) for m in ctx.L.PMAT]))[hp]
        vv = torch.zeros(len(Lc), len(gr), device=DEV)
        for li in range(len(Lc)):
            c = Lc[li]
            v = c[None] - y; dd = v.norm(dim=1); u = v / dd[:, None]
            cs = torch.clamp((u * nh).sum(1), min=0)
            tv, _ = hit_dist(ctx, y + nh * 1e-4, u)
            vis = tv > dd - C.R_LIGHT - 1e-3
            E = Lr[li] * math.pi * (C.R_LIGHT / dd) ** 2 * cs * vis
            vv[li] = torch.where(blocked[li, gr], torch.zeros((), device=DEV), alb * E / math.pi)
        accs['opq'].add(vv * w[gr][None], slot[gr])


def push(ctx, Lc, Lr, nrect, seed, acc, npush):
    """Light-side push (Cpush) for every light: npush (light point, object point) pairs per light, in chunks.  Returns the wall seconds
    (GPU synchronised; measured under the stage's concurrency)."""
    torch.cuda.synchronize(); t0 = time.perf_counter()
    sh = [s for s in ctx.scene.shapes() if s.id() == 'object'][0]
    A_obj = float(sh.surface_area()[0]) if hasattr(sh.surface_area(), '__len__') else float(sh.surface_area())
    A_l = 4 * math.pi * C.R_LIGHT ** 2
    area = tt(ctx.L.PAREA[:nrect], torch.float64)
    ch = min(1 << 20, npush)
    for li in range(len(Lc)):
        c = Lc[li]
        for k0 in range(0, npush, ch):
            rng = TB.Rng(seed * 7919 + li * 131 + k0 // ch, ch)
            ps = sh.sample_position(0.0, rng.next_2d())
            y, ny = dj3(ps.p), dj3(dr.normalize(ps.n))
            u1, u2 = rng.next_1d(), rng.next_1d()
            dr.eval(u1, u2); dr.sync_thread()
            z = 1 - 2 * tt(np.asarray(u1)); phi = 2 * math.pi * tt(np.asarray(u2)); rr = torch.sqrt(torch.clamp(1 - z * z, min=0))
            nq = torch.stack([rr * torch.cos(phi), rr * torch.sin(phi), z], 1)
            q = c[None] + C.R_LIGHT * nq
            v = y - q; dd = v.norm(dim=1); din = v / dd[:, None]
            cq = (nq * din).sum(1); cy = -(ny * din).sum(1)
            good = (cq > 0) & (cy > 0)
            wgt = Lr[li] * cq * cy / dd ** 2 * A_l * A_obj / npush
            sel = torch.nonzero(good).squeeze(1)
            if not len(sel):
                continue
            P = mi.Point3f(*[F(y[sel, k].cpu().numpy()) for k in range(3)]); W = mi.Vector3f(*[F((-din[sel, k]).cpu().numpy()) for k in range(3)])
            b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W)
            ok = tt(np.asarray(b['ok']), torch.bool)
            for j in range(len(b['tau'])):
                tj = tt(np.asarray(b['tau'][j])) * ok
                keep = tj > 1e-6
                if not bool(keep.any()):
                    continue
                o, d = dj3(b['org'][j])[keep], dj3(b['dir'][j])[keep]
                troom, si = hit_dist(ctx, o, d)
                ph, bh, _ = ctx.locate(si, mi.Vector3f(*[F((-d[:, k]).cpu().numpy()) for k in range(3)]))
                dr.eval(ph, bh); dr.sync_thread()
                ph = tt(np.asarray(ph), torch.int64); bh = tt(np.asarray(bh), torch.int64)
                tl = sphere_t(o, d, c[None], C.R_LIGHT)[0]
                rect = (ph >= 0) & (ph < nrect) & torch.isfinite(troom) & ~(tl < troom)
                if not bool(rect.any()):
                    continue
                flux = (tj[keep] * wgt[sel][keep])[rect].double()
                pp = ph[rect]
                vals = torch.zeros(len(Lc), int(rect.sum()), dtype=torch.float64, device=DEV); vals[li] = flux / area[pp]
                acc.add(vals, pp * C.NB + bh[rect])
    torch.cuda.synchronize()
    return time.perf_counter() - t0


NBOOT = 400


def _pooled(num, den):
    d = den.sum()
    return math.sqrt(max(num.sum(), 0) / d) if d > 0 else float('nan')


def boot(num, den, n=NBOOT, seed=0):
    """Pooled sqrt(max(sum num, 0) / sum den) over lights and its bootstrap 95 % CI over lights."""
    v = _pooled(num, den)
    rng = np.random.default_rng(seed); L = len(num); bs = []
    for _ in range(n):
        i = rng.integers(0, L, L)
        bs.append(_pooled(num[i], den[i]))
    return {'value': v, 'ci95': [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}


def boot_diff(pa, pb, n=NBOOT, seed=0):
    """e[a] - e[b] of two pooled metrics (per-light (num, den) pairs pa, pb) with the paired bootstrap over lights (95 % CI)."""
    d = _pooled(*pa) - _pooled(*pb)
    rng = np.random.default_rng(seed); L = len(pa[0]); bs = []
    for _ in range(n):
        i = rng.integers(0, L, L)
        bs.append(_pooled(pa[0][i], pa[1][i]) - _pooled(pb[0][i], pb[1][i]))
    return {'delta': float(d), 'ci95': [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}


def dparts(Xa, Xb, Ra, Rb, mask, patch=False):
    """Per-light (num, den) of the metric: num = sum (Xa - Ra)(Xb - Rb), den = sum Ra Rb over the masked (patch, bin) or patch cells."""
    if patch:
        Xa, Xb, Ra, Rb = [v.sum(-1) for v in (Xa, Xb, Ra, Rb)]
        m = mask
    else:
        m = np.repeat(mask[:, :, None], C.NB, 2)
    num = (((Xa - Ra) * (Xb - Rb)) * m).reshape(len(Xa), -1).sum(1); den = ((Ra * Rb) * m).reshape(len(Xa), -1).sum(1)
    return num, den


def dmetric(Xa, Xb, Ra, Rb, mask, patch=False):
    return boot(*dparts(Xa, Xb, Ra, Rb, mask, patch))


def job_e1(root, obj, seed):
    import jobs120 as J
    out = Path(root) / 'C' / f'e1_{obj}.npz'
    outj = Path(root) / 'C' / f'e1_{obj}.json'
    if outj.exists():                     # the json is written last
        return
    t0 = time.perf_counter()
    fix = 'LZ' if obj == 'lens' else 'S'
    cfg = J.cfg_of(fix); cfg['lights'] = []
    ctx = T.Ctx120(cfg, 'V0', 32, root=J.lens_dir(root))
    Ls = [lights(obj)[i] for i in HO]
    Lc = tt(np.array([l['pos'] for l in Ls])); Lr = tt(np.array([float(np.mean(l['L'])) for l in Ls]))
    nrect = ctx.L.NRECT; nl = len(Ls)
    f1 = np.load(WL119B / 'C' / f'f1exact_{"lens" if obj == "lens" else "sph"}_L1.npz')
    send = {'F1A': tt(np.asarray(f1['F1A'])[HO]), 'F1B': tt(np.asarray(f1['F1B'])[HO])}
    if obj == 'sph':
        import src_b as SR
        d = np.load(WL119B / 'C' / 'dict_sph.npz')
        sA, sB = np.asarray(d['c2_sA'], np.float64)[HO], np.asarray(d['c2_sB'], np.float64)[HO]
        ch = np.load(WL119B / 'C' / 'chain_sph_L1_s1191460001.npz')
        op = np.load(WL119B / 'C' / 'op_sph_coarse_in_coarse_m1.npz')
        G = SR.ObjGeo(J.cfg_of('S')['object'], DEV)
        inp = G.chain_inputs(torch.as_tensor(np.asarray(ch['xe']), dtype=torch.float64, device=DEV),
                             torch.as_tensor(np.asarray(ch['we']), dtype=torch.float64, device=DEV), 1, 1).cpu().numpy()
        tau = np.asarray(ch['tau'], np.float64); cell = np.asarray(ch['cell'], np.int64); ws = np.asarray(op['w_s'], np.float64)
        cnt = np.maximum(np.asarray(ch['cnt'], np.float64), 1)
        X = lambda s: np.stack([np.bincount(cell, weights=tau * s[li, inp] / ws[inp], minlength=2048) / cnt for li in range(len(s))])
        Texc = np.asarray(np.load(Path(root) / 'wl119a' / 'C' / 'exc.npz')['T'], np.float64)
        om = np.repeat(np.asarray(TB.T0.OMEGA_COS, np.float64)[None], 32, 0).ravel()
        send.update({'XA': tt(X(sA).reshape(-1, 32, 64)), 'XB': tt(X(sB).reshape(-1, 32, 64)),
                     'EXCA': tt(((sA / om[None]) @ Texc.T).reshape(-1, 32, 64)), 'EXCB': tt(((sB / om[None]) @ Texc.T).reshape(-1, 32, 64))})
    names8 = ['C', 'opq'] + list(send)
    acc8 = {k: E1Acc(nl, nrect) for k in names8}
    accA = {k: E1Acc(nl, nrect) for k in ['C', 'opq', 'F1A', 'F1B']}
    accB = {k: E1Acc(nl, nrect) for k in ['C', 'opq']}
    us_ecro = ecro_state_uniforms(ctx)
    for p0 in range(0, nrect, PCH):
        p1 = min(nrect, p0 + PCH)
        gather_arms(ctx, ray_batch(ctx, p0, p1, C.KAPPA, None, us=us_ecro[:, p0 * C.K:p1 * C.K]), Lc, Lr, nrect, acc8, send)
        gather_arms(ctx, ray_batch(ctx, p0, p1, KD, seed + 1), Lc, Lr, nrect, accA, {'F1A': send['F1A'], 'F1B': send['F1B']})
        gather_arms(ctx, ray_batch(ctx, p0, p1, KD, seed + 2), Lc, Lr, nrect, accB, {})
        torch.cuda.empty_cache()
    pA, pB, pDA, pDB = [E1Acc(nl, nrect) for _ in range(4)]
    secs = {'NPUSH': [push(ctx, Lc, Lr, nrect, seed + 3, pA, NPUSH), push(ctx, Lc, Lr, nrect, seed + 4, pB, NPUSH)],
            'NPUSH_D': [push(ctx, Lc, Lr, nrect, seed + 5, pDA, NPUSH_D), push(ctx, Lc, Lr, nrect, seed + 6, pDB, NPUSH_D)]}
    res = {f'{k}_8': v.get(nrect) for k, v in acc8.items()}
    res.update({'denseA': accA['C'].get(nrect), 'denseB': accB['C'].get(nrect), 'opqA': accA['opq'].get(nrect), 'opqB': accB['opq'].get(nrect),
                'F1A_dense': accA['F1A'].get(nrect), 'F1B_dense': accA['F1B'].get(nrect), 'pushA': pA.get(nrect), 'pushB': pB.get(nrect),
                'pushDA': pDA.get(nrect), 'pushDB': pDB.get(nrect)})
    oc = np.asarray(J.cfg_of(fix)['object']['c'], np.float64)
    floor = ctx.L.PRECT[:nrect] == 0
    fc = np.zeros((nl, nrect), bool)
    for li, l in enumerate(Ls):
        k = C.caustic_centre(oc, l['pos'])
        dd = np.hypot(ctx.L.PC[:nrect, 0] - k[0], ctx.L.PC[:nrect, 2] - k[2])
        fc[li] = floor & (dd <= 0.30)
    regs = {'room': np.ones((nl, nrect), bool), 'floor_caustic': fc, 'room_nocaustic': ~fc}
    # arm -> (replica a, replica b): a == b scores one realisation (its full error), two replicas score the debiased error
    arms = {'C8': ('C_8', 'C_8'), 'Cpush_D': ('pushDA', 'pushDA'), 'Cpush_D_repB': ('pushDB', 'pushDB'), 'Cpush': ('pushA', 'pushB'),
            'Cpush_1r': ('pushA', 'pushA'), 'F1_8': ('F1A_8', 'F1B_8'), 'F1_dense': ('F1A_dense', 'F1B_dense')}
    if obj == 'sph':
        arms.update({'X8': ('XA_8', 'XB_8'), 'EXC8': ('EXCA_8', 'EXCB_8')})
    M, Dd, PP = {}, {}, {}
    Ra, Rb = res['denseA'], res['denseB']
    for rn, rm in regs.items():
        for lev, pt in (('bin', False), ('patch', True)):
            for an, (a, b) in arms.items():
                PP[(an, rn, lev)] = dparts(res[a], res[b], Ra, Rb, rm, pt)
            PP[('opq8', rn, lev)] = dparts(res['opq_8'], res['opq_8'], res['opqA'], res['opqB'], rm, pt)
            PP[('dense_noise', rn, lev)] = dparts(Ra, Ra, Rb, Rb, rm, pt)
            PP[('F1_8_vs_C8', rn, lev)] = dparts(res['F1A_8'], res['F1B_8'], res['C_8'], res['C_8'], rm, pt)
            for a, b in (('Cpush_D', 'opq8'), ('Cpush_D_repB', 'opq8'), ('C8', 'opq8'), ('Cpush_1r', 'opq8')):
                Dd[f'{a}-{b}|{rn}|{lev}'] = boot_diff(PP[(a, rn, lev)], PP[(b, rn, lev)])
    for (an, rn, lev), p in PP.items():
        M[f'{an}|{rn}|{lev}'] = boot(*p)
    info = {'metrics': M, 'diffs': Dd, 'n_lights': nl, 'lights': HO, 'KD': KD, 'NPUSH': NPUSH, 'NPUSH_D': NPUSH_D,
            'state_rays': f'ECRO state rays (default_rng({ECRO_STATE_SEED}) over N x K lanes, tracer_d01.Ctx.state_rays draws)',
            'push_seconds_under_contention': {k: [s / nl for s in v] for k, v in secs.items()}, 'seconds': time.perf_counter() - t0,
            'energy': {k: float(v.sum()) for k, v in res.items()}, 'dev': DEVRUN}
    J.savez(out, **{k: v.astype(np.float32) for k, v in res.items()}, info=json.dumps(info))
    J.jdump(info, outj)
    print('e1', obj, json.dumps({k: round(v['value'], 4) for k, v in M.items() if '|room|' in k}),
          json.dumps({k: [round(v['delta'], 4)] + [round(c, 4) for c in v['ci95']] for k, v in Dd.items() if '|room|' in k}),
          f'{info["seconds"]:.0f}s', flush=True)
