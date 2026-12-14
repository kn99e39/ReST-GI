"""WL130A camera-side readout: directly visible emitters (EMIT) and the camera-side optical excursion through the WL130 boundary
response (CAM), plus the room-first optical readout of WL130 (render128.opt_readout semantics) with textured albedo and several
emitter spheres.

Frame of an arm a (every pixel; the camera sample's first hit selects the owner):
  room-first     N_room (native pt86 paths whose camera vertex 1 is a room surface) + OPT_a (FIX + BOUNCE receiver maps read at
                 camera vertex 1 / 2, render128.opt_readout semantics)
  emitter-first  EMIT = L of the emitter sphere (exact)
  domain-first   CAM_a: the camera ray enters the optical-domain excursion through the response K_a. Each exterior exit (the entry
                 reflection R, the transmitted exits after k internal reflections T0 / T1 / T2+) carries its throughput and continues:
                   emitter hit       L (exact)
                   room point x      native pt86 radiance from x (Dr.Jit walk_pt86, no emission at hits)
                                     + OPT_a at x (FIX + BOUNCE maps: rho(x) / pi E(x) and one cosine bounce rho(x) rho(x2) / pi E(x2))
                   miss              0
Excursion weights (one continuation per sample per order, every exit flushed -- the compose130 structure, run from the camera):
  smooth   (chain truncation: the physical chain throughput -- Fresnel x Beer, arm-independent -- below STOP ends a lane; every
           arm's truncated throughput is reported) light-direction evaluation of the response on the camera chain: entry reflection = K(d, side ext).R; entry transmission =
           K(-w_t, side int).T (light travelling out along -d); interior reflection = K(D, side int).R; exit transmission =
           K(-w_out, side ext).T (light entering along -D). Directions are the analytic mirror / Snell kinematics (shared by every
           arm: the chain geometry is computed once, every arm's weights are evaluated on it). (n_cam / n_cont)^2 cancels: the
           camera and every continuation are in air.
  rough    adjoint use of the forward sampler: K is called with the camera direction as the incident direction (the physical GGX
           response is reciprocal; the learned response is used as if it were -- it exposes no density, so no light-direction
           evaluation, NEE or MIS is available). One excursion per arm.
Beer attenuation exp(-sigma_a t) per channel on every interior chord.
"""
import math
import numpy as np
import torch

import scene130a as SC
import walk130a as W

O, S, R, G = SC.O, SC.S, SC.R, SC.G
DT, DEV = O.DT, O.DEV
TAGS = ('R', 'T0', 'T1', 'T2p')
KINDS = ('emit', 'native', 'fix', 'bounce')
NCOMP = len(TAGS) * len(KINDS)
ORD_MAX = 64
STOP = 1e-9


def comp_index(tag, kind):
    return tag * len(KINDS) + kind


# ------------------------------------------------------------------------------------------------ camera rays (chunked)
def cam_chunks(cam, res, spp, gen, sub=16):
    """Jittered pinhole rays (render128.cam_rays convention) in chunks of sub samples per pixel."""
    o, fw, rt, up, th = R.cam_frame(cam)
    done = 0
    while done < spp:
        b = min(sub, spp - done)
        n = res * res * b
        pix = torch.arange(res * res, device=DEV).repeat_interleave(b)
        u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
        x = ((pix % res).to(DT) + u[:, 0]) / res * 2 - 1
        y = ((pix // res).to(DT) + u[:, 1]) / res * 2 - 1
        D = O.t3(fw)[None] + (x * th)[:, None] * O.t3(rt)[None] - (y * th)[:, None] * O.t3(up)[None]
        yield O.t3(o)[None].expand(n, 3), O.normalize(D), pix
        done += b


# ------------------------------------------------------------------------------------------------ receiver irradiance
def irradiance(maps_entry):
    """WL130 maps entry {'maps': [halves, NFAM + 1, NBIN, 3]} -> irradiance per bin [NBIN, 3] (family sum, mean of the halves)."""
    m = maps_entry['maps'].double().to(DEV).mean(0)
    return m[:S.NFAM].sum(0) / (S.HB_R ** 2)


def room_opt(pl, face, u, v, p, Es, gen):
    """OPT at room points (face, u, v, p) for every irradiance in Es {key: [NBIN, 3]} -> {key: [n, 3]} (OPT1 + one-sample OPT2)."""
    n = face.shape[0]
    idx = S.bin_index(face, u, v); ok = idx >= 0
    rho = SC.rho_at(face, u, v)
    nrm = R.face_normals(face)
    uu = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    d2 = G.cosine_dir(nrm, uu[:, 0], uu[:, 1])
    cls2, f2, u2, v2, p2, _ = SC.first_hit_ml(pl, None, p + 1e-7 * nrm, d2)
    idx2 = S.bin_index(torch.where(ok & (cls2 == 1), f2, torch.full_like(f2, -1)), u2, v2); ok2 = idx2 >= 0
    rho2 = SC.rho_at(f2, u2, v2)
    out = {}
    for k, E in Es.items():
        val = torch.zeros((n, 3), dtype=DT, device=DEV)
        val[ok] = rho[ok] / math.pi * E[idx[ok]]
        val[ok2] += rho[ok2] * rho2[ok2] / math.pi * E[idx2[ok2]]
        out[k] = val
    return out


def opt_readout_ml(pl, cam, res, Es, spp1=16, spp2=256, seed=0):
    """render128.opt_readout with rho_at and every emitter sphere (identical RNG use; plain room + one light: identical values).
    Es: {arm: {'fix': [NBIN, 3], 'bounce': [NBIN, 3]}} irradiance. Returns ({arm: {kind: [res, res, 2 (OPT1, OPT2), 3]}}, clsmap
    [res, res, 4] (miss, domain, room, emitter fractions), pmap)."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    out = {a: {k: torch.zeros((2, res * res, 3), dtype=DT, device=DEV) for k in e} for a, e in Es.items()}
    o, d, pix = R.cam_rays(cam, res, spp1, g)
    cls, face, u, v, p, _ = SC.first_hit_ml(pl, None, o, d)
    idx = S.bin_index(torch.where(cls == 1, face, torch.full_like(face, -1)), u, v)
    ok = idx >= 0
    rho = SC.rho_at(face, u, v)
    for a, e in Es.items():
        for k, E in e.items():
            val = torch.zeros((o.shape[0], 3), dtype=DT, device=DEV)
            val[ok] = rho[ok] / math.pi * E[idx[ok]]
            out[a][k][0].index_add_(0, pix, val / spp1)
    clsmap = torch.zeros((res * res, 4), dtype=DT, device=DEV)
    clsmap.index_add_(0, pix, torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).to(DT) / spp1)
    pmap = torch.zeros((res * res, 3), dtype=DT, device=DEV); pmap.index_add_(0, pix, p / spp1)
    per = max(1, spp2 // spp1)
    for r in range(per):
        o, d, pix = R.cam_rays(cam, res, spp1, g)
        cls, face, u, v, p, _ = SC.first_hit_ml(pl, None, o, d)
        m1 = cls == 1
        nrm = R.face_normals(face)
        uu = torch.rand((o.shape[0], 2), generator=g, dtype=DT, device=DEV)
        d2 = G.cosine_dir(nrm, uu[:, 0], uu[:, 1])
        o2 = p + 1e-7 * nrm
        cls2, face2, u2, v2, p2, _ = SC.first_hit_ml(pl, None, o2, d2)
        idx2 = S.bin_index(torch.where(m1 & (cls2 == 1), face2, torch.full_like(face2, -1)), u2, v2)
        ok2 = idx2 >= 0
        thr = SC.rho_at(face, u, v) * SC.rho_at(face2, u2, v2) / math.pi
        for a, e in Es.items():
            for k, E in e.items():
                val = torch.zeros((o.shape[0], 3), dtype=DT, device=DEV)
                val[ok2] = thr[ok2] * E[idx2[ok2]]
                out[a][k][1].index_add_(0, pix, val / (spp1 * per))
    res_ = {a: {k: x.view(2, res, res, 3).permute(1, 2, 0, 3).cpu().numpy() for k, x in e.items()} for a, e in out.items()}
    return res_, clsmap.view(res, res, 4).cpu().numpy(), pmap.view(res, res, 3).cpu().numpy()


# ------------------------------------------------------------------------------------------------ excursions
class Exits:
    def __init__(self):
        self.P, self.w, self.tag, self.sid, self.plen = [], [], [], [], []
        self.thr = {}

    def add(self, P, w, tag, sid, plen, thr):
        self.P.append(P); self.w.append(w); self.sid.append(sid); self.plen.append(plen)
        self.tag.append(torch.full((P.shape[0],), tag, dtype=torch.long, device=DEV))
        for a, t in thr.items():
            self.thr.setdefault(a, []).append(t)

    def cat(self):
        if not self.P:
            z = torch.zeros((0, 3), dtype=DT, device=DEV)
            return z, z, torch.zeros(0, dtype=torch.long, device=DEV), torch.zeros(0, dtype=torch.long, device=DEV), z[:, 0], {}
        return (torch.cat(self.P), torch.cat(self.w), torch.cat(self.tag), torch.cat(self.sid), torch.cat(self.plen),
                {a: torch.cat(v) for a, v in self.thr.items()})


def smooth_chain(pl, Ks, ol, dl, ord_max=ORD_MAX, stop=STOP):
    """Smooth interfaces: one analytic chain (directions from the first response, physical kinematics) and every arm's weights on it.
    Ks: {arm: response}. Returns (Exits, truncated {arm: [3]}, invocations {arm: int})."""
    dom = pl.dom
    sig = dom.sigma_a[None, :]
    names = list(Ks)
    k0 = Ks[names[0]]
    calls = {a: 0 for a in names}
    hit, t, f = dom.enter(ol, dl)
    assert bool(hit.all()), 'domain-first camera samples must enter the domain'
    P = ol + t[:, None] * dl
    n = dom.normal(P, f)
    sid = torch.arange(P.shape[0], device=DEV)
    w_r, _, w_t, _, _ = k0.interact(dl, n, False, None)
    _, _, Fe = O.smooth_interact(dl, n, False, dom.ior)
    imp = (1.0 - Fe)[:, None] * torch.ones((1, 3), dtype=DT, device=DEV)      # stopping importance: physical chain throughput (arm-independent)
    ex = Exits()
    thr_r, thr = {}, {}
    for a, K in Ks.items():
        _, tr, _, _, _ = K.interact(dl, n, False, None)
        tt = K.interact(-w_t, n, True, None)[3]
        calls[a] += 2 * P.shape[0]
        thr_r[a] = tr[:, None].expand(-1, 3).clone()
        thr[a] = tt[:, None].expand(-1, 3).clone()
    plen = torch.zeros_like(t)
    ex.add(P, w_r, 0, sid, plen, thr_r)
    Pc, D = P, w_t
    trunc = {a: torch.zeros(3, dtype=DT, device=DEV) for a in names}
    for k in range(ord_max):
        live = imp.max(1).values > stop
        for a in names:
            trunc[a] += thr[a][~live].sum(0)
        if not bool(live.any()):
            break
        Pc, D, sid, plen, imp = Pc[live], D[live], sid[live], plen[live], imp[live]
        thr = {a: v[live] for a, v in thr.items()}
        t2, f2 = dom.leave(Pc, D)
        ok = torch.isfinite(t2)                     # degenerate interior chord (corner / edge): reported as truncated, as in rough_excursion
        if not bool(ok.all()):
            for a in names:
                trunc[a] += thr[a][~ok].sum(0)
            Pc, D, sid, plen, imp, t2, f2 = Pc[ok], D[ok], sid[ok], plen[ok], imp[ok], t2[ok], f2[ok]
            thr = {a: v[ok] for a, v in thr.items()}
        att = torch.exp(-sig * t2[:, None])
        P2 = Pc + t2[:, None] * D
        n2 = dom.normal(P2, f2)
        w_rf, _, w_tr, _, tir = k0.interact(D, n2, True, None)
        _, _, Fi = O.smooth_interact(D, n2, True, dom.ior)
        imp = imp * att * Fi[:, None]
        plen = plen + t2
        thr_x, nthr = {}, {}
        for a, K in Ks.items():
            _, wt_rf, _, _, _ = K.interact(D, n2, True, None)
            wt_tr = K.interact(-w_tr, n2, False, None)[3]
            wt_tr = torch.where(tir, torch.zeros_like(wt_tr), wt_tr)
            calls[a] += 2 * P2.shape[0]
            v = thr[a] * att
            thr_x[a] = v * wt_tr[:, None]
            nthr[a] = v * wt_rf[:, None]
        ex.add(P2, w_tr, 1 + min(k, 2), sid, plen, thr_x)
        thr = nthr
        Pc, D = P2, w_rf
    else:
        for a in names:
            trunc[a] += thr[a].sum(0)
    return ex, trunc, calls


def rough_excursion(pl, K, a, ol, dl, gen, ord_max=ORD_MAX, stop=STOP):
    """Adjoint use of the forward sampler of one response (rough interfaces)."""
    dom = pl.dom
    sig = dom.sigma_a[None, :]
    hit, t, f = dom.enter(ol, dl)
    assert bool(hit.all())
    P = ol + t[:, None] * dl
    n = dom.normal(P, f)
    sid = torch.arange(P.shape[0], device=DEV)
    w_r, wt_r, w_t, wt_t, _ = K.interact(dl, n, False, gen)
    calls = P.shape[0]
    ex = Exits()
    plen = torch.zeros_like(t)
    m = wt_r > 0
    ex.add(P[m], w_r[m], 0, sid[m], plen[m], {a: wt_r[m][:, None].expand(-1, 3).clone()})
    thr = wt_t[:, None].expand(-1, 3).clone()
    Pc, D = P, w_t
    trunc = torch.zeros(3, dtype=DT, device=DEV)
    for k in range(ord_max):
        live = thr.max(1).values > stop
        trunc += thr[~live].sum(0)
        if not bool(live.any()):
            break
        Pc, D, sid, plen, thr = Pc[live], D[live], sid[live], plen[live], thr[live]
        t2, f2 = dom.leave(Pc, D)
        ok = torch.isfinite(t2)
        trunc += thr[~ok].sum(0)
        Pc, D, sid, plen, thr, t2, f2 = Pc[ok], D[ok], sid[ok], plen[ok], thr[ok], t2[ok], f2[ok]
        thr = thr * torch.exp(-sig * t2[:, None])
        P2 = Pc + t2[:, None] * D
        n2 = dom.normal(P2, f2)
        w_rf, wt_rf, w_tr, wt_tr, _ = K.interact(D, n2, True, gen)
        calls += P2.shape[0]
        plen = plen + t2
        m = wt_tr > 0
        ex.add(P2[m], w_tr[m], 1 + min(k, 2), sid[m], plen[m], {a: (thr * wt_tr[:, None])[m]})
        thr = thr * wt_rf[:, None]
        Pc, D = P2, w_rf
    else:
        trunc += thr.sum(0)
    return ex, {a: trunc}, {a: calls}


# ------------------------------------------------------------------------------------------------ continuation of exit rays
class Cont:
    """Exit-ray continuation radiance (arm-independent parts) and the per-arm OPT at the hit point."""
    pass


def continuation(scene, ctx_dj, pl, ow, ww, Es_arms, gen, seed_native, batch=1 << 21):
    """ow, ww: world exit rays [m, 3]. Es_arms: {arm: {'fix': E, 'bounce': E}}. Returns (Le [m, 3], Lnat [m, 3], {arm: {kind: [m, 3]}},
    diagnostics)."""
    m = ow.shape[0]
    Le = torch.zeros((m, 3), dtype=DT, device=DEV); Ln = torch.zeros((m, 3), dtype=DT, device=DEV)
    opt = {a: {k: torch.zeros((m, 3), dtype=DT, device=DEV) for k in e} for a, e in Es_arms.items()}
    Ltab = O.t3([l['L'] for l in scene.lights])
    agree = 0; n_dom = 0; n_room = 0; n_emit = 0
    for s in range(0, m, batch):
        o = ow[s:s + batch]; w = ww[s:s + batch]
        cls, face, u, v, p, lidx = SC.first_hit_ml(pl, None, o + 1e-7 * w, w)
        n_dom += int((cls == 0).sum()); n_room += int((cls == 1).sum()); n_emit += int((cls == 2).sum())
        em = cls == 2
        Le[s:s + batch][em] = Ltab[lidx[em]]
        rm = cls == 1
        if bool(rm.any()):
            r = room_opt(pl, face[rm], u[rm], v[rm], p[rm], {f'{a}|{k}': E for a, e in Es_arms.items() for k, E in e.items()}, gen)
            for key, val in r.items():
                a, k = key.split('|')
                opt[a][k][s:s + batch][rm] = val
        o_np = (o + 1e-4 * w).float().cpu().numpy(); w_np = w.float().cpu().numpy()   # 0.1 mm: float32 OptiX must not re-hit the (convex) source domain at grazing exits
        L, cdj = W.walk_pt86(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)
        Ln[s:s + batch] = torch.as_tensor(L, dtype=DT, device=DEV)
        agree += int((torch.as_tensor(cdj, device=DEV) == cls).sum())
    return Le, Ln, opt, {'n': m, 'class_agree_torch_drjit': agree / max(m, 1), 'n_domain': n_dom, 'n_room': n_room, 'n_emitter': n_emit}


# ------------------------------------------------------------------------------------------------ one camera half
def camera_half(scene, ctx_dj, cam, res, spp, seed, arms, Es_arms, smooth_group=True, sub=16):
    """arms: {arm: response K}; Es_arms: {arm: {'fix': E, 'bounce': E}} (each arm reads its own receiver maps).
    Returns dict: emit [res, res, 3], cam {arm: [res, res, NCOMP, 3]}, diag maps, ledgers."""
    pl = scene.pl
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    gc = torch.Generator(device=DEV); gc.manual_seed(seed + 7)
    npx = res * res
    emit = torch.zeros((npx, 3), dtype=DT, device=DEV)
    cam_img = {a: torch.zeros((npx, NCOMP, 3), dtype=DT, device=DEV) for a in arms}
    cover = torch.zeros((npx, 4), dtype=DT, device=DEV)
    t0len = torch.zeros(npx, dtype=DT, device=DEV); t0w = torch.zeros(npx, dtype=DT, device=DEV)
    t0room = torch.zeros(npx, dtype=DT, device=DEV)
    Ltab = O.t3([l['L'] for l in scene.lights])
    trunc = {a: torch.zeros(3, dtype=DT, device=DEV) for a in arms}
    calls = {a: 0 for a in arms}
    diag = {'exits': 0, 'agree_num': 0.0, 'n_domain_reentry': 0, 'k_seconds': {a: 0.0 for a in arms}, 'cont_seconds': 0.0}
    smooth = pl.dom.alpha == 0
    import time
    ci = 0
    for o, d, pix in cam_chunks(cam, res, spp, g, sub):
        cls, face, u, v, p, lidx = SC.first_hit_ml(pl, None, o, d)
        cover.index_add_(0, pix, torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).to(DT) / spp)
        em = cls == 2
        emit.index_add_(0, pix[em], Ltab[lidx[em]] / spp)
        dm = cls == 0
        if not bool(dm.any()):
            continue
        ol = pl.rigid.to_local_p(o[dm]); dl = pl.rigid.to_local_d(d[dm]); pixd = pix[dm]
        groups = []
        if smooth and smooth_group:
            t1 = time.time()
            ex, tr, cl = smooth_chain(pl, arms, ol, dl)
            torch.cuda.synchronize()
            for a in arms:
                diag['k_seconds'][a] += (time.time() - t1) / len(arms)
            groups.append((list(arms), ex, tr, cl))
        else:
            for a, K in arms.items():
                t1 = time.time()
                ex, tr, cl = rough_excursion(pl, K, a, ol, dl, gc)
                torch.cuda.synchronize(); diag['k_seconds'][a] += time.time() - t1
                groups.append(([a], ex, tr, cl))
        for names, ex, tr, cl in groups:
            for a in names:
                trunc[a] += tr[a]; calls[a] += cl[a]
            P, w, tag, sid, plen, thr = ex.cat()
            if P.shape[0] == 0:
                continue
            ow = pl.rigid.to_world_p(P); ww = pl.rigid.to_world_d(w)
            t1 = time.time()
            Le, Ln, opt, dg = continuation(scene, ctx_dj, pl, ow, ww, {a: Es_arms[a] for a in names}, gc, seed * 1000 + ci)
            diag['cont_seconds'] += time.time() - t1
            diag['exits'] += dg['n']; diag['agree_num'] += dg['class_agree_torch_drjit'] * dg['n']; diag['n_domain_reentry'] += dg['n_domain']
            px = pixd[sid]
            for a in names:
                T = thr[a]
                for kk, val in (('emit', Le), ('native', Ln), ('fix', opt[a]['fix']), ('bounce', opt[a]['bounce'])):
                    ci_ = tag * len(KINDS) + KINDS.index(kk)
                    cam_img[a].view(-1, 3).index_add_(0, px * NCOMP + ci_, T * val / spp)
            # T0 diagnostics (geometry; first group only)
            if names == groups[0][0]:
                m0 = tag == 1
                wgt = thr[names[0]][m0].mean(1)
                t0len.index_add_(0, px[m0], wgt * plen[m0]); t0w.index_add_(0, px[m0], wgt)
                cls_x, *_ = SC.first_hit_ml(pl, None, ow[m0] + 1e-7 * ww[m0], ww[m0])
                t0room.index_add_(0, px[m0], wgt * (cls_x == 1).to(DT))
        ci += 1
    out = {'emit': emit.view(res, res, 3).cpu().numpy(),
           'cam': {a: x.view(res, res, NCOMP, 3).cpu().numpy() for a, x in cam_img.items()},
           'cover': cover.view(res, res, 4).cpu().numpy(),
           't0_len': (t0len / t0w.clamp(min=1e-30)).view(res, res).cpu().numpy(),
           't0_room_frac': (t0room / t0w.clamp(min=1e-30)).view(res, res).cpu().numpy(),
           'truncated': {a: v.tolist() for a, v in trunc.items()}, 'invocations': calls,
           'diag': {'exits': diag['exits'], 'class_agree_torch_drjit': diag['agree_num'] / max(diag['exits'], 1),
                    'n_domain_reentry': diag['n_domain_reentry'], 'k_seconds': diag['k_seconds'], 'cont_seconds': diag['cont_seconds']}}
    return out
