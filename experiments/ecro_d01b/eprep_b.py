"""WL119B (D01B) Stage E inputs (GPU jobs; atomic outputs; existing outputs skipped):

  python eprep_b.py ROOT state LAYOUT KIND      per-light coupling state of the C2 fits                      E/state_<KIND>_<LAYOUT>.npz
  python eprep_b.py ROOT r2o LAYOUT REP         exact glass-sender incident at room patches (oracle control)  E/r2o_<LAYOUT>_r<REP>.npz
  python eprep_b.py ROOT f2o LAYOUT REP         exact NEE-scope glass single flight (oracle control)          E/f2o_<LAYOUT>_r<REP>.npz
  python eprep_b.py ROOT gfine LAYOUT LEVEL K   dense glass state rays of the selected input encoding        E/gfine_<LAYOUT>_<lev>_m<m>.npz
  python eprep_b.py ROOT exc2                   a second WL119A-recipe EXC realisation (seed 1214000001)      C/exc2.npz

LAYOUT coarse / spr; KIND diel / opaque (the S / O fixtures at the WL119A position).
Per-light state: the WL119A C2 fits used the state of lt_0000_r0, traced in the 8-light group-0 scene (rays hitting any of those light
spheres dropped) for every light, while every target is a single-light scene. The WL119B state traces the same state rays (tracer_d01
state_rays: seed 86001, per-patch points and in-bin directions) in a scene WITHOUT light spheres, and stores, for each of the 160 C2
lights, the rays whose segment to their first hit crosses THAT light's own sphere (in that light's scene they see the emitter and are
invalid). E1 of light l = G_free @ Bq_l minus the masked rays' contributions.
R2o: for every room-patch state ray whose (light-free) first hit is the glass sphere's outer surface, the radiance arriving along the ray
from the glass = the glass's first-event outgoing radiance at the hit point towards the room point, by NC backward delta chains through
the sphere and a light-sphere hit test per light (tau L_l); r2o[l, n * 64 + b] = sum over those rays of patch n, bin b of
rw * mean(tau L_l) (rw = cz dOmega / kappa, the E1 quadrature weight), rays masked for light l excluded.
F2o: the glass's single flight under R1 with NEE-scope room radiance: for every glass output cell (patch, bin) M backward chains (table /
EXC semantics) whose exit ray hits a room rectangle at y (not a light) contribute tau * albedo(y) / pi * E_l(y), E_l(y) = direct irradiance
of light l at y with the glass sphere as occluder (cone sampling of the light sphere, NL samples); exits that reach light l directly are
first-event radiance (F1), not single flight."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402

NC_R2O = 64
M_F2O = {'coarse': 1024, 'spr': 128}
NL_F2O = 16


def savez(fn, **kw):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


def fix_cfg(layout, kind):
    cfg = {'object': C.sphere_cfg(kind, C.FIX_SPHERE_C), 'lights': []}
    if layout == 'spr':
        cfg['layout'] = 'spr'
    return cfg


def state_rays_full(ctx, seed=86001):
    """tracer_d01.Ctx.state_rays with the ray origins, directions and first-hit distances exposed (same random draws)."""
    import tracer_b as TB
    mi, dr = TB.mi, TB.dr
    L = ctx.L; N = L.N
    rs = np.random.default_rng(seed)
    us = rs.random((4, N * C.K)).astype(np.float32)
    ri = dr.arange(TB.U, N * C.K); pid = ri // C.K; k = ri % C.K
    p, nn = ctx.patch_point(pid, TB.F(us[0]), TB.F(us[1]))
    t, bv, n = ctx.frame(pid)
    wl = TB.T0.Ctx.dir_in_bin(k // C.KAPPA, TB.F(us[2]), TB.F(us[3]))
    w = t * wl.x + bv * wl.y + n * wl.z
    ok = dr.dot(w, nn) > 1e-3
    o = p + nn * 1e-4
    si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
    valid = ok & si.is_valid() & dr.eq(si.emitter(ctx.scene, ok), None)
    front = dr.dot(si.n, -w) > 1e-6
    ph, bh, _ = ctx.locate(si, -w)
    hit = dr.select(valid & front & (ph >= 0), ph, TB.I32(-1))
    dr.eval(hit, bh, o, w, si.t, ok); dr.sync_thread()
    g3 = lambda v: np.stack([np.asarray(v.x), np.asarray(v.y), np.asarray(v.z)], 1)
    tt = np.asarray(si.t, np.float64); tt[~np.asarray(si.is_valid(), bool)] = np.inf
    return (np.asarray(hit).astype(np.int32).reshape(N, C.K), np.asarray(bh).astype(np.uint8).reshape(N, C.K), np.asarray(wl.z, np.float32).reshape(N, C.K),
            g3(o).astype(np.float64), g3(w).astype(np.float64), tt, np.asarray(ok, bool))


def blocked_by(o, w, tmax, light):
    """Rays (o, w) whose segment (0, tmax) crosses the light sphere."""
    c = np.asarray(light['pos'], np.float64)
    oc = o - c; b = (oc * w).sum(1); cc = (oc * oc).sum(1) - C.R_LIGHT ** 2
    disc = b * b - cc
    t0 = -b - np.sqrt(np.maximum(disc, 0))
    return (disc >= 0) & (t0 > 0) & (t0 < tmax)


def job_state(root, layout, kind):
    import tracer_b as TB
    fn = root / 'E' / f'state_{kind}_{layout}.npz'
    if fn.exists():
        return
    ctx = TB.Ctx(fix_cfg(layout, kind), None, 32, root=str(root / 'C'))
    hit, dbin, cz, o, w, tt, ok = state_rays_full(ctx)
    lights = C.c2_lights(160)
    rows = []; cols = []
    for li, l in enumerate(lights):
        b = np.nonzero(blocked_by(o, w, tt, l) & ok)[0]
        rows.append(np.full(len(b), li, np.int32)); cols.append(b.astype(np.int32))
    L = ctx.L
    savez(fn, hit=hit, dbin=dbin, cz=cz, blk_light=np.concatenate(rows), blk_ray=np.concatenate(cols), nrect=L.NRECT,
          pc=L.PC.astype(np.float32), pn=L.PN.astype(np.float32), pt=L.PT.astype(np.float32), parea=L.PAREA.astype(np.float32),
          pmat=L.PMAT.astype(np.int64))


def chains_from(ctx, si, ray, active, nc_rep, rng):
    """Backward delta chains from object hits si (incoming along ray): exit point / direction / throughput (tracer_b.chain_chunks loop)."""
    import tracer_b as TB
    mi, dr = TB.mi, TB.dr
    bctx = mi.BSDFContext(); thr = TB.F(1.0)
    n = dr.width(active)
    xe = dr.zeros(mi.Point3f, n); we = dr.zeros(mi.Vector3f, n); tau = TB.F(0.0); done = TB.B_(False)
    for depth in range(TB.MAXD):
        bsdf = si.bsdf(ray)
        bs, bw = bsdf.sample(bctx, si, rng.next_1d(), rng.next_2d(), active)
        thr = thr * bw[0]; active &= dr.neq(bw[0], 0.0)
        ray = si.spawn_ray(si.to_world(bs.wo))
        si_n = ctx.scene.ray_intersect(ray, active)
        outm = active & ~(si_n.is_valid() & dr.eq(si_n.shape, ctx.obj))
        xe = dr.select(outm, si.p, xe); we = dr.select(outm, ray.d, we); tau = dr.select(outm, thr, tau); done |= outm
        active &= si_n.is_valid() & dr.eq(si_n.shape, ctx.obj)
        si = si_n
        rng.schedule_state(); dr.schedule(si, ray, thr, active, xe, we, tau, done); dr.eval()
        if not dr.any(active):
            break
    dr.eval(xe, we, tau, done); dr.sync_thread()
    g3 = lambda v: np.stack([np.asarray(v.x), np.asarray(v.y), np.asarray(v.z)], 1).astype(np.float64)
    return g3(xe), g3(we), np.where(np.asarray(done, bool), np.asarray(tau, np.float64), 0.0)


def light_hits_np(xe, we, lights):
    """[n_lights, n] radiance L if the ray (xe, we) hits the light sphere (in front), else 0 (torch on the GPU)."""
    import torch
    import src_b as SB
    dev = torch.device('cuda')
    X = torch.as_tensor(xe, device=dev); Wd = torch.as_tensor(we, device=dev)
    Wd = Wd / torch.clamp(Wd.norm(dim=1, keepdim=True), min=1e-12)
    return SB.light_hit(X, Wd, lights, dev)


def job_r2o(root, layout, rep):
    import tracer_b as TB
    import torch
    mi, dr = TB.mi, TB.dr
    fn = root / 'E' / f'r2o_{layout}_r{rep}.npz'
    if fn.exists():
        return
    ctx = TB.Ctx(fix_cfg(layout, 'diel'), None, 32, root=str(root / 'C'))
    st = np.load(root / 'E' / f'state_diel_{layout}.npz')
    hit, cz = st['hit'], st['cz']
    hit0, dbin, cz0, o, w, tt, ok = state_rays_full(ctx)
    assert np.array_equal(hit0, hit), 'state mismatch'
    N = ctx.L.N; nr = ctx.L.NRECT
    rays = np.nonzero((hit.ravel() >= nr) & (np.repeat(np.arange(N), C.K) < nr))[0]   # room-patch rays whose first hit is the sphere
    lights = C.c2_lights(160)
    n = len(rays) * NC_R2O
    rr = np.repeat(rays, NC_R2O)
    O = mi.Point3f(*[TB.F(np.ascontiguousarray(o[rr, k])) for k in range(3)]); Wv = mi.Vector3f(*[TB.F(np.ascontiguousarray(w[rr, k])) for k in range(3)])
    ray = mi.Ray3f(O, Wv)
    si = ctx.scene.ray_intersect(ray)
    act = si.is_valid() & dr.eq(si.shape, ctx.obj)
    rng = TB.Rng(1191500000 + rep * 1000 + (0 if layout == 'coarse' else 7), n)
    xe, we, tau = chains_from(ctx, si, ray, act, NC_R2O, rng)
    val = (light_hits_np(xe, we, lights) * torch.as_tensor(tau, device='cuda')[None]).view(len(lights), len(rays), NC_R2O).mean(2).cpu().numpy()
    # mask rays blocked by each light's own sphere (in that light's scene they see the emitter)
    bl = {}
    for li, ri in zip(st['blk_light'], st['blk_ray']):
        bl.setdefault(int(li), set()).add(int(ri))
    rw = (cz.ravel()[rays] * (2 * math.pi / C.NB) / C.KAPPA)
    rowcell = (rays // C.K) * C.NB + (rays % C.K) // C.KAPPA
    out = np.zeros((len(lights), N * C.NB), np.float64)
    for li in range(len(lights)):
        m = np.ones(len(rays), bool)
        if li in bl:
            m &= ~np.isin(rays, np.fromiter(bl[li], np.int64))
        out[li] = np.bincount(rowcell[m], weights=rw[m] * val[li, m], minlength=N * C.NB)
    savez(fn, r2o=out.astype(np.float32).reshape(len(lights), N, C.NB), glass_rays=rays.astype(np.int32), nc=NC_R2O)


def job_f2o(root, layout, rep):
    import tracer_b as TB
    import torch
    mi, dr = TB.mi, TB.dr
    dev = torch.device('cuda')
    fn = root / 'E' / f'f2o_{layout}_r{rep}.npz'
    if fn.exists():
        return
    lev = 1 if layout == 'coarse' else 4
    obj = C.sphere_cfg('diel', C.FIX_SPHERE_C)
    ctx = TB.Ctx(fix_cfg(layout, 'diel'), None, 32, root=str(root / 'C'))
    lights = C.c2_lights(160)
    ncell = C.SPH_NPHI * C.SPH_NZ * lev * lev; nout = ncell * C.NB
    acc = torch.zeros(len(lights), nout, 3, dtype=torch.float64, device=dev); cnt = np.zeros(nout)
    sc = torch.as_tensor(C.FIX_SPHERE_C, dtype=torch.float64, device=dev)
    # per-channel albedo by material id (the walls are coloured; the lights are white): [9, 3]
    alb = torch.as_tensor(np.array([C.ALBEDO[m] for m in range(4)] + [(0, 0, 0)] * 4 + [C.ALBEDO[8]], np.float64), dtype=torch.float64, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1191510000 + rep * 100 + lev)
    for ch in TB.chain_chunks(obj, lev, M_F2O[layout], 1191520000 + rep * 1000 + lev, root=str(root / 'C')):
        cnt += ch['cnt']
        xe, we, tau, cell = ch['xe'], ch['we'], ch['tau'], ch['cell']
        # trace the exit rays into the room (light-free scene with the sphere); room rectangle hits only
        O = mi.Point3f(*[TB.F(np.ascontiguousarray(xe[:, k] + we[:, k] * 1e-4)) for k in range(3)])
        Wv = mi.Vector3f(*[TB.F(np.ascontiguousarray(we[:, k])) for k in range(3)])
        si = ctx.scene.ray_intersect(mi.Ray3f(O, Wv))
        ri = ctx.rect_index(si)
        dr.eval(si.p, si.t, ri); dr.sync_thread()
        rih = np.asarray(ri); okr = (rih >= 0) & np.asarray(si.is_valid(), bool)
        Y = torch.as_tensor(np.stack([np.asarray(si.p.x), np.asarray(si.p.y), np.asarray(si.p.z)], 1), dtype=torch.float64, device=dev)
        thit = torch.as_tensor(np.where(okr, np.asarray(si.t, np.float64), np.inf), device=dev)
        rects = C.rects()
        nrm = torch.as_tensor(np.array([np.cross(r[2], r[3]) for r in rects]), dtype=torch.float64, device=dev)
        matid = torch.as_tensor(np.array([r[8] for r in rects]), device=dev)
        rid = torch.as_tensor(np.maximum(rih, 0), device=dev).long()
        Ny = nrm[rid]; Ay = alb[matid[rid]] * torch.as_tensor(okr, device=dev)[:, None]          # [n, 3]
        X = torch.as_tensor(xe, device=dev); Wd = torch.as_tensor(we, device=dev); Wd = Wd / torch.clamp(Wd.norm(dim=1, keepdim=True), min=1e-12)
        T = torch.as_tensor(tau, device=dev); cl = torch.as_tensor(cell, device=dev)
        for li, l in enumerate(lights):
            cpos = torch.as_tensor(l['pos'], dtype=torch.float64, device=dev); Lr = float(l['L'][0])
            # exits reaching the light before the room are first-event radiance, not single flight
            oc = X - cpos; b = (oc * Wd).sum(1); c_ = (oc * oc).sum(1) - C.R_LIGHT ** 2; disc = b * b - c_
            tl = -b - torch.sqrt(torch.clamp(disc, min=0)); direct = (disc >= 0) & (tl > 0) & (tl < thit)
            # NEE-scope direct irradiance at y with the sphere as occluder (cone sampling of the light sphere)
            d = cpos - Y; dist = d.norm(dim=1); ax = d / dist[:, None]
            cmax = torch.sqrt(torch.clamp(1 - (C.R_LIGHT / dist) ** 2, min=0)); pdf = 1.0 / (2 * math.pi * (1 - cmax))
            hx = torch.where((ax[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], dtype=torch.float64, device=dev), torch.tensor([0.0, 1, 0], dtype=torch.float64, device=dev))
            e1 = torch.cross(ax, hx, dim=1); e1 = e1 / e1.norm(dim=1, keepdim=True); e2 = torch.cross(ax, e1, dim=1)
            E = torch.zeros(len(Y), dtype=torch.float64, device=dev)
            for _ in range(NL_F2O):
                ct = 1 - torch.rand(len(Y), generator=gen, device=dev, dtype=torch.float64) * (1 - cmax)
                stt = torch.sqrt(torch.clamp(1 - ct * ct, min=0)); ph = 2 * math.pi * torch.rand(len(Y), generator=gen, device=dev, dtype=torch.float64)
                wl = ax * ct[:, None] + e1 * (stt * torch.cos(ph))[:, None] + e2 * (stt * torch.sin(ph))[:, None]
                cs = (wl * Ny).sum(1)
                q = Y - sc; bq = (q * wl).sum(1); cq = (q * q).sum(1) - C.R_SPH ** 2; dq = bq * bq - cq
                tq = -bq - torch.sqrt(torch.clamp(dq, min=0)); occ = (dq >= 0) & (tq > 1e-6) & (tq < dist)
                E += torch.where((cs > 1e-6) & ~occ, Lr * cs / pdf, torch.zeros_like(cs))
            Lroom = Ay / math.pi * (E / NL_F2O)[:, None]                                         # [n, 3]
            val = torch.where(direct[:, None], torch.zeros_like(Lroom), Lroom) * T[:, None]
            acc[li].index_add_(0, cl, val)
        del si, O, Wv
    F2 = (acc / torch.clamp(torch.as_tensor(cnt, device=dev), min=1)[None, :, None]).cpu().numpy()
    savez(fn, f2o=F2.astype(np.float32).reshape(len(lights), ncell, C.NB, 3), samples=M_F2O[layout], nl=NL_F2O)


def job_gfine(root, layout, lev, k):
    """Dense glass state rays of input encoding (lev, k) in the light-free scene (+ per-light masks), value = max(w . n_true, 0) *
    dOmega_subbin / kappa_f; row = input cell (object cell at lev x 64 bins x k^2 sub-bins), col = hit room patch * 64 + dbin."""
    import tracer_b as TB
    import src_b as SB
    mi, dr = TB.mi, TB.dr
    nm = SB.LEVEL_NAMES[lev]
    fn = root / 'E' / f'gfine_{layout}_{nm}_m{k * k}.npz'
    if fn.exists():
        return
    ctx = TB.Ctx(fix_cfg(layout, 'diel'), None, 32, root=str(root / 'C'))
    nc = C.SPH_NPHI * C.SPH_NZ * lev * lev; m = k * k; nin = nc * C.NB * m; kap = 8; n = nin * kap
    rng = TB.Rng(1191530000 + lev * 10 + k, n)
    lane = dr.arange(TB.U, n); slot = lane // kap
    cell = slot // (C.NB * m); rem = slot % (C.NB * m); bn = rem // m; sb = rem % m
    u2 = rng.next_2d()
    p, nn, fr = ctx._cell_point(cell, lev, u2.x, u2.y)
    zb = TB.F(bn // C.NPHI) * k + TB.F(sb // k); pb = TB.F(bn % C.NPHI) * k + TB.F(sb % k)
    zz = (zb + rng.next_1d()) / (C.NZ * k); ph = (pb + rng.next_1d()) * (2 * math.pi / (C.NPHI * k)) - math.pi
    r = dr.safe_sqrt(1.0 - zz * zz)
    t, bv, nf = fr
    w = t * (r * dr.cos(ph)) + bv * (r * dr.sin(ph)) + nf * zz
    cs = dr.dot(w, nn); ok = cs > 1e-3
    o = p + nn * 1e-4
    si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
    valid = ok & si.is_valid() & (dr.dot(si.n, -w) > 1e-6)
    ph_, bh, _ = ctx.locate(si, -w)
    valid &= (ph_ >= 0) & (ph_ < ctx.L.NRECT)
    dr.eval(valid, ph_, bh, cs, o, w, si.t); dr.sync_thread()
    v = np.asarray(valid, bool)
    g3 = lambda q: np.stack([np.asarray(q.x), np.asarray(q.y), np.asarray(q.z)], 1).astype(np.float64)
    O, Wd = g3(o), g3(w); tt = np.where(np.asarray(si.is_valid(), bool), np.asarray(si.t, np.float64), np.inf)
    lights = C.c2_lights(160)
    rows_l = []; cols_l = []
    for li, l in enumerate(lights):
        b = np.nonzero(blocked_by(O, Wd, tt, l) & v)[0]
        rows_l.append(np.full(len(b), li, np.int32)); cols_l.append(b.astype(np.int32))
    idx = np.nonzero(v)[0]
    savez(fn, rows=np.asarray(slot)[idx].astype(np.int32), cols=(np.asarray(ph_)[idx].astype(np.int64) * C.NB + np.asarray(bh)[idx]).astype(np.int32),
          vals=(np.asarray(cs)[idx] * (2 * math.pi / (C.NB * m)) / kap).astype(np.float32), ray=idx.astype(np.int32),
          blk_light=np.concatenate(rows_l), blk_ray=np.concatenate(cols_l), shape=np.array([nin, ctx.L.N * C.NB]), level=lev, k=k)


def job_exc2(root):
    import tracer_d01 as T0
    fn = root / 'C' / 'exc2.npz'
    if fn.exists():
        return
    Te, info = T0.build_exc('diel', samples=65536, seed=1214000001)
    savez(fn, T=Te, info=json.dumps(info))


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    t0 = time.perf_counter()
    if job == 'state':
        job_state(root, a[0], a[1])
    elif job == 'r2o':
        job_r2o(root, a[0], int(a[1]))
    elif job == 'f2o':
        job_f2o(root, a[0], int(a[1]))
    elif job == 'gfine':
        job_gfine(root, a[0], int(a[1]), int(a[2]))
    elif job == 'exc2':
        job_exc2(root)
    else:
        raise ValueError(job)
    with open(root / 'jobs_E.jsonl', 'a') as f:
        f.write(json.dumps({'job': job, 'args': a, 's': round(time.perf_counter() - t0, 2), 't': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
    sys.stdout.flush()
    os._exit(0)
