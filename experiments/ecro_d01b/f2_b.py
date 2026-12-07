"""WL119B (D01B) Stage C.7: second-event (glass single flight) information ladder, NEE scope, ECRO layout, on the 32 held-out C2 lights
(128-159) and the fixture light.

  python f2_b.py ROOT        -> C/f2_sph.json (+ C/f2family_sph.npz for the decoder family-transfer test)

The glass's single flight under R1 (light -> one room vertex y -> glass run -> out) is evaluated on backward chain samples of the glass
output cells (table / EXC semantics: uniform point in the coarse cell, uniform direction in the ECRO bin, native Fresnel-sampled delta
chain to the first exit; two independent chain sets A, B). Every predictor that is itself a Monte-Carlo estimate is computed twice with
independent random numbers (A with set A, B with set B), so the debiased metric removes the noise of the predictor as well as that of
the reference. Rungs (each a predictor of F2_exact on the same samples):
  F2_exact     tau * albedo(y) / pi * E_l(y): direct irradiance at the exit ray's room hit y (NEE on light l; the glass sphere occludes)
  room_patch   the same with the PATCH-AVERAGED direct irradiance of y's room patch (ECRO's patch-level first-event radiance)
  bin_s        cell-uniform incident from the room at the glass input cell under the true measure W_s (directions clamped as bin_of,
               z_c < 0 in ring 0): tau * Ebar_s[in] / W_s[in]; Ebar_s = dense gather (M_GDIR rays per cell and bin) of the patch-
               averaged room radiance; gather rays that reach light l see the emitter (first event) and carry 0 for light l
  bin_E1       the state-ray convention (patch-centre cosine, z_c >= 0, rays below the local horizon dropped): tau * Ebar_E1 / W_E1
  state_E1     the ECRO state-ray gather (tracer_d01 state rays, 8 per bin; rays that cross light l's sphere masked for light l, as the
               per-light state of Stage E) / W_E1
  state_frame  the same / OMEGA_COS (the WL119A EXC convention)
  exc1         the WL119A EXC matrix applied to state / OMEGA_COS (= WL119A's exc-variant glass single flight)
Exits that reach light l directly are first-event radiance (F1), not single flight: they carry 0 for light l in the per-exit rungs
(F2_exact, room_patch). The bin-averaged rungs (bin_s, bin_E1, state_E1, state_frame) multiply by tau only, with no light-hit mask:
their bin averages already carry light l's directions as zero (masked gather / state rays), and a binned representation cannot know
which exits inside a bin see the light, so the bin average applies to every exit of the bin (the ECRO / EXC convention, as exc1);
masking the exits again would count the light's directions twice (expected (1 - f)^2 instead of (1 - f) for a bin fraction f).
Each light is its own configuration (no other light sphere present), as in the WL119A C2 set. Every rung is evaluated in the red
channel (channel 0: the lights are white, the walls coloured; one channel suffices for the information ladder)."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import src_b as SB  # noqa: E402

M_CHAIN = 1024          # chain samples per glass output cell (coarse cell x ECRO bin) and set
M_GDIR = 128            # dense-gather rays per (glass cell, bin) and replica
NL_NEE = 16             # light samples per NEE estimate
N_PATCH_PTS = 256       # points per room patch for the patch-averaged direct irradiance (x 16 light samples)
LIGHT_IDX = list(range(128, 160))
SEED = 1191600000


def jdump(x, fn):
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(x, indent=1)); os.replace(tmp, fn)


def sphere_hit_t(O, W, c, r):
    """Entry distance of rays (O, W unit) into the sphere (c, r), +inf if missed or behind."""
    oc = O - c; b = (oc * W).sum(-1); cc = (oc * oc).sum(-1) - r * r; disc = b * b - cc
    t = -b - torch.sqrt(torch.clamp(disc, min=0))
    return torch.where((disc >= 0) & (t > 1e-9), t, torch.full_like(t, math.inf))


def main(root):
    import tracer_b as TB
    import eprep_b as EP
    mi, dr = TB.mi, TB.dr
    dev = torch.device('cuda')
    fn = root / 'C' / 'f2_sph.json'
    if fn.exists():
        return
    (root / 'C').mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    allL = C.c2_lights(160)
    lights = [allL[i] for i in LIGHT_IDX] + [C.FIX_LIGHT]
    nL = len(lights)
    LP = torch.as_tensor(np.array([l['pos'] for l in lights]), dtype=torch.float64, device=dev)
    LR = torch.as_tensor(np.array([float(l['L'][0]) for l in lights]), dtype=torch.float64, device=dev)
    obj = C.sphere_cfg('diel', C.FIX_SPHERE_C)
    ctx = TB.Ctx({'object': obj, 'lights': []}, None, 32, root=str(root / 'C'))
    G = SB.ObjGeo(obj, dev)
    nc = G.ncell(1); nout = nc * C.NB
    sc = torch.as_tensor(C.FIX_SPHERE_C, dtype=torch.float64, device=dev)
    Lay = ctx.L; NR = Lay.NRECT
    assert Lay.N - NR == nc, 'the ECRO coarse sphere layout is required'
    rects = C.rects()
    alb_rect = torch.as_tensor(np.array([C.ALBEDO[r[8]][0] for r in rects]), dtype=torch.float64, device=dev)
    nrm_rect = torch.as_tensor(np.array([np.cross(r[2], r[3]) for r in rects]), dtype=torch.float64, device=dev)
    alb_patch = torch.as_tensor(np.array([C.ALBEDO[int(m)][0] for m in Lay.PMAT[:NR]]), dtype=torch.float64, device=dev)
    prect = torch.as_tensor(np.asarray(Lay.PRECT[:NR]).astype(np.int64), device=dev)
    assert int(prect.min()) >= 0 and int(prect.max()) < len(rects)

    def gen(s):
        return torch.Generator(device=dev).manual_seed(int(SEED + s))

    def nee(Y, Ny, j, n_l, g):
        """Direct irradiance at points Y (normals Ny) from light j (cone sampling); the glass sphere occludes."""
        cpos = LP[j]; Lr = float(LR[j])
        d = cpos - Y; dist = d.norm(dim=1); ax = d / dist[:, None]
        cmax = torch.sqrt(torch.clamp(1 - (C.R_LIGHT / dist) ** 2, min=0)); pdf = 1.0 / (2 * math.pi * (1 - cmax))
        hx = torch.where((ax[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], dtype=torch.float64, device=dev),
                         torch.tensor([0.0, 1, 0], dtype=torch.float64, device=dev))
        e1 = torch.cross(ax, hx, dim=1); e1 = e1 / e1.norm(dim=1, keepdim=True); e2 = torch.cross(ax, e1, dim=1)
        E = torch.zeros(len(Y), dtype=torch.float64, device=dev)
        for _ in range(n_l):
            ct = 1 - torch.rand(len(Y), generator=g, device=dev, dtype=torch.float64) * (1 - cmax)
            st = torch.sqrt(torch.clamp(1 - ct * ct, min=0)); ph = 2 * math.pi * torch.rand(len(Y), generator=g, device=dev, dtype=torch.float64)
            w = ax * ct[:, None] + e1 * (st * torch.cos(ph))[:, None] + e2 * (st * torch.sin(ph))[:, None]
            cs = (w * Ny).sum(1)
            occ = torch.isfinite(sphere_hit_t(Y, w, sc, C.R_SPH)) & (sphere_hit_t(Y, w, sc, C.R_SPH) < dist)
            E += torch.where((cs > 1e-6) & ~occ, Lr * cs / pdf, torch.zeros_like(cs))
        return E / n_l

    def blocked(O, W, T):
        """[nL, n] rays (O, W) that reach light j's sphere before distance T."""
        return torch.stack([sphere_hit_t(O, W, LP[j], C.R_LIGHT) < T for j in range(nL)])

    # ---- patch-averaged first-event radiance of every room patch, per light, two independent replicas
    po = torch.as_tensor(Lay.PO[:NR], dtype=torch.float64, device=dev); pe1 = torch.as_tensor(Lay.PE1[:NR], dtype=torch.float64, device=dev)
    pe2 = torch.as_tensor(Lay.PE2[:NR], dtype=torch.float64, device=dev); pn = torch.as_tensor(Lay.PN[:NR], dtype=torch.float64, device=dev)
    pid = torch.arange(NR, device=dev).repeat_interleave(N_PATCH_PTS)
    Lpatch = []
    for rep in (0, 1):
        g = gen(10 + rep)
        a = torch.rand(len(pid), generator=g, device=dev, dtype=torch.float64); b = torch.rand(len(pid), generator=g, device=dev, dtype=torch.float64)
        Yp = po[pid] + a[:, None] * pe1[pid] + b[:, None] * pe2[pid]; Np = pn[pid]
        Eb = torch.stack([torch.zeros(NR, dtype=torch.float64, device=dev).index_add_(0, pid, nee(Yp, Np, j, 16, g)) / N_PATCH_PTS for j in range(nL)])
        Lpatch.append(Eb * (alb_patch / math.pi)[None])                       # [nL, NR]
    R = {'lights': 'C2 held-out 128-159 + the fixture light', 'M_chain': M_CHAIN, 'M_gdir': M_GDIR, 'NEE': NL_NEE,
         'room_patch_replica_rel_diff': float(((Lpatch[0] - Lpatch[1]).abs().sum() / (Lpatch[0] + Lpatch[1]).sum()).item())}

    def trace_room(O, W):
        """(room patch id or -1, hit distance) of rays in the light-free room scene (the glass sphere is present)."""
        Om = mi.Point3f(*[TB.F(np.ascontiguousarray(O[:, k].cpu().numpy())) for k in range(3)])
        Wm = mi.Vector3f(*[TB.F(np.ascontiguousarray(W[:, k].cpu().numpy())) for k in range(3)])
        si = ctx.scene.ray_intersect(mi.Ray3f(Om, Wm))
        ph_, _, _ = ctx.locate(si, -Wm)
        front = dr.dot(si.n, -Wm) > 1e-6
        dr.eval(ph_, front, si.t); dr.sync_thread()
        hp = torch.as_tensor(np.asarray(ph_).astype(np.int64), device=dev)
        ok = torch.as_tensor(np.asarray(front, bool) & np.asarray(si.is_valid(), bool), device=dev) & (hp >= 0) & (hp < NR)
        th = torch.as_tensor(np.where(np.asarray(si.is_valid(), bool), np.asarray(si.t, np.float64), np.inf), device=dev)
        return torch.where(ok, hp, torch.full_like(hp, -1)), th

    # ---- dense incident gathers at the glass input cells (coarse, k = 1), both conventions, two replicas
    Ebar = {}
    for conv in ('s', 'E1'):
        for rep in (0, 1):
            g = gen(20 + rep + (2 if conv == 'E1' else 0))
            p, nn_, cell = G.sample_cells(1, C.NB * M_GDIR, g)
            fr = G.frames(1)[cell]
            bins = torch.arange(len(cell), device=dev) % C.NB
            zb = bins // C.NPHI; pb = bins % C.NPHI
            z0 = zb.double() / C.NZ; z1 = (zb.double() + 1) / C.NZ
            if conv == 's':
                z0 = torch.where(zb == 0, torch.full_like(z0, -1.0), z0)
            zz = z0 + (z1 - z0) * torch.rand(len(cell), generator=g, device=dev, dtype=torch.float64)
            ph = (pb.double() + torch.rand(len(cell), generator=g, device=dev, dtype=torch.float64)) * (2 * math.pi / C.NPHI) - math.pi
            r = torch.sqrt(torch.clamp(1 - zz * zz, min=0))
            w = fr[:, 0] * (r * torch.cos(ph))[:, None] + fr[:, 1] * (r * torch.sin(ph))[:, None] + fr[:, 2] * zz[:, None]
            ct = (w * nn_).sum(1)
            wt = torch.clamp(ct, min=0) if conv == 's' else torch.where(ct > 1e-3, torch.clamp(zz, min=0), torch.zeros_like(zz))
            dom = (z1 - z0) * (2 * math.pi / C.NPHI)
            O = p + nn_ * 1e-4
            fwd = wt > 0
            hp, th = trace_room(O[fwd], w[fwd])
            blk = blocked(O[fwd], w[fwd], th)                                  # [nL, n_fwd]
            Lh = Lpatch[rep][:, torch.clamp(hp, 0, NR - 1)] * (hp >= 0)[None] * (~blk)
            slot = (cell * C.NB + bins)[fwd]
            cntc = torch.bincount(cell * C.NB + bins, minlength=nout).double()
            Eb = torch.zeros(nL, nout, dtype=torch.float64, device=dev)
            Eb.index_add_(1, slot, Lh * (wt * dom)[fwd][None])
            Ebar[(conv, rep)] = Eb / torch.clamp(cntc, min=1)[None]             # (1/A) int int L x weight dw dA per (cell, bin)
    # true measures, two independent replicas each (the ratio rungs use replica A with set A and B with set B)
    W_s = [G.w_meas(1, 1, 2048, 4, gen(30 + r), 's').reshape(-1) for r in (0, 1)]
    W_E1 = [G.w_meas(1, 1, 2048, 4, gen(32 + r), 'e1').reshape(-1) for r in (0, 1)]
    R['W_replica_rel_diff'] = {'s': float(((W_s[0] - W_s[1]).abs().sum() / (W_s[0] + W_s[1]).sum()).item()),
                               'E1': float(((W_E1[0] - W_E1[1]).abs().sum() / (W_E1[0] + W_E1[1]).sum()).item())}
    omf = SB.ObjGeo.om_frame(1, dev).repeat(nc)
    # ---- ECRO state rays (tracer_d01.state_rays, seed 86001) at the glass patches: per-light masked gather of the room radiance
    hit, dbin, cz, o_s, w_s, tt_s, ok_s = EP.state_rays_full(ctx)
    st_file = root / 'E' / 'state_diel_coarse.npz'
    if st_file.exists():
        R['state_rays_match_eprep'] = bool(np.array_equal(np.load(st_file)['hit'], hit))
    sl = slice(NR * C.K, (NR + nc) * C.K)
    hit_g = torch.as_tensor(hit[NR:].reshape(-1).astype(np.int64), device=dev)
    cz_g = torch.as_tensor(cz[NR:].reshape(-1).astype(np.float64), device=dev)
    Og = torch.as_tensor(o_s[sl], device=dev); Wg = torch.as_tensor(w_s[sl], device=dev); Tg = torch.as_tensor(tt_s[sl], device=dev)
    blk_g = blocked(Og, Wg, Tg)                                                 # [nL, nc * K]
    rw = cz_g * (2 * math.pi / C.NB) / C.KAPPA
    kk = torch.arange(nc * C.K, device=dev)
    rows = (kk // C.K) * C.NB + (kk % C.K) // C.KAPPA
    okr = (hit_g >= 0) & (hit_g < NR)
    E1s = []
    for rep in (0, 1):
        val = Lpatch[rep][:, torch.clamp(hit_g, 0, NR - 1)] * (okr[None] & ~blk_g) * rw[None]
        E1s.append(torch.zeros(nL, nout, dtype=torch.float64, device=dev).index_add_(1, rows, val))
    T1 = torch.as_tensor(np.load(root / 'wl119a' / 'C' / 'exc.npz')['T'], dtype=torch.float64, device=dev)
    excp = [(T1 @ (E1s[rep] / omf[None]).T).T for rep in (0, 1)]               # T[out, in] (model_d01.apply_factors)
    # ---- chain sets: exact / patch / binned / state predictors on the same samples
    keys = ('F2', 'room_patch', 'bin_s', 'bin_E1', 'state_E1', 'state_frame', 'exc1')
    acc = {(s_, k): torch.zeros(nL, nout, dtype=torch.float64, device=dev) for s_ in (0, 1) for k in keys}
    cnts = [torch.zeros(nout, dtype=torch.float64, device=dev) for _ in (0, 1)]
    zneg = [0.0, 0.0]
    frc = G.frames(1)
    for s_ in (0, 1):
        g = gen(40 + s_)
        for ch in TB.chain_chunks(obj, 1, M_CHAIN, SEED // 1000 + 620 + s_ * 7, root=str(root / 'C')):
            cnts[s_] += torch.as_tensor(ch['cnt'], device=dev)
            xe = torch.as_tensor(ch['xe'], device=dev); we = torch.as_tensor(ch['we'], device=dev)
            we = we / torch.clamp(we.norm(dim=1, keepdim=True), min=1e-12)
            tau = torch.as_tensor(ch['tau'], device=dev); cl = torch.as_tensor(ch['cell'], device=dev)
            live = tau > 0
            xe, we, tau, cl = xe[live], we[live], tau[live], cl[live]
            O1 = xe + we * 1e-4
            hp, th = trace_room(O1, we)
            okr_c = hp >= 0
            hpc = torch.clamp(hp, 0, NR - 1)
            Y = torch.where(okr_c[:, None], O1 + we * torch.where(okr_c, th, torch.zeros_like(th))[:, None], torch.zeros_like(O1))
            rid = prect[hpc]
            Ny = nrm_rect[rid]; Ay = alb_rect[rid] * okr_c
            inp = G.chain_inputs(xe, we, 1, 1)
            zc = (we * frc[torch.div(inp, C.NB, rounding_mode='floor'), 2]).sum(1)
            dirl = blocked(xe, we, th)                                          # [nL, n]: the exit sees light j first
            for j in range(nL):
                keep = (~dirl[j]).double() * tau         # per-exit rungs: an exit that sees light j first carries 0 (F1, not F2)
                rep = s_
                # bin-averaged rungs: tau only (their bin averages already carry light j's directions as zero)
                vals = {'F2': Ay / math.pi * nee(Y, Ny, j, NL_NEE, g) * keep,
                        'room_patch': Lpatch[rep][j, hpc] * okr_c * keep,
                        'bin_s': Ebar[('s', rep)][j, inp] / torch.clamp(W_s[rep][inp], min=1e-300) * tau,
                        'bin_E1': Ebar[('E1', rep)][j, inp] / torch.clamp(W_E1[rep][inp], min=1e-300) * tau,
                        'state_E1': E1s[rep][j, inp] / torch.clamp(W_E1[rep][inp], min=1e-300) * tau,
                        'state_frame': E1s[rep][j, inp] / torch.clamp(omf[inp], min=1e-300) * tau,
                        'exc1': None}
                for k, v in vals.items():
                    if v is not None:
                        acc[(s_, k)][j].index_add_(0, cl, v)
                if j == nL - 1:
                    zneg[s_] += float((vals['F2'] * (zc < 0)).sum()) / max(float(vals['F2'].sum()), 1e-300)
    mean = {(s_, k): acc[(s_, k)] / torch.clamp(cnts[s_], min=1)[None] for s_ in (0, 1) for k in keys}
    mean[(0, 'exc1')], mean[(1, 'exc1')] = excp[0], excp[1]                  # EXC predicts the cell output directly
    FA, FB = mean[(0, 'F2')], mean[(1, 'F2')]
    ho = slice(0, len(LIGHT_IDX))

    def met(PA, PB):
        num = ((PA - FA) * (PB - FB)).sum(1); den = (FA * FB).sum(1)
        Pa, Pb, Fa, Fb = [x.view(nL, nc, C.NB) for x in (PA, PB, FA, FB)]
        om3 = omf.view(nc, C.NB)[None]
        Pa, Pb, Fa, Fb = [(x * om3).sum(2) for x in (Pa, Pb, Fa, Fb)]           # per-cell exitance-like totals (cos-weighted)
        nump = ((Pa - Fa) * (Pb - Fb)).sum(1); denp = (Fa * Fb).sum(1)
        fl = (Pa + Pb).sum(1) / torch.clamp((Fa + Fb).sum(1), min=1e-300)
        return {'bin_pooled_heldout': math.sqrt(max(float(num[ho].sum()), 0) / float(den[ho].sum())),
                'cell_pooled_heldout': math.sqrt(max(float(nump[ho].sum()), 0) / float(denp[ho].sum())),
                'flux_ratio_median_heldout': float(torch.median(fl[ho])),
                'bin_fixture_light': math.sqrt(max(float(num[-1]), 0) / float(den[-1])),
                'per_light_bin': np.sqrt(np.maximum(num.cpu().numpy(), 0) / np.maximum(den.cpu().numpy(), 1e-300)).tolist()}
    R['rungs'] = {k: met(mean[(0, k)], mean[(1, k)]) for k in keys if k != 'F2'}
    R['F2_set_rel_diff'] = float(((FA - FB).abs().sum() / (FA + FB).sum()).item())
    R['F2_zc_negative_share_fixture_light'] = [zneg[0], zneg[1]]
    R['t_s'] = round(time.perf_counter() - t0, 1)
    np.savez(root / 'C' / 'f2family_sph.npz', Ebar_s0=Ebar[('s', 0)].cpu().numpy().astype(np.float32), Ebar_s1=Ebar[('s', 1)].cpu().numpy().astype(np.float32),
             W_s=W_s[0].cpu().numpy(), F2A=FA.cpu().numpy().astype(np.float32), F2B=FB.cpu().numpy().astype(np.float32))
    jdump(R, fn)
    print(json.dumps({k: round(v['bin_pooled_heldout'], 4) for k, v in R['rungs'].items()}), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 2 and int(sys.argv[2]) > 1:          # development scale
        M_CHAIN = max(16, M_CHAIN // int(sys.argv[2])); M_GDIR = max(4, M_GDIR // int(sys.argv[2]))
    main(Path(sys.argv[1]))
    sys.stdout.flush()
    os._exit(0)
