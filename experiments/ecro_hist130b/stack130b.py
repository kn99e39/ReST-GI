"""WL130B current-architecture arms on the historical workloads (WL130 / WL130A mechanisms, frozen parameters):
  R3  B4   physical interface response (response130.PhysK) on the WL130 selected medium-aware state (dielectric ports carry the
           concentrated atom state; the gathered room light comes from couple130.RoomState at 3.125 cm cells, m_per_cell 64)
  R4  C2_s learned medium-aware H2 boundary response (response130.LearnK, frozen C2 SMOOTH checkpoints, seeds 13001 / 13002) on the
           same state contract
  diag B0  WL128 oracle exits on exact atoms (bounce: exact per-hit E_dir): isolates the RoomState discretisation from R3
Receiver maps: eval130.run_config unchanged (WL130A protocol values: n_half 4,194,304 atoms per half, two independent halves; receiver
bins HB_R = 0.78125 cm). Matched families: sphere BOUNCE (emitter -> one room Lambert event -> domain -> receivers); lens FIX
(emitter -> domain -> receivers).
Readouts (per half h, the arm's own half-h maps, an independent camera seed per half; spp = 64 per half):
  sphere  room-first OPT1 of the BOUNCE maps (camopt130a.opt_readout_ml index 0): rho(x1) / pi E_bounce(x1) at camera vertex 1
          = the class-2 (event 2 on the object) BOUNCE1 contribution of the historical counting;
  lens    lens-first pixels: the WL130A camera-side smooth chain (camopt130a.smooth_chain; the arm's own response on the camera side,
          analytic mirror / Snell kinematics) and, at the room hit x of every exit, OPT1 = rho(x) / pi E_fix(x) only (the class-1 read
          at event 2 followed by the FIX family; the WL130A continuation's native walk and OPT2 term are other families and are not
          evaluated); room-first pixels (context image only): OPT2 of the FIX maps (camera vertex 2 by cosine sampling).
  python stack130b.py maps WL       -> OUT/stack/maps_<WL>.pt + maps_<WL>.json
  python stack130b.py readout WL    -> OUT/stack/img_<WL>.npz + readout_<WL>.json
"""
import json, os, math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common130b as CM  # noqa: E402
import geom130b as GM  # noqa: E402

SC = GM.SC
O, S, G, C = GM.O, GM.S, GM.G, GM.C
CM130 = SC.CM
import camopt130a as CA  # noqa: E402
import response130 as RS  # noqa: E402
import eval130 as EV  # noqa: E402
import stage130 as ST  # noqa: E402
sys.path.insert(0, str(HERE.parent / 'ecro_si123'))
import jobs123 as J  # noqa: E402  (historical configuration loader; numpy only)

DT, DEV = O.DT, O.DEV
ARMS = ['B0', 'B4', 'C2_s13001', 'C2_s13002']
N_HALF = 4194304                 # WL130A protocol maps.n_half (not tuned)
M_PER_CELL = 64                  # WL130A protocol maps.m_per_cell
SEEDS = (13001, 13002)
LENS_SUB = 4                     # Amendment 2: camera samples per pixel per chunk of the lens camera chain (was the camopt130a default
                                 # 16; the L132 half ran out of the 13.5 GB cap). Same estimator / seed; only the chunk partition changes.


def cfg_cam(wl):
    cfg = J.wl_cfg(CM.ROOT, wl)
    return cfg, J.view_cam(cfg, CM.workloads()[wl])


def nets_frozen():
    return ST.load_nets(CM130.protocol(), False)


def setup(wl):
    cfg, cam = cfg_cam(wl)
    sc = GM.scene_for(wl, cfg)
    SC.activate(sc)
    return cfg, cam, sc


def job_maps(wl):
    out = CM.OUT / 'stack'; fn = out / f'maps_{wl}.pt'
    if fn.exists():
        return
    log = CM.Log(out / 'log.txt')
    cfg, cam, sc = setup(wl)
    lt = sc.lights[0]
    nets, hashes = nets_frozen()
    torch.cuda.reset_peak_memory_stats()
    rep = {'env': CM.env(), 'workload': wl, 'scene': sc.ident(), 'nets': {str(k): v for k, v in hashes.items()}, 'n_half': N_HALF}
    sphere = cfg['object']['shape'] == 'sphere'
    t0 = time.time()
    room = None
    if sphere:
        g = torch.Generator(device=DEV); g.manual_seed(CM.seed_of('room', wl))
        room = SC.RoomStateTex(sc.pl, lt, M_PER_CELL, g)
    rep['room_state_seconds'] = time.time() - t0
    kind, src = ('BOUNCE', 'bounce') if sphere else ('FIX', 'light')
    t0 = time.time()
    res, info = EV.run_config(sc.pl, src, lt, N_HALF, CM.seed_of('maps', wl), ARMS, {'lt': lt, 'room': room, 'nets': nets})
    torch.cuda.synchronize()
    rep['kind'] = kind; rep['seconds'] = time.time() - t0
    rep['arm_seconds'] = {a: info[a]['seconds'] for a in ARMS}; rep['ledger'] = {a: info[a]['ledger'] for a in ARMS}
    rep['n_atoms'] = {a: info[a]['n_atoms'] for a in ARMS}
    save = {}
    for a in ARMS:
        m = res[a]['maps'].double()                                     # [2, NFAM + 1, NBIN, 3] flux
        save[a] = {'E': (m[:, :S.NFAM].sum(1) / S.HB_R ** 2).float(), 'ER': (m[:, 0] / S.HB_R ** 2).float(),
                   'flux_fam': m[:, :S.NFAM].sum(2).float()}             # [2, NFAM, 3] total receiver flux per family
    tmp = fn.with_name(fn.name + '.tmp'); torch.save({'kind': kind, 'arms': save}, tmp); os.replace(tmp, fn)   # atomic: a resume never sees a torn file
    nets2, hashes2 = nets_frozen()
    rep['nets_unchanged'] = hashes == hashes2
    rep['peak_gpu_bytes'] = int(torch.cuda.max_memory_allocated())
    CM.jd(rep, out / f'maps_{wl}.json')
    log('maps', wl, kind, f'{rep["seconds"]:.0f}s', {a: round(s, 1) for a, s in rep['arm_seconds'].items()})


def arms_K(sc, nets):
    dom = sc.pl.dom
    return {'B0': RS.PhysK(dom), 'B4': RS.PhysK(dom), 'C2_s13001': RS.LearnK(dom, nets[13001]), 'C2_s13002': RS.LearnK(dom, nets[13002])}


def lens_cam_half(sc, camkey, res, spp, seed, Ks, Es):
    """Lens-first pixels: smooth camera-side chain of every arm (shared analytic kinematics, arm weights), OPT1 of the arm's FIX
    irradiance at the exits' room hits. Returns ({arm: [res, res, 3]}, cover [res, res, 4], truncated {arm: [3]}, invocations)."""
    pl = sc.pl
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    npx = res * res
    img = {a: torch.zeros((npx, 3), dtype=DT, device=DEV) for a in Ks}
    cover = torch.zeros((npx, 4), dtype=DT, device=DEV)
    trunc = {a: torch.zeros(3, dtype=DT, device=DEV) for a in Ks}; calls = {a: 0 for a in Ks}
    for o, d, pix in CA.cam_chunks(camkey, res, spp, g, sub=LENS_SUB):
        cls, face, u, v, p, lidx = SC.first_hit_ml(pl, None, o, d)
        cover.index_add_(0, pix, torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).to(DT) / spp)
        dm = cls == 0
        if not bool(dm.any()):
            continue
        ol = pl.rigid.to_local_p(o[dm]); dl = pl.rigid.to_local_d(d[dm]); pixd = pix[dm]
        ex, tr, cl = CA.smooth_chain(pl, Ks, ol, dl)
        for a in Ks:
            trunc[a] += tr[a]; calls[a] += cl[a]
        Pe, w, tag, sid, plen, thr = ex.cat()
        if Pe.shape[0] == 0:
            continue
        ow = pl.rigid.to_world_p(Pe); ww = pl.rigid.to_world_d(w)
        c2, f2, u2, v2, p2, _ = SC.first_hit_ml(pl, None, ow + 1e-7 * ww, ww)
        idx = S.bin_index(torch.where(c2 == 1, f2, torch.full_like(f2, -1)), u2, v2); ok = idx >= 0
        rho = SC.rho_at(f2, u2, v2)
        px = pixd[sid]
        for a in Ks:
            val = torch.zeros((Pe.shape[0], 3), dtype=DT, device=DEV)
            val[ok] = rho[ok] / math.pi * Es[a][idx[ok]]
            img[a].index_add_(0, px, thr[a] * val / spp)
    sh = lambda x: x.view(res, res, -1).cpu().numpy()
    return {a: sh(x) for a, x in img.items()}, sh(cover), {a: v.tolist() for a, v in trunc.items()}, calls


def job_readout(wl):
    out = CM.OUT / 'stack'; fn = out / f'img_{wl}.npz'
    if fn.exists():
        return
    log = CM.Log(out / 'log.txt')
    cfg, cam, sc = setup(wl)
    camkey = GM.register_camera(wl, cam)
    nets, hashes = nets_frozen()
    mp = torch.load(out / f'maps_{wl}.pt')
    kind = mp['kind']
    sphere = kind == 'BOUNCE'
    torch.cuda.reset_peak_memory_stats()
    arrays = {}; rep = {'env': CM.env(), 'workload': wl, 'kind': kind, 'camera': cam, 'nets': {str(k): v for k, v in hashes.items()},
                       'seconds': {}, 'spp_half': CM.SPP_CAM}
    Ks = arms_K(sc, nets)
    for h in range(2):
        seed = CM.seed_of('readout', wl, h)
        E = {a: mp['arms'][a]['E'][h].double().to(DEV) for a in ARMS}
        t0 = time.time()
        if sphere:
            ER = {a: mp['arms'][a]['ER'][h].double().to(DEV) for a in ARMS}
            Es = {a: {'m': E[a], 'mR': ER[a]} for a in ARMS}
            r, clsmap, pmap = CA.opt_readout_ml(sc.pl, camkey, CM.RES, Es, CM.SPP_CAM, CM.SPP_CAM, seed)
            for a in ARMS:
                arrays[f'M{h}_{a}'] = r[a]['m'][..., 0, :].astype(np.float32)          # OPT1 BOUNCE (matched estimand)
                arrays[f'MR{h}_{a}'] = r[a]['mR'][..., 0, :].astype(np.float32)        # its exterior-reflection (R) family part
            arrays[f'cls{h}'] = clsmap.astype(np.float32); arrays[f'pmap{h}'] = pmap.astype(np.float32)
            rep['seconds'][f'opt_readout_h{h}'] = time.time() - t0
        else:
            torch.cuda.synchronize(); t0 = time.time()
            img, cover, trunc, calls = lens_cam_half(sc, camkey, CM.RES, CM.SPP_CAM, seed, Ks, E)
            torch.cuda.synchronize(); rep['seconds'][f'camera_chain_h{h}'] = time.time() - t0
            rep[f'truncated_h{h}'] = trunc; rep[f'invocations_h{h}'] = calls
            t0 = time.time()
            r, clsmap, pmap = CA.opt_readout_ml(sc.pl, camkey, CM.RES, {a: {'m': E[a]} for a in ARMS}, CM.SPP_CAM, CM.SPP_CAM, seed + 500)
            rep['seconds'][f'opt_readout_h{h}'] = time.time() - t0
            for a in ARMS:
                arrays[f'M{h}_{a}'] = img[a].astype(np.float32)                         # lens-first: camera chain -> OPT1 FIX
                arrays[f'MO2{h}_{a}'] = r[a]['m'][..., 1, :].astype(np.float32)         # room-first: OPT2 FIX (context)
            arrays[f'cover{h}'] = cover.astype(np.float32); arrays[f'cls{h}'] = clsmap.astype(np.float32)
            arrays[f'pmap{h}'] = pmap.astype(np.float32)
        log('readout', wl, h, {k: round(v, 1) for k, v in rep['seconds'].items()})
    CM.savez(fn, **arrays)
    rep['peak_gpu_bytes'] = int(torch.cuda.max_memory_allocated())
    nets2, hashes2 = nets_frozen()
    rep['nets_unchanged'] = hashes == hashes2
    CM.jd(rep, out / f'readout_{wl}.json')


def job_pixgeom(wl):
    """Torch-side pixel-centre geometry for the correspondence checks (analysis): first-hit class / point of pixel-centre rays and, for
    the lens, the landing point on the floor of the forced-refraction chain (tracer_b.through_floor semantics on the analytic domain)."""
    out = CM.OUT / 'stack'; fn = out / f'pixgeom_{wl}.npz'
    if fn.exists():
        return
    cfg, cam, sc = setup(wl)
    camkey = GM.register_camera(wl, cam)
    res = CM.RES
    o, fw, rt, up, th = SC.R.cam_frame(camkey)
    pix = torch.arange(res * res, device=DEV)
    x = ((pix % res).to(DT) + 0.5) / res * 2 - 1; y = ((pix // res).to(DT) + 0.5) / res * 2 - 1
    D = O.normalize(O.t3(fw)[None] + (x * th)[:, None] * O.t3(rt)[None] - (y * th)[:, None] * O.t3(up)[None])
    Oo = O.t3(o)[None].expand_as(D)
    cls, face, u, v, p, lidx = SC.first_hit_ml(sc.pl, None, Oo, D)
    arrays = {'cls': cls.view(res, res).cpu().numpy(), 'face': face.view(res, res).cpu().numpy(), 'P': p.view(res, res, 3).cpu().numpy()}
    if cfg['object']['shape'] == 'lens':
        pl = sc.pl; dom = pl.dom
        land = torch.full((res * res, 3), float('nan'), dtype=DT, device=DEV)
        m = cls == 0
        ol = pl.rigid.to_local_p(Oo[m]); dl = pl.rigid.to_local_d(D[m])
        hit, t, f = dom.enter(ol, dl)
        Pc = ol + t[:, None] * dl
        _, _, wt, _, _ = RS.PhysK(dom).interact(dl, dom.normal(Pc, f), False, None)
        Dc = wt; alive = torch.ones(Pc.shape[0], dtype=torch.bool, device=DEV)
        idx_m = torch.nonzero(m)[:, 0]
        for _ in range(8):                                                     # forced refraction (through_floor: at most 8 hits)
            t2, f2 = dom.leave(Pc, Dc)
            P2 = Pc + t2[:, None] * Dc
            nn = dom.normal(P2, f2)
            w_m, _, w_t, _, tir = RS.PhysK(dom).interact(Dc, nn, True, None)
            out_ = alive & ~tir
            if bool(out_.any()):
                ow = pl.rigid.to_world_p(P2[out_]); ww = pl.rigid.to_world_d(w_t[out_])
                c2, f3, _, _, p3, _ = SC.first_hit_ml(pl, None, ow + 1e-7 * ww, ww)
                fl = (c2 == 1) & (f3 == 0)
                sel = idx_m[out_]
                land[sel[fl]] = p3[fl]
            alive = alive & tir
            if not bool(alive.any()):
                break
            Pc, Dc = P2, torch.where(tir[:, None], w_m, Dc)
        arrays['through'] = land.view(res, res, 3).cpu().numpy()
    CM.savez(fn, **arrays)


if __name__ == '__main__':
    what, wl = sys.argv[1], sys.argv[2]
    {'maps': job_maps, 'readout': job_readout, 'pixgeom': job_pixgeom}[what](wl)
    print('done', what, wl, flush=True)
