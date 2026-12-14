"""WL130A focused tests (contract / convention / accounting). Usage: python tests130a.py [out.json] [quick]."""
import json, math, sys, time
import numpy as np
import torch

import scene130a as SC
import walk130a as W
import camopt130a as CA

O, S, R, G, TD, mi, dr = SC.O, SC.S, SC.R, SC.G, SC.TD, SC.mi, SC.dr
DT, DEV = O.DT, O.DEV
CAT = SC.catalogue()
RS = None


def _rs():
    global RS
    if RS is None:
        import response130 as RS_
        RS = RS_
    return RS


def nets(rough):
    import stage130 as ST
    return ST.load_nets(SC.CM.protocol(), rough)


def t_nsplit(res=64, spp=8):
    """N_room + N_obj == render_b (identical sampling) on every Stage A fixture."""
    out = {}
    for k in ('A_SPH', 'A_RSPH', 'A_SLAB', 'A_PRISM'):
        sc = CAT[k]; SC.activate(sc)
        ctx = TD.Ctx(sc.cfg(), 'V0', res)
        nr, no = W.render_n_split(ctx, spp, 777)
        nb = ctx.render_b(spp, 777)
        d = np.abs(nr[..., 3, :] + no - nb[..., 3, :]).max()
        ev = np.abs(nr[..., :3, :].sum(2) - nr[..., 3, :]).max()
        out[k] = {'max_abs_diff_total': float(d), 'max_abs_events': float(ev), 'N_obj_share': float(no.sum() / max(nb[..., 3, :].sum(), 1e-30)),
                  'pass': bool(d <= 1e-6 * max(nb.max(), 1) and ev <= 1e-6 * max(nb.max(), 1))}
    return out


def t_opt_regression(res=64):
    """opt_readout_ml (plain room, one light) == render128.opt_readout (original first_hit / rho_of) for the same seed and maps."""
    sc = CAT['A_SPH']
    m = torch.load(SC.CM.REPO / 'results' / 'mch130' / 'stageC' / 'SPH' / 'maps_C.pt')
    est = {'B0': m['FIX:B0']['maps'].mean(0), 'C2': m['FIX:C2_s13001']['maps'].mean(0)}
    SC.deactivate()
    ref, cls0, _ = R.opt_readout(sc.pl, sc.lights[0], 'V0', res, est, 4, 16, 99)
    SC.activate(sc)
    Es = {a: {'fix': CA.irradiance({'maps': v[None]})} for a, v in est.items()}
    new, cls1, _ = CA.opt_readout_ml(sc.pl, 'V0', res, Es, 4, 16, 99)
    out = {}
    for a in est:
        r = ref[a].sum(1)                      # [2, res, res, 3] (families summed)
        n_ = np.moveaxis(new[a]['fix'], 2, 0)
        out[a] = {'max_rel': float(np.abs(r - n_).max() / max(np.abs(r).max(), 1e-30))}
    out['clsmap_equal'] = bool(np.array_equal(cls0, cls1))
    out['pass'] = out['clsmap_equal'] and all(v['max_rel'] <= 1e-9 for k, v in out.items() if isinstance(v, dict))
    return out


def t_texture(n=4096):
    """rho_at vs Mitsuba's own BSDF albedo at ray hits on the back wall (chk / cchk)."""
    out = {}
    for room, key in (('chk', 'B_SPH'), ('cchk', 'C3_CCHK')):
        sc = CAT[key]; SC.activate(sc)
        scn = mi.load_dict(TD.scene_dict(sc.cfg(), None, 16, 1, 0, None))
        rng = np.random.default_rng(5)
        x = rng.uniform(-1.49, 1.49, n); y = rng.uniform(0.01, 1.99, n)
        o = np.stack([x, y, np.full(n, 1.0)], -1); d = np.tile([0, 0, -1.0], (n, 1))
        ray = mi.Ray3f(mi.Point3f(*[mi.Float(o[:, i].astype(np.float32)) for i in range(3)]), mi.Vector3f(*[mi.Float(d[:, i].astype(np.float32)) for i in range(3)]))
        si = scn.ray_intersect(ray)
        rho_m = si.bsdf().eval_diffuse_reflectance(si)
        rm = np.stack([np.array(rho_m[c]) for c in range(3)], -1)
        p = np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], -1)
        onwall = np.abs(p[:, 2] + 1.5) < 1e-4
        # exclude points within 1 mm of a tile edge (float32 hit position)
        u = x + 1.5; v = y
        edge = (np.abs(u / SC.TILE - np.round(u / SC.TILE)) * SC.TILE < 1e-3) | (np.abs(v / SC.TILE - np.round(v / SC.TILE)) * SC.TILE < 1e-3)
        sel = onwall & ~edge
        rt = SC.rho_at(torch.ones(n, dtype=torch.long, device=DEV), O.t3(u), O.t3(v)).cpu().numpy()
        err = np.abs(rt - rm)[sel].max()
        out[room] = {'n': int(sel.sum()), 'max_abs': float(err), 'pass': bool(err < 1e-5)}
    return out


def t_multilight():
    """Multi-light wrappers: (a) one light -> identical to the originals; (b) the other sphere blocks flights / light segments."""
    sc = CAT['A_SPH']; SC.activate(sc)
    g = torch.Generator(device=DEV); g.manual_seed(3)
    n = 1 << 16
    o = torch.rand((n, 3), generator=g, dtype=DT, device=DEV) * O.t3([2.6, 1.6, 2.6]) + O.t3([-1.3, 0.2, -1.3])
    d = O.normalize(torch.randn((n, 3), generator=g, dtype=DT, device=DEV))
    a = SC._ORIG['room_hit'](o, d, O.t3(sc.lights[0]['pos'])); b = G.room_hit(o, d, O.t3(sc.lights[0]['pos']))
    same = all(torch.equal(x, y) for x, y in zip(a, b))
    sc2 = CAT['E3_MIX']; SC.activate(sc2)
    f2 = G.room_hit(o, d, O.t3(sc2.lights[0]['pos']))[0]
    t2 = SC.sphere_t(o, d, O.t3(sc2.lights[1]['pos']))
    tw = SC._ORIG['room_hit'](o, d, None)[3]
    blocked = (t2 < tw)
    ok_block = bool((f2[blocked] == -1).all())
    return {'single_light_identical': same, 'second_sphere_blocks': ok_block, 'n_blocked': int(blocked.sum()), 'pass': same and ok_block}


def t_qd(res=48, spp=256):
    """qd_camera total == Mitsuba reference (path / volpath) within noise; tagged buckets sum to the total."""
    out = {}
    for k in ('B_SPH', 'C2_TSPH', 'B_RSPH'):
        sc = CAT[k]; SC.activate(sc)
        ctx = TD.Ctx(sc.cfg(), 'V0', res)
        q = [W.qd_camera(ctx, spp, 4100 + h, sigma=sc.pl.dom.sigma_a.tolist()) for h in range(2)]
        m = [TD.reference(sc.cfg(), 'V0', res, spp, 4200 + h, sc.integrator(), chunk=256) for h in range(2)]
        qt = (q[0][..., 0, :] + q[1][..., 0, :]) / 2; mt = (m[0] + m[1]) / 2
        noise = (np.abs(q[0][..., 0, :] - q[1][..., 0, :]).sum() + np.abs(m[0] - m[1]).sum()) / 2
        out[k] = {'sum_ratio_qd_over_mitsuba': float(qt.sum() / mt.sum()), 'relL1': float(np.abs(qt - mt).sum() / mt.sum()),
                  'noise_relL1': float(noise / 2 / mt.sum()), 'bucket_closure': float(np.abs(q[0][..., 1:, :].sum(2) - q[0][..., 0, :]).max()),
                  'unclassified_share': float(q[0][..., 7, :].sum() / q[0][..., 0, :].sum())}
        o = out[k]       # pass: total within 0.5 % of Mitsuba, buckets close the total, nothing unclassified
        o['pass'] = bool(abs(o['sum_ratio_qd_over_mitsuba'] - 1) <= 0.005 and o['bucket_closure'] <= 1e-4 and o['unclassified_share'] <= 1e-6)
    out['pass'] = all(out[k]['pass'] for k in ('B_SPH', 'C2_TSPH', 'B_RSPH'))
    return out


TESTS = {'nsplit': t_nsplit, 'opt_regression': t_opt_regression, 'texture': t_texture, 'multilight': t_multilight, 'qd': t_qd}

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else None
    sel = sys.argv[2].split(',') if len(sys.argv) > 2 else list(TESTS)
    res = {}
    for k in sel:
        t0 = time.time()
        res[k] = TESTS[k]()
        res[k]['seconds'] = time.time() - t0
        print(k, json.dumps(res[k], default=str)[:600], flush=True)
    if path:
        SC.CM.jd(res, path)
