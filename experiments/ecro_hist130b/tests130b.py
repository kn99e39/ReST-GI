"""WL130B focused tests (before the primary evidence; nothing here reads a primary WL130B output).
  python tests130b.py   -> OUT/tests/tests.json (every test: pass flag + measured values)

T1 scene compatibility       WL130 sphere placement / light / room = the historical WL119A sphere configuration; lens adapter
                             constants = lens_b; IOR of the historical dielectric material = the WL130 domains' IOR
T2 lens domain batching      LensDomain.bounds / normal / enter / leave / inside = the unchanged optics128.Domain implementation on the
                             same constraints (random rays and points)
T3 lens geometry vs PLY      entry / exit hits of random rays aimed at the lens: analytic adapter vs the historical flat-shaded PLY in
                             Mitsuba (distance, normal angle; descriptive; the gate is SC4 in the analysis)
T4 lens ports                face areas (caps analytic, rim = the 384-gon facets), boundary samples on the boundary, area-uniform face
                             choice, exit-state addressing in range
T5 frozen checkpoints        C2 SMOOTH seed 13001 / 13002 sha256 = the WL130 stageT record; LearnK weights on a lens interface equal
                             those on a sphere interface for the same (cos_i, side) (the response is geometry-independent)
T6 lens chain closure        camopt130a.smooth_chain with PhysK on the lens: R + T exits + truncated = 1 per camera lane (no absorption)
T7 historical metric         the WL130B loader + analyzeD_b on the preserved WL123A Stage B npz reproduces the recorded stageB.json
                             values (S_ZC floor_caustic high base / uni, L_VTLL through_focal high base / uni; all workloads pooled)
"""
import json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common130b as CM  # noqa: E402


def t1():
    import geom130b as GM
    sys.path.insert(0, str(HERE.parent / 'ecro_d01b'))
    import common_b as CB
    C, O, S = GM.C, GM.O, GM.S
    sys.path.insert(0, str(HERE.parent / 'ecro_si123'))
    import jobs123 as J
    out = {}
    cfg = J.wl_cfg(CM.ROOT, 'S128')
    sc = GM.scene_for('S128', cfg)
    d = sc.pl.dom
    out['sphere_centre'] = sc.pl.rigid.t.tolist(); out['hist_centre'] = cfg['object']['c']
    out['sphere_radius'] = float(d.cons[0][2]); out['hist_radius'] = float(C.R_SPH)
    out['ior_wl130'] = d.ior; out['ior_hist'] = float(CB.material('diel').get('int_ior', float('nan')))
    out['light'] = sc.lights[0]; out['hist_light'] = cfg['lights'][0]
    out['r_light'] = [float(S.R_LIGHT), float(C.R_LIGHT)]
    lcfg = J.wl_cfg(CM.ROOT, 'L132'); ls = GM.scene_for('L132', lcfg)
    out['lens_centre'] = ls.pl.rigid.t.tolist(); out['lens_hist_centre'] = lcfg['object']['c']
    out['lens_ior'] = ls.pl.dom.ior
    ok = (np.allclose(out['sphere_centre'], out['hist_centre']) and out['sphere_radius'] == out['hist_radius']
          and abs(out['ior_wl130'] - out['ior_hist']) < 1e-12 and np.allclose(out['light']['pos'], out['hist_light']['pos'])
          and np.allclose(out['light']['L'], out['hist_light']['L']) and out['r_light'][0] == out['r_light'][1]
          and np.allclose(out['lens_centre'], out['lens_hist_centre']) and ls.pl.dom.ior == out['ior_hist'])
    out['pass'] = bool(ok)
    return out


def t2():
    import torch
    import geom130b as GM
    O = GM.O
    dom = GM.LensDomain(); dom.CH = 4096          # exercise the chunked enter / leave / inside paths (n = 16 chunks)
    g = torch.Generator(device=O.DEV); g.manual_seed(CM.seed_of('test', 't2'))
    n = 1 << 16
    o = (torch.rand((n, 3), generator=g, dtype=O.DT, device=O.DEV) - 0.5) * 0.8
    d = O.normalize(torch.randn((n, 3), generator=g, dtype=O.DT, device=O.DEV))
    lo, hi = dom.bounds(o, d); lo0, hi0 = O.Domain.bounds(dom, o, d)
    same = lambda a, b: bool(((a == b) | (torch.isnan(a) & torch.isnan(b)) | ((a - b).abs() <= 1e-12 * a.abs().clamp(min=1))).all())
    h, t, f = dom.enter(o, d); h0, t0, f0 = O.Domain.enter(dom, o, d)
    p = (torch.rand((n, 3), generator=g, dtype=O.DT, device=O.DEV) - 0.5) * 0.5
    ff = torch.randint(0, len(dom.cons), (n,), generator=g, device=O.DEV)
    # bounds: the batched rim product d @ A.T rounds differently from the per-plane dot; t = (b - n.o) / (n.d) amplifies it by 1 / |n.d|
    # on grazing rays (measured max rel 2.9e-10 in development), so the table is compared at rel 1e-9; hits / exits must be identical.
    same9 = lambda a, b: bool(((a == b) | (torch.isnan(a) & torch.isnan(b)) | ((a - b).abs() <= 1e-9 * a.abs().clamp(min=1))).all())
    out = {'bounds_equal': same9(lo, lo0) and same9(hi, hi0), 'enter_equal': bool((h == h0).all() and (f[h] == f0[h]).all() and same(t[h], t0[h])),
           'normal_equal': bool(torch.allclose(dom.normal(p, ff), O.Domain.normal(dom, p, ff), atol=1e-14)),
           'inside_equal': bool((dom.inside(p) == O.Domain.inside(dom, p)).all()), 'n_entering': int(h.sum())}
    inside = h & torch.isfinite(t)
    pe = o[inside] + t[inside, None] * d[inside]
    tl, fl = dom.leave(pe, d[inside]); tl0, fl0 = O.Domain.leave(dom, pe, d[inside])
    out['leave_equal'] = bool(same(tl, tl0) and (fl == fl0).all())
    out['pass'] = all(v for k, v in out.items() if k.endswith('_equal'))
    return out


def t3():
    import torch
    import geom130b as GM
    import mitsuba as mi
    import drjit as dr
    O, LB = GM.O, GM.LB
    ply = LB.ensure_ply(str(CM.ROOT / 'lens_cache'), LB.LENS_C)
    scene = mi.load_dict({'type': 'scene', 'lens': {'type': 'ply', 'filename': str(ply)}})
    pl = GM.LensPlacement()
    rng = np.random.default_rng(CM.seed_of('test', 't3'))
    n = 1 << 18
    c = np.asarray(LB.LENS_C)
    tgt = c + np.stack([rng.uniform(-0.19, 0.19, n), rng.uniform(-0.05, 0.05, n), rng.uniform(-0.19, 0.19, n)], 1)
    dirs = rng.normal(size=(n, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    org = tgt - 1.0 * dirs
    ray = mi.Ray3f(mi.Point3f(*[mi.Float(org[:, k].astype(np.float32)) for k in range(3)]),
                   mi.Vector3f(*[mi.Float(dirs[:, k].astype(np.float32)) for k in range(3)]))
    si = scene.ray_intersect(ray)
    dr.eval(si.t, si.n)
    tm = np.asarray(si.t, np.float64); nm = np.stack([np.asarray(si.n.x), np.asarray(si.n.y), np.asarray(si.n.z)], 1)
    vm = np.asarray(si.is_valid(), bool)
    ot = torch.as_tensor(org, dtype=O.DT, device=O.DEV); dt = torch.as_tensor(dirs, dtype=O.DT, device=O.DEV)
    hit, t, f = pl.dom.enter(pl.rigid.to_local_p(ot), pl.rigid.to_local_d(dt))
    nt = pl.dom.normal(pl.rigid.to_local_p(ot) + t[:, None] * pl.rigid.to_local_d(dt), f).cpu().numpy()
    ht = hit.cpu().numpy(); tt = t.cpu().numpy(); fv = f.cpu().numpy()
    both = ht & vm
    dd = np.abs(tt[both] - tm[both]); ang = np.degrees(np.arccos(np.clip((nt[both] * nm[both]).sum(1), -1, 1)))
    cap = fv[both] < 2
    out = {'n': n, 'hit_agree_frac': float((ht == vm).mean()), 'dist_p50_um': 1e6 * float(np.median(dd)),
           'dist_p99_um': 1e6 * float(np.percentile(dd, 99)), 'dist_max_um': 1e6 * float(dd.max()),
           'normal_deg_p50_cap': float(np.median(ang[cap])), 'normal_deg_max_cap': float(ang[cap].max()),
           'normal_deg_max_rim': float(ang[~cap].max()) if (~cap).any() else None}
    out['pass'] = bool(out['hit_agree_frac'] > 0.999 and out['normal_deg_max_cap'] <= 0.6)
    return out


def t4():
    import torch
    import geom130b as GM
    O, LB = GM.O, GM.LB
    pl = GM.LensPlacement(); po = pl.ports
    rim_area = sum(po.face_area[2:])
    out = {'cap_area': po.face_area[0], 'cap_area_lens_b': LB.CAP_AREA, 'rim_area': rim_area,
           'rim_area_polygon': GM.NSEG * 2 * LB.R_AP * math.sin(math.pi / GM.NSEG) * LB.EDGE, 'NP': po.NP}
    g = torch.Generator(device=O.DEV); g.manual_seed(CM.seed_of('test', 't4'))
    n = 1 << 20
    Pt, f = po.sample_boundary(n, g)
    on = pl.dom.inside(Pt, tol=1e-5)
    frac = [float((f == 0).double().mean()), float((f == 1).double().mean()), float((f >= 2).double().mean())]
    afr = np.array([po.face_area[0], po.face_area[1], rim_area]) / po.area
    pid, up, vp = po.locate(Pt, f)
    t_, b_, nn = po.frame(Pt, f, pid)
    out.update({'inside_frac_tol1e-5': float(on.double().mean()), 'face_frac': frac, 'area_frac': afr.tolist(),
                'pid_range_ok': bool(int(pid.min()) >= 0 and int(pid.max()) < po.NP),
                'frame_orthonormal_err': float(max((O.dot(t_, nn)).abs().max(), (O.dot(b_, nn)).abs().max(), (O.dot(t_, b_)).abs().max()))})
    se = np.sqrt(afr * (1 - afr) / n)
    out['pass'] = bool(abs(out['rim_area'] - out['rim_area_polygon']) < 1e-12 and out['inside_frac_tol1e-5'] > 0.999
                       and np.all(np.abs(np.array(frac) - afr) <= 5 * se) and out['pid_range_ok'] and out['frame_orthonormal_err'] < 1e-10)
    return out


def t5():
    import torch
    import geom130b as GM
    import stage130 as ST
    import response130 as RS
    O = GM.O
    rec = json.loads((CM.REPO / 'results' / 'mch130' / 'stageT' / 'stageT.json').read_text())['materials']['SMOOTH']
    nets, hashes = ST.load_nets(GM.SC.CM.protocol(), False)
    out = {'sha256': {str(s): hashes[s]['sha256'] for s in hashes}, 'recorded': {s: rec[s]['checkpoint_sha256'] if isinstance(rec[s], dict) else None for s in rec}}
    out['hash_match'] = all(out['sha256'][s] == out['recorded'].get(s) for s in out['sha256'])
    g = torch.Generator(device=O.DEV); g.manual_seed(CM.seed_of('test', 't5'))
    n = 1 << 14
    d = O.normalize(torch.randn((n, 3), generator=g, dtype=O.DT, device=O.DEV))
    nrm = O.normalize(torch.randn((n, 3), generator=g, dtype=O.DT, device=O.DEV))
    d = torch.where((O.dot(d, nrm) > 0)[:, None], -d, d)
    lens = GM.LensDomain(); sph = GM.SC.domain('SPH')
    diff = 0.0
    for s, net in nets.items():
        for inside in (False, True):
            a = RS.LearnK(lens, net).interact(d if not inside else -d, nrm, inside, None)
            b = RS.LearnK(sph, net).interact(d if not inside else -d, nrm, inside, None)
            diff = max(diff, max(float((x - y).abs().max()) for x, y in zip(a, b) if torch.is_tensor(x) and x.dtype.is_floating_point))
    out['lens_vs_sphere_max_abs'] = diff
    out['pass'] = bool(out['hash_match'] and diff == 0.0)
    return out


def t6():
    import torch
    import geom130b as GM
    import camopt130a as CA
    import response130 as RS
    O = GM.O
    pl = GM.LensPlacement()
    g = torch.Generator(device=O.DEV); g.manual_seed(CM.seed_of('test', 't6'))
    n = 1 << 16
    tgt = torch.rand((n, 3), generator=g, dtype=O.DT, device=O.DEV) * torch.tensor([0.36, 0.08, 0.36], dtype=O.DT, device=O.DEV) - torch.tensor([0.18, 0.04, 0.18], dtype=O.DT, device=O.DEV)
    dl = O.normalize(torch.randn((n, 3), generator=g, dtype=O.DT, device=O.DEV))
    ol = tgt - dl
    hit, _, _ = pl.dom.enter(ol, dl)
    ol, dl = ol[hit], dl[hit]
    ex, tr, cl = CA.smooth_chain(pl, {'P': RS.PhysK(pl.dom)}, ol, dl)
    Pe, w, tag, sid, plen, thr = ex.cat()
    tot = torch.zeros((ol.shape[0], 3), dtype=O.DT, device=O.DEV); tot.index_add_(0, sid, thr['P'])
    out = {'lanes': int(ol.shape[0]), 'exit_sum_mean': float(tot.mean()), 'truncated_total': [float(x) for x in tr['P']],
           'closure_err_max': float((tot.sum(0) + tr['P'] - ol.shape[0]).abs().max() / ol.shape[0]),
           'per_lane_min': float(tot.min()), 'per_lane_max': float(tot.max())}
    out['pass'] = bool(out['closure_err_max'] < 1e-6 and out['per_lane_max'] <= 1 + 1e-9)
    return out


def t7():
    import analyze130b as AN
    rec = json.loads((CM.HIST_ROOT / 'B' / 'stageB.json').read_text())['rois']
    plan = json.loads((HERE.parent / 'ecro_oi123a' / 'protocol' / 'planA.json').read_text())
    out = {}
    for key, fam, view, scene in (('S_ZC:floor_caustic', 'S', 'ZC', 'sphere'), ('L_VTLL:through_focal', 'L', 'VTLL', 'lens')):
        wls = [w for w in plan['families'][fam] if view in plan['workloads'][w]]
        Vs = [AN.load_probe(w, CM.HIST_ROOT / 'B', 'prB', view) for w in wls]
        for arm in ('base', 'uni'):
            r = AN.hist_metric(Vs, scene, 'high', arm)
            out[f'{key}:{arm}'] = {'eps': r['eps'], 'recorded': rec[key]['high'][arm]['eps'], 'se': r['se'], 'recorded_se': rec[key]['high'][arm]['se']}
    out['max_abs_diff'] = max(abs(v['eps'] - v['recorded']) for v in out.values())
    out['pass'] = bool(out['max_abs_diff'] < 1e-9)
    return out


TESTS = {'T1_scene_compatibility': t1, 'T2_lens_domain_batching': t2, 'T3_lens_geometry_vs_ply': t3, 'T4_lens_ports': t4,
         'T5_frozen_checkpoints': t5, 'T6_lens_chain_closure': t6, 'T7_historical_metric': t7}


if __name__ == '__main__':
    CM.prepare_root()
    res = {}
    only = sys.argv[1:] or list(TESTS)
    for k in only:
        t0 = time.time()
        try:
            res[k] = TESTS[k]()
        except Exception as e:                       # a failing test is a recorded failure, not a crash of the others
            import traceback
            res[k] = {'pass': False, 'error': repr(e), 'trace': traceback.format_exc()[-2000:]}
        res[k]['seconds'] = time.time() - t0
        print(k, res[k]['pass'], {kk: v for kk, v in res[k].items() if kk not in ('trace',)}, flush=True)
    CM.jd({'env': CM.env(), 'tests': res, 'all_pass': all(r['pass'] for r in res.values())}, CM.OUT / 'tests' / 'tests.json')
