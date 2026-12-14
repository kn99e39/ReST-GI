"""WL132 work package xri_132, legacy-stack part: D01 first-hit reconstruction guides and the D01 state bundle (plan section 8.2).

Stack: legacy profile (external/8dna26/.venv-cu128: Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, torch 2.8); D01_LOOP_RECORD=0 on the local
RTX 5080 (set by d01_132 before tracer_d01 is imported). Imported unchanged: d01_132 (D01Backend, Ctx132, configurations, tagged
reference), tracer_d01, common_d01; xri_132 is imported for its bundle format only (stdlib + numpy section; the reconstruction stack is
never imported here).

Guide lanes (the native 4 x 4 sub-pixel-centre lattice statements of rtlr3_r117.guide_lanes / stageB_lr3_r116.guide_pass_x, re-stated for
the D01 scene on Dr.Jit 0.4.6; no random numbers):
  ok, t, n0..n2 (camera-facing normal), a0..a2 (bsdf.eval_diffuse_reflectance) and keys at the FIRST camera hit, whatever it is.
  Transparent first hits (plan 8.2): the first-hit guides describe the dielectric surface (its depth, its camera-facing normal, its
  diffuse reflectance = 0 for a dielectric, its shape key), never the refracted / reflected content seen through it. No optical guide is
  invented. Diagnostic lanes (not consumed by the reconstructors): dom (first hit on the optical domain), emh (first hit on an emitter),
  carrier (first hit on a front-facing carrier patch).
  keys = index of the hit shape in scene.shapes() (-1 = miss). The native LR3 keys are Mitsuba registry ids; SCF-9 depends on keys only
  through equality (bijective relabelling invariance, WL118A R11), so this labelling is equivalent.
  edir (BSDF-free direct irradiance, KLIGHT = 4 low-discrepancy emitter samples per lane, stageB_lr3_r116.KLIGHT and the guide_lanes
  sample pattern): native rule of rtlr3_r117.guide_lanes, okp = ok & a patch exists (D01 patch = room rectangle cell, tracer_d01.locate,
  0 <= pid < NC), with the normal flipped toward the camera (the native front flip) for back-facing patch hits; emitter first hits are
  not excluded (they get edir where they carry a patch, as in the native rule; D01's light is not a patch). The earlier draft's
  front-only rule (dot(n, -w) > 1e-6, emitter hits excluded) remains as carrier_rule='front_only'; the selftest counts the lanes on
  which the two rules differ. Shadow rays are Mitsuba visibility tests, so the optical domain OCCLUDES them (ownership rule plan 7.3; a
  changed contract w.r.t. opaque scenes, reported). At dielectric first hits edir has weight 0 by default (the domain is not a carrier
  patch; an interpretation of plan 8.2 that needs an owner decision); edir_at_domain='surface' evaluates it at the dielectric surface
  instead (option, recorded in the bundle; not used by the selftest bundle).
  R1' lanes are not produced here (no D01 transport state in this process); a bundle without R1' lanes supports U / G only.

Tracer-only frame (bundle format test; IFACE132 record): d01_132.D01Backend.reference_tagged (tracer_d01 Q estimator with R0 event tags)
mapped by R0 event class: EMIT = tag EMIT, E1 / E2 = all event-1 / event-2 classes (opaque and domain-touching families), HIGH_ref = all
event >= 3 classes. frame_xri = [E1, E2, HIGH_ref]; EMIT excluded (added after reconstruction). It is a PHYSICAL reference frame, not the
integrated D01 frame (optical_132.py, written in parallel, uses the same bundle writer: xri_132.write_bundle(stem, frame, lanes, keys, meta)).

  python d01_guides132.py --selftest     -> results/int132/dev/d01_guides132/ (bundle) + results/int132/dev/d01_guides132_selftest.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('D01_LOOP_RECORD', '0')
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import d01_132 as D  # noqa: E402  (legacy stack: tracer_d01 / Mitsuba 3.5.1)
import xri_132 as X  # noqa: E402  (bundle format only)
import core132 as CORE  # noqa: E402

TD, C = D.TD, D.C
mi, dr = D.mi, D.dr
F, U, I32, B_ = D.F, D.U, D.I32, D.B_
KLIGHT = 4                       # stageB_lr3_r116.KLIGHT (copied; the native edir sample count)
NSUB = 4
OUT = REPO / 'results' / 'int132' / 'dev'
SOURCES = {'d01_guides132': HERE / 'd01_guides132.py', 'xri_132': HERE / 'xri_132.py', 'd01_132': HERE / 'd01_132.py',
           'core132': HERE / 'core132.py', 'tracer_d01': REPO / 'experiments' / 'ecro_d01' / 'tracer_d01.py',
           'rtlr3_r117 (statements re-stated)': REPO / 'experiments' / 'ecro_rep117' / 'rtlr3_r117.py'}


def camera_record(cam, res):
    c = C.CAMERAS[cam]
    return {'name': cam, 'origin': [float(v) for v in c['o']], 'target': [float(v) for v in c['t']], 'up': [0.0, 1.0, 0.0],
            'fov_deg': float(c['fov']), 'fov_axis': 'x', 'res': [int(res), int(res)]}


def guide_lanes_d01(ctx, res, nsub=NSUB, edir=True, edir_at_domain='none', carrier_rule='native'):
    """-> (lanes {name: (m, H, W) float32}, keys (m, H, W) int32) on ctx's scene sensor (square res)."""
    assert edir_at_domain in ('none', 'surface') and carrier_rule in ('native', 'front_only')
    scene, sens = ctx.scene, ctx.sensor
    W = H = int(res)
    n = W * H
    m = nsub * nsub
    lane = dr.arange(U, n * m)
    pix = lane % n
    sub = lane // n
    jx = (F(sub % nsub) + 0.5) / nsub
    jy = (F(sub // nsub) + 0.5) / nsub
    pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    ray = mi.Ray3f(ray)
    si = scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    key = I32(-1)
    for i, s in enumerate(scene.shapes()):
        key = dr.select(ok & dr.eq(si.shape, mi.ShapePtr(s)), I32(i), key)
    d = ray.d
    nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
    lanes = {'ok': dr.select(ok, F(1.), F(0.)), 't': dr.select(ok, si.t, 0.)}
    for q, comp in enumerate((nn.x, nn.y, nn.z)):
        lanes[f'n{q}'] = dr.select(ok, comp, 0.)
    a = si.bsdf().eval_diffuse_reflectance(si, ok)
    for c, comp in enumerate((a.x, a.y, a.z)):
        lanes[f'a{c}'] = dr.select(ok, comp, 0.)
    dom = ctx.on_domain(si, ok)
    emh = ok & dr.neq(si.emitter(scene, ok), None)
    pid, _, _ = ctx.locate(si, -d)
    ri = ctx.rect_index(si)
    front = dr.dot(si.n, -d) > 1e-6                          # tracer_d01 front rule (state_rays)
    patch = ok & (ri >= 0) & (pid >= 0) & (pid < D.NC)       # native okp: a carrier patch exists at the first hit
    carrier_front = patch & front & ~emh                     # earlier draft rule (diagnostic / option)
    carrier = patch if carrier_rule == 'native' else carrier_front
    lanes['dom'] = dr.select(dom, F(1.), F(0.))
    lanes['emh'] = dr.select(emh, F(1.), F(0.))
    lanes['carrier'] = dr.select(carrier, F(1.), F(0.))
    lanes['carrier_front_only'] = dr.select(carrier_front, F(1.), F(0.))
    if edir:
        okp = carrier | (dom if edir_at_domain == 'surface' else B_(False))
        si.n = nn                                            # native front flip: normal toward the camera (patch and dielectric hits)
        Ev = [F(0.), F(0.), F(0.)]
        for j in range(KLIGHT):
            vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
            u = mi.Point2f((F(sub) + (j + 0.5) / KLIGHT) / m, vv - dr.floor(vv))
            ds, ew = scene.sample_emitter_direction(si, u, True, okp)
            cosv = dr.maximum(dr.dot(si.n, ds.d), 0.)
            on = okp & (ds.pdf > 0)
            for c, ch in enumerate((ew.x, ew.y, ew.z)):
                Ev[c] = Ev[c] + dr.select(on, ch * cosv, 0.) * (1.0 / KLIGHT)
        lanes['ew'] = dr.select(okp, F(1.), F(0.))
        for c in range(3):
            lanes[f'e{c}'] = Ev[c]
    names = sorted(lanes)
    vals = [lanes[k] for k in names]
    dr.eval(vals, key)
    dr.sync_thread()
    out = {k: np.asarray(v, np.float32).reshape(m, H, W) for k, v in zip(names, vals)}
    return out, np.asarray(key, np.int32).reshape(m, H, W)


def tracer_frame(be, spp, seed, res=None):
    """IFACE132 frame record from the tagged physical reference (R0 event classes). -> (frame, closure stats)."""
    ref, info = be.reference_tagged(spp, seed, res=res)
    names = D.TAG_NAMES
    idx = lambda pre: [i for i, n in enumerate(names[:D.CHAIN0]) if n.startswith(pre)]
    comp = {'EMIT': ref[:, :, names.index('EMIT')], 'E1': ref[:, :, idx('E1_')].sum(2), 'E2': ref[:, :, idx('E2_')].sum(2),
            'HIGH_ref': ref[:, :, idx('HIGH_')].sum(2)}
    tot = ref[:, :, names.index('TOTAL')]
    s = sum(comp.values())
    closure = {'rel_l1_TOTAL_vs_EMIT_E1_E2_HIGH': float(np.abs(tot - s).sum() / max(np.abs(tot).sum(), 1e-300)),
               'class_tags_E1': [names[i] for i in idx('E1_')], 'n_class_tags': len(idx('E1_')) * 3 + 1}
    comp = {k: v.astype(np.float32) for k, v in comp.items()}
    fx = np.concatenate([comp['E1'].transpose(2, 0, 1), comp['E2'].transpose(2, 0, 1), comp['HIGH_ref'].transpose(2, 0, 1)]).astype(np.float32)
    prov = [CORE.Prov(producer='d01_132.D01Backend.reference_tagged (tracer_d01 Q estimator, R0 event tags)', representation='physical',
                      revisions=be.revision(), note=f"tracer-only physical frame for the bundle format test; spp {spp}, seed {seed}").to_json()]
    events = {'EMIT': 0, 'E1': 1, 'E2': 2, 'HIGH_ref': '>=3'}
    frame = {'components': comp, 'events': events, 'frame_xri': fx, 'provenance': prov, 'xri_mapping': X.xri_mapping_from_events(events, comp),
             'note': 'physical tagged reference mapped by R0 event class (all families incl. domain-touching); EMIT excluded from frame_xri'}
    return frame, {**closure, **info}


def write_d01_bundle(stem, be, frame, lanes, keys, spp, seed, label, edir_at_domain='none', extra=None):
    rv = be.revision()
    res = int(frame['frame_xri'].shape[-1])
    meta = {'label': label, 'scene': 'D01', 'fixture': be.cfg['name'], 'fx': be.cfg['fx'], 'camera': camera_record(be.cam, res),
            'spp': int(spp), 'sd': int(seed) * X.LAUNCH_MUL, 'seed': int(seed), 'res': [res, res], 'nsub': NSUB,
            'revision': {'geometry': rv['geometry'], 'source': rv['source'], 'transport': (extra or {}).get('transport', 'physical tagged reference (no learned transport)'),
                         'h2_state': (extra or {}).get('h2_state', 'none'), 'optical': f"{be.cfg['fx']}:{rv['domain']}", 'camera': rv['camera'],
                         'resolution': [res, res]},
            'mapping': {'frame_xri': '[E1, E2, HIGH] by R0 event class; optical LOW events -> LOW slots, optical HIGH events -> HIGH; EMIT excluded',
                        'EMIT': 'added after reconstruction, never reconstructed'},
            'guide_conventions': {'keys': 'index in scene.shapes() (-1 miss); bijective relabel of the native registry-id keys',
                                  'transparent_first_hits': 'guides describe the dielectric surface (depth, camera-facing normal, diffuse reflectance 0, key)',
                                  'edir': ('native okp rule (a carrier patch exists at the first hit; normal flipped toward the camera; '
                                           'emitter first hits not excluded); shadow rays occluded by the optical domain (plan 7.3)'),
                                  'edir_carrier_rule': 'native',
                                  'edir_at_domain': edir_at_domain, 'R1': "absent (no D01 transport state in this producer): T unsupported",
                                  'lattice': '4 x 4 sub-pixel centres, sens.sample_ray (rtlr3_r117.guide_lanes statements)'},
            'producer': {'script': 'experiments/ecro_int132/d01_guides132.py', 'stack': D.stack_info(),
                         'code_sha256': {k: CORE.sha256_file(p) for k, p in SOURCES.items() if p.exists()}},
            'checkpoint_binding': 'none: D01 has no scene-bound reconstruction checkpoint; any U/G/T use is an out-of-scene diagnostic (cross_binding)'}
    meta.update(extra or {})
    return X.write_bundle(stem, frame, lanes, keys, meta)


def selftest(out_json, fx='SPH', res=64, spp=8, seed=1320851):
    t_all = time.perf_counter()
    r = {'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'stack': D.stack_info(), 'fx': fx, 'res': res, 'checks': {}}
    CK = r['checks']
    cfg = D.fixture_config(fx)
    be = D.D01Backend(cfg, cam='V0', res=res)
    t0 = time.perf_counter()
    lanes, keys = guide_lanes_d01(be.ctx, res)
    r['guide_seconds'] = time.perf_counter() - t0
    shapes = [s.id() for s in be.ctx.scene.shapes()]
    obj_key = shapes.index('object')
    dom = lanes['dom'] > 0
    car = lanes['carrier'] > 0
    ok = lanes['ok'] > 0
    nrm = np.stack([lanes['n0'], lanes['n1'], lanes['n2']], -1)
    g = {'lanes_total': int(ok.size), 'valid_frac': float(ok.mean()), 'domain_first_hits': int(dom.sum()), 'carrier_first_hits': int(car.sum()),
         'emitter_first_hits': int((lanes['emh'] > 0).sum()), 'shapes': shapes,
         'domain_keys_are_object': bool(np.all(keys[dom] == obj_key)), 'domain_alb_zero': bool(np.all(np.stack([lanes['a0'], lanes['a1'], lanes['a2']])[:, dom] == 0)),
         'domain_ew_zero_default_rule': bool(np.all(lanes['ew'][dom] == 0)), 'carrier_ew_one': bool(np.all(lanes['ew'][car] == 1)),
         'unit_normals_on_hits': float(np.abs(np.linalg.norm(nrm[ok], axis=-1) - 1).max()),
         'miss_keys_minus1': bool(np.all(keys[~ok] == -1))}
    r['guides'] = g
    CK['G_domain_first_hits_describe_surface'] = bool(g['domain_first_hits'] > 0 and g['domain_keys_are_object'] and g['domain_alb_zero']
                                                      and g['domain_ew_zero_default_rule'])
    CK['G_carrier_edir_weight'] = g['carrier_ew_one'] and g['carrier_first_hits'] > 0
    CK['G_normals_unit_keys_miss'] = bool(g['unit_normals_on_hits'] < 1e-5 and g['miss_keys_minus1'])
    # native okp rule vs the earlier front-only rule (lane sets and edir values)
    lf, _ = guide_lanes_d01(be.ctx, res, carrier_rule='front_only')
    cf = lf['carrier'] > 0
    r['carrier_rule'] = {'rule': 'native okp (patch exists; normal flipped toward the camera; emitter hits not excluded)',
                         'native_carrier_lanes': int(car.sum()), 'front_only_carrier_lanes': int(cf.sum()),
                         'lanes_native_not_front_only': int((car & ~cf).sum()), 'lanes_front_only_not_native': int((cf & ~car).sum()),
                         'edir_identical_on_common_lanes': bool(all(np.array_equal(lf[k][car & cf], lanes[k][car & cf]) for k in ('ew', 'e0', 'e1', 'e2')))}
    CK['G_native_okp_rule_consistent'] = bool(r['carrier_rule']['lanes_front_only_not_native'] == 0 and r['carrier_rule']['edir_identical_on_common_lanes'])
    # edir domain occlusion: same configuration without the object; on lanes whose first hit is the same carrier point (same depth),
    # edir with the domain must be <= edir without it (identical emitter samples; only visibility differs), with some strict decreases
    be0 = D.D01Backend(D.fixture_config('NONE'), cam='V0', res=res)
    l0, k0 = guide_lanes_d01(be0.ctx, res)
    same = car & (l0['carrier'] > 0) & (np.abs(lanes['t'] - l0['t']) <= 1e-6)
    e1 = np.stack([lanes[f'e{c}'] for c in range(3)])[:, same]
    e0 = np.stack([l0[f'e{c}'] for c in range(3)])[:, same]
    occl = {'same_first_hit_lanes': int(same.sum()), 'max_increase_with_domain': float((e1 - e0).max()),
            'lanes_strictly_darker_with_domain': int(((e1.sum(0) < e0.sum(0) - 1e-7)).sum()),
            'lanes_brighter_with_domain_gt_1e-6': int(((e1.sum(0) > e0.sum(0) + 1e-6)).sum()),
            'edir_sum_ratio_with_over_without': float(e1.sum() / max(e0.sum(), 1e-300))}
    r['edir_domain_occlusion'] = occl
    CK['G_edir_domain_occludes'] = bool(occl['lanes_strictly_darker_with_domain'] > 0 and occl['lanes_brighter_with_domain_gt_1e-6'] == 0)
    # option 'surface' (recorded only): edir at dielectric first hits
    ls, _ = guide_lanes_d01(be.ctx, res, edir_at_domain='surface')
    r['edir_at_domain_surface_option'] = {'domain_ew_one': bool(np.all(ls['ew'][dom] == 1)),
                                          'carrier_lanes_identical_to_default': bool(all(np.array_equal(ls[k][car], lanes[k][car]) for k in ('ew', 'e0', 'e1', 'e2')))}
    CK['G_surface_option_consistent'] = bool(r['edir_at_domain_surface_option']['domain_ew_one'] and r['edir_at_domain_surface_option']['carrier_lanes_identical_to_default'])
    # tracer-only frame + bundle
    t0 = time.perf_counter()
    frame, clo = tracer_frame(be, spp, seed)
    r['frame'] = {'seconds': time.perf_counter() - t0, 'closure': clo, 'means': {k: float(v.mean()) for k, v in frame['components'].items()}}
    CK['F_tag_closure'] = clo['rel_l1_TOTAL_vs_EMIT_E1_E2_HIGH'] < 1e-6
    r['frame']['iface_check'] = X.iface_frame_check(frame)
    CK['F_iface_frame_xri_slots'] = bool(r['frame']['iface_check']['ok'])
    # the shared slot mapping (xri_132.xri_mapping_from_events) vs the parallel producer's optical_132.xri_mapping on optical event sets
    ev_test = {'EMIT': 0, 'E1': 1, 'E2': 2, 'OPT1_FIX_R': 2, 'OPT1_BOUNCE_T': 2, 'CAM_T2p_emit': 1, 'HIGH_single': 3, 'OPT1_FIX_TT': 3,
               'HIGH_tail': '>=4', 'CAM_x_opt': '>=3', 'E5': 5}
    try:
        import optical_132 as O
        om = {k: (None if v is None else ['E1', 'E2', 'HIGH'][v]) for k, v in O.xri_mapping(ev_test).items()}
        r['xri_mapping_vs_optical_132'] = {'events': ev_test, 'optical_132': om, 'xri_132': X.xri_mapping_from_events(ev_test),
                                           'equal': om == X.xri_mapping_from_events(ev_test)}
        CK['F_xri_mapping_eq_optical_132'] = bool(r['xri_mapping_vs_optical_132']['equal'])
    except Exception as e:                                   # noqa: BLE001  (parallel package; recorded, not silently passed)
        r['xri_mapping_vs_optical_132'] = {'error': repr(e)}
        CK['F_xri_mapping_eq_optical_132'] = False
    bdir = OUT / 'd01_guides132'
    stem = bdir / f'd01_{fx}_V0'
    for suf in ('.json', '.npz'):                       # this work package's own dev bundle: replaced on every selftest run
        p = stem.with_suffix(suf)
        if p.exists():
            p.unlink()
    pj = write_d01_bundle(stem, be, frame, lanes, keys, spp, seed, label='D01 tracer-only physical frame + first-hit guides (out-of-scene reconstruction diagnostic; bundle format test)')
    bd = X.read_bundle(pj)
    rt_ok = (np.array_equal(bd['frame']['frame_xri'], frame['frame_xri']) and all(np.array_equal(bd['lanes'][k], lanes[k]) for k in lanes)
             and np.array_equal(bd['keys'], keys) and all(np.array_equal(bd['frame']['components'][k], frame['components'][k]) for k in frame['components']))
    r['bundle'] = {'json': str(pj), 'npz_sha256': bd['record']['npz']['sha256'], 'record_sha256': bd['record']['record_sha256'],
                   'bytes': bd['record']['npz']['bytes'], 'round_trip_bitwise_legacy_process': bool(rt_ok)}
    CK['B_bundle_round_trip_legacy'] = bool(rt_ok)
    r['seconds'] = time.perf_counter() - t_all
    r['all_checks_pass'] = all(bool(v) for v in CK.values())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(r, indent=1, default=X._jd), encoding='utf-8', newline='\n')
    return r


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--fx', default='SPH')
    ap.add_argument('--res', type=int, default=64)
    ap.add_argument('--spp', type=int, default=8)
    ap.add_argument('--out', default=str(OUT / 'd01_guides132_selftest.json'))
    a = ap.parse_args()
    code = 0
    if a.selftest:
        r = selftest(Path(a.out), a.fx, a.res, a.spp)
        print(json.dumps({'all_checks_pass': r['all_checks_pass'], 'checks': r['checks'], 'guides': r['guides'],
                          'edir_domain_occlusion': r['edir_domain_occlusion'], 'frame': r['frame'], 'bundle': r['bundle']}, indent=1, default=X._jd)[:5000])
        code = 0 if r['all_checks_pass'] else 1          # nonzero exit when any check fails (an exception exits nonzero by itself)
    sys.stdout.flush()
    os._exit(code)
