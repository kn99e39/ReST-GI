"""WL118L focused tests (run in the chain before any generation; the chain stops unless all pass).

  T1 arms        every arm XML differs from its source only where its change log says (shape set, every non-BSDF element,
                 sensors, integrator, emitters); the per-arm postconditions hold (no glossy left in B2, alpha >= 0.25 in B3,
                 diffuse albedo max >= 0.6 in B4, no dielectric in B6, only Floor / Walls changed in L1-L3) and the change content
                 holds (B1 floor diffuse with its own albedo; B6 removed exactly the dielectric shapes; L1 only the albedo set
                 to the BMW27 floor albedo; L2 roughplastic GGX 0.1 / 1.5 with the own albedo element; L3 parameters equal
                 the BMW27 floor BSDF's); every top-level non-shape element is unchanged
  T2 layout      every arm loads; the mesh102 patch layout of every arm equals its base (B6: the base minus the removed glass
                 shapes); N(B0) = 20,911 (WL118B) and N(L0) = 8,051 (WL102 / WL114)
  T3 fast loop   gen118b's fast118b symbolic deep loop equals the original pt114a Python loop on B0 and L0 (one rule light,
                 4 spp, all three outputs): relative L1 <= 1e-5
  T4 statistics  gamma* of a low-noise unbiased predictor is within 0.05 of 1; heavy-tailed halves give gamma* < 0.2; top_share
                 and bin_cv on hand-computed toys; strat118l's pooled gamma* equals scale_stats' on the same item (rel 1e-9)
  T5 classifier  the WL118C 12-item trajectories: BMW27 s10202 COLLAPSED, LR3 s10202 / s10203 / s10208 NOT_COLLAPSED
  T6 B7 lights   every B7 rule light is <= 1.5 m from a car vertex and passes gen114a.free_space; the sampler is deterministic
  T7 rules       every verdict branch of decide118l on synthetic inputs, including INCOMPLETE and the five factor families

    python tests118l.py <scenes_dir> <out.json>          (scenes_dir from arms118l make)
    python tests118l.py _orig <xml> <light_json> <spp> <seed> <out.npz>   (T3 helper: original loop in a fresh process)
"""
import json, os, subprocess, sys, time, traceback
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arms118l as A  # noqa: E402
import decide118l as D  # noqa: E402

RES = {}


def record(name, ok, **info):
    RES[name] = {'pass': bool(ok), **info}
    print(name, 'PASS' if ok else 'FAIL', json.dumps(info)[:600], flush=True)


def canon(e):
    return ET.tostring(e)


# ------------------------------------------------------------------ T1
def t1(scenes):
    man = json.loads((Path(scenes) / 'arms.json').read_text())
    srcs = {k: ET.parse(v['path']).getroot() for k, v in man['sources'].items()}
    bad = []
    for arm, ent in man['arms'].items():
        src = srcs[ent['scene']]
        dst = ET.parse(Path(scenes) / arm / 'scene.xml').getroot()
        changed = {c[0] for c in ent['changes']}
        removed = {c[0] for c in ent['changes'] if c[1] == 'removed'}
        s_sh = {s.get('id'): s for s in src.findall('shape')}
        d_sh = {s.get('id'): s for s in dst.findall('shape')}
        if set(d_sh) != set(s_sh) - removed:
            bad.append([arm, 'shape set'])
        if [canon(e) for e in src if e.tag != 'shape'] != [canon(e) for e in dst if e.tag != 'shape']:
            bad.append([arm, 'top-level non-shape elements'])
        for sid, d in d_sh.items():
            s = s_sh[sid]
            if sid not in changed:
                if canon(s) != canon(d):
                    bad.append([arm, sid, 'unchanged shape differs'])
                continue
            strip = lambda e: [canon(c) for c in e if c.tag not in ('bsdf', 'ref')]
            if strip(s) != strip(d):
                bad.append([arm, sid, 'non-BSDF element changed'])
        rough_types = ('roughplastic', 'roughconductor')
        for sid, d in d_sh.items():
            b = d.find('bsdf')
            if b is None:
                continue
            i = A.inner(b); emit = d.find('emitter') is not None
            if arm in ('B2', 'B5') and not emit and not A.is_dielectric(b) and i.get('type') != 'diffuse':
                bad.append([arm, sid, 'not diffuse'])
            if arm == 'B3' and i.get('type') in rough_types and float(i.find("float[@name='alpha']").get('value')) < A.ROUGH_MIN:
                bad.append([arm, sid, 'alpha'])
            if arm in ('B4', 'B5') and not emit and not A.is_dielectric(b):
                key = {'diffuse': 'reflectance', 'roughplastic': 'diffuse_reflectance'}.get(i.get('type'))
                if key and max(A.rgb_of(i, key)) < A.ALBEDO_MAX - 1e-6:
                    bad.append([arm, sid, 'albedo'])
            if arm == 'B6' and A.is_dielectric(b):
                bad.append([arm, sid, 'dielectric left'])
        bad += content_checks(arm, s_sh, d_sh, changed, removed, srcs)
        if ent['scene'] == 'lr3' and arm != 'L0' and changed != set(A.LR3_TARGETS):
            bad.append([arm, 'lr3 targets', sorted(changed)])
        if arm in ('B0', 'L0', 'B7') and ent['changes']:
            bad.append([arm, 'base / light arm has changes'])
        if (Path(scenes) / arm / 'scene.xml').exists() and A.sha(Path(scenes) / arm / 'scene.xml') != ent['xml_sha256']:
            bad.append([arm, 'sha'])
    nchg = {a: e['n_changes'] for a, e in man['arms'].items()}
    record('T1_arms', not bad, problems=bad[:20], n_changes=nchg)


def params(e):
    """{name: (tag, value)} of a BSDF element's direct children; numeric values parsed."""
    out = {}
    for c in e:
        v = c.get('value')
        try:
            v = tuple(float(x) for x in v.replace(',', ' ').split())
        except (AttributeError, ValueError):
            pass
        out[c.get('name')] = (c.tag, v)
    return out


def same_params(p, q):
    if set(p) != set(q):
        return False
    for k in p:
        (ta, va), (tb, vb) = p[k], q[k]
        if ta != tb:
            return False
        if isinstance(va, tuple) and isinstance(vb, tuple):
            if len(va) != len(vb) or not np.allclose(va, vb, rtol=1e-5, atol=0):
                return False
        elif va != vb:
            return False
    return True


def shape_bsdf(sh, root):
    b = sh.find('bsdf')
    if b is None and sh.find('ref') is not None:
        b = [x for x in root.findall('bsdf') if x.get('id') == sh.find('ref').get('id')][0]
    return b


def content_checks(arm, s_sh, d_sh, changed, removed, srcs):
    """Postconditions of the change itself, beyond 'only the logged shapes changed'."""
    bad = []
    if arm == 'B1':
        fl = {sid for sid in s_sh if sid.startswith('Floor__')}
        if not fl or changed != fl:
            bad.append([arm, 'floor set', sorted(changed)])
        for sid in fl:
            si, di = A.inner(s_sh[sid].find('bsdf')), A.inner(d_sh[sid].find('bsdf'))
            alb = A.rgb_of(si, 'diffuse_reflectance') or A.rgb_of(si, 'specular_reflectance')
            if di.get('type') != 'diffuse' or len(di) != 1 or not np.allclose(A.rgb_of(di, 'reflectance'), alb, rtol=1e-5):
                bad.append([arm, sid, 'floor not diffuse with the same albedo'])
    if arm == 'B6':
        diel = {sid for sid, sh in s_sh.items() if sh.find('bsdf') is not None and A.is_dielectric(sh.find('bsdf'))}
        if not diel or removed != diel or changed != diel:
            bad.append([arm, 'removed set differs from the dielectric shapes', sorted(removed ^ diel)])
    if arm in ('L1', 'L2', 'L3'):
        broot = srcs['bmw']
        bfloor = A.inner(shape_bsdf([sh for sh in broot.findall('shape') if sh.get('id', '').startswith('Floor__')][0], broot))
        lroot = srcs['lr3']
        for sid in A.LR3_TARGETS:
            si, di = A.inner(shape_bsdf(s_sh[sid], lroot)), A.inner(d_sh[sid].find('bsdf'))
            ps, pd = params(si), params(di)
            if arm == 'L1':
                key = {'diffuse': 'reflectance', 'roughplastic': 'diffuse_reflectance'}[si.get('type')]
                ok = (di.get('type') == si.get('type') and pd.get(key, (None, None))[0] == 'rgb'
                      and np.allclose(pd[key][1], [float(x) for x in A.BMW_FLOOR_ALBEDO.split(',')], rtol=1e-5)
                      and same_params({k: v for k, v in ps.items() if k != key}, {k: v for k, v in pd.items() if k != key}))
            elif arm == 'L2':
                akey = 'reflectance' if si.get('type') == 'diffuse' else 'diffuse_reflectance'
                sa = [c for c in si if c.get('name') == akey][0]; da = di.find("*[@name='diffuse_reflectance']")
                key = lambda e: (e.tag, {**e.attrib, 'name': None}, [canon(x) for x in e], (e.text or '').strip())
                ok = (di.get('type') == 'roughplastic' and da is not None and key(sa) == key(da)
                      and same_params({k: v for k, v in pd.items() if k != 'diffuse_reflectance'},
                                      {'distribution': ('string', 'ggx'), 'alpha': ('float', (0.1,)), 'int_ior': ('float', (1.5,))}))
            else:
                ok = di.get('type') == bfloor.get('type') == 'roughplastic' and same_params(pd, params(bfloor))
            if not ok:
                bad.append([arm, sid, 'content'])
    return bad


# ------------------------------------------------------------------ T2 / T3 / T6 need the renderer stack
def stack():
    sys.path.insert(0, str(HERE.parent / 'ecro_bmw118b'))
    import gen118b  # noqa: F401
    sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
    import gen114a as G
    return G


def t2(scenes, G):
    P = G.P; MG = P.MG
    geo, bad = {}, []
    for arm in A.ARMS:
        sc = P.load_scene(str(Path(scenes) / arm / 'scene.xml'))
        meshes = MG.mesh_arrays(sc, P.mi)
        g = MG.MeshGeom(meshes)
        geo[arm] = (g, [m[1] for m in meshes])
    info = {a: int(g.N) for a, (g, _) in geo.items()}
    if info['B0'] != 20911 or info['L0'] != 8051:
        bad.append(['N', info['B0'], info['L0']])
    for arm, (g, ids) in geo.items():
        base = 'B0' if arm.startswith('B') else 'L0'
        gb, idb = geo[base]
        if arm == 'B6':
            keep = [i for i, s in enumerate(idb) if s in set(ids)]
            sel = np.isin(gb.POBJ, keep)
            same = int(sel.sum()) == g.N and np.allclose(gb.PC[sel], g.PC, atol=1e-6)
        else:
            same = ids == idb and g.N == gb.N and np.allclose(gb.PC, g.PC, atol=1e-6) and np.array_equal(gb.PSIDE, g.PSIDE)
        if not same:
            bad.append([arm, 'layout differs from base'])
    record('T2_layout', not bad, N=info, problems=bad)
    return geo


def deep_once(G, xml, light, spp, seed):
    P = G.P
    ctx = P.Ctx(P.load_scene(xml))
    L = P.Lights([{'pos': light, 'rgb': [G.INTENSITY] * 3}])
    return G.deep_targets(ctx, L, spp, seed)


def t3(scenes, G):
    out = {}
    ok = True
    for arm in ('B0', 'L0'):
        xml = str(Path(scenes) / arm / 'scene.xml')
        P = G.P
        ctx = P.Ctx(P.load_scene(xml))
        ev = G.emitter_centroid(ctx)
        light = G.sample_lights(ctx, np.random.default_rng(118118), 1, [ev])[0]
        L = P.Lights([{'pos': light, 'rgb': [G.INTENSITY] * 3}])
        fast = G.deep_targets(ctx, L, 4, 1181180)
        tmp = Path(scenes) / f'_t3_orig_{arm}.npz'
        tmp.unlink(missing_ok=True)
        env = dict(os.environ, WL118B_ORIG_LOOP='1')
        env.pop('WL114A_DEV', None); env.pop('STRUCT118L_DEV', None)
        r = subprocess.run([sys.executable, '-B', str(Path(__file__)), '_orig', xml, json.dumps(light), '4', '1181180', str(tmp)],
                           env=env, capture_output=True, text=True)
        if r.returncode != 0 or not tmp.exists():
            record('T3_fast_loop', False, arm=arm, stderr=r.stderr[-1500:]); return
        z = np.load(tmp)
        rel = {k: float(np.abs(f - z[k]).sum() / max(np.abs(z[k]).sum(), 1e-30)) for k, f in zip(('f2', 'fh', 'fhF'), fast)}
        out[arm] = {'rel_l1': rel, 'energy': float(np.abs(z['fhF']).sum())}
        ok &= all(v <= 1e-5 for v in rel.values()) and out[arm]['energy'] > 0
    record('T3_fast_loop', ok, **out)


def t3_orig(xml, light, spp, seed, out):
    G = stack()
    assert os.environ.get('WL118B_ORIG_LOOP') == '1'
    f2, fh, fhF = deep_once(G, xml, json.loads(light), int(spp), int(seed))
    np.savez(out, f2=f2, fh=fh, fhF=fhF)


def t6(scenes, G):
    import gen118l as GL
    from scipy.spatial import cKDTree
    P = G.P
    ctx = P.Ctx(P.load_scene(str(Path(scenes) / 'B7' / 'scene.xml')))
    pts = GL.car_points(ctx); tree = cKDTree(pts)
    ev = G.emitter_centroid(ctx)
    L1 = GL.sample_lights_near(ctx, np.random.default_rng(102900), 24, [ev], tree)
    L2 = GL.sample_lights_near(ctx, np.random.default_rng(102900), 24, [ev], tree)
    arr = np.array(L1)
    d, _ = tree.query(arr)
    free = G.free_space(ctx, arr)
    ok = L1 == L2 and bool((d <= A.NEAR_CAR_M).all()) and bool(free.all())
    record('T6_b7_lights', ok, max_dist=float(d.max()), n=len(L1), free=bool(free.all()), deterministic=L1 == L2)


# ------------------------------------------------------------------ T4 / T5 / T7 (no renderer)
def t4():
    import torch
    import stats118l as S
    import strat118l as SR
    rng = np.random.default_rng(0)
    L, N, B = 2, 50, 64
    mu2 = rng.uniform(0.5, 2.0, (L, N, B, 3)); muh = rng.uniform(0.5, 2.0, (L, N, B, 3))
    mk = lambda mu, eps: (mu * (1 + eps * rng.standard_normal(mu.shape))).clip(0)
    z = {'f2': mk(mu2, .02), 'fhF': mk(muh, .02), 'f2b': mk(mu2, .02), 'fhFb': mk(muh, .02)}
    r, _, _ = S.item_stats(z)
    ok1 = abs(r['gamma_star'] - 1) < 0.05
    spike = lambda mu: mu * (rng.random(mu.shape) < 0.01) * 100.0
    zh = {'f2': spike(mu2), 'fhF': spike(muh), 'f2b': spike(mu2), 'fhFb': spike(muh)}
    rh, _, _ = S.item_stats(zh)
    ok2 = rh['gamma_star'] < 0.2
    e0 = torch.tensor([[1., 5., 3., 0.]]); e1 = torch.tensor([[2., 2., 4., 2.]])
    ok3 = abs(S.top_share(e0, e1, 0.25)[0] - 0.2) < 1e-12 and abs(S.top_share(e0, e1, 0.5)[0] - 0.6) < 1e-12
    t = torch.zeros(1, 1, 4, 1, dtype=torch.float64); t[0, 0, :, 0] = torch.tensor([1., 1., 1., 5.])
    cv = float(S.bin_cv(t)[0]); ok4 = abs(cv - float(torch.tensor([1., 1., 1., 5.]).std() / 2.0)) < 1e-12
    from train118c import scale_stats
    from loss114c import own_den
    g = lambda k: torch.as_tensor(zh[k]).double()
    gs = scale_stats(g('f2'), g('fhF'), g('f2b'), g('fhFb'), own_den(g('f2b') + g('fhFb'), 0.5))['gamma_star']
    m = SR.item_moments(zh)
    gp = SR.gam(m, slice(None))
    ok5 = abs(gp - gs) <= 1e-9 * abs(gs)
    record('T4_stats', ok1 and ok2 and ok3 and ok4 and ok5, gamma_lownoise=r['gamma_star'], gamma_heavy=rh['gamma_star'],
           top_share=ok3, bin_cv=ok4, strat_vs_scale_stats=[gp, gs])


def t5():
    fx = json.loads((HERE / 'protocol' / 'fixture118c_pred_over_target.json').read_text())['runs']
    cls = {k: D.classify_run([tuple(x) for x in v]) for k, v in fx.items()}
    ok = cls['A1_bmw12_s10202'] == 'COLLAPSED' and all(cls[k] == 'NOT_COLLAPSED' for k in ('A1_lr3_12_s10202', 'A1_lr3_12_s10203', 'A1_lr3_12_s10208'))
    short = D.classify_run([(s, 1.0) for s in range(1, 300)]) == 'INTERMEDIATE'
    record('T5_classifier', ok and short, classes=cls)


def t7():
    c = []
    C, N = 'COLLAPSED', 'NOT_COLLAPSED'
    run = lambda x, y: {'1': x, '2': y}
    c.append(D.arm_probe([C, C]) == 'COLLAPSE')
    c.append(D.arm_probe([N, N]) == 'NO_COLLAPSE')
    c.append(D.arm_probe([C, N]) == 'MIXED')
    c.append(D.arm_probe([C, 'MISSING']) == 'INCOMPLETE')
    c.append(D.classify_run([(s, float('nan') if s == 500 else 0.01) for s in range(1, 601)]) == 'INTERMEDIATE')
    c.append(D.bmw_verdict('NO_COLLAPSE', 0.9, 0.001) == 'REMOVES_COLLAPSE')
    c.append(D.bmw_verdict('COLLAPSE', 0.005, 0.001) == 'NO_EFFECT')
    c.append(D.bmw_verdict('COLLAPSE', 0.05, 0.001) == 'PARTIAL')
    c.append(D.bmw_verdict('MIXED', 0.9, 0.001) == 'PARTIAL')
    c.append(D.bmw_verdict('NO_COLLAPSE', 0.1, 0.001) == 'DISSOCIATED')
    c.append(D.bmw_verdict('COLLAPSE', 0.7, 0.001) == 'DISSOCIATED')
    c.append(D.bmw_verdict('INCOMPLETE', 0.9, 0.001) == 'INCOMPLETE')
    c.append(D.lr3_verdict('COLLAPSE', 0.01) == 'INDUCES_COLLAPSE')
    c.append(D.lr3_verdict('NO_COLLAPSE', 0.9) == 'NO_EFFECT')
    c.append(D.lr3_verdict('NO_COLLAPSE', 0.08) == 'DISSOCIATED')
    c.append(D.lr3_verdict('NO_COLLAPSE', 0.11) == 'NO_EFFECT')
    c.append(D.lr3_verdict('COLLAPSE', 0.5) == 'DISSOCIATED')
    c.append(D.lr3_verdict('MIXED', 0.05) == 'PARTIAL')
    c.append(D.lr3_verdict('NO_COLLAPSE', None) == 'INCOMPLETE')
    base = {'B0': {'G': 0.001, 'runs': run(C, C)}, 'L0': {'G': 0.95, 'runs': run(N, N)}}
    d = D.decide({**base, 'B1': {'G': 0.9, 'runs': run(N, N)}, 'L2': {'G': 0.01, 'runs': run(C, C)},
                  'L3': {'G': 0.01, 'runs': run(C, C)}, 'B6': {'G': 0.001, 'runs': run(C, C)}})
    c.append(d['baseline_reproduced'] and d['families']['GLOSS'] == 'IDENTIFIED' and d['families']['GLASS'] == 'NOT_IDENTIFIED'
             and d['families']['GLOSS_AND_ALBEDO'] == 'SUFFICIENT_ONLY' and d['families']['ALBEDO'] == 'INCOMPLETE')
    d2 = D.decide({**base, 'B0': {'G': 0.3, 'runs': run(C, C)}, 'B1': {'G': 0.9, 'runs': run(N, N)}})
    c.append(d2['baseline_reproduced'] is False and d2['verdicts']['B1'] == 'BASELINE_NOT_REPRODUCED')
    d3 = D.decide({**base, 'B7': {'G': 0.9, 'runs': run(N, N)}})
    c.append(d3['families']['LIGHT_PLACEMENT'] == 'NECESSARY_ONLY')
    d4 = D.decide({**base, 'B0': {'G': 0.001, 'runs': run(C, 'MISSING')}, 'B1': {'G': 0.9, 'runs': run(N, N)}})
    c.append(d4['baseline_reproduced'] is None and d4['verdicts']['B1'] == 'INCOMPLETE' and d4['families']['GLOSS'] == 'INCOMPLETE')
    d5 = D.decide({**base, 'B4': {'G': None, 'runs': run(N, N)}, 'L1': {'G': 0.9, 'runs': run(N, N)}})
    c.append(d5['verdicts']['B4'] == 'INCOMPLETE' and d5['verdicts']['L1'] == 'NO_EFFECT' and d5['families']['ALBEDO'] == 'INCOMPLETE')
    d6 = D.decide({**base, 'B4': {'G': 0.001, 'runs': run(C, C)}, 'L1': {'G': 0.9, 'runs': run(N, N)}})
    c.append(d6['families']['ALBEDO'] == 'NOT_IDENTIFIED')
    record('T7_rules', all(c), cases=[int(x) for x in c])


def main(scenes, out):
    t0 = time.time()
    for fn in (lambda: t1(scenes), t4, t5, t7):
        try:
            fn()
        except Exception:
            record(f'EXC_{len(RES)}', False, tb=traceback.format_exc()[-2000:])
    try:
        G = stack()
        t2(scenes, G)
        t3(scenes, G)
        t6(scenes, G)
    except Exception:
        record('EXC_stack', False, tb=traceback.format_exc()[-2000:])
    res = {'all_pass': all(v['pass'] for v in RES.values()) and len(RES) >= 7, 'tests': RES, 'seconds': time.time() - t0}
    Path(out).write_text(json.dumps(res, indent=1))
    print('ALL_PASS', res['all_pass'], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '_orig':
        t3_orig(*sys.argv[2:7])
    else:
        main(sys.argv[1], sys.argv[2])
