"""WL118L target generation for one arm: the unchanged WL114A generator (gen114a / pt114a, deep probe K* = 96) on the arm's
scene, run through the WL118B stack (gen118b: env117 Mitsuba / Dr.Jit, load with optimize=False, fast118b symbolic deep loop).

Same layout, seeds and file format as gen114a.main: geometry.npz / geometry.json (patch tables, state rays, encoder rows, lights
of every split with the WL114A light rule and seeds), train/g###.npz (4 lights x 64 spp, seed 102100 * 1000 + 10 i + j),
val/g###.npz (4 lights, two independent halves of 128 spp, seeds 102200 * 1000 + 10 i + j and + 500000). Only the first
TRAIN_ITEMS train items and VAL_ITEMS val items are written. Light lists are drawn for the full WL114A split sizes, so B0's
lights equal WL118B's.

Lights of every arm are sampled on the base scene of its family (B0 / L0 geometry; equal to the arm's own geometry except
B6, whose removed glass would otherwise change free_space and therefore the light stream). Arm B7 (LIGHTS_NEAR_CAR) adds one acceptance test to the WL114A light rule: a candidate is kept only if its distance to the
nearest car mesh vertex (every shape except Floor__* / Light__*) is <= NEAR_CAR_M. Every other arm calls gen114a.sample_lights.

Extra (not used by the generator or the trainer): patch_attrs.npz / patch_attrs.json with per-patch attributes for the
stratified analysis (mesh102 PCOS, area, side, object) and per-object BSDF class / alpha / albedo read from Mitsuba.

    python gen118l.py <arm> <scene.xml> <out_root>
Markers in out_root: GEOM_DONE, TRAIN_DONE, VAL_DONE. Resumable (existing items are skipped). STRUCT118L_DEV=1: 2 + 2 items,
spp / 16 (gen114a WL114A_DEV); STRUCT118L_PROBE=1: 1 + 1 items at the full budget (timing / memory probe).
"""
import json, os, re, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = os.environ.get('STRUCT118L_DEV') == '1'
PROBE = os.environ.get('STRUCT118L_PROBE') == '1'          # timing probe: 1 + 1 items at the full sample budget
if DEV:
    os.environ['WL114A_DEV'] = '1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'ecro_bmw118b'))
import gen118b  # noqa: E402,F401  (env117 + optimize=False + fast118b: the WL118B generation stack)
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import gen114a as G  # noqa: E402
import arms118l as A  # noqa: E402

P = G.P
mi, dr = P.mi, P.dr
TRAIN_ITEMS = 2 if DEV else (1 if PROBE else 12)
VAL_ITEMS = 2 if DEV else (1 if PROBE else 16)


def car_points(ctx):
    pts = [m[2] for m in ctx.meshes if not str(m[1]).startswith(A.CAR_EXCLUDE_PREFIX)]
    return np.concatenate(pts)


def sample_lights_near(ctx, rng, count, avoid, tree):
    """gen114a.sample_lights with the B7 acceptance test added (same candidate stream and order)."""
    lo, hi = np.array(ctx.scene.bbox().min), np.array(ctx.scene.bbox().max)
    out = []
    while len(out) < count:
        c = rng.uniform(lo, hi, (4096, 3))
        ok = G.free_space(ctx, c)
        d, _ = tree.query(c)
        ok &= d <= A.NEAR_CAR_M
        for p in c[ok]:
            if all(np.linalg.norm(p - a) >= G.EXCL for a in avoid + out):
                out.append(p)
                if len(out) == count:
                    break
    return [np.asarray(p).tolist() for p in out]


def object_bsdfs(ctx):
    """Per object: inner BSDF class, alpha (None if not rough), diffuse albedo (Mitsuba eval_diffuse_reflectance is not used here:
    read from traverse), two-sided flag, emitter flag."""
    out = []
    for (s, sid, V, F, two, emit) in ctx.meshes:
        b = s.bsdf(); name = str(b)
        cls = re.findall(r'\b(RoughPlastic|RoughConductor|RoughDielectric|ThinDielectric|SmoothDielectric|SmoothConductor|SmoothPlastic|'
                         r'SmoothDiffuse|Dielectric|Conductor|Plastic|Diffuse)\[', name)
        p_ = mi.traverse(b)
        alpha = None
        for k in p_.keys():
            if k.endswith('alpha') or k.endswith('alpha.value'):
                alpha = float(np.ravel(np.asarray(p_[k], np.float64))[0]); break
        alb = None
        for key in ('diffuse_reflectance', 'reflectance', 'specular_reflectance'):    # first present: plastic, diffuse, conductor
            ks = [k for k in p_.keys() if any(k == key + s_ or k.endswith('.' + key + s_) for s_ in ('.value', '.data'))]
            if ks:
                v = np.asarray(p_[ks[0]], np.float64)
                alb = (v.reshape(-1, v.shape[-1]).mean(0) if ks[0].endswith('.data') else np.ravel(v)).tolist()
                alb = (alb * 3)[:3] if len(alb) == 1 else alb[:3]
                break
        out.append({'id': sid, 'bsdf': cls[0] if cls else name.split('[')[0], 'alpha': alpha, 'albedo': alb, 'two_sided': bool(two), 'emitter': bool(emit)})
    return out


def geometry(arm, ctx, root, xml):
    gfile = os.path.join(root, 'geometry.npz')
    if os.path.exists(gfile):
        return
    t0 = time.perf_counter()
    hit, dbin, _ = ctx.state_rays()
    t_state = time.perf_counter() - t0
    rows, spec = G.encoder_rows(ctx)
    ev = G.emitter_centroid(ctx)
    lctx = ctx
    if arm == 'B6':                                     # sample on the base scene: the glass is part of free_space
        lctx = P.Ctx(P.load_scene(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(xml))), 'B0', 'scene.xml')))
        assert np.allclose(G.emitter_centroid(lctx), ev)
    if arm == 'B7':
        from scipy.spatial import cKDTree
        tree = cKDTree(car_points(ctx))
        sample = lambda rng, n, avoid: sample_lights_near(ctx, rng, n, avoid, tree)
    else:
        sample = lambda rng, n, avoid: G.sample_lights(lctx, rng, n, avoid)
    ctl = sample(np.random.default_rng(102900), 2, [ev])
    lights = {}
    for sp, c in G.SPLITS.items():
        if sp == 'test':
            lights[sp] = [ctl]
        else:
            L = sample(np.random.default_rng(c['seed']), c['items'] * c['lights'], [ev] + ctl)
            lights[sp] = [L[i * c['lights']:(i + 1) * c['lights']] for i in range(c['items'])]
    g = ctx.G
    tmp = gfile + '.tmp.npz'
    np.savez_compressed(tmp, pc=g.PC, pn=g.PN, pt=g.PT, parea=g.PAREA, pmat=g.PMAT, pobj=g.POBJ, pside=g.PSIDE, hit=hit, dbin=dbin,
                        rows=rows, lights=json.dumps(lights), evaluation_light_centroid=ev, state_seconds=t_state)
    json.dump({'N': g.N, 'objects_spec': spec, 'state_rays_s': t_state, 'control_lights': ctl, 'evaluation_light_centroid': ev.tolist(),
               'light_intensity': G.INTENSITY, 'layout': g.summary(), 'arm': arm, 'dev': DEV, 'probe': PROBE}, open(os.path.join(root, 'geometry.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(root, 'patch_attrs.npz'), pcos=g.PCOS, parea=g.PAREA, pobj=g.POBJ, pside=g.PSIDE, pc=g.PC, pn=g.PN)
    json.dump({'objects': object_bsdfs(ctx), 'cell': g.cell}, open(os.path.join(root, 'patch_attrs.json'), 'w'), indent=1)
    json.dump(lights, open(os.path.join(root, 'lights.json'), 'w'))
    os.replace(tmp, gfile)
    print('GEOM', arm, 'N', g.N, 'state_s', round(t_state, 1), 'total_s', round(time.perf_counter() - t0, 1), flush=True)


def items(ctx, root, sp, n):
    c = G.SPLITS[sp]
    z = np.load(os.path.join(root, 'geometry.npz'))
    lights = json.loads(str(z['lights']))[sp][:n]
    od = os.path.join(root, sp); os.makedirs(od, exist_ok=True)
    for f in os.listdir(od):                            # orphan temporaries of an interrupted attempt
        if f.endswith('.tmp.npz'):
            os.remove(os.path.join(od, f))
    times = []
    for i, ls in enumerate(lights):
        fn = os.path.join(od, f'g{i:03d}.npz')
        if os.path.exists(fn):
            continue
        ti = time.perf_counter()
        s, f2, fh, fhF, f2b, fhb, fhFb = [], [], [], [], [], [], []
        for j, pos in enumerate(ls):
            L = P.Lights([{'pos': pos, 'rgb': [G.INTENSITY] * 3}])
            s.append(ctx.source(L))
            seed = c['seed'] * 1000 + i * 10 + j
            a, b, cF = G.deep_targets(ctx, L, c['spp'], seed)
            f2.append(a); fh.append(b); fhF.append(cF)
            if c['halves'] == 2:
                a, b, cF = G.deep_targets(ctx, L, c['spp'], seed + 500000)
                f2b.append(a); fhb.append(b); fhFb.append(cF)
        d = {'lights': json.dumps(ls), 's': np.stack(s), 'f2': np.stack(f2), 'fh': np.stack(fh), 'fhF': np.stack(fhF), 'K_star': G.KSTAR}
        if f2b:
            d.update(f2b=np.stack(f2b), fhb=np.stack(fhb), fhFb=np.stack(fhFb))
        assert all(np.isfinite(v).all() for v in d.values() if isinstance(v, np.ndarray)), 'STOP_NONFINITE_TARGET'
        np.savez(fn + '.tmp.npz', **d); os.replace(fn + '.tmp.npz', fn)
        times.append(time.perf_counter() - ti)
        print('GEN', sp, i, round(times[-1], 2), flush=True)
    return times


def main(arm, xml, root):
    os.makedirs(root, exist_ok=True)
    t0 = time.perf_counter()
    ctx = P.Ctx(P.load_scene(xml))
    print('CTX', arm, 'N', ctx.N, round(time.perf_counter() - t0, 1), 's', flush=True)
    geometry(arm, ctx, root, xml)
    Path(root, 'GEOM_DONE').touch()
    tt = items(ctx, root, 'train', TRAIN_ITEMS)
    Path(root, 'TRAIN_DONE').touch()
    tv = items(ctx, root, 'val', VAL_ITEMS)
    json.dump({'arm': arm, 'xml': xml, 'train_item_seconds': tt, 'val_item_seconds': tv, 'dev': DEV, 'probe': PROBE, 'mitsuba': mi.__version__,
               'drjit': dr.__version__}, open(os.path.join(root, 'gen_times.json'), 'w'), indent=1)
    Path(root, 'VAL_DONE').touch()


if __name__ == '__main__':
    main(*sys.argv[1:4])
