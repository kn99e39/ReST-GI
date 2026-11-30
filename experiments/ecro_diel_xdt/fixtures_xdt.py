"""XDT (non-numbered dielectric transmission feasibility batch) fixtures and physical reference renders (Mitsuba 3, native BSDFs).

Fixtures (meters; declared before any measurement, protocol/xdt.json):
  A  glass slab 0.6 x 0.6 x 0.05 (smooth dielectric, int_ior 1.5 / ext_ior 1.0) 0.3 m in front of a checkerboard diffuse background
  B  glass sphere r 0.25, centre 0.40 m above a grey diffuse plane (albedo 0.5), camera oblique (transmitted plane + shadow)
  C  as B, light straight above the sphere, camera oblique toward the focused caustic on the plane (stationary receiver)
Variants per fixture: diel (ior 1.5), match (ior 1.0 = index-matched control), opaque (diffuse 0.5, same geometry), rough
(roughdielectric GGX alpha 0.1, secondary), moved (diel translated +0.15 m along x; held-out rigid displacement).
Light: one spherical area emitter r 0.10 (finite, so camera path tracing can reach it through delta-specular chains; point-light
NEE cannot, WL93E). Camera 512 x 512, fov 40.
Estimators: 'path' (camera path tracing, max_depth 64) and 'ptracer' (particle / light tracing, max_depth 64) as an independent
estimator for caustics; two independent seed halves per render for the noise estimate; an spp ladder for convergence.

  python fixtures_xdt.py render OUT FIXTURE VARIANT INTEGRATOR SPP SEED [LIGHT]
  python fixtures_xdt.py batch OUT      (the declared reference set)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import mitsuba as mi

mi.set_variant(os.environ.get('XDT_VARIANT', 'cuda_ad_rgb'))

LIGHT = {'A': [0.0, 1.2, 1.4], 'B': [0.9, 1.6, 0.6], 'C': [0.0, 1.6, 0.0]}
CAM = {'A': ([0.0, 0.35, 1.6], [0.0, 0.3, -0.3]), 'B': ([0.0, 1.0, 1.7], [0.0, 0.25, 0.0]), 'C': ([1.2, 1.1, 1.2], [0.0, 0.0, 0.0])}
RADIANCE = 60.0
CHUNK = 1024


def material(variant):
    if variant in ('diel', 'moved'):
        return {'type': 'dielectric', 'int_ior': 1.5, 'ext_ior': 1.0}
    if variant == 'match':
        return {'type': 'dielectric', 'int_ior': 1.0, 'ext_ior': 1.0}
    if variant == 'rough':
        return {'type': 'roughdielectric', 'distribution': 'ggx', 'alpha': 0.1, 'int_ior': 1.5, 'ext_ior': 1.0}
    if variant == 'opaque':
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0.5}}
    raise ValueError(variant)


def scene_dict(fix, variant, integrator='path', spp=64, seed=0, res=512, light='area'):
    T = mi.ScalarTransform4f
    off = 0.15 if variant == 'moved' else 0.0
    d = {'type': 'scene',
         'integrator': {'type': integrator, 'max_depth': 64, 'rr_depth': 64},
         'sensor': {'type': 'perspective', 'fov': 40, 'to_world': T().look_at(origin=CAM[fix][0], target=CAM[fix][1], up=[0, 1, 0]),
                    'sampler': {'type': 'independent', 'sample_count': spp, 'seed': seed},
                    'film': {'type': 'hdrfilm', 'width': res, 'height': res, 'rfilter': {'type': 'box'}, 'pixel_format': 'rgb'}},
         'light': ({'type': 'sphere', 'center': LIGHT[fix], 'radius': 0.10, 'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': RADIANCE}}}
                   if light == 'area' else   # point light of the same radiant intensity (I = L pi r^2): the NEE-reachable path families only
                   {'type': 'point', 'position': LIGHT[fix], 'intensity': {'type': 'rgb', 'value': RADIANCE * np.pi * 0.10 ** 2}}),
         'floor': {'type': 'rectangle', 'to_world': T().rotate([1, 0, 0], -90).scale(3.0),
                   'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0.5}}}}
    if fix == 'A':
        d['background'] = {'type': 'rectangle', 'to_world': T().translate([0, 0.6, -0.6]).scale(1.2),
                           'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'checkerboard', 'color0': 0.15, 'color1': 0.8,
                                                                      'to_uv': mi.ScalarTransform4f().scale([8, 8, 1])}}}
        d['object'] = {'type': 'cube', 'to_world': T().translate([off, 0.35, -0.3]).scale([0.3, 0.3, 0.025]), 'bsdf': material(variant)}
    else:
        d['object'] = {'type': 'sphere', 'center': [off, 0.40, 0.0], 'radius': 0.25, 'bsdf': material(variant)}
    return d


def render(out, fix, variant, integ, spp, seed, res=512, light='area'):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fn = out / f'{fix}_{variant}_{light}_{integ}_spp{spp}_s{seed}.npy'
    if fn.exists():
        return fn
    chunk = min(spp, CHUNK)                                 # passes of <= CHUNK spp (memory), independent per-pass seeds
    sc = mi.load_dict(scene_dict(fix, variant, integ, chunk, seed, res, light))
    t0 = time.perf_counter(); acc = np.zeros((res, res, 3), np.float64)
    for k in range(spp // chunk):
        acc += np.array(mi.render(sc, spp=chunk, seed=seed * 100003 + k), dtype=np.float64)
    img = (acc / (spp // chunk)).astype(np.float32)
    np.save(fn, img)
    with open(out / 'render_log.jsonl', 'a') as f:
        f.write(json.dumps({'file': fn.name, 'fixture': fix, 'variant': variant, 'light': light, 'integrator': integ, 'spp': spp, 'seed': seed, 'res': res,
                            's': round(time.perf_counter() - t0, 2), 'mitsuba': mi.__version__, 'variant_mi': mi.variant(), 'mean': float(img.mean())}) + '\n')
    return fn


BATCH = []                                                 # (fixture, variant, integrator, spp, seed, res, light), priority order
for fix in ('B', 'C', 'A'):
    for var in ('diel', 'moved', 'opaque', 'match', 'rough'):
        for s in (1, 2):                                   # two independent halves, full transport (area light)
            BATCH.append((fix, var, 'path', 16384, s, 512, 'area'))
    for var in ('diel', 'moved', 'opaque', 'match'):
        for s in (1, 2):                                   # NEE-reachable families only (point light)
            BATCH.append((fix, var, 'path', 4096, s, 512, 'point'))
for fix in ('B', 'C', 'A'):
    for s in (1, 2):
        BATCH.append((fix, 'diel', 'ptracer', 16384, s, 512, 'area'))   # independent estimator (caustic families)
    for spp in (256, 1024, 4096):                          # convergence ladder (diel, path)
        BATCH.append((fix, 'diel', 'path', spp, 11, 512, 'area'))

if __name__ == '__main__':
    if sys.argv[1] == 'render':
        render(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), 512, sys.argv[8] if len(sys.argv) > 8 else 'area')
    elif sys.argv[1] == 'batch':
        for b in BATCH:
            render(sys.argv[2], *b); print('DONE', b, flush=True)
        print('BATCH_DONE', flush=True)
