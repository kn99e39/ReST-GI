"""WL132 work package: D01 scene backend, D01 training-target generator and tagged physical reference (legacy stack).

Stack: legacy profile of IFACE132 (external/8dna26/.venv-cu128: Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, torch 2.8). On the local
RTX 5080 D01_LOOP_RECORD=0 is required (tracer_d01.py:35-41); it is set here before tracer_d01 is imported. PYTHONDONTWRITEBYTECODE=1,
TF32 off. Historical modules are imported unchanged (tracer_d01, common_d01, optics128, scene128, core132, train132); the pieces that
are copied are named below with their source.

Scene (owner decision 2026-12-14, plan section 0 / 7.3): the D01 room (common_d01.rects, 25 cm patches, Lambert floor 0.5 / back 0.6 /
left red / right green / ceiling 0.7) with ONE WL130 convex dielectric domain (SPH smooth sphere, RSPH rough sphere alpha 0.1, SLAB,
PRISM tinted; optional TSPH / RTSPH tinted spheres as in WL130A), sphere area emitters (radius 0.15, black BSDF).

Carrier and index map. The opaque carrier of the learned transport is the room rectangle patches only: carrier index i == tracer_d01
Layout patch index i for i < NRECT = 576 (floor 144, back 96, left 96, right 96, ceiling 144; within a rectangle iu + nu * iv). The
WL119 Layout appends sphere patches (ids >= 576) when the object is a sphere; they are NOT carrier patches (the optical domain is
owned by optics, plan 7.3). Slab / prism Layouts have no object patches. The index map is the identity on [0, 576).

Chart (core132.Chart semantics): patch frame (t, b, n) = (rect u, rect v, u x v), centre c; box lo = (-|e1| / 2, -|e2| / 2),
hi = (+|e1| / 2, +|e2| / 2) -- analytic, equal to the rectangle's own (u, v) = patch_point (a, b). Node masses from area-uniform
samples on a deterministic 64 x 64 midpoint grid per patch (exact for tent hats whose kinks lie on the grid, i.e. su - 1 | 64).

Relation (tracer_d01.state_rays semantics, extended): independent per-patch ray sets from default_rng(seed) (seed 86001), K = 64 bins
x kappa 8; ray r = i * K + k, incident bin k // kappa; origin o = p + 1e-4 n, direction uniform in the bin; per-ray rw = cz * DOMEGA_BIN
/ kappa (absolute). Outcome: first hit on a carrier patch front face -> hit = patch, dbin = outgoing bin at the hit (tracer locate);
first hit on the optical object -> hit = -1, domain = True (owned by optics); emitter hit, back face, miss -> hit = -1, domain = False.
Random draws are made for the 576 carrier patches only (default), so the carrier rays are identical for every placement and equal
to tracer_d01.state_rays on every object-patch-free Layout (slab / prism / none); parity_layout=True draws with the tracer's Layout
size (bitwise parity on sphere Layouts too). Recorded additionally: origins, ends (o + w t, t = 30 m on a miss), emitter flag.

Source s (native scalar, UNCHANGED, bitwise parity with tracer_d01.source): PSRC = 16 fixed seeded points per patch from
default_rng(1301), 64 NEE samples of the area lights per point with Mitsuba's emitter sampling and its visibility test; every shape
occludes -> the dielectric object occludes, other emitter spheres of the same scene occlude), carrier patches only (draws as for the
relation). Known spatial-sampling error of this native s (16 points per patch) against a converged gather: optical_132 measured
0.135 cell rel L1 at 64 x 64 points; the selftest re-measures it on a 64-patch subset (record only, s is not changed).

Functional source sigma (WL132 F2 fix, plan 4.1 'hat-weighted area average'; replaces the defective rule that built sigma from the
same 16 native points -> deterministic non-physical per-node pattern, rel SD 0.49 on a uniform field):
  sigma_hat_s[bin] = sum_i h~_s(x_i) E_bin(x_i) / sum_i h~_s(x_i)      (self-normalised ratio estimator)
over its OWN quadrature, independent of the native points: Q_SIGMA = 256 area-stratified points per patch (16 x 16 jittered strata on
the rectangle, default_rng(SIGMA_SEED)), the native emitter-sampling rule per point (light_samples NEE samples, Mitsuba visibility;
D01 has area sphere lights only, so the point-light rule '1 shadow ray per point per light' does not arise). Then per (patch, bin,
channel): sigma_s = sigma_hat_s * s / (sum_t m~_t sigma_hat_t) so that sum_s m~_s sigma_s == s (float rounding) with s the unchanged
native scalar; where sum_t m~_t sigma_hat_t == 0 < s: broadcast fallback sigma_s = s (counted); where s == 0: sigma = 0 (cells with
sigma_hat > 0 counted). Counts / cost: D01Backend.last_source_info. S == 1: sigma == s (the rule reduces to it). The old rule is
kept as sigma_rule='native_points' for the old-vs-new comparison only.

Multi-light functional source (owner-designer decision 2026-12-14, MULTI_LIGHT_RULE): the rescale above is per light, so a sigma
rescaled once from the combined field is not additive in the lights (measured D2 two-light frame superposition 2.26e-3). Rule: sigma
of a configuration with several lights is DEFINED as sum_l sigma_l, each sigma_l = rescale(sigma_hat_l, s_l) with sigma_hat_l and
s_l computed in the configuration geometry with only light l emitting (the other emitter spheres kept at zero radiance, so geometry,
occlusion, emitter selection and RNG streams are those of the configuration); s of the configuration stays the native multi-light
estimate. Then sigma superposes to float rounding BY DEFINITION of the rule (the per-light parts of {A, B} are the light lists of
{A, B0} / {A0, B}; the selftest records this superposition as plumbing, not as an empirical result); sum_s m~_s sigma_s == s holds per light and against sum_l s_l, and against the
native multi-light s only up to the native s additivity (last_source_info['native_s_additivity']). S == 1: sigma == s unchanged.
The old behaviour is source(..., multi_light='combined') (comparison only). Single-light calls are unchanged.

Single-light item convention: every per-light quantity of an item (s, sigma, probe targets f2 / fh / fhF, sidecar) is computed in a
scene that contains ONLY that light; the item's other emitter spheres are absent, also as occluders and as visible black spheres. The
multi-light tagged reference (reference_tagged with the configuration's lights) contains all emitter spheres. A sum of per-light items
therefore differs from the multi-light scene by the occlusion / visibility of the other emitter spheres (convention, not an estimator
error).

Training targets (ownership rule, plan 7.3): probe estimator with the ORIGINAL ECRO rules (pt86 probe / tracer_d01.render_b: NEE with
weight 1 at every non-delta vertex hit from the front with the light on the front side, opaque shadow rays, no emission at hits,
BSDF continuation on the front side only) PLUS: any path segment meeting the optical object terminates the path (continuations end
at the object; the object occludes NEE shadow rays). Probe sampling = pt114a.field_components (uniform point of patch, uniform
direction w in outgoing bin, observer ray from p + 2e-3 w hitting p; valid if the hit is within 1 mm). Probe event j: NEE at the
j-th vertex (j = 1 is the probe point, no NEE). f2 = event 2; fh = events 3..5; fhF = events 3..K*-1 (full depth, K* = 96 camera
events as WL114A); count = valid probes. One single-light scene per light (D01 Stage C lighttab convention: the other lights of the
item are absent, see 'Single-light item convention' above). The pointwise sidecar is the first side_spp probes per (patch, bin) of
the SAME f2 run (seed half 0): a subset of the training target run, not an independent estimate.

Tagged physical reference: the tracer_d01 Q estimator (Ctx._walk_with_thr, copied with an added Beer factor exp(-sigma_a t) on
segments inside a tinted domain; for clear domains the arithmetic is identical and parity with tracer_d01.Ctx.camera is a selftest),
with per-contribution tags: R0 events (every opaque scattering and every dielectric interface interaction is one event; tracer ev0),
dmed (path touched the domain), light-side family REACH / UNREACH (vertex before the light non-delta / delta), and a domain family for
dmed paths: CAM (first camera vertex on the domain), LS (light reaches the last opaque vertex through the domain, or NEE at a domain
vertex), MID (domain only between opaque vertices). EMIT = emitter seen directly (0 events). Under strict R0, camera -> delta chain
-> emitter (tracer EMITVIS with >= 1 vertex) is an m-event dmed UNREACH CAM contribution; it is also reported in the EMITVIS_chain
buckets (subset, by event class) so that the tracer's EMITVIS bucket maps exactly: EMITVIS = EMIT + sum(EMITVIS_chain).
Optional visit split (reference_tagged(..., split=True), an ADDITIONAL output; TAG_NAMES and the main output are unchanged): every
tag split by the number of optical-domain visits along the camera path (SPLIT_VIS: 0, 1, 2, >= 3; a visit = a maximal run of
consecutive domain vertices) x the number of room (opaque) scattering vertices before the first domain visit (SPLIT_ROOM: 0, 1, >= 2;
for a path without a domain visit: all its opaque vertices so far). The split of each tag sums to the tag (float32 accumulation).

CLI:
  python d01_132.py --selftest                       -> results/int132/dev/d01_132_selftest.json
  python d01_132.py gen --root R --split train --items 0:8 [--spp 64] [--halves 1] [--kstar 96] [--side-spp 16] [--kinds ...]
  python d01_132.py relation --fx SPH [--out PATH]   (fixture placement; train132.save_relation format)
  python d01_132.py reference --fx SPH --res 64 --spp 64 --out PATH.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('D01_LOOP_RECORD', '0')          # local RTX 5080 (tracer_d01.py:35-41); must precede the tracer import

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _d in (HERE, REPO / 'experiments' / 'ecro_d01', REPO / 'experiments' / 'ecro_opt128'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import core132 as CORE  # noqa: E402
import common_d01 as C  # noqa: E402
import tracer_d01 as TD  # noqa: E402  (sets the Mitsuba variant, LoopRecord from D01_LOOP_RECORD)
import optics128 as O  # noqa: E402  (imports geom121; torch float64 analytic domains)
import scene128 as S8  # noqa: E402  (Placement, prism_rigid, domain_in_room)
try:
    import train132 as TR132  # noqa: E402  (save_relation / load_relation / GeoT)
except Exception:  # pragma: no cover
    TR132 = None

mi, dr = TD.mi, TD.dr
F, U, I32, B_ = mi.Float, mi.UInt32, mi.Int32, mi.Bool
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

NB, NZ, NPHI, KAPPA, K = C.NB, C.NZ, C.NPHI, C.KAPPA, C.K
DOMEGA_BIN = TD.DOMEGA_BIN
NC = C.Layout({'object': C.none_cfg(), 'lights': []}).NRECT            # 576 carrier patches
KSTAR = 96
OUT_DEV = REPO / 'results' / 'int132' / 'dev'
MESH_DIR = REPO / 'results' / 'int132' / 'd01' / 'meshes'
KINDS = ('SPH', 'RSPH', 'SLAB', 'PRISM')
SIGMA_T1 = (0.4, 1.2, 3.0)            # scene130a.SIGMA_T1 (tinted spheres, WL130A)
SIGMA_T2 = (2.5, 1.0, 0.3)            # scene130a.SIGMA_T2
SEED132 = {'train': 1320401, 'val': 1320402, 'src': 1320403}           # config families (held-out geometry: val; held-out lights: src)
SPLIT_GEOM = {'train': 'train', 'val': 'val', 'src': 'train'}           # src = training geometries under new lights
GEN_SEED = {'train': 11, 'val': 12, 'src': 13}
Q_SIGMA = 256                         # functional-source quadrature points per patch (16 x 16 jittered strata), fixed (F2 fix)
SIGMA_SEED = 1320411                  # strata jitter: default_rng(SIGMA_SEED); light samples: TD.Rng(SIGMA_SEED + 1 family, chunk)
SIGMA_SEED_CONV = 1320421             # independent converged control estimate (selftest (c)), different points and light samples
SIGMA_SEED_REP = 1320531              # independent 256-point replicate of the main estimate (selftest (c) scale)
SIGMA_CHUNK_LANES = 1 << 21           # lanes per Mitsuba launch of the sigma quadrature (patches per launch fixed from it)
SPLIT_VIS = ('V0', 'V1', 'V2', 'V3+')       # optical-domain visits along the camera path
SPLIT_ROOM = ('R0', 'R1', 'R2+')            # room (opaque) vertices before the first domain visit
NSPLIT = len(SPLIT_VIS) * len(SPLIT_ROOM)   # 12, sub index = vis * 3 + room
MULTI_LIGHT_RULE = ('owner-designer decision 2026-12-14 (WL132 design owner): the functional source of a multi-light configuration '
                    'is DEFINED as sum_l sigma_l, each sigma_l rescaled to its own per-light native s_l (sigma_hat_l and s_l in the '
                    'configuration geometry with only light l emitting, the other emitter spheres at zero radiance); the native s of '
                    'the configuration stays the native multi-light estimate. sigma is then additive in the lights to float rounding; '
                    'sum_s m~_s sigma_s == s holds per light and against sum_l s_l, and against the native multi-light s only up to '
                    'the native s additivity (reported in last_source_info). S == 1 keeps sigma == s (native scalar contract).')
CODE_FILES = ('experiments/ecro_int132/d01_132.py', 'experiments/ecro_int132/core132.py', 'experiments/ecro_int132/IFACE132.md',
              'experiments/ecro_d01/tracer_d01.py', 'experiments/ecro_d01/common_d01.py', 'experiments/ecro_opt128/optics128.py',
              'experiments/ecro_opt128/scene128.py', 'experiments/ecro_opt128/mitsuba_check128.py', 'experiments/ecro_opt128/render128.py',
              'experiments/ecro_int132/train132.py')
COPIED = {'Ctx132.__init__': 'tracer_d01.Ctx.__init__ (scene from scene_dict132)',
          'scene_dict132': 'render128.scene_dict128 (prism OBJ, interior medium) + scene130a.scene_dict_ml (tinted sphere medium)',
          'tracer_cfg': 'render128.cfg_of (prism mesh written under results/int132/d01/meshes)',
          'walk_tagged': 'tracer_d01.Ctx._walk_with_thr (+ Beer factor inside tinted domains, + CAM / LS tag state, + visit / room counters)',
          'source / relation': 'tracer_d01.Ctx.source / state_rays (carrier-only draws, + domain flag, origins, ends, functional hats); '
                               'sigma: own 256-point stratified quadrature with the same emitter-sampling code (F2 fix)',
          'probe walk': 'pt114a.field_components sampling + tracer_d01.render_b rules (+ domain termination)'}


def code_manifest():
    out = {}
    for rel in CODE_FILES:
        p = REPO / rel
        out[rel] = CORE.sha256_file(p) if p.exists() else None
    return out


def stack_info():
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'mitsuba': mi.__version__, 'drjit': dr.__version__,
            'variant': mi.variant(), 'loop_record': os.environ.get('D01_LOOP_RECORD'),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def drjit_device_mem():
    """(used, peak) MiB of the Dr.Jit device allocator, parsed from dr.whos_str()."""
    s = dr.whos_str()
    for line in s.splitlines():
        if line.strip().startswith('- device'):
            try:
                rhs = line.split(':', 1)[1]
                used = rhs.split('/')[0].strip(); peak = rhs.split('peak:')[1].split(')')[0].strip()
                return _mib(used), _mib(peak)
            except Exception:
                return None, None
    return None, None


def _mib(s):
    v, u = s.split()
    return float(v) * {'B': 2 ** -20, 'KiB': 2 ** -10, 'MiB': 1.0, 'GiB': 1024.0}[u]


# ====================================================================================================================== configurations
def domain_of(fx):
    """Optical domain (object-local) of a fixture kind (optics128 / scene130a definitions)."""
    if fx in ('SPH', 'RSPH', 'SLAB', 'PRISM'):
        return O.domain_by_name(fx)
    if fx in ('TSPH', 'TSPH2', 'RTSPH'):
        alpha = O.RSPH_ALPHA if fx == 'RTSPH' else 0.0
        sig = SIGMA_T2 if fx == 'TSPH2' else SIGMA_T1
        return O.Domain(fx, [('ball', (0, 0, 0), O.R_SPH)], sigma_a=sig, alpha=alpha, faces=['sphere'])
    raise KeyError(fx)


def per_light_lights(lights, i):
    """The configuration's light list with every light but i at zero radiance (same spheres, same order: MULTI_LIGHT_RULE)."""
    return [l if j == i else S8.light(l['pos'], 0.0) for j, l in enumerate(lights)]


def make_config(name, fx, R, t, lights, room='plain'):
    return {'name': name, 'fx': fx, 'R': None if R is None else np.asarray(R, np.float64).round(15).tolist(),
            't': [float(v) for v in t], 'lights': [S8.light(l['pos'], l['L']) for l in lights], 'room': room}


def fixture_config(fx, moved=False, lights=None):
    """Primary WL130 / WL130A placements (scene128.placement / scene130a.placement) with the FIX light by default."""
    lights = lights or [S8.FIX_LIGHT]
    if fx == 'NONE':
        return make_config('NONE', 'NONE', None, [0.0, -10.0, 0.0], lights)
    if fx in ('SLAB', 'PRISM'):
        pl = S8.placement(fx, 'moved' if moved else None)
        return make_config(fx + ('_moved' if moved else ''), fx, pl.rigid.R, pl.rigid.t, lights)
    c = C.FIX_SPHERE_C_MOVED if moved else C.FIX_SPHERE_C
    return make_config(fx + ('_moved' if moved else ''), fx, None, c, lights)


def placement_of(cfg):
    if cfg['fx'] == 'NONE':
        return None
    return S8.Placement(cfg['fx'], domain_of(cfg['fx']), O.Rigid(cfg['R'], cfg['t']))


def prism_mesh_world(pl):
    import mitsuba_check128 as MC          # imported unchanged (sets LoopRecord False: identical to D01_LOOP_RECORD=0)
    return MC.prism_mesh_world(pl)


def tracer_cfg(cfg):
    """tracer_d01 configuration {'object', 'lights'} of a WL132 D01 configuration (render128.cfg_of semantics)."""
    fx = cfg['fx']; lights = cfg['lights']
    if fx == 'NONE':
        return {'object': C.none_cfg(), 'lights': lights}
    pl = placement_of(cfg); d = pl.dom
    sig = d.sigma_a.cpu().numpy().tolist()
    if fx in ('SPH', 'RSPH', 'TSPH', 'TSPH2', 'RTSPH'):
        obj = {'shape': 'sphere', 'kind': 'rough' if d.alpha > 0 else 'diel', 'c': pl.rigid.t.tolist()}
        if max(sig) > 0:
            obj['sigma_a'] = sig
    elif fx == 'SLAB':
        R = pl.rigid.R
        yaw = math.atan2(R[0, 2], R[0, 0])
        assert np.allclose(R, O.rot_y(yaw), atol=1e-12), 'SLAB placements are yaw-only (tracer_d01 slab)'
        obj = {'shape': 'slab', 'kind': 'diel', 'c': pl.rigid.t.tolist(), 'yaw': yaw}
    elif fx == 'PRISM':
        V, Tr = prism_mesh_world(pl)
        MESH_DIR.mkdir(parents=True, exist_ok=True)
        fn = MESH_DIR / f'prism_{S8.sha_obj(pl.ident())}.obj'
        if not fn.exists():
            tmp = fn.with_suffix('.tmp')
            with open(tmp, 'w') as fh:
                for v in V:
                    fh.write(f'v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}\n')
                for a, b, c in Tr:
                    fh.write(f'f {a + 1} {b + 1} {c + 1}\n')
            os.replace(tmp, fn)
        obj = {'shape': 'prism', 'kind': 'diel', 'c': pl.rigid.t.tolist(), 'mesh': str(fn), 'sigma_a': sig}
    else:
        raise KeyError(fx)
    return {'object': obj, 'lights': lights}


def scene_dict132(tcfg, cam='V0', res=64):
    """tracer_d01.scene_dict (unchanged) + prism OBJ (render128.scene_dict128) + interior absorbing medium of tinted domains
    (scene130a.scene_dict_ml); the medium only matters for native Mitsuba volpath renders (our walks apply Beer themselves)."""
    o = tcfg['object']
    if o['shape'] == 'prism':
        tmp = dict(tcfg); tmp['object'] = C.none_cfg()
        d = TD.scene_dict(tmp, cam, res, 1, 0, None)
        d['object'] = {'type': 'obj', 'filename': o['mesh'], 'face_normals': True, 'bsdf': TD.material('diel')}
    else:
        d = TD.scene_dict(tcfg, cam, res, 1, 0, None)
    sig = o.get('sigma_a')
    if sig is not None and max(sig) > 0:
        d['object']['interior'] = {'type': 'homogeneous', 'sigma_t': {'type': 'rgb', 'value': [x / max(sig) for x in sig]},
                                   'scale': max(sig), 'albedo': 0.0}
    return d


def _min_dist_to_domain(pl, p, n=20000):
    pts = pl.world_points(n).cpu().numpy()
    return float(np.linalg.norm(pts - np.asarray(p)[None], axis=1).min())


def sample_config(split, index, kinds=KINDS, n_lights=4, light_clear=0.5, max_tries=1000):
    """D01 sampling rule generalised to the WL130 domains. Kind = kinds[index % len(kinds)] (balanced); placement:
      sphere kinds: centre uniform in common_d01.SPHERE_BOX (the WL119A rule);
      SLAB: centre x, z in SPHERE_BOX, y uniform [0.33, 0.80], yaw uniform [0, pi) (WL128 SLAB orientation family);
      PRISM: centre in SPHERE_BOX, scene128.prism_rigid oriented to an orientation light drawn with the placement (LIGHT_BOX), tilt
             0, yaw uniform [-30, 30] deg; for train / val that light is also the item's first light.
    The placement uses its own rng (seed family of the geometry split), the lights another (seed family of the split), so 'src'
    reproduces the training placement exactly.
    Lights: common_d01.LIGHT_BOX / L_RANGE (white), keep-out = boundary distance >= R_LIGHT + light_clear (for a sphere identical to
    the D01 centre rule |c - l| >= R_SPH + R_LIGHT + 0.5). Domain inside the room with 1 cm margin (scene128.domain_in_room).
    split 'src' reuses the training geometry of the same index with lights from its own seed family."""
    fam = SEED132[split]
    fx = kinds[index % len(kinds)]
    grng = np.random.default_rng([SEED132[SPLIT_GEOM[split]], index])      # placement only (src: the training placement)
    lrng = np.random.default_rng([fam, index, 7])                           # lights only
    clear = C.R_LIGHT + light_clear
    pl = None; l0 = None; R = None; t = None
    for _ in range(max_tries):
        c = np.array([grng.uniform(*C.SPHERE_BOX[a]) for a in 'xyz'])
        R = None
        if fx == 'SLAB':
            c[1] = grng.uniform(0.33, 0.80); R = O.rot_y(grng.uniform(0.0, math.pi))
        if fx == 'PRISM':
            yaw = grng.uniform(-30.0, 30.0)
            l0 = _draw_light(grng)                                          # orientation light (scene128.prism_rigid)
            pl = S8.Placement('PRISM', domain_of('PRISM'), S8.prism_rigid(c, l0['pos'], 0.0, yaw))
            R, t = pl.rigid.R, pl.rigid.t
            if _min_dist_to_domain(pl, l0['pos']) < clear:
                continue
        elif fx == 'NONE':
            pl, t = None, c
        else:
            t = c
            pl = S8.Placement(fx, domain_of(fx), O.Rigid(R, t))
        if pl is not None and not S8.domain_in_room(pl, 0.01):
            continue
        break
    else:
        raise RuntimeError('sample_config: no valid placement')
    lights = [l0] if (fx == 'PRISM' and split != 'src') else []
    tries = 0
    while len(lights) < n_lights:
        tries += 1
        if tries > max_tries:
            raise RuntimeError('sample_config: no valid lights')
        l = _draw_light(lrng)
        if pl is None or _min_dist_to_domain(pl, l['pos']) >= clear:
            lights.append(l)
    return make_config(f'{split}_{index:04d}_{fx}', fx, R, t, lights)


def _draw_light(rng):
    p = np.array([rng.uniform(*C.LIGHT_BOX[a]) for a in 'xyz'])
    return S8.light(p, float(rng.uniform(*C.L_RANGE)))


# ====================================================================================================================== tracer context
class Ctx132(TD.Ctx):
    """tracer_d01.Ctx with the WL132 scene dictionary (prism mesh, tinted media). Every tracer_d01.Ctx method is inherited unchanged."""

    def __init__(self, cfg132, cam='V0', res=64):          # copy of tracer_d01.Ctx.__init__ with scene_dict132
        tcfg = tracer_cfg(cfg132)
        self.cfg132 = cfg132
        self.cfg = tcfg; self.cam = cam; self.res = res
        self.scene = mi.load_dict(scene_dict132(tcfg, cam, res))
        self.L = C.Layout(tcfg)
        ptr = {s.id(): s for s in self.scene.shapes()}
        self.rect_ptrs = [mi.ShapePtr(ptr[r[0]]) for r in C.rects()]
        self.has_obj = 'object' in ptr
        self.obj = mi.ShapePtr(ptr['object'] if self.has_obj else ptr['floor'])
        self.obj_diel = self.has_obj and tcfg['object']['kind'] in ('diel', 'rough', 'match')
        self.obj_sphere = tcfg['object']['shape'] == 'sphere'
        self.PTB = F(self.L.ptb().ravel())
        self.RT = F(self.L.rect_table().ravel())
        self.CB = U(self.L.CBASE.astype(np.uint32)); self.CL = U(self.L.CLEV.astype(np.uint32))
        self.ALB = F(np.array([C.ALBEDO.get(m, (0, 0, 0)) for m in range(C.NMAT)], np.float32).ravel())
        self.SC = mi.Point3f(*[float(v) for v in self.L.SC])
        self.sensor = self.scene.sensors()[0] if self.scene.sensors() else None
        sig = tcfg['object'].get('sigma_a')
        self.sigma = [float(v) for v in sig] if (sig is not None and self.has_obj and max(sig) > 0) else None
        assert self.L.NRECT == NC and np.array_equal(self.L.PRECT[:NC] >= 0, np.ones(NC, bool)), 'carrier index map'

    def on_domain(self, si, active):
        return active & si.is_valid() & dr.eq(si.shape, self.obj) & B_(bool(self.has_obj))

    # ------------------------------------------------------------------------------------------------ tagged Q walk (copy)
    def walk_tagged(self, sampler, ray, st, on_contrib, on_vertex=None, maxd=TD.MAXD):
        """tracer_d01.Ctx._walk_with_thr (same RNG consumption and arithmetic) + Beer factor exp(-sigma_a t) on segments that end at
        the domain from inside (convex closed domain: such a segment ran inside the medium) when the domain is tinted, + tag state:
        st['camdom'] (first vertex on the domain), st['dso'] (domain vertex since the last opaque vertex), st['nvis'] (number of
        domain visits so far: a visit starts at a domain vertex whose predecessor vertex is not on the domain), st['nroom'] (opaque
        scattering vertices before the first domain visit; without a visit: all opaque vertices so far). The counters change no
        arithmetic and no RNG consumption."""
        scene = self.scene; ctx = mi.BSDFContext(); active = B_(True); thr = mi.Spectrum(1.0)
        st.setdefault('camdom', B_(False)); st.setdefault('dso', B_(False))
        st.setdefault('nvis', U(0)); st.setdefault('nroom', U(0))
        sig = mi.Color3f(*self.sigma) if self.sigma is not None else None
        for depth in range(maxd):
            si = scene.ray_intersect(ray, active)
            if sig is not None:
                inside = active & si.is_valid() & dr.eq(si.shape, self.obj) & (dr.dot(si.n, ray.d) > 0)
                thr = dr.select(inside, thr * dr.exp(-sig * si.t), thr)
            em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
            ds = mi.DirectionSample3f(scene, si, st['prev_si'])
            pdf_l = scene.pdf_emitter_direction(st['prev_si'], ds, ~st['prev_delta'] & ~st['first'])
            w_b = dr.select(st['prev_delta'] | st['first'], 1.0, st['prev_pdf'] / dr.maximum(st['prev_pdf'] + pdf_l, 1e-30))
            on_contrib(thr * em.eval(si, hit_em) * w_b, st['prev_delta'], st, hit_em, True)
            active &= si.is_valid() & ~hit_em
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            on_obj = dr.eq(si.shape, self.obj) & self.obj_diel
            front = si.wi.z > 1e-6
            merge1 = is_delta & on_obj & st['prev_obj_delta']
            mergex = on_obj & st['prev_obj']
            st['ev0'] = dr.select(active, st['ev0'] + 1, st['ev0'])
            st['ev1'] = dr.select(active & ~merge1, st['ev1'] + 1, st['ev1'])
            st['ev1x'] = dr.select(active & ~mergex, st['ev1x'] + 1, st['ev1x'])
            cls = dr.select(~on_obj, U(1), dr.select(front, U(2), U(3)))
            for key, evk, newv in (('a0', 'ev0', active), ('a1', 'ev1', active & ~merge1), ('a1x', 'ev1x', active & ~mergex)):
                st[key] = dr.select(newv & dr.eq(st[evk], 2), cls, st[key])
            st['dmed'] = st['dmed'] | (active & on_obj)
            st['nvis'] = dr.select(active & on_obj & ~st['prev_obj'], st['nvis'] + 1, st['nvis'])
            st['nroom'] = dr.select(active & ~on_obj & dr.eq(st['nvis'], 0), st['nroom'] + 1, st['nroom'])
            st['camdom'] = dr.select(active & dr.eq(st['ev0'], 1), on_obj, st['camdom'])
            st['dso'] = dr.select(active, on_obj, st['dso'])
            if on_vertex is not None:
                st['thr'] = thr
                on_vertex(si, ray, st, active & ~merge1, active)
            act_nee = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
            wo_l = si.to_local(dsn.d)
            fv, pdf_b = bsdf.eval_pdf(ctx, si, wo_l, act_nee)
            w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
            nee_front = front & (wo_l.z > 1e-6)
            on_contrib(thr * fv * emw * w_l, B_(False), st, act_nee & (dsn.pdf > 0), False, nee_front)
            bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.0))
            st['bcov'] = st['bcov'] & front & (bs.wo.z > 1e-6)
            st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False)
            st['prev_obj_delta'] = sd & on_obj; st['prev_obj'] = on_obj
            st['all_delta'] = st['all_delta'] & sd
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, st['ev0'], st['ev1'], st['ev1x'], st['a0'], st['a1'], st['a1x'], st['dmed'], st['bcov'],
                        st['prev_si'], st['prev_pdf'], st['prev_delta'], st['prev_obj_delta'], st['prev_obj'], st['all_delta'],
                        st['camdom'], st['dso'], st['nvis'], st['nroom'])
            dr.eval()
            if not dr.any(active):
                break


# ====================================================================================================================== reference tags
TAG_NAMES = ['TOTAL', 'EMIT']
for _e in ('E1', 'E2', 'HIGH'):
    TAG_NAMES += [f'{_e}_opq_REACH', f'{_e}_opq_UNREACH']
    for _f in ('CAM', 'LS', 'MID'):
        TAG_NAMES += [f'{_e}_dom_{_f}_REACH', f'{_e}_dom_{_f}_UNREACH']
TAG_NAMES += ['EMITVIS_chain_E1', 'EMITVIS_chain_E2', 'EMITVIS_chain_HIGH']
NTAG = len(TAG_NAMES)                 # 29
CLASS_TAGS = list(range(1, 26))       # EMIT + 24 event / domain / family classes: their sum is TOTAL (closure)
CHAIN0 = 26


def tag_index(e, dmed, famdom, un):
    """Python reference of the bucket layout used in reference_tagged (e in 1..3)."""
    return 2 + (e - 1) * 8 + ((2 + famdom * 2 + un) if dmed else un)


# ====================================================================================================================== backend
class D01Backend:
    """IFACE132 scene backend for the D01 mixed scene (one configuration = room + one optical domain + lights)."""

    def __init__(self, config, cam='V0', res=64, relation_seed=86001):
        self.cfg = config
        self.pl = placement_of(config)
        self.cam, self.res, self.relation_seed = cam, res, relation_seed
        self.ctx = Ctx132(config, cam, res)
        self.L = self.ctx.L
        self.N = NC
        self.carrier_index = np.arange(NC)                         # carrier i == tracer Layout patch i
        self._ctx_cache = {digest(config['lights']): self.ctx}
        self._rel_cache = {}
        self._charts = {}

    # ------------------------------------------------------------------------------------------------ geometry
    def index_map(self):
        L = self.L
        return {'carrier_N': NC, 'layout_N': int(L.N), 'map': 'identity on [0, %d)' % NC,
                'excluded_layout_ids': list(range(NC, int(L.N))), 'rect_names': [r[0] for r in C.rects()],
                'rect_base': [int(b) for b in L.RBASE], 'rect_grid': [[int(r[6]), int(r[7])] for r in C.rects()]}

    def geo(self):
        L = self.L; s = slice(0, NC)
        return {'cen': L.PC[s].astype(np.float32), 'nrm': L.PN[s].astype(np.float32), 'tan': L.PT[s].astype(np.float32),
                'area': L.PAREA[s].astype(np.float32), 'mat': L.PMAT[s].astype(np.int64)}

    def mat_rows(self):
        return np.stack([C.mat_row(m) for m in range(C.NMAT)]).astype(np.float32)

    def chart(self, basis=CORE.Basis(), grid=64):
        key = (basis, grid)
        if key in self._charts:
            return self._charts[key]
        L = self.L; s = slice(0, NC)
        eu = np.linalg.norm(L.PE1[s], axis=1); ev = np.linalg.norm(L.PE2[s], axis=1)
        ch = CORE.Chart(L.PC[s].astype(np.float64), L.PT[s].astype(np.float64), L.PB[s].astype(np.float64),
                        np.stack([-eu / 2, -ev / 2], 1), np.stack([eu / 2, ev / 2], 1), basis=basis)
        pid, p = self.grid_points(grid)
        ch.set_mass(pid, p, NC)
        # Active-node rule (core132.M_MIN): every rectangle node has mass >= 1/16 > M_MIN, so h~ == h and m~ == m
        # here and the direct h / mass deposits below equal Chart.deposit exactly.  Guard it.
        assert bool(np.all(ch.active)), 'D01 rectangle chart has an inactive node (active-node rule would change deposits)'
        ch.mass_rule = {'samples': 'midpoint grid', 'grid': grid, 'seed': None, 'm_min': ch.m_min, 'all_active': True}
        self._charts[key] = ch
        return ch

    def grid_points(self, g):
        L = self.L
        a = (np.arange(g) + 0.5) / g
        A, Bv = np.meshgrid(a, a, indexing='ij')
        A = A.ravel(); Bv = Bv.ravel()
        pid = np.repeat(np.arange(NC), g * g)
        p = L.PO[pid] + np.tile(A, NC)[:, None] * L.PE1[pid] + np.tile(Bv, NC)[:, None] * L.PE2[pid]
        return pid, p

    def surface_point(self, pid, a, b):
        L = self.L
        return L.PO[pid] + np.asarray(a, np.float64)[:, None] * L.PE1[pid] + np.asarray(b, np.float64)[:, None] * L.PE2[pid]

    def revision(self):
        L = self.L
        h = hashlib.sha256()
        for x in (L.PC[:NC], L.PN[:NC], L.PT[:NC], L.PAREA[:NC], L.PMAT[:NC]):
            h.update(np.ascontiguousarray(np.asarray(x, np.float64)).tobytes())
        dom = self.pl.ident() if self.pl is not None else None
        return {'geometry': h.hexdigest()[:16] + ':' + digest(dom), 'carrier': h.hexdigest()[:16], 'source': digest(self.cfg['lights']),
                'domain': digest(dom), 'camera': digest({'cam': self.cam, 'res': self.res, 'spec': TD.C.CAMERAS[self.cam]}),
                'relation_seed': self.relation_seed}

    def _ctx_for(self, lights):
        key = digest(lights)
        if key not in self._ctx_cache:
            cfg = dict(self.cfg); cfg['lights'] = lights
            self._ctx_cache[key] = Ctx132(cfg, self.cam, self.res)
        return self._ctx_cache[key]

    # ------------------------------------------------------------------------------------------------ relation
    def trace_relation(self, kappa=KAPPA, seed=None, parity_layout=False):
        """Raw per-ray records (numpy). Draw rule: tracer_d01.state_rays (default_rng(seed).random((4, n_layout * K))) restricted to
        the carrier rays; n_layout = 576 (default) or the tracer's Layout size (parity_layout)."""
        seed = self.relation_seed if seed is None else seed
        ctx = self.ctx; Kk = NB * kappa
        nl = ctx.L.N if parity_layout else NC
        rs = np.random.default_rng(seed)
        us = rs.random((4, nl * Kk)).astype(np.float32)[:, :NC * Kk]
        ri = dr.arange(U, NC * Kk); pid = ri // Kk; k = ri % Kk
        p, nn = ctx.patch_point(pid, F(us[0]), F(us[1]))
        t, bv, n = ctx.frame(pid)
        wl = ctx.dir_in_bin(k // kappa, F(us[2]), F(us[3]))
        w = t * wl.x + bv * wl.y + n * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
        em = si.emitter(ctx.scene, ok)
        valid = ok & si.is_valid()
        is_em = valid & dr.neq(em, None)
        on_obj = ctx.on_domain(si, valid)
        front = dr.dot(si.n, -w) > 1e-6
        ph, bh, _ = ctx.locate(si, -w)
        hit = dr.select(valid & ~is_em & ~on_obj & front & (ph >= 0) & (ph < NC), ph, I32(-1))
        tt = dr.select(valid, si.t, 30.0)
        e = o + w * tt
        vals = [hit, bh, wl.z, o.x, o.y, o.z, e.x, e.y, e.z, w.x, w.y, w.z, si.p.x, si.p.y, si.p.z, on_obj, is_em, ok]
        dr.eval(*vals); dr.sync_thread()
        a = [np.asarray(v) for v in vals]
        return {'hit': a[0].astype(np.int64), 'dbin': a[1].astype(np.int64), 'cz': a[2].astype(np.float32),
                'org': np.stack(a[3:6], 1).astype(np.float32), 'end': np.stack(a[6:9], 1).astype(np.float32),
                'w': np.stack(a[9:12], 1).astype(np.float64), 'phit': np.stack(a[12:15], 1).astype(np.float64),
                'domain': a[15].astype(bool), 'emitter': a[16].astype(bool), 'ok': a[17].astype(bool),
                'ua': us[0].astype(np.float64), 'ub': us[1].astype(np.float64), 'kappa': kappa, 'K': Kk, 'seed': seed,
                'parity_layout': parity_layout}

    def relation(self, basis=CORE.Basis(), dev='cpu', kind='native', kappa_dense=32, seed=None, parity_layout=False, save=None):
        """core132.Relation (receiver-major) with hr / hs / ga for `basis`, domain flags, and extra attributes org / end / emitter /
        rw_ray / raw. kind 'dense': kappa_dense rays per bin with the same measure (diagnostic capacity control)."""
        kappa = KAPPA if kind == 'native' else int(kappa_dense)
        key = (basis, kind, kappa, seed, parity_layout)
        if key not in self._rel_cache:
            self._rel_cache[key] = self._build_relation(basis, kappa, seed, parity_layout)
        rel_cpu, extra = self._rel_cache[key]
        rel = rel_cpu.to(dev)
        for k_, v in extra.items():
            setattr(rel, k_, v)
        if save:
            self.save_relation(save, rel, basis)
        return rel

    def _build_relation(self, basis, kappa, seed, parity_layout):
        raw = self.trace_relation(kappa, seed, parity_layout)
        Kk = raw['K']; NK = NC * Kk
        ch = self.chart(basis)
        pid = np.repeat(np.arange(NC), Kk)
        hit, dbin = raw['hit'], raw['dbin']
        okh = hit >= 0
        # receiver deposit weights at the ray origin's surface point (chart of the receiver)
        po = self.surface_point(pid, raw['ua'], raw['ub'])
        uo, vo = ch.uv(pid, po)
        hr = (basis.spatial(torch.as_tensor(uo), torch.as_tensor(vo)).double() / torch.as_tensor(ch.mass[pid])).float()
        # sender hats at the hit chart point and the within-bin coordinates of -w in the hit frame (relative to the stored dbin)
        j = np.where(okh, hit, 0)
        uh, vh = ch.uv(j, raw['phit'])
        oob = okh & ((uh < -1e-4) | (uh > 1 + 1e-4) | (vh < -1e-4) | (vh > 1 + 1e-4))
        hs = basis.spatial(torch.as_tensor(np.clip(uh, 0, 1)), torch.as_tensor(np.clip(vh, 0, 1))).float()
        L = self.L
        d = -raw['w']
        x = (d * L.PT[j]).sum(1); y = (d * L.PB[j]).sum(1); z = (d * L.PN[j]).sum(1)
        tz, tp, bmis = within_bin(x, y, z, dbin)
        ga = basis.angular(torch.as_tensor(tz), torch.as_tensor(tp)).float()
        m = torch.as_tensor(okh)
        hs[~m] = 0.0; ga[~m] = 0.0
        rw = torch.as_tensor(raw['cz']) * (DOMEGA_BIN / kappa)          # model_d01.GeoState arithmetic (float32)
        rel = CORE.Relation(NC, Kk, kappa, torch.as_tensor(hit).long(), torch.as_tensor(np.where(okh, dbin, 0)).long(), rw,
                            torch.as_tensor(raw['domain']), hr, hs, ga,
                            CORE.Prov(producer='d01_132.relation', representation='relation', revisions=self.revision(),
                                      note=f'kappa {kappa} seed {raw["seed"]} parity_layout {parity_layout} basis {basis}'))
        extra = {'org': torch.as_tensor(raw['org']), 'end': torch.as_tensor(raw['end']), 'emitter': torch.as_tensor(raw['emitter']),
                 'rw_ray': rw.view(NC, Kk), 'raw_dbin': torch.as_tensor(dbin), 'stats': {
                     'rays': int(NK), 'hit': int(okh.sum()), 'domain': int(raw['domain'].sum()), 'emitter': int(raw['emitter'].sum()),
                     'below_horizon': int((~raw['ok']).sum()), 'none_or_backface': int(NK - okh.sum() - raw['domain'].sum() - raw['emitter'].sum()),
                     'hit_chart_out_of_box_1e-4': int(oob.sum()), 'dbin_recompute_mismatch': int((bmis & okh).sum())}}
        return rel, extra

    def save_relation(self, path, rel, basis):
        assert TR132 is not None, 'train132 not importable'
        g = self.geo()
        dig = TR132.save_relation(path, scene='d01:' + self.cfg['name'], N=NC, K=rel.K, kappa=rel.kappa, hit=rel.hit.cpu(),
                                  dbin=rel.dbin.cpu(), rw=rel.rw.cpu(), geo=g, mass=self.chart(basis).mass, hr=rel.hr.cpu(),
                                  hs=rel.hs.cpu(), ga=rel.ga.cpu(), domain=rel.domain.cpu(), rw_ray=rel.rw_ray.cpu(), active=self.chart(basis).active,
                                  mat_rows=self.mat_rows(), basis=(basis.su, basis.sv, basis.az, basis.ap), revision=self.revision(),
                                  prov=rel.prov, meta={'config': self.cfg, 'index_map': self.index_map(), 'stats': rel.stats,
                                                       'code': code_manifest(), 'stack': stack_info()})
        seg = Path(str(path).replace('.pt', '_seg.npz'))
        np.savez_compressed(seg, org=rel.org.numpy(), end=rel.end.numpy(), domain=rel.domain.cpu().numpy(),
                            emitter=rel.emitter.numpy(), digest=dig)
        return dig

    def geostate(self, dev='cpu', basis=CORE.SCALAR):
        rel = self.relation(basis, dev)
        g = self.geo()
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
        args = (NC, rel.K, t(g['cen']), t(g['nrm']), t(g['tan']), t(g['area']), t(g['mat'], torch.long), rel.hit, rel.dbin,
                rel.rw_ray.to(dev))
        return TR132.GeoT(*args) if TR132 is not None else _GeoT(*args)

    # ------------------------------------------------------------------------------------------------ source
    def source(self, lights=None, basis=CORE.Basis(), psrc=C.PSRC, light_samples=64, seed=1, parity_layout=False,
               sigma_rule='hat_area', q_sigma=Q_SIGMA, sigma_seed=SIGMA_SEED, multi_light='per_light'):
        """(s [N, 64, 3], sigma [N, S, 64, 3]) float32 for the scene with exactly `lights` (default: the configuration's lights).
        s: native rule (psrc fixed points, default_rng(1301), light_samples NEE samples, sampler seed `seed`), bitwise = tracer_d01.
        sigma (sigma_rule 'hat_area', default): own q_sigma-point stratified quadrature, ratio estimator, rescaled per (patch, bin,
        channel) to sum_s m~_s sigma_s == s (module docstring); 'native_points': the old defective rule (comparison only).
        Several lights with S > 1 and 'hat_area' (multi_light 'per_light', default; owner-designer rule 2026-12-14): sigma is DEFINED
        as the sum over the lights of the per-light sigma, each rescaled to its own per-light native s (MULTI_LIGHT_RULE); s stays the
        native multi-light estimate. multi_light 'combined' = the pre-rule behaviour (one rescale of the combined field; comparison
        only). Counts, identity and cost of the call: self.last_source_info."""
        t_call = time.perf_counter()
        lights = self.cfg['lights'] if lights is None else lights
        if len(lights) > 1 and basis.S > 1 and sigma_rule == 'hat_area':
            if multi_light == 'per_light':
                return self._source_multi(lights, basis, psrc, light_samples, seed, parity_layout, q_sigma, sigma_seed)
            assert multi_light == 'combined', multi_light
        s = self._source_native(lights, psrc, light_samples, seed, parity_layout)
        t_s = time.perf_counter() - t_call
        ch = self.chart(basis)
        t1 = time.perf_counter()
        info = {'rule': sigma_rule, 'S': basis.S, 'native': {'psrc': psrc, 'points_seed': 1301, 'light_samples': light_samples,
                                                             'seed': seed, 'parity_layout': parity_layout}}
        if basis.S == 1:
            sigma = s[:, None].copy()                     # the rescale rule reduces to sigma == s for S = 1 (exact)
            info['note'] = 'S = 1: sigma == s (rescale rule identity), no quadrature run'
        elif sigma_rule == 'native_points':
            sigma = self._sigma_native_points(lights, basis, psrc, light_samples, seed, parity_layout)
            info['note'] = 'OLD defective rule (sigma from the native points); comparison only'
        elif sigma_rule == 'hat_area':
            sh = self.sigma_hat(lights, basis, q=q_sigma, seed=sigma_seed, light_samples=light_samples)
            sig64, cnt = rescale_sigma(sh['sig_hat'], s, ch.mass)
            sigma = sig64.astype(np.float32)
            info.update(cnt)
            info['quadrature'] = sh['info']
        else:
            raise KeyError(sigma_rule)
        rec = np.einsum('ns,nsmc->nmc', ch.mass, sigma.astype(np.float64))
        info['identity_sum_m_sigma_vs_s_rel_max'] = _rel(rec, s) if np.abs(s).max() > 0 else float(np.abs(rec).max())
        if len(lights) > 1:
            info['multi_light'] = ('combined (comparison only: one rescale of the combined field)' if basis.S > 1 and
                                   sigma_rule == 'hat_area' else f'not applicable (S {basis.S}, rule {sigma_rule}): sigma == s rule')
        info['seconds_s'] = t_s
        info['seconds_sigma'] = time.perf_counter() - t1
        self.last_source_info = info
        return s, sigma.astype(np.float32)

    def _source_multi(self, lights, basis, psrc, light_samples, seed, parity_layout, q_sigma, sigma_seed):
        """Multi-light functional source (MULTI_LIGHT_RULE): s = native multi-light estimate (unchanged); sigma = sum_l sigma_l with
        sigma_l = rescale(sigma_hat_l, s_l), sigma_hat_l and s_l computed in the configuration geometry with only light l emitting
        (the other emitter spheres kept at zero radiance: geometry, occlusion, emitter selection and every RNG stream unchanged).
        A light with zero radiance contributes sigma_l = 0 (s_l == 0 -> sigma_l = 0 by the rescale rule; its quadrature is skipped)."""
        t_call = time.perf_counter()
        s = self._source_native(lights, psrc, light_samples, seed, parity_layout)
        t_s = time.perf_counter() - t_call
        ch = self.chart(basis)
        t1 = time.perf_counter()
        sig = np.zeros((NC, basis.S, NB, 3)); s_sum = np.zeros((NC, NB, 3)); per = []
        for i in range(len(lights)):
            li = per_light_lights(lights, i)
            s_i = self._source_native(li, psrc, light_samples, seed, parity_layout)
            row = {'light': i, 'L': list(lights[i]['L']), 's_sum': float(s_i.astype(np.float64).sum())}
            if np.any(np.asarray(lights[i]['L'], np.float64) != 0):
                sh = self.sigma_hat(li, basis, q=q_sigma, seed=sigma_seed, light_samples=light_samples)
                sig_i, cnt = rescale_sigma(sh['sig_hat'], s_i, ch.mass)
                row.update(cnt)
                rec_i = np.einsum('ns,nsmc->nmc', ch.mass, sig_i)
                row['identity_sum_m_sigma_l_vs_s_l_rel_max'] = _rel(rec_i, s_i) if np.abs(s_i).max() > 0 else float(np.abs(rec_i).max())
                sig += sig_i
            else:
                row['note'] = 'zero radiance: sigma_l = 0 (s_l = %g)' % row['s_sum']
                row['identity_sum_m_sigma_l_vs_s_l_rel_max'] = 0.0 if not np.any(s_i) else float('inf')
            s_sum += s_i.astype(np.float64)
            per.append(row)
        sigma = sig.astype(np.float32)
        rec = np.einsum('ns,nsmc->nmc', ch.mass, sigma.astype(np.float64))
        s64 = s.astype(np.float64)
        info = {'rule': 'hat_area', 'S': basis.S, 'multi_light': 'per_light', 'multi_light_rule': MULTI_LIGHT_RULE,
                'native': {'psrc': psrc, 'points_seed': 1301, 'light_samples': light_samples, 'seed': seed, 'parity_layout': parity_layout},
                'quadrature': {'q': q_sigma, 'points_seed': sigma_seed, 'light_seed_family': sigma_seed + 1, 'per_light': True},
                'per_light': per, 'cells': int(s.size),
                'fallback_broadcast_cells': int(sum(r.get('fallback_broadcast_cells', 0) for r in per)),
                'fallback_share_of_s': float(sum(r.get('fallback_share_of_s', 0.0) * r['s_sum'] for r in per) / max(float(s_sum.sum()), 1e-300)),
                's_zero_cells_with_sigma_hat_pos': int(sum(r.get('s_zero_cells_with_sigma_hat_pos', 0) for r in per)),
                'identity_sum_m_sigma_vs_s_rel_max': _rel(rec, s64) if np.abs(s64).max() > 0 else float(np.abs(rec).max()),
                'identity_sum_m_sigma_vs_sum_per_light_s_rel_max': _rel(rec, s_sum) if np.abs(s_sum).max() > 0 else float(np.abs(rec).max()),
                'native_s_additivity': {'sum_per_light_s_vs_s_rel_max': _rel(s_sum, s64) if np.abs(s64).max() > 0 else float(np.abs(s_sum).max()),
                                        'sum_per_light_s_vs_s_rel_l1': float(np.abs(s_sum - s64).sum() / max(np.abs(s64).sum(), 1e-300)),
                                        'note': 'the scalar contract sum_s m~_s sigma_s == s holds per light (to float rounding) and in '
                                                'sum against sum_l s_l; against the native multi-light s only up to this additivity'},
                'seconds_s': t_s, 'seconds_sigma': time.perf_counter() - t1}
        self.last_source_info = info
        return s, sigma

    def _source_native(self, lights, psrc=C.PSRC, light_samples=64, seed=1, parity_layout=False):
        """Native scalar source s [N, 64, 3] float32 (tracer_d01.Ctx.source arithmetic; unchanged code of the pre-F2 source)."""
        ctx = self._ctx_for(lights)
        nl = ctx.L.N if parity_layout else NC
        rs = np.random.default_rng(1301)
        up = rs.random((2, nl, psrc)).astype(np.float32)[:, :NC]
        lane_p = np.repeat(np.arange(NC * psrc), light_samples)
        pid = U((lane_p // psrc).astype(np.uint32))
        a = F(up[0].ravel()[lane_p]); b = F(up[1].ravel()[lane_p])
        p, nn = ctx.patch_point(pid, a, b)
        t, bv, n = ctx.frame(pid)
        si = dr.zeros(mi.SurfaceInteraction3f, len(lane_p))
        si.p = p; si.n = nn; si.sh_frame = mi.Frame3f(nn); si.wi = mi.Vector3f(0, 0, 1)
        sampler = TD.Rng(seed, len(lane_p))
        dsn, emw = ctx.scene.sample_emitter_direction(si, sampler.next_2d(), True, B_(True))
        cs = dr.dot(dsn.d, nn)
        ok = (cs > 1e-6) & (dsn.pdf > 0)
        e = dr.select(ok, emw * cs, 0.0)
        bn = ctx.bin_of(dr.dot(dsn.d, t), dr.dot(dsn.d, bv), dr.dot(dsn.d, n))
        slot = pid * C.NB + bn
        dr.eval(e, slot); dr.sync_thread()
        sl = np.asarray(slot).astype(np.int64)
        ev = np.stack([np.asarray(e[c], np.float64) for c in range(3)], 1)
        s = np.zeros((NC * NB, 3))
        for c in range(3):
            s[:, c] = np.bincount(sl, weights=ev[:, c], minlength=NC * NB)
        return (s / (psrc * light_samples)).reshape(NC, NB, 3).astype(np.float32)

    def point_irradiance(self, lights, pids, a, b, light_samples=64, seed=SIGMA_SEED + 1, chunk_lanes=SIGMA_CHUNK_LANES):
        """Per-point NEE irradiance by incident bin E [P, q, 64, 3] float64 at chart points (a, b) [P, q] (float32, rectangle
        coordinates) of carrier patches pids [P]; the native emitter-sampling code (light_samples samples per point, Mitsuba
        visibility test, cosine > 1e-6), sampler TD.Rng(seed * 1000003 + launch) per launch of a fixed number of patches."""
        ctx = self._ctx_for(lights)
        pids = np.asarray(pids, np.int64); P, q = a.shape
        ppl = max(1, chunk_lanes // (q * light_samples))
        out = np.zeros((P, q, NB, 3))
        for li, p0 in enumerate(range(0, P, ppl)):
            p1 = min(P, p0 + ppl); npt = (p1 - p0) * q; n = npt * light_samples
            lane_p = np.repeat(np.arange(npt), light_samples)
            pid = U(np.repeat(pids[p0:p1], q * light_samples).astype(np.uint32))
            A = F(np.repeat(a[p0:p1].ravel(), light_samples)); Bv = F(np.repeat(b[p0:p1].ravel(), light_samples))
            p, nn = ctx.patch_point(pid, A, Bv)
            t, bv, nf = ctx.frame(pid)
            si = dr.zeros(mi.SurfaceInteraction3f, n)
            si.p = p; si.n = nn; si.sh_frame = mi.Frame3f(nn); si.wi = mi.Vector3f(0, 0, 1)
            sampler = TD.Rng(TD.s32(seed * 1000003 + li), n)
            dsn, emw = ctx.scene.sample_emitter_direction(si, sampler.next_2d(), True, B_(True))
            cs = dr.dot(dsn.d, nn)
            ok = (cs > 1e-6) & (dsn.pdf > 0)
            e = dr.select(ok, emw * cs, 0.0)
            bn = ctx.bin_of(dr.dot(dsn.d, t), dr.dot(dsn.d, bv), dr.dot(dsn.d, nf))
            dr.eval(e, bn); dr.sync_thread()
            key = lane_p * NB + np.asarray(bn).astype(np.int64)
            blk = np.zeros((npt * NB, 3))
            for c in range(3):
                blk[:, c] = np.bincount(key, weights=np.asarray(e[c], np.float64), minlength=npt * NB)
            out[p0:p1] = (blk / light_samples).reshape(p1 - p0, q, NB, 3)
            del si, sampler, dsn, emw, e
        return out

    def point_hats(self, basis, pids, a, b):
        """Effective hats h~ [P, q, S] (float64) at rectangle points (a, b) [P, q] via the chart (u, v) of the world point."""
        ch = self.chart(basis)
        pids = np.asarray(pids, np.int64); P, q = a.shape
        pr = np.repeat(pids, q)
        pts = self.surface_point(pr, a.ravel().astype(np.float64), b.ravel().astype(np.float64))
        u, v = ch.uv(pr, pts)
        h = ch.hats(torch.as_tensor(pr), torch.as_tensor(u), torch.as_tensor(v)).double().numpy()
        return h.reshape(P, q, basis.S)

    def sigma_hat(self, lights, basis, q=Q_SIGMA, seed=SIGMA_SEED, light_samples=64, pids=None, want_se=False, E=None):
        """Ratio estimator of the hat-weighted area average sigma_hat [P, S, 64, 3] over q stratified points per patch (strata jitter
        default_rng(seed), light samples seed + 1 family). E (optional [P, q, 64, 3] or callable (u, v) -> [P, q]) replaces the
        traced irradiance (analytic qualification fields). Also returns the plain point mean of E (patch average) and, with want_se,
        the delta-method standard error of the ratio (iid points: conservative for stratified points)."""
        pids = np.arange(NC) if pids is None else np.asarray(pids, np.int64)
        a_all, b_all = stratified_points(q, seed)
        a, b = a_all[pids], b_all[pids]
        h = self.point_hats(basis, pids, a, b)                                                   # [P, q, S]
        t0 = time.perf_counter()
        if E is None:
            E = self.point_irradiance(lights, pids, a, b, light_samples, seed + 1)
        P = len(pids)
        Ef = E.reshape(P, q, -1)
        hT = h.transpose(0, 2, 1)
        H1 = h.sum(1)                                                                            # [P, S]
        A1 = hT @ Ef                                                                             # [P, S, NB * 3]
        R = A1 / np.where(H1 > 0, H1, 1.0)[..., None]
        out = {'sig_hat': R.reshape(P, basis.S, *E.shape[2:]), 'mean_E': Ef.mean(1).reshape(P, *E.shape[2:]), 'H1': H1,
               'info': {'q': q, 'strata': 'jittered %d x %d' % ((int(round(math.sqrt(q))),) * 2), 'points_seed': seed,
                        'light_seed_family': seed + 1, 'light_samples': light_samples, 'chunk_lanes': SIGMA_CHUNK_LANES,
                        'estimator': 'sum_i h~_s(x_i) E(x_i) / sum_i h~_s(x_i)', 'seconds_points': time.perf_counter() - t0,
                        'patches': int(P)}}
        if want_se:
            h2T = (h * h).transpose(0, 2, 1)
            A2 = h2T @ Ef; A3 = h2T @ (Ef * Ef); H2 = (h * h).sum(1)
            var = (A3 - 2 * R * A2 + R * R * H2[..., None]) / np.where(H1 > 0, H1, 1.0)[..., None] ** 2
            out['se'] = np.sqrt(np.maximum(var, 0)).reshape(out['sig_hat'].shape)
        return out

    def _sigma_native_points(self, lights, basis, psrc=C.PSRC, light_samples=64, seed=1, parity_layout=False):
        """OLD (defective, pre-F2) functional source: sigma from the native psrc points, sum_p h_s e_p / (m_s psrc light_samples).
        Kept only for the old-vs-new comparison; never the default."""
        ctx = self._ctx_for(lights)
        nl = ctx.L.N if parity_layout else NC
        rs = np.random.default_rng(1301)
        up = rs.random((2, nl, psrc)).astype(np.float32)[:, :NC]
        lane_p = np.repeat(np.arange(NC * psrc), light_samples)
        pid = U((lane_p // psrc).astype(np.uint32))
        a = F(up[0].ravel()[lane_p]); b = F(up[1].ravel()[lane_p])
        p, nn = ctx.patch_point(pid, a, b)
        t, bv, n = ctx.frame(pid)
        si = dr.zeros(mi.SurfaceInteraction3f, len(lane_p))
        si.p = p; si.n = nn; si.sh_frame = mi.Frame3f(nn); si.wi = mi.Vector3f(0, 0, 1)
        sampler = TD.Rng(seed, len(lane_p))
        dsn, emw = ctx.scene.sample_emitter_direction(si, sampler.next_2d(), True, B_(True))
        cs = dr.dot(dsn.d, nn)
        ok = (cs > 1e-6) & (dsn.pdf > 0)
        e = dr.select(ok, emw * cs, 0.0)
        bn = ctx.bin_of(dr.dot(dsn.d, t), dr.dot(dsn.d, bv), dr.dot(dsn.d, n))
        slot = pid * C.NB + bn
        dr.eval(e, slot); dr.sync_thread()
        sl = np.asarray(slot).astype(np.int64)
        ev = np.stack([np.asarray(e[c], np.float64) for c in range(3)], 1)
        s = np.zeros((NC * NB, 3))
        for c in range(3):
            s[:, c] = np.bincount(sl, weights=ev[:, c], minlength=NC * NB)
        s = (s / (psrc * light_samples)).reshape(NC, NB, 3).astype(np.float32)
        ch = self.chart(basis)
        q = np.arange(NC * psrc); qp = q // psrc
        pp = self.surface_point(qp, up[0].ravel(), up[1].ravel())
        uq, vq = ch.uv(qp, pp)
        h = basis.spatial(torch.as_tensor(uq), torch.as_tensor(vq)).double().numpy()          # [NC * psrc, S]
        w = h[lane_p] / ch.mass[lane_p // psrc]                                                 # h_s / m_s per lane
        S = basis.S
        sig = np.zeros((S, NC * NB, 3))
        for si_ in range(S):
            for c in range(3):
                sig[si_, :, c] = np.bincount(sl, weights=w[:, si_] * ev[:, c], minlength=NC * NB)
        sigma = (sig / (psrc * light_samples)).reshape(S, NC, NB, 3).transpose(1, 0, 2, 3).astype(np.float32)
        return sigma

    # ------------------------------------------------------------------------------------------------ training targets
    def probe_targets(self, light, spp, seed, kstar=KSTAR, side_spp=0, chunk_lanes=1 << 21, moments=False):
        """Ownership-rule probe targets of one light (single-light scene). Returns dict f2 / fh / fhF [N, NB, 3] float32, cnt [N, NB],
        optional second moments (m2_*), statistics, and the sidecar arrays of the first side_spp probes per (patch, bin)."""
        ctx = self._ctx_for([light])
        scene = ctx.scene; bctx = mi.BSDFContext()
        ns = NC * NB; kmax = kstar - 1
        bb_max = max(1, chunk_lanes // ns)
        acc = {k_: np.zeros((ns, 3)) for k_ in ('f2', 'fh', 'fhF')}
        m2 = {k_: np.zeros((ns, 3)) for k_ in ('f2', 'fh', 'fhF')} if moments else None
        cnt = np.zeros(ns); ndom = 0.0; nalive = 0.0; nprobe = 0.0
        side = {k_: [] for k_ in ('pid', 'bn', 'u', 'v', 'tz', 'tp', 'val', 'ok')}
        done = 0; launch = 0; t0 = time.perf_counter()
        has_obj = B_(bool(ctx.has_obj))
        while done < spp:
            bb = min(bb_max, spp - done); n = ns * bb
            sampler = TD.Rng(seed * 1000003 + launch, n)
            lane = dr.arange(U, n); slot = lane % ns
            pid = slot // NB; bn = slot % NB
            ua = sampler.next_1d(); ub = sampler.next_1d(); ta = sampler.next_1d(); tb = sampler.next_1d()
            p, nn = ctx.patch_point(pid, ua, ub)
            t, bv, nf = ctx.frame(pid)
            wl = ctx.dir_in_bin(bn, ta, tb)
            w = t * wl.x + bv * wl.y + nf * wl.z
            ok = dr.dot(w, nn) > 1e-3
            ray = mi.Ray3f(p + w * 2e-3, -w)
            active = B_(ok); thr = mi.Spectrum(1.0)
            acc2 = mi.Color3f(0.0); acch = mi.Color3f(0.0); accF = mi.Color3f(0.0); dom = B_(False); okp = B_(False)
            for k in range(1, kmax + 1):
                si = scene.ray_intersect(ray, active)
                valid = si.is_valid()
                em = si.emitter(scene, active)
                on_obj = active & valid & dr.eq(si.shape, ctx.obj) & has_obj
                if k == 1:
                    active &= valid & (dr.norm(si.p - p) < 1e-3) & ~on_obj
                    okp = B_(active)
                else:
                    dom |= on_obj
                active &= valid & dr.eq(em, None) & ~on_obj & (si.wi.z > 1e-6)
                bsdf = si.bsdf(ray)
                if k >= 2:
                    is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
                    act = active & ~is_delta
                    dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act)
                    wo = si.to_local(dsn.d)
                    act &= (wo.z > 1e-6) & (dsn.pdf > 0)
                    fv = bsdf.eval(bctx, si, wo, act)
                    v = dr.select(act, thr * fv * emw, 0.0)
                    if k == 2:
                        acc2 = v
                    else:
                        accF = accF + v
                        if k <= 5:
                            acch = acch + v
                if k == kmax:
                    break
                bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
                thr = thr * bw
                active &= dr.any(dr.neq(bw, 0.0)) & (bs.wo.z > 1e-6)
                ray = si.spawn_ray(si.to_world(bs.wo))
                sampler.schedule_state()
                dr.schedule(ray, thr, active, acc2, acch, accF, dom, okp)
                dr.eval()
                if k >= 2 and not dr.any(active):
                    break
            vals = [okp, dom, active, acc2.x, acc2.y, acc2.z, acch.x, acch.y, acch.z, accF.x, accF.y, accF.z]
            ns_side = max(0, min(bb, side_spp - done))
            if ns_side:
                vals += [ua, ub, ta, tb]
            dr.eval(*vals); dr.sync_thread()
            okn = np.asarray(okp).astype(bool).reshape(bb, ns)
            cnt += okn.sum(0)
            nprobe += okn.sum(); ndom += (np.asarray(dom).astype(bool).reshape(bb, ns) & okn).sum()
            nalive += (np.asarray(active).astype(bool).reshape(bb, ns) & okn).sum()
            arrs = {}
            for name, i0 in (('f2', 3), ('fh', 6), ('fhF', 9)):
                x = np.stack([np.asarray(vals[i0 + c], np.float64) for c in range(3)], -1).reshape(bb, ns, 3)
                x = np.where(okn[..., None], x, 0.0)
                acc[name] += x.sum(0)
                if moments:
                    m2[name] += (x * x).sum(0)
                arrs[name] = x
            if ns_side:
                r = slice(0, ns_side)
                gsl = np.tile(np.arange(ns), ns_side)
                side['pid'].append((gsl // NB).astype(np.int32)); side['bn'].append((gsl % NB).astype(np.uint8))
                for nm, idx in (('u', 12), ('v', 13), ('tz', 14), ('tp', 15)):
                    side[nm].append(np.asarray(vals[idx], np.float32).reshape(bb, ns)[r].ravel())
                side['val'].append(arrs['f2'][r].reshape(-1, 3).astype(np.float32))
                side['ok'].append(okn[r].ravel())
            del sampler, vals
            done += bb; launch += 1
        c_ = np.maximum(cnt, 1)[:, None]
        out = {k_: (acc[k_] / c_).reshape(NC, NB, 3).astype(np.float32) for k_ in acc}
        out['cnt'] = cnt.reshape(NC, NB).astype(np.float32)
        if moments:
            out.update({'m2_' + k_: (m2[k_] / c_).reshape(NC, NB, 3) for k_ in m2})
        out['stats'] = {'spp': spp, 'seed': seed, 'kstar': kstar, 'launches': launch, 'seconds': time.perf_counter() - t0,
                        'probes_valid': float(nprobe), 'valid_frac': float(nprobe / (ns * spp)),
                        'frac_paths_terminated_at_domain': float(ndom / max(nprobe, 1)),
                        'frac_paths_alive_at_kstar': float(nalive / max(nprobe, 1))}
        if side_spp:
            out['side'] = {k_: np.concatenate(v) for k_, v in side.items()}
        return out

    # ------------------------------------------------------------------------------------------------ tagged reference
    def reference_tagged(self, spp, seed, res=None, cam=None, chunk=16, lights=None, split=False):
        """Per-pixel mean contributions [res, res, NTAG, 3] (float64) of the Q estimator split by TAG_NAMES; the classes 1..25 sum to
        TOTAL (closure); EMITVIS_chain buckets are subsets. Scene = the configuration's lights (all present).
        Returns (ref, info); with split=True (ref, info, vsplit): vsplit [res, res, NTAG, 4, 3, 3] float64 = every tag split by
        (optical-domain visits along the camera path: SPLIT_VIS 0 / 1 / 2 / >= 3) x (room vertices before the first domain visit:
        SPLIT_ROOM 0 / 1 / >= 2); vsplit.sum((3, 4)) == ref only up to float32 accumulation order (rel ~1e-7, NOT exact: separate
        atomic buffer, so that the main accumulation receives exactly the same scatters as with split=False and stays bitwise).
        A consumer that needs exact closure uses vsplit.sum((3, 4)) as the tag totals of the split run."""
        res = res or self.res; cam = cam or self.cam
        cfg = dict(self.cfg)
        if lights is not None:
            cfg['lights'] = lights
        ctx = Ctx132(cfg, cam, res)
        n_pix = res * res
        acc = np.zeros((n_pix * NTAG, 3), np.float64)
        accS = np.zeros((n_pix * NTAG * NSPLIT, 3), np.float64) if split else None
        done = 0; launch = 0; t0 = time.perf_counter()
        while done < spp:
            b = min(chunk, spp - done); n = n_pix * b
            sampler = TD.Rng(seed * 1000003 + launch, n)
            idx = dr.arange(U, n); pix = idx // b
            px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
            ray, _ = ctx.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
            buf = dr.zeros(F, n_pix * NTAG * 3)
            dr.eval(buf)
            bufS = None
            if split:
                bufS = dr.zeros(F, n_pix * NTAG * NSPLIT * 3)
                dr.eval(bufS)

            def on_contrib(val, fam_un, st, mask, emitter_hit, bcov_extra=None):
                val = dr.select(mask, val, 0.0)
                items = []

                def put(bk, v, msk):
                    base = (pix * NTAG + bk) * 3
                    for c in range(3):
                        items.append((v[c], base + c, msk))
                ev = st['ev0']
                emit = mask & dr.eq(ev, 0)                                   # only an emitter hit can carry 0 events
                e = dr.minimum(dr.maximum(ev, 1), 3)
                un = U(dr.select(fam_un, 1, 0))
                fd = dr.select(st['camdom'], U(0), dr.select(st['dso'], U(1), U(2)))
                cls = dr.select(st['dmed'], U(2) + fd * 2 + un, un)
                bk = dr.select(emit, U(1), U(2) + (e - 1) * 8 + cls)
                put(U(0), val, mask)
                put(bk, val, mask)
                chain = mask & st['all_delta'] & B_(emitter_hit) & (ev >= 1)
                put(U(CHAIN0) + e - 1, val, chain)
                TD.scatter_add(buf, items)
                if bufS is not None:
                    sub = dr.minimum(st['nvis'], 3) * 3 + dr.minimum(st['nroom'], 2)
                    sitems = []
                    for bk_, msk_ in ((U(0), mask), (bk, mask), (U(CHAIN0) + e - 1, chain)):
                        base_ = ((pix * NTAG + bk_) * NSPLIT + sub) * 3
                        for c in range(3):
                            sitems.append((val[c], base_ + c, msk_))
                    TD.scatter_add(bufS, sitems)

            st = ctx.init_state(n)
            ctx.walk_tagged(sampler, ray, st, on_contrib)
            acc += np.array(buf, np.float64).reshape(-1, 3)
            if split:
                accS += np.array(bufS, np.float64).reshape(-1, 3)
            done += b; launch += 1
            del buf, bufS, sampler
        out = (acc / spp).reshape(res, res, NTAG, 3)
        info = {'seconds': time.perf_counter() - t0, 'spp': spp, 'seed': seed, 'res': res, 'cam': cam, 'chunk': chunk}
        if not split:
            return out, info
        info['split_axes'] = {'vis': list(SPLIT_VIS), 'room': list(SPLIT_ROOM),
                              'definition': 'vis = optical-domain visits along the camera path (maximal runs of consecutive domain '
                                            'vertices), room = opaque scattering vertices before the first domain visit (all opaque '
                                            'vertices so far for paths without a visit); state at the contribution',
                              'closure': 'vsplit.sum((3, 4)) == ref up to float32 accumulation order only (separate buffer); for exact '
                                         'closure use vsplit.sum((3, 4)) as the tag totals'}
        vs = (accS / spp).reshape(res, res, NTAG, len(SPLIT_VIS), len(SPLIT_ROOM), 3)
        return out, info, vs


class _GeoT:
    def __init__(self, N, K, cen, nrm, tan, area, mat, hit, dbin, rw_ray=None):
        self.N = N; self.cen, self.nrm, self.tan, self.area, self.mat = cen, nrm, tan, area, mat
        self.hit = hit.view(N, K); self.dbin = dbin.view(N, K)
        if rw_ray is not None:
            self.rw_ray = rw_ray.view(N, K)


def within_bin(x, y, z, bn):
    """Within-bin coordinates (tz, tp) of patch-frame direction components relative to the GIVEN bin (core132.bin_local convention,
    clamped to [0, 1]) and the mask where core132.bin_local would choose another bin (float32 / float64 boundary cases)."""
    x, y, z = (np.asarray(q, np.float64) for q in (x, y, z))
    bn = np.asarray(bn, np.int64)
    iz = bn // NPHI; ip = bn % NPHI
    zc = np.clip(z, 0.0, 1.0 - 1e-7); fz = zc * NZ
    fp = (np.arctan2(y, x) + math.pi) * (NPHI / (2 * math.pi))
    b2 = np.clip(np.floor(fz), 0, NZ - 1).astype(np.int64) * NPHI + np.clip(np.floor(fp), 0, NPHI - 1).astype(np.int64)
    return np.clip(fz - iz, 0, 1), np.clip(fp - ip, 0, 1), b2 != bn


# ====================================================================================================================== functional source
def stratified_points(q, seed, n=None):
    """Area-stratified points on every carrier rectangle: jittered g x g strata (g = sqrt(q)), jitter from default_rng(seed) drawn
    for all NC patches at once (a patch subset uses the same points). Returns a, b [n, q] float32 in [0, 1) (rectangle coordinates =
    chart coordinates on D01). Rectangles are parallelograms with orthogonal edges, so uniform (a, b) is area-uniform."""
    n = NC if n is None else n
    g = int(round(math.sqrt(q)))
    assert g * g == q, 'q must be a square (g x g strata)'
    j = np.random.default_rng(seed).random((2, n, q))
    ia = np.repeat(np.arange(g), g); ib = np.tile(np.arange(g), g)
    top = np.float32(1.0) - np.float32(2.0 ** -24)
    a = np.minimum(((ia[None] + j[0]) / g).astype(np.float32), top)
    b = np.minimum(((ib[None] + j[1]) / g).astype(np.float32), top)
    return a, b


def rescale_sigma(sig_hat, s, mass):
    """sigma_s = sigma_hat_s * s / (sum_t m~_t sigma_hat_t) per (patch, bin, channel) (float64). Fallbacks: denominator 0 < s ->
    broadcast sigma_s = s; s == 0 -> sigma = 0. sig_hat [N, S, NB, 3], s [N, NB, 3], mass [N, S]. Returns (sigma, counts)."""
    s64 = np.asarray(s, np.float64)
    den = np.einsum('ns,nsmc->nmc', np.asarray(mass, np.float64), sig_hat)
    pos = den > 0
    sigma = sig_hat * (s64 / np.where(pos, den, 1.0))[:, None]
    sigma = np.where(pos[:, None], sigma, 0.0)
    fb = (~pos) & (s64 > 0)
    sigma = np.where(fb[:, None], s64[:, None], sigma)
    zs = s64 == 0
    tot = float(s64.sum())
    cnt = {'cells': int(s64.size), 'fallback_broadcast_cells': int(fb.sum()),
           'fallback_share_of_s': float(s64[fb].sum() / tot) if tot > 0 else 0.0,
           's_zero_cells': int(zs.sum()), 's_zero_cells_with_sigma_hat_pos': int((zs & (sig_hat > 0).any(1)).sum()),
           'share_of_sigma_hat_mass_in_s_zero_cells': float((den * zs).sum() / max(float(den.sum()), 1e-300))}
    return sigma, cnt


def tent_moments(n):
    """Exact integrals over [0, 1] of the 1-D tents (core132.tent) m0_k = int t_k du and m1_k = int u t_k du: 2-point
    Gauss-Legendre on every linear piece (exact for polynomials of degree <= 3; the integrands are of degree <= 2)."""
    if n == 1:
        return np.array([1.0]), np.array([0.5])
    hh = 1.0 / (n - 1); xs = np.arange(n) * hh
    gl = np.array([-1.0, 1.0]) / math.sqrt(3.0)
    m0 = np.zeros(n); m1 = np.zeros(n)
    for k in range(n):
        for lo, hi in ((xs[k] - hh, xs[k]), (xs[k], xs[k] + hh)):
            if lo < -1e-12 or hi > 1 + 1e-12:
                continue
            x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gl
            t = np.clip(1.0 - np.abs(x - xs[k]) / hh, 0.0, None)
            m0[k] += 0.5 * (hi - lo) * t.sum(); m1[k] += 0.5 * (hi - lo) * (t * x).sum()
    return m0, m1


def linear_field_hat_average(basis, coef):
    """Exact hat-weighted average of E = a + b u + c v on the unit chart for every node: coef [N, 3] -> [N, S] (hat2 index iu * sv + iv;
    D01 rectangles: all nodes active, h~ = h)."""
    m0u, m1u = tent_moments(basis.su); m0v, m1v = tent_moments(basis.sv)
    mu = np.repeat(m1u / m0u, basis.sv); mv = np.tile(m1v / m0v, basis.su)
    return coef[:, :1] + coef[:, 1:2] * mu[None] + coef[:, 2:3] * mv[None]


# ====================================================================================================================== item generation
def seed_of(split, idx, light, half):
    return 1320000000 + GEN_SEED[split] * 1000000 + (idx % 10000) * 100 + light * 10 + half


SINGLE_LIGHT_NOTE = ('per-light item convention: s, sigma, f2 / fh / fhF and the sidecar of light l are computed in a scene that '
                     'contains ONLY light l; the other emitter spheres of the item are absent (not occluders, not visible). The '
                     'multi-light tagged reference contains all emitter spheres; the sum of per-light items differs from it by their '
                     'occlusion / visibility (convention, not estimator error).')
SIDECAR_NOTE = ('the D01 pointwise sidecar is a SUBSET of the training target run: the first side_spp probes per (patch, bin) of the '
                'f2 run with seed half 0; its cell means are not independent of f2 (an independent-seed z test is the estimand check).')


def make_item(cfg, root, split, idx, spp, halves=1, kstar=KSTAR, side_spp=16, basis=CORE.Basis(), relation=True):
    """One training / validation item in the train132.Item format: <root>/<split>/g<idx>.npz (s, f2, fh, fhF [, f2b, fhb, fhFb], cnt,
    lights, cfg, K_star, meta), the IFACE132 sidecar g<idx>_pt132.npz, and <root>/relations/relation132_d01_<cfg>.pt.
    Single-light convention: SINGLE_LIGHT_NOTE (recorded in meta). Sidecar: SIDECAR_NOTE (recorded in meta and the sidecar meta)."""
    od = Path(root) / split; od.mkdir(parents=True, exist_ok=True)
    fn = od / f'g{idx:04d}.npz'
    if fn.exists():
        z = np.load(fn)
        if json.loads(str(z['cfg'])) != cfg:
            raise RuntimeError(f'{fn} holds another configuration')
        return None
    t0 = time.perf_counter()
    be = D01Backend(cfg)
    rel_info = None
    if relation:
        rv = be.revision()
        gkey = digest({'geometry': rv['geometry'], 'relation_seed': rv['relation_seed'], 'basis': [basis.su, basis.sv, basis.az, basis.ap]})
        rp = Path(root) / 'relations' / f'relation132_d01_{cfg["fx"]}_{gkey}.pt'          # one file per placement (src reuses train)
        if not rp.exists():
            rel = be.relation(basis, 'cpu')
            dig = be.save_relation(rp, rel, basis)
        else:
            dig = torch.load(rp, map_location='cpu', weights_only=True)['digest']
        rel_info = {'path': str(rp.relative_to(root)), 'digest': dig}
    S, SG, T, Tb, sides, stats, src_info = [], [], [], [], [], [], []
    for li, l in enumerate(cfg['lights']):
        s, sg = be.source([l], basis)
        S.append(s); SG.append(sg); src_info.append(be.last_source_info)
        r = be.probe_targets(l, spp, seed_of(split, idx, li, 0), kstar, side_spp)
        T.append(r); sides.append(r.get('side')); stats.append(r['stats'])
        if halves == 2:
            rb = be.probe_targets(l, spp, seed_of(split, idx, li, 1), kstar, 0)
            Tb.append(rb); stats.append(rb['stats'])
    meta = {'estimator': 'd01_132.probe_targets (pt86 rules + ownership termination at the optical domain)', 'kstar': kstar,
            'spp': spp, 'halves': halves, 'seeds': [seed_of(split, idx, li, h) for li in range(len(cfg['lights'])) for h in range(halves)],
            'source': {'psrc': C.PSRC, 'light_samples': 64, 'seed': 1, 'points_seed': 1301,
                       'sigma_rule': 'hat_area (F2 fix): own %d-point stratified quadrature, ratio estimator, rescaled to the native s '
                                     '(sum_s m~_s sigma_s == s)' % Q_SIGMA, 'sigma_points_seed': SIGMA_SEED,
                       'per_light': src_info}, 'relation': rel_info,
            'single_light_convention': SINGLE_LIGHT_NOTE, 'sidecar_independence': SIDECAR_NOTE,
            'revision': be.revision(), 'stats': stats, 'code': code_manifest(), 'stack': stack_info(), 'basis': list(map(int, (basis.su, basis.sv, basis.az, basis.ap)))}
    d = {'s': np.stack(S), 'f2': np.stack([r['f2'] for r in T]), 'fh': np.stack([r['fh'] for r in T]), 'fhF': np.stack([r['fhF'] for r in T]),
         'cnt': np.stack([r['cnt'] for r in T]), 'lights': json.dumps(cfg['lights']), 'cfg': json.dumps(cfg), 'K_star': kstar,
         'meta': json.dumps(meta, default=str)}
    if Tb:
        d.update(f2b=np.stack([r['f2'] for r in Tb]), fhb=np.stack([r['fh'] for r in Tb]), fhFb=np.stack([r['fhF'] for r in Tb]),
                 cntb=np.stack([r['cnt'] for r in Tb]))
    assert all(np.isfinite(v).all() for v in d.values() if isinstance(v, np.ndarray)), 'STOP_NONFINITE_TARGET'
    if side_spp:
        sc = {k_: np.stack([sd[k_] for sd in sides]) for k_ in ('pid', 'bn', 'u', 'v', 'tz', 'tp', 'val', 'ok')}
        side_meta = {'estimator': 'probe event 2 contribution of each probe (f2 estimand before averaging); probes = the first '
                                  f'{side_spp} per (patch, bin) of the f2 run (seed half 0)', 'seed': meta['seeds'][::halves],
                     'samples_per_patch_bin': side_spp, 'independence': SIDECAR_NOTE, 'single_light_convention': SINGLE_LIGHT_NOTE,
                     'sigma_rule': meta['source']['sigma_rule'], 'stack': stack_info(), 'code_sha256': code_manifest(),
                     'basis': meta['basis'], 'mass_rule': be.chart(basis).mass_rule}
        tmp = od / f'g{idx:04d}_pt132.tmp.npz'
        np.savez(tmp, sigma=np.stack(SG).astype(np.float16), pid=sc['pid'].astype(np.int32), bn=sc['bn'].astype(np.uint8),
                 u=sc['u'].astype(np.float16), v=sc['v'].astype(np.float16), tz=sc['tz'].astype(np.float16), tp=sc['tp'].astype(np.float16),
                 val=sc['val'].astype(np.float32), ok=sc['ok'].astype(bool), meta=json.dumps(side_meta, default=str))
        os.replace(tmp, od / f'g{idx:04d}_pt132.npz')
    tmp = od / f'g{idx:04d}.tmp.npz'
    np.savez(tmp, **d); os.replace(tmp, fn)
    return {'seconds': time.perf_counter() - t0, 'stats': stats}


# ====================================================================================================================== selftest
def _rel(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max() / max(np.abs(np.asarray(b, np.float64)).max(), 1e-30))


def multi_light_check(basis, res=64):
    """MULTI_LIGHT_RULE: configuration {A, B} vs {A, B0} + {A0, B} (X0 = the same emitter sphere at zero radiance) on the SPH
    fixture (lights as optical_132.check_two_light_frames). Sigma superposition is CONSTRUCTION (plumbing), not evidence: under
    MULTI_LIGHT_RULE the per-light parts of {A, B} use per_light_lights(AB, i), which are exactly the light lists of {A, B0} /
    {A0, B} (same digest -> same Ctx132 scene, same seeds), so superposition holds by definition of the rule and can only fail
    through a bookkeeping / rescale / non-determinism error in _source_multi (a light-index permutation would not show). The
    discriminating criterion is the control (must disagree): the pre-rule 'combined' rescale. Recorded: native s additivity of the configuration (s_AB vs
    s_A_B0 + s_A0_B and vs the per-light sum inside the AB call) and the scalar-contract identities."""
    lA = S8.FIX_LIGHT; lB = S8.light([-0.6, 1.6, 0.4], 50.0)
    z = lambda l: S8.light(l['pos'], 0.0)
    cfgs = {'AB': [lA, lB], 'A_B0': [lA, z(lB)], 'A0_B': [z(lA), lB]}
    S, SG, SGc, INF = {}, {}, {}, {}
    t0 = time.perf_counter()
    for k, ll in cfgs.items():
        b = D01Backend(fixture_config('SPH', lights=ll), res=res)
        S[k], SG[k] = b.source(None, basis)
        INF[k] = b.last_source_info
        _, SGc[k] = b.source(None, basis, multi_light='combined')
    f64 = lambda x: np.asarray(x, np.float64)
    sup = _rel(f64(SG['AB']), f64(SG['A_B0']) + f64(SG['A0_B']))
    sup_c = _rel(f64(SGc['AB']), f64(SGc['A_B0']) + f64(SGc['A0_B']))
    i = INF['AB']
    return {'config': 'SPH', 'lights': cfgs,
            'sigma_superposition_rel_max': sup,
            'sigma_superposition_abs_max': float(np.abs(f64(SG['AB']) - f64(SG['A_B0']) - f64(SG['A0_B'])).max()),
            'control_combined_rule_superposition_rel_max': sup_c,
            'native_s_additivity_across_configs_rel_max': _rel(f64(S['AB']), f64(S['A_B0']) + f64(S['A0_B'])),
            'native_s_additivity_across_configs_rel_l1': float(np.abs(f64(S['AB']) - f64(S['A_B0']) - f64(S['A0_B'])).sum()
                                                               / max(np.abs(f64(S['AB'])).sum(), 1e-300)),
            'AB_native_s_additivity': i['native_s_additivity'],
            'AB_identity_sum_m_sigma_vs_s_rel_max': i['identity_sum_m_sigma_vs_s_rel_max'],
            'AB_identity_sum_m_sigma_vs_sum_per_light_s_rel_max': i['identity_sum_m_sigma_vs_sum_per_light_s_rel_max'],
            'AB_per_light_identity_rel_max': max(r['identity_sum_m_sigma_l_vs_s_l_rel_max'] for r in i['per_light']),
            'AB_per_light': i['per_light'], 'rule': MULTI_LIGHT_RULE, 'seconds': time.perf_counter() - t0,
            'label': 'superposition: construction (plumbing: exact by definition of MULTI_LIGHT_RULE, not an empirical result); '
                     'control: discrimination (gated); identities: construction (plumbing); additivity: descriptive'}


class Gate:
    """Gating record of a selftest: predeclared pass criteria (enter all_pass), plumbing checks (cannot fail beyond rounding or
    compare a quantity with itself: listed with their state, excluded from all_pass) and descriptive fields (no rule). A criterion
    whose input is missing (section not run / exception) fails."""

    def __init__(self, R):
        self.R, self.criteria, self.plumbing = R, {}, {}

    def _ev(self, fn, rule):
        try:
            v, ok = fn(self.R)
            return {'value': v, 'pass': bool(ok), 'rule': rule}
        except Exception as e:  # noqa: BLE001 -- a missing input fails the criterion
            return {'value': None, 'pass': False, 'rule': rule, 'error': repr(e)[:300]}

    def crit(self, name, rule, fn):
        self.criteria[name] = self._ev(fn, rule)

    def plumb(self, name, rule, fn):
        self.plumbing[name] = self._ev(fn, rule)

    def result(self, descriptive, provenance):
        failed = sorted(k for k, v in self.criteria.items() if not v['pass'])
        return {'all_pass': bool(self.criteria) and not failed, 'n_criteria': len(self.criteria), 'failed_criteria': failed,
                'criteria': self.criteria, 'plumbing': self.plumbing,
                'plumbing_failed': sorted(k for k, v in self.plumbing.items() if not v['pass']),
                'descriptive_fields': descriptive, 'rule_provenance': provenance}


def gate_d01(R):
    """Predeclared pass criteria of d01_132 --selftest (fixed 2026-12-14 for the WL132 X2 gating; see rule_provenance)."""
    g = Gate(R)
    rel_tol, rf_tol = 1e-5, 1e-6            # float32 accumulation-order tolerance (rel); float32 rounding (rel)

    def allv(*xs):
        return bool(all(xs))
    g.crit('relation_slab_parity_tracer_state_rays', 'hit / dbin-on-hits / cz equal to tracer_d01.state_rays; no domain ray is a tracer hit',
           lambda R: ((p := R['relation']['slab_parity_with_tracer_state_rays']),
                      allv(p['hit_equal'], p['dbin_equal_on_hits'], p['cz_equal'], p['domain_rays_hit_in_tracer'] == 0)))
    g.crit('relation_sphere_parity_layout_tracer_state_rays', 'rect hits / dbin / cz equal; domain flag == tracer sphere hits',
           lambda R: ((p := R['relation']['sphere_parity_layout_with_tracer_state_rays']),
                      allv(p['rect_hit_equal'], p['dbin_equal_on_rect_hits'], p['domain_equals_tracer_sphere_hits'], p['cz_equal'])))
    g.crit('relation_rw_vs_model_d01_geostate', 'rw bitwise equal to model_d01.GeoState on slab and sphere layouts',
           lambda R: ((p := R['relation']['rw_vs_tracer_d01_and_model_d01_path']), allv(p['slab']['bitwise'], p['sphere']['bitwise'])))
    g.crit('relation_native_addressing', 'hit_chart_out_of_box == 0, dbin_recompute_mismatch == 0, no hit index >= 576',
           lambda R: ((p := R['relation']['sphere_default_stats']),
                      allv(p['hit_chart_out_of_box_1e-4'] == 0, p['dbin_recompute_mismatch'] == 0, R['relation']['no_hit_into_domain_or_object_ids'])))
    g.crit('relation_functional_vs_scalar_flight', f'rel <= {rf_tol} (broadcast sender: sum_s m_s e_s == scalar flight)',
           lambda R: (R['relation']['functional_vs_scalar_flight_rel'], R['relation']['functional_vs_scalar_flight_rel'] <= rf_tol))
    g.crit('source_native_parity_tracer', 'native s bitwise equal to tracer_d01.source (slab; sphere parity layout)',
           lambda R: ((R['source']['slab_bitwise'], R['source']['sphere_parity_layout_bitwise']),
                      allv(R['source']['slab_bitwise'], R['source']['sphere_parity_layout_bitwise'])))
    g.crit('sigma_linear_field_q99', 'linear-field rel error q99 < 0.02 on active nodes (target predeclared in sigma_qualification)',
           lambda R: ((b := R['source']['sigma_qualification']['b_linear'])['rel_err_active_nodes']['q99'], b['pass_q99_lt_2pct']))
    g.crit('sigma_linear_field_control_discriminates', 'u <-> v swapped control: rel error q50 > 0.02 (must disagree)',
           lambda R: ((v := R['source']['sigma_qualification']['b_linear']['control_uv_swapped_exact_rel_err_q50']), v > 0.02))
    g.crit('sigma_multi_light_control_discriminates', 'pre-rule combined rescale: superposition rel > 1e-5 (must disagree)',
           lambda R: ((v := R['source']['multi_light']['control_combined_rule_superposition_rel_max']), v > 1e-5))
    g.crit('targets_z_vs_independent_f2', '|z mean| <= 0.05 and z std in [0.8, 1.25] (same z-std band as optical_132 check_full_order)',
           lambda R: (((z := R['targets_sidecar']['z_vs_independent_f2'])['mean'], z['std']),
                      abs(z['mean']) <= 0.05 and 0.8 <= z['std'] <= 1.25))
    g.crit('targets_sidecar_coords_in_range', 'u, v, tz, tp of ok samples in [0, 1]',
           lambda R: (R['targets_sidecar']['sidecar_coords_in_range'], R['targets_sidecar']['sidecar_coords_in_range']))

    def tracer(R):
        p = R['reference']['tracer_camera_parity']; m = R['reference']['total_pixel_max']
        r0 = {k: v for k, v in p.items() if k.startswith('R0_')}
        worst = max(r0.values()) / m
        return ({'total_rel_max': p['total_rel_max'], 'emitvis_rel_max': p['emitvis_rel_max'], 'R0_abs_max_over_pixel_max': worst},
                p['total_rel_max'] <= rel_tol and p['emitvis_rel_max'] <= rel_tol and worst <= rf_tol)
    g.crit('reference_tracer_camera_parity', f'TOTAL / EMITVIS rel <= {rel_tol}; R0 class buckets abs <= {rf_tol} x pixel max', tracer)
    g.crit('reference_tag_closure', f'sum of class tags vs TOTAL rel <= {rel_tol}',
           lambda R: (R['reference']['closure_rel_max'], R['reference']['closure_rel_max'] <= rel_tol))
    g.crit('reference_visit_split', f'split closes to the tags (rel <= {rel_tol}); main output with split=True bitwise unchanged',
           lambda R: (((v := R['reference']['visit_split'])['closure_split_to_tags_rel_max'], v['main_output_split_vs_nosplit_bitwise']),
                      v['closure_split_to_tags_rel_max'] <= rel_tol and v['main_output_split_vs_nosplit_bitwise']))
    def recount(R):
        v = R['reference']['visit_recount']
        fx5 = ('SPH', 'RSPH', 'SLAB', 'PRISM', 'TSPH')
        per = {fx: (v[fx]['pass'], v[fx]['controls_discriminate']) for fx in fx5}      # KeyError (missing fixture) fails the criterion
        return per, v['all_pass'] and all(a and b for a, b in per.values()) and len(per) == 5
    g.crit('reference_visit_recount', 'zero nvis / nroom mismatches and both controls disagree on each of the 5 fixtures (SPH, RSPH, SLAB, '
           'PRISM, TSPH; a missing fixture fails)', recount)
    g.crit('reference_R0_counting_probe', 'floor first opaque vertex odd >= 3, ceiling even >= 2, nvis 1 / nroom 0',
           lambda R: ((p := R['reference']['R0_counting_probe']),
                      allv(p['floor_all_odd_ge3'], p['ceiling_all_even_ge2'], p['first_opaque_vertex_all_nvis1_nroom0'])))

    def kinds(R):
        out = {}
        for fx in ('SPH', 'RSPH', 'SLAB', 'PRISM', 'TSPH'):
            k = R['kinds'][fx]
            out[fx] = bool(k['ref_closure_rel'] <= rel_tol and k['relation']['hit_chart_out_of_box_1e-4'] == 0
                           and k['relation']['dbin_recompute_mismatch'] == 0)
        out['src_same_geometry_as_train'] = R['kinds']['sampler']['src_same_geometry_as_train']
        return out, all(out.values())
    g.crit('kinds_smoke', f'every domain kind: reference closure rel <= {rel_tol}, relation addressing clean; src split = train geometry', kinds)
    def gpu(R):
        m = R['gpu_memory_whole_selftest']
        return m, (m['drjit_device_peak_mib'] is not None and m['combined_upper_bound_mib'] <= 4096)
    g.crit('gpu_budget_4GB_whole_selftest', 'Dr.Jit device peak over the whole selftest (folded before every malloc_clear_statistics) + '
           'torch reserved peak over the whole selftest <= 4096 MiB (allocator-level upper bound; CUDA context / OptiX driver memory not '
           'included)', gpu)

    def item(R):
        c = R['item']['check_sidecar']
        v = {k: c[k] for k in ('sigma_shape_ok', 'pid_range_ok', 'bn_range_ok', 'coord_range_ok', 'val_finite', 'sigma_recon_rel_l1')}
        v['relation_digest_ok'] = R['item']['relation_digest_ok']; v['sidecar_found'] = R['item']['sidecar_found']
        return v, allv(c['sigma_shape_ok'], c['pid_range_ok'], c['bn_range_ok'], c['coord_range_ok'], c['val_finite'],
                       c['sigma_recon_rel_l1'] <= 2 ** -11, v['relation_digest_ok'], v['sidecar_found'])
    g.crit('item_writer_contract', 'train132.check_sidecar ranges / shapes / finiteness, float16 sigma recon rel L1 <= 2^-11, relation '
           'digest, sidecar present', item)
    # ---------------------------------------------------------------- plumbing (construction / self-comparison; not in all_pass)
    cc = lambda R: R['carrier_chart']
    g.plumb('carrier_chart_construction', 'N 576, layout prefix, area 36 m2, uv == ab, masses analytic (<= 1e-12), partition of unity',
            lambda R: ((c := cc(R))['mass_vs_analytic_max_abs'], allv(c['N'] == NC, c['carrier_is_layout_prefix'],
                                                                     abs(c['total_area_m2'] - 36) < 1e-9, c['chart_uv_vs_ab_max_abs'] <= 1e-12,
                                                                     c['mass_vs_analytic_max_abs'] <= 1e-12, c['hat_partition_of_unity_max_dev'] <= 1e-12)))
    g.plumb('relation_hat_partitions', 'hr / hs / ga partition dev <= 1e-6 (construction)',
            lambda R: ((r := R['relation'])['hr_mass_sum_max_dev'], max(r['hr_mass_sum_max_dev'], r['hs_partition_on_hits_max_dev'],
                                                                        r['ga_partition_on_hits_max_dev']) <= 1e-6))
    g.plumb('relation_save_reload', 'train132 save / load digest and hits equal (self-comparison)',
            lambda R: ((s := R['relation']['saved'])['digest'], allv(s['reload_digest_ok'], s['reload_hit_equal'])))
    g.plumb('sigma_scalar_contract', 'sum_s m~_s sigma_s == s rel <= 1e-6 (rescale construction); sigma >= 0',
            lambda R: ((s := R['source'])['sigma_closure_rel_max'], max(s['sigma_closure_rel_max'], s['sigma_closure_slab_rel_max']) <= 1e-6
                       and s['sigma_min'] >= 0))
    g.plumb('sigma_uniform_field', 'ratio estimator on a uniform field (construction)',
            lambda R: ((a := R['source']['sigma_qualification']['a_uniform'])['after_rescale_float32_over_E_max_abs_dev'],
                       a['after_rescale_float32_over_E_max_abs_dev'] <= 1e-6))
    g.plumb('sigma_determinism', 'source sigma reproduced bitwise by the qualification',
            lambda R: ((v := R['source']['sigma_qualification']['c_real_light']['determinism_plumbing_source_sigma_reproduced_bitwise']), v))
    g.plumb('sigma_multi_light_superposition', f'MULTI_LIGHT_RULE: sigma_AB vs sigma_A_B0 + sigma_A0_B rel <= {rf_tol} (construction: the '
            'per-light parts of AB are the A_B0 / A0_B light lists, same scene digest and seeds; exact by definition of the rule; '
            'catches bookkeeping / rescale errors only, not a light-index permutation)',
            lambda R: ((v := R['source']['multi_light']['sigma_superposition_rel_max']), v <= rf_tol))
    g.plumb('sigma_multi_light_identities', 'per light and vs sum_l s_l: sum_s m~ sigma == s rel <= 1e-6 (construction)',
            lambda R: ((m := R['source']['multi_light'])['AB_per_light_identity_rel_max'],
                       max(m['AB_per_light_identity_rel_max'], m['AB_identity_sum_m_sigma_vs_sum_per_light_s_rel_max']) <= 1e-6))
    g.plumb('sidecar_vs_same_run_f2', 'sidecar subset of the same f2 run (self-comparison)',
            lambda R: ((v := R['targets_sidecar']['plumbing']['sidecar_mean_vs_same_run_f2_rel_max']), v <= 1e-6))
    g.plumb('visit_split_counter_consistency', 'tag / counter consistency true by construction of walk_tagged',
            lambda R: ((v := R['reference']['visit_split']['counter_consistency']['all_zero']), v))
    g.plumb('kinds_sigma_contract', 'sum_s m~ sigma == s per kind (construction)',
            lambda R: ((v := max(R['kinds'][fx]['sigma_closure_rel'] for fx in ('SPH', 'RSPH', 'SLAB', 'PRISM', 'TSPH'))), v <= 1e-6))
    descriptive = ['source.sigma_qualification.c_real_light', 'source.sigma_qualification.d_old_vs_new', 'source.floor_irradiance_sum_sphere_over_none',
                   'source.multi_light.native_s_additivity_*', 'source.multi_light.AB_identity_sum_m_sigma_vs_s_rel_max',
                   'targets_sidecar.pooled_rel_diff_A_vs_B', 'targets_sidecar.energy_fractions', 'targets_sidecar.f2_sum_domain_over_none',
                   'reference.vs_mitsuba_path_image_mean_ratio (no SE: descriptive)', 'reference.image_mean_by_tag', 'kinds.*.ref_dom_fraction',
                   'item.check_sidecar.val_cellmean_vs_f2_rel_l1 (4 samples per cell)', 'timing', 'timing_reference', 'relation.dense_kappa32']
    prov = ('criteria fixed 2026-12-14 (WL132 package X2) before this gated run; parity / bitwise / closure tolerances follow the '
            'contracts in the docstrings; sigma_linear_field_q99 was predeclared in sigma_qualification; targets_z_vs_independent_f2 '
            'reuses the z-std band of optical_132.check_full_order and was gated for the first time here, after earlier ungated runs '
            'had shown its values (disclosed); the multi-light criteria are new with MULTI_LIGHT_RULE. Review repair (X2, 2026-12-14, fixed '
            'before the rerun): sigma_multi_light_superposition moved from criteria to plumbing (exact by definition of the rule: the '
            'per-light parts of AB are the A_B0 / A0_B light lists); sigma_multi_light_control_discriminates stays the discriminating '
            'criterion; gpu_budget_4GB replaced by gpu_budget_4GB_whole_selftest (the earlier figure covered section 7 only; now the '
            'Dr.Jit peak is folded before every clear and the torch reserved peak spans the whole selftest, their sum gated); '
            'reference_visit_recount requires all 5 fixtures (was vacuous on an empty set). Exit code 3 = criteria pass, plumbing failed.')
    return g.result(descriptive, prov)


_DRJIT_PEAK = {'mib': None, 'reads': []}


def _drjit_fold(where):
    """Fold the current Dr.Jit device peak into the whole-selftest maximum (call before every malloc_clear_statistics and at the end)."""
    _, pk = drjit_device_mem()
    _DRJIT_PEAK['reads'].append((where, pk))
    if pk is not None:
        _DRJIT_PEAK['mib'] = pk if _DRJIT_PEAK['mib'] is None else max(_DRJIT_PEAK['mib'], pk)
    return pk


def _drjit_clear(where):
    _drjit_fold(where)
    dr.malloc_clear_statistics()


def selftest(out=OUT_DEV / 'd01_132_selftest.json', quick=False, R=None):
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    _DRJIT_PEAK['mib'] = None; _DRJIT_PEAK['reads'] = []
    out = Path(out).resolve(); side = out.parent          # side outputs next to the record (--out)
    R = {} if R is None else R
    R.update({'stack': stack_info(), 'code': code_manifest(), 'copied': COPIED, 'started': time.strftime('%Y-%m-%d %H:%M:%S')})
    T0 = time.perf_counter()
    basis = CORE.Basis(3, 3, 3, 3)
    cfg_sph = fixture_config('SPH'); cfg_slab = fixture_config('SLAB')

    # ---------------------------------------------------------------- 1. carrier / chart / masses
    t = time.perf_counter()
    be = D01Backend(cfg_sph)
    L = be.L
    ch = be.chart(basis)
    m_an = (CORE.tent_mass(3, torch.float64).view(3, 1) * CORE.tent_mass(3, torch.float64).view(1, 3)).flatten().numpy()
    corners = np.array([[0, 0], [1, 1], [0.5, 0.5], [0.25, 0.75]])
    pid = np.repeat(np.arange(NC), len(corners)); ab = np.tile(corners, (NC, 1))
    uu, vv = ch.uv(pid, be.surface_point(pid, ab[:, 0], ab[:, 1]))
    e9 = np.linspace(0, 1, 9)
    ga_, gb_ = np.meshgrid(e9, e9, indexing='ij')
    pidg = np.repeat(np.arange(NC), 81)
    chp = CORE.Chart.from_points(pidg, be.surface_point(pidg, np.tile(ga_.ravel(), NC), np.tile(gb_.ravel(), NC)), ch.cen, ch.t, ch.b, NC)
    pu = basis.spatial(torch.rand(10000, dtype=torch.float64), torch.rand(10000, dtype=torch.float64)).sum(-1)
    R['carrier_chart'] = {
        'N': be.N, 'layout_N_sphere_cfg': int(L.N), 'index_map': be.index_map(),
        'carrier_is_layout_prefix': bool(np.array_equal(L.PRECT[:NC], np.concatenate([np.full(r[6] * r[7], i) for i, r in enumerate(C.rects())]))),
        'total_area_m2': float(L.PAREA[:NC].sum()), 'expected_area_m2': 9 + 6 + 6 + 6 + 9,
        'chart_uv_vs_ab_max_abs': float(max(np.abs(uu - ab[:, 0]).max(), np.abs(vv - ab[:, 1]).max())),
        'mass_vs_analytic_max_abs': float(np.abs(ch.mass - m_an[None]).max()), 'mass_row_sum_max_dev': float(np.abs(ch.mass.sum(1) - 1).max()),
        'mass_rule': ch.mass_rule, 'hat_partition_of_unity_max_dev': float((pu - 1).abs().max()),
        'from_points_box_vs_analytic_max_abs_m': float(max(np.abs(chp.lo - ch.lo).max(), np.abs(chp.hi - ch.hi).max())),
        'mat_ids_used': sorted(set(int(m) for m in L.PMAT[:NC])), 'mat_rows_shape': list(be.mat_rows().shape), 's': time.perf_counter() - t}

    # ---------------------------------------------------------------- 2. relation
    t = time.perf_counter()
    be_slab = D01Backend(cfg_slab)
    hT, dT, cT = be_slab.ctx.state_rays()
    raw = be_slab.trace_relation()
    okT = hT.reshape(-1) >= 0
    slab_par = {'layout_N': int(be_slab.L.N), 'hit_equal': bool(np.array_equal(raw['hit'], hT.reshape(-1).astype(np.int64))),
                'dbin_equal_on_hits': bool(np.array_equal(raw['dbin'][okT], dT.reshape(-1)[okT].astype(np.int64))),
                'cz_equal': bool(np.array_equal(raw['cz'], cT.reshape(-1))), 'domain_rays': int(raw['domain'].sum()),
                'domain_rays_hit_in_tracer': int((raw['domain'] & okT).sum())}
    hS, dS, cS = be.ctx.state_rays()                         # sphere Layout: 608 patches (draws differ unless parity_layout)
    rawp = be.trace_relation(parity_layout=True)
    hS = hS.reshape(-1).astype(np.int64)[:NC * K]            # tracer rays of the 576 carrier patches (receiver-major prefix)
    okS = hS >= 0
    sph_par = {'layout_N': int(be.L.N), 'rect_hit_equal': bool(np.array_equal(np.where(hS < NC, hS, -1), rawp['hit'])),
               'dbin_equal_on_rect_hits': bool(np.array_equal(rawp['dbin'][okS & (hS < NC)], dS.reshape(-1)[:NC * K][okS & (hS < NC)].astype(np.int64))),
               'tracer_sphere_hits': int((hS >= NC).sum()), 'domain_rays': int(rawp['domain'].sum()),
               'domain_equals_tracer_sphere_hits': bool(np.array_equal(hS >= NC, rawp['domain'])),
               'cz_equal': bool(np.array_equal(rawp['cz'], cS.reshape(-1)[:NC * K]))}
    rel = be.relation(basis, 'cpu')
    mass = torch.as_tensor(ch.mass)
    pid_r = torch.arange(NC).repeat_interleave(rel.K)
    hit = rel.hit
    okh = hit >= 0
    R['relation'] = {
        'slab_parity_with_tracer_state_rays': slab_par, 'sphere_parity_layout_with_tracer_state_rays': sph_par,
        'sphere_default_stats': rel.stats,
        'domain_flag_rays_by_surface': {r[0]: int(rel.domain.view(NC, rel.K)[L.RBASE[i]:L.RBASE[i] + r[6] * r[7]].sum())
                                        for i, r in enumerate(C.rects())},
        'hr_mass_sum_max_dev': float(((rel.hr.double() * mass[pid_r]).sum(1) - 1).abs().max()),
        'hs_partition_on_hits_max_dev': float((rel.hs[okh].double().sum(1) - 1).abs().max()),
        'ga_partition_on_hits_max_dev': float((rel.ga[okh].double().sum(1) - 1).abs().max()),
        'rw_vs_tracer_d01_and_model_d01_path': rw_cross_path(be_slab, be, basis, hT, dT, cT),
        'no_hit_into_domain_or_object_ids': bool(int(hit.max()) < NC)}
    # functional deposit consistency: broadcast sender -> sum_s m_s e_s == scalar flight (S = 3x3, A = 1)
    b31 = CORE.Basis(3, 3, 1, 1)
    rel31 = be.relation(b31, 'cpu')
    rel11 = CORE.Relation(NC, rel31.K, rel31.kappa, rel31.hit, rel31.dbin, rel31.rw)
    g = torch.Generator().manual_seed(132)
    f = {'a': torch.rand(NC, NB, 3, 4, generator=g, dtype=torch.float64)}
    u1 = torch.rand(1, NC, 1, 3, 4, generator=g, dtype=torch.float64)
    e1 = CORE.flight(f, CORE.Relation(NC, rel31.K, rel31.kappa, rel31.hit, rel31.dbin, rel31.rw.double()), u1, CORE.SCALAR)
    rel31d = CORE.Relation(NC, rel31.K, rel31.kappa, rel31.hit, rel31.dbin, rel31.rw.double(), rel31.domain, rel31.hr.double(),
                           rel31.hs.double(), rel31.ga.double())
    e9 = CORE.flight(f, rel31d, u1.expand(1, NC, 9, 3, 4).contiguous(), b31)
    rec = torch.einsum('ns,lnsmc->lnmc', torch.as_tensor(be.chart(b31).mass), e9)
    R['relation']['functional_vs_scalar_flight_rel'] = float((rec - e1[:, :, 0]).abs().max() / e1.abs().max())
    del rel11
    reld = be.relation(basis, 'cpu', kind='dense', kappa_dense=32)
    pid_d = torch.arange(NC).repeat_interleave(reld.K)
    R['relation']['dense_kappa32'] = {'stats': reld.stats, 'K': reld.K,
                                      'hr_mass_sum_max_dev': float(((reld.hr.double() * mass[pid_d]).sum(1) - 1).abs().max()),
                                      'domain_frac': float(reld.domain.float().mean()), 'native_domain_frac': float(rel.domain.float().mean()),
                                      'rw_sum_per_receiver_mean': float(reld.rw.view(NC, -1).double().sum(1).mean()),
                                      'native_rw_sum_per_receiver_mean': float(rel.rw.view(NC, -1).double().sum(1).mean())}
    del reld
    if TR132 is not None:
        rp = side / f'relation132_d01_{cfg_sph["name"]}.pt'             # dev outputs only (package rule; next to --out)
        dig = be.save_relation(rp, rel, basis)
        Bd = TR132.load_relation(rp, 'cpu')
        R['relation']['saved'] = {'path': str(rp.relative_to(REPO)), 'digest': dig, 'reload_digest_ok': Bd.digest == dig,
                                  'reload_hit_equal': bool(torch.equal(Bd.rel.hit, rel.hit)), 'basis': list(Bd.basis),
                                  'geostate_rw_ray': list(Bd.gs.rw_ray.shape)}
    gs = be.geostate('cpu')
    R['relation']['geostate'] = {'hit': list(gs.hit.shape), 'rw_ray': list(gs.rw_ray.shape), 'type': type(gs).__name__}
    R['relation']['s'] = time.perf_counter() - t

    # ---------------------------------------------------------------- 3. source parity, sigma closure, occlusion
    t = time.perf_counter()
    lt = [S8.FIX_LIGHT]
    sT_slab = be_slab.ctx.source(lt)
    s_slab, sg_slab = be_slab.source(lt, basis)
    info_slab = be_slab.last_source_info
    sT_sph = be.ctx.source(lt)
    s_sph_p, sg_sph_p = be.source(lt, basis, parity_layout=True)
    s_sph, sg_sph = be.source(lt, basis)
    info_sph = be.last_source_info
    be_none = D01Backend(fixture_config('NONE'))
    s_none, _ = be_none.source(lt, basis)
    rec = np.einsum('ns,nsmc->nmc', ch.mass, sg_sph.astype(np.float64))
    rec16 = np.einsum('ns,nsmc->nmc', ch.mass, sg_sph.astype(np.float16).astype(np.float64))
    floor = slice(0, 144)
    R['source'] = {
        'slab_vs_tracer_source_max_abs': float(np.abs(s_slab - sT_slab).max()), 'slab_bitwise': bool(np.array_equal(s_slab, sT_slab)),
        'sphere_parity_layout_vs_tracer_rect_max_abs': float(np.abs(s_sph_p - sT_sph[:NC]).max()),
        'sphere_parity_layout_bitwise': bool(np.array_equal(s_sph_p, sT_sph[:NC])),
        'sigma_rule': 'hat_area (F2 fix)', 'sigma_info_sphere': info_sph, 'sigma_info_slab': info_slab,
        'sigma_closure_rel_max': _rel(rec, s_sph), 'sigma_closure_float16_rel_l1': float(np.abs(rec16 - s_sph).sum() / np.abs(s_sph).sum()),
        'sigma_min': float(sg_sph.min()),
        'sigma_closure_slab_rel_max': _rel(np.einsum('ns,nsmc->nmc', ch.mass, sg_slab.astype(np.float64)), s_slab),
        'floor_irradiance_sum_sphere_over_none': float(s_sph[floor].sum() / s_none[floor].sum()),
        'patches_shadowed_by_sphere_gt20pct': int(((s_sph.sum((1, 2)) < 0.8 * s_none.sum((1, 2))) & (s_none.sum((1, 2)) > 0)).sum()),
        'cost_s_per_light': {'native_s': info_sph['seconds_s'], 'sigma': info_sph['seconds_sigma']}}
    R['source']['sigma_qualification'] = sigma_qualification(be, basis, lt, s_sph, sg_sph, quick)
    R['source']['multi_light'] = multi_light_check(basis)
    R['source']['s'] = time.perf_counter() - t

    # ---------------------------------------------------------------- 4. probe targets: sidecar vs f2 (z-scores)
    t = time.perf_counter()
    spp4 = 8 if quick else 32
    A = be.probe_targets(S8.FIX_LIGHT, spp4, 1320991, KSTAR, side_spp=spp4, moments=True)
    Bt = be.probe_targets(S8.FIX_LIGHT, spp4, 1320992, KSTAR, side_spp=0, moments=True)
    sd = A['side']
    ok = sd['ok']; sl = sd['pid'].astype(np.int64) * NB + sd['bn'].astype(np.int64)
    n_s = np.bincount(sl[ok], minlength=NC * NB).astype(np.float64)
    m_s = np.stack([np.bincount(sl[ok], weights=sd['val'][ok, c].astype(np.float64), minlength=NC * NB) for c in range(3)], 1) / np.maximum(n_s, 1)[:, None]
    q_s = np.stack([np.bincount(sl[ok], weights=sd['val'][ok, c].astype(np.float64) ** 2, minlength=NC * NB) for c in range(3)], 1) / np.maximum(n_s, 1)[:, None]
    var_s = np.maximum(q_s - m_s ** 2, 0) * n_s[:, None] / np.maximum(n_s - 1, 1)[:, None]
    nB = Bt['cnt'].reshape(-1).astype(np.float64)
    mB = Bt['f2'].reshape(-1, 3).astype(np.float64)
    varB = np.maximum(Bt['m2_f2'].reshape(-1, 3) - mB ** 2, 0) * nB[:, None] / np.maximum(nB - 1, 1)[:, None]
    se = np.sqrt(var_s / np.maximum(n_s, 1)[:, None] + varB / np.maximum(nB, 1)[:, None])
    use = (se > 0) & (n_s[:, None] > 1) & (nB[:, None] > 1)
    z = (m_s - mB)[use] / se[use]
    R['targets_sidecar'] = {
        'config': cfg_sph['name'], 'spp': spp4, 'kstar': KSTAR, 'stats_A': A['stats'], 'stats_B': Bt['stats'],
        'sidecar_M': int(len(ok)), 'sidecar_ok_frac': float(ok.mean()),
        'plumbing': {'sidecar_mean_vs_same_run_f2_rel_max': _rel(m_s, A['f2'].reshape(-1, 3)),
                     'label': 'plumbing only: the sidecar is a subset of the same f2 run (here all its probes), so this compares f2 '
                              'with itself (bookkeeping / dtype check); the estimand check is z_vs_independent_f2'},
        'sidecar_independence': SIDECAR_NOTE,
        'sidecar_coords_in_range': bool(all(float(sd[k_][ok].min()) >= 0 and float(sd[k_][ok].max()) <= 1 for k_ in ('u', 'v', 'tz', 'tp'))),
        'z_vs_independent_f2': {'cells_channels': int(use.sum()), 'mean': float(z.mean()), 'std': float(z.std()),
                                'frac_abs_gt3': float((np.abs(z) > 3).mean()), 'frac_abs_gt4': float((np.abs(z) > 4).mean()),
                                'max_abs': float(np.abs(z).max())},
        'pooled_rel_diff_A_vs_B': {k_: float(np.abs(A[k_] - Bt[k_]).sum() / max(np.abs(Bt[k_]).sum(), 1e-30)) for k_ in ('f2', 'fh', 'fhF')},
        'energy_fractions': {k_: float(A[k_].sum() / max((A['f2'] + A['fhF']).sum(), 1e-30)) for k_ in ('f2', 'fh', 'fhF')},
        's': time.perf_counter() - t}
    # ownership effect (descriptive): probe f2 on the same seed without the object (pure room) vs with the domain
    Nn = be_none.probe_targets(S8.FIX_LIGHT, spp4, 1320991, 6, side_spp=0)
    R['targets_sidecar']['f2_sum_domain_over_none'] = float(A['f2'].sum() / max(Nn['f2'].sum(), 1e-30))

    # ---------------------------------------------------------------- 5. tagged reference: closure, tracer parity, R0 count, Mitsuba
    t = time.perf_counter()
    res, spp5 = 64, (8 if quick else 16)
    ref, rinfo = be.reference_tagged(spp5, 1320501, res=res, chunk=16)
    tot = ref[:, :, 0]; csum = ref[:, :, CLASS_TAGS].sum(2)
    ctxT = Ctx132(cfg_sph, 'V0', res)
    dec = ctxT.camera(spp5, 1320501, chunk=16)            # unchanged tracer_d01.Ctx.camera on the same scene and seed
    tracer_cmp = {}
    tracer_cmp['total_rel_max'] = _rel(tot, dec[:, :, TD.B_TOTAL])
    tracer_cmp['total_image_ratio'] = float(tot.sum() / dec[:, :, TD.B_TOTAL].sum())
    emitvis = ref[:, :, 1] + ref[:, :, CHAIN0:CHAIN0 + 3].sum(2)
    tracer_cmp['emitvis_rel_max'] = _rel(emitvis, dec[:, :, TD.B_EMITVIS])
    names = {n_: i for i, n_ in enumerate(TAG_NAMES)}
    for ei, e in enumerate(('E1', 'E2', 'HIGH')):
        for un, fam in ((0, 'REACH'), (1, 'UNREACH')):
            mine = sum(ref[:, :, names[n_]] for n_ in TAG_NAMES if n_.startswith(e + '_') and n_.endswith('_' + fam))
            if un:
                mine = mine - ref[:, :, CHAIN0 + ei]
            trc = dec[:, :, TD.bucket_rule(0, un, ei)]
            tracer_cmp[f'R0_{e}_{fam}_abs_max'] = float(np.abs(mine - trc).max())
        dm = sum(ref[:, :, names[n_]] for n_ in TAG_NAMES if n_.startswith(e + '_dom'))
        tracer_cmp[f'dmed_{e}_sum'] = float(dm.sum() / (res * res))
    img = {n_: float(ref[:, :, i].mean()) for i, n_ in enumerate(TAG_NAMES)}
    R['reference'] = {'config': cfg_sph['name'], 'res': res, 'spp': spp5, 'info': rinfo,
                      'closure_abs_max': float(np.abs(csum - tot).max()), 'closure_rel_max': _rel(csum, tot),
                      'tracer_camera_parity': tracer_cmp, 'image_mean_by_tag': img, 'total_pixel_max': float(np.abs(tot).max())}
    R['reference']['visit_split'] = split_checks(be, ref, spp5, 1320501, res)
    R['reference']['visit_recount'] = visit_recount(spp=4 if quick else 8)
    # R0 counting: rays straight down through the sphere centre (interface interactions = events): first opaque vertex on the floor
    # must carry an odd event count >= 3, on the ceiling an even count >= 2
    R['reference']['R0_counting_probe'] = r0_count_probe(be)
    # Mitsuba path integrator (independent), image mean ratio
    if not quick:
        mref = mitsuba_path(cfg_sph, res, 128, 1320777)
        refm, _ = be.reference_tagged(128, 1320778, res=res, chunk=32)
        R['reference']['vs_mitsuba_path_image_mean_ratio'] = float(refm[:, :, 0].mean() / mref.mean())
    R['reference']['s'] = time.perf_counter() - t

    # ---------------------------------------------------------------- 6. every domain kind: smoke (relation counts, source, closure)
    t = time.perf_counter()
    kinds = {}
    for fx in ('SPH', 'RSPH', 'SLAB', 'PRISM', 'TSPH'):
        b_ = D01Backend(fixture_config(fx), res=32)
        rl = b_.relation(basis, 'cpu')
        s_, sg_ = b_.source(None, basis)
        rr, _ = b_.reference_tagged(4, 1320601, res=32, chunk=4)
        si_ = b_.last_source_info
        kinds[fx] = {'relation': rl.stats, 's_sum': float(s_.sum()),
                     'sigma_fallback': {k_: si_.get(k_) for k_ in ('fallback_broadcast_cells', 'fallback_share_of_s', 's_zero_cells_with_sigma_hat_pos',
                                                                    'identity_sum_m_sigma_vs_s_rel_max', 'seconds_sigma')},
                     'sigma_closure_rel': _rel(np.einsum('ns,nsmc->nmc', b_.chart(basis).mass, sg_.astype(np.float64)), s_),
                     'ref_closure_rel': _rel(rr[:, :, CLASS_TAGS].sum(2), rr[:, :, 0]),
                     'ref_dom_fraction': float(sum(rr[:, :, i].sum() for i, n_ in enumerate(TAG_NAMES) if '_dom_' in n_) / max(rr[:, :, 0].sum(), 1e-30)),
                     'revision': b_.revision()}
    kinds['sampler'] = {sp: [sample_config(sp, i)['name'] for i in range(4)] for sp in ('train', 'val', 'src')}
    c_tr, c_src = sample_config('train', 1), sample_config('src', 1)
    kinds['sampler']['src_same_geometry_as_train'] = bool(c_tr['t'] == c_src['t'] and c_tr['R'] == c_src['R'] and c_tr['lights'] != c_src['lights'])
    kinds['s'] = time.perf_counter() - t
    R['kinds'] = kinds

    # ---------------------------------------------------------------- 7. timing at protocol-like sample counts
    t = time.perf_counter()
    _drjit_clear('before section 7 (covers sections 1-6)')
    spp7 = 8 if quick else 64
    cfgt = sample_config('train', 3)                     # a PRISM item
    bt = D01Backend(cfgt)
    t1 = time.perf_counter(); s7, sg7 = bt.source([cfgt['lights'][0]], basis); t_src = time.perf_counter() - t1
    t1 = time.perf_counter(); r7 = bt.probe_targets(cfgt['lights'][0], spp7, 1320888, KSTAR, side_spp=16); t_tgt = time.perf_counter() - t1
    t1 = time.perf_counter(); _ = bt.relation(basis, 'cpu'); t_rel = time.perf_counter() - t1
    used, peak = drjit_device_mem()
    side_bytes = sum(v.nbytes for v in r7['side'].values())
    _drjit_clear('section 7 after targets / relation')
    t1 = time.perf_counter(); _ = bt.reference_tagged(16 if quick else 64, 1320889, res=128, chunk=16); t_ref = time.perf_counter() - t1
    _, peak_ref = drjit_device_mem()
    R['timing_reference'] = {'res': 128, 'spp': 16 if quick else 64, 'seconds': t_ref, 'drjit_device_peak_mib': peak_ref}
    R['timing'] = {'config': cfgt['name'], 'spp_per_patch_bin': spp7, 'kstar': KSTAR, 'probes': NC * NB * spp7,
                   'source_s_per_light': t_src, 'source_split_s': {'native_s': bt.last_source_info['seconds_s'],
                                                                   'sigma': bt.last_source_info['seconds_sigma']},
                   'sigma_fallback': {k_: bt.last_source_info.get(k_) for k_ in ('fallback_broadcast_cells', 'fallback_share_of_s',
                                                                                  's_zero_cells_with_sigma_hat_pos')},
                   'targets_s_per_light': t_tgt, 'relation_s': t_rel, 'stats': r7['stats'],
                   'drjit_device_peak_mib': peak, 'drjit_device_used_mib': used,
                   'torch_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
                   'sidecar_bytes_per_light_16spp': int(side_bytes),
                   'projection': {'train_item_4lights_64spp_s': 4 * (t_src + t_tgt * 64 / spp7) + t_rel,
                                  'val_item_4lights_2x128spp_s': 4 * (t_src + 2 * t_tgt * 128 / spp7) + t_rel},
                   's': time.perf_counter() - t}

    # ---------------------------------------------------------------- 8. item writer -> train132.Item / check_sidecar (small spp)
    t = time.perf_counter()
    if TR132 is not None:
        root = side / 'd01_132_items'
        cfg8 = sample_config('val', 0)
        for p_ in (root / 'val').glob('g0000*'):
            p_.unlink()
        info8 = make_item(cfg8, root, 'val', 0, 4 if quick else 8, halves=2, kstar=KSTAR, side_spp=4, basis=basis)
        it = TR132.Item(root / 'val' / 'g0000.npz', 'F')
        dd = it.load()
        bt8 = TR132.to_device(dd, 'cpu')
        z8 = np.load(root / 'val' / 'g0000.npz')
        rp = root / json.loads(str(z8['meta']))['relation']['path']
        B8 = TR132.load_relation(rp, 'cpu')
        chk = TR132.check_sidecar(bt8, B8.mass, B8.gs.N, basis.S)
        R['item'] = {'config': cfg8['name'], 'seconds': info8['seconds'], 'keys': sorted(z8.files), 'sidecar_found': it.sidecar is not None,
                     'shapes': {k_: list(np.shape(dd[k_])) for k_ in ('s', 'f2', 'fh', 'sigma', 'pid', 'val')}, 'check_sidecar': chk,
                     'relation_digest_ok': B8.digest == json.loads(str(z8['meta']))['relation']['digest'], 's': time.perf_counter() - t}
    _drjit_fold('end of selftest (after section 8)')
    tr = torch.cuda.max_memory_reserved() / 2 ** 20 if torch.cuda.is_available() else 0.0
    ta = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0
    R['gpu_memory_whole_selftest'] = {
        'drjit_device_peak_mib': _DRJIT_PEAK['mib'], 'drjit_peak_reads': list(_DRJIT_PEAK['reads']),
        'torch_reserved_peak_mib': tr, 'torch_allocated_peak_mib': ta,
        'combined_upper_bound_mib': (_DRJIT_PEAK['mib'] or 0.0) + tr,
        'scope': ('whole selftest: torch peaks reset once at the start and never again; the Dr.Jit whos_str device peak is read before '
                  'every malloc_clear_statistics and at the end and the maximum kept; the sum of the two allocator peaks bounds their '
                  'simultaneous total from above; CUDA context and OptiX / driver allocations are not included')}
    R['total_s'] = time.perf_counter() - T0
    R['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    R['gate'] = gate_d01(R)
    R['all_pass'] = R['gate']['all_pass']
    write_json(out, R)
    print(json.dumps({'all_pass': R['all_pass'], 'failed_criteria': R['gate']['failed_criteria'],
                      'plumbing_failed': R['gate']['plumbing_failed'], 'total_s': R['total_s']}, indent=1, default=_js))
    return R


def exit_code(R):
    """0 all criteria pass and no plumbing failed; 1 a criterion failed (all_pass false); 3 every criterion passes but a plumbing
    check failed (all_pass stays true by the gating rule; the nonzero sub-code and a stderr warning make the failure visible)."""
    if R.get('all_pass') is not True:
        return 1
    pf = R.get('gate', {}).get('plumbing_failed', [])
    if pf:
        print(f'WARNING: all_pass true but plumbing checks failed: {pf} (exit code 3)', file=sys.stderr)
        return 3
    return 0


def write_json(out, R):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, default=_js), encoding='utf8', newline='\n')


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def mitsuba_path(cfg, res, spp, seed):
    """Mitsuba's own 'path' integrator (independent physical reference; tracer_d01.reference semantics, scene_dict132)."""
    tcfg = tracer_cfg(cfg)
    d = scene_dict132(tcfg, 'V0', res)
    d['integrator'] = {'type': 'path', 'max_depth': TD.MAXD, 'rr_depth': TD.MAXD}
    d['sensor'] = TD.sensor_dict('V0', res, min(spp, 64), seed)
    sc = mi.load_dict(d)
    acc = np.zeros((res, res, 3)); n = 0
    for k in range(-(-spp // 64)):
        s = min(64, spp - k * 64)
        acc += s * np.array(mi.render(sc, spp=s, seed=TD.s32(seed * 100003 + k)), np.float64); n += s
    return acc / n


def _q(x):
    x = np.asarray(x, np.float64).ravel()
    if x.size == 0:
        return None
    return {'n': int(x.size), 'q50': float(np.quantile(x, 0.5)), 'q90': float(np.quantile(x, 0.9)), 'q99': float(np.quantile(x, 0.99)),
            'max': float(x.max()), 'mean': float(x.mean())}


def sigma_qualification(be, basis, lights, s, sigma, quick=False, n_sub=64):
    """Qualification of the F2 functional source (selftest section 3). (a) uniform field (construction check of the ratio estimator);
    (b) linear field E = a + b u + c v vs the exact hat-weighted average (exact piecewise polynomial integration), target q99 < 2 %;
    (c) real light: sigma_hat / sigma vs an independent converged estimate (>= 4096 points per patch, other points and light samples)
    on a random 64-patch subset, errors vs standard errors; native s vs the converged patch mean (record); (d) old vs new per-node
    pattern on the uniform and linear fields."""
    ch = be.chart(basis); act = ch.active; S = basis.S
    out = {}
    rng = np.random.default_rng(1320431)
    a_, b_ = stratified_points(Q_SIGMA, SIGMA_SEED)
    pr = np.repeat(np.arange(NC), Q_SIGMA)
    u, v = ch.uv(pr, be.surface_point(pr, a_.ravel().astype(np.float64), b_.ravel().astype(np.float64)))
    # (a) uniform field, per-patch constant
    E0 = rng.uniform(0.5, 2.0, NC)
    shu = be.sigma_hat(None, basis, E=np.repeat(E0, Q_SIGMA).reshape(NC, Q_SIGMA, 1, 1))
    ru = shu['sig_hat'][:, :, 0, 0] / E0[:, None]
    sig_u, cnt_u = rescale_sigma(shu['sig_hat'], E0.reshape(NC, 1, 1), ch.mass)
    ru_full = sig_u[:, :, 0, 0].astype(np.float32).astype(np.float64) / E0[:, None]
    out['a_uniform'] = {'label': 'construction check (self-normalised ratio estimator: cannot deviate beyond rounding)',
                        'active_nodes': int(act.sum()), 'sigma_hat_over_E_max_abs_dev': float(np.abs(ru[act] - 1).max()),
                        'after_rescale_float32_over_E_max_abs_dev': float(np.abs(ru_full[act] - 1).max())}
    # (b) linear field
    coef = np.stack([rng.uniform(2.0, 3.0, NC), rng.uniform(-1.0, 1.0, NC), rng.uniform(-1.0, 1.0, NC)], 1)
    El = (coef[pr, 0] + coef[pr, 1] * u + coef[pr, 2] * v).reshape(NC, Q_SIGMA, 1, 1)
    shl = be.sigma_hat(None, basis, E=El)
    ex = linear_field_hat_average(basis, coef)
    rel_new = np.abs(shl['sig_hat'][:, :, 0, 0] - ex) / np.abs(ex)
    # wrong-orientation control: the same estimate against the exact average of the u <-> v swapped field (must disagree)
    ex_sw = linear_field_hat_average(basis, coef[:, [0, 2, 1]])
    out['b_linear'] = {'field': 'E = a + b u + c v, a ~ U(2, 3), b, c ~ U(-1, 1) per patch (rng 1320431)',
                       'exact': 'piecewise 2-point Gauss-Legendre of the tent products (exact for degree <= 3)',
                       'rel_err_active_nodes': _q(rel_new[act]), 'target_q99': 0.02,
                       'pass_q99_lt_2pct': bool(np.quantile(rel_new[act], 0.99) < 0.02),
                       'control_uv_swapped_exact_rel_err_q50': float(np.quantile(np.abs(shl['sig_hat'][:, :, 0, 0] - ex_sw)[act] / np.abs(ex_sw[act]), 0.5))}
    # (d) old rule (native psrc points, h_s / m_s weights) on the same uniform / linear fields
    up = np.random.default_rng(1301).random((2, NC, C.PSRC)).astype(np.float32)
    ho = be.point_hats(basis, np.arange(NC), up[0], up[1])                                   # [NC, PSRC, S]
    pro = np.repeat(np.arange(NC), C.PSRC)
    uo, vo = ch.uv(pro, be.surface_point(pro, up[0].ravel().astype(np.float64), up[1].ravel().astype(np.float64)))
    Elo = (coef[pro, 0] + coef[pro, 1] * uo + coef[pro, 2] * vo).reshape(NC, C.PSRC)
    old_u = ho.sum(1) / (C.PSRC * ch.mass)
    old_l = (ho * Elo[..., None]).sum(1) / (C.PSRC * ch.mass)
    out['d_old_vs_new'] = {
        'uniform_field_rel_sd_of_sigma_over_E': {'old_native_points': float(old_u[act].std() / old_u[act].mean()),
                                                 'new_hat_area_after_rescale': float(ru_full[act].std() / ru_full[act].mean()),
                                                 'label_new': 'construction check (ratio estimator + rescale to s = E0 force sigma / E = 1; '
                                                              'cannot fail beyond rounding); only the old value is informative'},
        'informative_comparison': 'linear_field_rel_err_vs_exact (old vs new on the same exact hat averages) and the old uniform-field '
                                  'rel SD / range; the new uniform-field value is a construction check',
        'uniform_field_old_range': [float(old_u[act].min()), float(old_u[act].max())],
        'linear_field_rel_err_vs_exact': {'old_native_points': _q((np.abs(old_l - ex) / np.abs(ex))[act]),
                                          'new_hat_area_sigma_hat': _q(rel_new[act])}}
    # (c) real light: main estimate (same seeds as the source) vs an independent converged estimate on a patch subset
    t0 = time.perf_counter()
    main = be.sigma_hat(lights, basis, want_se=True)
    t_main = time.perf_counter() - t0
    sig_re, cnt = rescale_sigma(main['sig_hat'], s, ch.mass)
    sub = np.sort(np.random.default_rng(1320415).choice(NC, n_sub, replace=False))
    q_conv = 1024 if quick else 4096
    t0 = time.perf_counter()
    conv = be.sigma_hat(lights, basis, q=q_conv, seed=SIGMA_SEED_CONV, pids=sub, want_se=True)
    t_conv = time.perf_counter() - t0
    # independent replicate of the main 256-point estimate (other points and light samples): scale for the main-vs-converged numbers
    rep_ = be.sigma_hat(lights, basis, q=Q_SIGMA, seed=SIGMA_SEED_REP, pids=sub)
    m_sh = main['sig_hat'][sub]; c_sh = conv['sig_hat']
    d = m_sh - c_sh
    se = np.sqrt(main['se'][sub] ** 2 + conv['se'] ** 2)
    use = se > 0
    z = d[use] / se[use]
    big = np.zeros(d.shape, bool); big[use] = np.abs(z) > 3
    den = np.abs(c_sh).sum((2, 3))
    nz = den > 0
    node_rel = np.abs(d).sum((2, 3))[nz] / den[nz]
    conv_re, _ = rescale_sigma(c_sh, s[sub], ch.mass[sub])
    dd = sigma[sub].astype(np.float64) - conv_re
    den_re = np.abs(conv_re).sum((2, 3)); nz_re = den_re > 0
    node_rel_re = np.abs(dd).sum((2, 3))[nz_re] / den_re[nz_re]
    node_rel_final_vs_conv_hat = np.abs(sigma[sub].astype(np.float64) - c_sh).sum((2, 3))[nz] / den[nz]
    rl1 = lambda x, y: float(np.abs(x - y).sum() / max(np.abs(y).sum(), 1e-300))
    sc = conv['mean_E']
    s_new_mean = np.einsum('ns,nsmc->nmc', ch.mass[sub], m_sh)
    sb = lambda x, y: float((x - y).sum() / max(np.abs(y).sum(), 1e-300))
    zpos = (m_sh[use] > 0) & (c_sh[use] > 0)
    tot_m = m_sh.sum((2, 3)); tot_c = c_sh.sum((2, 3)); okt = tot_c > 0
    out['c_real_light'] = {
        'label': 'descriptive (no predeclared pass rule); the estimand check is the signed pooled bias, reported against an independent '
                 '256-point replicate as its scale',
        'config': be.cfg['name'], 'light': lights, 'patches': int(n_sub), 'subset_seed': 1320415,
        'replicate': {'q': Q_SIGMA, 'points_seed': SIGMA_SEED_REP, 'light_seed_family': SIGMA_SEED_REP + 1},
        'signed_pooled_bias_vs_converged': {'main': sb(m_sh, c_sh), 'replicate': sb(rep_['sig_hat'], c_sh),
                                            'definition': 'sum(estimate - converged) / sum(|converged|) over the 64-patch subset'},
        'pooled_rel_l1_vs_converged': {'main': rl1(m_sh, c_sh), 'replicate': rl1(rep_['sig_hat'], c_sh)},
        'per_node_total_ratio_main_over_converged_q01_q50_q99': [float(x) for x in np.quantile(tot_m[okt] / tot_c[okt], [0.01, 0.5, 0.99])],
        'z_mean_cells_main_and_converged_positive': float(z[zpos].mean()) if zpos.any() else None,
        'z_mean_note': 'the negative overall z mean comes from the SE estimated on the same sample (cells with a low estimate get a low '
                       'SE) in sparse bins and from bins where the main estimate is 0 (SE 0, z only from the converged SE); the '
                       'signed pooled bias is the mass-level check',
        'converged': {'q': q_conv, 'points_seed': SIGMA_SEED_CONV, 'light_samples': 64, 'seconds': t_conv},
        'determinism_plumbing_source_sigma_reproduced_bitwise': bool(np.array_equal(sig_re.astype(np.float32), sigma)),
        'sigma_hat_vs_converged_z': {'cells_channels': int(use.sum()), 'mean': float(z.mean()), 'std': float(z.std()),
                                     'frac_abs_gt3': float((np.abs(z) > 3).mean()), 'frac_abs_gt4': float((np.abs(z) > 4).mean()),
                                     'max_abs': float(np.abs(z).max()),
                                     'se_note': 'delta-method SE of the ratio with iid points (conservative for stratified points)'},
        'z_tail_abs_gt3': {'cells': int(big.sum()), 'share_of_converged_mass': float(np.abs(c_sh)[big].sum() / max(np.abs(c_sh).sum(), 1e-300)),
                           'cells_with_main_estimate_zero': int((big & (m_sh == 0)).sum()),
                           'note': 'main estimate 0 -> its delta-method SE is 0 (bin unobserved by the 256-point quadrature)'},
        'sigma_hat_vs_converged_node_rel_l1': _q(node_rel),
        'sigma_hat_vs_converged_pooled_rel_l1': rl1(m_sh, c_sh),
        'sigma_final_vs_converged_rescaled_to_same_s_node_rel_l1': _q(node_rel_re),
        'sigma_final_vs_converged_hat_node_rel_l1_descriptive': _q(node_rel_final_vs_conv_hat),
        'median_rel_se_main_over_value': float(np.median((main['se'][sub][use] / np.maximum(np.abs(m_sh[use]), 1e-300)))),
        'native_s_vs_converged_patch_mean_rel_l1_cells': rl1(s[sub], sc),
        'new_quadrature_patch_mean_vs_converged_rel_l1_cells': rl1(s_new_mean, sc),
        'native_s_record_optical_132': '0.135 cell rel L1 at 64 x 64 gather points (optical_132 check_deposit_semantics, NONE fixture)',
        'seconds_main_estimate_full_576': t_main}
    return out


def split_checks(be, ref, spp, seed, res):
    """reference_tagged(split=True) on the same scene / seed as `ref`: (1) closure of the split to the tags -- NOT exact: the split is
    a separate float32 atomic buffer, so it closes to float32 accumulation order (every contribution is scattered to exactly one
    sub-bucket, so this is mainly an index-layout check); a consumer that needs exact closure must take the tag totals of the split
    run as vsplit.sum((3, 4)); (2) consistency / plumbing of the visit / room counters against the tag state (dmed, camdom): opaque
    tags carry no visit, domain tags at least one, CAM tags 0 room vertices, LS / MID tags >= 1 room vertex, EMIT (0, 0). These
    hold by construction of walk_tagged (dmed and nvis share the predicate, camdom forces nroom 0) and only guard against coding
    slips in the counter update; the evidence check of multi-visit counting and of the nroom freeze is visit_recount (independent
    per-depth recount); (3) main output with split=True vs the earlier split=False run (same seed); (4) descriptive image means of
    the split HIGH domain tags."""
    ref2, info2, vs = be.reference_tagged(spp, seed, res=res, chunk=16, split=True)
    names = {n_: i for i, n_ in enumerate(TAG_NAMES)}
    ssum = vs.sum((3, 4))
    absmax = lambda x: float(np.abs(x).max()) if x.size else 0.0
    tot_abs = max(float(np.abs(ref2[:, :, 0]).max()), 1e-30)
    viol = {}
    opq = [i for n_, i in names.items() if '_opq_' in n_]
    dom = [i for n_, i in names.items() if '_dom_' in n_]
    cam = [i for n_, i in names.items() if '_dom_CAM_' in n_]
    lsmid = [i for n_, i in names.items() if '_dom_LS_' in n_ or '_dom_MID_' in n_]
    viol['opaque_tags_with_visits_abs_max'] = absmax(vs[:, :, opq, 1:])
    viol['domain_tags_without_visit_abs_max'] = absmax(vs[:, :, dom, 0])
    viol['cam_tags_with_room_ge1_abs_max'] = absmax(vs[:, :, cam, :, 1:])
    viol['ls_mid_tags_with_room0_abs_max'] = absmax(vs[:, :, lsmid, :, 0])
    viol['emit_outside_v0r0_abs_max'] = absmax(vs[:, :, names['EMIT']].reshape(res, res, -1, 3)[:, :, 1:])
    viol['total_pixel_max_for_scale'] = tot_abs
    viol['all_zero'] = bool(all(v == 0.0 for k_, v in viol.items() if k_.endswith('abs_max')))
    viol['label'] = ('consistency / plumbing: true by construction of walk_tagged (guards against coding slips in the counter update); '
                     'not evidence for multi-visit counting or the nroom freeze (see visit_recount)')
    img = {}
    for n_ in ('HIGH_dom_CAM_REACH', 'HIGH_dom_CAM_UNREACH', 'HIGH_dom_LS_REACH', 'HIGH_dom_LS_UNREACH', 'HIGH_dom_MID_REACH',
               'HIGH_dom_MID_UNREACH', 'E2_dom_LS_UNREACH', 'TOTAL'):
        m = vs[:, :, names[n_]].mean((0, 1)).sum(-1)
        img[n_] = {f'{SPLIT_VIS[a]}_{SPLIT_ROOM[b]}': float(m[a, b]) for a in range(len(SPLIT_VIS)) for b in range(len(SPLIT_ROOM))
                   if m[a, b] != 0.0}
    return {'closure_split_to_tags_rel_max': _rel(ssum, ref2), 'closure_split_to_tags_abs_max': float(np.abs(ssum - ref2).max()),
            'closure_note': 'float32 accumulation order (separate atomic buffer), not exact; exact closure only for the derived totals '
                            'vsplit.sum((3, 4)); the main output itself stays bitwise equal to split=False',
            'counter_consistency': viol, 'main_output_split_vs_nosplit_rel_max': _rel(ref2, ref),
            'main_output_split_vs_nosplit_bitwise': bool(np.array_equal(ref2, ref)),
            'image_mean_rgbsum_by_split': img, 'seconds': info2['seconds'], 'axes': info2['split_axes'],
            'shape': list(vs.shape)}


def visit_recount(fxs=('SPH', 'RSPH', 'SLAB', 'PRISM', 'TSPH'), res=64, spp=8, seed=1320511):
    """Evidence check of the visit / room counters of walk_tagged (the quantities behind reference_tagged(split=True)): camera paths
    of each fixture are walked with an on_vertex hook that records, per depth, the active mask, the domain predicate of the vertex
    and walk_tagged's counters (nvis, nroom). The counters are recomputed in numpy with a different formulation: nvis_d = number of
    run starts (domain vertex whose predecessor is not a domain vertex) among vertices <= d (cumulative sum), nroom_d = number of
    active opaque vertices <= d that lie before the path's first domain vertex (index comparison with argmax). Pass: zero mismatches
    at every active vertex. Discrimination controls (must disagree): nvis counted per domain vertex (no run merging) and nroom
    without the freeze after the first visit."""
    out = {}
    for fx in fxs:
        be_ = D01Backend(fixture_config(fx), res=res)
        ctx = Ctx132(be_.cfg, be_.cam, res)
        n = res * res * spp
        sampler = TD.Rng(seed * 1000003, n)
        idx = dr.arange(U, n); pix = idx // spp
        px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
        ray, _ = ctx.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        rec = []
        diel = B_(bool(ctx.obj_diel))

        def on_contrib(*a, **k):
            return None

        def on_vertex(si, ray_, st, newev, mask):
            dom = mask & si.is_valid() & dr.eq(si.shape, ctx.obj) & diel
            item = (B_(mask), dom, U(st['nvis']), U(st['nroom']))
            dr.eval(*item)
            rec.append(item)

        st = ctx.init_state(n)
        ctx.walk_tagged(sampler, ray, st, on_contrib, on_vertex)
        dr.sync_thread()
        M = np.stack([np.asarray(r[0]) for r in rec]).astype(bool)
        D = np.stack([np.asarray(r[1]) for r in rec]).astype(bool) & M
        NV = np.stack([np.asarray(r[2]) for r in rec]).astype(np.int64)
        NR = np.stack([np.asarray(r[3]) for r in rec]).astype(np.int64)
        nd = M.shape[0]
        prevD = np.vstack([np.zeros((1, n), bool), D[:-1]])
        nvis_ref = np.cumsum(D & ~prevD, 0)
        first = np.where(D.any(0), D.argmax(0), nd)                   # first domain vertex depth (nd: never)
        before = np.arange(nd)[:, None] < first[None, :]
        nroom_ref = np.cumsum(M & ~D & before, 0)
        ctl_nvis = np.cumsum(D, 0)                                   # control: every domain vertex counted
        ctl_nroom = np.cumsum(M & ~D, 0)                             # control: no freeze after the first visit
        mm = lambda a, b: int((M & (a != b)).sum())
        fin_v = nvis_ref.max(0)
        room_after = (M & ~D & ~before).any(0)
        out[fx] = {'paths': int(n), 'vertices': int(M.sum()), 'depths': int(nd),
                   'paths_ge1_visit': int((fin_v >= 1).sum()), 'paths_ge2_visits': int((fin_v >= 2).sum()),
                   'paths_ge3_visits': int((fin_v >= 3).sum()), 'paths_room_vertex_after_first_visit': int(room_after.sum()),
                   'nvis_mismatch_vertices': mm(NV, nvis_ref), 'nroom_mismatch_vertices': mm(NR, nroom_ref),
                   'control_nvis_per_vertex_mismatch_vertices': mm(NV, ctl_nvis),
                   'control_nroom_unfrozen_mismatch_vertices': mm(NR, ctl_nroom)}
        out[fx]['pass'] = bool(out[fx]['nvis_mismatch_vertices'] == 0 and out[fx]['nroom_mismatch_vertices'] == 0)
        out[fx]['controls_discriminate'] = bool(out[fx]['control_nvis_per_vertex_mismatch_vertices'] > 0
                                                and out[fx]['control_nroom_unfrozen_mismatch_vertices'] > 0)
        del rec, st, sampler, ray
    out['all_pass'] = bool(all(v['pass'] for v in out.values() if isinstance(v, dict)))
    out['label'] = 'evidence (can fail): independent numpy recount of nvis / nroom at every active vertex of camera paths'
    out['settings'] = {'res': res, 'spp': spp, 'seed': seed, 'maxd': TD.MAXD}
    return out


def rw_cross_path(be_slab, be_sph, basis, hT, dT, cT):
    """Relation quadrature weights rw against the historical path: tracer_d01.Ctx.state_rays (cos theta cz of its own rays) ->
    model_d01.GeoState (its own rw = cz * DOMEGA / KAPPA arithmetic). Slab Layout: default draws (identical to the tracer's);
    sphere Layout: parity_layout draws. Can fail on a ray-order, cosine or measure mismatch (replaces the former self-comparison)."""
    import model_d01 as MD                    # imported unchanged (legacy D01 model; only GeoState is used)
    out = {}
    for name, b_, par, trc in (('slab', be_slab, False, (hT, dT, cT)), ('sphere', be_sph, True, None)):
        if trc is None:
            trc = b_.ctx.state_rays()
        L = b_.L
        z = {'pc': L.PC, 'pn': L.PN, 'pt': L.PT, 'parea': L.PAREA, 'pmat': L.PMAT, 'hit': trc[0], 'dbin': trc[1], 'cz': trc[2]}
        gsm = MD.GeoState(z, 'cpu')
        rw_m = gsm.rw[:NC].reshape(-1)
        rl = b_.relation(basis, 'cpu', parity_layout=par)
        out[name] = {'parity_layout': par, 'bitwise': bool(torch.equal(rl.rw, rw_m)),
                     'max_abs': float((rl.rw.double() - rw_m.double()).abs().max()),
                     'rw_sum_mean_per_receiver': float(rl.rw.view(NC, -1).double().sum(1).mean())}
    return out


def r0_count_probe(be, n=1 << 16):
    """Straight-down rays through the sphere centre's vertical (smooth sphere fixture): record the event count ev0 and height of the
    first opaque vertex of every path that touched the domain. Floor (y ~ 0): T T = 3, T R R T = 5, ...; ceiling (y ~ 2): R = 2,
    T R T = 4, ... (each interface interaction one event)."""
    ctx = be.ctx
    if not ctx.has_obj or ctx.cfg['object']['shape'] != 'sphere':
        return None
    c = ctx.cfg['object']['c']
    sampler = TD.Rng(1320444, n)
    r = sampler.next_2d()
    rr = 0.02 * dr.sqrt(r.x); ph = 2 * math.pi * r.y                    # 2 cm disc around the axis (near-normal incidence)
    o = mi.Point3f(c[0] + rr * dr.cos(ph), 1.95, c[2] + rr * dr.sin(ph))
    ray = mi.Ray3f(o, mi.Vector3f(0, -1, 0))
    rec = {'ev': U(0), 'y': F(-1.0), 'seen': B_(False), 'nvis': U(0), 'nroom': U(0)}

    def on_contrib(*a, **k):
        return None

    def on_vertex(si, ray_, st, newev, mask):
        on_obj = dr.eq(si.shape, ctx.obj)
        first = mask & ~on_obj & ~rec['seen'] & st['dmed']
        rec['ev'] = dr.select(first, st['ev0'], rec['ev']); rec['y'] = dr.select(first, si.p.y, rec['y'])
        rec['nvis'] = dr.select(first, st['nvis'], rec['nvis']); rec['nroom'] = dr.select(first, st['nroom'], rec['nroom'])
        rec['seen'] = rec['seen'] | (mask & ~on_obj)
        dr.schedule(rec['ev'], rec['y'], rec['seen'], rec['nvis'], rec['nroom'])

    st = ctx.init_state(n)
    ctx.walk_tagged(sampler, ray, st, on_contrib, on_vertex, maxd=12)
    dr.eval(rec['ev'], rec['y'], rec['nvis'], rec['nroom']); dr.sync_thread()
    ev = np.asarray(rec['ev']).astype(np.int64); y = np.asarray(rec['y'])
    nv = np.asarray(rec['nvis']).astype(np.int64); nr = np.asarray(rec['nroom']).astype(np.int64)
    fl = (np.abs(y) < 1e-3) & (ev > 0); ce = (np.abs(y - 2.0) < 1e-3) & (ev > 0)
    fo = fl | ce
    return {'rays': n, 'floor_paths': int(fl.sum()), 'ceiling_paths': int(ce.sum()),
            'floor_event_counts': {int(k): int(v) for k, v in zip(*np.unique(ev[fl], return_counts=True))},
            'ceiling_event_counts': {int(k): int(v) for k, v in zip(*np.unique(ev[ce], return_counts=True))},
            'floor_all_odd_ge3': bool(fl.any() and np.all((ev[fl] % 2 == 1) & (ev[fl] >= 3))),
            'ceiling_all_even_ge2': bool(ce.any() and np.all((ev[ce] % 2 == 0) & (ev[ce] >= 2))),
            'first_opaque_vertex_visit_counts': {int(k): int(v) for k, v in zip(*np.unique(nv[fo], return_counts=True))},
            'first_opaque_vertex_room_counts': {int(k): int(v) for k, v in zip(*np.unique(nr[fo], return_counts=True))},
            'first_opaque_vertex_all_nvis1_nroom0': bool(fo.any() and np.all((nv[fo] == 1) & (nr[fo] == 0)))}


# ====================================================================================================================== CLI
def _items(spec, n_max=100000):
    a, b = (spec.split(':') + [None])[:2]
    return range(int(a), int(b) if b else int(a) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', dest='st_out', default=str(OUT_DEV / 'd01_132_selftest.json'),
                    help='selftest record; side outputs (relation .pt, d01_132_items) go to its directory')
    sub = ap.add_subparsers(dest='cmd')
    g = sub.add_parser('gen'); g.add_argument('--root', required=True); g.add_argument('--split', default='train')
    g.add_argument('--items', default='0:1'); g.add_argument('--spp', type=int, default=64); g.add_argument('--halves', type=int, default=1)
    g.add_argument('--kstar', type=int, default=KSTAR); g.add_argument('--side-spp', type=int, default=16)
    g.add_argument('--kinds', nargs='*', default=list(KINDS))
    r = sub.add_parser('relation'); r.add_argument('--fx', default='SPH'); r.add_argument('--moved', action='store_true'); r.add_argument('--out')
    f = sub.add_parser('reference'); f.add_argument('--fx', default='SPH'); f.add_argument('--res', type=int, default=64)
    f.add_argument('--spp', type=int, default=64); f.add_argument('--seed', type=int, default=1320500); f.add_argument('--out', required=True)
    A = ap.parse_args(argv)
    if A.selftest:
        out = Path(A.st_out)
        R = {}
        try:
            selftest(out, quick=A.quick, R=R)
        except BaseException as e:  # noqa: BLE001 -- record and fail (exit code 2)
            import traceback
            R['error'] = traceback.format_exc()
            R['all_pass'] = False
            write_json(out, R)
            print(R['error'], file=sys.stderr)
            return 2
        return exit_code(R)
    if A.cmd == 'gen':
        for i in _items(A.items):
            cfg = sample_config(A.split, i, tuple(A.kinds))
            info = make_item(cfg, A.root, A.split, i, A.spp, A.halves, A.kstar, A.side_spp)
            print('GEN', A.split, i, cfg['name'], json.dumps(info, default=_js)[:300], flush=True)
    elif A.cmd == 'relation':
        cfg = fixture_config(A.fx, A.moved)
        be = D01Backend(cfg)
        out = A.out or str(OUT_DEV / f'relation132_d01_{cfg["name"]}.pt')
        rel = be.relation(CORE.Basis(), 'cpu')
        print(be.save_relation(out, rel, CORE.Basis()), rel.stats)
    elif A.cmd == 'reference':
        be = D01Backend(fixture_config(A.fx), res=A.res)
        ref, info = be.reference_tagged(A.spp, A.seed, res=A.res)
        np.savez_compressed(A.out, ref=ref.astype(np.float32), tags=np.array(TAG_NAMES), info=json.dumps(info), cfg=json.dumps(be.cfg))
    else:
        ap.print_help()


if __name__ == '__main__':
    _code = main()
    _code = 0 if _code is None else int(_code)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_code)                 # os._exit avoids the Dr.Jit / CUDA teardown at interpreter exit; the code carries the verdict
