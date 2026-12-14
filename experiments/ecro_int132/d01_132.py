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

Source: tracer_d01.source semantics (PSRC = 16 fixed seeded points per patch from default_rng(1301), 64 NEE samples of the area
lights per point with Mitsuba's emitter sampling and its visibility test; every shape occludes -> the dielectric object occludes,
other emitter spheres occlude), carrier patches only (draws as for the relation). sigma from the same points:
sigma[n, s, bin] = sum_points h_s(u_p, v_p) e_p,bin / (m_s * PSRC * light_samples), hence sum_s m_s sigma_s == s (partition of unity).

Training targets (ownership rule, plan 7.3): probe estimator with the ORIGINAL ECRO rules (pt86 probe / tracer_d01.render_b: NEE with
weight 1 at every non-delta vertex hit from the front with the light on the front side, opaque shadow rays, no emission at hits,
BSDF continuation on the front side only) PLUS: any path segment meeting the optical object terminates the path (continuations end
at the object; the object occludes NEE shadow rays). Probe sampling = pt114a.field_components (uniform point of patch, uniform
direction w in outgoing bin, observer ray from p + 2e-3 w hitting p; valid if the hit is within 1 mm). Probe event j: NEE at the
j-th vertex (j = 1 is the probe point, no NEE). f2 = event 2; fh = events 3..5; fhF = events 3..K*-1 (full depth, K* = 96 camera
events as WL114A); count = valid probes. One single-light scene per light (D01 Stage C lighttab convention: the other lights of the
item are absent).

Tagged physical reference: the tracer_d01 Q estimator (Ctx._walk_with_thr, copied with an added Beer factor exp(-sigma_a t) on
segments inside a tinted domain; for clear domains the arithmetic is identical and parity with tracer_d01.Ctx.camera is a selftest),
with per-contribution tags: R0 events (every opaque scattering and every dielectric interface interaction is one event; tracer ev0),
dmed (path touched the domain), light-side family REACH / UNREACH (vertex before the light non-delta / delta), and a domain family for
dmed paths: CAM (first camera vertex on the domain), LS (light reaches the last opaque vertex through the domain, or NEE at a domain
vertex), MID (domain only between opaque vertices). EMIT = emitter seen directly (0 events). Under strict R0, camera -> delta chain
-> emitter (tracer EMITVIS with >= 1 vertex) is an m-event dmed UNREACH CAM contribution; it is also reported in the EMITVIS_chain
buckets (subset, by event class) so that the tracer's EMITVIS bucket maps exactly: EMITVIS = EMIT + sum(EMITVIS_chain).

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
CODE_FILES = ('experiments/ecro_int132/d01_132.py', 'experiments/ecro_int132/core132.py', 'experiments/ecro_int132/IFACE132.md',
              'experiments/ecro_d01/tracer_d01.py', 'experiments/ecro_d01/common_d01.py', 'experiments/ecro_opt128/optics128.py',
              'experiments/ecro_opt128/scene128.py', 'experiments/ecro_opt128/mitsuba_check128.py', 'experiments/ecro_opt128/render128.py',
              'experiments/ecro_int132/train132.py')
COPIED = {'Ctx132.__init__': 'tracer_d01.Ctx.__init__ (scene from scene_dict132)',
          'scene_dict132': 'render128.scene_dict128 (prism OBJ, interior medium) + scene130a.scene_dict_ml (tinted sphere medium)',
          'tracer_cfg': 'render128.cfg_of (prism mesh written under results/int132/d01/meshes)',
          'walk_tagged': 'tracer_d01.Ctx._walk_with_thr (+ Beer factor inside tinted domains, + CAM / LS tag state)',
          'source / relation': 'tracer_d01.Ctx.source / state_rays (carrier-only draws, + domain flag, origins, ends, functional hats)',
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
        st['camdom'] (first vertex on the domain), st['dso'] (domain vertex since the last opaque vertex)."""
        scene = self.scene; ctx = mi.BSDFContext(); active = B_(True); thr = mi.Spectrum(1.0)
        st.setdefault('camdom', B_(False)); st.setdefault('dso', B_(False))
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
                        st['camdom'], st['dso'])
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
    def source(self, lights=None, basis=CORE.Basis(), psrc=C.PSRC, light_samples=64, seed=1, parity_layout=False):
        """(s [N, 64, 3], sigma [N, S, 64, 3]) float32 for the scene with exactly `lights` (default: the configuration's lights)."""
        lights = self.cfg['lights'] if lights is None else lights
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
        return s, sigma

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
    def reference_tagged(self, spp, seed, res=None, cam=None, chunk=16, lights=None):
        """Per-pixel mean contributions [res, res, NTAG, 3] (float64) of the Q estimator split by TAG_NAMES; the classes 1..25 sum to
        TOTAL (closure); EMITVIS_chain buckets are subsets. Scene = the configuration's lights (all present)."""
        res = res or self.res; cam = cam or self.cam
        cfg = dict(self.cfg)
        if lights is not None:
            cfg['lights'] = lights
        ctx = Ctx132(cfg, cam, res)
        n_pix = res * res
        acc = np.zeros((n_pix * NTAG, 3), np.float64)
        done = 0; launch = 0; t0 = time.perf_counter()
        while done < spp:
            b = min(chunk, spp - done); n = n_pix * b
            sampler = TD.Rng(seed * 1000003 + launch, n)
            idx = dr.arange(U, n); pix = idx // b
            px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
            ray, _ = ctx.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
            buf = dr.zeros(F, n_pix * NTAG * 3)
            dr.eval(buf)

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

            st = ctx.init_state(n)
            ctx.walk_tagged(sampler, ray, st, on_contrib)
            acc += np.array(buf, np.float64).reshape(-1, 3)
            done += b; launch += 1
            del buf, sampler
        out = (acc / spp).reshape(res, res, NTAG, 3)
        return out, {'seconds': time.perf_counter() - t0, 'spp': spp, 'seed': seed, 'res': res, 'cam': cam, 'chunk': chunk}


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


# ====================================================================================================================== item generation
def seed_of(split, idx, light, half):
    return 1320000000 + GEN_SEED[split] * 1000000 + (idx % 10000) * 100 + light * 10 + half


def make_item(cfg, root, split, idx, spp, halves=1, kstar=KSTAR, side_spp=16, basis=CORE.Basis(), relation=True):
    """One training / validation item in the train132.Item format: <root>/<split>/g<idx>.npz (s, f2, fh, fhF [, f2b, fhb, fhFb], cnt,
    lights, cfg, K_star, meta), the IFACE132 sidecar g<idx>_pt132.npz, and <root>/relations/relation132_d01_<cfg>.pt."""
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
    S, SG, T, Tb, sides, stats = [], [], [], [], [], []
    for li, l in enumerate(cfg['lights']):
        s, sg = be.source([l], basis)
        S.append(s); SG.append(sg)
        r = be.probe_targets(l, spp, seed_of(split, idx, li, 0), kstar, side_spp)
        T.append(r); sides.append(r.get('side')); stats.append(r['stats'])
        if halves == 2:
            rb = be.probe_targets(l, spp, seed_of(split, idx, li, 1), kstar, 0)
            Tb.append(rb); stats.append(rb['stats'])
    meta = {'estimator': 'd01_132.probe_targets (pt86 rules + ownership termination at the optical domain)', 'kstar': kstar,
            'spp': spp, 'halves': halves, 'seeds': [seed_of(split, idx, li, h) for li in range(len(cfg['lights'])) for h in range(halves)],
            'source': {'psrc': C.PSRC, 'light_samples': 64, 'seed': 1, 'points_seed': 1301}, 'relation': rel_info,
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
                     'samples_per_patch_bin': side_spp, 'stack': stack_info(), 'code_sha256': code_manifest(),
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


def selftest(out=OUT_DEV / 'd01_132_selftest.json', quick=False):
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    R = {'stack': stack_info(), 'code': code_manifest(), 'copied': COPIED, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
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
        'rw_vs_model_d01_rule_bitwise': bool(torch.equal(rel.rw, torch.as_tensor(be.trace_relation()['cz']) * (DOMEGA_BIN / KAPPA))),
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
        rp = REPO / 'results' / 'int132' / f'relation132_d01_{cfg_sph["name"]}.pt'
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
    sT_sph = be.ctx.source(lt)
    s_sph_p, sg_sph_p = be.source(lt, basis, parity_layout=True)
    s_sph, sg_sph = be.source(lt, basis)
    be_none = D01Backend(fixture_config('NONE'))
    s_none, _ = be_none.source(lt, basis)
    rec = np.einsum('ns,nsmc->nmc', ch.mass, sg_sph.astype(np.float64))
    rec16 = np.einsum('ns,nsmc->nmc', ch.mass, sg_sph.astype(np.float16).astype(np.float64))
    floor = slice(0, 144)
    R['source'] = {
        'slab_vs_tracer_source_max_abs': float(np.abs(s_slab - sT_slab).max()), 'slab_bitwise': bool(np.array_equal(s_slab, sT_slab)),
        'sphere_parity_layout_vs_tracer_rect_max_abs': float(np.abs(s_sph_p - sT_sph[:NC]).max()),
        'sphere_parity_layout_bitwise': bool(np.array_equal(s_sph_p, sT_sph[:NC])),
        'sigma_closure_rel_max': _rel(rec, s_sph), 'sigma_closure_float16_rel_l1': float(np.abs(rec16 - s_sph).sum() / np.abs(s_sph).sum()),
        'sigma_min': float(sg_sph.min()),
        'sigma_closure_slab_rel_max': _rel(np.einsum('ns,nsmc->nmc', ch.mass, sg_slab.astype(np.float64)), s_slab),
        'floor_irradiance_sum_sphere_over_none': float(s_sph[floor].sum() / s_none[floor].sum()),
        'patches_shadowed_by_sphere_gt20pct': int(((s_sph.sum((1, 2)) < 0.8 * s_none.sum((1, 2))) & (s_none.sum((1, 2)) > 0)).sum()),
        's': time.perf_counter() - t}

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
        'sidecar_mean_vs_same_run_f2_rel_max': _rel(m_s, A['f2'].reshape(-1, 3)),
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
                      'tracer_camera_parity': tracer_cmp, 'image_mean_by_tag': img}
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
        kinds[fx] = {'relation': rl.stats, 's_sum': float(s_.sum()), 'sigma_closure_rel': _rel(np.einsum('ns,nsmc->nmc', b_.chart(basis).mass, sg_.astype(np.float64)), s_),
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
    dr.malloc_clear_statistics()
    spp7 = 8 if quick else 64
    cfgt = sample_config('train', 3)                     # a PRISM item
    bt = D01Backend(cfgt)
    t1 = time.perf_counter(); s7, sg7 = bt.source([cfgt['lights'][0]], basis); t_src = time.perf_counter() - t1
    t1 = time.perf_counter(); r7 = bt.probe_targets(cfgt['lights'][0], spp7, 1320888, KSTAR, side_spp=16); t_tgt = time.perf_counter() - t1
    t1 = time.perf_counter(); _ = bt.relation(basis, 'cpu'); t_rel = time.perf_counter() - t1
    used, peak = drjit_device_mem()
    side_bytes = sum(v.nbytes for v in r7['side'].values())
    dr.malloc_clear_statistics()
    t1 = time.perf_counter(); _ = bt.reference_tagged(16 if quick else 64, 1320889, res=128, chunk=16); t_ref = time.perf_counter() - t1
    _, peak_ref = drjit_device_mem()
    R['timing_reference'] = {'res': 128, 'spp': 16 if quick else 64, 'seconds': t_ref, 'drjit_device_peak_mib': peak_ref}
    R['timing'] = {'config': cfgt['name'], 'spp_per_patch_bin': spp7, 'kstar': KSTAR, 'probes': NC * NB * spp7,
                   'source_s_per_light': t_src, 'targets_s_per_light': t_tgt, 'relation_s': t_rel, 'stats': r7['stats'],
                   'drjit_device_peak_mib': peak, 'drjit_device_used_mib': used,
                   'torch_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
                   'sidecar_bytes_per_light_16spp': int(side_bytes),
                   'projection': {'train_item_4lights_64spp_s': 4 * (t_src + t_tgt * 64 / spp7) + t_rel,
                                  'val_item_4lights_2x128spp_s': 4 * (t_src + 2 * t_tgt * 128 / spp7) + t_rel},
                   's': time.perf_counter() - t}

    # ---------------------------------------------------------------- 8. item writer -> train132.Item / check_sidecar (small spp)
    t = time.perf_counter()
    if TR132 is not None:
        root = OUT_DEV / 'd01_132_items'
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
    R['total_s'] = time.perf_counter() - T0
    R['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, default=_js))
    print(json.dumps(R, indent=1, default=_js)[:6000])
    return R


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
    rec = {'ev': U(0), 'y': F(-1.0), 'seen': B_(False)}

    def on_contrib(*a, **k):
        return None

    def on_vertex(si, ray_, st, newev, mask):
        on_obj = dr.eq(si.shape, ctx.obj)
        first = mask & ~on_obj & ~rec['seen'] & st['dmed']
        rec['ev'] = dr.select(first, st['ev0'], rec['ev']); rec['y'] = dr.select(first, si.p.y, rec['y'])
        rec['seen'] = rec['seen'] | (mask & ~on_obj)
        dr.schedule(rec['ev'], rec['y'], rec['seen'])

    st = ctx.init_state(n)
    ctx.walk_tagged(sampler, ray, st, on_contrib, on_vertex, maxd=12)
    dr.eval(rec['ev'], rec['y']); dr.sync_thread()
    ev = np.asarray(rec['ev']).astype(np.int64); y = np.asarray(rec['y'])
    fl = (np.abs(y) < 1e-3) & (ev > 0); ce = (np.abs(y - 2.0) < 1e-3) & (ev > 0)
    return {'rays': n, 'floor_paths': int(fl.sum()), 'ceiling_paths': int(ce.sum()),
            'floor_event_counts': {int(k): int(v) for k, v in zip(*np.unique(ev[fl], return_counts=True))},
            'ceiling_event_counts': {int(k): int(v) for k, v in zip(*np.unique(ev[ce], return_counts=True))},
            'floor_all_odd_ge3': bool(fl.any() and np.all((ev[fl] % 2 == 1) & (ev[fl] >= 3))),
            'ceiling_all_even_ge2': bool(ce.any() and np.all((ev[ce] % 2 == 0) & (ev[ce] >= 2)))}


# ====================================================================================================================== CLI
def _items(spec, n_max=100000):
    a, b = (spec.split(':') + [None])[:2]
    return range(int(a), int(b) if b else int(a) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--quick', action='store_true')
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
        selftest(quick=A.quick)
        return
    if A.cmd == 'gen':
        for i in _items(A.items):
            cfg = sample_config(A.split, i, tuple(A.kinds))
            info = make_item(cfg, A.root, A.split, i, A.spp, A.halves, A.kstar, A.side_spp)
            print('GEN', A.split, i, cfg['name'], json.dumps(info, default=_js)[:300], flush=True)
    elif A.cmd == 'relation':
        cfg = fixture_config(A.fx, A.moved)
        be = D01Backend(cfg)
        out = A.out or str(REPO / 'results' / 'int132' / f'relation132_d01_{cfg["name"]}.pt')
        rel = be.relation(CORE.Basis(), 'cpu')
        print(be.save_relation(out, rel, CORE.Basis()), rel.stats)
    elif A.cmd == 'reference':
        be = D01Backend(fixture_config(A.fx), res=A.res)
        ref, info = be.reference_tagged(A.spp, A.seed, res=A.res)
        np.savez_compressed(A.out, ref=ref.astype(np.float32), tags=np.array(TAG_NAMES), info=json.dumps(info), cfg=json.dumps(be.cfg))
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
