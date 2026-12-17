"""WL132A (preview run, owner request 2026-12-17): BMW27 WITH glass for the WL132 H2 representation.

Glass is NOT a carrier. Every glass surface is a straight pass-through sheet that belongs to free space: a ray that meets glass is either
mirror-reflected (probability = Fresnel reflectance R) or continues straight on (probability 1 - R), until it meets an opaque surface.
Shadow rays go straight through and are attenuated by the product of (1 - R). The same rule is used by the data (probe targets, sources,
relation rays), by the H2 frame and by the path-traced reference, because all of them run on the scene object below.

  thindielectric (windows, headlight covers)   R = 2 r / (1 + r), r = Fresnel reflectance of one interface (Mitsuba thindielectric)
  roughdielectric (headlight inner glass, lid)  R = r per surface, treated as smooth and without bending  (APPROXIMATION)

Not modelled: refraction (bending), and light that a glass sheet mirrors from a lamp onto a surface (a point lamp cannot be sampled there).

The R / T choice uses a hash of the ray (Mitsuba TEA), so no random-number stream of the unchanged programs moves. The unchanged modules
(pt114a, gen114a helpers, fast118b, lr3_132) are imported; pt114a.load_scene is rebound to return GlassScene, and two lr3_132 methods and
one pt114a method are re-created from their own source text with the single replacements listed in _rewrite calls.
"""
import inspect
import os
import sys
import textwrap
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
os.environ['RT117_FREEZE'] = '0'                       # GlassScene is a Python object: the programs run unfrozen
for d_ in ('ecro_rt117', 'ecro_lr3_114a', 'ecro86', 'ecro_lr3_102', 'ecro_lr3_114c', 'ecro_bmw118b', 'ecro_int132'):
    sys.path.insert(0, str(EXP / d_))
import env117 as E  # noqa: E402
mi, dr = E.mi, E.dr
import numpy as np  # noqa: E402
import pt114a as P  # noqa: E402

F, U, I32 = mi.Float, mi.UInt32, mi.Int32
MAX_CROSS = 24
IOR = 1.45


def _fresnel(c):
    return mi.fresnel(dr.clip(dr.abs(c), 0.0, 1.0), IOR)[0]


def _bits(x):
    return dr.reinterpret_array(U, x)


def _hash(o, d, salt):
    a = _bits(F(d.x)) ^ (_bits(F(o.y)) * U(2654435761)) ^ (_bits(F(d.z)) * U(40503))
    b = _bits(F(d.y)) ^ (_bits(F(o.x)) * U(2246822519)) ^ (_bits(F(o.z)) * U(3266489917)) ^ U(salt)
    return mi.sample_tea_float32(a, b, 6)


class GlassScene:
    """Mitsuba scene with pass-through glass. Delegates everything else to the real scene."""

    def __init__(self, real):
        self.real = real
        self.glass, self.opaque = [], []
        for s in real.shapes():
            nm = str(s.bsdf())
            if 'Dielectric[' in nm:
                self.glass.append((mi.ShapePtr(s), 'ThinDielectric[' in nm, s.id()))
            else:
                self.opaque.append(s)
        assert all(('Glass' in g[2] or 'HeadlightMatte' in g[2]) for g in self.glass), [g[2] for g in self.glass]

    def __getattr__(self, k):
        return getattr(self.real, k)

    def shapes(self):
        return self.opaque

    def _kind(self, si, active):
        thin, solid = mi.Bool(False), mi.Bool(False)
        for p, t, _ in self.glass:
            m = si.shape == p
            if t:
                thin |= m
            else:
                solid |= m
        v = active & si.is_valid()
        return thin & v, solid & v

    def ray_intersect(self, ray, active=True):
        """First opaque hit along the path through the glass. `ray` is updated in place when glass was crossed."""
        active = mi.Bool(active)
        si = self.real.ray_intersect(ray, active)
        thin, solid = self._kind(si, active)
        go0 = thin | solid

        def cross(o, d, si, thin, k):
            c = dr.dot(si.sh_frame.n, d)
            r = _fresnel(c)
            R = dr.select(thin, 2 * r / (1 + r), r)
            refl = _hash(si.p, d, 0x51A55) < R
            dm = dr.normalize(d - si.sh_frame.n * (2 * c))
            refl &= dr.dot(dm, si.n) * dr.dot(d, si.n) < 0        # a shading normal must not mirror the ray through the sheet
            return dr.select(refl, dm, d)

        o, d = mi.Point3f(ray.o), mi.Vector3f(ray.d)
        d1 = cross(o, d, si, thin, 0)
        r1 = si.spawn_ray(d1)
        o = dr.select(go0, r1.o, o); d = dr.select(go0, d1, d)
        n = U(1)

        def body(o, d, go, n):
            s2 = self.real.ray_intersect(mi.Ray3f(o, d), go)
            th, so = self._kind(s2, go)
            g = th | so
            d2 = cross(o, d, s2, th, n)
            r2 = s2.spawn_ray(d2)
            return dr.select(g, r2.o, o), dr.select(g, d2, d), g & (n < MAX_CROSS), n + 1
        o, d, _, _ = dr.while_loop((o, d, mi.Bool(go0), n), lambda o, d, go, n: go, body, mode='symbolic', label='glass')
        ray.o = o; ray.d = d
        si1 = self.real.ray_intersect(mi.Ray3f(o, d), go0)
        return dr.select(go0, si1, si)

    def transmittance(self, ray, active=True):
        """Product of (1 - R) over the glass on a straight segment; 0 if an opaque surface lies on it."""
        active = mi.Bool(active)

        def body(o, maxt, T, go, n):
            r = mi.Ray3f(o, ray.d); r.maxt = maxt
            si = self.real.ray_intersect(r, go)
            hit = go & si.is_valid()
            th, so = self._kind(si, go)
            g = th | so
            f = _fresnel(dr.dot(si.sh_frame.n, ray.d))
            R = dr.select(th, 2 * f / (1 + f), f)
            T = dr.select(hit, dr.select(g, T * (1 - R), 0.0), T)
            r2 = si.spawn_ray(ray.d)
            step = dr.dot(r2.o - o, ray.d)
            return dr.select(g, r2.o, o), dr.select(g, maxt - step, maxt), T, g & (n < MAX_CROSS), n + 1
        o = mi.Point3f(ray.o); mt = F(ray.maxt)
        o, mt, T, _, _ = dr.while_loop((o, mt, dr.select(active, F(1.0), 1.0), active, U(0)), lambda o, m, T, go, n: go, body,
                                       mode='symbolic', label='glass_shadow')
        return T

    def ray_test(self, ray, active=True):
        """Occluded with probability 1 - transmittance (unbiased for callers that multiply by the visibility)."""
        active = mi.Bool(active)
        T = self.transmittance(ray, active)
        return active & (_hash(ray.o, ray.d, 0x7E57) >= T)

    def sample_emitter_direction(self, ref, sample, test_visibility=True, active=True):
        ds, w = self.real.sample_emitter_direction(ref, sample, False, active)
        if test_visibility:
            a = mi.Bool(active) & (ds.pdf > 0)
            w = w * self.transmittance(ref.spawn_ray_to(ds.p), a)
        return ds, w


def _rewrite(fn, reps, glob):
    """The function's own source with the listed single replacements (each must occur exactly once), executed in its module."""
    src = textwrap.dedent(inspect.getsource(fn))
    for a, b in reps:
        assert src.count(a) == 1, (fn.__name__, a, src.count(a))
        src = src.replace(a, b)
    ns = {}
    exec(compile(src, f'<{fn.__name__} rewritten by glass132a>', 'exec'), glob, ns)
    return ns[fn.__name__]


_load = P.load_scene
P.load_scene = lambda path, res=(640, 360), **kw: GlassScene(_load(path, res, **{'optimize': False, **kw}))
P.Ctx.state_rays = _rewrite(P.Ctx.state_rays, [
    ('si = self.scene.ray_intersect(mi.Ray3f(o, w), ok)', 'r_ = mi.Ray3f(o, w); si = self.scene.ray_intersect(r_, ok); w = r_.d; oe = r_.o'),
    ('e = o + w * tt', 'e = oe + w * tt')], P.__dict__)
import fast118b  # noqa: E402
fast118b.install()
import lr3_132 as L3  # noqa: E402
L3.LR3Backend._state_prog_ext = _rewrite(L3.LR3Backend._state_prog_ext, [
    ('si = c.scene.ray_intersect(mi.Ray3f(o, w), ok)', 'r_ = mi.Ray3f(o, w); si = c.scene.ray_intersect(r_, ok); w = r_.d')], L3.__dict__)
L3.LR3Backend._cam_prog = _rewrite(L3.LR3Backend._cam_prog, [
    ('si0.emitter(c.scene)', 'si0.emitter(c.scene.real)')], L3.__dict__)
import gen114a as G  # noqa: E402
