"""Focused tests for the canonical physical transport machinery (WL139 Phase B1)."""

import math
import unittest

import numpy as np
import torch

try:
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    HAVE_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    HAVE_CUDA = False

if HAVE_CUDA:
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.transport.coupling import couple, new_generator, source_state
    from coflo.transport.field import AddressField, FunctionalField
    from coflo.rendering.transport_camera import TransportCamera

ALBEDO = 0.5


class Lambert:
    def __init__(self, si):
        self.si = si

    def sample(self, wi, u1, u2, active, importance=False):
        wo = mi.warp.square_to_cosine_hemisphere(u2)
        return wo, mi.warp.square_to_cosine_hemisphere_pdf(wo), mi.Color3f(ALBEDO), active & (wo.z > 1e-7)

    def eval(self, wi, wo, active, importance=False):
        return dr.select(active & (wo.z > 0), mi.Color3f(ALBEDO / math.pi) * wo.z, 0.)


def rect(c, a, b):
    """to_world of Mitsuba's [-1, 1]^2 rectangle (normal +z local) spanning c +- a +- b."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = a, b, n, c
    return m


class Box:
    """Closed unit box seen from inside, one isotropic point light at the centre, Lambertian walls."""

    spots = ()
    medium = None
    resolution = 32

    def __init__(self, intensity=1.0):
        faces = {
            "floor": rect([0, 0, -1], [1, 0, 0], [0, 1, 0]),
            "ceiling": rect([0, 0, 1], [0, 1, 0], [1, 0, 0]),
            "left": rect([-1, 0, 0], [0, 1, 0], [0, 0, 1]),
            "right": rect([1, 0, 0], [0, 0, 1], [0, 1, 0]),
            "back": rect([0, 1, 0], [1, 0, 0], [0, 0, 1]),
            "front": rect([0, -1, 0], [0, 0, 1], [1, 0, 0]),
        }
        d = {"type": "scene"}
        for k, m in faces.items():
            d[k] = dict(type="rectangle", id=k, to_world=mi.ScalarTransform4f(m.tolist()), bsdf=dict(type="diffuse"))
        d["sensor"] = dict(type="perspective", fov=90, to_world=mi.ScalarTransform4f.look_at(origin=[0, -0.9, 0], target=[0, 0, 0],
                                                                                             up=[0, 0, 1]),
                           film=dict(type="hdrfilm", width=self.resolution, height=self.resolution))
        self.scene = mi.load_dict(d)
        self.specs = [SurfaceSpec(k, "rect", tuple(map(tuple, m)), 0.5) for k, m in faces.items()]
        by_id = {s.id(): mi.ShapePtr(s) for s in self.scene.shapes()}
        self.ptrs = [by_id[s.shape_id] for s in self.specs]
        self.spots = (dict(pos=[0, 0, 0], rgb=[intensity] * 3, axis=[0, 0, 1], cos_cutoff=-2.),)
        self.sensor = self.scene.sensors()[0]

    def shape_index(self, si):
        index = mi.UInt32(len(self.specs))
        for i, ptr in enumerate(self.ptrs):
            index = dr.select(dr.eq(si.shape, ptr), mi.UInt32(i), index)
        return index

    def bind(self, si, active):
        return Lambert(si)

    def reseed(self, value):
        pass

    def rays(self, seed, spp):
        n = self.resolution ** 2
        idx = dr.arange(mi.UInt32, n * spp)
        pixel = idx // spp
        pcg = mi.PCG32(size=n * spp, initstate=mi.UInt64(seed))
        uv = mi.Point2f(mi.Float(pixel % self.resolution) + pcg.next_float32(),
                        mi.Float(pixel // self.resolution) + pcg.next_float32()) / self.resolution
        ray, _ = self.sensor.sample_ray(0., .5, uv, mi.Point2f(.5))
        return mi.Ray3f(ray), pixel


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestPhysicalTransport(unittest.TestCase):
    def setUp(self):
        self.box = Box()
        self.car = SurfaceCarrier(self.box.specs, device="cuda")

    def test_source_state_carries_emitted_power(self):
        s = source_state(self.box, self.car, AddressField(self.car), 1 << 20, 2, 11)
        self.assertAlmostEqual(float(s.total().sum()) / 3, 4 * math.pi, delta=4 * math.pi * 1e-4)

    def test_coupling_conserves_flux_in_closed_box(self):
        b = FunctionalField(self.car, 3, 3)
        b.values = source_state(self.box, self.car, FunctionalField(self.car, 3, 3), 1 << 20, 1, 12).values.clone()
        e = couple(self.box, self.car, b, FunctionalField(self.car, 3, 3), 1 << 21, new_generator(5))
        self.assertAlmostEqual(float(e.total().sum() / b.total().sum()), 1.0, delta=2e-3)

    def test_camera_direct_term_matches_closed_form(self):
        cam = TransportCamera(self.box, self.car, 64, 3)
        out = cam.render()
        # the pixel looking straight at the back wall centre: L = albedo / pi * I cos / d^2, d = 1, cos = 1
        res = self.box.resolution
        centre = out["L1"].reshape(res, res, 3)[res // 2 - 1:res // 2 + 1, res // 2 - 1:res // 2 + 1].mean().item()
        self.assertAlmostEqual(centre, ALBEDO / math.pi, delta=ALBEDO / math.pi * 0.02)
        self.assertEqual(float(out["EMIT"].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestResponseOperator(unittest.TestCase):
    def test_lambert_operator_is_passive_and_projected_uniform(self):
        from coflo.transport.operator import AngularCompiler
        torch.manual_seed(1)                                                    # (without it one run in ten or twenty passes the limit of 3 % by chance)

        def lambert(wi):
            n = len(wi)
            u = torch.rand(n, 2, dtype=torch.float64, device="cuda")
            r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
            wo = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1)
            return wo, torch.full((n, 3), ALBEDO, dtype=torch.float64, device="cuda"), torch.ones(n, dtype=torch.bool, device="cuda")

        comp = AngularCompiler(4, 16, 3, 3)
        K = comp.compile([lambert], 4096, seed=1)
        cols = K[0].sum(0)
        self.assertLess(float((cols - ALBEDO).abs().max()), 1e-3)
        # Lambert output is uniform in projected solid angle: bin mass proportional to the bin's projected solid angle
        ring = torch.arange(4, dtype=torch.float64, device="cuda").repeat_interleave(16)
        projected = ((ring + 1) / 4) ** 2 - (ring / 4) ** 2
        per_bin = K[0].sum(1).view(64, 9).sum(1).double()
        ratio = per_bin / projected
        self.assertLess(float((ratio / ratio.mean() - 1).abs().max()), 0.03)
