"""Rough glass in the kernels (scene_kernel.cuh, GLASS): its values, densities and draws are those of Mitsuba's roughdielectric, for paths from the camera and for light from a source."""
import gc
import unittest

import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")
import drjit as dr                                                      # noqa: E402

from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical import scene_kernel as sk                           # noqa: E402
from coflo.physical.interop import to_dr3, to_torch3, to_torch_rgb      # noqa: E402
from coflo.physical.optical_scene import OpticalSceneAdapter            # noqa: E402

GLASSES = dict(near_smooth=dict(alpha=.01, distribution="ggx", int_ior=1.5, ext_ior=1.), frosted=dict(alpha=.3, distribution="beckmann", int_ior=1.33, ext_ior=1.),
               tinted=dict(alpha=.15, distribution="ggx", int_ior=1.8, ext_ior=1., specular_transmittance=dict(type="rgb", value=[.9, .5, .2]), specular_reflectance=dict(type="rgb", value=[.3, .8, 1.])))


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class GlassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        T = mi.ScalarTransform4f
        ball = lambda k, how: dict(type="cube", to_world=T.translate([2.5 * k, 0, 0]) @ T.scale(.5), bsdf=dict(type="roughdielectric", id=how[0], **how[1]))
        cls.scene = mi.load_dict(dict(type="scene", sensor=dict(type="perspective", fov=40, to_world=T.look_at(origin=[2, -9, 3], target=[2, 0, 0], up=[0, 0, 1]), film=dict(type="hdrfilm", width=48, height=32, rfilter=dict(type="box"))), floor=dict(type="rectangle", to_world=T.translate([0, 0, -2]) @ T.scale(9), bsdf=dict(type="diffuse")), light=dict(type="constant"),
                                      **{f"glass_{k}": ball(k, how) for k, how in enumerate(GLASSES.items())}))
        cls.adapter = OpticalSceneAdapter(cls.scene, .5, dielectrics={f"glass_{k}": dict(ior=how["int_ior"], alpha=how["alpha"]) for k, how in enumerate(GLASSES.values())}, mesh=dict(partition="atlas"))
        cls.carrier = SurfaceCarrier(cls.adapter.specs, device="cuda")
        cls.kernels = sk.KernelScene(cls.adapter, cls.carrier)

    @classmethod
    def tearDownClass(cls):
        cls.scene = cls.adapter = cls.carrier = cls.kernels = None
        gc.collect()

    def each(self):
        for name in GLASSES:
            k = self.kernels.material_ids.index(name)
            yield name, k, self.kernels.parts.bsdfs[k], self.kernels.parts.members["matter"][k]

    def test_it_answers_as_its_plugin_does(self):
        n = 300000
        for name, k, bsdf, matter in self.each():
            wi, wo = sk.direction_pairs(n, float(matter[sk.F_ALPHA]), seed=20 + k, index=float(matter[sk.F_ETA]))
            uv = torch.rand((n, 2), device="cuda").contiguous()
            value, density, reflectance = self.kernels.responses(torch.full((n,), k, dtype=torch.int32, device="cuda"), uv, wi, wo)
            expected, pdf, colour = sk.plugin_response(self.adapter, bsdf, uv, wi, wo)
            for what, some in (("back", wi[:, 2] * wo[:, 2] > 0), ("through", wi[:, 2] * wo[:, 2] < 0)):
                self.assertGreater(int((some & (pdf > .1)).sum()), n // 20, (name, what))
                for a, b in ((value, expected), (density[:, None], pdf[:, None])):
                    apart = ((a - b)[some].abs() / (b[some].abs() + 1e-3 * float(b[some].mean()))).max(1).values
                    self.assertLess(float(apart.max()), 5e-3, (name, what))             # (both in single precision: far out in a narrow lobe the last bits of the half vector show)
                    self.assertLess(float(apart.mean()), 1e-4, (name, what))
            self.assertLess(float((reflectance - colour).abs().max()), 1e-3 * max(1., float(colour.abs().max())))

    def test_directions_are_drawn_with_the_density_that_is_reported_and_carry_what_mitsuba_s_carry(self):
        n = 1000000
        gen = torch.Generator(device="cuda").manual_seed(5)
        for name, k, bsdf, _ in self.each():
            for z in (.95, .5, -.9, -.4):
                r = (1 - z * z) ** .5
                wi, material = torch.tensor([[r * .6, r * .8, z]], dtype=torch.float32, device="cuda").expand(n, 3).contiguous(), torch.full((n,), k, dtype=torch.int32, device="cuda")
                uv, numbers = torch.zeros((n, 2), device="cuda"), torch.rand((n, 3), generator=gen, device="cuda")
                wo, weight, density, _ = self.kernels.scatters(material, uv, wi, numbers)
                drawn = density > 0
                self.assertGreater(float(drawn.double().mean()), .85, (name, z))
                value, again, _ = self.kernels.responses(material, uv, wi, wo.to(torch.float32).contiguous())
                self.assertLess(float(((density - again)[drawn].abs() / again[drawn]).max()), 1e-4, (name, z))
                si = dr.zeros(mi.SurfaceInteraction3f, n)
                si.wi, q = to_dr3(wi), torch.rand((n, 3), generator=gen, device="cuda")
                for mode, light in ((mi.TransportMode.Radiance, False), (mi.TransportMode.Importance, True)):
                    context = mi.BSDFContext(mode)
                    sample, w = bsdf.sample(context, si, mi.Float(q[:, 0].contiguous()), mi.Point2f(mi.Float(q[:, 1].contiguous()), mi.Float(q[:, 2].contiguous())), True)
                    there, w = to_torch3(sample.wo), to_torch_rgb(w)
                    ours = self.kernels.scatters(material, uv, wi, numbers, light=light)
                    for side in (1, -1):                                                            # what goes back and what goes through, and where to
                        a = torch.where((ours[2] > 0)[:, None] & (ours[0][:, 2:] * z * side > 0), ours[1].double(), 0.)
                        b = torch.where(there[:, 2:] * z * side > 0, w.double(), 0.)
                        for f, g in ((a, b), (a * ours[0][:, :1].double(), b * there[:, :1].double())):
                            noise = (f.var(0) / n + g.var(0) / n).sqrt() + 1e-6
                            self.assertLess(float(((f.mean(0) - g.mean(0)).abs() / noise).max()), 5, (name, z, light, side))


if __name__ == "__main__":
    unittest.main()
