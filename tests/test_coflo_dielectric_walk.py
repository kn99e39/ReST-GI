"""The excursion through a dielectric object (coflo.physical.tracing.dielectric_walk): stopping at the round after
which no lane is inside, and walking the active lanes alone, give what all rounds over all lanes give, and leave
the caller's random stream where those leave it."""
import types
import unittest

import drjit as dr
import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.physical import tracing
from coflo.physical.interop import rng

T = mi.ScalarTransform4f


def scene():
    grey = dict(type="diffuse", reflectance=dict(type="rgb", value=[.5, .5, .5]))
    return mi.load_dict(dict(
        type="scene",
        floor=dict(type="rectangle", to_world=T.scale([2, 2, 1]), bsdf=grey),
        ball=dict(type="sphere", center=[0, 0, .6], radius=.4, bsdf=dict(type="dielectric", int_ior=1.5, ext_ior=1.)),
        pane=dict(type="cube", to_world=T.translate([1.1, 0, .5]) @ T.scale([.3, .3, .5]),
                  bsdf=dict(type="roughdielectric", int_ior=1.5, ext_ior=1., alpha=.2)),
        light=dict(type="rectangle", to_world=T.translate([0, 0, 3]) @ T.rotate([1, 0, 0], 180),
                   emitter=dict(type="area", radiance=dict(type="rgb", value=5.)))))


class DielectricWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = scene()
        cls.adapter = types.SimpleNamespace(scene=cls.scene, dielectric=dict(max_internal=32))

    def hits(self, n=60000):
        """Rays from above onto a strip that holds the sphere, the cube and bare floor."""
        u = (dr.arange(mi.Float, n) + .5) / n
        v = mi.Float((torch.arange(n, device="cuda" if "cuda" in mi.variant() else "cpu") * 0.6180339887 % 1).float())
        origin = mi.Point3f(-1.8 + 3.6 * u, -.9 + 1.8 * v, 2.5)
        direction = dr.normalize(mi.Vector3f(.1, .05, -1.))
        si = self.scene.ray_intersect(mi.Ray3f(origin, direction))
        glass = si.is_valid() & mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Transmission)
        return si, direction, glass

    def walk(self, early, share, light=False, seed=5):
        si, direction, glass = self.hits()
        gen = rng(dr.width(si.t), seed)
        ledger = dict(light=True) if light else {}
        keep = tracing.EARLY_EXIT, tracing.COMPACT_BELOW
        tracing.EARLY_EXIT, tracing.COMPACT_BELOW = early, share
        try:
            p, w, b, done = tracing.dielectric_walk(self.adapter, si, direction, gen, glass, mode=mi.TransportMode.Radiance, ledger=ledger)
        finally:
            tracing.EARLY_EXIT, tracing.COMPACT_BELOW = keep
        out = [x.torch() for x in (p, w, b)] + [done.torch(), mi.Int32(ledger["prim"]).torch(), gen.next_float32().torch()]
        if light:
            out.append(mi.Color3f(ledger["direct"]).torch() + torch.zeros(dr.width(si.t), 3, device=out[0].device))
        return out, glass.torch().bool()

    def compare(self, light):
        whole, glass = self.walk(False, 0, light)
        share = float(glass.float().mean())
        self.assertTrue(.02 < share < .5)                           # few lanes meet glass: the active lanes are walked alone
        self.assertGreater(int(whole[3].bool().sum()), .9 * int(glass.sum()))
        for early, part in ((True, 0), (True, .5), (False, .5)):
            other, _ = self.walk(early, part, light)
            for k, (a, b) in enumerate(zip(whole, other)):
                if k in (3, 4):
                    self.assertTrue(torch.equal(a, b), msg=(early, part, k))
                elif k == 5:                                        # the stream after the walk
                    self.assertTrue(torch.equal(a, b), msg=(early, part, "stream"))
                else:
                    self.assertLess(float((a - b).abs().max()), 1e-5, msg=(early, part, k))

    def test_fewer_rounds_and_fewer_lanes_give_the_same_exits_and_the_same_stream(self):
        self.compare(False)

    def test_the_same_with_the_light_connections_of_a_rough_object(self):
        self.compare(True)

    def test_no_lane_on_glass_gives_no_exit_and_the_same_stream(self):
        si, direction, glass = self.hits(4096)
        none = glass & False
        outs = []
        for early, part in ((False, 0), (True, .5)):
            gen = rng(dr.width(si.t), 9)
            keep = tracing.EARLY_EXIT, tracing.COMPACT_BELOW
            tracing.EARLY_EXIT, tracing.COMPACT_BELOW = early, part
            try:
                p, w, b, done = tracing.dielectric_walk(self.adapter, si, direction, gen, none, mode=mi.TransportMode.Radiance)
            finally:
                tracing.EARLY_EXIT, tracing.COMPACT_BELOW = keep
            self.assertFalse(bool(dr.any(done)))
            outs.append(gen.next_float32().torch())
        self.assertTrue(torch.equal(*outs))


if __name__ == "__main__":
    unittest.main()
