"""Link relation (coflo.transport.links, links_kernels): kernel version against the tensor reference, selective update
against a build from nothing, blockers."""
import math
import unittest

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.links import Elements, LinkRelation, move, same_entries
from coflo.transport.links_kernels import KernelLinkRelation

CFG = dict(eps=2., max_level=4, vis_level=1, r0=1, eps_r=4., max_r=1, keys=True)


def pose(scale, shift, turn=np.eye(3)):
    m = np.eye(4)
    m[:3, :3] = turn * scale
    m[:3, 3] = shift
    return m


def about_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


FLIP = np.diag([1., -1., -1.])
CUBE = pose(.3, (-.2, 0., .3))


def carrier(cube=CUBE):
    spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
    return SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                           spec("panel", "rect", pose(.3, (0., 0., 1.2), FLIP), .6), spec("cube", "box", cube, .3),
                           spec("ball", "sphere", pose(.3, (.5, .4, .9)), .3)], device="cuda")


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class LinkRelationTest(unittest.TestCase):
    def test_kernels_give_the_tensor_version_s_links(self):
        car = carrier()
        tab = Elements(car, 4)
        a = LinkRelation(car, tables=tab, free=("panel",), **CFG)
        b = KernelLinkRelation(car, tables=tab, free=("panel",), **CFG)
        self.assertGreater(len(a.ent["key"]), 1000)
        oa, ob = torch.argsort(a.ent["key"]), torch.argsort(b.ent["key"])
        self.assertTrue(torch.equal(a.ent["key"][oa], b.ent["key"][ob]))
        torch.testing.assert_close(b.ent["coef"][ob], a.ent["coef"][oa], rtol=2e-4, atol=1e-12)

    def test_update_after_an_edit_equals_a_build_from_nothing(self):
        car = carrier()
        tab = Elements(car, 4)
        rel = KernelLinkRelation(car, tables=tab, free=("panel",), **CFG)
        moved = pose(.3, (.1, -.3, .45), about_z(.6))
        for old, new in ((CUBE, moved), (moved, CUBE)):
            move(car, "cube", old, new)
            counts = rel.update()
            self.assertGreater(counts["entries_kept"], 0)
            ok, diff = same_entries(rel, KernelLinkRelation(car, tables=tab, free=("panel",), **CFG))
            self.assertTrue(ok, diff)

    def test_a_blocker_removes_light_and_only_between_the_surfaces_it_separates(self):
        car = carrier()
        tab = Elements(car, 4)
        with_panel = KernelLinkRelation(car, tables=tab, free=("panel",), **CFG)
        without = KernelLinkRelation(car, tables=tab, **CFG)
        total = lambda r: torch.zeros(car.NP, dtype=torch.float64, device=car.device).index_add_(0, r.row // car.NB, r.coef.double())
        a, b = total(with_panel), total(without)
        self.assertTrue(bool((a <= b * (1 + 1e-9) + 1e-12).all()))
        floor = car.patch_surface == car.index["floor"]
        self.assertLess(float(a[floor].sum()), float(b[floor].sum()))


if __name__ == "__main__":
    unittest.main()
