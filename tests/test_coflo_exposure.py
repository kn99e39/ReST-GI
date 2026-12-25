"""Exposure of a carrier's surfaces (coflo.transport.exposure): what an object that rests on a surface covers, the
exposed shares of the lattice nodes, and the link coupling with them."""
import unittest

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.physical.tracing import surface_cover
from coflo.transport.exposure import Exposure
from coflo.transport.field import FunctionalField
from coflo.transport.link_coupling import LinkCoupling
from coflo.transport.links_kernels import KernelLinkRelation
from coflo.transport.material_readout import plain_weights
from tests.test_coflo_links import CFG, FLIP, about_z, pose

DT = torch.float64
HALF = .3                                 # half the cube's edge
TURN = about_z(.3)                        # no edge of the cube in line with the sample grid


def room(lift):
    """A floor (2 x 2, patches of 0.5), a ceiling and a cube whose base is ``lift`` above the floor; the scene of the
    same shapes for the ray test."""
    spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
    cube = pose(HALF, (-.2, .1, HALF + lift), TURN)
    car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                          spec("cube", "box", cube, .3)], device="cuda")

    class Adapter:
        scene = mi.load_dict({"type": "scene",
                              "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f(pose(1., (0., 0., 0.)).tolist())},
                              "cube": {"type": "cube", "to_world": mi.ScalarTransform4f(cube.tolist())}})
    return car, Adapter


def uniform_on_the_exposed_part(car, ex, radiance):
    """The outgoing (5, 11) state that responds to a uniform irradiance on the exposed parts of the patches: the flux
    of the exposed volume of every incident (7) node, carried through the plain spatial weights."""
    out = FunctionalField(car, 5, 11)
    share = torch.ones((car.NP, 25), dtype=DT, device=car.device)
    share[ex.partial] = ex.pushed(7, 5)
    share[ex.hidden] = 0
    measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(car.NP, car.NB, 1, 1)
    volume = out._node_volume.to(DT).view(1, 1, 25, -1)
    out.values.view(car.NP, car.NB, 25, -1, 3)[:] = ((volume * measure * share[:, None, :, None])[..., None] * radiance.to(DT)).float()
    return out


@unittest.skipUnless(torch.cuda.is_available(), "the carrier and the ray test run on the GPU")
class ExposureTest(unittest.TestCase):
    def test_a_cube_covers_its_base_on_the_floor_with_and_without_a_gap(self):
        base = (2 * HALF) ** 2 / 4.0                              # of the floor's area
        for lift in (0.0, 0.005):
            car, adapter = room(lift)
            ex = Exposure(car, surface_cover(adapter))
            floor = car.patch_surface == car.index["floor"]
            covered = float(((1 - ex.exposed[floor]) * car.patch_area[floor]).sum() / car.patch_area[floor].sum())
            self.assertAlmostEqual(covered, base, delta=.002)
            self.assertTrue(bool((ex.exposed[car.patch_surface == car.index["ceiling"]] == 1).all()))
            cube = torch.nonzero(car.patch_surface == car.index["cube"])[:, 0]
            hidden = torch.isin(cube, ex.hidden)
            self.assertEqual(int(hidden.sum()), 4 if lift else 0)          # the base's patches face the floor across the gap
            self.assertTrue(bool((ex.exposed[cube[~hidden]] == 1).all()))

    def test_the_shares_are_those_of_the_exposed_volumes_and_a_uniform_light_reads_as_itself(self):
        car, adapter = room(0.0)
        ex = Exposure(car, surface_cover(adapter))
        self.assertGreater(len(ex.partial), 3)
        axis = torch.full((7,), 1 / 6, dtype=DT, device=car.device)
        axis[0] = axis[-1] = 1 / 12
        volume = (axis[:, None] * axis[None, :]).reshape(-1)
        torch.testing.assert_close((ex.mass(7) * volume).sum(1), ex.exposed[ex.partial], rtol=0, atol=1e-9)
        W0 = plain_weights(7, 5, car.device, DT)
        torch.testing.assert_close(ex.pushed(7, 5) * (volume @ W0.T), (ex.mass(7) * volume) @ W0.T, rtol=1e-9, atol=1e-12)
        for level in (0, 1, 2):
            means = ex.cell_means(level, 7)
            torch.testing.assert_close(means.sum(-1), torch.ones_like(means[..., 0]), rtol=1e-5, atol=0)
        # a uniform irradiance on the exposed part: after normalise every node holds the same radiance
        radiance = torch.tensor([.5, 1., 2.], device=car.device)
        out = uniform_on_the_exposed_part(car, ex, radiance)
        v = out.values.view(car.NP, car.NB, 25, -1, 3)
        ex.normalise(v, 7, 5)
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(car.NP, car.NB, 1, 1, 1).float()
        read = v / (out._node_volume.float().view(1, 1, 25, -1, 1) * measure)
        torch.testing.assert_close(read[ex.partial], radiance.expand_as(read[ex.partial]), rtol=1e-4, atol=0)

    def test_the_coupling_sends_the_radiance_of_the_exposed_part_and_nothing_lands_under_the_cube(self):
        car, adapter = room(0.0)
        ex = Exposure(car, surface_cover(adapter))
        radiance = torch.tensor([.5, 1., 2.], device=car.device)
        out = uniform_on_the_exposed_part(car, ex, radiance)
        on_partial = lambda rel: torch.isin(rel.col // car.NB, ex.partial)
        plain = KernelLinkRelation(car, angles=True, ordered=False, **CFG)
        low = LinkCoupling(plain).radiance(out)[on_partial(plain)]            # the lumped values under the hats
        self.assertLess(float(low[:, 1].min()), .7)
        rel = KernelLinkRelation(car, angles=True, ordered=False, exposure=ex, **CFG)
        C = LinkCoupling(rel, exposure=ex)
        sent = C.radiance(out)[on_partial(rel)]
        self.assertGreater(len(sent), 1000)
        torch.testing.assert_close(sent, radiance.expand_as(sent), rtol=.02, atol=0)
        # the flux of every address is kept, and it lies on the exposed parts
        inc = C.apply(out)
        flux = (car.patch_area[rel.row // car.NB] * car.bin_projected[rel.row % car.NB]).float()[:, None] * rel.coef[:, None] * C.radiance(out)
        expected = torch.zeros((car.NP * car.NB, 3), device=car.device).index_add_(0, rel.row, flux)
        torch.testing.assert_close(inc.values.view(car.NP * car.NB, -1, 3).sum(1), expected, rtol=2e-4, atol=1e-9)
        landed = inc.values.view(car.NP, car.NB, 49, -1, 3)[ex.partial].sum((1, 3, 4))
        self.assertEqual(float(landed[ex.mass(7) == 0].abs().max()), 0.)
        self.assertGreater(float(landed[ex.mass(7) > .5].min()), 0.)

    def test_a_covered_part_neither_sends_nor_receives(self):
        car, adapter = room(0.005)
        ex = Exposure(car, surface_cover(adapter))
        self.assertEqual(len(ex.hidden), 4)
        plain = KernelLinkRelation(car, **CFG)
        rel = KernelLinkRelation(car, exposure=ex, **CFG)
        ends = lambda r: torch.isin(r.row // car.NB, ex.hidden) | torch.isin(r.col // car.NB, ex.hidden)
        self.assertGreater(int(ends(plain).sum()), 0)                         # the gap's own light, without the exposure
        self.assertEqual(int(ends(rel).sum()), 0)

    def equal(self, a, b):
        """Two exposures of the same poses: the same covered points and shares."""
        self.assertTrue(torch.equal(a.partial, b.partial) and torch.equal(a.hidden, b.hidden) and torch.equal(a.e, b.e))
        torch.testing.assert_close(a.exposed, b.exposed, rtol=0, atol=1e-12)
        self.assertTrue(torch.equal(a.involved, b.involved))
        for made in (lambda x: x.mass(7), lambda x: x.pushed(7, 5), lambda x: x.operator(7, 5), lambda x: x.cell_means(0, 7), lambda x: x.cell_means(2, 5)):
            torch.testing.assert_close(made(a), made(b), rtol=0, atol=1e-6)

    def test_an_update_samples_what_a_move_can_cover_and_equals_a_new_exposure(self):
        car, adapter = room(0.0)
        ex = Exposure(car, surface_cover(adapter))
        shares = ex.mass(7), ex.operator(7, 5), ex.cell_means(2, 5)               # kept for the patches that stay as they are
        asked, sample = [], ex._sample
        ex._sample = lambda patches, G: (asked.append(patches), sample(patches, G))[1]
        for lift, shift, turn in ((.0, (-.1, .1), .3), (.005, (.3, -.3), .7), (.5, (.3, -.3), .7), (.0, (-.2, .1), .3)):
            cube = pose(HALF, (*shift, HALF + lift), about_z(turn))
            car.set_pose("cube", torch.as_tensor(cube, dtype=DT, device=car.device))
            adapter.scene = mi.load_dict({"type": "scene",
                                          "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f(pose(1., (0., 0., 0.)).tolist())},
                                          "cube": {"type": "cube", "to_world": mi.ScalarTransform4f(cube.tolist())}})
            asked.clear()
            self.assertTrue(ex.update())
            some = torch.unique(torch.cat(asked))
            self.assertFalse(bool((car.patch_surface[some] == car.index["ceiling"]).any()))     # out of the cube's reach
            self.assertLess(int((car.patch_surface[some] == car.index["floor"]).sum()), 16)
            self.equal(ex, Exposure(car, surface_cover(adapter)))
        self.assertFalse(ex.update())

    def test_samples_in_a_kernel_equal_those_on_tensors(self):
        for lift in (0.0, 0.005):
            car, adapter = room(lift)
            cover = surface_cover(adapter)
            kernel, tensors = Exposure(car, cover), Exposure(car, lambda *a: cover(*a))
            self.assertIsNotNone(kernel._charts)
            self.assertIsNone(tensors._charts)
            self.equal(kernel, tensors)

    def test_a_shape_that_is_no_surface_of_the_carrier_covers_where_it_is_reported(self):
        car, adapter = room(0.0)
        plate = lambda x: pose(.25, (x, -.6, .004), FLIP)
        cube = pose(HALF, (-.2, .1, HALF), TURN)

        def at(x):
            adapter.scene = mi.load_dict({"type": "scene",
                                          "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f(pose(1., (0., 0., 0.)).tolist())},
                                          "cube": {"type": "cube", "to_world": mi.ScalarTransform4f(cube.tolist())},
                                          "plate": {"type": "rectangle", "to_world": mi.ScalarTransform4f(plate(x).tolist())}})
        at(-.6)
        ex = Exposure(car, surface_cover(adapter))
        floor = car.patch_surface == car.index["floor"]
        covered = lambda e: float(((1 - e.exposed[floor]) * car.patch_area[floor]).sum())
        self.assertAlmostEqual(covered(ex), (2 * HALF) ** 2 + .25, delta=.01)
        at(.6)
        self.assertFalse(ex.update())                                             # no surface of the carrier has moved
        ex.disturb("rect", plate(-.6))
        ex.disturb("rect", plate(.6))
        self.assertTrue(ex.update())
        self.equal(ex, Exposure(car, surface_cover(adapter)))

    def test_the_exposure_follows_a_rigid_edit(self):
        car, adapter = room(0.0)
        ex = Exposure(car, surface_cover(adapter))
        before = ex.partial.clone()
        self.assertFalse(ex.update())
        moved = pose(HALF, (.45, -.4, HALF), about_z(.8))
        car.set_pose("cube", torch.as_tensor(moved, dtype=DT, device=car.device))
        self.assertTrue(ex.update())
        self.assertFalse(torch.equal(before, ex.partial) if len(before) == len(ex.partial) else False)
        floor = car.patch_surface == car.index["floor"]
        covered = float(((1 - ex.exposed[floor]) * car.patch_area[floor]).sum() / car.patch_area[floor].sum())
        self.assertAlmostEqual(covered, (2 * HALF) ** 2 / 4.0, delta=.004)


if __name__ == "__main__":
    unittest.main()
