"""Link relation (coflo.transport.links, links_kernels): kernel version against the tensor reference, selective update
against a build from nothing, blockers."""
import math
import unittest

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import FunctionalField
from coflo.transport.link_coupling import LinkCoupling, hat_means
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
        a = LinkRelation(car, tables=tab, free=("panel",), angles=True, **CFG)
        b = KernelLinkRelation(car, tables=tab, free=("panel",), angles=True, **CFG)
        self.assertGreater(len(a.ent["key"]), 1000)
        oa, ob = torch.argsort(a.ent["key"]), torch.argsort(b.ent["key"])
        self.assertTrue(torch.equal(a.ent["key"][oa], b.ent["key"][ob]))
        torch.testing.assert_close(b.ent["coef"][ob], a.ent["coef"][oa], rtol=2e-4, atol=1e-12)
        torch.testing.assert_close(b.ent["ang"][ob], a.ent["ang"][oa], rtol=0, atol=2e-4)

    def test_update_after_an_edit_equals_a_build_from_nothing(self):
        car = carrier()
        tab = Elements(car, 4)
        rel = KernelLinkRelation(car, tables=tab, free=("panel",), angles=True, **CFG)
        moved = pose(.3, (.1, -.3, .45), about_z(.6))
        for old, new in ((CUBE, moved), (moved, CUBE)):
            move(car, "cube", old, new)
            counts = rel.update()
            self.assertGreater(counts["entries_kept"], 0)
            ok, diff = same_entries(rel, KernelLinkRelation(car, tables=tab, free=("panel",), angles=True, **CFG))
            self.assertIn("ang", diff)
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

    def test_hat_means_sum_to_one_and_reduce_to_the_hat_at_a_point(self):
        lo = torch.tensor([0., .1, .5, .3, .97], dtype=torch.float64)
        hi = torch.tensor([1., .35, .5, .3 + 1e-9, 1.], dtype=torch.float64)
        w = hat_means(lo, hi, 7)
        torch.testing.assert_close(w.sum(1), torch.ones(5, dtype=torch.float64))
        torch.testing.assert_close(w[0], torch.tensor([.5, 1, 1, 1, 1, 1, .5], dtype=torch.float64) / 6)
        self.assertEqual(float(w[2, 3]), 1.)

    def test_coupling_of_states_keeps_the_flux_of_every_address_and_reads_a_uniform_radiance_as_itself(self):
        car = carrier()
        rel = KernelLinkRelation(car, tables=Elements(car, 4), free=("panel",), angles=True, ordered=False, **CFG)
        C = LinkCoupling(rel)
        out = FunctionalField(car, 5, 11)
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(-1, 1, 1).float()
        radiance = torch.tensor([.5, 1., 2.], device=car.device)
        out.values.view(car.NP * car.NB, -1, 3)[:] = out._node_volume.float()[None, :, None] * measure * radiance      # uniform radiance
        torch.testing.assert_close(C.radiance(out), radiance.expand(len(rel.row), 3), rtol=1e-4, atol=0)
        inc = C.apply(out)
        flux = (car.patch_area[rel.row // car.NB] * car.bin_projected[rel.row % car.NB]).float() * rel.coef
        expected = torch.zeros(car.NP * car.NB, device=car.device).index_add_(0, rel.row, flux)[:, None] * radiance
        got = inc.values.view(car.NP * car.NB, -1, 3).sum(1)
        torch.testing.assert_close(got, expected, rtol=2e-4, atol=1e-9)
        self.assertGreaterEqual(float(inc.values.min()), 0.)

    def test_the_source_state_comes_from_the_links_that_leave_an_emitting_surface(self):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        room = [spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                spec("cube", "box", CUBE, .3)]
        light = spec("panel", "rect", pose(.3, (0., 0., 1.2), FLIP), .6)
        car, full = SurfaceCarrier(room, device="cuda"), SurfaceCarrier(room + [light], device="cuda")
        rel = KernelLinkRelation(full, tables=Elements(full, 4), free=("panel",), angles=True, ordered=False, **CFG)
        radiance = (3., 2., 1.)
        C = LinkCoupling(rel, carrier=car, emitters={"panel": radiance})
        cells = car.NP * car.NB
        s = C.source()
        self.assertEqual(s.values.shape[0], cells * s.lattice.per)
        from_light = (rel.row < cells) & (rel.col >= cells)
        flux = (full.patch_area[rel.row // car.NB] * full.bin_projected[rel.row % car.NB]).float() * rel.coef
        expected = torch.zeros(cells, device=car.device).index_add_(0, rel.row[from_light], flux[from_light])
        got = s.values.view(cells, -1, 3).sum(1)
        torch.testing.assert_close(got, expected[:, None] * torch.tensor(radiance, device=car.device), rtol=2e-4, atol=1e-9)
        # the panel faces the floor: its light arrives there and on the cube's top, none on the ceiling behind it
        per_surface = torch.zeros(3, device=car.device).index_add_(0, car.patch_surface.repeat_interleave(car.NB), got[:, 0])
        self.assertGreater(float(per_surface[0]), 0.)
        self.assertEqual(float(per_surface[1]), 0.)
        # C on the transport carrier leaves out every link of the panel
        out = FunctionalField(car, 5, 11)
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(-1, 1, 1).float()
        out.values.view(cells, -1, 3)[:] = out._node_volume.float()[None, :, None] * measure
        inside = (rel.row < cells) & (rel.col < cells)
        expected = torch.zeros(cells, device=car.device).index_add_(0, rel.row[inside], flux[inside])
        torch.testing.assert_close(C.apply(out).values.view(cells, -1, 3).sum(1)[:, 0], expected, rtol=2e-4, atol=1e-9)

    def test_a_scene_coupling_follows_rigid_edits_and_equals_a_build_at_the_new_pose(self):
        from types import SimpleNamespace
        from coflo.transport.link_coupling import scene_coupling
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        room = lambda cube: [spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                             spec("cube", "box", cube, .3)]
        adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        moved = pose(.3, (.35, .1, .3), about_z(.4))
        car = SurfaceCarrier(room(CUBE), device="cuda")
        C = scene_coupling(adapter, car, **{k: v for k, v in CFG.items() if k != "keys"})
        cells = car.NP * car.NB
        self.assertTrue(bool((C.src.col >= cells).all()) and bool((C.src.row < cells).all()))     # only light-to-room links
        before = C.source().values.clone()
        move(car, "cube", CUBE, moved)
        C.update()
        after = C.source().values
        self.assertGreater(float((after - before).abs().max()), 0.)             # the cube's shadow moved
        fresh = scene_coupling(adapter, SurfaceCarrier(room(moved), device="cuda"), **{k: v for k, v in CFG.items() if k != "keys"})
        torch.testing.assert_close(after, fresh.source().values, rtol=1e-4, atol=1e-7 * float(after.abs().max()))
        # the light arriving in the room: the panel's power (pi L A, red channel) times the form factor of the floor
        # as seen from the panel's centre (a 2 m square 1.9 m below it); the cube takes the place of its shadow
        h, r = 1.9, math.sqrt(1 + 1.9 ** 2)
        expected = math.pi * 3. * .36 * 4 / (2 * math.pi) * 2 / r * math.atan(1 / r)
        self.assertLess(abs(float(after.view(cells, -1, 3)[..., 0].sum()) / expected - 1), .05)


if __name__ == "__main__":
    unittest.main()
