"""Exposure of a carrier's surfaces (coflo.transport.exposure): what an object that rests on a surface covers, the
exposed shares of the lattice nodes, and the link coupling with them."""
import unittest
from unittest import mock

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.physical.tracing import surface_cover
from coflo.transport.exposure import Exposure, SceneCover, ShapeCover, scene_exposure
from coflo.transport.field import FunctionalField
from coflo.transport.link_coupling import LinkCoupling
from coflo.transport.links_kernels import KernelLinkRelation
from coflo.transport.material_readout import plain_weights
from tests.test_coflo_links import CFG, FLIP, about_z, pose
from tests.test_coflo_mesh_carrier import sheet, uv_sphere

DT = torch.float64
HALF = .3                                 # half the cube's edge
TURN = about_z(.3)                        # no edge of the cube in line with the sample grid


def spec(name, kind, m, size, **settings):
    return SurfaceSpec(name, kind, tuple(float(v) for v in np.asarray(m).reshape(-1)), size, **settings)


def scene_of(car, others=()):
    """The adapter of a scene of the carrier's shapes at their present poses and of ``others`` (name, kind, pose), for the reference: the scene's
    ray test."""
    d = {"type": "scene"}
    for name, kind, m, mesh in [(s.shape_id, s.kind, m.numpy(), s.mesh) for s, (m, _) in zip(car.specs, car.world)] + [(*o, None) for o in others]:
        if kind == "mesh":
            M = d[name] = mi.Mesh(name, len(mesh.vertices), len(mesh.faces))
            p = mi.traverse(M)
            p["vertex_positions"], p["faces"] = mi.Float((np.asarray(mesh.vertices) @ m[:3, :3].T + m[:3, 3]).ravel()), mi.UInt32(np.asarray(mesh.faces).ravel().astype(np.uint32))
            p.update()
        else:
            d[name] = {"type": dict(rect="rectangle", box="cube", sphere="sphere")[kind], "to_world": mi.ScalarTransform4f(np.asarray(m).tolist())}

    class Adapter:
        scene = mi.load_dict(d)
        emitters = [(spec(name, kind, m, 1.), (1., 1., 1.)) for name, kind, m in others]
    return Adapter


def room(lift):
    """A floor (2 x 2, patches of 0.5), a ceiling and a cube whose base is ``lift`` above the floor."""
    return SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                           spec("cube", "box", pose(HALF, (-.2, .1, HALF + lift), TURN), .3)], device="cuda")


FULL = dict(cube=pose(HALF, (-.45, .4, HALF), TURN), ball=pose(.25, (.35, -.4, .25)), plate=pose(.12, (-.45, .4, 2 * HALF + .004), about_z(.7) @ FLIP),
            bowl=pose(1., (.13, .07, .06), about_z(.2)), pea=pose(1., (.52, .45, .245), about_z(.1)))


def full_room(at=FULL):
    """All kinds of surfaces near each other: on the floor a cube with a plate 4 mm over it, which faces it, a ball, and a bowl (a
    mesh) with a ball in it (a mesh)."""
    bowl = sheet(12, 12, .7, .7, lambda x, y: .8 * ((x - .35) ** 2 + (y - .33) ** 2))
    return SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5), spec("cube", "box", at["cube"], .3),
                           spec("ball", "sphere", at["ball"], .2), spec("plate", "rect", at["plate"], .3), spec("bowl", "mesh", at["bowl"], .25, mesh=bowl),
                           spec("pea", "mesh", at["pea"], .2, mesh=uv_sphere(.18))], device="cuda")


def set_pose(car, name, m):
    car.set_pose(name, torch.as_tensor(np.asarray(m), dtype=DT))


def covered_points(ex):
    """[NP, grid, grid] bool: the covered points of all patches."""
    out = (ex.code == -2)[:, None, None].repeat(1, ex.grid, ex.grid)
    out[ex.partial] = ~ex.e
    return out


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


@unittest.skipUnless(torch.cuda.is_available(), "the kernels and the ray test run on the GPU")
class ExposureTest(unittest.TestCase):
    # ------------------------------------------------------------------------------------------------ which points are covered
    def test_a_cube_covers_its_base_on_the_floor_with_and_without_a_gap(self):
        base = (2 * HALF) ** 2 / 4.0                              # of the floor's area
        for lift in (0.0, 0.005):
            car = room(lift)
            for ex in (Exposure(car), Exposure(car, surface_cover(scene_of(car)))):
                floor = car.patch_surface == car.index["floor"]
                covered = float(((1 - ex.exposed[floor]) * car.patch_area[floor]).sum() / car.patch_area[floor].sum())
                self.assertAlmostEqual(covered, base, delta=.002)
                self.assertTrue(bool((ex.exposed[car.patch_surface == car.index["ceiling"]] == 1).all()))
                cube = torch.nonzero(car.patch_surface == car.index["cube"])[:, 0]
                hidden = torch.isin(cube, ex.hidden)
                self.assertEqual(int(hidden.sum()), 4 if lift else 0)          # the base's patches face the floor across the gap
                self.assertTrue(bool((ex.exposed[cube[~hidden]] == 1).all()))

    def test_the_shapes_cover_what_the_scene_s_ray_test_finds(self):
        car = full_room()
        on = lambda ex, name: int(covered_points(ex)[car.patch_surface == car.index[name]].sum())
        for others in ((), (("lamp", "rect", pose(.2, (.6, -.6, 1.996), FLIP)),)):
            adapter = scene_of(car, others)
            ex = scene_exposure(adapter, car)
            self.assertIsInstance(ex.sampler, ShapeCover)
            want = Exposure(car, surface_cover(adapter))
            self.assertIsInstance(want.sampler, SceneCover)
            for name in ("floor", "cube", "bowl", "pea", "plate"):
                self.assertGreater(on(want, name), 20, name)
            self.assertEqual(on(ex, "ceiling") > 0, bool(others))                  # under the lamp's back
            different = covered_points(ex) != covered_points(want)
            self.assertLessEqual(int(different.sum()), 4)                          # points on an outline, where rounding decides
        adapter = scene_of(car, others)
        adapter.emitters = []                                                      # a shape that nobody knows of: the scene is asked
        ex = scene_exposure(adapter, car)
        self.assertIsInstance(ex.sampler, SceneCover)
        self.same_points(ex, want)

    def test_a_scout_grid_finds_the_covered_patches_of_a_large_carrier(self):
        car = full_room()
        plain = Exposure(car, scout=16)
        self.assertEqual(plain.scout, 0)                                           # it is not needed here
        with mock.patch("coflo.transport.exposure.LANES", 1 << 14):                # .. as if more patches were there than fit in one launch
            ex = Exposure(car, scout=16)
            self.assertEqual(ex.scout, 16)
            self.same_points(ex, plain)
            set_pose(car, "ball", pose(.25, (.2, -.45, .25)))
            self.assertTrue(ex.update())
        self.same_points(ex, Exposure(car))

    # ------------------------------------------------------------------------------------------------ edits
    def same_points(self, a, b):
        self.assertTrue(torch.equal(a.partial, b.partial) and torch.equal(a.hidden, b.hidden) and torch.equal(a.e, b.e))
        self.assertTrue(torch.equal(a.exposed, b.exposed) and torch.equal(a.involved, b.involved) and torch.equal(a.code, b.code))

    def equal(self, a, b):
        """Two exposures of the same poses: the same covered points and shares."""
        self.same_points(a, b)
        for made in (lambda x: x.mass(7), lambda x: x.pushed(7, 5), lambda x: x.operator(7, 5), lambda x: x.cell_means(0, 7), lambda x: x.cell_means(2, 5)):
            torch.testing.assert_close(made(a), made(b), rtol=0, atol=1e-6)

    def asked(self, ex):
        """A list that receives the patches which the updates of ``ex`` ask."""
        out, ask = [], ex.sampler.asked

        def tell():
            out.append(ask())
            return out[-1]
        ex.sampler.asked = tell
        return out

    def test_an_update_asks_the_patches_near_what_has_moved_and_equals_a_new_exposure(self):
        car = room(0.0)
        ex = Exposure(car)
        shares = ex.mass(7), ex.operator(7, 5), ex.cell_means(2, 5)               # kept for the patches that stay as they are
        asked = self.asked(ex)
        for lift, shift, turn in ((.0, (-.1, .1), .3), (.005, (.3, -.3), .7), (.5, (.3, -.3), .7), (.0, (-.2, .1), .3)):
            before, since, version = covered_points(ex), ex.stamp.clone(), ex.version
            set_pose(car, "cube", pose(HALF, (*shift, HALF + lift), about_z(turn)))
            self.assertTrue(ex.update())
            some = torch.as_tensor(asked[-1], device="cuda")
            self.assertFalse(bool((car.patch_surface[some] == car.index["ceiling"]).any()))     # out of the cube's reach
            self.assertLess(int((car.patch_surface[some] == car.index["floor"]).sum()), 16)
            self.equal(ex, Exposure(car))
            self.equal(ex, Exposure(car, surface_cover(scene_of(car))))
            other = (covered_points(ex) != before).flatten(1).any(1)               # the version that a patch's points are from
            self.assertEqual(ex.version, version + 1)
            self.assertTrue(torch.equal(ex.stamp, torch.where(other, ex.version, since).to(torch.int32)))
        self.assertFalse(ex.update())
        self.assertEqual(len(asked), 4)

    def test_updates_with_all_kinds_of_surfaces(self):
        car, at = full_room(), dict(FULL)
        ex, by_rays = Exposure(car), Exposure(car, surface_cover(adapter := scene_of(car)))
        ex.mass(7), ex.operator(7, 5), ex.cell_means(0, 7), ex.cell_means(2, 5)
        for name, m in (("ball", pose(.25, (.3, -.45, .25))), ("pea", pose(1., (.5, .43, .25))), ("bowl", pose(1., (.15, .05, .05), about_z(.3))),
                        ("cube", pose(HALF, (-.5, .3, HALF), about_z(.5))), ("plate", pose(.12, (-.5, .3, 2 * HALF + .003), about_z(.1) @ FLIP))):
            set_pose(car, name, m)
            adapter.scene = scene_of(car).scene
            self.assertTrue(ex.update())
            self.equal(ex, Exposure(car))
            by_rays.update()
            self.assertLessEqual(int((covered_points(ex) != covered_points(by_rays)).sum()), 4)

    def test_what_moves_as_one_body_keeps_its_cover(self):
        car = full_room()
        ex = Exposure(car)
        asked, before = self.asked(ex), covered_points(ex)
        motion = pose(1., (.1, -.05, .5), about_z(.4))                             # the cube and the plate over it, off the floor
        for name in ("cube", "plate"):
            set_pose(car, name, motion @ FULL[name])
        self.assertTrue(ex.update())
        surface = car.patch_surface[torch.as_tensor(asked[-1], device="cuda")]
        self.assertEqual(int((surface == car.index["plate"]).sum()), 0)            # nothing else was or is near it
        self.equal(ex, Exposure(car))
        own = (car.patch_surface == car.index["cube"]) | (car.patch_surface == car.index["plate"])
        self.assertGreater(int(before[own].sum()), 0)
        self.assertTrue(torch.equal(covered_points(ex)[own], before[own]) and int(ex.stamp[own].max()) == 1)
        version, tables = ex.version, ex.mass(7)
        for name in ("cube", "plate"):                                             # .. and now where nothing is: all stays as it is
            set_pose(car, name, pose(1., (.02, .03, .1)) @ motion @ FULL[name])
        self.assertFalse(ex.update())
        self.assertTrue(ex.version == version and ex.mass(7) is tables)
        self.equal(ex, Exposure(car))

    def test_a_shape_that_is_no_surface_of_the_carrier_covers_where_it_is(self):
        car = room(0.0)
        plate = lambda x: pose(.25, (x, -.6, .004), FLIP)
        ex = Exposure(car, others=[("rect", plate(-.6))])
        floor = car.patch_surface == car.index["floor"]
        covered = lambda e: float(((1 - e.exposed[floor]) * car.patch_area[floor]).sum())
        self.assertAlmostEqual(covered(ex), (2 * HALF) ** 2 + .25, delta=.01)
        self.assertFalse(ex.update())
        ex.place(0, plate(.6))
        self.assertTrue(ex.update())
        self.equal(ex, Exposure(car, others=[("rect", plate(.6))]))
        self.equal(ex, Exposure(car, surface_cover(scene_of(car, [("plate", "rect", plate(.6))]))))
        # a light that moves: the coupling tells the exposure
        adapter = scene_of(car, [("plate", "rect", plate(.6))])
        ex = scene_exposure(adapter, car)
        C = LinkCoupling(KernelLinkRelation(car, exposure=ex, angles=True, ordered=False, **CFG, fixed=[("rect", torch.linalg.inv(torch.as_tensor(plate(.6))))]), exposure=ex)
        C.lights = {"plate": torch.as_tensor(plate(.6))}
        C.update(scene_of(car, [("plate", "rect", plate(-.6))]).emitters)
        self.equal(ex, Exposure(car, others=[("rect", plate(-.6))]))

    def test_patches_that_are_left_out_stay_exposed(self):
        car = room(0.0)
        ex = Exposure(car, skip=car.patch_surface == car.index["floor"])
        self.assertFalse(ex)
        self.assertEqual(float(ex.exposed.min()), 1.)
        set_pose(car, "cube", pose(HALF, (.1, .1, HALF), TURN))
        self.assertFalse(ex.update())

    # ------------------------------------------------------------------------------------------------ what follows from the cover
    def test_the_shares_are_those_of_the_exposed_volumes_and_a_uniform_light_reads_as_itself(self):
        car = room(0.0)
        ex = Exposure(car)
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
        car = room(0.0)
        ex = Exposure(car)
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
        car = room(0.005)
        ex = Exposure(car)
        self.assertEqual(len(ex.hidden), 4)
        plain = KernelLinkRelation(car, **CFG)
        rel = KernelLinkRelation(car, exposure=ex, **CFG)
        ends = lambda r: torch.isin(r.row // car.NB, ex.hidden) | torch.isin(r.col // car.NB, ex.hidden)
        self.assertGreater(int(ends(plain).sum()), 0)                         # the gap's own light, without the exposure
        self.assertEqual(int(ends(rel).sum()), 0)


if __name__ == "__main__":
    unittest.main()
