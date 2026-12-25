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
from coflo.physical.tracing import segment_occluder
from coflo.transport.link_coupling import LinkCoupling, hat_means, node_mass_ratio
from coflo.transport.links import Elements, LinkRelation, ap_max, azimuth_sectors, move, same_entries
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


def mesh_carrier():
    """A room of two rectangles with a mesh sphere: the default mesh chart (atlas) has a weighted area measure."""
    from tests.test_coflo_mesh_carrier import uv_sphere
    spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
    return SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                           spec("ball", "mesh", pose(1., (.1, 0., .9)), .3, mesh=uv_sphere(.35))], device="cuda")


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

    def test_an_azimuth_interval_is_shared_among_the_sectors_it_covers(self):
        nphi = 16
        phf = torch.tensor([.03, .5, .97, .26, .5], dtype=torch.float64, device="cuda")
        ap = torch.tensor([.01, .5 / nphi, .2, ap_max(nphi), 0.], dtype=torch.float64, device="cuda")
        i, k, share, centre, half = azimuth_sectors(phf, ap, nphi)
        add = lambda v: torch.zeros(5, dtype=torch.float64, device="cuda").index_add_(0, i, v)
        torch.testing.assert_close(add(share), torch.ones(5, dtype=torch.float64, device="cuda"))
        torch.testing.assert_close(add(2 * half / nphi), 2 * ap)                # the overlaps make up the interval
        self.assertEqual(len(torch.unique(i * nphi + k)), len(i))               # no sector twice
        self.assertEqual(sorted(k[i == 2].tolist()), [0, 1, 2, 12, 13, 14, 15])  # around the turn
        self.assertEqual(sorted(k[i == 3].tolist()), list(range(nphi)))         # the widest interval: every sector
        self.assertEqual(k[i == 4].tolist(), [8])                               # no width: the direction's own sector
        self.assertTrue(bool(((centre >= 0) & (centre <= 1)).all()))

    def test_a_sender_straight_above_reaches_the_sectors_around_the_normal(self):
        # a small panel 1 m above the floor: seen from below it lies on the normal, where a solid angle far below a
        # direction bin still spans most azimuth sectors
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5),
                              spec("panel", "rect", pose(.1, (.125, .125, 1.), FLIP), .3)], device="cuda")
        for cls in (LinkRelation, KernelLinkRelation):
            rel = cls(car, tables=Elements(car, 4), free=("panel",), angles=True, ordered=False, **CFG)
            floor = car.patch_surface[rel.row // car.NB] == car.index["floor"]
            element = (rel.row // car.NB)[floor] * (1 << 20) + rel.cell[floor].long()
            sector = (rel.row % car.NB)[floor] % car.nphi
            ids, inv = torch.unique(element, return_inverse=True)
            met = torch.zeros((len(ids), car.nphi), dtype=torch.bool, device=car.device)
            met[inv, sector] = True
            self.assertGreaterEqual(int(met.sum(1).max()), 10, cls.__name__)
            self.assertLessEqual(int(met.sum(1).min()), 3, cls.__name__)        # far from the normal: a window of three
            flux = (car.patch_area[rel.row // car.NB] * car.bin_projected[rel.row % car.NB]).float() * rel.coef
            self.assertGreater(float(flux[floor].sum()), 0.)

    def test_a_narrow_lobe_and_a_least_level_split_the_sender_elements_further(self):
        car = carrier()
        tab = Elements(car, 4)
        cfg = dict(tables=tab, free=("panel",), angles=True, **CFG)
        base = KernelLinkRelation(car, **cfg)
        one = torch.ones(len(car.specs))
        self.assertTrue(same_entries(base, KernelLinkRelation(car, lobe_s=one, lobe_r=one, **cfg))[0])
        floor = car.index["floor"]
        lobe = one.clone()
        lobe[floor] = .25
        per_sender = lambda rel: torch.bincount(car.patch_surface[rel.leaf[4]], minlength=len(car.specs))
        per_receiver = lambda rel: torch.bincount(car.patch_surface[rel.leaf[0]], minlength=len(car.specs))
        others = torch.arange(len(car.specs), device=car.device) != floor
        sent = KernelLinkRelation(car, lobe_s=lobe, **cfg)                      # links that leave the floor
        self.assertGreater(int(per_sender(sent)[floor]), int(per_sender(base)[floor]))
        self.assertTrue(torch.equal(per_sender(sent)[others], per_sender(base)[others]))
        got = KernelLinkRelation(car, lobe_r=lobe, **cfg)                       # links that arrive on the floor
        self.assertGreater(int(per_receiver(got)[floor]), int(per_receiver(base)[floor]))
        self.assertTrue(torch.equal(per_receiver(got)[others], per_receiver(base)[others]))
        self.assertTrue(same_entries(sent, LinkRelation(car, lobe_s=lobe, **cfg))[1]["key"] == 0)
        least = KernelLinkRelation(car, min_level=2, **cfg)
        self.assertEqual(int(least.leaf[5].min()), 2)
        self.assertEqual(int(base.leaf[5].min()), 0)
        # the finer relations carry the same flux; between two surfaces it moves with the finer cut of the cube's and
        # the ball's shadows (this test's coarse setting tests visibility on elements of level 1)
        def flux(rel):
            f = (car.patch_area[rel.ent["row"] // car.NB] * car.bin_projected[rel.ent["row"] % car.NB]).double() * rel.ent["coef"]
            pair = car.patch_surface[rel.ent["row"] // car.NB] * len(car.specs) + car.patch_surface[rel.ent["col"] // car.NB]
            return torch.zeros(len(car.specs) ** 2, dtype=torch.float64, device=car.device).index_add_(0, pair, f)
        for rel in (sent, got, least):
            torch.testing.assert_close(flux(rel), flux(base), rtol=.1, atol=1e-4)
            self.assertAlmostEqual(float(flux(rel).sum() / flux(base).sum()), 1., delta=.005)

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

    def test_a_scene_coupling_with_the_lobe_rule_follows_rigid_edits_as_well(self):
        from types import SimpleNamespace
        from coflo.transport.link_coupling import scene_coupling
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        room = lambda cube: [spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                             spec("cube", "box", cube, .3)]
        adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        moved = pose(.3, (.35, .1, .3), about_z(.4))
        cfg = {k: v for k, v in CFG.items() if k != "keys"}
        lobes = torch.tensor([0., math.pi / 4, math.pi / 4])                    # a mirror floor, wide lobes elsewhere
        car = SurfaceCarrier(room(CUBE), device="cuda")
        plain = scene_coupling(adapter, car, keys=True, **cfg)
        C = scene_coupling(adapter, car, lobes=lobes, keys=True, **cfg)
        self.assertGreater(len(C.rel.row), len(plain.rel.row))                  # links that leave the floor
        self.assertGreater(len(C.src.row), len(plain.src.row))                  # the light's links that arrive on it
        move(car, "cube", CUBE, moved)
        C.update()
        # the same links as a build at the new pose, on the edited carrier and on a carrier made there; the coefficients
        # agree within single-precision rounding (a few of them differ in the last bits: the kernels see other batches)
        again = scene_coupling(adapter, car, lobes=lobes, keys=True, **cfg)
        fresh = scene_coupling(adapter, SurfaceCarrier(room(moved), device="cuda"), lobes=lobes, keys=True, **cfg)
        for other, rtol in ((again, 1e-5), (fresh, 1e-4)):
            for mine, built in ((C.rel, other.rel), (C.src, other.src)):
                oa, ob = torch.argsort(mine.ent["key"]), torch.argsort(built.ent["key"])
                self.assertTrue(torch.equal(mine.ent["key"][oa], built.ent["key"][ob]))
                torch.testing.assert_close(mine.ent["coef"][oa], built.ent["coef"][ob], rtol=rtol, atol=1e-12)
        after = C.source().values
        torch.testing.assert_close(after, fresh.source().values, rtol=1e-4, atol=1e-7 * float(after.abs().max()))

    def test_an_element_s_share_of_its_patch_follows_the_chart_s_area_density(self):
        car = mesh_carrier()
        self.assertFalse(car.uniform_measure)
        tab = Elements(car, 4)
        P = car.NP
        level = lambda l: tab.share[int(tab.ebase[l]):int(tab.ebase[l + 1])].view(P, 1 << l, 1 << l)
        ball = car.patch_surface == car.index["ball"]
        for l in range(5):
            s = level(l)
            torch.testing.assert_close(s.sum((1, 2)), torch.ones(P, dtype=s.dtype, device=s.device), rtol=1e-12, atol=0)
            self.assertTrue(torch.equal(s[~ball], torch.full_like(s[~ball], .25 ** l)))        # uniform charts: exactly
            if l:
                half = 1 << (l - 1)
                torch.testing.assert_close(s.view(P, half, 2, half, 2).sum((2, 4)), level(l - 1), rtol=1e-12, atol=0)
        s = level(4)[ball]
        self.assertGreater(float((s.amax((1, 2)) / s.amin((1, 2)).clamp_min(1e-30)).max()), 1.05)   # weighted indeed
        # the share times the patch's area is the area of the cell's quadrilateral on the surface
        n = 17
        cor = tab.corner[int(tab.cbase[4]):int(tab.cbase[5])].view(P, n, n, 3)
        quad = .5 * torch.linalg.norm(torch.linalg.cross(cor[:, 1:, 1:] - cor[:, :-1, :-1], cor[:, 1:, :-1] - cor[:, :-1, 1:]), dim=-1)
        ratio = (quad / (car.patch_area[:, None, None] * level(4)).clamp_min(1e-30))[ball]
        self.assertLess(abs(float(ratio.median()) - 1), .03)

    def test_a_mesh_blocks_as_the_box_of_its_shape(self):
        from tests.test_coflo_mesh_carrier import cube as cube_mesh
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        lifted = pose(.29, (-.23, .04, .61), about_z(.3))        # no face or edge in line with the segments' grid
        room = [spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5)]
        box = SurfaceCarrier(room + [spec("cube", "box", lifted, .3)], device="cuda")
        mesh = SurfaceCarrier(room + [spec("cube", "mesh", lifted, .3, mesh=cube_mesh(1.))], device="cuda")

        class Adapter:
            scene = mi.load_dict({"type": "scene", "cube": {"type": "cube", "to_world": mi.ScalarTransform4f(lifted.tolist())}})

        def between(car, rel):                                   # what each floor patch takes from the ceiling
            keep = (car.patch_surface[rel.row // car.NB] == 0) & (car.patch_surface[rel.col // car.NB] == 1)
            return torch.zeros(car.NP, dtype=torch.float64, device=car.device).index_add_(0, rel.row[keep] // car.NB, rel.coef[keep].double())

        closed = between(box, KernelLinkRelation(box, **CFG))
        tested = between(mesh, KernelLinkRelation(mesh, occluder=segment_occluder(Adapter), **CFG))
        open_ = between(mesh, KernelLinkRelation(mesh, **CFG))    # without the scene's test a mesh hides nothing
        floor = box.patch_surface == 0
        torch.testing.assert_close(tested[floor], closed[floor], rtol=2e-3, atol=1e-9)
        self.assertGreater(float(open_.sum()), 1.02 * float(tested.sum()))

    def test_coupling_on_a_weighted_chart_reads_a_uniform_radiance_as_itself_and_keeps_the_flux(self):
        car = mesh_carrier()
        rel = KernelLinkRelation(car, angles=True, ordered=False, **CFG)
        C = LinkCoupling(rel)
        out = FunctionalField(car, 5, 11)
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(car.NP, car.NB, 1).float()
        radiance = torch.tensor([.5, 1., 2.], device=car.device)
        ratio = node_mass_ratio(car, 5)[:, :, None, None]         # a node's volume on a weighted chart: over this
        volume = out._node_volume.float().view(1, 5, 5, -1).expand(car.NP, 5, 5, -1)
        volume = torch.where(ratio > 0, volume / ratio.clamp_min(1e-30), torch.zeros_like(volume)).reshape(car.NP, 1, -1)
        out.values.view(car.NP, car.NB, -1, 3)[:] = (volume * measure)[..., None] * radiance
        torch.testing.assert_close(C.radiance(out), radiance.expand(len(rel.row), 3), rtol=1e-3, atol=0)
        inc = C.apply(out)
        flux = (car.patch_area[rel.row // car.NB] * car.bin_projected[rel.row % car.NB]).float() * rel.coef
        expected = torch.zeros(car.NP * car.NB, device=car.device).index_add_(0, rel.row, flux)[:, None] * radiance
        got = inc.values.view(car.NP * car.NB, -1, 3).sum(1)
        torch.testing.assert_close(got, expected, rtol=2e-4, atol=1e-9)
        self.assertGreaterEqual(float(inc.values.min()), 0.)


if __name__ == "__main__":
    unittest.main()
