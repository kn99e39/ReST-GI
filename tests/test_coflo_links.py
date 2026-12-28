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
from coflo.transport.link_coupling import LinkCoupling, hat_means, node_mass_ratio
from coflo.transport.links import Elements, LinkRelation, ap_max, azimuth_sectors, move, same_entries
from coflo.transport.links_kernels import CARRIED, Grids, KernelLinkRelation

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
        for car in (carrier(), mesh_carrier()):                  # flat patches and a sphere; a mesh with weighted charts
            free = ("panel",) if "panel" in car.index else ()
            a = LinkRelation(car, free=free, angles=True, **CFG)
            b = KernelLinkRelation(car, free=free, double=True, **CFG)
            self.assertGreater(len(a.ent["key"]), 1000)
            self.assertEqual(a.stats["leaves"], b.stats["leaves"])
            leaves = lambda r: torch.unique(r.leaf, dim=1)
            self.assertTrue(torch.equal(leaves(a), leaves(b)))
            oa, ob = torch.argsort(a.ent["key"]), torch.argsort(b.ent["key"])
            ours, theirs = b.ent, a.ent
            self.assertTrue(torch.equal(theirs["key"][oa], ours["key"][ob]))
            for k in ("row", "cell", "sender"):
                self.assertTrue(torch.equal(theirs[k][oa].long(), ours[k][ob].long()), k)
            torch.testing.assert_close(ours["coef"][ob], theirs["coef"][oa], rtol=2e-4, atol=1e-12)
            for k in ("wx", "wy", "wa"):
                torch.testing.assert_close(ours[k][ob], theirs[k][oa], rtol=0, atol=2e-4)
            torch.testing.assert_close(ours["ang"][ob, :4], theirs["ang"][oa, :4], rtol=0, atol=2e-4)
            # the direction in the sender's bin: one on the border of two sectors may be in either of them
            place = lambda e, o: (e["col"][o] // car.nphi, (e["col"][o] % car.nphi) + e["ang"][o, 5].double(), e["ang"][o, 4])
            (ring, turn, z), (ring0, turn0, z0) = place(ours, ob), place(theirs, oa)
            self.assertTrue(torch.equal(ring.long(), ring0.long()))
            torch.testing.assert_close(z, z0, rtol=0, atol=2e-4)
            d = (turn - turn0).abs()
            self.assertLess(float(torch.minimum(d, car.nphi - d).max()), 2e-4)

    def test_single_precision_keeps_the_flux_between_every_two_patches(self):
        for car in (carrier(), mesh_carrier()):
            free = ("panel",) if "panel" in car.index else ()
            a, b = (KernelLinkRelation(car, free=free, double=double, **CFG) for double in (True, False))
            def between(rel):
                pair = (rel.row // car.NB).long() * car.NP + rel.col // car.NB
                f = (car.bin_projected[rel.row % car.NB]).double() * rel.coef
                return torch.zeros(car.NP ** 2, dtype=torch.float64, device=car.device).index_add_(0, pair, f)
            x, y = between(a), between(b)
            self.assertLess(float((x - y).norm() / x.norm()), 2e-3)
            self.assertLess(abs(b.stats["leaves"] / a.stats["leaves"] - 1), 2e-3)

    def test_update_after_an_edit_equals_a_build_from_nothing(self):
        car = carrier()
        rel = KernelLinkRelation(car, free=("panel",), angles=True, **CFG)
        moved = pose(.3, (.1, -.3, .45), about_z(.6))
        for old, new in ((CUBE, moved), (moved, CUBE)):
            move(car, "cube", old, new)
            counts = rel.update()
            self.assertGreater(counts["entries_kept"], 0)
            ok, diff = same_entries(rel, KernelLinkRelation(car, free=("panel",), angles=True, **CFG))
            self.assertIn("ang", diff)
            self.assertTrue(ok, diff)

    def test_an_entry_can_keep_how_its_light_lies_over_a_curved_receiver(self):
        """``fans``: the light of the sixteen segments, one by one, on receivers that bend; the entries themselves are the same. Of a build, of an update, and in the order of the receivers."""
        car = mesh_carrier()
        make = lambda **kw: KernelLinkRelation(car, angles=True, double=True, **dict(dict(ordered=False, fans=True), **kw), **CFG)
        rel, plain = make(), make(fans=False)
        self.assertTrue(same_entries(rel, plain)[0])
        self.assertIsNone(plain.fans)
        self.assertTrue(torch.equal(rel.bends, car.patch_surface == car.index["ball"]))

        def bytes_of(r):
            return ((r.fans[:r.count, :, None] >> torch.tensor([0, 8, 16, 24], device="cuda")) & 255).view(-1, 16).double()
        parts = lambda code: ((code >> 16).long(), (code >> 8 & 255).long(), (code & 255).long())
        for _ in range(2):
            ref = LinkRelation(car, angles=True, **CFG)
            patch, sender = torch.div(rel.row, car.NB, rounding_mode="floor").long(), torch.div(rel.col, car.NB, rounding_mode="floor").long()
            on, got = rel.bends[patch], bytes_of(rel)
            self.assertGreater(int(on.sum()), 1000)
            self.assertEqual(float(got[~on].abs().max()), 0.)
            r, s = (patch[on], *parts(rel.cell[on])), (sender[on], *parts(rel.sender[on]))
            w = ref._joined(ref._spots(*r, ref._at_r), ref._spots(*s, ref._at_s), ref._area(*r) + ref._area(*s))         # (nothing stands in between, or the segment does not count: 0)
            self.assertLessEqual(float((got[on] - 255 * w / w.amax(1, keepdim=True)).abs().max()), .51)
            self.assertGreater(float((got[on] == 0).double().mean()), .02)       # some cells look away from the sender
            sorted_ = make(ordered=True)
            for other in (make(), sorted_):
                a, b = torch.argsort(rel.ent["key"]), torch.argsort(other.ent["key"])
                self.assertTrue(torch.equal(rel.ent["key"][a], other.ent["key"][b]))
                self.assertLessEqual(float((got[a] - bytes_of(other)[b]).abs().max()), 1.)
            self.assertGreaterEqual(int(torch.div(sorted_.row, car.NB, rounding_mode="floor").diff().min()), 0)
            move(car, "ball", pose(1., (.1, 0., .9)), pose(1., (-.2, .1, 1.05), about_z(.4)))
            rel.update()
        with self.assertRaises(ValueError):
            make(segments=3)

    def test_what_moves_as_one_body_keeps_the_links_within_it(self):
        from tests.test_coflo_mesh_carrier import sheet
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = dict(bowl=pose(1., (-.6, -.5, .31), about_z(.2)), lid=pose(.21, (-.12, .03, 1.13), FLIP), ball=pose(.15, (.7, .62, .83)))
        bowl = sheet(10, 10, 1., 1., lambda x, y: .9 * ((x - .5) ** 2 + (y - .47) ** 2))     # its slopes see each other
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("bowl", "mesh", at["bowl"], .3, mesh=bowl), spec("lid", "rect", at["lid"], .3), spec("ball", "sphere", at["ball"], .2)], device="cuda")
        make = lambda: KernelLinkRelation(car, free=("lid",), occluder=True, double=True, **CFG)
        rel = make()
        step = lambda x, y, z, turn=0.: pose(1., (x, y, z), about_z(turn))
        within = []
        for names, motion in ((("bowl", "lid"), step(.13, .07, .05, .35)), (("ball",), step(-.75, -.6, -.21)),      # .. the ball into the bowl,
                              (("bowl", "lid"), step(-.2, .1, .25, -.6)), (("bowl", "lid", "ball"), step(.17, -.08, -.1, .3))):     # the bowl away from it, all three
            for name in names:
                move(car, name, at[name], motion @ at[name])
                at[name] = motion @ at[name]
            counts, fresh = rel.update(), make()
            body = torch.tensor([s.shape_id in names for s in car.specs], device=car.device)[car.patch_surface]
            r, s = body[fresh.leaf[0]], body[fresh.leaf[4]]
            self.assertEqual(counts["leaves_rebuilt"], int((r != s).sum()))                 # only links between the body and the others are made anew
            within.append((int((r & s).sum()), counts["leaves_reevaluated"]))
            oa, ob = torch.argsort(rel.ent["key"]), torch.argsort(fresh.ent["key"])
            self.assertTrue(torch.equal(rel.ent["key"][oa], fresh.ent["key"][ob]))
            kept, new = rel.ent["coef"][oa].double(), fresh.ent["coef"][ob].double()         # (a ray that grazes the bowl on its way from one place of it to another
            other = (kept - new).abs() > 2e-4 * new + 1e-9                              # may be stopped at one pose of the bowl and pass at another, by rounding)
            self.assertLess(int(other.sum()), 1e-3 * len(new))
            self.assertLess(float((kept - new).abs().sum() / new.sum()), 2e-5)
        own = lambda rel: int(((car.patch_surface[rel.leaf[0]] == 2) & (car.patch_surface[rel.leaf[4]] == 2)).sum())
        self.assertGreater(own(rel), 100)
        self.assertEqual([k for k, _ in within], [within[0][0], 0, within[0][0], within[3][0]])
        self.assertTrue(all(again > 0 for _, again in within[:3]))                          # the ball's shadow within the bowl comes and goes

    def test_the_tables_of_the_rest_frames_are_the_same_numbers_at_whatever_poses_they_are_made(self):
        from tests.test_coflo_mesh_carrier import cube as cube_mesh, uv_sphere
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = dict(tile=pose(.3, (0., 0., 1.2), FLIP), crate=pose(.2, (.55, .5, .2), about_z(.2)), ball=pose(.18, (.6, -.55, .5)),
                  post=pose(1., (.3, -.4, .9), about_z(.3)), block=pose(.2, (-.4, .1, .4), about_z(1.1)))
        room = [spec("tile", "rect", at["tile"], .3), spec("crate", "box", at["crate"], .3), spec("ball", "sphere", at["ball"], .25),
                spec("post", "mesh", at["post"], .3, mesh=uv_sphere(.25)), spec("block", "mesh", at["block"], .2, mesh=cube_mesh(1.), partition="grid")]
        still, moved = SurfaceCarrier(room, device="cuda"), SurfaceCarrier(room, device="cuda")
        for k, (name, m) in enumerate(at.items()):
            moved.set_pose(name, pose(1., (3. - k, .7 * k, -2.), about_z(.4 + k) @ np.array([[1., 0., 0.], [0., .6, -.8], [0., .8, .6]])) @ m)
        a, b = (Grids(car, 4, torch.float64) for car in (still, moved))
        self.assertGreater(len(a.curved), 0)
        for name in ("flat", "plane", "bent", "radius"):                                    # (bit for bit, in double precision)
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)

    def test_what_a_relation_is_made_with_does_not_depend_on_the_poses_it_is_made_at(self):
        car, cfg = carrier(), dict(free=("panel",), angles=True, **dict(CFG, eps=1., max_level=5, max_r=2))
        ball, tilt = pose(.3, (.5, .4, .9)), np.array([[1., 0., 0.], [0., .6, -.8], [0., .8, .6]])
        away = pose(1., (.1, -.2, .15), about_z(.7) @ tilt) @ ball
        move(car, "ball", ball, away)
        rel = KernelLinkRelation(car, **cfg)                                                # made while the sphere is turned ..
        move(car, "ball", away, ball)                                                       # .. which then stands along the axes: numbers near zero in its normals and tangents
        rel.update()
        ok, diff = same_entries(rel, KernelLinkRelation(car, **cfg))
        self.assertTrue(ok, diff)
        far = pose(1., (0., 0., 9.)) @ ball                                                 # farther than anything stood when the carrier was made: another margin, if it came from the poses
        move(car, "ball", ball, far)
        rel.update()
        fresh = KernelLinkRelation(car, **cfg)
        self.assertEqual(rel.margin, fresh.margin)
        ok, diff = same_entries(rel, fresh)
        self.assertTrue(ok, diff)

    def test_a_leaf_that_was_kept_while_its_body_moved_takes_the_numbers_of_the_present_pose_when_something_comes_near(self):
        from tests.test_coflo_mesh_carrier import cube as cube_mesh, sheet
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        bowl = sheet(10, 10, 1., 1., lambda x, y: .9 * ((x - .5) ** 2 + (y - .47) ** 2))     # its slopes see each other
        above, around = pose(.8, (-.1, .08, 4.)), pose(.8, (-.1, .08, .6))                  # a case, whose faces do not see each other: first far away, then around the bowl
        start = pose(1., (-.6, -.5, .31), about_z(.2))
        turned = pose(1., (.13, .07, .05), about_z(.35)) @ start
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("bowl", "mesh", start, .3, mesh=bowl), spec("case", "mesh", above, .5, mesh=cube_mesh(1.))], device="cuda")
        make = lambda: KernelLinkRelation(car, occluder=True, angles=True, **dict(CFG, vis_level=0))
        carried = lambda rel: int(((rel.codes[:rel.rows, 0].long() & CARRIED != 0) & (rel.codes[:rel.rows, 0] != -1)).sum())
        own = lambda rel: int(((car.patch_surface[rel.leaf[0]] == 2) & (car.patch_surface[rel.leaf[4]] == 2)).sum())
        rel = make()
        self.assertEqual(carried(rel), 0)
        move(car, "bowl", start, turned)
        rel.update()
        self.assertGreater(own(rel), 1000)
        self.assertEqual((carried(rel), rel.stats["leaves"]), (own(rel), rel.leaf.shape[1]))         # nothing but the bowl is near its links: all of them are kept
        self.assertFalse(same_entries(rel, make())[0])                                      # .. with the rounding of the pose before
        move(car, "case", above, around)                                                    # no triangle of it stands between the bowl's slopes, but its box holds them
        rel.update()
        self.assertEqual(carried(rel), 0)
        ok, diff = same_entries(rel, make())
        self.assertTrue(ok, diff)

    def test_a_blocker_removes_light_and_only_between_the_surfaces_it_separates(self):
        car = carrier()
        with_panel = KernelLinkRelation(car, free=("panel",), **CFG)
        without = KernelLinkRelation(car, **CFG)
        total = lambda r: torch.zeros(car.NP, dtype=torch.float64, device=car.device).index_add_(0, r.row // car.NB, r.coef.double())
        a, b = total(with_panel), total(without)
        self.assertTrue(bool((a <= b * (1 + 1e-6) + 1e-12).all()))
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
            rel = cls(car, free=("panel",), angles=True, ordered=False, **CFG)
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
        cfg = dict(free=("panel",), angles=True, **CFG)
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
        double = KernelLinkRelation(car, lobe_s=lobe, double=True, **cfg)
        self.assertTrue(same_entries(double, LinkRelation(car, lobe_s=lobe, **cfg))[1]["key"] == 0)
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
        rel = KernelLinkRelation(car, free=("panel",), angles=True, ordered=False, **CFG)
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
        rel = KernelLinkRelation(full, free=("panel",), angles=True, ordered=False, **CFG)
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

    def test_an_edit_of_the_light_alone_moves_the_shadow_it_throws(self):
        from types import SimpleNamespace
        from coflo.transport.link_coupling import scene_coupling
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        room = [spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                spec("cube", "box", CUBE, .3)]
        light = lambda x, z: [(spec("panel", "rect", pose(.3, (x, 0., z), FLIP), .6), (3., 2., 1.))]
        cfg = {k: v for k, v in CFG.items() if k != "keys"}
        car = SurfaceCarrier(room, device="cuda")
        adapter = SimpleNamespace(emitters=light(0., 1.9))
        C = scene_coupling(adapter, car, source=False, **cfg)
        total = [float(C.rel.coef.sum())]
        for x, z in ((.3, 1.), (-.4, 1.4), (0., 1.9)):          # halfway down it hides the ceiling from the floor
            adapter.emitters = light(x, z)
            report, = C.update(adapter.emitters)
            self.assertEqual((report["moved_surfaces"], report["leaves_rebuilt"]), (0, 0))      # no surface of the room moved
            self.assertGreater(report["leaves_reevaluated"], 0)
            self.assertGreater(report["entries_kept"], 0)
            self.assertTrue(same_entries(C.rel, scene_coupling(adapter, car, source=False, **cfg).rel)[0])
            total.append(float(C.rel.coef.sum()))
        self.assertLess(total[1], .99 * total[0])               # the light's back side takes its share of the way
        self.assertAlmostEqual(total[3] / total[0], 1., delta=1e-6)

    def test_a_relation_without_links_can_be_made_and_edited(self):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        away = pose(.3, (0., 0., -1.))                          # behind the floor, facing away from it
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("tile", "rect", pose(.3, (0., 0., -1.), FLIP), .3)], device="cuda")
        rel = KernelLinkRelation(car, angles=True, ordered=True, **CFG)
        self.assertEqual((len(rel.row), rel.stats["entries"]), (0, 0))
        above = pose(.3, (0., 0., 1.), FLIP)
        car.set_pose("tile", above)                             # now the two face each other ..
        rel.update()
        self.assertGreater(len(rel.row), 0)
        self.assertTrue(same_entries(rel, KernelLinkRelation(car, angles=True, ordered=True, **CFG))[0])
        car.set_pose("tile", pose(.3, (0., 0., -1.), FLIP))     # .. and no more
        rel.update()
        self.assertEqual(len(rel.row), 0)
        alone = SurfaceCarrier([spec("tile", "rect", away, .3)], device="cuda")                 # no pair of surfaces at all
        rel = KernelLinkRelation(alone, angles=True, ordered=True, **CFG)
        self.assertEqual(rel.update()["entries"], 0)
        alone.set_pose("tile", above)
        self.assertEqual(rel.update()["entries"], 0)

    def test_an_update_that_needs_more_room_than_there_is_makes_it(self):
        car = carrier()
        rel = KernelLinkRelation(car, free=("panel",), angles=True, ordered=False, **CFG)
        moved = pose(.3, (.1, -.3, .45), about_z(.6))
        for old, new in ((CUBE, moved), (moved, CUBE), (CUBE, moved)):
            rel.codes, rel.data = rel.codes[:rel.rows].clone(), rel.data[:rel.count].clone()     # not a row to spare,
            rel.queued = 10                                                                      # and a queue that holds no whole number of fours: what is in it was not all written
            before = rel.rows, rel.count
            move(car, "cube", old, new)
            counts = rel.update()
            self.assertEqual((counts["leaves"], counts["entries"]), (int((rel.codes[:rel.rows, 0] != -1).sum()), rel.count))
            fresh = KernelLinkRelation(car, free=("panel",), angles=True, ordered=False, **CFG)
            self.assertEqual((counts["leaves"], counts["entries"]), (fresh.stats["leaves"], fresh.stats["entries"]))
            self.assertGreater(rel.queued, 100)                                                  # (the leaves that are seen in part need more)
            ok, diff = same_entries(rel, fresh)
            self.assertTrue(ok, diff)
        self.assertGreater(rel.rows + rel.count, sum(before))                                   # more rows than before, in room that was made
        self.assertTrue(bool((rel.owner >= 0).all()) and bool((rel.codes[rel.owner.long(), 0] != -1).all()))      # every entry's leaf is there

    def test_a_moved_mesh_asks_the_segments_of_the_links_it_can_meet_and_the_update_equals_a_build_from_nothing(self):
        from tests.test_coflo_mesh_carrier import cube as cube_mesh, uv_sphere
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = dict(cube=pose(.29, (-.23, .04, .61), about_z(.3)), crate=pose(.2, (.55, .5, 1.3), about_z(.2)))
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("post", "mesh", pose(1., (.3, -.4, .9)), .3, mesh=uv_sphere(.3)), spec("cube", "mesh", at["cube"], .3, mesh=cube_mesh(1.)),
                              spec("crate", "box", at["crate"], .3)], device="cuda")
        step = lambda x, y, z, turn=0.: pose(1., (x, y, z), about_z(turn))

        def masks(rel):                                                 # of every leaf what its segments met
            code, live = rel.codes[:rel.rows].long(), rel.codes[:rel.rows, 0] != -1
            key = ((code[live, 0] & ~CARRIED) << 32) | (code[live, 1] & 0xffffffff)
            order = torch.argsort(key)
            return key[order], rel.seen[:rel.rows][live][order]

        for cfg in (CFG, dict(CFG, vis_level=0, r0=0)):                 # with leaves that are split for their visibility, and without
            make = lambda: KernelLinkRelation(car, occluder=True, angles=True, **cfg)
            rel, asked = make(), []
            rel.census = True
            for edit in (dict(cube=step(.4, -.1, .5, .7)), dict(crate=step(-.5, -.3, -.4)),                      # a mesh, a shape of closed form,
                         dict(cube=step(-.3, .35, -.2, -.4), crate=step(.2, -.1, .3, .5)), dict(cube=step(.1, .1, .3))):    # the two, each its own way
                for name, motion in edit.items():
                    move(car, name, at[name], motion @ at[name])
                    at[name] = motion @ at[name]
                counts, fresh = rel.update(), make()
                ok, diff = same_entries(rel, fresh)
                self.assertTrue(ok, diff)
                for ours, theirs in zip(masks(rel), masks(fresh)):
                    self.assertTrue(torch.equal(ours, theirs))
                asked.append((rel.told["looked"], counts["leaves_reevaluated"], rel.told["rays_now"] + rel.told["rays_before"], rel.told["rays_all"]))
            if not cfg["vis_level"]:
                looked, again, own, all_meshes = asked[0]
                self.assertGreater(looked, 1000)
                self.assertLess(again, looked)                          # links that the cube's box meets and the cube does not
                self.assertLess(all_meshes, own / 2)                    # few segments ask more than the mesh that moved: measured .32
                self.assertEqual(asked[1][0], 0)                        # (the box is met in closed form)

    def test_with_probe_a_build_and_an_update_follow_one_rule_and_trace_fewer_rays(self):
        from tests.test_coflo_mesh_carrier import cube as cube_mesh, uv_sphere
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = pose(.29, (-.23, .04, .61), about_z(.3))
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("post", "mesh", pose(1., (.3, -.4, .9)), .3, mesh=uv_sphere(.3)), spec("cube", "mesh", at, .3, mesh=cube_mesh(1.))], device="cuda")
        cfg = dict(CFG, vis_level=0, r0=0)
        make = lambda probe: KernelLinkRelation(car, occluder=True, angles=True, probe=probe, **cfg)
        full, some = make(0), make(4)
        full.census = some.census = True
        rays = lambda rel: sum(v for k, v in rel.told.items() if k.startswith("rays_"))
        flux = lambda rel: torch.zeros(car.NP ** 2, dtype=torch.float64, device=car.device).index_add_(
            0, (rel.row // car.NB).long() * car.NP + rel.col // car.NB, car.bin_projected[rel.row % car.NB].double() * rel.coef)
        for motion in (pose(1., (.4, -.1, .5), about_z(.7)), pose(1., (-.3, .35, -.2), about_z(-.4))):
            move(car, "cube", at, motion @ at)
            at = motion @ at
            full.update(), some.update()
            ok, diff = same_entries(some, make(4))
            self.assertTrue(ok, diff)
            self.assertTrue(same_entries(full, make(0))[0])
            self.assertLess(rays(some), .6 * rays(full))                                # measured .43, .37
            x, y = flux(some), flux(full)
            self.assertGreater(float((x - y).abs().max()), 0.)                          # another relation, not an exact one
            self.assertLess(float((x - y).norm() / y.norm()), .05)                      # measured .029, .014
            self.assertLess(abs(float(x.sum() / y.sum()) - 1), 5e-3)                    # measured 2.5e-3, 1.7e-4

    def test_within_keeps_the_leaves_of_a_moved_body_that_the_box_of_a_standing_mesh_holds(self):
        from tests.test_coflo_mesh_carrier import sheet
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = dict(bowl=pose(1., (-.6, -.5, .31), about_z(.2)), lid=pose(.21, (-.12, .03, 1.13), FLIP))
        bowl = sheet(10, 10, 1., 1., lambda x, y: .9 * ((x - .5) ** 2 + (y - .47) ** 2))     # its slopes see each other
        wall = sheet(6, 6, 3., 3., lambda x, y: 1.9 * (x / 3.) ** 8)                       # low over the floor, steep at one end: its box holds the bowl
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("bowl", "mesh", at["bowl"], .3, mesh=bowl), spec("lid", "rect", at["lid"], .3),
                              spec("wall", "mesh", pose(1., (-1.5, -1.5, .02)), .5, mesh=wall)], device="cuda")
        make = lambda within=False: KernelLinkRelation(car, free=("lid",), occluder=True, double=True, within=within, **dict(CFG, vis_level=0))
        by_boxes, by_rays = make(), make(True)
        own = lambda rel: int(((car.patch_surface[rel.leaf[0]] == 2) & (car.patch_surface[rel.leaf[4]] == 2)).sum())
        self.assertGreater(own(by_rays), 100)
        for motion in (pose(1., (.13, .07, .05), about_z(.35)), pose(1., (-.2, .1, .25), about_z(-.6))):
            for name in at:
                move(car, name, at[name], motion @ at[name])
                at[name] = motion @ at[name]
            again, kept, fresh = by_boxes.update()["leaves_reevaluated"], by_rays.update()["leaves_reevaluated"], make()
            self.assertGreater(again - kept, .9 * own(fresh))                           # the wall's box holds the bowl, and the bowl's segments meet what they met: measured 1.08
            self.assertTrue(same_entries(by_boxes, fresh)[1]["key"] == 0)
            oa, ob = torch.argsort(by_rays.ent["key"]), torch.argsort(fresh.ent["key"])
            self.assertTrue(torch.equal(by_rays.ent["key"][oa], fresh.ent["key"][ob]))
            old, new = by_rays.ent["coef"][oa].double(), fresh.ent["coef"][ob].double()
            self.assertLess(float((old - new).abs().sum() / new.sum()), 2e-5)           # (the numbers of the pose before: test_what_moves_as_one_body_..)

    def test_relations_of_one_carrier_share_the_meshes_for_the_rays_and_each_keeps_those_of_its_last_update(self):
        from tests.test_coflo_mesh_carrier import cube as cube_mesh, uv_sphere
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = dict(cube=pose(.29, (-.23, .04, .61), about_z(.3)), crate=pose(.2, (.55, .5, 1.3), about_z(.2)))
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("post", "mesh", pose(1., (.3, -.4, .9)), .3, mesh=uv_sphere(.3)), spec("cube", "mesh", at["cube"], .3, mesh=cube_mesh(1.)),
                              spec("crate", "box", at["crate"], .3)], device="cuda")
        make = lambda: KernelLinkRelation(car, occluder=True, angles=True, **CFG)

        def step(name, motion):
            move(car, name, at[name], motion @ at[name])
            at[name] = motion @ at[name]

        first = make()
        held = first.shapes._held
        step("crate", pose(1., (-.5, -.3, -.4)))                        # no mesh has moved: a relation made now asks the meshes as they are placed
        second = make()
        self.assertIs(second.shapes.meshes, first.shapes.meshes)
        self.assertEqual(second.shapes._held[0], held[0])
        first.update()
        self.assertTrue(same_entries(first, second)[0])
        step("cube", pose(1., (.4, -.1, .5), about_z(.7)))             # a mesh has moved: the relation that follows places them anew,
        second.update()
        self.assertNotEqual(second.shapes._held[0], held[0])
        self.assertTrue(first.shapes._held[0] == held[0] and first.shapes._held[1] is held[1])      # and the other one still has those of its last update
        first.update()
        self.assertEqual(first.shapes._held[0], second.shapes._held[0])
        ok, diff = same_entries(first, second)
        self.assertTrue(ok, diff)
        self.assertTrue(same_entries(first, make())[0])

    def test_a_round_whose_rays_have_lanes_for_the_asking_pairs_alone_gives_the_same_entries(self):
        import coflo.transport.links_kernels as kernels
        from tests.test_coflo_mesh_carrier import cube as cube_mesh, uv_sphere
        spec = lambda name, kind, m, size, **kw: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size, **kw)
        at = pose(.29, (-.23, .04, .61), about_z(.3))
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("post", "mesh", pose(1., (.3, -.4, .9)), .3, mesh=uv_sphere(.3)), spec("cube", "mesh", at, .3, mesh=cube_mesh(1.))], device="cuda")
        listed = kernels.LISTED

        def with_lists(pairs, do):                                      # rounds of so many pairs and more list those that ask
            kernels.LISTED = pairs
            return do()

        try:
            build = lambda: KernelLinkRelation(car, occluder=True, angles=True, **CFG)
            every, none = with_lists(1, build), with_lists(1 << 30, build)
            every.census = True
            ok, diff = same_entries(every, none)
            self.assertTrue(ok, diff)
            for motion in (pose(1., (.4, -.1, .5), about_z(.7)), pose(1., (-.3, .35, -.2), about_z(-.4))):
                move(car, "cube", at, motion @ at)
                at = motion @ at
                with_lists(1, every.update), with_lists(1 << 30, none.update)
                ok, diff = same_entries(every, none)
                self.assertTrue(ok, diff)
                told = every.told
                self.assertGreater(told["rays_0"], 1000)
                self.assertLess(told["asking_0"], told["pairs_0"])     # pairs without a ray stood between the others
                self.assertGreater(sum(told[f"asking_{r}"] for r in range(1, told["rounds"])), 0)      # and the later rounds are listed as well
        finally:
            kernels.LISTED = listed

    def test_a_generator_gathers_for_any_patches(self):
        car = carrier()
        rel = KernelLinkRelation(car, free=("panel",), angles=True, ordered=True, **CFG)
        g = torch.Generator(device="cuda").manual_seed(2)
        O = torch.rand((car.NP * car.NB, 3, 4), generator=g, device="cuda")
        whole = rel.gather_full(O, torch.arange(car.NP, device="cuda"))
        self.assertGreater(float(whole.abs().max()), 0.)
        some = torch.nonzero(torch.rand(car.NP, generator=g, device="cuda") < .4)[:, 0]
        for chunk in (1 << 20, 997):                            # and in pieces of the entries
            torch.testing.assert_close(rel.gather_full(O, some, chunk), whole[some], rtol=1e-5, atol=1e-6 * float(whole.max()))
            torch.testing.assert_close(rel.gather_full(O, some[3:9], chunk), whole[some[3:9]], rtol=1e-5, atol=1e-6 * float(whole.max()))

    def test_form_factors_are_the_shares_of_the_directions(self):
        from coflo.physical.mesh_scene import MeshSceneAdapter
        from coflo.transport.link_coupling import scene_coupling
        from coflo.transport.relations import form_factors
        from tests.test_coflo_first_hit_renderer import room
        # two parallel squares a side apart: 0.19982 (closed form)
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5)], device="cuda")
        coupling = LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, **CFG))
        F, open_share = coupling.form_factors()
        row, col, coef = (getattr(coupling.rel, k) for k in ("row", "col", "coef"))                     # .. entry by entry
        each = torch.zeros(car.NP ** 2, dtype=torch.float64, device=car.device).index_add_(0, row.long() // car.NB * car.NP + col.long() // car.NB, car.bin_projected[row.long() % car.NB].double() * coef.double() / math.pi)
        torch.testing.assert_close(F.double().view(-1), each, rtol=2e-5, atol=1e-7)
        floor = car.patch_surface == 0
        self.assertAlmostEqual(float(F[floor].sum(1).mean()), .19982, delta=1e-3)               # measured 4.8e-4 with these coarse links
        torch.testing.assert_close(open_share, 1 - F.sum(1))
        # a closed room with a ball: against traced rays, and as seen from either end
        adapter = MeshSceneAdapter(room((-.3, .2, .45)), .5, sizes=dict(ball=.3))
        car = SurfaceCarrier(adapter.specs, device="cuda")
        F, open_share = scene_coupling(adapter, car, source=False, eps=1., max_level=5, vis_level=1, r0=1, eps_r=4., max_r=1).form_factors()
        traced = sum(form_factors(adapter, car, 1 << 14, seed)[0].double() for seed in range(8)) / 8
        between = lambda F: torch.zeros((len(car.specs),) * 2, dtype=torch.float64, device="cuda").index_put_(
            (car.patch_surface[:, None].expand(car.NP, car.NP), car.patch_surface[None].expand(car.NP, car.NP)),
            car.patch_area[:, None] * F.double(), accumulate=True)
        flux, rays = between(F), between(traced)
        torch.testing.assert_close(flux, rays, rtol=0, atol=.01 * float(rays.max()))        # measured .008 with these links
        torch.testing.assert_close(flux, flux.T, rtol=0, atol=.01 * float(rays.max()))
        light = 1 - traced.sum(1)                               # the rest sees the light panel, which is no surface of the carrier
        self.assertLess(float((open_share - light).abs().mean()), .004)

    def test_links_between_uneven_patches_of_meshes_pass_on_the_light_that_there_is(self):
        """A brick and a ring stand close together in a closed room: patches of the ring go around it, so that the corners of their cells say nothing of the surface. Against rays."""
        from coflo.transport.link_coupling import scene_coupling
        from coflo.transport.links import plane_patches
        from coflo.transport.relations import form_factors
        from coflo.physical.mesh_scene import MeshSceneAdapter
        from tests.test_coflo_first_hit_renderer import block, room
        ring = mi.Mesh("ring", 4 * 48, 8 * 48, has_vertex_normals=False)
        a = np.arange(48) * 2 * np.pi / 48
        circle = lambda r, z: np.stack((r * np.cos(a) + .3, r * np.sin(a) - .2, np.full(48, z)), 1)
        x = np.concatenate((circle(.3, .05), circle(.3, .12), circle(.24, .12), circle(.24, .05)))
        near = lambda k, i: 48 * (k % 4) + i % 48
        faces = np.array([t for k in range(4) for i in range(48) for t in ((near(k, i), near(k, i + 1), near(k + 1, i + 1)), (near(k, i), near(k + 1, i + 1), near(k + 1, i)))])
        p = mi.traverse(ring)
        p["vertex_positions"], p["faces"] = mi.Float(x.reshape(-1).astype(np.float32)), mi.UInt32(faces.reshape(-1).astype(np.uint32))
        p.update()
        brick = block(mi.ScalarTransform4f.translate([.3, -.2, .25]) @ mi.ScalarTransform4f.scale([.08, .08, .1]))
        adapter = MeshSceneAdapter(room((-.4, .35, .5), ring=ring, brick=brick), .4)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        loose = torch.tensor([s.kind == "mesh" for s in car.specs], device="cuda")[car.patch_surface] & ~plane_patches(car)
        names = [s.shape_id for s in car.specs]
        self.assertTrue(bool(loose[car.patch_surface == names.index("ring")].any()))
        self.assertFalse(bool(loose[car.patch_surface == names.index("brick")].any()))             # its faces are parallelograms: patches of planes
        F = scene_coupling(adapter, car, source=False, eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1).form_factors()[0].double()
        rays = sum(form_factors(adapter, car, 1 << 13, seed)[0].double() for seed in range(4)) / 4
        area = car.patch_area.double()
        gain = lambda F: (F * area[:, None]).sum(0) / area                                          # of what a patch sends, how much arrives
        self.assertLess(float(gain(F).max()), 1.1)                                                  # measured 1.026 (the noise of the rays: 1.115)
        self.assertLess(float(F.sum(1).max()), 1.1)                                                 # 1.030
        between = lambda F: torch.zeros((len(names),) * 2, dtype=torch.float64, device="cuda").index_put_((car.patch_surface[:, None].expand(car.NP, car.NP), car.patch_surface[None].expand(car.NP, car.NP)), area[:, None] * F, accumulate=True)
        f, r = between(F), between(rays)
        self.assertLess(float((f - r).abs().max() / r.max()), .04)                                  # .033 with these coarse links
        ring = names.index("ring")
        self.assertLess(float((f - r)[ring].abs().sum() / r[ring].sum()), .08)                      # .062, nearly all of it what the ring sees of itself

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

        def between(car, rel):                                   # what each floor patch takes from the ceiling
            keep = (car.patch_surface[rel.row // car.NB] == 0) & (car.patch_surface[rel.col // car.NB] == 1)
            return torch.zeros(car.NP, dtype=torch.float64, device=car.device).index_add_(0, rel.row[keep] // car.NB, rel.coef[keep].double())

        closed = between(box, KernelLinkRelation(box, **CFG))
        tested = between(mesh, KernelLinkRelation(mesh, occluder=True, **CFG))
        open_ = between(mesh, KernelLinkRelation(mesh, **CFG))    # without it a mesh hides nothing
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
