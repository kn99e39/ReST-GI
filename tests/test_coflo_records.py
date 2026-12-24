"""Focused tests for the joint endpoint records of the free-space coupling (coflo.transport.records, WL142)."""

import unittest

import numpy as np
import torch

try:
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    HAVE_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    HAVE_CUDA = False

if HAVE_CUDA:
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.transport.coupling import couple, new_generator, source_state
    from coflo.transport.field import FunctionalField
    from coflo.transport.records import CouplingRecords, SourceRecords, compare, counter_uniform


def rect(c, a, b):
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    n = np.cross(a, b)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = a, b, n / np.linalg.norm(n), c
    return m


def room(centre):
    """Closed diffuse room [-1, 1]^2 x [0, 2] with a ceiling light and one sphere of radius 0.3."""
    walls = dict(floor=rect([0, 0, 0], [1, 0, 0], [0, 1, 0]), ceiling=rect([0, 0, 2], [0, 1, 0], [1, 0, 0]),
                 left=rect([-1, 0, 1], [0, 1, 0], [0, 0, 1]), right=rect([1, 0, 1], [0, 0, 1], [0, 1, 0]),
                 back=rect([0, 1, 1], [1, 0, 0], [0, 0, 1]), front=rect([0, -1, 1], [0, 0, 1], [1, 0, 0]))
    bsdf = dict(type="diffuse", reflectance=dict(type="rgb", value=[.6, .6, .6]))
    d = {"type": "scene"}
    for k, m in walls.items():
        d[k] = dict(type="rectangle", id=k, to_world=mi.ScalarTransform4f(m.tolist()), bsdf=bsdf)
    d["light"] = dict(type="rectangle", id="light", to_world=mi.ScalarTransform4f(rect([0, 0, 1.98], [0, .3, 0], [.3, 0, 0]).tolist()),
                      bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[0, 0, 0])),
                      emitter=dict(type="area", radiance=dict(type="rgb", value=[10.] * 3)))
    pose = np.diag([.3, .3, .3, 1.])
    pose[:3, 3] = centre
    d["ball"] = dict(type="sphere", id="ball", to_world=mi.ScalarTransform4f(pose.tolist()), bsdf=bsdf)
    d["sensor"] = dict(type="perspective", fov=60, to_world=mi.ScalarTransform4f.look_at(origin=[0, -.9, 1], target=[0, 0, 1], up=[0, 0, 1]),
                       film=dict(type="hdrfilm", width=16, height=16, rfilter=dict(type="box")))
    adapter = MeshSceneAdapter(mi.load_dict(d), 1.0, sizes=dict(ball=0.3))
    return adapter, SurfaceCarrier(adapter.specs, device="cuda")


REST, MOVED = (-0.3, 0.2, 0.5), (0.35, -0.25, 0.9)


@unittest.skipUnless(HAVE_CUDA, "CUDA and Mitsuba are required")
class CounterStream(unittest.TestCase):
    def test_any_subset_draws_the_same_values(self):
        index = torch.arange(200_000, device="cuda")
        u = counter_uniform(index, 2, 11)
        pick = torch.tensor([5, 199_999, 77, 5], device="cuda")
        self.assertTrue(torch.equal(counter_uniform(pick, 2, 11), u[pick]))
        self.assertGreaterEqual(float(u.min()), 0.0)
        self.assertLess(float(u.max()), 1.0)
        self.assertAlmostEqual(float(u.mean()), 0.5, delta=0.005)
        self.assertAlmostEqual(float(u.var()), 1 / 12, delta=0.002)
        other = counter_uniform(index, 3, 11)
        self.assertLess(abs(float(((u - .5) * (other - .5)).mean())), 0.002)       # streams are uncorrelated
        self.assertFalse(torch.equal(counter_uniform(index, 2, 12), u))


@unittest.skipUnless(HAVE_CUDA, "CUDA and Mitsuba are required")
class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rest, cls.moved = room(REST), room(MOVED)

    def test_carrier_addresses_do_not_depend_on_the_pose(self):
        self.assertEqual(self.rest[1].identity, self.moved[1].identity)
        self.assertEqual(self.rest[1].NP, self.moved[1].NP)

    def test_source_records_reproduce_the_source_state(self):
        adapter, car = self.rest
        src = SourceRecords(car, 1 << 16, 3, 5)
        src.build(adapter)
        a = src.apply(FunctionalField(car, 7, 7, dtype=torch.float64))
        b = source_state(adapter, car, FunctionalField(car, 7, 7, dtype=torch.float64), 1 << 16, 3, 5)
        self.assertGreater(float(b.values.sum()), 0)
        self.assertLess(float((a.values - b.values).abs().sum() / b.values.abs().sum()), 1e-5)

    def _outgoing(self, car, seed=3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        f = FunctionalField(car, 5, 11, dtype=torch.float64)
        n = 200_000
        patch = torch.randint(0, car.NP, (n,), generator=g, device="cuda")
        bins = torch.randint(0, car.NB, (n,), generator=g, device="cuda")
        q = torch.rand((n, 4), generator=g, dtype=torch.float64, device="cuda")
        flux = (0.2 + patch.double() / car.NP)[:, None].expand(n, 3) / n
        f.add(patch, bins, q, flux)
        return f

    def test_records_estimate_the_canonical_coupling(self):
        adapter, car = self.rest
        out = self._outgoing(car)
        cpl = CouplingRecords(car, 256, 9)
        cpl.build(adapter)
        a = cpl.apply(out, FunctionalField(car, 7, 7, dtype=torch.float64))
        b = FunctionalField(car, 7, 7, dtype=torch.float64)
        gen = new_generator(4)
        for _ in range(4):
            couple(adapter, car, out, b, 1 << 20, gen)
        b.values /= 4
        per = lambda f: f.values.view(car.NP, -1).sum(1)
        pa, pb = per(a), per(b)
        self.assertAlmostEqual(float(pa.sum() / pb.sum()), 1.0, delta=0.01)
        for i in range(len(car.specs)):                                           # incident flux per surface
            sel = car.patch_surface == i
            self.assertAlmostEqual(float(pa[sel].sum() / pb[sel].sum()), 1.0, delta=0.03)
        self.assertLess(float((pa - pb).abs().sum() / pb.sum()), 0.05)

    def test_selective_update_equals_the_full_rebuild_and_returns(self):
        (a0, c0), (a1, c1) = self.rest, self.moved
        for make in (lambda: CouplingRecords(c0, 64, 2), lambda: SourceRecords(c0, 1 << 17, 2, 2)):
            rec = make()
            rec.build(a0)
            rest = rec.snapshot()
            stats = rec.update(a1, c1)
            self.assertEqual(stats["moved"], ["ball"])
            self.assertGreater(stats["traced"], 0)
            self.assertLess(stats["traced"], rec.count)                           # some records are kept
            self.assertGreater(stats["changed"], 0)
            kept = (rec.version == rest["revision"])
            selective = rec.snapshot()
            full = make()
            full.build(a1, c1)
            cmp = compare(selective, full.snapshot(), c1)
            self.assertEqual(cmp["different"], 0)
            self.assertEqual(cmp["identical"] + cmp["same_point"], rec.count)
            self.assertGreater(int(kept.sum()), 0)
            back = rec.update(a0, c0)                                             # the edit is undone
            self.assertGreater(back["traced"], 0)
            cmp = compare(rec.snapshot(), rest, c0)
            self.assertEqual(cmp["different"], 0)

    def test_stored_sender_rays_follow_a_rigid_edit(self):
        (a0, c0), (a1, c1) = self.rest, self.moved
        rec, ref = CouplingRecords(c0, 64, 2, rays="stored"), CouplingRecords(c0, 64, 2)
        rec.build(a0)
        self.assertEqual(rec.nbytes(), ref.nbytes() + 24 * rec.count)
        index = torch.arange(rec.count, device="cuda")
        for car in (c0, c1):                                                      # the stored ray is the evaluated ray at any pose
            (p, w), (pe, we) = rec._rays(car, index), ref._rays(car, index)
            self.assertLess(float((p - pe).abs().max()), 1e-6)
            self.assertLess(float((w - we).abs().max()), 1e-6)
        rest = rec.snapshot()
        stats = rec.update(a1, c1)
        self.assertGreater(stats["traced"], 0)
        self.assertLess(stats["traced"], rec.count)
        selective = rec.snapshot()
        rec.build(a1, c1)                                                         # every record again, with the stored rays
        self.assertEqual(compare(selective, rec.snapshot(), c1)["identical"], rec.count)
        ref.build(a1, c1)                                                         # the same records with evaluated rays
        cmp = compare(selective, ref.snapshot(), c1)
        self.assertLess(cmp["different"], 1e-3 * rec.count)
        rec.restore(selective)
        rec.update(a0, c0)                                                        # the edit is undone
        self.assertEqual(compare(rec.snapshot(), rest, c0)["identical"], rec.count)

    def test_no_edit_traces_nothing(self):
        adapter, car = self.rest
        rec = CouplingRecords(car, 16, 1)
        rec.build(adapter)
        before = rec.snapshot()
        stats = rec.update(adapter, car)
        self.assertEqual(stats["traced"], 0)
        self.assertTrue(torch.equal(before["patch"], rec.patch.cpu()))

    def test_restore_goes_back_to_a_snapshot(self):
        (a0, c0), (a1, c1) = self.rest, self.moved
        rec = CouplingRecords(c0, 16, 1)
        rec.build(a0)
        rest = rec.snapshot()
        rec.update(a1, c1)
        rec.restore(rest)
        self.assertTrue(torch.equal(rest["patch"], rec.patch.cpu()))
        self.assertEqual(rec.update(a0, c0)["traced"], 0)


if __name__ == "__main__":
    unittest.main()
