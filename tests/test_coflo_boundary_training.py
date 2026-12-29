"""Global-generator records of a scene whose glass object's boundary is trained on its incident state."""

import os
import tempfile
import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import mitsuba as mi
    from coflo.geometry.mesh_domain import isolated_scene
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.optical_scene import OpticalSceneAdapter
    from coflo.physical.response_sampling import point_response
    from coflo.training import global_training as GT
    from coflo.training.targets import probe_states
    from coflo.transport.field import FunctionalField
    from coflo.transport.generator import GlobalGenerator
    from coflo.transport.operator import AngularCompiler, SpatialWeights, apply_response
    from tests.test_coflo_mesh_domain import ball

ALBEDO = .6


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba required")
class TestBoundaryTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        V, F, _ = ball(48, 25)
        path = os.path.join(tempfile.mkdtemp(), "ball_144t.ply")
        isolated_scene(V, F).shapes()[0].write_ply(path)
        T = mi.ScalarTransform4f
        grey = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [ALBEDO] * 3}}
        scene = mi.load_dict({"type": "scene", "sensor": {"type": "perspective"},
            **{f"wall{k}": {"type": "rectangle", "to_world": T.rotate(axis, angle).translate([0, 0, -1]), "bsdf": grey}
               for k, (axis, angle) in enumerate([([1, 0, 0], 0), ([1, 0, 0], 90), ([1, 0, 0], 180), ([1, 0, 0], 270),
                                                  ([0, 1, 0], 90), ([0, 1, 0], 270)])},
            "lamp": {"type": "rectangle", "to_world": T.translate([0, 0, .99]).rotate([1, 0, 0], 180).scale(.4),
                     "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.] * 3}}, "bsdf": grey},
            "b": {"type": "ply", "filename": path, "face_normals": True, "bsdf": {"type": "roughdielectric", "alpha": .3, "int_ior": 1.5, "ext_ior": 1.}}})
        cls.a = OpticalSceneAdapter(scene, .7, dielectrics=dict(b=dict(ior=1.5, alpha=.3)))
        cls.car = SurfaceCarrier(cls.a.specs, device="cuda")
        glass = next(i for i, s in enumerate(cls.a.specs) if s.shape_id == "b")
        cls.on_glass = cls.car.patch_surface == glass
        group = torch.where(cls.on_glass, -1, 0)
        cls.group_scale = staticmethod(lambda patch, q: (group[patch], torch.ones(len(patch), 3, dtype=torch.float64, device="cuda")))
        wall = int(torch.nonzero(~cls.on_glass)[0, 0])
        r = point_response(cls.a, cls.car, wall, [.5] * 4, [1.] * 3, seed=3)
        cls.ops = {0: AngularCompiler(cls.car.nz, cls.car.nphi, 7, 11).compile([r], 256, seed=5)}
        cls.border = torch.nonzero(cls.on_glass)[:, 0]

    def test_incident_target_is_the_state_behind_the_outgoing_target(self):
        """S applied to e_3 + ... + e_(D-2) gives b_3 + ... + b_(D-2) on the walls."""
        car = self.car
        f = probe_states(self.a, car, {"Yg": FunctionalField(car, 5, 11), "Eg": FunctionalField(car, 7, 7)}, 6, 1 << 20, 4, 11)
        out = apply_response(f["Eg"], self.ops, SpatialWeights(car, 7, 5, self.group_scale, per_node=32, seed=2))
        per_patch = lambda x: x.values.view(car.NP, -1, 3).sum(1)[~self.on_glass]
        got, want = per_patch(out), per_patch(f["Yg"])
        self.assertLess(float((got.sum(0) / want.sum(0) - 1).abs().max()), .01)
        self.assertLess(float((got - want).norm() / want.norm()), .05)

    def test_incident_target_wanted_on_the_glass_alone(self):
        """The packets of the other surfaces are left out of the state, and their light still counts in the mean patch behind the floor."""
        car, glass = self.car, torch.unique(self.car.patch_surface[self.border])
        whole, part = (probe_states(self.a, car, {"Eg": FunctionalField(car, 7, 7)}, 6, 1 << 18, 2, 5, population=1 << 18, only=only)["Eg"]
                       for only in (None, {"Eg": glass}))
        rows = lambda f: f.values.view(car.NP, -1, 3)
        torch.testing.assert_close(rows(part)[self.border], rows(whole)[self.border], rtol=1e-4, atol=1e-9)
        self.assertEqual(float(rows(part)[~self.on_glass].abs().max()), 0.)
        there = rows(whole)[~self.on_glass].double().sum((0, 1))
        torch.testing.assert_close(part.elsewhere, there, rtol=2e-3, atol=0.)            # packets on the very edge of a surface have no patch

    def test_stored_target_keeps_the_flux_of_small_deposits(self):
        """A saved and reloaded record holds the traced target although single deposits are far below float16's range."""
        car, scale = self.car, 1e-6
        d = GT.build_record(self.a, car, self.group_scale, self.ops, 6, ([0., 0., 0.], 1.), launches=1, count=1 << 18, seed=7,
                            relation_rays=256, boundary=self.border, floor=.5)
        path = os.path.join(tempfile.mkdtemp(), "record.pt")
        torch.save(d, path)
        rec = GT.FileRecords([path]).load(0, 0)
        want = probe_states(self.a, car, {"Yg": FunctionalField(car, 5, 11)}, 6, 1 << 18, 1, 7 + 4)["Yg"].values.view(car.NP, car.NB, -1, 3)
        rows = torch.arange(car.NP, device="cuda")
        self.assertLess(float((rec.rows(rows).sum() / want.sum() - 1).abs()), 1e-3)
        self.assertLess(float((rec.rows(rows) - want).norm() / want.norm()), 1e-3)
        stored, unit = GT._stored(want * scale, (want * scale).mean())
        self.assertLess(float(((stored.float() * unit).sum() / (want.sum() * scale) - 1).abs()), 1e-3)

    def test_record_saved_without_its_floor(self):
        """Records from before the choice of normaliser hold the normaliser of Eq. 20 but not its floor: it is recovered on loading."""
        d = GT.build_record(self.a, self.car, self.group_scale, self.ops, 6, ([0., 0., 0.], 1.), launches=1, count=1 << 18, seed=7,
                            relation_rays=256, boundary=self.border, floor=.5)
        new = GT.Record(d)
        old = GT.Record({k: {a: b for a, b in v.items() if a != "base"} if k == "boundary" else v for k, v in d.items() if k != "base"})
        torch.testing.assert_close(old.base, new.base, rtol=1e-5, atol=0.)
        torch.testing.assert_close(old.boundary["base"], new.boundary["base"], rtol=1e-3, atol=0.)

    def test_training_lowers_both_parts_of_the_loss(self):
        car = self.car
        records = GT.OnlineRecords(lambda i: (self.a, car, self.group_scale), 1, self.ops, 6, ([0., 0., 0.], 1.), launches=2,
                                   packets=1 << 20, seed=40, relation_rays=512, boundary=lambda c: self.border, floor=.5)
        torch.manual_seed(1)
        model, check = GlobalGenerator().cuda(), records.load(0, 90)
        GT.initialise_scale(model, check, self.ops)
        before = GT.evaluate(model, check, self.ops)
        self.assertLess(abs(np.mean(before["flux_ratio"]) - 1), .2)
        GT.train(model, records, self.ops, steps=150, seed=2, chunk=24, steps_per_record=50, warmup=20)
        after = GT.evaluate(model, check, self.ops)
        self.assertLess(after["rel_l2"], before["rel_l2"])
        self.assertLess(after["boundary"]["rel_l2"], before["boundary"]["rel_l2"])
        self.assertLess(abs(np.mean(after["boundary"]["flux_ratio"]) - 1), .2)


if __name__ == "__main__":
    unittest.main()
