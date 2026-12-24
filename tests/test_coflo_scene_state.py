"""Focused tests for the camera-independent scene state (WL139 Phase D): ownership, reuse by several cameras,
identity after edits, and generator arms on the same source and coupling seeds."""

import math
import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import ALBEDO, HAVE_CUDA

if HAVE_CUDA:
    from tests.test_coflo_transport_b1 import Box
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.transport.generator import GlobalGenerator, PatchGeometry
    from coflo.transport.operator import AngularCompiler, SpatialWeights
    from coflo.transport.relations import form_factors
    from coflo.transport.readout import assembled
    from coflo.transport.scene_state import SceneState, carrier_hash, module_hash, tensor_hash


def lambert(wi):
    n = len(wi)
    u = torch.rand(n, 2, dtype=torch.float64, device="cuda")
    r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    wo = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1)
    return wo, torch.full((n, 3), ALBEDO, dtype=torch.float64, device="cuda"), torch.ones(n, dtype=torch.bool, device="cuda")


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestSceneState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")

        def group_scale(patch, q):
            return torch.zeros(len(patch), dtype=torch.long, device="cuda"), torch.ones(len(patch), 3, dtype=torch.float64,
                                                                                         device="cuda")
        cls.ops = {0: AngularCompiler(4, 16, 7, 11).compile([lambert], 512, seed=1)}
        cls.spatial = SpatialWeights(cls.car, 7, 5, group_scale, per_node=16, seed=2)
        F, op = form_factors(cls.box, cls.car, 1024, 3)
        cls.geo = PatchGeometry(cls.car, F, op, torch.rand(cls.car.NP, 16, device="cuda"), ([0., 0., 0.], 1.))
        torch.manual_seed(0)
        cls.gen = GlobalGenerator(token=32, K=4, RHO=6, R_out=4).cuda()
        cls.gen.scale_ready.fill_(True)
        cls.config = dict(scene="box", light=[0, 0, 0])
        cls.params = dict(operators=tensor_hash(cls.ops), generator=module_hash(cls.gen))
        cls.state = SceneState.build(cls.box, cls.car, cls.ops, cls.spatial, launches=1, packets=1 << 18, seed=5,
                                     configuration=cls.config, parameters=cls.params, generator=cls.gen, geometry=cls.geo,
                                     arms={"same": cls.gen})

    def test_state_holds_named_outgoing_states_on_the_host(self):
        s = self.state
        self.assertEqual(sorted(s.fields), ["explicit", "learned", "learned_same", "single"])
        for v in s.fields.values():
            self.assertEqual(v.device.type, "cpu")
        self.assertEqual(s.nbytes(), sum(v.numel() * v.element_size() for v in s.fields.values()))
        self.assertGreater(float(s.field("single").total().sum()), 0.)

    def test_arm_with_the_same_generator_reproduces_the_learned_state(self):
        a, b = self.state.fields["learned"], self.state.fields["learned_same"]
        self.assertLess(float((a - b).abs().max() / a.abs().max().clamp_min(1e-30)), 1e-6)

    def test_two_cameras_read_one_state_without_rebuilding(self):
        s = self.state
        built = sum(e["event"] == "built" for e in s.events)
        reads = []
        for seed in (11, 12):
            cam = TransportCamera(self.box, self.car, 2, seed)
            _, samples = cam.trace()
            reads.append(s.read(cam, samples, ["single"])["single"])
            # the canonical readout is the assembled reconstruction of the kept moments (coflo.transport.readout)
            direct = cam.read(samples, assembled(s.field("single")))
            self.assertEqual(float((reads[-1] - direct).abs().max()), 0.)
            lumped = s.read(cam, samples, ["single"], readout="lumped")["single"]
            self.assertEqual(float((lumped - cam.read(samples, s.field("single"))).abs().max()), 0.)
            # a read does not change the kept moments
            self.assertEqual(float((s.read(cam, samples, ["single"])["single"] - reads[-1]).abs().max()), 0.)
        self.assertEqual(sum(e["event"] == "built" for e in s.events), built)
        self.assertGreater(float(reads[0].sum()), 0.)
        rel = float((reads[0].sum() - reads[1].sum()).abs() / reads[0].sum())
        self.assertLess(rel, 0.05)                 # two camera sample sets of the same state

    def test_first_hit_image_is_the_camera_part_plus_the_states_read_at_the_first_hit(self):
        s = self.state
        names = ["single", "explicit", "learned"]
        camera = lambda: TransportCamera(self.box, self.car, 6, 21, batch=4)        # two kernel passes
        close = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-30)) < 1e-9
        out = s.image(camera())
        cam = camera()
        base, samples = cam.trace_first()
        H = sum(s.read(cam, samples, names).values())
        self.assertGreater(float(H.sum()), 0.)
        self.assertTrue(close(out["H"], H))
        self.assertTrue(close(out["image"], base["EMIT"] + base["L1"] + H))
        self.assertTrue(close(out["L1"], base["L1"]))
        # render() reads the same records as they come and keeps none; the first hit is its default readout
        one = camera().render({k: assembled(s.field(k)) for k in names})
        self.assertEqual(sorted(one), ["EMIT", "H_explicit", "H_learned", "H_single", "L1", "medium_first", "open"])
        self.assertTrue(close(sum(one[f"H_{k}"] for k in names), H))
        self.assertTrue(close(one["L1"], base["L1"]))
        # the second-hit readout stays available, and it owns the order n = 2 on the camera side
        two = camera().render({"single": assembled(s.field("single"))}, readout="second")
        self.assertEqual(sorted(two), ["EMIT", "H_single", "L1", "L2", "medium_first"])
        self.assertGreater(float(two["L2"].sum()), 0.)
        with self.assertRaises(ValueError):
            camera().render(readout="third")
        with self.assertRaises(ValueError):
            s.image(camera(), names=["absent"])

    def test_identity_detects_edits(self):
        s = self.state
        self.assertTrue(s.matches(self.config, self.params, self.car))
        self.assertFalse(s.matches(dict(self.config, light=[0, 0, .1]), self.params, self.car))
        self.assertFalse(s.matches(self.config, dict(self.params, generator="other"), self.car))
        moved = [SurfaceSpec(sp.shape_id, sp.kind, tuple(map(tuple, np.asarray(sp.to_world) + np.eye(4) * 0)), sp.patch_size)
                 for sp in self.box.specs]
        m = np.asarray(moved[0].to_world, float).copy()
        m[2, 3] += 0.1
        moved[0] = SurfaceSpec(moved[0].shape_id, moved[0].kind, tuple(map(tuple, m)), moved[0].patch_size)
        self.assertEqual(carrier_hash(SurfaceCarrier(moved, device="cuda")) == s.geometry, False)
        self.assertEqual(carrier_hash(SurfaceCarrier(self.box.specs, device="cuda")), s.geometry)

    def test_release_drops_host_copies(self):
        s = SceneState(self.config, self.params, self.car)
        s.add("single", self.state.field("single"))
        self.assertGreater(s.nbytes(), 0)
        s.release()
        self.assertEqual(s.nbytes(), 0)
        self.assertEqual(s.events[-1]["event"], "released")


if __name__ == "__main__":
    unittest.main()
