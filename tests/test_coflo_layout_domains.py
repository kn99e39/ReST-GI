"""State layouts with domain operators: a box of diffuse walls with a glass ball and a scattering ball. The boundary patches of
the balls stay on the reference lattices, the walls may use fewer nodes."""

import os
import tempfile
import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import mitsuba as mi
    from coflo.geometry.convex import Rigid
    from coflo.geometry.mesh_domain import isolated_scene
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.materials.dielectric import PhysK
    from coflo.physical.interop import release_device_memory
    from coflo.physical.optical_scene import OpticalSceneAdapter
    from coflo.physical.response_sampling import lobe_half_angles, point_response
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training import global_training as GT
    from coflo.training.medium_training import train_node_kernel
    from coflo.transport.compose import coflo_response, explicit_orders
    from coflo.transport.domain import DielectricOperator
    from coflo.transport.field import FunctionalField
    from coflo.transport.generator import GlobalGenerator
    from coflo.transport.layout import StateLayout
    from coflo.transport.medium import medium_operator
    from coflo.transport.operator import AngularCompiler, LayoutSpatial, SpatialWeights
    from tests.test_coflo_mesh_domain import ball

SIGMA, FRAME = (30., 20., 12.), ([0., 0., 0.], 1.)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba required")
class TestLayoutDomains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        V, F, _ = ball(48, 25)
        folder = tempfile.mkdtemp()
        for name, x in (("glass", -.45), ("wax", .45)):
            isolated_scene(V * .8 + np.array([x, 0., -.2]), F).shapes()[0].write_ply(os.path.join(folder, name + ".ply"))
        T = mi.ScalarTransform4f
        grey = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [.6] * 3}}
        solid = lambda name, bsdf: {"type": "ply", "filename": os.path.join(folder, name + ".ply"), "face_normals": True, "bsdf": bsdf}
        scene = mi.load_dict({"type": "scene", "sensor": {"type": "perspective", "fov": 70, "film": {"type": "hdrfilm", "width": 48, "height": 48},
                                                              "to_world": T.look_at([0, -.9, .1], [0, 0, -.2], [0, 0, 1])},
            **{f"wall{k}": {"type": "rectangle", "to_world": T.rotate(axis, angle).translate([0, 0, -1]), "bsdf": grey}
               for k, (axis, angle) in enumerate([([1, 0, 0], 0), ([1, 0, 0], 90), ([1, 0, 0], 180), ([1, 0, 0], 270),
                                                  ([0, 1, 0], 90), ([0, 1, 0], 270)])},
            "lamp": {"type": "rectangle", "to_world": T.translate([0, 0, .99]).rotate([1, 0, 0], 180).scale(.4),
                     "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.] * 3}}, "bsdf": grey},
            "glass": solid("glass", {"type": "roughdielectric", "alpha": .3, "int_ior": 1.5, "ext_ior": 1.}),
            "wax": solid("wax", {"type": "null"})})
        cls.a = a = OpticalSceneAdapter(scene, .7, media=dict(wax=dict(sigma=SIGMA, albedo=(.95, .8, .6))),
                                        dielectrics=dict(glass=dict(ior=1.5, alpha=.3)))
        cls.car = car = SurfaceCarrier(a.specs, device="cuda")
        spec = lambda name: next(i for i, s in enumerate(a.specs) if s.shape_id == name)
        kernel = train_node_kernel(a, car, spec("wax"), walks=1 << 21, seed=1)
        dom = a.domain("glass")
        cls.doms = [medium_operator(car, spec("wax"), kernel, np.eye(4), list(SIGMA)),
                    DielectricOperator(car, spec("glass"), dom, Rigid(device="cuda"), PhysK(dom), max_internal_hits=32)]
        on = (car.patch_surface == spec("wax")) | (car.patch_surface == spec("glass"))
        cls.border, cls.walls = torch.nonzero(on)[:, 0], torch.nonzero(~on)[:, 0]
        group = torch.where(on, -1, 0)
        cls.group_scale = staticmethod(lambda patch, q: (group[patch], torch.ones(len(patch), 3, dtype=torch.float64, device="cuda")))
        r = point_response(a, car, int(cls.walls[0]), [.5] * 4, [1.] * 3, seed=3)
        op = lambda i, o, n: AngularCompiler(car.nz, car.nphi, i, o).compile([r], n, seed=5)
        cls.ops = {0: op(7, 11, 1024), (0, 2, 2): op(2, 2, 1 << 14)}
        layout = lambda fixed: StateLayout.from_groups(car, [(0, cls.walls)], {0: (2, 2)}, patch_size=.7, fixed=fixed)
        cls.full, cls.small, cls.wrong = layout(torch.arange(car.NP, device="cuda")), layout(cls.border), layout(None)

    def spatial(self, layout=None, seed=2):
        if layout is None:
            return SpatialWeights(self.car, 7, 5, self.group_scale, per_node=64, seed=seed)
        return LayoutSpatial(layout, self.group_scale, per_node=64, seed=seed)

    def states(self, layout, seed=100):
        """Flux per patch [P, 3] of q, b_2 and b_3."""
        out = {}

        def flux(f):
            v = torch.zeros(self.car.NP, 3, dtype=torch.float64, device="cuda")
            for p in f.parts:
                v[p.patches if p.patches is not None else slice(None)] = p.values.view(p.count, -1, 3).double().sum(1)
            return v

        kept = []

        def emit(name, f):
            out[name] = flux(f)
            if name == "single":
                kept.append(f)

        kw = dict(launches=2, packets=1 << 20, seed=seed, medium=self.doms, layout=layout)
        coflo_response(self.a, self.car, self.ops, self.spatial(layout), emit, **kw)
        for k, f in explicit_orders(self.a, self.car, self.ops, self.spatial(layout), kept.pop(), 2, 3, **kw):
            out["b3"] = flux(f)
        release_device_memory()
        return out

    def test_reference_lattices_everywhere_equal_the_dense_states(self):
        """Equal up to rounding: it moves a few of the sampled steps, so the patches differ by noise that averages out over
        seeds (experiments/coflo144/layout_bias.py). The scale is the distance to another seed. Builds with one seed came to
        0.33 (b_2) and 0.63 (b_3) of it at most; the total flux of such builds differs by about 1e-4."""
        dense, full, other = self.states(None), self.states(self.full), self.states(None, seed=900)
        far = lambda x, name: float((dense[name] - x[name]).norm() / dense[name].norm())
        self.assertLess(far(full, "q"), 1e-6, "q")
        for name, part in (("single", .5), ("b3", .8)):
            self.assertLess(far(full, name), part * far(other, name), name)
            self.assertLess(abs(float(full[name].sum() / dense[name].sum()) - 1), 5e-4, f"{name}, total flux")

    def test_fewer_nodes_on_the_walls_keep_the_flux(self):
        dense, small, other = self.states(None), self.states(self.small), self.states(None, seed=900)
        i, o = self.small.nbytes()
        self.assertLess(o, .7 * self.full.nbytes()[1])
        for name in dense:
            for patches in (self.walls, self.border):
                a, b, c = (x[name][patches] for x in (dense, small, other))
                self.assertLess(float((b.sum(0) / a.sum(0) - 1).abs().max()), .01, name)
                # per patch: no further from the dense states than another seed is, plus 1 %
                self.assertLess(float((a - b).norm() / a.norm()), 1.5 * float((a - c).norm() / a.norm()) + .01, name)

    def test_first_hit_camera_passes_the_glass_of_a_scene_with_domain_lists(self):
        """The adapter names its dielectrics in a list: the camera path goes on through them and is read behind."""
        glass, wax = (next(i for i, s in enumerate(self.a.specs) if s.shape_id == n) for n in ("glass", "wax"))
        cam = TransportCamera(self.a, self.car, 16, seed=4)
        base, samples = cam.trace_first()
        first = torch.as_tensor(np.array(self.a.shape_index(self.a.scene.ray_intersect(self.a.rays(1, 1)[0]))).astype(np.int64))
        self.assertGreater(int((first == glass).sum()), 50)
        self.assertFalse(bool((samples["surface"] == glass).any()))
        self.assertGreater(int((samples["surface"] == wax).sum()), 50)
        self.assertGreater(len(samples["pixel"]), .8 * cam.pixels * cam.spp)
        self.assertTrue(all(bool(torch.isfinite(v).all()) for v in base.values()))
        lobes = lobe_half_angles(self.a, self.car)
        self.assertTrue(bool(torch.isinf(lobes[[glass, wax]]).all()))
        self.assertTrue(bool(torch.isfinite(lobes[self.car.patch_surface[self.walls]]).all()))

    def test_layout_that_changes_a_boundary_is_refused(self):
        with self.assertRaises(ValueError):
            coflo_response(self.a, self.car, self.ops, self.spatial(self.wrong), lambda *x: None, launches=1, packets=1 << 10, seed=1,
                           medium=self.doms, layout=self.wrong)

    def fluxes_agree(self, model, record, want):
        """bin_fluxes gives the sums that evaluate reports, for the surfaces and for the boundaries."""
        x, y = GT.bin_fluxes(model, record, self.ops)
        border = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        border[self.border] = True
        for i, e in ((~border, want), (border, want["boundary"])):
            torch.testing.assert_close(x[i].sum((0, 1)) / y[i].sum((0, 1)), torch.tensor(e["flux_ratio"], dtype=x.dtype, device=x.device), rtol=1e-5, atol=0.)
            self.assertAlmostEqual(float((x[i] - y[i]).norm() / y[i].norm()) / e["bin_l2"], 1., 5)

    def test_records(self):
        """On the reference lattices a layout record trains as the dense one does; a saved record equals the built one."""
        kw = dict(launches=2, count=1 << 20, seed=40, relation_rays=512, boundary=self.border, floor=.5)
        dense = GT.Record(GT.build_record(self.a, self.car, self.group_scale, self.ops, 6, FRAME, to_cpu=False, **kw))
        torch.manual_seed(1)
        model = GlobalGenerator().cuda()
        GT.initialise_scale(model, dense, self.ops)
        want = GT.evaluate(model, dense, self.ops)
        for layout in (self.full, self.small):
            d = GT.build_layout_record(self.a, self.car, self.group_scale, self.ops, 6, FRAME, layout, **kw)
            path = os.path.join(tempfile.mkdtemp(), "record.pt")
            torch.save(GT.portable(d), path)
            got = [GT.evaluate(model, r, self.ops) for r in (GT.Record(d), GT.FileRecords([path], layout).load(0, 0))]
            self.assertEqual(GT.evaluate(model, GT.Record(d).keep_on_host(), self.ops), got[0])
            self.fluxes_agree(model, GT.Record(d), got[0])
            for key in ("loss", "bin_l2"):
                self.assertAlmostEqual(got[0][key] / got[1][key], 1., 4)
                self.assertAlmostEqual(got[0]["boundary"][key] / got[1]["boundary"][key], 1., 4)
            for x, y in ((want, got[0]), (want["boundary"], got[0]["boundary"])):
                self.assertLess(max(abs(p / q - 1) for p, q in zip(x["flux_ratio"], y["flux_ratio"])), .01)
                if layout is self.full:
                    self.assertAlmostEqual(x["loss"] / y["loss"], 1., 2)
            layout.storage = "host"                                     # the same record with its states traced into host memory
            try:
                h = GT.build_layout_record(self.a, self.car, self.group_scale, self.ops, 6, FRAME, layout, **kw)
            finally:
                layout.storage = None
            self.assertTrue(all(b.device.type == "cpu" for b in (*h["target"], h["boundary"]["target"])))
            torch.testing.assert_close(h["moments"], d["moments"], rtol=1e-4, atol=1e-6 * float(d["moments"].max()))
            torch.testing.assert_close(h["den"], d["den"], rtol=1e-4, atol=0.)
            for x, y in zip((*h["target"], h["boundary"]["target"]), (*d["target"], d["boundary"]["target"])):
                torch.testing.assert_close(x.float(), y.float().cpu(), rtol=2e-3, atol=1e-4 * float(y.max()))
            again = GT.evaluate(model, GT.Record(h).keep_on_host(), self.ops)
            for x, y in ((again, got[0]), (again["boundary"], got[0]["boundary"])):
                self.assertAlmostEqual(x["loss"] / y["loss"], 1., 3)
            with self.assertRaises(ValueError):
                GT.FileRecords([path], self.wrong).load(0, 0)
            saved = torch.load(path, map_location="cpu", weights_only=False)        # as saved before the choice of normaliser
            del saved["base"], saved["boundary"]["base"]
            torch.save(saved, path)
            older = GT.FileRecords([path], layout).load(0, 0)
            torch.testing.assert_close(older.base, GT.Record(d).base, rtol=1e-5, atol=0.)
            self.assertLess(float((older.boundary["base"] / d["boundary"]["base"] - 1).abs().max()), 1e-3)

    def test_training_on_a_small_layout(self):
        source = lambda seed, **more: GT.OnlineRecords(lambda i: (self.a, self.car, self.group_scale), 1, self.ops, 6, FRAME, launches=2, packets=1 << 20,
                                                       seed=seed, relation_rays=512, layout=lambda c: self.small, boundary=lambda c: self.border, floor=.5, **more)
        records = source(40, static=True)
        first = records.load(0, 0)
        check = source(91000, relations=records._relations).load(0, 0)      # a second source with the relations of the first
        self.assertEqual(first.geo.F.data_ptr(), check.geo.F.data_ptr())
        self.assertIs(first.spatial, check.spatial)
        self.assertFalse(torch.equal(first.moments, check.moments))
        del first
        torch.manual_seed(1)
        model = GlobalGenerator().cuda()
        GT.initialise_scale(model, check, self.ops)
        before = GT.evaluate(model, check, self.ops)
        self.assertLess(abs(np.mean(before["flux_ratio"]) - 1), .05)
        GT.train(model, records, self.ops, steps=150, seed=2, chunk=24, steps_per_record=50, warmup=20, clip=1.)
        after = GT.evaluate(model, check, self.ops)
        self.assertLess(after["bin_l2"], before["bin_l2"])
        self.assertLess(after["boundary"]["bin_l2"], before["boundary"]["bin_l2"])


if __name__ == "__main__":
    unittest.main()
