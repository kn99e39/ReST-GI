"""Scenes of WL140 whose glass objects take part in the transport (the entry "glass" of a protocol): groups and layout of their patches, kept records, and the
states built window by window (experiments/coflo140/windows.py) against those of the composition."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

HERE = Path(__file__).resolve().parents[1] / "experiments/coflo140"
if HAVE_CUDA:
    sys.path.insert(0, str(HERE))
    import mitsuba as mi
    import materials as M
    import scenes
    import windows as W
    from coflo.geometry.convex import Rigid
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.materials.dielectric import PhysK
    from coflo.physical.interop import release_device_memory
    from coflo.training import global_training as GT
    from coflo.transport.compose import coflo_response
    from coflo.transport.coupling import source_state
    from coflo.transport.domain import DielectricOperator
    from coflo.transport.generator import GlobalGenerator
    from coflo.transport.material_readout import MaterialReadout
    from coflo.transport.operator import LayoutSpatial
    from scene_train import KeptRecords, frame_of


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba required")
class TestSceneGlass(unittest.TestCase):
    def tearDown(self):
        release_device_memory()

    @classmethod
    def setUpClass(cls):
        import drjit as dr
        dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)            # the film of Mitsuba's path tracer adds in float32, which comes out wrong on some cards with it (worklog 144, 4.9)
        cls.addClassCleanup(dr.set_flag, dr.JitFlag.AtomicReduceLocal, True)
        P = cls.P = scenes.protocol(HERE / "dev_glass.json")
        cls.a, bare = scenes.adapter(P, mi), scenes.adapter(dict(P, glass=None, scene="devroom"), mi)
        cls.car = SurfaceCarrier(cls.a.specs, device="cuda")
        build = lambda a, car: M.SceneMaterials(a, car, P["layout_rule"], arm="family", compilers=M.load_compilers(), log=lambda s: None)
        cls.mats, cls.bare = build(cls.a, cls.car), build(bare, SurfaceCarrier(bare.specs, device="cuda"))
        cls.layout = cls.mats.layout(P["patch_size"], Path(tempfile.mkdtemp()) / "layout.pt")
        cls.spatial = LayoutSpatial(cls.layout, cls.mats.group_scale, per_node=16, seed=3)
        cls.ops = cls.mats.operators(cls.layout, cls.spatial, 4096, 5)
        cls.glass = next(i for i, s in enumerate(cls.a.specs) if s.shape_id == "dome")

    def test_groups_and_layout(self):
        """The glass makes no material group, the others are those of the room without it; its patches stay on the reference lattices."""
        on = self.car.patch_surface == self.glass
        self.assertGreater(int(on.sum()), 8)
        self.assertTrue(torch.equal(torch.nonzero(on)[:, 0], self.mats.border))
        self.assertTrue(bool((self.mats.groups.patch_group[on] == -1).all()))
        self.assertTrue(bool((self.mats.groups.patch_group[~on] >= 0).all()))
        self.assertEqual([x["surfaces"] for x in self.mats.groups.info if "cube_small" not in str(x["surfaces"])], [x["surfaces"] for x in self.bare.groups.info])
        self.assertEqual(len(self.bare.border), 0)
        group, scale = self.mats.group_scale(self.mats.border, torch.rand(len(self.mats.border), 4, device="cuda", dtype=torch.float64))
        self.assertTrue(bool((group == -1).all()) and bool(torch.isfinite(scale).all()))
        z = self.layout.sizes()
        self.assertEqual(torch.unique(z[self.mats.border], dim=0).tolist(), [z.max(0).values.tolist()])

    def test_a_kept_record_keeps_the_glass(self):
        frame = frame_of(self.car)
        geo = scenes.patch_geometry(dict(self.P, out=tempfile.mkdtemp()), self.a, self.car, self.mats, self.ops, frame, True)
        relations = {0: (geo, self.spatial)}
        source = GT.OnlineRecords(lambda i: (self.a, self.car, self.mats.group_scale), 1, self.ops, 6, frame, launches=1, packets=1 << 19, seed=40, relation_rays=512,
                                  layout=lambda c: self.layout, features=self.mats.features, relations=relations, boundary=lambda c: self.mats.border)
        kept = KeptRecords(source, tempfile.mkdtemp(), self.layout, relations)
        built, read = kept.load(0, 0), kept.load(0, 0)
        torch.manual_seed(1)
        model = GlobalGenerator(octaves=10, by_place=True, sight=32).cuda()
        GT.initialise_scale(model, built, self.ops)
        x, y = (GT.evaluate_bins(model, r, self.ops, "prediction", True, True) for r in (built, read))
        self.assertGreater(x["boundary"]["patch_l2"], 0)
        self.assertEqual(x, y)
        GT.train(model, kept, self.ops, steps=60, seed=2, chunk=0, steps_per_record=60, warmup=10, clip=10., normaliser="prediction", every_patch=True, places=True, by_light=True)
        z = GT.evaluate_bins(model, read, self.ops, "prediction", True, True)
        self.assertLess(z["patch_l2"], x["patch_l2"])
        self.assertLess(z["boundary"]["patch_l2"], x["boundary"]["patch_l2"])

    def test_the_reference_splits_the_path_traced_image(self):
        """The parts of parts_reference.py add up to Mitsuba's path tracer, in the whole image and behind the glass, within the noise that several runs of both show."""
        import numpy as np
        from parts_reference import NAMES, trace
        from coflo.rendering.transport_camera import TransportCamera
        width, height = self.a.resolution
        parts = np.stack([(trace(self.a, TransportCamera(self.a, self.car, 512, 3 + s, batch=128, glass_through=True), 40, 512, 3 + s) / 512)
                          .view(len(NAMES), height, width, 3).cpu().numpy() for s in range(8)])
        integrator = mi.load_dict({"type": "path", "max_depth": 60, "rr_depth": 100})
        path = np.stack([np.array(mi.render(self.a.scene, integrator=integrator, spp=1024, seed=100 + s))[..., :3] for s in range(32)])
        first = np.array(self.a.shape_index(self.a.scene.ray_intersect(self.a.rays(1, 1)[0]))).reshape(height, width) == self.glass
        self.assertGreater(first.sum(), 60)
        for name, on, most in (("image", np.ones_like(first), .002), ("behind the glass", first, .015)):
            runs = parts.sum(1)[:, on].mean((1, 2)), path[:, on].mean((1, 2))
            (x, y), error = (r.mean() for r in runs), np.hypot(*(r.std(ddof=1) / len(r) ** .5 for r in runs))
            print(f"{name}: parts over path tracer {x / y:.4f} +- {error / y:.4f}, share of each part " + " ".join(f"{k} {v[on].mean() / x:.3f}" for k, v in zip(NAMES, parts.mean(0))))
            self.assertLess(error / y, most, name)                  # the runs are enough to tell
            self.assertLess(abs(x - y), 3.5 * error, name)

    def test_windows_give_the_states_of_the_composition(self):
        """Flux per surface of q, the Single-flight state and b_3, and the packets' share of the glass in them."""
        dom = self.a.domain("dome")
        op = DielectricOperator(self.car, self.glass, dom, Rigid(device="cuda"), PhysK(dom), max_internal_hits=self.P["glass"]["dome"]["max_internal"], state_atoms=1 << 18)
        launches, packets, names = 4, 1 << 19, ("q", "single", "explicit")
        per = lambda flux: torch.zeros(len(self.a.specs), 3, dtype=torch.float64, device="cuda").index_add_(0, self.car.patch_surface, flux)

        def patches(f):
            v = torch.zeros(self.car.NP, 3, dtype=torch.float64, device="cuda")
            for p in f.parts:
                v[p.patches if p.patches is not None else slice(None)] += p.values.view(p.count, -1, 3).double().sum(1)
            return v

        def composed(seed):
            """The states without a generator: explicit is S C single, as coflo_response builds it beside a generator."""
            from coflo.transport.compose import explicit_orders
            out, kept = {}, []
            emit = lambda name, f: (out.update({name: per(patches(f))}), kept.append(f) if name == "single" else None)
            kw = dict(launches=launches, packets=packets, seed=seed, medium=[op], layout=self.layout)
            coflo_response(self.a, self.car, self.ops, self.spatial, emit, **kw)
            for _, f in explicit_orders(self.a, self.car, self.ops, self.spatial, kept.pop(), 2, 3, **kw):
                out["explicit"] = per(patches(f))
            release_device_memory()
            return out

        def windowed(seed):
            states = W.DomainWindows(self.a, self.car, self.layout, self.spatial, self.ops, MaterialReadout(self.car, self.spatial, self.layout), .05, glass=[op],
                                     launches=launches, packets=packets)
            self.assertGreater(states.n, 2)
            self.assertEqual(sum(len(m) for m, b in zip(states.members, states.border) if b), len(self.mats.border))
            s, out = W.Packets(states), {}
            source_state(self.a, self.car, s, packets, launches, seed, states.capture())

            class Take:
                plain = False

                def __init__(self):
                    self.flux = torch.zeros(self_.car.NP, 3, dtype=torch.float64, device="cuda")

                def read(self, w, y, image):
                    self.flux += patches(y)

            self_, x = self, s
            for k, (name, couple) in enumerate(zip(names, (101, 202, None))):
                take = Take()
                x = states.sweep(x, launches * packets if couple else 0, seed + 60 + (couple or 0), [(take, None)])
                out[name] = per(take.flux)
            return out

        a, b, c = composed(100), composed(900), windowed(500)
        for name in names:
            noise, gap = float((a[name] - b[name]).norm() / a[name].norm()), float((c[name] - (a[name] + b[name]) / 2).norm() / a[name].norm())
            glass = [float(x[name][self.glass].sum() / x[name].sum()) for x in (a, b, c)]
            print(f"{name}: distance of two builds {noise:.4f}, windows from their mean {gap:.4f}, share of the glass {glass}")
            self.assertLess(gap, 1.5 * noise + .005, name)
            self.assertGreater(glass[0], .001)


if __name__ == "__main__":
    unittest.main()
