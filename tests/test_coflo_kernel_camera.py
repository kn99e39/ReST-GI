"""The camera's first-hit pass as a kernel (coflo.rendering.kernel_camera) on the small scene of meshes of tests.test_coflo_scene_kernel: against the pass that
goes through Dr.Jit (TransportCamera) on a held state with delta chains, and against Mitsuba's direct integrator under an environment map. The cameras draw
other random numbers, so they are compared as estimates of the same numbers: by the scatter of repeated passes."""
import gc
import shutil
import tempfile
import unittest

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.hit_address import hit_address                      # noqa: E402
from coflo.geometry.mesh_address import BASES, mesh_address             # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical import scene_kernel as sk                           # noqa: E402
from coflo.physical.interop import to_torch3                            # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402
from coflo.physical.response_sampling import point_response, scene_lobes    # noqa: E402
from coflo.rendering import kernel_camera as kc                         # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.rendering.transport_camera import TransportCamera            # noqa: E402
from coflo.transport.delta_chains import DeltaChains                    # noqa: E402
from coflo.transport.operator import AngularCompiler, SpatialWeights    # noqa: E402
from tests.test_coflo_scene_kernel import made, scene_dict              # noqa: E402

PARTS = ("EMIT", "L1", "H")
DT = torch.float64


def seen_shapes(kernels, adapter):
    """Of every pixel the shape that the ray through its middle meets (-1: nothing), and the names of the shapes by that number + 1."""
    W, H = adapter.resolution
    u, v = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H)
    ray = adapter.sensor.sample_ray(0., .5, mi.Point2f(mi.Float(u.reshape(-1).astype(np.float32)), mi.Float(v.reshape(-1).astype(np.float32))), mi.Point2f(.5))[0]
    which, _ = kernels.meets(to_torch3(ray.o).float().contiguous(), to_torch3(ray.d).float().contiguous())
    return which[:, 0].long(), ["nothing", *kernels.shape_ids]


def passes(make, runs, spp, state=None, first=100, **how):
    """``runs`` passes of the cameras make(spp, seed), seeds first, first + 1, ..: {buffer: [runs, pixels]} (summed over the colours; H where a state is given),
    and of the read records by carrier surface their number and the sum of their weights (mean over the colours)."""
    out, count, weight = {}, 0, 0
    for j in range(runs):
        camera = make(spp, first + j)
        base, records = camera.trace_first(**how)
        if state is not None:
            base["H"] = camera.read(records, state)
        for k, x in base.items():
            out.setdefault(k, []).append(x.sum(1))
        if records["surface"] is not None:
            surfaces = len(camera.car.specs)
            count = count + torch.bincount(records["surface"], minlength=surfaces)
            weight = weight + torch.zeros(surfaces, dtype=DT, device="cuda").index_add_(0, records["surface"], records["weight"].to(DT).mean(1))
    return {k: torch.stack(x) for k, x in out.items()}, count, weight


def apart(a, b):
    """The difference of the means of two sets of passes [runs, ..] in its standard errors, which the scatter of the passes gives (and one millionth of the
    level: two sums of the same numbers differ by their rounding)."""
    error = (a.var(0) / len(a) + b.var(0) / len(b)).sqrt() + 1e-6 * (a.mean(0).abs() + b.mean(0).abs()) + 1e-12
    return (a.mean(0) - b.mean(0)) / error


def by_pixel(a, b):
    """(rms, share above 4) of the pixels' differences in their standard errors, over the pixels where either camera saw anything change."""
    lit = (a.var(0) + b.var(0)) > 0
    z = apart(a, b)[lit]
    return float((z ** 2).mean().sqrt()), float((z.abs() > 4).double().mean())


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class KernelCameraTest(unittest.TestCase):
    """Area lights alone, a held state of the first-hit renderer (the Single-flight state, without a generator) and its delta chains (mirror and plate)."""
    RUNS, SPP = 16, 64

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.scene, cls.adapter, cls.carrier = made(cls.folder, sky=None)
        a, car = cls.adapter, cls.carrier
        cls.groups = MaterialGroups(a, car)
        compiler, operators = AngularCompiler(car.nz, car.nphi, 7, 11), {}
        for g, points in cls.groups.representatives(per_group=1, seed=1).items():
            patch, q, scale = points[0]
            operators[g] = compiler.compile([point_response(a, car, patch, q, scale, seed=17)], 16, seed=5 + g)
        spatial = SpatialWeights(car, 7, 5, cls.groups.group_scale, per_node=64, seed=2, stratified=True)
        cls.renderer = FirstHitRenderer(a, car, operators, spatial, None, None, links=dict(eps=1., max_level=4, vis_level=1, r0=1, eps_r=4., max_r=1))
        cls.renderer.update()
        cls.chains = cls.renderer.chains if cls.renderer._with_chains else None
        cls.kernels = sk.KernelScene(a, car)
        cls.seen, cls.names = seen_shapes(cls.kernels, a)
        cls.kept = None

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.groups = cls.renderer = cls.chains = cls.kernels = cls.kept = None
        gc.collect()

    def kernel(self, spp, seed, **more):
        return kc.KernelCamera(self.adapter, self.carrier, spp, seed, **dict(dict(scene=self.kernels, material=self.groups.at_hit, chains=self.chains), **more))

    def drjit(self, spp, seed, **more):
        return TransportCamera(self.adapter, self.carrier, spp, seed, **dict(dict(batch=spp, material=self.groups.at_hit, chains=self.chains), **more))

    def both(self):
        """RUNS passes of SPP samples of either camera on the held state, made once."""
        cls = type(self)
        if cls.kept is None:
            cls.kept = passes(self.kernel, self.RUNS, self.SPP, self.renderer.state), passes(self.drjit, self.RUNS, self.SPP, self.renderer.state)
        return cls.kept

    def test_the_scene_is_one_that_the_camera_takes(self):
        self.assertEqual(kc.supported(self.adapter, self.carrier, self.groups.at_hit), (True, ""))
        self.assertEqual([self.adapter.specs[s].shape_id for s in self.chains.specs], ["mirror", "plate"])
        self.assertGreater(int(self.chains.tables["has"].sum()), 50)                                    # (117 patches hold light of the chains)
        self.assertTrue(self.renderer.state.reads_material)

    def test_emitters_direct_light_and_the_read_state_are_those_of_the_camera_through_drjit(self):
        """EMIT, L1 (with the light of the chains) and H: the means over the image and over the pixels of every shape agree within the noise of the passes, and
        the pixels differ as noise does: by 1 of their standard errors in the root mean square (1.07 for 16 passes a camera), hardly ever by more than 4."""
        (ours, _, _), (theirs, _, _) = self.both()
        for part in PARTS:
            a, b = ours[part], theirs[part]
            self.assertTrue(bool(torch.isfinite(a).all()), part)
            z = float(apart(a.mean(1), b.mean(1)))
            rms, far = by_pixel(a, b)
            print(f"{part}: image mean {float(a.mean()):.6f} against {float(b.mean()):.6f}, z {z:+.2f}; pixels: rms z {rms:.3f}, share above 4: {far:.4f}")
            self.assertGreater(float(b.mean()), 1e-4, part)
            self.assertLess(abs(z), 4., part)                                                           # EMIT -0.2, L1 -0.5, H +1.6
            self.assertLess(rms, 1.25, part)                                                            # EMIT 1.02, L1 1.08, H 1.07
            self.assertLess(far, .01, part)                                                             # EMIT 0, L1 .0027, H .0007
            for k, name in enumerate(self.names, -1):
                rows = self.seen == k
                if bool(rows.any()):
                    z = float(apart(a[:, rows].mean(1), b[:, rows].mean(1)))
                    print(f"   {name:8s} {int(rows.sum()):5d} pixels  {float(a[:, rows].mean()):.6f} against {float(b[:, rows].mean()):.6f}  z {z:+.2f}")
                    self.assertLess(abs(z), 4.5, (part, name))                                          # largest: 2.2
        self.assertEqual(float(ours["open"].abs().max()), 0.)
        self.assertEqual(float(ours["medium_first"].abs().max()), 0.)

    def test_paths_that_go_on_along_several_directions_estimate_the_same_image_with_less_noise(self):
        """Each path goes on along four directions of the first narrow lobe that it meets: the same means; behind the mirror and the plate less than half of the variance; and the other pixels are the same to the last bit,
        for nothing is drawn otherwise there."""
        (one, _, _), _ = self.both()
        four, _, _ = passes(lambda spp, seed: self.kernel(spp, seed, paths=4), self.RUNS, self.SPP, self.renderer.state)
        polished = torch.zeros_like(self.seen, dtype=torch.bool)
        for name in ("mirror", "plate"):
            polished |= self.seen == self.names.index(name) - 1
        for part in ("L1", "H"):
            a, b = four[part], one[part]
            z, (rms, far) = float(apart(a[:, polished].mean(1), b[:, polished].mean(1))), by_pixel(a[:, polished], b[:, polished])
            less = float(a[:, polished].var(0).sum() / b[:, polished].var(0).sum())
            print(f"{part}: polished {int(polished.sum())} pixels, mean {float(a[:, polished].mean()):.6f} against {float(b[:, polished].mean()):.6f}, z {z:+.2f}; rms z {rms:.3f}, above 4: {far:.4f}; variance {less:.3f}")
            self.assertLess(abs(z), 4., part)
            self.assertLess(rms, 1.25, part)
            self.assertLess(far, .01, part)
            self.assertLess(less, .5, part)
        self.assertTrue(torch.equal(four["EMIT"], one["EMIT"]))

    def test_the_read_records_are_those_of_the_camera_through_drjit(self):
        """In distribution: as many on every surface, with the same mean weight; none on the chain surfaces."""
        (_, count, weight), (_, count_d, weight_d) = self.both()
        for s, spec in enumerate(self.adapter.specs):
            n, m = int(count[s]), int(count_d[s])
            print(f"{spec.shape_id:8s} records {n:8d} {m:8d}  mean weight {float(weight[s]) / max(n, 1):.4f} {float(weight_d[s]) / max(m, 1):.4f}")
            self.assertLessEqual(abs(n - m), 5 * (n + m) ** .5 + 1, spec.shape_id)                      # (jittered samples scatter less than independent ones)
            if min(n, m) > 1000:
                self.assertLess(abs(float(weight[s]) / n - float(weight_d[s]) / m), 3e-3, spec.shape_id)    # 1e-4 at most
        for s in self.chains.specs:
            self.assertEqual(int(count[s]), 0)
        self.assertGreater(int(count.sum()), .4 * self.RUNS * self.SPP * len(self.seen))

    def test_a_record_holds_the_carrier_s_address_and_the_material_of_its_point(self):
        car = self.carrier
        camera, other = self.kernel(16, 7), self.drjit(16, 7)
        _, rec = camera.trace_first()
        _, old = other.trace_first()
        n = len(rec["surface"])
        self.assertEqual(camera.left, 0)
        self.assertEqual(set(rec), set(old))                                                            # the format of TransportCamera.trace_first
        self.assertEqual(rec["count"], 16)
        for key, shape, kind in (("surface", (n,), torch.int64), ("prim", (n,), torch.int64), ("pixel", (n,), torch.int64), ("on_medium", (n,), torch.bool),
                                 ("point", (n, 3), None), ("direction", (n, 3), None), ("weight", (n, 3), None)):
            self.assertEqual(tuple(rec[key].shape), shape, key)
            self.assertEqual(old[key].dim(), len(shape), key)
            if kind is not None:
                self.assertEqual((rec[key].dtype, old[key].dtype), (kind, kind), key)
        self.assertFalse(bool(rec["on_medium"].any()))
        self.assertTrue(all(v is None for v in rec["x1"].values()))
        self.assertLess(int(rec["pixel"].max()), camera.pixels)
        self.assertLessEqual(int(torch.bincount(rec["pixel"]).max()), 16)                               # a sample leaves one record at most
        torch.testing.assert_close(rec["direction"].norm(dim=1), torch.ones(n, device="cuda"), atol=1e-5, rtol=0)
        # the address is the carrier's own of the recorded point
        known, patch, bins, q = rec["address"]
        self.assertTrue(bool(known.all()))
        patch_c, bins_c, q_c, _ = car.address(rec["surface"], rec["point"].to(DT), rec["direction"].to(DT), rec["prim"])
        same = (patch == patch_c) & (bins == bins_c)                                                     # (in single precision: tests.test_coflo_hit_address)
        self.assertLess(int((~same).sum()), 1e-4 * n)
        self.assertLess(float((q - q_c)[same].abs().max()), 1e-3)                                       # 3.5e-5
        self.assertTrue(bool((car.patch_surface[patch] == rec["surface"]).all()))
        # the material is that of the address
        group, scale = rec["material"]
        group_c, scale_c = self.groups.group_scale(patch, q)
        self.assertTrue(bool((group == group_c).all()))
        self.assertLess(float(((scale - scale_c).abs().max(1).values > 1e-4).double().mean()), 2e-3)    # (texel borders)
        self.assertGreater(float(scale.std()), .05)
        # a state that takes the material is handed it, and H is the mean of weight x radiance over the samples of a pixel
        test = self

        class State:
            reads_material = True

            def radiance(self, patch, bins, q, material=None):
                test.assertIsNotNone(material)
                return material[1].to(DT) * 2.

        expected = torch.zeros((camera.pixels, 3), dtype=DT, device="cuda").index_add_(0, rec["pixel"], 2. * scale.to(DT) * rec["weight"].to(DT)) / 16
        torch.testing.assert_close(camera.read(rec, State()), expected)

    def test_a_pass_is_the_same_however_its_samples_are_launched(self):
        """Samples a launch (batch), pixels a launch (LAUNCH): the sums and the set of the records do not depend on them."""
        def taken(camera, **how):
            base, rec = camera.trace_first(**how)
            pixels, patches = camera.pixels, self.carrier.NP
            return base, dict(pixel=torch.bincount(rec["pixel"], minlength=pixels), patch=torch.bincount(rec["address"][1], minlength=patches),
                              weight=torch.zeros((pixels, 3), dtype=DT, device="cuda").index_add_(0, rec["pixel"], rec["weight"].to(DT)),
                              point=torch.zeros((pixels, 3), dtype=DT, device="cuda").index_add_(0, rec["pixel"], rec["point"].to(DT)),
                              q=torch.zeros((patches, 4), dtype=DT, device="cuda").index_add_(0, rec["address"][1], rec["address"][3]))

        base, rec = taken(self.kernel(8, 3))
        cases = [taken(self.kernel(8, 3, batch=3))]
        size = kc.LAUNCH
        try:
            kc.LAUNCH = 1000                                                                            # 125 pixels a launch
            cases.append(taken(self.kernel(8, 3)))
            cases.append(taken(self.kernel(8, 3, batch=5)))
        finally:
            kc.LAUNCH = size
        for other, records in cases:
            for k in ("EMIT", "L1", "open"):
                torch.testing.assert_close(other[k], base[k], rtol=1e-12, atol=1e-14)
            for k in ("pixel", "patch"):
                self.assertTrue(bool((records[k] == rec[k]).all()), k)
            for k in ("weight", "point", "q"):
                torch.testing.assert_close(records[k], rec[k], rtol=1e-9, atol=1e-9)

    def test_fewer_samples_than_all_can_leave_a_record(self):
        """reads: the camera's own light without the chains' is what it is with all records; the records are those of the first samples of every pixel."""
        plain = dict(chains=None)
        full, rec = self.kernel(8, 3, **plain).trace_first()
        some, few = self.kernel(8, 3, **plain).trace_first(reads=2)
        none, no = self.kernel(8, 3, **plain).trace_first(reads=0)
        for other in (some, none):
            for k in ("EMIT", "L1"):
                torch.testing.assert_close(other[k], full[k], rtol=1e-12, atol=1e-14)
        self.assertEqual((few["count"], no["count"]), (2, 0))
        self.assertIsNone(no["surface"])
        self.assertLessEqual(int(torch.bincount(few["pixel"]).max()), 2)
        share = len(few["pixel"]) / len(rec["pixel"])
        self.assertLess(abs(share - .25), .01)                                                          # .2501
        self.assertEqual(float(self.kernel(8, 3, **plain).read(no, self.renderer.state).abs().max()), 0.)
        with self.assertRaises(ValueError):
            self.kernel(8, 3).trace_first(reads=0)                                                      # the chains' light comes with the records

    def test_cameras_of_one_sequence_take_the_samples_of_one_camera(self):
        """sequence=(key, first): two cameras of four samples that share a key and follow each other see the emitters as one camera of eight does (the points
        of a pixel through which the rays go are the same eight)."""
        whole = self.kernel(8, 3, sequence=(3, 0)).trace_first(reads=1)[0]["EMIT"]
        halves = [self.kernel(4, 3, sequence=(3, first)).trace_first(reads=1)[0]["EMIT"] for first in (0, 4)]
        torch.testing.assert_close((halves[0] + halves[1]) / 2, whole, rtol=1e-9, atol=1e-12)
        self.assertGreater(float((halves[0] - halves[1]).abs().max()), 1e-3)

    def test_the_noise_of_an_image_by_itself_cancels_between_neighbours(self):
        """Without a sequence of the caller's the samples of all pixels are one set: the same means as with sequences of the pixels' own, as much noise in a pixel, and less in the mean of 4 x 4 pixels."""
        runs, spp = 48, 4
        whole, own = (passes(lambda n, seed: self.kernel(n, seed, **how(seed)), runs, spp)[0]["L1"] for how in (lambda seed: {}, lambda seed: dict(sequence=(seed, 0))))
        W, H = self.adapter.resolution
        blocks = lambda x: x.view(runs, H // 4, 4, W // 4, 4).mean((2, 4)).view(runs, -1)
        z, (rms, far) = float(apart(whole.mean(1), own.mean(1))), by_pixel(whole, own)
        pixel, block = (float(f(whole).var(0).sum() / f(own).var(0).sum()) for f in (lambda x: x, blocks))
        print(f"z {z:+.2f}; rms z {rms:.3f}, above 4: {far:.4f}; variance of a pixel {pixel:.3f}, of a block {block:.3f} of that with sequences of the pixels' own")
        self.assertLess(abs(z), 4.)
        self.assertLess(rms, 1.1)
        self.assertLess(far, .01)
        self.assertLess(abs(pixel - 1), .1)
        self.assertLess(block, .8)

    def test_a_pixel_settles_with_the_samples_of_one_key(self):
        """The scatter of a pixel between keys falls as one over the root of the samples of a key, for the direct light and for the read state on the chain surfaces, also where the
        samples come from cameras that follow each other in one sequence. (With the three pairs of a sample's numbers in one order it stood still from 256 samples on, at a
        quarter of the image's level: every key settled at a value of its own. A comparison of passes by their scatter, as above, does not see that.)"""
        keys, chain = 8, torch.isin(self.seen, torch.tensor([self.names.index(name) - 1 for name in ("mirror", "plate")], device="cuda"))

        def scatter(make, spp, part, rows=slice(None), **how):
            x = passes(make, keys, spp, self.renderer.state if part == "H" else None, **how)[0][part][:, rows]
            return float(x.var(0).mean().sqrt() / x.mean())
        plain = lambda spp, seed: self.kernel(spp, seed, chains=None, sequence=(seed, 0))
        few, many = (scatter(plain, spp, "L1", reads=0) for spp in (256, 4096))
        print(f"L1: {few:.4f} of the mean at 256 samples of a key, {many:.4f} at 4096: {many / few:.3f}")
        self.assertLess(many, .35 * few)                                                                # .25 (independent samples: .25); .88 before the pairs had orders of their own
        few, many = (scatter(lambda spp, seed: self.kernel(spp, seed, sequence=(seed, 0)), spp, "H", chain) for spp in (32, 512))
        print(f"H on the chain surfaces: {few:.4f} at 32, {many:.4f} at 512: {many / few:.3f}")
        self.assertLess(many, .35 * few)

        def continued(key):
            """EMIT and L1 of 4096 samples of one key, taken by sixteen cameras one after the other."""
            parts = [self.kernel(256, 1000 * key + j, chains=None, sequence=(key, 256 * j)).trace_first(reads=0)[0] for j in range(16)]
            return [sum(p[k].sum(1) for p in parts) / 16 for k in ("EMIT", "L1")]
        emit, direct = (torch.stack(x) for x in zip(*(continued(100 + k) for k in range(keys))))
        whole = passes(plain, keys, 4096, reads=0)[0]
        torch.testing.assert_close(emit, whole["EMIT"], rtol=1e-9, atol=1e-12)                          # the same points of the pixels
        level = lambda x: float(x.var(0).mean().sqrt() / x.mean())
        print(f"L1 of 4096 samples from sixteen cameras: {level(direct):.4f}, from one: {level(whole['L1']):.4f}")
        self.assertLess(level(direct), 1.3 * level(whole["L1"]))

    def test_a_path_that_the_bound_of_a_lane_ends_is_counted_as_open(self):
        """Two mirrors that face each other, with more continuations allowed than a lane follows: the paths that are still between them are given up, and said to be."""
        T = mi.ScalarTransform4f
        steel = dict(type="roughconductor", distribution="ggx", alpha=.001, material="none")
        cube = lambda m, bsdf, **more: dict(type="cube", to_world=m, bsdf=bsdf, **more)
        scene = mi.load_dict(dict(type="scene", low=cube(T.translate([0, 0, -1.1]) @ T.scale([2, 2, .1]), steel), high=cube(T.translate([0, 0, 1.1]) @ T.scale([2, 2, .1]), steel),
                                  lamp=cube(T.translate([5, 0, 0]) @ T.scale([.1, 1, 1]), dict(type="diffuse"), emitter=dict(type="area", radiance=dict(type="rgb", value=[1., 1., 1.]))),
                                  sensor=dict(type="perspective", fov=4, to_world=T.look_at(origin=[0, 0, 0], target=[0, 0, -1], up=[0, 1, 0]), film=dict(type="hdrfilm", width=32, height=32, rfilter=dict(type="box")))))
        a = MeshSceneAdapter(scene, .5, mesh=dict(partition="atlas"))
        car = SurfaceCarrier(a.specs, device="cuda")
        kernels = sk.KernelScene(a, car)
        given_up = {depth: float(kc.KernelCamera(a, car, 16, 1, scene=kernels).trace_first(max_delta=depth, reads=0)[0]["open"].mean()) for depth in (8, 62, 63, 64, 100)}
        print("share of the samples that are given up, by max_delta:", given_up)
        self.assertGreater(given_up[8], .99)
        self.assertGreater(given_up[62], given_up[63] - 1e-9)
        self.assertGreater(given_up[63], .1)                                                            # .17
        self.assertEqual(given_up[64], given_up[63])                                                    # 0 before they were counted
        self.assertEqual(given_up[100], given_up[63])

    def test_another_sensor_is_seen_and_camera_rays_of_an_adapter_s_own_are_refused(self):
        a, car = MeshSceneAdapter(self.scene, .5, mesh=dict(partition="atlas")), self.carrier
        camera = lambda: kc.KernelCamera(a, car, 8, 3, scene=self.kernels, material=self.groups.at_hit).trace_first(reads=0)[0]["EMIT"]
        first, kept = camera(), a.sensor
        self.assertTrue(torch.equal(first, camera()))
        lens = a._kernel_lens
        a.sensor = mi.load_dict(dict(type="perspective", fov=40, to_world=mi.ScalarTransform4f.look_at(origin=[.4, -4.2, 1.9], target=[-.4, 0, .8], up=[0, 0, 1]),
                                     film=dict(type="hdrfilm", width=96, height=64, rfilter=dict(type="box"))))
        other = camera()
        self.assertGreater(float((lens - a._kernel_lens).abs().max()), .1)
        self.assertGreater(float((other - first).abs().sum() / first.abs().sum()), .3)
        a.sensor = kept
        self.assertTrue(torch.equal(first, camera()))
        eye, ahead, right, up = a.pinhole()
        a.pinhole = lambda: (eye, ahead, 1.1 * right, up)                                               # no pinhole camera of this sensor
        self.assertIn("pinhole camera", kc.supported(a, car, scene=self.kernels)[1])
        del a.pinhole
        self.assertEqual(kc.supported(a, car, scene=self.kernels), (True, ""))
        rays, a.rays = a.rays, lambda seed, spp: rays(seed, spp)
        ok, why = kc.supported(a, car, scene=self.kernels)
        self.assertFalse(ok)
        self.assertIn("camera rays of its own", why)

    def test_what_the_camera_cannot_take_is_refused_with_the_reason(self):
        a, car = self.adapter, self.carrier
        ok, why = kc.supported(a, car, lambda si, index, active: None)
        self.assertFalse(ok)
        self.assertIn("material groups", why)
        with self.assertRaises(sk.Unsupported):
            kc.KernelCamera(a, car, 1, 0, scene=self.kernels, material=lambda si, index, active: None)
        folder = tempfile.mkdtemp()
        try:
            scene, adapter, carrier = made(folder, sky=None, more=dict(orb=dict(type="sphere", radius=.2, center=[0, 0, 3], bsdf=dict(type="diffuse"))))
            ok, why = kc.supported(adapter, carrier)
            self.assertFalse(ok)
            self.assertIn("orb", why)
            with self.assertRaises(sk.Unsupported) as raised:
                kc.KernelCamera(adapter, carrier, 1, 0, scene=None)
            self.assertEqual(str(raised.exception), why)
            with self.assertRaises(ValueError):                                                         # a scene for kernels of another carrier
                kc.KernelCamera(a, car, 1, 0, scene=sk.KernelScene(a, SurfaceCarrier(a.specs, device="cuda")))
            del scene, adapter, carrier
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class KernelCameraUnderAnEnvironmentTest(unittest.TestCase):
    """The scene with its environment map. Its lights scatter nothing here: Mitsuba's direct integrator lets the surface of a light scatter, the cameras end a
    path there."""
    RUNS = 16

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        parts, black = scene_dict(cls.folder, "envmap"), dict(type="diffuse", reflectance=dict(type="rgb", value=[0., 0., 0.]))
        for name in ("lamp", "sign"):
            parts[name] = dict(parts[name], bsdf=black)
        cls.scene = mi.load_dict(parts)
        cls.adapter = MeshSceneAdapter(cls.scene, .5, mesh=dict(partition="atlas"))
        cls.carrier = SurfaceCarrier(cls.adapter.specs, device="cuda")
        cls.groups = MaterialGroups(cls.adapter, cls.carrier)
        cls.kernels = sk.KernelScene(cls.adapter, cls.carrier)
        cls.seen, cls.names = seen_shapes(cls.kernels, cls.adapter)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.groups = cls.kernels = None
        gc.collect()

    def kernel(self, spp, seed, **more):
        return kc.KernelCamera(self.adapter, self.carrier, spp, seed, **dict(dict(scene=self.kernels, material=self.groups.at_hit), **more))

    def test_without_continuation_the_camera_s_own_light_is_what_mitsuba_s_direct_integrator_renders(self):
        """EMIT + L1 of a pass that continues nowhere (min_lobe None) is the light of at most one scattering event: the image of Mitsuba's direct integrator, by
        its emitter samples and its material samples. By shape and pixel by pixel, under the environment and the two area lights."""
        runs, flag = self.RUNS, dr.flag(dr.JitFlag.AtomicReduceLocal)
        ours, _, _ = passes(self.kernel, runs, 64, min_lobe=None)
        ours = ours["EMIT"] + ours["L1"]
        integrator = mi.load_dict(dict(type="direct", emitter_samples=1, bsdf_samples=1))
        dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)            # (with it Mitsuba's sums of many samples are wrong on some devices with this Dr.Jit: WL144)
        try:
            render = lambda seed: torch.tensor(np.array(mi.render(self.scene, integrator=integrator, sensor=self.adapter.sensor, spp=16, seed=seed)), dtype=DT, device="cuda").reshape(-1, 3).sum(1)
            theirs = torch.stack([torch.stack([render(1000 + 4 * j + i) for i in range(4)]).mean(0) for j in range(runs)])
        finally:
            dr.set_flag(dr.JitFlag.AtomicReduceLocal, flag)
        z = float(apart(ours.mean(1), theirs.mean(1)))
        rms, far = by_pixel(ours, theirs)
        print(f"image mean {float(ours.mean()):.6f} against {float(theirs.mean()):.6f}, z {z:+.2f}; pixels: rms z {rms:.3f}, share above 4: {far:.4f}")
        self.assertLess(abs(z), 4.)                                                                     # +0.4
        self.assertLess(rms, 1.25)                                                                      # 1.05
        self.assertLess(far, .01)                                                                       # .001
        for k, name in enumerate(self.names, -1):
            rows = self.seen == k
            if bool(rows.any()):
                z = float(apart(ours[:, rows].mean(1), theirs[:, rows].mean(1)))
                print(f"   {name:8s} {int(rows.sum()):5d} pixels  {float(ours[:, rows].mean()):.6f} against {float(theirs[:, rows].mean()):.6f}  z {z:+.2f}")
                self.assertLess(abs(z), 4.5, name)                                                      # largest: 1.4

    def test_the_light_of_the_chains_is_read_at_the_read_points(self):
        """What the chains add to L1 (a pass with them less the pass without them at the same seed, which continues at the same surfaces): on the floor, where
        the mirror and the plate throw the sky's light, it is what the camera through Dr.Jit adds. And a read point that the kernel cannot address (here: a
        floor whose chart is hidden from it) gets its address from the carrier and the same light from a second launch."""
        a, car = self.adapter, self.carrier
        chains = DeltaChains(a, car).trace()
        narrow = (scene_lobes(a, car) < 2 * np.pi / car.nphi).to(chains.surfaces.dtype)
        self.assertTrue(bool((narrow == chains.surfaces).all()))                # the path goes on at the same surfaces with the chains and without
        floor, runs, spp = self.seen == self.names.index("floor") - 1, 8, 64
        added = lambda make: (passes(lambda spp, seed: make(spp, seed, chains=chains), runs, spp)[0]["L1"] - passes(lambda spp, seed: make(spp, seed, chains=None), runs, spp)[0]["L1"])[:, floor].mean(1)
        ours = added(self.kernel)
        theirs = added(lambda spp, seed, chains: TransportCamera(a, car, spp, seed, batch=spp, material=self.groups.at_hit, chains=chains))
        z = float(apart(ours, theirs))
        print(f"the chains' light on the floor: {float(ours.mean()):.6f} +- {float(ours.std() / runs ** .5):.6f} against {float(theirs.mean()):.6f} +- {float(theirs.std() / runs ** .5):.6f}, z {z:+.2f}")
        self.assertGreater(float(ours.mean()), .01)                                                     # .0173 of the floor's 1.0
        self.assertLess(abs(z), 4.)
        self.assertLess(abs(float(ours.mean() / theirs.mean()) - 1), .01)                               # .0002
        # the same with the floor's chart hidden from the kernels: its records are left to the carrier
        scene = self.kernel(1, 0).scene
        base, split = mesh_address(car)._members["base"], hit_address(scene, car)._members["split"]
        surface = [spec.shape_id for spec in a.specs].index("floor")
        shape = scene.shape_ids.index("floor")
        own = slice(int(scene.parts.first_face[shape]), int(scene.parts.first_face[shape + 1]))
        parts = split[own].clone()
        try:
            base[surface, BASES.index("HAS")] = 0
            split[own] = 0
            camera = self.kernel(spp, 100, chains=chains)
            _, rec = camera.trace_first()
            self.assertEqual(camera.left, int((rec["surface"] == surface).sum()))
            self.assertGreater(camera.left, 1000)
            late = added(self.kernel)
        finally:
            base[surface, BASES.index("HAS")] = 1
            split[own] = parts
        whole = self.kernel(spp, 100, chains=chains).trace_first()[1]
        self.assertEqual(len(whole["pixel"]), len(rec["pixel"]))
        patches = lambda r: torch.bincount(r["address"][1], minlength=car.NP)
        self.assertLess(int((patches(rec) - patches(whole)).abs().sum()), 1e-4 * len(rec["pixel"]))     # (a point on the border of two patches can go either way)
        print(f"   .. with the floor left to the carrier: {float(late.mean()):.6f} +- {float(late.std() / runs ** .5):.6f}")
        self.assertLess(abs(float(late.mean() / ours.mean()) - 1), .01)                                 # (another direction of arrival is drawn)


if __name__ == "__main__":
    unittest.main()
