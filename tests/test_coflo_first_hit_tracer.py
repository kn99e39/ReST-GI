"""Who traces the rays of the first-hit renderer (coflo.rendering.first_hit, ``tracer``): the kernels on the scene for kernels, by itself where they know the scene, or
Mitsuba. On the small scene of meshes of tests.test_coflo_scene_kernel, with area lights (there the camera through Dr.Jit is a usable estimator on every surface):
both ways estimate the same images, with other random numbers; nothing of Dr.Jit runs in a frame on the kernels; and an edit can leave Mitsuba's scene behind,
which nobody can then ask by mistake."""
import gc
import math
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec         # noqa: E402
from coflo.physical import scene_kernel as sk                           # noqa: E402
from coflo.physical.interop import to_dr3                               # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.rendering import first_hit as fh                             # noqa: E402
from coflo.rendering import kernel_camera as kc                         # noqa: E402
from coflo.rendering.kernel_camera import LEFT, KernelCamera            # noqa: E402
from coflo.transport.operator import AngularCompiler, SpatialWeights    # noqa: E402
from coflo.transport import split_states                                # noqa: E402
from coflo.transport.split_states import INCIDENT, NOBODY, PRICE, SplitResponse       # noqa: E402
from tests.test_coflo_kernel_camera import apart, by_pixel              # noqa: E402
from tests.test_coflo_scene_kernel import made, rays                    # noqa: E402

LINKS = dict(eps=1., max_level=4, vis_level=1, r0=1, eps_r=4., max_r=1)


def moved(shift, degrees=0., about=(0., 0., 0.)):
    """[4, 4]: a turn about the vertical through ``about``, then a shift."""
    c, s, m, at = math.cos(math.radians(degrees)), math.sin(math.radians(degrees)), np.eye(4), np.array(about, np.float64)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = at - m[:3, :3] @ at + np.array(shift, np.float64)
    return m


REST = dict(ball=np.eye(4), mirror=np.eye(4))
EDIT = dict(ball=moved((.35, .5, .25)), mirror=moved((-.1, .05, .1), 25., (1.7, 0., 0.)))              # a diffuse one with a coat, and a chain surface


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class FirstHitTracerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.scene, cls.adapter, cls.carrier = made(cls.folder, sky=None)
        a, car = cls.adapter, cls.carrier
        cls.groups = MaterialGroups(a, car)
        compiler, cls.operators = AngularCompiler(car.nz, car.nphi, 7, 11), {}
        for g, points in cls.groups.representatives(per_group=1, seed=1).items():
            patch, q, scale = points[0]
            cls.operators[g] = compiler.compile([point_response(a, car, patch, q, scale, seed=17)], 16, seed=5 + g)
        cls.spatial = SpatialWeights(car, 7, 5, cls.groups.group_scale, per_node=64, seed=2, stratified=True)
        cls.ours, cls.theirs = cls.renderer(), cls.renderer(tracer="mitsuba")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.groups = cls.spatial = cls.operators = cls.ours = cls.theirs = None
        gc.collect()

    @classmethod
    def renderer(cls, **settings):
        return fh.FirstHitRenderer(cls.adapter, cls.carrier, cls.operators, cls.spatial, None, None, links=LINKS, **settings)

    def tearDown(self):
        self.adapter.place(self.carrier, REST)

    @staticmethod
    def images(renderer, runs, spp=32):
        """{part of the image: [runs, pixels]} (the colours summed): every run with a state of its own (other points on the emitters, other chains) and other camera samples."""
        out = {}
        for k in range(runs):
            renderer.seed = renderer.chains.seed = k
            renderer.update()
            _, info = renderer.image(spp, 100 + k)
            for part in ("EMIT", "L1", "H"):
                out.setdefault(part, []).append(info[part].sum(1))
        renderer.seed = renderer.chains.seed = 0
        return {part: torch.stack(x) for part, x in out.items()}

    def test_curved_surfaces_are_seen_as_a_whole(self):
        """``curved``, on by default: the links keep how their light lies over the balls and the lamp, and the read state joins the patches of the meshes. The image has as much light, and where the camera
        looks at flat sheets it is the same."""
        R, plain = self.ours, self.renderer(curved=False)
        self.assertTrue(R.coupling.fans and R.read.borders is not None)
        self.assertFalse(plain.coupling.fans or plain.read.borders is not None)
        seen = []
        for r in (R, plain):
            r.update()
            seen.append(r.image(64, 5)[1]["H"].sum(1))
        x, y = seen
        records = fh.KernelCamera(self.adapter, self.carrier, 1, 1, scene=R.tracer, middle=True, material=R._material(), chains=R.chains).trace_first()[1]
        patch = torch.full((len(x),), -1, dtype=torch.long, device="cuda")
        patch[records["pixel"]] = records["address"][1]
        bends = R.coupling.rel.bends
        on, off = (patch >= 0) & bends[patch.clamp_min(0)], (patch >= 0) & ~bends[patch.clamp_min(0)]
        self.assertGreater(int(on.sum()), 300)
        self.assertLess(abs(float(x.mean() / y.mean()) - 1), .02)
        apart = lambda k: float((x[k] - y[k]).norm() / y[k].norm())
        self.assertGreater(apart(on), 3 * apart(off))

    def test_the_renderer_takes_the_kernels_where_they_know_the_scene(self):
        R, S = self.ours, self.theirs
        self.assertIsInstance(R.tracer, sk.KernelScene)
        self.assertEqual(R.untraced, "")
        self.assertTrue(R.chains.scene is R.tracer and R.points.scene is R.tracer)
        self.assertTrue(R.on_kernels and R.chains.on_kernels and R.points.on_kernels(self.adapter))
        self.assertTrue(S.tracer is None and S.chains.scene is None and S.points.scene is None)
        self.assertFalse(S.on_kernels)
        self.assertEqual([self.adapter.specs[s].shape_id for s in R.chains.specs], ["mirror", "plate"])
        again = sk.KernelScene(self.adapter, self.carrier, loose=["ball"])
        self.assertIs(self.renderer(tracer=again).chains.scene, again)                                  # one that the caller has
        with self.assertRaises(ValueError):
            self.renderer(tracer=sk.KernelScene(self.adapter, SurfaceCarrier(self.adapter.specs, device="cuda")))
        with self.assertRaises(ValueError):
            self.renderer(tracer="drjit")
        cameras = lambda renderer, **how: (renderer.image(1, 3, **how), KC.call_count, TC.call_count)[1:]
        R.update(), S.update()
        other = MeshSceneAdapter(self.scene, .5, mesh=dict(partition="atlas"))                          # another view of the same loaded scene ..
        loaded = made(self.folder, sky=None)[1]                                                         # .. and one of a scene that was loaded again
        with mock.patch.object(fh, "KernelCamera", wraps=fh.KernelCamera) as KC, mock.patch.object(fh, "TransportCamera", wraps=fh.TransportCamera) as TC:
            self.assertEqual(cameras(R), (1, 0))
            self.assertEqual(cameras(R, adapter=other), (2, 0))
            self.assertNotIn("_kernel_parts", other.__dict__)                                           # .. which needs no tables of the scene of its own
            self.assertEqual(cameras(R, adapter=loaded), (2, 1))
            self.assertEqual(cameras(S), (2, 2))

    def test_a_scene_with_a_shape_that_the_carrier_holds_as_something_else_keeps_mitsuba(self):
        """A cube of the scene that the carrier holds as a box (the fixtures of WL142): the renderer is made and says why it does not take the kernels."""
        a = MeshSceneAdapter(self.scene, .5, mesh=dict(partition="atlas"))
        box = np.diag([.35, .3, .4, 1.])
        box[:3, 3] = (.9, .3, .41)
        a.specs = [SurfaceSpec("box", "box", tuple(map(tuple, box)), .5) if s.shape_id == "box" else s for s in a.specs]
        car = SurfaceCarrier(a.specs, device="cuda")
        groups = MaterialGroups(a, car)
        spatial = SpatialWeights(car, 7, 5, groups.group_scale, per_node=16, seed=2, stratified=True)
        R = fh.FirstHitRenderer(a, car, self.operators, spatial, None, None, links=LINKS)
        self.assertIsNone(R.tracer)
        self.assertIn("box: a triangle mesh that the carrier holds as a surface of the kind box", R.untraced)
        R.update()
        self.assertGreater(float(R.image(1, 0)[0].mean()), 0.)
        with self.assertRaisesRegex(sk.Unsupported, "kind box"):
            fh.FirstHitRenderer(a, car, self.operators, spatial, None, None, links=LINKS, tracer="kernels")

    def test_a_new_renderer_has_the_materials_as_they_are(self):
        """A material belongs to the renderer: after its edit the one there is keeps what it was made of, and a new one of the same adapter has the new value, in the camera as well:
        its direct light on the shape is that of Mitsuba's direct integrator. (Not compared with the camera through Dr.Jit: a narrow coat leaves that one single samples a hundred
        times as bright as the rest.)"""
        params, key = mi.traverse(self.scene), "pearl.bsdf.brdf_0.diffuse_reflectance.value"
        color = mi.Color3f(params[key])
        light = lambda renderer: (renderer.update(), torch.stack([renderer.image(256, 50 + k, reads=1)[1]["L1"].sum(1) for k in range(6)]))[1]
        before = light(self.ours)
        params[key] = mi.Color3f(.9, .9, .9)
        params.update()
        try:
            torch.testing.assert_close(light(self.ours), before, rtol=1e-6, atol=1e-9)
            new = self.renderer()
            self.assertIsNot(new.tracer.parts, self.ours.tracer.parts)
            integrator, flag = mi.load_dict(dict(type="direct", emitter_samples=1, bsdf_samples=1, hide_emitters=True)), dr.flag(dr.JitFlag.AtomicReduceLocal)
            dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                                            # (see tests.test_coflo_kernel_camera)
            try:
                x, y = light(new), torch.stack([torch.tensor(np.array(mi.render(self.scene, integrator=integrator, sensor=self.adapter.sensor, spp=64, seed=k)), device="cuda").reshape(-1, 3).sum(1) for k in range(16)])
            finally:
                dr.set_flag(dr.JitFlag.AtomicReduceLocal, flag)
            ray, _ = self.adapter.rays(1, 1)
            on = self.adapter.shape_index(self.scene.ray_intersect(ray)).torch() == [s.shape_id for s in self.adapter.specs].index("pearl")
            self.assertGreater(int(on.sum()), 30)
            a, b, c = (float(v[:, on].mean()) for v in (x, y, before))
            z = float(apart(x[:, on].mean(1), y[:, on].mean(1)))
            print(f"L1 on the pearl: {a:.4f} with the new renderer, {b:.4f} by Mitsuba (z {z:+.2f}), {c:.4f} before the edit")
            self.assertLess(abs(z), 4.5)
            self.assertLess(abs(a / b - 1), .1)                                                         # .02
            self.assertGreater(a, 1.4 * c)
        finally:
            params[key] = color
            params.update()

    def test_an_adapter_with_responses_of_its_own_keeps_mitsuba(self):
        class Other(MeshSceneAdapter):
            def bind(self, si, active):
                return super().bind(si, active)
        ok, why = fh.kernels_trace(Other(self.scene, .5, mesh=dict(partition="atlas")), self.carrier)
        self.assertFalse(ok)
        self.assertIn("responses", why)
        self.assertEqual(fh.kernels_trace(self.adapter, self.carrier), (True, ""))

    def agree(self, ours, theirs):
        for part, a in ours.items():
            b = theirs[part]
            self.assertTrue(bool(torch.isfinite(a).all()), part)
            z = float(apart(a.mean(1), b.mean(1)))
            rms, far = by_pixel(a, b)
            print(f"{part}: image mean {float(a.mean()):.6f} against {float(b.mean()):.6f} (ratio {float(a.mean() / b.mean()):.5f}), z {z:+.2f}; pixels: rms z {rms:.3f}, share above 4: {far:.4f}")
            self.assertGreater(float(b.mean()), 1e-4, part)
            self.assertLess(abs(z), 4., part)
            self.assertLess(abs(float(a.mean() / b.mean()) - 1), .01, part)
            self.assertLess(rms, 1.3, part)
            self.assertLess(far, .015, part)

    def test_both_ways_estimate_the_same_image_also_after_an_edit_that_leaves_mitsuba_s_scene_behind(self):
        """Measured over 16 states a way, as loaded and after the edit: |z| of the image's means at most 1.7, their ratios within 0.3 %, rms z of the pixels 0.9 to 1.1."""
        before = self.images(self.ours, 16)
        self.agree(before, self.images(self.theirs, 16))
        self.adapter.place(self.carrier, EDIT, mitsuba=False)
        self.assertTrue(self.ours.stale and self.adapter.behind)
        after = self.images(self.ours, 16)
        self.assertTrue(self.adapter.behind)                                                            # nobody needed it
        self.adapter.catch_up()
        self.agree(after, self.images(self.theirs, 16))
        self.assertGreater(float((after["H"].mean(0) - before["H"].mean(0)).abs().sum() / before["H"].mean(0).sum()), .02)     # and the edit is seen
        print(f"   the edit moved {float((after['H'].mean(0) - before['H'].mean(0)).abs().sum() / before['H'].mean(0).sum()):.3f} of H")

    def test_a_patch_holds_the_directions_that_are_worth_it_by_default(self):
        """The renderer's states are those of SplitResponse(price=PRICE), and the chain surfaces, whose state no camera reads, hold the flux alone; with price=None they hold every direction that the responses tell apart, and
        are larger."""
        size = lambda s: sum(s.split.sizes(*INCIDENT))
        kinds = lambda s: [(g, op.numbers, int(on.sum())) for g, op, on in s.forms]
        ours, whole = self.ours.states, self.renderer(price=None).states
        unseen = self.ours.chains.unread
        self.assertEqual(kinds(ours), kinds(SplitResponse(self.carrier, self.ours.operators, self.spatial, price=PRICE, unseen=unseen)))
        self.assertGreater(len(SplitResponse(self.carrier, self.ours.operators, self.spatial, price=PRICE).split.lobed_patches), len(ours.split.lobed_patches))
        self.assertTrue(bool(unseen.any()) and not bool(unseen[ours.split.lobed_patches].any()))
        self.assertEqual(kinds(whole), kinds(SplitResponse(self.carrier, self.ours.operators, self.spatial)))
        self.assertEqual(whole.plain, {})
        print(f"numbers of an incident state: {size(ours):,} by default, {size(whole):,} with every direction")
        self.assertLess(size(ours), .7 * size(whole))

    def test_the_state_is_read_at_the_hits_in_one_launch(self):
        """KernelCamera.whole against the pass and the read apart: the same samples, the same sums, also where a record gets its address from the carrier."""
        R = self.ours
        R.update()
        camera = lambda spp, seed: KernelCamera(R.adapter, R.carrier, spp, seed, scene=R.tracer, material=R._material(), chains=R.chains)
        self.assertTrue(R.state.sees())
        for spp, reads, most in ((1, None, 1 << 24), (4, None, 1 << 24), (6, 2, 1 << 24), (4, None, 5000)):          # (the last one by several launches)
            base, records = camera(spp, 9).trace_first(reads=reads)
            H = camera(spp, 9).read(records, R.state)
            with mock.patch.object(split_states, "SEEN", most):
                whole, seen, count = camera(spp, 9).whole(R.state, reads=reads)
            self.assertEqual(count, len(records["pixel"]))
            self.assertGreater(float(H.abs().max()), 0)
            self.assertLess(float((seen - H).abs().max() / H.abs().max()), 2e-6)
            for name in base:
                self.assertLess(float((whole[name] - base[name]).abs().max()), 1e-9 * max(1., float(base[name].abs().max())), name)
        one = camera(2, 4)                                                                              # some records are told to have no address
        base, records = camera(2, 4).trace_first()
        H, send = camera(2, 4).read(records, R.state), one.start
        def without(*args, points):
            out, rec, reads, count, left, late = send(*args, points=True)                               # (the carrier asks where they are)
            some = torch.nonzero(rec["patch"][:int(count)] >= 0)[::7, 0]
            rec["patch"][some] = LEFT
            left += len(some)
            return out, rec, reads, count, left, (lambda rows, records: None)                           # (their light through chains is in the sums already)
        one.start = without
        _, seen, count = one.whole(R.state)
        self.assertEqual((count, one.left), (len(records["pixel"]), -(-len(records["pixel"]) // 7)))
        self.assertLess(float((seen - H).abs().max() / H.abs().max()), 2e-6)
        slot = R.read.slot.clone()                                                                      # a hit on a patch that the state was made without
        try:
            R.read.slot[:] = NOBODY
            with self.assertRaisesRegex(ValueError, "without"):
                camera(1, 9).whole(R.state)
        finally:
            R.read.slot[:] = slot

    def test_no_kernel_of_drjit_runs_in_a_frame(self):
        def launches(renderer, **edit):
            self.adapter.place(self.carrier, EDIT, **edit)
            renderer.update(), renderer.image(4, 1)                                                     # what a scene is set up with is made by now
            self.adapter.place(self.carrier, dict(EDIT, ball=REST["ball"]), **edit)
            dr.sync_thread()
            with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
                dr.kernel_history_clear()
                renderer.update(), renderer.image(4, 1)
                return len(dr.kernel_history())
        self.assertEqual(launches(self.ours, mitsuba=False), 0)
        self.assertGreater(launches(self.theirs), 3)

    def test_a_scene_that_was_left_behind_refuses_to_be_asked(self):
        a, car, view = self.adapter, self.carrier, MeshSceneAdapter(self.scene, .5, mesh=dict(partition="atlas"))
        self.ours.update(), self.theirs.update()
        a.place(car, EDIT, mitsuba=False)
        for asked in (lambda: a.scene, lambda: view.scene, self.theirs.update, lambda: self.theirs.image(1, 0), lambda: self.groups.group_scale(torch.zeros(1, dtype=torch.long, device="cuda"), torch.full((1, 4), .5, dtype=torch.float64, device="cuda")),
                      lambda: self.renderer(tracer="mitsuba")):
            with self.assertRaisesRegex(RuntimeError, "ball, mirror.*catch_up"):
                asked()
        self.assertIs(a.mitsuba_scene, self.scene)
        self.ours.update(), self.ours.image(1, 0, adapter=view)                                         # the kernels need nothing of it
        kernels, (o, d) = sk.KernelScene(a, car), rays(self.scene, 20000, 3)
        near = lambda t: t.clamp_max(100.)                                                             # (a ray that meets nothing: infinity, and 1e30)
        off = lambda kernels: float(((near(self.scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d))).t.torch()) - near(kernels.meets(o, d)[1][:, 0])).abs() > 1e-3).double().mean())
        self.assertGreater(off(kernels), .02)                                                                  # .. which does stand where it was
        self.assertTrue(view.catch_up())                                                                # (whichever adapter of the scene is asked)
        self.assertFalse(a.behind or view.behind or a.catch_up())
        self.assertLess(off(kernels), 1e-3)
        self.assertGreater(float(self.theirs.image(1, 0)[0].mean()), 0.)
        a.place(car, dict(ball=EDIT["ball"]), mitsuba=False)                                            # a later edit brings up what an earlier one left
        a.place(car, dict(mirror=REST["mirror"]))
        self.assertFalse(a.behind)
        self.assertLess(off(sk.KernelScene(a, car)), 1e-3)
        for name in ("wall", "nobody"):                                                                 # a rectangle, and no surface at all
            with self.assertRaises(KeyError):
                a.place(car, {name: np.eye(4)}, mitsuba=False)
        self.assertFalse(a.behind)

    def test_edits_of_a_light_and_of_the_sensor_are_seen(self):
        """No pose of the carrier shows them. The former path asks Mitsuba at every launch; the kernels' tables are read again when a value of Mitsuba's was replaced."""
        R, S = self.ours, self.theirs
        params, sensor, key = mi.traverse(self.scene), mi.traverse(self.adapter.sensor), "lamp.emitter.radiance.value"
        color, here = mi.Color3f(params[key]), mi.Transform4f(sensor["to_world"])
        light = lambda renderer: (renderer.update(), renderer.image(16, 5)[1])[1]
        first, scene = light(R), R.tracer
        self.assertFalse(scene.lights_edited())
        self.assertIs(R.tracer, scene)
        try:
            params[key] = 3 * color
            params.update()
            bright = light(R)
            self.assertIsNot(R.tracer, scene)
            self.assertTrue(R.chains.scene is R.tracer and R.points.scene is R.tracer and R.on_kernels)
            here_, there = self.images(R, 8, 16), self.images(S, 8, 16)
            for part in ("L1", "H"):
                more, z = float(bright[part].mean() / first[part].mean()), float(apart(here_[part].mean(1), there[part].mean(1)))
                print(f"{part} with the lamp three times as bright: {more:.3f} of what it was; against Mitsuba's {float(here_[part].mean() / there[part].mean()):.4f}, z {z:+.2f}")
                self.assertGreater(more, 1.3, part)                                                     # 1.65, 1.44
                self.assertLess(abs(z), 4., part)
            params[key] = color
            params.update()
            torch.testing.assert_close(light(R)["L1"], first["L1"], rtol=1e-6, atol=1e-9)
            # the view
            sensor["to_world"] = mi.Transform4f(mi.ScalarTransform4f.look_at(origin=[-3.4, -2.8, 2.6], target=[0, 0, .5], up=[0, 0, 1]))
            sensor.update()
            turned, other = R.image(16, 5)[1]["L1"], S.image(16, 5)[1]["L1"]
            blocks = lambda x: x.view(64, 96, 3).sum(2).view(8, 8, 12, 8).mean((1, 3))
            apart_ = lambda x, y: float((blocks(x) - blocks(y)).norm() / blocks(y).norm())
            print(f"the moved sensor: blocks of L1 {apart_(turned, other):.3f} off Mitsuba's, {apart_(first['L1'], other):.3f} off with the former view")
            self.assertLess(apart_(turned, other), .1)
            self.assertGreater(apart_(first["L1"], other), .3)
            torch.testing.assert_close(kc._lens(self.adapter), kc._lens(MeshSceneAdapter(self.scene, .5, mesh=dict(partition="atlas"))))
            # another sensor in the place of the first
            kept, self.adapter.sensor = self.adapter.sensor, mi.load_dict(dict(type="perspective", fov=45, to_world=mi.ScalarTransform4f.look_at(origin=[.4, -4.2, 1.9], target=[-.4, 0, .8], up=[0, 0, 1]),
                                                                               film=dict(type="hdrfilm", width=96, height=64, rfilter=dict(type="box"))))
            try:
                new, there = R.image(16, 5)[1]["L1"], S.image(16, 5)[1]["L1"]
            finally:
                self.adapter.sensor = kept
            print(f"another sensor: blocks of L1 {apart_(new, there):.3f} off Mitsuba's, {apart_(turned, there):.3f} off with the former one")
            self.assertLess(apart_(new, there), .1)
            self.assertGreater(apart_(turned, there), .3)
        finally:
            params[key], sensor["to_world"] = color, here
            params.update(), sensor.update()
        torch.testing.assert_close(light(R)["L1"], first["L1"], rtol=1e-6, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
