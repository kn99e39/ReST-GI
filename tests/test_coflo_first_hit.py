"""First-hit readout of the canonical camera (coflo.rendering.transport_camera.TransportCamera.trace_first): which
light paths the camera owns, and that a camera-side delta chain carries its throughput to the read point."""
import math
import unittest

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.field import FunctionalField

T = mi.ScalarTransform4f
REFLECTANCE, RADIANCE = .8, 5.


def room(floor, size=32, back=None):
    """A closed 2 m room seen from above: every camera ray meets the floor first. back: BSDF of the back wall."""
    grey = dict(type="diffuse", reflectance=dict(type="rgb", value=[.5, .5, .5]))
    wall = lambda m, bsdf=None: dict(type="rectangle", to_world=m, bsdf=bsdf or grey)
    return mi.load_dict(dict(
        type="scene",
        floor=dict(type="rectangle", to_world=T.scale([1, 1, 1]), bsdf=floor),
        ceiling=wall(T.translate([0, 0, 2]) @ T.rotate([1, 0, 0], 180)),
        back=wall(T.translate([0, 1, 1]) @ T.rotate([1, 0, 0], 90), back), front=wall(T.translate([0, -1, 1]) @ T.rotate([1, 0, 0], -90)),
        left=wall(T.translate([-1, 0, 1]) @ T.rotate([0, 1, 0], 90)), right=wall(T.translate([1, 0, 1]) @ T.rotate([0, 1, 0], -90)),
        light=dict(type="rectangle", to_world=T.translate([.2, .1, 1.98]) @ T.rotate([1, 0, 0], 180) @ T.scale([.3, .3, 1]),
                   bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[0, 0, 0])),
                   emitter=dict(type="area", radiance=dict(type="rgb", value=RADIANCE))),
        sensor=dict(type="perspective", fov=40, to_world=T.look_at(origin=[.1, -.2, 1.7], target=[0, 0, 0], up=[0, 1, 0]),
                    film=dict(type="hdrfilm", width=size, height=size, rfilter=dict(type="box")))))


def passes(scene, depth, spp=2048):
    """Path-traced mean image [pixels, 3] with paths of at most ``depth`` vertices after the camera."""
    integrator = mi.load_dict(dict(type="path", max_depth=depth, rr_depth=100))
    acc = sum(np.asarray(mi.render(scene, integrator=integrator, spp=16, seed=k), np.float64) for k in range(spp // 16))
    return (acc / (spp // 16)).reshape(-1, 3)


def uniform_state(car):
    """An outgoing state whose radiance is one everywhere."""
    out = FunctionalField(car, 5, 11)
    measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(-1, 1, 1).float()
    out.values.view(car.NP * car.NB, -1, 3)[:] = out._node_volume.float()[None, :, None] * measure
    return out


MIRROR = dict(type="conductor", specular_reflectance=dict(type="rgb", value=[REFLECTANCE] * 3))
DIFFUSE = dict(type="diffuse", reflectance=dict(type="rgb", value=[.6, .6, .6]))
COAT = dict(type="roughplastic", distribution="beckmann", alpha=.01, int_ior=1.5, diffuse_reflectance=dict(type="rgb", value=[.6, .1, .05]))    # car paint
gloss = lambda alpha: dict(type="roughconductor", alpha=alpha, distribution="ggx", specular_reflectance=dict(type="rgb", value=[REFLECTANCE] * 3))


class FirstHitReadout(unittest.TestCase):
    def camera(self, floor, spp=256):
        scene = room(floor)
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        cam = TransportCamera(adapter, car, spp, seed=7)
        base, samples = cam.trace_first()
        return scene, car, cam, {k: v.cpu().numpy() for k, v in base.items()}, samples

    def test_a_diffuse_first_hit_is_read_there_and_the_camera_owns_the_direct_light_only(self):
        scene, car, cam, base, samples = self.camera(DIFFUSE)
        self.assertEqual(len(samples["pixel"]), cam.pixels * cam.spp)           # every sample is read at its first hit
        torch.testing.assert_close(samples["weight"], torch.ones_like(samples["weight"]))
        self.assertEqual(float(base["open"].max()), 0.)
        h = cam.read(samples, uniform_state(car)).cpu().numpy()
        np.testing.assert_allclose(h, 1., rtol=1e-4)                            # the state's radiance, once
        reference = passes(scene, 2)                                            # emitters and direct light
        self.assertLess(abs((base["EMIT"] + base["L1"]).mean() / reference.mean() - 1), .02)

    def test_the_camera_keeps_the_material_of_its_read_points(self):
        # a textured floor: the scale of a read point is the texture there
        rng = np.random.default_rng(5)
        texture = dict(type="bitmap", bitmap=mi.Bitmap(rng.uniform(.2, .8, (8, 8, 3)).astype(np.float32)), filter_type="nearest", raw=True)
        scene = room(dict(type="diffuse", reflectance=texture))
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        groups = MaterialGroups(adapter, car)
        self.assertTrue(bool(groups.textured.any()))
        cam = TransportCamera(adapter, car, 16, seed=7, material=groups.at_hit)
        _, samples = cam.trace_first()
        group, scale = samples["material"]
        self.assertEqual(len(group), cam.pixels * cam.spp)
        # the same values as the lookup from the addresses of the records (one more ray a record)
        patch, _, q, _ = car.address(samples["surface"], samples["point"], samples["direction"], samples["prim"])
        group_a, scale_a = groups.group_scale(patch, q)
        self.assertTrue(bool((group == group_a).all()))
        self.assertLess(float(((scale - scale_a).abs().max(1).values > 1e-4).double().mean()), 2e-3)    # texel borders
        self.assertGreater(float(scale.std()), .05)

        class State:                                    # a read state that returns what it was given
            def __init__(self, takes):
                self.reads_material, self.seen = takes, None

            def radiance(self, patch, bins, q, material=None):
                self.seen = material
                return torch.ones(len(patch), 3, dtype=torch.float64, device=patch.device) * (1. if material is None else material[1])

        taking, plain = State(True), State(False)
        h = cam.read(samples, taking)
        expected = torch.zeros(cam.pixels, 3, dtype=torch.float64, device="cuda").index_add_(0, samples["pixel"], scale) / cam.spp
        torch.testing.assert_close(h, expected)
        torch.testing.assert_close(cam.read(samples, plain), torch.ones_like(h))
        self.assertIsNone(plain.seen)                   # a state that does not take the material is read as before
        # without the function the records hold no material and the read state looks it up itself
        _, bare = TransportCamera(adapter, car, 16, seed=7).trace_first()
        self.assertIsNone(bare["material"])
        cam.read(bare, taking)
        self.assertIsNone(taking.seen)

    def test_fewer_reads_than_samples_keep_both_parts_of_the_image(self):
        for floor, scale in ((DIFFUSE, 1.), (MIRROR, REFLECTANCE)):
            scene = room(floor)
            adapter = MeshSceneAdapter(scene, .5)
            car = SurfaceCarrier(adapter.specs, device="cuda")
            cam = TransportCamera(adapter, car, 64, seed=7)
            full, all_samples = cam.trace_first()
            base, samples = cam.trace_first(reads=2)
            self.assertEqual(samples["count"], 2)
            self.assertLessEqual(len(samples["pixel"]), cam.pixels * 2)
            self.assertGreater(len(all_samples["pixel"]), 16 * len(samples["pixel"]))
            # the read: the mean over the samples that have a record (a unit state reads as the chain's throughput,
            # less the chains that end on the light)
            h = cam.read(samples, uniform_state(car)).cpu().numpy()
            h_all = cam.read(all_samples, uniform_state(car)).cpu().numpy()
            self.assertLessEqual(float(h.max()), scale * (1 + 1e-4))
            self.assertLess(abs(h.mean() / h_all.mean() - 1), .01)
            # the camera's own part still takes every sample
            low, low_all = (base["EMIT"] + base["L1"]).cpu().numpy(), (full["EMIT"] + full["L1"]).cpu().numpy()
            self.assertLess(abs(low.mean() / low_all.mean() - 1), .02)
            reference = passes(scene, 2 if floor is DIFFUSE else 3)
            self.assertLess(abs(low.mean() / reference.mean() - 1), .03)

    def test_a_mirror_first_hit_is_continued_to_the_surface_it_shows(self):
        scene, car, cam, base, samples = self.camera(MIRROR)
        self.assertEqual(float(base["open"].max()), 0.)
        floor = [s.shape_id for s in cam.a.specs].index("floor")
        self.assertFalse(bool((samples["surface"] == floor).any()))             # nothing is read on the mirror
        torch.testing.assert_close(samples["weight"], torch.full_like(samples["weight"], REFLECTANCE))
        h = cam.read(samples, uniform_state(car)).cpu().numpy()
        # every chain ends on a surface that is read or on the light, never on both
        np.testing.assert_allclose(h / REFLECTANCE + base["EMIT"] / (REFLECTANCE * RADIANCE), 1., rtol=1e-4)
        # the camera's part: the light seen in the mirror and the direct light on the surfaces seen in the mirror
        reference = passes(scene, 3)
        self.assertLess(abs((base["EMIT"] + base["L1"]).mean() / reference.mean() - 1), .02)

    def test_lobe_half_angles_order_the_responses_by_their_width(self):
        from coflo.physical.response_sampling import lobe_half_angles
        angle = {}
        for name, floor in (("mirror", MIRROR), ("diffuse", DIFFUSE), ("ggx_0.05", gloss(.05)), ("ggx_0.40", gloss(.40))):
            adapter = MeshSceneAdapter(room(floor), .5)
            car = SurfaceCarrier(adapter.specs, device="cuda")
            angle[name] = float(lobe_half_angles(adapter, car)[[s.shape_id for s in adapter.specs].index("floor")])
        self.assertLess(angle["mirror"], 1e-3)
        self.assertAlmostEqual(angle["diffuse"], math.pi / 4, delta=.05)
        self.assertLess(angle["ggx_0.05"], math.radians(22.5) / 2)
        self.assertGreater(angle["ggx_0.40"], math.radians(22.5))

    def test_a_narrow_lobe_is_continued_and_its_direct_light_stays_with_the_camera(self):
        scene = room(gloss(.05))
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        cam = TransportCamera(adapter, car, 256, seed=7)
        base, samples = cam.trace_first()                                       # the default: one direction bin
        base = {k: v.cpu().numpy() for k, v in base.items()}
        floor = [s.shape_id for s in adapter.specs].index("floor")
        self.assertFalse(bool((samples["surface"] == floor).any()))             # nothing is read on the glossy floor
        # the camera's part: direct light on the floor and on the surfaces its lobe reaches; the light met by the lobe
        # itself is the floor's direct light and is counted once (path tracer: at most three vertices)
        reference = passes(scene, 3)
        self.assertLess(abs((base["EMIT"] + base["L1"]).mean() / reference.mean() - 1), .03)
        # the default is one direction bin of the carrier (22.5 degrees at 16 azimuth bins)
        _, explicit = cam.trace_first(min_lobe=math.radians(22.5))
        self.assertEqual(len(explicit["pixel"]), len(samples["pixel"]))
        # with min_lobe=None the floor is read at the hit
        _, plain = cam.trace_first(min_lobe=None)
        self.assertTrue(bool((plain["surface"] == floor).all()))

    def own_part(self, adapter, car, spp, seed, stratified=True, shared=True, sequence=None, batch=16):
        cam = TransportCamera(adapter, car, spp, seed=seed, batch=batch, sequence=sequence)
        cam.stratified_light, cam.shared_light = stratified, shared
        base, _ = cam.trace_first()
        return (base["EMIT"] + base["L1"]).mean(-1).cpu().numpy()

    def test_stratified_light_samples_keep_the_direct_light_and_lower_its_noise(self):
        scene = room(DIFFUSE)
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        reference = passes(scene, 2, 4096).mean(-1)
        noise = lambda image: float(np.sqrt(((image - reference) ** 2).mean()) / reference.mean())
        plain, even = (self.own_part(adapter, car, 64, 11, stratified=s) for s in (False, True))
        self.assertLess(abs(even.mean() / reference.mean() - 1), .003)
        self.assertLess(noise(even), .4 * noise(plain))
        # four cameras of 16 samples that share the sequences are as good as one camera of 64; independent ones
        # are not
        parts = lambda shared: sum(self.own_part(adapter, car, 16, 20 + k, sequence=(5, 16 * k) if shared else None) for k in range(4)) / 4
        self.assertLess(noise(parts(True)), 1.5 * noise(even))
        self.assertGreater(noise(parts(False)), 1.5 * noise(parts(True)))

    def test_a_sharp_coat_on_a_diffuse_base_shows_the_emitter(self):
        """Car paint is read at the hit (its lobe is that of the base) and its direct light is found by directions of the coat too."""
        from coflo.physical.response_sampling import scene_coats, scene_lobes
        scene = room(COAT)
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        floor = [s.shape_id for s in adapter.specs].index("floor")
        share, lobe = float(scene_coats(adapter, car)[floor]), float(scene_lobes(adapter, car)[floor])
        print("coat of the paint: %.3f of its flux, half-angle of its lobe %.1f degrees" % (share, math.degrees(lobe)))
        self.assertGreater(share, .1)
        self.assertGreater(lobe, 2 * math.pi / car.nphi)                             # not a narrow lobe
        self.assertLess(float(scene_coats(adapter, car)[1 - floor if floor < 2 else 0].abs()), .02)
        reference = passes(scene, 2, 4096).mean(-1)
        many = self.own_part(adapter, car, 4096, 3)
        noise = lambda image: float(np.sqrt(((image - reference) ** 2).mean()) / reference.mean())
        few = {s: self.own_part(adapter, car, 64, 11, shared=s) for s in (False, True)}
        print("first hit: over the path tracer %.4f, distance %.4f, noise at 64 samples: next-event estimate %.3f, both %.3f"
              % (many.mean() / reference.mean(), noise(many), noise(few[False]), noise(few[True])))
        self.assertLess(abs(many.mean() / reference.mean() - 1), .01)
        self.assertLess(noise(few[True]), .6 * noise(few[False]))
        _, samples = TransportCamera(adapter, car, 64, seed=3).trace_first()
        self.assertTrue(bool((samples["surface"] == floor).all()))
        self.assertEqual(len(samples["pixel"]), 64 * 32 * 32)

    def test_a_narrow_lobe_shares_the_emitter_with_its_continuation(self):
        scene = room(gloss(.05))
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        reference = passes(scene, 3, 4096).mean(-1)
        alone, shared = (self.own_part(adapter, car, 4096, 3, shared=s) for s in (False, True))
        self.assertLess(abs(shared.mean() / alone.mean() - 1), .005)             # the same expectation
        self.assertLess(abs(shared.mean() / reference.mean() - 1), .01)
        noise = lambda image: float(np.sqrt(((image - shared) ** 2).mean()) / shared.mean())
        few = {s: self.own_part(adapter, car, 64, 11, shared=s) for s in (False, True)}
        self.assertLess(noise(few[True]), .9 * noise(few[False]))
        # without stratified numbers the next-event estimate alone is far noisier than the shared one
        loose = {s: self.own_part(adapter, car, 64, 11, stratified=False, shared=s) for s in (False, True)}
        self.assertLess(noise(loose[True]), .7 * noise(loose[False]))
        self.assertLess(noise(few[True]), .5 * noise(loose[True]))


def both_ways(adapter, car, spp, seed, state, **options):
    """A first-hit pass depth by depth, then as one recorded loop: (sums, samples, H, recordings of the depth body)
    of each. The pass depth by depth comes first: it tells the carrier that the paths go past their first depth."""
    out = []
    keep, hit = TransportCamera.depth_loop, TransportCamera._carrier_hit
    try:
        for loop in (False, True):
            calls = []
            TransportCamera.depth_loop = loop
            TransportCamera._carrier_hit = lambda self, *a, **k: (calls.append(1), hit(self, *a, **k))[1]
            cam = TransportCamera(adapter, car, spp, seed, **options)
            base, samples = cam.trace_first()
            out.append((base, samples, cam.read(samples, state), len(calls)))
    finally:
        TransportCamera.depth_loop, TransportCamera._carrier_hit = keep, hit
    return out


def assert_same_pass(case, plain, loop, batches):
    """The loop records its body once a batch and gives what the depths give (to the rounding of another kernel)."""
    case.assertEqual(loop[3], batches)
    case.assertGreater(plain[3], batches)
    for k in plain[0]:
        torch.testing.assert_close(loop[0][k], plain[0][k], rtol=1e-4, atol=1e-5)
    a, b = plain[1], loop[1]
    case.assertEqual(len(a["surface"]), len(b["surface"]))
    for name in ("surface", "on_medium"):
        case.assertEqual(int(a[name].sum()), int(b[name].sum()))
    for name in ("point", "direction", "weight"):
        torch.testing.assert_close(a[name].sum(0), b[name].sum(0), rtol=1e-4, atol=1e-2)
    torch.testing.assert_close(loop[2], plain[2], rtol=1e-4, atol=1e-5)


class DepthsAsOneLoop(unittest.TestCase):
    def test_a_mirror_and_a_narrow_lobe_in_one_recorded_loop(self):
        for floor in (MIRROR, gloss(.05), COAT):
            scene = room(floor)
            adapter = MeshSceneAdapter(scene, .5)
            car = SurfaceCarrier(adapter.specs, device="cuda")
            plain, loop = both_ways(adapter, car, 64, 7, uniform_state(car), batch=16)
            self.assertGreater(car.__dict__["_first_hit_responses"]["depths"], 1)
            assert_same_pass(self, plain, loop, 4)
            if floor is MIRROR:
                self.assertGreater(float(loop[0]["EMIT"].mean()), 0.)             # the light is seen in the floor
            self.assertGreater(float(loop[0]["L1"].mean()), 0.)
            # fewer reads than samples: the later batches keep no records
            cam = TransportCamera(adapter, car, 64, 7, batch=16)
            base, samples = cam.trace_first(reads=16)
            self.assertEqual(samples["count"], 16)
            torch.testing.assert_close(base["EMIT"], loop[0]["EMIT"], rtol=1e-4, atol=1e-5)

    def test_a_scene_whose_paths_end_at_the_first_hit_keeps_the_depths(self):
        scene = room(DIFFUSE)
        adapter = MeshSceneAdapter(scene, .5)
        car = SurfaceCarrier(adapter.specs, device="cuda")
        cam = TransportCamera(adapter, car, 32, 7, batch=16)
        cam.trace_first()
        self.assertEqual(car.__dict__["_first_hit_responses"]["depths"], 1)
        self.assertFalse(cam._loops(None, 8))


class SecondHitDeltaLight(unittest.TestCase):
    """The second-hit camera owns the paths of up to two scattering events before the light (EMIT, L1, L2). Where one
    of them is a delta event the next-event estimate is zero and the delta direction is followed to the light."""

    def low(self, scene, spp=256):
        adapter = MeshSceneAdapter(scene, .5)
        cam = TransportCamera(adapter, SurfaceCarrier(adapter.specs, device="cuda"), spp, seed=7)
        base, _ = cam.trace()
        return sum(base[k].cpu().numpy() for k in ("EMIT", "L1", "L2"))

    def test_a_mirror_at_the_first_hit_shows_the_light(self):
        scene = room(MIRROR)
        self.assertLess(abs(self.low(scene).mean() / passes(scene, 3).mean() - 1), .03)

    def test_a_mirror_at_the_second_hit_sends_the_direct_light_on(self):
        scene = room(DIFFUSE, back=MIRROR)
        with_mirror, reference = self.low(scene), passes(scene, 3)
        self.assertLess(abs(with_mirror.mean() / reference.mean() - 1), .03)
        plain = room(DIFFUSE)                                                    # how much the mirror adds: the test's reach
        self.assertGreater(reference.mean() / passes(plain, 3).mean(), 1.05)


class SecondHitSharedLight(unittest.TestCase):
    """The second-hit camera finds the direct light at both of its hits by directions towards the emitter and by directions of the response. A sharp coat over
    a diffuse base (car paint) shows the emitter where points drawn on it hardly ever fall into the lobe."""

    def part(self, scene, spp, seed, both):
        adapter = MeshSceneAdapter(scene, .5)
        cam = TransportCamera(adapter, SurfaceCarrier(adapter.specs, device="cuda"), spp, seed=seed, batch=64)
        cam.shared_light = both
        base, _ = cam.trace()
        return {k: base[k].mean(-1).cpu().numpy() for k in ("EMIT", "L1", "L2")}

    def compare(self, scene, name, most):
        """Buffer ``name`` with both kinds of directions against the path tracer, and its noise at 64 samples against that of the next-event estimate alone."""
        fine = [passes(scene, d, 4096).mean(-1) for d in ((1, 2) if name == "L1" else (2, 3))]
        reference = fine[1] - fine[0]
        many = self.part(scene, 4096, 3, True)[name]
        noise = lambda image: float(np.sqrt(((image - reference) ** 2).mean()) / reference.mean())
        few = {both: noise(self.part(scene, 64, 11, both)[name]) for both in (False, True)}
        print(name, "over the path tracer %.4f, distance of pixels %.4f, noise at 64 samples: next-event estimate %.3f, both %.3f"
              % (many.mean() / reference.mean(), noise(many), few[False], few[True]))
        self.assertLess(abs(many.mean() / reference.mean() - 1), .01)
        self.assertLess(noise(many), .08)                                            # the noise of 4,096 samples on both sides
        self.assertLess(few[True], most * few[False])

    def test_a_coat_at_the_first_hit(self):
        self.compare(room(COAT), "L1", .5)

    def test_a_coat_at_the_second_hit(self):
        self.compare(room(DIFFUSE, back=COAT), "L2", .4)

    def test_a_diffuse_scene_keeps_the_next_event_estimate(self):
        self.compare(room(DIFFUSE), "L1", 1.001)


if __name__ == "__main__":
    unittest.main()
