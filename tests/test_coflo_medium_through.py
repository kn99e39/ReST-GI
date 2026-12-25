"""A reader that continues the unscattered crossing of a medium itself (TransportCamera(medium_through=True)): the
medium operator gives its application in two parts, what that reader takes from the state and what it continues, and
the camera carries the transmittance of the crossing to what lies behind the medium."""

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
    from coflo.physical.interop import index_torch, to_torch3
    from coflo.physical.optical_scene import OpticalSceneAdapter
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.transport.field import FunctionalField
    from coflo.transport.medium import AtomMediumOperator, AtomScatterKernel
    from tests.test_coflo_mesh_domain import R, ball

SIGMA, RADIANCE = (2., 4., 8.), 3.


def scene_with_ball(size=32):
    """A ball of medium in front of a wall whose left half emits and whose right half is diffuse; the camera looks
    at the wall through the ball."""
    T = mi.ScalarTransform4f
    rgb = lambda v: dict(type="rgb", value=v)
    V, F, _ = ball(96, 49)
    path = os.path.join(tempfile.mkdtemp(), "ball.ply")
    isolated_scene(V, F).shapes()[0].write_ply(path)
    half = lambda x: T.translate([x, 2, 0]) @ T.rotate([1, 0, 0], 90) @ T.scale([1.5, 3, 1])
    return mi.load_dict(dict(
        type="scene",
        sensor=dict(type="perspective", fov=35, to_world=T.look_at(origin=[0, -2, 0], target=[0, 0, 0], up=[0, 0, 1]),
                    film=dict(type="hdrfilm", width=size, height=size, rfilter=dict(type="box"))),
        lamp=dict(type="rectangle", to_world=half(-1.5), emitter=dict(type="area", radiance=rgb([RADIANCE] * 3)),
                  bsdf=dict(type="diffuse", reflectance=rgb([0, 0, 0]))),
        wall=dict(type="rectangle", to_world=half(1.5), bsdf=dict(type="diffuse", reflectance=rgb([.5, .5, .5]))),
        b=dict(type="ply", filename=path, face_normals=True, bsdf=dict(type="null"))))


def unit_state(car, patches):
    """An outgoing state whose radiance is one on the given patches (a mask over the carrier's patches) and zero on
    the others."""
    f = FunctionalField(car, 5, 11)
    measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(-1, 1, 1).float()
    f.values.view(car.NP * car.NB, -1, 3)[:] = (f._node_volume.float()[None, :, None] * measure
                                                 * patches.repeat_interleave(car.NB)[:, None, None])
    return f


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestMediumThrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = OpticalSceneAdapter(scene_with_ball(), .3, media=dict(b=dict(sigma=SIGMA, albedo=(.9, .8, .6))))
        cls.car = SurfaceCarrier(cls.adapter.specs, device="cuda")
        cls.spec = next(i for i, s in enumerate(cls.adapter.specs) if s.shape_id == "b")
        cls.on_ball = cls.car.patch_surface == cls.spec

    def test_the_two_parts_of_an_application_add_up_to_the_whole(self):
        car, a = self.car, self.adapter
        torch.manual_seed(0)
        kernel = AtomScatterKernel(nb=car.NB, hidden=32, patch_hidden=16).cuda()
        with torch.no_grad():
            for head in (kernel.patch, kernel.bin, kernel.node):
                head[-1].weight.normal_(0, .5)
        op = AtomMediumOperator(car, self.spec, kernel, np.eye(4), list(SIGMA), chunk=4096, address_product=True,
                                expected_exit=True, exit_samples=4)
        g = torch.Generator(device="cuda").manual_seed(1)
        incident = FunctionalField(car, 7, 7)
        v = incident.values.view(car.NP, -1)
        v[self.on_ball] = torch.rand(v[self.on_ball].shape, generator=g, device="cuda", dtype=v.dtype)
        run = dict(adapter=a, launches=2, packets=1 << 14, seed=3)
        whole, read, both = (FunctionalField(car, 5, 11) for _ in range(3))
        with torch.no_grad():
            op(incident, whole, **run)
            op(incident, read, **run, **op.response_options(part="read"))
            op(incident, both, **run, **op.response_options(part="read"))
            op(incident, both, **run, **op.response_options(part="continued"))
        self.assertEqual(op.response_options(part="read")["terms"], ("scattered",))
        self.assertEqual(op.response_options(part="continued")["terms"], ("ballistic",))
        self.assertEqual(op.response_options(seen=False)["exits"], 1)
        total = float(whole.values.sum())
        self.assertGreater(float(read.values.sum()), .05 * total)
        self.assertLess(float(read.values.sum()), .95 * total)
        self.assertLess(float((both.values - whole.values).abs().max()), 1e-5 * float(whole.values.abs().max()))

    def test_the_camera_carries_the_transmittance_to_what_lies_behind(self):
        """Every sample ends on the wall: the emitting half is seen with exp(-sigma chord) through the ball (EMIT), and
        a state of unit radiance on the diffuse half is read with the same weight (H); a state on the ball's own
        boundary is read at the entry point with weight one."""
        car, a = self.car, self.adapter
        spp, seed = 16, 5
        cam = TransportCamera(a, car, spp, seed, batch=spp, medium_through=True)
        base, samples = cam.trace_first()
        behind, front = unit_state(car, ~self.on_ball), unit_state(car, self.on_ball)
        H, first = cam.read(samples, behind), cam.read(samples, front)
        # the same rays, against the sphere the mesh stands for
        ray, pixel = a.rays(seed * 7919, spp)
        o, d, pix = to_torch3(ray.o), to_torch3(ray.d), index_torch(pixel)
        b = (o * d).sum(1)
        disc = b * b - ((o * o).sum(1) - R * R)
        chord = 2 * disc.clamp_min(0).sqrt()
        w = torch.exp(-torch.tensor(SIGMA, dtype=o.dtype, device=o.device) * chord[:, None])
        x_wall = o[:, 0] + d[:, 0] * (2 - o[:, 1]) / d[:, 1]
        mean = lambda v: torch.zeros(cam.pixels, 3, dtype=torch.float64, device="cuda").index_add_(0, pix, v.double()) / spp
        want_emit, want_h = mean(RADIANCE * w * (x_wall < 0)[:, None]), mean(w * (x_wall > 0)[:, None])
        want_first = mean((disc > 0).double()[:, None].expand(-1, 3))
        self.assertGreater(float((chord > .5).double().mean()), .05)           # the ball is in view
        self.assertEqual(float(base["open"].abs().max()), 0.)
        # the mesh is a 96 x 49 facet ball: its chords differ from the sphere's near the silhouette
        self.assertLess(float((base["EMIT"] - want_emit).abs().mean()), 5e-3 * RADIANCE)
        self.assertLess(float((H - want_h).abs().mean()), 5e-3)
        # on a mesh chart the node volumes above give unit radiance only approximately
        self.assertLess(float((first - want_first).abs().mean()), 3e-2)
        self.assertLess(float((base["medium_first"] - want_first).abs().mean()), 5e-3)

    def test_the_crossing_in_one_recorded_loop(self):
        """A lane that crosses the ball has two read points (the boundary, then the wall): two slots a lane."""
        from tests.test_coflo_first_hit import assert_same_pass, both_ways
        car, a = self.car, self.adapter
        plain, loop = both_ways(a, car, 32, 5, unit_state(car, ~self.on_ball), batch=8, medium_through=True)
        assert_same_pass(self, plain, loop, 4)
        self.assertGreater(int(loop[1]["on_medium"].sum()), 0)
        self.assertGreater(int((~loop[1]["on_medium"]).sum()), 0)               # and read points behind the ball
        # one slot a lane is not enough: the batch is run again with one more, and the carrier keeps the number
        car.__dict__["_first_hit_slots"] = 1
        again = both_ways(a, car, 32, 5, unit_state(car, ~self.on_ball), batch=8, medium_through=True)[1]
        self.assertEqual(car.__dict__["_first_hit_slots"], 2)
        torch.testing.assert_close(again[2], loop[2], rtol=1e-6, atol=1e-7)
        self.assertEqual(len(again[1]["surface"]), len(loop[1]["surface"]))

    def test_without_it_the_boundary_alone_is_read(self):
        car, a = self.car, self.adapter
        cam = TransportCamera(a, car, 16, 5, batch=16)
        base, samples = cam.trace_first()
        ray, pixel = a.rays(5 * 7919, 16)
        o, d = to_torch3(ray.o), to_torch3(ray.d)
        through = ((o * d).sum(1) ** 2 - ((o * o).sum(1) - R * R)) > 1e-3
        emit = torch.zeros(cam.pixels, dtype=torch.float64, device="cuda").index_add_(
            0, index_torch(pixel), through.double()) / 16
        self.assertLess(float(base["EMIT"][emit > .999].abs().max()), 1e-9)     # nothing is seen through the ball


if __name__ == "__main__":
    unittest.main()
