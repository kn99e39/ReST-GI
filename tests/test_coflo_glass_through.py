"""Seeing through dielectric objects in the second-hit readout (TransportCamera(glass_through=True)): a box of diffuse walls with a lamp and a thin
glass dome over a cube, against paths that find the lamp by chance."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import drjit as dr
    import mitsuba as mi
    from coflo.geometry.convex import Rigid
    from coflo.geometry.mesh_domain import isolated_scene
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.materials.dielectric import PhysK
    from coflo.physical.interop import release_device_memory, rng, to_torch_rgb
    from coflo.physical.optical_scene import OpticalSceneAdapter
    from coflo.physical.response_sampling import point_response
    from coflo.physical.scene_kernel import KernelScene
    from coflo.physical.tracing import among, dielectric_specs
    from coflo.rendering.kernel_camera import KernelCamera
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.transport.compose import coflo_response, explicit_orders
    from coflo.transport.domain import DielectricOperator
    from coflo.transport.operator import AngularCompiler, SpatialWeights
    from tests.test_coflo_mesh_domain import ball

ALBEDO, SIZE = .3, 48


def dome(outer, inner, nu=96, nv=65):
    """Closed thin hemispherical shell: the sphere's upper half on the outer radius, its lower half folded up onto the inner one."""
    V, F, n = ball(nu, nv)
    down = n[:, 2] < -1e-9
    V = np.where(down[:, None], inner * n * [1, 1, -1], outer * n)
    return np.round(V, 9) + 0., F


def by_surfaces(a, spp, seed, most, batch=1024):
    """[most + 1, pixels, 3]: radiance by the number of scattering events that do not lie on glass. Every direction is drawn from the response and the lamp is
    met by chance, so nothing is shared with the camera under test."""
    pixels = SIZE * SIZE
    acc = [dr.zeros(mi.Float64, (most + 1) * pixels) for _ in range(3)]
    ctx, glass = mi.BSDFContext(), dielectric_specs(a)
    for b in range(spp // batch):
        ray, pixel = a.rays(seed + b, batch)
        gen = rng(dr.width(pixel), seed * 31 + b)
        ray, beta, count, active = mi.Ray3f(ray), mi.Color3f(1.), mi.UInt32(0), mi.Bool(True)
        for _ in range(60):
            si = a.scene.ray_intersect(ray, active)
            active &= si.is_valid()
            em = si.emitter(a.scene, active)
            lit = active & dr.neq(em, None)
            value = beta * em.eval(si, lit)
            for c in range(3):
                dr.scatter_reduce(dr.ReduceOp.Add, acc[c], mi.Float64(value[c]), count * pixels + pixel, lit)
            active &= ~lit
            count = dr.select(active & ~among(a.shape_index(si), glass), count + 1, count)
            active &= count <= most
            bs, w = si.bsdf().sample(ctx, si, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()), active)
            active &= dr.max(w) > 0
            beta = dr.select(active, beta * w, beta)
            ray = si.spawn_ray(si.to_world(bs.wo))
            dr.eval(ray, beta, count, active, gen.state, *acc)
            if not dr.any(active):
                break
    return torch.stack([x.torch() for x in acc], -1).view(most + 1, pixels, 3) / (spp // batch * batch)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba required")
class TestGlassThrough(unittest.TestCase):
    @staticmethod
    def room(path, albedo=ALBEDO):
        """The box with the lamp, the cube and the dome of the mesh ``path``."""
        T = mi.ScalarTransform4f
        grey = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [albedo] * 3}}
        black = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.] * 3}}
        return mi.load_dict({"type": "scene", "sensor": {"type": "perspective", "fov": 60, "film": {"type": "hdrfilm", "width": SIZE, "height": SIZE},
                                                          "to_world": T.look_at([0, -.95, .2], [0, 0, -.75], [0, 0, 1])},
            **{f"wall{k}": {"type": "rectangle", "to_world": T.rotate(axis, angle).translate([0, 0, -1]), "bsdf": grey}
               for k, (axis, angle) in enumerate([([1, 0, 0], 0), ([1, 0, 0], 90), ([1, 0, 0], 180), ([1, 0, 0], 270),
                                                  ([0, 1, 0], 90), ([0, 1, 0], 270)])},
            "lamp": {"type": "rectangle", "to_world": T.translate([.2, .1, .99]).rotate([1, 0, 0], 180).scale(.4),
                     "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.] * 3}}, "bsdf": black},
            "cube": {"type": "cube", "to_world": T.translate([0, 0, -.84]).rotate([0, 0, 1], 30).scale(.15), "bsdf": grey},
            "glass": {"type": "ply", "filename": path, "face_normals": True, "bsdf": {"type": "roughdielectric", "alpha": .01, "int_ior": 1.5, "ext_ior": 1.}}})

    @classmethod
    def setUpClass(cls):
        V, F = dome(.5, .47)
        cls.folder = tempfile.mkdtemp()
        path = os.path.join(cls.folder, "glass.ply")
        isolated_scene(V + np.array([0, 0, -.995]), F).shapes()[0].write_ply(path)
        scene = cls.room(path)
        cls.path = path
        cls.a = a = OpticalSceneAdapter(scene, .35, dielectrics=dict(glass=dict(ior=1.5, alpha=.01, max_internal=128)))
        cls.car = car = SurfaceCarrier(a.specs, device="cuda")
        cls.glass = next(i for i, s in enumerate(a.specs) if s.shape_id == "glass")
        cls.truth = [by_surfaces(a, 2048, 100 * h, 8) for h in (1, 2)]
        hits = mi.Float(dr.select(dr.eq(a.shape_index(a.scene.ray_intersect((rays := a.rays(3, 64))[0])), cls.glass), 1., 0.))
        seen = dr.zeros(mi.Float, SIZE * SIZE)
        dr.scatter_reduce(dr.ReduceOp.Add, seen, hits, rays[1])
        share = seen.torch() / 64
        cls.behind, cls.beside = share > .99, share == 0

    def rows(self, image, truth):
        """Per region (pixels behind the glass, pixels beside it): ratio of the mean, and relative L2 of 4 x 4 pixel blocks."""
        out = {}
        for name, on in (("behind", self.behind), ("beside", self.beside)):
            blocks = lambda x: torch.nn.functional.avg_pool2d((x * on[:, None]).mean(1).view(1, 1, SIZE, SIZE), 4)
            out[name] = (float(image[on].mean() / truth[on].mean()), float((blocks(image) - blocks(truth)).norm() / blocks(truth).norm()))
        return out

    def test_the_cameras_part(self):
        """EMIT and L1 hold the light with no and with one scattering event outside the glass, at every pixel."""
        self.assertGreater(int(self.behind.sum()), 300)
        self.assertGreater(int(self.beside.sum()), 300)
        base, samples = TransportCamera(self.a, self.car, 1024, seed=4, batch=128, glass_through=True).trace()
        truth, noise = (self.truth[0] + self.truth[1]) / 2, self.rows(self.truth[0][1], self.truth[1][1])
        got = self.rows(base["L1"], truth[1])
        print("light scattered once: camera over truth and distance of blocks", got, "halves of the truth", noise)
        for name in got:
            self.assertLess(abs(got[name][0] - 1), .01 + abs(noise[name][0] - 1), name)
            self.assertLess(got[name][1], .02 + noise[name][1], name)
        a, b = base["EMIT"][self.behind].mean(), truth[0][self.behind].mean()       # the lamp mirrored in the dome
        print("emitters seen: camera", float(a), "truth", float(b), "beside", float(base["EMIT"][self.beside].mean()), "open", float(base["open"].mean()))
        self.assertGreater(float(b), 0)
        self.assertLess(abs(float(a / b) - 1), .05)
        self.assertEqual(float(base["EMIT"][self.beside].abs().max()), 0.)
        self.assertLess(float(base["open"].mean()), 1e-3)
        self.assertFalse(bool((samples["surface"] == self.glass).any()))

    def test_the_kernels_camera_sees_what_both_walls_mirror(self):
        """Everything black but the glass: what is left is the lamp in the two walls of the dome. The camera in kernels goes both ways at either wall: its image is the path-traced one, and a sample of it is not one in
        twenty-five that finds a lamp."""
        a = OpticalSceneAdapter(self.room(self.path, 0.), .35, dielectrics=dict(glass=dict(ior=1.5, alpha=.01, max_internal=128)))
        car = SurfaceCarrier(a.specs, device="cuda")
        kernels = KernelScene(a, car)
        glass = torch.tensor([x.shape_id == "glass" for x in a.specs], dtype=torch.int32, device="cuda")
        with mock.patch.object(KernelCamera, "_narrow", lambda camera, min_lobe: glass):                    # (paths go on at the glass, as a renderer's chains say it)
            seen = [KernelCamera(a, car, 256, seed=seed, scene=kernels, batch=64).trace_first(max_delta=62)[0] for seed in range(4, 12)]
        images = torch.stack([base["EMIT"] + base["L1"] for base in seen])
        halves = [by_surfaces(a, 2048, 100 * h, 1)[0] for h in (3, 4)]
        truth, on = sum(halves) / 2, self.behind
        light = float(images.mean(0)[on].mean() / truth[on].mean())
        scatter = float((images[:, on].var(0).mean() * 256).sqrt() / truth[on].mean())                    # of one sample, in the mean
        by_chance = float(((halves[0] - halves[1])[on].square().mean() / 2 * 2048).sqrt() / truth[on].mean())
        print(f"the lamp in the dome: {light:.4f} of the traced light; a sample's standard deviation {scatter:.2f} of the mean, of a path that draws one way {by_chance:.2f}")
        self.assertLess(abs(light - 1), .02)
        self.assertLess(scatter, .5 * by_chance)

    def test_the_whole_image(self):
        """With the states read behind the glass the image is the path-traced one."""
        a, car = self.a, self.car
        group = torch.where(car.patch_surface == self.glass, -1, 0)
        scale = lambda patch, q: (group[patch], torch.ones(len(patch), 3, dtype=torch.float64, device="cuda"))
        r = point_response(a, car, int(torch.nonzero(group == 0)[0, 0]), [.5] * 4, [1.] * 3, seed=3)
        ops = {0: AngularCompiler(car.nz, car.nphi, 7, 11).compile([r], 1024, seed=5)}
        spatial = lambda: SpatialWeights(car, 7, 5, scale, per_node=64, seed=2)
        dom = a.domain("glass")
        kw = dict(launches=2, packets=1 << 20, seed=100, medium=[DielectricOperator(car, self.glass, dom, Rigid(device="cuda"), PhysK(dom), max_internal_hits=128)])
        cams = {name: TransportCamera(a, car, spp, seed=4, batch=64, glass_through=name == "through") for name, spp in (("through", 256), ("excursion as x1", 64))}
        traced = {k: c.trace() for k, c in cams.items()}
        total = {k: b["EMIT"] + b["L1"] + b["L2"] for k, (b, _) in traced.items()}
        kept = []

        def add(f):
            for k, c in cams.items():
                total[k] += c.read(traced[k][1], f)

        def emit(name, f):
            if name == "single":
                kept.append(f)
                add(f)

        coflo_response(a, car, ops, spatial(), emit, **kw)
        for _, f in explicit_orders(a, car, ops, spatial(), kept.pop(), 2, 10, **kw):
            add(f)
        release_device_memory()
        truth, noise = (self.truth[0] + self.truth[1]).sum(0) / 2, self.rows(self.truth[0].sum(0), self.truth[1].sum(0))
        got = {k: self.rows(x, truth) for k, x in total.items()}
        print("whole image: over truth and distance of blocks", got, "halves of the truth", noise)
        for name in noise:
            self.assertLess(abs(got["through"][name][0] - 1), .02, name)
            self.assertLess(got["through"][name][1], .03 + noise[name][1], name)


if __name__ == "__main__":
    unittest.main()
