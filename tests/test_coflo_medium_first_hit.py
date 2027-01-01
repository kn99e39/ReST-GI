"""The first-hit renderer (FirstHitRenderer) on a scene with a medium: what its camera reads on the boundary, what it sees through the body, and that a scene without the medium's operator is refused."""
import gc
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.mesh_domain import isolated_scene                   # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups                    # noqa: E402
from coflo.physical.optical_scene import OpticalSceneAdapter            # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.physical.interop import rng, to_dr3, to_torch3, to_torch_rgb                     # noqa: E402
from coflo.physical.scene_kernel import KernelScene                     # noqa: E402
from coflo.physical.tracing import medium_walk                          # noqa: E402
from coflo.training.medium_training import atom_walks, train_node_kernel                    # noqa: E402
from coflo.transport.medium import medium_operator                      # noqa: E402
from coflo.transport.medium_factor import compiled_medium               # noqa: E402
from coflo.transport.medium_nodes import CompiledNodes                  # noqa: E402
from coflo.transport.operator import AngularCompiler, SpatialWeights    # noqa: E402
from coflo.transport.split_states import SplitField, Stood              # noqa: E402
from tests.test_coflo_mesh_domain import ball                           # noqa: E402

SIGMA, ALBEDO, SIZE = (40., 25., 15.), (.95, .8, .4), 48              # thick enough for a kernel by positions (test_coflo_mesh_domain.test_node_kernel_follows_the_physical_medium)
LINKS, TAKES = dict(eps=1., max_level=3), (.5, 2., 6.)


def scene(folder, wall, sigma=SIGMA, glass=False):
    """A ball of a medium of the refraction index of air between a lamp and the camera; behind it a wall, of this reflectance, and a small second lamp that is seen through the ball. glass: beside it a cube of rough glass."""
    T, rgb = mi.ScalarTransform4f, lambda v: dict(type="rgb", value=[float(x) for x in v])
    path = os.path.join(folder, "ball.ply")
    if not os.path.isfile(path):
        V, F, _ = ball(96, 49)
        isolated_scene(V, F).shapes()[0].write_ply(path)
    lamp = lambda at, to, size, e: dict(type="rectangle", to_world=T.look_at(origin=at, target=to, up=[0, .1, 1]) @ T.scale([size, size, 1]), emitter=dict(type="area", radiance=rgb([e] * 3)),
                                        bsdf=dict(type="diffuse", reflectance=rgb([0] * 3)))
    inside = dict(interior=dict(type="homogeneous", scale=max(sigma), sigma_t=rgb([s / max(sigma) for s in sigma]), albedo=rgb(ALBEDO)))
    more = dict(g=dict(type="cube", to_world=T.translate([.75, .3, -.1]) @ T.rotate([0, 0, 1], 25) @ T.scale(.22), bsdf=dict(type="roughdielectric", distribution="ggx", alpha=.2, int_ior=1.46, ext_ior=1.))) if glass else {}
    return mi.load_dict(dict(
        type="scene", sensor=dict(type="perspective", fov=32, to_world=T.look_at(origin=[0, -2, .2], target=[0, 0, 0], up=[0, 0, 1]), film=dict(type="hdrfilm", width=SIZE, height=SIZE, rfilter=dict(type="box"))),
        above=lamp([-.9, -.9, 1.2], [0, 0, 0], .4, 8.), behind=lamp([.1, 1.9, 0], [0, 0, 0], .12, 5.),
        wall=dict(type="rectangle", to_world=T.translate([0, 2, 0]) @ T.rotate([1, 0, 0], 90) @ T.scale([1.6, 1.6, 1]), bsdf=dict(type="twosided", bsdf=dict(type="diffuse", reflectance=rgb([wall] * 3)))),
        b=dict(type="ply", filename=path, face_normals=True, bsdf=dict(type="null"), **inside), **more))


@unittest.skipUnless(torch.cuda.is_available(), "the states live on the GPU")
class MediumFirstHitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        gc.collect()

    def made(self, wall, sigma=SIGMA, glass=False, **how):
        a = OpticalSceneAdapter(scene(self.folder, wall, sigma, glass), .3, media=dict(b=dict(sigma=sigma, albedo=ALBEDO)), dielectrics=dict(g=dict(ior=1.46, alpha=.2, sigma_a=TAKES)) if glass else None, **how)
        car = SurfaceCarrier(a.specs, device="cuda")
        spec = car.index["b"]
        groups, compiler = MaterialGroups(a, car), AngularCompiler(car.nz, car.nphi, 7, 11)
        domains = torch.tensor([name in a.boundaries for name in (x.shape_id for x in car.specs)], device="cuda")
        clear = set(groups.of_spec[domains].tolist())
        ops = {g: compiler.compile([point_response(a, car, *points[0], seed=17)], 16, seed=5) for g, points in groups.representatives(per_group=1, seed=1).items() if g not in clear}

        def group_scale(patch, q):
            group, scale = groups.group_scale(patch, q)
            return torch.where(domains[car.patch_surface[patch]], -1, group), scale
        group_scale.at_hit = groups.at_hit
        medium = medium_operator(car, spec, train_node_kernel(a, car, spec, walks=1 << 23, seed=1), torch.linalg.inv(car.rest_pose("b")), list(sigma))
        return a, car, ops, SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=2, stratified=True), medium

    def test_a_medium_between_two_lamps_is_what_volpath_renders(self):
        """The wall black: what is seen are the lamps, the light that the ball scattered (n = 1, which the state holds) and the second lamp through the ball."""
        a, car, ops, spatial, medium = self.made(0.)
        r = FirstHitRenderer(a, car, ops, spatial, None, None, medium=medium, launches=4, packets=1 << 20, links=LINKS)
        r.update()
        x, parts = r.image(256, 3)
        x = x.view(SIZE, SIZE, 3).double().cpu().numpy()
        integrator = mi.load_dict(dict(type="volpathmis", max_depth=512, rr_depth=512))
        y = np.mean([np.asarray(mi.render(a.scene, integrator=integrator, spp=512, seed=k))[..., :3] for k in range(4)], 0)
        blocks = lambda z: z.reshape(SIZE // 6, 6, SIZE // 6, 6, 3).mean((1, 3))
        b, c = blocks(x), blocks(y)
        print("light", x.mean() / y.mean(), "blocks", np.sqrt(((b - c) ** 2).mean()) / c.mean(), "H", float(parts["H"].mean()), "EMIT", float(parts["EMIT"].mean()), "L1", float(parts["L1"].mean()))
        np.savez(os.environ.get("MEDIUM_OUT", os.path.join(self.folder, "out.npz")), x=x, y=y)
        self.assertLess(abs(x.mean() / y.mean() - 1), .03)
        self.assertLess(np.sqrt(((b - c) ** 2).mean()) / c.mean(), .2)                                     # (patches three quarters of the ball's radius wide, a kernel of 8 million walks that leaves out where light came from)

    def test_walks_by_the_kernels_are_those_of_the_physical_walk(self):
        """Light followed through the body of the medium in one launch (KernelScene.wander) against tracing.medium_walk: what is left of it, where and along what it leaves, from the same entries; an opaque block stands in the ball.
        And entry atoms from the pieces of the patches: even over every patch, as many a direction bin as its projected solid angle says."""
        T = mi.ScalarTransform4f
        s = mi.traverse(scene(self.folder, .5))                                                             # (the ball's mesh is on the disk now)
        self.assertGreater(len(s.keys()), 0)
        path = os.path.join(self.folder, "ball.ply")
        sigma = (9., 6., 4.)
        world = mi.load_dict(dict(type="scene", sensor=dict(type="perspective"), b=dict(type="ply", filename=path, face_normals=True, bsdf=dict(type="null")),
                                  block=dict(type="cube", to_world=T.translate([.05, 0, .1]) @ T.scale([.12, .1, .08]), bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[.7, .5, .2])))))
        a = OpticalSceneAdapter(world, .15, media=dict(b=dict(sigma=sigma, albedo=ALBEDO)), mesh=dict(partition="atlas"))
        car = SurfaceCarrier(a.specs, device="cuda")
        kernels, spec = KernelScene(a, car), car.index["b"]
        patches, n = torch.nonzero(car.patch_surface == spec)[:, 0], 1 << 19
        runs = [atom_walks(a, car, spec, patches, torch.eye(4, dtype=torch.float64), n, torch.Generator(device="cuda").manual_seed(5), 7, kernels), None]
        j, bins, q = runs[0]["entry"]
        share = torch.bincount(bins, minlength=car.NB).double() / n
        want = car.bin_projected / car.bin_projected.sum()
        self.assertLess(float(((share - want).abs() / (want / n).sqrt()).max()), 5)
        self.assertLess(float((torch.bincount(j, minlength=len(patches)).double() * len(patches) / n - 1).abs().max()), 5 * (len(patches) / n) ** .5)
        self.assertLess(float((q.double().mean(0) - .5).abs().max()), 5 * (1 / 12 / n) ** .5)
        # the same entries by the walk of Dr.Jit
        point, _, w = car.rays(patches[j], bins, q)
        exits = {"measure": False}
        x, d, b, scattered = medium_walk(a, to_dr3(point, mi.Point3f), to_dr3(-w), rng(n, 9), mi.Bool(True), exits)
        on = scattered.torch().bool()
        there = [to_torch_rgb(b).double() * on[:, None], to_torch3(x).double(), to_torch3(d).double()]
        where, to, flux, prim = kernels.wander("b", point, -w, 11)
        here = [flux.double(), where.double(), to.double()]
        self.assertGreater(float((prim >= 0).double().mean()), .8)
        for k, name in enumerate(("light", "place", "way")):
            u, v = ((f[0] if not k else (f[0][:, :, None] * f[k][:, None]).flatten(1)) for f in (here, there))
            off = (u.mean(0) - v.mean(0)).abs() / ((u.var(0) + v.var(0)) / n).sqrt().clamp_min(1e-12)
            self.assertLess(float(off.max()), 5, name)

    def test_the_kernels_see_what_mitsuba_sees(self):
        """A thin medium, through which the wall and a lamp are seen, and beside it glass that absorbs: the parts of the image by the scene for kernels are those through Mitsuba, of one state."""
        a, car, ops, spatial, medium = self.made(.5, (2., 3., 5.), True, mesh=dict(partition="atlas"))
        how = dict(medium=medium, launches=2, packets=1 << 18, links=LINKS, clusters=False)
        ours, theirs = FirstHitRenderer(a, car, ops, spatial, None, None, **how), FirstHitRenderer(a, car, ops, spatial, None, None, tracer="mitsuba", **how)
        self.assertEqual(ours.untraced, "")
        got = {}
        for name, r in (("ours", ours), ("theirs", theirs)):
            r.update()
            for k in range(4):
                _, parts = r.image(128, 10 + k)
                for q, light in (("camera", parts["EMIT"] + parts["L1"]), ("state", parts["H"])):          # (a lamp seen by way of glass is an emitter met to the one, partly a light sample to the other)
                    got.setdefault((name, q), []).append(light.view(SIZE // 8, 8, SIZE // 8, 8, 3).mean((1, 3)))
        for q in ("camera", "state"):
            x, y = (torch.stack(got[name, q]) for name in ("ours", "theirs"))
            noise = ((x.var(0) + y.var(0)) / 4).sqrt()
            print(q, "light", float(x.mean() / y.mean()), "blocks", float((x.mean(0) - y.mean(0)).norm() / y.mean(0).norm()), "noise", float(noise.norm() / y.mean(0).norm()))
            self.assertLess(abs(float(x.mean() / y.mean()) - 1), .02, q)
            np.savez(os.environ.get("MEDIUM_OUT", os.path.join(self.folder, "two.npz")) + f"_{q}.npz", ours=x.mean(0).cpu().numpy(), theirs=y.mean(0).cpu().numpy())
            self.assertLess(float((x.mean(0) - y.mean(0)).norm() / y.mean(0).norm()), .03 + 2 * float(noise.norm() / y.mean(0).norm()), q)

    def test_the_compiled_response_is_that_of_the_kernel(self):
        """The product of matrices on the numbers of split states sends what the operator sends by direction nodes, and a camera looks through both."""
        a, car, ops, spatial, medium = self.made(.5, mesh=dict(partition="atlas"))
        kept = compiled_medium(medium, a)
        self.assertIsInstance(kept, CompiledNodes)
        self.assertEqual(kept.continued, ("ballistic",))
        a_ = 2 * .4 * np.array(SIGMA)                                                                      # of an even light the share 2 (1 - (1 + a) exp(-a)) / a^2 crosses a ball, a = 2 sigma radius
        self.assertLess(abs(kept.crossing / (2 * (1 - (1 + a_) * np.exp(-a_)) / a_ ** 2).mean() - 1), .1)
        got = {}
        for name, m in (("numbers", kept), ("nodes", medium)):
            r = FirstHitRenderer(a, car, ops, spatial, None, None, medium=m, launches=1, packets=1 << 16, links=LINKS)
            r.update()
            got[name] = torch.stack([r.image(64, 5 + k)[1]["H"].view(SIZE // 4, 4, SIZE // 4, 4, 3).mean((1, 3)) for k in range(2)]).mean(0)
            self.assertEqual((r.untraced, r.states.holds(m)), ("", m is kept))
        x, y = got["numbers"], got["nodes"]
        print("numbers", kept.form.numbers, kept.form.leaving, "entries", kept.entries, "crossing", kept.crossing, "light", float(x.mean() / y.mean()), "blocks", float((x - y).norm() / y.norm()), f"{kept.nbytes() / 1e6:.0f} MB")
        self.assertLess(abs(float(x.mean() / y.mean()) - 1), .005)
        self.assertLess(float((x - y).norm() / y.norm()), .03)

    def test_an_answer_that_is_kept_holds_nothing_of_the_build_before(self):
        """The answer to the light that stands is one state from build to build (Stood). What a domain's operator added to it at one build is gone at the next, and what is added to it later by a further response comes
        on all rows, those of a boundary by direction nodes and those of a medium by numbers too: the same as with states that are made anew."""
        a, car, ops, spatial, medium = self.made(.5, (2., 3., 5.), True, mesh=dict(partition="atlas"))
        kept = compiled_medium(medium, a)
        r = FirstHitRenderer(a, car, ops, spatial, None, None, medium=kept, launches=1, packets=1 << 16, links=LINKS)
        states, gen, unset = r.states, torch.Generator("cuda").manual_seed(3), SplitField.unset
        self.assertTrue(len(states.split.full_patches) and states.holds(kept))

        def light(scale):
            x = states.incident()
            x.values.copy_(scale * torch.rand(x.values.shape, generator=gen, device="cuda"))
            return x

        def domains(incident, out):                                                                        # (what the operators of the domains do: one adds numbers, the other direction nodes)
            kept.respond(incident, out)
            out.full.values.add_(incident.full.values.mean())

        def dirty(split, nodes):                                                                           # (memory that somebody used before)
            x = unset(split, nodes)
            x.values.fill_(1e6)
            return x
        stands, more = light(1.), light(.3)
        for name, moved in (("stands", False), ("moves", True)):                                           # (a lobed patch with a difference or none)
            with mock.patch.object(SplitField, "unset", dirty):
                want = states.respond(stands)
                domains(stands, want)
                first = want.values.clone()
                states.respond(more, want)
                domains(more, want)
                differs = light(0.)
                differs.flat.copy_(stands.flat)
                differs.full.values.copy_(stands.full.values)
                for x, y, part in zip(differs.held, stands.held, states.split.parts):
                    if len(part) == len(kept.patches) and bool((torch.as_tensor(part.patches).cpu() == kept.patches.cpu()).all()):
                        x.copy_(y)                                                                         # (the medium's own numbers are no difference: it has no light that stands)
                marks = torch.full((car.NP,), int(moved), dtype=torch.uint8, device="cuda")
                differs.stood = Stood(first, lambda: stands, marks)
                for build in range(3):
                    q = states.respond(differs)
                    domains(differs, q)
                    self.assertTrue(q.stood)
                    self.assertLess(float((q.values - first).abs().max()), 1e-3 * float(first.abs().max()), f"{name}, build {build}")
                    whole = states.respond(more, q)
                    domains(more, whole)
                    self.assertIsNot(whole, q)
                    self.assertLess(float((whole.values - want.values).abs().max()), 1e-3 * float(want.values.abs().max()), f"{name}, build {build}")

    def test_a_scene_without_the_operator_of_its_medium_is_refused(self):
        a, car, ops, spatial, _ = self.made(.5)
        with self.assertRaisesRegex(ValueError, "operator is missing"):
            FirstHitRenderer(a, car, ops, spatial, None, None)


if __name__ == "__main__":
    unittest.main()
