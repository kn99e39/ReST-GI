"""The first-hit renderer (coflo.rendering.first_hit.FirstHitRenderer): one entry point for the link relation, the
state as one state and the camera's first-hit readout. It runs the canonical calls, follows a rigid edit, and its
image holds every order of the light transport once."""
import math
import unittest

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier
from coflo.physical.mesh_scene import MeshSceneAdapter
from coflo.physical.scene_kernel import Unsupported
from coflo.rendering.first_hit import FirstHitRenderer, relation_holds_emitters
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.compose import coflo_total
from coflo.transport.direct_source import DirectSource
from coflo.transport.generator import GlobalGenerator
from coflo.transport.kept_factors import KeptFactors
from coflo.transport.link_coupling import scene_coupling
from coflo.transport.material_readout import MaterialReadout
from coflo.transport.operator import AngularCompiler, DiffuseResponse, SpatialWeights, rotation_operators
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator
from coflo.transport.readout import assembled
from coflo.transport.split_states import SplitResponse

T = mi.ScalarTransform4f
ALBEDO, RADIANCE = .5, 8.
LINKS = dict(eps=1., max_level=5, vis_level=1, r0=1, eps_r=4., max_r=1)
REST, MOVED = (-.3, .2, .45), (.35, -.1, .6)


def room(ball, size=32, **more):
    """A closed 2 m room, grey everywhere, with a light panel under the ceiling and a ball; seen from inside. more: further shapes."""
    grey = dict(type="diffuse", reflectance=dict(type="rgb", value=[ALBEDO] * 3))
    wall = lambda m: dict(type="rectangle", to_world=m, bsdf=grey)
    return mi.load_dict(dict(
        type="scene",
        floor=wall(T.scale([1, 1, 1])), ceiling=wall(T.translate([0, 0, 2]) @ T.rotate([1, 0, 0], 180)),
        back=wall(T.translate([0, 1, 1]) @ T.rotate([1, 0, 0], 90)), front=wall(T.translate([0, -1, 1]) @ T.rotate([1, 0, 0], -90)),
        left=wall(T.translate([-1, 0, 1]) @ T.rotate([0, 1, 0], 90)), right=wall(T.translate([1, 0, 1]) @ T.rotate([0, 1, 0], -90)),
        ball=dict(type="sphere", to_world=T.translate(list(ball)) @ T.scale([.3, .3, .3]), bsdf=grey),
        light=dict(type="rectangle", to_world=T.translate([.2, .1, 1.98]) @ T.rotate([1, 0, 0], 180) @ T.scale([.3, .3, 1]),
                   bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[0, 0, 0])),
                   emitter=dict(type="area", radiance=dict(type="rgb", value=RADIANCE))),
        sensor=dict(type="perspective", fov=70, to_world=T.look_at(origin=[.1, -.9, 1.5], target=[0, .3, .5], up=[0, 0, 1]),
                    film=dict(type="hdrfilm", width=size, height=size, rfilter=dict(type="box"))), **more))


def block(to_world):
    """A brick as a triangle mesh with vertex normals."""
    return dict(type="cube", to_world=to_world @ T.scale([.2, .15, .25]), bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[ALBEDO] * 3)))


def path_traced(scene, depth, spp=4096):
    """Path-traced mean image [pixels, 3] with at most ``depth`` - 1 scattering events."""
    integrator = mi.load_dict(dict(type="path", max_depth=depth, rr_depth=100))
    acc = sum(np.asarray(mi.render(scene, integrator=integrator, spp=16, seed=k), np.float64) for k in range(spp // 16))
    return (acc / (spp // 16)).reshape(-1, 3)


def no_global(**kw):
    """A generator whose Global state is empty: the state is then the orders n = 2 and n = 3 alone."""
    net = PersistentGenerator(**kw)
    net.log_scale.data.fill_(-math.inf)
    return net


def pose(ball):
    m = np.diag([.3, .3, .3, 1.])
    m[:3, 3] = ball
    return m


@unittest.skipUnless(torch.cuda.is_available(), "the link kernels run on the GPU")
class FirstHitRendererTest(unittest.TestCase):
    def parts(self, ball=REST, generator=PersistentGenerator):
        scene = room(ball)
        adapter = MeshSceneAdapter(scene, .5, sizes=dict(ball=.3))
        car = SurfaceCarrier(adapter.specs, device="cuda")
        group_scale = lambda patch, q: (torch.zeros_like(patch), torch.full((len(patch), 3), ALBEDO, dtype=torch.float64, device=patch.device))
        ops = {0: AngularCompiler(car.nz, car.nphi, 7, 11).compile([DiffuseResponse(seed=1)], 64, seed=1)}
        spatial = SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=2, stratified=True)
        torch.manual_seed(3)
        net = generator(token=32, rounds=2, K=4).to("cuda").eval()
        local = LocalGeometry(car, torch.zeros((car.NP, 16), device="cuda"))
        return scene, adapter, car, ops, spatial, net, local

    def test_the_entry_point_runs_the_canonical_calls(self):
        scene, adapter, car, ops, spatial, net, local = self.parts()
        self.assertTrue(relation_holds_emitters(adapter))
        renderer = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS)
        with self.assertRaises(RuntimeError):
            renderer.image(4, 7)
        seconds = renderer.update()
        self.assertEqual(set(seconds), {"update", "geometry", "source", "response", "coupling", "generator", "assemble"})
        self.assertIsNone(renderer.chains)                                      # a room without delta events: no stage for them
        # a room with a sphere is none that the kernels of the package trace: Mitsuba does, as before
        self.assertIsNone(renderer.tracer)
        self.assertIn("ball", renderer.untraced)
        self.assertFalse(renderer.on_kernels)
        with self.assertRaisesRegex(Unsupported, "ball"):
            FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, tracer="kernels")
        image, info = renderer.image(8, 7, reads=2)
        # the same calls by hand: split states, the source state from points of the surfaces, the light on the ball as its links say
        coupling, even = (scene_coupling(adapter, car, source=False, ordered=True, fans=fans, **LINKS) for fans in (True, False))
        points, states = DirectSource(car), SplitResponse(car, ops, spatial)
        total = lambda read, states, coupling=coupling: coflo_total(adapter, car, rotation_operators(ops, car), spatial, launches=1, packets=1, seed=0,
                                                                    generator=net, geometry=(local, coupling.rel), coupling=coupling, read=read,
                                                                    states=states, source=lambda a, incident, unread: points.add(a, incident, 0, unread))[0]
        R = assembled(total(states.readout(borders=True), states))  # the read state: the material at the read point
        self.assertEqual(renderer.state.values.shape, (car.NP * 25, 3))                 # one grey material: no direction
        torch.testing.assert_close(renderer.state.values, R.values, rtol=1e-5, atol=1e-6 * float(R.values.abs().max()))
        # dense states hold the same light, with the compiled operator's sampling error over the directions
        dense = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, split=False)
        dense.update()
        D = assembled(total(MaterialReadout(car, spatial), None, even))          # (which know nothing of how the light lies)
        torch.testing.assert_close(dense.state.values, D.values, rtol=1e-5, atol=1e-6 * float(D.values.abs().max()))
        per_node = lambda field: field.values.view(car.NP, car.NB, 25, 121, 3).double().sum((1, 3))
        torch.testing.assert_close(per_node(assembled(total(MaterialReadout(car, spatial), None))), R.flat.double(), rtol=1e-3, atol=1e-3 * float(R.flat.max()))
        former = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, curved=False)
        former.update()
        self.assertFalse(former.coupling.fans)
        torch.testing.assert_close(per_node(D), former.state.flat.double(), rtol=1e-3, atol=1e-3 * float(R.flat.max()))
        self.assertGreater(float((former.state.flat - R.flat).abs().max()), 1e-3 * float(R.flat.max()))            # (on the ball)
        # without the read state the state is the composition's outgoing state; one grey material: the same state up to the
        # sampling error of the spatial weights, which the read state does not have
        plain = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, material=False)
        plain.update()
        self.assertIsNone(plain.states)
        with self.assertRaises(ValueError):
            FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, material=False, split=True)
        outgoing = assembled(total(None, None, even))
        torch.testing.assert_close(plain.state.values, outgoing.values, rtol=1e-5, atol=1e-6 * float(outgoing.values.abs().max()))
        self.assertLess(float((D.values * ALBEDO - outgoing.values).abs().max() / outgoing.values.abs().max()), 0.05)
        cam = TransportCamera(adapter, car, 8, 7, batch=8)
        base, records = cam.trace_first(reads=2)
        expected = base["EMIT"] + base["L1"] + cam.read(records, R)
        torch.testing.assert_close(image, expected, rtol=1e-5, atol=1e-6 * float(expected.max()))
        self.assertEqual(info["records"], len(records["pixel"]))
        torch.testing.assert_close(info["EMIT"] + info["L1"] + info["H"], image)
        self.assertGreater(float(info["H"].mean()), 0.)

    def test_an_edit_gives_the_state_of_the_new_pose(self):
        scene, adapter, car, ops, spatial, net, local = self.parts()
        renderer = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS)
        renderer.update()
        before = renderer.state.values.clone()
        car.set_pose("ball", pose(MOVED))
        params = mi.traverse(scene)                                             # the scene the source's shadow rays meet
        params["ball.to_world"] = mi.Transform4f(T.translate(list(MOVED)) @ T.scale([.3, .3, .3]))
        params.update()
        self.assertTrue(renderer.stale)
        seconds = renderer.update()
        self.assertFalse(renderer.stale)
        self.assertGreater(seconds["update"], 0.)
        moved_scene, moved_adapter, moved_car, *_ = self.parts(MOVED)
        fresh = FirstHitRenderer(moved_adapter, moved_car, ops, spatial, net, LocalGeometry(moved_car, torch.zeros((moved_car.NP, 16), device="cuda")),
                                 links=LINKS)
        fresh.update()
        scale = float(fresh.state.values.abs().sum())
        # measured: 2e-8 between the updated and the rebuilt state, 1.2e-2 between the states of the two poses
        self.assertLess(float((renderer.state.values - fresh.state.values).abs().sum()) / scale, 1e-5)      # the edit is the rebuild
        self.assertGreater(float((before - fresh.state.values).abs().sum()) / scale, 1e-3)                  # and it moved light
        a, _ = renderer.image(16, 5)
        b, _ = fresh.image(16, 5)
        self.assertLess(float((a - b).abs().mean() / b.mean()), 1e-3)

    def test_a_mesh_is_edited_in_place_under_the_production_generator(self):
        def rigid(degrees, shift):
            m, (c, s) = np.eye(4), (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))
            m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.array([[1., 0, 0], [0, .96, -.28], [0, .28, .96]])
            m[:3, 3] = shift
            return m
        here, step = T.translate([.4, .3, .3]), rigid(35, [-.35, -.4, .1])

        def parts(to_world):
            scene = room(REST, block=block(to_world))
            adapter = MeshSceneAdapter(scene, .5, sizes=dict(ball=.3, block=.2))
            return scene, adapter, SurfaceCarrier(adapter.specs, device="cuda")
        (scene, adapter, car), (_, moved_adapter, moved_car), (there, *_) = parts(here), parts(here), parts(T(step.tolist()) @ here)
        group_scale = lambda patch, q: (torch.zeros_like(patch), torch.full((len(patch), 3), ALBEDO, dtype=torch.float64, device=patch.device))
        ops = {0: AngularCompiler(car.nz, car.nphi, 7, 11).compile([DiffuseResponse(seed=1)], 64, seed=1)}
        spatial = SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=2, stratified=True)
        torch.manual_seed(3)
        net, local = GlobalGenerator().to("cuda").eval(), (torch.rand((car.NP, 16), device="cuda"), ((0., 0., 1.), 1.))
        make = lambda adapter, car, **kw: FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, **kw)
        exact, kept, new = make(adapter, car, factors=1e-9), make(adapter, car), make(adapter, car, factors=None)
        self.assertIsInstance(kept.factors, KeptFactors)
        self.assertIs(new.factors, net)
        for r in (exact, kept, new):
            r.update()
        torch.testing.assert_close(exact.state.values, new.state.values, rtol=1e-4, atol=1e-5 * float(new.state.values.max()))
        for pose in (rigid(80, [.1, 0, 0]), step):                              # from the loaded place each time
            adapter.place(car, dict(block=pose))
        # the scene is the one that is loaded there
        g = torch.Generator(device="cuda").manual_seed(4)
        o, d = torch.rand((20000, 3), generator=g, device="cuda") * 1.8 - torch.tensor([.9, .9, -.1], device="cuda"), torch.randn((20000, 3), generator=g, device="cuda")
        d = d / d.norm(dim=1, keepdim=True)
        hit = lambda s: s.ray_intersect(mi.Ray3f(mi.Point3f(*(mi.Float(v.contiguous()) for v in o.T)), mi.Vector3f(*(mi.Float(v.contiguous()) for v in d.T))))
        a, b = hit(scene), hit(there)
        near = lambda x, y: float(((x.torch() - y.torch()).abs() < 1e-3).float().mean())
        self.assertGreater(near(a.t, b.t), .999)
        self.assertGreater(min(near(a.sh_frame.n[k], b.sh_frame.n[k]) for k in range(3)), .999)
        moved_adapter.place(moved_car, dict(block=step))                        # a renderer that is made there
        fresh = make(moved_adapter, moved_car, factors=None)
        for r in (exact, kept, fresh):
            r.update()
        off = lambda r: float((r.state.values - fresh.state.values).abs().sum() / fresh.state.values.abs().sum())
        self.assertLess(off(exact), 1e-4)
        self.assertLess(off(kept), 2e-2)

    def test_the_image_holds_every_order_once(self):
        scene, adapter, car, ops, spatial, net, local = self.parts(generator=no_global)
        renderer = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS)
        renderer.update()
        image, info = renderer.image(256, 11)
        direct, three = path_traced(scene, 2), path_traced(scene, 4)             # n <= 1, n <= 3
        low = (info["EMIT"] + info["L1"]).cpu().numpy()
        # measured on an RTX 5080: -0.02 %, -0.09 %, -0.04 %; an order left out or counted twice moves the state part by 30 %
        self.assertLess(abs(low.mean() / direct.mean() - 1), .02)                # the camera: emitters and direct light
        self.assertLess(abs(float(info["H"].mean()) / (three - direct).mean() - 1), .03)     # the state: orders 2 and 3
        self.assertLess(abs(float(image.mean()) / three.mean() - 1), .02)
        # the source state from the links that leave the light, and from traced packets (measured: -0.8 %)
        links = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, source="relation")
        links.update()
        self.assertTrue(links.coupling.has_sources)
        self.assertLess(abs(float(links.state.values.sum() / renderer.state.values.sum()) - 1), .03)
        with self.assertRaises(ValueError):                                     # a traced source needs its packet counts
            FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, source="traced")
        traced = FirstHitRenderer(adapter, car, ops, spatial, net, local, links=LINKS, source="traced", launches=4, packets=1 << 20, seed=9)
        traced.update()
        self.assertFalse(traced.coupling.has_sources)
        self.assertLess(abs(float(traced.state.values.sum() / renderer.state.values.sum()) - 1), .03)


if __name__ == "__main__":
    unittest.main()
