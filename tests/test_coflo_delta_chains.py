"""Ray records of the source's light through delta events (coflo.transport.delta_chains): what they carry, how the camera
and the composition share it, and that no path is lost or counted twice."""
import math
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.convex import Domain, Rigid
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.materials.dielectric import PhysK
from coflo.physical.carrier_points import carrier_points
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter
from coflo.physical.response_sampling import point_response
from coflo.physical.tracing import among, trace_light
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.compose import explicit_total
from coflo.transport.delta_chains import DeltaChains, chain_surfaces
from coflo.transport.domain import DielectricOperator
from coflo.transport.field import FunctionalField
from coflo.transport.link_coupling import scene_coupling
from coflo.transport.lobes import Columns
from coflo.transport.material_readout import MaterialReadout
from coflo.transport.operator import AngularCompiler, SpatialWeights
from coflo.transport.readout import assembled
from coflo.transport.split_states import SplitField, StateSplit

T = mi.ScalarTransform4f
ALBEDO, SHINE, RADIUS, CENTRE = .3, .9, .3, (-.3, .2, .55)
grey = lambda v: dict(type="rgb", value=[v] * 3)
DIFFUSE = dict(type="diffuse", reflectance=grey(ALBEDO))
MIRROR = dict(type="conductor", specular_reflectance=grey(SHINE))
GLASS = dict(type="dielectric", int_ior=1.5, ext_ior=1.0)
gloss = lambda alpha: dict(type="roughconductor", alpha=alpha, distribution="ggx", specular_reflectance=grey(SHINE))
LINKS = dict(eps=1., max_level=5, vis_level=1, r0=1, eps_r=4., max_r=1)


def room(floor=DIFFUSE, ball=DIFFUSE, block=None, size=32, mesh=False):
    """A closed 2 m room, diffuse, with a light panel under the ceiling, a ball and possibly a block; seen from inside."""
    wall = lambda m, bsdf=DIFFUSE: dict(type="rectangle", to_world=m, bsdf=bsdf)
    d = dict(
        type="scene",
        floor=wall(T.scale([1, 1, 1]), floor), ceiling=wall(T.translate([0, 0, 2]) @ T.rotate([1, 0, 0], 180)),
        back=wall(T.translate([0, 1, 1]) @ T.rotate([1, 0, 0], 90)), front=wall(T.translate([0, -1, 1]) @ T.rotate([1, 0, 0], -90)),
        left=wall(T.translate([-1, 0, 1]) @ T.rotate([0, 1, 0], 90)), right=wall(T.translate([1, 0, 1]) @ T.rotate([0, 1, 0], -90)),
        ball=dict(type="sphere", to_world=T.translate(list(CENTRE)) @ T.scale([RADIUS] * 3), bsdf=ball),
        light=dict(type="rectangle", to_world=T.translate([.2, .1, 1.98]) @ T.rotate([1, 0, 0], 180) @ T.scale([.3, .3, 1]),
                   bsdf=dict(type="diffuse", reflectance=grey(0.)), emitter=dict(type="area", radiance=grey(8.))),
        sensor=dict(type="perspective", fov=70, to_world=T.look_at(origin=[.1, -.9, 1.5], target=[0, .3, .5], up=[0, 0, 1]),
                    film=dict(type="hdrfilm", width=size, height=size, rfilter=dict(type="box"))))
    if block is not None:
        d["block"] = dict(type="cube", to_world=T.translate([.5, .3, .25]) @ T.rotate([0, 0, 1], 25) @ T.scale([.2, .2, .2]), bsdf=block)
    scene = mi.load_dict(d)
    if not mesh:
        return scene
    # the same ball as a fine triangle mesh with smooth normals
    n, m = 64, 128
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, m + 1), indexing="ij")
    N = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    i, j = (x.reshape(-1) for x in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
    a, b, c, e = i * (m + 1) + j, (i + 1) * (m + 1) + j, (i + 1) * (m + 1) + j + 1, i * (m + 1) + j + 1
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, e], 1)])
    props = mi.Properties()
    props["mesh_bsdf"] = mi.load_dict(ball)
    M = mi.Mesh("ball", len(N), len(F), has_vertex_normals=True, props=props)
    p = mi.traverse(M)
    p["vertex_positions"], p["vertex_normals"] = mi.Float((N * RADIUS + np.array(CENTRE)).ravel()), mi.Float(N.ravel())
    p["faces"] = mi.UInt32(F.ravel().astype(np.uint32))
    p.update()
    d["ball"] = M
    return mi.load_dict(d)


def setup(scene, dielectric=None, sizes=None):
    adapter = MeshSceneAdapter(scene, .5, sizes=dict(dict(ball=.3), **(sizes or {})),
                               dielectric=dict(shape_id=dielectric, max_internal=16) if dielectric else None)
    if any(s.shape_id == "block" for s in adapter.specs):
        m = np.eye(4)
        a = math.radians(25)
        m[:3, :3] = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) * .2
        m[:3, 3] = [.5, .3, .25]
        adapter.specs = [SurfaceSpec("block", "box", tuple(map(tuple, m)), .3) if s.shape_id == "block" else s for s in adapter.specs]
    return adapter, SurfaceCarrier(adapter.specs, device="cuda")


def path_traced(scene, depth=16, spp=8192):
    integrator = mi.load_dict(dict(type="path", max_depth=depth, rr_depth=100))
    acc = sum(np.asarray(mi.render(scene, integrator=integrator, spp=16, seed=k), np.float64) for k in range(spp // 16))
    return (acc / (spp // 16)).reshape(-1, 3)


class Records(unittest.TestCase):
    def test_the_chain_surfaces_are_those_the_camera_continues_at(self):
        for floor, expected in ((DIFFUSE, False), (gloss(.6), False), (gloss(.025), True), (MIRROR, True)):
            adapter, car = setup(room(floor=floor, ball=GLASS), "ball")
            names = {s.shape_id for s, c in zip(adapter.specs, chain_surfaces(adapter, car).tolist()) if c}
            self.assertEqual(names, {"ball"} | ({"floor"} if expected else set()))
        adapter, car = setup(room())
        chains = DeltaChains(adapter, car)
        self.assertTrue(chains.empty)
        self.assertEqual(len(chains.trace()), 0)

    def test_points_on_the_charts_are_the_carriers(self):
        adapter, car = setup(room(block=DIFFUSE))
        gen = torch.Generator(device="cuda").manual_seed(1)
        patches = torch.randperm(car.NP, device="cuda", generator=gen)
        row = torch.randint(0, car.NP, (4096,), device="cuda", generator=gen)
        q = torch.rand((4096, 4), dtype=torch.float64, device="cuda", generator=gen)
        f = lambda t: mi.Float(t.float().contiguous())
        p, n = carrier_points(car, patches)(mi.UInt32(mi.Int32(row.int())), f(q[:, 0]), f(q[:, 1]))
        P, N, _ = car.rays(patches[row], torch.zeros_like(row), q)
        torch.testing.assert_close(torch.stack([x.torch() for x in p], -1).double(), P, rtol=0, atol=2e-6)
        torch.testing.assert_close(torch.stack([x.torch() for x in n], -1).double(), N, rtol=0, atol=2e-6)

    def test_the_flux_and_the_map_are_those_of_light_tracing(self):
        for floor, ball, diel in ((MIRROR, DIFFUSE, None), (DIFFUSE, GLASS, "ball"), (gloss(.05), GLASS, "ball")):
            adapter, car = setup(room(floor=floor, ball=ball), diel)
            chains = DeltaChains(adapter, car, events=4).trace()
            on = [i for i, c in enumerate(chains.surfaces.tolist()) if c]
            got = torch.zeros(car.NP, dtype=torch.float64, device="cuda")

            def arrive(order, inc):
                if order > 1:
                    keep = inc.front & ~chains.surfaces[inc.surface]
                    patch = car.address(inc.surface[keep], inc.point[keep], inc.toward[keep])[0]
                    got.index_add_(0, patch, inc.flux[keep].mean(1))
            for k in range(4):
                trace_light(adapter, 1 << 22, 5, 50 + k, on_incidence=arrive, allow=lambda order, si, index: among(index, on))
            got /= 4
            self.assertLess(abs(float(chains.flux().mean() / got.sum()) - 1), .01)
            # the irradiance of the maps, integrated over every patch, against the same light tracing
            g = (torch.arange(32, device="cuda") + .5) / 32
            patch = torch.arange(car.NP, device="cuda").repeat_interleave(32 * 32)
            f = lambda t: mi.Float(t.float().contiguous())
            E, _, _ = chains.look_up(mi.UInt32(mi.Int32(patch.int())), f(g.repeat_interleave(32).repeat(car.NP)), f(g.repeat(32 * car.NP)), mi.Float(.5), mi.Bool(True))
            mapped = E[0].torch().double().view(car.NP, -1).mean(1) * car.patch_area
            self.assertLess(float((mapped - got).abs().sum() / got.sum()), .05)

    def test_a_split_state_takes_the_light_that_a_dense_one_takes(self):
        adapter, car = setup(room(floor=gloss(.05), ball=GLASS), "ball")
        chains = DeltaChains(adapter, car, events=4).trace()
        split = StateSplit(car, (car.patch_surface != car.index["back"]) & (car.patch_surface != car.index["floor"]))
        some = torch.arange(car.NP, device="cuda") % 3 > 0
        precise = DeltaChains(adapter, car, events=4, count=1 << 24, keep=1 << 24, seed=7).trace()
        nodes = lambda f: f.values.view(car.NP, car.NB, 49, 49, 3).double().sum((1, 3))[split.flat_patches]
        off = lambda a, b: float((a - b).abs().sum() / b.sum())
        for events, patches in ((None, None), (1, None), (None, some), (1, some), (2, None)):
            dense = chains.incident(FunctionalField(car, 7, 7), events, patches)
            part = chains.incident(SplitField(split, 7, 7), events, patches)
            rows = dense.values.view(car.NP, -1, 3)[split.full_patches].reshape(-1, 3)
            torch.testing.assert_close(part.full.values, rows, rtol=0, atol=2e-6 * float(rows.max()))
            truth = nodes(precise.incident(FunctionalField(car, 7, 7), events, patches))
            flat, thinned = part.flat.double(), nodes(dense)
            self.assertLess(off(flat, truth), .03)
            if events == 2:                                     # from the records, as the dense state; one sum of all records of
                torch.testing.assert_close(flat, thinned, rtol=0, atol=1e-5 * float(thinned.max()))         # a node: 2e-6 off itself when formed again
            else:                                               # from all arrivals, of which the records keep some
                self.assertLess(off(flat, truth), .8 * off(thinned, truth))
            if patches is not None:
                self.assertEqual(float(flat[~patches[split.flat_patches]].abs().max()), 0.)
            # .. and brings it to the numbers of a lobe, here one for every direction node, on the wall; the floor is a chain surface, where no chain ends
            back = torch.nonzero(car.patch_surface == car.index["back"])[:, 0]
            nodes_ = Columns.uniform(car.nz, car.nphi, 11, 7)
            nodes_.E = torch.eye(car.NB * 49, device="cuda")
            lobes = chains.incident(SplitField(StateSplit(car, split.flat, [(nodes_, back)]), 7, 7), events, patches)
            torch.testing.assert_close(lobes.flat, part.flat, rtol=0, atol=5e-6 * float(part.flat.max()))
            want = part.full.values.view(-1, car.NB, 49, 49, 3)[split.row[back]].transpose(2, 3).reshape(-1, car.NB * 49, 49, 3)
            torch.testing.assert_close(lobes.held[0], want, rtol=0, atol=5e-6 * float(want.max()))

    def test_records_of_other_poses_are_refused_or_traced_again_and_chains_too_long_refused(self):
        adapter, car = setup(room(floor=MIRROR))
        chains = DeltaChains(adapter, car, count=1 << 16).trace()
        m = np.diag([RADIUS] * 3 + [1.])
        m[:3, 3] = (.2, .1, .8)
        car.set_pose("ball", m)
        with self.assertRaises(RuntimeError):
            TransportCamera(adapter, car, 1, 0, chains=chains).trace_first()
        from coflo.transport.compose import _Chains

        def maps():                                         # of the patches that have one; the rest of the buffer is never written, nor read
            t = chains.tables
            return torch.cat([t["irradiance"][o:o + (n + 1) ** 2] for has, o, n in zip(*(t[k].tolist() for k in ("has", "offset", "n"))) if has])
        old = maps()
        self.assertTrue(_Chains(chains, car, None, False).trace(None))      # a composition brings them up to date
        self.assertEqual(chains.revision, car.pose_revision)
        new = maps()
        self.assertTrue(bool(torch.isfinite(new).all()))
        self.assertFalse(torch.equal(new, old))
        self.assertFalse(_Chains(chains, car, None, False).trace(None))
        with self.assertRaises(ValueError):                 # longer chains are in the learned Global state already
            _Chains(chains, car, None, True)


class Camera(unittest.TestCase):
    def low(self, scene, diel=None, loop=True, spp=1024, **options):
        adapter, car = setup(scene, diel)
        chains = DeltaChains(adapter, car, **options).trace()
        kept = TransportCamera.depth_loop
        TransportCamera.depth_loop = loop
        try:
            with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
                TransportCamera(adapter, car, 1, 1, chains=chains).trace_first()
                base, records = TransportCamera(adapter, car, spp, 3, batch=64, chains=chains).trace_first()
        finally:
            TransportCamera.depth_loop = kept
        return {k: v.cpu().numpy() for k, v in base.items()}, records

    def test_the_walk_through_glass_inside_the_loop_is_the_stepwise_walk(self):
        scene = room(floor=MIRROR, ball=GLASS)
        a, ra = self.low(scene, "ball", loop=False)
        b, rb = self.low(scene, "ball", loop=True)
        self.assertLess(abs(a["L1"].mean() / b["L1"].mean() - 1), .005)
        self.assertLess(abs(a["EMIT"].mean() / b["EMIT"].mean() - 1), .05)
        self.assertEqual(float(b["open"].max()), 0.)
        self.assertLess(abs(len(ra["pixel"]) / len(rb["pixel"]) - 1), .002)
        self.assertLess(abs(float(ra["weight"].sum() / rb["weight"].sum()) - 1), .002)

    def test_mesh_receivers_read_the_records_like_analytic_ones(self):
        plain, _ = self.low(room(floor=MIRROR))
        mesh, _ = self.low(room(floor=MIRROR, mesh=True))
        without, _ = self.low(room(floor=MIRROR), surfaces=torch.zeros(7, dtype=torch.bool, device="cuda"))
        # the ball's lower half sees the light in the mirror floor alone
        ball = plain["L1"].reshape(32, 32, 3)[14:26, 6:16].mean()
        self.assertLess(abs(mesh["L1"].reshape(32, 32, 3)[14:26, 6:16].mean() / ball - 1), .02)
        self.assertLess(abs(mesh["L1"].mean() / plain["L1"].mean() - 1), .01)


class Ownership(unittest.TestCase):
    """Camera part with records + explicit state against a path tracer: every path once."""

    def image(self, scene, diel, with_chains, orders=8, spp=512):
        adapter, car = setup(scene, diel)
        groups = MaterialGroups(adapter, car)
        domain = -1 if diel is None else [s.shape_id for s in adapter.specs].index(diel)

        def group_scale(patch, q):
            g, s = groups.group_scale(patch, q)
            return torch.where(car.patch_surface[patch] == domain, torch.full_like(g, -1), g), s
        comp, ops = AngularCompiler(car.nz, car.nphi, 7, 11), {}
        for g, rr in groups.representatives(per_group=1, seed=1).items():
            p, q, sc = rr[0]
            if int(car.patch_surface[p]) != domain:
                ops[g] = comp.compile([point_response(adapter, car, p, q, sc, seed=17)], 256, seed=5 + g)
        spatial = SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=2, stratified=True)
        medium = None
        if diel is not None:
            dom = Domain("SPH", [("ball", (0, 0, 0), RADIUS)], faces=["sphere"], device="cuda")
            medium = DielectricOperator(car, domain, dom, Rigid(None, list(CENTRE), device="cuda"), PhysK(dom), max_internal_hits=16,
                                        interface="state", state_atoms=1 << 18)
        chains = DeltaChains(adapter, car).trace() if with_chains else None
        coupling = scene_coupling(adapter, car, **LINKS)
        R, _ = explicit_total(adapter, car, ops, spatial, orders=orders, launches=1, packets=1 << 18, seed=4, medium=medium,
                              coupling=coupling, read=MaterialReadout(car, spatial), chains=chains)
        camera = TransportCamera(adapter, car, spp, 3, batch=64, chains=chains)
        base, records = camera.trace_first()
        H = camera.read(records, assembled(R))
        return (base["EMIT"] + base["L1"]).cpu().numpy(), H.cpu().numpy()

    def check(self, scene, diel, whole, worst):
        """whole: bound of the relative error of the image mean; worst: of the mean over 8 x 8 blocks of pixels."""
        reference = path_traced(scene)
        low, high = self.image(scene, diel, True)
        without = sum(self.image(scene, diel, False))
        image = low + high
        dark = reference.max(1) < 4.                                        # off the light and its images
        self.assertLess(abs(image[dark].mean() / reference[dark].mean() - 1), whole)
        blocks = lambda x: (x * dark[:, None]).reshape(4, 8, 4, 8, 3).mean((1, 3, 4))
        error = np.abs(blocks(image) / blocks(reference) - 1).max()
        self.assertLess(error, worst)
        # the light the records carry left the state: it is not in the image twice
        self.assertLess(abs(image[dark].mean() / without[dark].mean() - 1), 2 * whole)
        return error

    def test_a_mirror_block(self):
        self.check(room(block=MIRROR), None, .01, .025)          # measured +0.03 %, 0.7 % (without records: 3.0 %)

    def test_a_mirror_floor(self):
        self.check(room(floor=MIRROR), None, .01, .025)          # -0.26 %, 1.3 % (2.2 %)

    def test_a_glass_ball(self):
        self.check(room(ball=GLASS), "ball", .01, .025)          # -0.03 %, 0.9 % (16 %)


if __name__ == "__main__":
    unittest.main()
