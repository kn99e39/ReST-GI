"""Optical domains and media bounded by closed triangle meshes, against the closed-form sphere and Mitsuba volpath."""

import math
import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import drjit as dr
    import mitsuba as mi
    from coflo.geometry.convex import Domain
    from coflo.geometry.mesh_domain import MeshDomain, isolated_scene
    from coflo.materials.dielectric import PhysK
    from coflo.physical.interop import rng, to_dr3, to_torch3, to_torch_rgb
    from coflo.physical.tracing import MediumObjects, medium_walk
    from coflo.transport.dielectric import propagate_atoms
    from coflo.transport.state import BoundaryAtoms

R = 0.4
DT = torch.float64


def grid_faces(nu, nv, wrap_v):
    i, j = np.meshgrid(np.arange(nu), np.arange(nv if wrap_v else nv - 1), indexing="ij")
    at = lambda a, b: (a % nu) * nv + (b % nv if wrap_v else b)
    a, b, c, d = at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def ball(nu=512, nv=257):
    u, v = np.meshgrid(2 * np.pi * np.arange(nu) / nu, np.pi * np.arange(nv) / (nv - 1), indexing="ij")
    n = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3)
    F = grid_faces(nu, nv, False)[:, ::-1]
    area = np.linalg.norm(np.cross(n[F[:, 1]] - n[F[:, 0]], n[F[:, 2]] - n[F[:, 0]]), axis=1)
    return np.round(R * n, 9) + 0., F[area > 1e-12], n              # rounding joins the vertices of each pole


def torus(big=0.4, small=0.17, nu=256, nv=128):
    u, v = np.meshgrid(2 * np.pi * np.arange(nu) / nu, 2 * np.pi * np.arange(nv) / nv, indexing="ij")
    n = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], -1).reshape(-1, 3)
    c = np.stack([np.cos(u), np.sin(u), 0 * u], -1).reshape(-1, 3)
    return big * c + small * n, grid_faces(nu, nv, True), n


def inward(n, seed):
    """Rays towards a sphere of radius R from outside: origins on radius 1, aimed at points of the inner 0.95 R."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    unit = lambda x: x / x.norm(dim=1, keepdim=True)
    o = unit(torch.randn(n, 3, generator=g, device="cuda", dtype=DT))
    q = unit(torch.randn(n, 3, generator=g, device="cuda", dtype=DT)) * 0.95 * R
    return o, unit(q - o)


def agree(test, a, b, floor, what):
    """Means of two independent sample sets [n, k] agree within 5 standard errors plus an absolute floor."""
    se = torch.sqrt(a.var(0) / len(a) + b.var(0) / len(b))
    gap = (a.mean(0) - b.mean(0)).abs()
    test.assertTrue(bool((gap <= 5 * se + floor).all()), f"{what}: {a.mean(0).tolist()} vs {b.mean(0).tolist()}, se {se.tolist()}")


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestMeshDomain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ball = MeshDomain("mesh", *ball(), device="cuda")
        cls.exact = Domain("SPH", [("ball", (0, 0, 0), R)], faces=["sphere"], device="cuda")

    def test_queries_follow_the_sphere(self):
        o, d = inward(100000, 1)
        hit, t, f = self.ball.enter(o, d)
        hit2, t2, f2 = self.exact.enter(o, d)
        self.assertTrue(bool((hit == hit2).all()))
        self.assertLess(float((t - t2).abs().max()), 1e-3)
        p = o + t[:, None] * d
        self.assertLess(float((self.ball.normal(p, f, d) - self.exact.normal(p, f2)).norm(dim=1).max()), 2e-3)
        s, _ = self.ball.leave(p, d)
        s2, _ = self.exact.leave(o + t2[:, None] * d, d)
        self.assertLess(float((s - s2).abs().max()), 2e-3)

    def test_glass_excursion_follows_the_sphere(self):
        o, d = inward(200000, 2)
        flux = torch.ones(len(o), 3, device="cuda", dtype=DT)
        rows = {}
        for alpha in (0.0, 0.3):
            for name, dom in (("mesh", self.ball), ("exact", self.exact)):
                dom.alpha = alpha
                out = []
                _, t, f = dom.enter(o, d)
                led = propagate_atoms(dom, PhysK(dom), BoundaryAtoms(o + t[:, None] * d, f, d, flux),
                                      torch.Generator(device="cuda").manual_seed(5),
                                      lambda b: out.append((b.atoms.flux[:, 0], b.atoms.direction, b.atoms.position)))
                self.assertLess(float(led.lost.sum() / led.input.sum()), 1e-4)
                # per launched ray: exit flux of the first orders, flux-weighted exit direction and position along d
                w = torch.stack([x[0] for x in out[:3]], 1)
                total = sum(x[0] for x in out)
                rows[name] = torch.stack([*w.T, total, sum(x[0] * (x[1] * d).sum(1) for x in out),
                                          sum(x[0] * (x[2] * d).sum(1) for x in out)], 1)
                dom.alpha = 0.0
            agree(self, rows["mesh"], rows["exact"], 1e-3, f"alpha {alpha}")

    def test_open_or_inverted_mesh_is_refused(self):
        V, F, _ = torus()
        with self.assertRaises(ValueError):
            MeshDomain("inverted", V, F[:, ::-1].copy(), device="cuda")

    def test_column_index_keeps_the_chart(self):
        """The column index gives the points and addresses of the original chart."""
        from coflo.geometry.atlas import AtlasChart
        from coflo.geometry.mesh import MeshChart, MeshData
        from coflo.geometry.mesh_columns import ColumnAtlas, ColumnChart
        for (V, F, N), chart, index in ((torus(), MeshChart, ColumnChart), (ball(128, 65), MeshChart, ColumnChart),
                                        (torus(), AtlasChart, ColumnAtlas), (ball(128, 65), AtlasChart, ColumnAtlas)):
            old, new = (chart(MeshData(V, F, None if chart is MeshChart else N), torch.eye(4), .23, device="cuda") for _ in range(2))
            index.index(new, 64)
            g = torch.Generator(device="cuda").manual_seed(4)
            n = 20000
            patch = torch.randint(old.NP, (n,), generator=g, device="cuda")
            u, v = torch.rand((2, n), generator=g, device="cuda", dtype=DT)
            x, y = old.points(patch, u, v)[0], new.points(patch, u, v)[0]
            self.assertLess(float(((x - y).norm(dim=1) > 1e-9).double().mean()), 1e-3)
            back = new.locate(y, patch=patch)
            self.assertLess(float((back[1] - u).abs().max()), 1e-9)
            self.assertLess(float(((back[2] - v).abs() > 1e-6).double().mean()), 1e-3)
            for kw in (dict(), dict(prim=old.parent(patch, u, v))):
                a, b = old.locate(x[:4000], **{k: p[:4000] for k, p in kw.items()}), new.locate(x[:4000], **{k: p[:4000] for k, p in kw.items()})
                self.assertGreater(float((a[0] == b[0]).double().mean()), .999)
                same = a[0] == b[0]
                self.assertLess(float((a[1] - b[1])[same].abs().max()), 1e-9)
                self.assertLess(float(((a[2] - b[2])[same].abs() > 1e-9).double().mean()), 1e-3)


class Medium:
    def __init__(self, **m):
        self.medium = m


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestMeshMedium(unittest.TestCase):
    def walk(self, medium, o, d, seed, ledger=None):
        gen = rng(len(o), seed)
        p, w, b, s = medium_walk(Medium(**medium), to_dr3(o, mi.Point3f), to_dr3(d), gen, mi.Bool(True), *(
            [] if ledger is None else [ledger]))
        return to_torch3(p), to_torch3(w), to_torch_rgb(b), s.torch().to(DT)

    def test_mesh_ball_equals_the_closed_form_walk(self):
        o, d = inward(400000, 3)
        dom = Domain("SPH", [("ball", (0, 0, 0), R)], device="cuda")
        _, t, _ = dom.enter(o, d)
        p = o + t[:, None] * d
        common = dict(sigma=6.0, albedo=(0.95, 0.7, 0.3), max_collisions=128)
        V, F, _ = ball()
        led, got = {}, []
        for k, m in enumerate((dict(common, boundary=isolated_scene(V, F)), dict(common, center=(0, 0, 0), radius=R))):
            q, w, b, s = self.walk(m, p, d, 11 + k, led if k == 0 else None)
            got.append(torch.cat([b, s[:, None], b[:, :1] * (w * d).sum(1, True), b[:, :1] * (q * p).sum(1, True) / R ** 2], 1))
        agree(self, *got, 2e-3, "exit moments")
        self.assertLess(max(led["lost"]), 1e-3)
        self.assertLess(max(led["truncated"]), 1e-3)

    def test_torus_equals_volpath(self):
        """Constant unit environment: the radiance along a ray is the mean weight of the walk, with re-entry."""
        V, F, _ = torus()
        shape = isolated_scene(V, F)
        sigma, albedo, n = (12.0, 6.0, 2.0), (0.95, 0.8, 0.5), 300000
        path = "torus_144.ply"
        import os, tempfile
        path = os.path.join(tempfile.mkdtemp(), path)
        shape.shapes()[0].write_ply(path)
        vol = lambda v: {"type": "rgb", "value": [float(x) for x in v]}
        scene = mi.load_dict({"type": "scene", "env": {"type": "constant", "radiance": 1.0},
                              "t": {"type": "ply", "filename": path, "bsdf": {"type": "null"}, "interior": {
                                  "type": "homogeneous", "scale": 12.0, "sigma_t": vol([s / 12 for s in sigma]), "albedo": vol(albedo)}}})
        o, d = inward(n, 4)
        integ = mi.load_dict({"type": "volpathmis", "max_depth": 512, "rr_depth": 512})
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(9, n)
        ray = mi.RayDifferential3f(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
        ref = to_torch_rgb(integ.sample(scene, sampler, ray)[0])
        medium = dict(boundary=shape, sigma=sigma, albedo=albedo, max_collisions=256)
        value, x, w = torch.ones(n, 3, device="cuda", dtype=DT), o, d
        for k in range(12):
            si = shape.ray_intersect(mi.Ray3f(to_dr3(x, mi.Point3f), to_dr3(w)))
            hit = si.is_valid().torch().bool()
            if not bool(hit.any()):
                break
            q, w2, b, _ = self.walk(medium, to_torch3(si.p), w, 20 + k)
            value = torch.where(hit[:, None], value * b, value)
            w = torch.where(hit[:, None], w2, w)
            x = torch.where(hit[:, None], q + 1e-4 * w2, x)
        agree(self, value, ref, 2e-3, "torus radiance")
        self.assertGreater(float((1 - ref.mean(0)).min()), 0.05)

    def test_object_in_the_medium_equals_volpath(self):
        """A diffuse ball standing in a medium ball: the walk scatters on it as volpath does."""
        import os
        import tempfile
        V, F, _ = ball()
        path = os.path.join(tempfile.mkdtemp(), "ball_144.ply")
        isolated_scene(V, F).shapes()[0].write_ply(path)
        rgb = lambda v: {"type": "rgb", "value": v}
        scene = mi.load_dict({"type": "scene", "env": {"type": "constant", "radiance": 1.0},
                              "shell": {"type": "ply", "filename": path, "bsdf": {"type": "null"}, "interior": {
                                  "type": "homogeneous", "scale": 4.0, "sigma_t": rgb([1., .5, .25]), "albedo": rgb([.9, .6, .3])}},
                              "core": {"type": "sphere", "radius": .5 * R, "bsdf": {"type": "diffuse", "reflectance": rgb([.2, .5, .8])}}})
        o, d = inward(200000, 8)
        si = scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
        medium = dict(boundary=scene, objects=MediumObjects(scene, "shell"), sigma=(4., 2., 1.), albedo=(.9, .6, .3), max_collisions=256)
        _, _, b, _ = medium_walk(Medium(**medium), si.p, to_dr3(d), rng(len(o), 21), si.is_valid())
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(9, len(o))
        ref = mi.load_dict({"type": "volpathmis", "max_depth": 256, "rr_depth": 256}).sample(
            scene, sampler, mi.RayDifferential3f(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d))))[0]
        agree(self, to_torch_rgb(b), to_torch_rgb(ref), 2e-3, "ball in a medium")

    def test_walk_from_an_unevaluated_hit(self):
        """Entry points still pending as a ray query of another scene give the walk of evaluated ones."""
        V, F, _ = ball()
        shape, other = isolated_scene(V, F), isolated_scene(V, F)
        medium = dict(boundary=shape, sigma=6.0, albedo=(0.9, 0.9, 0.9), max_collisions=128)
        o, d = inward(20000, 6)
        got = []
        for early in (True, False):
            si = other.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
            if early:
                dr.eval(si)
            _, _, b, _ = medium_walk(Medium(**medium), si.p, to_dr3(d), rng(len(o), 3), si.is_valid())
            got.append(to_torch_rgb(b))
        self.assertTrue(torch.equal(*got))
        self.assertGreater(float(got[0].mean()), 0.5)

    def test_exits_name_their_triangle(self):
        """Departures of the medium and of the glass carry the triangle they leave through, not the entry's."""
        import os
        import tempfile
        from coflo.physical.emission import Packets
        from coflo.physical.interop import index_torch
        from coflo.physical.optical_scene import OpticalSceneAdapter
        from coflo.physical.tracing import intersect, scatter
        V, F, _ = ball(128, 65)
        path = os.path.join(tempfile.mkdtemp(), "ball_144.ply")
        isolated_scene(V, F).shapes()[0].write_ply(path)
        o, d = inward(20000, 12)
        A, N = torch.tensor(V[F[:, 0]], device="cuda"), torch.tensor(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), device="cuda")
        N = N / N.norm(dim=1, keepdim=True)
        for bsdf, kw in ((dict(type="null"), dict(media=dict(b=dict(sigma=(5., 3., 2.), albedo=(.9, .8, .7))))),
                         (dict(type="roughdielectric", alpha=.3, int_ior=1.5, ext_ior=1.), dict(dielectrics=dict(b=dict(ior=1.5, alpha=.3))))):
            scene = mi.load_dict({"type": "scene", "sensor": {"type": "perspective"},
                                  "b": {"type": "ply", "filename": path, "face_normals": True, "bsdf": bsdf}})
            a = OpticalSceneAdapter(scene, .2, **kw)
            pk = Packets(to_dr3(o, mi.Point3f), to_dr3(d), dr.full(mi.Color3f, 1., len(o)))
            si, index, valid = intersect(a, pk)
            dep = scatter(a, si, index, pk, 4, valid)
            f, p = index_torch(dep.prim), to_torch3(dep.point)
            self.assertGreater(len(f), 5000)
            self.assertLess(float(((p - A[f]) * N[f]).sum(1).abs().max()), 1e-5)
            self.assertLess(float((p - A[f]).norm(dim=1).max()), .05)

    def test_thinned_exit_rays_keep_the_mean(self):
        """ExitRays.thin bounds the number of rays, keeps strong rays as they are and does not change the mean."""
        from coflo.transport.domain import ExitRays
        gen = torch.Generator(device="cuda").manual_seed(3)
        n, count = 20000, 1000
        flux = torch.exp(3 * torch.randn(n, 1, device="cuda", generator=gen)) * torch.rand(n, 3, device="cuda", generator=gen)
        flux[:100] *= 1e3
        x = torch.rand(n, 3, device="cuda", generator=gen)
        want, got = (flux.double() * x).sum(0), []
        for _ in range(400):
            rays = ExitRays()
            rays.add(0, x, x, flux)
            rays.thin(0, count, gen)
            p, _, f = rays.get(0)
            self.assertLessEqual(len(p), count + 1)
            self.assertAlmostEqual(float(f.max() / flux.max()), 1., places=5)
            got.append((f.double() * p).sum(0))
        got = torch.stack(got)
        self.assertLess(float(((got.mean(0) - want).abs() / (got.std(0) / 20 + 1e-6 * want)).max()), 4.5)
        rays.thin(0, 1 << 20, gen)
        self.assertEqual(len(rays.get(0)[0]), len(p))

    def test_exit_rays_bounded_while_they_are_added_keep_the_mean(self):
        """ExitRays.bound holds the number of rays down while batches arrive, without a change of the mean, and leaves a
        response with few rays as it is."""
        from coflo.transport.domain import ExitRays
        gen = torch.Generator(device="cuda").manual_seed(4)
        flux = torch.exp(2 * torch.randn(40, 500, 1, device="cuda", generator=gen)) * torch.rand(40, 500, 3, device="cuda", generator=gen)
        x = torch.rand(40, 500, 3, device="cuda", generator=gen)
        want, got = (flux.double() * x).sum((0, 1)), []
        for _ in range(400):
            rays, most = ExitRays(), 0
            for k in range(40):
                rays.add(0, x[k], x[k], flux[k])
                rays.bound(0, 250, gen)
                most = max(most, sum(len(r[0]) for r in rays.rows[0]))
            self.assertLessEqual(most, 2000)
            p, _, f = rays.get(0)
            got.append((f.double() * p).sum(0))
        got = torch.stack(got)
        self.assertLess(float(((got.mean(0) - want).abs() / (got.std(0) / 20 + 1e-6 * want)).max()), 4.5)
        rays = ExitRays()
        for k in range(4):
            rays.add(0, x[k], x[k], flux[k])
            rays.bound(0, 250, gen)
        self.assertTrue(torch.equal(rays.get(0)[2], flux[:4].reshape(-1, 3)))

    def test_connections_keep_the_mean(self):
        """Camera bands with connections to the emitter equal those that meet it by chance, with less noise."""
        import os
        import tempfile
        from coflo.geometry.surfaces import SurfaceCarrier
        from coflo.physical.optical_scene import OpticalSceneAdapter
        from coflo.rendering.transport_camera import TransportCamera
        V, F, _ = ball(96, 49)
        path = os.path.join(tempfile.mkdtemp(), "ball_144c.ply")
        isolated_scene(V, F).shapes()[0].write_ply(path)
        T = mi.ScalarTransform4f
        rgb = lambda v: {"type": "rgb", "value": v}
        for bsdf, kw in ((dict(type="null"), dict(media=dict(b=dict(sigma=(9., 6., 3.), albedo=(.95, .8, .6))))),
                         (dict(type="roughdielectric", alpha=.4, int_ior=1.5, ext_ior=1.), dict(dielectrics=dict(b=dict(ior=1.5, alpha=.4))))):
            scene = mi.load_dict({"type": "scene",
                "sensor": {"type": "perspective", "fov": 45, "to_world": T.look_at([0, -2.4, .5], [0, 0, 0], [0, 0, 1]),
                           "film": {"type": "hdrfilm", "width": 32, "height": 32}},
                "floor": {"type": "rectangle", "to_world": T.translate([0, 0, -.6]).scale(2.), "bsdf": {"type": "diffuse", "reflectance": rgb([.7, .5, .3])}},
                "core": {"type": "sphere", "radius": .12, "center": [.1, 0, .1], "bsdf": {"type": "diffuse", "reflectance": rgb([.3, .6, .9])}},
                "lamp": {"type": "rectangle", "to_world": T.translate([.5, -.4, 1.5]).rotate([1, 0, 0], 180).scale(.15),
                         "emitter": {"type": "area", "radiance": rgb([60., 60., 60.])}},
                "b": {"type": "ply", "filename": path, "face_normals": True, "bsdf": bsdf}})
            if "dielectrics" in kw:                     # nothing may stand inside a glass object
                scene = mi.load_dict({"type": "scene", **{s.id(): s for s in scene.shapes() if s.id() != "core"}, "sensor": scene.sensors()[0]})
            a = OpticalSceneAdapter(scene, .5, **kw)
            car = SurfaceCarrier(a.specs, device="cuda")
            got, first = {}, a.scene.ray_intersect(a.rays(1, 1)[0])
            seen = a.shape_index(first).torch().long() == next(i for i, x in enumerate(a.specs) if x.shape_id == "b")
            for connect in (False, True):
                runs = [TransportCamera(a, car, 256, 50 + k + 100 * connect, batch=256, medium_excursion=True, connect=connect).trace()[0]
                        for k in range(8)]
                got[connect] = {b: torch.stack([r[b].mean(0) for r in runs]) for b in ("L1", "L2")}
                got[connect]["pixels"] = (runs[0]["L1"] - runs[1]["L1"])[seen].square().mean()
            for b in ("L1", "L2"):
                self.assertGreater(float(got[True][b].mean()), 1e-3)
                agree(self, got[False][b], got[True][b], 2e-3 * float(got[True][b].mean()), f"{bsdf['type']} {b}")
            self.assertLess(float(got[True]["pixels"]), .5 * float(got[False]["pixels"]))

    def test_node_kernel_follows_the_physical_medium(self):
        """The fitted node kernel answers an uneven incident state as the physical walk does."""
        import os
        import tempfile
        from coflo.geometry.surfaces import SurfaceCarrier
        from coflo.physical.interop import index_torch
        from coflo.physical.optical_scene import OpticalSceneAdapter
        from coflo.training.medium_training import train_node_kernel
        from coflo.transport.field import FunctionalField
        from coflo.transport.medium import medium_operator
        V, F, _ = ball(96, 49)
        path = os.path.join(tempfile.mkdtemp(), "ball_144n.ply")
        isolated_scene(V, F).shapes()[0].write_ply(path)
        scene = mi.load_dict({"type": "scene", "sensor": {"type": "perspective"},
                              "b": {"type": "ply", "filename": path, "face_normals": True, "bsdf": {"type": "null"}}})
        sigma, albedo = (40., 25., 15.), (.95, .8, .4)
        a = OpticalSceneAdapter(scene, .3, media=dict(b=dict(sigma=sigma, albedo=albedo)))
        car = SurfaceCarrier(a.specs, device="cuda")
        kernel = train_node_kernel(a, car, 0, walks=1 << 22, seed=1)
        n = 1 << 20
        o, d = inward(n, 31)
        si = scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
        p = to_torch3(si.p)
        flux = (torch.stack([p[:, 0], p[:, 1], p[:, 2]], 1) / R + 1.) ** 2          # brighter towards one corner
        incident, got = FunctionalField(car, 7, 7), FunctionalField(car, 5, 11)
        surface = torch.zeros(n, dtype=torch.long, device="cuda")
        pa, ba, q, _ = car.address(surface, p, -d, index_torch(si.prim_index))
        incident.add(pa, ba, q, flux)
        medium_operator(car, 0, kernel, np.eye(4), list(sigma))(incident, got, adapter=a, launches=1, packets=1 << 20, seed=3)
        want = [FunctionalField(car, 5, 11) for _ in range(2)]
        for k, f in enumerate(want):                    # two independent physical answers: their noise is not the kernel's error
            led = {}
            x, w, b, _ = medium_walk(a, si.p, to_dr3(d), rng(n, 5 + k), si.is_valid(), led)
            weight = to_torch_rgb(b)
            on = weight.sum(1) > 0
            pa, ba, q, _ = car.address(surface[on], to_torch3(x)[on], to_torch3(w)[on], index_torch(led["prim"])[on])
            f.add(pa, ba, q, flux[on] * weight[on])
        A, B, C = (f.values.view(car.NP, car.NB, 25, 121, 3).double() for f in (got, *want))
        self.assertLess(float((A.sum((0, 1, 2, 3)) / B.sum((0, 1, 2, 3)) - 1).abs().max()), .01)
        for what, dims in (("position", (1, 3)), ("direction", (2, 3))):
            x, y, z = A.sum(dims), B.sum(dims), C.sum(dims)
            error = math.sqrt(max(float(((x - y) * (x - z)).sum() / (y * z).sum()), 0.))
            # the kernel leaves the entry direction out of its exits, which costs 0.06 in direction here (WL144 3.1)
            self.assertLess(error, .03 if what == "position" else .08, f"{what}: error without noise {error:.4f}, noise {float((y - z).norm() / y.norm()):.4f}")


if __name__ == "__main__":
    unittest.main()
