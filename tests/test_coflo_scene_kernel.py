"""The scene for kernels (coflo.physical.scene_kernel) against Mitsuba, on a small scene of meshes that is made here: one material of every kind that
the kernels know, textures from a file and from memory, an environment map, two area lights, a shape that moves."""
import gc
import math
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.mesh import MeshData                                # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec         # noqa: E402
from coflo.physical import scene_kernel as sk                           # noqa: E402
from coflo.physical.cuda_kernel import Program                          # noqa: E402
from coflo.physical.interop import to_dr3, to_torch3, to_torch_rgb      # noqa: E402
from coflo.physical.mesh_scene import MeshSceneAdapter                  # noqa: E402
from coflo.physical.ray_kernel import ray_kernel                        # noqa: E402

F32 = torch.float32


# ---------------------------------------------------------------------------------------------------- the scene
def write_obj(path, V, F, N=None, T=None):
    """A mesh as an OBJ file: vertices V, triangles F, and for every vertex a normal N and a texture coordinate T where they are given."""
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V]
    lines += [f"vt {u:.9g} {v:.9g}" for u, v in (T if T is not None else ())]
    lines += [f"vn {x:.9g} {y:.9g} {z:.9g}" for x, y, z in (N if N is not None else ())]
    corner = lambda k: f"{k + 1}" + (f"/{k + 1}" if T is not None else "/" if N is not None else "") + (f"/{k + 1}" if N is not None else "")
    lines += ["f " + " ".join(corner(int(k)) for k in face) for face in F]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")


def sphere(radius, centre, rings=7, segments=12):
    """A coarse sphere with the normals of the true one and texture coordinates around it: its shading normals leave the triangles' by up to 25 degrees."""
    V, T, F = [], [], []
    for i in range(rings + 1):
        for j in range(segments + 1):
            th, ph = math.pi * i / rings, 2 * math.pi * j / segments
            V.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
            T.append((j / segments, i / rings))
    at = lambda i, j: i * (segments + 1) + j
    for i in range(rings):
        for j in range(segments):
            if i > 0:
                F.append((at(i, j), at(i + 1, j), at(i, j + 1)))
            if i < rings - 1:
                F.append((at(i, j + 1), at(i + 1, j), at(i + 1, j + 1)))
    N = np.array(V)
    return N * radius + np.array(centre), np.array(F), N, np.array(T)


def quad(corner, a, b, nx=1, ny=1, repeat=1., shift=-.25):
    """A sheet of nx by ny quads from ``corner`` along the edges a and b, front towards a x b, with texture coordinates that run ``repeat`` times over it, from
    ``shift`` on along a."""
    corner, a, b = (np.array(x, np.float64) for x in (corner, a, b))
    V = np.array([corner + a * i / nx + b * j / ny for i in range(nx + 1) for j in range(ny + 1)])
    T = np.array([(repeat * i / nx + shift, repeat * j / ny) for i in range(nx + 1) for j in range(ny + 1)])
    at = lambda i, j: i * (ny + 1) + j
    F = [t for i in range(nx) for j in range(ny) for t in ((at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1)))]
    return V, np.array(F), None, T


def box(half, centre):
    V = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * np.array(half) + np.array(centre)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return V, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]), None, None


def pictures(seed=5):
    """Three images, none with a power of two for a size: of bytes (a file would hold such: sRGB), and two of numbers (taken as they are)."""
    gen = np.random.default_rng(seed)
    tiles = gen.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    paint = gen.uniform(.05, .95, (6, 3, 3)).astype(np.float32)
    glow = gen.uniform(.5, 6., (3, 5, 3)).astype(np.float32)
    sky = gen.uniform(.02, .6, (9, 20, 3)).astype(np.float32)
    sky[2, 13] = (30., 26., 20.)                                        # a sun
    sky[6:, :] *= .2
    return tiles, paint, glow, sky


def scene_dict(folder, sky="envmap", more=None):
    """The test's scene. Shapes: floor (two sides, tiles from a file), ball and pearl (coarse smooth spheres), box (flat faces, no texture coordinates), plate and
    mirror (conductors), wing (a sheet whose normals the scene turns over), wall (Mitsuba's rectangle, stretched and turned, with a picture), lamp and sign (area
    lights: a coarse smooth sphere, and a sheet with a picture for its radiance)."""
    folder = Path(folder)
    tiles, paint, glow, heaven = pictures()
    mi.Bitmap(tiles).write(str(folder / "tiles.png"))
    meshes = dict(floor=quad((-2.5, -2.5, 0.), (5, 0, 0), (0, 5, 0), 4, 4, repeat=2.5), ball=sphere(.55, (-.9, -.2, .55)), pearl=sphere(.3, (.2, -1.1, .3), 6, 9),
                  box=box((.35, .3, .4), (.9, .3, .41)), plate=quad((-.4, 1.4, .05), (1.3, .5, 0), (0, .25, 1.1)), mirror=quad((1.7, -.9, .02), (.5, 1.1, .1), (-.5, .1, 1.)),
                  wing=quad((-1.9, .9, .9), (.7, .5, .2), (-.3, .6, .1), 2, 1), lamp=sphere(.25, (-.1, .1, 2.5), 5, 8), sign=quad((-2.2, -1.6, .2), (0, 1.2, 0), (.3, 0, .9), shift=0.))      # (Mitsuba draws the points of a light with a picture through its texture coordinates: the unit square, once)
    for name, (V, F, N, T) in meshes.items():
        write_obj(folder / f"{name}.obj", V, F, N, T)
    shape = lambda name, bsdf, **more: dict(type="obj", filename=str(folder / f"{name}.obj"), face_normals=meshes[name][2] is None, bsdf=bsdf, **more)
    metal = lambda v: dict(type="srgb", color=v, unbounded=True)
    out = dict(
        type="scene", integrator=dict(type="direct"),
        sensor=dict(type="perspective", fov=52, to_world=mi.ScalarTransform4f.look_at(origin=[3.4, -3.8, 2.3], target=[0, 0, .5], up=[0, 0, 1]),
                    film=dict(type="hdrfilm", width=96, height=64, rfilter=dict(type="box")), sampler=dict(type="independent")),
        white=dict(type="diffuse", reflectance=dict(type="rgb", value=[.7, .6, .4])),
        floor=shape("floor", dict(type="twosided", id="tiles", material=dict(type="diffuse", reflectance=dict(type="bitmap", filename=str(folder / "tiles.png"))))),
        ball=shape("ball", dict(type="roughplastic", id="glaze", distribution="beckmann", alpha=.15, int_ior=1.6, nonlinear=True,
                                diffuse_reflectance=dict(type="bitmap", bitmap=mi.Bitmap(paint), raw=True, to_uv=mi.ScalarTransform4f.scale([3., 2., 1.])))),
        pearl=shape("pearl", dict(type="twosided", id="lacquer", material=dict(type="roughplastic", distribution="ggx", alpha=.01, diffuse_reflectance=dict(type="rgb", value=[.1, .3, .6]),
                                                                              specular_reflectance=dict(type="rgb", value=[.9, .8, .7])))),
        box=shape("box", dict(type="ref", id="white")),
        plate=shape("plate", dict(type="twosided", id="gold", material=dict(type="roughconductor", distribution="ggx", alpha=.2, eta=metal([.143, .375, 1.442]), k=metal([3.983, 2.386, 1.603])))),
        mirror=shape("mirror", dict(type="roughconductor", id="steel", distribution="beckmann", alpha=.01, eta=metal([2.9, 2.9, 2.6]), k=metal([3.1, 2.9, 2.8]),
                                    specular_reflectance=dict(type="rgb", value=[.9, .95, 1.]))),
        wing=shape("wing", dict(type="roughplastic", id="sheen", distribution="beckmann", alpha=.3, diffuse_reflectance=dict(type="rgb", value=[.5, .2, .2])), flip_normals=True),
        wall=dict(type="rectangle", to_world=mi.ScalarTransform4f.translate([-2.4, 1.2, 1.1]) @ mi.ScalarTransform4f.rotate([0, 0, 1], -55.) @ mi.ScalarTransform4f.rotate([1, 0, 0], 80.)
                  @ mi.ScalarTransform4f.scale([1.3, .9, 1.]), bsdf=dict(type="diffuse", id="paper", reflectance=dict(type="bitmap", bitmap=mi.Bitmap(paint), raw=True))),
        lamp=shape("lamp", dict(type="ref", id="white"), emitter=dict(type="area", radiance=dict(type="rgb", value=[9., 8., 6.]))),
        sign=shape("sign", dict(type="ref", id="white"), emitter=dict(type="area", radiance=dict(type="bitmap", bitmap=mi.Bitmap(glow), raw=True))))
    if sky == "envmap":
        out["sky"] = dict(type="envmap", bitmap=mi.Bitmap(heaven), scale=1.7, to_world=mi.ScalarTransform4f.rotate([0, 0, 1], 40.) @ mi.ScalarTransform4f.rotate([1, 0, 0], 70.))
    elif sky == "constant":
        out["sky"] = dict(type="constant", radiance=dict(type="rgb", value=[.3, .4, .6]))
    out.update(more or {})
    return {name: part for name, part in out.items() if part is not None}


def made(folder, sky="envmap", more=None, patch=.5):
    """(Mitsuba's scene, its adapter, its carrier) of the test's scene. more: other parts for it; None for a part takes it out."""
    scene = mi.load_dict(scene_dict(folder, sky, more))
    adapter = MeshSceneAdapter(scene, patch, mesh=dict(partition="atlas"))
    return scene, adapter, SurfaceCarrier(adapter.specs, device="cuda")


def rays(scene, n, seed):
    """n rays (o, d float32 [n, 3]) through the scene: half from the camera's place into its view, half from random points around the scene in random directions."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rand = lambda *shape: torch.rand(shape, generator=gen, device="cuda", dtype=torch.float64)
    eye, target = torch.tensor([3.4, -3.8, 2.3], dtype=torch.float64, device="cuda"), 3 * rand(n, 3) - torch.tensor([1.5, 1.5, .8], dtype=torch.float64, device="cuda")
    o = torch.where(rand(n, 1) < .5, eye, 6 * rand(n, 3) - torch.tensor([3., 3., .5], dtype=torch.float64, device="cuda"))
    d = torch.nn.functional.normalize(target - o, dim=1)
    return o.to(F32).contiguous(), d.to(F32).contiguous()


def seen(scene, o, d):
    """Mitsuba's surface interactions of the rays."""
    return scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)), ray_flags=mi.RayFlags.All, coherent=False)


def found_by_mitsuba(scene, o, d):
    """Of the rays from o along d, by Mitsuba: the radiance that what they find sends towards o [n, 3], the density with which a direction drawn at o towards the
    emitters is d [n], and the surface interactions."""
    si = seen(scene, o, d)
    emitter = si.emitter(scene)
    lit = dr.neq(emitter, None)
    ref = dr.zeros(mi.Interaction3f, len(o))
    ref.p = to_dr3(o, mi.Point3f)
    density = dr.select(lit, scene.pdf_emitter_direction(ref, mi.DirectionSample3f(scene, si, ref), lit), 0)
    return to_torch_rgb(dr.select(lit, emitter.eval(si, lit), 0)), density.torch().double(), si


def direct_by_mitsuba(scene, o, d, samples, passes, seed):
    """Mitsuba's own estimate of what ``direct`` estimates: its direct integrator along the rays [n, 3]."""
    integrator, sampler = mi.load_dict(dict(type="direct", emitter_samples=samples, bsdf_samples=samples)), mi.load_dict(dict(type="independent"))
    sampler.seed(seed, len(o))
    ray, total = mi.RayDifferential3f(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d))), torch.zeros((len(o), 3), dtype=torch.float64, device="cuda")
    for _ in range(passes):
        total += to_torch_rgb(integrator.sample(scene, sampler, ray, None, True)[0])
    return total / passes


def off_mitsuba(scene, kernels, n=40000, seed=5):
    """Of random rays through the scene: the share that meets another shape than Mitsuba's ray, or the same one elsewhere; and, over the hits on the same triangle, the largest
    differences of the shading normal and of the texture coordinates."""
    o, d = rays(scene, n, seed)
    si, (which, where) = seen(scene, o, d), kernels.meets(o, d)
    same, valid = which[:, 0].long() == kernels.shape_of(si), si.is_valid().torch().bool()
    elsewhere = ~same | (valid & ((where[:, 0] - si.t.torch()).abs() > 1e-3))
    rows = valid & ~elsewhere & (which[:, 1] == mi.Int32(si.prim_index).torch())
    uv = torch.stack((si.uv.x.torch(), si.uv.y.torch()), 1)
    return float(elsewhere.double().mean()), float((where[rows, 7:10].double() - to_torch3(si.sh_frame.n)[rows]).abs().max()), float((where[rows, 16:18] - uv[rows]).abs().max())


def linear(srgb):
    """The sRGB transfer, from bytes to linear numbers."""
    c = np.asarray(srgb, np.float64) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def apart(a, b, floor):
    """The largest difference of a from b by the size of b, a size below ``floor`` counted as that."""
    return float(((a - b).abs() / b.abs().clamp_min(floor)).max())


def frame_direction(z, phi):
    r = math.sqrt(max(1 - z * z, 0.))
    return r * math.cos(phi), r * math.sin(phi), z


EXAMPLE = """// A kernel of another source that uses the scene: of every ray, the radiance that its first hit sends back along it (the environment's where it
// meets nothing) and the diffuse reflectance at the hit.
#include "../physical/scene_kernel.cuh"
using namespace tracer;

KERNEL first_sight(unsigned n, Scene scene, const float *o, const float *d, float *radiance, float *reflectance) {
    LANE(n);
    const vec from = read3(o + 3 * size_t(lane)), way = read3(d + 3 * size_t(lane));
    float *L = radiance + 3 * size_t(lane), *a = reflectance + 3 * size_t(lane);
    a[0] = a[1] = a[2] = 0;
    const Hit hit = nearest(scene.world, from, way, 0, FAR);
    if (hit.prim < 0) return escaped(scene, way, L);
    const Surface x = surface(scene, hit);
    emitted(scene, x, -1 * way, L);
    diffuse_reflectance(scene, x.material, x.u, x.v, to_local(x, -1 * way), a);
}
"""


@unittest.skipUnless(torch.cuda.is_available() and mi.variant().startswith("cuda"), "the kernels run on the GPU")
class SceneKernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.scene, cls.adapter, cls.carrier = made(cls.folder)
        cls.kernels = sk.KernelScene(cls.adapter, cls.carrier)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.kernels = None
        gc.collect()

    def material(self, name):
        return self.kernels.material_ids.index(name)

    def bsdf(self, name):
        return self.kernels.parts.bsdfs[self.material(name)]

    def rand(self, *shape, seed=0):
        return torch.rand(shape, generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda", dtype=F32)

    # ------------------------------------------------------------------------------------------------ hits
    def test_a_ray_meets_what_mitsuba_s_ray_meets(self):
        ks, n = self.kernels, 400000
        o, d = rays(self.scene, n, 1)
        which, where = ks.meets(o, d)
        si = seen(self.scene, o, d)
        valid, shape, prim = si.is_valid().torch().bool(), ks.shape_of(si), mi.Int32(si.prim_index).torch()
        self.assertGreater(int(valid.sum()), n // 2)
        self.assertTrue(torch.equal(which[:, 0].long(), shape))                                         # the same shape, or nothing, for every ray
        self.assertTrue(torch.equal(which[valid, 1], prim[valid]))                                      # the same triangle: Mitsuba's prim_index
        for k, name in enumerate(ks.shape_ids):
            self.assertGreater(int((shape == k).sum()), 300, name)
        w = where.double()
        # Mitsuba meets the triangles of a mesh as the kernels do, and its rectangle by a rule of its own (the ray in the rectangle's frame): there the two agree as far as float32 carries
        flat = valid & (which[:, 5] & sk.QUAD != 0)
        mesh = valid & ~flat
        self.assertTrue(torch.equal(w[mesh, 0], si.t.torch().double()[mesh]))                           # measured: the same distance to the bit
        uv = torch.stack((si.uv.x.torch(), si.uv.y.torch()), 1).double()
        for what, ours, theirs, limit, loose in (("distance", w[:, :1], si.t.torch().double()[:, None], 1e-30, 2e-4), ("point", w[:, 1:4], to_torch3(si.p), 2e-6, 2e-4),
                                                 ("normal of the triangle", w[:, 4:7], to_torch3(si.n), 1e-6, 1e-6), ("shading normal", w[:, 7:10], to_torch3(si.sh_frame.n), 1e-6, 1e-6),
                                                 ("s", w[:, 10:13], to_torch3(si.sh_frame.s), 2e-6, 2e-6), ("t", w[:, 13:16], to_torch3(si.sh_frame.t), 2e-6, 2e-6), ("uv", w[:, 16:18], uv, 2e-6, 1e-4)):
            print(what, float((ours - theirs)[mesh].abs().max()), float((ours - theirs)[flat].abs().max()))
            self.assertLess(float((ours - theirs)[mesh].abs().max()), limit, what)
            self.assertLess(float((ours - theirs)[flat].abs().max()), loose, what)
        # what the shapes are to the kernels
        flags = {name: int(which[shape == k][0, 5]) for k, name in enumerate(ks.shape_ids)}
        self.assertEqual(flags, dict(ball=sk.SMOOTH | sk.MAPPED, box=0, floor=sk.MAPPED | sk.TWO_SIDED, lamp=sk.SMOOTH | sk.MAPPED, mirror=sk.MAPPED, pearl=sk.SMOOTH | sk.MAPPED,
                                     plate=sk.MAPPED | sk.TWO_SIDED, sign=sk.MAPPED, wall=sk.MAPPED | sk.QUAD, wing=sk.MAPPED | sk.FLIPPED))
        on = which[:, 0].long().clamp_min(0)
        self.assertTrue(torch.equal(which[valid, 4].long(), torch.tensor([self.carrier.index.get(name, -1) for name in ks.shape_ids], device="cuda")[on][valid]))
        self.assertEqual({ks.shape_ids[k] for k in which[valid & (which[:, 3] >= 0), 0].unique().tolist()}, {"lamp", "sign"})
        self.assertEqual({ks.material_ids[k] for k in which[shape == ks.shape_ids.index("box"), 2].unique().tolist()}, {"white"})
        # the sides: rays that reach a smooth shape where its shading normal and its triangle's disagree about the side they come from are there, and are as Mitsuba has them
        d64 = d.double()
        twisted = valid & (((d64 * w[:, 4:7]).sum(1) < 0) != ((d64 * w[:, 7:10]).sum(1) < 0))
        self.assertGreater(int(twisted.sum()), 100)
        self.assertLess(float((w[:, 7:10] - to_torch3(si.sh_frame.n))[twisted].abs().max()), 1e-6)
        # a ray that is cut short, and one that asks only whether the way is free
        near = ks.meets(o, d, far=3.)[0][:, 0] >= 0
        self.assertTrue(torch.equal(near, valid & (w[:, 0] < 3.)))
        reach = (w[:, 0] * self.rand(n, seed=3).double() * 2).to(F32).contiguous()
        self.assertTrue(torch.equal(ks.free_ways(o, d, reach), ~valid | (reach.double() <= w[:, 0])))

    def test_the_triangles_and_their_texture_coordinates_are_those_of_the_files(self):
        """The triangle k of a shape is the k-th face of its file, for Mitsuba (prim_index, by the test above), for the kernels and for the carrier; and Mitsuba's loader
        turns the second texture coordinate of an OBJ file over (v = 1 - vt), which the kernels take from it."""
        ks, parts = self.kernels, self.kernels.parts
        tiles, paint, glow, heaven = pictures()
        meshes = dict(floor=quad((-2.5, -2.5, 0.), (5, 0, 0), (0, 5, 0), 4, 4, repeat=2.5), ball=sphere(.55, (-.9, -.2, .55)), box=box((.35, .3, .4), (.9, .3, .41)))
        face, position = parts.members["face"].cpu().numpy(), parts.members["position"].cpu().numpy()
        for name, (V, F, N, T) in meshes.items():
            k = ks.shape_ids.index(name)
            ours = position[face[parts.first_face[k]:parts.first_face[k + 1]]]
            np.testing.assert_allclose(ours, V[F], rtol=0, atol=1e-6)
            i = self.carrier.index[name]
            mesh = self.carrier.specs[i].mesh
            np.testing.assert_allclose(np.asarray(mesh.vertices)[np.asarray(mesh.faces)], V[F], rtol=0, atol=1e-6)
        x = torch.tensor([[-1.9, .7], [.3, -2.2], [2.1, 1.3]], dtype=F32, device="cuda")
        o = torch.cat((x, torch.ones_like(x[:, :1])), 1).contiguous()
        which, where = ks.meets(o, torch.tensor([[0., 0., -1.]], dtype=F32, device="cuda").expand(3, 3).contiguous())
        self.assertEqual(which[:, 0].tolist(), [ks.shape_ids.index("floor")] * 3)
        vt = torch.stack((2.5 * (x[:, 0] + 2.5) / 5 - .25, 2.5 * (x[:, 1] + 2.5) / 5), 1)
        torch.testing.assert_close(where[:, 16:18], torch.stack((vt[:, 0], 1 - vt[:, 1]), 1), rtol=0, atol=1e-6)

    # ------------------------------------------------------------------------------------------------ textures
    def test_a_texture_is_read_as_mitsuba_reads_it(self):
        ks, table = self.kernels, self.kernels.parts.members["material"]
        tiles, paint, glow, heaven = pictures()
        # at the middles of the texels: the numbers of the image, row 0 at v = 0; bytes of a file are sRGB and come out linear, a raw image as it is
        for name, picture, scale, expected in (("tiles", tiles, (1., 1.), linear(tiles)), ("glaze", paint, (3., 2.), paint)):
            H, W = picture.shape[:2]
            i, j = torch.meshgrid(torch.arange(W, device="cuda"), torch.arange(H, device="cuda"), indexing="xy")
            uv = torch.stack((((i + .5) / W + 2) / scale[0], ((j + .5) / H - 1) / scale[1]), -1).reshape(-1, 2).to(F32).contiguous()
            got = ks.texels(int(table[self.material(name), 2]), uv).reshape(H, W, 3)
            print("texels", name, float((got.double().cpu() - torch.as_tensor(expected)).abs().max()))
            torch.testing.assert_close(got.double().cpu(), torch.as_tensor(expected, dtype=torch.float64), rtol=0, atol=2e-6)
        # everywhere: what Mitsuba's own texture gives (its reflectance of the material), between the texels and beyond the unit square
        n = 300000
        uv = (6 * self.rand(n, 2, seed=2) - 2.5).contiguous()
        wi = torch.tensor([[0., 0., 1.]], dtype=F32, device="cuda").expand(n, 3).contiguous()
        for name in ("tiles", "glaze"):
            ours = ks.responses(torch.full((n,), self.material(name), dtype=torch.int32, device="cuda"), uv, wi, wi)[2]
            theirs = sk.plugin_response(self.adapter, self.bsdf(name), uv, wi, wi)[2]
            print("texture", name, float((ours - theirs).abs().max()), float(theirs.mean()))
            self.assertLess(float((ours - theirs).abs().max()), 1e-6, name)
        # the radiance of the sign is a texture too
        u = self.rand(n, 2, seed=4)
        o = torch.tensor([-2.2, -1.6, .2], device="cuda") + u[:, :1] * torch.tensor([0, 1.2, 0], device="cuda") + u[:, 1:] * torch.tensor([.3, 0, .9], device="cuda")
        back = torch.nn.functional.normalize(torch.tensor([[.9, 0., -.3]], device="cuda"), dim=1).expand(n, 3)
        o, d = (o + .3 * back).contiguous(), (-back).contiguous()
        ours, theirs = ks.found(o, d)[0], found_by_mitsuba(self.scene, o, d)[0]
        self.assertGreater(float(theirs.min()), .4)
        print("sign", float((ours - theirs).abs().max()))
        self.assertLess(float((ours - theirs).abs().max()), 1e-5)

    # ------------------------------------------------------------------------------------------------ materials
    def test_every_material_answers_as_its_plugin_does(self):
        ks, n = self.kernels, 300000
        self.assertEqual(sorted(ks.material_ids), ["glaze", "gold", "lacquer", "paper", "sheen", "steel", "tiles", "white"])
        kinds = {name: (sk.KINDS[int(ks.parts.members["material"][k, 0])], int(ks.parts.members["material"][k, 1])) for k, name in enumerate(ks.material_ids)}
        self.assertEqual(kinds, dict(glaze=("plastic", sk.NONLINEAR), gold=("conductor", sk.BOTH_SIDES | sk.GGX), lacquer=("plastic", sk.BOTH_SIDES | sk.GGX), paper=("diffuse", 0),
                                     sheen=("plastic", 0), steel=("conductor", 0), tiles=("diffuse", sk.BOTH_SIDES), white=("diffuse", 0)))
        for k, name in enumerate(ks.material_ids):
            alpha = float(ks.parts.members["matter"][k, sk.F_ALPHA]) if kinds[name][0] != "diffuse" else None
            wi, wo = sk.direction_pairs(n, alpha, seed=20 + k)
            uv = (4 * self.rand(n, 2, seed=40 + k) - 1.5).contiguous()
            value, density, reflectance = ks.responses(torch.full((n,), k, dtype=torch.int32, device="cuda"), uv, wi, wo)
            expected, pdf, colour = sk.plugin_response(self.adapter, self.bsdf(name), uv, wi, wo)
            lit = expected.sum(1) > 0
            self.assertGreater(int(lit.sum()), n // 3, name)
            self.assertTrue(bool((value[~lit] == 0).all()), name)                                       # nothing where the plugin gives nothing: from behind, through the surface
            floor = 1e-3 * float(expected[lit].mean())
            print(name, "value", apart(value, expected, floor), "pdf", apart(density, pdf, 1e-3 * float(pdf[lit].mean())), "reflectance", apart(reflectance, colour, 1e-3), "largest", float(expected.max()), "mean", float(expected[lit].mean()))
            self.assertLess(apart(value, expected, floor), 1e-4, name)
            self.assertLess(apart(density, pdf, 1e-3 * float(pdf[lit].mean())), 1e-4, name)
            self.assertLess(apart(reflectance, colour, 1e-3), 1e-4, name)
            sides = wi[:, 2] < 0
            self.assertEqual(bool((value[sides].sum(1) > 0).any()), bool(kinds[name][1] & sk.BOTH_SIDES), name)

    def test_directions_are_drawn_from_a_material_with_the_density_that_it_reports(self):
        ks, n, cells, fine = self.kernels, 1000000, 16, 12
        for k, name in enumerate(ks.material_ids):
            kind, flags = sk.KINDS[int(ks.parts.members["material"][k, 0])], int(ks.parts.members["material"][k, 1])
            alpha = float(ks.parts.members["matter"][k, sk.F_ALPHA])
            material = torch.full((n,), k, dtype=torch.int32, device="cuda")
            for case, (z, phi) in enumerate(((.95, .3), (.5, 2.), (.12, 4.))):
                side = -1. if (flags & sk.BOTH_SIDES and case == 1) else 1.
                at = torch.tensor(frame_direction(z, phi), dtype=torch.float64, device="cuda") * torch.tensor([1., 1., side], dtype=torch.float64, device="cuda")
                wi = at.to(F32).expand(n, 3).contiguous()
                uv = torch.full((n, 2), .37, dtype=F32, device="cuda")
                wo, weight, density, shiny = ks.scatters(material, uv, wi, self.rand(n, 3, seed=7 + case + 10 * k))
                drawn = density > 0
                self.assertGreater(int(drawn.sum()), .5 * n, name)
                self.assertTrue(bool((wo[drawn, 2] * side > 0).all()), name)                            # on the side of wi
                self.assertLess(float((wo[drawn].norm(dim=1) - 1).abs().max()), 1e-5)
                # the weight is the value by the density, both as ``responses`` gives them for the direction
                value, again, _ = ks.responses(material, uv, wi, wo.to(F32).contiguous())
                self.assertLess(apart(density[drawn], again[drawn], 1e-30), 1e-5, name)
                self.assertLess(float((weight * density[:, None] - value)[drawn].abs().max() / value[drawn].abs().max()), 1e-5, name)
                # the mean weight is the share of the light that the material sends back: Mitsuba's own draws give the same within their noise
                si = dr.zeros(mi.SurfaceInteraction3f, n)
                si.wi, si.uv = to_dr3(wi), mi.Point2f(.37, .37)
                r = self.rand(n, 3, seed=90 + case + 10 * k)
                theirs = to_torch_rgb(self.bsdf(name).sample(mi.BSDFContext(), si, mi.Float(r[:, 0].contiguous()), mi.Point2f(mi.Float(r[:, 1].contiguous()), mi.Float(r[:, 2].contiguous())), True)[1])
                ours = torch.where(drawn[:, None], weight, 0.)
                noise = (ours.var(0) / n + theirs.var(0) / n).sqrt() + 1e-6 * theirs.mean(0)            # (a matte material's weight is one number)
                print(name, case, "albedo", ours.mean(0).tolist(), theirs.mean(0).tolist(), "z", ((ours.mean(0) - theirs.mean(0)) / noise).tolist())
                self.assertLess(float(((ours.mean(0) - theirs.mean(0)).abs() / noise).max()), 4.5, (name, case))
                self.assertLess(float((noise / theirs.mean(0)).max()), .01)                             # (the comparison sees a hundredth)
                local = wo * torch.tensor([1., 1., side], dtype=torch.float64, device="cuda")
                up = at * torch.tensor([1., 1., side], dtype=torch.float64, device="cuda")
                if kind != "diffuse":
                    # where the lobe is: the draws counted in cells of the slope of the normal that reflects wi to them, against the density summed over each cell
                    h = torch.nn.functional.normalize(local + up, dim=1)
                    slope = -h[:, :2] / h[:, 2:] / alpha
                    cell = torch.floor((slope + 4) / 8 * cells).long()
                    inside = drawn & (cell >= 0).all(1) & (cell < cells).all(1)
                    counted = torch.bincount((cell[inside, 0] * cells + cell[inside, 1]), minlength=cells * cells).double()
                    g = (torch.arange(cells * fine, device="cuda", dtype=torch.float64) + .5) / (cells * fine) * 8 - 4
                    sx, sy = torch.meshgrid(g, g, indexing="ij")
                    m = torch.nn.functional.normalize(torch.stack((-alpha * sx, -alpha * sy, torch.ones_like(sx)), -1).reshape(-1, 3), dim=1)
                    cosine = (m * up).sum(1, keepdim=True)
                    to = (2 * cosine * m - up) * torch.tensor([1., 1., side], dtype=torch.float64, device="cuda")
                    p = ks.responses(material[:len(to)], uv[:len(to)], wi[:len(to)], to.to(F32).contiguous())[1]
                    p = (p * (4 * cosine[:, 0].clamp_min(0) * m[:, 2] ** 3 * alpha ** 2) * (8 / (cells * fine)) ** 2).reshape(cells, fine, cells, fine)       # by the solid angle of wo that a piece of the slope plane is
                    expected = n * p.sum((1, 3)).reshape(-1)
                    whole = ((p > 0).sum((1, 3)) == fine * fine).reshape(-1)                             # (a cell that the horizon cuts is left to the sum of all cells)
                    off = (counted - expected).abs() / expected.clamp_min(25).sqrt()
                    print(name, case, "lobe", float(off[whole].max()), float(off.max()), "in the window", float(counted.sum() / n), float(expected.sum() / n), int(whole.sum()))
                    self.assertGreater(float(expected.sum()), .2 * n * (1 if kind == "conductor" else .02), (name, case))
                    self.assertGreater(int(whole.sum()), cells * cells // 3)
                    self.assertLess(float(off[whole].max()), 5., (name, case))
                    self.assertLess(abs(float(counted.sum() - expected.sum())) / math.sqrt(float(expected.sum())), 5., (name, case))
                if kind != "conductor":
                    # the matte part: the draws that are not from the coat lie as the cosine has them
                    matte = drawn & ~shiny
                    zc, pc = 8, 8
                    cell = torch.floor(local[matte, 2] ** 2 * zc).long().clamp(0, zc - 1) * pc + torch.floor((torch.atan2(local[matte, 1], local[matte, 0]) / (2 * math.pi) % 1) * pc).long().clamp(0, pc - 1)
                    counted = torch.bincount(cell, minlength=zc * pc).double()
                    expected = float(matte.sum()) / (zc * pc)
                    print(name, case, "matte", float(((counted - expected).abs() / math.sqrt(expected)).max()), float(matte.sum() / n))
                    self.assertLess(float(((counted - expected).abs() / math.sqrt(expected)).max()), 5., (name, case))
            # from behind, a material with one side draws nothing
            if not flags & sk.BOTH_SIDES:
                wi = torch.tensor([[.3, .1, -.8]], dtype=F32, device="cuda").expand(1000, 3).contiguous()
                self.assertFalse(bool((ks.scatters(material[:1000], uv[:1000], wi, self.rand(1000, 3))[2] > 0).any()), name)

    # ------------------------------------------------------------------------------------------------ emitters
    def test_the_environment_and_the_lights_shine_as_mitsuba_s_do(self):
        ks, n = self.kernels, 400000
        gen = torch.Generator(device="cuda").manual_seed(5)
        d = torch.nn.functional.normalize(torch.randn((n, 3), generator=gen, device="cuda", dtype=torch.float64), dim=1).to(F32).contiguous()
        L, density = ks.skies(d)
        sky = self.scene.environment()
        expected, pdf = sk.plugin_sky(self.adapter, sky, d)
        chance = float(np.array(self.scene.pdf_emitter(mi.UInt32(ks.parts.sky))).reshape(-1)[0])
        self.assertAlmostEqual(chance, 1 / 3, places=6)
        by = ks.choices(torch.zeros((1, 3), dtype=F32, device="cuda"))[0]                               # (at the origin, where ``skies`` asks)
        self.assertAlmostEqual(float(by.sum()), 1., places=6)
        self.assertGreater(float(by.min()), .2 / 3 - 1e-6)                                              # none is left out
        chance = float(by[ks.parts.sky])
        print("sky", apart(L, expected, 1e-3 * float(expected.mean())), "density", apart(density, chance * pdf, 1e-3 * float(pdf.mean())), float(expected.max()), float(expected.mean()))
        self.assertLess(apart(L, expected, 1e-3 * float(expected.mean())), 2e-3)
        self.assertLess(float(((L - expected).abs() / expected.abs().clamp_min(1e-3 * float(expected.mean()))).mean()), 1e-5)
        self.assertLess(apart(density, chance * pdf, 1e-3 * float(pdf.mean())), 2e-3)
        self.assertGreater(float(expected.max()), 20.)                                                  # the sun was seen
        # rays through the scene: what they find of the lights, and how likely the direction was to be drawn towards them
        o, d = rays(self.scene, n, 8)
        o = torch.where(self.rand(n, 1, seed=6) < .5, torch.tensor([.3, -.2, 1.4], device="cuda"), o).contiguous()
        L, density = ks.found(o, d)
        expected, pdf, si = found_by_mitsuba(self.scene, o, d)
        shape = ks.shape_of(si)
        lamp, sign = shape == ks.shape_ids.index("lamp"), shape == ks.shape_ids.index("sign")
        self.assertGreater(int((lamp & (expected.sum(1) > 0)).sum()), 1000)
        self.assertGreater(int((sign & (expected.sum(1) > 0)).sum()), 1000)
        print("found", apart(L, expected, 1e-3), "density lamp", apart(density[~sign], pdf[~sign], 1e-4), float(pdf[lamp].max()))
        self.assertLess(apart(L, expected, 1e-3), 2e-3)
        by = 3 * ks.choices(o)[torch.arange(n, device="cuda"), torch.where(lamp, [ks.shape_ids[k] if k >= 0 else "" for k in ks.parts.members["light"][:, 1].tolist()].index("lamp"), int(ks.parts.sky))]
        self.assertLess(apart(density[~sign], (by * pdf)[~sign], 1e-4), 2e-3)                           # (Mitsuba chooses each as often as the others)
        self.assertTrue(bool((density[(expected.sum(1) == 0) & (shape >= 0)] == 0).all()))               # nothing from what does not shine towards the ray's start
        # the sign's radiance is a picture: Mitsuba would draw its points by the picture, the kernels draw them evenly on the triangles
        hit = sign & (expected.sum(1) > 0)
        p, normal = to_torch3(si.p)[hit], to_torch3(si.sh_frame.n)[hit]
        way = p - o[hit].double()
        even = ks.choices(o)[hit, [ks.shape_ids[k] if k >= 0 else "" for k in ks.parts.members["light"][:, 1].tolist()].index("sign")] * (way * way).sum(1) / (-(way * normal).sum(1) / way.norm(dim=1)) / 1.2 / math.sqrt(.3 ** 2 + .9 ** 2)
        self.assertLess(apart(density[hit], even, 1e-6), 1e-4)

    def test_directions_towards_the_emitters_are_drawn_with_the_density_that_is_reported(self):
        ks, n = self.kernels, 1000000
        tiles, paint, glow, heaven = pictures()
        for case, at in enumerate(((.3, -.2, 1.2), (-1.5, .5, .6))):
            p = torch.tensor([at], dtype=F32, device="cuda").expand(n, 3).contiguous()
            d, L, density, distance, light = ks.glows(p, self.rand(n, 3, seed=30 + case))
            share = torch.bincount(light.long(), minlength=3).double() / n
            self.assertLess(float((share - ks.choices(p[:1])[0]).abs().max()), 5 * math.sqrt(2 / 9 / n))        # each emitter as often as it says
            drawn = density > 0
            self.assertLess(float((d[drawn].double().norm(dim=1) - 1).abs().max()), 1e-5)
            # what was drawn is what a ray in that direction finds, with the density that is reported for it
            which, where = ks.meets(p, d)
            found, again = ks.found(p, d)
            names = [ks.shape_ids[k] if k >= 0 else "sky" for k in ks.parts.members["light"][:, 1].tolist()]
            aimed = torch.tensor([ks.shape_ids.index(name) if name != "sky" else -1 for name in names], device="cuda")[light.long()]
            clear = drawn & (which[:, 0] == aimed) & ((aimed < 0) | ((where[:, 0].double() - distance).abs() < 1e-4 * distance))
            self.assertGreater(int(clear.sum()), .3 * int(drawn.sum()))                                     # (enough of them; what stands in the way of the light that brings most does not count for the choice)
            off, steep = (density - again).abs() / again.clamp_min(1e-30), clear & (density > 20 * density[clear].median())       # steep: a light seen along its surface, where the density has no bound
            print("glows", case, float(off[clear & ~steep].max()), float(off[clear].mean()), float(steep.sum() / clear.sum()), apart(L[clear], found[clear], 1e-3), float(clear.sum() / n), float(drawn.sum() / n))
            self.assertLess(float(off[clear & ~steep].max()), 2e-2)
            self.assertLess(float(off[clear].mean()), 1e-4)
            self.assertLess(float(steep.sum()), .01 * float(clear.sum()))
            self.assertLess(float(((L - found).abs() / found.abs().clamp_min(1e-3))[clear].mean()), 1e-5)   # (a place between two steps of a texture's weights may fall to either: 1 / 256 of a texel's difference)
            self.assertLess(apart(L[clear], found[clear], 1e-3), 2e-2)
            # the points of an area light lie evenly on it
            sheet = (light == names.index("sign"))
            q = p[sheet].double() + distance[sheet, None] * d[sheet].double() - torch.tensor([-2.2, -1.6, .2], dtype=torch.float64, device="cuda")
            a, b = q[:, 1] / 1.2, (q[:, 0] * .3 + q[:, 2] * .9) / (.3 ** 2 + .9 ** 2)
            counted = torch.bincount((a * 6).long().clamp(0, 5) * 6 + (b * 6).long().clamp(0, 5), minlength=36).double()
            self.assertLess(float(((counted - counted.sum() / 36).abs() / (counted.sum() / 36).sqrt()).max()), 5.)
            # .. on the lamp, triangle by triangle: those that look towards the point with all their corners get draws by their area
            k, parts = ks.shape_ids.index("lamp"), ks.parts
            face = parts.members["face"][parts.first_face[k]:parts.first_face[k + 1]].long()
            corners, normals = parts.members["position"].double()[face], parts.members["normal"].double()[face]
            area = .5 * torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]).norm(dim=1)
            way = torch.nn.functional.normalize(p[0].double() - corners, dim=2)
            towards = ((way * normals).sum(2) > .2).all(1)
            self.assertGreater(int(towards.sum()), 10)
            counted = torch.bincount(which[clear & (light == names.index("lamp")), 1].long(), minlength=len(face)).double()[towards]
            expected = float((light == names.index("lamp")).sum()) * area[towards] / area.sum()
            print("lamp", float(((counted - expected).abs() / expected.sqrt()).max()), float(expected.min()))
            self.assertLess(float(((counted - expected).abs() / expected.sqrt()).max()), 5.)
            # the directions of the environment: counted in the cells of its map, against the luminance of the cells
            sky = drawn & (light == names.index("sky"))
            turn = ks.parts.members["sky_turn"][1].double()
            local = d[sky].double() @ turn.T
            H, W = heaven.shape[0], heaven.shape[1] + 1
            a, b = (torch.atan2(local[:, 0], -local[:, 2]) / (2 * math.pi) - .5 / (W - 1)) % 1, torch.acos(local[:, 1].clamp(-1, 1)) / math.pi       # (the nodes lie half a column further around)
            cell = (b * (H - 1)).long().clamp(0, H - 2) * (W - 1) + (a * (W - 1)).long().clamp(0, W - 2)
            counted = torch.bincount(cell, minlength=(H - 1) * (W - 1)).double()
            node = ks.parts.members["sky_node"].double().reshape(H, W)
            expected = (node[:-1, :-1] + node[:-1, 1:] + node[1:, :-1] + node[1:, 1:]).reshape(-1)
            expected = expected / expected.sum() * counted.sum()
            print("sky cells", float(((counted - expected).abs() / expected.clamp_min(25).sqrt()).max()))
            self.assertLess(float(((counted - expected).abs() / expected.clamp_min(25).sqrt()).max()), 5.)

    def test_direct_light_is_what_mitsuba_s_own_estimate_gives(self):
        """The light of one bounce along rays through the scene: the kernel's estimate (its emitter sampling, its material sampling, its shadow rays) and that of
        Mitsuba's direct integrator are two estimates of one number for every ray; their difference, summed over the rays that meet a shape, is within its noise."""
        ks, n, samples, passes = self.kernels, 200000, 4, 6
        o, d = rays(self.scene, n, 21)
        which, where = ks.meets(o, d)
        ours = torch.zeros((n, 3), dtype=torch.float64, device="cuda")
        for k in range(passes):
            ours += ks.direct(o, d, samples=samples, seed=100 + k).double() / passes
        theirs = direct_by_mitsuba(self.scene, o, d, samples, passes, 77)
        self.assertTrue(bool(torch.isfinite(ours).all()))
        level = theirs[which[:, 0] >= 0].mean(0)
        for k, name in enumerate(["nothing", *ks.shape_ids], -1):
            rows = which[:, 0] == k
            a, b = ours[rows], theirs[rows]
            if name == "nothing":
                self.assertLess(apart(a, b, 1e-3 * float(b.mean())), 2e-3)                               # the environment itself
                continue
            noise = ((a - b).var(0) / len(a)).sqrt()
            z = (a.mean(0) - b.mean(0)) / noise
            print(name, len(a), "mean", b.mean(0).tolist(), "z", z.tolist(), "noise by mean", (noise / b.mean(0)).tolist())
            self.assertLess(float(z.abs().max()), 4.5, name)
            self.assertLess(float((noise / torch.maximum(b.mean(0), .1 * level)).max()), .02, name)      # (the comparison sees a fiftieth of the light on every shape)
        # a shape with one side whose shading normal looks away from the ray is dark, whatever its triangle says: for Mitsuba and here
        away = (which[:, 0] >= 0) & ((d.double() * where[:, 7:10].double()).sum(1) > 0) & (which[:, 5] & sk.TWO_SIDED == 0) & (which[:, 3] < 0)
        away &= ~torch.isin(which[:, 2], torch.tensor([self.material(name) for name in ("lacquer", "gold", "tiles")], dtype=torch.int32, device="cuda"))
        behind = away & ((d.double() * where[:, 4:7].double()).sum(1) < 0)
        self.assertGreater(int(behind.sum()), 100)                                                      # .. with the triangle towards the ray, on the round shapes
        self.assertEqual((float(ours[away].abs().max()), float(theirs[away].abs().max())), (0., 0.))

    # ------------------------------------------------------------------------------------------------ edits
    def test_the_shapes_follow_the_carrier_s_poses(self):
        folder = tempfile.mkdtemp()
        try:
            scene, adapter, carrier = made(folder)
            ks = sk.KernelScene(adapter, carrier, loose=("box",))
            self.assertEqual([ks.shape_ids[k] for k in ks.loose], ["box"])
            self.assertFalse(ks.follow())
            n = 200000
            o, d = rays(scene, n, 31)

            def compare():
                which, where = ks.meets(o, d)
                si = seen(scene, o, d)
                valid = si.is_valid().torch().bool()
                self.assertTrue(torch.equal(which[:, 0].long(), ks.shape_of(si)))
                self.assertTrue(torch.equal(which[valid, 1], mi.Int32(si.prim_index).torch()[valid]))
                valid &= which[:, 5] & sk.QUAD == 0                                                    # (the rectangle stands, and the test of the hits has it)
                w = where.double()
                uv = torch.stack((si.uv.x.torch(), si.uv.y.torch()), 1).double()
                # (the tangent of a shape without texture coordinates is Mitsuba's choice for the normal, which turns over where the normal has no z: there it follows a rounding)
                firm = (((which[:, 5] & sk.MAPPED) != 0) | (w[:, 6].abs() > 1e-4))[:, None]
                out = [float((a - b)[valid].abs().max()) for a, b in ((w[:, 0], si.t.torch().double()), (w[:, 1:4], to_torch3(si.p)), (w[:, 4:7], to_torch3(si.n)),
                                                                      (w[:, 7:10], to_torch3(si.sh_frame.n)), (torch.where(firm, w[:, 10:13], 0.), torch.where(firm, to_torch3(si.sh_frame.s), 0.)), (w[:, 16:18], uv))]
                self.assertGreater(int((firm[:, 0] & valid & (which[:, 5] & sk.MAPPED == 0)).sum()), 1000)
                print("moved", out)
                return which, out

            def turn(angle, axis, shift, about):
                """The motion that turns by an angle (degrees) around an axis through ``about`` and then shifts."""
                x, y, z = np.array(axis, np.float64) / np.linalg.norm(axis)
                K, m = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]), np.eye(4)
                m[:3, :3] = np.eye(3) + math.sin(math.radians(angle)) * K + (1 - math.cos(math.radians(angle))) * K @ K
                m[:3, 3] = np.array(about) - m[:3, :3] @ np.array(about) + np.array(shift)
                return m
            before = compare()[0]
            steps = ({"box": turn(35., [0, 0, 1], (.2, -.5, .3), (.9, .3, .41))},                                                    # the shape that was named as one that moves
                     {"ball": turn(70., [1, 1, 0], (.4, .9, .2), (-.9, -.2, .55)), "box": turn(-20., [0, 1, 0], (-.3, .2, .6), (.9, .3, .41))},        # one that was not, and the first again
                     {"wing": turn(15., [0, 0, 1], (.1, 0, -.2), (-1.9, .9, .9)), "floor": turn(0., [0, 0, 1], (0, 0, -.05), (0, 0, 0))})
            for step in steps:
                adapter.place(carrier, step)
                self.assertTrue(ks.follow())
                self.assertFalse(ks.follow())
                which, out = compare()
                # Mitsuba meets a moved triangle in the world, the kernels where it was loaded: the weights of the hit differ in their last bits, and with them all that they blend
                for value, limit in zip(out, (1e-4, 1e-4, 2e-6, 1e-4, 1e-4, 1e-4)):
                    self.assertLess(value, limit)
            self.assertEqual(sorted(ks.shape_ids[k] for k in ks.loose), ["ball", "box", "floor", "wing"])
            self.assertGreater(int((which[:, 0] != before[:, 0]).sum()), n // 50)                         # the edits changed what the rays meet
            # what starts to move by one motion is one body, until its shapes part
            self.assertEqual([[ks.shape_ids[k] for k in body] for body in ks.bodies], [[ks.shape_ids[k]] for k in ks.loose])
            fresh, together = sk.KernelScene(adapter, carrier, loose=("box",)), turn(25., [0, 1, 1], (.1, .2, .1), (0, 0, 0))
            names = lambda: sorted(sorted(fresh.shape_ids[k] for k in body) for body in fresh.bodies)
            self.assertEqual(names(), [["ball"], ["box"], ["floor"], ["wing"]])                                   # (as it finds them: each at a pose of its own)
            adapter.place(carrier, {name: np.eye(4) for name in ("box", "ball", "wing", "floor")})
            fresh = sk.KernelScene(adapter, carrier, loose=("box",))
            self.assertEqual((names(), fresh.structures, fresh.divisions), ([["box"]], 1, 1))
            for step, want, counts in (({"ball": together, "box": together, "wing": together}, [["ball", "box", "wing"]], (2, 2)), ({"ball": np.eye(4), "box": np.eye(4), "wing": np.eye(4)}, [["ball", "box", "wing"]], (2, 2)),
                                       ({"ball": together, "box": together, "wing": steps[2]["wing"]}, [["ball", "box"], ["wing"]], None), ({"wing": together}, [["ball", "box"], ["wing"]], None)):
                adapter.place(carrier, step)
                self.assertTrue(fresh.follow())
                self.assertEqual(names(), want)
                if counts is not None:
                    self.assertEqual((fresh.structures, fresh.divisions), counts)
                which = fresh.meets(o, d)[0]
                self.assertTrue(torch.equal(which[:, 0].long(), fresh.shape_of(seen(scene, o, d))))
                kinds = [set(fresh.kinds[body].tolist()) for body in fresh.bodies]                           # a bit for each body, the first one for what stands
                self.assertEqual((len(kinds), {len(k) for k in kinds}), (len(set().union(*kinds)), {1}))
                self.assertEqual([k for k in range(len(fresh.shape_ids)) if fresh.kinds[k] == sk.STANDING], sorted(set(range(len(fresh.shape_ids))) - set(fresh.loose)))
                boxes, of, first = fresh.body_boxes()
                self.assertEqual((sorted(set(of[:first].tolist())), sorted(set(of.tolist()))), (fresh.loose, list(range(len(fresh.shape_ids)))))
                p, inside = to_torch3(seen(scene, o, d).p), which[:, 0].long()
                for k in range(len(fresh.shape_ids)):                                                        # every point of a shape lies in one of its boxes
                    x, own = p[inside == k][:, None], torch.tensor(boxes[of == k], device="cuda")
                    self.assertTrue(bool(((x >= own[:, :3]) & (x <= own[:, 3:])).all(2).any(1).all()))
            self.assertEqual(fresh.structures, 2)                                                            # (that a body parts does not concern what stands)
            # back where everything was loaded: the first answers again
            adapter.place(carrier, {name: np.eye(4) for name in ("box", "ball", "wing", "floor")})
            self.assertTrue(ks.follow())
            self.assertTrue(torch.equal(ks.meets(o, d)[0][:, :2], before[:, :2]))
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_the_sides_of_a_hit_are_those_of_the_carrier_s_rule(self):
        """tracer::face against tracing.facing: a carrier surface with two sides that is met from behind shows a front to what follows."""
        from coflo.physical.tracing import facing
        ks, n = self.kernels, 200000
        o, d = rays(self.scene, n, 41)
        plain, where = ks.meets(o, d, oriented=True)
        si = seen(self.scene, o, d)
        valid = si.is_valid().torch().bool()
        before = to_torch3(si.sh_frame.n)
        si = facing(self.adapter, si, self.adapter.shape_index(si), to_dr3(d))
        w = where.double()
        for ours, theirs in ((w[:, 4:7], to_torch3(si.n)), (w[:, 7:10], to_torch3(si.sh_frame.n)), (w[:, 10:13], to_torch3(si.sh_frame.s)), (w[:, 13:16], to_torch3(si.sh_frame.t))):
            self.assertLess(float((ours - theirs)[valid].abs().max()), 2e-6)
        turned = valid & ((before * to_torch3(si.sh_frame.n)).sum(1) < 0)
        self.assertGreater(int(turned.sum()), 1000)
        self.assertEqual({ks.shape_ids[k] for k in plain[turned, 0].unique().tolist()}, {"floor", "plate"})        # (the pearl has a material with two sides, but is closed)

    def test_the_carrier_s_address_of_a_hit_is_found_in_the_kernel_that_traces_the_ray(self):
        ks, car, n = self.kernels, self.carrier, 200000
        o, d = rays(self.scene, n, 51)
        patch, bins, q, cosine, hit = ks.addressed(o, d)
        which, where = ks.meets(o, d)
        on = which[:, 4] >= 0
        self.assertTrue(torch.equal(hit[:, 0], torch.where(which[:, 0] >= 0, which[:, 4], -1)))
        self.assertTrue(torch.equal(hit[on, 1], which[on, 1]))
        self.assertTrue(bool((patch[~on] == -1).all()))
        self.assertGreater(int(on.sum()), n // 2)
        expected = car.address(which[on, 4].long(), where[on, 1:4].double(), -d[on].double(), which[on, 1].long())
        answered = patch[on] >= 0
        flat = which[on, 5] & sk.QUAD != 0
        print("address", int(on.sum()), int((~answered).sum()), int(flat.sum()))
        # every hit is answered where the ray is traced: on the meshes by their charts, on the rectangle (which the carrier addresses by a grid) by its own rule
        self.assertGreater(int(flat.sum()), 1000)
        self.assertTrue(bool(answered.all()))
        self.assertTrue(torch.equal(patch[on], expected[0]))
        self.assertTrue(torch.equal(bins[on], expected[1]))
        torch.testing.assert_close(q[on][~flat], expected[2][~flat], rtol=0, atol=1e-12)
        torch.testing.assert_close(q[on][flat], expected[2][flat], rtol=0, atol=1e-9)                    # (the carrier's sums and the kernel's are rounded apart: measured 1e-13)
        torch.testing.assert_close(cosine[on], expected[3], rtol=0, atol=1e-12)

    def test_the_carrier_s_rectangles_are_addressed_by_a_kernel_as_by_the_carrier(self):
        """atlas::rectangle against SurfaceCarrier.address_by_charts: rectangles that are stretched and turned, one of them with a back, before and after edits."""
        from coflo.geometry.mesh_address import mesh_address
        from coflo.geometry.surfaces import SurfaceSpec
        from tests.test_coflo_mesh_carrier import cube, rigid
        stretched = lambda pose, sx, sy: np.asarray(pose, np.float64) @ np.diag([sx, sy, 1., 1.])
        tilted = lambda pose: np.array([[1., 0, 0, 0], [0, .8, -.6, 0], [0, .6, .8, 0], [0, 0, 0, 1]]) @ np.asarray(pose, np.float64)
        car = SurfaceCarrier([SurfaceSpec("floor", "rect", stretched(rigid(.4, (.2, -.1, 0.)), 2.3, .7), .5), SurfaceSpec("screen", "rect", stretched(tilted(rigid(-1.1, (.5, .4, 1.))), .6, 1.9), .3, None, True),
                              SurfaceSpec("cube", "mesh", rigid(1.1, (.5, .4, .3)), .2, cube(.2))], device="cuda")
        fast, n = mesh_address(car), 60000
        gen = torch.Generator(device="cuda").manual_seed(4)
        rand = lambda *shape: torch.rand(shape, generator=gen, device="cuda", dtype=torch.float64)
        zero = torch.zeros(n, dtype=torch.long, device="cuda")
        for step in (None, ("screen", stretched(rigid(.7, (-.3, .2, .5)), .6, 1.9)), ("floor", stretched(tilted(rigid(2.1, (0., .3, -.2))), 2.3, .7))):
            if step is not None:
                car.set_pose(*step)
            surface = (rand(n) < .5).long()
            local = torch.cat((2 * rand(n, 2) - 1, torch.zeros((n, 1), dtype=torch.float64, device="cuda")), 1)       # points of the rectangle in its own frame
            world = torch.stack([car.world[i][0] for i in (0, 1)]).cuda()[surface]
            point = (world[:, :3, :3] @ local[..., None])[..., 0] + world[:, :3, 3]
            away = torch.nn.functional.normalize(torch.randn((n, 3), generator=gen, device="cuda", dtype=torch.float64), dim=1)        # from either side
            patch, bins, q, cosine, done = fast.located(surface, point, away, zero)
            expected = car.address_by_charts(surface, point, away, zero)
            self.assertTrue(bool(done.all()))
            same = (patch == expected[0]) & (bins == expected[1])
            print("rectangles", int((~same).sum()), float((q - expected[2])[same].abs().max()), float((cosine - expected[3]).abs().max()))
            self.assertLess(int((~same).sum()), 5)                                                      # (a point on the line between two patches or two bins)
            torch.testing.assert_close(q[same], expected[2][same], rtol=0, atol=1e-9)                    # measured 1e-13
            torch.testing.assert_close(cosine, expected[3], rtol=0, atol=1e-12)
            back = patch[surface == 1] >= car.face_base[car._surface_faces[1][1]]
            self.assertGreater(int(back.sum()), n // 8)                                                 # both sides of the screen were asked
            self.assertGreater(int((~back).sum()), n // 8)
            self.assertGreater(len(torch.unique(patch)), 40)
        # the call of a MeshAddress itself leaves rectangles to the carrier, as it did
        again = car.address(surface, point, away, zero)
        self.assertEqual(fast.answered, 0)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(again, expected)))

    # ------------------------------------------------------------------------------------------------ numbers
    def test_the_random_numbers_are_functions_of_lane_dimension_and_seed(self):
        ks, n = self.kernels, 1 << 20
        a = ks.numbers(n, 3, 7)
        self.assertTrue(torch.equal(a, ks.numbers(n, 3, 7)))
        self.assertTrue(torch.equal(a[1000:], ks.numbers(n - 1000, 3, 7, first=1000)))
        self.assertGreaterEqual(float(a.min()), 0.)
        self.assertLess(float(a.max()), 1.)
        mixed = lambda x: (lambda x: x ^ (x >> 16))((lambda x: (x * 0x846ca68b) & 0xffffffff)((lambda x: x ^ (x >> 15))((lambda x: (x * 0x7feb352d) & 0xffffffff)(x ^ (x >> 16)))))
        number = lambda lane, dimension, seed: (mixed((mixed(lane ^ ((0x9e3779b9 * (seed + 1)) & 0xffffffff)) + 0x85ebca6b * (dimension + 1)) & 0xffffffff) >> 8) / (1 << 24)
        self.assertEqual(a[[0, 1, 77, n - 1]].tolist(), [number(lane, 3, 7) for lane in (0, 1, 77, n - 1)])
        streams = [a, ks.numbers(n, 4, 7), ks.numbers(n, 3, 8), ks.numbers(n, 0, 0), ks.numbers(n, 1, 0)]
        for x in streams:
            self.assertLess(abs(float(x.double().mean()) - .5), 5 / math.sqrt(12 * n))
            counted = torch.bincount((x * 64).long(), minlength=64).double()
            self.assertLess(float(((counted - n / 64).abs() / math.sqrt(n / 64)).max()), 5.)
        for i in range(len(streams)):
            for j in range(i):
                x, y = streams[i].double() - .5, streams[j].double() - .5
                self.assertLess(abs(float((x * y).mean()) * 12), 5 / math.sqrt(n))                        # no two of them go together
                counted = torch.bincount((streams[i] * 16).long() * 16 + (streams[j] * 16).long(), minlength=256).double()
                self.assertLess(float(((counted - n / 256).abs() / math.sqrt(n / 256)).max()), 5.)
        self.assertLess(abs(float(((a[1:].double() - .5) * (a[:-1].double() - .5)).mean()) * 12), 5 / math.sqrt(n))        # nor a lane with the next

    # ------------------------------------------------------------------------------------------------ the gate, other sources
    def test_the_gate_says_what_the_kernels_do_not_know(self):
        folder = tempfile.mkdtemp()
        try:
            grey = dict(type="diffuse")
            part = lambda **more: dict(type="obj", filename=str(Path(folder) / "box.obj"), face_normals=True, **more)
            cases = (
                (dict(orb=dict(type="sphere", radius=.2, center=[0, 0, 3], bsdf=grey)), ["orb", "neither a triangle mesh nor a rectangle"]),
                (dict(glass=part(bsdf=dict(type="dielectric", id="window"))), ["window", "SmoothDielectric"]),
                (dict(coat=part(bsdf=dict(type="plastic", id="smooth coat"))), ["smooth coat", "SmoothPlastic"]),
                (dict(brushed=part(bsdf=dict(type="roughconductor", id="brushed", alpha_u=.1, alpha_v=.3))), ["brushed", "roughness"]),
                (dict(worn=part(bsdf=dict(type="roughplastic", id="worn", distribution="beckmann", sample_visible=False))), ["worn"]),
                (dict(spot=dict(type="point", position=[0, 0, 3], intensity=dict(type="rgb", value=[1., 1., 1.]))), ["PointLight"]),
                (dict(fog=part(bsdf=grey, interior=dict(type="homogeneous", albedo=dict(type="rgb", value=[.5, .5, .5])))), ["fog", "medium"]),
                (dict(two=part(bsdf=dict(type="twosided", id="two faced", bsdf_0=grey, bsdf_1=dict(type="diffuse", reflectance=dict(type="rgb", value=[.1, .1, .1]))))), ["two faced", "two different sides"]),
                (dict(orb=dict(type="sphere", radius=.2, center=[0, 0, 3], bsdf=grey), glass=part(bsdf=dict(type="dielectric", id="window"))), ["orb", "window"]),
                (dict(orb=dict(type="sphere", radius=.2, center=[0, 0, 3], bsdf=grey, emitter=dict(type="area", radiance=dict(type="rgb", value=[1., 1., 1.])))), ["orb", "area light"]),
                # pictures that Mitsuba reads in another way than the kernels: of a material, and of the radiance of a light (22 % and 31 % off)
                (dict(card=part(bsdf=dict(type="diffuse", id="card", reflectance=dict(type="bitmap", bitmap=mi.Bitmap(pictures()[1]), raw=True, filter_type="nearest")))), ["card", "bilinear and repeated"]),
                *((dict(sign=dict(type="obj", filename=str(Path(folder) / "sign.obj"), face_normals=True, bsdf=grey, emitter=dict(type="area", radiance=dict(type="bitmap", bitmap=mi.Bitmap(pictures()[2]), raw=True, **how)))),
                   ["sign", "radiance", "bilinear and repeated"]) for how in (dict(filter_type="nearest"), dict(wrap_mode="clamp"), dict(wrap_mode="mirror"))),
            )
            for more, words in cases:
                scene, adapter, carrier = made(folder, more=more)
                ok, why = sk.supported(adapter)
                print(why)
                self.assertFalse(ok, more)
                for word in words:
                    self.assertIn(word, why)
                self.assertEqual(len(why.split("; ")), len(more) + ("area light" in words), why)             # nothing else is blamed
                with self.assertRaises(sk.Unsupported) as raised:
                    sk.KernelScene(adapter, carrier)
                self.assertEqual(str(raised.exception), why)
                del scene, adapter, carrier
                gc.collect()
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_a_scene_that_cannot_be_read_is_one_that_is_not_supported(self):
        """Whatever a plugin that nobody thought of does to the reading: the caller keeps Mitsuba's path, and the reason names the error. What fails in a kernel is an error."""
        view = MeshSceneAdapter(self.scene, .5, mesh=dict(partition="atlas"))
        with mock.patch.object(sk, "_material", side_effect=KeyError("a strange plugin")):
            ok, why = sk.supported(view)
        self.assertFalse(ok)
        self.assertIn("KeyError: 'a strange plugin'", why)
        sk.forget(view)
        with mock.patch.object(sk, "responses", side_effect=RuntimeError("a launch that failed")), self.assertRaisesRegex(RuntimeError, "a launch"):
            sk.supported(view)
        self.assertEqual(sk.supported(view), (True, ""))
        self.assertEqual({name for name in view._kernel_parts.measured if name.startswith("light ")}, {"light lamp", "light sign"})
        self.assertLess(max(view._kernel_parts.measured[name] for name in ("light lamp", "light sign")), 1e-4)               # 1e-6

    def test_a_kernel_of_another_source_is_given_the_scene(self):
        """The example of the interface's description: a source of its own that includes scene_kernel.cuh, compiled with rays, launched with the scene."""
        folder = Path(tempfile.mkdtemp())
        try:
            home = Path(sk.__file__).parent
            for name in ("kernel.cuh", "scene_kernel.cuh"):                                             # (a source of the package reaches them by a path from its folder)
                shutil.copy(home / name, folder / name)
            (folder / "first_sight.cu").write_text(EXAMPLE.replace("../physical/scene_kernel.cuh", "scene_kernel.cuh"), encoding="utf8")
            program = Program(folder / "first_sight.cu")
            first_sight = ray_kernel(program, "first_sight")
            ks, n = self.kernels, 100000
            o, d = rays(self.scene, n, 71)
            radiance, reflectance = torch.empty((n, 3), dtype=F32, device="cuda"), torch.empty((n, 3), dtype=F32, device="cuda")
            first_sight(n, ks.given(program), o, d, radiance, reflectance)
            expected, _, si = found_by_mitsuba(self.scene, o, d)
            valid = si.is_valid()
            colour = to_torch_rgb(dr.select(valid, si.bsdf().eval_diffuse_reflectance(si, valid), 0))
            self.assertLess(apart(radiance.double(), expected, 1e-3), 2e-3)
            # (the texture unit weighs the texels in steps of 1 / 256: a place between two steps may fall to either, on up to 4 of these 100,000 rays in 40 sets of them)
            off = (reflectance.double() - colour).abs()
            far = (off / colour.abs().clamp_min(1e-3)).amax(1) > 1e-4
            self.assertLess(int(far.sum()), 20)
            self.assertLess(float(torch.where(far[:, None], off, 0.).max()), 2 / 256)
            self.assertGreater(float(colour.max()), .5)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@unittest.skipUnless(torch.cuda.is_available() and mi.variant().startswith("cuda"), "the kernels run on the GPU")
class SkiesOfOtherKindsTest(unittest.TestCase):
    """The scene under an environment of one colour, and under none. (A class of its own, after the first one's scene is gone: with the light of another
    scene that has a picture in the same kernel, Dr.Jit 0.4 turns rays off in Mitsuba's direct integrator and says so.)"""

    def test_one_colour_everywhere_and_no_environment_at_all(self):
        folder = tempfile.mkdtemp()
        try:
            n = 100000
            gen = torch.Generator(device="cuda").manual_seed(9)
            rand = lambda seed: torch.rand((n, 3), generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda", dtype=F32)
            d = torch.nn.functional.normalize(torch.randn((n, 3), generator=gen, device="cuda"), dim=1).contiguous()
            for sky in ("constant", None):
                scene, adapter, carrier = made(folder, sky=sky, more=dict(sign=None))
                self.assertEqual(sk.supported(adapter), (True, ""))
                ks = sk.KernelScene(adapter, carrier)
                L, density = ks.skies(d)
                if sky is None:
                    self.assertEqual((float(L.abs().max()), float(density.abs().max())), (0., 0.))
                    self.assertEqual(sorted(set(ks.glows(d, rand(0))[4].tolist())), [0])                  # the lamp is all there is to draw
                    continue
                expected, pdf = sk.plugin_sky(adapter, scene.environment(), d)
                self.assertLess(float((L - expected).abs().max()), 1e-6)
                at = torch.tensor([[0., 0., 1.]], dtype=F32, device="cuda").expand(n, 3).contiguous()
                chance = float(ks.choices(at[:1])[0, ks.parts.sky])
                self.assertLess(float((ks.skies(d, at)[1] - pdf * chance).abs().max()), 1e-7)
                to, _, density, distance, light = ks.glows(at, rand(1))
                sky_light = light == int(ks.parts.sky)
                self.assertLess(abs(float(sky_light.sum()) / n - chance), 5 * .5 / math.sqrt(n))
                self.assertLess(float(to[sky_light].double().mean(0).abs().max()), 5 / math.sqrt(3 * float(sky_light.sum())))       # from everywhere alike
                self.assertLess(float((density[sky_light] - chance / (4 * math.pi)).abs().max()), 1e-7)
                o, d2 = rays(scene, n, 61)
                which = ks.meets(o, d2)[0]
                ours = sum(ks.direct(o, d2, samples=4, seed=k).double() for k in range(4)) / 4
                theirs = direct_by_mitsuba(scene, o, d2, 4, 4, 5)
                rows = which[:, 0] >= 0
                noise = ((ours - theirs)[rows].var(0) / int(rows.sum())).sqrt()
                print("constant sky", ((ours - theirs)[rows].mean(0) / noise).tolist(), (noise / theirs[rows].mean(0)).tolist())
                self.assertLess(float(((ours - theirs)[rows].mean(0) / noise).abs().max()), 4.5)
                self.assertLess(float((noise / theirs[rows].mean(0)).max()), .01)
                del scene, adapter, carrier, ks
                gc.collect()
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class OneSceneAtATime(unittest.TestCase):
    """Tests that load scenes of their own. The scene goes with the test (its adapter and its tables hold each other): in a kernel of Dr.Jit 0.4 the lights of another one that is
    still there turn the rays off, see SkiesOfOtherKindsTest."""

    def tearDown(self):
        gc.collect()


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class EditedMaterialTest(OneSceneAtATime):
    def test_a_new_kernel_scene_has_the_materials_as_they_are_and_an_older_one_keeps_its_own(self):
        folder = tempfile.mkdtemp()
        try:
            scene, adapter, carrier = made(folder)
            old, params = sk.KernelScene(adapter, carrier), mi.traverse(scene)
            diffuse = lambda ks, name: ks.parts.members["matter"][int(ks._shape[ks.shape_ids.index(name), 2]), :3].tolist()
            self.assertIs(sk.KernelScene(adapter, carrier).parts, old.parts)                            # nothing was edited: the tables are made once
            picture = np.array(params["ball.bsdf.diffuse_reflectance.data"])
            params["pearl.bsdf.brdf_0.diffuse_reflectance.value"] = mi.Color3f(.9, .8, .7)
            params["box.bsdf.reflectance.value"] = mi.Color3f(.05, .06, .07)                            # (the lamp's material too)
            params["ball.bsdf.diffuse_reflectance.data"] = mi.TensorXf(picture * .5)
            params.update()
            self.assertFalse(old.lights_edited())                                                       # no light was
            new = sk.KernelScene(adapter, carrier)
            np.testing.assert_allclose((*diffuse(old, "pearl"), *diffuse(old, "box")), (.1, .3, .6, .7, .6, .4), atol=1e-6)
            np.testing.assert_allclose((*diffuse(new, "pearl"), *diffuse(new, "box")), (.9, .8, .7, .05, .06, .07), atol=1e-6)
            n = 20000
            gen = torch.Generator(device="cuda").manual_seed(3)
            wi, wo = sk.direction_pairs(n, None, seed=2)
            uv = torch.rand((n, 2), generator=gen, device="cuda")
            for name in ("ball", "pearl", "box"):
                k = int(new._shape[new.shape_ids.index(name), 2])
                expected = sk.plugin_response(adapter, new.parts.bsdfs[k], uv, wi, wo)[0]
                value = {what: ks.responses(torch.full((n,), k, dtype=torch.int32, device="cuda"), uv, wi, wo)[0] for what, ks in (("new", new), ("old", old))}
                floor = 1e-3 * float(expected[expected.sum(1) > 0].mean())
                self.assertLess(apart(value["new"], expected, floor), 1e-4, name)
                self.assertGreater(apart(value["old"], expected, floor), .3, name)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class OwnFramesTest(OneSceneAtATime):
    """Surfaces that the carrier describes in frames of their own (SurfaceSpec.to_world), which the scene of a mesh adapter gets from whoever replaces ``adapter.specs``."""

    @staticmethod
    def rigid(angle, shift):
        c, s, m = math.cos(angle), math.sin(angle), np.eye(4)
        m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.array([[1., 0, 0], [0, .8, -.6], [0, .6, .8]])
        m[:3, 3] = shift
        return m

    def test_shapes_whose_surfaces_have_frames_of_their_own_stand_where_mitsuba_has_them(self):
        """At rest, after edits, and when the kernel scene is made after an edit. The surfaces' vertices are numbered in another order than Mitsuba's as well, as they are when
        a file is loaded that shares its vertices otherwise."""
        folder = tempfile.mkdtemp()
        try:
            scene, adapter, _ = made(folder)
            frames, specs, gen = {name: self.rigid(.4 + k, (.3 * k, -.2, .5)) for k, name in enumerate(("box", "ball", "wing"))}, [], np.random.default_rng(3)
            for spec in adapter.specs:
                if spec.shape_id in frames:
                    m, mesh = frames[spec.shape_id], spec.mesh
                    order = gen.permutation(len(mesh.vertices))                                         # vertex k of the surface is vertex order[k] of Mitsuba's mesh
                    place = np.argsort(order)
                    spec = replace(spec, to_world=tuple(map(tuple, m)), mesh=MeshData(((mesh.vertices - m[:3, 3]) @ m[:3, :3])[order], place[mesh.faces],
                                                                                      None if mesh.normals is None else (mesh.normals @ m[:3, :3])[order], None if mesh.uv is None else mesh.uv[order]))
                specs.append(spec)
            adapter.specs = specs
            carrier = SurfaceCarrier(specs, device="cuda")
            ks = sk.KernelScene(adapter, carrier)
            step = np.eye(4)
            step[:3, 3] = (.25, .3, .2)
            edits = (None, dict(box=step), dict(ball=self.rigid(.3, (.2, .5, .1)), wing=step @ step), dict(box=np.eye(4)))
            for edit in edits:
                if edit is not None:
                    adapter.place(carrier, edit)                                                        # poses as motions from where the shapes were loaded, whatever the surface's own frame
                    ks.follow()
                sk.forget(adapter)
                for kernels in (ks, sk.KernelScene(adapter, carrier)):
                    elsewhere, normal, uv = off_mitsuba(scene, kernels)
                    print(f"after {None if edit is None else list(edit)}: {elsewhere:.5f} of the rays elsewhere, normals {normal:.1e}, uv {uv:.1e} off")
                    self.assertLess(elsewhere, 1e-3)                                                    # 0 to 1e-4; 0.35 of them without the frames
                    self.assertLess(normal, 1e-4)
                    self.assertLess(uv, 1e-3)
            # the carrier's address of a hit is that of the surface
            o, d = rays(scene, 40000, 7)
            patch, bins, q, cosine, hit = ks.addressed(o, d)
            on = patch >= 0
            self.assertGreater(int(on.sum()), 20000)
            back = carrier.rays(patch[on], bins[on], q[on])[0]
            self.assertLess(float((back - ks.meets(o, d)[1][on, 1:4].double()).norm(dim=1).max()), 1e-3)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_a_shape_that_the_carrier_holds_as_something_else_is_refused(self):
        """A cube of the scene that the carrier holds as a box (the fixtures of WL142), a mesh of other triangles, one that is bent, a rectangle that is turned within itself."""
        folder = tempfile.mkdtemp()
        try:
            scene, adapter, _ = made(folder)
            kept = adapter.specs
            spec = {s.shape_id: s for s in kept}
            box, wall = spec["box"], np.array(spec["wall"].to_world, np.float64).reshape(4, 4)
            matrix = np.diag([.35, .3, .4, 1.])
            matrix[:3, 3] = (.9, .3, .41)
            quarter = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            for other, words in ((SurfaceSpec("box", "box", tuple(map(tuple, matrix)), .5), ["box", "kind box"]), (replace(box, mesh=MeshData(box.mesh.vertices, box.mesh.faces[:10])), ["box", "12 triangles", "10"]),
                                 (replace(box, mesh=MeshData(box.mesh.vertices * np.array([1., 1., 1.1]), box.mesh.faces)), ["box", "rigid motion"]), (replace(box, mesh=MeshData(box.mesh.vertices, box.mesh.faces[::-1].copy())), ["box", "rigid motion"]),
                                 (replace(spec["wall"], to_world=tuple(map(tuple, wall @ np.diag([-1., -1., 1., 1.])))), ["wall", "another order"]), (replace(spec["wall"], to_world=tuple(map(tuple, wall @ quarter))), ["wall"])):
                adapter.specs = [other if s.shape_id == other.shape_id else s for s in kept]
                sk.forget(adapter)
                ok, why = sk.supported(adapter)
                print(why)
                self.assertFalse(ok)
                for word in words:
                    self.assertIn(word, why)
            adapter.specs = kept
            sk.forget(adapter)
            self.assertEqual(sk.supported(adapter), (True, ""))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class HandMovedTest(unittest.TestCase):
    def test_shapes_that_were_moved_before_the_kernel_scene_was_made_stand_where_the_carrier_has_them(self):
        """The tables hold a surface of the carrier as it was loaded, also where Mitsuba's mesh and rectangle were moved by hand before: a pose is applied to them once."""
        folder = tempfile.mkdtemp()
        try:
            scene, adapter, carrier = made(folder)
            params, m = mi.traverse(scene), np.eye(4)
            m[:3, 3] = (.3, .45, .4)
            V = np.array(params["box.vertex_positions"], np.float64).reshape(-1, 3) + m[:3, 3]
            params["box.vertex_positions"] = mi.Float(V.reshape(-1).astype(np.float32))
            wall = np.array(params["wall.to_world"].matrix, np.float64).reshape(4, 4)
            params["wall.to_world"] = mi.Transform4f(m @ wall)
            params.update()
            carrier.set_pose("box", m), carrier.set_pose("wall", m @ wall)
            kernels = sk.KernelScene(adapter, carrier)
            o, d = rays(scene, 40000, 5)
            si = scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
            t, shape = si.t.torch().clamp_max(100.), kernels.shape_of(si)
            which, where = kernels.meets(o, d)
            for name in ("box", "wall"):
                on = shape == kernels.shape_ids.index(name)
                self.assertGreater(int(on.sum()), 200, name)
                self.assertGreater(float((which[on, 0] == shape[on]).double().mean()), .999, name)
                self.assertLess(float((where[on, 0] - t[on]).abs().median()), 1e-5, name)
            self.assertLess(float(((where[:, 0].clamp_max(100.) - t).abs() > 1e-3).double().mean()), 1e-3)
            del si, scene, adapter, carrier, kernels, params
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
