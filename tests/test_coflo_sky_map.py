"""The environment in two parts (coflo.physical.sky_light), the sky's light on the patches from the points of the source state (coflo.transport.sky_map), and the camera that reads it
(coflo.rendering.kernel_camera, ``sky``): do the parts add up to the whole, are the maps the irradiance that rays find, is what stands on a patch seen, and is the image the one of a camera
that asks the environment itself."""
import gc
import math
import shutil
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical import scene_kernel as sk                           # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.physical.sky_light import SkyLight                           # noqa: E402
from coflo.rendering import first_hit as fh                             # noqa: E402
from coflo.transport import sky_map as sm                               # noqa: E402
from coflo.transport import split_states                                # noqa: E402
from coflo.transport.direct_source import DirectSource                  # noqa: E402
from coflo.transport.operator import AngularCompiler, SpatialWeights    # noqa: E402
from coflo.transport.generator import GlobalGenerator                  # noqa: E402
from coflo.transport.lobes import Columns, Mirror                       # noqa: E402
from coflo.transport.split_states import SplitField, StateSplit         # noqa: E402
from coflo.transport.standing_light import StandingLight                # noqa: E402
from tests.test_coflo_kernel_camera import seen_shapes                  # noqa: E402
from tests.test_coflo_scene_kernel import made, quad, write_obj         # noqa: E402

DT = torch.float64
LINKS = dict(eps=1., max_level=4, vis_level=1, r0=1, eps_r=4., max_r=1)
GPU = unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")


def heaven(sun=2000.):
    """An environment map, 96 x 192: brighter above, bluer to one side, and a sun of 2 x 2 texels."""
    H, W = 96, 192
    down, around = (np.arange(H) + .5) / H, (np.arange(W) + .5) / W
    x = (.15 + .5 * np.exp(-3 * down))[:, None, None] * (1 + .4 * np.cos(2 * math.pi * around)[None, :, None] * np.array([1., .6, .2])) * np.array([.8, .9, 1.1])
    x[20:22, 60:62] = sun * np.array([1., .9, .7])
    return dict(type="envmap", bitmap=mi.Bitmap(x.astype(np.float32)), scale=1.3, to_world=mi.ScalarTransform4f.rotate([1, 0, 0], 90.))


def shed(folder):
    """An open floor, and on it a shed without a floor of its own: four walls and a roof, thin sheets that stand between the lines of the floor's patches, with an opening under the roof of one wall;
    and a block that lies on the floor outside."""
    a, b = .83, 1.2                                                     # half the width, the height
    sheets = dict(floor=quad((-2.5, -2.5, 0.), (5, 0, 0), (0, 5, 0), 4, 4), left=quad((-a, a, 0.), (0, -2 * a, 0), (0, 0, b)), right=quad((a, -a, 0.), (0, 2 * a, 0), (0, 0, b)),
                  rear=quad((a, a, 0.), (-2 * a, 0, 0), (0, 0, b)), front=quad((-a, -a, 0.), (2 * a, 0, 0), (0, 0, .7)), roof=quad((-a, -a, b), (2 * a, 0, 0), (0, 2 * a, 0)))
    out = dict(type="scene", sky=heaven(), sensor=dict(type="perspective", fov=50, to_world=mi.ScalarTransform4f.look_at(origin=[0, -4, 2], target=[0, 0, .3], up=[0, 0, 1]),
                                                     film=dict(type="hdrfilm", width=48, height=32, rfilter=dict(type="box"))))
    bsdf = dict(type="twosided", material=dict(type="diffuse", reflectance=dict(type="rgb", value=[.5, .5, .5])))
    for name, (V, F, N, T) in sheets.items():
        write_obj(f"{folder}/{name}.obj", V, F, N, T)
        out[name] = dict(type="obj", filename=f"{folder}/{name}.obj", face_normals=True, bsdf=bsdf)
    out["block"] = dict(type="cube", to_world=mi.ScalarTransform4f.translate([1.62, 1.4, .15]) @ mi.ScalarTransform4f.scale([.21, .27, .15]), bsdf=bsdf)
    adapter = MeshSceneAdapter(mi.load_dict(out), .5, mesh=dict(partition="atlas"))
    return adapter, SurfaceCarrier(adapter.specs, device="cuda")


def points_on(source, patch, uv):
    """World points and normals [n, 3] at the places uv of the patches (float32)."""
    car = source.car
    q = torch.full((len(patch), 4), .5, dtype=DT, device="cuda")
    q[:, :2] = uv
    x, n = car.rays(patch.long(), torch.zeros(len(patch), dtype=torch.long, device="cuda"), q)[:2]
    return x.float(), n.float()


def found(light, x, n, rays=4096, seed=3):
    """The irradiance of the sky at the points x with the normals n [k, 3]: the mean over ``rays`` directions drawn by the cosine."""
    k, scene = len(x), light.scene
    gen = torch.Generator(device="cuda").manual_seed(seed)
    r = torch.rand((k, rays, 2), generator=gen, device="cuda")
    t = torch.nn.functional.normalize(torch.linalg.cross(n, torch.where(n[:, :1].abs() < .6, torch.tensor([[1., 0, 0]], device="cuda"), torch.tensor([[0., 1, 0]], device="cuda"))), dim=1)
    b, s = torch.linalg.cross(n, t), r[..., 0].sqrt()
    d = (s * torch.cos(2 * math.pi * r[..., 1]))[..., None] * t[:, None] + (s * torch.sin(2 * math.pi * r[..., 1]))[..., None] * b[:, None] + (1 - r[..., 0]).sqrt()[..., None] * n[:, None]
    d, o = d.reshape(-1, 3).contiguous(), (x + 1e-3 * n).repeat_interleave(rays, 0).contiguous()
    L, sun, _, _ = light.parts(d)
    free = scene.free_ways(o, d, torch.full((len(o),), 1e30, device="cuda"))
    return math.pi * (L * (free & ~sun)[:, None]).view(k, rays, 3).double().mean(1)


@GPU
class SkyLightTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)
        gc.collect()

    def test_sun_and_sky_add_up_to_the_environment(self):
        """Measured: the sun's flux 1e-4 off, the sky's 2e-4, with 4 million directions."""
        scene, adapter, carrier = made(self.folder, more=dict(sky=heaven()))
        ks, n = sk.KernelScene(adapter, carrier), 1 << 22
        gen = torch.Generator(device="cuda").manual_seed(1)
        rand = lambda k: torch.rand((n, k), generator=gen, device="cuda")
        light = SkyLight(ks)
        self.assertTrue(.5 < light.sun_total < .99, light.sun_total)                                        # (its four texels, and the brightest of the rest up to a thousandth of the sphere)
        marked = light.members["marked"].view(95, 192)
        self.assertTrue(bool(marked[19:22, 59:62].all()))
        self.assertLess(float(light.parts(torch.nn.functional.normalize(torch.randn((n, 3), generator=gen, device="cuda"), dim=1).contiguous())[1].double().mean()), 1.3e-3)
        self.assertTrue(light.asks and light.others)                                                        # (lamp and sign)
        # the whole, by the density of the whole; what of it is the sun's
        way, L, pdf, _, which = ks.glows(torch.zeros((n, 3), device="cuda"), rand(3))
        at = which == ks.parts.sky
        way, y = way[at].contiguous(), L[at] / pdf[at][:, None]
        of_sun = light.parts(way)[1]
        whole, sun = y.sum(0) / n, (y * of_sun[:, None]).sum(0) / n
        # the sun by its own draws
        d, L, pdf, which = light.suns(torch.zeros((n, 3), device="cuda"), rand(3))
        ok = (which == ks.parts.sky) & (pdf > 0)
        torch.testing.assert_close((L[ok].double() / pdf[ok].double()[:, None]).sum(0) / n, sun, rtol=3e-3, atol=0)
        _, is_sun, density, _ = light.parts(d[ok].contiguous())
        self.assertTrue(bool(is_sun.all()))
        off = (density / pdf[ok] - 1).abs()                                                                  # (between the sun and its dark neighbours the last bits of a place show)
        self.assertLess(float(off.max()), .05)
        self.assertLess(float(torch.quantile(off[:1000000], .99)), 2e-3)
        # the sky by shares of its fields: whatever they are
        for shares in (light.members["mass"], torch.ones(light.fields, device="cuda"), torch.rand(light.fields, generator=gen, device="cuda")):
            view = torch.cumsum(shares.double(), 0)
            d, L, pdf = light.skies((view / view[-1]).float(), rand(2))
            mean = torch.where(pdf[:, None] > 0, L.double() / pdf.double()[:, None].clamp_min(1e-30), 0.).mean(0)
            torch.testing.assert_close(mean, whole - sun, rtol=6e-3, atol=0)
            self.assertFalse(bool(light.parts(d[:100000].contiguous())[1][L[:100000].sum(1) > 0].any()))
            share = torch.bincount(light.parts(d.contiguous())[3], minlength=light.fields) / n                # a field is drawn as often as its share says
            self.assertLess(float((share - shares / shares.sum()).abs().max()), 2e-3)

    def test_all_of_it_can_be_sun_or_sky(self):
        scene, adapter, carrier = made(self.folder, more=dict(sky=heaven()))
        ks, n = sk.KernelScene(adapter, carrier), 200000
        r = torch.rand((n, 3), generator=torch.Generator(device="cuda").manual_seed(2), device="cuda")
        p = torch.zeros((n, 3), device="cuda")
        every, none = SkyLight(ks, share=1.), SkyLight(ks, share=0.)
        d, L, pdf, which = every.suns(p, r)
        whole = ks.glows(p, r)
        sky = (which == ks.parts.sky) & (pdf > 0)
        self.assertGreater(float(sky.double().mean()), .3)
        flux = lambda L, pdf, at: (L[at].double() / pdf[at].double()[:, None]).sum(0) / n
        torch.testing.assert_close(flux(L, pdf, sky), flux(whole[1], whole[2], whole[4] == ks.parts.sky), rtol=2e-3, atol=0)
        self.assertEqual(float(every.skies(torch.arange(1, every.fields + 1, device="cuda") / every.fields, r[:, :2].contiguous())[1].sum()), 0.)
        self.assertEqual((none.sun_cells, float(none.members["chance"][ks.parts.sky])), (0, 0.))
        self.assertFalse(bool((none.suns(p, r)[3] == ks.parts.sky).any()))
        del scene, adapter, carrier, ks
        gc.collect()
        scene, adapter, carrier = made(self.folder, sky="constant", more=dict(lamp=None, sign=None))          # one colour everywhere, and no other light
        light = SkyLight(sk.KernelScene(adapter, carrier))
        self.assertFalse(light.asks or light.others)
        self.assertEqual(float(light.suns(p, r)[2].max()), 0.)
        d, L, pdf = light.skies(torch.arange(1, light.fields + 1, device="cuda") / light.fields, r[:, :2].contiguous())
        torch.testing.assert_close((L / pdf[:, None]).double().mean(0), 4 * math.pi * torch.tensor([.3, .4, .6], dtype=DT, device="cuda"), rtol=5e-3, atol=0)
        del scene, adapter, carrier, light
        gc.collect()
        scene, adapter, carrier = made(self.folder, sky=None)                                                # no environment: the emitters alone, and a sky that sends nothing
        ks = sk.KernelScene(adapter, carrier)
        light = SkyLight(ks)
        self.assertEqual((light.has_sky, light.sun_cells, light.asks, light.others), (False, 0, True, True))
        torch.testing.assert_close(light.members["chance"].double().cpu(), torch.as_tensor(ks.parts.members["glow"].cpu().numpy()[:, sk.G_CHANCE], dtype=DT))
        d, L, pdf, lamp = light.suns(p, r)
        self.assertTrue(bool((lamp[pdf > 0] >= 0).all()) and float((pdf > 0).double().mean()) > .5)                 # (a point that an emitter faces away from gets nothing from it)
        _, L, pdf = light.skies(torch.arange(1, light.fields + 1, device="cuda") / light.fields, r[:, :2].contiguous())
        self.assertEqual(float(L.abs().max()), 0.)                                                           # (whatever direction is drawn: nothing comes from there)


def smoothed(E, Q, rays, side):
    """The layers of a map on tensors (sky_map, module text): E [P, side, side, 3] the irradiance of the points, Q [P, side, side] the second moment of a ray's part. Returns nodes and blocks."""
    conv, pool = torch.nn.functional.conv2d, torch.nn.functional.avg_pool2d
    around = lambda z: conv(z, torch.ones(1, 1, 3, 3, dtype=DT, device=z.device), padding=1)
    x, q = E.permute(0, 3, 1, 2), Q[:, None]
    grey = lambda z: z.mean(1, keepdim=True)
    kept = lambda d, v, far: (1 - far ** 2 * around(v) / around(grey(d).square()).clamp_min(1e-300)).clamp_min(0)
    c = (torch.arange(side, dtype=DT, device=E.device) + .5) / side - .5
    one, flat, line = (q.mean((2, 3)) - grey(x).mean((2, 3)).square()).clamp_min(0), x.mean((2, 3), keepdim=True), torch.linspace(-.5, .5, sm.NODES, dtype=DT, device=E.device)
    plane, corner = flat.expand_as(x), flat.expand(-1, -1, sm.NODES, sm.NODES)
    for a, b in ((c[:, None], line[:, None]), (c[None], line[None])):
        slope = (x * a).mean((2, 3), keepdim=True) / a.square().mean()
        keep = (1 - sm.FAR[0] ** 2 * one[..., None, None] / (side ** 2 * rays) / (grey(slope).square() * a.square().mean()).clamp_min(1e-300)).clamp_min(0)
        plane, corner = plane + slope * keep * a, corner + slope * keep * b
    hat = (1 - ((c + .5)[None] * (sm.NODES - 1) - torch.arange(sm.NODES, dtype=DT, device=E.device)[:, None]).abs()).clamp_min(0)
    share = hat / hat.sum(1, keepdim=True)
    under = lambda z: torch.einsum("ai,bj,pcij->pcab", share, share, z)
    d, ray = under(x - plane), (under(q) - under(grey(x)).square()).clamp_min(0)
    squares = share.square().sum(1)
    nodes = corner + d * kept(d, ray * squares[:, None] * squares[None] / rays, sm.FAR[1])
    size = side // sm.BLOCKS
    rest = pool(x - torch.einsum("ai,bj,pcab->pcij", hat, hat, nodes), size)
    count = around(torch.ones_like(ray[:1]))
    noise = pool(torch.einsum("ai,bj,pcab->pcij", hat, hat, around(ray) / count), size) / (size ** 2 * rays)
    return nodes.permute(0, 2, 3, 1).flatten(1, 2), (rest * kept(rest, noise, sm.FAR[2])).permute(0, 2, 3, 1).flatten(1, 2)


@GPU
class SkyMapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.adapter, cls.carrier = shed(cls.folder)
        cls.kernels = sk.KernelScene(cls.adapter, cls.carrier)
        cls.light = SkyLight(cls.kernels)
        cls.source, cls.sky = cls.asked()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.adapter = cls.carrier = cls.kernels = cls.light = cls.source = cls.sky = None
        gc.collect()

    @classmethod
    def asked(cls, **settings):
        source = DirectSource(cls.carrier, scene=cls.kernels)
        source.sky = sm.SkyMap(source, cls.light, **settings)
        return source, source.sky

    def flat_state(self):
        car = self.carrier
        split = StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"), [])
        return SplitField(split, 7, 7, moments=True)

    def places(self, patches, count, seed=0, low=0., high=1.):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        pick = patches[torch.randint(len(patches), (count,), generator=gen, device="cuda")]
        return pick.to(torch.int32), low + (high - low) * torch.rand((count, 2), generator=gen, device="cuda")

    def of(self, *names):
        return torch.nonzero(torch.isin(self.carrier.patch_surface, torch.tensor([self.carrier.index[n] for n in names], device="cuda")))[:, 0]

    def held(self, patch, uv):
        side = self.source.side
        i = (uv * side).long().clamp(0, side - 1)
        return self.sky.apart[patch.long(), i[:, 0] * side + i[:, 1]] == 0

    def test_a_map_is_the_irradiance_that_rays_find(self):
        """On the open floor and inside the shed, against 4,096 rays a place."""
        self.source.add(self.adapter, self.flat_state())
        patch, uv = self.places(self.of("floor", "left", "right", "rear", "front", "roof", "block"), 1500)
        x, n = points_on(self.source, patch, uv)
        want, have, ok = found(self.light, x, n), self.sky.read(patch, uv.contiguous()).double(), self.held(patch, uv)
        inside = (x[:, 0].abs() < .8) & (x[:, 1].abs() < .8) & (x[:, 2] < 1.15)
        for name, at, most in (("outside", ok & ~inside & (want.sum(1) > .5), .05), ("inside", ok & inside & (want.sum(1) > .02), .15)):
            off = ((have - want).abs().sum(1) / want.sum(1))[at]
            print(f"{name}: {int(at.sum())} places, median {float(off.median()):.3f} off, light {float(have[at].sum() / want[at].sum()) - 1:+.4f}")
            self.assertGreater(int(at.sum()), 50)
            self.assertLess(float(off.median()), most)                                                       # .01, .07
            self.assertLess(abs(float(have[at].sum() / want[at].sum()) - 1), .03)

    def test_what_stands_on_a_patch_cuts_it(self):
        """The floor goes on under the walls of the shed and under the block: no daylight inside at the foot of a wall, no night beside the block."""
        self.source.add(self.adapter, self.flat_state())
        floor = self.of("floor")
        self.assertGreater(int(self.sky.parted[floor].sum()), 10)
        self.assertEqual(int(self.sky.parted[self.of("roof")].sum()), 0)
        gen = torch.Generator(device="cuda").manual_seed(5)
        t, near = 1.5 * torch.rand(4000, generator=gen, device="cuda") - .75, .005 + .06 * torch.rand(4000, generator=gen, device="cuda")
        zero = torch.zeros_like(t)
        for name, x in dict(inside=torch.stack((.83 - near, t, zero), 1), outside=torch.stack((.83 + near, t, zero), 1), block=torch.stack((1.62 - .21 - near, 1.4 + .3 * t, zero), 1)).items():
            surface = torch.full((len(x),), self.carrier.index["floor"], device="cuda")
            up = torch.tensor([0., 0., 1.], dtype=DT, device="cuda").expand(len(x), 3)
            patch, u, v = self.carrier.locate(surface, x.to(DT), up)[:3]
            uv, patch = torch.stack((u, v), 1).float(), patch.to(torch.int32)
            ok = self.held(patch, uv)
            want, have = found(self.light, x[ok].contiguous(), up[ok].float()), self.sky.read(patch[ok].contiguous(), uv[ok].contiguous()).double()
            print(f"{name}: {float(ok.double().mean()):.2f} of the places on the largest part, map over rays there {float(have.sum() / want.sum()):.3f}")
            self.assertLess(abs(float(have.sum() / want.sum()) - 1), .25 if name == "inside" else .12)           # 1.05, .99, .97
        self.assertGreater(float(found(self.light, torch.tensor([[1.2, 0., 0.]], device="cuda"), torch.tensor([[0., 0., 1.]], device="cuda")).sum()
                                 / found(self.light, torch.tensor([[.5, 0., 0.]], device="cuda"), torch.tensor([[0., 0., 1.]], device="cuda")).sum()), 5.)       # (day and night)

    def test_the_parts_are_those_of_a_flood_fill(self):
        run, side, gen = self.source.program, self.source.side, np.random.default_rng(3)
        cuts = np.zeros((40, side, side, 3), np.uint8)
        for k in range(40):
            if k < 30:
                cuts[k, :, :, :2] = gen.random((side, side, 2)) < (.02 + .02 * k)
                cuts[k, :, :, 2] = gen.random((side, side)) < k % 3 / 2                                       # nothing, half, or everything has something close above it
            elif k < 36:                                                                                     # a line across, a ring
                cuts[k, 5 * (k - 29), :, 0] = 1
            elif k < 39:
                a, b = 8, 20 + k - 36
                cuts[k, a - 1, a:b, 0] = cuts[k, b - 1, a:b, 0] = cuts[k, a:b, a - 1, 1] = cuts[k, a:b, b - 1, 1] = 1
            else:                                                                                            # .. and a picture that hides more than it leaves
                cuts[k, 1, 2:34, 0] = cuts[k, 33, 2:34, 0] = cuts[k, 2:34, 1, 1] = cuts[k, 2:34, 33, 1] = 1
                cuts[k, 2:34, 2:34, 2] = 1
        beside = np.zeros((40, side, side), np.uint8)                                                       # some patches are divided already: what is outside of the part chosen then
        beside[5, 20:], beside[31, :, :7], beside[37, 9:15, 9:15], beside[8] = 1, 1, 1, gen.random((side, side)) < .3
        for k in (5, 31, 37, 8):                                                                             # (what divided it is still there)
            x = beside[k]
            cuts[k, :-1, :, 0] |= x[1:] != x[:-1]
            cuts[k, :, :-1, 1] |= x[:, 1:] != x[:, :-1]
        want, any_ = np.zeros((40, side, side), np.uint8), np.zeros(40, np.uint8)
        for k in range(40):
            label = np.where(beside[k], -2, -1)
            sizes = []                                                                                       # (cells with nothing close above them, cells)
            for start in np.ndindex(side, side):
                if label[start] != -1:
                    continue
                stack, label[start], count = [start], len(sizes), 0
                while stack:
                    i, j = stack.pop()
                    count += 1
                    for a, b, open_ in ((i + 1, j, i + 1 < side and not cuts[k, i, j, 0]), (i, j + 1, j + 1 < side and not cuts[k, i, j, 1]),
                                        (i - 1, j, i > 0 and not cuts[k, i - 1, j, 0]), (i, j - 1, j > 0 and not cuts[k, i, j - 1, 1])):
                        if open_ and label[a, b] == -1:
                            label[a, b] = len(sizes)
                            stack.append((a, b))
                sizes.append((int((cuts[k, :, :, 2][label == len(sizes)] == 0).sum()), count))
            want[k], any_[k] = label != sizes.index(max(sizes)), len(sizes) > 1 or beside[k].any()
        self.assertEqual(int(want[39].sum()), 32 * 32)
        P = int(self.carrier.NP)
        self.assertGreaterEqual(P, 40)
        apart, parted = torch.ones((P, side * side), dtype=torch.uint8, device="cuda"), torch.ones(P, dtype=torch.uint8, device="cuda")
        some = torch.arange(40, dtype=torch.int32, device="cuda")
        divided, two = torch.zeros((P, side * side), dtype=torch.uint8, device="cuda"), lambda x, y: run.struct("Parts", apart=x, parted=y)
        divided[:40] = torch.tensor(beside.reshape(40, -1), device="cuda")
        given = torch.tensor(cuts.reshape(40, -1, 3), device="cuda").contiguous()
        run.parts_of(40, self.source.asked(some, 1), given, two(divided, divided.amax(1).contiguous()), two(apart, parted), None)
        np.testing.assert_array_equal(apart[:40].cpu().numpy().reshape(want.shape), want)
        np.testing.assert_array_equal(parted[:40].cpu().numpy(), any_)
        self.assertEqual(int(apart[40:].min()), 1)                                                            # the others are left alone
        rest = torch.tensor([k for k in range(40) if k not in (5, 31, 37, 8)], device="cuda")
        again, any_again = torch.ones_like(apart), torch.ones_like(parted)
        run.parts_of(40, self.source.asked(some, 1), given, two(None, None), two(again, any_again), None)                      # no such division: the same on the patches that had none
        self.assertTrue(torch.equal(again[rest], apart[rest]) and torch.equal(any_again[rest], parted[rest]))

    def test_the_kernels_smooth_as_the_text_says(self):
        """Against the layers on tensors, on the patches that nothing cuts."""
        source, sky, P, side = self.source, self.sky, int(self.carrier.NP), self.source.side
        for suns, skies in ((1, 1), (0, 3)):
            sky.aim()
            part = source.ask_apart(0, None, suns, skies)
            sky.take(part, None, suns, suns + skies)
            area = source._tables[1].view(P, side, 1, 1).double()
            y = torch.stack(part[:3], -1).view(P, side, side, suns + skies, 3)[..., suns:, :].double() / area[..., None]
            nodes, blocks = smoothed(y.sum(3), skies * y.mean(-1).square().sum(3), skies, side)
            whole = sky.parted == 0
            self.assertGreater(int(whole.sum()), P // 2)
            size = nodes[whole].abs().max()
            self.assertLess(float((sky.node[whole] - nodes[whole]).abs().max() / size), 2e-4)
            self.assertLess(float((sky.block[whole] - blocks[whole]).abs().max() / size), 5e-4)

    def test_the_source_state_is_the_same_in_the_mean(self):
        plain, flux, seeds = DirectSource(self.carrier, scene=self.kernels), [], 24
        for source in (plain, self.source):
            each = torch.stack([source.add(self.adapter, self.flat_state(), seed=k).received.double() for k in range(seeds)])
            flux.append((each.mean(0), each.std(0) / seeds ** .5))
        (a, da), (b, db) = flux
        z = (a - b) / (da ** 2 + db ** 2).sqrt().clamp_min(1e-6 * a.max())
        print(f"flux of the patches: largest |z| {float(z.abs().max()):.1f}, all {float(b.sum() / a.sum()) - 1:+.5f}; scatter of a build {float((db.square().sum() / da.square().sum()).sqrt()):.2f} of the former way's")
        self.assertLess(float(z.abs().max()), 6.)
        self.assertLess(abs(float(b.sum() / a.sum()) - 1), 2e-3)
        self.assertLess(float((db.square().sum() / da.square().sum()).sqrt()), .7)                             # .2

    def test_the_way_to_a_pose_matters_to_nothing_but_the_choice_of_directions(self):
        """The parts of the patches are the same to the bit, and so are the maps of what has not moved. The block's own patches draw their directions by what they have found before as well: other rays, the same light."""
        at = lambda x, y: dict(block=np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64))
        maps = []
        try:
            for way in ((at(-.5, -.3),), (at(.3, .2), at(-3.2, -1.4), at(-.5, -.3))):
                self.adapter.place(self.carrier, at(0, 0))
                source, sky = self.asked()
                source.add(self.adapter, self.flat_state())
                for pose in way:
                    self.adapter.place(self.carrier, pose)
                    source.add(self.adapter, self.flat_state())
                maps.append([x.clone() for x in (sky.node, sky.block, sky.apart, sky.parted, sky.view)])
            moved = torch.isin(torch.arange(int(self.carrier.NP), device="cuda"), self.of("block"))
            for a, b in zip(*maps):
                self.assertTrue(torch.equal(a[~moved], b[~moved]))
            for k in (2, 3):
                self.assertTrue(torch.equal(maps[0][k], maps[1][k]))
            self.assertLess(float((maps[0][0] - maps[1][0])[moved].norm() / maps[0][0][moved].norm()), .15)
            fresh, _ = self.asked()
            fresh.add(self.adapter, self.flat_state())                                                         # what is asked at the first build where the block stands now
            self.assertTrue(torch.equal(fresh.sky.apart, maps[0][2]))
        finally:
            self.adapter.place(self.carrier, at(0, 0))


    def test_what_a_moving_patch_has_found_before_keeps_it_from_flashing(self):
        """The block goes about in the shed, where the sky comes in by a slit under the roof. Few rays into every field miss it now and then. With directions drawn by the shares p the variance of a patch's light goes with the
        sum of t^2 / p over the fields, t the shares that many rays find: by what the builds before have found it is far smaller, and after a leap from the open field to the shed at most twice what the present rays alone give."""
        at = lambda x, y: dict(block=np.array([[1, 0, 0, x - 1.62], [0, 1, 0, y - 1.4], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64))
        block = self.of("block")

        def shares(sky):
            v = sky.view[block].double()
            return torch.diff(v, dim=1, prepend=torch.zeros_like(v[:, :1])).clamp_min(1e-12)

        def spread(sky, truth):
            lit = sky._found[block].sum(1) > 0
            return ((truth.square() / shares(sky)).sum(1))[lit & (truth.sum(1) > .5)]
        try:
            self.adapter.place(self.carrier, at(0., 0.))
            (_, kept), (_, few), (_, many) = self.asked(), self.asked(look=4), self.asked(look=2048, again=2048)                     # (few: no more than ``again`` at once, so nothing is remembered)
            for sky in (kept, few, many):
                sky.points.scene.follow(), sky.aim()
            worst = []
            for k in range(1, 41):
                self.adapter.place(self.carrier, at(.3 * math.sin(.15 * k), .25 * math.sin(.1 * k)))
                self.kernels.follow()
                for sky in (kept, few) + ((many,) if k > 32 else ()):
                    sky.aim()
                if k > 32:
                    worst.append([float(spread(sky, shares(many)).max()) for sky in (kept, few)])
            with_, without = np.mean(worst, 0)
            print(f"largest spread of a patch's light in the shed, mean of eight builds: {with_:.1f} by what was found before, {without:.1f} by four rays a field")
            self.assertLess(with_, .5 * without)
            for x, y in [(1.6 + .01 * k, 1.4) for k in range(30)] + [(.1, .1)]:                                 # out into the open for long, and back at once
                self.adapter.place(self.carrier, at(x, y))
                self.kernels.follow()
                kept._looks = -1                                                                                # (so both ask the same rays)
                kept.aim(), few.aim()
            self.assertGreaterEqual(float((shares(kept) / shares(few).clamp_min(1e-9))[shares(few) > 1e-6].min()), .499)
        finally:
            self.adapter.place(self.carrier, dict(block=np.eye(4)))
            self.kernels.follow()

    def test_a_patch_that_a_generator_alone_asks_for_is_looked_at_with_one_ray_a_field(self):
        """SkyMap.dull: its shares are still shares, and every field that the patch faces keeps one."""
        try:
            self.adapter.place(self.carrier, dict(block=np.eye(4)))
            _, sky = self.asked()
            block, asked, look = self.of("block"), [], sky._look
            sky.points.scene.follow(), sky.aim()
            sky.dull = np.zeros(sky.P, bool)
            sky.dull[block.cpu().numpy()[::2]] = True
            sky._look = lambda some, per, *a, **k: (asked.append((sorted(some.tolist()), per)), look(some, per, *a, **k))[1]
            before = sky.view[block].clone()
            for k in range(1, 9):
                self.adapter.place(self.carrier, dict(block=np.array([[1, 0, 0, .02 * k], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)))
                self.kernels.follow(), sky.aim()
            every = sorted(block.tolist())
            self.assertEqual(asked[:2], [([p for p in every if not sky.dull[p]], sky.again), ([p for p in every if sky.dull[p]], 1)])
            self.assertEqual(len(asked), 16)
            view = sky.view[block].double()
            self.assertGreaterEqual(float(torch.diff(view, dim=1).min()), 0.)
            torch.testing.assert_close(view[:, -1], torch.ones_like(view[:, -1]))
            far = (sky.view[block] - before).abs().amax(1)
            print(f"largest change of a share up to a field after eight small steps: {float(far[1::2].mean()):.3f} by {sky.again} rays, {float(far[::2].mean()):.3f} by one")
            self.assertLess(float(far[::2].mean()), .1)
        finally:
            self.adapter.place(self.carrier, dict(block=np.eye(4)))
            self.kernels.follow()

    def test_a_long_thin_patch_is_cut_too(self):
        """A strip of 5 mm x 2 m that goes through a wide sheet, as the cord of a lamp through a ceiling: its cells are three hundred times as long as they are wide."""
        folder = tempfile.mkdtemp()
        try:
            out = dict(type="scene", sky=heaven(), sensor=dict(type="perspective", fov=50, film=dict(type="hdrfilm", width=8, height=8)))
            for name, (V, F, N, T) in dict(sheet=quad((-2, -2, 1.), (4, 0, 0), (0, 4, 0)), strip=quad((0, 0, 0.), (.005, 0, 0), (0, 0, 2.))).items():
                write_obj(f"{folder}/{name}.obj", V, F, N, T)
                out[name] = dict(type="obj", filename=f"{folder}/{name}.obj", face_normals=True, bsdf=dict(type="twosided", material=dict(type="diffuse")))
            adapter = MeshSceneAdapter(mi.load_dict(out), 5., mesh=dict(partition="atlas"))
            carrier = SurfaceCarrier(adapter.specs, device="cuda")
            source = DirectSource(carrier, scene=sk.KernelScene(adapter, carrier))
            source.sky = sm.SkyMap(source, SkyLight(source.scene))
            source.sky.aim()
            for on in torch.nonzero(carrier.patch_surface == carrier.index["strip"])[:, 0].tolist():
                q = torch.full((source.cells, 4), .5, dtype=DT, device="cuda")
                q[:, :2] = source.uv
                z = carrier.rays(torch.full((source.cells,), on, device="cuda"), torch.zeros(source.cells, dtype=torch.long, device="cuda"), q)[0][:, 2]
                if not float(z.min()) < .8 < 1.2 < float(z.max()):
                    continue
                apart, above = source.sky.apart[on] > 0, z > 1.
                self.assertEqual(int(source.sky.parted[on]), 1)
                self.assertTrue(bool(apart[above].all()) != bool(apart[~above].all()) and int(apart.sum()) in (int(above.sum()), int((~above).sum())))      # what is on one side is apart, all of it and nothing else
                cut = True
            self.assertTrue(cut)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@GPU
class StandingLightTest(SkyMapTest):
    """The light past the shapes that stand, kept, less what the moving block takes of it. (The tests of the maps above run once more, on a scene whose shapes stand and move apart.)"""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.adapter.place(cls.carrier, cls.at(.05, 0))
        cls.kernels.follow()                                                                                 # from here on the block is a shape that moves

    @staticmethod
    def at(x, y):
        return dict(block=np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64))

    def state(self, seed=3):
        """A split state with patches of both kinds."""
        P = int(self.carrier.NP)
        if getattr(self, "_split", None) is None:
            self._split = StateSplit(self.carrier, torch.rand(P, generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda") < .7, [])
        return SplitField(self._split, 7, 7, moments=True)

    def test_a_ray_is_one_of_the_two(self):
        """Now = past the shapes that stand - taken by the moving ones, ray by ray and to the bit, for both ways to ask."""
        self.assertEqual(self.kernels.moving_surfaces, [self.carrier.index["block"]])
        source, sky = self.asked()
        sky.aim()
        for ask in (lambda light: source._ask(5, None, 2, light), lambda light: source.ask_apart(5, None, 1, 3, light)):
            now, stood, taken = (torch.stack(ask(k)[:3], -1) for k in (0, 1, 2))
            self.assertTrue(torch.equal(now, stood - taken))
            here = self.carrier.patch_surface == self.carrier.index["block"]                                 # the block takes light from the floor beside it, and nothing from its own patches
            lost = taken.view(int(self.carrier.NP), -1).sum(1)
            self.assertEqual(float(lost[here].sum()), 0)
            self.assertGreater(float(lost[~here].sum()), 1e-3 * float(stood.sum()))
            self.assertGreater(int((lost == 0).sum()), int(self.carrier.NP) // 2)

    def test_with_the_same_rays_it_is_the_same_state(self):
        """One pass with the numbers of the build (its seed): the state, its moments and the flux of the patches are those of a source that asks everything."""
        for with_sky in (True, False):
            kept, whole = (DirectSource(self.carrier, scene=self.kernels, rays=1) for _ in range(2))         # (the passes send one ray a point everywhere)
            if with_sky:
                kept.sky, whole.sky = (sm.SkyMap(s, self.light, fine=1) for s in (kept, whole))
                whole.sky.divide(~torch.isin(self.carrier.patch_surface, torch.tensor([self.carrier.index["block"]], device="cuda")).cpu().numpy())      # (the same directions for both)
            kept.standing = StandingLight(kept, passes=1)
            for x, y in ((-.4, -.3), (.1, -.6), (-3.2, -1.4)):                                               # (the last one: inside of the shed)
                self.adapter.place(self.carrier, self.at(x, y))
                a, b = kept.add(self.adapter, self.state(), seed=1), whole.add(self.adapter, self.state(), seed=1)
                self.assertEqual(kept.standing.count, 1)
                for u, v in ((a.values, b.values), (a.moments, b.moments), (a.received, b.received)):
                    self.assertLess(float((u - v).abs().max() / v.abs().max()), 1e-5)                        # (single precision: 2e-6)

    def test_the_maps_have_less_noise_and_the_shadows_go_along(self):
        plain, _ = self.asked()
        kept, sky = self.asked()
        kept.standing = StandingLight(kept, passes=48, first=16)
        moves = [(-.9 + .1 * k, -.5 + .07 * k) for k in range(18)]
        for x, y in moves:
            self.adapter.place(self.carrier, self.at(x, y))
            plain.add(self.adapter, self.state())
            state = kept.add(self.adapter, self.state())
        self.assertEqual(kept.standing.count, 33)
        for _ in range(16):
            kept.add(self.adapter, self.state())
        self.assertEqual(kept.standing.count, 48)
        spot = torch.tensor([1.62 + moves[-1][0], 1.4 + moves[-1][1]], device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(9)
        near = spot + torch.tensor([.21, .27], device="cuda") * (1 + .8 * torch.rand((1500, 1), generator=gen, device="cuda")) * torch.nn.functional.normalize(torch.randn((1500, 2), generator=gen, device="cuda")) * 1.5
        up = torch.tensor([0., 0., 1.], dtype=DT, device="cuda").expand(1500, 3)
        q = self.carrier.locate(torch.full((1500,), self.carrier.index["floor"], device="cuda"), torch.cat((near, torch.zeros((1500, 1), device="cuda")), 1).to(DT), up)
        for name, (patch, uv) in dict(standing=self.places(self.of("floor", "left", "right", "rear", "front", "roof"), 1500, seed=2), beside_the_block=(q[0].to(torch.int32), torch.stack(q[1:3], 1).float().contiguous())).items():
            x, n = points_on(kept, patch, uv)
            want, i = found(self.light, x, n), (uv * kept.side).long().clamp(0, kept.side - 1)
            ok, taken = (sky.apart[patch.long(), i[:, 0] * kept.side + i[:, 1]] == 0) & (want.sum(1) > .05), sky.taken[patch.long()] == 1
            if name != "standing":                                                                           # (what the block takes there is not in the map, the camera asks it: SkyInTheImageTest)
                self.assertGreater(float(taken[ok].double().mean()), .9)
                continue
            ok &= ~taken
            off = [((s.sky.read(patch, uv).double() - want).abs().sum(1) / want.sum(1))[ok] for s in (plain, kept)]
            light = float(sky.read(patch, uv).double()[ok].sum() / want[ok].sum()) - 1
            print(f"{name}: {int(ok.sum())} places, one ray {float(off[0].median()):.4f} off in the median, kept {float(off[1].median()):.4f}; 95th percentile {float(off[0].quantile(.95)):.3f}, {float(off[1].quantile(.95)):.3f}; light {light:+.4f}")
            self.assertGreater(int(ok.sum()), 500)
            self.assertLess(float(off[1].median()), .8 * float(off[0].median()))                             # (.73, away from the block, where one ray is not bad either)
            self.assertLess(abs(light), .02)

    def lobed(self):
        """A split state as a room's: flat patches, and lobed ones of two kinds, some of which are in both parts."""
        car = self.carrier
        if getattr(self, "_lobed", None) is None:
            draw = torch.rand(int(car.NP), generator=torch.Generator(device="cuda").manual_seed(7), device="cuda")
            columns, mirror = Columns.uniform(car.nz, car.nphi, 11, 7), Mirror(SimpleNamespace(nz=car.nz, nphi=car.nphi, shape=(3, car.NB * 121, car.NB * 49)), .01)
            columns.E = torch.rand((car.NB * 49, 45), device="cuda", generator=torch.Generator(device="cuda").manual_seed(8))
            on = lambda mask: torch.nonzero(mask)[:, 0]
            self._lobed = StateSplit(car, draw < .7, [(columns, on((draw >= .7) & (draw < .9))), (mirror, on(draw >= .85))])
        return SplitField(self._lobed, 7, 7, moments=True)

    def test_the_rays_that_are_kept_bring_the_state_of_those_that_are_asked_anew(self):
        """coflo.transport.kept_rays: the rays that brought light past the shapes that stand, less those that the block stops, one by one; and the light on the block's own patches."""
        sources = [self.asked(fine=3)[0] for _ in range(2)]
        unread = self.of("rear")[:3]                                                                         # (patches that nobody reads by direction)
        for s in sources:
            s.standing = StandingLight(s, passes=3, first=3)
        sources[1]._kept.serves = lambda *_: False
        gap = lambda x, y: float((x - y).abs().max() / y.abs().max())
        for n, (x, y) in enumerate(((-.4, -.3), (.1, -.6), (-3.2, -1.4), (-.4, -.3))):                       # (the third one: inside of the shed)
            self.adapter.place(self.carrier, self.at(x, y))
            a, b = (s.add(self.adapter, self.lobed(), seed=2, unread=unread) for s in sources)
            kept = sources[0]._kept
            self.assertGreater(kept.stopped, 100)
            self.assertGreater(kept.near, kept.stopped)
            read = lambda patches: ~torch.isin(patches.long(), unread.long())                                # (what nobody reads by direction is asked at a few points, for its moments)
            every, NP = torch.arange(int(self.carrier.NP), device="cuda"), int(self.carrier.NP)
            split = a.split
            for name, u, v, of in (("flat", a.flat, b.flat, split.flat_patches), ("columns", a.held[0], b.held[0], split.parts[0].patches), ("mirror", a.held[1], b.held[1], split.parts[1].patches),
                                   ("moments", a.moments.view(NP, -1), b.moments.view(NP, -1), every), ("received", a.received, b.received, every)):
                self.assertGreater(float(v.abs().max()), 0)
                self.assertLess(gap(u[read(of)], v[read(of)]), 2e-5, (n, name))
            self.assertLess(gap(a.received[unread.long()], b.received[unread.long()]), .1)
            maps, taken = [s.sky for s in sources], sources[0].sky.taken == 1                                # (where the block takes light the map stays that past the shapes that stand, and is marked)
            self.assertIsNone(maps[1].taken)
            self.assertGreater(int(taken.sum()), 5)
            for name, stood in zip(("node", "block", "cosine"), sources[0].standing.maps):
                u, v = (getattr(m, name) for m in maps)
                self.assertLess(gap(u[~taken], v[~taken]), 1e-4, (n, name))
                self.assertTrue(torch.equal(u[taken], stood[taken]))
            self.assertTrue(torch.equal(a.unlit, b.unlit) or int((a.unlit != b.unlit).sum()) < 5)
            state = a
        count, wide, room = kept.count, kept.wide, kept.singles.room
        kept.wide, kept.singles.room = 10, 5                                                                  # lanes and room that do not do: the build is made once more
        kept.singles._given = {}
        again = sources[0].add(self.adapter, self.lobed(), seed=2, unread=unread)
        self.assertGreater(kept.wide, 10)
        self.assertLess(gap(again.values, state.values), 2e-5)
        self.assertEqual((kept.count, kept.wide), (count, wide))
        self.assertGreater(kept.singles.room, 5)
        sources[0].add(self.adapter, self.lobed(), seed=3, unread=unread)                                    # another seed: other rays
        self.assertNotEqual(kept.count, count)

    def test_what_nothing_is_in_the_way_of_stays_to_the_bit(self):
        source, sky = self.asked()
        source.standing = StandingLight(source, passes=4)
        rows = []
        for x in (-.4, -.35, -.3):
            self.adapter.place(self.carrier, self.at(x, -.3))
            state = source.add(self.adapter, self.state())
            rows.append((state.received.clone(), sky.node.clone(), sky.block.clone(), sky.cosine.clone()))
        lost = source.ask_apart(0, None, 1, 4, 2)
        self.assertEqual(source.standing.count, 4)
        lists, kinds = [], source._kinds
        source._kinds = lambda *a, **k: lists.append(kinds(*a, **k)) or lists[-1]
        for _ in range(2):                                                                                   # no list of patches is made again
            source.add(self.adapter, self.state())
        del source._kinds
        self.assertEqual(lists, [])
        same = torch.stack([(a.view(len(a), -1) == b.view(len(b), -1)).all(1) for one in rows[1:] for a, b in zip(rows[0], one)]).all(0)
        self.assertGreater(int((same & source.standing.stands).sum()), int(source.standing.stands.sum()) // 2)
        self.assertFalse(bool(same[~source.standing.stands].any()))
        quiet = torch.stack(lost[:3]).sum(0).view(len(same), -1).sum(1) == 0
        self.assertGreater(float(same[quiet & source.standing.stands].double().mean()), .9)

    def test_who_moves_first_starts_it_anew_and_a_moving_lamp_ends_it(self):
        with tempfile.TemporaryDirectory() as folder:
            scene, adapter, carrier = made(folder, more=dict(sky=heaven()))
            kernels = sk.KernelScene(adapter, carrier)
            source = DirectSource(carrier, scene=kernels, rays=2)
            source.sky, source.standing = sm.SkyMap(source, SkyLight(kernels)), None
            source.standing = kept = StandingLight(source, passes=6, first=2)
            split = StateSplit(carrier, torch.ones(carrier.NP, dtype=torch.bool, device="cuda"), [])
            field = lambda: SplitField(split, 7, 7, moments=True)
            names, shift = [n for n in carrier.index if n in kernels.shape_ids][:2], np.eye(4)
            counts = []
            for k in range(3):
                source.add(adapter, field())
                counts.append(kept.count)
            self.assertEqual((counts, bool(kept.stands.all())), ([2, 3, 4], True))
            for name in names:                                                                               # a shape moves that never moved
                shift[:3, 3] += .05, .03, .02
                adapter.place(carrier, {name: shift.copy()})
                source.add(adapter, field())
                counts.append(kept.count)
                self.assertFalse(bool(kept.stands[carrier.patch_surface == carrier.index[name]].any()))
            shift[:3, 3] += .05, .03, .02
            adapter.place(carrier, {names[0]: shift.copy()})                                                 # .. one that did
            source.add(adapter, field())
            self.assertEqual(counts[3:] + [kept.count], [2, 2, 3])
            self.assertEqual(int((~kept.stands).sum()), int(torch.isin(carrier.patch_surface, torch.tensor([carrier.index[n] for n in names], device="cuda")).sum()))
            # an emitter among the shapes that move
            moving = sk.KernelScene(adapter, carrier, loose=["lamp"])
            self.assertTrue(moving.lights_move and not kernels.lights_move)
            a, b = (DirectSource(carrier, scene=moving, rays=2) for _ in range(2))
            a.sky, b.sky = (sm.SkyMap(s, SkyLight(moving)) for s in (a, b))
            a.standing = StandingLight(a, passes=64)
            for _ in range(58):                                                                              # (the light of the sky is gathered; the lamp's is asked anew at every build)
                u = a.add(adapter, field())
            self.assertTrue(a.standing.whole and a._kept.fresh[-1].lamps.asks and a._kept.fresh[-1].mark == 1)
            v = sum(b.add(adapter, field(), seed=k).received for k in range(32)) / 32
            print("the light of a lamp that moves", float(u.received.sum() / v.sum()), float((u.received - v).abs().sum() / v.sum()))
            self.assertLess(abs(float(u.received.sum() / v.sum()) - 1), .005)
            self.assertLess(float((u.received - v).abs().sum() / v.sum()), .03)
            nobody = a.sky.light.among(np.zeros(len(moving.parts.emitters), dtype=bool))
            self.assertFalse(nobody.asks or nobody.others)
            # .. and that goes: its light goes with it
            u, before = None, u.received
            shift = np.eye(4); shift[:3, 3] = .3, 0, -.4
            adapter.place(carrier, {"lamp": shift})
            u, v = a.add(adapter, field()).received, sum(b.add(adapter, field(), seed=k).received for k in range(32)) / 32
            print("..", float((u - v).abs().sum() / v.sum()), float((before - v).abs().sum() / v.sum()))
            self.assertLess(float((u - v).abs().sum() / v.sum()), .03)
            self.assertGreater(float((before - v).abs().sum() / v.sum()), 5 * float((u - v).abs().sum() / v.sum()))
            adapter.place(carrier, {"lamp": np.eye(4)})


@GPU
class SkyInTheImageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.scene, cls.adapter, cls.carrier = made(cls.folder, more=dict(sky=heaven(), sign=None))
        a, car = cls.adapter, cls.carrier
        cls.groups = MaterialGroups(a, car)
        compiler, cls.operators = AngularCompiler(car.nz, car.nphi, 7, 11), {}
        for g, points in cls.groups.representatives(per_group=1, seed=1).items():
            patch, q, scale = points[0]
            cls.operators[g] = compiler.compile([point_response(a, car, patch, q, scale, seed=17)], 16, seed=5 + g)
        cls.spatial = SpatialWeights(car, 7, 5, cls.groups.group_scale, per_node=64, seed=2, stratified=True)
        cls.camera, cls.points = cls.renderer(sky=None), cls.renderer(sky=dict(suns=4))
        cls.seen, cls.names = seen_shapes(cls.camera.tracer, a)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.groups = cls.spatial = cls.operators = cls.camera = cls.points = None
        gc.collect()

    @classmethod
    def renderer(cls, **settings):
        return fh.FirstHitRenderer(cls.adapter, cls.carrier, cls.operators, cls.spatial, None, None, links=LINKS, **settings)

    def test_the_image_is_that_of_a_camera_that_asks_the_environment(self):
        """Shape by shape: the light that a pixel gets straight from the emitters, over 16 builds with other points; and at one sample far less noise."""
        means, one = [], []
        for r in (self.camera, self.points):
            each = []
            for k in range(16):
                r.seed = r.chains.seed = k
                r.update()
                each.append(r.image(256, 100 + k)[1]["L1"].sum(1))
            r.seed = r.chains.seed = 0
            r.update()
            means.append(torch.stack(each))
            one.append(torch.stack([r.image(1, 500 + k)[1]["L1"].sum(1) for k in range(8)]))
        a, b = means
        for k, name in enumerate(self.names, -1):
            rows = self.seen == k
            if name in ("nothing", "lamp") or not bool(rows.any()):
                continue
            x, y = a[:, rows].mean(1), b[:, rows].mean(1)
            if float(x.max()) == 0:                                                                          # (a sheet seen from behind)
                self.assertEqual(float(y.max()), 0., name)
                continue
            ratio, noise = float(y.mean() / x.mean()), float((x.std() ** 2 + y.std() ** 2).sqrt() / 4 / x.mean())
            print(f"   {name:8s} {int(rows.sum()):5d} pixels: {ratio:.4f} of the camera's own, noise {noise:.4f}")
            self.assertLess(abs(ratio - 1), .015 + 4 * noise, name)
        want = a.mean(0)
        noise = [float((x - want).abs().mean() / want.mean()) for x in one]
        print(f"one sample: the mean pixel is {noise[0]:.3f} off by the camera's light sample, {noise[1]:.3f} with the sky from the points")
        self.assertLess(noise[1], .5 * noise[0])

    def test_fewer_reads_than_samples_and_a_state_from_before_an_edit(self):
        r = self.points
        r.update()
        every, few = (torch.stack([r.image(32, 40 + k, reads=n)[1]["L1"].sum(1) for k in range(8)]).mean(0) for n in (None, 2))
        self.assertLess(abs(float(few.mean() / every.mean()) - 1), .01)
        with self.assertRaisesRegex(ValueError, "reads must not be 0"):
            r.image(4, 1, reads=0)
        shift = np.eye(4)
        shift[:3, 3] = .3, -.4, .2
        try:
            self.adapter.place(self.carrier, dict(ball=shift))
            self.assertTrue(r.stale and r.points.sky.revision != self.carrier.pose_revision)
            stale = r.image(64, 7)[1]["L1"]
            self.assertEqual(r.points.sky.revision, self.carrier.pose_revision)
            self.camera.update()
            fresh = self.camera.image(1024, 8)[1]["L1"]
            self.assertLess(abs(float(stale.mean() / fresh.mean()) - 1), .03)                                    # the camera's part is that of the present poses
        finally:
            self.adapter.place(self.carrier, dict(ball=np.eye(4)))

    def test_one_sample_can_go_through_the_middle_of_its_pixel(self):
        r = self.points
        r.update()
        a, b = (r.image(1, seed, middle=True)[1] for seed in (3, 4))
        self.assertTrue(torch.equal(a["EMIT"], b["EMIT"]))                                                   # another seed, the same rays
        read = (self.seen != self.names.index("mirror") - 1) & (self.seen != self.names.index("plate") - 1)     # (these pass the path on in a drawn direction)
        torch.testing.assert_close(a["H"][read], b["H"][read], rtol=1e-6, atol=1e-9)
        self.assertFalse(torch.equal(r.image(1, 3)[1]["EMIT"], r.image(1, 4)[1]["EMIT"]))
        W, H = self.adapter.resolution
        u, v = torch.meshgrid((torch.arange(W) + .5) / W, (torch.arange(H) + .5) / H, indexing="xy")
        ray = self.adapter.sensor.sample_ray(0., .5, mi.Point2f(mi.Float(u.reshape(-1).numpy()), mi.Float(v.reshape(-1).numpy())), mi.Point2f(.5))[0]
        o, d = (torch.stack([x[k].torch() + torch.zeros(W * H, device="cuda") for k in range(3)], 1).float().contiguous() for x in (ray.o, ray.d))
        out = r.tracer.meets(o, d)[0][:, 0] < 0                                                             # what the middle of a pixel sees of the sky is its colour
        self.assertGreater(int(out.sum()), 50)
        torch.testing.assert_close(a["EMIT"][out], r.tracer.skies(d[out].contiguous())[0], rtol=1e-3, atol=1e-4)
        with self.assertRaisesRegex(ValueError, "one sample"):
            r.image(4, 1, middle=True)

    def test_the_state_is_the_same_with_the_light_that_is_kept(self):
        """With materials: lobed patches take their light by direction. One pass with the build's numbers against a renderer that asks everything at every build."""
        shift, states = np.eye(4), []
        shift[:3, 3] = .3, -.4, .2
        kept, whole = (self.renderer(sky=dict(suns=4, fine=1, passes=n), rays=1, chains=False) for n in (1, 0))
        try:
            for r in (kept, whole):
                r.seed = 1
                self.adapter.place(self.carrier, dict(ball=np.eye(4)))
                r.update()
                self.adapter.place(self.carrier, dict(ball=shift))
                if r is whole:                                                                               # (the same directions for both: the shares of the sky's fields past the shapes that stand)
                    r.points.sky.divide(kept.points.standing.stands.cpu().numpy())
                r.update()
                states.append(r.state)
            self.assertIsNone(whole.points.standing)
            self.assertEqual((kept.points.standing.count, bool(kept.points.standing.stands.all())), (1, False))
            a, b = (x.values.double() for x in states)
            self.assertLess(float((a - b).norm() / b.norm()), 1e-5)
        finally:
            self.adapter.place(self.carrier, dict(ball=np.eye(4)))

    def test_what_moves_takes_the_sky_s_light_where_the_camera_looks(self):
        """The ball over the floor: pixel by pixel the light is that of a camera that asks the environment; with the maps of the sky alone, which have the floor without the ball, it is not."""
        shift = lambda x: dict(ball=np.array([[1, 0, 0, x], [0, 1, 0, -.4], [0, 0, 1, -.05], [0, 0, 0, 1]], np.float64))
        plain, points = self.renderer(sky=None), self.renderer(sky=dict(suns=4, first=64))
        try:
            for x in (.3, .5):
                self.adapter.place(self.carrier, shift(x))
                plain.update(), points.update()
            sky, taken = points.points.sky, points.points.sky.taken
            self.assertGreater(int((taken == 1).sum()), 0)
            seen, names = seen_shapes(plain.tracer, self.adapter)
            mean, images = lambda r: sum(r.image(256, 700 + k)[1]["L1"].sum(1) for k in range(24)) / 24, []
            for r, mark in ((plain, None), (points, taken), (points, None)):
                sky.taken = mark
                images.append(mean(r))
            rows = seen == names.index("floor") - 1
            off = [float((x - images[0])[rows].abs().sum() / images[0][rows].sum()) for x in images[1:]]
            print("under what moves: off by", off, "light", float(images[1][rows].sum() / images[0][rows].sum()))
            self.assertLess(off[0], .03)
            self.assertGreater(off[1], 1.5 * off[0])
            self.assertLess(abs(float(images[1][rows].sum() / images[0][rows].sum()) - 1), .01)
        finally:
            self.adapter.place(self.carrier, dict(ball=np.eye(4)))

    def test_the_answer_to_the_light_that_stands_is_kept(self):
        """Once the light past the standing shapes is gathered, the source state holds what a build changes of it alone, and the first response answers that: against a renderer that puts together the whole
        light and answers all of it."""
        shift = lambda x, z=.2: dict(ball=np.array([[1, 0, 0, x], [0, 1, 0, -.4], [0, 0, 1, z], [0, 0, 0, 1]], np.float64))
        kept, whole = (self.renderer(sky=dict(suns=4, passes=3, first=1)) for _ in range(2))
        ahead = whole.points.ahead
        whole.points.ahead = lambda *a, apart=False: ahead(*a)
        try:
            for k, step in enumerate((shift(.3), shift(.32), shift(.34), shift(.3), shift(.5, .1), shift(.5, .1), shift(-.4), shift(.3))):
                self.adapter.place(self.carrier, step, mitsuba=False)
                for r in (kept, whole):
                    r.update()
                self.assertEqual(kept.points._kept.field is None, k < 2)                                     # (three passes)
                a, b = (r.state.values.double() for r in (kept, whole))
                self.assertLess(float((a - b).abs().max() / b.abs().max()), 2e-5, k)
            self.assertGreater(len(kept.states.split.lobed_patches), 0)
            self.assertIsNone(whole.points._kept.field)
            answer = kept.states._answer
            self.adapter.place(self.carrier, shift(.31), mitsuba=False)
            kept.update()
            self.assertIs(kept.states._answer, answer)                                                       # (not made again)
        finally:
            self.adapter.place(self.carrier, dict(ball=np.eye(4)))

    def test_states_that_are_too_large_are_not_kept(self):
        """Where a state takes more than split_states.KEPT the answer to the light that stands is not kept from build to build, and the state is the same (WL152: with all patches of the Dining Room as their
        responses say, what was kept did not fit on the device)."""
        shift = lambda x: dict(ball=np.array([[1, 0, 0, x], [0, 1, 0, -.4], [0, 0, 1, .2], [0, 0, 0, 1]], np.float64))
        kept, large = (self.renderer(sky=dict(suns=4, passes=2, first=2)) for _ in range(2))
        try:
            for x in (.3, .32, .34):
                self.adapter.place(self.carrier, shift(x), mitsuba=False)
                kept.update()
                with mock.patch.object(split_states, "KEPT", 0):
                    large.update()
                a, b = (r.state.values.double() for r in (kept, large))
                self.assertLess(float((a - b).abs().max() / b.abs().max()), 2e-5)
            self.assertIsNotNone(kept.points._kept.field)
            self.assertIsNone(large.points._kept.field)
            self.assertIsNone(large.states._answer)
        finally:
            self.adapter.place(self.carrier, dict(ball=np.eye(4)))

    def test_an_update_that_knows_the_view_sends_the_camera_s_rays_off_first(self):
        """update(view=): the image is the one that image() makes by itself, to the bit; other arguments, a later edit or light that was made once more afterwards send the rays again. The launches of a build
        are as wide as the build before needed: one that needs more is composed once more, with the same result."""
        torch.manual_seed(0)
        local = torch.zeros((self.carrier.NP, 16), dtype=torch.float32, device="cuda"), ((0., 0., 1.5), 3.)
        R = fh.FirstHitRenderer(self.adapter, self.carrier, self.operators, self.spatial, GlobalGenerator().to("cuda").eval(), local, links=LINKS, sky=dict(suns=4, first=64, look=4), clusters=True)       # (look=4: the ball's patches remember nothing, and an image is a matter of the pose alone)
        view, shift = dict(spp=1, seed=5), lambda x: dict(ball=np.array([[1, 0, 0, x], [0, 1, 0, -.4], [0, 0, 1, .2], [0, 0, 0, 1]], np.float64))
        try:
            for x in (.3, .32):
                self.adapter.place(self.carrier, shift(x), mitsuba=False)
                R.update()
            sent, start = [], fh.KernelCamera.start
            with mock.patch.object(fh.KernelCamera, "start", lambda *a, **k: sent.append(1) or start(*a, **k)):
                want = R.image(**view)
                self.adapter.place(self.carrier, shift(.3), mitsuba=False)
                R.update()
                self.adapter.place(self.carrier, shift(.32), mitsuba=False)
                R.update(view=view)
                self.assertEqual(len(sent), 2)
                have = R.image(**view)
                self.assertEqual(len(sent), 2)                                                              # (not sent again)
                self.assertLess(float((have[0] - want[0]).abs().max()), 1e-5 * float(want[0].max()))
                R.update(view=view)
                other = R.image(1, 6)                                                                       # another view than was announced
                self.assertEqual(len(sent), 4)
                self.assertGreater(float((other[0] - have[0]).abs().max()), 0)
                R.update(view=view)                                                                         # the chains are traced once more, by who asks for more lanes than there were
                R.chains.standing.now += 1
                R.image(**view)
                self.assertEqual(len(sent), 6)
                # too few lanes everywhere: what was launched with them is launched again
                self.adapter.place(self.carrier, shift(.3), mitsuba=False)
                R.update()
                composed, whole = [], R._composed
                R._composed = lambda *a: composed.append(1) or whole(*a)
                R.chains.standing.lanes, R.points._kept.wide, R.coupling.rel._told = 3, 3, [k // 9 for k in R.coupling.rel._told]
                self.adapter.place(self.carrier, shift(.32), mitsuba=False)
                R.update(view=view)
                again = R.image(**view)
                self.assertGreater(len(composed), 1)
                self.assertLess(float((again[0] - want[0]).abs().max()), 1e-5 * float(want[0].max()))
        finally:
            self.adapter.place(self.carrier, dict(ball=np.eye(4)))

    def test_where_it_cannot_be_had_it_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Mitsuba was asked for"):
            self.renderer(sky="points", tracer="mitsuba")
        with self.assertRaisesRegex(ValueError, "'points' or a dict"):
            self.renderer(sky="map")
        with self.assertRaises(TypeError):
            self.renderer(sky=dict(rayz=2))

    def test_it_is_the_default_where_it_can_be_had(self):
        r = self.renderer()
        self.assertEqual((r.unmapped, r.points.sky.suns, r.points.standing.passes), ("", self.points.points.sky.suns, self.points.points.standing.passes))
        same = self.renderer(sky="points")
        for one in (r, same):
            one.update()
        a, b = (one.image(64, 9)[1]["L1"] for one in (r, same))
        self.assertLess(float((a - b).abs().mean() / a.mean()), 1e-3)
        for settings, why in ((dict(sky=None), "not asked for"), (dict(tracer="mitsuba"), "Mitsuba was asked for"), (dict(source="traced", launches=1, packets=1 << 16), "does not come from points")):
            r = self.renderer(**settings)
            self.assertIn(why, r.unmapped)
            self.assertTrue(r.points is None or r.points.sky is None and r.points.standing is None)
        dense = self.renderer(split=False)                                                                   # states with every direction node: the maps are the same light
        dense.update()
        self.assertEqual(dense.unmapped, "")
        self.assertLess(abs(float(dense.image(64, 9)[1]["L1"].mean() / a.mean()) - 1), .02)

    def test_without_an_environment_the_light_of_the_lamps_is_kept_and_the_camera_asks_as_before(self):
        """Worklog 166: a scene lit by lamps alone has its light in two parts too (a sky that sends nothing), so what is kept under a sky is kept there; the camera is given no map and asks every emitter itself."""
        folder = tempfile.mkdtemp()
        try:
            _, adapter, carrier = made(folder, sky=None)
            groups = MaterialGroups(adapter, carrier)
            self.assertEqual(len(groups), len(self.groups))
            make = lambda **how: fh.FirstHitRenderer(adapter, carrier, self.operators, SpatialWeights(carrier, 7, 5, groups.group_scale, per_node=64, seed=2, stratified=True), None, None, links=LINKS, **how)
            r, plain = make(), make(sky=None)
            self.assertEqual((r.unmapped, r.points.sky.has_sky, r.points.sky.rays, r.points.standing.passes), ("", False, 0, 64))
            self.assertEqual((plain.unmapped, plain.points.sky, plain.points.standing), ("they were not asked for", None, None))
            self.assertIs(make(sky="points").points.sky.has_sky, False)
            shift = np.eye(4)
            for k in range(3):                                                                               # at rest, then with the box moving
                shift[:3, 3] = .1 * k, -.05 * k, 0
                adapter.place(carrier, dict(box=shift.copy()))
                for one in (r, plain):
                    one.update()
                self.assertIsNone(r._camera(r._view(1, 1), r.chains).sky)
                (x, a), (y, b) = (one.image(64, 9) for one in (r, plain))
                self.assertLess(float((a["L1"] - b["L1"]).abs().max()), 1e-6 * float(b["L1"].max()))             # the light that the camera asks itself: the same rays
                self.assertGreater(float(y.mean()), 0)
                self.assertLess(abs(float(x.mean() / y.mean()) - 1), .02)                                    # .. and the states are two estimates of one light
            self.assertTrue(bool((~r.points.standing.stands).any()) and r.points._kept.made > 0)
            adapter.place(carrier, dict(box=np.eye(4)))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@GPU
class LampsAloneTest(unittest.TestCase):
    """Worklog 166: the light of emitters in a scene without an environment, kept past the shapes that stand as under a sky (coflo.physical.sky_light, ``has_sky`` False)."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.scene, cls.adapter, cls.carrier = made(cls.folder, sky=None)
        cls.kernels = sk.KernelScene(cls.adapter, cls.carrier)
        cls.light = SkyLight(cls.kernels)
        cls.adapter.place(cls.carrier, cls.at(.05, 0))
        cls.kernels.follow()                                                                                 # from here on the box is a shape that moves

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.kernels = cls.light = None
        gc.collect()

    @staticmethod
    def at(x, y):
        return dict(box=np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64))

    def asked(self, keep=True, **settings):
        source = DirectSource(self.carrier, scene=self.kernels, **settings)
        if keep:
            source.sky = sm.SkyMap(source, self.light)
        return source

    def state(self):
        if getattr(self, "_split", None) is None:
            self._split = StateSplit(self.carrier, torch.ones(int(self.carrier.NP), dtype=torch.bool, device="cuda"), [])
        return SplitField(self._split, 7, 7, moments=True)

    def test_no_ray_goes_to_a_sky_that_is_not_there(self):
        source = self.asked()
        sky = source.sky
        self.assertEqual((sky.has_sky, sky.rays, sky.fine, source._ways(1), source._ways(source.rays)), (False, 0, 0, (1, 0), (source.rays, 0)))
        sky.aim()
        self.assertEqual((tuple(sky.view.shape), float(sky.view.abs().max())), ((int(self.carrier.NP), self.light.fields), 0.))
        state = source.add(self.adapter, self.state())
        self.assertGreater(float(state.received.sum()), 0)
        self.assertEqual((float(sky.node.abs().max()), float(sky.block.abs().max()), sky.taken), (0., 0., None))

    def test_a_ray_is_one_of_the_two(self):
        """Now = past the shapes that stand - taken by the moving ones, ray by ray and to the bit, also for the light in two parts without a sky."""
        self.assertEqual(self.kernels.moving_surfaces, [self.carrier.index["box"]])
        source = self.asked()
        source.sky.aim()
        now, stood, taken = (torch.stack(source.ask_apart(5, None, 2, 0, k)[:3], -1) for k in (0, 1, 2))
        self.assertTrue(torch.equal(now, stood - taken))
        lost = taken.view(int(self.carrier.NP), -1).sum(1)
        self.assertGreater(float(lost.sum()), 1e-4 * float(stood.sum()))
        self.assertGreater(int((lost == 0).sum()), int(self.carrier.NP) // 2)

    def test_the_rays_that_are_kept_bring_the_state_of_those_that_are_asked_anew(self):
        """coflo.transport.kept_rays without an environment: the rays that brought the lamps' light past the shapes that stand, less those that the box stops, and the light on the box's own patches."""
        sources = [self.asked() for _ in range(2)]
        for s in sources:
            s.standing = StandingLight(s, passes=3, first=3)
        sources[1]._kept.serves = lambda *_: False
        gap = lambda x, y: float((x - y).abs().max() / y.abs().max())
        for n, (x, y) in enumerate(((-.4, -.3), (.1, -.6), (-.9, .5), (-.4, -.3))):
            self.adapter.place(self.carrier, self.at(x, y))
            a, b = (s.add(self.adapter, self.state(), seed=2) for s in sources)
            kept = sources[0]._kept
            self.assertGreater(kept.made, n)
            self.assertGreater(kept.near, 0)
            for name, u, v in (("flat", a.flat, b.flat), ("moments", a.moments, b.moments), ("received", a.received, b.received)):
                self.assertGreater(float(v.abs().max()), 0)
                self.assertLess(gap(u, v), 2e-5, (n, name))
            self.assertIsNone(sources[0].sky.taken)
        self.assertGreater(kept.stopped, 0)

    def test_it_is_the_light_of_a_source_that_asks_every_emitter(self):
        """In the mean, with the box at several places: the light kept and the light asked as one whole at every build (DirectSource without ``sky``)."""
        kept, plain = self.asked(), self.asked(keep=False)
        kept.standing = StandingLight(kept, passes=32, first=32)
        for x, y in ((-.4, -.3), (.6, .2)):
            self.adapter.place(self.carrier, self.at(x, y))
            u = sum(kept.add(self.adapter, self.state(), seed=k).received.double() for k in range(24)) / 24
            v = sum(plain.add(self.adapter, self.state(), seed=k).received.double() for k in range(24)) / 24
            w = sum(plain.add(self.adapter, self.state(), seed=100 + k).received.double() for k in range(24)) / 24
            off, noise = float((u - v).abs().sum() / v.sum()), float((w - v).abs().sum() / v.sum())
            print(f"lamps alone, box at {x}, {y}: light kept over asked anew {float(u.sum() / v.sum()):.4f}, by patch {off:.4f} (two askings: {noise:.4f})")
            self.assertLess(abs(float(u.sum() / v.sum()) - 1), .01)
            self.assertLess(off, 2.5 * noise + .005)

    def test_a_lamp_that_moves_is_asked_anew_and_one_that_stands_is_kept(self):
        """Two emitters and no environment: with the lamp among the moving shapes the sign's light is kept and the lamp's asked at every build; and when the lamp goes, its light goes with it."""
        moving = sk.KernelScene(self.adapter, self.carrier, loose=["lamp"])
        self.assertTrue(moving.lights_move and not self.kernels.lights_move)
        a, b = (DirectSource(self.carrier, scene=moving, rays=2) for _ in range(2))
        a.sky = sm.SkyMap(a, SkyLight(moving))
        a.standing = StandingLight(a, passes=64)
        try:
            for _ in range(58):
                u = a.add(self.adapter, self.state())
            self.assertTrue(a.standing.whole and a._kept.fresh[-1].lamps.asks and a._kept.fresh[-1].mark == 1)
            mean = lambda: sum(b.add(self.adapter, self.state(), seed=k).received for k in range(32)) / 32
            v = mean()
            print("lamps alone, a lamp that moves", float(u.received.sum() / v.sum()), float((u.received - v).abs().sum() / v.sum()))
            self.assertLess(abs(float(u.received.sum() / v.sum()) - 1), .005)
            self.assertLess(float((u.received - v).abs().sum() / v.sum()), .03)
            before, shift = u.received, np.eye(4)
            shift[:3, 3] = .3, 0, -.4
            self.adapter.place(self.carrier, dict(lamp=shift))
            u, v = a.add(self.adapter, self.state()).received, mean()
            print("..", float((u - v).abs().sum() / v.sum()), float((before - v).abs().sum() / v.sum()))
            self.assertLess(float((u - v).abs().sum() / v.sum()), .03)
            self.assertGreater(float((before - v).abs().sum() / v.sum()), 5 * float((u - v).abs().sum() / v.sum()))
        finally:
            self.adapter.place(self.carrier, dict(lamp=np.eye(4)))


if __name__ == "__main__":
    unittest.main()
