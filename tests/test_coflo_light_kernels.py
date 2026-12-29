"""The light-side passes on the scene for kernels (coflo.physical.scene_kernel) against the same passes through Mitsuba: the delta chains
(coflo.transport.delta_chains, ``scene=``) and the source state from points (coflo.transport.direct_source, ``scene=``), on a small scene of meshes and
rectangles with chain surfaces, two emitters and shapes that move. Both ways start from the same points with the same numbers; the maps from the numbers
to a direction towards an emitter and to a scattered direction are not Mitsuba's, so the two agree as two estimates of one integral do. The noise is what
seeds of the former way show among themselves."""
import math
import unittest

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.interop import array, to_dr3                        # noqa: E402
from coflo.physical import scene_kernel as sk                           # noqa: E402
from coflo.physical.mesh_scene import MeshSceneAdapter                  # noqa: E402
from coflo.transport.delta_chains import DeltaChains, chain_surfaces    # noqa: E402
from coflo.transport.direct_source import DirectSource                  # noqa: E402
from coflo.transport.split_states import SplitField, StateSplit         # noqa: E402

DT = torch.float64
T = mi.ScalarTransform4f
COUNT, EVENTS = 1 << 18, 4                                              # start points of a trace, the longest chain
rgb = lambda *v: dict(type="rgb", value=list(v))
metal = lambda v: dict(type="srgb", color=v, unbounded=True)
GOLD = dict(type="roughconductor", distribution="ggx", alpha=.02, eta=metal([.143, .375, 1.442]), k=metal([3.983, 2.386, 1.603]))
STEEL = dict(type="twosided", material=dict(type="roughconductor", distribution="beckmann", alpha=.03, eta=metal([2.9, 2.9, 2.6]), k=metal([3.1, 2.9, 2.8])))


def scene_dict(**parts):
    """A floor and two walls (Mitsuba's rectangles: diffuse, rough plastic, a diffuse sheet with two sides), two metal slabs whose lobes are narrower than a
    direction bin (the chain surfaces: ``mirror``, and ``steel`` with two sides), a diffuse block, a lamp and a sky of one colour. The slabs and the block are
    meshes that stand free. parts: other parts for it."""
    rect = lambda m, bsdf: dict(type="rectangle", to_world=m, bsdf=bsdf)
    cube = lambda m, bsdf, **more: dict(type="cube", to_world=m, bsdf=bsdf, **more)
    out = dict(
        type="scene",
        floor=rect(T.scale([2, 2, 1]), dict(type="diffuse", reflectance=rgb(.5, .45, .4))),
        back=rect(T.translate([0, 2, 1.5]) @ T.rotate([1, 0, 0], 90) @ T.scale([2, 1.5, 1]), dict(type="roughplastic", distribution="beckmann", alpha=.3, diffuse_reflectance=rgb(.5, .2, .2))),
        side=rect(T.translate([-2, 0, 1.5]) @ T.rotate([0, 1, 0], 90) @ T.scale([1.5, 2, 1]), dict(type="twosided", material=dict(type="diffuse", reflectance=rgb(.3, .5, .6)))),
        mirror=cube(T.translate([1.2, .4, .9]) @ T.rotate([0, 0, 1], 30) @ T.rotate([0, 1, 0], -20) @ T.scale([.05, .8, .8]), GOLD),
        steel=cube(T.translate([-.6, -.9, .4]) @ T.rotate([0, 0, 1], 15) @ T.scale([.5, .4, .3]), STEEL),
        block=cube(T.translate([-.8, .9, .45]) @ T.rotate([0, 0, 1], 40) @ T.scale([.35] * 3), dict(type="diffuse", reflectance=rgb(.7, .6, .4))),
        lamp=cube(T.translate([.3, -.2, 2.6]) @ T.scale([.4, .4, .02]), dict(type="diffuse", reflectance=rgb(0., 0., 0.)), emitter=dict(type="area", radiance=rgb(9., 8., 6.))),
        sky=dict(type="constant", radiance=rgb(.3, .4, .6)),
        sensor=dict(type="perspective", fov=60, to_world=T.look_at(origin=[3.5, -3.5, 2.5], target=[0, 0, .6], up=[0, 0, 1]), film=dict(type="hdrfilm", width=32, height=32, rfilter=dict(type="box"))))
    out.update(parts)
    return out


def made(**parts):
    """(adapter, carrier) of the test's scene."""
    adapter = MeshSceneAdapter(mi.load_dict(scene_dict(**parts)), .5, mesh=dict(partition="atlas"))
    return adapter, SurfaceCarrier(adapter.specs, device="cuda")


def turned_about(centre, degrees, shift):
    """[4, 4]: a turn about the vertical through ``centre``, then a shift."""
    a, c = math.radians(degrees), np.array(centre, np.float64)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    m[:3, 3] = c - m[:3, :3] @ c + np.array(shift, np.float64)
    return m


MOVES = dict(mirror=turned_about((1.2, .4, .9), 35., (-.25, .1, .05)), block=turned_about((-.8, .9, .45), -20., (.3, -.2, .1)))


# ---------------------------------------------------------------------------------------------------- what is compared
def l2(x, y):
    return float((x.double() - y.double()).norm() / y.double().norm().clamp_min(1e-300))


def mean_of(rows, key, part=slice(None)):
    return torch.stack([r[key] for r in rows[part]]).double().mean(0)


def apart(old, new, key):
    """Of a quantity with many entries, drawn several times each way: (the relative L2 between the means of all draws of the two ways, the same between the
    means of the two halves of the former way's draws). Two unbiased ways differ by about 0.7 of what the halves differ by."""
    return l2(mean_of(new, key), mean_of(old, key)), l2(mean_of(old, key, slice(1, None, 2)), mean_of(old, key, slice(0, None, 2)))


def one_draw_apart(old, new, key):
    """The same of single draws: (one draw of the new way against the former way's draw of that seed, the former way's next draw against that one)."""
    return l2(new[0][key], old[0][key]), l2(old[1][key], old[0][key])


def errors(old, new, key):
    """Of a number drawn several times each way: by how many standard errors the means of the two ways differ, and the two means."""
    a, b = (np.array([float(r[key]) for r in rows]) for rows in (old, new))
    ea, eb = (x.std(ddof=1) / math.sqrt(len(x)) for x in (a, b))
    return float((b.mean() - a.mean()) / max(math.hypot(ea, eb), 1e-300)), float(a.mean()), float(b.mean())


def irradiance(chains, G=4):
    """[NP]: the irradiance of the chains' maps (RGB summed), the mean of G x G read points a patch."""
    car = chains.carrier
    lane = dr.arange(mi.UInt32, int(car.NP) * G * G)
    patch = lane // (G * G)
    cell = lane - patch * (G * G)
    E, _, has = chains.look_up(patch, (mi.Float(cell // G) + .5) / G, (mi.Float(cell - cell // G * G) + .5) / G, mi.Float(.5), mi.Bool(True))
    return dr.select(has, E[0] + E[1] + E[2], 0.).torch().double().view(-1, G * G).mean(1)


def traced(chains, seeds, received=None):
    """Of a trace for every seed: the number of arrivals, their flux (RGB summed) in all, through one event, through two and through more, the flux that
    every patch receives [NP] and the maps' mean irradiance on it [NP]. received: the flux that the patches receive from the sources, which says how many
    start points a chain patch gets (as a renderer hands it over from its source state); None: the chains' own pilot asks."""
    car, rows = chains.carrier, []
    for seed in seeds:
        chains.trace(seed=seed, received=received)
        rec = chains.records                                            # (of all start points: no more of them than ``keep``)
        flux = rec["flux"].double().sum(1)
        by = torch.zeros(chains.events + 1, dtype=DT, device=car.device).index_add_(0, rec["events"].long(), flux)
        # (arrivals: how many paths arrive hangs on which emitter they start from, and the kernels choose by what each brings, Mitsuba each as often: the flux is what has to agree)
        rows.append(dict(arrivals=chains.arrivals, total=float(chains.flux().sum()), one=float(by[1]), two=float(by[2]), more=float(by[3:].sum()),
                         per=torch.zeros(car.NP, dtype=DT, device=car.device).index_add_(0, rec["patch"].long(), flux), maps=irradiance(chains)))
    return rows


def chains_apart(old, new):
    """What two series of traces differ by: standard errors of the numbers; relative L2 of the patches' fluxes and of the maps, of the means beside the former
    way's noise and of one trace beside the former way's other trace."""
    out = {key: errors(old, new, key)[0] for key in ("arrivals", "total", "one", "two", "more")}
    for key in ("per", "maps"):
        out[key], out[key + " noise"] = apart(old, new, key)
        out[key + ", a draw"], out[key + ", a draw's noise"] = one_draw_apart(old, new, key)
    return out


def source_states(source, adapter, split, seeds, unread=None):
    """Of a split source state with bin moments for every seed: the flux of all patches, the flux that every patch receives [NP], the flat patches' nodes,
    the flux by patch and direction bin [NP, NB] and the rows of the patches that keep the direction."""
    car, rows = source.car, []
    for seed in seeds:
        field = source.add(adapter, SplitField(split, 7, 7, moments=True), seed=seed, unread=unread)
        row = dict(total=float(field.received.double().sum()), received=field.received.double(), flat=field.flat.double().sum(-1),
                   bins=field.moments.view(car.NP, car.NB, 5, 3)[:, :, 0].double().sum(-1))
        if field.full is not None:
            row["full"] = field.full.values.double().sum(-1)
        rows.append(row)
    return rows


def source_apart(old, new):
    """What two series of source states differ by: standard errors of the flux of all patches; of every part the relative L2 of the means beside the former
    way's noise, and of one draw beside the former way's other draw."""
    out = dict(total=errors(old, new, "total")[0])
    for key in (k for k in old[0] if k != "total"):
        out[key], out[key + " noise"] = apart(old, new, key)
        out[key + ", a draw"], out[key + ", a draw's noise"] = one_draw_apart(old, new, key)
    return out


def received_flux(adapter, car, scene):
    """[NP]: the flux that every patch receives from the sources, as a source state on the kernel scene tells it."""
    split = StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"))
    return DirectSource(car, scene=scene).add(adapter, SplitField(split, 7, 7), seed=0).received.clone()


def start_points(chains, per=64, seed=5):
    """Start points on the pieces of the chain patches at the present poses, ``per`` a patch from the same numbers at every call: the points [n, 3], and the
    share of them from which a probe of Mitsuba's scene meets the patch's own surface."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    row = torch.arange(len(chains.patches), dtype=torch.int32, device="cuda").repeat_interleave(per)
    u, v = (torch.rand(len(row), device="cuda", generator=gen) for _ in range(2))
    p, n = chains._on_pieces(row, u, v)
    _, own = chains._probe(to_dr3(p, mi.Point3f), to_dr3(n), mi.UInt32(array(mi.Int32, row)))
    return p.clone(), int(dr.count(own)) / len(row)


# ---------------------------------------------------------------------------------------------------- the tests
@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class LightKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter, cls.car = made()
        ok, why = sk.supported(cls.adapter)
        assert ok, why
        cls.scene = sk.KernelScene(cls.adapter, cls.car)

    def chains(self, scene=None, adapter=None, car=None, **more):
        return DeltaChains(adapter or self.adapter, car or self.car, **dict(dict(events=EVENTS, count=COUNT), **more), scene=scene)

    def test_the_scene_has_chain_surfaces_and_the_kernels_walk_them(self):
        a, car = self.adapter, self.car
        self.assertEqual({s.shape_id for s, c in zip(a.specs, chain_surfaces(a, car).tolist()) if c}, {"mirror", "steel"})
        self.assertFalse(self.chains().on_kernels)                      # no kernel scene: Mitsuba walks
        chains = self.chains(self.scene)
        self.assertTrue(chains.on_kernels)
        self.assertTrue(DirectSource(car, scene=self.scene).on_kernels(a))
        self.assertFalse(DirectSource(car).on_kernels(a))
        chains.scene = None                                             # the scene is an attribute: it can be taken away and given again
        self.assertFalse(chains.on_kernels)

    def test_the_materials_answer_light_as_they_answer_the_camera(self):
        """The recorded pass draws the events of a chain from the scene's plugins in importance mode. None of the materials that the kernels know reads the
        mode, so that the kernels' one way of drawing is the right one for the light's travel: the plugin gives the same direction, density and weight."""
        a = self.adapter
        gen = torch.Generator(device="cuda").manual_seed(3)
        n = 1 << 16
        r = torch.rand((n, 8), device="cuda", generator=gen)
        o = torch.stack((6 * r[:, 0] - 3, 6 * r[:, 1] - 3, 3.5 * r[:, 2] - .25), 1)
        target = torch.stack((3 * r[:, 3] - 1.5, 3 * r[:, 4] - 1.5, 1.5 * r[:, 5]), 1)
        d = torch.nn.functional.normalize(target - o, dim=1)
        vec = lambda t, kind: kind(*(mi.Float(t[:, k].contiguous()) for k in range(3)))
        si = a.scene.ray_intersect(mi.Ray3f(vec(o, mi.Point3f), vec(d, mi.Vector3f)))
        on = si.is_valid()
        u1, u2 = mi.Float(r[:, 6].contiguous()), mi.Point2f(mi.Float(r[:, 7].contiguous()), mi.Float(torch.rand(n, device="cuda", generator=gen)))
        flag = lambda mask: dr.select(mask, mi.Float(1), mi.Float(0)).torch() > 0
        index, met = mi.Int32(a.shape_index(si)).torch().long(), flag(on)
        for i, spec in enumerate(a.specs):                              # every material of the scene is asked: diffuse, rough plastic, rough conductors, two sides
            self.assertGreater(int(((index == i) & met).sum()), 500, spec.shape_id)
        plain, light = (a.bind(si, on).sample(si.wi, u1, u2, on, importance=mode) for mode in (False, True))
        ok = flag(plain[3])
        self.assertGreater(int(ok.sum()), n // 4)
        self.assertTrue(torch.equal(ok, flag(light[3])))
        numbers = lambda x: x.torch()[:, None] if isinstance(x, mi.Float) else torch.stack([x[k].torch() for k in range(3)], -1)
        for x, y in zip(plain[:3], light[:3]):                          # direction, density, weight
            self.assertTrue(torch.equal(numbers(x)[ok], numbers(y)[ok]))

    def test_the_chains_carry_the_flux_that_mitsuba_s_carry(self):
        seeds, received = range(12), received_flux(self.adapter, self.car, self.scene)
        old, new = traced(self.chains(), seeds, received), traced(self.chains(self.scene), seeds, received)
        d = chains_apart(old, new)
        self.assertGreater(errors(old, new, "two")[1], .01 * errors(old, new, "one")[1])        # (there are chains of two events to compare: 1.0 % of the flux)
        # Standard errors of 12 seeds each way. Measured: arrivals -0.2 (37,888 against 37,884), all flux -0.4, one event -0.7, two events +1.5, more +2.0.
        # Over 192 seeds: one event -0.7 (ratio 0.9998), two 0.0 (0.9999), three +0.4 (1.013); numbers of arrivals -1.5, -2.0, +1.1.
        for key in ("total", "one", "two", "more"):
            self.assertLess(abs(d[key]), 3.5, (key, d))
        # The means of 12 against those of 12, below what six of Mitsuba's differ from its other six by: flux per patch 0.019 (0.027), the maps 0.021 (0.032).
        # One trace against Mitsuba's of that seed, beside Mitsuba's next: flux per patch 0.061 (0.065), the maps 0.072 (0.077).
        for key in ("per", "maps"):
            self.assertLess(d[key], d[key + " noise"], (key, d))
            self.assertLess(d[key + ", a draw"], 1.25 * d[key + ", a draw's noise"], (key, d))
        self.assertLess(d["per noise"], .05, d)                         # (.. which is small enough to tell)
        # Each walk with its own pilot: other numbers of start points a patch, the same flux. Measured: -0.7, -0.9, +0.8, +1.5; 0.020 (0.027), 0.022 (0.031).
        # (The number of arrivals then follows the pilot's noise: +1.7 here, +0.3 over 128 seeds.)
        old, new = traced(self.chains(), seeds), traced(self.chains(self.scene), seeds)
        d = chains_apart(old, new)
        for key in ("total", "one", "two", "more"):
            self.assertLess(abs(d[key]), 3.5, (key, d))
        for key in ("per", "maps"):
            self.assertLess(d[key], d[key + " noise"], (key, d))

    def test_the_pilot_sees_the_light_that_the_source_state_holds(self):
        a, car = self.adapter, self.car
        old, new = self.chains(), self.chains(self.scene)
        seeds = range(24)
        rows = [[dict(light=c._pilot(seed).double() * c.areas) for seed in seeds] for c in (old, new)]      # flux that a chain patch receives
        for row in rows[0] + rows[1]:
            row["total"] = float(row["light"].sum())
        z, former, kernels = errors(*rows, "total")
        self.assertLess(abs(z), 3.5, (z, former, kernels))              # +0.8 (21.78 against 21.86; over 256 seeds 21.837 +- 0.026 against 21.761 +- 0.021)
        gap, noise = apart(*rows, "light")
        self.assertLess(gap, noise, (gap, noise))                       # 0.030 (0.064)
        # the same flux, asked by the source state at many more points of every patch
        split = StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"))
        want = mean_of(source_states(DirectSource(car, scene=self.scene), a, split, range(8)), "received")[new.patches]
        for name, r in zip(("Mitsuba", "kernels"), rows):
            self.assertLess(l2(mean_of(r, "light"), want), noise, name)                                 # 0.029, 0.022

    def test_the_source_state_is_the_one_that_mitsuba_s_light_gives(self):
        a, car = self.adapter, self.car
        seeds, unread = range(32), torch.nonzero(chain_surfaces(a, car).to(car.device)[car.patch_surface])[:, 0]
        for flat in (torch.ones(car.NP, dtype=torch.bool, device="cuda"), ~torch.isin(car.patch_surface, torch.tensor([car.index["back"], car.index["block"]], device="cuda"))):
            split = StateSplit(car, flat)                               # all patches flat; then two surfaces that keep the direction, with 16 rays a point
            old, new = (source_states(source, a, split, seeds, unread) for source in (DirectSource(car), DirectSource(car, scene=self.scene)))
            d = source_apart(old, new)
            # The flux of all patches: -0.1 and -0.2 standard errors of 32 seeds (183.76 against 183.76). Of the parts, the means of 32 seeds beside what 16 of
            # Mitsuba's differ from its other 16 by: flux per patch 0.0025 (0.0039), nodes of the flat patches 0.019 (0.030), flux by patch and bin 0.029 (0.041);
            # with rows that keep the direction: 0.0022 (0.0034), 0.018 (0.028), 0.026 (0.037), those rows 0.20 (0.22).
            # One seed against Mitsuba's of that seed beside Mitsuba's next: 0.028 (0.031), 0.23 (0.29), 0.25 (0.21); 0.026 (0.028), 0.22 (0.28), 0.23 (0.19), 0.94 (0.81):
            # Mitsuba's two seeds have one map from the numbers to the emitters' points and share its pattern, the kernels have another.
            self.assertLess(abs(d["total"]), 3.5, d)
            for key in (k for k in old[0] if k != "total"):
                self.assertLess(d[key], d[key + " noise"], (key, d))
                self.assertLess(d[key + ", a draw"], 1.25 * d[key + ", a draw's noise"], (key, d))
        # the same in every build
        again = source_states(DirectSource(car, scene=self.scene), a, split, seeds[:1], unread)[0]
        for key in ("received", "flat", "bins", "full"):
            torch.testing.assert_close(again[key], new[0][key], rtol=0, atol=2e-6 * float(new[0][key].max()))

    def test_a_walk_in_several_launches_is_the_walk_in_one(self):
        whole, parts = self.chains(self.scene).trace(seed=5), self.chains(self.scene, batch=COUNT // 4 + 1000).trace(seed=5)
        self.assertEqual(whole.arrivals, parts.arrivals)
        for key in ("patch", "bin", "events", "q", "flux"):
            self.assertTrue(torch.equal(whole.records[key], parts.records[key]), key)

    def test_an_edit_of_the_poses_is_followed(self):
        a, car = made()
        scene = sk.KernelScene(a, car, loose=sorted(MOVES))
        seeds, many, split = range(8), range(32), StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"))
        kernels, former = self.chains(scene, a, car), self.chains(None, a, car)
        lights = DirectSource(car, scene=scene), DirectSource(car)
        before, light_before = traced(kernels, seeds, received_flux(a, car, scene)), source_states(lights[0], a, split, many)
        at_first, standing = start_points(former)
        self.assertGreater(standing, .999)                              # 1.0
        a.place(car, MOVES)
        now, standing = start_points(former)                            # the start points went with their surface: a probe from each still meets it in Mitsuba's scene
        self.assertGreater(standing, .999)                              # 1.0
        moved = ((now - at_first).norm(dim=1) > .05).float().mean()
        self.assertTrue(.2 < float(moved) < .8, float(moved))           # (those of the mirror moved, those of the steel did not: 0.56)
        received = received_flux(a, car, scene)
        new, old = traced(kernels, seeds, received), traced(former, seeds, received)
        d = chains_apart(old, new)
        for key in ("total", "one", "two"):                 # +0.7 (41,170 against 41,190), 0.0, -0.3, +1.5 standard errors of 8 seeds
            self.assertLess(abs(d[key]), 3.5, (key, d))
        for key in ("per", "maps"):                                     # 0.025 (0.034), 0.030 (0.037)
            self.assertLess(d[key], d[key + " noise"], (key, d))
        self.assertGreater(apart(before, new, "per")[0], 5 * d["per noise"])       # (the edit changed what the chains carry: 0.54)
        light_new, light_old = (source_states(source, a, split, many) for source in lights)
        d = source_apart(light_old, light_new)
        self.assertLess(abs(d["total"]), 3.5, d)                        # +0.5 (182.66 against 182.69)
        for key in ("received", "flat", "bins"):                        # 0.0026 (0.0038), 0.019 (0.031), 0.029 (0.042)
            self.assertLess(d[key], d[key + " noise"], (key, d))
        self.assertGreater(apart(light_before, light_new, "received")[0], 5 * d["received noise"])       # 0.099

    def test_start_points_on_surfaces_without_pieces_come_from_the_carrier(self):
        """A chain surface that is a rectangle has no pieces of triangles to start from: its start points are the carrier's, handed to the walk lane by lane. With
        a mesh among the chain surfaces they come from the carrier's charts in torch, with rectangles alone from the points of a recorded kernel."""
        sheet = dict(type="rectangle", to_world=T.translate([-2, 0, 1.5]) @ T.rotate([0, 1, 0], 90) @ T.scale([1.5, 2, 1]), bsdf=GOLD)
        dull = lambda m: dict(type="cube", to_world=m, bsdf=dict(type="diffuse", reflectance=rgb(.6, .6, .6)))
        for parts in (dict(side=sheet), dict(side=sheet, mirror=dull(T.translate([1.2, .4, .9]) @ T.scale([.05, .8, .8])), steel=dull(T.translate([-.6, -.9, .4]) @ T.scale([.5, .4, .3])))):
            a, car = made(**parts)
            scene = sk.KernelScene(a, car)
            kernels, former = self.chains(scene, a, car), self.chains(None, a, car)
            self.assertTrue(kernels.on_kernels)
            self.assertIsNone(kernels._pieces())
            self.assertEqual(kernels.points is None, "steel" in {s.shape_id for s, c in zip(a.specs, kernels.surfaces.tolist()) if c})
            seeds, received = range(8), received_flux(a, car, scene)
            old, new = traced(former, seeds, received), traced(kernels, seeds, received)
            d = chains_apart(old, new)
            for key in ("total", "one"):                    # -1.0, -1.5, -1.1; with the sheet alone -0.4, -1.2, -1.2
                self.assertLess(abs(d[key]), 3.5, (key, d))
            for key in ("per", "maps"):                                 # 0.023 (0.039), 0.027 (0.042); 0.023 (0.032), 0.029 (0.037)
                self.assertLess(d[key], d[key + " noise"], (key, d))
            rows = [[dict(light=c._pilot(seed).double() * c.areas) for seed in seeds] for c in (former, kernels)]
            gap, noise = apart(*rows, "light")
            self.assertLess(gap, noise, (gap, noise))                   # 0.072 (0.113); 0.090 (0.131)
            several = self.chains(scene, a, car, batch=COUNT // 3).trace(seed=2)
            whole = kernels.trace(seed=2)
            for key in ("patch", "bin", "events", "q", "flux"):
                self.assertTrue(torch.equal(whole.records[key], several.records[key]), key)

    def test_a_kernel_scene_serves_the_scene_it_was_made_of(self):
        a, car = made()
        with self.assertRaises(ValueError):
            DeltaChains(a, car, scene=self.scene)
        with self.assertRaises(ValueError):
            DirectSource(car, scene=self.scene)
        split = StateSplit(self.car, torch.ones(self.car.NP, dtype=torch.bool, device="cuda"))
        with self.assertRaises(ValueError):
            DirectSource(self.car, scene=self.scene).add(a, SplitField(split, 7, 7))
        # spots replace the emitters of the Mitsuba scene, which are the ones the kernels know: with spots the former way is taken
        scene = sk.KernelScene(a, car)
        chains, source = DeltaChains(a, car, scene=scene), DirectSource(car, scene=scene)
        a.spots = (dict(pos=(.2, .1, 1.7), rgb=(5., 4., 2.), axis=(0., 0., -1.), cos_cutoff=math.cos(math.radians(35))),)
        self.assertFalse(chains.on_kernels)
        self.assertFalse(source.on_kernels(a))


if __name__ == "__main__":
    unittest.main()
