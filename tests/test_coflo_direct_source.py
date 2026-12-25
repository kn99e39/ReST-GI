"""The source state from points of the surfaces that receive it (coflo.transport.direct_source): against integrals over the light
source, against packets from the emitters, on dense and on split states, after an edit."""
import math
import unittest

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.physical.mesh_scene import MeshSceneAdapter
from coflo.transport.coupling import source_state
from coflo.transport.direct_source import DirectSource
from coflo.transport.field import FunctionalField
from coflo.transport.lobes import Columns
from coflo.transport.split_states import SplitField, StateSplit

DT = torch.float64
T = mi.ScalarTransform4f
RADIANCE, HALF, HEIGHT = (8., 6., 3.), .3, 1.9                                      # of the panel that faces the floor
CUBE, MOVED = (.35, -.25, .2), (-.1, -.45, .2)
SPOTS = (dict(pos=(.2, .1, 1.7), rgb=(5., 4., 2.), axis=(0., 0., -1.), cos_cutoff=math.cos(math.radians(35))),
         dict(pos=(-.5, -.3, 1.2), rgb=(1., 2., 3.), axis=(.6, 0., -.8), cos_cutoff=-1.))


def cube_pose(at):
    a = math.radians(25)
    m = np.eye(4)
    m[:3, :3] = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) * .2
    m[:3, 3] = at
    return m


def room(lamp=True, things=True, cube=CUBE):
    """A floor and a ceiling, a cube that stands on the floor and a ball, with a panel that faces the floor."""
    grey = dict(type="diffuse", reflectance=dict(type="rgb", value=[.5] * 3))
    d = dict(type="scene", floor=dict(type="rectangle", bsdf=grey),
             ceiling=dict(type="rectangle", to_world=T.translate([0, 0, 2]) @ T.rotate([1, 0, 0], 180), bsdf=grey),
             sensor=dict(type="perspective", film=dict(type="hdrfilm", width=8, height=8)))
    if things:
        d["cube"] = dict(type="cube", to_world=T(cube_pose(cube)), bsdf=grey)
        d["ball"] = dict(type="sphere", to_world=T.translate([-.4, .3, .9]) @ T.scale([.25] * 3), bsdf=grey)
    if lamp:
        d["panel"] = dict(type="rectangle", to_world=T.translate([0, 0, HEIGHT]) @ T.rotate([1, 0, 0], 180) @ T.scale([HALF, HALF, 1]),
                          bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[0.] * 3)),
                          emitter=dict(type="area", radiance=dict(type="rgb", value=list(RADIANCE))))
    adapter = MeshSceneAdapter(mi.load_dict(d), .5, sizes=dict(ball=.25))
    box = tuple(map(tuple, cube_pose(cube)))
    adapter.specs = [SurfaceSpec("cube", "box", box, .2) if s.shape_id == "cube" else s for s in adapter.specs]
    return adapter, SurfaceCarrier(adapter.specs, device="cuda")


def integral(car, patches, lights, side=48):
    """The state on these patches from sums over the light source alone: at side x side points of every patch, for every one of
    ``lights`` (point [n, 3], flux per point and solid angle factor as a function of the point's distance vector)."""
    out = FunctionalField(car, 7, 7, dtype=DT)
    g = (torch.arange(side, dtype=DT, device="cuda") + .5) / side
    n = side * side
    for p in patches.tolist():
        q = torch.full((n, 4), .5, dtype=DT, device="cuda")
        q[:, 0], q[:, 1] = g.repeat_interleave(side), g.repeat(side)
        patch = torch.full((n,), p, device="cuda")
        x = car.rays(patch, torch.zeros_like(patch), q)[0]
        t, b, normal = car.locate(car.patch_surface[patch], x)[3:]
        for at, irradiance in lights:
            v = at - x
            w = v / v.norm(dim=1, keepdim=True)
            bins, q[:, 2], q[:, 3], cos = car.direction_coords(w, t, b, normal)
            out.add(patch, bins, q, irradiance(v, w, cos) * (car.patch_area[p] / n))
    return out


def panel_points(side=20):
    """The panel as side x side small sources."""
    g = ((torch.arange(side, dtype=DT, device="cuda") + .5) / side * 2 - 1) * HALF
    radiance = torch.tensor(RADIANCE, dtype=DT, device="cuda")
    area = (2 * HALF / side) ** 2
    return [(torch.tensor([x, y, HEIGHT], dtype=DT, device="cuda"),
             lambda v, w, cos: (cos * w[:, 2] / (v ** 2).sum(1) * area)[:, None] * radiance) for x in g.tolist() for y in g.tolist()]


def cells(field, patches=None):
    """Flux per patch and direction bin [NP, NB, 3]."""
    car = field.carrier
    v = field.values.view(car.NP, car.NB, -1, 3).double().sum(2)
    return v if patches is None else v[patches]


def nodes(field, patches=None):
    """Flux per patch and spatial node [NP, 49, 3]."""
    car = field.carrier
    v = field.values.view(car.NP, car.NB, 49, 49, 3).double().sum((1, 3))
    return v if patches is None else v[patches]


off = lambda a, b: float((a - b).abs().sum() / b.abs().sum())


def same(a, b):
    """Equal up to the order in which the device adds the parts of a sum."""
    torch.testing.assert_close(a, b, rtol=0, atol=2e-6 * float(b.max()))


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class DirectSourceTest(unittest.TestCase):
    def test_a_panel_over_a_floor_is_the_integral_over_the_panel(self):
        adapter, car = room(things=False)
        source = DirectSource(car)
        s = source.add(adapter, FunctionalField(car, 7, 7))
        floor, ceiling = (torch.nonzero(car.patch_surface == car.index[k])[:, 0] for k in ("floor", "ceiling"))
        want = integral(car, floor, panel_points())
        self.assertLess(off(nodes(s, floor), nodes(want, floor)), .01)              # each point sees one point of the panel ..
        self.assertLess(off(cells(s, floor), cells(want, floor)), .03)
        self.assertEqual(float(cells(s, ceiling).abs().max()), 0.)                  # behind the panel
        for seed in range(1, 16):
            source.add(adapter, s, seed=seed)
        s.values /= 16
        self.assertLess(off(nodes(s, floor), nodes(want, floor)), 3e-3)             # .. another one with every seed
        self.assertLess(off(cells(s, floor), cells(want, floor)), .01)

    def test_spots_carry_no_noise(self):
        adapter, car = room(lamp=False, things=False)
        floor = torch.nonzero(car.patch_surface == car.index["floor"])[:, 0]
        source, sums = DirectSource(car), torch.zeros((len(floor), 49, 3), dtype=DT, device="cuda")

        def light(s):
            rgb, axis = (torch.tensor(s[k], dtype=DT, device="cuda") for k in ("rgb", "axis"))
            return (torch.tensor(s["pos"], dtype=DT, device="cuda"),
                    lambda v, w, cos: ((-w @ axis > s["cos_cutoff"]) * cos / (v ** 2).sum(1))[:, None] * rgb)
        for spots, tolerance in ((SPOTS[1:], 2e-3), (SPOTS[:1], .02), (SPOTS, .02)):          # .. the second has the raster of its cone's edge
            adapter.spots = spots
            s = source.add(adapter, FunctionalField(car, 7, 7))
            want = integral(car, floor, [light(p) for p in spots], side=144)
            self.assertLess(off(nodes(s, floor), nodes(want, floor)), tolerance)
            self.assertLess(off(cells(s, floor), cells(want, floor)), .03)
            other = source.add(adapter, FunctionalField(car, 7, 7), seed=5)
            same(other.values, s.values)                                            # there is nothing to draw
            sums = nodes(s, floor) - sums if len(spots) == 2 else sums + nodes(s, floor)
        self.assertLess(float(sums.abs().max() / nodes(s, floor).max()), 1e-6)       # both together are the sum of the two

    def test_what_blocks_is_seen_as_by_packets_from_the_emitters(self):
        for lamp in (True, False):
            adapter, car = room(lamp=lamp)
            if not lamp:
                adapter.spots = SPOTS
            s = DirectSource(car).add(adapter, FunctionalField(car, 7, 7))
            traced = source_state(adapter, car, FunctionalField(car, 7, 7), 1 << 22, 6, 3)
            a, b = (cells(f).sum(1) for f in (s, traced))
            torch.testing.assert_close(a.sum(0), b.sum(0), rtol=4e-3, atol=0)
            self.assertLess(off(a, b), .015)
            self.assertLess(off(cells(s), cells(traced)), .04)

    def test_a_split_state_holds_the_sums_of_the_dense_one(self):
        adapter, car = room()
        dense = DirectSource(car).add(adapter, FunctionalField(car, 7, 7))
        split = StateSplit(car, car.patch_surface != car.index["floor"])
        one = DirectSource(car, rays=1).add(adapter, SplitField(split, 7, 7, moments=True))
        same(one.flat.double(), nodes(dense, split.flat_patches))
        same(one.full.values, dense.values.view(car.NP, -1, 3)[split.full_patches].reshape(-1, 3))
        # the bin moments are those of the dense state: the hats reproduce linear functions
        t = torch.arange(7, dtype=DT, device="cuda") / 6
        place = torch.stack(torch.meshgrid(t, t, t, t, indexing="ij"), -1).view(-1, 4)
        basis = torch.cat((torch.ones_like(place[:, :1]), place), 1)
        want = torch.einsum("cnk,nm->cmk", dense.values.view(car.NP * car.NB, -1, 3).double(), basis).reshape(-1, 3)
        same(one.moments.double(), want)
        # more rays a point on the patches that keep the direction: the same light, with less noise in its directions
        many = lambda seed, **kw: DirectSource(car, rays=16).add(adapter, SplitField(split, 7, 7, moments=True), seed=seed, **kw)
        few = lambda seed: DirectSource(car, rays=1).add(adapter, SplitField(split, 7, 7, moments=True), seed=seed)
        spread = lambda make: float(torch.stack([make(k).full.values for k in range(6)]).std(0).sum())
        a = many(0)
        self.assertLess(off(a.full.values.view(16, -1, 49, 49, 3).double().sum((1, 3)), nodes(dense, split.full_patches)), .03)
        self.assertLess(spread(many), .5 * spread(few))
        same(many(0).values, a.values)                                              # the same in every build
        # one ray is enough on patches nobody reads by direction
        off_duty = split.full_patches[3:9]
        b = many(0, unread=off_duty)
        rows = lambda f, p: f.full.values.view(len(split.full_patches), -1, 3)[split.row[p]]
        same(rows(b, off_duty), rows(one, off_duty))
        rest = split.full_patches[9:]
        same(rows(b, rest), rows(a, rest))
        # on lobed patches the light is brought to the numbers: here one for every direction node, in another part some sums of them
        nodes_, sums = Columns.uniform(car.nz, car.nphi, 11, 7), Columns.uniform(car.nz, car.nphi, 11, 7)
        nodes_.E, sums.E = torch.eye(car.NB * 49, device="cuda"), torch.rand((car.NB * 49, 5), device="cuda")
        lobes = StateSplit(car, split.flat, [(nodes_, split.full_patches), (sums, split.full_patches[4:])])
        c = DirectSource(car, rays=16).add(adapter, SplitField(lobes, 7, 7, moments=True), unread=off_duty)
        same(c.flat, b.flat)
        same(c.moments, b.moments)
        want = b.full.values.view(-1, car.NB, 49, 49, 3).transpose(2, 3).reshape(-1, car.NB * 49, 49, 3).clone()
        want[split.row[off_duty]] = 0                                               # nobody reads them
        same(c.held[0], want)
        same(c.held[1], sums.encode(want[4:]))

    def test_an_edit_changes_only_what_it_does_to_the_light(self):
        adapter, car = room()
        source = DirectSource(car)
        state = lambda s, a, c: s.add(a, FunctionalField(c, 7, 7))
        before = state(source, adapter, car)
        m = cube_pose(MOVED)
        car.set_pose("cube", m)
        params = mi.traverse(adapter.scene)
        V = np.array(params["cube.vertex_positions"], np.float64).reshape(-1, 3) + np.array(MOVED) - np.array(CUBE)
        params["cube.vertex_positions"] = mi.Float(V.ravel())
        params.update()
        after = state(source, adapter, car)
        there, there_car = room(cube=MOVED)
        fresh = state(DirectSource(there_car), there, there_car)
        self.assertLess(off(cells(after), cells(fresh)), 2e-3)
        self.assertGreater(off(cells(before), cells(fresh)), .02)
        ball = car.patch_surface == car.index["ball"]                               # its light does not pass the cube
        same(after.values.view(car.NP, -1)[ball], before.values.view(car.NP, -1)[ball])

    def test_cells_must_divide_the_intervals_of_the_lattice(self):
        adapter, car = room()
        split = StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"))
        with self.assertRaises(ValueError):
            DirectSource(car, side=16).add(adapter, SplitField(split, 7, 7))


if __name__ == "__main__":
    unittest.main()
