"""The representatives of material groups (coflo.physical.mesh_scene.MaterialGroups.representatives) answer where the group has a patch that does (worklog 179).

The defect: the probe ray of operator compilation starts 1e-3 above a patch's centre and goes down. Where a face of the same surface lies on the patch and faces it (in the Lego model: the underside of a part
that rests on the base plate, 6e-7 above it, both in one mesh), the ray meets that face from behind. It is the patch's own surface, so the former check (``_lands``) held, and a one-sided material
refuses every direction there: the group's compiled response was zero.

The scene: ``paint`` (one-sided): a plate whose larger part is covered by a sheet of the same mesh 1e-6 above it that faces down; ``both``: the same two sheets with a two-sided material; ``chalk``
(one-sided): a plain sheet; ``coal``: a sheet that reflects nothing."""
import gc
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402

SEEDS = range(8)


def sheet(corner, a, b, nx, ny):
    """Triangles of nx by ny quads from ``corner`` along a and b, front towards a x b."""
    corner, a, b = (np.array(x, np.float64) for x in (corner, a, b))
    V = [corner + a * i / nx + b * j / ny for i in range(nx + 1) for j in range(ny + 1)]
    at = lambda i, j: i * (ny + 1) + j
    F = [t for i in range(nx) for j in range(ny) for t in ((at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1)))]
    return V, F


def write(path, sheets):
    lines, base = [], 0
    for V, F in sheets:
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V]
    for V, F in sheets:
        lines += [f"f {a + base + 1} {b + base + 1} {c + base + 1}" for a, b, c in F]
        base += len(V)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")


def covered(at):
    """A plate of 4 by 4 that faces up, and over its part x < 1 a sheet 1e-6 above it that faces down."""
    x, y = at
    return [sheet((x - 2, y - 2, 0.), (4, 0, 0), (0, 4, 0), 4, 4), sheet((x - 2, y - 2, 1e-6), (0, 4, 0), (3, 0, 0), 4, 3)]


@unittest.skipUnless(torch.cuda.is_available(), "the carrier is made on the GPU")
class RepresentativesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = folder = Path(tempfile.mkdtemp())
        write(folder / "paint.obj", covered((0., 0.))); write(folder / "both.obj", covered((0., 6.)))
        write(folder / "chalk.obj", [sheet((4., -2., 0.), (4, 0, 0), (0, 4, 0), 4, 4)]); write(folder / "coal.obj", [sheet((4., 4., 0.), (4, 0, 0), (0, 4, 0), 4, 4)])
        diffuse = lambda name, v: dict(type="diffuse", id=name, reflectance=dict(type="rgb", value=v))
        shape = lambda name, bsdf: dict(type="obj", filename=str(folder / f"{name}.obj"), face_normals=True, bsdf=bsdf)
        cls.scene = mi.load_dict(dict(
            type="scene", integrator=dict(type="direct"),
            sensor=dict(type="perspective", fov=60, to_world=mi.ScalarTransform4f.look_at(origin=[3, -9, 7], target=[3, 3, 0], up=[0, 0, 1]),
                        film=dict(type="hdrfilm", width=32, height=24, rfilter=dict(type="box")), sampler=dict(type="independent")),
            paint=shape("paint", diffuse("paint", [.6, .5, .4])), both=shape("both", dict(type="twosided", id="both", material=diffuse("inner", [.3, .5, .6]))),
            chalk=shape("chalk", diffuse("chalk", [.8, .8, .8])), coal=shape("coal", diffuse("coal", [0., 0., 0.])),
            lamp=dict(type="rectangle", to_world=mi.ScalarTransform4f.translate([3., 3., 6.]) @ mi.ScalarTransform4f.rotate([1, 0, 0], 180.), emitter=dict(type="area", radiance=dict(type="rgb", value=[5., 5., 5.])))))
        cls.adapter = MeshSceneAdapter(cls.scene, 1., mesh=dict(partition="atlas"))
        cls.carrier = SurfaceCarrier(cls.adapter.specs, device="cuda")
        cls.groups = MaterialGroups(cls.adapter, cls.carrier)
        cls.group = {info["id"]: g for g, info in enumerate(cls.groups.info)}
        gen = torch.Generator(device="cuda").manual_seed(3)
        u = torch.rand((256, 2), generator=gen, dtype=torch.float64, device="cuda")
        z, phi = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
        cls.directions = torch.stack(((1 - z * z).sqrt() * torch.cos(phi), (1 - z * z).sqrt() * torch.sin(phi), z), 1)
        cls._light = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        cls.scene = cls.adapter = cls.carrier = cls.groups = None
        gc.collect()

    def light(self, point):
        """What the response that a compilation would ask at this representative gives over 256 directions."""
        patch, q, scale = point
        if patch not in self._light:
            _, weight, valid = point_response(self.adapter, self.carrier, patch, q, scale, seed=5)(self.directions)
            self._light[patch] = float(weight[valid].sum())
        return self._light[patch]

    def test_the_scene_has_the_defect(self):
        """Most of the plate's patches land on their own surface and get no light from it; on the two-sided material, on the plain sheet and on the black one none is of that kind."""
        car, groups = self.carrier, self.groups
        for name, some in (("paint", True), ("both", False), ("chalk", False)):
            patches = torch.nonzero(groups.patch_group == self.group[name])[:, 0]
            q = torch.full((len(patches), 4), .5, dtype=torch.float64, device="cuda")
            lands, answers = groups._lands(patches, q), groups._answers(patches, q)
            self.assertGreater(int(lands.sum()), 8, name)
            self.assertEqual(bool((lands & ~answers).any()), some, name)
            self.assertTrue(bool((lands & answers).any()), name)
            for p, x in zip(patches.tolist(), answers.tolist()):          # the 64 directions of the lattice say what the response itself says
                self.assertEqual(x, self.light((p, [.5] * 4, [1., 1., 1.])) > 0, (name, p))
        uncovered = car.rays(patches := torch.nonzero(groups.patch_group == self.group["paint"])[:, 0], torch.zeros_like(patches), torch.full((len(patches), 4), .5, dtype=torch.float64, device="cuda"))[0][:, 0] > 1.
        self.assertEqual(groups._answers(patches, torch.full((len(patches), 4), .5, dtype=torch.float64, device="cuda")).tolist(), uncovered.tolist())

    def test_a_representative_answers_where_the_group_has_a_patch_that_does(self):
        """Fails on the code of before worklog 179: there the first candidate that lands was taken, and on the plate most of them are covered."""
        for seed in SEEDS:
            reps = self.groups.representatives(per_group=1, seed=seed, candidates=64)
            for name in ("paint", "both", "chalk"):
                self.assertGreater(self.light(reps[self.group[name]][0]), 0, f"{name}, seed {seed}: the representative, patch {reps[self.group[name]][0][0]}, answers no light")
            self.assertNotIn(self.group["paint"], self.groups.unverified)

    def test_several_representatives_answer(self):
        for seed in SEEDS:
            reps = self.groups.representatives(per_group=3, seed=seed, candidates=64)
            for point in reps[self.group["paint"]]:
                self.assertGreater(self.light(point), 0, (seed, point[0]))

    def test_a_pick_that_answered_is_the_same_pick(self):
        """With the candidates of the default (16): every representative of the former order that answers is the representative now, to the bit; only a silent one gives way. Where all answer, or none, nothing changes."""
        gave_way = 0
        for seed in SEEDS:
            former = self.groups.representatives(per_group=1, seed=seed, answering=False)
            unverified = list(self.groups.unverified)
            now = self.groups.representatives(per_group=1, seed=seed)
            self.assertEqual(unverified, self.groups.unverified)
            self.assertEqual(sorted(former), sorted(now))
            for g in former:
                if self.light(former[g][0]) > 0 or g in self.groups.silent:
                    self.assertEqual(former[g], now[g], (seed, g))
                else:
                    gave_way += 1
                    self.assertNotEqual(former[g][0][0], now[g][0][0])
                    self.assertGreater(self.light(now[g][0]), 0)
                    self.assertEqual(self.groups.info[g]["id"], "paint")
            for name in ("both", "chalk", "coal"):
                self.assertEqual(former[self.group[name]], now[self.group[name]], (seed, name))
            self.assertEqual(self.groups.silent, [self.group["coal"]] if self.light(now[self.group["paint"]][0]) > 0 else sorted((self.group["coal"], self.group["paint"])))
        self.assertGreater(gave_way, 0)                                   # (the former order did take silent patches here)

    def test_the_order_is_the_former_one_within_each_kind(self):
        """All candidates asked for: those that answer in the order they had, then the silent ones in the order they had; the numbers drawn for the candidates are the same."""
        for seed in (0, 5):
            former = self.groups.representatives(per_group=64, seed=seed, candidates=64, answering=False)
            now = self.groups.representatives(per_group=64, seed=seed, candidates=64)
            for g in former:
                order = [p for p in former[g] if self.light(p) > 0] + [p for p in former[g] if not self.light(p) > 0]
                if self.groups.info[g]["id"] == "paint":
                    self.assertNotEqual(former[g], now[g])
                    lands = self.groups._lands(torch.tensor([p[0] for p in former[g]], device="cuda"), torch.full((len(former[g]), 4), .5, dtype=torch.float64, device="cuda"))
                    self.assertTrue(bool(lands.all()))                    # (so "silent" is "lands and is silent" here)
                self.assertEqual(order, now[g], (seed, g))


if __name__ == "__main__":
    unittest.main()
