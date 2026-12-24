"""Compile of the angular operator K (coflo.transport.operator.AngularCompiler.compile): drawn directions alone for a
plain callable, drawn directions combined with the outgoing lattice for a response that can also be evaluated."""
import math
import unittest

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter
from coflo.physical.response_sampling import point_response
from coflo.transport.moments import _sample_hat
from coflo.transport.operator import AngularCompiler, DiffuseResponse, bin_directions, hat_cell_means

DEV, DT = "cuda", torch.float64
NZ, NPHI = 4, 16
T = mi.ScalarTransform4f


def exact_diffuse(a_out, sub=None):
    """The column of K of a diffuse response of unit albedo (the same for every incident node), [NB a_out^2]: the
    canonical deposit on a fine raster that is aligned with the outgoing nodes."""
    comp = AngularCompiler(NZ, NPHI, 3, a_out)
    comp.n_in = 1
    sub = sub or 40 * (a_out - 1)
    K = torch.zeros(3, comp.n_out, 1, dtype=DT, device=DEV)
    mid = (torch.arange(sub, dtype=DT, device=DEV) + .5) / sub
    zz, pp = (x.reshape(-1) for x in torch.meshgrid(mid, mid, indexing="ij"))
    n, measure = sub * sub, comp.bin_measure()
    for b in range(comp.NB):
        wo = bin_directions(NZ, NPHI, torch.full((n,), b, device=DEV), zz, pp)
        comp.deposit(K, torch.zeros(n, dtype=torch.long, device=DEV), wo,
                     torch.full((n, 3), float(measure[b]) / math.pi / n, dtype=DT, device=DEV), torch.ones(n, dtype=torch.bool, device=DEV), 1.)
    return K[0, :, 0]


def errors(K, column):
    """(rms entry error / mean entry, the part of it that is the same for every incident node)."""
    K = K[0].double()
    return (float(((K - column[:, None]) ** 2).mean().sqrt() / column.mean()),
            float(((K.mean(1) - column) ** 2).mean().sqrt() / column.mean()))


class Mirror:
    """An ideal mirror about the normal: one direction, a delta event (infinite density), no value off the event."""

    def sample(self, wi):
        n = len(wi)
        return (wi * torch.tensor([-1., -1., 1.], dtype=DT, device=DEV), torch.full((n, 3), .8, dtype=DT, device=DEV),
                torch.ones(n, dtype=torch.bool, device=DEV), torch.full((n,), math.inf, dtype=DT, device=DEV))

    def __call__(self, wi):
        return self.sample(wi)[:3]

    def evaluate(self, wi, wo):
        return torch.zeros((len(wi), 3), dtype=DT, device=DEV), torch.zeros(len(wi), dtype=DT, device=DEV)


class AngularCompile(unittest.TestCase):
    def test_hat_cell_means_integrate_the_hats(self):
        for size, cells in ((11, 20), (11, 16), (7, 5), (5, 64)):
            h = hat_cell_means(size, cells, DEV)
            torch.testing.assert_close(h.sum(0), torch.ones(cells, dtype=DT, device=DEV))        # the hats sum to one
            volume = torch.full((size,), 1 / (size - 1), dtype=DT, device=DEV)
            volume[0] = volume[-1] = .5 / (size - 1)
            torch.testing.assert_close(h.sum(1) / cells, volume)

    def test_a_plain_callable_is_compiled_from_its_drawn_directions_as_before(self):
        comp = AngularCompiler(NZ, NPHI, 3, 5)
        K = comp.compile([DiffuseResponse(5).__call__], 64, seed=3)
        response, gen = DiffuseResponse(5), torch.Generator(device=DEV).manual_seed(3)
        old = torch.zeros_like(K)                                                # the compile before the lattice technique
        for start in range(0, comp.n_in, 256):
            node = torch.arange(start, min(start + 256, comp.n_in), device=DEV).repeat_interleave(64)
            b, rest = node // 9, node % 9
            u = torch.rand((len(node), 4), generator=gen, dtype=DT, device=DEV)
            wi = bin_directions(NZ, NPHI, b, _sample_hat(3, rest // 3, u[:, 0], u[:, 1]), _sample_hat(3, rest % 3, u[:, 2], u[:, 3]))
            wo, weight, valid = response(wi)
            comp.deposit(old, node, wo, weight, valid & (wo[:, 2] > 1e-7), 1 / 64)
        torch.testing.assert_close(K, old, rtol=0, atol=1e-7)

    def test_a_diffuse_response_is_integrated_on_the_lattice_for_any_raster(self):
        for a_out, grid in ((11, None), (11, 16), (9, 20), (13, 20)):          # aligned with the nodes and not
            column = exact_diffuse(a_out)
            comp = AngularCompiler(NZ, NPHI, 3, a_out)
            K = comp.compile([DiffuseResponse(3)], 512, seed=1, grid=grid)
            error, fixed = errors(K, column)
            drawn, _ = errors(comp.compile([DiffuseResponse(3).__call__], 512, seed=1), column)
            self.assertGreater(drawn, 1.)                       # drawn directions alone: the error exceeds the entries
            self.assertLess(error, .04, (a_out, grid))
            self.assertLess(fixed, .005, (a_out, grid))         # no pattern common to all incident nodes
            torch.testing.assert_close(K.double().sum(1), torch.ones(3, comp.n_in, dtype=DT, device=DEV), atol=1e-5, rtol=0)
            self.assertGreaterEqual(float(K.min()), 0.)

    def test_a_delta_event_keeps_its_drawn_direction(self):
        comp = AngularCompiler(NZ, NPHI, 3, 5)
        K = comp.compile([Mirror()], 32, seed=2)
        plain = comp.compile([Mirror().__call__], 32, seed=2)
        torch.testing.assert_close(K, plain, rtol=0, atol=1e-6)
        torch.testing.assert_close(K.double().sum(1), torch.full((3, comp.n_in), .8, dtype=DT, device=DEV), atol=1e-5, rtol=0)

    def test_the_number_of_lattice_passes_must_be_square(self):
        with self.assertRaises(ValueError):
            AngularCompiler(NZ, NPHI, 3, 5).compile([DiffuseResponse(1)], 16, seed=1, lattice_passes=3)

    def test_a_scene_response_offers_its_density_and_value(self):
        grey = lambda v: dict(type="diffuse", reflectance=dict(type="rgb", value=[v] * 3))
        scene = mi.load_dict(dict(
            type="scene",
            floor=dict(type="rectangle", bsdf=grey(.6)),
            mirror=dict(type="rectangle", to_world=T.translate([0, 0, 2]) @ T.rotate([1, 0, 0], 180),
                        bsdf=dict(type="conductor", specular_reflectance=dict(type="rgb", value=[.8] * 3))),
            light=dict(type="rectangle", to_world=T.translate([0, 0, 1.9]) @ T.rotate([1, 0, 0], 180) @ T.scale([.2, .2, 1]),
                       bsdf=grey(0.), emitter=dict(type="area", radiance=dict(type="rgb", value=5.))),
            sensor=dict(type="perspective", to_world=T.look_at(origin=[0, -.5, 1.5], target=[0, 0, 0], up=[0, 0, 1]),
                        film=dict(type="hdrfilm", width=8, height=8, rfilter=dict(type="box")))))
        adapter = MeshSceneAdapter(scene, 1.)
        car = SurfaceCarrier(adapter.specs, device=DEV)
        groups = MaterialGroups(adapter, car)
        points = {adapter.specs[int(car.patch_surface[rr[0][0]])].shape_id: rr[0] for rr in groups.representatives(per_group=1, seed=0).values()}
        comp = AngularCompiler(car.nz, car.nphi, 3, 11)
        patch, q, scale = points["floor"]
        response = point_response(adapter, car, patch, q, [.6, .6, .6], seed=17)
        self.assertTrue(hasattr(response, "evaluate"))
        error, fixed = errors(comp.compile([response], 512, seed=1), exact_diffuse(11))   # the scale divides the albedo out
        self.assertLess(error, .04)
        self.assertLess(fixed, .005)
        patch, q, scale = points["mirror"]
        response = point_response(adapter, car, patch, q, [1., 1., 1.], seed=17)
        K, plain = comp.compile([response], 64, seed=1), comp.compile([lambda wi: response(wi)], 64, seed=1)
        self.assertLess(float((K - plain).abs().max()), 1e-5)                    # a delta response: drawn directions only
        torch.testing.assert_close(K.double().sum(1), torch.full((3, comp.n_in), .8, dtype=DT, device=DEV), atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
