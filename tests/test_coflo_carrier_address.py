"""The carrier's address inside a Dr.Jit kernel (coflo.physical.carrier_address): the same map as
SurfaceCarrier.address on rectangles, boxes and spheres, and no answer on mesh surfaces."""
import math
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.physical.carrier_address import CarrierAddress, carrier_address


def rigid(angle, t, scale=1.0):
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    return ((c, -s, 0, t[0]), (s, c, 0, t[1]), (0, 0, scale, t[2]), (0, 0, 0, 1))


def sheet(n=6, size=1.0):
    xs, ys = np.meshgrid(np.linspace(0, size, n + 1), np.linspace(0, size, n + 1), indexing="ij")
    V = np.stack((xs, ys, .1 * np.sin(3 * xs)), -1).reshape(-1, 3)
    idx = lambda i, j: i * (n + 1) + j
    F = [f for i in range(n) for j in range(n) for f in ((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))]
    return MeshData(V, np.array(F))


class KernelAddress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.car = SurfaceCarrier([SurfaceSpec("floor", "rect", rigid(0, (0, 0, 0), 2.0), .5),
                                  SurfaceSpec("panel", "rect", rigid(1.1, (-.5, -1, 1), .5), .25, None, True),
                                  SurfaceSpec("box", "box", rigid(.2, (1.2, -1.2, .3), .3), .2),
                                  SurfaceSpec("ball", "sphere", rigid(.7, (.4, .9, .8), .35), .2),
                                  SurfaceSpec("wave", "mesh", rigid(-.4, (-1.5, .2, .6), 1.2), .25, sheet(), partition="grid")],
                                 device=device)

    def points(self, n=40000, seed=3, margin=.02):
        """Rays of the carrier away from the edges of their patches and direction bins: (surface, p, w, carrier address)."""
        car, g = self.car, torch.Generator().manual_seed(seed)
        patch = torch.randint(car.NP, (n,), generator=g).to(car.patch_face.device)
        bins = torch.randint(car.NB, (n,), generator=g).to(patch.device)
        q = (margin + (1 - 2 * margin) * torch.rand((n, 4), generator=g, dtype=torch.float64)).to(patch.device)
        p, _, w = car.rays(patch, bins, q)
        p, w = p.float().double(), w.float().double()               # what a kernel gets: single precision
        surface = car.patch_surface[patch]
        return surface, p, w, car.address(surface, p, w)

    def kernel(self, address, surface, p, w):
        vec = lambda x: mi.Vector3f(*[mi.Float(x[:, c].float().contiguous()) for c in range(3)])
        known, patch, bins, q = address(mi.UInt32(mi.Int32(surface.int().contiguous())), vec(p), vec(w), dr.full(mi.Bool, True, len(p)))
        long = lambda x: x.torch().long().to(p.device)
        return known.torch().bool().to(p.device), long(patch), long(bins), torch.stack([x.torch().double() for x in q], -1).to(p.device)

    def agreement(self, address, limit):
        surface, p, w, (patch, bins, q, _) = self.points()
        known, kp, kb, kq = self.kernel(address, surface, p, w)
        mesh = surface == 4
        self.assertTrue(bool((known == ~mesh).all()))               # the mesh surface is left to the carrier
        self.assertGreater(int(known.sum()), 10000)
        for i in range(4):                                          # every analytic surface is among the points
            self.assertGreater(int((surface == i).sum()), 100)
        self.assertTrue(torch.equal(kp[known], patch[known]))
        self.assertTrue(torch.equal(kb[known], bins[known]))
        self.assertLess(float((kq[known] - q[known]).abs().max()), limit)

    def test_single_precision_gives_the_carriers_cells_and_coordinates_of_the_points_precision(self):
        self.agreement(carrier_address(self.car), 5e-5)

    def test_double_arithmetic_gives_the_carriers_address_to_rounding(self):
        self.agreement(carrier_address(self.car, True), 1e-10)

    def test_one_kernel_address_a_carrier_and_precision(self):
        self.assertIs(carrier_address(self.car), carrier_address(self.car))
        self.assertIsNot(carrier_address(self.car), carrier_address(self.car, True))

    def test_a_new_pose_is_followed(self):
        address = CarrierAddress(self.car)
        self.agreement(address, 5e-5)
        try:
            self.car.set_pose("box", rigid(.9, (1.0, -1.0, .5), .3))
            self.car.set_pose("ball", rigid(.1, (.5, .8, .9), .35))
            self.agreement(address, 5e-5)
        finally:
            self.car.set_pose("box", rigid(.2, (1.2, -1.2, .3), .3))
            self.car.set_pose("ball", rigid(.7, (.4, .9, .8), .35))


if __name__ == "__main__":
    unittest.main()
