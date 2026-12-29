"""Light tracing with packets of equal light (coflo.physical.tracing.trace_light, population=): the same expected light on every surface at every order as without,
with less noise where emitters are of unequal strength, and with a number of packets that follows the light once the wanted orders begin."""
import types
import unittest

import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import drjit as dr
    import mitsuba as mi

    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical import tracing
    from coflo.physical.emission import Packets
    from coflo.physical.interop import bool_torch, index_torch, release_device_memory, to_dr3, to_torch3, to_torch_rgb
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.training.targets import probe_states

DEPTH = 8


def scene():
    """Boxes on a floor under a bright environment that mostly misses them, and a weak small lamp between the boxes: few packets carry most of the light."""
    T = mi.ScalarTransform4f
    paint = lambda *c: dict(type="diffuse", reflectance=dict(type="rgb", value=list(c)))
    box = lambda x, z: dict(type="cube", to_world=T.translate([x, .5, z]) @ T.scale([.2, .5, .5]), bsdf=paint(.7, .6, .5))
    return mi.load_dict(dict(
        type="scene",
        sky=dict(type="constant", radiance=dict(type="rgb", value=1.)),
        far=dict(type="rectangle", to_world=T.translate([0, -.02, 0]) @ T.rotate([1, 0, 0], -90) @ T.scale(8), bsdf=paint(.1, .1, .1)),
        floor=dict(type="rectangle", to_world=T.rotate([1, 0, 0], -90) @ T.scale([1, 1, 1]), bsdf=paint(.5, .5, .5)),
        left=box(-.6, 0), right=box(.6, 0),
        lamp=dict(type="rectangle", to_world=T.translate([0, .9, 0]) @ T.rotate([1, 0, 0], 90) @ T.scale(.05), emitter=dict(type="area", radiance=dict(type="rgb", value=[20, 5, 5]))),
        sensor=dict(type="perspective", fov=40, to_world=T.look_at([0, 2, 6], [0, .5, 0], [0, 1, 0]), film=dict(type="hdrfilm", width=8, height=8))))


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba required")
class TestEvenPackets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = MeshSceneAdapter(scene(), .5)

    def tearDown(self):
        release_device_memory()

    def light(self, seed, packets=1 << 18, **more):
        """Light that leaves every surface after every order, and the packets of every order."""
        flux, number = torch.zeros(DEPTH + 1, len(self.a.specs), 3, dtype=torch.float64, device="cuda"), [0] * (DEPTH + 1)

        def on(order, dep):
            flux[order].index_add_(0, index_torch(dep.surface), to_torch_rgb(dep.packets.flux).double())
            number[order] = len(index_torch(dep.surface))
        tracing.trace_light(self.a, packets, DEPTH, seed, None, on, **more)
        return flux, number

    def test_the_same_light(self):
        """Surface by surface and order by order, against runs of far more packets: few strong packets carry the light there, and a short run misses them unnoticed."""
        runs = [torch.stack([self.light(seed + 100 * k, **more)[0] for seed in range(16)]) for k, more in enumerate((dict(packets=1 << 23), dict(population=1 << 18)))]
        (x, y), (dx, dy) = (r.mean(0)[1:] for r in runs), (r.std(0)[1:] / len(r) ** .5 for r in runs)
        error = (dx ** 2 + dy ** 2).sqrt()
        told = (error < .03 * y) & (y > 0)
        z = ((x - y) / error)[told]
        print("differences in standard errors: rms %.2f, largest %.2f of %d; light of the orders %s" % (float(z.square().mean().sqrt()), float(z.abs().max()), len(z),
              " ".join("%.4f" % float(v) for v in x.sum((1, 2)) / y.sum((1, 2)))))
        self.assertGreater(len(z), 30)
        self.assertLess(float(z.square().mean().sqrt()), 1.5)
        self.assertLess(float(z.abs().max()), 5)

    def test_the_number_of_packets_follows_the_light(self):
        flux, number = self.light(5, population=1 << 16, settled=3)
        self.assertTrue(all(n <= 1.01 * (1 << 16) for n in number))
        kept = [n / float(f.sum(0).mean()) for f, n in zip(flux[3:], number[3:]) if n > 2000]
        self.assertGreater(len(kept), 1)
        for v in kept:                                              # albedos of .5 to .7: the light of a packet changes by the albedo of its last surface alone
            self.assertLess(abs(v / kept[0] - 1), .35)

    def test_the_light_of_a_packet_is_kept_on_average(self):
        n = 5000
        flux = torch.rand(n, 3, device="cuda") ** 8
        o, d = torch.zeros(n, 3, device="cuda"), torch.zeros(n, 3, device="cuda")
        o[:, 0], o[:, 1], o[:, 2], d[:, 1] = torch.linspace(-.5, .5, n), 5., 0., -1.
        own = lambda v: dr.gather(type(v), v, dr.arange(mi.UInt32, n))             # Dr.Jit 0.4 on Windows cannot hand back an array that lies in torch's memory
        pk = Packets(*(own(v) for v in (to_dr3(o, mi.Point3f), to_dr3(d), to_dr3(flux, mi.Color3f))))
        si, index, valid = tracing.intersect(self.a, pk)
        valid &= dr.neq(dr.arange(mi.UInt32, n) % 7, 0)
        on = bool_torch(valid)
        light, got, copies = (flux.double() * on[:, None]).sum(0), torch.zeros(n, 3, dtype=torch.float64, device="cuda"), 400
        for seed in range(copies):
            s, i, new, ok = tracing.even_out(si, index, pk, valid, 1000, light, seed)
            self.assertLess(abs(dr.width(new.flux) - 1000), 2)
            at = torch.bucketize(to_torch3(new.origin)[:, 0].float().contiguous(), o[:, 0].contiguous() - 5e-5) - 1
            self.assertTrue(torch.allclose(mi.Point3f(s.p).torch(), mi.Point3f(si.p).torch()[at]))
            got.index_add_(0, at, to_torch_rgb(new.flux).double() / copies)
        self.assertEqual(float(got[~on].abs().sum()), 0)
        self.assertLess(abs(float(got.sum() / light.sum()) - 1), .01)
        strong = flux.sum(1) > flux.sum(1).quantile(.98)
        self.assertLess(float(((got - flux.double())[strong & on].norm(dim=1) / flux[strong & on].norm(dim=1)).mean()), .05)

    def test_target_states_with_and_without(self):
        """probe_states: the per-patch flux of the generator's target, whichever way the packets are chosen, and Eg beside it."""
        from coflo.transport.cell_relation import Cells
        from coflo.transport.cell_response import CellField
        car = SurfaceCarrier(self.a.specs, device="cuda")
        def run(seed, **more):
            f = probe_states(self.a, car, dict(Yg=CellField(car, Cells(car.NB)), Eg=CellField(car, Cells(car.NB))), DEPTH, 1 << 18, 4, seed, **more)
            return torch.stack([f[k].flux().double().view(car.NP, -1, 3).sum(1) for k in ("Yg", "Eg")])
        a, b = (torch.stack([run(1000 * k + 10 * s, **more) for s in range(6)]) for k, more in enumerate(({}, dict(population=1 << 18))))
        for name, i in (("Yg", 0), ("Eg", 1)):
            x, y = a[:, i].mean(0), b[:, i].mean(0)
            noise = [float(v[:, i].std(0).norm() / v[:, i].mean(0).norm()) for v in (a, b)]
            gap = float((x - y).norm() / y.norm())
            print(f"{name}: noise of a patch's flux {noise[0]:.4f} before, {noise[1]:.4f} after, difference of the means {gap:.4f}, light {float(x.sum() / y.sum()):.4f}")
            self.assertLess(gap, 2 * (noise[0] ** 2 + noise[1] ** 2) ** .5 / 6 ** .5)
            self.assertLess(noise[1], .6 * noise[0])


if __name__ == "__main__":
    unittest.main()
