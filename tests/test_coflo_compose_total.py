"""The single-state compositions (coflo.transport.compose): coflo_total, R = S (E1 + C G), equals the sum of the parts
that coflo_response returns one by one, whatever state the generator starts from; explicit_total equals the sum of the
explicit orders."""
import math
import unittest
from types import SimpleNamespace

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.compose import coflo_response, coflo_total, explicit_orders, explicit_total
from coflo.transport.field import FunctionalField
from coflo.transport.link_coupling import scene_coupling
from coflo.transport.material_readout import MaterialReadout
from coflo.transport.operator import AngularCompiler, DiffuseResponse, SpatialWeights, apply_response, rotation_operators
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator
from coflo.transport.split_states import SplitResponse
from coflo.training.global_training import global_incident


def pose(scale, shift, turn=np.eye(3)):
    m = np.eye(4)
    m[:3, :3] = turn * scale
    m[:3, 3] = shift
    return m


FLIP = np.diag([1., -1., -1.])


@unittest.skipUnless(torch.cuda.is_available(), "the link kernels run on the GPU")
class SingleStateComposition(unittest.TestCase):
    def test_the_single_state_equals_the_sum_of_the_parts(self):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("cube", "box", pose(.3, (-.2, 0., .3)), .3)], device="cuda")
        adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        coupling = scene_coupling(adapter, car, ordered=True, eps=2., max_level=4, vis_level=1, r0=1, eps_r=4., max_r=1)
        group_scale = lambda patch, q: (torch.zeros_like(patch), torch.full((len(patch), 3), .7, dtype=torch.float64, device=patch.device))
        ops = rotation_operators({0: AngularCompiler(car.nz, car.nphi, 7, 11).compile([DiffuseResponse(seed=1)], 64, seed=1)}, car)
        spatial = SpatialWeights(car, 7, 5, group_scale, per_node=16, seed=2, stratified=True)
        torch.manual_seed(3)
        net = PersistentGenerator(token=32, rounds=2, K=4).to("cuda").eval()
        geometry = (LocalGeometry(car, torch.zeros((car.NP, 16), device="cuda")), coupling.rel)
        kw = dict(launches=1, packets=1 << 10, seed=5, generator=net, geometry=geometry, coupling=coupling)
        parts = {}
        coflo_response(adapter, car, ops, spatial, lambda name, field: parts.__setitem__(name, field.values.double().cpu()), **kw)
        self.assertEqual(set(parts), {"single", "learned", "explicit"})
        total, seconds = coflo_total(adapter, car, ops, spatial, **kw)
        expected = parts["single"] + parts["learned"] + parts["explicit"]
        self.assertGreater(float(parts["learned"].abs().sum()), 0.)            # the generator's part is in the sum
        got = total.values.double().cpu()
        self.assertLess(float((got - expected).abs().sum() / expected.abs().sum()), 1e-5)
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-5 * float(expected.abs().max()))
        self.assertEqual(set(seconds), {"source", "response", "coupling", "generator"})
        # a generator that starts from E1 = C S s in place of s: asked for its E after the first coupling
        late = PersistentGenerator(token=32, rounds=2, K=4).to("cuda").eval()
        late.load_state_dict(net.state_dict())
        late.start = "E1"
        asked = {}
        coflo_response(adapter, car, ops, spatial, lambda name, field: asked.__setitem__(name, field.values.double().cpu()),
                       **dict(kw, generator=late, arms={"from_s": net}))
        torch.testing.assert_close(asked["learned_from_s"], parts["learned"], rtol=0, atol=1e-6 * float(parts["learned"].abs().max()))
        E1 = coupling.apply(apply_response(coupling.source(), ops, spatial))
        learned = apply_response(coupling.apply(apply_response(global_incident(late, geometry, E1), ops, spatial)), ops, spatial)
        torch.testing.assert_close(asked["learned"], learned.values.double().cpu(), rtol=0, atol=1e-5 * float(learned.values.abs().max()))
        self.assertGreater(float((asked["learned"] - parts["learned"]).abs().sum() / parts["learned"].abs().sum()), .1)
        total, _ = coflo_total(adapter, car, ops, spatial, **dict(kw, generator=late))
        expected = asked["single"] + asked["learned"] + asked["explicit"]
        self.assertLess(float((total.values.double().cpu() - expected).abs().sum() / expected.abs().sum()), 1e-5)
        with self.assertRaises(NotImplementedError):            # it reads the direction on every patch
            coflo_total(adapter, car, ops, spatial, states=SplitResponse(car, ops, spatial), **dict(kw, generator=late))
        late.start = "E2"
        with self.assertRaises(ValueError):
            coflo_total(adapter, car, ops, spatial, **dict(kw, generator=late))

    def test_the_explicit_total_equals_the_sum_of_the_explicit_orders(self):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        car = SurfaceCarrier([spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
                              spec("cube", "box", pose(.3, (-.2, 0., .3)), .3)], device="cuda")
        adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        coupling = scene_coupling(adapter, car, ordered=True, eps=2., max_level=4, vis_level=1, r0=1, eps_r=4., max_r=1)
        group_scale = lambda patch, q: (torch.zeros_like(patch), torch.full((len(patch), 3), .7, dtype=torch.float64, device=patch.device))
        ops = rotation_operators({0: AngularCompiler(car.nz, car.nphi, 7, 11).compile([DiffuseResponse(seed=1)], 64, seed=1)}, car)
        spatial = SpatialWeights(car, 7, 5, group_scale, per_node=16, seed=2, stratified=True)
        kw = dict(launches=1, packets=1 << 10, seed=5, coupling=coupling)
        parts = {}
        coflo_response(adapter, car, ops, spatial, lambda name, field: parts.__setitem__(name, field.values.clone()), **kw)
        expected = parts["single"].double().cpu()
        start = FunctionalField(car, 5, 11, values=parts["single"].clone())
        orders = []
        for k, b in explicit_orders(adapter, car, ops, spatial, start, 2, 4, **kw):
            orders.append(k)
            expected = expected + b.values.double().cpu()
        self.assertEqual(orders, [3, 4])
        steps = []
        total, seconds = explicit_total(adapter, car, ops, spatial, orders=4, step=steps.append, **kw)
        got = total.values.double().cpu()
        self.assertLess(float((got - expected).abs().sum() / expected.abs().sum()), 1e-5)
        self.assertEqual(set(seconds), {"source", "response", "coupling"})
        self.assertEqual(steps.count("response"), 4)                 # q, b_2, b_3 and the last one; three couplings
        self.assertEqual(steps.count("coupling"), 3)
        # as a read state: the same sum without the material pattern (one group of constant scale 0.7 here)
        read = MaterialReadout(car, spatial)
        R, _ = explicit_total(adapter, car, ops, spatial, orders=4, read=read, **kw)
        self.assertEqual(R.values.shape[0], got.shape[0])           # one group a face: no extra rows
        ratio = float((R.values.double().cpu() * .7).sum() / got.sum())
        self.assertLess(abs(ratio - 1.), 2e-2)


if __name__ == "__main__":
    unittest.main()
