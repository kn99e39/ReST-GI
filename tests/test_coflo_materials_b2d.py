"""Focused tests for the family compilers and the torch ER closure (WL139 Phase B2d)."""

import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import mitsuba as mi
    from coflo.materials import closure as CL
    from coflo.materials import compiler as CM
    from coflo.materials.er import ERClosure
    from coflo.materials.families import FAMILIES
    from coflo.physical.interop import to_dr3, to_torch_rgb


def _dirs(n, g):
    v = torch.randn(n, 3, generator=g, dtype=torch.float64)
    v[:, 2] = v[:, 2].abs()
    return v / v.norm(dim=1, keepdim=True)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestClosureAndCompiler(unittest.TestCase):
    def test_torch_closure_matches_runtime_on_compiled_states(self):
        g = torch.Generator().manual_seed(0)
        z = torch.randn(16, CL.N_RAW, generator=g) * 2
        idx = torch.randint(0, 16, (8192,), generator=g)
        wi, wo = _dirs(8192, g).float(), _dirs(8192, g).float()
        for arm in CL.ARMS:
            p = CL.decode(arm, z)
            want = CL.evaluate(arm, CL.gather(p, idx), wi, wo).cuda()
            clo = ERClosure(arm, CL.compiled_state(p), mi.UInt32(idx.numpy().astype(np.uint32)))
            got = to_torch_rgb(clo.eval(to_dr3(wi.cuda()), to_dr3(wo.cuda()))).float()
            self.assertLess(float((got - want).abs().max() / want.abs().max()), 1e-4, arm)   # float32 kernels
            self.assertLessEqual(float(p["lam"].sum(-1).max()), 1 + 1e-6)          # passivity certificate

    def test_reference_weights_integrate_the_response(self):
        fam = FAMILIES["diffuse"]
        d = np.array([[.2, .5, .8], [.9, .1, .4]])
        T = CM.reference_set(fam, d, 16, 256, 3)
        lanes, owner = CM.select(T, torch.arange(2, device="cuda"))
        a = (lanes["f"] * lanes["w"][:, None]).view(2, 16, 256, 3).sum(2).mean(1).cpu().numpy()
        np.testing.assert_allclose(a, d, rtol=2e-2)
        fam = FAMILIES["rough_conductor"]
        d = np.array([[.3, .9, .6, .3]])
        T = CM.reference_set(fam, d, 16, 256, 4)
        a = (T["f"] * T["w"][:, None]).view(16, 256, 3).sum(1).cpu().numpy()
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue((a <= np.array([.9, .6, .3]) * 1.02).all())               # no Fresnel: albedo <= reflectance

    def test_compiler_training_reduces_the_metric(self):
        fam = FAMILIES["diffuse"]
        rng = np.random.default_rng(0)
        d = fam.sample(32, rng)
        T = CM.reference_set(fam, d, 8, 32, 5)
        torch.manual_seed(0)
        comp = CM.Compiler(fam, width=32, depth=2).cuda()
        before = float(np.mean(CM.evaluate(comp, fam, d, T)["metric"]))
        CM.train(comp, fam, d, T, steps=200, seed=1, batch=16, groups=8, warmup=20, val_every=100)
        after = float(np.mean(CM.evaluate(comp, fam, d, T)["metric"]))
        self.assertLess(after, .5 * before)


if __name__ == "__main__":
    unittest.main()
