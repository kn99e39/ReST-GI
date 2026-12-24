"""Rotation form of an angular operator (coflo.transport.operator.RotationOperator) against the dense operator."""
import math
import unittest

import torch

from coflo.transport.operator import AngularCompiler, RotationOperator

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def circulant(nz, nphi, ao, ai, seed=0):
    """A dense K [3, NB ao, NB ai] that is exactly of the rotation form."""
    g = torch.Generator().manual_seed(seed)
    B = torch.rand(3, nz, nphi, ao, nz, ai, generator=g)
    K6 = torch.empty(3, nz, nphi, ao, nz, nphi, ai)
    for k in range(nphi):
        K6[:, :, :, :, :, k, :] = torch.roll(B, k, 2)
    return K6.reshape(3, nz * nphi * ao, nz * nphi * ai).to(DEV)


def lambert(wi):
    n = len(wi)
    u = torch.rand(n, 2, dtype=torch.float64, device=wi.device)
    r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    wo = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1)
    return wo, torch.ones((n, 3), dtype=torch.float64, device=wi.device), torch.ones(n, dtype=torch.bool, device=wi.device)


class RotationOperatorTest(unittest.TestCase):
    def test_an_operator_of_the_rotation_form_is_kept_and_applied_as_the_dense_one(self):
        nz, nphi, ao, ai = 2, 8, 3, 2
        K = circulant(nz, nphi, ao, ai)
        R = RotationOperator(K, nz, nphi)
        torch.testing.assert_close(R.dense(), K, rtol=1e-5, atol=1e-6)
        x = torch.rand(5, 7, nz * nphi * ai, device=DEV)
        for c in range(3):
            torch.testing.assert_close(R.apply(c, x), torch.matmul(x, K[c].T), rtol=1e-4, atol=1e-5)

    def test_a_compiled_isotropic_response_keeps_its_action_on_smooth_states(self):
        torch.manual_seed(3)
        nz, nphi = 4, 16
        K = AngularCompiler(nz, nphi, 7, 11, device=DEV).compile([lambert], 64, seed=1)
        R = RotationOperator(K, nz, nphi)
        n_in = K.shape[2]
        # incident states that are smooth over the nodes: constant per sector, any distribution over sectors
        x = torch.rand(6, nz * nphi, 1, device=DEV).expand(6, nz * nphi, n_in // (nz * nphi)).reshape(6, n_in)
        dense = torch.matmul(x, K[0].T).view(6, nz * nphi, -1).sum(-1)           # flux per outgoing sector
        fast = R.apply(0, x).view(6, nz * nphi, -1).sum(-1)
        torch.testing.assert_close(fast.sum(1), dense.sum(1), rtol=1e-4, atol=0)  # the same reflected flux
        self.assertLess(float((fast - dense).norm() / dense.norm()), .03)        # the same distribution, up to K's noise


if __name__ == "__main__":
    unittest.main()
