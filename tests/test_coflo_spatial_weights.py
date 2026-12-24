"""Sampling error of the spatial weights (coflo.transport.operator.SpatialWeights): independent and stratified draws."""
import types
import unittest

import torch

from coflo.transport.operator import SpatialWeights

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def node_volumes(size):
    """Integrals of the hat functions of a lattice with size nodes on [0, 1]^2, [size^2]."""
    v = torch.full((size,), 1 / (size - 1), dtype=torch.float64)
    v[0] = v[-1] = .5 / (size - 1)
    return (v[:, None] * v[None, :]).reshape(-1)


def node_error(per_node, stratified, patches=64):
    """Relative error per outgoing node for a constant incident density: W applied to the incident node volumes
    must return the outgoing node volumes (the hats sum to one)."""
    carrier = types.SimpleNamespace(device=DEV, NP=patches)

    def group_scale(patch, q):
        return torch.zeros(len(patch), dtype=torch.long, device=DEV), torch.ones(len(patch), 3, dtype=torch.float64, device=DEV)
    W = SpatialWeights(carrier, 7, 5, group_scale, per_node=per_node, seed=4, stratified=stratified).groups[0][1]
    out = torch.matmul(W.double().cpu(), node_volumes(7))                       # [P, 3, 25]
    rel = out / node_volumes(5) - 1
    return float(rel.pow(2).mean().sqrt()), float((out.sum(-1) - 1).abs().max())


class SpatialWeightsTest(unittest.TestCase):
    def test_both_samplers_keep_the_flux_of_a_patch(self):
        for stratified in (False, True):
            self.assertLess(node_error(16, stratified)[1], 1e-5)

    def test_stratified_draws_have_a_small_error_per_node(self):
        independent, _ = node_error(16, False)
        stratified, _ = node_error(16, True)
        fine, _ = node_error(64, True)
        self.assertGreater(independent, .03)        # what a read at the first hit showed as blotches
        self.assertLess(stratified, independent / 2)
        self.assertLess(fine, .01)

    def test_stratified_draws_need_a_square_count(self):
        with self.assertRaises(ValueError):
            node_error(12, True)

    def test_the_default_stratifies_where_the_count_allows(self):
        carrier = types.SimpleNamespace(device=DEV, NP=4)
        group_scale = lambda patch, q: (torch.zeros(len(patch), dtype=torch.long, device=DEV),
                                        torch.ones(len(patch), 3, dtype=torch.float64, device=DEV))
        self.assertTrue(SpatialWeights(carrier, 7, 5, group_scale, per_node=16, seed=4).stratified)
        self.assertFalse(SpatialWeights(carrier, 7, 5, group_scale, per_node=12, seed=4).stratified)
        self.assertAlmostEqual(node_error(16, None)[0], node_error(16, True)[0], places=6)    # the same points


if __name__ == "__main__":
    unittest.main()
