"""Evaluate the current WL126D CSR consumer's support using the original basis."""

import torch

from functional import contract_sender


class DemandPlan:
    """One plan for one immutable, geometry-specific coupling matrix."""

    def __init__(self, coupling, bins):
        q = coupling.Qh
        source, columns = torch.unique(q.col_indices(), sorted=True, return_inverse=True)
        patch, local = source // (bins * 441), source % (bins * 441)
        spatial = patch * 9 + (local % 441) // 49
        angular = (local // 441) * 49 + local % 49
        self.spatial, self.spatial_read = torch.unique(spatial, sorted=True, return_inverse=True)
        self.angular, self.angular_read = torch.unique(angular, sorted=True, return_inverse=True)
        self.source = source
        self.q = torch.sparse_csr_tensor(q.crow_indices(), columns, q.values(), size=(q.shape[0], len(source)))

    def evaluate_grid(self, kernels, x):
        spatial, angular = kernels
        return contract_sender((spatial.index_select(0, self.spatial), angular.index_select(1, self.angular)), x)

    def gather(self, grid):
        return grid[:, self.spatial_read, self.angular_read, :]

    def couple(self, demanded):
        batch = demanded.shape[0]
        inputs = demanded.permute(1, 0, 2).reshape(-1, batch * 3)
        return (self.q @ inputs).reshape(-1, batch, 3).permute(1, 0, 2)

    def accounting(self, kernels):
        spatial, angular = kernels
        count_s, count_a = len(self.spatial), len(self.angular)
        work = lambda os, oa: 3 * os * spatial.shape[2] * angular.shape[0] * (spatial.shape[1] + oa)
        return {
            "full_coefficients": spatial.shape[0] * angular.shape[1],
            "evaluated_coefficients": count_s * count_a,
            "demanded_coefficients": len(self.source),
            "full_macs": work(spatial.shape[0], angular.shape[1]),
            "evaluated_macs": work(count_s, count_a),
            "plan_bytes": sum(x.nbytes for x in (self.spatial, self.spatial_read, self.angular, self.angular_read,
                                                 self.source, self.q.col_indices())),
            "restricted_angular_temporary_bytes": angular.nbytes // angular.shape[1] * count_a,
        }
