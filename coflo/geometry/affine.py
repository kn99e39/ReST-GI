"""Affine maps as matrices on the host."""

import numpy as np

_NEXT, _LAST = np.array([1, 2, 0]), np.array([2, 0, 1])


def inverse(m):
    """The inverses of affine maps m [.., 4, 4] (float64, numpy; the last row 0 0 0 1), by the cofactors of their linear parts. (numpy.linalg.inv takes 150 us for the ten matrices of a frame's edit on a
    machine of many threads; this 30.)"""
    a, out = m[..., :3, :3], np.zeros_like(m)
    cross = lambda x, y: x[..., _NEXT] * y[..., _LAST] - x[..., _LAST] * y[..., _NEXT]
    x, y, z = cross(a[..., 1, :], a[..., 2, :]), cross(a[..., 2, :], a[..., 0, :]), cross(a[..., 0, :], a[..., 1, :])
    det = (a[..., 0, :] * x).sum(-1)
    if (det == 0).any():
        raise np.linalg.LinAlgError("Singular matrix")
    out[..., :3, 0], out[..., :3, 1], out[..., :3, 2] = x / det[..., None], y / det[..., None], z / det[..., None]
    out[..., :3, 3] = -(out[..., :3, :3] * m[..., None, :3, 3]).sum(-1)
    out[..., 3, 3] = 1.
    return out
