"""Optical domain bounded by a closed triangle mesh, with the interface of coflo.geometry.convex.Domain.

coflo.transport.dielectric.propagate_atoms and coflo.transport.domain.DielectricOperator ask a domain three things:
where a ray from outside enters, where a ray travelling inside meets the boundary next, and the outward normal there.
Domain answers them in closed form for convex sets of planes and balls. MeshDomain answers them for any closed mesh:
the triangle is found by a ray query (Mitsuba, float32) and the hit is computed on it in float64. The mesh need not be
convex: a ray that leaves and meets the same object again is an exterior path, which the exterior coupling traces.

The face index is the triangle index. ``normal`` interpolates the vertex normals of the asset where it has them; the
result is turned to the geometric normal where the two would put the arriving direction on different sides
(``normal(p, f, d)``), so a transmitted ray is not taken for a reflected one at grazing angles.
"""

import math

import numpy as np
import torch

from .convex import dot, normalize

DT = torch.float64


def isolated_scene(vertices, faces, normals=None):
    """A Mitsuba scene holding one mesh and nothing else (for ray queries against the boundary of a domain)."""
    import mitsuba as mi
    V, F = np.asarray(vertices, np.float32), np.asarray(faces, np.uint32)
    mesh = mi.Mesh("boundary", len(V), len(F), has_vertex_normals=normals is not None)
    params = mi.traverse(mesh)
    params["vertex_positions"], params["faces"] = mi.Float(V.ravel()), mi.UInt32(F.ravel())
    params.update()
    if normals is not None:
        params["vertex_normals"] = mi.Float(np.asarray(normals, np.float32).ravel())
        params.update()
    return mi.load_dict({"type": "scene", "boundary": mesh})


class MeshDomain:
    """Closed mesh (object-local vertices [V, 3], faces [F, 3] wound outward, optional vertex normals [V, 3])."""

    triangles = True                                    # face indices are triangle indices of the mesh

    def __init__(self, name, vertices, faces, normals=None, ior=1.5, sigma_a=(0.0, 0.0, 0.0), alpha=0.0, *, device=None):
        self.name, self.ior, self.alpha = name, float(ior), float(alpha)
        self.sigma_a = torch.as_tensor(sigma_a, dtype=DT, device=device)
        self.scene = isolated_scene(vertices, faces, normals)
        V = torch.as_tensor(np.asarray(vertices, np.float64), device=device)
        F = torch.as_tensor(np.asarray(faces, np.int64), device=device)
        self.a, self.e1, self.e2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        cross = torch.linalg.cross(self.e1, self.e2)
        if float((self.a * cross).sum()) <= 0:
            raise ValueError("MeshDomain needs a closed mesh with outward winding")
        self.ng = normalize(cross)
        self.corner = None if normals is None else torch.as_tensor(np.asarray(normals, np.float64), device=device)[F]
        self.eps = 1e-5 * float((V.max(0).values - V.min(0).values).max())
        self.faces = None

    def _query(self, o, d):
        """(hit mask, triangle, t) of rays from o; t is computed on the triangle's plane in float64."""
        import mitsuba as mi
        from ..physical.interop import index_torch, to_dr3
        si = self.scene.ray_intersect(mi.Ray3f(to_dr3(o, mi.Point3f), to_dr3(d)))
        hit = si.is_valid().torch().bool()
        f = torch.where(hit, index_torch(si.prim_index), torch.zeros_like(hit, dtype=torch.long))
        den = dot(d, self.ng[f])
        t = dot(self.a[f] - o, self.ng[f]) / torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
        coarse = si.t.torch().to(DT)                    # a grazing hit keeps the distance of the query
        t = torch.where((den.abs() > 1e-6) & ((t - coarse).abs() < 1e2 * self.eps), t, coarse)
        return hit, f, t, den

    def enter(self, o, d):
        """First entry of rays from outside: (hit mask, t, face)."""
        hit, f, t, den = self._query(o, d)
        return hit & (den < 0), torch.where(hit, t, torch.full_like(t, math.inf)), f

    def leave(self, o, d):
        """Next boundary of rays travelling inside from a boundary point: (t, face); t is inf where none is met from
        inside (counted as lost by propagate_atoms)."""
        hit, f, t, den = self._query(o + self.eps * d, d)
        return torch.where(hit & (den > 0), t + self.eps, torch.full_like(t, math.inf)), f

    def normal(self, p, f, d=None):
        ng = self.ng[f]
        if self.corner is None:
            return ng
        x, e1, e2 = p - self.a[f], self.e1[f], self.e2[f]
        d11, d12, d22, x1, x2 = dot(e1, e1), dot(e1, e2), dot(e2, e2), dot(x, e1), dot(x, e2)
        det = (d11 * d22 - d12 * d12).clamp_min(1e-300)
        u, v = ((d22 * x1 - d12 * x2) / det).clamp(0, 1), ((d11 * x2 - d12 * x1) / det).clamp(0, 1)
        c = self.corner[f]
        n = normalize(c[:, 0] * (1 - u - v)[:, None] + c[:, 1] * u[:, None] + c[:, 2] * v[:, None])
        if d is not None:
            n = torch.where((dot(d, n) * dot(d, ng) <= 0)[:, None], ng, n)
        return n
