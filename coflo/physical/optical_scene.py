"""Mesh scene with optical domains: a Mitsuba scene in which some closed meshes are homogeneous media or dielectrics.

MeshSceneAdapter leaves transmissive shapes out of the carrier. Here the shapes named in ``media`` and ``dielectrics``
are carrier surfaces too, with the domain responses of coflo.physical.tracing:

  media         {shape id: {sigma: number or RGB, albedo: RGB, max_collisions}}: one index-matched medium with isotropic
                scattering (a second one is refused: the package has one medium term per scene)
  dielectrics   {shape id: {ior, alpha, sigma_a: RGB, max_internal}}: any number; the shape's own BSDF is the interface

Every such mesh must be closed with outward winding. The scene itself is not changed.
"""

import numpy as np

from ..geometry.mesh import MeshData
from ..geometry.mesh_domain import MeshDomain
from ..geometry.surfaces import SurfaceSpec
from .mesh_scene import IDENTITY, MeshSceneAdapter, _array
from .tracing import MediumObjects


def balanced(V, F):
    """True when the mesh bounds a volume: every edge, after joining equal vertices, is run through as often in one
    direction as in the other. Parts that touch along an edge (four triangles on it) still bound a volume."""
    _, join = np.unique(np.asarray(V, np.float64), axis=0, return_inverse=True)
    W = join.reshape(-1)[F].astype(np.int64)
    a, b = np.concatenate([W[:, 0], W[:, 1], W[:, 2]]), np.concatenate([W[:, 1], W[:, 2], W[:, 0]])
    _, edge = np.unique(np.minimum(a, b) * (W.max() + 1) + np.maximum(a, b), return_inverse=True)
    return not np.bincount(edge.reshape(-1), np.sign(b - a)).any()


class OpticalSceneAdapter(MeshSceneAdapter):
    dielectric = None

    def __init__(self, scene, patch_size, *, media=None, dielectrics=None, mesh=None, **kw):
        super().__init__(scene, patch_size, **kw, **({} if mesh is None else dict(mesh=mesh)))
        import torch
        mi, dr = self.mi, self.dr
        media, dielectrics = media or {}, dielectrics or {}
        if len(media) > 1:
            raise NotImplementedError("One medium per scene")
        shapes = {s.id(): s for s in scene.shapes()}
        self.boundaries, carried = {}, {s.shape_id for s in self.specs}
        for name in [*media, *dielectrics]:
            if name in carried:
                raise ValueError(f"{name}: an optical domain needs a transmitting BSDF (null or dielectric)")
            params = mi.traverse(shapes[name])
            V, F = _array(params["vertex_positions"], np.float64, 3), _array(params["faces"], np.int64, 3)
            smooth = bool(shapes[name].has_vertex_normals())
            N = _array(params["vertex_normals"], np.float64, 3) if smooth else None
            volume = float((V[F[:, 0]] * np.cross(V[F[:, 1]], V[F[:, 2]])).sum())
            if not balanced(V, F) or volume <= 0:
                raise ValueError(f"{name}: an optical domain needs a closed mesh with outward winding")
            self.specs.append(SurfaceSpec(name, "mesh", IDENTITY, float((kw.get("sizes") or {}).get(name, patch_size)),
                                          MeshData(V, F, N), False, **(mesh or {})))
            self.boundaries[name] = (V, F, N)
        for name, m in media.items():
            # the walk runs in the scene itself, so that objects standing in the medium scatter inside it
            self.medium = dict(dict(max_collisions=512), **m, shape_id=name, boundary=scene, objects=MediumObjects(scene, name))
        self.dielectrics = [dict(d, shape_id=name) for name, d in dielectrics.items()]
        index = {s.shape_id: i for i, s in enumerate(self.specs)}
        table = torch.full((dr.width(self._table),), len(self.specs), dtype=torch.int32, device="cuda")
        for name, shape in shapes.items():
            table[int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(shape))[0])] = index.get(name, len(self.specs))
        self._table = mi.UInt32(mi.Int32(table))

    def domain(self, name, device="cuda"):
        """Optical domain of a dielectric object (vertices in the world: its pose is the identity at load)."""
        d = next(d for d in self.dielectrics if d["shape_id"] == name)
        return MeshDomain(name, *self.boundaries[name], ior=d["ior"], alpha=d.get("alpha", 0.),
                          sigma_a=d.get("sigma_a", (0., 0., 0.)), device=device)
