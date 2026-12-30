"""Object-local surface patches and directional bins for scene transport states.

A surface is addressed in its own object frame, so a rigid edit of its world transform leaves every
patch identity and patch-local coordinate unchanged: psi_{G'}(R x + t) = psi_G(x). Local frames are
object-frame tangents mapped by the current world transform, so they co-transform with the surface.

Directions use the boundary-port convention of the optical domains: an exterior hemisphere split into
``nz`` uniform bins in cos(theta) and ``nphi`` uniform bins in azimuth. Every bin has the same solid angle
2 pi / (nz nphi). The within-bin coordinates (zz, pp) are uniform in projected solid angle (cos(theta) d omega):
zz = (cos^2 - z0^2) / (z1^2 - z0^2) inside ring [z0, z1). A state that is uniform in these coordinates has
uniform radiance, so decoding never divides by cos(theta) (a solid-angle-uniform state decodes radiance as
density / cos(theta), which diverges in the horizon ring).

Triangle meshes are carrier surfaces of kind 'mesh' (coflo.geometry.mesh): the same contract, with the patch
partition and the area-uniform in-patch coordinates built from the triangles in the rest frame of the mesh.
A surface that scatters on both sides is declared ``two_sided`` (a mesh or a rectangle); it carries a second
set of patches for its back side, selected by the direction that is passed with a point.
"""

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from .affine import inverse
from .atlas import AtlasChart, AtlasOptions
from .mesh import MeshChart

DT = torch.float64
TWO_PI = 2 * math.pi


def _normalize(v):
    return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-30)


# Object-frame faces of the supported primitives. Rectangle and box follow the Mitsuba object spaces
# ([-1, 1]^2 at z = 0, and [-1, 1]^3). A face is (origin, edge_u, edge_v), with normal edge_u x edge_v.
_RECT = ((-1, -1, 0), (2, 0, 0), (0, 2, 0))
_BOX = (
    ((1, -1, -1), (0, 2, 0), (0, 0, 2)), ((-1, -1, -1), (0, 0, 2), (0, 2, 0)),
    ((-1, 1, -1), (0, 0, 2), (2, 0, 0)), ((-1, -1, -1), (2, 0, 0), (0, 0, 2)),
    ((-1, -1, 1), (2, 0, 0), (0, 2, 0)), ((-1, -1, -1), (0, 2, 0), (2, 0, 0)),
)


@dataclass(frozen=True)
class SurfaceSpec:
    """One authored surface: its scene shape id, primitive kind and object-to-world transform.

    ``kind`` is 'rect', 'box', 'sphere' (unit sphere in object space) or 'mesh'. ``patch_size`` is the target
    world edge length of a patch at the reference pose; patch counts are fixed at construction. ``mesh`` is the
    coflo.geometry.mesh.MeshData of a 'mesh' surface. ``two_sided`` (mesh or rect) adds the back-side patches.
    ``chart`` is the in-patch chart of a mesh: 'area' (uniform in area) or 'linear' (regular along the sweep axis,
    with a per-patch area weight; see coflo.geometry.mesh). ``frame`` is the frame in which a mesh is partitioned:
    'reference' (the world at the pose given here: the partition depends on the pose at construction) or 'object'
    (the object frame, stretched by the stretch part of the transform: the partition is the same at whatever rigid
    pose the carrier is built). ``sweep`` is the rule for the sweep axis of a mesh chart: 'class' (fixed per normal
    class) or 'tilt' (per patch, the in-plane axis towards which the patch tilts least). ``partition`` is how a mesh is
    cut into patches: 'grid' (cells of a grid of the rest frame times the dominant-normal class, coflo.geometry.mesh)
    or 'atlas' (connected charts of the surface, from the asset UV where it is usable, coflo.geometry.atlas; its rules
    are the AtlasOptions in ``atlas``, and ``chart`` and ``sweep`` are not used).
    Defaults of a mesh: the atlas partition in the object frame. Naming ``chart`` or ``sweep`` (options of the grid
    partition) without ``partition`` selects the grid partition, with the reference frame unless ``frame`` says
    otherwise.
    """

    shape_id: str
    kind: str
    to_world: tuple
    patch_size: float
    mesh: object = None
    two_sided: bool = False
    chart: str = None
    frame: str = None
    sweep: str = None
    partition: str = None
    atlas: object = None

    def __post_init__(self):
        # Defaults of a mesh (owner decision of 2026-12-24): the atlas partition in the object frame. ``chart`` and
        # ``sweep`` are options of the grid partition only, so naming one of them selects the grid partition, whose
        # own defaults stay what they were (area chart, class sweep, reference frame).
        partition = self.partition or ("grid" if (self.chart is not None or self.sweep is not None) else "atlas")
        for name, value in (("partition", partition), ("frame", self.frame or ("object" if partition == "atlas" else "reference")),
                            ("chart", self.chart or "area"), ("sweep", self.sweep or "class")):
            object.__setattr__(self, name, value)


def _stretch(to_world):
    """Object-to-rest matrix of a transform: the symmetric stretch P of its linear part L = R P, without rotation
    and translation. P is rounded to 40 bits below its magnitude (a binary grid: exact arithmetic), so that the rest
    frame, and with it the partition, does not depend on rounding noise of the pose: rest-to-world is then rigid to
    1e-12."""
    L = torch.as_tensor(to_world, dtype=DT).reshape(4, 4)[:3, :3].cpu()
    if float(torch.linalg.det(L)) <= 0:
        raise ValueError("An object-frame carrier needs an orientation-preserving transform")
    lam, vec = torch.linalg.eigh(L.T @ L)
    P = (vec * lam.sqrt()) @ vec.T
    unit = 2.0 ** (round(math.log2(float(P.abs().max()))) - 40)
    out = torch.eye(4, dtype=DT)
    out[:3, :3] = torch.round(P / unit) * unit + 0.0          # + 0.0: no negative zeros
    return out


def _on_host(matrix):
    """[4, 4] (float64, numpy) of what is given as one."""
    return (matrix.detach().cpu().numpy() if torch.is_tensor(matrix) else np.asarray(matrix)).astype(np.float64, copy=False).reshape(4, 4)


class _OnDevice:
    """The pairs of matrices of a carrier (SurfaceCarrier.world) on the device, each brought there when somebody asks for it: an edit of ten objects at every frame would send twenty
    matrices that nobody reads there (the kernels are given all poses in one piece, coflo.transport.links.rest_poses)."""

    def __init__(self, world, device):
        self._world, self._device, self._held = world, device, [None] * len(world)

    def __len__(self):
        return len(self._world)

    def __getitem__(self, i):
        pair = self._world[i]
        if self._held[i] is None or self._held[i][0] is not pair:
            self._held[i] = pair, tuple(x.to(self._device, non_blocking=True) for x in pair)
        return self._held[i][1]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class SurfaceCarrier:
    """Patch partition, local frames and direction bins for a set of opaque or boundary surfaces."""

    def __init__(self, specs, *, nz=4, nphi=16, device=None):
        if nz < 1 or nphi < 1:
            raise ValueError("Direction binning requires positive nz and nphi")
        self.device = device
        self.nz, self.nphi = nz, nphi
        self.NB = nz * nphi
        self.bin_solid_angle = TWO_PI / self.NB
        ring = torch.arange(nz, dtype=DT, device=device).repeat_interleave(nphi)
        self.bin_projected = (math.pi / nphi) * (((ring + 1) / nz) ** 2 - (ring / nz) ** 2)
        self.specs = tuple(specs)
        self.index = {s.shape_id: i for i, s in enumerate(self.specs)}
        self._faces = []            # per face: (surface index, kind, origin, edge_u, edge_v, nu, nv)
        self._surface_faces = []
        self.world = [None] * len(self.specs)       # object to world and its inverse, on the host; a new pair whenever a surface is moved
        self._matrices = _OnDevice(self.world, device)                              # .. and on the device
        self._back = set()          # faces that are the back side of a two-sided rectangle
        self._charts = {}           # surface index -> (MeshChart, inverse of the reference transform)
        for i, spec in enumerate(self.specs):
            self._set_matrix(i, spec.to_world)
            first = len(self._faces)
            if spec.two_sided and spec.kind not in ("rect", "mesh"):
                raise ValueError(f"Two-sided surfaces of kind {spec.kind} are not supported")
            if spec.frame not in ("reference", "object"):
                raise ValueError(f"Unknown carrier frame {spec.frame!r}")
            if spec.kind == "mesh":
                rest = _stretch(spec.to_world).to(device) if spec.frame == "object" else self._matrices[i][0]
                if spec.partition == "atlas":
                    chart = AtlasChart(spec.mesh, rest, spec.patch_size, spec.two_sided, device, options=spec.atlas)
                elif spec.partition == "grid":
                    chart = MeshChart(spec.mesh, rest, spec.patch_size, spec.two_sided, device, chart=spec.chart,
                                      sweep=spec.sweep)
                else:
                    raise ValueError(f"Unknown mesh partition {spec.partition!r}")
                self._charts[i] = (chart, torch.linalg.inv(rest))
                self._faces.append((i, "mesh", None, None, None, chart.NP, 1))
            elif spec.kind in ("rect", "box"):
                for o, eu, ev in (_RECT,) if spec.kind == "rect" else _BOX:
                    o, eu, ev = (torch.tensor(x, dtype=DT, device=device) for x in (o, eu, ev))
                    lu, lv = (float(torch.linalg.norm(self._linear(i) @ e)) for e in (eu, ev))
                    nu, nv = (max(1, math.ceil(length / spec.patch_size - 1e-9)) for length in (lu, lv))
                    self._faces.append((i, "rect", o, eu, ev, nu, nv))
                    if spec.two_sided:
                        self._back.add(len(self._faces))
                        self._faces.append((i, "rect", o, eu, ev, nu, nv))
            elif spec.kind == "sphere":
                radius = float(torch.linalg.norm(self._linear(i)[:, 0]))
                nv = max(2, math.ceil(math.pi * radius / spec.patch_size - 1e-9))
                self._faces.append((i, "sphere", None, None, None, 2 * nv, nv))
            else:
                raise ValueError(f"Unsupported surface kind {spec.kind}")
            self._surface_faces.append(tuple(range(first, len(self._faces))))
        counts = [f[5] * f[6] for f in self._faces]
        self.face_base = [0]
        for c in counts:
            self.face_base.append(self.face_base[-1] + c)
        self.NP = self.face_base[-1]
        self.patch_face = torch.repeat_interleave(torch.arange(len(self._faces), device=device),
                                                  torch.tensor(counts, device=device))
        self.patch_surface = torch.tensor([self._faces[f][0] for f in range(len(self._faces))],
                                          device=device)[self.patch_face]
        self.patch_area = self._patch_areas()
        self.two_sided = torch.tensor([bool(s.two_sided) for s in self.specs], device=device)
        side = [f in self._back for f in range(len(self._faces))]
        self.patch_side = torch.tensor(side, device=device)[self.patch_face]         # True on back-side patches
        for i, (chart, _) in self._charts.items():
            if chart.two_sided:
                base = self.face_base[self._surface_faces[i][0]]
                self.patch_side[base + chart.G:base + chart.NP] = True
        # atlas chart of every patch (-1: not on an atlas, or a packed patch) and whether its frames are continuous
        self.patch_chart = torch.full((self.NP,), -1, dtype=torch.long, device=device)
        self.patch_smooth = torch.zeros(self.NP, dtype=torch.bool, device=device)
        first_chart = 0
        for i, (chart, _) in self._charts.items():
            if isinstance(chart, AtlasChart):
                base = self.face_base[self._surface_faces[i][0]]
                ids = torch.where(chart.p_kind == 4, torch.full_like(chart.p_chart, -1), chart.p_chart + first_chart)
                self.patch_chart[base:base + chart.NP] = ids.repeat(chart.NP // chart.G)
                self.patch_smooth[base:base + chart.NP] = chart.smooth
                first_chart += chart.charts
        self.identity = self._identity()
        self.pose_revision = 0

    # ------------------------------------------------------------------ identity and pose
    def _identity(self):
        """Hash of everything that fixes the partition, the charts and the direction bins: the authored surfaces in
        their rest frames. It does not contain the pose of a primitive or of an object-frame mesh; a
        reference-frame mesh is partitioned in the world at its construction pose, which is therefore part of it."""
        h = hashlib.sha256()
        h.update(f"coflo-carrier|{self.nz}|{self.nphi}|".encode())
        for spec in self.specs:
            h.update(f"{spec.shape_id}|{spec.kind}|{float(spec.patch_size)!r}|{bool(spec.two_sided)}|".encode())
            if spec.kind == "mesh":
                h.update(f"{spec.chart}|{spec.frame}|{spec.sweep}|".encode())
                for x, dtype in ((spec.mesh.vertices, np.float64), (spec.mesh.faces, np.int64), (spec.mesh.normals, np.float64)):
                    h.update(b"-" if x is None else np.ascontiguousarray(np.asarray(x, dtype)).tobytes())
                if spec.partition != "grid":             # the grid partition keeps the identity it had
                    uv = getattr(spec.mesh, "uv", None)
                    h.update(f"{spec.partition}|{spec.atlas or AtlasOptions()!r}|".encode())
                    h.update(b"-" if uv is None else np.ascontiguousarray(np.asarray(uv, np.float64)).tobytes())
            if spec.kind == "mesh" and spec.frame == "reference":
                h.update(np.asarray(spec.to_world, np.float64).tobytes())
            else:
                h.update(np.ascontiguousarray(_stretch(spec.to_world).numpy()).tobytes())
        return h.hexdigest()

    def rest_pose(self, shape_id):
        """Rigid map (4x4) from the rest frame of a surface to the world at its current pose."""
        i = self.index[shape_id]
        if i in self._charts:
            return self._rest(i)[1]
        m = self._matrices[i][0]
        return m @ torch.linalg.inv(_stretch(self.specs[i].to_world).to(self.device))

    def pose_hash(self):
        """Hash of the current poses (rest-to-world of every surface, rounded to 1e-12): the part of the geometry
        that a rigid edit changes."""
        h = hashlib.sha256()
        for spec in self.specs:
            h.update(np.round(self.rest_pose(spec.shape_id).cpu().numpy(), 12).tobytes())
        return h.hexdigest()

    # ------------------------------------------------------------------ transforms
    def _set_matrix(self, i, to_world):
        self._set_matrices([i], _on_host(to_world)[None])

    def _set_matrices(self, which, matrices):
        for i, *pair in zip(which, torch.from_numpy(np.array(matrices)), torch.from_numpy(inverse(matrices))):
            self.world[i] = tuple(pair)
        if "_standing" in self.__dict__:
            to_world, moved = self._standing
            to_world[which], moved[which] = matrices, moved.max(initial=0) + 1

    def standing(self):
        """([surfaces, 4, 4] float64, [surfaces]) on the host, not to be written to: the first matrices of ``world`` in one piece, and of every surface a number that grows with every edit that moves it. Who keeps the largest number that
        he saw knows by one comparison which surfaces were moved since (matrix by matrix the 85 shapes of a ship took 0.6 ms of the host at every frame)."""
        if "_standing" not in self.__dict__:
            self._standing = np.stack([_on_host(m) for m, _ in self.world]), np.zeros(len(self.world), dtype=np.int64)
        return self._standing

    def _linear(self, i):
        return self._matrices[i][0][:3, :3]

    def set_pose(self, shape_id, to_world):
        """Apply a rigid edit. The linear part may change only by a rotation."""
        self.set_poses({shape_id: to_world})

    def set_poses(self, poses):
        """set_pose for several surfaces at once ({shape_id: to_world}): all of them or, where one is no rigid edit, none."""
        if poses:
            self.move(np.array([self.index[name] for name in poses]), np.stack([_on_host(m) for m in poses.values()]))

    def move(self, which, new):
        """set_poses by the numbers of the surfaces: new [len(which), 4, 4] (float64, numpy)."""
        pose = self.standing()[0][which]
        moved = np.flatnonzero((pose != new).any((1, 2)))
        if not len(moved):
            return
        old, turned = pose[moved, :3, :3], new[moved, :3, :3]
        old, turned = old.transpose(0, 2, 1) @ old, turned.transpose(0, 2, 1) @ turned
        if not (np.abs(old - turned) <= 1e-9 + 1e-7 * np.abs(turned)).all():
            raise ValueError("Only rigid pose edits preserve the patch carrier")
        self._set_matrices(which[moved], new[moved])
        self.pose_revision += len(moved)

    def _to_object(self, surface, p):
        m, inv = self._matrices[surface]
        return p @ inv[:3, :3].T + inv[:3, 3]

    def _to_world(self, surface, p):
        m, _ = self._matrices[surface]
        return p @ m[:3, :3].T + m[:3, 3]

    def _vector_to_world(self, surface, v):
        return v @ self._matrices[surface][0][:3, :3].T

    def _normal_to_world(self, surface, n):
        return _normalize(n @ self._matrices[surface][1][:3, :3])

    def _rest(self, surface):
        """Rigid map of a mesh surface from its rest frame to the world, and its inverse."""
        chart, reference_inverse = self._charts[surface]
        m, inv = self._matrices[surface]
        return chart, m @ reference_inverse, torch.linalg.inv(m @ reference_inverse)

    def mesh_chart(self, shape_id):
        return self._charts[self.index[shape_id]][0]

    # ------------------------------------------------------------------ area measure of the charts
    @property
    def uniform_measure(self):
        """True when (u, v) is uniform in patch area on every patch (all primitives; meshes with the area chart)."""
        return all(chart.chart == "area" for chart, _ in self._charts.values())

    def _mesh_rows(self, patch):
        """Yield (rows, chart, local patch) for the patches that lie on mesh faces with a weighted chart."""
        if self.uniform_measure:
            return
        face = self.patch_face[patch]
        for i, (chart, _) in self._charts.items():
            if chart.chart == "area":
                continue
            f = self._surface_faces[i][0]
            rows = torch.nonzero(face == f)[:, 0]
            if len(rows):
                yield rows, chart, patch[rows] - self.face_base[f]

    def chart_density(self, patch, q):
        """Area density of the chart at (patch, q) relative to uniform: dA = patch_area * density du dv."""
        out = torch.ones(len(patch), dtype=DT, device=patch.device)
        for rows, chart, local in self._mesh_rows(patch):
            out[rows] = chart.density(local, q[rows, 0])
        return out

    def uniform_q(self, patch, q):
        """Chart coordinates of draws q that are uniform on the unit cube and meant uniform in patch area."""
        if self.uniform_measure:
            return q
        q = q.clone()
        for rows, chart, local in self._mesh_rows(patch):
            q[rows, 0] = chart.uniform_u(local, q[rows, 0])
        return q

    def node_mass(self, size):
        """[NP, size] relative masses of the u hat nodes of a spatial lattice axis with ``size`` nodes (rows sum to
        one), or None when every chart is uniform in area (the masses are then the plain hat volumes)."""
        if self.uniform_measure:
            return None
        cache = self.__dict__.setdefault("_node_mass", {})
        if size not in cache:
            axis = torch.full((size,), 1 / (size - 1), dtype=DT, device=self.device)
            axis[0] *= .5
            axis[-1] *= .5
            mass = axis.expand(self.NP, size).clone()
            for i, (chart, _) in self._charts.items():
                f = self._surface_faces[i][0]
                mass[self.face_base[f]:self.face_base[f + 1]] = chart.node_mass(size).repeat(chart.NP // chart.G, 1)
            cache[size] = mass
        return cache[size]

    def node_centroid(self, size):
        """[NP, size] u coordinates of the centroids of the u hat nodes under the area weight, or None when every
        chart is uniform in area (edge nodes then sit one third of a lattice step inside, the others on the node)."""
        if self.uniform_measure:
            return None
        cache = self.__dict__.setdefault("_node_centroid", {})
        if size not in cache:
            h = 1 / (size - 1)
            centre = torch.arange(size, dtype=DT, device=self.device) * h
            centre[0], centre[-1] = h / 3, 1 - h / 3
            centre = centre.expand(self.NP, size).clone()
            for i, (chart, _) in self._charts.items():
                f = self._surface_faces[i][0]
                centre[self.face_base[f]:self.face_base[f + 1]] = chart.node_centroid(size).repeat(chart.NP // chart.G, 1)
            cache[size] = centre
        return cache[size]

    # ------------------------------------------------------------------ geometry of patches
    def _patch_areas(self):
        area = torch.zeros(self.NP, dtype=DT, device=self.device)
        for f, (i, kind, o, eu, ev, nu, nv) in enumerate(self._faces):
            span = slice(self.face_base[f], self.face_base[f + 1])
            if kind == "mesh":
                chart = self._charts[i][0]
                area[span] = chart.patch_area.repeat(chart.NP // chart.G)
            elif kind == "rect":
                cross = torch.linalg.cross(self._vector_to_world(i, eu), self._vector_to_world(i, ev))
                area[span] = float(torch.linalg.norm(cross)) / (nu * nv)
            else:
                radius = float(torch.linalg.norm(self._linear(i)[:, 0]))
                area[span] = 4 * math.pi * radius ** 2 / (nu * nv)   # uniform in (azimuth, height)
        return area

    def _face_uv(self, f, q):
        i, kind, o, eu, ev, nu, nv = self._faces[f]
        if kind == "rect":
            d = q - o
            return (d @ eu) / float(eu @ eu), (d @ ev) / float(ev @ ev)
        n = _normalize(q)
        return (torch.atan2(n[:, 2], n[:, 0]) + math.pi) / TWO_PI, (n[:, 1].clamp(-1, 1) + 1) / 2

    def _face_point(self, f, u, v):
        i, kind, o, eu, ev, nu, nv = self._faces[f]
        if kind == "rect":
            return o + u[:, None] * eu + v[:, None] * ev
        phi, y = -math.pi + TWO_PI * u, -1 + 2 * v
        r = torch.sqrt((1 - y * y).clamp_min(0))
        return torch.stack((r * torch.cos(phi), y, r * torch.sin(phi)), -1)

    def _face_frame(self, f, q):
        """Object-frame (tangent, normal) at object-space points of one face."""
        i, kind, o, eu, ev, nu, nv = self._faces[f]
        if kind == "rect":
            t = _normalize(eu).expand_as(q)
            n = _normalize(torch.linalg.cross(eu, ev)).expand_as(q)
            return (t, -n) if f in self._back else (t, n)
        n = _normalize(q)
        t = torch.stack((-n[:, 2], torch.zeros_like(n[:, 0]), n[:, 0]), -1)   # azimuthal tangent
        pole = torch.linalg.norm(t, dim=-1) < 1e-9
        t = torch.where(pole[:, None], torch.tensor([1., 0., 0.], dtype=DT, device=q.device), t)
        return _normalize(t), n

    def _select_face(self, surface, q):
        faces = self._surface_faces[surface]
        if len(faces) == 1:
            return torch.full((len(q),), faces[0], dtype=torch.long, device=q.device)
        normals = torch.stack([_normalize(torch.linalg.cross(self._faces[f][3], self._faces[f][4])) for f in faces])
        offsets = torch.stack([self._faces[f][2] @ normals[k] for k, f in enumerate(faces)])
        distance = (q @ normals.T - offsets).abs()
        return torch.tensor(faces, device=q.device)[distance.argmin(1)]

    # ------------------------------------------------------------------ addressing
    def locate(self, surface, p, w=None, prim=None, patch=None):
        """World points on surfaces -> (patch, u_p, v_p, world frame t, b, n).

        w: direction away from the surface on the addressed side; on a two-sided surface it selects the
        back-side patches (front when absent). prim: triangle index of each hit on a mesh surface, which
        makes the lookup direct (ignored elsewhere). patch: the known patch of each point, for points made
        by ``rays``; it fixes the side and, on a mesh, the patch itself."""
        n_pts = len(p)
        patch_hint = patch
        patch = torch.zeros(n_pts, dtype=torch.long, device=p.device)
        up, vp = torch.zeros(n_pts, dtype=DT, device=p.device), torch.zeros(n_pts, dtype=DT, device=p.device)
        t, nrm = torch.zeros_like(p), torch.zeros_like(p)
        for i in torch.unique(surface).tolist():
            rows = torch.nonzero(surface == i)[:, 0]
            if i in self._charts:
                chart, d, d_inv = self._rest(i)
                x = p[rows] @ d_inv[:3, :3].T + d_inv[:3, 3]
                base = self.face_base[self._surface_faces[i][0]]
                local, up[rows], vp[rows], tr, nr = chart.locate(
                    x, None if w is None else w[rows] @ d[:3, :3], None if prim is None else prim[rows],
                    None if patch_hint is None else patch_hint[rows] - base)
                patch[rows] = base + local
                t[rows], nrm[rows] = tr @ d[:3, :3].T, nr @ d[:3, :3].T
                continue
            q = self._to_object(i, p[rows])
            face = self._select_face(i, q)
            if self.specs[i].two_sided:                         # rectangle with a back side
                front, back_face = self._surface_faces[i]
                if patch_hint is not None:
                    behind = patch_hint[rows] >= self.face_base[back_face]
                elif w is not None:
                    normal = self._normal_to_world(i, self._face_frame(front, q[:1])[1])
                    behind = (w[rows] * normal).sum(-1) < 0
                else:
                    behind = torch.zeros(len(rows), dtype=torch.bool, device=p.device)
                face = front + behind.long() * (back_face - front)
            for f in torch.unique(face).tolist():
                sel = rows[face == f]
                qf = q[face == f]
                nu, nv = self._faces[f][5], self._faces[f][6]
                u, v = self._face_uv(f, qf)
                u, v = u.clamp(0, 1 - 1e-12), v.clamp(0, 1 - 1e-12)
                iu, iv = torch.floor(u * nu).long(), torch.floor(v * nv).long()
                patch[sel] = self.face_base[f] + iu + nu * iv
                up[sel], vp[sel] = u * nu - iu, v * nv - iv
                to, no = self._face_frame(f, qf)
                t[sel], nrm[sel] = self._vector_to_world(i, to), self._normal_to_world(i, no)
        t = _normalize(t - nrm * (t * nrm).sum(-1, keepdim=True))
        return patch, up, vp, t, torch.linalg.cross(nrm, t), nrm

    def direction_coords(self, w, t, b, n):
        """Exterior-hemisphere direction -> (bin, zz, pp, cos). Directions point away from the surface."""
        z = (w * n).sum(-1).clamp(0, 1)
        phf = (torch.atan2((w * b).sum(-1), (w * t).sum(-1)) + math.pi) / TWO_PI
        r = torch.clamp(torch.floor(z * self.nz), 0, self.nz - 1).long()
        k = torch.clamp(torch.floor(phf * self.nphi), 0, self.nphi - 1).long()
        z0, z1 = r.to(DT) / self.nz, (r + 1).to(DT) / self.nz
        zz = ((z * z - z0 * z0) / (z1 * z1 - z0 * z0)).clamp(0, 1)
        return r * self.nphi + k, zz, (phf * self.nphi - k).clamp(0, 1), z

    def address(self, surface, p, w, prim=None):
        """(surface, world point, direction away from surface) -> (patch, bin, q[n, 4], cos).

        prim: triangle index of each hit (see ``locate``). Hits on meshes that name their triangle are answered by a kernel for all surfaces at once
        (mesh_address), as far as its tables reach; the charts answer the rest (address_by_charts)."""
        if prim is not None and w is not None and p.is_cuda:
            from .mesh_address import mesh_address
            fast = mesh_address(self)
            if fast is not None:
                return fast(surface, p, w, prim)
        return self.address_by_charts(surface, p, w, prim)

    def address_by_charts(self, surface, p, w, prim=None):
        """address() by the charts of the surfaces, one after the other: the reference."""
        patch, up, vp, t, b, n = self.locate(surface, p, w, prim)
        bins, zz, pp, cos = self.direction_coords(w, t, b, n)
        return patch, bins, torch.stack((up, vp, zz, pp), -1), cos

    def rays(self, patch, bins, q):
        """(patch, bin, q) -> (world point, world normal, direction away from the surface)."""
        face = self.patch_face[patch]
        p = torch.zeros((len(patch), 3), dtype=DT, device=patch.device)
        t, n = torch.zeros_like(p), torch.zeros_like(p)
        for f in torch.unique(face).tolist():
            sel = torch.nonzero(face == f)[:, 0]
            i, nu, nv = self._faces[f][0], self._faces[f][5], self._faces[f][6]
            local = patch[sel] - self.face_base[f]
            if self._faces[f][1] == "mesh":
                chart, d, _ = self._rest(i)
                x, tr, nr = chart.points(local, q[sel, 0], q[sel, 1])
                p[sel] = x @ d[:3, :3].T + d[:3, 3]
                t[sel], n[sel] = tr @ d[:3, :3].T, nr @ d[:3, :3].T
                continue
            u = ((local % nu).to(DT) + q[sel, 0]) / nu
            v = ((local // nu).to(DT) + q[sel, 1]) / nv
            qo = self._face_point(f, u, v)
            to, no = self._face_frame(f, qo)
            p[sel] = self._to_world(i, qo)
            t[sel], n[sel] = self._vector_to_world(i, to), self._normal_to_world(i, no)
        t = _normalize(t - n * (t * n).sum(-1, keepdim=True))
        b = torch.linalg.cross(n, t)
        r, k = (bins // self.nphi).to(DT), (bins % self.nphi).to(DT)
        z0, z1 = r / self.nz, (r + 1) / self.nz
        z = torch.sqrt(z0 * z0 + q[:, 2] * (z1 * z1 - z0 * z0)).clamp(0, 1)
        phi = (k + q[:, 3]) / self.nphi * TWO_PI - math.pi
        s = torch.sqrt((1 - z * z).clamp_min(0))
        w = t * (s * torch.cos(phi))[:, None] + b * (s * torch.sin(phi))[:, None] + n * z[:, None]
        return p, n, _normalize(w)
