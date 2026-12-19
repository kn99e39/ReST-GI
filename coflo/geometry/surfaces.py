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
"""

from dataclasses import dataclass
import math

import torch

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

    ``kind`` is 'rect', 'box' or 'sphere' (unit sphere in object space). ``patch_size`` is the target
    world edge length of a patch at the reference pose; patch counts are fixed at construction.
    """

    shape_id: str
    kind: str
    to_world: tuple
    patch_size: float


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
        self._matrices = [None] * len(self.specs)
        for i, spec in enumerate(self.specs):
            self._set_matrix(i, spec.to_world)
            first = len(self._faces)
            if spec.kind in ("rect", "box"):
                for o, eu, ev in (_RECT,) if spec.kind == "rect" else _BOX:
                    o, eu, ev = (torch.tensor(x, dtype=DT, device=device) for x in (o, eu, ev))
                    lu, lv = (float(torch.linalg.norm(self._linear(i) @ e)) for e in (eu, ev))
                    nu, nv = (max(1, math.ceil(length / spec.patch_size - 1e-9)) for length in (lu, lv))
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

    # ------------------------------------------------------------------ transforms
    def _set_matrix(self, i, to_world):
        m = torch.as_tensor(to_world, dtype=DT, device=self.device).reshape(4, 4)
        self._matrices[i] = (m, torch.linalg.inv(m))

    def _linear(self, i):
        return self._matrices[i][0][:3, :3]

    def set_pose(self, shape_id, to_world):
        """Apply a rigid edit. The linear part may change only by a rotation."""
        i = self.index[shape_id]
        old = self._linear(i)
        new = torch.as_tensor(to_world, dtype=DT, device=self.device).reshape(4, 4)[:3, :3]
        if not torch.allclose(old.T @ old, new.T @ new, atol=1e-9, rtol=1e-7):
            raise ValueError("Only rigid pose edits preserve the patch carrier")
        self._set_matrix(i, to_world)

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

    # ------------------------------------------------------------------ geometry of patches
    def _patch_areas(self):
        area = torch.zeros(self.NP, dtype=DT, device=self.device)
        for f, (i, kind, o, eu, ev, nu, nv) in enumerate(self._faces):
            span = slice(self.face_base[f], self.face_base[f + 1])
            if kind == "rect":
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
            return t, n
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
    def locate(self, surface, p):
        """World points on surfaces -> (patch, u_p, v_p, world frame t, b, n)."""
        n_pts = len(p)
        patch = torch.zeros(n_pts, dtype=torch.long, device=p.device)
        up, vp = torch.zeros(n_pts, dtype=DT, device=p.device), torch.zeros(n_pts, dtype=DT, device=p.device)
        t, nrm = torch.zeros_like(p), torch.zeros_like(p)
        for i in torch.unique(surface).tolist():
            rows = torch.nonzero(surface == i)[:, 0]
            q = self._to_object(i, p[rows])
            face = self._select_face(i, q)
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

    def address(self, surface, p, w):
        """(surface, world point, direction away from surface) -> (patch, bin, q[n, 4], cos)."""
        patch, up, vp, t, b, n = self.locate(surface, p)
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
