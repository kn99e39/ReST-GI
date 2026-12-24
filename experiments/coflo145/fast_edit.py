"""WL145 development probe (not a protocol): from a rigid edit to an image without tracing a ray between surfaces.

After an object has moved, the path is

  relation      ``FusedLinks.update``: the links that the edit touches are rebuilt, the others are kept. The light is one
                more surface of the relation (a sender that reflects nothing), so the light that arrives directly is a
                link like any other.
  propagation   the fixed Lambert factors of the control (outgoing radiance of a patch = albedo / pi x mean irradiance)
                over the links, as many rounds as the reference has bounces.
  read lattice  the irradiance that the summed outgoing state sends to every receiver element, kept on node lattices
                of the patch grids of each face (one lattice per receiver level, each element on the lattice of its
                own level; then one table per face at the finest level).
  pixels        the surface each pixel sees (closed form per object), the direct light at that point (exact projected
                solid angle of the light's rectangle times the visible share of segments to it, tested against the
                objects in closed form) and the indirect light read from the lattice at that point.

Nothing here is trained; this measures what the path costs and what it shows. ``python fast_edit.py -h``.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, S, np, torch                                              # noqa: E402
import links_blocks as K                                                        # noqa: E402
from links_blocks import Elements                                               # noqa: E402
from links_fused import FusedLinks                                              # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec, _BOX           # noqa: E402

import drjit as dr                                                              # noqa: E402
import mitsuba as mi                                                            # noqa: E402
from drjit.cuda import Float as Ff, Int as Ii, UInt as Uu                       # noqa: E402

CFG = dict(eps=1., max_level=6, vis_level=2, r0=2, eps_r=4., max_r=2)
LIGHT_RADIANCE = 15.0
BOUNCES = 8                                     # the reference's longest path: light, 8 surface points, camera
F32 = torch.float32


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def light_matrix():
    return S.rect([0, 0, S.ROOM[2] - .02], [0, .3, 0], [.3, 0, 0])


class Room:
    """The fixture at one pose with the light as a surface of the carrier (the last one, a single patch)."""

    def __init__(self, pose, cfg=CFG, chunk=1 << 21, push=True):
        self.pose = pose
        self.fx = S.Fixture("primitive", pose, sizes=L.ARMS["P"][1], level=L.LEVEL, resolution=256, poses=L.POSES)
        specs = list(self.fx.adapter.specs)
        specs.append(SurfaceSpec("light", "rect", tuple(light_matrix().reshape(-1).tolist()), .6))
        self.car = car = SurfaceCarrier(specs, device="cuda")
        self.P, self.NB = int(car.NP), int(car.NB)
        albedo = torch.tensor([S.ALBEDO.get(s.shape_id, (0., 0., 0.)) for s in specs], dtype=F32, device="cuda")
        self.rho = albedo[car.patch_surface]                                     # [P, 3]
        self.emit = torch.zeros(self.P, 3, dtype=F32, device="cuda")
        self.emit[car.patch_surface == car.index["light"]] = LIGHT_RADIANCE
        self.tables = Elements(car, max(cfg["max_level"], cfg["vis_level"]))
        self.rel = FusedLinks(car, tables=self.tables, chunk=chunk, free=("light",), ordered=False, **cfg)
        self.lattice = Lattice(car, max(cfg["max_r"], cfg["vis_level"]), push)
        self.proj = car.bin_projected.to(F32)
        one = torch.tensor([[2., -1.], [-1., 2.]], dtype=F32, device="cuda")       # hat means of a linear function -> its end values
        self.fit = torch.kron(one, one)

    def move(self, target):
        """Rigid edit to another pose of the table; returns the relation update's counts."""
        for n in L.POSES[target]:
            if not (L.POSES[target][n] == L.POSES[self.pose][n]).all():
                K.move(self.car, n, L.POSES[self.pose][n], L.POSES[target][n])
        self.pose = target
        return self.rel.update()

    # ------------------------------------------------------------------------------------------------ state
    def state(self, nodes=True):
        """The outgoing radiance summed over the bounces and the irradiance tables of the faces [table nodes, 3]
        (indirect light only: the direct light is computed at the pixels).

        nodes: the outgoing radiance of a patch varies over the patch (four corner values, the bilinear fit to the
        irradiance the patch's four hats receive, kept non-negative); otherwise one value per patch."""
        rel, P, NB = self.rel, self.P, self.NB
        g = self.proj[rel.row % NB] * rel.coef                                   # projected solid angle x visible share x element share
        rp, sp = rel.row // NB, rel.col // NB
        k = self.rho / math.pi
        if not nodes:
            M = torch.zeros(P * P, dtype=F32, device=g.device).index_add_(0, rp * P + sp, g).view(P, P)
            X = k * (M @ self.emit)                                              # the direct light, reflected once
            total = X.clone()
            for _ in range(BOUNCES - 2):
                X = k * (M @ X)
                total += X
            return total, self.lattice.fill(rel, g, total[sp])
        four = torch.arange(4, device=g.device)
        w = (4 * g)[:, None, None] * rel.wx[:, :, None] * rel.wy[:, None, :]     # receiver hat <- sender corner
        at = ((rp * 4)[:, None, None] + four[None, :, None]) * (4 * P) + (sp * 4)[:, None, None] + four[None, None, :]
        M = torch.zeros(16 * P * P, dtype=F32, device=g.device).index_add_(0, at.reshape(-1), w.reshape(-1)).view(4 * P, 4 * P)
        del w, at

        def leave(hat):
            """Corner values of the outgoing radiance [4 P, 3] from the irradiance of the hats [4 P, 3]."""
            c = torch.einsum("nm,pmc->pnc", self.fit, hat.view(P, 4, 3))
            mean, low = c.mean(1, keepdim=True), c.amin(1, keepdim=True)
            c = mean + (c - mean) * torch.where(low < 0, mean / (mean - low).clamp_min(1e-30), torch.ones_like(mean))
            return (k[:, None] * c).reshape(4 * P, 3)

        X = leave(M @ self.emit.repeat_interleave(4, 0))
        total = X.clone()
        for _ in range(BOUNCES - 2):
            X = leave(M @ X)
            total += X
        radiance = (total.view(P, 4, 3)[sp] * rel.wy[:, :, None]).sum(1)         # at the sender element of each entry
        return total, self.lattice.fill(rel, g, radiance)


class Lattice:
    """Irradiance tables of the faces. A receiver element of level l is a cell of the level-l grid of its face
    (nu 2^l x nv 2^l cells); the table of a face is the node lattice of its finest grid, read bilinearly.

    push off: every level is put on its own node lattice (a node holds the mean of the cells around it) and the
              lattices are added on the finest one.
    push on:  an element's value goes to the finest cells it covers, and only the finest lattice averages.
    The seam and the poles of a sphere's chart are joined in both."""

    def __init__(self, car, levels, push=True):
        dev = car.device
        self.car, self.levels = car, levels
        faces = car._faces
        nf = len(faces)
        self.nu = torch.tensor([f[5] for f in faces], device=dev)
        self.nv = torch.tensor([f[6] for f in faces], device=dev)
        self.face_base = torch.tensor(car.face_base[:-1], device=dev)
        base, fine_base, rows, cols, vals = torch.zeros(nf, levels + 1, dtype=torch.long), [], [], [], []
        n_cells, n_fine = 0, 0
        D = torch.float64
        eye, ones = lambda n: torch.eye(n, dtype=D), lambda *n: torch.ones(*n, dtype=D)

        def around(n):                                              # [n + 1 nodes, n cells]: the cells at a node
            out = torch.zeros(n + 1, n, dtype=D)
            out[torch.arange(n), torch.arange(n)] = 1
            out[torch.arange(n) + 1, torch.arange(n)] = 1
            return out

        def nodes_of(cw, ch, kind):                                 # cells -> node values of the (cw, ch) grid
            w, h = cw + 1, ch + 1
            to_nodes = torch.kron(around(ch), around(cw))
            a, b_ = torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy")
            if kind == "sphere":
                a = torch.where(a == w - 1, torch.zeros_like(a), a)                 # the seam
                a = torch.where((b_ == 0) | (b_ == h - 1), torch.zeros_like(a), a)  # the poles
            alias = (a + b_ * w).reshape(-1)
            same = (alias[:, None] == alias[None, :]).to(D)
            return (same @ to_nodes) / (same @ to_nodes).sum(1, keepdim=True)

        for f, (i, kind, _, _, _, nu, nv) in enumerate(faces):
            fine_base.append(n_fine)
            cwf, chf = nu << levels, nv << levels
            for l in range(levels + 1):
                cw, ch = nu << l, nv << l
                base[f, l] = n_cells
                if push:
                    k = 1 << (levels - l)
                    spread = torch.kron(torch.kron(eye(ch), ones(k, 1)), torch.kron(eye(cw), ones(k, 1)))
                    up = nodes_of(cwf, chf, kind) @ spread
                else:
                    up = torch.kron(self._interp(ch + 1, chf + 1), self._interp(cw + 1, cwf + 1)) @ nodes_of(cw, ch, kind)
                r, c = torch.nonzero(up, as_tuple=True)
                rows.append(r + n_fine), cols.append(c + n_cells), vals.append(up[r, c])
                n_cells += cw * ch
            n_fine += (cwf + 1) * (chf + 1)
        self.base = base.to(dev)
        self.fine_base = torch.tensor(fine_base, device=dev)
        self.fine_width = (self.nu << levels) + 1
        self.n_cells, self.n_fine = n_cells, n_fine
        self.up = torch.sparse_coo_tensor(torch.stack((torch.cat(rows), torch.cat(cols))), torch.cat(vals).float(),
                                          (n_fine, n_cells)).coalesce().to(dev).to_sparse_csr()

    @staticmethod
    def _interp(n, m):
        """[m, n]: linear interpolation from n nodes to m nodes over the same interval."""
        x = torch.arange(m, dtype=torch.float64) * (n - 1) / (m - 1)
        i = x.floor().clamp(max=n - 2).long()
        out = torch.zeros(m, n, dtype=torch.float64)
        out[torch.arange(m), i] = 1 - (x - i)
        out[torch.arange(m), i + 1] += x - i
        return out

    def fill(self, rel, g, radiance):
        """Irradiance tables [n_fine, 3] from the entries: g [E] and the sender's radiance [E, 3]."""
        p = rel.row // rel.NB
        f = self.car.patch_face[p]
        local = p - self.face_base[f]
        cell = rel.cell.long()
        l, ri, rj = cell >> 16, (cell >> 8) & 255, cell & 255
        nu = self.nu[f]
        at = self.base[f, l] + ((local % nu) << l) + ri + (((local // nu) << l) + rj) * (nu << l)
        value = radiance * (g * (1 << (l + l)).to(F32))[:, None]                 # irradiance on the receiver element
        return torch.sparse.mm(self.up, torch.zeros(self.n_cells, 3, dtype=F32, device=g.device).index_add_(0, at, value))


def polygon_projected(n, V):
    """Projected solid angle at points with normal n [N, 3] of a convex planar polygon V [N, k, 3] (relative to the
    point): Lambert's contour formula clipped to the hemisphere (links_dev.polygon_projected in the pixel's type)."""
    tiny = 1e-30
    Vn = torch.roll(V, -1, 1)
    h, hn = (V * n[:, None]).sum(-1), (Vn * n[:, None]).sum(-1)
    up, upn = h > -1e-6, hn > -1e-6
    den = h - hn
    t = (h / torch.where(den.abs() < tiny, torch.ones_like(h), den)).clamp(0, 1)
    X = V + t[..., None] * (Vn - V)
    A, Bq = torch.where(up[..., None], V, X), torch.where(upn[..., None], Vn, X)

    def term(a, b, nn):
        c = torch.linalg.cross(a, b)
        s = torch.linalg.norm(c, dim=-1)
        return (c * nn).sum(-1) * torch.atan2(s, (a * b).sum(-1)) / s.clamp_min(tiny)

    total = (term(A, Bq, n[:, None]) * (up | upn)).sum(1)
    leave, enter = up & ~upn, ~up & upn
    E, N = (X * leave[..., None]).sum(1), (X * enter[..., None]).sum(1)
    crossing = leave.any(1) & enter.any(1)
    return (total + torch.where(crossing, term(E, N, n), torch.zeros_like(total))).abs() / 2


class Pixels:
    """One camera at one resolution: what each pixel sees, the direct light there and the read of the lattice."""

    def __init__(self, room, width, height, aa=1, segments=8, chunk=1 << 19):
        self.room, self.width, self.height, self.aa, self.chunk = room, width, height, aa, chunk
        car, dev = room.car, room.car.device
        origin, fwd, right, up = room.fx.adapter.pinhole()
        w, h = width * aa, height * aa
        x = 2 * (torch.arange(w, dtype=F32, device=dev) + .5) / w - 1
        y = (1 - 2 * (torch.arange(h, dtype=F32, device=dev) + .5) / h) * (height / width)
        t = lambda v: torch.tensor(v, dtype=F32, device=dev)
        self.o = t(origin)
        self.d = (t(fwd)[None, None] + x[None, :, None] * t(right) + y[:, None, None] * t(up)).reshape(-1, 3)
        self.kind = [s.kind for s in car.specs]
        self.kind_id = torch.tensor([("rect", "box", "sphere").index(k) for k in self.kind], device=dev)
        self.first_face = torch.tensor([car._surface_faces[i][0] for i in range(len(car.specs))], device=dev)
        self.albedo = torch.tensor([S.ALBEDO.get(s.shape_id, (0., 0., 0.)) for s in car.specs], dtype=F32, device=dev)
        self.light = car.index["light"]
        # face tables in the object frames: origin, edges over their squared length, normal; patch counts
        z3 = torch.zeros(3, dtype=torch.float64, device=dev)
        fo = torch.stack([z3 if f[2] is None else f[2] for f in car._faces])
        eu = torch.stack([z3 if f[3] is None else f[3] for f in car._faces])
        ev = torch.stack([z3 if f[4] is None else f[4] for f in car._faces])
        self.f_o, self.f_eu, self.f_ev = fo.to(F32), (eu / (eu * eu).sum(-1, keepdim=True).clamp_min(1e-30)).to(F32), \
            (ev / (ev * ev).sum(-1, keepdim=True).clamp_min(1e-30)).to(F32)
        fn = torch.linalg.cross(eu, ev)
        self.f_n = (fn / torch.linalg.norm(fn, dim=-1, keepdim=True).clamp_min(1e-30)).to(F32)
        box = torch.tensor(_BOX, dtype=torch.float64, device=dev)                # [6, 3 (o, eu, ev), 3]
        bn = torch.linalg.cross(box[:, 1], box[:, 2])
        self.box_n = (bn / torch.linalg.norm(bn, dim=-1, keepdim=True)).to(F32)
        self.box_off = (box[:, 0].to(F32) * self.box_n).sum(-1)
        lat = room.lattice
        self.nu, self.nv, self.fine_base, self.fine_width, self.scale = lat.nu, lat.nv, lat.fine_base, lat.fine_width, 1 << lat.levels
        k = torch.arange(segments * segments, dtype=torch.float64, device=dev)   # points of the light's rectangle: a rank-1
        golden = (math.sqrt(5.) - 1) / 2                                         # lattice (as many shadow levels as points
        self.light_uv = torch.stack(((k + .5) / len(k), torch.frac(k * golden + .5)), -1).to(F32) * 2 - 1   # along any edge)
        self.refresh()

    def refresh(self):
        """Read the carrier's poses (after an edit)."""
        car = self.room.car
        self.fwd = torch.stack([car._matrices[i][0] for i in range(len(car.specs))]).to(F32)
        self.inv = torch.stack([car._matrices[i][1] for i in range(len(car.specs))]).to(F32)
        m = self.fwd[self.light]
        quad = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], dtype=F32, device=m.device)
        self.light_corners = quad @ m[:3, :2].T + m[:3, 3]
        self.light_points = self.light_uv @ m[:3, :2].T + m[:3, 3]
        self.light_centre, self.light_reach = m[:3, 3], float(torch.linalg.norm(self.light_corners[0] - m[:3, 3]))
        self.blockers = [i for i, k in enumerate(self.kind) if k in ("sphere", "box")]
        self.bound = [(self.fwd[i][:3, 3], float(self.fwd[i][:3, :3].norm(dim=0).max()) * (1. if self.kind[i] == "sphere" else math.sqrt(3.)))
                      for i in self.blockers]

    def render(self, tables, parts=False):
        """Image [height, width, 3] (float32): emitted + direct + indirect; with ``parts`` the three of them."""
        out = [self._render(slice(s, s + self.chunk), tables) for s in range(0, len(self.d), self.chunk)]
        img = [torch.cat([o[k] for o in out]) for k in range(3)]
        a = self.aa
        img = [v.view(self.height, a, self.width, a, 3).mean((1, 3)) for v in img]
        return [img[0] + img[2], img[1]] if parts else img[0] + img[1] + img[2]

    def _points(self, sl):
        """What the pixel samples of a slice see: surface, world point, world normal, face, chart coordinates, hit."""
        o, d = self.o, self.d[sl]
        n, dev = len(d), d.device
        best = torch.full((n,), math.inf, dtype=F32, device=dev)
        surf = torch.zeros(n, dtype=torch.long, device=dev)
        for i, kind in enumerate(self.kind):
            m = self.inv[i]
            oo, dd = m[:3, :3] @ o + m[:3, 3], d @ m[:3, :3].T
            if kind == "rect":                                                   # seen from its front side only
                t = -oo[2] / dd[:, 2]
                hit = (dd[:, 2] < 0) & (t > 0) & ((oo[0] + t * dd[:, 0]).abs() <= 1) & ((oo[1] + t * dd[:, 1]).abs() <= 1)
            elif kind == "sphere":
                a, b, c = (dd * dd).sum(-1), dd @ oo, float(oo @ oo) - 1
                disc = b * b - a * c
                t = (-b - disc.clamp_min(0).sqrt()) / a
                hit = (disc > 0) & (t > 0)
            else:
                safe = torch.where(dd.abs() < 1e-20, torch.full_like(dd, 1e-20), dd)
                lo, hi = (-1 - oo) / safe, (1 - oo) / safe
                t, far = torch.minimum(lo, hi).amax(-1), torch.maximum(lo, hi).amin(-1)
                hit = (t < far) & (t > 0)
            hit &= t < best
            best = torch.where(hit, t, best)
            surf = torch.where(hit, torch.full_like(surf, i), surf)
        valid = best < math.inf
        best = torch.where(valid, best, torch.zeros_like(best))
        x = o + best[:, None] * d                                                # world point
        inv, fwd = self.inv[surf], self.fwd[surf]
        q = torch.einsum("nij,nj->ni", inv[:, :3, :3], x) + inv[:, :3, 3]        # the point in its object frame
        kind = self.kind_id[surf]
        face = self.first_face[surf] + torch.where(kind == 1, ((q @ self.box_n.T) - self.box_off).abs().argmin(1), torch.zeros_like(surf))
        rel = q - self.f_o[face]
        u, v = (rel * self.f_eu[face]).sum(-1), (rel * self.f_ev[face]).sum(-1)
        ball = kind == 2
        u = torch.where(ball, (torch.atan2(q[:, 2], q[:, 0]) + math.pi) / (2 * math.pi), u)
        v = torch.where(ball, (q[:, 1].clamp(-1, 1) + 1) / 2, v)
        normal = torch.where(ball[:, None], q, self.f_n[face])
        normal = torch.einsum("nij,nj->ni", fwd[:, :3, :3], normal)
        normal = normal / torch.linalg.norm(normal, dim=-1, keepdim=True).clamp_min(1e-20)
        return surf, x, normal, face, u, v, valid

    def _render(self, sl, tables):
        surf, x, normal, face, u, v, valid = self._points(sl)
        n, dev = len(x), x.device
        rho = self.albedo[surf] * valid[:, None]
        # indirect: the irradiance table of the face, read at the point
        fu, fv = (u * self.nu[face] * self.scale).clamp_min(0), (v * self.nv[face] * self.scale).clamp_min(0)
        i0 = fu.floor().long().clamp(max=self.nu[face] * self.scale - 1)
        j0 = fv.floor().long().clamp(max=self.nv[face] * self.scale - 1)
        a, b = (fu - i0).clamp(0, 1)[:, None], (fv - j0).clamp(0, 1)[:, None]
        w = self.fine_width[face]
        k = self.fine_base[face] + i0 + j0 * w
        irr = (1 - a) * (1 - b) * tables[k] + a * (1 - b) * tables[k + 1] + (1 - a) * b * tables[k + w] + a * b * tables[k + w + 1]
        indirect = rho / math.pi * irr
        # direct: the light's rectangle as seen from the point, times the visible share of the segments to it
        omega = polygon_projected(normal, self.light_corners[None] - x[:, None])
        e = self.light_centre - x
        l2 = (e * e).sum(-1).clamp_min(1e-20)
        near = torch.zeros(n, dtype=torch.bool, device=dev)
        flags = []
        for (c, r), i in zip(self.bound, self.blockers):                         # can a segment to the light meet the object?
            s = (((c - x) * e).sum(-1) / l2).clamp(0, 1)
            gap = torch.linalg.norm(c - x - s[:, None] * e, dim=-1)
            flags.append((gap <= r + self.light_reach) & (surf != i))
            near |= flags[-1]
        near &= (omega > 0) & valid
        vis = torch.ones(n, dtype=F32, device=dev)
        m = torch.nonzero(near)[:, 0]
        if len(m):
            xs = x[m]
            ds = self.light_points[None] - xs[:, None]                           # [m, S, 3]
            blocked = torch.zeros(ds.shape[:2], dtype=torch.bool, device=dev)
            for flag, i in zip(flags, self.blockers):
                sel = torch.nonzero(flag[m])[:, 0]
                if not len(sel):
                    continue
                mi_ = self.inv[i]
                xo = xs[sel] @ mi_[:3, :3].T + mi_[:3, 3]
                do = ds[sel] @ mi_[:3, :3].T
                if self.kind[i] == "sphere":
                    s = (-(xo[:, None] * do).sum(-1) / (do * do).sum(-1).clamp_min(1e-20)).clamp(0, 1)
                    c = xo[:, None] + s[..., None] * do
                    hit = (c * c).sum(-1) < 1 - 1e-5
                else:
                    safe = torch.where(do.abs() < 1e-20, torch.full_like(do, 1e-20), do)
                    lo, hi = (-1 - xo[:, None]) / safe, (1 - xo[:, None]) / safe
                    tn, tf = torch.minimum(lo, hi).amax(-1), torch.maximum(lo, hi).amin(-1)
                    hit = (tn < tf - 1e-5) & (tf > 1e-5) & (tn < 1 - 1e-5)
                blocked[sel] |= hit
            vis[m] = 1 - blocked.float().mean(1)
        direct = rho / math.pi * (LIGHT_RADIANCE * omega * vis)[:, None]
        emitted = ((surf == self.light) & valid).float()[:, None] * LIGHT_RADIANCE * torch.ones(3, dtype=F32, device=dev)
        return emitted, direct, indirect


class KernelPixels(Pixels):
    """``Pixels`` with the per-pixel work in two fused kernels (single precision): one lane per pixel sample for what
    is seen, the read of the table and the light's solid angle; one lane per (pixel, segment) for the visible share."""

    def __init__(self, room, width, height, aa=1, segments=8):
        super().__init__(room, width, height, aa, segments)
        origin, fwd, right, up = room.fx.adapter.pinhole()
        self.k_cam = [float(v) for v in (*origin, *fwd, *right, *up)]
        self.count, self.S = width * height * aa * aa, segments * segments
        car = room.car
        self.k_kind, self.k_first_face = _u32(self.kind_id), _u32(self.first_face)
        self.k_albedo = _f32(self.albedo)
        self.k_fo, self.k_feu, self.k_fev, self.k_fn = (_f32(v) for v in (self.f_o, self.f_eu, self.f_ev, self.f_n))
        self.k_nu, self.k_nv, self.k_fbase, self.k_fw = (_u32(v) for v in (self.nu, self.nv, self.fine_base, self.fine_width))
        self.k_box = [([float(v) for v in self.box_n[k]], float(self.box_off[k])) for k in range(6)]

    def refresh(self):
        super().refresh()
        self.k_inv, self.k_fwd = _f32(self.inv[:, :3]), _f32(self.fwd[:, :3])
        self.k_light = _f32(torch.cat((self.light_corners.reshape(-1), self.light_centre)))
        self.k_points = _f32(self.light_points)
        self.k_bound = _f32(torch.stack([torch.cat((c, torch.tensor([r + self.light_reach], dtype=F32, device=c.device))) for c, r in self.bound]))

    @staticmethod
    def _rows(table, row, n):
        return [dr.gather(Ff, table, row * n + k) for k in range(n)]

    def _k_first(self, tab):
        w, h = self.width * self.aa, self.height * self.aa
        idx = dr.arange(Uu, self.count)
        fx = 2 * (Ff(idx % w) + .5) / w - 1
        fy = (1 - 2 * (Ff(idx // w) + .5) / h) * (self.height / self.width)
        c = self.k_cam
        o = [Ff(c[k]) for k in range(3)]
        d = [c[3 + k] + fx * c[6 + k] + fy * c[9 + k] for k in range(3)]
        best, surf = Ff(math.inf), Uu(0)
        for i, kind in enumerate(self.kind):
            m = self._rows(self.k_inv, Uu(i), 12)
            oo = [m[4 * a] * o[0] + m[4 * a + 1] * o[1] + m[4 * a + 2] * o[2] + m[4 * a + 3] for a in range(3)]
            dd = [m[4 * a] * d[0] + m[4 * a + 1] * d[1] + m[4 * a + 2] * d[2] for a in range(3)]
            if kind == "rect":
                t = -oo[2] / dd[2]
                hit = (dd[2] < 0) & (t > 0) & (dr.abs(oo[0] + t * dd[0]) <= 1) & (dr.abs(oo[1] + t * dd[1]) <= 1)
            elif kind == "sphere":
                a_, b_, c_ = dot(dd, dd), dot(dd, oo), dot(oo, oo) - 1
                disc = b_ * b_ - a_ * c_
                t = (-b_ - dr.sqrt(dr.maximum(disc, 0.))) / a_
                hit = (disc > 0) & (t > 0)
            else:
                t, far = Ff(-math.inf), Ff(math.inf)
                for a in range(3):
                    safe = dr.select(dr.abs(dd[a]) < 1e-20, 1e-20, dd[a])
                    lo, hi = (-1 - oo[a]) / safe, (1 - oo[a]) / safe
                    t, far = dr.maximum(t, dr.minimum(lo, hi)), dr.minimum(far, dr.maximum(lo, hi))
                hit = (t < far) & (t > 0)
            hit &= t < best
            best, surf = dr.select(hit, t, best), dr.select(hit, Uu(i), surf)
        valid = best < math.inf
        best = dr.select(valid, best, 0.)
        x = [o[k] + best * d[k] for k in range(3)]
        m = self._rows(self.k_inv, surf, 12)
        q = [m[4 * a] * x[0] + m[4 * a + 1] * x[1] + m[4 * a + 2] * x[2] + m[4 * a + 3] for a in range(3)]
        kind = dr.gather(Uu, self.k_kind, surf)
        gap, side = Ff(math.inf), Uu(0)
        for k, (bn, off) in enumerate(self.k_box):
            g = dr.abs(dot(q, bn) - off)
            side, gap = dr.select(g < gap, Uu(k), side), dr.minimum(g, gap)
        face = dr.gather(Uu, self.k_first_face, surf) + dr.select(dr.eq(kind, 1), side, Uu(0))
        fo, feu, fev, fn = (self._rows(t_, face, 3) for t_ in (self.k_fo, self.k_feu, self.k_fev, self.k_fn))
        rel = sub(q, fo)
        ball = dr.eq(kind, 2)
        u = dr.select(ball, (dr.atan2(q[2], q[0]) + math.pi) / (2 * math.pi), dot(rel, feu))
        v = dr.select(ball, (dr.clamp(q[1], -1., 1.) + 1) / 2, dot(rel, fev))
        no = [dr.select(ball, q[k], fn[k]) for k in range(3)]
        f = self._rows(self.k_fwd, surf, 12)
        nw = [f[4 * a] * no[0] + f[4 * a + 1] * no[1] + f[4 * a + 2] * no[2] for a in range(3)]
        inv = 1 / dr.maximum(dr.sqrt(dot(nw, nw)), 1e-20)
        nw = [v_ * inv for v_ in nw]
        rho = [dr.select(valid, dr.gather(Ff, self.k_albedo, surf * 3 + k), 0.) / math.pi for k in range(3)]
        # indirect: the irradiance table of the face, read at the point
        nu, nv = dr.gather(Uu, self.k_nu, face) * self.scale, dr.gather(Uu, self.k_nv, face) * self.scale
        fu, fv = dr.maximum(u * Ff(nu), 0.), dr.maximum(v * Ff(nv), 0.)
        i0, j0 = dr.minimum(Uu(dr.floor(fu)), nu - 1), dr.minimum(Uu(dr.floor(fv)), nv - 1)
        a_, b_ = dr.clamp(fu - Ff(i0), 0., 1.), dr.clamp(fv - Ff(j0), 0., 1.)
        wd = dr.gather(Uu, self.k_fw, face)
        k00 = dr.gather(Uu, self.k_fbase, face) + i0 + j0 * wd
        w00, w10, w01, w11 = (1 - a_) * (1 - b_), a_ * (1 - b_), (1 - a_) * b_, a_ * b_
        base = []
        for k in range(3):
            irr = (w00 * dr.gather(Ff, tab, k00 * 3 + k) + w10 * dr.gather(Ff, tab, (k00 + 1) * 3 + k)
                   + w01 * dr.gather(Ff, tab, (k00 + wd) * 3 + k) + w11 * dr.gather(Ff, tab, (k00 + wd + 1) * 3 + k))
            base.append(rho[k] * irr)
        # direct: the light's rectangle as seen from the point; which objects a segment to it can meet
        lt = [dr.gather(Ff, self.k_light, Uu(k)) for k in range(15)]
        omega = polygon([lt[3 * j:3 * j + 3] for j in range(4)], x, nw)
        e = sub(lt[12:15], x)
        l2 = dr.maximum(dot(e, e), 1e-20)
        mask = Uu(0)
        for b, i in enumerate(self.blockers):
            bc = self._rows(self.k_bound, Uu(b), 4)
            g = sub(bc[:3], x)
            s_ = dr.clamp(dot(g, e) / l2, 0., 1.)
            g = [g[k] - s_ * e[k] for k in range(3)]
            mask |= dr.select((dot(g, g) <= bc[3] * bc[3]) & dr.neq(surf, i), Uu(1 << b), Uu(0))
        mask = dr.select((omega > 0) & valid, mask, Uu(0))
        lit = dr.select(dr.eq(surf, self.light) & valid, LIGHT_RADIANCE, 0.)
        return [base[k] + lit for k in range(3)] + [rho[k] * (LIGHT_RADIANCE * omega) for k in range(3)] + [Ii(mask)] + x

    def _k_shadow(self, xs, mask):
        """One lane per (pixel, segment to a point of the light): pixels' counts of blocked segments."""
        S, n = self.S, dr.width(mask)
        lane = dr.arange(Uu, n * S)
        pix, sq = lane // S, lane % S
        x = [dr.gather(Ff, v, pix) for v in xs]
        bits = dr.gather(Uu, mask, pix)
        d = [dr.gather(Ff, self.k_points, sq * 3 + k) - x[k] for k in range(3)]
        blocked = dr.neq(bits, bits)
        for b, i in enumerate(self.blockers):
            m = self._rows(self.k_inv, Uu(i), 12)
            xo = [m[4 * a] * x[0] + m[4 * a + 1] * x[1] + m[4 * a + 2] * x[2] + m[4 * a + 3] for a in range(3)]
            do = [m[4 * a] * d[0] + m[4 * a + 1] * d[1] + m[4 * a + 2] * d[2] for a in range(3)]
            if self.kind[i] == "sphere":
                s_ = dr.clamp(-dot(xo, do) / dr.maximum(dot(do, do), 1e-20), 0., 1.)
                c = [xo[a] + s_ * do[a] for a in range(3)]
                hit = dot(c, c) < 1 - 1e-5
            else:
                near, far = Ff(-math.inf), Ff(math.inf)
                for a in range(3):
                    safe = dr.select(dr.abs(do[a]) < 1e-20, 1e-20, do[a])
                    lo, hi = (-1 - xo[a]) / safe, (1 - xo[a]) / safe
                    near, far = dr.maximum(near, dr.minimum(lo, hi)), dr.minimum(far, dr.maximum(lo, hi))
                hit = (near < far - 1e-5) & (far > 1e-5) & (near < 1 - 1e-5)
            blocked |= hit & dr.neq(bits & (1 << b), 0)
        out = dr.zeros(Ii, n)
        dr.scatter_reduce(dr.ReduceOp.Add, out, dr.select(blocked, Ii(1), Ii(0)), pix)
        return out

    def render(self, tables, parts=False):
        res = self._k_first(_f32(tables))
        dr.eval(*res)
        res = [r.torch() for r in res]
        base, direct, mask = torch.stack(res[:3], 1), torch.stack(res[3:6], 1), res[6]
        m = torch.nonzero(mask)[:, 0]
        if len(m):
            vis = torch.ones(self.count, dtype=F32, device=mask.device)
            hits = self._k_shadow([_f32(v[m]) for v in res[7:10]], _u32(mask[m]))
            dr.eval(hits)
            vis[m] = 1 - hits.torch().to(F32) / self.S
            direct = direct * vis[:, None]
        a = self.aa
        fold = lambda v: v.view(self.height, a, self.width, a, 3).mean((1, 3))
        return [fold(base), fold(direct)] if parts else fold(base + direct)


def _f32(x):
    return Ff(x.to(F32).contiguous().reshape(-1))


def _u32(x):
    return Uu(dr.cuda.Int(x.to(torch.int32).contiguous().reshape(-1)))


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sub(a, b):
    return [a[k] - b[k] for k in range(3)]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def polygon(corners, x, n):
    """``polygon_projected`` for one point per lane (single precision): four corners (cyclic), the point, its normal."""
    V = [sub(c, x) for c in corners]
    h = [dot(v, n) for v in V]

    def term(a, b):
        c = cross(a, b)
        s = dr.sqrt(dot(c, c))
        return dot(c, n) * dr.atan2(s, dot(a, b)) / dr.maximum(s, 1e-30)

    total = Ff(0)
    E, N = [Ff(0)] * 3, [Ff(0)] * 3
    leaves, enters = False, False
    for k in range(4):
        a, b, ha, hb = V[k], V[(k + 1) % 4], h[k], h[(k + 1) % 4]
        up, upn = ha > -1e-6, hb > -1e-6
        den = ha - hb
        t = dr.clamp(ha / dr.select(dr.abs(den) < 1e-30, 1., den), 0., 1.)
        X = [a[q] + t * (b[q] - a[q]) for q in range(3)]
        A = [dr.select(up, a[q], X[q]) for q in range(3)]
        Bq = [dr.select(upn, b[q], X[q]) for q in range(3)]
        total += dr.select(up | upn, term(A, Bq), 0.)
        leave, enter = up & ~upn, ~up & upn
        E = [E[q] + dr.select(leave, X[q], 0.) for q in range(3)]
        N = [N[q] + dr.select(enter, X[q], 0.) for q in range(3)]
        leaves, enters = leaves | leave, enters | enter
    total += dr.select(leaves & enters, term(E, N), 0.)
    return dr.abs(total) / 2


# ---------------------------------------------------------------------------------------------------- path tracer
def sensor(fx, width, height):
    d = dict(S.scene_dict("primitive", fx.poses, fx.meshes, 256)["sensor"])
    d["film"] = dict(type="hdrfilm", width=width, height=height, rfilter=dict(type="box"))
    return mi.load_dict(d)


PASS = 16            # samples per pixel of one call: in Mitsuba 3.5.1 a call with more does not lower the noise in proportion


def path_traced(scene, sen, spp, seed, depth=BOUNCES + 1):
    """Mitsuba's path integrator in calls of at most PASS samples per pixel (independent seeds): image
    [height, width, 3] (numpy) and the seconds of the calls (kernels compiled before)."""
    integrator = mi.load_dict(dict(type="path", max_depth=depth, rr_depth=depth + 100))
    acc, done, seconds = None, 0, 0.
    while done < spp:
        n = min(PASS, spp - done)
        dr.sync_thread()
        t0 = time.perf_counter()
        img = mi.render(scene, sensor=sen, integrator=integrator, spp=n, seed=seed * 7919 + done)
        dr.eval(img)
        dr.sync_thread()
        seconds += time.perf_counter() - t0
        img = np.array(img, np.float32) * n
        acc = img if acc is None else acc + img
        done += n
    return acc / spp, seconds


def luminance(x):
    return x @ np.array([.2126, .7152, .0722], np.float32)


def error(img, ref):
    e = (luminance(img) - luminance(ref)) / luminance(ref).mean()
    return dict(rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))


def timed(f, repeat):
    out = []
    for _ in range(repeat):
        t0 = sync()
        f()
        dr.sync_thread()
        out.append(sync() - t0)
    return dict(median=float(np.median(out)), all=[round(x, 4) for x in out])


SETTINGS = {       # name -> eps, max_level, vis_level, r0, eps_r, max_r of the link relation (receiver elements of one level)
    "level2": (1., 6, 2, 2, 4., 2),
    "level1": (1., 6, 1, 1, 4., 1),
    "coarse": (2., 5, 1, 1, 4., 1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="folder for images (npz) and the json")
    ap.add_argument("--start", default="rest")
    ap.add_argument("--to", nargs="+", default=["cube_turn"])
    ap.add_argument("--settings", nargs="+", default=["level2", "level1", "coarse"])
    ap.add_argument("--sizes", nargs="+", default=["256x256", "1280x720", "1920x1080"])
    ap.add_argument("--aa", type=int, nargs="+", default=[1, 2], help="pixel samples a side of the fast path")
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--spp", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    ap.add_argument("--reference-spp", type=int, default=4096)
    ap.add_argument("--reference-sizes", nargs="+", default=["256x256", "1920x1080"])
    ap.add_argument("--keep", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128], help="path-traced sample counts whose images are stored")
    ap.add_argument("--keep-sizes", nargs="+", default=["256x256", "1920x1080"], help="sizes whose images are stored")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B.add_placements("test", 8, 145300)
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes]
    rows = []
    for target in a.to:
        # the path tracer and the reference at the target pose
        fx = S.Fixture("primitive", target, sizes=L.ARMS["P"][1], level=L.LEVEL, resolution=256, poses=L.POSES)
        traced, refs = {}, {}
        for s in sizes:
            name = f"{s[0]}x{s[1]}"
            sen = sensor(fx, *s)
            path_traced(fx.scene, sen, 1, 1)                                     # compile
            pt, save = {}, {}
            for spp in a.spp:
                runs = [path_traced(fx.scene, sen, spp, 7 + r) for r in range(3)]
                pt[spp] = dict(seconds=float(np.median([r[1] for r in runs])))
                save[f"pt_{spp}"] = runs[0][0]
            entry = dict(path_tracer=pt)
            if name in a.reference_sizes:
                ref, _ = path_traced(fx.scene, sen, a.reference_spp, 100003)
                again, _ = path_traced(fx.scene, sen, a.reference_spp // 4, 200003)
                refs[s] = ref
                entry["reference_noise"] = error(again, ref)["rmse"] / math.sqrt(5.)          # of the reference itself
                for spp in a.spp:
                    pt[spp].update(error(save[f"pt_{spp}"], ref))
                np.savez_compressed(out / f"{target}_{name}_reference.npz", reference=ref)
            if name in a.keep_sizes:
                np.savez_compressed(out / f"{target}_{name}_path_traced.npz", **{f"pt_{k}": save[f"pt_{k}"] for k in a.keep if f"pt_{k}" in save})
            traced[name] = entry
            print(target, name, json.dumps(entry), flush=True)
            del save
        del fx
        L.release()
        for setting in a.settings:
            v = SETTINGS[setting]
            cfg = dict(eps=v[0], max_level=v[1], vis_level=v[2], r0=v[3], eps_r=v[4], max_r=v[5])
            room = Room(a.start, cfg)
            cams = {(s, aa): KernelPixels(room, *s, aa=aa) for s in sizes for aa in a.aa}
            total, tables = room.state()
            for cam in cams.values():
                cam.render(tables)                                               # warm
            build_s = room.rel.seconds
            counts = room.move(target)
            row = dict(start=a.start, to=target, setting=setting, config=cfg, patches=room.P, entries=len(room.rel.row), build_s=build_s,
                       update_counts=counts, sizes={})
            times = dict(update=[], state=[], refresh=[])
            for k in range(2 * (a.repeat // 2 + 1)):                             # there and back: every pass is an edit
                pose = a.start if k % 2 == 0 else target
                t0 = sync()
                room.move(pose)
                t1 = sync()
                total, tables = room.state()
                t2 = sync()
                for cam in cams.values():
                    cam.refresh()
                t3 = sync()
                times["update"].append(t1 - t0), times["state"].append(t2 - t1), times["refresh"].append((t3 - t2) / len(cams))
            assert room.pose == target
            row["seconds"] = {k: dict(median=float(np.median(v)), all=[round(x, 4) for x in v]) for k, v in times.items()}
            row["relation_times"] = {k: round(v, 4) for k, v in room.rel.times.items()}
            for s in sizes:
                name = f"{s[0]}x{s[1]}"
                entry = {}
                for aa in a.aa:
                    cam = cams[(s, aa)]
                    e = dict(pixels_s=timed(lambda: cam.render(tables), a.repeat))
                    base, direct = (v.cpu().numpy() for v in cam.render(tables, parts=True))
                    image = base + direct
                    if s == sizes[0] and aa == a.aa[0]:                          # the tensor version of the pixel pass, as a check
                        plain = Pixels(room, *s, aa=aa)
                        e["pixels_tensor_s"] = timed(lambda: plain.render(tables), a.repeat)
                        e["pixels_tensor_difference"] = float(np.abs(plain.render(tables).cpu().numpy() - image).max())
                        del plain
                    if s in refs:
                        e["error"] = error(image, refs[s])
                    if name in a.keep_sizes:
                        np.savez_compressed(out / f"{target}_{name}_fast_{setting}_aa{aa}.npz", fast=image, direct=direct)
                    entry[f"aa{aa}"] = e
                row["sizes"][name] = entry
                print(target, setting, name, json.dumps(entry), flush=True)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "sizes"}), flush=True)
            del room, cams, tables, total
            L.release()
        (out / f"path_traced_{target}.json").write_text(json.dumps(traced, indent=1), encoding="utf8")
    (out / "fast_edit.json").write_text(json.dumps(dict(settings=SETTINGS, bounces=BOUNCES, samples_per_call=PASS, rows=rows), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
