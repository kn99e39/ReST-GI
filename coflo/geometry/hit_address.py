"""The carrier's address of what a ray meets, in single precision.

``mesh_address`` finds the address of any point of a surface in the charts' own arithmetic, which is double: some 650 operations a hit. A GPU for displays does a double operation at a sixty-fourth of the
rate of a single one (RTX 5080), and so the addresses of the camera's hits took 1.5 of the 2.7 ms of its launch at a million samples (Dining Room, 512 x 512 pixels with 4 samples each; the rays themselves 0.4). A
ray that has just met a triangle knows more than a point: the triangle, and the weights of its corners. From there to the address the charts' tables are linear, piece by piece:

  the place in the chart    is a linear function of the weights, for every part of a triangle (AtlasChart splits a few triangles). It is held in cells of the chart
  the patch                 belongs to the part and the cell: a table of the cells in the part's box, in place of a search among sorted keys
  the place on the patch    is counted from the patch's own corner from here on, so that single precision is as good as the patch is large
  u                         the way along the patch's sweep
  v                         the weighted length of the line of constant u before the point: up to its piece, from the table of the piece and the span of u (AtlasChart._sections), and within the piece
  the direction's bin       from the normals and tangents at the corners of the piece

The tables are those of the charts, sorted for this: what is asked together lies together, and nothing is searched but the span of u, from a guess that is right most of the time. They are made for the triangles of one
scene for kernels (coflo.physical.scene_kernel), whose numbers the hits give, and hold no pose: the kernel turns the frames by the motion of the shape.

    address = hit_address(scene, carrier)               # kept with the carrier
    address.given_to(program)                           # HitCharts, for a program that includes hit_address.cuh: atlas::met(..)

What these tables leave to ``atlas::located`` (met returns false): surfaces without a chart with tables, triangles in no chart, spans in which the pieces of a patch lie over each other in the chart (2 % of them
in the Dining Room, met by 41 of a million hits), pieces without an area. The addresses are those of mesh_address within the rounding of single precision; a point on the line between two patches can come out on either.
"""

from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program
from .atlas import AtlasChart
from .mesh_address import mesh_address

DT = torch.float64
SQUARE = ((-1., -1., 0.), (1., -1., 0.), (1., 1., 0.), (-1., 1., 0.)), ((0, 1, 2), (0, 2, 3))        # a rectangle of the scene for kernels: its corners in its own frame, its triangles
SAME = 1e-5             # how far the corners of a triangle may be from those of the chart's, by the size of the surface
BOX = 1 << 24           # cells in the boxes of the parts of a surface, at most


def _bits(*columns):
    """[n, len(columns)] int32: floats and integers side by side, each as its 32 bits."""
    return torch.stack([(c.to(torch.float32).contiguous().view(torch.int32) if c.is_floating_point() else c.to(torch.int32)) for c in columns], 1)


def _by_corners(f):
    """[n, k, 3]: what a function of a triangle that is linear, given at the corners [n, 3, k], is by 1 and the weights of the second and third corner."""
    return torch.stack((f[:, 0], f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]), 2)


class _Tables:
    """The rows of all surfaces, one behind the other."""

    NAMES = dict(inside=(6, torch.float32), part=(8, torch.int32), cell=(1, torch.int32), spot=(12, torch.int32), piece=(12, torch.int32), corner=(20, torch.float32), span=(4, torch.int32), near=(1, torch.int32),
                 before=(2, torch.float32))

    def __init__(self, device):
        self.device, self.rows, self.at = device, {k: [] for k in self.NAMES}, dict.fromkeys(self.NAMES, 0)

    def take(self, **rows):
        for name, x in rows.items():
            width, kind = self.NAMES[name]
            x = x.reshape(-1, width).to(self.device, kind)
            self.rows[name].append(x)
            self.at[name] += len(x)

    def all(self):
        return {name: torch.cat([torch.zeros((0, width), dtype=kind, device=self.device), *self.rows[name], torch.zeros((1, width), dtype=kind, device=self.device)]).contiguous()       # (never empty)
                for name, (width, kind) in self.NAMES.items()}


class HitAddress:
    """The tables (see the module text) of the surfaces of a carrier that are shapes of a KernelScene. surfaces: those that they answer for."""

    def __init__(self, scene, carrier):
        address, parts, self.surfaces = mesh_address(carrier), scene.parts, []
        dev, out = carrier.device, _Tables(carrier.device)
        split = torch.zeros((int(parts.first_face[-1]), 2), dtype=torch.int32, device=dev)
        for shape, name in enumerate(scene.shape_ids):
            i = carrier.index.get(name, -1)
            if i < 0:
                continue
            spec, rows = carrier.specs[i], slice(int(parts.first_face[shape]), int(parts.first_face[shape + 1]))
            loaded = torch.as_tensor(spec.to_world, dtype=DT).reshape(4, 4).cpu()
            if spec.kind == "rect":
                made = self._rectangle(out, carrier, i, loaded)
            elif address is not None and i in address.surfaces and i not in address.untabled:
                chart, rest = carrier._charts[i]
                corners = torch.as_tensor(np.asarray(spec.mesh.vertices, np.float64).reshape(-1, 3)[np.asarray(spec.mesh.faces, np.int64).reshape(-1, 3)], dtype=DT)
                back = torch.linalg.inv(rest.cpu())
                made = self._chart(out, chart, (corners @ back[:3, :3].T + back[:3, 3]).to(dev), (loaded @ rest.cpu())[:3, :3].to(dev), int(carrier.face_base[carrier._surface_faces[i][0]]))
            else:
                continue
            if made is not None:
                split[rows] = made
                self.surfaces.append(i)
        self._members = dict(split=split.contiguous(), nz=int(carrier.nz), nphi=int(carrier.nphi), **out.all())
        self._given = {}

    def given_to(self, program):
        if program not in self._given:
            self._given[program] = program.struct("HitCharts", **self._members)
        return self._given[program]

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in self._members.values() if torch.is_tensor(x))

    @staticmethod
    def _rectangle(out, carrier, i, loaded):
        """A rectangle of the carrier, whose patches are the cells of a grid: two triangles, one part each."""
        faces, dev = carrier._surface_faces[i], carrier.device
        _, _, o, eu, ev, nu, nv = carrier._faces[faces[0]]
        o, eu, ev = (torch.as_tensor(x, dtype=DT).cpu() for x in (o, eu, ev))
        q = torch.tensor(SQUARE[0], dtype=DT)[torch.tensor(SQUARE[1])] - o                      # [2, 3, 3]
        y = torch.stack(((q @ eu) / (eu @ eu) * nu, (q @ ev) / (ev @ ev) * nv), 2)               # [2 triangles, 3 corners, 2]
        turn = loaded[:3, :3]
        n = torch.linalg.inv(turn).T @ torch.linalg.cross(eu, ev)
        n = n / torch.linalg.norm(n)
        t = turn @ eu
        t = t - (t @ n) * n
        frame = torch.cat((n.repeat(3), (t / torch.linalg.norm(t)).repeat(3), torch.zeros(2, dtype=DT)))
        iu, iv = (x.reshape(-1) for x in torch.meshgrid(torch.arange(nu), torch.arange(nv), indexing="ij"))
        one, none, many = torch.ones(nu * nv, dtype=DT), torch.zeros(nu * nv, dtype=torch.int32), nu * nv
        other = carrier.face_base[faces[-1]] - carrier.face_base[faces[0]]                       # (0: one side)
        by, box, first = _by_corners(y), torch.full((2,), nu | nv << 16, dtype=torch.int32), torch.full((2,), out.at["cell"], dtype=torch.int32)
        rows = torch.arange(2) + out.at["part"]
        cells, spots = torch.arange(many) + out.at["spot"], _bits(0 * one, 0 * one, one, one, carrier.face_base[faces[0]] + iu + nu * iv, none + out.at["corner"], none, one, none, none, none + int(other), none)
        out.take(inside=torch.tensor([[0., 1., 0., 0., 0., 1.]] * 2), part=_bits(by[:, 0, 0], by[:, 0, 1], by[:, 0, 2], first, by[:, 1, 0], by[:, 1, 1], by[:, 1, 2], box), cell=cells, spot=spots, corner=frame,
                 piece=torch.zeros((1, 12), dtype=torch.int32))                                   # (the frames lie as the pieces do, row by row)
        return torch.stack((rows, torch.ones(2, dtype=torch.long)), 1).to(dev, torch.int32)

    @staticmethod
    def _chart(out, chart, corners, turn, first_patch):
        """A mesh in an atlas chart with tables. corners [triangles, 3, 3]: of its triangles in the chart's frame; turn: from there to where the shape was loaded."""
        assert isinstance(chart, AtlasChart)
        dev, G, source = corners.device, len(chart.p_cnt), chart.tri_source
        x, tx, tp = corners[source], chart.tri_x.view(-1, 3, 3), chart.tri_ab.view(-1, 3, 2)
        whole = chart.s_cnt[source] == 1
        if bool(whole.any()) and float((tx[whole] - x[whole]).abs().max()) > SAME * float(corners.abs().max()):
            return None                                         # (other corners than the chart's, or in another order)
        # the weights of a part's corners at the corners of its triangle [parts, 3, 2], and the place in the chart there, in cells
        e1, e2, d = tx[:, 1] - tx[:, 0], tx[:, 2] - tx[:, 0], x - tx[:, :1]
        d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        b1, b2, den = (d * e1[:, None]).sum(2), (d * e2[:, None]).sum(2), d11 * d22 - d12 * d12
        p = torch.stack((d22[:, None] * b1 - d12[:, None] * b2, d11[:, None] * b2 - d12[:, None] * b1), 2) / den.clamp_min(1e-300)[:, None, None]
        p[whole] = torch.tensor([[0., 0.], [1., 0.], [0., 1.]], dtype=DT, device=dev)
        inside = _by_corners(p).reshape(-1, 6)
        inside[(den <= 0) | (chart.tri_chart < 0)] = torch.tensor([-1e30, 0, 0, 0, 0, 0], dtype=DT, device=dev)
        c, c_cell = chart.tri_chart.clamp_min(0), chart.c_cell.expand(len(chart.c_lo), 2) if chart.c_cell.dim() < 2 else chart.c_cell
        y = (tp[:, :1] + p[:, :, :1] * (tp[:, 1:2] - tp[:, :1]) + p[:, :, 1:] * (tp[:, 2:] - tp[:, :1]) - chart.c_lo[c][:, None]) / c_cell[c][:, None]
        # the cells that a part touches: a box of them
        of, rest = torch.div(chart.f_key, chart._K, rounding_mode="floor"), chart.f_key % chart._K
        n1 = chart.c_n[c[of], 1]
        cell = torch.stack((torch.div(rest, n1, rounding_mode="floor"), rest % n1), 1)
        ends = lambda how, fill: torch.full((len(c), 2), fill, dtype=torch.long, device=dev).scatter_reduce_(0, of[:, None].expand(-1, 2), cell, how, include_self=True)
        low, high = ends("amin", 1 << 40), ends("amax", -1)
        size = torch.where((high < 0) | (chart.tri_chart < 0)[:, None], 0, high - low + 1)
        low = torch.where(size > 0, low, 0)
        room = size[:, 0] * size[:, 1]
        if int(room.sum()) > BOX or int(size.max()) > 0x7fff:
            return None
        begins = torch.cumsum(room, 0) - room
        # what a part has in a cell: one patch, and pieces of it
        g = chart.f_patch
        swap, at, ch = chart.p_swap[g].long(), torch.arange(len(g), device=dev), c[of]
        g_of_piece = chart.t_patch
        b_low = torch.full((G,), torch.inf, dtype=DT, device=dev).scatter_reduce_(0, g_of_piece, chart.t_ab[:, (1, 3, 5)].amin(1), "amin")
        corner = chart.c_lo[ch] + cell * c_cell[ch]
        key = of * G + g
        found = torch.searchsorted(chart.y_key, key).clamp_max(len(chart.y_key) - 1)
        spans, there = chart.x_cnt[g] - 1, chart.y_key[found] == key
        there &= (spans > 0) & (chart.y_cnt[found] < 1 << 15)
        cells = torch.full((int(room.sum()),), -1, dtype=torch.long, device=dev)
        cells[begins[of] + (cell[:, 0] - low[of, 0]) * size[of, 1] + cell[:, 1] - low[of, 1]] = torch.where(there, at + out.at["spot"], -1)
        length = (chart.p_amax - chart.p_amin).clamp_min(1e-300)
        none = torch.zeros(len(g), dtype=torch.int32, device=dev)
        spot = _bits(corner[at, swap] - chart.p_amin[g], corner[at, 1 - swap] - b_low[g], c_cell[ch, swap], c_cell[ch, 1 - swap],
                     first_patch + g, chart.y_off[found] + out.at["piece"], chart.y_cnt[found] | swap << 16, 1 / length[g],
                     chart.x_off[g] + out.at["span"], spans, none + (G if chart.two_sided else 0), none)
        by = _by_corners(y - low[:, None])
        part = _bits(by[:, 0, 0], by[:, 0, 1], by[:, 0, 2], begins + out.at["cell"], by[:, 1, 0], by[:, 1, 1], by[:, 1, 2], size[:, 0] | size[:, 1] << 16)
        # the pieces in the order of the parts, and their entries piece after piece
        k = chart.y_piece
        gk = g_of_piece[k]
        ab = chart.t_ab[k] - torch.stack((chart.p_amin[gk], b_low[gk]), 1).repeat(1, 3)
        span, j = torch.div(chart.x_key, chart.pieces, rounding_mode="floor"), chart.x_key % chart.pieces
        order = torch.argsort(j * len(chart.x_a) + span)
        span, j = span[order], j[order]
        count = torch.bincount(j, minlength=chart.pieces)
        entry = torch.cumsum(count, 0) - count
        some = entry.clamp_max(len(span) - 1)
        first, last = span[some], span[(entry + count - 1).clamp(0, len(span) - 1)]
        count = torch.where(last - first + 1 == count, count, 0)                                  # (a piece crosses the spans from its first vertex to its last)
        none = torch.zeros(len(k), dtype=torch.int32, device=dev)
        piece = _bits(*ab[:, :4].T, ab[:, 4], ab[:, 5], chart.t_rho[k], none, first[k] - chart.x_off[gk], entry[k] + out.at["before"], count[k], none)
        before = torch.stack((chart.x_B0, chart.x_B1), 1)[chart.x_pos[order]]
        flat = chart.t_geo[k][:, None].expand(-1, 3, -1)
        normal = chart.t_normal[k].view(-1, 3, 3) if chart.smooth else flat
        normal = torch.where(torch.isfinite(normal).all(2, keepdim=True), normal, flat)
        frames = torch.cat(((normal @ turn.T).reshape(-1, 9), (chart.t_tangent[k].view(-1, 3, 3) @ turn.T).reshape(-1, 9), torch.zeros((len(k), 2), dtype=DT, device=dev)), 1)
        # the spans of every patch, and which of them a place along the patch is in
        gx = torch.repeat_interleave(torch.arange(G, device=dev), chart.x_cnt)
        local = torch.arange(len(gx), device=dev) - chart.x_off[gx]
        a = chart.x_a - chart.p_amin[gx]
        wide = torch.zeros_like(a)
        wide[:-1] = a[1:] - a[:-1]
        inner = local < chart.x_cnt[gx] - 1
        ok = chart.x_ok & inner & (wide > 0)
        spans = _bits(a, torch.where(ok, 1 / torch.where(ok, wide, 1.), 0.), chart.x_T0, chart.x_T1)
        many = (chart.x_cnt[gx] - 1).clamp_min(1)
        near = torch.searchsorted(gx + .5 * a / length[gx], gx + .5 * local / many, right=True) - 1 - chart.x_off[gx]
        near = torch.minimum(near.clamp_min(0), many - 1)
        parts = torch.stack((chart.s_off + out.at["part"], chart.s_cnt), 1).to(torch.int32)
        if out.at["corner"] != out.at["piece"]:
            raise RuntimeError("the frames of the pieces do not lie as the pieces do")
        out.take(inside=inside, part=part, cell=cells, spot=spot, piece=piece, corner=frames, span=spans, near=near, before=before)
        return parts


def hit_address(scene, carrier):
    """The HitAddress of a carrier in a KernelScene, kept with the carrier for as long as the scene has the same triangles."""
    kept = carrier.__dict__.get("_hit_address")
    if kept is None or kept[0] is not scene.parts:
        kept = carrier.__dict__["_hit_address"] = scene.parts, HitAddress(scene, carrier)
    return kept[1]


def program():
    """The kernel of the module: the addresses of hits that are given (for comparisons)."""
    return Program(Path(__file__).with_suffix(".cu"))


def met(scene, carrier, prim, weights, direction):
    """(patch, bins, q [n, 4], done) of hits by ``atlas::met``: prim [n]: their triangles as the scene counts them; weights [n, 2]: of the second and third corner; direction [n, 3]: unit, away from the surface.
    done: where it answered."""
    n, run, dev, real = len(prim), program(), carrier.device, lambda x: x.to(torch.float32).contiguous()
    scene.follow()
    patch, bins = (torch.full((n,), -1, dtype=torch.int32, device=dev) for _ in range(2))
    q, done = torch.zeros((n, 4), dtype=torch.float32, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
    run.met(n, hit_address(scene, carrier).given_to(run), scene.parts.members["owner"], scene.pose, prim.to(torch.int32).contiguous(), real(weights), real(direction), patch, bins, q, done)
    return patch.long(), bins.long(), q, done
