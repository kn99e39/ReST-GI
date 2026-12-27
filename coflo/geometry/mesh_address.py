"""The carrier's address of hits on mesh surfaces, in a kernel.

``SurfaceCarrier.address_by_charts(surface, point, direction, prim)`` asks the chart of every mesh surface in turn (AtlasChart.locate): some dozens of tensor operations
a surface, whatever the number of hits. A scene of 53 meshes spent 0.3 s on every set of hits that way, the camera's read points and the arrivals of the
delta chains, in a frame whose kernels run a few milliseconds (WL150A). Here the charts of all mesh surfaces lie in one set of tables, and a kernel
(mesh_address.cu) finds the address of every hit that names its triangle, in the charts' own arithmetic. atlas.py stays the reference: the kernel follows the
path of its tables (_part, _triangle_patch, _coords_table, _frame_at) and, where they do not answer (a point off every piece, an interval where pieces
overlap in the chart, a chart without tables), its sweep over the pieces of the patch (_coords_sweep), first over those that the point's line meets, as the
tables list them, and over all where there is no such list. Handed back to it are triangles that lie in no chart, and the surfaces that are no meshes with
an atlas chart.

The same work is a function for other kernels (mesh_address.cuh, ``atlas::address``): one that traces a ray can address its hit where it stands,
without a second launch over records of the hits. ``MeshAddress.given_to(program)`` is the charts for such a program; what its function does not
answer (it says so) is the caller's to hand to ``SurfaceCarrier.address_by_charts``. For such kernels the carrier's rectangles are there as well
(``atlas::rectangle``, and ``atlas::located`` for either): ``MeshAddress.located`` is that function for records of hits. The call of a MeshAddress
itself leaves rectangles to the carrier, as it did.
"""

from pathlib import Path

import torch

from ..physical.cuda_kernel import Program
from .atlas import AtlasChart

DT = torch.float64
FLATS = 15              # mesh_address.cuh, R_IS ..: the numbers of a rectangle
WAYS = BY_TABLES, BY_INTERVAL, BY_PATCH = 0, 1, 2       # mesh_address.cuh: the ways to the section at a point
BASES = ("HAS", "TRI", "SPLIT", "CHART", "F", "F_N", "PATCH", "Y", "Y_N", "YP", "PIECE", "XA", "XA_N", "X", "X_N", "XB", "K", "P", "PIECES", "G", "SMOOTH", "TWO", "TRIANGLES", "FIRST")
# the tables of a chart by the kind of thing that their rows are, and how many numbers a row has
TABLES = dict(TRI=(("s_off", 1), ("s_cnt", 1)), SPLIT=(("tri_x", 9), ("tri_ab", 6), ("tri_chart", 1)), CHART=(("c_lo", 2), ("c_cell", 2), ("c_n", 2)), F=(("f_key", 1), ("f_patch", 1)),
              PATCH=(("p_swap", 1), ("p_amin", 1), ("p_amax", 1), ("p_off", 1), ("p_cnt", 1), ("x_off", 1), ("x_cnt", 1)), Y=(("y_key", 1), ("y_off", 1), ("y_cnt", 1)), YP=(("y_piece", 1),),
              PIECE=(("t_ab", 6), ("t_rho", 1), ("t_normal", 9), ("t_tangent", 9), ("t_geo", 3), ("t_da", 3), ("t_tri", 1)), XA=(("x_a", 1), ("x_ok", 1), ("x_T0", 1), ("x_T1", 1)), X=(("x_key", 1), ("x_pos", 1)),
              XB=(("x_B0", 1), ("x_B1", 1)))


class MeshAddress:
    """address(surface, point, direction, prim) of a carrier: the kernel for the hits on meshes whose charts have tables, the carrier's own way for the rest.
    ``answered``: of the hits of the last call, how many the kernel answered."""

    def __init__(self, carrier):
        self.car, dev = carrier, carrier.device
        charts = {i: chart for i, (chart, _) in carrier._charts.items() if isinstance(chart, AtlasChart) and chart.b_piece is not None}     # (its pieces lie patch by patch)
        self.surfaces = sorted(charts)
        if not self.surfaces or torch.device(dev).type != "cuda":
            self.program = None
            return
        self.program = Program(Path(__file__).with_suffix(".cu"))
        base = torch.zeros((len(carrier.specs), len(BASES)), dtype=torch.long)
        parts, at = {name: [] for kind in TABLES.values() for name, _ in kind}, dict.fromkeys(TABLES, 0)
        for i in self.surfaces:
            chart = charts[i]
            row = dict(HAS=1, K=chart._K, P=len(chart.p_cnt), PIECES=chart.pieces, G=chart.G, SMOOTH=int(bool(chart.smooth)), TWO=int(chart.two_sided), TRIANGLES=chart.triangles,
                       FIRST=int(carrier.face_base[carrier._surface_faces[i][0]]))
            for kind, tables in TABLES.items():
                row[kind] = at[kind]
                sizes = set()
                for name, width in tables:
                    if chart.x_key is None and (kind in ("XA", "X", "XB", "Y", "YP") or name in ("x_off", "x_cnt")):       # a chart without the tables of its sections: its sweep answers
                        rows = len(chart.p_cnt) if kind == "PATCH" else 0
                        parts[name].append(torch.zeros((rows, width), dtype=DT, device=dev))
                        sizes.add(rows)
                        continue
                    x = getattr(chart, name)
                    x = x.expand(len(chart.c_lo), 2) if name == "c_cell" and x.dim() < 2 else x          # (one size for both axes of a chart)
                    x = x.reshape(-1, width)
                    parts[name].append(x)
                    sizes.add(len(x))
                if len(sizes) != 1:
                    raise ValueError(f"the tables {[name for name, _ in tables]} of a chart have rows of {sorted(sizes)} things")
                at[kind] += sizes.pop()
                if f"{kind}_N" in BASES:
                    row[f"{kind}_N"] = len(parts[tables[0][0]][-1])
            base[i] = torch.tensor([row[name] for name in BASES])
        kinds = dict(s_off=torch.long, s_cnt=torch.long, tri_chart=torch.long, c_n=torch.long, f_key=torch.long, f_patch=torch.long, x_off=torch.long, x_cnt=torch.long, y_key=torch.long, y_off=torch.long,
                     y_cnt=torch.long, y_piece=torch.long, x_key=torch.long, x_pos=torch.long, p_off=torch.long, p_cnt=torch.long, t_tri=torch.long, p_swap=torch.bool, x_ok=torch.bool)
        tables = {name: torch.cat([torch.zeros((1, x[0].shape[1]), dtype=x[0].dtype, device=dev), *(y.to(dev) for y in x)])[1 if sum(map(len, x)) else 0:].to(kinds.get(name, DT)).contiguous()
                  for name, x in parts.items()}                 # (a table without rows keeps one, so that it has a place)
        flat = torch.zeros((len(carrier.specs), FLATS), dtype=DT)
        self.flats = [i for i, spec in enumerate(carrier.specs) if spec.kind == "rect"]
        for i in self.flats:
            faces = carrier._surface_faces[i]                   # its front, and its back if it has two sides
            _, _, o, eu, ev, nu, nv = carrier._faces[faces[0]]
            flat[i] = torch.tensor([1., len(faces) > 1, nu, nv, carrier.face_base[faces[0]], carrier.face_base[faces[-1]], *o.tolist(), *eu.tolist(), *ev.tolist()], dtype=DT)
        self._members = dict(base=base.to(dev).contiguous(), flat=flat.to(dev).contiguous(), nz=int(carrier.nz), nphi=int(carrier.nphi), **tables)
        self.given, self._given = self.program.struct("MeshCharts", pose=None, **self._members), {}
        self._rest = torch.stack([carrier._charts[i][1].cpu() for i in self.surfaces])                   # from the rest frames to the frames that the poses move
        self._revision, self.answered = None, 0

    def given_to(self, program):
        """The charts at the carrier's present poses for a program that includes mesh_address.cuh: its MeshCharts. Ask again after an edit of the poses (the
        structure is the same one, brought up to date)."""
        if program not in self._given:
            self._given[program] = program.struct("MeshCharts", pose=None, **self._members)
            self._revision = None
        self._pose()
        return self._given[program]

    def _pose(self):
        car = self.car
        if self._revision != car.pose_revision:
            pose = torch.zeros((len(car.specs), 2, 4, 4), dtype=DT)
            pose[self.surfaces, 0] = torch.stack([car.world[i][0] for i in self.surfaces]) @ self._rest
            pose[self.surfaces, 1] = torch.linalg.inv(pose[self.surfaces, 0])
            for i in self.flats:
                pose[i, 0], pose[i, 1] = car.world[i]
            pose = pose[:, :, :3].contiguous().to(car.device, non_blocking=True)
            for given in (self.given, *self._given.values()):
                given.set(pose=pose)
            self._revision = car.pose_revision

    def __call__(self, surface, point, direction, prim):
        car, n, dev = self.car, len(surface), surface.device
        self._pose()
        patch, bins = (torch.empty(n, dtype=torch.long, device=dev) for _ in range(2))
        q, cosine, done = torch.empty((n, 4), dtype=DT, device=dev), torch.empty(n, dtype=DT, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        self.program.address(n, self.given, surface.to(torch.int32).contiguous(), prim.to(torch.int32).contiguous(), point.to(DT).contiguous(), direction.to(DT).contiguous(), patch, bins, q, cosine, done)
        rows = torch.nonzero(~done)[:, 0]                       # (waits for the kernel)
        self.answered = n - len(rows)
        if len(rows):
            patch[rows], bins[rows], q[rows], cosine[rows] = car.address_by_charts(surface[rows], point[rows], direction[rows], prim[rows])
        return patch, bins, q, cosine

    def by(self, first, surface, point, direction, prim):
        """The addresses that the kernel finds when it starts with the way number ``first`` (WAYS; an earlier one would answer most hits): (patch, bins, q, way [n], the
        way that answered, -1 for a hit that is left to the carrier). For comparing the ways."""
        n, dev = len(surface), surface.device
        self._pose()
        patch, bins = (torch.zeros(n, dtype=torch.long, device=dev) for _ in range(2))
        q, way = torch.zeros((n, 4), dtype=DT, device=dev), torch.empty(n, dtype=torch.int32, device=dev)
        self.program.address_by(n, self.given, int(first), surface.to(torch.int32).contiguous(), prim.to(torch.int32).contiguous(), point.to(DT).contiguous(), direction.to(DT).contiguous(), patch, bins, q, way)
        return patch, bins, q, way

    def located(self, surface, point, direction, prim):
        """The addresses of hits, the carrier's rectangles among them, by the kernel alone: (patch, bins, q, cosine, done); where ``done`` is False the hit is
        left to ``SurfaceCarrier.address_by_charts`` and the other values mean nothing."""
        n, dev = len(surface), surface.device
        self._pose()
        patch, bins = (torch.empty(n, dtype=torch.long, device=dev) for _ in range(2))
        q, cosine, done = torch.empty((n, 4), dtype=DT, device=dev), torch.empty(n, dtype=DT, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        self.program.locate(n, self.given, surface.to(torch.int32).contiguous(), prim.to(torch.int32).contiguous(), point.to(DT).contiguous(), direction.to(DT).contiguous(), patch, bins, q, cosine, done)
        return patch, bins, q, cosine, done


def mesh_address(carrier):
    """The MeshAddress of a carrier, kept with it; None where it has no chart with tables or does not live on a GPU."""
    kept = carrier.__dict__
    if "_mesh_address" not in kept:
        made = MeshAddress(carrier)
        kept["_mesh_address"] = made if made.program is not None else None
    return kept["_mesh_address"]
