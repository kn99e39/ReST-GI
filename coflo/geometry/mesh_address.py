"""The carrier's address of hits on mesh surfaces, in a kernel.

``SurfaceCarrier.address_by_charts(surface, point, direction, prim)`` asks the chart of every mesh surface in turn (AtlasChart.locate): some dozens of tensor operations
a surface, whatever the number of hits. A scene of 53 meshes spent 0.3 s on every set of hits that way, the camera's read points and the arrivals of the
delta chains, in a frame whose kernels run a few milliseconds (WL150A). Here the charts of all mesh surfaces lie in one set of tables, and a kernel
(mesh_address.cu) finds the address of every hit that names its triangle, in the charts' own arithmetic. atlas.py stays the reference: the kernel follows the
path of its tables (_part, _triangle_patch, _coords_table, _frame_at) and, where they do not answer (a point off every piece, an interval where pieces
overlap in the chart, a chart without tables), its sweep over the pieces of the patch (_coords_sweep), first over those that the point's line meets, as the
tables list them, and over all where there is no such list. Handed back to it are triangles that lie in no chart, patches of more than SWEEP pieces that have
to be swept whole, and the surfaces that are no meshes with an atlas chart.

What a launch may cost. A hit that the tables answer costs the same whatever the mesh: four million take 7 ms. A sweep over a patch costs by its pieces: a chart
without tables (AtlasChart.SECTION_ENTRIES: one mesh of 320,000 triangles in 300 patches has none) has every hit swept, and a thousand of them held the device for
57 ms there, the time of the lane with a patch of 14,736 pieces. So a lane sweeps SWEEP pieces at most, and where there is a chart without tables a launch takes
no more hits than go through STEPS pieces together, on the patches with the most. Kernels of other modules, whose launches are sized by what else they do, are not
given such charts at all (``given_to``): they leave these hits to the carrier, whose address() is this module again.

The same work is a function for other kernels (mesh_address.cuh, ``atlas::address``): one that traces a ray can address its hit where it stands,
without a second launch over records of the hits. ``MeshAddress.given_to(program)`` is the charts for such a program; what its function does not
answer (it says so) is the caller's to hand to ``SurfaceCarrier.address_by_charts``. For such kernels the carrier's rectangles are there as well
(``atlas::rectangle``, and ``atlas::located`` for either): ``MeshAddress.located`` is that function for records of hits. The call of a MeshAddress
itself leaves rectangles to the carrier, as it did.
"""

from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program
from .affine import inverse
from .atlas import AtlasChart

DT = torch.float64
FLATS = 15              # mesh_address.cuh, R_IS ..: the numbers of a rectangle
WAYS = BY_TABLES, BY_INTERVAL, BY_PATCH = 0, 1, 2       # mesh_address.cuh: the ways to the section at a point
SWEEP = 2048            # pieces of a patch that a lane goes through one by one, at most (8 ms, by the 57 ms of 14,736)
STEPS = 1 << 25         # .. that the lanes of a launch go through together, where a chart has no tables (24 ms, by 1.4e9 a second)
LAUNCH = 1 << 22        # hits of a launch, at most
BASES = ("HAS", "TRI", "SPLIT", "CHART", "F", "F_N", "PATCH", "Y", "Y_N", "YP", "PIECE", "XA", "XA_N", "X", "X_N", "XB", "K", "P", "PIECES", "G", "SMOOTH", "TWO", "TRIANGLES", "FIRST")
# the tables of a chart by the kind of thing that their rows are, and how many numbers a row has
TABLES = dict(TRI=(("s_off", 1), ("s_cnt", 1)), SPLIT=(("tri_x", 9), ("tri_ab", 6), ("tri_chart", 1)), CHART=(("c_lo", 2), ("c_cell", 2), ("c_n", 2)), F=(("f_key", 1), ("f_patch", 1)),
              PATCH=(("p_swap", 1), ("p_amin", 1), ("p_amax", 1), ("p_off", 1), ("p_cnt", 1), ("x_off", 1), ("x_cnt", 1)), Y=(("y_key", 1), ("y_off", 1), ("y_cnt", 1)), YP=(("y_piece", 1),),
              PIECE=(("t_ab", 6), ("t_rho", 1), ("t_normal", 9), ("t_tangent", 9), ("t_geo", 3), ("t_da", 3), ("t_tri", 1)), XA=(("x_a", 1), ("x_ok", 1), ("x_T0", 1), ("x_T1", 1)), X=(("x_key", 1), ("x_pos", 1)),
              XB=(("x_B0", 1), ("x_B1", 1)))


class MeshAddress:
    """address(surface, point, direction, prim) of a carrier: the kernel for the hits on meshes in atlas charts, the carrier's own way for the rest.
    ``answered``: of the hits of the last call, how many the kernel answered; surfaces: the meshes in atlas charts, untabled: those of them whose charts have no tables;
    launch: hits of a launch."""

    def __init__(self, carrier):
        self.car, dev = carrier, carrier.device
        charts = {i: chart for i, (chart, _) in carrier._charts.items() if isinstance(chart, AtlasChart) and chart.b_piece is not None}     # (its pieces lie patch by patch)
        self.surfaces = sorted(charts)
        self.untabled = [i for i in self.surfaces if charts[i].x_key is None]
        self.launch = min(LAUNCH, max(1, STEPS // min(SWEEP, max(int(charts[i].p_cnt.max()) for i in self.untabled)))) if self.untabled else LAUNCH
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
        self._members = dict(base=base.to(dev).contiguous(), flat=flat.to(dev).contiguous(), nz=int(carrier.nz), nphi=int(carrier.nphi), sweep=SWEEP, **tables)
        self._tabled = self._members["base"]                    # what other kernels are given: a chart without tables is none for them
        if self.untabled:
            self._tabled = self._tabled.clone()
            self._tabled[self.untabled, BASES.index("HAS")] = 0
        self.given, self._given = self.program.struct("MeshCharts", pose=None, **self._members), {}
        self._rest = torch.stack([carrier._charts[i][1].cpu() for i in self.surfaces])                   # from the rest frames to the frames that the poses move
        self._revision, self._there, self.answered = None, None, 0
        self._poses, self._taken = torch.zeros((len(carrier.specs), 2, 3, 4), dtype=DT), -1                  # on the host: from the rest frames to the world, and back; the last of the carrier's edits in them (SurfaceCarrier.standing)
        self._surfaces = np.array(list(self.surfaces), dtype=np.int64)

    def given_to(self, program):
        """The charts at the carrier's present poses for a program that includes mesh_address.cuh: its MeshCharts. Ask again after an edit of the poses (the
        structure is the same one, brought up to date). Hits on the surfaces ``untabled`` are left to the carrier by it (see the module text)."""
        if program not in self._given:
            self._given[program] = program.struct("MeshCharts", pose=self._there, **dict(self._members, base=self._tabled))
        self._pose()
        return self._given[program]

    def follow(self):
        """Brings the poses to the device, for every ``given_to``."""
        self._pose()

    def _pose(self):
        car = self.car
        if self._revision != car.pose_revision:
            pose, (to_world, stamp) = self._poses.numpy(), car.standing()
            new, self._taken = stamp > self._taken, stamp.max(initial=0)                                # (what has not moved stands where it stood)
            moved = np.flatnonzero(new[self._surfaces])
            if len(moved):
                at, there = self._surfaces[moved], to_world[self._surfaces[moved]] @ self._rest.numpy()[moved]
                pose[at, 0], pose[at, 1] = there[:, :3], inverse(there)[:, :3]
            for i in self.flats:
                if new[i]:
                    pose[i, 0], pose[i, 1] = (m[:3].numpy() for m in car.world[i])
            pose = self._poses.to(car.device, non_blocking=True)
            self._there = pose
            for given in (self.given, *self._given.values()):
                given.set(pose=pose)
            self._revision = car.pose_revision

    def _run(self, kernel, surface, point, direction, prim, out, *first):
        """A kernel of the module over records of hits, ``launch`` of them at a time; out: the tensors it fills, a row a hit."""
        self._pose()
        given = surface.to(torch.int32).contiguous(), prim.to(torch.int32).contiguous(), point.to(DT).contiguous(), direction.to(DT).contiguous()
        for s in range(0, len(surface), self.launch):
            rows = slice(s, s + self.launch)
            kernel(len(given[0][rows]), self.given, *first, *(x[rows] for x in given), *(x[rows] for x in out))
        return out

    def __call__(self, surface, point, direction, prim):
        car, n = self.car, len(surface)
        patch, bins, q, cosine, done = self.located(surface, point, direction, prim, self.program.address)
        rows = torch.nonzero(~done)[:, 0]                       # (waits for the kernel)
        self.answered = n - len(rows)
        if len(rows):
            patch[rows], bins[rows], q[rows], cosine[rows] = car.address_by_charts(surface[rows], point[rows], direction[rows], prim[rows])
        return patch, bins, q, cosine

    def by(self, first, surface, point, direction, prim):
        """The addresses that the kernel finds when it starts with the way number ``first`` (WAYS; an earlier one would answer most hits): (patch, bins, q, way [n], the
        way that answered, -1 for a hit that is left to the carrier). For comparing the ways."""
        n, dev = len(surface), surface.device
        patch, bins = (torch.zeros(n, dtype=torch.long, device=dev) for _ in range(2))
        return self._run(self.program.address_by, surface, point, direction, prim, (patch, bins, torch.zeros((n, 4), dtype=DT, device=dev), torch.empty(n, dtype=torch.int32, device=dev)), int(first))

    def located(self, surface, point, direction, prim, kernel=None):
        """The addresses of hits, the carrier's rectangles among them, by the kernel alone: (patch, bins, q, cosine, done); where ``done`` is False the hit is
        left to ``SurfaceCarrier.address_by_charts`` and the other values mean nothing. kernel: another one of the module with these results (default: ``locate``)."""
        n, dev = len(surface), surface.device
        patch, bins = (torch.empty(n, dtype=torch.long, device=dev) for _ in range(2))
        q, cosine, done = torch.empty((n, 4), dtype=DT, device=dev), torch.empty(n, dtype=DT, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        return self._run(kernel or self.program.locate, surface, point, direction, prim, (patch, bins, q, cosine, done))


def mesh_address(carrier):
    """The MeshAddress of a carrier, kept with it; None where it has no chart with tables or does not live on a GPU."""
    kept = carrier.__dict__
    if "_mesh_address" not in kept:
        made = MeshAddress(carrier)
        kept["_mesh_address"] = made if made.program is not None else None
    return kept["_mesh_address"]
