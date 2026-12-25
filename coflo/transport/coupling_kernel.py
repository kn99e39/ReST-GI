"""C on split states in kernels: incident += C outgoing, one lane an entry of the link relation.

What an entry does is written down in ``coflo.transport.link_coupling``: the radiance of the sender's cell towards the
receiver, times the receiver's area, projected solid angle and the entry's coefficient, lands on the receiver's cell and,
where the receiver keeps the direction, on the part of its direction bin that the footprint covers. On tensors each of
these steps is a pass over all entries (or over the ones of a kind, which have to be sorted out first). Here a lane reads its
entry (48 bytes), reads the few nodes of the outgoing state it needs and adds to the few nodes it reaches:

  sender     without direction   its cell's radiance: the mean over the cell from a small table (cells wider than the node
                                 spacing), else the state's bilinear value at the cell's centre
             with direction      the same, times the bilinear stencil of the direction in its bin (4 or 16 nodes)
  receiver   without direction   the cell
             with direction      the cell, and of the 7 x 7 direction nodes those that the footprint's box touches

Before the entries the outgoing state is brought to this form, after them the flux on the cells goes to the spatial nodes that
the cells cover. Both are one matrix a patch on its spatial nodes or cells, the same for every direction (kernel ``mix``). The
matrices hold what belongs to the surfaces (areas, node volumes, the hats' means over cells) and to the covered parts of
patches (coflo.transport.exposure). They are made when one of these changes, that is once for all couplings of a build
(``_tables``); a coupling itself is three launches, or six where patches keep the direction.

The kernels are CUDA C++ (coupling_kernel.cu, coflo.physical.cuda_kernel). The dense states' path of LinkCoupling computes the
same on tensors and is what the tests compare with.
"""

from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program, on_host, upload
from .link_coupling import _first_cell, cell_means, chart_cell_means, node_mass_ratio
from .split_states import NOBODY, flat_radiance


def entry_rows(rel):
    """[entries, 12] int32: a relation's entries as KernelLinkRelation holds them."""
    data = getattr(rel, "data", None)
    if data is not None:
        return data[:rel.count]
    whole = torch.stack([getattr(rel, k).to(torch.int32) for k in ("row", "col", "cell", "sender")] + [torch.zeros_like(rel.cell)], 1)
    return torch.cat((whole, torch.cat((rel.coef[:, None], rel.ang), 1).contiguous().view(torch.int32)), 1)


class _Mix:
    """target[to[k], b, r] = sum_c matrix[which[k], r, c] source[of[k], b, c], for every number a node or cell holds. matrix [m, rows,
    cols]; which: per job, -1 for zeros (None: one matrix for all, or job k takes matrix k where there are ``jobs`` of them); of, to:
    rows of the two states (None: k)."""

    def __init__(self, program, matrix, jobs, bins, numbers, which=None, of=None, to=None):
        index = lambda x: None if x is None else x.to(torch.int32).contiguous()
        if which is None and len(matrix) != 1:
            which = torch.arange(jobs, device=matrix.device)
        self.kernel, self.lanes = program.mix, jobs * bins * matrix.shape[1] * (numbers if numbers < 32 else -(-numbers // 32) * 32)
        self.data = program.struct("Mix", matrix=matrix.float().contiguous(), rows=matrix.shape[1], cols=matrix.shape[2], bins=bins, numbers=numbers,
                                   which=index(which), of=index(of), to=index(to))

    def __call__(self, source, target, add=False):
        self.kernel(self.lanes, self.data.set(source=source, target=target, add=int(add)))
        self.data.set(source=None, target=None)                     # (a state is large: it must not be held)


class SplitCoupling:
    def __init__(self, coupling, split, incident=(7, 7), outgoing=(5, 11)):
        self.coupling, self.split, self.nodes_in, self.nodes_out = coupling, split, incident, outgoing
        car, dev, (S, A) = coupling.car, coupling.car.device, outgoing
        flat, full = split.flat_patches, split.full_patches
        self.program = Program(Path(__file__).with_suffix(".cu"))
        self.slots = split.slots
        axis = lambda n: torch.tensor([2. if k in (0, n - 1) else 1. for k in range(n)], device=dev) * (n - 1)
        self.weighted = getattr(car, "node_mass", lambda size: None)(S) is not None                  # charts whose density varies
        self.place = (axis(S)[:, None] * axis(S)[None]).reshape(1, -1).expand(len(full), -1).contiguous()     # 1 / volume of the nodes
        if self.weighted:
            self.place = self.place * node_mass_ratio(car, S)[full][:, :, None].expand(-1, -1, S).reshape(len(full), S * S)
        # the outgoing state at the nodes and in the cells wider than the node spacing: flat patches [n, S^2 + wide, S^2], full ones,
        # which are read at the nodes as they are, [1 or n, wide, S^2]
        self.levels = [l for l in range(8) if (1 << l) < S - 1]
        self.wide, means = _first_cell(len(self.levels)), self._means(self.levels, S)
        self.per = flat_radiance(car, flat, S).float()                                               # radiance per flux [n, S^2]
        self.flat_sent = torch.cat((torch.diag_embed(self.per), self._own(means, flat) * self.per[:, None]), 1)
        self.full_sent = self._own(means, full) * (self.place if self.weighted else self.place[:1])[:, None]
        self.data = self.program.struct("Coupling", NP=car.NP, NB=car.NB, S=S, A=A, Ai=incident[1], sends=self.slots, area=car.patch_area.float(),
                                        projected=car.bin_projected.float(), levels=len(self.levels), wide_cells=self.wide,
                                        at_angle=(axis(A)[:, None] * axis(A)[None]).contiguous(), at_place=self.place)
        self._kept, self._spread = {}, {}

    def _means(self, levels, n):
        """[1 or NP, cells, n^2]: the means of the hats over the cells of these levels."""
        car = self.coupling.car
        if not self.weighted:
            return torch.cat([cell_means(l, n, car.device).view(-1, n * n) for l in levels])[None]
        return torch.cat([chart_cell_means(car, l, n).view(car.NP, -1, n * n) for l in levels], 1)

    @staticmethod
    def _own(table, patches):
        """The rows of a table of the charts for these patches (one row for all on uniform charts)."""
        return table if len(table) == 1 else table[patches]

    # ------------------------------------------------------------------------------------------------ what a cover makes of it
    def _tables(self, rel, ex, unread):
        """What a coupling needs besides the states, for the present covered parts of patches (ex) and the patches that receive nothing
        (unread): the steps before and after the entries, and where the entries land."""
        version, kept = (None if ex is None else ex.version), self._kept.get(id(unread))
        if kept is None or kept["of"][0] is not rel or kept["of"][1] is not unread or kept["version"] != version:
            sent = next((k["sent"] for k in self._kept.values() if k["version"] == version), None)
            self._kept = {k: v for k, v in self._kept.items() if v["version"] == version}
            self._kept[id(unread)] = kept = dict(of=(rel, unread), version=version, sent=self._sent(ex) if sent is None else sent)
            kept.update(self._received(rel, ex, unread))
        return kept

    def _parts(self, ex, full):
        """Rows of the full (or flat) patches with a covered part, and their rows in the exposure."""
        on = np.flatnonzero((ex.rows >= 0) & (on_host(self.split.flat) != full))
        return upload(on_host(self.split.row)[on], torch.long), upload(ex.rows[on], torch.long)

    def _sent(self, ex):
        """The steps before the entries. On a patch with a covered part the state is first that of the exposed part of its nodes
        (Exposure.operator), and a cell's mean is taken over its exposed part."""
        car, n, m, S, A = self.coupling.car, len(self.split.flat_patches), len(self.split.full_patches), self.nodes_out[0], self.nodes_out[1]
        flat, full, which, own, bare = self.flat_sent, self.full_sent, None, torch.full((m,), -1, dtype=torch.int32, device=car.device), None
        if ex is not None:
            exposed = ex.operator(self.nodes_in[0], S)
            means = torch.cat([ex.cell_means(l, S) for l in self.levels], 1)
            at, row = self._parts(ex, False)
            if len(at):
                nodes = self.per[at][:, :, None] * exposed[row]
                flat = flat.clone()
                flat[at] = torch.cat((nodes, means[row] @ nodes), 1)
            at, row = self._parts(ex, True)
            if len(at):
                which = torch.zeros(m, dtype=torch.int32, device=car.device) if len(full) == 1 else torch.arange(m, dtype=torch.int32, device=car.device)
                own[at] = torch.arange(len(at), dtype=torch.int32, device=car.device)
                which[at] = len(full) + own[at]
                full = torch.cat((full, (means[row] * self.place[at][:, None]) @ exposed[row]))
                bare = _Mix(self.program, exposed[row], len(at), car.NB, A * A * 3, of=at), len(at)
        return dict(flat=_Mix(self.program, flat, n, 1, 3) if n else None, full=_Mix(self.program, full, m, car.NB, A * A * 3, which=which) if m else None,
                    own=own, bare=bare)

    def _received(self, rel, ex, unread):
        """Where the entries land and the steps after them. Cells are counted per patch (per direction bin of a full patch), level
        after level; patches with a covered part have elements of finer levels (LinkRelation, cover_level). A covered part takes
        no flux. Unread patches receive nothing."""
        car, NB, dev = self.coupling.car, self.coupling.car.NB, self.coupling.car.device
        S, A = self.nodes_in
        low = max(rel.r0, rel.max_r, rel.vis_level)
        few, many = _first_cell(low + 1), _first_cell(low + rel.cover_level + 1)
        if many not in self._spread:
            self._spread[many] = self._means(range(low + rel.cover_level + 1), S).mT                 # [1 or NP, S^2, many]
        spread = self._spread[many]
        exposed = None if ex is None else torch.cat([ex.cell_means(l, S) for l in range(low + rel.cover_level + 1)], 1).mT
        cover = np.full(car.NP, -1, np.int32) if ex is None else ex.rows

        def matrices(patches, cells):
            """(matrices, which) of these patches (on the host): the charts' own, then those of the patches with a covered part."""
            own, rows = self._own(spread, upload(patches, torch.long) if len(spread) > 1 else None)[:, :, :cells], cover[patches]
            which, on = np.zeros(len(patches), np.int32) if len(own) == 1 else np.arange(len(patches), dtype=np.int32), np.flatnonzero(rows >= 0)
            if len(on):
                which[on] = len(own) + np.arange(len(on))
                own = torch.cat((own, exposed[upload(rows[on], torch.long)][:, :, :cells]))
            return dict(matrix=own, which=upload(which, torch.int32))

        out = dict(takes=self.slots if unread is None else torch.where(unread, NOBODY, self.slots).to(torch.int32), many=many, flat=None, full=[], base=None, span=None, idle=None)
        flat, full = on_host(self.split.flat_patches), on_host(self.split.full_patches)
        if len(flat):
            out["flat"] = _Mix(self.program, jobs=len(flat), bins=1, numbers=3, **matrices(flat, many))
        if len(full):
            fine = np.zeros(len(full), bool) if ex is None or not rel.cover_level else ex.counts[full] > 0
            takes = np.ones(len(full), bool) if unread is None else ~on_host(unread)[full]
            plain, covered, idle = map(np.flatnonzero, (~fine & takes, fine & takes, ~takes))
            base, first = np.zeros(len(full), np.int32), 0                                           # (cells)
            for rows, cells in ((plain, few), (covered, many)):
                if len(rows):
                    base[rows] = first + np.arange(len(rows)) * cells * NB
                    out["full"].append((first * A * A * 3, _Mix(self.program, jobs=len(rows), bins=NB, numbers=A * A * 3, to=upload(rows, torch.int32), **matrices(full[rows], cells))))
                    first += len(rows) * cells * NB
            out.update(span=upload(np.where(fine, many, few), torch.int32), base=upload(base, torch.int32), numbers=first * A * A * 3)
            if len(idle):
                out["idle"] = _Mix(self.program, torch.zeros((1, S * S, 1), device=dev), len(idle), NB, A * A * 3, which=upload(np.full(len(idle), -1), torch.int32),
                                   to=upload(idle, torch.int32))
        return out

    # ------------------------------------------------------------------------------------------------ the coupling
    def apply(self, outgoing, incident, unread=None, over=False):
        """incident += C outgoing (over: = in place of +=, whatever it holds). unread: [NP] bool, patches on which the result is
        not used; they receive nothing."""
        C, split, NB, dev = self.coupling, self.split, self.coupling.car.NB, self.coupling.car.device
        rel, ex = C.rel, C._exposed()
        rows = entry_rows(rel)
        if not len(rows):
            if over:
                incident.values.zero_()
            return incident
        t, (S, A) = self._tables(rel, ex, unread), self.nodes_out
        sent, n, m = t["sent"], len(split.flat_patches), len(split.full_patches)
        new = lambda *size: torch.empty(size, dtype=torch.float32, device=dev)
        flat = wide = bare = onto_flat = onto_full = None
        if n:
            flat, onto_flat = new(n, S * S + self.wide, 3), torch.zeros((n, t["many"], 3), dtype=torch.float32, device=dev)
            sent["flat"](outgoing.flat, flat)
        if m:
            wide, onto_full = new(m, NB, self.wide, A * A, 3), torch.zeros(t["numbers"], dtype=torch.float32, device=dev)
            sent["full"](outgoing.full.values, wide)
            if sent["bare"] is not None:
                step, count = sent["bare"]
                bare = new(count, NB, S * S, A * A, 3)
                step(outgoing.full.values, bare)
        self.data.set(rows=rows, inside=int(rel.car is C.car), takes=t["takes"], flat=flat, wide=wide, values=outgoing.full.values if m else None, bare=bare,
                      own=sent["own"], many=t["many"], base=t["base"], span=t["span"], onto_flat=onto_flat, onto_full=onto_full)
        self.program.apply(len(rows), self.data)
        self.data.set(rows=None, flat=None, wide=None, values=None, bare=None, onto_flat=None, onto_full=None)
        if n:
            t["flat"](onto_flat, incident.flat, add=not over)
        for first, step in t["full"]:
            step(onto_full[first:], incident.full.values, add=not over)
        if over and t["idle"] is not None:
            t["idle"](incident.full.values, incident.full.values)
        return incident
