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

A lobed patch holds the numbers of its response in place of directions (coflo.transport.lobes). As a sender, what it sends towards the receiver is the sum
over the numbers that the direction takes light from, some tens to some hundreds (``near``). Most entries leave a cell wider than the node spacing, and a patch
has few of these: what Columns send from them is written down for all direction nodes before (``table``), and an entry reads four of those. As a receiver the
patch first takes the light on its cells by direction, in a buffer whose order is that of the product with the operator's directions, and that product brings it
to the numbers.

Before the entries the outgoing state is brought to this form, after them the flux on the cells goes to the spatial nodes that
the cells cover. Both are one matrix a patch on its spatial nodes or cells, the same for every direction or number (kernel ``mix``;
Weigh for the lobed patches). The matrices hold what belongs to the surfaces (areas, node volumes, the hats' means over cells) and to
the covered parts of patches (coflo.transport.exposure). They are made when one of these changes, that is once for all couplings of a
build (``_tables``, ``_leaving``).

The kernels are CUDA C++ (coupling_kernel.cu, coflo.physical.cuda_kernel). The dense states' path of LinkCoupling computes the
same on tensors and is what the tests compare with.
"""

from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program, on_host, upload
from .link_coupling import _first_cell, cell_means, chart_cell_means, node_mass_ratio
from .lobes import Columns, Mirror, Senders, Weigh
from .split_states import NOBODY, flat_radiance, run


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


class _Leaving:
    """How the lobed patches send, without those on which the state holds nothing (``dark``, [NP] bool or None): the parts of the state that are read, the lists of
    their operators (``senders``, None without any), and where the numbers of every patch lie. It holds no pose and nothing of a cover."""

    def __init__(self, split, dark, places, program):
        """places: nodes and cells of a patch that are read, the wide cells last."""
        lobed, index = on_host(split.lobed_patches), lambda x: upload(x, torch.int32)
        lit = np.ones(len(lobed), dtype=bool) if dark is None else ~on_host(dark)[lobed]
        self.sends = split.slots if dark is None else torch.where(dark, NOBODY, split.slots).to(torch.int32)
        self.parts, self.size, self.lines, held = [], 0, 0, []                  # parts: (part, its number, its rows, their lobed patches)
        for k, part in enumerate(split.parts):
            on = np.flatnonzero(lit[part.at])
            if len(on):
                size, line = places * part.op.stride, np.full(len(on), -1)
                if isinstance(part.op, Columns):
                    line = self.lines + np.arange(len(on))
                    self.lines += len(on)
                held.append(np.stack((part.at[on], np.full(len(on), len(self.parts)), self.size + np.arange(len(on)) * size, line, np.full(len(on), part.op.stride))))
                self.size += len(on) * size
                self.parts.append((part, k, run(on), upload(part.at[on], torch.long)))
        self.data, self.senders = dict(holds=None, part=None, stride=None, begins=None, line=None), None
        if held:
            held = np.concatenate(held, 1)
            held = held[:, np.argsort(held[0], kind="stable")]
            self.data = dict(holds=index(np.concatenate(([0], np.cumsum(np.bincount(held[0], minlength=len(lobed)))))), part=index(held[1]), begins=upload(held[2], torch.int64), line=index(held[3]),
                             stride=index(held[4]))
            self.senders = Senders([part.op for part, *_ in self.parts], program).data


class SplitCoupling:
    def __init__(self, coupling, split, incident=(7, 7), outgoing=(5, 11)):
        self.coupling, self.split, self.nodes_in, self.nodes_out = coupling, split, incident, outgoing
        car, dev, (S, A) = coupling.car, coupling.car.device, outgoing
        flat, full, lobed = split.flat_patches, split.full_patches, split.lobed_patches
        self.program = Program(Path(__file__).with_suffix(".cu"))
        self.slots = split.slots
        axis = lambda n: torch.tensor([2. if k in (0, n - 1) else 1. for k in range(n)], device=dev) * (n - 1)
        self.weighted = getattr(car, "node_mass", lambda size: None)(S) is not None                  # charts whose density varies
        volume = (axis(S)[:, None] * axis(S)[None]).reshape(1, -1)                                   # 1 / volume of the nodes
        place = lambda patches: volume * node_mass_ratio(car, S)[patches][:, :, None].expand(-1, -1, S).reshape(len(patches), S * S) if self.weighted else volume
        self.place = place(full).expand(len(full), -1).contiguous()
        # the outgoing state at the nodes and in the cells wider than the node spacing: flat patches [n, S^2 + wide, S^2], full ones,
        # which are read at the nodes as they are, [1 or n, wide, S^2], lobed ones [1 or n, S^2 + wide, S^2]
        self.levels = [l for l in range(8) if (1 << l) < S - 1]
        self.wide, means = _first_cell(len(self.levels)), self._means(self.levels, S)
        self.per = flat_radiance(car, flat, S).float()                                               # radiance per flux [n, S^2]
        self.flat_sent = torch.cat((torch.diag_embed(self.per), self._own(means, flat) * self.per[:, None]), 1)
        self.full_sent = self._own(means, full) * (self.place if self.weighted else self.place[:1])[:, None]
        self.lobe_place = place(lobed)
        self.lobe_sent = torch.cat((torch.diag_embed(self.lobe_place), self._own(means, lobed) * self.lobe_place[:, None]), 1)
        self.data = self.program.struct("Coupling", NP=car.NP, NB=car.NB, NPHI=car.nphi, S=S, A=A, Ai=incident[1], wholes=len(full), area=car.patch_area.float(),
                                        projected=car.bin_projected.float(), levels=len(self.levels), wide_cells=self.wide,
                                        at_angle=(axis(A)[:, None] * axis(A)[None]).contiguous(), at_place=self.place, inner=car.NB * incident[1] ** 2)
        self.nobody = self.program.struct("Senders", **dict.fromkeys(("lobes", "first", "of", "share", "sends", "waves", "circle")), sectors=car.nphi, A=A)       # (no lobed patch)
        self._kept, self._spread, self._left, self._steps = {}, {}, {}, {}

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

    def _leaving(self, sent, dark):
        """(_Leaving for the patches on which the state is known to hold nothing, the Weigh of every part of the state from its nodes to the places
        that are read)."""
        kept = self._left.get(id(dark))
        if kept is None or kept[0] is not dark:
            kept = self._left[id(dark)] = (dark, _Leaving(self.split, dark, self.lobe_sent.shape[1], self.program))
        out, (matrix, which) = kept[1], sent["lobed"]
        if self._steps.get("of") is not matrix:
            self._steps = dict(of=matrix)
        if id(dark) not in self._steps:
            self._steps[id(dark)] = [Weigh(matrix.expand(len(at), -1, -1) if which is None else matrix[which[at]], of=of) for _, _, of, at in out.parts]
        return out, self._steps[id(dark)]

    def _parts(self, ex, patches):
        """Rows among these patches of the ones with a covered part, and their rows in the exposure."""
        rows = ex.rows[on_host(patches)]
        on = np.flatnonzero(rows >= 0)
        return upload(on, torch.long), upload(rows[on], torch.long)

    def _sent(self, ex):
        """The steps before the entries. On a patch with a covered part the state is first that of the exposed part of its nodes
        (Exposure.operator), and a cell's mean is taken over its exposed part."""
        car, S, A, split = self.coupling.car, self.nodes_out[0], self.nodes_out[1], self.split
        n, m, dev = len(split.flat_patches), len(split.full_patches), car.device
        flat, full, which, own, bare = self.flat_sent, self.full_sent, None, torch.full((m,), -1, dtype=torch.int32, device=dev), None
        lobed, whose = self.lobe_sent, None if len(self.lobe_sent) == 1 else torch.arange(len(split.lobed_patches), device=dev)
        if ex is not None:
            exposed = ex.operator(self.nodes_in[0], S)
            means = torch.cat([ex.cell_means(l, S) for l in self.levels], 1)
            at, row = self._parts(ex, split.flat_patches)
            if len(at):
                nodes = self.per[at][:, :, None] * exposed[row]
                flat = flat.clone()
                flat[at] = torch.cat((nodes, means[row] @ nodes), 1)
            at, row = self._parts(ex, split.full_patches)
            if len(at):
                which = torch.zeros(m, dtype=torch.int32, device=dev) if len(full) == 1 else torch.arange(m, dtype=torch.int32, device=dev)
                own[at] = torch.arange(len(at), dtype=torch.int32, device=dev)
                which[at] = len(full) + own[at]
                full = torch.cat((full, (means[row] * self.place[at][:, None]) @ exposed[row]))
                bare = _Mix(self.program, exposed[row], len(at), car.NB, A * A * 3, of=at), len(at)
            at, row = self._parts(ex, split.lobed_patches)
            if len(at):
                nodes = self._own(self.lobe_place, at)[:, :, None] * exposed[row]
                whose = torch.zeros(len(split.lobed_patches), dtype=torch.long, device=dev) if whose is None else whose
                whose[at] = len(lobed) + torch.arange(len(at), device=dev)
                lobed = torch.cat((lobed, torch.cat((nodes, means[row] @ nodes), 1)))
        return dict(flat=_Mix(self.program, flat, n, 1, 3) if n else None, full=_Mix(self.program, full, m, car.NB, A * A * 3, which=which) if m else None,
                    own=own, bare=bare, lobed=(lobed, whose))

    def _received(self, rel, ex, unread):
        """Where the entries land and the steps after them. Cells are counted per patch (per direction bin of a full patch, per direction node of a
        lobed one), level after level; patches with a covered part have elements of finer levels (LinkRelation, cover_level). A covered part takes
        no flux. Unread patches receive nothing."""
        car, NB, dev, split = self.coupling.car, self.coupling.car.NB, self.coupling.car.device, self.split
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

        out = dict(takes=self.slots if unread is None else torch.where(unread, NOBODY, self.slots).to(torch.int32), many=many, flat=None, full=[], base=None, span=None, idle=[], lobed=[])
        flat, full, lobed = (on_host(k) for k in (split.flat_patches, split.full_patches, split.lobed_patches))
        if len(flat):
            out["flat"] = _Mix(self.program, jobs=len(flat), bins=1, numbers=3, **matrices(flat, many))
        others = np.concatenate((full, lobed))
        fine = np.zeros(len(others), bool) if ex is None or not rel.cover_level else ex.counts[others] > 0
        takes = np.ones(len(others), bool) if unread is None else ~on_host(unread)[others]
        base, m = np.zeros(len(others), np.int32), len(full)

        def places(rows, first):
            """The cells of these patches (their numbers among the others), [(rows of the patches with ``cells`` cells, cells, first cell)]; the next one."""
            groups = []
            for some, cells in ((rows[~fine[rows]], few), (rows[fine[rows]], many)):
                if len(some):
                    groups.append((some, cells, first))
                    base[some] = first + np.arange(len(some)) * cells
                    first += len(some) * cells
            return groups, first
        groups, cells = places(np.flatnonzero(takes[:m]), 0)
        for rows, size, first in groups:
            out["full"].append((first * NB * A * A * 3, _Mix(self.program, jobs=len(rows), bins=NB, numbers=A * A * 3, to=upload(rows, torch.int32), **matrices(full[rows], size))))
        out["numbers"] = cells * NB * A * A * 3
        idle = np.flatnonzero(~takes[:m])
        if len(idle):
            out["idle"].append((None, run(idle)))
        base[:m] *= NB                                                                               # (cells of the direction bins)
        groups, cells = places(m + np.flatnonzero(takes[m:]), 0)
        out["lobed_numbers"] = cells * NB * A * A * 3
        for k, part in enumerate(split.parts):                                                       # (part, where its patches lie, how many, cells, their rows there, the step)
            for rows, size, first in groups:
                here = np.full(len(others), -1)
                here[rows] = np.arange(len(rows))
                on = np.flatnonzero(here[m + part.at] >= 0)
                if len(on):
                    there, whose = here[m + part.at[on]], matrices(lobed[part.at[on]], size)
                    direct = isinstance(part.op, Mirror)                                             # its numbers are the direction nodes
                    out["lobed"].append((k, first * NB * A * A * 3, len(rows), size, None if direct else run(there), Weigh(whose["matrix"][whose["which"].long()], of=run(there) if direct else None, to=run(on))))
            idle = np.flatnonzero(~takes[m + part.at])
            if len(idle):
                out["idle"].append((k, run(idle)))
        if len(others):
            out.update(span=upload(np.where(fine, many, few), torch.int32), base=upload(base, torch.int32))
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
        t, (S, A), inner = self._tables(rel, ex, unread), self.nodes_out, NB * self.nodes_in[1] ** 2
        sent, n, m = t["sent"], len(split.flat_patches), len(split.full_patches)
        new, zeros = (lambda *size: make(size, dtype=torch.float32, device=dev) for make in (torch.empty, torch.zeros))
        flat = wide = bare = onto_flat = onto_full = onto_lobed = None
        leaving, senders = dict(sends=split.slots, holds=None, part=None, stride=None, begins=None, line=None, numbers=None, table=None), None
        if n:
            flat, onto_flat = new(n, S * S + self.wide, 3), zeros(n, t["many"], 3)
            sent["flat"](outgoing.flat, flat)
        if m:
            wide, onto_full = new(m, NB, self.wide, A * A, 3), zeros(t["numbers"])
            sent["full"](outgoing.full.values, wide)
            if sent["bare"] is not None:
                step, count = sent["bare"]
                bare = new(count, NB, S * S, A * A, 3)
                step(outgoing.full.values, bare)
        if split.parts:
            more, senders = self._lobes(sent, outgoing)
            leaving.update(more)
            onto_lobed = zeros(t["lobed_numbers"])
        self.data.set(rows=rows, inside=int(rel.car is C.car), takes=t["takes"], flat=flat, wide=wide, values=outgoing.full.values if m else None, bare=bare,
                      own=sent["own"], many=t["many"], base=t["base"], span=t["span"], onto_flat=onto_flat, onto_full=onto_full, onto_lobed=onto_lobed, **leaving)
        self.program.apply(len(rows), self.data, self.nobody if senders is None else senders)
        self.data.set(rows=None, flat=None, wide=None, values=None, bare=None, onto_flat=None, onto_full=None, onto_lobed=None, numbers=None, table=None)
        del flat, wide, bare, leaving
        if n:
            t["flat"](onto_flat, incident.flat, add=not over)
        for first, step in t["full"]:
            step(onto_full[first:], incident.full.values, add=not over)
        for k, first, count, cells, some, weigh in t["lobed"]:
            light = onto_lobed[first:first + count * inner * cells * 3].view(count, inner, cells, 3)
            weigh(light if some is None else split.parts[k].op.encode(light[some]), incident.held[k], add=not over)
        for k, some in t["idle"] if over else ():
            (incident.full.values.view(m, -1) if k is None else incident.held[k])[some] = 0
        return incident

    def _lobes(self, sent, outgoing):
        """What the kernel reads of the lobed patches: the numbers of their parts at the places that are read, and what those with few numbers send from the wide
        cells; and the lists of their operators."""
        out, weighs = self._leaving(sent, outgoing.dark)
        places, A, NB, first, line = self.lobe_sent.shape[1], self.nodes_out[1], self.coupling.car.NB, 0, 0
        new = lambda *size: torch.empty(size, dtype=torch.float32, device=self.coupling.car.device)
        numbers, table = new(out.size * 4), new(out.lines, NB, self.wide, A * A, 3)
        for (part, k, *_), weigh in zip(out.parts, weighs):
            size, n = weigh.jobs * places * part.op.stride * 4, weigh.jobs
            held = part.op.arranged(weigh, outgoing.held[k], numbers[first:first + size].view(n, places, part.op.stride, 4))
            first += size
            if isinstance(part.op, Columns):
                part.op.table(held[:, :, places - self.wide:].contiguous(), table[line:line + n], radiance=True)
                line += n
        return dict(out.data, sends=out.sends, numbers=numbers, table=table), out.senders
