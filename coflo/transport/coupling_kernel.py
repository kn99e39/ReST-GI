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
has few of these: what Columns send from them is written down for all direction nodes before (``table``), and an entry reads four of those. At the nodes the
numbers of Columns are laid out place after place for the reader (``arranged``); those of a Mirror, which are direction nodes, are read in the state where it lies,
four nodes of a number next to each other (the copy for the reader was 1 GB for the 688 mirrors of the Dining Room). As a receiver the patch first takes the
light on its cells by direction, and a product brings it to the numbers. Where the operator's columns are waves in azimuth, the light lies sector after sector, a
product over the sectors gives its waves, and the columns take those of their frequency (``_layout``; 12.0 ms -> 2.2 + 2 ms for the 1,614 such patches there).

The entries lie where the relation's updates put them. Those that go through the numbers of a lobed sender take most of the time, and less than half of it when the
lanes beside them read the same sender: they are listed sender after sender whenever the relation has changed (a counting sort in two launches) and done by lanes of
their own; the other entries are done where they lie (Dining Room, 10 M entries, 1.4 to 1.8 M of this kind: 12.3 and 20.0 ms for the two couplings of a build as the
entries lie, 7.6 and 8.2 with these last and by sender; WL150B).

What the light of an entry looks like on its receiver matters to who looks at the receiver from close by. ``fans`` (LinkCoupling.apply, ``seen``): on a curved patch the light of an entry goes to
the 4 x 4 cells of the second level as the segments of its link say that it lies there (coflo.transport.links_kernels, ``fans``), and not evenly to its whole element: a jug that is lit from one side
is dark on the other, though both are one patch. An entry would give to sixteen cells at a time that the entries beside it give to as well; so what it brings is written down, and the entries, listed
receiver after receiver (in the same launches as those by their sender), are added up cell by cell (kernel ``lie``). On a patch without direction the cells take the light itself. A lobed patch has its light by direction, thousands of numbers a cell: there the light of
all directions together is gathered twice, as it lies and evenly, and the numbers of every node are taken by the ratio of the two. What a lobe does with the directions is then that of the
whole element, as before; how much light there is goes with the place.

Before the entries the outgoing state is brought to this form, after them the flux on the cells goes to the spatial nodes that
the cells cover. Both are one matrix a patch on its spatial nodes or cells, the same for every direction or number (kernel ``mix``;
Weigh for the lobed patches). The matrices hold what belongs to the surfaces (areas, node volumes, the hats' means over cells) and to
the covered parts of patches (coflo.transport.exposure). Those of the surfaces are made once. After a change of the exposure the
matrices of the patches whose covered part is another one are written, and nothing else (``_tables``, ``_cover``, ``_leaving``).

The kernels are CUDA C++ (coupling_kernel.cu, coflo.physical.cuda_kernel). The dense states' path of LinkCoupling computes the
same on tensors and is what the tests compare with.
"""

from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program, on_host, upload
from .link_coupling import _first_cell, cell_means, chart_cell_means, node_mass_ratio
from .lobes import Columns, Mirror, Senders, Weigh, sector_waves
from .lobes import program as lobe_program
from .split_states import NOBODY, Later, flat_radiance, run

RUN, TILE = 128, 16                     # coupling_kernel.cu: the entries that a lane of ``lie`` adds up; the directions that one of ``fall`` does


def entry_rows(rel):
    """[entries, 12] int32: a relation's entries as KernelLinkRelation holds them."""
    data = getattr(rel, "data", None)
    if data is not None:
        return data[:rel.wide if hasattr(rel, "wide") else rel.count]              # (rows without an entry behind them: ClusterRelation.settle)
    whole = torch.stack([getattr(rel, k).to(torch.int32) for k in ("row", "col", "cell", "sender")] + [torch.zeros_like(rel.cell)], 1)
    return torch.cat((whole, torch.cat((rel.coef[:, None], rel.ang), 1).contiguous().view(torch.int32)), 1)


def _stamps(ex):
    """Of every patch the version of an Exposure (ex.version) that its covered part is from, on the host; None where the exposure does not tell. Its own array on the host
    is taken where it is there: reading ``stamp`` from the device waits for all the work that was sent before, and the device then stands still while the matrices of the
    cover are prepared."""
    since = getattr(ex, "_since", None)
    if isinstance(since, np.ndarray):
        return since.copy()
    since = getattr(ex, "stamp", None)
    return None if since is None else since.cpu().numpy()


class _Lists:
    """Lists of numbers of the host that go to the device in one copy: take() them all, send(), and then each is what [] gives for the answer of its take()."""

    def __init__(self):
        self.parts, self.size, self.data = [], 0, None

    def take(self, x):
        x = np.ascontiguousarray(x, dtype=np.int32)
        self.parts.append(x.reshape(-1))
        self.size += x.size
        return slice(self.size - x.size, self.size), x.shape

    def send(self):
        self.data = upload(np.concatenate(self.parts), torch.int32) if self.size else None
        return self

    def __getitem__(self, taken):
        at, shape = taken
        return None if at.start == at.stop else self.data[at].view(shape)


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
                                   which=index(which), of=index(of), to=index(to), covered=None, stride=0)

    def __call__(self, source, target, add=False):
        self.kernel(self.lanes, self.data.set(source=source, target=target, add=int(add)))
        self.data.set(source=None, target=None)                     # (a state is large: it must not be held)


class _Covered(_Mix):
    """A _Mix of patches: it holds the surfaces' own matrices ``own`` [1 or patches, rows, cells] and takes, for the patches that have a covered part now, those of the exposed part from a table of
    all these (``rows_of``, ``cover``). patches: on the host."""

    def __init__(self, program, own, patches, cells, **how):
        self.patches, self.cells, self.covered = patches, cells, False
        self.which = np.zeros(len(patches), np.int32) if len(own) == 1 else np.arange(len(patches), dtype=np.int32)
        super().__init__(program, own, len(patches), which=upload(self.which, torch.int32), **how)

    def rows_of(self, rows):
        """Which matrix every patch takes, on the host, for ``cover``: rows [NP]: the row of a patch in the table, -1 where it has no covered part (None: no patch has any). None: all take what they took."""
        on = np.zeros(0, np.int64) if rows is None else np.flatnonzero(rows[self.patches] >= 0)
        if not len(on) and not self.covered:
            return None
        which, self.covered = self.which.copy(), len(on) > 0
        which[on] = -2 - rows[self.patches[on]] if len(on) else 0
        return which

    def cover(self, which, table):
        """which: of rows_of, on the device (None: as before); table [.., rows, at least cells] (None: no patch has a covered part)."""
        if which is not None:
            self.data.set(which=which)
        self.data.set(covered=table, stride=0 if table is None else table.shape[-1])


class _Leaving:
    """How the lobed patches send, without those on which the state holds nothing (``dark``, [NP] bool or None): the parts of the state that are read, the lists of
    their operators (``senders``, None without any), and where the numbers of every patch lie. It holds no pose and nothing of a cover."""

    def __init__(self, split, dark, places, wide, program, lean=False):
        """places: nodes and cells of a patch that are read, the ``wide`` cells last. Of the parts whose numbers are direction nodes (Mirror) the wide cells alone are
        written down for the reader: at the nodes it reads the state where it lies (``direct``). lean: so it does with all lobes, and what Columns send from the wide cells is not tabled: for few entries."""
        lobed, index = on_host(split.lobed_patches), lambda x: upload(x, torch.int32)
        lit = np.ones(len(lobed), dtype=bool) if dark is None else ~on_host(dark)[lobed]
        self.sends = split.slots if dark is None else torch.where(dark, NOBODY, split.slots).to(torch.int32)
        self.parts, self.size, self.lines, held = [], 0, 0, []                  # parts: (part, its number, its rows, their lobed patches on the device and on the host, the rows on the host)
        self.direct, ops = [], []                                               # of every one of ``parts``: whether its numbers at the nodes are read in the state; the operators of all of them
        for k, part in enumerate(split.parts):
            on = np.flatnonzero(lit[part.at])
            if len(on):
                direct, line = isinstance(part.op, (Mirror, Columns) if lean else Mirror), np.full(len(on), -1)
                size = (wide if direct else places) * part.op.stride
                if isinstance(part.op, Columns) and not lean:
                    line = self.lines + np.arange(len(on))
                    self.lines += len(on)
                held.append(np.stack((part.at[on], np.full(len(on), len(self.parts)), self.size + np.arange(len(on)) * size, line, np.full(len(on), part.op.stride), np.arange(len(on)), len(ops) + part.which[on])))
                ops += part.ops
                self.size += len(on) * size
                self.parts.append((part, k, run(on), upload(part.at[on], torch.long), part.at[on], on))
                self.direct.append(direct)
        self.data, self.senders, self.of = dict(holds=None, part=None, stride=None, begins=None, line=None), None, (np.zeros(0, np.int64), np.zeros(0, np.int64))
        if held:                                                                # (none where the state is dark on every lobed patch: no row, no part, no operator)
            held = np.concatenate(held, 1)
            held = held[:, np.argsort(held[0], kind="stable")]
            self.data = dict(holds=index(np.concatenate(([0], np.cumsum(np.bincount(held[0], minlength=len(lobed)))))), part=index(held[6]), begins=upload(held[2], torch.int64), line=index(held[3]),
                             stride=index(held[4]))
            self.of = held[1], held[5]                                          # of every row of these: which of ``parts``, and which of its jobs
            self.senders = Senders(ops, program).data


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
        self.lean = getattr(coupling.rel, "clusters", None) is not None                              # links between clusters read whole patches, the entries beside them places: no other cell is read
        self.levels = [0] if self.lean else [l for l in range(8) if (1 << l) < S - 1]
        self.wide, means = _first_cell(len(self.levels)), self._means(self.levels, S)
        self.per = flat_radiance(car, flat, S).float()                                               # radiance per flux [n, S^2]
        self.flat_sent = torch.cat((torch.diag_embed(self.per), self._own(means, flat) * self.per[:, None]), 1)
        self.send_flat = _Covered(self.program, self.flat_sent, on_host(flat), S * S, bins=1, numbers=3) if len(flat) else None
        self.full_sent = self._own(means, full) * (self.place if self.weighted else self.place[:1])[:, None]
        self.lobe_place = place(lobed)
        self.lobe_sent = torch.cat((torch.diag_embed(self.lobe_place), self._own(means, lobed) * self.lobe_place[:, None]), 1)
        self.data = self.program.struct("Coupling", NP=car.NP, NB=car.NB, NPHI=car.nphi, S=S, A=A, Ai=incident[1], wholes=len(full), area=car.patch_area.float(),
                                        projected=car.bin_projected.float(), levels=len(self.levels), wide_cells=self.wide,
                                        at_angle=(axis(A)[:, None] * axis(A)[None]).contiguous(), at_place=self.place, inner=car.NB * incident[1] ** 2)
        self.nobody = self.program.struct("Senders", **dict.fromkeys(("lobes", "first", "of", "share", "sends", "waves", "circle")), sectors=car.nphi, A=A)       # (no lobed patch)
        tabled = np.ones(len(lobed), dtype=bool)                                                     # the lobed patches whose parts all have a table of the wide cells
        for part in split.parts:
            if self.lean or not isinstance(part.op, Columns):
                tabled[part.at] = False
        self.data.set(slots=self.slots, tabled=upload(tabled, torch.int32), order=None, listed=None, unlit=None, at_lobe=self.lobe_place.float().contiguous(), each=int(len(self.lobe_place) > 1))
        self._kept, self._spread, self._left, self._order, self._now = {}, {}, {}, None, None
        self.factor = torch.zeros((car.NP, S * S), dtype=torch.float32, device=dev)                  # what a number at a node of the state counts for in the radiance, on flat and on lobed patches
        self.factor[flat], self.factor[lobed] = self.per, self.lobe_place.float()
        self.lobe_run, self._levels = lobe_program(car.nphi), 0
        self._others, self.layouts = np.concatenate((on_host(full), on_host(lobed))), 0              # layouts: how often the places of the entries were laid out
        self._directed = upload(self._others, torch.int32)
        self.data.set(bends=None, black=None, arrives=None, arriving=None, brings=None, fans=None, profile=None, finest=0, by_size=0, amounts=None)
        self._bends = None                                                                           # of the relation at hand: (it, the numbers of the patches that bend and are looked at, how many, the shares of the charts' cells)
        self._overlooked = None                                                                      # .. those that nobody looks at (``unread``), as the last coupling with fans was told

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
    def _tables(self, rel, ex, unread, fans=False):
        """(where the entries land and the steps after them, the steps before them), for the present covered parts of patches (ex) and the patches that receive
        nothing (unread). fans: the light of the entries lies on the cells of the second level where they say so.

        Where the entries land (``_layout``) depends on the patches that have cells of the finer levels, those with a covered part. It is made when a patch has such
        a part that had none since the layout was made, and stays while patches lose theirs: a patch without a covered part takes its light on the first cells of the
        finer layout just as well, with its own matrix. The matrices of the covered parts (``_cover``) are written after every change of the exposure, on the patches
        that have one. In a room where an object moves the exposure changes at every build, and nearly all patches are as they were (Dining Room: 10.0 ms a frame
        for making all of this anew, 4.6 ms this way, 2.8 of them the exposure's own means and operator; WL150B)."""
        version = None if ex is None else ex.version
        if self._now is None or self._now["ex"] is not ex or self._now["version"] != version:
            self._now = dict(ex=ex, version=version, sent=self._sent(ex), since=_stamps(ex))
        low = max(rel.r0, rel.max_r, rel.vis_level)
        kept, levels = self._kept.get((id(unread), fans)), (low, max(rel.cover_level, 2 - low) if fans else rel.cover_level)
        fine = np.zeros(len(self._others), bool) if ex is None or not rel.cover_level else ex.counts[self._others] > 0
        if kept is not None and (kept["of"][0] is not rel or kept["of"][1] is not unread or kept["levels"] != levels):
            kept = None
        stale = kept is not None and int(kept["fine"].sum()) > 2 * int(fine.sum()) + 64            # (many more with the finer cells than need them)
        if kept is None or stale or (fine & ~kept["fine"]).any():
            if len(self._kept) > 8:
                self._kept.clear()
            kept = self._kept[id(unread), fans] = self._layout(rel, unread, levels, fine if kept is None or stale else fine | kept["fine"], fans)
            self.layouts += 1
        if kept["cover"] is not self._now:
            self._cover(kept, ex, self._other_than(kept["cover"]))
            kept["cover"] = self._now
        return kept, self._now["sent"]

    def _other_than(self, before):
        """patches (on the host) -> which of them have another covered part now than at ``before``, an earlier state of ``_now`` (None: any of them may)."""
        now = self._now
        if before is None or before["ex"] is not now["ex"] or now["since"] is None:
            return lambda patches: np.ones(len(patches), bool)
        return lambda patches: now["since"][patches] > before["version"]

    def _leaving(self, dark):
        """(_Leaving for the patches on which the state is known to hold nothing, the Weigh of every part of the state from its nodes to the places
        that are read). The Weighs hold the surfaces' own matrices, and those of the exposed part on the patches that have a covered part now."""
        kept = self._left.get(id(dark))
        if kept is None or kept["dark"] is not dark:
            if len(self._left) > 8:
                self._left.clear()
            out = _Leaving(self.split, dark, self.lobe_sent.shape[1], self.wide, self.program, self.lean)
            weighs = [Weigh(self.lobe_sent.expand(len(at), -1, -1) if len(self.lobe_sent) == 1 else self.lobe_sent[at], of=of, covers=True) for _, _, of, at, *_ in out.parts]
            kept = self._left[id(dark)] = dict(dark=dark, out=out, weighs=weighs, cover=None, read=None)
        if kept["cover"] is not self._now:
            other, lobed, lists, ex = self._other_than(kept["cover"]), on_host(self.split.lobed_patches), _Lists(), self._now["ex"]
            kept["read"] = None
            taken = []
            for (*_, patches, _), weigh in zip(kept["out"].parts, kept["weighs"]):
                at = lobed[patches]
                taken.append(lists.take(weigh.others(np.full(len(at), -1) if ex is None else ex.rows[at], other(at))))
            lists.send()
            for some, weigh in zip(taken, kept["weighs"]):
                weigh.cover(self.lobe_run, lists[some], self._now["sent"]["table"])
            kept["cover"] = self._now
        return kept["out"], kept["weighs"], kept

    def _direct(self, kept, outgoing):
        """For the parts of the state that the kernel reads where they lie (_Leaving.direct), with the present covered parts: a dict of
          reads, lies, rests   of every sending row, as the kernel takes them (coupling_kernel.cu); rests counted from the first row of all such parts
          bare                 of every part its jobs with a covered part, each with its row in the table of the covered matrices, and where the exposed part of their nodes begins, or None;
                               exposed: the floats of all these
          rest                 the floats of the numbers of the columns of all such parts.
        Made when the covered parts have changed, or the state lies elsewhere in its memory."""
        out, S2 = kept["out"], self.nodes_out[0] ** 2
        lies = tuple(outgoing.held[k].data_ptr() - outgoing.values.data_ptr() for _, k, *_ in out.parts)
        if kept["read"] is None or kept["read"]["of"] != lies:
            rows, lists, covers = len(out.of[0]), _Lists(), None if self._now["ex"] is None else self._now["ex"].rows
            reads, where, rests, bare, exposed, rest = np.zeros(rows, np.int32), np.zeros(rows, np.int64), np.zeros(rows, np.int64), [], 0, 0
            lobed = on_host(self.split.lobed_patches)
            for i, ((part, k, _, _, patches, on), weigh, direct) in enumerate(zip(out.parts, kept["weighs"], out.direct)):
                bare.append(None)
                if direct:
                    mine = np.flatnonzero(out.of[0] == i)
                    job, size, more = out.of[1][mine], part.op.leaving * S2 * 3, part.op.near["columns"] * S2 * 3 if isinstance(part.op, Mirror) else 0
                    reads[mine], where[mine], rests[mine] = 1, lies[i] // 4 + on[job] * size, rest + job * more
                    rest += len(on) * more
                    covered = np.asarray(weigh._other)
                    if len(covered):
                        place = np.full(len(on), -1)
                        place[covered] = np.arange(len(covered))
                        some = place[job] >= 0
                        reads[mine[some]], where[mine[some]] = 2, exposed + place[job[some]] * size
                        bare[-1] = len(covered), lists.take(np.stack((covered, covers[lobed[patches[covered]]]), 1)), exposed
                        exposed += len(covered) * size
            read, (lie, begin) = lists.take(reads), upload(np.stack((where, rests)), torch.int64)
            lists.send()
            kept["read"] = dict(of=lies, reads=lists[read], lies=lie, rests=begin, bare=[None if x is None else (x[0], lists[x[1]], x[2]) for x in bare], exposed=exposed, rest=rest)
        return kept["read"]

    def _parts(self, ex, patches):
        """Rows among these patches of the ones with a covered part (on the host, and on the device), and their rows in the exposure."""
        rows = ex.rows[on_host(patches)]
        on = np.flatnonzero(rows >= 0)
        return on, upload(on, torch.long), upload(rows[on], torch.long)

    def _sent(self, ex):
        """The steps before the entries. On a patch with a covered part the state is first that of the exposed part of its nodes
        (Exposure.operator), and a cell's mean is taken over its exposed part: ``table`` [partial, nodes and cells, nodes] holds both, times what a node's number counts for, for the patches
        whose state is not by direction (flat and lobed ones)."""
        car, S, A, split = self.coupling.car, self.nodes_out[0], self.nodes_out[1], self.split
        m, dev, N = len(split.full_patches), car.device, S * S
        full, which, own, bare, table = self.full_sent, None, torch.full((m,), -1, dtype=torch.int32, device=dev) if m else None, None, None
        if ex is not None:
            exposed, means = ex.operator(self.nodes_in[0], S), ex.spread(len(self.levels), S)                     # (the levels count up from 0)
            table = torch.empty((len(ex.partial), N + self.wide, N), dtype=torch.float32, device=dev)
            self.program.covered_sent(table.numel(), ex.partial.to(torch.int32), self.factor, exposed, means, N, self.wide, table)
            if m:
                _, at, row = self._parts(ex, split.full_patches)
                if len(at):
                    which = torch.zeros(m, dtype=torch.int32, device=dev) if len(full) == 1 else torch.arange(m, dtype=torch.int32, device=dev)
                    own[at] = torch.arange(len(at), dtype=torch.int32, device=dev)
                    which[at] = len(full) + own[at]
                    full = torch.cat((full, (means[row].mT * self.place[at][:, None]) @ exposed[row]))
                    bare = _Mix(self.program, exposed[row], len(at), car.NB, A * A * 3, of=at), len(at)
        if self.send_flat is not None:
            rows = self.send_flat.rows_of(None if ex is None else ex.rows)
            self.send_flat.cover(None if rows is None else upload(rows, torch.int32), table)
        return dict(flat=self.send_flat, full=_Mix(self.program, full, m, car.NB, A * A * 3, which=which) if m else None, own=own, bare=bare, table=table)

    def _layout(self, rel, unread, levels, fine, fans=False):
        """Where the entries land and the steps after them, with the surfaces' own matrices. Cells are counted per patch (per direction bin of a full patch, per
        direction node of a lobed one), level after level; the patches ``fine`` (of the full ones, then the lobed ones; on the host) have elements of finer levels
        (LinkRelation, cover_level). Unread patches receive nothing.

        The lobed patches take their light in groups: the patches of one part of the state that have the same number of cells (a patch that is in several parts
        goes with the first). Where the columns of the part's operator are waves in azimuth (Columns.waves), the light of a group lies sector after sector, [sector,
        ring, node of a bin, patch, cell, 3]: one product over the sectors gives its waves, and the columns take those of their frequency (``from_waves``). Else it
        lies patch after patch, [patch, direction node, cell, 3], as the product with the operator's directions takes it."""
        car, NB, split, (S, A) = self.coupling.car, self.coupling.car.NB, self.split, self.nodes_in
        low, cover_level = levels
        few, many = _first_cell(low + 1), _first_cell(low + cover_level + 1)
        if many not in self._spread:
            self._spread[many] = self._means(range(low + cover_level + 1), S).mT                     # [1 or NP, S^2, many]
        spread = self._spread[many]
        own = lambda patches, cells: self._own(spread, upload(patches, torch.long) if len(spread) > 1 else None)[:, :, :cells]
        out = dict(of=(rel, unread), levels=levels, fine=fine, cover=None, takes=self.slots if unread is None else torch.where(unread, NOBODY, self.slots).to(torch.int32), many=many, amounts=None,
                   flat=None, full=[], base=None, span=None, idle=[], lobed=[], lands=None, strides=None)
        flat, full, lobed = (on_host(k) for k in (split.flat_patches, split.full_patches, split.lobed_patches))
        if len(flat):
            out["flat"] = _Covered(self.program, own(flat, many), flat, many, bins=1, numbers=3)
        if fans and len(lobed):                                                 # from the cells of the amounts, those that lie and the even ones, to the nodes
            out["amounts"] = _Covered(self.program, own(lobed, many), lobed, many, bins=2, numbers=3)
        m, inner = len(full), NB * A * A
        takes = np.ones(m + len(lobed), bool) if unread is None else ~on_host(unread)[self._others]
        base, first = np.zeros(m, np.int32), 0
        for some, cells in ((~fine[:m], few), (fine[:m], many)):
            rows = np.flatnonzero(takes[:m] & some)
            if len(rows):
                base[rows] = (first + np.arange(len(rows)) * cells) * NB                             # (cells of the direction bins)
                out["full"].append((first * inner * 3, _Covered(self.program, own(full[rows], cells), full[rows], cells, bins=NB, numbers=A * A * 3, to=upload(rows, torch.int32))))
                first += len(rows) * cells
        out["numbers"] = first * inner * 3
        idle = np.flatnonzero(~takes[:m])
        if len(idle):
            out["idle"].append((None, run(idle)))
        if m:
            out.update(span=upload(np.where(fine[:m], many, few), torch.int32), base=upload(base, torch.int32))
        home = np.full(len(lobed), -1)
        for k in reversed(range(len(split.parts))):
            home[split.parts[k].at] = k
        lands, strides, first = np.zeros(len(lobed), np.int64), np.zeros(len(lobed), np.int32), 0
        for k, part in enumerate(split.parts):
            waves = isinstance(part.op, Columns) and len(part.op.E) == inner and part.op.waves is not None
            for some, cells in ((~fine[m:], few), (fine[m:], many)):
                rows = np.flatnonzero(takes[m:] & some & (home == k))
                if not len(rows):
                    continue
                if waves:
                    lands[rows], strides[rows] = first + np.arange(len(rows)) * cells * 3, -len(rows) * cells * 3
                else:
                    lands[rows], strides[rows] = first + np.arange(len(rows)) * inner * cells * 3, cells * 3
                here, steps = np.full(len(lobed), -1), []
                here[rows] = np.arange(len(rows))
                for j, other in enumerate(split.parts):
                    on = np.flatnonzero(here[other.at] >= 0)
                    if len(on):
                        there, patches = here[other.at[on]], lobed[other.at[on]]
                        whole = len(on) == len(rows) and (there == np.arange(len(rows))).all()
                        steps.append(dict(part=j, there=None if whole else run(there), patches=patches, rows=run(other.at[on]), weigh=Weigh(own(patches, cells).expand(len(on), -1, -1), to=run(on), covers=True),
                                          waves=waves and isinstance(other.op, Columns) and len(other.op.E) == inner and other.op.waves is not None))
                out["lobed"].append(dict(first=first, count=len(rows), cells=cells, waves=waves, steps=steps))
                first += len(rows) * inner * cells * 3
            idle = np.flatnonzero(~takes[m + part.at])
            if len(idle):
                out["idle"].append((k, run(idle)))
        out["lobed_numbers"] = first
        if len(lobed):
            out.update(lands=upload(lands, torch.int64), strides=upload(strides, torch.int32))
        return out

    def _cover(self, kept, ex, other):
        """Brings the steps after the entries of a layout to the present covered parts: the matrices of the patches that have another covered part than before are written
        (other: patches -> which of them), and those of the patches that have none any more are the surface's own again. A covered part takes no flux."""
        rows, (low, cover_level), S = (None if ex is None else ex.rows), kept["levels"], self.nodes_in[0]
        self._levels = max(self._levels, low + cover_level + 1)                 # (one table for all layouts: a layout reads the cells of its own levels, which come first)
        table, lists, steps, weighs = None if ex is None else ex.spread(self._levels, S), _Lists(), [], []
        for step in [kept[k] for k in ("flat", "amounts") if kept[k] is not None] + [step for _, step in kept["full"]]:
            which = step.rows_of(rows)
            steps.append((step, None if which is None else lists.take(which)))
        for group in kept["lobed"]:
            for step in group["steps"]:
                at = step["patches"]
                weighs.append((step["weigh"], lists.take(step["weigh"].others(np.full(len(at), -1) if rows is None else rows[at], other(at)))))
        lists.send()
        for step, which in steps:
            step.cover(None if which is None else lists[which], table)
        for weigh, some in weighs:
            weigh.cover(self.lobe_run, lists[some], table)

    # ------------------------------------------------------------------------------------------------ the coupling
    def apply(self, outgoing, incident, unread=None, over=False, fans=False, later=False):
        """incident += C outgoing (over: = in place of +=, whatever it holds). unread: [NP] bool, patches on which the result is
        not used; they receive nothing. fans: the light lies on curved receivers as the segments of the links say (see the module text); for a relation that keeps their fans.
        later: light that lies on all nodes of a lobed patch by the share of each is left to be written with what comes after it (split_states.Later)."""
        C, split, NB, dev = self.coupling, self.split, self.coupling.car.NB, self.coupling.car.device
        rel, ex = C.rel, C._exposed()
        rows, far = entry_rows(rel), getattr(rel, "clusters", None)
        incident.unlit = None                                                   # (what the state knew of the light it held before says nothing about what comes now)
        if over:
            incident.later = incident.stood = None
        if not len(rows) and far is None:
            if over:
                incident.values.zero_()
            return incident
        fans = bool(fans) and getattr(rel, "fans", None) is not None
        (t, sent), (S, A), inner = self._tables(rel, ex, unread, fans), self.nodes_out, NB * self.nodes_in[1] ** 2
        n, m, nphi = len(split.flat_patches), len(split.full_patches), C.car.nphi
        new, zeros = (lambda *size: make(size, dtype=torch.float32, device=dev) for make in (torch.empty, torch.zeros))
        flat = wide = bare = onto_flat = onto_full = onto_lobed = more = amounts = lies = None
        leaving, senders = dict(sends=split.slots, **dict.fromkeys(("holds", "part", "stride", "begins", "line", "numbers", "table", "reads", "lies", "rests", "state", "exposed", "rest"))), None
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
            onto_lobed = zeros(t["lobed_numbers"])                              # (the largest one first: a GB in one piece is not found any more once the senders' tables have taken their places from the free ones)
            more, senders = self._lobes(outgoing)
            leaving.update(more)
            amounts = zeros(len(split.lobed_patches), 2, t["many"], 3) if fans else None
        self.data.set(rows=rows, inside=int(rel.car is C.car), takes=t["takes"], flat=flat, wide=wide, values=outgoing.full.values if m else None, bare=bare,
                      own=sent["own"], many=t["many"], base=t["base"], span=t["span"], lands=t["lands"], strides=t["strides"], onto_flat=onto_flat, onto_full=onto_full, onto_lobed=onto_lobed,
                      order=None, listed=None, unlit=outgoing.unlit, **leaving)
        if fans:
            self._overlooked = unread
        order, listed, arrives, arriving = self._ordered(rel, rows)
        if order is not None and senders is not None:
            self.data.set(order=order, listed=listed)
        if fans:
            self.data.set(arrives=arrives, arriving=arriving, brings=new(len(rows), 3), fans=rel.fans, profile=self._bends[3], finest=rel.tab.L, by_size=int(rel.by_size), amounts=amounts)
        self.program.apply(len(rows), self.data, self.nobody if senders is None else senders)
        if order is not None and senders is not None:
            self.program.apply_listed(len(rows), self.data, senders)
        if fans:
            self.program.lie(-(-len(rows) // RUN) * 16, self.data)
        if far is not None:
            self._cross(rel, senders)
        self.data.set(rows=None, flat=None, wide=None, values=None, bare=None, onto_flat=None, onto_full=None, onto_lobed=None, numbers=None, table=None, state=None, exposed=None, rest=None,
                      order=None, listed=None, unlit=None, bends=None, arrives=None, arriving=None, brings=None, fans=None, profile=None, amounts=None)
        del flat, wide, bare, leaving, more                                     # (what the senders hold for the entries is GBs: the steps below work in that memory)
        if n:
            t["flat"](onto_flat, incident.flat, add=not over)
        for first, step in t["full"]:
            step(onto_full[first:], incident.full.values, add=not over)
        if amounts is not None:                                                 # how much more or less light a node of a lobed patch has than if it lay evenly
            at = new(len(amounts), 2, self.nodes_in[0] ** 2, 3)
            t["amounts"](amounts, at)
            lies = torch.where(at[:, 1] > 0, at[:, 0] / at[:, 1], 1.)
        held, left = incident.held, Later(len(split.parts), over) if later and split.parts else None
        for group in t["lobed"]:
            count, cells = group["count"], group["cells"]
            light = onto_lobed[group["first"]:group["first"] + count * inner * cells * 3]
            if group["waves"]:
                waves = (sector_waves(nphi, dev) @ light.view(nphi, -1)).view(nphi // 2 + 1, -1, count, cells * 3)
                by_sector = light.view(nphi, NB // nphi, inner // NB, count, cells, 3)
            else:
                light = light.view(count, inner, cells, 3)
            for step in group["steps"]:
                op, there = split.parts[step["part"]].op, step["there"]
                if step["waves"]:
                    x = op.from_waves(waves, there).view(-1, op.numbers, cells, 3)
                else:
                    if group["waves"]:
                        x = (by_sector if there is None else by_sector[:, :, :, there]).permute(3, 1, 0, 2, 4, 5).reshape(-1, inner, cells, 3)
                    else:
                        x = light if there is None else light[there]
                    x = x if isinstance(op, Mirror) else op.encode(x)
                scale = None if lies is None else lies[step["rows"]]
                if left is not None and cells == 1:
                    left.pieces[step["part"]].append((step["weigh"].to, x, step["weigh"], scale))
                else:
                    step["weigh"](x, held[step["part"]], add=not over, scale=scale)
            light = waves = by_sector = x = None
        for k, some in t["idle"] if over else ():
            if k is not None and left is not None:
                left.idle.append((k, some))
            else:
                (incident.full.values.view(m, -1) if k is None else held[k])[some] = 0
        incident.later = left
        return incident

    def _cross(self, rel, senders):
        """The links between clusters of a ClusterRelation (coflo.transport.cluster_relation), onto the same cells as its entries: what the patches that keep directions send in those of the map of their surface, what every cluster shows of this and of the others, the links,
        and what arrives at every patch onto its cells or its directions."""
        run, C, new = self.program, rel.clusters.given_to(self.program), lambda make, n: make((n, D, 3), dtype=torch.float32, device=rel.links.device)
        P, N, D = rel.P, rel.clusters.N, rel.clusters.T ** 2
        arrives = new(torch.zeros, P)
        far = run.struct("Links", links=rel.links, used=rel.used, sent=new(torch.empty, max(len(self._others), 1)), shown=new(torch.empty, N), arrives=arrives, light=arrives, clear=rel.clear, open=rel._open, bare=rel.bare, laid=rel.laid,
                         NB=rel.NB)
        run.radiate(len(self._others) * D, self.data, self.nobody if senders is None else senders, C, far, self._directed)
        run.rise(N * D, self.data, C, far)
        run.cross_over(rel.wide_links, C, far)
        run.fall(P * (D // TILE), self.data, C, far)
        run.fall_directed(len(self._others) * D, self.data, C, far, self._directed)

    def _ordered(self, rel, rows):
        """(the entries that read the numbers of a lobed sender, sender after sender; how many they are [1]; for a relation with fans the entries whose receivers bend and are looked at, receiver after receiver;
        how many they are [1]), on the device, for the present entries of a relation that numbers their states (``version``). None in place of a pair that is not wanted; without the numbers of the states the
        first pair is not, and the second is made anew every time. Made when the entries have changed: two launches over them (kernels ``tally`` and ``sort``), as a rule before the first coupling of a build; the
        patches that nobody looks at are then those of the build before. The kernels' data hold the entries."""
        fans, version, n = getattr(rel, "fans", None) is not None, getattr(rel, "version", None), len(self.split.lobed_patches)
        if fans and (self._bends is None or self._bends[0] is not rel or self._bends[4] is not self._overlooked):
            bends = rel.bends[:self.coupling.car.NP]
            bends = bends if self._overlooked is None else bends & ~self._overlooked
            number = torch.where(bends, torch.cumsum(bends, 0) - 1, -1).to(torch.int32).contiguous()
            self._bends = rel, number, int(bends.sum()), None if rel.tab.profile is None else rel.tab.profile.float().contiguous(), self._overlooked
        self.data.set(bends=self._bends[1] if fans else None, black=self.split.black)
        listed = n > 0 and version is not None
        if not listed and not fans:
            return None, None, None, None
        state = version, len(rows), id(self._overlooked) if fans else None
        if version is None or self._order is None or self._order[0] is not rel or self._order[1] != state:
            m = self._bends[2] if fans else 0
            count, arriving = (torch.zeros(k + 1, dtype=torch.int32, device=rows.device) for k in (n, m))
            self.program.tally(len(rows), self.data, count, arriving)
            first, to = (torch.cumsum(k, 0, dtype=torch.int32) - k for k in (count, arriving))      # the last one: how many there are
            order, arrives = (torch.empty(len(rows), dtype=torch.int32, device=rows.device) if on else None for on in (listed, fans))
            self.program.sort(len(rows), self.data, first.clone() if listed else None, order, to.clone() if fans else None, arrives)
            self._order = rel, state, order, first[n:] if listed else None, arrives, to[m:] if fans else None
        return self._order[2:]

    @staticmethod
    def _on(out, part):
        """The rows of a part that a _Leaving reads, on the host."""
        return next(on for other, *_, on in out.parts if other is part)

    def _lobes(self, outgoing):
        """What the kernel reads of the lobed patches: the numbers of their parts at the places that are read, and what those with few numbers send from the wide
        cells; and the lists of their operators."""
        out, weighs, kept = self._leaving(outgoing.dark)
        places, A, NB, first, line, last = self.lobe_sent.shape[1], self.nodes_out[1], self.coupling.car.NB, 0, 0, 0
        new = lambda *size: torch.empty(size, dtype=torch.float32, device=self.coupling.car.device)
        numbers, table, read = new(out.size * 4), new(out.lines, NB, self.wide, A * A, 3), self._direct(kept, outgoing)
        exposed, rest = new(read["exposed"]), new(read["rest"])
        for (part, k, *_), weigh, direct, bare in zip(out.parts, weighs, out.direct, read["bare"]):
            n = weigh.jobs
            if direct:
                size = n * self.wide * part.op.stride * 4
                some, columns = part.op.beside(weigh, outgoing.held[k], numbers[first:first + size].view(n, self.wide, part.op.stride, 4), places - self.wide)
                beside = None if columns is None else rest[last:last + columns.numel()].view(columns.shape).copy_(columns)
                if bare is not None:                                            # the exposed part of the nodes, of the state and of the columns' numbers
                    (count, jobs, begin), N, table_ = bare, some.shape[2], self._now["sent"]["table"]
                    part.op.run.uncover(count * some.shape[1] * N, jobs, table_, table_.shape[1], some, some.shape[1], N, 0, exposed[begin:])
                    if beside is not None:
                        part.op.run.uncover(count * columns.shape[1] * N, jobs, table_, table_.shape[1], columns.contiguous(), columns.shape[1], N, 1, beside)
                last += 0 if columns is None else columns.numel()
            else:
                size = n * places * part.op.stride * 4
                if isinstance(part.op, Columns):
                    held = part.op.arranged(weigh, outgoing.held[k], numbers[first:first + size].view(n, places, part.op.stride, 4), self.wide)
                    for op, rows in part.by_operator(self._on(out, part)):
                        if isinstance(rows, slice) and rows.stop - rows.start == n:
                            op.table(held, table[line:line + n], radiance=True)
                        else:
                            table[line:line + n][rows] = op.table(held[rows], torch.empty_like(table[line:line + n][rows]), radiance=True)
                    line += n
                else:
                    part.op.arranged(weigh, outgoing.held[k], numbers[first:first + size].view(n, places, part.op.stride, 4))
            first += size
        return dict(out.data, sends=out.sends, numbers=numbers, table=table, reads=read["reads"], lies=read["lies"], rests=read["rests"], state=outgoing.values, exposed=exposed, rest=rest), out.senders
