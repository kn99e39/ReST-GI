"""The borders between patches of one smooth surface, for a reader that looks at them.

The lumped value of a node on the edge of a lattice is the mean over a one-sided hat: what the state holds a third of a node spacing inside, on its own side. The assembled readout
(coflo.transport.readout) joins the nodes of two patches that are one point with one frame, and the two sides then read the same there. On a flat wall that is nearly every node on a border. A curved
surface is cut into charts by its normals, each with a lattice and a tangent of its own: of the 384 nodes on the borders of the Dining Room's jug 4 meet one of another patch. And a surface of which
some patches hold their flux alone and others the light by direction was not joined at all. There the reader went from one patch to the next without a transition, and a patch showed as a patch
(the owner, 2026-12-28).

The common value. At a point of a border every patch that meets there says something: what it says along its edge, interpolated between two of its nodes. The common value of the point is the mean of
these, each by the mass of its hat there (how far the hat reaches inwards, half as much at a corner). A patch whose edge passes at some distance counts less, and nothing at all a node spacing away, so
that the common value changes steadily along a border also where a third patch begins. A small patch beside a large one takes over what the large one says. A node takes the mean of the common value
over the part of its patch's outline that is read by it: over its hat along the edges, by their length. (Not the value at the node's own point: the outline of a round chart lies nearly all between
the first node and the second one, and the first is a point at its tip.) This is done twice, since the lattices of the two sides do not resolve the common value alike: with the second time
the steps are half as large again, a third time blurs more than it joins (WL153). The nodes that the assembled readout knows as one point (node_correspondence) are joined by its rule.

The directions. Two charts that meet have the same normal and tangents that are turned against each other. A state with direction holds numbers for each spatial node: waves in azimuth
(coflo.transport.lobes, Columns), whose two numbers a turn of the frame turns into each other, or direction nodes (Mirror), which it shifts along the azimuth. So the numbers of a neighbour
are brought to the node's own frame, and their mean, taken once, says how the light leaves the node by direction; how much light leaves it is the common value. A patch that holds its flux alone counts as
one that sends it evenly.

What meets is a matter of the surface alone: the patches hang together (they have a triangle or a vertex in common, on the same side of the surface: a chair's shell has two layers a few millimetres
apart, and the back of the one looks where the front of the other does), their edges pass, and the normals agree, but for what the surface bends on the way. At a crease, a rim or the end of a
surface a node keeps its own value. No pose enters: all of it is found once.

  meetings(carrier, size)         the nodes on open borders of the meshes in atlas charts, and what their value is the mean of
  Borders(readout)                the joins of a split read state (coflo.transport.split_states.SplitReadout, ``borders``) on all mesh surfaces
"""

import math
from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program, on_host, upload
from .lobes import Columns
from .readout import FRAME_INSET, node_correspondence

DT = torch.float64
PLACES = 32                             # places on an edge of a patch, and its end, at which it is asked what it says and what else is there
TOUCH = .05                             # of the node spacing of a square patch: an edge that passes a place no farther off goes through it
SMOOTH = .15                            # radians between the normals of two patches that are one smooth surface at a point
BEND = .6                               # .. and at most, between a place and an edge at some distance on a surface that bends
LEAST = .1                              # of that node spacing: a hat counts as reaching no less far inwards
ROUNDS = 2                              # how often the means are taken
SMALL = .02                             # of a node's directions: neighbours that count less are left out of their mean
PAIRS = 1 << 16                         # of a place and a patch that are compared at once
WELD = 1e-6                             # of a mesh's extent: vertices no farther apart are one
MANY = 32                               # patches at a vertex: beyond that (large triangles that hold many patches) they are not paired one by one
TILE = 32                               # borders.cu: the numbers of a node that a lane adds up


def meetings(carrier, size):
    """What patches meet at the nodes on the borders that have no partner in the other lattice (node_correspondence, ``open``), on the meshes in atlas charts:
    (row [n], of [n], share [n], turn [n]), sorted by row. The value at the node ``row`` is to be the sum of ``share`` x the value at the node ``of``; the shares of a row sum to one.
    turn: the azimuth of the tangent of of's patch in the frame of row's. A node is patch * size^2 + (iu * size + iv). Rows at which nothing else meets are left out. Kept on the carrier."""
    kept = carrier.__dict__.setdefault("_meetings", {})
    if size not in kept:
        dev, per = carrier.device, size * size
        lonely = torch.unique(torch.cat([p * per + node for p, node, *_ in node_correspondence(carrier, size)["open"]]))
        surface = carrier.patch_surface[torch.div(lonely, per, rounding_mode="floor")]
        mass, centre = carrier.node_mass(size), carrier.node_centroid(size)
        found = []
        for i, (chart, _) in carrier._charts.items():
            nodes = lonely[surface == i]
            if getattr(chart, "sweep", None) == "atlas" and len(nodes):
                first = carrier.face_base[carrier._surface_faces[i][0]]
                rows = slice(first, first + chart.NP)
                row, of, share, turn = _meet(chart, nodes - first * per, size, None if mass is None else mass[rows], None if centre is None else centre[rows])
                found.append((row + first * per, of + first * per, share, turn))
        none = torch.zeros(0, dtype=DT, device=dev)
        parts = [torch.cat(k) for k in zip(*found)] if found else (lonely[:0], lonely[:0], none, none)
        order = torch.argsort(parts[0], stable=True)
        kept[size] = tuple(k[order] for k in parts)
    return kept[size]


def _hang_together(chart):
    """(a, b) -> whether two patches of a chart have a triangle or a (welded) vertex in common, on the same side."""
    x, G = chart.tri_x.view(-1, 3), chart.G
    low, high = x.amin(0), x.amax(0)
    vertex = torch.unique(((x - low) / (WELD * torch.linalg.norm(high - low)).clamp_min(1e-300)).round().long(), dim=0, return_inverse=True)[1].view(-1, 3)
    held = torch.unique(torch.stack((chart.t_tri, chart.t_patch), 1), dim=0)
    at = torch.unique(torch.stack((vertex[held[:, 0]].reshape(-1), held[:, 1].repeat_interleave(3)), 1), dim=0)          # (vertex, patch), by vertex
    _, group, count = torch.unique_consecutive(at[:, 0], return_inverse=True, return_counts=True)
    first = torch.cumsum(count, 0) - count
    few = torch.nonzero(count[group] <= MANY)[:, 0]
    a = few.repeat_interleave(count[group[few]])
    start = torch.cumsum(count[group[few]], 0) - count[group[few]]
    b = first[group[a]] + torch.arange(len(a), device=a.device) - start.repeat_interleave(count[group[few]])
    pairs = torch.unique(at[a, 1] * G + at[b, 1])
    crowds = []
    for k in torch.nonzero(count > MANY)[:, 0].tolist():
        crowd = torch.zeros(G, dtype=torch.bool, device=a.device)
        crowd[at[first[k]:first[k] + count[k], 1]] = True
        if not any(torch.equal(crowd, other) for other in crowds):
            crowds.append(crowd)

    def test(a, b):
        key, p, q = (a % G) * G + b % G, a % G, b % G
        k = torch.searchsorted(pairs, key).clamp_max(max(len(pairs) - 1, 0))
        out = pairs[k] == key if len(pairs) else torch.zeros_like(a, dtype=torch.bool)
        for crowd in crowds:
            out = out | (crowd[p] & crowd[q])
        return out & ((a >= G) == (b >= G))
    return test


class _Outlines:
    """The places on the edges of the patches of a chart, edge after edge (u = 0, u = 1, v = 0, v = 1; each from end to end): their points and frames, what of the outline lies around each (``length``),
    the way to the next one (``step``), how fast the normal turns along the edge (``bend``), and the mass of the patch's hats there (``hats``)."""

    def __init__(self, chart, size, centre):
        dev, n = chart.patch_area.device, chart.NP
        last = self.last = PLACES + 1
        self.count = m = 4 * last
        t = torch.arange(last, dtype=DT, device=dev) / PLACES
        zero, one, third = torch.zeros_like(t), torch.ones_like(t), 1 / (3 * (size - 1))
        of, u, v = torch.arange(n, device=dev).repeat_interleave(m), torch.cat((zero, one, t, t)).repeat(n), torch.cat((t, t, zero, one)).repeat(n)
        self.edge, self.t = (torch.arange(m, device=dev) // last).repeat(n), t.repeat(4 * n)
        inset = lambda x: x.clamp(FRAME_INSET, 1 - FRAME_INSET)
        self.x, self.tangent, self.normal = chart.points(of, inset(u), inset(v))
        self.of, self.spacing = of, torch.sqrt(chart.patch_area[torch.arange(n, device=dev) % chart.G]) / (size - 1)
        self.length, self.step, self.bend = (torch.zeros((n, 4, last), dtype=DT, device=dev) for _ in range(3))
        way = torch.linalg.norm(self.x.view(n, 4, last, 3).diff(dim=2), dim=3)
        normal = self.normal.view(n, 4, last, 3)
        turned = torch.arccos((normal[:, :, 1:] * normal[:, :, :-1]).sum(3).clamp(-1, 1)) / way.clamp_min(1e-300) * (way > 0)
        for side in (slice(1, None), slice(None, -1)):
            self.length[:, :, side] += .5 * way
            self.step[:, :, side] = torch.maximum(self.step[:, :, side], way)
            self.bend[:, :, side] = torch.maximum(self.bend[:, :, side], turned)
        self.length, self.step, self.bend = (k.reshape(-1) for k in (self.length, self.step, self.bend))
        # how far the hats of the nodes on an edge reach inwards: to their centroids; along the edge they are half as wide at its ends
        if centre is None:
            centre = (torch.arange(size, dtype=DT, device=dev) / (size - 1)).repeat(n, 1)
            centre[:, 0], centre[:, -1] = third, 1 - third
        deep = chart.points(of, torch.where(self.edge == 0, centre[of, 0], torch.where(self.edge == 1, centre[of, -1], u)), torch.where(self.edge == 2, third, torch.where(self.edge == 3, 1 - third, v)))[0]
        self.deep = torch.maximum(torch.linalg.norm(deep - self.x, dim=1), LEAST * self.spacing[of])
        self.nodes = size - 1

    def hats(self, t):
        return torch.minimum(.5 + .5 * t * self.nodes, .5 + .5 * (1 - t) * self.nodes).clamp_max(1)

    def between(self, edge, t):
        """[(node of the patch, its weight)] of the two nodes around a place on an edge."""
        j, S = (t * self.nodes).long().clamp_max(self.nodes - 1), self.nodes + 1
        f, end = t * self.nodes - j, (edge % 2) * self.nodes
        return [(torch.where(edge < 2, end * S + k, k * S + end), w) for k, w in ((j, 1 - f), (j + 1, f))]


def _meet(chart, nodes, size, mass, centre):
    """meetings() on one surface, by the numbers of its own patches, not sorted. nodes: the open ones."""
    dev, per, n = nodes.device, size * size, chart.NP
    out = _Outlines(chart, size, centre)
    x, m, last, spacing = out.x, out.count, out.last, out.spacing
    mine = torch.zeros(n * per, dtype=torch.bool, device=dev)
    mine[nodes] = True
    # the places at which it is asked what meets there: those along the edges of the open nodes
    asked = torch.zeros(len(x), dtype=torch.bool, device=dev)
    for node, w in out.between(out.edge, out.t):
        asked |= mine[out.of * per + node] & (w > 0)
    asked = torch.nonzero(asked & (out.length > 0))[:, 0]
    middle, together = x.view(n, m, 3).mean(1), _hang_together(chart)
    reach = torch.linalg.norm(x.view(n, m, 3) - middle[:, None], dim=2).amax(1)
    # (place that is asked, patch that answers, its edge, the place on it, what it counts, how its frame is turned): first every place's own patch
    answers = [(asked, out.of[asked], out.edge[asked], out.t[asked], out.deep[asked] * out.hats(out.t[asked]), torch.zeros(len(asked), dtype=DT, device=dev))]
    for some in asked.split(max(1, (PAIRS << 4) // n)):
        close = torch.linalg.norm(x[some, None] - middle[None], dim=2) <= reach[None] + (1 + 2 * TOUCH) * spacing[None]
        q, b = torch.nonzero(close, as_tuple=True)
        q = some[q]
        beside = (out.of[q] != b) & together(out.of[q], b)
        for q, b in zip(q[beside].split(PAIRS), b[beside].split(PAIRS)):
            d = torch.linalg.norm(x.view(n, m, 3)[b] - x[q, None], dim=2)       # [pairs, places]
            d = torch.where(out.length.view(n, m)[b] > 0, d, math.inf)          # (an edge that is a point is none)
            gap, s = d.min(1)
            s = s + b * m
            ok = gap <= .6 * out.step[s] + (1 + 2 * TOUCH) * spacing[b]
            q, b, s, gap = q[ok], b[ok], s[ok], gap[ok]
            # where the place lies on that edge: at the place next to it, or between that and one of its neighbours; and how far off
            move, k = torch.zeros(len(s), dtype=DT, device=dev), s % last
            for way in (-1, 1):
                there = (k + way >= 0) & (k + way < last)
                line = x[s + way * there] - x[s]
                ahead = (((x[q] - x[s]) * line).sum(1) / (line * line).sum(1).clamp_min(1e-300)).clamp(0, 1)
                off = torch.linalg.norm(x[s] + ahead[:, None] * line - x[q], dim=1)
                better = there & (off < gap)
                move, gap = torch.where(better, way * ahead, move), torch.where(better, off, gap)
            near = 1 - (gap / torch.minimum(spacing[out.of[q]], spacing[b]) - TOUCH).clamp(0, 1)
            apart = torch.arccos((out.normal[s] * out.normal[q]).sum(1).clamp(-1, 1))
            ok = (near > 0) & (apart <= (SMOOTH + out.bend[q] * gap).clamp_max(BEND))
            q, b, s, near, t = q[ok], b[ok], s[ok], near[ok], ((k + move)[ok] / PLACES).clamp(0, 1)
            across = torch.linalg.cross(out.normal[q], out.tangent[q])
            turn = torch.atan2((out.tangent[s] * across).sum(1), (out.tangent[s] * out.tangent[q]).sum(1))
            answers.append((q, b, out.edge[s], t, out.deep[s] * out.hats(t) * near, turn))
    q, b, edge, t, counts, turn = (torch.cat(k) for k in zip(*answers))
    counts = counts / torch.zeros(len(x), dtype=DT, device=dev).index_add_(0, q, counts)[q]
    # the nodes that read a place, by their hats and the length of the outline there, and the nodes that say what is there
    rows, sources, shares, turns = [], [], [], []
    for to, w in out.between(out.edge[q], out.t[q]):
        for of, z in out.between(edge, t):
            row, source = out.of[q] * per + to, b * per + of
            live = z if mass is None else z * (mass[b, torch.div(of, size, rounding_mode="floor")] > 0)          # (a node without area says nothing)
            share = counts * w * out.length[q] * live
            keep = mine[row] & (share > 0)
            rows.append(row[keep]), sources.append(source[keep]), shares.append(share[keep]), turns.append(turn[keep])
    row, source, share, turn = (torch.cat(k) for k in (rows, sources, shares, turns))
    key, place = torch.unique(row * (n * per) + source, return_inverse=True)
    total = lambda w: torch.zeros(len(key), dtype=DT, device=dev).index_add_(0, place, w)
    share, turn = total(share), torch.atan2(total(share * torch.sin(turn)), total(share * torch.cos(turn)))
    row, source = torch.div(key, n * per, rounding_mode="floor"), key % (n * per)
    whole, others = (torch.zeros(n * per, dtype=DT, device=dev).index_add_(0, row, w) for w in (share, share * (torch.div(source, per, rounding_mode="floor") != torch.div(row, per, rounding_mode="floor"))))
    keep = others[row] > 0
    return row[keep], source[keep], (share / whole[row])[keep], turn[keep]


def _joined_nodes(carrier, size, taken):
    """The nodes that the assembled readout knows as one point (node_correspondence), without those of ``taken``, in the form of meetings()."""
    table, per = node_correspondence(carrier, size), size * size
    node, group, measure = table["patch"] * per + table["node"], table["group"], table["measure"]
    dev = node.device
    if not len(node):
        return node, node, measure, measure
    count = torch.bincount(group)
    first = torch.cumsum(count, 0) - count
    row = torch.arange(len(node), device=dev).repeat_interleave(count[group])                       # every member takes from every one of its group
    start = torch.cumsum(count[group], 0) - count[group]
    of = first[group[row]] + torch.arange(len(row), device=dev) - start[row]
    total = torch.zeros(len(count), dtype=DT, device=dev).index_add_(0, group, measure)[group]
    keep = ~torch.isin(node[row], taken) & (measure[of] > 0)
    row, of = row[keep], of[keep]
    return node[row], node[of], measure[of] / total[row].clamp_min(1e-300), torch.zeros(len(row), dtype=DT, device=dev)


def means(carrier, size):
    """What every node on a border of the mesh surfaces is the mean of, in the form of meetings(): that of the open ones, and of the others the nodes that are one point with them."""
    met = meetings(carrier, size)
    row, of, share, turn = (torch.cat(k) for k in zip(met, _joined_nodes(carrier, size, torch.unique(met[0]))))
    order = torch.argsort(row, stable=True)
    return row[order], of[order], share[order], turn[order]


class Borders:
    """The values of a split read state (SplitReadField) at the borders of the patches of its mesh surfaces: ``common`` finds them from the lumped values, ``put`` writes them. It holds no pose."""

    def __init__(self, readout):
        from .split_states import flat_radiance
        car, S = readout.carrier, readout.S
        dev, per, NP = car.device, S * S, car.NP
        self.nodes, self.program = per, Program(Path(__file__).with_suffix(".cu"), NPHI=int(car.nphi))
        row, of, share, turn = means(car, S)
        # where the rows of the patches are: those of flat ones by their node, others by where the numbers of the patch begin among those of all lobes (in threes of floats)
        kind, begins, start, ops = np.full(NP, -1), np.zeros(NP, np.int64), 0, []
        flat = on_host(readout.flat_patch)[:readout.own_flat]
        kind[flat], begins[flat] = 0, np.arange(len(flat)) * per
        for lobe in readout.lobes:
            if lobe.weigh is not None and lobe.own:
                own = on_host(lobe.patches)[:lobe.own]
                ops.append(lobe.op)
                kind[own], begins[own] = len(ops), start + np.arange(len(own)) * lobe.op.leaving * per
            start += len(lobe) * lobe.op.leaving * per
        kind, begins = upload(kind, torch.long), upload(begins, torch.long)
        patch = lambda nodes: torch.div(nodes, per, rounding_mode="floor")
        held = (kind[patch(row)] >= 0) & (kind[patch(of)] >= 0)                 # (a surface that nobody reads has no rows)
        row, of, share, turn = row[held], of[held], share[held], turn[held]
        index, real = lambda x: x.to(torch.int32).contiguous(), lambda x: x.float().contiguous()

        def rows(row, share):
            """(the nodes, the first entry of each [nodes + 1], the shares as parts of one) of entries that are sorted by their node."""
            node, count = torch.unique_consecutive(row, return_counts=True)
            total = torch.zeros(len(node), dtype=DT, device=dev).index_add_(0, torch.arange(len(node), device=dev).repeat_interleave(count), share)
            return node, index(torch.cat((count.new_zeros(1), torch.cumsum(count, 0)))), share / total.repeat_interleave(count)
        # the light at all nodes that have a part in it, those of flat patches first, then lobe after lobe: from the state, and as radiance
        some = torch.unique(torch.cat((row, of)))
        some = some[torch.argsort(kind[patch(some)], stable=True)]
        place = torch.zeros(NP * per, dtype=torch.long, device=dev)
        place[some] = torch.arange(len(some), device=dev)
        self.count, ends = len(some), [0, *torch.cumsum(torch.bincount(kind[patch(some)], minlength=len(ops) + 1), 0).tolist()]
        of_flux = flat_radiance(car, torch.arange(NP, device=dev), S).view(-1).to(DT)               # radiance at a node, for a unit of flux
        self.radiance = real(of_flux[some])[:, None]
        self.at = begins[patch(some)] + some % per
        self.flat = slice(0, ends[1])
        self.leaving = []                                                       # of every lobe with nodes among these: (which, what its numbers send, those that send any)
        for j, op in enumerate(ops):
            sends = op.leaves()
            self.leaving.append((slice(ends[j + 1], ends[j + 2]), sends.T.contiguous(), index(torch.nonzero(sends.abs().amax(0) > 1e-7 * sends.abs().max())[:, 0])))
        node, first, part = rows(row, share)
        self.mean = index(place[node]), first, index(place[of]), real(part)
        # the numbers of the lobes: means of those of the neighbours, turned
        self.jobs = []
        target, source = kind[patch(row)], kind[patch(of)]
        for j, op in enumerate(ops, 1):
            k = torch.nonzero((target == j) & ((source == 0) | (source == j)) & (share > SMALL))[:, 0]
            if not len(k):
                continue
            node, first, part = rows(row[k], share[k])
            each = torch.repeat_interleave(torch.arange(len(node), device=dev), first.diff().long())
            even, per_flux = source[k] == 0, torch.where(of_flux[node] > 0, 1 / of_flux[node], 0.)[each]        # (a flat neighbour is asked for its radiance, another one for its numbers, which are flux)
            part = part * per_flux * torch.where(even, 1., of_flux[of[k]])
            waves, axis = isinstance(op, Columns), round(math.sqrt(op.leaving // car.NB))
            if waves:
                angle = turn[k][:, None] * torch.arange(car.nphi // 2 + 1, dtype=DT, device=dev)
                turned = torch.stack((torch.cos(angle), torch.sin(angle)), 2)
            else:                                                               # (axis: direction nodes along an axis of a bin)
                turned = turn[k] * (car.nphi * (axis - 1) / (2 * math.pi))
            data = self.program.struct("Meet", first=first, of=torch.where(even, -1 - place[of[k]], begins[patch(of[k])] + of[k] % per).contiguous(), share=real(part), turn=real(turned),
                                       waves=upload(np.stack((op.frequency, op.partner), 1).reshape(-1), torch.int32) if waves else None, even=op.even().T.contiguous(), numbers=op.leaving, nodes=per,
                                       A=0 if waves else axis)
            _, sends, sending = self.leaving[j - 1]
            self.jobs.append(dict(kernel=self.program.meet if waves else self.program.meet_nodes, count=len(node), numbers=op.leaving, data=data, at=(begins[patch(node)] + node % per).contiguous(),
                                  place=place[node], sends=sends, sending=sending, begins=torch.arange(len(node), device=dev) * op.leaving))

    def common(self, field):
        """The common values, from the lumped ones of a state that is not joined yet: for ``put``."""
        run, held, new = self.program, field._pool, lambda *size: torch.empty(size, dtype=torch.float32, device=field.flat.device)
        light = torch.zeros((self.count, 3), dtype=torch.float32, device=field.flat.device)
        light[self.flat] = field.flat.reshape(-1, 3)[self.at[self.flat]]
        for some, sends, sending in self.leaving:
            if some.stop > some.start:
                run.leave((some.stop - some.start) * -(-len(sending) // TILE), self.at[some], held, sends, sending, len(sending), self.nodes, light[some])
        light *= self.radiance
        node, first, of, share = self.mean
        numbers = []
        for job in self.jobs:
            z = new(job["count"] * job["numbers"], 3)
            job["kernel"](len(z), job["data"].set(light=light, held=held, out=z))
            job["data"].set(light=None, held=None, out=None)
            numbers.append(z)
        for _ in range(ROUNDS):
            before = light
            light = before.clone()
            run.mean(len(node), node, first, of, share, before, light)
        flux = torch.where(self.radiance > 0, light / self.radiance.clamp_min(1e-30), 0.)
        # as much light by direction as the common value says
        for job, z in zip(self.jobs, numbers):
            sent = torch.zeros_like(light[:job["count"]])
            run.leave(len(sent) * -(-len(job["sending"]) // TILE), job["begins"], z, job["sends"], job["sending"], len(job["sending"]), 1, sent)
            wanted = flux[job["place"]]
            job["scale"] = torch.where(sent > 0, wanted / sent.clamp_min(1e-30), 0.)
        return flux[self.flat], numbers

    def put(self, field, values):
        """Writes the common values into the state, after its other joins."""
        flat, numbers = values
        field.flat.view(-1, 3)[self.at[self.flat]] = flat
        for job, z in zip(self.jobs, numbers):
            self.program.put(len(z), job["at"], z, job.pop("scale"), job["numbers"], self.nodes, field._pool)
