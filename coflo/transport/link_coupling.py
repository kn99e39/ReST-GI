"""Coupling of functional states through a link relation: incident = C outgoing without tracing rays.

Status: introduced by WL146 as a candidate for the coupling C of ``coflo.transport.compose``; the traced coupling
(``coflo.transport.coupling.couple``) stays the default until the owner adopts this one.

Every entry of the relation (``coflo.transport.links``, built with ``angles=True``) joins a receiver element and the
receiver bin b its footprint falls into with a sender element and the sender bin its direction leaves through:

  flux into (p, b)  +=  area(p) x projected(b) x coef x L                     L: outgoing radiance of the sender element

L is the outgoing state's lumped radiance averaged over the sender element's cell of the patch, at the direction's
place inside the sender bin. The flux is spread uniformly over the receiver element's cell of the patch and over the
footprint's box inside the receiver bin (uniform in area and in projected solid angle, the measure of the state's
coordinates), and projected onto the incident state's hat nodes. A point deposit would leave nodes of the incident
state empty where the receiver elements are coarser than its nodes.

Source state. A relation built on a carrier that holds the transport carrier's surfaces first and the scene's
emitting surfaces after them (``coflo.physical.mesh_scene.MeshSceneAdapter.emitters``) has links that leave an
emitting surface. They give the source state s (the incident state of the light that arrives straight from the
sources) from the emitted radiance, without tracing: ``source()``. Such a relation can be the coupling's own one
(links to or from an emitting surface are then not part of C) or a second one restricted to those links
(``source=``; ``scene_coupling`` builds this form). Emitters handled this way: surfaces with a constant emitted
radiance on their front side.

Weighted charts (mesh charts of the atlas partition, whose area density varies along u): a node's radiance is its
value over its own mass (``carrier.node_mass``), and the mean of the state over a chart cell, like the spread of a
cell's flux over the nodes, is taken under the chart's area density (``chart_cell_means``).

Mesh surfaces block in the relation that ``scene_coupling`` makes (``occluder``, coflo.transport.links).

Covered parts of a patch (``exposure``, coflo.transport.exposure): where an object rests on a surface, the links
already carry the blocking (the segments that start or end under the object are blocked), so the sender's radiance
must be that of the exposed part of its cell, and the flux of a receiver cell lands on its exposed part. Without the
exposure the sender's radiance is the state's lumped value, which is lowered a second time by the covered share of
the hats, and the flux is spread under the object.

Split states (coflo.transport.split_states): on a flat patch, whose state has no direction, an entry needs neither the
direction at the sender nor the footprint at the receiver. C on these states is one kernel over the entries
(coflo.transport.coupling_kernel); what follows here on tensors is C on dense states, the reference of that kernel.

Limits of this version: the outgoing radiance is taken at one direction per link, so a receiver element that is large
as seen from the sender does not resolve a narrow outgoing lobe; domain boundaries with ray interfaces and exit rays
are not handled.
"""

import math

import torch

from ..geometry.surfaces import SurfaceCarrier
from ..physical.cuda_kernel import upload
from .field import FunctionalField


def hat_means(lo, hi, n):
    """Mean over [lo, hi] (inside [0, 1]) of each of the n hat functions on [0, 1], [N, n]; the hats' values at the
    point where hi == lo. Each row sums to one. The interval is cut at the hat's top, and each part counts with its
    share of the length and the hat's value at its middle, so that short intervals lose no digits (float32 will do)."""
    node = torch.arange(n, device=lo.device, dtype=lo.dtype)
    a, b = lo[:, None] * (n - 1) - node, hi[:, None] * (n - 1) - node
    a0, b0, a1, b1 = a.clamp(-1, 0), b.clamp(-1, 0), a.clamp(0, 1), b.clamp(0, 1)
    width = b - a
    box = ((b0 - a0) * (1 + .5 * (a0 + b0)) + (b1 - a1) * (1 - .5 * (a1 + b1))) / width.clamp_min(1e-30)
    return torch.where(width > 0, box, (1 - .5 * (a + b).abs()).clamp_min(0))


def hat_stencil(points, nodes):
    """The four nodes of a [0, 1]^2 lattice (nodes x nodes) around the points [n, 2] and their hat weights: ([n, 4],
    [n, 4])."""
    x = points.clamp(0, 1) * (nodes - 1)
    lower = x.long().clamp_max(nodes - 2)
    f = x - lower
    a, b = f[:, :1], f[:, 1:]
    w = torch.cat(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), 1)
    return (lower[:, 0] * nodes + lower[:, 1])[:, None] + torch.tensor([0, 1, nodes, nodes + 1]).to(points.device, non_blocking=True), w


def cell_means(level, n, device):
    """Mean of the n x n spatial hats over each cell of a patch at a level: [4^level, n, n], cells in (i, j) order."""
    m = 1 << level
    edge = torch.arange(m + 1, device=device, dtype=torch.float64) / m
    w = hat_means(edge[:-1], edge[1:], n)                                        # [m, n]
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(m * m, n, n).float()


def chart_cell_means(carrier, level, n, sub=32):
    """As cell_means under the area density of each patch's chart: [NP, 4^level, n, n]. Along u the mean of a hat
    over a cell is weighted by the chart density (carrier.chart_density); a cell without area takes the plain mean.
    Kept on the carrier: the charts do not change with the poses."""
    cache = carrier.__dict__.setdefault("_chart_cell_means", {})
    if (level, n, sub) not in cache:
        cache[(level, n, sub)] = _chart_cell_means(carrier, level, n, sub)
    return cache[(level, n, sub)]


def _chart_cell_means(carrier, level, n, sub):
    m, P, dev = 1 << level, int(carrier.NP), carrier.device
    K = m * sub
    u = (torch.arange(K, dtype=torch.float64, device=dev) + .5) / K
    p = torch.arange(P, device=dev).repeat_interleave(K)
    q = torch.full((len(p), 4), .5, dtype=torch.float64, device=dev)
    q[:, 0] = u.repeat(P)
    w = carrier.chart_density(p, q).view(P, m, sub).clamp_min(0)
    hat = (1 - (u[:, None] * (n - 1) - torch.arange(n, dtype=torch.float64, device=dev)[None]).abs()).clamp_min(0).view(m, sub, n)
    total = w.sum(-1, keepdim=True)
    wu = torch.where(total > 0, torch.einsum("pms,msn->pmn", w, hat) / total.clamp_min(1e-300), hat.mean(1)[None])
    edge = torch.arange(m + 1, device=dev, dtype=torch.float64) / m
    wv = hat_means(edge[:-1], edge[1:], n)
    return (wu[:, :, None, :, None] * wv[None, None, :, None, :]).reshape(P, m * m, n, n).float()


def node_mass_ratio(carrier, n):
    """[NP, n]: plain hat volume over the chart's node mass per u node (0 for a node without area), or None on
    uniform charts. A node's radiance on a weighted chart is its value over (node volume x cell measure) times this."""
    mass = getattr(carrier, "node_mass", lambda size: None)(n)
    if mass is None:
        return None
    plain = mass.new_full((n,), 1 / (n - 1))
    plain[0] *= .5
    plain[-1] *= .5
    return torch.where(mass > 0, plain[None] / mass.clamp_min(1e-300), torch.zeros_like(mass)).float()


class LinkCoupling:
    """C of one carrier pose from a link relation with angle data; follows the relation through its updates."""

    def __init__(self, relation, carrier=None, emitters=None, source=None, exposure=None, incident_nodes=7):
        """carrier: the transport carrier, when the relation's carrier holds emitting surfaces after its surfaces.
        source: a second relation whose links leave the emitting surfaces (default: the relation itself).
        emitters: {shape id of an emitting surface of the source relation's carrier: emitted RGB radiance}.
        exposure: the Exposure of the transport carrier (see the module text); incident_nodes: the spatial nodes of
        the incident states the outgoing states are responses to (the exposure's shares depend on it)."""
        self.exposure, self.incident_nodes = exposure, int(incident_nodes)
        for r in (relation, source):
            if r is not None and not getattr(r, "angles", False):
                raise ValueError("the relation must be built with angles=True")
        self.rel, self.car = relation, carrier if carrier is not None else relation.car
        self.src = source if source is not None else relation
        n = self.car.NP
        for full in {id(r.car): r.car for r in (self.rel, self.src)}.values():
            if full is not self.car and (full.NP < n or not torch.equal(full.patch_surface[:n], self.car.patch_surface)
                                         or not torch.allclose(full.patch_area[:n], self.car.patch_area)):
                raise ValueError("a relation's carrier must hold the transport carrier's patches first")
        full = self.src.car
        self.emitted = torch.zeros((full.NP, 3), dtype=torch.float32, device=full.device)
        for name, rgb in (emitters or {}).items():
            rows = full.patch_surface == full.index[name]
            if bool((rows[:n]).any()):
                raise ValueError(f"emitter {name!r} is a surface of the transport carrier")
            self.emitted[rows] = torch.as_tensor(rgb, dtype=torch.float32, device=full.device)
        self.has_sources = bool(emitters)
        self.lights = {}                                                         # emitting surfaces that block: pose
        self._tables, self._kernel = {}, None

    def _entries(self, sources):
        """Entries of C (both ends on the transport carrier), or those that leave an emitting surface; None: all."""
        rel, cells = (self.src if sources else self.rel), self.car.NP * self.car.NB
        if self.car is rel.car:
            return None if not sources else torch.zeros(0, dtype=torch.long, device=self.car.device)
        inside = rel.row < cells
        return torch.nonzero(inside & ((rel.col >= cells) if sources else (rel.col < cells)))[:, 0]

    def update(self, emitters=(), wait=True):
        """After rigid edits of the transport carrier (set_pose): carry the poses to the relations' carriers and bring
        the relations up to date. emitters: the scene's emitting surfaces as they are now (adapter.emitters); one that
        has moved since blocks, and sends, at its new pose. Returns the relations' update reports. wait=False: does not wait for what a relation finds that can be used before (ClusterRelation.update);
        ``settle`` has to be asked before the results count."""
        car = self.car
        reports = []
        for spec, _ in emitters:
            pose = _pose_of(spec)
            if spec.shape_id not in self.lights:
                raise ValueError(f"the relation was built without the emitting surface {spec.shape_id!r}")
            if not torch.equal(pose, self.lights[spec.shape_id]):
                k = list(self.lights).index(spec.shape_id)
                if self.exposure is not None:
                    self.exposure.place(k, pose)
                self.rel.place_fixed(k, torch.linalg.inv(pose))
                self.lights[spec.shape_id] = pose
                if self.src is not self.rel:
                    self.src.car.set_pose(spec.shape_id, pose)
        if self.exposure is not None:
            self.exposure.update()
        for rel in {id(r): r for r in (self.rel, self.src)}.values():
            if rel.car is not car:
                for spec, (pose, _) in zip(car.specs, car.world):
                    rel.car.set_pose(spec.shape_id, pose)
            reports.append(rel.update(wait) if hasattr(rel, "settle") else rel.update())
        return reports

    def ahead(self, poses=True):
        """Sends off what of update() asks the poses alone, where the relation can do that (ClusterRelation.ahead)."""
        if hasattr(self.rel, "ahead"):
            self.rel.ahead(poses)

    def settle(self):
        """Whether what was computed with the relation since the last update holds (see ClusterRelation.settle; other relations have been waited for)."""
        return not hasattr(self.rel, "settle") or self.rel.settle()

    def form_factors(self):
        """(F [NP, NP], open share [NP]) of the current poses, from the entries of C: F[r, s] is the share of patch r's
        directions (mean over its area, in projected solid angle) that see patch s; the open share is the rest. The
        numbers coflo.transport.relations.form_factors finds by tracing rays, also on a covered part of a patch: a ray
        that starts there finds no front side, and counts as open."""
        rel, car, NB, P = self.rel, self.car, self.car.NB, self.car.NP
        entries = self._entries(False)
        if entries is None and hasattr(rel, "shares"):
            F = rel.shares(P)
            return F, (1 - F.sum(1)).clamp_min(0)
        pick = (lambda v: v) if entries is None else (lambda v: v[entries])
        row = pick(rel.row)
        r, s = torch.div(row, NB, rounding_mode="floor"), torch.div(pick(rel.col), NB, rounding_mode="floor")
        share = car.bin_projected.float()[row - r * NB] * pick(rel.coef) / math.pi
        F = torch.zeros(P * P, dtype=torch.float32, device=car.device).index_add_(0, r * P + s, share).view(P, P)
        return F, (1 - F.sum(1)).clamp_min(0)

    def patch_geometry(self, response, frame):
        """The inputs of a Global generator (coflo.transport.generator.PatchGeometry) at the current poses. What belongs
        to the surfaces is kept: the response features [NP, 16] and the patches' centres and frames, which the relation
        holds in the surfaces' rest frames and the poses carry to the world. The poses' own part, the form factors,
        comes from the entries of C. frame: (centre, half extent) of the positions, as the generator was trained.
        While the relation has not changed since the last call, this is the same object."""
        from .generator import PatchGeometry, bin_directions
        car, NB = self.car, self.car.NB
        state = (getattr(self.rel, "version", None), car.pose_revision, id(response), str(frame))
        kept = self._tables.get("geometry")
        if state[0] is not None and kept is not None and kept[0] == state and kept[1] is response:
            return kept[2]
        point, n, t, b = (v[:car.NP] for v in self.rel.patch_frames())
        if "directions" not in self._tables:                                     # the bins' middles in the local frame
            middle = torch.full((NB,), .5, dtype=point.dtype, device=car.device)
            self._tables["directions"] = bin_directions(car.nz, car.nphi, torch.arange(NB, device=car.device), middle, middle)
        local, (centre, scale) = self._tables["directions"], frame
        F, open_share = self.form_factors()
        x = torch.cat(((point - upload(centre, point.dtype)) / float(scale), n, t,
                       (torch.log(car.patch_area.to(point.dtype)) + 3)[:, None], response.to(point.dtype), open_share.to(point.dtype)[:, None]), 1)
        world = t[:, None] * local[None, :, :1] + b[:, None] * local[None, :, 1:2] + n[:, None] * local[None, :, 2:]
        geometry = PatchGeometry.from_dict(dict(x=x.float(), bin_world=world.float(), bin_local=local.float(), F=F), device=car.device)
        self._tables["geometry"] = state, response, geometry
        return geometry

    def _exposed(self):
        """The exposure, when any patch of the carrier has a covered part (brought up to the carrier's poses)."""
        ex = self.exposure
        if ex is None:
            return None
        ex.update()
        return ex if len(ex.partial) else None

    def radiance(self, outgoing, chunk=1 << 20, entries=None, relation=None):
        """Outgoing radiance of every entry's sender element towards its receiver, [entries, 3]. A state on some
        patches (coflo.transport.split_states.PatchField) needs entries whose senders are among them. relation: whose entries (col, sender, ang), when not those of the coupling's own."""
        rel, car, NB = self.rel if relation is None else relation, self.car, self.car.NB
        count = len(rel.col) if entries is None else len(entries)
        S, A = outgoing.lattice.sizes[0], outgoing.lattice.sizes[2]
        held = getattr(outgoing, "patches", None)                                # the patches the state has rows for
        NP, area = (car.NP, car.patch_area) if held is None else (len(held), car.patch_area[held])
        ratio = node_mass_ratio(car, S)                                          # weighted charts: per node [NP, S * S]
        if ratio is not None:
            ratio = (ratio if held is None else ratio[held])[:, :, None].expand(NP, S, S).reshape(NP, S * S)
        # radiance at a node = value / (node volume * cell measure). The node volume is a product over the axes; the
        # factors are applied to what is read, so that no second copy of the state is held
        volume = outgoing._node_volume.view(S * S, A * A)
        per_place, per_direction = (1 / volume[:, 0]).float(), (volume[0, 0] / volume[0]).float()
        per_cell = 1 / (area[:, None] * car.bin_projected[None]).reshape(-1).float()
        values = outgoing.values.view(NP * NB, S * S, A * A * 3)
        # sender cells wider than the node spacing take the mean of the state over the cell, from a table of these cells
        coarse = [l for l in range(8) if (1 << l) < S - 1]
        K = _first_cell(len(coarse))
        if coarse:
            if ratio is None:
                means = torch.cat([cell_means(l, S, car.device).view(-1, S * S) for l in coarse]) * per_place
                means = means.expand(NP * NB, K, S * S)
            else:
                means = torch.cat([chart_cell_means(car, l, S).view(car.NP, -1, S * S) for l in coarse], 1)
                means = (means if held is None else means[held]) * ratio[:, None, :] * per_place
                means = means[:, None].expand(NP, NB, K, S * S).reshape(NP * NB, K, S * S)
            table = torch.bmm(means, values)
        ex, bare = self._exposed(), None
        if ex is not None:
            # patches with a covered part: the moments of the exposed part of each node (a copy of those rows), and
            # their mean over the exposed part of each cell
            on = ex.partial if held is None else ex.partial[outgoing.lattices.cls[ex.partial] >= 0]     # with rows here
            at = on if held is None else outgoing.lattices.local[on]
            own_row = torch.full((car.NP,), -1, dtype=torch.long, device=car.device)                    # row in ``bare``
            own_row[on] = torch.arange(len(on), device=car.device)
            if len(on):
                bare = ex.normalise(values.view(NP, NB, S * S, A * A, 3)[at], self.incident_nodes, S, patches=on).flatten(3)
                if coarse:
                    means = torch.cat([ex.cell_means(l, S) for l in coarse], 1)[ex.row[on]] * per_place
                    means = means if ratio is None else means * ratio[at][:, None, :]
                    table.view(NP, NB, K, A * A * 3)[at] = torch.einsum("pcs,pbsx->pbcx", means, bare)
                bare = bare.reshape(-1, 3)
        nodes = values.view(-1, 3)
        out = torch.empty((count, 3), dtype=torch.float32, device=car.device)
        for c0 in range(0, count, chunk):
            sl_ = slice(c0, c0 + chunk)
            at_ = sl_ if entries is None else entries[sl_]                       # a relation's entries are not copied as a whole
            col, code, ang = rel.col[at_].long(), rel.sender[at_], rel.ang[at_]
            sender = torch.div(col, NB, rounding_mode="floor")
            if held is not None:
                col = outgoing.lattices.local[sender] * NB + col % NB
            level = code >> 16
            ia, wa = hat_stencil(ang[:, 4:6], A)                                 # [n, 4] angular nodes
            wa = wa * per_direction[ia] * per_cell[col][:, None]
            value = torch.empty((len(col), 3), dtype=torch.float32, device=car.device)
            m = torch.nonzero(level < len(coarse))[:, 0]
            if len(m):
                cell = (col[m] * K + _cell_number(code[m])) * A * A
                value[m] = torch.bmm(wa[m][:, None], table.view(-1, 3)[cell[:, None] + ia[m]])[:, 0]
            m = torch.nonzero(level >= len(coarse))[:, 0]                        # inside one node interval: the centre
            if len(m):
                js, ws = hat_stencil(_cell_centre(code[m]), S)                   # [n, 4] spatial nodes
                ws = ws * per_place[js]
                if ratio is not None:
                    ws = ws * ratio[torch.div(col[m], NB, rounding_mode="floor")[:, None], js]
                node = lambda rows, k: ((((rows * S * S)[:, None] + js[k]) * A * A)[:, :, None] + ia[m[k]][:, None, :]).view(-1, 16)
                got = nodes[node(col[m], slice(None))]                           # [n, 4 x 4, 3]
                if bare is not None:                                             # senders on patches with a covered part
                    own = own_row[sender[m]]
                    k = torch.nonzero(own >= 0)[:, 0]
                    if len(k):
                        got[k] = bare[node(own[k] * NB + col[m[k]] % NB, k)]
                value[m] = torch.bmm((ws[:, :, None] * wa[m][:, None, :]).view(-1, 1, 16), got)[:, 0]
            out[sl_] = value
        return out

    @property
    def fans(self):
        """Whether the relation keeps how the light of its links lies over curved receivers (KernelLinkRelation, ``fans``)."""
        return getattr(self.rel, "fans", None) is not None

    writes_later = True                         # apply() takes ``later``

    def apply(self, outgoing, incident=None, chunk=1 << 18, unread=None, over=False, seen=False, later=False):
        """incident += C outgoing (a new incident (7, 7) state without ``incident``; over: = in place of +=). unread: [NP] bool,
        patches on which the result is not used; split states receive nothing there. seen: the result is looked at, point by point, and not coupled on: where the relation
        keeps ``fans``, the light of an entry then lies on a curved receiver as its link says, not evenly over the element. later: split states may keep the light of their lobed patches aside,
        for a caller who writes something over them next, or answers them (coflo.transport.split_states.Later)."""
        seen = seen and self.fans
        if hasattr(outgoing, "split"):
            return self._apply_split(outgoing, incident, unread, over, seen, later)
        if over:
            incident.values.zero_()
        entries = self._entries(False)
        L, cells = self.radiance(outgoing, entries=entries), None
        if seen:
            L, entries, cells = self._laid(L, entries)
        incident = self._deposit(L, entries, incident, chunk, cells=cells)
        if getattr(self.rel, "clusters", None) is not None:
            from .cluster_relation import crossed
            incident = crossed(self, outgoing, incident, seen, chunk)
        return incident

    def _laid(self, L, entries):
        """The entries with the radiance L, those with a fan as one for every cell of the second level that they reach: (L, entries, their cells as Links' elements)."""
        rel, car = self.rel, self.car
        entries = torch.arange(len(rel.row), device=car.device) if entries is None else entries
        code, fan = rel.cell[entries].long(), rel.fans[entries].long()
        level, i, j = code >> 16, (code >> 8) & 255, code & 255
        light = (fan[:, :, None] >> torch.tensor([0, 8, 16, 24], device=car.device)) & 255                      # [n, 4, 4]: byte j of number i
        has = (light.sum((1, 2)) > 0) & (level <= 1)
        k = torch.nonzero(has)[:, 0]
        light, level, i, j = light[k].float(), level[k], i[k], j[k]
        sub = torch.arange(4, device=car.device)
        size = torch.full((len(k), 4), .25, device=car.device)                                                  # the area of the four columns of an element, as shares of its own
        if rel.tab.profile is not None:
            p, prof = torch.div(rel.row[entries[k]], car.NB, rounding_mode="floor").long(), rel.tab.profile.float()
            size = prof[p[:, None], (4 << level)[:, None] - 1 + 4 * i[:, None] + sub] / prof[p, (1 << level) - 1 + i][:, None].clamp_min(1e-20)
        share = light * size[:, :, None] * .25                                                                   # of the entry's light, on 4 x 4 cells of its element
        share = share / (share.sum((1, 2), keepdim=True) if rel.by_size else light.mean((1, 2), keepdim=True))
        cell = (2 << 16) | (((4 * i[:, None] + sub) >> level[:, None])[:, :, None] << 8) | ((4 * j[:, None] + sub) >> level[:, None])[:, None]
        rest = torch.nonzero(~has)[:, 0]
        return (torch.cat((L[rest], (L[k][:, None, None] * share[..., None]).reshape(-1, 3))), torch.cat((entries[rest], entries[k].repeat_interleave(16))),
                torch.cat((code[rest], cell.reshape(-1))).to(rel.cell.dtype))

    def source(self, incident=None, chunk=1 << 18):
        """incident += s, the light arriving straight from the emitting surfaces (a new incident (7, 7) state without
        ``incident``)."""
        if not self.has_sources:
            raise ValueError("no emitting surface was given")
        if hasattr(incident, "split"):
            return self._source_split(incident, chunk)
        entries = self._entries(True)
        return self._deposit(self.emitted[self.src.col[entries] // self.car.NB], entries, incident, chunk, self.src)

    def _deposit(self, L, entries, incident, chunk, relation=None, cells=None):
        """The flux of the entries with sender radiance L, spread over their receiver cells and footprint boxes. cells: other receiver cells than the entries' own, one for each of L."""
        car, NB = self.car, self.car.NB
        rel = relation if relation is not None else self.rel
        if incident is None:
            incident = FunctionalField(car, 7, 7)
        if not len(L):
            return incident
        S, A = incident.lattice.sizes[0], incident.lattice.sizes[2]
        held = getattr(incident, "patches", None)                                # the patches the state has rows for
        at_ = (lambda k: k) if entries is None else (lambda k: entries[k])       # number among L -> entry of the relation
        level = (cells >> 16).to(torch.int8) if cells is not None else torch.cat([(rel.cell[slice(c0, c0 + (1 << 22)) if entries is None else entries[c0:c0 + (1 << 22)]] >> 16).to(torch.int8)
                           for c0 in range(0, len(L), 1 << 22)])
        out = incident.values.view(-1, NB, S * S, A * A * 3)
        weighted = getattr(car, "node_mass", lambda size: None)(S) is not None
        ex = self._exposed()
        for l in torch.unique(level).tolist():
            # the flux per receiver cell of this level, on the patches that have such cells; then cells -> the spatial
            # nodes they cover
            sel = torch.nonzero(level == l)[:, 0]
            here = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
            for c0 in range(0, len(sel), 1 << 22):
                here[torch.div(rel.row[at_(sel[c0:c0 + (1 << 22)])], NB, rounding_mode="floor")] = True
            pl = torch.nonzero(here)[:, 0]
            local = torch.cumsum(here, 0) - 1
            C = 1 << (2 * l)
            part = torch.zeros((len(pl) * NB * C, A * A * 3), dtype=torch.float32, device=car.device)
            for c0 in range(0, len(sel), chunk):
                k = sel[c0:c0 + chunk]
                e = at_(k)
                row, code = rel.row[e], rel.cell[e] if cells is None else cells[k]
                patch = torch.div(row, NB, rounding_mode="floor")
                bins = row - patch * NB
                flux = (car.patch_area[patch] * car.bin_projected[bins]).float()[:, None] * rel.coef[e][:, None] * L[k]
                w = _boxes(rel.ang[e], A)
                w = w[:, :A, None, None] * (w[:, A:, None] * flux[:, None, :])[:, None]
                cell = (local[patch] * NB + bins) * C + (((code >> 8) & 255).long() << l) + (code & 255).long()
                part.index_add_(0, cell, w.view(-1, A * A * 3))
            part = part.view(len(pl), NB, C, A * A * 3)
            shared = None if weighted else cell_means(l, S, car.device).view(1, -1, S * S)
            covered = torch.full_like(pl, -1) if ex is None else ex.row[pl]      # a covered part takes no flux
            to = pl if held is None else incident.lattices.local[pl]
            for c0 in range(0, len(pl), 128):
                sl_ = slice(c0, c0 + 128)
                n, own = len(pl[sl_]), torch.nonzero(covered[sl_] >= 0)[:, 0]
                R = chart_cell_means(car, l, S).view(car.NP, -1, S * S)[pl[sl_]] if weighted else shared.expand(n, -1, -1)
                if len(own):
                    R = R.clone()
                    R[own] = ex.cell_means(l, S)[covered[sl_][own]]
                if weighted or len(own):
                    R = R[:, None].expand(n, NB, C, S * S).reshape(n * NB, C, S * S)
                else:
                    R = shared.expand(n * NB, C, S * S)
                flux = part[sl_].reshape(n * NB, C, A * A * 3)
                first, last = int(to[c0]), int(to[c0 + n - 1])
                if last - first == n - 1 and out.dtype == flux.dtype:            # consecutive rows: in place
                    out[first:last + 1].view(n * NB, S * S, A * A * 3).baddbmm_(R.mT, flux)
                else:
                    out.index_add_(0, to[sl_], torch.bmm(R.mT, flux).view(n, NB, S * S, A * A * 3).to(out.dtype))
            del part
        return incident

    # ------------------------------------------------------------------------------------------------ split states
    def _spread(self, flux, incident, top):
        """The flux on the cells (levels 0 .. top) of the flat patches [patches x cells, 3] onto the nodes of the state."""
        car, split, S = self.car, incident.split, incident.nodes[0]
        flux = flux.view(len(split.flat_patches), -1, 3)
        key = ("cells", S, top)
        if key not in self._tables:
            self._tables[key] = torch.cat([cell_means(l, S, car.device).view(-1, S * S) for l in range(top + 1)])
        if getattr(car, "node_mass", lambda size: None)(S) is None:
            out = torch.matmul(self._tables[key].T, flux)
        else:
            out = torch.zeros_like(incident.flat)
            for l in range(top + 1):
                mean = chart_cell_means(car, l, S).view(car.NP, -1, S * S)[split.flat_patches]
                out += torch.matmul(mean.mT, flux[:, _first_cell(l):_first_cell(l + 1)])
        ex = self._exposed()
        if ex is not None:                                                       # a covered part takes no flux
            on = ex.partial[split.flat[ex.partial]]
            if len(on):
                at = split.row[on]
                part = 0
                for l in range(top + 1):
                    part = part + torch.matmul(ex.cell_means(l, S)[ex.row[on]].mT, flux[at][:, _first_cell(l):_first_cell(l + 1)])
                out[at] = part
        incident.flat.add_(out)

    def _apply_split(self, outgoing, incident, unread=None, over=False, fans=False, later=False):
        """C on split states, in one kernel (coflo.transport.coupling_kernel)."""
        from .coupling_kernel import SplitCoupling
        split = outgoing.split
        if incident is None:
            from .split_states import INCIDENT, SplitField
            incident, over = SplitField.unset(split, INCIDENT), True
        if self._kernel is None or self._kernel.split is not split:
            self._kernel = SplitCoupling(self, split, incident.nodes, outgoing.nodes)
        return self._kernel.apply(outgoing, incident, unread, over, fans, later)

    def _source_split(self, incident, chunk):
        split, car, rel = incident.split, self.car, self.src
        entries = self._entries(True)
        entries = torch.arange(len(rel.row), device=car.device) if entries is None else entries
        row, code, ang = rel.row[entries], rel.cell[entries], rel.ang[entries]
        rp = torch.div(row, car.NB, rounding_mode="floor")
        emitted = self.emitted[torch.div(rel.col[entries], car.NB, rounding_mode="floor")]
        flux = (car.patch_area[rp] * car.bin_projected[row - rp * car.NB]).float()[:, None] * rel.coef[entries][:, None] * emitted
        flat = split.flat[rp]
        k = torch.nonzero(flat)[:, 0]
        if len(split.flat_patches):
            top = int(code.amax()) >> 16 if len(code) else 0
            cells = torch.zeros((len(split.flat_patches) * _first_cell(top + 1), 3), dtype=torch.float32, device=car.device)
            self._spread(cells.index_add_(0, split.row[rp[k]] * _first_cell(top + 1) + _cell_number(code[k]), flux[k]), incident, top)
        lobed = ~flat & (split.slots[rp] < -len(split.full_patches))
        k = torch.nonzero(~flat & ~lobed)[:, 0]
        if len(k):
            self._deposit(emitted[k], entries[k], incident.full, chunk, rel)
        k = torch.nonzero(lobed)[:, 0]
        if len(k):
            with incident.by_direction() as field:
                self._deposit(emitted[k], entries[k], field, chunk, rel)
        if incident.moments is not None:                                         # flux and first moments of the entries
            w = torch.stack((torch.ones(len(code), device=car.device), *_cell_centre(code).unbind(1), ang[:, 0], ang[:, 2]), 1)
            at = row[:, None].long() * 5 + torch.arange(5, device=car.device)
            incident.moments.index_add_(0, at.reshape(-1), (w[:, :, None] * flux[:, None, :]).reshape(-1, 3).to(incident.moments.dtype))
        return incident


def _boxes(ang, nodes):
    """[n, 2 x nodes]: the part of the footprint box of an entry that falls to each hat of the receiver bin, along its two
    coordinates (relation entries' ``ang``)."""
    side = lambda k: hat_means((ang[:, k] - ang[:, k + 1]).clamp(0, 1), (ang[:, k] + ang[:, k + 1]).clamp(0, 1), nodes)
    return torch.cat((side(0), side(2)), 1)


def _cell_number(code):
    """The number of an element (level << 16 | i << 8 | j) among the cells of all levels of its patch."""
    level = code >> 16
    return _first_cell(level) + (((code >> 8) & 255) << level) + (code & 255)


def _cell_centre(code):
    """[n, 2]: the centre (u, v) of an element in its patch."""
    size = torch.pow(torch.tensor(.5, device=code.device), (code >> 16).float())
    return torch.stack(((((code >> 8) & 255).float() + .5) * size, ((code & 255).float() + .5) * size), 1)


def _first_cell(level):
    """Number of the first cell of a level when the cells of a patch are counted level after level: (4^level - 1) / 3."""
    return ((1 << (2 * level)) - 1) // 3


def scene_coupling(adapter, carrier, *, source=True, ordered=False, lobes=None, lobe_floor=.25, exposure=None,
                   fans=False, **settings):
    """The link coupling of an adapter's scene: the relation among the carrier's surfaces, with the scene's emitting
    surfaces (adapter.emitters) as fixed blockers, and, with ``source``, a second relation of the links that leave the
    emitting surfaces, which gives the source state. settings: the relation's parameters (eps, max_level, ...).
    ordered=True keeps the entries in the order a generator's gather_full needs.
    lobes: per surface of the carrier, the half-angle (radians) of its response lobe
    (coflo.physical.response_sampling.lobe_half_angles; 0 for a delta response). A lobe narrower than a direction bin
    keeps the angular detail of the light that arrives, so the sender elements of the links that leave such a surface,
    and of the light's links that arrive on it, are split further (LinkRelation lobe_s, lobe_r): by the lobe's solid
    angle as a fraction of a bin, not below lobe_floor. None: every surface counts as a bin or wider.
    Every rectangle of the carrier blocks (the relation's ``free``), unless settings name the blocking rectangles: a
    rectangle that stands in the scene hides what is behind it, and one that closes the scene hides nothing, at no
    measured cost (WL101 near-mirror room, 2026-12-25: its standing panel left out made the image 15 % too bright).
    exposure: the carrier's Exposure (coflo.transport.exposure), for the covered parts of its patches.
    fans: the relation among the carrier's surfaces keeps how the light of its links lies over curved receivers, for states that are looked at (LinkCoupling.apply, ``seen``)."""
    from .links_kernels import KernelLinkRelation
    settings.setdefault("free", [s.shape_id for s in carrier.specs if s.kind == "rect"])
    settings.setdefault("occluder", any(s.kind == "mesh" for s in carrier.specs))            # meshes block
    lights = list(getattr(adapter, "emitters", ()))
    poses = {s.shape_id: _pose_of(s) for s, _ in lights}
    lobe = None
    if lobes is not None:
        lobe = torch.as_tensor(lobes, dtype=torch.float64, device=carrier.device) / (math.pi / carrier.nphi)
        lobe = (lobe.clamp(max=1.) ** 2).clamp_min(lobe_floor)
    settings = dict(settings, exposure=exposure)
    relation = KernelLinkRelation(carrier, angles=True, ordered=ordered, lobe_s=lobe, fans=fans, **settings,
                                  fixed=[(s.kind, torch.linalg.inv(poses[s.shape_id])) for s, _ in lights])
    if not (source and lights):
        coupling = LinkCoupling(relation, exposure=exposure)
        coupling.lights = poses
        return coupling
    full = SurfaceCarrier(list(carrier.specs) + [s for s, _ in lights], device=carrier.device)
    for spec, (pose, _) in zip(carrier.specs, carrier.world):                   # the carrier may have been edited already
        full.set_pose(spec.shape_id, pose)
    wide = torch.ones(len(lights), dtype=torch.float64, device=carrier.device)
    leaving = KernelLinkRelation(full, angles=True, ordered=False, senders=[s.shape_id for s, _ in lights],
                                 receivers=[s.shape_id for s in carrier.specs],
                                 lobe_r=None if lobe is None else torch.cat((lobe, wide)), **settings)
    coupling = LinkCoupling(relation, source=leaving, emitters={s.shape_id: rgb for s, rgb in lights}, exposure=exposure)
    coupling.lights = poses
    return coupling


def cluster_coupling(scene, carrier, *, lobes=None, lobe_floor=.25, exposure=None, **settings):
    """The link coupling of a scene for kernels (coflo.physical.scene_kernel.KernelScene) over a ClusterRelation: links from clusters of patches for what is far, rays for what is near. lobes, exposure: as scene_coupling;
    settings: the relation's (eps, eps_r)."""
    from .cluster_relation import ClusterRelation
    lobe = None if lobes is None else (torch.as_tensor(lobes, dtype=torch.float64, device=carrier.device) / (math.pi / carrier.nphi)).clamp(max=1.).square().clamp_min(lobe_floor)
    return LinkCoupling(ClusterRelation(scene, carrier, lobe_s=lobe, exposure=exposure, **settings), exposure=exposure)


def _pose_of(spec):
    return torch.as_tensor(spec.to_world, dtype=torch.float64).reshape(4, 4).cpu()
