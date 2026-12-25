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

Mesh surfaces: ``scene_coupling`` gives the relation the scene's segment test, so meshes block (see
``coflo.transport.links``).

Covered parts of a patch (``exposure``, coflo.transport.exposure): where an object rests on a surface, the links
already carry the blocking (the segments that start or end under the object are blocked), so the sender's radiance
must be that of the exposed part of its cell, and the flux of a receiver cell lands on its exposed part. Without the
exposure the sender's radiance is the state's lumped value, which is lowered a second time by the covered share of
the hats, and the flux is spread under the object.

Limits of this version: the outgoing radiance is taken at one direction per link, so a receiver element that is large
as seen from the sender does not resolve a narrow outgoing lobe; domain boundaries with ray interfaces and exit rays
are not handled.
"""

import math

import torch

from ..geometry.surfaces import SurfaceCarrier
from .field import FunctionalField


def hat_means(lo, hi, n):
    """Mean over [lo, hi] (inside [0, 1]) of each of the n hat functions on [0, 1], [N, n]; the hats' values at the
    point where hi == lo. Each row sums to one."""
    d = 1.0 / (n - 1)
    x = torch.arange(n, device=lo.device, dtype=lo.dtype) * d

    def integral(v):
        t = ((v[:, None] - x[None]) / d).clamp(-1, 1)
        return d * torch.where(t <= 0, .5 * (t + 1) ** 2, .5 + t - .5 * t * t)

    width = hi - lo
    box = (integral(hi) - integral(lo)) / width.clamp_min(1e-12)[:, None]
    point = (1 - ((lo + hi)[:, None] / 2 - x[None]).abs() / d).clamp_min(0)
    return torch.where((width > 1e-6)[:, None], box, point)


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

    def _entries(self, sources):
        """Entries of C (both ends on the transport carrier), or those that leave an emitting surface; None: all."""
        rel, cells = (self.src if sources else self.rel), self.car.NP * self.car.NB
        if self.car is rel.car:
            return None if not sources else torch.zeros(0, dtype=torch.long, device=self.car.device)
        inside = rel.row < cells
        return torch.nonzero(inside & ((rel.col >= cells) if sources else (rel.col < cells)))[:, 0]

    def update(self):
        """After rigid edits of the transport carrier (set_pose): carry the poses to the relations' carriers and bring
        the relations up to date. Returns the relations' update reports."""
        car = self.car
        reports = []
        if self.exposure is not None:
            self.exposure.update()
        for rel in {id(r): r for r in (self.rel, self.src)}.values():
            if rel.car is not car:
                for i, spec in enumerate(car.specs):
                    if not torch.equal(car._matrices[i][0], rel.car._matrices[i][0]):
                        rel.car.set_pose(spec.shape_id, car._matrices[i][0])
            reports.append(rel.update())
        return reports

    def _exposed(self):
        """The exposure, when any patch of the carrier has a covered part (brought up to the carrier's poses)."""
        ex = self.exposure
        if ex is None:
            return None
        ex.update()
        return ex if len(ex.partial) else None

    def radiance(self, outgoing, chunk=1 << 20, entries=None):
        """Outgoing radiance of every entry's sender element towards its receiver, [entries, 3]."""
        rel, car = self.rel, self.car
        count = len(rel.col) if entries is None else len(entries)
        S, A = outgoing.lattice.sizes[0], outgoing.lattice.sizes[2]
        ratio = node_mass_ratio(car, S)                                          # weighted charts: [NP, S] along u
        ex = self._exposed()
        cells = car.NP * car.NB
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(cells).float()
        # radiance at a node = value / (node volume * cell measure); the two factors are applied to what is read, so
        # that no second copy of the state is held
        per_node = 1 / outgoing._node_volume.float().view(S * S, A * A)
        per_cell = 1 / measure
        values = outgoing.values.view(cells, S * S, A * A, 3)
        coarse = [l for l in range(8) if (1 << l) < S - 1]                       # cells wider than the node spacing
        by_patch = values.view(car.NP, car.NB, S * S, A * A, 3)
        spread = 1 if ratio is None else ratio[:, :, None].expand(car.NP, S, S).reshape(car.NP, 1, S * S)
        table = {}
        for l in coarse:
            mean = cell_means(l, S, car.device).view(1, -1, S * S) if ratio is None else chart_cell_means(car, l, S).view(car.NP, -1, S * S) * spread
            table[l] = torch.empty((cells, mean.shape[1], A * A, 3), dtype=torch.float32, device=car.device)
            for p0 in range(0, car.NP, 64):                                      # a product with the whole state would copy it
                part = by_patch[p0:p0 + 64]
                m = mean.expand(len(part), -1, -1) if ratio is None else mean[p0:p0 + 64]
                table[l][p0 * car.NB:(p0 + len(part)) * car.NB] = torch.einsum("pcs,sa,pbsax->pbcax", m, per_node, part).flatten(0, 1) \
                    * per_cell[p0 * car.NB:(p0 + len(part)) * car.NB, None, None, None]
        if ratio is not None:
            ratio = ratio[:, :, None].expand(car.NP, S, S).reshape(car.NP, S * S)                   # per node
        bare = None
        if ex is not None:
            # patches with a covered part: the moments of the exposed part of each node (a copy of those rows), and
            # their mean over the exposed part of each cell
            pp = ex.partial
            bare = ex.normalise(values.view(car.NP, car.NB, S * S, A * A, 3)[pp], self.incident_nodes, S, patches=pp)
            spread = 1 if ratio is None else ratio[pp][:, None, :]
            for l in coarse:
                view = table[l].view(car.NP, car.NB, -1, A * A, 3)
                R = ex.cell_means(l, S) * spread
                for c0 in range(0, len(pp), 16):
                    sl_ = slice(c0, c0 + 16)
                    view[pp[sl_]] = torch.einsum("pcs,sa,pbsax->pbcax", R[sl_], per_node, bare[sl_]) \
                        * per_cell.view(car.NP, car.NB)[pp[sl_]][:, :, None, None, None]
            bare = bare.view(len(pp) * car.NB, S * S, A * A, 3)
        out = torch.empty((count, 3), dtype=torch.float32, device=car.device)
        pair = lambda v: torch.stack((1 - v, v), -1)
        for c0 in range(0, count, chunk):
            sl_ = slice(c0, c0 + chunk)
            at_ = sl_ if entries is None else entries[sl_]                       # a relation's entries are not copied as a whole
            col, wy, ang = rel.col[at_], rel.wy[at_], rel.ang[at_]
            level = ang[:, 6].long()
            uy, vy = wy[:, 2] + wy[:, 3], wy[:, 1] + wy[:, 3]                    # centre of the sender cell in the patch
            x = ang[:, 4:6].clamp(0, 1) * (A - 1)
            lower = torch.minimum(x.floor().long(), torch.full_like(x, A - 2, dtype=torch.long))
            f = x - lower
            wa = (pair(f[:, 0])[:, :, None] * pair(f[:, 1])[:, None, :]).reshape(-1, 4)
            ia = ((lower[:, 0, None] + torch.tensor([0, 0, 1, 1], device=x.device)) * A
                  + lower[:, 1, None] + torch.tensor([0, 1, 0, 1], device=x.device))            # [n, 4] angular nodes
            value = torch.zeros((len(col), 3), dtype=torch.float32, device=car.device)
            for l in coarse:                                                     # mean over the cell, from the table
                m = torch.nonzero(level == l)[:, 0]
                if len(m):
                    n = 1 << l
                    cell = (uy[m] * n).floor().long().clamp(0, n - 1) * n + (vy[m] * n).floor().long().clamp(0, n - 1)
                    value[m] = (table[l][col[m, None], cell[:, None], ia[m]] * wa[m, :, None]).sum(1)
            m = torch.nonzero(level > (coarse[-1] if coarse else -1))[:, 0]      # inside one node interval: the centre
            if len(m):
                xs = torch.stack((uy[m], vy[m]), -1).clamp(0, 1) * (S - 1)
                ls = torch.minimum(xs.floor().long(), torch.full_like(xs, S - 2, dtype=torch.long))
                fs = xs - ls
                ws = (pair(fs[:, 0])[:, :, None] * pair(fs[:, 1])[:, None, :]).reshape(-1, 4)
                js = ((ls[:, 0, None] + torch.tensor([0, 0, 1, 1], device=xs.device)) * S
                      + ls[:, 1, None] + torch.tensor([0, 1, 0, 1], device=xs.device))          # [n, 4] spatial nodes
                at = (js[:, :, None], ia[m][:, None, :])
                got = values[(col[m, None, None],) + at]                                          # [n, 4, 4, 3]
                if bare is not None:                                             # senders on patches with a covered part
                    own = ex.row[torch.div(col[m], car.NB, rounding_mode="floor")]
                    k = torch.nonzero(own >= 0)[:, 0]
                    if len(k):
                        got[k] = bare[((own[k] * car.NB + col[m][k] % car.NB)[:, None, None], js[k][:, :, None], ia[m][k][:, None, :])]
                weight = ws[:, :, None] * wa[m][:, None, :] * per_node[at] * per_cell[col[m], None, None]
                if ratio is not None:
                    weight = weight * ratio[torch.div(col[m], car.NB, rounding_mode="floor")[:, None], js][:, :, None]
                value[m] = (got * weight[..., None]).sum((1, 2))
            out[sl_] = value
        return out

    def apply(self, outgoing, incident=None, chunk=1 << 18):
        """incident += C outgoing (a new incident (7, 7) state without ``incident``)."""
        entries = self._entries(False)
        return self._deposit(self.radiance(outgoing, entries=entries), entries, incident, chunk)

    def source(self, incident=None, chunk=1 << 18):
        """incident += s, the light arriving straight from the emitting surfaces (a new incident (7, 7) state without
        ``incident``)."""
        if not self.has_sources:
            raise ValueError("no emitting surface was given")
        entries = self._entries(True)
        return self._deposit(self.emitted[self.src.col[entries] // self.car.NB], entries, incident, chunk, self.src)

    def _deposit(self, L, entries, incident, chunk, relation=None):
        """The flux of the entries with sender radiance L, spread over their receiver cells and footprint boxes."""
        car = self.car
        rel = relation if relation is not None else self.rel
        if incident is None:
            incident = FunctionalField(car, 7, 7)
        if not len(L):
            return incident
        S, A = incident.lattice.sizes[0], incident.lattice.sizes[2]
        NB = car.NB
        at_ = (lambda k: k) if entries is None else (lambda k: entries[k])       # number among L -> entry of the relation
        level = torch.cat([(rel.cell[slice(c0, c0 + (1 << 22)) if entries is None else entries[c0:c0 + (1 << 22)]] >> 16).to(torch.int8)
                           for c0 in range(0, len(L), 1 << 22)])
        out = incident.values.view(car.NP, NB, S * S, A * A, 3)
        weighted = getattr(car, "node_mass", lambda size: None)(S) is not None
        ex = self._exposed()
        step = torch.arange(A * A, device=car.device)
        for l in torch.unique(level).tolist():
            # the flux per receiver cell of this level, on the patches that have such cells; then cells -> the spatial
            # nodes they cover
            sel = torch.nonzero(level == l)[:, 0]
            here = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
            for c0 in range(0, len(sel), 1 << 22):
                here[rel.row[at_(sel[c0:c0 + (1 << 22)])] // NB] = True
            pl = torch.nonzero(here)[:, 0]
            local = torch.cumsum(here, 0) - 1
            C = 1 << (2 * l)
            part = torch.zeros((len(pl) * NB * C * A * A, 3), dtype=torch.float32, device=car.device)
            for c0 in range(0, len(sel), chunk):
                k = sel[c0:c0 + chunk]
                e = at_(k)
                row, code, ang = rel.row[e], rel.cell[e], rel.ang[e].double()
                patch, bins, ri, rj = row // NB, row % NB, ((code >> 8) & 255).long(), (code & 255).long()
                flux = (car.patch_area[patch] * car.bin_projected[bins]).float()[:, None] * rel.coef[e][:, None] * L[k]
                wz = hat_means((ang[:, 0] - ang[:, 1]).clamp(0, 1), (ang[:, 0] + ang[:, 1]).clamp(0, 1), A)
                wp = hat_means((ang[:, 2] - ang[:, 3]).clamp(0, 1), (ang[:, 2] + ang[:, 3]).clamp(0, 1), A)
                w = (wz[:, :, None] * wp[:, None, :]).reshape(-1, A * A).float()
                cell = (local[patch] * NB + bins) * C + (ri << l) + rj
                part.index_add_(0, ((cell * (A * A))[:, None] + step[None]).reshape(-1), (w[:, :, None] * flux[:, None, :]).reshape(-1, 3))
            part = part.view(len(pl), NB, C, A * A, 3)
            if weighted:
                R = chart_cell_means(car, l, S).view(car.NP, -1, S * S)[pl]
            else:
                R = cell_means(l, S, car.device).view(1, -1, S * S).expand(len(pl), -1, -1)
            if ex is not None:                                                   # a covered part takes no flux
                row = ex.row[pl]
                on = torch.nonzero(row >= 0)[:, 0]
                if len(on):
                    R = R.clone()
                    R[on] = ex.cell_means(l, S)[row[on]]
            for c0 in range(0, len(pl), 64):
                sl_ = slice(c0, c0 + 64)
                out[pl[sl_]] += torch.einsum("pcs,pbcax->pbsax", R[sl_], part[sl_]).to(out.dtype)
            del part
        return incident


def scene_coupling(adapter, carrier, *, source=True, ordered=False, lobes=None, lobe_floor=.25, exposure=None,
                   **settings):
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
    exposure: the carrier's Exposure (coflo.transport.exposure), for the covered parts of its patches."""
    from .links_kernels import KernelLinkRelation
    settings.setdefault("free", [s.shape_id for s in carrier.specs if s.kind == "rect"])
    if any(s.kind == "mesh" for s in carrier.specs):                            # meshes block through the scene's test
        from ..physical.tracing import segment_occluder
        settings.setdefault("occluder", segment_occluder(adapter))
    lights = list(getattr(adapter, "emitters", ()))
    unit = lambda spec: torch.linalg.inv(torch.as_tensor(spec.to_world, dtype=torch.float64, device=carrier.device).reshape(4, 4))
    lobe = None
    if lobes is not None:
        lobe = torch.as_tensor(lobes, dtype=torch.float64, device=carrier.device) / (math.pi / carrier.nphi)
        lobe = (lobe.clamp(max=1.) ** 2).clamp_min(lobe_floor)
    settings = dict(settings, exposure=exposure)
    relation = KernelLinkRelation(carrier, angles=True, ordered=ordered, fixed=[(s.kind, unit(s)) for s, _ in lights],
                                  lobe_s=lobe, **settings)
    if not (source and lights):
        return LinkCoupling(relation, exposure=exposure)
    full = SurfaceCarrier(list(carrier.specs) + [s for s, _ in lights], device=carrier.device)
    for i, spec in enumerate(carrier.specs):                                    # the carrier may have been edited already
        if not torch.equal(carrier._matrices[i][0], full._matrices[i][0]):
            full.set_pose(spec.shape_id, carrier._matrices[i][0])
    wide = torch.ones(len(lights), dtype=torch.float64, device=carrier.device)
    leaving = KernelLinkRelation(full, angles=True, ordered=False, senders=[s.shape_id for s, _ in lights],
                                 receivers=[s.shape_id for s in carrier.specs],
                                 lobe_r=None if lobe is None else torch.cat((lobe, wide)), **settings)
    return LinkCoupling(relation, source=leaving, emitters={s.shape_id: rgb for s, rgb in lights}, exposure=exposure)
