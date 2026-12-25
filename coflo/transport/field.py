"""Functional transport fields on surface patches and direction bins.

A field stores RGB flux moments per address (patch, direction bin). ``FunctionalField`` keeps the joint
within-address spatial and angular distribution as multilinear hat moments (``HatLattice``) and evaluates
the lumped-mass density. ``AddressField`` keeps one flux value per address and treats the radiance as uniform
over the patch area and the bin's projected solid angle; it is the scalar address state.

Measure: lattice coordinates (u_p, v_p, zz, pp) are uniform in patch area and in the bin's projected solid
angle (cos(theta) d omega), so radiance is the coordinate density divided by (patch area x projected bin
solid angle), with no division by cos(theta). A carrier whose chart is not uniform in area along u (mesh surfaces with
the linear chart, WL141) gives the masses of the u hat nodes per patch (``carrier.node_mass``); the lumped evaluator
then divides each node moment by its own mass, and draws that are meant uniform in area go through
``carrier.uniform_q``.

Lattice sizes may differ between patches (``PatchLattices``): a state then keeps one dense block per lattice
class, so a patch whose state has little spatial or angular detail does not pay for the finest lattice of the
scene. A field built with one (spatial, angular) pair is the single-class case; it has ``values`` and ``lattice``
and every operation on it is the same computation as before the classes existed.
"""

import torch

from .lattice import HatLattice
from .moments import _sample_hat


def area_uniform(carrier, patch, q):
    """Chart coordinates of draws q, uniform on the unit cube, that are meant uniform in the area of their patches."""
    uniform_q = getattr(carrier, "uniform_q", None)
    return q if uniform_q is None or not len(patch) else uniform_q(patch, q)


class AddressField:
    """Scalar address state: one RGB flux per (patch, bin)."""

    def __init__(self, carrier, values=None, *, dtype=torch.float32):
        self.carrier = carrier
        cells = carrier.NP * carrier.NB
        self.values = values if values is not None else torch.zeros((cells, 3), dtype=dtype, device=carrier.device)

    def clone_empty(self):
        return type(self)(self.carrier, dtype=self.values.dtype)

    def divide_(self, value):
        self.values /= value

    def add(self, patch, bins, q, flux):
        cell = patch * self.carrier.NB + bins
        self.values.index_add_(0, cell, flux.to(self.values.dtype))

    def radiance(self, patch, bins, q):
        cell = patch * self.carrier.NB + bins
        measure = self.carrier.patch_area[patch] * self.carrier.bin_projected[bins]
        return self.values[cell] / measure[:, None].to(self.values.dtype)

    def total(self):
        return self.values.sum(0)

    def sample(self, count, generator):
        """Draw (patch, bin, q, flux) with probability proportional to cell flux; q is uniform in patch area."""
        mass = self.values.sum(1).clamp_min(0)
        patch, bins, q, flux = _draw(mass, count, generator, lambda cell, u: (cell, u), self.values, self.carrier.NB)
        return patch, bins, area_uniform(self.carrier, patch, q), flux


class PatchLattices:
    """Lattice sizes of one state kind per patch: patch -> (spatial nodes, angular nodes).

    Patches with equal sizes form a class. ``sizes[k]`` is the (spatial, angular) pair of class k, ``members[k]``
    its patches in increasing order, ``cls[p]`` the class of patch p and ``local[p]`` its row inside the class.
    """

    def __init__(self, carrier, spatial, angular):
        device = carrier.device
        spatial = torch.as_tensor(spatial, dtype=torch.long, device=device).reshape(-1)
        angular = torch.as_tensor(angular, dtype=torch.long, device=device).reshape(-1)
        if len(spatial) != carrier.NP or len(angular) != carrier.NP:
            raise ValueError("One (spatial, angular) pair per patch is required")
        pairs, inverse = torch.unique(torch.stack((spatial, angular), 1), dim=0, return_inverse=True)
        self.carrier = carrier
        self.sizes = [(int(s), int(a)) for s, a in pairs.tolist()]
        self.cls = inverse
        self.members = [torch.nonzero(inverse == k)[:, 0] for k in range(len(self.sizes))]
        self.local = torch.zeros(carrier.NP, dtype=torch.long, device=device)
        for m in self.members:
            self.local[m] = torch.arange(len(m), device=device)
        self.spatial, self.angular = spatial, angular

    @classmethod
    def uniform(cls, carrier, spatial_nodes, angular_nodes):
        full = lambda v: torch.full((carrier.NP,), int(v), dtype=torch.long, device=carrier.device)
        return cls(carrier, full(spatial_nodes), full(angular_nodes))

    def per(self):
        """Nodes per (patch, bin) address of every patch."""
        return self.spatial ** 2 * self.angular ** 2

    def nbytes(self, dtype=torch.float32):
        return int(self.per().sum()) * self.carrier.NB * 3 * torch.empty(0, dtype=dtype).element_size()

    def describe(self):
        return [dict(spatial=s, angular=a, patches=int(len(m))) for (s, a), m in zip(self.sizes, self.members)]


class _Part:
    """One lattice class of a field: its patches (None: every patch, in order), lattice and moment rows."""

    def __init__(self, carrier, patches, spatial_nodes, angular_nodes, values, dtype, device=None):
        self.patches = patches
        self.lattice = HatLattice(spatial_nodes, angular_nodes)
        self.count = carrier.NP if patches is None else len(patches)
        cells = self.count * carrier.NB * self.lattice.per
        self.values = values if values is not None else torch.zeros((cells, 3), dtype=dtype, device=device or carrier.device)
        if self.values.shape[0] != cells:
            raise ValueError("State rows do not match the carrier addresses and lattice")
        self.node_volume = _node_volume(self.lattice, carrier.device)


_VOLUMES = {}                                       # (sizes, device): one tensor for all fields of a lattice, not to be written to


def _node_volume(lattice, device):
    key = (*lattice.sizes, str(device))
    if key not in _VOLUMES:
        _VOLUMES[key] = _product_volume(lattice, device)
    return _VOLUMES[key]


def _product_volume(lattice, device):
    axes = []
    for size in lattice.sizes:
        axis = torch.full((size,), 1 / (size - 1), dtype=torch.float64, device=device)
        axis[0] *= .5
        axis[-1] *= .5
        axes.append(axis)
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).prod(-1).reshape(-1)


def take_rows(view, index):
    """view[index] on the index's device, for a view that may live on the host."""
    if view.device == index.device:
        return view[index]
    return view[index.to(view.device)].to(index.device)


class FunctionalField:
    """Joint within-address spatial-angular state as hat moments per (patch, bin).

    FunctionalField(carrier, spatial_nodes, angular_nodes) is one lattice for every patch.
    FunctionalField(carrier, lattices=PatchLattices) keeps one block per lattice class (``parts``).

    storage='host' keeps the value blocks in host memory while the carrier works on the device (a state that does
    not fit the card). Such a field is ``streamed``: packets are collected and encoded window by window (``add``,
    ``flush``), packets are drawn window by window (``stream``), and readings gather their nodes on the host. The
    values are the same quantities as on the device; only the order of floating-point sums and the random stream of
    the draws differ. ``window`` bounds the bytes of the state that are on the device at once.
    """

    window = 1 << 30
    pending_limit = 1 << 31

    def __init__(self, carrier, spatial_nodes=None, angular_nodes=None, values=None, *, dtype=torch.float32, lattices=None,
                 storage=None):
        self.carrier = carrier
        self.lattices = lattices
        self.streamed = storage == "host"
        device = "cpu" if self.streamed else None
        if lattices is None:
            self.parts = [_Part(carrier, None, spatial_nodes, angular_nodes, values, dtype, device)]
        else:
            if values is not None and len(values) != len(lattices.sizes):
                raise ValueError("One value block per lattice class is required")
            self.parts = [_Part(carrier, m, s, a, None if values is None else values[k], dtype, device)
                          for k, ((s, a), m) in enumerate(zip(lattices.sizes, lattices.members))]
        if self.streamed and any(p.values.device.type != "cpu" for p in self.parts):
            raise ValueError("A host-resident field needs host value blocks")
        self._pending, self._pending_bytes = {}, 0

    # ------------------------------------------------------------------ single-class access
    def _single(self):
        if len(self.parts) != 1 or self.parts[0].patches is not None:
            raise AttributeError("This field has per-patch lattices: use its parts")
        return self.parts[0]

    @property
    def values(self):
        return self._single().values

    @values.setter
    def values(self, v):
        part = self._single()
        part.values = v
        if part.count is None:              # a bare field (see the lattice setter): its rows say how many patches
            part.count = len(v) // (self.carrier.NB * part.lattice.per)

    @property
    def lattice(self):
        return self._single().lattice

    @lattice.setter
    def lattice(self, lattice):
        """A bare field assembled attribute by attribute (FunctionalField.__new__, then carrier, lattice, values): the
        rows of some patches only, numbered in their own order, as the medium operators build for the rows of their
        boundary patches. One lattice, device values; such a field is drawn from, it is not encoded into."""
        if "parts" in self.__dict__:
            raise AttributeError("The lattice of a built field is fixed")
        part = _Part.__new__(_Part)
        part.patches, part.lattice, part.count, part.values = None, lattice, None, None
        part.node_volume = _node_volume(lattice, self.carrier.device)
        self.lattices, self.streamed, self.parts = None, False, [part]
        self._pending, self._pending_bytes = {}, 0

    @property
    def _node_volume(self):
        return self._single().node_volume

    @property
    def dtype(self):
        return self.parts[0].values.dtype

    @property
    def _storage(self):
        return "host" if self.streamed else None

    def clone_empty(self):
        if self.lattices is not None:
            return type(self)(self.carrier, dtype=self.dtype, lattices=self.lattices, storage=self._storage)
        s, a = self.parts[0].lattice.sizes[0], self.parts[0].lattice.sizes[2]
        return type(self)(self.carrier, s, a, dtype=self.dtype, storage=self._storage)

    def like(self, values):
        """A field with this field's lattices on the given value blocks (as returned by ``blocks``)."""
        if self.lattices is not None:
            return type(self)(self.carrier, values=list(values), dtype=self.dtype, lattices=self.lattices, storage=self._storage)
        s, a = self.parts[0].lattice.sizes[0], self.parts[0].lattice.sizes[2]
        return type(self)(self.carrier, s, a, values=values[0], storage=self._storage)

    def blocks(self, device=None, copy=False):
        """Value blocks of the classes, moved to ``device`` when given (the host staging of a state)."""
        self.flush()
        if device is None:
            return [p.values for p in self.parts]
        return [p.values.detach().to(device, copy=copy) for p in self.parts]

    def divide_(self, value):
        self.flush()
        for p in self.parts:
            p.values /= value
        return self

    # ------------------------------------------------------------------ host-resident encoding
    def _defer(self, patch, bins, q, flux):
        nb = self.carrier.NB
        if self.lattices is None:
            groups = [(0, slice(None), patch)]
        else:
            cls, local = self.lattices.cls[patch], self.lattices.local[patch]
            groups = []
            for k in torch.unique(cls).tolist():
                rows = torch.nonzero(cls == k)[:, 0]
                groups.append((k, rows, local[rows]))
        for k, rows, local in groups:
            item = (local * nb + bins[rows], q[rows], flux[rows].to(self.dtype))
            self._pending.setdefault(k, []).append(item)
            self._pending_bytes += sum(t.numel() * t.element_size() for t in item)
        if self._pending_bytes > self.pending_limit:
            self.flush()

    def flush(self):
        """Encode the collected packets of a host-resident field: per class, sorted by address and added window by
        window (the window is built on the device and added to the host block)."""
        if not self._pending:
            return self
        dev, nb = self.carrier.device, self.carrier.NB
        pending, self._pending, self._pending_bytes = self._pending, {}, 0
        for k in sorted(pending):
            part, items = self.parts[k], pending.pop(k)
            per = part.lattice.per
            cell = torch.cat([i[0] for i in items])
            order = torch.argsort(cell)
            cell = cell[order]
            q = torch.cat([i[1] for i in items])[order]
            flux = torch.cat([i[2] for i in items])[order]
            del items, order
            cells = part.count * nb
            step = max(1, self.window // (per * 3 * part.values.element_size()))
            starts = torch.arange(0, cells + step, step, device=dev)
            bounds = torch.searchsorted(cell, starts).tolist()
            for w, c0 in enumerate(range(0, cells, step)):
                a, b = bounds[w], bounds[w + 1]
                if a == b:
                    continue
                c1 = min(c0 + step, cells)
                buffer = torch.zeros(((c1 - c0) * per, 3), dtype=part.values.dtype, device=dev)
                for s0 in range(a, b, 1 << 20):
                    sl = slice(s0, min(s0 + (1 << 20), b))
                    node, weight = part.lattice.stencil(q[sl])
                    address = ((cell[sl] - c0)[:, None] * per + node).reshape(-1)
                    buffer.index_add_(0, address, (weight[:, :, None] * flux[sl][:, None, :]).reshape(-1, 3).to(buffer.dtype))
                part.values[c0 * per:c1 * per] += buffer.to(part.values.device)
                del buffer
        return self

    def nbytes(self):
        return sum(p.values.numel() * p.values.element_size() for p in self.parts)

    def _split(self, patch):
        """Yield (part, rows, local patch) for the addressed patches; one class addresses every row as it is."""
        if self.lattices is None:
            yield self.parts[0], slice(None), patch
            return
        cls, local = self.lattices.cls[patch], self.lattices.local[patch]
        for k, part in enumerate(self.parts):
            rows = torch.nonzero(cls == k)[:, 0]
            if len(rows):
                yield part, rows, local[rows]

    def patch_values(self, patches):
        """Moments of patches of one lattice class as [n, NB, spatial nodes, angular nodes, 3] (a copy)."""
        self.flush()
        part, local = self._one_class(patches)
        s, a = part.lattice.sizes[0], part.lattice.sizes[2]
        return take_rows(part.values.view(part.count, self.carrier.NB, s * s, a * a, 3), local)

    def rows(self, patches):
        """(values [count, NB, per, 3] of the lattice class of these patches, their rows in it, its lattice): what an
        operator that works on the nodes of its own boundary patches reads and writes. Device-resident states only."""
        if self.streamed:
            raise NotImplementedError("Direct access to the rows of a host-resident state")
        part, local = self._one_class(patches)
        return part.values.view(part.count, self.carrier.NB, part.lattice.per, 3), local, part.lattice

    def compact(self, patches):
        """A bare field with the rows of these patches alone, numbered in the order given, for reading: consecutive
        rows are the state's own memory (the rows of one boundary can be gigabytes), others are copied. Drawing from it
        equals drawing from a full-size state that is zero elsewhere (sorted patches): zero-mass cells change neither the
        cumulative masses nor the random stream."""
        view, local, lattice = self.rows(patches)
        bare = FunctionalField.__new__(FunctionalField)
        bare.carrier, bare.lattice = self.carrier, lattice
        n, first = len(local), int(local[0]) if len(local) else 0
        whole = n > 0 and bool((local == torch.arange(first, first + n, device=local.device)).all())
        bare.values = (view[first:first + n] if whole else view[local]).reshape(-1, 3)
        return bare

    def _one_class(self, patches):
        if self.lattices is None:
            return self.parts[0], patches
        cls = self.lattices.cls[patches]
        if len(cls) and bool((cls != cls[0]).any()):
            raise ValueError("Patches of more than one lattice class")
        return self.parts[int(cls[0]) if len(cls) else 0], self.lattices.local[patches]

    # ------------------------------------------------------------------ packets
    def add(self, patch, bins, q, flux):
        if self.streamed:
            return self._defer(patch, bins, q, flux)
        for part, rows, local in self._split(patch):
            lattice = part.lattice
            node, weight = lattice.stencil(q[rows])
            cell = local * self.carrier.NB + bins[rows]
            address = (cell[:, None] * lattice.per + node).reshape(-1)
            contribution = (weight[:, :, None] * flux[rows][:, None, :]).reshape(-1, 3)
            part.values.index_add_(0, address, contribution.to(part.values.dtype))

    def radiance(self, patch, bins, q):
        out = None
        self.flush()
        for part, rows, local in self._split(patch):
            lattice = part.lattice
            node, weight = lattice.stencil(q[rows])
            cell = local * self.carrier.NB + bins[rows]
            values = take_rows(part.values, cell[:, None] * lattice.per + node)
            volume = part.node_volume[node]
            mass = getattr(self.carrier, "node_mass", lambda size: None)(lattice.sizes[0])
            if mass is not None:                               # weighted chart: the u node masses of this patch
                size = lattice.sizes[0]
                plain = mass.new_full((size,), 1 / (size - 1))
                plain[0] *= .5
                plain[-1] *= .5
                iu = node // lattice.stride[0]
                volume = volume * mass[patch[rows][:, None], iu] / plain[iu]
                # a u node without area in its support (the patch holds separate pieces along the chart axis) carries
                # no flux and no surface point has weight on it
                weight = torch.where(volume > 0, weight, torch.zeros_like(weight))
                volume = torch.where(volume > 0, volume, torch.ones_like(volume))
            # one weight a node (hat weight over node volume over the measure of the cell), then one product sum over
            # the 16 nodes in the precision of the values
            measure = self.carrier.patch_area[patch[rows]] * self.carrier.bin_projected[bins[rows]]
            work = values.dtype if values.dtype in (torch.float32, torch.float64) else torch.float32
            share = (weight / (volume * measure[:, None])).to(work)
            result = torch.bmm(share[:, None, :], values.to(work))[:, 0].to(values.dtype)
            if self.lattices is None:
                return result
            if out is None:
                out = result.new_zeros((len(patch), 3))
            out[rows] = result
        return out if out is not None else self.parts[0].values.new_zeros((len(patch), 3))

    def total(self):
        self.flush()
        if not self.streamed:
            return self.values.sum(0) if self.lattices is None else sum(p.values.sum(0) for p in self.parts)
        return sum(p.values.sum(0, dtype=torch.float64) for p in self.parts).to(self.dtype).to(self.carrier.device)

    def sample(self, count, generator):
        """Draw (patch, bin, q, flux) from the lumped hat density, carrying RGB flux."""
        if self.lattices is not None or self.streamed:
            return self.draw(count, generator)
        mass = self.values.sum(1).clamp_min(0)
        lattice = self.lattice

        def locate(selected, draws):
            cell = selected // lattice.per
            index = selected % lattice.per
            coordinates = []
            for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
                node = index // stride
                index = index % stride
                coordinates.append(_sample_hat(size, node, draws[:, 2 * axis], draws[:, 2 * axis + 1]))
            return cell, torch.stack(coordinates, -1)

        return _draw(mass, count, generator, locate, self.values, self.carrier.NB, hat=True)

    def stream(self, count, generator, batch=1 << 22):
        """Draw count packets from the distribution of sample() as a sequence of (patch, bin, q, flux) batches, each
        carrying total / count per packet, with at most ``window`` bytes of the state on the device at a time: one
        pass over the state for the cell masses, one for the draws (cell counts first, then the nodes of the cells of
        each window). Works for device and host-resident fields; the batches come in address order."""
        return _stream(self, count, generator, batch)

    def draw(self, count, generator, cell_chunk=4096, stratified=False):
        """The distribution of sample() (node probability proportional to its clamped RGB-summed moment) drawn in two
        levels, cell then node within the cell, so no per-node table of the whole state is built. Memory is bounded by
        the chunks; the random stream differs from sample(). Cells are numbered class by class.
        stratified: one jittered draw per equal step of the cumulative mass, at both levels, so the number of draws of
        a cell and of a node differs from its expectation by less than one (same expectation as independent draws,
        without their counting noise). Not for streamed states."""
        if self.streamed:
            drawn = list(self.stream(count, generator))
            if not drawn:
                empty = torch.empty(0, dtype=torch.long, device=self.carrier.device)
                return empty, empty, torch.empty((0, 4), dtype=torch.float64, device=self.carrier.device), \
                    torch.empty((0, 3), dtype=self.dtype, device=self.carrier.device)
            return tuple(torch.cat([d[i] for d in drawn]) for i in range(4))
        nb = self.carrier.NB
        device = self.parts[0].values.device
        views = [p.values.view(p.count * nb, p.lattice.per, 3) for p in self.parts]
        first = [0]
        for v in views:
            first.append(first[-1] + v.shape[0])
        cells = first[-1]
        cell_mass = torch.empty(cells, dtype=torch.float64, device=device)
        for v, base in zip(views, first):
            for c0 in range(0, v.shape[0], cell_chunk):
                stop = min(c0 + cell_chunk, v.shape[0])
                cell_mass[base + c0:base + stop] = v[c0:stop].sum(2).clamp_min(0).sum(1).to(torch.float64)
        total = cell_mass.sum()
        if count == 0 or float(total) <= 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty, torch.empty((0, 4), dtype=torch.float64, device=device), self.parts[0].values.new_empty((0, 3))
        cdf = torch.cumsum(cell_mass, 0)
        cdf = cdf / cdf[-1]
        u = torch.rand(count, generator=generator, dtype=torch.float64, device=device)
        if stratified:
            u = (torch.arange(count, dtype=torch.float64, device=device) + u) / count
        cell = torch.searchsorted(cdf, u).clamp(max=cells - 1)
        cell = torch.where(cell_mass[cell] > 0, cell, torch.searchsorted(cdf, cdf.new_full((1,), 1.)).clamp(max=cells - 1))
        node = torch.empty(count, dtype=torch.long, device=device)
        flux = torch.empty(count, 3, dtype=torch.float64, device=device)
        order = torch.argsort(cell)
        uniq, counts = torch.unique_consecutive(cell[order], return_counts=True)
        ends = torch.cumsum(counts, 0)
        bounds = torch.searchsorted(uniq, torch.tensor(first, device=device)).tolist()
        for k, part in enumerate(self.parts):
            v, per = views[k], part.lattice.per
            for u0 in range(bounds[k], bounds[k + 1], cell_chunk):
                stop = min(u0 + cell_chunk, bounds[k + 1])
                uc, cc = uniq[u0:stop] - first[k], counts[u0:stop]
                d1 = int(ends[stop - 1])
                d0 = d1 - int(cc.sum())
                local = v[uc]                                                          # [m, per, 3]
                mass = local.sum(2).clamp_min(0).to(torch.float64)                     # [m, per]
                c = torch.cumsum(mass, 1)
                m = len(uc)
                rows = torch.arange(m, device=device)
                flat = (c / c[:, -1:] + rows[:, None]).reshape(-1)                     # rows stacked into one sorted table
                row = torch.repeat_interleave(rows, cc)
                r = torch.rand(len(row), generator=generator, dtype=torch.float64, device=device)
                if stratified:                                                         # the draws of a cell: equal steps
                    start = torch.cumsum(cc, 0) - cc
                    r = (torch.arange(len(row), device=device) - start[row] + r) / cc[row]
                r = r + row
                j = torch.searchsorted(flat, r).clamp(max=m * per - 1) - row * per
                j = j.clamp(0, per - 1)
                j = torch.where(mass[row, j] > 0, j, mass.argmax(1)[row])
                sel = order[d0:d1]
                node[sel] = j
                flux[sel] = local[row, j].to(torch.float64) / mass[row, j][:, None] * (float(total) / count)
        draws = torch.rand((count, 8), generator=generator, dtype=torch.float64, device=device)
        if self.lattices is None:
            lattice = self.parts[0].lattice
            index, coordinates = node, []
            for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
                n = index // stride
                index = index % stride
                coordinates.append(_sample_hat(size, n, draws[:, 2 * axis], draws[:, 2 * axis + 1]))
            return cell // nb, cell % nb, torch.stack(coordinates, -1), flux.to(self.parts[0].values.dtype)
        q = torch.empty((count, 4), dtype=torch.float64, device=device)
        patch = torch.empty(count, dtype=torch.long, device=device)
        bins = torch.empty(count, dtype=torch.long, device=device)
        for k, part in enumerate(self.parts):
            rows = torch.nonzero((cell >= first[k]) & (cell < first[k + 1]))[:, 0]
            if not len(rows):
                continue
            lattice = part.lattice
            index, coordinates = node[rows], []
            for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
                n = index // stride
                index = index % stride
                coordinates.append(_sample_hat(size, n, draws[rows, 2 * axis], draws[rows, 2 * axis + 1]))
            q[rows] = torch.stack(coordinates, -1)
            local = cell[rows] - first[k]
            patch[rows], bins[rows] = part.patches[local // nb], local % nb
        return patch, bins, q, flux.to(self.parts[0].values.dtype)


def _stream(field, count, generator, batch, cell_group=4096):
    """FunctionalField.stream: see there."""
    field.flush()
    car = field.carrier
    nb, dev = car.NB, car.device
    views = [p.values.view(p.count * nb, p.lattice.per, 3) for p in field.parts]
    steps = [max(1, field.window // (p.lattice.per * 3 * p.values.element_size())) for p in field.parts]
    first = [0]
    for v in views:
        first.append(first[-1] + v.shape[0])
    cells = first[-1]
    cell_mass = torch.empty(cells, dtype=torch.float64, device=dev)
    for v, base, step in zip(views, first, steps):
        for c0 in range(0, v.shape[0], step):
            w = v[c0:c0 + step].to(dev)
            cell_mass[base + c0:base + c0 + len(w)] = w.sum(2).clamp_min(0).sum(1, dtype=torch.float64)
            del w
    total = float(cell_mass.sum())
    if count == 0 or total <= 0:
        return
    cdf = torch.cumsum(cell_mass, 0)
    cdf = cdf / cdf[-1]
    last = torch.searchsorted(cdf, cdf.new_full((1,), 1.)).clamp(max=cells - 1)
    counts = torch.zeros(cells, dtype=torch.long, device=dev)
    for b0 in range(0, count, batch):
        u = torch.rand(min(batch, count - b0), generator=generator, dtype=torch.float64, device=dev)
        cell = torch.searchsorted(cdf, u).clamp(max=cells - 1)
        cell = torch.where(cell_mass[cell] > 0, cell, last)
        counts += torch.bincount(cell, minlength=cells)
    del cdf
    scale = total / count
    for k, part in enumerate(field.parts):
        lattice, per, v, step = part.lattice, part.lattice.per, views[k], steps[k]
        for c0 in range(0, v.shape[0], step):
            cc = counts[first[k] + c0:first[k] + min(c0 + step, v.shape[0])]
            hit = torch.nonzero(cc)[:, 0]
            if not len(hit):
                continue
            window = v[c0:c0 + step].to(dev)
            for h0 in range(0, len(hit), cell_group):
                uc = hit[h0:h0 + cell_group]
                want = cc[uc]
                local = window[uc]                                                     # [m, per, 3]
                mass = local.sum(2).clamp_min(0).to(torch.float64)                     # [m, per]
                c = torch.cumsum(mass, 1)
                m = len(uc)
                rows = torch.arange(m, device=dev)
                flat = (c / c[:, -1:] + rows[:, None]).reshape(-1)                     # rows stacked into one sorted table
                best = mass.argmax(1)
                passes = max(1, -(-int(want.sum()) // batch))
                for i in range(passes):                                                # a few cells may hold most draws
                    take = want * (i + 1) // passes - want * i // passes
                    row = torch.repeat_interleave(rows, take)
                    n = len(row)
                    if n == 0:
                        continue
                    r = torch.rand(n, generator=generator, dtype=torch.float64, device=dev) + row
                    j = (torch.searchsorted(flat, r).clamp(max=m * per - 1) - row * per).clamp(0, per - 1)
                    j = torch.where(mass[row, j] > 0, j, best[row])
                    flux = local[row, j].to(torch.float64) / mass[row, j][:, None] * scale
                    draws = torch.rand((n, 8), generator=generator, dtype=torch.float64, device=dev)
                    index, coordinates = j, []
                    for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
                        node = index // stride
                        index = index % stride
                        coordinates.append(_sample_hat(size, node, draws[:, 2 * axis], draws[:, 2 * axis + 1]))
                    address = c0 + uc[row]
                    patch = address // nb if part.patches is None else part.patches[address // nb]
                    yield patch, address % nb, torch.stack(coordinates, -1), flux.to(part.values.dtype)
            del window


def _draw(mass, count, generator, locate, values, nb, hat=False):
    device = values.device
    total = mass.sum()
    if count == 0 or float(total) <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, torch.empty((0, 4), dtype=torch.float64, device=device), values.new_empty((0, 3))
    nonzero = torch.nonzero(mass > 0)[:, 0]
    cdf = torch.cumsum(mass[nonzero].to(torch.float64), 0)
    cdf = cdf / cdf[-1]
    u = torch.rand(count, generator=generator, dtype=torch.float64, device=device)
    selected = nonzero[torch.searchsorted(cdf, u).clamp(max=len(nonzero) - 1)]
    if hat:
        draws = torch.rand((count, 8), generator=generator, dtype=torch.float64, device=device)
        cell, q = locate(selected, draws)
    else:
        cell = selected
        q = torch.rand((count, 4), generator=generator, dtype=torch.float64, device=device)
    flux = values[selected].to(torch.float64) / mass[selected, None].to(torch.float64) * (float(total) / count)
    return cell // nb, cell % nb, q, flux
