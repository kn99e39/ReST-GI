"""States that keep the direction only as far as a response uses it, and the responses on them.

A response that does not depend on direction, a diffuse one, is K = rho x m 1^T: it counts the flux that arrives the
same from every direction (1^T) and sends the same radiance in every direction (m: the projected measure of the
outgoing direction nodes). Of the incident state of its patch it uses the flux per spatial node alone, summed over all
directions, and of its outgoing state the flux per spatial node is all there is to know. The 64 direction bins with
their 7^2 or 11^2 nodes hold nothing else on such a patch. A glossy response tells some tens or hundreds of directions apart, and
needs as many numbers per spatial node (coflo.transport.lobes). A split state holds for every patch what its responses use:

  flat patches    the state's marginal over direction: s^2 spatial nodes x RGB
  lobed patches   (a surface with a response that depends on direction) the numbers of that response's operator: s^2 spatial nodes x
                  numbers x RGB, one such part for every operator whose response the patch has or is read with; and the marginal
                  where a diffuse response shares the patch
                  The boundary of a medium is of this kind too: the numbers of the light that the medium tells apart, and the light that crosses it
                  on direction nodes of its own (coflo.transport.medium_factor), where the medium's response is made for that (its ``forms``)
  full patches    (the boundaries of the other domains, whose operators work on direction nodes) the functional state as everywhere else:
                  NB x s^2 x a^2 nodes x RGB, a FunctionalField on these patches

The marginal is exact, not a reduced basis: hats and direction bins sum to one, so the flux of a flat patch and the
result of every later response to it are those of the functional state. What changes is the sampling error of the
compiled operator (its deviation from rho m 1^T, one fixed pattern over the directions), which is gone. The numbers of a lobe
leave out what its operator does below ``reduce`` x rho, which is sampling error as well.

An outgoing state holds, for the same operators, the same numbers with the material's spatial weights applied: a response is one
matrix a patch on its spatial nodes, and what it sends in a direction is computed by who asks for it (the coupling, the read state).

Which patches are flat is measured on the compiled operators, not read from a material: after the mean over the
rotations about the normal (coflo.transport.operator.RotationOperator) the largest singular value of K - rho m 1^T, in
the L2 norm of radiance, must be at most ``tolerance`` x rho. A patch is lobed where a group that is not diffuse has a
row of the read state (coflo.transport.material_readout): on the whole face when it is the face's own group, else on the
patches that hold it and their neighbours, whose nodes the readout joins.

Everything here belongs to the surfaces themselves: which patches are flat, the products of the operators with the
spatial weights, the operators of the read. No pose enters, so a rigid edit reuses all of it; an edit changes the
coupling C (coflo.transport.link_coupling) and the states.

  SplitResponse(carrier, operators, spatial, domains)      the surface responses S on split states
    .incident(), .outgoing()                      empty split states
    .respond(x, out)                              out += S x
    .global_incident(generator, geometry, s)      the learned incident Global state E on split states
    .readout(unread)                              the read response (coflo.transport.material_readout) on split states
"""

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.weak import WeakTensorKeyDictionary

from ..physical.cuda_kernel import on_host, upload
from .field import FunctionalField, PatchLattices, _node_volume
from .lattice import HatLattice
from .link_coupling import hat_stencil, node_mass_ratio
from .lobes import LIT_READS, LIT_SHARE, Columns, LitShare, Mirror, Senders, Weigh, lit_nodes, lobe, node_shares, shorter
from .lobes import program as lobe_program
from .material_readout import MaterialReadout, plain_weights, read_rows
from .operator import RotationOperator
from .readout import FlatJoins, _present, assemble_values, join_at_poles, join_directions

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)                # spatial and angular nodes of the states
NOBODY = -(1 << 30)                                 # slot of a patch or row that a state does not hold
SEEN = 1 << 24                                      # records of a camera that one launch answers, at most (a launch must not hold the device long: these take 8 ms in the Dining Room)
PRICE = 4e-5                                        # what a direction has to put right to be held, by default (worth): as far from the states with all directions as 0.6 % of blocks of 8 x 8 pixels, at 16 of 58 ms a frame (Dining Room, WL156)
HOLDS = 230                                         # what a patch that holds directions at all costs a build beside the directions, in directions (worth): the time of a frame of the Dining Room under four rules, 0.0034 ms a patch and 0.015 a thousand
KEPT = 1 << 29                                      # bytes: up to which size a state is kept from build to build beside those that a build needs (StateSplit.keeps)
EVEN = 1e-6                                         # of its largest weight: how far the matrix of a flat patch may be from the plain one times an albedo to be taken for it
GROUP, PIECE = 256, 1024                            # lobes.cu, evenly: the lanes that write a piece of a state, and its floats


def run(rows):
    """Rows on the host as a slice where they count up by one, so that a state's rows are used where they lie; else as indices on the device."""
    rows = np.asarray(rows)
    if len(rows) and rows[-1] - rows[0] == len(rows) - 1 and (np.diff(rows) == 1).all():
        return slice(int(rows[0]), int(rows[0]) + len(rows))
    return upload(rows, torch.long)


def diffuse_albedo(operator, tolerance):
    """[3] (float64, host) rho of an operator that is rho m 1^T within the tolerance (see the module text), or None.
    operator: a RotationOperator, whose spectrum holds K as one block per azimuth frequency."""
    nz, nphi = operator.nz, operator.nphi
    nodes = [round(math.sqrt(n // (nz * nphi))) for n in operator.shape[1:]]
    m_out, m_in = (node_shares(nz, nphi, a, operator.device) for a in nodes)
    B = operator.spectrum.to(torch.complex128).clone()                       # [3, frequencies, nz ao, nz ai]
    rho = (B[:, 0].real.sum(1) * m_in).sum(1) / m_in.sum()                   # flux weight of a uniform incident state
    B[:, 0] -= nphi * rho[:, None, None] * m_out[None, :, None]
    B = B * (m_in.sqrt()[None, None, None, :] / m_out.sqrt()[None, None, :, None])
    # the largest singular value by power iteration on B^H B, all blocks together. The blocks of a sampling error have
    # close singular values, so the iteration ends slightly below the largest; against a factor of two that is enough
    v = m_in.sqrt().to(B.dtype).expand(3, B.shape[1], -1)[..., None] * torch.exp(
        2j * math.pi * torch.arange(len(m_in), device=B.device, dtype=DT) * .6180339887)[:, None]
    size = torch.zeros(3, B.shape[1], dtype=DT, device=B.device)
    for _ in range(24):
        v = v / torch.linalg.vector_norm(v, dim=2, keepdim=True).clamp_min(1e-300)
        w = B @ v
        size = torch.linalg.vector_norm(w, dim=2)[..., 0]
        v = B.mH @ w
    left = size.amax(1)
    return rho.cpu() if bool((left <= tolerance * rho.clamp_min(1e-12)).all()) or float(rho.abs().max()) < 1e-9 else None


class _SomePatches(PatchLattices):
    """One lattice on some patches of a carrier. The other patches have no rows (class -1). States of the same patches and nodes share one."""

    def __init__(self, carrier, patches, spatial, angular):
        self.carrier, self.sizes, self.members = carrier, [(int(spatial), int(angular))], [patches]
        self.cls = torch.full((carrier.NP,), -1, dtype=torch.long, device=carrier.device)
        self.cls[patches] = 0
        self.local = torch.zeros(carrier.NP, dtype=torch.long, device=carrier.device)
        self.local[patches] = torch.arange(len(patches), device=carrier.device)
        self.spatial, self.angular = (self.cls + 1) * int(spatial), (self.cls + 1) * int(angular)
        self._rows = WeakTensorKeyDictionary()

    def rows_of(self, patches):
        """The rows of these patches, which must have some. Kept: a domain operator asks for its boundary's at every build."""
        if patches not in self._rows:
            if bool((self.cls[patches] < 0).any()):
                raise ValueError("These patches hold their state without direction")
            self._rows[patches] = self.local[patches]
        return self._rows[patches]


class PatchField(FunctionalField):
    """A functional state on some patches of a carrier: ``values`` holds their rows alone, in the order of ``patches``.
    Packets on other patches are ignored by ``add`` and read as zero."""

    def __init__(self, carrier, patches, spatial_nodes, angular_nodes, values=None, dtype=torch.float32, lattices=None):
        """lattices: _SomePatches of these patches and nodes, from a caller that keeps them."""
        super().__init__(carrier, values=None if values is None else [values], dtype=dtype,
                         lattices=_SomePatches(carrier, patches, spatial_nodes, angular_nodes) if lattices is None else lattices)
        self.patches = patches

    def like(self, values):
        """A state on the same patches with these value blocks."""
        return PatchField(self.carrier, self.patches, *self.lattices.sizes[0], values=values[0], lattices=self.lattices)

    def _single(self):                              # one lattice: values, lattice and _node_volume as in a dense state
        return self.parts[0]

    def _one_class(self, patches):
        return self.parts[0], self.lattices.rows_of(patches)


class Part:
    """The patches of a split state that hold the numbers of one operator (coflo.transport.lobes), or of several that hold the same ones of the light that arrives (Columns.shares) and answer it each in its way:
    ``op`` is any of them, ``ops`` are all, and ``which`` says whose a patch is."""

    def __init__(self, op, patches, at, ops=None, which=None):
        self.op, self.patches, self.at = op, patches, at                        # at: their rows among the lobed patches, ascending (on the host)
        self.ops, self.which = [op] if ops is None else ops, np.zeros(len(at), dtype=np.int64) if which is None else which       # which: for the rows of ``at``, on the host

    def by_operator(self, rows=None):
        """[(operator, which of these rows are its, as an index)]; rows: on the host, None: all."""
        which = self.which if rows is None else self.which[rows]
        return [(op, run(np.flatnonzero(which == k))) for k, op in enumerate(self.ops) if (which == k).any()]

    def __len__(self):
        return len(self.at)

    def place(self, lobed):
        """[lobed patches] (int32): the row of a lobed patch in this part, -1 where it is not in it. Kept."""
        if getattr(self, "_place", None) is None or len(self._place) != lobed:
            place = np.full(lobed, -1)
            place[self.at] = np.arange(len(self))
            self._place = upload(place, torch.int32)
        return self._place

    def numbers(self, angular):
        """How many a node of a state with these angular nodes has: an outgoing or an incident one."""
        return self.op.leaving if angular == OUTGOING[1] else self.op.numbers


class Landing:
    """Where light that arrives by direction on the lobed patches is gathered before it is brought to the numbers: ``row`` [lobed patches] (int32, -1:
    left out) in a buffer of ``count`` rows; ``jobs``: (part, its rows, rows of the buffer). ``lit``: how much of the buffer held light when SplitField.take
    last looked (coflo.transport.lobes.LitShare)."""

    def __init__(self, split, skip, some=None):
        """skip: patches (indices) that are left out. some: the only ones that take light."""
        self.lit = LitShare()
        takes = np.ones(len(split.lobed_patches), dtype=bool)
        if skip is not None and len(takes):
            takes[np.isin(on_host(split.lobed_patches), on_host(skip))] = False
        if some is not None and len(takes):
            takes &= np.isin(on_host(split.lobed_patches), on_host(some))
        row = np.where(takes, np.cumsum(takes) - 1, -1)
        self.count, self.row, self.jobs = int(takes.sum()), upload(row, torch.int32), []
        for k, part in enumerate(split.parts):
            on = np.flatnonzero(takes[part.at])
            if len(on):
                self.jobs.append((k, run(on), run(row[part.at[on]])))


class StateSplit:
    """The flat, the lobed and the full patches of a carrier (see the module text)."""

    def __init__(self, carrier, flat, lobes=()):
        """flat: [NP] bool. lobes: (operator, patches): the parts of the state on lobed patches, which are not flat; a patch can be in several. Those of operators that share their numbers (Columns.shares) become
        one part, as long as no patch has two of them: ``part_of`` says which one everybody's is."""
        self.carrier, self.flat, dev = carrier, flat, carrier.device
        joined, self.part_of = [], []                                           # of every part to be: [(operator, patches)]
        for op, patches in lobes:
            new = on_host(patches)
            k = next((k for k, have in enumerate(joined) if getattr(op, "shares", None) is not None and getattr(have[0][0], "shares", None) == op.shares
                      and not any(np.isin(new, there).any() for _, there in have)), len(joined))
            joined += [[]] if k == len(joined) else []
            joined[k].append((op, new))
            self.part_of.append(k)
        lobes = [(have[0][0], np.concatenate([there for _, there in have])) for have in joined]
        host, seen, order = on_host(flat), np.zeros(carrier.NP, dtype=bool), []
        for _, patches in lobes:                                                # the patches of a part lie together, as far as they can
            new = patches
            order.append(new[~seen[new]])
            seen[new] = True
        if (seen & host).any():
            raise ValueError("a flat patch has no numbers of a lobe")
        order = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
        kinds = np.flatnonzero(host), np.flatnonzero(~host & ~seen), order
        self.flat_patches, self.full_patches, self.lobed_patches = (upload(k, torch.long) for k in kinds)
        row = np.zeros(carrier.NP, dtype=np.int64)                              # row within its own kind
        for k in kinds:
            row[k] = np.arange(len(k))
        slots = np.where(host, row, -1 - row)
        slots[order] -= len(kinds[1])
        self.row, self.slots = upload(row, torch.long), upload(slots, torch.int32)      # slots, for kernels: a flat row; -1 - k: full row k, behind them the lobed ones
        self.parts = []
        for have, (op, patches) in zip(joined, lobes):
            at, which = row[patches], np.concatenate([np.full(len(there), k) for k, (_, there) in enumerate(have)])
            by = np.argsort(at, kind="stable")
            self.parts.append(Part(op, upload(order[at[by]], torch.long), at[by], [op for op, _ in have], which[by]))
        self.place = {id(op): k for k, part in enumerate(self.parts) for op in part.ops}
        self.black = None                                                       # [NP] bool: the patches that never send anything (set by the responses that know of any)
        self._lattices, self._sorted, self._landings = {}, WeakTensorKeyDictionary(), {}

    def sizes(self, spatial, angular):
        """The value rows of a state: of the flat patches, of the full ones, of every part of the lobed ones."""
        s = spatial ** 2
        return len(self.flat_patches) * s, len(self.full_patches) * self.carrier.NB * s * angular ** 2, *(len(p) * p.numbers(angular) * s for p in self.parts)

    def held(self):
        """The floats that an incident and an outgoing state hold together (worklog 156: "the numbers a build holds"): what a budget bounds (SplitResponse(budget=))."""
        return 3 * (sum(self.sizes(*INCIDENT)) + sum(self.sizes(*OUTGOING)))

    def keeps(self, *states):
        """Whether states with these nodes (spatial, angular) may be kept from build to build, to answer or to add up what differs alone: the light that stands (Stood), its numbers from the chains. A state of the
        Dining Room takes gigabytes with all its patches as their responses say, and the device then has no room for more of them than a build needs; the ways without them give the same light."""
        return all(12 * sum(self.sizes(*nodes)) <= KEPT for nodes in states)

    def lattices(self, spatial, angular, lobed=False):
        """The lattices of the full (or the lobed) patches of states with these nodes."""
        key = spatial, angular, lobed
        if key not in self._lattices:
            self._lattices[key] = _SomePatches(self.carrier, self.lobed_patches if lobed else self.full_patches, spatial, angular)
        return self._lattices[key]

    def landing(self, skip=None, some=None):
        """The Landing without the patches ``skip``, for ``some`` patches alone (indices; None: all). Kept for the lists that are asked for again."""
        kept = self._landings.get((id(skip), id(some)))
        if kept is None or kept[0] is not skip or kept[1] is not some:
            kept = self._landings[id(skip), id(some)] = (skip, some, Landing(self, skip, some))
        return kept[2]

    def sort(self, patches):
        """Where the flux of these patches is found: (places in the list, rows) of the flat ones, of the full ones, and of the lobed ones for every part that
        tells it, [(part, places, rows)], as index tensors. Kept for a list that is asked for again."""
        if patches not in self._sorted:
            at, flat, row = on_host(patches), on_host(self.flat), on_host(self.row)
            lobed = np.isin(at, on_host(self.lobed_patches))
            index = lambda k: (upload(k, torch.long), upload(row[at[k]], torch.long))
            left, parts = lobed.copy(), []
            for k in sorted(range(len(self.parts)), key=lambda k: isinstance(self.parts[k].op, Mirror)):        # the marginal itself, else a sum of nodes
                part = self.parts[k]
                if not isinstance(part.op, Mirror) and part.op.numbers > 1:
                    continue
                place = np.full(len(self.lobed_patches), -1)
                place[part.at] = np.arange(len(part))
                on = np.flatnonzero(left)
                on = on[place[row[at[on]]] >= 0]
                if len(on):
                    parts.append((k, upload(on, torch.long), upload(place[row[at[on]]], torch.long)))
                    left[on] = False
            if left.any():
                raise ValueError("on some of these patches the state holds the numbers of a lobe, not the flux")
            self._sorted[patches] = index(np.flatnonzero(flat[at])), index(np.flatnonzero(~flat[at] & ~lobed)), parts
        return self._sorted[patches]


class Stood:
    """What an incident state differs from, on its lobed patches: the light that stands (coflo.transport.standing_light). Such a state (SplitField.stood) holds on them the difference alone, nothing on the patches
    without one; the flat patches, the moments and all else are those of the whole. SplitResponse.respond answers the light that stands once and the differences at every build.

    key: the light that stands: another object when it is another light. light: a function that gives it as a whole split state. marks [NP] (uint8): not 0 for the patches with a difference, a tensor that is
    not written to again. many: None, or the patches that have one at every build ([NP] bool, on the host)."""

    def __init__(self, key, light, marks, many=None):
        self.key, self.light, self.marks, self.many = key, light, marks, many


class Later:
    """Light that a coupling brought to the lobed patches of an incident state and that is not written there yet (SplitField.later). Of the light by direction the numbers of a lobe are known for a patch as a whole;
    it lies on the nodes by the share of each. To write that out took a product over the whole state, and whoever answers it read the state again. The learned state is written over the same rows afterwards and
    takes the light along (Modes.directed), and the read state of light that lies so is one product of the two (SplitReadout.respond). Everybody else who asks for the numbers gets them
    (SplitField.held).

    over: whether the light takes the place of what the rows hold. pieces: of every part [(rows of the part, light [rows, numbers, 1, 3], Weigh from there to the nodes, scale [rows, s^2, 3] or None)]; idle: (part, rows)
    on which nothing lies then."""

    def __init__(self, parts, over):
        self.over, self.pieces, self.idle = over, [[] for _ in range(parts)], []

    def write(self, k, z):
        """The light on the rows z of a part."""
        for _, light, weigh, scale in self.pieces[k]:
            weigh(light, z, add=not self.over, scale=scale)
        for part, some in self.idle:
            if part == k:
                z[some] = 0
        self.pieces[k], self.idle = [], [(part, some) for part, some in self.idle if part != k]

    def whole(self, k, jobs):
        """(light, Weigh, scale) of a part whose light is one piece on all its rows in their order; else None."""
        if len(self.pieces[k]) != 1 or not self.over:
            return None
        rows, light, weigh, scale = self.pieces[k][0]
        return (light, weigh, scale) if isinstance(rows, slice) and rows.start == 0 and rows.stop == jobs else None


class SplitField:
    """A split state: ``values`` [n, 3] holds the flat patches' nodes, then the rows of the full patches, then the numbers of the lobed
    ones, part after part; ``flat`` [flat patches, s^2, 3], ``full`` (a PatchField, or None) and ``held`` (for every part [patches, numbers,
    s^2, 3]) are views of it. Domain operators work on ``full`` through rows(), compact() and add() as on a dense state.

    moments: also keep the bin moments [NP * NB * 5, 3] of what is added (flux and first moments of su, sv, az, ap), all
    a Global generator reads of the source state. The hats reproduce linear functions, so these are the moments of the
    functional state the same packets would give."""

    streamed, lattices = False, None

    def __init__(self, split, spatial_nodes, angular_nodes, values=None, *, moments=False, dtype=torch.float32):
        self.split, self.carrier = split, split.carrier
        self.nodes = (int(spatial_nodes), int(angular_nodes))
        sizes, s = split.sizes(*self.nodes), self.nodes[0] ** 2
        self.later = None                           # light that a coupling brought and that is not in ``held`` yet (Later)
        self._values = torch.zeros((sum(sizes), 3), dtype=dtype, device=split.carrier.device) if values is None else values
        if len(self._values) != sum(sizes):
            raise ValueError("the values are not the rows of this split state")
        flat, full, *held = self._values.split(sizes)
        self.flat = flat.view(-1, s, 3)
        self.full = PatchField(split.carrier, split.full_patches, *self.nodes, values=full, lattices=split.lattices(*self.nodes)) if len(full) else None
        self._held = [v.view(len(p), p.numbers(self.nodes[1]), s, 3) for v, p in zip(held, split.parts)]
        self.hidden = None                          # [NP] bool: the patches that without() leaves out
        self.dark = None                            # [NP] bool: patches on which the state is known to hold nothing, the same ones at every build
        self.unlit = None                           # .. those of this build (on the device: nobody lists them)
        self.stood = None                           # an incident state that holds the difference from the light that stands (Stood); an answer that is kept from build to build (True): nobody adds to it
        car = split.carrier
        self.moments = torch.zeros((car.NP * car.NB * 5, 3), dtype=dtype, device=car.device) if moments else None

    @property
    def held(self):
        self._write()
        return self._held

    @property
    def values(self):
        self._write()
        return self._values

    @values.setter
    def values(self, x):
        if x is not self._values:                       # (``values += x`` comes by here with the tensor itself)
            raise ValueError("the parts of a split state are views of its values: write into these")

    def _write(self):
        if self.later is not None:
            later, self.later = self.later, None
            for k, z in enumerate(self._held):
                later.write(k, z)

    @property
    def dtype(self):
        return self._values.dtype

    def of(self, op):
        """The numbers that this state holds for the operator of one of its parts, [patches, numbers, s^2, 3]."""
        return self.held[self.split.place[id(op)]]

    def like(self, values):
        return SplitField(self.split, *self.nodes, values=values[0])

    def flush(self):
        return self

    def divide_(self, value):
        self.values /= value
        if self.moments is not None:
            self.moments /= value
        return self

    def nbytes(self):
        return self.values.numel() * self.values.element_size()

    def rows(self, patches):
        return self._full().rows(patches)

    def compact(self, patches):
        return self._full().compact(patches)

    def _full(self):
        if self.full is None:
            raise ValueError("no patch of this state keeps the direction")
        return self.full

    def add(self, patch, bins, q, flux):
        flux = flux.to(self.dtype)
        dev = patch.device
        if self.moments is not None:
            at = (patch * self.carrier.NB + bins)[:, None] * 5 + torch.arange(5, device=dev)
            w = torch.cat((torch.ones_like(q[:, :1]), q[:, :4].clamp(0, 1)), 1).to(self.dtype)
            self.moments.index_add_(0, at.reshape(-1), (w[:, :, None] * flux[:, None, :]).reshape(-1, 3))
        if len(self.flat):
            flat = self.split.flat[patch]
            at, w = hat_stencil(q[:, :2], self.nodes[0])
            w = (w * flat[:, None]).to(self.dtype)                              # a packet on another patch adds nothing here
            at = (self.split.row[patch] * flat)[:, None] * self.nodes[0] ** 2 + at
            self.values.index_add_(0, at.reshape(-1), (w[:, :, None] * flux[:, None, :]).reshape(-1, 3))
        if self.full is not None:
            self.full.add(patch, bins, q, flux)
        if self.held:
            with self.by_direction() as field:
                field.add(patch, bins, q, flux)

    @contextlib.contextmanager
    def by_direction(self):
        """An empty state of the direction nodes on the lobed patches (a PatchField); what is added to it is brought to the numbers on leaving."""
        split, (s, a), NB = self.split, self.nodes, self.carrier.NB
        field = PatchField(self.carrier, split.lobed_patches, s, a, dtype=self.dtype, lattices=split.lattices(s, a, True))
        yield field
        x = field.values.view(-1, NB, s * s, a * a, 3)
        for part, z in zip(split.parts, self.held):
            at = upload(part.at, torch.long)
            for k in torch.arange(len(part), device=at.device).split(64):
                z[k] += part.op.encode(x[at[k]].transpose(2, 3).reshape(len(k), NB * a * a, s * s, 3).float()).to(z.dtype)

    def landing(self, skip=None, some=None, plan=None):
        """(light, Landing) for light that arrives by direction on the lobed patches without ``skip``, or on ``some`` of them alone (indices): light [rows, NB a^2,
        s^2, 3], zeros; or None where there are no such patches. take() brings it to the numbers. A patch takes 1.8 MB: a scene with thousands of them is
        better done piece by piece. plan: a Landing of the caller's, for a list that is not asked for again."""
        if plan is None:
            plan = self.split.landing(skip, some) if self.held else None
        if plan is None or not plan.count:
            return None
        s, a = self.nodes
        return torch.zeros((plan.count, self.carrier.NB * a * a, s * s, 3), dtype=torch.float32, device=self.values.device), plan

    def take(self, landing):
        """Brings the light of landing() to the numbers. The products with the incident directions of Columns go over the direction nodes that hold anything
        (coflo.transport.lobes.lit_nodes), a few percent of them where the light comes from sources or from caustic chains; and over all of them, as dense
        products, where more than LIT_SHARE of the nodes were lit when the Landing's light was last looked at (LitShare: the first take of a Landing waits for
        the device to count them, a later one goes by the take before), or where these products are too few for a look to pay (LIT_READS)."""
        light, plan, parts = *landing, self.split.parts
        single = light.dtype == torch.float32 and light.is_contiguous() and self.values.dtype == torch.float32
        by_nodes = [single and hasattr(parts[k].op, "add_lit") and len(parts[k].op.E) == light.shape[1] for k, _, _ in plan.jobs]
        size = lambda rows: rows.stop - rows.start if isinstance(rows, slice) else len(rows)
        reads = sum(size(places) * -(-parts[k].op.numbers // 32) for (k, places, _), on in zip(plan.jobs, by_nodes) if on)       # (of a patch's light, by the dense products)
        lit = None if reads >= LIT_READS * plan.count else (None, None)
        for (k, places, rows), on in zip(plan.jobs, by_nodes):
            op, z = parts[k].op, self.held[k]
            if on:
                if lit is None:
                    lit = lit_nodes(op.run, light, lambda place: plan.lit(place) <= LIT_SHARE)
                if lit[1] is not None:
                    op.add_lit(light, lit, rows, z, places)
                    continue
            if isinstance(places, slice):
                op.add(light[rows], z[places])
            else:
                z.index_add_(0, places, op.encode(light[rows]))

    @classmethod
    def unset(cls, split, nodes):
        """A state whose values are not set yet, for a caller that writes them all."""
        return cls(split, *nodes, values=torch.empty((sum(split.sizes(*nodes)), 3), dtype=torch.float32, device=split.carrier.device))

    @contextlib.contextmanager
    def without(self, patches):
        """The state without its rows on these patches ([NP] bool) for the surface responses (SplitResponse.respond), which leave
        them out. The rows stay where they are: a domain operator, which reads ``full``, would find them."""
        self.hidden = patches
        try:
            yield self
        finally:
            self.hidden = None

    def marginal(self, patches):
        """[len(patches), s^2, 3]: the flux per spatial node of these patches, of an incident state. On a lobed patch it is known where a diffuse
        response or a mirror shares it."""
        (flat, rows), (full, full_rows), lobed = self.split.sort(patches)
        if not len(full) and not lobed:
            return self.flat[rows]
        out = torch.empty((len(patches), self.nodes[0] ** 2, 3), dtype=self.dtype, device=self.values.device)
        out[flat] = self.flat[rows]
        for k, at in zip(full.split(64), full_rows.split(64)) if len(full) else ():
            out[k] = self.full.values.view(len(self.split.full_patches), self.carrier.NB, self.nodes[0] ** 2, -1, 3)[at].sum((1, 3))
        for part, at, rows in lobed:
            out[at] = self.held[part][rows].sum(1)
        return out

    def dense(self):
        """The same outgoing state as a dense FunctionalField (a flat patch sends the same radiance in every direction)."""
        car, (s, a) = self.carrier, self.nodes
        out = FunctionalField(car, s, a, dtype=self.dtype)
        view = out.values.view(car.NP, car.NB, s * s, a * a, 3)
        m = node_shares(car.nz, car.nphi, a, car.device).view(car.nz, 1, a * a).expand(-1, car.nphi, -1).reshape(car.NB, 1, a * a, 1)
        for p in torch.arange(len(self.flat), device=car.device).split(64):
            view[self.split.flat_patches[p]] = self.flat[p][:, None, :, None, :] * m.to(self.dtype)
        if self.full is not None:
            view[self.split.full_patches] = self.full.values.view(-1, *view.shape[1:])
        for part, z in zip(self.split.parts, self.held):
            for op, rows in part.by_operator():
                for k in torch.arange(len(part), device=car.device)[rows].split(64):
                    view[part.patches[k]] += op.table(z[k], torch.empty((len(k), *view.shape[1:]), dtype=torch.float32, device=car.device)).to(self.dtype)
        return out


def mean_albedo(operator):
    """[3] (float64): the share of the flux of an even incident state that an operator sends on: the rho of diffuse_albedo, of any operator."""
    nz, nphi = operator.nz, operator.nphi
    m_in = node_shares(nz, nphi, round(math.sqrt(operator.shape[2] // (nz * nphi))), operator.device)
    return (operator.spectrum.to(torch.complex128)[:, 0].real.sum(1) * m_in).sum(1) / m_in.sum()


def worth(carrier, patches, albedo, strayed, numbers, price, holds=None):
    """[len(patches)] (long): which of several forms of a response each of these patches takes: the one at which

        (area of the patch / area of a nominal patch) x albedo x strayed  +  price x (numbers + HOLDS where it is more than the flux)

    is least. Of light that comes evenly from all sides the first term is what a patch sends in a wrong direction with that form, in units of what falls on a nominal patch (a square of the carrier's least patch size,
    the length by which its owner chose how finely light is resolved). So a direction is held where it puts right more than ``price`` of such a unit. The patch's own area and its material alone enter: no light, no
    pose, and nothing of the other surfaces.
    strayed, numbers: of every form. On an analytic surface all patches take the form of the largest number that one of them asks for: its assembly joins patches that hold the same.
    holds: another number than HOLDS (``within``: 0 where the memory alone is counted); None: HOLDS."""
    dev = carrier.device
    nominal = min(float(s.patch_size) for s in carrier.specs) ** 2
    strayed, numbers = (torch.as_tensor(v, dtype=DT, device=dev) for v in (strayed, numbers))
    wrong = (carrier.patch_area[patches].to(DT) / nominal * float(albedo))[:, None] * strayed[None]
    fee = HOLDS * (numbers > 1) if holds is None else float(holds) * (numbers > 1).to(DT)
    pick = (wrong + float(price) * (numbers + fee)[None]).argmin(1)
    for i, spec in enumerate(carrier.specs):
        if spec.kind != "mesh":
            on = carrier.patch_surface[patches] == i
            if bool(on.any()):
                pick[on] = pick[on][numbers[pick[on]].argmax()]
    return pick


PAIR = 3 * (INCIDENT[0] ** 2 + OUTGOING[0] ** 2)    # the floats of an incident and an outgoing state for one number of a patch: its flux, or one direction of a surface's response


class Rows:
    """What the states hold beside the forms that ``within`` chooses, for its count: base [NP] bool: the patches that are flat when they hold no direction (the others are full then); shared [NP] bool: those that
    hold their flux beside any direction (a diffuse response shares them); apart [NP] bool: the boundaries of domains whose numbers the states hold; fixed: the floats of these; full: the floats of a full patch."""

    def __init__(self, base, shared, apart, fixed, full):
        self.base, self.shared, self.apart, self.fixed, self.full = base, shared, apart, int(fixed), int(full)

    def held(self, groups, picks):
        """The floats of an incident and an outgoing state (StateSplit.held) when the patches of every group take these forms."""
        lobed, plain = torch.zeros(len(self.base), dtype=torch.long, device=self.base.device), torch.zeros_like(self.base)
        for (patches, _, _, numbers, _), pick in zip(groups, picks):
            n = torch.as_tensor(numbers, dtype=torch.long, device=pick.device)[pick]
            lobed.index_add_(0, patches, torch.where(n > 1, n, 0))
            plain[patches[n == 1]] = True
        some = lobed > 0
        rows = int((lobed + (self.shared | plain))[some].sum()) + int((~some & self.base).sum())
        return PAIR * rows + self.full * int((~some & ~self.base & ~self.apart).sum()) + self.fixed


def within(carrier, budget, groups, rows, holds=None):
    """(the forms of every group's patches, [len(patches)] long each; what was done, a dict): the forms that ``worth`` chooses at the least price at which an incident and an outgoing state hold no more than ``budget``
    floats, and then, in the order in which a falling price would bring them, every further step of a patch to its next form that still fits. So the budget is never exceeded, and what is left of it is less than
    the cheapest step that anybody could still take, or than the step of the next in line that did not fit.

    groups: of every response that is not diffuse (patches, albedo, strayed, numbers, pinned): as ``worth`` takes them; pinned [len(patches)] long: the form of a patch that does not choose (the chain surfaces,
    which hold their flux alone; those that hold everything), -1 elsewhere. They are counted as they are. rows: Rows. holds: as in ``worth``: what holding directions at all costs beside them, in directions. It is
    a fit of frame time (HOLDS), no memory: with 0 the order is that of the memory alone.
    The price is the same unknown for all patches, so the nominal area, which only scales it, does not matter. Patches of equal area and material change their form at the same price: the order among them, and
    among all steps, is by the price at which a step would come (its gain in what strays by its cost in numbers, times the patch's area and albedo), and for equal ones by the index of the patch in the carrier.
    An analytic surface is one chooser: its largest patch decides, as in ``worth``, and its step costs what all its patches hold. Only area, material and the order of the patches enter: no light, no pose."""
    budget, fee = int(budget), HOLDS if holds is None else float(holds)

    def at(price):
        raw = [worth(carrier, patches, albedo, strayed, numbers, price, holds=holds) for patches, albedo, strayed, numbers, _ in groups]
        picks = [torch.where(g[4] >= 0, g[4], pick) for g, pick in zip(groups, raw)]
        return raw, picks, rows.held(groups, picks)
    nominal = min(float(s.patch_size) for s in carrier.specs) ** 2
    scales = [on_host(carrier.patch_area[patches].to(DT)) / nominal * float(albedo) for patches, albedo, *_ in groups]
    high = 2 * max([float(s.max()) * max(strayed) for s, (_, _, strayed, _, _) in zip(scales, groups) if len(s)], default=0.) + 1e-300
    raw, picks, held = at(high)
    if held > budget:
        raise ValueError(f"the states hold {held:,} floats with the flux alone on every patch that chooses: a budget of {budget:,} cannot be met")
    low, free = 0., at(0.)
    if free[2] <= budget:
        high, (raw, picks, held) = 0., free
    for _ in range(1100):                                                       # the least price that meets the budget, to the last bit: the count falls as the price rises
        mid = .5 * (low + high)
        if not low < mid < high:
            break
        got = at(mid)
        if got[2] <= budget:
            high, (raw, picks, held) = mid, got
        else:
            low = mid
    # what is left: the steps that a lower price would bring, in its order
    state = dict(lobed=np.zeros(carrier.NP, dtype=np.int64), plain=np.zeros(carrier.NP, dtype=np.int64))
    base, shared, apart = (on_host(v) for v in (rows.base, rows.shared, rows.apart))
    chosen, moves, units, least, wheres = [on_host(p).copy() for p in picks], [], [], None, [on_host(g[0]) for g in groups]
    for g, ((patches, _, strayed, numbers, pinned), scale) in enumerate(zip(groups, scales)):
        d, n, where, first = np.asarray(strayed, dtype=np.float64), np.asarray(numbers, dtype=np.int64), on_host(patches), on_host(raw[g])
        m = n + fee * (n > 1)
        np.add.at(state["lobed"], where, np.where(n[chosen[g]] > 1, n[chosen[g]], 0))
        np.add.at(state["plain"], where, n[chosen[g]] == 1)
        onward, slope = np.full(len(n), -1), np.zeros(len(n))                   # of every form: the next one that a falling price brings, and the price of it for a patch of scale one
        for j in range(len(n)):
            for k in range(j + 1, len(n)):
                if m[k] > m[j] and d[k] < d[j] and (d[j] - d[k]) / (m[k] - m[j]) >= slope[j]:
                    onward[j], slope[j] = k, (d[j] - d[k]) / (m[k] - m[j])
        choosers, surface, loose = [], on_host(carrier.patch_surface[patches]), on_host(pinned) < 0
        for i, spec in enumerate(carrier.specs):
            on = np.flatnonzero(surface == i)
            if not len(on) or not loose[on].any():
                continue
            if spec.kind == "mesh":
                choosers += [(on[[a]], scale[on[a]], first[on[a]]) for a in np.flatnonzero(loose[on])]
            else:
                choosers.append((on[loose[on]], scale[on].max(), first[on[0]]))
        for mine, size, j in choosers:
            step, u = 0, len(units)
            units.append((g, mine))
            while onward[j] >= 0:
                k = onward[j]
                moves.append((size * slope[j], int(where[mine[0]]), step, u, int(j), int(k), PAIR * int(n[k] - n[j]) * len(mine)))
                least = moves[-1][6] // len(mine) if least is None else min(least, moves[-1][6] // len(mine))
                j, step = k, step + 1
    left, dealt, refused = budget - held, [], 0
    if moves and left >= least:
        M = np.array([(a[0], a[1], a[2], a[3], a[6]) for a in moves])
        stop = np.full(len(units), 1 << 30)
        np.minimum.at(stop, M[:, 3].astype(np.int64), np.where(M[:, 4] > left, M[:, 2], 1 << 30).astype(np.int64))     # a step that cannot fit ends its patch
        order = [i for i in np.lexsort((M[:, 2], M[:, 1], -M[:, 0])) if M[i, 2] < stop[int(M[i, 3])]]
        ended = np.zeros(len(units), dtype=bool)

        def floats(p):
            return np.where(state["lobed"][p] > 0, PAIR * (state["lobed"][p] + (shared[p] | (state["plain"][p] > 0))), np.where(base[p], PAIR, np.where(apart[p], 0, rows.full))).sum()
        for i in order:
            price, _, step, u, j, k, _ = moves[i]
            if ended[u]:
                continue
            g, mine = units[u]
            n, p = groups[g][3], wheres[g][mine]
            before = floats(p)
            state["lobed"][p] += n[k] - (n[j] if n[j] > 1 else 0)
            state["plain"][p] -= n[j] == 1
            more = int(floats(p) - before)
            if more <= left:
                left, chosen[g][mine] = left - more, k
                dealt.append((g, int(p[0]), len(p), int(n[j]), int(n[k]), float(price)))
            else:
                state["lobed"][p] -= n[k] - (n[j] if n[j] > 1 else 0)
                state["plain"][p] += n[j] == 1
                ended[u], refused = True, refused + 1
            if left < least:
                break
    picks = [upload(c, torch.long) for c in chosen]
    return picks, dict(budget=budget, holds=fee, price=high, at_price=held, counted=budget - left, dealt=dealt, refused=refused)


class SplitResponse:
    """The surface responses of a carrier on split states (see the module text). It holds no pose."""

    def __init__(self, carrier, operators, spatial, *, tolerance=.02, reduce=.01, domains=(), price=None, unseen=None, every=None, budget=None, holds=None):
        """operators: {group: compiled K, or its RotationOperator}; the responses are taken as invariant under a turn
        about the normal. spatial: the SpatialWeights of the composition; groups < 0 are domain boundaries. tolerance, reduce: what may be
        left out of a diffuse response and of the others (see the module text). domains: the domain operators of the composition. The boundary of one with
        ``forms`` (coflo.transport.medium_factor.CompiledMedium) holds the numbers of these; the other boundaries keep the direction.
        price: every patch holds of a response that is not diffuse as many directions as are worth it to that patch (``worth``), from the flux alone to all of them, by its own area and its material. The flux of
        the light is kept by every form; a patch that holds the flux alone answers like a diffuse one of the mean albedo of its response. None: all directions that the response tells apart.
        unseen: [NP] bool, or None: patches whose state is never looked at, whatever the view (the surfaces on which the paths of a camera go on: DeltaChains.unread). With a price they hold the flux alone. What they send in
        a wrong direction shows only in what it lights, spread over all that lies there; and the light of the sources, which they mirror sharply, the chains carry. So does the boundary of a domain that is unseen and
        whose operator can say what it does with flux alone (``by_flux``: coflo.transport.domain_factor.CompiledDomain).
        every: [NP] bool, or None: patches that hold every direction their response tells apart, whatever the price (for a comparison: worklog 165).
        budget: the floats that an incident and an outgoing state may hold together (StateSplit.held: 4 bytes each; a build holds several such states, and what else it holds is not counted here). The price is
        then not given but found: the least one at which the states hold no more, the same for all patches, and what is left is dealt out in the order of that price (``within``); ``price`` itself is only read as
        "not None". ``unseen`` and ``every`` keep their patches as without a budget, and they are counted. ``budgeted``: what was found (price, held, left, dealt). ValueError where the flux alone is more.
        holds: with a budget, what holding directions at all costs a patch beside them, in directions; None: HOLDS, a fit of frame time; 0: the memory alone decides the order."""
        car = self.carrier = carrier
        if budget is None and holds is not None:
            raise ValueError("holds is read with a budget alone")
        priced = price is not None or budget is not None
        self.domains = [d for d in domains if getattr(d, "forms", ())]
        thin = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
        self._by_flux = []                                                      # (domain, its patches, its matrix on the flux at their nodes [1 or 3, outgoing nodes, incident nodes])
        for d in domains:
            if priced and unseen is not None and hasattr(d, "by_flux") and not getattr(d, "forms", ()) and bool(unseen[d.patches].all()):
                self._by_flux.append((d, d.patches, d.by_flux()))
                thin[d.patches] = True
        self.spatial, self.tolerance = spatial, float(tolerance)
        used = [g for g in spatial.groups if g >= 0]
        self.albedo, self.plain, rotation = {}, {}, {}                          # the diffuse groups; the patches of the others that hold the flux alone, (mean albedo, patches)
        for g in used:
            K = operators[g]
            K = K if isinstance(K, RotationOperator) else RotationOperator(K, car.nz, car.nphi)
            rho = diffuse_albedo(K, self.tolerance)
            if rho is None:
                rotation[g] = K
            else:
                self.albedo[g] = rho.to(car.device)
        # the patches that need the flux, and those that need a group's numbers: for their response, or for a row of the read state
        primary, further = read_rows(car, spatial.blocks)
        needs = {g: primary == g for g in used}
        for g, patches in [*further, *((g, spatial.groups[g][0]) for g in used)]:
            needs[g][patches] = True
        self.forms = []                                                         # (group with a lobe, its operator as some patches hold it (coflo.transport.lobes), [NP] bool: these patches)

        def shorter_forms(g, whole):
            """(the forms of this group, the fewest numbers first and the whole response last; the patches that need it; its mean albedo; the flux alone among the forms)."""
            forms = [(op, strayed) for op, strayed in shorter(rotation[g]) if op.numbers < whole.numbers] + [(whole, 0.)]
            return forms, torch.nonzero(needs[g])[:, 0], mean_albedo(rotation[g]), next((k for k, (op, _) in enumerate(forms) if op.numbers == 1), None)
        self.budgeted, ready = None, {}
        if budget is not None:                                                  # one price for all groups: their forms first
            ready = {g: shorter_forms(g, lobe(K, float(reduce))) for g, K in rotation.items() if bool(needs[g].any())}
            asked = []
            for forms, patches, albedo, few in ready.values():
                pinned = torch.full((len(patches),), -1, dtype=torch.long, device=car.device)
                if unseen is not None and few is not None:
                    pinned = torch.where(unseen[patches], few, pinned)
                if every is not None:
                    pinned = torch.where(every[patches], len(forms) - 1, pinned)
                asked.append((patches, float(albedo.mean()), [s for _, s in forms], [op.numbers for op, _ in forms], pinned))
            held = [d for d in domains if getattr(d, "forms", ())]
            apart = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
            for d in held:
                apart[d.patches] = True
            rows = Rows((primary >= 0) | thin, torch.stack([apart & False, *(needs[g] for g in self.albedo)]).any(0), apart,
                        3 * sum(len(d.patches) * (INCIDENT[0] ** 2 * form.numbers + OUTGOING[0] ** 2 * form.leaving) for d in held for form in d.forms),
                        3 * car.NB * (INCIDENT[0] ** 2 * INCIDENT[1] ** 2 + OUTGOING[0] ** 2 * OUTGOING[1] ** 2))
            picks, self.budgeted = within(car, budget, asked, rows, holds)
            ready = {g: (*made, pick) for (g, made), pick in zip(ready.items(), picks)}
        for g, K in rotation.items():
            if not bool(needs[g].any()):
                continue
            if g in ready:
                forms, patches, albedo, few, pick = ready[g]
            else:
                whole = lobe(K, float(reduce))
                if price is None:
                    self.forms.append((g, whole, needs[g]))
                    continue
                forms, patches, albedo, few = shorter_forms(g, whole)
                pick = worth(car, patches, albedo.mean(), [s for _, s in forms], [op.numbers for op, _ in forms], price)
                if unseen is not None and few is not None:
                    pick = torch.where(unseen[patches], few, pick)
                if every is not None:
                    pick = torch.where(every[patches], len(forms) - 1, pick)
            for k, (op, _) in enumerate(forms):
                on = torch.zeros_like(needs[g])
                on[patches[pick == k]] = True
                if not bool(on.any()):
                    continue
                if op.numbers == 1:                                             # (the flux alone: a flat patch)
                    self.plain[g], needs[g] = (albedo.to(car.device), on), needs[g] & ~on
                else:
                    self.forms.append((g, op, on))
        none = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
        lobed = torch.stack([none, *(on for _, _, on in self.forms)]).any(0)
        flux = lobed & torch.stack([none, *(needs[g] for g in self.albedo), *(few for _, few in self.plain.values())]).any(0)
        listed = lambda mask: torch.nonzero(mask)[:, 0]
        parts = [(op, listed(on)) for _, op, on in self.forms]
        if bool(flux.any()):
            parts.append((Columns.uniform(car.nz, car.nphi, OUTGOING[1], INCIDENT[1], car.device), listed(flux)))
        lists = len(parts)                                                      # (behind them those of the domains, to which no surface responds)
        parts += [(form, d.patches) for d in self.domains for form in d.forms]
        self.split = split = StateSplit(car, (primary >= 0) & ~lobed | thin, parts)
        if self.budgeted is not None:
            self.budgeted.update(held=split.held(), left=int(budget) - split.held())
            if split.held() > int(budget):
                raise RuntimeError(f"the states hold {split.held():,} floats, more than the budget of {int(budget):,}: the count of split_states.within is not that of the states")
        self._by_flux = [(d, run(on_host(split.row[patches])), M) for d, patches, M in self._by_flux]
        self._thin = thin if self._by_flux else None
        self.part_of, surfaces = split.part_of[:len(self.forms)], len(set(split.part_of[:lists]))        # of every form: the part of the state that holds its numbers
        uniform = split.parts[split.part_of[lists - 1]] if bool(flux.any()) else None
        # flat patches, and the flux of lobed ones: spatial weights times albedo, summed over the groups of the patch: one matrix per patch and channel
        some = split.flat_patches if uniform is None else torch.cat((split.flat_patches, uniform.patches))
        diffuse = torch.zeros((len(some), 3, OUTGOING[0] ** 2, INCIDENT[0] ** 2), dtype=torch.float32, device=car.device)
        row = torch.full((car.NP,), -1, dtype=torch.long, device=car.device)
        row[some] = torch.arange(len(some), device=car.device)
        for g, rho in self.albedo.items():
            patches, W = spatial.groups[g]                                      # (every patch of a diffuse group is among them)
            diffuse.index_add_(0, row[patches], W * rho.float()[None, :, None, None])
        for g, (rho, few) in self.plain.items():
            patches, W = spatial.groups[g]
            on = few[patches]
            diffuse.index_add_(0, row[patches[on]], W[on] * rho.float()[None, :, None, None])
        self.matrix, self._responds, self._weighs = diffuse[:len(split.flat_patches)], [], []
        for k, part in enumerate(split.parts[:surfaces]):
            if part is uniform:
                responds, W = np.ones(len(part), dtype=bool), diffuse[len(split.flat_patches):]
            else:                                                               # a patch that is only read with the group does not respond with it
                responds, of, W, at = np.zeros(len(part), dtype=bool), np.zeros(len(part), dtype=np.int64), [], 0
                for g in dict.fromkeys(g for (g, _, _), j in zip(self.forms, self.part_of) if j == k):
                    patches, matrix = spatial.groups[g]
                    row = np.full(car.NP, -1)
                    row[on_host(patches)] = np.arange(len(patches))
                    mine = np.flatnonzero(np.isin(part.which, [i for i, op in enumerate(part.ops) if any(op is o and h == g for h, o, _ in self.forms)]) & (row[on_host(part.patches)] >= 0))
                    responds[mine], of[mine] = True, at + row[on_host(part.patches)[mine]]
                    W.append(matrix)
                    at += len(matrix)
                W = (W[0] if len(W) == 1 else torch.cat(W))[run(of[responds])]
            self._responds.append(responds)
            self._weighs.append(Weigh(W))
        for part in split.parts[surfaces:]:
            self._responds.append(np.zeros(len(part), dtype=bool))
            self._weighs.append(None)
        # most of the flat patches are of one colour: their matrix is the plain one, times the albedo
        self.run, self._plain, (rows, nodes) = lobe_program(car.nphi), plain_weights(INCIDENT[0], OUTGOING[0], car.device).float().contiguous(), self.matrix.shape[2:]
        level = (self.matrix * self._plain).sum((2, 3)) / (self._plain * self._plain).sum()
        off = (self.matrix - level[:, :, None, None] * self._plain).abs().amax((1, 2, 3)) > EVEN * self.matrix.abs().amax((1, 2, 3))
        self._level, self._uneven = level.contiguous(), self.matrix[off].contiguous() if bool(off.any()) else None
        self._own, self._flat = torch.where(off, torch.cumsum(off, 0) - 1, -1).to(torch.int32).contiguous(), split.flat_patches.to(torch.int32).contiguous()
        self._whole, self._without, self._answer = self._steps(None), WeakTensorKeyDictionary(), None
        black = torch.zeros(car.NP, dtype=torch.bool, device=car.device)       # patches that send nothing, whatever arrives
        black[split.flat_patches] = self.matrix.abs().amax((1, 2, 3)) == 0
        black &= ~thin
        split.black = black if bool(black.any()) and not self.domains and not len(split.full_patches) else None

    @property
    def operators(self):
        """{group with a lobe: its operator, the form with the most directions that a patch holds}."""
        return {g: op for g, op, _ in self.forms}

    def holds(self, domain):
        """Whether the states hold the numbers of this domain operator, or the flux alone at its boundary: it then works on them (``through``)."""
        return any(d is domain for d in (*self.domains, *(d for d, *_ in self._by_flux)))

    def through(self, domain, incident, out, **options):
        """out += the response of a domain that the states hold to incident."""
        for d, rows, M in self._by_flux:
            if d is domain:
                x, y = incident.flat[rows], out.flat[rows]
                sent = (M[0] @ x.reshape(-1, 3) if len(M) == 1 else torch.einsum("coi,ic->oc", M, x.reshape(-1, 3))).view(y.shape)
                out.flat[rows] = y + sent
                if out.unlit is not None:                                       # (what is dark on one side can send what comes through from the other)
                    out.unlit = out.unlit & ~self._thin
                return out
        return domain.respond(incident, out, **options)

    def _steps(self, hidden):
        """For every part of a state whose rows on the patches ``hidden`` ([NP] bool, or None) are left out: (its Weigh, the rows without a response), either None
        where there are none. And the patches on which the response is zero because of ``hidden``."""
        steps = []
        for part, responds, weigh in zip(self.split.parts, self._responds, self._weighs):
            on = responds if hidden is None else responds & ~on_host(hidden)[on_host(part.patches)]
            rows, rest = np.flatnonzero(on), np.flatnonzero(~on)
            steps.append((weigh.some(run(np.cumsum(responds)[rows] - 1), run(rows), run(rows)) if len(rows) else None, run(rest) if len(rest) else None))
        dark = None if hidden is None else hidden.clone()
        if dark is not None:
            for patches in (self.split.full_patches, *(d.patches for d in self.domains)):
                dark[patches] = False                                           # (there the operators of the domains write)
        return steps, dark

    def _flat_answers(self, x, hidden, before, out):
        """out [flat patches, S^2, 3] = before (None: nothing) + the answers of the flat patches to x [flat patches, s^2, 3], those of the patches ``hidden`` left out."""
        if not len(out):
            return
        if x.is_cuda and x.dtype == out.dtype == torch.float32 and x.is_contiguous() and out.is_contiguous():
            self.run.flat_answers(len(out) * out.shape[1], self._plain, self._level, self._own, self._uneven, self._flat, hidden, out.shape[1], x.shape[1], x, before, out)
            return
        x = x if hidden is None else x * ~hidden[self.split.flat_patches][:, None, None]
        part = torch.einsum("pcoi,pic->poc", self.matrix, x)
        out.copy_(part if before is None else before + part)

    def _responses(self, hidden):
        if hidden is None:
            return self._whole
        if hidden not in self._without:
            self._without[hidden] = self._steps(hidden)
        return self._without[hidden]

    def incident(self, moments=False):
        return SplitField(self.split, *INCIDENT, moments=moments)

    def outgoing(self):
        return SplitField(self.split, *OUTGOING)

    def respond(self, incident, out=None):
        """out (an outgoing split state) += S incident, without the patches that without() hides. Returns it: another state than ``out`` where that is kept (``stood``)."""
        new, hidden, before = out is None, incident.hidden, None
        if new and incident.stood is not None:
            return self._differs(incident, hidden)
        if not new and out.stood is not None:
            before, out = out, SplitField.unset(self.split, OUTGOING)
        out = SplitField.unset(self.split, OUTGOING) if new else out
        self._flat_answers(incident.flat, hidden, None if new else out.flat if before is None else before.flat, out.flat)
        if out.full is not None and (new or before is not None):                # (the operators of the domains add to what is there)
            out.full.values.zero_() if new else out.full.values.copy_(before.full.values)
        steps, dark = self._responses(hidden)
        for k, ((weigh, rest), x, y) in enumerate(zip(steps, incident.held, out.held)):
            if rest is not None and (new or before is not None):
                y[rest] = 0 if new else before.held[k][rest]
            if weigh is not None:
                weigh(x, y, add=not new, onto=None if before is None else before.held[k])
        out.dark = dark if new else None
        # what is without light sends none (but the operators of the domains write on their own patches)
        black = self.split.black
        unlit = None if not new else incident.unlit if black is None or incident.unlit is None else incident.unlit | black
        out.unlit = None if out.full is not None or self.domains else black if unlit is None else unlit
        return out

    def _differs(self, incident, hidden):
        """respond() to a state that differs from light that stands on some of its lobed patches (Stood): the answer to that light is kept, and only the patches that have a difference now or had one at the
        build before are answered again. The state returned is kept too, for the next build: whoever adds to it gets another one."""
        about, (steps, dark) = incident.stood, self._responses(hidden)
        kept = self._answer
        if kept is None or kept["key"] is not about.key or kept["hidden"] is not hidden:
            whole = about.light()
            whole.hidden = hidden
            answer, now = self.respond(whole), SplitField.unset(self.split, OUTGOING)
            now.values.copy_(answer.values)
            now.stood = True
            kept = self._answer = dict(key=about.key, hidden=hidden, stood=answer, now=now, marks=torch.zeros_like(about.marks),
                                       jobs=[None if weigh is None else (upload(on_host(part.patches)[_listed(weigh.to, len(part))], torch.int32), *_places(weigh)) for part, (weigh, _) in zip(self.split.parts, steps)])
        out = kept["now"]
        if out.full is not None:                                                # (what the operators of the domains added at the build before)
            out.full.values.zero_()
        self._flat_answers(incident.flat, hidden, None, out.flat)
        for job, (weigh, _), part, x, stood, y in zip(kept["jobs"], steps, self.split.parts, incident.held, kept["stood"].held, out.held):
            if weigh is None:
                y.zero_()                                                       # (a domain's numbers, or nothing)
                continue
            patches, of, to = job
            if about.many is not None and 2 * int(about.many[on_host(part.patches)].sum()) > weigh.jobs:      # (most have a difference at every build: all of them by one product)
                weigh(x, y, onto=stood)
            else:
                matrix = weigh.matrix if weigh.matrix.dim() == 4 else weigh.matrix[:, None].expand(-1, 3, -1, -1)
                part.op.run.renewed(weigh.jobs * x.shape[1] * weigh.rows, patches, about.marks, kept["marks"], of, to, matrix.contiguous(), weigh.rows, weigh.matrix.shape[-1], x, stood, x.shape[1], y)
        kept["marks"], black = about.marks, self.split.black
        out.dark, unlit = dark, incident.unlit if black is None or incident.unlit is None else incident.unlit | black
        out.unlit = None if self.domains else black if unlit is None else unlit
        return out

    # ------------------------------------------------------------------------------------------------ learned Global state
    @torch.no_grad()
    def global_incident(self, model, geometry, source, chunk=256, into=None):
        """The learned incident Global state E (coflo.training.global_training.global_incident) on split states: E is a
        sum of node modes, E = sum_r coef(p, b, r) B_r, so its marginal on a flat patch is the sum of the coefficients
        over the bins times the marginals of the modes, the numbers of a lobed one come from those of the modes, and its direction nodes are
        only written on the full patches. source: a split source state with moments. A model may name patches on which E is taken as zero
        (``zero_patches``, a bool [NP] mask: boundaries its training left unconstrained). A model that keeps its factors between
        the builds (coflo.transport.kept_factors.KeptFactors) gives the state itself. into: an incident state to add E to, in place of a new one."""
        if source.moments is None:
            raise ValueError("the generator reads the bin moments of the source state: incident(moments=True)")
        if hasattr(model, "incident"):
            return model.incident(geometry, source, into)
        car, split = self.carrier, self.split
        E = SplitField.unset(split, INCIDENT) if into is None else into
        coefficients = _coefficients(model, geometry, source.moments.view(car.NP, car.NB, 5, 3))
        zero = getattr(model, "zero_patches", None)

        def of(patches):
            coef = coefficients(patches)                                                        # [n, NB, 3, R]
            return coef if zero is None else coef * (~zero[patches]).to(coef.dtype).view(-1, 1, 1, 1)
        modes = Modes(split, model)
        for first in range(0, len(split.flat_patches), 4 * chunk):
            rows = slice(first, first + 4 * chunk)
            modes.flat(E, rows, of(split.flat_patches[rows]).sum(1), add=into is not None)
        directed = torch.cat((split.full_patches, split.lobed_patches))
        if len(directed):
            modes.directed(E, torch.cat([of(patches) for patches in directed.split(chunk)]), add=into is not None)
        return E

    def readout(self, unread=None, borders=False):
        return SplitReadout(self, unread, borders)


def _listed(rows, many):
    """Rows (a slice, index tensor or None: all) as an array on the host."""
    return np.arange(many) if rows is None else np.arange(many)[rows] if isinstance(rows, slice) else on_host(rows)


def _places(weigh):
    """(of, to) of a Weigh as lists for a kernel (int32; None: every job has the row of its number)."""
    return tuple(None if rows is None or (isinstance(rows, slice) and not rows.start) else upload(np.arange(rows.start, rows.start + weigh.jobs) if isinstance(rows, slice) else on_host(rows), torch.int32)
                 for rows in (weigh.of, weigh.to))


class Modes:
    """The node modes B_r of a Global generator on split states: the state sum_r coef[p, b, c, r] B_r from its coefficients."""

    def __init__(self, split, model):
        modes = model.modes().detach()                                                          # [R, s^2 a^2]
        self.split, self.modes = split, modes
        places = modes.view(len(modes), model.s ** 2, model.a ** 2)
        self.along = places.sum(-1)
        self.onto = [part.op.onto(places) for part in split.parts]
        self.rows = [run(len(split.full_patches) + part.at) for part in split.parts]

    def flat(self, E, rows, coef, add=False):
        """The flat patches ``rows`` (a slice): coef [n, 3, R], summed over the direction bins. add: onto what E holds there, else in its place."""
        part = torch.matmul(coef, self.along.to(coef.dtype)).mT.to(E.dtype)
        E.flat[rows].add_(part) if add else E.flat[rows].copy_(part)

    def directed(self, E, coef, chunk=256, add=False):
        """All others: coef [full patches, then lobed ones, NB, 3, R]. The light that a coupling left to be written later (E.later) is written with it."""
        full = len(self.split.full_patches)
        for first in range(0, full, chunk):
            rows = slice(first, min(first + chunk, full))
            values, part = E.full.values.view(full, coef.shape[1], -1, 3), torch.einsum("pbcr,rn->pbnc", coef[rows], self.modes.to(coef.dtype)).to(E.dtype)
            values[rows].add_(part) if add else values[rows].copy_(part)
        later, E.later = E.later, None
        for k, (part, z, onto, rows) in enumerate(zip(self.split.parts, E._held, self.onto, self.rows)):
            even = None if later is None or not add or not isinstance(part.op, Columns) else later.whole(k, len(part))
            if even is not None and even[1].matrix.dim() == 3 and even[2] is None:
                light, weigh, _ = even
                part.op.from_modes(coef[rows], onto, out=z, even=(light.view(len(part), -1, 3), weigh.matrix[:, :, 0]))
                continue
            if later is not None:
                later.write(k, z)
            part.op.from_modes(coef[rows], onto, out=z, add=add)


def _coefficients(model, geometry, moments):
    """patches -> [len(patches), NB, 3, R]: the coefficients of the node modes in a generator's ``decode``."""
    from .persistent_generator import PersistentGenerator
    scale = torch.exp(model.log_scale)
    if isinstance(model, PersistentGenerator):
        local, relation = geometry
        f = model.factors(local)
        O = model.outgoing(f, local, relation, moments)
        a = f["a"].view(local.P, local.NB, 3, 16, 16)

        def of(patches):
            coef = torch.einsum("pbcrn,pbcn->pbcr", a[patches], relation.gather_full(O, patches)) * scale
            return coef * (local.area[patches][:, None] * local.share[None])[:, :, None, None]
        return of
    t = model.tokens(geometry)
    z = model.receiver_latent(t, model.sender_latent(t, geometry, moments))

    def of(patches):
        a = Fn.softplus(model.head_a(model._tb(t, geometry, patches))).view(len(patches), geometry.NB, 3, model.R_out, model.K)
        return torch.einsum("pbcrk,pck->pbcr", a, z[patches]) * scale
    return of


class _Lobe:
    """The rows of one group with a lobe in a read state: ``part`` of the incident state, the ``weigh`` from there to the rows, the operator of the
    read, the ``first`` row and the patches. On the boundary of a medium no ``weigh``: its operator writes the numbers, those of the light it scatters and those of
    ``across``, the light that crosses it."""

    def __init__(self, part, op, weigh, first, patches, own, joins, present, across=None):
        self.part, self.op, self.weigh, self.first, self.patches, self.own, self.joins, self.present, self.across = part, op, weigh, first, patches, own, joins, present, across

    def __len__(self):
        return len(self.patches)

    @property
    def blocks(self):
        """(first row, patches, _present) of what is joined with itself only: the rows of the patches' own group, the further ones."""
        ends = 0, self.own, len(self)
        return [(a, self.patches[a:b], p) for a, b, p in zip(ends[:-1], ends[1:], self.present) if b > a]


class SplitReadout(MaterialReadout):
    """The read response (coflo.transport.material_readout) on split states. A row (patch, group) of a diffuse group
    holds the radiance per spatial node alone, whatever the state of its patch; a row of any other group its direction
    nodes. The joins of the assembled readout between direction bins act on every patch by itself, so they are put into
    the operators of the read once; an assembly of a read state then joins patches only. Those joins are the same for every direction, as is
    what a covered part of a patch does to its nodes: they act on the few numbers of a lobe, before its direction nodes are written.

    unread: [NP] bool, whole surfaces that the reader never reads (the chain surfaces of a first-hit reader, where it
    continues the path, coflo.transport.compose). They have no rows.

    borders: the patches of a mesh surface are joined at all borders at which the surface is smooth, also where their lattices do not meet node by node, and where one holds its flux alone and the
    other the light by direction (coflo.transport.borders). Without it an assembly is that of the dense read state: it joins the nodes that are one point with one frame, and only on a surface whose
    patches all hold the same."""

    def __init__(self, response, unread=None, borders=False):
        super().__init__(response.carrier, response.spatial)
        self.response, split = response, response.split
        self.unread = unread if unread is not None and bool(unread.any()) else None
        car, dev = self.carrier, self.carrier.device
        n = len(self._keys)
        self.row_patch = torch.cat((torch.arange(car.NP, device=dev), self._keys % car.NP if n else self._keys))
        row_group = torch.cat((self.primary, torch.div(self._keys, car.NP, rounding_mode="floor")))
        diffuse = torch.tensor(sorted(response.albedo), dtype=torch.long, device=dev)
        flat = torch.isin(row_group, diffuse)
        for g, (_, few) in response.plain.items():                              # the patches of a group with a lobe that hold the flux alone: read like a diffuse one
            flat |= (row_group == g) & few[self.row_patch]
        held = torch.ones_like(flat) if self.unread is None else ~self.unread[self.row_patch]
        rows = lambda mask: torch.nonzero(mask & held)[:, 0]
        # the rows with direction: those that a domain operator writes, then group after group; in a group the patches' own rows are first. Then those of the media
        # whose numbers the states hold
        boundary, own = rows(row_group < 0), torch.zeros(car.NP, dtype=torch.bool, device=dev)
        own[split.full_patches] = True
        media = [boundary[torch.isin(self.row_patch[boundary], d.patches)] for d in response.domains]
        self.flat_rows, by_group = rows(flat), [boundary[own[self.row_patch[boundary]]], *(rows((row_group == g) & on[self.row_patch]) for g, _, on in response.forms), *media]
        self.full_rows = torch.cat(by_group)
        self.slot = torch.full((len(row_group),), NOBODY, dtype=torch.long, device=dev)
        self.slot[self.flat_rows] = torch.arange(len(self.flat_rows), device=dev)
        self.slot[self.full_rows] = -1 - torch.arange(len(self.full_rows), device=dev)            # full row k: -1 - k
        self.flat_patch, self.own_flat = self.row_patch[self.flat_rows], int((self.flat_rows < car.NP).sum())
        self.S, self.A = OUTGOING
        self.per = car.NB * self.S ** 2 * self.A ** 2
        self.lattice = HatLattice(self.S, self.A)
        self.plain = plain_weights(INCIDENT[0], self.S, dev)
        self.scale = torch.zeros((len(self.flat_rows), 3), dtype=torch.float32, device=dev)      # albedo of the flat rows
        for g, rho in [*response.albedo.items(), *((g, rho) for g, (rho, _) in response.plain.items())]:
            self.scale[row_group[self.flat_rows] == g] = rho.float()
        # the blocks of the assembly: (first row, patches); which nodes are joined holds no pose
        further = lambda g: [patches if self.unread is None else patches[~self.unread[patches]] for h, patches in self.extra if h == g]
        blocks, first = [(0, self.flat_patch[:self.own_flat])], self.own_flat
        for g in dict.fromkeys(g for g, _ in self.extra if g in response.albedo):
            for patches in further(g):
                blocks.append((first, patches))
                first += len(patches)
        self.flat_joins = FlatJoins(car, [b for b in blocks if len(b[1])], self.S, self.S, meshes=not borders)
        self.domain = self.row_patch[by_group[0]]                                                # the patches whose rows a domain operator writes
        self.own, self.present = _SomePatches(car, self.domain, self.S, self.A), _present(car, self.domain)
        self.lobes, first = [], len(self.domain)
        for form, (g, op, _) in enumerate(response.forms):
            some, k = by_group[1 + form], response.part_of[form]
            if len(some):
                patches, own = self.row_patch[some], int((some < car.NP).sum())
                place = np.full(car.NP, -1)
                place[on_host(split.parts[k].patches)] = np.arange(len(split.parts[k]))
                weigh = Weigh(self.plain.expand(len(some), -1, -1), of=run(place[on_host(patches)]))
                two = [b for b in ((0, patches[:own]), (own, patches[own:])) if len(b[1])]
                self.lobes.append(_Lobe(k, op.joined(), weigh, first, patches, own, FlatJoins(car, two, self.S, self.S, meshes=not borders), [_present(car, p) for p in (patches[:own], patches[own:])]))
                first += len(some)
        for some, domain in zip(media, response.domains):
            if len(some):
                patches, (form, across) = self.row_patch[some], (*domain.forms, None)[:2]                                # (no part for light that crosses a medium that lets none across)
                self.lobes.append(_Lobe(split.place[id(form)], form.joined(), None, first, patches, len(some), FlatJoins(car, [(0, patches)], self.S, self.S), [_present(car, patches), None], across))
                first += len(some)
        self._reader, self.borders, self.flat_nodes, self._jobs = None, None, None, {}
        if borders and any(face[1] == "mesh" for face in car._faces):
            from .borders import Borders
            self.borders = Borders(self)

    def respond(self, incident, operators=None):
        dev, per = self.carrier.device, self.S ** 2
        numbers = torch.empty((self.sizes[2], 3), dtype=torch.float32, device=dev)
        for lobe, z in zip(self.lobes, self._of_lobes(numbers)):
            if lobe.weigh is None:
                z.zero_()                                                       # (a domain operator adds to them)
            elif not self._evenly(lobe, getattr(incident, "later", None), z):
                lobe.weigh(incident.held[lobe.part], z)
        out = SplitReadField(self, numbers=numbers)
        out.flat[:] = torch.einsum("oi,pic->poc", self.plain, incident.marginal(self.flat_patch)) * self.scale[:, None, :]
        if out.base is not None:
            out.base.values.zero_()
        return out

    def _evenly(self, lobe, later, z):
        """The numbers z of a lobe's rows from light that a coupling left to be written (Later): it lies on the nodes of a patch by the share of each, and so does what the read makes of it. Returns whether that
        could be done: not where the light is in several pieces, or not of all rows."""
        if later is None or not later.over or len(later.pieces[lobe.part]) != 1 or not z.is_cuda:
            return False
        rows, light, weigh, scale = later.pieces[lobe.part][0]
        kept = self._jobs.get(id(lobe))
        if kept is None or kept[0] is not rows and not (isinstance(rows, slice) and isinstance(kept[0], slice) and rows == kept[0]):
            many = len(self.response.split.parts[lobe.part])
            place = np.full(many, -1)
            place[_listed(rows, many)] = np.arange(weigh.jobs)
            of = place[_listed(lobe.weigh.of, many)]
            kept = self._jobs[id(lobe)] = rows, None if (of < 0).any() else upload(of, torch.int32)
        if kept[1] is None:
            return False
        run, (jobs, many, S2, _), plain = lobe.op.run, z.shape, self.response._plain
        folded = torch.empty((jobs, S2, 3), dtype=torch.float32, device=z.device)
        run.folded(jobs * S2, plain, 0, S2, plain.shape[1], kept[1], weigh.matrix.contiguous(), None if scale is None else scale.contiguous(), folded)
        run.evenly(jobs * -(-many * S2 * 3 // PIECE) * GROUP, kept[1], light.contiguous(), folded, many, S2, z)
        return True

    @property
    def sizes(self):
        """The rows of three floats that a read state has: of the flat rows, of those that domain operators write as direction nodes, of the numbers of the lobes; and of all full
        rows written as direction nodes."""
        per = self.S ** 2
        return len(self.flat_rows) * per, len(self.domain) * self.per, sum(len(lobe) * lobe.op.leaving for lobe in self.lobes) * per, len(self.full_rows) * self.per

    def _of_lobes(self, numbers):
        """The numbers [n, 3] of all lobes, lobe by lobe: [rows, numbers, s^2, 3] each."""
        per = self.S ** 2
        return [v.view(len(lobe), lobe.op.leaving, per, 3) for v, lobe in zip(numbers.split([len(lobe) * lobe.op.leaving * per for lobe in self.lobes]), self.lobes)]

    @property
    def reader(self):
        """What a read at single directions needs besides the numbers (kernel ``read`` of lobes.cu), made when a state is read that way first."""
        if self._reader is None:
            car, dev, program = self.carrier, self.carrier.device, self.lobes[0].op.run
            senders, before, per = Senders([lobe.op for lobe in self.lobes], program), len(self.domain), self.S ** 2
            op, begins, at = np.full(len(self.full_rows), -1), np.zeros(len(self.full_rows), np.int64), 0
            rests, after, self.rests = np.zeros(len(self.full_rows), np.int64), 0, []                  # the numbers of the columns beside direction nodes
            for k, lobe in enumerate(self.lobes):
                rows = slice(lobe.first, lobe.first + len(lobe))
                op[rows], begins[rows] = k, at + np.arange(len(lobe)) * lobe.op.leaving * per * 3
                at += len(lobe) * lobe.op.leaving * per * 3
                if lobe.op.near["nodes"] and lobe.op.near["columns"]:
                    self.rests.append(k)
                    rests[rows] = after + np.arange(len(lobe)) * lobe.op.near["columns"] * per * 3
                    after += len(lobe) * lobe.op.near["columns"] * per * 3
            patches = self.row_patch[self.full_rows]
            ratio, volume = node_mass_ratio(car, self.S), _node_volume(self.lattice, dev).view(per, -1).sum(1)         # (the direction's shares of a node sum to one)
            place = (1 / volume)[None].float() if ratio is None else (1 / volume)[None].float() * ratio[patches][:, :, None].expand(-1, -1, self.S).reshape(-1, per)
            reads = program.struct("Reads", op=upload(op, torch.int32), begins=upload(begins, torch.int64), rests=upload(rests, torch.int64), per=(1 / car.patch_area[patches]).float(), at_place=place.contiguous(), S=self.S, own=int(ratio is not None))
            count = np.array([len(lobe) for lobe in self.lobes], float)
            self._reader = senders.data, reads, before, float((count * senders.length).sum() / count.sum())
        return self._reader

    def field(self, values):
        return SplitReadField(self, values)

    def _joined(self, lobe, z):
        """The numbers of a lobe with the joins between patches, which are the same for every number: [rows, numbers, s^2, 3], a copy."""
        n, numbers = z.shape[:2]
        v = z.transpose(1, 2).reshape(n * self.S ** 2, numbers * 3)
        lobe.joins.apply(v)
        return v.view(n, self.S ** 2, numbers, 3).transpose(1, 2).contiguous()

    def _at_poles(self, lobe, nodes):
        """The joins at the poles of sphere faces turn the directions: they act on the direction nodes."""
        for first, patches, present in lobe.blocks if lobe.joins.rings else ():
            join_at_poles(nodes[first:first + len(patches)], self.carrier, (self.S, self.S, self.A, self.A), present)
        return nodes

    def boundary(self, state, domain, poles=False):
        """[patches x NB s^2 a^2, 3]: the light that an outgoing state says a medium scatters, as the direction nodes of an assembled read state on its boundary, for a reader
        that takes an order from there. domain: the medium's operator, one whose numbers the states hold."""
        lobe = next(k for k in self.lobes if k.weigh is None and k.part == self.response.split.place[id(domain.forms[0])])
        nodes = torch.empty((len(lobe), self.carrier.NB, self.S ** 2, self.A ** 2, 3), dtype=torch.float32, device=self.carrier.device)
        lobe.op.table(self._joined(lobe, state.of(domain.forms[0])), nodes)
        return (self._at_poles(lobe, nodes) if poles else nodes).view(-1, 3)

    def nbytes(self):
        return (len(self.flat_rows) * self.S ** 2 + len(self.full_rows) * self.per) * 3 * 4


class SplitReadField:
    """A read state on split rows (SplitReadout), with the interface of MaterialField. ``values`` [n, 3]: the flat rows
    (s^2 nodes), then the full rows (NB x s^2 x a^2 nodes); ``base``: the rows of domain boundaries as a PatchField, where their operators
    write. A state that comes from a response holds the numbers of its lobes (``numbers``, one tensor a lobe), also when it is assembled. Their direction nodes, 2.3 MB a patch,
    are written when somebody asks for ``values``, or reads so many points that it costs less than the lists of the numbers (coflo.transport.lobes)."""

    reads_material = True
    streamed = False

    def __init__(self, readout, values=None, numbers=None):
        """values: a whole state, as ``values`` gave it; or numbers [n, 3]: those of all lobes behind each other (SplitReadout.sizes), and the rest is empty."""
        r = self.readout = readout
        flat, domain, _, full = r.sizes
        self.carrier, self._values, self._pool = r.carrier, values, numbers
        self.numbers = None if numbers is None else r._of_lobes(numbers)
        head = torch.empty((flat + domain, 3), dtype=numbers.dtype, device=numbers.device) if values is None else values[:flat + domain]
        self._head, self.flat = head, head[:flat].view(-1, r.S ** 2, 3)
        self.full = None if values is None else values[flat:]
        self.base = PatchField(self.carrier, r.domain, r.S, r.A, values=head[flat:], lattices=r.own) if domain else None
        self._nodes, self._across, self._polar, self._rest = None, {}, False, None

    @property
    def values(self):
        self._write()
        return self._values

    @property
    def dtype(self):
        return self._head.dtype

    def _rows(self, lobe):
        """[rows, NB, s^2, a^2, 3]: the direction nodes of a lobe's rows."""
        r = self.readout
        return self.full[lobe.first * r.per:(lobe.first + len(lobe)) * r.per].view(-1, self.carrier.NB, r.S ** 2, r.A ** 2, 3)

    def of(self, op):
        """The numbers of a medium's form (CompiledMedium.forms), for its operator to add to."""
        for k, lobe in enumerate(self.readout.lobes):
            if lobe.across is op:
                if k not in self._across:
                    self._across[k] = torch.zeros((len(lobe), op.leaving, self.readout.S ** 2, 3), dtype=torch.float32, device=self.carrier.device)
                return self._across[k]
            if lobe.weigh is None and lobe.part == self.readout.response.split.place[id(op)]:
                return self.numbers[k]
        raise KeyError("no rows of this read state belong to that medium")

    def _write(self):
        """The direction nodes of the lobes, where they are not there yet."""
        r = self.readout
        if self._values is None:
            self._values = torch.empty((r.sizes[0] + r.sizes[3], 3), dtype=self._head.dtype, device=self._head.device)
            self._values[:len(self._head)] = self._head
            whole = SplitReadField(r, self._values)
            self._head, self.flat, self.full, self.base = whole._head, whole.flat, whole.full, whole.base
        for k, (lobe, z) in enumerate(zip(r.lobes, self.numbers or ())):
            nodes = self._rows(lobe)
            lobe.op.table(z, nodes)
            if k in self._across:
                lobe.across.table(self._across[k], nodes, add=True)
                car, a = self.carrier, r.A
                join_directions(nodes.view(-1, car.nz, car.nphi, r.S ** 2, a, a, 3))
            if self._polar:
                r._at_poles(lobe, nodes)
        self.numbers, self._pool, self._across, self._polar, self._rest = None, None, {}, False, None

    def blocks(self, device=None, copy=False):
        return [self.values if device is None else self.values.detach().to(device, copy=copy)]

    def nbytes(self):
        """Of a state that is written as direction nodes."""
        return self.readout.nbytes()

    def rows(self, patches):
        """As FunctionalField.rows for the patches' own rows with direction (what a domain operator writes)."""
        return self.base.rows(patches)

    def expose(self, exposure):
        """As MaterialField.expose."""
        r = self.readout
        self._nodes = self._rest = None
        parts = [(self._rows(lobe) if self.numbers is None else self.numbers[k][:, :, :, None, :], lobe.patches) for k, lobe in enumerate(r.lobes)]
        exposure.normalise_all(([(self.flat[:, None, :, None, :], r.flat_patch)] if len(self.flat) else []) + parts, r.s_in, r.S)
        return self

    def assemble(self, reconstruct=False, poles=False):
        """As MaterialField.assemble."""
        r, car = self.readout, self.carrier
        self._nodes = self._rest = None
        common = None
        if r.borders is not None:
            if reconstruct or self._pool is None:
                raise ValueError("the borders of a state are joined once, as it comes from its response, and without the reconstruction at open edges")
            common = r.borders.common(self)
        r.flat_joins.apply(self.flat.view(-1, 3), poles, reconstruct)
        sizes = r.S, r.S, r.A, r.A
        if self.base is not None:                               # not made by a joined operator
            for part in self.base.values.view(-1, car.nz, car.nphi, r.S ** 2, r.A, r.A, 3).split(256):
                join_directions(part)
            assemble_values(self.base.values, car, sizes, patches=r.domain, reconstruct=reconstruct, poles=poles, directions=False, present=r.present)
        if common is not None:
            r.borders.put(self, common)
        if self._across or (reconstruct and any(lobe.joins.edges for lobe in r.lobes)):          # (the reconstruction cuts single values off: it needs the direction nodes)
            self._write()
        if self.numbers is not None:                            # the joins between patches are the same for every number; those at a pole wait for the direction nodes
            for lobe, z in zip(r.lobes, self.numbers):
                if lobe.joins:
                    z.copy_(r._joined(lobe, z))
            self._polar = bool(poles)
            return self
        for lobe in r.lobes:
            nodes = self._rows(lobe)
            for first, patches, present in lobe.blocks:
                assemble_values(nodes[first:first + len(patches)].reshape(-1, 3), car, sizes, patches=patches, reconstruct=reconstruct, poles=poles, directions=False, present=present)
        return self

    def _node_radiance(self):
        """[flat rows * s^2, 3]: the radiance the lumped evaluator gives at the spatial nodes of the flat rows."""
        if self._nodes is None:
            self._nodes = (self.flat * flat_radiance(self.carrier, self.readout.flat_patch, self.readout.S)[..., None]).reshape(-1, 3)
        return self._nodes

    def radiance(self, patch, bins, q, material=None):
        """As MaterialField.radiance."""
        r = self.readout
        group, scale = r.group_scale(patch, q) if material is None else material
        row = patch
        if r.extra:
            further = r.extra_row(patch, group)
            row = torch.where(further >= 0, further, patch)
        slot = r.slot[row]
        if r.unread is not None and bool((slot == NOBODY).any()):
            raise ValueError("a read on a patch the state was made without (SplitReadout, unread)")
        flat = slot >= 0
        out = torch.empty((len(patch), 3), dtype=self.dtype, device=patch.device)
        if len(self.flat):
            at, w = hat_stencil(q[:, :2].to(torch.float32), r.S)
            table = self._node_radiance()
            at = slot.clamp_min(0)[:, None] * r.S ** 2 + at
            out[:] = torch.bmm(w[:, None, :], table[at])[:, 0]
        k = torch.nonzero(~flat)[:, 0]
        if len(k):
            out[k] = self._from_numbers(-1 - slot[k], patch[k], bins[k], q[k])
        scale = torch.where((group >= 0)[:, None], scale, torch.ones_like(scale))
        return out * scale.to(out.dtype)

    def sees(self):
        """Whether seen() can answer the records of a camera: the state is there as numbers alone."""
        r = self.readout
        return (self.numbers is not None and len(r.lobes) > 0 and not self._across and not (self._polar and any(lobe.joins.rings for lobe in r.lobes)) and not len(r.domain)
                and self._head.dtype == torch.float32)

    def seen(self, records, rows, count, out, bad):
        """out [pixels, 3] (float64) += this state at the records of a camera (coflo.rendering.kernel_camera: ``rows`` rows of which count [1], on the device, are taken), times their weights and the scale of
        their material: radiance() for all of them, by launches that nobody waits for. Records without an address are left out. bad [1] counts those on a patch that the state was made without."""
        r = self.readout
        senders, reads, _, _ = r.reader
        if self._rest is None and r.rests:
            self._rest = torch.cat([r.lobes[k].op.rest(self.numbers[k]).reshape(-1, 3) for k in r.rests])
        if r.flat_nodes is None:
            r.flat_nodes = flat_radiance(self.carrier, r.flat_patch, r.S).contiguous()
        run = r.lobes[0].op.run
        reads.set(rest=self._rest, row=None, bin=None, q=None, numbers=self._pool)
        sight = run.struct("Sight", count=count, first=0, patch=records["patch"], bin=records["bin"], pixel=records["pixel"], group=records["group"], q=records["q"], weight=records["weight"],
                                                  scale=records["scale"], keys=r._keys if len(r._keys) else None, further=len(r._keys), patches=int(self.carrier.NP), slot=r.slot, nobody=NOBODY,
                                                  flat=self.flat if len(self.flat) else None, nodes=r.flat_nodes if len(self.flat) else None, bad=bad)
        for first in range(0, rows, SEEN):
            sight.set(first=first)
            run.seen(min(SEEN, rows - first), senders, reads, sight, out)
        reads.set(numbers=None, rest=None)
        return out

    def _from_numbers(self, row, patch, bins, q):
        """The radiance of full rows from the numbers of their lobes, where that takes less than to write their direction nodes and to read those."""
        r = self.readout
        if self.numbers is not None and (self._across or self._polar and any(lobe.joins.rings for lobe in r.lobes)):
            self._write()
        if self.numbers is None or not r.lobes:
            return self._lumped(row, patch, bins, q)
        senders, reads, before, length = r.reader
        if 2 * len(row) * length > r.sizes[3]:                  # (a number of four nodes takes about twice the time of a direction node; WL150)
            self._write()
            return self._lumped(row, patch, bins, q)
        out = torch.zeros((len(row), 3), dtype=torch.float32, device=row.device)
        if before:                                              # rows that a domain operator wrote
            k = torch.nonzero(row < before)[:, 0]
            if len(k):
                out[k] = self._lumped(row[k], patch[k], bins[k], q[k]).float()
        if self._rest is None and r.rests:
            self._rest = torch.cat([r.lobes[k].op.rest(self.numbers[k]).reshape(-1, 3) for k in r.rests])
        reads.set(rest=self._rest, row=torch.where(row < before, -1, row).int().contiguous(), bin=bins.int().contiguous(), q=q.float().contiguous(), numbers=self._pool)
        self.readout.lobes[0].op.run.read(len(row), senders, reads, out)
        reads.set(row=None, bin=None, q=None, numbers=None, rest=None)
        return out

    def _lumped(self, row, patch, bins, q):
        """The lumped evaluator of FunctionalField.radiance with the moments of a full row."""
        car, lattice = self.carrier, self.readout.lattice
        node, weight = lattice.stencil(q)
        values = (self._head[self.readout.sizes[0]:] if self.full is None else self.full)[((row * car.NB + bins) * lattice.per)[:, None] + node]
        volume = _node_volume(lattice, car.device)[node]
        ratio = node_mass_ratio(car, lattice.sizes[0])
        share = weight / (volume * (car.patch_area[patch] * car.bin_projected[bins])[:, None])
        if ratio is not None:
            share = share * ratio[patch[:, None], node // lattice.stride[0]]
        return torch.bmm(share[:, None, :].to(values.dtype), values)[:, 0]


def flat_radiance(carrier, patches, nodes):
    """[len(patches), nodes^2] (float32): radiance per unit of flux at the spatial nodes of an outgoing state without
    direction: 1 / (node volume x patch area x pi), with the chart's node masses where they are not uniform."""
    axis = torch.full((nodes,), float(nodes - 1), dtype=DT, device=carrier.device)
    axis[0] *= 2
    axis[-1] *= 2
    per = (axis[:, None] * axis[None, :]).reshape(1, -1) / (carrier.patch_area[patches].to(DT) * carrier.bin_projected.sum())[:, None]
    ratio = node_mass_ratio(carrier, nodes)
    if ratio is not None:
        per = per * ratio[patches][:, :, None].expand(-1, -1, nodes).reshape(len(patches), -1)
    return per.float()
