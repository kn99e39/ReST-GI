"""States that keep the direction only on the patches whose response uses it, and the responses on them.

A response that does not depend on direction, a diffuse one, is K = rho x m 1^T: it counts the flux that arrives the
same from every direction (1^T) and sends the same radiance in every direction (m: the projected measure of the
outgoing direction nodes). Of the incident state of its patch it uses the flux per spatial node alone, summed over all
directions, and of its outgoing state the flux per spatial node is all there is to know. The 64 direction bins with
their 7^2 or 11^2 nodes hold nothing else on such a patch. A split state leaves them out:

  flat patches   the state's marginal over direction: s^2 spatial nodes x RGB
  full patches   the functional state as everywhere else: NB x s^2 x a^2 nodes x RGB (a FunctionalField on these
                 patches): glossy and mirror responses, boundaries of media and dielectrics

The marginal is exact, not a reduced basis: hats and direction bins sum to one, so the flux of a flat patch and the
result of every later response to it are those of the functional state. What changes is the sampling error of the
compiled operator (its deviation from rho m 1^T, one fixed pattern over the directions), which is gone.

Which patches are flat is measured on the compiled operators, not read from a material: after the mean over the
rotations about the normal (coflo.transport.operator.RotationOperator) the largest singular value of K - rho m 1^T, in
the L2 norm of radiance, must be at most ``tolerance`` x rho. A patch is full where a group that is not diffuse has a
row of the read state (coflo.transport.material_readout): on the whole face when it is the face's own group, else on the
patches that hold it and their neighbours, whose nodes the readout joins.

On the full patches an operator is applied through the directions that it tells apart, its largest singular directions in the
same norm (ReducedOperator): the incident state's values in these directions, times the spatial weights, times what the
operator sends for each. A glossy lobe has a few tens to a few hundred of them among the 3136 direction nodes of a patch, a
diffuse response one. The rest, below ``reduce`` x rho, is left out. What is left out there is the sampling error of the
compiled operator: against an independent half of the samples, the glossy floor of the Playground's near room has an error
of 0.94 % with 52 directions and of 1.60 % with all of them, its rough metal 0.705 % with 327 and 0.701 % with all
(WL148). An operator with more directions than that pays for (a mirror's) is applied by azimuth frequency
(SpectralOperator).

Everything here belongs to the surfaces themselves: which patches are flat, the products of the operators with the
spatial weights, the operators of the read. No pose enters, so a rigid edit reuses all of it; an edit changes the
coupling C (coflo.transport.link_coupling) and the states.

  SplitResponse(carrier, operators, spatial)      the surface responses S on split states
    .incident(), .outgoing()                      empty split states
    .respond(x, out, sparse)                      out += S x
    .global_incident(generator, geometry, s)      the learned incident Global state E on split states
    .readout(unread)                              the read response (coflo.transport.material_readout) on split states
"""

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.weak import WeakTensorKeyDictionary

from ..physical.cuda_kernel import on_host, run_of, upload
from .field import FunctionalField, PatchLattices, _node_volume
from .lattice import HatLattice
from .link_coupling import hat_stencil, node_mass_ratio
from .material_readout import MaterialReadout, plain_weights, read_rows
from .operator import RotationOperator
from .readout import FlatJoins, _present, assemble_values, join_directions

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)                # spatial and angular nodes of the states
NOBODY = -(1 << 30)                                 # slot of a row that a read state does not hold


def node_shares(nz, nphi, nodes, device="cuda"):
    """[nz * nodes^2] (float64): projected solid angle of the direction nodes of one azimuth sector, as a share of the
    hemisphere's (all sectors together sum to one); the pattern m of a diffuse response."""
    axis = torch.full((nodes,), 1 / (nodes - 1), dtype=DT, device=device)
    axis[0] *= .5
    axis[-1] *= .5
    ring = torch.arange(nz, dtype=DT, device=device)
    share = (((ring + 1) / nz) ** 2 - (ring / nz) ** 2) / nphi
    return (share[:, None] * (axis[:, None] * axis[None, :]).reshape(-1)[None]).reshape(-1)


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


def sector_values(nphi, device="cuda"):
    """[nphi, 2 (nphi / 2 + 1)] (float32): the values at the azimuth sectors from the real and imaginary parts of their
    frequencies 0 .. nphi / 2: torch.fft.irfft as a matrix."""
    k, m = (torch.arange(n, dtype=DT, device=device) for n in (nphi, nphi // 2 + 1))
    angle = 2 * math.pi * k[:, None] * m[None] / nphi
    weight = torch.where((m == 0) | (2 * m == nphi), 1., 2.) / nphi
    return torch.stack((torch.cos(angle) * weight, -torch.sin(angle) * weight), -1).reshape(nphi, -1).float()


def _put_rows(y, rows, part, fresh):
    """y[rows] = part where they are fresh, else y[rows] += part. rows: a slice, or different indices."""
    if fresh:
        y[rows] = part
    elif isinstance(rows, slice):
        y[rows] += part
    else:
        y.index_add_(0, rows, part)


class ReducedOperator:
    """An operator by its largest singular directions, K = D E^T (see the module text). E [n_in, R]: the directions of the
    incident state it tells apart; D [3, n_out, R]: what it sends for each. One basis for the three colour channels."""

    def __init__(self, encode, decode):
        self.encode, self.decode = encode.float().contiguous(), decode.float().contiguous()

    def add(self, W, x, y, rows, fresh=False):
        """Rows (a slice, or indices) of the outgoing values y [patches, NB, so, ao, 3] += the response to the incident values x
        [n, NB, si, ai, 3]: the spatial weights W [n or 1, 3, so, si], then the operator. fresh: the rows hold nothing yet; they
        are written, whatever stands there."""
        (n, NB, si, ai), (so, ao) = x.shape[:4], y.shape[2:4]
        z = x.permute(0, 4, 2, 1, 3).reshape(n * 3 * si, NB * ai) @ self.encode
        z = torch.matmul(W, z.view(n, 3, si, -1))                                                       # [n, 3, so, R]
        z = torch.matmul(z.transpose(0, 1).reshape(3, n * so, -1), self.decode.mT)                      # [3, n so, n_out]
        _put_rows(y, rows, z.view(3, n, so, NB, ao).permute(1, 3, 2, 4, 0), fresh)


class SpectralOperator:
    """A RotationOperator on the values of full patches. The products are ordered by what they move: a state has 2 to 3 MB a
    patch, and carrying it from one order of its values to another took three quarters of a response. So the three colour
    channels stay together and the last product, over the azimuth sectors, writes in the state's own order."""

    def __init__(self, operator):
        self.operator, self.sectors = operator, sector_values(operator.nphi, operator.device)

    def add(self, W, x, y, rows, fresh=False):
        """As ReducedOperator.add."""
        K, nz, nphi = self.operator, self.operator.nz, self.operator.nphi
        (n, _, si, ai), (so, ao) = x.shape[:4], y.shape[2:4]
        x = torch.matmul(W.transpose(0, 1), x.permute(4, 0, 2, 1, 3).reshape(3, n, si, -1))             # [3, n, so, n_in]
        X = torch.fft.rfft(x.view(3, -1, nz, nphi, ai), dim=3)
        M = X.shape[3]
        X = X.permute(0, 3, 1, 2, 4).reshape(3 * M, -1, nz * ai)                                        # per azimuth frequency
        Y = torch.bmm(X, K.spectrum.reshape(3 * M, nz * ao, -1).mT)                                     # [3 M, n so, nz ao]
        Y = torch.view_as_real(Y).view(3, M, n, so, nz, ao, 2).permute(2, 4, 1, 6, 3, 5, 0).reshape(n * nz, 2 * M, -1)
        sectors, y = self.sectors.expand(n * nz, -1, -1), y.view(-1, nz, nphi, so * ao * 3)
        if isinstance(rows, slice):
            y[rows].view(n * nz, nphi, -1).baddbmm_(sectors, Y, beta=0 if fresh else 1)
        else:
            _put_rows(y, rows, torch.bmm(sectors, Y).view(n, nz, nphi, -1), fresh)


def full_operator(operator, tolerance, most=392):
    """A RotationOperator as the response of full patches applies it: a ReducedOperator that leaves out singular values below
    tolerance x albedo, or a SpectralOperator where that keeps more than ``most`` columns (about where the two cost the same). A
    singular direction of an azimuth frequency between 0 and nphi / 2 is two real columns, cosine and sine."""
    nz, nphi = operator.nz, operator.nphi
    ao, ai = (round(math.sqrt(n // (nz * nphi))) ** 2 for n in operator.shape[1:])
    m_out, m_in = (node_shares(nz, nphi, math.isqrt(a), operator.device) for a in (ao, ai))
    B = operator.spectrum.to(torch.complex128)                               # [3, frequencies, nz ao, nz ai]
    rho = float(((B[:, 0].real.sum(1) * m_in).sum(1) / m_in.sum()).max())
    B = B * m_in.sqrt()                                                      # its columns, in L2 coordinates of the radiance
    scaled = B / m_out.sqrt()[:, None]
    size, V = torch.linalg.eigh((scaled.mH @ scaled).sum(0) / 3)
    keep = size.clamp_min(0).sqrt() > tolerance * rho                        # [frequencies, nz ai]
    double = [m not in (0, nphi / 2) for m in range(len(keep))]
    columns = sum(int(n) * (1 + d) for n, d in zip(keep.sum(1).tolist(), double))
    if not 0 < columns <= most:
        return SpectralOperator(operator)
    encode, decode = [], []
    sector = torch.arange(nphi, dtype=DT, device=B.device)
    for m in range(len(keep)):
        v = V[m][:, keep[m]]
        turn = torch.exp(-2j * math.pi * m * sector / nphi)
        e = ((v.conj() / m_in.sqrt()[:, None]).view(nz, 1, ai, -1) * turn.view(1, nphi, 1, 1)).reshape(nz * nphi * ai, -1)
        d = ((B[:, m] @ v).view(3, nz, 1, ao, v.shape[1]) * turn.conj().view(1, 1, nphi, 1, 1)).reshape(3, nz * nphi * ao, -1)
        encode += [e.real, e.imag][:1 + double[m]]
        decode += [d.real * ((1 + double[m]) / nphi), -d.imag * (2 / nphi)][:1 + double[m]]
    return ReducedOperator(torch.cat(encode, 1), torch.cat(decode, 2))


def pieces(rows, *others, size=128, shortest=8):
    """Index vectors in step, in pieces of at most ``size`` places: a list of (places, rows, *others). Where all of them
    count up by one over at least ``shortest`` places they are slices, so that a state's rows are used where they lie;
    the places left over come as index tensors, on the device of ``rows``."""
    if not len(rows):
        return []
    columns = torch.stack((rows, *others)).cpu()                                # one transfer; the cuts are found on the host
    cut = [0, *(torch.nonzero((torch.diff(columns) != 1).any(0))[:, 0] + 1).tolist(), len(rows)]
    left = torch.ones(len(rows), dtype=torch.bool)
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a >= shortest:
            left[a:b] = False
            first = (columns[:, a] - a).tolist()
            out += [(slice(k, min(k + size, b)), *(slice(f + k, f + min(k + size, b)) for f in first)) for k in range(a, b, size)]
    for k in torch.nonzero(left)[:, 0].split(size):
        if len(k):
            k = k.to(rows.device)
            out.append((k, rows[k], *(v[k] for v in others)))
    return out


def plan(groups, count, device):
    """What the groups [(key, rows, *others)] (index tensors on the host) bring to a state of ``count`` rows, in pieces():
    ([(key, rows, *others, fresh)], the rows of a new state that have to be cleared before). fresh: no earlier piece has any of
    the rows, so what this one brings can be written there in place of added."""
    to = lambda at: at if isinstance(at, slice) else at.to(device, non_blocking=True)
    used, written, jobs = torch.zeros(count, dtype=torch.bool), torch.zeros(count, dtype=torch.bool), []
    for key, *columns in groups:
        for _, rows, *others in pieces(*columns):
            fresh = not bool(used[rows].any())
            used[rows] = True
            if fresh:
                written[rows] = True
            jobs.append((key, to(rows), *map(to, others), fresh))
    return jobs, [to(rows) for _, rows in pieces(torch.nonzero(~written)[:, 0])]


def _clear(y, rows):
    """y[rows] = 0; rows: a slice, or indices."""
    if isinstance(rows, slice):
        y[rows].zero_()
    else:
        y.index_fill_(0, rows, 0)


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


class StateSplit:
    """The flat and the full patches of a carrier (see the module text)."""

    def __init__(self, carrier, flat):
        self.carrier, self.flat = carrier, flat
        self.flat_patches, self.full_patches = torch.nonzero(flat)[:, 0], torch.nonzero(~flat)[:, 0]
        self.row = torch.zeros(carrier.NP, dtype=torch.long, device=carrier.device)     # row within its own kind
        self.row[self.flat_patches] = torch.arange(len(self.flat_patches), device=carrier.device)
        self.row[self.full_patches] = torch.arange(len(self.full_patches), device=carrier.device)
        self.slots = torch.where(flat, self.row, -1 - self.row).to(torch.int32)                         # for kernels: full row k is -1 - k
        self._lattices, self._sorted = {}, WeakTensorKeyDictionary()

    def sizes(self, spatial, angular):
        """(value rows of the flat patches, of the full patches) of a state."""
        return len(self.flat_patches) * spatial ** 2, len(self.full_patches) * self.carrier.NB * spatial ** 2 * angular ** 2

    def lattices(self, spatial, angular):
        """The lattices of the full patches of states with these nodes."""
        if (spatial, angular) not in self._lattices:
            self._lattices[spatial, angular] = _SomePatches(self.carrier, self.full_patches, spatial, angular)
        return self._lattices[spatial, angular]

    def sort(self, patches):
        """((places, rows) of the flat ones among these patches, (places, rows) of the full ones), as index tensors. Kept for a list that is
        asked for again."""
        if patches not in self._sorted:
            at = on_host(patches)
            flat, row = on_host(self.flat)[at], on_host(self.row)[at]
            self._sorted[patches] = tuple((upload(k, torch.long), upload(row[k], torch.long)) for k in map(np.flatnonzero, (flat, ~flat)))
        return self._sorted[patches]


class SplitField:
    """A split state: ``values`` [n, 3] holds the flat patches' nodes, then the rows of the full patches; ``flat``
    [flat patches, s^2, 3] and ``full`` (a PatchField, or None) are views of it. Domain operators work on ``full``
    through rows(), compact() and add() as on a dense state.

    moments: also keep the bin moments [NP * NB * 5, 3] of what is added (flux and first moments of su, sv, az, ap), all
    a Global generator reads of the source state. The hats reproduce linear functions, so these are the moments of the
    functional state the same packets would give."""

    streamed, lattices = False, None

    def __init__(self, split, spatial_nodes, angular_nodes, values=None, *, moments=False, dtype=torch.float32):
        self.split, self.carrier = split, split.carrier
        self.nodes = (int(spatial_nodes), int(angular_nodes))
        a, b = split.sizes(*self.nodes)
        self.values = torch.zeros((a + b, 3), dtype=dtype, device=split.carrier.device) if values is None else values
        if len(self.values) != a + b:
            raise ValueError("the values are not the rows of this split state")
        self.flat = self.values[:a].view(-1, self.nodes[0] ** 2, 3)
        self.full = PatchField(split.carrier, split.full_patches, *self.nodes, values=self.values[a:], lattices=split.lattices(*self.nodes)) if b else None
        self.hidden = None                          # [NP] bool: the patches that without() leaves out
        car = split.carrier
        self.moments = torch.zeros((car.NP * car.NB * 5, 3), dtype=dtype, device=car.device) if moments else None

    @property
    def dtype(self):
        return self.values.dtype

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

    def total(self):
        return self.values.sum(0)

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
            w = (w * flat[:, None]).to(self.dtype)                              # a packet on a full patch adds nothing here
            at = (self.split.row[patch] * flat)[:, None] * self.nodes[0] ** 2 + at
            self.values.index_add_(0, at.reshape(-1), (w[:, :, None] * flux[:, None, :]).reshape(-1, 3))
        if self.full is not None:
            self.full.add(patch, bins, q, flux)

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

    def lit(self):
        """[full patches] bool: the full patches on which the state holds light: what its bin moments tell, where it keeps
        them, else its values."""
        full = self.split.full_patches
        if self.moments is not None:
            on = (self.moments.view(self.carrier.NP, -1) != 0).any(1)[full]
        else:
            on = (self.full.values.view(len(full), -1) != 0).any(1)
        return on if self.hidden is None else on & ~self.hidden[full]

    def marginal(self, patches):
        """[len(patches), s^2, 3]: the flux per spatial node of these patches."""
        (flat, rows), (full, full_rows) = self.split.sort(patches)
        if not len(full):
            return self.flat[rows]
        out = torch.empty((len(patches), self.nodes[0] ** 2, 3), dtype=self.dtype, device=self.values.device)
        out[flat] = self.flat[rows]
        view = self.full.values.view(len(self.split.full_patches), self.carrier.NB, self.nodes[0] ** 2, -1, 3)
        for k, at in zip(full.split(64), full_rows.split(64)):
            out[k] = view[at].sum((1, 3))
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
        return out


class SplitResponse:
    """The surface responses of a carrier on split states (see the module text). It holds no pose."""

    def __init__(self, carrier, operators, spatial, *, tolerance=.02, reduce=.01):
        """operators: {group: compiled K, or its RotationOperator}; the responses are taken as invariant under a turn
        about the normal. spatial: the SpatialWeights of the composition; groups < 0 are domain boundaries, which keep
        the direction (their operators work on it). tolerance, reduce: what may be left out of a diffuse response and of the others
        (see the module text)."""
        car = self.carrier = carrier
        self.spatial, self.tolerance = spatial, float(tolerance)
        used = [g for g in spatial.groups if g >= 0]
        self.albedo, self.operators = {}, {}
        for g in used:
            K = operators[g]
            K = K if isinstance(K, RotationOperator) else RotationOperator(K, car.nz, car.nphi)
            rho = diffuse_albedo(K, self.tolerance)
            if rho is None:
                self.operators[g] = full_operator(K, float(reduce))
            else:                                                               # on a full patch: one direction, the whole flux
                self.albedo[g] = rho.to(car.device)
                sent = node_shares(car.nz, car.nphi, OUTGOING[1], car.device).view(car.nz, 1, -1).expand(-1, car.nphi, -1)
                self.operators[g] = ReducedOperator(torch.ones(K.shape[2], 1, device=car.device),
                                                    self.albedo[g][:, None, None] * sent.reshape(1, -1, 1))
        primary, further = read_rows(car, spatial.blocks)
        directed = ~torch.isin(primary, torch.tensor(list(self.albedo), dtype=torch.long, device=car.device))
        for g, patches in further:
            if g not in self.albedo:
                directed[patches] = True
        self.split = split = StateSplit(car, ~directed)
        # flat patches: spatial weights times albedo, summed over the groups of the patch: one matrix per patch and channel
        si, so = INCIDENT[0] ** 2, OUTGOING[0] ** 2
        self.matrix = torch.zeros((len(split.flat_patches), 3, so, si), dtype=torch.float32, device=car.device)
        self.whole = {}                                                         # full patches: {group: (rows, on the host, W)}
        for g in used:
            patches, W = spatial.groups[g]
            on = split.flat[patches]
            if bool(on.any()):
                self.matrix.index_add_(0, split.row[patches[on]], W[on] * self.albedo[g].float()[None, :, None, None])
            if not bool(on.all()):
                self.whole[g] = split.row[patches[~on]].cpu(), W[~on]
        self.jobs = self._jobs()

    def _jobs(self, lit=None):
        """plan() of the responses on the full patches: ([(group, rows, places in the group's W, fresh)], rows to clear). lit: the
        full patches (bool, on the host) that matter."""
        groups = []
        for g, (rows, _) in self.whole.items():
            k = torch.arange(len(rows)) if lit is None else torch.nonzero(lit[rows])[:, 0]
            groups.append((g, rows[k], k))
        return plan(groups, len(self.split.full_patches), self.carrier.device)

    def incident(self, moments=False):
        return SplitField(self.split, *INCIDENT, moments=moments)

    def outgoing(self):
        return SplitField(self.split, *OUTGOING)

    def respond(self, incident, out=None, sparse=False):
        """out (an outgoing split state) += S incident. sparse: the state may hold no light on many of the full patches (a
        source state: patches in shadow); they are looked up and left out, as those are that without() hides."""
        new, hidden = out is None, incident.hidden
        out = SplitField.unset(self.split, OUTGOING) if new else out
        x = incident.flat if hidden is None else incident.flat * ~hidden[self.split.flat_patches][:, None, None]
        part = torch.einsum("pcoi,pic->poc", self.matrix, x)
        out.flat.copy_(part) if new else out.flat.add_(part)
        if out.full is None:
            return out
        jobs, clear = self._jobs(incident.lit().cpu()) if sparse or hidden is not None else self.jobs
        x, y = self.full_values(incident, INCIDENT), self.full_values(out, OUTGOING)
        for rows in clear if new else ():
            _clear(y, rows)
        for g, rows, places, fresh in jobs:
            self.operators[g].add(self.whole[g][1][places], x[rows], y, rows, new and fresh)
        return out

    def full_values(self, state, nodes):
        """[full patches, NB, s^2, a^2, 3]: the values of a state's full patches."""
        return state.full.values.view(-1, self.carrier.NB, nodes[0] ** 2, nodes[1] ** 2, 3)

    # ------------------------------------------------------------------------------------------------ learned Global state
    @torch.no_grad()
    def global_incident(self, model, geometry, source, chunk=256):
        """The learned incident Global state E (coflo.training.global_training.global_incident) on split states: E is a
        sum of node modes, E = sum_r coef(p, b, r) B_r, so its marginal on a flat patch is the sum of the coefficients
        over the bins times the marginals of the modes, and its direction nodes are only written on the full patches.
        source: a split source state with moments. A model may name patches on which E is taken as zero
        (``zero_patches``, a bool [NP] mask: boundaries its training left unconstrained). A model that keeps its factors between
        the builds (coflo.transport.kept_factors.KeptFactors) gives the state itself."""
        if source.moments is None:
            raise ValueError("the generator reads the bin moments of the source state: incident(moments=True)")
        if hasattr(model, "incident"):
            return model.incident(geometry, source)
        car, split = self.carrier, self.split
        E = SplitField.unset(split, INCIDENT)
        coefficients = _coefficients(model, geometry, source.moments.view(car.NP, car.NB, 5, 3))
        modes = model.modes()                                                                   # [R, s^2 a^2]
        along = modes.view(len(modes), model.s ** 2, model.a ** 2).sum(-1)
        zero = getattr(model, "zero_patches", None)
        for kind, whole in (("flat", split.flat_patches), ("full", split.full_patches)):
            for a in range(0, len(whole), chunk if kind == "full" else 4 * chunk):
                rows = slice(a, a + (chunk if kind == "full" else 4 * chunk))
                patches = whole[rows]
                coef = coefficients(patches)                                                    # [n, NB, 3, R]
                if zero is not None:
                    coef = coef * (~zero[patches]).to(coef.dtype).view(-1, 1, 1, 1)
                if kind == "flat":
                    E.flat[rows] = torch.einsum("pcr,rn->pnc", coef.sum(1), along).to(E.dtype)
                else:
                    E.full.values.view(-1, car.NB, model.per, 3)[rows] = torch.einsum("pbcr,rn->pbnc", coef, modes).to(E.dtype)
        return E

    def readout(self, unread=None):
        return SplitReadout(self, unread)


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


class SplitReadout(MaterialReadout):
    """The read response (coflo.transport.material_readout) on split states. A row (patch, group) of a diffuse group
    holds the radiance per spatial node alone, whatever the state of its patch; a row of any other group its direction
    nodes. The joins of the assembled readout between direction bins act on every patch by itself, so they are put into
    the operators of the read once; an assembly of a read state then joins patches only.

    unread: [NP] bool, whole surfaces that the reader never reads (the chain surfaces of a first-hit reader, where it
    continues the path, coflo.transport.compose). They have no rows."""

    def __init__(self, response, unread=None):
        super().__init__(response.carrier, response.spatial)
        self.response = response
        self.unread = unread if unread is not None and bool(unread.any()) else None
        car, dev = self.carrier, self.carrier.device
        n = len(self._keys)
        self.row_patch = torch.cat((torch.arange(car.NP, device=dev), self._keys % car.NP if n else self._keys))
        row_group = torch.cat((self.primary, torch.div(self._keys, car.NP, rounding_mode="floor")))
        diffuse = torch.tensor(sorted(response.albedo), dtype=torch.long, device=dev)
        flat = torch.isin(row_group, diffuse)
        held = torch.ones_like(flat) if self.unread is None else ~self.unread[self.row_patch]
        flat, full = flat & held, ~flat & held
        self.slot = torch.where(flat, torch.cumsum(flat, 0) - 1, -torch.cumsum(full, 0))         # full row k: -1 - k
        self.slot[~held] = NOBODY
        self.flat_rows, self.full_rows = torch.nonzero(flat)[:, 0], torch.nonzero(full)[:, 0]
        self.flat_patch, self.responds = self.row_patch[self.flat_rows], self.primary >= 0       # (patches whose own row is a surface response)
        self.own_flat, self.own_full = int((self.flat_rows < car.NP).sum()), int((self.full_rows < car.NP).sum())
        self.S, self.A = OUTGOING
        self.per = car.NB * self.S ** 2 * self.A ** 2
        self.lattice = HatLattice(self.S, self.A)
        self.plain = plain_weights(INCIDENT[0], self.S, dev)
        self.scale = torch.zeros((len(self.flat_rows), 3), dtype=torch.float32, device=dev)      # albedo of the flat rows
        for g, rho in response.albedo.items():
            self.scale[row_group[self.flat_rows] == g] = rho.float()
        # the read of the full rows: (group, rows here, rows of the incident state, fresh), and the rows no response writes
        group, source = row_group[self.full_rows].cpu(), response.split.row[self.row_patch[self.full_rows]].cpu()
        self.operators, groups = {}, []
        for g in torch.unique(group[group >= 0]).tolist():
            self.operators[g], target = _joined(response.operators[g], car.nz, car.nphi), torch.nonzero(group == g)[:, 0]
            groups.append((g, target, source[target]))
        self.jobs = plan(groups, len(self.full_rows), dev)
        # the blocks of the assembly: (first slot, patches) of the flat and of the full rows; which nodes are joined holds no pose
        flat_blocks, self.full_blocks = [(0, self.flat_patch[:self.own_flat])], [(0, self.row_patch[self.full_rows[:self.own_full]])]
        a, b = self.own_flat, self.own_full
        for g, patches in self.extra:
            patches = patches if self.unread is None else patches[~self.unread[patches]]
            if g in response.albedo:
                flat_blocks.append((a, patches))
                a += len(patches)
            else:
                self.full_blocks.append((b, patches))
                b += len(patches)
        own = self.full_blocks[0][1]
        self.own = _SomePatches(car, own, self.S, self.A)
        self.domain = torch.nonzero(self.primary[own] < 0)[:, 0]                                 # rows a domain operator writes
        self.flat_joins = FlatJoins(car, [b for b in flat_blocks if len(b[1])], self.S, self.S)
        self.present = [_present(car, patches) for _, patches in self.full_blocks]

    def respond(self, incident, operators=None):
        out = self.field(torch.empty((len(self.flat_rows) * self.S ** 2 + len(self.full_rows) * self.per, 3), dtype=torch.float32,
                                     device=self.carrier.device))
        x = incident.marginal(self.flat_patch)
        out.flat[:] = torch.einsum("oi,pic->poc", self.plain, x) * self.scale[:, None, :]
        if len(self.full_rows):
            W, x = self.plain.expand(1, 3, -1, -1), self.response.full_values(incident, INCIDENT)
            y = out.full.view(-1, self.carrier.NB, self.S ** 2, self.A ** 2, 3)
            jobs, clear = self.jobs
            for rows in clear:
                _clear(y, rows)
            for g, target, source, fresh in jobs:
                self.operators[g].add(W, x[source], y, target, fresh)
        return out

    def field(self, values):
        return SplitReadField(self, values)

    def nbytes(self):
        return (len(self.flat_rows) * self.S ** 2 + len(self.full_rows) * self.per) * 3 * 4


def _joined(operator, nz, nphi):
    """The operator followed by the readout's joins between direction bins (coflo.transport.readout.join_directions)."""
    reduced = isinstance(operator, ReducedOperator)
    K = operator.decode if reduced else operator.operator.dense()               # [3, n_out, R or n_in]
    a = round(math.sqrt(K.shape[1] // (nz * nphi)))
    v = K.permute(2, 1, 0).reshape(K.shape[2], nz, nphi, 1, a, a, 3).contiguous()
    for n in range(0, len(v), 256):
        join_directions(v[n:n + 256])
    K = v.view(K.shape[2], K.shape[1], 3).permute(2, 1, 0).contiguous()
    return ReducedOperator(operator.encode, K) if reduced else SpectralOperator(RotationOperator(K, nz, nphi))


class SplitReadField:
    """A read state on split rows (SplitReadout), with the interface of MaterialField. ``values`` [n, 3]: the flat rows
    (s^2 nodes), then the full rows (NB x s^2 x a^2 nodes); ``base``: the full rows of the patches' own groups as a
    PatchField, where domain operators write."""

    reads_material = True
    streamed = False

    def __init__(self, readout, values):
        self.readout, self.carrier, self.values = readout, readout.carrier, values
        a = len(readout.flat_rows) * readout.S ** 2
        self.flat, self.full = values[:a].view(-1, readout.S ** 2, 3), values[a:]
        own = readout.full_blocks[0][1]
        self.base = PatchField(self.carrier, own, readout.S, readout.A, values=self.full[:len(own) * readout.per], lattices=readout.own) if len(own) else None
        self._nodes = None

    def blocks(self, device=None, copy=False):
        return [self.values if device is None else self.values.detach().to(device, copy=copy)]

    def nbytes(self):
        return self.values.numel() * self.values.element_size()

    def rows(self, patches):
        """As FunctionalField.rows for the patches' own rows with direction (what a domain operator writes)."""
        return self.base.rows(patches)

    def expose(self, exposure):
        """As MaterialField.expose."""
        r = self.readout
        self._nodes = None
        if len(self.flat):
            exposure.normalise(self.flat[:, None, :, None, :], r.s_in, r.S, patches=r.flat_patch)
        if len(self.full):
            v = self.full.view(-1, self.carrier.NB, r.S ** 2, r.A ** 2, 3)
            exposure.normalise(v[:r.own_full], r.s_in, r.S, patches=r.full_blocks[0][1], keep=r.responds)
            for first, patches in r.full_blocks[1:]:
                exposure.normalise(v[first:first + len(patches)], r.s_in, r.S, patches=patches)
        return self

    def assemble(self, reconstruct=False, poles=False):
        """As MaterialField.assemble."""
        r, car = self.readout, self.carrier
        self._nodes = None
        r.flat_joins.apply(self.flat.view(-1, 3), poles, reconstruct)
        if len(r.domain):                                       # not made by a joined operator
            v = self.full.view(-1, car.nz, car.nphi, r.S ** 2, r.A, r.A, 3)
            first = run_of(r.domain)
            if first is not None:
                last = first + len(r.domain)
                for c0 in range(first, last, 256):
                    join_directions(v[c0:min(c0 + 256, last)])
            else:
                for k in r.domain.split(256):
                    part = v[k]
                    join_directions(part)
                    v[k] = part
        for (first, patches), present in zip(r.full_blocks, r.present):
            if len(patches):
                assemble_values(self.full[first * r.per:(first + len(patches)) * r.per], car, (r.S, r.S, r.A, r.A), patches=patches,
                                reconstruct=reconstruct, poles=poles, directions=False, present=present)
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
        out = torch.empty((len(patch), 3), dtype=self.values.dtype, device=patch.device)
        if len(self.flat):
            at, w = hat_stencil(q[:, :2].to(torch.float32), r.S)
            table = self._node_radiance()
            at = slot.clamp_min(0)[:, None] * r.S ** 2 + at
            out[:] = torch.bmm(w[:, None, :], table[at])[:, 0]
        k = torch.nonzero(~flat)[:, 0]
        if len(k):
            out[k] = self._lumped(-1 - slot[k], patch[k], bins[k], q[k])
        scale = torch.where((group >= 0)[:, None], scale, torch.ones_like(scale))
        return out * scale.to(out.dtype)

    def _lumped(self, row, patch, bins, q):
        """The lumped evaluator of FunctionalField.radiance with the moments of a full row."""
        car, lattice = self.carrier, self.readout.lattice
        node, weight = lattice.stencil(q)
        values = self.full[((row * car.NB + bins) * lattice.per)[:, None] + node]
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
