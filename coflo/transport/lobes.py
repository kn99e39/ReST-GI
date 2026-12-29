"""The directions that a response tells apart: what a state has to hold at a node for it, and what it sends.

At every spatial node an incident state has a value for each of the direction nodes (64 bins x 49). The response there, a product
with an operator K [outgoing x incident direction nodes], does not use them all. Its largest singular directions in the L2 norm of
radiance are what it tells apart: one for a diffuse response, some tens to some hundreds for a glossy lobe, nearly all for a mirror.
So a state holds, for a patch with such a response, the numbers E^T x at each spatial node, E the operator's incident directions,
in place of x itself (coflo.transport.split_states). Every step between two states then works on these few numbers:

  light that arrives    is brought to them where it lands (``encode``), or straight from a few modes (``from_modes``)
  the response          weights the spatial nodes by the material (``Weigh``) and is done: the numbers stay what they are
  what it sends         is computed when somebody reads the state by direction, and only then

Two forms of an operator, and a third for light that no surface response touches:

  Columns   K = D E^T, with the singular values below ``tolerance`` x albedo left out. K commutes with a turn about the normal by whole
            azimuth sectors, so a column belongs to one azimuth frequency and what it sends into one sector says what it sends into
            all of them. A diffuse response is one column (``uniform``): the flux. The incident side has the same form: a column is a wave of its
            frequency over the sectors (``waves``), so light that is given sector after sector comes to the numbers by a product over the sectors
            and one small product for every frequency (``sector_waves``, ``from_waves``; the coefficients of modes likewise, ``from_modes``)
  Mirror    an operator that tells nearly all directions apart, because its lobe is narrower than a direction bin. A state holds the
            direction nodes themselves. An outgoing direction gets its light from a few tens of incident nodes around the mirror
            direction and, below that, from a smooth rest of a few columns with the same tolerance
  Nodes     light that keeps its direction on its way through an object and leaves at another place: direction nodes, on lattices of their own

The numbers of an incident state (``numbers`` of them) and those of an outgoing one (``leaving``) are the same for the response of a surface, which only weights
them. A medium leads from the ones to others (coflo.transport.medium_factor), and there may be more of the one kind than of the other.

There are two ways to read what an operator sends:

  ``table``     all outgoing direction nodes at once, for a camera, which asks for many directions of a point
  ``near``      one direction at a time: the lists of the numbers that a cell of directions takes light from, tens to hundreds of them. The entries
                of a link relation ask for some percent of the directions of the outgoing lattice (coflo.transport.coupling_kernel), and so does a camera
                that looks at a large scene with few samples (coflo.transport.split_states). ``Senders`` holds the lists of several operators for a
                kernel (lobes.cuh); ``arranged`` puts the numbers of a state in the order in which it goes through them

What is left out below the tolerance is the sampling error of the compiled operator: against an independent half of the samples,
the glossy floor of the Playground's near room has an error of 0.94 % with 52 directions and of 1.60 % with all of them, its rough
metal 0.705 % with 327 and 0.701 % with all (WL148).

The kernels are CUDA C++ (lobes.cu, coflo.physical.cuda_kernel). Nothing here holds a pose."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..physical.cuda_kernel import Program
from .operator import RotationOperator
from .readout import join_directions

DT = torch.float64
_SOURCE = Path(__file__).with_suffix(".cu")


def node_shares(nz, nphi, nodes, device="cuda"):
    """[nz * nodes^2] (float64): projected solid angle of the direction nodes of one azimuth sector, as a share of the
    hemisphere's (all sectors together sum to one); the pattern m of a diffuse response."""
    axis = torch.full((nodes,), 1 / (nodes - 1), dtype=DT, device=device)
    axis[0] *= .5
    axis[-1] *= .5
    ring = torch.arange(nz, dtype=DT, device=device)
    share = (((ring + 1) / nz) ** 2 - (ring / nz) ** 2) / nphi
    return (share[:, None] * (axis[:, None] * axis[None, :]).reshape(-1)[None]).reshape(-1)


def program(nphi):
    return Program(_SOURCE, NPHI=int(nphi))


_WAVES = {}


def sector_waves(nphi, device="cuda"):
    """[2 (nphi / 2 + 1), nphi] (float32): cosine and sine of every azimuth frequency at the sectors: what brings values of the sectors to their waves in azimuth,
    row 2 m the cosine of the frequency m and row 2 m + 1 its sine."""
    if (nphi, str(device)) not in _WAVES:
        angle = 2 * math.pi * torch.arange(nphi // 2 + 1, dtype=DT, device=device)[:, None] * torch.arange(nphi, dtype=DT, device=device) / nphi
        _WAVES[nphi, str(device)] = torch.stack((torch.cos(angle), torch.sin(angle)), 1).view(-1, nphi).float().contiguous()
    return _WAVES[nphi, str(device)]


def _colour_blocks(table):
    """[3 K, nodes of a bin x S^2 x 3]: the table of _from_modes [K, S^2, nodes of a bin] once for every colour, with the colours innermost as a state holds them."""
    K, nodes, inner = table.shape
    blocks = torch.zeros((3, K, inner, nodes, 3), dtype=torch.float32, device=table.device)
    for c in range(3):
        blocks[c, ..., c] = table.float().mT
    return blocks.view(3 * K, -1)


def _from_modes(op, coefficients, table, out=None, add=False):
    """The direction nodes of the state sum_r coefficients[p, b, c, r] B_r: coefficients [patches, NB, 3, K], table [K, S^2, nodes of a bin] -> [patches, NB x these, S^2, 3],
    written into ``out`` where that is given (add: added to what it holds).

    One product [patches NB, 3 K] x [3 K, nodes of a bin x S^2 x 3] writes the state as it lies. Two thirds of the right factor are zeros, the colours that a coefficient
    does not belong to; the state of the Dining Room's mirrors is 1.3 GB, and writing it once costs less than a product a third of the size whose result is then
    turned and copied (13.7 ms -> 2.3 ms a frame for 688 patches, and 2.5 GB less in use meanwhile; WL150B)."""
    (n, NB, _, K), (_, nodes, inner) = coefficients.shape, table.shape
    kept = getattr(op, "_blocks", None)
    if kept is None or kept[0] is not table:
        kept = op._blocks = table, _colour_blocks(table)
    left = coefficients.float().reshape(n * NB, 3 * K)
    if out is not None and out.dtype == torch.float32 and out.is_contiguous():
        out.view(n * NB, -1).addmm_(left, kept[1]) if add else torch.mm(left, kept[1], out=out.view(n * NB, -1))
        return out
    state = (left @ kept[1]).view(n, NB * inner, nodes, 3)
    return state if out is None else out.add_(state) if add else out.copy_(state)


LIT_SHARE = .3                              # the share of lit direction nodes up to which a product over these alone takes less time than the dense one (see LitShare)
LIT_READS = 2                               # how often the dense products have to read a buffer of landed light for a look at its lit nodes to pay (see LitShare)
LIT_PRODUCTS = 1 << 35                      # what one launch of the product over the lit nodes multiplies at most (see lit_step)


def lit_nodes(run, light, wanted=None):
    """Which direction nodes of light that has landed by direction hold anything: light [rows, direction nodes, ..] (float32, one piece of memory) -> (place, order), both
    [rows, nodes] int32 on the device: place counts the lit nodes of a row up to each node, order lists them. wanted: a function of place that says whether the
    list is of use (LitShare); order is None where it says no. Nothing is read from the device here. For Columns.add_lit.

    Light lands in a buffer of all direction nodes of every receiving patch, and a patch sees the sources, or a caustic, in few of them (Dining Room: 3 to 4 % of the
    nodes hold anything, of one patch at most 1,955 of 3,136; WL150B). One pass over the buffer finds them; the products that follow go over these alone."""
    rows, nodes = light.shape[:2]
    values = light[0, 0].numel()
    flags = torch.zeros(rows * nodes, dtype=torch.int32, device=light.device)
    run.lit(rows * nodes * (-(-values // 16)), light, values, flags)
    place = torch.cumsum(flags.view(rows, nodes), 1, dtype=torch.int32).contiguous()
    if wanted is not None and not wanted(place):
        return place, None
    order = torch.empty(rows * nodes, dtype=torch.int32, device=light.device)
    run.line_up(rows * nodes, flags, place, nodes, order)
    return place, order


def lit_step(numbers, values, nodes):
    """How many patches one launch of the product over the lit nodes (Columns.add_lit) takes at most. A lane of it fills up the numbers to whole tiles of 32 (lobes.cu,
    TILE), so where every node is lit a launch multiplies patches x tiles x 32 x values x nodes: LIT_PRODUCTS of them take some 20 ms on an RTX 5080 (1.7 G products a
    ms with one tile, 2.6 with ten; WL150B). A kernel that holds the device for longer makes the display wait."""
    return max(1, LIT_PRODUCTS // (-(-numbers // 32) * 32 * values * nodes))


class LitShare:
    """The share of the direction nodes of a landing buffer that held light, for the choice between the two ways to bring it to the numbers of Columns.

    The product over the lit nodes alone (Columns.add_lit) takes a quarter of the dense product's time where 8 % of the nodes are lit, and three to four times as long
    where all are (512 patches, 0.88 GB of light: 4.4 against 1.1 ms with up to 32 numbers, 29 against 9.4 ms with 300; even at 35 % of the nodes with up to 32
    numbers and at 45 % with 300, hence LIT_SHARE). The count that decides is on the device, and one who reads it waits for all the work that was sent before. So a
    buffer is taken by what the last look at light of the same kind found (the one before of the same Landing: the light of a source or of the chains on the same
    patches, a frame earlier), which the device has told since; only the first look waits. Both ways give the same numbers but for rounding, so a choice that is
    a frame late costs time and nothing else.

    A look reads the whole buffer once (1.1 ms for those 512 patches, with the list or without), which is what a dense product with up to 32 numbers takes on all
    of them. So a buffer is looked at where the dense products would read it LIT_READS times or more (patches x numbers in tiles of 32, over the patches of the
    buffer), and taken by dense products without a look otherwise, as before there was another way. Where a look says dense, the take costs that look more than it did."""

    def __init__(self):
        self.last, self.waited = None, 0            # the share that the look before found; how often a look waited for the device
        self._told, self._there, self._nodes = None, None, 1

    def __call__(self, place):
        """place: of lit_nodes, for the light at hand. Returns the share to go by."""
        count, nodes = place[:, -1].sum(dtype=torch.int64).view(1), max(place.numel(), 1)
        if self._there is not None:
            self._there.synchronize()                                           # (until the device has come to that count, not to what was sent after it)
            self.last = int(self._told[0]) / self._nodes
        if self.last is None:
            self.last, self.waited = int(count) / nodes, self.waited + 1
            return self.last
        if self._told is None:
            self._told = torch.empty(1, dtype=torch.int64).pin_memory()
        self._told.copy_(count, non_blocking=True)
        self._there, self._nodes = torch.cuda.Event(), nodes
        self._there.record()
        return self.last


def _arrange(run, weigh, numbers, out, start=0):
    """numbers [jobs, many, S^2, 3] at the places of ``weigh``, onto the numbers of out (see arranged) from ``start`` on."""
    run.arrange(weigh.jobs * weigh.rows * numbers.shape[1], weigh.matrix.contiguous(), weigh.rows, weigh.matrix.shape[-1], numbers.contiguous(), numbers.shape[1], start, out.shape[2], out)


def _sends(sent, radiance, corner):
    """[cells, columns, colours, 4]: the radiance that a unit of every column gives at the four nodes around a cell of directions of the sector at azimuth 0, for a unit of area."""
    return (sent * radiance[:, None])[:, corner].permute(1, 3, 0, 2).float().contiguous()


class Senders:
    """The lists (``near``) of several operators behind each other, as a kernel reads them (lobes.cuh)."""

    def __init__(self, ops, program, device="cuda"):
        lists, about = np.zeros(5, np.int64), []
        for m in (op.near for op in ops):
            about.append([*lists, m["colours"], m["nodes"], m["columns"], m["inner"]])
            lists += len(m["first"]), len(m["of"]), len(m["share"]) * m["colours"], m["sends"].numel() // 4, m["columns"]
        index, joined = lambda v: torch.as_tensor(v, dtype=torch.int32, device=device), lambda key: torch.cat([op.near[key].reshape(-1) for op in ops])
        nphi, outgoing = ops[0].nphi, {op.outgoing for op in ops}
        if len(outgoing) > 1:
            raise ValueError("the operators have outgoing lattices of several sizes")
        turn = 2 * math.pi * torch.arange(nphi, dtype=DT, device=device) / nphi
        waves = torch.stack((joined("frequency"), joined("partner")), 1).int().contiguous()
        self.data = program.struct("Senders", lobes=index(np.array(about).reshape(-1)), first=joined("first"), of=joined("of"), share=joined("share"), sends=joined("sends"), waves=waves,
                                   circle=torch.stack((torch.cos(turn), torch.sin(turn)), 1).float().contiguous(), sectors=nphi, A=outgoing.pop())
        self.length = [float(op.near["length"]) for op in ops]                                        # numbers that a direction takes light from, in the mean


class Weigh:
    """target[to[k], i, r] = sum_c matrix[k, r, c] source[of[k], i, c] for every number i of a node: a matrix on the spatial nodes (or cells) of a
    patch, the same for all its numbers. matrix [jobs, rows, cols], or [jobs, 3, rows, cols] with one a colour; of, to: rows of the two states, a slice or
    indices (None: all). Source [.., numbers, cols, 3], target [.., numbers, rows, 3].

    With the colours innermost this is one product a patch, [numbers, cols x 3] x [cols x 3, rows x 3]: the state stays where it lies."""

    def __init__(self, matrix, of=None, to=None, covers=False):
        """covers: some of the matrices will be others for a while (``cover``); the given ones are kept."""
        self.jobs, self.rows = len(matrix), matrix.shape[-2]
        self.matrix, self.of, self.to = matrix.float(), of, to
        self._own, self._other = (self.matrix.contiguous(), np.zeros(0, np.int64)) if covers else (None, None)
        if covers:
            self.matrix = self._own.clone()
        self.product = self._product(self.matrix)

    @staticmethod
    def _product(matrix):
        """[jobs, cols x 3, rows x 3]: the matrices on nodes with the colours innermost."""
        jobs, rows, cols = len(matrix), matrix.shape[-2], matrix.shape[-1]
        product = torch.zeros((jobs, cols, 3, rows, 3), dtype=torch.float32, device=matrix.device)
        for c in range(3):
            product[:, :, c, :, c] = (matrix if matrix.dim() == 3 else matrix[:, c]).mT
        return product.view(jobs, cols * 3, rows * 3)

    def some(self, places, of=None, to=None):
        """The jobs at these places (a slice or indices), with other rows of the states. Those at a slice are the same memory: what ``cover`` writes there is theirs too."""
        out = object.__new__(Weigh)
        out.matrix, out.product, out.of, out.to, out.rows = self.matrix[places], self.product[places], of, to, self.rows
        out.jobs, out._own, out._other = len(out.product), None, None
        return out

    def ending(self, last):
        """[jobs, cols x 3, last x 3]: the product (see the class) of the last so many rows of the matrices alone, a part of the whole one."""
        return self.product[:, :, (self.rows - last) * 3:]

    def others(self, rows, new):
        """Which jobs need another matrix, [.., 2] int32 on the host, for ``cover``: rows [jobs]: the row of a table that holds a job's matrix, -1 for its own one; new [jobs] bool: whether that is another
        one than at the last call. For matrices that hold the covered part of a patch (coflo.transport.exposure): after an edit they are written for the patches whose covered part is another one, and the
        rest stays. Of a Weigh that was made with ``covers``."""
        named = np.flatnonzero(rows >= 0)
        jobs, back = named[new[named]], np.setdiff1d(self._other, named)
        self._other = named
        return np.stack((np.concatenate((jobs, back)), np.concatenate((rows[jobs], np.full(len(back), -1)))), 1).astype(np.int32)

    def cover(self, run, some, table):
        """Writes these matrices: some: the list of ``others`` on the device (or None: it is empty), table [.., rows, at least cols] (None: no job has another matrix). run: the kernels (program)."""
        if some is not None and len(some):
            run.covered(len(some) * self.rows * self.matrix.shape[-1], some, self._own, table, self.rows, self.matrix.shape[-1], 0 if table is None else table.shape[-1], self.matrix, self.product)

    def __call__(self, source, target, add=False, scale=None, onto=None):
        """scale: None, or [jobs, rows, 3]: what every node of the target, in every colour, is taken by. onto: a state like the target, to which it is added in place of the target's own (which is overwritten)."""
        if onto is not None and not (self.to is None or isinstance(self.to, slice)):
            target.index_copy_(0, self.to, onto[self.to])
            return self(source, target, True, scale)
        x = source if self.of is None else source[self.of]
        x, product = x.view(self.jobs, x.shape[1], -1), self.product if scale is None else self.product * scale.reshape(self.jobs, 1, -1)
        if self.to is None or isinstance(self.to, slice):
            y = (target if self.to is None else target[self.to]).view(self.jobs, x.shape[1], -1)
            if onto is not None:
                torch.baddbmm((onto if self.to is None else onto[self.to]).view(y.shape), x, product, out=y)
            else:
                y.baddbmm_(x, product) if add else torch.bmm(x, product, out=y)
        else:
            step = max(1, (1 << 26) // (x.shape[1] * self.rows * 3))            # products of 256 MB at a time (that of the Dining Room's mirrors is 0.9 GB as a whole)
            for k in range(0, self.jobs, step):
                y = torch.bmm(x[k:k + step], product[k:k + step]).view(-1, x.shape[1], self.rows, 3)
                target.index_add_(0, self.to[k:k + step], y) if add else target.index_copy_(0, self.to[k:k + step], y)
        return target


def _even(sends, z):
    """[3, numbers] (float32): the numbers z [numbers] of light that arrives evenly from all directions, as much of it as makes an operator that sends ``sends`` for a unit of each send a unit of flux in every colour."""
    return (z / (sends * z).sum(1, keepdim=True)).float()


def _spectrum(operator, tolerance):
    """(B [colours, frequencies, outgoing, incident nodes] (complex128): a RotationOperator per azimuth frequency in L2 coordinates of the radiance, one colour
    where a tenth of the tolerance does not tell the three apart; the measures m of the outgoing and of the incident nodes; its albedo)."""
    nz, nphi = operator.nz, operator.nphi
    m_out, m_in = (node_shares(nz, nphi, round(math.sqrt(n // (nz * nphi))), operator.device) for n in operator.shape[1:])
    B = operator.spectrum.to(torch.complex128)
    rho = float(((B[:, 0].real.sum(1) * m_in).sum(1) / m_in.sum()).max())
    B = B * m_in.sqrt() / m_out.sqrt()[:, None]
    apart = B - B.mean(0)
    if float(torch.linalg.eigvalsh(apart.mH @ apart).max().clamp_min(0).sqrt()) <= .1 * tolerance * rho:                      # (the largest singular value)
        B = B.mean(0, keepdim=True)
    return B, m_out, m_in, rho


STEPS = .02, .04, .08, .16, .32         # of the albedo: tolerances of the shorter forms of a response by its singular directions (``shorter``)
HATS = 1, 2, 3, 4                       # .. and nodes along an axis of a direction bin of those that hold the light bin by bin


def shorter(operator, tolerances=STEPS, hats=HATS):
    """The operator with fewer directions, [(Columns, strayed)], the fewest first. The first one holds the flux alone, and sends it on evenly with the albedo of the operator. The others are of two kinds:

      by singular directions    how much light comes, and beside it the largest directions of what the operator does besides, down to a tolerance: they serve a broad lobe, a metal above all. What even light is
                                answered with is kept
      bin by bin                how much light comes from every direction bin, or its values at the nodes of a lattice of hats in every bin: a narrow lobe on a diffuse base, a glazed thing, whose singular values fall
                                slowly, needs a tenth of the numbers in this form. The operator answers as to light that lies in a bin as these say. Its flux is kept, for every direction it comes from

    strayed: of the light that such a form sends for light that arrives evenly from all directions, the share that leaves in another direction bin than with the operator itself, direction by direction, mean over the
    colours. A form that strays no less than one of fewer numbers is left out."""
    nz, nphi = operator.nz, operator.nphi
    m_out, m_in = (node_shares(nz, nphi, round(math.sqrt(n // (nz * nphi))), operator.device) for n in operator.shape[1:])
    K = operator.spectrum.to(torch.complex128)                                  # [3, frequencies, nz ao, nz ai]
    rho = (K[:, 0].real.sum(1) * m_in).sum(1) / m_in.sum()
    rest = K.clone()
    rest[:, 0] -= nphi * rho[:, None, None] * m_out[None, :, None]
    L2 = lambda x: x * m_in.sqrt() / m_out.sqrt()[:, None]
    B, R, top = L2(K), L2(rest), float(rho.max())

    def strayed(held, basis):
        """basis [frequencies, incident nodes, directions]: orthonormal in L2 coordinates; what is left of ``held`` without them, by outgoing bin."""
        gone = (held - held @ basis @ basis.mH) * m_out.sqrt()[:, None] / m_in.sqrt()
        by_bin = torch.fft.irfft(gone, n=nphi, dim=1).view(3, nphi, nz, -1, gone.shape[-1]).sum(3)
        return float((.5 * (by_bin.abs().sum((1, 2)) * m_in).sum(1) / (rho * m_in.sum()).clamp_min(1e-12)).mean())
    size, V = torch.linalg.eigh((R.mH @ R).sum(0) / 3)
    size, incident = size.clamp_min(0).sqrt(), round(math.sqrt(len(m_in) // nz))
    flux = Columns.uniform(nz, nphi, round(math.sqrt(len(m_out) // nz)), incident, operator.device)
    flux._sent = flux._sent * rho[:, None, None]
    forms = [(flux, strayed(R, torch.zeros_like(V[..., :1])))]
    for t in tolerances:
        keep = size > t * top
        bases = [V[m][:, keep[m]] for m in range(len(V))]
        bases[0] = torch.linalg.qr(torch.cat((m_in.sqrt()[:, None].to(V.dtype), bases[0]), 1)).Q
        op = object.__new__(Columns)
        op._set(nz, nphi, *_in_waves(B, m_out, m_in, nz, nphi, bases), m_out)
        wide = torch.zeros((len(V), len(m_in), max(v.shape[1] for v in bases)), dtype=V.dtype, device=V.device)
        for m, v in enumerate(bases):
            wide[m, :, :v.shape[1]] = v
        forms.append((op, strayed(B, wide)))
    axis = torch.linspace(0, 1, incident, dtype=DT, device=operator.device)
    for a in hats:
        h = torch.ones_like(axis)[:, None] if a == 1 else (1 - (axis[:, None] * (a - 1) - torch.arange(a, dtype=DT, device=axis.device)).abs()).clamp_min(0)
        h = (h[:, None, :, None] * h[None, :, None, :]).reshape(len(axis) ** 2, a * a)
        rings = [torch.linalg.qr(m[:, None].sqrt() * h).Q for m in m_in.view(nz, -1)]
        basis = torch.block_diag(*rings).to(K.dtype).expand(len(V), -1, -1)     # (the same in every sector: for all frequencies)
        op = object.__new__(Columns)
        op._set(nz, nphi, *_in_waves(B, m_out, m_in, nz, nphi, basis), m_out)
        op.shares = "bin by bin", a, len(m_in), len(m_out)
        forms.append((op, strayed(B, basis)))
    out = []
    for op, wrong in sorted(forms, key=lambda f: (f[0].numbers, f[1])):
        if not out or wrong < out[-1][1]:
            out.append((op, wrong))
    return out


def _columns(B, m_out, m_in, nz, nphi, least):
    """The singular directions of B (_spectrum) with values above ``least``: (E [incident nodes, R], what they send into the sector at azimuth 0
    [colours, nz A^2, R], the frequency of every column, its partner). One basis for all colours."""
    size, V = torch.linalg.eigh((B.mH @ B).sum(0) / len(B))
    keep = size.clamp_min(0).sqrt() > least                                     # [frequencies, nz ai]
    return _in_waves(B, m_out, m_in, nz, nphi, [V[m][:, keep[m]] for m in range(len(keep))])


def _in_waves(B, m_out, m_in, nz, nphi, bases):
    """As _columns, for these incident directions: of every frequency an orthonormal basis [incident nodes of a sector, its directions] in L2 coordinates. A direction of a frequency between 0 and nphi / 2 is two
    real columns that follow each other, cosine (partner 1) and sine (partner -1); else it is one (partner 0)."""
    sector, encode, sent, frequency, partner = torch.arange(nphi, dtype=DT, device=B.device), [], [], [], []
    for m, v in enumerate(bases):
        pair = 0 < 2 * m < nphi
        turn = torch.exp(-2j * math.pi * m * sector / nphi)
        e = ((v.conj() / m_in.sqrt()[:, None]).view(nz, 1, len(m_in) // nz, v.shape[1]) * turn.view(1, nphi, 1, 1)).reshape(nphi * len(m_in), v.shape[1])
        d = (B[:, m] @ v) * m_out.sqrt()[:, None] * ((1 + pair) / nphi)
        encode.append(torch.stack((e.real, e.imag), -1).flatten(1) if pair else e.real)
        sent.append(torch.stack((d.real, -d.imag), -1).flatten(2) if pair else d.real)
        frequency += [m] * encode[-1].shape[1]
        partner += [1, -1] * v.shape[1] if pair else [0] * v.shape[1]
    return torch.cat(encode, 1), torch.cat(sent, 2), frequency, partner


class Columns:
    """K = D E^T by the largest singular directions of the operator (see the module text). ``numbers``: how many there are. shares: None, or what operators have in common that hold the same numbers of the light
    that arrives, whatever they answer with (the same E, the same waves): a state keeps those of all of them together (coflo.transport.split_states.Part)."""

    shares = None

    def __init__(self, operator, tolerance):
        """operator: a RotationOperator; tolerance: of the albedo."""
        B, m_out, m_in, rho = _spectrum(operator, tolerance)
        self._set(operator.nz, operator.nphi, *_columns(B, m_out, m_in, operator.nz, operator.nphi, tolerance * rho), m_out)

    def _set(self, nz, nphi, encode, sent, frequency, partner, m_out):
        self.nz, self.nphi, self.run, self.E = nz, nphi, program(nphi), encode.float().contiguous()
        self._sent, self.frequency, self.partner, self.m_out, self._ready, self._near = sent, frequency, partner, m_out, {}, None         # _sent [colours, nz A^2, R]
        self._waves, self._modal, self._lit, self._where = None, None, None, None

    @classmethod
    def uniform(cls, nz, nphi, outgoing, incident, device="cuda"):
        """The diffuse response of albedo one on lattices with these many direction nodes along an axis: one number, the flux."""
        out, m = object.__new__(cls), node_shares(nz, nphi, outgoing, device)
        out._set(nz, nphi, torch.ones((nz * nphi * incident ** 2, 1), device=device), m.view(1, -1, 1), [0], [0], m)
        return out

    @property
    def numbers(self):
        return self.E.shape[1]

    @property
    def leaving(self):
        return self._sent.shape[2]

    @property
    def outgoing(self):
        return round(math.sqrt(self._sent.shape[1] // self.nz))

    def encode(self, x):
        """[patches, direction nodes, rows, 3] -> [patches, numbers, rows, 3]."""
        n, N, rows, _ = x.shape
        return torch.bmm(self.E.T.expand(n, -1, -1), x.reshape(n, N, rows * 3)).view(n, -1, rows, 3)

    def add(self, x, z):
        """z [patches, numbers, rows, 3] (one piece of memory) += encode(x)."""
        n, N, rows, _ = x.shape
        z.view(n, -1, rows * 3).baddbmm_(self.E.T.expand(n, -1, -1), x.reshape(n, N, rows * 3))

    def add_lit(self, light, lit, rows, z, places):
        """z[places] += encode(light[rows]), from the lit direction nodes alone: light [.., direction nodes, rows of a patch, 3] with lit = lit_nodes(run, light); rows,
        places: a slice or indices, as many of the one as of the other; z [.., numbers, rows of a patch, 3], one piece of memory. The sum goes over the nodes in their
        order, as the dense product's does. The cost goes with the lit nodes: 512 patches with 300 numbers take 9.4 ms as dense products (``add``); here 1.1 ms for
        finding the lit nodes and 2.2 ms where 8 % of the nodes are lit, 29 ms where all are: the caller chooses (LitShare). A launch lasts at least as long as
        its longest list: a patch with 2,000 lit nodes holds it for 0.3 ms; and no longer than lit_step allows.

        A number is summed up node after node in single precision (lobes.cu says what that is off by where a one-number operator sums up light that is the same
        at every node: 7.2e-6 of the sum over the 30 % of the nodes that LIT_SHARE lets through, twice the dense product's rounding).

        Dining Room, the light of the sources and of the caustic chains on its lobed patches: the source and response stages of a frame 53.7 -> 33.4 ms, 14.6 -> 10.7
        with the small patches flat; WL150B."""
        if self._lit is None:
            wide, width = self.wide
            self._lit = self.run.struct("Lit", columns=wide, R=self.numbers, width=width, nodes=len(self.E))
        index = lambda x: (None, x.start or 0) if isinstance(x, slice) else (x.to(torch.int32).contiguous(), 0)
        (of, first_of), (to, first_to), values = index(rows), index(places), light[0, 0].numel()
        jobs = len(range(*rows.indices(len(light)))) if isinstance(rows, slice) else len(rows)
        data = self._lit.set(light=light, place=lit[0], order=lit[1], values=values, target=z, add=1)
        width, step = -(-values // 32) * 32, lit_step(self.numbers, values, len(self.E))
        for first in range(0, jobs, step):
            some = min(step, jobs - first)
            data.set(of=None if of is None else of[first:first + some], to=None if to is None else to[first:first + some], first_of=first_of + first, first_to=first_to + first)
            self.run.gather_lit(some * (-(-self.numbers // 32)) * width, data)
        data.set(light=None, place=None, order=None, target=None, of=None, to=None)

    @property
    def wide(self):
        """(E with its rows filled up by zeros to whole TILEs of 32 numbers (lobes.cu), the length of such a row)."""
        if getattr(self, "_filled", None) is None:
            self._filled = torch.zeros((len(self.E), -(-self.numbers // 32) * 32), dtype=torch.float32, device=self.E.device)
            self._filled[:, :self.numbers] = self.E
        return self._filled, self._filled.shape[1]

    @property
    def waves(self):
        """The incident directions by azimuth frequency, where every column is a wave of one frequency (the columns of an operator that commutes with a turn about the
        normal; measured on E, else None): (M [nphi / 2 + 1, most columns of a frequency, 2 nz x nodes of a bin], [numbers]: the row of every column in M). A column of
        the frequency m is a cos(m phi) + b sin(m phi) over the sectors, a and b on the nodes of a ring: its row of M holds a, then b. So the product with E, numbers x
        all direction nodes for every patch, becomes one small product for every frequency once the light is brought to its waves (sector_waves, from_waves):
        an eighth of the multiplications with 16 sectors."""
        if self._waves is None:
            nz, nphi, R, dev = self.nz, self.nphi, self.numbers, self.E.device
            self._waves = False
            if len(self.frequency) == R and not len(self.E) % (nz * nphi):
                E, frequency = self.E.to(DT).view(nz, nphi, -1, R), torch.tensor(self.frequency, dtype=torch.long, device=dev)
                angle = 2 * math.pi * torch.arange(nphi, dtype=DT, device=dev)[:, None] * frequency / nphi               # [nphi, R]
                norm = torch.where((frequency > 0) & (2 * frequency < nphi), 2., 1.).to(DT) / nphi
                a, b = ((E * wave(angle)[None, :, None, :]).sum(1) * norm for wave in (torch.cos, torch.sin))            # [nz, nodes, R]
                back = a[:, None] * torch.cos(angle)[None, :, None, :] + b[:, None] * torch.sin(angle)[None, :, None, :]
                if float((back - E).abs().max()) <= 1e-5 * float(E.abs().max()):                                       # (single precision: 1e-7)
                    count = torch.bincount(frequency, minlength=nphi // 2 + 1)
                    place = torch.arange(R, device=dev) - (torch.cumsum(count, 0) - count)[frequency]                   # (the columns of a frequency follow each other)
                    M = torch.zeros((nphi // 2 + 1, int(count.max()), 2, nz * E.shape[2], ), dtype=torch.float32, device=dev)
                    M[frequency, place, 0], M[frequency, place, 1] = a.reshape(-1, R).T.float(), b.reshape(-1, R).T.float()
                    self._waves = M.flatten(2), (frequency * int(count.max()) + place).contiguous()
        return self._waves or None

    def from_waves(self, light, jobs=None):
        """The numbers of light that is given by its waves in azimuth: light [nphi / 2 + 1, 2 nz x nodes of a bin, patches, values] (sector_waves times the light sector after
        sector, ring within sector) -> [patches, numbers, values]. jobs: for some of the patches (a slice or indices)."""
        M, row = self.waves
        if jobs is not None:
            light = light[:, :, jobs]
        n, values = light.shape[2:]
        return torch.bmm(M, light.reshape(len(M), M.shape[2], n * values)).view(-1, n, values)[row].transpose(0, 1).contiguous()

    def onto(self, modes):
        """What the numbers of the states B_r of direction bin b are, B_r = modes[r], modes [K, S^2, A^2]: a table for from_modes()."""
        K, nodes, inner = modes.shape
        NB = self.nz * self.nphi
        E = self.E.view(NB, inner, -1).transpose(1, 2).reshape(-1, inner)                       # [NB R, A^2]
        T = (E @ modes.float().permute(2, 0, 1).reshape(inner, -1)).view(NB, -1, K, nodes)       # [NB, R, K, S^2]
        table = T.transpose(1, 2).reshape(NB * K, -1)
        if self.waves is not None and inner * NB == len(self.E):
            M, row = self.waves
            most = M.shape[1]
            M = M.view(len(M), most, 2, self.nz, inner)                                          # [frequencies, columns, cosine | sine, rings, A^2]
            self._modal = table, torch.einsum("mjtra,ksa->mtrkjs", M, modes.float()).reshape(len(M), 2 * self.nz * K, -1).contiguous(), row // most, row % most
        return table

    def from_modes(self, coefficients, table, out=None, add=False, even=None):
        """The numbers of the state sum_r coefficients[p, b, c, r] B_r: coefficients [patches, NB, 3, K], table: onto(the modes) ->
        [patches, numbers, S^2, 3], written into ``out`` where that is given (add: added to what it holds). even: None, or (light [patches, numbers, 3], share [patches, S^2]): the state holds
        besides, on all nodes of a patch, this light by these shares. It is written with the rest (for an ``out`` that is not added to).

        Where the columns are waves in azimuth (``waves``), the coefficients are brought to their waves over the sectors first, and a column takes those of its
        frequency alone: a product for every frequency in place of one with all bins for all columns, a fifth of the multiplications (Dining Room, 1,614 patches:
        5.1 -> 3.2 ms a frame; WL150B)."""
        n, NB, _, K = coefficients.shape
        if self._modal is None or self._modal[0] is not table:
            return self._placed((coefficients.float().transpose(1, 2).reshape(n * 3, NB * K) @ table).view(n, 3, self.numbers, -1).permute(0, 2, 3, 1), out, add, even)
        _, waves, frequency, place = self._modal
        x = coefficients.float().reshape(n, self.nz, self.nphi, 3 * K).transpose(2, 3).reshape(-1, self.nphi) @ sector_waves(self.nphi, table.device).T
        x = x.view(n, self.nz, 3, K, len(waves), 2).permute(4, 0, 2, 5, 1, 3).reshape(len(waves), n * 3, -1)          # [frequencies, patches x 3, cosine | sine x rings x K]
        state, nodes = torch.bmm(x, waves), table.shape[1] // self.numbers
        if add or not state.is_cuda or (out is not None and (out.dtype != torch.float32 or not out.is_contiguous())):
            return self._placed(state.view(len(waves), n, 3, -1, nodes)[frequency, :, :, place].permute(1, 0, 3, 2), out, add, even)
        if self._where is None:
            self._where = torch.stack((frequency, place), 1).to(torch.int32).contiguous()
        out = torch.empty((n, self.numbers, nodes, 3), dtype=torch.float32, device=state.device) if out is None else out
        light, share = (None, None) if even is None else (x.contiguous() for x in even)
        self.run.in_places(n * self.numbers * nodes, state, self._where, n, self.numbers, waves.shape[2] // nodes, nodes, light, share, out)
        return out

    @staticmethod
    def _placed(state, out, add, even):
        """from_modes() on tensors: the state where it is wanted."""
        if even is not None:
            state = state + even[0][:, :, None] * even[1][:, None, :, None]
        return state.contiguous() if out is None else out.add_(state) if add else out.copy_(state)

    def _whole(self, sent):
        """[colours, outgoing nodes, R]: what the columns send into all sectors."""
        frequency, partner = (torch.tensor(v, dtype=DT, device=sent.device) for v in (self.frequency, self.partner))
        angle = 2 * math.pi * torch.arange(self.nphi, dtype=DT, device=sent.device)[:, None] * frequency / self.nphi       # [nphi, R]
        other = sent[..., torch.arange(len(partner), device=sent.device) + partner.long()]
        rings = lambda v: v.view(len(v), self.nz, 1, -1, v.shape[-1])
        return (rings(sent) * torch.cos(angle)[:, None] + rings(other) * (partner * torch.sin(angle))[:, None]).flatten(1, 3)

    def dense(self):
        """[3, outgoing, incident nodes]: the operator that the columns hold."""
        return (self._whole(self._sent) @ self.E.to(DT).T).expand(3, -1, -1)

    def leaves(self):
        """[3, numbers] (float32): the flux that a unit of every number sends, in all directions together: only the columns that are the same in every sector send any."""
        level = torch.tensor(self.frequency, device=self._sent.device) == 0
        return (self._sent.sum(1) * self.nphi * level).expand(3, -1).float()

    def even(self):
        """[3, numbers] (float32): the numbers with which the operator answers light that arrives evenly from all directions, for a unit of flux that it sends in every colour."""
        m = node_shares(self.nz, self.nphi, round(math.sqrt(len(self.E) // (self.nz * self.nphi))), self.E.device)
        return _even(self.leaves().to(DT), m.view(self.nz, 1, -1).expand(-1, self.nphi, -1).reshape(-1) @ self.E.to(DT))

    def joined(self):
        """The operator followed by the readout's joins between direction bins (coflo.transport.readout.join_directions). They treat all sectors
        alike, so its columns are again what one sector says."""
        out = object.__new__(Columns)
        out.__dict__.update(self.__dict__, _ready={}, _near=None, _lit=None)
        D = self._whole(self._sent).expand(3, -1, -1)
        a = round(math.sqrt(D.shape[1] // (self.nz * self.nphi)))
        v = D.permute(2, 1, 0).reshape(-1, self.nz, self.nphi, 1, a, a, 3).contiguous()
        for n in range(0, len(v), 256):
            join_directions(v[n:n + 256])
        out._sent = v[:, :, 0].reshape(len(v), -1, 3).permute(2, 1, 0)[:len(self._sent)]
        return out

    def table(self, held, values, add=False, radiance=False):
        """The outgoing direction nodes: held [n, numbers, rows, 3] -> values [n, NB, rows, A^2, 3], their flux or (radiance) the radiance there of one unit of
        area; add: onto what is there."""
        if radiance not in self._ready:
            sent = (self._sent / (math.pi * self.m_out)[:, None] if radiance else self._sent).expand(3, -1, -1)
            a = round(math.sqrt(sent.shape[1] // self.nz))
            width, first = -(-a * a * 3 // 32) * 32, [sum(f < m for f in self.frequency) for m in range(self.nphi // 2 + 2)]
            lines = torch.zeros((self.leaving, self.nz, width), dtype=torch.float32, device=sent.device)
            lines[:, :, :a * a * 3] = sent.permute(2, 1, 0).reshape(self.leaving, self.nz, -1)
            self._ready[radiance] = self.run.struct("Columns", sent=lines, first=torch.tensor(first, dtype=torch.int32, device=sent.device), R=self.leaving, nz=self.nz, A=a), width
        data, width = self._ready[radiance]
        self.run.decode(len(held) * held.shape[2] * self.nz * width, data.set(rows=held.shape[2], add=int(add)), held, values)
        return values

    # ------------------------------------------------------------------------------------------------ one direction at a time
    @property
    def near(self):
        """As Mirror.near: every cell of directions takes light from all columns, and from no direction nodes."""
        if self._near is None:
            dev = self.E.device
            corner, index = _corners(self.nz, self.outgoing, dev), lambda v: torch.as_tensor(v, dtype=torch.int32, device=dev)
            self._near = dict(_no_nodes(len(corner), dev), sends=_sends(self._sent, 1 / (math.pi * self.m_out), corner), colours=len(self._sent), columns=self.leaving,
                              frequency=index(self.frequency), partner=index(self.partner), length=self.leaving)
        return self._near

    @property
    def stride(self):
        """How many numbers arranged() gives for a place."""
        return self.leaving

    def arranged(self, weigh, held, out, last=None):
        """As Mirror.arranged; returns the numbers at the places as a state holds them, [jobs, numbers, places, 3]: at all places, or (last) at the last so many alone,
        which is what ``table`` asks for; ``out`` is then written by the kernel that writes a mirror's, in one pass."""
        if last is None:
            low = weigh(held, torch.empty((weigh.jobs, self.leaving, weigh.rows, 3), dtype=torch.float32, device=held.device))
            out[..., :3] = low.permute(0, 2, 1, 3)
            return low
        some = held if weigh.of is None else held[weigh.of]
        _arrange(self.run, weigh, some, out)
        return torch.bmm(some.reshape(weigh.jobs, self.leaving, -1), weigh.ending(last)).view(weigh.jobs, self.leaving, last, 3)

    def beside(self, weigh, held, out, first):
        """As Mirror.beside: all numbers of a place are numbers of the state."""
        some = held if weigh.of is None else held[weigh.of]
        _arrange(self.run, SimpleNamespace(jobs=weigh.jobs, rows=weigh.rows - first, matrix=weigh.matrix[:, first:]), some, out)
        return some, None


def _no_nodes(cells, device):
    """The part of ``near`` that lists direction nodes, for an operator without any."""
    return dict(first=torch.zeros(cells + 1, dtype=torch.int32, device=device), of=torch.zeros(0, dtype=torch.int32, device=device), share=torch.zeros((0, 1, 4), device=device), nodes=0, inner=0)


def _corners(nz, a, device):
    """[cells, 4]: the outgoing nodes of the sector at azimuth 0 around every cell of directions, nz (a - 1)^2 cells."""
    i, j = (k.reshape(-1) for k in torch.meshgrid(*(torch.arange(a - 1, device=device),) * 2, indexing="ij"))
    return (torch.arange(nz, device=device)[:, None, None] * a * a + (i * a + j)[None, :, None] + torch.tensor([0, 1, a, a + 1], device=device)).view(-1, 4)


class Mirror:
    """An operator whose lobe is narrower than a direction bin (see the module text). ``numbers``: the incident direction nodes."""

    def __init__(self, operator, tolerance):
        self.rotation, self.nz, self.nphi, self.numbers = operator, operator.nz, operator.nphi, operator.shape[2]
        self.run, self._near, self.leaving = program(operator.nphi), None, self.numbers
        self.tolerance = float(tolerance)

    @property
    def outgoing(self):
        return round(math.sqrt(self.rotation.shape[1] // (self.nz * self.nphi)))

    def encode(self, x):
        return x

    def add(self, x, z):
        z += x

    def onto(self, modes):
        """As Columns.onto."""
        return modes.float()

    def from_modes(self, coefficients, table, out=None, add=False):
        """As Columns.from_modes."""
        return _from_modes(self, coefficients, table, out, add)

    def dense(self):
        return self.rotation.dense()

    def leaves(self):
        """As Columns.leaves."""
        level = self.rotation.spectrum[:, 0].real.sum(1)                                        # [3, nz x incident nodes of a bin]: the same in every sector
        return level.view(3, self.nz, 1, -1).expand(-1, -1, self.nphi, -1).reshape(3, -1).float()

    def even(self):
        """As Columns.even: the shares of the direction nodes themselves."""
        m = node_shares(self.nz, self.nphi, round(math.sqrt(self.numbers // (self.nz * self.nphi))), self.rotation.spectrum.device)
        return _even(self.leaves().to(DT), m.view(self.nz, 1, -1).expand(-1, self.nphi, -1).reshape(-1))

    def joined(self):
        """As Columns.joined."""
        K = self.rotation.dense()
        a = round(math.sqrt(K.shape[1] // (self.nz * self.nphi)))
        v = K.permute(2, 1, 0).reshape(K.shape[2], self.nz, self.nphi, 1, a, a, 3).contiguous()
        for n in range(0, len(v), 256):
            join_directions(v[n:n + 256])
        return Mirror(RotationOperator(v.view(K.shape[2], K.shape[1], 3).permute(2, 1, 0).contiguous(), self.nz, self.nphi), self.tolerance)

    def table(self, held, values, add=False):
        """As Columns.table, 64 patches at a time."""
        NB, rows = self.nz * self.nphi, held.shape[2]
        out = values.view(len(held), NB, rows, -1, 3)
        for n in range(0, len(held), 64):
            x = held[n:n + 64]                                                                  # [n, incident nodes, rows, 3]
            y = torch.stack([self.rotation.apply(c, x[..., c].mT) for c in range(3)], -1)        # [n, rows, outgoing nodes, 3]
            y = y.view(len(x), rows, NB, -1, 3).transpose(1, 2)
            out[n:n + 64] = out[n:n + 64] + y if add else y
        return values

    # ------------------------------------------------------------------------------------------------ one direction at a time
    @property
    def near(self):
        """What a reader of single directions needs, made when one asks: a dict of
          first [nz (A - 1)^2 + 1], of [..]   per cell of outgoing directions in the sector at azimuth 0 the direction nodes it takes light from: an incident
                                            node (its place in the first sector) | how many sectors further << 16
          share [.., colours, 4]            the radiance that a unit of each gives at the four nodes around the cell, for a unit of area
          sends [cells, columns, colours, 4]   the same for every column of the rest
          nodes, columns                     how many numbers of the two kinds a state has for a reader
          inner                              how many of the nodes lie in one direction bin
          rest, frequency, partner           the columns of the rest (_columns): E [incident nodes, columns], and how they turn with the sector (lobes.cuh)."""
        if self._near is None:
            self._near = self._made()
        return self._near

    def _made(self):
        operator, nz, nphi = self.rotation, self.nz, self.nphi
        B, m_out, m_in, rho = _spectrum(operator, self.tolerance)
        least, dev = self.tolerance * rho, B.device
        ai = B.shape[3] // nz
        back = (-torch.arange(nphi, device=dev)) % nphi                          # by ko - ki <-> by the sectors that the incident node is further
        M = torch.fft.irfft(B, n=nphi, dim=1)[:, back].permute(0, 2, 1, 3)       # [colours, nz ao, nphi, nz ai]
        size, corner = M.abs().amax(0), _corners(nz, round(math.sqrt(B.shape[2] // nz)), dev)
        best = None
        for cut in (.004, .002, .001, .0005, .00025, 0.):                        # what counts as near, as a share of the largest value: the shortest sum
            on = size > cut * float(size.max())
            rest = _columns(torch.fft.rfft(torch.where(on, 0., M)[:, :, back], dim=2).permute(0, 2, 1, 3), m_out, m_in, nz, nphi, least)
            held = on[corner].any(1)                                            # [cells, nphi, nz ai]
            length = float(held.sum((1, 2)).double().mean()) + rest[0].shape[1]
            if best is not None and length >= best[0]:
                break
            best = length, on, held, rest
        length, on, held, (E, sent, frequency, partner) = best
        cell, further, node = torch.nonzero(held, as_tuple=True)
        radiance = 1 / (math.pi * m_out)
        weight = (m_out.sqrt()[:, None] / m_in.sqrt())                           # from the L2 coordinates back to the values of the nodes
        at = corner[cell]                                                        # [n, 4]
        share = torch.where(on[at, further[:, None], node[:, None]], M[:, at, further[:, None], node[:, None]], 0.) * (weight[at, node[:, None]] * radiance[at])
        code = (torch.div(node, ai, rounding_mode="floor") * nphi * ai + node % ai) | (further << 16)
        index = lambda v: torch.as_tensor(v, dtype=torch.int32, device=dev)
        first = torch.cat((cell.new_zeros(1), torch.cumsum(torch.bincount(cell, minlength=len(corner)), 0)))
        return dict(first=first.int(), of=code.int(), share=share.permute(1, 0, 2).float().contiguous(), sends=_sends(sent, radiance, corner), colours=len(share), nodes=self.numbers,
                    columns=E.shape[1], inner=ai, rest=E.float().contiguous(), frequency=index(frequency), partner=index(partner), length=length)

    @property
    def stride(self):
        """How many numbers arranged() gives for a place."""
        return self.numbers + self.near["columns"]

    def rest(self, held):
        """The numbers of the columns [rows, columns, S^2, 3] that a reader of single directions takes besides the direction nodes held [rows, numbers, S^2, 3]."""
        near, (n, _, places, _) = self.near, held.shape
        return torch.bmm(near["rest"].T.expand(n, -1, -1), held.reshape(n, self.numbers, -1)).view(n, near["columns"], places, 3)

    def arranged(self, weigh, held, out):
        """held [.., numbers, S^2, 3] for a reader of single directions: out [jobs, places, stride, 4]. weigh: a Weigh from the spatial nodes to the
        places that are read, one matrix for all colours, its jobs onto the rows of ``out`` in their order."""
        some = held if weigh.of is None else held[weigh.of]
        _arrange(self.run, weigh, some, out)
        if self.near["columns"]:
            _arrange(self.run, weigh, self.rest(some), out, self.numbers)
        return out

    def beside(self, weigh, held, out, first):
        """For a reader that takes the numbers at the nodes from the state itself, where it lies: what it needs besides. out [jobs, places, stride, 4] as arranged() gives
        it, for the places of ``weigh`` from ``first`` on alone (the cells that are wider than the node spacing); returns the rows of the state [jobs, numbers, S^2, 3] and
        the numbers of the columns at the nodes [jobs, columns, S^2, 3] (rest; None without columns)."""
        some, rest = held if weigh.of is None else held[weigh.of], None
        wide = SimpleNamespace(jobs=weigh.jobs, rows=weigh.rows - first, matrix=weigh.matrix[:, first:])
        _arrange(self.run, wide, some, out)
        if self.near["columns"]:
            rest = self.rest(some)
            _arrange(self.run, wide, rest, out, self.numbers)
        return some, rest


class Nodes:
    """Light that keeps its direction (see the module text): ``coming`` direction nodes along an axis of a bin for the light that arrives, ``going`` for the light that leaves.
    Their intervals are made of whole intervals of the functional states' lattices. So a hat here is a sum of the hats there: what a state holds is brought here without an
    error, and between the nodes the light that leaves is the linear function that its hats say."""

    def __init__(self, nz, nphi, coming=4, going=6, incident=7, outgoing=11, device="cuda"):
        if (incident - 1) % (coming - 1) or (outgoing - 1) % (going - 1):
            raise ValueError("the intervals of these lattices are not made of whole intervals of the states' lattices")
        self.nz, self.nphi, self.run, self._near = nz, nphi, program(nphi), None
        self.coming, self.going, self.outgoing = int(coming), int(going), int(outgoing)
        self.numbers, self.leaving = nz * nphi * coming ** 2, nz * nphi * going ** 2
        hats = lambda wide, fine: (1 - (torch.arange(fine, dtype=DT, device=device) * (wide - 1) / (fine - 1) - torch.arange(wide, dtype=DT, device=device)[:, None]).abs()).clamp_min(0)
        square = lambda h: torch.einsum("ia,jb->ijab", h, h).reshape(len(h) ** 2, -1)
        self.narrow = square(hats(coming, incident)).float()                                          # [coming^2, A^2]: a wide hat as a sum of the narrow ones
        inner = lambda nodes: node_shares(1, 1, nodes, device)                                       # the measures of the nodes of a bin
        self.between = (square(hats(going, outgoing)) / inner(going)[:, None] * inner(outgoing)).float()      # [going^2, A^2]: the narrow nodes' share of a wide one

    def encode(self, x):
        """[patches, direction nodes, rows, 3] -> [patches, numbers, rows, 3]."""
        n, _, rows, _ = x.shape
        many = n * self.nz * self.nphi
        return torch.bmm(self.narrow.expand(many, -1, -1), x.reshape(many, -1, rows * 3)).view(n, -1, rows, 3)

    def add(self, x, z):
        z += self.encode(x)

    def onto(self, modes):
        """As Columns.onto."""
        return modes.float() @ self.narrow.T

    def from_modes(self, coefficients, table, out=None, add=False):
        """As Columns.from_modes."""
        return _from_modes(self, coefficients, table, out, add)

    def table(self, held, values, add=False):
        """As Columns.table."""
        n, _, rows, _ = held.shape
        out, y = values.view(n, self.nz * self.nphi, rows, -1, 3), held.view(n, self.nz * self.nphi, -1, rows, 3)
        part = torch.einsum("ja,nbjsc->nbsac", self.between, y)
        out.add_(part) if add else out.copy_(part)
        return values

    @property
    def near(self):
        """As Mirror.near: a cell of directions lies between four nodes."""
        if self._near is None:
            k, step, dev = self.going, (self.outgoing - 1) // (self.going - 1), self.between.device
            i, j = (v.reshape(-1) for v in torch.meshgrid(*(torch.arange(self.outgoing - 1, device=dev),) * 2, indexing="ij"))
            up = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=dev)                          # the four corners of a cell, and the nodes around it
            at = lambda v, u: ((v[:, None] + u) / step - (v // step)[:, None]).to(DT)                 # [cells, 4] where the corners lie between the two nodes
            weight = lambda v, u, w: torch.where(w[None, :, None] > 0, at(v, u)[:, None], 1 - at(v, u)[:, None])
            share = weight(i, up[:, 0], up[:, 0]) * weight(j, up[:, 1], up[:, 1])                    # [cells, 4 nodes, 4 corners]
            node = (i // step)[:, None] * k + (j // step)[:, None] + up[:, 0] * k + up[:, 1]          # [cells, 4]
            ring = torch.arange(self.nz, device=dev)[:, None, None]
            per = math.pi * node_shares(self.nz, self.nphi, k, dev).view(self.nz, -1)[:, node]       # [rings, cells, 4]
            first = torch.arange(self.nz * len(i) + 1, dtype=torch.int32, device=dev) * 4
            none = torch.zeros(0, dtype=torch.int32, device=dev)
            self._near = dict(first=first, of=(ring * self.nphi * k * k + node).reshape(-1).int(), share=(share / per[..., None]).float().reshape(-1, 1, 4), sends=torch.zeros(0, device=dev),
                              colours=1, nodes=self.leaving, columns=0, inner=k * k, frequency=none, partner=none, length=4)
        return self._near

    @property
    def stride(self):
        return self.leaving

    def arranged(self, weigh, held, out):
        """As Mirror.arranged."""
        _arrange(self.run, weigh, held if weigh.of is None else held[weigh.of], out)
        return out


def lobe(operator, tolerance, most=800):
    """A RotationOperator in the form that costs less: as Columns where up to ``most`` of them hold it, else as a Mirror. Around 750 numbers the products on
    a patch cost the same in both forms (a lobe cos^200; WL148B); a link entry reads the fewer numbers the narrower the lobe is as a mirror, and the more as columns."""
    columns = Columns(operator, tolerance)
    return columns if 0 < columns.numbers <= most else Mirror(operator, tolerance)
