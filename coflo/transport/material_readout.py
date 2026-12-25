"""The outgoing state a camera reads at the surface point itself (first-hit readout): the last response of a
composition, with the material applied at the read point and not on the lattice.

The outgoing state of a composition is S x = sum_g K_g W_(p, g) x: on patch p the spatial weights W_(p, g) weight the
incident nodes by the scale (albedo texture) of the points of material group g, and the angular operator K_g of that
group follows. The state therefore holds the material pattern of the surface at the resolution of its spatial
lattice. Read one hit later (second-hit readout) that is hidden behind the physical response at the first hit. Read
at the first hit it is in the image: a texture or a boundary between two materials is blurred over a node spacing,
and the assembled readout joins the nodes of neighbouring patches whatever their materials.

The incident state x does not have this problem: the light that arrives at a surface does not depend on what the
surface is made of, so x is smooth where the material is not. The read response applies the material where the
camera reads:

    U_g = K_g W0 x                      the response of group g to the incident state of a whole face, as if every
                                        point of the face were of group g, without the scale
    L(y, w) = scale(y) U_g(y)(y, w)     the read at the point y: its own group and its own scale

W0 is the spatial projection of incident nodes onto outgoing nodes alone (hat against hat, closed form: it has no
samples and so no sampling error). U_g is as smooth as x over the patches of a face, so the assembled readout
(coflo.transport.readout) joins it across them as it is meant to. group and scale are the group_scale function the
spatial weights of the composition were built with, asked at the read points.

Rows. Every patch has one row for the group that most patches of its face hold (the face's own group); that is the
dense patch layout of any outgoing state, so a surface of one material costs what it cost before. Each further group that
occurs on a face gets one more block of rows, over the patches that hold it and their neighbours
(coflo.transport.readout.joined_patches): the ones whose nodes the assembled readout joins with theirs, so the nodes of a
patch that holds the group are what rows over the whole face would give. On a domain boundary (group
< 0: medium, dielectric) the row is the domain operator's outgoing state itself and the scale is one.

The state is for reading only: it is not an outgoing state of the transport (it is not coupled further, and its sum
is not a flux).

Limits. With a StateLayout (per-patch lattices) the rows are the layout's own; a face with more than one surface group
is refused there. A material that changes the shape of the response inside one group (a roughness texture) is not
resolved by this: the group's operator is one response.
"""

import math

import torch

from .field import FunctionalField
from .operator import RotationOperator, apply_response, operator_for
from .readout import assemble_values, joined_patches

DT = torch.float64


def _hats(size, u):
    """[size, n]: the hat functions of a lattice axis with `size` nodes at the points u in [0, 1]."""
    index = torch.arange(size, dtype=DT, device=u.device)
    return (1 - (u[None, :] * (size - 1) - index[:, None]).abs()).clamp_min(0)


def plain_weights(s_in, s_out, device="cuda", dtype=torch.float32):
    """W0 [s_out^2, s_in^2]: W0[j, i] is the mean of outgoing hat j under the density of incident hat i, per axis and
    multiplied (node = u index * size + v index): what SpatialWeights estimates by samples for one group of scale
    one. The integrand is a product of two piecewise linear functions, so two Gauss points per interval between
    neighbouring nodes of either lattice integrate it exactly."""
    nodes = torch.cat((torch.arange(s_in, dtype=DT) / (s_in - 1), torch.arange(s_out, dtype=DT) / (s_out - 1)))
    edges = torch.unique(nodes.round(decimals=12))
    a, b = edges[:-1], edges[1:]
    gauss = torch.tensor([-1.0, 1.0], dtype=DT) / math.sqrt(3.0)
    u = ((a + b)[:, None] / 2 + (b - a)[:, None] / 2 * gauss[None, :]).reshape(-1)
    w = ((b - a)[:, None] / 2).expand(-1, 2).reshape(-1)
    h_in, h_out = _hats(s_in, u), _hats(s_out, u)
    axis = (h_out[:, None, :] * h_in[None, :, :] * w).sum(-1) / (h_in * w).sum(-1)[None, :]       # [s_out, s_in]
    return torch.kron(axis, axis).to(device=device, dtype=dtype)


def read_rows(carrier, blocks):
    """(primary [NP], further [(group, patches)]): the rows of a read state (see the module text) for the blocks (group,
    patches, ...) of a composition's spatial weights. primary: the group of every patch's own row; further: the patches
    (sorted) with one more row for a further group."""
    dev, faces = carrier.device, len(carrier._faces)
    held = {}
    for g, patches, *_ in blocks:
        held.setdefault(int(g), []).append(patches)
    held = {g: torch.cat(held[g]) for g in sorted(held)}
    ids = torch.tensor(list(held), dtype=torch.long, device=dev)
    count = torch.stack([torch.bincount(carrier.patch_face[p], minlength=faces) for p in held.values()], 1)
    surface = ids >= 0
    if bool(((count[:, surface] > 0).any(1) & (count[:, ~surface] > 0).any(1)).any()):
        raise ValueError("a face holds both a surface response and a domain boundary")
    primary = ids[count.argmax(1)][carrier.patch_face]          # per face: the group most of its patches hold
    further = []
    for g, patches in held.items():
        patches = patches[primary[patches] != g]
        if g >= 0 and len(patches):
            further.append((g, joined_patches(carrier, patches)))
    return primary, further


class _PlainBlocks:
    """The plain weights in the block form apply_response takes: [(group, patches, W, s_in, s_out)]."""

    def __init__(self, blocks):
        self.blocks = blocks


class MaterialReadout:
    """Row layout and response of the read state of one carrier (see the module text)."""

    def __init__(self, carrier, spatial, layout=None):
        """spatial: the spatial weights of the composition (SpatialWeights, or LayoutSpatial with a layout): their
        group_scale function and the groups they found on each patch."""
        if getattr(spatial, "group_scale", None) is None:
            raise ValueError("the spatial weights do not hold their group_scale function")
        self.carrier, self.layout, self.group_scale = carrier, layout, spatial.group_scale
        dev, NP = carrier.device, carrier.NP
        blocks = spatial.blocks
        self.s_in, self.s_out = (blocks[0][3], blocks[0][4]) if layout is None else (None, None)
        self.primary, self.extra = read_rows(carrier, blocks)
        if self.extra and layout is not None:
            raise NotImplementedError("material groups that share a face, with a state layout")
        keys = [g * NP + p for g, p in self.extra]
        self._keys = torch.cat(keys) if keys else torch.empty(0, dtype=torch.long, device=dev)
        self.rows = NP + len(self._keys)

    def extra_row(self, patch, group):
        """Row of (patch, group) among the further rows of multi-group faces; -1 where the patch's own row is read
        (its face's own group, a domain boundary, or a group the spatial weights did not find on the patch or beside it)."""
        if not len(self._keys):
            return torch.full_like(patch, -1)
        key = group * self.carrier.NP + patch
        pos = torch.searchsorted(self._keys, key).clamp_max(len(self._keys) - 1)
        return torch.where((self._keys[pos] == key) & (group >= 0), self.carrier.NP + pos, torch.full_like(pos, -1))

    # ------------------------------------------------------------------------------------------------ response
    def respond(self, incident, operators, chunk_patches=64):
        """The read state of an incident state: a MaterialField. Domain operators add their outgoing state to its
        ``base`` afterwards (coflo.transport.compose._respond)."""
        car = self.carrier
        NB, dev = car.NB, car.device
        if self.layout is not None:
            blocks = []
            for s_in, s_out, patches in self.layout.spatial_classes():
                W0 = plain_weights(s_in, s_out, dev)
                for g in torch.unique(self.primary[patches]).tolist():
                    if g >= 0:
                        pp = patches[self.primary[patches] == g]
                        blocks.append((g, pp, W0.expand(len(pp), 3, -1, -1), s_in, s_out))
            return MaterialField(self, base=apply_response(incident, operators, _PlainBlocks(blocks), layout=self.layout))
        s_in, a_in = incident.lattice.sizes[0], incident.lattice.sizes[2]
        if s_in != self.s_in:
            raise ValueError("the incident state is not on the lattice of the spatial weights")
        s_out = self.s_out
        any_K = next(iter(operators.values()))
        a_out = round(math.sqrt(any_K.shape[1] // NB))
        n_so, n_ao = s_out * s_out, a_out * a_out
        values = torch.zeros((self.rows * NB * n_so * n_ao, 3), dtype=torch.float32, device=dev)
        outv = values.view(self.rows, NB, n_so, n_ao, 3)
        inv = incident.values.view(car.NP, NB, s_in * s_in, a_in * a_in, 3)
        W0 = plain_weights(s_in, s_out, dev)
        jobs = []
        for g in torch.unique(self.primary).tolist():
            if g >= 0:
                patches = torch.nonzero(self.primary == g)[:, 0]
                jobs.append((g, patches, patches))
        first = car.NP
        for g, patches in self.extra:
            jobs.append((g, patches, first + torch.arange(len(patches), device=dev)))
            first += len(patches)
        for g, source, target in jobs:
            K = operator_for(operators, g, a_in, a_out, NB, values.device)       # the device as tensors name it
            for c0 in range(0, len(source), chunk_patches):
                pp, rows = source[c0:c0 + chunk_patches], target[c0:c0 + chunk_patches]
                x = inv[pp].permute(0, 2, 1, 3, 4).reshape(len(pp), s_in * s_in, NB * a_in * a_in, 3)
                for c in range(3):                      # the spatial weights first, as apply_response does
                    t = torch.matmul(W0, x[..., c].to(W0.dtype))                                    # [P, so, n_in]
                    y = K.apply(c, t) if isinstance(K, RotationOperator) else torch.matmul(t.to(K.dtype), K[c].T)
                    outv[rows, ..., c] = y.view(len(pp), n_so, NB, n_ao).permute(0, 2, 1, 3).to(outv.dtype)
        return MaterialField(self, values=values)

    def field(self, values):
        """A read state on kept values: the tensor of a dense read state, or the layout's value blocks."""
        if self.layout is not None:
            return MaterialField(self, base=self.layout.outgoing_field(values))
        return MaterialField(self, values=values)


class MaterialField:
    """A read state: ``base`` holds the rows of the patches' own groups as an outgoing FunctionalField (a view of the
    first rows of ``values`` when dense; domain operators write there), the rest of ``values`` the further rows of
    multi-group faces. radiance() is the read of the module text."""

    reads_material = True               # radiance() takes the (group, scale) of its points from a reader that has them

    def __init__(self, readout, values=None, base=None):
        self.readout, self.carrier = readout, readout.carrier
        car = self.carrier
        if base is not None:
            self.base, self._values = base, None
            return
        per = len(values) // (readout.rows * car.NB)
        if per * readout.rows * car.NB != len(values):
            raise ValueError("the values are not the rows of this read state")
        s_out = readout.s_out
        a_out = round(math.sqrt(per // (s_out * s_out)))
        self._values = values
        self.base = FunctionalField(car, s_out, a_out, values=values[:car.NP * car.NB * per])

    @property
    def values(self):
        if self._values is None:
            raise AttributeError("This read state has per-patch lattices: use its blocks")
        return self._values

    @property
    def streamed(self):
        return getattr(self.base, "streamed", False)

    def blocks(self, device=None, copy=False):
        if self._values is None:
            return self.base.blocks(device, copy)
        return [self._values if device is None else self._values.detach().to(device, copy=copy)]

    def nbytes(self):
        return self.base.nbytes() if self._values is None else self._values.numel() * self._values.element_size()

    def radiance(self, patch, bins, q, material=None):
        """material: (group [n], scale [n, 3]) of the points, from a reader that knows them at its hits (the camera);
        otherwise they are asked from the group_scale function at the addresses."""
        group, scale = self.readout.group_scale(patch, q) if material is None else material
        out = self.base.radiance(patch, bins, q)
        if self.readout.extra:
            row = self.readout.extra_row(patch, group)
            sel = torch.nonzero(row >= 0)[:, 0]
            if len(sel):
                out[sel] = self._lumped(row[sel], patch[sel], bins[sel], q[sel])
        scale = torch.where((group >= 0)[:, None], scale, torch.ones_like(scale))
        return out * scale.to(out.dtype)

    def _lumped(self, row, patch, bins, q):
        """The lumped evaluator of FunctionalField.radiance (one lattice class), with the moments taken from `row`
        and the measures from `patch`."""
        car, part = self.carrier, self.base.parts[0]
        lattice = part.lattice
        node, weight = lattice.stencil(q)
        cell = row * car.NB + bins
        values = self._values[cell[:, None] * lattice.per + node]
        volume = part.node_volume[node]
        mass = getattr(car, "node_mass", lambda size: None)(lattice.sizes[0])
        if mass is not None:
            size = lattice.sizes[0]
            plain = mass.new_full((size,), 1 / (size - 1))
            plain[0] *= .5
            plain[-1] *= .5
            iu = node // lattice.stride[0]
            volume = volume * mass[patch[:, None], iu] / plain[iu]
            weight = torch.where(volume > 0, weight, torch.zeros_like(weight))
            volume = torch.where(volume > 0, volume, torch.ones_like(volume))
        measure = car.patch_area[patch] * car.bin_projected[bins]
        work = values.dtype if values.dtype in (torch.float32, torch.float64) else torch.float32
        share = (weight / (volume * measure[:, None])).to(work)
        return torch.bmm(share[:, None, :], values.to(work))[:, 0].to(values.dtype)

    def expose(self, exposure):
        """In place: the moments divided by the exposed shares of their nodes (coflo.transport.exposure), on the
        rows of surface responses, so that the read beside a resting object is the radiance of the exposed surface.
        For a state whose incident flux lies on the exposed parts (the link coupling with the same exposure). Before
        ``assemble``. Returns the field."""
        if self._values is None:
            raise NotImplementedError("The exposure is not defined for states on a StateLayout")
        car, readout = self.carrier, self.readout
        S = self.base.lattice.sizes[0]
        v = self._values.view(readout.rows, car.NB, S * S, -1, 3)
        exposure.normalise(v[:car.NP], readout.s_in, S, keep=readout.primary >= 0)
        first = car.NP
        for _, patches in readout.extra:
            exposure.normalise(v[first:first + len(patches)], readout.s_in, S, patches=patches)
            first += len(patches)
        return self

    def assemble(self, reconstruct=False, poles=False):
        """The assembled readout moments in place (coflo.transport.readout.assemble_values): the patches' own rows
        as any dense outgoing state, every further block over its patches. Returns the field."""
        if self._values is None:
            raise NotImplementedError("The assembled readout is not defined for states on a StateLayout")
        car, sizes = self.carrier, self.base.lattice.sizes
        per = car.NB * self.base.lattice.per
        more = dict(reconstruct=True) if reconstruct else {}
        if poles:
            more["poles"] = True
        assemble_values(self._values[:car.NP * per], car, sizes, **more)
        first = car.NP
        for _, patches in self.readout.extra:
            assemble_values(self._values[first * per:(first + len(patches)) * per], car, sizes, patches=patches, **more)
            first += len(patches)
        return self
