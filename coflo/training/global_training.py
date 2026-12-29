"""Training of the Global generator with the intrinsic responses fixed (WL139 decision 4, B2b).

One training record per training configuration (geometry + lighting) holds only camera-independent quantities:
  geometry   PatchGeometry (patch features, Eq. 21 relations, bin frames)
  spatial    the configuration's spatial response weights (SpatialWeights groups)
  moments    bin moments of the source state s (the generator's only source input)
  target     Yg = b_3 + ... + b_(D-2) on the outgoing lattice, from physical light tracing; float16 in units of
             `unit` (64 mean nodes), so that its rounding does not depend on the light's power or the packets
  den        Eq. 20 normaliser per patch and channel, from the full target

The loss compares S E (E the decoded incident Global state, S the frozen intrinsic responses) with Yg on random chunks
of receiver patches. The latent aggregation is global, so every step builds the tokens and sender latents of all
patches and decodes only the chunk.

train(every_patch=True) adds the same comparison for all patches at once, on the flux of every (patch, direction bin). S E summed over the
nodes of an outgoing bin is linear in the generator's mode coefficients, with an operator that is summed beforehand (BinResponse), so no
state is formed: on 17,797 patches a gradient over all of them takes 0.50 s, one over the nodes of 48 takes 0.39 s (RTX 3090). A chunk of 48
is 1 % of the patches of a scene of a few thousand and 0.3 % of 18 thousand: the light of the patches then follows from a gradient of few
patches, each with its own noise. The chunk's nodes keep the weight sqrt(chunk / patches), at which both parts bring gradient noise of about
the same size (1.4 and 1.3 at the end of a training on that scene).

train(places=True) adds the flux at every place node of every patch, summed over all directions. The fluxes per bin do not say where on a
patch the light is, and the chunk's nodes did not teach it: their signal is a fifth of their noise there, and light that is even over each
patch leaves out 0.62 of the light of that scene (relative L2; worklog 140A). It needs node modes that differ by place
(GlobalGenerator(by_place=True)): modes that all start even stay alike.

train(by_light=True) lets every patch count by its light instead of all alike: the error of a patch, relative to its own light, is multiplied by
the light that the generator gives it (held fixed) over that of the mean patch. The squared error is then divided by the light once, not
twice, which is the weight that the counting of packets asks for, whose variance grows with the light. A common factor on all patches is
right exactly when the sum of their light is (no drift to dark or bright), and a patch still settles at the mean of its targets. An
image counts patches in this way too; all alike, the thousands of small parts of a scene outweigh the few that light it.
train(shares=(bright, turns)) then spends the time of a step where the light is: 3,100 of the 17,797 patches hold 95 % of it (StepShares).

The noise of a record's targets stays the same for all its steps, and a training follows it while the rate is small. The fluxes per bin of a
record are small, so those of all records of a configuration so far are kept and their mean is the target of the comparison per bin
(Record.pool): their packets are independent, and its noise falls with every record.

What the squared error is divided by (NORMALISERS, train(normaliser=)). Eq. 20 divides by the mean *target* of the patch. A prediction
that is too bright then costs without bound, one that is too dark at most 1: for predictions r times the target the best common
factor is E[r] / E[r^2], which goes to zero as the factors spread. Before the materials are learned they spread over orders of
magnitude, and the loss prefers no light at all to the right light (worklog 140A). "prediction" puts the current prediction's own mean, held
fixed, in the place of the target's (PRD of worklog 118C); it leans to the bright side in the same way (E[r^2] / E[r]) and returns as the
factors come together.
"symmetric" uses both, so that the gradient by a patch's log brightness is (x - y) / (x + y), bounded and equal in both directions.

The targets are light-traced and noisy, and a weight that contains the target follows its noise: a target that is too bright by chance
counts less. The patch then settles below the mean of its targets, at E[1 / y] / E[1 / y^2] for Eq. 20 and near the median for
"symmetric". The gradient of "prediction" is linear in the target, so it settles at the mean. Without noise all three agree at
x = y: they weight the way there, not the solution. No form is fit to select a checkpoint: by Eq. 20 a generator without light rates
better than one that is a few times too bright in dark places, and "prediction" rates one best that is too bright by the noise of its
targets. evaluate() gives patch_l2 for that, the relative L2 of the flux per patch, to which noise adds the same for every candidate.

Boundaries of media and dielectrics have a nonlocal response that is sampled, not differentiated. On those patches
(build_record boundary) E is compared with its own physical counterpart, the incident state e_3 + ... + e_(D-2), with
the same normaliser: agreement there implies agreement after any linear response of the domain.

A generator that carries light over the relation (coflo.transport.relation_generator) computes the state of all patches at
once. Its records (CellRecord) hold the state it starts from (s, or E1 of the Single-flight part: RelationGenerator.start) and the
target as fluxes per cell, and every step compares all patches: Eq. 20 on the flux of every (patch, direction bin).
"""

import hashlib
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as recompute

from ..physical.interop import release_device_memory  # noqa: F401  (re-exported for experiment drivers)
from ..transport.cell_response import CellField
from ..transport.field import FunctionalField, take_rows
from ..transport.generator import GlobalGenerator, PatchGeometry, bin_moment_basis, field_bin_moments, response_features
from ..transport.operator import LayoutSpatial, RotationOperator, SpatialWeights, operator_for, response_block, response_rows
from ..transport.relation_generator import CellGeometry, RelationGenerator
from ..transport.relations import form_factors
from .targets import probe_states


NORMALISERS = ("target", "prediction", "symmetric")
PENDING = 1 << 29           # bytes on the device for one state of a record kept in host memory: of the packets that wait for it, and of the part of it they are put on at once


def error_scale(kind, den, base, prediction):
    """What the error of a patch and channel is divided by. den: the mean target plus the floor (Eq. 20); base: the floor alone; prediction:
    the predicted mean, of the same unit and shape."""
    if kind == "target":
        return den.clamp_min(1e-30)
    if base is None:
        raise ValueError("The record holds no floor of its own: only the normaliser 'target' is possible")
    x = prediction.detach() + base
    if kind == "prediction":
        return x.clamp_min(1e-30)
    if kind == "symmetric":
        return (x * (x + den) / 2).sqrt().clamp_min(1e-30)
    raise ValueError(f"normaliser is one of {NORMALISERS}")


def patch_response_features(carrier, group_scale, operators, table=None):
    """[P, 16] response features at patch centres: the group's operator descriptors with the albedo terms scaled by
    the group's RGB scale there. Groups without a surface operator (medium boundaries) get zeros. table: the
    descriptors {group: [16]} when they were taken from operators that are no longer held (state layouts compile a
    group's reference operator once, for the layout rule and these descriptors)."""
    dev = carrier.device
    patch = torch.arange(carrier.NP, device=dev)
    q = torch.full((carrier.NP, 4), .5, dtype=torch.float64, device=dev)
    group, scale = group_scale(patch, q)
    if table is None:
        table = {g: response_features(K) for g, K in operators.items() if not isinstance(g, tuple)}
    out = torch.zeros(carrier.NP, 16, dtype=torch.float32, device=dev)
    for g, f in table.items():
        sel = group == g
        if sel.any():
            v = f.expand(int(sel.sum()), 16).clone()
            for r in range(4):
                v[:, 4 * r:4 * r + 3] *= scale[sel].to(torch.float32)
            out[sel] = v
    return out


def layout_relations(adapter, carrier, group_scale, operators, frame, layout, *, seed, relation_rays=4096,
                     spatial_per_node=64, features=None):
    """(PatchGeometry, LayoutSpatial) of a configuration on a state layout: what a record holds besides its source
    and target. It depends on the configuration only, so the records of a configuration that does not change can
    share it (OnlineRecords(static=True))."""
    F, open_fraction = form_factors(adapter, carrier, relation_rays, seed + 1)
    geo = PatchGeometry(carrier, F, open_fraction, patch_response_features(carrier, group_scale, operators, features), frame)
    return geo, LayoutSpatial(layout, group_scale, per_node=spatial_per_node, seed=seed + 2)


def build_layout_record(adapter, carrier, group_scale, operators, depth, frame, layout, *, launches, count, seed,
                        relation_rays=4096, spatial_per_node=64, features=None, relations=None, boundary=None, floor=0.05, population=None):
    """build_record on a state layout: the same quantities with the source and target on the layout's lattices,
    left on the device (with layout.storage "host" they are traced into host memory and stay there). The target is kept as one float16 block per outgoing lattice class, in units of `unit`; the
    Eq. 20 normaliser of a patch is its mean target moment plus `floor` times the mean patch's, per node of the patch's own
    lattice (for one lattice this is build_record's normaliser). relations: the configuration's layout_relations when
    they are shared between its records; built here with this record's seed otherwise. boundary: as in build_record; the
    layout keeps these patches on the reference incident lattice (StateLayout.from_groups fixed=)."""
    t0 = time.time()
    geo, spatial = relations if relations is not None else layout_relations(
        adapter, carrier, group_scale, operators, frame, layout, seed=seed, relation_rays=relation_rays,
        spatial_per_node=spatial_per_node, features=features)
    t1 = time.time()
    s = probe_states(adapter, carrier, {"s": layout.incident_field()}, depth, count, launches, seed + 3)["s"]
    moments = field_bin_moments(s)
    del s
    t2 = time.time()
    fields, only = {"Yg": layout.outgoing_field()}, None
    if boundary is not None:                                    # the incident state is the target on the boundary patches alone
        fields["Eg"], only = layout.incident_field(), {"Eg": torch.unique(carrier.patch_surface[boundary])}
    for f in fields.values():                                   # both states of a record collect packets at once; with a population every order has millions
        f.pending_limit, f.window = min(f.pending_limit, PENDING), min(f.window, PENDING)
    fields = probe_states(adapter, carrier, fields, depth, count, launches, seed + 4, population=population, only=only)
    extra = {}
    if boundary is not None:
        part, rows = fields["Eg"]._one_class(boundary)           # rows() of a state that may live in host memory
        view = part.values.view(part.count, carrier.NB, part.lattice.per, 3)
        total, den, base, mean = _layout_totals(fields.pop("Eg"), layout.incident, floor)
        stored, unit = _stored(view[rows.to(view.device)], mean)
        extra["boundary"] = dict(patches=boundary, target=stored, unit=unit, den=den[boundary][:, None, None],
                                 base=base[boundary][:, None, None])
        del part, view, stored
    target = fields.pop("Yg")
    total, den, base, mean = _layout_totals(target, layout.outgoing, floor)
    blocks = []
    for part in target.parts:                   # a host-resident target stays on the host, as float16 blocks
        block, unit = _stored(part.values.view(part.count, carrier.NB, part.lattice.per, 3), mean)
        blocks.append(block)
    t3 = time.time()
    return dict(geometry=geo.raw(), layout=layout,
                spatial=spatial, moments=moments, target=blocks, unit=unit, den=den, base=base, **extra,
                info=dict(depth=depth, launches=launches, count=count, population=population, seed=seed, relation_rays=relation_rays, floor=floor,
                          patches=carrier.NP, target_total=target.total().tolist(),
                          seconds=dict(relations=t1 - t0, source=t2 - t1, target=t3 - t2)))


def _layout_totals(field, lattices, floor):
    """(flux per patch [P, 3], Eq. 20 normaliser per node of the patch's own lattice [P, 3], its floor [P, 3], mean node value)."""
    car = field.carrier
    total = torch.zeros(car.NP, 3, dtype=torch.float64, device=car.device)
    for part in field.parts:
        v = part.values.view(part.count, car.NB, part.lattice.per, 3)
        total[part.patches] = v.sum(dim=(1, 2)).to(torch.float64).to(car.device)
    nodes = (lattices.per() * car.NB).to(torch.float64)
    whole = total.sum(0, keepdim=True) + getattr(field, "elsewhere", 0.)            # with what arrived on patches the state leaves out (probe_states only=)
    rest = floor * whole / car.NP
    den, base = (((v / nodes[:, None]).to(torch.float32)) for v in (total + rest, rest))
    return total, den, base, float(whole.sum() / (3 * nodes.sum()))


def _stored(values, mean):
    """(float16 values / unit, unit) with unit = 64 x the mean node: 4e-6 to 4e6 mean nodes are representable."""
    unit = 64. * float(mean)
    unit = unit if unit > 0 else 1.
    out = torch.empty(values.shape, dtype=torch.float16, device=values.device)
    for r in range(0, len(values), 256):                # no second float32 copy of the state
        out[r:r + 256] = (values[r:r + 256] / unit).clamp_max(65504.).to(torch.float16)
    return out, unit


def build_record(adapter, carrier, group_scale, operators, depth, frame, *, launches, count, seed, relation_rays=4096,
                 spatial_per_node=64, to_cpu=True, boundary=None, floor=0.05, population=None):
    """Camera-independent training record of the adapter's current configuration (tensors on the CPU for saving,
    or left on the device for online training). boundary: patches [m] of media and dielectrics, whose target is the
    incident state. floor: share of the mean patch's target added to every patch's Eq. 20 normaliser. population: about so many
    packets of equal light carry every order of the target (coflo.physical.tracing.trace_light)."""
    t0 = time.time()
    F, open_fraction = form_factors(adapter, carrier, relation_rays, seed + 1)
    geo = PatchGeometry(carrier, F, open_fraction, patch_response_features(carrier, group_scale, operators), frame)
    spatial = SpatialWeights(carrier, 7, 5, group_scale, per_node=spatial_per_node, seed=seed + 2)
    t1 = time.time()
    s = probe_states(adapter, carrier, {"s": FunctionalField(carrier, 7, 7)}, depth, count, launches, seed + 3)["s"]
    per = s.lattice.per
    v = s.values.view(carrier.NP, carrier.NB, per, 3)
    moments = torch.einsum("rn,pbnc->pbrc", bin_moment_basis(7, 7, carrier.device), v.to(torch.float32))
    del s, v
    t2 = time.time()
    fields, only = {"Yg": FunctionalField(carrier, 5, 11)}, None
    if boundary is not None:
        fields["Eg"], only = FunctionalField(carrier, 7, 7), {"Eg": torch.unique(carrier.patch_surface[boundary])}
    fields = probe_states(adapter, carrier, fields, depth, count, launches, seed + 4, population=population, only=only)
    target = fields["Yg"]
    tv = target.values.view(carrier.NP, carrier.NB, -1, 3)
    base_of = lambda v: floor * v.mean(dim=(0, 1, 2), keepdim=True)
    den = tv.mean(dim=(1, 2), keepdim=True) + base_of(tv)
    move = (lambda x: x.cpu()) if to_cpu else (lambda x: x)
    extra = {}
    if boundary is not None:
        field = fields.pop("Eg")
        ev = field.values.view(carrier.NP, carrier.NB, -1, 3)
        mean = ev.mean(dim=(0, 1, 2), keepdim=True) + field.elsewhere / ev[..., 0].numel()      # of all patches, also those the state leaves out
        stored, unit = _stored(ev[boundary], mean.mean())
        extra["boundary"] = dict(patches=move(boundary), target=move(stored), unit=unit,
                                 den=move((ev[boundary].mean(dim=(1, 2), keepdim=True) + floor * mean).to(torch.float32)),
                                 base=move((floor * mean).to(torch.float32)))
        del ev, stored, field
    stored, unit = _stored(tv, tv.mean())
    t3 = time.time()
    geometry = geo.to_dict() if to_cpu else geo.raw()
    return dict(geometry=geometry, spatial={g: (move(p), move(W)) for g, (p, W) in spatial.groups.items()},
                moments=move(moments), target=move(stored), unit=unit, den=move(den.to(torch.float32)),
                base=move(base_of(tv).to(torch.float32)), **extra,
                info=dict(depth=depth, launches=launches, count=count, population=population, seed=seed, relation_rays=relation_rays, floor=floor,
                          patches=carrier.NP, target_total=target.total().tolist(),
                          seconds=dict(relations=t1 - t0, source=t2 - t1, target=t3 - t2)))


class _Spatial:
    def __init__(self, groups, s_out=5):
        self.groups, self.s_out = groups, s_out


class _Blocks:
    """The blocks of a LayoutSpatial, read from a file."""

    def __init__(self, blocks, device):
        self.blocks = [tuple(x.to(device) if torch.is_tensor(x) else x for x in b) for b in blocks]


def portable(d):
    """A build_layout_record dict as CPU tensors for torch.save. The layout (it holds the carrier) is left out and named by
    its lattice sizes; Record(path, layout=...) takes it back and compares them."""
    cpu = lambda x: {k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else [cpu(v) for v in x] if isinstance(x, (list, tuple)) \
        else x.cpu() if torch.is_tensor(x) else x
    g = d["geometry"]
    geometry = dict(cpu({k: v for k, v in g.items() if k != "F"}), F=g["F"].cpu())
    return dict(cpu({k: v for k, v in d.items() if k not in ("geometry", "layout", "spatial")}), geometry=geometry,
                sizes=d["layout"].sizes().cpu(), spatial=cpu(d["spatial"].blocks))


def _saved_floor(d, layout, device):
    """The floor of the normaliser of a record saved without it (before there was a choice of normaliser), from the total light of its
    target and the floor's share that its info names; None when they are missing."""
    info, P = d["info"], d["den"].shape[0]
    if "target_total" not in info or "floor" not in info:
        return None
    rest = torch.as_tensor(info["target_total"], dtype=torch.float64) * info["floor"] / P          # the mean patch's, per channel
    if layout is None:
        return (rest / math.prod(d["target"].shape[1:3])).to(torch.float32).view(1, 1, 1, 3).to(device)
    nodes = (layout.outgoing.per() * d["geometry"]["bin_local"].shape[0]).to(torch.float64).cpu()
    return (rest / nodes[:, None]).to(torch.float32).to(device)


class Record:
    """A training record on the device (from a saved file or an in-memory build_record dict)."""

    def __init__(self, source, device="cuda", layout=None, floor=None):
        """layout: the state layout of a record saved with portable(). floor: that of the training, when the record was built with another."""
        d = source if isinstance(source, dict) else torch.load(source, map_location="cpu", weights_only=False)
        self.path = None if isinstance(source, dict) else str(source)
        if "sizes" in d:
            if layout is None or not torch.equal(layout.sizes().cpu(), d["sizes"]):
                raise ValueError("The record was built on another state layout")
            d = dict(d, layout=layout, spatial=_Blocks(d["spatial"], device), target=[b.to(device) for b in d["target"]])
        self.geo = PatchGeometry.from_dict(d["geometry"], device)
        self.layout = d.get("layout")
        self.moments = d["moments"].to(device)
        self.den = d["den"].to(device)
        self.base = d["base"].to(device) if d.get("base") is not None else _saved_floor(d, self.layout, device)
        self.info = d["info"]
        self._sums = None
        self.unit = d.get("unit", 1.)                                 # records before the unit: 1
        if self.layout is not None:                                   # state layout: device record, block targets
            self.spatial, self.target = d["spatial"], d["target"]
        else:
            self.spatial = _Spatial({g: (p.to(device), W.to(device)) for g, (p, W) in d["spatial"].items()})
            self.target = d["target"].to(device)
        self.boundary = None
        if d.get("boundary") is not None:
            self.boundary = {k: v.to(device) if torch.is_tensor(v) else v for k, v in d["boundary"].items()}
            self.boundary["row"] = torch.full((self.geo.P,), -1, dtype=torch.long, device=device)
            self.boundary["row"][self.boundary["patches"]] = torch.arange(len(self.boundary["patches"]), device=device)
            if self.boundary.get("base") is None:       # one floor for all boundary patches: the normaliser less the mean target
                mean = torch.cat([b.to(torch.float32).mean(dim=(1, 2), keepdim=True) for b in self.boundary["target"].split(256)])
                self.boundary["base"] = (self.boundary["den"] - mean * self.boundary.get("unit", 1.)).median(0, keepdim=True).values.clamp_min(0.)
        if floor is not None and floor != self.info.get("floor", floor):
            self.set_floor(floor)

    def set_floor(self, floor):
        """The normaliser with another share of the mean patch's target than the one the record was built with (info["floor"])."""
        ratio, self._sums = floor / self.info["floor"], None
        move = lambda den, base: (den + (ratio - 1.) * base, ratio * base)
        self.den, self.base = move(self.den, self.base)
        if self.boundary is not None:
            self.boundary["den"], self.boundary["base"] = move(self.boundary["den"], self.boundary["base"])
        self.info = dict(self.info, floor=floor)

    def rows(self, patches):
        """Target rows of the patches [n, NB, per, 3] (dense states)."""
        return self.target[patches].to(torch.float32) * self.unit

    def target_total(self):
        if self.layout is None:
            return float(self.target.to(torch.float32).sum()) * self.unit
        return float(sum(_block_sums(b)[0].sum() for b in self.target)) * self.unit

    def block_rows(self, k, local):
        """Target rows [n, NB, per, 3] of lattice class k (state layouts)."""
        return take_rows(self.target[k], local).to(torch.float32) * self.unit

    def bins(self):
        """(target [P, NB, 3], normaliser, its floor) as fluxes per direction bin: the node sums of Yg, on boundary patches of their incident
        state, and den and base times the nodes of a bin. Formed once per record."""
        return self.sums()[:3]

    def places(self):
        """(target [P, S, 3], normaliser, its floor) as fluxes per place node of a patch, summed over all directions; S: see place_nodes, a
        patch with fewer nodes has zeros at the end."""
        return self.sums()[3:]

    def sums(self):
        """bins() and places() in one tuple, from one pass over the target."""
        if self._sums is None:
            P, NB, dev = self.geo.P, self.geo.NB, self.den.device
            S = place_nodes(self)
            bins, places = torch.zeros(P, NB, 3, device=dev), torch.zeros(P, int(S.max()), 3, device=dev)

            def add(at, block, unit, nodes):
                """The rows [m, NB, nodes a^2, 3] of a block as sums of the patches at."""
                for rows, b in zip(at.split(256), block.split(256)):
                    b = b.to(dev, torch.float32).unflatten(2, (nodes, -1)) * unit
                    bins[rows], places[rows, :nodes] = b.sum((2, 3)), b.sum((1, 3))

            if self.layout is None:
                per = torch.full((P,), self.target.shape[2], device=dev)
                add(torch.arange(P, device=dev), self.target, self.unit, int(S[0]))
            else:
                lattices = self.layout.outgoing
                per = lattices.per()
                for members, (s, _), block in zip(lattices.members, lattices.sizes, self.target):
                    add(members, block, self.unit, s * s)
            one = lambda x, n: x.reshape(-1, 1, 3).expand(P, 1, 3) * n[:, None, None]
            den, base = self.den, self.base
            if self.boundary is not None:                       # there the incident state is compared, with its own normaliser per node
                b, at = self.boundary, self.boundary["patches"]
                bins[at], places[at], per = 0., 0., per.index_fill(0, at, b["target"].shape[2])
                add(at, b["target"], b.get("unit", 1.), int(S[at[0]]))
                put = lambda x, y: x.reshape(-1, 1, 3).expand(P, 1, 3).index_copy(0, at, y.reshape(-1, 1, 3).expand(len(at), 1, 3))
                den, base = put(den, b["den"]), None if base is None else put(base, b["base"])
            both = lambda n: (one(den, n), None if base is None else one(base, n))
            self._sums = (bins, *both(per), places, *both(per * NB / S))
        return self._sums

    def pool(self, pools, configuration, sample):
        """bins() and places() become the mean over the records of the configuration so far. pools: {configuration: (samples, sums of their
        sums())}, which this record joins unless its sample (records of the same packets have the same one) is there already."""
        samples, total = pools.get(configuration, (frozenset(), None))
        if sample not in samples:
            own = self.sums()
            samples, total = samples | {sample}, own if total is None else tuple(None if a is None else a + b for a, b in zip(total, own))
            pools[configuration] = samples, total
        self._sums = tuple(None if x is None else x / len(samples) for x in total)

    def elements(self):
        return self.target.numel() if self.layout is None else sum(b.numel() for b in self.target)

    def keep_on_host(self):
        """Moves the target of a state-layout record, by far its largest part, to host memory; its rows are then copied to the device
        as they are read. For a record that outlives others (validation)."""
        self.target = [b.cpu() for b in self.target]
        if self.boundary is not None:
            self.boundary["target"] = self.boundary["target"].cpu()
        return self


class CellRecord:
    """A training record of a RelationGenerator: geo (CellGeometry), source [P, cells, 3] and target [P, D, 3] as fluxes (the
    state the generator starts from per cell, the target Yg per direction cell of every patch), den [P, 1, 3] the Eq. 20
    normaliser: the patch's mean target per direction cell plus ``floor`` times the mean patch's."""

    boundary = layout = None

    def __init__(self, geo, source, target, floor, info=None):
        self.geo, self.source, self.target, self.info = geo, source, target, dict(info or {}, floor=floor)
        mean = target.mean(1, keepdim=True)
        self.base = floor * mean.mean(0, keepdim=True)
        self.den = (mean + self.base).clamp_min(1e-30)


class CellRecords:
    """Builds the records of a RelationGenerator online, like OnlineRecords: every visit traces a fresh source state and a fresh
    target. The geometry of a configuration (relation and responses on cells) is built once and shared by its records
    (static=True) or built for every visit. configure(index) -> (adapter, carrier, group_scale); layout(carrier) -> StateLayout;
    start: the state the generator reads (RelationGenerator.start)."""

    def __init__(self, configure, count, operators, depth, cells, *, launches, packets, seed, layout, relation_rays=4096,
                 spatial_per_node=64, static=False, floor=.5, start="s"):
        self.configure, self.count, self.operators, self.depth, self.cells, self.start = configure, count, operators, depth, cells, start
        self.launches, self.packets, self.seed, self.layout = launches, packets, seed, layout
        self.relation_rays, self.spatial_per_node, self.static, self.floor = relation_rays, spatial_per_node, static, floor
        self._geometry = {}

    def __len__(self):
        return self.count

    def geometry(self, index, seed):
        adapter, carrier, group_scale = self.configure(index)
        layout = self.layout(carrier)
        return CellGeometry.build(adapter, carrier, self.operators,
                                  LayoutSpatial(layout, group_scale, per_node=self.spatial_per_node, seed=seed + 2), layout,
                                  self.cells(carrier), rays=self.relation_rays, seed=seed + 1)

    def load(self, index, visit, device="cuda"):
        t0 = time.time()
        if self.static:
            if index not in self._geometry:
                self._geometry[index] = self.geometry(index, self.seed + 500 * (index + 1))
            geo = self._geometry[index]
        else:
            geo = self.geometry(index, self.seed + 1000 * (visit + 2))
        t1 = time.time()
        clear_for_tracing(self.operators)
        adapter, carrier, _ = self.configure(index)
        seed = self.seed + 1000 * (visit + 2)
        source = probe_states(adapter, carrier, {self.start: CellField(carrier, geo.cells)}, self.depth, self.packets, self.launches,
                              seed + 3)[self.start]
        whole = type(geo.cells)(carrier.NB, 1, geo.cells.angle)
        target = probe_states(adapter, carrier, dict(Yg=CellField(carrier, whole)), self.depth, self.packets, self.launches, seed + 4)["Yg"]
        return CellRecord(geo, source.flux(), target.flux(), self.floor,
                          dict(index=index, visit=visit, depth=self.depth, launches=self.launches, count=self.packets, seed=seed,
                               start=self.start, relation_rays=self.relation_rays, patches=carrier.NP, target_total=target.total().tolist(),
                               seconds=dict(relations=t1 - t0, states=time.time() - t1)))


def cell_loss(model, record, kind="target", light=None):
    """Eq. 20 over all patches and direction cells of a CellRecord (kind: see NORMALISERS; light: see chunk_loss)."""
    _, pred = model.outgoing(record.geo, record.source)
    _note(light, pred, record.target)
    return (((pred - record.target) / error_scale(kind, record.den, record.base, pred.mean(1, keepdim=True))) ** 2).mean()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def latent_state(model, record):
    """(tokens, receiver latents) of every patch for the record's source state: the part of a prediction that all receiver patches
    share. An evaluation in chunks of receivers builds it once (state= below); a training step builds its own."""
    t = model.tokens(record.geo)
    return t, model.receiver_latent(t, model.sender_latent(t, record.geo, record.moments))


def predict_rows(model, record, operators, patches, medium=None, state=None):
    """S E on the given receiver patches [n, NB, per_out, 3] (differentiable). medium = (MediumOperator, Bm) adds the
    medium boundary's response, which is nonlocal: it reads E on every medium patch. state: a latent_state of this model and record."""
    geo = record.geo
    t, z = latent_state(model, record) if state is None else state
    e = model.decode(t, geo, z, patches)
    n, nb = len(patches), geo.NB
    pred = response_rows(e.view(n, nb, 49, 49, 3), patches, operators, record.spatial).reshape(n, nb, -1, 3)
    if medium is not None:
        op, Bm = medium
        pos = torch.full((geo.P,), -1, dtype=torch.long, device=patches.device)
        pos[op.patches] = torch.arange(len(op.patches), device=patches.device)
        where = pos[patches]
        sel = torch.nonzero(where >= 0)[:, 0]
        if len(sel):
            from ..transport.medium import scattered_rows
            out = scattered_rows(op, Bm, model.decode(t, geo, z, op.patches))
            pred = pred.index_add(0, sel, out[where[sel]])
    return pred


def _block_sums(block, rows=1024):
    """(RGB sum [3] float64, sum of squares) of a target block [n, NB, per, 3], a few rows at a time (the block may be
    a float16 host tensor of many GB)."""
    total = torch.zeros(3, dtype=torch.float64, device=block.device)
    square = 0.
    for r0 in range(0, block.shape[0], rows):
        b = block[r0:r0 + rows].to(torch.float32)
        total += b.sum(dim=(0, 1, 2)).to(torch.float64)
        square += float((b ** 2).sum())
    return total, square


def predict_blocks(model, record, operators, patches, state=None):
    """predict_rows on a state layout: [(rows of `patches`, S E [m, NB, per_out, 3], target block rows)] for the
    patches grouped by their (incident, outgoing) lattice classes. Patches without a surface response are left out."""
    geo, layout = record.geo, record.layout
    t, z = latent_state(model, record) if state is None else state
    lin, lout = layout.incident, layout.outgoing
    pair = lin.cls[patches] * len(lout.sizes) + lout.cls[patches]
    out = []
    for key in torch.unique(pair).tolist():
        rows = torch.nonzero(pair == key)[:, 0]
        sub = patches[rows]
        (s_in, a_in), (s_out, a_out) = lin.sizes[key // len(lout.sizes)], lout.sizes[key % len(lout.sizes)]
        e = model.decode(t, geo, z, sub, lattice=(s_in, a_in))
        pred = response_block(e.view(len(sub), geo.NB, s_in * s_in, a_in * a_in, 3), sub, operators, record.spatial, a_out)
        if pred is not None:
            out.append((rows, pred.reshape(len(sub), geo.NB, -1, 3), key % len(lout.sizes), lout.local[sub]))
    return out


def _floor_rows(record, patches):
    """The floor of the normaliser on a state layout, per patch and channel [n, 1, 1, 3]; None for a record that does not hold it."""
    return None if record.base is None else record.base[patches][:, None, None, :]


def _patch_errors(pred, target, den, base, kind):
    """[n] mean squared normalised error of every patch of a block [n, NB, per, 3]."""
    den = error_scale(kind, den, base, pred.mean(dim=(1, 2), keepdim=True))
    return (((pred - target) / den) ** 2).mean(dim=(1, 2, 3))


def _note(light, pred, target):
    """Adds the total light of a prediction and of its target to the list light (nothing without one)."""
    if light is not None:
        light.append(torch.stack((pred.detach().sum(), target.sum())).double())


def layout_loss(model, record, operators, patches, kind="target", light=None, state=None):
    """Eq. 20 on a state layout: the mean over the patches of each patch's mean squared normalised error (light, state: see chunk_loss)."""
    loss = 0.
    for rows, pred, k, local in predict_blocks(model, record, operators, patches, state):
        at, target = patches[rows], record.block_rows(k, local)
        _note(light, pred, target)
        loss = loss + _patch_errors(pred, target, record.den[at][:, None, None, :], _floor_rows(record, at), kind).sum()
    return loss / len(patches)


def boundary_blocks(model, record, operators, patches, state=None):
    """Records with boundary patches: [(patches, prediction, target, Eq. 20 normaliser, its floor, on boundary)] for the surface
    patches (S E against Yg) and the boundary patches (E against its physical counterpart) among `patches`."""
    row, out = record.boundary["row"][patches], []
    surface, border = patches[row < 0], patches[row >= 0]
    if len(surface) and record.layout is not None:
        for rows, pred, k, local in predict_blocks(model, record, operators, surface, state):
            at = surface[rows]
            out.append((at, pred, record.block_rows(k, local), record.den[at][:, None, None, :], _floor_rows(record, at), False))
    elif len(surface):
        out.append((surface, predict_rows(model, record, operators, surface, state=state), record.rows(surface), record.den[surface], record.base, False))
    if len(border):
        geo, r, base = record.geo, row[row >= 0], record.boundary.get("base")
        t, z = latent_state(model, record) if state is None else state
        out.append((border, model.decode(t, geo, z, border).view(len(border), geo.NB, -1, 3),
                    take_rows(record.boundary["target"], r).to(torch.float32) * record.boundary.get("unit", 1.), record.boundary["den"][r],
                    base if base is None or len(base) == 1 else base[r], True))
    return out


def place_nodes(record):
    """[P] place nodes s^2 of every patch in the state that is compared there: its outgoing lattice, on boundary patches the lattice of E."""
    P, dev = record.geo.P, record.geo.x.device
    if record.layout is not None:
        nodes = record.layout.sizes()[:, 2] ** 2
    else:
        nodes = torch.full((P,), next(iter(record.spatial.groups.values()))[1].shape[2], dtype=torch.long, device=dev)
    if record.boundary is not None:                             # (s, s) places and as many directions: the generator's own lattice
        nodes = nodes.index_fill(0, record.boundary["patches"], round(math.sqrt(record.boundary["target"].shape[2])))
    return nodes


class BinResponse:
    """The intrinsic responses with the nodes of every outgoing direction bin summed, applied to the mode coefficients of a GlobalGenerator.
    With T_g[o, (i, ai)] = sum_ao K_g[(o, ao), (i, ai)] and w_g[p, si] = sum_so W_g[p][so, si], the flux of S E in bin o of patch p is

      y[p, o] = sum_g sum_(i, ai) T_g[o, (i, ai)] sum_r coefficient[p, i, r] sum_si w_g[p, si] mode_r[si, ai]

    (every factor per colour channel): the sums of predict_rows and predict_blocks over the nodes of a bin, without a state on the way. The
    flux at a place node over all directions, y[p, so], has sum_o T_g[o, (i, ai)] in the place of T_g and W_g[p][so, si] in that of w_g. On
    boundary patches, where E itself is compared, y[p, b] = sum_r coefficient[p, b, r], since a mode sums to one, and y[p, si] =
    sum_r sum_b coefficient[p, b, r] sum_ai mode_r[si, ai].

    record: any record of the configuration; its spatial weights, state layout and boundary are used, not its light. parts: lists of patches that
    are computed together, by default all patches in their order; other: a BinResponse of the same configuration, whose summed operators are shared."""

    def __init__(self, record, operators, part=GlobalGenerator.SENDER_PATCHES, parts=None, other=None):
        P, NB, dev, layout = record.geo.P, record.geo.NB, record.geo.x.device, record.layout
        self.operators, self.parts = operators, torch.arange(P, device=dev).split(part) if parts is None else parts
        border = torch.zeros(P, dtype=torch.bool, device=dev)
        if record.boundary is not None:
            border[record.boundary["patches"]] = True
        self.S = int(place_nodes(record).max())
        self.T, self.units = ([], {}) if other is None else (other.T, other.units)
        units, found = self.units, []                           # found: (lattice, unit, patches, W [n, 3, s_out^2, s_in^2])
        root = lambda n: round(math.sqrt(n))
        blocks = record.spatial.blocks if layout is not None else [(g, p, W, root(W.shape[3]), None) for g, (p, W) in record.spatial.groups.items()]
        angular = None if layout is None else layout.sizes()[:, [1, 3]]
        for g, patches, W, s_in, _ in blocks:
            if g < 0:                                           # domain boundaries have no surface operator
                continue
            if layout is None:
                n_out, n_in = operators[g].shape[1:]
                pairs, nodes = [(root(n_in // NB), root(n_out // NB))], None
            else:
                nodes = angular[patches]
                pairs = [tuple(x) for x in torch.unique(nodes, dim=0).tolist()]
            for a_in, a_out in pairs:
                key = (g, a_in, a_out)
                if key not in units:
                    K = operators[g] if layout is None else operator_for(operators, g, a_in, a_out, NB)     # where it lies, no copy
                    K = K.dense() if isinstance(K, RotationOperator) else K
                    units[key] = len(self.T)
                    self.T.append(K.view(3, NB, a_out ** 2, NB * a_in ** 2).sum(2).to(dev))
                on = ~border[patches]
                if nodes is not None:
                    on = on & (nodes[:, 0] == a_in) & (nodes[:, 1] == a_out)
                if on.any():
                    found.append(((s_in, a_in), units[key], patches[on], W[on]))
        self.lattices = sorted({f[0] for f in found})
        self.blocks, self.border = [], []
        for patches in self.parts:
            place, rows = torch.full((P,), -1, dtype=torch.long, device=dev), []
            place[patches] = torch.arange(len(patches), device=dev)
            for lattice, unit, at, W in found:
                inside = place[at] >= 0
                if inside.any():
                    rows.append((lattice, unit, place[at[inside]], W[inside]))
            self.blocks.append(rows)
            self.border.append(torch.nonzero(border[patches])[:, 0])

    def modes(self, model):
        """{(s_in, a_in): the generator's modes on that lattice [R_out, s_in^2, a_in^2]}; None: on its own lattice."""
        return {None: model.modes().view(model.R_out, model.s ** 2, model.a ** 2),
                **{(s, a): model.modes((s, a)).view(model.R_out, s * s, a * a) for s, a in self.lattices}}

    def flux(self, model, t, geo, z, k, modes, places=False):
        """[n, NB, 3] flux per direction bin of the patches of part k (differentiable); places: also [n, S, 3], the flux per place node."""
        coef = model.coefficients(t, geo, z, self.parts[k])                                 # [n, NB, 3, R]
        out, at_places = coef.new_zeros(len(coef), geo.NB, 3), coef.new_zeros(len(coef), self.S, 3)
        padded = lambda y: nn.functional.pad(y, (0, 0, 0, self.S - y.shape[1]))
        for lattice, unit, rows, W in self.blocks[k]:
            c, mode, T = coef[rows], modes[lattice], self.T[unit]
            weight = torch.einsum("mcs,rsa->mcra", W.sum(2), mode)                          # reflected flux of a mode per angular node
            x = torch.einsum("mbcr,mcra->mcba", c, weight).flatten(2)                       # [m, 3, NB a_in^2]
            out = out.index_add(0, rows, torch.einsum("mci,coi->moc", x, T))
            if places:
                x = torch.einsum("mbcr,cba->mcra", c, T.sum(1).view(3, geo.NB, -1))         # flux that a mode's angular node sends out in all
                x = torch.einsum("mcra,rsa->mcs", x, mode)
                at_places = at_places.index_add(0, rows, padded(torch.einsum("mcos,mcs->moc", W, x)))
        rows = self.border[k]
        if len(rows):
            out = out.index_add(0, rows, coef[rows].sum(3))
            if places:
                at_places = at_places.index_add(0, rows, padded(torch.einsum("mcr,rs->msc", coef[rows].sum(1), modes[None].sum(2))))
        return (out, at_places) if places else out


def bin_response(record, operators):
    """The BinResponse of a record's configuration, built once for the records that share their spatial weights."""
    kept = getattr(record.spatial, "bin_response", None)
    if kept is None or kept.operators is not operators:
        kept = record.spatial.bin_response = BinResponse(record, operators)
    return kept


class StepShares:
    """Which patches the steps of a visit compare when not every step takes all of them (train(shares=(bright, turns))): every step the
    brightest ones, which hold the share `bright` of the record's light, and one of `turns` random groups of the others in turn, each of which
    counts `turns` times. Over `turns` steps the mean loss is that over all patches. The groups follow the seed of a visit."""

    def __init__(self, record, operators, bright, turns, seed, part=GlobalGenerator.SENDER_PATCHES):
        light = record.bins()[0].double().sum((1, 2))
        order = torch.argsort(light, descending=True, stable=True)
        held = torch.cumsum(light[order], 0)
        n = min(int((held < bright * held[-1]).sum()) + 1, len(order))
        first, rest = order[:n], order[n:]
        rest = rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(int(seed))).to(rest.device)]
        groups = [first.sort().values, *(rest[k::turns].sort().values for k in range(turns))]
        parts = [(k, p) for k, g in enumerate(groups) if len(g) for p in g.split(part)]
        self.response = BinResponse(record, operators, parts=[p for _, p in parts], other=bin_response(record, operators))
        self.of, self.turns, self.first = [k for k, _ in parts], turns, n

    def step(self, k):
        """[(part of the response, how often it counts)] of the k-th step."""
        return [(i, 1. if g == 0 else float(self.turns)) for i, g in enumerate(self.of) if g in (0, 1 + k % self.turns)]


def predict_bins(model, record, operators, state=None, places=False, response=None, which=None):
    """[(patches, flux of S E per direction bin [n, NB, 3])] of all patches, part by part; on boundary patches of E. places: (patches, (that,
    flux per place node [n, S, 3])). Under gradients a part is evaluated again in the backward pass, like the parts of the sender latents.
    response, which: a BinResponse on other parts, and the numbers of those that are wanted."""
    response = bin_response(record, operators) if response is None else response
    t, z = latent_state(model, record) if state is None else state
    modes = response.modes(model)
    for k in range(len(response.parts)) if which is None else which:
        patches = response.parts[k]
        if torch.is_grad_enabled() and len(response.parts) > 1:
            yield patches, recompute(response.flux, model, t, record.geo, z, k, modes, places, use_reentrant=False)
        else:
            yield patches, response.flux(model, t, record.geo, z, k, modes, places)


def _sum_errors(pred, sums, at, kind, nodes=None, mean=None):
    """[n] mean squared normalised error of the patches at, from their fluxes pred [n, N, 3] per bin or per place. sums: (target, normaliser,
    floor) of all patches. nodes [n]: how many of the N entries a patch has. mean [3]: the light of the mean patch; with it every patch counts by
    its light, which is what its error is divided by, summed over its entries."""
    target, den, base = sums
    nodes = (torch.full((len(pred),), pred.shape[1], device=pred.device) if nodes is None else nodes)[:, None, None]
    scale = error_scale(kind, den[at], None if base is None else base[at], pred.sum(1, keepdim=True) / nodes)
    error = ((pred - target[at]) / scale) ** 2
    if mean is not None:
        error = error * (scale * nodes / mean.clamp_min(1e-30))
    return error.sum(dim=(1, 2)) / (3 * nodes[:, 0, 0])


def bin_loss(model, record, operators, kind="target", light=None, state=None, places=False, by_light=False, shares=None, k=0):
    """The training loss over every patch, per direction bin instead of per node: the mean over the patches of the mean squared error of
    their fluxes per bin over the same normaliser (kind, light, state: see chunk_loss). places: adds the same of their fluxes per place node.
    by_light: every patch counts by its light (module text). shares: the StepShares of the visit; the loss of its k-th step, and light with the
    same weights."""
    loss, nodes = 0., place_nodes(record) if places else None
    mean = record.bins()[0].sum(1).mean(0) if by_light else None
    parts = [(None, 1.)] * len(bin_response(record, operators).parts) if shares is None else shares.step(k)
    response, which = (None, None) if shares is None else (shares.response, [i for i, _ in parts])
    for (_, weight), (at, pred) in zip(parts, predict_bins(model, record, operators, state, places, response, which)):
        pred, *more = pred if places else (pred,)
        _note(light, weight * pred.detach(), weight * record.bins()[0][at])
        loss = loss + weight * _sum_errors(pred, record.bins(), at, kind, None, mean).sum()
        if places:
            loss = loss + weight * _sum_errors(more[0], record.places(), at, kind, nodes[at], mean).sum()
    return loss / record.geo.P


def chunk_loss(model, record, operators, patches, medium=None, kind="target", light=None, state=None):
    """The training loss on the receiver patches (kind: see NORMALISERS). light: a list that takes the total light of the
    predictions and of their targets, pairs [2] in float64 (a training that goes dark shows there, not in the loss). state: a latent_state
    of this model and record that the step has already."""
    if isinstance(record, CellRecord):                  # all patches in every step
        return cell_loss(model, record, kind, light)
    if record.boundary is not None:
        loss = 0.
        for _, p, y, den, base, _ in boundary_blocks(model, record, operators, patches, state):
            _note(light, p, y)
            loss = loss + _patch_errors(p, y, den, base, kind).sum()
        return loss / len(patches)
    if record.layout is not None:
        if medium is not None:
            raise NotImplementedError("Medium operators are not supported on a state layout")
        return layout_loss(model, record, operators, patches, kind, light, state)
    pred, target = predict_rows(model, record, operators, patches, medium, state), record.rows(patches)
    _note(light, pred, target)
    den = error_scale(kind, record.den[patches], record.base, pred.mean(dim=(1, 2), keepdim=True))
    return (((pred - target) / den) ** 2).mean()


class FileRecords:
    """Records saved with torch.save(build_record(...)), or torch.save(portable(build_layout_record(...))) and their layout. floor: see Record.
    same: all files are records of one configuration, with packets of their own. reach: (what the places of the patches see, carrier), given to the
    geometry of every record, whose file does not hold it (PatchGeometry.with_reach)."""

    def __init__(self, paths, layout=None, floor=None, same=False, reach=None):
        self.paths, self.layout, self.floor, self.same, self.reach = [str(p) for p in paths], layout, floor, same, reach

    def __len__(self):
        return len(self.paths)

    def load(self, index, visit, device="cuda"):
        record = Record(self.paths[index], device, self.layout, self.floor)
        if self.reach is not None:
            record.geo.with_reach(*self.reach)
        return record

    def sample(self, index, visit):
        """(configuration, sample) of a visit for Record.pool: a file is the same sample at every visit."""
        return 0 if self.same else index, index

    def describe(self):
        return [dict(path=p, sha256=sha256(p)) for p in self.paths]


def clear_for_tracing(operators):
    """Operators that live in host memory (OperatorStore) leave copies on the device, up to 4 GB; they are given back before a record
    is traced and staged again by the next step that needs them."""
    if hasattr(operators, "release"):
        operators.release()
    release_device_memory()


class OnlineRecords:
    """Builds each visit's record from its configuration: fresh light-tracing seeds per visit, so every visit sees an
    independent unbiased target estimate and nothing is stored.

    configure(index) -> (adapter, carrier, group_scale) builds configuration `index` (scene adapter, its carrier and
    the material-group callable); the experiment supplies it, the framework never builds scenes. medium(adapter,
    carrier) -> (MediumOperator, Bm) builds the medium term of that configuration (its boundary addresses depend on
    the configuration's carrier); it is attached to the record and used in place of train()'s fixed medium."""

    def __init__(self, configure, count, operators, depth, frame, *, launches, packets, seed, relation_rays=4096,
                 medium=None, layout=None, features=None, static=False, relations=None, boundary=None, floor=0.05, population=None):
        """layout(carrier) -> StateLayout puts the records on a state layout (features: the response descriptors
        {group: [16]} of the groups' reference operators). static: the configurations do not change between visits,
        so each configuration's layout_relations are built once (seed of the source, not of a visit) and shared by
        its records; the source state and the target are still fresh per visit. State layouts only. relations:
        {index: layout_relations} that exist already, for static configurations that several sources share.
        boundary(carrier) -> patches of media and dielectrics, floor and population: see build_record."""
        self.boundary, self.floor, self.population = boundary, floor, population
        self.configure, self.count, self.operators, self.depth, self.frame = configure, count, operators, depth, frame
        self.launches, self.packets, self.seed, self.relation_rays = launches, packets, seed, relation_rays
        self.medium, self.layout, self.features = medium, layout, features
        self.static, self._relations = static or relations is not None, {} if relations is None else relations

    def __len__(self):
        return self.count

    def load(self, index, visit, device="cuda"):
        clear_for_tracing(self.operators)
        adapter, carrier, group_scale = self.configure(index)
        if self.layout is not None:
            layout, relations = self.layout(carrier), None
            if self.static:
                if index not in self._relations:
                    self._relations[index] = layout_relations(adapter, carrier, group_scale, self.operators, self.frame, layout,
                                                              seed=self.seed + 500 * (index + 1),
                                                              relation_rays=self.relation_rays, features=self.features)
                relations = self._relations[index]
            d = build_layout_record(adapter, carrier, group_scale, self.operators, self.depth, self.frame,
                                    layout, launches=self.launches, count=self.packets,
                                    seed=self.seed + 1000 * (visit + 2), relation_rays=self.relation_rays,
                                    features=self.features, relations=relations, floor=self.floor, population=self.population,
                                    boundary=None if self.boundary is None else self.boundary(carrier))
            record = Record(d, device)
            record.info = dict(d["info"], index=index, visit=visit)
            return record
        d = build_record(adapter, carrier, group_scale, self.operators, self.depth, self.frame, launches=self.launches,
                         count=self.packets, seed=self.seed + 1000 * (visit + 2),
                         relation_rays=self.relation_rays, to_cpu=False, floor=self.floor, population=self.population,
                         boundary=None if self.boundary is None else self.boundary(carrier))
        record = Record(d, device)
        record.info = dict(d["info"], index=index, visit=visit)
        if self.medium is not None:
            record.medium = self.medium(adapter, carrier)
        return record


def _medium(record, medium):
    return getattr(record, "medium", None) or medium


def train(model, records, operators, *, steps, seed, chunk=48, steps_per_record=32, lr=1e-3, lr_final=1e-5,
          warmup=500, clip=10.0, log=None, checkpoint=None, checkpoint_every=2000, meta=None, medium=None,
          on_checkpoint=None, checkpoint_state=None, resume=False, on_resume=None, stop_after_checkpoint=None,
          normaliser="target", every_patch=False, places=False, by_light=False, shares=None, device="cuda"):
    """Adam with warm-up and cosine decay (prior scalar ECRO schedule).

    records: a record source with __len__ and load(index, visit) -> Record (FileRecords, or an online source that
    builds each visit's record with fresh target noise). Configurations are visited in a seeded random order,
    steps_per_record steps per visit, one record resident on the device. chunk: receiver patches per step (not used
    for a CellRecord, whose steps compare all patches). A record's own medium term (record.medium) takes the place of
    medium. normaliser: what the squared error is divided by, one of NORMALISERS (module text). every_patch: adds the loss over all
    patches per direction bin, against the mean of the configuration's records so far, and weights the chunk's with sqrt(chunk / patches)
    (module text; no medium); places: and per place node of the patches. With every_patch the chunk may be 0: a step then compares the fluxes of
    all patches and no single nodes; by_light (such steps only): every patch counts by its light instead of all alike. shares (with by_light):
    (bright, turns), see StepShares: every step takes the patches that hold the share `bright` of the light and one of `turns` groups of the
    others in turn. A source whose visits do not all bring packets of their own says so with sample(index, visit) (FileRecords).
    on_checkpoint(model, step) runs at every checkpoint (validation, selection) before the checkpoint is
    written; checkpoint_state() -> object is stored with it.

    The checkpoint holds the full training state (weights, optimiser, random generators, position in the visit
    order, history). resume=True continues from an existing checkpoint whose settings match and hands its stored
    checkpoint_state to on_resume(state) before training continues. A resumed run takes the same
    visit order, patch draws and schedule as an uninterrupted one; the record of an interrupted visit is rebuilt
    with its own (index, visit) seed. stop_after_checkpoint(step) -> bool ends the call right after a checkpoint is
    written (the returned history then ends before steps; a later resume continues)."""
    if places and not every_patch:
        raise ValueError("places belongs to the loss over every patch")
    if chunk == 0 and not every_patch:
        raise ValueError("Without a chunk only the loss over every patch is left")
    if by_light and not (every_patch and chunk == 0):
        raise ValueError("by_light belongs to steps that compare the fluxes of every patch and nothing else (every_patch, chunk 0)")
    if shares and not by_light:
        raise ValueError("shares leaves out patches that count little: it needs by_light")
    shares = [float(shares[0]), int(shares[1])] if shares else None
    gen = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    meta = dict(meta or {}, seed=seed, steps=steps, chunk=chunk, steps_per_record=steps_per_record, lr=lr,
                lr_final=lr_final, warmup=warmup, clip=clip, normaliser=normaliser, every_patch=every_patch, places=places, by_light=by_light, shares=shares)
    settings = ("seed", "steps", "chunk", "steps_per_record", "lr", "lr_final", "warmup", "clip", "normaliser", "every_patch", "places", "by_light", "shares")
    before = dict(normaliser="target", every_patch=False, places=False, by_light=False, shares=None)        # checkpoints from before these choices

    def rate(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        x = (step - warmup) / max(1, steps - warmup)
        return lr_final + .5 * (lr - lr_final) * (1 + math.cos(math.pi * x))

    history, record, step, visit = [], None, 0, 0
    order, pos, k0 = None, 0, 0                       # visit order of the current pass, its position, next step in visit
    pools, sample = {}, getattr(records, "sample", lambda index, visit: (index, visit))
    if resume and checkpoint is not None and Path(checkpoint).exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        run = ck.get("resume")
        if run is None or any(ck["meta"].get(k, before.get(k)) != meta[k] for k in settings):
            raise ValueError(f"{checkpoint} is not a resumable checkpoint of these settings")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(run["optimizer"])
        gen.set_state(run["generator"])
        torch.set_rng_state(run["torch_rng"])
        step, visit, order, pos, k0, history = run["step"], run["visit"], run["order"], run["pos"], run["k"], run["history"]
        pools = {c: (samples, tuple(x if x is None else x.to(device) for x in sums)) for c, (samples, sums) in run.get("pools", {}).items()}
        if on_resume is not None:
            on_resume(run.get("state"))
        if log is not None:
            log(dict(event="resumed", step=step, visit=visit, position=pos, k=k0))
    elif not bool(model.scale_ready):
        first = records.load(0, -1, device)
        initialise_scale(model, first, operators, _medium(first, medium))
        del first
        release_device_memory()

    def write_checkpoint(next_pos, next_k):
        run = dict(optimizer=opt.state_dict(), generator=gen.get_state(), torch_rng=torch.get_rng_state(), step=step,
                   visit=visit, order=order, pos=next_pos, k=next_k, history=history,
                   pools={c: (samples, tuple(x if x is None else x.cpu() for x in sums)) for c, (samples, sums) in pools.items()},
                   state=checkpoint_state() if checkpoint_state is not None else None)
        path = Path(checkpoint)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(state=model.state_dict(), config=model.config, meta=dict(meta, step=step), resume=run), tmp)
        tmp.replace(path)

    t0 = time.time() - (history[-1]["seconds"] if history else 0.)
    while step < steps:
        if order is None or pos >= len(order):
            order, pos = torch.randperm(len(records), generator=gen).tolist(), 0
        idx = order[pos]
        record = turn = loss = light = more = None   # turn holds the responses of the last record
        release_device_memory()
        if k0 == 0:
            visit += 1                                # a resumed, interrupted visit was counted when it began
        t_load = time.time()
        record = records.load(idx, visit - 1, device)
        if every_patch and not isinstance(record, CellRecord):
            record.pool(pools, *sample(idx, visit - 1))
        turn = StepShares(record, operators, *shares, seed=1000003 * int(seed) + visit) if shares else None
        t_load = time.time() - t_load
        P = record.geo.P
        for k in range(k0, steps_per_record):
            if step >= steps:
                break
            for group in opt.param_groups:
                group["lr"] = rate(step)
            patches = None if isinstance(record, CellRecord) else torch.randperm(P, generator=gen)[:chunk].to(device)
            light, more = [], {}
            if every_patch and patches is not None:
                if _medium(record, medium) is not None:
                    raise NotImplementedError("The loss over every patch knows the surfaces' responses only")
                state = latent_state(model, record)
                loss = bin_loss(model, record, operators, normaliser, light, state, places, by_light, turn, k)
                more = dict(bin_loss=float(loss.detach()))
                if chunk:
                    loss = loss + math.sqrt(min(1., chunk / P)) * chunk_loss(model, record, operators, patches, None, normaliser, None, state)
                del state
            else:
                loss = chunk_loss(model, record, operators, patches, _medium(record, medium), normaliser, light)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            if not math.isfinite(gnorm):                        # the step would turn every weight into NaN, and the training would go on for hours
                raise FloatingPointError(f"step {step}: gradient norm {gnorm}, loss {float(loss.detach())}; the weights are those of the step before")
            opt.step()
            predicted, traced = torch.stack(light).sum(0).tolist() if light else (0., 0.)
            history.append(dict(step=step, config=idx, visit=visit - 1, loss=float(loss.detach()), grad_norm=gnorm,
                                predicted=predicted, traced=traced,
                                lr=rate(step), seconds=time.time() - t0, load_seconds=t_load if k == k0 else 0., **more))
            if log is not None and (step % 100 == 0 or step == steps - 1):
                log(history[-1])
            step += 1
            if checkpoint is not None and step % checkpoint_every == 0:
                if on_checkpoint is not None:
                    on_checkpoint(model, step)
                write_checkpoint(*((pos, k + 1) if k + 1 < steps_per_record else (pos + 1, 0)))
                if stop_after_checkpoint is not None and step < steps and stop_after_checkpoint(step):
                    return history
        pos, k0 = pos + 1, 0
    if checkpoint is not None and step % checkpoint_every != 0:
        if on_checkpoint is not None:
            on_checkpoint(model, step)
        write_checkpoint(pos, 0)
    return history


@torch.no_grad()
def initialise_scale(model, record, operators, medium=None, chunk=64):
    """Set the output scale so that S E of the untrained model carries the target's total flux on a chunk."""
    if record.layout is not None and record.boundary is None:   # every patch: a layout's first patches may be slivers without flux
        got, state = 0., latent_state(model, record)
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.den.device)
            got += sum(float(pred.sum()) for _, pred, _, _ in predict_blocks(model, record, operators, patches, state))
        model.log_scale.add_(math.log(max(record.target_total() / max(got, 1e-30), 1e-30)))
        model.scale_ready.fill_(True)
        return
    if record.boundary is not None:         # every patch: a scene's first patches may be dark or without a response
        got, want, state = 0., 0., latent_state(model, record)
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.den.device)
            for _, p, y, _, _, on_boundary in boundary_blocks(model, record, operators, patches, state):
                if not on_boundary:
                    got, want = got + float(p.sum()), want + float(y.sum())
        model.log_scale.add_(math.log(max(want / max(got, 1e-30), 1e-30)))
        model.scale_ready.fill_(True)
        return
    patches = torch.arange(min(chunk, record.geo.P), device=record.target.device)
    pred = predict_rows(model, record, operators, patches, medium)
    ratio = float(record.rows(patches).sum()) / max(float(pred.sum()), 1e-30)
    model.log_scale.add_(math.log(max(ratio, 1e-30)))
    model.scale_ready.fill_(True)


def save(model, path, meta):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(state=model.state_dict(), config=model.config, meta=meta), tmp)
    tmp.replace(path)


def load(path, device="cuda"):
    d = torch.load(path, map_location="cpu", weights_only=False)
    model = (RelationGenerator if "prior" in d["config"] else GlobalGenerator)(**d["config"])
    model.load_state_dict(d["state"])
    return model.to(device).eval(), d["meta"]


@torch.no_grad()
def global_incident(model, geo, source, chunk=64):
    """Production application: the learned incident Global state E as a FunctionalField (7, 7) for all patches.
    For a PersistentGenerator, geo is (LocalGeometry, relation); the relation's entries must be ordered by receiver
    (a link relation built with ordered=True). For a RelationGenerator, geo is a CellGeometry and source the state it starts
    from (model.start: the source state s, or E1 = C S s)."""
    carrier = source.carrier
    from ..transport.persistent_generator import PersistentGenerator
    if isinstance(model, RelationGenerator):                    # the light of the whole scene is carried once
        return model.deposit(geo, model.aggregate(geo, model.source(source, geo)), source.clone_empty())
    if source.lattices is not None or getattr(source, "streamed", False):
        if isinstance(model, PersistentGenerator):
            raise NotImplementedError("a PersistentGenerator on a state layout")
        # state layout: E on the source's incident lattices, class by class (written to the host for a host state)
        out = source.clone_empty()
        t = model.tokens(geo)
        z = model.receiver_latent(t, model.sender_latent(t, geo, model.field_moments(source)))
        for part in out.parts:
            s, a = part.lattice.sizes[0], part.lattice.sizes[2]
            view = part.values.view(part.count, geo.NB, part.lattice.per, 3)
            members = part.patches if part.patches is not None else torch.arange(part.count, device=carrier.device)
            step = max(1, chunk * model.per // part.lattice.per)
            for p0 in range(0, part.count, step):
                view[p0:p0 + step] = model.decode(t, geo, z, members[p0:p0 + step], lattice=(s, a)).to(view.dtype).to(view.device)
        return out
    out = FunctionalField(carrier, model.s, model.a)
    if isinstance(model, PersistentGenerator):
        local, relation = geo
        with torch.no_grad():
            f = model.factors(local)
            O = model.outgoing(f, local, relation, model.moments(source.values, local.P, local.NB))
            view = out.values.view(local.P, local.NB, model.per, 3)
            for patches in torch.arange(local.P, device=out.values.device).split(chunk):
                view[patches] = model.decode(f, local, relation, O, patches).to(view.dtype)
        return out
    moments = model.moments(source.values, geo.P, geo.NB)
    t = model.tokens(geo)
    z = model.receiver_latent(t, model.sender_latent(t, geo, moments))
    view = out.values.view(geo.P, geo.NB, model.per, 3)
    for p0 in range(0, geo.P, chunk):
        patches = torch.arange(p0, min(p0 + chunk, geo.P), device=out.values.device)
        view[patches] = model.decode(t, geo, z, patches).to(view.dtype)
    return out



def evaluate_cells(model, record, kind="target"):
    """evaluate() of a CellRecord: the loss (kind: see NORMALISERS), total flux ratio, relative L2 of the flux per (patch, direction
    cell) and per patch."""
    _, pred = model.outgoing(record.geo, record.source)
    x, y = pred.double(), record.target.double()
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-300))
    den = error_scale(kind, record.den, record.base, pred.mean(1, keepdim=True))
    return dict(loss=float((((x - y) / den) ** 2).mean()), flux_ratio=(x.sum((0, 1)) / y.sum((0, 1))).tolist(),
                rel_l2=rel(x, y), patch_l2=rel(x.sum(1), y.sum(1)))


@torch.no_grad()
def evaluate_pair(model, a, b, shares=(.5, .8, .95), kind="target"):
    """Errors against two records with independent noise and the same configuration, free of the target's noise: the mean of
    (x - y_a)(x - y_b) is the squared error of x against the state both estimate. x: the prediction from the mean source.

    loss: Eq. 20 or another normaliser (kind: see NORMALISERS), from the mean target; rel_l2 and patch_l2 as in evaluate_cells; bands: predicted over traced light of
    the brightest patches that hold the first shares[0] of the light, of the next ones up to shares[1], and so on."""
    _, pred = model.outgoing(a.geo, (a.source + b.source) / 2)
    x, ya, yb = pred.double(), a.target.double(), b.target.double()
    y, den = (ya + yb) / 2, error_scale(kind, (a.den + b.den) / 2, (a.base + b.base) / 2, pred.mean(1, keepdim=True)).double()
    square = lambda d1, d2: float((d1 * d2).sum().clamp_min(0.))
    rel = lambda u, v, w: math.sqrt(square(u - v, u - w) / max(square(v, w), 1e-300))
    flux, light = x.sum((1, 2)), y.sum((1, 2))
    order = torch.argsort(light, descending=True)
    upto = torch.cumsum(light[order], 0) / light.sum()
    edges = (0.,) + tuple(shares) + (1.1,)
    bands = [order[(upto > lo) & (upto <= hi)] for lo, hi in zip(edges, edges[1:])]
    return dict(loss=square((x - ya) / den, (x - yb) / den) / x.numel(), rel_l2=rel(x, ya, yb),
                patch_l2=rel(x.sum(1), ya.sum(1), yb.sum(1)), flux_ratio=(x.sum((0, 1)) / y.sum((0, 1))).tolist(),
                bands=[float(flux[i].sum() / light[i].sum()) for i in bands], band_patches=[len(i) for i in bands],
                target_noise=math.sqrt(square(ya.sum(1) - yb.sum(1), ya.sum(1) - yb.sum(1)) / 4 / max(square(ya.sum(1), yb.sum(1)), 1e-300)))


@torch.no_grad()
def bin_fluxes(model, record, operators):
    """(prediction, target) as flux per patch, direction bin and channel [P, NB, 3] in float64: S E against Yg, and E against its
    physical counterpart on boundary patches. From two records of independent packets errors free of noise can be formed."""
    model.eval()
    return torch.cat([y for _, y in predict_bins(model, record, operators)]).double(), record.bins()[0].double()


@torch.no_grad()
def place_fluxes(model, record, operators):
    """bin_fluxes per place node of the patches, summed over all directions [P, S, 3]."""
    model.eval()
    return torch.cat([y for _, (_, y) in predict_bins(model, record, operators, places=True)]).double(), record.places()[0].double()


@torch.no_grad()
def evaluate_bins(model, record, operators, normaliser="target", places=False, by_light=False):
    """evaluate() from the fluxes per direction bin and per place node alone, a fraction of its time: the loss (of bin_loss), the total flux ratio,
    bin_l2, place_l2 and patch_l2, the relative L2 of the flux per (patch, direction bin), per (patch, place node) and per patch (rel_l2: bin_l2).
    Records with boundary patches report those apart."""
    model.eval()
    x, xs = (torch.cat(v).double() for v in zip(*(v for _, v in predict_bins(model, record, operators, places=True))))
    y, ys, everything = record.bins()[0].double(), record.places()[0].double(), slice(None)
    model.train()
    mean = y.sum(1).mean(0) if by_light else None
    each = _sum_errors(x, record.bins(), everything, normaliser, None, mean)
    if places:
        each = each + _sum_errors(xs, record.places(), everything, normaliser, place_nodes(record), mean)

    def part(at):
        rel = lambda u, v: float((u[at] - v[at]).norm() / v[at].norm().clamp_min(1e-300))
        r = rel(x, y)
        return dict(loss=float(each[at].mean()), flux_ratio=(x[at].sum((0, 1)) / y[at].sum((0, 1))).tolist(), rel_l2=r, bin_l2=r, place_l2=rel(xs, ys),
                    patch_l2=rel(x.sum(1), y.sum(1)))

    if record.boundary is None:
        return part(everything)
    border = record.boundary["row"] >= 0
    surface = part(~border)
    return dict(surface, loss=float(each.mean()), surface_loss=surface["loss"], boundary=part(border))


@torch.no_grad()
def evaluate_nodes(model, one, two, operators, chunk=32, groups=40, apart=None):
    """Errors of the state itself against two records of independent packets of one configuration (state layouts): sums of products of the
    two differences, so the noise of the records drops out. Relative L2 of
      patch   the flux per patch;
      place   the flux per place node of a patch, summed over all directions;
      bin     the flux per (patch, direction bin);
      nodes   every node of S E;
      inside  every node when each bin of the prediction is given its traced flux: how the light lies inside the bins;
      even    the same for light that is even over the patch and over the directions of the bin: what `inside` is without any knowledge;
      profile the flux per place node when each patch of the prediction is given its traced flux: where on the patch the light lies;
      flat    the same for light that is even over the patch: what `profile` is without any knowledge;
      inside_share, profile_share    inside / even and profile / flat: 0 for the traced light, 1 without any knowledge.
    Each has its standard error beside it (patch_se, ...), a jackknife over random groups of patches. With boundary patches (E in the place of
    S E) those are reported apart, as "boundary". apart: patches [P] (bool) that a second set of the same errors, "rest", leaves out: few patches that
    hold most of the squared flux decide a relative L2 by themselves. The prediction is made from the source of `one`."""
    model.eval()
    dev, state = one.den.device, latent_state(model, one)
    row = one.boundary["row"] if one.boundary is not None else torch.full((one.geo.P,), -1, device=dev)
    group = torch.randint(groups, (one.geo.P,), generator=torch.Generator().manual_seed(0)).to(dev)
    names, shares = ("patch", "place", "bin", "nodes", "inside", "even", "profile", "flat"), dict(inside_share=(4, 5), profile_share=(6, 7))
    total = torch.zeros(one.geo.P, 2, len(names), dtype=torch.float64, device=dev)          # [patch, (error, light), name]

    def add(at, x, targets, s, a):
        hat = lambda n: torch.tensor([.5] + [1.] * (n - 2) + [.5], device=dev) / (n - 1)
        even = torch.einsum("u,v,z,p->uvzp", hat(s), hat(s), hat(a), hat(a)).reshape(1, 1, -1, 1)
        flat = torch.outer(hat(s), hat(s)).reshape(1, -1, 1)
        sums = lambda v: (v.sum((1, 2)), v.unflatten(2, (s * s, a * a)).sum((1, 3)), v.sum(2, keepdim=True))
        X, sides = sums(x), []
        for y in targets:
            Y = sums(y)
            whole = Y[0][:, None]
            sides.append((*(p - q for p, q in zip(X, Y)), x - y, x * (Y[2] / X[2].clamp_min(1e-30)) - y, even * Y[2] - y,
                          X[1] * (whole / X[0][:, None].clamp_min(1e-30)) - Y[1], flat * whole - Y[1], *Y, y))
        products = [(u.double() * v.double()).flatten(1).sum(1) for u, v in zip(*sides)]        # per patch: eight errors, then the light they refer to
        light = products[8:] + 2 * products[11:] + 2 * products[9:10]
        total.index_add_(0, at, torch.stack((torch.stack(products[:8], 1), torch.stack(light, 1)), 1))

    for patches in torch.arange(one.geo.P, device=dev).split(chunk):
        surface, border = patches[row[patches] < 0], patches[row[patches] >= 0]
        if len(surface):
            for rows, x, k, local in predict_blocks(model, one, operators, surface, state):
                add(surface[rows], x, [r.block_rows(k, local) for r in (one, two)], *one.layout.outgoing.sizes[k])
        if len(border):
            x = model.decode(state[0], one.geo, state[1], border).view(len(border), one.geo.NB, -1, 3)
            add(border, x, [take_rows(r.boundary["target"], row[border]).to(torch.float32) * r.boundary.get("unit", 1.) for r in (one, two)], model.s, model.a)
    model.train()

    def named(on):
        root = lambda v: torch.sign(v) * v.abs().sqrt()                 # a small error may come out just below zero
        with_shares = lambda v: torch.cat((v, torch.stack([v[..., i] / v[..., j] for i, j in shares.values()], -1)), -1)
        error, light = torch.zeros(groups, 2, len(names), dtype=torch.float64, device=dev).index_add_(0, group[on], total[on]).unbind(1)
        value = with_shares(root(error.sum(0) / light.sum(0)))
        part = with_shares(root((error.sum(0) - error) / (light.sum(0) - light)))              # without one group each
        se = ((groups - 1) / groups * ((part - part.mean(0)) ** 2).sum(0)).sqrt()
        return {k: v for n, x, e in zip((*names, *shares), value.tolist(), se.tolist()) for k, v in ((n, x), (f"{n}_se", e))}

    errors = lambda on: named(on) if apart is None else dict(named(on), rest=named(on & ~apart.to(dev)))
    return errors(row < 0) if one.boundary is None else dict(errors(row < 0), boundary=errors(row >= 0))


@torch.no_grad()
def evaluate(model, record, operators, medium=None, chunk=64, normaliser="target"):
    """Full-record diagnostics of S E against Yg: the loss over all patches (normaliser: see NORMALISERS), total-flux ratio (RGB)
    and the relative L2 of the moments; on a state layout also of the flux per patch (patch_l2). A selection by one of the two
    relative errors ranks generators by their distance from the traced state, whatever the normaliser: the noise of a fixed record
    adds the same to all. The loss does not: its weights depend on the target or on the prediction."""
    if isinstance(record, CellRecord):
        return evaluate_cells(model, record, normaliser)
    medium = _medium(record, medium)
    model.eval()
    loss, err2, ref2, state = 0., 0., 0., latent_state(model, record)
    if record.layout is not None and record.boundary is None:
        dev = record.den.device
        pred_total = torch.zeros(3, dtype=torch.float64, device=dev)
        target_total = torch.zeros(3, dtype=torch.float64, device=dev)
        for b in record.target:
            total_b, square_b = _block_sums(b)
            target_total += total_b.to(dev) * record.unit
            ref2 += square_b * record.unit ** 2
        seen2 = 0.
        flux = torch.zeros(2, dtype=torch.float64, device=dev)          # squared error and reference of the flux per patch
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=dev)
            for rows, pred, k, local in predict_blocks(model, record, operators, patches, state):
                target, at = record.block_rows(k, local), patches[rows]
                loss += float(_patch_errors(pred, target, record.den[at][:, None, None, :], _floor_rows(record, at), normaliser).sum())
                err2 += float(((pred - target) ** 2).sum())
                seen2 += float((target ** 2).sum())
                pred_total += pred.sum(dim=(0, 1, 2)).to(torch.float64)
                x, y = (v.sum(dim=(1, 2)).to(torch.float64) for v in (pred, target))
                flux += torch.stack((((x - y) ** 2).sum(), (y ** 2).sum()))
        err2 += max(ref2 - seen2, 0.)       # patches without a surface response predict zero
        model.train()
        return dict(loss=loss / record.geo.P, flux_ratio=(pred_total / target_total).tolist(), rel_l2=math.sqrt(err2 / ref2),
                    patch_l2=math.sqrt(float(flux[0] / flux[1].clamp_min(1e-300))))
    if record.boundary is not None:         # rows of the surface patches, and of the boundary patches apart
        # bin_l2: relative L2 of the flux per (patch, angular bin), where the target's packet noise is small; patch_l2: of that per patch
        sums = {k: [0., 0., 0., 0., torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 0., 0., 0., 0.] for k in (False, True)}
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.den.device)
            for _, p, y, d, base, kind in boundary_blocks(model, record, operators, patches, state):
                a = sums[kind]
                a[0] += float(_patch_errors(p, y, d, base, normaliser).sum())
                a[1] += len(p)
                a[2] += float(((p - y) ** 2).sum())
                a[3] += float((y ** 2).sum())
                a[4] += p.sum(dim=(0, 1, 2)).double().cpu()
                a[5] += y.sum(dim=(0, 1, 2)).double().cpu()
                off, light = (p.sum(2) - y.sum(2)).double(), y.sum(2).double()
                for i, (u, v) in ((6, (off, light)), (8, (off.sum(1), light.sum(1)))):
                    a[i] += float((u ** 2).sum())
                    a[i + 1] += float((v ** 2).sum())
        model.train()
        part = {k: dict(loss=a[0] / max(a[1], 1), flux_ratio=(a[4] / a[5]).tolist(), rel_l2=math.sqrt(a[2] / max(a[3], 1e-300)),
                        bin_l2=math.sqrt(a[6] / max(a[7], 1e-300)), patch_l2=math.sqrt(a[8] / max(a[9], 1e-300)))
                for k, a in sums.items()}
        return dict(part[False], loss=(sums[False][0] + sums[True][0]) / record.geo.P, surface_loss=part[False]["loss"], boundary=part[True])
    pred_total = torch.zeros(3, dtype=torch.float64, device=record.target.device)
    target_total = torch.zeros(3, dtype=torch.float64, device=record.target.device)
    for p0 in range(0, record.geo.P, chunk):
        patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.target.device)
        pred = predict_rows(model, record, operators, patches, medium, state)
        target = record.rows(patches)
        loss += float(_patch_errors(pred, target, record.den[patches], record.base, normaliser).sum()) * target[0].numel()
        err2 += float(((pred - target) ** 2).sum())
        ref2 += float((target ** 2).sum())
        pred_total += pred.sum(dim=(0, 1, 2)).to(torch.float64)
        target_total += target.sum(dim=(0, 1, 2)).to(torch.float64)   # per chunk: no full-record float32 copy
    model.train()
    count = record.target.numel()
    return dict(loss=loss / count, flux_ratio=(pred_total / target_total).tolist(), rel_l2=math.sqrt(err2 / ref2))
