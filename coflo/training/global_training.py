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

Boundaries of media and dielectrics have a nonlocal response that is sampled, not differentiated. On those patches
(build_record boundary) E is compared with its own physical counterpart, the incident state e_3 + ... + e_(D-2), with
the same normaliser: agreement there implies agreement after any linear response of the domain.
"""

import hashlib
import math
import time
from pathlib import Path

import torch

from ..physical.interop import release_device_memory  # noqa: F401  (re-exported for experiment drivers)
from ..transport.coupling import source_state
from ..transport.field import FunctionalField, take_rows
from ..transport.generator import GlobalGenerator, PatchGeometry, bin_moment_basis, field_bin_moments, response_features
from ..transport.operator import LayoutSpatial, SpatialWeights, response_block, response_rows
from ..transport.relations import form_factors
from .targets import probe_states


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
                        relation_rays=4096, spatial_per_node=64, features=None, relations=None, boundary=None, floor=0.05):
    """build_record on a state layout: the same quantities with the source and target on the layout's lattices,
    left on the device. The target is kept as one float16 block per outgoing lattice class, in units of `unit`; the
    Eq. 20 normaliser of a patch is its mean target moment plus `floor` times the mean patch's, per node of the patch's own
    lattice (for one lattice this is build_record's normaliser). relations: the configuration's layout_relations when
    they are shared between its records; built here with this record's seed otherwise. boundary: as in build_record; the
    layout keeps these patches on the reference incident lattice (StateLayout.from_groups fixed=)."""
    t0 = time.time()
    geo, spatial = relations if relations is not None else layout_relations(
        adapter, carrier, group_scale, operators, frame, layout, seed=seed, relation_rays=relation_rays,
        spatial_per_node=spatial_per_node, features=features)
    t1 = time.time()
    s = source_state(adapter, carrier, layout.incident_field(), count, launches, seed + 3)
    moments = field_bin_moments(s)
    del s
    t2 = time.time()
    fields = {"Yg": layout.outgoing_field()}
    if boundary is not None:
        fields["Eg"] = layout.incident_field()
    fields = probe_states(adapter, carrier, fields, depth, count, launches, seed + 4)
    extra = {}
    if boundary is not None:
        view, rows, _ = fields["Eg"].rows(boundary)
        total, den, mean = _layout_totals(fields.pop("Eg"), layout.incident, floor)
        stored, unit = _stored(view[rows], mean)
        extra["boundary"] = dict(patches=boundary, target=stored, unit=unit, den=den[boundary][:, None, None])
        del view, stored
    target = fields.pop("Yg")
    total, den, mean = _layout_totals(target, layout.outgoing, floor)
    blocks = []
    for part in target.parts:                   # a host-resident target stays on the host, as float16 blocks
        block, unit = _stored(part.values.view(part.count, carrier.NB, part.lattice.per, 3), mean)
        blocks.append(block)
    t3 = time.time()
    return dict(geometry=dict(x=geo.x, bin_world=geo.bin_world, bin_local=geo.bin_local, F=geo.F), layout=layout,
                spatial=spatial, moments=moments, target=blocks, unit=unit, den=den, **extra,
                info=dict(depth=depth, launches=launches, count=count, seed=seed, relation_rays=relation_rays, floor=floor,
                          patches=carrier.NP, target_total=target.total().tolist(),
                          seconds=dict(relations=t1 - t0, source=t2 - t1, target=t3 - t2)))


def _layout_totals(field, lattices, floor):
    """(flux per patch [P, 3], Eq. 20 normaliser per node of the patch's own lattice [P, 3], mean node value)."""
    car = field.carrier
    total = torch.zeros(car.NP, 3, dtype=torch.float64, device=car.device)
    for part in field.parts:
        v = part.values.view(part.count, car.NB, part.lattice.per, 3)
        total[part.patches] = v.sum(dim=(1, 2)).to(torch.float64).to(car.device)
    nodes = (lattices.per() * car.NB).to(torch.float64)
    den = ((total + floor * total.mean(0, keepdim=True)) / nodes[:, None]).to(torch.float32)
    return total, den, float(total.sum() / (3 * nodes.sum()))


def _stored(values, mean):
    """(float16 values / unit, unit) with unit = 64 x the mean node: 4e-6 to 4e6 mean nodes are representable."""
    unit = 64. * float(mean)
    unit = unit if unit > 0 else 1.
    out = torch.empty(values.shape, dtype=torch.float16, device=values.device)
    for r in range(0, len(values), 256):                # no second float32 copy of the state
        out[r:r + 256] = (values[r:r + 256] / unit).clamp_max(65504.).to(torch.float16)
    return out, unit


def build_record(adapter, carrier, group_scale, operators, depth, frame, *, launches, count, seed, relation_rays=4096,
                 spatial_per_node=64, to_cpu=True, boundary=None, floor=0.05):
    """Camera-independent training record of the adapter's current configuration (tensors on the CPU for saving,
    or left on the device for online training). boundary: patches [m] of media and dielectrics, whose target is the
    incident state. floor: share of the mean patch's target added to every patch's Eq. 20 normaliser."""
    t0 = time.time()
    F, open_fraction = form_factors(adapter, carrier, relation_rays, seed + 1)
    geo = PatchGeometry(carrier, F, open_fraction, patch_response_features(carrier, group_scale, operators), frame)
    spatial = SpatialWeights(carrier, 7, 5, group_scale, per_node=spatial_per_node, seed=seed + 2)
    t1 = time.time()
    s = source_state(adapter, carrier, FunctionalField(carrier, 7, 7), count, launches, seed + 3)
    per = s.lattice.per
    v = s.values.view(carrier.NP, carrier.NB, per, 3)
    moments = torch.einsum("rn,pbnc->pbrc", bin_moment_basis(7, 7, carrier.device), v.to(torch.float32))
    del s, v
    t2 = time.time()
    fields = {"Yg": FunctionalField(carrier, 5, 11)}
    if boundary is not None:
        fields["Eg"] = FunctionalField(carrier, 7, 7)
    fields = probe_states(adapter, carrier, fields, depth, count, launches, seed + 4)
    target = fields["Yg"]
    tv = target.values.view(carrier.NP, carrier.NB, -1, 3)
    normaliser = lambda v: v.mean(dim=(1, 2), keepdim=True) + floor * v.mean(dim=(0, 1, 2), keepdim=True)
    den = normaliser(tv)
    move = (lambda x: x.cpu()) if to_cpu else (lambda x: x)
    extra = {}
    if boundary is not None:
        ev = fields.pop("Eg").values.view(carrier.NP, carrier.NB, -1, 3)
        stored, unit = _stored(ev[boundary], ev.mean())
        extra["boundary"] = dict(patches=move(boundary), target=move(stored), unit=unit,
                                 den=move(normaliser(ev)[boundary].to(torch.float32)))
        del ev, stored
    stored, unit = _stored(tv, tv.mean())
    t3 = time.time()
    geometry = geo.to_dict() if to_cpu else dict(x=geo.x, bin_world=geo.bin_world, bin_local=geo.bin_local, F=geo.F)
    return dict(geometry=geometry, spatial={g: (move(p), move(W)) for g, (p, W) in spatial.groups.items()},
                moments=move(moments), target=move(stored), unit=unit, den=move(den.to(torch.float32)), **extra,
                info=dict(depth=depth, launches=launches, count=count, seed=seed, relation_rays=relation_rays, floor=floor,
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


class Record:
    """A training record on the device (from a saved file or an in-memory build_record dict)."""

    def __init__(self, source, device="cuda", layout=None):
        """layout: the state layout of a record saved with portable()."""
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
        self.info = d["info"]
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

    def elements(self):
        return self.target.numel() if self.layout is None else sum(b.numel() for b in self.target)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def predict_rows(model, record, operators, patches, medium=None):
    """S E on the given receiver patches [n, NB, per_out, 3] (differentiable). medium = (MediumOperator, Bm) adds the
    medium boundary's response, which is nonlocal: it reads E on every medium patch."""
    geo = record.geo
    t = model.tokens(geo)
    z = model.receiver_latent(t, model.sender_latent(t, geo, record.moments))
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


def predict_blocks(model, record, operators, patches):
    """predict_rows on a state layout: [(rows of `patches`, S E [m, NB, per_out, 3], target block rows)] for the
    patches grouped by their (incident, outgoing) lattice classes. Patches without a surface response are left out."""
    geo, layout = record.geo, record.layout
    t = model.tokens(geo)
    z = model.receiver_latent(t, model.sender_latent(t, geo, record.moments))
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


def layout_loss(model, record, operators, patches):
    """Eq. 20 on a state layout: the mean over the patches of each patch's mean squared normalised error."""
    loss = 0.
    for rows, pred, k, local in predict_blocks(model, record, operators, patches):
        target = record.block_rows(k, local)
        den = record.den[patches[rows]][:, None, None, :]
        loss = loss + (((pred - target) / den.clamp_min(1e-30)) ** 2).mean(dim=(1, 2, 3)).sum()
    return loss / len(patches)


def boundary_blocks(model, record, operators, patches):
    """Records with boundary patches: [(prediction, target, normaliser, on boundary)] for the surface patches (S E
    against Yg) and the boundary patches (E against its physical counterpart) among `patches`."""
    row, out = record.boundary["row"][patches], []
    surface, border = patches[row < 0], patches[row >= 0]
    if len(surface) and record.layout is not None:
        for rows, pred, k, local in predict_blocks(model, record, operators, surface):
            out.append((pred, record.block_rows(k, local), record.den[surface[rows]][:, None, None, :], False))
    elif len(surface):
        out.append((predict_rows(model, record, operators, surface), record.rows(surface),
                    record.den[surface], False))
    if len(border):
        geo, r = record.geo, row[row >= 0]
        t = model.tokens(geo)
        z = model.receiver_latent(t, model.sender_latent(t, geo, record.moments))
        out.append((model.decode(t, geo, z, border).view(len(border), geo.NB, -1, 3),
                    record.boundary["target"][r].to(torch.float32) * record.boundary.get("unit", 1.), record.boundary["den"][r], True))
    return out


def chunk_loss(model, record, operators, patches, medium=None):
    if record.boundary is not None:
        return sum((((p - y) / d.clamp_min(1e-30)) ** 2).mean(dim=(1, 2, 3)).sum()
                   for p, y, d, _ in boundary_blocks(model, record, operators, patches)) / len(patches)
    if record.layout is not None:
        if medium is not None:
            raise NotImplementedError("Medium operators are not supported on a state layout")
        return layout_loss(model, record, operators, patches)
    pred = predict_rows(model, record, operators, patches, medium)
    target = record.rows(patches)
    den = record.den[patches]
    return (((pred - target) / den.clamp_min(1e-30)) ** 2).mean()


class FileRecords:
    """Records saved with torch.save(build_record(...)), or torch.save(portable(build_layout_record(...))) and their layout."""

    def __init__(self, paths, layout=None):
        self.paths, self.layout = [str(p) for p in paths], layout

    def __len__(self):
        return len(self.paths)

    def load(self, index, visit, device="cuda"):
        return Record(self.paths[index], device, self.layout)

    def describe(self):
        return [dict(path=p, sha256=sha256(p)) for p in self.paths]


class OnlineRecords:
    """Builds each visit's record from its configuration: fresh light-tracing seeds per visit, so every visit sees an
    independent unbiased target estimate and nothing is stored.

    configure(index) -> (adapter, carrier, group_scale) builds configuration `index` (scene adapter, its carrier and
    the material-group callable); the experiment supplies it, the framework never builds scenes. medium(adapter,
    carrier) -> (MediumOperator, Bm) builds the medium term of that configuration (its boundary addresses depend on
    the configuration's carrier); it is attached to the record and used in place of train()'s fixed medium."""

    def __init__(self, configure, count, operators, depth, frame, *, launches, packets, seed, relation_rays=4096,
                 medium=None, layout=None, features=None, static=False, boundary=None, floor=0.05):
        """layout(carrier) -> StateLayout puts the records on a state layout (features: the response descriptors
        {group: [16]} of the groups' reference operators). static: the configurations do not change between visits,
        so each configuration's layout_relations are built once (seed of the source, not of a visit) and shared by
        its records; the source state and the target are still fresh per visit. State layouts only.
        boundary(carrier) -> patches of media and dielectrics, and floor: see build_record."""
        self.boundary, self.floor = boundary, floor
        self.configure, self.count, self.operators, self.depth, self.frame = configure, count, operators, depth, frame
        self.launches, self.packets, self.seed, self.relation_rays = launches, packets, seed, relation_rays
        self.medium, self.layout, self.features = medium, layout, features
        self.static, self._relations = static, {}

    def __len__(self):
        return self.count

    def load(self, index, visit, device="cuda"):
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
                                    features=self.features, relations=relations, floor=self.floor,
                                    boundary=None if self.boundary is None else self.boundary(carrier))
            record = Record(d, device)
            record.info = dict(d["info"], index=index, visit=visit)
            return record
        d = build_record(adapter, carrier, group_scale, self.operators, self.depth, self.frame, launches=self.launches,
                         count=self.packets, seed=self.seed + 1000 * (visit + 2),
                         relation_rays=self.relation_rays, to_cpu=False, floor=self.floor,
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
          device="cuda"):
    """Adam with warm-up and cosine decay (prior scalar ECRO schedule).

    records: a record source with __len__ and load(index, visit) -> Record (FileRecords, or an online source that
    builds each visit's record with fresh target noise). Configurations are visited in a seeded random order,
    steps_per_record steps per visit, one record resident on the device. A record's own medium term (record.medium)
    takes the place of medium. on_checkpoint(model, step) runs at every checkpoint (validation, selection) before
    the checkpoint is written; checkpoint_state() -> object is stored with it.

    The checkpoint holds the full training state (weights, optimiser, random generators, position in the visit
    order, history). resume=True continues from an existing checkpoint whose settings match and hands its stored
    checkpoint_state to on_resume(state) before training continues. A resumed run takes the same
    visit order, patch draws and schedule as an uninterrupted one; the record of an interrupted visit is rebuilt
    with its own (index, visit) seed. stop_after_checkpoint(step) -> bool ends the call right after a checkpoint is
    written (the returned history then ends before steps; a later resume continues)."""
    gen = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    meta = dict(meta or {}, seed=seed, steps=steps, chunk=chunk, steps_per_record=steps_per_record, lr=lr,
                lr_final=lr_final, warmup=warmup, clip=clip)
    settings = ("seed", "steps", "chunk", "steps_per_record", "lr", "lr_final", "warmup", "clip")

    def rate(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        x = (step - warmup) / max(1, steps - warmup)
        return lr_final + .5 * (lr - lr_final) * (1 + math.cos(math.pi * x))

    history, record, step, visit = [], None, 0, 0
    order, pos, k0 = None, 0, 0                       # visit order of the current pass, its position, next step in visit
    if resume and checkpoint is not None and Path(checkpoint).exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        run = ck.get("resume")
        if run is None or any(ck["meta"].get(k) != meta[k] for k in settings):
            raise ValueError(f"{checkpoint} is not a resumable checkpoint of these settings")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(run["optimizer"])
        gen.set_state(run["generator"])
        torch.set_rng_state(run["torch_rng"])
        step, visit, order, pos, k0, history = run["step"], run["visit"], run["order"], run["pos"], run["k"], run["history"]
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
        record = None
        release_device_memory()
        if k0 == 0:
            visit += 1                                # a resumed, interrupted visit was counted when it began
        t_load = time.time()
        record = records.load(idx, visit - 1, device)
        t_load = time.time() - t_load
        P = record.geo.P
        for k in range(k0, steps_per_record):
            if step >= steps:
                break
            for group in opt.param_groups:
                group["lr"] = rate(step)
            patches = torch.randperm(P, generator=gen)[:chunk].to(device)
            loss = chunk_loss(model, record, operators, patches, _medium(record, medium))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            opt.step()
            history.append(dict(step=step, config=idx, visit=visit - 1, loss=float(loss.detach()), grad_norm=gnorm,
                                lr=rate(step), seconds=time.time() - t0, load_seconds=t_load if k == k0 else 0.))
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
        got = 0.
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.den.device)
            got += sum(float(pred.sum()) for _, pred, _, _ in predict_blocks(model, record, operators, patches))
        model.log_scale.add_(math.log(max(record.target_total() / max(got, 1e-30), 1e-30)))
        model.scale_ready.fill_(True)
        return
    if record.boundary is not None:         # every patch: a scene's first patches may be dark or without a response
        got = want = 0.
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.den.device)
            for p, y, _, on_boundary in boundary_blocks(model, record, operators, patches):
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
    model = GlobalGenerator(**d["config"])
    model.load_state_dict(d["state"])
    return model.to(device).eval(), d["meta"]


@torch.no_grad()
def global_incident(model, geo, source, chunk=64):
    """Production application: the learned incident Global state E as a FunctionalField (7, 7) for all patches.
    For a PersistentGenerator, geo is (LocalGeometry, relation); the relation's entries must be ordered by receiver
    (a link relation built with ordered=True)."""
    carrier = source.carrier
    from ..transport.persistent_generator import PersistentGenerator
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



@torch.no_grad()
def evaluate(model, record, operators, medium=None, chunk=64):
    """Full-record diagnostics of S E against Yg: Eq. 20 loss over all patches, total-flux ratio (RGB) and the
    relative L2 of the moments."""
    medium = _medium(record, medium)
    model.eval()
    loss, err2, ref2 = 0., 0., 0.
    if record.layout is not None and record.boundary is None:
        dev = record.den.device
        pred_total = torch.zeros(3, dtype=torch.float64, device=dev)
        target_total = torch.zeros(3, dtype=torch.float64, device=dev)
        for b in record.target:
            total_b, square_b = _block_sums(b)
            target_total += total_b.to(dev) * record.unit
            ref2 += square_b * record.unit ** 2
        seen2 = 0.
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=dev)
            for rows, pred, k, local in predict_blocks(model, record, operators, patches):
                target = record.block_rows(k, local)
                den = record.den[patches[rows]][:, None, None, :]
                loss += float((((pred - target) / den.clamp_min(1e-30)) ** 2).mean(dim=(1, 2, 3)).sum())
                err2 += float(((pred - target) ** 2).sum())
                seen2 += float((target ** 2).sum())
                pred_total += pred.sum(dim=(0, 1, 2)).to(torch.float64)
        err2 += max(ref2 - seen2, 0.)       # patches without a surface response predict zero
        model.train()
        return dict(loss=loss / record.geo.P, flux_ratio=(pred_total / target_total).tolist(), rel_l2=math.sqrt(err2 / ref2))
    if record.boundary is not None:         # rows of the surface patches, and of the boundary patches apart
        # bin_l2: relative L2 of the flux per (patch, angular bin), where the target's packet noise is small
        sums = {k: [0., 0., 0., 0., torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 0., 0.] for k in (False, True)}
        for p0 in range(0, record.geo.P, chunk):
            patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.den.device)
            for p, y, d, kind in boundary_blocks(model, record, operators, patches):
                a = sums[kind]
                a[0] += float((((p - y) / d.clamp_min(1e-30)) ** 2).mean(dim=(1, 2, 3)).sum())
                a[1] += len(p)
                a[2] += float(((p - y) ** 2).sum())
                a[3] += float((y ** 2).sum())
                a[4] += p.sum(dim=(0, 1, 2)).double().cpu()
                a[5] += y.sum(dim=(0, 1, 2)).double().cpu()
                a[6] += float(((p.sum(2) - y.sum(2)) ** 2).sum())
                a[7] += float((y.sum(2) ** 2).sum())
        model.train()
        part = {k: dict(loss=a[0] / max(a[1], 1), flux_ratio=(a[4] / a[5]).tolist(), rel_l2=math.sqrt(a[2] / max(a[3], 1e-300)),
                        bin_l2=math.sqrt(a[6] / max(a[7], 1e-300)))
                for k, a in sums.items()}
        return dict(part[False], loss=(sums[False][0] + sums[True][0]) / record.geo.P, surface_loss=part[False]["loss"], boundary=part[True])
    pred_total = torch.zeros(3, dtype=torch.float64, device=record.target.device)
    target_total = torch.zeros(3, dtype=torch.float64, device=record.target.device)
    for p0 in range(0, record.geo.P, chunk):
        patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.target.device)
        pred = predict_rows(model, record, operators, patches, medium)
        target = record.rows(patches)
        loss += float((((pred - target) / record.den[patches].clamp_min(1e-30)) ** 2).sum())
        err2 += float(((pred - target) ** 2).sum())
        ref2 += float((target ** 2).sum())
        pred_total += pred.sum(dim=(0, 1, 2)).to(torch.float64)
        target_total += target.sum(dim=(0, 1, 2)).to(torch.float64)   # per chunk: no full-record float32 copy
    model.train()
    count = record.target.numel()
    return dict(loss=loss / count, flux_ratio=(pred_total / target_total).tolist(), rel_l2=math.sqrt(err2 / ref2))
