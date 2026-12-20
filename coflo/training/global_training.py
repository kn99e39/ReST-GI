"""Training of the Global generator with the intrinsic responses fixed (WL139 decision 4, B2b).

One training record per training configuration (geometry + lighting) holds only camera-independent quantities:
  geometry   PatchGeometry (patch features, Eq. 21 relations, bin frames)
  spatial    the configuration's spatial response weights (SpatialWeights groups)
  moments    bin moments of the source state s (the generator's only source input)
  target     Yg = b_3 + ... + b_(D-2) on the outgoing lattice (float16), from physical light tracing
  den        Eq. 20 normaliser per patch and channel, from the full target

The loss compares S E (E the decoded incident Global state, S the frozen intrinsic responses) with Yg on random chunks
of receiver patches. The latent aggregation is global, so every step builds the tokens and sender latents of all
patches and decodes only the chunk.
"""

import hashlib
import math
import time
from pathlib import Path

import drjit as dr
import torch

from ..transport.coupling import source_state
from ..transport.field import FunctionalField
from ..transport.generator import GlobalGenerator, PatchGeometry, bin_moment_basis, response_features
from ..transport.operator import SpatialWeights, response_rows
from ..transport.relations import form_factors
from .targets import probe_states


def patch_response_features(carrier, group_scale, operators):
    """[P, 16] response features at patch centres: the group's operator descriptors with the albedo terms scaled by
    the group's RGB scale there. Groups without a surface operator (medium boundaries) get zeros."""
    dev = carrier.device
    patch = torch.arange(carrier.NP, device=dev)
    q = torch.full((carrier.NP, 4), .5, dtype=torch.float64, device=dev)
    group, scale = group_scale(patch, q)
    table = {g: response_features(K) for g, K in operators.items()}
    out = torch.zeros(carrier.NP, 16, dtype=torch.float32, device=dev)
    for g, f in table.items():
        sel = group == g
        if sel.any():
            v = f.expand(int(sel.sum()), 16).clone()
            for r in range(4):
                v[:, 4 * r:4 * r + 3] *= scale[sel].to(torch.float32)
            out[sel] = v
    return out


def build_record(adapter, carrier, group_scale, operators, depth, frame, *, launches, count, seed, relation_rays=4096,
                 spatial_per_node=64, to_cpu=True):
    """Camera-independent training record of the adapter's current configuration (tensors on the CPU for saving,
    or left on the device for online training)."""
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
    target = probe_states(adapter, carrier, {"Yg": FunctionalField(carrier, 5, 11)}, depth, count, launches, seed + 4)["Yg"]
    tv = target.values.view(carrier.NP, carrier.NB, -1, 3)
    den = tv.mean(dim=(1, 2), keepdim=True) + 0.05 * tv.mean(dim=(0, 1, 2), keepdim=True)
    t3 = time.time()
    move = (lambda x: x.cpu()) if to_cpu else (lambda x: x)
    geometry = geo.to_dict() if to_cpu else dict(x=geo.x, bin_world=geo.bin_world, bin_local=geo.bin_local, F=geo.F)
    return dict(geometry=geometry, spatial={g: (move(p), move(W)) for g, (p, W) in spatial.groups.items()},
                moments=move(moments), target=move(tv.to(torch.float16)), den=move(den.to(torch.float32)),
                info=dict(depth=depth, launches=launches, count=count, seed=seed, relation_rays=relation_rays,
                          patches=carrier.NP, target_total=target.total().tolist(),
                          seconds=dict(relations=t1 - t0, source=t2 - t1, target=t3 - t2)))


class _Spatial:
    def __init__(self, groups, s_out=5):
        self.groups, self.s_out = groups, s_out


class Record:
    """A training record on the device (from a saved file or an in-memory build_record dict)."""

    def __init__(self, source, device="cuda"):
        d = source if isinstance(source, dict) else torch.load(source, map_location="cpu", weights_only=False)
        self.path = None if isinstance(source, dict) else str(source)
        self.geo = PatchGeometry.from_dict(d["geometry"], device)
        self.spatial = _Spatial({g: (p.to(device), W.to(device)) for g, (p, W) in d["spatial"].items()})
        self.moments = d["moments"].to(device)
        self.target = d["target"].to(device)
        self.den = d["den"].to(device)
        self.info = d["info"]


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


def chunk_loss(model, record, operators, patches, medium=None):
    pred = predict_rows(model, record, operators, patches, medium)
    target = record.target[patches].to(torch.float32)
    den = record.den[patches]
    return (((pred - target) / den.clamp_min(1e-30)) ** 2).mean()


class FileRecords:
    """Records saved with torch.save(build_record(...))."""

    def __init__(self, paths):
        self.paths = [str(p) for p in paths]

    def __len__(self):
        return len(self.paths)

    def load(self, index, visit, device="cuda"):
        return Record(self.paths[index], device)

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
                 medium=None):
        self.configure, self.count, self.operators, self.depth, self.frame = configure, count, operators, depth, frame
        self.launches, self.packets, self.seed, self.relation_rays = launches, packets, seed, relation_rays
        self.medium = medium

    def __len__(self):
        return self.count

    def load(self, index, visit, device="cuda"):
        adapter, carrier, group_scale = self.configure(index)
        d = build_record(adapter, carrier, group_scale, self.operators, self.depth, self.frame, launches=self.launches,
                         count=self.packets, seed=self.seed + 1000 * (visit + 2),
                         relation_rays=self.relation_rays, to_cpu=False)
        record = Record(d, device)
        record.info = dict(d["info"], index=index, visit=visit)
        if self.medium is not None:
            record.medium = self.medium(adapter, carrier)
        return record


def _medium(record, medium):
    return getattr(record, "medium", None) or medium


def train(model, records, operators, *, steps, seed, chunk=48, steps_per_record=32, lr=1e-3, lr_final=1e-5,
          warmup=500, clip=10.0, log=None, checkpoint=None, checkpoint_every=2000, meta=None, medium=None,
          on_checkpoint=None, device="cuda"):
    """Adam with warm-up and cosine decay (prior scalar ECRO schedule).

    records: a record source with __len__ and load(index, visit) -> Record (FileRecords, or an online source that
    builds each visit's record with fresh target noise). Configurations are visited in a seeded random order,
    steps_per_record steps per visit, one record resident on the device. A record's own medium term (record.medium)
    takes the place of medium. on_checkpoint(model, step) runs after every checkpoint (validation, selection)."""
    gen = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    meta = dict(meta or {}, seed=seed, steps=steps, chunk=chunk, steps_per_record=steps_per_record, lr=lr,
                lr_final=lr_final, warmup=warmup, clip=clip)

    def rate(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        x = (step - warmup) / max(1, steps - warmup)
        return lr_final + .5 * (lr - lr_final) * (1 + math.cos(math.pi * x))

    history, record, step, visit = [], None, 0, 0
    if not bool(model.scale_ready):
        first = records.load(0, -1, device)
        initialise_scale(model, first, operators, _medium(first, medium))
        del first
        release_device_memory()
    t0 = time.time()
    while step < steps:
        order = torch.randperm(len(records), generator=gen).tolist()
        for idx in order:
            record = None
            release_device_memory()
            t_load = time.time()
            record = records.load(idx, visit, device)
            t_load = time.time() - t_load
            visit += 1
            P = record.geo.P
            for k in range(steps_per_record):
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
                                    lr=rate(step), seconds=time.time() - t0, load_seconds=t_load if k == 0 else 0.))
                if log is not None and (step % 100 == 0 or step == steps - 1):
                    log(history[-1])
                step += 1
                if checkpoint is not None and step % checkpoint_every == 0:
                    save(model, checkpoint, dict(meta, step=step))
                    if on_checkpoint is not None:
                        on_checkpoint(model, step)
            if step >= steps:
                break
    if checkpoint is not None:
        save(model, checkpoint, dict(meta, step=step))
        if on_checkpoint is not None and step % checkpoint_every != 0:
            on_checkpoint(model, step)
    return history


@torch.no_grad()
def initialise_scale(model, record, operators, medium=None, chunk=64):
    """Set the output scale so that S E of the untrained model carries the target's total flux on a chunk."""
    patches = torch.arange(min(chunk, record.geo.P), device=record.target.device)
    pred = predict_rows(model, record, operators, patches, medium)
    ratio = float(record.target[patches].to(torch.float32).sum()) / max(float(pred.sum()), 1e-30)
    model.log_scale.add_(math.log(max(ratio, 1e-30)))
    model.scale_ready.fill_(True)


def release_device_memory():
    """Return freed device memory of both allocators: torch's caching allocator and Dr.Jit's malloc cache. Dr.Jit keeps
    freed buffers of each record build cached; across visits the two caches together outgrow the device and the driver
    pages to host memory (WL139 Phase C, 2026-12-20)."""
    torch.cuda.empty_cache()
    dr.flush_malloc_cache()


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
    """Production application: the learned incident Global state E as a FunctionalField (7, 7) for all patches."""
    carrier = source.carrier
    out = FunctionalField(carrier, model.s, model.a)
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
    pred_total = torch.zeros(3, dtype=torch.float64, device=record.target.device)
    target_total = torch.zeros(3, dtype=torch.float64, device=record.target.device)
    for p0 in range(0, record.geo.P, chunk):
        patches = torch.arange(p0, min(p0 + chunk, record.geo.P), device=record.target.device)
        pred = predict_rows(model, record, operators, patches, medium)
        target = record.target[patches].to(torch.float32)
        loss += float((((pred - target) / record.den[patches].clamp_min(1e-30)) ** 2).sum())
        err2 += float(((pred - target) ** 2).sum())
        ref2 += float((target ** 2).sum())
        pred_total += pred.sum(dim=(0, 1, 2)).to(torch.float64)
        target_total += target.sum(dim=(0, 1, 2)).to(torch.float64)   # per chunk: no full-record float32 copy
    model.train()
    count = record.target.numel()
    return dict(loss=loss / count, flux_ratio=(pred_total / target_total).tolist(), rel_l2=math.sqrt(err2 / ref2))
