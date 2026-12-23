"""Joint endpoint records of the free-space coupling C(G) and of the source projection, with their validity under
rigid edits (WL142; a candidate beside ``coflo.transport.coupling``, which it does not replace).

The canonical coupling draws its rays from the outgoing state, so every ray depends on the state it transports and
none can be kept across an edit. A record separates the two dependencies:

  sender endpoint   (patch, bin, q) in the carrier's object-local address space, fixed once by a counter-based random
                    stream: n_b records per (patch, bin b), q uniform in lattice coordinates (spread within
                    the (patch, bin) by a shifted low-discrepancy sequence). It does not depend on the pose or on
                    the state.
  receiver endpoint (patch, bin, q) where the ray from the sender endpoint arrives on the front side of a carrier
                    surface in the current geometry, or none (it left the carrier, met an emitter or another shape, or a
                    back side). Stored with the surface that was hit and the hit distance.

A record therefore depends on geometry only. Applied to an outgoing state b, the records estimate

  (C b)(receiver) = sum_records  p_b(sender) / n_b        p_b: lattice density of b at the sender endpoint

which has the expectation of the canonical estimator (the canonical one draws the same density by importance
sampling; here the density is the weight of a uniform draw). The measures are the lattice's own: q is uniform in the
coordinates in which the state's moments are defined, so no area or solid-angle factor appears.

Validity under a rigid edit of some carrier surfaces (``update``): a record can change only if

  A  its sender endpoint lies on an edited surface, or
  B  the surface it hit lies on an edited surface, or
  C  the segment from its sender endpoint to its hit meets the bounds of an edited surface at the new pose.

Every other record is certified unchanged and kept; A, B and C are traced again in the edited geometry. The rule is
conservative: a traced record may turn out unchanged (reported as such). ``SourceRecords`` keeps the emitters' packets
the same way (their origin is the emitter, so only B and C apply).

Sender rays of the coupling records (``rays``): by default the ray of a record is evaluated from its sender address at
every use (``carrier.rays``) and nothing but the address is kept. With ``rays="stored"`` (WL142A) it is evaluated once,
at the first build, and kept in the object frame of the sender's surface (origin and direction, float32); a use maps
it to the world with the surface's current pose. The address stays the semantic sender endpoint (``apply`` reads the
state there); the stored ray is a copy of what the carrier returns for it, so a rigid edit does not change it, and it
differs from an evaluated ray by the rounding of its storage only.

Scope: opaque carrier surfaces. Domain exits kept as rays (``outgoing.exits``), ray-level boundary captures and
edits of emitters or of shapes outside the carrier are not handled here.
"""

import math
import time

import drjit as dr
import mitsuba as mi
import torch

from ..physical.emission import emit
from ..physical.interop import bool_torch, index_torch, release_device_memory, rng, to_torch3, to_torch_rgb
from ..physical.tracing import depart, intersect

DT = torch.float64
CHUNK = 1 << 21
FAR = 1e6
_PHI4 = 1.1673039782614187                          # real root of x^5 = x + 1
_G, _M1, _M2 = -7046029254386353131, -4658895280553007687, -7723592293110705685     # splitmix64 constants (signed)


def _wrap(v):
    """A Python integer as the int64 it wraps to."""
    return (v + (1 << 63)) % (1 << 64) - (1 << 63)


def _shift(z, s):
    return (z >> s) & ((1 << (64 - s)) - 1)


def counter_uniform(index, stream, seed):
    """Uniform [0, 1) float64 of (seed, index, stream): a splitmix64 hash, so any subset of a table can be drawn
    again on its own."""
    z = (index * 4 + stream + 1) * _G + _wrap(int(seed) * _M1)
    z = (z ^ _shift(z, 30)) * _M1
    z = (z ^ _shift(z, 27)) * _M2
    z = z ^ _shift(z, 31)
    return _shift(z, 11).to(DT) * (1.0 / (1 << 53))


def _pose(carrier):
    return [m[0].clone() for m in carrier._matrices]


def _layout(carrier):
    """What fixes the addresses of a carrier for the records: its bins and, per surface, name, kind and patches. (The
    carrier's identity hash is not used: for an analytic primitive it holds the stretch of the pose matrix, whose
    round-off differs between two rotations of the same shape.)"""
    count = torch.bincount(carrier.patch_surface, minlength=len(carrier.specs)).tolist()
    return (int(carrier.NB),) + tuple((s.shape_id, s.kind, float(s.patch_size), n) for s, n in zip(carrier.specs, count))


def _bounds(adapter, carrier, surfaces, pad):
    """World boxes [k, 2, 3] of the named carrier surfaces in the adapter's scene (the tracer's own geometry)."""
    by_id = {s.id(): s for s in adapter.scene.shapes()}
    rows = []
    for i in surfaces:
        box = by_id[carrier.specs[i].shape_id].bbox()
        lo, hi = [float(v) for v in box.min], [float(v) for v in box.max]
        rows.append([lo, hi])
    b = torch.tensor(rows, dtype=DT, device=carrier.device).reshape(-1, 2, 3)
    b[:, 0] -= pad
    b[:, 1] += pad
    return b


def _segment_meets(origin, direction, length, boxes):
    """Whether the segment origin + s direction, 0 <= s <= length, meets any of the boxes (slab test)."""
    hit = torch.zeros(len(origin), dtype=torch.bool, device=origin.device)
    safe = torch.where(direction.abs() < 1e-300, torch.full_like(direction, 1e-300), direction)
    for lo, hi in boxes:
        a, b = (lo - origin) / safe, (hi - origin) / safe
        near, far = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
        hit |= (near <= far) & (far >= 0) & (near <= length)
    return hit


class _Table:
    """Receiver endpoints of ``count`` records: patch (-1: none), bin, q, surface hit (-1: nothing), hit distance,
    and the revision at which each record was last traced."""

    def __init__(self, carrier, count):
        if carrier.NB > 255:
            raise ValueError("direction bins do not fit the record table")
        dev = carrier.device
        self.carrier, self.count = carrier, int(count)
        self.patch = torch.full((count,), -1, dtype=torch.int32, device=dev)
        self.bin = torch.zeros(count, dtype=torch.uint8, device=dev)
        self.q = torch.zeros((count, 4), dtype=torch.float32, device=dev)
        self.surface = torch.full((count,), -1, dtype=torch.int16, device=dev)
        self.t = torch.full((count,), math.inf, dtype=torch.float32, device=dev)
        self.version = torch.zeros(count, dtype=torch.int16, device=dev)
        self.revision = 0
        self.layout = _layout(carrier)
        self.pose = None

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in (self.patch, self.bin, self.q, self.surface, self.t, self.version))

    def _store(self, adapter, carrier, rows, packets):
        """Trace the packets in the adapter's scene and store their receiver endpoints at ``rows``."""
        si, index, valid = intersect(adapter, packets)
        front = dr.dot(si.n, -packets.direction) > 0
        hit = bool_torch(si.is_valid())
        ok = bool_torch(valid & front)
        surface = index_torch(index)
        t = si.t.torch()
        self.surface[rows] = torch.where(hit, surface, torch.full_like(surface, -1)).to(torch.int16)
        self.t[rows] = torch.where(hit, t, torch.full_like(t, math.inf))
        self.patch[rows] = -1
        sel = torch.nonzero(ok)[:, 0]
        if len(sel):
            point, toward = to_torch3(si.p)[sel], to_torch3(-packets.direction)[sel]
            patch, bins, q, _ = carrier.address(surface[sel], point, toward, index_torch(si.prim_index)[sel])
            self.patch[rows[sel]] = patch.to(torch.int32)
            self.bin[rows[sel]] = bins.to(torch.uint8)
            self.q[rows[sel]] = q.to(torch.float32)
        self.version[rows] = self.revision
        del si, index, valid, front
        release_device_memory()

    def _check(self, carrier):
        if _layout(carrier) != self.layout:
            raise ValueError("the carrier's addresses differ from the records'")

    def _moved(self, carrier):
        return [i for i, (old, new) in enumerate(zip(self.pose, _pose(carrier))) if not torch.equal(old, new)]

    def snapshot(self, device="cpu", store=None):
        """A copy of the table (on the host by default) with the poses it holds for: to compare tables, or to go
        back to one with ``restore``. ``store(name, column)``, when given, makes the copy of each column instead
        (for example a memory map of a file) and returns the tensor to keep."""
        copy = store or (lambda name, column: column.to(device, copy=True))
        out = {k: copy(k, getattr(self, k)) for k in ("patch", "bin", "q", "surface", "t", "version")}
        out.update(revision=self.revision, pose=[m.clone() for m in self.pose], carrier=self.carrier)
        return out

    def restore(self, snap):
        for k in ("patch", "bin", "q", "surface", "t", "version"):
            getattr(self, k).copy_(snap[k])
        self.revision, self.pose, self.carrier = snap["revision"], [m.clone() for m in snap["pose"]], snap["carrier"]


class CouplingRecords(_Table):
    """A mean of ``per_address`` records per (patch, bin) of the carrier; see the module text. Every patch holds the
    same number of records, shared among its direction bins in proportion to their projected solid angle (at least
    one each), so the records of a patch are close to uniform in its emission measure."""

    def __init__(self, carrier, per_address, seed, sequence="lattice", rays="address"):
        """rays: "address" (sender rays evaluated from the addresses at every use) or "stored" (kept in the object
        frames after the first build; see the module text).
        sequence: how the q of the records of one (patch, bin) are spread. "lattice": the k-th record is
        frac(shift + k * alpha), a rank-one sequence of low discrepancy in four dimensions (alpha: powers of the
        inverse of the real root of x^5 = x + 1) with an independent counter-drawn shift per (patch, bin);
        "independent": every q is drawn on its own. Either way q is uniform and a function of the record index only."""
        if sequence not in ("lattice", "independent"):
            raise ValueError(f"unknown sequence {sequence!r}")
        if rays not in ("address", "stored"):
            raise ValueError(f"unknown ray mode {rays!r}")
        nb = carrier.NB
        share = carrier.bin_projected.to(DT) / carrier.bin_projected.to(DT).sum()
        per_bin = torch.round(share * nb * int(per_address)).long().clamp_min(1)
        self.block = int(per_bin.sum())                       # records of one patch
        self.per_bin = per_bin
        self._bin_of = torch.repeat_interleave(torch.arange(nb, device=carrier.device), per_bin)
        self._bin_start = torch.cumsum(per_bin, 0) - per_bin
        self._alpha = torch.tensor([_PHI4 ** -(k + 1) for k in range(4)], dtype=DT, device=carrier.device)
        super().__init__(carrier, carrier.NP * self.block)
        self.n, self.seed, self.sequence = int(per_address), int(seed), sequence
        self.rays, self.held, self.hold_s = rays, False, 0.0
        if rays == "stored":
            self.origin = torch.zeros((self.count, 3), dtype=torch.float32, device=carrier.device)
            self.direction = torch.zeros((self.count, 3), dtype=torch.float32, device=carrier.device)

    def nbytes(self):
        return super().nbytes() + (self.count * 24 if self.rays == "stored" else 0)

    def sender(self, index):
        """Sender endpoints (patch, bin, q) of the records ``index``."""
        patch, local = index // self.block, index % self.block
        bins = self._bin_of[local]
        if self.sequence == "independent":
            q = torch.stack([counter_uniform(index, k, self.seed) for k in range(4)], -1)
        else:
            cell = patch * self.carrier.NB + bins
            shift = torch.stack([counter_uniform(cell, k, self.seed) for k in range(4)], -1)
            q = torch.frac(shift + (local - self._bin_start[bins]).to(DT)[:, None] * self._alpha)
        return patch, bins, q

    def _hold(self, carrier):
        """Evaluate every record's sender ray at the carrier's current poses and keep it in the object frame of its
        surface."""
        t0 = time.time()
        inverse = torch.stack([m[1] for m in carrier._matrices])
        for s in range(0, self.count, CHUNK):
            index = torch.arange(s, min(s + CHUNK, self.count), device=carrier.device)
            patch, bins, q = self.sender(index)
            point, _, w = carrier.rays(patch, bins, q)
            m = inverse[carrier.patch_surface[patch]]
            self.origin[index] = (torch.einsum("nij,nj->ni", m[:, :3, :3], point) + m[:, :3, 3]).to(torch.float32)
            self.direction[index] = torch.einsum("nij,nj->ni", m[:, :3, :3], w).to(torch.float32)
        torch.cuda.synchronize()
        self.held, self.hold_s = True, time.time() - t0

    def _rays(self, carrier, index, sender=None):
        """World origin and direction of the sender rays of the records ``index`` at the carrier's current poses."""
        if self.rays == "stored":
            pose = torch.stack([m[0] for m in carrier._matrices])
            m = pose[carrier.patch_surface[index // self.block]]
            point = torch.einsum("nij,nj->ni", m[:, :3, :3], self.origin[index].to(DT)) + m[:, :3, 3]
            w = torch.einsum("nij,nj->ni", m[:, :3, :3], self.direction[index].to(DT))
            return point, w / torch.linalg.norm(w, dim=-1, keepdim=True)
        patch, bins, q = sender if sender is not None else self.sender(index)
        point, _, w = carrier.rays(patch, bins, q)
        return point, w

    def _trace(self, adapter, carrier, index):
        for s in range(0, len(index), CHUNK):
            rows = index[s:s + CHUNK]
            point, w = self._rays(carrier, rows)
            self._store(adapter, carrier, rows, depart(point, w, torch.ones_like(point)))

    def build(self, adapter, carrier=None):
        """Trace every record in the adapter's scene (full build). Returns the seconds (with ``rays="stored"`` the
        first build also evaluates and keeps the sender rays: ``hold_s`` of the seconds)."""
        carrier = carrier or self.carrier
        self._check(carrier)
        t0 = time.time()
        if self.rays == "stored" and not self.held:
            self._hold(carrier)
        self.revision += 1
        self._trace(adapter, carrier, torch.arange(self.count, device=carrier.device))
        self.carrier, self.pose = carrier, _pose(carrier)
        torch.cuda.synchronize()
        return time.time() - t0

    def update(self, adapter, carrier, pad=1e-3):
        """Selective rebuild for the carrier's current poses (the same addresses, some surfaces moved rigidly since
        the table was traced): traces the records of causes A, B and C again. Returns counts and seconds."""
        self._check(carrier)
        dev = carrier.device
        torch.cuda.synchronize()
        t0 = time.time()
        moved = self._moved(carrier)
        out = dict(records=self.count, moved=[carrier.specs[i].shape_id for i in moved], A=0, B=0, C=0, traced=0, changed=0)
        if not moved:
            out.update(test_s=time.time() - t0, trace_s=0.0)
            return out
        flag = torch.zeros(len(carrier.specs) + 1, dtype=torch.bool, device=dev)
        flag[moved] = True
        boxes = _bounds(adapter, carrier, moved, pad)
        todo = []
        for s in range(0, self.count, CHUNK):
            index = torch.arange(s, min(s + CHUNK, self.count), device=dev)
            if self.rays == "stored":
                patch = index // self.block
            else:
                patch, bins, q = self.sender(index)
            a = flag[carrier.patch_surface[patch]]
            hit = self.surface[index].long()
            b = ~a & (hit >= 0) & flag[hit.clamp(0, len(carrier.specs))]
            rest = torch.nonzero(~a & ~b)[:, 0]
            c = torch.zeros_like(a)
            if len(rest):                       # static sender, static hit: the old ray is still the ray
                point, w = self._rays(carrier, index[rest], None if self.rays == "stored" else (patch[rest], bins[rest], q[rest]))
                c[rest] = _segment_meets(point, w, self.t[index[rest]].to(DT).clamp_max(FAR) + 2e-3, boxes)
            out["A"] += int(a.sum()); out["B"] += int(b.sum()); out["C"] += int(c.sum())
            todo.append(index[a | b | c])
        todo = torch.cat(todo)
        torch.cuda.synchronize()
        t1 = time.time()
        before = dict(patch=self.patch[todo].clone(), bin=self.bin[todo].clone(), q=self.q[todo].clone())
        self.revision += 1
        self._trace(adapter, carrier, todo)
        same = (before["patch"] == self.patch[todo]) & ((before["patch"] < 0) | ((before["bin"] == self.bin[todo])
                & ((before["q"] - self.q[todo]).abs().amax(-1) <= 1e-5)))
        self.carrier, self.pose = carrier, _pose(carrier)
        torch.cuda.synchronize()
        out.update(traced=int(len(todo)), changed=int((~same).sum()), test_s=t1 - t0, trace_s=time.time() - t1)
        return out

    def apply(self, outgoing, incident, chunk=1 << 20):
        """incident += C outgoing through the records (see the module text). Returns incident."""
        if getattr(outgoing, "exits", None) is not None and outgoing.exits.specs():
            raise NotImplementedError("domain exits kept as rays are not carried by coupling records")
        lattice, nb = outgoing.lattice, self.carrier.NB
        volume = outgoing._node_volume
        if outgoing.carrier.NP != self.carrier.NP or outgoing.carrier.NB != nb:
            raise ValueError("the state's addresses differ from the records'")
        for s in range(0, self.count, chunk):
            index = torch.nonzero(self.patch[s:s + chunk] >= 0)[:, 0] + s
            if not len(index):
                continue
            patch, bins, q = self.sender(index)
            node, weight = lattice.stencil(q)
            local = outgoing.values[(patch * nb + bins)[:, None] * lattice.per + node].to(DT)
            flux = (local * (weight / volume[node])[:, :, None]).sum(1) / self.per_bin[bins][:, None]
            incident.add(self.patch[index].long(), self.bin[index].long(), self.q[index].to(DT), flux)
        return incident


class SourceRecords(_Table):
    """The emitters' packets as records: ``launches`` launches of ``count`` packets with the streams of
    ``coupling.source_state``; each packet keeps its receiver endpoint and its flux."""

    def __init__(self, carrier, count, launches, seed):
        super().__init__(carrier, int(count) * int(launches))
        self.per_launch, self.launches, self.seed = int(count), int(launches), int(seed)
        self.flux = torch.zeros((self.count, 3), dtype=torch.float32, device=carrier.device)

    def nbytes(self):
        return super().nbytes() + self.flux.numel() * 4

    def _emit(self, adapter, launch):
        adapter.reseed((self.seed + launch) * 100003 + 1)
        return emit(adapter, self.per_launch, rng(self.per_launch, self.seed + launch))

    def _trace(self, adapter, carrier, launch, lanes=None):
        packets = self._emit(adapter, launch)
        base = launch * self.per_launch
        if lanes is None:
            rows = torch.arange(base, base + self.per_launch, device=carrier.device)
            self.flux[rows] = to_torch_rgb(packets.flux).to(torch.float32)
        else:
            keep = mi.UInt32(mi.Int32(lanes.to(torch.int32)))
            packets = type(packets)(dr.gather(mi.Point3f, packets.origin, keep), dr.gather(mi.Vector3f, packets.direction, keep),
                                    dr.gather(mi.Color3f, packets.flux, keep))
            rows = lanes + base
        self._store(adapter, carrier, rows, packets)

    def build(self, adapter, carrier=None):
        carrier = carrier or self.carrier
        self._check(carrier)
        t0 = time.time()
        self.revision += 1
        for launch in range(self.launches):
            self._trace(adapter, carrier, launch)
        self.carrier, self.pose = carrier, _pose(carrier)
        torch.cuda.synchronize()
        return time.time() - t0

    def update(self, adapter, carrier, pad=1e-3):
        self._check(carrier)
        dev = carrier.device
        t0 = time.time()
        moved = self._moved(carrier)
        out = dict(records=self.count, moved=[carrier.specs[i].shape_id for i in moved], A=0, B=0, C=0, traced=0, changed=0)
        if not moved:
            out.update(test_s=time.time() - t0, trace_s=0.0)
            return out
        flag = torch.zeros(len(carrier.specs) + 1, dtype=torch.bool, device=dev)
        flag[moved] = True
        boxes = _bounds(adapter, carrier, moved, pad)
        todo = []
        for launch in range(self.launches):
            packets = self._emit(adapter, launch)
            base = launch * self.per_launch
            hit = self.surface[base:base + self.per_launch].long()
            b = (hit >= 0) & flag[hit.clamp(0, len(carrier.specs))]
            c = ~b & _segment_meets(to_torch3(packets.origin), to_torch3(packets.direction),
                                    self.t[base:base + self.per_launch].to(DT).clamp_max(FAR) + 2e-3, boxes)
            out["B"] += int(b.sum()); out["C"] += int(c.sum())
            todo.append(torch.nonzero(b | c)[:, 0])
            del packets
            release_device_memory()
        torch.cuda.synchronize()
        t1 = time.time()
        self.revision += 1
        for launch, lanes in enumerate(todo):
            if not len(lanes):
                continue
            rows = lanes + launch * self.per_launch
            before = (self.patch[rows].clone(), self.bin[rows].clone(), self.q[rows].clone())
            self._trace(adapter, carrier, launch, lanes)
            same = (before[0] == self.patch[rows]) & ((before[0] < 0) | ((before[1] == self.bin[rows])
                    & ((before[2] - self.q[rows]).abs().amax(-1) <= 1e-5)))
            out["changed"] += int((~same).sum())
            out["traced"] += int(len(lanes))
        self.carrier, self.pose = carrier, _pose(carrier)
        torch.cuda.synchronize()
        out.update(test_s=t1 - t0, trace_s=time.time() - t1)
        return out

    def apply(self, incident, chunk=1 << 21):
        """incident += s: the source projection (mean over the launches). Returns incident."""
        for s in range(0, self.count, chunk):
            index = torch.nonzero(self.patch[s:s + chunk] >= 0)[:, 0] + s
            if len(index):
                incident.add(self.patch[index].long(), self.bin[index].long(), self.q[index].to(DT),
                             self.flux[index].to(DT) / self.launches)
        return incident


def compare(a, b, carrier, tolerance=1e-4, chunk=1 << 21):
    """Two snapshots of one table on one carrier: counts of records with identical receiver endpoints, with the same
    receiver surface point within ``tolerance`` (world units), and of the others (their rows are returned)."""
    count = len(a["patch"])
    out = dict(records=count, identical=0, same_point=0, different=0, valid_a=int((a["patch"] >= 0).sum()), valid_b=int((b["patch"] >= 0).sum()))
    different = []
    dev = carrier.device
    for s in range(0, count, chunk):
        sl = slice(s, s + chunk)
        pa, pb = a["patch"][sl].to(dev), b["patch"][sl].to(dev)
        ba, bb, qa, qb = a["bin"][sl].to(dev), b["bin"][sl].to(dev), a["q"][sl].to(dev), b["q"][sl].to(dev)
        same = (pa == pb) & ((pa < 0) | ((ba == bb) & (qa == qb).all(-1)))
        out["identical"] += int(same.sum())
        rest = torch.nonzero(~same)[:, 0]
        if not len(rest):
            continue
        both = rest[(pa[rest] >= 0) & (pb[rest] >= 0)]
        near = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        if len(both):
            xa = carrier.rays(pa[both].long(), ba[both].long(), qa[both].to(DT))[0]
            xb = carrier.rays(pb[both].long(), bb[both].long(), qb[both].to(DT))[0]
            ok = torch.linalg.norm(xa - xb, dim=-1) <= tolerance
            near[(pa[rest] >= 0) & (pb[rest] >= 0)] = ok
        out["same_point"] += int(near.sum())
        out["different"] += int((~near).sum())
        different.append(rest[~near] + s)
    out["rows"] = torch.cat(different) if different else torch.zeros(0, dtype=torch.long, device=carrier.device)
    return out
