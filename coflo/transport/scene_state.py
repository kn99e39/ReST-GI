"""Camera-independent transport state of one scene configuration (SceneState): ownership and lifecycle (WL139 Phase D).

A SceneState holds the outgoing functional states that coflo.transport.compose.coflo_response builds for one
configuration (names q, single, explicit, learned; see compose.py), with the identity of what they were built from:

  configuration   the scene configuration (geometry, lights, materials) the adapter reports, and a hash of the
                  carrier surfaces' poses
  parameters      hashes of the intrinsic (learned or compiled) parameters used: surface operators, generator,
                  domain operators

Lifecycle:
  build()         runs the CoFLO response once and keeps every emitted state on the host (an outgoing (5, 11) state
                  is about 2.3 KB per address, so states wait in host memory and go to the device one at a time)
  read()          evaluates any kept state at traced camera records (TransportCamera.trace); any number of cameras
                  read the same state without rebuilding it. The readout is the assembled (conforming) lumped
                  reconstruction (coflo.transport.readout); readout="lumped" reads the plain per-address lumped one.
                  A state on per-patch lattices (a StateLayout) has no assembled readout yet: it is read lumped,
                  and only when the caller says so (readout="lumped")
  matches()       whether the state was built for a given configuration and parameter identity; after an edit of
                  geometry or lights it does not match, and reading it is the stale-transport arm
  release()       drops the host copies

Nothing here depends on a camera. The state is indexed by the carrier's object-local addresses (patch, direction bin),
so a rigidly moved object keeps its addresses: a stale state can still be read after an edit, at the moved surfaces.
"""

import hashlib
import json
import time

import numpy as np
import torch

from .compose import coflo_response
from .field import FunctionalField
from .readout import assembled


def tensor_hash(tensors):
    """sha256 over a dict / list of tensors (stable order, float64 bytes)."""
    h = hashlib.sha256()
    items = sorted(tensors.items(), key=lambda kv: str(kv[0])) if isinstance(tensors, dict) else enumerate(tensors)
    for k, t in items:
        h.update(str(k).encode())
        h.update(t.detach().to("cpu", torch.float64).contiguous().numpy().tobytes())
    return h.hexdigest()


def module_hash(module):
    return tensor_hash({k: v for k, v in module.state_dict().items()}) if module is not None else None


def carrier_hash(carrier):
    """Hash of the carrier surfaces' kinds and poses (object-to-world matrices): changes under any rigid edit."""
    h = hashlib.sha256()
    for s in carrier.specs:
        h.update(f"{s.shape_id}|{s.kind}|".encode())
        h.update(np.asarray(s.to_world, np.float64).tobytes())
    return h.hexdigest()


class SceneState:
    def __init__(self, configuration, parameters, carrier, layout=None):
        self.configuration = json.loads(json.dumps(configuration, default=str))
        self.parameters = dict(parameters)
        self.carrier = carrier
        self.layout = layout                    # StateLayout of the kept states; None: dense (5, 11) states
        self.geometry = carrier_hash(carrier)
        self.fields, self.exits, self.timing, self.events = {}, {}, {}, []

    # ------------------------------------------------------------------------------------------------- lifecycle
    @classmethod
    def build(cls, adapter, carrier, operators, spatial, *, launches, packets, seed, configuration, parameters,
              generator=None, geometry=None, medium=None, keep=None, arms=None, layout=None,
              coupling=None):
        """Runs coflo_response once and keeps the emitted states (all, or the names in keep) on the host."""
        state = cls(configuration, parameters, carrier, layout)
        t0 = time.time()

        def emit(name, field):
            if keep is None or name in keep:
                state.fields[name] = state._host(field)
                state.exits[name] = getattr(field, "exits", None)

        state.timing = coflo_response(adapter, carrier, operators, spatial, emit, launches=launches, packets=packets,
                                      seed=seed, generator=generator, geometry=geometry, medium=medium,
                                      arms=arms, **{k: v for k, v in dict(layout=layout, coupling=coupling).items() if v is not None})
        state.timing["build_total"] = time.time() - t0
        state.events.append(dict(event="built", names=sorted(state.fields), seconds=state.timing["build_total"]))
        return state

    def _host(self, field):
        """Host copy of a state's values: one tensor (dense), or the list of its lattice-class blocks (layout)."""
        if self.layout is None:
            return field.values.detach().to("cpu", copy=True)
        return field.blocks("cpu", copy=not getattr(field, "streamed", False))    # a host-resident state is kept as it is

    def add(self, name, field):
        """Keeps another outgoing state of the same configuration (for example a diagnostic arm)."""
        self.fields[name] = self._host(field)
        self.exits[name] = getattr(field, "exits", None)

    def field(self, name):
        """The named state as a device FunctionalField holding the kept moments: (5, 11) when dense, else on the
        layout's outgoing lattices."""
        if self.layout is None:
            f = FunctionalField(self.carrier, 5, 11, values=self.fields[name].to(self.carrier.device))
        else:
            host = self.layout.storage == "host"
            f = self.layout.outgoing_field(self.fields[name] if host else [b.to(self.carrier.device) for b in self.fields[name]])
        if self.exits.get(name) is not None:
            f.exits = self.exits[name]
        return f

    def read(self, camera, samples, names, where="x2", medium_only=False, readout="assembled"):
        """{name: [res * res, 3]} readings of the kept states at a camera's traced records; one state on the device at
        a time. The camera's carrier must have the same addresses as this state's carrier. readout: "assembled" (the
        canonical readout, coflo.transport.readout) or "lumped" (plain per-address lumped evaluation). The assembled
        readout is defined on the dense (5, 11) lattice of analytic face grids; a state on a StateLayout (per-patch
        lattices, mesh patches) is read with readout="lumped" and refuses "assembled"."""
        if readout not in ("assembled", "lumped"):
            raise ValueError(f"unknown readout {readout!r}")
        if readout == "assembled" and self.layout is not None:
            raise NotImplementedError("The assembled readout is not defined for states on a StateLayout (per-patch "
                                      "lattices); read them with readout='lumped'")
        out = {}
        t0 = time.time()
        for name in names:
            f = self.field(name)
            if readout == "assembled":
                assembled(f)                 # on the device copy; the kept moments stay unchanged
            out[name] = camera.read(samples, f, where=where, medium_only=medium_only)
            del f
            torch.cuda.empty_cache()
        self.events.append(dict(event="read", names=list(names), where=where, readout=readout,
                                seconds=time.time() - t0))
        return out

    def matches(self, configuration, parameters, carrier):
        return (json.loads(json.dumps(configuration, default=str)) == self.configuration
                and dict(parameters) == self.parameters and carrier_hash(carrier) == self.geometry)

    def nbytes(self):
        blocks = [b for v in self.fields.values() for b in (v if isinstance(v, (list, tuple)) else [v])]
        return sum(b.numel() * b.element_size() for b in blocks)

    def release(self):
        self.fields.clear()
        self.exits.clear()
        self.events.append(dict(event="released"))

    def to_dict(self):
        """Host copy of the state with its identity (for keeping a pre-edit state across a rebuild)."""
        return dict(configuration=self.configuration, parameters=self.parameters, geometry=self.geometry,
                    fields=self.fields, exits=self.exits, timing=self.timing, events=self.events)

    @classmethod
    def from_dict(cls, d, carrier, layout=None):
        """A kept state read through another carrier with the same addresses (a rigidly edited configuration): its
        identity stays the one it was built for, so matches() reports it as stale there."""
        state = cls(d["configuration"], d["parameters"], carrier, layout)
        first = next(iter(d["fields"].values())) if d["fields"] else None
        if first is not None:
            if layout is None:
                same = first.shape[0] == carrier.NP * carrier.NB * 25 * 121
            else:
                same = [b.shape[0] for b in first] == [p.values.shape[0] for p in layout.outgoing_field().parts]
            if not same:
                raise ValueError("carrier addresses differ from the state's")
        state.geometry, state.fields, state.exits = d["geometry"], dict(d["fields"]), dict(d["exits"])
        state.timing, state.events = dict(d["timing"]), list(d["events"]) + [dict(event="restored")]
        return state

    def describe(self):
        return dict(configuration=self.configuration, parameters=self.parameters, geometry=self.geometry,
                    names=sorted(self.fields), bytes=self.nbytes(), timing=self.timing, events=self.events)
