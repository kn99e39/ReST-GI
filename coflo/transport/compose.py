"""Scene-level CoFLO response on functional states (WL139 decisions 2 and 3, B2b).

Production path for one configuration (camera independent):

  s        = source state (incident, 7 x 7)                         source_state
  q        = S s                                                    first response (outgoing, 5 x 11)
  E1       = C q                                                    explicit first flight (incident)
  single   = S E1                       = b_2                       Single-flight state (read by H)
  E        = generator(geometry, s)                                 learned incident Global state
  G        = S (E1 + E)                 ~ b_2 + ... + b_(D-2)
  global   = S C G                      ~ b_3 + ... + b_(D-1)

R = single + global is the remaining outgoing state read by the camera's H buffer. The Global outgoing state is
returned as its two parts, explicit = S C single (b_3, explicit composition of the learned responses) and
learned = S C S E (the learned Global contribution), so the learned higher-order contribution is measured on its
own; production couples q and G together (coflo_total: R = S (E1 + C G) = S C (q + G) as one state).

read (coflo.transport.material_readout.MaterialReadout): the states a composition hands to a reader are then read
states: their last response applies no material pattern on the lattice, the reader applies group and scale at its
read point (the first-hit readout reads the state at the surface point itself). The states that are coupled further
stay outgoing states.

S stands for the intrinsic responses of all domains: the surface groups' operators and, where present, the domain
operators on their boundaries (`medium`: one operator or a list), such as the medium operator M
(coflo.transport.medium) or the dielectric domain D (coflo.transport.domain). Split states made with a medium's compiled response
(coflo.transport.medium_factor) hold its numbers on its boundary, and it works on these.

chains (coflo.transport.delta_chains.DeltaChains; coflo_total, explicit_total): for a first-hit reader that takes the
source's light through delta events (glass, mirrors, narrow lobes) from ray records. A path source -> chain surface ->
.. -> y is then of the order n = 1 at y and the reader's; the states hold what follows it:

  q   = S s        without the source's light on the chain surfaces
  G   = S (E1 + c + E)      c: the chains' arrivals, projected on the incident lattice
  R   = S (E1 + C G)        c is not in it: the reader has it. Only on the boundary of a domain that is read from the
                            state (a medium), where every order comes from the state, c is added here as well

The learned E holds every event sequence of its orders (e_3 and on), among them the light through chains of two and more
events. So with a generator c holds the chains of one event, and the reader's records chains of at most two (three and
more come out of E through C G): made with events=GLOBAL_CHAIN. Without a generator nothing else holds a chain, and
the records may be of any length. The reader never reads a chain surface, so a domain operator there is applied to the
states that are coupled on, not in the last response; with split states the last coupling brings no light there, and the
read state is made without these surfaces (SplitResponse.readout(unread=)).

Diagnostic arm (not production): explicit repeated composition b_(k+1) = S C b_k up to D - 1.

State lattices: without a layout every state is dense, (7, 7) incident and (5, 11) outgoing nodes on every patch.
With a StateLayout (coflo.transport.layout) every patch has its own lattices; the steps are the same, each on the
blocks of the layout. Domain operators (media, dielectrics) work on the reference lattices of their boundary patches: a
layout keeps these patches on them (StateLayout.from_groups fixed=), and a layout that does not is refused. States with
domains stay on the device.

A generator starts from the source state s, or, when it says so (its attribute ``start`` is "E1"), from the explicit first
flight: E = generator(geometry, E1). E holds the same orders in both cases. With chains, E1 there holds the chains' light c,
as the states that are coupled on do. Such a generator reads the state's direction on every patch: dense states or a layout.

Chains that do not stand at the carrier's present poses are traced within the composition, when the first coupling is on its way to the
device: c is not needed before, and recording the kernel that follows the rays takes the host some milliseconds, in which the device
now has the first response and the first coupling to do. An edit of a light does not show in the poses; after one the caller sets
their ``revision`` to None.

states (coflo.transport.split_states.SplitResponse; coflo_total, explicit_total): the direction is kept only as far as
a patch's response uses it; a diffuse patch holds its flux per spatial node alone, a glossy one some tens of numbers. The steps are the same. The
response object holds the operators and the spatial weights (the arguments of these names are then not used) and
belongs to the surfaces, not to their poses, so one object serves every edit. read is then its readout().
"""

import contextlib
import time

import torch

from ..physical.interop import make_room, release_device_memory
from ..physical.stages import Stages
from ..physical.tracing import Incidence, depart, incidence, intersect
from .coupling import BoundaryRays, _capture, couple, couple_stream, divide_field, encode_incidence, new_generator, source_state
from .field import FunctionalField
from .operator import apply_response


GLOBAL_CHAIN = 2                    # events of the longest chain a reader takes from records beside a learned Global state


def _start(generator):
    """The incident state a Global generator starts from: "s" or "E1" (see the module text)."""
    start = getattr(generator, "start", "s")
    if start not in ("s", "E1"):
        raise ValueError(f"a generator starts from s or from E1, not from {start!r}")
    return start


def _domains(medium):
    return medium if isinstance(medium, (list, tuple)) else ([] if medium is None else [medium])


def _ray_specs(medium):
    """Boundaries whose domain operator takes ray-level incidence."""
    return [d.spec for d in _domains(medium) if getattr(d, "interface", "state") == "rays"]


def _incident(carrier, layout, host=None):
    """An incident state (empty, or on host value blocks moved to the device)."""
    if layout is None:
        return FunctionalField(carrier, 7, 7, values=None if host is None else host[0].to(carrier.device))
    if layout.storage == "host":
        return layout.incident_field(host)
    return layout.incident_field(None if host is None else [b.to(carrier.device) for b in host])


def _outgoing(carrier, layout, host):
    if layout is None:
        return FunctionalField(carrier, 5, 11, values=host[0].to(carrier.device))
    if layout.storage == "host":
        return layout.outgoing_field(host)
    return layout.outgoing_field([b.to(carrier.device) for b in host])


def _couple(adapter, carrier, outgoing, launches, packets, seed, medium=None, chunk=1 << 20, layout=None,
            coupling=None, into=None, over=False, states=None, unread=None, seen=False, later=False):
    """E = C outgoing; the rays reaching ray-interface domain boundaries are also kept (incident.boundary). Domain
    exits kept as rays (outgoing.exits) are traced as they are, in place of their boundary rows of the outgoing
    state, which are excluded from the sampled coupling.

    coupling: an object with apply(outgoing) -> incident that stands for C of this pose without tracing
    (coflo.transport.link_coupling.LinkCoupling); launches, packets and seed are then not used.
    into: an incident state to add E to (dense states) in place of a new one; over: E takes the place of what it holds.
    states: the SplitResponse of split states; packets are drawn from the dense form of the outgoing state.
    unread: [NP] bool, patches on which E is not used (a coupling object may leave them out).
    seen: E is looked at point by point and not coupled on (a coupling object may say more of how it lies over a patch, LinkCoupling.apply).
    later: a coupling object that can (``writes_later``) may leave what it brings to be written with what comes next: the caller adds the learned state, or answers E."""
    if coupling is not None:
        if layout is not None:
            raise NotImplementedError("a coupling object on a state layout")
        if _ray_specs(medium) or getattr(outgoing, "exits", None) is not None:
            raise NotImplementedError("a coupling object with ray-interface domains or exit rays")
        return coupling.apply(outgoing, *(() if into is None else (into,)), **({} if unread is None else dict(unread=unread)),
                              **({} if not over else dict(over=True)), **(dict(seen=True) if seen and getattr(coupling, "fans", False) else {}),
                              **(dict(later=True) if later and getattr(coupling, "writes_later", False) else {}))
    if over:
        into.values.zero_()
    if states is not None:
        if _ray_specs(medium):
            raise NotImplementedError("split states with ray-interface domains")
        outgoing, into = outgoing.dense(), states.incident() if into is None else into
    incident = _incident(carrier, layout) if into is None else into
    streamed = getattr(outgoing, "streamed", False)
    launched = 1 if streamed else launches          # a host-resident state is drawn once for all launches (see below)
    if into is not None:
        into.values.mul_(launched)                  # the sum over the launches is divided as a whole below
    specs = _ray_specs(medium)
    capture = BoundaryRays(specs) if specs else None
    exits = getattr(outgoing, "exits", None)
    exit_specs = exits.specs() if exits is not None else []
    held = []
    if exit_specs:
        for s in exit_specs:
            v, rows, _ = outgoing.rows(torch.nonzero(carrier.patch_surface == s)[:, 0])
            held.append((v, rows, v[rows].clone()))
            v[rows] = 0
    try:
        gen = new_generator(seed)
        if streamed:        # all launches in one pass over the state: every ray carries total / (packets * launches)
            couple_stream(adapter, carrier, outgoing, incident, packets * launches, gen, capture, batch=packets)
            incident.flush()
        else:
            for _ in range(launches):
                couple(adapter, carrier, outgoing, incident, packets, gen, capture)
    finally:
        for v, rows, saved in held:
            v[rows] = saved
    divide_field(incident, launched)
    for s in exit_specs:                    # exit flux is already per launch
        point, direction, flux = exits.get(s)
        for c0 in range(0, len(point), chunk):
            sl = slice(c0, c0 + chunk)
            pk = depart(point[sl], direction[sl], flux[sl])
            si, index, valid = intersect(adapter, pk)
            inc = incidence(si, index, pk, valid)
            encode_incidence(incident, carrier, inc)
            if capture is not None:         # BoundaryRays divides by its launches
                capture.add(Incidence(inc.surface, inc.point, inc.toward, inc.flux * launched, inc.front))
    _capture(incident, capture, launched)
    return incident


def _source(adapter, carrier, packets, launches, seed, medium=None, layout=None, field=None):
    specs = _ray_specs(medium)
    return source_state(adapter, carrier, _incident(carrier, layout) if field is None else field, packets, launches, seed,
                        BoundaryRays(specs) if specs else None)


def _source_of(adapter, carrier, packets, launches, seed, medium, coupling, states, learned, source=None, unread=None):
    """The source state of a composition as one state: from ``source`` (see coflo_total), from the coupling object when it
    holds the emitting surfaces, else from traced packets. learned: a generator reads it (a split state then keeps the bin
    moments). unread: patches whose rows are left out of the responses. A ``source`` with the attribute ``own`` brings its state itself."""
    if getattr(source, "own", False):
        return source(adapter, None, unread=unread)
    field = None if states is None else states.incident(moments=learned)
    if source is not None:
        return source(adapter, _incident(carrier, None) if field is None else field, unread=unread)
    if coupling is not None and getattr(coupling, "has_sources", False):
        return coupling.source() if field is None else coupling.source(field)
    return _source(adapter, carrier, packets, launches, seed, medium, None, field)


def _directed(state):
    """The part of a state that domain operators work on: a split state's rows with direction (a domain's boundary keeps
    them), any other state itself."""
    return state.full if hasattr(state, "split") else state


def _respond(incident, operators, spatial, medium, adapter, launches, packets, seed, layout=None, read=None,
             seen=True, part=None, skip=(), out=None, states=None):
    """Intrinsic responses of every domain: surface groups through their operators, domain boundaries through their
    domain operators. read: the response as a read state (see the module text); the domain operators' outgoing states
    are the same in both forms.
    seen=False: the result is only coupled on, never read at a point. part="read": without the terms a reader that
    continues delta events follows itself (_continued adds them). Both are passed to the domain operators that take
    them (response_options); the others apply their whole response. skip: boundary surfaces whose domain operator is
    left out (no incidence there, or nobody reads it). out: an outgoing state to add the responses to in place of a new
    one (not with read). states: the SplitResponse of split states."""
    if read is not None:
        out = read.respond(incident, operators)
    elif states is not None:
        out = states.respond(incident, out)
    else:
        out = apply_response(incident, operators, spatial, out, layout=layout)
    for k, dom in enumerate(_domains(medium)):
        if dom.spec in skip:
            continue
        options = getattr(dom, "response_options", None)
        options = {} if options is None else options(seen=seen, part=part)
        if states is not None and states.holds(dom):
            states.through(dom, incident, out, **options)
        else:
            dom(_directed(incident), _directed(out) if read is None else out.base, adapter=adapter, launches=launches, packets=packets, seed=seed + 31 * k, **options)
    return out


def _splits(medium):
    """True if a domain operator has terms that a reader continues itself (delta events of the domain)."""
    return any(getattr(d, "continued", ()) and hasattr(d, "response_options") for d in _domains(medium))


def _continued(incident, out, medium, adapter, launches, packets, seed, states=None):
    """Adds to ``out`` = _respond(incident, ..., seed, part="read") the terms that were left to the reader, from the
    same draws: the sum is the whole response _respond(incident, ..., seed)."""
    for k, dom in enumerate(_domains(medium)):
        if getattr(dom, "continued", ()) and hasattr(dom, "response_options"):
            options = dom.response_options(part="continued")
            if states is not None and states.holds(dom):
                states.through(dom, incident, out, **options)
            else:
                dom(_directed(incident), _directed(out), adapter=adapter, launches=launches, packets=packets, seed=seed + 31 * k, **options)
    return out


class _Chains:
    """What the chains (DeltaChains, or None) change in a composition (see the module text)."""

    def __init__(self, chains, carrier, medium, learned, read=None):
        self.on = chains is not None and not chains.empty
        self.chains, self.carrier, self.skip, self.rows, self.unread = chains, carrier, (), None, None
        unread = getattr(read, "unread", None)                  # patches the read state was made without
        if unread is not None and not (self.on and chains.covers(unread)):
            raise ValueError("the read state is made without surfaces that are no chain surfaces here")
        if not self.on:
            return
        if learned and chains.events > GLOBAL_CHAIN:
            raise ValueError(f"beside a learned Global state the chains must be made with events={GLOBAL_CHAIN}")
        self.events = 1 if learned else None
        self.unread, self.rows, self.skip = chains.unread, chains.patches, chains.specs
        read = tuple(d.spec for d in _domains(medium) if d.spec not in self.skip)   # boundaries read from the state
        self.state_read = chains.patches_of(read) if read else None

    def trace(self, received):
        """The chains at the carrier's present poses, if they are not there yet. received: see DeltaChains.trace. Returns whether they were traced."""
        if not self.on or self.chains.revision == self.carrier.pose_revision:
            return False
        self.chains.trace(received=received)
        return True

    @contextlib.contextmanager
    def off(self, incident):
        """The incident state without its rows on the chain surfaces (put back on leaving)."""
        if not self.on:
            yield incident
            return
        if hasattr(incident, "without"):
            with incident.without(self.unread):
                yield incident
            return
        view = incident.values.view(incident.carrier.NP, -1, 3)
        held = view[self.rows].clone()
        view[self.rows] = 0
        try:
            yield incident
        finally:
            view[self.rows] = held

    def add(self, incident):
        """incident += c, what the chains bring to the states that are coupled on."""
        if self.on:
            self.chains.incident(incident, events=self.events)

    def add_read(self, incident):
        """incident += c on the boundaries that are read from the state."""
        if self.on and self.state_read is not None:
            self.chains.incident(incident, patches=self.state_read)


def _check_layout(carrier, layout, medium):
    """A layout must keep the boundary patches of every domain on the reference lattices, in device memory."""
    if layout is None or not _domains(medium):
        return
    if layout.storage == "host":
        raise NotImplementedError("Domain operators on host-resident states")
    from .layout import INCIDENT, OUTGOING
    want = torch.tensor([*INCIDENT, *OUTGOING], device=carrier.device)
    for d in _domains(medium):
        if not bool((layout.sizes()[carrier.patch_surface == d.spec] == want).all()):
            raise ValueError(f"The layout must keep the boundary of the domain on surface {d.spec} on the reference lattices "
                             "(StateLayout.from_groups fixed=)")


def _sync():
    torch.cuda.synchronize()
    return time.time()


def _trim(wanted=3 << 30):
    """Give the device memory torch holds without using it back when the device has less than ``wanted`` bytes left: a
    generator pass leaves GBs in torch's cache, and the next states and Dr.Jit then do not fit the card (the build
    drops to shared memory and takes ten times as long)."""
    make_room(wanted)


def coflo_response(adapter, carrier, operators, spatial, emit, *, launches, packets, seed, generator=None,
                   geometry=None, medium=None, emit_q=False, arms=None, layout=None, coupling=None, read=None):
    """Builds the outgoing states and hands each to emit(name, field) as soon as it exists (names: single, learned,
    explicit; learned and explicit need a generator); the caller reads or stores it, and it is dropped afterwards.
    A dense outgoing (5, 11) state is 2.32 MB per patch (about 3 GB for 1,300 patches), so at most two stay resident;
    the Single-flight state waits on the host while the Global part is built. Returns the timings.

    arms: optional {name: generator} of further generators evaluated on the same states and coupling seed as
    the production generator (for example its untrained scale-only arm); each emits learned_<name>.

    coupling: C of this pose as an object (see _couple); without it every coupling is traced. A coupling object that
    also holds the scene's emitting surfaces (has_sources) gives the source state as well.

    read: a MaterialReadout; single, learned, explicit and the arms are then emitted as read states (one more response
    for single, whose outgoing state is still coupled). q stays the outgoing state."""
    _check_layout(carrier, layout, medium)
    t = {}
    t0 = _sync()
    if coupling is not None and getattr(coupling, "has_sources", False):
        if layout is not None:
            raise NotImplementedError("a source state from a coupling object with a state layout")
        if _ray_specs(medium):
            raise NotImplementedError("a source state from a coupling object with ray-interface domains")
        s = coupling.source()
    else:
        s = _source(adapter, carrier, packets, launches, seed, medium, layout)
    t1 = _sync(); t["source"] = t1 - t0
    R = lambda x, k: _respond(x, operators, spatial, medium, adapter, launches, packets, seed + 7 * k, layout)
    C = lambda x, k: _couple(adapter, carrier, x, launches, packets, seed + k, medium, layout=layout, coupling=coupling)
    # the last response of a state that is only read
    Rd = R if read is None else (lambda x, k: _respond(x, operators, spatial, medium, adapter, launches, packets,
                                                       seed + 7 * k, layout, read))
    q = R(s, 1)
    begin = {}                              # {start: the state} that the generators start from, on the host until then
    starts = set() if generator is None else {_start(g) for g in (generator, *(arms or {}).values())}
    if generator is not None:
        if "s" in starts:
            begin["s"] = s.blocks("cpu")
        del s
    t2 = _sync(); t["response_q"] = t2 - t1
    if emit_q or medium is not None:
        emit("q", q)                       # the camera reads q on domain boundaries (L1 at x1, L2 at x2)
    E1 = C(q, 101)
    del q
    if "E1" in starts:
        begin["E1"] = E1.blocks("cpu")
    t3 = _sync(); t["couple_E1"] = t3 - t2
    if read is not None:                    # the read state first: it is dropped before the outgoing one is built
        emit("single", Rd(E1, 2))
        if generator is None:
            return dict(t, response_single=_sync() - t3)
    single = R(E1, 2)
    del E1
    t4 = _sync(); t["response_single"] = t4 - t3
    if read is None:
        emit("single", single)
    if generator is None:
        return t
    t4 = _sync()
    host, single_exits = single.blocks("cpu"), getattr(single, "exits", None)
    del single
    from ..training.global_training import global_incident

    def learn(model):
        E = global_incident(model, geometry, _incident(carrier, layout, begin[_start(model)]))
        release_device_memory()             # the generator pass leaves GBs reserved in torch's cache; Dr.Jit needs them
        return E

    E = learn(generator)
    t5 = _sync(); t["generator"] = t5 - t4
    SE = R(E, 3)
    del E
    t6 = _sync(); t["response_E"] = t6 - t5
    incident = C(SE, 303)
    del SE
    learned = Rd(incident, 4)
    del incident
    t7 = _sync(); t["couple_response_learned"] = t7 - t6
    emit("learned", learned)
    del learned
    for name, other in (arms or {}).items():
        ta = _sync()
        E = learn(other)
        SE = R(E, 3)
        del E
        incident = C(SE, 303)
        del SE
        out = Rd(incident, 4)
        del incident
        t[f"arm_{name}"] = _sync() - ta
        emit(f"learned_{name}", out)
        del out
    begin.clear()
    t7 = _sync()
    single = _outgoing(carrier, layout, host)
    if single_exits is not None:
        single.exits = single_exits
    del host, single_exits
    incident = C(single, 202)
    del single
    explicit = Rd(incident, 5)
    del incident
    t["couple_response_explicit"] = _sync() - t7
    emit("explicit", explicit)
    return t


def _check_states(states, read, carrier):
    if states is not None:
        if states.carrier is not carrier:
            raise ValueError("the split responses belong to another carrier")
        if read is not None and getattr(read, "response", None) is not states:
            raise ValueError("with split states the read response is states.readout()")


def coflo_total(adapter, carrier, operators, spatial, *, launches, packets, seed, generator, geometry, medium=None,
                coupling=None, emit_q=None, read=None, step=None, continued=False, chains=None, states=None, source=None):
    """The remaining outgoing state R = single + global as one state, for a reader of the sum (the camera's H): the
    production path of the module text, which couples G once,

        q = S s,   E1 = C q,   E = generator(geometry, s),   G = S (E1 + E),   R = S (E1 + C G)

    S and C are linear, so R is single + explicit + learned of coflo_response, with three responses and two couplings
    in place of five and three. The steps are taken in the order E, q, E + E1, q + G, C (q + G) = E1 + C G, R, each
    added to the state that is there: beside s, only one incident and one outgoing state are held (a state of 1,300
    patches takes 2 to 4 GB). On split states E comes after E1: it is written over the same rows, and takes along what the coupling left to be written (split_states.Later).
    Dense states on the device (no state layout); domains on the state interface only.
    Without a generator (None) the Global part is absent: R = S E1, the Single-flight state. A generator that starts from E1
    (see the module text) is asked after the first coupling; one more incident state is then held beside E1.
    emit_q(q): called with q where a reader needs it (the camera reads q on domain boundaries).
    read: a MaterialReadout; R is then the read state (its last response is the read response, at no further cost).
    step(name): called after every finished step with its kind (a caller's progress report; it may raise to stop).
    continued=True: for a reader that continues the delta events of the domains itself (the first-hit camera with
    medium_through: the crossing of a medium without scattering). The q given to emit_q and R then hold, on the
    domain boundaries, only the terms that reader takes from the state; the states that are coupled hold all terms.
    chains: the scene's DeltaChains, for a reader that reads them (see the module text); they stand at the current poses afterwards.
    states: a SplitResponse, for states that keep the direction only where a response uses it (see the module text).
    source: a function (adapter, incident, unread) that adds the source state to an incident state
    (coflo.transport.direct_source.DirectSource.add); without it s comes from the coupling object or from packets.
    Returns (R, seconds per kind of step), before the device has done the work: reading the times waits for it (Stages)."""
    if _ray_specs(medium):
        raise NotImplementedError("the single-state composition with ray-interface domains")
    _check_states(states, read, carrier)
    from ..training.global_training import global_incident
    late = generator is not None and _start(generator) == "E1"
    if late and states is not None:
        raise NotImplementedError("a generator that starts from E1 on split states, which keep no direction on diffuse patches")
    part = "read" if continued and _splits(medium) else None
    chain = _Chains(chains, carrier, medium, generator is not None, read)
    t = Stages()

    def lap(name):
        t.lap(name)
        if step is not None:
            step(name)
            t.start()

    if states is not None and hasattr(generator, "ahead"):      # what it has to read from the device is asked before the device has other work (KeptFactors)
        generator.ahead(geometry)
        t.lap("generator")
    s = _source_of(adapter, carrier, packets, launches, seed, medium, coupling, states, generator is not None, source, chain.rows)
    lap("source")
    if states is not None and hasattr(generator, "ahead"):      # (from here on the generator's light is made beside the first flight)
        generator.ahead(geometry, s)
    S = lambda x, k, **kw: _respond(x, operators, spatial, medium, adapter, launches, packets, seed + 7 * k, None, states=states, **kw)
    C = lambda x, k, into=None, **kw: _couple(adapter, carrier, x, launches, packets, seed + k, medium, coupling=coupling, into=into, states=states, **kw)
    incident, after = None, generator is not None and not late and states is not None
    if generator is not None and not late and not after:
        incident = global_incident(generator, geometry, s)                              # E
        _trim(); lap("generator")
    with chain.off(s):
        out = _first_response(S, s, emit_q, part, medium, adapter, launches, packets, seed + 7, chain.skip, states)    # q
    received = getattr(s, "received", None)
    lap("response")
    incident = C(out, 101, incident, seen=generator is None, later=states is not None); lap("coupling")         # E1 + E, or E1 alone
    if after:
        incident = states.global_incident(generator, geometry, s, into=incident)        # E1 + E
        _trim(); lap("generator")
    del s
    if chain.trace(received):
        lap("chains")
    if generator is not None:
        chain.add(incident)
        if late:
            E = global_incident(generator, geometry, incident)
            incident.values.add_(E.values.to(incident.values.dtype))
            del E
            _trim(); lap("generator")
        out = S(incident, 3, seen=False, out=out); lap("response")                            # q + G
        C(out, 303, incident, over=True, unread=None if states is None else chain.unread, seen=True, later=states is not None); lap("coupling")       # C (q + G) = E1 + C G
    del out
    chain.add_read(incident)
    _trim()
    R = _respond(incident, operators, spatial, medium, adapter, launches, packets, seed + 7 * 4, None, read, part=part, skip=chain.skip,
                 states=states)
    lap("response")
    return R, t


def _first_response(S, s, emit_q, part, medium, adapter, launches, packets, seed, skip=(), states=None):
    """q = S s. With part="read" the reader's q (emit_q) is taken before the terms it continues itself are added."""
    if emit_q is None:
        return S(s, 1, seen=False, skip=skip)
    q = S(s, 1, part=part, skip=skip)
    emit_q(q)
    return q if part is None else _continued(s, q, medium, adapter, launches, packets, seed, states)


def explicit_total(adapter, carrier, operators, spatial, *, orders, launches, packets, seed, medium=None, coupling=None,
                   emit_q=None, read=None, step=None, continued=False, chains=None, states=None, source=None):
    """Diagnostic arm (not production) as one state for a reader of the sum: the orders b_2 + ... + b_orders of
    explicit_orders, b_2 = S E1 and b_(k+1) = S C b_k, summed on the incident side,

        R = S (E1 + C b_2 + ... + C b_(orders - 1))

    so the last response is applied once (read: as the read state). Dense states on the device; domains on the state
    interface only. step, continued, chains, states, source, and what is returned: as in coflo_total; a chain, however long,
    counts as one order."""
    if _ray_specs(medium):
        raise NotImplementedError("the single-state composition with ray-interface domains")
    _check_states(states, read, carrier)
    part = "read" if continued and _splits(medium) else None
    chain = _Chains(chains, carrier, medium, False, read)
    t = Stages()

    def lap(name):
        t.lap(name)
        if step is not None:
            step(name)
            t.start()

    s = _source_of(adapter, carrier, packets, launches, seed, medium, coupling, states, False, source, chain.rows)
    lap("source")
    S = lambda x, k, **kw: _respond(x, operators, spatial, medium, adapter, launches, packets, seed + 7 * k, None, states=states, **kw)
    C = lambda x, k: _couple(adapter, carrier, x, launches, packets, seed + k, medium, coupling=coupling, states=states)
    with chain.off(s):
        q = _first_response(S, s, emit_q, part, medium, adapter, launches, packets, seed + 7, chain.skip, states); lap("response")
    received = getattr(s, "received", None)
    del s
    total = C(q, 101); lap("coupling")
    del q
    if chain.trace(received):
        lap("chains")
    incident = total
    if chain.on and orders > 2:                                  # e_2 as the states that are coupled on see it
        incident = total.like([total.values.clone()])
        chain.add(incident)
    for k in range(2, orders):
        b = S(incident, 1000 * k + 1, seen=False); lap("response")           # b_k
        if incident is not total:
            del incident
        incident = C(b, 1000 * k); lap("coupling")               # C b_k
        del b
        total.values.add_(incident.values.to(total.values.dtype))
        _trim()
    chain.add_read(total)
    R = _respond(total, operators, spatial, medium, adapter, launches, packets, seed + 7 * 4, None, read, part=part, skip=chain.skip,
                 states=states)
    lap("response")
    return R, t


def explicit_orders(adapter, carrier, operators, spatial, start, first, last, *, launches, packets, seed, medium=None,
                    layout=None, coupling=None):
    """Diagnostic arm (not production): b_(k+1) = S C b_k from the state b_first = start, yielding (k, b_k) for
    k = first + 1 .. last. Only the current order stays resident: each order is dropped once it is coupled, so the
    caller must not keep the yielded state (nor start) past its next step."""
    _check_layout(carrier, layout, medium)
    prev = start
    del start
    for k in range(first + 1, last + 1):
        incident = _couple(adapter, carrier, prev, launches, packets, seed + 1000 * k, medium, layout=layout, coupling=coupling)
        del prev
        prev = _respond(incident, operators, spatial, medium, adapter, launches, packets, seed + 1000 * k + 1, layout)
        del incident
        yield k, prev
