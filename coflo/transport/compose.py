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
own; production couples G once.

S stands for the intrinsic responses of all domains: the surface groups' operators and, where present, the medium
operator M on the medium boundary (coflo.transport.medium).

Diagnostic arm (not production): explicit repeated composition b_(k+1) = S C b_k up to D - 1.
"""

import time

import torch

from .coupling import couple, new_generator, source_state
from .field import FunctionalField
from .operator import apply_response


def _couple(adapter, carrier, outgoing, launches, packets, seed):
    incident = FunctionalField(carrier, 7, 7)
    gen = new_generator(seed)
    for _ in range(launches):
        couple(adapter, carrier, outgoing, incident, packets, gen)
    incident.values /= launches
    return incident


def _respond(incident, operators, spatial, medium, adapter, launches, packets, seed):
    """Intrinsic responses of every domain: surface groups through S, the medium boundary through M."""
    out = apply_response(incident, operators, spatial)
    if medium is not None:
        medium(incident, out, adapter=adapter, launches=launches, packets=packets, seed=seed)
    return out


def _sync():
    torch.cuda.synchronize()
    return time.time()


def coflo_response(adapter, carrier, operators, spatial, emit, *, launches, packets, seed, generator=None,
                   geometry=None, medium=None, emit_q=False):
    """Builds the outgoing states and hands each to emit(name, field) as soon as it exists (names: single, learned,
    explicit; learned and explicit need a generator); the caller reads or stores it, and it is dropped afterwards.
    An outgoing (5, 11) state is 2.3 KB per address (about 3 GB for 1,300 patches), so at most two stay resident;
    the Single-flight state waits on the host while the Global part is built. Returns the timings."""
    t = {}
    t0 = _sync()
    s = source_state(adapter, carrier, FunctionalField(carrier, 7, 7), packets, launches, seed)
    t1 = _sync(); t["source"] = t1 - t0
    R = lambda x, k: _respond(x, operators, spatial, medium, adapter, launches, packets, seed + 7 * k)
    q = R(s, 1)
    t2 = _sync(); t["response_q"] = t2 - t1
    if emit_q or medium is not None:
        emit("q", q)                       # the camera reads q on the medium boundary (L1 at x1, L2 at x2)
    E1 = _couple(adapter, carrier, q, launches, packets, seed + 101)
    del q
    t3 = _sync(); t["couple_E1"] = t3 - t2
    single = R(E1, 2)
    del E1
    t4 = _sync(); t["response_single"] = t4 - t3
    emit("single", single)
    if generator is None:
        return t
    t4 = _sync()
    host = single.values.cpu()
    del single
    from ..training.global_training import global_incident
    E = global_incident(generator, geometry, s)
    del s
    t5 = _sync(); t["generator"] = t5 - t4
    SE = R(E, 3)
    del E
    t6 = _sync(); t["response_E"] = t6 - t5
    incident = _couple(adapter, carrier, SE, launches, packets, seed + 303)
    del SE
    learned = R(incident, 4)
    del incident
    t7 = _sync(); t["couple_response_learned"] = t7 - t6
    emit("learned", learned)
    del learned
    t7 = _sync()
    single = FunctionalField(carrier, 5, 11, values=host.to(carrier.device))
    del host
    incident = _couple(adapter, carrier, single, launches, packets, seed + 202)
    del single
    explicit = R(incident, 5)
    del incident
    t["couple_response_explicit"] = _sync() - t7
    emit("explicit", explicit)
    return t


def explicit_orders(adapter, carrier, operators, spatial, start, first, last, *, launches, packets, seed, medium=None):
    """Diagnostic arm (not production): b_(k+1) = S C b_k from the state b_first = start, yielding (k, b_k) for
    k = first + 1 .. last. Only the current order stays resident."""
    prev = start
    for k in range(first + 1, last + 1):
        prev = _respond(_couple(adapter, carrier, prev, launches, packets, seed + 1000 * k), operators, spatial, medium,
                        adapter, launches, packets, seed + 1000 * k + 1)
        yield k, prev
