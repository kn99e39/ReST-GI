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


def _sync():
    torch.cuda.synchronize()
    return time.time()


def coflo_response(adapter, carrier, operators, spatial, emit, *, launches, packets, seed, generator=None,
                   geometry=None):
    """Builds the outgoing states and hands each to emit(name, field) as soon as it exists (names: single, learned,
    explicit; learned and explicit need a generator); the caller reads or stores it, and it is dropped afterwards.
    An outgoing (5, 11) state is 2.3 KB per address (about 3 GB for 1,300 patches), so at most two stay resident;
    the Single-flight state waits on the host while the Global part is built. Returns the timings."""
    t = {}
    t0 = _sync()
    s = source_state(adapter, carrier, FunctionalField(carrier, 7, 7), packets, launches, seed)
    t1 = _sync(); t["source"] = t1 - t0
    q = apply_response(s, operators, spatial)
    t2 = _sync(); t["response_q"] = t2 - t1
    E1 = _couple(adapter, carrier, q, launches, packets, seed + 101)
    del q
    t3 = _sync(); t["couple_E1"] = t3 - t2
    single = apply_response(E1, operators, spatial)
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
    SE = apply_response(E, operators, spatial)
    del E
    t6 = _sync(); t["response_E"] = t6 - t5
    incident = _couple(adapter, carrier, SE, launches, packets, seed + 303)
    del SE
    learned = apply_response(incident, operators, spatial)
    del incident
    t7 = _sync(); t["couple_response_learned"] = t7 - t6
    emit("learned", learned)
    del learned
    t7 = _sync()
    single = FunctionalField(carrier, 5, 11, values=host.to(carrier.device))
    del host
    incident = _couple(adapter, carrier, single, launches, packets, seed + 202)
    del single
    explicit = apply_response(incident, operators, spatial)
    del incident
    t["couple_response_explicit"] = _sync() - t7
    emit("explicit", explicit)
    return t


def explicit_orders(adapter, carrier, operators, spatial, start, first, last, *, launches, packets, seed):
    """Diagnostic arm (not production): b_(k+1) = S C b_k from the state b_first = start, yielding (k, b_k) for
    k = first + 1 .. last. Only the current order stays resident."""
    prev = start
    for k in range(first + 1, last + 1):
        prev = apply_response(_couple(adapter, carrier, prev, launches, packets, seed + 1000 * k), operators, spatial)
        yield k, prev
