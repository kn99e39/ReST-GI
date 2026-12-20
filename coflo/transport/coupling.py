"""State construction and sampled free-space coupling C(G).

States live on a SurfaceCarrier. Incident states are keyed by the direction toward the source (away from the
surface), outgoing states by the departure direction; both are radiance fields per (patch, bin, q).

  encode(field, carrier, surface, point, direction, flux)   add packets to a state
  decode(field, carrier, count, generator)                   draw packets from a state (flux-proportional)
  source_state(adapter, carrier, field, count, launches, seed)  s_t: direct incidence of the emitters
  couple(adapter, carrier, outgoing, incident, count, generator) incident += C(G) outgoing (manuscript Eq. 9)

Coupling samples the outgoing state into rays, intersects the current geometry and encodes the hits at the
receiver addresses (back-side hits are dropped: they belong to no exterior hemisphere). Its variance falls with
the sample count; the cost scales with it.
"""

import torch

from ..physical.emission import emit
from ..physical.interop import rng
from ..physical.tracing import depart, incidence, intersect

CHUNK = 1 << 20


def encode(field, carrier, surface, point, direction, flux):
    for s in range(0, len(surface), CHUNK):
        sl = slice(s, s + CHUNK)
        patch, bins, q, _ = carrier.address(surface[sl], point[sl], direction[sl])
        field.add(patch, bins, q, flux[sl])


def decode(field, carrier, count, generator):
    """Draw packets: (spec index, point, direction away from the surface, flux), or None for an empty state."""
    patch, bins, q, flux = (field.draw if hasattr(field, "draw") else field.sample)(count, generator)
    if len(patch) == 0:
        return None
    p, _, w = carrier.rays(patch, bins, q)
    return carrier.patch_surface[patch], p, w, flux


def encode_incidence(field, carrier, inc):
    sel = inc.front
    encode(field, carrier, inc.surface[sel], inc.point[sel], inc.toward[sel], inc.flux[sel])


def source_state(adapter, carrier, field, count, launches, seed):
    """Source projection s_t (manuscript Eq. 11, functional form): the emitters' direct incidence on the carrier,
    averaged over launches of count packets (each launch carries the full emitted power)."""
    for s in range(launches):
        adapter.reseed((seed + s) * 100003 + 1)
        packets = emit(adapter, count, rng(count, seed + s))
        si, index, valid = intersect(adapter, packets)
        encode_incidence(field, carrier, incidence(si, index, packets, valid))
    field.values /= launches
    return field


def couple(adapter, carrier, outgoing, incident, count, generator):
    """incident += C(G) outgoing, estimated with count rays drawn from the outgoing state."""
    drawn = decode(outgoing, carrier, count, generator)
    if drawn is None:
        return incident
    _, point, w, flux = drawn
    packets = depart(point, w, flux)
    si, index, valid = intersect(adapter, packets)
    encode_incidence(incident, carrier, incidence(si, index, packets, valid))
    return incident


def new_generator(seed):
    return torch.Generator(device="cuda").manual_seed(int(seed))
