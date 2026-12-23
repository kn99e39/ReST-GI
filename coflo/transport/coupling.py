"""State construction and sampled free-space coupling C(G).

States live on a SurfaceCarrier. Incident states are keyed by the direction toward the source (away from the
surface), outgoing states by the departure direction; both are radiance fields per (patch, bin, q).

  encode(field, carrier, surface, point, direction, flux)   add packets to a state
  decode(field, carrier, count, generator)                   draw packets from a state (flux-proportional)
  source_state(adapter, carrier, field, count, launches, seed)  s_t: direct incidence of the emitters
  couple(adapter, carrier, outgoing, incident, count, generator) incident += C(G) outgoing (manuscript Eq. 9)
  BoundaryRays(specs)                                          incident rays kept at ray level on domain boundaries

Coupling samples the outgoing state into rays, intersects the current geometry and encodes the hits at the
receiver addresses (back-side hits are dropped: they belong to no exterior hemisphere). Its variance falls with
the sample count; the cost scales with it.

Domain boundaries whose operator takes ray-level incidence (the dielectric domain, WL139 B2e) also receive the same
coupled or emitted rays through a BoundaryRays capture: the rays that reach those boundaries are kept, unprojected,
beside the incident state (field.boundary), because projecting them onto the incident lattice loses the directional
information that a delta interface maps sharply into exit position and direction. The incident state itself is
unchanged (it still holds those rows).
"""

import torch

from ..physical.emission import emit
from ..physical.interop import release_device_memory, rng
from ..physical.tracing import depart, incidence, intersect

CHUNK = 1 << 20


def divide_field(field, value):
    """Divide a state in place. A field with several value blocks provides divide_; any other field has .values."""
    if hasattr(field, "divide_"):
        field.divide_(value)
    else:
        field.values /= value


def encode(field, carrier, surface, point, direction, flux, prim=None):
    """prim: triangle index of each point, where the points are ray hits (mesh surfaces address by it)."""
    for s in range(0, len(surface), CHUNK):
        sl = slice(s, s + CHUNK)
        patch, bins, q, _ = carrier.address(surface[sl], point[sl], direction[sl], None if prim is None else prim[sl])
        field.add(patch, bins, q, flux[sl])


def decode(field, carrier, count, generator):
    """Draw packets: (spec index, point, direction away from the surface, flux), or None for an empty state."""
    patch, bins, q, flux = (field.draw if hasattr(field, "draw") else field.sample)(count, generator)
    if len(patch) == 0:
        return None
    p, _, w = carrier.rays(patch, bins, q)
    return carrier.patch_surface[patch], p, w, flux


class BoundaryRays:
    """Incident rays on the named domain boundaries (front side), at ray level: world hit point, travel direction
    and flux per launch; launches counts the launches whose rays were added (each carries the full power)."""

    def __init__(self, specs):
        self.specs = tuple(int(s) for s in specs)
        self.rows = {s: [] for s in self.specs}
        self.launches = 0

    def add(self, inc):
        for s in self.specs:
            m = (inc.surface == s) & inc.front
            if bool(m.any()):
                self.rows[s].append((inc.point[m], -inc.toward[m], inc.flux[m]))

    def get(self, spec):
        """(point, travel direction, flux / launches) of all rays on boundary spec, or None."""
        rows = self.rows.get(int(spec), [])
        if not rows or self.launches == 0:
            return None
        cat = lambda i: torch.cat([r[i] for r in rows])
        return cat(0), cat(1), cat(2) / self.launches


def _capture(field, capture, launches):
    if capture is not None:
        capture.launches += launches
        field.boundary = capture


def encode_incidence(field, carrier, inc):
    sel = inc.front
    encode(field, carrier, inc.surface[sel], inc.point[sel], inc.toward[sel], inc.flux[sel],
           None if inc.prim is None else inc.prim[sel])


def source_state(adapter, carrier, field, count, launches, seed, capture=None):
    """Source projection s_t (manuscript Eq. 11, functional form): the emitters' direct incidence on the carrier,
    averaged over launches of count packets (each launch carries the full emitted power). capture: a BoundaryRays
    that also keeps the rays reaching its domain boundaries (attached as field.boundary)."""
    for s in range(launches):
        adapter.reseed((seed + s) * 100003 + 1)
        packets = emit(adapter, count, rng(count, seed + s))
        si, index, valid = intersect(adapter, packets)
        inc = incidence(si, index, packets, valid)
        encode_incidence(field, carrier, inc)
        if capture is not None:
            capture.add(inc)
        del packets, si, index, valid, inc
        release_device_memory()
    divide_field(field, launches)
    _capture(field, capture, launches)
    return field


def couple(adapter, carrier, outgoing, incident, count, generator, capture=None):
    """incident += C(G) outgoing, estimated with count rays drawn from the outgoing state. capture: a BoundaryRays
    that also keeps the rays reaching its domain boundaries (the caller sets its launches)."""
    drawn = decode(outgoing, carrier, count, generator)
    if drawn is None:
        return incident
    _, point, w, flux = drawn
    packets = depart(point, w, flux)
    si, index, valid = intersect(adapter, packets)
    inc = incidence(si, index, packets, valid)
    encode_incidence(incident, carrier, inc)
    if capture is not None:
        capture.add(inc)
    return incident


def couple_stream(adapter, carrier, outgoing, incident, count, generator, capture=None, batch=1 << 22):
    """couple() with the count rays drawn window by window from the outgoing state (FunctionalField.stream), for a
    state that is not resident on the device. Rays are traced in groups of about ``batch``."""
    held, size = [], 0

    def trace():
        patch, bins, q, flux = (torch.cat([h[i] for h in held]) for i in range(4))
        p, _, w = carrier.rays(patch, bins, q)
        packets = depart(p, w, flux)
        si, index, valid = intersect(adapter, packets)
        inc = incidence(si, index, packets, valid)
        encode_incidence(incident, carrier, inc)
        if capture is not None:
            capture.add(inc)

    for drawn in outgoing.stream(count, generator, batch):
        held.append(drawn)
        size += len(drawn[0])
        if size >= batch:
            trace()
            held, size = [], 0
            release_device_memory()
    if held:
        trace()
    return incident


def new_generator(seed):
    return torch.Generator(device="cuda").manual_seed(int(seed))
