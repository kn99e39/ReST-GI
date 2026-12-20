"""Camera-independent physical training targets (manuscript Sec. 4.1, functional form).

One physical light-tracing run fills the requested per-order states on the carrier:

  s    e_1, the direct incidence (source state)                       incident lattice
  q    b_1, the first scattering of the direct incidence              outgoing lattice
  Y2   b_2, the second event (Single-flight target)                    outgoing lattice
  Yh   b_3 + ... + b_(D-1), third to (D-1)-th events (Global target)    outgoing lattice

With the camera of Eq. 18, H reads Y2 + Yh at x2, so the deepest camera event is D. Targets are estimates: their
noise falls with launches x count.
"""

from ..physical.interop import index_torch, to_torch3, to_torch_rgb
from ..physical.tracing import trace_light
from ..transport.coupling import encode, encode_incidence

KINDS = ("s", "q", "Y2", "Yh")


def slot(order, depth):
    if order == 1:
        return "q"
    if order == 2:
        return "Y2"
    return "Yh" if order <= depth - 1 else None


def probe_states(adapter, carrier, fields, depth, count, launches, seed):
    """fields: {kind: empty field} for any subset of KINDS. Fills them in place (averaged over launches)."""
    unknown = set(fields) - set(KINDS)
    if unknown:
        raise ValueError(f"Unknown target kinds {unknown}")
    want_b = any(k != "s" for k in fields)

    def on_inc(order, inc):
        if order == 1 and "s" in fields:
            encode_incidence(fields["s"], carrier, inc)

    def on_dep(order, dep):
        target = fields.get(slot(order, depth))
        if target is None:
            return
        surface = index_torch(dep.surface)
        if len(surface) == 0:
            return
        encode(target, carrier, surface, to_torch3(dep.point), to_torch3(dep.packets.direction), to_torch_rgb(dep.packets.flux))

    trace_depth = depth - 1 if want_b else 1
    for s in range(launches):
        trace_light(adapter, count, max(trace_depth, 1), seed + s, on_inc if "s" in fields else None,
                    on_dep if want_b else None)
    for f in {id(f): f for f in fields.values()}.values():      # one field may serve several kinds
        f.values /= launches
    return fields
