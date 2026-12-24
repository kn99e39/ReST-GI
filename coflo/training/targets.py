"""Camera-independent physical training targets (manuscript Sec. 4.1, functional form).

One physical light-tracing run fills the requested per-order states on the carrier:

  s    e_1, the direct incidence (source state)                       incident lattice
  q    b_1, the first scattering of the direct incidence              outgoing lattice
  Y2   b_2, the second event (Single-flight target)                    outgoing lattice
  Yh   b_3 + ... + b_(D-1), third to (D-1)-th events                   outgoing lattice
  Yg   b_3 + ... + b_(D-2), the learned part of G = S[E1 + E]           outgoing lattice
       (G approximates b_2 + ... + b_(D-2); b_2 = S E1 is explicit, so S E is trained against Yg)
  Eg   e_3 + ... + e_(D-2), the incident state that E stands for        incident lattice
  b<k> b_k alone (diagnostics)                                          outgoing lattice

With the camera of Eq. 18, H reads Y2 + Yh at x2, so the deepest camera event is D. Targets are estimates: their
noise falls with launches x count.
"""

from ..physical.interop import index_torch, release_device_memory, to_torch3, to_torch_rgb
from ..physical.tracing import trace_light
from ..transport.coupling import divide_field, encode, encode_incidence

KINDS = ("s", "q", "Y2", "Yh", "Yg", "Eg")
INCIDENT = ("s", "Eg")


def slots(order, depth):
    """Target kinds that receive the order-th outgoing state."""
    if order == 1:
        return ("q", "b1")
    if order == 2:
        return ("Y2", "b2")
    out = (f"b{order}",)
    if order <= depth - 1:
        out += ("Yh",)
    if order <= depth - 2:
        out += ("Yg",)
    return out


def probe_states(adapter, carrier, fields, depth, count, launches, seed, allow=None):
    """fields: {kind: empty field} for any subset of KINDS. Fills them in place (averaged over launches). allow: see
    coflo.physical.tracing.trace_light (sequence-resolved targets)."""
    unknown = {k for k in fields if k not in KINDS and not (k[0] == "b" and k[1:].isdigit())}
    if unknown:
        raise ValueError(f"Unknown target kinds {unknown}")
    want_b = any(k not in INCIDENT for k in fields)

    def on_inc(order, inc):
        if order == 1 and "s" in fields:
            encode_incidence(fields["s"], carrier, inc)
        if 3 <= order <= depth - 2 and "Eg" in fields:
            encode_incidence(fields["Eg"], carrier, inc)

    def on_dep(order, dep):
        targets = {id(f): f for f in (fields.get(k) for k in slots(order, depth)) if f is not None}
        if not targets:
            return
        surface = index_torch(dep.surface)
        if len(surface) == 0:
            return
        point, direction, flux = to_torch3(dep.point), to_torch3(dep.packets.direction), to_torch_rgb(dep.packets.flux)
        prim = index_torch(dep.prim) if getattr(dep, "prim", None) is not None else None    # mesh surfaces: triangle
        for target in targets.values():
            encode(target, carrier, surface, point, direction, flux, prim)

    deepest = {"s": 1, "q": 1, "Y2": 2, "Yh": depth - 1, "Yg": depth - 2, "Eg": depth - 2}
    trace_depth = max(deepest[k] if k in deepest else int(k[1:]) for k in fields)
    for s in range(launches):
        trace_light(adapter, count, max(trace_depth, 1), seed + s, on_inc if any(k in fields for k in INCIDENT) else None,
                    on_dep if want_b else None, allow=allow)
        release_device_memory()
    for f in {id(f): f for f in fields.values()}.values():      # one field may serve several kinds
        divide_field(f, launches)
    return fields
