"""Camera-independent physical training targets (manuscript Sec. 4.1, functional form).

One physical light-tracing run fills the requested per-order states on the carrier:

  s    e_1, the direct incidence (source state)                       incident lattice
  E1   e_2, the incidence of the first scattered light (E1 = C S s)    incident lattice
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

import torch

from ..physical.interop import index_torch, release_device_memory, to_torch3, to_torch_rgb
from ..physical.tracing import trace_light
from ..transport.coupling import divide_field

TOGETHER = 1 << 21                  # packets put on a field in one call

KINDS = ("s", "E1", "q", "Y2", "Yh", "Yg", "Eg")
INCIDENT = ("s", "E1", "Eg")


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


def probe_states(adapter, carrier, fields, depth, count, launches, seed, allow=None, population=None, only=None):
    """fields: {kind: empty field} for any subset of KINDS. Fills them in place (averaged over launches). allow: see
    coflo.physical.tracing.trace_light (sequence-resolved targets). population: about so many packets of equal light at every
    interaction (see there): the same states with less noise in the later orders. only: {incident kind: surface indices}: that state
    is wanted on these surfaces alone; the flux that arrives on the others is only added up, in the field's attribute ``elsewhere`` [3]."""
    unknown = {k for k in fields if k not in KINDS and not (k[0] == "b" and k[1:].isdigit())}
    if unknown:
        raise ValueError(f"Unknown target kinds {unknown}")
    want_b = any(k not in INCIDENT for k in fields)
    only = only or {}
    if set(only) - (set(INCIDENT) & set(fields)):
        raise ValueError("only: incident kinds of the wanted fields")
    for kind in only:
        fields[kind].elsewhere = torch.zeros(3, dtype=torch.float64, device=carrier.device)

    waiting = {}

    def add(field, *packets, least=TOGETHER):
        """Packets for a field, put on it by the million: finding the patches costs far more a call than a packet."""
        rows = waiting.setdefault(id(field), (field, []))[1]
        if packets:
            rows.append(packets)
        if rows and sum(len(r[0]) for r in rows) >= least:
            surface, point, direction, flux, prim = (torch.cat(c) if c[0] is not None else None for c in zip(*rows))
            rows.clear()
            for part in torch.arange(len(surface), device=surface.device).split(TOGETHER):
                patch, bins, q, _ = carrier.address(surface[part], point[part], direction[part], None if prim is None else prim[part])
                field.add(patch, bins, q, flux[part])

    def on_inc(order, inc):
        for kind, wanted in (("s", order == 1), ("E1", order == 2), ("Eg", 3 <= order <= depth - 2)):
            if wanted and kind in fields and len(inc):
                on = inc.front
                if kind in only:
                    here = on & torch.isin(inc.surface, only[kind])
                    fields[kind].elsewhere += inc.flux[on & ~here].to(torch.float64).sum(0)
                    on = here
                add(fields[kind], inc.surface[on], inc.point[on], inc.toward[on], inc.flux[on], None if inc.prim is None else inc.prim[on])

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
            add(target, surface, point, direction, flux, prim)

    deepest = {"s": 1, "E1": 2, "q": 1, "Y2": 2, "Yh": depth - 1, "Yg": depth - 2, "Eg": depth - 2}
    trace_depth = max(deepest[k] if k in deepest else int(k[1:]) for k in fields)
    first = dict(s=1, E1=2, q=1, Y2=2, Yh=3, Yg=3, Eg=3)
    settled = min(first[k] if k in first else int(k[1:]) for k in fields)
    for s in range(launches):
        trace_light(adapter, count, max(trace_depth, 1), seed + s, on_inc if any(k in fields for k in INCIDENT) else None,
                    on_dep if want_b else None, allow=allow, population=population, settled=settled)
        release_device_memory()
    for field, _ in list(waiting.values()):
        add(field, least=1)
    for f in {id(f): f for f in fields.values()}.values():      # one field may serve several kinds
        divide_field(f, launches)
    for kind in only:
        fields[kind].elsewhere /= launches
    return fields
