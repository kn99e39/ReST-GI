"""Single-arm smooth-sphere camera specialization with WL130A adjoint semantics."""

from contextlib import contextmanager

import torch

from baseline import O
from sphere import chord, supported


@contextmanager
def original_or_compiled(enabled):
    """Instrument only the experiment's current renderer invocation."""
    original = O.CA.smooth_chain
    if enabled:
        O.CA.smooth_chain = compile_chain(original)
    try:
        yield
    finally:
        O.CA.smooth_chain = original


def compile_chain(original):
    def compiled(pl, responses, origin, direction, ord_max=O.CA.ORD_MAX, stop=O.CA.STOP):
        dom = pl.dom
        if len(responses) != 1 or not supported(dom):
            return original(pl, responses, origin, direction, ord_max, stop)
        arm, response = next(iter(responses.items()))
        response = getattr(response, "response", response)
        hit, distance, face = dom.enter(origin, direction)
        if not bool(hit.all()):
            return original(pl, responses, origin, direction, ord_max, stop)
        p = origin + distance[:, None] * direction
        n = dom.normal(p, face)
        reflected, rr, inside, _, _ = response.interact(direction, n, False, None)
        path, interior = chord(dom, p, inside, response=response)
        if path is None:
            return original(pl, responses, origin, direction, ord_max, stop)
        _, r, w_exit, _, tir = interior
        exit_normal = path.normal
        transmission_in = response.interact(-inside, n, True, None)[3]
        transmission_out = response.interact(-w_exit, exit_normal, False, None)[3]
        transmission_out = torch.where(tir, torch.zeros_like(transmission_out), transmission_out)
        _, _, fe = O.O.smooth_interact(direction, n, False, dom.ior)
        _, _, fi = O.O.smooth_interact(inside, exit_normal, True, dom.ior)
        attenuation = torch.exp(-dom.sigma_a[None, :] * path.distance[:, None])
        continuation = attenuation * fi[:, None]
        importance = (1 - fe)[:, None].expand(-1, 3).clone()
        weight = transmission_in[:, None].expand(-1, 3).clone()
        ids = torch.arange(len(p), device=p.device)
        a, b = torch.ones_like(distance), torch.zeros_like(distance)
        path_length = torch.zeros_like(distance)
        truncated = torch.zeros(3, device=p.device, dtype=p.dtype)
        ex = O.CA.Exits()
        ex.add(p, reflected, 0, ids, path_length, {arm: rr[:, None].expand(-1, 3).clone()})
        evaluations = 4 * len(p)
        centre, radius = dom.cons[0][1:]
        for k in range(ord_max):
            live = importance.max(1).values > stop
            truncated += weight[~live].sum(0)
            if not bool(live.any()):
                break
            path = path.select(live)
            a, b, ids, path_length, importance, weight, attenuation, continuation, r, transmission_out = (
                x[live] for x in (a, b, ids, path_length, importance, weight, attenuation, continuation, r, transmission_out))
            path_length = path_length + path.distance
            p_exit, d_exit = path.at(k, a, b, radius, centre)
            arriving = weight * attenuation
            ex.add(p_exit, d_exit, 1 + min(k, 2), ids, path_length, {arm: arriving * transmission_out[:, None]})
            weight = arriving * r[:, None]
            importance = importance * continuation
            a, b = a * path.cosine - b * path.sine, b * path.cosine + a * path.sine
        else:
            truncated += weight.sum(0)
        return ex, {arm: truncated}, {arm: evaluations}

    return compiled
