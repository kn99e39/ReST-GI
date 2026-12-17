"""Compile the deterministic smooth camera excursion into ordered optical events.

The original domain owns intersection and normals. Optical importance owns
admission independently of learned throughput. The frozen response network
evaluates physical incidences using its original fixed GEMM shape.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from measure_camera import CA, O

RS = O.RS
EVENT_TILE = 32 * RS.BLOCK


@dataclass
class Event:
    position: torch.Tensor
    outgoing: torch.Tensor
    sample: torch.Tensor
    distance: torch.Tensor
    attenuation: torch.Tensor
    normal: torch.Tensor
    incidence: torch.Tensor


def prior(direction, normal, inside, ior):
    _, ci, reflected, transmitted, ct, tir = RS.prior(direction, normal, inside, ior)
    return reflected, transmitted, torch.stack((ci, ct, tir), dim=1)


def reverse_incidence(outgoing, normal, inside, ior):
    # Only the three scalars consumed by response130.features are needed here.
    ci = RS.O.dot(-outgoing, normal).abs().clamp(max=1.0)
    eta = 1.0 / ior if inside else ior
    sin_t2 = (1.0 - ci * ci) / (eta * eta)
    return torch.stack((ci, torch.sqrt(torch.clamp(1.0 - sin_t2, min=0.0)), sin_t2 >= 1.0), dim=1)


def schedule(dom, origin, direction, order_limit, stop):
    hit, t, face = dom.enter(origin, direction)
    assert bool(hit.all()), "domain-first camera samples must enter the domain"
    p = origin + t[:, None] * direction
    n = dom.normal(p, face)
    samples = torch.arange(len(p), device=p.device)
    reflected, transmitted, coeff = prior(direction, n, False, dom.ior)
    _, _, fresnel = RS.O.smooth_interact(direction, n, False, dom.ior)
    importance = (1.0 - fresnel)[:, None].expand(-1, 3)
    distance = torch.zeros_like(t)
    events = [Event(p, reflected, samples, distance, torch.ones_like(p), n, coeff)]
    # The reciprocal entry incidence uses the direction that entered the medium.
    entry_reverse = reverse_incidence(transmitted, n, True, dom.ior)
    d = transmitted
    for _ in range(order_limit):
        selected = torch.nonzero(importance.max(1).values > stop, as_tuple=False).flatten()
        if not selected.numel():
            break
        p, d, samples, distance, importance = (x.index_select(0, selected) for x in (p, d, samples, distance, importance))
        t, face = dom.leave(p, d)
        ok = torch.isfinite(t)
        if not bool(ok.all()):
            valid = torch.nonzero(ok, as_tuple=False).flatten()
            p, d, samples, distance, importance, t, face = (x.index_select(0, valid)
                                                             for x in (p, d, samples, distance, importance, t, face))
        attenuation = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        p = p + t[:, None] * d
        normal = dom.normal(p, face)
        reflected, transmitted, coeff = prior(d, normal, True, dom.ior)
        _, _, fresnel = RS.O.smooth_interact(d, normal, True, dom.ior)
        importance = importance * attenuation * fresnel[:, None]
        distance = distance + t
        events.append(Event(p, transmitted, samples, distance, attenuation, normal, coeff))
        d = reflected
    return events, entry_reverse


def response_weights(net, forward, reverse, entries):
    values = []
    for start in range(0, len(forward), EVENT_TILE):
        stop = min(len(forward), start + EVENT_TILE)
        a, b = forward[start:stop], reverse[start:stop]
        external = torch.arange(start, stop, device=a.device) < entries
        side = torch.where(external, 1.0, -1.0).to(a.dtype)
        coords = torch.cat((a, b), dim=0)
        sides = torch.cat((side, -side))
        ci, ct, tir = coords.unbind(1)
        y = net.eval_fixed(RS.features(ci, sides, ct, tir))
        wr, wt, _ = RS.decode_out(y, tir.bool(), False)
        # Entry uses R and reciprocal T. Interior exits mask reciprocal T under TIR.
        reverse_t = torch.where((~external) & a[:, 2].bool(), 0.0, wt[len(a):])
        values.append(torch.stack((wr[:len(a)], reverse_t), dim=1).double())
    return torch.cat(values)


def replay_torch(events, weights, ends):
    """Ablation that retains sequential Torch throughput accumulation."""
    count = ends[0]
    state = weights[:count, 1, None].expand(-1, 3).clone()
    exit_weights = [weights[:count, 0, None].expand(-1, 3)]
    for i, event in enumerate(events[1:], 1):
        pair = weights[ends[i - 1]:ends[i]]
        current = state.index_select(0, event.sample) * event.attenuation
        exit_weights.append(current * pair[:, 1, None])
        state.index_copy_(0, event.sample, current * pair[:, 0, None])
    return exit_weights, state.sum(0)


def compatible(domain, arms):
    if domain.alpha != 0:
        return False
    return all(isinstance(k, RS.LearnK) and k.dom is domain and not k.net.training and not k.net.rough
               for k in arms.values())


def run(pl, arms, origin, direction, order_limit, stop, mode, metrics):
    exits = CA.Exits()
    zeros = origin.new_zeros(3)
    if not len(origin):
        return exits, {key: zeros.clone() for key in arms}, dict.fromkeys(arms, 0)
    events, reverse_entry = schedule(pl.dom, origin, direction, order_limit, stop)
    sizes = [len(event.sample) for event in events]
    ends = [sizes[0]]
    for size in sizes[1:]:
        ends.append(ends[-1] + size)
    forward = torch.cat([event.incidence for event in events])
    if len(events) > 1:
        reverse = torch.cat((reverse_entry,
                             reverse_incidence(torch.cat([event.outgoing for event in events[1:]]),
                                               torch.cat([event.normal for event in events[1:]]), False, pl.dom.ior)))
    else:
        reverse = reverse_entry
    replay = replay_torch
    if mode == "G":
        from replay import ResidentQueue

        replay = ResidentQueue(events, ends)
    outputs, truncated = {}, {}
    for key, response in arms.items():
        weights = response_weights(response.net, forward, reverse, len(origin))
        outputs[key], truncated[key] = replay(events, weights, ends)
    for order, event in enumerate(events):
        exits.add(event.position, event.outgoing, min(order, 3), event.sample, event.distance,
                  {key: output[order] for key, output in outputs.items()})
    tiles = [min(EVENT_TILE, ends[-1] - k) for k in range(0, ends[-1], EVENT_TILE)]
    metrics.append({"order_sizes": sizes, "functional_rows_per_arm": ends[-1] * 2,
                    "evaluation_tiles_per_arm": [n * 2 for n in tiles],
                    "padded_blocks_per_arm": sum((2 * n + RS.BLOCK - 1) // RS.BLOCK for n in tiles),
                    "arms": len(arms), "queue_index_bytes": getattr(replay, "index_bytes", 0)})
    return exits, truncated, dict.fromkeys(arms, ends[-1] * 2)


@contextmanager
def execution(mode):
    metrics = []
    retained = CA.smooth_chain

    def compiled(pl, Ks, origin, direction, ord_max=CA.ORD_MAX, stop=CA.STOP):
        responses = {key: getattr(k, "response", k) for key, k in Ks.items()}
        if compatible(pl.dom, responses):
            return run(pl, responses, origin, direction, ord_max, stop, mode, metrics)
        return retained(pl, Ks, origin, direction, ord_max=ord_max, stop=stop)

    CA.smooth_chain = compiled
    try:
        yield metrics
    finally:
        CA.smooth_chain = retained
