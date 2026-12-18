"""Compare the first matched production-size batch, tracing response and exits."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

from stage1 import OUT, PROTOCOL, ROOT, load_arms, make_scene, open_legacy, response_seeds, save_json

sys.path.insert(0, str(ROOT))
from coflo.lighting.optical import RoomRadiance, bounce_incident, emitter_incident
from coflo.transport.dielectric import propagate_atoms


def assert_exact(label, a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f'{label} metadata differs')
    torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True, msg=lambda s: f'{label}: {s}')


def capture(tensor):
    """Keep a deterministic slice spread over the batch for each boundary event."""
    count = min(tensor.shape[0], 1024)
    if count == 0:
        return tensor.cpu()
    ids = torch.arange(count, device=tensor.device) * tensor.shape[0] // count
    return tensor[ids].cpu()


class Traced:
    def __init__(self, response):
        self.response, self.events = response, []

    def interact(self, *args):
        result = self.response.interact(*args)
        self.events.append(tuple(capture(x) for x in result))
        return result


def intermediate(wl):
    old = open_legacy()
    fixture = PROTOCOL['fixtures'][wl]
    _, _, legacy = old.setup(wl)
    device = old.DEV
    scene = make_scene(fixture, device)
    n = PROTOCOL['maps_chunk']
    maps_seed = fixture['maps_seed']
    gen = lambda seed: torch.Generator(device=device).manual_seed(seed)
    scale = n / PROTOCOL['maps_samples_per_half']
    lt = scene.lights[0]
    if fixture['family'] == 'BOUNCE':
        samples = PROTOCOL['room_samples_per_cell']
        seed = fixture['room_seed']
        r0 = old.SC.RoomStateTex(legacy.pl, legacy.lights[0], samples, gen(seed))
        r1 = RoomRadiance(scene, lt, samples, gen(seed))
        torch.testing.assert_close(r0.L, r1.L, atol=0, rtol=1e-10)
        source = f'{wl} BOUNCE'
        r0_inputs = old.EV.CP.bounce_atoms(legacy.pl, legacy.lights[0], n, gen(maps_seed*2), r0)
        packet = bounce_incident(scene, lt, n, gen(maps_seed*2), r1)
    else:
        source = f'{wl} FIX'
        r0_inputs = old.S.atoms(legacy.pl, legacy.lights[0], n, gen(maps_seed*2))
        packet = emitter_incident(scene, lt, n, gen(maps_seed*2))
    for field, before, after in zip(('position', 'face', 'direction', 'flux'), r0_inputs,
                                    (packet.position, packet.face, packet.direction, packet.flux), strict=True):
        if field == 'flux' and fixture['family'] == 'BOUNCE':
            torch.testing.assert_close(before, after, atol=0, rtol=1e-10)
        else:
            assert_exact(f'{source} incident {field}', before, after)
    incident = type(packet)(packet.position, packet.face, packet.direction, packet.flux * scale)
    l_nets, _ = old.nets_frozen()
    l_k = old.arms_K(legacy, l_nets)
    k = load_arms(scene)
    results = {}
    for arm, current in k.items():
        previous = l_k[arm]
        parameters = 0
        if arm.startswith('C2_s'):
            old_params = l_nets[int(arm[4:])].state_dict()
            new_params = current.net.state_dict()
            if old_params.keys() != new_params.keys():
                raise AssertionError(f'{arm} checkpoint keys differ')
            for name in old_params:
                assert_exact(f'{arm} parameter {name}', old_params[name], new_params[name])
            parameters = sum(x.numel() for x in new_params.values())
        old_response, new_response = Traced(previous), Traced(current)
        old_exits, new_exits = [], []

        def put(fam, order, p, d, flux, tir=None, face=None):
            old_exits.append((fam, order, tuple(capture(t) for t in (p, d, flux, face)), capture(tir) if tir is not None else None))

        def flush(exit):
            p = exit.atoms
            tir = exit.internal_tir
            new_exits.append((min(exit.order, 3), min(exit.order, 8),
                              tuple(capture(t) for t in (p.position, p.direction, p.flux, p.face)),
                              capture(tir) if tir is not None else None))

        seed = response_seeds(maps_seed)[arm][0]
        led0 = old.EV.K.compose_atoms(legacy.pl, old_response, SimpleNamespace(put=put), *r0_inputs[:3], r0_inputs[3] * scale, gen(seed))
        led1 = propagate_atoms(scene.dom, new_response, incident, gen(seed), flush)
        for ev0, ev1 in zip(old_response.events, new_response.events, strict=True):
            for x, y in zip(ev0, ev1, strict=True):
                assert_exact(f'{source} {arm} response', x, y)
        for (f0, o0, t0, tir0), (f1, o1, t1, tir1) in zip(old_exits, new_exits, strict=True):
            if (f0, o0) != (f1, o1):
                raise AssertionError(f'{source} {arm} exit addresses differ')
            for tag, x, y in zip(('position', 'direction', 'flux', 'face'), t0, t1, strict=True):
                if tag == 'flux' and fixture['family'] == 'BOUNCE':
                    torch.testing.assert_close(x, y, atol=0, rtol=1e-10, equal_nan=True)
                else:
                    assert_exact(f'{source} {arm} outgoing {tag}', x, y)
            if tir0 is not None or tir1 is not None:
                assert_exact(f'{source} {arm} TIR mask', tir0, tir1)
        for name in ('input', 'exit', 'absorbed', 'masked', 'lost', 'trapped'):
            torch.testing.assert_close(getattr(led0, name), getattr(led1, name), atol=1e-13, rtol=1e-10)
        if led0.orders != led1.orders:
            raise AssertionError(f'{source} {arm} transport order differs')
        results[arm] = {'parameter_values': parameters, 'response_events': len(old_response.events),
                        'exit_events': len(old_exits), 'samples_per_event_max': 1024,
                        'max_energy_difference': max(float((getattr(led0,k)-getattr(led1,k)).abs().max())
                            for k in ('input', 'exit', 'absorbed', 'masked', 'lost', 'trapped'))}
    old.SC.deactivate()
    return {'incident_records': int(packet.face.numel()), 'arms': results}


if __name__ == '__main__':
    out = OUT / 'intermediate'
    out.mkdir(parents=True, exist_ok=True)
    for wl in PROTOCOL['fixtures']:
        result = intermediate(wl)
        save_json(out / f'{wl}.json', result)
        print(wl, json.dumps(result), flush=True)
