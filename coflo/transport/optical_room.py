"""Camera-independent FIX and BOUNCE solves for the WL130 optical room."""

from dataclasses import dataclass
from functools import partial
import time

import torch

from ..lighting.optical import RoomRadiance, bounce_incident, emitter_incident
from .dielectric import propagate_atoms
from .ledger import FluxLedger
from .receivers import ReceiverMaps, coarse_lut
from .state import BoundaryAtoms


@dataclass
class OpticalRoomState:
    receivers: dict[str, ReceiverMaps]
    ledgers: dict[str, FluxLedger]
    atom_counts: dict[str, int]
    room: RoomRadiance | None
    room_seconds: float
    composition_seconds: float


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def solve_optical_room(scene, light, responses, response_seeds, *,
                       family, samples_per_half, source_seed, room_seed=None,
                       room_samples=64, halves=2, batch_size=1 << 18):
    """Build reusable receiver state from a spherical emitter and one placed optical domain.

    Each arm operates on identical incident batches within a half. Response RNG
    streams are explicit inputs; the camera is outside the solve.
    """
    if family not in ('FIX', 'BOUNCE'):
        raise ValueError(f'Unsupported optical path family: {family}')
    if family == 'BOUNCE' and room_seed is None:
        raise ValueError('BOUNCE requires the shared room seed')
    device = scene.device
    start = time.perf_counter()
    room = (RoomRadiance(scene, light, room_samples, generator(device, room_seed))
            if family == 'BOUNCE' else None)
    room_seconds = time.perf_counter() - start
    start = time.perf_counter()
    source = partial(bounce_incident, room=room) if room is not None else emitter_incident
    receivers = {name: ReceiverMaps.empty(scene, halves) for name in responses}
    ledgers = {name: FluxLedger(scene.dom.sigma_a) for name in responses}
    counts = dict.fromkeys(responses, 0)
    lut, _ = coarse_lut(device)
    for half in range(halves):
        source_rng = generator(device, source_seed * 2 + half)
        rng = {name: generator(device, response_seeds[name][half]) for name in responses}
        sinks = {name: partial(maps.accumulate, scene, half, lut) for name, maps in receivers.items()}
        for done in range(0, samples_per_half, batch_size):
            n = min(batch_size, samples_per_half - done)
            atoms = source(scene, light, n, source_rng)
            incident = BoundaryAtoms(atoms.position, atoms.face, atoms.direction,
                                     atoms.flux * (n / samples_per_half))
            for name, response in responses.items():
                ledger = propagate_atoms(scene.dom, response, incident, rng[name], sinks[name])
                ledgers[name].add(ledger)
                counts[name] += incident.position.shape[0]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return OpticalRoomState(receivers, ledgers, counts, room, room_seconds,
                            time.perf_counter() - start)
