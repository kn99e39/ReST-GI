"""Per-emitter RGB basis for the WL130A smooth learned receiver-map workload."""

import copy
import json
import math
import time

import torch

import opt133 as O

KINDS = (("FIX", "light", 0), ("BOUNCE", "bounce", 50))
LEDGER_FIELDS = ("input", "exit", "absorbed", "masked", "lost", "trapped")
BATCH = 1 << 18


def with_colours(scene, colours):
    clone = copy.copy(scene)
    clone.lights = [dict(light, L=list(rgb)) for light, rgb in zip(scene.lights, colours, strict=True)]
    return clone


def provenance(scene):
    identity = scene.ident()
    return json.dumps({
        "room": scene.room,
        "placement": identity["placement"],
        "texture": identity["texture_sha"],
        "positions": [light["pos"] for light in scene.lights],
    }, sort_keys=True)


def model_stamp(net):
    return tuple((id(value), value._version, value.device, value.dtype) for value in (*net.parameters(), *net.buffers()))


def seed_for(pr, seed_scene):
    return O.SA.scene_seed(pr, seed_scene) + pr["maps"]["seed_offset"]


def generator(seed):
    return torch.Generator(device=O.DEV).manual_seed(seed)


def direct_maps(pr, scene, nets, seed_scene):
    """Unchanged receiver-map evaluation with an explicit common random number schedule."""
    O.SC.activate(scene)
    mp = pr["maps"]
    seed0 = seed_for(pr, seed_scene)
    result, info = {}, {}
    for index in scene.emitting():
        light = scene.lights[index]
        room = O.SC.RoomStateTex(scene.pl, light, mp["m_per_cell"], generator(seed0 + 17 * index))
        ctx = {"lt": light, "room": room, "nets": nets}
        for kind, source, offset in KINDS:
            seed = seed0 + 100 * index + offset
            maps, facts = O.EV.run_config(scene.pl, source, light, mp["n_half"], seed, [O.ARM_MAP], ctx)
            key = f"{kind}:{O.ARM_MAP}"
            value = maps[O.ARM_MAP]["maps"].mean(0)
            result[key] = result[key] + value if key in result else value
            info[f"{index}:{kind}"] = facts[O.ARM_MAP]
    return result, info


class SourceBasis:
    """Own two pre-rounding FP64 map halves for each current emitter and path family."""

    def __init__(self, pr, scene, net, seed_scene, *, sphere_witness=None):
        if (scene.room == "plain" and sphere_witness is None) or scene.pl.dom.alpha != 0 or net.rough or net.training:
            raise ValueError("The source basis requires an admitted smooth deterministic workload.")
        self.key, self.net, self.stamp = provenance(scene), net, model_stamp(net)
        self.seed_scene = seed_scene
        self.seed = seed_for(pr, seed_scene) if sphere_witness is None else sphere_witness[1]
        self.settings = dict(pr["maps"])
        self.maps, self.ledgers, self.build = {}, {}, {}
        normalized = with_colours(scene, [(1.0, 1.0, 1.0)] * len(scene.lights))
        O.SC.activate(normalized)
        response = O.RS.LearnK(scene.pl.dom, net)
        mp = self.settings
        for index, light in enumerate(normalized.lights):
            room_seed = self.seed + 17 * index if sphere_witness is None else sphere_witness[0]
            room = O.SC.RoomStateTex(scene.pl, light, mp["m_per_cell"], generator(room_seed))
            kinds = KINDS if sphere_witness is None else (("BOUNCE", "bounce", 0),)
            for kind, source, offset in kinds:
                O.sync()
                start = time.perf_counter()
                seed = self.seed + 100 * index + offset
                maps, omaps, xb = O.K.new_sink(scene.pl, light)
                ledger, rows = O.K.Ledger(), 0
                for half in range(2):
                    sample = generator(seed * 2 + half)
                    exact = generator(seed * 2 + half + 3_000_001)
                    interact = generator(O.EV.stream_seed(seed, half, O.ARM_MAP))
                    sink = O.K.Sink(scene.pl, light, maps[half], omaps[half], xb[half])
                    for done in range(0, mp["n_half"], BATCH):
                        size = min(BATCH, mp["n_half"] - done)
                        _, (p, face, direction, flux), _ = O.EV._atoms(scene.pl, source, light, light, size,
                                                                    sample, exact, room)
                        flux = flux * (size / mp["n_half"])
                        ledger.add(O.K.compose_atoms(scene.pl, response, sink, p, face, direction, flux, interact))
                        rows += p.shape[0]
                self.maps[index, kind], self.ledgers[index, kind] = maps, ledger
                O.sync()
                self.build[f"{index}:{kind}"] = {"rows": rows, "ms": (time.perf_counter() - start) * 1000,
                                                 "orders": ledger.orders}
                del sink, omaps, xb
        O.SC.activate(scene)

    @property
    def resident_bytes(self):
        return sum(tensor.nbytes for tensor in self.maps.values()) + sum(
            getattr(ledger, key).nbytes for ledger in self.ledgers.values() for key in LEDGER_FIELDS
        )

    def apply(self, scene, net):
        if provenance(scene) != self.key or net is not self.net or model_stamp(net) != self.stamp or net.training:
            raise ValueError("Optical receiver maps require a rebuild for changed geometry, source support or response.")
        result = {}
        for (index, kind), basis in self.maps.items():
            rgb = scene.lights[index]["L"]
            if not all(math.isfinite(value) and value >= 0 for value in rgb):
                raise ValueError("Source radiance must be finite and nonnegative.")
            key = f"{kind}:{O.ARM_MAP}"
            scale = O.O.t3(rgb)
            mean = (basis * scale).float().cpu().mean(0)
            result[key] = result[key] + mean if key in result else mean
        return result

    def ledger(self, scene, index, kind):
        scale = O.O.t3(scene.lights[index]["L"])
        base = self.ledgers[index, kind]
        ledger = O.K.Ledger()
        for field in LEDGER_FIELDS:
            setattr(ledger, field, getattr(base, field) * scale)
        ledger.orders = base.orders
        return ledger.report()
