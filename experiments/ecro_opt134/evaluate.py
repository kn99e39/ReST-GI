"""Full-budget, matched-seed camera and dynamic map evaluation."""

import argparse
import gc
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import active
from baseline import C, HERE, O, PROTOCOL, WA, archived_maps, compare, make_frame, scene_state
from camera import original_or_compiled
from functional_sphere import FunctionalSphere
from source_basis import SourceBasis, direct_maps, with_colours
from sphere import CompiledSphere, supported

BASE = O.K.compose_atoms
LABELS = ("O0", "OA", "OB", "OC", "OD", "OCB")


class Operators:
    def __init__(self):
        self.cache, self.builds = {}, {}

    def resolve(self, name, dom, net):
        if name == "O0":
            return BASE
        if name == "OA":
            return active.compose
        if name == "OB":
            return lambda *args, **kwargs: active.compose(*args, **kwargs, fraction=1e-4)
        if not supported(dom):
            raise ValueError(f"{name} requires the qualified smooth-sphere domain.")
        key = (name, json.dumps(dom.ident(), sort_keys=True, separators=(",", ":")), id(net))
        if key not in self.cache:
            def build():
                return FunctionalSphere(dom, net) if name == "OD" else CompiledSphere(
                    dom, net, fraction=1e-4 if name == "OCB" else None)
            state, cost = WA.map_time(build)
            self.cache[key] = state
            self.builds[f"{name}/{dom.name}"] = {
                "build_ms": cost, "resident_bytes": state.bytes if name == "OD" else state.centre.nbytes + 8,
            }
        return self.cache[key]


@contextmanager
def map_composition(fn):
    """Use the unmodified sampler, complete sink and accumulation for each candidate."""
    omitted = [0.0, 0.0, 0.0]
    counters = {"chunks": 0, "entry_rows": 0, "omitted_rgb": omitted, "longest_order": 0}

    def counted(pl, response, sink, p, face, direction, flux, generator, *args, **kwargs):
        led = fn(pl, response, sink, p, face, direction, flux, generator, *args, **kwargs)
        counters["chunks"] += 1
        counters["entry_rows"] += len(p)
        counters["longest_order"] = max(counters["longest_order"], led.orders)
        if hasattr(led, "omitted"):
            for index, amount in enumerate(led.omitted.tolist()):
                omitted[index] += amount
        return led

    source = O.K.compose_atoms
    O.K.compose_atoms = counted
    try:
        yield counters
    finally:
        O.K.compose_atoms = source


def all_maps(pr, scene, nets, operator):
    torch.cuda.reset_peak_memory_stats()
    with map_composition(operator) as counters:
        (maps, ledgers), milliseconds = WA.map_time(lambda: direct_maps(pr, scene, nets, scene.name))
    return maps, {"map_ms": milliseconds, "ledgers": ledgers, "counts": counters, "memory": C.mem()}


def actual_frame(scene, maps, net, compiled):
    O.SC.activate(scene)
    ctx, irr, settings = make_frame(scene, maps)
    response = O.RS.LearnK(scene.pl.dom, net)
    seed = PROTOCOL["camera_seed"]
    with original_or_compiled(compiled):
        return WA.map_time(lambda: WA.frame(scene, ctx, "V0", settings, seed, response, irr, True))


def saved(path, values):
    np.savez_compressed(path, **values)


def full(pr, scene, nets, name, operators, root, reference=None):
    complete = root / f"{scene.name}_{name}.json"
    if complete.exists():
        with np.load(root / f"{scene.name}_{name}.npz") as z:
            image = {key: z[key] for key in z.files}
        return image, torch.load(root / f"{scene.name}_{name}_maps.pt", weights_only=False)
    operator = operators.resolve(name, scene.pl.dom, nets[O.SEED])
    maps, row = all_maps(pr, scene, nets, operator)
    image, row["frame_ms"] = actual_frame(scene, maps, nets[O.SEED], name in ("OC", "OCB"))
    row["complete_ms"] = row["map_ms"] + row["frame_ms"]
    row["footprint"] = WA.footprint(image["optical_HIGH"])
    row["parameters"] = operators.builds.copy()
    if reference is not None:
        images, expected_maps = reference
        row["images_vs_o0"] = {k: compare([images[k]], v) for k, v in image.items()}
        row["maps_vs_o0"] = {k: compare([expected_maps[k]], v) for k, v in maps.items()}
    torch.save(maps, root / f"{scene.name}_{name}_maps.pt")
    saved(root / f"{scene.name}_{name}.npz", image)
    C.jdump(row, complete)
    print(f"{scene.name}/{name}: map {row['map_ms']:.2f} ms, complete {row['complete_ms']:.2f} ms", flush=True)
    return image, maps


def archive_reference(scene, pr, nets):
    maps, _ = archived_maps(scene.name)
    image, duration = actual_frame(scene, maps, nets[O.SEED], False)
    return image, maps


def mixed(root, operators):
    pr, scene, nets, hashes = scene_state("E3_MIX")
    reference, _ = archived_maps(scene.name)
    response = operators.resolve("OC", scene.pl.dom, nets[O.SEED])
    with map_composition(response) as counts:
        basis, cost = WA.map_time(lambda: SourceBasis(pr, scene, nets[O.SEED], scene.name))
    maps, warm = WA.map_time(lambda: basis.apply(scene, nets[O.SEED]))
    _, s1 = O.scene("E3_L1")
    _, s2 = O.scene("E3_L2")
    first, second = (basis.apply(x, nets[O.SEED]) for x in (s1, s2))
    superposed = {k: compare([maps[k]], first[k] * .5 + second[k]) for k in maps}
    O.SC.activate(scene)
    image, frame_ms = actual_frame(scene, maps, nets[O.SEED], True)
    saved(root / "E3_MIX_OC.npz", image)
    C.jdump({"checkpoint": hashes, "basis_build_ms": cost, "basis_bytes": basis.resident_bytes, "counts": counts,
             "recompose_ms": warm, "frame_ms": frame_ms, "maps_vs_o0": {k: compare([reference[k]], v) for k, v in maps.items()},
             "superposition": superposed}, root / "E3_MIX_OC.json")
    del basis, image


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    ops = Operators()
    manifest = {"revision": C.git_head(), "env": C.env_record(), "protocol_sha256": C.sha_file(HERE / "protocol.json")}
    C.jdump(manifest, root / "identity.json")
    for scene, candidates in (
        ("B_SPH", LABELS),
        ("E2_MOV", ("OB", "OC", "OD", "OCB")),
        ("E4_TSPH2", ("O0", "OC", "OCB")),
    ):
        pr, sc, nets, _ = scene_state(scene)
        if scene == "E4_TSPH2":
            sc = with_colours(sc, [(37, 0, 19)])
        # Keep the same frozen checkpoint instance across the pose edit.
        if scene == "B_SPH":
            resident_nets = nets
        nets = resident_nets
        if candidates[0] == "O0":
            reference = full(pr, sc, nets, "O0", ops, root)
            cases = candidates[1:]
        else:
            reference = archive_reference(sc, pr, nets)
            saved(root / f"{scene}_O0.npz", reference[0])
            cases = candidates
        for name in cases:
            full(pr, sc, nets, name, ops, root, reference)
            gc.collect()
            torch.cuda.empty_cache()
        del reference
    mixed(root, ops)
    manifest["operator_builds"] = ops.builds
    manifest["complete"] = True
    C.jdump(manifest, root / "identity.json")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
