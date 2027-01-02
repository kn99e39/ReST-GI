"""Physical path-support check with the existing WL140E Spaceship fixtures."""

import argparse
import faulthandler
import gc
import json
import os
import sys
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCENES = ("original", "pillars", "floor")
PACKETS = 1 << 19


def depth_check(depth):
    """A passive scalar mode of C S with eigenvalue one half and unit source."""
    first_flight = Fraction(1, 2)
    learned = sum(first_flight ** (order - 1) for order in range(3, depth - 1))
    direct = first_flight + learned
    canonical = first_flight + first_flight * direct
    assert canonical - direct == first_flight ** (depth - 2) > 0
    return {"direct": str(direct), "canonical": str(canonical), "missing": str(canonical - direct)}


def trace_scene(which):
    sys.path[:0] = [str(ROOT), str(ROOT / "experiments/coflo140e")]
    os.environ.setdefault("SHIPS_KEPT", str(ROOT / "results/coflo140e/kept"))
    from light import Three, FRAME0, ball, part
    from coflo.physical import tracing
    from coflo.physical.interop import index_torch, install, release_device_memory, to_torch3, to_torch_rgb
    from coflo.training.targets import slots
    from coflo.transport.compose import GLOBAL_CHAIN
    from coflo.transport.delta_chains import chain_surfaces
    import drjit as dr
    import torch

    # Keep cyclic collection outside Dr.Jit calls, as in the WL173 driver.
    faulthandler.enable()
    gc.disable()
    # WL140E's near/rest emitter wraps Torch tensors in Mitsuba arrays. Use
    # Dr.Jit's native DLPack importer for those arrays on this Windows runner.
    install(False)
    ship = Three(which)
    ship.stand(FRAME0, mitsuba=True)
    carrier = ship.carrier
    depth = int(ship.P["depth"])
    assert [k for k in range(1, depth + 1) if "Yg" in slots(k, depth)] == list(range(3, depth - 1))
    assert [k for k in range(1, depth + 1) if "Yh" in slots(k, depth)] == list(range(3, depth))
    assert GLOBAL_CHAIN == 2
    names = [spec.shape_id for spec in carrier.specs]
    chains = chain_surfaces(ship.adapter, carrier).nonzero().flatten().tolist()
    print(f"{which}: {len(chains)} chain surfaces, depth {depth}", flush=True)
    centre, radius = ball(ship, FRAME0, 3.)
    scene_index = SCENES.index(which)
    mi = ship.adapter.mi

    def owned_packets(launch):
        def emit(adapter, count, generator):
            packets = launch(adapter, count, generator)
            lanes = dr.width(packets.flux)
            indices = dr.arange(mi.UInt32, lanes)

            def copy(values):
                copied = dr.empty(type(values), lanes)
                dr.scatter(copied, values, indices)
                return copied

            result = tracing.Packets(copy(packets.origin), copy(packets.direction), copy(packets.flux))
            dr.eval(result.origin, result.direction, result.flux)
            return result

        return emit

    def trace(family, replica):
        orders = (3,) if family == 0 else (3, depth - 1)
        counts = {k: torch.zeros(len(names), dtype=torch.int64, device=carrier.device) for k in orders}
        fluxes = {k: torch.zeros((len(names), 3), dtype=torch.float64, device=carrier.device) for k in orders}
        bins = torch.zeros((carrier.NP * carrier.NB, 3), dtype=torch.float64, device=carrier.device)

        def allow(order, _hit, surface):
            on_chain = tracing.among(surface, chains)
            return on_chain if family == 0 and order < 3 else ~on_chain

        def tally(order, departure):
            if order not in counts:
                return
            surface = index_torch(departure.surface).long()
            flux = to_torch_rgb(departure.packets.flux).double()
            counts[order].index_add_(0, surface, torch.ones_like(surface))
            fluxes[order].index_add_(0, surface, flux)
            if order == 3 and len(surface):
                patch, direction, _, _ = carrier.address(
                    surface, to_torch3(departure.point), to_torch3(departure.packets.direction),
                    index_torch(departure.prim),
                )
                bins.index_add_(0, patch.long() * carrier.NB + direction.long(), flux)

        launched = []
        for stratum, near in enumerate((True, False)):
            seed = 18100001 + 10000 * scene_index + 1000 * replica + 100 * family + 10 * stratum
            emit = tracing.emit
            tracing.emit = owned_packets(part(near, centre, radius, 8 if near else 1, seed))
            try:
                rgb = tracing.trace_light(ship.adapter, PACKETS, max(orders), seed,
                                          on_departure=tally, allow=allow, population=PACKETS, settled=3)
            finally:
                tracing.emit = emit
            launched.append(dict(seed=seed, near=near, rgb=rgb.tolist()))
            gc.collect()
            release_device_memory()
            print(f"{which}: replica {replica}, family {family}, stratum {stratum} complete", flush=True)
        results = {}
        for order in orders:
            by_shape = {name: dict(packets=n, rgb=rgb)
                        for name, n, rgb in zip(names, counts[order].tolist(), fluxes[order].tolist()) if n}
            results[order] = dict(packets=int(counts[order].sum()), rgb=fluxes[order].sum(0).tolist(), by_shape=by_shape)
        return dict(launched=launched, by_order=results), bins

    replicas = []
    for replica in range(2):
        chain, chain_bins = trace(0, replica)
        ordinary, ordinary_bins = trace(1, replica)
        both = chain_bins.sum(1).gt(0) & ordinary_bins.sum(1).gt(0)
        replicas.append(dict(chain_chain_receiver=chain, nonchain=ordinary, common_b3_bins=int(both.sum()),
                             common_b3_chain_rgb=chain_bins[both].sum(0).tolist(),
                             common_b3_nonchain_rgb=ordinary_bins[both].sum(0).tolist()))
    return dict(scene=which, depth=depth, pose=FRAME0, patches=carrier.NP, chain_surfaces=[names[k] for k in chains],
                dielectric_excursions=[names[k] for k in tracing.dielectric_specs(ship.adapter)],
                torch=torch.__version__, mitsuba=ship.adapter.mi.__version__, device=torch.cuda.get_device_name(),
                replicas=replicas, scalar=depth_check(depth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", choices=SCENES)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.scene is None:
        print(json.dumps(depth_check(16), indent=2))
        return
    if args.output is None:
        parser.error("the scene trace needs an output path")
    result = trace_scene(args.scene)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(f"Saved {args.output}", flush=True)
    # The project's retained WL140E driver also bypasses Windows CUDA teardown.
    os._exit(0)


if __name__ == "__main__":
    main()
