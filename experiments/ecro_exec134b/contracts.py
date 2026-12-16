"""Cross-check current exterior correspondence, nondefault inputs and sink ownership."""

import argparse
import copy
import os
from pathlib import Path

import torch

from audit import boundary_audit, records
from baseline import first_batch
from bench import locked, warm_trials
from diagnose import Captured
from runtime import C, O, BASE, Binding, Workload, clock, digest, parity, select_batch, snapshot


def address_audit(example, binder, rays):
    pl = example.scene.pl
    emitter = example.scene.lights[0]
    stats = {"rows": 0, "blocked_or_missed": 0, "receiver_differences": 0, "face_differences": 0,
             "selected_index_or_payload_differences": 0, "hit_coordinates_exact": True,
             "coincident_receiver_rows": 0, "error_flux_rgb": [0.0, 0.0, 0.0], "examples": []}
    for order, (position, _, direction, flux, _) in enumerate(rays):
        origin, direct = pl.rigid.to_world_p(position), pl.rigid.to_world_d(direction)
        original = O.K.S.G.room_hit(origin, direct, O.K.O.t3(emitter["pos"]))
        hit, u, v, dist, dest = binder.receiver.query(origin, direct, emitter)
        face0, u0, v0, d0 = original
        addr0 = O.K.S.bin_index(face0, u0, v0)
        good0, good = addr0 >= 0, dest >= 0
        mismatch = addr0 != dest
        stats["rows"] += len(position)
        stats["blocked_or_missed"] += int((~good0).sum())
        stats["receiver_differences"] += int(mismatch.sum())
        stats["face_differences"] += int((face0 != hit).sum())
        stats["hit_coordinates_exact"] &= all(torch.equal(a, b) for a, b in ((u0, u), (v0, v), (d0, dist)))
        selected, payload = dest[good], flux[good]
        stats["selected_index_or_payload_differences"] += int(not torch.equal(addr0[good0], selected) or
                                                              not torch.equal(flux[good0], payload))
        stats["coincident_receiver_rows"] += len(selected) - len(selected.unique())
        stats["error_flux_rgb"] = [a + b for a, b in zip(stats["error_flux_rgb"], flux[mismatch].abs().sum(0).tolist())]
        for i in mismatch.nonzero().flatten()[:max(0, 12 - len(stats["examples"]))].tolist():
            stats["examples"].append({"order": order, "original": int(addr0[i]), "candidate": int(dest[i]),
                                      "origin": origin[i].tolist(), "direction": direct[i].tolist()})
    return stats


def compare_rough(arm):
    pr, sc = O.scene("B_RSPH")
    nets, identity = O.nets_for(pr, sc)
    example = select_batch(Workload(sc, O.RS.LearnK(sc.pl.dom, nets[O.SEED]), first_batch(pr, sc, "light"), {}), 2048)
    old_outputs = [snapshot(example.run(), False) for _ in range(2)]
    binding = Binding(sc, arm)
    result = example.run(function=binding)
    old, exits = records(example)
    return {"checkpoint": identity, "rows": 2048, "parity": parity(old_outputs, snapshot(result, False)),
            "boundary": boundary_audit(binding.boundary, exits), "receiver": address_audit(example, binding, exits),
            "rng_exact": torch.equal(old[3].get_state(), result[3].get_state())}


def edge_test(example, binder, arm):
    receiver = binder.receiver
    counts = receiver.metadata
    t = O.K.S.HB_R
    device = counts.device
    face = torch.arange(-1, len(counts) + 1, device=device).repeat_interleave(6)
    widths = counts[face.clamp(0, len(counts) - 1), 0].to(torch.float64)
    trial = torch.tensor([-1e-14, 0, t, 2 * t, -1.0, 1.0], device=device, dtype=torch.float64).repeat(len(counts) + 2)
    region = torch.arange(6, device=device).repeat(len(counts) + 2)
    u = torch.where(region >= 4, widths * t + trial * 1e-14, trial)
    v = torch.where(region == 2, torch.full_like(trial, t), torch.zeros_like(trial))
    addressing = torch.equal(receiver.address(face, u, v), O.K.S.bin_index(face, u, v))

    # All rays miss through the open/blocked region in this zero-contribution control.
    p, f, _, _, seed = example.atoms
    source_exit = p[:8]
    outward = torch.zeros_like(source_exit)
    outward[:, 2] = 1
    zeros = torch.zeros_like(source_exit)
    ray = (source_exit, f[:8], outward, zeros, +1)
    orig, buffers = example.original_sink()
    from runtime import AddressedSink

    _, candidate = example.original_sink()
    sink = AddressedSink(O.K.Sink(example.scene.pl, example.scene.lights[0], *(i[0] for i in candidate)), arm,
                         binder.boundary, receiver)
    orig.put(0, 0, ray[0], ray[2], ray[3], face=ray[1])
    sink.put(0, 0, ray[0], ray[2], ray[3], face=ray[1])
    even = all(torch.equal(a, b) for a, b in zip(buffers, candidate))
    deliberately_empty = receiver.address(torch.full_like(f[:8], -1), u[:8], v[:8])
    return {"receiver_edge_exact": addressing, "n_edge_rows": len(face), "zero_deposits_match": even,
            "empty_receiver_selection": bool((deliberately_empty == -1).all())}


def rotated(example, original, rays, arm):
    sc = copy.copy(example.scene)
    sc.pl = copy.copy(sc.pl)
    sc.pl.rigid = O.K.O.Rigid(O.K.O.rot_y(.293), (.12, .95, -.24))
    adjusted = Workload(sc, example.response, example.atoms, example.identity)
    new = Binding(sc, arm)
    stale_rejected = False
    try:
        adjusted.run(function=original)
    except ValueError:
        stale_rejected = True
    new_light = dict(sc.lights[0], pos=(.1, 1.5, -.45))
    p, _, d, _, _ = rays[0]
    world = (sc.pl.rigid.to_world_p(p[:512]), sc.pl.rigid.to_world_d(d[:512]))
    correct = O.K.S.G.room_hit(*world, O.K.O.t3(new_light["pos"]))
    candidate = new.receiver.query(*world, new_light)
    return {"pose": sc.pl.rigid.ident(), "query": address_audit(adjusted, new, rays[:2]),
            "unchanged_intrinsic_descriptor": new.boundary.identity == original.boundary.identity,
            "stale_placement_binding_rejected": stale_rejected,
            "changed_emitter_exact": all(torch.equal(a, b) for a, b in zip(correct, candidate[:4]))}


def run(out, arm):
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"revision": C.git_head(), "arm": arm, "cases": {}}
    for fixture in ("sphere_bounce", "prism_fix", "lens_fix"):
        example = select_batch(locked(fixture), 16384)
        binding = Binding(example.scene, arm)
        _, exits = records(example)
        samples = [item for i, item in enumerate(exits) if i in (0, 1, 7, 31, 63)]
        p, f, d, _, s = samples[2]
        world_o, world_d = example.scene.pl.rigid.to_world_p(p), example.scene.pl.rigid.to_world_d(d)
        lt = example.scene.lights[0]
        fc, u, v, _ = O.K.S.G.room_hit(world_o, world_d, O.K.O.t3(lt["pos"]))
        args = (world_o, world_d)
        original = O.K.S.G.room_hit
        controls = {
            "boundary_original": lambda: example.scene.pl.ports.coords(p, f, d, s),
            "boundary_candidate": lambda: binding.boundary.address(p, f, d, s),
            "flight_original": lambda: original(*args, O.K.O.t3(lt["pos"])),
            "flight_candidate_bound_emitter": lambda: original(*args, binding.receiver.emitters[tuple(lt["pos"])]),
            "receiver_original": lambda: O.K.S.bin_index(fc, u, v),
            "receiver_candidate": lambda: binding.receiver.address(fc, u, v),
        }
        row = {"input": example.identity, "query": address_audit(example, binding, exits),
               "edge_cases": edge_test(example, binding, arm), "resident": binding.resident(),
               "selected_order_7_substage": warm_trials(controls)}
        if fixture == "sphere_bounce":
            row["rigid_rotation_translation"] = rotated(example, binding, exits, arm)
        report["cases"][fixture] = row
        C.jdump(report, out)
        print(fixture, row["query"]["rows"], row["query"]["receiver_differences"], flush=True)
    report["rough"] = compare_rough(arm)
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", default="ABC")
    args = parser.parse_args()
    with torch.no_grad():
        run(args.output, args.arm)
    C.flush_profiler()
    os._exit(0)
