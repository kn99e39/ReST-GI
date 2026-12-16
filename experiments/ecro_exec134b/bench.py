"""Synchronized paired measurements and address audits for the experiment-local sink."""

import argparse
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from runtime import (BASE, C, O, SETTINGS, Binding, Workload, clock, digest, example_run, parity, prepare,
                     select_batch, snapshot)
from diagnose import apply_lock
from baseline import PROTOCOL as WL134, WA, archived_maps, make_frame, scene_state
from source_basis import direct_maps, with_colours
from evaluate import map_composition


def locked(label):
    work = prepare(label)
    if label == "sphere_bounce":
        work = apply_lock(work, C.REPO / "results/diag134a/primary/bounce_atoms.pt")
    return work


def warm_trials(functions, n=5):
    for fn in functions.values():
        for _ in range(2):
            fn()
    samples = {arm: [] for arm in functions}
    keys = list(functions)
    for i in range(n):
        cohort = keys if i < (n + 1) // 2 else keys[::-1]
        offset = i % len(keys)
        for arm in cohort[offset:] + cohort[:offset]:
            value, marks = clock(functions[arm])
            samples[arm].append(marks)
            del value
    return samples


def measure_binding(scene, arm):
    return clock(lambda: Binding(scene, arm))


def compact(out, arms, development=False):
    report = {"revision": C.git_head(), "protocol_sha256": C.sha_file(Path(__file__).with_name("protocol.json")),
              "environment": C.env_record(), "cases": {}}
    for fixture, sizes in SETTINGS["compact"].items():
        example = locked(fixture)
        checkpoint = example.identity["checkpoint"]
        assert checkpoint["sha256"] == SETTINGS["response_sha256"]
        bounds, costs = {}, {}
        for arm in arms:
            bounds[arm], costs[arm] = measure_binding(example.scene, arm)
        record = {"identity": example.identity, "bindings": costs, "sizes": {}}
        for size in (16384,) if development else sizes:
            probe = select_batch(example, size)
            calls = {arm: (lambda binding=binding: example_run(probe, binding)) for arm, binding in bounds.items()}
            times = warm_trials(calls)
            controls = [snapshot(probe.run(), False) for _ in range(2)]
            checked = {arm: parity(controls, snapshot(action(), False)) for arm, action in calls.items()}
            record["sizes"][str(size)] = {"input_sha256": digest(probe.atoms[:-1]), "times": times, "parity": checked}
            print(fixture, size, {arm: round(median(t["wall_ms"] for t in seq), 2) for arm, seq in times.items()}, flush=True)
        record["resident"] = {arm: binding.resident() for arm, binding in bounds.items()}
        report["cases"][fixture] = record
        C.jdump(report, out)
    report["complete"] = True
    C.jdump(report, out)


def update(root, name, arm):
    pr, scene, nets, identity = scene_state(name)
    if name == "E4_TSPH2":
        scene = with_colours(scene, [(37, 0, 19)])
    binding, binding_cost = measure_binding(scene, arm)
    with map_composition(binding) as counts:
        (maps, ledger), build = clock(lambda: direct_maps(pr, scene, nets, name))
    ctx, irr, config = make_frame(scene, maps)
    response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
    frame, render = clock(lambda: WA.frame(scene, ctx, "V0", config, WL134["camera_seed"], response, irr, True))
    file = root / f"{name}_{arm}"
    torch.save(maps, file.with_suffix(".pt"))
    np.savez_compressed(file.with_suffix(".npz"), **frame)
    result = {"scene": scene.ident(), "arm": arm, "checkpoint": identity, "settings": config, "counts": counts,
              "binding": binding_cost, "resident": binding.resident(), "maps": build, "frame": render, "ledger": ledger,
              "complete_ms": binding_cost["wall_ms"] + build["wall_ms"] + render["wall_ms"]}
    if arm == "O0" and name != "E4_TSPH2":
        refs, sha = archived_maps(name)
        result["archive_sha256"] = sha
        result["archive_comparison"] = {key: torch.equal(refs[key], value) for key, value in maps.items()}
    C.jdump(result, file.with_suffix(".json"))
    print(name, arm, round(result["complete_ms"], 1), result.get("archive_comparison", ""), flush=True)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("compact", "development", "update"))
    cli.add_argument("output", type=Path)
    cli.add_argument("arms", nargs="+")
    cli.add_argument("--scene", default="B_SPH")
    args = cli.parse_args()
    if args.mode == "update":
        args.output.mkdir(parents=True, exist_ok=True)
        for arm in args.arms:
            update(args.output, args.scene, arm)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        compact(args.output, args.arms, args.mode == "development")
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
