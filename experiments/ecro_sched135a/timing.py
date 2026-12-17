"""WL135A synchronized same-input benchmark and current-state binding evidence."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from control import C, CA, O, Resident, clock, frame, match
from device_schedule import program
from measure import P as WL135, W
from baseline import archived_maps, make_frame

PROTOCOL = Path(__file__).with_name("protocol.json")
P = json.loads(PROTOCOL.read_text(encoding="utf-8"))
ARMS = ("G", "S")


def settings(resident, view, budget):
    return {**resident.context[view][2], **WL135["baseline_budgets"][budget]}


def paired(resident, fixture, view, budget, out, complete):
    config = settings(resident, view, budget)
    row = {"settings": config, "identity": resident.identity, "ranges": {}, "workload": {}}
    for boundary in ("camera", "complete") if complete else ("camera",):
        full = boundary == "complete"
        samples = {a: [] for a in ARMS}
        for arm in ARMS:
            frame(resident, arm, view, config, full)
        for i in range(4):
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                _, time = clock(lambda: frame(resident, arm, view, config, full))
                samples[arm].append(time)
        ref = [frame(resident, "G", view, config, full) for _ in range(2)]
        parity = {}
        for arm in ARMS:
            stats = {}
            candidate = frame(resident, arm, view, config, full, stats)
            parity[arm] = match(ref, candidate)
            if not full:
                row["workload"][arm] = {**stats, "exits": candidate["diag"]["exits"], "invocations": candidate["invocations"]}
            if full and budget == "historical":
                np.savez_compressed(out / f"{fixture}_{view}_{arm}.npz", HIGH=candidate["optical_HIGH"], RAW=candidate["RAW"])
        row["ranges"][boundary] = {"samples": samples, "parity": parity}
    return row


def benchmark(out, mode):
    out.mkdir(exist_ok=True, parents=True)
    record = {"revision": C.git_head(), "protocol_sha256": C.sha_file(PROTOCOL), "cases": {},
              "environment": C.env_record({"mitsuba": W.mi.__version__, "drjit": W.dr.__version__})}
    for fixture, view, budget, full in P[mode]:
        resident, setup = clock(lambda: Resident(fixture, [view]))
        if mode == "primary" and "cold" not in record:
            _, cold = clock(lambda: frame(resident, "S", view, settings(resident, view, budget), True))
            record["cold"] = {"first_complete": cold, "resident_bind": setup,
                              "scheduler_compile_load_ms": program(resident.model.dom.sigma_a.device)[0][3]}
        row = paired(resident, fixture, view, budget, out, full)
        row["resident_bind"] = setup
        key = f"{fixture}/{view}/{budget}"
        record["cases"][key] = row
        C.jdump(record, out / "measurements.json")
        misses = [(p, k) for p, r in row["ranges"].items() for k, x in r["parity"]["S"].items() if not x["pass"]]
        print(key, "WL135 envelope misses", misses, "exits", [r["exits"] for r in row["workload"].values()], flush=True)
    record["complete"] = True
    C.jdump(record, out / "measurements.json")


def changing(out):
    out.mkdir(exist_ok=True, parents=True)
    resident, bind = clock(lambda: Resident("B_SPH", ["V0", "V1"]))
    seq = ("V0", "V1", "V0", "V1")
    record = {"revision": C.git_head(), "resident_bind": bind, "sequence": seq, "boundaries": {}}
    for full in (False, True):
        samples = {a: [] for a in ARMS}
        outputs = {a: [] for a in ARMS}
        for arm in ARMS:
            frame(resident, arm, "V0", settings(resident, "V0", "uniform_4"), full)
            for view in seq:
                value, time = clock(lambda: frame(resident, arm, view, settings(resident, view, "uniform_4"), full))
                outputs[arm].append(value)
                samples[arm].append(time)
        images = [x["optical_HIGH"] if full else x["cam"][O.ARM_CAM] for x in outputs["S"]]
        record["boundaries"]["complete" if full else "camera"] = {
            "samples": samples, "paired": [match([a], b) for a, b in zip(*outputs.values())],
            "changed_pose": not np.array_equal(images[0], images[1]), "returns_to_pose": match([outputs["S"][0]], outputs["S"][2])}
    (maps, sha), maps_load = clock(lambda: archived_maps("E2_MOV"))

    def bind_edit():
        _, scene = O.scene("E2_MOV")
        return SimpleNamespace(scene=scene, context={"V0": make_frame(scene, maps, "V0")},
                               model=O.RS.LearnK(scene.pl.dom, resident.model.net))

    edited, bind = clock(bind_edit)
    changed = {"input": edited.scene.ident(), "map_sha256": sha, "map_load": maps_load, "state_bind": bind, "complete": {}}
    outputs = []
    for arm in ARMS:
        stats = {}
        value, time = clock(lambda: frame(edited, arm, "V0", settings(edited, "V0", "uniform_4"), True, stats))
        outputs.append(value)
        changed["complete"][arm] = {**time, **stats}
    changed["paired"] = match([outputs[0]], outputs[1])
    record["edit"] = changed
    C.jdump(record, out / "changing.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("primary", "held", "changing"))
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with torch.no_grad():
        if args.mode == "changing":
            changing(args.out)
        else:
            benchmark(args.out, args.mode)
    C.flush_profiler()
    os._exit(0)
