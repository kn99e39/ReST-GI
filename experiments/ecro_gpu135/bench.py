"""Isolated, repeated timing and paired fidelity at each frozen budget."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from measure import C, P, Resident, clock, execute, match, workload
from measure_camera import O
from baseline import archived_maps, make_frame

PROTOCOL = Path(__file__).with_name("comparison.json")


def settings(resident, view, budget):
    return {**resident.context[view][2], **P["baseline_budgets"][budget]}


def paired(resident, fixture, view, budget, arms, reps, out, include_complete):
    cfg = settings(resident, view, budget)
    row = {"settings": cfg, "identity": resident.identity, "ranges": {}, "workload": {}}
    for label in ("camera", "complete") if include_complete else ("camera",):
        full = label == "complete"
        samples = {tag: [] for tag in arms}
        for tag in arms:
            execute(resident, tag, view, cfg, full)
        for rep in range(reps):
            i = rep % len(arms)
            for tag in arms[i:] + arms[:i]:
                _, sample = clock(lambda: execute(resident, tag, view, cfg, full))
                samples[tag].append(sample)
        known = [execute(resident, "BD", view, cfg, full) for _ in range(2)]
        parity = {}
        for tag in arms:
            record = []
            value = execute(resident, tag, view, cfg, full, record)
            parity[tag] = match(known, value)
            if not full:
                row["workload"][tag] = {"tape": record, "exits": value["diag"]["exits"], "reuse": value["reuse"],
                                        "invocations": value["invocations"]}
            if full and budget == "historical" and tag in ("BD", "G"):
                np.savez_compressed(out / f"{fixture}_{view}_{tag}.npz", HIGH=value["optical_HIGH"], RAW=value["RAW"])
        row["ranges"][label] = {"samples": samples, "parity": parity}
    outliers = [(label, tag, name) for label, record in row["ranges"].items()
                for tag, group in record["parity"].items() for name, value in group.items() if not value["pass"]]
    print(fixture, view, budget, "comparison failures", outliers, flush=True)
    return row


def benchmark(out, mode):
    out.mkdir(exist_ok=True, parents=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    specs = protocol[mode]
    report = {"revision": C.git_head(), "protocol_sha256": C.sha_file(PROTOCOL), "cases": {}}
    for spec in specs:
        fixture, view, budget = (spec[k] for k in ("fixture", "view", "budget"))
        arms, reps, full = spec["arms"], spec["repeats"], spec["complete_frame"]
        resident, init = clock(lambda: Resident(fixture, [view]))
        details = {"resident_bind": init}
        if "G" in arms and "first_frame" not in report:
            parameters = settings(resident, view, budget)
            _, first = clock(lambda: execute(resident, "G", view, parameters, full))
            from replay import device_program

            report["first_frame"] = {"arm": "G", "budget": budget, "measured": first,
                                     "nvrtc_module_ms": device_program(resident.model.dom.sigma_a.device)[0][3]}
        details.update(paired(resident, fixture, view, budget, arms, reps, out, full))
        report["cases"][f"{fixture}/{view}/{budget}"] = details
        C.jdump(report, out / "measurements.json")
    report["complete"] = True
    C.jdump(report, out / "measurements.json")


def changing(out):
    out.mkdir(exist_ok=True, parents=True)
    resident, init = clock(lambda: Resident("B_SPH", ["V0", "V1"]))
    sequence, arms = ("V0", "V1", "V0", "V1"), ("BD", "G")
    report = {"revision": C.git_head(), "sequence": sequence, "identity": resident.identity, "resident_bind": init, "modes": {}}
    for full in (False, True):
        frame = {a: [] for a in arms}
        samples = {a: [] for a in arms}
        for arm in arms:
            execute(resident, arm, "V0", settings(resident, "V0", "uniform_4"), full)
            for view in sequence:
                value, sample = clock(lambda: execute(resident, arm, view, settings(resident, view, "uniform_4"), full))
                frame[arm].append(value)
                samples[arm].append(sample)
        key = "complete" if full else "camera"
        report["modes"][key] = {"samples": samples, "comparison": [match([a], b) for a, b in zip(frame["BD"], frame["G"])],
                                 "camera_changed": not np.array_equal(frame["G"][0]["camera_tagged"] if full else
                                                                      frame["G"][0]["cam"][O.ARM_CAM],
                                                                      frame["G"][1]["camera_tagged"] if full else
                                                                      frame["G"][1]["cam"][O.ARM_CAM])}
    (moved_maps, moved_sha), archive_load = clock(lambda: archived_maps("E2_MOV"))

    def bind_moved():
        _, scene = O.scene("E2_MOV")
        context = {"V0": make_frame(scene, moved_maps, "V0")}
        return SimpleNamespace(scene=scene, context=context, model=O.RS.LearnK(scene.pl.dom, resident.model.net))

    moved, bind = clock(bind_moved)
    report["edit"] = {"scene": moved.scene.ident(), "map_sha256": moved_sha, "archive_load": archive_load,
                      "binding": bind, "frames": {}}
    cfg = settings(moved, "V0", "uniform_4")
    values = {}
    for arm in arms:
        records = []
        values[arm], report["edit"]["frames"][arm] = clock(lambda: execute(moved, arm, "V0", cfg, True, records))
        report["edit"]["frames"][arm]["tape"] = records
    report["edit"]["comparison"] = match([values["BD"]], values["G"])
    C.jdump(report, out / "changing.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("primary", "held", "changing"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.no_grad():
        if a.mode == "changing":
            changing(a.out)
        else:
            benchmark(a.out, a.mode)
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
