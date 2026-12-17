"""Measure whether optical progression still returns to the host by order."""

import argparse
import os
from pathlib import Path
import sys

import torch

from timing import settings
from control import CA, C, Resident, clock, frame
from device_schedule import geometry_stage, tape
from measure_camera import W, NSYS, Stages, step
from candidate import annotate
from replay import ResidentQueue


def trace(out):
    print("captured renderer PID", os.getpid(), flush=True)
    resident = Resident("B_SPH", ["V0"])
    stages = Stages()
    annotate(stages)
    stages.add(CA.SC.first_hit_ml, "current_first_hit", {})
    stages.add(CA.opt_readout_ml, "room_first_optical", {})
    stages.add(W.render_n_split, "native_split", {})
    stages.add(tape.schedule, "G_geometry", {
        "selected = torch.nonzero": "G_active", "t, face = dom.leave": "G_boundary",
        "attenuation = torch.exp": "G_direction_and_attenuation"})
    stages.add(geometry_stage, "S_geometry_scope", {
        "launch(count": "S_count", "ranks = torch.cumsum": "S_rank",
        "layout = torch.cat": "S_layout_readback", "launch(emit": "S_emit",
        "reverse_entry =": "S_reverse_entry"})
    stages.add(tape.response_weights, "response_tiles", {})
    stages.add(ResidentQueue.__call__, "throughput_replay", {})
    rows = {}
    for budget in ("uniform_1", "uniform_4", "historical"):
        config = settings(resident, "V0", budget)
        for full in (False, True):
            boundary = "complete" if full else "camera"
            for arm in ("G", "S"):
                fn = lambda: frame(resident, arm, "V0", config, full)
                fn()
                for mode, markers in (("plain", None), ("annotated", stages)):
                    label = f"{budget}/{boundary}/{arm}/{mode}"
                    _, rows[label] = clock(fn, label, markers)
        print("captured", budget, flush=True)
    C.jdump({"pid": os.getpid(), "rows": rows, "inventory": stages.inventory, "identity": resident.identity}, out)


def capture(out):
    stem = out.resolve() / "trace_scheduling"
    ns = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=true",
          "--force-overwrite=true", "--output", str(stem), sys.executable, "-u", __file__, "trace", str(stem.with_suffix(".json"))]
    export = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output", str(stem.with_suffix(".sqlite")),
              str(stem.with_suffix(".nsys-rep"))]
    with (out / "campaign.jsonl").open("a", encoding="utf-8") as log:
        step(out, stem.name, ns, log)
        step(out, "export_scheduling", export, log, monitoring=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("trace", "capture"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.out)
    else:
        with torch.no_grad():
            trace(args.out)
        C.flush_profiler()
        os._exit(0)
