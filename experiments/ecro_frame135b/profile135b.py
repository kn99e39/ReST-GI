"""Source-correlated selected GFX capture kept separate from performance data."""

import argparse
import os
from pathlib import Path
import sys

import torch

from scope135b import C, NSYS, Resident, Stages, W, annotate, clock, settings, step
from composition import Frame, assemble, evaluate
from continuation import inputs, output, recorded_walk


def capture(raw):
    stem = raw.resolve() / "trace_combined"
    cmd = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=true",
           "--force-overwrite=true", "--output", str(stem), sys.executable, "-u", __file__, "run", str(stem.with_suffix(".json"))]
    export = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output", str(stem.with_suffix(".sqlite")),
              str(stem.with_suffix(".nsys-rep"))]
    with (raw / "campaign.jsonl").open("a", encoding="utf-8") as log:
        step(raw, stem.name, cmd, log)
        step(raw, "export_combined", export, log, monitoring=False)


def trace(out):
    resident = Resident("B_SPH", ["V0"])
    cfg = settings(resident, "V0", "uniform_1")
    stages = Stages()
    annotate(stages)
    stages.add(recorded_walk, "recorded_exterior", {"while wave(": "recorded_loop", "dr.eval(light, cls)": "recorded_eval"})
    stages.add(inputs, "exterior_input", {})
    stages.add(output, "exterior_output", {})
    stages.add(W.render_n_split, "native_room", {})
    stages.add(assemble, "device_compose", {"n = torch.from_numpy": "native_upload"})
    stages.add(Frame.validation, "full_materialization", {})
    rows = {}
    specs = {"camera": ("S", "E"), "full": ("S", "F", "E", "FE"), "resident": ("S", "F", "FE")}
    for boundary, arms in specs.items():
        for arm in arms:
            call = lambda: evaluate(resident, arm, "V0", cfg, boundary)
            call()
            for phase, source in (("plain", None), ("annotated", stages)):
                key = f"uniform_1/{boundary}/{arm}/{phase}"
                _, rows[key] = clock(call, key, source)
    C.jdump({"pid": os.getpid(), "identity": resident.identity, "rows": rows, "inventory": stages.inventory}, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("capture", "run"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.out)
    else:
        with torch.no_grad():
            trace(args.out)
        C.flush_profiler()
        os._exit(0)
