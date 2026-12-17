"""Separate CUDA/NVTX evidence for complete and camera-only estimators."""

import argparse
import os
from pathlib import Path
import sys

import torch

from bench import settings
from measure import CA, C, Resident, W, clock, execute
from measure_camera import NSYS, Stages, step
from candidate import annotate
from replay import ResidentQueue
from tape import response_weights, reverse_incidence, schedule


def capture(root):
    stem = root.resolve() / "trace_compilation"
    command = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=true",
               "--force-overwrite=true", "--output", str(stem), sys.executable, "-u", __file__, "trace", str(stem.with_suffix(".json"))]
    with (root / "campaign.jsonl").open("a", encoding="utf-8") as stream:
        step(root, stem.name, command, stream)
        export = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output", str(stem.with_suffix(".sqlite")),
                  str(stem.with_suffix(".nsys-rep"))]
        step(root, "export_compilation", export, stream, monitoring=False)


def trace(out):
    print("captured renderer PID", os.getpid(), flush=True)
    r = Resident("B_SPH", ["V0"])
    stages = Stages()
    stages.add(CA.SC.first_hit_ml, "current_first_hit", {})
    stages.add(CA.opt_readout_ml, "room_first_optical", {})
    stages.add(W.render_n_split, "native_split", {})
    stages.add(schedule, "tape_geometry", {"selected = torch.nonzero": "tape_active", "t, face = dom.leave": "tape_boundary",
                                          "attenuation = torch.exp": "tape_attenuation"})
    stages.add(reverse_incidence, "reverse_incidence", {})
    stages.add(response_weights, "response_tiles", {"y = net.eval_fixed": "fixed_response_dispatch"})
    stages.add(ResidentQueue.__init__, "device_queue_build", {})
    stages.add(ResidentQueue.__call__, "device_queue_replay", {})
    annotate(stages)
    rows = {}
    for budget in ("uniform_1", "uniform_4", "historical"):
        cfg = settings(r, "V0", budget)
        for full in (False, True):
            for arm in ("BD", "G"):
                fn = lambda: execute(r, arm, "V0", cfg, full)
                fn()
                kind = "complete" if full else "camera"
                for mode, source in (("plain", None), ("annotated", stages)):
                    k = f"{budget}/{kind}/{arm}/{mode}"
                    _, rows[k] = clock(fn, k, source)
        print("traced", budget, flush=True)
    C.jdump({"pid": os.getpid(), "rows": rows, "identity": r.identity, "inventory": stages.inventory}, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("trace", "capture"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.mode == "capture":
        capture(a.out)
    else:
        with torch.no_grad():
            trace(a.out)
        C.flush_profiler()
        os._exit(0)
