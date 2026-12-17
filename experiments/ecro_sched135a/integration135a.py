"""Use the real WL132 optical boundary with its original receiver and physical carrier."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

from control import C, clock, execution
from baseline import compare

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_int132"))
import optical_132 as integrated


def run(out):
    i = integrated
    backend = i.D.D01Backend(i.D.fixture_config("SPH"), res=32)
    arm = i.Arm("WL135A_interface_smoke", "phys", "learn", "phys", "bridge", parts=("once",))
    pipeline, init = clock(lambda: i.Pipeline(backend, arm, n_atoms=4096))
    outputs, elapsed, events = {}, {}, {}
    for variant in ("G", "S"):
        with execution(variant, standalone=False) as evidence:
            outputs[variant], elapsed[variant] = clock(lambda: pipeline.render(spp=1, seed=135041, res=32))
        events[variant] = evidence
    a, b = outputs["G"], outputs["S"]
    compare_rgb = {tag: compare([im], b["components"][tag], fp64=False) for tag, im in a["components"].items()}
    report = {"revision": C.git_head(), "identity": a["meta"], "checkpoint": pipeline.p_K.to_json(), "init": init,
              "comparison": compare_rgb, "frame_xri": compare([a["frame_xri"]], b["frame_xri"], fp64=False),
              "event_labels": a["events"] == b["events"], "routing": a["xri_mapping"] == b["xri_mapping"],
              "cam": [a["diagnostics"]["cam"], b["diagnostics"]["cam"]], "times": elapsed, "records": events,
              "nonzero_cam": sum(int(k.startswith("CAM_") and np.any(x)) for k, x in a["components"].items()),
              "scope": "Actual WL132 D01 with frozen LearnK and original physical surrounding carrier. No D3 performance inference."}
    C.jdump(report, out)
    print("WL132 exact components", sum(int(x["bitwise"]) for x in compare_rgb.values()), "/", len(compare_rgb), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.no_grad():
        run(a.out)
    C.flush_profiler()
    os._exit(0)
