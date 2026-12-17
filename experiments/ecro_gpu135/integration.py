"""One bounded WL132 D01 camera/interface smoke with the original LearnK."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys

import numpy as np
import torch

from measure import C, clock
from tape import execution
from baseline import compare

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_int132"))
import optical_132 as integration


def run(out):
    # This control uses the real integrated entry point and a physical surrounding carrier.
    # It does not require the unrelated learned D3 H2 carrier checkpoint.
    i = integration
    backend = i.D.D01Backend(i.D.fixture_config("SPH"), res=32)
    arm = i.Arm("WL135_interface_smoke", "phys", "learn", "phys", "bridge", parts=("once",))
    pipeline, prepare = clock(lambda: i.Pipeline(backend, arm, n_atoms=4096))
    images, times, evidence = {}, {}, {}
    for label in ("WL132", "G"):
        control = execution(label) if label == "G" else nullcontext([])
        with control as data:
            images[label], times[label] = clock(lambda: pipeline.render(spp=1, seed=135041, res=32))
        evidence[label] = data
    left, right = (images[k] for k in ("WL132", "G"))
    pair = {tag: compare([img], right["components"][tag], fp64=False) for tag, img in left["components"].items()}
    effect = {tag: float(np.max(np.abs(left["components"][tag]))) for tag in pair if tag.startswith("CAM_")}
    report = {"revision": C.git_head(), "config": left["meta"], "setup": prepare, "timings": times,
              "provenance_K": pipeline.p_K.to_json(), "camera_bounds": [left["diagnostics"]["cam"], right["diagnostics"]["cam"]],
              "tag_comparisons": pair, "events_exact": left["events"] == right["events"],
              "xri_mapping_exact": left["xri_mapping"] == right["xri_mapping"],
              "frame_xri": compare([left["frame_xri"]], right["frame_xri"], fp64=False),
              "nonzero_optical_camera_tags": {k: v for k, v in effect.items() if v > 0}, "compiled_tape": evidence["G"],
              "scope": "Existing integrated D01 optical interface with physical room and bridge control. No trained D3 H2 carrier, training, or integration throughput claim."}
    C.jdump(report, out)
    print("Integrated optical groups", len(report["nonzero_optical_camera_tags"]), "queue chunks", len(evidence["G"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.no_grad():
        run(a.out)
    C.flush_profiler()
    os._exit(0)
