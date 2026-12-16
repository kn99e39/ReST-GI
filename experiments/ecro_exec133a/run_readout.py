"""Stage D matched E2 readout timing and NVTX trace ranges."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from qualify import C, PROTOCOL, PROTOCOL_PATH, compare, measure
import run_functional as F
from functional import Operators
from inference import ResidentNative, build_edit
from readout import unthrottled_er
from run_selective import evaluate
from selective import DemandPlan

H = F.H


def setup_state(E, cfg, spec, operators, model, arm):
    x, _ = E["ch"].inputs("light", {"lights": cfg})
    plan = DemandPlan(H.arm_parts(E, arm)[1], H.NB)
    tables = {arm: evaluate(E, arm, x, operators, plan)["receiver"]}
    co = E["co"]
    native = ResidentNative(co.ctx, model, co.patches, co.recv).evaluate(cfg)
    reps = F.prepare_readout(E, cfg, tables, native)
    cam = dict(H.pt86.S.FX["camera"], res=spec["res"])
    return co.ctx, cam, reps


def timed_readouts(E, cfg, spec, operators, model, arm, trace):
    ctx, cam, reps = setup_state(E, cfg, spec, operators, model, arm)
    cached_lights = H.pt86.Lights(cfg)

    def previous(seed, spp):
        return H.RD.er_render(ctx, H.pt86.Lights(cfg), cam, spec["res"], spp, seed, reps=reps, b=spec["b"])

    def candidate(seed, spp):
        return unthrottled_er(ctx, cached_lights, cam, spec["res"], spp, seed, reps, spec["b"])

    seed = spec["draws"][0]
    if trace:
        previous(seed, spec["b"])
        candidate(seed, spec["b"])
        for step in range(5):
            for label, render in (("previous", previous), ("candidate", candidate)):
                H.sync()
                with C.nvtx(f"D/{label}/16spp/{step}"):
                    render(seed + step, spec["b"])
                    H.sync()
        return {}
    settings = PROTOCOL["qualification"]
    n = settings["plain_replays"] + 1
    result = {}
    for spp in (spec["b"], spec["spp"]):
        plain = [previous(seed, spp) for _ in range(n)]
        optimized = candidate(seed, spp)
        result[f"parity_{spp}spp"] = {k: compare([r[k] for r in plain], v) for k, v in optimized.items()}
        result[f"timing_{spp}spp"] = {
            label: measure(lambda: run(seed, spp), H.sync, None if spp == spec["b"] else 5)
            for label, run in (("previous", previous), ("candidate", candidate))
        }
    result["sizes"] = {key: int(value.nbytes) for key, value in optimized.items()}
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    st = H.common_state(False)
    operators = Operators()
    model = H.RD.load_glossy(1)
    report = {"env": C.env_record(), "protocol_sha256": C.sha_file(PROTOCOL_PATH), "revision": C.git_head(), "views": {}}
    e0 = st["E"]
    for view in (("E2_T0_fix",) if args.trace else ("E2_T0_fix", "E2_T1_L119")):
        spec = st["specs"][view]
        state = e0 if spec["geometry"] == "E2_T0" else build_edit(e0, st["c0p"])
        cfg = H.RD.view_light(spec, state["g"], None)
        report["views"][view] = timed_readouts(state, cfg, spec, operators, model, F.ARMS[0], args.trace)
    report["qualified"] = all(metric["pass"] for view in report["views"].values()
                              for key, group in view.items() if key.startswith("parity_")
                              for metric in group.values())
    C.jdump(report, args.output)
    print(f"Stage D fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
