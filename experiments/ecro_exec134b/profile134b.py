"""Re-profile original and candidate source spans and same-clock CUDA work."""

import argparse
import os
from pathlib import Path
import sys

import torch

from addressing import BoundaryAddress
from bench import locked
from diagnose import Stages, clock, parity, select_batch, snapshot
from receiver import ReceiverAddress
from runtime import AddressedSink, Binding, C
from campaign import NSYS, step


def staged_annotations():
    stages = Stages()
    stages.add(AddressedSink.put, "candidate_sink", {
        "if self.boundary is None": "candidate_boundary", "self.xb[order]": "candidate_boundary_add",
        "ray_o =": "candidate_world_transform", "if self.receiver is None": "candidate_exterior_receiver",
        "use = address >= 0": "candidate_payload", "self.maps[family]": "candidate_family_add",
        "if tir is not None": "candidate_tir", "if \"A\" not in self.flags": "candidate_order"})
    stages.add(BoundaryAddress.frame, "device_boundary_frame", {
        "q = position": "device_boundary_coordinates", "t0 =": "device_boundary_tangent"})
    stages.add(BoundaryAddress.angular, "device_boundary_angular", {})
    stages.add(ReceiverAddress.query, "candidate_exterior_flight", {})
    stages.add(ReceiverAddress.address, "device_receiver_address", {})
    return stages


@torch.no_grad()
def trace(out, fixture, arms):
    report = {"revision": C.git_head(), "fixture": fixture, "cases": {}}
    cases = [fixture] if fixture != "all" else ["sphere_bounce", "prism_fix", "lens_fix"]
    stages = staged_annotations()
    for label in cases:
        example = select_batch(locked(label), 16384)
        references = [snapshot(example.run(), False) for _ in range(2)]
        results = {}
        for arm in arms:
            binding = Binding(example.scene, arm)
            action = lambda: example.run(function=binding)
            for _ in range(2):
                action()
            for kind, annotations in (("plain", None), ("annotated", stages)):
                result, sample = clock(action, f"{label}_{arm}/16384/{kind}", annotations)
                results[f"{arm}/{kind}"] = {**sample, "parity": parity(references, snapshot(result, False))}
        report["cases"][label] = results
        C.jdump(report, out)
        print(label, arms, flush=True)
    report["complete"] = True
    C.jdump(report, out)


def capture(directory, label, fixture, arms):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory.resolve() / f"trace_{label}"
    program = [sys.executable, "-u", __file__, "trace", str(target.with_suffix(".json")), fixture, *arms]
    args = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=true",
            "--force-overwrite=true", "--output", str(target), *program]
    with (directory / "campaign.jsonl").open("a", encoding="utf-8") as stream:
        step(directory, target.name, args, stream)
        export = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output",
                  str(target.with_suffix(".sqlite")), str(target.with_suffix(".nsys-rep"))]
        step(directory, "export_" + label, export, stream, monitoring=False)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("capture", "trace"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("path", type=Path)
        if mode == "capture":
            cmd.add_argument("label")
        cmd.add_argument("fixture")
        cmd.add_argument("arms", nargs="+")
    args = p.parse_args()
    if args.mode == "trace":
        trace(args.path, args.fixture, args.arms)
        C.flush_profiler()
        os._exit(0)
    capture(args.path, args.label, args.fixture, args.arms)


if __name__ == "__main__":
    main()
