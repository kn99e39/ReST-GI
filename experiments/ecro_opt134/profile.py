"""Separate detailed CUDA/order and batch-scaling study of the frozen candidates."""

import argparse
import inspect
import os
import sys
from pathlib import Path

import torch

import active
from baseline import C, O, first_batch, measure, scene_state
from batch import direct
from evaluate import BASE, LABELS, Operators
from functional_sphere import FunctionalSphere
from sphere import CompiledSphere


def marked(scene, response, batch, implementation, loop, start_text, **kwargs):
    lines, first = inspect.getsourcelines(loop)
    start = next(first + i for i, text in enumerate(lines) if start_text in text)
    events = []

    def line(frame, event, arg):
        if event == "line" and frame.f_lineno == start:
            marker = torch.cuda.Event(enable_timing=True)
            marker.record()
            events.append(marker)
        return line

    def tracer(frame, event, arg):
        return line if frame.f_code is loop.__code__ else None

    O.sync()
    try:
        sys.settrace(tracer)
        result = direct(scene, response, batch, implementation, **kwargs)
    finally:
        sys.settrace(None)
    tail = torch.cuda.Event(enable_timing=True)
    tail.record()
    O.sync()
    return [a.elapsed_time(b) for a, b in zip(events, events[1:] + [tail])], result[0].report()


@torch.no_grad()
def run(out):
    pr, scene, nets, _ = scene_state("B_SPH")
    net = nets[O.SEED]
    response = O.RS.LearnK(scene.pl.dom, net)
    batch = first_batch(pr, scene)
    ops = Operators()
    report = {"revision": C.git_head(), "env": C.env_record(), "cases": {}}
    phases = {
        "O0": (BASE, "t, f2 = dom.leave"),
        "OA": (active.compose, "live = tau.max"),
        "OB": (active.compose, "live = tau.max"),
        "OC": (CompiledSphere.__call__, "stats.append((len(tau), len(tau)))"),
        "OD": (FunctionalSphere.__call__, "coefficients = lookup"),
        "OCB": (CompiledSphere.__call__, "stats.append((len(tau), len(tau)))"),
    }
    for name in LABELS:
        function = ops.resolve(name, scene.pl.dom, net)
        kwargs = {"stats": []} if name != "O0" else {}
        elapsed, ledger = marked(scene, response, batch, function, *phases[name], **kwargs)
        row = {"order_ms": elapsed, "order_counts": kwargs.get("stats"), "energy": ledger, "batch_scaling": {}}
        for size in (2048, 16384, len(batch[0])):
            sample = tuple(t[:size] for t in batch[:-1]) + (batch[-1],)
            row["batch_scaling"][str(size)] = measure(lambda: direct(scene, response, sample, function), O.sync, 4)
        small = tuple(t[:16384] for t in batch[:-1]) + (batch[-1],)
        row["profile_16384"] = C.torch_prof(lambda: direct(scene, response, small, function), O.sync)
        report["cases"][name] = row
        C.jdump(report, out)
        print(f"Detailed probe {name}, {len(elapsed)} order events", flush=True)
    report["complete"] = True
    C.jdump(report, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
