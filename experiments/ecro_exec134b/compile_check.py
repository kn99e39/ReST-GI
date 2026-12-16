"""Focused parity and measured implementation footprint before held compilation selection."""

import argparse
import os
from pathlib import Path

import torch

from audit import records
from bench import locked, measure_binding, warm_trials
from contracts import compare_rough
from diagnose import Captured
from runtime import C, Binding, digest, parity, select_batch, snapshot


def artifact(value):
    led, sink, _, rng = value
    args = [t for record, kwargs in sink.rows for t in (*record[2:], kwargs["face"]) if torch.is_tensor(t)]
    return {"exit_stream": digest(args), "branch_order": [list(record[:2]) for record, _ in sink.rows],
            "ledger": led.report(), "rng": digest([rng.get_state()])}


def run(out):
    report = {"revision": C.git_head(), "cases": {}}
    for fixture in ("sphere_bounce", "sphere_fix", "prism_fix", "lens_fix"):
        example = select_batch(locked(fixture), 16384)
        base = Binding(example.scene, "ABC")
        fused, setup = measure_binding(example.scene, "ABCD")
        original, inputs = records(example)
        with fused.current_normal():
            candidate = example.run(Captured)
        exact = artifact(original) == artifact(candidate)
        normal = example.scene.pl.dom.normal
        comparisons = [(normal(p, f), fused.fused_normal(p, f)) for p, f, _, _, _ in inputs]
        n_rows = sum(len(a) for a, _ in comparisons)
        d_rows = sum(int((a != b).any(1).sum()) for a, b in comparisons)
        in_p, in_face = example.atoms[:2]
        n_rows += len(in_p)
        d_rows += int((normal(in_p, in_face) != fused.fused_normal(in_p, in_face)).any(1).sum())
        actions = {"ABC": lambda: example.run(function=base), "ABCD": lambda: example.run(function=fused)}
        timing = warm_trials(actions)
        references = [snapshot(example.run(), False) for _ in range(2)]
        report["cases"][fixture] = {"ordered_stream_exact": exact, "normal_rows": n_rows, "normal_differences": d_rows,
                                   "binding": setup, "resident": fused.resident(), "times": timing,
                                   "parity": {name: parity(references, snapshot(fn(), False)) for name, fn in actions.items()}}
        C.jdump(report, out)
        print(fixture, exact, d_rows, flush=True)
    report["rough"] = compare_rough("ABCD")
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with torch.no_grad():
        run(args.output)
    C.flush_profiler()
    os._exit(0)
