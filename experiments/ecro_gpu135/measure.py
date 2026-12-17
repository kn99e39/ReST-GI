"""Paired WL135 evidence using the original independent camera estimators."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_cam134c"))
from measure_camera import CA, C, W, Resident, SEED, arrays, clock, match, route, tally

P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


@contextmanager
def execution(arm):
    if arm != "BD":
        from tape import execution as tape_execution

        control = tape_execution(arm)
    else:
        control = nullcontext([])
    with route("BD"), control as statistics:
        yield statistics


def execute(resident, arm, view, cfg, full, tape_records=None):
    from measure_camera import WA

    ctx, irr, _ = resident.context[view]
    rough = resident.scene.pl.dom.alpha != 0
    with execution(arm) as statistics:
        value = (WA.frame if full else WA.camera)(resident.scene, ctx, view, cfg, SEED if full else SEED + 2,
                                                  resident.model, irr, not rough)
    if tape_records is not None:
        tape_records.extend(statistics)
    return value


def partition(resident, view, cfg):
    from measure_camera import O

    ctx, irr, _ = resident.context[view]
    size = cfg["res"]
    stages = {
        "native_split": lambda: W.render_n_split(ctx, cfg["spp_n"], SEED, chunk=O.R.chunk_for(size, O.R.N_CHUNK)),
        "room_first_optical": lambda: CA.opt_readout_ml(resident.scene.pl, view, size, {O.ARM_MAP: irr},
                                                       cfg["opt_spp1"], cfg["opt_spp2"], SEED + 1),
    }
    with route("BD"):
        records = {}
        for key, fn in stages.items():
            fn()
            records[key] = [clock(fn)[1] for _ in range(3)]
        return records


def workload(resident, arm, view, cfg):
    with tally() as orders:
        result = execute(resident, arm, view, cfg, False)
    pixels = cfg["res"] ** 2
    first = cfg["opt_spp1"]
    actual_second = first * max(1, cfg["opt_spp2"] // first)
    return {
        "primary_camera_rays": pixels * cfg["spp_cam"], "native_primary_rays": pixels * cfg["spp_n"],
        "opt1_primary_rays": pixels * first, "opt2_primary_rays": pixels * actual_second,
        "opt2_second_queries": pixels * actual_second, "native_max_depth": W.MAXD,
        "exit_groups": orders, "exits": result["diag"]["exits"], "reuse": result["reuse"],
        "truncated": result["truncated"],
    }


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    fixture, view, arm = "B_SPH", "V0", "BD"
    resident, setup = clock(lambda: Resident(fixture, [view]))
    base = resident.context[view][2]
    report = {"revision": C.git_head(), "identity": resident.identity, "resident_bind": setup, "budgets": {},
              "environment": C.env_record({"mitsuba": W.mi.__version__, "drjit": W.dr.__version__})}
    _, report["first_historical_frame"] = clock(lambda: execute(resident, arm, view, base, True))
    for name, overrides in P["baseline_budgets"].items():
        cfg = {**base, **overrides}
        row = {"settings": cfg, "stage": partition(resident, view, cfg), "workload": workload(resident, arm, view, cfg)}
        for regime in ("camera", "complete"):
            full = regime == "complete"
            value = execute(resident, arm, view, cfg, full)
            row[regime] = [clock(lambda: execute(resident, arm, view, cfg, full))[1] for _ in range(P["repeats"])]
            if full:
                np.savez_compressed(out / f"{name}.npz", **arrays(value))
        report["budgets"][name] = row
        C.jdump(report, out / "measurements.json")
        print(name, row["workload"]["exits"], [round(t["wall_ms"], 1) for t in row["complete"]], flush=True)
    report["complete"] = True
    C.jdump(report, out / "measurements.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with torch.no_grad():
        run(args.out)
    C.flush_profiler()
    os._exit(0)
