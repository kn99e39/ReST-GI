"""Stage C qualification of exact demand-limited E2 coupling."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from qualify import C, PROTOCOL, PROTOCOL_PATH, compare, measure
import run_functional as F
from functional import Operators, contract_receiver
from inference import ResidentNative, build_edit
from selective import DemandPlan

H = F.H


def evaluate(state, arm, x, operators, plan):
    sender, cp, receiver, fin, fout = H.arm_parts(state, arm)
    slot = (H.RD.D_ARMS[arm][0], H.SEED)
    kernels = operators.sender(slot, sender)
    grid = plan.evaluate_grid(kernels, x[fin])
    coeff = plan.gather(grid)
    action = plan.couple(coeff)
    incident = cp.project(action, fout)
    table = contract_receiver(operators.receiver(fout, receiver), incident, state["co"].albedo)
    return dict(demanded=coeff, action=action, incident=incident, receiver=table)


def stage(out, report):
    st = H.common_state(False)
    e0 = st["E"]
    e1 = build_edit(e0, st["c0p"])
    op = Operators()
    settings = PROTOCOL["functional"]
    plans = {(state["co"].tag, arm): DemandPlan(H.arm_parts(state, arm)[1], H.NB)
             for state in (e0, e1) for arm in F.ARMS}
    report["views"], report["arm_timing"] = {}, {}
    report["support_changes"] = {
        arm: not torch.equal(plans["E2_T0", arm].source, plans["E2_T1", arm].source) for arm in F.ARMS
    }
    for arm in F.ARMS:
        plan = plans["E2_T0", arm]
        sender, cp, _, fin, _ = H.arm_parts(e0, arm)
        kernels = op.sender((H.RD.D_ARMS[arm][0], H.SEED), sender)
        grid = plan.evaluate_grid(kernels, st["x"][fin])
        report["arm_timing"][arm] = {
            "accounting": plan.accounting(kernels),
            "plan_build": measure(lambda: DemandPlan(cp, H.NB), H.sync),
            "grid": measure(lambda: plan.evaluate_grid(kernels, st["x"][fin]), H.sync),
            "gather": measure(lambda: plan.gather(grid), H.sync),
            "candidate": measure(lambda: evaluate(e0, arm, st["x"], op, plan), H.sync),
            "previous": measure(lambda: F.run_chain(e0, arm, st["x"], op), H.sync),
        }
        torch.cuda.reset_peak_memory_stats()
        report["arm_timing"][arm]["resident"] = C.mem()
        evaluate(e0, arm, st["x"], op, plan)
        H.sync()
        report["arm_timing"][arm]["peak"] = C.mem()
    C.jdump(report, out / "stage_c.json")
    model = H.RD.load_glossy(1)
    res = {state["co"].tag: ResidentNative(state["co"].ctx, model, state["co"].patches, state["co"].recv)
           for state in (e0, e1)}
    for view in settings["views"]:
        spec = st["specs"][view]
        state = e0 if spec["geometry"] == "E2_T0" else e1
        cfg = H.RD.view_light(spec, state["g"], None)
        x, _ = state["ch"].inputs("light", {"lights": cfg})
        n = PROTOCOL["qualification"]["plain_replays"] + 1
        base, changed, stats = {}, {}, {}
        for arm in F.ARMS:
            plan = plans[state["co"].tag, arm]
            previous = [F.run_chain(state, arm, x, op) for _ in range(n)]
            for row in previous:
                row["demanded"] = H.L.to_local441(row["sender"], len(state["co"].patches)).reshape(1, -1, 3)[:, plan.source]
            actual = evaluate(state, arm, x, op, plan)
            stats[arm] = {name: compare([r[name] for r in previous], val) for name, val in actual.items()}
            base[arm], changed[arm] = previous[0]["receiver"], actual["receiver"]
        nat = res[state["co"].tag].evaluate(cfg)
        before, after = (F.prepare_readout(state, cfg, tables, nat) for tables in (base, changed))
        seed = spec["draws"][0]
        images = [F.native_readout(state, spec, cfg, base, before, spec["spp"], seed) for _ in range(n)]
        image = F.native_readout(state, spec, cfg, changed, after, spec["spp"], seed)
        report["views"][view] = {"chain": stats, "render": {k: compare([r[k] for r in images], v) for k, v in image.items()}}
        np.savez_compressed(out / f"{view}_c.npz", **{f"baseline/{k}": v for k, v in images[0].items()},
                            **{f"candidate/{k}": v for k, v in image.items()})
        C.jdump(report, out / "stage_c.json")
    report["qualified"] = all(
        metric["pass"] for view in report["views"].values()
        for group in (*view["chain"].values(), view["render"]) for metric in group.values()
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"env": C.env_record(), "protocol_sha256": C.sha_file(PROTOCOL_PATH), "revision": C.git_head()}
    stage(out, report)
    C.jdump(report, out / "stage_c.json")
    print(f"Stage C fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
