"""Compare the retained functional runtime with the original E2 lifecycle."""

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from qualify import C, PROTOCOL, PROTOCOL_PATH, compare, measure
import run_functional as F
from functional import Operators, contract_receiver
from inference import ResidentNative, build_edit
from run_selective import evaluate
from selective import DemandPlan

H = F.H


def run(out):
    ref = H.common_state(False)
    state = ref["E"]
    spec = ref["spec"]
    lights = (ref["cfg"], H.RD.view_light(ref["specs"]["E2_T0_L119"], state["g"], None))
    model = H.RD.load_glossy(1)
    operators = Operators()
    arm = F.ARMS[0]

    def prepared(geometry):
        co = geometry["co"]
        plans = {name: DemandPlan(H.arm_parts(geometry, name)[1], H.NB) for name in F.ARMS}
        return ResidentNative(co.ctx, model, co.patches, co.recv), plans

    H.sync()
    cold = time.perf_counter()
    resident, plans = prepared(state)
    H.sync()
    setup_ms = (time.perf_counter() - cold) * 1000

    def render(geometry, runtime, cfg, seed):
        native, addresses = runtime
        x, _ = geometry["ch"].inputs("light", {"lights": cfg})
        tables = {arm: evaluate(geometry, arm, x, operators, addresses[arm])["receiver"]}
        reps = F.prepare_readout(geometry, cfg, tables, native.evaluate(cfg))
        return F.native_readout(geometry, spec, cfg, tables, reps, spec["b"], seed)

    def source_original(step):
        return F.render_tick(state, spec, lights[step % 2], 300 + step, None)

    def source_final(step):
        return render(state, (resident, plans), lights[step % 2], 300 + step)

    def geom_original(step):
        original = H.build_timed(ref["c0p"], ref["c0_root"], {}, geometry="E2_T1", base=state)
        return F.render_tick(original, spec, lights[0], 900 + step, None)

    def geom_final(step):
        current = build_edit(state, ref["c0p"])
        return render(current, prepared(current), lights[0], 900 + step)

    n = PROTOCOL["timing"]["dynamic_reps"]
    report = {"env": C.env_record(), "revision": C.git_head(), "protocol_sha256": C.sha_file(PROTOCOL_PATH),
              "resident_t0_setup_ms": setup_ms, "events": {}, "profile": {}}
    for name, original, final in (("source", source_original, source_final), ("geometry", geom_original, geom_final)):
        row = F.paired_lifecycle({"original": original, "a_b_c": final}, n)
        plain = [original(0) for _ in range(3)]
        image = final(0)
        row["fidelity"] = {k: compare([r[k] for r in plain], v) for k, v in image.items()}
        report["events"][name] = row
        C.jdump(report, out)
    for name in F.ARMS:
        sender, coupling, receiver, fin, fout = H.arm_parts(state, name)
        plan = plans[name]
        kernels = operators.sender((H.RD.D_ARMS[name][0], H.SEED), sender)
        x = ref["x"]
        grid = plan.evaluate_grid(kernels, x[fin])
        b = plan.gather(grid)
        y = plan.couple(b)
        e = coupling.project(y, fout)
        weights = operators.receiver(fout, receiver)
        report["profile"][name] = {
            "chain": measure(lambda: evaluate(state, name, x, operators, plan), H.sync),
            "restricted_grid": measure(lambda: plan.evaluate_grid(kernels, x[fin]), H.sync),
            "gather": measure(lambda: plan.gather(grid), H.sync),
            "couple": measure(lambda: plan.couple(b), H.sync),
            "projection": measure(lambda: coupling.project(y, fout), H.sync),
            "receiver": measure(lambda: contract_receiver(weights, e, state["co"].albedo), H.sync),
            "kernel_profile": C.torch_prof(lambda: evaluate(state, name, x, operators, plan), H.sync),
        }
    report["memory"] = C.mem()
    report["qualified"] = all(metric["pass"] for row in report["events"].values() for metric in row["fidelity"].values())
    return report


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    out = p.parse_args().output.resolve()
    report = run(out)
    C.jdump(report, out)
    print(f"Cumulative functional fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
