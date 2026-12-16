"""Qualify and time each accepted prefix on the original WL126D E2P paths."""

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from qualify import C, PROTOCOL, PROTOCOL_PATH, array, compare, measure
import h2_133 as H
from functional import Operators, contract_receiver, contract_sender

ARMS = PROTOCOL["functional"]["arms"]


def run_chain(state, name, x, operators=None):
    snd, cp, rcv, fin, fout = H.arm_parts(state, name)
    if operators is None:
        b = snd(x[fin])
    else:
        slot = (H.RD.D_ARMS[name][0], H.SEED)
        b = contract_sender(operators.sender(slot, snd), x[fin])
    y = cp.couple(b, fout)
    e = cp.project(y, fout)
    albedo = state["co"].albedo
    output = rcv(e, albedo) if operators is None else contract_receiver(operators.receiver(fout, rcv), e, albedo)
    return dict(sender=b, action=y, incident=e, receiver=output)


def native_readout(state, spec, cfg, tables, reps, count, seed):
    camera = dict(H.pt86.S.FX["camera"], res=spec["res"])
    image = H.readout(state, cfg, camera, spec, reps, count, seed)
    for arm in tables:
        learned = image[f"hl|{arm}|patch"]
        high = image["hl|REST"] + learned + image["hl|TAIL"]
        image[f"HIGH/{arm}"] = high
        image[f"RAW/{arm}"] = (image["e1"] + image["e2"]) + high
    return image


def prepare_readout(state, cfg, tables, native=None):
    if native is None:
        _, reps, _ = H.native_and_reps(state, cfg, tables)
        return {k: v for k, v in reps.items() if k != "D0_direct"}
    reps, size = H.RD.native_reps(native, "er", state["co"].recv)
    for key, table in tables.items():
        rows, _ = H.RD.rows_from_T(table[0])
        reps[f"{key}|patch"] = H.RD.pc_rep(size, state["co"].recv, H.RD.expand_rows(rows))
    return {k: v for k, v in reps.items() if k != "D0_direct"}


def check_view(state, spec, cfg, operators, out, full_spp):
    x, atoms = state["ch"].inputs("light", {"lights": cfg})
    n = PROTOCOL["qualification"]["plain_replays"]
    rows, base, candidate = {}, {}, {}
    for name in ARMS:
        raw = [run_chain(state, name, x) for _ in range(n + 1)]
        opt = run_chain(state, name, x, operators)
        base[name], candidate[name] = raw[0]["receiver"], opt["receiver"]
        rows[name] = {
            key: compare([r[key] for r in raw], value, exact=key == "sender")
            for key, value in opt.items()
        }
        rows[name]["sender_rgb_sum"] = array(opt["sender"].double().sum((0, 1, 2))).tolist()
        rows[name]["receiver_rgb_sum"] = array(opt["receiver"].double().reshape(-1, 3).sum(0)).tolist()
    reference = prepare_readout(state, cfg, base)
    optimized = prepare_readout(state, cfg, candidate)
    seed, samples = spec["draws"][0], spec["spp"] if full_spp else spec["b"]
    plain = [native_readout(state, spec, cfg, base, reference, samples, seed) for _ in range(n + 1)]
    actual = native_readout(state, spec, cfg, candidate, optimized, samples, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"baseline/{k}": v for k, v in plain[0].items()}, **{f"candidate/{k}": v for k, v in actual.items()})
    return {
        "chain": rows, "render": {key: compare([r[key] for r in plain], value) for key, value in actual.items()},
        "readout_spp": samples, "seed": seed, "atoms": len(atoms[0]),
    }


def cache_controls(state):
    sender, _, receiver, _, _ = H.arm_parts(state, ARMS[0])
    slot = ("FF", H.SEED)
    cache = Operators()
    original = cache.sender(slot, sender)
    warm = cache.sender(slot, sender)
    isolated = Operators().sender(slot, sender)
    replacement = state["ch"].snd[("FF", 1268102)]
    replaced = cache.sender(slot, replacement)
    receiver_copy = copy.deepcopy(receiver)
    before = cache.receiver(True, receiver_copy)
    receiver_copy.mass.mul_(0.75)
    after = cache.receiver(True, receiver_copy)
    spatial_copy = copy.copy(sender)
    spatial_copy._buffers = dict(sender._buffers, Fs=sender.Fs.clone())
    before_spatial = cache.sender(slot, spatial_copy)
    spatial_copy.Fs[..., 0].add_(0.125)
    after_spatial = cache.sender(slot, spatial_copy)
    replacement_values = replacement.kernels()
    device_copy = copy.deepcopy(receiver).to(device="cpu", dtype=torch.float64)
    cpu = cache.receiver(True, device_copy)
    return {
        "hit_identity": original is warm,
        "independent_storage": isolated[1].data_ptr() != original[1].data_ptr(),
        "miss_equivalence": all(torch.equal(a, b) for a, b in zip(original, isolated)),
        "checkpoint_replacement": all(torch.equal(a, b) for a, b in zip(replaced, replacement_values))
        and not torch.equal(replaced[1], original[1]),
        "mass_invalidation": torch.equal(after, receiver_copy.weights()) and not torch.equal(before, after),
        "spatial_invalidation": torch.equal(after_spatial[0], spatial_copy.kernels()[0])
        and not torch.equal(before_spatial[0], after_spatial[0]),
        "autocast_refused": autocast_check(cache, receiver),
        "device_precision_change": cpu.device.type == "cpu" and cpu.dtype == torch.float64
        and torch.equal(cpu, device_copy.weights()),
    }


def autocast_check(cache, receiver):
    with torch.autocast("cuda"):
        try:
            cache.receiver(True, receiver)
        except ValueError:
            return True
    return False


def chain_timing(state, x, operators):
    timings = {}
    for name in ARMS:
        before = measure(lambda: H.chain_once(state, name, x), H.sync)
        after = measure(lambda: run_chain(state, name, x, operators)["receiver"], H.sync)
        timings[name] = {"baseline": before, "candidate": after}
    return timings


def timed_lifecycle(work, count):
    rows = []
    for step in range(count + 1):
        H.sync()
        start = time.perf_counter()
        work(step)
        H.sync()
        rows.append((time.perf_counter() - start) * 1000)
    return {"first_ms": rows[0], "samples_ms": rows[1:], "stats": C.stats(rows[1:])}


def render_tick(state, spec, cfg, seed, operators, native=None):
    x, _ = state["ch"].inputs("light", {"lights": cfg})
    arm = ARMS[0]
    table = H.chain_once(state, arm, x) if operators is None else run_chain(state, arm, x, operators)["receiver"]
    tables = {arm: table}
    reps = prepare_readout(state, cfg, tables, native)
    return native_readout(state, spec, cfg, tables, reps, spec["b"], seed)


def stage_a_lifecycle(st, operators):
    e0, spec = st["E"], st["spec"]
    lights = [st["cfg"], H.RD.view_light(st["specs"]["E2_T0_L119"], e0["g"], None)]

    def source(step, cache):
        return render_tick(e0, spec, lights[step % 2], 300 + step, cache)

    def geometry(step, cache):
        state = H.build_timed(st["c0p"], st["c0_root"], {}, geometry="E2_T1", base=e0)
        return render_tick(state, spec, lights[0], 900 + step, cache)

    n = PROTOCOL["timing"]["dynamic_reps"]
    return {
        "source": {
            "baseline": timed_lifecycle(lambda step: source(step, None), n),
            "candidate": timed_lifecycle(lambda step: source(step, operators), n),
        },
        "geometry": {
            "baseline": timed_lifecycle(lambda step: geometry(step, None), n // 2),
            "candidate": timed_lifecycle(lambda step: geometry(step, operators), n // 2),
        },
    }


def stage_a(args, report):
    st = H.common_state(False)
    e0 = st["E"]
    report["build_t0_ms"] = st["build"]
    report["checkpoints"] = {
        str(p.relative_to(C.REPO)): C.sha_file(p)
        for p in sorted({*H.RD.checkpoint_paths(H.RD.C1_ROOT, "E2P").values(),
                         *H.RD.C1_ROOT.glob("checkpoints/receiver_E2_T0_stress_*.pt")})
    }
    report["authenticated_parameters"] = {
        "senders": {str(k): v for k, v in e0["ch"].snd_digest.items()},
        "receivers": {str(k): v for k, v in e0["ch"].rcv_digest.items()},
    }
    report["cache_controls"] = cache_controls(e0)
    operators = Operators()
    snd, _, rcv, _, _ = H.arm_parts(e0, ARMS[0])
    slot = ("FF", H.SEED)
    H.sync()
    torch.cuda.reset_peak_memory_stats()
    initial = C.mem()
    operators.sender(slot, snd)
    operators.receiver(True, rcv)
    H.sync()
    report["memory"] = {"before": initial, "with_cache": C.mem(), "inventory": operators.inventory()}
    report["timing"] = chain_timing(e0, st["x"], operators)
    report["cache_lookup"] = measure(lambda: (operators.sender(slot, snd), operators.receiver(True, rcv)), H.sync)
    report["cache_refresh"] = measure(lambda: (fresh := Operators(), fresh.sender(slot, snd), fresh.receiver(True, rcv)), H.sync)
    report["inventory"] = operators.inventory()
    report["lifecycle_timing"] = stage_a_lifecycle(st, operators)
    C.jdump(report, args.out / "stage_a.json")
    edit_ms = {}
    e1 = H.build_timed(st["c0p"], st["c0_root"], edit_ms, geometry="E2_T1", base=e0)
    report["build_t1_ms"] = edit_ms
    report["spatial_features_t0_t1_bitwise"] = torch.equal(
        H.arm_parts(e0, ARMS[0])[0].Fs, H.arm_parts(e1, ARMS[0])[0].Fs
    )
    report["views"] = {}
    for view in PROTOCOL["functional"]["views"]:
        spec = st["specs"][view]
        E = e0 if spec["geometry"] == "E2_T0" else e1
        cfg = H.RD.view_light(spec, E["g"], None)
        report["views"][view] = check_view(E, spec, cfg, operators, args.out / f"{view}_a.npz", args.full_spp)
        C.jdump(report, args.out / "stage_a.json")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("a",))
    parser.add_argument("out", type=Path)
    parser.add_argument("--full-spp", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    report = {"env": C.env_record(), "protocol_sha256": C.sha_file(PROTOCOL_PATH), "revision": C.git_head()}
    stage_a(args, report)
    report["qualified"] = all(report["cache_controls"].values()) and all(
        metric["pass"] for view in report["views"].values()
        for group in (*view["chain"].values(), view["render"]) for metric in group.values() if isinstance(metric, dict)
    )
    C.jdump(report, args.out / "stage_a.json")
    print(f"Stage A fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
