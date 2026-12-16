"""Qualify and time each accepted prefix on the original WL126D E2P paths."""

import argparse
import copy
import gc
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


def paired_lifecycle(arms, count):
    """Rotate execution order and collect deferred Python/Dr.Jit owners outside intervals."""
    rows = {name: [] for name in arms}
    labels = list(arms)
    for step in range(count + 1):
        for name in labels[step % len(labels):] + labels[:step % len(labels)]:
            gc.collect()
            H.sync()
            start = time.perf_counter()
            arms[name](step)
            H.sync()
            rows[name].append((time.perf_counter() - start) * 1000)
    return {
        name: {"first_ms": times[0], "samples_ms": times[1:], "stats": C.stats(times[1:])}
        for name, times in rows.items()
    }


def lifecycle_controls(st, base, edited, native_base, native_edit, operators, args):
    report = {}
    history = C.REPO / "results" / "dft126d" / "stageD"
    for view in PROTOCOL["functional"]["views"]:
        spec = st["specs"][view]
        old, new, resident = (st["E"], st["E"], native_base) if spec["geometry"] == "E2_T0" else (base, edited, native_edit)
        cfg = H.RD.view_light(spec, old["g"], None)
        xi, old_atoms = old["ch"].inputs("light", {"lights": cfg})
        xj, new_atoms = new["ch"].inputs("light", {"lights": cfg})
        n = PROTOCOL["qualification"]["plain_replays"] + 1
        controls, expected, actual = {}, {}, {}
        for arm in ARMS:
            reps = [run_chain(old, arm, xi) for _ in range(n)]
            candidate = run_chain(new, arm, xj, operators)
            expected[arm], actual[arm] = reps[0]["receiver"], candidate["receiver"]
            controls[arm] = {key: compare([r[key] for r in reps], value) for key, value in candidate.items()}
        native_original = H.RD.NativeE2(old["co"].ctx, 1, cfg, old["co"].patches, old["co"].recv)
        native_new = resident.evaluate(cfg)
        old_reps = prepare_readout(old, cfg, expected, native_original)
        new_reps = prepare_readout(new, cfg, actual, native_new)
        samples = spec["spp"] if args.full_spp else spec["b"]
        seed = spec["draws"][0]
        plain = [native_readout(old, spec, cfg, expected, old_reps, samples, seed) for _ in range(n)]
        image = native_readout(new, spec, cfg, actual, new_reps, samples, seed)
        np.savez_compressed(args.out / f"{view}_b.npz", **{f"baseline/{k}": v for k, v in plain[0].items()},
                            **{f"candidate/{k}": v for k, v in image.items()})
        anchors = {}
        if args.full_spp:
            path = history / "images" / f"{view}__n1__0.npz"
            with np.load(path) as saved:
                for arm in ARMS:
                    name = f"hl|{arm}|patch"
                    anchors[arm] = compare([saved[f"hl|{arm}/{H.SEED}|patch"]], image[name])
        report[view] = {
            "chain": controls,
            "atoms": [compare([a], b, exact=True) for a, b in zip(old_atoms, new_atoms)],
            "native": {k: compare([getattr(native_original, k)], getattr(native_new, k))
                       for k in ("s", "table_all", "rest", "tail", "coh")},
            "render": {k: compare([r[k] for r in plain], v) for k, v in image.items()},
            "historical_cohort_component": anchors,
            "spp": samples,
        }
    return report


def stage_b(args, report):
    from inference import ResidentNative, build_edit

    st = H.common_state(False)
    e0 = st["E"]
    rec, edit_rec = {}, {}
    edit = H.build_timed(st["c0p"], st["c0_root"], rec, geometry="E2_T1", base=e0)
    new = build_edit(e0, st["c0p"], edit_rec)
    report["geometry_stages_ms"] = {"historical": rec, "inference": edit_rec}
    report["coupling"] = {kind: H.RD.same_coupling(new[key], edit[key])
                          for kind, key in (("dense", "cd"), ("native", "cn"))}
    report["retained_models"] = {
        str(k): {"shared_object": new["ch"].snd[k] is original,
                 "same_parameters": H.L.digest(new["ch"].snd[k]) == H.L.digest(original),
                 "geometry_features": torch.equal(new["ch"].snd[k].Fs, edit["ch"].snd[k].Fs)}
        for k, original in e0["ch"].snd.items()
    }
    report["historical_training_artifacts"] = {
        "t0_geometry_digest": e0["co"].geometry_digest(),
        "t1_geometry_digest": edit["co"].geometry_digest(),
        "both_halves_present": len(edit["co"].halves) == 2 and all(callable(h["targets"]) for h in edit["co"].halves),
        "flattened_parts": [v.n for v in edit["co"].parts],
    }
    original_spec = st["spec"]
    fixture = st["cfg"]
    held = H.RD.view_light(st["specs"]["E2_T0_L119"], e0["g"], None)
    lights = [fixture, held]
    start = time.perf_counter()
    model = H.RD.load_glossy(1)
    H.sync()
    report["native_checkpoint_load_ms"] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    res0 = ResidentNative(e0["co"].ctx, model, e0["co"].patches, e0["co"].recv)
    H.sync()
    report["resident_native_prepare_ms"] = (time.perf_counter() - start) * 1000
    res1 = ResidentNative(new["co"].ctx, model, new["co"].patches, new["co"].recv)
    a, b = Operators(), Operators()
    n = PROTOCOL["timing"]["dynamic_reps"]

    def src(step, ops=None, resident=None):
        cfg = lights[step % 2]
        native = resident.evaluate(cfg) if resident is not None else None
        return render_tick(e0, original_spec, cfg, 300 + step, ops, native)

    def previous_geometry(step, ops=None):
        state = H.build_timed(st["c0p"], st["c0_root"], {}, geometry="E2_T1", base=e0)
        return render_tick(state, original_spec, fixture, 900 + step, ops)

    def candidate_geometry(step):
        state = build_edit(e0, st["c0p"])
        resident = ResidentNative(state["co"].ctx, model, state["co"].patches, state["co"].recv)
        return render_tick(state, original_spec, fixture, 900 + step, b, resident.evaluate(fixture))

    report["lifecycle_timing"] = {
        "source": paired_lifecycle({"baseline": src, "a": lambda step: src(step, a),
                                    "b": lambda step: src(step, b, res0)}, n),
        "geometry": paired_lifecycle({"baseline": previous_geometry, "a": lambda step: previous_geometry(step, a),
                                      "b": candidate_geometry}, n),
    }
    report["memory"] = C.mem()
    C.jdump(report, args.out / "stage_b.json")
    report["views"] = lifecycle_controls(st, edit, new, res0, res1, b, args)
    report["qualified"] = (
        all(all(row.values()) for row in report["coupling"].values())
        and all(row["same_parameters"] and row["geometry_features"] for row in report["retained_models"].values())
        and all(metric["pass"] for view in report["views"].values()
                for group in (*view["chain"].values(), view["native"], view["render"]) for metric in group.values())
        and all(metric["pass"] for view in report["views"].values() for metric in view["atoms"])
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("a", "b"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--full-spp", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    report = {"env": C.env_record(), "protocol_sha256": C.sha_file(PROTOCOL_PATH), "revision": C.git_head()}
    if args.stage == "a":
        stage_a(args, report)
        report["qualified"] = all(report["cache_controls"].values()) and all(
            metric["pass"] for view in report["views"].values()
            for group in (*view["chain"].values(), view["render"]) for metric in group.values() if isinstance(metric, dict)
        )
    else:
        stage_b(args, report)
    C.jdump(report, args.out / f"stage_{args.stage}.json")
    print(f"Stage {args.stage.upper()} fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
