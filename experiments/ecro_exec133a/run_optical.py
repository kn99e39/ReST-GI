"""WL133A optical qualification on the original WL130A and WL130B readouts."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from qualify import C, PROTOCOL, PROTOCOL_PATH, compare, measure
import opt133 as O
from optical import SmoothResponse


def camera(scene, ctx, view, settings, seed, response, irradiance, reuse):
    model = SmoothResponse(response) if reuse else response
    result = O.camera_side(scene, ctx, view, settings["res"], settings["spp_cam"], seed,
                           model, O.ARM_CAM, irradiance)
    result["reuse"] = model.accounting() if reuse else None
    return result


def frame(scene, ctx, view, settings, seed, response, irradiance, reuse):
    size = settings["res"]
    native, _ = O.W.render_n_split(ctx, settings["spp_n"], seed, chunk=O.R.chunk_for(size, O.R.N_CHUNK))
    room, _, _ = O.CA.opt_readout_ml(scene.pl, view, size, {O.ARM_MAP: irradiance},
                                    settings["opt_spp1"], settings["opt_spp2"], seed + 1)
    excursion = camera(scene, ctx, view, settings, seed + 2, response, irradiance, reuse)
    streams = excursion["cam"][O.ARM_CAM]
    fix, bounce = (room[O.ARM_MAP][key] for key in ("fix", "bounce"))
    high = (fix.sum(2) + bounce.sum(2)) + streams.sum(2)
    return {
        "camera_tagged": streams, "coverage": excursion["cover"],
        "distance": excursion["t0_len"], "room_fraction": excursion["t0_room_frac"],
        "truncated": np.asarray(excursion["truncated"][O.ARM_CAM]),
        "native_room": native, "room_fix": fix, "room_bounce": bounce,
        "optical_HIGH": high, "RAW": native[..., 3, :] + (fix.sum(2) + bounce.sum(2)) + excursion["emit"] + streams.sum(2),
        "emit": excursion["emit"],
    }


def footprint(image):
    totals = image.astype(np.float64).sum(2)
    indices = np.indices(totals.shape)
    power = totals.sum()
    return {
        "peak_rgb": image.max((0, 1)).tolist(), "energy_rgb": image.astype(np.float64).sum((0, 1)).tolist(),
        "centroid_xy": [float((coord * totals).sum() / power) for coord in indices[::-1]] if power else None,
    }


def compare_frame(scene, ctx, view, settings, seed, response, irr, out):
    replays = [frame(scene, ctx, view, settings, seed, response, irr, False)
               for _ in range(PROTOCOL["qualification"]["plain_replays"] + 1)]
    optimized = frame(scene, ctx, view, settings, seed, response, irr, True)
    np.savez_compressed(out, **{f"baseline/{k}": v for k, v in replays[0].items()},
                        **{f"candidate/{k}": v for k, v in optimized.items()})
    return {
        "comparisons": {k: compare([r[k] for r in replays], v, fp64=v.dtype == np.float64)
                        for k, v in optimized.items()},
        "baseline_footprint": footprint(replays[0]["optical_HIGH"]),
        "candidate_footprint": footprint(optimized["optical_HIGH"]),
    }


def lens_witness():
    sys.path.insert(0, str(C.EXP / "ecro_hist130b"))
    import stack130b as L

    name = "L132"
    _, cam, scene = L.setup(name)
    view = L.GM.register_camera(name, cam)
    net, _ = L.nets_frozen()
    maps = torch.load(L.CM.OUT / "stack" / f"maps_{name}.pt", weights_only=False)
    arm = O.ARM_MAP
    irradiance = {arm: maps["arms"][arm]["E"][0].double().to(L.DEV)}
    response = L.RS.LearnK(scene.pl.dom, net[O.SEED])
    seed = L.CM.seed_of("readout", name, 0)

    def run(model):
        return L.lens_cam_half(scene, view, L.CM.RES, L.CM.SPP_CAM, seed, {arm: model}, irradiance)[0][arm]

    original = [run(response) for _ in range(3)]
    reused = SmoothResponse(response)
    candidate = run(reused)
    return {
        "name": name, "spp": L.CM.SPP_CAM, "seed": seed,
        "comparison": compare(original, candidate, fp64=True), "counts": reused.accounting(),
        "baseline_footprint": footprint(original[0]), "candidate_footprint": footprint(candidate),
    }


def stage_e1(out, report):
    settings = C.protocol()["workloads"]["W_O"]
    report["settings"] = settings
    report["cases"] = {}
    seed = PROTOCOL["optical"]["camera_seed"]
    for name in PROTOCOL["optical"]["scenes"]:
        pr, scene = O.scene(name)
        nets, hashes = O.nets_for(pr, scene)
        path = C.REPO / "results" / "cam130a" / "scenes" / name / "maps.pt"
        maps = {k: v["maps"] for k, v in torch.load(path, weights_only=False).items()}
        irradiance = O.irr(maps, O.ARM_MAP)
        view = "V0"
        ctx = O.TD.Ctx(scene.cfg(), view, settings["res"])
        response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
        baseline = camera(scene, ctx, view, settings, seed, response, irradiance, False)
        torch.cuda.reset_peak_memory_stats()
        before = C.mem()
        candidate = camera(scene, ctx, view, settings, seed, response, irradiance, True)
        memory = {"before": before, "after": C.mem()}
        counts = candidate["reuse"]
        n = PROTOCOL["timing"]["optical_camera_reps"]
        timings = {
            label: measure(lambda: camera(scene, ctx, view, settings, seed, response, irradiance, reuse), O.sync, n)
            for label, reuse in (("baseline", False), ("e1", True))
        }
        images = compare_frame(scene, ctx, view, settings, seed, response, irradiance, out / f"{name}_e1.npz")
        report["cases"][name] = {"timing": timings, "counts": counts, "checkpoints": hashes,
                                 "maps_sha256": C.sha_file(path), "memory": memory, "frame": images,
                                 "baseline_exits": baseline["diag"]["exits"],
                                 "candidate_exits": candidate["diag"]["exits"]}
        C.jdump(report, out / "stage_e1.json")
        print(name, counts, flush=True)
    report["lens"] = lens_witness()
    report["qualified"] = report["lens"]["comparison"]["pass"] and all(
        case["counts"]["reused_rows"] > 0 and case["baseline_exits"] == case["candidate_exits"]
        and all(m["pass"] for m in case["frame"]["comparisons"].values()) for case in report["cases"].values()
    )


def map_time(fn):
    O.sync()
    start = time.perf_counter()
    result = fn()
    O.sync()
    return result, (time.perf_counter() - start) * 1000


def sphere_witness(out):
    sys.path.insert(0, str(C.EXP / "ecro_hist130b"))
    import stack130b as L
    from source_basis import SourceBasis

    name = "S128"
    _, camera_spec, scene = L.setup(name)
    view = L.GM.register_camera(name, camera_spec)
    pr = O.SA.protocol()
    nets, _ = L.nets_frozen()
    room_seed, map_seed = (L.CM.seed_of(kind, name) for kind in ("room", "maps"))
    basis = SourceBasis(pr, scene, nets[O.SEED], name, sphere_witness=(room_seed, map_seed))
    rgb = O.O.t3(scene.lights[0]["L"])
    raw = (basis.maps[0, "BOUNCE"] * rgb).float().cpu().double()
    values = (raw[:, :L.S.NFAM].sum(1) / L.S.HB_R ** 2).float()
    source = {"m": values[0].double().to(L.DEV), "mR": (raw[0, 0] / L.S.HB_R ** 2).float().double().to(L.DEV)}
    seed = L.CM.seed_of("readout", name, 0)
    image, _, _ = O.CA.opt_readout_ml(scene.pl, view, L.CM.RES, {O.ARM_MAP: source},
                                     L.CM.SPP_CAM, L.CM.SPP_CAM, seed)
    actual = image[O.ARM_MAP]["m"][..., 0, :].astype(np.float32)
    saved = torch.load(L.CM.OUT / "stack" / f"maps_{name}.pt", weights_only=False)
    with np.load(L.CM.OUT / "stack" / f"img_{name}.npz") as archive:
        expected = archive[f"M0_{O.ARM_MAP}"]
    np.savez_compressed(out / "S128_e2.npz", baseline=expected, candidate=actual)
    return {
        "map": compare([saved["arms"][O.ARM_MAP]["E"]], values),
        "render": compare([expected], actual), "camera_seed": seed, "room_seed": room_seed,
        "map_seed": map_seed, "baseline_footprint": footprint(expected), "candidate_footprint": footprint(actual),
    }


def stage_e2(out, report):
    from source_basis import SourceBasis, direct_maps, with_colours

    timings = PROTOCOL["timing"]
    settings = C.protocol()["workloads"]["W_O"]
    report["settings"] = settings
    report["cases"] = {}
    cases = (("E1_COL", "B_SPH", None), ("E3_MIX", "E3_MIX", None), ("E4_TSPH2", "E4_TSPH2", [(37, 0, 19)]))
    for target_name, basis_name, override in cases:
        pr, underlying = O.scene(basis_name)
        _, scene = O.scene(target_name)
        if override is not None:
            scene = with_colours(scene, override)
        nets, hashes = O.nets_for(pr, scene)
        net = nets[O.SEED]
        torch.cuda.reset_peak_memory_stats()
        basis, build_ms = map_time(lambda: SourceBasis(pr, underlying, net, target_name))
        memory = C.mem()
        O.SC.activate(scene)
        view, seed = "V0", PROTOCOL["optical"]["camera_seed"]
        ctx = O.TD.Ctx(scene.cfg(), view, settings["res"])
        response = O.RS.LearnK(scene.pl.dom, net)
        render = lambda maps, reuse: frame(scene, ctx, view, settings, seed, response, O.irr(maps, O.ARM_MAP), reuse)
        samples, originals = [], []
        baseline_complete, candidate_complete = [], []
        repeats = timings["optical_map_reps"] if target_name == "E1_COL" else 1
        for index in range(repeats):
            O.sync()
            start = time.perf_counter()
            (maps, ledger), elapsed = map_time(lambda: direct_maps(pr, scene, nets, target_name))
            old_image, previous_frame_ms = map_time(lambda: render(maps, index != 0))
            baseline_complete.append({"reuse": index != 0, "ms": (time.perf_counter() - start) * 1000})
            originals.append(maps)
            samples.append(elapsed)
        result = basis.apply(scene, net)
        selected = originals[0]
        zero = {}
        for channel in range(3):
            if all(value["L"][channel] == 0 for value in scene.lights):
                zero[str(channel)] = all(torch.count_nonzero(val[..., channel]).item() == 0 for val in result.values())
        report["cases"][target_name] = case = {
            "binding": basis.key, "seed": basis.seed, "checkpoint": hashes,
            "build_ms": build_ms, "build_peak": memory, "resident_bytes": basis.resident_bytes, "basis_build": basis.build,
            "baseline_maps_ms": C.stats(samples), "baseline_samples_ms": samples,
            "recomposition": measure(lambda: basis.apply(scene, net), O.sync),
            "map_parity": {k: compare([p[k] for p in originals], val) for k, val in result.items()},
            "zero_channels": zero,
            "ledger": {},
        }
        for tag, row in ledger.items():
            index, kind = tag.split(":")
            actual = basis.ledger(scene, int(index), kind)
            keys = ("input", "exit_total", "exit_by_order", "absorbed", "masked", "lost", "trapped")
            case["ledger"][tag] = {
                "comparisons": {k: compare([np.asarray(row["ledger"][k])], np.asarray(actual[k])) for k in keys},
                "original_rgb": {k: row["ledger"][k] for k in keys[:-1]},
                "candidate_rgb": {k: actual[k] for k in keys[:-1]},
                "original_orders": row["ledger"]["orders"], "candidate_orders": actual["orders"],
            }
        def recompose_and_render():
            return render(basis.apply(scene, net), True)

        for _ in range(repeats):
            new_image, current_frame_ms = map_time(recompose_and_render)
            candidate_complete.append(current_frame_ms)
        case["frame"] = {k: compare([old_image[k]], val) for k, val in new_image.items()}
        case["complete_update_ms"] = {"original_e1": baseline_complete, "e1_e2": candidate_complete}
        case["frame_ms"] = {"e1_frame_only": previous_frame_ms, "e1_e2_complete": current_frame_ms}
        case["footprints"] = {k: footprint(v["optical_HIGH"]) for k, v in (("baseline", old_image), ("candidate", new_image))}
        np.savez_compressed(out / f"{target_name}_e2.npz",
                            **{f"baseline/{k}": v for k, v in old_image.items()},
                            **{f"candidate/{k}": v for k, v in new_image.items()})
        if target_name == "E1_COL":
            path = C.REPO / "results" / "cam130a" / "scenes" / scene.name / "maps.pt"
            saved = torch.load(path, weights_only=False)
            case["historical_map_parity"] = {k: compare([saved[k]["maps"]], v) for k, v in selected.items()}
            _, moved = O.scene("E2_MOV")
            try:
                basis.apply(moved, net)
            except ValueError:
                case["rigid_geometry_rejected"] = True
            else:
                case["rigid_geometry_rejected"] = False
            case["checkpoint_replacement_rejected"] = rejected_basis(basis, scene, nets[13002])
            _, tinted = O.scene("E4_TSPH2")
            case["absorption_change_rejected"] = rejected_basis(basis, tinted, net)
            displaced = with_colours(scene, [scene.lights[0]["L"]])
            displaced.lights[0]["pos"] = [value + 0.1 for value in displaced.lights[0]["pos"]]
            case["moving_source_rejected"] = rejected_basis(basis, displaced, net)
            O.SC.activate(moved)
            moved_context = O.TD.Ctx(moved.cfg(), view, settings["res"])

            def rigid_update():
                moved_maps, _ = direct_maps(pr, moved, nets, moved.name)
                return frame(moved, moved_context, view, settings, seed, O.RS.LearnK(moved.pl.dom, net),
                             O.irr(moved_maps, O.ARM_MAP), True)

            _, case["rigid_full_rebuild_ms"] = map_time(rigid_update)
        if target_name == "E3_MIX":
            _, first = O.scene("E3_L1")
            _, second = O.scene("E3_L2")
            first_only, second_only = (basis.apply(sc, net) for sc in (first, second))
            case["two_emitter_superposition"] = {k: compare([result[k]], first_only[k] * 0.5 + second_only[k])
                                                  for k in result}
        C.jdump(report, out / "stage_e2.json")
        print(target_name, "basis ms", round(build_ms, 2), "direct ms", C.stats(samples)["median"],
              "recompose ms", case["recomposition"]["stats"]["median"], flush=True)
    report["sphere_witness"] = sphere_witness(out)
    report["qualified"] = (
        all(metric["pass"] for case in report["cases"].values()
            for group in (case["map_parity"], case["frame"], *[row["comparisons"] for row in case["ledger"].values()])
            for metric in group.values())
        and all(metric["pass"] for metric in report["cases"]["E3_MIX"]["two_emitter_superposition"].values())
        and all(report["cases"]["E4_TSPH2"]["zero_channels"].values())
        and all(report["cases"]["E1_COL"][key] for key in ("rigid_geometry_rejected", "checkpoint_replacement_rejected",
                                                          "absorption_change_rejected", "moving_source_rejected"))
        and all(metric["pass"] for metric in report["cases"]["E1_COL"]["historical_map_parity"].values())
        and report["sphere_witness"]["map"]["pass"] and report["sphere_witness"]["render"]["pass"]
    )


def rejected_basis(basis, scene, net):
    try:
        basis.apply(scene, net)
    except ValueError:
        return True
    return False


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("e1", "e2"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"env": C.env_record(), "protocol_sha256": C.sha_file(PROTOCOL_PATH), "revision": C.git_head()}
    (stage_e1 if args.stage == "e1" else stage_e2)(out, report)
    C.jdump(report, out / f"stage_{args.stage}.json")
    print(f"Stage {args.stage.upper()} fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
