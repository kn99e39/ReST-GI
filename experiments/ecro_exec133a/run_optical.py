"""WL133A optical qualification on the original WL130A and WL130B readouts."""

import argparse
import os
import sys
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


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("e1",))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"env": C.env_record(), "protocol_sha256": C.sha_file(PROTOCOL_PATH), "revision": C.git_head()}
    stage_e1(out, report)
    C.jdump(report, out / "stage_e1.json")
    print(f"Stage E1 fidelity {'PASS' if report['qualified'] else 'FAIL'}", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0 if report["qualified"] else 1)


if __name__ == "__main__":
    main()
