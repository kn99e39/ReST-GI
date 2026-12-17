"""Paired historical, dynamic and repeated-pose qualification of the camera arm."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from measure_camera import C, O, WA, SEED, Resident, arrays, clock, match, route
from baseline import archived_maps, make_frame, scene_state, compare
from source_basis import direct_maps
import historical as hist


def witnesses(root, arm, wl):
    H, A = hist.H, hist.A
    _, camera_spec, scene = H.setup(wl)
    camera = H.GM.register_camera(wl, camera_spec)
    nets, hashes = H.nets_frozen()
    model = H.RS.LearnK(scene.pl.dom, nets[O.SEED])
    source = H.CM.OUT / "stack" / f"maps_{wl}.pt"
    basis = torch.load(source, weights_only=False)["arms"][O.ARM_MAP]
    refs, _, _ = A.load_stack(wl)
    ref = A.load_probe(wl)
    kind = A.scene_of_wl(wl)
    roi = A.roi_of(ref, kind)

    def frame(candidate):
        with route(candidate):
            return hist.readout(wl, camera, scene, model, basis)

    (images0, parts0), time0 = clock(lambda: frame("O_CAM0"))
    (images, parts), time1 = clock(lambda: frame(arm))
    refs["O_CAM0"], refs[arm] = images0, images
    result = {"revision": C.git_head(), "runner_sha256": C.sha_file(Path(__file__)), "checkpoint": hashes, "map_sha256": C.sha_file(source), "spp_per_half": H.CM.SPP_CAM,
              "roi_pixels": int(roi.sum()), "ms": {"O_CAM0": time0, arm: time1},
              "baseline_archived_halves": [compare([x], y, fp64=True) for x, y in zip(refs["R4a"], images0)],
              "candidate_halves": [compare([x], y, fp64=True) for x, y in zip(images0, images)],
              "parts": {k: compare([parts0[k]], v, fp64=v.dtype == np.float64) for k, v in parts.items()},
              "paired_roi": compare([np.mean(images0, axis=0)[roi]], np.mean(images, axis=0)[roi], fp64=True),
              "historical": {k: A.boot_arm([ref], [refs], kind, "match", k) for k in ("R1", "O_CAM0", arm)},
              "footprint": A.footprint([ref], [refs], kind, ["R0", "R1", "O_CAM0", arm])}
    images = {k: np.mean(A.arm_imgs(ref, refs, "match", k), axis=0) for k in ("R0", "R1", "O_CAM0", arm)}
    np.savez_compressed(root / f"{wl}.npz", roi=roi, **images)
    C.jdump(result, root / f"{wl}.json")
    print(wl, result["paired_roi"], result["historical"][arm]["verdict"], flush=True)


def changing(root, arm):
    resident, setup = clock(lambda: Resident("B_SPH", ["V0", "V1"]))
    seq = ("V0", "V1", "V0", "V1")
    report = {"runner_sha256": C.sha_file(Path(__file__)), "fixture": resident.identity, "setup": setup, "sequence": seq, "cases": {}}
    for full in (False, True):
        key = "complete" if full else "camera"
        results, times = {}, {}
        for name in ("O_CAM0", arm):
            resident.run(name, "V0", 32, full)
            results[name] = []
            times[name] = []
            for view in seq:
                value, stats = clock(lambda: resident.run(name, view, 32, full))
                results[name].append(value)
                times[name].append(stats)
        report["cases"][key] = {"samples": times, "pairs": [match([old], new) for old, new in zip(results["O_CAM0"], results[arm])],
                                "pose_outputs_change": bool(not np.array_equal(arrays(results[arm][0])["camera_tagged"],
                                                                                arrays(results[arm][1])["camera_tagged"]))}
        C.jdump(report, root / "changing_pose.json")
    print("paired consecutive poses", seq, flush=True)


def dynamic(root, arm):
    _, _, nets, hashes = scene_state("B_SPH")
    archived, map_sha = archived_maps("E2_MOV")
    (pr, scene), geometry_bind = clock(lambda: O.scene("E2_MOV"))
    maps, build = clock(lambda: direct_maps(pr, scene, nets, scene.name))
    current, ledger = maps
    def bind_frame():
        return make_frame(scene, current, "V0"), O.RS.LearnK(scene.pl.dom, nets[O.SEED])

    ((ctx, irradiance, cfg), response), frame_bind = clock(bind_frame)
    frames, timing = {}, {}
    for name in ("O_CAM0", arm):
        with route(name):
            frames[name], timing[name] = clock(lambda: WA.frame(scene, ctx, "V0", cfg, SEED, response, irradiance, True))
    report = {"revision": C.git_head(), "runner_sha256": C.sha_file(Path(__file__)), "checkpoint": hashes, "archived_map_sha": map_sha,
              "maps_bitwise": {key: torch.equal(archived[key], value) for key, value in current.items()}, "maps_ms": build, "geometry_bind": geometry_bind,
              "frame_bind": frame_bind, "ledger": ledger,
              "frame": timing, "total_geometry_update_ms": {a: geometry_bind["wall_ms"] + build["wall_ms"] + frame_bind["wall_ms"] + v["wall_ms"] for a, v in timing.items()},
              "paired_frame": match([frames["O_CAM0"]], frames[arm]),
              "boundary": "Resident original checkpoint. Actual moved geometry binding, common original-budget map reconstruction, frame-state binding and one synchronized frame per arm."
              }
    C.jdump(report, root / "moved_update.json")
    print("actual moved update", report["total_geometry_update_ms"], report["maps_bitwise"], flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("arm")
    p.add_argument("mode", choices=("S128", "L132", "poses", "update"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "poses":
        changing(a.out, a.arm)
    elif a.mode == "update":
        dynamic(a.out, a.arm)
    else:
        witnesses(a.out, a.arm, a.mode)
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
