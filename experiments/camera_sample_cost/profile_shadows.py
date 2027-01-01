"""Profile the unchanged first_hit and unhidden kernels on WL163's development motion.

Run one scene per process. Use the scene's own camera at 4 spp, seed 1000, and frames
192-203 of the development motion. Keep scene setup, state readout and denoising
outside CUDA event timings. Count queued visibility queries, including sky-map
corrections. This is some of the camera cost, measured without concurrent builds.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np
import torch

SPP, SEED, FIRST_FRAME, FRAMES = 4, 1000, 192, 12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_renderer(scene):
    if scene == "dining":
        sys.path.insert(0, str(REPO / "experiments/coflo150"))
        import dining
        from coflo.training.global_training import load

        checkpoint = REPO / "results/coflo141b/dining_nofit_1/generator.pt"
        model, meta = load(str(checkpoint))
        p = meta["settings"]
        room = dining.Room(512, 512, p["patch_size"], p["budget"]).compile()
        room.adapter.place(room.carrier, dining.placement([.5] * 5), mitsuba=True)

        def place(pose):
            room.adapter.place(room.carrier, dining.placement(pose), mitsuba=False)

        return room.renderer(model, links=p["links"], rays=p["rays"]), place, checkpoint

    sys.path.insert(0, str(REPO / "experiments/coflo162"))
    os.environ["COFLO158_BUDGET"] = "256"
    os.environ["COFLO158_PATHS"] = "2"
    from three import Three
    from coflo.training.global_training import load

    variant = "original" if scene == "ship" else scene
    ship = Three(variant).compile()
    canopy = ship.canopy()
    ship.place([.5, .5], mitsuba=True)
    checkpoint = REPO / f"results/coflo140e/trained/{variant}_many_1.pt"
    net = REPO / f"results/coflo162/three/reconstructor_{variant}.pt"
    model = load(str(checkpoint))[0].requires_grad_(False)
    return ship.renderer(model, medium=canopy, chains=dict(count=1 << 20), reconstructor=str(net)), ship.place, checkpoint


def profile_frame(renderer):
    from coflo.rendering import kernel_camera

    launches = {"first_hit": [], "unhidden": []}
    original = kernel_camera.ray_kernel

    def timed_kernel(program, name):
        kernel = original(program, name)
        if name not in launches:
            return kernel

        def launch(lanes, *args):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            kernel(lanes, *args)
            end.record()
            waiting = args[1]._given if name == "unhidden" else None
            launches[name].append((start, end, waiting))

        return launch

    with patch.object(kernel_camera, "ray_kernel", timed_kernel):
        image, parts = renderer.image(SPP, SEED)
    torch.cuda.synchronize()
    if not all(launches.values()) or not parts["reconstructed"]:
        raise RuntimeError("expected the kernel camera and scene Reconstructor")

    shadow_queries, sky_corrections, retry = 0, 0, False
    for _, _, waiting in launches["unhidden"]:
        count = int(waiting["count"].item())
        retry |= count > waiting["room"]
        length = min(count, waiting["room"])
        shadow_queries += length
        pixel_bits = waiting["along"].view(torch.int32).view(-1, 4)[:length, 3]
        sky_corrections += int((pixel_bits < 0).sum().item())

    return image, {
        "first_hit_ms": sum(a.elapsed_time(b) for a, b, _ in launches["first_hit"]),
        "unhidden_ms": sum(a.elapsed_time(b) for a, b, _ in launches["unhidden"]),
        "visibility_queries": shadow_queries,
        "sky_correction_queries": sky_corrections,
        "queue_overflow": retry,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("dining", "ship", "pillars"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--benchmark", type=Path, default=Path("C:/Projects/Baseline_Benchmark"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    pose_file = args.benchmark / "poses" / ("dining_dev.txt" if args.scene == "dining" else "ship_dev.txt")
    poses = np.loadtxt(pose_file)
    assert len(poses) >= FIRST_FRAME + FRAMES

    renderer, place, checkpoint = scene_renderer(args.scene)
    standing = getattr(renderer.points, "standing", None)
    for warm in range(128):
        if warm >= 20 and (standing is None or standing.count >= standing.passes):
            break
        place(poses[warm])
        renderer.update()
        renderer.image(1, 5)
    else:
        raise RuntimeError("standing light did not finish warming up")
    print(f"{args.scene}: {warm} warm-up builds", flush=True)

    frames = []
    for i in range(FIRST_FRAME, FIRST_FRAME + FRAMES):
        place(poses[i])
        renderer.update()
        if i == FIRST_FRAME:
            reference = renderer.image(SPP, SEED)[0]
        torch.cuda.synchronize()
        image, sample = profile_frame(renderer)
        if i == FIRST_FRAME:
            torch.testing.assert_close(image, reference, atol=1e-6, rtol=1e-6)
        frames.append(dict(frame=i, **sample))

    valid = [f for f in frames if not f["queue_overflow"]]
    if not valid:
        raise RuntimeError("all measured frames overflowed the shadow queue")
    summary = {key: statistics.median(f[key] for f in valid)
               for key in ("first_hit_ms", "unhidden_ms", "visibility_queries", "sky_correction_queries")}
    summary["unhidden_fraction"] = statistics.median(
        f["unhidden_ms"] / (f["first_hit_ms"] + f["unhidden_ms"]) for f in valid
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    result = dict(scene=args.scene, revision=revision, resolution=renderer.adapter.resolution,
                  gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, seed=SEED, spp=SPP,
                  warm_builds=warm, pose_file=str(pose_file), pose_sha256=sha(pose_file),
                  generator=str(checkpoint.relative_to(REPO)), generator_sha256=sha(checkpoint),
                  valid_frames=len(valid), summary=summary, frames=frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
