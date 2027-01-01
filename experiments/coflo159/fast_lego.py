"""Render the WL159 LEGO scene with its kept response or freshly fitted CUDA SSS.

Both modes use the same kept carrier, glass, first-hit renderer, poses and seeds.
The fast fit runs at the original pose before the objects are moved for rendering.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
import torch

from lego import KEPT, Lego, path_of, references, say
from coflo.physical.scene_kernel import KernelScene, supported
from coflo.training.medium_training import save, train_node_kernel

SIZE, SEED, WALKS = 512, 7, 1 << 26
FRAMES, CAMERA_SEEDS = (0, 16, 32), range(50, 58)


def srgb(linear):
    x = np.clip(linear, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def run(output, mode):
    output.mkdir(parents=True, exist_ok=False)
    s = Lego(SIZE).compile()
    fit_seconds = None
    weights = KEPT / "medium.pt"
    if mode == "fast":
        ok, why = supported(s.adapter)
        if not ok:
            raise RuntimeError(why)
        tracer = KernelScene(s.adapter, s.carrier)
        torch.cuda.synchronize()
        start = time.perf_counter()
        spec = s.spec[s.adapter.medium["shape_id"]]
        nodes = train_node_kernel(s.adapter, s.carrier, spec, walks=WALKS, seed=SEED, kernels=tracer)
        torch.cuda.synchronize()
        fit_seconds = time.perf_counter() - start
        weights = output / "medium_kernel.pt"
        save(nodes, weights, dict(seed=SEED, walks=WALKS, carrier_sha256=sha(KEPT / "carrier.pt")))
        del tracer
        torch.cuda.empty_cache()
        say(f"CUDA SSS fitted in {fit_seconds:.2f} s")
        medium = s.medium(node_kernel=nodes)
        del nodes
    else:
        medium = s.medium()

    parts = [medium, *s.glass()]
    s.place(path_of(0), mitsuba=True)
    renderer = s.renderer(None, parts, chains=dict(count=1 << 20))
    torch.cuda.empty_cache()
    renderer.update()
    renderer.image(4, CAMERA_SEEDS[0])
    target, rows, images = references(), [], {}
    for frame in FRAMES:
        s.place(path_of(frame))
        renderer.update()
        linear = sum(renderer.image(4, seed)[0] for seed in CAMERA_SEEDS) / len(CAMERA_SEEDS)
        linear = linear.cpu().numpy().reshape(SIZE, SIZE, 3)
        if not np.isfinite(linear).all() or not (linear > 0).any():
            raise RuntimeError(f"Invalid LEGO frame {frame}")
        images[f"frame_{frame}"] = linear
        display = srgb(linear)
        reference = target[frame]
        on_model = reference.sum(-1) > 1e-6
        error = (display - srgb(reference)) ** 2
        path = output / f"lego_{frame:02d}.png"
        Image.fromarray(np.rint(display * 255).astype(np.uint8)).save(path)
        rows.append(dict(frame=frame, active_psnr_db=float(-10 * np.log10(error[on_model].mean())),
                         frame_psnr_db=float(-10 * np.log10(error.mean())), sha256=sha(path)))
        say(rows[-1])

    times = []
    for frame in range(12, 24):
        s.place(path_of(frame - 1))
        renderer.update()
        renderer.image(4, CAMERA_SEEDS[0])
        torch.cuda.synchronize()
        start = time.perf_counter()
        s.place(path_of(frame))
        renderer.update()
        after_state = time.perf_counter()
        renderer.image(4, CAMERA_SEEDS[0])
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append(dict(frame=frame, state_ms=(after_state - start) * 1e3,
                          camera_ms=(end - after_state) * 1e3, total_ms=(end - start) * 1e3))
    np.savez_compressed(output / "frames.npz", **images)
    evidence = dict(mode=mode, revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    gpu=torch.cuda.get_device_name(), size=SIZE, render_spp=32, timing_spp=4,
                    seeds=list(CAMERA_SEEDS), walks=WALKS if mode == "fast" else None, fit_seed=SEED,
                    fit_seconds=fit_seconds, weights_sha256=sha(weights), carrier_sha256=sha(KEPT / "carrier.pt"),
                    patches=s.carrier.NP, frames=rows, times=times,
                    median_ms={name: statistics.median(r[name] for r in times)
                               for name in ("state_ms", "camera_ms", "total_ms")})
    (output / "results.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
    say(evidence["median_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("kept", "fast"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.mode)
