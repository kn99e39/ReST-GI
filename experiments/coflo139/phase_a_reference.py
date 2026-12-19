"""R0 camera references for Phase A: two independent halves of the camera-event bands n = 1, 2, >= 3.

Mitsuba-BSDF fixtures (area, coat) use physical.tagged_camera (the walk_pt86 estimator family, validated against the
archived WL138 references). WL101 fixtures use their original pt100 renderer (Ctx.render, bands e1 / e2 / h).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mitsuba as mi  # noqa: E402

mi.set_variant("cuda_ad_rgb")

import fixtures  # noqa: E402
import physical as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--spp", type=int, required=True, help="per half")
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fx = fixtures.load(a.fixture, resolution=a.resolution)
    halves, timing = [], {}
    for h in range(2):
        seed = a.seed + 100000 * h
        t = time.perf_counter()
        if callable(fx.reference_bands):
            if a.depth != 6:
                raise ValueError("The WL101 renderer uses its own depth D = 6")
            bands, _ = fx.reference_bands(a.spp, seed)
        else:
            b = P.tagged_camera(fx, a.spp, seed, a.depth)
            bands = np.stack((b[1], b[2], b[3:].sum(0)))
        timing[f"half{h}_s"] = time.perf_counter() - t
        halves.append(np.asarray(bands, np.float32))
    tag = a.fixture.replace(":", "_")
    np.savez_compressed(out / f"{tag}_R0.npz", R0=np.stack(halves))
    log = dict(fixture=a.fixture, identity=fx.identity, resolution=a.resolution, spp_per_half=a.spp, depth=a.depth, seed=a.seed,
               timing=timing)
    (out / f"{tag}_R0.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps(dict(tag=tag, timing=timing)), flush=True)


if __name__ == "__main__":
    main()
