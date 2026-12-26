"""reference.py out.npz width height spp v1,v2,v3,v4,v5 [v ..]: path-traced images of the Dining Room at placements of its moving parts: Mitsuba's path tracer on the same loaded scene, moved in
the same way, with as many scattering events as the states hold (depth 8: at most seven). All light, and the light of at most one scattering event (what the camera pass of the first-hit
readout owns), from which the part of the state follows."""

import sys
import time

import dining                                                           # first
import mitsuba as mi
import numpy as np
import torch


def render(scene, depth, spp, seed, sensor=0, each=64):
    """Mean of ``spp`` samples a pixel [height, width, 3], and the standard error of the image mean."""
    integrator = mi.load_dict(dict(type="path", max_depth=depth, rr_depth=100))
    total, means = 0., []
    for k in range(max(1, spp // each)):
        x = np.asarray(mi.render(scene, integrator=integrator, sensor=sensor, spp=min(each, spp), seed=seed + k), np.float64)
        total, means = total + x, means + [x.mean()]
    return (total / len(means)).astype(np.float32), float(np.std(means) / len(means) ** .5)


def main():
    out, width, height, spp = sys.argv[1], *(int(v) for v in sys.argv[2:5])
    room = dining.Room(width, height, 2., log=lambda s: None)           # (only its scene and its places are used)
    got = {}
    for i, text in enumerate(sys.argv[5:]):
        v = [float(x) for x in text.split(",")]
        room.place(v)
        for name, depth in (("all", 8), ("one", 2)):
            t0 = time.time()
            image, error = render(room.scene, depth, spp, 7000 + 1000 * i)
            torch.cuda.synchronize()
            got[f"{name}_{i}"] = image
            print(f"placement {i} {v}: {name}: mean {image.mean():.5f} +- {error:.5f}, {time.time() - t0:.1f} s", flush=True)
        got[f"v_{i}"] = np.array(v)
    np.savez(out, **got)
    dining.end()


if __name__ == "__main__":
    main()
