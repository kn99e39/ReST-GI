"""Camera sampling and pixel accumulation for the comparison path tracer."""

import drjit as dr
import mitsuba as mi
import numpy as np

from .path_tracer import CHANNELS, trace_paths


def render_frame(scene, bind, source, rays, *, resolution, spp, seed, depth,
                 batch_size=4, sphere=None, sphere_ptr=None, finite=False):
    """Return linear RGB AOVs in CHANNELS order, [height, width, channels, 3]. resolution is the edge of a square film
    or (width, height); pixel addresses are row-major (pixel = y * width + x).

    rays(seed, batch_samples) returns one ray and pixel address per sample.
    Its lane order can be pixel-major or sample-major.
    """
    width, height = resolution if isinstance(resolution, (tuple, list)) else (resolution, resolution)
    if min(width, height, spp, depth, batch_size) <= 0:
        raise ValueError("resolution, spp, depth and batch_size must be positive")
    pixels = width * height
    acc = np.zeros((pixels, len(CHANNELS), 3), dtype=np.float64)
    for done in range(0, spp, batch_size):
        count = min(batch_size, spp - done)
        ray, pixel = rays(seed * 104729 + done, count)
        rng = mi.PCG32(size=pixels * count, initstate=dr.opaque(mi.UInt64, seed * 1000003 + done))
        channels = trace_paths(scene, bind, source, ray, rng, depth, sphere, sphere_ptr, finite)
        dr.eval(*channels)
        for index, value in enumerate(channels):
            film = dr.zeros(mi.Color3f, pixels)
            dr.scatter_reduce(dr.ReduceOp.Add, film, value, pixel)
            dr.eval(film)
            for color in range(3):
                acc[:, index, color] += np.asarray(film[color])
    return (acc / spp).reshape(height, width, len(CHANNELS), 3).astype(np.float32)
