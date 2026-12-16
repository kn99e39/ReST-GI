"""WL126D ER readout without the inactive throttle's outer device barriers."""

import numpy as np

import h2_133 as H


def unthrottled_er(ctx, lights, cam, res, spp, seed, reps, batch):
    """Keep Dr.Jit's evaluate/scatter/host-read barriers in the original accumulator."""
    rd, dr, mi = H.RD, H.dr, H.mi
    if rd.TH.path is not None or rd.TH.duty != 1 or rd.TH.fraction is not None:
        raise ValueError("The unthrottled path requires the WL133 inactive throttle.")
    n = res * res
    accumulator = {}
    for launch, done in enumerate(range(0, spp, batch)):
        samples = min(batch, spp - done)
        lanes = n * samples
        stream = dr.opaque(mi.UInt64, seed * 1000003 + launch)
        rng = mi.PCG32(size=lanes, initstate=stream, initseq=mi.UInt64(0))
        ray, pix = H.pt86.gen_rays(cam, res, samples, rng)
        channels = ctx.accum(rd.er_trace2(ctx, ray, lanes, rng, lights, reps), pix, n)
        for name, value in channels.items():
            accumulator[name] = accumulator[name] + value if name in accumulator else value
    return {
        name: (np.stack([accumulator[f"{name}{channel}"] for channel in range(3)], -1)
               .reshape(res, res, 3) / spp).astype(np.float32)
        for name in sorted({key[:-1] for key in accumulator})
    }
