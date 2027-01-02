"""path_traced.py STATE OUT.npz SECONDS: worklog 174: LR3 path traced at a state of arms.py (rest, sofa): Mitsuba's path tracer on the adapter's camera rays as experiments/coflo140/reference.py runs it, max_depth
17 (the 16 orders that arms.py composes, with what is emitted), no Russian roulette. Two halves with seeds of their own, each as many samples a pixel as fit into SECONDS / 2 (in batches of 8; the number is
kept): halves [2, H, W, 3], samples [2]."""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import first                                                            # noqa: F401  (first)
import time
import numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "coflo140c")]
import scene as L
import drjit as dr
mi = L.mi
state, out, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
s = L.Scene("lr3"); s.place({} if state == "rest" else {"sofa": ([0, 0, -.4], 0.)}, mitsuba=True)
ad = s.adapter; W, H = ad.resolution; depth, halves, samples = 16, [], []
for h in (0, 1):
    acc, done, t0, seed = np.zeros((W * H, 3)), 0, time.time(), 174001 + 1000 * h
    while done == 0 or time.time() - t0 < seconds / 2:
        ray, pixel = ad.rays(seed * 7919 + done, 8); pix = np.array(pixel).astype(np.int64)
        integrator = mi.load_dict(dict(type="path", max_depth=depth + 1, rr_depth=depth + 100)); sampler = mi.load_dict(dict(type="independent")); sampler.seed((seed * 104729 + done + 1) & 0xffffffff, W * H * 8)
        value, _, _ = integrator.sample(ad.scene, sampler, mi.RayDifferential3f(ray), None, mi.Bool(True))
        rgb = np.stack([np.asarray(value[c], np.float64) for c in range(3)], -1); rgb[~np.isfinite(rgb).all(-1)] = 0.
        np.add.at(acc, pix, rgb); done += 8
        del integrator, sampler, value, ray, pixel; dr.flush_malloc_cache()
    halves.append((acc / done).reshape(H, W, 3)); samples.append(done)
    L.say(state, "half", h, done, "samples a pixel in", round(time.time() - t0, 1), "s; mean", float(halves[-1].mean()))
    np.savez_compressed(out, halves=np.stack(halves).astype(np.float32), samples=np.array(samples))
a, b = halves
blocks = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
print(f"the two halves differ by {100 * np.linalg.norm(a - b) / np.linalg.norm((a + b) / 2):.2f} % a pixel, {100 * np.linalg.norm(blocks(a) - blocks(b)) / np.linalg.norm(blocks((a + b) / 2)):.2f} % a block of 8 x 8; their mean is off by about half of that", flush=True)
sys.stdout.flush(); os._exit(0)
