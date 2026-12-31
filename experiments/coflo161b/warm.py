"""warm.py three|in NAME..: the time of a frame in motion at 4 samples, no generator, with the Reconstructor, when the light past the standing shapes is gathered (StandingLight.passes builds): trial scenes one after the other"""
import os, sys, time, gc
kind, names = sys.argv[1], sys.argv[2:]
sys.path[:0] = ["C:/Projects/ReST-GI/results/" + ("coflo162" if kind == "in" else "spaceship/three")]
if kind == "in": import three_in as T
else: import three_fine as T
import torch, numpy as np
for name in names:
    s = T.Three(name).compile(); d = s.canopy(); s.place(T.S.path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor="C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt"); r.update(); t, k = [], 0
    while r.points.standing.count < r.points.standing.passes or k < 20: s.place(T.S.path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k); k += 1
    for j in range(60): torch.cuda.synchronize(); a = time.perf_counter(); s.place(T.S.path_of(j % 48)); r.update(view=dict(spp=4, seed=j)); r.image(4, j); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
    print(f"warm {name}: {s.carrier.NP} patches, {np.median(t):.2f} ms after {k} builds", flush=True); s = d = r = None; gc.collect(); torch.cuda.empty_cache()
sys.stdout.flush(); os._exit(0)
