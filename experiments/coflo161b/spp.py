"""spp.py NAME: a trial scene with every order at 4, 8 and 16 samples through the Reconstructor (frame 0, 4 seeds), and what such a frame takes in motion without a generator: what the time of finer patches would buy as samples"""
import os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI/results/coflo162"]
import three_in as T, torch, numpy as np
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=16, **k)
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
name = sys.argv[1]; s = T.Three(name).compile(); d = s.canopy(); s.place(T.S.path_of(0), mitsuba=True); y = T.references(name)[0]; r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor="C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt"); r.update(); ms = {}
for k in range(40): s.place(T.S.path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
for n in (4, 8, 16):
    t = []
    for k in range(40): torch.cuda.synchronize(); a = time.perf_counter(); s.place(T.S.path_of(k % 48)); r.update(view=dict(spp=n, seed=k)); r.image(n, k); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
    ms[n] = np.median(t[10:])
F.coflo_total = every; torch.cuda.empty_cache(); s.place(T.S.path_of(0), mitsuba=True)
for _ in range(3): r.update()
for n in (4, 8, 16): print(f"{name}: {n} samples {ms[n]:.1f} ms {np.mean([-10 * np.log10(((show(r.image(n, 50 + j)[0].cpu().numpy().reshape(y.shape)) - show(y)) ** 2).mean()) for j in range(4)]):.2f} dB", flush=True)
sys.stdout.flush(); os._exit(0)
