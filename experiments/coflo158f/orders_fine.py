"""orders_fine.py NAME (floor, floor_fine2, floor_fine4): frame 0 without a learned state and with every order composed (16), 256 samples, no Reconstructor, against path tracing (as experiments/coflo140e/picture.py), and the light by
the height above the floor on the pillars; the time of a frame without a generator at 4 samples in motion"""
import json, os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI/results/spaceship/three"]
import three_fine as T, torch, numpy as np
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
name = sys.argv[1]; s = T.Three(name).compile(); d = s.canopy(); s.place(T.S.path_of(0), mitsuba=True); y = T.references(name)[0]; H, W, _ = y.shape; total, pics = F.coflo_total, {}
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
b = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=16, **k)
for way, how in (("first orders", total), ("every order", every)):
    F.coflo_total = how; r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=None); torch.cuda.empty_cache()
    for _ in range(3): r.update()
    x = np.mean([r.image(64, 1000 + 7 * k)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for k in range(4)], 0); pics[way.replace(" ", "_")] = x.astype(np.float32)
    foot = [(q := (slice(a, a + 8), slice(62, 126)), x[q].sum() / y[q].sum())[1] for a in range(168, 212, 8)]
    print(f"{name} {way:13s} light {x.sum() / y.sum():.4f}, blocks {100 * np.linalg.norm(b(x) - b(y)) / np.linalg.norm(b(y)):.2f} %, shown {-10 * np.log10(((show(x) - show(y)) ** 2).mean()):.2f} dB | left pillar downwards, ours / traced: " + " ".join("%.3f" % v for v in foot) + f" | {s.carrier.NP} patches, torch {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB", flush=True)
    if how is total:
        t = []
        for k in range(60): torch.cuda.synchronize(); a = time.perf_counter(); s.place(T.S.path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
        print("frame in motion, 4 samples, no generator, no Reconstructor: %.1f ms" % np.median(t[20:]), flush=True); s.place(T.S.path_of(0), mitsuba=True)
    del r
np.savez_compressed(T.O / name / "orders.npz", reference=y.astype(np.float32), **pics); sys.stdout.flush(); os._exit(0)
