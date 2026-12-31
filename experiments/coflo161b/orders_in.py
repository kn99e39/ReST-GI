"""orders_in.py NAME..: trial scenes <scene>_in<size> at frame 0 with every order composed (16): without noise (256 samples) and as shown (4 samples, the Reconstructor of the Spaceship, 6 seeds) against path tracing, on all pixels and on those of
the floor within 6 m; and a frame in motion at 4 samples without a generator"""
import json, os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI/results/coflo162"]
import three_in as T, torch, numpy as np, mitsuba as mi
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
NET = "C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt"; total = F.coflo_total
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); b = lambda v: v[:360, :640].reshape(45, 8, 80, 8, 3).mean((1, 3))
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=16, **k)
name = sys.argv[1]; s = T.Three(name).compile(); d = s.canopy(); s.place(T.S.path_of(0), mitsuba=True); y = T.references(name)[0]; H, W, _ = y.shape
sc = s.adapter.mitsuba_scene; i = mi.UInt32(np.arange(W * H)); ray, _ = sc.sensors()[0].sample_ray(0., .5, mi.Point2f((mi.Float(i % W) + .5) / W, (mi.Float(i // W) + .5) / H), mi.Point2f(.5)); si = sc.ray_intersect(ray)
p = np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], 1); near = ((np.abs(p[:, 1] - .036265) < 1e-3) & (np.abs(p[:, 0]) < 6.1) & (np.abs(p[:, 2]) < 6.1) & np.array(si.is_valid())).reshape(H, W)
def told(x, what):
    e = (show(x) - show(y)) ** 2; return dict(what=what, dB=-10 * np.log10(e.mean()), dB_floor=-10 * np.log10(e[near].mean()), share=float(e[near].sum() / e.sum()), blocks=100 * np.linalg.norm(b(x) - b(y)) / np.linalg.norm(b(y)), light=x.sum() / y.sum())
r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=NET); r.update(); t = []
for k in range(70): torch.cuda.synchronize(); a = time.perf_counter(); s.place(T.S.path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
ms, rows = float(np.median(t[22:])), []; torch.cuda.empty_cache(); s.place(T.S.path_of(0), mitsuba=True); F.coflo_total = every
for _ in range(3): r.update()
im = lambda x: x.cpu().numpy().reshape(H, W, 3).astype(np.float64)
clean = np.mean([im(r.image(64, 1000 + 7 * k, reconstructor=None)[0]) for k in range(4)], 0); rows.append(told(clean, "256 samples, no Reconstructor")); four = [im(r.image(4, 50 + k)[0]) for k in range(6)]; q = [told(x, "4 samples, Reconstructor") for x in four]
rows.append({k: q[0][k] if k == "what" else float(np.mean([v[k] for v in q])) for k in q[0]})
for v in rows: print(f"{name} {s.carrier.NP} patches, {ms:.1f} ms | {v['what']}: {v['dB']:.2f} dB, floor near by {v['dB_floor']:.2f} dB ({100 * v['share']:.0f} % of the squared error on {100 * near.mean():.0f} % of the pixels), blocks {v['blocks']:.2f} %, light {v['light']:.4f}", flush=True)
np.savez_compressed(T.O / name / "orders.npz", clean=clean.astype(np.float32), four=four[0].astype(np.float32), reference=y.astype(np.float32), near=near); json.dump(dict(name=name, patches=int(s.carrier.NP), ms=ms, rows=[{k: (v if isinstance(v, str) else float(v)) for k, v in q.items()} for q in rows]), open(T.O / name / "orders.json", "w"), indent=1)
print("torch %.1f GB at most" % (torch.cuda.max_memory_reserved() / 2 ** 30)); sys.stdout.flush(); os._exit(0)
