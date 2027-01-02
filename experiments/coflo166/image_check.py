"""image_check.py GENERATOR.pt OUT.npz: worklog 166: LR3's image with the lamp's light kept against the image with every point asked anew: the sofa moved by 12 cm after it has been moving, the images without noise
(16 x 16 samples, the same numbers of the camera in every way, so that two ways differ by their states alone). Ways: anew; anew with another seed of the renderer (what two askings differ by); every point (kept, all points);
shared (kept, a build's share of the points: the default). One renderer at a time."""
import sys
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo140c"]
from scene import *                                                     # noqa: F401,F403  (first)
import generators as G
s = Scene("lr3").compile(); s.place({}); model = G.load(sys.argv[1])[0].requires_grad_(False); W, H = s.adapter.resolution; kept = {}
for way, how in (("anew", dict(sky=None)), ("anew, seed 1", dict(sky=None, seed=1)), ("every point", {}), ("shared", {})):
    s.place({}); r = FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), clusters=True, reconstructor=None, **how)
    if way == "every point": r.points.step = np.ones_like(r.points.step)
    for k in range(80): s.place({"sofa": ([0, 0, -.01 * (1 + k % 12)], 0.)}, mitsuba=False); r.update()
    s.place({"sofa": ([0, 0, -.12], 0.)}, mitsuba=False); r.update()
    kept[way] = np.mean([r.image(16, 1000 + 7 * j)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for j in range(16)], 0).astype(np.float32)
    say(way, "mean", float(kept[way].mean()), "" if r.points.standing is None else f"| passes {r.points.standing.count}"); del r; gc.collect(); torch.cuda.empty_cache()
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); b = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
y = kept["anew"].astype(np.float64)
for way, x in kept.items():
    if way == "anew": continue
    x = x.astype(np.float64); print(f"{way:14s} against anew: light {x.sum() / y.sum():.4f}, pixels {100 * np.linalg.norm(x - y) / np.linalg.norm(y):.2f} %, blocks {100 * np.linalg.norm(b(x) - b(y)) / np.linalg.norm(b(y)):.2f} %, shown {-10 * np.log10(((show(x) - show(y)) ** 2).mean()):.2f} dB, largest block {np.abs(show(b(x)) - show(b(y))).mean(2).max():.4f}", flush=True)
np.savez_compressed(sys.argv[2], **kept); sys.stdout.flush(); os._exit(0)
