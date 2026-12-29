"""lr3_rule.py out.json out.npz first last: LR3 (640 x 360, 7,052 patches), the light scattered twice (no generator), for the settings first .. last of rule.SETTINGS (-1: links of every two patches), against 2,048 path-traced samples of that light;
and the time of an update after the sofa has moved by a centimetre (as experiments/coflo154a/lr3.py)."""
import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "coflo140b")]
import coflo, rule                                                      # noqa: F401  (first)
import gc, json, os, time
import coflo.transport.split_states as split_states
split_states.smallest_patches = getattr(split_states, "smallest_patches", None)                 # (fast.py names it at its import)
from fast import Scene, np, torch
from coflo.rendering.first_hit import FirstHitRenderer
scene, rows, pics = Scene("lr3").compile(), [], {}
ad, car = scene.adapter, scene.carrier
(W, H), y = ad.resolution, np.load("C:/Projects/ReST-GI/results/lr3_bands/final/lr3_reference.npz")["n2"].astype(np.float64)
b = lambda z: z[:H // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
for name in (list(rule.SETTINGS) + ["links of every two patches"])[int(sys.argv[3]):int(sys.argv[4])]:
    r = None; gc.collect(), torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats(); scene.place({}, mitsuba=True)
    bins, rule.CAP[0] = rule.SETTINGS.get(name, (4., 1.))
    r = FirstHitRenderer(ad, car, scene.operators, scene.spatial, None, (scene.features, scene.frame), clusters=dict(eps_r=bins) if name in rule.SETTINGS else False)
    r.update()
    x = sum(r.image(32, 50 + k)[1]["H"].cpu().numpy().reshape(H, W, 3) for k in range(4)) / 4
    ms = []
    for k in range(12):
        scene.place({"sofa": ([0, 0, -.01 * (k + 1)], 0.)}, mitsuba=False); torch.cuda.synchronize(); t = time.perf_counter(); r.update(), torch.cuda.synchronize(); ms.append(1e3 * (time.perf_counter() - t))
    rel = r.coupling.rel
    rows.append(dict(name=name, bins=bins, cap_m=float(getattr(rel, "room", -1)), blocks=float(np.sqrt(((b(x) - b(y)) ** 2).mean()) / y.mean()), light=float(x.mean() / y.mean()), update_ms=float(np.median(ms[4:])), links=int(getattr(rel, "stood", 0) or 0), memory_gb=torch.cuda.max_memory_allocated() / 1e9))
    pics[name] = x.astype(np.float32)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
np.savez(sys.argv[2], **pics)
sys.stdout.flush(); os._exit(0)
