"""dining_rule.py out.json out.npz first last: the moving Dining Room by default settings with links between clusters, for the settings first .. last of rule.SETTINGS (-1: links of every two patches): frames 0, 16, 32 without noise (256 samples a
pixel, the reference's filter) against 8,192 path-traced samples; the light H that the camera reads; and the time of a frame of one sample without the Reconstructor (medians of 60, five groups move)."""
import copy, gc, json, os, sys, time
import rule                                                             # first (beside this file)
import dining, numpy as np, torch
from data import tent
from equal import errors
from frame import N, to, wait
from profile_moving import path_of
from coflo.training.global_training import load
FINE, out, rows, pics = 4, sys.argv[1], [], {}
model, meta = load(os.environ["COFLO153_MODEL"])
P, M = meta["settings"], np.load(os.environ["COFLO153_REFERENCE"])
room = dining.Room(N, N, P["patch_size"], P["budget"], log=lambda s: None).compile()
fine = copy.copy(room.adapter); fine.resolution = (N * FINE, N * FINE)
curve = lambda x: np.where((x := np.clip(x, 0, 1)) <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
for name in (list(rule.SETTINGS) + ["links of every two patches"])[int(sys.argv[3]):int(sys.argv[4])]:
    r = None; gc.collect(), torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats(); room.place(path_of(0, 48))
    bins, rule.CAP[0] = rule.SETTINGS.get(name, (4., 1.))
    r = room.renderer(model, links=P["links"], rays=P["rays"], clusters=dict(eps_r=bins) if name in rule.SETTINGS else False)
    k = 0
    while k < 8 or r.points.standing.count < r.points.standing.passes:
        to(room, k, 48), r.update(), r.image(1, 5, reconstructor=None); k += 1
    e = []
    for i, f in enumerate((0, 16, 32)):
        for j in (f - 1, f):
            to(room, j, 48), r.update()
        x = H = 0
        for j in range(16):
            a, b = r.image(1, 100 + j, adapter=fine, reconstructor=None)
            x, H = x + a.float() / 16, H + b["H"].float() / 16
        x, H = (tent(v.view(N * FINE, N * FINE, 3)).cpu().numpy().astype(np.float64) for v in (x, H))
        y = M[f"frame_{i}"].astype(np.float64)
        e.append(dict(errors(x, y), psnr=float(-10 * np.log10(((curve(x) - curve(y)) ** 2).mean()))))
        pics[f"{name}, {f}"], pics[f"{name}, H {f}"] = x.astype(np.float32), H.astype(np.float32)
    took = []
    for k in range(41):
        to(room, k, 41), r.update(), r.image(1, 5, reconstructor=None)
    for k in range(66):
        wait(); t = time.perf_counter(); to(room, k, 41), r.update(), r.image(1, 1000 + k, reconstructor=None), wait(); took.append(1e3 * (time.perf_counter() - t))
    rel = r.coupling.rel
    rows.append(dict(name=name, bins=bins, cap_m=float(getattr(rel, "room", -1)), frame=float(np.median(took[6:])), links=int(getattr(rel, "stood", 0) or 0), memory_gb=torch.cuda.max_memory_allocated() / 1e9, **{q: float(np.mean([v[q] for v in e])) for q in ("psnr", "median", "blocks", "light")}))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    json.dump(rows, open(out, "w"), indent=1)
np.savez(sys.argv[2], **pics)
dining.end()
