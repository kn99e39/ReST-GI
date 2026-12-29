"""dining_light.py out.npz none|points: the Dining Room with its environment turned (the sun elsewhere), with one way to find the sky; without the Reconstructor. Images of 1 and 4 samples (8 and 4 of them) and one of 1,024."""
import gc, sys
import dining, numpy as np, torch
from data import ASIS, Rooms
from frame import N
from profile_moving import path_of
sky, made = {"none": None, "points": "points"}[sys.argv[2]], dining.Room.renderer
dining.Room.renderer = lambda room, model, **k: made(room, model, **{**{a: b for a, b in k.items() if a not in ("small", "price")}, "sky": sky})
rooms, out = Rooms(), {}
many = lambda r, spp, seed: r.image(spp, seed, reconstructor=None)[0].float().cpu().numpy().reshape(N, N, 3)
for case, angle in {"as it is": ASIS, "light at 60": 60, "light at 140": 140, "light at 295": 295}.items():
    r = None; gc.collect(); r = rooms.arranged(case, angle, {}); rooms.place(path_of(0, 48)); r.update()
    out[f"{case}, 1"], out[f"{case}, 4"] = np.stack([many(r, 1, 900 + j) for j in range(8)]), np.stack([many(r, 4, 700 + j) for j in range(4)])
    out[f"{case}, many"] = sum(many(r, 32, 100 + j) for j in range(32)) / 32
    print(case, "maps" if r.points.sky is not None else "no maps", f"{out[f'{case}, many'].mean():.5f}", flush=True)
np.savez(sys.argv[1], **out); dining.end()
