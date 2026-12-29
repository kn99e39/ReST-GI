"""turned_rule.py: WL156: the light H that the camera reads with the light and the objects turned (cases of experiments/coflo155/turned.py), for one rule of the directions; the rays are the same for every rule.

    python turned_rule.py out.npz [small=.04 | price=4e-5]"""
import gc, sys
import dining, numpy as np, torch
from data import ASIS, Rooms, turned
from frame import N
from profile_moving import path_of
how = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}; made = dining.Room.renderer
dining.Room.renderer = lambda room, model, price=None, **k: made(room, model, **k, **(how or dict(price=None)))
from coflo.rendering.first_hit import FirstHitRenderer as F
def lean(step):
    def run(self, *a, **k): self.state = None; torch.cuda.empty_cache(); return step(self, *a, **k)
    return run
F.update, F._composed = lean(F.update), lean(F._composed)
rooms, pics, r = Rooms(), {}, None
for case, (angle, objects, pose) in {"as it is": (ASIS, {}, path_of(0, 48)), "light at 60": (60, {}, path_of(0, 48)), "light at 140": (140, {}, path_of(0, 48)), "light at 295": (295, {}, path_of(0, 48)),
                                     "objects turned": (ASIS, turned(rooms.room.carrier, lambda: 50, 120), [.5, .4, .1, .1, .1])}.items():
    r = None; gc.collect(); r = rooms.arranged(case, angle, objects); rooms.place(pose); r.update(); got = [r.image(16, 100 + j)[1] for j in range(3)]
    pics[f"H {case}"] = (sum(g["H"] for g in got) / 3).float().cpu().numpy().reshape(N, N, 3); pics[f"all {case}"] = (sum(g["H"] + g["L1"] + g["EMIT"] for g in got) / 3).float().cpu().numpy().reshape(N, N, 3); s = r.states.split
    print(case, "lobed", len(s.lobed_patches), "flat", len(s.flat_patches), flush=True); del got
np.savez(sys.argv[1], **pics); dining.end()
