"""rules.py: WL156: how many directions the states hold: the size of the states, the frame at 1 sample, and the light H that the camera reads of them, of rays that are the same for every rule.

    python rules.py out.npz [small=.04 | price=4e-5 ..]     nothing: every direction that the responses tell apart; links between clusters and the sky from the points in all of them

report156.py sets the images of the rules against those of the full states."""
import json, os, sys, time, collections
import dining, numpy as np, torch
from frame import N, to, wait
from profile_moving import path_of
from coflo.physical.stages import Stages
from coflo.training.global_training import load
out, how = sys.argv[1], {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}; now = time.perf_counter
model, meta = load(os.environ["COFLO153_MODEL"]); P = meta["settings"]
room = dining.Room(N, N, P["patch_size"], P["budget"], log=lambda s: None).compile(); room.place(path_of(0, 48))
t = now(); r = room.renderer(model, links=P["links"], rays=P["rays"], sky=dict(suns=4, first=8), clusters=True, reconstructor=None, **(how or dict(price=None))); made = now() - t
r.update(); k = 0
while k < 8 or r.points.standing.count < r.points.standing.passes: to(room, k, 48), r.update(), r.image(1, 5); k += 1
s = r.states.split; sizes = [s.sizes(*n) for n in ((7, 7), (5, 11))]
info = dict(how=how, made=round(made, 1), flat=len(s.flat_patches), lobed=len(s.lobed_patches), numbers=round(3 * sum(map(sum, sizes)) / 1e6, 1), parts=[(p.op.numbers, len(p)) for p in s.parts], keeps=s.keeps((7, 7), (5, 11)))
t_ = []
for k in range(34): wait(); t = now(); to(room, k, 40), r.update(), r.image(1, k), wait(); t_.append(now() - t)
info["frame"] = round(1e3 * float(np.median(t_[4:])), 2); seen = collections.defaultdict(list)
for k in range(10):
    wait(); to(room, k, 40); x = r.update(); wait()
    for a, b in dict(x).items(): seen[a].append(1e3 * b)
info["steps"] = {a: round(float(np.median(b)), 2) for a, b in seen.items()}; info["gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1); print(json.dumps(info), flush=True)
pics = {}
for k in (0, 16, 32):
    for j in (k - 1, k): to(room, j, 48), r.update()
    got = [r.image(16, 100 + j)[1] for j in range(4)]; pics[f"H {k}"] = sum(g["H"] for g in got).float().cpu().numpy().reshape(N, N, 3) / 4; pics[f"all {k}"] = sum(g["H"] + g["L1"] + g["EMIT"] for g in got).float().cpu().numpy().reshape(N, N, 3) / 4
held = np.ones(room.carrier.NP, np.int32)                               # of every patch the directions that its states hold
for part in s.parts:
    held[part.patches.cpu().numpy()] = np.maximum(held[part.patches.cpu().numpy()], part.op.numbers)
np.savez(out, info=json.dumps(info), held=held, area=room.carrier.patch_area.cpu().numpy(), **pics); dining.end()
