"""times_view.py OUT.json: the time of the Dining Room by default as experiments/coflo155a/default.py takes it (worklog 154B), but for update(view=): the renderer knows the camera's samples and random numbers before the state is built. 4, 8 and 1 samples"""
import json, sys, time, os
import default as D, torch, numpy as np
from frame import to
(room, r), now, wait, rows, frames = D.made("default"), time.perf_counter, torch.cuda.synchronize, [], 41
for spp in (4, 8, 1):
    torch.cuda.empty_cache()
    for k in range(frames): to(room, k, frames), r.update(view=dict(spp=spp, seed=5)), r.image(spp, 5)
    t = []
    for k in range(86): wait(); a = now(); to(room, k, frames), r.update(view=dict(spp=spp, seed=1000 + k)), r.image(spp, 1000 + k), wait(); t.append(1e3 * (now() - a))
    rows.append(dict(spp=spp, frame=float(np.median(t[6:])), tenths=[float(np.quantile(t[6:], q)) for q in (.1, .9)], most=float(np.max(t[6:])), memory_gb=torch.cuda.max_memory_allocated() / 1e9)); print(rows[-1], flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1); sys.stdout.flush(); os._exit(0)
