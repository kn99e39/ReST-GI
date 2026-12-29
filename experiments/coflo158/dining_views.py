"""dining_views.py out_folder first last: WL158A: the views of experiments/coflo155/data.py (the Dining Room: the same poses, cameras, lights and seeds) for a network that is given the light sample by sample, on the present code, whose
camera asks what moving shapes take of the sky. Beside 1, 2 and 4 samples nothing else is new. COFLO155_SECONDS: how long a run may take."""
import copy, os, sys, time
from pathlib import Path
import dining                                                           # first (experiments/coflo150)
import numpy as np
import torch
from data import ASIS, AWAY, FINE, GROUP, N, PLAIN, SPPS, TRIED, Rooms, camera, tent, turned      # (experiments/coflo155)
from coflo.rendering.reconstructor import SAMPLED, Network, Reconstructor
out, first, last = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); todo = [k for k in range(first, last) if not (out / f"{k:04d}/clean.npy").exists()]
if todo:
    rooms = Rooms(); room, teller, t0, half = rooms.room, Reconstructor(Network("full", SAMPLED)), time.time(), lambda x: x.clamp(max=6e4).half().cpu().numpy()
    for k in todo:
        if time.time() - t0 > float(os.environ.get("COFLO155_SECONDS", 130)): print("stopped before view", k, flush=True); break
        rng, of, angle, objects = np.random.default_rng(1550000 + k), 0 if k < PLAIN else 1 + (k - PLAIN) // GROUP, ASIS, {}
        if of:
            own = np.random.default_rng((155, of)); angle = next(a for a in own.uniform(0, 360, 1000) if all(abs((a - b + 180) % 360 - 180) > AWAY for b in TRIED))
            objects = turned(room.carrier, lambda: own.uniform(-180, 180), own.uniform(-180, 180)) if of % 2 else {}
        r = rooms.arranged(of, angle, objects); rooms.place(rng.random(5).tolist()); r.update()
        for tries in range(20):
            view = camera(room.adapter, rng, k % 2 == 0); cam = r._camera(r._view(1, 1, adapter=view, reconstructor=teller), r.chains); cam.whole(r.state); far = cam.shots["shade"][:, 3][cam.shots["key"] >= 0].float()
            if len(far) > .5 * N * N and float(torch.quantile(far[::7], .01)) > .35: break
        got = {}
        for spp in SPPS:
            cam = r._camera(r._view(spp, int(rng.integers(1 << 30)), adapter=view, reconstructor=teller), r.chains); base, H, _ = cam.whole(r.state)
            told, light = teller.tell(base["EMIT"], base["L1"], H, cam.shots, spp, (N, N), fold=1, samples=cam.samples); got[f"told_{spp}"], got[f"light_{spp}"] = told.cpu().numpy(), half(light[:, :6].view(N, N, 6))
        fine = copy.copy(view); fine.resolution = (N * FINE, N * FINE); low = high = 0
        for j in range(16):
            a, b = r.image(1, int(rng.integers(1 << 30)), adapter=fine, reconstructor=None); low, high = low + (a - b["H"]).float() / 16, high + b["H"].float() / 16; del a, b
        both = tent(torch.cat((low, high), 1).view(N * FINE, N * FINE, 6)); (out / f"{k:04d}").mkdir(exist_ok=True)
        for name, x in dict(got, clean=half(both)).items(): np.save(out / f"{k:04d}/{name}.npy", x)              # (the last one says that the view is whole)
        print(k, f"light at {angle:.0f}, mean {float(both.mean()):.3f}, {time.time() - t0:.1f} s", flush=True)
dining.end()
