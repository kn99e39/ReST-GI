"""views.py: WL155A: what the Reconstructor of the Dining Room learns from in the renderer's default settings (states that keep the direction everywhere, links between patches, the camera's one light sample for the sun
and the sky alike, whose images are far noisier than those of worklog 155).

    python views.py out_folder first last        views first .. last - 1 as those of experiments/coflo155/data.py, whose parts these are; below PLAIN the light and the chairs stand as the scene has them

The states of these settings take 9.5 of the 12 GB that a run may have while they are made: everything else goes back to the device before one is."""

import copy
import gc
import os
import sys
import time
from pathlib import Path

import dining                                                           # first (experiments/coflo150)
import numpy as np
import torch
from data import ASIS, AWAY, FINE, GROUP, N, SPPS, TRIED, Rooms, camera, tent, turned       # (experiments/coflo155)

from coflo.rendering.first_hit import FirstHitRenderer
from coflo.rendering.reconstructor import Network, Reconstructor

PLAIN = 1000


def as_by_default():
    """From here on the rooms of experiments/coflo155 (data.Rooms) are drawn in the renderer's default settings, without the three economies that they ask for."""
    def lean(step):
        def run(self, *a, **k):
            self.state = None
            torch.cuda.empty_cache()
            return step(self, *a, **k)
        return run
    made = dining.Room.renderer
    dining.Room.renderer = lambda room, model, small=None, sky=None, clusters=False, **how: made(room, model, **how)
    FirstHitRenderer.update, FirstHitRenderer._composed = lean(FirstHitRenderer.update), lean(FirstHitRenderer._composed)


def view(rooms, r, teller, rng, own):
    """The arrays of a view: as in data.py."""
    for tries in range(20):
        ad = camera(rooms.room.adapter, rng, own)
        cam = r._camera(r._view(1, 1, adapter=ad, reconstructor=teller), r.chains)
        cam.whole(r.state)
        far = cam.shots["shade"][:, 3][cam.shots["key"] >= 0].float()
        if len(far) > .5 * N * N and float(torch.quantile(far[::7], .01)) > .35:
            break
    got, half = {}, lambda x: x.clamp(max=6e4).half().cpu().numpy()
    for spp in SPPS:
        cam = r._camera(r._view(spp, int(rng.integers(1 << 30)), adapter=ad, reconstructor=teller), r.chains)
        base, H, _ = cam.whole(r.state)
        told, light = teller.tell(base["EMIT"], base["L1"], H, cam.shots, spp, (N, N), fold=1)
        got[f"told_{spp}"], got[f"light_{spp}"] = told.cpu().numpy(), half(light[:, :6].view(N, N, 6))
    fine = copy.copy(ad)
    fine.resolution = (N * FINE, N * FINE)
    low = high = 0
    for _ in range(16):
        a, b = r.image(1, int(rng.integers(1 << 30)), adapter=fine, reconstructor=None)
        low, high = low + (a - b["H"]).float() / 16, high + b["H"].float() / 16
    return dict(got, clean=half(tent(torch.cat((low, high), 1).view(N * FINE, N * FINE, 6))))


def main(out, first, last):
    out = Path(out)
    todo = [k for k in range(first, last) if not any((out / f"{k:04d}" / f).exists() for f in ("clean.npy", "left_out"))]
    if not todo:
        return
    as_by_default()
    rooms, teller, t0 = Rooms(), Reconstructor(Network()), time.time()
    for k in todo:
        if time.time() - t0 > float(os.environ.get("COFLO155_SECONDS", 130)):
            print("stopped before view", k, flush=True)
            break
        rng, of, angle, objects = np.random.default_rng(1550000 + k), 0 if k < PLAIN else 1000 + (k - PLAIN) // GROUP, ASIS, {}
        if of:
            own = np.random.default_rng((155, of))
            angle = next(a for a in own.uniform(0, 360, 1000) if all(abs((a - b + 180) % 360 - 180) > AWAY for b in TRIED))
            objects = turned(rooms.room.carrier, lambda: own.uniform(-180, 180), own.uniform(-180, 180)) if of % 2 else {}
        r = None                                                        # (a renderer goes before the one of the next arrangement is made)
        r = rooms.arranged(of, angle, objects)
        rooms.place(rng.random(5).tolist())
        r.update()
        (out / f"{k:04d}").mkdir(parents=True, exist_ok=True)
        try:
            arrays = view(rooms, r, teller, rng, k % 2 == 0)
        except torch.OutOfMemoryError:                                  # (a hit whose address the kernels do not give is read from the written state, which has no room beside the fine image)
            (out / f"{k:04d}/left_out").touch()
            print(k, "left out: no memory for it", flush=True)
            continue
        finally:
            gc.collect()
        for name, x in arrays.items():                                  # (the last one says that the view is whole)
            np.save(out / f"{k:04d}/{name}.npy", x)
        print(k, f"light at {angle:.0f}, mean {float(arrays['clean'].astype(np.float32).mean()):.3f}, {time.time() - t0:.1f} s", flush=True)
    dining.end()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
