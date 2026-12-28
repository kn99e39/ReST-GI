"""data.py: WL155: what the Reconstructor of the Dining Room learns from: images of few samples of our own renderer, and the same images without noise.

    python data.py out_folder first last        views first .. last - 1, a folder each (views that are there are left alone)

A view: the five moving groups at random places of their ways, and a camera: every other time the scene's own, moved and turned a little, else one somewhere in the room. The first PLAIN views have the light and the chairs as
the scene has them; of the others every GROUP share an arrangement of their own: the environment (sun and sky) turned to any angle, every other time the chairs and the things on the table turned as well. For each: images with 1, 2 and 4 samples a pixel (what
the network is told of them, and their two lights), and the two lights without noise (4 x 4 sub-pixels with 16 samples each), with the scene's pixel filter, a tent. The state is the renderer's own in both, so the network
learns to take away noise, not the state's error; path-traced images are not used. The camera and the poses of the comparisons (frames 0, 16, 32 of path_of(k, 48)) are never among the views, nor are the angles of the light
of turned.py (AWAY degrees around each are left out)."""

import copy
import gc
import os
import sys
import time
from pathlib import Path

import dining                                                           # first (experiments/coflo150)
import mitsuba as mi
import numpy as np
import torch
from frame import made                                                  # (experiments/coflo152)
from profile_moving import path_of

from coflo.rendering.reconstructor import Network, Reconstructor

N, FINE, SPPS = 512, 4, (1, 2, 4)
PLAIN, GROUP, AWAY, ASIS, TRIED = 400, 5, 4, 115, (60, 90, 140, 295)       # (degrees: the environment as the scene has it; those of turned.py)


def tent(x):
    """[H, W, C] with the scene's pixel filter from an image of FINE x FINE sub-pixels (experiments/coflo154, on the device)."""
    k = torch.arange(-FINE, FINE, device=x.device)
    w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE
        at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k
        inside = (at >= 0) & (at < n * FINE)
        v = w * inside
        x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x


def camera(ad, rng, own):
    """An adapter of the same scene with another camera."""
    eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in ad.pinhole())
    r, u = right / np.linalg.norm(right), up / np.linalg.norm(up)
    fov = float(np.degrees(2 * np.arctan(np.linalg.norm(right))))
    if own:
        at = eye + .12 * (rng.normal() * r + rng.normal() * u + rng.normal() * ahead)
        way = ahead + .05 * rng.normal() * r + .05 * rng.normal() * u
        fov *= rng.uniform(.8, 1.1)
    else:
        at = eye + rng.uniform(-1.4, 1.4) * r + rng.uniform(-.7, .8) * u + rng.uniform(0., 2.2) * ahead
        way = ahead + rng.uniform(-.8, .8) * r + rng.uniform(-.45, .3) * u
        fov = rng.uniform(30, 70)
    film = dict(type="hdrfilm", width=N, height=N, rfilter=dict(type="box"), pixel_format="rgb")
    view = copy.copy(ad)
    look = mi.ScalarTransform4f.look_at(origin=at.tolist(), target=(at + way).tolist(), up=u.tolist())
    view.sensor, view.resolution = mi.load_dict(dict(type="perspective", fov=float(fov), fov_axis="x", near_clip=.01, far_clip=1000., to_world=look, film=film)), (N, N)
    return view


def about(middle, degrees):
    """[4, 4]: turned about the upright axis through ``middle``."""
    a = np.radians(degrees)
    m, r = np.eye(4), np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    m[:3, :3], m[:3, 3] = r, middle - r @ middle
    return m


def turned(car, chair, things):
    """{shape id: [4, 4]}: every chair turned about its own axis by chair() degrees, the things on the table about the middle of the table by ``things`` degrees."""
    names = [s.shape_id for s in car.specs]
    middle = lambda n: (lambda v: (v.min(0) + v.max(0)) / 2)(np.asarray(car.specs[names.index(n)].mesh.vertices))
    shells = [n for n in names if n.startswith("WhitePlastic") and int(n[-4:]) >= 5]
    out = {n: about(middle(n), chair()) for n in shells}
    for n in names:
        if n.startswith(("Chrome", "BlackRubber")):                     # (the legs go with their chair)
            out[n] = out[min(shells, key=lambda k: np.linalg.norm((middle(k) - middle(n))[[0, 2]]))]
        elif n.startswith(("Ceramic", "Gold", "PaintedCeramic", "RoughMetal")):
            out[n] = about(middle("WhiteMarble"), things)
    return out


class Rooms:
    """The room with the light and the chairs of a view: a renderer of its own for every arrangement, so that nothing is left of the one before."""

    def __init__(self):
        kept, renderer = [], dining.Room.renderer
        dining.Room.renderer = lambda room, model, **how: kept.append((model, how)) or renderer(room, model, **how)
        self.room, self.now = made(False)
        self.new, self.of, self.objects = (lambda: renderer(self.room, kept[0][0], **kept[0][1])), None, {}
        self.params = mi.traverse(self.room.adapter.mitsuba_scene)
        self.key = next(k for k in self.params.keys() if k.endswith("to_world") and ("nvironment" in k or k.startswith("emitter")))

    def arranged(self, of, angle, objects):
        """The renderer with the environment at ``angle`` degrees and these shapes turned. of: the name of the arrangement."""
        if of != self.of:
            self.of, self.objects, self.now = of, objects, None
            gc.collect(), torch.cuda.empty_cache()
            self.params[self.key] = mi.Transform4f.rotate([0, 1, 0], angle)
            self.params.update()
            self.place(path_of(0, 48), mitsuba=True)                    # (a renderer starts from Mitsuba's scene)
            self.now = self.new()
            for k in range(9):
                self.place(path_of(k, 48)), self.now.update(), self.now.image(1, 5)
        return self.now

    def place(self, v, mitsuba=False):
        car, shifts = self.room.carrier, dining.placement(v)
        poses = {n: self.objects.get(n, np.eye(4)) for n in (s.shape_id for s in car.specs if s.kind == "mesh")}
        poses.update({n: self.objects.get(n, np.eye(4)) @ m for n, m in shifts.items()})
        self.room.adapter.place(car, poses, mitsuba=mitsuba)


def main(out, first, last):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [k for k in range(first, last) if not (out / f"{k:04d}/clean.npy").exists()]
    if not todo:
        return
    rooms = Rooms()
    room = rooms.room
    teller = Reconstructor(Network())                                   # (what it tells does not hang on its weights)
    t0, half = time.time(), lambda x: x.clamp(max=6e4).half().cpu().numpy()
    for k in todo:
        if time.time() - t0 > float(os.environ.get("COFLO155_SECONDS", 130)):
            print("stopped before view", k, flush=True)
            break
        rng, of = np.random.default_rng(1550000 + k), 0 if k < PLAIN else 1 + (k - PLAIN) // GROUP
        angle, objects = ASIS, {}
        if of:
            own = np.random.default_rng((155, of))
            angle = next(a for a in own.uniform(0, 360, 1000) if all(abs((a - b + 180) % 360 - 180) > AWAY for b in TRIED))
            objects = turned(room.carrier, lambda: own.uniform(-180, 180), own.uniform(-180, 180)) if of % 2 else {}
        r = rooms.arranged(of, angle, objects)
        rooms.place(rng.random(5).tolist())
        r.update()
        for tries in range(20):
            view = camera(room.adapter, rng, k % 2 == 0)
            cam = r._camera(r._view(1, 1, adapter=view, reconstructor=teller), r.chains)
            base, _, _ = cam.whole(r.state)
            far = cam.shots["shade"][:, 3][cam.shots["key"] >= 0].float()
            if len(far) > .5 * N * N and float(torch.quantile(far[::7], .01)) > .35:          # (not inside of something, nor right before it)
                break
        got = {}
        for spp in SPPS:
            cam = r._camera(r._view(spp, int(rng.integers(1 << 30)), adapter=view, reconstructor=teller), r.chains)
            base, H, _ = cam.whole(r.state)
            told, light = teller.tell(base["EMIT"], base["L1"], H, cam.shots, spp, (N, N), fold=1)
            got[f"told_{spp}"], got[f"light_{spp}"] = told.cpu().numpy(), half(light[:, :6].view(N, N, 6))
        fine = copy.copy(view)
        fine.resolution = (N * FINE, N * FINE)                          # (the same sensor)
        low = high = 0
        for j in range(16):
            a, b = r.image(1, int(rng.integers(1 << 30)), adapter=fine)
            low, high = low + (a - b["H"]).float() / 16, high + b["H"].float() / 16
            del a, b
        both = tent(torch.cat((low, high), 1).view(N * FINE, N * FINE, 6))
        (out / f"{k:04d}").mkdir(exist_ok=True)
        for name, x in dict(got, clean=half(both)).items():              # (the last one says that the view is whole)
            np.save(out / f"{k:04d}/{name}.npy", x)
        print(k, f"light at {angle:.0f}, tries {tries + 1}, mean {float(both.mean()):.3f}, {time.time() - t0:.1f} s", flush=True)
    dining.end()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
