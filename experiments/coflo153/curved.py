"""curved.py: WL153: the Dining Room with the light on curved patches as before and as the links say, the patches joined at all smooth borders. Three measurements, each a run of its own.

    python curved.py quality out.npz out.json [exact]     frames 0, 16, 32 without noise (256 samples) and frames 12, 36 at one sample, both ways; errors against --reference; jumps at the borders
    python curved.py near out.npz [exact]                 near views from the camera's eye: lamps, jug, chairs: 64 samples of ours, 768 path traced, and the patches
    python curved.py time out.json [exact]                the time of a frame by stages, one sample a pixel, all five groups moving

COFLO153_MODEL: the trained generator (WL150); COFLO153_REFERENCE: npz with frame_0, frame_1, frame_2 (frames 0, 16, 32 path traced)."""

import copy
import gc
import json
import os
import sys
import time

import dining                                                           # first (experiments/coflo150)
import mitsuba as mi
import numpy as np
import torch
from equal import errors
from profile_moving import path_of

from coflo.rendering.kernel_camera import KernelCamera
from coflo.training.global_training import load

WAYS = {"before": False, "now": True}
VIEWS = {"left lamp": (203, 206, 76), "right lamp": (336, 184, 76), "jug and teapot": (266, 270, 76), "chairs": (206, 304, 96)}            # the middle of a view and its width, in pixels of the 512 x 512 image
KINDS = {"lamp shades": ("FrostedGlass",), "chairs": tuple(f"WhitePlastic_00{k:02d}" for k in range(5, 11)), "ceramics": ("Ceramic", "PaintedCeramic"), "walls, floor, table": ("Walls", "Floor", "WhiteMarble")}
wait = torch.cuda.synchronize


def made(exact):
    model, meta = load(os.environ["COFLO153_MODEL"])
    P = meta["settings"]
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
    room.place(path_of(0, 48))
    return room, lambda way: room.renderer(model, links=P["links"], rays=P["rays"], small=None if exact else .04, sky=dict(suns=4, first=8), curved=WAYS[way], reconstructor=None)


def gather(renderer, passes=32):
    """Builds until the light past the standing shapes is known from so many passes (eight in the first build: more at once do not fit beside the states that keep all directions)."""
    while renderer.points.standing.count < passes:
        renderer.update()


def first_hits(renderer, adapter):
    """The patch and the point of the surface at the middle of every pixel (-1: none, or a chain surface)."""
    car, (w, h) = renderer.carrier, adapter.resolution
    camera = KernelCamera(adapter, car, 1, 1, scene=renderer.tracer, sky=renderer.points.sky, middle=True, batch=1, material=renderer._material(), chains=renderer.chains)
    _, rec = camera.trace_first()
    patch, point = torch.full((w * h,), -1, dtype=torch.int64, device="cuda"), torch.zeros((w * h, 3), device="cuda")
    patch[rec["pixel"]], point[rec["pixel"]] = rec["address"][1], rec["point"].float()
    return patch.view(h, w).cpu().numpy(), point.view(h, w, 3).cpu().numpy()


def jumps(H, patch, point, surface, names, mean):
    """How much the light of the state (H) changes from a pixel to the next where the two lie on two patches of one surface, side by side on it, beyond how it changes inside of the two patches: root mean square and 90th percentile, as shares of ``mean``, by kinds."""
    g, out = H.mean(2) / mean, {}
    for di, dj in ((1, 0), (0, 1)):
        at = lambda x, k: x[1 + k * di if di else 0:x.shape[0] - 2 + k * di if di else None, 1 + k * dj if dj else 0:x.shape[1] - 2 + k * dj if dj else None]
        p, x, v = [at(patch, k) for k in (-1, 0, 1, 2)], [at(point, k) for k in (-1, 0, 1, 2)], [at(g, k) for k in (-1, 0, 1, 2)]
        step = [np.linalg.norm(b - a, axis=2) for a, b in zip(x[:-1], x[1:])]
        on = (p[0] == p[1]) & (p[2] == p[3]) & (p[1] != p[2]) & (p[1] >= 0) & (p[2] >= 0)
        on &= (surface[np.maximum(p[1], 0)] == surface[np.maximum(p[2], 0)]) & (step[1] < 1.6 * np.maximum(step[0], step[2]))          # (no edge of the object as it is seen lies between)
        jump = (v[2] - v[1]) - .5 * ((v[1] - v[0]) + (v[3] - v[2]))
        for k, w in KINDS.items():
            some = on & np.array([str(n).startswith(w) for n in names])[surface[np.maximum(p[1], 0)]]
            out.setdefault(k, []).append(np.abs(jump[some]))
    return {k: dict(pairs=int(sum(map(len, v))), rms=float(np.sqrt((np.concatenate(v) ** 2).mean())), p90=float(np.percentile(np.concatenate(v), 90))) for k, v in out.items() if sum(map(len, v))}


def quality(out, table, exact):
    (room, make), M, rows, pics = made(exact), np.load(os.environ["COFLO153_REFERENCE"]), {}, {}
    pic, names = lambda x: x.float().cpu().numpy().reshape(512, 512, 3), np.array([s.shape_id for s in room.carrier.specs])
    surface = room.carrier.patch_surface.cpu().numpy()
    for way in WAYS:
        room.place(path_of(0, 48))
        r, rows[way] = make(way), []
        r.update(), gather(r)
        for i, k in enumerate((0, 16, 32)):
            for j in (k - 1, k):
                room.adapter.place(room.carrier, dining.placement(path_of(j, 48)), mitsuba=False)
                r.update()
            got, y = [r.image(16, 100 + j) for j in range(16)], M[f"frame_{i}"].astype(np.float64)
            x, H = pic(sum(g[0] for g in got) / 16), pic(sum(g[1]["H"] for g in got) / 16)
            pics[f"{way} {k}"], got = x, None                           # (the parts of sixteen images are half a gigabyte)
            rows[way].append(dict(frame=k, **errors(x.astype(np.float64), y), jumps=jumps(H.astype(np.float64), *first_hits(r, room.adapter), surface, names, y.mean())))
        for k in (12, 36):
            for j in (k - 1, k):
                room.adapter.place(room.carrier, dining.placement(path_of(j, 48)), mitsuba=False)
                r.update()
            pics[f"{way} {k}, one sample"] = pic(r.image(1, 1000 + k)[0])
        print(way, {q: round(100 * float(np.mean([e[q] for e in rows[way]])), 2) for q in ("median", "blocks", "l2", "light")}, {k: [round(100 * e["jumps"][k]["rms"], 2) for e in rows[way] if k in e["jumps"]] for k in KINDS}, flush=True)
        del r
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(out, **pics)
    json.dump(rows, open(table, "w"), indent=1)


def near(out, exact):
    N, (room, make), pics = 320, made(exact), {}
    ad, car = room.adapter, room.carrier
    eye, ahead, right, up = ad.pinhole()
    views = {}
    for n, (x, y, w) in VIEWS.items():
        d = ahead + (2 * x / 512 - 1) * right + (1 - 2 * y / 512) * up
        look = mi.ScalarTransform4f.look_at(origin=eye.tolist(), target=(eye + d).tolist(), up=[0, 1, 0])
        film = dict(type="hdrfilm", width=N, height=N, rfilter=dict(type="box"), pixel_format="rgb")
        view = copy.copy(ad)
        view.sensor, view.resolution = mi.load_dict(dict(type="perspective", fov=float(np.degrees(2 * np.arctan(np.linalg.norm(right) * w / 512))), fov_axis="x", near_clip=.01, far_clip=1000., to_world=look, film=film)), (N, N)
        views[n] = view
        integrator = mi.load_dict(dict(type="path", max_depth=8, rr_depth=100))
        pics[f"{n}: path traced"] = (sum(np.asarray(mi.render(ad.mitsuba_scene, integrator=integrator, sensor=view.sensor, spp=64, seed=50 + k), np.float64) for k in range(12)) / 12).astype(np.float32)
    for way in WAYS:
        r = make(way)
        r.update(), gather(r)
        for n, view in views.items():
            got = [r.image(16, 100 + j, adapter=view)[1] for j in range(4)]
            for q in ("EMIT", "L1", "H"):
                pics[f"{n}: {way}, {q}"] = (sum(g[q] for g in got) / 4).float().cpu().numpy().reshape(N, N, 3)
            got = None
            pics[f"{n}: {way}, one sample"] = r.image(1, 7, adapter=view)[0].float().cpu().numpy().reshape(N, N, 3)
            if way == "before":
                pics[f"{n}: patches"] = first_hits(r, view)[0]
        del r
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(out, **pics)


def times(out, exact, frames=40):
    (room, make), now, rows = made(exact), time.perf_counter, {}
    place = lambda k: room.adapter.place(room.carrier, dining.placement(path_of(k, frames)), mitsuba=False)
    for way in WAYS:
        room.place(path_of(0, 48))                                      # (Mitsuba's scene too: a new renderer asks it for rays)
        r, got, k = make(way), [], 0
        while k < 8 or r.points.standing.count < r.points.standing.passes:      # (until the light past the standing shapes is gathered)
            place(k), r.update(), r.image(1, 5)
            k += 1
        for k in range(frames):
            wait()
            t = [now()]
            place(k), wait(), t.append(now())
            s = r.update()
            wait(), t.append(now()), r.image(1, 1000 + k), wait(), t.append(now())
            got.append(dict(edit=1e3 * (t[1] - t[0]), image=1e3 * (t[3] - t[2]), total=1e3 * (t[3] - t[0]), **{n: 1e3 * x for n, x in s.items()}))
        free = []
        for k in range(frames):
            wait()
            t = now()
            place(k), r.update(), r.image(1, 1000 + k), wait()
            free.append(1e3 * (now() - t))
        rows[way] = dict(median={n: float(np.median([x[n] for x in got])) for n in got[0]}, not_awaited=float(np.median(free)), entries=int(r.coupling.rel.count), memory_gb=torch.cuda.max_memory_reserved() / 1e9)
        print(way, {k: round(v, 2) for k, v in rows[way]["median"].items()}, round(rows[way]["not_awaited"], 2), flush=True)
        del r
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    args = [a for a in sys.argv[2:] if a != "exact"]
    dict(quality=quality, near=near, time=times)[sys.argv[1]](*args, exact="exact" in sys.argv)
    print(dining.bound())
    dining.end()
