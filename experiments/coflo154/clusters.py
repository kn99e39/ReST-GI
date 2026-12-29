"""clusters.py: WL154: the Dining Room with a link for every two patches, and with links between clusters of patches and rays for what is near (FirstHitRenderer, clusters). Four measurements, each a run of its own.

    python clusters.py quality out.npz out.json [exact]   frames 0, 16, 32 without noise (256 samples) and frames 12, 36 at one sample, both ways; errors against --reference, with the camera's own pixel filter (a box, as WL150 to
                                                          153 measured) and with the reference's (a tent, twice as wide); jumps at the borders of patches
    python clusters.py near out.npz [exact]               near views from the camera's eye: lamps, jug, chairs: 64 samples
    python clusters.py time out.json [exact]              the time of a frame by stages, one sample a pixel, all five groups moving; what an update keeps and asks
    python clusters.py picture out.npz                    what stands as one thing for some patches of the room: of every pixel the node of the trees from which such a patch takes its light, -1 where it is found by rays

COFLO153_MODEL: the trained generator (WL150); COFLO153_REFERENCE: npz with frame_0, frame_1, frame_2 (frames 0, 16, 32 path traced). It runs with experiments/coflo150, coflo150a and coflo153 on its path."""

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
from curved import VIEWS, first_hits, gather, jumps                     # (experiments/coflo153)
from equal import errors
from profile_moving import path_of

from coflo.training.global_training import load

WAYS = {"links": False, "clusters": True}
FINE = 4                                                                # sub-pixels along an axis
wait = torch.cuda.synchronize


def made(exact):
    model, meta = load(os.environ["COFLO153_MODEL"])
    P = meta["settings"]
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
    room.place(path_of(0, 48))
    return room, lambda way: room.renderer(model, links=P["links"], rays=P["rays"], small=None if exact else .04, sky=dict(suns=4, first=8), clusters=WAYS[way], reconstructor=None)


def tent(x):
    """[H, W, 3] with the scene's pixel filter from an image of FINE x FINE sub-pixels: a pixel takes the light around it with weights that fall to zero at its neighbours' middles."""
    k = np.arange(-FINE, FINE)
    w = 1 - np.abs(k + .5) / FINE
    for axis in (0, 1):
        n = x.shape[axis] // FINE
        at = np.arange(n)[:, None] * FINE + FINE // 2 + k
        inside = (at >= 0) & (at < n * FINE)
        v = (w * inside) / (w * inside).sum(1, keepdims=True)
        x = np.moveaxis(np.einsum("pk,pk...->p...", v, np.moveaxis(x, axis, 0)[np.clip(at, 0, n * FINE - 1)]), 0, axis)
    return x


def quality(out, table, exact):
    (room, make), M, rows, pics = made(exact), np.load(os.environ["COFLO153_REFERENCE"]), {}, {}
    N, fine = 512, copy.copy(room.adapter)
    fine.resolution = (N * FINE, N * FINE)                              # (the same sensor)
    pic, names = lambda x, n=N: x.float().cpu().numpy().reshape(n, n, 3), np.array([s.shape_id for s in room.carrier.specs])
    surface, plain = room.carrier.patch_surface.cpu().numpy(), lambda x: x.reshape(N, FINE, N, FINE, 3).mean((1, 3))
    for way in WAYS:
        room.place(path_of(0, 48))
        r, rows[way] = make(way), []
        r.update(), gather(r)
        for i, k in enumerate((0, 16, 32)):
            for j in (k - 1, k):
                room.adapter.place(room.carrier, dining.placement(path_of(j, 48)), mitsuba=False)
                r.update()
            x = H = 0
            for j in range(16):
                a, b = r.image(1, 100 + j, adapter=fine)
                x, H = x + a / 16, H + b["H"] / 16
                del a, b
            x, H, y = pic(x, N * FINE).astype(np.float64), plain(pic(H, N * FINE)), M[f"frame_{i}"].astype(np.float64)
            pics[f"{way} {k}"], pics[f"{way} {k}, tent"] = plain(x).astype(np.float32), tent(x).astype(np.float32)
            rows[way].append(dict(frame=k, box=errors(plain(x), y), tent=errors(tent(x), y), jumps=jumps(H.astype(np.float64), *first_hits(r, room.adapter), surface, names, y.mean())))
        for k in (12, 36):
            for j in (k - 1, k):
                room.adapter.place(room.carrier, dining.placement(path_of(j, 48)), mitsuba=False)
                r.update()
            pics[f"{way} {k}, one sample"] = pic(r.image(1, 1000 + k)[0])
        for f in ("box", "tent"):
            print(way, f, {q: round(100 * float(np.mean([e[f][q] for e in rows[way]])), 2) for q in ("median", "blocks", "l2", "light")}, flush=True)
        print("   jumps", {k: round(100 * float(np.mean([e["jumps"][k]["rms"] for e in rows[way] if k in e["jumps"]])), 2) for k in rows[way][0]["jumps"]}, flush=True)
        del r
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(out, **pics)
    json.dump(rows, open(table, "w"), indent=1)


def near(out, exact):
    N, (room, make), pics, views = 320, made(exact), {}, {}
    ad = room.adapter
    eye, ahead, right, up = ad.pinhole()
    for n, (x, y, w) in VIEWS.items():
        d = ahead + (2 * x / 512 - 1) * right + (1 - 2 * y / 512) * up
        look = mi.ScalarTransform4f.look_at(origin=eye.tolist(), target=(eye + d).tolist(), up=[0, 1, 0])
        film = dict(type="hdrfilm", width=N, height=N, rfilter=dict(type="box"), pixel_format="rgb")
        views[n] = view = copy.copy(ad)
        view.sensor, view.resolution = mi.load_dict(dict(type="perspective", fov=float(np.degrees(2 * np.arctan(np.linalg.norm(right) * w / 512))), fov_axis="x", near_clip=.01, far_clip=1000., to_world=look, film=film)), (N, N)
    for way in WAYS:
        r = make(way)
        r.update(), gather(r)
        for n, view in views.items():
            got = [r.image(16, 100 + j, adapter=view)[1] for j in range(4)]
            for q in ("EMIT", "L1", "H"):
                pics[f"{n}: {way}, {q}"] = (sum(g[q] for g in got) / 4).float().cpu().numpy().reshape(N, N, 3)
            got = None
            if f"{n}: patches" not in pics:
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
        r, got, k, told = make(way), [], 0, []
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
            told.append({a: b for a, b in r.coupling.rel.stats.items() if isinstance(b, (int, float))})
        free = []
        for k in range(frames):
            wait()
            t = now()
            place(k), r.update(), r.image(1, 1000 + k), wait()
            free.append(1e3 * (now() - t))
        rows[way] = dict(median={n: float(np.median([x[n] for x in got])) for n in got[0]}, not_awaited=float(np.median(free)), relation={a: float(np.median([x[a] for x in told])) for a in told[0]},
                         memory_gb=torch.cuda.max_memory_reserved() / 1e9)
        print(way, {k: round(v, 2) for k, v in rows[way]["median"].items()}, round(rows[way]["not_awaited"], 2), rows[way]["relation"], flush=True)
        del r
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    json.dump(rows, open(out, "w"), indent=1)


SEEN_FROM = {"a patch of the left wall": (40, 200), "a patch of the table": (206, 304), "a patch of the floor": (256, 440)}              # the pixels (x, y) that look at them


def picture(out, exact):
    (room, make), pics = made(exact), {}
    r = make("clusters")
    r.update()
    rel, T = r.coupling.rel, r.coupling.rel.clusters.tree
    patch, _ = first_hits(r, room.adapter)
    links = rel.links[:rel.held].cpu().numpy()
    links = links[links[:, 6].view(np.float32) > 0]
    entries = rel.data[:rel.count].cpu().numpy()
    member = lambda node: T.patch[T.begin[node]:T.begin[node] + T.size[node]]
    above = rel.above.cpu().numpy()
    for name, (x, y) in SEEN_FROM.items():
        p = int(patch[y, x])
        node = np.full(room.carrier.NP, -2, np.int64)                   # no light from there
        node[np.unique(entries[entries[:, 0] // rel.NB == p, 1] // rel.NB)] = -1
        for sender in np.unique(links[np.isin(links[:, 0], above[p, above[p, :, 0] >= 0, 0]), 1]):
            node[member(sender)] = sender
        pics[f"{name}: node"], pics[f"{name}: patch"] = np.where(patch >= 0, node[np.maximum(patch, 0)], -3), np.int64(p)
    pics["patches"], pics["image"] = patch, r.image(16, 3)[0].float().cpu().numpy().reshape(512, 512, 3)
    pics["sizes"] = np.bincount(np.ceil(np.log2(np.maximum(T.size[links[:, 1]], 1))).astype(int)), np.bincount(np.ceil(np.log2(np.maximum(T.size[links[:, 0]], 1))).astype(int), minlength=1)
    pics = {k: v for k, v in pics.items() if k != "sizes"} | {"senders by size": pics["sizes"][0], "receivers by size": pics["sizes"][1]}
    np.savez_compressed(out, **pics)
    print({k: v.tolist() for k, v in pics.items() if "by size" in k})


if __name__ == "__main__":
    args = [a for a in sys.argv[2:] if a != "exact"]
    dict(quality=quality, near=near, time=times, picture=picture)[sys.argv[1]](*args, exact="exact" in sys.argv)
    print(dining.bound())
    dining.end()
