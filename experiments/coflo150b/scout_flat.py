"""scout_flat.py out.json [frames=8] [frame=6] [spp=64] [variants="as it is;unread small;unread;small"]: which patches the economy ``small`` would have to make flat.

``small=0.04`` (off by default) lets the smallest patches that hold 4 % of the area keep the flux alone. The cost map says that most of what it saves lies on
patches that the camera never reads (the chain surfaces, where it continues its path): their states are only sent on. Here the same economy is given other
patches, by a mask in the place of coflo.transport.split_states.smallest_patches (the renderer's own code is not changed):

  as it is        no patch                                  (first: the others are compared with it)
  unread small    the smallest patches, where unread
  unread          every patch that the camera does not read
  small           the smallest patches (small=0.04 itself)

For each: the stages of a frame of the motion (profile_moving.path_of(k, 60), all five groups, medians after four frames that do not count), entries, state
numbers, device memory, and at frame ``frame`` of WL150's movie the image with the trained generator, with the same camera samples in every variant: against the
image as it is (relative L2 of 8 x 8 blocks and light, whole image and the part read from the state) and against the path-traced frame. The source draws another
number of rays on a patch that is flat, so what a variant differs by holds that noise and the chains' other start points as well.

backs=0: the same on the carrier without the back sides of the two-sided meshes of more than 64 triangles (the switch of scout_coarse.py): whether the generator
that was trained on the 4,055 patches still gives its image on the 3,017 that are left (it is not trained again here)."""

import gc
import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
import coflo.rendering.first_hit as FH
from coflo.physical.interop import release_device_memory
from coflo.training.global_training import load
from coflo.transport.split_states import smallest_patches
from profile_moving import path_of
from scout_lib import blocks

GENERATOR = "C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt"
MOVIE = "C:/Projects/ReST-GI/results/coflo150/movie.npz"
P = dict(dict(frames=8, frame=6, spp=64, variants="as it is;unread small;unread;small", backs=1), **{k: v if k == "variants" else json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
wait, t0 = torch.cuda.synchronize, time.time()


def say(text):
    print(f"[{time.time() - t0:6.1f} s] {text}", flush=True)


def main():
    if not P["backs"]:                                                     # the switch of scout_coarse.py: no back sides on meshes of more than 64 triangles
        import coflo.physical.mesh_scene as MS
        really = MS.closed
        MS.closed = lambda V, F, *a, **kw: True if len(F) > 64 else really(V, F, *a, **kw)
    model, meta = load(GENERATOR)
    S = meta["settings"]
    room = dining.Room(512, 512, S["patch_size"], S["budget"], log=say).compile()
    car, movie, out, first, unread = room.carrier, np.load(MOVIE), [], None, None
    smallest, frame = smallest_patches(car, .04), int(P["frame"])
    traced, traced_one = movie["traced"][frame].astype(np.float64), movie["traced_one"][frame].astype(np.float64)
    shape = lambda x: x.float().cpu().numpy().reshape(512, 512, 3).astype(np.float64)
    for name in P["variants"].split(";"):
        mask = {"as it is": lambda: None, "small": lambda: smallest, "unread small": lambda: smallest & unread, "unread": lambda: unread.clone()}[name]()
        FH.smallest_patches = lambda carrier, share, mask=mask: mask
        torch.cuda.reset_peak_memory_stats()
        r = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=None if mask is None else .04, reconstructor=None)
        if unread is None:
            unread = r.chains.unread.clone()
        wait()
        rows, split = [], r.states.split
        for k in range(-4, int(P["frames"])):
            wait(); a = time.perf_counter()
            room.place(path_of(k, 60)); wait(); b = time.perf_counter()
            stages = r.update(); wait(); c = time.perf_counter()
            r.image(1, 1000 + max(k, 0)); wait(); d = time.perf_counter()
            if k >= 0:
                rows.append(dict(edit=1e3 * (b - a), build=1e3 * (c - b), image=1e3 * (d - c), total=1e3 * (d - a), **{n: 1e3 * s for n, s in stages.items()}))
        med = {n: float(np.median([row[n] for row in rows])) for n in rows[0]}
        one = dict(variant=name, patches_flat_by_it=0 if mask is None else int(mask.sum()), entries=int(r.coupling.rel.count), flat=len(split.flat_patches), lobed=len(split.lobed_patches),
                   numbers_incident=int(sum(len(p) * p.op.numbers for p in split.parts)), ms=med, memory_gb=torch.cuda.max_memory_reserved() / 1e9)
        room.place(path_of(frame, 48))
        r.update()
        n, image, H = max(1, int(P["spp"]) // 16), 0., 0.
        for j in range(n):
            x, info = r.image(16, 1000 * frame + j)
            image, H = image + x / n, H + info["H"] / n
        image, H = shape(image), shape(H)
        if first is None:
            first = image, H
        whole, state, path, path_state = blocks(image, first[0]), blocks(H, first[1]), blocks(image, traced), blocks(H, traced - traced_one)
        one["image"] = dict(blocks=whole[0], light=whole[1], state_blocks=state[0], state_light=state[1], traced_blocks=path[0], traced_light=path[1], traced_state_blocks=path_state[0], traced_state_light=path_state[1])
        out.append(one)
        say(f"{name}: {one['patches_flat_by_it']} patches made flat, {one['lobed']} lobed left, {one['numbers_incident'] * 49 * 12 / 2 ** 20:,.0f} MB an incident state, {one['entries']:,} entries; frame {med['total']:.0f} ms (links {med['update']:.0f}, "
            f"source {med['source']:.0f}, generator {med['generator']:.0f}, responses {med['response']:.0f}, coupling {med['coupling']:.0f}, chains {med.get('chains', 0.):.0f}; image {med['image']:.0f}), {one['memory_gb']:.1f} GB; "
            f"against the image as it is: blocks {whole[0]:.3f} %, light {whole[1]:+.3f} %, state's part {state[0]:.2f} %, {state[1]:+.2f} %; against path tracing: {path[0]:.2f} %, state's part {path_state[0]:.2f} %")
        del r
        gc.collect()
        release_device_memory()
        with open(sys.argv[1], "w", encoding="utf8") as f:
            json.dump(dict(settings=P, results=out), f, indent=1)
    dining.end()


if __name__ == "__main__":
    main()
