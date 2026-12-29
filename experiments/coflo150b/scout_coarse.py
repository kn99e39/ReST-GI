"""scout_coarse.py out.json [patch=0.8 | [1.2,1.6]] [small=0.04] [variants="base;eps=3;small=0.04,max_level=3;eps_r=8"] [frames=10] [taught=6 | null] [spp=64]: what a frame of the moving Dining Room
costs at another patch size or with other settings of the link relation, one setting changed at a time, and what that does to the image.

Cost: an untrained Global generator of the trained one's form (weights do not change the cost) through the first frames of profile_moving's motion, all five groups
moving, every stage awaited, medians after four frames that do not count: the stages of the state build, the camera pass, the entries, the device memory. The
first variant should be ``base``: the settings of WL150 (patch size .8: the baseline of this session).

Image: the part that needs no generator. With the taught state in the generator's place (experiments/coflo150/teach.py Taught: the explicit composition of all
orders with the same responses and the same coupling) frame ``taught`` of WL150's movie is rendered and compared with its path-traced frame: relative L2 of
8 x 8 blocks and light, of the whole image and of the part read from the state. A coarser setting that changes these numbers changes what a generator would be
taught; what a trained generator then adds to the error is not measured here.

backs=0: an upper bound of what the back sides of the two-sided meshes cost. The carrier gives the back side of a two-sided mesh patches when the mesh is not
closed; here every mesh of more than 64 triangles is taken as closed, so only the two-sided sheets of a few triangles keep their back sides. This is a switch
of the measurement (it names no shape or material, but it is not a rule either: a first hit on a back side that is really open then finds no patch)."""

import gc
import json
import sys
import time

import dining                                                           # first
import numpy as np
import teach
import torch
from coflo.physical.interop import release_device_memory
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of
from scout_lib import blocks

MOVIE = "C:/Projects/ReST-GI/results/coflo150/movie.npz"
LINKS = dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1)
P = dict(dict(patch=.8, small=None, variants="base", frames=10, taught=6, spp=64, backs=1), **{k: v if k == "variants" else json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
wait, t0 = torch.cuda.synchronize, time.time()


def say(text):
    print(f"[{time.time() - t0:6.1f} s] {text}", flush=True)


def main():
    out = []
    if not P["backs"]:                                                     # a switch of this measurement, not a rule: see the module text
        import coflo.physical.mesh_scene as MS
        really = MS.closed
        MS.closed = lambda V, F, *a, **kw: True if len(F) > 64 else really(V, F, *a, **kw)
    for patch in (P["patch"] if isinstance(P["patch"], list) else [P["patch"]]):
        room = dining.Room(512, 512, float(patch), None, log=say).compile()
        area = room.carrier.patch_area
        say(f"patch size {patch}: {room.carrier.NP} patches, areas: median {float(area.median()):.4f}, mean {float(area.mean()):.4f}; under a sixteenth / a hundredth of the nominal patch: "
            f"{int((area < patch ** 2 / 16).sum())} / {int((area < .01 * patch ** 2).sum())}")
        one_room(room, float(patch), out)
        del room, area
        gc.collect()
        release_device_memory()
    dining.end()


def one_room(room, patch, out):
    car, movie = room.carrier, np.load(MOVIE)
    for text in P["variants"].split(";"):
        links = dict(LINKS, **({} if text == "base" else {k: json.loads(v) for k, v in (s.split("=", 1) for s in text.split(","))}))
        small = links.pop("small", P["small"])                             # (a variant may name the arm)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(1)
        t = time.time()
        r = room.renderer(GlobalGenerator(octaves=10, by_place=True).to("cuda").eval(), links=links, rays=16, factors=.1, small=small, reconstructor=None)
        wait()
        made, rows, split = time.time() - t, [], r.states.split
        for k in range(-4, int(P["frames"])):
            wait(); a = time.perf_counter()
            room.place(path_of(k, 60)); wait(); b = time.perf_counter()
            stages = r.update(); wait(); c = time.perf_counter()
            _, info = r.image(1, 1000 + max(k, 0)); wait(); d = time.perf_counter()
            if k >= 0:
                rows.append(dict(edit=1e3 * (b - a), build=1e3 * (c - b), image=1e3 * (d - c), total=1e3 * (d - a), **{n: 1e3 * s for n, s in stages.items()}, **{"camera " + n: 1e3 * s for n, s in info["seconds"].items()}))
        med = {n: float(np.median([row[n] for row in rows])) for n in rows[0]}
        one = dict(variant=text, patch=patch, small=small, links=links, patches=int(car.NP), entries=int(r.coupling.rel.count), leaves=int(r.coupling.rel.stats["leaves"]), flat=len(split.flat_patches), lobed=len(split.lobed_patches),
                   numbers_incident=int(sum(len(p) * p.op.numbers for p in split.parts)), chains=len(r.chains.patches), made_seconds=made, ms=med, memory_gb=torch.cuda.max_memory_reserved() / 1e9)
        T = None
        if P["taught"] is not None:
            frame, T = int(P["taught"]), teach.Taught(8)
            r.factors, T.renderer, r.state = T, r, None
            gc.collect()
            release_device_memory()
            room.place(path_of(frame, 48)); wait(); a = time.perf_counter()
            r.update(); wait()
            one["taught_build_ms"] = 1e3 * (time.perf_counter() - a)
            n, image, own = max(1, int(P["spp"]) // 16), 0., 0.
            for j in range(n):
                x, info = r.image(16, 1000 * frame + j)
                image, own = image + x / n, own + (info["EMIT"] + info["L1"]) / n
            shape = lambda x: x.float().cpu().numpy().reshape(512, 512, 3).astype(np.float64)
            image, own, traced, traced_one = shape(image), shape(own), movie["traced"][frame].astype(np.float64), movie["traced_one"][frame].astype(np.float64)
            whole, state = blocks(image, traced), blocks(image - own, traced - traced_one)
            one["taught"] = dict(frame=frame, blocks=whole[0], light=whole[1], state_blocks=state[0], state_light=state[1], mean=float(image.mean()), state_mean=float((image - own).mean()))
            np.save(sys.argv[1].replace(".json", f"_{len(out)}.npy"), image.astype(np.float32))
        out.append(one)
        say(f"patch {patch}, {text}: {one['entries']:,} entries, made in {made:.1f} s; frame {med['total']:.0f} ms (build {med['build']:.0f}: links {med['update']:.0f}, source {med['source']:.0f}, generator {med['generator']:.0f}, responses {med['response']:.0f}, "
            f"coupling {med['coupling']:.0f}, chains {med.get('chains', 0.):.0f}; image {med['image']:.0f}), {one['memory_gb']:.1f} GB" + (f"; taught image against path tracing: blocks {one['taught']['blocks']:.2f} %, light {one['taught']['light']:+.2f} %, "
                                                                                                                                            f"state's part {one['taught']['state_blocks']:.2f} %, {one['taught']['state_light']:+.2f} %" if "taught" in one else ""))
        del r, T
        gc.collect()
        release_device_memory()
        say(f"held on the device after it: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB")
        with open(sys.argv[1], "w", encoding="utf8") as f:                  # after every variant: a later one may not fit
            json.dump(dict(settings=P, results=out), f, indent=1)


if __name__ == "__main__":
    main()
