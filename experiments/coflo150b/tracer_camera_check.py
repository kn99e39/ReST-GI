"""tracer_camera_check.py <generator.pt> <out folder> [accuracy] [time] [--frames K ..] [--passes N] [--small X] [--reads N] [--traced movie.npz]: the camera's first-hit pass as a kernel
(coflo.rendering.kernel_camera) in the Dining Room, against the camera that goes through Dr.Jit (TransportCamera as the tree of dining.sh holds it: the reference), both on the same held
state of the trained generator, made as movie.py makes it.

    accuracy    at the frames path_of(k, 48) (default k = 0, 16, 32), both cameras with --passes passes (16) of 16 samples a pixel: EMIT, L1 and H apart: the ratio of the image means with
                its standard error, the relative L2 of 8 x 8 blocks beside what the noise of the two cameras alone gives (from the scatter of the passes), the rms of the blocks' differences
                in their standard errors (1: noise alone), and a picture; then both images against the path-traced frame of WL150 (results/coflo150/movie.npz: blocks and light, as report.l2)
    time        on moving frames, for 1 and 16 samples a pixel: the pass (trace_first) and the read of both cameras, every step awaited, medians; of the kernel camera also its launches
                alone, what follows them, and the largest single launch. --reads: samples a pixel that leave a record (default: all), for both cameras

--small: the economy of FirstHitRenderer (the state's; the camera pass does not know it). Writes <out>/accuracy[_small].json, time[_small].json, frame<k>_<part>.png. Run through
results/coflo150a/dining.sh."""
import argparse
import json
import time
from pathlib import Path

import dining                                                           # first
import mitsuba as mi
import numpy as np
import torch
from coflo.physical import scene_kernel as sk
from coflo.rendering import kernel_camera as kc
from coflo.rendering.transport_camera import TransportCamera
from coflo.training.global_training import load
from profile_moving import path_of

ap = argparse.ArgumentParser()
ap.add_argument("generator")
ap.add_argument("out")
ap.add_argument("parts", nargs="*")
ap.add_argument("--frames", type=int, nargs="*", default=(0, 16, 32))
ap.add_argument("--passes", type=int, default=16)
ap.add_argument("--small", type=float, default=None)
ap.add_argument("--reads", type=int, default=None)
ap.add_argument("--repeats", type=int, default=9)
ap.add_argument("--traced", default=str(Path(__file__).resolve().parents[2] / "results" / "coflo150" / "movie.npz"), help="the path-traced frames of WL150 (movie.py)")
a = ap.parse_args()
parts, out, wait = set(a.parts) or {"accuracy", "time"}, Path(a.out), torch.cuda.synchronize
out.mkdir(parents=True, exist_ok=True)
tag = "" if a.small is None else "_small"
SIZE, PARTS = 512, ("EMIT", "L1", "H")

t0 = time.time()
model, meta = load(a.generator)
P = meta["settings"]
room = dining.Room(SIZE, SIZE, P["patch_size"], P["budget"], log=lambda s: None).compile()
renderer = room.renderer(model, links=P["links"], rays=P["rays"], factors=.1, small=a.small)
adapter, car = room.adapter, room.carrier
scale = getattr(renderer.spatial, "group_scale", None)
material = getattr(getattr(scale, "__self__", scale), "at_hit", None) if renderer.read is not None else None
ok, why = kc.supported(adapter, car, material)
print(f"room and renderer after {time.time() - t0:.1f} s; the kernel camera is supported: {ok} {why}", flush=True)
if not ok:
    dining.end(1)
scene = sk.KernelScene(adapter, car, loose=sorted({name for names, _, _ in dining.moves() for name in names}))
launched = {}
gather = kc.KernelCamera._gather


def marked(self, *args, **kw):
    wait()
    launched["at"] = time.perf_counter()
    return gather(self, *args, **kw)


def cameras(spp, seed):
    """The two cameras of a frame, as FirstHitRenderer.image makes its own."""
    chains = renderer.chains if renderer._with_chains else None
    return dict(kernel=lambda: kc.KernelCamera(adapter, car, spp, seed, scene=scene, material=material, chains=chains),
                drjit=lambda: TransportCamera(adapter, car, spp, seed, batch=spp, material=material, chains=chains))


def place(v):
    room.place(v)
    renderer.update()
    wait()


def l2(x, y):
    """Relative L2 of pixels and of 8 x 8 blocks, both images cut at the reference's 99.9th percentile, and the light: experiments/coflo150/report.py, l2."""
    c = np.percentile(y, 99.9)
    p, q = np.minimum(x, c), np.minimum(y, c)
    block = lambda z: z.reshape(z.shape[0] // 8, 8, z.shape[1] // 8, 8, 3).mean((1, 3))
    f = lambda p, q: float(100 * np.sqrt(((p - q) ** 2).mean()) / q.mean())
    return dict(pixels=f(p, q), blocks=f(block(p), block(q)), light=float(100 * (x.mean() / y.mean() - 1)))


def blocks(x):
    """[pixels, 3] -> the means of 8 x 8 blocks [64, 64, 3]."""
    return x.reshape(SIZE // 8, 8, SIZE // 8, 8, 3).mean((1, 3))


def picture(path, ours, theirs, gain=8.):
    """kernel | Dr.Jit | their difference of pixels | of 8 x 8 blocks; the differences x gain around grey, one scale for every picture."""
    image = lambda x: x.reshape(SIZE, SIZE, 3).float().cpu().numpy()
    coarse = (blocks(ours) - blocks(theirs)).repeat_interleave(8, 0).repeat_interleave(8, 1)
    row = np.concatenate((image(ours), image(theirs), .5 + gain * image(ours - theirs), .5 + gain * coarse.float().cpu().numpy()), 1)
    mi.util.write_bitmap(str(path), np.clip(row, 0., 1.).astype(np.float32))


if "accuracy" in parts:
    old = np.load(a.traced)
    said = dict(passes=a.passes, samples=16, small=a.small, frames={})
    for k in a.frames:
        v = path_of(k, 48)
        place(v)
        got = {}
        for name in ("kernel", "drjit"):
            sums, each, records, t1 = {p: 0. for p in PARTS}, {p: [] for p in PARTS}, 0, time.time()
            for j in range(a.passes):
                camera = cameras(16, 1000 * k + j)[name]()
                base, rec = camera.trace_first(reads=a.reads)
                base["H"] = camera.read(rec, renderer.state)
                records += len(rec["pixel"])
                for p in PARTS:
                    sums[p] = sums[p] + base[p] / a.passes
                    each[p].append(torch.cat((blocks(base[p]).reshape(-1), base[p].mean().reshape(1))))         # the blocks of a pass, and its image mean
                del base, rec, camera
            wait()
            got[name] = dict(mean=sums, each={p: torch.stack(x) for p, x in each.items()}, records=records, seconds=time.time() - t1)
        frame = dict(v=v, records=dict(kernel=got["kernel"]["records"], drjit=got["drjit"]["records"]), seconds=dict(kernel=got["kernel"]["seconds"], drjit=got["drjit"]["seconds"]))
        print(f"frame {k}: records kernel {got['kernel']['records']}, Dr.Jit {got['drjit']['records']} (ratio {got['kernel']['records'] / got['drjit']['records']:.5f}); "
              f"{a.passes} passes took {got['kernel']['seconds']:.1f} s and {got['drjit']['seconds']:.1f} s", flush=True)
        for p in PARTS:
            x, y = got["kernel"]["each"][p], got["drjit"]["each"][p]
            se = (x.var(0) / a.passes + y.var(0) / a.passes).sqrt()
            d = x.mean(0) - y.mean(0)
            level = float(y.mean(0)[:-1].mean())
            noise = float(100 * (se[:-1] ** 2).mean().sqrt() / level)
            seen = se[:-1] > 0
            frame[p] = dict(mean_kernel=float(x.mean(0)[-1]), mean_drjit=float(y.mean(0)[-1]), ratio=float(x.mean(0)[-1] / y.mean(0)[-1]), ratio_error=float(se[-1] / y.mean(0)[-1]),
                            z=float(d[-1] / se[-1].clamp_min(1e-30)), blocks=float(100 * (d[:-1] ** 2).mean().sqrt() / level), blocks_noise=noise,
                            blocks_z=float(((d[:-1][seen] / se[:-1][seen]) ** 2).mean().sqrt()), blocks_over_4=float(((d[:-1][seen] / se[:-1][seen]).abs() > 4).double().mean()))
            f = frame[p]
            print(f"  {p:4s} mean kernel {f['mean_kernel']:.6f}, Dr.Jit {f['mean_drjit']:.6f}: ratio {f['ratio']:.5f} +- {f['ratio_error']:.5f} (z {f['z']:+.2f}); 8 x 8 blocks: relative L2 {f['blocks']:.3f} %, "
                  f"the noise of the two alone {f['blocks_noise']:.3f} %; rms of the blocks' differences in standard errors {f['blocks_z']:.3f}, share above 4: {f['blocks_over_4']:.5f}", flush=True)
            picture(out / f"frame{k}_{p}{tag}.png", got["kernel"]["mean"][p], got["drjit"]["mean"][p])
        i = int(np.argmin(np.abs(old["v"] - np.array(v)).sum(1)))
        assert np.allclose(old["v"][i], v), "the frame is not among the path-traced ones"
        traced, one = old["traced"][i].astype(np.float64), old["traced_one"][i].astype(np.float64)
        for name in ("kernel", "drjit"):
            m = got[name]["mean"]
            whole, own = (x.reshape(SIZE, SIZE, 3).cpu().numpy() for x in (m["EMIT"] + m["L1"] + m["H"], m["EMIT"] + m["L1"]))
            frame[f"traced_{name}"] = dict(whole=l2(whole, traced), camera=l2(own, one), state=l2(whole - own, traced - one))
            f = frame[f"traced_{name}"]
            print(f"  against path tracing, {name:6s}: whole image blocks {f['whole']['blocks']:.2f} %, light {f['whole']['light']:+.2f} %; the camera's part against one scattering event: blocks "
                  f"{f['camera']['blocks']:.2f} %, light {f['camera']['light']:+.2f} %; the state's part: blocks {f['state']['blocks']:.2f} %, light {f['state']['light']:+.2f} %", flush=True)
        said["frames"][k] = frame
        del got
    (out / f"accuracy{tag}.json").write_text(json.dumps(said, indent=1), encoding="utf8")

if "time" in parts:
    kc.KernelCamera._gather = marked
    said, WARM = dict(small=a.small, reads=a.reads, repeats=a.repeats, spp={}), 3
    for spp in (1, 16):
        took = dict(kernel=dict(trace=[], launches=[], after=[], read=[]), drjit=dict(trace=[], read=[]), update=[])
        records = {}
        for r in range(WARM + a.repeats):
            wait(); t1 = time.perf_counter()
            place(path_of(r, 40))
            took["update"].append(time.perf_counter() - t1)
            for name in ("kernel", "drjit"):
                wait(); t1 = time.perf_counter()
                camera = cameras(spp, 77 * r + spp)[name]()
                base, rec = camera.trace_first(reads=a.reads)
                wait(); t2 = time.perf_counter()
                H = camera.read(rec, renderer.state)
                image = base["EMIT"] + base["L1"] + H
                wait(); t3 = time.perf_counter()
                took[name]["trace"].append(t2 - t1), took[name]["read"].append(t3 - t2)
                if name == "kernel":
                    took[name]["launches"].append(launched["at"] - t1), took[name]["after"].append(t2 - launched["at"])
                records[name] = len(rec["pixel"])
                del base, rec, H, image, camera
        ms = lambda x: float(1e3 * np.median(x[WARM:]))
        said["spp"][spp] = dict(records=records, update=ms(took["update"]), **{name: {k: ms(x) for k, x in took[name].items()} for name in ("kernel", "drjit")})
        s = said["spp"][spp]
        print(f"{spp} sample(s) a pixel, {records['kernel']} / {records['drjit']} records, medians of {a.repeats} moving frames (ms): kernel camera pass {s['kernel']['trace']:.2f} "
              f"(launches {s['kernel']['launches']:.2f}, after them {s['kernel']['after']:.2f}), read {s['kernel']['read']:.2f}; Dr.Jit camera pass {s['drjit']['trace']:.2f}, read {s['drjit']['read']:.2f}; "
              f"the state's update {s['update']:.1f}", flush=True)
    # the largest single launch: the samples of a launch are bounded by LAUNCH
    camera = kc.KernelCamera(adapter, car, 16, 5, scene=scene, material=material, chains=renderer.chains if renderer._with_chains else None)
    said["launch"] = dict(samples=camera.batch * min(camera.pixels, kc.LAUNCH), batch=camera.batch, launches_of_16=-(-16 // camera.batch) * -(-camera.pixels // kc.LAUNCH))
    said["launch"]["ms"] = said["spp"][16]["kernel"]["launches"] / said["launch"]["launches_of_16"]
    print(f"a launch takes {said['launch']['samples']} samples at most ({camera.batch} a pixel): {said['launch']['launches_of_16']} launches for 16 samples a pixel, {said['launch']['ms']:.1f} ms each", flush=True)
    (out / f"time{tag}.json").write_text(json.dumps(said, indent=1), encoding="utf8")
print(dining.bound(), flush=True)
dining.end()
