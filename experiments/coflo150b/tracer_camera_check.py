"""tracer_camera_check.py <generator.pt> <out folder> [accuracy] [time] [--frames K ..] [--passes N] [--small X] [--reads N] [--traced movie.npz]: the camera's first-hit pass as a kernel
(coflo.rendering.kernel_camera) in the Dining Room, against the camera that goes through Dr.Jit (TransportCamera as the tree of dining.sh holds it: the reference), both on the same held
state of the trained generator, made as movie.py makes it.

    accuracy    at the frames path_of(k, 48) (default k = 0, 16, 32), both cameras with --passes passes (16) of 16 samples a pixel: the read records by surface (counts, mean weights), the
                kernel's addresses against the carrier's own, the pixels where the two cameras read other surfaces (two surfaces in one place); EMIT, L1 and H apart: the ratio of the image
                means with its standard error, the relative L2 of 8 x 8 blocks beside what the noise of the two cameras alone gives (from the scatter of the passes), the rms of the blocks'
                differences in their standard errors (1.07: noise alone; beside it the same between the even and the odd passes of one camera, and all of it again without the blocks where
                the cameras read other surfaces), and a picture (kernel | Dr.Jit | difference of pixels x 8 | of blocks x 8); then both images against the path-traced frame of WL150
                (results/coflo150/movie.npz: blocks and light, as report.l2)
    time        on moving frames, for 1 and 16 samples a pixel: the pass (trace_first) and the read of both cameras, every step awaited, medians; of the kernel camera also its launches
                alone, what follows them, and the largest single launch. --reads: samples a pixel that leave a record (default: all), for both cameras. The cameras take the first place
                after the state's update in turn, frame by frame (what comes first there takes longer, the read above all), and the medians of either place are told apart

--small: the economy of FirstHitRenderer (the state's; the camera pass does not know it). Writes <out>/accuracy[_small].json, accuracy[_small]_blocks.npz, time[_small].json,
frame<k>_<part>[_small].png. Run through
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
renderer = room.renderer(model, links=P["links"], rays=P["rays"], factors=.1, small=a.small, reconstructor=None)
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
    mi.util.write_bitmap(str(path), np.clip(row, 0., 1.).astype(np.float32), write_async=False)


if "accuracy" in parts:
    old = np.load(a.traced)
    said, kept, cleared, S = dict(passes=a.passes, samples=16, small=a.small, frames={}), {}, {}, len(car.specs)
    for k in a.frames:
        v = path_of(k, 48)
        place(v)
        got = {}
        for name in ("kernel", "drjit"):
            sums, each, records, t1 = {p: 0. for p in PARTS}, {p: [] for p in PARTS}, 0, time.time()
            count, weight = torch.zeros(len(car.specs), dtype=torch.long, device="cuda"), torch.zeros(len(car.specs), dtype=torch.float64, device="cuda")
            for j in range(a.passes):
                camera = cameras(16, 1000 * k + j)[name]()
                base, rec = camera.trace_first(reads=a.reads)
                base["H"] = camera.read(rec, renderer.state)
                records += len(rec["pixel"])
                count += torch.bincount(rec["surface"], minlength=len(car.specs))
                weight.index_add_(0, rec["surface"], rec["weight"].double().mean(1))
                if j == 0:                                                          # of every pixel, the records by surface
                    read = torch.bincount(rec["pixel"] * S + rec["surface"], minlength=SIZE * SIZE * S).view(SIZE * SIZE, S)
                if name == "kernel" and j == 0:                                     # the addresses that the kernel wrote, against the carrier's own of the recorded points
                    rows = slice(0, 400000)
                    patch, bins, q, _ = car.address(rec["surface"][rows], rec["point"][rows].double(), rec["direction"][rows].double(), rec["prim"][rows])
                    _, patch_k, bins_k, q_k = rec["address"]
                    same = (patch == patch_k[rows]) & (bins == bins_k[rows])
                    address = dict(rows=len(patch), same=float(same.double().mean()), q=float((q - q_k[rows])[same].abs().max()), finite=bool(torch.isfinite(q_k).all()), left=camera.left,
                                   scale=float(rec["material"][1].min()) if rec["material"] is not None else None)
                for p in PARTS:
                    sums[p] = sums[p] + base[p] / a.passes
                    each[p].append(torch.cat((blocks(base[p]).reshape(-1), base[p].mean().reshape(1))))         # the blocks of a pass, and its image mean
                del base, rec, camera
            wait()
            got[name] = dict(mean=sums, each={p: torch.stack(x) for p, x in each.items()}, records=records, seconds=time.time() - t1, count=count, weight=weight, read=read)
        frame = dict(v=v, records=dict(kernel=got["kernel"]["records"], drjit=got["drjit"]["records"]), seconds=dict(kernel=got["kernel"]["seconds"], drjit=got["drjit"]["seconds"]))
        print(f"frame {k}: records kernel {got['kernel']['records']}, Dr.Jit {got['drjit']['records']} (ratio {got['kernel']['records'] / got['drjit']['records']:.5f}); "
              f"{a.passes} passes took {got['kernel']['seconds']:.1f} s and {got['drjit']['seconds']:.1f} s", flush=True)
        n, m = got["kernel"]["count"].double(), got["drjit"]["count"].double()
        large = torch.nonzero(torch.minimum(n, m) > 20000)[:, 0]
        off = (n[large] / m[large] - 1).abs()
        mean = (got["kernel"]["weight"][large] / n[large] - got["drjit"]["weight"][large] / m[large]).abs()
        frame["records_by_surface"] = dict(surfaces=len(large), count=float(off.max()), count_at=adapter.specs[int(large[off.argmax()])].shape_id, weight=float(mean.max()),
                                           weight_at=adapter.specs[int(large[mean.argmax()])].shape_id, only_kernel=int(((n > 0) & (m == 0)).sum()), only_drjit=int(((m > 0) & (n == 0)).sum()))
        frame["address"] = address
        r = frame["records_by_surface"]
        print(f"  records by surface, the {r['surfaces']} surfaces with more than 20,000: the counts differ by {100 * r['count']:.2f} % at most ({r['count_at']}), the mean weights by {r['weight']:.4f} at most "
              f"({r['weight_at']}); surfaces with records of one camera alone: {r['only_kernel']} / {r['only_drjit']}", flush=True)
        print(f"  the kernel's addresses of {address['rows']} records against the carrier's of the recorded points: same patch and bin {100 * address['same']:.4f} %, q within {address['q']:.1e} there; "
              f"all finite: {address['finite']}; left to the carrier: {address['left']}", flush=True)
        # pixels where the two cameras read other surfaces (more than half of the 16 records of a pass): two surfaces in one place, of which a ray tracer names either
        ours, theirs = got["kernel"]["read"].double(), got["drjit"]["read"].double()
        other = (ours.sum(1) > 0) & (theirs.sum(1) > 0) & (.5 * (ours / ours.sum(1, keepdim=True).clamp_min(1) - theirs / theirs.sum(1, keepdim=True).clamp_min(1)).abs().sum(1) > .5)
        pairs = {}
        for pair in zip(ours[other].argmax(1).tolist(), theirs[other].argmax(1).tolist()):
            pair = tuple(adapter.specs[i].shape_id for i in pair)
            pairs[pair] = pairs.get(pair, 0) + 1
        clear = ~(other.view(SIZE // 8, 8, SIZE // 8, 8).any(3).any(1))[..., None].expand(-1, -1, 3).reshape(-1)        # the blocks without such a pixel, by colour
        cleared[k] = clear.cpu().numpy()
        frame["other_surface"] = dict(pixels=int(other.sum()), blocks=int((~clear).sum()) // 3, pairs=sorted(((n, *pair) for pair, n in pairs.items()), reverse=True)[:6])
        print(f"  pixels where the cameras read other surfaces: {int(other.sum())} in {int((~clear).sum()) // 3} blocks; (kernel, Dr.Jit): "
              + ", ".join(f"{mine} / {its}: {n}" for n, mine, its in frame["other_surface"]["pairs"]), flush=True)
        for p in PARTS:
            x, y = got["kernel"]["each"][p], got["drjit"]["each"][p]
            se = (x.var(0) / a.passes + y.var(0) / a.passes).sqrt()
            d = x.mean(0) - y.mean(0)
            level = float(y.mean(0)[:-1].mean())
            noise = float(100 * (se[:-1] ** 2).mean().sqrt() / level)
            seen = se[:-1] > 0
            half = lambda z: float(((((z[0::2].mean(0) - z[1::2].mean(0)) / (z[0::2].var(0) / len(z[0::2]) + z[1::2].var(0) / len(z[1::2])).sqrt().clamp_min(1e-30))[:-1][seen]) ** 2).mean().sqrt())
            rest = seen & clear
            frame[p] = dict(mean_kernel=float(x.mean(0)[-1]), mean_drjit=float(y.mean(0)[-1]), ratio=float(x.mean(0)[-1] / y.mean(0)[-1]), ratio_error=float(se[-1] / y.mean(0)[-1]),
                            z=float(d[-1] / se[-1].clamp_min(1e-30)), blocks=float(100 * (d[:-1] ** 2).mean().sqrt() / level), blocks_noise=noise,
                            blocks_z=float(((d[:-1][seen] / se[:-1][seen]) ** 2).mean().sqrt()), blocks_over_4=float(((d[:-1][seen] / se[:-1][seen]).abs() > 4).double().mean()),
                            halves_kernel=half(x), halves_drjit=half(y), clear_blocks=float(100 * (d[:-1][clear] ** 2).mean().sqrt() / level),
                            clear_noise=float(100 * (se[:-1][clear] ** 2).mean().sqrt() / level), clear_z=float(((d[:-1][rest] / se[:-1][rest]) ** 2).mean().sqrt()))
            kept[f"{k}_{p}"] = torch.stack((x.mean(0), x.var(0), y.mean(0), y.var(0))).cpu().numpy()
            f = frame[p]
            print(f"  {p:4s} mean kernel {f['mean_kernel']:.6f}, Dr.Jit {f['mean_drjit']:.6f}: ratio {f['ratio']:.5f} +- {f['ratio_error']:.5f} (z {f['z']:+.2f}); 8 x 8 blocks: relative L2 {f['blocks']:.3f} %, "
                  f"the noise of the two alone {f['blocks_noise']:.3f} %; rms of the blocks' differences in standard errors {f['blocks_z']:.3f}, share above 4: {f['blocks_over_4']:.5f}\n"
                  f"       the same rms between the even and the odd passes of one camera: kernel {f['halves_kernel']:.3f}, Dr.Jit {f['halves_drjit']:.3f}; in the blocks where both read the same surfaces: "
                  f"relative L2 {f['clear_blocks']:.3f} %, noise {f['clear_noise']:.3f} %, rms {f['clear_z']:.3f}", flush=True)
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
    np.savez(out / f"accuracy{tag}_blocks.npz", **kept, **{f"{k}_clear": x for k, x in cleared.items()})          # of every frame and part: mean and variance over the passes of the 8 x 8 blocks (and of the image, last), kernel then Dr.Jit

if "time" in parts:
    kc.KernelCamera._gather = marked
    said, WARM = dict(small=a.small, reads=a.reads, repeats=a.repeats, spp={}), 3
    for spp in (1, 16):
        took = dict(kernel=dict(trace=[], launches=[], after=[], read=[], memory=[], first=[]), drjit=dict(trace=[], read=[], memory=[], first=[]), update=[])
        records = {}
        for r in range(WARM + a.repeats):
            wait(); t1 = time.perf_counter()
            place(path_of(r, 40))
            took["update"].append(time.perf_counter() - t1)
            for turn, name in enumerate(("kernel", "drjit") if r % 2 == 0 else ("drjit", "kernel")):       # either camera first in turn: what follows the state's update takes longer
                wait(); held = torch.cuda.memory_allocated(); t1 = time.perf_counter()
                camera = cameras(spp, 77 * r + spp)[name]()
                base, rec = camera.trace_first(reads=a.reads)
                wait(); t2 = time.perf_counter()
                H = camera.read(rec, renderer.state)
                image = base["EMIT"] + base["L1"] + H
                wait(); t3 = time.perf_counter()
                took[name]["trace"].append(t2 - t1), took[name]["read"].append(t3 - t2), took[name]["memory"].append((torch.cuda.memory_allocated() - held) / 1e6), took[name]["first"].append(turn == 0)
                if name == "kernel":
                    took[name]["launches"].append(launched["at"] - t1), took[name]["after"].append(t2 - launched["at"])
                records[name] = len(rec["pixel"])
                del base, rec, H, image, camera
        ms = lambda x: float(1e3 * np.median(x[WARM:]))
        quartiles = lambda x: [float(1e3 * q) for q in np.percentile(x[WARM:], (25, 75))]
        turns = lambda name, key: [float(1e3 * np.median([x for x, f in zip(took[name][key][WARM:], took[name]["first"][WARM:]) if f == first])) for first in (True, False)]
        said["spp"][spp] = dict(records=records, update=ms(took["update"]), **{name: {k: ms(x) for k, x in took[name].items() if k != "first"} for name in ("kernel", "drjit")},
                                quartiles={name: quartiles(took[name]["trace"]) for name in ("kernel", "drjit")},
                                turns={name: dict(trace=turns(name, "trace"), read=turns(name, "read")) for name in ("kernel", "drjit")},         # as the first camera after the state's update, as the second
                                frames={name: dict(trace=[float(1e3 * x) for x in took[name]["trace"][WARM:]], read=[float(1e3 * x) for x in took[name]["read"][WARM:]]) for name in ("kernel", "drjit")})
        s = said["spp"][spp]
        for name in ("kernel", "drjit"):
            s[name]["memory"] /= 1e3                                        # MB
        print(f"{spp} sample(s) a pixel, {records['kernel']} / {records['drjit']} records, medians of {a.repeats} moving frames (ms): kernel camera pass {s['kernel']['trace']:.2f} "
              f"(launches {s['kernel']['launches']:.2f}, after them {s['kernel']['after']:.2f}), read {s['kernel']['read']:.2f}; Dr.Jit camera pass {s['drjit']['trace']:.2f}, read {s['drjit']['read']:.2f}; "
              f"the state's update {s['update']:.1f}; quartiles of the passes: kernel {s['quartiles']['kernel'][0]:.2f} .. {s['quartiles']['kernel'][1]:.2f}, Dr.Jit {s['quartiles']['drjit'][0]:.2f} .. "
              f"{s['quartiles']['drjit'][1]:.2f}; tensors of torch held after pass and read (MB): kernel {s['kernel']['memory']:.0f}, Dr.Jit {s['drjit']['memory']:.0f}", flush=True)
        print("     as the first camera after the state's update / as the second: " + "; ".join(f"{label} pass {s['turns'][name]['trace'][0]:.2f} / {s['turns'][name]['trace'][1]:.2f}, read "
              f"{s['turns'][name]['read'][0]:.2f} / {s['turns'][name]['read'][1]:.2f}" for name, label in (("kernel", "kernel"), ("drjit", "Dr.Jit"))), flush=True)
        print("     the kernel camera's pass frame by frame: " + " ".join(f"{x:.1f}" for x in s["frames"]["kernel"]["trace"]), flush=True)
    # the largest single launch: the samples of a launch are bounded by LAUNCH
    camera = kc.KernelCamera(adapter, car, 16, 5, scene=scene, material=material, chains=renderer.chains if renderer._with_chains else None)
    step = max(1, kc.LAUNCH // camera.batch)                                # pixels of a launch, as KernelCamera.trace_first takes them
    said["launch"] = dict(samples=camera.batch * min(camera.pixels, step), batch=camera.batch, launches_of_16=-(-16 // camera.batch) * -(-camera.pixels // step))
    said["launch"]["ms"] = said["spp"][16]["kernel"]["launches"] / said["launch"]["launches_of_16"]
    print(f"a launch takes {said['launch']['samples']} samples at most ({camera.batch} a pixel): {said['launch']['launches_of_16']} launches for 16 samples a pixel, {said['launch']['ms']:.1f} ms each", flush=True)
    (out / f"time{tag}.json").write_text(json.dumps(said, indent=1), encoding="utf8")
print(dining.bound(), flush=True)
dining.end()
