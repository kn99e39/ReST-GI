"""tracer_profile.py generator.pt|none out.json [ways ..] [--frames N] [--size W H] [--spp N] [--set key=value ..] [--apart N] [--proof]: the moving Dining Room by stage, with the rays of a
frame traced by this package's kernels (coflo.physical.scene_kernel) and by Mitsuba through Dr.Jit, on the same room, renderer and frames as experiments/coflo150/profile_moving.py.

ways (each runs through all the frames; default: kernels mitsuba)
    kernels      camera, delta chains and source state on one kernel scene; an edit leaves Mitsuba's scene behind (MeshSceneAdapter.place, mitsuba=False)
    mitsuba      all three through Mitsuba, whose scene follows every edit: the former path
    camera, chains, source      this one of the three on the kernels, the others through Mitsuba
    kernels+scene               all three on the kernels, and Mitsuba's scene follows as well: what leaving it behind is worth
A way that is named twice runs twice. As in profile_moving: every frame all five groups stand somewhere else; the edit, the state build and the image are awaited each; ten frames before the
first that counts; the path tracer of Mitsuba with the same samples a pixel on every frame, timed apart (on the kernels' way Mitsuba's scene is brought up for it, outside of the frame's time).

--apart N    beside the frames: N frames of every way with every named step and every kernel awaited (the method of experiments/coflo150a/frame_profile.py): own time and with what a step calls
--proof      beside the frames: of one frame of every way the launches that Dr.Jit made (its kernel history), the calls into drjit and mitsuba (cProfile), and where the host waited for the
             device (torch's sync debug mode)"""
import argparse
import collections
import cProfile
import json
import math
import pstats
import time
import warnings
from pathlib import Path

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from profile_moving import path_of
from train import DEFAULTS

from coflo.physical import scene_kernel as sk

WARM, WAYS = 10, ("kernels", "mitsuba", "camera", "chains", "source", "kernels+scene")
wait = torch.cuda.synchronize
median = lambda x: float(np.median(x))


class Ways:
    """One renderer whose passes are sent this way or that."""

    def __init__(self, room, renderer):
        self.room, self.R, self.scene = room, renderer, renderer.tracer
        assert renderer.on_kernels, renderer.untraced

    def take(self, way):
        on = lambda part: self.scene if way.startswith("kernels") or way == part else None
        R = self.R
        R.tracer, R.chains.scene, R.points.scene = on("camera"), on("chains"), on("source")
        self.leave = way == "kernels"
        assert R.on_kernels == way.startswith("kernels")

    def place(self, v):
        self.room.adapter.place(self.room.carrier, dining.placement(v), mitsuba=not self.leave)


# ---------------------------------------------------------------------------------------------------- the frames
def frames(ways, way, a, integrator, told):
    ways.take(way)
    R, rows, free = ways.R, [], []
    torch.cuda.reset_peak_memory_stats()
    for k in range(-WARM, a.frames):
        v = path_of(k, a.frames)
        retries = torch.cuda.memory_stats().get("num_alloc_retries", 0)
        wait(); t = [time.perf_counter()]
        ways.place(v); wait(); t.append(time.perf_counter())
        stages = R.update(); wait(); t.append(time.perf_counter())
        image, info = R.image(a.spp, 1000 + max(k, 0)); wait(); t.append(time.perf_counter())
        ms = [1e3 * (y - x) for x, y in zip(t, t[1:])]
        retries = torch.cuda.memory_stats().get("num_alloc_retries", 0) - retries
        ways.room.adapter.catch_up(); dr.sync_thread(); wait(); t = time.perf_counter()
        dr.eval(mi.render(ways.room.scene, integrator=integrator, spp=a.spp, seed=max(k, 0))); dr.sync_thread(); wait()
        traced = 1e3 * (time.perf_counter() - t)
        if k >= 0:
            free.append(torch.cuda.mem_get_info()[0] / 1e9)
            rows.append(dict(frame=k, edit=ms[0], build=ms[1], image=ms[2], total=sum(ms), path_traced=traced, links=told["links"][0], retries=retries, light=float(image.mean()),
                             stages={n: 1e3 * s for n, s in stages.items()}, camera={n: 1e3 * s for n, s in info["seconds"].items()}))
    med = lambda f: median([f(r) for r in rows])
    d = dict(way=way, **{k: med(lambda r: r[k]) for k in ("total", "edit", "build", "image", "path_traced", "retries")}, quartiles=[float(q) for q in np.percentile([r["total"] for r in rows], (25, 75))],
             slowest=max(r["total"] for r in rows), light=float(np.mean([r["light"] for r in rows])), stages={k: med(lambda r: r["stages"].get(k, 0.)) for k in rows[-1]["stages"]},
             camera={k: med(lambda r: r["camera"].get(k, 0.)) for k in rows[-1]["camera"]}, torch_gb=torch.cuda.max_memory_reserved() / 1e9, torch_used_gb=torch.cuda.max_memory_allocated() / 1e9,
             device_free_gb=min(free), rows=rows)
    show(d)
    return d


def show(d):
    print(f"[{d['way']}] {d['total']:.1f} ms a frame (quartiles {d['quartiles'][0]:.1f}, {d['quartiles'][1]:.1f}): edit {d['edit']:.2f}, build {d['build']:.1f}, image {d['image']:.2f}; path tracer {d['path_traced']:.1f}")
    print("    stages: " + ", ".join(f"{k} {v:.1f}" for k, v in d["stages"].items()) + "; camera: " + ", ".join(f"{k} {v:.2f}" for k, v in d["camera"].items())
          + f"; memory: torch {d['torch_gb']:.2f} GB reserved, {d['torch_used_gb']:.2f} used, device free {d['device_free_gb']:.2f}; allocations that had to be tried again, a frame: {d['retries']:.0f}", flush=True)


# ---------------------------------------------------------------------------------------------------- a frame step by step
def taken_apart(ways, names, n, spp):
    """Every named step and every kernel of n frames a way awaited."""
    import coflo.geometry.mesh_address as MA
    import coflo.geometry.surfaces as GS
    import coflo.physical.mesh_scene as MS
    import coflo.physical.ray_kernel as RK
    import coflo.rendering.kernel_camera as KC
    import coflo.rendering.transport_camera as TC
    import coflo.transport.coupling_kernel as CK
    import coflo.transport.delta_chains as DC
    import coflo.transport.direct_source as DS
    import coflo.transport.exposure as EX
    import coflo.transport.kept_factors as KF
    import coflo.transport.link_coupling as LC
    import coflo.transport.links_kernels as LK
    import coflo.transport.split_states as SS
    from coflo.physical.cuda_kernel import Kernel
    acc, stack = {}, []

    def timed(f, name):
        def g(*a, **kw):
            wait(); t = time.perf_counter(); stack.append(0.)
            try:
                return f(*a, **kw)
            finally:
                wait(); d = time.perf_counter() - t; inner = stack.pop()
                if stack:
                    stack[-1] += d
                x = acc.setdefault(name, [0, 0., 0.])
                x[0] += 1; x[1] += d - inner; x[2] += d
        return g
    wrap = ((MS.MeshSceneAdapter, ("place", "catch_up")), (LC.LinkCoupling, ("update", "patch_geometry", "apply", "form_factors")), (LK.KernelLinkRelation, ("update", "_renew")), (EX.Exposure, ("update",)),
            (GS.SurfaceCarrier, ("set_pose", "address")), (sk.KernelScene, ("follow", "lights_edited")), (MA.MeshAddress, ("given_to", "__call__")), (DS.DirectSource, ("add", "_lay", "_arriving", "_ask")),
            (SS.SplitResponse, ("respond", "global_incident")), (SS.SplitReadout, ("respond",)), (SS.SplitReadField, ("assemble", "expose", "radiance")), (SS.SplitField, ("take", "landing")),
            (CK.SplitCoupling, ("_tables", "_lobes", "apply")), (KF.KeptFactors, ("follow", "incident", "_make")),
            (DC.DeltaChains, ("trace", "_pass", "_walk", "_allocate", "_reconstruct", "_keep", "_placed", "incident", "_landings")), (TC.TransportCamera, ("trace_first", "_loop_pass", "_chain_light_open", "read")),
            (KC.KernelCamera, ("__init__", "trace_first", "_gather", "read")))
    kept = []
    for owner, methods in wrap:
        for name in methods:
            if name in owner.__dict__:
                kept.append((owner, name, owner.__dict__[name]))
                setattr(owner, name, timed(owner.__dict__[name], f"{owner.__name__}.{name}"))
    for cls, kind in ((Kernel, "kernel"), (RK.RayKernel, "rays")):
        call = cls.__call__
        kept.append((cls, "__call__", call))
        cls.__call__ = lambda self, lanes, *a, call=call, kind=kind: timed(call, f"{kind} {self.name}")(self, lanes, *a)
    out = {}
    try:
        for way in names:
            ways.take(way)
            for k in range(3 + n):
                if k == 3:
                    acc.clear()
                    wait(); t = time.perf_counter()
                ways.place(path_of(k, 40)); ways.R.update(); wait(); ways.R.image(spp, k); wait()
            whole = 1e3 * (time.perf_counter() - t) / n
            out[way] = dict(frame=whole, steps={name: dict(own=1e3 * o / n, whole=1e3 * w / n, calls=c / n) for name, (c, o, w) in acc.items()})
            print(f"[apart, {way}] {whole:.0f} ms a frame with every step awaited; ms: own / with what it calls; calls a frame")
            for name, (c, o, w) in sorted(acc.items(), key=lambda x: -x[1][2]):
                if 1e3 * w / n >= .1:
                    print(f"  {name:38s} {1e3 * o / n:8.2f} {1e3 * w / n:8.2f}   {c / n:6.1f}")
            print(flush=True)
    finally:
        for owner, name, f in kept:
            setattr(owner, name, f)
    return out


# ---------------------------------------------------------------------------------------------------- who works in a frame
def proof(ways, names, spp):
    out = {}
    for way in names:
        ways.take(way)
        frame = lambda k: (ways.place(path_of(k, 40)), ways.R.update(), wait(), ways.R.image(spp, k), wait())
        for k in range(3):
            frame(k)
        dr.sync_thread()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
            dr.kernel_history_clear()
            frame(3)
            launches = [dict(type=str(x["type"]).split(".")[-1], size=int(x["size"])) for x in dr.kernel_history()]
        watch = cProfile.Profile()
        watch.enable(); frame(4); watch.disable()
        stats, calls = pstats.Stats(watch), []
        for (file, line, name), (_, n, own, whole, _) in stats.stats.items():
            if any(word in (file + name).lower() for word in ("drjit", "mitsuba")):
                calls.append((name if file == "~" else f"{Path(file).name}:{line} {name}", n, 1e3 * own))
        calls.sort(key=lambda x: -x[2])
        python = sum(n for _, n, *_ in stats.stats.values())
        places = collections.Counter()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                ways.place(path_of(5, 40)), ways.R.update(), ways.R.image(spp, 5)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            for w in said:
                if "synchronizing" in str(w.message):
                    places[f"{Path(w.filename).name}:{w.lineno}"] += 1
        d = out[way] = dict(drjit_launches=launches, drjit_calls=[dict(name=a, calls=b, own_ms=c) for a, b, c in calls], drjit_ms=sum(c for *_, c in calls), python_calls=python, waits=dict(places.most_common()))
        print(f"[proof, {way}] Dr.Jit launched {len(launches)} kernels and routines" + (": " + ", ".join(f"{x['type']} x {x['size']:,}" for x in launches[:24]) if launches else "")
              + f"\n    calls into drjit and mitsuba: {sum(n for _, n, _ in calls)} of {python:,} calls, {d['drjit_ms']:.2f} ms of their own: " + "; ".join(f"{a} ({b}, {c:.3f} ms)" for a, b, c in calls[:12])
              + f"\n    the host waits for the device at {sum(places.values())} places: " + ", ".join(f"{a} ({b})" for a, b in places.most_common()), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generator")
    ap.add_argument("out")
    ap.add_argument("ways", nargs="*", default=[])
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--size", type=int, nargs=2, default=(512, 512))
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--apart", type=int, default=0)
    ap.add_argument("--proof", action="store_true")
    a = ap.parse_args()
    names = a.ways or ["kernels", "mitsuba"]
    assert set(names) <= set(WAYS), names
    P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)})
    model = None
    if a.generator != "none":
        from coflo.training.global_training import load
        model, meta = load(a.generator)
        P.update({k: meta["settings"][k] for k in ("patch_size", "budget", "links", "rays")})
    room = dining.Room(*a.size, P["patch_size"], P["budget"], log=lambda s: None).compile()
    if model is None:                                                   # the cost does not depend on the weights
        from coflo.transport.generator import GlobalGenerator
        torch.manual_seed(1)
        model = GlobalGenerator().to("cuda").eval()
    R = room.renderer(model, links=P["links"], rays=P["rays"], factors=.1, small=P["small"])
    ways, integrator, told, follow = Ways(room, R), mi.load_dict(dict(type="path", max_depth=8, rr_depth=100)), {}, R.coupling.update

    def update(*more):                                                  # what the relation says of its update
        told["links"] = follow(*more)
        return told["links"]
    R.coupling.update = update
    d = dict(generator=a.generator, size=list(a.size), spp=a.spp, frames=a.frames, patches=int(room.carrier.NP), entries=len(R.coupling.rel.row), settings=P, results=[])
    save = lambda: Path(a.out).write_text(json.dumps(d, indent=1), encoding="utf8")
    if a.frames:
        for way in names:
            d["results"].append(frames(ways, way, a, integrator, told))
            save()
    if a.proof:
        d["proof"] = proof(ways, dict.fromkeys(names), a.spp)
    if a.apart:
        d["apart"] = taken_apart(ways, dict.fromkeys(names), a.apart, a.spp)
    save()
    dining.end()


if __name__ == "__main__":
    main()
