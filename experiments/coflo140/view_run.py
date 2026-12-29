"""Pictures of a scene of WL140 with trained Global generators on a desktop computer (16 GB device, a few GB of host memory).

    python view_run.py <protocol.json> [--generator NAME=FILE [NAME=FILE ...]] --out DIR [--half 0|1] [--launches N] [--passes N] [--light N] [--memory GB]

The steps and seeds are those of coflo.transport.compose.coflo_response (and of tail_run.py): source state s, q = S s, E1 = C q, Single-flight S E1,
explicit S C S E1, and for every generator the learned part S C S E with E = generator(s). No state is replaced by a traced one. The states are built a window
of patches at a time (windows.py): none is held in full. --memory bounds what the process may commit; beyond it the program ends with an error.

Every state is read through the camera records of both readouts of coflo.rendering.transport_camera:
  second hit   the readout of WL140 and of the evaluations of 140A
  first hit    the default of CoFLO since 2026-12-25, with the material applied at the read point (coflo.transport.material_readout) and
               narrow lobes and mirrors continued. The assembled readout, which joins the nodes of neighbouring patches, does not exist for states
               on a layout, so the edges of the patches can be seen.
passes: camera passes of the protocol's samples per half (64 a pixel) whose records the states are read at; the first one has the seeds of tail_run.py.
light: samples a pixel for the camera's own part, EMIT, L1 and L2 (no state in it), in passes of their own: the noise of the direct light is what a picture
shows first, and a sample without a read is cheap.

A scene with glass objects (the protocol's entry "glass"): their patches share no window with others, and the incidence and the exits of the glass are rays
(windows.DomainWindows, glass.py). The second-hit camera follows its path through them without counting them (TransportCamera glass_through), the first-hit camera
does so in any case. --focus N: N more samples a pixel where glass is seen first; whether a sample is reflected or refracted there is drawn by chance.

Written to DIR: <scene>_view_h<half>.npz with EMIT, L1, L2 and part_<state> (second hit), first_EMIT, first_L1 and first_<state>
(first hit; its orders: n = 1 is L1, n >= 2 the states), states single, explicit and learned_<NAME>; <scene>_view_h<half>.json. A second run with
the same settings adds the generators that the file does not hold, and takes the camera's own part again when --light or the camera's estimate (LIGHT) is another.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


LIGHT = "towards the emitters, and along the response on surfaces that are not diffuse"        # how the camera finds the direct light (transport_camera, L1 and L2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--generator", nargs="+", default=[], help="NAME=FILE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--launches", type=int, default=None)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--spp", type=int, default=None, help="samples of a pass (default: the protocol's)")
    ap.add_argument("--focus", type=int, default=0, help="more samples for the pixels that see glass first")
    ap.add_argument("--light", type=int, default=1024, help="samples a pixel for the camera's own part")
    ap.add_argument("--window", type=float, default=1., help="GB of incident and outgoing rows on the device at once")
    ap.add_argument("--memory", type=float, default=28., help="GB the process may commit in all; Windows counts its device memory (up to some 12 GB) in it")
    a = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                    # wrong float32 sums on the RTX 5080 (worklog 144, 4.9)
    import scenes
    import windows as W
    from relation_train import configuration
    W.memory_cap(a.memory)
    P = W.known_sizes(scenes.protocol(HERE / a.protocol), ROOT)
    out, seed = Path(a.out), P["seeds"]["coflo"] + 100000 * a.half
    out.mkdir(parents=True, exist_ok=True)
    launches, packets, spp = a.launches or P["launches"], P["packets"], a.spp or P["camera_spp_per_half"]
    settings = dict(scene=P["scene"], half=a.half, seed=seed, launches=launches, packets=packets, spp=spp, passes=a.passes, states="windows",
                    **(dict(glass=P["glass"], focus=a.focus) if P.get("glass") else {}))
    f_out, f_info = (out / f"{P['scene']}_view_h{a.half}{x}" for x in (".npz", ".json"))
    parts, info = {}, dict(settings, generators={}, runs=[])
    if f_out.exists() and f_info.exists():
        info = json.loads(f_info.read_text(encoding="utf8"))
        if {k: info.get(k) for k in settings} != settings:
            raise SystemExit(f"{f_out} was made with other settings")
        parts = dict(np.load(f_out))
    wanted = [g.split("=", 1) for g in a.generator]
    wanted = [(n, f) for n, f in wanted if f"part_learned_{n}" not in parts]
    base, own = "part_explicit" not in parts, dict(spp=a.light, estimate=LIGHT)
    lit = info.get("light") != own
    if not wanted and not base and not lit:
        print("nothing to add")
        return
    P["training"]["record_seed"] = seed + 2 - 502                       # the spatial weights of this half (tail_run.py)
    begin = clock = time.time()
    timing, peak = {}, [0., 0., 0.]

    def lap(key):
        nonlocal clock
        torch.cuda.synchronize()
        timing[key] = time.time() - clock
        clock = time.time()
        free, total = torch.cuda.mem_get_info()
        now = (*(W.memory() or (0., 0.)), (total - free) / 1e9)
        peak[:] = [max(x, y) for x, y in zip(peak, now)]
        print(f"{time.strftime('%H:%M:%S')} {P['scene']} h{a.half} {key} {timing[key]:.1f}s  RAM {now[1]:.1f} GB (committed {now[0]:.1f})  device {now[2]:.1f} GB"
              f" (torch peak {torch.cuda.max_memory_allocated() / 1e9:.1f})", flush=True)
        torch.cuda.reset_peak_memory_stats()

    if base or wanted:
        adapter, car, mats, layout, spatial, ops = configuration(P)
    else:                                                               # the camera's own part alone needs no operators
        from coflo.geometry.surfaces import SurfaceCarrier
        adapter, ops = scenes.adapter(P, mi), None
        car = scenes.kept_carrier(P, adapter, lambda: SurfaceCarrier(adapter.specs, device="cuda"))
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training import global_training as GT
    from coflo.transport.coupling import source_state
    from coflo.transport.material_readout import MaterialReadout
    if hasattr(ops, "budget"):
        ops.budget = 2 << 30
    if dr.flag(dr.JitFlag.AtomicReduceLocal):
        raise SystemExit("AtomicReduceLocal is on again")
    width, height = adapter.resolution
    image = lambda x: x.reshape(height, width, 3).cpu().numpy().astype(np.float32)
    batch = P.get("camera_batch", 4)

    def save():
        info["runs"][-1] = dict(generators=dict(wanted), base=base, light=lit, timing=timing, seconds=time.time() - begin, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                scene_file=scenes.SCENES[P["scene"]]["path"], peak_gb=dict(zip(("committed", "ram", "device"), peak)))
        np.savez(f_out.with_suffix(".tmp.npz"), **parts)
        f_out.with_suffix(".tmp.npz").replace(f_out)
        f_info.write_text(json.dumps(info, indent=1, default=str), encoding="utf8")

    info["runs"].append({})
    if lit:
        lap("scene")
        for k, tag in enumerate(("", "first_")):
            cam = TransportCamera(adapter, car, a.light, seed + 7700 + k, batch=max(batch, (4 << 20) // (width * height)), glass_through=bool(P.get("glass")))
            got, _ = cam.trace_first(reads=0) if tag else cam.trace(reads=0)
            parts.update({tag + key: image(got[key]) for key in ("EMIT", "L1", "L2", "open") if key in got})
            del got
            release_device_memory()
        info["light"] = own
        lap(f"the camera's own part, {a.light} samples a pixel")
        if not base:
            save()
        if not base and not wanted:
            print(f"OK {time.time() - begin:.0f}s", flush=True)
            return
    parts_of = (adapter, car, layout, spatial, ops, MaterialReadout(car, spatial, layout), a.window)
    if P.get("glass"):
        import glass
        states = W.DomainWindows(*parts_of, glass=glass.operators(P, adapter, car), launches=launches, packets=packets)
    else:
        states = W.Windows(*parts_of)
    lap(f"setup ({car.NP} patches, {states.n} windows)")
    second, first = W.Records(states, width * height), W.Records(states, width * height, plain=True)
    passes = [(adapter, spp, batch)] * a.passes
    if a.focus and P.get("glass"):
        seen = torch.zeros(width * height, dtype=torch.bool, device="cuda")
        ray, pixel = adapter.rays(5, 4)
        index = mi.Int32(adapter.shape_index(adapter.scene.ray_intersect(ray))).torch()
        for d in states.glass:
            seen[mi.Int32(pixel).torch().long()[index == d.spec]] = True
        some = W.SomePixels(adapter, torch.nonzero(seen)[:, 0])
        per = max(1, min(a.focus, (batch << 20) // max(1, len(some.pixels))))           # samples of a kernel: about as many rays as the other passes have
        print(f"{len(some.pixels)} pixels see glass first: {a.focus} more samples each", flush=True)
        passes += [(some, min(16 * per, a.focus - s), per) for s in range(0, a.focus, 16 * per)]
    for k, (source, n, together) in enumerate(passes):
        for rec in (second, first):
            cam = TransportCamera(source, car, n, seed + 77 + 1000 * k + (rec is first), batch=together,
                                  material=mats.groups.at_hit if rec is first else None, glass_through=bool(P.get("glass")))
            rec.add(cam, (cam.trace_first() if rec is first else cam.trace())[1])
            release_device_memory()
    lap("camera")
    if base and a.focus:
        parts["samples"] = second.count.view(height, width).cpu().numpy().astype(np.int32)
    rays = launches * packets

    def step(light, name, couple=None, read=None, seen=None):
        """One response over all windows, coupled on (couple: seed offset) and read by both readouts (read: name of the state)."""
        pictures = [(second, second.image()), (first, first.image())] if read else []
        nxt = states.sweep(light, rays if couple is not None else 0, seed + 50 + (couple or 0), pictures, seen)
        if read:
            parts[f"part_{read}"], parts[f"first_{read}"] = (image(x) for _, x in pictures)
            parts[f"flux_{read}"] = np.asarray(states.flux_out.tolist())
        lap(name)
        return nxt

    s, moments = W.Packets(states), W.Moments(states)
    source_state(adapter, car, s, packets, launches, seed + 50)
    lap("source")
    x = step(s, "q", couple=101 if base else None, seen=moments)
    if base:
        x = step(x, "single", couple=202, read="single")
        step(x, "explicit", read="explicit")
        save()
    models = {n: GT.load(f) for n, f in wanted}
    geometry = None
    for name, (model, meta) in models.items():
        if geometry is None:
            geometry = scenes.patch_geometry(P, adapter, car, mats, ops, meta["frame"], any(getattr(m, "sight", 0) for m, _ in models.values()))
        x = W.Generated(states, model, geometry, moments.values)
        lap(f"{name} generator")
        x = step(x, f"{name} S E, coupled", couple=303)
        step(x, f"{name} learned", read=f"learned_{name}")
        info["generators"][name] = dict(file=dict(wanted)[name], step=meta.get("step"))
        save()
    print(f"OK {time.time() - begin:.0f}s, most RAM {peak[1]:.1f} GB (committed {peak[0]:.1f} GB), most device memory {peak[2]:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
