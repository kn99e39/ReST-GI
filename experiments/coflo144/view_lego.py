"""Pictures of the Lego scene with trained Global generators on a desktop computer (16 GB device, a few GB of host memory).

    python view_lego.py PROTOCOL --generator NAME=FILE [...] --carrier FILE --geometry FILE --out DIR [--half 0|1] [--launches N] [--resolution 512] [--passes N] [--light N]

The steps, seeds and learned parts (diffuse family compiler, medium kernel, glass boundary, Global generator) are those of the production path of
lego_run.py state (coflo.transport.compose.coflo_response). There the states live on the device; the yellow parts alone (2,601 boundary patches on the
reference lattices) are 4.8 GB of an incident and 6.0 GB of an outgoing state. Here the states are built a window of patches at a time
(experiments/coflo140/windows.py), where DomainWindows holds what NodeMediumOperator and DielectricOperator do to a state in that form. The camera is that of
lego_run.py: second-hit readout with the walks through medium and glass.

carrier: the accelerated carrier the generator was trained on (the partition is part of the training). geometry: a file with the patch relations that
the generator reads (entry "geometry" of the validation record); reach.pt is expected beside it. light: samples a pixel for the camera's own part
(EMIT, L1, L2; no state in it) in passes of their own, as in view_run.py; without it that part has the samples of the reads.

Written: DIR/lego_view_h<half>.npz with EMIT, L1, L2, part_single, part_explicit, part_learned_<NAME> and part (index of the shape seen), and a .json.
With --reference N instead: DIR/lego_R0.npz in the form of the references of WL140 (R0 [half, order 1 | 2 | 3 and up, H, W, 3], EMIT, surface), traced with the walks
of the package through medium and glass and no state (path_orders.py); tail: orders 5 and up, what the Global part stands for.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "experiments/coflo140")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--generator", nargs="+", default=[], help="NAME=FILE")
    ap.add_argument("--reference", type=int, default=0, help="samples a pixel and half: trace the image by orders (path_orders.py), without any state, and stop")
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--launches", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--spp", type=int, default=None)
    ap.add_argument("--light", type=int, default=0, help="samples a pixel for the camera's own part (0: those of the reads)")
    ap.add_argument("--window", type=float, default=1., help="GB of incident and outgoing rows on the device at once")
    ap.add_argument("--memory", type=float, default=28., help="GB the process may commit in all; Windows counts its device memory (up to some 12 GB) in it")
    a = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                    # wrong float32 sums on the RTX 5080 (worklog 144, 4.9)
    import lego_run as LR
    import windows as W
    W.memory_cap(a.memory)
    P, out = LR.protocol(a.protocol), Path(a.out)
    P["resolution"] = a.resolution
    out.mkdir(parents=True, exist_ok=True)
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
        print(f"{time.strftime('%H:%M:%S')} lego h{a.half} {key} {timing[key]:.1f}s  RAM {now[1]:.1f} GB (committed {now[0]:.1f})  device {now[2]:.1f} GB"
              f" (torch peak {torch.cuda.max_memory_allocated() / 1e9:.1f})", flush=True)
        torch.cuda.reset_peak_memory_stats()

    def given(specs):
        car = torch.load(a.carrier, map_location="cuda", weights_only=False)
        what = lambda x: (x.shape_id, x.kind, x.patch_size, x.partition)
        if [what(x) for x in car.specs] != [what(x) for x in specs]:
            raise SystemExit("the carrier belongs to other surfaces")
        for x, y in zip(car.specs, specs):
            if x.kind == "mesh" and not (np.array_equal(x.mesh.vertices, y.mesh.vertices) and np.array_equal(x.mesh.faces, y.mesh.faces)):
                raise SystemExit(f"{x.shape_id}: the carrier belongs to another mesh")
        return car

    LR.carrier = given
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training import global_training as GT
    from coflo.transport.coupling import source_state
    from coflo.transport.generator import PatchGeometry
    from coflo.transport.material_readout import MaterialReadout
    L = LR.Lego(P)
    adapter, car, layout = L.adapter, L.car, L.layout
    if dr.flag(dr.JitFlag.AtomicReduceLocal):
        raise SystemExit("AtomicReduceLocal is on again")
    lap("scene")
    image = lambda x: x.reshape(a.resolution, a.resolution, 3).cpu().numpy().astype(np.float32)
    ray, _ = adapter.rays(5, 1)
    part = np.array(adapter.shape_index(adapter.scene.ray_intersect(ray))).astype(np.int32).reshape(a.resolution, a.resolution)
    if a.reference:
        import path_orders
        bands, emit, tail = [], [], []
        batch = min(a.reference, max(8, (8 << 20) // a.resolution ** 2))     # the walk through the medium is a kernel a collision: its time hardly depends on the lanes
        for h in range(2):
            total, _, done = path_orders.trace(adapter, TransportCamera(adapter, car, a.reference, 7001 + h, batch=batch, medium_excursion=True, connect=True),
                                               P["depth"], a.reference, 7001 + h, told=lambda d: print(time.strftime("%T"), "half", h, "samples", d, flush=True))
            emit.append(image(total[0] / done))
            bands.append(np.stack([image(x / done) for x in (total[1], total[2], total[3:].sum(0))]))
            tail.append(image(total[5:].sum(0) / done))                         # read at the second hit: order 3 is b_2, order 4 b_3, the others the Global part
            lap(f"path tracing by orders, {done} samples a pixel, half {h}")
        np.savez(out / "lego_R0.npz", R0=np.stack(bands), EMIT=np.stack(emit), tail=np.stack(tail), surface=part >= 0, spp=done)
        print("OK", flush=True)
        os._exit(0)
    seed, launches, packets, n = P["seed"] + 100000 * a.half, a.launches, P["packets"], a.resolution
    spatial, (medium, *glass) = L.spatial(P["spatial_per_node"], seed + 2), L.domains("learned")
    states = W.DomainWindows(adapter, car, layout, spatial, L.ops, MaterialReadout(car, spatial, layout), a.window, medium=medium, glass=glass, launches=launches,
                             packets=packets)
    lap(f"operators ({car.NP} patches, {states.n} windows, {sum(states.border)} of the medium and the glass)")
    records, sums, spp = W.Records(states, n * n), {}, a.spp or P["camera_spp_per_half"]
    for k in range(a.passes):
        cam = TransportCamera(adapter, car, spp, seed + 77 + 1000 * k, medium_excursion=True, connect=True)
        base, samples = cam.trace()
        for key in ("EMIT", "L1", "L2"):
            sums[key] = sums.get(key, 0.) + base[key] / a.passes
        if samples["x1"]["surface"] is not None:
            raise SystemExit("reads at first hits on the medium are not expected with its excursion")
        records.add(cam, samples)
        del base, samples
        release_device_memory()
    parts = {k: image(v) for k, v in sums.items()}
    lap("camera")
    if a.light:
        cam = TransportCamera(adapter, car, a.light, seed + 7700, batch=max(4, (4 << 20) // (n * n)), medium_excursion=True, connect=True)
        own, _ = cam.trace(reads=0)
        for key in ("EMIT", "L1", "L2"):                                # the same expectation: the difference of the two is noise
            print(f"{key}: light of {spp * a.passes} samples a pixel over that of {a.light}: {(sums[key].sum(0) / own[key].sum(0).clamp_min(1e-30)).tolist()}", flush=True)
        parts.update({key: image(own[key]) for key in ("EMIT", "L1", "L2")})
        del own
        release_device_memory()
        lap(f"the camera's own part, {a.light} samples a pixel")

    def step(light, name, k, couple=None, read=None, seen=None):
        """Response k over all windows, coupled on (couple: seed offset) and read by the camera (read: name of the state)."""
        pictures = [(records, records.image())] if read else []
        nxt = states.sweep(light, launches * packets if couple is not None else 0, seed + 60 + (7 * k if couple is None else couple), pictures, seen)
        if read:
            parts[f"part_{read}"], parts[f"flux_{read}"] = image(pictures[0][1]), np.asarray(states.flux_out.tolist())
        lap(name)
        return nxt

    s, moments = W.Packets(states), W.Moments(states)
    source_state(adapter, car, s, packets, launches, seed + 60, states.capture())
    lap("source")
    x = step(s, "q", 1, couple=101, seen=moments)
    x = step(x, "single", 2, couple=202, read="single")
    step(x, "explicit", 5, read="explicit")
    geometry = PatchGeometry.from_dict(torch.load(a.geometry, map_location="cpu", weights_only=False)["geometry"], "cuda")
    steps = {}
    for name, file in (g.split("=", 1) for g in a.generator):
        model, meta = GT.load(file)
        if getattr(model, "sight", 0) and geometry.reach is None:
            geometry.with_reach(torch.load(Path(a.geometry).parent / "reach.pt", map_location="cuda", weights_only=False)["reach"], car)
        if not np.allclose(np.hstack(meta["frame"]), np.hstack(LR.frame_of(car))):
            raise SystemExit("the generator was trained in another frame")
        x = W.Generated(states, model, geometry, moments.values)
        lap(f"{name} generator")
        x = step(x, f"{name} S E, coupled", 3, couple=303)
        step(x, f"{name} learned", 4, read=f"learned_{name}")
        steps[name] = dict(file=file, step=meta.get("step"))
    parts["part"] = part
    np.savez(out / f"lego_view_h{a.half}.npz", **parts)
    (out / f"lego_view_h{a.half}.json").write_text(json.dumps(dict(
        scene="lego", protocol=P["name"], generators=steps, half=a.half, seed=seed, launches=launches, packets=packets, resolution=n, patches=car.NP,
        spp=spp * a.passes, light=a.light or None, parts=[s.shape_id for s in adapter.specs], timing=timing, seconds=time.time() - begin, gpu=torch.cuda.get_device_name(),
        peak_gb=dict(zip(("committed", "ram", "device"), peak))), indent=1), encoding="utf8")
    print(f"OK {time.time() - begin:.0f}s, most RAM {peak[1]:.1f} GB (committed {peak[0]:.1f} GB), most device memory {peak[2]:.1f} GB", flush=True)
    sys.stdout.flush()
    os._exit(0)                 # Dr.Jit's shutdown can fault after the results are written


if __name__ == "__main__":
    main()
