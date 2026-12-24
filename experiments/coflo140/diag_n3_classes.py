"""Development diagnostic (no result of the batch): where does the light-traced second-event state lose light?

The n = 3 band (three scattering events x3 -> x2 -> x1 -> camera, light arriving at x3 directly) is split by the
surface class of x3 and of x2. Class 0: the carrier shapes whose BSDF id is --class-bsdf (the backdrop of Spaceship);
class 1: every other carrier shape. Paths with an event on a transmissive shape are left out, as in
reference_split.py ('rest').

  truth     a path tracer (the loop of reference_split.py) that keeps the n = 3 light of the four classes apart
  control   the physical light-traced state Y2 with the interactions of the light subpath restricted to the class
            pair (coflo.physical.tracing.trace_light: allow), on the scene's layout, read at x2 by the camera

  python diag_n3_classes.py <development config> --class-bsdf BackdropBSDF --out DIR [--launches 8] [--spp 64]

Output: n3_classes.npz (truth and control images per class pair and half) and n3_classes.json (sums over the scored
pixels, control / truth, stats_b.debiased).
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
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "experiments/ecro_d01b")]

PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))            # (class of x2, class of x3)


def sample_n3(mi, dr, scene, sampler, ray, tagged, first_class):
    """[4] radiance per camera ray of the n = 3 band, by (class of x2, class of x3), paths without an event on a
    tagged shape. first_class(si): the hit lies on a class-0 shape."""
    from mitsuba.ad.integrators.common import mis_weight
    ctx = mi.BSDFContext()
    max_depth = 4
    ray = mi.Ray3f(ray)
    depth = mi.UInt32(0)
    beta = mi.Spectrum(1)
    active = mi.Bool(True)
    via = mi.Bool(False)
    c2 = mi.Bool(False)                             # x2 lies on a class-1 shape
    c3 = mi.Bool(False)                             # x3 lies on a class-1 shape
    n00, n01, n10, n11 = (mi.Spectrum(0) for _ in range(4))
    prev_si = dr.zeros(mi.SurfaceInteraction3f)
    prev_pdf = mi.Float(1.0)
    prev_delta = mi.Bool(True)
    loop = mi.Loop(name="n3 classes", state=lambda: (sampler, ray, depth, beta, active, via, c2, c3, n00, n01, n10, n11,
                                                     prev_si, prev_pdf, prev_delta))
    loop.set_max_iterations(max_depth)
    while loop(active):
        si = scene.ray_intersect(ray, ray_flags=mi.RayFlags.All, coherent=dr.eq(depth, 0))
        bsdf = si.bsdf(ray)
        ds = mi.DirectionSample3f(scene, si=si, ref=prev_si)
        mis = mis_weight(prev_pdf, scene.pdf_emitter_direction(prev_si, ds, ~prev_delta))
        le = dr.select(active, beta * mis * ds.emitter.eval(si, active), 0)
        active_next = active & (depth + 1 < max_depth) & si.is_valid()
        here = active_next & tagged(si)
        other = si.is_valid() & ~first_class(si)    # this event lies on a class-1 shape
        active_em = active_next & mi.has_flag(bsdf.flags(), mi.BSDFFlags.Smooth)
        de, em_weight = scene.sample_emitter_direction(si, sampler.next_2d(), True, active_em)
        active_em &= dr.neq(de.pdf, 0.0)
        value, pdf = bsdf.eval_pdf(ctx, si, si.to_local(de.d), active_em)
        mis_em = dr.select(de.delta, 1, mis_weight(de.pdf, pdf))
        lr = dr.select(active_em, beta * mis_em * value * em_weight, 0)
        sample, weight = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active_next)

        # n = 3: next-event estimate at x3 (depth 2: this event is x3), emitter reached after x3 (depth 3)
        at_x3 = dr.eq(depth, 2)
        k3 = dr.select(at_x3, other, c3)
        part = dr.select(at_x3 & ~(via | here), lr, 0) + dr.select(dr.eq(depth, 3) & ~via, le, 0)
        n00 = n00 + dr.select(~c2 & ~k3, part, 0)
        n01 = n01 + dr.select(~c2 & k3, part, 0)
        n10 = n10 + dr.select(c2 & ~k3, part, 0)
        n11 = n11 + dr.select(c2 & k3, part, 0)

        c2 = dr.select(dr.eq(depth, 1), other, c2)
        c3 = dr.select(at_x3, other, c3)
        ray = si.spawn_ray(si.to_world(sample.wo))
        beta = beta * weight
        prev_si = si
        prev_pdf = sample.pdf
        prev_delta = mi.has_flag(sample.sampled_type, mi.BSDFFlags.Delta)
        via = via | here
        active_next &= dr.neq(dr.max(beta), 0)
        depth[si.is_valid()] += 1
        active = active_next
    return n00, n01, n10, n11


def render_truth(mi, dr, adapter, spp, seed, batch, tagged, first_class):
    width, height = adapter.resolution
    pixels = width * height
    acc = np.zeros((4, pixels, 3), np.float64)
    done = 0
    while done < spp:
        b = min(batch, spp - done)
        ray, pixel = adapter.rays(seed * 7919 + done, b)
        pix = np.array(pixel).astype(np.int64)
        sampler = mi.load_dict(dict(type="independent"))
        sampler.seed((seed * 104729 + done + 1) & 0xffffffff, pixels * b)
        parts = sample_n3(mi, dr, adapter.scene, sampler, mi.Ray3f(ray), tagged, first_class)
        values = np.stack([np.stack([np.asarray(v[c], np.float64) for c in range(3)], -1) for v in parts])   # [4, rays, 3]
        values[:, ~np.isfinite(values).all(axis=(0, 2))] = 0.
        for k in range(4):
            np.add.at(acc[k], pix, values[k])
        del sampler, parts, values
        done += b
    return (acc / spp).reshape(4, height, width, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--class-bsdf", required=True)
    ap.add_argument("--launches", type=int, default=8)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1407000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    if isinstance(P["layout_rule"], str):
        P["layout_rule"] = json.loads((HERE / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import materials as M
    import reference as REF
    import reference_split as RS
    import scenes
    import stats_b as SB
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.interop import release_device_memory
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training.targets import probe_states

    name = P["scene"]
    src = ROOT / P["out"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = scenes.load(name, mi)
    adapter = MeshSceneAdapter(scene, P["patch_size"], back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=dict(partition="grid"))
    car = SurfaceCarrier(adapter.specs, device="cuda")
    width, height = adapter.resolution
    image = lambda x: x.reshape(height, width, 3).cpu().numpy().astype(np.float32)
    info = dict(scene=name, config=str(a.protocol), class_bsdf=a.class_bsdf, launches=a.launches, spp_per_half=a.spp,
                pairs=[f"x2 class {p[0]}, x3 class {p[1]}" for p in PAIRS], seconds={})

    # ---- classes
    first_ids = {r.shape_id for r in adapter.records if r.role == "surface" and r.bsdf.endswith(":" + a.class_bsdf)}
    if not first_ids:
        raise SystemExit(f"no carrier shape with BSDF id {a.class_bsdf}")
    info["class_0_shapes"] = sorted(first_ids)
    registry = [int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(s))[0]) for s in scene.shapes() if s.id() in first_ids]

    def first_class(si):
        reg = dr.reinterpret_array_v(mi.UInt32, si.shape)
        hit = mi.Bool(False)
        for i in registry:
            hit = hit | dr.eq(reg, mi.UInt32(i))
        return hit & si.is_valid()

    spec_first = torch.tensor([s.shape_id in first_ids for s in adapter.specs] + [False], dtype=torch.int32, device="cuda")
    spec_table = mi.UInt32(mi.Int32(spec_first))

    def spec_class0(index):
        return dr.neq(dr.gather(mi.UInt32, spec_table, dr.minimum(index, len(adapter.specs))), 0)

    # ---- truth
    tagged, names = RS.tagged_shapes(mi, dr, adapter)
    t = time.time()
    truth = np.stack([render_truth(mi, dr, adapter, a.spp, a.seed + 100000 * h, 8, tagged, first_class) for h in range(2)])   # [2, 4, H, W, 3]
    info["seconds"]["truth"] = time.time() - t
    print(f"truth {info['seconds']['truth']:.1f}s", flush=True)
    release_device_memory()

    # ---- control
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm="oracle", compilers=None)
    layout = mats.layout(P["patch_size"], src / f"{name}_oracle_layout.pt")
    layout.storage = P.get("storage")
    t = time.time()
    control = np.zeros((2, 5, height, width, 3), np.float32)      # four class pairs and the unrestricted state
    for half in range(2):
        seed = P["seeds"]["coflo"] + 100000 * half
        cam = TransportCamera(adapter, car, P["camera_spp_per_half"], seed + 77, batch=P.get("camera_batch", 4))
        base, samples = cam.trace()
        for k, pair in enumerate(PAIRS + (None,)):
            if pair is None:
                allow = None
            else:
                def allow(order, si, index, pair=pair):
                    want = pair[1] if order == 1 else pair[0]          # light order 1 scatters at x3, order 2 at x2
                    zero = spec_class0(index)
                    return zero if want == 0 else ~zero
            phys = {"Y2": layout.outgoing_field()}
            probe_states(adapter, car, phys, 3, P["packets"], a.launches, seed + 900, allow=allow)
            control[half, k] = image(cam.read(samples, phys["Y2"]))
            del phys
            release_device_memory()
        del samples, base, cam
        release_device_memory()
        print(f"control half {half} {time.time() - t:.1f}s", flush=True)
    info["seconds"]["control"] = time.time() - t
    surface = REF.pixel_rois(mi, dr, adapter)
    np.savez_compressed(out / "n3_classes.npz", truth=truth.astype(np.float32), control=control, roi_surface=surface)
    lum = lambda x: float(SB.lum(x.astype(np.float64).mean(0))[surface].sum())
    rows = []
    for k, pair in enumerate(PAIRS):
        c, r = control[:, k].astype(np.float64), truth[:, k]
        st = SB.debiased(c[0], r[0], c[1], r[1], surface)
        rows.append(dict(x2_class=pair[0], x3_class=pair[1], truth=lum(r), control=lum(c), ratio=lum(c) / max(lum(r), 1e-30),
                         eps=float(st["eps"]), se=None if st.get("se") is None else float(st["se"])))
    whole_t, whole_c = truth.sum(1), control[:, 4].astype(np.float64)
    st = SB.debiased(whole_c[0], whole_t[0], whole_c[1], whole_t[1], surface)
    info["rows"] = rows
    info["unrestricted"] = dict(truth=lum(whole_t), control=lum(whole_c), ratio=lum(whole_c) / max(lum(whole_t), 1e-30),
                                control_sum_of_classes=sum(r["control"] for r in rows), eps=float(st["eps"]),
                                se=None if st.get("se") is None else float(st["se"]))
    (out / "n3_classes.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf8")
    print(json.dumps(info, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
