"""Path-traced reference of a mesh scene, split by whether a path scatters on a shape the carrier does not hold (WL140).

Diagnostic beside the scored reference R0 (reference.py), on the unchanged scene. A path tracer with next-event
estimation and multiple importance sampling (the loop of Mitsuba's own Python path tracer, mitsuba.ad.integrators.prb,
primal part; no Russian roulette) runs on the adapter's camera rays and adds every contribution to two sums:

  all   every path                                       (an independent estimate of R0, compared with it as a check)
  rest  paths none of whose scattering events lies on a shape of the adapter role 'transmissive'

by the number of scattering events of the contribution (EMIT, n1, n2, n3p as in reference.py). all - rest is the light
that reaches the camera by way of such a shape (the glass canopy of Spaceship), which neither the CoFLO states nor
the physical light-traced control hold: both end a packet there. Nothing of the CoFLO transport is used.

    python reference_split.py <scene> --depth 16 --spp 1024 --seed 1407000 --out DIR
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments/ecro_d01b"))

BANDS = ("EMIT", "n1", "n2", "n3p")


def sample_split(mi, dr, scene, sampler, ray, max_depth, tagged):
    """([4] all, [4] rest) radiance per camera ray, by the number of scattering events (0, 1, 2, three and more)."""
    from mitsuba.ad.integrators.common import mis_weight
    ctx = mi.BSDFContext()
    ray = mi.Ray3f(ray)
    depth = mi.UInt32(0)                          # scattering events so far
    beta = mi.Spectrum(1)
    active = mi.Bool(True)
    via = mi.Bool(False)                          # a scattering event so far lies on a tagged shape
    a0, a1, a2, a3 = (mi.Spectrum(0) for _ in range(4))
    r0, r1, r2, r3 = (mi.Spectrum(0) for _ in range(4))
    prev_si = dr.zeros(mi.SurfaceInteraction3f)
    prev_pdf = mi.Float(1.0)
    prev_delta = mi.Bool(True)
    loop = mi.Loop(name="reference split", state=lambda: (sampler, ray, depth, beta, active, via, a0, a1, a2, a3,
                                                           r0, r1, r2, r3, prev_si, prev_pdf, prev_delta))
    loop.set_max_iterations(max_depth)
    while loop(active):
        si = scene.ray_intersect(ray, ray_flags=mi.RayFlags.All, coherent=dr.eq(depth, 0))
        bsdf = si.bsdf(ray)
        # emitter reached by the direction sampled at the previous event (or seen directly)
        ds = mi.DirectionSample3f(scene, si=si, ref=prev_si)
        mis = mis_weight(prev_pdf, scene.pdf_emitter_direction(prev_si, ds, ~prev_delta))
        le = dr.select(active, beta * mis * ds.emitter.eval(si, active), 0)
        active_next = active & (depth + 1 < max_depth) & si.is_valid()
        here = active_next & tagged(si)           # this scattering event lies on a tagged shape
        # next-event estimation at this event
        active_em = active_next & mi.has_flag(bsdf.flags(), mi.BSDFFlags.Smooth)
        de, em_weight = scene.sample_emitter_direction(si, sampler.next_2d(), True, active_em)
        active_em &= dr.neq(de.pdf, 0.0)
        value, pdf = bsdf.eval_pdf(ctx, si, si.to_local(de.d), active_em)
        mis_em = dr.select(de.delta, 1, mis_weight(de.pdf, pdf))
        lr = dr.select(active_em, beta * mis_em * value * em_weight, 0)
        sample, weight = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active_next)

        band_le = dr.minimum(depth, 3)
        band_lr = dr.minimum(depth + 1, 3)
        clean_le = ~via
        clean_lr = ~(via | here)

        def add(k):
            total = dr.select(dr.eq(band_le, k), le, 0) + dr.select(dr.eq(band_lr, k), lr, 0)
            clean = dr.select(dr.eq(band_le, k) & clean_le, le, 0) + dr.select(dr.eq(band_lr, k) & clean_lr, lr, 0)
            return total, clean

        t, c = add(0); a0 = a0 + t; r0 = r0 + c
        t, c = add(1); a1 = a1 + t; r1 = r1 + c
        t, c = add(2); a2 = a2 + t; r2 = r2 + c
        t, c = add(3); a3 = a3 + t; r3 = r3 + c

        ray = si.spawn_ray(si.to_world(sample.wo))
        beta = beta * weight
        prev_si = si
        prev_pdf = sample.pdf
        prev_delta = mi.has_flag(sample.sampled_type, mi.BSDFFlags.Delta)
        via = via | here
        active_next &= dr.neq(dr.max(beta), 0)
        depth[si.is_valid()] += 1
        active = active_next
    return (a0, a1, a2, a3), (r0, r1, r2, r3)


def tagged_shapes(mi, dr, adapter, role="transmissive"):
    """(predicate on a surface interaction, shape ids) of the scene shapes with this adapter role."""
    names = {x.shape_id for x in adapter.records if x.role == role}
    ids = [int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(s))[0]) for s in adapter.scene.shapes() if s.id() in names]

    def tagged(si):
        registry = dr.reinterpret_array_v(mi.UInt32, si.shape)
        hit = mi.Bool(False)
        for i in ids:
            hit = hit | dr.eq(registry, mi.UInt32(i))
        return hit & si.is_valid()
    return tagged, sorted(names)


def render(mi, dr, adapter, depth, spp, seed, batch, tagged):
    """([4, pixels, 3] all, [4, pixels, 3] rest) float64 sample means."""
    width, height = adapter.resolution
    pixels = width * height
    acc = np.zeros((2, 4, pixels, 3), np.float64)
    done = 0
    while done < spp:
        b = min(batch, spp - done)
        ray, pixel = adapter.rays(seed * 7919 + done, b)
        pix = np.array(pixel).astype(np.int64)
        sampler = mi.load_dict(dict(type="independent"))
        sampler.seed((seed * 104729 + done + 1) & 0xffffffff, pixels * b)
        parts = sample_split(mi, dr, adapter.scene, sampler, mi.Ray3f(ray), depth + 1, tagged)
        values = np.stack([np.stack([np.stack([np.asarray(v[c], np.float64) for c in range(3)], -1) for v in part])
                           for part in parts])                            # [2, 4, rays, 3]
        values[:, :, ~np.isfinite(values).all(axis=(0, 1, 3))] = 0.     # a sample with a non-finite value counts as zero
        for i in range(2):
            for k in range(4):
                np.add.at(acc[i, k], pix, values[i, k])
        del sampler, parts, values
        done += b
    acc /= spp
    return acc[0], acc[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1407000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch-size", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scenes
    import stats_b as SB
    from coflo.physical.mesh_scene import MeshSceneAdapter
    out = Path(a.out)
    scene = scenes.load(a.scene, mi)
    adapter = MeshSceneAdapter(scene, a.patch_size)
    width, height = adapter.resolution
    tagged, names = tagged_shapes(mi, dr, adapter)
    every, clean, seconds = [], [], []
    for h in range(2):
        t = time.time()
        x, r = render(mi, dr, adapter, a.depth, a.spp, a.seed + 100000 * h, a.batch, tagged)
        seconds.append(time.time() - t)
        every.append(x.reshape(4, height, width, 3).astype(np.float32))
        clean.append(r.reshape(4, height, width, 3).astype(np.float32))
        print(f"{a.scene} split reference half {h} {seconds[-1]:.1f}s", flush=True)
    every, clean = np.stack(every), np.stack(clean)             # [2, 4, H, W, 3]
    np.savez_compressed(out / f"{a.scene}_R0_split.npz", all=every[:, 1:], rest=clean[:, 1:], EMIT_all=every[:, 0],
                        EMIT_rest=clean[:, 0])
    info = dict(scene=a.scene, depth=a.depth, spp_per_half=a.spp, seed=a.seed, resolution=[width, height], seconds=seconds,
                tagged_shapes=names, mitsuba=mi.__version__,
                integrator="path tracer in Python after mitsuba.ad.integrators.prb (primal): next-event estimation with "
                           "multiple importance sampling, no Russian roulette, depth + 1 segments, box pixel filter")
    # check against the scored reference and the shares, on the pixels the reference scores (first hit on a carrier surface)
    ref = out / f"{a.scene}_R0.npz"
    if ref.exists():
        z = np.load(ref)
        mask = z["surface"].astype(bool)
        r0 = z["R0"].astype(np.float64)                         # [2, 3, H, W, 3]
        check, share = {}, {}
        for k, band in enumerate(BANDS[1:]):
            st = SB.debiased(every[0, k + 1], r0[0, k], every[1, k + 1], r0[1, k], mask)
            total = float(SB.lum(every[:, k + 1].mean(0))[mask].sum())
            check[band] = dict(eps=float(st["eps"]), se=None if st.get("se") is None else float(st["se"]), n_eff=st.get("n_eff"),
                               energy=total / max(float(SB.lum(r0[:, k].mean(0))[mask].sum()), 1e-30))
            share[band] = 1.0 - float(SB.lum(clean[:, k + 1].mean(0))[mask].sum()) / max(total, 1e-30)
        info["all_against_R0_on_surface_pixels"] = check
        info["share_by_way_of_tagged_shapes_on_surface_pixels"] = share
    (out / f"{a.scene}_R0_split.json").write_text(json.dumps(info, indent=1), encoding="utf8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
