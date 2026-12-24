"""WL145 measurement: what a read at the first visible surface can show when the light arriving there is known only at
the angular resolution of a (patch, direction bin) state.

This is an upper bound, not a run of the CoFLO path: positions are exact and the radiance is path traced; only the
direction is coarsened. At the first hit a direction w is drawn from the surface's BSDF as usual, and the radiance is
then taken along a direction drawn uniformly (in projected solid angle) from the angular cell that holds w. The
expected image is the BSDF integrated against the cell-averaged radiance, which is what a state with one value per
cell holds at best.

Cells: the carrier's bins (4 rings in cos, 16 in azimuth: 22.5 degrees) split m times per axis (m = 1: one value per
bin; m = 6: the node spacing of the incident (7, 7) state; m = 10: that of the outgoing (5, 11) state).

    python first_hit_limits.py <out folder> [--size 384] [--spp 512]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

NZ, NPHI, PASS, DEPTH = 4, 16, 16, 9
T = mi.ScalarTransform4f


def room(floor, sphere):
    """A 2.4 m room: diffuse walls, a light under the ceiling, a sphere and a turned cube."""
    grey = lambda v: dict(type="diffuse", reflectance=dict(type="rgb", value=v))
    wall = lambda m, v: dict(type="rectangle", to_world=m, bsdf=grey(v))
    d = dict(type="scene",
             integrator=dict(type="path", max_depth=DEPTH),
             sensor=dict(type="perspective", fov=42, to_world=T.look_at(origin=[0, -3.5, 1.25], target=[0, 0, .95], up=[0, 0, 1]),
                         film=dict(type="hdrfilm", width=64, height=64, rfilter=dict(type="box")), sampler=dict(type="independent")),
             floor=dict(type="rectangle", to_world=T.scale([1.2, 1.2, 1]), bsdf=floor),
             ceiling=wall(T.translate([0, 0, 2.4]) @ T.rotate([1, 0, 0], 180) @ T.scale([1.2, 1.2, 1]), [.7, .7, .7]),
             back=wall(T.translate([0, 1.2, 1.2]) @ T.rotate([1, 0, 0], 90) @ T.scale([1.2, 1.2, 1]), [.7, .7, .7]),
             left=wall(T.translate([-1.2, 0, 1.2]) @ T.rotate([0, 1, 0], 90) @ T.scale([1.2, 1.2, 1]), [.65, .2, .15]),
             right=wall(T.translate([1.2, 0, 1.2]) @ T.rotate([0, 1, 0], -90) @ T.scale([1.2, 1.2, 1]), [.2, .5, .2]),
             light=dict(type="rectangle", to_world=T.translate([0, 0, 2.38]) @ T.rotate([1, 0, 0], 180) @ T.scale([.3, .3, 1]),
                        bsdf=grey([0, 0, 0]), emitter=dict(type="area", radiance=dict(type="rgb", value=15.))),
             sphere=dict(type="sphere", center=[-.45, .25, .5], radius=.5, bsdf=sphere),
             cube=dict(type="cube", to_world=T.translate([.55, -.15, .36]) @ T.rotate([0, 0, 1], 30) @ T.scale(.36),
                       bsdf=grey([.75, .7, .35])))
    return mi.load_dict(d)


CASES = {
    "floor_roughness_0.40": (dict(type="roughconductor", alpha=.40, distribution="ggx"), None),
    "floor_roughness_0.20": (dict(type="roughconductor", alpha=.20, distribution="ggx"), None),
    "floor_roughness_0.10": (dict(type="roughconductor", alpha=.10, distribution="ggx"), None),
    "floor_roughness_0.05": (dict(type="roughconductor", alpha=.05, distribution="ggx"), None),
    "floor_mirror": (dict(type="conductor"), None),
    "glass_sphere": (None, dict(type="dielectric", int_ior=1.5, ext_ior=1.)),
}
DIFFUSE = dict(type="diffuse", reflectance=dict(type="rgb", value=[.7, .7, .7]))
ARMS = {"exact_directions": None, "one_value_per_bin_22.5deg": 1, "incident_state_nodes_3.75deg": 6, "outgoing_state_nodes_2.25deg": 10}


def coarsen(w, m, u):
    """A direction uniform (in projected solid angle) in the angular cell of the local direction w; the side is kept."""
    side = dr.select(w.z < 0, -1., 1.)
    z = dr.minimum(dr.abs(w.z), 1.)
    phi = dr.atan2(w.y, w.x) / (2 * math.pi)
    phi = phi - dr.floor(phi)
    r = dr.clamp(dr.floor(z * NZ), 0, NZ - 1)
    z0, z1 = r / NZ, (r + 1) / NZ
    zz = (z * z - z0 * z0) / (z1 * z1 - z0 * z0)
    c = dr.clamp(dr.floor(zz * m), 0, m - 1)
    zn = dr.sqrt(z0 * z0 + (c + u.x) / m * (z1 * z1 - z0 * z0))
    k = dr.clamp(dr.floor(phi * NPHI * m), 0, NPHI * m - 1)
    pn = 2 * math.pi * (k + u.y) / (NPHI * m)
    s = dr.sqrt(dr.maximum(1 - zn * zn, 0.))
    return mi.Vector3f(s * dr.cos(pn), s * dr.sin(pn), side * zn)


def tested_flags(bsdf):
    f = bsdf.flags()
    return (mi.has_flag(f, mi.BSDFFlags.GlossyReflection) | mi.has_flag(f, mi.BSDFFlags.DeltaReflection)
            | mi.has_flag(f, mi.BSDFFlags.DeltaTransmission))


def primary(scene, size, spp, sampler, centre=False):
    n = size * size * spp
    idx = dr.arange(mi.UInt32, n) // spp
    x, y = mi.Float(idx % size), mi.Float(idx // size)
    off = mi.Point2f(.5, .5) if centre else sampler.next_2d()
    pos = mi.Point2f((x + off.x) / size, (y + off.y) / size)
    ray, _ = scene.sensors()[0].sample_ray(0., .5, pos, mi.Point2f(.5, .5))
    return idx, ray


def image(scene, size, spp, seed, m, first_hit=True, exact_light=False):
    """Mean radiance per pixel [size, size, 3]. first_hit=False: the scene's path integrator on the camera rays.
    Otherwise at pixels whose first surface is glossy, mirror or glass the radiance behind the first BSDF sample is
    taken at the cell resolution m (None: along the sampled direction itself). exact_light: the light seen directly
    from the first surface along the sampled direction is taken exactly (direct light computed at the pixel), and only
    the rest comes at the cell resolution."""
    integ = scene.integrator()
    total = np.zeros((size * size, 3), np.float64)
    for k in range(spp // PASS):
        sampler = mi.load_dict(dict(type="independent"))
        sampler.seed(seed + 977 * k, size * size * PASS)
        idx, ray = primary(scene, size, PASS, sampler)
        L, _, _ = integ.sample(scene, sampler, mi.RayDifferential3f(ray))
        if first_hit:
            si = scene.ray_intersect(ray)
            bsdf = si.bsdf(ray)
            on = si.is_valid() & tested_flags(bsdf)
            bs, bw = bsdf.sample(mi.BSDFContext(), si, sampler.next_1d(), sampler.next_2d(), on)
            ok = on & dr.any(dr.neq(bw, 0.))
            exact = si.spawn_ray(si.to_world(bs.wo))
            if m is None:
                L2, _, _ = integ.sample(scene, sampler, mi.RayDifferential3f(exact), active=ok)
            else:
                ray2 = si.spawn_ray(si.to_world(coarsen(bs.wo, m, sampler.next_2d())))
                L2, _, _ = integ.sample(scene, sampler, mi.RayDifferential3f(ray2), active=ok)
                if exact_light:                  # the light itself along the sampled direction: exact, not from the state
                    se, sc = scene.ray_intersect(exact, ok), scene.ray_intersect(ray2, ok)
                    L2 = L2 - sc.emitter(scene).eval(sc, ok & sc.is_valid()) + se.emitter(scene).eval(se, ok & se.is_valid())
            L = dr.select(on, dr.select(ok, bw * L2, 0.), L)
        acc = dr.zeros(mi.Color3f, size * size)
        dr.scatter_reduce(dr.ReduceOp.Add, acc, L, idx)
        dr.eval(acc)
        total += np.array(acc, dtype=np.float64).reshape(-1, 3)
        del sampler, L, acc
        dr.flush_malloc_cache()
    return (total / spp).reshape(size, size, 3).astype(np.float32)


def mask(scene, size):
    sampler = mi.load_dict(dict(type="independent"))
    sampler.seed(1, size * size)
    _, ray = primary(scene, size, 1, sampler, centre=True)
    si = scene.ray_intersect(ray)
    return np.array(si.is_valid() & tested_flags(si.bsdf(ray))).reshape(size, size)


def lum(x):
    return x @ np.array([.2126, .7152, .0722])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--reference-spp", type=int, default=2048)
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--exact-light", action="store_true", help="direct light at the first surface is exact; only the rest is coarsened")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.cases:
        floor, sphere = CASES[name]
        scene = room(floor or DIFFUSE, sphere or DIFFUSE)
        on = mask(scene, a.size)
        # two independent halves of every image: the mean of the product of the two differences estimates the squared
        # systematic difference without the noise of either image
        refs = [image(scene, a.size, a.reference_spp // 2, 145500 + 7919 * h, None, first_hit=False) for h in range(2)]
        ref = (refs[0] + refs[1]) / 2
        imgs = {"reference": ref}
        scale = lum(ref)[on].mean()
        row = dict(case=name, pixels_on_the_tested_surface=int(on.sum()), mean_luminance_there=float(scale), arms={})
        for arm, m in ARMS.items():
            half = [image(scene, a.size, a.spp // 2, 145600 + 7919 * h, m, exact_light=a.exact_light) for h in range(2)]
            imgs[arm] = (half[0] + half[1]) / 2
            d = [(lum(half[h]) - lum(refs[h]))[on] / scale for h in range(2)]
            e = (d[0] + d[1]) / 2
            row["arms"][arm] = dict(systematic_rmse=float(np.sqrt(max((d[0] * d[1]).mean(), 0.))), rmse_with_noise=float(np.sqrt((e ** 2).mean())),
                                    mean=float(e.mean()))
        np.savez_compressed(out / f"{name}.npz", mask=on, **imgs)
        rows.append(row)
        print(json.dumps(row), flush=True)
        del scene
    (out / "first_hit_limits.json").write_text(json.dumps(dict(size=a.size, spp=a.spp, reference_spp=a.reference_spp, bins=[NZ, NPHI], exact_light=a.exact_light,
                                                               rows=rows), indent=1), encoding="utf8")


if __name__ == "__main__":
    sys.exit(main())
