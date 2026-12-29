"""The Lego scene of WL144 as a Mitsuba scene (parts written by build_lego.py). COFLO144_LEGO names their folder."""

import os
from pathlib import Path

import numpy as np

from build_lego import DIFFUSE, medium_parameters

PARTS = Path(os.environ.get("COFLO144_LEGO", Path(__file__).resolve().parents[2] / "results/coflo144/lego"))
IOR, ALPHA = 1.46, .64
TINT = {"glass_clear": [.9734] * 3, "glass_red": [1., .0152, .0033]}
CAMERA = ((.7294, .1277, -.672, -1.8719), (-.684, .1362, -.7166, -2.0406), (0., .9824, .1866, .4941))


def absorption(name, chord):
    """The interface tint of the asset (one factor per crossing, two crossings) as absorption over the mean chord."""
    return (-2 * np.log(np.asarray(TINT[name])) / chord).tolist()


def build(mi, scale=.05, resolution=512, optical=True, enlarge=1.):
    """(scene, media, dielectrics). optical=False: the yellow medium parts and the glass are left diffuse (a control).
    enlarge: the same scene that many times as large (the extinctions divided by it), so the same picture. For Mitsuba's own integrators: a ray that leaves a surface starts
    (1 + max |p|) 8.9e-5 off it, here up to 1.8e-4, and opaque parts lie 1e-4 to 1.5e-4 under the surface of the yellow ones (2.2 of worklog 144); the ray then starts outside
    the medium while the integrator takes it to be inside. From 100 on the offset is half as large against the scene. The package takes 1e-5 at a medium ("offset" below)."""
    import json
    parts = json.loads((PARTS / "scene.json").read_text(encoding="utf8"))["parts"]
    T = mi.ScalarTransform4f
    rgb = lambda v: {"type": "rgb", "value": [float(x) for x in v]}
    # Mitsuba's volpathmis loses the light of a channel whose extinction is exactly zero (red in glass_red: 0.045 on the lamp of the cab, 0.221 with a thousandth
    # of the largest extinction and with the tint at the interfaces; WL140A, 5.9). Only the reference reads these volumes; the package has sigma_a below.
    volume = lambda s, a: {"type": "homogeneous", "scale": float(max(max(s), 1e-9)) / enlarge, "sigma_t": rgb(np.maximum(np.asarray(s) / max(max(s), 1e-9), 1e-3)),
                           "albedo": rgb(a)}
    pose = np.eye(4)
    pose[:3] = CAMERA
    eye, back, up = pose[:3, 3], pose[:3, 2], pose[:3, 1]
    d = {"type": "scene",
         "sensor": {"type": "perspective", "fov": 45., "to_world": T.look_at(origin=(enlarge * eye).tolist(), target=(enlarge * (eye - back)).tolist(), up=up.tolist()), "near_clip": 1e-2 * enlarge, "far_clip": 1e4 * enlarge,
                    "film": {"type": "hdrfilm", "width": resolution, "height": resolution, "rfilter": {"type": "box"}}},
         "light": {"type": "rectangle", "to_world": T.scale(enlarge) @ T.translate([0, 0, 3]) @ T.rotate([1, 0, 0], 180) @ T.scale([.5, .5, 1]),
                   "bsdf": {"type": "diffuse", "reflectance": rgb([0, 0, 0])}, "emitter": {"type": "area", "radiance": rgb([75] * 3)}}}
    sigma, albedo = medium_parameters(scale)
    media, dielectrics = {}, {}
    for name, r in parts.items():
        shape = {"type": "ply", "filename": str(PARTS / f"{name}.ply"), "face_normals": True}
        if enlarge != 1:
            shape["to_world"] = T.scale(enlarge)
        if optical and name == "yellow":
            media[name] = dict(sigma=(sigma / enlarge).tolist(), albedo=albedo.tolist(), offset=1e-5 * enlarge)
            shape.update(bsdf={"type": "null"}, interior=volume(sigma, albedo))
        elif optical and name.startswith("glass"):
            sigma_a = absorption(name, 4 * r["volume"] / r["area"])
            dielectrics[name] = dict(ior=IOR, alpha=ALPHA, sigma_a=[x / enlarge for x in sigma_a])
            shape.update(bsdf={"type": "roughdielectric", "distribution": "ggx", "alpha": ALPHA, "int_ior": IOR, "ext_ior": 1.},
                         interior=volume(sigma_a, [0, 0, 0]))
        else:
            c, gloss = DIFFUSE.get(name.removesuffix("_open"), DIFFUSE["yellow_solid"])
            inner = {"type": "diffuse", "reflectance": rgb((1 - gloss) * np.asarray(c) + gloss * .8)}
            shape["bsdf"] = {"type": "twosided", "bsdf": inner} if name.endswith("_open") or name == "yellow_solid" else inner
        d[name] = shape
    return mi.load_dict(d), media, dielectrics
