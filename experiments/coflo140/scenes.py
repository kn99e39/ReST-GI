"""WL140 target scenes: where the unchanged originals live and how each is loaded.

Paths are resolved from the environment (COFLO140_LR3, COFLO140_BMW27) or the default locations of the
machine in use; the Spaceship scene is in the repository. Nothing here edits a scene.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()

SCENES = {
    # Bitterli living-room-3, TransGI conversion (11 glass shapes removed by that conversion, see WL114A)
    "lr3": dict(path=os.environ.get("COFLO140_LR3", str(HOME / "TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml")),
                resolution=(640, 360)),
    # BMW27, WL118B export, no-glass scene with face normals (the 19,882-patch scene of mesh102)
    "bmw27": dict(path=os.environ.get("COFLO140_BMW27", str(HOME / "bmw27_scenes/scene_v2_noglass/scene_bmw27_noglass.xml")),
                  resolution=(640, 360)),
    # Bitterli spaceship (datasets/Spaceship, CC0)
    "spaceship": dict(path=str(ROOT / "datasets/Spaceship/scene.xml"), resolution=(1280, 720)),
}


def _devroom(mi, width, height):
    """Development scene (not a target scene, no result is reported on it): a small room of rectangles, open towards
    the camera, with four cubes (diffuse; GGX rough conductor without Fresnel, inside the learned family; Beckmann rough conductor and
    rough plastic, outside it), a ceiling area light and
    a weak constant environment. It exercises both operator arms, mixed emitters and a non-square film in seconds."""
    T = mi.ScalarTransform4f
    rgb = lambda v: {"type": "rgb", "value": v}
    diffuse = lambda v: {"type": "diffuse", "reflectance": rgb(v)}
    rx = lambda deg: T.rotate([1, 0, 0], deg)
    ry = lambda deg: T.rotate([0, 1, 0], deg)
    white = diffuse([.7, .7, .7])
    return mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 8},
        "sensor": {"type": "perspective", "fov": 42., "to_world": T.look_at(origin=[0, 0, 4.2], target=[0, -.1, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": width, "height": height, "rfilter": {"type": "box"}},
                   "sampler": {"type": "independent", "sample_count": 16}},
        "environment": {"type": "constant", "radiance": rgb([.15, .18, .25])},
        "floor": {"type": "rectangle", "to_world": T.translate([0, -1, 0]) @ rx(-90), "bsdf": white},
        "ceiling": {"type": "rectangle", "to_world": T.translate([0, 1, 0]) @ rx(90), "bsdf": white},
        "back": {"type": "rectangle", "to_world": T.translate([0, 0, -1]), "bsdf": white},
        "left": {"type": "rectangle", "to_world": T.translate([-1, 0, 0]) @ ry(90), "bsdf": diffuse([.6, .15, .12])},
        "right": {"type": "rectangle", "to_world": T.translate([1, 0, 0]) @ ry(-90), "bsdf": diffuse([.14, .45, .16])},
        "light": {"type": "rectangle", "to_world": T.translate([0, .98, 0]) @ rx(90) @ T.scale([.3, .3, 1.]),
                  "bsdf": diffuse([0., 0., 0.]), "emitter": {"type": "area", "radiance": rgb([18., 16., 13.])}},
        "cube_diffuse": {"type": "cube", "to_world": T.translate([-.45, -.7, -.3]) @ ry(25) @ T.scale(.3), "bsdf": diffuse([.5, .5, .65])},
        "cube_metal": {"type": "cube", "to_world": T.translate([.45, -.6, -.1]) @ ry(-20) @ T.scale([.25, .4, .25]),
                       "bsdf": {"type": "roughconductor", "distribution": "ggx", "alpha": .3, "material": "none",
                                "specular_reflectance": rgb([.9, .75, .4])}},
        "cube_metal_beckmann": {"type": "cube", "to_world": T.translate([-.55, -.85, .5]) @ ry(10) @ T.scale(.15),
                                "bsdf": {"type": "roughconductor", "distribution": "beckmann", "alpha": .2, "material": "none",
                                         "specular_reflectance": rgb([.03, .6, .7])}},
        "cube_plastic": {"type": "cube", "to_world": T.translate([0, -.85, .45]) @ ry(40) @ T.scale(.15),
                         "bsdf": {"type": "roughplastic", "alpha": .2, "diffuse_reflectance": rgb([.2, .3, .6])}},
    })


SCENES["devroom"] = dict(path="experiments/coflo140/scenes.py:_devroom", resolution=(96, 64), build=_devroom)


def load(name, mi):
    """Load an original scene at its evaluation resolution. Mitsuba 3.5.1 keeps one shape per XML shape."""
    entry = SCENES[name]
    width, height = entry["resolution"]
    if "build" in entry:
        return entry["build"](mi, width, height)
    return mi.load_file(entry["path"], resx=width, resy=height)
