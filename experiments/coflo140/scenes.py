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


def _devroom(mi, width, height, **more):
    """Development scene (not a target scene, no result is reported on it): a small room of rectangles, open towards
    the camera, with four cubes (diffuse; GGX rough conductor without Fresnel, inside the learned family; Beckmann rough conductor and
    rough plastic, outside it), a ceiling area light and
    a weak constant environment. It exercises both operator arms, mixed emitters and a non-square film in seconds. more: further shapes."""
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
        **more,
    })


SCENES["devroom"] = dict(path="experiments/coflo140/scenes.py:_devroom", resolution=(96, 64), build=_devroom)


def _devglass(mi, width, height):
    """The development room with a further small cube on its floor under a thin closed dome of nearly smooth glass (in the manner of the cockpit canopy of Spaceship)."""
    import tempfile
    import numpy as np
    n, m, R, r = 64, 24, .24, .23                               # segments around, rings of either face, outer and inner radius
    angle = np.concatenate([np.linspace(0, np.pi / 2, m + 1)[1:], np.linspace(np.pi / 2, 0, m + 1)[:-1]])
    radius = np.concatenate([np.full(m, R), np.full(m, r)])
    turn = 2 * np.pi * np.arange(n) / n
    ring = np.stack([np.outer(radius * np.sin(angle), np.cos(turn)), np.repeat((radius * np.cos(angle))[:, None], n, 1), -np.outer(radius * np.sin(angle), np.sin(turn))], -1)
    V = np.concatenate([[[0, R, 0]], ring.reshape(-1, 3), [[0, r, 0]]]) + np.array([.5, -.995, .6])
    at, k = lambda i, j: 1 + i * n + j % n, np.arange(n)
    F = [np.stack([0 * k, at(0, k), at(0, k + 1)], 1), np.stack([0 * k + len(V) - 1, at(2 * m - 1, k + 1), at(2 * m - 1, k)], 1)]
    for i in range(2 * m - 1):
        F += [np.stack([at(i, k), at(i + 1, k), at(i + 1, k + 1)], 1), np.stack([at(i, k), at(i + 1, k + 1), at(i, k + 1)], 1)]
    F = np.concatenate(F)
    mesh = mi.Mesh("dome", len(V), len(F))
    p = mi.traverse(mesh)
    p["vertex_positions"], p["faces"] = np.ravel(V).astype(np.float32), np.ravel(F).astype(np.uint32)
    p.update()
    path = str(Path(tempfile.mkdtemp()) / "dome.ply")
    mesh.write_ply(path)
    T = mi.ScalarTransform4f
    return _devroom(mi, width, height, cube_small={"type": "cube", "to_world": T.translate([.5, -.93, .6]) @ T.rotate([0, 1, 0], 30) @ T.scale(.069),
                                                   "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [.6, .45, .2]}}},
                    dome={"type": "ply", "filename": path, "bsdf": {"type": "roughdielectric", "distribution": "ggx", "alpha": .01, "int_ior": 1.5, "ext_ior": 1.}})


SCENES["devglass"] = dict(path="experiments/coflo140/scenes.py:_devglass", resolution=(96, 64), build=_devglass)


def protocol(path):
    """A scene protocol. One that names another file under "base" holds only what differs from it: top-level entries, and
    single settings of "training"; the frozen files of WL140 stay as they are."""
    import json
    P = json.loads(Path(path).read_text(encoding="utf8"))
    if "base" in P:
        base = protocol(Path(path).parent / P["base"])
        P = {**base, **P, "training": {**base.get("training", {}), **P.get("training", {})}}
    if isinstance(P.get("layout_rule"), str):
        P["layout_rule"] = json.loads((Path(path).parent / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    return P


def partition(P):
    """Chart options of the mesh surfaces of a protocol (MeshSceneAdapter mesh=): its entry "mesh", for example
    {"partition": "atlas", "atlas": {"min_fraction": 0.25}}. The protocols of WL140 have none: they were frozen on the grid partition."""
    options = dict(P.get("mesh") or dict(partition="grid"))
    if isinstance(options.get("atlas"), dict):
        from coflo.geometry.atlas import AtlasOptions
        options["atlas"] = AtlasOptions(**options["atlas"])
    return options


def adapter(P, mi):
    """The scene adapter of a protocol. Its entry "glass", {shape id: {"ior", "alpha", "max_internal"}}, names closed transmissive shapes that take
    part in the transport: their boundaries are carrier surfaces too, and their response is the excursion through them
    (coflo.physical.optical_scene). A transmissive shape that is not named ends the light that meets it, as in the protocols of WL140."""
    options = dict(back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=partition(P))
    if P.get("glass"):
        from coflo.physical.optical_scene import OpticalSceneAdapter
        return OpticalSceneAdapter(load(P["scene"], mi), P["patch_size"], dielectrics=P["glass"], **options)
    from coflo.physical.mesh_scene import MeshSceneAdapter
    return MeshSceneAdapter(load(P["scene"], mi), P["patch_size"], **options)


def _kept(P, adapter, name, build, **more):
    """build(), kept in the protocol's folder as <scene>_<name>.pt under the description of the configuration it belongs to."""
    import os
    import torch
    path = ROOT / P["out"] / f"{P['scene']}_{name}.pt"
    what = dict(mesh=P["mesh"], sizes=[float(x.patch_size) for x in adapter.specs], shapes=[x.shape_id for x in adapter.specs], **more)
    if path.exists():
        d = torch.load(path, map_location="cuda", weights_only=False)
        if d["what"] != what:
            raise SystemExit(f"{path} holds the {name} of another configuration")
        return d[name]
    x = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"what": what, name: x}, tmp)
    tmp.replace(path)
    return x


def kept_carrier(P, adapter, build):
    """The carrier of a protocol, kept in its folder: the atlas of a scene of millions of triangles takes minutes, and every
    process of a run then has the same patches. WL140's own protocols (no "mesh" entry) keep nothing."""
    car = _kept(P, adapter, "carrier", build) if P.get("mesh") else build()
    if not hasattr(car, "world"):                       # kept before WL148A, which gave the class the poses on the host as well; the patches are the same
        car.world = [tuple(x.cpu() for x in pose) for pose in car._matrices]
    import coflo.geometry.surfaces as surfaces
    car.world[:] = [tuple(x.cpu() for x in pose) for pose in car.world]         # on the host, also when the file was read to the device
    if hasattr(surfaces, "_OnDevice") and isinstance(car._matrices, list):      # kept before WL152: the poses on the device follow those on the host since
        car._matrices = surfaces._OnDevice(car.world, car.device)
    return car


def kept_fractions(P, adapter, car):
    """(F, open fraction) of coflo.transport.relations.form_factors, an input of GlobalGenerator, kept beside the carrier: these
    scenes have one configuration, and finding the starts of the rays on the atlas takes 3 to 10 minutes. Every training and
    every evaluation of the scene then reads the same estimate."""
    from coflo.transport.relations import form_factors
    seed = P.get("fraction_seed", 140500)
    return _kept(P, adapter, "fractions", lambda: form_factors(adapter, car, P["relation_rays"], seed), rays=P["relation_rays"], seed=seed, patches=car.NP)


def kept_reach(P, adapter, car):
    """What the places of every patch see (coflo.transport.cell_relation.places_seen), an input of a GlobalGenerator with sight; kept like the fractions."""
    from coflo.transport.cell_relation import places_seen, trace_rays
    seed = P.get("fraction_seed", 140500) + 1
    return _kept(P, adapter, "reach", lambda: places_seen(trace_rays(adapter, car, P["relation_rays"], seed), car), rays=P["relation_rays"], seed=seed, patches=car.NP)


def patch_geometry(P, adapter, car, mats, ops, frame, sight=False):
    """The PatchGeometry of an atlas protocol from what is kept of the scene; sight: with what the places of its patches see."""
    from coflo.training.global_training import patch_response_features
    from coflo.transport.generator import PatchGeometry
    return PatchGeometry(car, *kept_fractions(P, adapter, car), patch_response_features(car, mats.group_scale, ops, mats.features), frame,
                         kept_reach(P, adapter, car) if sight else None)


def layout_file(P, path):
    """The file a run keeps its layout decisions in. The lattice sizes of the material groups belong to the materials, so they hold on
    any partition: a protocol with "frozen_parts" starts from the decisions of that folder (copied, never rewritten there)."""
    import shutil
    path, frozen = Path(path), ROOT / P["frozen_parts"] / Path(path).name if P.get("frozen_parts") else None
    if frozen is not None and frozen.exists() and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(frozen, path)
    return path


def load(name, mi):
    """Load an original scene at its evaluation resolution. Mitsuba 3.5.1 keeps one shape per XML shape."""
    entry = SCENES[name]
    width, height = entry["resolution"]
    if "build" in entry:
        return entry["build"](mi, width, height)
    return mi.load_file(entry["path"], resx=width, resy=height)
