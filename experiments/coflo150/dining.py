"""dining.py: the Dining Room of the Dynamic Neural Radiosity release (Su et al. 2024; geometry by Wig42 through Bitterli's resources, CC BY 3.0) in the canonical
first-hit pipeline: the scene, its moving parts, its carrier, responses and renderer. The files of the scene are read where the dataset tooling put them and are
not changed.

    Room(width, height)            the loaded scene with everything that belongs to its surfaces
      .place(v)                    moves the parts of the release's animation; v: five numbers in [0, 1]
      .renderer(generator, local)  coflo.rendering.first_hit.FirstHitRenderer

Moving parts (animation.json, "translate"): two ceramic pieces on the table along z and along x, the painting along y, each of the two lamps with its cord and
socket along y. The release also turns the environment map and changes the walls' colour: neither is a motion of an object, both are left as the scene has them."""

import functools
import json
import os
import sys
import time
from pathlib import Path

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import drjit as dr
import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb")
dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                        # wrong float32 sums on the RTX 5080 with this Dr.Jit
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("COFLO150_DEVICE", .75)))        # the card drives a display as well: a run fails before it spills to the host

from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.training.global_training import patch_response_features      # noqa: E402
from coflo.transport.generator import response_features                 # noqa: E402
from coflo.transport.operator import AngularCompiler, RotationOperator, SpatialWeights   # noqa: E402

FOLDER = Path(os.environ.get("COFLO150_SCENE", Path.home() / "ReST-GI-Datasets/external/original/dnr_repo/repo/scenes/dining-room"))
KEPT = Path(os.environ.get("COFLO150_RESPONSES", Path(__file__).resolve().parents[2] / "results" / "coflo150" / "responses"))        # the compiled responses, kept
REST = (.5, .4, .6, .7, .2)                                             # the placement of the release's config.json (its first two numbers but one are the walls' colour)


@functools.lru_cache(maxsize=1)
def moves():
    """[(shapes, translation at 0, translation at 1)] of the animation. Kept: until worklog 156 the file was read at every frame, within the time of the frame."""
    d = json.loads((FOLDER / "animation.json").read_text(encoding="utf8"))
    return [(m["shape_names"], np.array(m["start"], np.float64), np.array(m["end"], np.float64)) for m in d["translate"]]


def placement(v):
    """{shape id: [4, 4]} of the moving shapes at v: the translations of a shape that has several add up."""
    out = {}
    for x, (names, a, b) in zip(v, moves(), strict=True):
        for name in names:
            out.setdefault(name, np.eye(4))[:3, 3] += a + float(x) * (b - a)
    return out


class Room:
    def __init__(self, width=512, height=512, patch_size=.5, budget=None, per_node=64, log=print):
        t0 = time.time()
        self.log = log
        self.scene = mi.load_file(str(FOLDER / "scene.xml"), resx=int(width), resy=int(height))
        log(f"scene loaded in {time.time() - t0:.1f} s")
        self.adapter = MeshSceneAdapter(self.scene, patch_size, budget=budget, mesh=dict(partition="atlas"))
        self.carrier = car = SurfaceCarrier(self.adapter.specs, device="cuda")
        log(f"{car.NP} patches on {len(self.adapter.specs)} surfaces after {time.time() - t0:.1f} s")
        self.groups = MaterialGroups(self.adapter, car)
        self.seconds = dict(carrier=time.time() - t0)

    def compile(self, per_node=1024, seed=7, folder=KEPT):
        """The responses of the material groups (the scene's own BSDFs) in rotation form, their descriptors for the generator, and the spatial weights. The compiled
        responses do not depend on the partition; they are kept in ``folder``."""
        t0, car = time.time(), self.carrier
        reps = self.groups.representatives(per_group=1, seed=seed)
        self.operators, features = {}, {}
        for g in sorted(reps):
            info = self.groups.info[g]
            path = Path(folder) / f"{info['id']}_{per_node}_{seed}.pt"
            if path.is_file():
                d = torch.load(path, map_location="cuda", weights_only=False)
                op = object.__new__(RotationOperator)
                op.nz, op.nphi, op.shape, op.spectrum = car.nz, car.nphi, d["shape"], d["spectrum"]
                self.operators[g], features[g] = op, d["features"]
                continue
            p, q, scale = reps[g][0]
            K = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(self.adapter, car, p, q, scale, seed=seed + g)], per_node, seed=seed + 31 * g)
            features[g] = response_features(K)
            self.operators[g] = op = RotationOperator(K, car.nz, car.nphi)
            self.log(f"group {g} {info['bsdf']} {info['id']}: {len(info['surfaces'])} surfaces, albedo {[round(float(x), 3) for x in features[g][8:11]]}")
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(shape=op.shape, spectrum=op.spectrum, features=features[g], bsdf=info["text"]), path)
            del K
        self.spatial = SpatialWeights(car, 7, 5, self.groups.group_scale, per_node=64, seed=seed + 1)
        self.features = patch_response_features(car, self.groups.group_scale, self.operators, features)
        lo, hi = self.centres().min(0).values, self.centres().max(0).values
        self.frame = ((lo + hi) / 2).tolist(), float((hi - lo).max() / 2)
        self.seconds["responses"] = time.time() - t0
        return self

    def centres(self):
        car = self.carrier
        n = car.NP
        return car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"), torch.full((n, 4), .5, dtype=torch.float64, device="cuda"))[0]

    def place(self, v):
        self.adapter.place(self.carrier, placement(v))

    def renderer(self, generator, **settings):
        """small: of the scripts of worklogs 150 to 155A, which name it: None is what it was, states with every direction; the economy itself is gone since worklog 156A. They ask for the sky from the points and for links from clusters where they want them: both are defaults since worklogs 151A and 154B."""
        if "small" in settings:
            if settings.pop("small") is not None:
                raise ValueError("small= went with worklog 156A, for price=: a script that needs it runs on the commit of its worklog")
            settings.setdefault("price", None), settings.setdefault("sky", None), settings.setdefault("clusters", False)
        return FirstHitRenderer(self.adapter, self.carrier, self.operators, self.spatial, generator, (self.features, self.frame), **settings)


def bound(gigabytes=24):
    """Says how much memory this process has used at most (the runner bounds it)."""
    return f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.1f} GB"


def end(code=0):
    sys.stdout.flush()
    os._exit(code)
