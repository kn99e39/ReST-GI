"""three.py: the three Spaceship scenes (original, pillars, floor; datasets/Spaceship, datasets/SpaceshipPillars) for the first-hit renderer, on the partition of WL141B (cut.py). Everything as experiments/coflo158/ship.py has it, but for the scene
file, the carrier, and that the pillars stand."""
import math, os, sys
from pathlib import Path
R = Path("C:/Projects/ReST-GI"); O = Path(os.environ.get("THREE_KEPT", R / "results/spaceship/three"))
sys.path[:0] = [str(Path(os.environ.get("THREE_CODE", R)) / "experiments/coflo158")]
import ship as S
import mitsuba as mi, numpy as np, torch
scenes = S.scenes
FILES = dict(original="datasets/Spaceship/scene.xml", pillars="datasets/SpaceshipPillars/scene_pillars.xml", floor="datasets/SpaceshipPillars/scene_pillars_floor.xml")


def protocol(name):
    which, _, fine = name.partition("_fine")
    P = scenes.protocol(R / "experiments/coflo140/atlas_spaceship_glass.json")
    what = torch.load(S.PARTS / "spaceship_glass" / "spaceship_carrier.pt", map_location="cpu", weights_only=False)["what"]
    sizes = {n: max(size * 4, P["patch_size"]) if size > P["patch_size"] else size for n, size in zip(what["shapes"], what["sizes"])}
    sizes = {n: v / float(fine or 1) if n.startswith("Backdrop") else v for n, v in sizes.items()}
    P.update(out=str(O / name), surface_budget=None, sizes=sizes)
    return P


class Three(S.Ship):
    def __init__(self, which, size=(640, 360)):
        self.which, self.P, self.kept, self.glass = which, protocol(which), O / which, True
        S.KEPT = O / which                                                                          # (the compiled responses: the numbers of the materials differ from scene to scene)
        scenes.SCENES["spaceship"] = dict(path=str(R / FILES[which.partition("_fine")[0]]), resolution=size)
        self.adapter = scenes.adapter(self.P, mi)

        def none():
            raise SystemExit(f"no carrier of {which}: cut.py makes it")
        self.carrier = car = scenes.kept_carrier(self.P, self.adapter, none)
        self.groups = S.MaterialGroups(self.adapter, car)
        clear = torch.tensor([s.shape_id in getattr(self.adapter, "boundaries", {}) for s in car.specs], device="cuda")
        self.clear = clear[car.patch_surface]
        shapes = self.adapter.mitsuba_scene.shapes()
        stand = lambda s: s.id().startswith(("Backdrop", "Pillar_")) or not s.is_mesh()
        self.moving = [s.id() for s in shapes if not stand(s)]
        box = [s.bbox() for s in shapes if s.id() in self.moving]
        self.middle = (np.min([np.array(b.min) for b in box], 0) + np.max([np.array(b.max) for b in box], 0)) / 2
        S.say(which, car.NP, "patches on", len(car.specs), "surfaces,", len(self.groups), "materials,", len(self.moving), "shapes move about", self.middle.round(3))


def references(which):
    which = which.partition("_fine")[0]
    return references_of(which)


def references_of(which):
    """{frame: image}: path tracing, 32,768 samples (C:/Projects/NRC_Scenes)."""
    at = "C:/Projects/NRC_Scenes/Scenes/runs/reference_"
    if which == "original":
        return S.references()
    return {k: np.load(f"{at}pillars{'floor' if which == 'floor' else ''}_{k}.npz")[f"frame_{k}"].astype(np.float64) for k in (0, 16, 32)}
