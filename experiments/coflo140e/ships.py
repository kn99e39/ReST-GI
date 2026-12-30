"""ships.py: worklog 140E: the three Spaceship scenes of the comparison (original, pillars, floor) for the training of their generators, on the present code and the partition of worklog 141B. After results/spaceship/three/three.py of the session
that cut the carriers; the scene class itself is experiments/coflo158/ship.py.

SHIPS_KEPT: folder with <scene>/spaceship_carrier.pt, <scene>/canopy.pt and the compiled responses. COFLO158_PARTS: the folder of worklog 140A with spaceship_glass/ (sizes, the boundary network of the glass)."""
import math, os, sys
from pathlib import Path
from types import SimpleNamespace                                       # noqa: F401

R = Path(__file__).resolve().parents[2]; KEPT = Path(os.environ.get("SHIPS_KEPT", R / "results/spaceship/three")); sys.path[:0] = [str(R), str(R / "experiments/coflo158")]
import coflo                                                            # noqa: E402, F401  (first: sets the environment of Dr.Jit)
import drjit as dr                                                      # noqa: E402
if not hasattr(dr.JitFlag, "AtomicReduceLocal"): dr.JitFlag.AtomicReduceLocal = None; _set = dr.set_flag; dr.set_flag = lambda f, v: None if f is None else _set(f, v)     # (Dr.Jit 0.4.6 on LabServer69 has no such flag)
import ship as S                                                        # noqa: E402
import mitsuba as mi                                                    # noqa: E402
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
scenes, say, path_of = S.scenes, S.say, S.path_of
FILES = dict(original="datasets/Spaceship/scene.xml", pillars="datasets/SpaceshipPillars/scene_pillars.xml", floor="datasets/SpaceshipPillars/scene_pillars_floor.xml")
RANGE = dict(x=1., z=1., rise=.6, turn=180.)                            # of the placements of the training: shifts and rise of the ship in the scene's units, turn in degrees about the upright axis through its middle (worklog 140C)
FRAME0 = [0., .15, 0., 30.]                                             # path_of(0) in these numbers
SEEDS = dict(rest=1600, rest_held=1610, many=1601, held=1602)


class Three(S.Ship):
    def __init__(self, which, size=(640, 360)):
        P = scenes.protocol(R / "experiments/coflo140/atlas_spaceship_glass.json"); what = torch.load(S.PARTS / "spaceship_glass" / "spaceship_carrier.pt", map_location="cpu", weights_only=False)["what"]
        P.update(out=str(KEPT / which), surface_budget=None, sizes={n: max(size * 4, P["patch_size"]) if size > P["patch_size"] else size for n, size in zip(what["shapes"], what["sizes"])})
        self.which, self.P, self.kept, self.glass = which, P, KEPT / which, True; S.KEPT = KEPT / which; scenes.SCENES["spaceship"] = dict(path=str(R / FILES[which]), resolution=size); self.adapter = scenes.adapter(P, mi)

        def none(): raise SystemExit(f"no carrier of {which}")
        self.carrier = car = scenes.kept_carrier(P, self.adapter, none); self.groups = S.MaterialGroups(self.adapter, car)
        self.clear = torch.tensor([s.shape_id in getattr(self.adapter, "boundaries", {}) for s in car.specs], device="cuda")[car.patch_surface]; shapes = self.adapter.mitsuba_scene.shapes()
        self.moving = [s.id() for s in shapes if not (s.id().startswith(("Backdrop", "Pillar_")) or not s.is_mesh())]; box = [s.bbox() for s in shapes if s.id() in self.moving]
        self.middle = (np.min([np.array(b.min) for b in box], 0) + np.max([np.array(b.max) for b in box], 0)) / 2; say(which, car.NP, "patches,", len(self.moving), "shapes move about", self.middle.round(3))

    def stand(self, v, mitsuba=False):
        dx, rise, dz, turn = v; a = math.radians(turn); T, M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]), np.eye(4)
        M[:3, :3], M[:3, 3] = T, self.middle - T @ self.middle + np.array([dx, rise, dz]); self.adapter.place(self.carrier, {n: M for n in self.moving}, mitsuba=mitsuba)


def drawn(what, index):
    """(dx, rise, dz, turn) of record ``index`` of a set; rest: always frame 0."""
    if what.startswith("rest"): return list(FRAME0)
    u = np.random.default_rng([SEEDS[what], index]).random(4); return [RANGE["x"] * (2 * u[0] - 1), RANGE["rise"] * u[1], RANGE["z"] * (2 * u[2] - 1), RANGE["turn"] * (2 * u[3] - 1)]


def opened(which):
    """(ship, its renderer without a generator as it is by default, depth)."""
    s = Three(which).compile(); d = s.canopy(); s.stand(FRAME0, mitsuba=True); return s, s.renderer(None, medium=d, reconstructor=None), int(s.P["depth"])
