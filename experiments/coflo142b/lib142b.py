"""WL142B harness library: the cushion room of WL141A (an asset mesh with texture coordinates and the cube) under
graded rigid edits, with the grid partition of WL141 and the UV atlas of WL141A (protocol: worklog 142B, section 3).

The records, the state build from them, the comparisons and the host parking are those of WL142 (lib142, unchanged).
Import after nothing else of Mitsuba: lib142 sets the variant.
"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo142"), str(HERE.parent / "coflo141a")]
import lib142 as L                                                   # noqa: E402  (frozen WL142 harness library)
from lib142 import S, mi, np, rotation, torch                        # noqa: E402
import lib141a as A1                                                 # noqa: E402  (arm options of WL141A)
import run_room as RR                                                # noqa: E402  (the rooms of WL141A)
from coflo.geometry.mesh import MeshData                             # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec      # noqa: E402
from coflo.physical.mesh_scene import MeshSceneAdapter               # noqa: E402

ROOM = "cushion"
ARMS = {"C": A1.CANDIDATE, "U": A1.ATLAS}        # C: grid partition of WL141; U: atlas, asset texture coordinates
READOUTS = ("A", "R")
READOUT = "R"                                    # the readout of the fidelity criterion (both arms, as in WL141A)
OBJECTS, _rest, SIZES, _sensor = RR.room(ROOM)   # {name: (V, F, N, UV)}, rest poses, patch sizes
REST = _rest["rest"]
NAMES = tuple(OBJECTS)                           # ("cushion", "cube")


def _shift(m, d):
    out = m.copy()
    out[:3, 3] += np.asarray(d, float)
    return out


_FAR = S.pose(rotation((2, -1, 1), 1.9) @ REST[ROOM][:3, :3], (-0.6, 0.3, 1.1))
POSES = {   # name -> {object: rest-to-world pose}
    "rest": REST,
    "nudge": {ROOM: _shift(REST[ROOM], (0.10, 0.05, 0.0)), "cube": REST["cube"]},
    "far": {ROOM: _FAR, "cube": REST["cube"]},
    "cube_turn": {ROOM: REST[ROOM], "cube": S.pose(rotation((0, 0, 1), 1.1), REST["cube"][:3, 3])},
    "both": {ROOM: _FAR, "cube": S.POSES["edit"]["cube"]},
}
EDITS = ("nudge", "far", "cube_turn", "both")
CHAIN = ("nudge", "far", "both")
MOVED = dict(nudge=(ROOM,), far=(ROOM,), cube_turn=("cube",), both=(ROOM, "cube"))


class Fixture(S.Fixture):
    """The WL141 fixture with the room's meshes (texture coordinates on the mesh data for the atlas arm). The mesh
    carrier is constructed at the rest pose and moved by set_pose (S.Fixture.move)."""

    def __init__(self, options, pose_name, resolution):
        self.arm, self.pose_name = "mesh", pose_name
        self.meshes, self.poses = OBJECTS, POSES[pose_name]
        self._tmp = tempfile.TemporaryDirectory()
        self.scene = mi.load_dict(S.scene_dict("mesh", self.poses, {k: v[:3] for k, v in OBJECTS.items()}, resolution, folder=self._tmp.name))
        self.adapter = MeshSceneAdapter(self.scene, S.WALL_PATCH, sizes=dict(SIZES))
        specs = []
        for spec in self.adapter.specs:
            if spec.shape_id in OBJECTS:
                V, F, N, UV = OBJECTS[spec.shape_id]
                data = MeshData(V, F, N, UV) if options.get("partition") == "atlas" else MeshData(V, F, N)
                spec = SurfaceSpec(spec.shape_id, "mesh", tuple(REST[spec.shape_id].reshape(-1).tolist()), spec.patch_size, data, **options)
            specs.append(spec)
        self.adapter.specs = specs
        self.carrier = SurfaceCarrier(specs, device="cuda")
        self.built_identity = self.carrier.identity
        self.built_patches = int(self.carrier.NP)


def fixture(arm, pose, resolution=256):
    """The fixture of one arm at one pose, with the response compiled from the seeded stream of WL142."""
    S.ALBEDO.setdefault(ROOM, (.75, .75, .75))
    fx = Fixture(ARMS[arm], pose, resolution)
    torch.manual_seed(L.OPERATOR_SEED)
    torch.cuda.manual_seed_all(L.OPERATOR_SEED)
    fx.operators()
    fx.pose_update_s = fx.move() if pose != "rest" else 0.0
    return fx


def moved_patches(fx, edit):
    car = fx.carrier
    m = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
    for name in MOVED[edit]:
        m |= car.patch_surface == car.index[name]
    return m.cpu().numpy()


def groups(car):
    """Patch masks of the sender / receiver groups: each object, and the walls."""
    out = {name: car.patch_surface == car.index[name] for name in NAMES}
    walls = torch.ones(car.NP, dtype=torch.bool, device=car.device)
    for m in out.values():
        walls &= ~m
    out["walls"] = walls
    return out
