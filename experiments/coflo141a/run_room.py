"""WL141A E5: canonical transport with the partition arms (protocol section of the worklog).

    python run_room.py --room cushion --out DIR [--only state_U,...]     units of one room, written as DIR/<unit>.npz
    python run_room.py --room sofa --out DIR --preview FILE.png          one low-sample view of the room, nothing else

The fixture, the transport, the readout and the camera are those of WL141 (experiments/coflo141: scene141,
run_transport), imported unchanged; only the partition of the mesh objects differs between the arms:

    C    WL141 candidate (grid partition), the patch size of the room
    U    atlas, the same patch size (texture coordinates of the asset passed to the carrier)
    Cm   WL141 candidate at the ladder patch size whose patch count on the object is closest to that of U
         (lib141a.matched_size); when that is the patch size of the room itself, Cm is C and is not run

Rooms: ``cushion`` is the room of WL141 R4 (LR3 cushion and the cube); ``sofa`` holds the LR3 sofa at its own size
against the back wall, seen by a wider camera. Every arm is read with A and R.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np, torch
import lib141a as L
from assets141a import Scene

ROOMS = {
    "cushion": dict(scene="lr3", mesh="Cushions_0001", size=0.125, extra=("cube",), sensor=None,
                    position=(-0.35, -0.2, 0.8), turn=0.0),
    "sofa": dict(scene="lr3", mesh="Sofa_0001", size=0.25, extra=(), turn=float(np.pi),
                 sensor=dict(fov=62.0, origin=(0.0, -1.45, 1.35), target=(0.0, 0.9, 0.45)), position=(0.0, 0.95, None)),
}
READOUTS = ("A", "R")
OPTIONS = {"candidate": L.CANDIDATE, "atlas": L.ATLAS}


def room(name):
    """(objects {name: (V, F, N, UV)}, poses {'rest': {name: pose}}, sizes, sensor) of a room."""
    import scene141 as S
    from fixtures141 import rotation
    spec = ROOMS[name]
    m = Scene(spec["scene"]).mesh(spec["mesh"])
    V = m["V"] - 0.5 * (m["V"].min(0) + m["V"].max(0))
    up = rotation((1, 0, 0), np.pi / 2)                    # the up axis of LR3 (y) to the z of the room
    R_ = rotation((0, 0, 1), spec["turn"]) @ up if spec["turn"] else up
    x, y, z = spec["position"]
    if z is None:                                           # on the floor
        z = float(-(V @ R_.T)[:, 2].min()) + 0.005
    objects = {name: (V, m["F"], m["N"], m["UV"])}
    poses = {name: S.pose(R_, (x, y, z))}
    sizes = {name: spec["size"]}
    if "cube" in spec["extra"]:
        objects["cube"] = S.cube_mesh(S.CUBE) + (None,)
        poses["cube"] = S.POSES["rest"]["cube"]
        sizes["cube"] = 0.35
    S.ALBEDO.setdefault(name, (.75, .75, .75))
    return objects, {"rest": poses}, sizes, spec["sensor"]


def fixture_class():
    import mitsuba as mi
    import scene141 as S
    from coflo.physical.mesh_scene import MeshSceneAdapter

    class Fixture(S.Fixture):
        """The WL141 fixture with texture coordinates on the mesh data, a carrier option set per arm and a sensor."""

        def __init__(self, options, *, sizes, resolution, meshes, poses, sensor=None):
            self.arm, self.pose_name = "mesh", "rest"
            self.meshes, self.poses = meshes, poses["rest"]
            self._tmp = tempfile.TemporaryDirectory()
            d = S.scene_dict("mesh", self.poses, {k: v[:3] for k, v in meshes.items()}, resolution, folder=self._tmp.name)
            if sensor:
                d["sensor"] = dict(type="perspective", fov=sensor["fov"], film=d["sensor"]["film"],
                                   to_world=mi.ScalarTransform4f.look_at(origin=list(sensor["origin"]), target=list(sensor["target"]), up=[0, 0, 1]))
            self.scene = mi.load_dict(d)
            self.adapter = MeshSceneAdapter(self.scene, S.WALL_PATCH, sizes=dict(sizes))
            specs = []
            for spec in self.adapter.specs:
                if spec.shape_id in meshes:
                    V, F, N, UV = meshes[spec.shape_id]
                    data = L.MeshData(V, F, N, UV) if options.get("partition") == "atlas" else L.MeshData(V, F, N)
                    spec = L.SurfaceSpec(spec.shape_id, "mesh", tuple(self.poses[spec.shape_id].reshape(-1).tolist()),
                                         spec.patch_size, data, **options)
                specs.append(spec)
            self.adapter.specs = specs
            self.carrier = L.SurfaceCarrier(specs, device="cuda")
            self.built_identity = self.carrier.identity
            self.built_patches = int(self.carrier.NP)
    return Fixture


def main():
    import run_transport as T
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", required=True, choices=tuple(ROOMS))
    ap.add_argument("--preview", default="")
    args = T.options(ap).parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    objects, poses, sizes, sensor = room(args.room)
    Fixture = fixture_class()
    size = ROOMS[args.room]["size"]

    def fixture(kind, pose, arm_sizes, carry, resolution=None):
        return Fixture(OPTIONS[kind], sizes=arm_sizes or sizes, resolution=resolution or args.resolution, meshes=objects, poses=poses, sensor=sensor)
    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fx = fixture("candidate", "rest", None, None, 256)
        img = np.asarray(mi.render(fx.scene, spp=64, integrator=mi.load_dict(dict(type="path", max_depth=8))))
        plt.imsave(args.preview, np.clip(img / (1 + img), 0, 1) ** (1 / 2.2))
        print("preview", args.preview, "patches", int(fx.carrier.NP), flush=True)
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # the matched arm: the WL141 candidate at the patch count of the atlas on the object
    mesh = objects[args.room]
    target = L.count_patches(mesh, size, L.ATLAS)
    own = L.count_patches(mesh[:3] + (None,), size, L.CANDIDATE)
    m_size, m_count, ladder = L.matched_size([mesh[:3] + (None,)], size, L.CANDIDATE, target)
    arms = {"C": ("candidate", sizes, READOUTS), "U": ("atlas", sizes, READOUTS)}
    if abs(m_size - size) > 1e-12:
        arms["Cm"] = ("candidate", dict(sizes, **{args.room: m_size}), READOUTS)
    (out_dir / "arms.json").write_text(json.dumps(dict(room=args.room, patch_size=size, object_patches=dict(C=own, U=target, Cm=m_count),
                                                       matched_size=m_size, ladder={f"{a:.6g}": b for a, b in ladder.items()},
                                                       arms=list(arms), sizes={a: v[1] for a, v in arms.items()}), indent=1))
    T.ARMS = arms
    todo = [("reference", "mesh", "rest", seed) for seed in T.REFERENCE_SEEDS]
    todo += [("state", arm, "rest", seed) for arm in arms for seed in T.STATE_SEEDS]
    todo += [("maps", arm, "rest", 0) for arm in arms]
    T.run(todo, args, dict(state=lambda *a: T.state_unit(*a, fixture=fixture), reference=lambda *a: T.reference_unit(*a, fixture=fixture),
                           maps=lambda *a: T.maps_unit(*a, fixture=lambda k, p, s, c: fixture(k, p, s, c, args.map_resolution))))


if __name__ == "__main__":
    main()
