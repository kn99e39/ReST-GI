"""WL142B Amendment 1: arm X, the atlas on an object whose charts come from its texture coordinates.

    python run_uv_object.py --arm X --out results/coflo142b/amend1

On the cushion of the primary run the atlas rejects the asset's texture coordinates (WL141A: 99.8 % of its area is in
geometry charts), so the primary arm U exercises the atlas's geometry charts. This arm puts a latitude-longitude UV sphere
(controls141a.uv_sphere, radius 0.3, 64 x 128 segments) in the cushion's place; the atlas keeps its texture coordinates
on most of the area (chart kind uv_part). Everything else is the primary run's: run_edit_b.run_seed unchanged, the same
edits, budgets and seeds. Also writes <out>/charts.json (area share per chart kind, this object and the cushion).
"""
import json
import sys
from pathlib import Path

import lib142b as B
from lib142b import A1, L, S, np, rotation
import controls141a as K
from coflo.geometry.atlas import KINDS, AtlasOptions, build_atlas
import run_edit_b as R

NAME, RADIUS, SEGMENTS, SIZE = "uvsphere", 0.3, (64, 128), 0.125


def kinds(mesh, size):
    at = build_atlas(*mesh, size, AtlasOptions())
    area = np.bincount(at["p_kind"], weights=at["p_area"], minlength=len(KINDS))
    return dict(triangles=int(len(mesh[1])), patches=int(at["G"]), area_share={k: float(a / area.sum()) for k, a in zip(KINDS, area)},
                patches_by_kind={k: int(n) for k, n in zip(KINDS, np.bincount(at["p_kind"], minlength=len(KINDS)))})


def install():
    """Replace the cushion of lib142b by the UV sphere: objects, poses and the single arm X."""
    cushion = B.OBJECTS[B.ROOM]
    mesh = K.uv_sphere(RADIUS, *SEGMENTS)
    cube, rest = B.REST["cube"], S.pose(np.eye(3), (-0.35, -0.2, 0.8))
    far = S.pose(rotation((2, -1, 1), 1.9), (-0.6, 0.3, 1.1))
    nudge = rest.copy()
    nudge[:3, 3] += (0.10, 0.05, 0.0)
    charts = {NAME: kinds(mesh, SIZE), "cushion": kinds(cushion, B.SIZES[B.ROOM])}
    B.ROOM, B.NAMES = NAME, (NAME, "cube")
    B.OBJECTS = {NAME: mesh, "cube": B.OBJECTS["cube"]}
    B.SIZES = {NAME: SIZE, "cube": B.SIZES["cube"]}
    B.REST = {NAME: rest, "cube": cube}
    B.POSES = {"rest": B.REST, "nudge": {NAME: nudge, "cube": cube}, "far": {NAME: far, "cube": cube},
               "cube_turn": {NAME: rest, "cube": S.pose(rotation((0, 0, 1), 1.1), cube[:3, 3])},
               "both": {NAME: far, "cube": S.POSES["edit"]["cube"]}}
    B.MOVED = dict(nudge=(NAME,), far=(NAME,), cube_turn=("cube",), both=(NAME, "cube"))
    B.ARMS = {"X": A1.ATLAS}
    return charts


if __name__ == "__main__":
    charts = install()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "charts.json").write_text(json.dumps(charts, indent=1))
    print(json.dumps(charts), flush=True)
    R.main()
