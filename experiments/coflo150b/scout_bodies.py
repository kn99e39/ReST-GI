"""scout_bodies.py out.json: which bodies of the Dining Room's two-sided meshes are closed. Host only (Mitsuba's scalar variant: no device memory).

coflo.physical.mesh_scene gives the back side of a two-sided mesh patches when the mesh as a whole is not closed (coflo.geometry.mesh.closed: every welded edge
shared by exactly two triangles). A shape of this scene is often several bodies (the legs and the frame of a chair). Here every such shape is taken apart into
its connected bodies (vertices welded at 1e-6 as closed() does) and each body is tested by the same rule."""
import json
import os
import sys
from pathlib import Path

import mitsuba as mi
import numpy as np

mi.set_variant("scalar_rgb")
FOLDER = Path(os.environ.get("COFLO150_SCENE", Path.home() / "ReST-GI-Datasets/external/original/dnr_repo/repo/scenes/dining-room"))


def bodies(V, F, weld=1e-6):
    """[(triangles, area, closed, boundary edges, edges shared by more than two)] of the connected bodies of a mesh."""
    _, inverse = np.unique(np.round(V / weld).astype(np.int64), axis=0, return_inverse=True)
    W = np.asarray(inverse).reshape(-1)[F]
    keep = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 2] != W[:, 0])
    W, F = W[keep], F[keep]
    parent = np.arange(W.max() + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in W:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    root = np.array([find(x) for x in W[:, 0]])
    area = .5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    out = []
    for r in np.unique(root):
        w = W[root == r]
        edges = np.sort(np.concatenate((w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]])), 1)
        _, count = np.unique(edges, axis=0, return_counts=True)
        out.append((int(len(w)), float(area[root == r].sum()), bool(np.all(count == 2)), int((count == 1).sum()), int((count > 2).sum())))
    return out


scene, rows = mi.load_file(str(FOLDER / "scene.xml"), resx=64, resy=64), []
for shape in scene.shapes():
    if not shape.is_mesh():
        continue
    flags = int(shape.bsdf().flags())
    two = bool(flags & int(mi.BSDFFlags.BackSide)) and not bool(flags & int(mi.BSDFFlags.Transmission))
    params = mi.traverse(shape)
    V = np.array(params["vertex_positions"], np.float64).reshape(-1, 3)
    F = np.array(params["faces"], np.int64).reshape(-1, 3)
    B = bodies(V, F)
    whole = all(b[2] for b in B)
    rows.append(dict(shape=shape.id(), two_sided=two, triangles=len(F), bodies=len(B), closed_bodies=sum(b[2] for b in B), area=sum(b[1] for b in B), closed_area=sum(b[1] for b in B if b[2]), closed_as_a_whole=whole,
                     open_bodies=[dict(triangles=b[0], area=b[1], border_edges=b[3], edges_of_more_than_two=b[4]) for b in B if not b[2]][:12]))
    print(f"{shape.id():22s} two-sided {two!s:5s} bodies {len(B):4d}, closed {rows[-1]['closed_bodies']:4d}; area {rows[-1]['area']:9.3f}, of it on closed bodies {100 * rows[-1]['closed_area'] / max(rows[-1]['area'], 1e-30):5.1f} %"
          + ("" if whole else f"; open bodies (triangles, border edges, edges of more than two): {[(b[0], b[3], b[4]) for b in B if not b[2]][:6]}"), flush=True)
Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding="utf8")
