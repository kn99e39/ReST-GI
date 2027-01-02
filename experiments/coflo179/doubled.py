"""doubled.py OUT.json: worklog 179, on the host (no GPU): which triangles of Lego's sand-coloured surface lie where the probe ray of a candidate that lands and is silent met it (results/coflo179/probe.json of probe.py:
the triangle it met), and how far below; and how many triangles of every surface have a twin: a triangle of the same surface on the same three places that faces the other way (few: the faces that lie on each other
are not twins, they are faces of different parts of one mesh)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
import coflo                                                            # noqa: E402  (first)
assert Path(coflo.__file__).resolve().is_relative_to(ROOT), coflo.__file__
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
print("coflo of", coflo.__file__, flush=True)
car = torch.load("C:/Projects/ReST-GI/results/lego/kept_141b/carrier.pt", map_location="cpu", weights_only=False)
out = dict(surfaces={}, under={})
for k, spec in enumerate(car.specs):
    V, F = np.asarray(spec.mesh.vertices, np.float64), np.asarray(spec.mesh.faces, np.int64)
    P = np.round(V / 1e-6).astype(np.int64)                                                 # places to 1e-6: vertices that were split count as one
    _, place = np.unique(P, axis=0, return_inverse=True); place = place.reshape(-1)
    T = place[F]; key = np.sort(T, 1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True); inverse = inverse.reshape(-1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); area = np.linalg.norm(n, axis=1) / 2; n = n / np.maximum(2 * area, 1e-30)[:, None]
    order = np.argsort(inverse, kind="stable"); same = inverse[order]; twin = np.zeros(len(F), bool)
    start = np.flatnonzero(np.r_[True, same[1:] != same[:-1]]); stop = np.r_[start[1:], len(F)]
    for a, b in zip(start[count[same[start]] > 1], stop[count[same[start]] > 1]):
        rows = order[a:b]
        against = (n[rows] @ n[rows].T) < -.999
        twin[rows] = against.any(1)
    out["surfaces"][spec.shape_id] = dict(triangles=len(F), twins=int(twin.sum()), area=float(area.sum()), area_twins=float(area[twin].sum()), smooth=spec.mesh.normals is not None, two_sided=bool(spec.two_sided))
    print(spec.shape_id, out["surfaces"][spec.shape_id], flush=True)
    if spec.shape_id == "sand":
        probe = json.load(open("C:/Projects/ReST-GI/results/coflo179/probe.json"))
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        for c in probe["groups"]["6"]["candidates"]:
            if not (c["lands"] and not c["answered"] > 0): continue
            tri = c["prim"]; at = (A[tri] + B[tri] + C[tri]) / 3             # a point of the triangle that the probe ray met
            d = ((at - A) * n).sum(1); found = []
            for r in np.flatnonzero((np.abs(d) < 1e-4) & (area > 0)):         # the triangles of the surface within a tenth of a millimetre of it that hold the point
                q = at - d[r] * n[r]
                if min(np.dot(np.cross(b - a, q - a), n[r]) for a, b in ((A[r], B[r]), (B[r], C[r]), (C[r], A[r]))) >= -1e-12:
                    found.append(dict(triangle=int(r), normal=n[r].round(6).tolist(), below_by=float(at[2] - (at - d[r] * n[r])[2]), area=float(area[r])))
            out["under"][c["patch"]] = dict(hit=tri, triangles=found)
            print("patch", c["patch"], "the probe ray met triangle", tri, "| triangles of the surface at that place:", found, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
