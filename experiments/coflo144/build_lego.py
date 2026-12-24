"""Lego scene of WL144: closed optical parts and opaque parts from the exported RNA Lego asset.

    blender -b -Y --factory-startup Lego_rough_aovs_normalized.blend --python export_lego.py -- lego_mesh.npz
    python build_lego.py lego_mesh.npz OUT [--pylib DIR]        (needs the manifold3d package)

Asset: "Lego" of relightable-neural-assets (Adobe Research License, noncommercial research use); it stays outside the
repository. What the conversion changes, and why:

  yellow   the asset's subsurface scattering is the Christensen-Burley surface profile with the node's default radius
           (1, 0.2, 0.1). On walls 0.0075 thick it returns several times the light it receives, so it is no passive
           response. It is replaced by a homogeneous index-matched medium with isotropic scattering inside the parts.
           Parts of the assembly run into each other; with equal indices the inner surfaces do not exist optically, so
           the closed parts are joined (boolean union) into one closed boundary. Parts that bound no volume are opaque.
           About 5 % of the yellow surface faces another yellow part across a gap below 1e-4, the ray offset of the
           package and of Mitsuba, so packets would jump such gaps. Each part is grown by CONTACT = 1e-4 (1.3 % of
           the wall thickness) before the union, which makes parts in contact one body.
  glass    transparent and red glass keep index 1.46 and roughness 0.8 (alpha 0.64). The interface tint becomes
           absorption in the volume. One red part has a small opening, which is closed by a fan.
  others   diffuse; the 2 to 5 % glossy lobe is added to the diffuse reflectance; bump maps are left out.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

YELLOW, GRAY, CLEAR, BLACK, RED = range(5)
CONTACT = 1e-4
DIFFUSE = {"yellow_solid": ([.7991, .5029, .0296], .02), "gray": ([.2961, .3231, .3916], .05), "black": ([.0028] * 3, .036),
           "light_brown": ([.2011, .08, .0343], .02), "sand": ([.5295, .4351, .2482], .02), "brown": ([.0976, .0409, .0203], .02)}
COLOUR, RADIUS = np.array([.7991, .5029, .0296]), np.array([1., .2, .1])


def medium_parameters(scale):
    """Chiang, Kutz and Burley 2016: single-scattering albedo and extinction of an isotropic medium from the diffuse
    colour and the diffuse mean free path. The path length is 0.25 / pi x radius x scale (Cycles' radius convention)."""
    a = COLOUR
    albedo = 1 - np.exp(-5.09406 * a + 2.61188 * a ** 2 - 4.31805 * a ** 3)
    sigma = 1 / (RADIUS * scale * .25 / np.pi * (1.9 - a + 3.5 * (a - .8) ** 2))
    return sigma, albedo


def compact(V, F):
    u, inv = np.unique(F, return_inverse=True)
    return V[u], inv.reshape(-1, 3)


def grown(V, F, step):
    """Vertices moved outward by step along the mean normal of their faces (weighted by corner angle)."""
    _, first, weld = np.unique(V.astype(np.float32), axis=0, return_index=True, return_inverse=True)
    weld = weld.reshape(-1)
    G, P = weld[F], V[first]
    n = np.cross(P[G[:, 1]] - P[G[:, 0]], P[G[:, 2]] - P[G[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    N = np.zeros_like(P)
    for k in range(3):
        a, b = P[G[:, (k + 1) % 3]] - P[G[:, k]], P[G[:, (k + 2) % 3]] - P[G[:, k]]
        cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        np.add.at(N, G[:, k], n * np.arccos(np.clip(cos, -1, 1))[:, None])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    return (P + step * N)[weld]


def capped(V, F):
    """Closes the boundary loops of a mesh, each by a fan about its centre."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    have = set(map(tuple, e.tolist()))
    after = {b: a for a, b in have if (b, a) not in have}      # boundary edges, reversed: vertex -> next on the cap
    V, new = list(V), []
    while after:
        loop = [next(iter(after))]
        while loop[-1] in after:
            loop.append(after.pop(loop[-1]))
        loop = loop[:-1]
        V.append(np.mean([V[k] for k in loop], 0))
        new += [(loop[k], loop[(k + 1) % len(loop)], len(V) - 1) for k in range(len(loop))]
    return np.asarray(V), np.concatenate([F, np.asarray(new, F.dtype).reshape(-1, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--pylib")
    a = ap.parse_args()
    if a.pylib:
        sys.path.insert(0, a.pylib)
    import manifold3d as m3
    d = np.load(a.mesh)
    V, F, M = d["V"].astype(np.float64), d["F"].astype(np.int64), d["M"]
    names = [str(x) for x in d["mats"]]
    n = len(V)
    _, lab = connected_components(coo_matrix((np.ones(2 * len(F), np.int8), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])),
                                             (n, n)), False)
    part = lab[F[:, 0]]
    order = np.argsort(part, kind="stable")
    starts = np.r_[np.unique(part[order], return_index=True)[1], len(F)]
    solids, loose, flipped = {}, {}, {}

    def solid(v, f):
        mesh = m3.Mesh(vert_properties=v.astype(np.float32), tri_verts=f.astype(np.uint32))
        mesh.merge()
        try:
            s = m3.Manifold(mesh)
        except Exception:
            return None
        return s if s.status() == m3.Error.NoError and s.num_tri() else None

    for k in range(len(starts) - 1):
        tri = order[starts[k]:starts[k + 1]]
        m = int(np.bincount(M[tri]).argmax())
        v, f = compact(V, F[tri])
        s = solid(v, f)
        if s is None and m == RED:
            _, first, weld = np.unique(v.astype(np.float32), axis=0, return_index=True, return_inverse=True)
            s = solid(*capped(v[first], weld.reshape(-1)[f]))
        if s is not None and s.volume() < 0:
            s = solid(v, f[:, ::-1])
            flipped[m] = flipped.get(m, 0) + 1
        if s is not None and m == YELLOW:
            s = solid(grown(v, f, CONTACT), f)
        if s is None:
            loose.setdefault(m, []).append(tri)
        else:
            solids.setdefault(m, []).append(s)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    def write(name, v, f):
        rows = np.empty(len(f), [("n", "u1"), ("v", "<i4", 3)])
        rows["n"], rows["v"] = 3, f
        head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
        (out / f"{name}.ply").write_bytes(head.encode() + v.astype("<f4").tobytes() + rows.tobytes())
        c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        report[name] = dict(triangles=len(f), area=float(.5 * np.linalg.norm(c, axis=1).sum()), volume=float((v[f[:, 0]] * c).sum() / 6))

    label = {m: names[m].lower() for m in range(len(names))} | {CLEAR: "glass_clear", RED: "glass_red"}
    for m, parts in sorted(solids.items()):
        q = m3.Manifold.batch_boolean(parts, m3.OpType.Add).to_mesh()
        write(label[m], np.asarray(q.vert_properties[:, :3], np.float64), np.asarray(q.tri_verts, np.int64))
        report[label[m]].update(parts=len(parts), inverted_parts_turned=flipped.get(m, 0))
    for m, rows in sorted(loose.items()):
        write("yellow_solid" if m == YELLOW else label[m] + "_open", *compact(V, F[np.concatenate(rows)]))
        report["yellow_solid" if m == YELLOW else label[m] + "_open"].update(parts=len(rows))
    (out / "scene.json").write_text(json.dumps(dict(parts=report), indent=1), encoding="utf8")
    for k, r in report.items():
        print(k, r)


if __name__ == "__main__":
    main()
