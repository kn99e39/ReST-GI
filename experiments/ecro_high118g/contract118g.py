"""Addressing and native HIGH semantics regressions for WL118G."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnose118g import F, T, args_for, pack, table
from geometry118g import barycentric, components, overlapping_layer, subpieces


def geometry():
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    v = np.concatenate((v, v[:3]+[0., 0., .02]))
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    tris = v[faces]
    axes = np.array([0, 1])
    a, b = np.array([0., 0.]), np.array([.5, .5])
    parts, ids, area = subpieces(tris, np.arange(3), axes, a, b)
    np.testing.assert_allclose(area.sum(), .50)
    components_by_face = components(np.arange(3), faces, tris, axes, [0, 0], [.75, .75])
    assert components_by_face[0] == components_by_face[1] != components_by_face[2]
    face, xyz, depth = overlapping_layer(np.array([.2, .2, 0.]), 0, parts, ids, axes)
    assert face == 2 and np.isclose(depth, .02)
    np.testing.assert_allclose(xyz, [.2, .2, .02])
    uv = barycentric(parts, tris[ids])
    origins = tris[ids, 0][:, None, :]
    reconstructed = origins + np.einsum("nki,nij->nkj", uv, tris[ids, 1:] - origins)
    np.testing.assert_allclose(reconstructed, parts, atol=1e-12)
    return dict(clipped_area=True, primitive_round_trip=True, separate_mesh_edge_components=True,
                exact_projected_collision=True)


def physical(out):
    xml, cameras, _ = args_for("sharp")
    lr, views = F.load_scene("sharp", xml, cameras)
    pointers = T.mi.ShapePtr(lr.scene.shapes())
    event = T.compare_identity(lr, views[0][2], "bmw")
    assert max(v["rel_l1"] for v in event.values()) < 1e-6
    geometry = pack(out / "geometry.npz")
    rows = np.linspace(0, len(geometry["parent"])-1, 12, dtype=int)
    addr = {k: geometry[k][rows] for k in ("parent", "bin", "object", "start", "end", "side")}
    addr.update({k: geometry[k] for k in ("prim", "cdf", "uv")})
    native = json.loads(xml.read_text())["lights"][0]
    point = dict(pos=[-1.20, -.60, 1.70], rgb=[8., 13., 21.])
    values, counts = [], []
    for lights in ([native], [point], [native, point], [dict(pos=native["pos"], rgb=[0., 0., 0.])]):
        lr.L = T.P.Lights(lights)
        rgb, events, _ = table(lr, pointers, addr, 128, 1741999592)
        values.append(rgb)
        counts.append(events)
    assert (np.asarray(values) >= 0).all() and np.count_nonzero(values[-1]) == 0
    assert np.count_nonzero(values[0]) and np.count_nonzero(values[1])
    for c in counts[1:]:
        np.testing.assert_array_equal(c, counts[0])
    rel = np.abs(values[0] + values[1] - values[2]).sum(axis=(1, 2))/values[2].sum(axis=(1, 2))
    assert max(rel) < 1e-6, rel
    return dict(event_partition=event, nonnegative=True, zero_source=True,
                source_independent_acceptance=True, two_point_superposition_relative_l1=rel.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sharp", type=Path)
    options = ap.parse_args()
    record = geometry()
    if options.sharp:
        record["physical"] = physical(options.sharp)
    print(json.dumps(record, indent=2))
