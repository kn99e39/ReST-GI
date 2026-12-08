"""Focused addressing and physical-contract tests for the WL118F diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnose118f import T, bbox_axes, construct, geometry_cells, load_scene


def spatial():
    from analyze118f import predictions

    xyz = np.array([[0., -1., 0.], [.5, 0., .5], [1., 1., 1.], [-1., 3., 0.]])
    xy = geometry_cells(xyz, np.tile([0, 2], (4, 1)), np.zeros((4, 2)), np.ones((4, 2)))
    np.testing.assert_array_equal(xy, [[0, 0], [4, 4], [7, 7], [0, 0]])
    counts = np.zeros((1, 1, 8, 8), np.int64)
    counts[0, 0, 0, 0], counts[0, 0, 1, 1], counts[0, 0, 7, 7] = 2, 3, 5
    values = counts[..., None] * np.arange(64).reshape(1, 1, 8, 8, 1) * np.ones(3)
    points = np.array([[0, 0], [0, 1], [2, 2], [7, 0], [7, 7]])
    levels, _, fallback = predictions(values, counts, np.zeros(len(points), dtype=int), points)
    pooled = (3 * 9 + 5 * 63) / 10
    for level, expected in ((1, [pooled] * 5), (2, [5.4, 5.4, 5.4, pooled, 63.]),
                            (4, [5.4, 5.4, 5.4, pooled, 63.]), (8, [0., 5.4, 5.4, pooled, 63.])):
        np.testing.assert_allclose(levels[level][0, :, 0], expected)
    np.testing.assert_array_equal(fallback[8], [[False, True, True, True, False]])
    return dict(spatial_addressing=True, accepted_counts_and_rgb_sums_conserved=True, nearest_ancestor_fallback=True)


def physical(scene_file, checkpoint):
    lr, views = load_scene("sharp", scene_file, scene_file)
    event = T.compare_identity(lr, views[0][2], "bmw")
    assert max(v["rel_l1"] for v in event.values()) < 1e-6, event
    with np.load(checkpoint / "queries.npz") as q:
        keys = q["keys"][::max(1, len(q["keys"]) // 6)][:6]
    axes, lower, extent = bbox_axes(lr.ctx.G, keys // T.P.NB)
    a = json.loads(scene_file.read_text())["lights"][0]
    b = dict(pos=[-1.20, -.60, 1.70], rgb=[8., 13., 21.])
    outputs = []
    for lights in ([a], [b], [a, b], [dict(pos=a["pos"], rgb=[0., 0., 0.])]):
        lr.L = T.P.Lights(lights)
        outputs.append(construct(lr, "sharp", keys, axes, lower, extent, 0, 0, 0))
    first, second, joint, zero = [v[0] for v in outputs]
    assert np.count_nonzero(first) and np.count_nonzero(second)
    for _, count in outputs[1:]:
        np.testing.assert_array_equal(count, outputs[0][1])
    assert np.count_nonzero(zero) == 0
    rel_l1 = float(np.abs(first + second - joint).sum() / joint.sum())
    assert rel_l1 < 1e-6
    return dict(event_partition=event, zero_source=True, counts_source_independent=True,
                superposition_relative_l1=rel_l1, keys=keys.tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    result = spatial()
    if args.fixture:
        result["sharp"] = physical(args.fixture, args.checkpoint)
    print(json.dumps(result, indent=2))
