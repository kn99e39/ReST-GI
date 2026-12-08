"""Replay the static report from downloaded independent replicas without changing its verdict."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dot_cross(samples):
    return float(np.mean([np.vdot(a, b) for a, b in combinations(samples, 2)]))


def verify_pair(estimate, reference, reported, block_width):
    extend = (..., slice(None, reference.shape[-3] // block_width * block_width),
              slice(None, reference.shape[-2] // block_width * block_width), slice(None))
    e = estimate[extend]
    r = reference[extend]
    n, views, h, w, rgb = r.shape
    grid_shape = (n, views, h // block_width, block_width, w // block_width, block_width, rgb)
    r_blocks = r.reshape(grid_shape).mean((3, 5)).reshape(n, -1)
    e_blocks = e.reshape(grid_shape).mean((3, 5)).reshape(n, -1)
    differences = e_blocks - r_blocks
    cross_error = dot_cross(differences)
    dm = differences.mean(0)
    raw_error = float(np.vdot(dm, dm))
    total_ref = reference.mean(0).sum()
    delta = (estimate - reference).sum((1, 2, 3, 4))
    check = dict(
        raw_rel_l1=float(np.abs(estimate.mean(0) - reference.mean(0)).sum() / total_ref),
        nc_sys_rel_rmse=float(np.sqrt(max(cross_error, 0) / dot_cross(r_blocks))),
        removed_noise_share=(raw_error - cross_error) / max(raw_error, 1e-300),
        bias=float(delta.mean() / total_ref),
        bias_se=float(delta.std(ddof=1) / np.sqrt(n) / total_ref),
    )
    for name, value in check.items():
        np.testing.assert_allclose(value, reported[name], rtol=1e-10, atol=1e-12, err_msg=name)


def verify_scene(path, report):
    keys = ("native", "candidate", "ref_high", "e1", "e2", "ref_e1", "ref_e2")
    stack = {k: [] for k in keys}
    views = len(report["by_view"])
    for i, table in enumerate(report["table_replicas"]):
        with np.load(path / f"table_{i}.npz") as t:
            assert int(t["spp"]) == table["spp"] == 512
            assert int(t["seed"]) == table["seed"]
            for name in ("native", "candidate"):
                assert table[f"{name}_bytes"] == t[name].nbytes
                assert np.isfinite(t[name]).all() and (t[name] >= 0).all()
        arrays = {k: [] for k in keys}
        for j in range(views):
            with np.load(path / f"frame_{i}_{j}.npz") as f:
                assert int(f["spp"]) == 512
                for k in keys:
                    arrays[k].append(f[k])
        for k in keys:
            stack[k].append(arrays[k])
    stack = {k: np.asarray(frames, dtype=np.float64) for k, frames in stack.items()}
    with np.load(path / "raw_average.npz") as raw:
        for k in keys:
            np.testing.assert_array_equal(stack[k].mean(0).astype(np.float32), raw[k], err_msg=k)
    native, candidate, reference = (stack[k] for k in ("native", "candidate", "ref_high"))
    verify_pair(candidate, native, report["candidate_vs_native"], 4)
    verify_pair(stack["e1"] + stack["e2"], stack["ref_e1"] + stack["ref_e2"], report["low"], 4)
    for name, frames in (("native", native), ("candidate", candidate)):
        verify_pair(frames, reference, report[name], 4)
        for view, scores in enumerate(report["by_view"]):
            region = np.s_[:, view:view+1]
            verify_pair(frames[region], reference[region], scores[name], 4)
        if "headlight" in report:
            roi = np.s_[:, 4:5, 25:55, 40:80]
            verify_pair(frames[roi], reference[roi], report["headlight"][name], 1)
            verify_pair(frames[:, 6:], reference[:, 6:], report["new_views"][name], 4)
    return dict(views=views, independent_replicas=len(native), frame_files=views * len(native),
                means_match=True, pooled_per_view_and_regional_scores_match=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    p = args.root
    gate = json.loads((p / "static_gate.json").read_text())
    with (p / "logs/gpu.csv").open(newline="") as log:
        readings = [(int(used), int(util)) for _, used, _, util in csv.reader(log)]
    evidence = dict(
        server="LabServer69",
        status=(p / "status").read_text().strip(),
        freeze=(p / "FROZEN_COMMIT").read_text().strip(),
        execution_commits=(p / "EXECUTION_COMMIT").read_text().split(),
        gpu=dict(sample_interval_s=5, peak_used_mib=max(m for m, _ in readings),
                 peak_utilization_pct=max(u for _, u in readings), samples=len(readings)),
        native_replay={s: json.loads((p / f"smoke_{s}/native_replay.json").read_text()) for s in ("bmw", "lr3")},
        independent_local_replay={s: verify_scene(p / s, gate[s]) for s in ("bmw", "lr3")},
        sha256={path: digest(p / path) for path in ("static_gate.json", "bmw/raw_average.npz", "lr3/raw_average.npz",
                                                    "logs/chain.log", "logs/gpu.csv", "contract_tests.json")},
    )
    (p / "server_evidence.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
