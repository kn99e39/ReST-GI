"""Summarize WL134B numerical, source-identity and complete update evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FU = ("B_SPH", "E2_MOV", "E4_TSPH2")
ARCHIVE = ROOT / "results/opt134/primary/full"
U = 64 * np.finfo(np.float64).eps


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = float(np.abs(a.astype(np.float64)).sum())
    relative = float(delta.sum()) / scale if scale else None
    return {"bitwise": a.tobytes() == b.tobytes(), "relative_l1": relative, "max_abs": float(delta.max(initial=0)),
            "zero_reference_exact": a.tobytes() == b.tobytes() if not scale else None}


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def time_stats(trials):
    wall = [x["wall_ms"] for x in trials]
    return {"median_ms": median(wall), "min_ms": min(wall), "max_ms": max(wall),
            "torch_primitive_allocations": median(x["torch_allocator_delta"]["allocation.all.allocated"] for x in trials),
            "torch_peak_allocated_max": max(x["torch_memory"]["peak_allocated"] for x in trials)}


def audit_full(directory, final):
    result = {}
    for fixture in FU:
        armset = tuple(dict.fromkeys(("O0", "A", "AB", "ABC", final))) if fixture == "B_SPH" else ("O0", final)
        old = torch.load(directory / f"{fixture}_O0.pt", weights_only=True, map_location="cpu")
        rows = result[fixture] = {}
        old_report = load(directory / f"{fixture}_O0.json")
        assert all(old_report.get("archive_comparison", {}).values())
        with np.load(directory / f"{fixture}_O0.npz") as arrays:
            original = {key: arrays[key] for key in arrays.files}
        for arm in armset:
            source = directory / f"{fixture}_{arm}"
            report = load(source.with_suffix(".json"))
            maps = torch.load(source.with_suffix(".pt"), weights_only=True, map_location="cpu")
            pairs = {key: difference(old[key], image) for key, image in maps.items()}
            physical = {}
            tags = {}
            for key, v in maps.items():
                tags[key] = difference(old[key][-1], v[-1])
            for source_key, summary in report["ledger"].items():
                ref = old_report["ledger"][source_key]
                assert summary["n_atoms"] == ref["n_atoms"]
                measured, expected = summary["ledger"], ref["ledger"]
                assert measured["orders"] == expected["orders"] == 64
                physical[source_key] = {k: difference(expected[k], measured[k]) for k in
                                        ("input", "exit_total", "exit_by_order", "absorbed", "masked", "lost", "trapped")}
                physical[source_key]["closure_rgb"] = measured["closure_rel_rgb"]
            with np.load(source.with_suffix(".npz")) as values:
                images = {key: difference(original[key], values[key]) for key in values.files}
            assert report["counts"] == old_report["counts"], (fixture, arm, report["counts"], old_report["counts"])
            if fixture == "E4_TSPH2":
                report["zero_green_maps_exact"] = all(not bool(value[..., 1].any()) for value in maps.values())
                assert report["zero_green_maps_exact"]
            report.update({"maps_parity": pairs, "image_parity": images, "tir_tag_parity": tags,
                           "physical_ledger_parity": physical})
            rows[arm] = report
    with np.load(ARCHIVE / "B_SPH_O0.npz") as old, np.load(directory / "B_SPH_O0.npz") as current:
        result["archive_frame_check"] = {name: difference(old[name], current[name]) for name in ("optical_HIGH", "RAW")}
    return result


def run(run_dir, out, final):
    compact = load(run_dir / "compact.json")
    seams = load(run_dir / "stage_b_corrected_audit.json")
    contracts = load(run_dir / "stage_c_contracts.json")
    for report in (compact, seams, contracts):
        assert report["complete"]
    for name, case in seams["cases"].items():
        assert case["invalid_face_rejected"]
        for regime in ("real", "seams"):
            assert not case[regime]["bad_patch"] and not case[regime]["bad_bin"], (name, regime)
    for name, c in contracts["cases"].items():
        assert all(c["edge_cases"][k] for k in ("receiver_edge_exact", "zero_deposits_match", "empty_receiver_selection"))
        assert c["query"]["hit_coordinates_exact"] and all(c["query"][k] == 0 for k in ("face_differences", "receiver_differences",
                                                                                       "selected_index_or_payload_differences"))
    assert contracts["rough"]["rng_exact"] and all(v["pass"] for v in contracts["rough"]["parity"].values())
    assert not contracts["rough"]["boundary"]["bad_patch"] and not contracts["rough"]["boundary"]["bad_bin"]
    profiled = run_dir / "trace_final.attribution.json"
    timelines = load(profiled if profiled.exists() else run_dir / "trace_stage_c.attribution.json")
    for name, x in timelines["cases"].items():
        total = sum(x[k] for k in ("gpu_wait_overlap_ms", "gpu_exclusive_of_api_wait_ms", "api_wait_exclusive_of_gpu_ms",
                                  "neither_gpu_nor_api_wait_ms"))
        assert abs(total - x["wall_ms"]) < 1e-7, name
    mismatches = []
    for fixture, case in compact["cases"].items():
        for size, row in case["sizes"].items():
            for arm, details in row["parity"].items():
                mismatches.extend((fixture, size, arm, field) for field, check in details.items() if not check["pass"])
    properties = {"compact": compact, "compact_parity_failures": mismatches, "corrected_address_audit": seams,
                  "contracts": contracts, "trace": timelines, "full": audit_full(run_dir / "full", final),
                  "historical": {h: load(run_dir / f"held/{h}_{final}.json") for h in ("S128", "L132")},
                  "mixed": load(run_dir / f"held/E3_MIX_{final}.json"), "final_arm": final}
    by_stage = {}
    for name in ("stage_a", "stage_b", "stage_c", "stage_d"):
        by_stage[name] = load(run_dir / f"{name}.json")
    if final == "ABCD":
        d = by_stage["stage_d"]
        assert d["complete"] and all(x["ordered_stream_exact"] and x["normal_differences"] == 0 for x in d["cases"].values())
        assert d["rough"]["rng_exact"] and all(x["pass"] for x in d["rough"]["parity"].values())
        properties["stage_c_development_trace"] = load(run_dir / "trace_stage_c.attribution.json")
    properties["independent"] = by_stage
    properties["raw_artifacts"] = {p.relative_to(run_dir).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
                                   for p in sorted(run_dir.rglob("*")) if p.is_file() and p != out}
    monitor = [json.loads(s) for s in (run_dir / "campaign.jsonl").read_text(encoding="utf-8").splitlines()]
    properties["contention"] = {"foreign_samples": [x for x in monitor if x.get("foreign_compute")],
                                "peak_start_gate_gpu_percent": max((x["gpu_pct"] for x in monitor if x.get("phase") == "gate"), default=0)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(properties, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("verified", len(timelines["cases"]), "correlated ranges", "rough RNG", contracts["rough"]["rng_exact"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("runs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--final", default="ABC")
    args = cli.parse_args()
    run(args.runs, args.output, args.final)
