"""Cross-check raw workload identity, optical parity and timing accounting for WL134A."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(left, right):
    assert left.shape == right.shape
    return float(np.abs(left - right).sum() / max(float(np.abs(left).sum()), 1e-300))


def verify(root):
    tier = load(root / "tier1.json")
    locked = load(root / "bounce_tier1.json")
    assert locked["complete"]
    tier["cases"]["sphere_bounce"] = locked["cases"]["sphere_bounce"]
    complete = load(root / "complete.json")
    assert tier["complete"] and complete["complete"] and all(complete["maps_parity"].values())
    archived = ROOT / "results/opt134/primary/full/B_SPH_O0.npz"
    with np.load(archived) as baseline, np.load(root / "complete.npz") as replay:
        frame = {name: arrays(baseline[original], replay[name]) for name, original in (("HIGH", "optical_HIGH"), ("RAW", "RAW"))}
    assert max(frame.values()) <= 64 * np.finfo(np.float64).eps, frame
    max_trace_error = 0.0
    verified_trace_samples = 0
    for case, entry in tier["cases"].items():
        raw_name = "locked_bounce" if case == "sphere_bounce" else case
        spec = load(root / f"trace_{raw_name}.json")
        numbers = load(root / f"trace_{raw_name}.attribution.json")["cases"]
        assert spec["complete"] and spec["cases"][case]["identity"] == entry["identity"]
        for size, ts in entry["sizes"].items():
            reference = spec["cases"][case]["sizes"][size]
            assert reference["input_hash"] == ts["input_hash"], (case, size)
            for tag in ("plain", "annotated"):
                pairs = list(reference[tag]["parity"].values())
                assert all(pair["pass"] for pair in pairs), (case, size, tag, pairs)
                max_trace_error = max(max_trace_error, *(x["rel_l1"] or 0 for x in pairs))
                measured = numbers[f"trial/{case}/{size}/{tag}"]
                assert abs(measured["wall_ms"] - sum(measured[k] for k in ("gpu_wait_overlap_ms", "gpu_exclusive_of_api_wait_ms",
                           "api_wait_exclusive_of_gpu_ms", "neither_gpu_nor_api_wait_ms"))) < 1e-7
                assert sum(row["kernel_count"] for row in measured["source_call_sites"]) == measured["kernel_count"]
                assert 0 <= measured["gpu_busy_ms"] <= measured["wall_ms"]
                verified_trace_samples += 1
    deep = load(root / "trace_deep_sphere_bounce.json")
    assert deep["complete"]
    for trace_size in deep["cases"]["sphere_bounce"]["sizes"].values():
        assert all(x["pass"] for x in trace_size["annotated"]["parity"].values())
    sink = load(root / "sink.json")
    assert sink["complete"]
    max_sink = 0.0
    for entry in sink["cases"].values():
        assert entry["upstream_ledger_and_rng_exact"]
        assert len(entry["exit"]) == len(entry["per_order"]) + 1 == len(entry["branch_order_keys"])
        assert len(entry["capture_hash"]) == 64
        for name in ("map_replay_parity", "accumulation_replay_parity"):
            max_sink = max(max_sink, *(x["relative_l1"] for x in entry[name].values()))
    assert max_sink <= 64 * np.finfo(np.float64).eps, max_sink

    max_causal = 0.0
    for filename in ("causal.json", "trace_causal.json"):
        causal = load(root / filename)
        assert causal["complete"] and set(causal["cases"]) == set(sink["cases"])
        for name, entry in causal["cases"].items():
            assert len(entry["branch_counts"]) == len(sink["cases"][name]["exit"])
            for proof in [entry["observed_original"], *(x["proof"] for x in entry["cases"].values())]:
                assert proof["ordered_exit_stream_exact"], (name, proof)
                assert all(x["pass"] for x in proof["maps_and_state"].values()), (name, proof)
                max_causal = max(max_causal, *(x["rel_l1"] or 0 for x in proof["maps_and_state"].values()))

    gate, running = defaultdict(list), defaultdict(list)
    foreign = []
    for line in (root / "campaign.jsonl").read_text(encoding="utf-8").splitlines():
        monitor = json.loads(line)
        if "gpu_pct" not in monitor:
            continue
        target = gate if monitor["phase"] == "gate" else running
        target[monitor["step"]].append(monitor["gpu_pct"])
        if monitor["foreign_compute"]:
            foreign.append(monitor)
    return {"full_map_bitwise": complete["maps_parity"], "full_frame_relative_l1": frame,
            "trace_ranges_with_numeric_parity_and_accounting": verified_trace_samples,
            "locked_bounce_source_replay": load(root / "bounce_atoms.json"),
            "max_trace_output_relative_l1": max_trace_error, "sink_map_max_relative_l1": max_sink,
            "causal_map_max_relative_l1": max_causal, "foreign_compute_samples": foreign,
            "gate_peak_pct_including_rejected_samples": {k: max(v) for k, v in gate.items()},
            "running_gpu_pct": {k: [min(v), max(v)] for k, v in running.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    summary = verify(args.directory)
    (args.directory / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
