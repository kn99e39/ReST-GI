"""Shared measurement and same-seed replay controls for WL133A."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_prof133"))
import common133 as C

PROTOCOL_PATH = HERE / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def compare(baseline, candidate, *, exact=False, fp64=False):
    """Compare one candidate to independent same-seed executions of the baseline."""
    a, b = array(baseline[0]), array(candidate)
    if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(b).all():
        return {"pass": False, "baseline_shape": a.shape, "candidate_shape": b.shape}
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite original result.")
    a64 = a.astype(np.float64)
    peak = float(np.abs(a64).max(initial=0))
    energy = float(np.abs(a64).sum())

    def norms(other):
        delta = np.abs(array(other).astype(np.float64) - a64)
        return float(delta.max(initial=0)), float(delta.sum())

    replay = [norms(other) for other in baseline[1:]]
    replay_peak = max((pair[0] for pair in replay), default=0)
    replay_l1 = max((pair[1] for pair in replay), default=0)
    fraction = 64 * np.finfo(np.float64).eps if fp64 else 1e-6
    abs_peak, abs_l1 = norms(b)
    bitwise = a.tobytes() == b.tobytes()
    peak_limit = 0 if exact else max(replay_peak, fraction * peak)
    l1_limit = 0 if exact else max(replay_l1, fraction * energy)
    return {
        "pass": bitwise if exact else abs_peak <= peak_limit and abs_l1 <= l1_limit,
        "bitwise": bitwise,
        "max_abs": abs_peak,
        "rel_l1": abs_l1 / energy if energy else None,
        "baseline_peak": peak,
        "replay_max_abs": replay_peak,
        "replay_rel_l1": replay_l1 / energy if energy else None,
        "max_abs_limit": peak_limit,
        "rel_l1_limit": l1_limit / energy if energy else None,
    }


def measure(fn, sync, n=None):
    settings = PROTOCOL["timing"]
    stats, samples, first = C.time_block(fn, sync, settings["warmup_min_calls"], n or settings["warm_reps"])
    return {"stats": stats, "samples_ms": samples, "first_ms": first}
