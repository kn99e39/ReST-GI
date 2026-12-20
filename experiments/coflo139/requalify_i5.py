"""I5 requalification: the WL130B dielectric workloads of Stage 1 (S128 BOUNCE, L132 FIX) rerun with the current
canonical package and compared with the Stage 1 canonical evidence.

The Stage 1 runner (stage1.py, frozen) writes to results/coflo139/stage1/canonical; this runner reuses its canonical
functions unchanged with a separate output root, so the Stage 1 evidence is never overwritten.

    python requalify_i5.py <workload> maps|readout       # run one stage into results/coflo139/i5_requalify/<workload>
    python requalify_i5.py compare                       # compare every saved array with the Stage 1 canonical output
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
import stage1 as S1  # noqa: E402

OUT = ROOT / "results/coflo139/i5_requalify"
REF = ROOT / "results/coflo139/stage1/canonical"


def run(wl, stage):
    out = OUT / wl
    (out / "stack").mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    S1.canonical(out, wl, stage, False)
    import torch
    S1.save_json(out / f"env_{stage}.json", {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_sha256": S1.sha(HERE / "stage1.json"),
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(),
        "elapsed_seconds": time.perf_counter() - start,
    })
    print(f"requalify {wl} {stage} completed", flush=True)


def _flatten(prefix, x, out):
    import torch
    if isinstance(x, dict):
        for k, v in x.items():
            _flatten(f"{prefix}/{k}", v, out)
    elif isinstance(x, torch.Tensor):
        out[prefix] = x.cpu().numpy()
    elif isinstance(x, np.ndarray):
        out[prefix] = x


def compare():
    import torch
    report = {}
    for wl in S1.PROTOCOL["fixtures"]:
        arrays_new, arrays_ref = {}, {}
        for name, loader in (("receiver_state.pt", lambda p: torch.load(p, weights_only=True)),
                             (f"stack/maps_{wl}.pt", lambda p: torch.load(p, weights_only=True)),
                             (f"stack/img_{wl}.npz", lambda p: dict(np.load(p)))):
            _flatten(name, loader(OUT / wl / name), arrays_new)
            _flatten(name, loader(REF / wl / name), arrays_ref)
        keys = sorted(set(arrays_new) | set(arrays_ref))
        rows = {}
        for k in keys:
            a, b = arrays_new.get(k), arrays_ref.get(k)
            if a is None or b is None:
                rows[k] = dict(present=False)
                continue
            rows[k] = dict(present=True, shape_equal=a.shape == b.shape,
                           bitwise_equal=bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True)),
                           max_abs_diff=float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                           if a.shape == b.shape and a.size else 0.0)
        report[wl] = dict(arrays=len(keys), bitwise_equal=sum(r.get("bitwise_equal", False) for r in rows.values()),
                          rows=rows)
        print(wl, report[wl]["bitwise_equal"], "/", report[wl]["arrays"], "arrays bitwise equal", flush=True)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=1), encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=list(S1.PROTOCOL["fixtures"]) + ["compare"])
    ap.add_argument("stage", nargs="?", choices=("maps", "readout"))
    a = ap.parse_args()
    if a.what == "compare":
        compare()
    else:
        run(a.what, a.stage)


if __name__ == "__main__":
    main()
