"""Post hoc stress check of the floor ROI capacity claim under ROI-local fitting."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/receiver136/primary"
REVIEW = ROOT / "evaluation/136"
CELL = 0.0078125


def read(n):
    with np.load(OUT / f"{n}.npz") as z:
        return dict(z)


def run(name):
    g, fields = [read(f"{name}_{s}") for s in ("geometry", "fields")]
    roi = fields["surface_roi"].ravel()
    patch, hats = g["pid"][roi], g["hats"][roi]
    targets = [read(f"{name}_{s}")["flux"].sum(0).reshape(-1, 3)[roi] * g["rho"] / (np.pi * CELL**2)
               for s in ("fit", "test_a", "test_b")]
    fit, a, b = targets
    anchor = (a + b) / 2
    ls, nonneg, hindsight = [np.zeros_like(anchor) for _ in range(3)]
    for pid in np.unique(patch):
        m = patch == pid
        h = hats[m]
        ls[m] = h @ np.linalg.lstsq(h, fit[m], rcond=None)[0]
        hindsight[m] = h @ np.linalg.lstsq(h, anchor[m], rcond=None)[0]
        nonneg[m] = h @ np.stack([nnls(h, v)[0] for v in fit[m].T], axis=1)
    den = np.linalg.norm(anchor)
    norm = lambda x: float(np.linalg.norm(x) / den)
    return dict(roi_cells=len(fit), independently_fitted_signed=norm(ls - anchor),
                independently_fitted_positive=norm(nonneg - anchor),
                hindsight_signed_floor_on_observed_mean=norm(hindsight - anchor),
                split_mean_noise=norm(a - b) / 2)


if __name__ == "__main__":
    names = ("SPH", "SPH_short", "SPH_edge", "SPH_moved", "SPH_rgb")
    results = {n: run(n) for n in names}
    (REVIEW / "roi_capacity_check.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
