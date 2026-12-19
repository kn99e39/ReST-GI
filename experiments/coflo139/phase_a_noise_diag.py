"""WL139 Phase A post hoc descriptive diagnostic (not part of the frozen protocol).

Written after the Phase A results were read, because the functional-state panels show visible texture that the
frozen verdicts score as adequate. It separates, per arm, the reproducible part of the error against R0 (bias,
estimated from cross-half products, as the frozen metric does) from the half-to-half estimator noise of the arm.
It computes no verdicts and changes none.

For every composed n >= 3 arm and ROI (surface; medium for B@x1) it reports, on luminance:
  block8_bias  debiased relative L2 on 8x8 block means (an approximation of the frozen metric, no bootstrap);
  pixel_bias   the same at pixel resolution;
  arm_noise    relative RMS of (half1 - half2) / 2 of the arm, i.e. the noise of one half-mean;
  ref_noise    the same for R0;
  corr         correlation between (arm - R0) of half 1 and of half 2 (near 0: the visible error is noise).
"""
import argparse
import json
from pathlib import Path

import numpy as np

FIXTURES = ("area_baseline", "coat_test83_iid_1_L2", "coat_test83_iid_0_L2", "coat_test83_hard_1_L1", "near_0", "sss_0")
REPS = ("E-A", "E-F1", "E-F2", "B-A", "B-F1", "B-F2")
W = np.array([0.2126, 0.7152, 0.0722])


def lum(x):
    return (x * W).sum(-1)


def debiased(a, r, m, blk):
    if blk > 1:
        h, w = a.shape[1] // blk * blk, a.shape[2] // blk * blk
        pool = lambda x: x[:, :h, :w].reshape(2, h // blk, blk, w // blk, blk).mean((2, 4))
        m = m[:h, :w].reshape(h // blk, blk, w // blk, blk).all((1, 3))
        a, r = pool(a), pool(r)
    e = ((a[0] - r[0]) * (a[1] - r[1]))[m].sum()
    return float(np.sqrt(max(e, 0.) / (r[0] * r[1])[m].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/coflo139/phase_a")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.results)
    out = {}
    for f in FIXTURES:
        ref = lum(np.load(root / f"{f}_R0.npz")["R0"][:, 2])
        ctl = np.load(root / f"{f}_readout_E-A_E-F1_E-F2.npz")
        rois = {"surface": ctl["surface"], "medium": ctl["medium"]}
        rows = {}
        for rep in REPS:
            z = np.load(root / f"{f}_composed_{rep}.npz")
            for k in z.files:
                if "@" not in k:
                    continue
                roi = "medium" if (rep.startswith("B") and k.endswith("@x1")) else "surface"
                m = rois[roi]
                if not m.any():
                    continue
                arm = lum(z[k][:, 2])
                norm = (ref[0] * ref[1])[m].sum()
                d0, d1 = (arm[0] - ref[0])[m], (arm[1] - ref[1])[m]
                rows[f"{k}/{roi}"] = dict(
                    block8_bias=round(debiased(arm, ref, m, 8), 4),
                    pixel_bias=round(debiased(arm, ref, m, 1), 4),
                    arm_noise=round(float(np.sqrt((((arm[0] - arm[1]) / 2)[m] ** 2).sum() / norm)), 4),
                    ref_noise=round(float(np.sqrt((((ref[0] - ref[1]) / 2)[m] ** 2).sum() / norm)), 4),
                    corr=round(float(np.corrcoef(d0, d1)[0, 1]), 3))
        out[f] = rows
    Path(a.out).write_text(json.dumps(dict(note="post hoc descriptive diagnostic; not frozen; no verdicts", rows=out),
                                      indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
