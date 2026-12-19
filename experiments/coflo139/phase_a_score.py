"""Score Phase A arms with the project's block statistics (experiments/ecro_d01b/stats_b.py, unchanged):
debiased relative L2 of luminance over 8 x 8 blocks of the ROI from two independent halves on each side, block
bootstrap SE, three-state verdict at tolerance 0.05 (ADEQUATE also needs SE <= 0.015; n_eff >= 20 support gate).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecro_d01b"))
import stats_b as SB  # noqa: E402

TOL, SE_MAX = 0.05, 0.015
BANDS = ("n1", "n2", "n3p", "total")


def with_total(x):
    """[2, 3, H, W, 3] -> [2, 4, H, W, 3] with the band sum appended."""
    return np.concatenate([x, x.sum(1, keepdims=True)], 1)


def row(arm, against, roi, band, a, r, mask, **extra):
    st = SB.debiased(a[0], r[0], a[1], r[1], mask)
    energy = float(SB.lum(a.mean(0))[mask].sum() / max(SB.lum(r.mean(0))[mask].sum(), 1e-30))
    verdict = SB.three_state(st["eps"], st.get("se", float("nan")), TOL, st.get("n_eff"), se_max=SE_MAX)
    return dict(arm=arm, against=against, roi=roi, band=band, eps=st["eps"], se=st.get("se"), n_eff=st.get("n_eff"),
                blocks=st.get("blocks"), energy=energy, verdict=verdict, **extra)


def score_fixture(arm_files, control_file, reference_file=None):
    c = np.load(control_file)
    x = with_total(c["X"])
    surface, medium = c["surface"], c["medium"]
    ref = with_total(np.load(reference_file)["R0"]) if reference_file else None
    rows = []
    if ref is not None:
        for k, b in enumerate(BANDS):
            rows.append(row("X", "R0", "surface", b, x[:, k], ref[:, k], surface, mode="control"))
    for f in arm_files:
        z = np.load(f)
        mode = "composed" if "_composed_" in Path(f).name else "readout"
        for arm in z.files:
            if arm in ("surface", "medium", "hit", "X"):
                continue
            y = with_total(z[arm])
            # B@x2 has no n = 1 (explicit source term) and its total is n = 2 plus n >= 3
            bands = (1, 2) if arm.endswith("@x2") else (0, 1, 2, 3)
            for k in bands:
                rows.append(row(arm, "X", "surface", BANDS[k], y[:, k], x[:, k], surface, mode=mode))
                if ref is not None:
                    rows.append(row(arm, "R0", "surface", BANDS[k], y[:, k], ref[:, k], surface, mode=mode))
                    if arm.startswith("B") and arm.endswith("@x1") and medium.any():
                        rows.append(row(arm, "R0", "medium", BANDS[k], y[:, k], ref[:, k], medium, mode=mode))
            if arm.endswith("@x2"):
                lo = y[:, 1] + y[:, 2]
                rows.append(row(arm, "X", "surface", "n2p", lo, x[:, 1] + x[:, 2], surface, mode=mode))
                if ref is not None:
                    rows.append(row(arm, "R0", "surface", "n2p", lo, ref[:, 1] + ref[:, 2], surface, mode=mode))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--control", required=True, help="readout-mode npz holding X")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = score_fixture(a.files, a.control, a.reference)
    for r in rows:
        print(f"{r['arm']:10s} {r['mode']:9s} vs {r['against']:2s} {r['roi']:7s} {r['band']:5s} eps {r['eps']:.4f} "
              f"se {r['se']:.4f} energy {r['energy']:.4f} {r['verdict']}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
