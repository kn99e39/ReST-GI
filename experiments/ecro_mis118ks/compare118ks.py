"""Flat vs smooth opaque BMW27 comparison under the frozen WL118K-S delta rules."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecro_mis118k"))
from evidence118k import CAMERAS, HIGH, SCALES, binned, combine, comparison, load_npz
from qualify118k import HOME, load, save_json

WL118K = HOME / "rest_mis118k/results"


def banks(folder):
    count = len(load(folder / "metrics.json")["ladder"])
    ref = []
    for r in range(4):
        data = combine([load_npz(folder / f"reference_t{t}_r{r}.npz") for t in range(count)])
        ref.append(sum(data[k] for k in HIGH))
    parts = [load_npz(folder / f"readout{r}.npz") for r in range(4)]
    oracle = np.stack([np.stack([f[f"high{i}"] for i in range(4)]) for f in parts]).astype(np.float64)
    return np.stack(ref), parts, oracle


def extra(ref, oracle, mask, scale):
    r, o = binned(ref, mask, scale), binned(oracle, mask, scale)
    rm, om = r.mean(0), o.mean((0, 1))
    den = float(np.abs(rm).sum())
    halves = []
    for s in (slice(0, 2), slice(2, 4)):
        rh, oh = r[s].mean(0), o[s, s].mean((0, 1))
        halves.append(float(np.abs(oh - rh).sum() / max(float(np.abs(rh).sum()), 1e-30)))
    rt, ot = r.reshape(4, -1).sum(1), o.reshape(4, 4, -1).sum(2)
    se_energy = float(np.sqrt(rt.var(ddof=1) / 4 + ot.mean(0).var(ddof=1) / 4 + ot.mean(1).var(ddof=1) / 4) / den)
    k = rm.sum() / max(float(om.sum()), 1e-30)
    matched = float(np.abs(k * om - rm).sum() / den)
    return dict(half_a=halves[0], half_b=halves[1], energy_se=se_energy, energy_matched_rel_l1=matched)


def classify(f, s, ef, es):
    if not (f.get("qualified") and s.get("qualified")):
        return dict(status="not_comparable", reason="one side not qualified")
    d = s["relative_l1"] - f["relative_l1"]
    u = sum(x[k] for x in (f, s) for k in ("reference_se", "table_se", "readout_se"))
    da, db = es["half_a"] - ef["half_a"], es["half_b"] - ef["half_b"]
    same = np.sign(da) == np.sign(db) == np.sign(d)
    if abs(d) > 2 * u and same:
        status = "material_reduction" if d <= -.25 * f["relative_l1"] else "supported_change"
    elif abs(d) <= u:
        status = "no_resolvable_change"
    else:
        status = "unresolved"
    db_ = s["signed_bias"] - f["signed_bias"]
    eb = 2 * np.hypot(ef["energy_se"], es["energy_se"])
    return dict(status=status, delta_rel_l1=d, relative_delta=d / f["relative_l1"], U=u, delta_half_a=da,
                delta_half_b=db, delta_signed_bias=db_, bias_threshold=float(eb), bias_change_supported=bool(abs(db_) > eb),
                delta_energy_matched_rel_l1=es["energy_matched_rel_l1"] - ef["energy_matched_rel_l1"],
                residual_status_flat=f["supported_residual"], residual_status_smooth=s["supported_residual"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    result = {}
    for view in CAMERAS:
        tag = f"cam{view:02d}"
        flat_dir, smooth_dir = WL118K / "opaque" / tag, a.root / "smooth_opaque" / tag
        smooth_masks = load_npz(a.root / "smooth_opaque" / f"regions_{tag}.npz")
        flat_masks = {**load_npz(WL118K / f"opaque/regions_{tag}.npz"),
                      **load_npz(WL118K / f"opaque/exploratory_masks_{tag}.npz")}
        fr, fp, fo = banks(flat_dir)
        sr, sp, so = banks(smooth_dir)
        paired = {k: m for k, m in smooth_masks.items() if k != "native_back_clamp"}
        for k, m in paired.items():
            assert np.array_equal(m, flat_masks[k]), k
        fs, _ = comparison(fr, fp, paired)
        ss, _ = comparison(sr, sp, paired)
        # Each scene's own native back-clamp mask (descriptive, not paired).
        fb, _ = comparison(fr, fp, {"native_back_clamp": flat_masks["native_back_clamp"]})
        sb, _ = comparison(sr, sp, {"native_back_clamp": smooth_masks["native_back_clamp"]})
        prev = load(flat_dir / "metrics.json")["regions"]["full"]
        for scale in SCALES:
            for key in ("relative_l1", "signed_bias", "reference_se", "table_se", "readout_se"):
                np.testing.assert_allclose(fs["full"][scale][key], prev[str(scale)][key], rtol=1e-12, atol=1e-13)
        rows = {}
        for region in paired:
            if region not in fs or region not in ss:
                continue
            rows[region] = {}
            for scale in SCALES:
                f, s = fs[region][scale], ss[region][scale]
                if "relative_l1" not in f or "relative_l1" not in s:
                    continue
                ef, es = extra(fr, fo, paired[region], scale), extra(sr, so, paired[region], scale)
                rows[region][scale] = dict(flat={**f, **ef}, smooth={**s, **es}, delta=classify(f, s, ef, es))
        result[tag] = dict(regions=rows, back_clamp_descriptive=dict(flat=fb.get("native_back_clamp"),
                                                                     smooth=sb.get("native_back_clamp")),
                           flat_primary_reproduced=True)
        for scale in SCALES:
            r = rows["full"][scale]
            print(tag, scale, round(r["flat"]["relative_l1"], 3), round(r["smooth"]["relative_l1"], 3),
                  r["delta"]["status"], flush=True)
    save_json(a.root / "flat_vs_smooth.json", result)


if __name__ == "__main__":
    main()
