"""WL118K-S smooth opaque BMW27: native tables, reference ladder and crossed readouts.

Reuses the frozen WL118K functions; only the scene path, the seed namespace and the
output folder differ (protocol.json).
"""

import argparse
import fcntl
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecro_mis118k"))
import evidence118k as K
from evidence118k import (CAMERAS, HIGH, KEYS, PILOTS, SCALES, T, combine, comparison, guides,
                          load_npz, readout, reference, rgb_mean, verify_native_readout)
from qualify118k import HOME, digest, load, save_json
from region_audit118k import REGIONS

WL118K = HOME / "rest_mis118k/results"
BASE_SELECTORS = {"body": "^(Shell|Body|Hood|Bumper|Door|Fender|Trunk|Cube)",
                  "wheel_rim_tyre": "rim|tire|tyre|wheel|brake",
                  "floor": "^Floor",
                  "rear_bumper": "bumper|rear",
                  "headlight_reflector": "^lights(Interior__|Reflector|Outline)"}
PAIRED_EXCLUDED = ("native_back_clamp",)


def build_tables(lr, out):
    import mis118j as J
    slots = np.arange(lr.N * T.P.NB, dtype=np.int64)
    shape = (lr.N, T.P.NB, 3)
    with (out / "table_build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for replica in range(4):
            dst = out / f"table_{replica}.npz"
            seed = 1973000000 + replica
            if dst.exists():
                with np.load(dst) as d:
                    assert int(d["seed"]) == seed and int(d["spp"]) == 512 and d["native"].shape == shape
                continue
            start = time.perf_counter()
            first = np.zeros((len(slots), 3), np.float64)
            later = np.zeros_like(first)
            counts = np.zeros(len(slots), np.int64)
            for launch in range(128):
                f, g, ok, _ = J.launch(T, lr, slots, 4, seed, launch, "bal")
                assert np.isfinite(f).all() and np.isfinite(g).all() and (f >= 0).all() and (g >= 0).all()
                assert not np.any((f + g)[~ok])
                first += f.reshape(4, -1, 3).sum(0)
                later += g.reshape(4, -1, 3).sum(0)
                counts += ok.reshape(4, -1).sum(0)
                if (launch + 1) % 32 == 0:
                    print(f"SMOOTH TABLE {replica} {4*(launch+1)}/512", flush=True)
            den = np.maximum(counts[:, None], 1)
            f2 = (first / den).reshape(shape).astype(np.float32)
            fh = (later / den).reshape(shape).astype(np.float32)
            T.save(dst, native=f2 + fh, f2=f2, fhF=fh, counts=counts.reshape(shape[:2]), seed=seed, spp=512,
                   seconds=time.perf_counter() - start)


def region_masks(lr, cam, view, out):
    # Prefix seed of the WL118K opaque variant (variant=1): first-hit shape masks are paired by construction.
    masks = guides(lr, cam, 1, view, WL118K, selectors={**BASE_SELECTORS, **REGIONS}, persist=False)
    flat = load_npz(WL118K / f"opaque/exploratory_masks_cam{view:02d}.npz")
    flat_base = load_npz(WL118K / f"opaque/regions_cam{view:02d}.npz")
    paired = {}
    for name, m in masks.items():
        ref = flat.get(name, flat_base.get(name))
        if name in PAIRED_EXCLUDED:
            paired[name] = None if ref is None else bool(np.array_equal(m, ref))
            continue
        assert ref is not None and np.array_equal(m, ref), name
        paired[name] = True
    T.save(out / f"regions_cam{view:02d}.npz", **masks)
    return masks, paired


def run_camera(lr, cam, view, out, tables):
    dst = out / f"cam{view:02d}"
    dst.mkdir(exist_ok=True)
    masks, paired = region_masks(lr, cam, view, out)
    parts = [readout(lr, cam, tables, 1974000000 + 10000 * view + r, dst / f"readout{r}.npz") for r in range(4)]
    records = [[] for _ in range(4)]
    ledger = []
    for tier, target in enumerate(PILOTS):
        extra = target - (PILOTS[tier - 1] if tier else 0)
        for r, bank in enumerate(records):
            seed = 1971000000 + 10000 * view + 100 * r + tier
            bank.append(reference(lr, cam, seed, extra, dst / f"reference_t{tier}_r{r}.npz"))
        reps = [combine(bank) for bank in records]
        high = np.stack([sum(a[k] for k in HIGH) for a in reps])
        scores, oracle = comparison(high, parts, masks)
        primary = ("full", "fender_parent_16682") if view == 2 else ("full",)
        ready = all(scores[region][scale]["reference_se"] <= .10 and
                    scores[region][scale]["ref_half_energy_difference"] <= .08
                    for region in primary if region in scores
                    for scale in SCALES if "reference_se" in scores[region][scale])
        ledger.append(dict(spp_per_replica=target, reference_precision_pass=ready,
                           primary={key: scores.get(key, {}) for key in primary}))
        print("PRECISION smooth", view, target, ready, flush=True)
        if ready:
            break
    mean_ref = {k: rgb_mean([a[k] for a in reps]) for k in KEYS}
    ref_h = high.mean(0)
    table_h = oracle.mean((0, 1))
    single = rgb_mean([x[f"single{i}"] for x in parts for i in range(4)])
    low_native = rgb_mean([x["e1"] + x["e2"] for x in parts])
    maps = dict(ref_high=ref_h, oracle_high=table_h, signed_high=table_h - ref_h,
                ref_se=np.sqrt(high.var(0, ddof=1) / 4),
                table_se=np.sqrt(oracle.mean(0).var(0, ddof=1) / 4),
                readout_se=np.sqrt(oracle.mean(1).var(0, ddof=1) / 4),
                ref_total=ref_h + mean_ref["e1"] + mean_ref["e2"], oracle_total=table_h + low_native,
                ref_first=mean_ref["e1"], ref_second=mean_ref["e2"], direct_emission=mean_ref["e0"],
                ref_event3_to6=mean_ref["h"], oracle_event3=single, oracle_event4plus=table_h - single)
    T.save(dst / "maps.npz", **{k: v.astype(np.float32) for k, v in maps.items()})
    report = dict(variant="smooth_opaque", view=view, ladder=ledger, regions=scores, mask_pairing=paired,
                  reference_replica_paths=[[dict(seed=int(a["seed"]), spp=int(a["spp"]), seconds=float(a["seconds"]),
                                                 peak_batch_pixel_rgb=float(a["peak_batch_pixel_rgb"]),
                                                 accounting_rel_l1=float(a["strategy_accounting_relative_l1"]))
                                            for a in bank] for bank in records],
                  readout_paths=[dict(seed=int(x["seed"]), spp=int(x["spp"]), seconds=float(x["seconds"])) for x in parts],
                  energy={k: float(y.sum()) for k, y in maps.items() if k in (
                      "ref_high", "oracle_high", "ref_total", "oracle_total", "ref_first", "ref_second",
                      "direct_emission", "oracle_event3", "oracle_event4plus")},
                  hashes={p.name: digest(p) for p in sorted(dst.glob("*.npz"))})
    save_json(dst / "metrics.json", report)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(HOME / "rest_mis118j"))
    assert load(WL118K / "qualification.json")["passed"]
    scene = load(a.root / "smooth_scene_validation.json")
    assert scene["passed"] and scene["patch_count_equal"]
    path = Path(scene["smooth_path"])
    assert digest(path) == scene["smooth_xml_sha256"]
    cams_path = Path(scene["camera_path"])
    assert digest(cams_path) == scene["cameras_sha256"]
    out = a.root / "smooth_opaque"
    out.mkdir(exist_ok=True)
    lr = T.L3.LR3(str(path))
    build_tables(lr, out)
    if a.table_only:
        return
    tables, info = {}, []
    for i in range(4):
        f = out / f"table_{i}.npz"
        z = load_npz(f)
        for tag, key in (("high", "native"), ("single", "f2")):
            tables[f"{tag}{i}"] = T.native_table(lr, z[key])
        info.append(dict(sha256=digest(f), seed=int(z["seed"]), spp=int(z["spp"]), accepted=int(z["counts"].sum()),
                         empty_slots=int((z["counts"] == 0).sum()), seconds=float(z["seconds"])))
    save_json(out / "table_provenance.json", info)
    cameras = list(load(cams_path)["cameras"].values())
    probe = load_npz(out / "table_0.npz")["native"]
    save_json(out / "readout_identity.json", {i: verify_native_readout(lr, cameras[i], probe) for i in CAMERAS})
    for i in CAMERAS:
        if not (out / f"cam{i:02d}" / "metrics.json").exists():
            run_camera(lr, cameras[i], i, out, tables)


if __name__ == "__main__":
    main()
