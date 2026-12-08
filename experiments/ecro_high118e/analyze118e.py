"""Analyze independent camera replicas and conditional radiance fits without rendering."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CROPS = (
    (0, (150, 270, 440, 600), "glossy_paint"),
    (1, (230, 350, 80, 240), "underbody"),
    (2, (200, 320, 160, 320), "wheel"),
    (4, (100, 220, 160, 320), "headlight"),
    (5, (240, 360, 380, 540), "floor"),
    (3, (160, 280, 120, 280), "exhaust"),
)


def ratio(n, d):
    return float(n / d) if d > 0 else None


def block(a, width):
    h, w = (x // width * width for x in a.shape[-3:-1])
    return a[..., :h, :w, :].reshape(*a.shape[:-3], h // width, width, w // width, width, 3).mean((-4, -2))


def camera_error(x, r, width=4):
    if x.shape != r.shape or x.ndim != 5 or x.shape[0] < 2:
        raise ValueError("expected matching independent replica x view x H x W x RGB arrays")
    xb, rb = block(x, width), block(r, width)
    d = xb - rb
    nr = d.shape[0]
    raw = float(np.square(d.mean(0)).sum())
    noise = float(d.var(0, ddof=1).sum() / nr)
    ref_ms = float(np.square(rb.mean(0)).sum() - rb.var(0, ddof=1).sum() / nr)
    totals = (x - r).sum((1, 2, 3, 4))
    total_ref = r.mean(0).sum()
    bias = ratio(totals.mean(), total_ref)
    se = ratio(totals.std(ddof=1) / math.sqrt(nr), total_ref)
    return dict(raw_rel_l1=ratio(np.abs(x.mean(0) - r.mean(0)).sum(), total_ref),
                nc_sys_rel_rmse=math.sqrt(max(raw - noise, 0) / ref_ms) if ref_ms > 0 else None,
                signed_ss=raw - noise, raw_ss=raw, removed_noise_share=ratio(noise, raw), bias=bias, bias_se=se,
                bias_interval_t95=[bias - 3.182446 * se, bias + 3.182446 * se] if nr == 4 and se is not None else None)


def camera_analysis(folder, spp, meta):
    keys = ("high", "native", "ref_high", "e1", "e2", "ref_e1", "ref_e2", "h", "c7_12", "c13_24", "c25_48", "c49_96")
    files = [[folder / f"camera_{i}_{j}_{spp}.npz" for i in range(6)] for j in range(4)]
    if not all(p.is_file() for row in files for p in row):
        return None, None
    captures = [[np.load(p) for p in row] for row in files]
    try:
        frames = {key: np.array([[a[key] for a in row] for row in captures], dtype=np.float64) for key in keys}
        dates = [[float(a["seconds"]) for a in row] for row in captures]
        hist = np.array([[a["path_energy"] for a in row] for row in captures])
        counts = np.array([[a["slot_counts"] for a in row] for row in captures])
        support = np.array([[a["unsupported"] for a in row] for row in captures])
        implementation = [ratio(np.abs(a["native"] - a["retained"]).sum(dtype=np.float64),
                                a["retained"].sum(dtype=np.float64)) for a in captures[0] if "retained" in a]
        mode_counts = None
        if "event1_path_modes" in captures[0][0]:
            mode_counts = np.array([[a["event1_path_modes"] for a in row] for row in captures])
            native_event2 = np.array([[a["native_event2"] for a in row] for row in captures])
    finally:
        for row in captures:
            for capture in row:
                capture.close()
    n = frames["native"]
    c = frames["high"]
    r = frames["ref_high"]
    low = frames["e1"] + frames["e2"]
    ref_low = frames["ref_e1"] + frames["ref_e2"]
    stats = dict(continuous=camera_error(c, r), native=camera_error(n, r),
                 native_vs_continuous=camera_error(n, c), low=camera_error(low, ref_low),
                 gi_native=camera_error(n + frames["e2"], r + frames["ref_e2"]),
                 total_native=camera_error(n + low, r + ref_low), seconds=dates, readout_replay_l1=implementation)
    stats["per_view"] = {cam: dict(continuous=camera_error(c[:, i:i+1], r[:, i:i+1]),
                                  native=camera_error(n[:, i:i+1], r[:, i:i+1]))
                         for i, cam in enumerate(meta["cameras"])}
    s = support.sum((0, 1))
    stats["support"] = dict(query_count=int(s[0]), below_hemisphere_count=int(s[1]),
                            below_hemisphere_query_share=ratio(s[1], s[0]),
                            below_hemisphere_continuous_energy_share=ratio(s[2], c.sum() * spp),
                            below_hemisphere_native_energy_share=ratio(s[3], n.sum() * spp))
    stats["path_roles"] = {}
    for i, role in enumerate(("event_1", "event_2", "event_3")):
        rep = hist[:, :, i].sum(1)
        means = rep.mean(0)
        shares = rep / np.maximum(rep.sum(1, keepdims=True), 1e-30)
        stats["path_roles"][role] = {
            "shapes": {name: dict(share=float(shares[:, j].mean()),
                                   se=float(shares[:, j].std(ddof=1) / 2))
                       for j, name in enumerate(meta["shapes"]) if means[j] > 0},
            "grouped": grouped_shapes(shares, meta["shapes"]) }
    stats["depth_energy_share"] = {key: ratio(frames[key].sum(), c.sum()) for key in keys[-5:]}
    if mode_counts is not None:
        event1 = mode_counts.sum((0, 1))
        stats["event1_glossy_samples"] = {
            name: dict(share_within_shape=ratio(event1[i, 1], event1[i].sum()),
                       share_total_high=ratio(event1[i, 1], event1.sum()))
            for i, name in enumerate(meta["shapes"]) if event1[i].sum() > 0}
        physical = hist[:, :, 1].sum(1)
        approx = native_event2.sum(1)
        total = physical.mean(0).sum()
        stats["paired_event2_energy"] = {}
        for i, name in enumerate(meta["shapes"]):
            ph, na = physical[:, i], approx[:, i]
            if ph.sum() > 0:
                shares = (na - ph) / total
                stats["paired_event2_energy"][name] = dict(
                    share_physical=ratio(ph.mean(), total),
                    contribution_to_total_bias=float(shares.mean()),
                    contribution_se=float(shares.std(ddof=1) / 2),
                    bias_within_shape=ratio((na - ph).mean(), ph.mean()))
    if meta["scene"] == "bmw":
        stats["regions"] = {}
        for i, (r0, r1, c0, c1), title in CROPS:
            ix = np.s_[:, i:i+1, r0 // 4:r1 // 4, c0 // 4:c1 // 4]
            stats["regions"][title] = dict(continuous=camera_error(c[ix], r[ix], 1),
                                           native=camera_error(n[ix], r[ix], 1))
    stats["boundary_pass"] = (
        stats["low"]["nc_sys_rel_rmse"] < .02
        and abs(stats["low"]["bias"]) < max(.01, 3 * stats["low"]["bias_se"])
        and max(map(abs, stats["continuous"]["bias_interval_t95"])) <= .05
        and stats["continuous"]["nc_sys_rel_rmse"] <= .10
    )
    return stats, (frames, counts)


def grouped_shapes(shares, names):
    keys = ("floor", "paint", "headlight", "wheel", "underbody")

    def family(name):
        n = name.lower()
        if "floor" in n:
            return "floor"
        if "carshellnew" in n:
            return "paint"
        if "headlight" in n or n.startswith("lights"):
            return "headlight"
        if any(x in n for x in ("wheel", "tire", "tyre", "brake", "rim")):
            return "wheel"
        if any(x in n for x in ("underbody", "chassis", "exhaust", "underside", "bottom")):
            return "underbody"
        return "other"

    groups = np.asarray([family(n) for n in names] + ["other"])
    return {k: dict(share=float(shares[:, groups == k].sum(1).mean()),
                    se=float(shares[:, groups == k].sum(1).std(ddof=1) / 2))
            for k in (*keys, "other")}


def subkeys(query, meta):
    slot = query["slot"].astype(np.int64)
    scaled = query["position"] / meta["patch_cell"]
    side = np.clip(((scaled - np.floor(scaled)) * 2).astype(np.int64), 0, 1)
    xyz = side @ [4, 2, 1]
    x, y, z = query["local"].T
    a = ((np.arctan2(y, x).astype(np.float64) + np.pi) / (2 * np.pi)) * meta["nphi"]
    ih = np.clip((2 * a).astype(np.int64) - 2 * (slot % meta["nphi"]), 0, 1)
    iz = np.clip((2 * z * meta["nz"]).astype(np.int64) - 2 * (slot % meta["bins"] // meta["nphi"]), 0, 1)
    angle = iz * 2 + ih
    return dict(native_fit=slot, spatial=slot * 8 + xyz, angular=slot * 4 + angle,
                joint=slot * 32 + xyz * 4 + angle)


def fitted(keys, w, response):
    """The exact nonnegative weighted least-squares solution on observed slots."""
    observed, inv = np.unique(keys, return_inverse=True)
    numerator = np.stack([np.bincount(inv, weights=(w[:, c] * response[:, c])) for c in range(3)], -1)
    denominator = np.stack([np.bincount(inv, weights=w[:, c]) for c in range(3)], -1)
    estimate = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return observed, estimate


def lookup(keys, slots, values, fallback):
    idx = np.minimum(np.searchsorted(slots, keys), slots.size - 1)
    covered = slots[idx] == keys
    return np.where(covered[:, None], values[idx], fallback), covered


def query_error(ya, yb, a, b, thr, covered):
    w = np.square(thr)
    sq = (a - ya) * (b - yb) * w
    ref = ya * yb * w
    yr = (ya + yb) / 2
    px = (a + b) / 2
    cross = ratio(sq.sum(), ref.sum())
    return dict(rel_ss_cross=cross, systematic_rel_rms=math.sqrt(max(cross, 0)) if cross is not None else None,
                delta_energy=ratio(((px - yr) * thr).sum(), (yr * thr).sum()),
                coverage_count=float(covered.mean()), coverage_energy=ratio((yr[covered] * thr[covered]).sum(), (yr * thr).sum()),
                reference_replica_relative_noise=ratio((np.square(ya - yb) * w).sum() / 4, ref.sum()))


def query_analysis(file_dir, meta, table):
    inputs = [file_dir / f"query_{i}.npz" for i in range(6)]
    if not all(p.is_file() for p in inputs):
        return None
    fields = ("slot", "position", "local", "throughput", "target_a", "target_b", "sampled", "sid1", "sid2")
    staged = [[], []]
    times = []
    for i, source in enumerate(inputs):
        with np.load(source) as data:
            staged[i % 2].append({k: data[k] for k in fields})
            times.append(float(data["seconds"]))
    train, test = ({k: np.concatenate([d[k] for d in subset]) for k in fields} for subset in staged)
    keys_train, keys_test = (subkeys(q, meta) for q in (train, test))
    train_a, train_b = (train["target_" + r].astype(np.float64) for r in ("a", "b"))
    test_a, test_b = (test["target_" + r].astype(np.float64) for r in ("a", "b"))
    wt = np.square(train["throughput"].astype(np.float64))
    fallback = table.reshape(-1, 3)[test["slot"]]
    stats = dict(seconds=times, development_queries=len(train_a), holdout_queries=len(test_a),
                 native=query_error(test_a, test_b, fallback, fallback, test["throughput"], np.ones(len(test_a), bool)))
    shape_names = meta["shapes"]
    path_stats = {}
    for split, queries in (("development", train), ("holdout", test)):
        target = [(queries["target_" + r] * queries["throughput"]).sum(1, dtype=np.float64) for r in ("a", "b")]
        shape_pair = queries["sid1"].astype(np.int64) * len(shape_names) + queries["sid2"]
        n = len(shape_names) ** 2
        pair = np.stack([np.bincount(shape_pair, weights=w, minlength=n) / max(w.sum(), 1e-30) for w in target])
        top = np.argsort(pair.mean(0))[-8:][::-1]
        path_stats[split] = dict(
            top_ordered_shape_pairs=[
                [shape_names[key // len(shape_names)], shape_names[key % len(shape_names)], pair[:, key].tolist()]
                for key in top],
            delta_transmission_event1_share=[
                ratio(w[(queries["sampled"] & 64) != 0].sum(), w.sum()) for w in target],
            null_event1_share=[
                ratio(w[(queries["sampled"] & 1) != 0].sum(), w.sum()) for w in target],
            limitation="Shares are from two conditional estimates on the same prefix states. They are not independent camera replicas.")
    stats["path_families"] = path_stats
    shared = np.ones(len(test_a), bool)
    predictions = {"native": (fallback, fallback)}
    for name in keys_train:
        x, pa = fitted(keys_train[name], wt, train_a)
        _, pb = fitted(keys_train[name], wt, train_b)
        pred_a, seen = lookup(keys_test[name], x, pa, fallback)
        pred_b, _ = lookup(keys_test[name], x, pb, fallback)
        shared &= seen
        predictions[name] = (pred_a, pred_b)
        k = np.searchsorted(x, keys_train[name])
        stats[name] = dict(development_empirical_floor=query_error(train_a, train_b, pa[k], pb[k],
                                                                   train["throughput"], np.ones(len(k), bool)),
                           holdout=query_error(test_a, test_b, pred_a, pred_b, test["throughput"], seen),
                           observed_coefficients=len(x))
        if seen.any():
            stats[name]["holdout_covered"] = query_error(test_a[seen], test_b[seen], pred_a[seen], pred_b[seen],
                                                           test["throughput"][seen], seen[seen])
    counts = np.bincount(test["slot"], weights=((test_a + test_b) * test["throughput"]).sum(1) / 2,
                         minlength=meta["bins"] * meta["patch_count"])
    k = max(1, math.ceil(.001 * len(counts)))
    stats["holdout_query_energy_top_0_1pct_of_slots"] = ratio(np.partition(counts, -k)[-k:].sum(), counts.sum())
    if shared.any():
        stats["shared_holdout_subset"] = dict(
            energy_share=ratio(((test_a[shared] + test_b[shared]) * test["throughput"][shared]).sum(),
                               ((test_a + test_b) * test["throughput"]).sum()),
            query_share=float(shared.mean()),
            arms={name: query_error(test_a[shared], test_b[shared], a[shared], b[shared], test["throughput"][shared],
                                    shared[shared]) for name, (a, b) in predictions.items()})
    audit_path = file_dir / "construction.npz"
    if audit_path.exists():
        with np.load(audit_path) as audit:
            audit_counts = audit["counts"]
            audit_sums = audit["sums"]
        slots = test["slot"]
        x, y = (audit_sums[i, slots] / np.maximum(audit_counts[2 * i, slots, None], 1) for i in range(2))
        wt = test["throughput"]
        old_energy = (x * wt).sum(dtype=np.float64)
        new_energy = (y * wt).sum(dtype=np.float64)
        stats["paired_offset_probe_on_holdout_queries"] = dict(
            relative_energy_change=ratio(new_energy - old_energy, old_energy),
            relative_l1_change=ratio((np.abs(y - x) * wt).sum(dtype=np.float64), old_energy),
            old_conditional=query_error(test_a, test_b, x, x, wt, np.ones(len(x), bool)),
            new_conditional=query_error(test_a, test_b, y, y, wt, np.ones(len(y), bool)),
            limitation="32 probes per slot. The offset arms share random numbers and have one paired table estimate.")
    return stats


def historical():
    prior = ROOT / "evaluation/118D"
    raw_dir = ROOT / "results/ecro_learn118d/stageA"
    stats_path = prior / "stage_a2_oracle_fidelity_statistics.json"
    raw_path = raw_dir / "a2.json"
    stats = json.loads(stats_path.read_text())
    maps = raw_dir / "a2_maps.npz"
    rows = []
    with np.load(maps) as m:
        x = np.array([m[f"oracle_high_{i}"] for i in range(6)], dtype=np.float64)
        r = np.array([m[f"ref_high_{i}"] for i in range(6)], dtype=np.float64)
        for i, (r0, r1, c0, c1), label in CROPS:
            u, v = x[i, r0:r1, c0:c1], r[i, r0:r1, c0:c1]
            rows.append(dict(name=label, bias=ratio((u - v).sum(), v.sum()), raw_rel_l1=ratio(np.abs(u - v).sum(), v.sum())))
    d = np.array(stats["CG_group_bias"]["HIGH"]["pooled"]["d_g"])
    stage_a = json.loads((prior / "stage_a_rules_a1_a2.json").read_text())
    return dict(raw_summary_json_matches_package=(json.loads(raw_path.read_text()) == stats),
                native_raw_rel_l1=stats["C1_ladder"][-1]["rel_l1"],
                maps_raw_rel_l1=ratio(np.abs(x - r).sum(), r.sum()), maps_sha256=hashlib.sha256(maps.read_bytes()).hexdigest(),
                block16=stats["C2"]["block16"], group_bias=float(d.mean()), group_bias_se=float(d.std(ddof=1) / np.sqrt(len(d))),
                regions_from_raw_maps=rows, bmw_top_0_1pct=stage_a["bmw"]["N3"]["ref_top01_share"],
                lr3_top_0_1pct=stage_a["lr3"]["N3"]["ref_top01_share"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spp", type=int, default=128)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"historical": historical(), "spp_per_camera_replica": args.spp}
    for scene in ("bmw", "lr3"):
        folder = args.raw / scene
        if not (folder / "meta.json").is_file():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        scene_info = dict(meta=meta)
        result[scene] = scene_info
        stats, outputs = camera_analysis(folder, args.spp, meta)
        if stats is None:
            continue
        scene_info["camera"] = stats
        if (folder / "identity.json").exists():
            scene_info["paired_identity"] = json.loads((folder / "identity.json").read_text())
        images, counts = outputs
        np.savez_compressed(args.out / f"{scene}_raw_{args.spp}.npz",
                            **{key: value.mean(0).astype(np.float32) for key, value in images.items()})
        if (folder / "construction.npz").is_file():
            with np.load(folder / "construction.npz") as audit:
                c = audit["counts"]
                x = audit["sums"]
                relative = x / np.maximum(c[[0, 2], :, None], 1)
                src = counts.sum((0, 1))
                scene_info["construction"] = dict(
                    spp=int(audit["spp"]), offsets=audit["offsets"].tolist(), seconds=float(audit["seconds"]),
                    total_probe=int(src.size) * int(audit["spp"]),
                    query_seen_slots=int(np.count_nonzero(src)),
                    query_weighted_same_patch=np.average(
                        c[[1, 3]] / int(audit["spp"]), weights=src, axis=1).tolist(),
                    raw_counts=c.sum(1).tolist(),
                    probe_difference_l1=ratio(np.abs(relative[0] - relative[1]).sum(), relative[0].sum()),
                    probe_bias=ratio((relative[1] - relative[0]).sum(), relative[0].sum()))
        if scene == "bmw":
            name = ROOT / "results/ecro_learn118d/stageA/amd2/bmw_frames/oracle_table.npz"
            tab = np.load(name)["B"]
            scene_info["retained_table_sha256"] = hashlib.sha256(np.ascontiguousarray(tab).tobytes()).hexdigest()
        else:
            tab = np.mean([np.load(folder / f"native_{j}.npz")["table"] for j in range(4)], axis=0)
        query = query_analysis(folder, meta, tab)
        if query is not None:
            scene_info["query"] = query
    dest = args.out / "summary.json"
    dest.write_text(json.dumps(result, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
