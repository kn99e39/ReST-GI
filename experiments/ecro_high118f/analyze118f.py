"""Calculate qualified spatial errors and contribution-weighted retained evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

from diagnose118f import MAX_GRID, RULE, T, geometry_cells

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results/ecro_high118e"


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def cross_norm(a):
    n = len(a)
    return float((np.square(a.sum(0)).sum() - np.square(a).sum()) / (n * (n - 1)))


def measure(prediction, reference, population):
    if reference.shape[1] == 0:
        return {"n": 0}
    weight = np.sqrt(population)[None, :, None]
    target = reference * weight
    guess = prediction * weight
    expected = cross_norm(target)
    if expected <= 0:
        return {"n": reference.shape[1], "reference_cross_energy": expected, "precision": False}
    err = cross_norm(guess - target)
    num = ((prediction - reference) * population[None, :, None]).sum((1, 2))
    denom = (reference.mean(0) * population[:, None]).sum()
    rnoise = float(np.sqrt(target.var(0, ddof=1).sum() / (len(target) * expected)))
    gnoise = float(np.sqrt(guess.var(0, ddof=1).sum() / (len(guess) * expected)))
    return dict(n=reference.shape[1], reference_cross_energy=expected,
                rms=float(np.sqrt(max(0, err) / expected)), squared_error_signed=err,
                reference_noise=rnoise, prediction_noise=gnoise,
                precision=rnoise <= .15 and gnoise <= .15,
                bias=ratio(num.mean(), denom), bias_se=ratio(num.std(ddof=1) / np.sqrt(len(num)), denom))


def summaries(levels, exact, bin_mean, pop, chosen):
    return {level: dict(exact=measure(value[:, chosen], exact[:, chosen], pop[chosen]),
                        bin_mean=measure(value[:, chosen], bin_mean[:, chosen], pop[chosen]))
            for level, value in levels.items()}


def predictions(table, counts, row, xy):
    levels = {}
    accepted = {}
    fallback = {}
    previous = np.zeros((len(table), len(row), 3), np.float64)
    for level in (1, 2, 4, 8):
        shrink = MAX_GRID // level
        b, n = counts.shape[:2]
        total = table.reshape(b, n, level, shrink, level, shrink, 3).sum((3, 5))
        cnt = counts.reshape(b, n, level, shrink, level, shrink).sum((3, 5))
        np.testing.assert_array_equal(cnt.sum((2, 3)), counts.sum((2, 3)))
        np.testing.assert_allclose(total.sum((2, 3)), table.sum((2, 3)), rtol=1e-12)
        i, j = (xy // shrink).T
        counts_at_hit = cnt[:, row, i, j]
        values = total[:, row, i, j] / np.maximum(counts_at_hit[..., None], 1)
        previous = np.where(counts_at_hit[..., None] > 0, values, previous)
        levels[level] = previous
        accepted[level] = counts_at_hit
        fallback[level] = counts_at_hit == 0
    return levels, accepted, fallback


def load_case(path, tier, source):
    meta = json.loads((path / "meta.json").read_text())
    with np.load(path / "queries.npz") as data:
        query = dict(data.items())
    records = []
    for replica in range(RULE["sampling"]["replicas"]):
        with np.load(path / f"tier{tier}_source{source}_replica{replica}.npz") as f:
            records.append(dict(f.items()))
    row = np.searchsorted(query["keys"], query["slot"])
    row = np.minimum(row, len(query["keys"]) - 1)
    supported = query["keys"][row] == query["slot"]
    first = records[0]
    xy = geometry_cells(query["position"], first["axes"][row], first["lower"][row], first["extent"][row])
    t = np.asarray([r["table"] for r in records])
    c = np.asarray([r["counts"] for r in records])
    assert np.isfinite(t).all() and (t >= 0).all() and (c >= 0).all()
    levels, accepted, fallback = predictions(t, c, row, xy)
    weight = np.asarray(query["throughput"], np.float64)[None, ...]
    ref = np.asarray([r["ref"] for r in records]) * weight[:, None]
    assert np.isfinite(ref).all() and (ref >= 0).all()
    levels = {k: v * weight for k, v in levels.items()}
    return meta, query, supported, ref, levels, accepted, fallback, records


def case_metrics(path, tier, source):
    meta, q, supported, ref, levels, accepted, fallback, records = load_case(path, tier, source)
    energy = ref[:, 0].mean(0).sum(1)
    pop = q["population_weight"]
    view_split = np.asarray([v[0] for v in meta["views"]])[q["view"]]
    record = dict(light=json.loads(str(records[0]["light"])),
                  seconds=[r["seconds"].tolist() for r in records], keys=len(q["keys"]), stages={})
    parents = q["keys"] // meta["bins"]
    record["layout_bytes"] = dict(key_ids=int(q["keys"].nbytes),
                                  axes_lower_extent=len(np.unique(parents)) * 24,
                                  dense_rgb_all_levels=len(parents) * (1 + 4 + 16 + 64) * 12,
                                  support_mask_if_required=len(parents) * (1 + 4 + 16 + 64))
    record["layout_bytes"]["dense_rgb_finest"] = len(parents) * 64 * 12
    exact, angle_mean = ref[:, 0], ref[:, 1]
    curvature = curvature_predictions = None
    if meta["scene"] != "sharp":
        with np.load(E / "stageC69" / meta["scene"] / "layout.npz") as layout:
            curvature = np.isin(q["slot"] // meta["bins"], layout["parent_ids"])
            curvature_predictions = np.where(curvature[None, :, None], levels[2], levels[1])
    for split in ("development", "evaluation"):
        target = record["stages"][split] = {}
        for i, name in enumerate(meta["regions"]):
            region = (q["region"] == i) & (view_split == split)
            hit = region & supported
            coverage = ratio((energy * pop)[hit].sum(), (energy * pop)[region].sum())
            entry = dict(total_states=int(region.sum()), covered_states=int(hit.sum()), energy_coverage=coverage,
                         angular=measure(angle_mean[:, region], exact[:, region], pop[region]),
                         angular_on_covered=measure(angle_mean[:, hit], exact[:, hit], pop[hit]),
                         levels=summaries(levels, exact, angle_mean, pop, hit))
            if curvature is not None:
                entry["curvature"] = summaries({"matched_2x2_layout": curvature_predictions}, exact, angle_mean, pop, hit)
                entry["curvature"]["energy_selected"] = ratio((energy * pop)[region & curvature].sum(),
                                                                (energy * pop)[region].sum())
            entry["position_geometry"] = position_geometry(q, records, hit, exact)
            entry["within_child"] = child_pairs(q, records, hit, angle_mean)
            for level in levels:
                count = accepted[level][:, hit]
                ff = fallback[level][:, hit]
                energy_hit = pop[hit] * energy[hit]
                entry["levels"][level].update(
                    fallback_query=float(ff.mean()) if ff.size else None,
                    fallback_energy=ratio((ff.mean(0) * energy_hit).sum(), energy_hit.sum()),
                    low_count_rate=float(((count > 0) & (count < 8)).mean()) if count.size else None,
                    theoretical_rgb_bytes=int(len(q["keys"]) * level**2 * 12))
            target[name] = entry
    if meta["scene"] == "bmw":
        record["principal_by_view"] = {}
        for v, (split, label, _) in enumerate(meta["views"]):
            if split != "evaluation":
                continue
            region = (q["region"] == meta["regions"].index("principal")) & (q["view"] == v)
            hit = region & supported
            record["principal_by_view"][label] = dict(
                coverage=ratio((energy * pop)[hit].sum(), (energy * pop)[region].sum()),
                levels=summaries(levels, exact, angle_mean, pop, hit))
    return record


def child_pairs(query, records, chosen, angle_mean):
    rows = np.flatnonzero(chosen)
    if not len(rows):
        return {"pairs": 0}
    hit = records[0]
    slot = np.searchsorted(query["keys"], query["slot"][rows])
    xy = geometry_cells(query["position"][rows], hit["axes"][slot], hit["lower"][slot], hit["extent"][slot])
    child = slot * 4 + (xy // 4) @ [2, 1]
    ordered = np.argsort(child, kind="stable")
    _, start, count = np.unique(child[ordered], return_index=True, return_counts=True)
    a, b = (rows[ordered[idx]] for idx in (start[count > 1], (start + count - 1)[count > 1]))
    if not len(a):
        return {"pairs": 0}
    va = angle_mean[:, a] / np.maximum(query["throughput"][a], 1e-30)
    vb = angle_mean[:, b] / np.maximum(query["throughput"][b], 1e-30)
    contrast = measure(vb, va, np.ones(len(a)))
    contrast["pairs"] = len(a)
    contrast["mean_distance_m"] = float(np.linalg.norm(query["position"][a] - query["position"][b], axis=1).mean())
    return contrast


def position_geometry(query, records, chosen, exact):
    # Same-slot response differences with real geometry on both hits. Descriptive
    # correlation only, since the directions need not be identical within a bin.
    indices = np.flatnonzero(chosen)
    if not len(indices):
        return {"pairs": 0}
    slots = query["slot"][indices]
    keys, starts = np.unique(slots, return_index=True)
    pairs = [(indices[starts[j]], indices[np.flatnonzero(slots == k)[-1]]) for j, k in enumerate(keys)]
    a, b = np.asarray([(x, y) for x, y in pairs if x != y], dtype=np.int64).reshape(-1, 2).T
    if not len(a):
        return {"pairs": 0}
    coeff = np.mean([f["first"][0] for f in records], axis=0)
    delta = exact[:, a] / np.maximum(query["throughput"][a], 1e-30) - exact[:, b] / np.maximum(query["throughput"][b], 1e-30)
    response = np.linalg.norm(delta.mean(0), axis=-1)
    spatial = np.linalg.norm(query["position"][a] - query["position"][b], axis=-1)
    normal = np.linalg.norm(query["normal"][a] - query["normal"][b], axis=-1)
    same_shape = np.abs(coeff[a] - coeff[b])
    result = dict(pairs=len(a), mean_distance_m=float(spatial.mean()), mean_normal_chord=float(normal.mean()),
                  mean_local_return_difference=float(same_shape.mean()),
                  signed_cross_pair_energy=cross_norm(delta))
    if len(a) >= 4 and np.std(response) > 0:
        for k, feature in (("distance", spatial), ("normal", normal), ("local_return", same_shape)):
            result[k + "_correlation"] = float(np.corrcoef(feature, response)[0, 1]) if np.std(feature) > 0 else None
    return result


def stage_a2(base, tier):
    report = {s: {i: case_metrics(base / s, tier, i) for i in range(2)} for s in ("bmw", "lr3", "sharp")}
    principal = report["bmw"][0]["stages"]["evaluation"]["principal"]
    fine, coarse = (principal["levels"][i]["exact"] for i in (8, 1))
    precise = fine.get("precision", False) and coarse.get("precision", False)
    coverage = (principal["energy_coverage"] or 0) >= .70
    enough = (precise and coverage and fine["rms"] <= .25 and abs(fine["bias"]) <= .15
              and fine["rms"] <= .75 * coarse["rms"])
    lr3 = report["lr3"][0]["stages"]["evaluation"]
    lr3_precision = all(v["levels"][8]["exact"].get("precision", False) for v in lr3.values())
    lr3_coverage = all((v["energy_coverage"] or 0) >= .70 for v in lr3.values())
    report["gate"] = dict(precision=bool(precise), coverage=bool(coverage), adequacy=bool(enough),
                          lr3_control_precision=lr3_precision, lr3_control_coverage=lr3_coverage,
                          needs_extension=tier == 0 and (not precise or not coverage or not lr3_precision or not lr3_coverage))
    return report


def retained_child_contrast(query, row, bins, mask, nb):
    """Descriptive same-child and same-bin pairs within two degrees in the native frame."""
    indices = np.flatnonzero(mask)
    if not len(indices):
        return {"pairs": 0}
    key = row[indices] * nb + bins[indices]
    order = np.argsort(key, kind="stable")
    _, start, count = np.unique(key[order], return_index=True, return_counts=True)
    norm = query["local"] / np.maximum(np.linalg.norm(query["local"], axis=1, keepdims=True), 1e-30)
    pos = query["position"]
    left, right = [], []
    for first, size in zip(start[count > 1], count[count > 1]):
        offsets = np.linspace(0, size - 1, min(int(size), 32), dtype=int)
        choices = indices[order[first + offsets]]
        a, rest = choices[0], choices[1:]
        nearby = rest[(norm[rest] @ norm[a]) >= np.cos(np.deg2rad(2.))]
        if len(nearby):
            d = np.linalg.norm(pos[nearby] - pos[a], axis=1)
            farthest = d.argmax()
            if d[farthest] > 1e-5:
                left.append(a)
                right.append(nearby[farthest])
    if not left:
        return {"pairs": 0}
    conditional = np.stack([query["target_a"], query["target_b"]])
    a, b = conditional[:, left], conditional[:, right]
    signal = cross_norm(np.concatenate((a, b), axis=1)) * .5
    delta = cross_norm(a - b)
    return dict(pairs=len(left), relative_pair_contrast=ratio(np.sqrt(max(delta, 0)), np.sqrt(max(signal, 0))),
                signed_contrast_energy=delta, angle_max_deg=2.,
                median_distance_m=float(np.median(np.linalg.norm(pos[left] - pos[right], axis=1))))


def retained(scene, remote):
    stage = E / "stageC69" / scene
    evidence = E / scene
    with np.load(stage / "layout.npz") as layout:
        parents, axes, cut = (layout[k] for k in ("parent_ids", "axes", "cut"))
    stage_meta = json.loads((stage / "meta.json").read_text())
    old_meta = json.loads((evidence / "meta.json").read_text())
    assert stage_meta["shapes"] == old_meta["shapes"]
    assert stage_meta["xml_sha256"] in (old_meta["xml_sha256"], old_meta["xml_lf_sha256"])
    files = sorted(evidence.glob("query_*.npz"))
    fields = ("position", "local", "slot", "throughput", "sid2", "pixel", "target_a", "target_b")
    chunks = {k: [] for k in fields}
    views = []
    for i, path in enumerate(files):
        with np.load(path) as read:
            for k in fields:
                chunks[k].append(read[k])
            views.append(np.full(len(read["slot"]), i))
    q = {k: np.concatenate(v) for k, v in chunks.items()}
    view = np.concatenate(views)
    nb = old_meta["bins"]
    pid, bn = np.divmod(q["slot"], nb)
    pmap = np.full(len(axes), -1, np.int64)
    pmap[parents] = np.arange(len(parents))
    group = pmap[pid]
    selected = group >= 0
    quad = (np.take_along_axis(q["position"], axes[pid].astype(int), axis=1) >= cut[pid]) @ [2, 1]
    row = np.where(selected, len(axes) + 4 * group + quad, pid)
    gt = np.stack([q["target_a"], q["target_b"]]) * q["throughput"][None]
    avg = gt.mean(0, dtype=np.float64)
    energy = avg.sum(1)
    predictions_by_replica = []
    count_queries = []
    replay = []
    for i in range(4):
        with np.load(stage / f"table_{i}.npz") as table, np.load(remote / f"retained_{scene}/children_{i}.npz") as counts:
            c = counts["child_counts"]
            np.testing.assert_array_equal(c.sum(1), table["counts"][parents])
            replay.append(dict(seconds=float(counts["seconds"]), occupied=int((c > 0).sum()), slots=c.size,
                               low=int(((c > 0) & (c < 8)).sum()), zero=int((c == 0).sum())))
            count_queries.append(np.where(selected, c[np.maximum(group, 0), quad, bn], -1))
            predictions_by_replica.append([table["native"][pid, bn] * q["throughput"],
                                           table["candidate"][row, bn] * q["throughput"]])
    replicas = np.asarray(predictions_by_replica)
    preds = replicas.mean(0, dtype=np.float64)
    prediction_halves = np.stack([replicas[:2].mean(0, dtype=np.float64),
                                replicas[2:].mean(0, dtype=np.float64)])
    del replicas, predictions_by_replica
    counts = np.asarray(count_queries)
    missing = (counts == 0).mean(0)
    low = ((counts > 0) & (counts < 8)).mean(0)
    shape = np.asarray(old_meta["shapes"])[q["sid2"]]
    masks = dict(all=np.ones_like(selected), selected=selected, unselected=~selected)
    if scene == "bmw":
        masks["principal"] = np.char.startswith(shape.astype(str), "lightsReflector__00__")
        masks["other_headlight"] = (np.char.startswith(shape.astype(str), "lights")) & ~masks["principal"]
        y, x = np.divmod(q["pixel"], 160)
        masks["historical_headlight_crop"] = (view == 4) & (y >= 25) & (y < 55) & (x >= 40) & (x < 80)
    else:
        masks["sofa"] = np.char.startswith(shape.astype(str), "Sofa_") | np.char.startswith(shape.astype(str), "Cushions_")
    masks["floor"] = np.char.startswith(shape.astype(str), "Floor")
    summary = {}
    for name, region in list(masks.items()):
        if name not in ("all", "selected", "unselected"):
            masks[f"{name}_selected"] = region & selected
            masks[f"{name}_unselected"] = region & ~selected
    for name, m in masks.items():
        true_energy = energy[m].sum()
        native, correction = preds[:, m].sum((1, 2))
        selected_energy = energy[m & selected].sum()
        summary[name] = dict(
            states=int(m.sum()), reference_energy_share=ratio(true_energy, energy.sum()),
            selected_energy_fraction=ratio(selected_energy, true_energy),
            native_signed_error_over_all=ratio(native - true_energy, energy.sum()),
            correction_signed_error_over_all=ratio(correction - true_energy, energy.sum()),
            native_bias=ratio(native - true_energy, true_energy), correction_bias=ratio(correction - true_energy, true_energy),
            fallback_query_rate=ratio(missing[m].sum(), (m & selected).sum()),
            fallback_energy_fraction=ratio((missing[m] * energy[m]).sum(), selected_energy),
            low_count_energy_fraction=ratio((low[m] * energy[m]).sum(), selected_energy),
            native_conditional_query=measure(prediction_halves[:, 0, m], gt[:, m], np.ones(m.sum())),
            spatial_conditional_query=measure(prediction_halves[:, 1, m], gt[:, m], np.ones(m.sum())))
    contrast_regions = ("principal", "other_headlight") if scene == "bmw" else ("sofa",)
    contrasts = {name: retained_child_contrast(q, row, bn, masks[name] & selected, nb)
                 for name in contrast_regions}
    result = dict(replay=replay, strata=summary, retained_child_contrast=contrasts)
    if scene == "bmw":
        with np.load(remote / "retained_d/aggregation.npz") as f:
            eq, pooled = (f[k][pid, bn] * q["throughput"] for k in ("equal", "pooled"))
            count = f["total_counts"][pid, bn]
            result["aggregation"] = dict(
                equal_bias=ratio(eq.sum(dtype=np.float64) - energy.sum(), energy.sum()),
                pooled_bias=ratio(pooled.sum(dtype=np.float64) - energy.sum(), energy.sum()),
                signed_change_over_reference=ratio((pooled.astype(np.float64) - eq).sum(), energy.sum()),
                l1_change_over_reference=ratio(np.abs(pooled.astype(np.float64) - eq).sum(), energy.sum()),
                all_zero_reference_energy_fraction=ratio(energy[count == 0].sum(), energy.sum()),
                all_low_reference_energy_fraction=ratio(energy[(count > 0) & (count < 8)].sum(), energy.sum()),
                sometimes_zero_reference_energy_fraction=ratio(energy[f["zero_counts"][pid, bn] > 0].sum(), energy.sum()),
                sometimes_low_reference_energy_fraction=ratio(energy[f["low_counts"][pid, bn] > 0].sum(), energy.sum()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("remote", type=Path)
    p.add_argument("--tier", type=int, choices=(0, 1), default=0)
    p.add_argument("--retained", action="store_true")
    args = p.parse_args()
    if args.retained:
        report = {s: retained(s, args.remote) for s in ("bmw", "lr3")}
        name = "retained"
    else:
        report = stage_a2(args.remote, args.tier)
        name = f"tier{args.tier}"
        print(report["gate"], flush=True)
    (args.remote / f"{name}_analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
