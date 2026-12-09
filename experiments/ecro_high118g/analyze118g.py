"""Contribution-weighted, cross-replica inference for WL118G."""

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from diagnose118g import RULE, pack
from geometry118g import REGIONS

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT / "results/ecro_high118f/raw69"
sys.path.insert(0, str(ROOT / "experiments/ecro_high118f"))
from analyze118f import load_case
RATIOS = ("accept", "geom_support", "direct_support", "parent_horizon", "different_object",
          "different_primitive", "different_parent", "different_first_suffix_shape", "different_support")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cross(r, weights):
    a = np.asarray(r, dtype=np.float64)
    return float(np.mean([np.sum(a[i] * a[j] * weights[:, None])
                         for i, j in combinations(range(len(a)), 2)]))


def ratio(a, b):
    return float(a / b) if b > 0 else None


def error(pred, ref, weights):
    den = cross(ref, weights)
    if not len(weights) or den <= 0:
        return {"n": len(weights), "reference_squared": den, "precision": False}
    err = cross(pred-ref, weights)
    noise = lambda x: float(np.sqrt(np.sum(x.var(axis=0, ddof=1)*weights[:, None]) / (len(x)*den)))
    nr, npred = noise(ref), noise(pred)
    bias = np.sum((pred-ref)*weights[None, :, None], axis=(1, 2))
    scale = np.sum(ref.mean(0)*weights[:, None])
    return dict(n=len(weights), reference_squared=den, error_squared=err, rms=float(np.sqrt(max(err, 0)/den)),
                bias=ratio(bias.mean(), scale), bias_se=ratio(bias.std(ddof=1)/np.sqrt(len(bias)), scale),
                reference_noise=nr, prediction_noise=npred, precision=nr <= .15 and npred <= .15)


def component(a, b, scale, weights):
    rms2 = cross(a-b, weights)
    noise2 = np.sum((a-b).var(0, ddof=1)*weights[:, None])/len(a)
    return dict(rms=ratio(np.sqrt(max(rms2, 0)), np.sqrt(max(scale, 0))),
                squared_difference=rms2, noise=ratio(np.sqrt(noise2), np.sqrt(max(scale, 0))))


def pair_contrast(endpoints, weights):
    count = len(weights)
    signal = cross(np.concatenate((endpoints[:, 0], endpoints[:, 1]), axis=1), np.tile(weights, 2)) * .5
    result = component(endpoints[:, 0], endpoints[:, 1], signal, weights)
    variance = [a.var(0, ddof=1).sum(axis=1)*weights/len(a) for a in (endpoints[:, 0], endpoints[:, 1])]
    result["endpoint_noise"] = [ratio(np.sqrt(v.sum()), np.sqrt(max(signal, 0))) for v in variance]
    result["largest_pair_noise_share"] = [ratio(v.max(initial=0), v.sum()) for v in variance]
    result["pair_count"] = count
    return result


def auth(scene, identity):
    reference = PREV / scene
    check = json.loads((ROOT / "evaluation/118F/resource_and_provenance.json").read_text())["raw_sha256"]
    pinned = {"queries.npz": identity["query_sha256"], **identity["reference_hashes"]}
    for name, h in pinned.items():
        assert h == check[f"{scene}/{name}"] == digest(reference / name), (scene, name)
    return reference


def measure_scene(scene, remote, tier, sources=(0, 1)):
    folder = remote / scene
    identity = json.loads((folder / "identity.json").read_text())
    src = auth(scene, identity)
    meta = identity["previous"]
    select = pack(folder / "query_index.npz")["index"]
    q = {k: v[select] for k, v in pack(src / "queries.npz").items() if k != "keys"}
    geom = pack(folder / "geometry.npz")
    lookup = geom["row"]
    valid = lookup >= 0
    lookup = np.maximum(lookup, 0)
    split = np.asarray([v[0] for v in meta["views"]])[q["view"]]
    result = dict(support=json.loads((folder / "support.json").read_text()), sources={},
                  lookup_key_bytes=len(geom["parent"]) * 8, diagnostic_area_bank_bytes=(
                      sum(geom[k].nbytes for k in ("prim", "uv", "cdf", "start", "end"))),
                  surveyed_rgb_bytes=len(geom["parent"]) * 12, setup_s=identity["layout_seconds"])
    for light in sources:
        logs = [pack(folder / f"tier{tier}_source{light}_replica{i}.npz") for i in range(4)]
        ref = np.stack([pack(src / f"tier1_source{light}_replica{i}.npz")["ref"][:, select] for i in range(4)])
        tp = q["throughput"][None, None]
        ref *= tp
        ref_live, ref_bin = ref[:, 0], ref[:, 1]
        predictions = np.stack([f["value"][:, lookup] for f in logs]) * tp
        _, _, historical_supported, _, historical, _, _, _ = load_case(src, 1, light)
        historical_supported = historical_supported[select]
        f_table = historical[8][:, select]
        assert np.isfinite(predictions).all() and (predictions >= 0).all()
        spp = int(logs[0]["spp"])
        counts = np.stack([f["metrics"][:, lookup] for f in logs])
        rates = counts.mean(0) / spp
        pos = np.stack([f["position"][:, lookup] for f in logs]).mean(0)
        shifts = np.linalg.norm(pos[1] / np.maximum(counts[:, 0].mean(0), 1)[:, None] - pos[0] / spp, axis=-1)
        w = q["population_weight"]
        physical_energy = ref_bin.mean(0).sum(1) * w
        pair_id = logs[0]["pairs"]
        endpoints = np.stack([f["endpoints"] for f in logs])
        pair_stats = np.stack([f["pair_stats"] for f in logs]).mean(0)
        light_report = dict(spp=spp, seeds=[int(f["seed"]) for f in logs],
                            worker_seconds=np.stack([x["seconds"] for x in logs]).sum(0).tolist(), cases={})
        result["sources"][light] = light_report
        for s in ("development", "evaluation"):
            for name in REGIONS[scene]:
                region = (split == s) & (q["region"] == meta["regions"].index(name))
                use = region & valid
                p, y, population = predictions[:, :, use], ref_bin[:, use], w[use]
                selected = physical_energy[use]
                measure = {key: error(p[:, i], y, population) for i, key in enumerate(("D", "DA", "R"))}
                live = {key: error(p[:, i], ref_live[:, use], population) for i, key in enumerate(("D", "DA", "R"))}
                energy_coverage = ratio(selected.sum(), physical_energy[region].sum())
                support = {k: ratio(np.dot(rates[i, use], selected), selected.sum()) for i, k in enumerate(RATIOS)}
                support["accepted_position_shift_m"] = ratio(np.dot(shifts[use], selected), selected.sum())
                support["zero_accept_query_replica_fraction"] = float((counts[:, 0, use] == 0).mean())
                norm = measure["D"]["reference_squared"]
                match = dict(normalization=component(p[:, 1], p[:, 0], norm, population),
                             reverse_hit=component(p[:, 2], p[:, 1], norm, population))
                for label, a, b in (("normalization", p[:, 1], p[:, 0]), ("reverse_hit", p[:, 2], p[:, 1])):
                    match[label]["signed_energy_over_target"] = ratio(
                        ((a-b).mean(0).sum(1)*population).sum(), (y.mean(0).sum(1)*population).sum())
                keep_pair = use[pair_id]
                collided = pair_id[keep_pair]
                contrasts = endpoints[:, :, keep_pair] * q["throughput"][collided][None, None, :, :]
                pair_w = w[collided]
                contrast = pair_contrast(contrasts, pair_w)
                similar_normals = geom["normal_angle"][collided] <= 1
                err_squared = measure["D"].get("error_squared", 0)
                errors_on_collision = cross(predictions[:, 0, collided]-ref_bin[:, collided], pair_w)
                collision = dict(n=len(collided), query_count_fraction=ratio(len(collided), use.sum()),
                    energy_share=ratio(physical_energy[collided].sum(), selected.sum()),
                    squared_residual_share=ratio(errors_on_collision, err_squared),
                    contrast=contrast, disconnected=int(geom["disconnected"][collided].sum()),
                    same_geometric_normal_within_1_degree=pair_contrast(
                        contrasts[:, :, similar_normals], pair_w[similar_normals]),
                    multi_component_states=int((geom["component_count"][use] > 1).sum()),
                    omitted_axis_mean_m=float(geom["depth"][collided].mean()) if len(collided) else None,
                    omitted_axis_median_m=float(np.median(geom["depth"][collided])) if len(collided) else None,
                    normal_chord_degrees=float(geom["normal_angle"][collided].mean()) if len(collided) else None,
                    changed_first_suffix_shape=float(pair_stats[2, keep_pair].mean()) if len(collided) else None,
                    both_next_hits=float(pair_stats[3, keep_pair].mean()) if len(collided) else None)
                overlap = use & historical_supported
                matched = {key: error(predictions[:, i, overlap], ref_bin[:, overlap], w[overlap])
                           for i, key in enumerate(("D", "DA", "R"))}
                matched["historical_8x8"] = error(f_table[:, overlap], ref_bin[:, overlap], w[overlap])
                matched["energy_coverage"] = ratio(physical_energy[overlap].sum(), physical_energy[region].sum())
                variance_mass = np.sum(p[:, 0].var(0, ddof=1), axis=1)*population
                variance_by_address = np.bincount(lookup[use], weights=variance_mass, minlength=len(geom["parent"]))
                j = int(variance_by_address.argmax())
                variance = dict(parent=int(geom["parent"][j]), native_bin=int(geom["bin"][j]),
                                noise_share=ratio(variance_by_address[j], variance_by_address.sum()),
                                address=int(j), supported_states=int(np.count_nonzero(use & (lookup == j))),
                                direct_rgb_replica_sums=predictions[:, 0, use & (lookup == j)].sum((1, 2)).tolist())
                light_report["cases"][f"{s}/{name}"] = dict(
                    population_states=int(region.sum()), support_states=int(use.sum()), coverage=energy_coverage,
                    bin=measure, live=live, bin_vs_live=error(y, ref_live[:, use], population),
                    matched_components=match, projected_support=support, collision=collision,
                    historical_overlap=matched, largest_direct_variance_address=variance)
        if scene == "bmw":
            principal = valid & (q["region"] == meta["regions"].index("principal"))
            light_report["principal_by_view"] = {}
            for view, (case_split, label, _) in enumerate(meta["views"]):
                if case_split != "evaluation":
                    continue
                use = principal & (q["view"] == view)
                light_report["principal_by_view"][label] = dict(
                    live=error(predictions[:, 0, use], ref_live[:, use], w[use]),
                    bin=error(predictions[:, 0, use], ref_bin[:, use], w[use]))
    return result


def gate(report, tier):
    primary = [v["cases"]["evaluation/principal"] for v in report["bmw"]["sources"].values()]
    precise = [all(s["precision"] for s in c["bin"].values()) for c in primary]
    supported = [c["coverage"] >= .9 for c in primary]
    projection = []
    collision = []
    pair_precision = []
    for c, p, s in zip(primary, precise, supported):
        a, b = c["bin"]["D"], c["bin"]["R"]
        component = c["matched_components"]
        projection.append(p and s and a["rms"] <= .75*b["rms"] and
                          any(v["rms"] >= .10 and v["noise"] <= .15 for v in component.values()))
        t = c["collision"]
        v = t["contrast"]
        material_support = t["energy_share"] >= .10 and (t["squared_residual_share"] or 0) >= .20
        endpoints_precise = all(x is not None and x <= .15 for x in v["endpoint_noise"])
        pair_precision.append(not material_support or endpoints_precise)
        collision.append(p and s and material_support and (v["rms"] or 0) >= .25 and endpoints_precise)
    return dict(precise=precise, supported=supported, projection_material=all(projection),
                projection_candidate_eligible=all(projection) and all(
                    c["bin"]["D"]["rms"] <= .25 and abs(c["bin"]["D"]["bias"]) <= .15 for c in primary),
                address_material=all(collision), pair_precision=pair_precision,
                needs_precision_extension=tier == 0 and not all(precise + pair_precision))


def compare_3d(report, remote, tier):
    result = {}
    for scene in REGIONS:
        base, box = remote / scene, remote / f"{scene}_3d"
        if not box.is_dir():
            continue
        meta = json.loads((base / "identity.json").read_text())
        src = auth(scene, meta)
        index = pack(base / "query_index.npz")["index"]
        np.testing.assert_array_equal(index, pack(box / "query_index.npz")["index"])
        q = {k: v[index] for k, v in pack(src / "queries.npz").items() if k != "keys"}
        support = json.loads((box / "support.json").read_text())
        addr = pack(box / "geometry.npz")
        prev = pack(base / "geometry.npz")
        eligible = (addr["row"] >= 0) & (prev["row"] >= 0)
        winner = dict(diagnostic_grid=support["grid"], projected_keys=len(prev["parent"]), volume_keys=len(addr["parent"]),
                      both_supported=int(eligible.sum()), total=len(eligible), sources={})
        result[scene] = winner
        split = np.asarray([x[0] for x in meta["previous"]["views"]])[q["view"]]
        population = q["population_weight"]
        for i in range(2):
            masks = {s: (q["region"] == meta["previous"]["regions"].index(s)) & (split == "evaluation")
                     for s in REGIONS[scene]}
            vals = [pack(box / f"tier{tier}_source{i}_replica{j}.npz") for j in range(4)]
            old_vals = [pack(base / f"tier{tier}_source{i}_replica{j}.npz") for j in range(4)]
            refs = [pack(src / f"tier1_source{i}_replica{j}.npz")["ref"][:, index] for j in range(4)]
            ref = np.stack(refs) * q["throughput"][None, None]
            old = np.stack([m["value"][0, np.maximum(prev["row"], 0)] for m in old_vals]) * q["throughput"][None]
            new = np.stack([m["value"][0, np.maximum(addr["row"], 0)] for m in vals]) * q["throughput"][None]
            winner["sources"][i] = {}
            for s, region in masks.items():
                yes = region & eligible
                y, pop = ref[:, :, yes], population[yes]
                measures = {key: {target: error(x[:, yes], y[:, k], pop) for k, target in enumerate(("live", "bin"))}
                            for key, x in (("AABB_8x8", old), ("AABB_4x4x4", new))}
                r = measures["AABB_4x4x4"]["bin"]
                p = measures["AABB_8x8"]["bin"]
                physical_energy = ref[:, 1].mean(0).sum(1)*population
                epsilon = ratio(physical_energy[yes].sum(), physical_energy[region].sum())
                qualified = (epsilon or 0) >= .9 and r.get("precision", False) and p.get("precision", False)
                winner["sources"][i][s] = dict(
                    measures=measures, coverage=epsilon, qualified=qualified,
                    passes=qualified and r["rms"] <= .75*p["rms"] and r["rms"] <= .25 and abs(r["bias"]) <= .15,
                    table_seconds=sum(float(v["seconds"][0]) for v in vals))
    result["surface_candidate_eligible"] = all(
        result.get("bmw", {}).get("sources", {}).get(i, {}).get("principal", {}).get("passes", False) for i in range(2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote", type=Path)
    parser.add_argument("--tier", type=int, choices=(0, 1), default=0)
    parser.add_argument("--three-d", action="store_true")
    parser.add_argument("--primary-only-extension", action="store_true",
                        help="Use completed tier-0 controls alongside tier-1 BMW27")
    args = parser.parse_args()
    tiers = {scene: 0 if args.primary_only_extension and scene != "bmw" else args.tier for scene in REGIONS}
    report = {scene: measure_scene(scene, args.remote, tier) for scene, tier in tiers.items()}
    report["tier_by_scene"] = tiers
    report["gate"] = gate(report, args.tier)
    if args.three_d:
        report["A3"] = compare_3d(report, args.remote, args.tier)
        print("A3", report["A3"]["surface_candidate_eligible"])
    print(report["gate"])
    (args.remote / f"tier{args.tier}_analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                               encoding="utf-8", newline="\n")
