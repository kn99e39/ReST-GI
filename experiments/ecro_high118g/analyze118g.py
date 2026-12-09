"""Contribution-weighted, cross-replica inference for WL118G."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from diagnose118g import RULE, pack
from geometry118g import REGIONS

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT / "results/ecro_high118f/raw69"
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


def auth(scene, identity):
    reference = PREV / scene
    check = json.loads((ROOT / "evaluation/118F/resource_and_provenance.json").read_text())["raw_sha256"]
    pinned = {"queries.npz": identity["query_sha256"], **identity["reference_hashes"]}
    for name, h in pinned.items():
        assert h == check[f"{scene}/{name}"] == digest(reference / name), (scene, name)
    return reference


def measure_scene(scene, remote, tier):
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
    for light in range(2):
        logs = [pack(folder / f"tier{tier}_source{light}_replica{i}.npz") for i in range(4)]
        ref = np.stack([pack(src / f"tier1_source{light}_replica{i}.npz")["ref"][:, select] for i in range(4)])
        tp = q["throughput"][None, None]
        ref *= tp
        ref_live, ref_bin = ref[:, 0], ref[:, 1]
        predictions = np.stack([f["value"][:, lookup] for f in logs]) * tp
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
                keep_pair = use[pair_id]
                collided = pair_id[keep_pair]
                contrasts = endpoints[:, :, keep_pair] * q["throughput"][collided][None, None, :, :]
                carr = np.concatenate((contrasts[:, 0], contrasts[:, 1]), axis=1)
                pair_w = w[collided]
                pair_norm = cross(carr, np.tile(pair_w, 2)) * .5
                contrast = component(contrasts[:, 0], contrasts[:, 1], pair_norm, pair_w)
                contrast["endpoint_noise"] = [
                    ratio(np.sqrt(np.sum(a.var(0, ddof=1)*pair_w[:, None])/len(a)), np.sqrt(max(pair_norm, 0)))
                    for a in (contrasts[:, 0], contrasts[:, 1])]
                err_squared = measure["D"].get("error_squared", 0)
                errors_on_collision = cross(predictions[:, 0, collided]-ref_bin[:, collided], pair_w)
                collision = dict(n=len(collided), query_count_fraction=ratio(len(collided), use.sum()),
                    energy_share=ratio(physical_energy[collided].sum(), selected.sum()),
                    squared_residual_share=ratio(errors_on_collision, err_squared),
                    contrast=contrast, disconnected=int(geom["disconnected"][collided].sum()),
                    multi_component_states=int((geom["component_count"][use] > 1).sum()),
                    omitted_axis_mean_m=float(geom["depth"][collided].mean()) if len(collided) else None,
                    normal_chord_degrees=float(geom["normal_angle"][collided].mean()) if len(collided) else None,
                    changed_first_suffix_shape=float(pair_stats[2, keep_pair].mean()) if len(collided) else None,
                    both_next_hits=float(pair_stats[3, keep_pair].mean()) if len(collided) else None)
                light_report["cases"][f"{s}/{name}"] = dict(
                    population_states=int(region.sum()), support_states=int(use.sum()), coverage=energy_coverage,
                    bin=measure, live=live, bin_vs_live=error(y, ref_live[:, use], population),
                    matched_components=match, projected_support=support, collision=collision)
    return result


def gate(report, tier):
    primary = [v["cases"]["evaluation/principal"] for v in report["bmw"]["sources"].values()]
    precise = [all(s["precision"] for s in c["bin"].values()) for c in primary]
    supported = [c["coverage"] >= .9 for c in primary]
    projection = []
    collision = []
    for c, p, s in zip(primary, precise, supported):
        a, b = c["bin"]["D"], c["bin"]["R"]
        component = c["matched_components"]
        projection.append(p and s and a["rms"] <= .75*b["rms"] and
                          max(v["rms"] for v in component.values()) >= .10)
        t = c["collision"]
        v = t["contrast"]
        collision.append(p and s and t["energy_share"] >= .10 and
                         (t["squared_residual_share"] or 0) >= .20 and (v["rms"] or 0) >= .25 and
                         all(x is not None and x <= .15 for x in v["endpoint_noise"]))
    return dict(precise=precise, supported=supported, projection_material=all(projection),
                projection_candidate_eligible=all(projection) and all(
                    c["bin"]["D"]["rms"] <= .25 and abs(c["bin"]["D"]["bias"]) <= .15 for c in primary),
                address_material=all(collision), needs_precision_extension=tier == 0 and not all(precise))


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
            masks = {s: eligible & (q["region"] == meta["previous"]["regions"].index(s)) & (split == "evaluation")
                     for s in REGIONS[scene]}
            vals = [pack(box / f"tier{tier}_source{i}_replica{j}.npz") for j in range(4)]
            old_vals = [pack(base / f"tier{tier}_source{i}_replica{j}.npz") for j in range(4)]
            refs = [pack(src / f"tier1_source{i}_replica{j}.npz")["ref"][:, index] for j in range(4)]
            ref = np.stack(refs) * q["throughput"][None, None]
            old = np.stack([m["value"][0, np.maximum(prev["row"], 0)] for m in old_vals]) * q["throughput"][None]
            new = np.stack([m["value"][0, np.maximum(addr["row"], 0)] for m in vals]) * q["throughput"][None]
            winner["sources"][i] = {}
            for s, yes in masks.items():
                y, pop = ref[:, :, yes], population[yes]
                measures = {key: {target: error(x[:, yes], y[:, k], pop) for k, target in enumerate(("live", "bin"))}
                            for key, x in (("AABB_8x8", old), ("AABB_4x4x4", new))}
                r = measures["AABB_4x4x4"]["bin"]
                p = measures["AABB_8x8"]["bin"]
                epsilon = ratio((ref[:, 1, yes].mean(0).sum(1)*pop).sum(),
                                (ref[:, 1, (split == "evaluation") & (q["region"] == meta["previous"]["regions"].index(s))]
                                 .mean(0).sum(1)*population[(split == "evaluation") & (q["region"] == meta["previous"]["regions"].index(s))]).sum())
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
    args = parser.parse_args()
    report = {scene: measure_scene(scene, args.remote, args.tier) for scene in REGIONS}
    report["gate"] = gate(report, args.tier)
    if args.three_d:
        report["A3"] = compare_3d(report, args.remote, args.tier)
        print("A3", report["A3"]["surface_candidate_eligible"])
    print(report["gate"])
    (args.remote / f"tier{args.tier}_analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                               encoding="utf-8", newline="\n")
