"""WL123B analysis on WL123A's split-seed, launch-block-debiased R1 estimand."""
import json
import multiprocessing as mp
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ecro_oi123a"))
import analyzeC123a as AC

AD, A3, CB = AC.AD, AC.A3, AC.CB
ARMS = ("B", "S", "A", "SA", "R", "SAR")
C2_OF = dict(zip(ARMS, ("B", "S", "A", "SA", "B", "SA")))
LOSS = ("S_ZC:floor_caustic", "L_VTLL:through_focal")
RULES = {
    "adequacy": AC.AA.RULES["adequate"],
    "practical_admission": (
        "At least one loss ROI with error reduction >=0.025 and >=10% of B, with positive paired 95% lower bound, "
        "improved unit-mass spatial L1 on that ROI, and outside-ROI spill absolute flux error no more than "
        "B + 0.05 times the exact ROI flux. No other loss ROI with >0.01 HIGH deterioration beyond paired uncertainty. "
        "No tested camera control changes from adequate to inadequate, no exhausted arm above 1e-3, and exact probe "
        "and focused contracts hold. Rank by mean HIGH error across both loss ROIs; ties prefer fewer interpolated axes."
    ),
    "tol": 0.05,
    "familywise_reference_contract": AC.AD.CONTRACT,
    "exhaustion_limit": AC.EXH_MAX,
    "structure": (
        "Luminance of the mean split-seed HIGH. Within the fixed loss ROI: unit-mass L1, flux ratio, 99th percentile ratio. "
        "Outside: signed flux error on the rest of visible floor (sphere) or floor reached through the lens (lens), "
        "normalised by exact loss-ROI flux; the average of workload-level metrics. No image-dependent masks."
    ),
}


def load_job(spec):
    root, wl, view = spec
    files = [root / f"recon_{wl}_{view}_s{k}.npz" for k in (0, 1)]
    if not all(f.exists() for f in files):
        return None
    groups = []
    for f in files:
        with np.load(f) as z:
            cfg = json.loads(str(z["cfg"]))
            th = z["through"]
            rois = CB.rois(z["cls"], z["P"], cfg, th if np.isfinite(th).any() else None)
            rois["all"] = np.ones(z["cls"].shape, bool)
            if "receiver" in rois and "floor_caustic" in rois:
                rois["receiver_minus_caustic"] = rois["receiver"] & ~rois["floor_caustic"]
            if "floor_caustic" in rois:
                rois["outside_floor_caustic"] = rois["floor_near"] | rois["floor_far"]
            if "through_focal" in rois:
                rois["outside_through_focal"] = np.isfinite(th).all(-1) & ~rois["through_focal"]
            names = [str(n) for n in z["probe_names"]]
            keep, launch_keep = list(z["dec_keep"]), list(z["launch_blk_buckets"])
            cam, launch, image, block = z["dec"], z["launch_blk"], z["probe_img"], z["probe_blk"]
            nlaunch = launch.shape[0]
            groups.append({
                "rois": rois, "names": names, "camera": {b: cam[..., keep.index(b), :].astype(np.float64) for b in keep},
                "camera_blocks": {b: launch[:, :, launch_keep.index(b), :].astype(np.float64).sum(-1) / float(z["spp"]) for b in launch_keep},
                "image": dict(zip(names, image.astype(np.float64).sum(3))),
                "block": dict(zip(names, AD.pad_launch(block, nlaunch).astype(np.float64).sum((-2, -1)))),
                "entries": dict(zip(names, zip(z["probe_entries"].tolist(), z["probe_entry_exhausted"].tolist()))),
                "exhaust": dict(zip(names, z["probe_exhausted"].tolist())), "times": dict(zip(names, z["probe_s"].tolist())),
                "n_slots": int(z["n_slots1"]), "n_room": int(z["n_room_patches"]),
                "seconds": float(z["s"]), "reused": bool(z["reused_wl123a_anchors"]),
            })
    rois = groups[0]["rois"]
    reference = [{**r, "img": None} for r in ()]  # assembled for the unchanged reference-contract function below
    reference = {"rois": rois, "names": groups[0]["names"], "img": [g["image"] for g in groups], "blk": [g["block"] for g in groups],
                 "cam": [g["camera"] for g in groups], "camblk": [g["camera_blocks"] for g in groups]}
    components = ("c1", "c2", "high", "complete")
    entries = {n: [sum(g["entries"].get(n, (0, 0))[i] for g in groups) for i in (0, 1)] for n in groups[0]["names"]}
    results = {"rois": {}, "entries": entries, "exhaust": {n: max(g["exhaust"][n] for g in groups) for n in groups[0]["names"]},
               "wall_seconds": [g["seconds"] for g in groups], "times": [g["times"] for g in groups],
               "output_floats": (groups[0]["n_slots"] + groups[0]["n_room"]) * 3, "reused": [g["reused"] for g in groups]}

    def combo(g, arm, component, space):
        values = g[space]
        c1 = values[f"c1_{arm}"]
        c2 = values.get(f"c2_{C2_OF.get(arm, arm)}")
        if component == "c1":
            return c1
        if component == "c2":
            return c2
        return c1 if c2 is None else c1 + c2

    def lumi(img):
        return np.maximum(0, img @ [0.2126, 0.7152, 0.0722])

    for roi, mask in rois.items():
        if mask.sum() < 64 or roi.startswith("outside_"):
            continue
        row = {"contract": None, "parts": {}, "shape": {}}
        ref_high = [combo(g, "ref", "high", "image") for g in groups]
        ref = lumi(sum(ref_high) / len(ref_high))
        spill = rois.get("outside_" + roi)
        for part in components:
            dst = row["parts"][part] = {}
            for arm in ARMS:
                xx = [combo(g, arm, part, "image") for g in groups]
                rr = [combo(g, "ref", part, "image") for g in groups]
                xb = [combo(g, arm, part, "block") for g in groups]
                rb = [combo(g, "ref", part, "block") for g in groups]
                if any(x is None for x in xx):
                    continue
                if part == "complete":
                    xx = [g["camera"][AC.B_TOTAL] + a - r for g, a, r in zip(groups, xx, rr)]
                    rr = [g["camera"][AC.B_TOTAL] for g in groups]
                    xb = [g["camera_blocks"][AC.B_TOTAL] + a - r for g, a, r in zip(groups, xb, rb)]
                    rb = [g["camera_blocks"][AC.B_TOTAL] for g in groups]
                dst[arm] = (AD.lpart(mask, xb, rb), AD.ipart(mask, xx, rr))
                if part == "high" and spill is not None:
                    img = lumi(sum(xx) / len(xx))
                    norm = max(ref[mask].sum(), 1e-30)
                    row["shape"][arm] = {
                        "unit_mass_l1": float(np.abs(img[mask] / max(img[mask].sum(), 1e-30) - ref[mask] / norm).sum()),
                        "flux_ratio": float(img[mask].sum() / norm),
                        "p99_ratio": float(np.percentile(img[mask], 99) / max(np.percentile(ref[mask], 99), 1e-30)),
                        "spill_error": float((img[spill] - ref[spill]).sum() / norm),
                    }
        if (wl[0], view, roi) in AC.GATED:
            row["contract"] = AC.contract([reference], roi)
            # Retain parts to pool the reference contract across the same workloads.
            xb = [combo(g, "ref", "high", "block") for g in groups]
            rb = [g["camera_blocks"][AC.B_C1] + g["camera_blocks"][AC.B_C2] for g in groups]
            xi = ref_high
            ri = [g["camera"][AC.B_C1] + g["camera"][AC.B_C2] for g in groups]
            row["reference_parts"] = (AD.lpart(mask, xb, rb), AD.ipart(mask, xi, ri))
        results["rois"][roi] = row
    return results


def pool(rows, component, arm):
    pairs = [r["parts"][component][arm] for r in rows if arm in r["parts"][component]]
    return ([p[0] for p in pairs], [p[1] for p in pairs])


def summarize(root, plan, workers):
    jobs = [(root, wl, view) for wl, views in plan["workloads"].items() for view in views]
    with mp.get_context("spawn").Pool(workers) as pool_workers:
        data = dict(zip([(wl, view) for _, wl, view in jobs], pool_workers.imap(load_job, jobs, chunksize=1)))
    missing = [f"{wl}_{v}" for (wl, v), item in data.items() if item is None]
    groups = {}
    for (wl, view), item in data.items():
        if item:
            groups.setdefault((wl[0], view), []).append(item)
    rois, contract = {}, {}
    gates = AC.GATED + AC.CONTROL
    required = [f"{f}_{v}:{r}" for f, v, r in gates]
    for (fam, view), items in groups.items():
        for roi in sorted(set().union(*(item["rois"] for item in items))):
            k = f"{fam}_{view}:{roi}"
            rows = [i["rois"][roi] for i in items if roi in i["rois"]]
            metrics = {"count": len(rows), "shape": {}, "gain": {}}
            for part in ("c1", "c2", "high", "complete"):
                dst = metrics[part] = {}
                for arm in ARMS:
                    l, i = pool(rows, part, arm)
                    if l:
                        dst[arm] = A3.row(AD.judge(AD.metric(l, i)))
                        if part == "high" and arm != "B":
                            l0, i0 = pool(rows, part, "B")
                            d = AD.metric_diff(l0, i0, l, i)
                            metrics["gain"][arm] = {x: d[x] for x in ("delta", "se", "ci95")}
            for arm in ARMS:
                shape = [r["shape"][arm] for r in rows if arm in r["shape"]]
                if shape:
                    metrics["shape"][arm] = {x: statistics.mean(s[x] for s in shape) for x in shape[0]}
            rois[k] = metrics
            if (fam, view, roi) in AC.GATED:
                l, i = zip(*(r["reference_parts"] for r in rows))
                score = AD.metric(list(l), list(i))
                bound = max(AD.Z_FW * score["signed_sq_se"], AD.SSQ_FLOOR)
                energy_limit = AD.CONTRACT["energy_abs"] + AD.Z_FW * score["energy_se"]
                contract[k] = {"signed_sq": score["signed_sq"], "bound": bound, "energy_ratio": score["energy_ratio"],
                               "ok": abs(score["signed_sq"]) <= bound and abs(score["energy_ratio"] - 1) <= energy_limit}

    tests = json.loads((root / "tests.json").read_text(encoding="utf-8"))
    records = [item for item in data.values() if item]
    exhaust = {}
    for name in set().union(*(item["entries"] for item in records)):
        counts = [sum(item["entries"].get(name, [0, 0])[i] for item in records) for i in range(2)]
        exhaust[name] = max(counts[1] / max(1, counts[0]), max(item["exhaust"].get(name, 0.0) for item in records))
    bad = {}
    admit = []
    valid = (tests["all_pass"] and not missing and all(k in rois and len(rois[k]["high"]) == len(ARMS) for k in required)
             and all(contract.get(f"{f}_{v}:{r}", {}).get("ok", False) for f, v, r in AC.GATED))
    if valid:
        for arm in ARMS[1:]:
            meaningful = []
            regress = []
            for key in LOSS:
                row = rois[key]
                d = row["gain"][arm]
                e = row["high"]["B"]["eps"]
                ref, other = row["shape"]["B"], row["shape"][arm]
                lo, hi = d["ci95"]
                if d["delta"] >= max(0.025, 0.1 * e) and lo > 0 and other["unit_mass_l1"] < ref["unit_mass_l1"] and abs(other["spill_error"]) <= abs(ref["spill_error"]) + 0.05:
                    meaningful.append(key)
                if hi < -0.01:
                    regress.append(key)
            regress.extend(k for k in required if rois[k]["high"]["B"]["verdict"] == "ADEQUATE" and
                           rois[k]["high"][arm]["verdict"] == "INADEQUATE")
            high_exhaustion = max(exhaust.get(f"c1_{arm}", 0), exhaust.get(f"c2_{C2_OF[arm]}", 0)) > AC.EXH_MAX
            bad[arm] = {"meaningful": meaningful, "regress": regress, "exhaustion": high_exhaustion}
            if meaningful and not regress and not high_exhaustion:
                admit.append(arm)
    selected = min(admit, key=lambda a: (sum(rois[k]["high"][a]["eps"] for k in LOSS), len(a), a)) if admit else None
    return A3.fin({"outcome": "A_NOT_EVALUABLE" if not valid else "A_ADMIT_B" if selected else "A_STOP",
                   "selected": selected, "rules": RULES, "rois": rois, "missing": missing, "tests": tests,
                   "contract": contract, "exhaustion": exhaust, "admission": bad,
                   "state_floats": sorted(set(i["output_floats"] for i in records)), "timing": [i["wall_seconds"] for i in records],
                   "probe_s": {name: statistics.median([ts[name] for i in records for ts in i["times"] if name in ts])
                               for name in exhaust}, "reused_pairs": sum(all(i["reused"]) for i in records)})


if __name__ == "__main__":
    root, plan = map(Path, sys.argv[1:3])
    result = summarize(root, json.loads(plan.read_text(encoding="utf-8")), int(sys.argv[3]))
    out = root / "stageA.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(result["outcome"], result["selected"], flush=True)
