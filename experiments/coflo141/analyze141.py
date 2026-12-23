"""WL141: criteria of the frozen protocol (section 5 of the worklog) evaluated from the raw outputs. Writes summary.json.

    python analyze141.py --raw results/coflo141/primary --out results/coflo141/primary

Every threshold below is the one of the protocol; nothing here is fitted to the results.
"""
import argparse, json
from pathlib import Path
import numpy as np

BLOCK = 4
REGIONS = ("sphere", "cube", "rest")


def blocks(image, width, height, k=BLOCK):
    """[pixels, c] (row-major) -> [height / k, width / k, c] box average."""
    a = np.asarray(image, np.float64).reshape(height, width, -1)
    return a.reshape(height // k, k, width // k, k, a.shape[-1]).mean((1, 3))


def region_masks(masks, width, height, names):
    """Blocks whose every camera sample hits one object first; `rest`: blocks no sample of which hits an object;
    `silhouette`: the others (reported, no criterion)."""
    m = {n: blocks(masks[n][:, None], width, height)[..., 0] for n in names}
    out = {n: m[n] >= 0.999 for n in names}
    out["rest"] = np.all([m[n] <= 0 for n in names], 0)
    out["silhouette"] = ~np.any([out[k] for k in out], 0)
    return out


def rmse(a, b, ref, mask):
    """RMS difference of a and b over the blocks of a region and the three channels / mean reference there."""
    return float(np.sqrt(((a - b)[mask] ** 2).mean()) / ref[mask].mean())


def load_units(folder, prefix):
    out = {}
    for path in sorted(Path(folder).glob(f"{prefix}_*.npz")):
        d = np.load(path)
        out[path.stem[len(prefix) + 1:]] = (d, json.loads(str(d["info"])))
    return out


def transport(folder, arms, objects, reference_kind, primary, baseline, poses=("rest", "edit")):
    """Per pose: region metrics of every arm and readout against the mean of the reference seeds.
    primary = (arm, readout) of the candidate; baseline = (arm, readout) it is compared with."""
    states, refs = load_units(folder, "state"), load_units(folder, "reference")
    out = {}
    for pose in poses:
        row = dict(arms={}, reference={})
        for arm in arms:
            kind = reference_kind(arm)
            rs = [d for key, (d, info) in refs.items() if key.startswith(f"{kind}_{pose}_")]
            ss = [(d, info) for key, (d, info) in states.items() if key.startswith(f"{arm}_{pose}_")]
            if len(rs) < 2 or len(ss) < 2:
                continue
            n = rs[0]["reference"].shape[1]
            width = height = int(round(np.sqrt(n)))
            band = [blocks(r["reference"][3], width, height) for r in rs]
            ref = 0.5 * (band[0] + band[1])
            regions = region_masks({o: rs[0][f"mask_{o}"] for o in objects}, width, height, objects)
            names = [k for k in regions if regions[k].any()]
            row["reference"][kind] = {k: dict(blocks=int(regions[k].sum()), mean=float(ref[regions[k]].mean()),
                                              seed_rmse=rmse(band[0], band[1], ref, regions[k])) for k in names}
            entry = dict(patches=ss[0][1]["patches"], per_surface=ss[0][1]["per_surface"], readouts={},
                         orders={k: float(np.mean([info["orders"][k] for _, info in ss])) for k in ss[0][1]["orders"]},
                         seconds={k: float(np.mean([info[k] for _, info in ss])) for k in ("build_s", "operators_s", "state", "read")},
                         edit=[info.get("edit") for _, info in ss], pose_update_s=[info.get("pose_update_s") for _, info in ss],
                         identity=[info["identity"] for _, info in ss], state_bytes=ss[0][1]["state_bytes"])
            for key in ss[0][0].files:
                if not key.startswith("H_"):
                    continue
                h = [blocks(d[key], width, height) for d, _ in ss]
                entry["readouts"][key[2:]] = {k: dict(rmse=float(np.mean([rmse(x, ref, ref, regions[k]) for x in h])),
                                                       bias=float(np.mean([x[regions[k]].mean() for x in h]) / ref[regions[k]].mean() - 1),
                                                       state_seed_rmse=rmse(h[0], h[1], ref, regions[k])) for k in names}
            # the physically traced bands against their reference bands (the camera side is the same code in every arm)
            for i, name in ((1, "L1"), (2, "L2")):
                rb = 0.5 * (blocks(rs[0]["reference"][i], width, height) + blocks(rs[1]["reference"][i], width, height))
                entry.setdefault("camera_bands", {})[name] = {k: rmse(blocks(ss[0][0][name], width, height), rb, rb, regions[k]) for k in names}
            row["arms"][arm] = entry
        out[pose] = row
    crit = {}
    for pose in poses:
        arms_ = out[pose]["arms"]
        if primary[0] not in arms_ or baseline[0] not in arms_:
            continue
        cand, base = arms_[primary[0]]["readouts"][primary[1]], arms_[baseline[0]]["readouts"][baseline[1]]
        rows = {}
        for k in REGIONS if "sphere" in objects else [o for o in objects] + ["rest"]:
            if k not in cand or k not in base:
                continue
            bound = 1.10 * base[k]["rmse"] + cand[k]["state_seed_rmse"]
            rows[k] = dict(candidate=cand[k]["rmse"], baseline=base[k]["rmse"], floor=cand[k]["state_seed_rmse"], bound=bound,
                           holds=bool(cand[k]["rmse"] <= bound))
        flux = {k: arms_[primary[0]]["orders"][k] / arms_[baseline[0]]["orders"][k] - 1 for k in arms_[primary[0]]["orders"]}
        crit[pose] = dict(regions=rows, fidelity=all(r["holds"] for r in rows.values()), flux=flux,
                          flux_holds=bool(max(abs(v) for v in flux.values()) <= 0.01))
    return out, crit


def fixtures(path):
    d = json.loads(Path(path).read_text())
    rows = {}
    for name, r in d.items():
        c = r["C"]
        outside = name.startswith("F6c")                 # declared outside the mechanism: reported
        c5, c6 = c["C5"], c["C5"]["rebuild"]
        row = dict(
            C1=bool(r["C1"]["identity_and_charts_equal"]),
            C2=bool(c["C2"]["with triangle"]["equal"] == 1.0 and c["C2"]["with triangle"]["dq_max"] <= 1e-7),
            C2_by_point=bool(c["C2"]["by point"]["equal"] == 1.0 and (c["C2"]["by point"]["dq_max"] or 0) <= 1e-7),
            C3=bool(c["C3"] <= 1e-9),
            C4=bool(c["C4"]["mass_sum_error"] <= 1e-12 and abs(c["C4"]["chi2_per_dof"] - 1) <= c["C4"]["chi2_bound"]
                    and c["C4"]["constant_error"] <= 1e-9),
            C5=bool(c5["worst"]["equal"] == 1.0 and c5["worst"]["dq"] <= 1e-7 and c5["worst"]["field"] <= 1e-9 and c5["worst"]["identity"]
                    and c5["worst"]["tables"] and c5["worst"]["same_chart_objects"] and c5["pose_hash_returns"]),
            C6=bool(c6["identity_equal"] and c6.get("equal", 0.0) == 1.0 and (c6.get("dq_max") or 0.0) <= 1e-7),
            C7=bool(sum(c["C7"]["groups_spanning"].values()) == 0 and c["C7"]["address_own_surface"] == 1.0
                    and c["C7"]["address_own_side"] == 1.0))
        if "C8_linear" in c and name.startswith("F1e"):
            row["C8"] = bool(c["C8_linear"]["reconstructed"] <= 1e-9)
        rows[name] = dict(criteria=row, outside_mechanism=outside)
    keys = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")
    verdict = {k: all(r["criteria"].get(k, True) for r in rows.values() if not r["outside_mechanism"]) for k in keys}
    return rows, verdict


def sphere(path):
    d = json.loads(Path(path).read_text())
    out = {}
    for field in ("A", "B"):
        p0 = d["P0"]["fields"][field]["A"]
        row = {}
        for budget in ("54", "96"):
            c, m = d[f"C-{budget}"]["fields"][field]["R"], d[f"M0-{budget}"]["fields"][field]["L"]
            row[budget] = dict(K1=bool(c["pole_rms"] <= 0.25 * p0["pole_rms"]), K2=bool(c["worst_cap_rms"] <= p0["worst_cap_rms"]),
                               K4=bool(c["edge_rms"] <= 0.005 and c["edge_p99"] <= 0.02), K5=bool(c["edge_rms"] <= 0.5 * m["edge_rms"]),
                               values=dict(pole=(c["pole_rms"], p0["pole_rms"]), worst_cap=(c["worst_cap_rms"], p0["worst_cap_rms"]),
                                           edge=(c["edge_rms"], c["edge_p99"], m["edge_rms"]), rms=(c["rms"], p0["rms"])))
        row["54"]["K3"] = bool(d["C-54"]["fields"][field]["R"]["rms"] <= p0["rms"])
        out[field] = row
    verdict = {k: all(out[f][b].get(k, True) for f in out for b in ("54", "96")) for k in ("K1", "K2", "K3", "K4", "K5")}
    return out, verdict


def lr3(folder):
    folder = Path(folder)
    scene = json.loads((folder / "lr3_scene.json").read_text())
    objects = json.loads((folder / "lr3_objects.json").read_text())
    out = dict(R1=bool(scene["arms"]["C"]["camera_hits"]["with triangle"]["maps_back"] >= 0.999),
               R5=bool(scene["R5_ratio"] <= 1.05), R2={}, R3={})
    for sid, r in objects.items():
        c5 = r["C"]["C5"]
        out["R2"][sid] = bool(c5["worst"]["equal"] == 1.0 and c5["worst"]["dq"] <= 1e-6 and c5["worst"]["identity"])
        out["R3"][sid] = bool(r["C"]["C8"]["R"]["edge_rms"] <= 0.5 * r["M0"]["C8"]["L"]["edge_rms"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw)
    s = {}
    s["E1"], s["E1_verdict"] = fixtures(raw / "fixtures" / "fixtures.json")
    s["E2"], s["E2_verdict"] = sphere(raw / "repr" / "repr.json")
    s["E3"], s["E3_criteria"] = transport(raw / "transport", ("P0", "M0", "C", "C54"), ("sphere", "cube"),
                                          lambda arm: "primitive" if arm == "P0" else "mesh", ("C", "R"), ("P0", "A"))
    s["E4"] = lr3(raw / "lr3")
    s["E4_transport"], s["E4_criteria"] = transport(raw / "lr3" / "transport", ("M0", "C"), ("cushion", "cube"), lambda arm: "mesh",
                                                    ("C", "R"), ("M0", "L"), poses=("rest",))
    s["E6"] = json.loads((raw / "regression" / "regression.json").read_text())
    e3, e4 = s["E3_criteria"], s["E4_criteria"]
    edit_ok = all(e and e["identity_unchanged"] and e["patches_unchanged"] and e["tables_unchanged"]
                  for e in s["E3"]["edit"]["arms"]["C"]["edit"])
    c = dict(s["E1_verdict"], **s["E2_verdict"])
    c.update(T1=e3["rest"]["fidelity"], T2=bool(e3["edit"]["fidelity"] and edit_ok), T2_identity=bool(edit_ok),
             T3=bool(e3["rest"]["flux_holds"] and e3["edit"]["flux_holds"]),
             R1=s["E4"]["R1"], R2=all(s["E4"]["R2"].values()), R3=all(s["E4"]["R3"].values()), R4=e4["rest"]["fidelity"], R5=s["E4"]["R5"],
             E6=bool(s["E6"]["primitive_path_pass"] and s["E6"]["pytest"]["returncode"] == 0))
    s["criteria"] = c
    mapping = dict(V1=("C1", "C5", "C6", "T2_identity", "R2"), V2=("C2", "C7", "R1"), V3=("C3", "C4", "T3"),
                   V4=("K1", "K2", "K4", "K5", "R3"), V5=("E6", "T1", "T2", "R4"), V6=("K3", "R5"))
    s["verdict_inputs"] = {v: {k: c[k] for k in keys} for v, keys in mapping.items()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(dict(criteria=c, verdict_inputs=s["verdict_inputs"]), indent=1))


if __name__ == "__main__":
    main()
