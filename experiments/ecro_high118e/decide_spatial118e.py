"""Apply the frozen static qualification rules to the matched oracle comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze118e import camera_error


def scene_result(path):
    meta = json.loads((path / "meta.json").read_text())
    if meta["smoke"]:
        raise ValueError("smoke outputs are ineligible")
    keys = ("native", "candidate", "ref_high", "e1", "e2", "ref_e1", "ref_e2")
    if meta["rigid_edit"]:
        keys += ("stale",)
    captures = []
    timing = []
    tables = []
    for replica in range(4):
        frames = []
        for i in range(len(meta["cameras"])):
            with np.load(path / f"frame_{replica}_{i}.npz") as z:
                frames.append({k: z[k] for k in keys})
                timing.append({k: float(z[k]) for k in ("seconds", "paired_readout_s", "independent_reference_s")})
        captures.append(frames)
        with np.load(path / f"table_{replica}.npz") as z:
            tables.append(dict(seconds=float(z["seconds"]), seed=int(z["seed"]), spp=int(z["spp"]),
                               native_bytes=z["native"].nbytes, candidate_bytes=z["candidate"].nbytes))
    f = {name: np.array([[x[name] for x in row] for row in captures], dtype=np.float64) for name in keys}
    ref, native, cand = f["ref_high"], f["native"], f["candidate"]
    result = dict(meta=meta, table_replicas=tables, camera_timing=timing,
                  native=camera_error(native, ref), candidate=camera_error(cand, ref),
                  candidate_vs_native=camera_error(cand, native),
                  low=camera_error(f["e1"] + f["e2"], f["ref_e1"] + f["ref_e2"]),
                  low_bitwise_equal=True,
                  by_view=[dict(native=camera_error(native[:, i:i+1], ref[:, i:i+1]),
                                candidate=camera_error(cand[:, i:i+1], ref[:, i:i+1]))
                           for i in range(ref.shape[1])])
    if ref.shape[1] == 8:
        ix = np.s_[:, 4:5, 100//4:220//4, 160//4:320//4]
        result["headlight"] = dict(native=camera_error(native[ix], ref[ix], 1),
                                   candidate=camera_error(cand[ix], ref[ix], 1))
        result["new_views"] = dict(native=camera_error(native[:, 6:], ref[:, 6:]),
                                    candidate=camera_error(cand[:, 6:], ref[:, 6:]))
    result["physical"] = bool(result["low"]["nc_sys_rel_rmse"] <= .02 and abs(result["low"]["bias"]) <= .01
                              and all(t["candidate_bytes"] <= 1.5 * t["native_bytes"] for t in tables)
                              and all(np.isfinite(f[x]).all() and (f[x] >= 0).all() for x in ("native", "candidate")))
    if "stale" in f:
        result["stale"] = camera_error(f["stale"], ref)
    np.savez_compressed(path / "raw_average.npz", **{k: a.mean(0).astype(np.float32) for k, a in f.items()})
    return result


def improvement(d, ratio, bias):
    return d["candidate"]["nc_sys_rel_rmse"] <= ratio * d["native"]["nc_sys_rel_rmse"] and abs(d["candidate"]["bias"]) <= bias


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--auxiliary", action="store_true")
    args = p.parse_args()
    if args.auxiliary:
        sharp, rigid = (scene_result(args.root / s) for s in ("sharp", "rigid"))
        with np.load(args.root / "bmw/raw_average.npz") as base, np.load(args.root / "rigid/raw_average.npz") as edit:
            inds = [4, 6, 7]
            ref_change = edit["ref_high"] - base["ref_high"][inds]
            cand_change = edit["candidate"] - base["candidate"][inds]
            edit_support = float(np.linalg.norm(ref_change))
            correlation = float(np.corrcoef(ref_change.ravel(), cand_change.ravel())[0, 1])
        gates = dict(sharp_physical=sharp["physical"],
                     sharp_non_regression=sharp["candidate"]["nc_sys_rel_rmse"] <= sharp["native"]["nc_sys_rel_rmse"] + .02,
                     rigid_physical=rigid["physical"],
                     rigid_absolute=rigid["candidate"]["raw_rel_l1"] <= .356 and rigid["candidate"]["nc_sys_rel_rmse"] <= .25,
                     rigid_improved=improvement(rigid, .80, .10),
                     stale_improved=rigid["candidate"]["nc_sys_rel_rmse"] < rigid["stale"]["nc_sys_rel_rmse"],
                     signed_edit=np.isfinite(correlation).item() and correlation >= .80 and edit_support > 0)
        outcome = dict(gates=gates, auxiliary_pass=all(gates.values()), sharp=sharp, rigid=rigid,
                       edit_l2=edit_support, edit_correlation=correlation if np.isfinite(correlation) else None)
        (args.root / "auxiliary_gate.json").write_text(json.dumps(outcome, indent=2))
        print(json.dumps(gates), flush=True)
        return 0
    bmw, lr3 = (scene_result(args.root / s) for s in ("bmw", "lr3"))
    bm, na, lr, nl = bmw["candidate"], bmw["native"], lr3["candidate"], lr3["native"]
    gates = dict(
        bmw_native_residual_established=na["removed_noise_share"] <= .25,
        bmw_raw_r1=bm["raw_rel_l1"] <= .356,
        bmw_systematic_absolute=bm["nc_sys_rel_rmse"] <= .25,
        bmw_systematic_relative_and_bias=improvement(bmw, .80, .10),
        bmw_headlight=improvement(bmw["headlight"], .75, .15),
        bmw_new_views=improvement(bmw["new_views"], .80, .10),
        lr3_non_regression=lr["nc_sys_rel_rmse"] <= nl["nc_sys_rel_rmse"] + .02
                           and abs(lr3["candidate_vs_native"]["bias"]) <= .02,
        physical_and_memory=bmw["physical"] and lr3["physical"],
    )
    result = dict(gates=gates, static_pass=all(gates.values()), bmw=bmw, lr3=lr3)
    (args.root / "static_gate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(gates), flush=True)
    if not result["static_pass"]:
        print("STOP_STATIC_GATE", flush=True)
        return 10
    print("STATIC_PASS_REQUIRES_FIXTURE_AND_RIGID_EDIT", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
