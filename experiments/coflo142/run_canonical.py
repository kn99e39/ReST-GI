"""WL142 E0b: the canonical control with this batch's compiled response (protocol: worklog 142, section 4).

    python run_canonical.py --out results/coflo142/primary [--only C_rest,...]

The stored canonical units of WL141 were built with a response compiled from unseeded draws, so they carry a response
instance that is not the one of the record states. These units are the canonical explicit-order states (the unchanged
state build and camera read of WL141, scene141.unit) on this batch's fixture: the same seeded response as the record
states, the response compiled at rest used at both poses. Units: <out>/units/state_K<arm>_<pose>_<seed>.npz (WL141 format).
"""
import argparse
import json
import time
from pathlib import Path

import lib142 as L
from lib142 import S, np

SEEDS = (141001, 141002)                    # the state seeds of WL141
POSES = {"rest": "rest", "edit": "both"}    # unit pose -> pose of this batch
READOUTS = {"P": ("L", "A"), "C": ("L", "A", "R")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--launches", type=int, default=32)
    ap.add_argument("--packets", type=int, default=22, help="log2 of the packets per launch")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=256)
    args = ap.parse_args()
    units = Path(args.out) / "units"
    units.mkdir(parents=True, exist_ok=True)
    for arm in L.ARMS:
        todo = [(pose, seed) for pose in POSES for seed in SEEDS
                if (not args.only or f"{arm}_{pose}" in args.only.split(",")) and not (units / f"state_K{arm}_{pose}_{seed}.npz").exists()]
        if not todo:
            continue
        t0 = time.time()
        fx0 = L.fixture(arm, "rest", args.resolution)
        build_s = time.time() - t0
        for pose, seed in todo:
            fx = fx0
            if pose != "rest":
                fx = L.fixture(arm, POSES[pose], args.resolution)
                difference = L.operator_difference(fx0, fx)
                fx.ops, fx.spatial = fx0.ops, fx0.spatial          # the intrinsic response compiled at rest is used at every pose
            car = fx.carrier
            t1 = time.time()
            bands, orders, seconds = S.unit(fx, depth=args.depth, launches=args.launches, packets=1 << args.packets, seed=seed,
                                            spp=args.spp, camera_seed=L.CAMERA_SEED, readouts=READOUTS[arm], passes=args.passes)
            info = dict(arm="K" + arm, pose=pose, seed=seed, patches=int(car.NP), identity=car.identity, build_s=build_s, operators_s=0.0,
                        per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)},
                        launches=args.launches, packets=1 << args.packets, depth=args.depth, spp=args.spp, passes=args.passes,
                        orders={str(k): v for k, v in orders.items()}, operator_seed=L.OPERATOR_SEED, unit_s=time.time() - t1, **seconds)
            if pose != "rest":
                info.update(pose_update_s=fx.pose_update_s, operator_difference=difference)
            name = f"state_K{arm}_{pose}_{seed}"
            tmp = units / f"{name}.tmp.npz"
            np.savez_compressed(tmp, info=np.array(json.dumps(info)), **{k: v.astype(np.float32) for k, v in bands.items()})
            tmp.replace(units / f"{name}.npz")
            print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != "identity"}), flush=True)
            del bands
            L.release()


if __name__ == "__main__":
    main()
