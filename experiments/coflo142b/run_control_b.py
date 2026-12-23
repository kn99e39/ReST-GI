"""WL142B E3 and E4: path-traced references and the canonical control of the cushion room (worklog 142B, section 3).

    python run_control_b.py --out results/coflo142b/primary --what reference
    python run_control_b.py --out results/coflo142b/primary --what control --arms U

reference: Mitsuba's path integrator on the fixture camera (scene141.reference_bands, unchanged), at rest and at the
edit pose "both", two seeds. control: the canonical explicit-order state and its camera read (scene141.unit, unchanged)
with this batch's seeded response, the response compiled at rest used at both poses.
Units (WL141 format): <out>/units/reference_mesh_<pose>_<seed>.npz, <out>/units/state_K<arm>_<pose>_<seed>.npz.
"""
import argparse
import json
import time
from pathlib import Path

import lib142b as B
from lib142b import L, S, np

STATE_SEEDS = (141001, 141002)
REFERENCE_SEEDS = (141200, 141201)
POSES = {"rest": "rest", "edit": "both"}    # unit pose -> pose of this batch


def save(units, name, arrays, info):
    tmp = units / f"{name}.tmp.npz"
    np.savez_compressed(tmp, info=np.array(json.dumps(info)), **arrays)
    tmp.replace(units / f"{name}.npz")
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != "identity"}), flush=True)


def references(args, units):
    for pose in POSES:
        fx = None
        for seed in REFERENCE_SEEDS:
            name = f"reference_mesh_{pose}_{seed}"
            if (units / f"{name}.npz").exists():
                continue
            fx = fx or B.fixture("C", POSES[pose], args.resolution)      # the scene does not depend on the arm
            t0 = time.time()
            ref = S.reference_bands(fx, args.depth, args.reference_spp, seed)
            arrays = dict(reference=ref.astype(np.float32))
            for obj, mask in S.object_masks(fx, spp=16, seed=99).items():
                arrays[f"mask_{obj}"] = mask.astype(np.float32)
            save(units, name, arrays, dict(kind="mesh", pose=pose, seed=seed, spp=args.reference_spp, depth=args.depth, seconds=time.time() - t0))
        L.release()


def control(args, units):
    for arm in args.arms.split(","):
        todo = [(pose, seed) for pose in POSES for seed in STATE_SEEDS if not (units / f"state_K{arm}_{pose}_{seed}.npz").exists()]
        if not todo:
            continue
        t0 = time.time()
        fx0 = B.fixture(arm, "rest", args.resolution)
        build_s = time.time() - t0
        for pose, seed in todo:
            fx = fx0
            info = {}
            if pose != "rest":
                fx = B.fixture(arm, POSES[pose], args.resolution)
                info.update(pose_update_s=fx.pose_update_s, operator_difference=L.operator_difference(fx0, fx))
                fx.ops, fx.spatial = fx0.ops, fx0.spatial
            car = fx.carrier
            t1 = time.time()
            bands, orders, seconds = S.unit(fx, depth=args.depth, launches=args.launches, packets=1 << args.packets, seed=seed,
                                            spp=args.spp, camera_seed=L.CAMERA_SEED, readouts=("L",) + B.READOUTS, passes=args.passes)
            info.update(arm="K" + arm, pose=pose, seed=seed, patches=int(car.NP), identity=car.identity, build_s=build_s, operators_s=0.0,
                        per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)},
                        launches=args.launches, packets=1 << args.packets, depth=args.depth, spp=args.spp, passes=args.passes,
                        orders={str(k): v for k, v in orders.items()}, operator_seed=L.OPERATOR_SEED, unit_s=time.time() - t1, **seconds)
            save(units, f"state_K{arm}_{pose}_{seed}", {k: v.astype(np.float32) for k, v in bands.items()}, info)
            del bands
            L.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", required=True, choices=("reference", "control"))
    ap.add_argument("--arms", default=",".join(B.ARMS))
    ap.add_argument("--launches", type=int, default=32)
    ap.add_argument("--packets", type=int, default=22, help="log2 of the packets per launch")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--reference-spp", type=int, default=4096)
    ap.add_argument("--resolution", type=int, default=256)
    args = ap.parse_args()
    units = Path(args.out) / "units"
    units.mkdir(parents=True, exist_ok=True)
    (references if args.what == "reference" else control)(args, units)


if __name__ == "__main__":
    main()
