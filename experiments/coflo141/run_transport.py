"""WL141 E3: transport fixture with an independent reference (protocol 5.4). One unit per file, existing units are kept.

    python run_transport.py --out DIR [--worker K --workers N] [--only NAME,...] [--launches 32 --packets 22 ...]

Units: state_<arm>_<pose>_<seed>.npz (camera bands of one state), reference_<kind>_<pose>_<seed>.npz (path-traced
bands and first-hit masks). `--workers N --worker K` runs the units whose index is K modulo N, so several processes
share the GPU.
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import scene141 as S
from coflo.transport.readout import node_correspondence

ARMS = {    # name -> (fixture arm, patch sizes, readouts)
    "P0": ("primitive", dict(sphere=0.27, cube=0.35), ("L", "A")),
    "M0": ("imported", dict(sphere=0.25, cube=0.35), ("L", "A")),
    "C": ("candidate", dict(sphere=0.25, cube=0.35), ("L", "A", "R")),
    "C54": ("candidate", dict(sphere=1 / 3, cube=0.35), ("A", "R")),
}
POSES = ("rest", "edit")
STATE_SEEDS = (141001, 141002)
REFERENCE_SEEDS = (141200, 141201)
CAMERA_SEED = 141100
LEVEL = 5


def units():
    out = [("reference", kind, pose, seed) for kind in ("primitive", "mesh") for pose in POSES for seed in REFERENCE_SEEDS]
    out += [("state", arm, pose, seed) for arm in ARMS for pose in POSES for seed in STATE_SEEDS]
    out += [("maps", arm, pose, 0) for arm in ARMS for pose in POSES]
    return out


def tables(car):
    car.__dict__.pop("_node_correspondence", None)
    return node_correspondence(car, 5)


def same_tables(a, b):
    ok = all(torch.equal(a[k], b[k]) for k in ("patch", "node", "group"))
    ok = ok and (not len(a["measure"]) or float((a["measure"] - b["measure"]).abs().max()) <= 1e-12 * float(a["measure"].abs().max()))
    for x, y in zip(a["open"], b["open"]):
        ok = ok and torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])
    return bool(ok)


def state_unit(arm, pose, seed, args, fixture=None):
    kind, sizes, readouts = ARMS[arm]
    t0 = time.time()
    # the candidate at the edit pose keeps the carrier constructed at rest; the other arms are constructed at the pose
    carry = "rest" if (kind == "candidate" and pose != "rest") else None
    fx = fixture(kind, pose, sizes, carry) if fixture else S.Fixture(kind, pose, sizes=sizes, level=LEVEL, resolution=args.resolution, carry=carry)
    car = fx.carrier
    info = dict(arm=arm, pose=pose, seed=seed, patches=int(car.NP), identity=car.identity, build_s=time.time() - t0,
                per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)},
                launches=args.launches, packets=1 << args.packets, depth=args.depth, spp=args.spp, passes=args.passes)
    t1 = time.time()
    fx.operators()
    info["operators_s"] = time.time() - t1
    if kind != "primitive":
        before = tables(car)
        info["members"], info["open_edges"] = int(len(before["patch"])), [int(len(o[0])) for o in before["open"]]
    if carry:
        info["pose_update_s"] = fx.move()
        info["edit"] = dict(identity_unchanged=car.identity == fx.built_identity, patches_unchanged=int(car.NP) == fx.built_patches,
                            tables_unchanged=same_tables(before, tables(car)), pose_revision=int(car.pose_revision))
    bands, orders, seconds = S.unit(fx, depth=args.depth, launches=args.launches, packets=1 << args.packets, seed=seed,
                                    spp=args.spp, camera_seed=CAMERA_SEED, readouts=readouts, passes=args.passes)
    info.update(orders={str(k): v for k, v in orders.items()}, **seconds)
    info["pose_hash"] = car.pose_hash()
    return {k: v.astype(np.float32) for k, v in bands.items()}, info


def maps_unit(arm, pose, seed, args, fixture=None):
    """Reviewer maps: the partition, the chart coordinates and the frames seen by the camera (one sample per pixel)."""
    kind, sizes, _ = ARMS[arm]
    carry = "rest" if (kind == "candidate" and pose != "rest") else None
    fx = fixture(kind, pose, sizes, carry) if fixture else S.Fixture(kind, pose, sizes=sizes, level=LEVEL, resolution=args.map_resolution, carry=carry)
    if carry:
        fx.move()
    maps = S.camera_maps(fx.adapter, fx.carrier)
    return maps, dict(arm=arm, pose=pose, patches=int(fx.carrier.NP), identity=fx.carrier.identity, resolution=list(fx.adapter.resolution))


def reference_unit(kind, pose, seed, args, fixture=None):
    fx = fixture("primitive" if kind == "primitive" else "candidate", pose, None, None) if fixture else \
        S.Fixture("primitive" if kind == "primitive" else "candidate", pose, sizes=ARMS["P0" if kind == "primitive" else "C"][1],
                  level=LEVEL, resolution=args.resolution)
    t0 = time.time()
    ref = S.reference_bands(fx, args.depth, args.reference_spp, seed)
    info = dict(kind=kind, pose=pose, seed=seed, spp=args.reference_spp, depth=args.depth, seconds=time.time() - t0)
    out = dict(reference=ref.astype(np.float32))
    for name, mask in S.object_masks(fx, spp=16, seed=99).items():
        out[f"mask_{name}"] = mask.astype(np.float32)
    return out, info


def options(ap):
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--launches", type=int, default=32)
    ap.add_argument("--packets", type=int, default=22, help="log2 of the packets per launch")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--spp", type=int, default=256, help="camera samples per pixel of one pass")
    ap.add_argument("--passes", type=int, default=4, help="camera passes (seeds CAMERA_SEED + k), averaged")
    ap.add_argument("--reference-spp", type=int, default=4096)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--map-resolution", type=int, default=768)
    return ap


def run(todo, args, runners):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, u in enumerate(todo):
        name = "_".join(str(x) for x in u)
        if i % args.workers != args.worker or (args.only and not any(name.startswith(o) for o in args.only.split(","))):
            continue
        path = out_dir / f"{name}.npz"
        if path.exists():
            continue
        t0 = time.time()
        arrays, info = runners[u[0]](*u[1:], args)
        info["unit_s"] = time.time() - t0
        tmp = out_dir / f"{name}.tmp.npz"
        np.savez_compressed(tmp, info=np.array(json.dumps(info)), **arrays)
        tmp.replace(path)
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != "identity"}), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(units(), options(argparse.ArgumentParser()).parse_args(), dict(state=state_unit, reference=reference_unit, maps=maps_unit))
