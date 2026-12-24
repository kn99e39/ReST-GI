"""WL141 E5: learned components on the candidate carrier, interface runs only (protocol 5.6). No training, no fidelity
claim. Writes learned.json.

    python run_learned.py --out DIR --generator area_generator_final.pt --kernel sss_kernel.pt
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import scene141 as S
from coflo.training import global_training as GT
from coflo.training import medium_training as MT
from coflo.transport.compose import _source
from coflo.transport.generator import PatchGeometry
from coflo.transport.medium import boundary_addresses
from coflo.transport.relations import form_factors

SIZES = dict(sphere=0.25, cube=0.35)
FRAME = ((0.0, 0.0, 1.2), 1.5)
COLUMNS = dict(position=(0, 3), normal=(3, 6), tangent=(6, 9), log_area=(9, 10), response=(10, 26), open_fraction=(26, 27))


def attempt(out, key, run):
    t0 = time.time()
    try:
        value = run()
        out[key] = dict(runs=True, seconds=time.time() - t0, **(value[1] if isinstance(value, tuple) else {}))
        return value[0] if isinstance(value, tuple) else value
    except Exception as error:                       # an incompatibility is a result of this experiment
        out[key] = dict(runs=False, error=f"{type(error).__name__}: {error}"[:500])
        return None


def geometry(fx, seed):
    car = fx.carrier
    F, open_fraction = form_factors(fx.adapter, car, 256, seed)
    response = GT.patch_response_features(car, fx.group_scale, fx.ops)
    return PatchGeometry(car, F, open_fraction, response, FRAME)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--kernel", required=True)
    args = ap.parse_args()
    out = dict(generator=str(args.generator), kernel=str(args.kernel))
    fx = S.Fixture("candidate", "rest", sizes=SIZES, level=5, resolution=64)
    car = fx.carrier
    fx.operators()
    out["patches"] = int(car.NP)
    geo = attempt(out, "relation_features", lambda: (lambda g: (g, dict(features=list(g.x.shape), form_factors=list(g.F.shape),
                  finite=bool(torch.isfinite(g.x).all() and torch.isfinite(g.F).all()), row_sum_max=float(g.F.sum(1).max()))))(geometry(fx, 5)))
    model = attempt(out, "generator_load", lambda: (lambda m: (m[0], dict(meta={k: str(v) for k, v in m[1].items()},
                    parameters=int(sum(p.numel() for p in m[0].parameters())),
                    shapes_depending_on_patch_count=[n for n, p in m[0].state_dict().items() if car.NP in tuple(p.shape)])))(GT.load(args.generator)))
    source = attempt(out, "source_state", lambda: _source(fx.adapter, car, 1 << 20, 4, 9))
    if geo is not None and model is not None and source is not None:
        attempt(out, "generator_forward", lambda: (lambda E: (E, dict(shape=list(E.values.shape), finite=bool(torch.isfinite(E.values).all()),
                total=float(E.values.sum()), source_total=float(source.values.sum()))))(GT.global_incident(model, geo, source)))
    # the same carrier object after the rigid edit: which patch features moved
    if geo is not None:
        x_rest = geo.x.clone()
        moved = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        for name in fx.meshes:
            moved |= car.patch_surface == car.index[name]
            car.set_pose(name, S.POSES["edit"][name])
        from coflo.transport.generator import PatchGeometry as PG
        g2 = PG(car, geo.F, x_rest[:, 26].double(), x_rest[:, 10:26], FRAME)
        change = {}
        for label, (a, b) in COLUMNS.items():
            d = (g2.x[:, a:b] - x_rest[:, a:b]).abs().max(1).values
            change[label] = dict(moved_objects=float(d[moved].max()), static=float(d[~moved].max()))
        out["patch_features_after_edit"] = dict(note="same carrier object, set_pose to the edit pose; form factors and open "
                                                "fraction are not recomputed here (they are relations, they change with the scene)",
                                                max_abs_change=change)
    # medium kernel: object-local address features on the sphere at rest and after the edit
    def kernel_part():
        kernel, meta = MT.load(args.kernel)
        i = car.index["sphere"]
        rows = {}
        for pose_name in ("rest", "edit"):
            car.set_pose("sphere", S.POSES[pose_name]["sphere"])
            patches, feats = boundary_addresses(car, i, np.linalg.inv(S.POSES[pose_name]["sphere"]))
            rows[pose_name] = feats
        car.set_pose("sphere", S.POSES["rest"]["sphere"])
        fa = rows["rest"]
        with torch.no_grad():
            K0, logp, g = kernel.rows(fa[:256], fa)
            prof = kernel.profiles(fa[:256])
        return kernel, dict(meta={k: str(v) for k, v in meta.items()}, kind=type(kernel).__name__, addresses=int(len(fa)),
                            feature_change_after_edit=float((rows["rest"] - rows["edit"]).abs().max()),
                            finite=bool(torch.isfinite(K0).all() and torch.isfinite(g).all() and torch.isfinite(prof).all()),
                            rows_sum_to_albedo=float((K0.sum(1) - kernel.albedo(fa[:256])).abs().max()),
                            exit_profile_nodes=int(prof.shape[-1]),
                            shapes_depending_on_address_count=[n for n, p in kernel.state_dict().items() if len(fa) in tuple(p.shape)])
    attempt(out, "medium_kernel", kernel_part)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "learned.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
