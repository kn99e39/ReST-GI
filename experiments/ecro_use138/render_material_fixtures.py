"""Render the fitted CoFLO responses on the existing WL84 and WL101 scenes."""

import argparse
import json
import time

import numpy as np

from existing_fixtures import P as SCENES, insert, sha
from fit_material_fixtures import MODEL, P, PROTO, ROOT, RUN, checkpoint, write_json


OLD = ROOT / "results/coflo138/wl84_wl101/primary"


def load_model(name):
    path = MODEL / f"{name}.npz"
    values = dict(np.load(path))
    assert str(values.pop("protocol_sha")) == sha(PROTO), path
    return values, sha(path)


def frame_metrics(halves, reference, mask, ref_noise=None):
    x, y = halves[:, mask].astype(float), reference[mask].astype(float)
    half_std = np.linalg.norm(x[0]-x[1])*.5
    scale = max(np.linalg.norm(y), 1e-30)
    residual = x.mean(0)-y
    stat = dict(raw_rel_l2=float(np.linalg.norm(residual)/scale),
                candidate_noise=float(half_std/scale),
                energy=float(x.mean(0).sum()/max(y.sum(), 1e-30)),
                pixels=int(mask.sum()))
    if ref_noise is not None:
        squared = stat["raw_rel_l2"]**2-stat["candidate_noise"]**2-ref_noise**2
        stat["signed_debiased_sq"] = squared
        stat["debiased_rel_l2"] = float(np.sqrt(max(squared, 0.0)))
        stat["reference_noise"] = ref_noise
    return stat


def coat(probe):
    for name in ("fnto_compiled84", "ecro_cam130a", "ecro_mch130"):
        insert(name)
    import render84 as fixture
    import walk130a
    from material130 import CoatingBSDF, CoatingResponse

    mi, dr = fixture.mi, fixture.dr
    dr.set_flag(dr.JitFlag.LoopRecord, True)
    dr.set_flag(dr.JitFlag.VCallRecord, True)
    res = fixture.RR.RES = fixture.R81.RES = P["resolution"]
    spp = 2 if probe else P["spp_per_half"]
    n = res**2
    rows = []
    original = {r["case"]: r for r in json.loads((OLD / "wl84.json").read_text())["rows"]}
    for case_idx, name in enumerate(SCENES["wl84"]["cases"]):
        data, model_sha = load_model(name)
        d = data["material"]
        response = CoatingResponse(data["coefficients"], d[0], d[1], d[9])
        plugin = f"coflo_fit_{case_idx}"
        mi.register_bsdf(plugin, lambda props, fitted=response: CoatingBSDF(props, fitted))
        _, light, _ = fixture.image_spec(name)
        scene = mi.load_dict(fixture.R81.scene_dict({"type": plugin}, light, SCENES["wl84"]["pose"]))
        obj = mi.ShapePtr(next(shape for shape in scene.shapes() if shape.id() == "sphere"))
        halves, seconds = [], []
        for seed in P["render_seeds"]:
            t0 = time.perf_counter()
            sum_ = np.zeros((n, 3))
            for done in range(0, spp, 4):
                b = min(4, spp-done)
                launch = seed*104729+case_idx*10000+done
                ray, _ = fixture.rays_gpu(launch, b)
                xyz = [np.stack([np.broadcast_to(np.asarray(v[c], np.float32), n*b)
                                 for c in range(3)], axis=1) for v in (ray.o, ray.d)]
                value, _ = walk130a.walk_pt86(scene, obj, *xyz, seed*7919+case_idx*10000+done, depth=3)
                sum_ += value.reshape(b, n, 3).sum(0)
            seconds.append(time.perf_counter()-t0)
            halves.append((sum_/spp).reshape(res, res, 3))
        halves = np.stack(halves)
        assert np.isfinite(halves).all() and halves.mean() > 0
        if probe:
            print(name, "512 grid smoke", float(halves.mean()), flush=True)
            return
        with np.load(OLD / f"wl84_{name}.npz") as ref:
            reference = ref["reference"]
            row = dict(case=name, checkpoint_sha256=model_sha, seconds=seconds, spp_per_half=spp,
                       original_reference=sha(OLD / f"wl84_{name}.npz"),
                       full=frame_metrics(halves, reference, np.ones((res, res), bool)))
            for region in ("object", "highlight"):
                row[region] = frame_metrics(halves, reference, ref[region], original[name][region]["ref_noise"])
            checkpoint(RUN / f"wl84_{name}.npz", learned=halves.astype("f"), reference=reference)
        rows.append(row)
        print(row, flush=True)
    write_json(RUN / "coat_render.json", rows)


def tours(probe, paired_near=False):
    for name in ("ecro_dyn101", "ecro_material100", "ecro86", "ecro_mch130"):
        insert(name)
    import pt100 as fixture
    import common100
    import seq101
    from continuation130 import HomogeneousResponse, trace
    from material130 import MirrorResponse, rgb

    pt = fixture.PT
    mi, dr = pt.mi, pt.dr
    dr.set_flag(dr.JitFlag.LoopRecord, True)
    res = P["resolution"]
    spp = 2 if probe else P["spp_per_half"]
    n = res**2
    rows = []
    for workload in SCENES["wl101"]["workloads"]:
        case, states = seq101.tour_states(workload)
        if paired_near and case != "near":
            continue
        camera = dict(common100.P["datasets"][case]["camera"], res=res)
        data, model_sha = load_model(case)
        frames, records = [], []
        with np.load(OLD / f"wl101_{case}.npz") as source:
            reference = {k: source[k] for k in source.files}
        for name, (geom, lighting, state_id, _) in zip(("base", "edit"), states[:2], strict=True):
            geometry = fixture.Ctx(geom, case)
            lights = pt.Lights(lighting)
            mirror = None
            if case == "near":
                if paired_near:
                    state = geometry.mats.states[1]
                    mirror = MirrorResponse(state[24], state[[1, 9, 17]])
                else:
                    mirror = MirrorResponse(data["alpha"], data["reflectance"])
            medium = HomogeneousResponse(data["extinction"], data["albedo"], geometry.sphere_exit) if case == "sss" else None

            def materials(si, shape, direction, active):
                patch, _ = geometry.patch_bin(si, shape, -direction)
                ident = dr.gather(mi.UInt32, geometry.PMATU, patch, active)
                return pt.CD.DrClosure83("ER", geometry.mats.states, ident), ident

            halves, seconds = [], []
            for seed in P["render_seeds"]:
                t0 = time.perf_counter()
                acc = np.zeros((n, 4, 3))
                for done in range(0, spp, 8):
                    b = min(8, spp-done)
                    state = dr.opaque(mi.UInt64, (seed+state_id*11)*1000003+done)
                    rng = mi.PCG32(size=n*b, initstate=state)
                    ray, pixels = pt.gen_rays(camera, res, b, rng)
                    layers = trace(geometry, materials, ray, lights, rng, pt.D, mirror, 1, medium, 6)
                    dr.eval(*layers)
                    for j, layer in enumerate(layers):
                        dst = dr.zeros(mi.Color3f, n)
                        dr.scatter_reduce(dr.ReduceOp.Add, dst, layer, pixels)
                        acc[:, j, :] += rgb(dst)
                halves.append((acc/spp).reshape(res, res, 4, 3))
                seconds.append(time.perf_counter()-t0)
                print(workload, state_id, seed, f"{seconds[-1]:.1f}s per half", flush=True)
            a = np.stack(halves)
            assert np.isfinite(a).all() and a[..., 3, :].sum() > 0
            frames.append(a)
            if probe:
                print(workload, state_id, "512 grid smoke", float(a.mean()), flush=True)
                break
            total = a[..., :3, :].sum(-2)
            data_m = {}
            for k, roi in (("full", np.ones((res, res), bool)), ("stationary", reference["stationary"])):
                data_m[k] = {"total": frame_metrics(total, reference[f"{name}_total"], roi)}
                for j, family in enumerate(("e1", "e2", "h")):
                    data_m[k][family] = frame_metrics(a[..., j, :], reference[f"{name}_{family}"], roi)
            result = dict(state=state_id, seconds=seconds, result=data_m,
                          response_path_energy_share=float(a[..., 3, :].sum()/total.sum()))
            print(workload, result, flush=True)
            records.append(result)
        if probe:
            continue
        if paired_near:
            with np.load(RUN / "wl101_near.npz") as fit:
                paired = []
                for label, frame, record in zip(("base", "edit"), frames, records, strict=True):
                    candidate = fit[label].astype(float)
                    total = frame[..., :3, :].sum(-2)
                    stats = {}
                    for region, mask in (("full", np.ones((res, res), bool)), ("stationary", reference["stationary"])):
                        f = candidate[..., :3, :].sum(-2)[:, mask]
                        control = total[:, mask]
                        delta = f-control
                        stats[region] = {
                            "relative_l2_of_two_half_differences": float(np.linalg.norm(delta)/np.linalg.norm(control)),
                            "relative_l2_of_difference_in_means": float(np.linalg.norm(delta.mean(0))/np.linalg.norm(control.mean(0))),
                            "energy_ratio": float(f.sum()/control.sum()),
                        }
                    paired.append(dict(state=record["state"], metrics=stats, seconds=record["seconds"]))
            checkpoint(RUN / "wl101_near_same_stream.npz", base=frames[0].astype("f"), edit=frames[1].astype("f"))
            write_json(RUN / "near_same_stream.json",
                       dict(role="Diagnostic, same CoFLO sampler and original physical GGX parameters, shared camera streams",
                            checkpoint_sha256=model_sha, records=paired))
            return
        differences = {}
        for k, roi in (("full", np.ones((res, res), bool)), ("stationary", reference["stationary"])):
            differences[k] = {}
            for j, family in enumerate(("e1", "e2", "h")):
                delta = (frames[1][..., j, :]-frames[0][..., j, :])[:, roi]
                ref_delta = (reference[f"edit_{family}"]-reference[f"base_{family}"])[roi]
                denom = max(np.linalg.norm(reference[f"edit_{family}"][roi]), 1e-30)
                differences[k][family] = dict(delta_error=float(np.linalg.norm(delta.mean(0)-ref_delta)/denom),
                                               learned_delta=float(np.linalg.norm(delta.mean(0))/denom),
                                               reference_delta=float(np.linalg.norm(ref_delta)/denom),
                                               learned_noise=float(np.linalg.norm(delta[0]-delta[1])/(2*denom)))
        checkpoint(RUN / f"wl101_{case}.npz", base=frames[0].astype("f"), edit=frames[1].astype("f"))
        rows.append(dict(workload=workload, checkpoint_sha256=model_sha, states=records, differences=differences,
                         original_reference=sha(OLD / f"wl101_{case}.npz"), spp_per_half=spp))
    if not probe:
        write_json(RUN / "tour_render.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=("coat", "tour", "paired-near"))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.scope == "coat":
        coat(args.probe)
    else:
        tours(args.probe, paired_near=args.scope == "paired-near")
