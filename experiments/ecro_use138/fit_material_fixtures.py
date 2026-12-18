"""Acquire local physical targets and fit the CoFLO responses for WL84/WL101."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from existing_fixtures import P as SCENES, insert, sha


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "results/coflo138/wl130b_materials"
MODEL = RUN / "checkpoints"
PROTO = HERE / "material_fixtures_protocol.json"
P = json.loads(PROTO.read_text(encoding="utf-8"))


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def checkpoint(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def fit_coatings():
    from scipy.ndimage import gaussian_filter

    for name in ("fnto_compiled84", "fnto_compiled83", "ecro_mch130"):
        insert(name)
    import render84 as fixture
    import data83
    import data81 as teacher
    from material130 import CoatingResponse, direction_pairs, rgb, vector

    fixture.dr.set_flag(fixture.dr.JitFlag.LoopRecord, True)
    teacher.LANES = 1 << 20
    original = ROOT / "results/coflo138/wl84_wl101/primary/original_wl83_materials"
    w81 = ROOT / "results/fnto_compiled81/results/data"
    grid = tuple(P["coating_grid"])
    q = np.stack(np.meshgrid(*(np.linspace(0, 1, n) for n in grid), indexing="ij"), -1).reshape(-1, 3)
    wi, wo = direction_pairs(q)
    rows = []
    for index, name in enumerate(SCENES["wl84"]["cases"]):
        t0 = time.perf_counter()
        key, _, _ = fixture.image_spec(name)
        population, member = key.rsplit("_", 1)
        desc = data83.descs(str(original), str(w81), population)[int(member):int(member)+1]
        d = desc[0]
        print(name, "acquire coating node targets", flush=True)
        copies = np.zeros(len(q), dtype=np.uint32)
        fa, fb = teacher.ref_eval(desc, copies, wi, wo, P["coating_training_walks"], P["training_seed"]+index, max_depth=64)
        empty = CoatingResponse(np.zeros((2, 2, 2, 3)), d[0], d[1], d[9])
        top = np.asarray(empty.outer(vector(wi), vector(wo)), np.float64)
        values = np.maximum((.5*(fa+fb) - top[:, None])/wo[:, 2, None], 0.0)
        coefficients = gaussian_filter(values.reshape(*grid, 3), (.35, .35, .35, 0)).astype(np.float32)
        response = CoatingResponse(coefficients, d[0], d[1], d[9])

        rng = np.random.default_rng(P["held_seed"]+index)
        count = P["coating_held_pairs"]
        incoming = teacher.uniform_dirs(rng.random((count, 2)))
        outgoing, proposal, use = teacher.mixture(np.broadcast_to(d, (count, len(d))), incoming, rng)
        i, o = incoming[use], outgoing[use]
        ha, hb = teacher.ref_eval(desc, np.zeros(len(i), dtype=np.uint32), i, o,
                                 P["coating_held_walks"], P["held_seed"]+index+100, max_depth=64)
        pred = rgb(response.eval(vector(i), vector(o))).astype(np.float64)
        assert np.isfinite(pred).all() and np.min(coefficients) >= 0 and np.max(coefficients) > 0
        pdf = proposal[use, None]
        ha, hb, pred = ha/pdf, hb/pdf, pred/pdf
        target = .5*(ha+hb)
        norm = np.linalg.norm(target)
        diff2 = float(np.sum((pred-ha)*(pred-hb))/(norm*norm))
        out = MODEL / f"{name}.npz"
        checkpoint(out, coefficients=coefficients, material=d, protocol_sha=sha(PROTO))
        row = dict(scene=name, parameters=int(coefficients.size), checkpoint_sha256=sha(out),
                   training_pairs=len(q), held_pairs=len(i), seconds=time.perf_counter()-t0,
                   held_raw_l2=float(np.linalg.norm(pred-target)/norm),
                   held_split_noise=float(np.linalg.norm(ha-hb)/(2*norm)),
                   held_debiased_l2=float(np.sqrt(max(diff2, 0))),
                   held_signed_debiased_sq=diff2, held_energy_ratio=float(pred.sum()/target.sum()))
        rows.append(row)
        print(row, flush=True)
    write_json(RUN / "coat_fit.json", rows)


def fit_tour_responses():
    from scipy.optimize import least_squares

    for name in ("ecro_dyn101", "ecro_material100", "ecro86", "ecro_mch130", "fnto_compiled81"):
        insert(name)
    import pt100 as teacher
    import seq101
    from material130 import MirrorResponse, rgb, vector

    mi, dr = teacher.mi, teacher.dr
    _, near = seq101.tour_states(P["scenes"]["near"].split(",")[0])
    near_teacher = teacher.Ctx(near[0][0], "near")
    closure = teacher.PT.CD.DrClosure83("ER", near_teacher.mats.states[1])
    width = float(near_teacher.mats.states[1][24])

    def pairs(seed):
        rng = mi.PCG32(size=16384, initstate=seed)
        incoming = mi.warp.square_to_uniform_hemisphere(mi.Point2f(rng.next_float32(), rng.next_float32()))
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, width, width, True)
        h, _ = dist.sample(incoming, mi.Point2f(rng.next_float32(), rng.next_float32()))
        outgoing = mi.reflect(incoming, h)
        a, b = rgb(incoming), rgb(outgoing)
        keep = (a[:, 2] > .005) & (b[:, 2] > .005)
        return a[keep].astype(float), b[keep].astype(float)

    def target(i, o):
        return rgb(closure.eval(vector(i), vector(o))).astype(float)

    def measure(params, i, o):
        # Isotropic correlated Smith geometry, matching the teacher convention.
        h = i+o
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        roughness = np.exp(params[0])
        a2 = roughness**2
        normal = a2 / (np.pi*((h[:, 0]**2+h[:, 1]**2) + a2*h[:, 2]**2)**2)
        ci, co = i[:, 2], o[:, 2]
        gi, go = [np.sqrt(c*c + a2*(1-c*c)) for c in (ci, co)]
        return (normal*co/(2*(co*gi+ci*go)))[:, None] * np.exp(params[1:])

    i, o = pairs(P["training_seed"])
    observed = target(i, o)
    weights = np.maximum(np.mean(observed, axis=1, keepdims=True), 1e-3)
    solution = least_squares(lambda x: ((measure(x, i, o)-observed)/weights).ravel(),
                             np.log([.08, .5, .5, .5]), bounds=(np.log([.001, .01, .01, .01]), np.log([1., 1., 1., 1.])))
    fitted = np.exp(solution.x)
    panel = MirrorResponse(fitted[0], fitted[1:])
    a, b = pairs(P["held_seed"])
    y, yhat = target(a, b), rgb(panel.eval(vector(a), vector(b))).astype(float)
    error = np.linalg.norm(yhat-y)/np.linalg.norm(y)
    near_out = MODEL / "near.npz"
    checkpoint(near_out, alpha=fitted[0], reflectance=fitted[1:], protocol_sha=sha(PROTO))

    _, sss = seq101.tour_states(P["scenes"]["sss"].split(",")[0])
    medium = teacher.Ctx(sss[0][0], "sss")
    rho = np.asarray([float(medium.albedo[c][0]) for c in range(3)])

    def observations(seed, count):
        rng = np.random.default_rng(seed)
        # Local first-flight probes with censoring at a set escape distance.
        chord = rng.uniform(.005, .30, count)
        free = rng.exponential(1/medium.sigma, count)
        collision = free < chord
        distance = np.minimum(free, chord)
        survival = rng.random((int(collision.sum()), 3)) < rho
        return distance, collision, survival

    distance, hit, survival = observations(P["training_seed"], 1 << 22)
    extinction = int(hit.sum()) / distance.sum()
    albedo = survival.mean(0)
    distance_h, hit_h, survival_h = observations(P["held_seed"], 1 << 20)
    held_extinction = int(hit_h.sum()) / distance_h.sum()
    held_albedo = survival_h.mean(0)
    sss_out = MODEL / "sss.npz"
    checkpoint(sss_out, extinction=extinction, albedo=albedo, protocol_sha=sha(PROTO))
    rows = {
        "near": dict(alpha=float(fitted[0]), rgb=fitted[1:].tolist(), train_pairs=len(i), held_pairs=len(a),
                     held_l2=float(error), checkpoint_sha256=sha(near_out)),
        "sss": dict(extinction=float(extinction), albedo=albedo.tolist(), held_extinction=float(held_extinction),
                    held_albedo=held_albedo.tolist(), sample_count=len(distance), held_count=len(distance_h),
                    checkpoint_sha256=sha(sss_out)),
    }
    print(rows, flush=True)
    write_json(RUN / "tour_fit.json", rows)


def audit_coating():
    insert("ecro_mch130")
    import mitsuba as mi

    mi.set_variant("cuda_ad_rgb")
    from material130 import CoatingResponse, rgb, vector

    cosines = np.asarray([.02, .05, .15, .30, .55, .80, .98])
    count = 1 << 17
    wi = vector(np.repeat(np.stack((np.sqrt(1-cosines*cosines), np.zeros_like(cosines), cosines), axis=1),
                          count, axis=0))
    result = []
    for name in SCENES["wl84"]["cases"]:
        path = MODEL / f"{name}.npz"
        with np.load(path) as model:
            d = model["material"]
            kernel = CoatingResponse(model["coefficients"], d[0], d[1], d[9])
        gen = mi.PCG32(size=len(cosines)*count, initstate=P["held_seed"]+500)
        wo, _, weight, valid = kernel.sample(wi, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()))
        samples = rgb(weight).reshape(len(cosines), count, 3).astype(float)
        valid_np = np.asarray(valid)
        a = rgb(kernel.eval(wi, wo, valid))[valid_np] / np.asarray(wo.z)[valid_np, None]
        b = rgb(kernel.eval(wo, wi, valid))[valid_np] / np.asarray(wi.z)[valid_np, None]
        reciprocity = np.linalg.norm(a-b)/np.linalg.norm(a)
        row = dict(case=name, normal_cosines=cosines.tolist(), samples_per_angle=count,
                   mean=samples.mean(1).tolist(), standard_error=(samples.std(1)/np.sqrt(count)).tolist(),
                   reciprocal_relative_l2=float(reciprocity), checkpoint_sha256=sha(path))
        print(name, "peak reflectance", float(samples.mean(1).max()), "reciprocity", reciprocity, flush=True)
        result.append(row)
    write_json(RUN / "coat_audit.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("scope", choices=("coat", "tour", "audit"))
    args = cli.parse_args()
    MODEL.mkdir(parents=True, exist_ok=True)
    {"coat": fit_coatings, "tour": fit_tour_responses, "audit": audit_coating}[args.scope]()
