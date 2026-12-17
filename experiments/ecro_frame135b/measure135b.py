"""Matched uninstrumented timing and motion evidence for all applicable boundaries."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scope135b import CA, C, O, Resident, SEED, W, clock, frame, match, settings
from composition import evaluate
from baseline import archived_maps, make_frame

PROTOCOL = Path(__file__).with_name("protocol.json")
P = json.loads(PROTOCOL.read_text(encoding="utf-8"))


def rotate(f, arms):
    timings = {a: [] for a in arms}
    for arm in arms:
        f(arm)
    for i in range(4):
        shift = i % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            _, stat = clock(lambda: f(arm))
            timings[arm].append(stat)
    return timings


def pair(r, fixture, view, budget, output, primary):
    cfg = settings(r, view, budget)
    matrix = {"camera": ("S", "E"), "full": ("S", "F", "E", "FE") if primary else ("S", "FE")}
    if primary and budget in ("uniform_1", "uniform_4"):
        matrix["resident"] = ("S", "F", "FE")
    row = {"camera_config": cfg, "identity": r.identity, "outputs": {}}
    for boundary, arms in matrix.items():
        fn = lambda arm: evaluate(r, arm, view, cfg, boundary)
        samples = rotate(fn, arms)
        evidence = {"samples": samples, "compare": {}, "camera_diag": {}}
        refs = [evaluate(r, "S", view, cfg, "camera" if boundary == "camera" else "full") for _ in range(2)]
        for arm in arms:
            value = fn(arm)
            if boundary == "resident":
                evidence.setdefault("resident_bytes", {})[arm] = sum(v.numel()*v.element_size() for v in value.arrays.values())
                evidence.setdefault("materialization", {})[arm] = [clock(value.validation)[1] for _ in range(4)]
                value = value.validation()
            evidence["compare"][arm] = match(refs, value)
            if boundary == "camera":
                evidence["camera_diag"][arm] = value["diag"]
            if boundary == "full" and budget == "historical" and arm in ("S", "FE"):
                np.savez_compressed(output / f"{fixture}_{view}_{arm}.npz", HIGH=value["optical_HIGH"], RAW=value["RAW"])
        row["outputs"][boundary] = evidence
    return row


def isolated(r, out):
    from continuation import recorded_walk

    view = "V0"
    captures = []
    old = CA.continuation

    def collect(scene, ctx, pl, o, d, arms, generator, seed, *args, **kwargs):
        captures.append((ctx.scene, ctx.obj, (o + 1e-4*d).float().cpu().numpy(), d.float().cpu().numpy(), seed))
        return old(scene, ctx, pl, o, d, arms, generator, seed, *args, **kwargs)

    results = {}
    for budget in ("uniform_1", "uniform_4"):
        captures.clear()
        with patch.object(CA, "continuation", collect):
            frame(r, "S", view, settings(r, view, budget), False)
        api = {"S": W.walk_pt86, "E": recorded_walk}
        assert len(captures) == 1
        args = captures[0]
        times = rotate(lambda a: api[a](*args), ("S", "E"))
        original, candidate = (api[a](*args) for a in ("S", "E"))
        results[budget] = {"same_class": bool(np.array_equal(original[1], candidate[1])),
                           "same_radiance": bool(np.array_equal(original[0], candidate[0])),
                           "max_abs": float(np.max(np.abs(original[0] - candidate[0]))),
                           "rays": len(args[2]), "seed": args[4], "samples": times}
    C.jdump(results, out / "isolated.json")


def benchmark(out, matrix):
    out.mkdir(parents=True, exist_ok=True)
    result = {"revision": C.git_head(), "protocol": C.sha_file(PROTOCOL), "cases": {},
              "environment": C.env_record({"drjit": W.dr.__version__, "mitsuba": W.mi.__version__})}
    for fixture, view, budget in P[matrix]:
        resident, init = clock(lambda: Resident(fixture, [view]))
        key = f"{fixture}/{view}/{budget}"
        if matrix == "primary" and "cold" not in result:
            _, cold = clock(lambda: evaluate(resident, "FE", view, settings(resident, view, budget), "full"))
            result["cold"] = {"first_FE_full": cold, "resident_binding": init, "budget": budget,
                              "scope": "First call including backend JIT/cache lookup and the retained scheduler bind; disk caches intact."}
        result["cases"][key] = {**pair(resident, fixture, view, budget, out, matrix == "primary"), "binding": init}
        C.jdump(result, out / "measurements.json")
        print(key, {name: [f"{a}/{k}" for a, r in row["compare"].items() for k, v in r.items() if not v["pass"]]
                    for name, row in result["cases"][key]["outputs"].items()}, flush=True)
    if matrix == "primary":
        isolated(Resident("B_SPH", ["V0"]), out)
    result["complete"] = True
    C.jdump(result, out / "measurements.json")


def motion(out):
    r = Resident("B_SPH", ["V0", "V1"])
    seq = ("V0", "V1", "V0", "V1")
    times = {}
    records = {}
    for arm in ("S", "FE"):
        run = lambda view: evaluate(r, arm, view, settings(r, view, "uniform_4"), "full")
        run("V0")
        render = [clock(lambda: run(view)) for view in seq]
        records[arm], times[arm] = map(list, zip(*render))
    edit_maps, mapload = clock(lambda: archived_maps("E2_MOV"))
    maps, sha = edit_maps

    def bind():
        _, scene = O.scene("E2_MOV")
        ctx = make_frame(scene, maps, "V0")
        return SimpleNamespace(scene=scene, context={"V0": ctx}, model=O.RS.LearnK(scene.pl.dom, r.model.net))

    moved, bind_time = clock(bind)
    edit_cfg = settings(moved, "V0", "uniform_4")
    a, t0 = clock(lambda: evaluate(moved, "S", "V0", edit_cfg, "full"))
    b, t1 = clock(lambda: evaluate(moved, "FE", "V0", edit_cfg, "full"))
    C.jdump({"revision": C.git_head(), "seq": seq, "samples": times,
             "pairs": [match([a], b) for a, b in zip(records["S"], records["FE"])],
             "revisit": match([records["FE"][0]], records["FE"][2]),
             "changed_pose": not np.array_equal(records["FE"][0]["RAW"], records["FE"][1]["RAW"]),
             "edit": {"map_sha": sha, "scene": moved.scene.ident(), "map_load": mapload, "bind": bind_time,
                      "samples": {"S": t0, "FE": t1}, "match": match([a], b)}}, out)


def witnesses(wl, out):
    # Both original witness readers use direct room hit sampling. L132 exercises
    # the S tape and receiver address, and neither invokes the pt86 exterior walk.
    import held_camera
    from scope135b import execution
    from composition import exterior

    @torch.no_grad()
    def route(arm):
        from contextlib import ExitStack

        stack = ExitStack()
        stack.enter_context(execution("S"))
        stack.enter_context(exterior(arm == "FE"))
        return stack

    out.mkdir(exist_ok=True, parents=True)
    with patch.object(held_camera, "route", route):
        held_camera.witnesses(out, "FE", wl)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("primary", "held", "motion", "S128", "L132"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with torch.no_grad():
        if args.mode == "motion":
            motion(args.out)
        elif args.mode in ("S128", "L132"):
            witnesses(args.mode, args.out)
        else:
            benchmark(args.out, args.mode)
    C.flush_profiler()
    os._exit(0)
