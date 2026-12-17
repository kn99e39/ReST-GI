"""Focused path and whole-camera checks for tape scheduling and CUDA replay."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from measure import CA, C, Resident, SEED, execution, execute, match
from measure_camera import O
from tape import run, schedule


def event_comparison(a, b):
    result = {}
    for k, x, y in zip(("position", "direction", "tag", "sample", "length"), a[:5], b[:5]):
        result[k] = {"shape": list(x.shape), "shape_match": x.shape == y.shape, "exact": torch.equal(x, y),
                     "max_abs": float((x - y).abs().max()) if x.shape == y.shape and x.numel() else None}
    result["throughput"] = {k: match_tensor(v, b[5][k]) for k, v in a[5].items()}
    return result


def match_tensor(old, new):
    from baseline import compare

    return compare([old.cpu().numpy()], new.cpu().numpy(), fp64=True)


def inputs(resident, view, spp):
    pl = resident.scene.pl
    generator = torch.Generator(device=CA.DEV).manual_seed(SEED + 2)
    for p, d, _ in CA.cam_chunks(view, 64, spp, generator):
        cls, *_ = CA.SC.first_hit_ml(pl, None, p, d)
        selected = cls == 0
        return pl.rigid.to_local_p(p[selected]), pl.rigid.to_local_d(d[selected])
    raise AssertionError("camera produced no samples")


def profile_contract(resident, variant, inject_invalid=False, order_limit=CA.ORD_MAX):
    pl = resident.scene.pl
    model = resident.model
    origins, directions = inputs(resident, "V0", 2)
    key = O.ARM_CAM
    cases = []
    previous = type(pl.dom).leave

    def invalid(dom, p, d):
        t, f = previous(dom, p, d)
        if len(t):
            t = t.clone()
            t[0] = torch.inf
        return t, f

    def check_case(arm):
        with execution(arm) as metrics:
            a, term, calls = CA.smooth_chain(pl, {key: model}, origins, directions, order_limit, CA.STOP)
        return a, term, calls, metrics

    override = invalid if inject_invalid else previous
    with patch.object(type(pl.dom), "leave", override):
        a, term, calls, _ = check_case("BD")
        b, test, new_calls, metrics = check_case(variant)
        events, _ = schedule(pl.dom, origins, directions, order_limit, CA.STOP)
        for event in events[1:]:
            cases.append(int(event.incidence[:, 2].sum()))
    return {"exits": event_comparison(a.cat(), b.cat()), "same_groups": [len(x) for x in a.P] == [len(x) for x in b.P],
            "same_invocations": calls == new_calls, "truncated": match_tensor(term[key], test[key]),
            "tir_rows": sum(cases), "metrics": metrics}


def main(out, fixture_names):
    report = {"revision": C.git_head(), "cases": {}}
    for fixture in fixture_names:
        resident = Resident(fixture, ["V0", "V1"])
        for view, (_, irr, cfg) in resident.context.items():
            resident.context[view] = (O.TD.Ctx(resident.scene.cfg(), view, 64), irr, {**cfg, "res": 64, "spp_cam": 2})
        checks = {"identity": resident.identity, "views": {}}
        for view in ("V0", "V1"):
            cfg = resident.context[view][2]
            retained = [execute(resident, "BD", view, cfg, False) for _ in range(2)]
            checks["views"][view] = {}
            for arm in ("T", "G"):
                statistics = []
                candidate = execute(resident, arm, view, cfg, False, statistics)
                checks["views"][view][arm] = {"comparison": match(retained, candidate), "events": statistics}
                assert candidate["diag"]["exits"] == retained[0]["diag"]["exits"]
        if resident.scene.pl.dom.alpha == 0:
            checks["regular"] = profile_contract(resident, "G")
            checks["invalid_chord"] = profile_contract(resident, "G", inject_invalid=True)
            checks["order_cap"] = profile_contract(resident, "G", order_limit=2)
            empty = torch.empty((0, 3), device=CA.DEV, dtype=CA.DT)
            ex, trunc, calls = run(resident.scene.pl, {"test": resident.model}, empty, empty, CA.ORD_MAX, CA.STOP, "G", [])
            checks["empty"] = not len(ex.cat()[0]) and not bool(trunc["test"].any()) and calls["test"] == 0
        report["cases"][fixture] = checks
        C.jdump(report, out)
        print(fixture, {v: {a: all(x["pass"] for x in row["comparison"].values()) for a, row in values.items()}
                        for v, values in checks["views"].items()}, flush=True)
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("fixtures", nargs="+", choices=("B_SPH", "B_RSPH", "E2_MOV", "A_PRISM"))
    a = p.parse_args()
    with torch.no_grad():
        main(a.out, a.fixtures)
    C.flush_profiler()
    os._exit(0)
