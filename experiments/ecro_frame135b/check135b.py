"""Authentic current exits and compact output ownership probes."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scope135b import CA, C, O, Resident, W, clock, frame, match, settings
from composition import evaluate


def small(fixture):
    r = Resident(fixture, ["V0", "V1"])
    for view, (_, irr, cfg) in r.context.items():
        r.context[view] = O.TD.Ctx(r.scene.cfg(), view, 64), irr, {**cfg, "res": 64}
    return r


def current_exit_pairs(r, view, cfg):
    from continuation import recorded_walk

    captured = []
    original = CA.continuation

    def save_exits(scene, ctx, pl, o, d, arms, generator, seed, *args, **kwargs):
        captured.append((ctx, (o + 1e-4*d).float().cpu().numpy(), d.float().cpu().numpy(), seed))
        return original(scene, ctx, pl, o, d, arms, generator, seed, *args, **kwargs)

    with patch.object(CA, "continuation", save_exits):
        frame(r, "S", view, cfg, False)
    observed = []
    for ctx, o, d, seed in captured:
        for count in (0, 1, len(o)):
            if count:
                a = W.walk_pt86(ctx.scene, ctx.obj, o[:count], d[:count], seed)
            else:
                a = (np.zeros((0, 3)), np.zeros(0, np.int64))
            b, timing = clock(lambda: recorded_walk(ctx.scene, ctx.obj, o[:count], d[:count], seed))
            dr_l = np.abs(a[0] - b[0])
            observed.append({"rays": count, "same_classes": bool(np.array_equal(a[1], b[1])),
                             "same_radiance": bool(np.array_equal(a[0], b[0])),
                             "max_abs": float(dr_l.max(initial=0)), "changed_rows": int((dr_l != 0).any(1).sum()),
                             "recorded_ms_first": timing["wall_ms"]})
    return observed


def checks(out, mechanisms):
    report = {"revision": C.git_head(), "mechanisms": mechanisms, "cases": {}, "loop_record_before": W.dr.flag(W.dr.JitFlag.LoopRecord)}
    for fixture in ("B_SPH", "A_PRISM", "E4_TSPH2", "E2_MOV", "B_RSPH"):
        r = small(fixture)
        result = {"identity": r.identity, "views": {}}
        for view in ("V0", "V1"):
            cfg = settings(r, view, "uniform_4")
            entry = {}
            if "E" in mechanisms:
                entry["exit_pairs"] = current_exit_pairs(r, view, cfg)
            retained = [frame(r, "S", view, cfg, True) for _ in range(2)]
            for arm in mechanisms:
                full = evaluate(r, arm, view, cfg, "full")
                entry[arm] = {"full": match(retained, full)}
                if "F" in arm:
                    owned = evaluate(r, arm, view, cfg, "resident")
                    snapshot = {key: v.clone() for key, v in owned.arrays.items()}
                    other = "V1" if view == "V0" else "V0"
                    evaluate(r, arm, other, settings(r, other, "uniform_4"), "resident")
                    entry[arm].update(lifetime=all(torch.equal(snapshot[k], v) for k, v in owned.arrays.items()),
                                      all_fp64_cuda=all(v.is_cuda and v.dtype == torch.float64 for v in owned.arrays.values()),
                                      validation=match(retained, owned.validation()))
            result["views"][view] = entry
        report["cases"][fixture] = result
        C.jdump(report, out)
        print(fixture, {v: {a: [k for k, c in r[a]["full"].items() if not c["pass"]] for a in mechanisms}
                        for v, r in result["views"].items()}, flush=True)
    report["loop_record_after"] = W.dr.flag(W.dr.JitFlag.LoopRecord)
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("mechanisms", nargs="+", choices=("F", "E", "FE"))
    args = p.parse_args()
    with torch.no_grad():
        checks(args.out, args.mechanisms)
    C.flush_profiler()
    os._exit(0)
