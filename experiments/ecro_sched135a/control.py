"""WL135 scheduling controls, runtime routing and focused path validation."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import device_schedule as scheduling_module
from device_schedule import C, CA, Resident, Scheduling, descriptor, geometry_stage, CapacityError, tape, retained_execution
from measure import execute as retained_frame, clock, match, SEED
from measure_camera import O, WA


@contextmanager
def execution(arm, standalone=True):
    stats = {"tape": [], "scheduling": []}
    schedule = patch.object(tape, "schedule", Scheduling(stats["scheduling"])) if arm == "S" else nullcontext()
    if standalone:
        route = retained_execution("G" if arm == "S" else arm)
    else:
        route = tape.execution("G") if arm in ("G", "S") else nullcontext([])
    with schedule, route as history:
        yield stats
        stats["tape"].extend(history)


def frame(resident, arm, view, config, full, stats=None):
    if arm in ("BD", "G") and stats is None:
        return retained_frame(resident, arm, view, config, full)
    ctx, irr, _ = resident.context[view]
    rough = resident.scene.pl.dom.alpha != 0
    with execution(arm) as rows:
        fn = WA.frame if full else WA.camera
        value = fn(resident.scene, ctx, view, config, SEED if full else SEED+2, resident.model, irr, not rough)
    if stats is not None:
        stats.update(rows)
    return value


def sampled_entries(scene, view, resolution, spp):
    generator = torch.Generator(device=CA.DEV).manual_seed(SEED+2)
    o, d, _ = next(CA.cam_chunks(view, resolution, spp, generator))
    cls, *_ = CA.SC.first_hit_ml(scene.pl, None, o, d)
    mask = cls == 0
    return scene.pl.rigid.to_local_p(o[mask]), scene.pl.rigid.to_local_d(d[mask])


def tensor_diff(old, new):
    if old.shape != new.shape:
        return {"shape": [list(old.shape), list(new.shape)], "exact": False}
    return {"exact": torch.equal(old, new), "max_abs": float((old-new).abs().max()) if old.numel() else 0.0}


def inspect_events(scene, view, origin, direction, limit=CA.ORD_MAX):
    dom = scene.pl.dom
    face_rows = []
    original = type(dom).normal

    def normal(self, positions, faces):
        face_rows.append(faces)
        return original(self, positions, faces)

    with patch.object(type(dom), "normal", normal):
        original_events, reverse = tape.schedule(dom, origin, direction, limit, CA.STOP)
    actual = geometry_stage(dom, origin, direction, limit, CA.STOP, descriptor(dom))
    comparisons = {}
    for field in ("position", "normal", "outgoing", "attenuation", "incidence", "distance", "sample"):
        a = torch.cat([getattr(v, field) for v in original_events])
        b = torch.cat([getattr(v, field) for v in actual.events])
        comparisons[field] = tensor_diff(a, b)
    flag = lambda seq: torch.cat([a.incidence[:, 2] for a in seq])
    return {"reference_counts": [len(v.sample) for v in original_events], "candidate_counts": actual.counts,
            "faces": tensor_diff(torch.cat(face_rows), actual.faces), "tir": tensor_diff(flag(original_events), flag(actual.events)),
            "reverse_entry": tensor_diff(reverse, actual.reverse_entry), "fields": comparisons,
            "tir_rows": int(flag(original_events).sum()), "rows": sum(actual.counts), "view": view}


def witnesses(root, wl):
    import held_camera as held

    def route(arm):
        return execution("G" if arm == "O_CAM0" else arm)

    previous = held.route
    held.route = route
    try:
        held.witnesses(root, "S", wl)
    finally:
        held.route = previous


def test_lens():
    import held_camera

    H = held_camera.hist.H
    _, spec, scene = H.setup("L132")
    key = H.GM.register_camera("L132", spec)
    H.SC.activate(scene)
    origin, direction = sampled_entries(scene, key, 64, 2)
    return inspect_events(scene, key, origin, direction)


def contract(out):
    data = {"revision": C.git_head(), "fixtures": {}}
    for name in ("B_SPH", "A_PRISM", "E2_MOV", "E4_TSPH2", "B_RSPH"):
        resident = Resident(name, ["V0", "V1"])
        record = {"identity": resident.identity, "views": {}}
        for view, (_, irr, cfg) in resident.context.items():
            cfg = {**cfg, "res": 64, "spp_cam": 2}
            resident.context[view] = (O.TD.Ctx(resident.scene.cfg(), view, 64), irr, cfg)
            ref = [frame(resident, "G", view, cfg, False) for _ in range(2)]
            stats = {}
            result = frame(resident, "S", view, cfg, False, stats)
            check = {"paired": match(ref, result), "stats": stats, "exits": [ref[0]["diag"]["exits"], result["diag"]["exits"]]}
            if resident.scene.pl.dom.alpha == 0:
                a, b = sampled_entries(resident.scene, view, 64, 2)
                check["events"] = inspect_events(resident.scene, view, a, b)
                if name == "B_SPH" and view == "V0":
                    binding = descriptor(resident.scene.pl.dom)
                    probe = lambda x, y, cap: geometry_stage(resident.scene.pl.dom, x, y, 2, CA.STOP, binding, capacity=cap)
                    record["short_bound"] = inspect_events(resident.scene, view, a, b, 2)
                    record["empty"] = not probe(a[:0], b[:0], 0).events
                    try:
                        probe(a, b, 1)
                    except CapacityError:
                        record["overflow_rejected"] = True
                    else:
                        record["overflow_rejected"] = False
                    fallback_records = []
                    with patch.object(scheduling_module, "INDEX_LIMIT", 1):
                        fallback, _ = Scheduling(fallback_records)(resident.scene.pl.dom, a, b, 2, CA.STOP)
                    record["capacity_fallback"] = {"records": fallback_records,
                                                   "same_group_sizes": [len(x.sample) for x in fallback] == record["short_bound"]["reference_counts"]}
            record["views"][view] = check
        data["fixtures"][name] = record
        C.jdump(data, out)
        print(name, [(view, r["exits"], [k for k, v in r["paired"].items() if not v["pass"]])
                     for view, r in record["views"].items()], flush=True)
    data["lens"] = test_lens()
    slab = tape.RS.O.Domain("invalid-chord audit", [("plane", (1, 0, 0), 5e-9), ("plane", (-1, 0, 0), 5e-9),
                                                    ("plane", (0, 1, 0), 1), ("plane", (0, -1, 0), 1),
                                                    ("plane", (0, 0, 1), 1), ("plane", (0, 0, -1), 1)])
    scene = SimpleNamespace(pl=SimpleNamespace(dom=slab))
    origin = tape.RS.O.t3([[-.5, 0, 0]])
    direction = tape.RS.O.t3([[1, 0, 0]])
    data["invalid_chord"] = inspect_events(scene, "synthetic grazing-width contract", origin, direction)
    data["complete"] = True
    C.jdump(data, out)


if __name__ == "__main__":
    import argparse
    import os

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=("contracts", "S128", "L132"))
    args = p.parse_args()
    with torch.no_grad():
        if args.mode == "contracts":
            contract(args.out)
        else:
            args.out.mkdir(exist_ok=True, parents=True)
            witnesses(args.out, args.mode)
    C.flush_profiler()
    os._exit(0)
