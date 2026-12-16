"""Additional detailed WL133A qualification outside the primary timing intervals."""

import argparse
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from qualify import C, PROTOCOL, compare, measure


def edit():
    import h2_133 as H

    st = H.common_state(False)
    base = st["E"]["co"]
    records = {}

    def wrap(module, name):
        fn = getattr(module, name)

        def timed(*args, **kwargs):
            H.sync()
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            H.sync()
            records.setdefault(name, []).append((time.perf_counter() - start) * 1000)
            return result

        return patch.object(module, name, timed)

    with ExitStack() as stack:
        for target, methods in ((H.RD, ("make", "capture")), (H.W, ("bank_geometry", "Targets", "sender_geometry", "Flat"))):
            for name in methods:
                stack.enter_context(wrap(target, name))
        co = H.RD.EditCohort("E2_T1", "E2_T0", base.patches, base.recv, st["c0p"])
    banks = st["c0p"]["banks_per_half"]["er"]
    parts = records["Flat"]
    totals = dict(
        scene=sum(records["make"]), capture=sum(records["capture"]),
        bank_half_a=sum(records["bank_geometry"][:banks]), bank_half_b=sum(records["bank_geometry"][banks:]),
        target_half_a=records["Targets"][0], target_half_b=records["Targets"][1],
        sender_queries=sum(records["sender_geometry"]), flatten_half_a=parts[0], flatten_half_b=parts[1],
        flatten_sender=parts[2],
    )
    H.sync()
    start = time.perf_counter()
    states, sender = co.values("light", {"lights": st["cfg"]}, seed=st["proto"]["physical_seed_base"])
    targets = [half["targets"](state) for half, state in zip(co.halves, states, strict=True)]
    H.sync()
    control = {
        "ms": (time.perf_counter() - start) * 1000,
        "finite": all(bool(torch.isfinite(t).all()) for t in [*states, sender, *targets]),
        "target_shapes": [list(t.shape) for t in targets],
    }
    return dict(records_ms=records, totals_ms=totals, training_control=control)


def camera(out):
    import run_optical as E

    O = E.O
    settings = C.protocol()["workloads"]["W_O"]
    pr, scene, nets, _, maps = O.load_T0(False)
    response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
    view = "V1"
    size = settings["res"]
    ctx = O.TD.Ctx(scene.cfg(), view, size)
    seed = PROTOCOL["optical"]["camera_seed"]
    irradiance = O.irr(maps, O.ARM_MAP)
    previous = E.camera(scene, ctx, view, settings, seed, response, irradiance, False)
    candidate = E.camera(scene, ctx, view, settings, seed, response, irradiance, True)
    uninstrumented = {
        label: measure(lambda: E.frame(scene, ctx, view, settings, seed, response, irradiance, reuse), O.sync, 6)
        for label, reuse in (("previous", False), ("e1", True))
    }
    timers = {}
    originals = O.install_timers(timers)
    try:
        detailed = E.camera(scene, ctx, view, settings, seed, response, irradiance, True)
    finally:
        O.remove_timers(originals)
    _, moved = O.scene("E2_MOV")
    random = torch.Generator(device=O.DEV).manual_seed(seed)
    origin, direction, _ = next(O.CA.cam_chunks(view, size, settings["spp_cam"], random))
    entries = []
    for current in (scene, moved):
        O.SC.activate(current)
        cls, *_ = O.SC.first_hit_ml(current.pl, None, origin, direction)
        local_o = current.pl.rigid.to_local_p(origin)
        local_d = current.pl.rigid.to_local_d(direction)
        hit, distance, _ = current.pl.dom.enter(local_o, local_d)
        entries.append((hit & (cls == 0), local_o + distance[:, None] * local_d, local_d))
    O.SC.activate(scene)
    common = entries[0][0] & entries[1][0]
    changed = (entries[0][1][common] != entries[1][1][common]).any(1)
    displacement = (entries[0][1][common] - entries[1][1][common]).norm(dim=1)
    correspondence = {
        "camera_lanes": origin.shape[0], "domain_first_t0": int(entries[0][0].sum()),
        "domain_first_t1": int(entries[1][0].sum()), "common_domain_first": int(common.sum()),
        "different_local_entries": int(changed.sum()),
        "different_local_incident_directions": int((entries[0][2][common] != entries[1][2][common]).any(1).sum()),
        "median_local_entry_displacement_m": float(displacement.median()) if len(displacement) else None,
    }
    return {
        "view": view, "settings": settings, "uninstrumented_full_frame": uninstrumented, "counts": candidate["reuse"],
        "camera_equivalence": compare([previous["cam"][O.ARM_CAM]], candidate["cam"][O.ARM_CAM], fp64=True),
        "timed_equivalence": compare([candidate["cam"][O.ARM_CAM]], detailed["cam"][O.ARM_CAM], fp64=True),
        "detailed_ms": timers,
        "rigid_correspondence": correspondence,
        "torch_profile_camera": C.torch_prof(
            lambda: E.camera(scene, ctx, view, settings, seed, response, irradiance, True), O.sync, trace=out.with_suffix(".trace.json")
        ),
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("edit", "camera"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = edit() if args.mode == "edit" else camera(args.output)
    C.jdump({"result": result, "env": C.env_record(), "revision": C.git_head()}, args.output)
    print(f"Completed retained {args.mode} profile", flush=True)
    sys.stdout.flush()
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
