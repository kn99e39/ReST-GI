"""Reproduce the retained WL133A optical path with its original budgets."""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_exec133a"))
from qualify import C, compare, measure
import run_optical as WA
from source_basis import SourceBasis, direct_maps, generator, seed_for

O = WA.O
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def scene_state(name):
    pr, sc = O.scene(name)
    nets, identity = O.nets_for(pr, sc)
    if identity[O.SEED]["sha256"] != PROTOCOL["response_checkpoint_sha256"]:
        raise ValueError("WL130 C2_SMOOTH checkpoint identity differs.")
    return pr, sc, nets, identity


def archived_maps(name):
    path = C.REPO / "results" / "cam130a" / "scenes" / name / "maps.pt"
    return {key: row["maps"] for key, row in torch.load(path, weights_only=False).items()}, C.sha_file(path)


def make_frame(scene, maps, view="V0"):
    config = C.protocol()["workloads"]["W_O"]
    return O.TD.Ctx(scene.cfg(), view, config["res"]), O.irr(maps, O.ARM_MAP), config


def first_batch(pr, scene, source="bounce"):
    """First production-sized batch of half zero, at the original seeds."""
    O.SC.activate(scene)
    light = scene.lights[0]
    rs = seed_for(pr, scene.name)
    room = O.SC.RoomStateTex(scene.pl, light, pr["maps"]["m_per_cell"], generator(rs))
    seed = rs + (50 if source == "bounce" else 0)
    batch = PROTOCOL["map_batch"]
    _, (p, f, d, flux), _ = O.EV._atoms(scene.pl, source, light, light, batch, generator(seed * 2),
                                       generator(seed * 2 + 3_000_001), room)
    return p, f, d, flux * (batch / pr["maps"]["n_half"]), O.EV.stream_seed(seed, 0, O.ARM_MAP)


def order_profile(pr, scene, response, source):
    """Mark order boundaries on the unchanged historical Python loop."""
    p, f, d, flux, seed = first_batch(pr, scene, source)
    lines, offset = inspect.getsourcelines(O.K.compose_atoms)
    boundary = next(offset + i for i, ln in enumerate(lines) if "t, f2 = dom.leave" in ln)
    events, counts = [], []

    def line(frame, event, arg):
        if event == "line" and frame.f_lineno == boundary:
            mark = torch.cuda.Event(enable_timing=True)
            mark.record()
            events.append(mark)
            counts.append(frame.f_locals["act"])
        return line

    def tracer(frame, event, arg):
        return line if frame.f_code is O.K.compose_atoms.__code__ else None

    mats = O.K.new_sink(scene.pl, scene.lights[0], nh=1)
    sink = O.K.Sink(scene.pl, scene.lights[0], *(i[0] for i in mats))
    O.sync()
    try:
        sys.settrace(tracer)
        ledger = O.K.compose_atoms(scene.pl, response, sink, p, f, d, flux, generator(seed))
    finally:
        sys.settrace(None)
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    O.sync()
    return {"source": source, "sampled_per_half": pr["maps"]["n_half"], "batch_rows": len(p),
            "rows": [len(v) for v in counts], "active": [int(v.sum()) for v in counts],
            "order_ms": [a.elapsed_time(b) for a, b in zip(events, events[1:] + [end])],
            "ledger": ledger.report(), "measurement": "CUDA elapsed on original loop, first production batch"}


@torch.no_grad()
def run(out):
    out.mkdir(parents=True, exist_ok=True)
    pr, s0, nets, identity = scene_state("B_SPH")
    response = O.RS.LearnK(s0.pl.dom, nets[O.SEED])
    report = {"revision": C.git_head(), "protocol_sha256": C.sha_file(HERE / "protocol.json"),
              "checkpoint": identity, "env": C.env_record(), "settings": C.protocol()["workloads"]["W_O"]}
    maps, sha = archived_maps("B_SPH")
    report["archived_map_sha256"] = sha
    ctx, irr, config = make_frame(s0, maps, "V1")
    seed = PROTOCOL["camera_seed"]
    report["warm_camera_side"] = measure(lambda: WA.camera(s0, ctx, "V1", config, seed, response, irr, True), O.sync, 6)
    report["warm_camera_frame"] = measure(lambda: WA.frame(s0, ctx, "V1", config, seed, response, irr, True), O.sync, 6)
    report["orders"] = [order_profile(pr, s0, response, source) for source in ("light", "bounce")]
    C.jdump(report, out / "baseline.json")
    _, e1 = O.scene("E1_COL")
    torch.cuda.reset_peak_memory_stats()
    basis, report["cold_basis_ms"] = WA.map_time(lambda: SourceBasis(pr, s0, nets[O.SEED], e1.name))
    report["basis_memory"] = {"persistent_bytes": basis.resident_bytes, **C.mem()}
    O.SC.activate(e1)
    maps_e1 = basis.apply(e1, nets[O.SEED])
    archive, report["e1_archive_sha256"] = archived_maps(e1.name)
    report["e1_map_equivalence"] = {key: compare([archive[key]], v, exact=True) for key, v in maps_e1.items()}
    ctx1, _, cfg = make_frame(e1, maps_e1)
    k1 = O.RS.LearnK(e1.pl.dom, nets[O.SEED])
    report["warm_fixed_support_map"] = measure(lambda: basis.apply(e1, nets[O.SEED]), O.sync)
    report["warm_fixed_support_update"] = measure(
        lambda: WA.frame(e1, ctx1, "V0", cfg, seed, k1, O.irr(basis.apply(e1, nets[O.SEED]), O.ARM_MAP), True), O.sync, 4)
    C.jdump(report, out / "baseline.json")
    _, e2 = O.scene("E2_MOV")
    del basis
    torch.cuda.reset_peak_memory_stats()
    (moved, ledgers), report["moved_receiver_map_ms"] = WA.map_time(lambda: direct_maps(pr, e2, nets, e2.name))
    report["moved_memory"] = C.mem()
    ctx2, irr2, cfg = make_frame(e2, moved)
    k2 = O.RS.LearnK(e2.pl.dom, nets[O.SEED])
    _, report["moved_frame_ms"] = WA.map_time(lambda: WA.frame(e2, ctx2, "V0", cfg, seed, k2, irr2, True))
    report["moved_update_ms"] = report["moved_receiver_map_ms"] + report["moved_frame_ms"]
    report["moved_ledgers"] = ledgers
    archived, _ = archived_maps(e2.name)
    report["moved_map_equivalence"] = {key: compare([archived[key]], v, exact=True) for key, v in moved.items()}
    report["authenticated"] = all(row["pass"] for group in ("e1_map_equivalence", "moved_map_equivalence") for row in report[group].values())
    C.jdump(report, out / "baseline.json")
    print("Stage 0", "PASS" if report["authenticated"] else "CHECK", flush=True)
    return report["authenticated"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    ok = run(parser.parse_args().output.resolve())
    C.flush_profiler()
    os._exit(0 if ok else 1)
