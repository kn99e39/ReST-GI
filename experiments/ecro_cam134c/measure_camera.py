"""Matched retained camera and full frame benchmarks on authenticated resident maps."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_diag134a"))
from diagnose import Stages, clock, mark, C, O, WA, NEW134, compare
from baseline import archived_maps, make_frame, scene_state
from campaign import NSYS, step

P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
CA, W = O.CA, O.W
SEED = NEW134["camera_seed"]


@contextmanager
def route(name):
    if name == "O_CAM0":
        yield
    else:
        from candidate import execution

        with execution(name):
            yield


class Resident:
    def __init__(self, fixture, views):
        if fixture == "B_RSPH":
            pr, self.scene = O.scene(fixture)
            nets, hashes = O.nets_for(pr, self.scene)
        else:
            pr, self.scene, nets, hashes = scene_state(fixture)
            assert hashes[O.SEED]["sha256"] == P["checkpoint_sha256"]
        maps, sha = archived_maps(fixture)
        self.context = {}
        self.model = O.RS.LearnK(self.scene.pl.dom, nets[O.SEED])
        for view in views:
            self.context[view] = make_frame(self.scene, maps, view)
        self.identity = {"scene": self.scene.ident(), "maps_sha256": sha, "checkpoint": hashes[O.SEED],
                         "settings": self.context[views[0]][2], "seed": SEED}

    def run(self, arm, view, spp, full=False):
        ctx, irr, config = self.context[view]
        settings = {**config, "spp_cam": spp}
        with route(arm):
            if self.scene.pl.dom.alpha == 0:
                fn = WA.frame if full else WA.camera
                return fn(self.scene, ctx, view, settings, SEED if full else SEED + 2, self.model, irr, True)
            assert not full
            return WA.camera(self.scene, ctx, view, settings, SEED + 2, self.model, irr, False)

    def stages(self, view):
        ctx, irr, config = self.context[view]
        res = config["res"]
        return {"native_room": lambda: W.render_n_split(ctx, config["spp_n"], SEED, chunk=O.R.chunk_for(res, O.R.N_CHUNK)),
                "receiver_room_first": lambda: CA.opt_readout_ml(self.scene.pl, view, res, {O.ARM_MAP: irr},
                                                               config["opt_spp1"], config["opt_spp2"], SEED + 1)}


@contextmanager
def tally():
    original = CA.Exits.add
    groups = []

    def add(self, position, direction, tag, sid, plen, throughput):
        if tag == 0 or not groups:
            groups.append([])
        groups[-1].append([tag, position.shape[0]])
        return original(self, position, direction, tag, sid, plen, throughput)

    CA.Exits.add = add
    try:
        yield groups
    finally:
        CA.Exits.add = original


def workload(r, arm, view, spp):
    with tally() as rows:
        result = r.run(arm, view, spp)
    return {"entry_rows": sum(g[0][1] for g in rows), "orders": rows,
            "interior_rows": sum(x[1] for g in rows for x in g[1:]), "exits": result["diag"]["exits"],
            "invocations": result["invocations"], "reuse": result["reuse"],
            "truncated": result["truncated"], "diagnostics": result["diag"]}


def arrays(value):
    if "optical_HIGH" in value:
        return value
    return {"emit": value["emit"], "camera_tagged": value["cam"][O.ARM_CAM], "coverage": value["cover"],
            "distance": value["t0_len"], "room_fraction": value["t0_room_frac"],
            "truncated": np.asarray(value["truncated"][O.ARM_CAM]),
            "class_agreement": np.asarray(value["diag"]["class_agree_torch_drjit"])}


def match(replays, result):
    refs = [arrays(x) for x in replays]
    return {key: compare([x[key] for x in refs], val, fp64=val.dtype == np.float64) for key, val in arrays(result).items()}


def measure(out, arms, mode):
    out.mkdir(parents=True, exist_ok=True)
    report = {"revision": C.git_head(), "environment": C.env_record({"mitsuba": str(getattr(W.mi, "__version__", "unknown")),
              "drjit": str(getattr(W.dr, "__version__", "unknown"))}), "protocol": C.sha_file(HERE / "protocol.json"), "cases": {}}
    cases = [("B_SPH", "V0", P["operating_points"], True)]
    if mode == "screen":
        cases = [("B_SPH", "V0", [4, 32], False), ("A_PRISM", "V0", [8], False)]
    if mode == "full_screen":
        cases = [("B_SPH", "V0", [32], True)]
    if mode == "held":
        cases = [("B_SPH", "V0", [32], True), ("B_SPH", "V1", [32], True), ("E2_MOV", "V0", [32], True),
                 ("E1_COL", "V0", [32], True), ("A_PRISM", "V0", [32], True), ("B_RSPH", "V0", [4], False)]
    for fixture, view, points, full in cases:
        r, setup = clock(lambda: Resident(fixture, [view]))
        record = {"identity": r.identity, "setup": setup, "spp": {}}
        report["cases"][fixture + "/" + view] = record
        if full and mode == "baseline":
            value, record["first_complete"] = clock(lambda: r.run("O_CAM0", view, 32, True))
            np.savez_compressed(out / "cold_reference.npz", **arrays(value))
            del value
            record["invariant_stages"] = {k: [clock(fn)[1] for _ in range(3)] for k, fn in r.stages(view).items()}
        if full and mode == "scaling":
            c = arms[-1]
            _, record["first_complete_candidate"] = clock(lambda: r.run(c, view, 32, True))
            record["first_complete_candidate_arm"] = c
        for spp in points:
            row = record["spp"][str(spp)] = {}
            for regime in ("camera", "complete") if full else ("camera",):
                is_full = regime == "complete"
                samples = {a: [] for a in arms}
                for arm in arms:
                    r.run(arm, view, spp, is_full)
                for rep in range(2 if mode in ("screen", "full_screen") else 4):
                    start = rep % len(arms)
                    order = arms[start:] + arms[:start]
                    for arm in order:
                        value, sample = clock(lambda: r.run(arm, view, spp, is_full))
                        samples[arm].append(sample)
                        del value
                refs = [r.run("O_CAM0", view, spp, is_full) for _ in range(2)]
                proof = {}
                for arm in arms:
                    value = r.run(arm, view, spp, is_full)
                    proof[arm] = match(refs, value)
                    if is_full and spp == 32:
                        np.savez_compressed(out / f"{fixture}_{view}_{arm}.npz", **arrays(value))
                row[regime] = {"samples": samples, "parity": proof}
            row["workload"] = {arm: workload(r, arm, view, spp) for arm in arms}
            C.jdump(report, out / "measurements.json")
            print(fixture, view, spp, [(k, v['entry_rows'], v['exits']) for k, v in row['workload'].items()], flush=True)
    report["complete"] = True
    C.jdump(report, out / "measurements.json")


def trace(out, arms):
    r = Resident("B_SPH", ["V0"])
    stages = Stages()
    stages.add(CA.cam_chunks, "camera_rays", {})
    stages.add(CA.room_opt, "receiver_lookup", {})
    stages.add(CA.S.bin_index, "original_receiver_address", {})
    stages.add(CA.SC.first_hit_ml, "current_first_hit", {})
    stages.add(CA.opt_readout_ml, "room_first", {})
    stages.add(W.render_n_split, "native_room", {})
    if len(arms) > 1:
        from candidate import annotate

        annotate(stages)
    rows = {}
    for spp in P["operating_points"]:
        for arm in arms:
            r.run(arm, "V0", spp)
            for tag, annotations in (("plain", None), ("annotated", stages)):
                _, stats = clock(lambda: r.run(arm, "V0", spp), f"{arm}/{spp}/{tag}", annotations)
                rows[f"{arm}/{spp}/{tag}"] = stats
        print("traced", spp, flush=True)
    for name, fn in r.stages("V0").items():
        for arm in arms:
            if name == "native_room" and arm != arms[0]:
                continue
            with route(arm):
                _, rows[f"{name}_{arm}"] = clock(fn, f"{name}_{arm}/32/annotated", stages)
    C.jdump({"identity": r.identity, "rows": rows, "inventory": stages.inventory}, out)


def capture(out, label, arms):
    out.mkdir(parents=True, exist_ok=True)
    stem = out.resolve() / f"trace_{label}"
    app = [sys.executable, "-u", __file__, "trace", str(stem.with_suffix(".json")), *arms]
    profile = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=true",
               "--force-overwrite=true", "--output", str(stem), *app]
    export = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output", str(stem.with_suffix(".sqlite")),
              str(stem.with_suffix(".nsys-rep"))]
    with (out / "campaign.jsonl").open("a", encoding="utf-8") as stream:
        step(out, stem.name, profile, stream)
        step(out, "export_" + label, export, stream, monitoring=False)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("baseline", "scaling", "screen", "full_screen", "held", "trace", "capture"))
    cli.add_argument("out", type=Path)
    cli.add_argument("arms", nargs="+")
    a = cli.parse_args()
    if a.mode == "trace":
        trace(a.out, a.arms)
    elif a.mode == "capture":
        capture(a.out, a.arms[0], a.arms[1:])
        return
    else:
        measure(a.out, a.arms, a.mode)
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
