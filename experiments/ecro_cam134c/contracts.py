"""Verify exact ordered optical state and RNG on compact changed camera queries."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import sys

import numpy as np
import torch

from measure_camera import O, CA, C, WA, SEED, clock, match, route
from diagnose import digest
from baseline import archived_maps, make_frame, scene_state
from source_basis import with_colours


@contextmanager
def capture():
    output = defaultdict(list)
    original_add = CA.Exits.add

    def trace(frame, event, arg):
        if frame.f_code.co_name == "camera_half":
            return returning
        return None

    def returning(frame, event, arg):
        if event == "return":
            output["rng"].extend(digest([frame.f_locals[key].get_state()]) for key in ("g", "gc"))
        return returning

    def add(self, p, w, tag, sid, length, payload):
        output["exit_stream"].append([tag, len(p), digest([p, w, sid, length, *payload.values()])])
        return original_add(self, p, w, tag, sid, length, payload)

    previous = sys.gettrace()
    CA.Exits.add = add
    try:
        sys.settrace(trace)
        yield output
    finally:
        sys.settrace(previous)
        CA.Exits.add = original_add


def run(out, arm):
    report = {"revision": C.git_head(), "arm": arm, "cases": {}}
    for fixture in ("B_SPH", "E2_MOV", "A_PRISM", "B_RSPH", "E4_TSPH2"):
        rough = fixture == "B_RSPH"
        if rough:
            pr, scene = O.scene(fixture)
            nets, book = O.nets_for(pr, scene)
        else:
            pr, scene, nets, book = scene_state(fixture)
        maps, sha = archived_maps(fixture)
        if fixture == "E4_TSPH2":
            scene = with_colours(scene, [(37, 0, 19)])
            known = C.REPO / "results/exec134b/primary/full/E4_TSPH2_O0.pt"
            maps = torch.load(known, weights_only=True)
            sha = C.sha_file(known)
        O.SC.activate(scene)
        cfg = {"res": 64, "spp_cam": 2}
        outputs, exact = {}, {}
        for tag in ("O_CAM0", arm):
            outputs[tag], exact[tag] = [], []
            for view in ("V0", "V1", "V0"):
                ctx = O.TD.Ctx(scene.cfg(), view, cfg["res"])
                response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
                with route(tag), capture() as observed:
                    value = WA.camera(scene, ctx, view, cfg, SEED + 2, response, O.irr(maps, O.ARM_MAP), not rough)
                outputs[tag].append(value)
                exact[tag].append(observed)
        base = outputs["O_CAM0"]
        test = outputs[arm]
        checks = {"map_sha256": sha, "response": book[O.SEED], "source_state": scene.ident(),
                  "stream_and_rng_exact": exact["O_CAM0"] == exact[arm],
                  "exit_groups": [len(a["exit_stream"]) for a in exact[arm]],
                  "view_changed": not np.array_equal(test[0]["cam"][O.ARM_CAM], test[1]["cam"][O.ARM_CAM]),
                  "pair": [match([a], b) for a, b in zip(base, test)]}
        if fixture == "E4_TSPH2":
            checks["zero_green_maps"] = all(not bool(v[..., 1].any()) for v in maps.values())
            checks["zero_green_camera"] = all(not bool(v["cam"][O.ARM_CAM][..., 1].any()) for v in test)
        report["cases"][fixture] = checks
        C.jdump(report, out)
        print(fixture, checks["stream_and_rng_exact"], checks["exit_groups"], flush=True)
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("arm")
    a = p.parse_args()
    with torch.no_grad():
        run(a.out, a.arm)
    C.flush_profiler()
    os._exit(0)
