"""Bounded render with the authenticated trained WL132 D01 D3 carrier."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from scope135b import C, clock, execution, replacement
from baseline import compare
from composition import export
from measure135b import rotate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_int132"))
import eval132_d01 as evaluation
import optical_132 as optical

DEVICE_RECORD = replacement(optical.Pipeline.record, (
    ("v.view(res, res, 3).cpu().numpy().astype(np.float32)", "v.view(res, res, 3).to(torch.float32)"),
    ("fx = np.zeros((9, res, res), np.float32)", "fx = torch.zeros((9, res, res), dtype=torch.float32, device=DEV)"),
    ("comps[tag].transpose(2, 0, 1)", "comps[tag].permute(2, 0, 1)"),
))


def hostise(record):
    """Exactly the declared float32 record and existing event labels."""
    return {**record, "frame_xri": export(record["frame_xri"]),
            **{name: {k: export(v) for k, v in record[name].items()}
               for name in ("components", "diagnostic_components")}}


def run(out, checkpoint):
    names = ("original", "S", "SF")
    seeds = evaluation.batch_seeds(evaluation.CFG_IDX["SPH"], 0)
    size = evaluation.FULL["res"]
    (model, basis, fingerprint), loading = clock(lambda: evaluation.load_model(checkpoint, "h2", False, "h2_s13211"))
    assert fingerprint["param_sha_loaded_eq_meta"] is True
    backend, bind = clock(lambda: optical.D.D01Backend(evaluation.config_of("SPH"), res=size))
    h2, transport = clock(lambda: optical.H2State(backend, model, basis))
    pipeline, initialise = clock(lambda: optical.Pipeline(backend, optical.ARMS["D3"], h2=h2,
                                                          n_atoms=65536, optics_seed=seeds["optics"]))
    results = {"revision": C.git_head(), "checkpoint": fingerprint, "learn_k": pipeline.p_K.to_json(),
               "scene": backend.revision(), "seed": seeds, "resolution": size, "forward_atoms": 65536,
               "setup": {"load": loading, "backend": bind, "H2": transport, "optical_build": initialise,
                         "setup_stages": pipeline.timer.rows}, "spp": {}}
    original_record = pipeline.record

    def render(arm, spp, resident=False):
        pipeline.timer = optical.Timer()
        mode = execution("S", standalone=False) if arm in ("S", "SF") else nullcontext({})

        def record(fr, n_spp, seed, res):
            with pipeline.timer("record_output"):
                if arm == "SF":
                    value = DEVICE_RECORD(pipeline, fr, n_spp, seed, res)
                    return value if resident else hostise(value)
                return original_record(fr, n_spp, seed, res)

        with mode as evidence, patch.object(pipeline, "record", record):
            result = pipeline.render(spp, seed=seeds["camera"], res=size, chunk=evaluation.FULL["chunk"])
        return result, evidence, pipeline.timer.rows

    for spp in (1, 4):
        timings = rotate(lambda a: render(a, spp), names)
        original = [render("original", spp)[0] for _ in range(2)]
        matched = {}
        for label in names:
            value, states, stages = render(label, spp)
            parity = {k: compare([a["components"][k] for a in original], v, fp64=False)
                      for k, v in value["components"].items()}
            equivalent = {k: value[k] == original[0][k] for k in ("events", "xri_mapping", "ref_family", "provenance")}
            matched[label] = {"components": parity, "labels": equivalent, "schedule": states, "stages": stages,
                              "cam_diag": value["diagnostics"]["cam"],
                              "XRI": compare([a["frame_xri"] for a in original], value["frame_xri"], fp64=False),
                              "nonzero_tags": sum(int(np.any(v)) for v in value["components"].values())}
        resident, ready = clock(lambda: render("SF", spp, resident=True))
        value = resident[0]
        assert value["frame_xri"].is_cuda and all(x.is_cuda for x in value["components"].values())
        _, materialized = clock(lambda: hostise(value))
        results["spp"][str(spp)] = {"full": timings, "paired": matched, "SF_resident_snapshot": ready,
                                    "SF_materialize_snapshot": materialized, "complete_frame_record_shape": list(value["frame_xri"].shape)}
        results["h2_state_unchanged"] = evaluation.CORE.sha256_state_dict(model.state_dict()) == fingerprint["param_sha256_loaded"]
        C.jdump(results, out)
        print("D3", spp, {k: sum(not r["pass"] for r in x["components"].values()) for k, x in matched.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    with torch.no_grad():
        run(args.out, args.checkpoint)
    C.flush_profiler()
    os._exit(0)
