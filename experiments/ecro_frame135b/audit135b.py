"""Focused attribution of the existing S continuation and frame boundaries."""

import argparse
import os
from pathlib import Path
import sys

import torch

from scope135b import CA, C, NSYS, O, Resident, SEED, Stages, W, WA, annotate, clock, execution, frame, settings, step


def audit(out):
    r, setup = clock(lambda: Resident("B_SPH", ["V0"]))
    stages = Stages()
    annotate(stages)
    stages.add(WA.frame, "S_full_frame", {"native, _ =": "native_room_call", "room, _, _ =": "room_first_call",
                                         "excursion =": "camera_call", "high =": "host_compose"})
    stages.add(W.walk_pt86, "exterior_walk", {"si = scene.ray_intersect": "exterior_intersect", "dsn, emw": "exterior_visibility",
                                               "bs, bw =": "exterior_bsdf", "sampler.schedule_state": "exterior_backend_eval",
                                               "if not dr.any": "exterior_active_test", "out = np.stack": "exterior_unpack"})
    stages.add(CA.continuation, "continuation", {"cls, face, u, v, p, lidx =": "receiver_hit", "n_dom +=": "receiver_counts",
                                                  "o_np =": "native_input_stage", "L, cdj =": "native_walk_call",
                                                  "Ln[s:s + batch]": "native_return_stage"})
    stages.add(W.render_n_split, "native_room", {"acc += np.array": "native_room_output"})
    stages.add(CA.opt_readout_ml, "room_first", {"res_ =": "room_first_output"})
    table = {}
    for budget in ("uniform_1", "historical"):
        cfg = settings(r, "V0", budget)
        for full in (False, True):
            fn = lambda: frame(r, "S", "V0", cfg, full)
            fn()
            scope = "complete" if full else "camera"
            _, table[f"{budget}/{scope}/S/annotated"] = clock(fn, f"{budget}/{scope}/S/annotated", stages)
        ctx, irr, _ = r.context["V0"]
        with execution("S"):
            native = lambda: W.render_n_split(ctx, cfg["spp_n"], SEED, chunk=O.R.chunk_for(cfg["res"], O.R.N_CHUNK))
            room = lambda: CA.opt_readout_ml(r.scene.pl, "V0", cfg["res"], {O.ARM_MAP: irr}, cfg["opt_spp1"], cfg["opt_spp2"], SEED+1)
            for label, work in (("native_room", native), ("room_first", room)):
                work()
                table[f"{budget}/{label}_separate"] = [clock(work)[1] for _ in range(3)]
    C.jdump({"rows": table, "setup": setup, "pid": os.getpid(), "identity": r.identity, "inventory": stages.inventory,
             "backend": {"torch": torch.__version__, "mitsuba": W.mi.__version__, "drjit": W.dr.__version__,
                         "producer_device_query": hasattr(W.F, "__dlpack_device__"), "loop_record": W.dr.flag(W.dr.JitFlag.LoopRecord)}}, out)


def capture(raw):
    stem = raw.resolve() / "trace_audit"
    ns = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-memory-usage=true",
          "--force-overwrite=true", "--output", str(stem), sys.executable, "-u", __file__, "run", str(stem.with_suffix(".json"))]
    export = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output", str(stem.with_suffix(".sqlite")),
              str(stem.with_suffix(".nsys-rep"))]
    with (raw / "campaign.jsonl").open("a", encoding="utf-8") as log:
        step(raw, stem.name, ns, log)
        step(raw, "export_audit", export, log, monitoring=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("capture", "run"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.output)
    else:
        with torch.no_grad():
            audit(args.output)
        C.flush_profiler()
        os._exit(0)
