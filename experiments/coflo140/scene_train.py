"""WL140 Global-generator training on one mesh scene (a frozen protocol names the scene and every setting).

    python scene_train.py <protocol.json> [--probe STEPS]

The intrinsic responses are fixed (the operators of the scene's layout, materials.py). Records are built online from
the scene's own configuration: every visit traces a fresh source state and a fresh physical target Yg = b_3 + ... +
b_(D-2) on the state layout, so no target is stored and every visit sees independent noise. Validation records use
fixed seeds and more launches; the checkpoint with the lowest validation loss is the selected generator. An
interrupted run continues from its last checkpoint (same visit order, patch draws and schedule).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def frame_of(car):
    n = car.NP
    pts, _, _ = car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"),
                         torch.full((n, 4), .5, dtype=torch.float64, device="cuda"))
    lo, hi = pts.min(0).values, pts.max(0).values
    return (((lo + hi) / 2).tolist(), float((hi - lo).max() / 2))


def budget_steps(T, stem):
    """Training steps from the protocol's declared wall-clock budget and the timings of its discarded probe (written
    once, so a resumed run keeps the number): steps = floor(budget / seconds per step), where a step's seconds are
    the probe's (records included) plus a validation's share; rounded down to whole validation intervals and held
    inside [min_steps, max_steps]."""
    kept = Path(f"{stem}_training_steps.json")
    if kept.exists():
        return json.loads(kept.read_text(encoding="utf8"))["steps"]
    B, every = T["budget"], T["validation_every"]
    probe = [json.loads(line) for line in Path(f"{stem}_train_probe.log").read_text(encoding="utf8").splitlines() if line.strip()]
    probe = [e for e in probe if e.get("event") == "probe"][-1]
    per_step = probe["seconds"] / probe["steps"] + probe["validation_seconds"] / every
    steps = int(B["hours"] * 3600 / per_step) // every * every
    steps = max(B["min_steps"], min(B["max_steps"], steps))
    kept.write_text(json.dumps(dict(steps=steps, seconds_per_step=per_step, probe=probe, budget=B), indent=1), encoding="utf8")
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--probe", type=int, default=None, help="train this many steps (or, negative, this many records) and one validation; writes nothing but a log")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arm", default=None, help="operator arm of a protocol that names several")
    ap.add_argument("--setup-only", action="store_true",
                    help="development: build one record and initialise the output scale (forward passes), no training step")
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    if isinstance(P["layout_rule"], str):
        P["layout_rule"] = json.loads((HERE / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    if a.arm:
        P["arm"] = a.arm
    T = P["training"]
    out = Path(a.out) if a.out else ROOT / P["out"]
    out.mkdir(parents=True, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import materials as M
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.training import global_training as GT
    from coflo.transport.generator import GlobalGenerator
    from coflo.transport.operator import LayoutSpatial

    name, arm, depth = P["scene"], P["arm"], P["depth"]
    tag = f"{name}_{arm}"
    final = out / f"{tag}_generator_final.pt"
    if a.probe is None and not a.setup_only and final.exists():
        print(f"skip training {tag}: exists", flush=True)
        return
    logf = open(out / (f"{tag}_train_setup.log" if a.setup_only else f"{tag}_train_probe.log" if a.probe else f"{tag}_train.log"),
                "a", encoding="utf8")

    def log(entry):
        line = json.dumps(entry, default=str)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    from scene_run import GpuWatch, host_peak_gb
    watch = GpuWatch()
    torch.cuda.reset_peak_memory_stats()
    t_setup = time.time()
    scene = scenes.load(name, mi)
    adapter = MeshSceneAdapter(scene, P["patch_size"], back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=dict(partition="grid"))
    car = SurfaceCarrier(adapter.specs, device="cuda")
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm=arm, compilers=M.load_compilers() if arm == "family" else None,
                            log=lambda s: None)
    layout = mats.layout(P["patch_size"], out / f"{tag}_layout.pt")
    layout.storage = P.get("storage")
    ops = mats.operators(layout, LayoutSpatial(layout, mats.group_scale, per_node=4, seed=1), P["layout_rule"]["per_node"],
                         P["seeds"]["operators"], host=P.get("storage") == "host")
    frame = frame_of(car)
    configure = lambda index: (adapter, car, mats.group_scale)
    source = lambda launches, seed: GT.OnlineRecords(configure, 1, ops, depth, frame, launches=launches, packets=T["packets"],
                                                     seed=seed, relation_rays=P["relation_rays"],
                                                     layout=lambda carrier: layout, features=mats.features,
                                                     static=bool(T.get("static_relations")))
    if T["steps_per_record"] == "one_pass":         # one pass over the scene's patches per record
        T["steps_per_record"] = math.ceil(car.NP / T["chunk"])
    if a.probe is not None and a.probe < 0:         # --probe -N: N records
        a.probe = -a.probe * T["steps_per_record"]
    if a.probe is None and not a.setup_only and "budget" in T:
        T["steps"] = budget_steps(T, out / f"{P['scene']}_{P['arm']}")
    src, vsrc = source(T["launches"], T["record_seed"]), source(T["validation_launches"], T["validation_seed"])
    model = GlobalGenerator()
    last = out / f"{tag}_generator_last.ckpt"
    resuming = a.probe is None and not a.setup_only and last.exists()
    meta = dict(protocol=P.get("name"), scene=name, arm=arm, depth=depth, frame=frame, seed=T["seed"], patches=car.NP)
    if not resuming:
        t0 = time.time()
        first = src.load(0, -1)
        GT.initialise_scale(model.cuda(), first, ops)
        log(dict(event="scale_initialised", seconds=time.time() - t0, record=first.info, setup_seconds=t0 - t_setup,
                 peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
        del first
        GT.release_device_memory()
    if a.setup_only:
        log(dict(event="setup_only", peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), peak_process_gpu_gb=watch.take(),
                 host_peak_gb=host_peak_gb()))
        return
    if a.probe:
        t0 = time.time()
        GT.train(model, src, ops, steps=a.probe, seed=T["seed"], chunk=T["chunk"], steps_per_record=T["steps_per_record"],
                 lr=T["lr"], lr_final=T["lr_final"], warmup=min(T["warmup"], a.probe), clip=T["clip"],
                 log=lambda h: log(dict(h, mem_gb=round(torch.cuda.memory_allocated() / 1e9, 2))))
        t1 = time.time()
        r = vsrc.load(0, 0)
        log(dict(event="probe", steps=a.probe, seconds=t1 - t0, validation=GT.evaluate(model, r, ops),
                 validation_seconds=time.time() - t1, peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                 peak_process_gpu_gb=watch.take(), host_peak_gb=host_peak_gb()))
        return
    if not resuming:
        GT.save(model, out / f"{tag}_generator_scale_only.pt", dict(meta, step=0, arm="scale_only"))
    best, history_val, selected = dict(loss=float("inf"), step=0), [], {}

    def on_checkpoint(m, step):
        t_v = time.time()
        GT.release_device_memory()
        r = vsrc.load(0, 0)
        res = GT.evaluate(m, r, ops)
        del r
        GT.release_device_memory()
        entry = dict(event="validation", step=step, mean_loss=res["loss"], record=res, seconds=time.time() - t_v,
                     peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        history_val.append(entry)
        log(entry)
        if res["loss"] < best["loss"]:
            best.update(loss=res["loss"], step=step)
            selected["state"] = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
            GT.save(m, out / f"{tag}_generator.pt", dict(meta, step=step, arm="trained", selected_on="validation",
                                                        validation_loss=res["loss"]))

    def restore(st):
        best.update(st["best"])
        history_val[:] = st["history_val"]
        if st["selected"] is not None:
            selected["state"] = st["selected"]
            sel = GlobalGenerator(**model.config)
            sel.load_state_dict(st["selected"])
            GT.save(sel, out / f"{tag}_generator.pt", dict(meta, step=best["step"], arm="trained", selected_on="validation",
                                                          validation_loss=best["loss"]))

    t0 = time.time()
    hist = GT.train(model, src, ops, steps=T["steps"], seed=T["seed"], chunk=T["chunk"], steps_per_record=T["steps_per_record"],
                    lr=T["lr"], lr_final=T["lr_final"], warmup=T["warmup"], clip=T["clip"], log=log, checkpoint=last,
                    checkpoint_every=T["validation_every"], meta=meta, on_checkpoint=on_checkpoint,
                    checkpoint_state=lambda: dict(best=dict(best), history_val=list(history_val), selected=selected.get("state")),
                    resume=resuming, on_resume=restore)
    seconds = time.time() - t0
    GT.save(model, final, dict(meta, step=T["steps"], arm="trained_final"))
    json.dump(dict(scene=name, arm=arm, history=hist, validation=history_val, selected=best, seconds_this_process=seconds,
                   parameters=sum(p.numel() for p in model.parameters()), peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_process_gpu_gb=watch.take(), host_peak_gb=host_peak_gb(), steps=T["steps"],
                   gpu=torch.cuda.get_device_name(), torch=torch.__version__),
              open(out / f"{tag}_history.json", "w"))
    log(dict(event="done", seconds=seconds, selected=best))


if __name__ == "__main__":
    main()
