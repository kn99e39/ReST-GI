"""WL140 Global-generator training on one mesh scene (a frozen protocol names the scene and every setting).

    python scene_train.py <protocol.json> [--probe STEPS] [--out DIR] [--set key=value ...] [--stop STEP] [--initial CHECKPOINT]

The intrinsic responses are fixed (the operators of the scene's layout, materials.py). Records are built online from
the scene's own configuration: every visit traces a fresh source state and a fresh physical target Yg = b_3 + ... +
b_(D-2) on the state layout, so no target is stored and every visit sees independent noise. Validation records use
fixed seeds and more launches; the checkpoint with the lowest validation loss is the selected generator. An
interrupted run continues from its last checkpoint (same visit order, patch draws and schedule).

training.normaliser (default "target", Eq. 20: the frozen protocols) is what the squared error is divided by
(global_training.NORMALISERS), in the training and in the validation; training.floor (default 0.05) the
share of the mean patch in it. training.select (default "loss") is the validation number that selects the generator;
"patch_l2", the relative L2 of the flux per patch, does not depend on the normaliser. training.every_patch (default false) adds the
comparison of all patches per direction bin to every step (global_training.train), training.places (default false) with it that per place node
of the patches; training.by_light (default false) counts every patch by its light, training.shares (default null, [bright, turns]) then takes the patches
that hold the share `bright` of the light in every step and the others in turn. The validation is then from these sums too, over all patches.
training.generator (default {}) holds arguments of GlobalGenerator, for example {"octaves": 10, "by_place": true}.

--stop STEP ends the training after the validation at STEP, on the schedule of the full length (a control that is only
followed that far); its last weights are the final generator of that arm.

The initial weights follow training.seed (since WL140A; WL140's trainings drew them from an unseeded generator, their seed names the patch
draws only). --initial CHECKPOINT starts from the weights of that file: a pair with a run whose weights were not seeded.

--records DIR (atlas protocols) keeps the traced states of every record there, by seed: trainings that differ in something else than
their packets (a pair with two normalisers) then read the same records, and each is traced once.
"""

import argparse
import json
import math
import os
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


def claimed(path):
    """True: this process is to make the file, and has left a note beside it that says so. False: the file is there, after waiting for the process that made it."""
    lock = path.with_suffix(".lock")
    while not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(lock, "x", encoding="utf8") as f:
                f.write(str(os.getpid()))
        except FileExistsError:
            try:
                gone = not Path(f"/proc/{int(lock.read_text(encoding='utf8'))}").exists() and Path("/proc").exists()
            except (ValueError, OSError):                               # being written, or just released
                gone = False
            if gone:                                                    # its process ended without the file
                lock.unlink(missing_ok=True)
            else:
                time.sleep(1)
            continue
        if not path.exists():
            return True
        lock.unlink(missing_ok=True)
    return False


class KeptRecords:
    """An OnlineRecords of one configuration whose traced states wait in a folder for other trainings with the same seeds. The relations
    are not kept: every reader has them (relations: {index: layout_relations}). Several processes can share the folder: each record is traced by one of them."""

    def __init__(self, source, folder, layout, relations):
        self.source, self.folder, self.layout, self.relations = source, Path(folder), layout, relations

    def __len__(self):
        return len(self.source)

    def load(self, index, visit, device="cuda"):
        from coflo.training.global_training import Record
        src = self.source
        what = dict(seed=src.seed, index=index, visit=visit, launches=src.launches, packets=src.packets, depth=src.depth, floor=src.floor,
                    sizes=self.layout.sizes().tolist(), **({} if src.population is None else dict(population=src.population)))
        path = self.folder / f"record_{src.seed}_{index}_{visit + 1}.pt"
        if not claimed(path):
            t0 = time.time()
            d = torch.load(path, map_location="cpu", weights_only=False)
            if d.pop("what") != what:
                raise SystemExit(f"{path} is a record of other settings")
            if self.layout.storage != "host":       # a target that was traced into host memory stays there (BMW27: 9 GB)
                d["target"] = [b.to(device) for b in d["target"]]
            geo, spatial = self.relations[index]
            d["info"]["seconds"] = dict(read=time.time() - t0)
            return Record(dict(d, layout=self.layout, spatial=spatial, geometry=geo.raw()), device)
        record = src.load(index, visit, device)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        more = {} if record.boundary is None else dict(boundary={k: v.cpu() if torch.is_tensor(v) else v for k, v in record.boundary.items() if k != "row"})
        torch.save(dict(what=what, moments=record.moments.cpu(), target=[b.cpu() for b in record.target], unit=record.unit, den=record.den.cpu(),
                        base=record.base.cpu(), info=record.info, **more), tmp)
        tmp.replace(path)
        path.with_suffix(".lock").unlink(missing_ok=True)
        return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--probe", type=int, default=None, help="train this many steps (or, negative, this many records) and one validation; writes nothing but a log")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arm", default=None, help="operator arm of a protocol that names several")
    ap.add_argument("--set", nargs="*", default=[], help="key=value (JSON values) in place of single training settings (development, controls)")
    ap.add_argument("--stop", type=int, default=None, help="end after the validation at this step, on the schedule of the full length")
    ap.add_argument("--initial", default=None, help="checkpoint whose weights the training starts from; without it they follow training.seed")
    ap.add_argument("--records", default=None, help="folder that keeps the traced states of the records for other trainings with the same seeds")
    ap.add_argument("--trace-only", action="store_true",
                    help="trace the records that this training reads into --records, those that are not there yet, and stop: beside a training or before it")
    ap.add_argument("--setup-only", action="store_true",
                    help="development: build one record and initialise the output scale (forward passes), no training step")
    a = ap.parse_args()
    import scenes
    P = scenes.protocol(a.protocol)
    if a.arm:
        P["arm"] = a.arm
    T = P["training"]
    for pair in a.set:
        key, value = pair.split("=", 1)
        if key not in T:
            raise SystemExit(f"{key} is not a training setting of {a.protocol}")
        try:
            T[key] = json.loads(value)
        except json.JSONDecodeError:
            T[key] = value
    out = Path(a.out) if a.out else ROOT / P["out"]
    out.mkdir(parents=True, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import materials as M
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.training import global_training as GT
    from coflo.transport.generator import GlobalGenerator
    from coflo.transport.operator import LayoutSpatial

    name, arm, depth = P["scene"], P["arm"], P["depth"]
    tag = f"{name}_{arm}"
    final = out / f"{tag}_generator_final.pt"
    if a.probe is None and not (a.setup_only or a.trace_only) and final.exists():
        print(f"skip training {tag}: exists", flush=True)
        return
    logf = open(out / (f"{tag}_train_setup.log" if a.setup_only else f"{tag}_trace.log" if a.trace_only else f"{tag}_train_probe.log" if a.probe else f"{tag}_train.log"),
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
    adapter = scenes.adapter(P, mi)
    car = scenes.kept_carrier(P, adapter, lambda: SurfaceCarrier(adapter.specs, device="cuda"))
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm=arm, compilers=M.load_compilers() if arm == "family" else None,
                            log=lambda s: None)
    layout = mats.layout(P["patch_size"], scenes.layout_file(P, out / f"{tag}_layout.pt"))
    layout.storage = P.get("storage")
    ops = mats.operators(layout, LayoutSpatial(layout, mats.group_scale, per_node=4, seed=1), P["layout_rule"]["per_node"],
                         P["seeds"]["operators"], host=P.get("storage") == "host")
    frame = frame_of(car)
    relations = None                                # atlas protocols: traced once per scene, shared by training and validation
    if P.get("mesh"):
        geo = scenes.patch_geometry(P, adapter, car, mats, ops, frame, T.get("generator", {}).get("sight"))
        relations = {0: (geo, LayoutSpatial(layout, mats.group_scale, per_node=64, seed=T["record_seed"] + 502))}
    configure = lambda index: (adapter, car, mats.group_scale)
    source = lambda launches, seed: GT.OnlineRecords(configure, 1, ops, depth, frame, launches=launches, packets=T["packets"],
                                                     seed=seed, relation_rays=P["relation_rays"],
                                                     layout=lambda carrier: layout, features=mats.features, relations=relations,
                                                     static=bool(T.get("static_relations")), floor=T.get("floor", .05), population=T.get("population"),
                                                     boundary=(lambda carrier: mats.border) if len(mats.border) else None)
    normaliser, every_patch, places, by_light = T.get("normaliser", "target"), *(bool(T.get(k, False)) for k in ("every_patch", "places", "by_light"))
    evaluate = (lambda m, r: GT.evaluate_bins(m, r, ops, normaliser, places, by_light)) if every_patch else (lambda m, r: GT.evaluate(m, r, ops, normaliser=normaliser))
    if T["steps_per_record"] == "one_pass":         # one pass over the scene's patches per record
        T["steps_per_record"] = math.ceil(car.NP / T["chunk"])
    if a.probe is not None and a.probe < 0:         # --probe -N: N records
        a.probe = -a.probe * T["steps_per_record"]
    if a.probe is None and not a.setup_only and T.get("budget"):
        T["steps"] = budget_steps(T, out / f"{P['scene']}_{P['arm']}")
    src, vsrc = source(T["launches"], T["record_seed"]), source(T["validation_launches"], T["validation_seed"])
    if a.records:
        if relations is None:
            raise SystemExit("--records needs relations that all trainings of the scene share (a protocol with \"mesh\")")
        src, vsrc = (KeptRecords(x, a.records, layout, relations) for x in (src, vsrc))
    if a.trace_only:
        if not a.records:
            raise SystemExit("--trace-only needs --records")
        for x, visit in [(src, -1), (vsrc, 0), *((src, v) for v in range(math.ceil(T["steps"] / T["steps_per_record"])))]:
            t0 = time.time()
            info = x.load(0, visit).info
            GT.release_device_memory()
            log(dict(event="record", seed=x.source.seed, visit=visit, seconds=time.time() - t0, traced="read" not in info["seconds"], peak_process_gpu_gb=watch.take(),
                     host_peak_gb=host_peak_gb()))
        return
    torch.manual_seed(T["seed"])                    # the generator's initial weights
    model = GlobalGenerator(**T.get("generator", {}))
    if a.initial:
        model.load_state_dict(torch.load(a.initial, map_location="cpu", weights_only=False)["state"])
    last = out / f"{tag}_generator_last.ckpt"
    resuming = a.probe is None and not a.setup_only and last.exists()
    meta = dict(protocol=P.get("name"), scene=name, arm=arm, depth=depth, frame=frame, seed=T["seed"], patches=car.NP, **(dict(initial=a.initial) if a.initial else {}))
    if a.set or P.get("mesh"):
        meta["training"] = {k: v for k, v in T.items() if isinstance(v, (int, float, bool)) or k in ("normaliser", "select", "steps_per_record", "generator")}
    if not resuming and not bool(model.scale_ready):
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
                 lr=T["lr"], lr_final=T["lr_final"], warmup=min(T["warmup"], a.probe), clip=T["clip"], normaliser=normaliser, every_patch=every_patch, places=places, by_light=by_light, shares=T.get("shares"),
                 log=lambda h: log(dict(h, mem_gb=round(torch.cuda.memory_allocated() / 1e9, 2))))
        t1 = time.time()
        r = vsrc.load(0, 0)
        log(dict(event="probe", steps=a.probe, seconds=t1 - t0, validation=evaluate(model, r),
                 validation_seconds=time.time() - t1, peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                 peak_process_gpu_gb=watch.take(), host_peak_gb=host_peak_gb()))
        return
    if not resuming:
        GT.save(model, out / f"{tag}_generator_scale_only.pt", dict(meta, step=0, arm="scale_only"))
    select = T.get("select", "loss")
    best, history_val, selected = {select: float("inf"), "step": 0}, [], {}

    kept = []

    def validation_record():
        """Traced once: its seeds are the same at every validation. The target waits in host memory."""
        if not kept:
            kept.append(vsrc.load(0, 0).keep_on_host())
            GT.release_device_memory()
        return kept[0]

    def on_checkpoint(m, step):
        t_v = time.time()
        GT.release_device_memory()
        res = evaluate(m, validation_record())
        GT.release_device_memory()
        entry = dict(event="validation", step=step, mean_loss=res["loss"], record=res, seconds=time.time() - t_v,
                     peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        history_val.append(entry)
        log(entry)
        if res[select] < best[select]:
            best.update({select: res[select], "step": step})
            selected["state"] = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
            GT.save(m, out / f"{tag}_generator.pt", dict(meta, step=step, arm="trained", selected_on="validation",
                                                        **{f"validation_{select}": res[select]}))

    def restore(st):
        best.update(st["best"])
        history_val[:] = st["history_val"]
        if st["selected"] is not None:
            selected["state"] = st["selected"]
            sel = GlobalGenerator(**model.config)
            sel.load_state_dict(st["selected"])
            GT.save(sel, out / f"{tag}_generator.pt", dict(meta, step=best["step"], arm="trained", selected_on="validation",
                                                          **{f"validation_{select}": best[select]}))

    validation_record()                             # before a training record is on the device: the peak of tracing one record alone
    t0 = time.time()
    hist = GT.train(model, src, ops, steps=T["steps"], seed=T["seed"], chunk=T["chunk"], steps_per_record=T["steps_per_record"],
                    lr=T["lr"], lr_final=T["lr_final"], warmup=T["warmup"], clip=T["clip"], log=log, checkpoint=last,
                    checkpoint_every=T["validation_every"], meta=meta, on_checkpoint=on_checkpoint,
                    checkpoint_state=lambda: dict(best=dict(best), history_val=list(history_val), selected=selected.get("state")),
                    resume=resuming, on_resume=restore, normaliser=normaliser, every_patch=every_patch, places=places, by_light=by_light, shares=T.get("shares"),
                    stop_after_checkpoint=None if a.stop is None else lambda step: step >= a.stop)
    seconds, reached = time.time() - t0, hist[-1]["step"] + 1
    GT.save(model, final, dict(meta, step=reached, arm="trained_final"))
    json.dump(dict(scene=name, arm=arm, history=hist, validation=history_val, selected=best, seconds_this_process=seconds,
                   parameters=sum(p.numel() for p in model.parameters()), peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_process_gpu_gb=watch.take(), host_peak_gb=host_peak_gb(), steps=reached,
                   gpu=torch.cuda.get_device_name(), torch=torch.__version__),
              open(out / f"{tag}_history.json", "w"))
    log(dict(event="done", seconds=seconds, selected=best))


if __name__ == "__main__":
    main()
