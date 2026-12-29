"""Training of the generator that carries light over a relation (coflo.transport.relation_generator) on one scene of WL140.

    python relation_train.py <protocol.json> --out DIR --tag NAME [--prior descriptor|compiled] [--space 4] [--seed S] [--steps N]
                             [--controls] [--set key=value ...]

<protocol.json> holds the scene's own settings of WL140 (carrier, layout rule, operators, packets) or names what differs from
them (scenes.protocol); the settings of this training are in relation_training.json beside this file, the protocol's entry
"relation_training" and --set replace single ones. Records are built online (fresh source state and target
Yg = b_3 + ... + b_(D-2) per record, relation and responses once per run); a step compares all patches. Validation uses two records
of its own seeds, and errors that are free of their noise (global_training.evaluate_pair). --controls evaluates the untrained
generator and the compiled responses without learning on the same validation records and ends.

Written to DIR: <tag>_generator.pt (last step), <tag>_generator_best.pt (lowest validation number `select`), <tag>_last.ckpt (an interrupted
run continues from it), <tag>_history.json, <tag>.log.
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def configuration(P):
    """Adapter, carrier, materials, layout, spatial weights and operators of a scene protocol (family arm). The lattice sizes of
    the material groups are WL140's decisions (its layout file is read, never rewritten; scenes.layout_file)."""
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import materials as M
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.transport.operator import LayoutSpatial
    adapter = scenes.adapter(P, mi)
    car = scenes.kept_carrier(P, adapter, lambda: SurfaceCarrier(adapter.specs, device="cuda"))
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm="family", compilers=M.load_compilers(), log=lambda s: None)
    name = f"{P['scene']}_family_layout.pt"
    kept = scenes.layout_file(P, ROOT / P["out"] / name)
    if not P.get("frozen_parts"):                               # WL140's own folder: read a copy
        kept = Path(tempfile.mkdtemp()) / name
        shutil.copy(ROOT / P["out"] / name, kept)
    layout = mats.layout(P["patch_size"], kept)
    layout.storage = P.get("storage")
    spatial = LayoutSpatial(layout, mats.group_scale, per_node=P["spatial_per_node"], seed=P["training"]["record_seed"] + 502)
    ops = mats.operators(layout, spatial, P["layout_rule"]["per_node"], P["seeds"]["operators"], host=P.get("storage") == "host")
    return adapter, car, mats, layout, spatial, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--settings", default="relation_training.json")
    ap.add_argument("--set", nargs="*", default=[], help="key=value (JSON values) in place of single settings")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--controls", action="store_true")
    a = ap.parse_args()
    import scenes
    P = scenes.protocol(HERE / a.protocol)
    T = dict(json.loads((HERE / a.settings).read_text(encoding="utf8")), **P.get("relation_training", {}))
    for pair in a.set:
        key, value = pair.split("=", 1)
        if key not in T:
            raise SystemExit(f"{key} is not a setting")
        try:
            T[key] = json.loads(value)
        except json.JSONDecodeError:
            T[key] = value
    if a.seed is not None:
        T["seed"] = a.seed
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"{a.tag}.log", "a", encoding="utf8")
    t_start = time.time()

    def log(entry):
        line = json.dumps(dict(entry, clock=round(time.time() - t_start, 1)), default=str)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    adapter, car, mats, layout, spatial, ops = configuration(P)
    from coflo.training import global_training as GT
    from coflo.transport.cell_relation import Cells
    from coflo.transport.relation_generator import RelationGenerator
    depth = P["depth"]
    cells = lambda carrier: Cells(carrier.NB, T["space"], T["angle"])
    records = lambda launches, seed: GT.CellRecords(lambda i: (adapter, car, mats.group_scale), 1, ops, depth, cells, launches=launches,
                                                    packets=T["packets"], seed=seed, layout=lambda c: layout, static=True,
                                                    relation_rays=T["relation_rays"], spatial_per_node=P["spatial_per_node"], floor=T["floor"], start=T["start"])
    src = records(T["launches"], T["record_seed"])
    val = records(T["validation_launches"], T["validation_seed"])
    t = time.time()
    geo = src._geometry[0] = val._geometry[0] = src.geometry(0, T["record_seed"] + 500)
    log(dict(event="geometry", scene=P["scene"], patches=car.NP, cells=geo.cells.count, entries=len(geo.relation.value), units=len(geo.response.R),
             relation_gb=geo.relation.nbytes() / 1e9, seconds=time.time() - t))
    pair = [val.load(0, k) for k in range(2)]
    log(dict(event="validation records", info=[r.info for r in pair]))
    evaluate = lambda m: GT.evaluate_pair(m, *pair, kind=T["normaliser"])
    torch.manual_seed(T["seed"])
    make = lambda prior: RelationGenerator(depth=depth, space=T["space"], angle=T["angle"], token=T["token"], prior=prior, reach=T["reach"],
                                           start=T["start"]).cuda()
    controls = {f"untrained {T['prior']}": evaluate(make(T["prior"])), "compiled response, no learning": evaluate(make("compiled"))}
    log(dict(event="controls", **controls))
    if a.controls:
        (out / f"{a.tag}_controls.json").write_text(json.dumps(dict(settings=T, controls=controls, validation=[r.info for r in pair]), indent=1, default=str),
                                                    encoding="utf8")
        return
    torch.manual_seed(T["seed"])
    model = make(T["prior"])
    meta = dict(scene=P["scene"], protocol=a.protocol, settings=T, patches=car.NP, depth=depth)
    select = T["select"]                    # the validation number that selects
    best, curve = {select: float("inf"), "step": 0}, []

    def on_checkpoint(m, step):
        e = evaluate(m)
        curve.append(dict(step=step, **e))
        log(dict(event="validation", step=step, **e))
        if e[select] < best[select]:
            best.update({select: e[select], "step": step})
            GT.save(m, out / f"{a.tag}_generator_best.pt", dict(meta, step=step, validation=e))

    def restore(state):
        best.update(state["best"])
        curve[:] = state["curve"]

    t = time.time()
    torch.cuda.reset_peak_memory_stats()
    last = out / f"{a.tag}_last.ckpt"
    history = GT.train(model, src, ops, steps=T["steps"], seed=T["seed"], chunk=None, steps_per_record=T["steps_per_record"], lr=T["lr"],
                       lr_final=T["lr_final"], warmup=T["warmup"], clip=T["clip"], log=log, checkpoint=last, checkpoint_every=T["validation_every"],
                       meta=meta, on_checkpoint=on_checkpoint, checkpoint_state=lambda: dict(best=dict(best), curve=list(curve)),
                       resume=last.exists(), on_resume=restore, normaliser=T["normaliser"])
    seconds = time.time() - t
    GT.save(model, out / f"{a.tag}_generator.pt", dict(meta, step=T["steps"], validation=curve[-1] if curve else None))
    with torch.no_grad():
        response = model.local(geo)
    albedo = lambda R: [[round(float(v), 4) for v in (r.sum(1) * geo.share).sum(1)] for r in R]
    (out / f"{a.tag}_history.json").write_text(json.dumps(dict(
        meta=meta, controls=controls, validation=curve, best=best, history=history, seconds=seconds, parameters=sum(p.numel() for p in model.parameters()),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9, units=geo.response.units, albedo=dict(learned=albedo(response), compiled=albedo(geo.response.R)),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__), default=str), encoding="utf8")
    log(dict(event="done", seconds=seconds, best=best, peak_gb=torch.cuda.max_memory_allocated() / 1e9))


if __name__ == "__main__":
    main()
