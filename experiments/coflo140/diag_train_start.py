"""WL140 development diagnostic (no result of the batch): how the Global generator's training starts on a state layout.

    python diag_train_start.py <tree> <protocol.json, relative to the tree's experiments/coflo140> --out DIR
                               [--arm family] [--steps N] [--every K] [--threads T] [--layout-store FILE]

Runs on the CPU (Mitsuba LLVM variant; the package's literal "cuda" devices are redirected), so that it can run
beside a chain step without touching the card. It takes the package and the harness from <tree> (a frozen snapshot)
and writes only to --out.

1. Start decomposition. One training record (the protocol's settings and seeds, visit -1 as in scene_train.py), the
   output scale initialised as in training; then, per patch, the Eq. 20 loss of the untrained model, the loss of a
   zero prediction, the predicted and the target flux. Written to start.npz; the summary names how the loss is
   spread over the patches by their share of the target flux, and the best common factor c on the prediction
   (the loss is A c^2 - 2 B c + C in c).
2. Training of --steps steps with the protocol's optimiser settings (the cosine schedule runs over --steps), a
   validation record (protocol's validation settings) every --every steps; every step's loss and gradient norm is
   kept (history.json).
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


def redirect_to_cpu():
    """Literal "cuda" devices of the package go to the CPU in this process."""
    def fix(v):
        if isinstance(v, str) and v.startswith("cuda"):
            return "cpu"
        if isinstance(v, torch.device) and v.type == "cuda":
            return torch.device("cpu")
        return v

    def wrap(fn):
        def inner(*a, **k):
            return fn(*[fix(x) for x in a], **{n: fix(x) for n, x in k.items()})
        return inner

    for name in ("full", "tensor", "zeros", "ones", "arange", "empty", "as_tensor", "linspace", "eye", "rand", "randn",
                 "randint", "randperm", "zeros_like", "ones_like", "full_like", "load"):
        setattr(torch, name, wrap(getattr(torch, name)))
    plain = torch.Generator

    def generator(device="cpu"):
        return plain(device=fix(device))
    torch.Generator = generator
    torch.Tensor.to = wrap(torch.Tensor.to)
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.to = wrap(torch.nn.Module.to)
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.cuda.empty_cache = lambda: None
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    torch.cuda.memory_allocated = lambda *a, **k: 0
    torch.cuda.synchronize = lambda *a, **k: None


def quantiles(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    return {f"q{int(q * 100):02d}": float(np.quantile(x, q)) for q in qs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("protocol")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="family")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--layout-store", default=None, help="a layout store of the scene and arm (copied to --out, not written)")
    a = ap.parse_args()
    redirect_to_cpu()
    torch.set_num_threads(a.threads)
    tree = Path(a.tree).resolve()
    here = tree / "experiments/coflo140"
    os.chdir(tree)
    sys.path[:0] = [str(tree), str(here)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = json.loads((here / a.protocol).read_text(encoding="utf8"))
    if isinstance(P["layout_rule"], str):
        P["layout_rule"] = json.loads((here / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    T = P["training"]
    import mitsuba as mi
    mi.set_variant("llvm_ad_rgb")
    import drjit as dr
    dr.set_thread_count(a.threads)
    import materials as M
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.training import global_training as GT
    from coflo.transport.generator import GlobalGenerator
    from coflo.transport.operator import LayoutSpatial
    from scene_train import frame_of

    logf = open(out / "diag.log", "a", encoding="utf8")

    def log(entry):
        line = json.dumps(entry, default=str)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    name, arm, depth = P["scene"], a.arm, P["depth"]
    t0 = time.time()
    scene = scenes.load(name, mi)
    adapter = MeshSceneAdapter(scene, P["patch_size"], back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=dict(partition="grid"))
    car = SurfaceCarrier(adapter.specs, device="cpu")
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm=arm, compilers=M.load_compilers() if arm == "family" else None,
                            log=lambda s: None)
    store = out / f"{name}_{arm}_layout.pt"
    if a.layout_store and not store.exists():
        store.write_bytes(Path(a.layout_store).read_bytes())
    layout = mats.layout(P["patch_size"], store)
    layout.storage = P.get("storage")
    ops = mats.operators(layout, LayoutSpatial(layout, mats.group_scale, per_node=4, seed=1), P["layout_rule"]["per_node"],
                         P["seeds"]["operators"], host=P.get("storage") == "host")
    frame = frame_of(car)
    configure = lambda index: (adapter, car, mats.group_scale)
    source = lambda launches, seed: GT.OnlineRecords(configure, 1, ops, depth, frame, launches=launches, packets=T["packets"],
                                                     seed=seed, relation_rays=P["relation_rays"],
                                                     layout=lambda carrier: layout, features=mats.features,
                                                     static=bool(T.get("static_relations")))
    per_record = math.ceil(car.NP / T["chunk"]) if T["steps_per_record"] == "one_pass" else T["steps_per_record"]
    src, vsrc = source(T["launches"], T["record_seed"]), source(T["validation_launches"], T["validation_seed"])
    model = GlobalGenerator()
    log(dict(event="setup", scene=name, arm=arm, patches=car.NP, steps_per_record=per_record, seconds=time.time() - t0))

    @torch.no_grad()
    def decompose(record):
        """Per patch: Eq. 20 loss of the model, of a zero prediction, the cross term, predicted and target flux."""
        NP = record.geo.P
        z = lambda *s: torch.zeros(NP, *s, dtype=torch.float64)
        loss, zero, cross, square, pred_t, targ_t, seen = z(), z(), z(), z(), z(3), z(3), torch.zeros(NP, dtype=torch.bool)
        for p0 in range(0, NP, 64):
            patches = torch.arange(p0, min(p0 + 64, NP))
            for rows, pred, k, local in GT.predict_blocks(model, record, ops, patches):
                target = GT.take_rows(record.target[k], local).to(torch.float32)
                den = record.den[patches[rows]][:, None, None, :].clamp_min(1e-30)
                idx = patches[rows]
                p, t = (pred / den).double(), (target / den).double()
                loss[idx] = ((p - t) ** 2).mean(dim=(1, 2, 3))
                zero[idx] = (t ** 2).mean(dim=(1, 2, 3))
                cross[idx] = (p * t).mean(dim=(1, 2, 3))
                square[idx] = (p ** 2).mean(dim=(1, 2, 3))
                pred_t[idx] = pred.sum(dim=(1, 2)).double()
                targ_t[idx] = target.sum(dim=(1, 2)).double()
                seen[idx] = True
        return dict(loss=loss, zero=zero, cross=cross, square=square, pred=pred_t, target=targ_t, seen=seen)

    def summary(d):
        n = d["loss"].numel()
        loss, zero = d["loss"].numpy(), d["zero"].numpy()
        tt, pt = d["target"].sum(1).numpy(), d["pred"].sum(1).numpy()
        r = tt / tt.mean()                              # a patch's target flux over the mean patch's
        A, B, C = d["square"].sum().item() / n, d["cross"].sum().item() / n, zero.sum() / n
        order = np.argsort(-tt)
        bands = {}
        for label, sel in (("below 5 % of the mean patch", r < 0.05), ("5 to 20 %", (r >= 0.05) & (r < 0.2)),
                           ("20 to 100 %", (r >= 0.2) & (r < 1)), ("above the mean patch", r >= 1)):
            bands[label] = dict(patches=int(sel.sum()), share_of_patches=float(sel.mean()),
                                share_of_target_flux=float(tt[sel].sum() / tt.sum()),
                                share_of_predicted_flux=float(pt[sel].sum() / max(pt.sum(), 1e-300)),
                                share_of_loss=float(loss[sel].sum() / loss.sum()),
                                mean_loss=float(loss[sel].mean()) if sel.any() else None,
                                mean_zero_loss=float(zero[sel].mean()) if sel.any() else None)
        return dict(patches=n, with_response=int(d["seen"].sum()), loss=float(loss.sum() / n), zero_loss=float(C),
                    flux_ratio=float(pt.sum() / tt.sum()),
                    best_common_factor=dict(c=B / A if A > 0 else None, loss=C - B * B / A if A > 0 else None),
                    target_share_of_mean_patch=quantiles(r),
                    target_flux_in_brightest_tenth=float(tt[order[:max(1, n // 10)]].sum() / tt.sum()),
                    bands=bands, log_scale=float(model.log_scale))

    t0 = time.time()
    first = src.load(0, -1, "cpu")
    GT.initialise_scale(model, first, ops)
    d = decompose(first)
    area = car.patch_area.double().cpu().numpy()
    np.savez_compressed(out / "start.npz", area=area, den=first.den.double().numpy(),
                        **{k: v.numpy() for k, v in d.items()})
    s = summary(d)
    tt, pt = d["target"].sum(1).numpy(), d["pred"].sum(1).numpy()
    s["patch_area"] = quantiles(area)
    s["correlation_log_area"] = dict(target=float(np.corrcoef(np.log(area), np.log(tt + 1e-300))[0, 1]),
                                     prediction=float(np.corrcoef(np.log(area), np.log(pt + 1e-300))[0, 1]))
    log(dict(event="start", seconds=time.time() - t0, record=first.info, summary=s))
    del first, d
    if a.steps <= 0:
        return

    validations = []

    def on_checkpoint(m, step):
        t_v = time.time()
        r = vsrc.load(0, 0, "cpu")
        res = GT.evaluate(m, r, ops)
        m.eval()
        sm = summary(decompose(r))
        m.train()
        entry = dict(event="validation", step=step, record=res, best_common_factor=sm["best_common_factor"],
                     log_scale=sm["log_scale"], bands={k: dict(share_of_predicted_flux=v["share_of_predicted_flux"],
                                                               share_of_loss=v["share_of_loss"]) for k, v in sm["bands"].items()},
                     seconds=time.time() - t_v)
        validations.append(entry)
        log(entry)

    t0 = time.time()
    hist = GT.train(model, src, ops, steps=a.steps, seed=T["seed"], chunk=T["chunk"], steps_per_record=per_record,
                    lr=T["lr"], lr_final=T["lr_final"], warmup=min(T["warmup"], a.steps), clip=T["clip"], log=log,
                    checkpoint=out / "diag_last.ckpt", checkpoint_every=a.every, on_checkpoint=on_checkpoint, device="cpu")
    json.dump(dict(scene=name, arm=arm, steps=a.steps, history=hist, validation=validations, seconds=time.time() - t0),
              open(out / "history.json", "w"))
    log(dict(event="done", seconds=time.time() - t0))


if __name__ == "__main__":
    main()
