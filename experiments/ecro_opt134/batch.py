"""Matched, production-batch-size transport controls for individual WL134 mechanisms."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from baseline import C, O, PROTOCOL, archived_maps, compare, first_batch, generator, make_frame, measure, scene_state, WA
import active


class SinkAudit:
    """Provide original binning and optionally capture per-query exits without changing the renderer."""

    def __init__(self, scene, rows, capture=False):
        self.buffers = O.K.new_sink(scene.pl, scene.lights[0], nh=1)
        self.sink = O.K.Sink(scene.pl, scene.lights[0], *(tensor[0] for tensor in self.buffers))
        self.capture = capture
        self.exits = {}
        self.original_ids = torch.arange(rows, device=O.DEV) if capture else None
        self.order = 0

    def put(self, fam, group, p, d, flux, tir=None, face=None):
        self.sink.put(fam, group, p, d, flux, tir, face=face)
        if self.capture:
            self.observe(self.order, self.original_ids, p, d, flux, tir)
        self.order += 1

    def observe(self, order, ids, p, d, flux, tir):
        if self.capture:
            self.exits[order] = (ids, p, d, flux, tir)


def direct(scene, response, batch, function=O.K.compose_atoms, capture=False, **kwargs):
    p, face, d, flux, seed = batch
    sink = SinkAudit(scene, len(p), capture and function is O.K.compose_atoms)
    if capture and function is not O.K.compose_atoms:
        sink.capture = False
        records = {}

        def audit(order, ids, p, d, flux, tir):
            records[order] = ids, p, d, flux, tir

        kwargs["audit"] = audit
        sink.exits = records
    rng = generator(seed)
    ledger = function(scene.pl, response, sink, p, face, d, flux, rng, **kwargs)
    return ledger, sink, rng.get_state()


def summarize_pair(pr, scene, net, batch, candidate, *, fidelity=True, **kwargs):
    response = O.RS.LearnK(scene.pl.dom, net)
    O.SC.activate(scene)
    original = lambda: direct(scene, response, batch)
    optimized = lambda: direct(scene, response, batch, candidate, **kwargs)
    report = {"rows": len(batch[0]), "sample_seed": batch[-1], "original": measure(original, O.sync, 5),
              "candidate": measure(optimized, O.sync, 5)}
    if not fidelity:
        return report
    originals = [original() for _ in range(2)]
    torch.cuda.reset_peak_memory_stats()
    led, sink, rng = optimized()
    O.sync()
    report["memory"] = C.mem()
    report["map_comparisons"] = {k: compare([v[1].buffers[i] for v in originals], output, fp64=True)
                                 for i, (k, output) in enumerate(zip(("receiver", "order", "exit_boundary"), sink.buffers))}
    report["original_ledger"] = originals[0][0].report()
    report["candidate_ledger"] = led.report()
    report["rng_equal"] = torch.equal(rng, originals[0][2])
    if hasattr(led, "omitted"):
        report["omitted_rgb"] = led.omitted.tolist()
        diff = originals[0][1].buffers[0][:, :O.S.NFAM] - sink.buffers[0][:, :O.S.NFAM]
        receiver_l1 = diff.abs().sum((0, 1, 2))
        exit_loss = (originals[0][0].exit - led.exit).sum(0)
        bound = led.future_bound
        slack = 1e-10 * originals[0][0].input
        report["entry_bound_check"] = {
            "receiver_l1_rgb": receiver_l1.tolist(), "exit_loss_rgb": exit_loss.tolist(),
            "bound_rgb": bound.tolist(), "absolute_tolerance_rgb": slack.tolist(),
            "receiver_within_bound": bool((receiver_l1 <= bound + slack).all()),
            "exits_within_bound": bool((exit_loss.abs() <= bound + slack).all()),
        }
    return report


def sparsify(batch):
    p, f, d, w, seed = batch
    w = w.clone()
    w[::3] = 0
    return p, f, d, w, seed


def phase_a(out):
    pr, s, nets, identity = scene_state("B_SPH")
    b = first_batch(pr, s)
    report = {"revision": C.git_head(), "checkpoint": identity, "env": C.env_record(), "sphere": {}}
    report["sphere"]["all_active"] = summarize_pair(pr, s, nets[O.SEED], b, active.compose)
    report["sphere"]["zero_flux_control"] = summarize_pair(pr, s, nets[O.SEED], sparsify(b), active.compose)
    response = O.RS.LearnK(s.pl.dom, nets[O.SEED])
    counts = []
    direct(s, response, sparsify(b), active.compose, stats=counts)
    report["sphere"]["zero_flux_order_rows"] = counts
    _, prism, _, _ = scene_state("A_PRISM")
    pbatch = first_batch(pr, prism, "light")
    report["prism"] = summarize_pair(pr, prism, nets[O.SEED], pbatch, active.compose)
    _, rough = O.scene("B_RSPH")
    rough_nets, rough_hashes = O.nets_for(pr, rough)
    b = first_batch(pr, rough, "light")
    small = tuple(t[:4096] for t in b[:-1]) + (b[-1],)
    report["rough"] = summarize_pair(pr, rough, rough_nets[O.SEED], small, active.compose)
    report["rough"]["checkpoint"] = rough_hashes
    C.jdump(report, out / "a.json")
    print("Stage A measured", flush=True)


def phase_b(out):
    from source_basis import with_colours

    report = {"revision": C.git_head(), "env": C.env_record(), "fixtures": {}}
    for name in ("B_SPH", "A_PRISM", "E4_TSPH2"):
        pr, scene, nets, hashes = scene_state(name)
        if name == "E4_TSPH2":
            scene = with_colours(scene, [(37, 0, 19)])
        batch = first_batch(pr, scene, "light" if name == "A_PRISM" else "bounce")
        fact = report["fixtures"][name] = {"checkpoint": hashes, "cases": {}}
        response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
        for fraction in (1e-4, 1e-3):
            row = summarize_pair(pr, scene, nets[O.SEED], batch, active.compose, fraction=fraction)
            stats = []
            led, _, _ = direct(scene, response, batch, active.compose, fraction=fraction, stats=stats)
            row["per_order_rows"] = stats
            row["candidate_ledger"] = led.report()
            fact["cases"][str(fraction)] = row
        if name == "B_SPH":
            fact["five_order_diagnostic"] = summarize_pair(pr, scene, nets[O.SEED], batch, active.compose, ord_max=5)
        C.jdump(report, out / "b.json")
    print("Stage B measured", flush=True)


def query_control(scene, net, batch, candidate, seed):
    """Compare ordered positions and directions on a held subset of the actual entry queries."""
    g = generator(seed)
    take = torch.randperm(len(batch[0]), device=O.DEV, generator=g)[:2048]
    held = tuple(t[take] for t in batch[:-1]) + (batch[-1],)
    response = O.RS.LearnK(scene.pl.dom, net)
    before, raw, _ = direct(scene, response, held, capture=True)
    after, changed, _ = direct(scene, response, held, candidate, capture=True)
    report = {"queries": len(take), "seed": seed, "baseline": before.report(), "candidate": after.report(),
              "max_exit_position_m": 0, "max_exit_direction_l2": 0, "flux_l1": 0}
    quantity = volume = 0.0
    for k, (ids, p, d, w, _) in raw.exits.items():
        if k not in changed.exits:
            quantity += float(w.abs().sum())
            volume += float(w.abs().sum())
            continue
        ids2, p2, d2, w2, _ = changed.exits[k]
        p_full, d_full, w_full = torch.zeros_like(p), torch.zeros_like(d), torch.zeros_like(w)
        p_full[ids2], d_full[ids2], w_full[ids2] = p2, d2, w2
        strong = (w.max(1).values > 1e-9 * held[3].max(1).values) & (w_full.max(1).values > 0)
        if bool(strong.any()):
            report["max_exit_position_m"] = max(report["max_exit_position_m"],
                                                float((p_full[strong] - p[strong]).norm(dim=1).max()))
            report["max_exit_direction_l2"] = max(report["max_exit_direction_l2"],
                                                 float((d_full[strong] - d[strong]).norm(dim=1).max()))
        quantity += float((w_full - w).abs().sum())
        volume += float(w.abs().sum())
    report["flux_l1"] = quantity / max(volume, 1e-300)
    return report


def camera_check(scene, net, view="V0"):
    from camera import original_or_compiled

    maps, _ = archived_maps(scene.name)
    O.SC.activate(scene)
    ctx, irr, settings = make_frame(scene, maps, view)
    response = O.RS.LearnK(scene.pl.dom, net)
    seed = PROTOCOL["camera_seed"]

    def run(compiled):
        with original_or_compiled(compiled):
            return WA.camera(scene, ctx, view, settings, seed, response, irr, True)

    base = [run(False) for _ in range(2)]
    alt = run(True)
    report = {label: measure(lambda: run(enabled), O.sync, 5)
              for label, enabled in (("baseline", False), ("compiled", True))}
    report["tagged"] = compare([row["cam"][O.ARM_CAM] for row in base], alt["cam"][O.ARM_CAM])
    report["truncated"] = compare([row["truncated"][O.ARM_CAM] for row in base], alt["truncated"][O.ARM_CAM])
    report["original_evaluated_rows"] = base[0]["reuse"]["evaluated_rows"]
    report["compiled_evaluated_rows"] = alt["invocations"][O.ARM_CAM]
    return report


def phase_c(out):
    from sphere import CompiledSphere

    pr, original, nets, hashes = scene_state("B_SPH")
    net = nets[O.SEED]
    compiled, build_ms = WA.map_time(lambda: CompiledSphere(original.pl.dom, net))
    report = {"env": C.env_record(), "revision": C.git_head(), "checkpoint": hashes,
              "compile_ms": build_ms, "geometry_constants_bytes": compiled.centre.nbytes + 8, "fixtures": {}}
    for name in ("B_SPH", "E2_MOV", "E4_TSPH2"):
        _, scene = O.scene(name)
        reused = compiled.matches(scene.pl.dom, net)
        operator = compiled if reused else CompiledSphere(scene.pl.dom, net)
        batch = first_batch(pr, scene)
        report["fixtures"][name] = {
            "reused_original_operator": reused, "batch_timing": summarize_pair(pr, scene, net, batch, operator),
            "held": query_control(scene, net, batch, operator, PROTOCOL["local_seed_held"]),
            "fallback_rows_total": operator.fallback_rows,
        }
        C.jdump(report, out / "c.json")
    _, s = O.scene("B_SPH")
    report["camera_v0"] = camera_check(s, net)
    C.jdump(report, out / "c.json")
    print("Stage C measured", flush=True)


def phase_d(out):
    from functional_sphere import FunctionalSphere
    from sphere import CompiledSphere
    from source_basis import with_colours

    pr, original, nets, hashes = scene_state("B_SPH")
    net = nets[O.SEED]
    fitted = FunctionalSphere(original.pl.dom, net)
    report = {"env": C.env_record(), "revision": C.git_head(), "checkpoint": hashes, "fixtures": {}}
    for name in ("B_SPH", "E2_MOV", "E4_TSPH2"):
        _, scene = O.scene(name)
        if name == "E4_TSPH2":
            scene = with_colours(scene, [(37, 0, 19)])
        reused = fitted.matches(scene.pl.dom, net)
        operator = fitted if reused else FunctionalSphere(scene.pl.dom, net)
        comparison = CompiledSphere(scene.pl.dom, net)
        batch = first_batch(pr, scene)
        report["fixtures"][name] = {
            "reused_original_operator": reused, "batch_timing": summarize_pair(pr, scene, net, batch, operator),
            "compiled_time": measure(lambda: direct(scene, O.RS.LearnK(scene.pl.dom, net), batch, comparison), O.sync, 5),
            "held": query_control(scene, net, batch, operator, PROTOCOL["local_seed_held"]),
            "target_ms": operator.target_ms, "fit_ms": operator.fit_ms,
            "resident_bytes": operator.bytes, "knots": operator.intervals + 1, "fallback_rows_total": operator.fallback_rows,
        }
        C.jdump(report, out / "d.json")
    print("Stage D measured", flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("a", "b", "c", "d"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    {"a": phase_a, "b": phase_b, "c": phase_c, "d": phase_d}[args.stage](args.out.resolve())
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
