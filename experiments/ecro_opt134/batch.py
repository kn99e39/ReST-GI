"""Matched, production-batch-size transport controls for individual WL134 mechanisms."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from baseline import C, HERE, O, PROTOCOL, compare, first_batch, generator, measure, scene_state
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


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("a",))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    phase_a(args.out.resolve())
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
