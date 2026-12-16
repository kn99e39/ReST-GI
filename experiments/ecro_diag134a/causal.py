"""Bounded counterfactuals for traced optical host predicates and duplicate indices."""

import argparse
import inspect
import os
import textwrap
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch

from diagnose import C, O, clock, digest, generator, parity, prepare, select_batch, snapshot


def clone(fn, replacements, extras=None, *, multiple=False):
    source = textwrap.dedent(inspect.getsource(fn))
    for old, new in replacements:
        found = source.count(old)
        assert found == 1 or (multiple and found > 1), (fn.__name__, old, found)
        source = source.replace(old, new)
    env = {**fn.__globals__, **(extras or {})}
    exec(compile(source, inspect.getsourcefile(fn), "exec"), env)
    return env[fn.__name__]


class Decisions:
    def __init__(self):
        self.values = []
        self.hit = 0

    def observe(self, mask):
        result = bool(mask.any())
        self.values.append(result)
        return result

    def playback(self, mask):
        value = self.values[self.hit]
        self.hit += 1
        return value


@contextmanager
def replace_method(owner, name, fn):
    had_value = name in vars(owner)
    original = vars(owner).get(name)
    setattr(owner, name, MethodType(fn, owner))
    try:
        yield
    finally:
        if had_value:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


class AuditSink:
    def __init__(self, sink):
        self.sink = sink
        self.exits = []
        self.labels = []

    def put(self, fam, group, o, w, flux, tir=None, face=None):
        self.exits.extend((o, w, flux, tir, face))
        self.labels.append((fam, group))
        self.sink.put(fam, group, o, w, flux, tir, face)


def make_runner(example):
    ports = example.scene.pl.ports
    host = {name: Decisions() for name in ("locate", "frame", "active")}
    original = {name: getattr(type(ports), name) for name in ("locate", "frame")}
    measured, playback = {}, {}
    for name, fn in original.items():
        decisions = host[name]
        measured[name] = clone(fn, [("m.any()", "predicate(m)")], {"predicate": decisions.observe}, multiple=True)
        playback[name] = clone(fn, [("m.any()", "predicate(m)")], {"predicate": decisions.playback}, multiple=True)
    action = O.K.compose_atoms
    observe = clone(action, [("bool(act.any())", "predicate(act)")], {"predicate": host["active"].observe})
    active = clone(action, [("bool(act.any())", "predicate(act)")], {"predicate": host["active"].playback})
    cached = clone(O.K.Sink.put, [
        ("self.maps[fam].index_add_(0, idx[m], flux[m])",
         "existing_idx, existing_flux = idx[m], flux[m]\n    self.maps[fam].index_add_(0, existing_idx, existing_flux)"),
        ("self.omaps[og].index_add_(0, LUT3[idx[m]], flux[m])",
         "self.omaps[og].index_add_(0, LUT3[existing_idx], existing_flux)")])

    def run(fn=action, sink_override=None, audit=False):
        p, face, d, flux, seed = example.atoms
        sink, buffers = example.original_sink()
        if sink_override:
            sink.put = MethodType(sink_override, sink)
        if audit:
            sink = AuditSink(sink)
        rng = generator(seed)
        ledger = fn(example.scene.pl, example.response, sink, p, face, d, flux, rng)
        return ledger, sink, buffers, rng

    with replace_method(ports, "locate", measured["locate"]), replace_method(ports, "frame", measured["frame"]):
        original_observed = run(observe, audit=True)

    def baseline(audit=False):
        return run(audit=audit)

    def boundary(audit=False):
        for name in playback:
            host[name].hit = 0
        with replace_method(ports, "locate", playback["locate"]), replace_method(ports, "frame", playback["frame"]):
            result = run(audit=audit)
        assert all(d.hit == len(d.values) for k, d in host.items() if k in playback)
        return result

    def reused(audit=False):
        return run(sink_override=cached, audit=audit)

    def continuation(audit=False):
        schedule = host["active"]
        schedule.hit = 0
        result = run(active, audit=audit)
        assert schedule.hit == len(schedule.values)
        return result

    return {"G0": baseline, "G1": boundary, "G2": reused, "G3": continuation}, original_observed, host


def verify(exits, references, value):
    _, recording, _, _ = value
    return {"ordered_exit_stream_exact": digest(recording.exits) == digest(exits.exits) and recording.labels == exits.labels,
            "maps_and_state": parity(references, snapshot(value, False))}


def run(out, trace):
    report = {"revision": C.git_head(), "frozen_protocol_sha256": C.sha_file(Path(__file__).with_name("causal_protocol.json")),
              "regime": "Nsight CUDA + NVTX trial counts" if trace else "synchronized uninstrumented repeats",
              "cases": {}}
    for label in ("sphere_bounce", "prism_fix", "lens_fix"):
        example = select_batch(prepare(label), 16384)
        arms, observed, host = make_runner(example)
        refs = [snapshot(arms["G0"](), False) for _ in range(2)]
        value = arms["G0"](audit=True)
        cases = {name: {"timings": []} for name in arms}
        row = {"cases": cases, "observed_original": verify(value[1], refs, observed),
               "decisions": {name: {"calls": len(d.values), "true": sum(d.values)} for name, d in host.items()}}
        del observed
        stream = value[1]
        row["branch_counts"] = [{"order": k, "materialized_rows": len(flux),
                                 "positive_exit_rows": int((flux.amax(1) > 0).sum()),
                                 "tir_tagged_positive_rows": int(((flux.amax(1) > 0) & tir).sum()) if tir is not None else 0}
                                for k, (flux, tir) in enumerate(zip(stream.exits[2::5], stream.exits[3::5]))]
        for name, fn in arms.items():
            for _ in range(2):
                fn()
            output = fn(audit=True)
            cases[name]["proof"] = verify(stream, refs, output)
            del output
        names = list(arms)
        for round in range(1 if trace else 8):
            cycle = names if round < 4 else list(reversed(names))
            offset = round % 4
            for name in cycle[offset:] + cycle[:offset]:
                value, sample = clock(arms[name], f"{label}/16384/{name}" if trace else None)
                cases[name]["timings"].append(sample)
                del value
        report["cases"][label] = row
        C.jdump(report, out)
        print(label, row["decisions"], flush=True)
    report["complete"] = True
    C.jdump(report, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    with torch.no_grad():
        run(args.out, args.trace)
    C.flush_profiler()
    os._exit(0)
