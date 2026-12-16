"""Measure the retained general optical execution on unchanged original atom streams."""

import argparse
import cProfile
import hashlib
import inspect
import json
import os
import pstats
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_opt134"))
from baseline import C, O, PROTOCOL as NEW134, WA, archived_maps, compare, first_batch, generator, make_frame, scene_state
from source_basis import direct_maps

P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
LABELS = {"sphere_bounce": ("B_SPH", "bounce"), "sphere_fix": ("B_SPH", "light"),
          "prism_fix": ("A_PRISM", "light"), "lens_fix": ("L132", "light")}


class Stages:
    """Map original Python source lines to nested NVTX ranges, without altering the source."""

    def __init__(self, deep=False):
        self.lookup = {}
        self.inventory = {}
        self.add(O.K.compose_atoms, "entry", {
            "t, f2 = dom.leave": "interior_flight", "ok = act &": "active_mask",
            "led.lost +=": "loss_ledger", "att = torch.exp": "attenuation",
            "P2 = Pc +": "boundary_position", "n2 = dom.normal": "boundary_normal",
            "w_rf, wt_rf": "boundary_response", "ex = torch.where": "exit_materialization",
            "sink.put(A.fam": "exit_sink", "led.exit[1 + k]": "exit_ledger",
            "ntir = ntir +": "continuation", "if not bool(act.any()": "host_predicate",
            "led.trapped =": "final_ledger"})
        self.add(O.K.Sink.put, "sink", {
            "pid, bn, _, _": "exit_boundary_address", "self.xb[og]": "exit_boundary_add",
            "ow = pl.rigid": "world_transform", "fc, u, v, _ = S.G.room_hit": "exterior_flight",
            "idx = S.bin_index": "receiver_address", "self.maps[fam]": "receiver_family_index_and_add",
            "mt = m & tir": "receiver_tir_index_and_add", "self.omaps[og]": "receiver_order_index_and_add"})
        self.add(O.RS.LearnK.params, "boundary_response", {
            "nn_, cos_i": "boundary_kinematics", "side = torch.full_like": "feature_side",
            "y = self.net": "boundary_response", "tr, tt, lob = decode_out": "branch_weights"})
        self.add(O.RS.features, "features", {})
        self.add(O.RS.Net.eval_fixed, "network", {"for b in range": "network_blocks"})
        self.add(O.CA.smooth_chain, "camera_chain", {
            "live = imp.max": "camera_active_mask", "trunc[a] += thr[a][~live]": "camera_drop_and_ledger",
            "if not bool(live.any()": "camera_host_predicate", "Pc, D, sid, plen, imp = Pc[live]": "camera_compaction",
            "t2, f2 = dom.leave": "camera_interior_flight", "ok = torch.isfinite": "camera_valid_mask",
            "if not bool(ok.all()": "camera_host_predicate", "att = torch.exp": "camera_attenuation",
            "w_rf, _, w_tr": "camera_boundary_response", "ex.add(P2": "camera_exit_materialization"})
        self.add(O.CA.continuation, "camera_continuation", {
            "cls, face, u, v, p, lidx =": "camera_exterior_first_hit", "n_dom +=": "camera_class_host_reads",
            "em = cls == 2": "camera_emitter_accumulation", "if bool(rm.any()": "camera_room_lookup",
            "o_np =": "torch_to_host", "L, cdj = W.walk_pt86": "host_drjit_native_walk",
            "Ln[s:s + batch] =": "host_to_torch"})
        self.add(O.CA.camera_half, "camera_half", {
            "cls, face, u, v, p, lidx =": "camera_first_hit", "if not bool(dm.any()": "camera_initial_host_predicate",
            "ex, tr, cl = smooth_chain": "camera_chain", "torch.cuda.synchronize()": "camera_chain_barrier",
            "P, w, tag, sid, plen, thr = ex.cat()": "camera_exit_materialization",
            "Le, Ln, opt, dg = continuation": "camera_continuation",
            "px = pixd[sid]": "camera_receiver_accumulation", "out = {'emit'": "camera_output_host"})
        self.add(O.W.walk_pt86, "drjit_walk", {})
        if deep:
            self.add(O.K.P.Ports.coords, "port_coords", {"pid, up, vp =": "port_locate", "t, b, n =": "port_frame",
                                                         "bn, zz, pp, cz =": "port_direction", "return pid, bn": "port_unused_coordinates"})
            self.add(O.K.P.Ports.locate, "port_locate", {"m = f == i": "port_locate_face_mask",
                                                        "if not m.any()": "port_locate_face_predicate",
                                                        "u, v = fc.uv": "port_locate_index_and_scatter"})
            self.add(O.K.P.Ports.frame, "port_frame", {"m = f == i": "port_frame_face_mask",
                                                      "if m.any()": "port_frame_face_predicate",
                                                      "t[m] =": "port_frame_index_and_scatter"})

    def add(self, fn, prefix, anchors):
        original = inspect.unwrap(fn)
        source, start = inspect.getsourcelines(original)
        path = Path(inspect.getsourcefile(original)).relative_to(C.REPO).as_posix()
        markers = {start: (prefix, source[0].strip())}
        for key, name in anchors.items():
            lineno = next(start + i for i, text in enumerate(source) if text.lstrip().startswith(key))
            markers[lineno] = (name, source[lineno - start].strip())
        self.inventory[f"{path}:{start}"] = {line: {"phase": name, "statement": stmt}
                                                for line, (name, stmt) in markers.items()}
        self.lookup[original.__code__] = (path, prefix, start, markers)

    @contextmanager
    def annotate(self):
        frames = []

        def select(frame, event, unused):
            if event != "call" or frame.f_code not in self.lookup:
                return None
            path, prefix, start, markers = self.lookup[frame.f_code]
            number = frames[-1][0] if frames else 0
            frames.append([number, None])
            current = frames[-1]
            torch.cuda.nvtx.range_push(f"phase/{prefix}/{Path(path).name}:{start}/{number}")

            def trace(inner, event, unused):
                if event == "line" and inner.f_lineno in markers:
                    name = markers[inner.f_lineno][0]
                    if current[1] is not None:
                        torch.cuda.nvtx.range_pop()
                    if name in ("interior_flight", "camera_active_mask"):
                        current[0] = inner.f_locals["k"] + 1
                    current[1] = inner.f_lineno
                    torch.cuda.nvtx.range_push(f"phase/{name}/{Path(path).name}:{inner.f_lineno}/{current[0]}")
                if event == "return":
                    if current[1] is not None:
                        torch.cuda.nvtx.range_pop()
                    torch.cuda.nvtx.range_pop()
                    frames.pop()
                return trace

            return trace

        previous = sys.gettrace()
        try:
            sys.settrace(select)
            yield
        finally:
            sys.settrace(previous)


@contextmanager
def mark(label):
    torch.cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def digest(tensors):
    digestor = hashlib.sha256()
    for value in tensors:
        if value is None:
            digestor.update(b"None")
        else:
            array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
            digestor.update(f"{array.shape}/{array.dtype}/".encode())
            digestor.update(np.ascontiguousarray(array).tobytes())
    return digestor.hexdigest()


def check(reference, found):
    result = {}
    for name, left, right in zip(("receiver", "order", "boundary"), reference, found):
        delta = (left - right).abs()
        rel = float(delta.sum() / left.abs().sum().clamp_min(1e-300))
        result[name] = {"bitwise": torch.equal(left, right), "relative_l1": rel, "max_abs": float(delta.max())}
    return result


@dataclass
class Workload:
    scene: object
    response: object
    atoms: tuple
    identity: dict

    def original_sink(self):
        light = self.scene.lights[0]
        buffers = O.K.new_sink(self.scene.pl, light, nh=1)
        return O.K.Sink(self.scene.pl, light, *(t[0] for t in buffers)), buffers

    def run(self, sink_kind=None, function=None):
        if sink_kind is None:
            sink, buffers = self.original_sink()
        else:
            sink, buffers = sink_kind(), ()
        p, f, d, flux, seed = self.atoms
        gen = generator(seed)
        led = (function or O.K.compose_atoms)(self.scene.pl, self.response, sink, p, f, d, flux, gen)
        return led, sink, buffers, gen


def prepare(label):
    name, source = LABELS[label]
    if name == "L132":
        sys.path.insert(0, str(HERE.parent / "ecro_hist130b"))
        import stack130b as hist

        config, _, scene = hist.setup(name)
        nets, hashes = hist.nets_frozen()
        seed = hist.CM.seed_of("maps", name)
        draw = NEW134["map_batch"]
        light = scene.lights[0]
        _, (p, f, d, flux), _ = hist.EV._atoms(scene.pl, source, light, light, draw, generator(seed * 2),
                                               generator(seed * 2 + 3_000_001), None)
        total = hist.N_HALF
        atoms = (p, f, d, flux * (draw / total), O.EV.stream_seed(seed, 0, O.ARM_MAP))
    else:
        pr, scene, nets, hashes = scene_state(name)
        config, total = scene.cfg(), pr["maps"]["n_half"]
        atoms = first_batch(pr, scene, source)
    assert hashes[O.SEED]["sha256"] == P["checkpoint_sha256"], hashes
    identity = {"scene": scene.ident(), "config": config, "light": scene.lights[0], "source": source,
                "samples_per_half": total, "sampled_first": NEW134["map_batch"], "rng_seed": atoms[-1],
                "checkpoint": hashes[O.SEED], "backend": type(scene.pl.dom).__name__}
    return Workload(scene, O.RS.LearnK(scene.pl.dom, nets[O.SEED]), atoms, identity)


def select_batch(workload, rows):
    values = workload.atoms
    atoms = tuple(t[:rows] for t in values[:-1]) + (values[-1],)
    if rows is not None:
        assert len(atoms[0]) == rows
    return Workload(workload.scene, workload.response, atoms, workload.identity)


def clock(function, label=None, stages=None):
    O.sync()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_stats()
    t0 = perf_counter()
    if label is None:
        value = function()
        O.sync()
    else:
        with mark(f"trial/{label}"):
            if stages is None:
                value = function()
            else:
                with stages.annotate():
                    value = function()
            with mark("phase/outer_barrier/diagnose.py:clock/0"):
                O.sync()
    elapsed = 1e3 * (perf_counter() - t0)
    after = torch.cuda.memory_stats()
    counters = ("allocation.all.allocated", "allocation.all.freed", "allocated_bytes.all.allocated",
                "segment.all.allocated", "num_device_alloc", "num_device_free", "num_alloc_retries", "num_sync_all_streams")
    return value, {"wall_ms": elapsed, "torch_allocator_delta": {k: after.get(k, 0) - initial.get(k, 0) for k in counters},
                   "torch_memory": C.mem()}


def camera_test():
    _, scene, nets, identity = scene_state("B_SPH")
    maps, maps_hash = archived_maps("B_SPH")
    ctx, irr, config = make_frame(scene, maps, "V1")
    response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
    return (lambda: WA.camera(scene, ctx, "V1", config, NEW134["camera_seed"], response, irr, True)), {
        "maps_sha256": maps_hash, "settings": config, "view": "V1", "seed": NEW134["camera_seed"], "net": identity}


def proof(value, camera):
    if camera:
        return {"digest": digest([value["cam"][O.ARM_CAM], value["emit"], value["cover"], value["t0_len"],
                                  value["t0_room_frac"], value["truncated"][O.ARM_CAM]]), "exit_rows": value["diag"]["exits"]}
    led, _, buffers, rng = value
    return {"digest": digest([*buffers, led.input, led.absorbed, led.masked, led.lost, led.trapped, led.exit, rng.get_state()]),
            "ledger": led.report()}


def snapshot(value, camera):
    if camera:
        return dict(tagged=value["cam"][O.ARM_CAM], emit=value["emit"], coverage=value["cover"],
                    distance=value["t0_len"], room_fraction=value["t0_room_frac"],
                    truncated=np.asarray(value["truncated"][O.ARM_CAM]), exits=np.asarray(value["diag"]["exits"]))
    led, _, buffers, rng = value
    return {**{key: t.cpu().numpy() for key, t in zip(("receiver", "order", "boundary"), buffers)},
            "ledger": np.asarray([led.report()["orders"]]),
            "energy": torch.cat((led.input, led.absorbed, led.masked, led.lost, led.trapped, led.exit.flatten())).cpu().numpy(),
            "rng": rng.get_state().numpy()}


def parity(references, target):
    return {key: compare([original[key] for original in references], value,
                         exact=key in ("ledger", "energy", "rng", "exits"), fp64=value.dtype == np.float64)
            for key, value in target.items()}


def settings(label):
    return {"sphere_bounce": (2048, 16384, None), "sphere_fix": (16384,),
            "prism_fix": (16384, None), "lens_fix": (16384, None)}[label]


def lock_bounce(path):
    first, replay = prepare("sphere_bounce"), prepare("sphere_bounce")
    first_atoms = [v.cpu() for v in first.atoms[:-1]]
    second_atoms = [v.cpu() for v in replay.atoms[:-1]]
    comparisons = {name: compare([a], b, exact=name != "flux", fp64=True)
                   for name, a, b in zip(("position", "face", "direction", "flux"), first_atoms, second_atoms)}
    torch.save({"atoms": first_atoms, "seed": first.atoms[-1], "sha256": digest(first_atoms),
                "identity": json.dumps(first.identity, sort_keys=True)}, path)
    C.jdump({"revision": C.git_head(), "rows": len(first_atoms[0]), "input_sha256": digest(first_atoms),
             "replay_comparisons": comparisons}, path.with_suffix(".json"))


def apply_lock(workload, path):
    original = torch.load(path, weights_only=True)
    assert original["identity"] == json.dumps(workload.identity, sort_keys=True)
    assert original["sha256"] == digest(original["atoms"])
    return Workload(workload.scene, workload.response, tuple(v.to(O.DEV) for v in original["atoms"]) + (original["seed"],),
                    workload.identity)


def execute(out, mode, only=None, deep=False, lock=None):
    report = {"mode": mode, "revision": C.git_head(), "environment": C.env_record(),
              "protocol_sha256": C.sha_file(HERE / "protocol.json"), "cases": {}}
    stages = Stages(deep) if mode == "trace" else None
    if stages:
        report["source_inventory"] = stages.inventory
    for label in (*LABELS, "camera"):
        if only and label != only:
            continue
        is_camera = label == "camera"
        if is_camera:
            call, identity = camera_test()
            jobs = [("V1", call, None)]
        else:
            workload = prepare(label)
            if lock is not None:
                assert label == "sphere_bounce"
                workload = apply_lock(workload, lock)
            identity = workload.identity
            jobs = []
            for size in settings(label):
                example = select_batch(workload, size)
                jobs.append((str(len(example.atoms[0])), example.run, example))
        rows = {name: {"timings": [], "input_hash": digest(example.atoms[:-1]) if example else None,
                       "tensors": [{"shape": list(t.shape), "dtype": str(t.dtype), "device": str(t.device),
                                    "bytes": t.numel() * t.element_size()} for t in example.atoms[:-1]] if example else []}
                for name, _, example in jobs}
        report["cases"][label] = {"identity": identity, "sizes": rows}
        if mode == "trace":
            for name, fn, _ in jobs:
                references = []
                for _ in range(2):
                    value, _ = clock(fn)
                    references.append(snapshot(value, is_camera))
                    del value
                for tag, annotations in (("plain", None), ("annotated", stages)):
                    value, sample = clock(fn, f"{label}/{name}/{tag}", annotations)
                    rows[name][tag] = {**sample, "proof": proof(value, is_camera),
                                       "parity": parity(references, snapshot(value, is_camera))}
                    del value
                rows[name]["parity_exact"] = rows[name]["plain"]["proof"]["digest"] == rows[name]["annotated"]["proof"]["digest"]
        else:
            for _, fn, _ in jobs:
                for _ in range(2):
                    value, _ = clock(fn)
                    del value
            for round in range(5):
                offset = round % len(jobs)
                for name, fn, _ in jobs[offset:] + jobs[:offset]:
                    value, sample = clock(fn)
                    rows[name]["timings"].append(sample)
                    if round < 2:
                        rows[name].setdefault("proofs", []).append(proof(value, is_camera))
                    del value
        C.jdump(report, out)
        print(mode, label, [name for name, _, _ in jobs], flush=True)
    report["complete"] = True
    C.jdump(report, out)


def complete(out):
    pr, scene, nets, identity = scene_state("B_SPH")
    originals, archived_hash = archived_maps(scene.name)
    (maps, ledgers), map_stats = clock(lambda: direct_maps(pr, scene, nets, scene.name))
    ctx, irr, config = make_frame(scene, maps)
    response = O.RS.LearnK(scene.pl.dom, nets[O.SEED])
    frame, frame_stats = clock(lambda: WA.frame(scene, ctx, "V0", config, NEW134["camera_seed"], response, irr, True))
    old = C.REPO / "results/opt134/primary/full/B_SPH_O0.npz"
    with np.load(old) as original:
        frame_parity = {name: compare([original[name]], frame[name], fp64=frame[name].dtype == np.float64)
                        for name in ("optical_HIGH", "RAW")}
    report = {"revision": C.git_head(), "checkpoint": identity, "settings": config, "archived_maps_sha256": archived_hash,
              "maps_parity": {name: torch.equal(values, originals[name]) for name, values in maps.items()},
              "maps": map_stats, "frame": frame_stats, "ledgers": ledgers,
              "complete_ms": map_stats["wall_ms"] + frame_stats["wall_ms"],
              "frame_digest": digest([frame["optical_HIGH"], frame["RAW"]]), "frame_comparison_wl134": frame_parity,
              "complete": True}
    C.jdump(report, out)
    np.savez_compressed(out.with_suffix(".npz"), HIGH=frame["optical_HIGH"], RAW=frame["RAW"])
    print("complete", report["complete_ms"], report["maps_parity"], flush=True)


class Captured:
    def __init__(self):
        self.rows = []

    def put(self, *args, **kwargs):
        self.rows.append((args, kwargs))


class Empty:
    def put(self, *args, **kwargs):
        pass


def sink_replay(example, records):
    sink, buffers = example.original_sink()
    for args, kwargs in records:
        sink.put(*args, **kwargs)
    return buffers


def address_replay(example, records):
    """Lift only the original index_add operands from the captured arguments."""
    pl = example.scene.pl
    light = example.scene.lights[0]
    ops = []
    receivers = []
    for args, kwargs in records:
        fam, order, o, w, flux, *extra = args
        tir = extra[0] if extra else None
        assert kwargs["face"] is not None
        pid, bn, _, _ = pl.ports.coords(o, kwargs["face"], w, +1)
        ops.append((2, order, pid * O.K.NB + bn, flux))
        ow, ww = pl.rigid.to_world_p(o), pl.rigid.to_world_d(w)
        fc, u, v, _ = O.K.S.G.room_hit(ow, ww, O.K.O.t3(light["pos"]))
        idx = O.K.S.bin_index(fc, u, v)
        valid = idx >= 0
        ops.append((0, fam, idx[valid], flux[valid]))
        hit = len(ops[-1][2])
        if tir is not None:
            mt = valid & tir
            ops.append((0, O.K.S.NFAM, idx[mt], flux[mt]))
        ops.append((1, order, O.K.LUT3[idx[valid]], flux[valid]))
        receivers.append({"exit_rows": len(flux), "receiver_rows": hit})
    return ops, receivers


def index_replay(example, ops):
    _, buffers = example.original_sink()
    for which, index, addr, flux in ops:
        buffers[which][0, index].index_add_(0, addr, flux)
    return buffers


def active_probe(example):
    compose = O.K.compose_atoms
    source, start = inspect.getsourcelines(compose)
    boundary = next(start + i for i, line in enumerate(source) if "t, f2 = dom.leave" in line)
    state = []

    def line(frame, event, unused):
        if event == "line" and frame.f_lineno == boundary:
            local = frame.f_locals
            state.append((local["act"], local["tau"]))
        return line

    def trace(frame, event, unused):
        return line if frame.f_code is compose.__code__ else None

    try:
        sys.settrace(trace)
        output = example.run(Empty)
    finally:
        sys.settrace(None)
    return output, [{"processed": len(mask), "active": int(mask.sum()), "continuation_rgb": tau.sum(0).tolist(),
                     "input_state_bytes": len(mask) * (3 * 8 * 3 + 8 + 1)} for mask, tau in state]


def controls(out):
    report = {"revision": C.git_head(), "cases": {}}
    for label in ("sphere_bounce", "prism_fix", "lens_fix"):
        example = select_batch(prepare(label), 16384)
        original, _ = clock(example.run)
        missing, _ = clock(lambda: example.run(Empty))
        capture, _ = clock(lambda: example.run(Captured))
        records = capture[1].rows
        ((ops, hits), address_stats) = clock(lambda: address_replay(example, records))
        replay, _ = clock(lambda: sink_replay(example, records))
        accum, _ = clock(lambda: index_replay(example, ops))
        audit, counts = active_probe(example)
        stream = [item for args, kw in records for item in (*args, kw["face"]) if not isinstance(item, int)]
        keys = [(int(args[0]), int(args[1])) for args, _ in records]
        jobs = {"F0": example.run, "F1": lambda: example.run(Empty), "F2": lambda: example.run(Captured),
                "F3": lambda: sink_replay(example, records), "F4": lambda: index_replay(example, ops)}
        row = {"timings": defaultdict(list), "prepared_addressing": address_stats, "per_order": counts, "exit": hits,
               "capture_hash": digest(stream), "branch_order_keys": keys,
               "capture_referenced_bytes": sum(t.numel() * t.element_size() for t in stream if torch.is_tensor(t)),
               "preaddressed_referenced_bytes": sum(t.numel() * t.element_size() for entry in ops for t in entry[2:]),
               "map_replay_parity": check(original[2], replay), "accumulation_replay_parity": check(original[2], accum),
               "upstream_ledger_and_rng_exact": all(digest([v[0].exit, v[0].input, v[0].trapped, v[0].lost,
                                                            v[0].masked, v[0].absorbed, v[3].get_state()]) ==
                                                    digest([original[0].exit, original[0].input, original[0].trapped,
                                                            original[0].lost, original[0].masked, original[0].absorbed,
                                                            original[3].get_state()]) for v in (missing, capture, audit))}
        for fn in jobs.values():
            for _ in range(2):
                fn()
        for round in range(5):
            names = list(jobs)
            for name in names[round:] + names[:round]:
                value, sample = clock(jobs[name])
                del value
                row["timings"][name].append(sample)
        if label == "sphere_bounce":
            profile = cProfile.Profile()
            with profile:
                example.run()
                O.sync()
            pstats.Stats(profile).strip_dirs().sort_stats("tottime").dump_stats(str(out.with_suffix(".prof")))
        report["cases"][label] = row
        C.jdump(report, out)
        print("sink", label, row["upstream_ledger_and_rng_exact"], flush=True)
    report["complete"] = True
    C.jdump(report, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tier1", "trace", "complete", "sink", "lock_bounce"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=(*LABELS, "camera"))
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--locked-atoms", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if args.mode == "complete":
            complete(args.out)
        elif args.mode == "sink":
            controls(args.out)
        elif args.mode == "lock_bounce":
            lock_bounce(args.out)
        else:
            execute(args.out, args.mode, args.only, args.deep, args.locked_atoms)
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
