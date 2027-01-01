"""Approved visibility follow-up, original Full HD Spaceship at 4 spp.

Use the preceding stationary visibility classifier (4x4 cells, eight unanimous
source observations, moving-box guard). This experiment changes where it runs:
first_hit writes only a compact hit-record/emitter tag. Compare native, tag-only,
fused shadow classification and compacted shadow work. The candidate buffer is
still populated, but compact mode issues BVH work only for retained indices.
Time the actual previous-pose edit through reconstruction, in rotating order.
Use the same three WL161B reference poses and camera seeds as the preceding pilot.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch

import emitter_guide as lib
import numpy as np
import torch
from state_camera_trials import REFERENCE_DIR, SIDE, TIMING_FRAMES, Visibility

MODES = ("native", "tag", "fused", "compact")


def program_for(folder):
    from coflo.physical.cuda_kernel import Program, _whole
    from coflo.rendering import kernel_camera

    text = _whole(kernel_camera.SOURCE, set())
    edits = (
        ("struct Waiting {", "struct Waiting {\n    int *tag;"),
        ("int pixel, const float *beta, real w, const float *L) {",
         "int pixel, const float *beta, real w, const float *L, int tag = -1) {"),
        ("if (k >= W.room) return;", "if (k >= W.room) return;\n    W.tag[k] = tag;"),
        ("const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;",
         """const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;
        const int row = !narrow && recorded ? atomicAdd(records.count, 1) : records.room;
        const int read_tag = apart && row < records.room && row < (1 << 27) ? row << 4 : -1;"""),
        ("if (f[0] + f[1] + f[2] > 0) wait(waiting, x, lit.d, lit.distance, int(at), beta, (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf), f);",
         """if (f[0] + f[1] + f[2] > 0)
                    wait(waiting, x, lit.d, lit.distance, int(at), beta,
                         (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf), f,
                         read_tag >= 0 && lit.light >= 0 && lit.light < 16 ? read_tag | lit.light : -1);"""),
        ("// the read point: its record, and the light that the chains bring there\n        const int row = !narrow && recorded ? atomicAdd(records.count, 1) : records.room;",
         "// the read point: its record, and the light that the chains bring there"),
    )
    for before, after in edits:
        text = lib.replace_once(text, before, after)
    helpers = Path(__file__).with_suffix(".cuh").read_text(encoding="utf8")
    return Program(lib.write_overlay(folder / "deferred_visibility.cu", text + "\n" + helpers), SKY=1, WAYS=2, CELL_SIDE=SIDE)


class DeferredVisibility(Visibility):
    def __init__(self, renderer, folder):
        super().__init__(renderer, folder, prepare_camera=False)
        self.program = program_for(folder)
        original_struct = self.program.struct

        def fields(name, **values):
            if name == "Waiting":
                values["tag"] = torch.empty(values["room"], dtype=torch.int32, device="cuda")
            return original_struct(name, **values)

        self.program.struct = fields

    def prepare(self, mode):
        if mode == "native":
            self.renderer._camera = self.native_camera
        else:
            self.renderer._camera = self.camera_with_tags
        if mode in ("fused", "compact"):
            self.prepare_labels()

    def camera_with_tags(self, view, chains):
        camera = self.native_camera(view, chains)
        camera.program = self.program
        return camera

    @contextmanager
    def instrument(self, mode, timing, audit=None):
        from coflo.rendering import kernel_camera

        original = kernel_camera.ray_kernel
        records = None
        events = []
        queues = []

        def time_call(name, kernel, *args):
            if not timing:
                return kernel(*args)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = kernel(*args)
            end.record()
            events.append((name, start, end))
            return result

        def launch_for(program, name):
            kernel = original(program, name)
            if name == "first_hit":
                def first(lanes, *args):
                    nonlocal records
                    records = args[-3]
                    return time_call("first_hit_ms", kernel, lanes, *args)
                return first
            if name != "unhidden":
                return kernel

            def shadow(lanes, scene, waiting, sums):
                compacted = None
                if program is not self.program or mode == "tag":
                    time_call("shadow_ms", kernel, lanes, scene, waiting, sums)
                else:
                    visibility = self.program.struct("VisibilityData", labels=self.labels, box=self.box, lights=self.lights)
                    if audit is not None:
                        original(program, "audit_shadow")(lanes, scene, waiting, records, visibility, audit)
                        kernel(lanes, scene, waiting, sums)
                    elif mode == "fused":
                        time_call("shadow_ms", original(program, "shadow_fused"), lanes, scene, waiting, sums, records, visibility)
                    elif mode == "compact":
                        compacted = torch.zeros(1, dtype=torch.int32, device="cuda")
                        entries = torch.empty(lanes, dtype=torch.int32, device="cuda")
                        listing = program.struct("ShadowList", entry=entries, count=compacted)
                        time_call("classify_ms", program.classify_shadow, lanes, waiting, sums, records, visibility, listing)
                        time_call("shadow_ms", original(program, "shadow_indexed"), lanes, scene, waiting, sums, listing)
                    else:
                        raise ValueError(mode)
                if timing:
                    queues.append((waiting._given["count"], lanes, compacted))
            return shadow

        with patch.object(kernel_camera, "ray_kernel", launch_for):
            yield events, queues

    def image(self, mode, seed):
        if mode in ("native", "tag"):
            return self.renderer.image(lib.SPP, seed)
        with self.instrument(mode, timing=False):
            return self.renderer.image(lib.SPP, seed)

    def timing_broken_down(self, mode):
        with self.instrument(mode, timing=True) as (events, queues):
            _, parts = self.renderer.image(lib.SPP, lib.SEED)
        torch.cuda.synchronize()
        assert parts["reconstructed"] and queues
        counts = [int(filled.item()) for filled, _, _ in queues]
        timings = {k: sum(a.elapsed_time(b) for name, a, b in events if name == k)
                   for k in ("first_hit_ms", "classify_ms", "shadow_ms")}
        issued = None if mode == "fused" else sum(int(left.item()) if left is not None else n
                                                for n, (_, _, left) in zip(counts, queues))
        return dict(**timings, queued=sum(counts), issued=issued,
                    queue_retry=any(n > room for n, (_, room, _) in zip(counts, queues)))


@torch.no_grad()
def run(args, *, pilot_type=DeferredVisibility, modes=MODES,
        image_checks=(("native", "tag"), ("fused", "compact")), quality_modes=("native", "fused", "compact"),
        image_comparisons=(), audit_mode=None):
    os.environ.update(COFLO158_PATHS="2", COFLO158_BUDGET="256")
    from ship import Ship, path_of
    from coflo.transport.kept_rays import KeptRays

    folder = args.out.parent
    folder.mkdir(parents=True, exist_ok=True)
    ship = Ship(True, size=(1920, 1080)).compile()
    canopy = ship.canopy()
    ship.place(path_of(0), mitsuba=True)
    net = lib.REPO / "results/spaceship/reconstructor_paths.pt"
    renderer = ship.renderer(None, medium=canopy, chains=dict(count=1 << 20), reconstructor=str(net))
    pilot = pilot_type(renderer, folder)

    def build(frame):
        ship.place(path_of(frame))
        renderer.update()

    with patch.object(KeptRays, "_find", lambda kept, *a: pilot.capture(kept, *a)):
        for warm in range(128):
            if warm >= 20 and renderer.points.standing.count >= renderer.points.standing.passes:
                break
            build(warm % 48)
            renderer.image(1, lib.SEED)
        else:
            raise RuntimeError("Standing light warm-up failed")
        print(f"{warm} warm-up builds", flush=True)

        build(0)
        check, check_parts = {}, {}
        for mode in modes:
            pilot.prepare(mode)
            check[mode], parts = pilot.image(mode, lib.SEED)
            check_parts[mode] = {key: parts[key] for key in ("EMIT", "L1", "H")}
        equivalence = []
        for left, right in (*image_checks, *image_comparisons):
            stats = {}
            for key in ("EMIT", "L1", "H", "recon"):
                a, b = (check[left], check[right]) if key == "recon" else (check_parts[left][key], check_parts[right][key])
                absolute = (a - b).abs()
                stats[key] = dict(max_abs=float(absolute.max()), mean_abs=float(absolute.mean()),
                                  off=int(torch.count_nonzero(~torch.isclose(a, b, atol=1e-6, rtol=1e-6))))
            print(f"Image check {left}/{right}: {stats}", flush=True)
            if (left, right) in image_checks:
                torch.testing.assert_close(check[left], check[right], atol=1e-6, rtol=1e-6)
            equivalence.append(dict(left=left, right=right, **stats))
        del check, check_parts, parts

        wall, kernels, quality, audits, refs = [], [], [], [], {}
        held_checks = [(a, b) for a, b in image_checks if a in quality_modes and b in quality_modes]
        checked_modes = {mode for pair in held_checks for mode in pair}
        for i, frame in enumerate(TIMING_FRAMES):
            for j in range(len(modes)):
                mode = modes[(i + j) % len(modes)]
                build(frame - 1)
                previous = renderer.carrier.pose_revision
                torch.cuda.synchronize()
                started = time.perf_counter()
                build(frame)
                assert renderer.carrier.pose_revision != previous
                pilot.prepare(mode)
                pilot.image(mode, lib.SEED)
                torch.cuda.synchronize()
                wall.append(dict(frame=frame, mode=mode, ms=1e3 * (time.perf_counter() - started)))
        for i, frame in enumerate(TIMING_FRAMES):
            build(frame)
            for j in range(len(modes)):
                mode = modes[(i + j) % len(modes)]
                pilot.prepare(mode)
                sample = pilot.timing_broken_down(mode)
                if not sample["queue_retry"]:
                    kernels.append(dict(frame=frame, mode=mode, **sample))
        common = set.intersection(*(set(x["frame"] for x in kernels if x["mode"] == mode) for mode in modes))
        assert common
        print(f"Kernel timing complete: {len(common)} paired frames", flush=True)

        for frame in lib.QUALITY_FRAMES:
            path = REFERENCE_DIR / f"fhd_reference_{frame}.npz"
            refs[str(path)] = lib.sha(path)
            with np.load(path) as file:
                reference = torch.from_numpy(file[f"frame_{frame}"].reshape(-1, 3)).cuda()
            build(frame)
            for seed in lib.QUALITY_SEEDS:
                held = {}
                for mode in quality_modes:
                    pilot.prepare(mode)
                    image, parts = pilot.image(mode, seed)
                    assert parts["reconstructed"]
                    raw = parts["EMIT"] + parts["L1"] + parts["H"]
                    quality.append(dict(frame=frame, mode=mode, seed=seed,
                                        raw=lib.scores(raw, reference), recon=lib.scores(image, reference)))
                    if mode in checked_modes:
                        held[mode] = raw, image
                    if mode == audit_mode:
                        ledger = torch.zeros(4, dtype=torch.int32, device="cuda")
                        with pilot.instrument("compact", timing=False, audit=ledger):
                            renderer.image(lib.SPP, seed)
                        passed, false_open, blocked, false_blocked = ledger.tolist()
                        audits.append(dict(frame=frame, seed=seed, passed=passed, blocked=blocked,
                                           false_open=false_open, false_blocked=false_blocked))
                for left, right in held_checks:
                    for a, b in zip(held[left], held[right]):
                        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

    summary = {}
    for mode in modes:
        paired = [x for x in kernels if x["mode"] == mode and x["frame"] in common]
        summary[mode] = dict(wall_ms=statistics.median(x["ms"] for x in wall if x["mode"] == mode),
                             **{k: statistics.median(x[k] for x in paired)
                                for k in paired[0] if k not in ("frame", "mode", "queue_retry") and paired[0][k] is not None})
    evidence = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=lib.REPO, text=True).strip(),
                    network_sha256=lib.sha(net), references=refs, gpu=torch.cuda.get_device_name(),
                    resolution=[1920, 1080], spp=lib.SPP, warm=warm, timing_seed=lib.SEED,
                    paired_kernel_frames=sorted(common), wall=wall, kernels=kernels, quality=quality,
                    equivalence=equivalence, visibility_audits=audits, summary=summary)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(evidence, stream, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.out.exists():
        parser.error(f"output already exists: {arguments.out}")
    run(arguments)
