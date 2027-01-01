"""Camera reuse pilots on the original Full HD Spaceship (4 spp, no Global generator).

Visibility uses stationary Source State observations in 4x4 cells, with at
least eight eligible samples and unanimous votes. A moving world box triggers
tracing. The audit traces every query; the skipping arm is explicitly an
approximation. Branch selection uses a current-pose, independent 1 spp pilot;
the top quarter by local direct-light contrast keeps the extra glass/glossy
branches. Compare a camera-only score and the same score normalized by State
radiance. Count pilot generation and selection in edit-to-image time. Use WL161B
references at poses 0/16/32 and camera seeds 1000/2000/3000 for both trials.
These are exploratory comparisons with no adoption threshold.
"""

import argparse
from contextlib import nullcontext
import itertools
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
import torch.nn.functional as F

SIDE, MIN_OBSERVATIONS, PILOT_SEED = 4, 8, 700001
TIMING_FRAMES = range(12, 24)
REFERENCE_DIR = Path("C:/Projects/NRC_Scenes/Scenes/runs")


def make_program(source, folder, name, edits, **defines):
    from coflo.physical.cuda_kernel import Program, _whole

    text = _whole(source, set())
    for before, after in edits:
        text = lib.replace_once(text, before, after)
    return Program(lib.write_overlay(folder / name, text), **defines)


class Visibility:
    def __init__(self, renderer, folder, *, prepare_camera=True):
        from coflo.rendering import kernel_camera
        from coflo.transport.kept_rays import KeptRays

        self.renderer, self.native_camera = renderer, renderer._camera
        self.points = renderer.points
        self.lights = self.points.sky.light.members["chance"].numel()
        self.observed = self.visible = self.labels = self.box = None
        self.action = "native"
        source = self.points.program.path
        self.points.program = make_program(source, folder, "visibility_source.cu", (
            ("struct Rays {", "struct Rays {\n    int *observed, *visible;"),
            ("if (!part_of(scene, sky, P, h, lane, x) || !counts(scene, light, x.A.x, x.lit.d, x.lit.distance)) return;",
             """if (!part_of(scene, sky, P, h, lane, x)) return;
    const bool passed = counts(scene, light, x.A.x, x.lit.d, x.lit.distance);
    if (r.observed && x.lit.light >= 0) {
        const int u = ((2 * (x.A.cell / P.side) + 1) * CELL_SIDE) / (2 * P.side);
        const int v = ((2 * (x.A.cell % P.side) + 1) * CELL_SIDE) / (2 * P.side);
        const size_t bin = ((size_t(x.A.patch) * CELL_SIDE + u) * CELL_SIDE + v) * scene.lights + x.lit.light;
        atomicAdd(r.observed + bin, 1);
        if (passed) atomicAdd(r.visible + bin, 1);
    }
    if (!passed) return;"""),
        ), CELL_SIDE=SIDE)
        source_struct = self.points.program.struct

        def source_fields(name, **values):
            if name == "Rays":
                values.update(observed=None, visible=None)
            return source_struct(name, **values)

        self.points.program.struct = source_fields
        self.native_find = KeptRays._find
        if not prepare_camera:
            return
        self.camera_program = make_program(kernel_camera.SOURCE, folder, "visibility_camera.cu", (
            ("struct View {", "struct View {\n    const int *visibility;"),
            ("struct Waiting {", "struct Waiting {\n    unsigned char *guess, *audit;\n    const float *box;\n    int apply;"),
            ("int pixel, const float *beta, real w, const float *L) {",
             "int pixel, const float *beta, real w, const float *L, int label = 0) {"),
            ("if (k >= W.room) return;", "if (k >= W.room) return;\n    if (W.guess) W.guess[k] = (unsigned char)label;"),
            ("const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;",
             """const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;
        atlas::Spot a;
        const bool tested = view.visibility && apart && !inner && recorded;
        bool known = tested && atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);
        const int *labels = nullptr;
        if (known) {
            const int u = between(int(a.q[0] * CELL_SIDE), 0, CELL_SIDE - 1);
            const int v = between(int(a.q[1] * CELL_SIDE), 0, CELL_SIDE - 1);
            labels = view.visibility + ((size_t(a.patch) * CELL_SIDE + u) * CELL_SIDE + v) * scene.lights;
        }"""),
            ("if (f[0] + f[1] + f[2] > 0) wait(waiting, x, lit.d, lit.distance, int(at), beta, (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf), f);",
             """if (f[0] + f[1] + f[2] > 0)
                    wait(waiting, x, lit.d, lit.distance, int(at), beta,
                         (shared ? share(many * lit.pdf, ways * other) : 1_r) / (many * lit.pdf), f,
                         labels && lit.light >= 0 ? labels[lit.light] : 0);"""),
            ("atlas::Spot a;\n            const size_t slot = size_t(row);\n            bool known = atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);",
             "const size_t slot = size_t(row);\n            if (!tested) known = atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);"),
            ("KERNEL unhidden(unsigned n, Scene scene, Waiting waiting, Sums sums) {",
             """// Union of the moving boxes. Testing a single larger box is conservative.
FN bool hits_union(const float *box, const float4 &a, const float4 &b) {
    if (!box) return false;
    const float o[3] = {a.x, a.y, a.z}, d[3] = {b.x, b.y, b.z};
    float start = 0, end = a.w;
    for (int i = 0; i < 3; ++i) {
        if (fabsf(d[i]) < 1e-20f) {
            if (o[i] < box[i] || o[i] > box[i+3]) return false;
            continue;
        }
        const float x = (box[i] - o[i]) / d[i], y = (box[i+3] - o[i]) / d[i];
        start = fmaxf(start, fminf(x,y)); end = fminf(end, fmaxf(x,y));
    }
    return start <= end;
}

KERNEL unhidden(unsigned n, Scene scene, Waiting waiting, Sums sums) {"""),
            ("const bool taken = pixel < 0, open = passes(scene.world, o, d, 0, a.w, taken ? unsigned(MOVING) : unsigned(ALL));",
             """const bool taken = pixel < 0;
    const int prediction = !taken && waiting.guess ? waiting.guess[lane] : 0;
    const bool guard = prediction && hits_union(waiting.box, a, b);
    const bool candidate = prediction && !guard;
    const bool open = waiting.apply && candidate ? prediction == 1 :
        passes(scene.world, o, d, 0, a.w, taken ? unsigned(MOVING) : unsigned(ALL));
    if (waiting.audit)
        waiting.audit[lane] = guard ? 5 : !candidate ? 0 : prediction == 1 ? (open ? 1 : 3) : (open ? 4 : 2);"""),
        ), SKY=1, WAYS=2, CELL_SIDE=SIDE)
        original_struct = self.camera_program.struct

        def camera_fields(name, **values):
            if name == "View":
                values["visibility"] = self.labels if self.action != "null" else None
            if name == "Waiting":
                room = values["room"]
                values.update(guess=torch.empty(room, dtype=torch.uint8, device="cuda") if self.action != "null" else None,
                              box=self.box,
                              audit=torch.empty(room, dtype=torch.uint8, device="cuda") if self.action == "audit" else None,
                              apply=int(self.action == "skip"))
            return original_struct(name, **values)

        self.camera_program.struct = camera_fields

    def capture(self, kept, kinds, seed, light, rays, lamps):
        if kept.points is self.points and light == 1:  # STOOD, from the source program
            self.observed = torch.zeros((int(self.renderer.carrier.NP) * SIDE ** 2, self.lights),
                                        dtype=torch.int32, device="cuda")
            self.visible = torch.zeros_like(self.observed)
            rays.set(observed=self.observed, visible=self.visible)
            self.labels = None
        return self.native_find(kept, kinds, seed, light, rays, lamps)

    def prepare_labels(self):
        if self.observed is None:
            raise RuntimeError("did not capture stationary source rays")
        if self.labels is None:
            enough = self.observed >= MIN_OBSERVATIONS
            self.labels = torch.where(enough & (self.visible == self.observed), 1,
                                      torch.where(enough & (self.visible == 0), 2, 0)).to(torch.int32)
        moved = self.renderer.tracer.moving_boxes()
        self.box = (torch.from_numpy(np.r_[moved[:, :3].min(0), moved[:, 3:].max(0)]).float().cuda()
                    if len(moved) else None)

    def prepare(self, mode):
        self.action = mode
        if mode == "native":
            self.renderer._camera = self.native_camera
            return
        self.prepare_labels()

        def camera(view, chains):
            cam = self.native_camera(view, chains)
            cam.program = self.camera_program
            return cam

        self.renderer._camera = camera

    def audit(self):
        from coflo.rendering import kernel_camera

        original = kernel_camera.ray_kernel
        queued = []

        def capture(program, name):
            kernel = original(program, name)
            if name != "unhidden":
                return kernel

            def launch(lanes, *args):
                w = args[1]._given
                queued.append((w["audit"], w["count"], w["room"]))
                return kernel(lanes, *args)

            return launch

        with patch.object(kernel_camera, "ray_kernel", capture):
            for _ in range(3):
                queued.clear()
                self.renderer.image(lib.SPP, lib.SEED)
                captured = [(data, int(tally.item()), room) for data, tally, room in queued]
                if captured and all(rows <= room for _, rows, room in captured):
                    break
            else:
                raise RuntimeError("could not audit a complete camera pass")
        count = torch.zeros(6, dtype=torch.int64, device="cuda")
        for data, rows, _ in captured:
            count += torch.bincount(data[:rows].to(torch.int64), minlength=6)
        return dict(zip(("fallback", "open_correct", "dark_correct", "open_wrong", "dark_wrong", "moving_guard"), count.tolist()))


class Branches:
    def __init__(self, renderer, folder):
        from coflo.rendering import kernel_camera

        self.renderer, self.native_camera = renderer, renderer._camera
        self.mask = None
        self.camera_program = make_program(kernel_camera.SOURCE, folder, "branch_camera.cu", (
            ("struct View {", "struct View {\n    const unsigned char *extra;"),
            ("const bool apart = SKY && !narrow, part_ways = WAYS > 1 && narrow && !open_both && !several;",
             "const bool extra = !view.extra || view.extra[pixel];\n        const bool apart = SKY && !narrow, part_ways = extra && WAYS > 1 && narrow && !open_both && !several;"),
            ("const bool both = open_both && !several && (walls ? walls < 2 && depth == first : own);",
             "const bool both = extra && open_both && !several && (walls ? walls < 2 && depth == first : own);"),
        ), SKY=1, WAYS=2)
        original_struct = self.camera_program.struct

        def camera_fields(name, **values):
            if name == "View":
                values["extra"] = self.mask
            return original_struct(name, **values)

        self.camera_program.struct = camera_fields

    def prepare(self, mode):
        self.renderer._camera = self.native_camera
        if mode == "native":
            return
        if mode == "single":
            w, h = self.renderer.adapter.resolution
            self.mask = torch.zeros(w * h, dtype=torch.uint8, device="cuda")
        else:
            # The pilot is separate from the final four samples. Its seed does
            # not participate in that estimator.
            self.renderer.paths = 1
            _, parts = self.renderer.image(1, PILOT_SEED, reconstructor=None)
            self.renderer.paths = 2
            w, h = self.renderer.adapter.resolution

            def luminance(image):
                return (image[:, 0] * .212671 + image[:, 1] * .715160 + image[:, 2] * .072169).float().view(1, 1, h, w)

            direct = luminance(parts["L1"])
            box = lambda y: F.avg_pool2d(y, 3, stride=1, padding=1, count_include_pad=False)
            mean = box(direct)
            contrast = (direct - mean).abs()
            energy = mean + (box(luminance(parts["H"])) if mode == "state" else 0.)
            rank = (contrast / energy.clamp_min(.03)).ravel()
            _, indices = torch.topk(rank, rank.numel() // 4, sorted=False)
            self.mask = torch.zeros_like(rank, dtype=torch.uint8)
            self.mask[indices] = 1

        def camera(view, chains):
            cam = self.native_camera(view, chains)
            cam.program = self.camera_program
            return cam

        self.renderer._camera = camera


@torch.no_grad()
def run(args):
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
    visibility = args.trial.startswith("visibility")
    pilot = Visibility(renderer, folder) if visibility else Branches(renderer, folder)
    modes = ("native", "skip") if visibility else ("native", "single", "camera", "state")
    hook = patch.object(KeptRays, "_find", lambda kept, *a: pilot.capture(kept, *a)) if visibility else nullcontext()

    def build(frame):
        ship.place(path_of(frame))
        renderer.update()

    with hook:
        for warm in range(128):
            if warm >= 20 and renderer.points.standing.count >= renderer.points.standing.passes:
                break
            build(warm % 48)
            renderer.image(1, lib.SEED)
        else:
            raise RuntimeError("Standing light warm-up failed")
        print(f"{args.trial}: {warm} warm-up builds", flush=True)

        if args.trial == "visibility-timing":
            modes = ("native", "null", "skip")
            build(0)
            for mode in modes:
                pilot.prepare(mode)
                renderer.image(lib.SPP, lib.SEED)
            rows = []
            for index, frame in enumerate(TIMING_FRAMES):
                build(frame)
                for k in range(len(modes)):
                    mode = modes[(index + k) % len(modes)]
                    pilot.prepare(mode)
                    result = lib.timed_camera(renderer)
                    if not result["queue_retry"]:
                        rows.append(dict(frame=frame, mode=mode, **result))
            evidence = dict(trial=args.trial, timing=rows, timing_seed=lib.SEED, spp=lib.SPP,
                            medians={m: {k: statistics.median(x[k] for x in rows if x["mode"] == m)
                                         for k in ("first_hit_ms", "unhidden_ms", "shadow_queries")} for m in modes})
            with args.out.open("x", encoding="utf8") as stream:
                json.dump(evidence, stream, indent=2)
            print(evidence["medians"], flush=True)
            return

        audit = []
        if args.trial == "visibility":
            for frame in lib.QUALITY_FRAMES:
                build(frame)
                pilot.prepare("audit")
                audit.append(dict(frame=frame, **pilot.audit()))
            print("audit", audit, flush=True)
        for mode in modes:
            for frame in range(3):
                build(frame)
                pilot.prepare(mode)
                renderer.image(lib.SPP, lib.SEED)

        timing, quality, mask_comparison, refs = [], [], [], {}
        for index, frame in enumerate(TIMING_FRAMES):
            for mode in itertools.islice(itertools.cycle(modes), index % len(modes), index % len(modes) + len(modes)):
                # Every arm measures an edit from the previous pose, including
                # relation updates that a repeated build of the same pose skips.
                build(frame - 1)
                torch.cuda.synchronize()
                previous_revision = renderer.carrier.pose_revision
                start = time.perf_counter()
                build(frame)
                if renderer.carrier.pose_revision == previous_revision:
                    raise RuntimeError("timed pose did not change")
                ready = torch.cuda.Event(enable_timing=True)
                done = torch.cuda.Event(enable_timing=True)
                ready.record()
                pilot.prepare(mode)
                done.record()
                renderer.image(lib.SPP, lib.SEED)
                torch.cuda.synchronize()
                timing.append(dict(frame=frame, mode=mode, edit_to_image_ms=1000 * (time.perf_counter() - start),
                                   guide_phase_ms=ready.elapsed_time(done)))
        for frame in lib.QUALITY_FRAMES:
            path = REFERENCE_DIR / f"fhd_reference_{frame}.npz"
            refs[str(path)] = lib.sha(path)
            with np.load(path) as file:
                reference = torch.from_numpy(file[f"frame_{frame}"].reshape(-1, 3)).cuda()
            build(frame)
            masks = {}
            for mode in modes:
                pilot.prepare(mode)
                if args.trial == "branches" and mode in ("camera", "state"):
                    masks[mode] = pilot.mask
                for seed in lib.QUALITY_SEEDS:
                    image, parts = renderer.image(lib.SPP, seed)
                    assert parts["reconstructed"]
                    raw = parts["EMIT"] + parts["L1"] + parts["H"]
                    quality.append(dict(frame=frame, seed=seed, mode=mode,
                                        raw=lib.scores(raw, reference), recon=lib.scores(image, reference)))
            if masks:
                mask_comparison.append(dict(frame=frame, changed_pixels=int((masks["camera"] != masks["state"]).sum()),
                                            total_pixels=masks["state"].numel()))

    medians = {m: {k: statistics.median(x[k] for x in timing if x["mode"] == m)
                   for k in ("edit_to_image_ms", "guide_phase_ms")} for m in modes}
    print(args.trial, medians, flush=True)
    evidence = dict(trial=args.trial, revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=lib.REPO, text=True).strip(),
                    network_sha256=lib.sha(net), references=refs, gpu=torch.cuda.get_device_name(),
                    resolution=[1920, 1080], spp=lib.SPP, warm=warm, timing_seed=lib.SEED,
                    timed_edit="previous pose to measured pose for each arm",
                    timing=timing, quality=quality, audit=audit, mask_comparison=mask_comparison, medians=medians)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(evidence, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=("visibility", "branches", "visibility-timing"))
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.out.exists():
        parser.error(f"output already exists: {arguments.out}")
    run(arguments)
