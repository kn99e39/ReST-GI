"""Exploratory emitter-guide A/B on the original Full HD Spaceship.

Both arms use 4 spp, two narrow-lobe paths, the same camera seeds, no learned
Global generator, the scene Reconstructor, and serialized state/image calls.
The guided arm tags existing Source State rays and builds a new 4x4-per-patch
CDF each frame. No visibility queries are suppressed. Physical paths and both
MIS densities stay aligned. Timing includes guide construction. Independent
WL161B references score held-out poses 0, 16, 32 at three camera seeds, with and
without reconstruction. This pilot has no adoption threshold.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO), str(REPO / "experiments/coflo158")]

import numpy as np
import torch

SIDE, SPP, SEED = 4, 4, 1000
QUALITY_FRAMES, QUALITY_SEEDS = (0, 16, 32), (1000, 2000, 3000)
TIMING_FRAMES = range(12, 36)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one CUDA anchor: {old}")
    return text.replace(old, new, 1)


def write_overlay(path, text):
    if path.exists():
        if path.read_text(encoding="utf8") != text:
            raise ValueError(f"Different overlay already exists: {path}")
    else:
        path.write_text(text, encoding="utf8", newline="\n")
    return path


def source_overlay(path, directory):
    from coflo.physical.cuda_kernel import _whole

    text = _whole(path, set())
    text = replace_once(text, "struct Rays {", "struct Rays {\n    int *emitter;")
    text = replace_once(text, "r.patch[k] = x.A.patch,", "r.emitter[k] = x.lit.light;\n    r.patch[k] = x.A.patch,")
    return write_overlay(directory / "guided_source.cu", text + "\n" + (HERE / "emitter_guide.cuh").read_text(encoding="utf8"))


def camera_overlay(path, directory):
    from coflo.physical.cuda_kernel import _whole

    text = _whole(path, set())
    edits = (
        ("struct View {", "struct View {\n    const float *emitter_cdf;"),
        ("FN Lit towards_sun(const Scene &scene, const SkyLight &K, vec p, real pick, real r1, real r2, bool again = false) {",
         """FN real guide_probability(const float *cdf, int light) {
    return cdf[light] - (light ? cdf[light - 1] : 0.f);
}
FN Lit towards_sun(const Scene &scene, const SkyLight &K, vec p, real pick, real r1, real r2,
                   bool again = false, const float *guide = nullptr) {"""),
        ("out.light = sun_choice(scene, K, p).pick(pick, chance);",
         """if (guide) {
        out.light = chosen(guide, scene.lights, pick);
        chance = guide_probability(guide, out.light);
        if (!(chance > 0)) return out;
    } else out.light = sun_choice(scene, K, p).pick(pick, chance);"""),
        ("FN real sun_density(const Scene &scene, const SkyLight &K, vec d, vec from) {",
         "FN real sun_density(const Scene &scene, const SkyLight &K, vec d, vec from, const float *guide = nullptr) {"),
        ("return sun_choice(scene, K, from).of(scene.sky_light) * between_nodes",
         "return (guide ? guide_probability(guide, scene.sky_light) : sun_choice(scene, K, from).of(scene.sky_light)) * between_nodes"),
        ("FN real sun_density(const Scene &scene, const SkyLight &K, const Surface &x, vec from) {\n    return x.light < 0 ? 0_r : towards_density(scene, sun_choice(scene, K, from), x, from);",
         """FN real sun_density(const Scene &scene, const SkyLight &K, const Surface &x, vec from, const float *guide = nullptr) {
    if (x.light < 0) return 0;
    if (!guide) return towards_density(scene, sun_choice(scene, K, from), x, from);
    const vec way = x.p - from;
    const real square = dot(way, way), cosine = -dot(way, x.n) / sqrt(square);
    return cosine > 0 ? guide_probability(guide, x.light) * square /
        (cosine * scene.glow[size_t(x.light) * G_COLUMNS + G_AREA]) : 0;"""),
        ("vec part_from = eye;", "vec part_from = eye;\n    const float *part_guide = nullptr;"),
        ("sun_density(scene, sky, way, part_from)", "sun_density(scene, sky, way, part_from, part_guide)"),
        ("sun_density(scene, sky, x, part_from)", "sun_density(scene, sky, x, part_from, part_guide)"),
        ("const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;",
         """const int asks = apart ? view.suns : part_ways ? WAYS : 1, ways = part_ways ? WAYS : 1;
        atlas::Spot a;
        const bool tested = view.emitter_cdf && apart && !inner && recorded;
        bool known = tested && atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);
        const float *guide = nullptr;
        if (known) {
            const int u = between(int(a.q[0] * GUIDE_SIDE), 0, GUIDE_SIDE - 1);
            const int v = between(int(a.q[1] * GUIDE_SIDE), 0, GUIDE_SIDE - 1);
            const size_t cell = (size_t(a.patch) * GUIDE_SIDE + u) * GUIDE_SIDE + v;
            const float *c = view.emitter_cdf + cell * scene.lights;
            if (c[scene.lights - 1] > 0) guide = c;
        }"""),
        ("towards_sun(scene, sky, x.p, to_light.x, 0, to_light.y, true)",
         "towards_sun(scene, sky, x.p, to_light.x, 0, to_light.y, true, guide)"),
        ("atlas::Spot a;\n            const size_t slot = size_t(row);\n            bool known = atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);",
         "const size_t slot = size_t(row);\n            if (!tested) known = atlas::met(hits, scene.pose + 12 * size_t(x.shape), hit.prim, float(hit.u), float(hit.v), back, a);"),
        ("part_from = x.p, part_own = ways", "part_from = x.p, part_guide = guide, part_own = ways"),
        ("part_from = next.from, part_own = next.own", "part_from = next.from, part_guide = nullptr, part_own = next.own"),
    )
    for old, new in edits:
        text = replace_once(text, old, new)
    return write_overlay(directory / "guided_camera.cu", text)


class Guide:
    def __init__(self, renderer, directory):
        from coflo.physical.cuda_kernel import Program
        from coflo.rendering import kernel_camera as camera

        self.renderer = renderer
        self.points = renderer.points
        if self.points.sky is None or self.points.standing is None:
            raise ValueError("This pilot requires the kept-ray source with sky maps")
        self.base = self.points.sky.light.members["chance"]
        self.lights = self.base.numel()
        if self.lights < 2 or self.lights > 16:
            raise ValueError(f"Pilot expects 2 to 16 emitters, found {self.lights}")
        source = source_overlay(self.points.program.path, directory)
        camera_source = camera_overlay(camera.SOURCE, directory)
        self.program = self.points.program = Program(source, GUIDE_SIDE=SIDE)
        self.camera_program = Program(camera_source, SKY=1, WAYS=2, GUIDE_SIDE=SIDE)
        self._camera = renderer._camera
        self._camera_struct = self.camera_program.struct
        self.camera_program.struct = self.camera_struct
        self.table = self.static = self.identity = None

    def camera_struct(self, name, **values):
        if name == "View":
            values["emitter_cdf"] = self.table
        return self._camera_struct(name, **values)

    def camera(self, view, chains):
        camera = self._camera(view, chains)
        camera.program = self.camera_program
        return camera

    def attach_camera(self):
        self.camera_program.struct = self.camera_struct
        self.renderer._camera = self.camera

    def build(self):
        kept = self.points._kept
        if self.points.sky.revision != self.renderer.carrier.pose_revision or kept.rays is None:
            raise RuntimeError("Source State is not ready at this pose")
        bins = int(self.renderer.carrier.NP) * SIDE ** 2
        args = self.points.side, self.lights
        if self.identity is not kept.rays:
            self.identity = kept.rays
            self.static = torch.zeros((bins, self.lights), dtype=torch.float32, device=self.base.device)
            self.program.guide_accumulate(kept.count, kept.rays, None, 1., *args, self.static)
        hist = self.static.clone()
        if kept.stopped:
            self.program.guide_accumulate(kept.stopped, kept.rays, kept._stopped, -1., *args, hist)
        for fresh in kept.fresh:
            self.program.guide_accumulate(fresh.room, fresh.rays, None, 1., *args, hist)
        self.table = torch.empty_like(hist)
        self.program.guide_pack(bins, hist, self.base, self.lights, self.table)


def ray_tags(original):
    def tagged(kept, room, ways):
        rays, held = original(kept, room, ways)
        held["emitter"] = torch.empty(room, dtype=torch.int32, device=kept.points.car.device)
        rays.set(emitter=held["emitter"])
        return rays, held
    return tagged


def timed_camera(renderer):
    from coflo.rendering import kernel_camera

    original = kernel_camera.ray_kernel
    calls = []

    def instrument(program, name):
        kernel = original(program, name)
        if name not in ("first_hit", "unhidden"):
            return kernel

        def launch(lanes, *args):
            start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            kernel(lanes, *args)
            finish.record()
            waiting = args[1]._given if name == "unhidden" else None
            calls.append((name, start, finish, waiting["count"] if waiting else None,
                          waiting["room"] if waiting else None))
        return launch

    with patch.object(kernel_camera, "ray_kernel", instrument):
        _, parts = renderer.image(SPP, SEED)
    torch.cuda.synchronize()
    assert parts["reconstructed"] and calls
    queries = [int(count.item()) for _, _, _, count, _ in calls if count is not None]
    limits = [room for _, _, _, _, room in calls if room is not None]
    return dict(first_hit_ms=sum(a.elapsed_time(b) for n, a, b, _, _ in calls if n == "first_hit"),
                unhidden_ms=sum(a.elapsed_time(b) for n, a, b, _, _ in calls if n == "unhidden"),
                shadow_queries=sum(queries), queue_retry=any(n > cap for n, cap in zip(queries, limits)))


def diagnose(renderer, guide, build):
    """Time camera variants on the very same held state, in rotating order."""
    native = guide._camera
    arms = ("native", "null_guide", "guided")
    frames = []
    for index, frame in enumerate(TIMING_FRAMES):
        build(frame)
        guide.build()
        table = guide.table
        row = {}
        for k in range(len(arms)):
            arm = arms[(index + k) % len(arms)]
            renderer._camera = native if arm == "native" else guide.camera
            guide.table = table if arm == "guided" else None
            row[arm] = timed_camera(renderer)
        assert row["native"]["shadow_queries"] == row["null_guide"]["shadow_queries"]
        assert not any(x["queue_retry"] for x in row.values())
        frames.append(dict(frame=frame, **row))
    return dict(frames=frames,
                median={arm: {k: statistics.median(f[arm][k] for f in frames)
                              for k in ("first_hit_ms", "unhidden_ms", "shadow_queries")}
                        for arm in arms})


def scores(image, reference):
    def shown(z):
        z = z.clamp(0, 1)
        return torch.where(z <= .0031308, 12.92 * z, 1.055 * z.clamp_min(1e-12).pow(1 / 2.4) - .055)

    return dict(psnr=float(-10 * (shown(image) - shown(reference)).square().mean().log10()),
                linear_relative_mse=float((image - reference).square().mean() / reference.square().mean()),
                mean_light_ratio=float(image.mean() / reference.mean()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def run(args):
    os.environ.update(COFLO158_PATHS="2", COFLO158_BUDGET="256")
    from ship import Ship, path_of
    from coflo.transport.kept_rays import KeptRays

    directory = args.out.parent
    directory.mkdir(parents=True, exist_ok=True)
    ship = Ship(True, size=(1920, 1080)).compile()
    canopy = ship.canopy()
    ship.place(path_of(0), mitsuba=True)
    net = REPO / "results/spaceship/reconstructor_paths.pt"
    renderer = ship.renderer(None, medium=canopy, chains=dict(count=1 << 20), reconstructor=str(net))
    guide = Guide(renderer, directory) if args.mode != "baseline" else None

    def build(frame):
        ship.place(path_of(frame))
        renderer.update()

    for warm in range(128):
        if warm >= 20 and renderer.points.standing.count >= renderer.points.standing.passes:
            break
        build(warm % 48)
        renderer.image(1, SEED)
    else:
        raise RuntimeError("Standing light warm-up failed")
    print(f"{args.mode}: {warm} warm-up builds", flush=True)

    if guide is not None:
        baseline = renderer.image(SPP, SEED)[0]
        guide.attach_camera()
        disabled = renderer.image(SPP, SEED)[0]
        torch.testing.assert_close(disabled, baseline, atol=1e-6, rtol=1e-6)
        del baseline, disabled
        guide.build()
        cdf = guide.table
        good = cdf[:, -1] > 0
        assert bool(good.any()) and torch.all(cdf[good, -1] == 1)
        differences = torch.diff(cdf[good], dim=1, prepend=torch.zeros_like(cdf[good, :1]))
        assert torch.all(differences[:, guide.base > 0] > 0)
        print(f"{args.mode}: {int(good.sum())} of {len(cdf)} cells had a usable guide in the setup frame", flush=True)

    if args.mode == "diagnose":
        evidence = diagnose(renderer, guide, build)
        evidence.update(mode=args.mode, seed=SEED, spp=SPP, warm_builds=warm, network_sha256=sha(net),
                        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip())
        with args.out.open("x", encoding="utf8") as stream:
            json.dump(evidence, stream, indent=2)
            stream.write("\n")
        print(json.dumps(evidence["median"]), flush=True)
        return

    for frame in range(4):
        build(frame)
        if guide is not None:
            guide.build()
        renderer.image(SPP, SEED)
    timing, camera = [], []
    for frame in TIMING_FRAMES:
        torch.cuda.synchronize()
        start = time.perf_counter()
        build(frame)
        if guide is not None:
            guide.build()
        renderer.image(SPP, SEED)
        torch.cuda.synchronize()
        timing.append(dict(frame=frame, wall_ms=(time.perf_counter() - start) * 1000))
    for frame in TIMING_FRAMES:
        build(frame)
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        if guide is not None:
            guide.build()
        b.record()
        sample = timed_camera(renderer)
        camera.append(dict(frame=frame, guide_ms=a.elapsed_time(b) if guide else 0., **sample))
    assert all(not f["queue_retry"] for f in camera)

    quality, refs = [], {}
    for frame in QUALITY_FRAMES:
        path = args.references / f"fhd_reference_{frame}.npz"
        refs[str(path)] = sha(path)
        with np.load(path) as file:
            reference = torch.from_numpy(file[f"frame_{frame}"].reshape(-1, 3)).cuda()
        build(frame)
        if guide is not None:
            guide.build()
        for seed in QUALITY_SEEDS:
            image, parts = renderer.image(SPP, seed)
            raw = parts["EMIT"] + parts["L1"] + parts["H"]
            quality.append(dict(frame=frame, seed=seed, raw=scores(raw, reference), recon=scores(image, reference)))

    median = {k: statistics.median(f[k] for f in camera)
              for k in ("guide_ms", "first_hit_ms", "unhidden_ms", "shadow_queries")}
    median["wall_ms"] = statistics.median(f["wall_ms"] for f in timing)
    result = dict(mode=args.mode, revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                  gpu=torch.cuda.get_device_name(), seed=SEED, spp=SPP, scene="original Spaceship", resolution=[1920, 1080],
                  paths=2, learned_generator=False, warm_builds=warm, network_sha256=sha(net), references=refs,
                  peak_torch_reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
                  median=median, timing=timing, camera=camera, quality=quality)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(median), flush=True)


def main():
    from coflo.transport.kept_rays import KeptRays

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "guided", "diagnose"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--references", type=Path, default=Path("C:/Projects/NRC_Scenes/Scenes/runs"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.mode != "baseline":
        with patch.object(KeptRays, "_rays", ray_tags(KeptRays._rays)):
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
