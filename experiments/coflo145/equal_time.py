"""WL145 measurement: image error against seconds per image, the canonical first-hit camera on a held state against a
path tracer.

Scene configuration and measurement only; every mechanism is canonical code (coflo/), and the CoFLO rows run through
the canonical entry point coflo.rendering.first_hit.FirstHitRenderer (update() after an edit, image() for every
image). All-diffuse room fixture, rest pose, one view, at each resolution:

  reference    Mitsuba path integrator, two independent halves, orders <= D - 1 (D = 8: what the production
               composition holds at the first hit)
  path tracer  the same integrator at --path-spp samples a pixel: seconds per image and error
  CoFLO        the state R = single + explicit + learned of the production composition on the link relation
               (link coupling, responses in rotation form, trained generator L_1 of WL145 dev3), built once as one
               state (FirstHitRenderer.update; --composition parts builds the three parts by hand, adds them and
               hands the sum to the renderer); the
               camera's first-hit pass and the read at --spp samples a pixel: seconds per image and error;
               the same with a read record for --reads samples of each pixel only (trace_first(reads=)), at
               --reads-spp samples a pixel for the camera's own part
  direct only  the path integrator limited to emitters and direct light (max_depth 2): seconds per image, the same
               light transport as the camera's own part (a point of comparison, not a CoFLO result)
  edit         seconds from a rigid edit to that state (relation update .. assemble), median of the edits

Seconds are medians over the runs after a warm-up run, the error is the mean over those runs (each has its own
seed). The update of the Mitsuba scene after an edit is not timed (a path tracer pays it as well).

    python equal_time.py <out folder> [--resolution 256 1440] [--spp 1 4 8 16 64 256] [--path-spp 1 2 4 8 16 .. 1024]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, torch                                                     # noqa: E402
import mitsuba as mi                                                            # noqa: E402
from compose_profile import Clock, one_state, parts                             # noqa: E402
from first_hit_readout import LINKS, PASS, Scene, compare, generator, reference  # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                          # noqa: E402
from coflo.transport.field import FunctionalField                               # noqa: E402
from coflo.transport.links import move                                          # noqa: E402

EDITS = ("cube_turn", "rest", "cube_turn", "rest")          # ends at rest, where the images are taken


def summary(runs):
    """Median seconds and mean error of the runs after the warm-up run."""
    kept = runs[1:]
    out = {k: float(np.median([r[k] for r in kept])) for k in kept[0] if k.startswith("seconds")}
    out.update(rmse=float(np.mean([r["rmse"] for r in kept])), mean=float(np.mean([r["mean"] for r in kept])), runs=runs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--setting", default="level1")
    ap.add_argument("--composition", default="one_state", choices=["one_state", "parts"])
    ap.add_argument("--resolution", type=int, nargs="+", default=[256, 1440])
    ap.add_argument("--spp", type=int, nargs="+", default=[1, 4, 8, 16, 64, 256], help="camera samples a pixel")
    ap.add_argument("--reads", type=int, default=1, help="samples a pixel with a read record in the second camera series")
    ap.add_argument("--reads-spp", type=int, nargs="+", default=[4, 8, 16, 64, 256], help="camera samples a pixel of that series")
    ap.add_argument("--path-spp", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    ap.add_argument("--reference-spp", type=int, default=2048, help="per half")
    ap.add_argument("--runs", type=int, default=4, help="the first one is a warm-up")
    ap.add_argument("--max-samples", type=int, default=1 << 24, help="camera settings with more samples an image are left out")
    ap.add_argument("--seed", type=int, default=145950)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B.add_placements("test", 8, 145300)
    depth = B.DEPTH - 1
    sc = Scene("diffuse", "rest", 256)
    car = sc.carrier
    net, local = generator(sc)
    renderer = FirstHitRenderer(sc.adapter, car, sc.ops, sc.spatial, net, local, links=LINKS[a.setting])
    coupling = renderer.coupling

    def state(clock, edited=True):
        """The state at the carrier's poses, held by the renderer."""
        if a.composition == "one_state":
            return one_state(renderer, clock)
        if edited:
            coupling.update(); clock("update")
        R = parts(sc, coupling, renderer.operators, net, local, clock)
        renderer.hold(FunctionalField(car, 5, 11, values=R))

    state(Clock(), edited=False)                                                # warm-up at rest
    edits, at = [], "rest"
    for pose in EDITS:
        clock = Clock()
        for obj in ("sphere", "cube"):
            move(car, obj, L.POSES[at][obj], L.POSES[pose][obj])
        clock("set_pose")
        state(clock)
        edits.append(dict(pose=pose, seconds=clock.rows, total=sum(clock.rows.values())))
        at = pose
    res_out = {}
    result = dict(args=vars(a), reference_depth=depth, entries=len(coupling.rel.row), source_entries=len(coupling.src.row),
                  edit=dict(edits=edits, median_total=float(np.median([e["total"] for e in edits[1:]]))), resolutions=res_out)
    print("edit to state, ms", round(1000 * result["edit"]["median_total"], 1), flush=True)
    for res in a.resolution:
        view = Scene("diffuse", "rest", res)
        ref_file = out / f"reference_{res}_depth{depth}.npz"
        if not ref_file.exists():
            t0 = time.perf_counter()
            r_ = reference(view.scene, depth, a.reference_spp, a.seed + 7)
            np.savez_compressed(ref_file, reference=r_.astype(np.float32), seconds=time.perf_counter() - t0)
        ref = np.load(ref_file)["reference"].astype(np.float64)
        ra, rb = ref[0, 0], ref[1, 0]
        images = dict(reference=((ra + rb) / 2).astype(np.float32))
        row = res_out[str(res)] = dict(pixels=int(ra.shape[0]), camera={}, camera_reads={}, path_tracer={}, direct_only={})
        settings = [(spp, None) for spp in a.spp if spp * ra.shape[0] <= a.max_samples] + [(spp, a.reads) for spp in a.reads_spp if spp > a.reads]
        for spp, reads in settings:
            runs = []
            for k in range(a.runs):
                image, info = renderer.image(spp, L.CAMERA_SEED + k, adapter=view.adapter, reads=reads)
                image = image.cpu().numpy().astype(np.float64)
                e = compare(image, ra, rb)
                t = info["seconds"]
                runs.append(dict(seconds_trace=t["trace"], seconds_read=t["read"], seconds=t["trace"] + t["read"],
                                 rmse=e["rmse_without_reference_noise"], mean=e["mean"]))
                del info
            key, name = ("camera", f"coflo_{spp}") if reads is None else ("camera_reads", f"coflo_{spp}_reads{reads}")
            images[name] = image.astype(np.float32)
            row[key][str(spp)] = summary(runs) if reads is None else dict(summary(runs), reads=reads)
            print(key, res, spp, {k: round(v, 5) for k, v in row[key][str(spp)].items() if k != "runs"}, flush=True)
        integrator = mi.load_dict(dict(type="path", max_depth=depth + 1, rr_depth=1000))
        for spp in a.path_spp:
            runs, passes = [], max(1, spp // PASS)
            for k in range(a.runs):
                seed = a.seed + 5_000_000 + 100_000 * k + 1000 * spp
                t0 = time.perf_counter()
                img = mi.render(view.scene, integrator=integrator, spp=min(spp, PASS), seed=seed)
                for extra in range(1, passes):
                    img = img + mi.render(view.scene, integrator=integrator, spp=PASS, seed=seed + extra)
                image = np.asarray(img, np.float64) / passes
                seconds = time.perf_counter() - t0
                image = np.where(np.isfinite(image), image, 0.).reshape(-1, 3)
                e = compare(image, ra, rb)
                runs.append(dict(seconds=seconds, rmse=e["rmse_without_reference_noise"], mean=e["mean"]))
            images[f"path_{spp}"] = image.astype(np.float32)
            row["path_tracer"][str(spp)] = summary(runs)
            print("path tracer", res, spp, {k: round(v, 5) for k, v in row["path_tracer"][str(spp)].items() if k != "runs"}, flush=True)
        direct = mi.load_dict(dict(type="path", max_depth=2, rr_depth=1000))
        for spp in a.path_spp:
            times = []
            for k in range(a.runs):
                t0 = time.perf_counter()
                img = mi.render(view.scene, integrator=direct, spp=min(spp, PASS), seed=a.seed + 7_000_000 + 100_000 * k + 1000 * spp)
                for extra in range(1, max(1, spp // PASS)):
                    img = img + mi.render(view.scene, integrator=direct, spp=PASS, seed=a.seed + 7_000_000 + 100_000 * k + 1000 * spp + extra)
                np.asarray(img)
                times.append(time.perf_counter() - t0)
            row["direct_only"][str(spp)] = float(np.median(times[1:]))
        print("direct only", res, {k: round(1000 * v, 1) for k, v in row["direct_only"].items()}, flush=True)
        np.savez_compressed(out / f"images_{res}.npz", **images)
        (out / "equal_time.json").write_text(json.dumps(result, indent=1), encoding="utf8")
        del view, images
        L.release()


if __name__ == "__main__":
    main()
