"""report156a.py: WL156A: the rule of worklog 156 as the renderer's default: figures and reviewer package.

    python report156a.py --results results/coflo156/by_default --rules results/coflo156/final/rules --partition PICTURE.npz --reference REF.npz --former results/coflo155a/final/time_default.json --out evaluation/156A --commit abc

Reads what experiments/coflo155a/default.py (quality_default, quality_full, time_default), frames.py (clusters, sky) and experiments/coflo154a/lr3.py (lr3_default, lr3_full) wrote, the time of the former default (worklog 155A) and
tests.txt (all untracked)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from report156 import APART, curve, difference, held_figure, package, sheet, table      # noqa: E402

LOG = "docs/worklogs/156A_WORKLOG_THE_RULE_BY_DEFAULT.md"
WAYS = dict(default="the default", clusters="+ clusters", sky='+ sky="points"', both="+ both")


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "rules", "partition", "reference", "former", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R, M, load = a.results, np.load(a.reference), lambda p: json.loads(Path(p).read_text())
    q = {}
    for k, f in dict(full="quality_full", default="quality_default", clusters="quality_clusters", sky="quality_sky", both="../final/quality_price").items():
        rows = load(R / f"{f}.json")
        q[k] = {f"{arm}, {s}": float(np.mean([r["psnr"] for r in rows if r["arm"] == arm and r["spp"] == s])) for arm in ("as_it_is", "by_default") for s in (1, 2, 4)}
    ms = {k: {f"{r['arm']}, {r['spp']}": r["frame"] for r in load(f)} for k, f in dict(former=a.former, default=R / "time_default.json", clusters=R / "time_clusters.json", sky=R / "time_sky.json", both=R / "../final/time_price.json").items()}
    gb = {k: max(r["memory_gb"] for r in load(f)) for k, f in dict(former=a.former, default=R / "time_default.json").items()}
    lr3 = {k: load(R / f"lr3_{k}.json") for k in ("full", "default")}
    L, Q, figures = {k: np.load(R / f"lr3_{k}.npz") for k in lr3}, {k: np.load(R / f"quality_{k}.npz") for k in ("full", "default")}, []

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    add("01_the_renderer_as_it_is_by_default_before_and_now.png", "Frame 0 of the Dining Room as the renderer draws it when nothing is asked of it, with the Reconstructor: before (every direction) and now (the directions that are worth it); right, path traced.", sheet,
        [[(f"{s} sample{'s' if s > 1 else ''}, {t}", curve(Q[k][f"by_default, {s}, 0"])) for k, t in (("full", "before"), ("default", "now"))] + [("path traced, 8,192 samples", curve(M["frame_0"]))] for s in (1, 4)], 440)
    square = lambda x: x[:, 140:500]                                    # (640 x 360: the middle)
    y, mean = L["full"]["reference"], float(L["full"]["reference"].mean())
    add("02_lr3_light_scattered_twice.png", f"LR3, the light scattered twice (order n = 2, no generator), the middle of the picture: with every direction, by default, their difference (full colour at {100 * APART:.0f} % of the image mean), and path traced.", sheet,
        [[("every direction", curve(square(L["full"]["image"]))), ("by default", curve(square(L["default"]["image"]))), ("difference of the two", difference(square(L["default"]["image"]), square(L["full"]["image"]), mean)), ("path traced, 2,048 samples", curve(square(y)))]], 440)
    Z = {k: np.load(a.rules / f"{k}.npz") for k in ("exact", "p4e-5")}
    add("03_patches_and_the_directions_they_hold.png", "The patches of the Dining Room as the camera sees them at frame 0 and how many directions their states hold, before and now. The partition is the same.", held_figure,
        np.load(a.partition)["patches"].reshape(512, 512).astype(int), dict(before=Z["exact"]["held"], now=Z["p4e-5"]["held"]))
    t = table(["Dining Room, nothing asked of the renderer, with the Reconstructor", "before: every direction", "now"],
              [[f"ms a frame, {s} sample{'s' if s > 1 else ''}", f"{ms['former'][f'by_default, {s}']:.1f}", f"{ms['default'][f'by_default, {s}']:.1f}"] for s in (1, 2, 4)]
              + [[f"PSNR, sRGB, white at 1, {s} sample{'s' if s > 1 else ''}, dB", f"{q['full'][f'by_default, {s}']:.2f}", f"{q['default'][f'by_default, {s}']:.2f}"] for s in (1, 2, 4)] + [["device memory, GB", f"{gb['former']:.1f}", f"{gb['default']:.1f}"]])
    t += table(["LR3, order n = 2, clusters, no generator, against 2,048 path-traced samples", "every direction", "by default"],
               [["blocks of 8 x 8 pixels, relative L2, %", *(f"{100 * lr3[k]['blocks']:.2f}" for k in lr3)], ["the same on the walls, %", *(f"{100 * lr3[k]['blocks_walls']:.2f}" for k in lr3)], ["light of the image, %", *(f"{100 * lr3[k]['light']:.2f}" for k in lr3)],
                ["an update after the sofa has moved, ms", *(f"{lr3[k]['update_ms']:.1f}" for k in lr3)]])
    t += table(["the options that are left, on top of the default, with the Reconstructor", *WAYS.values()],
               [[f"ms a frame, {s} sample{'s' if s > 1 else ''}", *(f"{ms[k][f'by_default, {s}']:.1f}" for k in WAYS)] for s in (1, 4)] + [[f"PSNR, {s} sample{'s' if s > 1 else ''}, dB", *(f"{q[k][f'by_default, {s}']:.2f}" for k in WAYS)] for s in (1, 4)]
               + [[f"PSNR without the Reconstructor, {s} sample{'s' if s > 1 else ''}, dB", *(f"{q[k][f'as_it_is, {s}']:.2f}" for k in WAYS)] for s in (1, 4)])
    intro = f"""<p>2026-12-29, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}. By the owner's decision of 2026-12-29 the rule of worklog 156 (<code>price=4e-5</code>) is the renderer's default, and <code>small</code> is gone.</p>
<p><b>Result, runtime and image:</b> a frame of the moving Dining Room of which nothing is asked takes {ms['default']['by_default, 4']:.1f} ms at 4 samples in place of {ms['former']['by_default, 4']:.1f}, at {q['default']['by_default, 4']:.2f} dB in place of {q['full']['by_default, 4']:.2f}.</p>
<p><b>Reuse of the learned Global factors:</b> not touched.</p>"""
    tests = (R / "tests.txt").read_text().strip()
    package(a.out, LOG, "WL156A: the rule by default", intro, t, figures, dict(decision="owner, 2026-12-29: small goes, the rule is the default", frame_ms=ms, psnr=q, memory_gb=gb, lr3=lr3, tests=tests),
            [R / f"quality_{k}.npz" for k in ("full", "default", "clusters", "sky")] + [R / f"time_{k}.json" for k in ("default", "clusters", "sky")] + [R / f"lr3_{k}.npz" for k in lr3] + [a.former, a.partition, a.reference], a.commit)


if __name__ == "__main__":
    main()
